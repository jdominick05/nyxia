//! Guest UMA backing metadata and asynchronous staging-upload helpers for Xbox placed textures.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::command::{
    Barrier, BufferTextureCopy, CommandListKind, Extent3, Offset3, SubmitDesc, TextureSubresource,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState as GpuResourceState,
    SubresourceRange, TextureAspect,
};
use gantry_host_api::{BufferId, FenceId, GpuError, GpuResult, HostGpu, TextureId};

use super::is_committed_readable_guest_range;
use crate::exports::VirtualAllocationQueryCallback;
use crate::types::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, DXGI_FORMAT,
    DXGI_FORMAT_B4G4R4A4_UNORM, dxgi_format_block_info, is_linear_texture_layout,
    unpack_b4g4r4a4_to_b8g8r8a8,
};

const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

const fn lcm_u64(a: u64, b: u64) -> Option<u64> {
    if a == 0 || b == 0 {
        return None;
    }
    (a / gcd_u64(a, b)).checked_mul(b)
}

/// Return `true` if `bytes` contains at least one non-zero byte.
pub(crate) fn has_any_nonzero_byte(bytes: &[u8]) -> bool {
    let mut chunks = bytes.chunks_exact(8);
    if chunks.any(|c| u64::from_ne_bytes(c.try_into().unwrap()) != 0) {
        return true;
    }
    chunks.remainder().iter().any(|&b| b != 0)
}

/// Per-subresource layout metadata for an Xbox UMA placed texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct XboxTextureSubresourceLayout {
    pub(crate) mip: u32,
    pub(crate) array_slice: u32,
    pub(crate) offset: usize,
    pub(crate) row_pitch: u32,
    pub(crate) slice_2d_size: usize,
    pub(crate) size: usize,
    pub(crate) row_bytes: u32,
    pub(crate) rows: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
}

/// Full subresource layout table for an Xbox UMA placed texture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct XboxTextureLayout {
    pub(crate) mip_levels: u32,
    pub(crate) array_size: u32,
    pub(crate) total_size: usize,
    pub(crate) subresources: Vec<XboxTextureSubresourceLayout>,
}

/// Compute the guest UMA subresource layout for a non-MSAA color texture descriptor.
///
/// Returns `None` for non-texture dimensions, MSAA textures, depth-stencil/typeless formats,
/// unknown DXGI formats, or overflowing dimensions.
pub(crate) fn compute_xbox_texture_layout(rd: &D3D12_RESOURCE_DESC) -> Option<XboxTextureLayout> {
    if !matches!(
        rd.dimension,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D
            | D3D12_RESOURCE_DIMENSION_TEXTURE2D
            | D3D12_RESOURCE_DIMENSION_TEXTURE3D
    ) || rd.width == 0
        || rd.sample_desc.count > 1
        || (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0
        || crate::trace::is_typeless_or_depth_dxgi_format(rd.format)
    {
        return None;
    }
    let (block_dim, block_bytes) = dxgi_format_block_info(rd.format)?;
    let is_1d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    let is_3d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let base_w = u32::try_from(rd.width).ok()?.max(1);
    let base_h = if is_1d { 1 } else { rd.height.max(1) };
    let base_d = if is_3d {
        u32::from(rd.depth_or_array_size).max(1)
    } else {
        1
    };
    let array_size = if is_3d {
        1
    } else {
        u32::from(rd.depth_or_array_size).max(1)
    };
    let mip_levels = if rd.mip_levels == 0 {
        32 - base_w.max(base_h).max(base_d).leading_zeros()
    } else {
        u32::from(rd.mip_levels)
    };
    let linear = is_linear_texture_layout(rd.layout);

    struct MipEntry {
        mip: u32,
        mip_offset: usize,
        row_pitch: u32,
        slice_2d_size: usize,
        size: usize,
        row_bytes: u32,
        rows: u32,
        width: u32,
        height: u32,
        depth: u32,
    }

    let mut mips = Vec::with_capacity(usize::try_from(mip_levels).ok()?);
    let mut mip_offset = 0usize;
    for mip in 0..mip_levels {
        let (width, height, depth) = if mip >= 32 {
            (1, 1, 1)
        } else {
            (
                (base_w >> mip).max(1),
                (base_h >> mip).max(1),
                if is_3d { (base_d >> mip).max(1) } else { 1 },
            )
        };
        let blocks_w = width.div_ceil(block_dim);
        let rows = height.div_ceil(block_dim);
        let row_bytes = blocks_w.checked_mul(block_bytes)?;
        let row_pitch = if linear {
            row_bytes.checked_next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)?
        } else {
            row_bytes
        };
        let slice_2d_size =
            usize::try_from(u64::from(row_pitch).checked_mul(u64::from(rows))?).ok()?;
        let size = slice_2d_size.checked_mul(usize::try_from(depth).ok()?)?;
        mips.push(MipEntry {
            mip,
            mip_offset,
            row_pitch,
            slice_2d_size,
            size,
            row_bytes,
            rows,
            width,
            height,
            depth,
        });
        mip_offset = mip_offset.checked_add(size)?;
    }

    let slice_stride = mip_offset;
    let total_size = slice_stride.checked_mul(usize::try_from(array_size).ok()?)?;
    if total_size == 0 || total_size > isize::MAX as usize {
        return None;
    }

    let sub_count = usize::try_from(array_size)
        .ok()?
        .checked_mul(usize::try_from(mip_levels).ok()?)?;
    let mut subresources = Vec::with_capacity(sub_count);
    for array_slice in 0..array_size {
        let slice_base = (array_slice as usize).checked_mul(slice_stride)?;
        for entry in &mips {
            subresources.push(XboxTextureSubresourceLayout {
                mip: entry.mip,
                array_slice,
                offset: slice_base.checked_add(entry.mip_offset)?,
                row_pitch: entry.row_pitch,
                slice_2d_size: entry.slice_2d_size,
                size: entry.size,
                row_bytes: entry.row_bytes,
                rows: entry.rows,
                width: entry.width,
                height: entry.height,
                depth: entry.depth,
            });
        }
    }

    Some(XboxTextureLayout {
        mip_levels,
        array_size,
        total_size,
        subresources,
    })
}

pub(super) struct XboxTextureUploadState {
    fence: Option<FenceId>,
    next_fence_value: u64,
    last_submitted_value: u64,
    pending_staging: Vec<(u64, BufferId)>,
    pub(super) last_flushed: Option<Vec<u8>>,
}

impl Default for XboxTextureUploadState {
    fn default() -> Self {
        Self {
            fence: None,
            next_fence_value: 1,
            last_submitted_value: 0,
            pending_staging: Vec::new(),
            last_flushed: None,
        }
    }
}

/// Guest UMA backing metadata and deadlock-free asynchronous staging-upload state for an Xbox
/// placed or committed color texture.
pub(crate) struct XboxTextureGuestBacking {
    pub(crate) base_addr: usize,
    pub(crate) layout: XboxTextureLayout,
    pub(crate) query: VirtualAllocationQueryCallback,
    pub(crate) guest_dxgi_format: DXGI_FORMAT,
    pub(crate) host_format: Format,
    pub(crate) tex_id: TextureId,
    pub(crate) map_count: AtomicU32,
    pub(crate) ever_mapped: AtomicBool,
    destroyed: AtomicBool,
    tracked_states: Mutex<Vec<GpuResourceState>>,
    pub(super) upload_state: Mutex<XboxTextureUploadState>,
}

impl XboxTextureGuestBacking {
    pub(crate) fn new(
        base_addr: usize,
        layout: XboxTextureLayout,
        query: VirtualAllocationQueryCallback,
        guest_dxgi_format: DXGI_FORMAT,
        host_format: Format,
        tex_id: TextureId,
        initial_state: GpuResourceState,
    ) -> Self {
        let count = layout.subresources.len();
        Self {
            base_addr,
            layout,
            query,
            guest_dxgi_format,
            host_format,
            tex_id,
            map_count: AtomicU32::new(0),
            ever_mapped: AtomicBool::new(false),
            destroyed: AtomicBool::new(false),
            tracked_states: Mutex::new(vec![initial_state; count]),
            upload_state: Mutex::new(XboxTextureUploadState::default()),
        }
    }

    /// Return `true` once the owning host texture is destroyed or marked torn down.
    pub(crate) fn is_destroyed(&self) -> bool {
        self.destroyed.load(Ordering::Acquire)
    }

    /// Mark this backing destroyed so weak tracker entries never issue uploads against it.
    pub(crate) fn mark_destroyed(&self) {
        let _st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        self.destroyed.store(true, Ordering::Release);
    }

    /// Return `(width, height)` of subresource 0 for trace diagnostics.
    pub(crate) fn trace_dims(&self) -> (u32, u32) {
        self.layout
            .subresources
            .first()
            .map_or((0, 0), |s| (s.width, s.height))
    }

    /// Return the currently tracked state for `subresource`, if in range.
    pub(crate) fn tracked_state(&self, subresource: usize) -> Option<GpuResourceState> {
        self.tracked_states
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(subresource)
            .copied()
    }

    /// Update the tracked host resource state after a command-list transition barrier.
    pub(crate) fn update_tracked_state_range(
        &self,
        subresource_opt: Option<u32>,
        after: GpuResourceState,
    ) {
        let mut states = self
            .tracked_states
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        match subresource_opt {
            None => states.fill(after),
            Some(sub) => {
                if let Some(slot) = states.get_mut(sub as usize) {
                    *slot = after;
                }
            }
        }
    }

    /// Asynchronously upload the specified subresources from guest UMA memory into `self.tex_id`
    /// using a single staging buffer and a lazily created timeline fence (never calling
    /// `wait_idle()`).
    ///
    /// Returns the number of guest bytes uploaded (`0` if nothing was uploaded or the guest range
    /// is no longer committed and readable).
    pub(crate) fn upload_subresources(
        &self,
        host: &Arc<dyn HostGpu>,
        subresources: &[usize],
    ) -> GpuResult<u64> {
        if self.destroyed.load(Ordering::Acquire) || subresources.is_empty() {
            return Ok(0);
        }
        let total_subs = self.layout.subresources.len();
        let mut valid_subs: Vec<usize> = subresources
            .iter()
            .copied()
            .filter(|&idx| idx < total_subs)
            .collect();
        if valid_subs.is_empty() {
            return Ok(0);
        }
        valid_subs.sort_unstable();
        valid_subs.dedup();

        if self.layout.total_size == 0
            || !is_committed_readable_guest_range(
                &self.query,
                self.base_addr as u64,
                self.layout.total_size as u64,
            )
        {
            return Ok(0);
        }

        let unpack_b4g4r4a4 = self.guest_dxgi_format == DXGI_FORMAT_B4G4R4A4_UNORM
            && self.host_format == Format::B8G8R8A8Unorm;
        let dst_block_bytes: u32 = if unpack_b4g4r4a4 {
            4
        } else {
            dxgi_format_block_info(self.guest_dxgi_format).map_or(1, |(_, b)| b)
        };
        let dst_offset_align = lcm_u64(
            D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
            u64::from(dst_block_bytes),
        )
        .ok_or(GpuError::OutOfMemory)?;
        let dst_pitch_align = u32::try_from(
            lcm_u64(
                u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT),
                u64::from(dst_block_bytes),
            )
            .ok_or(GpuError::OutOfMemory)?,
        )
        .map_err(|_| GpuError::OutOfMemory)?;

        struct StagingPlan {
            sub_idx: usize,
            buffer_offset: u64,
            dst_row_bytes: u32,
            dst_row_pitch: u32,
            dst_slice_pitch: u32,
        }

        let mut plans = Vec::with_capacity(valid_subs.len());
        let mut staging_total = 0u64;
        for &sub_idx in &valid_subs {
            let sub = &self.layout.subresources[sub_idx];
            let buffer_offset = staging_total
                .checked_next_multiple_of(dst_offset_align)
                .ok_or(GpuError::OutOfMemory)?;
            let dst_row_bytes = if unpack_b4g4r4a4 {
                sub.width.checked_mul(4).ok_or(GpuError::OutOfMemory)?
            } else {
                sub.row_bytes
            };
            let dst_row_pitch = dst_row_bytes
                .checked_next_multiple_of(dst_pitch_align)
                .ok_or(GpuError::OutOfMemory)?;
            let dst_slice_pitch = dst_row_pitch
                .checked_mul(sub.rows)
                .ok_or(GpuError::OutOfMemory)?;
            let sub_staging_size = u64::from(dst_slice_pitch)
                .checked_mul(u64::from(sub.depth))
                .ok_or(GpuError::OutOfMemory)?;
            staging_total = buffer_offset
                .checked_add(sub_staging_size)
                .ok_or(GpuError::OutOfMemory)?;
            plans.push(StagingPlan {
                sub_idx,
                buffer_offset,
                dst_row_bytes,
                dst_row_pitch,
                dst_slice_pitch,
            });
        }
        if staging_total == 0 {
            return Ok(0);
        }

        let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        if self.destroyed.load(Ordering::Acquire) {
            return Ok(0);
        }
        let fence = match st.fence {
            Some(f) => f,
            None => {
                let f = host.create_fence(0)?;
                st.fence = Some(f);
                f
            }
        };

        // Reap any previously submitted staging buffers whose fence value has completed.
        if !st.pending_staging.is_empty()
            && let Ok(cur_val) = host.fence_value(fence)
        {
            let mut i = 0;
            while i < st.pending_staging.len() {
                if cur_val >= st.pending_staging[i].0 {
                    let (_, buf_id) = st.pending_staging.swap_remove(i);
                    host.destroy_buffer(buf_id);
                } else {
                    i += 1;
                }
            }
        }

        let staging_desc = BufferDesc::new(
            staging_total,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload);
        let staging_id = host.create_buffer(&staging_desc)?;

        // Snapshot guest bytes once per subresource (TOCTOU-safe against concurrent guest writes).
        // SAFETY: `is_committed_readable_guest_range` verified that
        // `[self.base_addr .. self.base_addr + self.layout.total_size)` is committed, readable,
        // and bounded by `isize::MAX`.
        let guest_bytes = unsafe {
            std::slice::from_raw_parts(self.base_addr as *const u8, self.layout.total_size)
        };
        let mut snapshots: Vec<(usize, Vec<u8>)> = Vec::with_capacity(plans.len());
        for plan in &plans {
            let sub = &self.layout.subresources[plan.sub_idx];
            snapshots.push((
                plan.sub_idx,
                guest_bytes[sub.offset..sub.offset + sub.size].to_vec(),
            ));
        }

        let write_res = host
            .map_buffer(staging_id, 0, staging_total)
            .and_then(|mut mapped| {
                let mut r = Ok(());
                let mut unpack_row = Vec::new();
                'outer: for (plan, (_, snap)) in plans.iter().zip(snapshots.iter()) {
                    let sub = &self.layout.subresources[plan.sub_idx];
                    if !unpack_b4g4r4a4 && plan.dst_row_pitch == sub.row_pitch {
                        if let Err(e) = mapped.write(plan.buffer_offset, snap) {
                            r = Err(e);
                            break 'outer;
                        }
                        continue;
                    }
                    if unpack_b4g4r4a4 {
                        unpack_row.resize(plan.dst_row_bytes as usize, 0);
                    }
                    for z in 0..u64::from(sub.depth) {
                        for y in 0..u64::from(sub.rows) {
                            let src_off = (z as usize)
                                .saturating_mul(sub.slice_2d_size)
                                .saturating_add(
                                    (y as usize).saturating_mul(sub.row_pitch as usize),
                                );
                            let src_end = src_off + sub.row_bytes as usize;
                            let dst_off = plan.buffer_offset
                                + z * u64::from(plan.dst_slice_pitch)
                                + y * u64::from(plan.dst_row_pitch);
                            let res = if unpack_b4g4r4a4 {
                                unpack_b4g4r4a4_to_b8g8r8a8(
                                    &snap[src_off..src_end],
                                    &mut unpack_row,
                                );
                                mapped.write(dst_off, &unpack_row)
                            } else {
                                mapped.write(dst_off, &snap[src_off..src_end])
                            };
                            if let Err(e) = res {
                                r = Err(e);
                                break 'outer;
                            }
                        }
                    }
                }
                host.unmap_buffer(mapped);
                r
            });
        if let Err(e) = write_res {
            host.destroy_buffer(staging_id);
            return Err(e);
        }

        let (pre_barriers, post_barriers, undefined_indices) = {
            let states = self
                .tracked_states
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let mut pre = Vec::new();
            let mut post = Vec::new();
            let mut undef = Vec::new();
            for plan in &plans {
                let sub = &self.layout.subresources[plan.sub_idx];
                let cur = states
                    .get(plan.sub_idx)
                    .copied()
                    .unwrap_or(GpuResourceState::Common);
                if cur != GpuResourceState::CopyDest {
                    let range = SubresourceRange {
                        aspect: TextureAspect::Color,
                        base_mip: sub.mip,
                        mip_count: 1,
                        base_layer: sub.array_slice,
                        layer_count: 1,
                    };
                    pre.push(Barrier::texture(
                        self.tex_id,
                        range,
                        cur,
                        GpuResourceState::CopyDest,
                    ));
                    let restore = if cur == GpuResourceState::Undefined {
                        undef.push(plan.sub_idx);
                        GpuResourceState::Common
                    } else {
                        cur
                    };
                    post.push(Barrier::texture(
                        self.tex_id,
                        range,
                        GpuResourceState::CopyDest,
                        restore,
                    ));
                }
            }
            (pre, post, undef)
        };

        let copies: Vec<BufferTextureCopy> = plans
            .iter()
            .map(|plan| {
                let sub = &self.layout.subresources[plan.sub_idx];
                BufferTextureCopy {
                    buffer: staging_id,
                    buffer_offset: plan.buffer_offset,
                    row_pitch: plan.dst_row_pitch,
                    slice_pitch: plan.dst_slice_pitch,
                    texture: TextureSubresource {
                        texture: self.tex_id,
                        subresource: SubresourceRange {
                            aspect: TextureAspect::Color,
                            base_mip: sub.mip,
                            mip_count: 1,
                            base_layer: sub.array_slice,
                            layer_count: 1,
                        },
                        offset: Offset3::ZERO,
                    },
                    extent: Extent3::new(sub.width, sub.height, sub.depth),
                }
            })
            .collect();

        let cmd = match host.create_command_list(CommandListKind::Graphics) {
            Ok(c) => c,
            Err(e) => {
                host.destroy_buffer(staging_id);
                return Err(e);
            }
        };
        let rec_res = host
            .begin_command_list(cmd)
            .and_then(|()| {
                if pre_barriers.is_empty() {
                    Ok(())
                } else {
                    host.barriers(cmd, &pre_barriers)
                }
            })
            .and_then(|()| {
                for copy in &copies {
                    host.copy_buffer_to_texture(cmd, copy)?;
                }
                Ok(())
            })
            .and_then(|()| {
                if post_barriers.is_empty() {
                    Ok(())
                } else {
                    host.barriers(cmd, &post_barriers)
                }
            })
            .and_then(|()| host.end_command_list(cmd));
        if let Err(e) = rec_res {
            host.destroy_command_list(cmd);
            host.destroy_buffer(staging_id);
            return Err(e);
        }

        let next_val = st.next_fence_value;
        let submit_res = host.submit(&SubmitDesc::new(&[cmd]).signalling(fence, next_val));
        // VkHost timeline-retires command lists automatically; destroy immediately after submit.
        host.destroy_command_list(cmd);
        if let Err(e) = submit_res {
            host.destroy_buffer(staging_id);
            return Err(e);
        }

        st.next_fence_value = next_val.saturating_add(1);
        st.last_submitted_value = next_val;
        st.pending_staging.push((next_val, staging_id));

        if !undefined_indices.is_empty() {
            let mut states = self
                .tracked_states
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            for sub_idx in undefined_indices {
                if let Some(slot) = states.get_mut(sub_idx)
                    && *slot == GpuResourceState::Undefined
                {
                    *slot = GpuResourceState::Common;
                }
            }
        }

        let prev = st
            .last_flushed
            .get_or_insert_with(|| vec![0u8; self.layout.total_size]);
        if prev.len() != self.layout.total_size {
            *prev = vec![0u8; self.layout.total_size];
        }
        let mut total_guest_bytes = 0u64;
        for (sub_idx, snap) in snapshots {
            let sub = &self.layout.subresources[sub_idx];
            prev[sub.offset..sub.offset + sub.size].copy_from_slice(&snap);
            total_guest_bytes = total_guest_bytes.saturating_add(sub.size as u64);
        }

        Ok(total_guest_bytes)
    }

    /// Compare guest UMA memory against the last flushed snapshot (or check for any non-zero byte
    /// when never flushed) and asynchronously upload only dirty subresources.
    ///
    /// Never holds `upload_state` across [`Self::upload_subresources`]. Returns `0` with zero GPU
    /// work when the range is unreadable or all subresources are clean.
    pub(crate) fn upload_dirty_subresources(&self, host: &Arc<dyn HostGpu>) -> GpuResult<u64> {
        if self.destroyed.load(Ordering::Acquire)
            || self.layout.total_size == 0
            || !is_committed_readable_guest_range(
                &self.query,
                self.base_addr as u64,
                self.layout.total_size as u64,
            )
        {
            return Ok(0);
        }
        let dirty_subs: Vec<usize> = {
            let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            if self.destroyed.load(Ordering::Acquire) {
                return Ok(0);
            }
            // SAFETY: `is_committed_readable_guest_range` verified that
            // `[self.base_addr .. self.base_addr + self.layout.total_size)` is committed, readable,
            // and bounded by `isize::MAX`.
            let guest_bytes = unsafe {
                std::slice::from_raw_parts(self.base_addr as *const u8, self.layout.total_size)
            };
            match st.last_flushed.as_ref() {
                Some(prev) if prev.len() == self.layout.total_size => self
                    .layout
                    .subresources
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, sub)| {
                        let range = sub.offset..sub.offset + sub.size;
                        (guest_bytes[range.clone()] != prev[range]).then_some(idx)
                    })
                    .collect(),
                _ => self
                    .layout
                    .subresources
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, sub)| {
                        let range = sub.offset..sub.offset + sub.size;
                        has_any_nonzero_byte(&guest_bytes[range]).then_some(idx)
                    })
                    .collect(),
            }
        };
        if dirty_subs.is_empty() {
            return Ok(0);
        }
        self.upload_subresources(host, &dirty_subs)
    }

    /// Wait for any pending upload submissions and destroy staging buffers and the lazy timeline
    /// fence.
    ///
    /// Returns `true` when all host upload resources were destroyed and the owning texture may be
    /// safely destroyed, or `false` if waiting failed so the caller must leave the texture alive.
    pub(crate) fn destroy_host_resources(&self, host: &dyn HostGpu) -> bool {
        let (fence, last_val, pending) = {
            let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            self.destroyed.store(true, Ordering::Release);
            (
                st.fence.take(),
                st.last_submitted_value,
                std::mem::take(&mut st.pending_staging),
            )
        };
        if let Some(fence_id) = fence {
            let can_destroy = if last_val > 0 {
                host.wait_fence(fence_id, last_val, None).is_ok()
            } else {
                true
            };
            if can_destroy {
                for (_, buf_id) in pending {
                    host.destroy_buffer(buf_id);
                }
                host.destroy_fence(fence_id);
                true
            } else {
                // If waiting failed, leave in-flight staging buffers, fence, and texture alive.
                false
            }
        } else if last_val == 0 {
            for (_, buf_id) in pending {
                host.destroy_buffer(buf_id);
            }
            true
        } else {
            false
        }
    }
}
