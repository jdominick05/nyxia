//! Guest UMA backing metadata and asynchronous staging-upload helpers for Xbox placed textures.

use std::collections::VecDeque;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, TryLockError, Weak};

use gantry_host_api::command::{
    Barrier, BufferTextureCopy, CommandListKind, Extent3, Offset3, SubmitDesc, TextureSubresource,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState as GpuResourceState,
    SubresourceRange, TextureAspect,
};
use gantry_host_api::{BufferId, CommandListId, FenceId, GpuError, GpuResult, HostGpu, TextureId};

use super::gfx10_swizzle::{
    DetileParams2d, DetileParams3d, Gfx10SwizzleMode, compute_gfx10_surface_layout,
    covering_byte_range_2d, covering_byte_range_3d, detile_subresource_2d, detile_subresource_3d,
    is_xbox_tiled_layout, subresource_has_nonzero_2d, subresource_has_nonzero_3d,
};
use super::{
    DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD, LINEAR_COLD_STREAK_THRESHOLD,
    committed_readable_prefix_len, is_committed_readable_guest_range,
};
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

/// Per-subresource layout metadata for an Xbox UMA placed or committed texture.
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
    /// Padded width/height/depth in elements (or BCn blocks) for GFX10 tiled textures.
    pub(crate) padded_width: u32,
    pub(crate) padded_height: u32,
    pub(crate) padded_depth: u32,
    /// Byte stride between array slices (2D thin) or `block_slices`-thick groups (3D thick).
    pub(crate) slice_stride: usize,
    /// Hardware macro-block offset added to `slice_id * slice_stride` for GFX10 tiled textures.
    pub(crate) macro_block_offset: usize,
    pub(crate) mip_tail_coord_x: u32,
    pub(crate) mip_tail_coord_y: u32,
    pub(crate) mip_tail_coord_z: u32,
    pub(crate) in_mip_tail: bool,
    /// Tightly-packed linear snapshot offset and byte length (used for tiled dirty tracking).
    pub(crate) logical_offset: usize,
    pub(crate) logical_size: usize,
}

/// Full subresource layout table for an Xbox UMA placed or committed texture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct XboxTextureLayout {
    pub(crate) mip_levels: u32,
    pub(crate) array_size: u32,
    pub(crate) total_size: usize,
    pub(crate) swizzle_mode: Option<Gfx10SwizzleMode>,
    pub(crate) is_3d: bool,
    pub(crate) block_dim: u32,
    pub(crate) block_bytes: u32,
    pub(crate) block_width: u32,
    pub(crate) block_height: u32,
    pub(crate) block_slices: u32,
    pub(crate) slice_stride: usize,
    pub(crate) first_mip_in_tail: u32,
    pub(crate) logical_total_size: usize,
    pub(crate) subresources: Vec<XboxTextureSubresourceLayout>,
}

impl XboxTextureLayout {
    /// Return `true` when this layout uses a supported GFX10 hardware swizzle mode.
    #[inline]
    pub(crate) const fn is_tiled(&self) -> bool {
        self.swizzle_mode.is_some()
    }
}

/// Compute the guest UMA subresource layout for a non-MSAA color texture descriptor.
///
/// Supports linear (`ROW_MAJOR`, `XBOX_LINEAR`, `UNKNOWN` tight-pitch fallback) and the six
/// non-XOR AMD GFX10/RDNA2 swizzle modes (`0x101`, `0x102`, `0x105`, `0x106`, `0x109`, `0x10A`).
/// Fails closed (returns `None`) for unsupported Xbox tiled layouts (`0x101..=0x1FF`),
/// non-texture dimensions, MSAA textures, depth-stencil/typeless formats, unknown DXGI formats,
/// or overflowing dimensions.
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

    if is_xbox_tiled_layout(rd.layout) {
        let mode = Gfx10SwizzleMode::from_d3d12_layout(rd.layout)?;
        let base_w_el = base_w.div_ceil(block_dim);
        let base_h_el = base_h.div_ceil(block_dim);
        let depth_or_array = if is_3d { base_d } else { array_size };
        let surf = compute_gfx10_surface_layout(
            mode,
            is_3d,
            base_w_el,
            base_h_el,
            depth_or_array,
            mip_levels,
            block_bytes,
        )?;
        let sub_count = usize::try_from(array_size)
            .ok()?
            .checked_mul(usize::try_from(mip_levels).ok()?)?;
        let mut subresources = Vec::with_capacity(sub_count);
        let mut logical_cursor = 0usize;
        for array_slice in 0..array_size {
            let slice_base = (array_slice as usize).checked_mul(surf.slice_stride)?;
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
                let m = &surf.mips[mip as usize];
                let row_bytes = m.width_el.checked_mul(block_bytes)?;
                let rows = m.height_el;
                let slice_2d_size =
                    usize::try_from(u64::from(row_bytes).checked_mul(u64::from(rows))?).ok()?;
                let logical_size = slice_2d_size.checked_mul(usize::try_from(depth).ok()?)?;
                let logical_offset = logical_cursor;
                logical_cursor = logical_cursor.checked_add(logical_size)?;
                let offset = if is_3d {
                    m.macro_block_offset
                } else {
                    slice_base.checked_add(m.macro_block_offset)?
                };
                subresources.push(XboxTextureSubresourceLayout {
                    mip,
                    array_slice,
                    offset,
                    row_pitch: row_bytes,
                    slice_2d_size,
                    size: if m.in_mip_tail {
                        logical_size
                    } else {
                        m.padded_size
                    },
                    row_bytes,
                    rows,
                    width,
                    height,
                    depth,
                    padded_width: m.padded_width_el,
                    padded_height: m.padded_height_el,
                    padded_depth: m.padded_depth,
                    slice_stride: surf.slice_stride,
                    macro_block_offset: m.macro_block_offset,
                    mip_tail_coord_x: m.mip_tail_coord_x,
                    mip_tail_coord_y: m.mip_tail_coord_y,
                    mip_tail_coord_z: m.mip_tail_coord_z,
                    in_mip_tail: m.in_mip_tail,
                    logical_offset,
                    logical_size,
                });
            }
        }
        return Some(XboxTextureLayout {
            mip_levels,
            array_size,
            total_size: surf.total_size,
            swizzle_mode: Some(mode),
            is_3d,
            block_dim,
            block_bytes,
            block_width: surf.block_width,
            block_height: surf.block_height,
            block_slices: surf.block_slices,
            slice_stride: surf.slice_stride,
            first_mip_in_tail: surf.first_mip_in_tail,
            logical_total_size: logical_cursor,
            subresources,
        });
    }

    let linear = is_linear_texture_layout(rd.layout);

    struct MipEntry {
        mip: u32,
        mip_offset: usize,
        row_pitch: u32,
        slice_2d_size: usize,
        size: usize,
        row_bytes: u32,
        blocks_w: u32,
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
            blocks_w,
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
            let offset = slice_base.checked_add(entry.mip_offset)?;
            subresources.push(XboxTextureSubresourceLayout {
                mip: entry.mip,
                array_slice,
                offset,
                row_pitch: entry.row_pitch,
                slice_2d_size: entry.slice_2d_size,
                size: entry.size,
                row_bytes: entry.row_bytes,
                rows: entry.rows,
                width: entry.width,
                height: entry.height,
                depth: entry.depth,
                padded_width: entry.blocks_w,
                padded_height: entry.rows,
                padded_depth: entry.depth,
                slice_stride,
                macro_block_offset: entry.mip_offset,
                mip_tail_coord_x: 0,
                mip_tail_coord_y: 0,
                mip_tail_coord_z: 0,
                in_mip_tail: false,
                logical_offset: offset,
                logical_size: entry.size,
            });
        }
    }

    Some(XboxTextureLayout {
        mip_levels,
        array_size,
        total_size,
        swizzle_mode: None,
        is_3d,
        block_dim,
        block_bytes,
        block_width: 1,
        block_height: 1,
        block_slices: 1,
        slice_stride,
        first_mip_in_tail: mip_levels,
        logical_total_size: total_size,
        subresources,
    })
}

/// Maximum number of reusable completed staging buffers retained in [`XboxTextureStagingReaper`].
pub(crate) const MAX_POOLED_STAGING_BUFFERS: usize = 16;

/// Maximum cumulative byte capacity of reusable completed staging buffers retained in
/// [`XboxTextureStagingReaper`] (128 MiB).
pub(crate) const MAX_POOLED_STAGING_BYTES: u64 = 128 * 1024 * 1024;

/// Maximum number of in-flight staging buffers allowed in [`XboxTextureStagingReaper`] before
/// applying timeline-fence backpressure.
pub(crate) const MAX_INFLIGHT_STAGING_BUFFERS: usize = 64;

/// Maximum cumulative byte capacity of in-flight staging buffers allowed in
/// [`XboxTextureStagingReaper`] before applying timeline-fence backpressure (256 MiB).
pub(crate) const MAX_INFLIGHT_STAGING_BYTES: u64 = 256 * 1024 * 1024;

/// Target staging buffer chunk size for batched `UploadTracker::flush_all_mapped` texture
/// uploads (32 MiB). Textures whose staging footprint exceeds this size flush in their own chunk.
pub(crate) const BATCH_STAGING_CHUNK_BYTES: u64 = 32 * 1024 * 1024;

struct ReaperState {
    host: Option<Weak<dyn HostGpu>>,
    fence: Option<FenceId>,
    next_fence_value: u64,
    last_submitted_value: u64,
    completed_value: u64,
    pending_staging: Vec<(u64, BufferId, u64)>,
    pending_bytes: u64,
    max_inflight_buffers: usize,
    max_inflight_bytes: u64,
    pooled_staging: VecDeque<(BufferId, u64)>,
    pooled_bytes: u64,
    closed: bool,
    is_drained: bool,
    wait_failed: bool,
}

impl Default for ReaperState {
    fn default() -> Self {
        Self {
            host: None,
            fence: None,
            next_fence_value: 1,
            last_submitted_value: 0,
            completed_value: 0,
            pending_staging: Vec::new(),
            pending_bytes: 0,
            max_inflight_buffers: MAX_INFLIGHT_STAGING_BUFFERS,
            max_inflight_bytes: MAX_INFLIGHT_STAGING_BYTES,
            pooled_staging: VecDeque::new(),
            pooled_bytes: 0,
            closed: false,
            is_drained: false,
            wait_failed: false,
        }
    }
}

/// Shared (per-device) or standalone (per-backing unit test) timeline-fence reaper for Xbox
/// texture staging buffers.
///
/// Lazily allocates a single timeline [`FenceId`] across all attached
/// [`XboxTextureGuestBacking`] instances so one-shot static texture uploads never leak one fence
/// per texture, and reaps completed staging buffers non-blockingly on subsequent uploads and on
/// every [`super::UploadTracker::flush_all_mapped`].
pub(crate) struct XboxTextureStagingReaper {
    shared: bool,
    state: Mutex<ReaperState>,
}

impl XboxTextureStagingReaper {
    /// Create a shared device-wide reaper optionally bound to `host` (held weakly to avoid `Arc`
    /// cycles).
    pub(crate) fn new_shared(host: Option<Weak<dyn HostGpu>>) -> Self {
        Self {
            shared: true,
            state: Mutex::new(ReaperState {
                host: host.filter(|w| w.strong_count() > 0),
                ..ReaperState::default()
            }),
        }
    }

    /// Create a shared reaper with custom in-flight backpressure watermarks (clamped to `>= 1`)
    /// for deterministic unit tests.
    #[cfg(test)]
    pub(crate) fn new_shared_with_limits(
        host: Option<Weak<dyn HostGpu>>,
        max_inflight_buffers: usize,
        max_inflight_bytes: u64,
    ) -> Self {
        Self {
            shared: true,
            state: Mutex::new(ReaperState {
                host: host.filter(|w| w.strong_count() > 0),
                max_inflight_buffers: max_inflight_buffers.max(1),
                max_inflight_bytes: max_inflight_bytes.max(1),
                ..ReaperState::default()
            }),
        }
    }

    /// Create a standalone single-backing reaper for unit tests calling
    /// [`XboxTextureGuestBacking::new`]. Destroys its fence when the backing is destroyed.
    #[cfg(test)]
    pub(crate) fn new_standalone() -> Self {
        Self {
            shared: false,
            state: Mutex::new(ReaperState::default()),
        }
    }

    #[inline]
    pub(crate) const fn is_shared(&self) -> bool {
        self.shared
    }

    #[cfg(test)]
    pub(crate) fn pending_staging_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pending_staging
            .len()
    }

    #[cfg(test)]
    pub(crate) fn pending_staging_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pending_bytes
    }

    #[cfg(test)]
    pub(crate) fn pending_staging_tickets(&self) -> Vec<u64> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pending_staging
            .iter()
            .map(|(ticket, _, _)| *ticket)
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn with_state_locked_for_test<R>(&self, f: impl FnOnce() -> R) -> R {
        let _guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        f()
    }

    #[cfg(test)]
    pub(crate) fn pooled_staging_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pooled_staging
            .len()
    }

    #[cfg(test)]
    pub(crate) fn pooled_staging_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pooled_bytes
    }

    /// Non-blockingly reap any staging buffers whose timeline fence ticket has completed into the
    /// bounded reusable staging pool (destroying overflow or oversized buffers).
    ///
    /// Uses `try_lock()` end-to-end so render-thread callers (`UploadTracker::flush_all_mapped`)
    /// never block behind a concurrent background upload holding the reaper lock across
    /// `HostGpu::submit`. Skipping on `WouldBlock` is safe because the next flush or upload reaps.
    pub(crate) fn reap_completed(&self) {
        let (host, fence) = {
            let st = match self.state.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(p)) => p.into_inner(),
                Err(TryLockError::WouldBlock) => return,
            };
            if st.closed || st.is_drained || st.pending_staging.is_empty() {
                return;
            }
            let Some(fence) = st.fence else {
                return;
            };
            let Some(host) = st.host.as_ref().and_then(Weak::upgrade) else {
                return;
            };
            (host, fence)
        };
        if let Ok(cur_val) = host.fence_value(fence) {
            self.try_reap_up_to(host.as_ref(), cur_val);
        }
    }

    fn reap_up_to_locked(st: &mut ReaperState, completed: u64) -> Vec<BufferId> {
        st.completed_value = st.completed_value.max(completed);
        let done_val = st.completed_value;
        let can_pool = !st.closed && !st.is_drained && !st.wait_failed;
        let mut drained = Vec::new();
        let pending_bytes = &mut st.pending_bytes;
        let pooled_staging = &mut st.pooled_staging;
        let pooled_bytes = &mut st.pooled_bytes;
        st.pending_staging.retain(|&(ticket, buf_id, buf_size)| {
            if done_val >= ticket {
                *pending_bytes = pending_bytes.saturating_sub(buf_size);
                if can_pool && buf_size > 0 && buf_size <= MAX_POOLED_STAGING_BYTES {
                    pooled_staging.push_back((buf_id, buf_size));
                    *pooled_bytes = pooled_bytes.saturating_add(buf_size);
                } else {
                    drained.push(buf_id);
                }
                false
            } else {
                true
            }
        });
        if st.pending_staging.is_empty() {
            st.pending_bytes = 0;
        }
        if can_pool {
            while st.pooled_staging.len() > MAX_POOLED_STAGING_BUFFERS
                || st.pooled_bytes > MAX_POOLED_STAGING_BYTES
            {
                let Some((evicted_id, evicted_size)) = st.pooled_staging.pop_front() else {
                    break;
                };
                st.pooled_bytes = st.pooled_bytes.saturating_sub(evicted_size);
                drained.push(evicted_id);
            }
        }
        drained
    }

    fn reap_up_to(&self, host: &dyn HostGpu, completed: u64) {
        let to_destroy = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            Self::reap_up_to_locked(&mut st, completed)
        };
        for buf_id in to_destroy {
            host.destroy_buffer(buf_id);
        }
    }

    fn try_reap_up_to(&self, host: &dyn HostGpu, completed: u64) {
        let to_destroy = {
            let mut st = match self.state.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(p)) => p.into_inner(),
                Err(TryLockError::WouldBlock) => return,
            };
            Self::reap_up_to_locked(&mut st, completed)
        };
        for buf_id in to_destroy {
            host.destroy_buffer(buf_id);
        }
    }

    fn throttle_inflight_if_needed(&self, host: &dyn HostGpu, fence: FenceId) -> GpuResult<bool> {
        const MAX_THROTTLE_ITERS: usize = 32;
        for _ in 0..MAX_THROTTLE_ITERS {
            let target_ticket = {
                let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                if st.closed || st.is_drained || st.fence != Some(fence) {
                    return Ok(false);
                }
                if st.wait_failed {
                    return Ok(true);
                }
                let len = st.pending_staging.len();
                if len == 0
                    || (len < st.max_inflight_buffers && st.pending_bytes < st.max_inflight_bytes)
                {
                    return Ok(true);
                }
                let mid = (len - 1) / 2;
                st.pending_staging[mid].0
            };
            if target_ticket == 0 {
                return Ok(true);
            }
            host.wait_fence(fence, target_ticket, None)?;
            let cur_val = host
                .fence_value(fence)
                .unwrap_or(target_ticket)
                .max(target_ticket);
            self.reap_up_to(host, cur_val);
        }
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        Ok(!st.closed && !st.is_drained && st.fence == Some(fence))
    }

    /// Acquire a completed reusable `Upload` staging buffer satisfying `buf_size >= needed` and
    /// `buf_size <= needed * 2` (best-fit smallest match), or allocate a fresh buffer of size
    /// `needed`. Returns `(buffer_id, allocated_capacity)`.
    pub(super) fn acquire_staging_buffer(
        &self,
        host: &dyn HostGpu,
        needed: u64,
    ) -> GpuResult<(BufferId, u64)> {
        let max_size = needed.saturating_mul(2);
        let pooled = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.closed || st.is_drained {
                None
            } else {
                let best = st
                    .pooled_staging
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, sz))| *sz >= needed && *sz <= max_size)
                    .min_by_key(|(_, (_, sz))| *sz)
                    .map(|(idx, _)| idx);
                if let Some(idx) = best {
                    let (buf_id, buf_size) = st.pooled_staging.remove(idx).unwrap();
                    st.pooled_bytes = st.pooled_bytes.saturating_sub(buf_size);
                    Some((buf_id, buf_size))
                } else {
                    None
                }
            }
        };
        if let Some(entry) = pooled {
            return Ok(entry);
        }
        let staging_desc = BufferDesc::new(
            needed,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload);
        let staging_id = host.create_buffer(&staging_desc)?;
        Ok((staging_id, needed))
    }

    pub(super) fn ensure_fence_and_reap(
        &self,
        host: &Arc<dyn HostGpu>,
    ) -> GpuResult<Option<FenceId>> {
        let (fence_opt, has_pending) = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.closed || st.is_drained {
                return Ok(None);
            }
            if st.host.is_none() {
                st.host = Some(Arc::downgrade(host));
            }
            (st.fence, !st.pending_staging.is_empty())
        };
        let (fence, needs_initial_reap) = if let Some(fence) = fence_opt {
            (fence, has_pending)
        } else {
            let created = host.create_fence(0)?;
            let result = {
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                if st.closed || st.is_drained {
                    Err(None)
                } else if let Some(existing) = st.fence {
                    Err(Some((existing, !st.pending_staging.is_empty())))
                } else {
                    st.fence = Some(created);
                    Ok(created)
                }
            };
            match result {
                Ok(fence) => return Ok(Some(fence)),
                Err(None) => {
                    host.destroy_fence(created);
                    return Ok(None);
                }
                Err(Some((existing, pending))) => {
                    host.destroy_fence(created);
                    (existing, pending)
                }
            }
        };
        if needs_initial_reap && let Ok(cur_val) = host.fence_value(fence) {
            self.reap_up_to(host.as_ref(), cur_val);
        }
        if !self.throttle_inflight_if_needed(host.as_ref(), fence)? {
            return Ok(None);
        }
        Ok(Some(fence))
    }

    pub(super) fn submit_staging(
        &self,
        host: &dyn HostGpu,
        fence: FenceId,
        cmd: CommandListId,
        staging_id: BufferId,
        staging_capacity: u64,
    ) -> GpuResult<Option<u64>> {
        let submit_outcome = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.closed || st.is_drained || st.fence != Some(fence) {
                None
            } else {
                let ticket = st.next_fence_value;
                let res = host.submit(&SubmitDesc::new(&[cmd]).signalling(fence, ticket));
                if res.is_ok() {
                    st.next_fence_value = ticket.saturating_add(1);
                    st.last_submitted_value = ticket;
                    st.pending_staging
                        .push((ticket, staging_id, staging_capacity));
                    st.pending_bytes = st.pending_bytes.saturating_add(staging_capacity);
                }
                Some(res.map(|()| ticket))
            }
        };
        // VkHost timeline-retires command lists automatically; destroy immediately after submit.
        host.destroy_command_list(cmd);
        match submit_outcome {
            None => {
                host.destroy_buffer(staging_id);
                Ok(None)
            }
            Some(Ok(ticket)) => Ok(Some(ticket)),
            Some(Err(err)) => {
                host.destroy_buffer(staging_id);
                Err(err)
            }
        }
    }

    fn wait_for_ticket(&self, host: &dyn HostGpu, ticket: u64) -> bool {
        if ticket == 0 {
            return true;
        }
        let fence = {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.wait_failed {
                return false;
            }
            if st.is_drained {
                return ticket <= st.last_submitted_value;
            }
            if st.completed_value >= ticket {
                drop(st);
                self.reap_up_to(host, ticket);
                return true;
            }
            let Some(fence) = st.fence else {
                return false;
            };
            fence
        };
        if let Ok(cur_val) = host.fence_value(fence)
            && cur_val >= ticket
        {
            self.reap_up_to(host, cur_val);
            return true;
        }
        if host.wait_fence(fence, ticket, None).is_err() {
            return false;
        }
        self.reap_up_to(host, ticket);
        true
    }

    /// Wait for all currently submitted staging buffers to complete and destroy them without
    /// closing the reaper or destroying the shared fence (used when other `Arc` holders survive
    /// `DeviceState::drop`). Fails closed (leaving in-flight buffers and fence alive) on wait
    /// failure.
    pub(crate) fn reap_and_wait_all(&self, host: &dyn HostGpu) -> bool {
        let (fence, target, already_done) = {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.is_drained {
                return true;
            }
            if st.wait_failed {
                return false;
            }
            let Some(fence) = st.fence else {
                return st.last_submitted_value == 0;
            };
            let target = st.last_submitted_value;
            let already_done = st.completed_value >= target;
            (fence, target, already_done)
        };
        if target > 0 && !already_done && host.wait_fence(fence, target, None).is_err() {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.wait_failed = true;
            return false;
        }
        let to_destroy: Vec<BufferId> = {
            let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let st = &mut *guard;
            st.completed_value = st.completed_value.max(target);
            let done_val = st.completed_value;
            let mut drained = Vec::new();
            let pending_bytes = &mut st.pending_bytes;
            st.pending_staging.retain(|&(ticket, buf_id, buf_size)| {
                if done_val >= ticket {
                    *pending_bytes = pending_bytes.saturating_sub(buf_size);
                    drained.push(buf_id);
                    false
                } else {
                    true
                }
            });
            if st.pending_staging.is_empty() {
                st.pending_bytes = 0;
            }
            drained.extend(st.pooled_staging.drain(..).map(|(id, _)| id));
            st.pooled_bytes = 0;
            drained
        };
        for buf_id in to_destroy {
            host.destroy_buffer(buf_id);
        }
        true
    }

    /// Wait for all submitted staging buffers to complete, destroy them (along with all pooled
    /// idle buffers), and destroy the single shared fence. Fails closed (leaving in-flight and
    /// pooled buffers and fence alive) if waiting fails.
    pub(crate) fn drain_and_destroy(&self, host: &dyn HostGpu) -> bool {
        let (fence, target, already_done) = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.closed = true;
            if st.is_drained {
                return true;
            }
            if st.wait_failed {
                return false;
            }
            let Some(fence) = st.fence else {
                if st.last_submitted_value == 0 {
                    let mut to_destroy: Vec<BufferId> =
                        st.pending_staging.drain(..).map(|(_, id, _)| id).collect();
                    st.pending_bytes = 0;
                    to_destroy.extend(st.pooled_staging.drain(..).map(|(id, _)| id));
                    st.pooled_bytes = 0;
                    st.is_drained = true;
                    drop(st);
                    for buf_id in to_destroy {
                        host.destroy_buffer(buf_id);
                    }
                    return true;
                }
                st.wait_failed = true;
                return false;
            };
            let target = st.last_submitted_value;
            let already_done = st.completed_value >= target;
            (fence, target, already_done)
        };
        if target > 0 && !already_done && host.wait_fence(fence, target, None).is_err() {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.wait_failed = true;
            return false;
        }
        let (to_destroy, fence_to_destroy) = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.completed_value = st.completed_value.max(target);
            let mut drained: Vec<BufferId> =
                st.pending_staging.drain(..).map(|(_, id, _)| id).collect();
            st.pending_bytes = 0;
            drained.extend(st.pooled_staging.drain(..).map(|(id, _)| id));
            st.pooled_bytes = 0;
            let fence_id = st.fence.take();
            st.is_drained = true;
            (drained, fence_id)
        };
        for buf_id in to_destroy {
            host.destroy_buffer(buf_id);
        }
        if let Some(f) = fence_to_destroy {
            host.destroy_fence(f);
        }
        true
    }
}

impl Drop for XboxTextureStagingReaper {
    fn drop(&mut self) {
        let (host, has_fence, target, skip) = {
            let st = self.state.get_mut().unwrap_or_else(|p| p.into_inner());
            (
                st.host.as_ref().and_then(Weak::upgrade),
                st.fence.is_some(),
                st.last_submitted_value,
                st.is_drained || st.wait_failed,
            )
        };
        if skip {
            return;
        }
        let Some(host) = host else {
            return;
        };
        if has_fence || target == 0 {
            let _ = self.drain_and_destroy(host.as_ref());
        }
    }
}

pub(super) struct XboxTextureUploadState {
    last_submitted_value: u64,
    pub(super) last_flushed: Option<Vec<u8>>,
    /// Subresource indices of a tiled texture that were all-zero (or unreadable) at creation time
    /// and await async population (e.g. DirectStorage streaming).
    pub(super) pending_unpopulated: Vec<usize>,
}

impl Default for XboxTextureUploadState {
    fn default() -> Self {
        Self {
            last_submitted_value: 0,
            last_flushed: None,
            pending_unpopulated: Vec::new(),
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
    upload_count: AtomicU32,
    clean_submit_streak: AtomicU32,
    has_pending: AtomicBool,
    in_dormant: AtomicBool,
    dormant_wake: OnceLock<Arc<AtomicBool>>,
    destroyed: AtomicBool,
    #[cfg(test)]
    detile_count: AtomicUsize,
    tracked_states: Mutex<Vec<GpuResourceState>>,
    reaper: Arc<XboxTextureStagingReaper>,
    pub(super) upload_state: Mutex<XboxTextureUploadState>,
}

impl XboxTextureGuestBacking {
    #[cfg(test)]
    pub(crate) fn new(
        base_addr: usize,
        layout: XboxTextureLayout,
        query: VirtualAllocationQueryCallback,
        guest_dxgi_format: DXGI_FORMAT,
        host_format: Format,
        tex_id: TextureId,
        initial_state: GpuResourceState,
    ) -> Self {
        Self::new_with_reaper(
            base_addr,
            layout,
            query,
            guest_dxgi_format,
            host_format,
            tex_id,
            initial_state,
            Arc::new(XboxTextureStagingReaper::new_standalone()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_reaper(
        base_addr: usize,
        layout: XboxTextureLayout,
        query: VirtualAllocationQueryCallback,
        guest_dxgi_format: DXGI_FORMAT,
        host_format: Format,
        tex_id: TextureId,
        initial_state: GpuResourceState,
        reaper: Arc<XboxTextureStagingReaper>,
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
            upload_count: AtomicU32::new(0),
            clean_submit_streak: AtomicU32::new(0),
            has_pending: AtomicBool::new(false),
            in_dormant: AtomicBool::new(false),
            dormant_wake: OnceLock::new(),
            destroyed: AtomicBool::new(false),
            #[cfg(test)]
            detile_count: AtomicUsize::new(0),
            tracked_states: Mutex::new(vec![initial_state; count]),
            reaper,
            upload_state: Mutex::new(XboxTextureUploadState::default()),
        }
    }

    /// Attach the owning [`super::UploadTracker`]'s dormant-reactivation flag.
    #[inline]
    pub(crate) fn set_dormant_wake(&self, flag: &Arc<AtomicBool>) {
        let _ = self.dormant_wake.set(Arc::clone(flag));
    }

    /// Return `true` when this backing has a dormant-reactivation flag attached.
    #[inline]
    pub(crate) fn has_dormant_wake(&self) -> bool {
        self.dormant_wake.get().is_some()
    }

    /// Record whether this backing currently sits in `UploadTracker`'s dormant list.
    #[inline]
    pub(crate) fn set_in_dormant(&self, dormant: bool) {
        self.in_dormant.store(dormant, Ordering::Release);
    }

    /// Signal the owning `UploadTracker` to reactivate this backing if it is currently dormant.
    #[inline]
    pub(crate) fn wake_from_dormant(&self) {
        if self.in_dormant.load(Ordering::Acquire)
            && let Some(flag) = self.dormant_wake.get()
        {
            flag.store(true, Ordering::Release);
        }
    }

    /// Estimated guest bytes covered by still-unpopulated tiled subresources.
    pub(crate) fn pending_scan_bytes(&self) -> u64 {
        if !self.has_pending.load(Ordering::Acquire) {
            return 0;
        }
        let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        st.pending_unpopulated
            .iter()
            .filter_map(|&idx| self.layout.subresources.get(idx))
            .fold(0u64, |acc, sub| acc.saturating_add(sub.size as u64))
    }

    #[cfg(test)]
    pub(crate) fn has_last_flushed(&self) -> bool {
        self.upload_state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .last_flushed
            .is_some()
    }

    #[cfg(test)]
    pub(crate) fn mark_pending_for_test(&self, subs: Vec<usize>) {
        let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        let has = !subs.is_empty();
        st.pending_unpopulated = subs;
        self.has_pending.store(has, Ordering::Release);
        if has {
            self.wake_from_dormant();
        }
    }

    #[cfg(test)]
    pub(crate) fn detile_count(&self) -> usize {
        self.detile_count.load(Ordering::Acquire)
    }

    /// Return the shared staging reaper attached to this backing.
    #[inline]
    pub(crate) fn reaper(&self) -> &Arc<XboxTextureStagingReaper> {
        &self.reaper
    }

    /// Return `true` once the owning host texture is destroyed or marked torn down.
    pub(crate) fn is_destroyed(&self) -> bool {
        self.destroyed.load(Ordering::Acquire)
    }

    /// Return `true` when this tiled backing still has unpopulated subresources awaiting upload.
    #[inline]
    pub(crate) fn has_pending_unpopulated(&self) -> bool {
        self.has_pending.load(Ordering::Acquire)
    }

    /// Return the number of consecutive clean dirty-subresource compares since the last upload
    /// or `Map`/`Unmap`.
    #[inline]
    pub(crate) fn clean_submit_streak(&self) -> u32 {
        self.clean_submit_streak.load(Ordering::Acquire)
    }

    /// Record a completed clean dirty-subresource compare (saturating at `u32::MAX`).
    #[inline]
    pub(crate) fn record_clean_scan(&self) {
        let _ =
            self.clean_submit_streak
                .try_update(Ordering::AcqRel, Ordering::Acquire, |streak| {
                    streak.checked_add(1)
                });
    }

    /// Reset the clean-scan streak so the backing remains on the hot every-submit scan path.
    #[inline]
    pub(crate) fn record_dirty_upload(&self) {
        self.clean_submit_streak.store(0, Ordering::Release);
    }

    /// Record a completed staging upload (saturating at `u32::MAX`).
    #[inline]
    fn record_completed_upload(&self) {
        let _ = self
            .upload_count
            .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                count.checked_add(1)
            });
    }

    /// Return `true` when this backing has been dynamically updated (either `Map()` was called
    /// or more than one upload submission completed after creation).
    #[inline]
    pub(crate) fn is_dynamic(&self) -> bool {
        self.ever_mapped.load(Ordering::Acquire) || self.upload_count.load(Ordering::Acquire) >= 2
    }

    /// Return the clean-submit streak threshold before cold round-robin demotion for this backing.
    #[inline]
    pub(crate) fn cold_streak_threshold(&self) -> u32 {
        if self.is_dynamic() {
            DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD
        } else {
            LINEAR_COLD_STREAK_THRESHOLD
        }
    }

    /// Mark this backing destroyed so weak tracker entries never issue uploads against it.
    pub(crate) fn mark_destroyed(&self) {
        let _st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        self.destroyed.store(true, Ordering::Release);
        self.has_pending.store(false, Ordering::Release);
        self.wake_from_dormant();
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

    /// Return the safe contiguous committed readable guest byte length (up to `layout.total_size`).
    ///
    /// Linear textures require the full range; tiled textures allow a shorter prefix so
    /// trailing tile-alignment padding past an allocation boundary never drops valid data or
    /// causes out-of-bounds reads.
    pub(crate) fn readable_guest_len(&self) -> usize {
        if self.layout.total_size == 0 {
            return 0;
        }
        if self.layout.is_tiled() {
            committed_readable_prefix_len(
                &self.query,
                self.base_addr as u64,
                self.layout.total_size as u64,
            )
        } else if is_committed_readable_guest_range(
            &self.query,
            self.base_addr as u64,
            self.layout.total_size as u64,
        ) {
            self.layout.total_size
        } else {
            0
        }
    }

    pub(super) fn subresource_has_nonzero(&self, guest_bytes: &[u8], sub_idx: usize) -> bool {
        let Some(sub) = self.layout.subresources.get(sub_idx) else {
            return false;
        };
        if let Some(mode) = self.layout.swizzle_mode {
            let width_el = sub.row_bytes / self.layout.block_bytes;
            if !self.layout.is_3d
                && !sub.in_mip_tail
                && width_el == sub.padded_width
                && sub.rows == sub.padded_height
                && let Some(end) = sub.offset.checked_add(sub.size)
                && end <= guest_bytes.len()
            {
                return has_any_nonzero_byte(&guest_bytes[sub.offset..end]);
            }
            if self.layout.is_3d {
                let params = DetileParams3d {
                    mode,
                    elem_bytes: self.layout.block_bytes,
                    width_el,
                    height_el: sub.rows,
                    depth: sub.depth,
                    padded_width_el: sub.padded_width,
                    slice_stride: sub.slice_stride,
                    macro_block_offset: sub.macro_block_offset,
                    tail_coord_x: sub.mip_tail_coord_x,
                    tail_coord_y: sub.mip_tail_coord_y,
                    tail_coord_z: sub.mip_tail_coord_z,
                };
                if let Some(cover) = covering_byte_range_3d(params, guest_bytes.len())
                    && !has_any_nonzero_byte(&guest_bytes[cover])
                {
                    return false;
                }
                subresource_has_nonzero_3d(params, guest_bytes)
            } else {
                let params = DetileParams2d {
                    mode,
                    elem_bytes: self.layout.block_bytes,
                    width_el,
                    height_el: sub.rows,
                    padded_width_el: sub.padded_width,
                    base_offset: sub.offset,
                    tail_coord_x: sub.mip_tail_coord_x,
                    tail_coord_y: sub.mip_tail_coord_y,
                };
                if let Some(cover) = covering_byte_range_2d(params, guest_bytes.len())
                    && !has_any_nonzero_byte(&guest_bytes[cover])
                {
                    return false;
                }
                subresource_has_nonzero_2d(params, guest_bytes)
            }
        } else {
            let end = sub.offset.saturating_add(sub.size);
            if end > guest_bytes.len() {
                return false;
            }
            has_any_nonzero_byte(&guest_bytes[sub.offset..end])
        }
    }

    fn snapshot_subresource(&self, guest_bytes: &[u8], sub_idx: usize) -> Vec<u8> {
        let sub = &self.layout.subresources[sub_idx];
        if let Some(mode) = self.layout.swizzle_mode {
            #[cfg(test)]
            self.detile_count.fetch_add(1, Ordering::AcqRel);
            let mut out = vec![0u8; sub.logical_size];
            if self.layout.is_3d {
                detile_subresource_3d(
                    DetileParams3d {
                        mode,
                        elem_bytes: self.layout.block_bytes,
                        width_el: sub.row_bytes / self.layout.block_bytes,
                        height_el: sub.rows,
                        depth: sub.depth,
                        padded_width_el: sub.padded_width,
                        slice_stride: sub.slice_stride,
                        macro_block_offset: sub.macro_block_offset,
                        tail_coord_x: sub.mip_tail_coord_x,
                        tail_coord_y: sub.mip_tail_coord_y,
                        tail_coord_z: sub.mip_tail_coord_z,
                    },
                    guest_bytes,
                    &mut out,
                );
            } else {
                detile_subresource_2d(
                    DetileParams2d {
                        mode,
                        elem_bytes: self.layout.block_bytes,
                        width_el: sub.row_bytes / self.layout.block_bytes,
                        height_el: sub.rows,
                        padded_width_el: sub.padded_width,
                        base_offset: sub.offset,
                        tail_coord_x: sub.mip_tail_coord_x,
                        tail_coord_y: sub.mip_tail_coord_y,
                    },
                    guest_bytes,
                    &mut out,
                );
            }
            out
        } else {
            guest_bytes[sub.offset..sub.offset + sub.size].to_vec()
        }
    }

    /// Perform the one-time creation scan for an Xbox texture backing.
    ///
    /// For linear textures, uploads all subresources if any byte is non-zero.
    /// For tiled textures, checks each subresource individually: already-populated subresources
    /// upload immediately (avoiding any future submit-time scans), while zero or unreadable
    /// subresources are recorded in `pending_unpopulated` when `track_pending_if_zero` is true.
    pub(crate) fn upload_initial_or_mark_pending(
        &self,
        host: &Arc<dyn HostGpu>,
        allow_initial_upload: bool,
        track_pending_if_zero: bool,
    ) -> u64 {
        if self.destroyed.load(Ordering::Acquire) {
            return 0;
        }
        let sub_count = self.layout.subresources.len();
        if !self.layout.is_tiled() {
            if !allow_initial_upload {
                return 0;
            }
            let readable_len = self.readable_guest_len();
            if readable_len == 0 {
                return 0;
            }
            // SAFETY: `readable_guest_len` verified `[base_addr .. base_addr + readable_len)` is
            // committed, readable, and bounded by `isize::MAX`.
            let guest_bytes =
                unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
            if has_any_nonzero_byte(guest_bytes) {
                let all_subs: Vec<usize> = (0..sub_count).collect();
                return self.upload_subresources(host, &all_subs).unwrap_or(0);
            }
            return 0;
        }

        if !allow_initial_upload {
            return 0;
        }
        let readable_len = self.readable_guest_len();
        if readable_len == 0 {
            if track_pending_if_zero && sub_count > 0 {
                let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
                st.pending_unpopulated = (0..sub_count).collect();
                self.has_pending.store(true, Ordering::Release);
            }
            return 0;
        }
        // SAFETY: `readable_guest_len` verified `[base_addr .. base_addr + readable_len)` is
        // committed, readable, and bounded by `isize::MAX`.
        let guest_bytes =
            unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
        let mut nonzero = Vec::new();
        let mut zero = Vec::new();
        for idx in 0..sub_count {
            if self.subresource_has_nonzero(guest_bytes, idx) {
                nonzero.push(idx);
            } else {
                zero.push(idx);
            }
        }
        if track_pending_if_zero && !zero.is_empty() {
            let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            st.pending_unpopulated = zero;
            self.has_pending.store(true, Ordering::Release);
            self.wake_from_dormant();
        }
        if nonzero.is_empty() {
            0
        } else {
            self.upload_subresources(host, &nonzero).unwrap_or(0)
        }
    }

    fn compute_staging_plans(
        &self,
        valid_subs: &[usize],
    ) -> GpuResult<(Vec<SubresourceStagingPlan>, u64, u64, bool)> {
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

        let mut plans = Vec::with_capacity(valid_subs.len());
        let mut staging_total = 0u64;
        for &sub_idx in valid_subs {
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
            plans.push(SubresourceStagingPlan {
                sub_idx,
                buffer_offset,
                dst_row_bytes,
                dst_row_pitch,
                dst_slice_pitch,
            });
        }
        Ok((plans, staging_total, dst_offset_align, unpack_b4g4r4a4))
    }

    fn write_snapshot_to_mapped(
        &self,
        mapped: &mut gantry_host_api::resource::MappedRange<'_>,
        base_offset: u64,
        plan: &SubresourceStagingPlan,
        snap: &[u8],
        is_tiled: bool,
        unpack_b4g4r4a4: bool,
        unpack_row: &mut Vec<u8>,
    ) -> GpuResult<()> {
        let sub = &self.layout.subresources[plan.sub_idx];
        let src_row_pitch = if is_tiled {
            sub.row_bytes
        } else {
            sub.row_pitch
        };
        let src_slice_2d_size = if is_tiled {
            (sub.row_bytes as usize).saturating_mul(sub.rows as usize)
        } else {
            sub.slice_2d_size
        };
        if !unpack_b4g4r4a4 && plan.dst_row_pitch == src_row_pitch {
            return mapped.write(base_offset + plan.buffer_offset, snap);
        }
        if unpack_b4g4r4a4 {
            unpack_row.resize(plan.dst_row_bytes as usize, 0);
        }
        for z in 0..u64::from(sub.depth) {
            for y in 0..u64::from(sub.rows) {
                let src_off = (z as usize)
                    .saturating_mul(src_slice_2d_size)
                    .saturating_add((y as usize).saturating_mul(src_row_pitch as usize));
                let src_end = src_off + sub.row_bytes as usize;
                let dst_off = base_offset
                    + plan.buffer_offset
                    + z * u64::from(plan.dst_slice_pitch)
                    + y * u64::from(plan.dst_row_pitch);
                if unpack_b4g4r4a4 {
                    unpack_b4g4r4a4_to_b8g8r8a8(&snap[src_off..src_end], unpack_row);
                    mapped.write(dst_off, unpack_row)?;
                } else {
                    mapped.write(dst_off, &snap[src_off..src_end])?;
                }
            }
        }
        Ok(())
    }

    fn collect_barriers_and_copies(
        &self,
        staging_id: BufferId,
        base_offset: u64,
        plans: &[SubresourceStagingPlan],
        pre_barriers: &mut Vec<Barrier>,
        post_barriers: &mut Vec<Barrier>,
        copies: &mut Vec<BufferTextureCopy>,
    ) -> Vec<usize> {
        let mut undefined_indices = Vec::new();
        let states = self
            .tracked_states
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        for plan in plans {
            let sub = &self.layout.subresources[plan.sub_idx];
            let cur = states
                .get(plan.sub_idx)
                .copied()
                .unwrap_or(GpuResourceState::Common);
            let range = SubresourceRange {
                aspect: TextureAspect::Color,
                base_mip: sub.mip,
                mip_count: 1,
                base_layer: sub.array_slice,
                layer_count: 1,
            };
            if cur != GpuResourceState::CopyDest {
                pre_barriers.push(Barrier::texture(
                    self.tex_id,
                    range,
                    cur,
                    GpuResourceState::CopyDest,
                ));
                let restore = if cur == GpuResourceState::Undefined {
                    undefined_indices.push(plan.sub_idx);
                    GpuResourceState::Common
                } else {
                    cur
                };
                post_barriers.push(Barrier::texture(
                    self.tex_id,
                    range,
                    GpuResourceState::CopyDest,
                    restore,
                ));
            }
            copies.push(BufferTextureCopy {
                buffer: staging_id,
                buffer_offset: base_offset + plan.buffer_offset,
                row_pitch: plan.dst_row_pitch,
                slice_pitch: plan.dst_slice_pitch,
                texture: TextureSubresource {
                    texture: self.tex_id,
                    subresource: range,
                    offset: Offset3::ZERO,
                },
                extent: Extent3::new(sub.width, sub.height, sub.depth),
            });
        }
        undefined_indices
    }

    fn invalidate_last_flushed(&self) {
        let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        st.last_flushed = None;
    }

    fn commit_uploaded_snapshots(
        &self,
        ticket: u64,
        undefined_indices: &[usize],
        valid_subs: &[usize],
        snapshots: Vec<(usize, Vec<u8>)>,
    ) -> u64 {
        let is_tiled = self.layout.is_tiled();
        let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        st.last_submitted_value = st.last_submitted_value.max(ticket);
        if !undefined_indices.is_empty() {
            let mut states = self
                .tracked_states
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            for &sub_idx in undefined_indices {
                if let Some(slot) = states.get_mut(sub_idx)
                    && *slot == GpuResourceState::Undefined
                {
                    *slot = GpuResourceState::Common;
                }
            }
        }
        let keep_last_flushed = !is_tiled
            || self.ever_mapped.load(Ordering::Acquire)
            || self.map_count.load(Ordering::Acquire) > 0;
        let mut total_guest_bytes = 0u64;
        if keep_last_flushed {
            let snap_len = if is_tiled {
                self.layout.logical_total_size
            } else {
                self.layout.total_size
            };
            let prev = st.last_flushed.get_or_insert_with(|| vec![0u8; snap_len]);
            if prev.len() != snap_len {
                *prev = vec![0u8; snap_len];
            }
            for (sub_idx, snap) in snapshots {
                let sub = &self.layout.subresources[sub_idx];
                let (dst_off, dst_size) = if is_tiled {
                    (sub.logical_offset, sub.logical_size)
                } else {
                    (sub.offset, sub.size)
                };
                prev[dst_off..dst_off + dst_size].copy_from_slice(&snap);
                total_guest_bytes = total_guest_bytes.saturating_add(dst_size as u64);
            }
        } else {
            for (sub_idx, _) in snapshots {
                let sub = &self.layout.subresources[sub_idx];
                total_guest_bytes = total_guest_bytes.saturating_add(sub.logical_size as u64);
            }
        }
        if !st.pending_unpopulated.is_empty() {
            st.pending_unpopulated
                .retain(|idx| valid_subs.binary_search(idx).is_err());
            self.has_pending
                .store(!st.pending_unpopulated.is_empty(), Ordering::Release);
        }
        if total_guest_bytes > 0 {
            self.record_dirty_upload();
            self.record_completed_upload();
        }
        total_guest_bytes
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
        self.upload_subresources_with_snapshots(host, subresources, None)
    }

    /// Internal variant of [`Self::upload_subresources`] accepting pre-detiled snapshots from
    /// [`Self::upload_dirty_subresources`] so dirty tiled subresources are detiled only once.
    pub(crate) fn upload_subresources_with_snapshots(
        &self,
        host: &Arc<dyn HostGpu>,
        subresources: &[usize],
        pre_detiled: Option<Vec<(usize, Vec<u8>)>>,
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

        let readable_len = if pre_detiled.is_some() {
            self.layout.total_size
        } else {
            let len = self.readable_guest_len();
            if len == 0 {
                return Ok(0);
            }
            len
        };
        let is_tiled = self.layout.is_tiled();
        let (plans, staging_total, _dst_offset_align, unpack_b4g4r4a4) =
            self.compute_staging_plans(&valid_subs)?;
        if staging_total == 0 {
            return Ok(0);
        }

        let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        if self.destroyed.load(Ordering::Acquire) {
            return Ok(0);
        }
        let Some(fence) = self.reaper.ensure_fence_and_reap(host)? else {
            return Ok(0);
        };

        let (staging_id, staging_capacity) = self
            .reaper
            .acquire_staging_buffer(host.as_ref(), staging_total)?;

        let in_place_linear = pre_detiled.is_none() && !is_tiled && !unpack_b4g4r4a4;
        let mut snapshots: Vec<(usize, Vec<u8>)> = Vec::new();
        if in_place_linear {
            // SAFETY: `readable_guest_len` verified `[base_addr .. base_addr + readable_len)` is
            // committed, readable, and bounded by `isize::MAX`.
            let guest_bytes =
                unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
            let snap_len = self.layout.total_size;
            let prev = st.last_flushed.get_or_insert_with(|| vec![0u8; snap_len]);
            if prev.len() != snap_len {
                *prev = vec![0u8; snap_len];
            }
            for plan in &plans {
                let sub = &self.layout.subresources[plan.sub_idx];
                let range = sub.offset..sub.offset + sub.size;
                prev[range.clone()].copy_from_slice(&guest_bytes[range]);
            }
        } else if let Some(provided) = pre_detiled {
            snapshots = provided;
            snapshots.sort_unstable_by_key(|(idx, _)| *idx);
        } else {
            // SAFETY: `readable_guest_len` verified `[base_addr .. base_addr + readable_len)` is
            // committed, readable, and bounded by `isize::MAX`.
            let guest_bytes =
                unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
            snapshots.reserve(plans.len());
            for plan in &plans {
                snapshots.push((
                    plan.sub_idx,
                    self.snapshot_subresource(guest_bytes, plan.sub_idx),
                ));
            }
        }

        let write_res = host
            .map_buffer(staging_id, 0, staging_total)
            .and_then(|mut mapped| {
                let mut r = Ok(());
                let mut unpack_row = Vec::new();
                let prev_slice = if in_place_linear {
                    st.last_flushed.as_deref()
                } else {
                    None
                };
                for (plan_idx, plan) in plans.iter().enumerate() {
                    let sub = &self.layout.subresources[plan.sub_idx];
                    let snap: &[u8] = if let Some(prev) = prev_slice {
                        &prev[sub.offset..sub.offset + sub.size]
                    } else {
                        snapshots[plan_idx].1.as_slice()
                    };
                    if let Err(e) = self.write_snapshot_to_mapped(
                        &mut mapped,
                        0,
                        plan,
                        snap,
                        is_tiled,
                        unpack_b4g4r4a4,
                        &mut unpack_row,
                    ) {
                        r = Err(e);
                        break;
                    }
                }
                host.unmap_buffer(mapped);
                r
            });
        if let Err(e) = write_res {
            if in_place_linear {
                st.last_flushed = None;
            }
            host.destroy_buffer(staging_id);
            return Err(e);
        }

        let mut pre_barriers = Vec::new();
        let mut post_barriers = Vec::new();
        let mut copies = Vec::with_capacity(plans.len());
        let undefined_indices = self.collect_barriers_and_copies(
            staging_id,
            0,
            &plans,
            &mut pre_barriers,
            &mut post_barriers,
            &mut copies,
        );

        let cmd = match host.create_command_list(CommandListKind::Graphics) {
            Ok(c) => c,
            Err(e) => {
                if in_place_linear {
                    st.last_flushed = None;
                }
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
            if in_place_linear {
                st.last_flushed = None;
            }
            host.destroy_command_list(cmd);
            host.destroy_buffer(staging_id);
            return Err(e);
        }

        let ticket = match self.reaper.submit_staging(
            host.as_ref(),
            fence,
            cmd,
            staging_id,
            staging_capacity,
        ) {
            Ok(Some(ticket)) => ticket,
            Ok(None) => {
                if in_place_linear {
                    st.last_flushed = None;
                }
                return Ok(0);
            }
            Err(e) => {
                if in_place_linear {
                    st.last_flushed = None;
                }
                return Err(e);
            }
        };
        st.last_submitted_value = ticket;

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

        let keep_last_flushed = !is_tiled
            || self.ever_mapped.load(Ordering::Acquire)
            || self.map_count.load(Ordering::Acquire) > 0;
        let mut total_guest_bytes = 0u64;
        if in_place_linear {
            for plan in &plans {
                let sub = &self.layout.subresources[plan.sub_idx];
                total_guest_bytes = total_guest_bytes.saturating_add(sub.size as u64);
            }
        } else if keep_last_flushed {
            let snap_len = if is_tiled {
                self.layout.logical_total_size
            } else {
                self.layout.total_size
            };
            let prev = st.last_flushed.get_or_insert_with(|| vec![0u8; snap_len]);
            if prev.len() != snap_len {
                *prev = vec![0u8; snap_len];
            }
            for (sub_idx, snap) in snapshots {
                let sub = &self.layout.subresources[sub_idx];
                let (dst_off, dst_size) = if is_tiled {
                    (sub.logical_offset, sub.logical_size)
                } else {
                    (sub.offset, sub.size)
                };
                prev[dst_off..dst_off + dst_size].copy_from_slice(&snap);
                total_guest_bytes = total_guest_bytes.saturating_add(dst_size as u64);
            }
        } else {
            for (sub_idx, _) in snapshots {
                let sub = &self.layout.subresources[sub_idx];
                total_guest_bytes = total_guest_bytes.saturating_add(sub.logical_size as u64);
            }
        }
        if !st.pending_unpopulated.is_empty() {
            st.pending_unpopulated
                .retain(|idx| valid_subs.binary_search(idx).is_err());
            self.has_pending
                .store(!st.pending_unpopulated.is_empty(), Ordering::Release);
        }
        if total_guest_bytes > 0 {
            self.record_dirty_upload();
            self.record_completed_upload();
        }

        Ok(total_guest_bytes)
    }

    /// Snapshot guest bytes for pending unpopulated tiled subresources (returning `None` if clean
    /// or unreadable) for either batched or direct submission.
    pub(crate) fn prepare_pending_upload(
        self: &Arc<Self>,
        host: &Arc<dyn HostGpu>,
        inline_trace: bool,
        owner_resource: Option<Arc<super::ResourceInner>>,
    ) -> GpuResult<Option<PreparedTextureUpload>> {
        if self.destroyed.load(Ordering::Acquire) {
            return Ok(None);
        }
        if !self.layout.is_tiled()
            || self.ever_mapped.load(Ordering::Acquire)
            || self.map_count.load(Ordering::Acquire) > 0
        {
            return self.prepare_dirty_upload(host, inline_trace, owner_resource);
        }
        if !self.has_pending.load(Ordering::Acquire) {
            return Ok(None);
        }
        let readable_len = self.readable_guest_len();
        if readable_len == 0 {
            return Ok(None);
        }
        let newly_populated: Vec<usize> = {
            let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            if self.destroyed.load(Ordering::Acquire) || st.pending_unpopulated.is_empty() {
                self.has_pending.store(false, Ordering::Release);
                return Ok(None);
            }
            // SAFETY: `readable_guest_len` verified `[base_addr .. base_addr + readable_len)` is
            // committed, readable, and bounded by `isize::MAX`.
            let guest_bytes =
                unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
            st.pending_unpopulated
                .iter()
                .copied()
                .filter(|&idx| self.subresource_has_nonzero(guest_bytes, idx))
                .collect()
        };
        if newly_populated.is_empty() {
            self.record_clean_scan();
            return Ok(None);
        }
        self.prepare_upload_from_subs(host, &newly_populated, None, inline_trace, owner_resource)
    }

    /// Compare guest UMA memory against the last flushed snapshot (detiling tiled subresources
    /// ONCE) and return a [`PreparedTextureUpload`] ready for [`TextureUploadBatch`], or `None`
    /// when all subresources are clean or unreadable.
    pub(crate) fn prepare_dirty_upload(
        self: &Arc<Self>,
        host: &Arc<dyn HostGpu>,
        inline_trace: bool,
        owner_resource: Option<Arc<super::ResourceInner>>,
    ) -> GpuResult<Option<PreparedTextureUpload>> {
        if self.destroyed.load(Ordering::Acquire) {
            return Ok(None);
        }
        let readable_len = self.readable_guest_len();
        if readable_len == 0 {
            return Ok(None);
        }
        let is_tiled = self.layout.is_tiled();
        let snap_len = if is_tiled {
            self.layout.logical_total_size
        } else {
            self.layout.total_size
        };
        let (dirty_subs, pre_detiled): (Vec<usize>, Option<Vec<(usize, Vec<u8>)>>) = {
            let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            if self.destroyed.load(Ordering::Acquire) {
                return Ok(None);
            }
            // SAFETY: `readable_guest_len` verified `[base_addr .. base_addr + readable_len)` is
            // committed, readable, and bounded by `isize::MAX`.
            let guest_bytes =
                unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
            match st.last_flushed.as_ref() {
                Some(prev) if prev.len() == snap_len => {
                    if is_tiled {
                        let mut subs = Vec::new();
                        let mut snaps = Vec::new();
                        for (idx, sub) in self.layout.subresources.iter().enumerate() {
                            let detiled = self.snapshot_subresource(guest_bytes, idx);
                            let range = sub.logical_offset..sub.logical_offset + sub.logical_size;
                            if detiled.as_slice() != &prev[range] {
                                subs.push(idx);
                                snaps.push((idx, detiled));
                            }
                        }
                        if subs.is_empty() {
                            self.record_clean_scan();
                            return Ok(None);
                        }
                        (subs, Some(snaps))
                    } else {
                        let subs: Vec<usize> = self
                            .layout
                            .subresources
                            .iter()
                            .enumerate()
                            .filter_map(|(idx, sub)| {
                                let range = sub.offset..sub.offset + sub.size;
                                (guest_bytes[range.clone()] != prev[range]).then_some(idx)
                            })
                            .collect();
                        if subs.is_empty() {
                            self.record_clean_scan();
                            return Ok(None);
                        }
                        (subs, None)
                    }
                }
                _ => {
                    let subs: Vec<usize> = (0..self.layout.subresources.len())
                        .filter(|&idx| self.subresource_has_nonzero(guest_bytes, idx))
                        .collect();
                    if subs.is_empty() {
                        self.record_clean_scan();
                        return Ok(None);
                    }
                    (subs, None)
                }
            }
        };
        self.prepare_upload_from_subs(host, &dirty_subs, pre_detiled, inline_trace, owner_resource)
    }

    pub(crate) fn prepare_upload_from_subs(
        self: &Arc<Self>,
        host: &Arc<dyn HostGpu>,
        subresources: &[usize],
        pre_detiled: Option<Vec<(usize, Vec<u8>)>>,
        inline_trace: bool,
        owner_resource: Option<Arc<super::ResourceInner>>,
    ) -> GpuResult<Option<PreparedTextureUpload>> {
        if self.destroyed.load(Ordering::Acquire) || subresources.is_empty() {
            return Ok(None);
        }
        let total_subs = self.layout.subresources.len();
        let mut valid_subs: Vec<usize> = subresources
            .iter()
            .copied()
            .filter(|&idx| idx < total_subs)
            .collect();
        if valid_subs.is_empty() {
            return Ok(None);
        }
        valid_subs.sort_unstable();
        valid_subs.dedup();
        let (plans, staging_total, dst_offset_align, unpack_b4g4r4a4) =
            self.compute_staging_plans(&valid_subs)?;
        if staging_total == 0 {
            return Ok(None);
        }
        let snapshots = if let Some(mut provided) = pre_detiled {
            provided.sort_unstable_by_key(|(idx, _)| *idx);
            provided
        } else {
            let readable_len = self.readable_guest_len();
            if readable_len == 0 {
                return Ok(None);
            }
            // SAFETY: `readable_guest_len` verified `[base_addr .. base_addr + readable_len)` is
            // committed, readable, and bounded by `isize::MAX`.
            let guest_bytes =
                unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
            plans
                .iter()
                .map(|plan| {
                    (
                        plan.sub_idx,
                        self.snapshot_subresource(guest_bytes, plan.sub_idx),
                    )
                })
                .collect()
        };
        Ok(Some(PreparedTextureUpload {
            backing: Arc::clone(self),
            host: Arc::clone(host),
            valid_subs,
            plans,
            snapshots,
            staging_total,
            dst_offset_align,
            unpack_b4g4r4a4,
            inline_trace,
            owner_resource,
        }))
    }

    /// For tiled textures with pending unpopulated subresources (and not mapped), scan ONLY those
    /// still-unpopulated subresources and upload any that have become non-zero.
    ///
    /// Returns `Ok(0)` with zero guest reads once all pending subresources have been populated.
    /// Linear textures and mapped tiled textures delegate to [`Self::upload_dirty_subresources`].
    pub(crate) fn upload_pending_subresources(&self, host: &Arc<dyn HostGpu>) -> GpuResult<u64> {
        if self.destroyed.load(Ordering::Acquire) {
            return Ok(0);
        }
        if !self.layout.is_tiled()
            || self.ever_mapped.load(Ordering::Acquire)
            || self.map_count.load(Ordering::Acquire) > 0
        {
            return self.upload_dirty_subresources(host);
        }
        if !self.has_pending.load(Ordering::Acquire) {
            return Ok(0);
        }
        let readable_len = self.readable_guest_len();
        if readable_len == 0 {
            return Ok(0);
        }
        let newly_populated: Vec<usize> = {
            let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            if self.destroyed.load(Ordering::Acquire) || st.pending_unpopulated.is_empty() {
                self.has_pending.store(false, Ordering::Release);
                return Ok(0);
            }
            // SAFETY: `readable_guest_len` verified `[base_addr .. base_addr + readable_len)` is
            // committed, readable, and bounded by `isize::MAX`.
            let guest_bytes =
                unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
            st.pending_unpopulated
                .iter()
                .copied()
                .filter(|&idx| self.subresource_has_nonzero(guest_bytes, idx))
                .collect()
        };
        if newly_populated.is_empty() {
            self.record_clean_scan();
            return Ok(0);
        }
        self.upload_subresources(host, &newly_populated)
    }

    /// Compare guest UMA memory against the last flushed snapshot (or check for any non-zero byte
    /// when never flushed) and asynchronously upload only dirty subresources.
    ///
    /// Detiles dirty tiled subresources ONCE and passes the pre-detiled snapshots into
    /// [`Self::upload_subresources_with_snapshots`]. Never holds `upload_state` across upload
    /// submission. Returns `0` with zero GPU work when the range is unreadable or all subresources
    /// are clean.
    pub(crate) fn upload_dirty_subresources(&self, host: &Arc<dyn HostGpu>) -> GpuResult<u64> {
        if self.destroyed.load(Ordering::Acquire) {
            return Ok(0);
        }
        let readable_len = self.readable_guest_len();
        if readable_len == 0 {
            return Ok(0);
        }
        let is_tiled = self.layout.is_tiled();
        let snap_len = if is_tiled {
            self.layout.logical_total_size
        } else {
            self.layout.total_size
        };
        let (dirty_subs, pre_detiled): (Vec<usize>, Option<Vec<(usize, Vec<u8>)>>) = {
            let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            if self.destroyed.load(Ordering::Acquire) {
                return Ok(0);
            }
            // SAFETY: `readable_guest_len` verified `[base_addr .. base_addr + readable_len)` is
            // committed, readable, and bounded by `isize::MAX`.
            let guest_bytes =
                unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
            match st.last_flushed.as_ref() {
                Some(prev) if prev.len() == snap_len => {
                    if is_tiled {
                        let mut subs = Vec::new();
                        let mut snaps = Vec::new();
                        for (idx, sub) in self.layout.subresources.iter().enumerate() {
                            let detiled = self.snapshot_subresource(guest_bytes, idx);
                            let range = sub.logical_offset..sub.logical_offset + sub.logical_size;
                            if detiled.as_slice() != &prev[range] {
                                subs.push(idx);
                                snaps.push((idx, detiled));
                            }
                        }
                        if subs.is_empty() {
                            self.record_clean_scan();
                            return Ok(0);
                        }
                        (subs, Some(snaps))
                    } else {
                        let subs: Vec<usize> = self
                            .layout
                            .subresources
                            .iter()
                            .enumerate()
                            .filter_map(|(idx, sub)| {
                                let range = sub.offset..sub.offset + sub.size;
                                (guest_bytes[range.clone()] != prev[range]).then_some(idx)
                            })
                            .collect();
                        if subs.is_empty() {
                            self.record_clean_scan();
                            return Ok(0);
                        }
                        (subs, None)
                    }
                }
                _ => {
                    let subs: Vec<usize> = (0..self.layout.subresources.len())
                        .filter(|&idx| self.subresource_has_nonzero(guest_bytes, idx))
                        .collect();
                    if subs.is_empty() {
                        self.record_clean_scan();
                        return Ok(0);
                    }
                    (subs, None)
                }
            }
        };
        self.upload_subresources_with_snapshots(host, &dirty_subs, pre_detiled)
    }

    /// Wait for any pending upload submissions owned by this backing and destroy staging buffers.
    ///
    /// For a shared device-wide reaper, waits only up to this backing's `last_submitted_value`
    /// without destroying the shared fence (`DeviceState::drop` drains and destroys it). For a
    /// standalone test reaper, drains and destroys its fence as well.
    ///
    /// Returns `true` when the owning texture may be safely destroyed, or `false` if waiting
    /// failed so the caller must leave the texture alive.
    pub(crate) fn destroy_host_resources(&self, host: &dyn HostGpu) -> bool {
        let last_val = {
            let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            self.destroyed.store(true, Ordering::Release);
            self.has_pending.store(false, Ordering::Release);
            st.last_submitted_value
        };
        if !self.reaper.is_shared() {
            self.reaper.drain_and_destroy(host)
        } else if last_val == 0 {
            true
        } else {
            self.reaper.wait_for_ticket(host, last_val)
        }
    }
}

struct SubresourceStagingPlan {
    sub_idx: usize,
    buffer_offset: u64,
    dst_row_bytes: u32,
    dst_row_pitch: u32,
    dst_slice_pitch: u32,
}

/// Self-contained prepared upload snapshot for a single Xbox texture, ready to be bump-allocated
/// and submitted in a shared [`TextureUploadBatch`].
pub(crate) struct PreparedTextureUpload {
    pub(crate) backing: Arc<XboxTextureGuestBacking>,
    host: Arc<dyn HostGpu>,
    valid_subs: Vec<usize>,
    plans: Vec<SubresourceStagingPlan>,
    snapshots: Vec<(usize, Vec<u8>)>,
    staging_total: u64,
    dst_offset_align: u64,
    unpack_b4g4r4a4: bool,
    inline_trace: bool,
    owner_resource: Option<Arc<super::ResourceInner>>,
}

/// Accumulates [`PreparedTextureUpload`] entries across one `UploadTracker::flush_all_mapped`
/// pass, bump-allocates them into a single reusable staging buffer chunk (splitting only when a
/// chunk exceeds [`BATCH_STAGING_CHUNK_BYTES`]), records all barriers and copies into one command
/// list per chunk, and commits `last_flushed` / `pending_unpopulated` ONLY after the single
/// batched `submit` succeeds (invalidating all entries in the chunk on error).
pub(crate) struct TextureUploadBatch {
    chunk_limit: u64,
    entries: Vec<(PreparedTextureUpload, u64)>,
    chunk_bytes: u64,
}

impl TextureUploadBatch {
    pub(crate) fn new(chunk_limit: u64) -> Self {
        Self {
            chunk_limit: chunk_limit.max(1),
            entries: Vec::new(),
            chunk_bytes: 0,
        }
    }

    pub(crate) fn push<F>(&mut self, upload: PreparedTextureUpload, mut on_chunk: F)
    where
        F: FnMut(GpuResult<(u64, u64, u64)>),
    {
        if !self.entries.is_empty() {
            let same_host = Arc::ptr_eq(&self.entries[0].0.host, &upload.host)
                && Arc::ptr_eq(self.entries[0].0.backing.reaper(), upload.backing.reaper());
            let aligned_base = self
                .chunk_bytes
                .checked_next_multiple_of(upload.dst_offset_align);
            let fits = same_host
                && aligned_base
                    .and_then(|b| b.checked_add(upload.staging_total))
                    .is_some_and(|total| total <= self.chunk_limit);
            if !fits {
                on_chunk(self.flush_chunk());
            }
        }
        let base_offset = self
            .chunk_bytes
            .checked_next_multiple_of(upload.dst_offset_align)
            .unwrap_or(self.chunk_bytes);
        let new_total = base_offset.saturating_add(upload.staging_total);
        self.chunk_bytes = new_total;
        self.entries.push((upload, base_offset));
        if self.chunk_bytes >= self.chunk_limit {
            on_chunk(self.flush_chunk());
        }
    }

    pub(crate) fn flush<F>(&mut self, mut on_chunk: F)
    where
        F: FnMut(GpuResult<(u64, u64, u64)>),
    {
        if !self.entries.is_empty() {
            on_chunk(self.flush_chunk());
        }
    }

    /// Returns `Ok((textures_uploaded, total_guest_bytes, largest_single_bytes))`.
    fn flush_chunk(&mut self) -> GpuResult<(u64, u64, u64)> {
        let entries = std::mem::take(&mut self.entries);
        let chunk_total = std::mem::take(&mut self.chunk_bytes);
        let live_entries: Vec<(PreparedTextureUpload, u64)> = entries
            .into_iter()
            .filter(|(e, _)| !e.backing.is_destroyed())
            .collect();
        if live_entries.is_empty() || chunk_total == 0 {
            return Ok((0, 0, 0));
        }

        let host = Arc::clone(&live_entries[0].0.host);
        let reaper = Arc::clone(live_entries[0].0.backing.reaper());

        let invalidate_all = |items: &[(PreparedTextureUpload, u64)]| {
            for (item, _) in items {
                item.backing.invalidate_last_flushed();
            }
        };

        let Some(fence) = (match reaper.ensure_fence_and_reap(&host) {
            Ok(f) => f,
            Err(e) => {
                invalidate_all(&live_entries);
                return Err(e);
            }
        }) else {
            return Ok((0, 0, 0));
        };

        let (staging_id, staging_capacity) =
            match reaper.acquire_staging_buffer(host.as_ref(), chunk_total) {
                Ok(pair) => pair,
                Err(e) => {
                    invalidate_all(&live_entries);
                    return Err(e);
                }
            };

        let write_res = host
            .map_buffer(staging_id, 0, chunk_total)
            .and_then(|mut mapped| {
                let mut r = Ok(());
                let mut unpack_row = Vec::new();
                'outer: for (entry, base_offset) in &live_entries {
                    let is_tiled = entry.backing.layout.is_tiled();
                    for (plan_idx, plan) in entry.plans.iter().enumerate() {
                        let snap = entry.snapshots[plan_idx].1.as_slice();
                        if let Err(e) = entry.backing.write_snapshot_to_mapped(
                            &mut mapped,
                            *base_offset,
                            plan,
                            snap,
                            is_tiled,
                            entry.unpack_b4g4r4a4,
                            &mut unpack_row,
                        ) {
                            r = Err(e);
                            break 'outer;
                        }
                    }
                }
                host.unmap_buffer(mapped);
                r
            });
        if let Err(e) = write_res {
            host.destroy_buffer(staging_id);
            invalidate_all(&live_entries);
            return Err(e);
        }

        let mut pre_barriers = Vec::new();
        let mut post_barriers = Vec::new();
        let mut copies = Vec::new();
        let mut undefined_per_entry: Vec<Vec<usize>> = Vec::with_capacity(live_entries.len());
        for (entry, base_offset) in &live_entries {
            let undef = entry.backing.collect_barriers_and_copies(
                staging_id,
                *base_offset,
                &entry.plans,
                &mut pre_barriers,
                &mut post_barriers,
                &mut copies,
            );
            undefined_per_entry.push(undef);
        }

        let cmd = match host.create_command_list(CommandListKind::Graphics) {
            Ok(c) => c,
            Err(e) => {
                host.destroy_buffer(staging_id);
                invalidate_all(&live_entries);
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
            invalidate_all(&live_entries);
            return Err(e);
        }

        let ticket =
            match reaper.submit_staging(host.as_ref(), fence, cmd, staging_id, staging_capacity) {
                Ok(Some(ticket)) => ticket,
                Ok(None) => return Ok((0, 0, 0)),
                Err(e) => {
                    invalidate_all(&live_entries);
                    return Err(e);
                }
            };

        let mut uploaded_count = 0u64;
        let mut total_bytes = 0u64;
        let mut largest_bytes = 0u64;
        for ((entry, _), undef) in live_entries.into_iter().zip(undefined_per_entry) {
            let bytes = entry.backing.commit_uploaded_snapshots(
                ticket,
                &undef,
                &entry.valid_subs,
                entry.snapshots,
            );
            if let Some(res) = entry.owner_resource
                && res.current_texture_state() == GpuResourceState::Undefined
                && entry.backing.tracked_state(0) == Some(GpuResourceState::Common)
            {
                res.set_tracked_texture_state(GpuResourceState::Common);
            }
            if bytes > 0 {
                let (w, h) = entry.backing.trace_dims();
                crate::trace::trace_xbox_uma_tex_flush(
                    crate::trace::opaque_texture_id(entry.backing.tex_id),
                    w,
                    h,
                    entry.backing.guest_dxgi_format,
                    bytes,
                    entry.inline_trace,
                );
                uploaded_count = uploaded_count.saturating_add(1);
                total_bytes = total_bytes.saturating_add(bytes);
                largest_bytes = largest_bytes.max(bytes);
            }
        }
        Ok((uploaded_count, total_bytes, largest_bytes))
    }
}
