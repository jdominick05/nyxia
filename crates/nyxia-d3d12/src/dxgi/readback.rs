use std::sync::{Arc, Mutex};
use std::time::Instant;

use gantry_host_api::command::{
    Barrier, BufferTextureCopy, CommandListKind, Extent3, Offset3, SubmitDesc, TextureSubresource,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
};
use gantry_host_api::{BufferId, CommandListId, FenceId, GpuError, GpuResult, HostGpu, TextureId};

use crate::types::D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;

use super::frame_sink::{FrameSink, PresentedFrame};

/// Number of staging slots in [`AsyncReadbackRing`].
pub(crate) const READBACK_RING_SLOTS: usize = 2;

/// Precomputed layout parameters for a 2D texture readback copy.
struct ReadbackLayout {
    width: u32,
    height: u32,
    format: Format,
    bpp: u32,
    row_bytes: usize,
    row_pitch: u32,
    slice_pitch: u64,
    slice_pitch_u32: u32,
    raw_len: usize,
}

impl ReadbackLayout {
    fn compute(width: u32, height: u32, format: Format) -> GpuResult<Self> {
        if width == 0 || height == 0 {
            return Err(GpuError::InvalidArgument(
                "readback texture dimensions must be non-zero",
            ));
        }
        let bpp = readback_bytes_per_pixel(format);
        let (row_bytes, row_pitch, slice_pitch) = compute_readback_layout(width, height, bpp)?;
        let slice_pitch_u32 = u32::try_from(slice_pitch)
            .map_err(|_| GpuError::InvalidArgument("readback slice pitch exceeds u32::MAX"))?;
        let raw_len = usize::try_from(slice_pitch)
            .map_err(|_| GpuError::InvalidArgument("readback slice pitch exceeds usize::MAX"))?;
        Ok(Self {
            width,
            height,
            format,
            bpp,
            row_bytes,
            row_pitch,
            slice_pitch,
            slice_pitch_u32,
            raw_len,
        })
    }
}

struct PendingReadback {
    fence_value: u64,
    layout: ReadbackLayout,
    frame_index: u64,
    elapsed_ms: f64,
    tex_id: TextureId,
    tex_state: ResourceState,
    presented_at: Instant,
}

/// Completed async readback frame paired with the opaque host texture ID, tracked state, and
/// presentation timestamp observed when the readback copy was submitted.
pub(crate) struct HarvestedReadbackFrame {
    pub(crate) frame: PresentedFrame,
    pub(crate) tex_id: TextureId,
    pub(crate) tex_state: ResourceState,
    pub(crate) presented_at: Instant,
}

struct ReadbackSlot {
    staging_buffer: Option<(BufferId, u64)>,
    cmd: CommandListId,
    fence: FenceId,
    fence_value: u64,
    pending: Option<PendingReadback>,
}

impl ReadbackSlot {
    fn new(host: &Arc<dyn HostGpu>) -> GpuResult<Self> {
        let cmd = host.create_command_list(CommandListKind::Copy)?;
        let fence = match host.create_fence(0) {
            Ok(fence) => fence,
            Err(err) => {
                host.destroy_command_list(cmd);
                return Err(err);
            }
        };
        Ok(Self {
            staging_buffer: None,
            cmd,
            fence,
            fence_value: 0,
            pending: None,
        })
    }

    fn destroy(&mut self, host: &Arc<dyn HostGpu>) {
        if let Some(pending) = self.pending.take() {
            // Wait for any in-flight GPU copy before freeing the destination buffer/cmdlist.
            let _ = host.wait_fence(self.fence, pending.fence_value, None);
        }
        if let Some((buf_id, _)) = self.staging_buffer.take() {
            host.destroy_buffer(buf_id);
        }
        host.destroy_command_list(self.cmd);
        host.destroy_fence(self.fence);
    }

    fn ensure_staging(&mut self, host: &Arc<dyn HostGpu>, slice_pitch: u64) -> GpuResult<BufferId> {
        let recreate_staging = match self.staging_buffer {
            Some((_, cached_size)) => cached_size < slice_pitch,
            None => true,
        };
        if recreate_staging {
            if let Some((old_id, _)) = self.staging_buffer.take() {
                host.destroy_buffer(old_id);
            }
            let buf_desc = BufferDesc::new(
                slice_pitch,
                BufferUsage {
                    copy_dest: true,
                    ..Default::default()
                },
            )
            .in_memory(MemoryClass::Readback);
            let buf_id = host.create_buffer(&buf_desc)?;
            self.staging_buffer = Some((buf_id, slice_pitch));
        }
        self.staging_buffer
            .map(|(id, _)| id)
            .ok_or(GpuError::InvalidArgument("staging buffer unavailable"))
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_copy_subrect(
        &mut self,
        host: &Arc<dyn HostGpu>,
        tex_id: TextureId,
        offset: Offset3,
        extent: Extent3,
        row_pitch: u32,
        slice_pitch: u64,
        slice_pitch_u32: u32,
        copy_aspect: TextureAspect,
        barrier_aspect: TextureAspect,
        current_state: ResourceState,
    ) -> GpuResult<u64> {
        let staging_buf_id = self.ensure_staging(host, slice_pitch)?;
        let next_val = self
            .fence_value
            .checked_add(1)
            .ok_or(GpuError::InvalidArgument("readback fence value overflow"))?;
        self.fence_value = next_val;

        let copy = BufferTextureCopy {
            buffer: staging_buf_id,
            buffer_offset: 0,
            row_pitch,
            slice_pitch: slice_pitch_u32,
            texture: TextureSubresource::whole(tex_id, copy_aspect).at(offset),
            extent,
        };
        let range = SubresourceRange::whole(barrier_aspect, 1, 1);

        host.begin_command_list(self.cmd)?;
        let record_res = (|| -> GpuResult<()> {
            if current_state != ResourceState::CopySource {
                host.barriers(
                    self.cmd,
                    &[Barrier::texture(
                        tex_id,
                        range,
                        current_state,
                        ResourceState::CopySource,
                    )],
                )?;
            }
            host.copy_texture_to_buffer(self.cmd, &copy)?;
            if current_state != ResourceState::CopySource {
                // Never transition back to Undefined (illegal in Vulkan); promote to Common instead.
                let restore_state = if current_state == ResourceState::Undefined {
                    ResourceState::Common
                } else {
                    current_state
                };
                host.barriers(
                    self.cmd,
                    &[Barrier::texture(
                        tex_id,
                        range,
                        ResourceState::CopySource,
                        restore_state,
                    )],
                )?;
            }
            Ok(())
        })();
        if let Err(err) = record_res {
            // Reset/end the open command list so a rejected copy (e.g. missing copy_source)
            // never poisons the reusable readback slot for subsequent targets.
            if host.reset_command_list(self.cmd).is_err() {
                let _ = host.end_command_list(self.cmd);
            }
            return Err(err);
        }
        host.end_command_list(self.cmd)?;
        host.submit(&SubmitDesc::new(&[self.cmd]).signalling(self.fence, next_val))?;
        Ok(next_val)
    }

    fn submit_copy(
        &mut self,
        host: &Arc<dyn HostGpu>,
        tex_id: TextureId,
        layout: &ReadbackLayout,
        current_state: ResourceState,
    ) -> GpuResult<u64> {
        self.submit_copy_subrect(
            host,
            tex_id,
            Offset3::ZERO,
            Extent3::new(layout.width, layout.height, 1),
            layout.row_pitch,
            layout.slice_pitch,
            layout.slice_pitch_u32,
            TextureAspect::Color,
            TextureAspect::Color,
            current_state,
        )
    }

    fn harvest_raw(&mut self, host: &Arc<dyn HostGpu>, slice_pitch: u64) -> GpuResult<Vec<u8>> {
        let Some((staging_buf_id, _)) = self.staging_buffer else {
            return Err(GpuError::InvalidArgument("staging buffer unavailable"));
        };
        let raw_len = usize::try_from(slice_pitch)
            .map_err(|_| GpuError::InvalidArgument("readback slice pitch exceeds usize::MAX"))?;
        let mut mapped = host.map_buffer(staging_buf_id, 0, slice_pitch)?;
        let mut raw = vec![0u8; raw_len];
        let read_res = mapped.read(0, &mut raw);
        host.unmap_buffer(mapped);
        read_res?;
        Ok(raw)
    }

    fn harvest_rgba8(
        &mut self,
        host: &Arc<dyn HostGpu>,
        layout: &ReadbackLayout,
    ) -> GpuResult<Vec<u8>> {
        let Some((staging_buf_id, _)) = self.staging_buffer else {
            return Err(GpuError::InvalidArgument("staging buffer unavailable"));
        };
        let mut mapped = host.map_buffer(staging_buf_id, 0, layout.slice_pitch)?;
        let mut raw = vec![0u8; layout.raw_len];
        let read_res = mapped.read(0, &mut raw);
        host.unmap_buffer(mapped);
        read_res?;

        Ok(unpack_rows_to_rgba8(
            &raw,
            layout.width,
            layout.height,
            layout.format,
            layout.bpp,
            layout.row_bytes,
            layout.row_pitch as usize,
        ))
    }

    fn finish_pending(
        &mut self,
        host: &Arc<dyn HostGpu>,
        wait: bool,
    ) -> GpuResult<Option<HarvestedReadbackFrame>> {
        let Some(pending_ref) = self.pending.as_ref() else {
            return Ok(None);
        };
        let target_val = pending_ref.fence_value;
        if wait {
            host.wait_fence(self.fence, target_val, None)?;
        } else if host.fence_value(self.fence)? < target_val {
            return Ok(None);
        }
        let Some(pending) = self.pending.take() else {
            return Ok(None);
        };
        let rgba8 = self.harvest_rgba8(host, &pending.layout)?;
        Ok(Some(HarvestedReadbackFrame {
            frame: PresentedFrame {
                width: pending.layout.width,
                height: pending.layout.height,
                rgba8,
                frame_index: pending.frame_index,
                elapsed_ms: pending.elapsed_ms,
            },
            tex_id: pending.tex_id,
            tex_state: pending.tex_state,
            presented_at: pending.presented_at,
        }))
    }
}

/// Reusable staging buffer, command list, and timeline fence for synchronous 2D texture readback.
///
/// Used by one-shot `FIRST_FRAME` capture where exact frame-0 harvest is required immediately on
/// `Present` / `PresentX`.
pub(crate) struct StagingReadback {
    host: Arc<dyn HostGpu>,
    slot: ReadbackSlot,
}

impl StagingReadback {
    /// Allocate a copy command list and timeline fence for texture readback.
    ///
    /// Destroys the command list before returning `Err` if `create_fence` fails.
    pub(crate) fn new(host: Arc<dyn HostGpu>) -> GpuResult<Self> {
        let slot = ReadbackSlot::new(&host)?;
        Ok(Self { host, slot })
    }

    /// Copy a 2D color texture into a reusable readback staging buffer, wait on the
    /// readback fence, unpad rows, convert supported formats into tightly-packed RGBA8,
    /// and return `width * height * 4` bytes.
    pub(crate) fn readback_texture_rgba8(
        &mut self,
        tex_id: TextureId,
        width: u32,
        height: u32,
        format: Format,
        current_state: ResourceState,
    ) -> GpuResult<Vec<u8>> {
        let layout = ReadbackLayout::compute(width, height, format)?;
        let next_val = self
            .slot
            .submit_copy(&self.host, tex_id, &layout, current_state)?;
        self.host.wait_fence(self.slot.fence, next_val, None)?;
        self.slot.harvest_rgba8(&self.host, &layout)
    }

    /// Copy an arbitrary 2D subrect `(offset, extent)` of a single-aspect texture plane into a
    /// reusable staging buffer, wait on the readback fence, and return the raw 256-byte-aligned
    /// bytes paired with the byte `row_pitch`.
    ///
    /// Uses `DepthStencil` for layout barriers on combined depth/stencil formats so Vulkan hosts
    /// without `separate_depth_stencil_layouts` accept the transition, while issuing the copy
    /// itself with the requested single `aspect` (`Depth` or `Color`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn readback_subrect_raw(
        &mut self,
        tex_id: TextureId,
        offset: Offset3,
        extent: Extent3,
        format: Format,
        bytes_per_texel: u32,
        aspect: TextureAspect,
        current_state: ResourceState,
    ) -> GpuResult<(Vec<u8>, u32)> {
        let (_, row_pitch, slice_pitch) =
            compute_readback_layout(extent.width, extent.height, bytes_per_texel)?;
        let slice_pitch_u32 = u32::try_from(slice_pitch)
            .map_err(|_| GpuError::InvalidArgument("readback slice pitch exceeds u32::MAX"))?;
        let barrier_aspect = match format {
            Format::D24UnormS8Uint | Format::D32FloatS8Uint => TextureAspect::DepthStencil,
            Format::D32Float | Format::D16Unorm => TextureAspect::Depth,
            _ => aspect,
        };
        let next_val = self.slot.submit_copy_subrect(
            &self.host,
            tex_id,
            offset,
            extent,
            row_pitch,
            slice_pitch,
            slice_pitch_u32,
            aspect,
            barrier_aspect,
            current_state,
        )?;
        self.host.wait_fence(self.slot.fence, next_val, None)?;
        let raw = self.slot.harvest_raw(&self.host, slice_pitch)?;
        Ok((raw, row_pitch))
    }
}

impl Drop for StagingReadback {
    fn drop(&mut self) {
        self.slot.destroy(&self.host);
    }
}

/// Two-slot ring-buffered asynchronous texture readback for continuous presentation consumers.
///
/// Submits copies into slot `N % 2` without blocking on `wait_fence`, harvests previously
/// completed slots via non-blocking fence polling in strict FIFO order, and only waits on the
/// oldest slot when both slots are in flight or when explicitly drained on resize/shutdown.
pub(crate) struct AsyncReadbackRing {
    host: Arc<dyn HostGpu>,
    slots: [ReadbackSlot; READBACK_RING_SLOTS],
    next_slot: usize,
}

impl AsyncReadbackRing {
    /// Allocate a 2-slot async readback ring, cleaning up slot 0 if slot 1 allocation fails.
    pub(crate) fn new(host: Arc<dyn HostGpu>) -> GpuResult<Self> {
        let slot0 = ReadbackSlot::new(&host)?;
        let slot1 = match ReadbackSlot::new(&host) {
            Ok(s) => s,
            Err(err) => {
                let mut s0 = slot0;
                s0.destroy(&host);
                return Err(err);
            }
        };
        Ok(Self {
            host,
            slots: [slot0, slot1],
            next_slot: 0,
        })
    }

    /// Harvest completed prior frames (FIFO order) and submit `tex_id` into slot `N % 2`
    /// without waiting on the newly submitted fence.
    ///
    /// Returns up to two harvested frames in monotonic `frame_index` order so callers can
    /// publish them after releasing internal locks.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn submit_and_harvest(
        &mut self,
        tex_id: TextureId,
        width: u32,
        height: u32,
        format: Format,
        current_state: ResourceState,
        frame_index: u64,
        elapsed_ms: f64,
    ) -> GpuResult<[Option<HarvestedReadbackFrame>; READBACK_RING_SLOTS]> {
        let layout = ReadbackLayout::compute(width, height, format)?;
        let target_idx = self.next_slot;
        let other_idx = target_idx ^ 1;
        let mut harvested: [Option<HarvestedReadbackFrame>; READBACK_RING_SLOTS] = [None, None];
        let mut out_len = 0usize;

        if self.slots[target_idx].pending.is_some() {
            // Reusing the oldest slot after two in-flight frames requires waiting on that slot.
            if let Some(frame) = self.slots[target_idx].finish_pending(&self.host, true)? {
                harvested[out_len] = Some(frame);
                out_len += 1;
            }
        }
        // Poll the newer slot non-blocking only when no older pending frame remains, preserving
        // strict FIFO frame ordering.
        if self.slots[target_idx].pending.is_none()
            && self.slots[other_idx].pending.is_some()
            && let Some(frame) = self.slots[other_idx].finish_pending(&self.host, false)?
        {
            harvested[out_len] = Some(frame);
        }

        let fence_value =
            self.slots[target_idx].submit_copy(&self.host, tex_id, &layout, current_state)?;
        let presented_at = Instant::now();
        self.slots[target_idx].pending = Some(PendingReadback {
            fence_value,
            layout,
            frame_index,
            elapsed_ms,
            tex_id,
            tex_state: current_state,
            presented_at,
        });
        self.next_slot = other_idx;
        Ok(harvested)
    }

    /// Wait for and harvest all pending ring slots in strict FIFO `frame_index` order.
    pub(crate) fn drain(
        &mut self,
    ) -> GpuResult<[Option<HarvestedReadbackFrame>; READBACK_RING_SLOTS]> {
        let first_idx = self.next_slot;
        let second_idx = first_idx ^ 1;
        let mut harvested: [Option<HarvestedReadbackFrame>; READBACK_RING_SLOTS] = [None, None];
        let mut out_len = 0usize;
        for idx in [first_idx, second_idx] {
            if let Some(frame) = self.slots[idx].finish_pending(&self.host, true)? {
                harvested[out_len] = Some(frame);
                out_len += 1;
            }
        }
        Ok(harvested)
    }
}

impl Drop for AsyncReadbackRing {
    fn drop(&mut self) {
        for slot in &mut self.slots {
            slot.destroy(&self.host);
        }
    }
}

/// Checked alignment helper reusing [`D3D12_TEXTURE_DATA_PITCH_ALIGNMENT`] (`256`).
#[inline]
const fn align_up_u32_checked(val: u32, align: u32) -> Option<u32> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = align - 1;
    match val.checked_add(mask) {
        Some(sum) => Some(sum & !mask),
        None => None,
    }
}

/// Bytes per texel used by the shared readback helper.
///
/// Preserves existing swapchain support (4 for 32bpp, 8 for RGBA16, 16 for RGBA32F).
pub(super) const fn readback_bytes_per_pixel(format: Format) -> u32 {
    match format {
        Format::B5G6R5Unorm | Format::B5G5R5A1Unorm => 2,
        Format::R16G16B16A16Float | Format::R16G16B16A16Unorm => 8,
        Format::R32G32B32A32Float => 16,
        _ => 4,
    }
}

/// Compute `(unaligned_row_bytes, aligned_row_pitch, slice_pitch_u64)` with overflow checks.
///
/// Also verifies `slice_pitch_u64 <= u32::MAX` for [`BufferTextureCopy::slice_pitch`] and
/// fit in `usize` for CPU staging allocation.
pub(crate) fn compute_readback_layout(
    width: u32,
    height: u32,
    bpp: u32,
) -> GpuResult<(usize, u32, u64)> {
    if width == 0 || height == 0 || bpp == 0 {
        return Err(GpuError::InvalidArgument(
            "readback texture dimensions and bpp must be non-zero",
        ));
    }
    let unaligned_row_bytes = width
        .checked_mul(bpp)
        .ok_or(GpuError::InvalidArgument("readback row byte size overflow"))?;
    let row_pitch = align_up_u32_checked(unaligned_row_bytes, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)
        .ok_or(GpuError::InvalidArgument("readback row pitch overflow"))?;
    let slice_pitch = u64::from(row_pitch)
        .checked_mul(u64::from(height))
        .ok_or(GpuError::InvalidArgument("readback slice pitch overflow"))?;
    if slice_pitch > u64::from(u32::MAX) {
        return Err(GpuError::InvalidArgument(
            "readback slice pitch exceeds u32::MAX",
        ));
    }
    if usize::try_from(slice_pitch).is_err() {
        return Err(GpuError::InvalidArgument(
            "readback slice pitch exceeds usize::MAX",
        ));
    }
    let row_bytes = usize::try_from(unaligned_row_bytes)
        .map_err(|_| GpuError::InvalidArgument("readback row byte size exceeds usize::MAX"))?;
    Ok((row_bytes, row_pitch, slice_pitch))
}

/// Unpad `row_pitch`-aligned rows from `raw` and convert pixels to tightly-packed RGBA8.
pub(super) fn unpack_rows_to_rgba8(
    raw: &[u8],
    width: u32,
    height: u32,
    format: Format,
    bpp: u32,
    row_bytes: usize,
    row_pitch: usize,
) -> Vec<u8> {
    let mut rgba8 = Vec::with_capacity(
        (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4),
    );
    for y in 0..(height as usize) {
        let start = y * row_pitch;
        let row = &raw[start..start + row_bytes];
        match format {
            Format::B5G6R5Unorm => {
                for px in row.chunks_exact(2) {
                    let word = u16::from_le_bytes([px[0], px[1]]);
                    let r5 = u32::from((word >> 11) & 0x1F);
                    let g6 = u32::from((word >> 5) & 0x3F);
                    let b5 = u32::from(word & 0x1F);
                    let r8 = ((r5 * 255 + 15) / 31) as u8;
                    let g8 = ((g6 * 255 + 31) / 63) as u8;
                    let b8 = ((b5 * 255 + 15) / 31) as u8;
                    rgba8.extend_from_slice(&[r8, g8, b8, 255]);
                }
            }
            Format::B5G5R5A1Unorm => {
                for px in row.chunks_exact(2) {
                    let word = u16::from_le_bytes([px[0], px[1]]);
                    let r5 = u32::from((word >> 10) & 0x1F);
                    let g5 = u32::from((word >> 5) & 0x1F);
                    let b5 = u32::from(word & 0x1F);
                    let a8 = if (word & 0x8000) != 0 { 255 } else { 0 };
                    let r8 = ((r5 * 255 + 15) / 31) as u8;
                    let g8 = ((g5 * 255 + 15) / 31) as u8;
                    let b8 = ((b5 * 255 + 15) / 31) as u8;
                    rgba8.extend_from_slice(&[r8, g8, b8, a8]);
                }
            }
            Format::B8G8R8A8Unorm | Format::B8G8R8A8UnormSrgb => {
                for px in row.chunks_exact(4) {
                    rgba8.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                }
            }
            Format::R10G10B10A2Unorm => {
                for px in row.chunks_exact(4) {
                    let word = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                    let r10 = word & 0x3FF;
                    let g10 = (word >> 10) & 0x3FF;
                    let b10 = (word >> 20) & 0x3FF;
                    let a2 = (word >> 30) & 0x3;
                    let r8 = ((r10 * 255 + 511) / 1023) as u8;
                    let g8 = ((g10 * 255 + 511) / 1023) as u8;
                    let b8 = ((b10 * 255 + 511) / 1023) as u8;
                    let a8 = (a2 * 85) as u8;
                    rgba8.extend_from_slice(&[r8, g8, b8, a8]);
                }
            }
            _ if bpp == 4 => {
                rgba8.extend_from_slice(row);
            }
            _ => {
                // Fallback for >32bpp swapchain formats: copy leading 4 bytes per pixel.
                for px in row.chunks_exact(bpp as usize) {
                    rgba8.extend_from_slice(&px[..4]);
                }
            }
        }
    }
    rgba8
}

/// Build a non-owning flusher callback that drains `ring` with `try_lock()` and publishes any
/// harvested frames into `sink`.
///
/// Using `try_lock()` ensures timeout teardown cannot hang if a runaway worker thread is stuck
/// inside `Present` while holding the ring lock, and errors (such as `DeviceLost` after host
/// shutdown) are ignored cleanly.
pub(crate) fn make_ring_flusher(
    ring: &Arc<Mutex<Option<AsyncReadbackRing>>>,
    sink: &Arc<FrameSink>,
) -> Arc<dyn Fn() + Send + Sync> {
    let weak_ring = Arc::downgrade(ring);
    let weak_sink = Arc::downgrade(sink);
    Arc::new(move || {
        let (Some(ring_arc), Some(target_sink)) = (weak_ring.upgrade(), weak_sink.upgrade()) else {
            return;
        };
        let Ok(mut guard) = ring_arc.try_lock() else {
            return;
        };
        let Some(ring) = guard.as_mut() else {
            return;
        };
        let drained = ring.drain().ok();
        drop(guard);
        if let Some(frames) = drained {
            for h in frames.into_iter().flatten() {
                target_sink.publish_with_meta_at(
                    h.frame,
                    Some(h.tex_id),
                    Some(h.tex_state),
                    Some(h.presented_at),
                );
            }
        }
    })
}
