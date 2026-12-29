use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::command::CommandListKind;
use gantry_host_api::query::{QueryHeapDesc, QueryKind, QueryRange};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, TextureViewDesc,
};
use gantry_host_api::swapchain::{PresentMode, SurfaceTarget, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, FenceId, GpuAddress, GpuError, GpuResult, HostGpu, QueryHeapId,
    TextureId, TextureViewId,
};

use crate::frame_cost::{self, Category};

use super::mesh_overlay::OverlayMeshCompositorState;
use super::{NativeSwapchainPresenter, PREFERRED_FORMAT, PREFERRED_IMAGE_COUNT, PresenterInner};

pub(super) const PRESENTER_CMD_RING_SLOTS: usize = 3;

pub(super) struct PresenterCmdSlot {
    cmd_list: CommandListId,
    fence: FenceId,
    submit_value: u64,
}

impl PresenterCmdSlot {
    fn create(host: &Arc<dyn HostGpu>) -> GpuResult<Self> {
        let cmd_list = host.create_command_list(CommandListKind::Graphics)?;
        let fence = match host.create_fence(0) {
            Ok(f) => f,
            Err(err) => {
                host.destroy_command_list(cmd_list);
                return Err(err);
            }
        };
        Ok(Self {
            cmd_list,
            fence,
            submit_value: 0,
        })
    }

    fn is_retired(&self, host: &Arc<dyn HostGpu>) -> bool {
        self.submit_value == 0
            || host
                .fence_value(self.fence)
                .is_ok_and(|v| v >= self.submit_value)
    }

    fn is_overflow_reapable(&self, host: &Arc<dyn HostGpu>) -> bool {
        self.submit_value == 0
            || match host.fence_value(self.fence) {
                Ok(v) => v >= self.submit_value,
                Err(GpuError::InvalidHandle | GpuError::DeviceLost) => true,
                Err(_) => false,
            }
    }

    fn destroy(self, host: &Arc<dyn HostGpu>) {
        host.destroy_command_list(self.cmd_list);
        host.destroy_fence(self.fence);
    }
}

pub(super) enum AcquiredCmdSlot {
    Ring {
        index: usize,
        cmd_list: CommandListId,
        fence: FenceId,
        signal_value: u64,
    },
    Overflow {
        slot: PresenterCmdSlot,
        signal_value: u64,
    },
}

impl AcquiredCmdSlot {
    pub(super) fn cmd_list(&self) -> CommandListId {
        match self {
            Self::Ring { cmd_list, .. } => *cmd_list,
            Self::Overflow { slot, .. } => slot.cmd_list,
        }
    }

    pub(super) fn fence(&self) -> FenceId {
        match self {
            Self::Ring { fence, .. } => *fence,
            Self::Overflow { slot, .. } => slot.fence,
        }
    }

    pub(super) fn signal_value(&self) -> u64 {
        match self {
            Self::Ring { signal_value, .. } | Self::Overflow { signal_value, .. } => *signal_value,
        }
    }

    pub(super) fn ring_index(&self) -> Option<usize> {
        match self {
            Self::Ring { index, .. } => Some(*index),
            Self::Overflow { .. } => None,
        }
    }
}

pub(super) struct PresenterCmdRing {
    slots: Vec<PresenterCmdSlot>,
    next_idx: usize,
    fence_seq: u64,
    pub(super) overflow: Vec<PresenterCmdSlot>,
}

impl PresenterCmdRing {
    pub(super) fn new(host: &Arc<dyn HostGpu>) -> GpuResult<Self> {
        let mut slots = Vec::with_capacity(PRESENTER_CMD_RING_SLOTS);
        for _ in 0..PRESENTER_CMD_RING_SLOTS {
            match PresenterCmdSlot::create(host) {
                Ok(slot) => slots.push(slot),
                Err(err) => {
                    for s in slots.drain(..) {
                        s.destroy(host);
                    }
                    return Err(err);
                }
            }
        }
        Ok(Self {
            slots,
            next_idx: 0,
            fence_seq: 0,
            overflow: Vec::new(),
        })
    }

    fn next_signal_value(&mut self) -> u64 {
        loop {
            self.fence_seq = self.fence_seq.wrapping_add(1);
            if self.fence_seq != 0 {
                return self.fence_seq;
            }
        }
    }

    fn reap_overflow(&mut self, host: &Arc<dyn HostGpu>) {
        let mut i = 0;
        while i < self.overflow.len() {
            if self.overflow[i].is_overflow_reapable(host) {
                let retired = self.overflow.swap_remove(i);
                retired.destroy(host);
            } else {
                i += 1;
            }
        }
    }

    pub(super) fn acquire(&mut self, host: &Arc<dyn HostGpu>) -> GpuResult<AcquiredCmdSlot> {
        self.reap_overflow(host);
        let len = self.slots.len();
        for offset in 0..len {
            let idx = (self.next_idx + offset) % len;
            if self.slots[idx].is_retired(host) {
                self.next_idx = (idx + 1) % len;
                let signal_value = self.next_signal_value();
                let slot = &self.slots[idx];
                return Ok(AcquiredCmdSlot::Ring {
                    index: idx,
                    cmd_list: slot.cmd_list,
                    fence: slot.fence,
                    signal_value,
                });
            }
        }
        let fresh = PresenterCmdSlot::create(host)?;
        let signal_value = self.next_signal_value();
        Ok(AcquiredCmdSlot::Overflow {
            slot: fresh,
            signal_value,
        })
    }

    pub(super) fn commit(&mut self, acquired: AcquiredCmdSlot) {
        match acquired {
            AcquiredCmdSlot::Ring {
                index,
                signal_value,
                ..
            } => {
                self.slots[index].submit_value = signal_value;
            }
            AcquiredCmdSlot::Overflow {
                mut slot,
                signal_value,
            } => {
                slot.submit_value = signal_value;
                self.overflow.push(slot);
            }
        }
    }

    pub(super) fn abort(&mut self, host: &Arc<dyn HostGpu>, acquired: AcquiredCmdSlot) {
        match acquired {
            AcquiredCmdSlot::Ring { cmd_list, .. } => {
                let _ = host.reset_command_list(cmd_list);
            }
            AcquiredCmdSlot::Overflow { slot, .. } => {
                let _ = host.reset_command_list(slot.cmd_list);
                slot.destroy(host);
            }
        }
    }

    pub(super) fn slot_retired_submit_value(
        &self,
        host: &Arc<dyn HostGpu>,
        index: usize,
    ) -> Option<u64> {
        let slot = self.slots.get(index)?;
        if slot.submit_value != 0
            && host
                .fence_value(slot.fence)
                .is_ok_and(|v| v >= slot.submit_value)
        {
            Some(slot.submit_value)
        } else {
            None
        }
    }

    pub(super) fn in_flight_fences(&self, host: &Arc<dyn HostGpu>) -> Vec<(FenceId, u64)> {
        let mut fences = Vec::with_capacity(self.slots.len() + self.overflow.len());
        for slot in &self.slots {
            if !slot.is_retired(host) {
                fences.push((slot.fence, slot.submit_value));
            }
        }
        for slot in &self.overflow {
            if !slot.is_overflow_reapable(host) {
                fences.push((slot.fence, slot.submit_value));
            }
        }
        fences
    }

    pub(super) fn destroy_all(&mut self, host: &Arc<dyn HostGpu>) {
        for s in self.overflow.drain(..) {
            s.destroy(host);
        }
        for s in self.slots.drain(..) {
            s.destroy(host);
        }
    }
}

pub(super) const TIMESTAMP_QUERIES_PER_SLOT: u32 = 2;
const TIMESTAMP_SLOT_BYTES: u64 = (TIMESTAMP_QUERIES_PER_SLOT as u64) * QueryRange::RESULT_BYTES;
/// Sentinel bit pattern (`u32::MAX`, a quiet NaN) indicating no valid GPU frame time yet.
pub(super) const NO_GPU_FRAME_MS_BITS: u32 = u32::MAX;

/// Convert a `(start_ticks, end_ticks)` GPU timestamp pair and `timestamp_frequency` (ticks/sec)
/// into elapsed milliseconds.
///
/// Returns `None` when `timestamp_frequency == 0`, `end_ticks < start_ticks` (clock wrap or
/// reversed ticks), or the converted `f32` value is non-finite.
#[must_use]
pub(crate) fn timestamp_delta_to_ms(
    start_ticks: u64,
    end_ticks: u64,
    timestamp_frequency: u64,
) -> Option<f32> {
    if timestamp_frequency == 0 || end_ticks < start_ticks {
        return None;
    }
    let delta = end_ticks.saturating_sub(start_ticks);
    let ms = ((delta as f64) / (timestamp_frequency as f64) * 1000.0) as f32;
    (ms.is_finite() && ms >= 0.0).then_some(ms)
}

#[derive(Clone, Copy)]
pub(super) struct TimestampRecordSlot {
    pub(super) heap: QueryHeapId,
    pub(super) first_query: u32,
    pub(super) readback_buf: BufferId,
    pub(super) dst_addr: GpuAddress,
    pub(super) buf_before: ResourceState,
}

/// Asynchronous per-ring-slot GPU timestamp query ring.
///
/// Allocates `2 * PRESENTER_CMD_RING_SLOTS` timestamp queries and one small `MemoryClass::Readback`
/// buffer (16 bytes per slot plus alignment padding). Completed slots are harvested only after
/// their owning [`PresenterCmdSlot`] fence has retired, so presentation never blocks on the GPU.
pub(super) struct TimestampQueryRing {
    heap: QueryHeapId,
    readback_buf: BufferId,
    base_offset: u64,
    readback_addr: GpuAddress,
    frequency: u64,
    slot_pending: [bool; PRESENTER_CMD_RING_SLOTS],
    buf_initialized: bool,
}

impl TimestampQueryRing {
    pub(super) fn try_new(host: &Arc<dyn HostGpu>) -> Option<Self> {
        let features = *host.features();
        if !features.timestamps || features.timestamp_frequency == 0 {
            return None;
        }
        let query_count = (PRESENTER_CMD_RING_SLOTS as u32) * TIMESTAMP_QUERIES_PER_SLOT;
        let heap = host
            .create_query_heap(&QueryHeapDesc::new(QueryKind::Timestamp, query_count))
            .ok()?;

        let buf_size =
            (PRESENTER_CMD_RING_SLOTS as u64) * TIMESTAMP_SLOT_BYTES + QueryRange::RESULT_BYTES;
        let buf_desc = BufferDesc::new(
            buf_size,
            BufferUsage {
                copy_dest: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Readback);
        let readback_buf = match host.create_buffer(&buf_desc) {
            Ok(buf) => buf,
            Err(_) => {
                host.destroy_query_heap(heap);
                return None;
            }
        };
        let raw_addr = match host.buffer_address(readback_buf) {
            Ok(addr) => addr,
            Err(_) => {
                host.destroy_buffer(readback_buf);
                host.destroy_query_heap(heap);
                return None;
            }
        };
        let rem = raw_addr % QueryRange::RESULT_BYTES;
        let base_offset = if rem == 0 {
            0
        } else {
            QueryRange::RESULT_BYTES - rem
        };
        let Some(readback_addr) = raw_addr.checked_add(base_offset) else {
            host.destroy_buffer(readback_buf);
            host.destroy_query_heap(heap);
            return None;
        };

        Some(Self {
            heap,
            readback_buf,
            base_offset,
            readback_addr,
            frequency: features.timestamp_frequency,
            slot_pending: [false; PRESENTER_CMD_RING_SLOTS],
            buf_initialized: false,
        })
    }

    pub(super) fn record_slot(&self, index: usize) -> TimestampRecordSlot {
        let slot_u64 = index as u64;
        TimestampRecordSlot {
            heap: self.heap,
            first_query: (index as u32) * TIMESTAMP_QUERIES_PER_SLOT,
            readback_buf: self.readback_buf,
            dst_addr: self.readback_addr + slot_u64 * TIMESTAMP_SLOT_BYTES,
            buf_before: if self.buf_initialized {
                ResourceState::CopyDest
            } else {
                ResourceState::Common
            },
        }
    }

    pub(super) fn mark_submitted(&mut self, index: usize) {
        if let Some(flag) = self.slot_pending.get_mut(index) {
            *flag = true;
        }
        self.buf_initialized = true;
    }

    pub(super) fn read_slot_ms(&self, host: &Arc<dyn HostGpu>, index: usize) -> Option<f32> {
        let byte_offset = self.base_offset + (index as u64) * TIMESTAMP_SLOT_BYTES;
        let mut mapped = host
            .map_buffer(self.readback_buf, byte_offset, TIMESTAMP_SLOT_BYTES)
            .ok()?;
        let mut raw = [0u8; TIMESTAMP_SLOT_BYTES as usize];
        let read_res = mapped.read(0, &mut raw);
        host.unmap_buffer(mapped);
        read_res.ok()?;
        let t_start = u64::from_le_bytes(raw[0..8].try_into().ok()?);
        let t_end = u64::from_le_bytes(raw[8..16].try_into().ok()?);
        timestamp_delta_to_ms(t_start, t_end, self.frequency)
    }

    pub(super) fn destroy(self, host: &Arc<dyn HostGpu>) {
        host.destroy_query_heap(self.heap);
        host.destroy_buffer(self.readback_buf);
    }
}

impl NativeSwapchainPresenter {
    /// Create a native GPU-resident presenter targeting `target`.
    ///
    /// Fails closed with [`GpuError::Unsupported`] when `host.features().single_plane_swapchain`
    /// is `false`.
    pub fn new(
        host: Arc<dyn HostGpu>,
        target: SurfaceTarget,
        width: u32,
        height: u32,
        present_mode: PresentMode,
    ) -> GpuResult<Self> {
        if !host.features().single_plane_swapchain {
            return Err(GpuError::Unsupported("single_plane_swapchain"));
        }
        if width == 0 || height == 0 {
            return Err(GpuError::InvalidArgument("zero swapchain extent"));
        }

        let base_desc = SwapchainDesc::new(target, width, height, PREFERRED_FORMAT)
            .with_images(PREFERRED_IMAGE_COUNT)
            .with_present_mode(present_mode);
        let swapchain = match host.create_swapchain(&base_desc) {
            Ok(sc) => sc,
            Err(GpuError::Unsupported("swapchain image count")) => {
                host.create_swapchain(&base_desc.with_images(2))?
            }
            Err(err) => return Err(err),
        };

        let info = match host.swapchain_info(swapchain) {
            Ok(info) => info,
            Err(err) => {
                host.destroy_swapchain(swapchain);
                return Err(err);
            }
        };
        let cmd_ring = match PresenterCmdRing::new(&host) {
            Ok(ring) => ring,
            Err(err) => {
                host.destroy_swapchain(swapchain);
                return Err(err);
            }
        };
        let timestamps = TimestampQueryRing::try_new(&host);
        let mesh_overlay = match OverlayMeshCompositorState::try_new(&host, info.format) {
            Ok(mesh_overlay) => Some(mesh_overlay),
            Err(err) => {
                super::log_overlay_failure("create", &err);
                None
            }
        };
        let overlay_ready = mesh_overlay.is_some();

        Ok(Self {
            host,
            inner: Mutex::new(PresenterInner {
                swapchain,
                info,
                last_nonzero_extent: (info.width.max(width), info.height.max(height)),
                cmd_ring,
                timestamps,
                swapchain_views: Vec::new(),
                blit: None,
                mesh_overlay,
                retained_frame: None,
                last_retained_refresh: None,
                needs_resize: false,
            }),
            overlay_mesh_staging: Mutex::new(None),
            overlay_atlas_queue: Mutex::new(Vec::new()),
            overlay_mesh_compositor_ready: AtomicBool::new(overlay_ready),
            overlay_failure_logged: AtomicBool::new(!overlay_ready),
            resize_pending: AtomicBool::new(false),
            pending_extent: AtomicU64::new(0),
            last_gpu_frame_ms_bits: AtomicU32::new(NO_GPU_FRAME_MS_BITS),
        })
    }

    /// Queue a non-blocking swapchain resize to `(width, height)` applied before the next acquire.
    ///
    /// Passing `0` for either dimension marks the window minimized until a subsequent non-zero
    /// resize arrives.
    pub fn request_resize(&self, width: u32, height: u32) {
        let packed = (u64::from(width) << 32) | u64::from(height);
        self.pending_extent.store(packed, Ordering::Release);
        self.resize_pending.store(true, Ordering::Release);
    }

    /// Return the presenter's current cached [`SwapchainInfo`].
    #[must_use]
    pub fn info(&self) -> SwapchainInfo {
        self.inner.lock().unwrap_or_else(|p| p.into_inner()).info
    }

    pub(super) fn harvest_completed_timestamps(&self, inner: &mut PresenterInner) {
        let Some(ref mut ts) = inner.timestamps else {
            return;
        };
        let _cost = frame_cost::scope(Category::PresentTimestamps);
        let mut ready: [Option<(usize, u64)>; PRESENTER_CMD_RING_SLOTS] =
            [None; PRESENTER_CMD_RING_SLOTS];
        let mut ready_len = 0usize;
        for idx in 0..PRESENTER_CMD_RING_SLOTS {
            if ts.slot_pending[idx]
                && let Some(submit_val) = inner.cmd_ring.slot_retired_submit_value(&self.host, idx)
            {
                ready[ready_len] = Some((idx, submit_val));
                ready_len += 1;
            }
        }
        if ready_len == 0 {
            return;
        }
        // Harvest oldest-to-newest so the most recently completed frame wins.
        let slice = &mut ready[..ready_len];
        slice.sort_unstable_by_key(|entry| entry.map_or(0, |(_, val)| val));
        for entry in slice.iter().flatten() {
            let (idx, _) = *entry;
            ts.slot_pending[idx] = false;
            if let Some(ms) = ts.read_slot_ms(&self.host, idx) {
                self.last_gpu_frame_ms_bits
                    .store(ms.to_bits(), Ordering::Release);
            }
        }
    }

    pub(super) fn resize_locked(
        &self,
        inner: &mut PresenterInner,
        width: u32,
        height: u32,
    ) -> GpuResult<()> {
        let _cost = frame_cost::scope(Category::PresentResize);
        let _ = self.host.wait_idle();
        self.harvest_completed_timestamps(inner);
        if let Some(ref mut mesh_overlay) = inner.mesh_overlay {
            mesh_overlay.force_reap_all_after_idle(&self.host);
        }
        self.clear_retained_frame(inner);
        self.clear_swapchain_views(inner);
        let new_info = self.host.resize_swapchain(inner.swapchain, width, height)?;
        let format_changed = new_info.format != inner.info.format;
        inner.info = new_info;
        if new_info.width > 0 && new_info.height > 0 {
            inner.last_nonzero_extent = (new_info.width, new_info.height);
        }
        inner.needs_resize = false;
        if format_changed {
            if let Some(blit) = inner.blit.take() {
                blit.destroy(&self.host);
            }
            let rebuilt = match inner.mesh_overlay {
                Some(ref mut mesh_overlay) => {
                    mesh_overlay.recreate_pipeline_for_format(&self.host, new_info.format)
                }
                None => OverlayMeshCompositorState::try_new(&self.host, new_info.format)
                    .map(|mesh_overlay| inner.mesh_overlay = Some(mesh_overlay)),
            };
            match rebuilt {
                Ok(()) => {
                    self.overlay_mesh_compositor_ready
                        .store(true, Ordering::Release);
                    // A later failure is a new one, and is logged again.
                    self.overlay_failure_logged.store(false, Ordering::Release);
                }
                Err(err) => self.overlay_failed("new swapchain format", &err),
            }
        }
        Ok(())
    }

    pub(super) fn clear_retained_frame(&self, inner: &mut PresenterInner) {
        if let Some(retained) = inner.retained_frame.take() {
            self.host.destroy_texture(retained.texture);
        }
        inner.last_retained_refresh = None;
    }

    pub(super) fn clear_swapchain_views(&self, inner: &mut PresenterInner) {
        for (_, view) in inner.swapchain_views.drain(..) {
            self.host.destroy_texture_view(view);
        }
    }

    pub(super) fn get_or_create_swapchain_view(
        &self,
        inner: &mut PresenterInner,
        texture: TextureId,
        format: Format,
    ) -> GpuResult<TextureViewId> {
        if let Some(&(_, view)) = inner.swapchain_views.iter().find(|&&(t, _)| t == texture) {
            return Ok(view);
        }
        let view = self
            .host
            .create_texture_view(&TextureViewDesc::level_zero(texture, format))?;
        inner.swapchain_views.push((texture, view));
        Ok(view)
    }
}
