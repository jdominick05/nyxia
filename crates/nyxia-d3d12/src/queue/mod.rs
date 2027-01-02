//! `ID3D12CommandQueue` COM object for command submission and timeline fence sync.
//!
//! [`ID3D12CommandQueueVtbl`] defines the 51-slot Win64 COM vtable layout (slots `0..=50`,
//! 408 bytes) shared across Windows-origin and Xbox-origin queues. Windows-origin queues use
//! the canonical 19-slot public `ID3D12CommandQueue` prefix (slots `0..=18`) from the public
//! Windows SDK `um/d3d12.h` header followed by a bounded, nyxia-owned 32-slot discovery tail
//! (slots `19..=50`, mirroring [`crate::xbox_device`]) with slot `32` (`+0x100`) wired to
//! `PresentX`. Xbox-origin queues shift `Signal` to slot `16` (`+0x80`), `Wait` to slot `17` (`+0x88`),
//! `GetTimestampFrequency` to slot `18` (`+0x90`), `GetClockCalibration` to slot `19` (`+0x98`),
//! and `GetDesc` to slot `20` (`+0xA0`), and bind `SuspendX` at slot `23` (`+0xB8`), `ResumeX` at
//! slot `24` (`+0xC0`), `UpdatePageMappingsX` at slot `31` (`+0xF8`), `PresentX` at slot `32`
//! (`+0x100`), and `ExecuteCommandListsX` at slot `35` (`+0x118`).

mod chunks;
mod cmdlist_pool;
#[cfg(test)]
pub(crate) mod completion;
#[cfg(not(test))]
mod completion;
mod cpu_writes;
mod diag;
mod planes;
mod present;
mod submit;
mod value_sync;
mod vm_map;
mod vtable;

#[cfg(test)]
mod tests;

use crate::device_child::{DeviceChild, DeviceLink};
use crate::device_registry::{DeviceId, identify_device};
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use std::time::Instant;

use gantry_host_api::resource::Format;
#[cfg(test)]
use gantry_host_api::{BufferId, GpuResult, command::SubmitDesc};
use gantry_host_api::{CommandListId, FenceId, GpuError, HostGpu, TextureId};

#[cfg(test)]
use crate::cmdlist::PendingBottomOfPipeWrite;
use crate::cmdlist::{BufferAddressRegistry, UmaAutoImporter};
use crate::com::{
    ComImpl, ComObject, ComPtr, DXGI_ERROR_DEVICE_REMOVED, E_FAIL, E_INVALIDARG, GUID, HRESULT,
    IID_ID3D12COMMAND_QUEUE, IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE, S_OK,
};
use crate::device::DeviceOrigin;
use crate::dxgi::{
    AsyncReadbackRing, FrameSink, PresentedFrame, StagingReadback, compute_readback_layout,
    make_ring_flusher,
};
use crate::exports::{
    D3D12RuntimeContext, GuestMemoryPinner, VirtualAllocationQueryCallback, XboxVirtualMemoryMapper,
};
use crate::heap::DescriptorRegistry;
use crate::resource::{ID3D12Resource, ResourceHandle, UploadTracker};
use crate::types::{
    D3D12_COMMAND_QUEUE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
};

use completion::{COMPLETION_DROP_TIMEOUT, QueueTimeline, wait_fence_for_shutdown};
use cpu_writes::QueueWrites;
pub(crate) use cpu_writes::WritesAhead;
use diag::{compute_rgba8_pixel_stats, emit_queue_diag_line};
use vtable::{QUEUE_VTBL, QUEUE_VTBL_XBOX};

pub(crate) use cmdlist_pool::{
    CmdlistTicket, CommandListPool, acquire_pooled_command_list, destroy_failed_command_list,
    get_or_create_cmdlist_pool, lookup_cmdlist_pool, retire_pooled_command_list,
};
pub(crate) use completion::ScratchBufferReaper;
pub(crate) use value_sync::{ValueSyncScheduler, alloc_queue_id};
pub use vtable::{
    ID3D12CommandQueueVtbl, ID3D12CommandQueueXboxDiscoveryVtbl, QueueGetClockCalibrationFn,
    QueueGetDescFn, QueueGetTimestampFrequencyFn, QueueSlot16, QueueSlot17, QueueSlot18,
    XboxQueueDiscoverySlot, XboxQueueExtensionFn, XboxQueueUpdatePageMappingsXFn, discovery_vtbl,
    discovery_vtbl_xbox,
};

#[cfg(test)]
use completion::{QueuedBopWrite, execute_bop_writes};
#[cfg(test)]
use diag::{
    QUEUE_DIAG_ERROR_TEXT_MAX_CHARS, QUEUE_SUBMIT_TRACE_CAP, QUEUE_SUBMIT_WARN_CAP,
    QueueDiagDecision, QueueDiagOperation, QueueDiagOutcome, QueueDiagStage, claim_queue_diag_slot,
    claim_queue_trace_slot, ext_slot_index, format_ext_slot_trace, format_gpu_error,
    format_queue_submit_diag, mark_first_hit, sanitize_diag_text,
};
#[cfg(test)]
use present::{
    format_present_x_trace, live_resource_texture_id, plane_resource0_texture_id,
    should_emit_present_x_trace,
};
#[cfg(test)]
use submit::{queue_execute_command_lists, queue_signal, queue_wait};

/// Number of canonical public `ID3D12CommandQueue` vtable slots (`0..=18`).
pub const PUBLIC_QUEUE_SLOT_COUNT: u32 = 19;

/// First vtable slot index of the nyxia-owned Xbox queue discovery region (byte offset 152).
pub const XBOX_QUEUE_EXT_BASE_SLOT: u32 = 19;

/// Number of distinct discovery slots (slots `19..=50`, byte offsets `152..408`).
pub const XBOX_QUEUE_EXT_SLOT_COUNT: usize = 32;

/// Vtable slot index of Xbox `ID3D12CommandQueue::Signal` (byte offset `0x80`).
pub const XBOX_QUEUE_SIGNAL_SLOT: u32 = 16;

/// Vtable slot index of Xbox `ID3D12CommandQueue::Wait` (byte offset `0x88`).
pub const XBOX_QUEUE_WAIT_SLOT: u32 = 17;

/// Vtable slot index of Xbox `ID3D12CommandQueue::GetTimestampFrequency` (byte offset `0x90`).
pub const XBOX_QUEUE_GET_TIMESTAMP_FREQUENCY_SLOT: u32 = 18;

/// Vtable slot index of Xbox `ID3D12CommandQueue::GetClockCalibration` (byte offset `0x98`).
pub const XBOX_QUEUE_GET_CLOCK_CALIBRATION_SLOT: u32 = 19;

/// Discovery-tail array index corresponding to [`XBOX_QUEUE_GET_CLOCK_CALIBRATION_SLOT`].
pub const XBOX_QUEUE_GET_CLOCK_CALIBRATION_DISCOVERY_INDEX: usize =
    (XBOX_QUEUE_GET_CLOCK_CALIBRATION_SLOT - XBOX_QUEUE_EXT_BASE_SLOT) as usize;

/// Vtable slot index of Xbox `ID3D12CommandQueue::GetDesc` (byte offset `0xA0`).
pub const XBOX_QUEUE_GET_DESC_SLOT: u32 = 20;

/// Discovery-tail array index corresponding to [`XBOX_QUEUE_GET_DESC_SLOT`].
pub const XBOX_QUEUE_GET_DESC_DISCOVERY_INDEX: usize =
    (XBOX_QUEUE_GET_DESC_SLOT - XBOX_QUEUE_EXT_BASE_SLOT) as usize;

/// Vtable slot index of Xbox `ID3D12CommandQueue::SuspendX` (byte offset `0xB8`).
pub const XBOX_QUEUE_SUSPEND_X_SLOT: u32 = 23;

/// Discovery-tail array index corresponding to [`XBOX_QUEUE_SUSPEND_X_SLOT`].
pub const XBOX_QUEUE_SUSPEND_X_DISCOVERY_INDEX: usize =
    (XBOX_QUEUE_SUSPEND_X_SLOT - XBOX_QUEUE_EXT_BASE_SLOT) as usize;

/// Vtable slot index of Xbox `ID3D12CommandQueue::ResumeX` (byte offset `0xC0`).
pub const XBOX_QUEUE_RESUME_X_SLOT: u32 = 24;

/// Discovery-tail array index corresponding to [`XBOX_QUEUE_RESUME_X_SLOT`].
pub const XBOX_QUEUE_RESUME_X_DISCOVERY_INDEX: usize =
    (XBOX_QUEUE_RESUME_X_SLOT - XBOX_QUEUE_EXT_BASE_SLOT) as usize;

/// Vtable slot index of Xbox `ID3D12CommandQueue` virtual-memory page mapping updates
/// (byte offset `0xF8`, discovery index `12`).
pub const XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_SLOT: u32 = 31;

/// Discovery-tail array index corresponding to [`XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_SLOT`].
pub const XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX: usize =
    (XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_SLOT - XBOX_QUEUE_EXT_BASE_SLOT) as usize;

/// Page size in bytes for Xbox `ID3D12CommandQueue` slot `31` virtual-memory page mappings (64 KiB).
pub const XBOX_QUEUE_PAGE_SIZE: u64 = 64 * 1024;

/// Slot `31` range op: skip / advance destination VA cursor without modifying mappings.
pub const XBOX_PAGE_MAPPING_OP_SKIP: u32 = 0;

/// Slot `31` range op: map contiguous backing pages into the destination GPU virtual range.
pub const XBOX_PAGE_MAPPING_OP_MAP: u32 = 1;

/// Slot `31` range op: unmap contiguous destination GPU pages while preserving the reservation.
pub const XBOX_PAGE_MAPPING_OP_UNMAP: u32 = 2;

/// Vtable slot index of Xbox `ID3D12CommandQueue::PresentX` (byte offset `0x100`).
pub const XBOX_QUEUE_PRESENT_X_SLOT: u32 = 32;

/// Discovery-tail array index corresponding to [`XBOX_QUEUE_PRESENT_X_SLOT`].
pub const XBOX_QUEUE_PRESENT_X_DISCOVERY_INDEX: usize =
    (XBOX_QUEUE_PRESENT_X_SLOT - XBOX_QUEUE_EXT_BASE_SLOT) as usize;

/// Vtable slot index of Xbox `ID3D12CommandQueue::ExecuteCommandListsX` (byte offset `0x118`).
pub const XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_SLOT: u32 = 35;

/// Discovery-tail array index corresponding to [`XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_SLOT`].
pub const XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_DISCOVERY_INDEX: usize =
    (XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_SLOT - XBOX_QUEUE_EXT_BASE_SLOT) as usize;

/// Maximum plane count accepted by Xbox `PresentX`.
const XBOX_QUEUE_PRESENT_X_MAX_PLANES: u32 = 4;

/// Initial call window for `NYXIA_TRACE_D3D12`-gated `PresentX` trace lines (`0..16`).
const QUEUE_PRESENT_X_INITIAL_CAP: u64 = 16;

/// Steady-state inclusive sampling windows for `PresentX` trace lines.
const QUEUE_PRESENT_X_SAMPLE_WINDOWS: &[(u64, u64)] = &[(500, 504), (1000, 1004), (2000, 2004)];

/// Separate cap for the first `PresentX` calls observed with `plane_count > 1`.
const QUEUE_PRESENT_X_MULTIPLANE_CAP: u32 = 8;

/// Presented frame index at which the one-shot trace-only offscreen RTV pixel probe runs.
const DIAG_RTV_READBACK_FRAME: u64 = 500;

/// Process-wide cap on `NYXIA_TRACE_D3D12`-gated `ExecuteCommandListsX` trace lines.
const QUEUE_EXECUTE_COMMAND_LISTS_X_TRACE_CAP: u32 = 64;

/// Process-wide cap on `NYXIA_TRACE_D3D12`-gated `SuspendX` trace lines.
const QUEUE_SUSPEND_X_TRACE_CAP: u32 = 64;

/// Process-wide cap on `NYXIA_TRACE_D3D12`-gated `ResumeX` trace lines.
const QUEUE_RESUME_X_TRACE_CAP: u32 = 64;

/// Synthetic GPU/CPU timestamp clock frequency in ticks per second (1 GHz virtual clock).
pub const QUEUE_TIMESTAMP_FREQUENCY_HZ: u64 = 1_000_000_000;

/// Maximum number of idle `CommandListKind::Copy` handles pooled per queue for value-sync
/// `GlobalBarrier::FULL` command lists.
const MAX_POOLED_SYNC_CMDLISTS: usize = 4;

/// Win64 ABI `D3D12XBOX_PRESENT_PLANE_PARAMETERS` (72 bytes, `0x48` stride, align 8).
#[repr(C)]
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12XBOX_PRESENT_PLANE_PARAMETERS {
    /// `+0x00`: `D3D12XBOX_FRAME_PIPELINE_TOKEN` for this plane.
    pub token: u64,
    /// `+0x08`: Number of resource pointers in `pp_resources`.
    pub resource_count: u32,
    /// `+0x0C`: Padding before `pp_resources`.
    pub _pad0: u32,
    /// `+0x10`: Pointer to an array of `resource_count` `ID3D12Resource*` pointers.
    pub pp_resources: *const *mut c_void,
    /// `+0x18`: Optional pointer to source rectangles.
    pub p_source_rects: *const c_void,
    /// `+0x20`: Optional pointer to destination rectangles.
    pub p_destination_rects: *const c_void,
    /// `+0x28`: Color space enum value.
    pub color_space: u32,
    /// `+0x2C`: Trailing optional color and HDR fields.
    pub _reserved: [u32; 7],
}

impl Default for D3D12XBOX_PRESENT_PLANE_PARAMETERS {
    fn default() -> Self {
        Self {
            token: 0,
            resource_count: 0,
            _pad0: 0,
            pp_resources: std::ptr::null(),
            p_source_rects: std::ptr::null(),
            p_destination_rects: std::ptr::null(),
            color_space: 0,
            _reserved: [0; 7],
        }
    }
}

/// Win64 ABI range descriptor for Xbox `ID3D12CommandQueue` slot `31` (12 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3D12XboxPageMappingRange {
    /// `+0x00`: Operation (`0` = skip, `1` = map, `2` = unmap).
    pub op: u32,
    /// `+0x04`: 64 KiB page index relative to `backing_base_va` (used when `op == 1`).
    pub phys_page_index: u32,
    /// `+0x08`: Number of contiguous 64 KiB pages for this entry.
    pub num_pages: u32,
}

/// Win64 ABI region descriptor for Xbox `ID3D12CommandQueue` slot `31` (24 bytes, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct D3D12XboxPageMappingRegion {
    /// `+0x00`: 64 KiB-aligned destination GPU virtual address inside a `MEM_PHYSICAL` reservation.
    pub va: u64,
    /// `+0x08`: Number of 12-byte range entries in `p_ranges`.
    pub num_ranges: u32,
    /// `+0x0C`: Padding before `p_ranges`.
    pub _pad: u32,
    /// `+0x10`: Pointer to an array of `num_ranges` [`D3D12XboxPageMappingRange`] entries.
    pub p_ranges: *const D3D12XboxPageMappingRange,
}

impl Default for D3D12XboxPageMappingRegion {
    fn default() -> Self {
        Self {
            va: 0,
            num_ranges: 0,
            _pad: 0,
            p_ranges: std::ptr::null(),
        }
    }
}

const _: () = {
    assert!(size_of::<D3D12XboxPageMappingRange>() == 12);
    assert!(align_of::<D3D12XboxPageMappingRange>() == 4);
    assert!(offset_of!(D3D12XboxPageMappingRange, op) == 0x00);
    assert!(offset_of!(D3D12XboxPageMappingRange, phys_page_index) == 0x04);
    assert!(offset_of!(D3D12XboxPageMappingRange, num_pages) == 0x08);
    assert!(size_of::<D3D12XboxPageMappingRegion>() == 24);
    assert!(align_of::<D3D12XboxPageMappingRegion>() == 8);
    assert!(offset_of!(D3D12XboxPageMappingRegion, va) == 0x00);
    assert!(offset_of!(D3D12XboxPageMappingRegion, num_ranges) == 0x08);
    assert!(offset_of!(D3D12XboxPageMappingRegion, _pad) == 0x0C);
    assert!(offset_of!(D3D12XboxPageMappingRegion, p_ranges) == 0x10);
    assert!(XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_SLOT == 31);
    assert!(XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX == 12);
    assert!(
        offset_of!(ID3D12CommandQueueVtbl, xbox_discovery)
            + XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX
                * size_of::<XboxQueueDiscoverySlot>()
            == 0xF8
    );
    assert!(size_of::<D3D12XBOX_PRESENT_PLANE_PARAMETERS>() == 0x48);
    assert!(align_of::<D3D12XBOX_PRESENT_PLANE_PARAMETERS>() == 8);
    assert!(offset_of!(D3D12XBOX_PRESENT_PLANE_PARAMETERS, token) == 0x00);
    assert!(offset_of!(D3D12XBOX_PRESENT_PLANE_PARAMETERS, resource_count) == 0x08);
    assert!(offset_of!(D3D12XBOX_PRESENT_PLANE_PARAMETERS, _pad0) == 0x0C);
    assert!(offset_of!(D3D12XBOX_PRESENT_PLANE_PARAMETERS, pp_resources) == 0x10);
    assert!(offset_of!(D3D12XBOX_PRESENT_PLANE_PARAMETERS, p_source_rects) == 0x18);
    assert!(offset_of!(D3D12XBOX_PRESENT_PLANE_PARAMETERS, p_destination_rects) == 0x20);
    assert!(offset_of!(D3D12XBOX_PRESENT_PLANE_PARAMETERS, color_space) == 0x28);
    assert!(offset_of!(D3D12XBOX_PRESENT_PLANE_PARAMETERS, _reserved) == 0x2C);
    assert!(size_of::<QueueSlot16>() == 8);
    assert!(align_of::<QueueSlot16>() == 8);
    assert!(size_of::<QueueSlot17>() == 8);
    assert!(align_of::<QueueSlot17>() == 8);
    assert!(size_of::<QueueSlot18>() == 8);
    assert!(align_of::<QueueSlot18>() == 8);
    assert!(size_of::<XboxQueueDiscoverySlot>() == 8);
    assert!(align_of::<XboxQueueDiscoverySlot>() == 8);
    assert!(size_of::<ID3D12CommandQueueXboxDiscoveryVtbl>() == 256);
    assert!(size_of::<ID3D12CommandQueueVtbl>() == 408);
    assert!(align_of::<ID3D12CommandQueueVtbl>() == 8);
    assert!(offset_of!(ID3D12CommandQueueVtbl, get_timestamp_frequency) == 0x80);
    assert!(offset_of!(ID3D12CommandQueueVtbl, get_clock_calibration) == 0x88);
    assert!(offset_of!(ID3D12CommandQueueVtbl, get_desc) == 0x90);
    assert!(XBOX_QUEUE_SIGNAL_SLOT == 16);
    assert!(XBOX_QUEUE_WAIT_SLOT == 17);
    assert!(XBOX_QUEUE_GET_TIMESTAMP_FREQUENCY_SLOT == 18);
    assert!(XBOX_QUEUE_GET_CLOCK_CALIBRATION_SLOT == 19);
    assert!(XBOX_QUEUE_GET_CLOCK_CALIBRATION_DISCOVERY_INDEX == 0);
    assert!(XBOX_QUEUE_GET_DESC_SLOT == 20);
    assert!(XBOX_QUEUE_GET_DESC_DISCOVERY_INDEX == 1);
    assert!(XBOX_QUEUE_SUSPEND_X_SLOT == 23);
    assert!(XBOX_QUEUE_SUSPEND_X_DISCOVERY_INDEX == 4);
    assert!(XBOX_QUEUE_RESUME_X_SLOT == 24);
    assert!(XBOX_QUEUE_RESUME_X_DISCOVERY_INDEX == 5);
    assert!(XBOX_QUEUE_PRESENT_X_SLOT == 32);
    assert!(XBOX_QUEUE_PRESENT_X_DISCOVERY_INDEX == 13);
    assert!(XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_SLOT == 35);
    assert!(XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_DISCOVERY_INDEX == 16);
    assert!(
        offset_of!(ID3D12CommandQueueVtbl, xbox_discovery)
            + XBOX_QUEUE_GET_CLOCK_CALIBRATION_DISCOVERY_INDEX
                * size_of::<XboxQueueDiscoverySlot>()
            == 0x98
    );
    assert!(
        offset_of!(ID3D12CommandQueueVtbl, xbox_discovery)
            + XBOX_QUEUE_GET_DESC_DISCOVERY_INDEX * size_of::<XboxQueueDiscoverySlot>()
            == 0xA0
    );
    assert!(
        offset_of!(ID3D12CommandQueueVtbl, xbox_discovery)
            + XBOX_QUEUE_SUSPEND_X_DISCOVERY_INDEX * size_of::<XboxQueueDiscoverySlot>()
            == 0xB8
    );
    assert!(
        offset_of!(ID3D12CommandQueueVtbl, xbox_discovery)
            + XBOX_QUEUE_RESUME_X_DISCOVERY_INDEX * size_of::<XboxQueueDiscoverySlot>()
            == 0xC0
    );
    assert!(
        offset_of!(ID3D12CommandQueueVtbl, xbox_discovery)
            + XBOX_QUEUE_PRESENT_X_DISCOVERY_INDEX * size_of::<XboxQueueDiscoverySlot>()
            == 0x100
    );
    assert!(
        offset_of!(ID3D12CommandQueueVtbl, xbox_discovery)
            + XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_DISCOVERY_INDEX
                * size_of::<XboxQueueDiscoverySlot>()
            == 0x118
    );
};

/// Process-wide registry of live `ID3D12CommandQueue` COM object pointers.
///
/// Stores only integer addresses; pointers are never dereferenced while the lock is held.
/// Live queues, each with the device that made it.
static ACTIVE_QUEUES: OnceLock<RwLock<HashMap<usize, Option<DeviceId>>>> = OnceLock::new();

fn active_queues() -> &'static RwLock<HashMap<usize, Option<DeviceId>>> {
    ACTIVE_QUEUES.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Record which device is making the live queue `this`.
pub(crate) fn note_queue_device(this: *const c_void, device: *const c_void) {
    let device = identify_device(device);
    let mut guard = active_queues().write().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = guard.get_mut(&(this as usize)) {
        *entry = device;
    }
}

/// The device of the live queue at `this`. Only the pointer value is looked at, so a queue that
/// is being released at the same time is never touched.
pub(crate) fn queue_device(this: *const c_void) -> Option<DeviceId> {
    let guard = active_queues().read().unwrap_or_else(|e| e.into_inner());
    guard.get(&(this as usize)).copied().flatten()
}

fn register_queue(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_queues()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, None);
}

fn unregister_queue(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_queues()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key);
}

/// Return `true` if `this` currently refers to a live registered `ID3D12CommandQueue`.
#[must_use]
pub fn is_active_queue(this: *const c_void) -> bool {
    let key = this as usize;
    if key == 0 {
        return false;
    }
    active_queues()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&key)
}

/// Lazily created per-queue timeline fence chaining chunks of an oversized or split-compute
/// `ExecuteCommandLists` submission asynchronously on the GPU with zero CPU waits.
pub(super) struct ChunkChainFence {
    pub(super) fence: FenceId,
    /// Highest timeline value confirmed accepted by `HostGpu::submit` on `fence`.
    pub(super) last_submitted: u64,
}

/// Inner state of `ID3D12CommandQueue`.
pub struct CommandQueueState {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Upload tracker for flushing persistently-mapped buffers before submit.
    pub upload_tracker: Arc<UploadTracker>,
    /// Device descriptor registry (used on `DeviceOrigin::Xbox` to mirror raw-copied tokens
    /// before `HostGpu::submit`).
    pub descriptors: Arc<DescriptorRegistry>,
    /// Queue description.
    pub desc: D3D12_COMMAND_QUEUE_DESC,
    /// Creation origin controlling which `ID3D12CommandQueue` vtable layout is bound.
    pub device_origin: DeviceOrigin,
    /// Unique process-wide queue identifier (used as key in `ValueSyncScheduler`).
    queue_id: u64,
    /// Shared device-scoped scheduler enforcing cross-queue `Wait32/64BitValueX` ordering.
    value_sync_scheduler: Arc<ValueSyncScheduler>,
    /// Optional guest virtual-allocation query for verifying value-wait reads.
    virtual_allocation_query: Mutex<Option<VirtualAllocationQueryCallback>>,
    /// Optional guest memory pinner for safely pinning value-wait reads.
    memory_pinner: Mutex<Option<Arc<dyn GuestMemoryPinner>>>,
    /// Optional per-queue frame sink overriding `D3D12RuntimeContext::current()`.
    frame_sink: Arc<Mutex<Option<Arc<FrameSink>>>>,
    /// Optional per-queue Xbox VM mapper overriding `D3D12RuntimeContext::current()`.
    xbox_vm_mapper: Mutex<Option<Arc<dyn XboxVirtualMemoryMapper>>>,
    /// Optional shared Xbox UMA auto-importer used by `UpdatePageMappingsX` for rare first-time
    /// eviction when a previously non-aliased static `MEM_PHYSICAL` range is remapped.
    uma_importer: Option<Arc<UmaAutoImporter>>,
    /// Device-scoped buffer VA registry updated directly by `UpdatePageMappingsX` even on queues
    /// without an attached `uma_importer`.
    buffer_addrs: Option<Arc<BufferAddressRegistry>>,
    /// Lazily initialized synchronous texture readback context.
    sync_readback: Mutex<Option<StagingReadback>>,
    /// Kept for presents of more than one plane.
    plane_state: planes::PlaneState,
    /// Lazily initialized async 2-slot readback ring shared weakly with the sink flusher.
    ring_readback: Arc<Mutex<Option<AsyncReadbackRing>>>,
    /// Strong handle keeping the active sink's weak readback flusher alive with this queue.
    readback_flusher: Mutex<Option<(Weak<FrameSink>, Arc<dyn Fn() + Send + Sync>)>>,
    /// Lock-free indicator that an `AsyncReadbackRing` is currently live on this queue.
    has_async_readback: AtomicBool,
    /// Count of validated direct-present calls (both published and headless).
    presented_frames: AtomicU64,
    /// Weak reference to the last drawn RTV0 resource (populated only when tracing is enabled).
    last_drawn_rtv0: Arc<Mutex<Option<Weak<crate::resource::ResourceInner>>>>,
    /// Creation timestamp used for `PresentedFrame::elapsed_ms`.
    created_at: Instant,
    /// Bounded pool of idle `CommandListKind::Copy` handles reused across `Signal`/`Wait`.
    sync_cmd_pool: Arc<Mutex<Vec<CommandListId>>>,
    /// Shared ticket-aware pool of retired host command lists across resets, splits, and
    /// `ValueSyncScheduler` segment execution.
    cmdlist_pool: Arc<CommandListPool>,
    /// Lazily initialized shared timeline fence, scratch-buffer reaper, and optional FIFO
    /// completion worker thread (the thread is spawned only when bottom-of-pipe guest-memory
    /// writes are submitted).
    timeline: Arc<Mutex<Option<QueueTimeline>>>,
    /// Lock-free indicator that `timeline` has been initialized.
    has_timeline: Arc<AtomicBool>,
    /// CPU writes that a fence signalled by this queue has to wait for.
    writes: Arc<QueueWrites>,
    /// Lazily created timeline fence chaining chunked `ExecuteCommandLists` submissions.
    ///
    /// Lock ordering: always acquired after `timeline` (never before).
    chunk_chain_fence: Mutex<Option<ChunkChainFence>>,
    /// Optional shared console frame pacer updated on `PresentX`.
    frame_pacer: Mutex<Option<Arc<crate::frame_pacer::FramePacer>>>,
    /// Optional device-owned RT GPU timestamp collector harvested non-blockingly on submit/drop.
    rt_timestamps: Arc<Mutex<Option<Arc<crate::rt_control::RtTimestampCollector>>>>,
    /// Registered COM object pointer cleared from `ACTIVE_QUEUES` on drop.
    com_this: AtomicUsize,
    /// The device that made the object, for `GetDevice`.
    pub(crate) device: DeviceLink,
}

impl DeviceChild for CommandQueueState {
    fn device_link(&self) -> &DeviceLink {
        &self.device
    }
}

impl Drop for CommandQueueState {
    fn drop(&mut self) {
        self.value_sync_scheduler.abort_queue(self.queue_id);
        self.clear_readback_flusher();
        if self.has_async_readback.load(Ordering::Acquire) {
            let sink = self.resolve_frame_sink();
            let ring = {
                let mut guard = self.ring_readback.lock().unwrap_or_else(|p| p.into_inner());
                self.has_async_readback.store(false, Ordering::Release);
                guard.take()
            };
            if let Some(mut r) = ring {
                if let Some(sink) = sink
                    && !sink.is_stop_requested()
                    && let Ok(frames) = r.drain()
                {
                    for h in frames.into_iter().flatten() {
                        sink.publish_with_meta_at(
                            h.frame,
                            Some(h.tex_id),
                            Some(h.tex_state),
                            Some(h.presented_at),
                        );
                    }
                } else {
                    drop(r);
                }
            }
        }
        let timeline = self
            .timeline
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        let mut timeline_failed = false;
        if let Some(mut tl) = timeline {
            if let Some(mut worker) = tl.worker.take() {
                worker.shutdown_and_join();
            }
            let last_ticket = tl.reaper.last_submitted_ticket();
            if !tl.reaper.is_failed() && last_ticket > tl.last_worker_ticket {
                match tl
                    .reaper
                    .wait_for_shutdown_outcome(last_ticket, COMPLETION_DROP_TIMEOUT)
                {
                    completion::ShutdownWaitOutcome::Completed => {}
                    completion::ShutdownWaitOutcome::TimedOut => {
                        tl.reaper.mark_failed_with_reason(false);
                    }
                    completion::ShutdownWaitOutcome::Error(err) => {
                        tl.reaper
                            .mark_failed_with_reason(matches!(err, GpuError::DeviceLost));
                    }
                }
            }
            if tl.reaper.is_failed() {
                timeline_failed = true;
                if let Some(device_timeline) = self.upload_tracker.device_timeline() {
                    device_timeline.mark_queue_failed();
                }
                // Skip destroying the shared fence and any pending scratch buffers if completion
                // could not be confirmed (e.g. device loss or stuck fence on shutdown).
                crate::cmdlist::drop_b4g4r4a4_readbacks_for_fence(&self.host, tl.reaper.fence());
            } else {
                tl.reaper.drain_clean_and_destroy_fence(last_ticket);
                self.harvest_rt_timestamps();
            }
        }
        let chunk_chain = self
            .chunk_chain_fence
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        if let Some(chain) = chunk_chain {
            // Destroy `chain.fence` only after every chunk referencing it (either via wait or
            // signal) is confirmed complete: if `timeline` failed, a final timeline chunk waiting
            // on `chain.fence` may still be in flight, so fail closed and skip destruction.
            if !timeline_failed
                && (chain.last_submitted == 0
                    || wait_fence_for_shutdown(
                        &*self.host,
                        chain.fence,
                        chain.last_submitted,
                        COMPLETION_DROP_TIMEOUT,
                    ))
            {
                self.host.destroy_fence(chain.fence);
            }
        }
        let this = self.com_this.load(Ordering::Acquire);
        if this != 0 {
            unregister_queue(this as *mut c_void);
        }
        let pooled: Vec<CommandListId> = self
            .sync_cmd_pool
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .drain(..)
            .collect();
        for cmd in pooled {
            self.host.destroy_command_list(cmd);
        }
    }
}

impl CommandQueueState {
    #[cfg(test)]
    pub(crate) fn cmdlist_pool_counts_for_test(
        &self,
        kind: gantry_host_api::command::CommandListKind,
    ) -> (usize, usize) {
        self.cmdlist_pool.counts_for_kind(kind)
    }

    fn maybe_reap_scratch(&self) {
        if !self.has_timeline.load(Ordering::Acquire) {
            return;
        }
        let reaper = {
            let guard = self.timeline.lock().unwrap_or_else(|p| p.into_inner());
            guard
                .as_ref()
                .filter(|tl| tl.reaper.has_pending())
                .map(|tl| Arc::clone(&tl.reaper))
        };
        if let Some(reaper) = reaper {
            reaper.reap_completed();
        }
    }

    #[cfg(test)]
    fn acquire_sync_cmdlist(&self) -> gantry_host_api::GpuResult<CommandListId> {
        let cached = self
            .sync_cmd_pool
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pop();
        if let Some(cmd) = cached {
            return Ok(cmd);
        }
        self.host
            .create_command_list(gantry_host_api::command::CommandListKind::Copy)
    }

    #[cfg(test)]
    fn release_sync_cmdlist(&self, cmd: CommandListId, reusable: bool) {
        if reusable {
            let mut pool = self.sync_cmd_pool.lock().unwrap_or_else(|p| p.into_inner());
            if pool.len() < MAX_POOLED_SYNC_CMDLISTS {
                pool.push(cmd);
                return;
            }
        }
        self.host.destroy_command_list(cmd);
    }

    fn ensure_readback_flusher(&self, sink: &Arc<FrameSink>) {
        let sink_weak = Arc::downgrade(sink);
        let flusher = {
            let mut guard = self
                .readback_flusher
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Some((registered_sink, _)) = guard.as_ref()
                && registered_sink.ptr_eq(&sink_weak)
            {
                return;
            }
            let flusher = make_ring_flusher(&self.ring_readback, sink);
            *guard = Some((sink_weak, Arc::clone(&flusher)));
            flusher
        };
        sink.register_readback_flusher(Arc::downgrade(&flusher));
    }

    fn clear_readback_flusher(&self) {
        *self
            .readback_flusher
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = None;
    }

    /// Attach or clear a per-queue [`FrameSink`].
    ///
    /// When `None`, direct presentation falls back to `D3D12RuntimeContext::current()`.
    /// Drains any pending async ring-buffered readbacks into the previous sink before switching.
    pub fn set_frame_sink(&self, sink: Option<Arc<FrameSink>>) {
        if self.has_async_readback.load(Ordering::Acquire) {
            let _ = self.flush_readback();
        }
        self.clear_readback_flusher();
        *self.frame_sink.lock().unwrap_or_else(|p| p.into_inner()) = sink;
    }

    /// Wait for and publish any in-flight async ring-buffered readback frames in FIFO order.
    pub fn flush_readback(&self) -> gantry_host_api::GpuResult<()> {
        if !self.has_async_readback.load(Ordering::Acquire) {
            return Ok(());
        }
        let sink = self.resolve_frame_sink();
        let res = {
            let mut guard = self.ring_readback.lock().unwrap_or_else(|p| p.into_inner());
            let Some(ring) = guard.as_mut() else {
                self.has_async_readback.store(false, Ordering::Release);
                drop(guard);
                self.clear_readback_flusher();
                return Ok(());
            };
            ring.drain()
        };
        match res {
            Ok(frames) => {
                if let Some(sink) = sink {
                    for h in frames.into_iter().flatten() {
                        sink.publish_with_meta_at(
                            h.frame,
                            Some(h.tex_id),
                            Some(h.tex_state),
                            Some(h.presented_at),
                        );
                    }
                }
                Ok(())
            }
            Err(err) => {
                let mut guard = self.ring_readback.lock().unwrap_or_else(|p| p.into_inner());
                let _ = guard.take();
                self.has_async_readback.store(false, Ordering::Release);
                drop(guard);
                self.clear_readback_flusher();
                Err(err)
            }
        }
    }

    /// Return the currently attached per-queue [`FrameSink`], if any.
    #[must_use]
    pub fn frame_sink(&self) -> Option<Arc<FrameSink>> {
        self.frame_sink
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Total number of direct-resource presentations that passed validation
    /// (headless or published).
    #[must_use]
    pub fn presented_frame_count(&self) -> u64 {
        self.presented_frames.load(Ordering::Acquire)
    }

    /// See [`FrameSink::is_quiet_exit`].
    fn quiet_exit(&self) -> bool {
        self.resolve_frame_sink()
            .is_some_and(|sink| sink.is_quiet_exit())
    }

    /// Whether a queue `Signal` or `Wait` failure is only the closed session of a quiet exit.
    /// The call then reports success and the fence stays where it is: the session is revoked
    /// before the GPU is idle, so nothing may complete it from the CPU.
    fn refused_by_quiet_exit(&self, error: &GpuError) -> bool {
        self.quiet_exit() && crate::session_host::refused_by_closed_session(&*self.host, error)
    }

    fn resolve_frame_sink(&self) -> Option<Arc<FrameSink>> {
        let per_queue = self
            .frame_sink
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        if per_queue.is_some() {
            return per_queue;
        }
        D3D12RuntimeContext::current().map(|ctx| Arc::clone(&ctx.frame_sink))
    }

    /// Attach or clear the shared device [`crate::frame_pacer::FramePacer`].
    pub(crate) fn set_frame_pacer(&self, pacer: Option<Arc<crate::frame_pacer::FramePacer>>) {
        *self.frame_pacer.lock().unwrap_or_else(|p| p.into_inner()) = pacer;
    }

    /// Attach or clear the device-scoped [`crate::rt_control::RtTimestampCollector`].
    pub(crate) fn set_rt_timestamps(
        &self,
        collector: Option<Arc<crate::rt_control::RtTimestampCollector>>,
    ) {
        *self.rt_timestamps.lock().unwrap_or_else(|p| p.into_inner()) = collector;
    }

    /// Install the owning device's shared [`ValueSyncScheduler`].
    pub(crate) fn set_value_sync_scheduler(&mut self, scheduler: Arc<ValueSyncScheduler>) {
        self.value_sync_scheduler = scheduler;
    }

    /// Install the owning device's guest virtual-allocation query and memory pinner for safe
    /// CPU-written value-wait evaluation.
    pub(crate) fn set_guest_memory_access(
        &self,
        va_query: Option<VirtualAllocationQueryCallback>,
        pinner: Option<Arc<dyn GuestMemoryPinner>>,
    ) {
        *self
            .virtual_allocation_query
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = va_query;
        *self.memory_pinner.lock().unwrap_or_else(|p| p.into_inner()) = pinner;
    }

    /// Snapshot a lightweight cycle-free submission context for deferred scheduler execution.
    pub(in crate::queue) fn queue_submit_ctx(&self) -> value_sync::QueueSubmitContext {
        value_sync::QueueSubmitContext {
            queue_id: self.queue_id,
            host: Arc::clone(&self.host),
            desc: self.desc,
            timeline: Arc::clone(&self.timeline),
            has_timeline: Arc::clone(&self.has_timeline),
            writes: Arc::clone(&self.writes),
            sync_cmd_pool: Arc::clone(&self.sync_cmd_pool),
            cmdlist_pool: Arc::clone(&self.cmdlist_pool),
            upload_tracker: Arc::clone(&self.upload_tracker),
            rt_timestamps: Arc::clone(&self.rt_timestamps),
            frame_sink: Arc::clone(&self.frame_sink),
            virtual_allocation_query: self
                .virtual_allocation_query
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone(),
            memory_pinner: self
                .memory_pinner
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone(),
        }
    }

    /// Non-blockingly harvest any completed RT GPU timestamp slots.
    pub(super) fn harvest_rt_timestamps(&self) {
        let collector = self
            .rt_timestamps
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        if let Some(collector) = collector {
            collector.harvest_completed();
        }
    }

    pub(super) fn notify_present_x_completed(&self, token: u64) {
        let pacer = self
            .frame_pacer
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        if let Some(pacer) = pacer {
            pacer.record_present(token);
        }
    }

    /// Attach or clear a per-queue [`XboxVirtualMemoryMapper`].
    ///
    /// When `None`, slot `31` (`+0xF8`) falls back to `D3D12RuntimeContext::current()`.
    pub fn set_xbox_vm_mapper(&self, mapper: Option<Arc<dyn XboxVirtualMemoryMapper>>) {
        *self
            .xbox_vm_mapper
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = mapper;
    }

    pub(super) fn resolve_xbox_vm_mapper(&self) -> Option<Arc<dyn XboxVirtualMemoryMapper>> {
        let per_queue = self
            .xbox_vm_mapper
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        if per_queue.is_some() {
            return per_queue;
        }
        D3D12RuntimeContext::current().and_then(|ctx| ctx.xbox_vm_mapper.clone())
    }

    pub(super) fn uma_importer(&self) -> Option<&Arc<UmaAutoImporter>> {
        self.uma_importer.as_ref()
    }

    /// Access the device's [`BufferAddressRegistry`] directly (falling back to `uma_importer`
    /// when a test queue attached only an importer).
    pub(super) fn buffer_addrs(&self) -> Option<&Arc<BufferAddressRegistry>> {
        self.buffer_addrs
            .as_ref()
            .or_else(|| self.uma_importer.as_ref().map(|u| u.buffer_addrs()))
    }

    /// Validate and present a live [`ID3D12Resource`] directly to the effective [`FrameSink`].
    ///
    /// Presentable textures are transitioned from their tracked subresource-0 layout to
    /// `CopySource` and back (omitting redundant barriers when already `CopySource`, and
    /// promoting `Undefined` to `Common` after copy) and must be created with
    /// `TextureUsage::copy_source = true` on backends that enforce usage flags.
    pub fn present_resource(&self, resource: &ID3D12Resource) -> HRESULT {
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::Present);
        self.value_sync_scheduler.drain_ready();
        let (tex_id, width, height, format) =
            match validate_presentable_resource(&self.host, resource) {
                Ok(info) => info,
                Err(hr) => return hr,
            };
        let tex_state = resource.state.inner.current_texture_state();
        self.present_image(tex_id, width, height, format, tex_state, resource)
    }

    /// Present the image in `tex_id`: `resource`'s texture, or one composed from planes, which
    /// is never `Undefined` and leaves `resource` for the frame inspector alone.
    fn present_image(
        &self,
        tex_id: TextureId,
        width: u32,
        height: u32,
        format: Format,
        tex_state: gantry_host_api::resource::ResourceState,
        resource: &ID3D12Resource,
    ) -> HRESULT {
        let Some(sink) = self.resolve_frame_sink() else {
            let frame_index = self.presented_frames.fetch_add(1, Ordering::AcqRel);
            crate::trace::record_presented_frame();
            self.maybe_probe_offscreen_rtv(frame_index, tex_id);
            crate::renderdoc::notify_frame_presented(self.host.as_ref(), frame_index, None);
            crate::frame_inspect::notify_frame_presented(
                &self.host,
                frame_index,
                Some(&resource.state.inner),
                None,
            );
            return S_OK;
        };

        sink.note_present_after_exit();
        if sink.is_quiet_exit() {
            std::thread::sleep(crate::dxgi::QUIET_PRESENT_PACE);
            return S_OK;
        }
        if sink.is_stop_requested() {
            return DXGI_ERROR_DEVICE_REMOVED;
        }

        // Present directly to the GPU-resident Vulkan swapchain FIRST when attached.
        let mut tex_state = tex_state;
        if let Some(presenter) = sink.native_presenter() {
            match presenter
                .present_texture_with_barrier_flag(tex_id, width, height, format, tex_state)
            {
                Ok((_, transitioned)) => {
                    if transitioned
                        && tex_state == gantry_host_api::resource::ResourceState::Undefined
                    {
                        resource.state.inner.set_tracked_texture_state(
                            gantry_host_api::resource::ResourceState::Common,
                        );
                        tex_state = gantry_host_api::resource::ResourceState::Common;
                    }
                }
                Err(GpuError::DeviceLost) => return DXGI_ERROR_DEVICE_REMOVED,
                Err(_) => return E_FAIL,
            }
        }

        // Zero-readback fast path: completely bypass StagingReadback, copy cmdlist, submit,
        // wait_fence, and CPU Vec alloc/unpack when no readback consumer is active.
        if !sink.needs_readback() {
            if self.has_async_readback.load(Ordering::Acquire) {
                self.clear_readback_flusher();
                let drained = {
                    let mut guard = self.ring_readback.lock().unwrap_or_else(|p| p.into_inner());
                    self.has_async_readback.store(false, Ordering::Release);
                    guard.take().and_then(|mut r| r.drain().ok())
                };
                if let Some(frames) = drained {
                    for h in frames.into_iter().flatten() {
                        sink.publish_with_meta_at(
                            h.frame,
                            Some(h.tex_id),
                            Some(h.tex_state),
                            Some(h.presented_at),
                        );
                    }
                }
            }
            let frame_index = self.presented_frames.fetch_add(1, Ordering::AcqRel);
            crate::trace::record_presented_frame();
            self.maybe_probe_offscreen_rtv(frame_index, tex_id);
            sink.advance_without_readback();
            crate::renderdoc::notify_frame_presented(self.host.as_ref(), frame_index, Some(&sink));
            crate::frame_inspect::notify_frame_presented(
                &self.host,
                frame_index,
                Some(&resource.state.inner),
                Some(&sink),
            );
            return S_OK;
        }

        // Everything below copies the frame back to the CPU.
        let _readback = crate::frame_cost::readback(sink.readback_reason());

        // One-shot synchronous path for FIRST_FRAME exact frame-0 capture.
        if sink.needs_sync_readback() {
            let drained = if self.has_async_readback.load(Ordering::Acquire) {
                self.clear_readback_flusher();
                let mut guard = self.ring_readback.lock().unwrap_or_else(|p| p.into_inner());
                self.has_async_readback.store(false, Ordering::Release);
                guard.take().and_then(|mut r| r.drain().ok())
            } else {
                None
            };
            if let Some(frames) = drained {
                for h in frames.into_iter().flatten() {
                    sink.publish_with_meta_at(
                        h.frame,
                        Some(h.tex_id),
                        Some(h.tex_state),
                        Some(h.presented_at),
                    );
                }
            }

            let rgba8 = {
                let mut guard = self.sync_readback.lock().unwrap_or_else(|p| p.into_inner());
                if guard.is_none() {
                    let readback = match StagingReadback::new(Arc::clone(&self.host)) {
                        Ok(rb) => rb,
                        Err(_) => return E_FAIL,
                    };
                    *guard = Some(readback);
                }
                let Some(readback) = guard.as_mut() else {
                    return E_FAIL;
                };
                match readback.readback_texture_rgba8(tex_id, width, height, format, tex_state) {
                    Ok(pixels) => pixels,
                    Err(_) => {
                        // `wait_fence` uses an infinite timeout, so an error indicates device loss
                        // or an invalid handle (or submit never succeeded). Drop the context so no
                        // stale/poisoned command list is reused and all host handles clean up once.
                        let _ = guard.take();
                        return E_FAIL;
                    }
                }
            };
            if tex_state == gantry_host_api::resource::ResourceState::Undefined {
                resource
                    .state
                    .inner
                    .set_tracked_texture_state(gantry_host_api::resource::ResourceState::Common);
            }

            let frame_index = self.presented_frames.fetch_add(1, Ordering::AcqRel);
            crate::trace::record_presented_frame();
            self.maybe_probe_offscreen_rtv(frame_index, tex_id);
            let elapsed_ms = self.created_at.elapsed().as_secs_f64() * 1000.0;
            sink.publish_with_meta(
                PresentedFrame {
                    width,
                    height,
                    rgba8,
                    frame_index,
                    elapsed_ms,
                },
                Some(tex_id),
                Some(tex_state),
            );
            crate::renderdoc::notify_frame_presented(self.host.as_ref(), frame_index, Some(&sink));
            crate::frame_inspect::notify_frame_presented(
                &self.host,
                frame_index,
                Some(&resource.state.inner),
                Some(&sink),
            );
            return S_OK;
        }

        // Async mode (FIRST_NONBLACK / continuous): non-blocking 2-slot ring-buffered readback.
        // Ensure the ring and its non-owning sink flusher are registered before submitting work so
        // `FrameSink::flush_pending_readbacks` can never miss even the very first async frame.
        {
            let mut guard = self.ring_readback.lock().unwrap_or_else(|p| p.into_inner());
            if guard.is_none() {
                let ring = match AsyncReadbackRing::new(Arc::clone(&self.host)) {
                    Ok(r) => r,
                    Err(_) => return E_FAIL,
                };
                *guard = Some(ring);
                self.has_async_readback.store(true, Ordering::Release);
            }
        }
        self.ensure_readback_flusher(&sink);

        let frame_index = self.presented_frames.load(Ordering::Acquire);
        let elapsed_ms = self.created_at.elapsed().as_secs_f64() * 1000.0;
        let harvested = {
            let mut guard = self.ring_readback.lock().unwrap_or_else(|p| p.into_inner());
            if guard.is_none() {
                let ring = match AsyncReadbackRing::new(Arc::clone(&self.host)) {
                    Ok(r) => r,
                    Err(_) => return E_FAIL,
                };
                *guard = Some(ring);
                self.has_async_readback.store(true, Ordering::Release);
            }
            let Some(ring) = guard.as_mut() else {
                return E_FAIL;
            };
            match ring.submit_and_harvest(
                tex_id,
                width,
                height,
                format,
                tex_state,
                frame_index,
                elapsed_ms,
            ) {
                Ok(frames) => frames,
                Err(_) => {
                    let _ = guard.take();
                    self.has_async_readback.store(false, Ordering::Release);
                    drop(guard);
                    self.clear_readback_flusher();
                    return E_FAIL;
                }
            }
        };
        if tex_state == gantry_host_api::resource::ResourceState::Undefined {
            resource
                .state
                .inner
                .set_tracked_texture_state(gantry_host_api::resource::ResourceState::Common);
        }

        let submitted_frame = self.presented_frames.fetch_add(1, Ordering::AcqRel);
        crate::trace::record_presented_frame();
        self.maybe_probe_offscreen_rtv(submitted_frame, tex_id);
        for h in harvested.into_iter().flatten() {
            sink.publish_with_meta_at(
                h.frame,
                Some(h.tex_id),
                Some(h.tex_state),
                Some(h.presented_at),
            );
        }
        crate::renderdoc::notify_frame_presented(self.host.as_ref(), submitted_frame, Some(&sink));
        crate::frame_inspect::notify_frame_presented(
            &self.host,
            submitted_frame,
            Some(&resource.state.inner),
            Some(&sink),
        );
        S_OK
    }

    /// Run the one-shot `NYXIA_TRACE_D3D12`-only offscreen RTV pixel probe at frame 500.
    fn maybe_probe_offscreen_rtv(&self, frame_index: u64, presented_tex: TextureId) {
        if !crate::trace::d3d12_trace_enabled() || frame_index != DIAG_RTV_READBACK_FRAME {
            return;
        }
        static FIRED: AtomicBool = AtomicBool::new(false);
        self.maybe_probe_offscreen_rtv_with(&FIRED, frame_index, presented_tex, |l| {
            emit_queue_diag_line(&l)
        });
    }

    fn maybe_probe_offscreen_rtv_with(
        &self,
        fired: &AtomicBool,
        frame_index: u64,
        presented_tex: TextureId,
        emit: impl FnOnce(String),
    ) {
        if frame_index != DIAG_RTV_READBACK_FRAME || fired.swap(true, Ordering::AcqRel) {
            return;
        }
        let weak = self
            .last_drawn_rtv0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        let Some(weak) = weak else {
            return;
        };
        let Some(inner) = weak.upgrade() else {
            return;
        };
        if !Arc::ptr_eq(&inner.host, &self.host) {
            return;
        }
        let ResourceHandle::Texture {
            id: diag_tex,
            format,
        } = inner.handle
        else {
            return;
        };
        if diag_tex == presented_tex {
            return;
        }
        let desc = inner.desc;
        if desc.dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || desc.width == 0
            || desc.height == 0
            || desc.width > u64::from(u32::MAX)
            || desc.sample_desc.count > 1
            || desc.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL != 0
            || !is_direct_present_format_supported(format)
        {
            return;
        }
        let width = desc.width as u32;
        let height = desc.height;
        if compute_readback_layout(width, height, 4).is_err() {
            return;
        }
        let tex_state = inner.current_texture_state();
        let mut rb = match StagingReadback::new(Arc::clone(&self.host)) {
            Ok(rb) => rb,
            Err(_) => return,
        };
        let rgba8_res = rb.readback_texture_rgba8(diag_tex, width, height, format, tex_state);
        drop(rb);
        let Ok(rgba8) = rgba8_res else {
            return;
        };
        if tex_state == gantry_host_api::resource::ResourceState::Undefined {
            inner.set_tracked_texture_state(gantry_host_api::resource::ResourceState::Common);
        }
        let (max_rgb, max_alpha, nonzero_px) = compute_rgba8_pixel_stats(&rgba8);
        emit(crate::trace::format_diag_rtv_readback_trace(
            frame_index,
            diag_tex,
            width,
            height,
            format,
            tex_state,
            max_rgb,
            max_alpha,
            nonzero_px,
        ));
    }

    /// Raw-pointer wrapper around [`Self::present_resource`].
    ///
    /// Rejects null or misaligned pointers with `E_INVALIDARG`.
    ///
    /// # Safety
    /// Any non-null, properly aligned `resource` pointer must refer to a live
    /// `ID3D12Resource` COM object for the duration of this call.
    pub unsafe fn present_resource_ptr(&self, resource: *mut c_void) -> HRESULT {
        if resource.is_null() || (resource as usize) % align_of::<ID3D12Resource>() != 0 {
            return E_INVALIDARG;
        }
        // SAFETY: Caller guarantees any non-null, properly aligned pointer refers to a live
        // `ID3D12Resource` COM object for the duration of this call.
        let Some(res) = (unsafe { ID3D12Resource::from_raw(resource) }) else {
            return E_INVALIDARG;
        };
        self.present_resource(res)
    }
}

/// Returns `true` if `format` is supported by direct queue presentation.
pub(crate) const fn is_direct_present_format_supported(format: Format) -> bool {
    matches!(
        format,
        Format::R8G8B8A8Unorm
            | Format::R8G8B8A8UnormSrgb
            | Format::B8G8R8A8Unorm
            | Format::B8G8R8A8UnormSrgb
            | Format::R10G10B10A2Unorm
    )
}

fn validate_presentable_resource(
    expected_host: &Arc<dyn HostGpu>,
    resource: &ID3D12Resource,
) -> Result<(TextureId, u32, u32, Format), HRESULT> {
    if !Arc::ptr_eq(&resource.state.inner.host, expected_host) {
        return Err(E_INVALIDARG);
    }
    let desc = resource.state.inner.desc;
    if desc.dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
        return Err(E_INVALIDARG);
    }
    let ResourceHandle::Texture { id, format } = resource.state.inner.handle else {
        return Err(E_INVALIDARG);
    };
    if desc.width == 0 || desc.height == 0 || desc.width > u64::from(u32::MAX) {
        return Err(E_INVALIDARG);
    }
    if desc.sample_desc.count > 1 {
        return Err(E_INVALIDARG);
    }
    if desc.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL != 0 {
        return Err(E_INVALIDARG);
    }
    if !is_direct_present_format_supported(format) {
        return Err(E_INVALIDARG);
    }
    let width = desc.width as u32;
    let height = desc.height;
    if compute_readback_layout(width, height, 4).is_err() {
        return Err(E_INVALIDARG);
    }
    Ok((id, width, height, format))
}

impl ComImpl for CommandQueueState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12COMMAND_QUEUE,
    ];
}

/// `ID3D12CommandQueue` COM object type.
pub type ID3D12CommandQueue = ComObject<ID3D12CommandQueueVtbl, CommandQueueState>;

impl ID3D12CommandQueue {
    /// Delegate to [`CommandQueueState::set_frame_sink`].
    pub fn set_frame_sink(&self, sink: Option<Arc<FrameSink>>) {
        self.state.set_frame_sink(sink);
    }

    /// Delegate to [`CommandQueueState::set_xbox_vm_mapper`].
    pub fn set_xbox_vm_mapper(&self, mapper: Option<Arc<dyn XboxVirtualMemoryMapper>>) {
        self.state.set_xbox_vm_mapper(mapper);
    }

    /// Delegate to [`CommandQueueState::presented_frame_count`].
    #[must_use]
    pub fn presented_frame_count(&self) -> u64 {
        self.state.presented_frame_count()
    }

    /// Delegate to [`CommandQueueState::flush_readback`].
    pub fn flush_readback(&self) -> gantry_host_api::GpuResult<()> {
        self.state.flush_readback()
    }

    /// Delegate to [`CommandQueueState::present_resource`].
    pub fn present_resource(&self, resource: &ID3D12Resource) -> HRESULT {
        self.state.present_resource(resource)
    }

    /// Delegate to [`CommandQueueState::present_resource_ptr`].
    ///
    /// # Safety
    /// Same safety contract as [`CommandQueueState::present_resource_ptr`].
    pub unsafe fn present_resource_ptr(&self, resource: *mut c_void) -> HRESULT {
        // SAFETY: Caller upholds the `CommandQueueState::present_resource_ptr` contract.
        unsafe { self.state.present_resource_ptr(resource) }
    }
}

/// Create a new `ID3D12CommandQueue` COM object wired to a device's descriptor registry,
/// optional UMA auto-importer, and virtual-allocation query.
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_command_queue_for_device(
    host: Arc<dyn HostGpu>,
    upload_tracker: Arc<UploadTracker>,
    descriptors: Arc<DescriptorRegistry>,
    desc: D3D12_COMMAND_QUEUE_DESC,
    origin: DeviceOrigin,
    uma_importer: Option<Arc<UmaAutoImporter>>,
    buffer_addrs: Option<Arc<BufferAddressRegistry>>,
    _virtual_allocation_query: Option<VirtualAllocationQueryCallback>,
) -> ComPtr<ID3D12CommandQueue> {
    let vtbl = match origin {
        DeviceOrigin::Windows => &QUEUE_VTBL,
        DeviceOrigin::Xbox => &QUEUE_VTBL_XBOX,
    };
    let cmdlist_pool = get_or_create_cmdlist_pool(&host);
    let ptr = ComObject::new(
        vtbl,
        CommandQueueState {
            host,
            upload_tracker,
            descriptors,
            desc,
            device_origin: origin,
            queue_id: alloc_queue_id(),
            value_sync_scheduler: Arc::new(ValueSyncScheduler::new()),
            virtual_allocation_query: Mutex::new(_virtual_allocation_query),
            memory_pinner: Mutex::new(None),
            frame_sink: Arc::new(Mutex::new(None)),
            xbox_vm_mapper: Mutex::new(None),
            uma_importer,
            buffer_addrs,
            sync_readback: Mutex::new(None),
            plane_state: Default::default(),
            ring_readback: Arc::new(Mutex::new(None)),
            readback_flusher: Mutex::new(None),
            has_async_readback: AtomicBool::new(false),
            presented_frames: AtomicU64::new(0),
            last_drawn_rtv0: Arc::new(Mutex::new(None)),
            created_at: Instant::now(),
            sync_cmd_pool: Arc::new(Mutex::new(Vec::new())),
            cmdlist_pool,
            timeline: Arc::new(Mutex::new(None)),
            has_timeline: Arc::new(AtomicBool::new(false)),
            writes: Arc::new(QueueWrites::default()),
            chunk_chain_fence: Mutex::new(None),
            frame_pacer: Mutex::new(None),
            rt_timestamps: Arc::new(Mutex::new(None)),
            com_this: AtomicUsize::new(0),
            device: Default::default(),
        },
    );
    let this = ptr.as_void_ptr();
    ptr.state.com_this.store(this as usize, Ordering::Release);
    register_queue(this);
    ptr
}

/// Create a new `ID3D12CommandQueue` COM object with the vtable layout for `origin` and a
/// shared device [`DescriptorRegistry`].
pub fn new_command_queue_for_origin_with_descriptors(
    host: Arc<dyn HostGpu>,
    upload_tracker: Arc<UploadTracker>,
    descriptors: Arc<DescriptorRegistry>,
    desc: D3D12_COMMAND_QUEUE_DESC,
    origin: DeviceOrigin,
) -> ComPtr<ID3D12CommandQueue> {
    new_command_queue_for_device(
        host,
        upload_tracker,
        descriptors,
        desc,
        origin,
        None,
        None,
        None,
    )
}

/// Create a new `ID3D12CommandQueue` COM object with the vtable layout for `origin`.
pub fn new_command_queue_for_origin(
    host: Arc<dyn HostGpu>,
    upload_tracker: Arc<UploadTracker>,
    desc: D3D12_COMMAND_QUEUE_DESC,
    origin: DeviceOrigin,
) -> ComPtr<ID3D12CommandQueue> {
    new_command_queue_for_origin_with_descriptors(
        host,
        upload_tracker,
        Arc::new(DescriptorRegistry::new()),
        desc,
        origin,
    )
}

/// Create a new Windows-origin `ID3D12CommandQueue` COM object.
pub fn new_command_queue(
    host: Arc<dyn HostGpu>,
    upload_tracker: Arc<UploadTracker>,
    desc: D3D12_COMMAND_QUEUE_DESC,
) -> ComPtr<ID3D12CommandQueue> {
    new_command_queue_for_origin(host, upload_tracker, desc, DeviceOrigin::Windows)
}
