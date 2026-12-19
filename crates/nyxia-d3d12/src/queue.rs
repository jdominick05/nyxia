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
//! slot `24` (`+0xC0`), `PresentX` at slot `32` (`+0x100`), and `ExecuteCommandListsX` at slot
//! `35` (`+0x118`).

use std::collections::HashSet;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Instant;

use gantry_host_api::command::SubmitDesc;
use gantry_host_api::resource::Format;
use gantry_host_api::{GpuError, HostGpu, TextureId};

use crate::cmdlist::ID3D12GraphicsCommandList;
use crate::com::{
    ComImpl, ComObject, ComPtr, DXGI_ERROR_DEVICE_REMOVED, E_FAIL, E_INVALIDARG, E_NOTIMPL, GUID,
    HRESULT, IID_ID3D12COMMAND_QUEUE, IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE,
    IUnknownVtbl, S_OK, unknown_vtbl,
};
use crate::device::DeviceOrigin;
use crate::dxgi::{FrameSink, PresentedFrame, StagingReadback, compute_readback_layout};
use crate::exports::D3D12RuntimeContext;
use crate::fence::ID3D12Fence;
use crate::resource::{ID3D12Resource, ResourceHandle, UploadTracker};
use crate::types::{
    D3D12_COMMAND_QUEUE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
};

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

/// Process-wide cap on `NYXIA_TRACE_D3D12`-gated `PresentX` trace lines.
const QUEUE_PRESENT_X_TRACE_CAP: u32 = 64;

/// Process-wide cap on `NYXIA_TRACE_D3D12`-gated `ExecuteCommandListsX` trace lines.
const QUEUE_EXECUTE_COMMAND_LISTS_X_TRACE_CAP: u32 = 64;

/// Process-wide cap on `NYXIA_TRACE_D3D12`-gated `SuspendX` trace lines.
const QUEUE_SUSPEND_X_TRACE_CAP: u32 = 64;

/// Process-wide cap on `NYXIA_TRACE_D3D12`-gated `ResumeX` trace lines.
const QUEUE_RESUME_X_TRACE_CAP: u32 = 64;

/// Synthetic GPU/CPU timestamp clock frequency in ticks per second (1 GHz virtual clock).
pub const QUEUE_TIMESTAMP_FREQUENCY_HZ: u64 = 1_000_000_000;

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

const _: () = {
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
static ACTIVE_QUEUES: OnceLock<RwLock<HashSet<usize>>> = OnceLock::new();

fn active_queues() -> &'static RwLock<HashSet<usize>> {
    ACTIVE_QUEUES.get_or_init(|| RwLock::new(HashSet::new()))
}

fn register_queue(this: *mut c_void) {
    let key = this as usize;
    if key == 0 {
        return;
    }
    active_queues()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key);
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
        .contains(&key)
}

/// Win64 ABI signature for `ID3D12CommandQueue::GetTimestampFrequency`.
pub type QueueGetTimestampFrequencyFn = unsafe extern "win64" fn(*mut c_void, *mut u64) -> HRESULT;

/// Win64 ABI signature for `ID3D12CommandQueue::GetClockCalibration`.
pub type QueueGetClockCalibrationFn =
    unsafe extern "win64" fn(*mut c_void, *mut u64, *mut u64) -> HRESULT;

/// Win64 ABI signature for dual-convention `ID3D12CommandQueue::GetDesc`.
pub type QueueGetDescFn =
    unsafe extern "win64" fn(*mut c_void, *mut c_void) -> *mut D3D12_COMMAND_QUEUE_DESC;

/// Win64 ABI signature shared by every Xbox queue discovery slot stub.
///
/// Only the raw argument register values `this`, `arg1`, `arg2`, and `arg3` are observed;
/// they are never dereferenced.
pub type XboxQueueExtensionFn = unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32;

/// One 8-byte vtable slot at offset `0x80` (slot `16`) in [`ID3D12CommandQueueVtbl`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union QueueSlot16 {
    /// Windows-origin `ID3D12CommandQueue::GetTimestampFrequency`.
    pub get_timestamp_frequency: QueueGetTimestampFrequencyFn,
    /// Xbox-origin `ID3D12CommandQueue::Signal`.
    pub signal: unsafe extern "win64" fn(*mut c_void, *mut c_void, u64) -> HRESULT,
    /// Generic 4-word `i32`-returning extension slot.
    pub ext: XboxQueueExtensionFn,
}

impl QueueSlot16 {
    /// Return the raw code address stored in this vtable slot without calling it.
    #[must_use]
    pub fn addr(self) -> usize {
        // SAFETY: All union variants are non-null 8-byte Win64 function pointers.
        unsafe { self.ext as usize }
    }
}

/// One 8-byte vtable slot at offset `0x88` (slot `17`) in [`ID3D12CommandQueueVtbl`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union QueueSlot17 {
    /// Windows-origin `ID3D12CommandQueue::GetClockCalibration`.
    pub get_clock_calibration: QueueGetClockCalibrationFn,
    /// Xbox-origin `ID3D12CommandQueue::Wait`.
    pub wait: unsafe extern "win64" fn(*mut c_void, *mut c_void, u64) -> HRESULT,
    /// Generic 4-word `i32`-returning extension slot.
    pub ext: XboxQueueExtensionFn,
}

impl QueueSlot17 {
    /// Return the raw code address stored in this vtable slot without calling it.
    #[must_use]
    pub fn addr(self) -> usize {
        // SAFETY: All union variants are non-null 8-byte Win64 function pointers.
        unsafe { self.ext as usize }
    }
}

/// One 8-byte vtable slot at offset `0x90` (slot `18`) in [`ID3D12CommandQueueVtbl`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union QueueSlot18 {
    /// Windows-origin dual-convention `ID3D12CommandQueue::GetDesc`.
    pub get_desc: QueueGetDescFn,
    /// Xbox-origin `ID3D12CommandQueue::GetTimestampFrequency`.
    pub get_timestamp_frequency: QueueGetTimestampFrequencyFn,
}

impl QueueSlot18 {
    /// Return the raw code address stored in this vtable slot without calling it.
    #[must_use]
    pub fn addr(self) -> usize {
        // SAFETY: Both union variants are non-null 8-byte Win64 function pointers.
        unsafe { self.get_timestamp_frequency as usize }
    }
}

/// One 8-byte vtable slot in [`ID3D12CommandQueueXboxDiscoveryVtbl`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union XboxQueueDiscoverySlot {
    /// Generic 4-word `i32`-returning extension slot or traced `E_NOTIMPL` stub.
    pub ext: XboxQueueExtensionFn,
    /// Xbox-origin slot `19` (`+0x98`): `ID3D12CommandQueue::GetClockCalibration`.
    pub get_clock_calibration: QueueGetClockCalibrationFn,
    /// Xbox-origin slot `20` (`+0xA0`): dual-convention `ID3D12CommandQueue::GetDesc`.
    pub get_desc: QueueGetDescFn,
    /// Xbox-origin slot `35` (`+0x118`): `ID3D12CommandQueue::ExecuteCommandListsX`.
    pub execute_command_lists_x:
        unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void, u64, u32) -> HRESULT,
}

impl XboxQueueDiscoverySlot {
    /// Return the raw code address stored in this vtable slot without calling it.
    #[must_use]
    pub fn addr(self) -> usize {
        // SAFETY: All union variants are non-null 8-byte Win64 function pointers.
        unsafe { self.ext as usize }
    }
}

/// Trailing nyxia-owned Xbox queue discovery vtable region (32 function pointers).
///
/// Appended after slots `0..=18` in [`ID3D12CommandQueueVtbl`]; byte offset 152, size 256 bytes.
/// On Windows-origin queues, slot `32` (index `13`, byte offset `0x100`) is bound to `PresentX`
/// and the other 31 slots are distinct traced `E_NOTIMPL` stubs. On Xbox-origin queues, slots
/// `19` (`GetClockCalibration`), `20` (`GetDesc`), `23` (`SuspendX`), `24` (`ResumeX`), `32`
/// (`PresentX`), and `35` (`ExecuteCommandListsX`) are bound and the remaining slots are distinct
/// traced `E_NOTIMPL` stubs.
#[repr(C)]
pub struct ID3D12CommandQueueXboxDiscoveryVtbl {
    /// Discovery-tail entries for slots `19..=50`, offset by [`XBOX_QUEUE_EXT_BASE_SLOT`].
    pub slots: [XboxQueueDiscoverySlot; XBOX_QUEUE_EXT_SLOT_COUNT],
}

impl ID3D12CommandQueueXboxDiscoveryVtbl {
    /// Return the raw code address of discovery slot `index` (`0..32`).
    #[must_use]
    pub fn slot_addr(&self, index: usize) -> usize {
        self.slots[index].addr()
    }
}

/// `ID3D12CommandQueue` Win64 COM vtable: the canonical 19-slot public prefix (`0..=18`)
/// followed by the nyxia-owned 32-slot Xbox queue discovery region (`19..=50`).
#[repr(C)]
pub struct ID3D12CommandQueueVtbl {
    /// `IUnknown` base (slots 0..=2).
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData` (slot 3).
    pub get_private_data:
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT,
    /// `ID3D12Object::SetPrivateData` (slot 4).
    pub set_private_data:
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT,
    /// `ID3D12Object::SetPrivateDataInterface` (slot 5).
    pub set_private_data_interface:
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT,
    /// `ID3D12Object::SetName` (slot 6).
    pub set_name: unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT,
    /// `ID3D12DeviceChild::GetDevice` (slot 7).
    pub get_device: unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    /// `ID3D12CommandQueue::UpdateTileMappings` (slot 8, void no-op).
    pub update_tile_mappings: unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        u32,
        *const c_void,
        *const c_void,
        *mut c_void,
        u32,
        *const c_void,
        *const c_void,
        *const c_void,
        u32,
    ),
    /// `ID3D12CommandQueue::CopyTileMappings` (slot 9, void no-op).
    pub copy_tile_mappings: unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        *const c_void,
        *mut c_void,
        *const c_void,
        *const c_void,
        u32,
    ),
    /// `ID3D12CommandQueue::ExecuteCommandLists` (slot 10).
    pub execute_command_lists: unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void),
    /// `ID3D12CommandQueue::SetMarker` (slot 11, void no-op).
    pub set_marker: unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32),
    /// `ID3D12CommandQueue::BeginEvent` (slot 12, void no-op).
    pub begin_event: unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32),
    /// `ID3D12CommandQueue::EndEvent` (slot 13, void no-op).
    pub end_event: unsafe extern "win64" fn(*mut c_void),
    /// `ID3D12CommandQueue::Signal` (slot 14).
    pub signal: unsafe extern "win64" fn(*mut c_void, *mut c_void, u64) -> HRESULT,
    /// `ID3D12CommandQueue::Wait` (slot 15).
    pub wait: unsafe extern "win64" fn(*mut c_void, *mut c_void, u64) -> HRESULT,
    /// Slot 16 (`+0x80`): Windows `GetTimestampFrequency` / Xbox `Signal`.
    pub get_timestamp_frequency: QueueSlot16,
    /// Slot 17 (`+0x88`): Windows `GetClockCalibration` / Xbox `Wait`.
    pub get_clock_calibration: QueueSlot17,
    /// Slot 18 (`+0x90`): Windows dual-convention `GetDesc` / Xbox `GetTimestampFrequency`.
    pub get_desc: QueueSlot18,
    /// Nyxia-owned Xbox queue discovery region (slots 19..=50, byte offset 152).
    pub xbox_discovery: ID3D12CommandQueueXboxDiscoveryVtbl,
}

/// Inner state of `ID3D12CommandQueue`.
pub struct CommandQueueState {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Upload tracker for flushing persistently-mapped buffers before submit.
    pub upload_tracker: Arc<UploadTracker>,
    /// Queue description.
    pub desc: D3D12_COMMAND_QUEUE_DESC,
    /// Creation origin controlling which `ID3D12CommandQueue` vtable layout is bound.
    pub device_origin: DeviceOrigin,
    /// Optional per-queue frame sink overriding `D3D12RuntimeContext::current()`.
    frame_sink: Mutex<Option<Arc<FrameSink>>>,
    /// Lazily initialized texture readback context (never allocated in headless mode).
    readback: Mutex<Option<StagingReadback>>,
    /// Count of validated direct-present calls (both published and headless).
    presented_frames: AtomicU64,
    /// Creation timestamp used for `PresentedFrame::elapsed_ms`.
    created_at: Instant,
    /// Registered COM object pointer cleared from `ACTIVE_QUEUES` on drop.
    com_this: AtomicUsize,
}

impl Drop for CommandQueueState {
    fn drop(&mut self) {
        let this = self.com_this.load(Ordering::Acquire);
        if this != 0 {
            unregister_queue(this as *mut c_void);
        }
    }
}

impl CommandQueueState {
    /// Attach or clear a per-queue [`FrameSink`].
    ///
    /// When `None`, direct presentation falls back to `D3D12RuntimeContext::current()`.
    pub fn set_frame_sink(&self, sink: Option<Arc<FrameSink>>) {
        *self.frame_sink.lock().unwrap_or_else(|p| p.into_inner()) = sink;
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

    /// Validate and present a live [`ID3D12Resource`] directly to the effective [`FrameSink`].
    ///
    /// Presentable textures are transitioned `ResourceState::Common -> CopySource -> Common`
    /// during readback and must be created with `TextureUsage::copy_source = true` on backends
    /// that enforce usage flags.
    pub fn present_resource(&self, resource: &ID3D12Resource) -> HRESULT {
        let (tex_id, width, height, format) =
            match validate_presentable_resource(&self.host, resource) {
                Ok(info) => info,
                Err(hr) => return hr,
            };

        let Some(sink) = self.resolve_frame_sink() else {
            self.presented_frames.fetch_add(1, Ordering::AcqRel);
            crate::trace::record_presented_frame();
            return S_OK;
        };

        if sink.is_stop_requested() {
            return DXGI_ERROR_DEVICE_REMOVED;
        }

        let rgba8 = {
            let mut guard = self.readback.lock().unwrap_or_else(|p| p.into_inner());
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
            match readback.readback_texture_rgba8(tex_id, width, height, format) {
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

        let frame_index = self.presented_frames.fetch_add(1, Ordering::AcqRel);
        crate::trace::record_presented_frame();
        let elapsed_ms = self.created_at.elapsed().as_secs_f64() * 1000.0;
        sink.publish(PresentedFrame {
            width,
            height,
            rgba8,
            frame_index,
            elapsed_ms,
        });
        S_OK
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

    /// Delegate to [`CommandQueueState::presented_frame_count`].
    #[must_use]
    pub fn presented_frame_count(&self) -> u64 {
        self.state.presented_frame_count()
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

static QUEUE_VTBL: ID3D12CommandQueueVtbl = ID3D12CommandQueueVtbl {
    unknown: unknown_vtbl::<ID3D12CommandQueueVtbl, CommandQueueState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: stub_get_device,
    update_tile_mappings: stub_update_tile_mappings,
    copy_tile_mappings: stub_copy_tile_mappings,
    execute_command_lists: queue_execute_command_lists,
    set_marker: stub_set_marker,
    begin_event: stub_begin_event,
    end_event: stub_end_event,
    signal: queue_signal,
    wait: queue_wait,
    get_timestamp_frequency: QueueSlot16 {
        get_timestamp_frequency: queue_get_timestamp_frequency,
    },
    get_clock_calibration: QueueSlot17 {
        get_clock_calibration: queue_get_clock_calibration,
    },
    get_desc: QueueSlot18 {
        get_desc: queue_get_desc,
    },
    xbox_discovery: discovery_vtbl(),
};

static QUEUE_VTBL_XBOX: ID3D12CommandQueueVtbl = ID3D12CommandQueueVtbl {
    unknown: unknown_vtbl::<ID3D12CommandQueueVtbl, CommandQueueState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: stub_get_device,
    update_tile_mappings: stub_update_tile_mappings,
    copy_tile_mappings: stub_copy_tile_mappings,
    execute_command_lists: queue_execute_command_lists,
    set_marker: stub_set_marker,
    begin_event: stub_begin_event,
    end_event: stub_end_event,
    signal: queue_signal,
    wait: queue_wait,
    get_timestamp_frequency: QueueSlot16 {
        signal: queue_signal,
    },
    get_clock_calibration: QueueSlot17 { wait: queue_wait },
    get_desc: QueueSlot18 {
        get_timestamp_frequency: queue_get_timestamp_frequency,
    },
    xbox_discovery: discovery_vtbl_xbox(),
};

/// Create a new `ID3D12CommandQueue` COM object with the vtable layout for `origin`.
pub fn new_command_queue_for_origin(
    host: Arc<dyn HostGpu>,
    upload_tracker: Arc<UploadTracker>,
    desc: D3D12_COMMAND_QUEUE_DESC,
    origin: DeviceOrigin,
) -> ComPtr<ID3D12CommandQueue> {
    let vtbl = match origin {
        DeviceOrigin::Windows => &QUEUE_VTBL,
        DeviceOrigin::Xbox => &QUEUE_VTBL_XBOX,
    };
    let ptr = ComObject::new(
        vtbl,
        CommandQueueState {
            host,
            upload_tracker,
            desc,
            device_origin: origin,
            frame_sink: Mutex::new(None),
            readback: Mutex::new(None),
            presented_frames: AtomicU64::new(0),
            created_at: Instant::now(),
            com_this: AtomicUsize::new(0),
        },
    );
    let this = ptr.as_void_ptr();
    ptr.state.com_this.store(this as usize, Ordering::Release);
    register_queue(this);
    ptr
}

/// Create a new Windows-origin `ID3D12CommandQueue` COM object.
pub fn new_command_queue(
    host: Arc<dyn HostGpu>,
    upload_tracker: Arc<UploadTracker>,
    desc: D3D12_COMMAND_QUEUE_DESC,
) -> ComPtr<ID3D12CommandQueue> {
    new_command_queue_for_origin(host, upload_tracker, desc, DeviceOrigin::Windows)
}

macro_rules! queue_xbox_discovery_stub {
    ($name:ident, $index:expr) => {
        /// Traced `E_NOTIMPL` discovery stub that never dereferences its arguments.
        unsafe extern "win64" fn $name(
            this: *mut c_void,
            arg1: usize,
            arg2: usize,
            arg3: usize,
        ) -> i32 {
            trace_queue_ext_slot($index, this, arg1, arg2, arg3);
            E_NOTIMPL
        }
    };
}

queue_xbox_discovery_stub!(queue_xbox_ext_slot_00, 0);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_01, 1);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_02, 2);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_03, 3);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_04, 4);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_05, 5);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_06, 6);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_07, 7);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_08, 8);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_09, 9);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_10, 10);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_11, 11);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_12, 12);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_14, 14);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_15, 15);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_16, 16);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_17, 17);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_18, 18);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_19, 19);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_20, 20);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_21, 21);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_22, 22);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_23, 23);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_24, 24);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_25, 25);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_26, 26);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_27, 27);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_28, 28);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_29, 29);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_30, 30);
queue_xbox_discovery_stub!(queue_xbox_ext_slot_31, 31);

/// Xbox `ID3D12CommandQueue::PresentX` handler (vtable slot `32`, discovery index `13`,
/// byte offset `0x100`).
///
/// Validates the active queue pointer, plane count (`1..=4`), and plane 0 resource pointer,
/// then delegates direct presentation to [`CommandQueueState::present_resource_ptr`].
unsafe extern "win64" fn xbox_queue_present_x(
    this: *mut c_void,
    plane_count: usize,
    p_plane_params: usize,
    _p_present_params: usize,
) -> i32 {
    if !is_active_queue(this) {
        trace_present_x(0, 0, 0, E_INVALIDARG);
        return E_INVALIDARG;
    }
    let planes = plane_count as u32;
    if !(1..=XBOX_QUEUE_PRESENT_X_MAX_PLANES).contains(&planes) || p_plane_params == 0 {
        trace_present_x(planes, 0, 0, E_INVALIDARG);
        return E_INVALIDARG;
    }
    // SAFETY: Caller passes a readable array of at least `planes` elements of
    // `D3D12XBOX_PRESENT_PLANE_PARAMETERS`; `read_unaligned` tolerates arbitrary alignment.
    let plane0 = unsafe {
        std::ptr::read_unaligned(p_plane_params as *const D3D12XBOX_PRESENT_PLANE_PARAMETERS)
    };
    if plane0.resource_count == 0 || plane0.pp_resources.is_null() {
        trace_present_x(planes, plane0.token, plane0.resource_count, E_INVALIDARG);
        return E_INVALIDARG;
    }
    // SAFETY: `plane0.pp_resources` was checked non-null and `plane0.resource_count > 0`;
    // `read_unaligned` tolerates arbitrary alignment.
    let res_ptr = unsafe { std::ptr::read_unaligned(plane0.pp_resources) };
    // SAFETY: `this` is registered in `ACTIVE_QUEUES`, so it refers to a live
    // `ID3D12CommandQueue` COM object for the duration of this call.
    let Some(queue) = (unsafe { ID3D12CommandQueue::from_raw(this) }) else {
        trace_present_x(planes, plane0.token, plane0.resource_count, E_INVALIDARG);
        return E_INVALIDARG;
    };
    // SAFETY: `present_resource_ptr` rejects null and misaligned resource pointers.
    let hr = unsafe { queue.state.present_resource_ptr(res_ptr) };
    trace_present_x(planes, plane0.token, plane0.resource_count, hr);
    hr
}

/// Xbox `ID3D12CommandQueue::SuspendX` handler (vtable slot `23`, discovery index `4`,
/// byte offset `0xB8`).
///
/// Validates `this` via [`is_active_queue`], emits a capped privacy-safe trace when
/// `NYXIA_TRACE_D3D12` is set, and returns `S_OK`.
unsafe extern "win64" fn xbox_queue_suspend_x(
    this: *mut c_void,
    flags: usize,
    _arg2: usize,
    _arg3: usize,
) -> i32 {
    let flag_bits = flags as u32;
    if !is_active_queue(this) {
        trace_suspend_x(flag_bits, E_INVALIDARG);
        return E_INVALIDARG;
    }
    trace_suspend_x(flag_bits, S_OK);
    S_OK
}

/// Xbox `ID3D12CommandQueue::ResumeX` handler (vtable slot `24`, discovery index `5`,
/// byte offset `0xC0`).
///
/// Validates `this` via [`is_active_queue`], emits a capped privacy-safe trace when
/// `NYXIA_TRACE_D3D12` is set, and returns `S_OK`.
unsafe extern "win64" fn xbox_queue_resume_x(
    this: *mut c_void,
    _arg1: usize,
    _arg2: usize,
    _arg3: usize,
) -> i32 {
    if !is_active_queue(this) {
        trace_resume_x(E_INVALIDARG);
        return E_INVALIDARG;
    }
    trace_resume_x(S_OK);
    S_OK
}

/// Xbox `ID3D12CommandQueue::ExecuteCommandListsX` handler (vtable slot `35`, discovery index
/// `16`, byte offset `0x118`).
///
/// Validates `this` via [`is_active_queue`], rejects `num_command_lists > 0` with a null
/// `command_lists` pointer, delegates non-empty submissions to `queue_execute_command_lists`,
/// emits a capped privacy-safe trace when `NYXIA_TRACE_D3D12` is set, and returns `S_OK`.
unsafe extern "win64" fn xbox_queue_execute_command_lists_x(
    this: *mut c_void,
    num_command_lists: u32,
    command_lists: *const *mut c_void,
    frame_pipeline_token: u64,
    flags: u32,
) -> HRESULT {
    if !is_active_queue(this) {
        trace_execute_command_lists_x(num_command_lists, frame_pipeline_token, flags, E_INVALIDARG);
        return E_INVALIDARG;
    }
    if num_command_lists > 0 && command_lists.is_null() {
        trace_execute_command_lists_x(num_command_lists, frame_pipeline_token, flags, E_INVALIDARG);
        return E_INVALIDARG;
    }
    if num_command_lists > 0 {
        // SAFETY: Caller passes `num_command_lists` valid command-list pointers when non-zero;
        // `queue_execute_command_lists` validates each element pointer and closed state.
        unsafe { queue_execute_command_lists(this, num_command_lists, command_lists) };
    }
    trace_execute_command_lists_x(num_command_lists, frame_pipeline_token, flags, S_OK);
    S_OK
}

/// Build the nyxia-owned Windows-origin discovery vtable for slots `19..=50`.
///
/// Slot `32` (index `13`, byte offset `0x100`) points at `xbox_queue_present_x`; every
/// other slot points at a distinct traced `E_NOTIMPL` stub.
#[must_use]
pub const fn discovery_vtbl() -> ID3D12CommandQueueXboxDiscoveryVtbl {
    ID3D12CommandQueueXboxDiscoveryVtbl {
        slots: [
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_00,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_01,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_02,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_03,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_04,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_05,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_06,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_07,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_08,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_09,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_10,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_11,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_12,
            },
            XboxQueueDiscoverySlot {
                ext: xbox_queue_present_x,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_14,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_15,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_16,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_17,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_18,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_19,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_20,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_21,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_22,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_23,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_24,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_25,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_26,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_27,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_28,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_29,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_30,
            },
            XboxQueueDiscoverySlot {
                ext: queue_xbox_ext_slot_31,
            },
        ],
    }
}

/// Build the Xbox-origin discovery vtable for slots `19..=50`.
///
/// Binds slot `19` (`GetClockCalibration`), slot `20` (`GetDesc`), slot `23` (`SuspendX`),
/// slot `24` (`ResumeX`), slot `32` (`PresentX`), and slot `35` (`ExecuteCommandListsX`); every
/// other slot remains a distinct traced `E_NOTIMPL` stub.
#[must_use]
pub const fn discovery_vtbl_xbox() -> ID3D12CommandQueueXboxDiscoveryVtbl {
    let mut vtbl = discovery_vtbl();
    vtbl.slots[XBOX_QUEUE_GET_CLOCK_CALIBRATION_DISCOVERY_INDEX] = XboxQueueDiscoverySlot {
        get_clock_calibration: queue_get_clock_calibration,
    };
    vtbl.slots[XBOX_QUEUE_GET_DESC_DISCOVERY_INDEX] = XboxQueueDiscoverySlot {
        get_desc: queue_get_desc,
    };
    vtbl.slots[XBOX_QUEUE_SUSPEND_X_DISCOVERY_INDEX] = XboxQueueDiscoverySlot {
        ext: xbox_queue_suspend_x,
    };
    vtbl.slots[XBOX_QUEUE_RESUME_X_DISCOVERY_INDEX] = XboxQueueDiscoverySlot {
        ext: xbox_queue_resume_x,
    };
    vtbl.slots[XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_DISCOVERY_INDEX] = XboxQueueDiscoverySlot {
        execute_command_lists_x: xbox_queue_execute_command_lists_x,
    };
    vtbl
}

unsafe extern "win64" fn queue_execute_command_lists(
    this: *mut c_void,
    num_command_lists: u32,
    command_lists: *const *mut c_void,
) {
    // SAFETY: Valid `ID3D12CommandQueue` pointer.
    let Some(obj) = (unsafe { ID3D12CommandQueue::from_raw(this) }) else {
        return;
    };
    if num_command_lists == 0 || command_lists.is_null() {
        return;
    }
    // Flush any persistently-mapped Upload buffers before submitting GPU work.
    if let Err(error) = obj.state.upload_tracker.flush_all_mapped() {
        report_queue_diag_failure(
            QueueDiagOperation::ExecuteCommandLists,
            QueueDiagStage::FlushUploads,
            obj.state.desc,
            num_command_lists,
            0,
            None,
            None,
            &error,
        );
        return;
    }
    // SAFETY: Caller passes `num_command_lists` valid `ID3D12GraphicsCommandList` pointers.
    let slice = unsafe { std::slice::from_raw_parts(command_lists, num_command_lists as usize) };
    let mut ids = Vec::new();
    let mut validated_lists: Vec<&ID3D12GraphicsCommandList> = Vec::with_capacity(slice.len());
    let mut any_resubmitted = false;
    for (idx, &ptr) in slice.iter().enumerate() {
        // SAFETY: Valid `ID3D12GraphicsCommandList` pointer.
        let Some(cl) = (unsafe { ID3D12GraphicsCommandList::from_raw(ptr) }) else {
            crate::trace::trace_queue_cmdlist_skipped(
                "null_or_invalid_cmdlist",
                idx as u32,
                num_command_lists,
            );
            return;
        };
        let Some((segs, resubmitted)) = cl.state.collect_closed_segments_with_resubmit() else {
            crate::trace::trace_queue_cmdlist_skipped("not_closed", idx as u32, num_command_lists);
            return;
        };
        let dup_in_batch = validated_lists.iter().any(|prev| std::ptr::eq(*prev, cl));
        any_resubmitted |= resubmitted || dup_in_batch;
        validated_lists.push(cl);
        ids.extend(segs);
    }
    if !ids.is_empty() {
        for cl in validated_lists {
            cl.state.mark_submitted();
        }
        crate::trace::record_command_list_submission();
        match obj.state.host.submit(&SubmitDesc::new(&ids)) {
            Ok(()) => {
                // `HostGpu::submit` is asynchronous: this records a host-accepted submission,
                // not yet confirmed retired on the GPU via a timeline fence wait (`wait_fence`
                // lives in `fence.rs` and `dxgi.rs` `StagingReadback`).
                crate::trace::record_completed_gpu_submission();
                trace_queue_submit_ok(
                    QueueDiagOperation::ExecuteCommandLists,
                    obj.state.desc,
                    num_command_lists,
                    ids.len(),
                    None,
                );
            }
            Err(error) => report_queue_diag_failure(
                QueueDiagOperation::ExecuteCommandLists,
                QueueDiagStage::Submit,
                obj.state.desc,
                num_command_lists,
                ids.len(),
                None,
                Some(any_resubmitted),
                &error,
            ),
        }
    }
}

unsafe extern "win64" fn queue_signal(
    this: *mut c_void,
    fence_ptr: *mut c_void,
    value: u64,
) -> HRESULT {
    // SAFETY: Valid `ID3D12CommandQueue` pointer.
    let Some(obj) = (unsafe { ID3D12CommandQueue::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Valid `ID3D12Fence` pointer.
    let Some(fence) = (unsafe { ID3D12Fence::from_raw(fence_ptr) }) else {
        return E_INVALIDARG;
    };
    // Create an empty command list to signal the timeline fence on the GPU queue,
    // ensuring all prior submissions have completed before the fence advances.
    let cmd = match obj
        .state
        .host
        .create_command_list(gantry_host_api::command::CommandListKind::Copy)
    {
        Ok(cmd) => cmd,
        Err(error) => {
            report_queue_diag_failure(
                QueueDiagOperation::Signal,
                QueueDiagStage::CreateCommandList,
                obj.state.desc,
                0,
                0,
                Some(value),
                None,
                &error,
            );
            return E_FAIL;
        }
    };
    let res = (|| {
        obj.state
            .host
            .begin_command_list(cmd)
            .map_err(|error| (QueueDiagStage::BeginCommandList, error))?;
        obj.state
            .host
            .end_command_list(cmd)
            .map_err(|error| (QueueDiagStage::EndCommandList, error))?;
        obj.state
            .host
            .submit(&SubmitDesc::new(&[cmd]).signalling(fence.state.id, value))
            .map_err(|error| (QueueDiagStage::Submit, error))
    })();
    obj.state.host.destroy_command_list(cmd);
    match res {
        Ok(()) => {
            fence.state.notify_gpu_signal(value);
            trace_queue_submit_ok(
                QueueDiagOperation::Signal,
                obj.state.desc,
                1,
                1,
                Some(value),
            );
            S_OK
        }
        Err((stage, error)) => {
            report_queue_diag_failure(
                QueueDiagOperation::Signal,
                stage,
                obj.state.desc,
                1,
                1,
                Some(value),
                None,
                &error,
            );
            // Fallback: if value <= already scheduled, advance CPU mark only if needed.
            fence.state.record_cpu_signal(value);
            E_FAIL
        }
    }
}

unsafe extern "win64" fn queue_wait(
    this: *mut c_void,
    fence_ptr: *mut c_void,
    value: u64,
) -> HRESULT {
    // SAFETY: Valid `ID3D12CommandQueue` pointer.
    let Some(obj) = (unsafe { ID3D12CommandQueue::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Valid `ID3D12Fence` pointer.
    let Some(fence) = (unsafe { ID3D12Fence::from_raw(fence_ptr) }) else {
        return E_INVALIDARG;
    };
    let cmd = match obj
        .state
        .host
        .create_command_list(gantry_host_api::command::CommandListKind::Copy)
    {
        Ok(cmd) => cmd,
        Err(error) => {
            report_queue_diag_failure(
                QueueDiagOperation::Wait,
                QueueDiagStage::CreateCommandList,
                obj.state.desc,
                0,
                0,
                Some(value),
                None,
                &error,
            );
            return E_FAIL;
        }
    };
    let res = (|| {
        obj.state
            .host
            .begin_command_list(cmd)
            .map_err(|error| (QueueDiagStage::BeginCommandList, error))?;
        obj.state
            .host
            .end_command_list(cmd)
            .map_err(|error| (QueueDiagStage::EndCommandList, error))?;
        obj.state
            .host
            .submit(&SubmitDesc::new(&[cmd]).waiting_on(fence.state.id, value))
            .map_err(|error| (QueueDiagStage::Submit, error))
    })();
    obj.state.host.destroy_command_list(cmd);
    match res {
        Ok(()) => {
            trace_queue_submit_ok(QueueDiagOperation::Wait, obj.state.desc, 1, 1, Some(value));
            S_OK
        }
        Err((stage, error)) => {
            report_queue_diag_failure(
                QueueDiagOperation::Wait,
                stage,
                obj.state.desc,
                1,
                1,
                Some(value),
                None,
                &error,
            );
            E_FAIL
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ResolvedQueueSret {
    this: *mut c_void,
    result: *mut c_void,
    this_is_queue: bool,
    result_refused_queue: bool,
}

fn resolve_queue_sret(arg1: *mut c_void, arg2: *mut c_void) -> ResolvedQueueSret {
    let a1 = arg1 as usize;
    let a2 = arg2 as usize;
    let (a1_is_queue, a2_is_queue) = {
        let guard = active_queues().read().unwrap_or_else(|p| p.into_inner());
        (
            a1 != 0 && guard.contains(&a1),
            a2 != 0 && guard.contains(&a2),
        )
    };
    if a1_is_queue {
        if a2_is_queue {
            ResolvedQueueSret {
                this: arg1,
                result: std::ptr::null_mut(),
                this_is_queue: true,
                result_refused_queue: true,
            }
        } else {
            ResolvedQueueSret {
                this: arg1,
                result: arg2,
                this_is_queue: true,
                result_refused_queue: false,
            }
        }
    } else if a2_is_queue {
        ResolvedQueueSret {
            this: arg2,
            result: arg1,
            this_is_queue: true,
            result_refused_queue: false,
        }
    } else {
        ResolvedQueueSret {
            this: arg2,
            result: arg1,
            this_is_queue: false,
            result_refused_queue: false,
        }
    }
}

unsafe extern "win64" fn queue_get_desc(
    arg1: *mut c_void,
    arg2: *mut c_void,
) -> *mut D3D12_COMMAND_QUEUE_DESC {
    let call = resolve_queue_sret(arg1, arg2);
    if !call.this_is_queue
        || call.result_refused_queue
        || call.result.is_null()
        || (call.result as usize) % align_of::<D3D12_COMMAND_QUEUE_DESC>() != 0
    {
        return std::ptr::null_mut();
    }
    // SAFETY: `this_is_queue` was confirmed by live-queue registry membership above.
    let Some(obj) = (unsafe { ID3D12CommandQueue::from_raw(call.this) }) else {
        return std::ptr::null_mut();
    };
    let result = call.result.cast::<D3D12_COMMAND_QUEUE_DESC>();
    // SAFETY: `result` is a non-null, aligned out pointer that is not a registered live queue
    // pointer; the caller provides writable storage for one descriptor.
    unsafe { std::ptr::write(result, obj.state.desc) };
    result
}

unsafe extern "win64" fn queue_get_timestamp_frequency(
    _this: *mut c_void,
    p_frequency: *mut u64,
) -> HRESULT {
    if !is_aligned_u64_out(p_frequency) {
        return E_INVALIDARG;
    }
    // SAFETY: `p_frequency` was checked non-null and 8-byte aligned.
    unsafe { *p_frequency = QUEUE_TIMESTAMP_FREQUENCY_HZ };
    S_OK
}

unsafe extern "win64" fn queue_get_clock_calibration(
    _this: *mut c_void,
    p_gpu_timestamp: *mut u64,
    p_cpu_timestamp: *mut u64,
) -> HRESULT {
    if !is_aligned_u64_out(p_gpu_timestamp) || !is_aligned_u64_out(p_cpu_timestamp) {
        return E_INVALIDARG;
    }
    let tick = virtual_clock_tick_nanos();
    // SAFETY: Both output pointers were checked non-null and 8-byte aligned.
    unsafe {
        *p_gpu_timestamp = tick;
        *p_cpu_timestamp = tick;
    }
    S_OK
}

fn is_aligned_u64_out(ptr: *mut u64) -> bool {
    !ptr.is_null() && (ptr as usize) % align_of::<u64>() == 0
}

fn virtual_clock_tick_nanos() -> u64 {
    static ANCHOR: OnceLock<Instant> = OnceLock::new();
    let start = ANCHOR.get_or_init(Instant::now);
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

unsafe extern "win64" fn stub_update_tile_mappings(
    _this: *mut c_void,
    _resource: *mut c_void,
    _num_resource_regions: u32,
    _resource_region_start_coordinates: *const c_void,
    _resource_region_sizes: *const c_void,
    _heap: *mut c_void,
    _num_ranges: u32,
    _range_flags: *const c_void,
    _heap_range_start_offsets: *const c_void,
    _range_tile_counts: *const c_void,
    _flags: u32,
) {
}

unsafe extern "win64" fn stub_copy_tile_mappings(
    _this: *mut c_void,
    _dst_resource: *mut c_void,
    _dst_region_start_coordinate: *const c_void,
    _src_resource: *mut c_void,
    _src_region_start_coordinate: *const c_void,
    _region_size: *const c_void,
    _flags: u32,
) {
}

unsafe extern "win64" fn stub_set_marker(
    _this: *mut c_void,
    _metadata: u32,
    _data: *const c_void,
    _size: u32,
) {
}

unsafe extern "win64" fn stub_begin_event(
    _this: *mut c_void,
    _metadata: u32,
    _data: *const c_void,
    _size: u32,
) {
}

unsafe extern "win64" fn stub_end_event(_this: *mut c_void) {}

unsafe extern "win64" fn stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}

unsafe extern "win64" fn stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn stub_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn stub_get_device(
    _this: *mut c_void,
    _riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() {
        return E_NOTIMPL;
    }
    if (ppv as usize) % align_of::<*mut c_void>() != 0 {
        return E_INVALIDARG;
    }
    // SAFETY: Checked non-null and pointer-aligned.
    unsafe { *ppv = std::ptr::null_mut() };
    E_NOTIMPL
}

fn ext_slot_index(slot: u32) -> Option<usize> {
    let index = slot.checked_sub(XBOX_QUEUE_EXT_BASE_SLOT)?;
    let index = usize::try_from(index).ok()?;
    (index < XBOX_QUEUE_EXT_SLOT_COUNT).then_some(index)
}

fn mark_first_hit(mask: &AtomicU64, index: usize) -> bool {
    if index >= XBOX_QUEUE_EXT_SLOT_COUNT || index >= u64::BITS as usize {
        return false;
    }
    let bit = 1u64 << index;
    mask.fetch_or(bit, Ordering::Relaxed) & bit == 0
}

fn format_ext_slot_trace(
    slot: u32,
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) -> String {
    format!(
        "[nyxia-d3d12] ID3D12CommandQueue.ext_slot[{slot}] (this={this:p}, a1={arg1:#x}, a2={arg2:#x}, a3={arg3:#x}) -> hr={}",
        crate::trace::format_hr(E_NOTIMPL)
    )
}

fn trace_queue_ext_slot(index: usize, this: *mut c_void, arg1: usize, arg2: usize, arg3: usize) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    if index >= XBOX_QUEUE_EXT_SLOT_COUNT {
        return;
    }
    let slot = XBOX_QUEUE_EXT_BASE_SLOT + index as u32;
    if ext_slot_index(slot) != Some(index) {
        return;
    }
    static HIT_MASK: AtomicU64 = AtomicU64::new(0);
    if !mark_first_hit(&HIT_MASK, index) {
        return;
    }
    eprintln!("{}", format_ext_slot_trace(slot, this, arg1, arg2, arg3));
}

/// Process-wide cap on always-on queue failure warning lines.
const QUEUE_SUBMIT_WARN_CAP: u32 = 8;

/// Process-wide cap on `NYXIA_TRACE_D3D12`-gated successful-submit trace lines.
const QUEUE_SUBMIT_TRACE_CAP: u32 = 64;

/// Maximum characters kept for each of the debug and display error portions.
const QUEUE_DIAG_ERROR_TEXT_MAX_CHARS: usize = 120;

/// Fixed suppression notice emitted once after the failure warning cap is reached.
const QUEUE_SUBMIT_SUPPRESSED_NOTICE: &str = "[nyxia-d3d12] ID3D12CommandQueue diagnostics: further submit failure warnings suppressed (cap=8 per process)";

/// Queue operation named in a diagnostic line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueueDiagOperation {
    ExecuteCommandLists,
    Signal,
    Wait,
}

impl QueueDiagOperation {
    fn label(self) -> &'static str {
        match self {
            QueueDiagOperation::ExecuteCommandLists => "ExecuteCommandLists",
            QueueDiagOperation::Signal => "Signal",
            QueueDiagOperation::Wait => "Wait",
        }
    }
}

/// Stage of a queue operation that failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueueDiagStage {
    FlushUploads,
    CreateCommandList,
    BeginCommandList,
    EndCommandList,
    Submit,
}

impl QueueDiagStage {
    fn label(self) -> &'static str {
        match self {
            QueueDiagStage::FlushUploads => "flush_uploads",
            QueueDiagStage::CreateCommandList => "create_command_list",
            QueueDiagStage::BeginCommandList => "begin_command_list",
            QueueDiagStage::EndCommandList => "end_command_list",
            QueueDiagStage::Submit => "submit",
        }
    }
}

/// Outcome rendered by the pure queue diagnostic formatter.
enum QueueDiagOutcome<'a> {
    Ok,
    Failed(&'a GpuError),
}

/// Pure single-line formatter shared by failure warnings and success traces.
///
/// Takes no pointers or guest memory and performs no environment read, atomic access,
/// stderr write, or global-state mutation.
fn format_queue_submit_diag(
    operation: QueueDiagOperation,
    stage: QueueDiagStage,
    desc: D3D12_COMMAND_QUEUE_DESC,
    command_lists: u32,
    segments: usize,
    fence_value: Option<u64>,
    resubmitted: Option<bool>,
    outcome: QueueDiagOutcome<'_>,
) -> String {
    let fence = match fence_value {
        Some(value) => format!(", fence_value={value}"),
        None => String::new(),
    };
    let resubmit = match resubmitted {
        Some(value) => format!(", resubmitted={value}"),
        None => String::new(),
    };
    match outcome {
        QueueDiagOutcome::Ok => format!(
            "[nyxia-d3d12] ID3D12CommandQueue::{} {} ok: queue={{type={}, priority={}, flags={:#x}, node_mask={:#x}}}{fence}, command_lists={command_lists}, segments={segments}{resubmit}",
            operation.label(),
            stage.label(),
            desc.ty,
            desc.priority,
            desc.flags,
            desc.node_mask,
        ),
        QueueDiagOutcome::Failed(error) => format!(
            "[nyxia-d3d12] ID3D12CommandQueue::{} {} failed: queue={{type={}, priority={}, flags={:#x}, node_mask={:#x}}}{fence}, command_lists={command_lists}, segments={segments}{resubmit}, error={}",
            operation.label(),
            stage.label(),
            desc.ty,
            desc.priority,
            desc.flags,
            desc.node_mask,
            format_gpu_error(error),
        ),
    }
}

/// Render a `GpuError` as bounded single-line `<Debug> (<sanitized Display>)` text.
///
/// Formats through `Debug` and `Display` only, so the non-exhaustive Gantry enum can grow
/// without changes here.
fn format_gpu_error(error: &GpuError) -> String {
    format!(
        "{} ({})",
        sanitize_diag_text(&format!("{error:?}"), QUEUE_DIAG_ERROR_TEXT_MAX_CHARS),
        sanitize_diag_text(&format!("{error}"), QUEUE_DIAG_ERROR_TEXT_MAX_CHARS),
    )
}

/// Sanitize arbitrary error text into one printable, character-bounded fragment.
///
/// Iterates by `char` so multi-byte UTF-8 is never split, escapes control characters so
/// one error cannot inject extra log lines, and stops after `max_chars` input characters
/// with a trailing `...` when truncated.
fn sanitize_diag_text(text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut taken = 0usize;
    let mut truncated = false;
    for ch in text.chars() {
        if taken >= max_chars {
            truncated = true;
            break;
        }
        match ch {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{2028}' => out.push_str("\\u{2028}"),
            '\u{2029}' => out.push_str("\\u{2029}"),
            c if c.is_control() => {
                out.push_str(&format!("\\u{{{:04x}}}", c as u32));
            }
            c => out.push(c),
        }
        taken += 1;
    }
    if truncated {
        out.push_str("...");
    }
    out
}

/// Emit one queue diagnostic line to stderr, ignoring any write error.
fn emit_queue_diag_line(line: &str) {
    use std::io::Write as _;
    let _ = writeln!(std::io::stderr().lock(), "{line}");
}

/// Process-wide `SuspendX` trace counter; touched only when `NYXIA_TRACE_D3D12` is set.
static QUEUE_SUSPEND_X_TRACE_STATE: AtomicU32 = AtomicU32::new(0);

/// Process-wide `ResumeX` trace counter; touched only when `NYXIA_TRACE_D3D12` is set.
static QUEUE_RESUME_X_TRACE_STATE: AtomicU32 = AtomicU32::new(0);

fn format_suspend_x_trace(flags: u32, hr: HRESULT) -> String {
    format!(
        "[nyxia-d3d12] ID3D12CommandQueue::SuspendX (flags={flags:#x}) -> hr={}",
        crate::trace::format_hr(hr)
    )
}

fn format_resume_x_trace(hr: HRESULT) -> String {
    format!(
        "[nyxia-d3d12] ID3D12CommandQueue::ResumeX -> hr={}",
        crate::trace::format_hr(hr)
    )
}

fn trace_suspend_x(flags: u32, hr: HRESULT) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    if !claim_queue_trace_slot(
        &QUEUE_SUSPEND_X_TRACE_STATE,
        true,
        QUEUE_SUSPEND_X_TRACE_CAP,
    ) {
        return;
    }
    emit_queue_diag_line(&format_suspend_x_trace(flags, hr));
}

fn trace_resume_x(hr: HRESULT) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    if !claim_queue_trace_slot(&QUEUE_RESUME_X_TRACE_STATE, true, QUEUE_RESUME_X_TRACE_CAP) {
        return;
    }
    emit_queue_diag_line(&format_resume_x_trace(hr));
}

/// Process-wide `PresentX` trace counter; touched only when `NYXIA_TRACE_D3D12` is set.
static QUEUE_PRESENT_X_TRACE_STATE: AtomicU32 = AtomicU32::new(0);

fn format_present_x_trace(
    plane_count: u32,
    token: u64,
    resource_count: u32,
    hr: HRESULT,
) -> String {
    format!(
        "[nyxia-d3d12] ID3D12CommandQueue::PresentX (plane_count={plane_count}, token={token}, resource_count={resource_count}) -> hr={}",
        crate::trace::format_hr(hr)
    )
}

fn trace_present_x(plane_count: u32, token: u64, resource_count: u32, hr: HRESULT) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    if !claim_queue_trace_slot(
        &QUEUE_PRESENT_X_TRACE_STATE,
        true,
        QUEUE_PRESENT_X_TRACE_CAP,
    ) {
        return;
    }
    emit_queue_diag_line(&format_present_x_trace(
        plane_count,
        token,
        resource_count,
        hr,
    ));
}

/// Process-wide `ExecuteCommandListsX` trace counter; touched only when `NYXIA_TRACE_D3D12` is set.
static QUEUE_EXECUTE_COMMAND_LISTS_X_TRACE_STATE: AtomicU32 = AtomicU32::new(0);

fn format_execute_command_lists_x_trace(
    num_command_lists: u32,
    frame_pipeline_token: u64,
    flags: u32,
    hr: HRESULT,
) -> String {
    format!(
        "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandListsX(slot={XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_SLOT}, count={num_command_lists}, token={frame_pipeline_token}, flags={flags:#x}) -> hr={}",
        crate::trace::format_hr(hr)
    )
}

fn trace_execute_command_lists_x(
    num_command_lists: u32,
    frame_pipeline_token: u64,
    flags: u32,
    hr: HRESULT,
) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    if !claim_queue_trace_slot(
        &QUEUE_EXECUTE_COMMAND_LISTS_X_TRACE_STATE,
        true,
        QUEUE_EXECUTE_COMMAND_LISTS_X_TRACE_CAP,
    ) {
        return;
    }
    emit_queue_diag_line(&format_execute_command_lists_x_trace(
        num_command_lists,
        frame_pipeline_token,
        flags,
        hr,
    ));
}

/// Process-wide failure warning counter; touched only on failure paths.
static QUEUE_SUBMIT_WARN_STATE: AtomicU32 = AtomicU32::new(0);

/// Process-wide successful-submit trace counter; touched only when trace is enabled.
static QUEUE_SUBMIT_TRACE_STATE: AtomicU32 = AtomicU32::new(0);

/// Decision returned by the pure bounded-claim gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueueDiagDecision {
    Emit,
    SuppressedNotice,
    Drop,
}

/// Saturating increment returning the previous value.
///
/// Never wraps: at `u32::MAX` the counter stays put and `u32::MAX` is returned.
fn increment_saturating(counter: &AtomicU32) -> u32 {
    let mut current = counter.load(Ordering::Relaxed);
    loop {
        if current == u32::MAX {
            return current;
        }
        match counter.compare_exchange_weak(
            current,
            current + 1,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return current,
            Err(actual) => current = actual,
        }
    }
}

/// Claim one bounded failure-diagnostic slot from `counter`.
fn claim_queue_diag_slot(counter: &AtomicU32, cap: u32) -> QueueDiagDecision {
    let prev = increment_saturating(counter);
    if prev < cap {
        QueueDiagDecision::Emit
    } else if prev == cap {
        QueueDiagDecision::SuppressedNotice
    } else {
        QueueDiagDecision::Drop
    }
}

/// Claim one bounded successful-submit trace slot.
///
/// Returns `false` before touching `counter` when `enabled` is `false`.
fn claim_queue_trace_slot(counter: &AtomicU32, enabled: bool, cap: u32) -> bool {
    if !enabled {
        return false;
    }
    increment_saturating(counter) < cap
}

/// Always-on bounded failure diagnostic, independent of `NYXIA_TRACE_D3D12`.
fn report_queue_diag_failure(
    operation: QueueDiagOperation,
    stage: QueueDiagStage,
    desc: D3D12_COMMAND_QUEUE_DESC,
    command_lists: u32,
    segments: usize,
    fence_value: Option<u64>,
    resubmitted: Option<bool>,
    error: &GpuError,
) {
    match claim_queue_diag_slot(&QUEUE_SUBMIT_WARN_STATE, QUEUE_SUBMIT_WARN_CAP) {
        QueueDiagDecision::Emit => {
            let line = format_queue_submit_diag(
                operation,
                stage,
                desc,
                command_lists,
                segments,
                fence_value,
                resubmitted,
                QueueDiagOutcome::Failed(error),
            );
            emit_queue_diag_line(&line);
        }
        QueueDiagDecision::SuppressedNotice => {
            emit_queue_diag_line(QUEUE_SUBMIT_SUPPRESSED_NOTICE);
        }
        QueueDiagDecision::Drop => {}
    }
}

/// Gated, bounded successful-submit trace; zero-cost when `NYXIA_TRACE_D3D12` is unset.
fn trace_queue_submit_ok(
    operation: QueueDiagOperation,
    desc: D3D12_COMMAND_QUEUE_DESC,
    command_lists: u32,
    segments: usize,
    fence_value: Option<u64>,
) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    if !claim_queue_trace_slot(
        &QUEUE_SUBMIT_TRACE_STATE,
        crate::trace::d3d12_trace_enabled(),
        QUEUE_SUBMIT_TRACE_CAP,
    ) {
        return;
    }
    let line = format_queue_submit_diag(
        operation,
        QueueDiagStage::Submit,
        desc,
        command_lists,
        segments,
        fence_value,
        None,
        QueueDiagOutcome::Ok,
    );
    emit_queue_diag_line(&line);
}

#[cfg(test)]
mod tests {
    use super::{
        QUEUE_DIAG_ERROR_TEXT_MAX_CHARS, QUEUE_SUBMIT_TRACE_CAP, QUEUE_SUBMIT_WARN_CAP,
        QueueDiagDecision, QueueDiagOperation, QueueDiagOutcome, QueueDiagStage,
        XBOX_QUEUE_EXT_BASE_SLOT, XBOX_QUEUE_EXT_SLOT_COUNT, claim_queue_diag_slot,
        claim_queue_trace_slot, ext_slot_index, format_ext_slot_trace, format_gpu_error,
        format_queue_submit_diag, mark_first_hit, sanitize_diag_text,
    };
    use crate::types::D3D12_COMMAND_QUEUE_DESC;
    use gantry_host_api::GpuError;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

    #[test]
    fn format_ext_slot_trace_renders_boundary_slots() {
        let line = format_ext_slot_trace(19, 0x1000usize as *mut c_void, 0x11, 0x22, 0x33);
        assert_eq!(
            line,
            "[nyxia-d3d12] ID3D12CommandQueue.ext_slot[19] (this=0x1000, a1=0x11, a2=0x22, a3=0x33) -> hr=0x80004001 (E_NOTIMPL)"
        );

        let line = format_ext_slot_trace(
            50,
            std::ptr::null_mut(),
            usize::MAX,
            0,
            0x7FFF_FFFF_FFFF_FFFF,
        );
        assert_eq!(
            line,
            "[nyxia-d3d12] ID3D12CommandQueue.ext_slot[50] (this=0x0, a1=0xffffffffffffffff, a2=0x0, a3=0x7fffffffffffffff) -> hr=0x80004001 (E_NOTIMPL)"
        );
    }

    #[test]
    fn mark_first_hit_sets_each_bit_once_and_rejects_out_of_range() {
        let mask = AtomicU64::new(0);
        for index in 0..XBOX_QUEUE_EXT_SLOT_COUNT {
            assert!(mark_first_hit(&mask, index), "index {index} first hit");
            assert!(!mark_first_hit(&mask, index), "index {index} repeat hit");
        }
        assert_eq!(mask.load(Ordering::Relaxed), u64::from(u32::MAX));
        assert!(!mark_first_hit(&mask, XBOX_QUEUE_EXT_SLOT_COUNT));
        assert!(!mark_first_hit(&mask, 64));
        assert!(!mark_first_hit(&mask, usize::MAX));
    }

    #[test]
    fn ext_slot_index_classifies_discovery_boundaries() {
        assert_eq!(ext_slot_index(0), None);
        assert_eq!(ext_slot_index(18), None);
        assert_eq!(ext_slot_index(XBOX_QUEUE_EXT_BASE_SLOT), Some(0));
        assert_eq!(ext_slot_index(50), Some(31));
        assert_eq!(ext_slot_index(51), None);
        assert_eq!(ext_slot_index(u32::MAX), None);
    }

    fn submit_diag_test_desc() -> D3D12_COMMAND_QUEUE_DESC {
        D3D12_COMMAND_QUEUE_DESC {
            ty: 2,
            priority: 7,
            flags: 0x40,
            node_mask: 0x5,
        }
    }

    #[test]
    fn format_queue_submit_diag_renders_failures_and_successes() {
        let desc = submit_diag_test_desc();

        let execute = format_queue_submit_diag(
            QueueDiagOperation::ExecuteCommandLists,
            QueueDiagStage::Submit,
            desc,
            2,
            3,
            None,
            Some(true),
            QueueDiagOutcome::Failed(&GpuError::Unsupported("synthetic submit")),
        );
        assert_eq!(
            execute,
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists submit failed: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, command_lists=2, segments=3, resubmitted=true, error=Unsupported(\"synthetic submit\") (unsupported: synthetic submit)"
        );
        assert!(!execute.contains("fence_value"));
        assert!(!execute.contains('\n'));

        let execute_first = format_queue_submit_diag(
            QueueDiagOperation::ExecuteCommandLists,
            QueueDiagStage::Submit,
            desc,
            2,
            3,
            None,
            Some(false),
            QueueDiagOutcome::Failed(&GpuError::Unsupported("synthetic submit")),
        );
        assert_eq!(
            execute_first,
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists submit failed: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, command_lists=2, segments=3, resubmitted=false, error=Unsupported(\"synthetic submit\") (unsupported: synthetic submit)"
        );

        let flush = format_queue_submit_diag(
            QueueDiagOperation::ExecuteCommandLists,
            QueueDiagStage::FlushUploads,
            desc,
            2,
            0,
            None,
            None,
            QueueDiagOutcome::Failed(&GpuError::DeviceLost),
        );
        assert_eq!(
            flush,
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists flush_uploads failed: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, command_lists=2, segments=0, error=DeviceLost (device lost)"
        );

        let signal = format_queue_submit_diag(
            QueueDiagOperation::Signal,
            QueueDiagStage::Submit,
            desc,
            1,
            1,
            Some(7),
            None,
            QueueDiagOutcome::Failed(&GpuError::OutOfMemory),
        );
        assert_eq!(
            signal,
            "[nyxia-d3d12] ID3D12CommandQueue::Signal submit failed: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, fence_value=7, command_lists=1, segments=1, error=OutOfMemory (out of memory)"
        );

        let wait = format_queue_submit_diag(
            QueueDiagOperation::Wait,
            QueueDiagStage::CreateCommandList,
            desc,
            0,
            0,
            Some(9),
            None,
            QueueDiagOutcome::Failed(&GpuError::DeviceLost),
        );
        assert_eq!(
            wait,
            "[nyxia-d3d12] ID3D12CommandQueue::Wait create_command_list failed: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, fence_value=9, command_lists=0, segments=0, error=DeviceLost (device lost)"
        );

        for (stage, label) in [
            (QueueDiagStage::BeginCommandList, "begin_command_list"),
            (QueueDiagStage::EndCommandList, "end_command_list"),
            (QueueDiagStage::Submit, "submit"),
        ] {
            let line = format_queue_submit_diag(
                QueueDiagOperation::Signal,
                stage,
                desc,
                1,
                1,
                Some(7),
                None,
                QueueDiagOutcome::Failed(&GpuError::OutOfMemory),
            );
            assert!(
                line.contains(&format!(
                    "ID3D12CommandQueue::Signal {label} failed: queue={{type=2, priority=7, flags=0x40, node_mask=0x5}}, fence_value=7, command_lists=1, segments=1, error=OutOfMemory (out of memory)"
                )),
                "unexpected signal stage line: {line}"
            );
            let line = format_queue_submit_diag(
                QueueDiagOperation::Wait,
                stage,
                desc,
                1,
                1,
                Some(9),
                None,
                QueueDiagOutcome::Failed(&GpuError::DeviceLost),
            );
            assert!(
                line.contains(&format!(
                    "ID3D12CommandQueue::Wait {label} failed: queue={{type=2, priority=7, flags=0x40, node_mask=0x5}}, fence_value=9, command_lists=1, segments=1, error=DeviceLost (device lost)"
                )),
                "unexpected wait stage line: {line}"
            );
        }

        let execute_ok = format_queue_submit_diag(
            QueueDiagOperation::ExecuteCommandLists,
            QueueDiagStage::Submit,
            desc,
            1,
            1,
            None,
            None,
            QueueDiagOutcome::Ok,
        );
        assert_eq!(
            execute_ok,
            "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandLists submit ok: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, command_lists=1, segments=1"
        );
        assert!(!execute_ok.contains("error="));
        assert!(!execute_ok.contains("fence_value"));

        let signal_ok = format_queue_submit_diag(
            QueueDiagOperation::Signal,
            QueueDiagStage::Submit,
            desc,
            1,
            1,
            Some(7),
            None,
            QueueDiagOutcome::Ok,
        );
        assert_eq!(
            signal_ok,
            "[nyxia-d3d12] ID3D12CommandQueue::Signal submit ok: queue={type=2, priority=7, flags=0x40, node_mask=0x5}, fence_value=7, command_lists=1, segments=1"
        );
        assert!(!signal_ok.contains("error="));
    }

    #[test]
    fn sanitize_diag_text_escapes_controls_and_bounds_chars() {
        let raw = "line1\nline2\r\t\u{0007}end";
        let clean = sanitize_diag_text(raw, QUEUE_DIAG_ERROR_TEXT_MAX_CHARS);
        assert_eq!(clean, "line1\\nline2\\r\\t\\u{0007}end");
        assert!(!clean.contains('\n'));
        assert!(!clean.contains('\r'));
        assert_eq!(clean.lines().count(), 1);

        let line = format_queue_submit_diag(
            QueueDiagOperation::ExecuteCommandLists,
            QueueDiagStage::Submit,
            submit_diag_test_desc(),
            1,
            1,
            None,
            None,
            QueueDiagOutcome::Failed(&GpuError::Unsupported(raw)),
        );
        assert!(!line.contains('\n'));
        assert!(!line.contains('\r'));
        assert_eq!(line.lines().count(), 1);
        assert!(line.contains("Unsupported(\"line1\\nline2\\r\\t\\u{7}end\")"));
        assert!(line.contains("(unsupported: line1\\nline2\\r\\t\\u{0007}end)"));

        let long_reason: &'static str = Box::leak(
            "漢"
                .repeat(QUEUE_DIAG_ERROR_TEXT_MAX_CHARS + 25)
                .into_boxed_str(),
        );
        let bounded = sanitize_diag_text(long_reason, QUEUE_DIAG_ERROR_TEXT_MAX_CHARS);
        assert_eq!(bounded.chars().count(), QUEUE_DIAG_ERROR_TEXT_MAX_CHARS + 3);
        assert!(bounded.ends_with("..."));
        assert!(
            bounded
                .strip_suffix("...")
                .is_some_and(|body| body.chars().count() == QUEUE_DIAG_ERROR_TEXT_MAX_CHARS)
        );

        let exact = "a".repeat(QUEUE_DIAG_ERROR_TEXT_MAX_CHARS);
        assert_eq!(
            sanitize_diag_text(&exact, QUEUE_DIAG_ERROR_TEXT_MAX_CHARS),
            exact
        );
        assert!(!sanitize_diag_text(&exact, QUEUE_DIAG_ERROR_TEXT_MAX_CHARS).ends_with("..."));

        let long_line = format_queue_submit_diag(
            QueueDiagOperation::Signal,
            QueueDiagStage::Submit,
            submit_diag_test_desc(),
            1,
            1,
            Some(7),
            None,
            QueueDiagOutcome::Failed(&GpuError::Unsupported(long_reason)),
        );
        assert_eq!(long_line.lines().count(), 1);
        assert!(!long_line.contains('\n'));
        assert_eq!(long_line.matches("...").count(), 2);
        assert!(long_line.ends_with("...)"));

        assert_eq!(
            format_gpu_error(&GpuError::InvalidArgument("synthetic arg")),
            "InvalidArgument(\"synthetic arg\") (invalid argument: synthetic arg)"
        );
    }

    #[test]
    fn claim_queue_diag_slot_is_bounded_and_saturating() {
        let counter = AtomicU32::new(0);
        for _ in 0..QUEUE_SUBMIT_WARN_CAP {
            assert_eq!(
                claim_queue_diag_slot(&counter, QUEUE_SUBMIT_WARN_CAP),
                QueueDiagDecision::Emit
            );
        }
        assert_eq!(
            claim_queue_diag_slot(&counter, QUEUE_SUBMIT_WARN_CAP),
            QueueDiagDecision::SuppressedNotice
        );
        for _ in 0..4 {
            assert_eq!(
                claim_queue_diag_slot(&counter, QUEUE_SUBMIT_WARN_CAP),
                QueueDiagDecision::Drop
            );
        }
        assert_eq!(counter.load(Ordering::Relaxed), QUEUE_SUBMIT_WARN_CAP + 5);

        let saturated = AtomicU32::new(u32::MAX);
        assert_eq!(
            claim_queue_diag_slot(&saturated, QUEUE_SUBMIT_WARN_CAP),
            QueueDiagDecision::Drop
        );
        assert_eq!(saturated.load(Ordering::Relaxed), u32::MAX);

        let near_saturated = AtomicU32::new(u32::MAX - 1);
        assert_eq!(
            claim_queue_diag_slot(&near_saturated, QUEUE_SUBMIT_WARN_CAP),
            QueueDiagDecision::Drop
        );
        assert_eq!(near_saturated.load(Ordering::Relaxed), u32::MAX);
        assert_eq!(
            claim_queue_diag_slot(&near_saturated, QUEUE_SUBMIT_WARN_CAP),
            QueueDiagDecision::Drop
        );
        assert_eq!(near_saturated.load(Ordering::Relaxed), u32::MAX);

        let zero_cap = AtomicU32::new(0);
        assert_eq!(
            claim_queue_diag_slot(&zero_cap, 0),
            QueueDiagDecision::SuppressedNotice
        );
        assert_eq!(claim_queue_diag_slot(&zero_cap, 0), QueueDiagDecision::Drop);
    }

    #[test]
    fn claim_queue_diag_slot_concurrent_claims_are_linearizable() {
        let counter = AtomicU32::new(0);
        let emits = AtomicUsize::new(0);
        let notices = AtomicUsize::new(0);
        let drops = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..50 {
                        match claim_queue_diag_slot(&counter, QUEUE_SUBMIT_WARN_CAP) {
                            QueueDiagDecision::Emit => {
                                emits.fetch_add(1, Ordering::Relaxed);
                            }
                            QueueDiagDecision::SuppressedNotice => {
                                notices.fetch_add(1, Ordering::Relaxed);
                            }
                            QueueDiagDecision::Drop => {
                                drops.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                });
            }
        });
        assert_eq!(
            emits.load(Ordering::Relaxed),
            QUEUE_SUBMIT_WARN_CAP as usize
        );
        assert_eq!(notices.load(Ordering::Relaxed), 1);
        assert_eq!(
            drops.load(Ordering::Relaxed),
            8 * 50 - (QUEUE_SUBMIT_WARN_CAP as usize + 1)
        );
        assert_eq!(counter.load(Ordering::Relaxed), 8 * 50);
    }

    #[test]
    fn claim_queue_trace_slot_respects_enabled_and_cap() {
        let disabled = AtomicU32::new(0);
        for _ in 0..5 {
            assert!(!claim_queue_trace_slot(
                &disabled,
                false,
                QUEUE_SUBMIT_TRACE_CAP
            ));
        }
        assert_eq!(disabled.load(Ordering::Relaxed), 0);

        let counter = AtomicU32::new(0);
        for _ in 0..4 {
            assert!(claim_queue_trace_slot(&counter, true, 4));
        }
        for _ in 0..3 {
            assert!(!claim_queue_trace_slot(&counter, true, 4));
        }
        assert_eq!(counter.load(Ordering::Relaxed), 7);

        let saturated = AtomicU32::new(u32::MAX);
        assert!(!claim_queue_trace_slot(
            &saturated,
            true,
            QUEUE_SUBMIT_TRACE_CAP
        ));
        assert_eq!(saturated.load(Ordering::Relaxed), u32::MAX);

        let near_saturated = AtomicU32::new(u32::MAX - 1);
        assert!(!claim_queue_trace_slot(
            &near_saturated,
            true,
            QUEUE_SUBMIT_TRACE_CAP
        ));
        assert_eq!(near_saturated.load(Ordering::Relaxed), u32::MAX);
        assert!(!claim_queue_trace_slot(
            &near_saturated,
            true,
            QUEUE_SUBMIT_TRACE_CAP
        ));
        assert_eq!(near_saturated.load(Ordering::Relaxed), u32::MAX);
    }
}
