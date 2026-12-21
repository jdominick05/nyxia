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

use std::collections::{HashSet, VecDeque};
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use gantry_host_api::command::SubmitDesc;
use gantry_host_api::resource::Format;
use gantry_host_api::{BufferId, CommandListId, FenceId, GpuError, GpuResult, HostGpu, TextureId};

use crate::cmdlist::{ID3D12GraphicsCommandList, PendingBottomOfPipeWrite};
use crate::com::{
    ComImpl, ComObject, ComPtr, DXGI_ERROR_DEVICE_REMOVED, E_FAIL, E_INVALIDARG, E_NOTIMPL, GUID,
    HRESULT, IID_ID3D12COMMAND_QUEUE, IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE,
    IUnknownVtbl, S_OK, unknown_vtbl,
};
use crate::device::DeviceOrigin;
use crate::dxgi::{
    AsyncReadbackRing, FrameSink, PresentedFrame, StagingReadback, compute_readback_layout,
    make_ring_flusher,
};
use crate::exports::{D3D12RuntimeContext, GuestMemoryPinner};
use crate::fence::ID3D12Fence;
use crate::heap::DescriptorRegistry;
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

/// Maximum number of idle `CommandListKind::Copy` handles pooled per queue for fence
/// `Signal` and `Wait` submissions.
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
pub type QueueGetTimestampFrequencyFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u64) -> HRESULT);

/// Win64 ABI signature for `ID3D12CommandQueue::GetClockCalibration`.
pub type QueueGetClockCalibrationFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u64, *mut u64) -> HRESULT);

/// Win64 ABI signature for dual-convention `ID3D12CommandQueue::GetDesc`.
pub type QueueGetDescFn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(*mut c_void, *mut c_void) -> *mut D3D12_COMMAND_QUEUE_DESC
);

/// Win64 ABI signature shared by every Xbox queue discovery slot stub.
///
/// Only the raw argument register values `this`, `arg1`, `arg2`, and `arg3` are observed;
/// they are never dereferenced.
pub type XboxQueueExtensionFn =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32);

/// One 8-byte vtable slot at offset `0x80` (slot `16`) in [`ID3D12CommandQueueVtbl`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union QueueSlot16 {
    /// Windows-origin `ID3D12CommandQueue::GetTimestampFrequency`.
    pub get_timestamp_frequency: QueueGetTimestampFrequencyFn,
    /// Xbox-origin `ID3D12CommandQueue::Signal`.
    pub signal:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u64) -> HRESULT),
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
    pub wait:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u64) -> HRESULT),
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
    pub execute_command_lists_x: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void, u64, u32) -> HRESULT
    ),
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
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateData` (slot 4).
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateDataInterface` (slot 5).
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetName` (slot 6).
    pub set_name: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT),
    /// `ID3D12DeviceChild::GetDevice` (slot 7).
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `ID3D12CommandQueue::UpdateTileMappings` (slot 8, void no-op).
    pub update_tile_mappings: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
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
        )
    ),
    /// `ID3D12CommandQueue::CopyTileMappings` (slot 9, void no-op).
    pub copy_tile_mappings: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const c_void,
            *mut c_void,
            *const c_void,
            *const c_void,
            u32,
        )
    ),
    /// `ID3D12CommandQueue::ExecuteCommandLists` (slot 10).
    pub execute_command_lists:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void)),
    /// `ID3D12CommandQueue::SetMarker` (slot 11, void no-op).
    pub set_marker:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32)),
    /// `ID3D12CommandQueue::BeginEvent` (slot 12, void no-op).
    pub begin_event:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32)),
    /// `ID3D12CommandQueue::EndEvent` (slot 13, void no-op).
    pub end_event: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void)),
    /// `ID3D12CommandQueue::Signal` (slot 14).
    pub signal:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u64) -> HRESULT),
    /// `ID3D12CommandQueue::Wait` (slot 15).
    pub wait:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void, u64) -> HRESULT),
    /// Slot 16 (`+0x80`): Windows `GetTimestampFrequency` / Xbox `Signal`.
    pub get_timestamp_frequency: QueueSlot16,
    /// Slot 17 (`+0x88`): Windows `GetClockCalibration` / Xbox `Wait`.
    pub get_clock_calibration: QueueSlot17,
    /// Slot 18 (`+0x90`): Windows dual-convention `GetDesc` / Xbox `GetTimestampFrequency`.
    pub get_desc: QueueSlot18,
    /// Nyxia-owned Xbox queue discovery region (slots 19..=50, byte offset 152).
    pub xbox_discovery: ID3D12CommandQueueXboxDiscoveryVtbl,
}

/// Bounded poll interval for `wait_fence` on the completion worker and queue drop so shutdown
/// retries transient slowness without hanging indefinitely on a stuck fence.
const COMPLETION_WAIT_POLL_NS: u64 = 50_000_000;

/// Overall deadline during `CommandQueueState::drop` when waiting for an unconfirmed timeline
/// ticket before treating the fence as stuck and failing closed. Keeps slow frames (e.g.
/// llvmpipe or low-end GPUs exceeding a single 50 ms poll) from poisoning the reaper, leaking
/// pending scratch buffers, or discarding queued `B4G4R4A4` readbacks.
const COMPLETION_DROP_TIMEOUT: Duration = Duration::from_secs(5);

struct QueuedBopWrite {
    write: PendingBottomOfPipeWrite,
    pinner: Option<Arc<dyn GuestMemoryPinner>>,
}

struct CompletionWorkItem {
    fence_value: u64,
    bop_writes: Vec<QueuedBopWrite>,
    has_shared_readbacks: bool,
}

struct QueueCompletionInner {
    queue: VecDeque<CompletionWorkItem>,
    shutdown: bool,
}

/// Non-blocking, per-queue timeline-fence reaper for retired command-list scratch buffers.
///
/// `VkHost::destroy_buffer` frees immediately without timeline deferral, so scratch buffers
/// referenced by queue-submitted recordings are held here until the queue's shared monotonic
/// timeline fence confirms completion at or past the recording's latest submission ticket.
pub(crate) struct ScratchBufferReaper {
    host: Arc<dyn HostGpu>,
    fence: FenceId,
    /// Retired `(submission_ticket, scratch_buffers)` awaiting completion (arbitrary reset order).
    pending: Mutex<Vec<(u64, Vec<BufferId>)>>,
    /// Lock-free count mirroring `pending.len()` so submits skip polling when nothing is queued.
    pending_count: AtomicUsize,
    /// Highest ticket confirmed accepted by `HostGpu::submit` on `fence`.
    last_submitted_ticket: AtomicU64,
    /// Set once a `wait_fence` / `fence_value` failure or shutdown abort prevents confirming
    /// completion; blocks destroying `fence` and any potentially in-flight buffers.
    failed: AtomicBool,
    /// Guards `fence` against destruction in `CommandQueueState::drop` while a `CommandListState`
    /// still holding `Arc<ScratchBufferReaper>` polls or waits on it. `true` means `fence` was
    /// confirmed complete up to `last_submitted_ticket` and destroyed.
    drained_clean: RwLock<bool>,
}

impl ScratchBufferReaper {
    fn new(host: Arc<dyn HostGpu>, fence: FenceId) -> Self {
        Self {
            host,
            fence,
            pending: Mutex::new(Vec::new()),
            pending_count: AtomicUsize::new(0),
            last_submitted_ticket: AtomicU64::new(0),
            failed: AtomicBool::new(false),
            drained_clean: RwLock::new(false),
        }
    }

    fn fence(&self) -> FenceId {
        self.fence
    }

    fn is_failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    fn mark_failed(&self) {
        self.failed.store(true, Ordering::Release);
    }

    fn record_submitted(&self, ticket: u64) {
        self.last_submitted_ticket
            .fetch_max(ticket, Ordering::AcqRel);
    }

    fn last_submitted_ticket(&self) -> u64 {
        self.last_submitted_ticket.load(Ordering::Acquire)
    }

    fn has_pending(&self) -> bool {
        self.pending_count.load(Ordering::Acquire) != 0
            || crate::cmdlist::has_pending_b4g4r4a4_readbacks()
    }

    fn reap_up_to_locked(&self, completed: u64) {
        if self.is_failed() {
            return;
        }
        let ready: Vec<BufferId> = {
            let mut guard = self.pending.lock().unwrap_or_else(|p| p.into_inner());
            let mut i = 0;
            let mut out = Vec::new();
            while i < guard.len() {
                if guard[i].0 <= completed {
                    let (_, bufs) = guard.swap_remove(i);
                    out.extend(bufs);
                } else {
                    i += 1;
                }
            }
            self.pending_count.store(guard.len(), Ordering::Release);
            out
        };
        if ready.is_empty() {
            crate::cmdlist::flush_b4g4r4a4_readbacks_for_fence(&self.host, self.fence, completed);
        } else {
            crate::cmdlist::destroy_retired_buffers_after_b4g4r4a4(
                &self.host, self.fence, completed, &ready,
            );
        }
    }

    fn reap_up_to(&self, completed: u64) {
        if self.is_failed() {
            return;
        }
        let drained_clean = self.drained_clean.read().unwrap_or_else(|p| p.into_inner());
        if *drained_clean || self.is_failed() {
            return;
        }
        self.reap_up_to_locked(completed);
    }

    /// Non-blockingly poll the shared timeline fence and destroy all retired scratch buffers (and
    /// repack any ready `B4G4R4A4` readbacks) whose ticket has completed.
    pub(crate) fn reap_completed(&self) {
        if self.is_failed() || !self.has_pending() {
            return;
        }
        let drained_clean = self.drained_clean.read().unwrap_or_else(|p| p.into_inner());
        if *drained_clean || self.is_failed() {
            return;
        }
        match self.host.fence_value(self.fence) {
            Ok(completed) => self.reap_up_to_locked(completed),
            Err(_) => self.mark_failed(),
        }
    }

    /// Retire `buffers` gated on `ticket` without calling `wait_idle()`.
    ///
    /// Destroys immediately if `ticket` has already completed (or if the owning queue already
    /// drained cleanly), queues for non-blocking reap if still in flight, and leaves handles
    /// undestroyed if fence completion cannot be confirmed.
    pub(crate) fn retire(&self, ticket: u64, buffers: Vec<BufferId>) {
        if buffers.is_empty() || self.is_failed() {
            return;
        }
        let drained_clean = self.drained_clean.read().unwrap_or_else(|p| p.into_inner());
        if self.is_failed() {
            return;
        }
        if *drained_clean {
            drop(drained_clean);
            for buf_id in buffers {
                self.host.destroy_buffer(buf_id);
            }
            return;
        }
        match self.host.fence_value(self.fence) {
            Ok(completed) if completed >= ticket => {
                crate::cmdlist::destroy_retired_buffers_after_b4g4r4a4(
                    &self.host, self.fence, completed, &buffers,
                );
                self.reap_up_to_locked(completed);
            }
            Ok(completed) => {
                {
                    let mut guard = self.pending.lock().unwrap_or_else(|p| p.into_inner());
                    guard.push((ticket, buffers));
                    self.pending_count.store(guard.len(), Ordering::Release);
                }
                self.reap_up_to_locked(completed);
            }
            Err(_) => self.mark_failed(),
        }
    }

    /// Block until `ticket` completes on this queue's timeline fence and reap completed work.
    ///
    /// Used only when a closed command list with scratch buffers was submitted to multiple
    /// distinct queues before `Reset`/`Drop`.
    pub(crate) fn wait_and_reap_ticket(&self, ticket: u64) -> GpuResult<()> {
        if self.is_failed() {
            return Err(GpuError::DeviceLost);
        }
        let drained_clean = self.drained_clean.read().unwrap_or_else(|p| p.into_inner());
        if self.is_failed() {
            return Err(GpuError::DeviceLost);
        }
        if *drained_clean {
            return Ok(());
        }
        match self.host.wait_fence(self.fence, ticket, None) {
            Ok(()) => {
                self.reap_up_to_locked(ticket);
                Ok(())
            }
            Err(e) => {
                self.mark_failed();
                Err(e)
            }
        }
    }

    /// Poll `self.fence` up to `target` in [`COMPLETION_WAIT_POLL_NS`] slices until success, a
    /// non-`Timeout` error, or `total_timeout` elapses.
    fn wait_for_shutdown(&self, target: u64, total_timeout: Duration) -> bool {
        let deadline = Instant::now() + total_timeout;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return false;
            }
            let slice_ns = remaining
                .as_nanos()
                .min(u128::from(COMPLETION_WAIT_POLL_NS)) as u64;
            let poll_start = Instant::now();
            match self.host.wait_fence(self.fence, target, Some(slice_ns)) {
                Ok(()) => return true,
                Err(GpuError::Timeout) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return false;
                    }
                    // Avoid busy-spinning if a host returns `Timeout` earlier than `slice_ns`.
                    if now.saturating_duration_since(poll_start) < Duration::from_millis(1) {
                        std::thread::sleep(
                            deadline
                                .saturating_duration_since(now)
                                .min(Duration::from_millis(5)),
                        );
                    }
                }
                Err(_) => return false,
            }
        }
    }

    /// Called by `CommandQueueState::drop` only after completion up to `confirmed_ticket` has
    /// been confirmed. Flushes pending `B4G4R4A4` readbacks, destroys all remaining retired
    /// scratch buffers, marks the reaper `DrainedClean`, and destroys `self.fence`.
    fn drain_clean_and_destroy_fence(&self, confirmed_ticket: u64) {
        if self.is_failed() {
            return;
        }
        let mut drained_clean = self
            .drained_clean
            .write()
            .unwrap_or_else(|p| p.into_inner());
        if *drained_clean || self.is_failed() {
            return;
        }
        *drained_clean = true;
        let pending: Vec<BufferId> = {
            let mut guard = self.pending.lock().unwrap_or_else(|p| p.into_inner());
            let mut out = Vec::new();
            for (_, bufs) in guard.drain(..) {
                out.extend(bufs);
            }
            self.pending_count.store(0, Ordering::Release);
            out
        };
        if pending.is_empty() {
            crate::cmdlist::flush_b4g4r4a4_readbacks_for_fence(
                &self.host,
                self.fence,
                confirmed_ticket,
            );
        } else {
            crate::cmdlist::destroy_retired_buffers_after_b4g4r4a4(
                &self.host,
                self.fence,
                confirmed_ticket,
                &pending,
            );
        }
        self.host.destroy_fence(self.fence);
    }
}

struct QueueCompletionWorker {
    shared: Arc<(Mutex<QueueCompletionInner>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

struct QueueTimeline {
    reaper: Arc<ScratchBufferReaper>,
    next_ticket: u64,
    last_worker_ticket: u64,
    worker: Option<QueueCompletionWorker>,
}

fn execute_bop_writes(writes: &[QueuedBopWrite]) {
    for item in writes {
        let Some(pinner) = item.pinner.as_ref() else {
            if crate::trace::d3d12_trace_enabled() {
                eprintln!("[nyxia-d3d12] Bottom-of-pipe write skipped (reason=no_memory_pinner)");
            }
            continue;
        };
        match item.write {
            PendingBottomOfPipeWrite::U32 { address, value } => {
                let Ok(addr_usize) = usize::try_from(address) else {
                    continue;
                };
                if addr_usize == 0 || !addr_usize.is_multiple_of(4) {
                    continue;
                }
                let Some(_pin) = pinner.pin_writable(addr_usize, 4) else {
                    if crate::trace::d3d12_trace_enabled() {
                        eprintln!(
                            "[nyxia-d3d12] Bottom-of-pipe u32 write skipped (reason=not_pinned_writable)"
                        );
                    }
                    continue;
                };
                // SAFETY: `addr_usize` is non-null, 4-byte aligned, and held under a live
                // writable `_pin` acquired from `GuestMemoryPinner::pin_writable` that prevents
                // decommit, release, or writability revocation until after this store completes.
                unsafe {
                    let atom = AtomicU32::from_ptr(addr_usize as *mut u32);
                    atom.store(value, Ordering::Release);
                }
            }
            PendingBottomOfPipeWrite::U64 { address, value } => {
                let Ok(addr_usize) = usize::try_from(address) else {
                    continue;
                };
                if addr_usize == 0 || !addr_usize.is_multiple_of(8) {
                    continue;
                }
                let Some(_pin) = pinner.pin_writable(addr_usize, 8) else {
                    if crate::trace::d3d12_trace_enabled() {
                        eprintln!(
                            "[nyxia-d3d12] Bottom-of-pipe u64 write skipped (reason=not_pinned_writable)"
                        );
                    }
                    continue;
                };
                // SAFETY: `addr_usize` is non-null, 8-byte aligned, and held under a live
                // writable `_pin` acquired from `GuestMemoryPinner::pin_writable` that prevents
                // decommit, release, or writability revocation until after this store completes.
                unsafe {
                    let atom = AtomicU64::from_ptr(addr_usize as *mut u64);
                    atom.store(value, Ordering::Release);
                }
            }
        }
    }
}

impl QueueCompletionWorker {
    fn new(reaper: &Arc<ScratchBufferReaper>) -> Result<Self, GpuError> {
        let host = Arc::clone(&reaper.host);
        let fence = reaper.fence();
        let shared = Arc::new((
            Mutex::new(QueueCompletionInner {
                queue: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let worker_host = host;
        let worker_reaper = Arc::clone(reaper);
        let worker_shared = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("nyxia-queue-completion".to_string())
            .spawn(move || {
                loop {
                    let item = {
                        let (lock, cvar) = &*worker_shared;
                        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
                        while guard.queue.is_empty() && !guard.shutdown {
                            guard = cvar.wait(guard).unwrap_or_else(|p| p.into_inner());
                        }
                        match guard.queue.pop_front() {
                            Some(item) => item,
                            None => break,
                        }
                    };
                    let mut aborted = false;
                    loop {
                        match worker_host.wait_fence(
                            fence,
                            item.fence_value,
                            Some(COMPLETION_WAIT_POLL_NS),
                        ) {
                            Ok(()) => break,
                            Err(GpuError::Timeout) => {
                                let (lock, _) = &*worker_shared;
                                let shutting_down =
                                    lock.lock().unwrap_or_else(|p| p.into_inner()).shutdown;
                                if shutting_down {
                                    aborted = true;
                                    break;
                                }
                            }
                            Err(_) => {
                                aborted = true;
                                break;
                            }
                        }
                    }
                    if aborted {
                        // Abort remaining queued work without writing guest memory or destroying
                        // buffers on an unconfirmed fence (e.g. DeviceLost or shutdown with a
                        // stuck fence).
                        worker_reaper.mark_failed();
                        let (lock, _) = &*worker_shared;
                        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
                        guard.queue.clear();
                        drop(guard);
                        crate::cmdlist::drop_b4g4r4a4_readbacks_for_fence(&worker_host, fence);
                        break;
                    }
                    if item.has_shared_readbacks {
                        crate::cmdlist::flush_b4g4r4a4_readbacks_for_fence(
                            &worker_host,
                            fence,
                            item.fence_value,
                        );
                    }
                    worker_reaper.reap_up_to(item.fence_value);
                    if !item.bop_writes.is_empty() {
                        execute_bop_writes(&item.bop_writes);
                    }
                }
            })
            .map_err(|_| GpuError::InvalidArgument("failed to spawn queue completion thread"))?;
        Ok(Self {
            shared,
            thread: Some(thread),
        })
    }

    fn enqueue(&self, item: CompletionWorkItem) {
        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        guard.queue.push_back(item);
        cvar.notify_one();
    }

    fn shutdown_and_join(&mut self) {
        {
            let (lock, cvar) = &*self.shared;
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            guard.shutdown = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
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
    /// Optional per-queue frame sink overriding `D3D12RuntimeContext::current()`.
    frame_sink: Mutex<Option<Arc<FrameSink>>>,
    /// Lazily initialized synchronous texture readback context.
    sync_readback: Mutex<Option<StagingReadback>>,
    /// Lazily initialized async 2-slot readback ring shared weakly with the sink flusher.
    ring_readback: Arc<Mutex<Option<AsyncReadbackRing>>>,
    /// Strong handle keeping the active sink's weak readback flusher alive with this queue.
    readback_flusher: Mutex<Option<(Weak<FrameSink>, Arc<dyn Fn() + Send + Sync>)>>,
    /// Lock-free indicator that an `AsyncReadbackRing` is currently live on this queue.
    has_async_readback: AtomicBool,
    /// Count of validated direct-present calls (both published and headless).
    presented_frames: AtomicU64,
    /// Weak reference to the last drawn RTV0 resource (populated only when tracing is enabled).
    last_drawn_rtv0: Mutex<Option<Weak<crate::resource::ResourceInner>>>,
    /// Creation timestamp used for `PresentedFrame::elapsed_ms`.
    created_at: Instant,
    /// Bounded pool of idle `CommandListKind::Copy` handles reused across `Signal`/`Wait`.
    sync_cmd_pool: Mutex<Vec<CommandListId>>,
    /// Lazily initialized shared timeline fence, scratch-buffer reaper, and optional FIFO
    /// completion worker thread (the thread is spawned only when bottom-of-pipe guest-memory
    /// writes are submitted).
    timeline: Mutex<Option<QueueTimeline>>,
    /// Lock-free indicator that `timeline` has been initialized.
    has_timeline: AtomicBool,
    /// Registered COM object pointer cleared from `ACTIVE_QUEUES` on drop.
    com_this: AtomicUsize,
}

impl Drop for CommandQueueState {
    fn drop(&mut self) {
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
                        sink.publish_with_meta(h.frame, Some(h.tex_id), Some(h.tex_state));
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
        if let Some(mut tl) = timeline {
            if let Some(mut worker) = tl.worker.take() {
                worker.shutdown_and_join();
            }
            let last_ticket = tl.reaper.last_submitted_ticket();
            if !tl.reaper.is_failed()
                && last_ticket > tl.last_worker_ticket
                && !tl
                    .reaper
                    .wait_for_shutdown(last_ticket, COMPLETION_DROP_TIMEOUT)
            {
                tl.reaper.mark_failed();
            }
            if tl.reaper.is_failed() {
                // Skip destroying the shared fence and any pending scratch buffers if completion
                // could not be confirmed (e.g. device loss or stuck fence on shutdown).
                crate::cmdlist::drop_b4g4r4a4_readbacks_for_fence(&self.host, tl.reaper.fence());
            } else {
                tl.reaper.drain_clean_and_destroy_fence(last_ticket);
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
                        sink.publish_with_meta(h.frame, Some(h.tex_id), Some(h.tex_state));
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
    /// Presentable textures are transitioned from their tracked subresource-0 layout to
    /// `CopySource` and back (omitting redundant barriers when already `CopySource`, and
    /// promoting `Undefined` to `Common` after copy) and must be created with
    /// `TextureUsage::copy_source = true` on backends that enforce usage flags.
    pub fn present_resource(&self, resource: &ID3D12Resource) -> HRESULT {
        let (tex_id, width, height, format) =
            match validate_presentable_resource(&self.host, resource) {
                Ok(info) => info,
                Err(hr) => return hr,
            };
        let tex_state = resource.state.inner.current_texture_state();

        let Some(sink) = self.resolve_frame_sink() else {
            let frame_index = self.presented_frames.fetch_add(1, Ordering::AcqRel);
            crate::trace::record_presented_frame();
            self.maybe_probe_offscreen_rtv(frame_index, tex_id);
            crate::renderdoc::notify_frame_presented(self.host.as_ref(), frame_index, None);
            return S_OK;
        };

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
                        sink.publish_with_meta(h.frame, Some(h.tex_id), Some(h.tex_state));
                    }
                }
            }
            let frame_index = self.presented_frames.fetch_add(1, Ordering::AcqRel);
            crate::trace::record_presented_frame();
            self.maybe_probe_offscreen_rtv(frame_index, tex_id);
            sink.advance_without_readback();
            crate::renderdoc::notify_frame_presented(self.host.as_ref(), frame_index, Some(&sink));
            return S_OK;
        }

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
                    sink.publish_with_meta(h.frame, Some(h.tex_id), Some(h.tex_state));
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
            sink.publish_with_meta(h.frame, Some(h.tex_id), Some(h.tex_state));
        }
        crate::renderdoc::notify_frame_presented(self.host.as_ref(), submitted_frame, Some(&sink));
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

/// Create a new `ID3D12CommandQueue` COM object with the vtable layout for `origin` and a
/// shared device [`DescriptorRegistry`].
pub fn new_command_queue_for_origin_with_descriptors(
    host: Arc<dyn HostGpu>,
    upload_tracker: Arc<UploadTracker>,
    descriptors: Arc<DescriptorRegistry>,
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
            descriptors,
            desc,
            device_origin: origin,
            frame_sink: Mutex::new(None),
            sync_readback: Mutex::new(None),
            ring_readback: Arc::new(Mutex::new(None)),
            readback_flusher: Mutex::new(None),
            has_async_readback: AtomicBool::new(false),
            presented_frames: AtomicU64::new(0),
            last_drawn_rtv0: Mutex::new(None),
            created_at: Instant::now(),
            sync_cmd_pool: Mutex::new(Vec::new()),
            timeline: Mutex::new(None),
            has_timeline: AtomicBool::new(false),
            com_this: AtomicUsize::new(0),
        },
    );
    let this = ptr.as_void_ptr();
    ptr.state.com_this.store(this as usize, Ordering::Release);
    register_queue(this);
    ptr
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

macro_rules! queue_xbox_discovery_stub {
    ($name:ident, $index:expr) => {
        nyxia_guest_fn! {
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

nyxia_guest_fn! {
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
        trace_present_x(0, 0, 0, None, None, E_INVALIDARG);
        return E_INVALIDARG;
    }
    let planes = plane_count as u32;
    if !(1..=XBOX_QUEUE_PRESENT_X_MAX_PLANES).contains(&planes) || p_plane_params == 0 {
        trace_present_x(planes, 0, 0, None, None, E_INVALIDARG);
        return E_INVALIDARG;
    }
    // SAFETY: Caller passes a readable array of at least `planes` elements of
    // `D3D12XBOX_PRESENT_PLANE_PARAMETERS`; `read_unaligned` tolerates arbitrary alignment.
    let plane0 = unsafe {
        std::ptr::read_unaligned(p_plane_params as *const D3D12XBOX_PRESENT_PLANE_PARAMETERS)
    };
    if plane0.resource_count == 0 || plane0.pp_resources.is_null() {
        trace_present_x(planes, plane0.token, plane0.resource_count, None, None, E_INVALIDARG);
        return E_INVALIDARG;
    }
    // SAFETY: `plane0.pp_resources` was checked non-null and `plane0.resource_count > 0`;
    // `read_unaligned` tolerates arbitrary alignment.
    let res_ptr = unsafe { std::ptr::read_unaligned(plane0.pp_resources) };
    // SAFETY: `this` is registered in `ACTIVE_QUEUES`, so it refers to a live
    // `ID3D12CommandQueue` COM object for the duration of this call.
    let Some(queue) = (unsafe { ID3D12CommandQueue::from_raw(this) }) else {
        trace_present_x(planes, plane0.token, plane0.resource_count, None, None, E_INVALIDARG);
        return E_INVALIDARG;
    };
    let (trace_call, plane0_tex, plane1_tex) = if crate::trace::d3d12_trace_enabled() {
        let call = should_emit_present_x_trace(
            &QUEUE_PRESENT_X_TRACE_ORDINAL,
            &QUEUE_PRESENT_X_MULTIPLANE_COUNT,
            planes,
        );
        let (p0, p1) = if call.is_some() {
            let p0 = live_resource_texture_id(res_ptr);
            let p1 = if planes >= 2 {
                // SAFETY: `planes >= 2`, so caller supplies at least 2 elements at the 72-byte
                // `D3D12XBOX_PRESENT_PLANE_PARAMETERS` stride; `read_unaligned` tolerates arbitrary
                // alignment, and `plane_resource0_texture_id` validates pointers before reading.
                (p_plane_params as usize)
                    .checked_add(size_of::<D3D12XBOX_PRESENT_PLANE_PARAMETERS>())
                    .and_then(|addr| unsafe {
                        let plane1 = std::ptr::read_unaligned(
                            addr as *const D3D12XBOX_PRESENT_PLANE_PARAMETERS,
                        );
                        plane_resource0_texture_id(&plane1)
                    })
            } else {
                None
            };
            (p0, p1)
        } else {
            (None, None)
        };
        (call, p0, p1)
    } else {
        (None, None, None)
    };
    // SAFETY: `present_resource_ptr` rejects null and misaligned resource pointers.
    let hr = unsafe { queue.state.present_resource_ptr(res_ptr) };
    if let Some(call) = trace_call {
        emit_queue_diag_line(&format_present_x_trace(
            call,
            planes,
            plane0.token,
            plane0.resource_count,
            plane0_tex,
            plane1_tex,
            hr,
        ));
    }
    hr
}
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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

nyxia_guest_fn! {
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
    let mut pending_replays: Vec<(
        &ID3D12GraphicsCommandList,
        Vec<gantry_host_api::CommandListId>,
    )> = Vec::new();
    let mut any_resubmitted = false;
    let destroy_pending_replays = |pending: Vec<(
        &ID3D12GraphicsCommandList,
        Vec<gantry_host_api::CommandListId>,
    )>| {
        for (cl, replay_ids) in pending {
            for id in replay_ids {
                cl.state.host.destroy_command_list(id);
            }
        }
    };
    for (idx, &ptr) in slice.iter().enumerate() {
        // SAFETY: Valid `ID3D12GraphicsCommandList` pointer.
        let Some(cl) = (unsafe { ID3D12GraphicsCommandList::from_raw(ptr) }) else {
            destroy_pending_replays(pending_replays);
            crate::trace::trace_queue_cmdlist_skipped(
                "null_or_invalid_cmdlist",
                idx as u32,
                num_command_lists,
            );
            return;
        };
        let Some((segs, resubmitted)) = cl.state.collect_closed_segments_with_resubmit() else {
            destroy_pending_replays(pending_replays);
            crate::trace::trace_queue_cmdlist_skipped("not_closed", idx as u32, num_command_lists);
            return;
        };
        let dup_in_batch = validated_lists.iter().any(|prev| std::ptr::eq(*prev, cl));
        let needs_replay = resubmitted || dup_in_batch;
        any_resubmitted |= needs_replay;
        validated_lists.push(cl);
        if needs_replay {
            match cl.state.materialize_replay_segments() {
                Ok(replay_ids) => {
                    if !replay_ids.is_empty() {
                        ids.extend(replay_ids.iter().copied());
                        pending_replays.push((cl, replay_ids));
                    }
                }
                Err(error) => {
                    let segments_so_far = ids.len();
                    destroy_pending_replays(pending_replays);
                    report_queue_diag_failure(
                        QueueDiagOperation::ExecuteCommandLists,
                        QueueDiagStage::Replay,
                        obj.state.desc,
                        num_command_lists,
                        segments_so_far,
                        None,
                        Some(true),
                        &error,
                    );
                    return;
                }
            }
        } else {
            ids.extend(segs);
        }
    }
    if !ids.is_empty() {
        if obj.state.device_origin == DeviceOrigin::Xbox {
            for cl in &validated_lists {
                for (heap, start_slot, count) in cl.state.snapshot_bound_table_ranges() {
                    obj.state.descriptors.sync_heap_range(
                        &*obj.state.host,
                        &heap,
                        start_slot,
                        count,
                        "table",
                    );
                }
            }
            obj.state
                .descriptors
                .sync_all_shader_visible_heaps(&*obj.state.host);
        }
        let pending_rbs: Vec<_> = validated_lists
            .iter()
            .flat_map(|cl| cl.state.snapshot_pending_b4g4r4a4_readbacks())
            .collect();
        let pending_bop_writes: Vec<QueuedBopWrite> = validated_lists
            .iter()
            .flat_map(|cl| {
                let pinner = cl.state.memory_pinner();
                cl.state
                    .snapshot_pending_bop_writes()
                    .into_iter()
                    .map(move |write| QueuedBopWrite {
                        write,
                        pinner: pinner.clone(),
                    })
            })
            .collect();

        let has_scratch_flags: Vec<bool> = validated_lists
            .iter()
            .map(|cl| cl.state.has_scratch_buffers())
            .collect();
        let any_scratch = has_scratch_flags.iter().copied().any(|b| b);
        let needs_timeline =
            any_scratch || !pending_bop_writes.is_empty() || !pending_rbs.is_empty();

        if needs_timeline {
            // Hold `timeline` across lazy-init, ticket allocation, submit, and FIFO enqueue so
            // monotonic timeline tickets always match host submission order. The completion worker
            // thread never locks `timeline`.
            let mut tl_guard = obj
                .state
                .timeline
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if tl_guard.is_none() {
                match obj.state.host.create_fence(0) {
                    Ok(fence) => {
                        let reaper =
                            Arc::new(ScratchBufferReaper::new(Arc::clone(&obj.state.host), fence));
                        *tl_guard = Some(QueueTimeline {
                            reaper,
                            next_ticket: 1,
                            last_worker_ticket: 0,
                            worker: None,
                        });
                        obj.state.has_timeline.store(true, Ordering::Release);
                    }
                    Err(error) => {
                        drop(tl_guard);
                        destroy_pending_replays(pending_replays);
                        report_queue_diag_failure(
                            QueueDiagOperation::ExecuteCommandLists,
                            QueueDiagStage::Submit,
                            obj.state.desc,
                            num_command_lists,
                            ids.len(),
                            None,
                            Some(any_resubmitted),
                            &error,
                        );
                        return;
                    }
                }
            }
            let Some(tl) = tl_guard.as_mut() else {
                drop(tl_guard);
                destroy_pending_replays(pending_replays);
                return;
            };
            if tl.reaper.is_failed() {
                drop(tl_guard);
                destroy_pending_replays(pending_replays);
                report_queue_diag_failure(
                    QueueDiagOperation::ExecuteCommandLists,
                    QueueDiagStage::Submit,
                    obj.state.desc,
                    num_command_lists,
                    ids.len(),
                    None,
                    Some(any_resubmitted),
                    &GpuError::DeviceLost,
                );
                return;
            }
            if !pending_bop_writes.is_empty() && tl.worker.is_none() {
                match QueueCompletionWorker::new(&tl.reaper) {
                    Ok(w) => tl.worker = Some(w),
                    Err(error) => {
                        drop(tl_guard);
                        destroy_pending_replays(pending_replays);
                        report_queue_diag_failure(
                            QueueDiagOperation::ExecuteCommandLists,
                            QueueDiagStage::Submit,
                            obj.state.desc,
                            num_command_lists,
                            ids.len(),
                            None,
                            Some(any_resubmitted),
                            &error,
                        );
                        return;
                    }
                }
            }
            let ticket = tl.next_ticket;
            tl.next_ticket = tl.next_ticket.saturating_add(1);
            let fence = tl.reaper.fence();
            for cl in &validated_lists {
                cl.state.mark_submitted();
            }
            crate::trace::record_command_list_submission();
            let submit_desc = SubmitDesc::new(&ids).signalling(fence, ticket);
            let submit_res = obj.state.host.submit(&submit_desc);
            // Destroy one-shot replay handles immediately after `submit` returns (Ok or Err);
            // `HostGpu::destroy_command_list` defers Vulkan pool destruction until the GPU
            // timeline passes the submission.
            destroy_pending_replays(pending_replays);
            match submit_res {
                Ok(()) => {
                    tl.reaper.record_submitted(ticket);
                    for (cl, has_scratch) in validated_lists
                        .iter()
                        .zip(has_scratch_flags.iter().copied())
                    {
                        cl.state.apply_xbox_texture_state_transitions();
                        cl.state.apply_texture_state_transitions();
                        if has_scratch {
                            cl.state
                                .record_scratch_retire(Arc::clone(&tl.reaper), ticket);
                        }
                        if crate::trace::d3d12_trace_enabled()
                            && let Some(weak) = cl.state.last_drawn_rtv0()
                        {
                            *obj.state
                                .last_drawn_rtv0
                                .lock()
                                .unwrap_or_else(|p| p.into_inner()) = Some(weak);
                        }
                    }
                    let has_shared_readbacks = !pending_rbs.is_empty();
                    if has_shared_readbacks {
                        crate::cmdlist::enqueue_b4g4r4a4_readbacks_shared(
                            Arc::clone(&obj.state.host),
                            fence,
                            ticket,
                            pending_rbs,
                        );
                    }
                    if (!pending_bop_writes.is_empty() || has_shared_readbacks)
                        && let Some(worker) = tl.worker.as_ref()
                    {
                        worker.enqueue(CompletionWorkItem {
                            fence_value: ticket,
                            bop_writes: pending_bop_writes,
                            has_shared_readbacks,
                        });
                        tl.last_worker_ticket = ticket;
                    }
                    let reaper = Arc::clone(&tl.reaper);
                    drop(tl_guard);
                    reaper.reap_completed();
                    crate::trace::record_completed_gpu_submission();
                    trace_queue_submit_ok(
                        QueueDiagOperation::ExecuteCommandLists,
                        obj.state.desc,
                        num_command_lists,
                        ids.len(),
                        None,
                    );
                }
                Err(error) => {
                    drop(tl_guard);
                    report_queue_diag_failure(
                        QueueDiagOperation::ExecuteCommandLists,
                        QueueDiagStage::Submit,
                        obj.state.desc,
                        num_command_lists,
                        ids.len(),
                        None,
                        Some(any_resubmitted),
                        &error,
                    );
                }
            }
            return;
        }

        for cl in &validated_lists {
            cl.state.mark_submitted();
        }
        crate::trace::record_command_list_submission();
        let submit_desc = SubmitDesc::new(&ids);
        let submit_res = obj.state.host.submit(&submit_desc);
        // Destroy one-shot replay handles immediately after `submit` returns (Ok or Err);
        // `HostGpu::destroy_command_list` defers Vulkan pool destruction until the GPU
        // timeline passes the submission, preventing unbounded command-pool retention when
        // a closed command list is resubmitted without `Reset`.
        destroy_pending_replays(pending_replays);
        match submit_res {
            Ok(()) => {
                // Advance Xbox placed texture tracked states only after the submission is
                // accepted by the host, in batch order, so unsubmitted/reset/failed command lists
                // never corrupt the state observed by `Unmap` or `flush_all_mapped`.
                for cl in &validated_lists {
                    cl.state.apply_xbox_texture_state_transitions();
                    cl.state.apply_texture_state_transitions();
                    if crate::trace::d3d12_trace_enabled()
                        && let Some(weak) = cl.state.last_drawn_rtv0()
                    {
                        *obj.state
                            .last_drawn_rtv0
                            .lock()
                            .unwrap_or_else(|p| p.into_inner()) = Some(weak);
                    }
                }
                // Reap any previously retired scratch buffers whose submission ticket has
                // already completed, even when this submission carries no scratch buffers itself.
                obj.state.maybe_reap_scratch();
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
    } else {
        destroy_pending_replays(pending_replays);
    }
}
}

nyxia_guest_fn! {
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
    // Acquire a pooled copy command list to signal the timeline fence on the GPU queue,
    // ensuring all prior submissions have completed before the fence advances.
    let cmd = match obj.state.acquire_sync_cmdlist() {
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
    obj.state.release_sync_cmdlist(cmd, res.is_ok());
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
}

nyxia_guest_fn! {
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
    let cmd = match obj.state.acquire_sync_cmdlist() {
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
    obj.state.release_sync_cmdlist(cmd, res.is_ok());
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

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

fn is_aligned_u64_out(ptr: *mut u64) -> bool {
    !ptr.is_null() && (ptr as usize) % align_of::<u64>() == 0
}

fn virtual_clock_tick_nanos() -> u64 {
    static ANCHOR: OnceLock<Instant> = OnceLock::new();
    let start = ANCHOR.get_or_init(Instant::now);
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_marker(
    _this: *mut c_void,
    _metadata: u32,
    _data: *const c_void,
    _size: u32,
) {
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_begin_event(
    _this: *mut c_void,
    _metadata: u32,
    _data: *const c_void,
    _size: u32,
) {
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_end_event(_this: *mut c_void) {}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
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
    Replay,
    Submit,
}

impl QueueDiagStage {
    fn label(self) -> &'static str {
        match self {
            QueueDiagStage::FlushUploads => "flush_uploads",
            QueueDiagStage::CreateCommandList => "create_command_list",
            QueueDiagStage::BeginCommandList => "begin_command_list",
            QueueDiagStage::EndCommandList => "end_command_list",
            QueueDiagStage::Replay => "replay",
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

/// Compute `(max_rgb, max_alpha, nonzero_px)` over tightly-packed RGBA8 bytes.
fn compute_rgba8_pixel_stats(rgba8: &[u8]) -> (u8, u8, u64) {
    let mut max_rgb = 0u8;
    let mut max_alpha = 0u8;
    let mut nonzero_px = 0u64;
    for px in rgba8.chunks_exact(4) {
        let rgb = px[0].max(px[1]).max(px[2]);
        if rgb > max_rgb {
            max_rgb = rgb;
        }
        if px[3] > max_alpha {
            max_alpha = px[3];
        }
        if (px[0] | px[1] | px[2] | px[3]) != 0 {
            nonzero_px += 1;
        }
    }
    (max_rgb, max_alpha, nonzero_px)
}

/// Safely extract an opaque texture ID from a live `ID3D12Resource` pointer, validating
/// non-nullness, alignment, and `ACTIVE_RESOURCES` membership before dereferencing.
fn live_resource_texture_id(res_ptr: *mut c_void) -> Option<u64> {
    if res_ptr.is_null()
        || !(res_ptr as usize).is_multiple_of(align_of::<ID3D12Resource>())
        || !crate::resource::is_active_resource(res_ptr)
    {
        return None;
    }
    // SAFETY: `res_ptr` was checked non-null, aligned, and registered in `ACTIVE_RESOURCES`.
    let res = unsafe { ID3D12Resource::from_raw(res_ptr) }?;
    match res.state.inner.handle {
        ResourceHandle::Texture { id, .. } => Some(crate::trace::opaque_texture_id(id)),
        ResourceHandle::Buffer(_) => None,
    }
}

/// Safely extract the first resource's opaque texture ID from a copied `PresentX` plane struct.
///
/// # Safety
/// If `plane.pp_resources` is non-null and `plane.resource_count > 0`, it must point to at least
/// one readable `*mut c_void`.
unsafe fn plane_resource0_texture_id(plane: &D3D12XBOX_PRESENT_PLANE_PARAMETERS) -> Option<u64> {
    if plane.resource_count == 0
        || plane.pp_resources.is_null()
        || !(plane.pp_resources as usize).is_multiple_of(align_of::<*mut c_void>())
    {
        return None;
    }
    // SAFETY: `pp_resources` was checked non-null, aligned, and `resource_count > 0`.
    let res_ptr = unsafe { std::ptr::read_unaligned(plane.pp_resources) };
    live_resource_texture_id(res_ptr)
}

/// Process-wide `PresentX` call counter; touched only when `NYXIA_TRACE_D3D12` is set.
static QUEUE_PRESENT_X_TRACE_ORDINAL: AtomicU64 = AtomicU64::new(0);

/// Separate cap counter for the first 8 `PresentX` calls with `plane_count > 1`.
static QUEUE_PRESENT_X_MULTIPLANE_COUNT: AtomicU32 = AtomicU32::new(0);

fn format_present_x_trace(
    call: u64,
    plane_count: u32,
    token: u64,
    resource_count: u32,
    plane0_tex: Option<u64>,
    plane1_tex: Option<u64>,
    hr: HRESULT,
) -> String {
    let mut p0 = String::with_capacity(20);
    let mut p1 = String::with_capacity(20);
    match plane0_tex {
        Some(id) => p0.push_str(&id.to_string()),
        None => p0.push_str("none"),
    }
    match plane1_tex {
        Some(id) => p1.push_str(&id.to_string()),
        None => p1.push_str("none"),
    }
    format!(
        "[nyxia-d3d12] ID3D12CommandQueue::PresentX (call={call}, plane_count={plane_count}, token={token}, resource_count={resource_count}, plane0_tex={p0}, plane1_tex={p1}) -> hr={}",
        crate::trace::format_hr(hr)
    )
}

fn should_emit_present_x_trace(
    ordinal_counter: &AtomicU64,
    multiplane_counter: &AtomicU32,
    plane_count: u32,
) -> Option<u64> {
    let ordinal = ordinal_counter.fetch_add(1, Ordering::Relaxed);
    if crate::trace::should_trace_sampled_ordinal(
        ordinal,
        QUEUE_PRESENT_X_INITIAL_CAP,
        QUEUE_PRESENT_X_SAMPLE_WINDOWS,
    ) {
        return Some(ordinal);
    }
    if plane_count > 1
        && crate::trace::take_saturating_trace_budget(
            multiplane_counter,
            QUEUE_PRESENT_X_MULTIPLANE_CAP,
        )
    {
        return Some(ordinal);
    }
    None
}

fn trace_present_x(
    plane_count: u32,
    token: u64,
    resource_count: u32,
    plane0_tex: Option<u64>,
    plane1_tex: Option<u64>,
    hr: HRESULT,
) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    let Some(call) = should_emit_present_x_trace(
        &QUEUE_PRESENT_X_TRACE_ORDINAL,
        &QUEUE_PRESENT_X_MULTIPLANE_COUNT,
        plane_count,
    ) else {
        return;
    };
    emit_queue_diag_line(&format_present_x_trace(
        call,
        plane_count,
        token,
        resource_count,
        plane0_tex,
        plane1_tex,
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

    struct StrictOneShotHost {
        inner: gantry_host_api::mock::MockHost,
        submitted: std::sync::Mutex<std::collections::HashSet<gantry_host_api::CommandListId>>,
        submit_batches: std::sync::Mutex<Vec<Vec<gantry_host_api::CommandListId>>>,
        live_lists: std::sync::Mutex<std::collections::HashSet<gantry_host_api::CommandListId>>,
        ops: std::sync::Mutex<
            std::collections::HashMap<gantry_host_api::CommandListId, Vec<&'static str>>,
        >,
        created_count: AtomicUsize,
        wait_idle_calls: AtomicUsize,
        fail_next_begin: std::sync::atomic::AtomicBool,
        fail_next_submit: std::sync::atomic::AtomicBool,
    }

    impl StrictOneShotHost {
        fn new() -> Self {
            Self {
                inner: gantry_host_api::mock::MockHost::new(),
                submitted: std::sync::Mutex::new(std::collections::HashSet::new()),
                submit_batches: std::sync::Mutex::new(Vec::new()),
                live_lists: std::sync::Mutex::new(std::collections::HashSet::new()),
                ops: std::sync::Mutex::new(std::collections::HashMap::new()),
                created_count: AtomicUsize::new(0),
                wait_idle_calls: AtomicUsize::new(0),
                fail_next_begin: std::sync::atomic::AtomicBool::new(false),
                fail_next_submit: std::sync::atomic::AtomicBool::new(false),
            }
        }

        fn record(&self, list: gantry_host_api::CommandListId, op: &'static str) {
            self.ops
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .entry(list)
                .or_default()
                .push(op);
        }

        fn ops_for(&self, list: gantry_host_api::CommandListId) -> Vec<&'static str> {
            self.ops
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .get(&list)
                .cloned()
                .unwrap_or_default()
        }

        fn batches(&self) -> Vec<Vec<gantry_host_api::CommandListId>> {
            self.submit_batches
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone()
        }

        fn live_count(&self) -> usize {
            self.live_lists
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .len()
        }
    }

    impl gantry_host_api::HostGpu for StrictOneShotHost {
        fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &gantry_host_api::device::Features {
            self.inner.features()
        }
        fn create_buffer(
            &self,
            desc: &gantry_host_api::resource::BufferDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: gantry_host_api::BufferId) {
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(
            &self,
            buffer: gantry_host_api::BufferId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(
            &self,
            buffer: gantry_host_api::BufferId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: gantry_host_api::BufferId,
            offset: u64,
            size: u64,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(
            &self,
            desc: &gantry_host_api::resource::TextureDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: gantry_host_api::TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(
            &self,
            texture: gantry_host_api::TextureId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(
            &self,
            desc: &gantry_host_api::resource::TextureViewDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: gantry_host_api::TextureViewId) {
            self.inner.destroy_texture_view(view);
        }
        fn create_descriptor_heap(
            &self,
            desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, heap: gantry_host_api::DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(heap);
        }
        fn write_descriptors(
            &self,
            heap: gantry_host_api::DescriptorHeapId,
            first: u32,
            descriptors: &[gantry_host_api::descriptor::Descriptor],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(
            &self,
            copies: &[gantry_host_api::descriptor::DescriptorCopy],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, signature: gantry_host_api::RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn create_graphics_pipeline_ex(
            &self,
            desc: &gantry_host_api::pipeline::GraphicsPipelineDescEx<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
            self.inner.create_graphics_pipeline_ex(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: gantry_host_api::GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: gantry_host_api::ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(
            &self,
            kind: gantry_host_api::command::CommandListKind,
        ) -> gantry_host_api::GpuResult<gantry_host_api::CommandListId> {
            let id = self.inner.create_command_list(kind)?;
            self.created_count.fetch_add(1, Ordering::Relaxed);
            self.live_lists
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert(id);
            Ok(id)
        }
        fn destroy_command_list(&self, list: gantry_host_api::CommandListId) {
            self.live_lists
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&list);
            self.submitted
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&list);
            self.inner.destroy_command_list(list);
        }
        fn begin_command_list(
            &self,
            list: gantry_host_api::CommandListId,
        ) -> gantry_host_api::GpuResult<()> {
            if self.fail_next_begin.swap(false, Ordering::AcqRel) {
                return Err(GpuError::InvalidArgument("injected begin failure"));
            }
            self.ops
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&list);
            self.submitted
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&list);
            self.inner.begin_command_list(list)
        }
        fn end_command_list(
            &self,
            list: gantry_host_api::CommandListId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(
            &self,
            list: gantry_host_api::CommandListId,
        ) -> gantry_host_api::GpuResult<()> {
            self.ops
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&list);
            self.submitted
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&list);
            self.inner.reset_command_list(list)
        }
        fn barriers(
            &self,
            list: gantry_host_api::CommandListId,
            barriers: &[gantry_host_api::command::Barrier],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.barriers(list, barriers)?;
            self.record(list, "barriers");
            Ok(())
        }
        fn copy_buffer(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::BufferCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_buffer(list, copy)?;
            self.record(list, "copy_buffer");
            Ok(())
        }
        fn copy_texture(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::TextureCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_texture(list, copy)?;
            self.record(list, "copy_texture");
            Ok(())
        }
        fn copy_buffer_to_texture(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_buffer_to_texture(list, copy)?;
            self.record(list, "copy_buffer_to_texture");
            Ok(())
        }
        fn copy_texture_to_buffer(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)?;
            self.record(list, "copy_texture_to_buffer");
            Ok(())
        }
        fn clear_render_target(
            &self,
            list: gantry_host_api::CommandListId,
            view: gantry_host_api::TextureViewId,
            color: [f32; 4],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.clear_render_target(list, view, color)?;
            self.record(list, "clear_render_target");
            Ok(())
        }
        fn clear_depth_stencil(
            &self,
            list: gantry_host_api::CommandListId,
            view: gantry_host_api::TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.clear_depth_stencil(list, view, depth, stencil)?;
            self.record(list, "clear_depth_stencil");
            Ok(())
        }
        fn begin_render_pass(
            &self,
            list: gantry_host_api::CommandListId,
            desc: &gantry_host_api::command::RenderPassDesc<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.begin_render_pass(list, desc)?;
            self.record(list, "begin_render_pass");
            Ok(())
        }
        fn end_render_pass(
            &self,
            list: gantry_host_api::CommandListId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.end_render_pass(list)?;
            self.record(list, "end_render_pass");
            Ok(())
        }
        fn set_viewports(
            &self,
            list: gantry_host_api::CommandListId,
            viewports: &[gantry_host_api::command::Viewport],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_viewports(list, viewports)?;
            self.record(list, "set_viewports");
            Ok(())
        }
        fn set_scissors(
            &self,
            list: gantry_host_api::CommandListId,
            scissors: &[gantry_host_api::command::ScissorRect],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_scissors(list, scissors)?;
            self.record(list, "set_scissors");
            Ok(())
        }
        fn bind_graphics_pipeline(
            &self,
            list: gantry_host_api::CommandListId,
            pipeline: gantry_host_api::GraphicsPipelineId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, pipeline)?;
            self.record(list, "bind_graphics_pipeline");
            Ok(())
        }
        fn bind_compute_pipeline(
            &self,
            list: gantry_host_api::CommandListId,
            pipeline: gantry_host_api::ComputePipelineId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.bind_compute_pipeline(list, pipeline)?;
            self.record(list, "bind_compute_pipeline");
            Ok(())
        }
        fn set_root_constants(
            &self,
            list: gantry_host_api::CommandListId,
            constants: gantry_host_api::command::RootConstants<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_root_constants(list, constants)?;
            self.record(list, "set_root_constants");
            Ok(())
        }
        fn set_root_descriptor(
            &self,
            list: gantry_host_api::CommandListId,
            descriptor: gantry_host_api::command::RootDescriptor,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_root_descriptor(list, descriptor)?;
            self.record(list, "set_root_descriptor");
            Ok(())
        }
        fn set_descriptor_table(
            &self,
            list: gantry_host_api::CommandListId,
            table: gantry_host_api::command::DescriptorTable<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_descriptor_table(list, table)?;
            self.record(list, "set_descriptor_table");
            Ok(())
        }
        fn set_vertex_buffers(
            &self,
            list: gantry_host_api::CommandListId,
            first_slot: u32,
            views: &[gantry_host_api::command::VertexBufferView],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_vertex_buffers(list, first_slot, views)?;
            self.record(list, "set_vertex_buffers");
            Ok(())
        }
        fn set_index_buffer(
            &self,
            list: gantry_host_api::CommandListId,
            view: gantry_host_api::command::IndexBufferView,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_index_buffer(list, view)?;
            self.record(list, "set_index_buffer");
            Ok(())
        }
        fn draw(
            &self,
            list: gantry_host_api::CommandListId,
            args: gantry_host_api::command::DrawArgs,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.draw(list, args)?;
            self.record(list, "draw");
            Ok(())
        }
        fn draw_indexed(
            &self,
            list: gantry_host_api::CommandListId,
            args: gantry_host_api::command::DrawIndexedArgs,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.draw_indexed(list, args)?;
            self.record(list, "draw_indexed");
            Ok(())
        }
        fn dispatch(
            &self,
            list: gantry_host_api::CommandListId,
            args: gantry_host_api::command::DispatchArgs,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.dispatch(list, args)?;
            self.record(list, "dispatch");
            Ok(())
        }
        fn create_fence(
            &self,
            initial_value: u64,
        ) -> gantry_host_api::GpuResult<gantry_host_api::FenceId> {
            self.inner.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: gantry_host_api::FenceId) {
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: gantry_host_api::FenceId) -> gantry_host_api::GpuResult<u64> {
            self.inner.fence_value(fence)
        }
        fn submit(
            &self,
            desc: &gantry_host_api::command::SubmitDesc<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            if self.fail_next_submit.swap(false, Ordering::AcqRel) {
                return Err(GpuError::InvalidArgument("injected submit failure"));
            }
            // Enforce VkHost's one-time-submit rule: submitting any already-submitted handle
            // fails the entire submission with `InvalidArgument("command list is not closed")`.
            let mut submitted = self.submitted.lock().unwrap_or_else(|p| p.into_inner());
            let mut seen_in_batch = std::collections::HashSet::new();
            for &id in desc.command_lists {
                if submitted.contains(&id) || !seen_in_batch.insert(id) {
                    return Err(GpuError::InvalidArgument("command list is not closed"));
                }
            }
            self.inner.submit(desc)?;
            submitted.extend(desc.command_lists.iter().copied());
            self.submit_batches
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(desc.command_lists.to_vec());
            Ok(())
        }
        fn wait_fence(
            &self,
            fence: gantry_host_api::FenceId,
            value: u64,
            timeout_ns: Option<u64>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn wait_idle(&self) -> gantry_host_api::GpuResult<()> {
            self.wait_idle_calls.fetch_add(1, Ordering::Relaxed);
            self.inner.wait_idle()
        }
        fn create_swapchain(
            &self,
            desc: &gantry_host_api::swapchain::SwapchainDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(
            &self,
            swapchain: gantry_host_api::SwapchainId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            timeout_ns: Option<u64>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            image: gantry_host_api::swapchain::AcquiredImage,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            width: u32,
            height: u32,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
    }

    struct SampleGraphicsResources {
        _rt_res: crate::com::ComPtr<crate::resource::ID3D12Resource>,
        _rtv_heap: crate::com::ComPtr<crate::heap::ID3D12DescriptorHeap>,
        _pso: crate::com::ComPtr<crate::pipeline::ID3D12PipelineState>,
    }

    fn record_sample_graphics_commands(
        host: &std::sync::Arc<StrictOneShotHost>,
        descriptors: &std::sync::Arc<crate::heap::DescriptorRegistry>,
        upload_tracker: &crate::resource::UploadTracker,
        cl: &crate::com::ComPtr<crate::cmdlist::ID3D12GraphicsCommandList>,
    ) -> SampleGraphicsResources {
        use gantry_host_api::HostGpu as _;
        let host_dyn: std::sync::Arc<dyn gantry_host_api::HostGpu> = host.clone();
        let format = gantry_host_api::resource::Format::R8G8B8A8Unorm;
        let rt_tex = host
            .create_texture(&gantry_host_api::resource::TextureDesc::texture_2d(
                16,
                16,
                format,
                gantry_host_api::resource::TextureUsage {
                    render_target: true,
                    ..gantry_host_api::resource::TextureUsage::NONE
                },
            ))
            .expect("rt tex");
        let rt_res = crate::resource::new_resource(
            std::sync::Arc::clone(&host_dyn),
            crate::resource::ResourceHandle::Texture { id: rt_tex, format },
            crate::types::D3D12_RESOURCE_DESC {
                dimension: crate::types::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                alignment: 0,
                width: 16,
                height: 16,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: crate::types::DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: crate::types::DXGI_SAMPLE_DESC {
                    count: 1,
                    quality: 0,
                },
                layout: crate::types::D3D12_TEXTURE_LAYOUT_UNKNOWN,
                flags: crate::types::D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            },
            crate::types::D3D12_HEAP_PROPERTIES {
                ty: crate::types::D3D12_HEAP_TYPE_DEFAULT,
                cpu_page_property: 0,
                memory_pool_preference: 0,
                creation_node_mask: 1,
                visible_node_mask: 1,
            },
            crate::types::D3D12_HEAP_FLAG_NONE,
            gantry_host_api::resource::MemoryClass::Device,
            0,
            upload_tracker,
        );
        let rt_view = host
            .create_texture_view(&gantry_host_api::resource::TextureViewDesc::level_zero(
                rt_tex, format,
            ))
            .expect("rt view");
        let (rtv_storage, _) = crate::heap::try_alloc_descriptor_heap_storage(1).expect("storage");
        let rtv_heap = crate::heap::new_descriptor_heap(
            std::sync::Arc::clone(&host_dyn),
            std::sync::Arc::clone(descriptors),
            crate::types::D3D12_DESCRIPTOR_HEAP_DESC {
                ty: crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                num_descriptors: 1,
                flags: 0,
                node_mask: 0,
            },
            None,
            crate::heap::HeapCpuBacking::Owned(rtv_storage),
            vec![crate::heap::CpuDescriptorSlot::Rtv {
                view: rt_view,
                texture: rt_tex,
                format,
                width: 16,
                height: 16,
                mip: 0,
            }],
        )
        .expect("rtv heap");
        let rtv_cpu = crate::types::D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: rtv_heap.state.entry.cpu_base(),
        };
        let rs_id = host
            .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
            .expect("rs");
        let pso = crate::pipeline::new_graphics_pipeline(
            host_dyn,
            crate::pipeline::GraphicsPipelineTemplate {
                root_signature: rs_id,
                vs_words: std::sync::Arc::new(vec![0u32; 1]),
                ps_words: std::sync::Arc::new(vec![0u32; 1]),
                vertices: Vec::new(),
                per_instance_slots: Vec::new(),
                render_targets: vec![gantry_host_api::pipeline::RenderTargetState::new(format)],
                depth_format: None,
                depth: gantry_host_api::pipeline::DepthState::default(),
                raster: gantry_host_api::pipeline::RasterState::default(),
                sample_count: 1,
                base_topology: gantry_host_api::pipeline::PrimitiveTopology::TriangleList,
                vertex_subgroup_size: None,
                fragment_subgroup_size: None,
                augmented_root_signature: None,
                variants: std::sync::Mutex::new(std::collections::HashMap::new()),
            },
        );
        let barrier = crate::types::D3D12_RESOURCE_BARRIER {
            ty: crate::types::D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            flags: 0,
            u: crate::types::D3D12_RESOURCE_BARRIER_UNION {
                transition: crate::types::D3D12_RESOURCE_TRANSITION_BARRIER {
                    resource: rt_res.as_void_ptr(),
                    subresource: crate::types::D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: crate::types::D3D12_RESOURCE_STATE_COMMON,
                    state_after: crate::types::D3D12_RESOURCE_STATE_RENDER_TARGET,
                },
            },
        };
        let clear = [0.1f32, 0.2, 0.3, 1.0];
        let vtbl = unsafe { &*cl.vtbl };
        unsafe {
            (vtbl.resource_barrier)(cl.as_void_ptr(), 1, &barrier);
            (vtbl.clear_render_target_view)(cl.as_void_ptr(), rtv_cpu, &clear, 0, std::ptr::null());
            (vtbl.set_pipeline_state)(cl.as_void_ptr(), pso.as_void_ptr());
            (vtbl.om_set_render_targets)(cl.as_void_ptr(), 1, &rtv_cpu, 0, std::ptr::null());
            (vtbl.draw_instanced)(cl.as_void_ptr(), 3, 1, 0, 0);
            assert_eq!((vtbl.close)(cl.as_void_ptr()), crate::com::S_OK);
        }
        SampleGraphicsResources {
            _rt_res: rt_res,
            _rtv_heap: rtv_heap,
            _pso: pso,
        }
    }

    #[test]
    fn resubmit_empty_closed_command_list_succeeds_without_double_submit() {
        let host = std::sync::Arc::new(StrictOneShotHost::new());
        let host_dyn: std::sync::Arc<dyn gantry_host_api::HostGpu> = host.clone();
        let queue = super::new_command_queue(
            std::sync::Arc::clone(&host_dyn),
            std::sync::Arc::new(crate::resource::UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
        );
        let cl = crate::cmdlist::new_command_list(
            host_dyn,
            std::sync::Arc::new(crate::heap::DescriptorRegistry::new()),
            std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default()),
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("create cl");
        let cl_vtbl = unsafe { &*cl.vtbl };
        assert_eq!(
            unsafe { (cl_vtbl.close)(cl.as_void_ptr()) },
            crate::com::S_OK
        );
        assert_eq!(host.created_count.load(Ordering::Relaxed), 1);

        let orig = cl.state.collect_closed_segments().expect("closed")[0];
        let lists = [cl.as_void_ptr()];
        unsafe {
            super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr());
            // Resubmit empty closed command list: materializes a fresh empty one-shot handle
            // so submission/failure semantics are preserved without double-submitting `orig`.
            super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr());
        }
        let batches = host.batches();
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0], vec![orig]);
        assert_eq!(batches[1].len(), 1);
        assert_ne!(batches[1][0], orig);
        assert!(host.ops_for(batches[1][0]).is_empty());
        assert_eq!(host.created_count.load(Ordering::Relaxed), 2);
        drop(cl);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn resubmit_non_empty_command_list_replays_and_reset_restores_direct_path() {
        let host = std::sync::Arc::new(StrictOneShotHost::new());
        let host_dyn: std::sync::Arc<dyn gantry_host_api::HostGpu> = host.clone();
        let descriptors = std::sync::Arc::new(crate::heap::DescriptorRegistry::new());
        let upload_tracker = std::sync::Arc::new(crate::resource::UploadTracker::default());
        let queue = super::new_command_queue(
            std::sync::Arc::clone(&host_dyn),
            std::sync::Arc::clone(&upload_tracker),
            D3D12_COMMAND_QUEUE_DESC::default(),
        );
        let cl = crate::cmdlist::new_command_list(
            host_dyn,
            std::sync::Arc::clone(&descriptors),
            std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default()),
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("create cl");
        let _res = record_sample_graphics_commands(&host, &descriptors, &upload_tracker, &cl);
        let orig = cl.state.collect_closed_segments().expect("closed")[0];
        let orig_ops = host.ops_for(orig);
        assert!(orig_ops.contains(&"barriers"));
        assert!(orig_ops.contains(&"clear_render_target"));
        assert!(orig_ops.contains(&"bind_graphics_pipeline"));
        assert!(orig_ops.contains(&"draw"));

        let lists = [cl.as_void_ptr()];
        // First submit uses `orig` directly (zero extra command list creation).
        unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
        assert_eq!(host.created_count.load(Ordering::Relaxed), 1);
        assert_eq!(host.batches().len(), 1);
        assert_eq!(host.batches()[0], vec![orig]);

        // Resubmit creates a fresh one-shot replay list with identical ops and destroys it
        // immediately after `submit` returns so live count stays bounded at 1.
        unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
        assert_eq!(host.created_count.load(Ordering::Relaxed), 2);
        assert_eq!(host.batches().len(), 2);
        let replay1 = host.batches()[1][0];
        assert_ne!(replay1, orig);
        assert_eq!(host.ops_for(replay1), orig_ops);
        assert_eq!(host.live_count(), 1);

        // Reset clears `replay_ops` without forcing `wait_idle` when no scratch buffers exist,
        // and restores the direct path.
        let wait_before = host.wait_idle_calls.load(Ordering::Relaxed);
        let cl_vtbl = unsafe { &*cl.vtbl };
        assert_eq!(
            unsafe {
                (cl_vtbl.reset)(cl.as_void_ptr(), std::ptr::null_mut(), std::ptr::null_mut())
            },
            crate::com::S_OK
        );
        assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), wait_before);
        assert_eq!(host.live_count(), 1);
        assert_eq!(
            unsafe { (cl_vtbl.close)(cl.as_void_ptr()) },
            crate::com::S_OK
        );
        unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
        assert_eq!(host.created_count.load(Ordering::Relaxed), 2);
        assert_eq!(host.batches().len(), 3);
        assert_eq!(host.batches()[2], vec![orig]);

        drop(cl);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn duplicate_command_list_in_single_batch_submits_orig_and_replay_and_cleans_on_drop() {
        let host = std::sync::Arc::new(StrictOneShotHost::new());
        let host_dyn: std::sync::Arc<dyn gantry_host_api::HostGpu> = host.clone();
        let descriptors = std::sync::Arc::new(crate::heap::DescriptorRegistry::new());
        let upload_tracker = std::sync::Arc::new(crate::resource::UploadTracker::default());
        let queue = super::new_command_queue(
            std::sync::Arc::clone(&host_dyn),
            std::sync::Arc::clone(&upload_tracker),
            D3D12_COMMAND_QUEUE_DESC::default(),
        );
        let cl = crate::cmdlist::new_command_list(
            host_dyn,
            std::sync::Arc::clone(&descriptors),
            std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default()),
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("create cl");
        let _res = record_sample_graphics_commands(&host, &descriptors, &upload_tracker, &cl);
        let orig = cl.state.collect_closed_segments().expect("closed")[0];
        let orig_ops = host.ops_for(orig);

        // Passing [cl, cl] in one ExecuteCommandLists batch submits [orig, replay].
        let lists = [cl.as_void_ptr(), cl.as_void_ptr()];
        unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 2, lists.as_ptr()) };
        assert_eq!(host.batches().len(), 1);
        assert_eq!(host.batches()[0].len(), 2);
        assert_eq!(host.batches()[0][0], orig);
        let replay = host.batches()[0][1];
        assert_ne!(replay, orig);
        assert_eq!(host.ops_for(replay), orig_ops);
        assert_eq!(host.live_count(), 1);

        // Drop without Reset destroys `orig` without forcing `wait_idle` when no scratch
        // buffers are retained.
        let wait_before = host.wait_idle_calls.load(Ordering::Relaxed);
        drop(cl);
        assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), wait_before);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn aborted_batch_validation_destroys_pending_replay_handles() {
        let host = std::sync::Arc::new(StrictOneShotHost::new());
        let host_dyn: std::sync::Arc<dyn gantry_host_api::HostGpu> = host.clone();
        let descriptors = std::sync::Arc::new(crate::heap::DescriptorRegistry::new());
        let upload_tracker = std::sync::Arc::new(crate::resource::UploadTracker::default());
        let queue = super::new_command_queue(
            std::sync::Arc::clone(&host_dyn),
            std::sync::Arc::clone(&upload_tracker),
            D3D12_COMMAND_QUEUE_DESC::default(),
        );
        let cl = crate::cmdlist::new_command_list(
            std::sync::Arc::clone(&host_dyn),
            std::sync::Arc::clone(&descriptors),
            std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default()),
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("create cl");
        let unclosed = crate::cmdlist::new_command_list(
            host_dyn,
            std::sync::Arc::clone(&descriptors),
            std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default()),
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("create unclosed");
        let _res = record_sample_graphics_commands(&host, &descriptors, &upload_tracker, &cl);
        assert_eq!(host.live_count(), 2);

        // [cl, cl, unclosed] materializes a replay for the second `cl`, then rejects on `unclosed`.
        let lists = [cl.as_void_ptr(), cl.as_void_ptr(), unclosed.as_void_ptr()];
        unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 3, lists.as_ptr()) };
        assert!(host.batches().is_empty());
        assert_eq!(
            host.live_count(),
            2,
            "uncommitted replay handle must be destroyed"
        );
        assert!(
            !cl.state
                .collect_closed_segments_with_resubmit()
                .expect("still closed")
                .1,
            "aborted batch must not mark command list submitted"
        );

        drop(cl);
        drop(unclosed);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn resubmit_empty_closed_command_list_1000_times_does_not_leak() {
        let host = std::sync::Arc::new(StrictOneShotHost::new());
        let host_dyn: std::sync::Arc<dyn gantry_host_api::HostGpu> = host.clone();
        let queue = super::new_command_queue(
            std::sync::Arc::clone(&host_dyn),
            std::sync::Arc::new(crate::resource::UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
        );
        let cl = crate::cmdlist::new_command_list(
            host_dyn,
            std::sync::Arc::new(crate::heap::DescriptorRegistry::new()),
            std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default()),
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("create cl");
        let cl_vtbl = unsafe { &*cl.vtbl };
        assert_eq!(
            unsafe { (cl_vtbl.close)(cl.as_void_ptr()) },
            crate::com::S_OK
        );

        let lists = [cl.as_void_ptr()];
        unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
        for _ in 0..1000 {
            unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
            assert_eq!(host.live_count(), 1);
        }
        assert_eq!(host.batches().len(), 1001);
        assert_eq!(host.created_count.load(Ordering::Relaxed), 1001);
        drop(cl);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn resubmit_non_empty_command_list_1000_times_and_failed_submit_do_not_leak() {
        let host = std::sync::Arc::new(StrictOneShotHost::new());
        let host_dyn: std::sync::Arc<dyn gantry_host_api::HostGpu> = host.clone();
        let descriptors = std::sync::Arc::new(crate::heap::DescriptorRegistry::new());
        let upload_tracker = std::sync::Arc::new(crate::resource::UploadTracker::default());
        let queue = super::new_command_queue(
            std::sync::Arc::clone(&host_dyn),
            std::sync::Arc::clone(&upload_tracker),
            D3D12_COMMAND_QUEUE_DESC::default(),
        );
        let cl = crate::cmdlist::new_command_list(
            host_dyn,
            std::sync::Arc::clone(&descriptors),
            std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default()),
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("create cl");
        let _res = record_sample_graphics_commands(&host, &descriptors, &upload_tracker, &cl);
        let orig = cl.state.collect_closed_segments().expect("closed")[0];
        let orig_ops = host.ops_for(orig);

        let lists = [cl.as_void_ptr()];
        unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
        for _ in 0..1000 {
            unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
            assert_eq!(host.live_count(), 1);
        }
        let batches = host.batches();
        assert_eq!(batches.len(), 1001);
        assert_eq!(batches[0], vec![orig]);
        for batch in &batches[1..] {
            assert_eq!(batch.len(), 1);
            assert_ne!(batch[0], orig);
            assert_eq!(host.ops_for(batch[0]), orig_ops);
        }

        // Submit failure on a resubmitted batch still destroys the replay handle immediately.
        host.fail_next_submit.store(true, Ordering::Release);
        unsafe { super::queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
        assert_eq!(host.live_count(), 1);
        assert_eq!(host.batches().len(), 1001);

        drop(cl);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn queue_sync_cmd_pool_reuses_bounds_discards_failed_and_drops_cleanly() {
        use gantry_host_api::HostGpu as _;

        let host = std::sync::Arc::new(StrictOneShotHost::new());
        let host_dyn: std::sync::Arc<dyn gantry_host_api::HostGpu> = host.clone();
        let queue = super::new_command_queue(
            std::sync::Arc::clone(&host_dyn),
            std::sync::Arc::new(crate::resource::UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
        );
        let fence_id = host.create_fence(0).expect("fence");
        let fence = crate::fence::new_fence(std::sync::Arc::clone(&host_dyn), fence_id, 0, None);

        // 100 sequential Signal/Wait calls reuse a single pooled Copy command list.
        for i in 1..=50u64 {
            assert_eq!(
                unsafe { super::queue_signal(queue.as_void_ptr(), fence.as_void_ptr(), i) },
                crate::com::S_OK
            );
            assert_eq!(
                unsafe { super::queue_wait(queue.as_void_ptr(), fence.as_void_ptr(), i) },
                crate::com::S_OK
            );
        }
        assert_eq!(host.created_count.load(Ordering::Relaxed), 1);
        assert_eq!(host.live_count(), 1);
        let first_cmd = host.batches()[0][0];

        // Failure on submit destroys the handle instead of returning it to the pool.
        host.fail_next_submit.store(true, Ordering::Release);
        assert_eq!(
            unsafe { super::queue_signal(queue.as_void_ptr(), fence.as_void_ptr(), 51) },
            crate::com::E_FAIL
        );
        assert_eq!(host.live_count(), 0);
        assert_eq!(
            unsafe { super::queue_signal(queue.as_void_ptr(), fence.as_void_ptr(), 52) },
            crate::com::S_OK
        );
        assert_eq!(host.created_count.load(Ordering::Relaxed), 2);
        assert_eq!(host.live_count(), 1);
        let second_cmd = host.batches().last().expect("batch")[0];
        assert_ne!(second_cmd, first_cmd);

        // Failure on begin destroys the handle instead of returning it to the pool.
        host.fail_next_begin.store(true, Ordering::Release);
        assert_eq!(
            unsafe { super::queue_wait(queue.as_void_ptr(), fence.as_void_ptr(), 52) },
            crate::com::E_FAIL
        );
        assert_eq!(host.live_count(), 0);
        assert_eq!(
            unsafe { super::queue_wait(queue.as_void_ptr(), fence.as_void_ptr(), 52) },
            crate::com::S_OK
        );
        assert_eq!(host.created_count.load(Ordering::Relaxed), 3);
        assert_eq!(host.live_count(), 1);
        let third_cmd = host.batches().last().expect("batch")[0];
        assert_ne!(third_cmd, second_cmd);

        // Concurrent/nested acquisitions keep at most MAX_POOLED_SYNC_CMDLISTS idle handles.
        let mut held = Vec::new();
        for _ in 0..(super::MAX_POOLED_SYNC_CMDLISTS + 2) {
            held.push(queue.state.acquire_sync_cmdlist().expect("acquire"));
        }
        assert_eq!(host.live_count(), super::MAX_POOLED_SYNC_CMDLISTS + 2);
        for cmd in held {
            queue.state.release_sync_cmdlist(cmd, true);
        }
        assert_eq!(host.live_count(), super::MAX_POOLED_SYNC_CMDLISTS);

        // Concurrent Signal/Wait calls across threads never exceed the pool bound.
        let queue_addr = queue.as_void_ptr() as usize;
        let fence_addr = fence.as_void_ptr() as usize;
        std::thread::scope(|scope| {
            for t in 0..4usize {
                scope.spawn(move || {
                    let q = queue_addr as *mut c_void;
                    let f = fence_addr as *mut c_void;
                    for i in 0..25u64 {
                        let v = 100 + (t as u64) * 100 + i;
                        assert_eq!(unsafe { super::queue_signal(q, f, v) }, crate::com::S_OK);
                        assert_eq!(unsafe { super::queue_wait(q, f, v) }, crate::com::S_OK);
                    }
                });
            }
        });
        assert!(host.live_count() <= super::MAX_POOLED_SYNC_CMDLISTS);

        // Dropping the queue destroys all remaining pooled handles.
        drop(fence);
        drop(queue);
        assert_eq!(host.live_count(), 0);
    }

    #[test]
    fn bop_writes_require_live_writable_pin_and_fail_closed_without_pinner() {
        use super::*;
        use crate::exports::GuestMemoryPin;

        struct ReadableOnlyPinner;
        impl GuestMemoryPinner for ReadableOnlyPinner {
            fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
                None
            }
        }

        struct TrackingWritablePin(Arc<AtomicUsize>);
        impl GuestMemoryPin for TrackingWritablePin {}
        impl Drop for TrackingWritablePin {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Release);
            }
        }

        struct TrackingWritablePinner {
            allowed: (usize, usize),
            active: Arc<AtomicUsize>,
            calls: AtomicUsize,
        }
        impl GuestMemoryPinner for TrackingWritablePinner {
            fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
                None
            }
            fn pin_writable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                let end = addr.checked_add(size)?;
                if addr >= self.allowed.0 && end <= self.allowed.1 {
                    self.active.fetch_add(1, Ordering::AcqRel);
                    Some(Box::new(TrackingWritablePin(Arc::clone(&self.active))))
                } else {
                    None
                }
            }
        }

        let target = Box::new(AtomicU32::new(0x1111_2222));
        let addr = (&*target as *const AtomicU32) as usize;

        // Default `pin_writable` fails closed.
        let ro_pinner: Arc<dyn GuestMemoryPinner> = Arc::new(ReadableOnlyPinner);
        assert!(ro_pinner.pin_writable(addr, 4).is_none());

        // Missing pinner fails closed.
        execute_bop_writes(&[QueuedBopWrite {
            write: PendingBottomOfPipeWrite::U32 {
                address: addr as u64,
                value: 0xDEAD_BEEF,
            },
            pinner: None,
        }]);
        assert_eq!(target.load(Ordering::Acquire), 0x1111_2222);

        // Readable-only pinner (`pin_writable == None`) fails closed.
        execute_bop_writes(&[QueuedBopWrite {
            write: PendingBottomOfPipeWrite::U32 {
                address: addr as u64,
                value: 0xDEAD_BEEF,
            },
            pinner: Some(ro_pinner),
        }]);
        assert_eq!(target.load(Ordering::Acquire), 0x1111_2222);

        // Writable pinner acquires and releases a live pin around the atomic store.
        let active = Arc::new(AtomicUsize::new(0));
        let pinner = Arc::new(TrackingWritablePinner {
            allowed: (addr, addr + 4),
            active: Arc::clone(&active),
            calls: AtomicUsize::new(0),
        });
        let pinner_dyn: Arc<dyn GuestMemoryPinner> = pinner.clone();
        execute_bop_writes(&[QueuedBopWrite {
            write: PendingBottomOfPipeWrite::U32 {
                address: addr as u64,
                value: 0x55AA_33CC,
            },
            pinner: Some(Arc::clone(&pinner_dyn)),
        }]);
        assert_eq!(target.load(Ordering::Acquire), 0x55AA_33CC);
        assert_eq!(pinner.calls.load(Ordering::Relaxed), 1);
        assert_eq!(active.load(Ordering::Acquire), 0);

        // Out-of-range write fails closed.
        execute_bop_writes(&[QueuedBopWrite {
            write: PendingBottomOfPipeWrite::U32 {
                address: (addr + 4) as u64,
                value: 0x9999_9999,
            },
            pinner: Some(pinner_dyn),
        }]);
        assert_eq!(target.load(Ordering::Acquire), 0x55AA_33CC);
    }

    #[test]
    fn bop_writes_wait_for_fence_replay_cancel_fail_closed_and_drop() {
        use super::*;
        use crate::cmdlist::{
            BufferAddressRegistry, UmaAutoImporter, new_xbox_command_list_with_uma,
        };
        use crate::com::E_INVALIDARG;
        use crate::heap::DescriptorRegistry;
        use crate::resource::UploadTracker;
        use crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT;
        use std::collections::HashMap;
        use std::sync::Condvar;
        use std::time::Duration;

        struct GatedFenceHost {
            inner: gantry_host_api::mock::MockHost,
            create_fence_calls: AtomicU64,
            destroy_fence_calls: AtomicU64,
            gate: (Mutex<(bool, bool)>, Condvar), // (released, fail_wait)
        }
        impl GatedFenceHost {
            fn new() -> Self {
                Self {
                    inner: gantry_host_api::mock::MockHost::new(),
                    create_fence_calls: AtomicU64::new(0),
                    destroy_fence_calls: AtomicU64::new(0),
                    gate: (Mutex::new((false, false)), Condvar::new()),
                }
            }
            fn release_all(&self) {
                let (lock, cvar) = &self.gate;
                let mut g = lock.lock().unwrap();
                g.0 = true;
                cvar.notify_all();
            }
            fn fail_all(&self) {
                let (lock, cvar) = &self.gate;
                let mut g = lock.lock().unwrap();
                g.1 = true;
                cvar.notify_all();
            }
        }
        impl HostGpu for GatedFenceHost {
            fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
                self.inner.adapter_info()
            }
            fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
                self.inner.device_info()
            }
            fn features(&self) -> &gantry_host_api::device::Features {
                self.inner.features()
            }
            fn create_buffer(
                &self,
                desc: &gantry_host_api::resource::BufferDesc,
            ) -> gantry_host_api::GpuResult<gantry_host_api::BufferId> {
                self.inner.create_buffer(desc)
            }
            fn destroy_buffer(&self, id: gantry_host_api::BufferId) {
                self.inner.destroy_buffer(id);
            }
            fn buffer_desc(
                &self,
                id: gantry_host_api::BufferId,
            ) -> gantry_host_api::GpuResult<gantry_host_api::resource::BufferDesc> {
                self.inner.buffer_desc(id)
            }
            fn buffer_address(
                &self,
                id: gantry_host_api::BufferId,
            ) -> gantry_host_api::GpuResult<gantry_host_api::resource::GpuAddress> {
                self.inner.buffer_address(id)
            }
            fn map_buffer(
                &self,
                id: gantry_host_api::BufferId,
                offset: u64,
                size: u64,
            ) -> gantry_host_api::GpuResult<gantry_host_api::resource::MappedRange<'_>>
            {
                self.inner.map_buffer(id, offset, size)
            }
            fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
                self.inner.unmap_buffer(range);
            }
            fn create_texture(
                &self,
                desc: &gantry_host_api::resource::TextureDesc,
            ) -> gantry_host_api::GpuResult<TextureId> {
                self.inner.create_texture(desc)
            }
            fn destroy_texture(&self, id: TextureId) {
                self.inner.destroy_texture(id);
            }
            fn texture_desc(
                &self,
                id: TextureId,
            ) -> gantry_host_api::GpuResult<gantry_host_api::resource::TextureDesc> {
                self.inner.texture_desc(id)
            }
            fn create_texture_view(
                &self,
                desc: &gantry_host_api::resource::TextureViewDesc,
            ) -> gantry_host_api::GpuResult<gantry_host_api::TextureViewId> {
                self.inner.create_texture_view(desc)
            }
            fn destroy_texture_view(&self, id: gantry_host_api::TextureViewId) {
                self.inner.destroy_texture_view(id);
            }
            fn create_descriptor_heap(
                &self,
                desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
            ) -> gantry_host_api::GpuResult<gantry_host_api::DescriptorHeapId> {
                self.inner.create_descriptor_heap(desc)
            }
            fn destroy_descriptor_heap(&self, id: gantry_host_api::DescriptorHeapId) {
                self.inner.destroy_descriptor_heap(id);
            }
            fn write_descriptors(
                &self,
                heap: gantry_host_api::DescriptorHeapId,
                first: u32,
                descriptors: &[gantry_host_api::descriptor::Descriptor],
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.write_descriptors(heap, first, descriptors)
            }
            fn copy_descriptors(
                &self,
                copies: &[gantry_host_api::descriptor::DescriptorCopy],
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.copy_descriptors(copies)
            }
            fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
                self.inner.descriptors_written(range);
            }
            fn create_root_signature(
                &self,
                desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
            ) -> gantry_host_api::GpuResult<gantry_host_api::RootSignatureId> {
                self.inner.create_root_signature(desc)
            }
            fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
                self.inner.destroy_root_signature(id);
            }
            fn create_graphics_pipeline(
                &self,
                desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
            ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
                self.inner.create_graphics_pipeline(desc)
            }
            fn destroy_graphics_pipeline(&self, id: gantry_host_api::GraphicsPipelineId) {
                self.inner.destroy_graphics_pipeline(id);
            }
            fn create_compute_pipeline(
                &self,
                desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
            ) -> gantry_host_api::GpuResult<gantry_host_api::ComputePipelineId> {
                self.inner.create_compute_pipeline(desc)
            }
            fn destroy_compute_pipeline(&self, id: gantry_host_api::ComputePipelineId) {
                self.inner.destroy_compute_pipeline(id);
            }
            fn create_command_list(
                &self,
                kind: gantry_host_api::command::CommandListKind,
            ) -> gantry_host_api::GpuResult<CommandListId> {
                self.inner.create_command_list(kind)
            }
            fn destroy_command_list(&self, list: CommandListId) {
                self.inner.destroy_command_list(list);
            }
            fn begin_command_list(&self, list: CommandListId) -> gantry_host_api::GpuResult<()> {
                self.inner.begin_command_list(list)
            }
            fn end_command_list(&self, list: CommandListId) -> gantry_host_api::GpuResult<()> {
                self.inner.end_command_list(list)
            }
            fn reset_command_list(&self, list: CommandListId) -> gantry_host_api::GpuResult<()> {
                self.inner.reset_command_list(list)
            }
            fn barriers(
                &self,
                list: CommandListId,
                barriers: &[gantry_host_api::command::Barrier],
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.barriers(list, barriers)
            }
            fn copy_buffer(
                &self,
                list: CommandListId,
                copy: &gantry_host_api::command::BufferCopy,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.copy_buffer(list, copy)
            }
            fn copy_texture(
                &self,
                list: CommandListId,
                copy: &gantry_host_api::command::TextureCopy,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.copy_texture(list, copy)
            }
            fn copy_buffer_to_texture(
                &self,
                list: CommandListId,
                copy: &gantry_host_api::command::BufferTextureCopy,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.copy_buffer_to_texture(list, copy)
            }
            fn copy_texture_to_buffer(
                &self,
                list: CommandListId,
                copy: &gantry_host_api::command::BufferTextureCopy,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.copy_texture_to_buffer(list, copy)
            }
            fn clear_render_target(
                &self,
                list: CommandListId,
                view: gantry_host_api::TextureViewId,
                color: [f32; 4],
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.clear_render_target(list, view, color)
            }
            fn clear_depth_stencil(
                &self,
                list: CommandListId,
                view: gantry_host_api::TextureViewId,
                depth: f32,
                stencil: u8,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.clear_depth_stencil(list, view, depth, stencil)
            }
            fn begin_render_pass(
                &self,
                list: CommandListId,
                desc: &gantry_host_api::command::RenderPassDesc<'_>,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.begin_render_pass(list, desc)
            }
            fn end_render_pass(&self, list: CommandListId) -> gantry_host_api::GpuResult<()> {
                self.inner.end_render_pass(list)
            }
            fn set_viewports(
                &self,
                list: CommandListId,
                vps: &[gantry_host_api::command::Viewport],
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.set_viewports(list, vps)
            }
            fn set_scissors(
                &self,
                list: CommandListId,
                scs: &[gantry_host_api::command::ScissorRect],
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.set_scissors(list, scs)
            }
            fn bind_graphics_pipeline(
                &self,
                list: CommandListId,
                p: gantry_host_api::GraphicsPipelineId,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.bind_graphics_pipeline(list, p)
            }
            fn bind_compute_pipeline(
                &self,
                list: CommandListId,
                p: gantry_host_api::ComputePipelineId,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.bind_compute_pipeline(list, p)
            }
            fn set_root_constants(
                &self,
                list: CommandListId,
                constants: gantry_host_api::command::RootConstants<'_>,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.set_root_constants(list, constants)
            }
            fn set_root_descriptor(
                &self,
                list: CommandListId,
                descriptor: gantry_host_api::command::RootDescriptor,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.set_root_descriptor(list, descriptor)
            }
            fn set_descriptor_table(
                &self,
                list: CommandListId,
                table: gantry_host_api::command::DescriptorTable<'_>,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.set_descriptor_table(list, table)
            }
            fn set_vertex_buffers(
                &self,
                list: CommandListId,
                first: u32,
                views: &[gantry_host_api::command::VertexBufferView],
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.set_vertex_buffers(list, first, views)
            }
            fn set_index_buffer(
                &self,
                list: CommandListId,
                view: gantry_host_api::command::IndexBufferView,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.set_index_buffer(list, view)
            }
            fn draw(
                &self,
                list: CommandListId,
                args: gantry_host_api::command::DrawArgs,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.draw(list, args)
            }
            fn draw_indexed(
                &self,
                list: CommandListId,
                args: gantry_host_api::command::DrawIndexedArgs,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.draw_indexed(list, args)
            }
            fn dispatch(
                &self,
                list: CommandListId,
                args: gantry_host_api::command::DispatchArgs,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.dispatch(list, args)
            }
            fn create_fence(&self, initial: u64) -> gantry_host_api::GpuResult<FenceId> {
                self.create_fence_calls.fetch_add(1, Ordering::Relaxed);
                self.inner.create_fence(initial)
            }
            fn destroy_fence(&self, id: FenceId) {
                self.destroy_fence_calls.fetch_add(1, Ordering::Relaxed);
                self.inner.destroy_fence(id);
            }
            fn fence_value(&self, id: FenceId) -> gantry_host_api::GpuResult<u64> {
                self.inner.fence_value(id)
            }
            fn wait_fence(
                &self,
                id: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> gantry_host_api::GpuResult<()> {
                let (lock, cvar) = &self.gate;
                let mut g = lock.lock().unwrap();
                match timeout_ns {
                    Some(ns) => {
                        let deadline = Instant::now() + Duration::from_nanos(ns);
                        while !g.0 && !g.1 {
                            let now = Instant::now();
                            if now >= deadline {
                                return Err(GpuError::Timeout);
                            }
                            let (next, res) = cvar.wait_timeout(g, deadline - now).unwrap();
                            g = next;
                            if res.timed_out() && !g.0 && !g.1 {
                                return Err(GpuError::Timeout);
                            }
                        }
                    }
                    None => {
                        while !g.0 && !g.1 {
                            g = cvar.wait(g).unwrap();
                        }
                    }
                }
                if g.1 {
                    return Err(GpuError::DeviceLost);
                }
                drop(g);
                self.inner.wait_fence(id, value, timeout_ns)
            }
            fn submit(&self, desc: &SubmitDesc<'_>) -> gantry_host_api::GpuResult<()> {
                self.inner.submit(desc)
            }
            fn wait_idle(&self) -> gantry_host_api::GpuResult<()> {
                self.inner.wait_idle()
            }
            fn create_swapchain(
                &self,
                desc: &gantry_host_api::swapchain::SwapchainDesc,
            ) -> gantry_host_api::GpuResult<gantry_host_api::SwapchainId> {
                self.inner.create_swapchain(desc)
            }
            fn destroy_swapchain(&self, id: gantry_host_api::SwapchainId) {
                self.inner.destroy_swapchain(id);
            }
            fn swapchain_info(
                &self,
                id: gantry_host_api::SwapchainId,
            ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
                self.inner.swapchain_info(id)
            }
            fn resize_swapchain(
                &self,
                id: gantry_host_api::SwapchainId,
                width: u32,
                height: u32,
            ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
                self.inner.resize_swapchain(id, width, height)
            }
            fn acquire_next_image(
                &self,
                id: gantry_host_api::SwapchainId,
                timeout_ns: Option<u64>,
            ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::AcquiredImage> {
                self.inner.acquire_next_image(id, timeout_ns)
            }
            fn present(
                &self,
                id: gantry_host_api::SwapchainId,
                image: gantry_host_api::swapchain::AcquiredImage,
            ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::PresentResult> {
                self.inner.present(id, image)
            }
        }

        type SlotFn =
            nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32);

        let val32 = Box::new(AtomicU32::new(0));
        let val64 = Box::new(AtomicU64::new(0));
        let ro32 = Box::new(AtomicU32::new(0xAAAA_AAAA));
        let addr32 = (&*val32 as *const AtomicU32) as usize;
        let addr64 = (&*val64 as *const AtomicU64) as usize;
        let ro_addr = (&*ro32 as *const AtomicU32) as usize;
        let uncomm_addr = ro_addr.wrapping_add(0x4000_0000) & !7usize;

        struct TestPin;
        impl crate::exports::GuestMemoryPin for TestPin {}
        struct TestWritablePinner {
            addr32: usize,
            addr64: usize,
        }
        impl GuestMemoryPinner for TestWritablePinner {
            fn pin_readable(
                &self,
                _addr: usize,
                _size: usize,
            ) -> Option<Box<dyn crate::exports::GuestMemoryPin>> {
                None
            }
            fn pin_writable(
                &self,
                addr: usize,
                size: usize,
            ) -> Option<Box<dyn crate::exports::GuestMemoryPin>> {
                if (addr == self.addr32 && size == 4) || (addr == self.addr64 && size == 8) {
                    Some(Box::new(TestPin))
                } else {
                    None
                }
            }
        }
        let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(TestWritablePinner { addr32, addr64 });

        let host_impl = Arc::new(GatedFenceHost::new());
        let host: Arc<dyn HostGpu> = host_impl.clone();
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let uma = Arc::new(UmaAutoImporter::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            None,
            Some(pinner),
            true,
        ));
        let queue = new_command_queue_for_origin(
            Arc::clone(&host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Xbox,
        );
        let cl = new_xbox_command_list_with_uma(
            Arc::clone(&host),
            Arc::new(DescriptorRegistry::new()),
            Arc::clone(&buffer_addrs),
            Arc::new(RwLock::new(HashMap::new())),
            Some(Arc::clone(&uma)),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("xbox cmdlist");
        let cl_ptr = cl.as_void_ptr();
        let vtbl = unsafe { *(cl_ptr as *const *const usize) };
        let slot71: SlotFn = unsafe { std::mem::transmute(*vtbl.add(71)) };
        let slot72: SlotFn = unsafe { std::mem::transmute(*vtbl.add(72)) };
        let slot73: SlotFn = unsafe { std::mem::transmute(*vtbl.add(73)) };
        let slot74: SlotFn = unsafe { std::mem::transmute(*vtbl.add(74)) };
        let close_fn: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> HRESULT) =
            unsafe { std::mem::transmute(*vtbl.add(9)) };
        let reset_fn: nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT
        ) = unsafe { std::mem::transmute(*vtbl.add(10)) };

        // Validation: null/unaligned rejected.
        assert_eq!(
            unsafe { slot71(std::ptr::null_mut(), addr32, 1, 0) },
            E_INVALIDARG
        );
        assert_eq!(unsafe { slot71(cl_ptr, 0, 1, 0) }, E_INVALIDARG);
        assert_eq!(unsafe { slot71(cl_ptr, addr32 + 1, 1, 0) }, E_INVALIDARG);
        assert_eq!(unsafe { slot72(cl_ptr, addr64 + 4, 1, 0) }, E_INVALIDARG);
        assert_eq!(unsafe { slot73(cl_ptr, addr32 + 1, 1, 0) }, E_INVALIDARG);
        assert_eq!(unsafe { slot74(cl_ptr, addr64 + 4, 1, 0) }, E_INVALIDARG);

        // No fence created for empty submissions.
        assert_eq!(unsafe { close_fn(cl_ptr) }, S_OK);
        let list_arr = [cl_ptr];
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, list_arr.as_ptr()) };
        assert_eq!(host_impl.create_fence_calls.load(Ordering::Relaxed), 0);

        // Record writable 32/64 writes, read-only & uncommitted writes, and waits.
        assert_eq!(
            unsafe { reset_fn(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
            S_OK
        );
        assert_eq!(unsafe { slot71(cl_ptr, addr32, 0x1122_3344, 0) }, S_OK);
        assert_eq!(
            unsafe { slot72(cl_ptr, addr64, 0x0123_4567_89AB_CDEF, 0) },
            S_OK
        );
        assert_eq!(unsafe { slot71(cl_ptr, ro_addr, 0xDEAD_BEEF, 0) }, S_OK);
        assert_eq!(unsafe { slot71(cl_ptr, uncomm_addr, 0xDEAD_BEEF, 0) }, S_OK);
        assert_eq!(unsafe { slot73(cl_ptr, addr32, 0x1122_3344, 0) }, S_OK);
        assert_eq!(
            unsafe { slot74(cl_ptr, addr64, 0x0123_4567_89AB_CDEF, 0) },
            S_OK
        );
        assert_eq!(unsafe { close_fn(cl_ptr) }, S_OK);
        // Writing to a closed command list is rejected.
        assert_eq!(unsafe { slot71(cl_ptr, addr32, 99, 0) }, E_INVALIDARG);

        // Submit while fence gate is closed -> guest memory must NOT change yet.
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, list_arr.as_ptr()) };
        std::thread::sleep(Duration::from_millis(25));
        assert_eq!(val32.load(Ordering::Acquire), 0);
        assert_eq!(val64.load(Ordering::Acquire), 0);
        assert_eq!(ro32.load(Ordering::Acquire), 0xAAAA_AAAA);
        assert_eq!(host_impl.create_fence_calls.load(Ordering::Relaxed), 1);

        // Release fence gate -> writes appear strictly after completion.
        host_impl.release_all();
        let wait_for = |pred: &dyn Fn() -> bool| {
            for _ in 0..200 {
                if pred() {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            false
        };
        assert!(wait_for(&|| {
            val32.load(Ordering::Acquire) == 0x1122_3344
                && val64.load(Ordering::Acquire) == 0x0123_4567_89AB_CDEF
        }));
        assert_eq!(ro32.load(Ordering::Acquire), 0xAAAA_AAAA);

        // Resubmission replays the writes and reuses the single shared fence.
        val32.store(0, Ordering::Release);
        val64.store(0, Ordering::Release);
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, list_arr.as_ptr()) };
        assert!(wait_for(&|| {
            val32.load(Ordering::Acquire) == 0x1122_3344
                && val64.load(Ordering::Acquire) == 0x0123_4567_89AB_CDEF
        }));
        assert_eq!(host_impl.create_fence_calls.load(Ordering::Relaxed), 1);

        // Reset cancels previously recorded writes.
        val32.store(0, Ordering::Release);
        val64.store(0, Ordering::Release);
        assert_eq!(
            unsafe { reset_fn(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
            S_OK
        );
        assert_eq!(unsafe { slot71(cl_ptr, addr32, 0x5555_6666, 0) }, S_OK);
        assert_eq!(
            unsafe { reset_fn(cl_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
            S_OK
        );
        assert_eq!(unsafe { close_fn(cl_ptr) }, S_OK);
        unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, list_arr.as_ptr()) };
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(val32.load(Ordering::Acquire), 0);

        // Drop cancels unsubmitted writes.
        drop(cl);
        drop(queue);
        assert_eq!(host_impl.destroy_fence_calls.load(Ordering::Relaxed), 1);

        // DeviceLost during wait_fence aborts pending writes and drops cleanly without destroying
        // the unconfirmed fence.
        let lost_host_impl = Arc::new(GatedFenceHost::new());
        lost_host_impl.fail_all();
        let lost_host: Arc<dyn HostGpu> = lost_host_impl.clone();
        let lost_queue = new_command_queue_for_origin(
            Arc::clone(&lost_host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Xbox,
        );
        let lost_cl = new_xbox_command_list_with_uma(
            Arc::clone(&lost_host),
            Arc::new(DescriptorRegistry::new()),
            Arc::clone(&buffer_addrs),
            Arc::new(RwLock::new(HashMap::new())),
            Some(Arc::clone(&uma)),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("lost cl");
        let lost_cl_ptr = lost_cl.as_void_ptr();
        val32.store(0, Ordering::Release);
        assert_eq!(unsafe { slot71(lost_cl_ptr, addr32, 0x9999_8888, 0) }, S_OK);
        assert_eq!(unsafe { close_fn(lost_cl_ptr) }, S_OK);
        let lost_arr = [lost_cl_ptr];
        unsafe { queue_execute_command_lists(lost_queue.as_void_ptr(), 1, lost_arr.as_ptr()) };
        drop(lost_cl);
        drop(lost_queue);
        assert_eq!(val32.load(Ordering::Acquire), 0);
        assert_eq!(lost_host_impl.create_fence_calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            lost_host_impl.destroy_fence_calls.load(Ordering::Relaxed),
            0
        );

        // Stuck fence (never signaled) aborts promptly on queue drop via bounded poll timeout
        // without hanging, writing guest memory, or destroying the unconfirmed fence.
        let stuck_host_impl = Arc::new(GatedFenceHost::new());
        let stuck_host: Arc<dyn HostGpu> = stuck_host_impl.clone();
        let stuck_queue = new_command_queue_for_origin(
            Arc::clone(&stuck_host),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
            DeviceOrigin::Xbox,
        );
        let stuck_cl = new_xbox_command_list_with_uma(
            Arc::clone(&stuck_host),
            Arc::new(DescriptorRegistry::new()),
            Arc::clone(&buffer_addrs),
            Arc::new(RwLock::new(HashMap::new())),
            Some(Arc::clone(&uma)),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("stuck cl");
        let stuck_cl_ptr = stuck_cl.as_void_ptr();
        val32.store(0, Ordering::Release);
        assert_eq!(
            unsafe { slot71(stuck_cl_ptr, addr32, 0x7777_6666, 0) },
            S_OK
        );
        assert_eq!(unsafe { close_fn(stuck_cl_ptr) }, S_OK);
        let stuck_arr = [stuck_cl_ptr];
        unsafe { queue_execute_command_lists(stuck_queue.as_void_ptr(), 1, stuck_arr.as_ptr()) };
        let drop_start = Instant::now();
        drop(stuck_cl);
        drop(stuck_queue);
        assert!(drop_start.elapsed() < Duration::from_secs(2));
        assert_eq!(val32.load(Ordering::Acquire), 0);
        assert_eq!(
            stuck_host_impl.create_fence_calls.load(Ordering::Relaxed),
            1
        );
        assert_eq!(
            stuck_host_impl.destroy_fence_calls.load(Ordering::Relaxed),
            0
        );
    }

    #[test]
    fn present_x_trace_formatting_and_multiplane_sampling() {
        use super::*;
        // Formatting with both planes present vs absent.
        let line_both = format_present_x_trace(500, 2, 77, 1, Some(10), Some(20), S_OK);
        assert_eq!(
            line_both,
            "[nyxia-d3d12] ID3D12CommandQueue::PresentX (call=500, plane_count=2, token=77, resource_count=1, plane0_tex=10, plane1_tex=20) -> hr=0x00000000 (S_OK)"
        );
        let line_none = format_present_x_trace(0, 1, 1, 1, None, None, E_INVALIDARG);
        assert_eq!(
            line_none,
            "[nyxia-d3d12] ID3D12CommandQueue::PresentX (call=0, plane_count=1, token=1, resource_count=1, plane0_tex=none, plane1_tex=none) -> hr=0x80070057 (E_INVALIDARG)"
        );

        // Sampling: 0..16, 500..=504, 1000..=1004, 2000..=2004 (16 + 5 + 5 + 5 = 31).
        let ord = AtomicU64::new(0);
        let mp = AtomicU32::new(0);
        let mut sampled = Vec::new();
        for _ in 0..2100 {
            if let Some(c) = should_emit_present_x_trace(&ord, &mp, 1) {
                sampled.push(c);
            }
        }
        assert_eq!(sampled.len(), 31);
        assert!(sampled.contains(&0));
        assert!(sampled.contains(&15));
        assert!(!sampled.contains(&16));
        assert!(sampled.contains(&500));
        assert!(sampled.contains(&504));
        assert!(sampled.contains(&1000));
        assert!(sampled.contains(&1004));
        assert!(sampled.contains(&2000));
        assert!(sampled.contains(&2004));

        // Multiplane switch after call 2100 is never starved, capped at 8 calls.
        let mut mp_calls = Vec::new();
        for _ in 0..20 {
            if let Some(c) = should_emit_present_x_trace(&ord, &mp, 2) {
                mp_calls.push(c);
            }
        }
        assert_eq!(mp_calls.len(), QUEUE_PRESENT_X_MULTIPLANE_CAP as usize);
        assert_eq!(mp_calls[0], 2100);
        assert_eq!(mp_calls[7], 2107);

        // Safe pointer helper rejects null, misaligned, and unregistered pointers.
        assert_eq!(live_resource_texture_id(std::ptr::null_mut()), None);
        assert_eq!(live_resource_texture_id(0x13 as *mut c_void), None);
        let fake_plane = D3D12XBOX_PRESENT_PLANE_PARAMETERS {
            resource_count: 1,
            pp_resources: std::ptr::null(),
            ..Default::default()
        };
        assert_eq!(unsafe { plane_resource0_texture_id(&fake_plane) }, None);
        let misaligned_pp = 0x13 as *const *mut c_void;
        let fake_plane2 = D3D12XBOX_PRESENT_PLANE_PARAMETERS {
            resource_count: 1,
            pp_resources: misaligned_pp,
            ..Default::default()
        };
        assert_eq!(unsafe { plane_resource0_texture_id(&fake_plane2) }, None);
    }

    #[test]
    fn diag_rtv_readback_probe_stats_skips_and_clean_teardown() {
        use super::*;
        use gantry_host_api::resource::{MemoryClass, ResourceState, TextureDesc, TextureUsage};

        assert_eq!(
            compute_rgba8_pixel_stats(&[0, 0, 0, 0, 10, 200, 30, 128, 0, 0, 0, 255]),
            (200, 255, 2)
        );
        assert_eq!(compute_rgba8_pixel_stats(&[0, 0, 0, 0]), (0, 0, 0));

        struct ProbeHost {
            inner: gantry_host_api::mock::MockHost,
            create_buf: AtomicU64,
            destroy_buf: AtomicU64,
            create_cmd: AtomicU64,
            destroy_cmd: AtomicU64,
            create_fence: AtomicU64,
            destroy_fence: AtomicU64,
            barriers: Mutex<Vec<(ResourceState, ResourceState)>>,
        }
        impl ProbeHost {
            fn new() -> Self {
                Self {
                    inner: gantry_host_api::mock::MockHost::new(),
                    create_buf: AtomicU64::new(0),
                    destroy_buf: AtomicU64::new(0),
                    create_cmd: AtomicU64::new(0),
                    destroy_cmd: AtomicU64::new(0),
                    create_fence: AtomicU64::new(0),
                    destroy_fence: AtomicU64::new(0),
                    barriers: Mutex::new(Vec::new()),
                }
            }
        }
        impl HostGpu for ProbeHost {
            fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
                self.inner.adapter_info()
            }
            fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
                self.inner.device_info()
            }
            fn features(&self) -> &gantry_host_api::device::Features {
                self.inner.features()
            }
            fn create_buffer(
                &self,
                desc: &gantry_host_api::resource::BufferDesc,
            ) -> gantry_host_api::GpuResult<gantry_host_api::BufferId> {
                self.create_buf.fetch_add(1, Ordering::Relaxed);
                self.inner.create_buffer(desc)
            }
            fn destroy_buffer(&self, id: gantry_host_api::BufferId) {
                self.destroy_buf.fetch_add(1, Ordering::Relaxed);
                self.inner.destroy_buffer(id);
            }
            fn buffer_desc(
                &self,
                id: gantry_host_api::BufferId,
            ) -> gantry_host_api::GpuResult<gantry_host_api::resource::BufferDesc> {
                self.inner.buffer_desc(id)
            }
            fn buffer_address(
                &self,
                id: gantry_host_api::BufferId,
            ) -> gantry_host_api::GpuResult<gantry_host_api::resource::GpuAddress> {
                self.inner.buffer_address(id)
            }
            fn map_buffer(
                &self,
                id: gantry_host_api::BufferId,
                offset: u64,
                size: u64,
            ) -> gantry_host_api::GpuResult<gantry_host_api::resource::MappedRange<'_>>
            {
                self.inner.map_buffer(id, offset, size)
            }
            fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
                self.inner.unmap_buffer(range);
            }
            fn create_texture(&self, desc: &TextureDesc) -> gantry_host_api::GpuResult<TextureId> {
                self.inner.create_texture(desc)
            }
            fn destroy_texture(&self, id: TextureId) {
                self.inner.destroy_texture(id);
            }
            fn texture_desc(&self, id: TextureId) -> gantry_host_api::GpuResult<TextureDesc> {
                self.inner.texture_desc(id)
            }
            fn create_texture_view(
                &self,
                desc: &gantry_host_api::resource::TextureViewDesc,
            ) -> gantry_host_api::GpuResult<gantry_host_api::TextureViewId> {
                self.inner.create_texture_view(desc)
            }
            fn destroy_texture_view(&self, id: gantry_host_api::TextureViewId) {
                self.inner.destroy_texture_view(id);
            }
            fn create_descriptor_heap(
                &self,
                desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
            ) -> gantry_host_api::GpuResult<gantry_host_api::DescriptorHeapId> {
                self.inner.create_descriptor_heap(desc)
            }
            fn destroy_descriptor_heap(&self, id: gantry_host_api::DescriptorHeapId) {
                self.inner.destroy_descriptor_heap(id);
            }
            fn write_descriptors(
                &self,
                heap: gantry_host_api::DescriptorHeapId,
                first: u32,
                descriptors: &[gantry_host_api::descriptor::Descriptor],
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.write_descriptors(heap, first, descriptors)
            }
            fn copy_descriptors(
                &self,
                copies: &[gantry_host_api::descriptor::DescriptorCopy],
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.copy_descriptors(copies)
            }
            fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
                self.inner.descriptors_written(range);
            }
            fn create_root_signature(
                &self,
                desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
            ) -> gantry_host_api::GpuResult<gantry_host_api::RootSignatureId> {
                self.inner.create_root_signature(desc)
            }
            fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
                self.inner.destroy_root_signature(id);
            }
            fn create_graphics_pipeline(
                &self,
                desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
            ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
                self.inner.create_graphics_pipeline(desc)
            }
            fn destroy_graphics_pipeline(&self, id: gantry_host_api::GraphicsPipelineId) {
                self.inner.destroy_graphics_pipeline(id);
            }
            fn create_compute_pipeline(
                &self,
                desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
            ) -> gantry_host_api::GpuResult<gantry_host_api::ComputePipelineId> {
                self.inner.create_compute_pipeline(desc)
            }
            fn destroy_compute_pipeline(&self, id: gantry_host_api::ComputePipelineId) {
                self.inner.destroy_compute_pipeline(id);
            }
            fn create_command_list(
                &self,
                kind: gantry_host_api::command::CommandListKind,
            ) -> gantry_host_api::GpuResult<CommandListId> {
                self.create_cmd.fetch_add(1, Ordering::Relaxed);
                self.inner.create_command_list(kind)
            }
            fn destroy_command_list(&self, list: CommandListId) {
                self.destroy_cmd.fetch_add(1, Ordering::Relaxed);
                self.inner.destroy_command_list(list);
            }
            fn begin_command_list(&self, list: CommandListId) -> gantry_host_api::GpuResult<()> {
                self.inner.begin_command_list(list)
            }
            fn end_command_list(&self, list: CommandListId) -> gantry_host_api::GpuResult<()> {
                self.inner.end_command_list(list)
            }
            fn reset_command_list(&self, list: CommandListId) -> gantry_host_api::GpuResult<()> {
                self.inner.reset_command_list(list)
            }
            fn barriers(
                &self,
                list: CommandListId,
                barriers: &[gantry_host_api::command::Barrier],
            ) -> gantry_host_api::GpuResult<()> {
                let mut log = self.barriers.lock().unwrap();
                for b in barriers {
                    if matches!(
                        b.target,
                        gantry_host_api::command::BarrierTarget::Texture { .. }
                    ) {
                        log.push((b.before, b.after));
                    }
                }
                self.inner.barriers(list, barriers)
            }
            fn copy_buffer(
                &self,
                list: CommandListId,
                copy: &gantry_host_api::command::BufferCopy,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.copy_buffer(list, copy)
            }
            fn copy_texture(
                &self,
                list: CommandListId,
                copy: &gantry_host_api::command::TextureCopy,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.copy_texture(list, copy)
            }
            fn copy_buffer_to_texture(
                &self,
                list: CommandListId,
                copy: &gantry_host_api::command::BufferTextureCopy,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.copy_buffer_to_texture(list, copy)
            }
            fn copy_texture_to_buffer(
                &self,
                list: CommandListId,
                copy: &gantry_host_api::command::BufferTextureCopy,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.copy_texture_to_buffer(list, copy)
            }
            fn clear_render_target(
                &self,
                list: CommandListId,
                view: gantry_host_api::TextureViewId,
                color: [f32; 4],
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.clear_render_target(list, view, color)
            }
            fn clear_depth_stencil(
                &self,
                list: CommandListId,
                view: gantry_host_api::TextureViewId,
                depth: f32,
                stencil: u8,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.clear_depth_stencil(list, view, depth, stencil)
            }
            fn begin_render_pass(
                &self,
                list: CommandListId,
                desc: &gantry_host_api::command::RenderPassDesc<'_>,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.begin_render_pass(list, desc)
            }
            fn end_render_pass(&self, list: CommandListId) -> gantry_host_api::GpuResult<()> {
                self.inner.end_render_pass(list)
            }
            fn set_viewports(
                &self,
                list: CommandListId,
                vps: &[gantry_host_api::command::Viewport],
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.set_viewports(list, vps)
            }
            fn set_scissors(
                &self,
                list: CommandListId,
                scs: &[gantry_host_api::command::ScissorRect],
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.set_scissors(list, scs)
            }
            fn bind_graphics_pipeline(
                &self,
                list: CommandListId,
                p: gantry_host_api::GraphicsPipelineId,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.bind_graphics_pipeline(list, p)
            }
            fn bind_compute_pipeline(
                &self,
                list: CommandListId,
                p: gantry_host_api::ComputePipelineId,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.bind_compute_pipeline(list, p)
            }
            fn set_root_constants(
                &self,
                list: CommandListId,
                constants: gantry_host_api::command::RootConstants<'_>,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.set_root_constants(list, constants)
            }
            fn set_root_descriptor(
                &self,
                list: CommandListId,
                descriptor: gantry_host_api::command::RootDescriptor,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.set_root_descriptor(list, descriptor)
            }
            fn set_descriptor_table(
                &self,
                list: CommandListId,
                table: gantry_host_api::command::DescriptorTable<'_>,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.set_descriptor_table(list, table)
            }
            fn set_vertex_buffers(
                &self,
                list: CommandListId,
                first: u32,
                views: &[gantry_host_api::command::VertexBufferView],
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.set_vertex_buffers(list, first, views)
            }
            fn set_index_buffer(
                &self,
                list: CommandListId,
                view: gantry_host_api::command::IndexBufferView,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.set_index_buffer(list, view)
            }
            fn draw(
                &self,
                list: CommandListId,
                args: gantry_host_api::command::DrawArgs,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.draw(list, args)
            }
            fn draw_indexed(
                &self,
                list: CommandListId,
                args: gantry_host_api::command::DrawIndexedArgs,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.draw_indexed(list, args)
            }
            fn dispatch(
                &self,
                list: CommandListId,
                args: gantry_host_api::command::DispatchArgs,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.dispatch(list, args)
            }
            fn create_fence(&self, value: u64) -> gantry_host_api::GpuResult<FenceId> {
                self.create_fence.fetch_add(1, Ordering::Relaxed);
                self.inner.create_fence(value)
            }
            fn destroy_fence(&self, id: FenceId) {
                self.destroy_fence.fetch_add(1, Ordering::Relaxed);
                self.inner.destroy_fence(id);
            }
            fn fence_value(&self, id: FenceId) -> gantry_host_api::GpuResult<u64> {
                self.inner.fence_value(id)
            }
            fn submit(&self, desc: &SubmitDesc<'_>) -> gantry_host_api::GpuResult<()> {
                self.inner.submit(desc)
            }
            fn wait_fence(
                &self,
                id: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> gantry_host_api::GpuResult<()> {
                self.inner.wait_fence(id, value, timeout_ns)
            }
            fn wait_idle(&self) -> gantry_host_api::GpuResult<()> {
                self.inner.wait_idle()
            }
            fn create_swapchain(
                &self,
                desc: &gantry_host_api::swapchain::SwapchainDesc,
            ) -> gantry_host_api::GpuResult<gantry_host_api::SwapchainId> {
                self.inner.create_swapchain(desc)
            }
            fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
                self.inner.destroy_swapchain(swapchain);
            }
            fn swapchain_info(
                &self,
                swapchain: gantry_host_api::SwapchainId,
            ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
                self.inner.swapchain_info(swapchain)
            }
            fn acquire_next_image(
                &self,
                swapchain: gantry_host_api::SwapchainId,
                timeout_ns: Option<u64>,
            ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::AcquiredImage> {
                self.inner.acquire_next_image(swapchain, timeout_ns)
            }
            fn present(
                &self,
                swapchain: gantry_host_api::SwapchainId,
                image: gantry_host_api::swapchain::AcquiredImage,
            ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::PresentResult> {
                self.inner.present(swapchain, image)
            }
            fn resize_swapchain(
                &self,
                swapchain: gantry_host_api::SwapchainId,
                width: u32,
                height: u32,
            ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
                self.inner.resize_swapchain(swapchain, width, height)
            }
        }

        let probe_host = Arc::new(ProbeHost::new());
        let host_dyn: Arc<dyn HostGpu> = probe_host.clone();
        let tracker = UploadTracker::default();
        let queue = new_command_queue(
            Arc::clone(&host_dyn),
            Arc::new(UploadTracker::default()),
            D3D12_COMMAND_QUEUE_DESC::default(),
        );
        let tex_desc = TextureDesc::texture_2d(
            2,
            2,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                render_target: true,
                copy_source: true,
                sampled: true,
                ..Default::default()
            },
        )
        .starting_in(ResourceState::ShaderResource);
        let offscreen_id = host_dyn.create_texture(&tex_desc).expect("offscreen");
        let presented_id = host_dyn.create_texture(&tex_desc).expect("presented");
        let rtv_desc = crate::types::D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            width: 2,
            height: 2,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: crate::types::DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: crate::types::DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            ..Default::default()
        };
        let offscreen = crate::resource::new_resource(
            Arc::clone(&host_dyn),
            ResourceHandle::Texture {
                id: offscreen_id,
                format: Format::R8G8B8A8Unorm,
            },
            rtv_desc,
            crate::types::D3D12_HEAP_PROPERTIES::default(),
            0,
            MemoryClass::Device,
            0,
            &tracker,
        );
        offscreen
            .state
            .inner
            .set_tracked_texture_state(ResourceState::ShaderResource);

        *queue.state.last_drawn_rtv0.lock().unwrap() = Some(Arc::downgrade(&offscreen.state.inner));

        // Wrong frame -> skipped without setting fired flag.
        let fired = AtomicBool::new(false);
        let mut emitted = Vec::new();
        queue
            .state
            .maybe_probe_offscreen_rtv_with(&fired, 499, presented_id, |l| emitted.push(l));
        assert!(emitted.is_empty());
        assert!(!fired.load(Ordering::Acquire));

        // Same texture as presented -> skipped cleanly.
        let same_fired = AtomicBool::new(false);
        queue
            .state
            .maybe_probe_offscreen_rtv_with(&same_fired, 500, offscreen_id, |l| emitted.push(l));
        assert!(emitted.is_empty());
        assert!(same_fired.load(Ordering::Acquire));

        // Dead Weak -> skipped cleanly.
        let dead_res = crate::resource::new_resource(
            Arc::clone(&host_dyn),
            ResourceHandle::Texture {
                id: presented_id,
                format: Format::R8G8B8A8Unorm,
            },
            rtv_desc,
            crate::types::D3D12_HEAP_PROPERTIES::default(),
            0,
            MemoryClass::Device,
            0,
            &tracker,
        );
        let dead_weak = Arc::downgrade(&dead_res.state.inner);
        drop(dead_res);
        assert!(dead_weak.upgrade().is_none());
        *queue.state.last_drawn_rtv0.lock().unwrap() = Some(dead_weak);
        let dead_fired = AtomicBool::new(false);
        queue
            .state
            .maybe_probe_offscreen_rtv_with(&dead_fired, 500, offscreen_id, |l| emitted.push(l));
        assert!(emitted.is_empty());

        // Live offscreen texture at frame 500 -> emits once, uses tracked state, tears down cleanly.
        *queue.state.last_drawn_rtv0.lock().unwrap() = Some(Arc::downgrade(&offscreen.state.inner));
        queue
            .state
            .maybe_probe_offscreen_rtv_with(&fired, 500, presented_id, |l| emitted.push(l));
        assert_eq!(emitted.len(), 1);
        assert!(emitted[0].starts_with("[nyxia-d3d12] diag_rtv_readback frame=500 "));
        assert!(emitted[0].contains("dims=2x2 fmt=R8G8B8A8Unorm state=ShaderResource "));
        assert_eq!(
            *probe_host.barriers.lock().unwrap(),
            vec![
                (ResourceState::ShaderResource, ResourceState::CopySource),
                (ResourceState::CopySource, ResourceState::ShaderResource),
            ]
        );
        assert_eq!(
            probe_host.create_buf.load(Ordering::Relaxed),
            probe_host.destroy_buf.load(Ordering::Relaxed)
        );
        assert_eq!(
            probe_host.create_cmd.load(Ordering::Relaxed),
            probe_host.destroy_cmd.load(Ordering::Relaxed)
        );
        assert_eq!(
            probe_host.create_fence.load(Ordering::Relaxed),
            probe_host.destroy_fence.load(Ordering::Relaxed)
        );
        assert_eq!(probe_host.create_buf.load(Ordering::Relaxed), 1);

        // Second call at frame 500 is blocked by the one-shot flag.
        queue
            .state
            .maybe_probe_offscreen_rtv_with(&fired, 500, presented_id, |l| emitted.push(l));
        assert_eq!(emitted.len(), 1);

        // Undefined state is promoted to Common after probe.
        offscreen
            .state
            .inner
            .set_tracked_texture_state(ResourceState::Undefined);
        let undef_fired = AtomicBool::new(false);
        probe_host.barriers.lock().unwrap().clear();
        queue
            .state
            .maybe_probe_offscreen_rtv_with(&undef_fired, 500, presented_id, |l| emitted.push(l));
        assert_eq!(emitted.len(), 2);
        assert!(emitted[1].contains("state=Undefined "));
        assert_eq!(
            *probe_host.barriers.lock().unwrap(),
            vec![
                (ResourceState::Undefined, ResourceState::CopySource),
                (ResourceState::CopySource, ResourceState::Common),
            ]
        );
        assert_eq!(
            offscreen.state.inner.current_texture_state(),
            ResourceState::Common
        );
    }

    #[test]
    fn scratch_buffer_reaper_retires_nonblockingly_and_handles_resubmit_multiqueue_drop_and_b4g4r4a4()
     {
        use super::*;
        use crate::cmdlist::{BufferAddressRegistry, new_command_list};
        use crate::heap::DescriptorRegistry;
        use crate::resource::UploadTracker;
        use crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT;
        use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
        use std::collections::HashMap;
        use std::time::Duration;

        // Hold the shared milestone test lock because this test submits via
        // `queue_execute_command_lists`, which increments process-wide submission counters.
        let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());

        struct ControlledTimelineHost {
            inner: gantry_host_api::mock::MockHost,
            fence_values: Mutex<HashMap<FenceId, u64>>,
            create_fence_calls: AtomicU64,
            destroy_fence_calls: AtomicU64,
            destroyed_fences: Mutex<Vec<FenceId>>,
            destroyed_buffers: Mutex<Vec<BufferId>>,
            wait_idle_calls: AtomicU64,
            fail_wait_idle: AtomicBool,
            fail_wait_fence: AtomicBool,
            stuck_fence: AtomicBool,
            transient_timeouts_remaining: AtomicU32,
            last_submit_signals: Mutex<Vec<(FenceId, u64)>>,
        }

        impl ControlledTimelineHost {
            fn new() -> Self {
                Self {
                    inner: gantry_host_api::mock::MockHost::new(),
                    fence_values: Mutex::new(HashMap::new()),
                    create_fence_calls: AtomicU64::new(0),
                    destroy_fence_calls: AtomicU64::new(0),
                    destroyed_fences: Mutex::new(Vec::new()),
                    destroyed_buffers: Mutex::new(Vec::new()),
                    wait_idle_calls: AtomicU64::new(0),
                    fail_wait_idle: AtomicBool::new(false),
                    fail_wait_fence: AtomicBool::new(false),
                    stuck_fence: AtomicBool::new(false),
                    transient_timeouts_remaining: AtomicU32::new(0),
                    last_submit_signals: Mutex::new(Vec::new()),
                }
            }

            fn advance_all_fences_to(&self, value: u64) {
                let mut map = self.fence_values.lock().unwrap();
                for v in map.values_mut() {
                    if *v < value {
                        *v = value;
                    }
                }
            }

            fn set_fence_value(&self, id: FenceId, value: u64) {
                self.fence_values.lock().unwrap().insert(id, value);
            }

            fn last_signal(&self) -> Option<(FenceId, u64)> {
                self.last_submit_signals.lock().unwrap().last().copied()
            }
        }

        impl HostGpu for ControlledTimelineHost {
            fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
                self.inner.adapter_info()
            }
            fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
                self.inner.device_info()
            }
            fn features(&self) -> &gantry_host_api::device::Features {
                self.inner.features()
            }
            fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
                self.inner.create_buffer(desc)
            }
            fn destroy_buffer(&self, id: BufferId) {
                self.destroyed_buffers.lock().unwrap().push(id);
                self.inner.destroy_buffer(id);
            }
            fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
                self.inner.buffer_desc(id)
            }
            fn buffer_address(
                &self,
                id: BufferId,
            ) -> GpuResult<gantry_host_api::resource::GpuAddress> {
                self.inner.buffer_address(id)
            }
            fn map_buffer(
                &self,
                id: BufferId,
                offset: u64,
                size: u64,
            ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
                self.inner.map_buffer(id, offset, size)
            }
            fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
                self.inner.unmap_buffer(range);
            }
            fn create_texture(
                &self,
                desc: &gantry_host_api::resource::TextureDesc,
            ) -> GpuResult<TextureId> {
                self.inner.create_texture(desc)
            }
            fn destroy_texture(&self, id: TextureId) {
                self.inner.destroy_texture(id);
            }
            fn texture_desc(
                &self,
                id: TextureId,
            ) -> GpuResult<gantry_host_api::resource::TextureDesc> {
                self.inner.texture_desc(id)
            }
            fn create_texture_view(
                &self,
                desc: &gantry_host_api::resource::TextureViewDesc,
            ) -> GpuResult<gantry_host_api::TextureViewId> {
                self.inner.create_texture_view(desc)
            }
            fn destroy_texture_view(&self, id: gantry_host_api::TextureViewId) {
                self.inner.destroy_texture_view(id);
            }
            fn create_descriptor_heap(
                &self,
                desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
            ) -> GpuResult<gantry_host_api::DescriptorHeapId> {
                self.inner.create_descriptor_heap(desc)
            }
            fn destroy_descriptor_heap(&self, id: gantry_host_api::DescriptorHeapId) {
                self.inner.destroy_descriptor_heap(id);
            }
            fn write_descriptors(
                &self,
                heap: gantry_host_api::DescriptorHeapId,
                first: u32,
                descriptors: &[gantry_host_api::descriptor::Descriptor],
            ) -> GpuResult<()> {
                self.inner.write_descriptors(heap, first, descriptors)
            }
            fn copy_descriptors(
                &self,
                copies: &[gantry_host_api::descriptor::DescriptorCopy],
            ) -> GpuResult<()> {
                self.inner.copy_descriptors(copies)
            }
            fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
                self.inner.descriptors_written(range);
            }
            fn create_root_signature(
                &self,
                desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
            ) -> GpuResult<gantry_host_api::RootSignatureId> {
                self.inner.create_root_signature(desc)
            }
            fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
                self.inner.destroy_root_signature(id);
            }
            fn create_graphics_pipeline(
                &self,
                desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
            ) -> GpuResult<gantry_host_api::GraphicsPipelineId> {
                self.inner.create_graphics_pipeline(desc)
            }
            fn destroy_graphics_pipeline(&self, id: gantry_host_api::GraphicsPipelineId) {
                self.inner.destroy_graphics_pipeline(id);
            }
            fn create_compute_pipeline(
                &self,
                desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
            ) -> GpuResult<gantry_host_api::ComputePipelineId> {
                self.inner.create_compute_pipeline(desc)
            }
            fn destroy_compute_pipeline(&self, id: gantry_host_api::ComputePipelineId) {
                self.inner.destroy_compute_pipeline(id);
            }
            fn create_command_list(
                &self,
                kind: gantry_host_api::command::CommandListKind,
            ) -> GpuResult<CommandListId> {
                self.inner.create_command_list(kind)
            }
            fn destroy_command_list(&self, list: CommandListId) {
                self.inner.destroy_command_list(list);
            }
            fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
                self.inner.begin_command_list(list)
            }
            fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
                self.inner.end_command_list(list)
            }
            fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
                self.inner.reset_command_list(list)
            }
            fn barriers(
                &self,
                list: CommandListId,
                barriers: &[gantry_host_api::command::Barrier],
            ) -> GpuResult<()> {
                self.inner.barriers(list, barriers)
            }
            fn copy_buffer(
                &self,
                list: CommandListId,
                copy: &gantry_host_api::command::BufferCopy,
            ) -> GpuResult<()> {
                self.inner.copy_buffer(list, copy)
            }
            fn copy_texture(
                &self,
                list: CommandListId,
                copy: &gantry_host_api::command::TextureCopy,
            ) -> GpuResult<()> {
                self.inner.copy_texture(list, copy)
            }
            fn copy_buffer_to_texture(
                &self,
                list: CommandListId,
                copy: &gantry_host_api::command::BufferTextureCopy,
            ) -> GpuResult<()> {
                self.inner.copy_buffer_to_texture(list, copy)
            }
            fn copy_texture_to_buffer(
                &self,
                list: CommandListId,
                copy: &gantry_host_api::command::BufferTextureCopy,
            ) -> GpuResult<()> {
                self.inner.copy_texture_to_buffer(list, copy)
            }
            fn clear_render_target(
                &self,
                list: CommandListId,
                view: gantry_host_api::TextureViewId,
                color: [f32; 4],
            ) -> GpuResult<()> {
                self.inner.clear_render_target(list, view, color)
            }
            fn clear_depth_stencil(
                &self,
                list: CommandListId,
                view: gantry_host_api::TextureViewId,
                depth: f32,
                stencil: u8,
            ) -> GpuResult<()> {
                self.inner.clear_depth_stencil(list, view, depth, stencil)
            }
            fn begin_render_pass(
                &self,
                list: CommandListId,
                desc: &gantry_host_api::command::RenderPassDesc<'_>,
            ) -> GpuResult<()> {
                self.inner.begin_render_pass(list, desc)
            }
            fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
                self.inner.end_render_pass(list)
            }
            fn set_viewports(
                &self,
                list: CommandListId,
                vps: &[gantry_host_api::command::Viewport],
            ) -> GpuResult<()> {
                self.inner.set_viewports(list, vps)
            }
            fn set_scissors(
                &self,
                list: CommandListId,
                scs: &[gantry_host_api::command::ScissorRect],
            ) -> GpuResult<()> {
                self.inner.set_scissors(list, scs)
            }
            fn bind_graphics_pipeline(
                &self,
                list: CommandListId,
                p: gantry_host_api::GraphicsPipelineId,
            ) -> GpuResult<()> {
                self.inner.bind_graphics_pipeline(list, p)
            }
            fn bind_compute_pipeline(
                &self,
                list: CommandListId,
                p: gantry_host_api::ComputePipelineId,
            ) -> GpuResult<()> {
                self.inner.bind_compute_pipeline(list, p)
            }
            fn set_root_constants(
                &self,
                list: CommandListId,
                constants: gantry_host_api::command::RootConstants<'_>,
            ) -> GpuResult<()> {
                self.inner.set_root_constants(list, constants)
            }
            fn set_root_descriptor(
                &self,
                list: CommandListId,
                descriptor: gantry_host_api::command::RootDescriptor,
            ) -> GpuResult<()> {
                self.inner.set_root_descriptor(list, descriptor)
            }
            fn set_descriptor_table(
                &self,
                list: CommandListId,
                table: gantry_host_api::command::DescriptorTable<'_>,
            ) -> GpuResult<()> {
                self.inner.set_descriptor_table(list, table)
            }
            fn set_vertex_buffers(
                &self,
                list: CommandListId,
                first: u32,
                views: &[gantry_host_api::command::VertexBufferView],
            ) -> GpuResult<()> {
                self.inner.set_vertex_buffers(list, first, views)
            }
            fn set_index_buffer(
                &self,
                list: CommandListId,
                view: gantry_host_api::command::IndexBufferView,
            ) -> GpuResult<()> {
                self.inner.set_index_buffer(list, view)
            }
            fn draw(
                &self,
                list: CommandListId,
                args: gantry_host_api::command::DrawArgs,
            ) -> GpuResult<()> {
                self.inner.draw(list, args)
            }
            fn draw_indexed(
                &self,
                list: CommandListId,
                args: gantry_host_api::command::DrawIndexedArgs,
            ) -> GpuResult<()> {
                self.inner.draw_indexed(list, args)
            }
            fn dispatch(
                &self,
                list: CommandListId,
                args: gantry_host_api::command::DispatchArgs,
            ) -> GpuResult<()> {
                self.inner.dispatch(list, args)
            }
            fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
                self.create_fence_calls.fetch_add(1, Ordering::Relaxed);
                let id = self.inner.create_fence(initial)?;
                self.fence_values.lock().unwrap().insert(id, initial);
                Ok(id)
            }
            fn destroy_fence(&self, id: FenceId) {
                self.destroy_fence_calls.fetch_add(1, Ordering::Relaxed);
                self.destroyed_fences.lock().unwrap().push(id);
                self.fence_values.lock().unwrap().remove(&id);
                self.inner.destroy_fence(id);
            }
            fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
                if self.fail_wait_fence.load(Ordering::Acquire) {
                    return Err(GpuError::DeviceLost);
                }
                Ok(*self.fence_values.lock().unwrap().get(&id).unwrap_or(&0))
            }
            fn wait_fence(
                &self,
                id: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
                if self.fail_wait_fence.load(Ordering::Acquire) {
                    return Err(GpuError::DeviceLost);
                }
                let mut prev_timeouts = self.transient_timeouts_remaining.load(Ordering::Acquire);
                while prev_timeouts > 0 {
                    match self.transient_timeouts_remaining.compare_exchange_weak(
                        prev_timeouts,
                        prev_timeouts - 1,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => {
                            if let Some(ns) = timeout_ns {
                                std::thread::sleep(Duration::from_nanos(ns));
                            }
                            return Err(GpuError::Timeout);
                        }
                        Err(next) => prev_timeouts = next,
                    }
                }
                let cur = *self.fence_values.lock().unwrap().get(&id).unwrap_or(&0);
                if cur >= value {
                    return Ok(());
                }
                if self.stuck_fence.load(Ordering::Acquire) || timeout_ns.is_some() {
                    if let Some(ns) = timeout_ns {
                        std::thread::sleep(Duration::from_nanos(ns));
                    }
                    return Err(GpuError::Timeout);
                }
                Err(GpuError::Timeout)
            }
            fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
                if let Some(sig) = desc.signal {
                    self.last_submit_signals
                        .lock()
                        .unwrap()
                        .push((sig.fence, sig.value));
                }
                self.inner.submit(desc)
            }
            fn wait_idle(&self) -> GpuResult<()> {
                self.wait_idle_calls.fetch_add(1, Ordering::Relaxed);
                if self.fail_wait_idle.load(Ordering::Acquire) {
                    return Err(GpuError::DeviceLost);
                }
                Ok(())
            }
            fn create_swapchain(
                &self,
                desc: &gantry_host_api::swapchain::SwapchainDesc,
            ) -> GpuResult<gantry_host_api::SwapchainId> {
                self.inner.create_swapchain(desc)
            }
            fn destroy_swapchain(&self, id: gantry_host_api::SwapchainId) {
                self.inner.destroy_swapchain(id);
            }
            fn swapchain_info(
                &self,
                id: gantry_host_api::SwapchainId,
            ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
                self.inner.swapchain_info(id)
            }
            fn resize_swapchain(
                &self,
                id: gantry_host_api::SwapchainId,
                width: u32,
                height: u32,
            ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
                self.inner.resize_swapchain(id, width, height)
            }
            fn acquire_next_image(
                &self,
                id: gantry_host_api::SwapchainId,
                timeout_ns: Option<u64>,
            ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
                self.inner.acquire_next_image(id, timeout_ns)
            }
            fn present(
                &self,
                id: gantry_host_api::SwapchainId,
                image: gantry_host_api::swapchain::AcquiredImage,
            ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
                self.inner.present(id, image)
            }
        }

        let make_buf = |h: &Arc<dyn HostGpu>| {
            h.create_buffer(
                &BufferDesc::new(
                    16,
                    BufferUsage {
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Readback),
            )
            .unwrap()
        };
        let make_cl = |h: &Arc<dyn HostGpu>| {
            new_command_list(
                Arc::clone(h),
                Arc::new(DescriptorRegistry::new()),
                Arc::new(BufferAddressRegistry::default()),
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                std::ptr::null_mut(),
            )
            .unwrap()
        };

        // 1. Single submit + Reset while in flight -> 0 wait_idle, kept alive until ticket
        // completes, destroyed on subsequent plain submit.
        {
            let h_impl = Arc::new(ControlledTimelineHost::new());
            let host: Arc<dyn HostGpu> = h_impl.clone();
            let queue = new_command_queue_for_origin(
                Arc::clone(&host),
                Arc::new(UploadTracker::default()),
                D3D12_COMMAND_QUEUE_DESC::default(),
                DeviceOrigin::Windows,
            );
            let cl = make_cl(&host);
            let plain_cl = make_cl(&host);
            let buf = make_buf(&host);
            cl.state.push_scratch_buffer_for_test(buf);
            assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
            let lists = [cl.as_void_ptr()];
            unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
            assert_eq!(h_impl.create_fence_calls.load(Ordering::Relaxed), 1);
            assert_eq!(h_impl.last_signal().unwrap().1, 1);

            // Reset while fence is still 0: zero wait_idle, buffer stays alive.
            assert_eq!(
                unsafe {
                    ((*cl.vtbl).reset)(cl.as_void_ptr(), std::ptr::null_mut(), std::ptr::null_mut())
                },
                S_OK
            );
            assert_eq!(h_impl.wait_idle_calls.load(Ordering::Relaxed), 0);
            assert!(h_impl.destroyed_buffers.lock().unwrap().is_empty());

            // Advance fence to 1 and submit a plain command list -> reaps buf non-blockingly.
            h_impl.advance_all_fences_to(1);
            assert_eq!(
                unsafe { ((*plain_cl.vtbl).close)(plain_cl.as_void_ptr()) },
                S_OK
            );
            let plain_lists = [plain_cl.as_void_ptr()];
            unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, plain_lists.as_ptr()) };
            assert_eq!(h_impl.wait_idle_calls.load(Ordering::Relaxed), 0);
            assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![buf]);

            drop(cl);
            drop(plain_cl);
            drop(queue);
            assert_eq!(h_impl.destroy_fence_calls.load(Ordering::Relaxed), 1);
        }

        // 2. Resubmission advances ticket to latest submission (kept alive past ticket 1,
        // destroyed only once ticket 2 completes).
        {
            let h_impl = Arc::new(ControlledTimelineHost::new());
            let host: Arc<dyn HostGpu> = h_impl.clone();
            let queue = new_command_queue_for_origin(
                Arc::clone(&host),
                Arc::new(UploadTracker::default()),
                D3D12_COMMAND_QUEUE_DESC::default(),
                DeviceOrigin::Windows,
            );
            let cl = make_cl(&host);
            let plain_cl = make_cl(&host);
            let buf = make_buf(&host);
            cl.state.push_scratch_buffer_for_test(buf);
            assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
            let lists = [cl.as_void_ptr()];
            unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
            unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
            assert_eq!(h_impl.create_fence_calls.load(Ordering::Relaxed), 1);
            assert_eq!(h_impl.last_signal().unwrap().1, 2);

            assert_eq!(
                unsafe {
                    ((*cl.vtbl).reset)(cl.as_void_ptr(), std::ptr::null_mut(), std::ptr::null_mut())
                },
                S_OK
            );
            assert_eq!(h_impl.wait_idle_calls.load(Ordering::Relaxed), 0);

            h_impl.advance_all_fences_to(1);
            assert_eq!(
                unsafe { ((*plain_cl.vtbl).close)(plain_cl.as_void_ptr()) },
                S_OK
            );
            let plain_lists = [plain_cl.as_void_ptr()];
            unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, plain_lists.as_ptr()) };
            assert!(
                h_impl.destroyed_buffers.lock().unwrap().is_empty(),
                "buffer must remain alive until latest ticket (2) completes"
            );

            h_impl.advance_all_fences_to(2);
            unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, plain_lists.as_ptr()) };
            assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![buf]);
            drop(cl);
            drop(plain_cl);
            drop(queue);
        }

        // 3. Queue drop before command list drop: late Reset/Drop destroys buffer without
        // touching the already-destroyed fence.
        {
            let h_impl = Arc::new(ControlledTimelineHost::new());
            let host: Arc<dyn HostGpu> = h_impl.clone();
            let queue = new_command_queue_for_origin(
                Arc::clone(&host),
                Arc::new(UploadTracker::default()),
                D3D12_COMMAND_QUEUE_DESC::default(),
                DeviceOrigin::Windows,
            );
            let cl = make_cl(&host);
            let buf = make_buf(&host);
            cl.state.push_scratch_buffer_for_test(buf);
            assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
            let lists = [cl.as_void_ptr()];
            unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
            h_impl.advance_all_fences_to(1);
            drop(queue);
            assert_eq!(h_impl.destroy_fence_calls.load(Ordering::Relaxed), 1);
            assert!(h_impl.destroyed_buffers.lock().unwrap().is_empty());

            drop(cl);
            assert_eq!(h_impl.wait_idle_calls.load(Ordering::Relaxed), 0);
            assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![buf]);
            assert_eq!(h_impl.destroy_fence_calls.load(Ordering::Relaxed), 1);
        }

        // 4. Multi-queue resubmission waits on earlier queue fence (0 wait_idle) and retires on
        // the last queue's reaper.
        {
            let h_impl = Arc::new(ControlledTimelineHost::new());
            let host: Arc<dyn HostGpu> = h_impl.clone();
            let q1 = new_command_queue_for_origin(
                Arc::clone(&host),
                Arc::new(UploadTracker::default()),
                D3D12_COMMAND_QUEUE_DESC::default(),
                DeviceOrigin::Windows,
            );
            let q2 = new_command_queue_for_origin(
                Arc::clone(&host),
                Arc::new(UploadTracker::default()),
                D3D12_COMMAND_QUEUE_DESC::default(),
                DeviceOrigin::Windows,
            );
            let cl = make_cl(&host);
            let buf = make_buf(&host);
            cl.state.push_scratch_buffer_for_test(buf);
            assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
            let lists = [cl.as_void_ptr()];
            unsafe { queue_execute_command_lists(q1.as_void_ptr(), 1, lists.as_ptr()) };
            let (f1, t1) = h_impl.last_signal().unwrap();
            unsafe { queue_execute_command_lists(q2.as_void_ptr(), 1, lists.as_ptr()) };
            let (f2, t2) = h_impl.last_signal().unwrap();
            assert_ne!(f1, f2);
            h_impl.set_fence_value(f1, t1);
            assert_eq!(
                unsafe {
                    ((*cl.vtbl).reset)(cl.as_void_ptr(), std::ptr::null_mut(), std::ptr::null_mut())
                },
                S_OK
            );
            assert_eq!(h_impl.wait_idle_calls.load(Ordering::Relaxed), 0);
            assert!(h_impl.destroyed_buffers.lock().unwrap().is_empty());
            h_impl.set_fence_value(f2, t2);
            drop(cl);
            drop(q2);
            assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![buf]);
            drop(q1);
        }

        // 5. CommandQueueState::drop drains and destroys retired buffers on clean completion,
        // and leaves both fence and buffers alive on DeviceLost or stuck fence.
        {
            let h_impl = Arc::new(ControlledTimelineHost::new());
            let host: Arc<dyn HostGpu> = h_impl.clone();
            let queue = new_command_queue_for_origin(
                Arc::clone(&host),
                Arc::new(UploadTracker::default()),
                D3D12_COMMAND_QUEUE_DESC::default(),
                DeviceOrigin::Windows,
            );
            let cl = make_cl(&host);
            let buf = make_buf(&host);
            cl.state.push_scratch_buffer_for_test(buf);
            assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
            let lists = [cl.as_void_ptr()];
            unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
            drop(cl);
            assert!(h_impl.destroyed_buffers.lock().unwrap().is_empty());
            h_impl.advance_all_fences_to(1);
            drop(queue);
            assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![buf]);
            assert_eq!(h_impl.destroy_fence_calls.load(Ordering::Relaxed), 1);
        }
        {
            // Transient slowness (>1 single 50ms poll) retries on Timeout and still drains cleanly.
            let h_impl = Arc::new(ControlledTimelineHost::new());
            h_impl
                .transient_timeouts_remaining
                .store(3, Ordering::Release);
            let host: Arc<dyn HostGpu> = h_impl.clone();
            let queue = new_command_queue_for_origin(
                Arc::clone(&host),
                Arc::new(UploadTracker::default()),
                D3D12_COMMAND_QUEUE_DESC::default(),
                DeviceOrigin::Windows,
            );
            let cl = make_cl(&host);
            let buf = make_buf(&host);
            cl.state.push_scratch_buffer_for_test(buf);
            assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
            let lists = [cl.as_void_ptr()];
            unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
            drop(cl);
            h_impl.advance_all_fences_to(1);
            drop(queue);
            assert_eq!(
                h_impl.transient_timeouts_remaining.load(Ordering::Acquire),
                0
            );
            assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![buf]);
            assert_eq!(h_impl.destroy_fence_calls.load(Ordering::Relaxed), 1);
        }
        {
            let h_impl = Arc::new(ControlledTimelineHost::new());
            h_impl.stuck_fence.store(true, Ordering::Release);
            let host: Arc<dyn HostGpu> = h_impl.clone();
            let queue = new_command_queue_for_origin(
                Arc::clone(&host),
                Arc::new(UploadTracker::default()),
                D3D12_COMMAND_QUEUE_DESC::default(),
                DeviceOrigin::Windows,
            );
            let cl = make_cl(&host);
            let buf = make_buf(&host);
            cl.state.push_scratch_buffer_for_test(buf);
            assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
            let lists = [cl.as_void_ptr()];
            unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
            drop(cl);
            let t0 = Instant::now();
            drop(queue);
            assert!(t0.elapsed() >= COMPLETION_DROP_TIMEOUT - Duration::from_millis(200));
            assert!(t0.elapsed() < COMPLETION_DROP_TIMEOUT + Duration::from_secs(2));
            assert!(h_impl.destroyed_buffers.lock().unwrap().is_empty());
            assert_eq!(h_impl.destroy_fence_calls.load(Ordering::Relaxed), 0);
        }
        {
            let h_impl = Arc::new(ControlledTimelineHost::new());
            let host: Arc<dyn HostGpu> = h_impl.clone();
            let queue = new_command_queue_for_origin(
                Arc::clone(&host),
                Arc::new(UploadTracker::default()),
                D3D12_COMMAND_QUEUE_DESC::default(),
                DeviceOrigin::Windows,
            );
            let cl = make_cl(&host);
            let buf = make_buf(&host);
            cl.state.push_scratch_buffer_for_test(buf);
            assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
            let lists = [cl.as_void_ptr()];
            unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
            drop(cl);
            h_impl.fail_wait_fence.store(true, Ordering::Release);
            drop(queue);
            assert!(h_impl.destroyed_buffers.lock().unwrap().is_empty());
            assert_eq!(h_impl.destroy_fence_calls.load(Ordering::Relaxed), 0);
        }

        // 6. Never-submitted Drop destroys immediately with 0 wait_idle; raw-submit fallback
        // calls wait_idle and leaves buffers alive if wait_idle fails.
        {
            let h_impl = Arc::new(ControlledTimelineHost::new());
            let host: Arc<dyn HostGpu> = h_impl.clone();
            let cl = make_cl(&host);
            let buf = make_buf(&host);
            cl.state.push_scratch_buffer_for_test(buf);
            assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
            drop(cl);
            assert_eq!(h_impl.wait_idle_calls.load(Ordering::Relaxed), 0);
            assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![buf]);

            let cl2 = make_cl(&host);
            let buf2 = make_buf(&host);
            cl2.state.push_scratch_buffer_for_test(buf2);
            cl2.state.mark_submitted();
            h_impl.fail_wait_idle.store(true, Ordering::Release);
            assert_eq!(
                unsafe {
                    ((*cl2.vtbl).reset)(
                        cl2.as_void_ptr(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    )
                },
                E_FAIL
            );
            assert_eq!(h_impl.wait_idle_calls.load(Ordering::Relaxed), 1);
            assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![buf]);
            drop(cl2);
            assert_eq!(h_impl.wait_idle_calls.load(Ordering::Relaxed), 2);
            assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![buf]);
        }

        // 7. B4G4R4A4 readback staging buffer is repacked before destruction when reaped.
        {
            use crate::resource::new_resource;
            use crate::types::{D3D12_HEAP_PROPERTIES, D3D12_RESOURCE_DESC};

            let h_impl = Arc::new(ControlledTimelineHost::new());
            let host: Arc<dyn HostGpu> = h_impl.clone();
            let tracker = Arc::new(UploadTracker::default());
            let queue = new_command_queue_for_origin(
                Arc::clone(&host),
                Arc::clone(&tracker),
                D3D12_COMMAND_QUEUE_DESC::default(),
                DeviceOrigin::Windows,
            );
            let cl = make_cl(&host);
            let staging = make_buf(&host);
            let dst = make_buf(&host);
            let dst_res = new_resource(
                Arc::clone(&host),
                ResourceHandle::Buffer(dst),
                D3D12_RESOURCE_DESC {
                    width: 16,
                    height: 1,
                    depth_or_array_size: 1,
                    mip_levels: 1,
                    ..D3D12_RESOURCE_DESC::default()
                },
                D3D12_HEAP_PROPERTIES::default(),
                0,
                MemoryClass::Readback,
                0,
                &tracker,
            );
            {
                let mut m = host.map_buffer(staging, 0, 8).unwrap();
                // Two BGRA8 texels: opaque red and opaque blue.
                m.write(0, &[0x00, 0x00, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0xFF])
                    .unwrap();
                host.unmap_buffer(m);
            }
            cl.state.push_scratch_buffer_for_test(staging);
            cl.state.push_b4g4r4a4_readback_for_test(
                staging,
                Arc::clone(&dst_res.state.inner),
                dst,
                2,
                1,
            );
            assert_eq!(unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) }, S_OK);
            let lists = [cl.as_void_ptr()];
            unsafe { queue_execute_command_lists(queue.as_void_ptr(), 1, lists.as_ptr()) };
            drop(cl);
            assert!(h_impl.destroyed_buffers.lock().unwrap().is_empty());

            h_impl.advance_all_fences_to(1);
            drop(queue);
            assert_eq!(*h_impl.destroyed_buffers.lock().unwrap(), vec![staging]);
            let mut out = [0u8; 4];
            let mut m = host.map_buffer(dst, 0, 4).unwrap();
            m.read(0, &mut out).unwrap();
            host.unmap_buffer(m);
            assert_eq!(out, [0x00, 0xFF, 0x0F, 0xF0]);
            drop(dst_res);
        }
    }
}
