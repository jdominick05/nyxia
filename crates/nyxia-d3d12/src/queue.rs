//! `ID3D12CommandQueue` COM object for command submission and timeline fence sync.
//!
//! [`ID3D12CommandQueueVtbl`] mirrors the canonical 19-slot public `ID3D12CommandQueue`
//! prefix (slots `0..=18`) from the public Windows SDK `um/d3d12.h` header, followed by a
//! bounded, nyxia-owned 32-slot Xbox queue-extension discovery tail (slots `19..=50`,
//! mirroring [`crate::xbox_device`]). No official Xbox method name or slot mapping is claimed
//! for the discovery tail; see [`XBOX_QUEUE_EXT_BASE_SLOT`].

use std::ffi::c_void;
use std::mem::align_of;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use gantry_host_api::HostGpu;
use gantry_host_api::command::SubmitDesc;

use crate::cmdlist::ID3D12GraphicsCommandList;
use crate::com::{
    ComImpl, ComObject, ComPtr, E_FAIL, E_INVALIDARG, E_NOTIMPL, GUID, HRESULT,
    IID_ID3D12COMMAND_QUEUE, IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE,
    IUnknownVtbl, S_OK, unknown_vtbl,
};
use crate::fence::ID3D12Fence;
use crate::resource::UploadTracker;
use crate::types::D3D12_COMMAND_QUEUE_DESC;

/// Number of canonical public `ID3D12CommandQueue` vtable slots (`0..=18`).
pub const PUBLIC_QUEUE_SLOT_COUNT: u32 = 19;

/// First vtable slot index of the nyxia-owned Xbox queue discovery region (byte offset 152).
pub const XBOX_QUEUE_EXT_BASE_SLOT: u32 = 19;

/// Number of distinct traced discovery slots (slots `19..=50`, byte offsets `152..408`).
pub const XBOX_QUEUE_EXT_SLOT_COUNT: usize = 32;

/// Synthetic GPU/CPU timestamp clock frequency in ticks per second (1 GHz virtual clock).
pub const QUEUE_TIMESTAMP_FREQUENCY_HZ: u64 = 1_000_000_000;

/// Win64 ABI signature shared by every Xbox queue discovery slot stub.
///
/// Only the raw argument register values `this`, `arg1`, `arg2`, and `arg3` are observed;
/// they are never dereferenced.
pub type XboxQueueExtensionFn = unsafe extern "win64" fn(*mut c_void, usize, usize, usize) -> i32;

/// Trailing nyxia-owned Xbox queue discovery vtable region (32 distinct function pointers).
///
/// Appended after the 19 public `ID3D12CommandQueue` slots in [`ID3D12CommandQueueVtbl`];
/// byte offset 152, size 256 bytes. Every slot is a distinct traced `E_NOTIMPL` stub; no
/// official Xbox method name or slot mapping is asserted.
#[repr(C)]
pub struct ID3D12CommandQueueXboxDiscoveryVtbl {
    /// Distinct traced `E_NOTIMPL` stubs for slots `19..=50`, offset by
    /// [`XBOX_QUEUE_EXT_BASE_SLOT`].
    pub slots: [XboxQueueExtensionFn; XBOX_QUEUE_EXT_SLOT_COUNT],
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
    /// `ID3D12CommandQueue::GetTimestampFrequency` (slot 16).
    pub get_timestamp_frequency: unsafe extern "win64" fn(*mut c_void, *mut u64) -> HRESULT,
    /// `ID3D12CommandQueue::GetClockCalibration` (slot 17).
    pub get_clock_calibration: unsafe extern "win64" fn(*mut c_void, *mut u64, *mut u64) -> HRESULT,
    /// `ID3D12CommandQueue::GetDesc` (slot 18).
    pub get_desc: unsafe extern "win64" fn(*mut c_void) -> D3D12_COMMAND_QUEUE_DESC,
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
    get_timestamp_frequency: queue_get_timestamp_frequency,
    get_clock_calibration: queue_get_clock_calibration,
    get_desc: queue_get_desc,
    xbox_discovery: discovery_vtbl(),
};

/// Create a new `ID3D12CommandQueue` COM object.
pub fn new_command_queue(
    host: Arc<dyn HostGpu>,
    upload_tracker: Arc<UploadTracker>,
    desc: D3D12_COMMAND_QUEUE_DESC,
) -> ComPtr<ID3D12CommandQueue> {
    ComObject::new(
        &QUEUE_VTBL,
        CommandQueueState {
            host,
            upload_tracker,
            desc,
        },
    )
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
queue_xbox_discovery_stub!(queue_xbox_ext_slot_13, 13);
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

/// Build the nyxia-owned discovery vtable for slots `19..=50`.
///
/// Every slot points at a distinct traced `E_NOTIMPL` stub; the value initializes the trailing
/// `xbox_discovery` field of the static [`ID3D12CommandQueueVtbl`].
#[must_use]
pub const fn discovery_vtbl() -> ID3D12CommandQueueXboxDiscoveryVtbl {
    ID3D12CommandQueueXboxDiscoveryVtbl {
        slots: [
            queue_xbox_ext_slot_00,
            queue_xbox_ext_slot_01,
            queue_xbox_ext_slot_02,
            queue_xbox_ext_slot_03,
            queue_xbox_ext_slot_04,
            queue_xbox_ext_slot_05,
            queue_xbox_ext_slot_06,
            queue_xbox_ext_slot_07,
            queue_xbox_ext_slot_08,
            queue_xbox_ext_slot_09,
            queue_xbox_ext_slot_10,
            queue_xbox_ext_slot_11,
            queue_xbox_ext_slot_12,
            queue_xbox_ext_slot_13,
            queue_xbox_ext_slot_14,
            queue_xbox_ext_slot_15,
            queue_xbox_ext_slot_16,
            queue_xbox_ext_slot_17,
            queue_xbox_ext_slot_18,
            queue_xbox_ext_slot_19,
            queue_xbox_ext_slot_20,
            queue_xbox_ext_slot_21,
            queue_xbox_ext_slot_22,
            queue_xbox_ext_slot_23,
            queue_xbox_ext_slot_24,
            queue_xbox_ext_slot_25,
            queue_xbox_ext_slot_26,
            queue_xbox_ext_slot_27,
            queue_xbox_ext_slot_28,
            queue_xbox_ext_slot_29,
            queue_xbox_ext_slot_30,
            queue_xbox_ext_slot_31,
        ],
    }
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
    if obj.state.upload_tracker.flush_all_mapped().is_err() {
        return;
    }
    // SAFETY: Caller passes `num_command_lists` valid `ID3D12GraphicsCommandList` pointers.
    let slice = unsafe { std::slice::from_raw_parts(command_lists, num_command_lists as usize) };
    let mut ids = Vec::new();
    for &ptr in slice {
        // SAFETY: Valid `ID3D12GraphicsCommandList` pointer.
        let Some(cl) = (unsafe { ID3D12GraphicsCommandList::from_raw(ptr) }) else {
            return;
        };
        let Some(segs) = cl.state.collect_closed_segments() else {
            return;
        };
        ids.extend(segs);
    }
    if !ids.is_empty() {
        let _ = obj.state.host.submit(&SubmitDesc::new(&ids));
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
    let Ok(cmd) = obj
        .state
        .host
        .create_command_list(gantry_host_api::command::CommandListKind::Copy)
    else {
        return E_FAIL;
    };
    let res = (|| {
        obj.state.host.begin_command_list(cmd)?;
        obj.state.host.end_command_list(cmd)?;
        obj.state
            .host
            .submit(&SubmitDesc::new(&[cmd]).signalling(fence.state.id, value))
    })();
    obj.state.host.destroy_command_list(cmd);
    match res {
        Ok(()) => S_OK,
        Err(_) => {
            // Fallback: if value <= already scheduled, advance CPU mark only if needed.
            fence.state.cpu_value.fetch_max(value, Ordering::AcqRel);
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
    let Ok(cmd) = obj
        .state
        .host
        .create_command_list(gantry_host_api::command::CommandListKind::Copy)
    else {
        return E_FAIL;
    };
    let res = (|| {
        obj.state.host.begin_command_list(cmd)?;
        obj.state.host.end_command_list(cmd)?;
        obj.state
            .host
            .submit(&SubmitDesc::new(&[cmd]).waiting_on(fence.state.id, value))
    })();
    obj.state.host.destroy_command_list(cmd);
    if res.is_ok() { S_OK } else { E_FAIL }
}

unsafe extern "win64" fn queue_get_desc(this: *mut c_void) -> D3D12_COMMAND_QUEUE_DESC {
    // SAFETY: Valid `ID3D12CommandQueue` pointer.
    let Some(obj) = (unsafe { ID3D12CommandQueue::from_raw(this) }) else {
        return D3D12_COMMAND_QUEUE_DESC::default();
    };
    obj.state.desc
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

#[cfg(test)]
mod tests {
    use super::{
        XBOX_QUEUE_EXT_BASE_SLOT, XBOX_QUEUE_EXT_SLOT_COUNT, ext_slot_index, format_ext_slot_trace,
        mark_first_hit,
    };
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU64, Ordering};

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
}
