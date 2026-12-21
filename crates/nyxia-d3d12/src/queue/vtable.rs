//! `ID3D12CommandQueue` COM vtable layouts, static tables, discovery tail, and stub slots.

use std::ffi::c_void;
use std::mem::align_of;

use crate::com::{E_INVALIDARG, E_NOTIMPL, GUID, HRESULT, IUnknownVtbl, S_OK, unknown_vtbl};
use crate::types::D3D12_COMMAND_QUEUE_DESC;

use super::diag::trace_queue_ext_slot;
use super::present::xbox_queue_present_x;
use super::submit::{
    queue_execute_command_lists, queue_get_clock_calibration, queue_get_desc,
    queue_get_timestamp_frequency, queue_signal, queue_wait, xbox_queue_execute_command_lists_x,
    xbox_queue_resume_x, xbox_queue_suspend_x,
};
use super::vm_map::xbox_queue_update_page_mappings_x;
use super::{
    CommandQueueState, D3D12XboxPageMappingRegion,
    XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_DISCOVERY_INDEX, XBOX_QUEUE_EXT_SLOT_COUNT,
    XBOX_QUEUE_GET_CLOCK_CALIBRATION_DISCOVERY_INDEX, XBOX_QUEUE_GET_DESC_DISCOVERY_INDEX,
    XBOX_QUEUE_RESUME_X_DISCOVERY_INDEX, XBOX_QUEUE_SUSPEND_X_DISCOVERY_INDEX,
    XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX,
};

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

/// Win64 ABI signature for Xbox `ID3D12CommandQueue` slot `31` (`+0xF8`).
///
/// Parameters 5 and 6 (`backing_page_count`, `flags`) spill onto the stack on Win64;
/// never bind this slot using the 4-argument [`XboxQueueExtensionFn`] signature.
pub type XboxQueueUpdatePageMappingsXFn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        u32,
        *const D3D12XboxPageMappingRegion,
        u64,
        u32,
        u32,
    ) -> HRESULT
);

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
    /// Xbox-origin slot `31` (`+0xF8`): virtual-memory page mapping updates (6 Win64 args).
    pub update_page_mappings_x: XboxQueueUpdatePageMappingsXFn,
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
/// `19` (`GetClockCalibration`), `20` (`GetDesc`), `23` (`SuspendX`), `24` (`ResumeX`), `31`
/// (virtual-memory page mappings), `32` (`PresentX`), and `35` (`ExecuteCommandListsX`) are bound
/// and the remaining slots are distinct traced `E_NOTIMPL` stubs.
#[repr(C)]
pub struct ID3D12CommandQueueXboxDiscoveryVtbl {
    /// Discovery-tail entries for slots `19..=50`, offset by [`super::XBOX_QUEUE_EXT_BASE_SLOT`].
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

pub(super) static QUEUE_VTBL: ID3D12CommandQueueVtbl = ID3D12CommandQueueVtbl {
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

pub(super) static QUEUE_VTBL_XBOX: ID3D12CommandQueueVtbl = ID3D12CommandQueueVtbl {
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
/// slot `24` (`ResumeX`), slot `31` (virtual-memory page mappings), slot `32` (`PresentX`), and
/// slot `35` (`ExecuteCommandListsX`); every other slot remains a distinct traced `E_NOTIMPL` stub.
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
    vtbl.slots[XBOX_QUEUE_UPDATE_PAGE_MAPPINGS_X_DISCOVERY_INDEX] = XboxQueueDiscoverySlot {
        update_page_mappings_x: xbox_queue_update_page_mappings_x,
    };
    vtbl.slots[XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_DISCOVERY_INDEX] = XboxQueueDiscoverySlot {
        execute_command_lists_x: xbox_queue_execute_command_lists_x,
    };
    vtbl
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
