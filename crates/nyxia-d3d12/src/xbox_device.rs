//! Bounded, nyxia-owned Xbox device discovery vtable region (slots 80..=143).
//!
//! The public Windows SDK `um/d3d12.h` fixes the 80-slot `ID3D12Device11` vtable (slots 0..=79)
//! but does not publish 0-based vtable slot numbers for Xbox X-suffixed device methods. Public
//! Microsoft documentation and official samples establish names and call shapes only:
//! `SetFrameIntervalX`, `ScheduleFrameEventX`, `WaitFrameEventX`, `GetFrameStatisticsX`,
//! `GetDebugFlagsX`, `SetDebugFlagsX`, `SetDebugErrorFilterX`, `SetDriverHintX`,
//! `CreatePlacedResourceX`, `CreateCommandQueueX`, `CreateCommandListX`, `PresentX` (queue
//! interface), and `SetDebugCallbackX`.
//!
//! This module therefore does **not** invent or assert an official Xbox slot mapping. Instead it
//! provides a 64-slot nyxia-owned fail-safe discovery region that immediately follows the public
//! prefix. Unbound slots use distinct `extern "win64"` stubs that trace the first hit and return
//! `E_NOTIMPL` without dereferencing `this` or any argument word. Observed slots are bound only
//! in [`discovery_vtbl_xbox`] (Xbox-origin devices); the generic [`discovery_vtbl`] used for
//! Windows-origin devices keeps every slot as a distinct traced `E_NOTIMPL` stub.

use std::ffi::c_void;

use crate::com::E_NOTIMPL;
use crate::trace::trace_xbox_ext_slot;
use crate::types::{
    D3D12_RESOURCE_ALLOCATION_INFO, D3D12_RESOURCE_ALLOCATION_INFO1, D3D12_RESOURCE_DESC,
};

/// First vtable slot index of the nyxia-owned Xbox device discovery region.
pub const XBOX_DEVICE_EXT_BASE_SLOT: u32 = 80;

/// Number of distinct traced discovery slots (slots `80..=143`).
pub const XBOX_DEVICE_EXT_SLOT_COUNT: usize = 64;

/// Win64 ABI signature shared by every Xbox discovery slot stub and real handler.
///
/// The widened 11-word shape covers `this` (`rcx`) plus three argument registers (`rdx`, `r8`,
/// `r9`) and seven 8-byte stack slots (`[rsp+0x28]` through `[rsp+0x58]`), matching the public
/// 10-parameter `ID3D12Device10::CreateCommittedResource3` ABI used by observed slot 127.
/// Generic stubs trace only the first three argument registers and ignore trailing words;
/// slot 133 consumes the first three stack words and ignores its four trailing words. Values
/// are never dereferenced by stubs or trace formatting.
pub type XboxDeviceExtensionFn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ) -> i32
);

/// Win64 ABI signature for Xbox-origin slot 108 (`GetResourceAllocationInfo1`),
/// using the COM `sret` convention returning the output pointer in `rax`.
pub type XboxDeviceSretAllocInfo1Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        u32,
        u32,
        *const D3D12_RESOURCE_DESC,
        *mut D3D12_RESOURCE_ALLOCATION_INFO1,
    ) -> *mut D3D12_RESOURCE_ALLOCATION_INFO
);

/// One 8-byte vtable slot in [`ID3D12DeviceXboxDiscoveryVtbl`].
#[repr(C)]
#[derive(Clone, Copy)]
pub union XboxDeviceDiscoverySlot {
    /// Generic 11-word `i32`-returning extension slot or traced `E_NOTIMPL` stub.
    pub ext: XboxDeviceExtensionFn,
    /// Slot 108 Win64 COM `sret` handler returning `*mut D3D12_RESOURCE_ALLOCATION_INFO`.
    pub sret_alloc_info1: XboxDeviceSretAllocInfo1Fn,
}

impl XboxDeviceDiscoverySlot {
    /// Return the raw code address stored in this vtable slot without calling it.
    #[must_use]
    pub fn addr(self) -> usize {
        // SAFETY: Both union variants are non-null 8-byte Win64 function pointers.
        unsafe { self.ext as usize }
    }
}

/// Trailing nyxia-owned Xbox device discovery vtable region (64 distinct function pointers).
///
/// Appended after the 80 public `ID3D12Device11` slots in
/// [`crate::device::ID3D12DeviceVtbl`]; byte offset 640, size 512 bytes.
#[repr(C)]
pub struct ID3D12DeviceXboxDiscoveryVtbl {
    /// Distinct traced `E_NOTIMPL` stubs and bound handlers for slots 80..=143, offset by
    /// [`XBOX_DEVICE_EXT_BASE_SLOT`].
    pub slots: [XboxDeviceDiscoverySlot; XBOX_DEVICE_EXT_SLOT_COUNT],
}

impl ID3D12DeviceXboxDiscoveryVtbl {
    /// Return the raw code address of discovery slot `index` (`0..64`).
    #[must_use]
    pub fn slot_addr(&self, index: usize) -> usize {
        self.slots[index].addr()
    }
}

macro_rules! xbox_discovery_stub {
    ($name:ident, $index:expr) => {
        nyxia_guest_fn! {
        /// Traced `E_NOTIMPL` discovery stub that never dereferences its arguments.
        #[allow(clippy::too_many_arguments)]
        unsafe extern "win64" fn $name(
            this: *mut c_void,
            arg1: usize,
            arg2: usize,
            arg3: usize,
            _arg4: usize,
            _arg5: usize,
            _arg6: usize,
            _arg7: usize,
            _arg8: usize,
            _arg9: usize,
            _arg10: usize,
        ) -> i32 {
            trace_xbox_ext_slot(XBOX_DEVICE_EXT_BASE_SLOT + $index, this, arg1, arg2, arg3);
            E_NOTIMPL
        }
        }
    };
}

xbox_discovery_stub!(xbox_ext_slot_00, 0);
xbox_discovery_stub!(xbox_ext_slot_01, 1);
xbox_discovery_stub!(xbox_ext_slot_02, 2);
xbox_discovery_stub!(xbox_ext_slot_03, 3);
xbox_discovery_stub!(xbox_ext_slot_04, 4);
xbox_discovery_stub!(xbox_ext_slot_05, 5);
xbox_discovery_stub!(xbox_ext_slot_06, 6);
xbox_discovery_stub!(xbox_ext_slot_07, 7);
xbox_discovery_stub!(xbox_ext_slot_08, 8);
xbox_discovery_stub!(xbox_ext_slot_09, 9);
xbox_discovery_stub!(xbox_ext_slot_10, 10);
xbox_discovery_stub!(xbox_ext_slot_11, 11);
xbox_discovery_stub!(xbox_ext_slot_12, 12);
xbox_discovery_stub!(xbox_ext_slot_13, 13);
xbox_discovery_stub!(xbox_ext_slot_14, 14);
xbox_discovery_stub!(xbox_ext_slot_15, 15);
xbox_discovery_stub!(xbox_ext_slot_16, 16);
xbox_discovery_stub!(xbox_ext_slot_17, 17);
xbox_discovery_stub!(xbox_ext_slot_18, 18);
xbox_discovery_stub!(xbox_ext_slot_19, 19);
xbox_discovery_stub!(xbox_ext_slot_20, 20);
xbox_discovery_stub!(xbox_ext_slot_21, 21);
xbox_discovery_stub!(xbox_ext_slot_22, 22);
xbox_discovery_stub!(xbox_ext_slot_23, 23);
xbox_discovery_stub!(xbox_ext_slot_24, 24);
xbox_discovery_stub!(xbox_ext_slot_25, 25);
xbox_discovery_stub!(xbox_ext_slot_26, 26);
xbox_discovery_stub!(xbox_ext_slot_27, 27);
xbox_discovery_stub!(xbox_ext_slot_28, 28);
xbox_discovery_stub!(xbox_ext_slot_29, 29);
xbox_discovery_stub!(xbox_ext_slot_30, 30);
xbox_discovery_stub!(xbox_ext_slot_31, 31);
xbox_discovery_stub!(xbox_ext_slot_32, 32);
xbox_discovery_stub!(xbox_ext_slot_33, 33);
xbox_discovery_stub!(xbox_ext_slot_34, 34);
xbox_discovery_stub!(xbox_ext_slot_35, 35);
xbox_discovery_stub!(xbox_ext_slot_36, 36);
xbox_discovery_stub!(xbox_ext_slot_37, 37);
xbox_discovery_stub!(xbox_ext_slot_38, 38);
xbox_discovery_stub!(xbox_ext_slot_39, 39);
xbox_discovery_stub!(xbox_ext_slot_40, 40);
xbox_discovery_stub!(xbox_ext_slot_41, 41);
xbox_discovery_stub!(xbox_ext_slot_42, 42);
xbox_discovery_stub!(xbox_ext_slot_43, 43);
xbox_discovery_stub!(xbox_ext_slot_44, 44);
xbox_discovery_stub!(xbox_ext_slot_45, 45);
xbox_discovery_stub!(xbox_ext_slot_46, 46);
xbox_discovery_stub!(xbox_ext_slot_47, 47);
xbox_discovery_stub!(xbox_ext_slot_48, 48);
xbox_discovery_stub!(xbox_ext_slot_49, 49);
xbox_discovery_stub!(xbox_ext_slot_50, 50);
xbox_discovery_stub!(xbox_ext_slot_51, 51);
xbox_discovery_stub!(xbox_ext_slot_52, 52);
xbox_discovery_stub!(xbox_ext_slot_53, 53);
xbox_discovery_stub!(xbox_ext_slot_54, 54);
xbox_discovery_stub!(xbox_ext_slot_55, 55);
xbox_discovery_stub!(xbox_ext_slot_56, 56);
xbox_discovery_stub!(xbox_ext_slot_57, 57);
xbox_discovery_stub!(xbox_ext_slot_58, 58);
xbox_discovery_stub!(xbox_ext_slot_59, 59);
xbox_discovery_stub!(xbox_ext_slot_60, 60);
xbox_discovery_stub!(xbox_ext_slot_61, 61);
xbox_discovery_stub!(xbox_ext_slot_62, 62);
xbox_discovery_stub!(xbox_ext_slot_63, 63);

/// Build the Xbox-origin discovery vtable for slots `80..=143`.
///
/// Slot 80 (discovery index 0, vtable byte offset `0x280`) is bound to `WaitFrameEventX`,
/// slot 86 (discovery index 6) is bound to the observed `CreatePipelineState` stream handler,
/// slot 108 (discovery index 28) is bound to the observed `GetResourceAllocationInfo1` `sret`
/// handler, slot 127 (discovery index 47, vtable byte offset `0x3f8`) is bound to the observed
/// `CreateCommittedResource3`-style committed-resource handler, and slot 133 (discovery
/// index 53) is bound to the observed `CreatePlacedResourceX` handler. All other discovery
/// slots remain distinct traced `E_NOTIMPL` stubs.
#[must_use]
pub const fn discovery_vtbl_xbox() -> ID3D12DeviceXboxDiscoveryVtbl {
    let mut vtbl = discovery_vtbl();
    vtbl.slots[(80 - XBOX_DEVICE_EXT_BASE_SLOT as usize) as usize] = XboxDeviceDiscoverySlot {
        ext: crate::device::dev_xbox_wait_frame_event_x,
    };
    vtbl.slots[(86 - XBOX_DEVICE_EXT_BASE_SLOT as usize) as usize] = XboxDeviceDiscoverySlot {
        ext: crate::device::dev_xbox_create_pipeline_state,
    };
    vtbl.slots[(108 - XBOX_DEVICE_EXT_BASE_SLOT as usize) as usize] = XboxDeviceDiscoverySlot {
        sret_alloc_info1: crate::device::dev_xbox_get_resource_allocation_info1,
    };
    vtbl.slots[(127 - XBOX_DEVICE_EXT_BASE_SLOT as usize) as usize] = XboxDeviceDiscoverySlot {
        ext: crate::device::dev_xbox_create_committed_resource3,
    };
    vtbl.slots[(133 - XBOX_DEVICE_EXT_BASE_SLOT as usize) as usize] = XboxDeviceDiscoverySlot {
        ext: crate::device::dev_xbox_create_placed_resource_x,
    };
    vtbl
}

/// Build the nyxia-owned discovery vtable for slots `80..=143`.
///
/// Every slot points at a distinct traced `E_NOTIMPL` stub; the value is used to initialize the
/// trailing `xbox_discovery` field of the static `ID3D12DeviceVtbl`.
#[must_use]
pub const fn discovery_vtbl() -> ID3D12DeviceXboxDiscoveryVtbl {
    ID3D12DeviceXboxDiscoveryVtbl {
        slots: [
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_00,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_01,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_02,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_03,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_04,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_05,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_06,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_07,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_08,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_09,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_10,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_11,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_12,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_13,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_14,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_15,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_16,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_17,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_18,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_19,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_20,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_21,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_22,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_23,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_24,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_25,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_26,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_27,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_28,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_29,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_30,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_31,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_32,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_33,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_34,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_35,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_36,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_37,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_38,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_39,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_40,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_41,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_42,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_43,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_44,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_45,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_46,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_47,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_48,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_49,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_50,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_51,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_52,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_53,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_54,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_55,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_56,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_57,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_58,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_59,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_60,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_61,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_62,
            },
            XboxDeviceDiscoverySlot {
                ext: xbox_ext_slot_63,
            },
        ],
    }
}
