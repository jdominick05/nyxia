//! Xbox-origin virtual memory GPU page mapping slot (`MapVirtualMemoryX` slot 74).

use crate::com::{E_INVALIDARG, E_POINTER, HRESULT, S_OK};
use crate::trace::{trace_device_slot, trace_xbox_map_virtual_memory_x};
use std::ffi::c_void;
use std::mem::align_of;

use super::super::{DeviceOrigin, ID3D12Device, XboxVirtualMemoryMapping, is_active_device};

/// Page size in bytes assumed by Xbox-origin slot-74 virtual memory mappings (`64 KiB`).
const XBOX_VIRTUAL_PAGE_SIZE: u64 = 65_536;

nyxia_guest_fn! {
/// Console-origin slot-74 virtual memory GPU page mapping (`MapVirtualMemoryX`).
///
/// Observed Win64 call shape: `rcx = this`, `rdx = virtual_address`,
/// `r8d = num_pages`, `r9 = p_out` (`*mut u64`); returns `HRESULT`.
pub(in crate::device) unsafe extern "win64" fn dev_xbox_map_virtual_memory_x(
    this: *mut c_void,
    a1: usize,
    a2: usize,
    a3: usize,
) -> HRESULT {
    let va = a1 as u64;
    let num_pages = a2 as u32;
    let p_out = a3 as *mut u64;
    let mut byte_len = 0u64;
    let mut out_va = 0u64;
    // SAFETY: Validation of `this` and `p_out` happens inside the inner helper.
    let hr = unsafe {
        xbox_map_virtual_memory_x_inner(
            this,
            a1 as *const c_void,
            num_pages,
            p_out,
            &mut byte_len,
            &mut out_va,
        )
    };
    trace_xbox_map_virtual_memory_x(this, va, num_pages, byte_len, out_va, hr);
    hr
}
}

unsafe fn xbox_map_virtual_memory_x_inner(
    this: *mut c_void,
    virtual_address: *const c_void,
    num_pages: u32,
    p_out: *mut u64,
    out_byte_len: &mut u64,
    out_va: &mut u64,
) -> HRESULT {
    trace_device_slot(74, "MapVirtualMemoryX", this);
    if p_out.is_null() {
        return E_POINTER;
    }
    if !(p_out as usize).is_multiple_of(align_of::<u64>()) {
        return E_INVALIDARG;
    }
    // SAFETY: `p_out` was checked non-null and 8-byte aligned; zeroed before validation failures.
    unsafe { *p_out = 0 };
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        return E_INVALIDARG;
    }
    if virtual_address.is_null() || num_pages == 0 {
        return E_INVALIDARG;
    }
    let Some(byte_len) = u64::from(num_pages).checked_mul(XBOX_VIRTUAL_PAGE_SIZE) else {
        return E_INVALIDARG;
    };
    let va = virtual_address as u64;
    let mut mappings = dev
        .state
        .xbox_virtual_mappings
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    mappings.push(XboxVirtualMemoryMapping {
        va,
        num_pages,
        byte_len,
    });
    // SAFETY: `p_out` was checked non-null and 8-byte aligned.
    unsafe { *p_out = va };
    *out_byte_len = byte_len;
    *out_va = va;
    S_OK
}
