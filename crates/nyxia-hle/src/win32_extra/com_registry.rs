use std::ffi::c_void;
use std::sync::atomic::Ordering;

use crate::gdk::{E_INVALIDARG, E_POINTER, S_OK};
use crate::kernel::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS, abi};

use super::common::{GUID, NEXT_BCRYPT_ALG, REGDB_E_CLASSNOTREG, fill_random_bytes};

// --- COM (`ole32` / `combase` / `api-ms-win-core-com-*`) ---

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_co_initialize_ex(
    _pv_reserved: *mut c_void,
    _dw_co_init: u32,
) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_co_uninitialize() {}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_co_task_mem_free(pv: *mut c_void) {
    if !pv.is_null() {
        abi::win64_heap_free(abi::win64_get_process_heap(), 0, pv as usize);
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_co_create_guid(pguid: *mut GUID) -> i32 {
    if pguid.is_null() {
        return E_POINTER;
    }
    let mut raw = [0u8; 16];
    fill_random_bytes(&mut raw);
    // RFC 4122 version 4 UUID bits
    raw[6] = (raw[6] & 0x0F) | 0x40;
    raw[8] = (raw[8] & 0x3F) | 0x80;
    // SAFETY: `pguid` is non-null.
    unsafe {
        *pguid = GUID {
            data1: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            data2: u16::from_le_bytes([raw[4], raw[5]]),
            data3: u16::from_le_bytes([raw[6], raw[7]]),
            data4: [
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ],
        };
    }
    S_OK
}
}

nyxia_guest_fn! {
pub(crate) unsafe extern "win64" fn win64_co_create_instance(
    rclsid: *const GUID,
    p_unk_outer: *mut c_void,
    _dw_cls_context: u32,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `ppv` is non-null.
    unsafe { *ppv = std::ptr::null_mut() };
    if rclsid.is_null() || riid.is_null() {
        return E_INVALIDARG;
    }
    if !p_unk_outer.is_null() {
        return crate::wasapi::CLASS_E_NOAGGREGATION;
    }
    // SAFETY: both `rclsid` and `riid` were verified non-null above.
    let clsid = unsafe { std::ptr::read_unaligned(rclsid) };
    let target_iid = unsafe { std::ptr::read_unaligned(riid) };
    if let Some(hr) = unsafe { crate::wasapi::try_co_create_instance(clsid, target_iid, ppv) } {
        return hr;
    }
    REGDB_E_CLASSNOTREG
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_prop_variant_clear(pvar: *mut u8) -> i32 {
    if pvar.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `PROPVARIANT` is 24 bytes on Win64.
    unsafe { std::ptr::write_bytes(pvar, 0, 24) };
    S_OK
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_string_from_guid2(
    rguid: *const GUID,
    lpsz: *mut u16,
    cch_max: i32,
) -> i32 {
    if rguid.is_null() || lpsz.is_null() || cch_max < 39 {
        return 0;
    }
    // SAFETY: `rguid` is non-null.
    let g = unsafe { &*rguid };
    let formatted = format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}\0",
        g.data1,
        g.data2,
        g.data3,
        g.data4[0],
        g.data4[1],
        g.data4[2],
        g.data4[3],
        g.data4[4],
        g.data4[5],
        g.data4[6],
        g.data4[7],
    );
    let utf16: Vec<u16> = formatted.encode_utf16().collect();
    // SAFETY: `cch_max >= 39` and `utf16.len() == 39`.
    unsafe { std::ptr::copy_nonoverlapping(utf16.as_ptr(), lpsz, utf16.len()) };
    utf16.len() as i32
}
}

// --- advapi32.dll Registry Stubs ---

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_reg_open_key_w(
    _h_key: usize,
    _lp_sub_key: *const u16,
    phk_result: *mut usize,
) -> i32 {
    if !phk_result.is_null() {
        // SAFETY: non-null.
        unsafe { *phk_result = 0 };
    }
    ERROR_FILE_NOT_FOUND as i32
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_reg_query_value_ex_w(
    _h_key: usize,
    _lp_value_name: *const u16,
    _lp_reserved: *const u32,
    _lp_type: *mut u32,
    _lp_data: *mut u8,
    _lpcb_data: *mut u32,
) -> i32 {
    ERROR_FILE_NOT_FOUND as i32
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_reg_close_key(_h_key: usize) -> i32 {
    ERROR_SUCCESS as i32
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_reg_open_key_ex_w(
    _h_key: usize,
    _lp_sub_key: *const u16,
    _ul_options: u32,
    _sam_desired: u32,
    phk_result: *mut usize,
) -> i32 {
    if !phk_result.is_null() {
        // SAFETY: non-null.
        unsafe { *phk_result = 0 };
    }
    ERROR_FILE_NOT_FOUND as i32
}
}

// --- bcrypt.dll CSPRNG ---

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_bcrypt_open_algorithm_provider(
    ph_algorithm: *mut isize,
    _psz_alg_id: *const u16,
    _psz_implementation: *const u16,
    _dw_flags: u32,
) -> i32 {
    if ph_algorithm.is_null() {
        return 0xC000_000Du32 as i32; // STATUS_INVALID_PARAMETER
    }
    // SAFETY: `ph_algorithm` is non-null.
    unsafe { *ph_algorithm = NEXT_BCRYPT_ALG.fetch_add(1, Ordering::Relaxed) };
    0 // STATUS_SUCCESS
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_bcrypt_gen_random(
    _h_algorithm: isize,
    pb_buffer: *mut u8,
    cb_buffer: u32,
    _dw_flags: u32,
) -> i32 {
    if pb_buffer.is_null() {
        return 0xC000_000Du32 as i32; // STATUS_INVALID_PARAMETER
    }
    if cb_buffer > 0 {
        // SAFETY: caller guarantees `pb_buffer` has `cb_buffer` writable bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(pb_buffer, cb_buffer as usize) };
        fill_random_bytes(dst);
    }
    0 // STATUS_SUCCESS
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_bcrypt_close_algorithm_provider(
    _h_algorithm: isize,
    _dw_flags: u32,
) -> i32 {
    0 // STATUS_SUCCESS
}
}
