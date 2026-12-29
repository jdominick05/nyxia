use std::ffi::c_void;
use std::sync::atomic::Ordering;

use crate::gdk::{E_INVALIDARG, E_POINTER, S_OK};
use crate::guest_registry::{self, Answer};
use crate::kernel::{ERROR_INVALID_PARAMETER, ERROR_SUCCESS, abi};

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

// --- advapi32.dll registry ---
//
// Answers come from `guest_registry`, which is empty unless the host loaded a file.

/// Shared body of the `RegOpenKey` family.
///
/// # Safety
///
/// `sub_key` is null or a NUL-terminated string; `result` is null or writable.
unsafe fn reg_open(key: usize, sub_key: *const u8, wide: bool, result: *mut usize) -> i32 {
    if result.is_null() {
        return ERROR_INVALID_PARAMETER as i32;
    }
    // SAFETY: the caller's contract.
    let sub_key = unsafe { guest_registry::guest_string(sub_key, wide) };
    let (status, handle) = match guest_registry::open_key(key, &sub_key) {
        Ok(handle) => (ERROR_SUCCESS, handle),
        Err(status) => (status, 0),
    };
    // SAFETY: `result` is non-null and writable.
    unsafe { result.write_unaligned(handle) };
    status as i32
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_reg_open_key_w(
    h_key: usize,
    lp_sub_key: *const u16,
    phk_result: *mut usize,
) -> i32 {
    // SAFETY: guest contract of `RegOpenKeyW`.
    unsafe { reg_open(h_key, lp_sub_key.cast(), true, phk_result) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_reg_open_key_a(
    h_key: usize,
    lp_sub_key: *const u8,
    phk_result: *mut usize,
) -> i32 {
    // SAFETY: guest contract of `RegOpenKeyA`.
    unsafe { reg_open(h_key, lp_sub_key, false, phk_result) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_reg_open_key_ex_w(
    h_key: usize,
    lp_sub_key: *const u16,
    _ul_options: u32,
    _sam_desired: u32,
    phk_result: *mut usize,
) -> i32 {
    // SAFETY: guest contract of `RegOpenKeyExW`.
    unsafe { reg_open(h_key, lp_sub_key.cast(), true, phk_result) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_reg_open_key_ex_a(
    h_key: usize,
    lp_sub_key: *const u8,
    _ul_options: u32,
    _sam_desired: u32,
    phk_result: *mut usize,
) -> i32 {
    // SAFETY: guest contract of `RegOpenKeyExA`.
    unsafe { reg_open(h_key, lp_sub_key, false, phk_result) }
}
}

/// Shared body of `RegQueryValueEx`.
///
/// # Safety
///
/// The guest contract of `RegQueryValueEx`.
unsafe fn reg_query(
    key: usize,
    name: *const u8,
    wide: bool,
    reserved: *const u32,
    answer: Answer,
) -> i32 {
    if !reserved.is_null() {
        return ERROR_INVALID_PARAMETER as i32;
    }
    // SAFETY: the caller's contract.
    unsafe {
        let name = guest_registry::guest_string(name, wide);
        guest_registry::query(key, &name, wide, answer) as i32
    }
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_reg_query_value_ex_w(
    h_key: usize,
    lp_value_name: *const u16,
    lp_reserved: *const u32,
    lp_type: *mut u32,
    lp_data: *mut u8,
    lpcb_data: *mut u32,
) -> i32 {
    let answer = Answer { kind: lp_type, data: lp_data, size: lpcb_data };
    // SAFETY: guest contract of `RegQueryValueExW`.
    unsafe { reg_query(h_key, lp_value_name.cast(), true, lp_reserved, answer) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_reg_query_value_ex_a(
    h_key: usize,
    lp_value_name: *const u8,
    lp_reserved: *const u32,
    lp_type: *mut u32,
    lp_data: *mut u8,
    lpcb_data: *mut u32,
) -> i32 {
    let answer = Answer { kind: lp_type, data: lp_data, size: lpcb_data };
    // SAFETY: guest contract of `RegQueryValueExA`.
    unsafe { reg_query(h_key, lp_value_name, false, lp_reserved, answer) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_reg_get_value_w(
    h_key: usize,
    lp_sub_key: *const u16,
    lp_value: *const u16,
    dw_flags: u32,
    pdw_type: *mut u32,
    pv_data: *mut u8,
    pcb_data: *mut u32,
) -> i32 {
    let answer = Answer { kind: pdw_type, data: pv_data, size: pcb_data };
    // SAFETY: guest contract of `RegGetValueW`.
    unsafe {
        let sub_key = guest_registry::guest_string(lp_sub_key.cast(), true);
        let name = guest_registry::guest_string(lp_value.cast(), true);
        guest_registry::get(h_key, &sub_key, &name, dw_flags, true, answer) as i32
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_reg_get_value_a(
    h_key: usize,
    lp_sub_key: *const u8,
    lp_value: *const u8,
    dw_flags: u32,
    pdw_type: *mut u32,
    pv_data: *mut u8,
    pcb_data: *mut u32,
) -> i32 {
    let answer = Answer { kind: pdw_type, data: pv_data, size: pcb_data };
    // SAFETY: guest contract of `RegGetValueA`.
    unsafe {
        let sub_key = guest_registry::guest_string(lp_sub_key, false);
        let name = guest_registry::guest_string(lp_value, false);
        guest_registry::get(h_key, &sub_key, &name, dw_flags, false, answer) as i32
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_reg_close_key(h_key: usize) -> i32 {
    guest_registry::close_key(h_key);
    ERROR_SUCCESS as i32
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
