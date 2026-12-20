//! Clean-room ETW (`advapi32`) and offline-safe `crypt32` HLE.

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

use crate::exports::ExportRegistry;
use crate::kernel::{ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS, set_last_error};

const ERROR_MORE_DATA: u32 = 234;
const CRYPT_E_NOT_FOUND: u32 = 0x8009_2004;

const CRYPT_STRING_BASE64HEADER: u32 = 0x0000_0000;
const CRYPT_STRING_BASE64: u32 = 0x0000_0001;
const CRYPT_STRING_HEX: u32 = 0x0000_0004;
const CRYPT_STRING_BASE64_ANY: u32 = 0x0000_0006;
const CRYPT_STRING_HEXRAW: u32 = 0x0000_000C;

static NEXT_ETW_HANDLE: AtomicU64 = AtomicU64::new(0x4554_5700_0000_0001);
static ETW_HANDLES: LazyLock<Mutex<HashSet<u64>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

static NEXT_CERT_STORE: AtomicUsize = AtomicUsize::new(0x4353_0001);
static CERT_STORES: LazyLock<Mutex<HashSet<usize>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

// ============================================================================
// ETW (`advapi32`)
// ============================================================================

nyxia_guest_fn! {
/// `EventRegister(ProviderId, EnableCallback, CallbackContext, RegHandle)`.
///
/// # Safety
/// `reg_handle` must be a writable `*mut u64`.
pub unsafe extern "win64" fn win64_event_register(
    _provider_id: *const c_void,
    _enable_callback: usize,
    _callback_context: *mut c_void,
    reg_handle: *mut u64,
) -> u32 {
    if reg_handle.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    let handle = NEXT_ETW_HANDLE.fetch_add(1, Ordering::Relaxed);
    ETW_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(handle);
    // SAFETY: Checked non-null.
    unsafe { *reg_handle = handle };
    ERROR_SUCCESS
}
}

nyxia_guest_fn! {
/// `EventSetInformation(RegHandle, InformationClass, EventInformation, InformationLength)`.
pub extern "win64" fn win64_event_set_information(
    _reg_handle: u64,
    _information_class: u32,
    _event_information: *const c_void,
    _information_length: u32,
) -> u32 {
    ERROR_SUCCESS
}
}

nyxia_guest_fn! {
/// `EventUnregister(RegHandle)`.
pub extern "win64" fn win64_event_unregister(reg_handle: u64) -> u32 {
    ETW_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&reg_handle);
    ERROR_SUCCESS
}
}

nyxia_guest_fn! {
/// `EventWriteTransfer(RegHandle, EventDescriptor, ActivityId, RelatedActivityId, UserDataCount, UserData)`.
pub extern "win64" fn win64_event_write_transfer(
    _reg_handle: u64,
    _event_descriptor: *const c_void,
    _activity_id: *const c_void,
    _related_activity_id: *const c_void,
    _user_data_count: u32,
    _user_data: *const c_void,
) -> u32 {
    ERROR_SUCCESS
}
}

nyxia_guest_fn! {
/// `RegisterTraceGuidsW(...)`.
///
/// # Safety
/// `registration_handle`, when non-null, must be a writable `*mut u64`.
pub unsafe extern "win64" fn win64_register_trace_guids_w(
    _request_address: usize,
    _request_context: *mut c_void,
    _control_guid: *const c_void,
    _guid_count: u32,
    _trace_guid_reg: *const c_void,
    _mof_image_path: *const u16,
    _mof_resource_name: *const u16,
    registration_handle: *mut u64,
) -> u32 {
    let handle = NEXT_ETW_HANDLE.fetch_add(1, Ordering::Relaxed);
    ETW_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(handle);
    if !registration_handle.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *registration_handle = handle };
    }
    ERROR_SUCCESS
}
}

nyxia_guest_fn! {
/// `UnregisterTraceGuids(RegistrationHandle)`.
pub extern "win64" fn win64_unregister_trace_guids(registration_handle: u64) -> u32 {
    ETW_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&registration_handle);
    ERROR_SUCCESS
}
}

nyxia_guest_fn! {
/// `GetTraceLoggerHandle(Buffer)`.
pub extern "win64" fn win64_get_trace_logger_handle(_buffer: *const c_void) -> u64 {
    0
}
}

nyxia_guest_fn! {
/// `GetTraceEnableLevel(TraceHandle)`.
pub extern "win64" fn win64_get_trace_enable_level(_trace_handle: u64) -> u8 {
    0
}
}

nyxia_guest_fn! {
/// `GetTraceEnableFlags(TraceHandle)`.
pub extern "win64" fn win64_get_trace_enable_flags(_trace_handle: u64) -> u32 {
    0
}
}

nyxia_guest_fn! {
/// `TraceMessage(LoggerHandle, MessageFlags, MessageGuid, MessageNumber, ...)`.
pub extern "win64" fn win64_trace_message(
    _logger_handle: u64,
    _message_flags: u32,
    _message_guid: *const c_void,
    _message_number: u16,
) -> u32 {
    ERROR_SUCCESS
}
}

// ============================================================================
// Offline-safe `crypt32`
// ============================================================================

nyxia_guest_fn! {
/// `CertOpenStore(lpszStoreProvider, dwEncodingType, hCryptProv, dwFlags, pvPara)`.
pub extern "win64" fn win64_cert_open_store(
    _lpsz_store_provider: usize,
    _dw_encoding_type: u32,
    _h_crypt_prov: usize,
    _dw_flags: u32,
    _pv_para: *const c_void,
) -> usize {
    let handle = NEXT_CERT_STORE.fetch_add(1, Ordering::Relaxed);
    CERT_STORES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(handle);
    set_last_error(ERROR_SUCCESS);
    handle
}
}

nyxia_guest_fn! {
/// `CertOpenSystemStoreW(hProv, szSubsystemProtocol)`.
pub extern "win64" fn win64_cert_open_system_store_w(
    _h_prov: usize,
    _sz_subsystem_protocol: *const u16,
) -> usize {
    let handle = NEXT_CERT_STORE.fetch_add(1, Ordering::Relaxed);
    CERT_STORES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(handle);
    set_last_error(ERROR_SUCCESS);
    handle
}
}

nyxia_guest_fn! {
/// `CertCloseStore(hCertStore, dwFlags)`.
pub extern "win64" fn win64_cert_close_store(h_cert_store: usize, _dw_flags: u32) -> i32 {
    if h_cert_store == 0 {
        set_last_error(ERROR_SUCCESS);
        return 1;
    }
    let removed = CERT_STORES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&h_cert_store);
    if removed {
        set_last_error(ERROR_SUCCESS);
        1
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        0
    }
}
}

nyxia_guest_fn! {
/// `CertFindCertificateInStore(...)`.
pub extern "win64" fn win64_cert_find_certificate_in_store(
    _h_cert_store: usize,
    _dw_cert_encoding_type: u32,
    _dw_find_flags: u32,
    _dw_find_type: u32,
    _pv_find_para: *const c_void,
    _p_prev_cert_context: *const c_void,
) -> *mut c_void {
    set_last_error(CRYPT_E_NOT_FOUND);
    std::ptr::null_mut()
}
}

nyxia_guest_fn! {
/// `CertFindChainInStore(...)`.
pub extern "win64" fn win64_cert_find_chain_in_store(
    _h_cert_store: usize,
    _dw_cert_encoding_type: u32,
    _dw_find_flags: u32,
    _dw_find_type: u32,
    _pv_find_para: *const c_void,
    _p_prev_chain_context: *const c_void,
) -> *mut c_void {
    set_last_error(CRYPT_E_NOT_FOUND);
    std::ptr::null_mut()
}
}

nyxia_guest_fn! {
/// `CertFreeCertificateContext(pCertContext)`.
pub extern "win64" fn win64_cert_free_certificate_context(_p_cert_context: *const c_void) -> i32 {
    1
}
}

nyxia_guest_fn! {
/// `CertFreeCertificateChain(pChainContext)`.
pub extern "win64" fn win64_cert_free_certificate_chain(_p_chain_context: *const c_void) {}
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    let cleaned: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if cleaned.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity((cleaned.len() / 4) * 3);
    for chunk in cleaned.chunks_exact(4) {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        let pad_c = chunk[2] == b'=';
        let pad_d = chunk[3] == b'=';
        if pad_c && !pad_d {
            return None;
        }
        let c = if pad_c { 0 } else { val(chunk[2])? };
        let d = if pad_d { 0 } else { val(chunk[3])? };
        let triple =
            (u32::from(a) << 18) | (u32::from(b) << 12) | (u32::from(c) << 6) | u32::from(d);
        out.push((triple >> 16) as u8);
        if !pad_c {
            out.push((triple >> 8) as u8);
        }
        if !pad_d {
            out.push(triple as u8);
        }
    }
    Some(out)
}

fn strip_pem_headers(input: &str) -> String {
    let mut body = String::new();
    let mut in_block = false;
    let mut saw_header = false;
    for line in input.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("-----BEGIN ") {
            saw_header = true;
            in_block = true;
            continue;
        }
        if trimmed.starts_with("-----END ") {
            in_block = false;
            continue;
        }
        if !saw_header || in_block {
            body.push_str(trimmed);
        }
    }
    body
}

fn decode_hex(input: &str, allow_ws: bool) -> Option<Vec<u8>> {
    let mut nibbles = Vec::new();
    for b in input.bytes() {
        if allow_ws && b.is_ascii_whitespace() {
            continue;
        }
        let n = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => return None,
        };
        nibbles.push(n);
    }
    if nibbles.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(nibbles.len() / 2);
    for pair in nibbles.chunks_exact(2) {
        out.push((pair[0] << 4) | pair[1]);
    }
    Some(out)
}

nyxia_guest_fn! {
/// `CryptStringToBinaryW(pszString, cchString, dwFlags, pbBinary, pcbBinary, pdwSkip, pdwFlags)`.
///
/// # Safety
/// `psz_string` must be readable for `cch_string` units (or NUL-terminated when `0`), `pcb_binary`
/// must be writable, and `pb_binary` (when non-null) must be writable for `*pcb_binary` bytes.
pub unsafe extern "win64" fn win64_crypt_string_to_binary_w(
    psz_string: *const u16,
    cch_string: u32,
    dw_flags: u32,
    pb_binary: *mut u8,
    pcb_binary: *mut u32,
    pdw_skip: *mut u32,
    pdw_flags: *mut u32,
) -> i32 {
    if psz_string.is_null() || pcb_binary.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let units: Vec<u16> = if cch_string == 0 {
        let mut v = Vec::new();
        let mut i = 0usize;
        loop {
            // SAFETY: Caller guarantees NUL-terminated string when `cch_string == 0`.
            let u = unsafe { *psz_string.add(i) };
            if u == 0 {
                break;
            }
            v.push(u);
            i += 1;
        }
        v
    } else {
        // SAFETY: Caller guarantees `cch_string` readable `u16` elements.
        unsafe { std::slice::from_raw_parts(psz_string, cch_string as usize) }.to_vec()
    };

    let text = String::from_utf16_lossy(&units);
    let (decoded, resolved_flag) = match dw_flags {
        CRYPT_STRING_BASE64 => (decode_base64(&text), CRYPT_STRING_BASE64),
        CRYPT_STRING_BASE64HEADER | CRYPT_STRING_BASE64_ANY => {
            let body = strip_pem_headers(&text);
            (decode_base64(&body), CRYPT_STRING_BASE64)
        }
        CRYPT_STRING_HEX => (decode_hex(&text, true), CRYPT_STRING_HEX),
        CRYPT_STRING_HEXRAW => (decode_hex(&text, false), CRYPT_STRING_HEXRAW),
        _ => {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
    };

    let Some(bytes) = decoded else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };

    let needed = bytes.len() as u32;
    if pb_binary.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pcb_binary = needed };
        if !pdw_skip.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *pdw_skip = 0 };
        }
        if !pdw_flags.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *pdw_flags = resolved_flag };
        }
        set_last_error(ERROR_SUCCESS);
        return 1;
    }

    // SAFETY: Checked non-null.
    let cap = unsafe { *pcb_binary };
    if cap < needed {
        // SAFETY: Checked non-null.
        unsafe { *pcb_binary = needed };
        set_last_error(ERROR_MORE_DATA);
        return 0;
    }

    // SAFETY: Caller guarantees `pb_binary` has `cap >= needed` writable bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), pb_binary, bytes.len());
        *pcb_binary = needed;
    }
    if !pdw_skip.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pdw_skip = 0 };
    }
    if !pdw_flags.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pdw_flags = resolved_flag };
    }
    set_last_error(ERROR_SUCCESS);
    1
}
}

/// Register ETW (`advapi32`) and `crypt32` exports.
pub fn register_etw_crypt_exports(registry: &mut ExportRegistry) {
    let etw_fns: [(&str, usize); 10] = [
        ("EventRegister", win64_event_register as *const () as usize),
        (
            "EventSetInformation",
            win64_event_set_information as *const () as usize,
        ),
        (
            "EventUnregister",
            win64_event_unregister as *const () as usize,
        ),
        (
            "EventWriteTransfer",
            win64_event_write_transfer as *const () as usize,
        ),
        (
            "RegisterTraceGuidsW",
            win64_register_trace_guids_w as *const () as usize,
        ),
        (
            "UnregisterTraceGuids",
            win64_unregister_trace_guids as *const () as usize,
        ),
        (
            "GetTraceLoggerHandle",
            win64_get_trace_logger_handle as *const () as usize,
        ),
        (
            "GetTraceEnableLevel",
            win64_get_trace_enable_level as *const () as usize,
        ),
        (
            "GetTraceEnableFlags",
            win64_get_trace_enable_flags as *const () as usize,
        ),
        ("TraceMessage", win64_trace_message as *const () as usize),
    ];
    for (name, addr) in etw_fns {
        registry.register_fn("advapi32", name, addr);
    }

    let crypt_fns: [(&str, usize); 8] = [
        ("CertOpenStore", win64_cert_open_store as *const () as usize),
        (
            "CertOpenSystemStoreW",
            win64_cert_open_system_store_w as *const () as usize,
        ),
        (
            "CertCloseStore",
            win64_cert_close_store as *const () as usize,
        ),
        (
            "CertFindCertificateInStore",
            win64_cert_find_certificate_in_store as *const () as usize,
        ),
        (
            "CertFindChainInStore",
            win64_cert_find_chain_in_store as *const () as usize,
        ),
        (
            "CertFreeCertificateContext",
            win64_cert_free_certificate_context as *const () as usize,
        ),
        (
            "CertFreeCertificateChain",
            win64_cert_free_certificate_chain as *const () as usize,
        ),
        (
            "CryptStringToBinaryW",
            win64_crypt_string_to_binary_w as *const () as usize,
        ),
    ];
    for (name, addr) in crypt_fns {
        registry.register_fn("crypt32", name, addr);
    }
}
