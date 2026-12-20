//! Clean-room offline-safe WinHTTP (`winhttp.dll`) HLE.
//!
//! Implemented strictly from public WinHTTP documentation.
//! Session/connection/request handle lifecycle, timeouts/options/callbacks,
//! and UTF-16 `WinHttpCrackUrl` execute locally, while network I/O calls
//! fail honestly with `ERROR_WINHTTP_CANNOT_CONNECT` (`12029`).

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

use crate::exports::ExportRegistry;
use crate::kernel::set_last_error;

const ERROR_SUCCESS: u32 = 0;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

/// `ERROR_WINHTTP_UNRECOGNIZED_SCHEME` (`12006`).
pub const ERROR_WINHTTP_UNRECOGNIZED_SCHEME: u32 = 12006;
/// `ERROR_WINHTTP_CANNOT_CONNECT` (`12029`).
pub const ERROR_WINHTTP_CANNOT_CONNECT: u32 = 12029;
/// `WINHTTP_INVALID_STATUS_CALLBACK` (`usize::MAX`).
pub const WINHTTP_INVALID_STATUS_CALLBACK: usize = usize::MAX;

/// `INTERNET_SCHEME_HTTP` (`1`).
pub const INTERNET_SCHEME_HTTP: i32 = 1;
/// `INTERNET_SCHEME_HTTPS` (`2`).
pub const INTERNET_SCHEME_HTTPS: i32 = 2;

const MAX_URL_LEN: usize = 8192;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WinHttpHandleKind {
    Session,
    Connection,
    Request,
}

#[derive(Debug, Clone)]
struct WinHttpHandleState {
    kind: WinHttpHandleKind,
    status_callback: usize,
    timeouts: [i32; 4],
    headers: Vec<String>,
}

static NEXT_HANDLE: AtomicUsize = AtomicUsize::new(0x5748_0001);
static HANDLES: LazyLock<Mutex<HashMap<usize, WinHttpHandleState>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Win64 `URL_COMPONENTSW` structure (`#[repr(C)]`, 104 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct UrlComponentsW {
    /// Size of this structure in bytes (`size_of::<UrlComponentsW>()`).
    pub dw_struct_size: u32,
    /// Scheme buffer pointer (or receives pointer into input URL).
    pub lpsz_scheme: *mut u16,
    /// Scheme buffer length in `WCHAR`s.
    pub dw_scheme_length: u32,
    /// Parsed `INTERNET_SCHEME` value.
    pub n_scheme: i32,
    /// Host name buffer pointer (or receives pointer into input URL).
    pub lpsz_host_name: *mut u16,
    /// Host name buffer length in `WCHAR`s.
    pub dw_host_name_length: u32,
    /// Parsed TCP port number.
    pub n_port: u16,
    /// User name buffer pointer (or receives pointer into input URL).
    pub lpsz_user_name: *mut u16,
    /// User name buffer length in `WCHAR`s.
    pub dw_user_name_length: u32,
    /// Password buffer pointer (or receives pointer into input URL).
    pub lpsz_password: *mut u16,
    /// Password buffer length in `WCHAR`s.
    pub dw_password_length: u32,
    /// URL path buffer pointer (or receives pointer into input URL).
    pub lpsz_url_path: *mut u16,
    /// URL path buffer length in `WCHAR`s.
    pub dw_url_path_length: u32,
    /// Extra info (query/fragment) buffer pointer (or receives pointer into input URL).
    pub lpsz_extra_info: *mut u16,
    /// Extra info buffer length in `WCHAR`s.
    pub dw_extra_info_length: u32,
}

impl Default for UrlComponentsW {
    fn default() -> Self {
        Self {
            dw_struct_size: std::mem::size_of::<Self>() as u32,
            lpsz_scheme: ptr::null_mut(),
            dw_scheme_length: 0,
            n_scheme: 0,
            lpsz_host_name: ptr::null_mut(),
            dw_host_name_length: 0,
            n_port: 0,
            lpsz_user_name: ptr::null_mut(),
            dw_user_name_length: 0,
            lpsz_password: ptr::null_mut(),
            dw_password_length: 0,
            lpsz_url_path: ptr::null_mut(),
            dw_url_path_length: 0,
            lpsz_extra_info: ptr::null_mut(),
            dw_extra_info_length: 0,
        }
    }
}

fn alloc_handle(kind: WinHttpHandleKind) -> usize {
    let handle = NEXT_HANDLE.fetch_add(1, Ordering::Relaxed);
    let mut table = HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    table.insert(
        handle,
        WinHttpHandleState {
            kind,
            status_callback: 0,
            timeouts: [0, 60_000, 30_000, 30_000],
            headers: Vec::new(),
        },
    );
    handle
}

fn handle_exists(handle: usize) -> bool {
    if handle == 0 {
        return false;
    }
    let table = HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    table.contains_key(&handle)
}

unsafe fn read_utf16_url<'a>(ptr: *const u16, len: u32) -> Option<&'a [u16]> {
    if ptr.is_null() {
        return None;
    }
    if len != 0 {
        let count = len as usize;
        if count > MAX_URL_LEN {
            return None;
        }
        return Some(unsafe { std::slice::from_raw_parts(ptr, count) });
    }
    let mut count = 0usize;
    while count < MAX_URL_LEN {
        if unsafe { *ptr.add(count) } == 0 {
            return Some(unsafe { std::slice::from_raw_parts(ptr, count) });
        }
        count += 1;
    }
    None
}

unsafe fn read_utf16_headers<'a>(ptr: *const u16, len: u32) -> Option<&'a [u16]> {
    if ptr.is_null() {
        return None;
    }
    if len == u32::MAX {
        let mut count = 0usize;
        while count < MAX_URL_LEN {
            if unsafe { *ptr.add(count) } == 0 {
                return Some(unsafe { std::slice::from_raw_parts(ptr, count) });
            }
            count += 1;
        }
        return None;
    }
    if len == 0 {
        return Some(&[]);
    }
    let count = len as usize;
    if count > MAX_URL_LEN {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts(ptr, count) })
}

unsafe fn write_url_component(
    base_ptr: *const u16,
    slice: &[u16],
    range: (usize, usize),
    dst_ptr: &mut *mut u16,
    dst_len: &mut u32,
) -> Result<(), u32> {
    let (start, end) = range;
    let comp_len = end.saturating_sub(start);
    if dst_ptr.is_null() {
        if *dst_len > 0 {
            *dst_ptr = if comp_len == 0 {
                ptr::null_mut()
            } else {
                unsafe { base_ptr.add(start) as *mut u16 }
            };
            *dst_len = comp_len as u32;
        }
        return Ok(());
    }
    let cap = *dst_len as usize;
    if cap <= comp_len {
        *dst_len = (comp_len + 1) as u32;
        return Err(ERROR_INSUFFICIENT_BUFFER);
    }
    if comp_len > 0 {
        unsafe {
            ptr::copy_nonoverlapping(slice.as_ptr().add(start), *dst_ptr, comp_len);
        }
    }
    unsafe { *(*dst_ptr).add(comp_len) = 0 };
    *dst_len = comp_len as u32;
    Ok(())
}

fn find_u16_subslice(haystack: &[u16], needle: &[u16]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn eq_ascii_ci(slice: &[u16], ascii_lower: &[u8]) -> bool {
    slice.len() == ascii_lower.len()
        && slice
            .iter()
            .zip(ascii_lower.iter())
            .all(|(&c, &b)| c <= 0x7F && (c as u8).to_ascii_lowercase() == b)
}

nyxia_guest_fn! {
/// `WinHttpOpen(pszAgentW, dwAccessType, pszProxyW, pszProxyBypassW, dwFlags)`.
pub unsafe extern "win64" fn win64_winhttp_open(
    _psz_agent_w: *const u16,
    _dw_access_type: u32,
    _psz_proxy_w: *const u16,
    _psz_proxy_bypass_w: *const u16,
    _dw_flags: u32,
) -> usize {
    let h = alloc_handle(WinHttpHandleKind::Session);
    set_last_error(ERROR_SUCCESS);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!("WinHttpOpen() -> {h:#x}"));
    }
    h
}
}

nyxia_guest_fn! {
/// `WinHttpConnect(hSession, pswzServerName, nServerPort, dwReserved)`.
pub unsafe extern "win64" fn win64_winhttp_connect(
    h_session: usize,
    pswz_server_name: *const u16,
    _n_server_port: u16,
    _dw_reserved: u32,
) -> usize {
    {
        let table = HANDLES.lock().unwrap_or_else(|e| e.into_inner());
        match table.get(&h_session) {
            Some(s) if s.kind == WinHttpHandleKind::Session => {}
            _ => {
                set_last_error(ERROR_INVALID_HANDLE);
                return 0;
            }
        }
    }
    if pswz_server_name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let h = alloc_handle(WinHttpHandleKind::Connection);
    set_last_error(ERROR_SUCCESS);
    h
}
}

nyxia_guest_fn! {
/// `WinHttpOpenRequest(hConnect, pwszVerb, pwszObjectName, pwszVersion, pwszReferrer, ppwszAcceptTypes, dwFlags)`.
pub unsafe extern "win64" fn win64_winhttp_open_request(
    h_connect: usize,
    _pwsz_verb: *const u16,
    _pwsz_object_name: *const u16,
    _pwsz_version: *const u16,
    _pwsz_referrer: *const u16,
    _ppwsz_accept_types: *const *const u16,
    _dw_flags: u32,
) -> usize {
    {
        let table = HANDLES.lock().unwrap_or_else(|e| e.into_inner());
        match table.get(&h_connect) {
            Some(s) if s.kind == WinHttpHandleKind::Connection => {}
            _ => {
                set_last_error(ERROR_INVALID_HANDLE);
                return 0;
            }
        }
    }
    let h = alloc_handle(WinHttpHandleKind::Request);
    set_last_error(ERROR_SUCCESS);
    h
}
}

nyxia_guest_fn! {
/// `WinHttpAddRequestHeaders(hRequest, lpszHeaders, dwHeadersLength, dwModifiers)`.
pub unsafe extern "win64" fn win64_winhttp_add_request_headers(
    h_request: usize,
    lpsz_headers: *const u16,
    dw_headers_length: u32,
    _dw_modifiers: u32,
) -> i32 {
    let Some(hdr_slice) = (unsafe { read_utf16_headers(lpsz_headers, dw_headers_length) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Ok(hdr_str) = String::from_utf16(hdr_slice) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let mut table = HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = table.get_mut(&h_request) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    state.headers.push(hdr_str);
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
/// `WinHttpSetTimeouts(hInternet, nResolveTimeout, nConnectTimeout, nSendTimeout, nReceiveTimeout)`.
pub unsafe extern "win64" fn win64_winhttp_set_timeouts(
    h_internet: usize,
    n_resolve_timeout: i32,
    n_connect_timeout: i32,
    n_send_timeout: i32,
    n_receive_timeout: i32,
) -> i32 {
    let mut table = HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = table.get_mut(&h_internet) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    state.timeouts = [
        n_resolve_timeout,
        n_connect_timeout,
        n_send_timeout,
        n_receive_timeout,
    ];
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
/// `WinHttpSetOption(hInternet, dwOption, lpBuffer, dwBufferLength)`.
pub unsafe extern "win64" fn win64_winhttp_set_option(
    h_internet: usize,
    _dw_option: u32,
    _lp_buffer: *const c_void,
    _dw_buffer_length: u32,
) -> i32 {
    if h_internet != 0 && !handle_exists(h_internet) {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
/// `WinHttpQueryOption(hInternet, dwOption, lpBuffer, lpdwBufferLength)`.
///
/// # Safety
/// `lpdw_buffer_length` must be a writable `*mut u32`, and `lp_buffer` (when non-null) must be
/// writable for `*lpdw_buffer_length` bytes.
pub unsafe extern "win64" fn win64_winhttp_query_option(
    h_internet: usize,
    dw_option: u32,
    lp_buffer: *mut c_void,
    lpdw_buffer_length: *mut u32,
) -> i32 {
    const WINHTTP_OPTION_RESOLVE_TIMEOUT: u32 = 2;
    const WINHTTP_OPTION_CONNECT_TIMEOUT: u32 = 3;
    const WINHTTP_OPTION_SEND_TIMEOUT: u32 = 5;
    const WINHTTP_OPTION_RECEIVE_TIMEOUT: u32 = 6;
    const WINHTTP_OPTION_HANDLE_TYPE: u32 = 9;
    const WINHTTP_OPTION_SECURITY_FLAGS: u32 = 31;
    const ERROR_WINHTTP_INVALID_OPTION: u32 = 12009;

    if lpdw_buffer_length.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let state = if h_internet == 0 {
        None
    } else {
        let table = HANDLES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(s) = table.get(&h_internet).cloned() else {
            set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        };
        Some(s)
    };

    let val: u32 = match dw_option {
        WINHTTP_OPTION_RESOLVE_TIMEOUT => state.map_or(0, |s| s.timeouts[0] as u32),
        WINHTTP_OPTION_CONNECT_TIMEOUT => state.map_or(60_000, |s| s.timeouts[1] as u32),
        WINHTTP_OPTION_SEND_TIMEOUT => state.map_or(30_000, |s| s.timeouts[2] as u32),
        WINHTTP_OPTION_RECEIVE_TIMEOUT => state.map_or(30_000, |s| s.timeouts[3] as u32),
        WINHTTP_OPTION_HANDLE_TYPE => match state.map(|s| s.kind) {
            Some(WinHttpHandleKind::Session) => 1,
            Some(WinHttpHandleKind::Connection) => 2,
            Some(WinHttpHandleKind::Request) => 3,
            None => 0,
        },
        WINHTTP_OPTION_SECURITY_FLAGS => 0,
        _ => {
            set_last_error(ERROR_WINHTTP_INVALID_OPTION);
            return 0;
        }
    };

    // SAFETY: Checked non-null above.
    let provided = unsafe { *lpdw_buffer_length };
    if lp_buffer.is_null() || provided < 4 {
        // SAFETY: Checked non-null above.
        unsafe { *lpdw_buffer_length = 4 };
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: Caller guarantees `lp_buffer` has `provided >= 4` writable bytes.
    unsafe {
        std::ptr::write_unaligned(lp_buffer.cast::<u32>(), val);
        *lpdw_buffer_length = 4;
    }
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
/// `WinHttpSetStatusCallback(hInternet, lpfnInternetCallback, dwNotificationFlags, dwReserved)`.
pub unsafe extern "win64" fn win64_winhttp_set_status_callback(
    h_internet: usize,
    lpfn_internet_callback: usize,
    _dw_notification_flags: u32,
    _dw_reserved: usize,
) -> usize {
    let mut table = HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = table.get_mut(&h_internet) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return WINHTTP_INVALID_STATUS_CALLBACK;
    };
    let prev = state.status_callback;
    state.status_callback = lpfn_internet_callback;
    set_last_error(ERROR_SUCCESS);
    prev
}
}

nyxia_guest_fn! {
/// `WinHttpCloseHandle(hInternet)`.
pub unsafe extern "win64" fn win64_winhttp_close_handle(h_internet: usize) -> i32 {
    let mut table = HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    if table.remove(&h_internet).is_some() {
        set_last_error(ERROR_SUCCESS);
        1
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        0
    }
}
}

nyxia_guest_fn! {
/// `WinHttpCrackUrl(pwszUrl, dwUrlLength, dwFlags, lpUrlComponents)`.
pub unsafe extern "win64" fn win64_winhttp_crack_url(
    pwsz_url: *const u16,
    dw_url_length: u32,
    _dw_flags: u32,
    lp_url_components: *mut UrlComponentsW,
) -> i32 {
    if lp_url_components.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Non-null pointer checked above.
    let comp = unsafe { &mut *lp_url_components };
    if comp.dw_struct_size != std::mem::size_of::<UrlComponentsW>() as u32 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(url) = (unsafe { read_utf16_url(pwsz_url, dw_url_length) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };

    const SCHEME_SEP: [u16; 3] = [b':' as u16, b'/' as u16, b'/' as u16];
    let Some(scheme_end) = find_u16_subslice(url, &SCHEME_SEP) else {
        set_last_error(ERROR_WINHTTP_UNRECOGNIZED_SCHEME);
        return 0;
    };
    let scheme_range = (0, scheme_end);
    let scheme_slice = &url[0..scheme_end];
    let (n_scheme, default_port) = if eq_ascii_ci(scheme_slice, b"http") {
        (INTERNET_SCHEME_HTTP, 80u16)
    } else if eq_ascii_ci(scheme_slice, b"https") {
        (INTERNET_SCHEME_HTTPS, 443u16)
    } else {
        set_last_error(ERROR_WINHTTP_UNRECOGNIZED_SCHEME);
        return 0;
    };

    let after_scheme = scheme_end + 3;
    let path_start = url[after_scheme..]
        .iter()
        .position(|&c| c == b'/' as u16 || c == b'?' as u16 || c == b'#' as u16)
        .map(|p| after_scheme + p)
        .unwrap_or(url.len());

    let authority = &url[after_scheme..path_start];
    let (user_range, pass_range, hostport_start) =
        if let Some(at_rel) = authority.iter().rposition(|&c| c == b'@' as u16) {
            let userinfo = &authority[..at_rel];
            let (u, p) = if let Some(colon) = userinfo.iter().position(|&c| c == b':' as u16) {
                (
                    (after_scheme, after_scheme + colon),
                    (after_scheme + colon + 1, after_scheme + at_rel),
                )
            } else {
                ((after_scheme, after_scheme + at_rel), (0, 0))
            };
            (u, p, after_scheme + at_rel + 1)
        } else {
            ((0, 0), (0, 0), after_scheme)
        };

    let hostport = &url[hostport_start..path_start];
    let (host_range, port) = if hostport.first() == Some(&(b'[' as u16)) {
        let Some(close_rel) = hostport.iter().position(|&c| c == b']' as u16) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let host_r = (hostport_start + 1, hostport_start + close_rel);
        let rest = &hostport[close_rel + 1..];
        let parsed_port = if rest.first() == Some(&(b':' as u16)) {
            let Ok(port_str) = String::from_utf16(&rest[1..]) else {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            let Ok(p) = port_str.parse::<u16>() else {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            p
        } else {
            default_port
        };
        (host_r, parsed_port)
    } else if let Some(colon_rel) = hostport.iter().position(|&c| c == b':' as u16) {
        let host_r = (hostport_start, hostport_start + colon_rel);
        let Ok(port_str) = String::from_utf16(&hostport[colon_rel + 1..]) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let Ok(p) = port_str.parse::<u16>() else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        (host_r, p)
    } else {
        ((hostport_start, path_start), default_port)
    };

    let extra_requested = !comp.lpsz_extra_info.is_null() || comp.dw_extra_info_length > 0;
    let extra_start = if extra_requested {
        url[path_start..]
            .iter()
            .position(|&c| c == b'?' as u16 || c == b'#' as u16)
            .map(|p| path_start + p)
            .unwrap_or(url.len())
    } else {
        url.len()
    };
    let path_range = (path_start, extra_start);
    let extra_range = (extra_start, url.len());

    comp.n_scheme = n_scheme;
    comp.n_port = port;

    unsafe {
        if let Err(err) = write_url_component(
            pwsz_url,
            url,
            scheme_range,
            &mut comp.lpsz_scheme,
            &mut comp.dw_scheme_length,
        ) {
            set_last_error(err);
            return 0;
        }
        if let Err(err) = write_url_component(
            pwsz_url,
            url,
            host_range,
            &mut comp.lpsz_host_name,
            &mut comp.dw_host_name_length,
        ) {
            set_last_error(err);
            return 0;
        }
        if let Err(err) = write_url_component(
            pwsz_url,
            url,
            user_range,
            &mut comp.lpsz_user_name,
            &mut comp.dw_user_name_length,
        ) {
            set_last_error(err);
            return 0;
        }
        if let Err(err) = write_url_component(
            pwsz_url,
            url,
            pass_range,
            &mut comp.lpsz_password,
            &mut comp.dw_password_length,
        ) {
            set_last_error(err);
            return 0;
        }
        if let Err(err) = write_url_component(
            pwsz_url,
            url,
            path_range,
            &mut comp.lpsz_url_path,
            &mut comp.dw_url_path_length,
        ) {
            set_last_error(err);
            return 0;
        }
        if let Err(err) = write_url_component(
            pwsz_url,
            url,
            extra_range,
            &mut comp.lpsz_extra_info,
            &mut comp.dw_extra_info_length,
        ) {
            set_last_error(err);
            return 0;
        }
    }

    set_last_error(ERROR_SUCCESS);
    1
}
}

// --- Offline-safe WinHTTP network operations (honest failure) ---------------

fn offline_fail(h_request: usize) -> i32 {
    if !handle_exists(h_request) {
        set_last_error(ERROR_INVALID_HANDLE);
    } else {
        set_last_error(ERROR_WINHTTP_CANNOT_CONNECT);
    }
    0
}

nyxia_guest_fn! {
/// `WinHttpSendRequest(...)` — offline-safe `FALSE` + `ERROR_WINHTTP_CANNOT_CONNECT`.
pub unsafe extern "win64" fn win64_winhttp_send_request(
    h_request: usize,
    _lpsz_headers: *const u16,
    _dw_headers_length: u32,
    _lp_optional: *const c_void,
    _dw_optional_length: u32,
    _dw_total_length: u32,
    _dw_context: usize,
) -> i32 {
    offline_fail(h_request)
}
}

nyxia_guest_fn! {
/// `WinHttpReceiveResponse(hRequest, lpReserved)` — offline-safe `FALSE`.
pub unsafe extern "win64" fn win64_winhttp_receive_response(
    h_request: usize,
    _lp_reserved: *mut c_void,
) -> i32 {
    offline_fail(h_request)
}
}

nyxia_guest_fn! {
/// `WinHttpQueryHeaders(...)` — offline-safe `FALSE`.
pub unsafe extern "win64" fn win64_winhttp_query_headers(
    h_request: usize,
    _dw_info_level: u32,
    _pwsz_name: *const u16,
    _lp_buffer: *mut c_void,
    _lpdw_buffer_length: *mut u32,
    _lpdw_index: *mut u32,
) -> i32 {
    offline_fail(h_request)
}
}

nyxia_guest_fn! {
/// `WinHttpQueryDataAvailable(hRequest, lpdwNumberOfBytesAvailable)` — offline-safe `FALSE`.
pub unsafe extern "win64" fn win64_winhttp_query_data_available(
    h_request: usize,
    lpdw_number_of_bytes_available: *mut u32,
) -> i32 {
    if !lpdw_number_of_bytes_available.is_null() {
        unsafe { *lpdw_number_of_bytes_available = 0 };
    }
    offline_fail(h_request)
}
}

nyxia_guest_fn! {
/// `WinHttpReadData(hRequest, lpBuffer, dwNumberOfBytesToRead, lpdwNumberOfBytesRead)` — offline-safe `FALSE`.
pub unsafe extern "win64" fn win64_winhttp_read_data(
    h_request: usize,
    _lp_buffer: *mut c_void,
    _dw_number_of_bytes_to_read: u32,
    lpdw_number_of_bytes_read: *mut u32,
) -> i32 {
    if !lpdw_number_of_bytes_read.is_null() {
        unsafe { *lpdw_number_of_bytes_read = 0 };
    }
    offline_fail(h_request)
}
}

nyxia_guest_fn! {
/// `WinHttpWriteData(hRequest, lpBuffer, dwNumberOfBytesToWrite, lpdwNumberOfBytesWritten)` — offline-safe `FALSE`.
pub unsafe extern "win64" fn win64_winhttp_write_data(
    h_request: usize,
    _lp_buffer: *const c_void,
    _dw_number_of_bytes_to_write: u32,
    lpdw_number_of_bytes_written: *mut u32,
) -> i32 {
    if !lpdw_number_of_bytes_written.is_null() {
        unsafe { *lpdw_number_of_bytes_written = 0 };
    }
    offline_fail(h_request)
}
}

/// Register all `winhttp.dll` exports.
pub fn register_winhttp_exports(registry: &mut ExportRegistry) {
    let fns: [(&str, usize); 16] = [
        ("WinHttpOpen", win64_winhttp_open as *const () as usize),
        (
            "WinHttpConnect",
            win64_winhttp_connect as *const () as usize,
        ),
        (
            "WinHttpOpenRequest",
            win64_winhttp_open_request as *const () as usize,
        ),
        (
            "WinHttpAddRequestHeaders",
            win64_winhttp_add_request_headers as *const () as usize,
        ),
        (
            "WinHttpSendRequest",
            win64_winhttp_send_request as *const () as usize,
        ),
        (
            "WinHttpReceiveResponse",
            win64_winhttp_receive_response as *const () as usize,
        ),
        (
            "WinHttpQueryHeaders",
            win64_winhttp_query_headers as *const () as usize,
        ),
        (
            "WinHttpQueryDataAvailable",
            win64_winhttp_query_data_available as *const () as usize,
        ),
        (
            "WinHttpReadData",
            win64_winhttp_read_data as *const () as usize,
        ),
        (
            "WinHttpWriteData",
            win64_winhttp_write_data as *const () as usize,
        ),
        (
            "WinHttpSetOption",
            win64_winhttp_set_option as *const () as usize,
        ),
        (
            "WinHttpQueryOption",
            win64_winhttp_query_option as *const () as usize,
        ),
        (
            "WinHttpSetStatusCallback",
            win64_winhttp_set_status_callback as *const () as usize,
        ),
        (
            "WinHttpSetTimeouts",
            win64_winhttp_set_timeouts as *const () as usize,
        ),
        (
            "WinHttpCrackUrl",
            win64_winhttp_crack_url as *const () as usize,
        ),
        (
            "WinHttpCloseHandle",
            win64_winhttp_close_handle as *const () as usize,
        ),
    ];

    for (name, addr) in fns {
        registry.register_fn("winhttp", name, addr);
    }
}
