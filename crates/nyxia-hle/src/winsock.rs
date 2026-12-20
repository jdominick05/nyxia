//! Clean-room offline-safe Winsock2 (`ws2_32.dll`) HLE.
//!
//! Implemented strictly from public Windows Sockets 2 documentation.
//! Pure data/lifecycle helpers (`WSAStartup`, `WSACleanup`, `WSAGetLastError`,
//! `WSASetLastError`, `htons`, `ntohs`, `htonl`, `ntohl`, `inet_addr`,
//! `gethostname`, `__WSAFDIsSet`) execute locally, while live network/socket
//! operations fail honestly with standard Winsock error codes without
//! touching host network interfaces.

use std::cell::Cell;
use std::ffi::c_void;
use std::net::Ipv4Addr;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::exports::ExportRegistry;

/// Winsock `SOCKET_ERROR` (`-1`).
pub const SOCKET_ERROR: i32 = -1;
/// Winsock `INVALID_SOCKET` (`usize::MAX` on Win64).
pub const INVALID_SOCKET: usize = usize::MAX;
/// Winsock `INADDR_NONE` (`0xFFFF_FFFF`).
pub const INADDR_NONE: u32 = 0xFFFF_FFFF;

/// `WSAEFAULT` (`10014`).
pub const WSAEFAULT: i32 = 10014;
/// `WSAEINVAL` (`10022`).
pub const WSAEINVAL: i32 = 10022;
/// `WSAENOTSOCK` (`10038`).
pub const WSAENOTSOCK: i32 = 10038;
/// `WSAENETUNREACH` (`10051`).
pub const WSAENETUNREACH: i32 = 10051;
/// `WSAVERNOTSUPPORTED` (`10092`).
pub const WSAVERNOTSUPPORTED: i32 = 10092;
/// `WSANOTINITIALISED` (`10093`).
pub const WSANOTINITIALISED: i32 = 10093;
/// `WSAHOST_NOT_FOUND` (`11001`).
pub const WSAHOST_NOT_FOUND: i32 = 11001;

const WSADESCRIPTION_LEN: usize = 256;
const WSASYS_STATUS_LEN: usize = 128;
const FD_SETSIZE: usize = 64;
const SYNTHETIC_HOSTNAME: &[u8] = b"nyxia-host\0";

static WSA_INIT_COUNT: AtomicU32 = AtomicU32::new(0);

thread_local! {
    static WSA_LAST_ERROR: Cell<i32> = const { Cell::new(0) };
}

/// Set the thread-local Winsock last-error code.
pub fn set_wsa_last_error(code: i32) {
    WSA_LAST_ERROR.with(|c| c.set(code));
}

/// Get the thread-local Winsock last-error code.
#[must_use]
pub fn get_wsa_last_error() -> i32 {
    WSA_LAST_ERROR.with(Cell::get)
}

/// Win64 `WSADATA` structure (`#[repr(C)]`, 408 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WsaData {
    /// Winsock version negotiated (`wVersion`).
    pub w_version: u16,
    /// Highest Winsock version supported (`wHighVersion`).
    pub w_high_version: u16,
    /// Deprecated max sockets field (kept for ABI layout).
    pub i_max_sockets: u16,
    /// Deprecated max UDP datagram size field (kept for ABI layout).
    pub i_max_udp_dg: u16,
    /// Deprecated vendor info pointer (null).
    pub lp_vendor_info: *mut u8,
    /// Null-terminated ASCII description.
    pub sz_description: [u8; WSADESCRIPTION_LEN + 1],
    /// Null-terminated ASCII system status.
    pub sz_system_status: [u8; WSASYS_STATUS_LEN + 1],
}

impl Default for WsaData {
    fn default() -> Self {
        Self {
            w_version: 0,
            w_high_version: 0,
            i_max_sockets: 0,
            i_max_udp_dg: 0,
            lp_vendor_info: ptr::null_mut(),
            sz_description: [0; WSADESCRIPTION_LEN + 1],
            sz_system_status: [0; WSASYS_STATUS_LEN + 1],
        }
    }
}

/// Win64 `fd_set` structure (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FdSet {
    /// Number of valid socket entries in `fd_array`.
    pub fd_count: u32,
    /// Array of `SOCKET` handles.
    pub fd_array: [usize; FD_SETSIZE],
}

impl Default for FdSet {
    fn default() -> Self {
        Self {
            fd_count: 0,
            fd_array: [0; FD_SETSIZE],
        }
    }
}

unsafe fn read_c_str_bounded(ptr: *const u8, max_len: usize) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut bytes = Vec::new();
    for i in 0..max_len {
        // SAFETY: Caller provides a valid readable C-string pointer up to NUL.
        let b = unsafe { *ptr.add(i) };
        if b == 0 {
            return String::from_utf8(bytes).ok();
        }
        bytes.push(b);
    }
    None
}

fn copy_ascii_z(dst: &mut [u8], src: &[u8]) {
    dst.fill(0);
    let n = src.len().min(dst.len().saturating_sub(1));
    dst[..n].copy_from_slice(&src[..n]);
}

nyxia_guest_fn! {
/// `WSAStartup(wVersionRequested, lpWSAData)` — ordinal `#115`.
pub unsafe extern "win64" fn win64_wsa_startup(
    w_version_requested: u16,
    lp_wsa_data: *mut WsaData,
) -> i32 {
    if lp_wsa_data.is_null() {
        return WSAEFAULT;
    }
    let major = w_version_requested & 0x00FF;
    let minor = w_version_requested >> 8;
    if major == 0 {
        return WSAVERNOTSUPPORTED;
    }
    let negotiated = if major == 1 {
        if minor >= 1 { 0x0101 } else { 0x0100 }
    } else if major == 2 && minor < 2 {
        w_version_requested
    } else {
        0x0202
    };

    let mut data = WsaData::default();
    data.w_version = negotiated;
    data.w_high_version = 0x0202;
    data.i_max_sockets = 0x7FFF;
    data.i_max_udp_dg = 65_507;
    copy_ascii_z(&mut data.sz_description, b"Nyxia Winsock2 HLE");
    copy_ascii_z(&mut data.sz_system_status, b"Offline");

    // SAFETY: `lp_wsa_data` was verified non-null above.
    unsafe { ptr::write(lp_wsa_data, data) };
    WSA_INIT_COUNT.fetch_add(1, Ordering::Relaxed);
    set_wsa_last_error(0);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "WSAStartup(ver={w_version_requested:#x}) -> 0 (negotiated={negotiated:#x})"
        ));
    }
    0
}
}

nyxia_guest_fn! {
/// `WSACleanup()` — ordinal `#116`.
pub unsafe extern "win64" fn win64_wsa_cleanup() -> i32 {
    let mut cur = WSA_INIT_COUNT.load(Ordering::Relaxed);
    loop {
        if cur == 0 {
            set_wsa_last_error(WSANOTINITIALISED);
            return SOCKET_ERROR;
        }
        match WSA_INIT_COUNT.compare_exchange_weak(
            cur,
            cur - 1,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => {
                set_wsa_last_error(0);
                return 0;
            }
            Err(next) => cur = next,
        }
    }
}
}

nyxia_guest_fn! {
/// `WSAGetLastError()` — ordinal `#111`.
pub unsafe extern "win64" fn win64_wsa_get_last_error() -> i32 {
    get_wsa_last_error()
}
}

nyxia_guest_fn! {
/// `WSASetLastError(iError)` — ordinal `#112`.
pub unsafe extern "win64" fn win64_wsa_set_last_error(i_error: i32) {
    set_wsa_last_error(i_error);
}
}

nyxia_guest_fn! {
/// `htons(hostshort)` — ordinal `#9`.
pub unsafe extern "win64" fn win64_htons(hostshort: u16) -> u16 {
    hostshort.to_be()
}
}

nyxia_guest_fn! {
/// `ntohs(netshort)` — ordinal `#15`.
pub unsafe extern "win64" fn win64_ntohs(netshort: u16) -> u16 {
    u16::from_be(netshort)
}
}

nyxia_guest_fn! {
/// `htonl(hostlong)` — ordinal `#8`.
pub unsafe extern "win64" fn win64_htonl(hostlong: u32) -> u32 {
    hostlong.to_be()
}
}

nyxia_guest_fn! {
/// `ntohl(netlong)` — ordinal `#14`.
pub unsafe extern "win64" fn win64_ntohl(netlong: u32) -> u32 {
    u32::from_be(netlong)
}
}

nyxia_guest_fn! {
/// `inet_addr(cp)` — ordinal `#11`.
pub unsafe extern "win64" fn win64_inet_addr(cp: *const u8) -> u32 {
    let Some(s) = (unsafe { read_c_str_bounded(cp, 64) }) else {
        return INADDR_NONE;
    };
    match s.parse::<Ipv4Addr>() {
        Ok(addr) => u32::from_ne_bytes(addr.octets()),
        Err(_) => INADDR_NONE,
    }
}
}

nyxia_guest_fn! {
/// `gethostname(name, namelen)` — ordinal `#57`.
pub unsafe extern "win64" fn win64_gethostname(name: *mut u8, namelen: i32) -> i32 {
    if name.is_null() || namelen <= 0 || (namelen as usize) < SYNTHETIC_HOSTNAME.len() {
        set_wsa_last_error(WSAEFAULT);
        return SOCKET_ERROR;
    }
    // SAFETY: Caller guarantees `name` has at least `namelen` writable bytes.
    unsafe {
        ptr::copy_nonoverlapping(SYNTHETIC_HOSTNAME.as_ptr(), name, SYNTHETIC_HOSTNAME.len());
    }
    set_wsa_last_error(0);
    0
}
}

nyxia_guest_fn! {
/// `__WSAFDIsSet(fd, set)` — ordinal `#151`.
pub unsafe extern "win64" fn win64_wsa_fd_is_set(fd: usize, set: *const FdSet) -> i32 {
    if set.is_null() {
        return 0;
    }
    // SAFETY: `set` is non-null and points to a `FdSet` header.
    let count = (unsafe { (*set).fd_count } as usize).min(FD_SETSIZE);
    // SAFETY: `fd_array` has `FD_SETSIZE` elements.
    let arr_ptr = unsafe { ptr::addr_of!((*set).fd_array).cast::<usize>() };
    for i in 0..count {
        if unsafe { *arr_ptr.add(i) } == fd {
            return 1;
        }
    }
    0
}
}

// --- Offline-safe socket / network stubs (honest failure codes) --------------

nyxia_guest_fn! {
/// `socket(af, type, protocol)` — ordinal `#23`.
pub unsafe extern "win64" fn win64_socket(_af: i32, _ty: i32, _protocol: i32) -> usize {
    set_wsa_last_error(WSAENETUNREACH);
    INVALID_SOCKET
}
}

nyxia_guest_fn! {
/// `accept(s, addr, addrlen)` — ordinal `#1`.
pub unsafe extern "win64" fn win64_accept(
    _s: usize,
    _addr: *mut c_void,
    _addrlen: *mut i32,
) -> usize {
    set_wsa_last_error(WSAENOTSOCK);
    INVALID_SOCKET
}
}

nyxia_guest_fn! {
/// `bind(s, name, namelen)` — ordinal `#2`.
pub unsafe extern "win64" fn win64_bind(_s: usize, _name: *const c_void, _namelen: i32) -> i32 {
    set_wsa_last_error(WSAENOTSOCK);
    SOCKET_ERROR
}
}

nyxia_guest_fn! {
/// `closesocket(s)` — ordinal `#3`.
pub unsafe extern "win64" fn win64_closesocket(_s: usize) -> i32 {
    set_wsa_last_error(WSAENOTSOCK);
    SOCKET_ERROR
}
}

nyxia_guest_fn! {
/// `connect(s, name, namelen)` — ordinal `#4`.
pub unsafe extern "win64" fn win64_connect(_s: usize, _name: *const c_void, _namelen: i32) -> i32 {
    set_wsa_last_error(WSAENETUNREACH);
    SOCKET_ERROR
}
}

nyxia_guest_fn! {
/// `getsockname(s, name, namelen)` — ordinal `#6`.
pub unsafe extern "win64" fn win64_getsockname(
    _s: usize,
    _name: *mut c_void,
    _namelen: *mut i32,
) -> i32 {
    set_wsa_last_error(WSAENOTSOCK);
    SOCKET_ERROR
}
}

nyxia_guest_fn! {
/// `getsockopt(s, level, optname, optval, optlen)` — ordinal `#7`.
pub unsafe extern "win64" fn win64_getsockopt(
    _s: usize,
    _level: i32,
    _optname: i32,
    _optval: *mut c_void,
    _optlen: *mut i32,
) -> i32 {
    set_wsa_last_error(WSAENOTSOCK);
    SOCKET_ERROR
}
}

nyxia_guest_fn! {
/// `ioctlsocket(s, cmd, argp)` — ordinal `#10`.
pub unsafe extern "win64" fn win64_ioctlsocket(_s: usize, _cmd: i32, _argp: *mut u32) -> i32 {
    set_wsa_last_error(WSAENOTSOCK);
    SOCKET_ERROR
}
}

nyxia_guest_fn! {
/// `listen(s, backlog)` — ordinal `#13`.
pub unsafe extern "win64" fn win64_listen(_s: usize, _backlog: i32) -> i32 {
    set_wsa_last_error(WSAENOTSOCK);
    SOCKET_ERROR
}
}

nyxia_guest_fn! {
/// `recv(s, buf, len, flags)` — ordinal `#16`.
pub unsafe extern "win64" fn win64_recv(_s: usize, _buf: *mut u8, _len: i32, _flags: i32) -> i32 {
    set_wsa_last_error(WSAENOTSOCK);
    SOCKET_ERROR
}
}

nyxia_guest_fn! {
/// `recvfrom(s, buf, len, flags, from, fromlen)` — ordinal `#17`.
pub unsafe extern "win64" fn win64_recvfrom(
    _s: usize,
    _buf: *mut u8,
    _len: i32,
    _flags: i32,
    _from: *mut c_void,
    _fromlen: *mut i32,
) -> i32 {
    set_wsa_last_error(WSAENOTSOCK);
    SOCKET_ERROR
}
}

nyxia_guest_fn! {
/// `select(nfds, readfds, writefds, exceptfds, timeout)` — ordinal `#18`.
pub unsafe extern "win64" fn win64_select(
    _nfds: i32,
    _readfds: *mut FdSet,
    _writefds: *mut FdSet,
    _exceptfds: *mut FdSet,
    _timeout: *const c_void,
) -> i32 {
    set_wsa_last_error(WSAENETUNREACH);
    SOCKET_ERROR
}
}

nyxia_guest_fn! {
/// `send(s, buf, len, flags)` — ordinal `#19`.
pub unsafe extern "win64" fn win64_send(_s: usize, _buf: *const u8, _len: i32, _flags: i32) -> i32 {
    set_wsa_last_error(WSAENOTSOCK);
    SOCKET_ERROR
}
}

nyxia_guest_fn! {
/// `sendto(s, buf, len, flags, to, tolen)` — ordinal `#20`.
pub unsafe extern "win64" fn win64_sendto(
    _s: usize,
    _buf: *const u8,
    _len: i32,
    _flags: i32,
    _to: *const c_void,
    _tolen: i32,
) -> i32 {
    set_wsa_last_error(WSAENOTSOCK);
    SOCKET_ERROR
}
}

nyxia_guest_fn! {
/// `setsockopt(s, level, optname, optval, optlen)` — ordinal `#21`.
pub unsafe extern "win64" fn win64_setsockopt(
    _s: usize,
    _level: i32,
    _optname: i32,
    _optval: *const c_void,
    _optlen: i32,
) -> i32 {
    set_wsa_last_error(WSAENOTSOCK);
    SOCKET_ERROR
}
}

nyxia_guest_fn! {
/// `shutdown(s, how)` — ordinal `#22`.
pub unsafe extern "win64" fn win64_shutdown(_s: usize, _how: i32) -> i32 {
    set_wsa_last_error(WSAENOTSOCK);
    SOCKET_ERROR
}
}

nyxia_guest_fn! {
/// `gethostbyname(name)` — ordinal `#52`.
pub unsafe extern "win64" fn win64_gethostbyname(_name: *const u8) -> *mut c_void {
    set_wsa_last_error(WSAHOST_NOT_FOUND);
    ptr::null_mut()
}
}

nyxia_guest_fn! {
/// `getaddrinfo(pNodeName, pServiceName, pHints, ppResult)`.
pub unsafe extern "win64" fn win64_getaddrinfo(
    _node: *const u8,
    _service: *const u8,
    _hints: *const c_void,
    pp_result: *mut *mut c_void,
) -> i32 {
    if !pp_result.is_null() {
        // SAFETY: Caller passed a valid output pointer.
        unsafe { *pp_result = ptr::null_mut() };
    }
    set_wsa_last_error(WSAHOST_NOT_FOUND);
    WSAHOST_NOT_FOUND
}
}

nyxia_guest_fn! {
/// `freeaddrinfo(pAddrInfo)`.
pub unsafe extern "win64" fn win64_freeaddrinfo(_p_addr_info: *mut c_void) {}
}

/// Register all `ws2_32.dll` named and ordinal exports.
pub fn register_winsock_exports(registry: &mut ExportRegistry) {
    let ordinal_exports: [(u16, &str, usize); 28] = [
        (1, "accept", win64_accept as *const () as usize),
        (2, "bind", win64_bind as *const () as usize),
        (3, "closesocket", win64_closesocket as *const () as usize),
        (4, "connect", win64_connect as *const () as usize),
        (6, "getsockname", win64_getsockname as *const () as usize),
        (7, "getsockopt", win64_getsockopt as *const () as usize),
        (8, "htonl", win64_htonl as *const () as usize),
        (9, "htons", win64_htons as *const () as usize),
        (10, "ioctlsocket", win64_ioctlsocket as *const () as usize),
        (11, "inet_addr", win64_inet_addr as *const () as usize),
        (13, "listen", win64_listen as *const () as usize),
        (14, "ntohl", win64_ntohl as *const () as usize),
        (15, "ntohs", win64_ntohs as *const () as usize),
        (16, "recv", win64_recv as *const () as usize),
        (17, "recvfrom", win64_recvfrom as *const () as usize),
        (18, "select", win64_select as *const () as usize),
        (19, "send", win64_send as *const () as usize),
        (20, "sendto", win64_sendto as *const () as usize),
        (21, "setsockopt", win64_setsockopt as *const () as usize),
        (22, "shutdown", win64_shutdown as *const () as usize),
        (23, "socket", win64_socket as *const () as usize),
        (
            52,
            "gethostbyname",
            win64_gethostbyname as *const () as usize,
        ),
        (57, "gethostname", win64_gethostname as *const () as usize),
        (
            111,
            "WSAGetLastError",
            win64_wsa_get_last_error as *const () as usize,
        ),
        (
            112,
            "WSASetLastError",
            win64_wsa_set_last_error as *const () as usize,
        ),
        (115, "WSAStartup", win64_wsa_startup as *const () as usize),
        (116, "WSACleanup", win64_wsa_cleanup as *const () as usize),
        (
            151,
            "__WSAFDIsSet",
            win64_wsa_fd_is_set as *const () as usize,
        ),
    ];

    for (ord, name, addr) in ordinal_exports {
        registry.register_fn("ws2_32", name, addr);
        registry.register_ordinal("ws2_32", ord, addr);
    }

    registry.register_fn(
        "ws2_32",
        "getaddrinfo",
        win64_getaddrinfo as *const () as usize,
    );
    registry.register_fn(
        "ws2_32",
        "freeaddrinfo",
        win64_freeaddrinfo as *const () as usize,
    );
}
