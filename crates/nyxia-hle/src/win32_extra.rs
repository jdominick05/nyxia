//! Additional clean-room Win32 `kernelbase`/`kernel32`, `advapi32`, `bcrypt`, and `ole32` HLE exports.

use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::ffi::c_void;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicIsize, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use nyxia_vfs::{VfsMetadata, VfsNodeKind};

use crate::exports::ExportRegistry;
use crate::gdk::{E_INVALIDARG, E_POINTER, S_OK};
use crate::handles::HleHandle;
use crate::heap::HEAP_ZERO_MEMORY;
use crate::kernel::{
    ERROR_ACCESS_DENIED, ERROR_FILE_NOT_FOUND, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_SUCCESS, KernelContext, WAIT_FAILED, abi, set_last_error as kernel_set_last_error,
    translate_guest_path,
};
use crate::ucrt::time::timestamp_to_tm;

const INVALID_FILE_ATTRIBUTES: u32 = 0xFFFF_FFFF;
const FILE_ATTRIBUTE_READONLY: u32 = 0x0000_0001;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
const ERROR_NO_MORE_FILES: u32 = 18;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const REGDB_E_CLASSNOTREG: i32 = 0x8004_0154u32 as i32;

/// Windows FILETIME epoch offset from Unix epoch (1601-01-01 to 1970-01-01 in 100ns ticks).
const FILETIME_UNIX_DIFF_100NS: u64 = 116_444_736_000_000_000;

/// Win32 `FILETIME` (`#[repr(C)]`, 8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FILETIME {
    /// Low 32 bits of 100-nanosecond intervals since 1601-01-01.
    pub dw_low_date_time: u32,
    /// High 32 bits.
    pub dw_high_date_time: u32,
}

/// Win32 `SYSTEMTIME` (`#[repr(C)]`, 16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SYSTEMTIME {
    /// Year (1601..30827).
    pub w_year: u16,
    /// Month (1..=12).
    pub w_month: u16,
    /// Day of week (0 = Sunday .. 6 = Saturday).
    pub w_day_of_week: u16,
    /// Day of month (1..=31).
    pub w_day: u16,
    /// Hour (0..=23).
    pub w_hour: u16,
    /// Minute (0..=59).
    pub w_minute: u16,
    /// Second (0..=59).
    pub w_second: u16,
    /// Millisecond (0..=999).
    pub w_milliseconds: u16,
}

/// Win32 `WIN32_FIND_DATAW` (`#[repr(C)]`, 592 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WIN32_FIND_DATAW {
    pub dw_file_attributes: u32,
    pub ft_creation_time: FILETIME,
    pub ft_last_access_time: FILETIME,
    pub ft_last_write_time: FILETIME,
    pub n_file_size_high: u32,
    pub n_file_size_low: u32,
    pub dw_reserved0: u32,
    pub dw_reserved1: u32,
    pub c_file_name: [u16; 260],
    pub c_alternate_file_name: [u16; 14],
}

impl Default for WIN32_FIND_DATAW {
    fn default() -> Self {
        Self {
            dw_file_attributes: 0,
            ft_creation_time: FILETIME::default(),
            ft_last_access_time: FILETIME::default(),
            ft_last_write_time: FILETIME::default(),
            n_file_size_high: 0,
            n_file_size_low: 0,
            dw_reserved0: 0,
            dw_reserved1: 0,
            c_file_name: [0; 260],
            c_alternate_file_name: [0; 14],
        }
    }
}

/// Win32 `WIN32_FILE_ATTRIBUTE_DATA` (`#[repr(C)]`, 36 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct WIN32_FILE_ATTRIBUTE_DATA {
    pub dw_file_attributes: u32,
    pub ft_creation_time: FILETIME,
    pub ft_last_access_time: FILETIME,
    pub ft_last_write_time: FILETIME,
    pub n_file_size_high: u32,
    pub n_file_size_low: u32,
}

/// Win32 `MEMORYSTATUSEX` (`#[repr(C)]`, 64 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MEMORYSTATUSEX {
    pub dw_length: u32,
    pub dw_memory_load: u32,
    pub ull_total_phys: u64,
    pub ull_avail_phys: u64,
    pub ull_total_page_file: u64,
    pub ull_avail_page_file: u64,
    pub ull_total_virtual: u64,
    pub ull_avail_virtual: u64,
    pub ull_avail_extended_virtual: u64,
}

/// Win32 `GROUP_AFFINITY` (`#[repr(C)]`, 16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GROUP_AFFINITY {
    pub mask: usize,
    pub group: u16,
    pub reserved: [u16; 3],
}

/// Win32 `GUID` (`#[repr(C)]`, 16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GUID {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

struct FindSearchState {
    entries: Vec<(String, VfsMetadata)>,
    index: usize,
}

static FIND_HANDLES: LazyLock<Mutex<HashMap<isize, FindSearchState>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static NEXT_FIND_HANDLE: AtomicIsize = AtomicIsize::new(0x4000_0000);
static NEXT_PSM_REG: AtomicIsize = AtomicIsize::new(0x5000_0000);
static NEXT_BCRYPT_ALG: AtomicIsize = AtomicIsize::new(0x6000_0000);
static RNG_COUNTER: AtomicU64 = AtomicU64::new(1);

fn set_last_error(code: u32) {
    kernel_set_last_error(code);
}

unsafe fn read_cstr(ptr: *const u8) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut bytes = Vec::new();
    let mut i = 0usize;
    loop {
        // SAFETY: caller guarantees NUL-terminated string.
        let b = unsafe { *ptr.add(i) };
        if b == 0 {
            break;
        }
        bytes.push(b);
        i += 1;
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

unsafe fn read_wstr(ptr: *const u16) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut units = Vec::new();
    let mut i = 0usize;
    loop {
        // SAFETY: caller guarantees NUL-terminated wide string.
        let u = unsafe { *ptr.add(i) };
        if u == 0 {
            break;
        }
        units.push(u);
        i += 1;
    }
    String::from_utf16_lossy(&units)
}

fn current_filetime_u64() -> u64 {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let ticks = dur.as_secs().saturating_mul(10_000_000) + u64::from(dur.subsec_nanos() / 100);
    FILETIME_UNIX_DIFF_100NS.saturating_add(ticks)
}

fn u64_to_filetime(ticks: u64) -> FILETIME {
    FILETIME {
        dw_low_date_time: ticks as u32,
        dw_high_date_time: (ticks >> 32) as u32,
    }
}

fn filetime_to_u64(ft: FILETIME) -> u64 {
    (u64::from(ft.dw_high_date_time) << 32) | u64::from(ft.dw_low_date_time)
}

fn filetime_to_systemtime(ft: FILETIME) -> SYSTEMTIME {
    let ticks = filetime_to_u64(ft);
    let unix_ticks = ticks.saturating_sub(FILETIME_UNIX_DIFF_100NS);
    let secs = (unix_ticks / 10_000_000) as i64;
    let ms = ((unix_ticks % 10_000_000) / 10_000) as u16;
    let tm = timestamp_to_tm(secs).unwrap_or_default();
    SYSTEMTIME {
        w_year: (tm.tm_year + 1900) as u16,
        w_month: (tm.tm_mon + 1) as u16,
        w_day_of_week: tm.tm_wday as u16,
        w_day: tm.tm_mday as u16,
        w_hour: tm.tm_hour as u16,
        w_minute: tm.tm_min as u16,
        w_second: tm.tm_sec as u16,
        w_milliseconds: ms,
    }
}

fn fill_random_bytes(dst: &mut [u8]) {
    let state = RandomState::new();
    for chunk in dst.chunks_mut(8) {
        let mut h = state.build_hasher();
        h.write_u64(RNG_COUNTER.fetch_add(1, Ordering::Relaxed));
        h.write_u64(current_filetime_u64());
        let mut x = h.finish();
        // SplitMix64 finalizer for uniform bit distribution
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        let bytes = x.to_le_bytes();
        let n = chunk.len();
        chunk.copy_from_slice(&bytes[..n]);
    }
}

// --- Process / Thread / Library ---

nyxia_guest_fn! {
unsafe extern "win64" fn win64_set_process_priority_boost(
    _h_process: usize,
    _b_disable_priority_boost: i32,
) -> i32 {
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_process_id(_process: usize) -> u32 {
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_thread_priority(_h_thread: usize) -> i32 {
    0 // THREAD_PRIORITY_NORMAL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_open_thread(
    _desired_access: u32,
    _inherit_handle: i32,
    thread_id: u32,
) -> usize {
    set_last_error(ERROR_SUCCESS);
    (thread_id as usize) | 0x7000_0000
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_set_thread_priority(_h_thread: usize, _n_priority: i32) -> i32 {
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_suspend_thread(_h_thread: usize) -> u32 {
    set_last_error(ERROR_SUCCESS);
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_load_library_ex_a(
    lp_lib_file_name: *const u8,
    _h_file: usize,
    dw_flags: u32,
) -> usize {
    // SAFETY: forwards to `LoadLibraryA`.
    let res = unsafe { abi::win64_load_library_a(lp_lib_file_name) };
    crate::trace::record_hle_call(format!("LoadLibraryExA(flags={dw_flags:#x}) -> {res:#x}"));
    res
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_load_library_ex_w(
    lp_lib_file_name: *const u16,
    _h_file: usize,
    dw_flags: u32,
) -> usize {
    // SAFETY: forwards to `LoadLibraryW`.
    let res = unsafe { abi::win64_load_library_w(lp_lib_file_name) };
    crate::trace::record_hle_call(format!("LoadLibraryExW(flags={dw_flags:#x}) -> {res:#x}"));
    res
}
}

unsafe fn write_static_utf16_dir(path: &str, lp_buffer: *mut u16, u_size: u32) -> u32 {
    let units: Vec<u16> = path.encode_utf16().collect();
    let needed_with_nul = units.len() + 1;
    if lp_buffer.is_null() || (u_size as usize) < needed_with_nul {
        return needed_with_nul as u32;
    }
    // SAFETY: caller guarantees `lp_buffer` has space for `u_size` UTF-16 code units.
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), lp_buffer, units.len());
        *lp_buffer.add(units.len()) = 0;
    }
    units.len() as u32
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_system_directory_w(lp_buffer: *mut u16, u_size: u32) -> u32 {
    // SAFETY: caller guarantees `lp_buffer` validity per Win32 `GetSystemDirectoryW` contract.
    unsafe { write_static_utf16_dir("C:\\Windows\\System32", lp_buffer, u_size) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_windows_directory_w(lp_buffer: *mut u16, u_size: u32) -> u32 {
    // SAFETY: caller guarantees `lp_buffer` validity per Win32 `GetWindowsDirectoryW` contract.
    unsafe { write_static_utf16_dir("C:\\Windows", lp_buffer, u_size) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_current_thread_stack_limits(
    low_limit: *mut usize,
    high_limit: *mut usize,
) {
    let sp = (&raw const low_limit) as usize;
    if !low_limit.is_null() {
        // SAFETY: `low_limit` is non-null.
        unsafe { *low_limit = sp.saturating_sub(0x10_0000) };
    }
    if !high_limit.is_null() {
        // SAFETY: `high_limit` is non-null.
        unsafe { *high_limit = sp.saturating_add(0x1000) };
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_thread_group_affinity(
    _h_thread: usize,
    group_affinity: *mut GROUP_AFFINITY,
) -> i32 {
    if group_affinity.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `group_affinity` is non-null.
    unsafe {
        *group_affinity = GROUP_AFFINITY {
            mask: 0xFF,
            group: 0,
            reserved: [0; 3],
        };
    }
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_set_thread_group_affinity(
    _h_thread: usize,
    group_affinity: *const GROUP_AFFINITY,
    previous_group_affinity: *mut GROUP_AFFINITY,
) -> i32 {
    if group_affinity.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !previous_group_affinity.is_null() {
        // SAFETY: `previous_group_affinity` is non-null.
        unsafe {
            *previous_group_affinity = GROUP_AFFINITY {
                mask: 0xFF,
                group: 0,
                reserved: [0; 3],
            };
        }
    }
    1
}
}

// --- Filesystem & FindFirst/FindNext ---

nyxia_guest_fn! {
unsafe extern "win64" fn win64_create_directory_w(
    _lp_path_name: *const u16,
    _lp_security_attributes: *const c_void,
) -> i32 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_delete_file_w(_lp_file_name: *const u16) -> i32 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_remove_directory_w(_lp_path_name: *const u16) -> i32 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_move_file_ex_w(
    _lp_existing_file_name: *const u16,
    _lp_new_file_name: *const u16,
    _dw_flags: u32,
) -> i32 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_set_file_attributes_w(
    _lp_file_name: *const u16,
    _dw_file_attributes: u32,
) -> i32 {
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_flush_file_buffers(_h_file: usize) -> i32 {
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_set_end_of_file(_h_file: usize) -> i32 {
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_set_file_time(
    _h_file: usize,
    _lp_creation_time: *const FILETIME,
    _lp_last_access_time: *const FILETIME,
    _lp_last_write_time: *const FILETIME,
) -> i32 {
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_file_time(
    _h_file: usize,
    lp_creation_time: *mut FILETIME,
    lp_last_access_time: *mut FILETIME,
    lp_last_write_time: *mut FILETIME,
) -> i32 {
    let ft = u64_to_filetime(current_filetime_u64());
    if !lp_creation_time.is_null() {
        // SAFETY: non-null pointer.
        unsafe { *lp_creation_time = ft };
    }
    if !lp_last_access_time.is_null() {
        // SAFETY: non-null pointer.
        unsafe { *lp_last_access_time = ft };
    }
    if !lp_last_write_time.is_null() {
        // SAFETY: non-null pointer.
        unsafe { *lp_last_write_time = ft };
    }
    1
}
}

fn vfs_attributes(path: &str) -> Option<(u32, u64)> {
    let ctx = KernelContext::current()?;
    let vfs_path = translate_guest_path(path).ok()?;
    let meta = ctx.vfs().stat(&vfs_path).ok()?;
    let attrs = match meta.kind {
        VfsNodeKind::Directory => FILE_ATTRIBUTE_DIRECTORY,
        VfsNodeKind::File => FILE_ATTRIBUTE_NORMAL | FILE_ATTRIBUTE_READONLY,
    };
    Some((attrs, meta.size))
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_file_attributes_a(lp_file_name: *const u8) -> u32 {
    if lp_file_name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_FILE_ATTRIBUTES;
    }
    // SAFETY: caller guarantees NUL-terminated string.
    let path = unsafe { read_cstr(lp_file_name) };
    if let Some((attrs, _)) = vfs_attributes(&path) {
        set_last_error(ERROR_SUCCESS);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!("GetFileAttributesA(\"{path}\") -> {attrs:#x}"));
        }
        attrs
    } else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "GetFileAttributesA(\"{path}\") -> INVALID_FILE_ATTRIBUTES"
            ));
        }
        INVALID_FILE_ATTRIBUTES
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_file_attributes_w(lp_file_name: *const u16) -> u32 {
    if lp_file_name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_FILE_ATTRIBUTES;
    }
    // SAFETY: caller guarantees NUL-terminated wide string.
    let path = unsafe { read_wstr(lp_file_name) };
    if let Some((attrs, _)) = vfs_attributes(&path) {
        set_last_error(ERROR_SUCCESS);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!("GetFileAttributesW(\"{path}\") -> {attrs:#x}"));
        }
        attrs
    } else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "GetFileAttributesW(\"{path}\") -> INVALID_FILE_ATTRIBUTES"
            ));
        }
        INVALID_FILE_ATTRIBUTES
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_file_attributes_ex_w(
    lp_file_name: *const u16,
    _f_info_level_id: i32,
    lp_file_information: *mut WIN32_FILE_ATTRIBUTE_DATA,
) -> i32 {
    if lp_file_name.is_null() || lp_file_information.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: caller guarantees NUL-terminated wide string.
    let path = unsafe { read_wstr(lp_file_name) };
    let Some((attrs, size)) = vfs_attributes(&path) else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "GetFileAttributesExW(\"{path}\") -> 0 (not found)"
            ));
        }
        return 0;
    };
    let ft = u64_to_filetime(FILETIME_UNIX_DIFF_100NS);
    // SAFETY: `lp_file_information` is non-null.
    unsafe {
        *lp_file_information = WIN32_FILE_ATTRIBUTE_DATA {
            dw_file_attributes: attrs,
            ft_creation_time: ft,
            ft_last_access_time: ft,
            ft_last_write_time: ft,
            n_file_size_high: (size >> 32) as u32,
            n_file_size_low: size as u32,
        };
    }
    set_last_error(ERROR_SUCCESS);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "GetFileAttributesExW(\"{path}\") -> 1 (attrs={attrs:#x}, size={size})"
        ));
    }
    1
}
}

fn wildcard_match(pattern: &str, name: &str) -> bool {
    let p = pattern.to_ascii_lowercase();
    let n = name.to_ascii_lowercase();
    if p == "*" || p == "*.*" {
        return true;
    }
    if let Some(suffix) = p.strip_prefix('*') {
        return n.ends_with(suffix);
    }
    if let Some(prefix) = p.strip_suffix('*') {
        return n.starts_with(prefix);
    }
    p == n
}

fn write_find_data(out: &mut WIN32_FIND_DATAW, name: &str, meta: &VfsMetadata) {
    *out = WIN32_FIND_DATAW::default();
    out.dw_file_attributes = match meta.kind {
        VfsNodeKind::Directory => FILE_ATTRIBUTE_DIRECTORY,
        VfsNodeKind::File => FILE_ATTRIBUTE_NORMAL | FILE_ATTRIBUTE_READONLY,
    };
    let ft = u64_to_filetime(FILETIME_UNIX_DIFF_100NS);
    out.ft_creation_time = ft;
    out.ft_last_access_time = ft;
    out.ft_last_write_time = ft;
    out.n_file_size_high = (meta.size >> 32) as u32;
    out.n_file_size_low = meta.size as u32;
    for (i, unit) in name.encode_utf16().take(259).enumerate() {
        out.c_file_name[i] = unit;
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_find_first_file_w(
    lp_file_name: *const u16,
    lp_find_file_data: *mut WIN32_FIND_DATAW,
) -> isize {
    if lp_file_name.is_null() || lp_find_file_data.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return -1;
    }
    let Some(ctx) = KernelContext::current() else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return -1;
    };
    // SAFETY: caller guarantees NUL-terminated wide string.
    let raw = unsafe { read_wstr(lp_file_name) };
    let Ok(vfs_path) = translate_guest_path(&raw) else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return -1;
    };
    let (dir, pattern) = match vfs_path.rsplit_once('/') {
        Some((d, p)) => (d, p),
        None => ("", vfs_path.as_str()),
    };
    let Ok(dir_entries) = ctx.vfs().read_dir(dir) else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return -1;
    };
    let mut matched = Vec::new();
    for entry in dir_entries {
        if wildcard_match(pattern, &entry.name) {
            let full = if dir.is_empty() {
                entry.name.clone()
            } else {
                format!("{dir}/{}", entry.name)
            };
            if let Ok(meta) = ctx.vfs().stat(&full) {
                matched.push((entry.name, meta));
            }
        }
    }
    if matched.is_empty() {
        set_last_error(ERROR_FILE_NOT_FOUND);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!("FindFirstFileW(\"{raw}\") -> -1 (no match)"));
        }
        return -1;
    }
    // SAFETY: `lp_find_file_data` is non-null.
    unsafe { write_find_data(&mut *lp_find_file_data, &matched[0].0, &matched[0].1) };
    let handle = NEXT_FIND_HANDLE.fetch_add(1, Ordering::Relaxed);
    let count = matched.len();
    FIND_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(
            handle,
            FindSearchState {
                entries: matched,
                index: 1,
            },
        );
    set_last_error(ERROR_SUCCESS);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "FindFirstFileW(\"{raw}\") -> {handle:#x} (matches={count})"
        ));
    }
    handle
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_find_next_file_w(
    h_find_file: isize,
    lp_find_file_data: *mut WIN32_FIND_DATAW,
) -> i32 {
    if lp_find_file_data.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut guard = FIND_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.get_mut(&h_find_file) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if state.index >= state.entries.len() {
        set_last_error(ERROR_NO_MORE_FILES);
        return 0;
    }
    let (name, meta) = &state.entries[state.index];
    // SAFETY: `lp_find_file_data` is non-null.
    unsafe { write_find_data(&mut *lp_find_file_data, name, meta) };
    state.index += 1;
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_find_close(h_find_file: isize) -> i32 {
    let removed = FIND_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&h_find_file);
    i32::from(removed.is_some())
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_disk_free_space_ex_w(
    _lp_directory_name: *const u16,
    lp_free_bytes_available_to_caller: *mut u64,
    lp_total_number_of_bytes: *mut u64,
    lp_total_number_of_free_bytes: *mut u64,
) -> i32 {
    const TOTAL: u64 = 512 * 1024 * 1024 * 1024;
    const FREE: u64 = 256 * 1024 * 1024 * 1024;
    if !lp_free_bytes_available_to_caller.is_null() {
        // SAFETY: non-null pointer.
        unsafe { *lp_free_bytes_available_to_caller = FREE };
    }
    if !lp_total_number_of_bytes.is_null() {
        // SAFETY: non-null pointer.
        unsafe { *lp_total_number_of_bytes = TOTAL };
    }
    if !lp_total_number_of_free_bytes.is_null() {
        // SAFETY: non-null pointer.
        unsafe { *lp_total_number_of_free_bytes = FREE };
    }
    1
}
}

// --- Time ---

nyxia_guest_fn! {
unsafe extern "win64" fn win64_file_time_to_local_file_time(
    lp_file_time: *const FILETIME,
    lp_local_file_time: *mut FILETIME,
) -> i32 {
    if lp_file_time.is_null() || lp_local_file_time.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: non-null pointers.
    unsafe { *lp_local_file_time = *lp_file_time };
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_file_time_to_system_time(
    lp_file_time: *const FILETIME,
    lp_system_time: *mut SYSTEMTIME,
) -> i32 {
    if lp_file_time.is_null() || lp_system_time.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: non-null pointers.
    unsafe { *lp_system_time = filetime_to_systemtime(*lp_file_time) };
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_system_time_to_file_time(
    lp_system_time: *const SYSTEMTIME,
    lp_file_time: *mut FILETIME,
) -> i32 {
    if lp_system_time.is_null() || lp_file_time.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `lp_system_time` is non-null.
    let st = unsafe { &*lp_system_time };
    let mut tm = crate::ucrt::time::CrtTm {
        tm_sec: i32::from(st.w_second),
        tm_min: i32::from(st.w_minute),
        tm_hour: i32::from(st.w_hour),
        tm_mday: i32::from(st.w_day),
        tm_mon: i32::from(st.w_month.saturating_sub(1)),
        tm_year: i32::from(st.w_year) - 1900,
        tm_wday: 0,
        tm_yday: 0,
        tm_isdst: 0,
    };
    // Compute Unix seconds via _mkgmtime64 equivalent
    let y = i64::from(st.w_year);
    let m = i64::from(st.w_month);
    let d = i64::from(st.w_day);
    let y_adj = y - i64::from(m <= 2);
    let era = y_adj.div_euclid(400);
    let yoe = y_adj.rem_euclid(400);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    let secs = days * 86_400
        + i64::from(tm.tm_hour) * 3600
        + i64::from(tm.tm_min) * 60
        + i64::from(tm.tm_sec);
    let _ = &mut tm;
    let ticks = FILETIME_UNIX_DIFF_100NS
        .saturating_add((secs.max(0) as u64).saturating_mul(10_000_000))
        .saturating_add(u64::from(st.w_milliseconds) * 10_000);
    // SAFETY: `lp_file_time` is non-null.
    unsafe { *lp_file_time = u64_to_filetime(ticks) };
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_system_time(lp_system_time: *mut SYSTEMTIME) {
    if lp_system_time.is_null() {
        return;
    }
    let ft = u64_to_filetime(current_filetime_u64());
    // SAFETY: `lp_system_time` is non-null.
    unsafe { *lp_system_time = filetime_to_systemtime(ft) };
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_system_time_precise_as_file_time(
    lp_system_time_as_file_time: *mut FILETIME,
) {
    if lp_system_time_as_file_time.is_null() {
        return;
    }
    // SAFETY: non-null pointer.
    unsafe { *lp_system_time_as_file_time = u64_to_filetime(current_filetime_u64()) };
}
}

// --- Memory / SysInfo ---

nyxia_guest_fn! {
/// Clean-room `VirtualQueryEx` returning `MEMORY_BASIC_INFORMATION` (48 bytes on Win64).
unsafe extern "win64" fn win64_virtual_query_ex(
    _h_process: usize,
    lp_address: usize,
    lp_buffer: *mut usize,
    dw_length: usize,
) -> usize {
    const MBI_SIZE: usize = 48;
    if lp_buffer.is_null() || dw_length < MBI_SIZE {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let page_base = lp_address & !0xFFF;
    // SAFETY: `lp_buffer` has at least 48 bytes (6 `usize` slots on Win64).
    unsafe {
        *lp_buffer.add(0) = page_base; // BaseAddress
        *lp_buffer.add(1) = page_base; // AllocationBase
        *lp_buffer.add(2) = 0x04; // AllocationProtect = PAGE_READWRITE (u32) + pad
        *lp_buffer.add(3) = 0x1000; // RegionSize
        *lp_buffer.add(4) = 0x1000 | (0x04 << 32); // State = MEM_COMMIT, Protect = PAGE_READWRITE
        *lp_buffer.add(5) = 0x0002_0000; // Type = MEM_PRIVATE
    }
    MBI_SIZE
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_global_memory_status_ex(lp_buffer: *mut MEMORYSTATUSEX) -> i32 {
    if lp_buffer.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `lp_buffer` is non-null.
    unsafe {
        *lp_buffer = MEMORYSTATUSEX {
            dw_length: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
            dw_memory_load: 25,
            ull_total_phys: 16 * 1024 * 1024 * 1024,
            ull_avail_phys: 12 * 1024 * 1024 * 1024,
            ull_total_page_file: 16 * 1024 * 1024 * 1024,
            ull_avail_page_file: 12 * 1024 * 1024 * 1024,
            ull_total_virtual: 128 * 1024 * 1024 * 1024 * 1024,
            ull_avail_virtual: 127 * 1024 * 1024 * 1024 * 1024,
            ull_avail_extended_virtual: 0,
        };
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call("GlobalMemoryStatusEx() -> 1".to_string());
    }
    1
}
}

/// Win64 `SYSTEM_LOGICAL_PROCESSOR_INFORMATION` (`#[repr(C)]`, 32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct SystemLogicalProcessorInformation {
    processor_mask: usize,
    relationship: u32,
    _pad: u32,
    data: [u64; 2],
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_logical_processor_information(
    buffer: *mut u8,
    returned_length: *mut u32,
) -> i32 {
    if returned_length.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let required = std::mem::size_of::<SystemLogicalProcessorInformation>() as u32;
    // SAFETY: `returned_length` is non-null.
    let provided = unsafe { *returned_length };
    // SAFETY: `returned_length` is non-null.
    unsafe { *returned_length = required };
    if buffer.is_null() || provided < required {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let info = SystemLogicalProcessorInformation {
        processor_mask: 0xFF,
        relationship: 0, // RelationProcessorCore
        _pad: 0,
        data: [1, 0], // Flags = LTP_PC_SMT
    };
    // SAFETY: `buffer` is non-null and `provided >= required`.
    unsafe {
        std::ptr::write_unaligned(buffer.cast::<SystemLogicalProcessorInformation>(), info);
    }
    set_last_error(ERROR_SUCCESS);
    1
}
}

// --- Sync ---

nyxia_guest_fn! {
unsafe extern "win64" fn win64_create_event_w(
    _lp_event_attributes: *const c_void,
    b_manual_reset: i32,
    b_initial_state: i32,
    _lp_name: *const u16,
) -> usize {
    let Some(ctx) = KernelContext::current() else {
        return 0;
    };
    ctx.create_event(b_manual_reset != 0, b_initial_state != 0) as usize
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_create_semaphore_ex_w(
    _lp_semaphore_attributes: *const c_void,
    l_initial_count: i32,
    l_maximum_count: i32,
    _lp_name: *const u16,
    _dw_flags: u32,
    _dw_desired_access: u32,
) -> usize {
    let Some(ctx) = KernelContext::current() else {
        return 0;
    };
    ctx.create_semaphore(l_initial_count, l_maximum_count) as usize
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wait_for_single_object_ex(
    h_handle: usize,
    dw_milliseconds: u32,
    _b_alertable: i32,
) -> u32 {
    let Some(ctx) = KernelContext::current() else {
        return WAIT_FAILED;
    };
    ctx.wait_for_single_object(h_handle as u64, dw_milliseconds)
}
}

// --- Locale / Geo / Format / String ---

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_user_default_locale_name(
    lp_locale_name: *mut u16,
    cch_locale_name: i32,
) -> i32 {
    let name: [u16; 6] = [
        b'e' as u16,
        b'n' as u16,
        b'-' as u16,
        b'U' as u16,
        b'S' as u16,
        0,
    ];
    if lp_locale_name.is_null() || cch_locale_name <= 0 {
        return name.len() as i32;
    }
    if (cch_locale_name as usize) < name.len() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: bounds checked above.
    unsafe { std::ptr::copy_nonoverlapping(name.as_ptr(), lp_locale_name, name.len()) };
    name.len() as i32
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_user_default_geo_name(
    geo_name: *mut u16,
    geo_name_count: i32,
) -> i32 {
    let us: [u16; 3] = [b'U' as u16, b'S' as u16, 0];
    if geo_name.is_null() || geo_name_count <= 0 {
        return us.len() as i32;
    }
    if (geo_name_count as usize) < us.len() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: bounds checked above.
    unsafe { std::ptr::copy_nonoverlapping(us.as_ptr(), geo_name, us.len()) };
    us.len() as i32
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_locale_name_to_lcid(_lp_name: *const u16, _dw_flags: u32) -> u32 {
    0x0409 // en-US
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_lstrcmp_w(s1: *const u16, s2: *const u16) -> i32 {
    if s1.is_null() || s2.is_null() {
        return if s1 == s2 {
            0
        } else if s1.is_null() {
            -1
        } else {
            1
        };
    }
    let mut i = 0usize;
    loop {
        // SAFETY: caller guarantees NUL-terminated wide strings.
        let a = unsafe { *s1.add(i) };
        let b = unsafe { *s2.add(i) };
        if a != b || a == 0 {
            return (a as i32) - (b as i32);
        }
        i += 1;
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_format_message_a(
    _dw_flags: u32,
    _lp_source: *const c_void,
    dw_message_id: u32,
    _dw_language_id: u32,
    lp_buffer: *mut u8,
    n_size: u32,
    _arguments: *const c_void,
) -> u32 {
    if lp_buffer.is_null() || n_size == 0 {
        return 0;
    }
    let msg = format!("Win32 error {dw_message_id}");
    let bytes = msg.as_bytes();
    let copy_len = bytes.len().min((n_size as usize).saturating_sub(1));
    // SAFETY: bounds checked above.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), lp_buffer, copy_len);
        *lp_buffer.add(copy_len) = 0;
    }
    copy_len as u32
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_date_format_ex(
    _lp_locale_name: *const u16,
    _dw_flags: u32,
    lp_date: *const SYSTEMTIME,
    _lp_format: *const u16,
    lp_date_str: *mut u16,
    cch_date: i32,
    _lp_calendar: *const u16,
) -> i32 {
    let st = if lp_date.is_null() {
        filetime_to_systemtime(u64_to_filetime(current_filetime_u64()))
    } else {
        // SAFETY: non-null.
        unsafe { *lp_date }
    };
    let s = format!("{:04}-{:02}-{:02}\0", st.w_year, st.w_month, st.w_day);
    let utf16: Vec<u16> = s.encode_utf16().collect();
    if lp_date_str.is_null() || cch_date <= 0 {
        return utf16.len() as i32;
    }
    if (cch_date as usize) < utf16.len() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: bounds checked above.
    unsafe { std::ptr::copy_nonoverlapping(utf16.as_ptr(), lp_date_str, utf16.len()) };
    utf16.len() as i32
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_time_format_ex(
    _lp_locale_name: *const u16,
    _dw_flags: u32,
    lp_time: *const SYSTEMTIME,
    _lp_format: *const u16,
    lp_time_str: *mut u16,
    cch_time: i32,
) -> i32 {
    let st = if lp_time.is_null() {
        filetime_to_systemtime(u64_to_filetime(current_filetime_u64()))
    } else {
        // SAFETY: non-null.
        unsafe { *lp_time }
    };
    let s = format!("{:02}:{:02}:{:02}\0", st.w_hour, st.w_minute, st.w_second);
    let utf16: Vec<u16> = s.encode_utf16().collect();
    if lp_time_str.is_null() || cch_time <= 0 {
        return utf16.len() as i32;
    }
    if (cch_time as usize) < utf16.len() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: bounds checked above.
    unsafe { std::ptr::copy_nonoverlapping(utf16.as_ptr(), lp_time_str, utf16.len()) };
    utf16.len() as i32
}
}

// --- PSM / WER / Named Pipes ---

nyxia_guest_fn! {
unsafe extern "win64" fn win64_register_app_notification(
    _routine: usize,
    _context: *mut c_void,
    registration: *mut isize,
) -> u32 {
    if registration.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    // SAFETY: `registration` is non-null.
    unsafe { *registration = NEXT_PSM_REG.fetch_add(1, Ordering::Relaxed) };
    ERROR_SUCCESS
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_unregister_app_notification(_registration: isize) -> u32 {
    ERROR_SUCCESS
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wer_register_file(
    _pwz_file: *const u16,
    _reg_file_type: i32,
    _dw_flags: u32,
) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_set_named_pipe_handle_state(
    _h_named_pipe: usize,
    _lp_mode: *const u32,
    _lp_max_collection_count: *const u32,
    _lp_collect_data_timeout: *const u32,
) -> i32 {
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wait_named_pipe_w(
    _lp_named_pipe_name: *const u16,
    _n_time_out: u32,
) -> i32 {
    set_last_error(ERROR_FILE_NOT_FOUND);
    0
}
}

// --- COM (`ole32` / `combase` / `api-ms-win-core-com-*`) ---

nyxia_guest_fn! {
unsafe extern "win64" fn win64_co_initialize_ex(
    _pv_reserved: *mut c_void,
    _dw_co_init: u32,
) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_co_uninitialize() {}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_co_task_mem_free(pv: *mut c_void) {
    if !pv.is_null() {
        abi::win64_heap_free(abi::win64_get_process_heap(), 0, pv as usize);
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_co_create_guid(pguid: *mut GUID) -> i32 {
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
unsafe extern "win64" fn win64_prop_variant_clear(pvar: *mut u8) -> i32 {
    if pvar.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `PROPVARIANT` is 24 bytes on Win64.
    unsafe { std::ptr::write_bytes(pvar, 0, 24) };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_string_from_guid2(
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
unsafe extern "win64" fn win64_reg_open_key_w(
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
unsafe extern "win64" fn win64_reg_query_value_ex_w(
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
unsafe extern "win64" fn win64_reg_close_key(_h_key: usize) -> i32 {
    ERROR_SUCCESS as i32
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_reg_open_key_ex_w(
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

// ============================================================================
// Milestone 6J: Console / Debug / Exceptions (11)
// ============================================================================

/// Win32 `COORD` (`#[repr(C)]`, 4 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct COORD {
    /// Horizontal coordinate.
    pub x: i16,
    /// Vertical coordinate.
    pub y: i16,
}

/// Win32 `SMALL_RECT` (`#[repr(C)]`, 8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SMALL_RECT {
    /// Left edge.
    pub left: i16,
    /// Top edge.
    pub top: i16,
    /// Right edge.
    pub right: i16,
    /// Bottom edge.
    pub bottom: i16,
}

/// Win32 `CONSOLE_SCREEN_BUFFER_INFO` (`#[repr(C)]`, 22 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CONSOLE_SCREEN_BUFFER_INFO {
    /// Size of the screen buffer in character cells.
    pub dw_size: COORD,
    /// Cursor position.
    pub dw_cursor_position: COORD,
    /// Character attributes.
    pub w_attributes: u16,
    /// Window rectangle.
    pub sr_window: SMALL_RECT,
    /// Maximum window size.
    pub dw_maximum_window_size: COORD,
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_console_screen_buffer_info(
    _h_console_output: usize,
    lp_console_screen_buffer_info: *mut CONSOLE_SCREEN_BUFFER_INFO,
) -> i32 {
    if lp_console_screen_buffer_info.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Caller guarantees writable `CONSOLE_SCREEN_BUFFER_INFO`.
    unsafe {
        *lp_console_screen_buffer_info = CONSOLE_SCREEN_BUFFER_INFO {
            dw_size: COORD { x: 80, y: 25 },
            dw_cursor_position: COORD { x: 0, y: 0 },
            w_attributes: 0x07,
            sr_window: SMALL_RECT {
                left: 0,
                top: 0,
                right: 79,
                bottom: 24,
            },
            dw_maximum_window_size: COORD { x: 80, y: 25 },
        };
    }
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_console_window() -> usize {
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_debug_break() {
    set_last_error(ERROR_SUCCESS);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_add_vectored_exception_handler(first: u32, handler: usize) -> usize {
    if handler == 0 {
        return 0;
    }
    let handle =
        crate::exception_dispatch::register_vectored_exception_handler(first != 0, handler);
    if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::Exception) {
        crate::trace::record_hle_call(format!(
            "AddVectoredExceptionHandler(first={first}, handler={handler:#x}) -> {handle:#x}"
        ));
    }
    handle
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_remove_vectored_exception_handler(handle: usize) -> u32 {
    if handle == 0 {
        return 0;
    }
    let removed = crate::exception_dispatch::unregister_vectored_exception_handler(handle);
    let result = u32::from(removed);
    if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::Exception) {
        crate::trace::record_hle_call(format!(
            "RemoveVectoredExceptionHandler(handle={handle:#x}) -> {result}"
        ));
    }
    result
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_raise_exception(
    dw_exception_code: u32,
    dw_exception_flags: u32,
    n_number_of_arguments: u32,
    lp_arguments: *const usize,
) {
    if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::Exception) {
        crate::trace::record_hle_call(format!(
            "RaiseException(code={dw_exception_code:#x}, flags={dw_exception_flags:#x}, argc={n_number_of_arguments})"
        ));
    }
    // SAFETY: Guest `RaiseException` arguments follow the documented pointer contract; on
    // Windows x86-64 readability is validated before copying.
    let _disposition = unsafe {
        crate::exception_dispatch::dispatch_synthetic_raise_exception(
            dw_exception_code,
            dw_exception_flags,
            n_number_of_arguments,
            lp_arguments,
        )
    };
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_raise_fail_fast_exception(
    _p_exception_record: *const c_void,
    _p_context_record: *const c_void,
    dw_flags: u32,
) {
    if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::Exception) {
        crate::trace::record_hle_call(format!("RaiseFailFastException(flags={dw_flags:#x})"));
    }
    // Offline/test-safe: never abort the host process.
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_rtl_capture_stack_back_trace(
    _frames_to_skip: u32,
    _frames_to_capture: u32,
    _back_trace: *mut usize,
    back_trace_hash: *mut u32,
) -> u16 {
    if !back_trace_hash.is_null() {
        // SAFETY: Caller guarantees `back_trace_hash` is writable.
        unsafe { *back_trace_hash = 0 };
    }
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_rtl_pc_to_file_header(
    pc_value: usize,
    base_of_image: *mut usize,
) -> usize {
    let base = crate::seh::lookup_module_base_for_pc(pc_value).unwrap_or(0);
    if !base_of_image.is_null() {
        // SAFETY: Caller guarantees `base_of_image` is writable.
        unsafe { *base_of_image = base };
    }
    base
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_rtl_unwind(
    _target_frame: *mut c_void,
    _target_ip: *mut c_void,
    _exception_record: *mut c_void,
    _return_value: *mut c_void,
) {
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_rtl_unwind_ex(
    _target_frame: *mut c_void,
    _target_ip: *mut c_void,
    _exception_record: *mut c_void,
    _return_value: *mut c_void,
    _context_record: *mut c_void,
    _history_table: *mut c_void,
) {
}
}

// ============================================================================
// Milestone 6J: Files / Handles / Heap (11)
// ============================================================================

/// Win32 `BY_HANDLE_FILE_INFORMATION` (`#[repr(C)]`, 52 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BY_HANDLE_FILE_INFORMATION {
    /// File attributes bitmask.
    pub dw_file_attributes: u32,
    /// Creation time.
    pub ft_creation_time: FILETIME,
    /// Last access time.
    pub ft_last_access_time: FILETIME,
    /// Last write time.
    pub ft_last_write_time: FILETIME,
    /// Volume serial number.
    pub dw_volume_serial_number: u32,
    /// High 32 bits of file size.
    pub n_file_size_high: u32,
    /// Low 32 bits of file size.
    pub n_file_size_low: u32,
    /// Number of links.
    pub n_number_of_links: u32,
    /// High 32 bits of file index.
    pub n_file_index_high: u32,
    /// Low 32 bits of file index.
    pub n_file_index_low: u32,
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_find_first_file_ex_w(
    lp_file_name: *const u16,
    _f_info_level_id: u32,
    lp_find_file_data: *mut WIN32_FIND_DATAW,
    _f_search_op: u32,
    _lp_search_filter: *mut c_void,
    _dw_additional_flags: u32,
) -> isize {
    unsafe { win64_find_first_file_w(lp_file_name, lp_find_file_data) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_file_information_by_handle(
    h_file: u64,
    lp_file_information: *mut BY_HANDLE_FILE_INFORMATION,
) -> i32 {
    if lp_file_information.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(ctx) = KernelContext::current() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    match ctx
        .handles()
        .get_file(HleHandle::from_raw(h_file))
        .map(|state| state.size)
    {
        Ok(size) => {
            let ft = u64_to_filetime(current_filetime_u64());
            // SAFETY: Caller guarantees `lp_file_information` is writable.
            unsafe {
                *lp_file_information = BY_HANDLE_FILE_INFORMATION {
                    dw_file_attributes: FILE_ATTRIBUTE_NORMAL | FILE_ATTRIBUTE_READONLY,
                    ft_creation_time: ft,
                    ft_last_access_time: ft,
                    ft_last_write_time: ft,
                    dw_volume_serial_number: 0x4E59_5831,
                    n_file_size_high: (size >> 32) as u32,
                    n_file_size_low: size as u32,
                    n_number_of_links: 1,
                    n_file_index_high: (h_file >> 32) as u32,
                    n_file_index_low: h_file as u32,
                };
            }
            set_last_error(ERROR_SUCCESS);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "GetFileInformationByHandle(h={h_file:#x}) -> 1 (size={size})"
                ));
            }
            1
        }
        Err(_) => {
            set_last_error(ERROR_INVALID_HANDLE);
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "GetFileInformationByHandle(h={h_file:#x}) -> 0"
                ));
            }
            0
        }
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_create_file2(
    lp_file_name: *const u16,
    dw_desired_access: u32,
    dw_share_mode: u32,
    dw_creation_disposition: u32,
    _p_create_ex_params: *const c_void,
) -> u64 {
    let handle = unsafe {
        abi::win64_create_file_w(
            lp_file_name,
            dw_desired_access,
            dw_share_mode,
            0,
            dw_creation_disposition,
            0,
            0,
        )
    };
    crate::trace::record_hle_call(format!(
        "CreateFile2(access={dw_desired_access:#x}, share={dw_share_mode:#x}, disp={dw_creation_disposition}) -> {handle:#x}"
    ));
    handle
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_temp_path_w(n_buffer_length: u32, lp_buffer: *mut u16) -> u32 {
    const TEMP_PATH: &str = "T:\\Temp\\";
    let units: Vec<u16> = TEMP_PATH.encode_utf16().collect();
    let needed = (units.len() + 1) as u32;
    if lp_buffer.is_null() || n_buffer_length < needed {
        set_last_error(ERROR_SUCCESS);
        return needed;
    }
    // SAFETY: Caller guarantees `lp_buffer` has `n_buffer_length >= needed` `u16` elements.
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), lp_buffer, units.len());
        *lp_buffer.add(units.len()) = 0;
    }
    set_last_error(ERROR_SUCCESS);
    units.len() as u32
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_copy_file2(
    _pwsz_existing_file_name: *const u16,
    _pwsz_new_file_name: *const u16,
    _p_extended_parameters: *const c_void,
) -> i32 {
    // Read-only VFS sandbox: never touch host disk.
    0x8007_0005u32 as i32 // HRESULT_FROM_WIN32(ERROR_ACCESS_DENIED)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_create_hard_link_w(
    _lp_file_name: *const u16,
    _lp_existing_file_name: *const u16,
    _lp_security_attributes: *mut c_void,
) -> i32 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_create_symbolic_link_w(
    _lp_symlink_file_name: *const u16,
    _lp_target_file_name: *const u16,
    _dw_flags: u32,
) -> u8 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_set_file_pointer(
    h_file: u64,
    l_distance_to_move: i32,
    lp_distance_to_move_high: *mut i32,
    dw_move_method: u32,
) -> u32 {
    const INVALID_SET_FILE_POINTER: u32 = 0xFFFF_FFFF;
    let Some(ctx) = KernelContext::current() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return INVALID_SET_FILE_POINTER;
    };
    let distance = if lp_distance_to_move_high.is_null() {
        i64::from(l_distance_to_move)
    } else {
        // SAFETY: Caller guarantees `lp_distance_to_move_high` is readable and writable.
        let high = unsafe { *lp_distance_to_move_high };
        (i64::from(high) << 32) | i64::from(l_distance_to_move as u32)
    };
    match ctx.set_file_pointer_ex(h_file, distance, dw_move_method) {
        Ok(pos) => {
            if !lp_distance_to_move_high.is_null() {
                // SAFETY: Checked non-null above.
                unsafe { *lp_distance_to_move_high = (pos >> 32) as i32 };
            }
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "SetFilePointer(h={h_file:#x}, dist={distance}, method={dw_move_method}) -> {pos}"
                ));
            }
            pos as u32
        }
        Err(_) => {
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "SetFilePointer(h={h_file:#x}, dist={distance}, method={dw_move_method}) -> INVALID"
                ));
            }
            INVALID_SET_FILE_POINTER
        }
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_duplicate_handle(
    _h_source_process_handle: u64,
    h_source_handle: u64,
    _h_target_process_handle: u64,
    lp_target_handle: *mut u64,
    _dw_desired_access: u32,
    _b_inherit_handle: i32,
    dw_options: u32,
) -> i32 {
    const DUPLICATE_CLOSE_SOURCE: u32 = 0x0000_0001;
    const CURRENT_PROCESS_PSEUDO: u64 = u64::MAX;
    const CURRENT_THREAD_PSEUDO: u64 = u64::MAX - 1;

    if lp_target_handle.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(ctx) = KernelContext::current() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };

    if h_source_handle == CURRENT_PROCESS_PSEUDO || h_source_handle == CURRENT_THREAD_PSEUDO {
        // SAFETY: Checked non-null above.
        unsafe { *lp_target_handle = h_source_handle };
        set_last_error(ERROR_SUCCESS);
        return 1;
    }

    let h = HleHandle::from_raw(h_source_handle);
    let handles = ctx.handles();
    let dup = if let Ok(ev) = handles.get_event(h) {
        Some(handles.insert_event(ev).raw())
    } else if let Ok(sem) = handles.get_semaphore(h) {
        Some(handles.insert_semaphore(sem).raw())
    } else if let Ok(mtx) = handles.get_mutex(h) {
        Some(handles.insert_mutex(mtx).raw())
    } else if let Ok(th) = handles.get_thread(h) {
        Some(handles.insert_thread(th).raw())
    } else if let Ok(file) = handles.get_file(h) {
        Some(handles.insert_file(file).raw())
    } else {
        None
    };

    let Some(new_raw) = dup else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if (dw_options & DUPLICATE_CLOSE_SOURCE) != 0 {
        let _ = handles.close(h);
    }
    // SAFETY: Checked non-null above.
    unsafe { *lp_target_handle = new_raw };
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_local_alloc(u_flags: u32, u_bytes: usize) -> usize {
    const LMEM_ZEROINIT: u32 = 0x0040;
    let heap_flags = if (u_flags & LMEM_ZEROINIT) != 0 {
        HEAP_ZERO_MEMORY
    } else {
        0
    };
    abi::win64_heap_alloc(abi::win64_get_process_heap(), heap_flags, u_bytes.max(1))
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_global_free(h_mem: usize) -> usize {
    if h_mem == 0 {
        return 0;
    }
    let ok = abi::win64_heap_free(abi::win64_get_process_heap(), 0, h_mem);
    if ok != 0 { 0 } else { h_mem }
}
}

// ============================================================================
// Milestone 6J: Interlocked SList (4)
// ============================================================================

/// Win64 `SLIST_ENTRY` (`#[repr(C)]`).
#[repr(C)]
pub struct SListEntry {
    /// Pointer to the next entry in the singly linked list.
    pub next: *mut SListEntry,
}

/// Win64 `SLIST_HEADER` (`#[repr(C)]`, 16 bytes).
#[repr(C)]
pub struct SListHeader {
    /// Head entry pointer.
    pub head: *mut SListEntry,
    /// Number of entries currently in the list.
    pub depth: u16,
    /// Monotonic sequence counter.
    pub sequence: u16,
    /// Reserved alignment padding.
    pub reserved: u32,
}

static SLIST_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

nyxia_guest_fn! {
unsafe extern "win64" fn win64_interlocked_push_entry_slist(
    list_head: *mut SListHeader,
    list_entry: *mut SListEntry,
) -> *mut SListEntry {
    if list_head.is_null() || list_entry.is_null() {
        return std::ptr::null_mut();
    }
    let _guard = SLIST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: Protected by `SLIST_LOCK`; caller guarantees valid pointers.
    unsafe {
        let old_head = (*list_head).head;
        (*list_entry).next = old_head;
        (*list_head).head = list_entry;
        (*list_head).depth = (*list_head).depth.wrapping_add(1);
        (*list_head).sequence = (*list_head).sequence.wrapping_add(1);
        old_head
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_interlocked_pop_entry_slist(
    list_head: *mut SListHeader,
) -> *mut SListEntry {
    if list_head.is_null() {
        return std::ptr::null_mut();
    }
    let _guard = SLIST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: Protected by `SLIST_LOCK`; caller guarantees valid pointer.
    unsafe {
        let first = (*list_head).head;
        if first.is_null() {
            return std::ptr::null_mut();
        }
        (*list_head).head = (*first).next;
        (*list_head).depth = (*list_head).depth.saturating_sub(1);
        (*list_head).sequence = (*list_head).sequence.wrapping_add(1);
        first
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_interlocked_flush_slist(
    list_head: *mut SListHeader,
) -> *mut SListEntry {
    if list_head.is_null() {
        return std::ptr::null_mut();
    }
    let _guard = SLIST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: Protected by `SLIST_LOCK`; caller guarantees valid pointer.
    unsafe {
        let first = (*list_head).head;
        (*list_head).head = std::ptr::null_mut();
        (*list_head).depth = 0;
        (*list_head).sequence = (*list_head).sequence.wrapping_add(1);
        first
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_query_depth_slist(list_head: *const SListHeader) -> u16 {
    if list_head.is_null() {
        return 0;
    }
    let _guard = SLIST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: Protected by `SLIST_LOCK`; caller guarantees valid pointer.
    unsafe { (*list_head).depth }
}
}

// ============================================================================
// Milestone 6J: Loader / Resources / Locale / Strings (12)
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn win64_disable_thread_library_calls(_h_lib_module: usize) -> i32 {
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_find_resource_ex_w(
    _h_module: usize,
    _lp_type: *const u16,
    _lp_name: *const u16,
    _w_language: u16,
) -> usize {
    const ERROR_RESOURCE_DATA_NOT_FOUND: u32 = 1812;
    set_last_error(ERROR_RESOURCE_DATA_NOT_FOUND);
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_load_resource(_h_module: usize, _h_res_info: usize) -> usize {
    set_last_error(ERROR_INVALID_HANDLE);
    0
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_format_message_w(
    dw_flags: u32,
    lp_source: *const c_void,
    dw_message_id: u32,
    _dw_language_id: u32,
    lp_buffer: *mut u16,
    n_size: u32,
    _arguments: *const c_void,
) -> u32 {
    const FORMAT_MESSAGE_ALLOCATE_BUFFER: u32 = 0x0000_0100;
    const FORMAT_MESSAGE_FROM_STRING: u32 = 0x0000_0400;

    if lp_buffer.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let msg = if (dw_flags & FORMAT_MESSAGE_FROM_STRING) != 0 && !lp_source.is_null() {
        unsafe { read_wstr(lp_source.cast::<u16>()) }
    } else {
        format!("Error 0x{dw_message_id:08X}")
    };
    let units: Vec<u16> = msg.encode_utf16().collect();
    if (dw_flags & FORMAT_MESSAGE_ALLOCATE_BUFFER) != 0 {
        let byte_len = (units.len() + 1) * std::mem::size_of::<u16>();
        let ptr = unsafe { win64_local_alloc(0x0040, byte_len) } as *mut u16;
        if ptr.is_null() {
            return 0;
        }
        // SAFETY: Newly allocated buffer of `units.len() + 1` `u16` elements.
        unsafe {
            std::ptr::copy_nonoverlapping(units.as_ptr(), ptr, units.len());
            *ptr.add(units.len()) = 0;
            *(lp_buffer as *mut *mut u16) = ptr;
        }
        set_last_error(ERROR_SUCCESS);
        return units.len() as u32;
    }
    if n_size == 0 {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let max_chars = (n_size as usize).saturating_sub(1);
    let copy_len = units.len().min(max_chars);
    // SAFETY: Caller guarantees `lp_buffer` has `n_size` `u16` elements.
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), lp_buffer, copy_len);
        *lp_buffer.add(copy_len) = 0;
    }
    set_last_error(ERROR_SUCCESS);
    copy_len as u32
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_user_default_ui_language() -> u16 {
    0x0409 // en-US
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_locale_info_ex(
    lp_locale_name: *const u16,
    lc_type: u32,
    lp_lc_data: *mut u16,
    cch_data: i32,
) -> i32 {
    const LOCALE_RETURN_NUMBER: u32 = 0x2000_0000;
    const LOCALE_ILANGUAGE: u32 = 0x0001;
    const LOCALE_SDECIMAL: u32 = 0x000E;
    const LOCALE_STHOUSAND: u32 = 0x000F;
    const LOCALE_SISO639LANGNAME: u32 = 0x0059;
    const LOCALE_SISO3166CTRYNAME: u32 = 0x005A;
    const LOCALE_SNAME: u32 = 0x005C;

    if cch_data < 0 || (cch_data > 0 && lp_lc_data.is_null()) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }

    let base_type = lc_type & 0x0FFF_FFFF;
    if (lc_type & LOCALE_RETURN_NUMBER) != 0 {
        if cch_data == 0 {
            set_last_error(ERROR_SUCCESS);
            return 2;
        }
        if cch_data < 2 {
            set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        let val: u32 = match base_type {
            LOCALE_ILANGUAGE => 0x0409,
            _ => 0,
        };
        // SAFETY: `cch_data >= 2` gives 4 bytes at `lp_lc_data`.
        unsafe { std::ptr::write_unaligned(lp_lc_data.cast::<u32>(), val) };
        set_last_error(ERROR_SUCCESS);
        return 2;
    }

    let locale = if lp_locale_name.is_null() {
        "en-US".to_string()
    } else {
        unsafe { read_wstr(lp_locale_name) }
    };
    let text = match base_type {
        LOCALE_SNAME => {
            if locale.is_empty() {
                ""
            } else {
                "en-US"
            }
        }
        LOCALE_SISO639LANGNAME => "en",
        LOCALE_SISO3166CTRYNAME => "US",
        LOCALE_SDECIMAL => ".",
        LOCALE_STHOUSAND => ",",
        LOCALE_ILANGUAGE => "0409",
        _ => "en-US",
    };

    let units: Vec<u16> = text.encode_utf16().collect();
    let needed = (units.len() + 1) as i32;
    if cch_data == 0 {
        set_last_error(ERROR_SUCCESS);
        return needed;
    }
    if cch_data < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: Caller guarantees `lp_lc_data` has `cch_data >= needed` `u16` elements.
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), lp_lc_data, units.len());
        *lp_lc_data.add(units.len()) = 0;
    }
    set_last_error(ERROR_SUCCESS);
    needed
}
}

unsafe fn read_utf16_slice(ptr: *const u16, count: i32) -> (Vec<u16>, bool) {
    if count < 0 {
        let mut units = Vec::new();
        let mut i = 0usize;
        loop {
            // SAFETY: Caller guarantees NUL-terminated string when `count < 0`.
            let u = unsafe { *ptr.add(i) };
            if u == 0 {
                break;
            }
            units.push(u);
            i += 1;
        }
        (units, true)
    } else {
        // SAFETY: Caller guarantees `count` readable `u16` elements.
        let slice = unsafe { std::slice::from_raw_parts(ptr, count as usize) };
        (slice.to_vec(), false)
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_lc_map_string_ex(
    _lp_locale_name: *const u16,
    dw_map_flags: u32,
    lp_src_str: *const u16,
    cch_src: i32,
    lp_dest_str: *mut u16,
    cch_dest: i32,
    _lp_version_information: *mut c_void,
    _lp_reserved: *mut c_void,
    _sort_handle: usize,
) -> i32 {
    const LCMAP_LOWERCASE: u32 = 0x0000_0100;
    const LCMAP_UPPERCASE: u32 = 0x0000_0200;

    if lp_src_str.is_null() || cch_src == 0 || cch_dest < 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let (src_units, has_nul) = unsafe { read_utf16_slice(lp_src_str, cch_src) };
    let src_str = String::from_utf16_lossy(&src_units);
    let mapped = if (dw_map_flags & LCMAP_LOWERCASE) != 0 {
        src_str.to_lowercase()
    } else if (dw_map_flags & LCMAP_UPPERCASE) != 0 {
        src_str.to_uppercase()
    } else {
        src_str
    };
    let mut out_units: Vec<u16> = mapped.encode_utf16().collect();
    if has_nul {
        out_units.push(0);
    }
    let needed = out_units.len() as i32;
    if cch_dest == 0 {
        set_last_error(ERROR_SUCCESS);
        return needed;
    }
    if lp_dest_str.is_null() || cch_dest < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: Caller guarantees `lp_dest_str` has `cch_dest >= needed` `u16` elements.
    unsafe { std::ptr::copy_nonoverlapping(out_units.as_ptr(), lp_dest_str, out_units.len()) };
    set_last_error(ERROR_SUCCESS);
    needed
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_compare_string_ex(
    _lp_locale_name: *const u16,
    dw_cmp_flags: u32,
    lp_string1: *const u16,
    cch_count1: i32,
    lp_string2: *const u16,
    cch_count2: i32,
    _lp_version_information: *mut c_void,
    _lp_reserved: *mut c_void,
    _l_param: usize,
) -> i32 {
    const NORM_IGNORECASE: u32 = 0x0000_0001;
    const LINGUISTIC_IGNORECASE: u32 = 0x0000_0010;
    const CSTR_LESS_THAN: i32 = 1;
    const CSTR_EQUAL: i32 = 2;
    const CSTR_GREATER_THAN: i32 = 3;

    if lp_string1.is_null() || lp_string2.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let (u1, _) = unsafe { read_utf16_slice(lp_string1, cch_count1) };
    let (u2, _) = unsafe { read_utf16_slice(lp_string2, cch_count2) };
    let s1 = String::from_utf16_lossy(&u1);
    let s2 = String::from_utf16_lossy(&u2);
    let ignore_case = (dw_cmp_flags & (NORM_IGNORECASE | LINGUISTIC_IGNORECASE)) != 0;
    let ord = if ignore_case {
        s1.to_lowercase().cmp(&s2.to_lowercase())
    } else {
        s1.cmp(&s2)
    };
    set_last_error(ERROR_SUCCESS);
    match ord {
        std::cmp::Ordering::Less => CSTR_LESS_THAN,
        std::cmp::Ordering::Equal => CSTR_EQUAL,
        std::cmp::Ordering::Greater => CSTR_GREATER_THAN,
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_string_type_w(
    dw_info_type: u32,
    lp_src_str: *const u16,
    cch_src: i32,
    lp_char_type: *mut u16,
) -> i32 {
    const CT_CTYPE1: u32 = 0x0001;
    const C1_UPPER: u16 = 0x0001;
    const C1_LOWER: u16 = 0x0002;
    const C1_DIGIT: u16 = 0x0004;
    const C1_SPACE: u16 = 0x0008;
    const C1_PUNCT: u16 = 0x0010;
    const C1_CNTRL: u16 = 0x0020;
    const C1_BLANK: u16 = 0x0040;
    const C1_XDIGIT: u16 = 0x0080;
    const C1_ALPHA: u16 = 0x0100;

    if lp_src_str.is_null() || lp_char_type.is_null() || cch_src == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let (units, has_nul) = unsafe { read_utf16_slice(lp_src_str, cch_src) };
    let total = units.len() + usize::from(has_nul);
    for i in 0..total {
        let code = if i < units.len() { units[i] } else { 0 };
        let val = if dw_info_type == CT_CTYPE1 {
            let mut flags = 0u16;
            if let Some(ch) = char::from_u32(u32::from(code)) {
                if ch.is_uppercase() {
                    flags |= C1_UPPER | C1_ALPHA;
                }
                if ch.is_lowercase() {
                    flags |= C1_LOWER | C1_ALPHA;
                }
                if ch.is_alphabetic() {
                    flags |= C1_ALPHA;
                }
                if ch.is_ascii_digit() {
                    flags |= C1_DIGIT | C1_XDIGIT;
                } else if ch.is_ascii_hexdigit() {
                    flags |= C1_XDIGIT;
                }
                if ch.is_whitespace() {
                    flags |= C1_SPACE;
                    if ch == ' ' || ch == '\t' {
                        flags |= C1_BLANK;
                    }
                }
                if ch.is_control() {
                    flags |= C1_CNTRL;
                }
                if ch.is_ascii_punctuation() {
                    flags |= C1_PUNCT;
                }
            }
            flags
        } else {
            0
        };
        // SAFETY: Caller guarantees `lp_char_type` has `total` writable `u16` elements.
        unsafe { *lp_char_type.add(i) = val };
    }
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_string_type_ex_w(
    _locale: u32,
    dw_info_type: u32,
    lp_src_str: *const u16,
    cch_src: i32,
    lp_char_type: *mut u16,
) -> i32 {
    unsafe { win64_get_string_type_w(dw_info_type, lp_src_str, cch_src, lp_char_type) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_lstrcmpi_w(lp_string1: *const u16, lp_string2: *const u16) -> i32 {
    let s1 = unsafe { read_wstr(lp_string1) }.to_lowercase();
    let s2 = unsafe { read_wstr(lp_string2) }.to_lowercase();
    match s1.cmp(&s2) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_lstrlen_w(lp_string: *const u16) -> i32 {
    if lp_string.is_null() {
        return 0;
    }
    let mut len = 0i32;
    loop {
        // SAFETY: Caller guarantees NUL-terminated wide string.
        if unsafe { *lp_string.add(len as usize) } == 0 {
            break;
        }
        len = len.saturating_add(1);
    }
    len
}
}

// ============================================================================
// Milestone 6J: Process / Env / Sync / SysInfo (18)
// ============================================================================

static VIRTUAL_ENV: LazyLock<Mutex<HashMap<String, String>>> = LazyLock::new(|| {
    let mut map = HashMap::new();
    map.insert("NYXIA".to_string(), "1".to_string());
    Mutex::new(map)
});

fn lookup_virtual_env(name: &str) -> Option<String> {
    let map = VIRTUAL_ENV.lock().unwrap_or_else(|e| e.into_inner());
    map.iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.clone())
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_environment_variable_a(
    lp_name: *const u8,
    lp_buffer: *mut u8,
    n_size: u32,
) -> u32 {
    const ERROR_ENVVAR_NOT_FOUND: u32 = 203;
    if lp_name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let name = unsafe { read_cstr(lp_name) };
    let Some(val) = lookup_virtual_env(&name) else {
        set_last_error(ERROR_ENVVAR_NOT_FOUND);
        return 0;
    };
    let bytes = val.as_bytes();
    let needed = (bytes.len() + 1) as u32;
    if lp_buffer.is_null() || n_size < needed {
        set_last_error(ERROR_SUCCESS);
        return needed;
    }
    // SAFETY: Caller guarantees `lp_buffer` has `n_size >= needed` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), lp_buffer, bytes.len());
        *lp_buffer.add(bytes.len()) = 0;
    }
    set_last_error(ERROR_SUCCESS);
    bytes.len() as u32
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_environment_variable_w(
    lp_name: *const u16,
    lp_buffer: *mut u16,
    n_size: u32,
) -> u32 {
    const ERROR_ENVVAR_NOT_FOUND: u32 = 203;
    if lp_name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let name = unsafe { read_wstr(lp_name) };
    let Some(val) = lookup_virtual_env(&name) else {
        set_last_error(ERROR_ENVVAR_NOT_FOUND);
        return 0;
    };
    let units: Vec<u16> = val.encode_utf16().collect();
    let needed = (units.len() + 1) as u32;
    if lp_buffer.is_null() || n_size < needed {
        set_last_error(ERROR_SUCCESS);
        return needed;
    }
    // SAFETY: Caller guarantees `lp_buffer` has `n_size >= needed` `u16` elements.
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), lp_buffer, units.len());
        *lp_buffer.add(units.len()) = 0;
    }
    set_last_error(ERROR_SUCCESS);
    units.len() as u32
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_set_environment_variable_a(
    lp_name: *const u8,
    lp_value: *const u8,
) -> i32 {
    if lp_name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let name = unsafe { read_cstr(lp_name) };
    if name.is_empty() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut map = VIRTUAL_ENV.lock().unwrap_or_else(|e| e.into_inner());
    let existing_key = map.keys().find(|k| k.eq_ignore_ascii_case(&name)).cloned();
    if lp_value.is_null() {
        if let Some(k) = existing_key {
            map.remove(&k);
        }
    } else {
        let val = unsafe { read_cstr(lp_value) };
        if let Some(k) = existing_key {
            map.insert(k, val);
        } else {
            map.insert(name, val);
        }
    }
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_create_remote_thread_ex(
    _h_process: u64,
    _lp_thread_attributes: *mut c_void,
    dw_stack_size: usize,
    lp_start_address: usize,
    lp_parameter: usize,
    dw_creation_flags: u32,
    _lp_attribute_list: *mut c_void,
    lp_thread_id: *mut u32,
) -> u64 {
    let Some(ctx) = KernelContext::current() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    match unsafe {
        ctx.create_thread(
            dw_stack_size,
            lp_start_address,
            lp_parameter,
            dw_creation_flags,
        )
    } {
        Ok((handle, tid)) => {
            if !lp_thread_id.is_null() {
                // SAFETY: Caller guarantees `lp_thread_id` is writable.
                unsafe { *lp_thread_id = tid };
            }
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "CreateRemoteThreadEx(start={lp_start_address:#x}, param={lp_parameter:#x}, flags={dw_creation_flags:#x}) -> handle={handle:#x}, tid={tid}"
                ));
            }
            handle
        }
        Err(_) => {
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "CreateRemoteThreadEx(start={lp_start_address:#x}, param={lp_parameter:#x}, flags={dw_creation_flags:#x}) -> 0"
                ));
            }
            0
        }
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_initialize_proc_thread_attribute_list(
    lp_attribute_list: *mut c_void,
    dw_attribute_count: u32,
    _dw_flags: u32,
    lp_size: *mut usize,
) -> i32 {
    if lp_size.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let needed = 16 + (dw_attribute_count as usize).saturating_mul(24);
    // SAFETY: Checked non-null above.
    let provided = unsafe { *lp_size };
    if lp_attribute_list.is_null() || provided < needed {
        // SAFETY: Checked non-null above.
        unsafe { *lp_size = needed };
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: Caller guarantees `lp_attribute_list` has `needed` writable bytes.
    unsafe { std::ptr::write_bytes(lp_attribute_list.cast::<u8>(), 0, needed) };
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_update_proc_thread_attribute(
    _lp_attribute_list: *mut c_void,
    _dw_flags: u32,
    _attribute: usize,
    _lp_value: *const c_void,
    _cb_size: usize,
    _lp_previous_value: *mut c_void,
    _lp_return_size: *mut usize,
) -> i32 {
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_delete_proc_thread_attribute_list(_lp_attribute_list: *mut c_void) {}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_flush_process_write_buffers() {
    std::sync::atomic::fence(Ordering::SeqCst);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_current_thread() -> usize {
    !0usize - 1 // 0xFFFF_FFFF_FFFF_FFFE
}
}

/// Win32 `PROCESSOR_NUMBER` (`#[repr(C)]`, 4 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PROCESSOR_NUMBER {
    /// Processor group.
    pub group: u16,
    /// Processor number within the group.
    pub number: u8,
    /// Reserved.
    pub reserved: u8,
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_set_thread_ideal_processor_ex(
    _h_thread: usize,
    _lp_ideal_processor: *const PROCESSOR_NUMBER,
    lp_previous_ideal_processor: *mut PROCESSOR_NUMBER,
) -> i32 {
    if !lp_previous_ideal_processor.is_null() {
        // SAFETY: Caller guarantees writable `PROCESSOR_NUMBER`.
        unsafe { *lp_previous_ideal_processor = PROCESSOR_NUMBER::default() };
    }
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_set_thread_affinity_mask(
    _h_thread: usize,
    dw_thread_affinity_mask: usize,
) -> usize {
    if dw_thread_affinity_mask == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_create_event_ex_w(
    _lp_event_attributes: *mut c_void,
    _lp_name: *const u16,
    dw_flags: u32,
    _dw_desired_access: u32,
) -> u64 {
    const CREATE_EVENT_MANUAL_RESET: u32 = 0x0000_0001;
    const CREATE_EVENT_INITIAL_SET: u32 = 0x0000_0002;
    let Some(ctx) = KernelContext::current() else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let h = ctx.create_event(
        (dw_flags & CREATE_EVENT_MANUAL_RESET) != 0,
        (dw_flags & CREATE_EVENT_INITIAL_SET) != 0,
    );
    set_last_error(ERROR_SUCCESS);
    h
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_wait_for_multiple_objects_ex(
    n_count: u32,
    lp_handles: *const u64,
    b_wait_all: i32,
    dw_milliseconds: u32,
    _b_alertable: i32,
) -> u32 {
    unsafe {
        abi::win64_wait_for_multiple_objects(n_count, lp_handles, b_wait_all, dw_milliseconds)
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_init_once_execute_once(
    init_once: *mut usize,
    init_fn: usize,
    parameter: *mut c_void,
    context: *mut *mut c_void,
) -> i32 {
    if init_once.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Caller guarantees `init_once` is aligned and valid for atomic access.
    let state = unsafe { &*(init_once.cast::<AtomicUsize>()) };
    loop {
        let val = state.load(Ordering::Acquire);
        if (val & 3) == 2 {
            if !context.is_null() {
                // SAFETY: Checked non-null.
                unsafe { *context = (val & !3) as *mut c_void };
            }
            set_last_error(ERROR_SUCCESS);
            return 1;
        }
        if val == 0 {
            if state
                .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                let mut out_ctx: *mut c_void = std::ptr::null_mut();
                let ok = if init_fn != 0 {
                    if !crate::error::may_invoke_guest_callback(init_fn) {
                        0
                    } else {
                    // SAFETY: Guest callback conforms to `BOOL (WINAPI *PINIT_ONCE_FN)(PINIT_ONCE, PVOID, PVOID*)`.
                    let f: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(
                        *mut usize,
                        *mut c_void,
                        *mut *mut c_void,
                    ) -> i32)= unsafe { std::mem::transmute(init_fn) };
                    let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
                    unsafe { f(init_once, parameter, &mut out_ctx) }
                    }
                } else {
                    1
                };
                if ok != 0 {
                    let encoded = ((out_ctx as usize) & !3) | 2;
                    state.store(encoded, Ordering::Release);
                    if !context.is_null() {
                        // SAFETY: Checked non-null.
                        unsafe { *context = out_ctx };
                    }
                    set_last_error(ERROR_SUCCESS);
                    return 1;
                } else {
                    state.store(0, Ordering::Release);
                    return 0;
                }
            }
        } else {
            std::thread::yield_now();
        }
    }
}
}

#[repr(C)]
struct SystemLogicalProcessorInformationExCore {
    relationship: u32,
    size: u32,
    flags: u8,
    efficiency_class: u8,
    reserved: [u8; 20],
    group_count: u16,
    group_mask: GROUP_AFFINITY,
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_logical_processor_information_ex(
    relationship_type: u32,
    buffer: *mut c_void,
    returned_length: *mut u32,
) -> i32 {
    if returned_length.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if relationship_type != 0 && relationship_type != 0xFFFF {
        // SAFETY: Checked non-null.
        unsafe { *returned_length = 0 };
        set_last_error(ERROR_SUCCESS);
        return 1;
    }
    let needed = std::mem::size_of::<SystemLogicalProcessorInformationExCore>() as u32;
    // SAFETY: Checked non-null.
    let provided = unsafe { *returned_length };
    if buffer.is_null() || provided < needed {
        // SAFETY: Checked non-null.
        unsafe { *returned_length = needed };
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: Caller guarantees `buffer` has `needed` writable bytes.
    unsafe {
        std::ptr::write_unaligned(
            buffer.cast::<SystemLogicalProcessorInformationExCore>(),
            SystemLogicalProcessorInformationExCore {
                relationship: 0,
                size: needed,
                flags: 1,
                efficiency_class: 0,
                reserved: [0; 20],
                group_count: 1,
                group_mask: GROUP_AFFINITY {
                    mask: 1,
                    group: 0,
                    reserved: [0; 3],
                },
            },
        );
        *returned_length = needed;
    }
    set_last_error(ERROR_SUCCESS);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "GetLogicalProcessorInformationEx(rel={relationship_type:#x}, len={needed}) -> 1"
        ));
    }
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_system_time_adjustment(
    lp_time_adjustment: *mut u32,
    lp_time_increment: *mut u32,
    lp_time_adjustment_disabled: *mut i32,
) -> i32 {
    if !lp_time_adjustment.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *lp_time_adjustment = 156_250 };
    }
    if !lp_time_increment.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *lp_time_increment = 156_250 };
    }
    if !lp_time_adjustment_disabled.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *lp_time_adjustment_disabled = 1 };
    }
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_tick_count() -> u32 {
    abi::win64_get_tick_count64() as u32
}
}

/// Win64 `SYSTEM_INFO` (`#[repr(C)]`, 48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SYSTEM_INFO {
    /// Processor architecture (`9` = AMD64).
    pub w_processor_architecture: u16,
    /// Reserved.
    pub w_reserved: u16,
    /// Page size in bytes.
    pub dw_page_size: u32,
    /// Lowest memory address accessible to applications.
    pub lp_minimum_application_address: usize,
    /// Highest memory address accessible to applications.
    pub lp_maximum_application_address: usize,
    /// Bitmask of active processors.
    pub dw_active_processor_mask: usize,
    /// Number of logical processors.
    pub dw_number_of_processors: u32,
    /// Processor type.
    pub dw_processor_type: u32,
    /// Allocation granularity.
    pub dw_allocation_granularity: u32,
    /// Processor level.
    pub w_processor_level: u16,
    /// Processor revision.
    pub w_processor_revision: u16,
}

nyxia_guest_fn! {
unsafe extern "win64" fn win64_get_native_system_info(lp_system_info: *mut SYSTEM_INFO) {
    if lp_system_info.is_null() {
        return;
    }
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(4);
    // SAFETY: Caller guarantees `lp_system_info` is writable.
    unsafe {
        *lp_system_info = SYSTEM_INFO {
            w_processor_architecture: 9, // PROCESSOR_ARCHITECTURE_AMD64
            w_reserved: 0,
            dw_page_size: 4096,
            lp_minimum_application_address: 0x0001_0000,
            lp_maximum_application_address: 0x7FFF_FFFE_FFFF,
            dw_active_processor_mask: (1usize << cpus.min(63)) - 1,
            dw_number_of_processors: cpus,
            dw_processor_type: 8664,
            dw_allocation_granularity: 65_536,
            w_processor_level: 6,
            w_processor_revision: 0,
        };
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!("GetNativeSystemInfo(cpus={cpus})"));
    }
}
}

// --- bcrypt.dll CSPRNG ---

nyxia_guest_fn! {
unsafe extern "win64" fn win64_bcrypt_open_algorithm_provider(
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
unsafe extern "win64" fn win64_bcrypt_gen_random(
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
unsafe extern "win64" fn win64_bcrypt_close_algorithm_provider(
    _h_algorithm: isize,
    _dw_flags: u32,
) -> i32 {
    0 // STATUS_SUCCESS
}
}

/// Register additional `kernelbase`/`kernel32`, `ole32`, `advapi32`, and `bcrypt` exports.
pub fn register_win32_extra_exports(registry: &mut ExportRegistry) {
    let m = "kernelbase";
    let kernel_fns: [(&str, usize); 56] = [
        (
            "SetProcessPriorityBoost",
            win64_set_process_priority_boost as *const () as usize,
        ),
        ("GetProcessId", win64_get_process_id as *const () as usize),
        (
            "GetThreadPriority",
            win64_get_thread_priority as *const () as usize,
        ),
        ("OpenThread", win64_open_thread as *const () as usize),
        (
            "SetThreadPriority",
            win64_set_thread_priority as *const () as usize,
        ),
        ("SuspendThread", win64_suspend_thread as *const () as usize),
        (
            "LoadLibraryExA",
            win64_load_library_ex_a as *const () as usize,
        ),
        (
            "LoadLibraryExW",
            win64_load_library_ex_w as *const () as usize,
        ),
        (
            "GetSystemDirectoryW",
            win64_get_system_directory_w as *const () as usize,
        ),
        (
            "GetWindowsDirectoryW",
            win64_get_windows_directory_w as *const () as usize,
        ),
        (
            "CreateDirectoryW",
            win64_create_directory_w as *const () as usize,
        ),
        ("DeleteFileW", win64_delete_file_w as *const () as usize),
        (
            "FileTimeToLocalFileTime",
            win64_file_time_to_local_file_time as *const () as usize,
        ),
        ("FindClose", win64_find_close as *const () as usize),
        (
            "FindFirstFileW",
            win64_find_first_file_w as *const () as usize,
        ),
        (
            "FindNextFileW",
            win64_find_next_file_w as *const () as usize,
        ),
        (
            "FlushFileBuffers",
            win64_flush_file_buffers as *const () as usize,
        ),
        (
            "GetDiskFreeSpaceExW",
            win64_get_disk_free_space_ex_w as *const () as usize,
        ),
        (
            "GetFileAttributesA",
            win64_get_file_attributes_a as *const () as usize,
        ),
        (
            "GetFileAttributesExW",
            win64_get_file_attributes_ex_w as *const () as usize,
        ),
        (
            "GetFileAttributesW",
            win64_get_file_attributes_w as *const () as usize,
        ),
        ("GetFileTime", win64_get_file_time as *const () as usize),
        (
            "LocalFileTimeToFileTime",
            win64_file_time_to_local_file_time as *const () as usize,
        ),
        (
            "RemoveDirectoryW",
            win64_remove_directory_w as *const () as usize,
        ),
        ("SetEndOfFile", win64_set_end_of_file as *const () as usize),
        (
            "SetFileAttributesW",
            win64_set_file_attributes_w as *const () as usize,
        ),
        ("SetFileTime", win64_set_file_time as *const () as usize),
        ("MoveFileExW", win64_move_file_ex_w as *const () as usize),
        (
            "GetUserDefaultGeoName",
            win64_get_user_default_geo_name as *const () as usize,
        ),
        (
            "VirtualQueryEx",
            win64_virtual_query_ex as *const () as usize,
        ),
        (
            "FormatMessageA",
            win64_format_message_a as *const () as usize,
        ),
        (
            "GetUserDefaultLocaleName",
            win64_get_user_default_locale_name as *const () as usize,
        ),
        (
            "LocaleNameToLCID",
            win64_locale_name_to_lcid as *const () as usize,
        ),
        ("CreateEventW", win64_create_event_w as *const () as usize),
        (
            "CreateSemaphoreExW",
            win64_create_semaphore_ex_w as *const () as usize,
        ),
        (
            "WaitForSingleObjectEx",
            win64_wait_for_single_object_ex as *const () as usize,
        ),
        (
            "RegisterAppStateChangeNotification",
            win64_register_app_notification as *const () as usize,
        ),
        (
            "UnregisterAppStateChangeNotification",
            win64_unregister_app_notification as *const () as usize,
        ),
        (
            "RegisterAppConstrainedChangeNotification",
            win64_register_app_notification as *const () as usize,
        ),
        (
            "UnregisterAppConstrainedChangeNotification",
            win64_unregister_app_notification as *const () as usize,
        ),
        (
            "GetCurrentThreadStackLimits",
            win64_get_current_thread_stack_limits as *const () as usize,
        ),
        (
            "GetThreadGroupAffinity",
            win64_get_thread_group_affinity as *const () as usize,
        ),
        (
            "SetThreadGroupAffinity",
            win64_set_thread_group_affinity as *const () as usize,
        ),
        ("GetLocalTime", win64_get_system_time as *const () as usize),
        (
            "GetLogicalProcessorInformation",
            win64_get_logical_processor_information as *const () as usize,
        ),
        ("GetSystemTime", win64_get_system_time as *const () as usize),
        (
            "GlobalMemoryStatusEx",
            win64_global_memory_status_ex as *const () as usize,
        ),
        (
            "WerRegisterFile",
            win64_wer_register_file as *const () as usize,
        ),
        (
            "FileTimeToSystemTime",
            win64_file_time_to_system_time as *const () as usize,
        ),
        (
            "SystemTimeToFileTime",
            win64_system_time_to_file_time as *const () as usize,
        ),
        (
            "GetSystemTimePreciseAsFileTime",
            win64_get_system_time_precise_as_file_time as *const () as usize,
        ),
        ("lstrcmpW", win64_lstrcmp_w as *const () as usize),
        (
            "SetNamedPipeHandleState",
            win64_set_named_pipe_handle_state as *const () as usize,
        ),
        (
            "WaitNamedPipeW",
            win64_wait_named_pipe_w as *const () as usize,
        ),
        (
            "GetDateFormatEx",
            win64_get_date_format_ex as *const () as usize,
        ),
        (
            "GetTimeFormatEx",
            win64_get_time_format_ex as *const () as usize,
        ),
    ];
    for (name, addr) in kernel_fns {
        registry.register_fn(m, name, addr);
    }

    let m6j_kernel_fns: [(&str, usize); 56] = [
        // Console / Debug / Exceptions (11)
        (
            "GetConsoleScreenBufferInfo",
            win64_get_console_screen_buffer_info as *const () as usize,
        ),
        (
            "GetConsoleWindow",
            win64_get_console_window as *const () as usize,
        ),
        ("DebugBreak", win64_debug_break as *const () as usize),
        (
            "RaiseException",
            win64_raise_exception as *const () as usize,
        ),
        (
            "AddVectoredExceptionHandler",
            win64_add_vectored_exception_handler as *const () as usize,
        ),
        (
            "RemoveVectoredExceptionHandler",
            win64_remove_vectored_exception_handler as *const () as usize,
        ),
        (
            "RaiseFailFastException",
            win64_raise_fail_fast_exception as *const () as usize,
        ),
        (
            "RtlCaptureStackBackTrace",
            win64_rtl_capture_stack_back_trace as *const () as usize,
        ),
        (
            "RtlPcToFileHeader",
            win64_rtl_pc_to_file_header as *const () as usize,
        ),
        ("RtlUnwind", win64_rtl_unwind as *const () as usize),
        ("RtlUnwindEx", win64_rtl_unwind_ex as *const () as usize),
        // Files / Handles / Heap (11)
        (
            "FindFirstFileExW",
            win64_find_first_file_ex_w as *const () as usize,
        ),
        (
            "GetFileInformationByHandle",
            win64_get_file_information_by_handle as *const () as usize,
        ),
        ("CreateFile2", win64_create_file2 as *const () as usize),
        ("GetTempPathW", win64_get_temp_path_w as *const () as usize),
        ("CopyFile2", win64_copy_file2 as *const () as usize),
        (
            "CreateHardLinkW",
            win64_create_hard_link_w as *const () as usize,
        ),
        (
            "CreateSymbolicLinkW",
            win64_create_symbolic_link_w as *const () as usize,
        ),
        (
            "SetFilePointer",
            win64_set_file_pointer as *const () as usize,
        ),
        (
            "DuplicateHandle",
            win64_duplicate_handle as *const () as usize,
        ),
        ("LocalAlloc", win64_local_alloc as *const () as usize),
        ("GlobalFree", win64_global_free as *const () as usize),
        // Interlocked SList (4)
        (
            "InterlockedPushEntrySList",
            win64_interlocked_push_entry_slist as *const () as usize,
        ),
        (
            "InterlockedPopEntrySList",
            win64_interlocked_pop_entry_slist as *const () as usize,
        ),
        (
            "InterlockedFlushSList",
            win64_interlocked_flush_slist as *const () as usize,
        ),
        (
            "QueryDepthSList",
            win64_query_depth_slist as *const () as usize,
        ),
        // Loader / Resources / Locale / Strings (12)
        (
            "DisableThreadLibraryCalls",
            win64_disable_thread_library_calls as *const () as usize,
        ),
        (
            "FindResourceExW",
            win64_find_resource_ex_w as *const () as usize,
        ),
        ("LoadResource", win64_load_resource as *const () as usize),
        (
            "FormatMessageW",
            win64_format_message_w as *const () as usize,
        ),
        (
            "GetLocaleInfoEx",
            win64_get_locale_info_ex as *const () as usize,
        ),
        (
            "LCMapStringEx",
            win64_lc_map_string_ex as *const () as usize,
        ),
        (
            "GetUserDefaultUILanguage",
            win64_get_user_default_ui_language as *const () as usize,
        ),
        (
            "CompareStringEx",
            win64_compare_string_ex as *const () as usize,
        ),
        (
            "GetStringTypeW",
            win64_get_string_type_w as *const () as usize,
        ),
        (
            "GetStringTypeExW",
            win64_get_string_type_ex_w as *const () as usize,
        ),
        ("lstrcmpiW", win64_lstrcmpi_w as *const () as usize),
        ("lstrlenW", win64_lstrlen_w as *const () as usize),
        // Process / Env / Sync / SysInfo (18)
        (
            "GetEnvironmentVariableA",
            win64_get_environment_variable_a as *const () as usize,
        ),
        (
            "GetEnvironmentVariableW",
            win64_get_environment_variable_w as *const () as usize,
        ),
        (
            "SetEnvironmentVariableA",
            win64_set_environment_variable_a as *const () as usize,
        ),
        (
            "CreateRemoteThreadEx",
            win64_create_remote_thread_ex as *const () as usize,
        ),
        (
            "InitializeProcThreadAttributeList",
            win64_initialize_proc_thread_attribute_list as *const () as usize,
        ),
        (
            "UpdateProcThreadAttribute",
            win64_update_proc_thread_attribute as *const () as usize,
        ),
        (
            "DeleteProcThreadAttributeList",
            win64_delete_proc_thread_attribute_list as *const () as usize,
        ),
        (
            "FlushProcessWriteBuffers",
            win64_flush_process_write_buffers as *const () as usize,
        ),
        (
            "GetCurrentThread",
            win64_get_current_thread as *const () as usize,
        ),
        (
            "SetThreadIdealProcessorEx",
            win64_set_thread_ideal_processor_ex as *const () as usize,
        ),
        (
            "SetThreadAffinityMask",
            win64_set_thread_affinity_mask as *const () as usize,
        ),
        (
            "CreateEventExW",
            win64_create_event_ex_w as *const () as usize,
        ),
        (
            "WaitForMultipleObjectsEx",
            win64_wait_for_multiple_objects_ex as *const () as usize,
        ),
        (
            "InitOnceExecuteOnce",
            win64_init_once_execute_once as *const () as usize,
        ),
        (
            "GetLogicalProcessorInformationEx",
            win64_get_logical_processor_information_ex as *const () as usize,
        ),
        (
            "GetSystemTimeAdjustment",
            win64_get_system_time_adjustment as *const () as usize,
        ),
        ("GetTickCount", win64_get_tick_count as *const () as usize),
        (
            "GetNativeSystemInfo",
            win64_get_native_system_info as *const () as usize,
        ),
    ];
    for (name, addr) in m6j_kernel_fns {
        registry.register_fn(m, name, addr);
    }

    // COM exports (registered on kernelbase, ole32, and combase)
    let com_fns: [(&str, usize); 7] = [
        ("CoCreateGuid", win64_co_create_guid as *const () as usize),
        (
            "CoCreateInstance",
            win64_co_create_instance as *const () as usize,
        ),
        (
            "CoInitializeEx",
            win64_co_initialize_ex as *const () as usize,
        ),
        (
            "CoTaskMemFree",
            win64_co_task_mem_free as *const () as usize,
        ),
        (
            "CoUninitialize",
            win64_co_uninitialize as *const () as usize,
        ),
        (
            "PropVariantClear",
            win64_prop_variant_clear as *const () as usize,
        ),
        (
            "StringFromGUID2",
            win64_string_from_guid2 as *const () as usize,
        ),
    ];
    for (name, addr) in com_fns {
        registry.register_fn(m, name, addr);
        registry.register_fn("ole32", name, addr);
        registry.register_fn("combase", name, addr);
    }

    // advapi32.dll & kernelbase.dll registry exports
    let reg_fns: [(&str, usize); 4] = [
        ("RegOpenKeyW", win64_reg_open_key_w as *const () as usize),
        (
            "RegOpenKeyExW",
            win64_reg_open_key_ex_w as *const () as usize,
        ),
        (
            "RegQueryValueExW",
            win64_reg_query_value_ex_w as *const () as usize,
        ),
        ("RegCloseKey", win64_reg_close_key as *const () as usize),
    ];
    for (name, addr) in reg_fns {
        registry.register_fn("advapi32", name, addr);
        registry.register_fn("kernelbase", name, addr);
    }

    // bcrypt.dll
    registry.register_fn(
        "bcrypt",
        "BCryptOpenAlgorithmProvider",
        win64_bcrypt_open_algorithm_provider as *const () as usize,
    );
    registry.register_fn(
        "bcrypt",
        "BCryptGenRandom",
        win64_bcrypt_gen_random as *const () as usize,
    );
    registry.register_fn(
        "bcrypt",
        "BCryptCloseAlgorithmProvider",
        win64_bcrypt_close_algorithm_provider as *const () as usize,
    );
}
