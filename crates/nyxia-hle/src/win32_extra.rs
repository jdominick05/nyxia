//! Additional clean-room Win32 `kernelbase`/`kernel32`, `advapi32`, `bcrypt`, and `ole32` HLE exports.

use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::ffi::c_void;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicIsize, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use nyxia_vfs::{VfsMetadata, VfsNodeKind};

use crate::exports::ExportRegistry;
use crate::gdk::{E_INVALIDARG, E_POINTER, S_OK};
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

unsafe extern "win64" fn win64_set_process_priority_boost(
    _h_process: usize,
    _b_disable_priority_boost: i32,
) -> i32 {
    set_last_error(ERROR_SUCCESS);
    1
}

unsafe extern "win64" fn win64_get_process_id(_process: usize) -> u32 {
    1
}

unsafe extern "win64" fn win64_get_thread_priority(_h_thread: usize) -> i32 {
    0 // THREAD_PRIORITY_NORMAL
}

unsafe extern "win64" fn win64_open_thread(
    _desired_access: u32,
    _inherit_handle: i32,
    thread_id: u32,
) -> usize {
    set_last_error(ERROR_SUCCESS);
    (thread_id as usize) | 0x7000_0000
}

unsafe extern "win64" fn win64_set_thread_priority(_h_thread: usize, _n_priority: i32) -> i32 {
    set_last_error(ERROR_SUCCESS);
    1
}

unsafe extern "win64" fn win64_suspend_thread(_h_thread: usize) -> u32 {
    set_last_error(ERROR_SUCCESS);
    0
}

unsafe extern "win64" fn win64_load_library_ex_a(
    lp_lib_file_name: *const u8,
    _h_file: usize,
    _dw_flags: u32,
) -> usize {
    // SAFETY: forwards to `LoadLibraryA`.
    unsafe { abi::win64_load_library_a(lp_lib_file_name) }
}

unsafe extern "win64" fn win64_load_library_ex_w(
    lp_lib_file_name: *const u16,
    _h_file: usize,
    _dw_flags: u32,
) -> usize {
    // SAFETY: forwards to `LoadLibraryW`.
    unsafe { abi::win64_load_library_w(lp_lib_file_name) }
}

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

// --- Filesystem & FindFirst/FindNext ---

unsafe extern "win64" fn win64_create_directory_w(
    _lp_path_name: *const u16,
    _lp_security_attributes: *const c_void,
) -> i32 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
}

unsafe extern "win64" fn win64_delete_file_w(_lp_file_name: *const u16) -> i32 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
}

unsafe extern "win64" fn win64_remove_directory_w(_lp_path_name: *const u16) -> i32 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
}

unsafe extern "win64" fn win64_move_file_ex_w(
    _lp_existing_file_name: *const u16,
    _lp_new_file_name: *const u16,
    _dw_flags: u32,
) -> i32 {
    set_last_error(ERROR_ACCESS_DENIED);
    0
}

unsafe extern "win64" fn win64_set_file_attributes_w(
    _lp_file_name: *const u16,
    _dw_file_attributes: u32,
) -> i32 {
    1
}

unsafe extern "win64" fn win64_flush_file_buffers(_h_file: usize) -> i32 {
    1
}

unsafe extern "win64" fn win64_set_end_of_file(_h_file: usize) -> i32 {
    1
}

unsafe extern "win64" fn win64_set_file_time(
    _h_file: usize,
    _lp_creation_time: *const FILETIME,
    _lp_last_access_time: *const FILETIME,
    _lp_last_write_time: *const FILETIME,
) -> i32 {
    1
}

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

unsafe extern "win64" fn win64_get_file_attributes_a(lp_file_name: *const u8) -> u32 {
    if lp_file_name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_FILE_ATTRIBUTES;
    }
    // SAFETY: caller guarantees NUL-terminated string.
    let path = unsafe { read_cstr(lp_file_name) };
    if let Some((attrs, _)) = vfs_attributes(&path) {
        set_last_error(ERROR_SUCCESS);
        attrs
    } else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        INVALID_FILE_ATTRIBUTES
    }
}

unsafe extern "win64" fn win64_get_file_attributes_w(lp_file_name: *const u16) -> u32 {
    if lp_file_name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_FILE_ATTRIBUTES;
    }
    // SAFETY: caller guarantees NUL-terminated wide string.
    let path = unsafe { read_wstr(lp_file_name) };
    if let Some((attrs, _)) = vfs_attributes(&path) {
        set_last_error(ERROR_SUCCESS);
        attrs
    } else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        INVALID_FILE_ATTRIBUTES
    }
}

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
    1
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
        return -1;
    }
    // SAFETY: `lp_find_file_data` is non-null.
    unsafe { write_find_data(&mut *lp_find_file_data, &matched[0].0, &matched[0].1) };
    let handle = NEXT_FIND_HANDLE.fetch_add(1, Ordering::Relaxed);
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
    handle
}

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

unsafe extern "win64" fn win64_find_close(h_find_file: isize) -> i32 {
    let removed = FIND_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&h_find_file);
    i32::from(removed.is_some())
}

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

// --- Time ---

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

unsafe extern "win64" fn win64_get_system_time(lp_system_time: *mut SYSTEMTIME) {
    if lp_system_time.is_null() {
        return;
    }
    let ft = u64_to_filetime(current_filetime_u64());
    // SAFETY: `lp_system_time` is non-null.
    unsafe { *lp_system_time = filetime_to_systemtime(ft) };
}

unsafe extern "win64" fn win64_get_system_time_precise_as_file_time(
    lp_system_time_as_file_time: *mut FILETIME,
) {
    if lp_system_time_as_file_time.is_null() {
        return;
    }
    // SAFETY: non-null pointer.
    unsafe { *lp_system_time_as_file_time = u64_to_filetime(current_filetime_u64()) };
}

// --- Memory / SysInfo ---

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
    1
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

// --- Sync ---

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

// --- Locale / Geo / Format / String ---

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

unsafe extern "win64" fn win64_locale_name_to_lcid(_lp_name: *const u16, _dw_flags: u32) -> u32 {
    0x0409 // en-US
}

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

// --- PSM / WER / Named Pipes ---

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

unsafe extern "win64" fn win64_unregister_app_notification(_registration: isize) -> u32 {
    ERROR_SUCCESS
}

unsafe extern "win64" fn win64_wer_register_file(
    _pwz_file: *const u16,
    _reg_file_type: i32,
    _dw_flags: u32,
) -> i32 {
    S_OK
}

unsafe extern "win64" fn win64_set_named_pipe_handle_state(
    _h_named_pipe: usize,
    _lp_mode: *const u32,
    _lp_max_collection_count: *const u32,
    _lp_collect_data_timeout: *const u32,
) -> i32 {
    1
}

unsafe extern "win64" fn win64_wait_named_pipe_w(
    _lp_named_pipe_name: *const u16,
    _n_time_out: u32,
) -> i32 {
    set_last_error(ERROR_FILE_NOT_FOUND);
    0
}

// --- COM (`ole32` / `combase` / `api-ms-win-core-com-*`) ---

unsafe extern "win64" fn win64_co_initialize_ex(
    _pv_reserved: *mut c_void,
    _dw_co_init: u32,
) -> i32 {
    S_OK
}

unsafe extern "win64" fn win64_co_uninitialize() {}

unsafe extern "win64" fn win64_co_task_mem_free(_pv: *mut c_void) {}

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

unsafe extern "win64" fn win64_co_create_instance(
    _rclsid: *const GUID,
    _p_unk_outer: *mut c_void,
    _dw_cls_context: u32,
    _riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    if !ppv.is_null() {
        // SAFETY: `ppv` is non-null.
        unsafe { *ppv = std::ptr::null_mut() };
    }
    REGDB_E_CLASSNOTREG
}

unsafe extern "win64" fn win64_prop_variant_clear(pvar: *mut u8) -> i32 {
    if pvar.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `PROPVARIANT` is 24 bytes on Win64.
    unsafe { std::ptr::write_bytes(pvar, 0, 24) };
    S_OK
}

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

// --- advapi32.dll Registry Stubs ---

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

unsafe extern "win64" fn win64_reg_close_key(_h_key: usize) -> i32 {
    ERROR_SUCCESS as i32
}

// --- bcrypt.dll CSPRNG ---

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

unsafe extern "win64" fn win64_bcrypt_close_algorithm_provider(
    _h_algorithm: isize,
    _dw_flags: u32,
) -> i32 {
    0 // STATUS_SUCCESS
}

/// Register additional `kernelbase`/`kernel32`, `ole32`, `advapi32`, and `bcrypt` exports.
pub fn register_win32_extra_exports(registry: &mut ExportRegistry) {
    let m = "kernelbase";
    let kernel_fns: [(&str, usize); 54] = [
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

    // advapi32.dll
    registry.register_fn(
        "advapi32",
        "RegOpenKeyW",
        win64_reg_open_key_w as *const () as usize,
    );
    registry.register_fn(
        "advapi32",
        "RegQueryValueExW",
        win64_reg_query_value_ex_w as *const () as usize,
    );
    registry.register_fn(
        "advapi32",
        "RegCloseKey",
        win64_reg_close_key as *const () as usize,
    );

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
