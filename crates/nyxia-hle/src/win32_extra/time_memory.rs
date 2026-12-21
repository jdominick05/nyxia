use std::ffi::c_void;
use std::sync::{LazyLock, Mutex};

use crate::kernel::{ERROR_INVALID_PARAMETER, ERROR_SUCCESS, KernelContext, WAIT_FAILED};

use super::common::{
    ERROR_INSUFFICIENT_BUFFER, FILETIME, FILETIME_UNIX_DIFF_100NS, MEMORYSTATUSEX, SYSTEMTIME,
    current_filetime_u64, filetime_to_systemtime, set_last_error, u64_to_filetime,
};

// --- Time ---

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_file_time_to_local_file_time(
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
pub(super) unsafe extern "win64" fn win64_file_time_to_system_time(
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
pub(super) unsafe extern "win64" fn win64_system_time_to_file_time(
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
pub(super) unsafe extern "win64" fn win64_get_system_time(lp_system_time: *mut SYSTEMTIME) {
    if lp_system_time.is_null() {
        return;
    }
    let ft = u64_to_filetime(current_filetime_u64());
    // SAFETY: `lp_system_time` is non-null.
    unsafe { *lp_system_time = filetime_to_systemtime(ft) };
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_system_time_precise_as_file_time(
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
pub(super) unsafe extern "win64" fn win64_virtual_query_ex(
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
pub(super) unsafe extern "win64" fn win64_global_memory_status_ex(lp_buffer: *mut MEMORYSTATUSEX) -> i32 {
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
pub(super) unsafe extern "win64" fn win64_get_logical_processor_information(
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
pub(super) unsafe extern "win64" fn win64_create_event_w(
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
pub(super) unsafe extern "win64" fn win64_create_semaphore_ex_w(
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
pub(super) unsafe extern "win64" fn win64_wait_for_single_object_ex(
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
pub(super) unsafe extern "win64" fn win64_interlocked_push_entry_slist(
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
pub(super) unsafe extern "win64" fn win64_interlocked_pop_entry_slist(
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
pub(super) unsafe extern "win64" fn win64_interlocked_flush_slist(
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
pub(super) unsafe extern "win64" fn win64_query_depth_slist(list_head: *const SListHeader) -> u16 {
    if list_head.is_null() {
        return 0;
    }
    let _guard = SLIST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: Protected by `SLIST_LOCK`; caller guarantees valid pointer.
    unsafe { (*list_head).depth }
}
}
