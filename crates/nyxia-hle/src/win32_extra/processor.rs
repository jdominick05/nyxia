//! Win32 processor, affinity and current-processor calls, answered from [`guest_cpu`].

use nyxia_os::current_thread_id;

use crate::guest_cpu::{
    self, LOGICAL_PROCESSORS, SYSTEM_MASK, mask_is_valid, note_layout_query, previous_answers,
};
use crate::kernel::{ERROR_INVALID_PARAMETER, ERROR_SUCCESS, KernelContext};

use super::common::{ERROR_INSUFFICIENT_BUFFER, GROUP_AFFINITY, set_last_error};

/// The pseudo handle `GetCurrentThread` returns.
const CURRENT_THREAD: usize = usize::MAX - 1;
const ALL_PROCESSOR_GROUPS: u16 = 0xFFFF;
/// `MAXIMUM_PROCESSORS`: asks `SetThreadIdealProcessor` for the current ideal one.
const MAXIMUM_PROCESSORS: u32 = 64;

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

/// The thread a handle names. `None` for a handle that is not a thread's: the calls
/// then succeed and remember nothing, as they did before they remembered anything.
fn thread_of(handle: usize) -> Option<u64> {
    if handle == CURRENT_THREAD {
        return Some(current_thread_id());
    }
    KernelContext::current()?.thread_id_of(handle as u64)
}

fn fail(code: u32) -> i32 {
    set_last_error(code);
    0
}

/// Copy `answer` out under the two-call size protocol of both information functions.
///
/// # Safety
/// `returned_length` is writable, and `buffer` has `*returned_length` writable bytes
/// unless it is null.
unsafe fn copy_information(answer: &[u8], buffer: *mut u8, returned_length: *mut u32) -> i32 {
    if returned_length.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: `returned_length` is non-null.
    let provided = unsafe { *returned_length } as usize;
    // SAFETY: `returned_length` is non-null.
    unsafe { *returned_length = answer.len() as u32 };
    if provided < answer.len() || (buffer.is_null() && !answer.is_empty()) {
        return fail(ERROR_INSUFFICIENT_BUFFER);
    }
    if !answer.is_empty() {
        // SAFETY: `buffer` is non-null with at least `provided >= answer.len()` bytes.
        unsafe { std::ptr::copy_nonoverlapping(answer.as_ptr(), buffer, answer.len()) };
    }
    set_last_error(ERROR_SUCCESS);
    1
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_logical_processor_information(
    buffer: *mut u8,
    returned_length: *mut u32,
) -> i32 {
    note_layout_query();
    let answer = guest_cpu::processor_information(previous_answers());
    // SAFETY: the caller's buffer and length follow the Win32 contract.
    unsafe { copy_information(&answer, buffer, returned_length) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_logical_processor_information_ex(
    relationship_type: u32,
    buffer: *mut u8,
    returned_length: *mut u32,
) -> i32 {
    note_layout_query();
    let answer = guest_cpu::processor_information_ex(relationship_type, previous_answers());
    // SAFETY: the caller's buffer and length follow the Win32 contract.
    unsafe { copy_information(&answer, buffer, returned_length) }
}
}

/// # Safety
/// `info` is writable or null.
unsafe fn system_info(info: *mut SYSTEM_INFO) {
    if info.is_null() {
        return;
    }
    note_layout_query();
    let processors = if previous_answers() {
        std::thread::available_parallelism().map_or(4, |n| n.get() as u32)
    } else {
        LOGICAL_PROCESSORS
    };
    // SAFETY: `info` is non-null and writable.
    unsafe {
        *info = SYSTEM_INFO {
            w_processor_architecture: 9, // PROCESSOR_ARCHITECTURE_AMD64
            w_reserved: 0,
            dw_page_size: 4096,
            lp_minimum_application_address: 0x0001_0000,
            lp_maximum_application_address: 0x7FFF_FFFE_FFFF,
            dw_active_processor_mask: (1usize << processors.min(63)) - 1,
            dw_number_of_processors: processors,
            dw_processor_type: 8664,
            dw_allocation_granularity: 65_536,
            w_processor_level: 6,
            w_processor_revision: 0,
        };
    }
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_native_system_info(info: *mut SYSTEM_INFO) {
    // SAFETY: the caller's structure is writable per the Win32 contract.
    unsafe { system_info(info) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_system_info(info: *mut SYSTEM_INFO) {
    // SAFETY: the caller's structure is writable per the Win32 contract.
    unsafe { system_info(info) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_active_processor_count(group: u16) -> u32 {
    note_layout_query();
    if group != 0 && group != ALL_PROCESSOR_GROUPS {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    LOGICAL_PROCESSORS
}
}

nyxia_guest_fn! {
/// Also `GetMaximumProcessorGroupCount`.
pub(super) unsafe extern "win64" fn win64_get_active_processor_group_count() -> u16 {
    note_layout_query();
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_current_processor_number() -> u32 {
    u32::from(guest_cpu::current_processor(current_thread_id()))
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_current_processor_number_ex(
    number: *mut PROCESSOR_NUMBER,
) {
    if number.is_null() {
        return;
    }
    // SAFETY: `number` is non-null and writable per the Win32 contract.
    unsafe {
        *number = PROCESSOR_NUMBER {
            group: 0,
            number: guest_cpu::current_processor(current_thread_id()),
            reserved: 0,
        };
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_process_affinity_mask(
    _h_process: usize,
    process_mask: *mut usize,
    system_mask: *mut usize,
) -> i32 {
    note_layout_query();
    if process_mask.is_null() || system_mask.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: both are non-null and writable per the Win32 contract.
    unsafe {
        *process_mask = guest_cpu::process_mask();
        *system_mask = SYSTEM_MASK;
    }
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_set_process_affinity_mask(
    _h_process: usize,
    mask: usize,
) -> i32 {
    if !mask_is_valid(mask, SYSTEM_MASK) {
        return fail(ERROR_INVALID_PARAMETER);
    }
    guest_cpu::set_process_mask(mask);
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_set_thread_affinity_mask(
    h_thread: usize,
    mask: usize,
) -> usize {
    if previous_answers() {
        set_last_error(if mask == 0 { ERROR_INVALID_PARAMETER } else { ERROR_SUCCESS });
        return usize::from(mask != 0);
    }
    if !mask_is_valid(mask, guest_cpu::process_mask()) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    match thread_of(h_thread) {
        Some(thread) => guest_cpu::set_thread_mask(thread, mask),
        None => guest_cpu::process_mask(),
    }
}
}

fn group_zero(mask: usize) -> GROUP_AFFINITY {
    GROUP_AFFINITY {
        mask,
        group: 0,
        reserved: [0; 3],
    }
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_thread_group_affinity(
    h_thread: usize,
    affinity: *mut GROUP_AFFINITY,
) -> i32 {
    if affinity.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let mask = if previous_answers() {
        0xFF
    } else {
        thread_of(h_thread).map_or_else(guest_cpu::process_mask, guest_cpu::thread_mask)
    };
    // SAFETY: `affinity` is non-null and writable per the Win32 contract.
    unsafe { *affinity = group_zero(mask) };
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_set_thread_group_affinity(
    h_thread: usize,
    affinity: *const GROUP_AFFINITY,
    previous: *mut GROUP_AFFINITY,
) -> i32 {
    if affinity.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    // SAFETY: `affinity` is non-null and readable per the Win32 contract.
    let wanted = unsafe { *affinity };
    let old = if previous_answers() {
        0xFF
    } else {
        if wanted.group != 0 || !mask_is_valid(wanted.mask, guest_cpu::process_mask()) {
            return fail(ERROR_INVALID_PARAMETER);
        }
        match thread_of(h_thread) {
            Some(thread) => guest_cpu::set_thread_mask(thread, wanted.mask),
            None => guest_cpu::process_mask(),
        }
    };
    if !previous.is_null() {
        // SAFETY: `previous` is non-null and writable per the Win32 contract.
        unsafe { *previous = group_zero(old) };
    }
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_set_thread_ideal_processor(
    h_thread: usize,
    processor: u32,
) -> u32 {
    if processor >= LOGICAL_PROCESSORS && processor != MAXIMUM_PROCESSORS {
        set_last_error(ERROR_INVALID_PARAMETER);
        return u32::MAX;
    }
    set_last_error(ERROR_SUCCESS);
    let Some(thread) = thread_of(h_thread) else {
        return 0;
    };
    u32::from(if processor == MAXIMUM_PROCESSORS {
        guest_cpu::ideal_processor(thread)
    } else {
        guest_cpu::set_ideal_processor(thread, processor as u8)
    })
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_set_thread_ideal_processor_ex(
    h_thread: usize,
    ideal: *const PROCESSOR_NUMBER,
    previous: *mut PROCESSOR_NUMBER,
) -> i32 {
    let mut old = 0;
    if !previous_answers() {
        if ideal.is_null() {
            return fail(ERROR_INVALID_PARAMETER);
        }
        // SAFETY: `ideal` is non-null and readable per the Win32 contract.
        let wanted = unsafe { *ideal };
        if wanted.group != 0 || u32::from(wanted.number) >= LOGICAL_PROCESSORS {
            return fail(ERROR_INVALID_PARAMETER);
        }
        if let Some(thread) = thread_of(h_thread) {
            old = guest_cpu::set_ideal_processor(thread, wanted.number);
        }
    }
    if !previous.is_null() {
        // SAFETY: `previous` is non-null and writable per the Win32 contract.
        unsafe {
            *previous = PROCESSOR_NUMBER {
                group: 0,
                number: old,
                reserved: 0,
            };
        }
    }
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_thread_ideal_processor_ex(
    h_thread: usize,
    ideal: *mut PROCESSOR_NUMBER,
) -> i32 {
    if ideal.is_null() {
        return fail(ERROR_INVALID_PARAMETER);
    }
    let number = thread_of(h_thread).map_or(0, guest_cpu::ideal_processor);
    // SAFETY: `ideal` is non-null and writable per the Win32 contract.
    unsafe {
        *ideal = PROCESSOR_NUMBER {
            group: 0,
            number,
            reserved: 0,
        };
    }
    set_last_error(ERROR_SUCCESS);
    1
}
}

#[cfg(test)]
mod tests;
