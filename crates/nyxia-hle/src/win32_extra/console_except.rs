use std::ffi::c_void;

use crate::kernel::{ERROR_INVALID_PARAMETER, ERROR_SUCCESS};

use super::common::set_last_error;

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
pub(super) unsafe extern "win64" fn win64_get_console_screen_buffer_info(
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
pub(super) unsafe extern "win64" fn win64_get_console_window() -> usize {
    0
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_debug_break() {
    set_last_error(ERROR_SUCCESS);
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_add_vectored_exception_handler(first: u32, handler: usize) -> usize {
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
pub(super) unsafe extern "win64" fn win64_remove_vectored_exception_handler(handle: usize) -> u32 {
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
pub(super) unsafe extern "win64" fn win64_raise_exception(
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
pub(super) unsafe extern "win64" fn win64_raise_fail_fast_exception(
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
pub(super) unsafe extern "win64" fn win64_rtl_capture_stack_back_trace(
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
pub(super) unsafe extern "win64" fn win64_rtl_pc_to_file_header(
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
pub(super) unsafe extern "win64" fn win64_rtl_unwind(
    _target_frame: *mut c_void,
    _target_ip: *mut c_void,
    _exception_record: *mut c_void,
    _return_value: *mut c_void,
) {
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_rtl_unwind_ex(
    _target_frame: *mut c_void,
    _target_ip: *mut c_void,
    _exception_record: *mut c_void,
    _return_value: *mut c_void,
    _context_record: *mut c_void,
    _history_table: *mut c_void,
) {
}
}
