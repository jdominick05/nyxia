//! Win64 ABI thunks for file, console, handle, and overlapped I/O operations.

use super::*;

nyxia_guest_fn! {
/// Win64 ABI thunk for `CreateFileA`.
///
/// # Safety
/// `lp_file_name` must be null or point to a valid NUL-terminated C string.
pub unsafe extern "win64" fn win64_create_file_a(
        lp_file_name: *const u8,
        dw_desired_access: u32,
        _dw_share_mode: u32,
        _lp_security_attributes: usize,
        dw_creation_disposition: u32,
        _dw_flags_and_attributes: u32,
        _h_template_file: u64,
    ) -> u64 {
        let Some(ctx) = active_ctx() else {
            return INVALID_HANDLE_VALUE;
        };
        if lp_file_name.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return INVALID_HANDLE_VALUE;
        }
        // SAFETY: `lp_file_name` is non-null and NUL-terminated per Win64 contract.
        let cstr = unsafe { CStr::from_ptr(lp_file_name.cast()) };
        let Ok(path) = cstr.to_str() else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return INVALID_HANDLE_VALUE;
        };
        let handle = ctx.create_file(path, dw_desired_access, dw_creation_disposition);
        crate::trace::record_hle_call(format!(
            "CreateFileA(\"{path}\", access={dw_desired_access:#x}, disp={dw_creation_disposition}) -> {handle:#x}"
        ));
        handle
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `CreateFileW`.
///
/// # Safety
/// `lp_file_name` must be null or point to a valid NUL-terminated UTF-16 string.
pub unsafe extern "win64" fn win64_create_file_w(
        lp_file_name: *const u16,
        dw_desired_access: u32,
        _dw_share_mode: u32,
        _lp_security_attributes: usize,
        dw_creation_disposition: u32,
        _dw_flags_and_attributes: u32,
        _h_template_file: u64,
    ) -> u64 {
        let Some(ctx) = active_ctx() else {
            return INVALID_HANDLE_VALUE;
        };
        // SAFETY: `lp_file_name` is null-checked inside `read_utf16_z`.
        let Some(path) = (unsafe { read_utf16_z(lp_file_name) }) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return INVALID_HANDLE_VALUE;
        };
        let handle = ctx.create_file(&path, dw_desired_access, dw_creation_disposition);
        crate::trace::record_hle_call(format!(
            "CreateFileW(\"{path}\", access={dw_desired_access:#x}, disp={dw_creation_disposition}) -> {handle:#x}"
        ));
        handle
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `ReadFile`.
///
/// # Safety
/// `lp_buffer` (when `n_number_of_bytes_to_read > 0`), `lp_number_of_bytes_read`
/// (when non-null), and `lp_overlapped` (when non-zero) must point to valid
/// writable guest memory.
pub unsafe extern "win64" fn win64_read_file(
        h_file: u64,
        lp_buffer: *mut u8,
        n_number_of_bytes_to_read: u32,
        lp_number_of_bytes_read: *mut u32,
        lp_overlapped: usize,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        let len = n_number_of_bytes_to_read as usize;
        if len > 0 && lp_buffer.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: caller provides writable buffer of `len` bytes.
        let slice = if len == 0 {
            &mut [][..]
        } else {
            unsafe { std::slice::from_raw_parts_mut(lp_buffer, len) }
        };
        if lp_overlapped == 0 {
            return match ctx.read_file(h_file, slice) {
                Ok(bytes_read) => {
                    if !lp_number_of_bytes_read.is_null() {
                        // SAFETY: `lp_number_of_bytes_read` is non-null and writable per Win64 contract.
                        unsafe { *lp_number_of_bytes_read = bytes_read };
                    }
                    if crate::trace::hle_trace_stderr_enabled() {
                        crate::trace::record_hle_call(format!(
                            "ReadFile(h={h_file:#x}, len={len}) -> 1 (read={bytes_read})"
                        ));
                    }
                    1
                }
                Err(_) => {
                    if crate::trace::hle_trace_stderr_enabled() {
                        crate::trace::record_hle_call(format!(
                            "ReadFile(h={h_file:#x}, len={len}) -> 0"
                        ));
                    }
                    0
                }
            };
        }

        // SAFETY: `lp_overlapped` is non-zero and points to writable `Overlapped` storage.
        let ov = unsafe { &mut *(lp_overlapped as *mut Overlapped) };
        let event_handle = ov.h_event & !1;
        let offset = (u64::from(ov.offset_high) << 32) | u64::from(ov.offset);
        match ctx.read_file_at(h_file, offset, slice) {
            Ok((_bytes_read, true)) => {
                ov.internal = STATUS_END_OF_FILE;
                ov.internal_high = 0;
                if !lp_number_of_bytes_read.is_null() {
                    // SAFETY: `lp_number_of_bytes_read` is non-null and writable per Win64 contract.
                    unsafe { *lp_number_of_bytes_read = 0 };
                }
                if event_handle != 0 {
                    let _ = ctx.set_event(event_handle);
                }
                set_last_error(ERROR_HANDLE_EOF);
                if crate::trace::hle_trace_stderr_enabled() {
                    crate::trace::record_hle_call(format!(
                        "ReadFile(h={h_file:#x}, len={len}, ov_off={offset:#x}) -> 0 (EOF)"
                    ));
                }
                0
            }
            Ok((bytes_read, false)) => {
                ov.internal = 0;
                ov.internal_high = bytes_read as usize;
                if !lp_number_of_bytes_read.is_null() {
                    // SAFETY: `lp_number_of_bytes_read` is non-null and writable per Win64 contract.
                    unsafe { *lp_number_of_bytes_read = bytes_read };
                }
                if event_handle != 0 {
                    let _ = ctx.set_event(event_handle);
                }
                set_last_error(ERROR_SUCCESS);
                if crate::trace::hle_trace_stderr_enabled() {
                    crate::trace::record_hle_call(format!(
                        "ReadFile(h={h_file:#x}, len={len}, ov_off={offset:#x}) -> 1 (read={bytes_read})"
                    ));
                }
                1
            }
            Err(_) => {
                let err = get_last_error();
                ov.internal = if err == ERROR_ACCESS_DENIED {
                    STATUS_ACCESS_DENIED
                } else {
                    STATUS_INVALID_HANDLE
                };
                if crate::trace::hle_trace_stderr_enabled() {
                    crate::trace::record_hle_call(format!(
                        "ReadFile(h={h_file:#x}, len={len}, ov_off={offset:#x}) -> 0 (err={err})"
                    ));
                }
                0
            }
        }
    }
}

unsafe fn get_overlapped_result_impl(
    h_file: u64,
    lp_overlapped: *const Overlapped,
    lp_number_of_bytes_transferred: *mut u32,
    wait_timeout_ms: Option<u32>,
    fn_name: &str,
) -> i32 {
    let Some(ctx) = active_ctx() else {
        return 0;
    };
    if lp_overlapped.is_null() || lp_number_of_bytes_transferred.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if ctx.handles().get_file(HleHandle::from_raw(h_file)).is_err() {
        set_last_error(ERROR_INVALID_HANDLE);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "{fn_name}(h={h_file:#x}) -> 0 (invalid handle)"
            ));
        }
        return 0;
    }
    // SAFETY: `lp_overlapped` is validated non-null above.
    let ov = unsafe { &*lp_overlapped };
    if let Some(timeout_ms) = wait_timeout_ms {
        let event_handle = ov.h_event & !1;
        if event_handle != 0 {
            let _ = ctx.wait_for_single_object(event_handle, timeout_ms);
        }
    }
    let transferred = ov.internal_high.min(u32::MAX as usize) as u32;
    // SAFETY: `lp_number_of_bytes_transferred` is validated non-null above.
    unsafe { *lp_number_of_bytes_transferred = transferred };
    if ov.internal == STATUS_END_OF_FILE {
        set_last_error(ERROR_HANDLE_EOF);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "{fn_name}(h={h_file:#x}) -> 0 (EOF, bytes={transferred})"
            ));
        }
        return 0;
    }
    if ov.internal != 0 {
        let err = if ov.internal == STATUS_ACCESS_DENIED {
            ERROR_ACCESS_DENIED
        } else {
            ERROR_INVALID_HANDLE
        };
        set_last_error(err);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "{fn_name}(h={h_file:#x}) -> 0 (status={:#x})",
                ov.internal
            ));
        }
        return 0;
    }
    set_last_error(ERROR_SUCCESS);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "{fn_name}(h={h_file:#x}) -> 1 (bytes={transferred})"
        ));
    }
    1
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `GetOverlappedResult`.
///
/// # Safety
/// `lp_overlapped` and `lp_number_of_bytes_transferred` must point to valid guest memory.
pub unsafe extern "win64" fn win64_get_overlapped_result(
        h_file: u64,
        lp_overlapped: *const Overlapped,
        lp_number_of_bytes_transferred: *mut u32,
        b_wait: i32,
    ) -> i32 {
        let wait_timeout = if b_wait != 0 { Some(INFINITE) } else { None };
        // SAFETY: Caller guarantees pointer validity.
        unsafe {
            get_overlapped_result_impl(
                h_file,
                lp_overlapped,
                lp_number_of_bytes_transferred,
                wait_timeout,
                "GetOverlappedResult",
            )
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `GetOverlappedResultEx`.
///
/// # Safety
/// `lp_overlapped` and `lp_number_of_bytes_transferred` must point to valid guest memory.
pub unsafe extern "win64" fn win64_get_overlapped_result_ex(
        h_file: u64,
        lp_overlapped: *const Overlapped,
        lp_number_of_bytes_transferred: *mut u32,
        dw_milliseconds: u32,
        _b_alertable: i32,
    ) -> i32 {
        let wait_timeout = if dw_milliseconds != 0 {
            Some(dw_milliseconds)
        } else {
            None
        };
        // SAFETY: Caller guarantees pointer validity.
        unsafe {
            get_overlapped_result_impl(
                h_file,
                lp_overlapped,
                lp_number_of_bytes_transferred,
                wait_timeout,
                "GetOverlappedResultEx",
            )
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `SetFilePointerEx`.
///
/// # Safety
/// `lp_new_file_pointer` must be null or point to writable `i64` storage.
pub unsafe extern "win64" fn win64_set_file_pointer_ex(
        h_file: u64,
        li_distance_to_move: i64,
        lp_new_file_pointer: *mut i64,
        dw_move_method: u32,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        match ctx.set_file_pointer_ex(h_file, li_distance_to_move, dw_move_method) {
            Ok(pos) => {
                if !lp_new_file_pointer.is_null() {
                    // SAFETY: `lp_new_file_pointer` is non-null and writable per caller contract.
                    unsafe { *lp_new_file_pointer = pos as i64 };
                }
                if crate::trace::hle_trace_stderr_enabled() {
                    crate::trace::record_hle_call(format!(
                        "SetFilePointerEx(h={h_file:#x}, dist={li_distance_to_move}, method={dw_move_method}) -> 1 (pos={pos})"
                    ));
                }
                1
            }
            Err(_) => {
                if crate::trace::hle_trace_stderr_enabled() {
                    crate::trace::record_hle_call(format!(
                        "SetFilePointerEx(h={h_file:#x}, dist={li_distance_to_move}, method={dw_move_method}) -> 0"
                    ));
                }
                0
            }
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `GetFileSizeEx`.
///
/// # Safety
/// `lp_file_size` must point to writable `i64` storage.
pub unsafe extern "win64" fn win64_get_file_size_ex(
        h_file: u64,
        lp_file_size: *mut i64,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if lp_file_size.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        match ctx.get_file_size_ex(h_file) {
            Ok(sz) => {
                // SAFETY: `lp_file_size` is non-null and writable per caller contract.
                unsafe { *lp_file_size = sz as i64 };
                if crate::trace::hle_trace_stderr_enabled() {
                    crate::trace::record_hle_call(format!(
                        "GetFileSizeEx(h={h_file:#x}) -> 1 (size={sz})"
                    ));
                }
                1
            }
            Err(_) => {
                if crate::trace::hle_trace_stderr_enabled() {
                    crate::trace::record_hle_call(format!("GetFileSizeEx(h={h_file:#x}) -> 0"));
                }
                0
            }
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `CloseHandle`.
pub extern "win64" fn win64_close_handle(h_object: u64) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        i32::from(ctx.close_handle(h_object).is_ok())
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!GetStdHandle`.
pub extern "win64" fn win64_get_std_handle(n_std_handle: u32) -> isize {
        match n_std_handle as i32 {
            -10 => STD_INPUT_VAL,
            -11 => STD_OUTPUT_VAL,
            -12 => STD_ERROR_VAL,
            _ => {
                set_last_error(ERROR_INVALID_PARAMETER);
                INVALID_HANDLE_VALUE as isize
            }
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!GetFileType`.
pub extern "win64" fn win64_get_file_type(h_file: isize) -> u32 {
        if matches!(h_file, STD_INPUT_VAL | STD_OUTPUT_VAL | STD_ERROR_VAL) {
            return 2; // FILE_TYPE_CHAR
        }
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if ctx
            .handles
            .get_file(HleHandle::from_raw(h_file as u64))
            .is_ok()
        {
            return 1; // FILE_TYPE_DISK
        }
        set_last_error(ERROR_INVALID_HANDLE);
        0
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!WriteFile`.
///
/// # Safety
/// `lp_buffer` must be readable for `n_number_of_bytes_to_write` bytes,
/// `lp_number_of_bytes_written` (if non-null) must be writable, and
/// `lp_overlapped` (if non-null) must point to writable `Overlapped` storage.
pub unsafe extern "win64" fn win64_write_file(
        h_file: isize,
        lp_buffer: *const u8,
        n_number_of_bytes_to_write: u32,
        lp_number_of_bytes_written: *mut u32,
        lp_overlapped: *mut c_void,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if lp_buffer.is_null() && n_number_of_bytes_to_write > 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Caller guarantees `n_number_of_bytes_to_write` readable bytes.
        let bytes = if n_number_of_bytes_to_write == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(lp_buffer, n_number_of_bytes_to_write as usize) }
        };
        if h_file == STD_OUTPUT_VAL {
            ctx.stdout_log
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend_from_slice(bytes);
            if !lp_number_of_bytes_written.is_null() {
                // SAFETY: Checked non-null.
                unsafe { *lp_number_of_bytes_written = n_number_of_bytes_to_write };
            }
            set_last_error(ERROR_SUCCESS);
            return 1;
        }
        if h_file == STD_ERROR_VAL {
            ctx.stderr_log
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend_from_slice(bytes);
            if !lp_number_of_bytes_written.is_null() {
                // SAFETY: Checked non-null.
                unsafe { *lp_number_of_bytes_written = n_number_of_bytes_to_write };
            }
            set_last_error(ERROR_SUCCESS);
            return 1;
        }

        let handle = h_file as u64;
        if lp_overlapped.is_null() {
            return match ctx.write_file(handle, bytes) {
                Ok(written) => {
                    if !lp_number_of_bytes_written.is_null() {
                        // SAFETY: Checked non-null.
                        unsafe { *lp_number_of_bytes_written = written };
                    }
                    if crate::trace::hle_trace_stderr_enabled() {
                        crate::trace::record_hle_call(format!(
                            "WriteFile(h={handle:#x}, len={}) -> 1 (written={written})",
                            bytes.len()
                        ));
                    }
                    1
                }
                Err(_) => {
                    if !lp_number_of_bytes_written.is_null() {
                        // SAFETY: Checked non-null.
                        unsafe { *lp_number_of_bytes_written = 0 };
                    }
                    if crate::trace::hle_trace_stderr_enabled() {
                        crate::trace::record_hle_call(format!(
                            "WriteFile(h={handle:#x}, len={}) -> 0 (err={})",
                            bytes.len(),
                            get_last_error()
                        ));
                    }
                    0
                }
            };
        }

        // SAFETY: `lp_overlapped` is non-null and points to writable `Overlapped` storage.
        let ov = unsafe { &mut *(lp_overlapped as *mut Overlapped) };
        let event_handle = ov.h_event & !1;
        let offset = (u64::from(ov.offset_high) << 32) | u64::from(ov.offset);
        match ctx.write_file_at(handle, offset, bytes) {
            Ok(written) => {
                ov.internal = 0;
                ov.internal_high = written as usize;
                if !lp_number_of_bytes_written.is_null() {
                    // SAFETY: Checked non-null.
                    unsafe { *lp_number_of_bytes_written = written };
                }
                if event_handle != 0 {
                    let _ = ctx.set_event(event_handle);
                }
                set_last_error(ERROR_SUCCESS);
                if crate::trace::hle_trace_stderr_enabled() {
                    crate::trace::record_hle_call(format!(
                        "WriteFile(h={handle:#x}, len={}, ov_off={offset:#x}) -> 1 (written={written})",
                        bytes.len()
                    ));
                }
                1
            }
            Err(_) => {
                let err = get_last_error();
                ov.internal = if err == ERROR_ACCESS_DENIED {
                    STATUS_ACCESS_DENIED
                } else {
                    STATUS_INVALID_HANDLE
                };
                ov.internal_high = 0;
                if !lp_number_of_bytes_written.is_null() {
                    // SAFETY: Checked non-null.
                    unsafe { *lp_number_of_bytes_written = 0 };
                }
                if event_handle != 0 {
                    let _ = ctx.set_event(event_handle);
                }
                set_last_error(err);
                if crate::trace::hle_trace_stderr_enabled() {
                    crate::trace::record_hle_call(format!(
                        "WriteFile(h={handle:#x}, len={}, ov_off={offset:#x}) -> 0 (err={err})",
                        bytes.len()
                    ));
                }
                0
            }
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!WriteConsoleA`.
///
/// # Safety
/// `lp_buffer` must be readable for `n_number_of_chars_to_write` bytes.
pub unsafe extern "win64" fn win64_write_console_a(
        h_console_output: isize,
        lp_buffer: *const u8,
        n_number_of_chars_to_write: u32,
        lp_number_of_chars_written: *mut u32,
        _lp_reserved: *mut c_void,
    ) -> i32 {
        unsafe {
            win64_write_file(
                h_console_output,
                lp_buffer,
                n_number_of_chars_to_write,
                lp_number_of_chars_written,
                std::ptr::null_mut(),
            )
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!WriteConsoleW`.
///
/// # Safety
/// `lp_buffer` must be readable for `n_number_of_chars_to_write` `u16` units.
pub unsafe extern "win64" fn win64_write_console_w(
        h_console_output: isize,
        lp_buffer: *const u16,
        n_number_of_chars_to_write: u32,
        lp_number_of_chars_written: *mut u32,
        _lp_reserved: *mut c_void,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if lp_buffer.is_null() && n_number_of_chars_to_write > 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Caller guarantees `n_number_of_chars_to_write` valid `u16` units.
        let units = if n_number_of_chars_to_write == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(lp_buffer, n_number_of_chars_to_write as usize) }
        };
        let text = String::from_utf16_lossy(units);
        if h_console_output == STD_OUTPUT_VAL {
            ctx.stdout_log
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend_from_slice(text.as_bytes());
        } else if h_console_output == STD_ERROR_VAL {
            ctx.stderr_log
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend_from_slice(text.as_bytes());
        } else {
            set_last_error(ERROR_INVALID_HANDLE);
            return 0;
        }
        if !lp_number_of_chars_written.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *lp_number_of_chars_written = n_number_of_chars_to_write };
        }
        set_last_error(ERROR_SUCCESS);
        1
    }
}
