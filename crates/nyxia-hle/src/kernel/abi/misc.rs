//! Win64 ABI thunks for loader, errors, console/debug, encoding, XInput, and Rtl helpers.

use std::ffi::c_void;

use super::*;

nyxia_guest_fn! {
/// Win64 ABI thunk for `GetLastError`.
pub extern "win64" fn win64_get_last_error() -> u32 {
        get_last_error()
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `SetLastError`.
pub extern "win64" fn win64_set_last_error(dw_err_code: u32) {
        set_last_error(dw_err_code);
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `LoadLibraryA`.
///
/// # Safety
/// `lp_lib_file_name` must be null or a valid NUL-terminated ASCII C string.
pub unsafe extern "win64" fn win64_load_library_a(lp_lib_file_name: *const u8) -> usize {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if lp_lib_file_name.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: `lp_lib_file_name` is non-null and NUL-terminated per Win64 contract.
        let Ok(name) = (unsafe { CStr::from_ptr(lp_lib_file_name.cast()) }).to_str() else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        // SAFETY: caller guarantees loaded guest DLL callbacks/DllMain are valid Win64 code.
        let res = match unsafe {
            ctx.modules
                .load_library_handle(&*ctx.vfs, &ctx.memory, name, None)
        } {
            Ok(base) => {
                set_last_error(ERROR_SUCCESS);
                base
            }
            Err(_) => {
                set_last_error(ERROR_MOD_NOT_FOUND);
                0
            }
        };
        crate::trace::record_hle_call(format!("LoadLibraryA(\"{name}\") -> {res:#x}"));
        res
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `LoadLibraryW`.
///
/// # Safety
/// `lp_lib_file_name` must be null or a valid NUL-terminated UTF-16 string.
pub unsafe extern "win64" fn win64_load_library_w(lp_lib_file_name: *const u16) -> usize {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        // SAFETY: `lp_lib_file_name` is null-checked inside `read_utf16_z`.
        let Some(name) = (unsafe { read_utf16_z(lp_lib_file_name) }) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        // SAFETY: caller guarantees loaded guest DLL callbacks/DllMain are valid Win64 code.
        let res = match unsafe {
            ctx.modules
                .load_library_handle(&*ctx.vfs, &ctx.memory, &name, None)
        } {
            Ok(base) => {
                set_last_error(ERROR_SUCCESS);
                base
            }
            Err(_) => {
                set_last_error(ERROR_MOD_NOT_FOUND);
                0
            }
        };
        crate::trace::record_hle_call(format!("LoadLibraryW(\"{name}\") -> {res:#x}"));
        res
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `GetModuleHandleA`.
///
/// # Safety
/// `lp_module_name` must be null or a valid NUL-terminated ASCII C string.
pub unsafe extern "win64" fn win64_get_module_handle_a(lp_module_name: *const u8) -> usize {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        let name = if lp_module_name.is_null() {
            None
        } else {
            // SAFETY: `lp_module_name` is non-null and NUL-terminated per Win64 contract.
            let Ok(s) = (unsafe { CStr::from_ptr(lp_module_name.cast()) }).to_str() else {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            Some(s)
        };
        let res = match ctx.modules.get_module_handle(name) {
            Some(base) => {
                set_last_error(ERROR_SUCCESS);
                base
            }
            None => {
                set_last_error(ERROR_MOD_NOT_FOUND);
                0
            }
        };
        crate::trace::record_hle_call(format!(
            "GetModuleHandleA({}) -> {res:#x}",
            name.unwrap_or("<null>")
        ));
        res
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `GetModuleHandleW`.
///
/// # Safety
/// `lp_module_name` must be null or a valid NUL-terminated UTF-16 string.
pub unsafe extern "win64" fn win64_get_module_handle_w(lp_module_name: *const u16) -> usize {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        let owned = if lp_module_name.is_null() {
            None
        } else {
            // SAFETY: `lp_module_name` is null-checked inside `read_utf16_z`.
            let Some(s) = (unsafe { read_utf16_z(lp_module_name) }) else {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            Some(s)
        };
        let res = match ctx.modules.get_module_handle(owned.as_deref()) {
            Some(base) => {
                set_last_error(ERROR_SUCCESS);
                base
            }
            None => {
                set_last_error(ERROR_MOD_NOT_FOUND);
                0
            }
        };
        crate::trace::record_hle_call(format!(
            "GetModuleHandleW({}) -> {res:#x}",
            owned.as_deref().unwrap_or("<null>")
        ));
        res
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `GetProcAddress`.
///
/// # Safety
/// If `(lp_proc_name as usize) > 0xFFFF`, it must point to a valid NUL-terminated ASCII C string.
pub unsafe extern "win64" fn win64_get_proc_address(
        h_module: usize,
        lp_proc_name: *const u8,
    ) -> usize {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        let raw = lp_proc_name as usize;
        if raw == 0 || h_module == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let symbol = if raw <= 0xFFFF {
            ImportSymbol::Ordinal(raw as u16)
        } else {
            // SAFETY: `raw > 0xFFFF` indicates a C string pointer per Win64 `GetProcAddress` contract.
            let Ok(name) = (unsafe { CStr::from_ptr(lp_proc_name.cast()) }).to_str() else {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            ImportSymbol::Name {
                hint: 0,
                name: name.to_string(),
            }
        };
        let res = match ctx.modules.get_proc_address(h_module, &symbol) {
            Some(addr) => {
                set_last_error(ERROR_SUCCESS);
                addr
            }
            None => {
                set_last_error(ERROR_PROC_NOT_FOUND);
                0
            }
        };
        let mod_name = ctx
            .modules
            .module_name_for_handle(h_module)
            .unwrap_or_else(|| "<unknown>".to_string());
        let sym_display = match &symbol {
            ImportSymbol::Name { name, .. } => format!("\"{name}\""),
            ImportSymbol::Ordinal(ord) => format!("#{ord}"),
        };
        crate::trace::record_hle_call(format!(
            "GetProcAddress({mod_name} [{h_module:#x}], {sym_display}) -> {res:#x}"
        ));
        res
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `FreeLibrary`.
///
/// # Safety
/// If the library is unloaded, its `DllMain`/`TLS` detach callbacks must be valid Win64 code.
pub unsafe extern "win64" fn win64_free_library(h_lib_module: usize) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        // SAFETY: caller guarantees mapped teardown callbacks are valid Win64 code.
        match unsafe { ctx.modules.free_library(h_lib_module) } {
            Ok(true) => {
                set_last_error(ERROR_SUCCESS);
                1
            }
            _ => {
                set_last_error(ERROR_MOD_NOT_FOUND);
                0
            }
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `XInputGetState`.
///
/// # Safety
/// `p_state` must point to writable [`XInputState`] storage.
pub unsafe extern "win64" fn win64_xinput_get_state(
        dw_user_index: u32,
        p_state: *mut XInputState,
    ) -> u32 {
        let Some(ctx) = active_ctx() else {
            return ERROR_DEVICE_NOT_CONNECTED;
        };
        if p_state.is_null() {
            return ERROR_INVALID_PARAMETER;
        }
        match ctx.xinput_get_state(dw_user_index) {
            Ok(state) => {
                // SAFETY: `p_state` is non-null and writable per Win64 XInput contract.
                unsafe { *p_state = state };
                ERROR_SUCCESS
            }
            Err(code) => code,
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `XInputGetCapabilities`.
///
/// # Safety
/// `p_capabilities` must point to writable [`XInputCapabilities`] storage.
pub unsafe extern "win64" fn win64_xinput_get_capabilities(
        dw_user_index: u32,
        _dw_flags: u32,
        p_capabilities: *mut XInputCapabilities,
    ) -> u32 {
        let Some(ctx) = active_ctx() else {
            return ERROR_DEVICE_NOT_CONNECTED;
        };
        if p_capabilities.is_null() {
            return ERROR_INVALID_PARAMETER;
        }
        match ctx.xinput_get_capabilities(dw_user_index) {
            Ok(caps) => {
                // SAFETY: `p_capabilities` is non-null and writable per Win64 XInput contract.
                unsafe { *p_capabilities = caps };
                ERROR_SUCCESS
            }
            Err(code) => code,
        }
    }
}

pub(super) const STD_INPUT_VAL: isize = 0x1_0000_0001;
pub(super) const STD_OUTPUT_VAL: isize = 0x1_0000_0002;
pub(super) const STD_ERROR_VAL: isize = 0x1_0000_0003;
pub(super) const POINTER_COOKIE: usize = 0x5A5A_5A5A_A5A5_A5A5;

/// Win32 `FILETIME` (`#[repr(C)]`, 8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FILETIME {
    /// Low 32 bits.
    pub dw_low_date_time: u32,
    /// High 32 bits.
    pub dw_high_date_time: u32,
}

/// Win32 `CPINFO` (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CPINFO {
    /// Max bytes per character.
    pub max_char_size: u32,
    /// Default character.
    pub default_char: [u8; 2],
    /// Lead byte ranges.
    pub lead_byte: [u8; 12],
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!GetCommandLineA`.
pub extern "win64" fn win64_get_command_line_a() -> *const u8 {
        let Some(ctx) = active_ctx() else {
            return b"\0".as_ptr();
        };
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call("GetCommandLineA()".to_string());
        }
        ctx.command_line_a.as_ptr()
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!GetCommandLineW`.
pub extern "win64" fn win64_get_command_line_w() -> *const u16 {
        static EMPTY: [u16; 1] = [0];
        let Some(ctx) = active_ctx() else {
            return EMPTY.as_ptr();
        };
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call("GetCommandLineW()".to_string());
        }
        ctx.command_line_w.as_ptr()
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!GetEnvironmentStringsW`.
pub extern "win64" fn win64_get_environment_strings_w() -> *mut u16 {
        static EMPTY: [u16; 2] = [0, 0];
        let Some(ctx) = active_ctx() else {
            return EMPTY.as_ptr() as *mut u16;
        };
        ctx.env_strings_w.as_ptr() as *mut u16
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!FreeEnvironmentStringsW`.
pub extern "win64" fn win64_free_environment_strings_w(_penv: *mut u16) -> i32 {
        1
    }
}

fn exit_process_impl(u_exit_code: u32, trace_label: &str) {
    if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::ProcessExit) {
        crate::trace::record_hle_call(format!("{trace_label}(code={u_exit_code})"));
    }
    if let Some(ctx) = KernelContext::current() {
        *ctx.exit_code.lock().unwrap_or_else(|e| e.into_inner()) = Some(u_exit_code);
    }
    #[cfg(target_arch = "x86_64")]
    {
        let env = GUEST_EXIT_ENV.with(|c| c.get());
        if !env.is_null() {
            GUEST_EXIT_CODE.with(|c| c.set(u_exit_code));
            // SAFETY: `env` points to a live stack-pinned `GuestJumpBuf` in `run_guest_entry`.
            unsafe { nyxia_hle_longjmp(env) };
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!ExitProcess` (records exit code in [`KernelContext`] and
/// transfers control back to the active [`run_guest_entry`] landing pad).
pub extern "win64" fn win64_exit_process(u_exit_code: u32) {
        exit_process_impl(u_exit_code, "ExitProcess");
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!GetModuleFileNameA`.
///
/// # Safety
/// `lp_filename` must be writable for `n_size` bytes.
pub unsafe extern "win64" fn win64_get_module_file_name_a(
        _h_module: isize,
        lp_filename: *mut u8,
        n_size: u32,
    ) -> u32 {
        if lp_filename.is_null() || n_size == 0 {
            return 0;
        }
        let path = b"C:\\nyxia-guest.exe";
        let max_copy = (n_size as usize).saturating_sub(1);
        let copy_len = path.len().min(max_copy);
        // SAFETY: `lp_filename` is writable for `n_size` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(path.as_ptr(), lp_filename, copy_len);
            *lp_filename.add(copy_len) = 0;
        }
        copy_len as u32
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!GetModuleFileNameW`.
///
/// # Safety
/// `lp_filename` must be writable for `n_size` `u16` units.
pub unsafe extern "win64" fn win64_get_module_file_name_w(
        _h_module: isize,
        lp_filename: *mut u16,
        n_size: u32,
    ) -> u32 {
        if lp_filename.is_null() || n_size == 0 {
            return 0;
        }
        let units: Vec<u16> = "C:\\nyxia-guest.exe".encode_utf16().collect();
        let max_copy = (n_size as usize).saturating_sub(1);
        let copy_len = units.len().min(max_copy);
        // SAFETY: `lp_filename` is writable for `n_size` `u16` units.
        unsafe {
            std::ptr::copy_nonoverlapping(units.as_ptr(), lp_filename, copy_len);
            *lp_filename.add(copy_len) = 0;
        }
        copy_len as u32
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!GetStartupInfoW`.
///
/// # Safety
/// `lp_startup_info` must point to at least 104 bytes of writable `STARTUPINFOW` storage.
pub unsafe extern "win64" fn win64_get_startup_info_w(lp_startup_info: *mut u8) {
        if lp_startup_info.is_null() {
            return;
        }
        // Win64 `STARTUPINFOW` is 104 bytes; `cb` is the first `u32`.
        // SAFETY: Caller guarantees valid `STARTUPINFOW` buffer.
        unsafe {
            std::ptr::write_bytes(lp_startup_info, 0, 104);
            *(lp_startup_info as *mut u32) = 104;
        }
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "GetStartupInfoW(lp={:#x})",
                lp_startup_info as usize
            ));
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!GetSystemTimeAsFileTime`.
///
/// # Safety
/// `lp_system_time_as_file_time` must point to writable [`FILETIME`] storage.
pub unsafe extern "win64" fn win64_get_system_time_as_file_time(
        lp_system_time_as_file_time: *mut FILETIME,
    ) {
        if lp_system_time_as_file_time.is_null() {
            return;
        }
        // 100ns intervals between 1601-01-01 and 1970-01-01.
        const EPOCH_DIFF_100NS: u64 = 116_444_736_000_000_000;
        let unix_100ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| (d.as_nanos() / 100) as u64)
            .unwrap_or(0);
        let ft = EPOCH_DIFF_100NS.saturating_add(unix_100ns);
        // SAFETY: Checked non-null.
        unsafe {
            *lp_system_time_as_file_time = FILETIME {
                dw_low_date_time: ft as u32,
                dw_high_date_time: (ft >> 32) as u32,
            };
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!IsProcessorFeaturePresent`.
pub extern "win64" fn win64_is_processor_feature_present(processor_feature: u32) -> i32 {
        // Report standard x86-64 baseline features (FP, MMX, SSE, SSE2, SSE3, CMPXCHG16B, RDTSC, NX).
        match processor_feature {
            0 | 3 | 6 | 10 | 12 | 13 | 14 | 17 | 20 => 1,
            _ => 0,
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!IsDebuggerPresent`.
pub extern "win64" fn win64_is_debugger_present() -> i32 {
        0
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!SetUnhandledExceptionFilter`.
pub extern "win64" fn win64_set_unhandled_exception_filter(
        lp_top_level_exception_filter: usize,
    ) -> usize {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        let prev = ctx
            .unhandled_exception_filter
            .swap(lp_top_level_exception_filter, Ordering::AcqRel);
        ctx.unhandled_exception_filter_configured
            .store(true, Ordering::Release);
        if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::Exception) {
            crate::trace::record_hle_call(format!(
                "SetUnhandledExceptionFilter(filter={lp_top_level_exception_filter:#x}) -> {prev:#x}"
            ));
        }
        prev
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!UnhandledExceptionFilter`.
pub extern "win64" fn win64_unhandled_exception_filter(_exception_info: *const c_void) -> i32 {
        1 // EXCEPTION_EXECUTE_HANDLER
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!EncodePointer`.
pub extern "win64" fn win64_encode_pointer(ptr: usize) -> usize {
        ptr ^ POINTER_COOKIE
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!DecodePointer`.
pub extern "win64" fn win64_decode_pointer(ptr: usize) -> usize {
        ptr ^ POINTER_COOKIE
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!GetACP`.
pub extern "win64" fn win64_get_acp() -> u32 {
        65001 // CP_UTF8
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!GetCPInfo`.
///
/// # Safety
/// `lp_cp_info` must point to writable [`CPINFO`] storage.
pub unsafe extern "win64" fn win64_get_cp_info(code_page: u32, lp_cp_info: *mut CPINFO) -> i32 {
        if lp_cp_info.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let max_char = if code_page == 65001 { 4 } else { 1 };
        // SAFETY: Checked non-null.
        unsafe {
            *lp_cp_info = CPINFO {
                max_char_size: max_char,
                default_char: [b'?', 0],
                lead_byte: [0; 12],
            };
        }
        1
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!MultiByteToWideChar`.
///
/// # Safety
/// `src` and `dst` must be valid for their respective lengths.
pub unsafe extern "win64" fn win64_multi_byte_to_wide_char(
        _code_page: u32,
        _dw_flags: u32,
        lp_multi_byte_str: *const u8,
        cb_multi_byte: i32,
        lp_wide_char_str: *mut u16,
        cch_wide_char: i32,
    ) -> i32 {
        if lp_multi_byte_str.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let src_bytes: &[u8] = if cb_multi_byte < 0 {
            let mut len = 0usize;
            while len < 65536 {
                // SAFETY: Caller guarantees NUL-terminated string when `cb_multi_byte == -1`.
                if unsafe { *lp_multi_byte_str.add(len) } == 0 {
                    len += 1;
                    break;
                }
                len += 1;
            }
            // SAFETY: `len` bytes are valid.
            unsafe { std::slice::from_raw_parts(lp_multi_byte_str, len) }
        } else {
            // SAFETY: `cb_multi_byte` bytes are valid.
            unsafe { std::slice::from_raw_parts(lp_multi_byte_str, cb_multi_byte as usize) }
        };
        let utf16: Vec<u16> = String::from_utf8_lossy(src_bytes).encode_utf16().collect();
        if cch_wide_char == 0 {
            return utf16.len() as i32;
        }
        if lp_wide_char_str.is_null() || (cch_wide_char as usize) < utf16.len() {
            set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        // SAFETY: `lp_wide_char_str` has capacity >= `utf16.len()`.
        unsafe {
            std::ptr::copy_nonoverlapping(utf16.as_ptr(), lp_wide_char_str, utf16.len());
        }
        utf16.len() as i32
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!WideCharToMultiByte`.
///
/// # Safety
/// `src` and `dst` must be valid for their respective lengths.
pub unsafe extern "win64" fn win64_wide_char_to_multi_byte(
        _code_page: u32,
        _dw_flags: u32,
        lp_wide_char_str: *const u16,
        cch_wide_char: i32,
        lp_multi_byte_str: *mut u8,
        cb_multi_byte: i32,
        _lp_default_char: *const u8,
        _lp_used_default_char: *mut i32,
    ) -> i32 {
        if lp_wide_char_str.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let src_units: &[u16] = if cch_wide_char < 0 {
            let mut len = 0usize;
            while len < 65536 {
                // SAFETY: Caller guarantees NUL-terminated UTF-16 string.
                if unsafe { *lp_wide_char_str.add(len) } == 0 {
                    len += 1;
                    break;
                }
                len += 1;
            }
            // SAFETY: `len` units are valid.
            unsafe { std::slice::from_raw_parts(lp_wide_char_str, len) }
        } else {
            // SAFETY: `cch_wide_char` units are valid.
            unsafe { std::slice::from_raw_parts(lp_wide_char_str, cch_wide_char as usize) }
        };
        let utf8 = String::from_utf16_lossy(src_units);
        let bytes = utf8.as_bytes();
        if cb_multi_byte == 0 {
            return bytes.len() as i32;
        }
        if lp_multi_byte_str.is_null() || (cb_multi_byte as usize) < bytes.len() {
            set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        // SAFETY: `lp_multi_byte_str` has capacity >= `bytes.len()`.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), lp_multi_byte_str, bytes.len());
        }
        bytes.len() as i32
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!OutputDebugStringA`.
///
/// # Safety
/// `lp_output_string` (if non-null) must be a NUL-terminated ASCII/UTF-8 string.
pub unsafe extern "win64" fn win64_output_debug_string_a(lp_output_string: *const u8) {
        let Some(ctx) = KernelContext::current() else {
            return;
        };
        if lp_output_string.is_null() {
            return;
        }
        let mut len = 0usize;
        while len < 4096 {
            // SAFETY: Caller guarantees NUL-terminated string.
            if unsafe { *lp_output_string.add(len) } == 0 {
                break;
            }
            len += 1;
        }
        // SAFETY: `len` bytes are valid.
        let slice = unsafe { std::slice::from_raw_parts(lp_output_string, len) };
        let msg = String::from_utf8_lossy(slice).into_owned();
        crate::trace::record_hle_call(format!("OutputDebugStringA(\"{msg}\")"));
        ctx.debug_strings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(msg);
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!OutputDebugStringW`.
///
/// # Safety
/// `lp_output_string` (if non-null) must be a NUL-terminated UTF-16 string.
pub unsafe extern "win64" fn win64_output_debug_string_w(lp_output_string: *const u16) {
        let Some(ctx) = KernelContext::current() else {
            return;
        };
        if let Some(s) = unsafe { read_utf16_z(lp_output_string) } {
            crate::trace::record_hle_call(format!("OutputDebugStringW(\"{s}\")"));
            ctx.debug_strings
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(s);
        }
    }
}

fn split_command_line_args(cmd: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut has_token = false;
    for ch in cmd.chars() {
        match ch {
            '"' => {
                in_quotes = !in_quotes;
                has_token = true;
            }
            c if c.is_whitespace() && !in_quotes => {
                if has_token {
                    args.push(std::mem::take(&mut cur));
                    has_token = false;
                }
            }
            c => {
                cur.push(c);
                has_token = true;
            }
        }
    }
    if has_token {
        args.push(cur);
    }
    if args.is_empty() {
        args.push("nyxia.exe".to_string());
    }
    args
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `shell32!CommandLineToArgvW`.
///
/// # Safety
/// `lp_cmd_line` (if non-null) must be a NUL-terminated UTF-16 string and
/// `p_num_args` must point to writable `i32` storage.
pub unsafe extern "win64" fn win64_command_line_to_argv_w(
        lp_cmd_line: *const u16,
        p_num_args: *mut i32,
    ) -> *mut *mut u16 {
        let Some(ctx) = active_ctx() else {
            return std::ptr::null_mut();
        };
        if p_num_args.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return std::ptr::null_mut();
        }
        let cmd = unsafe { read_utf16_z(lp_cmd_line) }
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                let slice = &ctx.command_line_w;
                let end = slice.iter().position(|&c| c == 0).unwrap_or(slice.len());
                String::from_utf16_lossy(&slice[..end])
            });
        let args = split_command_line_args(&cmd);
        let utf16_args: Vec<Vec<u16>> = args
            .iter()
            .map(|a| a.encode_utf16().chain(std::iter::once(0)).collect())
            .collect();
        let table_bytes = (utf16_args.len() + 1) * std::mem::size_of::<usize>();
        let str_bytes: usize = utf16_args.iter().map(|v| v.len() * 2).sum();
        let total_bytes = table_bytes + str_bytes;
        let base = ctx.heap.alloc(ctx.heap.process_heap(), 0, total_bytes);
        if base == 0 {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return std::ptr::null_mut();
        }
        let table_ptr = base as *mut usize;
        let mut str_cursor = base + table_bytes;
        for (i, units) in utf16_args.iter().enumerate() {
            // SAFETY: `base` was allocated with `total_bytes` capacity.
            unsafe {
                *table_ptr.add(i) = str_cursor;
                std::ptr::copy_nonoverlapping(units.as_ptr(), str_cursor as *mut u16, units.len());
            }
            str_cursor += units.len() * 2;
        }
        // SAFETY: Trailing NULL pointer in argv table + valid `p_num_args`.
        unsafe {
            *table_ptr.add(utf16_args.len()) = 0;
            *p_num_args = utf16_args.len() as i32;
        }
        set_last_error(ERROR_SUCCESS);
        base as *mut *mut u16
    }
}

const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;

unsafe fn get_module_handle_from_address(addr: usize, ph_module: *mut usize) -> (i32, usize) {
    let base = crate::seh::lookup_module_base_for_pc(addr).unwrap_or(0);
    // SAFETY: caller guarantees `ph_module` is non-null and writable.
    unsafe { *ph_module = base };
    let ok = i32::from(base != 0);
    if base != 0 {
        set_last_error(ERROR_SUCCESS);
    } else {
        set_last_error(ERROR_MOD_NOT_FOUND);
    }
    (ok, base)
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!GetModuleHandleExA`.
///
/// # Safety
/// `ph_module` must be writable if non-null; `lp_module_name` must be null,
/// a valid NUL-terminated ASCII string, or an image address when `dw_flags & 4 != 0`.
pub unsafe extern "win64" fn win64_get_module_handle_ex_a(
        dw_flags: u32,
        lp_module_name: *const u8,
        ph_module: *mut usize,
    ) -> i32 {
        if ph_module.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if (dw_flags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS) != 0 {
            let addr = lp_module_name as usize;
            // SAFETY: `ph_module` is non-null and writable.
            let (ok, base) = unsafe { get_module_handle_from_address(addr, ph_module) };
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "GetModuleHandleExA(flags={dw_flags:#x}, addr={addr:#x}) -> {ok} (base={base:#x})"
                ));
            }
            return ok;
        }
        // SAFETY: caller guarantees `lp_module_name` is null or valid ASCII C string.
        let h = unsafe { win64_get_module_handle_a(lp_module_name) };
        // SAFETY: `ph_module` is non-null and writable.
        unsafe { *ph_module = h };
        let ok = i32::from(h != 0);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "GetModuleHandleExA(flags={dw_flags:#x}) -> {ok} (base={h:#x})"
            ));
        }
        ok
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!GetModuleHandleExW`.
///
/// # Safety
/// `ph_module` must be writable if non-null; `lp_module_name` must be null,
/// a valid UTF-16 string, or an image address when `dw_flags & 4 != 0`.
pub unsafe extern "win64" fn win64_get_module_handle_ex_w(
        dw_flags: u32,
        lp_module_name: *const u16,
        ph_module: *mut usize,
    ) -> i32 {
        if ph_module.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if (dw_flags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS) != 0 {
            let addr = lp_module_name as usize;
            // SAFETY: `ph_module` is non-null and writable.
            let (ok, base) = unsafe { get_module_handle_from_address(addr, ph_module) };
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "GetModuleHandleExW(flags={dw_flags:#x}, addr={addr:#x}) -> {ok} (base={base:#x})"
                ));
            }
            return ok;
        }
        // SAFETY: caller guarantees `lp_module_name` is null or valid UTF-16 string.
        let h = unsafe { win64_get_module_handle_w(lp_module_name) };
        // SAFETY: `ph_module` is non-null and writable.
        unsafe { *ph_module = h };
        let ok = i32::from(h != 0);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "GetModuleHandleExW(flags={dw_flags:#x}) -> {ok} (base={h:#x})"
            ));
        }
        ok
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!TerminateProcess`.
pub extern "win64" fn win64_terminate_process(_h_process: isize, u_exit_code: u32) -> i32 {
        exit_process_impl(u_exit_code, "TerminateProcess");
        1
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `RtlCaptureContext` (happy-path CRT/SEH stub: zeroes `CONTEXT`
/// and sets `CONTEXT_AMD64 | CONTEXT_CONTROL` without capturing live host registers).
///
/// # Safety
/// `context_record` (if non-null) must point to 1232 bytes of writable `CONTEXT` storage.
pub unsafe extern "win64" fn win64_rtl_capture_context(context_record: *mut u8) {
        if !context_record.is_null() {
            // SAFETY: Win64 `CONTEXT` is 1232 bytes.
            unsafe {
                std::ptr::write_bytes(context_record, 0, 1232);
                // ContextFlags at offset 0x30 = CONTEXT_AMD64 (0x0010_0000) | CONTEXT_CONTROL (0x1)
                *(context_record.add(0x30) as *mut u32) = 0x0010_0001;
            }
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `RtlLookupFunctionEntry`.
///
/// # Safety
/// `image_base` (if non-null) must be writable.
pub unsafe extern "win64" fn win64_rtl_lookup_function_entry(
        _control_pc: u64,
        image_base: *mut u64,
        _history_table: *mut u8,
    ) -> usize {
        if !image_base.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *image_base = 0 };
        }
        0
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `RtlVirtualUnwind`.
///
/// # Safety
/// `handler_data` and `establisher_frame` (if non-null) must be writable.
pub unsafe extern "win64" fn win64_rtl_virtual_unwind(
        _handler_type: u32,
        _image_base: u64,
        _control_pc: u64,
        _function_entry: usize,
        _context_record: *mut u8,
        handler_data: *mut usize,
        establisher_frame: *mut u64,
        _context_pointers: *mut u8,
    ) -> usize {
        if !handler_data.is_null() {
            unsafe { *handler_data = 0 };
        }
        if !establisher_frame.is_null() {
            unsafe { *establisher_frame = 0 };
        }
        0
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `RtlAddFunctionTable` (happy-path CRT/SEH stub: returns `TRUE`
/// without registering dynamic unwind tables).
pub extern "win64" fn win64_rtl_add_function_table(
        _function_table: usize,
        _entry_count: u32,
        _base_address: u64,
    ) -> u8 {
        1
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `RtlDeleteFunctionTable`.
pub extern "win64" fn win64_rtl_delete_function_table(_function_table: usize) -> u8 {
        1
    }
}
