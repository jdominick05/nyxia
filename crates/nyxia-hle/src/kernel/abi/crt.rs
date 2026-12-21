//! Win64 ABI thunks for minimal UCRT/MSVC runtime startup, memory, and heap helpers.

use super::misc::win64_exit_process;
use super::*;

nyxia_guest_fn! {
/// Win64 ABI thunk for `ucrtbase!_initterm`.
///
/// # Safety
/// `pfbegin..pfend` must be a valid range of `usize` function pointers (`extern "win64" fn()`).
pub unsafe extern "win64" fn win64_crt_initterm(pfbegin: *const usize, pfend: *const usize) {
        if pfbegin.is_null() || pfend.is_null() || pfbegin >= pfend {
            return;
        }
        let mut cur = pfbegin;
        while cur < pfend {
            // SAFETY: Caller guarantees valid function pointer table range.
            let addr = unsafe { *cur };
            if addr != 0 && crate::error::may_invoke_guest_callback(addr) {
                // SAFETY: Non-null `_initterm` entry is `extern "win64" fn()`.
                let f: nyxia_guest_fn_ptr!(unsafe extern "win64" fn()) = unsafe { std::mem::transmute(addr) };
                let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
                unsafe { f() };
            }
            cur = unsafe { cur.add(1) };
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `ucrtbase!_initterm_e`.
///
/// # Safety
/// `pfbegin..pfend` must be a valid range of `usize` function pointers (`extern "win64" fn() -> i32`).
pub unsafe extern "win64" fn win64_crt_initterm_e(
        pfbegin: *const usize,
        pfend: *const usize,
    ) -> i32 {
        if pfbegin.is_null() || pfend.is_null() || pfbegin >= pfend {
            return 0;
        }
        let mut cur = pfbegin;
        while cur < pfend {
            // SAFETY: Caller guarantees valid function pointer table range.
            let addr = unsafe { *cur };
            if addr != 0 && crate::error::may_invoke_guest_callback(addr) {
                // SAFETY: Non-null `_initterm_e` entry is `extern "win64" fn() -> i32`.
                let f: nyxia_guest_fn_ptr!(unsafe extern "win64" fn() -> i32)= unsafe { std::mem::transmute(addr) };
                let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
                let rc = unsafe { f() };
                if rc != 0 {
                    return rc;
                }
            } else if addr != 0 {
                return -1;
            }
            cur = unsafe { cur.add(1) };
        }
        0
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `ucrtbase!_crt_atexit`.
pub extern "win64" fn win64_crt_atexit(_func: usize) -> i32 {
        0
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `ucrtbase!_configure_narrow_argv`.
pub extern "win64" fn win64_crt_configure_narrow_argv(_mode: i32) -> i32 {
        0
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `ucrtbase!_configure_wide_argv`.
pub extern "win64" fn win64_crt_configure_wide_argv(_mode: i32) -> i32 {
        0
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `ucrtbase!_initialize_narrow_environment`.
pub extern "win64" fn win64_crt_initialize_narrow_environment() -> i32 {
        0
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `ucrtbase!_initialize_wide_environment`.
pub extern "win64" fn win64_crt_initialize_wide_environment() -> i32 {
        0
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `ucrtbase!__p___argc`.
pub extern "win64" fn win64_crt_p_argc() -> *mut i32 {
        static mut GUEST_ARGC: i32 = 1;
        std::ptr::addr_of_mut!(GUEST_ARGC)
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `ucrtbase!__p___argv`.
pub extern "win64" fn win64_crt_p_argv() -> *mut *mut *mut u8 {
        static mut ARG0: [u8; 16] = *b"nyxia-guest.exe\0";
        static mut ARGV_LIST: [*mut u8; 2] = [
            std::ptr::addr_of_mut!(ARG0) as *mut u8,
            std::ptr::null_mut(),
        ];
        static mut ARGV_PTR: *mut *mut u8 = std::ptr::addr_of_mut!(ARGV_LIST) as *mut *mut u8;
        std::ptr::addr_of_mut!(ARGV_PTR)
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `ucrtbase!__p___wargv`.
pub extern "win64" fn win64_crt_p_wargv() -> *mut *mut *mut u16 {
        static mut WARG0: [u16; 16] = [
            b'n' as u16,
            b'y' as u16,
            b'x' as u16,
            b'i' as u16,
            b'a' as u16,
            b'-' as u16,
            b'g' as u16,
            b'u' as u16,
            b'e' as u16,
            b's' as u16,
            b't' as u16,
            b'.' as u16,
            b'e' as u16,
            b'x' as u16,
            b'e' as u16,
            0,
        ];
        static mut WARGV_LIST: [*mut u16; 2] = [
            std::ptr::addr_of_mut!(WARG0) as *mut u16,
            std::ptr::null_mut(),
        ];
        static mut WARGV_PTR: *mut *mut u16 = std::ptr::addr_of_mut!(WARGV_LIST) as *mut *mut u16;
        std::ptr::addr_of_mut!(WARGV_PTR)
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `ucrtbase!_set_app_type`.
pub extern "win64" fn win64_crt_set_app_type(_app_type: i32) {}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `ucrtbase!_set_fmode`.
pub extern "win64" fn win64_crt_set_fmode(_mode: i32) -> i32 {
        0
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `memcpy`.
///
/// # Safety
/// `dst` and `src` must be valid for `count` bytes.
pub unsafe extern "win64" fn win64_crt_memcpy(
        dst: *mut u8,
        src: *const u8,
        count: usize,
    ) -> *mut u8 {
        if count > 0 && !dst.is_null() && !src.is_null() {
            unsafe { std::ptr::copy(src, dst, count) };
        }
        dst
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `memmove`.
///
/// # Safety
/// `dst` and `src` must be valid for `count` bytes.
pub unsafe extern "win64" fn win64_crt_memmove(
        dst: *mut u8,
        src: *const u8,
        count: usize,
    ) -> *mut u8 {
        if count > 0 && !dst.is_null() && !src.is_null() {
            unsafe { std::ptr::copy(src, dst, count) };
        }
        dst
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `memset`.
///
/// # Safety
/// `dst` must be writable for `count` bytes.
pub unsafe extern "win64" fn win64_crt_memset(dst: *mut u8, val: i32, count: usize) -> *mut u8 {
        if count > 0 && !dst.is_null() {
            unsafe { std::ptr::write_bytes(dst, val as u8, count) };
        }
        dst
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `memcmp`.
///
/// # Safety
/// `a` and `b` must be readable for `count` bytes.
pub unsafe extern "win64" fn win64_crt_memcmp(a: *const u8, b: *const u8, count: usize) -> i32 {
        if count == 0 || a.is_null() || b.is_null() {
            return 0;
        }
        let sa = unsafe { std::slice::from_raw_parts(a, count) };
        let sb = unsafe { std::slice::from_raw_parts(b, count) };
        match sa.cmp(sb) {
            std::cmp::Ordering::Less => -1,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `strlen`.
///
/// # Safety
/// `s` (if non-null) must be a NUL-terminated C string.
pub unsafe extern "win64" fn win64_crt_strlen(s: *const u8) -> usize {
        if s.is_null() {
            return 0;
        }
        unsafe { CStr::from_ptr(s.cast()).to_bytes().len() }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `malloc`.
pub extern "win64" fn win64_crt_malloc(size: usize) -> usize {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        ctx.heap.alloc(ctx.heap.process_heap(), 0, size)
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `calloc`.
pub extern "win64" fn win64_crt_calloc(num: usize, size: usize) -> usize {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        let Some(total) = num.checked_mul(size) else {
            return 0;
        };
        ctx.heap
            .alloc(ctx.heap.process_heap(), crate::HEAP_ZERO_MEMORY, total)
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `realloc`.
pub extern "win64" fn win64_crt_realloc(ptr: usize, new_size: usize) -> usize {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if ptr == 0 {
            return ctx.heap.alloc(ctx.heap.process_heap(), 0, new_size);
        }
        ctx.heap.realloc(ctx.heap.process_heap(), 0, ptr, new_size)
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `free`.
pub extern "win64" fn win64_crt_free(ptr: usize) {
        if ptr == 0 {
            return;
        }
        if let Some(ctx) = active_ctx() {
            ctx.heap.free(ctx.heap.process_heap(), ptr);
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `__C_specific_handler`.
pub extern "win64" fn win64_crt_c_specific_handler(
        _exception_record: usize,
        _establisher_frame: usize,
        _context_record: usize,
        _dispatcher_context: usize,
    ) -> i32 {
        1 // ExceptionContinueSearch
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `_cexit`.
pub extern "win64" fn win64_crt_cexit() {}
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `_register_onexit_function`.
pub extern "win64" fn win64_crt_register_onexit_function(_table: usize, _func: usize) -> i32 {
        0
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `_initialize_onexit_table`.
pub extern "win64" fn win64_crt_initialize_onexit_table(_table: usize) -> i32 {
        0
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `_seh_filter_exe` / `_seh_filter_dll`.
pub extern "win64" fn win64_crt_seh_filter(_xcpt_num: u32, _pxcpt_info: usize) -> i32 {
        1 // EXCEPTION_EXECUTE_HANDLER
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `_get_initial_narrow_environment`.
pub extern "win64" fn win64_crt_get_initial_narrow_environment() -> *mut *mut u8 {
        static mut EMPTY_ENV: [*mut u8; 1] = [std::ptr::null_mut()];
        std::ptr::addr_of_mut!(EMPTY_ENV) as *mut *mut u8
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `_get_initial_wide_environment`.
pub extern "win64" fn win64_crt_get_initial_wide_environment() -> *mut *mut u16 {
        static mut EMPTY_WENV: [*mut u16; 1] = [std::ptr::null_mut()];
        std::ptr::addr_of_mut!(EMPTY_WENV) as *mut *mut u16
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `abort` / `terminate`.
pub extern "win64" fn win64_crt_abort() {
        win64_exit_process(3);
    }
}
