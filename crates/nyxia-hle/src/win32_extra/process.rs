use crate::tls_bridge::call_guest;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

use crate::gdk::S_OK;
use crate::kernel::{
    ERROR_FILE_NOT_FOUND, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS,
    KernelContext, abi,
};

use super::common::{
    ERROR_INSUFFICIENT_BUFFER, NEXT_PSM_REG, read_cstr, read_wstr, set_last_error,
};

// --- Process / Thread / Library ---

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_set_process_priority_boost(
    _h_process: usize,
    _b_disable_priority_boost: i32,
) -> i32 {
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_process_id(_process: usize) -> u32 {
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_thread_priority(_h_thread: usize) -> i32 {
    0 // THREAD_PRIORITY_NORMAL
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_open_thread(
    _desired_access: u32,
    _inherit_handle: i32,
    thread_id: u32,
) -> usize {
    set_last_error(ERROR_SUCCESS);
    (thread_id as usize) | 0x7000_0000
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_set_thread_priority(_h_thread: usize, _n_priority: i32) -> i32 {
    set_last_error(ERROR_SUCCESS);
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_suspend_thread(_h_thread: usize) -> u32 {
    set_last_error(ERROR_SUCCESS);
    0
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_load_library_ex_a(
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
pub(super) unsafe extern "win64" fn win64_load_library_ex_w(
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
pub(super) unsafe extern "win64" fn win64_get_system_directory_w(lp_buffer: *mut u16, u_size: u32) -> u32 {
    // SAFETY: caller guarantees `lp_buffer` validity per Win32 `GetSystemDirectoryW` contract.
    unsafe { write_static_utf16_dir("C:\\Windows\\System32", lp_buffer, u_size) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_windows_directory_w(lp_buffer: *mut u16, u_size: u32) -> u32 {
    // SAFETY: caller guarantees `lp_buffer` validity per Win32 `GetWindowsDirectoryW` contract.
    unsafe { write_static_utf16_dir("C:\\Windows", lp_buffer, u_size) }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_current_thread_stack_limits(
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

// --- PSM / WER / Named Pipes ---

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_register_app_notification(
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
pub(super) unsafe extern "win64" fn win64_unregister_app_notification(_registration: isize) -> u32 {
    ERROR_SUCCESS
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_wer_register_file(
    _pwz_file: *const u16,
    _reg_file_type: i32,
    _dw_flags: u32,
) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_set_named_pipe_handle_state(
    _h_named_pipe: usize,
    _lp_mode: *const u32,
    _lp_max_collection_count: *const u32,
    _lp_collect_data_timeout: *const u32,
) -> i32 {
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_wait_named_pipe_w(
    _lp_named_pipe_name: *const u16,
    _n_time_out: u32,
) -> i32 {
    set_last_error(ERROR_FILE_NOT_FOUND);
    0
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
pub(super) unsafe extern "win64" fn win64_get_environment_variable_a(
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
pub(super) unsafe extern "win64" fn win64_get_environment_variable_w(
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
pub(super) unsafe extern "win64" fn win64_set_environment_variable_a(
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
pub(super) unsafe extern "win64" fn win64_create_remote_thread_ex(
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
pub(super) unsafe extern "win64" fn win64_initialize_proc_thread_attribute_list(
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
pub(super) unsafe extern "win64" fn win64_update_proc_thread_attribute(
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
pub(super) unsafe extern "win64" fn win64_delete_proc_thread_attribute_list(_lp_attribute_list: *mut c_void) {}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_flush_process_write_buffers() {
    std::sync::atomic::fence(Ordering::SeqCst);
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_current_thread() -> usize {
    !0usize - 1 // 0xFFFF_FFFF_FFFF_FFFE
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_create_event_ex_w(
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
pub(super) unsafe extern "win64" fn win64_wait_for_multiple_objects_ex(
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
pub(super) unsafe extern "win64" fn win64_init_once_execute_once(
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
                    let out = &raw mut out_ctx;
                    call_guest(|| unsafe { f(init_once, parameter, out) })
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

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_get_system_time_adjustment(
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
pub(super) unsafe extern "win64" fn win64_get_tick_count() -> u32 {
    abi::win64_get_tick_count64() as u32
}
}
