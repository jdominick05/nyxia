//! Win64 ABI thunks for threads, TLS, FLS, and process/thread identifiers.

use super::*;

nyxia_guest_fn! {
/// Win64 ABI thunk for `TlsAlloc`.
pub extern "win64" fn win64_tls_alloc() -> u32 {
        let Some(ctx) = active_ctx() else {
            return TLS_OUT_OF_INDEXES;
        };
        let idx = ctx.tls.alloc();
        if idx == TLS_OUT_OF_INDEXES {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        } else {
            set_last_error(ERROR_SUCCESS);
        }
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!("TlsAlloc() -> {idx:#x}"));
        }
        idx
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `TlsFree`.
pub extern "win64" fn win64_tls_free(dw_tls_index: u32) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if ctx.tls.free(dw_tls_index) {
            set_last_error(ERROR_SUCCESS);
            1
        } else {
            set_last_error(ERROR_INVALID_PARAMETER);
            0
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `TlsGetValue`.
pub extern "win64" fn win64_tls_get_value(dw_tls_index: u32) -> usize {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        match ctx.tls.get_value(dw_tls_index) {
            Ok(v) => {
                set_last_error(ERROR_SUCCESS);
                v
            }
            Err(()) => {
                set_last_error(ERROR_INVALID_PARAMETER);
                0
            }
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `TlsSetValue`.
pub extern "win64" fn win64_tls_set_value(dw_tls_index: u32, lp_tls_value: usize) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if ctx.tls.set_value(dw_tls_index, lp_tls_value) {
            set_last_error(ERROR_SUCCESS);
            if crate::trace::should_trace_capped_hle_call() {
                crate::trace::record_hle_call(format!(
                    "TlsSetValue(idx={dw_tls_index:#x}, val={lp_tls_value:#x}) -> 1"
                ));
            }
            1
        } else {
            set_last_error(ERROR_INVALID_PARAMETER);
            0
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `CreateThread`.
///
/// # Safety
/// `lp_start_address` must point to valid `extern "win64" fn(usize) -> u32` code,
/// and `lp_thread_id` (when non-null) must point to writable `u32` storage.
pub unsafe extern "win64" fn win64_create_thread(
        _lp_thread_attributes: usize,
        dw_stack_size: usize,
        lp_start_address: usize,
        lp_parameter: usize,
        dw_creation_flags: u32,
        lp_thread_id: *mut u32,
    ) -> u64 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        // SAFETY: caller guarantees `lp_start_address` is valid Win64 thread entry code.
        let (handle, tid_out) = match unsafe {
            ctx.create_thread(
                dw_stack_size,
                lp_start_address,
                lp_parameter,
                dw_creation_flags,
            )
        } {
            Ok((handle, tid)) => {
                if !lp_thread_id.is_null() {
                    // SAFETY: `lp_thread_id` is non-null and writable per Win64 contract.
                    unsafe { *lp_thread_id = tid };
                }
                (handle, tid)
            }
            Err(_) => (0, 0),
        };
        crate::trace::record_hle_call(format!(
            "CreateThread(start={lp_start_address:#x}, param={lp_parameter:#x}, flags={dw_creation_flags:#x}) -> handle={handle:#x}, tid={tid_out}"
        ));
        handle
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `ResumeThread`.
pub extern "win64" fn win64_resume_thread(h_thread: u64) -> u32 {
        let Some(ctx) = active_ctx() else {
            return u32::MAX;
        };
        ctx.resume_thread(h_thread)
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `GetCurrentThreadId`.
pub extern "win64" fn win64_get_current_thread_id() -> u32 {
        current_thread_id() as u32
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `GetCurrentProcessId`.
pub extern "win64" fn win64_get_current_process_id() -> u32 {
        std::process::id()
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `SwitchToThread`.
pub extern "win64" fn win64_switch_to_thread() -> i32 {
        std::thread::yield_now();
        1
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `GetExitCodeThread`.
///
/// # Safety
/// `lp_exit_code` must point to writable `u32` storage.
pub unsafe extern "win64" fn win64_get_exit_code_thread(
        h_thread: u64,
        lp_exit_code: *mut u32,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if lp_exit_code.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        match ctx.get_exit_code_thread(h_thread) {
            Ok(code) => {
                // SAFETY: `lp_exit_code` is non-null and writable per Win64 contract.
                unsafe { *lp_exit_code = code };
                1
            }
            Err(_) => 0,
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!FlsAlloc`.
pub extern "win64" fn win64_fls_alloc(lp_callback: usize) -> u32 {
        let Some(ctx) = active_ctx() else {
            return u32::MAX;
        };
        let mut slots = ctx.fls_callbacks.lock().unwrap_or_else(|e| e.into_inner());
        let idx = if let Some((idx, slot)) = slots.iter_mut().enumerate().find(|(_, s)| s.is_none())
        {
            *slot = Some(lp_callback);
            idx as u32
        } else {
            let idx = slots.len();
            slots.push(Some(lp_callback));
            idx as u32
        };
        drop(slots);
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!("FlsAlloc(cb={lp_callback:#x}) -> {idx:#x}"));
        }
        idx
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!FlsFree`.
pub extern "win64" fn win64_fls_free(dw_fls_index: u32) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        let cb = {
            let mut slots = ctx.fls_callbacks.lock().unwrap_or_else(|e| e.into_inner());
            let Some(slot) = slots.get_mut(dw_fls_index as usize) else {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            let Some(cb) = slot.take() else {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            cb
        };
        let mut vals_to_free = Vec::new();
        {
            let mut vals = ctx.fls_values.lock().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<_> = vals
                .keys()
                .filter(|&&(_, idx)| idx == dw_fls_index)
                .copied()
                .collect();
            for k in keys {
                if let Some(v) = vals.remove(&k)
                    && v != 0
                {
                    vals_to_free.push(v);
                }
            }
        }
        if cb != 0 && crate::error::may_invoke_guest_callback(cb) {
            type FlsCallbackFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void));
            // SAFETY: `cb` was registered via `FlsAlloc`.
            let func: FlsCallbackFn = unsafe { std::mem::transmute(cb) };
            let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
            for v in vals_to_free {
                unsafe { func(v as *mut c_void) };
            }
        }
        1
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!FlsGetValue`.
pub extern "win64" fn win64_fls_get_value(dw_fls_index: u32) -> usize {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        let valid = ctx
            .fls_callbacks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(dw_fls_index as usize)
            .copied()
            .flatten()
            .is_some();
        if !valid {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let tid = std::thread::current().id();
        let val = ctx
            .fls_values
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(tid, dw_fls_index))
            .copied()
            .unwrap_or(0);
        set_last_error(ERROR_SUCCESS);
        val
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!FlsSetValue`.
pub extern "win64" fn win64_fls_set_value(dw_fls_index: u32, lp_fls_data: usize) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        let valid = ctx
            .fls_callbacks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(dw_fls_index as usize)
            .copied()
            .flatten()
            .is_some();
        if !valid {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let tid = std::thread::current().id();
        ctx.fls_values
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert((tid, dw_fls_index), lp_fls_data);
        set_last_error(ERROR_SUCCESS);
        if crate::trace::should_trace_capped_hle_call() {
            crate::trace::record_hle_call(format!(
                "FlsSetValue(idx={dw_fls_index:#x}, val={lp_fls_data:#x}) -> 1"
            ));
        }
        1
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!GetCurrentProcess`.
pub extern "win64" fn win64_get_current_process() -> isize {
        -1
    }
}
