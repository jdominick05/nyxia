//! Win64 ABI thunks for synchronization primitives, waits, timers, and SLists.

use super::*;

nyxia_guest_fn! {
/// Win64 ABI thunk for `QueryPerformanceCounter`.
///
/// # Safety
/// `lp_performance_count` must point to writable `i64` storage.
pub unsafe extern "win64" fn win64_query_performance_counter(
        lp_performance_count: *mut i64,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if lp_performance_count.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: `lp_performance_count` is non-null and writable per Win64 contract.
        unsafe { *lp_performance_count = ctx.query_performance_counter() as i64 };
        1
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `QueryPerformanceFrequency`.
///
/// # Safety
/// `lp_frequency` must point to writable `i64` storage.
pub unsafe extern "win64" fn win64_query_performance_frequency(lp_frequency: *mut i64) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        if lp_frequency.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: `lp_frequency` is non-null and writable per Win64 contract.
        unsafe { *lp_frequency = ctx.query_performance_frequency() as i64 };
        1
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `Sleep`.
pub extern "win64" fn win64_sleep(dw_milliseconds: u32) {
        if let Some(ctx) = active_ctx() {
            let _observed = crate::kernel::observe_guest_wait(&[]);
            ctx.sleep_ms(dw_milliseconds);
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `CreateEventA`.
pub extern "win64" fn win64_create_event_a(
        _lp_event_attributes: usize,
        b_manual_reset: i32,
        b_initial_state: i32,
        _lp_name: *const u8,
    ) -> u64 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        let handle = ctx.create_event(b_manual_reset != 0, b_initial_state != 0);
        if handle == INVALID_HANDLE_VALUE {
            0
        } else {
            handle
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `SetEvent`.
pub extern "win64" fn win64_set_event(h_event: u64) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        i32::from(ctx.set_event(h_event).is_ok())
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `ResetEvent`.
pub extern "win64" fn win64_reset_event(h_event: u64) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        i32::from(ctx.reset_event(h_event).is_ok())
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `WaitForSingleObject`.
pub extern "win64" fn win64_wait_for_single_object(h_handle: u64, dw_milliseconds: u32) -> u32 {
        let Some(ctx) = active_ctx() else {
            return WAIT_FAILED;
        };
        ctx.wait_for_single_object(h_handle, dw_milliseconds)
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `WaitForMultipleObjects`.
///
/// # Safety
/// `lp_handles` must be readable for `n_count` `u64` handle elements.
pub unsafe extern "win64" fn win64_wait_for_multiple_objects(
        n_count: u32,
        lp_handles: *const u64,
        b_wait_all: i32,
        dw_milliseconds: u32,
    ) -> u32 {
        let Some(ctx) = active_ctx() else {
            return WAIT_FAILED;
        };
        let count = n_count as usize;
        if count == 0 || count > MAXIMUM_WAIT_OBJECTS || lp_handles.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return WAIT_FAILED;
        }
        // SAFETY: caller guarantees `lp_handles` points to `count` valid `u64` handles.
        let handles = unsafe { std::slice::from_raw_parts(lp_handles, count) };
        ctx.wait_for_multiple_objects(handles, b_wait_all != 0, dw_milliseconds)
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `InitializeCriticalSection`.
pub extern "win64" fn win64_initialize_critical_section(lp_critical_section: usize) {
        if let Some(ctx) = active_ctx() {
            ctx.initialize_critical_section(lp_critical_section);
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `InitializeCriticalSectionAndSpinCount`.
pub extern "win64" fn win64_initialize_critical_section_and_spin_count(
        lp_critical_section: usize,
        _dw_spin_count: u32,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        ctx.initialize_critical_section(lp_critical_section);
        1
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `EnterCriticalSection`.
pub extern "win64" fn win64_enter_critical_section(lp_critical_section: usize) {
        if let Some(ctx) = active_ctx() {
            ctx.enter_critical_section(lp_critical_section);
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `TryEnterCriticalSection`.
pub extern "win64" fn win64_try_enter_critical_section(lp_critical_section: usize) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        i32::from(ctx.try_enter_critical_section(lp_critical_section))
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `LeaveCriticalSection`.
pub extern "win64" fn win64_leave_critical_section(lp_critical_section: usize) {
        if let Some(ctx) = active_ctx() {
            ctx.leave_critical_section(lp_critical_section);
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `DeleteCriticalSection`.
pub extern "win64" fn win64_delete_critical_section(lp_critical_section: usize) {
        if let Some(ctx) = active_ctx() {
            ctx.delete_critical_section(lp_critical_section);
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `InitializeSRWLock`.
pub extern "win64" fn win64_initialize_srw_lock(srw_lock: usize) {
        if let Some(ctx) = active_ctx() {
            ctx.initialize_srw_lock(srw_lock);
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `AcquireSRWLockExclusive`.
pub extern "win64" fn win64_acquire_srw_lock_exclusive(srw_lock: usize) {
        if let Some(ctx) = active_ctx() {
            ctx.acquire_srw_exclusive(srw_lock);
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `ReleaseSRWLockExclusive`.
pub extern "win64" fn win64_release_srw_lock_exclusive(srw_lock: usize) {
        if let Some(ctx) = active_ctx() {
            ctx.release_srw_exclusive(srw_lock);
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `AcquireSRWLockShared`.
pub extern "win64" fn win64_acquire_srw_lock_shared(srw_lock: usize) {
        if let Some(ctx) = active_ctx() {
            ctx.acquire_srw_shared(srw_lock);
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `ReleaseSRWLockShared`.
pub extern "win64" fn win64_release_srw_lock_shared(srw_lock: usize) {
        if let Some(ctx) = active_ctx() {
            ctx.release_srw_shared(srw_lock);
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `TryAcquireSRWLockExclusive`.
pub extern "win64" fn win64_try_acquire_srw_lock_exclusive(srw_lock: usize) -> u8 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        u8::from(ctx.try_acquire_srw_exclusive(srw_lock))
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `TryAcquireSRWLockShared`.
pub extern "win64" fn win64_try_acquire_srw_lock_shared(srw_lock: usize) -> u8 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        u8::from(ctx.try_acquire_srw_shared(srw_lock))
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `InitializeConditionVariable`.
pub extern "win64" fn win64_initialize_condition_variable(cv: usize) {
        if let Some(ctx) = active_ctx() {
            ctx.initialize_condition_variable(cv);
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `SleepConditionVariableCS`.
pub extern "win64" fn win64_sleep_condition_variable_cs(
        cv: usize,
        cs: usize,
        dw_milliseconds: u32,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        i32::from(ctx.sleep_condition_variable_cs(cv, cs, dw_milliseconds))
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `SleepConditionVariableSRW`.
pub extern "win64" fn win64_sleep_condition_variable_srw(
        cv: usize,
        srw: usize,
        dw_milliseconds: u32,
        flags: u32,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        i32::from(ctx.sleep_condition_variable_srw(cv, srw, dw_milliseconds, flags))
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `WakeConditionVariable`.
pub extern "win64" fn win64_wake_condition_variable(cv: usize) {
        if let Some(ctx) = active_ctx() {
            ctx.wake_condition_variable(cv);
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `WakeAllConditionVariable`.
pub extern "win64" fn win64_wake_all_condition_variable(cv: usize) {
        if let Some(ctx) = active_ctx() {
            ctx.wake_all_condition_variable(cv);
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `CreateSemaphoreA`.
pub extern "win64" fn win64_create_semaphore_a(
        _lp_semaphore_attributes: usize,
        l_initial_count: i32,
        l_maximum_count: i32,
        _lp_name: *const u8,
    ) -> u64 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        ctx.create_semaphore(l_initial_count, l_maximum_count)
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `CreateSemaphoreW`.
pub extern "win64" fn win64_create_semaphore_w(
        _lp_semaphore_attributes: usize,
        l_initial_count: i32,
        l_maximum_count: i32,
        _lp_name: *const u16,
    ) -> u64 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        ctx.create_semaphore(l_initial_count, l_maximum_count)
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `ReleaseSemaphore`.
///
/// # Safety
/// `lp_previous_count` must be null or point to writable `i32` storage.
pub unsafe extern "win64" fn win64_release_semaphore(
        h_semaphore: u64,
        l_release_count: i32,
        lp_previous_count: *mut i32,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        match ctx.release_semaphore(h_semaphore, l_release_count) {
            Ok(prev) => {
                if !lp_previous_count.is_null() {
                    // SAFETY: `lp_previous_count` is non-null and writable per Win64 contract.
                    unsafe { *lp_previous_count = prev as i32 };
                }
                1
            }
            Err(_) => 0,
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `CreateMutexA`.
pub extern "win64" fn win64_create_mutex_a(
        _lp_mutex_attributes: usize,
        b_initial_owner: i32,
        _lp_name: *const u8,
    ) -> u64 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        ctx.create_mutex(b_initial_owner != 0)
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `CreateMutexW`.
pub extern "win64" fn win64_create_mutex_w(
        _lp_mutex_attributes: usize,
        b_initial_owner: i32,
        _lp_name: *const u16,
    ) -> u64 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        ctx.create_mutex(b_initial_owner != 0)
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `ReleaseMutex`.
pub extern "win64" fn win64_release_mutex(h_mutex: u64) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        i32::from(ctx.release_mutex(h_mutex).is_ok())
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `WaitOnAddress`.
///
/// # Safety
/// `address` and `compare_address` must be readable for `address_size` bytes.
pub unsafe extern "win64" fn win64_wait_on_address(
        address: *const u8,
        compare_address: *const u8,
        address_size: usize,
        dw_milliseconds: u32,
    ) -> i32 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        // SAFETY: caller guarantees `address` and `compare_address` are readable.
        i32::from(unsafe {
            ctx.wait_on_address(address, compare_address, address_size, dw_milliseconds)
        })
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `WakeByAddressSingle`.
pub extern "win64" fn win64_wake_by_address_single(address: usize) {
        if let Some(ctx) = active_ctx() {
            ctx.wake_by_address_single(address);
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `WakeByAddressAll`.
pub extern "win64" fn win64_wake_by_address_all(address: usize) {
        if let Some(ctx) = active_ctx() {
            ctx.wake_by_address_all(address);
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!InitializeSListHead`.
///
/// # Safety
/// `list_head` must point to 16 bytes of writable `SLIST_HEADER` storage.
pub unsafe extern "win64" fn win64_initialize_slist_head(list_head: *mut [u64; 2]) {
        if !list_head.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *list_head = [0, 0] };
        }
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!GetTickCount64`.
pub extern "win64" fn win64_get_tick_count64() -> u64 {
        let Some(ctx) = active_ctx() else {
            return 0;
        };
        let freq = u128::from(ctx.query_performance_frequency().max(1));
        let count = u128::from(ctx.query_performance_counter());
        ((count * 1000) / freq) as u64
    }
}

nyxia_guest_fn! {
/// Win64 ABI thunk for `kernel32!InitializeCriticalSectionEx`.
pub extern "win64" fn win64_initialize_critical_section_ex(
        cs: usize,
        _dw_spin_count: u32,
        _flags: u32,
    ) -> i32 {
        if let Some(ctx) = active_ctx() {
            ctx.initialize_critical_section(cs);
            1
        } else {
            0
        }
    }
}
