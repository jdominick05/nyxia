//! Clean-room Win32 Threadpool (`kernel32` / `kernelbase`) HLE.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::time::Duration;

use crate::exports::ExportRegistry;
use crate::kernel::{ERROR_INVALID_PARAMETER, ERROR_SUCCESS, KernelContext, set_last_error};

struct WorkState {
    handle: usize,
    callback: usize,
    context: usize,
    in_flight: Mutex<usize>,
    cv: Condvar,
}

struct TimerState {
    handle: usize,
    callback: usize,
    context: usize,
    generation: AtomicU64,
    cancelled: AtomicBool,
    in_flight: Mutex<usize>,
    cv: Condvar,
}

struct WaitState {
    handle: usize,
    callback: usize,
    context: usize,
    generation: AtomicU64,
    cancelled: AtomicBool,
    in_flight: Mutex<usize>,
    cv: Condvar,
}

static NEXT_TP_HANDLE: AtomicUsize = AtomicUsize::new(0x5450_0001);
static WORK_TABLE: LazyLock<Mutex<HashMap<usize, Arc<WorkState>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static TIMER_TABLE: LazyLock<Mutex<HashMap<usize, Arc<TimerState>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static WAIT_TABLE: LazyLock<Mutex<HashMap<usize, Arc<WaitState>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn alloc_tp_handle() -> usize {
    NEXT_TP_HANDLE.fetch_add(1, Ordering::Relaxed)
}

/// `CreateThreadpoolWork(pfnwk, pv, pcbe)`.
pub extern "win64" fn win64_create_threadpool_work(
    pfnwk: usize,
    pv: usize,
    _pcbe: *const c_void,
) -> usize {
    if pfnwk == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let handle = alloc_tp_handle();
    let state = Arc::new(WorkState {
        handle,
        callback: pfnwk,
        context: pv,
        in_flight: Mutex::new(0),
        cv: Condvar::new(),
    });
    WORK_TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(handle, state);
    set_last_error(ERROR_SUCCESS);
    handle
}

/// `SubmitThreadpoolWork(pwk)`.
pub extern "win64" fn win64_submit_threadpool_work(pwk: usize) {
    let state = WORK_TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&pwk)
        .cloned();
    let Some(state) = state else {
        return;
    };
    {
        let mut count = state.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        *count += 1;
    }
    let ctx = KernelContext::current();
    std::thread::spawn(move || {
        let _guard = ctx.as_ref().map(KernelContext::enter);
        // SAFETY: `state.callback` is a guest `PTP_WORK_CALLBACK`.
        let cb: unsafe extern "win64" fn(usize, usize, usize) =
            unsafe { std::mem::transmute(state.callback) };
        unsafe { cb(0, state.context, state.handle) };
        let mut count = state.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_sub(1);
        state.cv.notify_all();
    });
}

/// `WaitForThreadpoolWorkCallbacks(pwk, fCancelPendingCallbacks)`.
pub extern "win64" fn win64_wait_for_threadpool_work_callbacks(
    pwk: usize,
    _f_cancel_pending_callbacks: i32,
) {
    let state = WORK_TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&pwk)
        .cloned();
    let Some(state) = state else {
        return;
    };
    let mut count = state.in_flight.lock().unwrap_or_else(|e| e.into_inner());
    while *count > 0 {
        count = state.cv.wait(count).unwrap_or_else(|e| e.into_inner());
    }
}

/// `CloseThreadpoolWork(pwk)`.
pub extern "win64" fn win64_close_threadpool_work(pwk: usize) {
    WORK_TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&pwk);
}

/// `CreateThreadpoolTimer(pfnti, pv, pcbe)`.
pub extern "win64" fn win64_create_threadpool_timer(
    pfnti: usize,
    pv: usize,
    _pcbe: *const c_void,
) -> usize {
    if pfnti == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let handle = alloc_tp_handle();
    let state = Arc::new(TimerState {
        handle,
        callback: pfnti,
        context: pv,
        generation: AtomicU64::new(0),
        cancelled: AtomicBool::new(false),
        in_flight: Mutex::new(0),
        cv: Condvar::new(),
    });
    TIMER_TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(handle, state);
    set_last_error(ERROR_SUCCESS);
    handle
}

/// `SetThreadpoolTimer(pti, pftDueTime, msPeriod, msWindowLength)`.
///
/// # Safety
/// `pft_due_time`, when non-null, must point to a readable `i64` FILETIME value.
pub unsafe extern "win64" fn win64_set_threadpool_timer(
    pti: usize,
    pft_due_time: *const i64,
    ms_period: u32,
    _ms_window_length: u32,
) {
    let state = TIMER_TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&pti)
        .cloned();
    let Some(state) = state else {
        return;
    };
    let generation = state.generation.fetch_add(1, Ordering::AcqRel) + 1;
    if pft_due_time.is_null() {
        state.cancelled.store(true, Ordering::Release);
        return;
    }
    state.cancelled.store(false, Ordering::Release);
    // SAFETY: Checked non-null above.
    let due_100ns = unsafe { *pft_due_time };
    let delay_ms = if due_100ns < 0 {
        ((-due_100ns) / 10_000).min(50) as u64
    } else {
        0
    };
    if ms_period == 0 || due_100ns <= 0 {
        {
            let mut count = state.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            *count += 1;
        }
        let ctx = KernelContext::current();
        std::thread::spawn(move || {
            if delay_ms > 0 {
                std::thread::sleep(Duration::from_millis(delay_ms));
            }
            if !state.cancelled.load(Ordering::Acquire)
                && state.generation.load(Ordering::Acquire) == generation
            {
                let _guard = ctx.as_ref().map(KernelContext::enter);
                // SAFETY: `state.callback` is a guest `PTP_TIMER_CALLBACK`.
                let cb: unsafe extern "win64" fn(usize, usize, usize) =
                    unsafe { std::mem::transmute(state.callback) };
                unsafe { cb(0, state.context, state.handle) };
            }
            let mut count = state.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            *count = count.saturating_sub(1);
            state.cv.notify_all();
        });
    }
}

/// `WaitForThreadpoolTimerCallbacks(pti, fCancelPendingCallbacks)`.
pub extern "win64" fn win64_wait_for_threadpool_timer_callbacks(
    pti: usize,
    f_cancel_pending_callbacks: i32,
) {
    let state = TIMER_TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&pti)
        .cloned();
    let Some(state) = state else {
        return;
    };
    if f_cancel_pending_callbacks != 0 {
        state.cancelled.store(true, Ordering::Release);
    }
    let mut count = state.in_flight.lock().unwrap_or_else(|e| e.into_inner());
    while *count > 0 {
        count = state.cv.wait(count).unwrap_or_else(|e| e.into_inner());
    }
}

/// `CloseThreadpoolTimer(pti)`.
pub extern "win64" fn win64_close_threadpool_timer(pti: usize) {
    if let Some(state) = TIMER_TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&pti)
    {
        state.cancelled.store(true, Ordering::Release);
    }
}

/// `CreateThreadpoolWait(pfnwa, pv, pcbe)`.
pub extern "win64" fn win64_create_threadpool_wait(
    pfnwa: usize,
    pv: usize,
    _pcbe: *const c_void,
) -> usize {
    if pfnwa == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let handle = alloc_tp_handle();
    let state = Arc::new(WaitState {
        handle,
        callback: pfnwa,
        context: pv,
        generation: AtomicU64::new(0),
        cancelled: AtomicBool::new(false),
        in_flight: Mutex::new(0),
        cv: Condvar::new(),
    });
    WAIT_TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(handle, state);
    set_last_error(ERROR_SUCCESS);
    handle
}

/// `SetThreadpoolWait(pwa, h, pftTimeout)`.
///
/// # Safety
/// `pft_timeout`, when non-null, must point to a readable `i64` FILETIME value.
pub unsafe extern "win64" fn win64_set_threadpool_wait(
    pwa: usize,
    h: u64,
    pft_timeout: *const i64,
) {
    let state = WAIT_TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&pwa)
        .cloned();
    let Some(state) = state else {
        return;
    };
    let generation = state.generation.fetch_add(1, Ordering::AcqRel) + 1;
    if h == 0 {
        state.cancelled.store(true, Ordering::Release);
        return;
    }
    state.cancelled.store(false, Ordering::Release);
    let timeout_ms = if pft_timeout.is_null() {
        100u32
    } else {
        // SAFETY: Checked non-null above.
        let val = unsafe { *pft_timeout };
        if val < 0 {
            ((-val) / 10_000).min(100) as u32
        } else {
            0
        }
    };
    {
        let mut count = state.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        *count += 1;
    }
    let ctx = KernelContext::current();
    std::thread::spawn(move || {
        let wait_result = if let Some(ref c) = ctx {
            c.wait_for_single_object(h, timeout_ms)
        } else {
            0
        };
        if !state.cancelled.load(Ordering::Acquire)
            && state.generation.load(Ordering::Acquire) == generation
        {
            let _guard = ctx.as_ref().map(KernelContext::enter);
            // SAFETY: `state.callback` is a guest `PTP_WAIT_CALLBACK`.
            let cb: unsafe extern "win64" fn(usize, usize, usize, u32) =
                unsafe { std::mem::transmute(state.callback) };
            unsafe { cb(0, state.context, state.handle, wait_result) };
        }
        let mut count = state.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_sub(1);
        state.cv.notify_all();
    });
}

/// `WaitForThreadpoolWaitCallbacks(pwa, fCancelPendingCallbacks)`.
pub extern "win64" fn win64_wait_for_threadpool_wait_callbacks(
    pwa: usize,
    f_cancel_pending_callbacks: i32,
) {
    let state = WAIT_TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&pwa)
        .cloned();
    let Some(state) = state else {
        return;
    };
    if f_cancel_pending_callbacks != 0 {
        state.cancelled.store(true, Ordering::Release);
    }
    let mut count = state.in_flight.lock().unwrap_or_else(|e| e.into_inner());
    while *count > 0 {
        count = state.cv.wait(count).unwrap_or_else(|e| e.into_inner());
    }
}

/// `CloseThreadpoolWait(pwa)`.
pub extern "win64" fn win64_close_threadpool_wait(pwa: usize) {
    if let Some(state) = WAIT_TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&pwa)
    {
        state.cancelled.store(true, Ordering::Release);
    }
}

/// `CallbackMayRunLong(pci)`.
pub extern "win64" fn win64_callback_may_run_long(_pci: usize) -> i32 {
    1
}

/// `DisassociateCurrentThreadFromCallback(pci)`.
pub extern "win64" fn win64_disassociate_current_thread_from_callback(_pci: usize) {}

/// `FreeLibraryWhenCallbackReturns(pci, mod)`.
pub extern "win64" fn win64_free_library_when_callback_returns(_pci: usize, _mod_handle: usize) {}

/// `QueueUserWorkItem(Function, Context, Flags)`.
pub extern "win64" fn win64_queue_user_work_item(
    function: usize,
    context: usize,
    _flags: u32,
) -> i32 {
    if function == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let ctx = KernelContext::current();
    std::thread::spawn(move || {
        let _guard = ctx.as_ref().map(KernelContext::enter);
        // SAFETY: `function` is a guest `LPTHREAD_START_ROUTINE`.
        let cb: unsafe extern "win64" fn(usize) -> u32 = unsafe { std::mem::transmute(function) };
        let _ = unsafe { cb(context) };
    });
    set_last_error(ERROR_SUCCESS);
    1
}

/// Register all Win32 Threadpool exports on `"kernel32"` and `"kernelbase"`.
pub fn register_threadpool_exports(registry: &mut ExportRegistry) {
    let fns: [(&str, usize); 16] = [
        (
            "CreateThreadpoolWork",
            win64_create_threadpool_work as *const () as usize,
        ),
        (
            "SubmitThreadpoolWork",
            win64_submit_threadpool_work as *const () as usize,
        ),
        (
            "WaitForThreadpoolWorkCallbacks",
            win64_wait_for_threadpool_work_callbacks as *const () as usize,
        ),
        (
            "CloseThreadpoolWork",
            win64_close_threadpool_work as *const () as usize,
        ),
        (
            "CreateThreadpoolTimer",
            win64_create_threadpool_timer as *const () as usize,
        ),
        (
            "SetThreadpoolTimer",
            win64_set_threadpool_timer as *const () as usize,
        ),
        (
            "WaitForThreadpoolTimerCallbacks",
            win64_wait_for_threadpool_timer_callbacks as *const () as usize,
        ),
        (
            "CloseThreadpoolTimer",
            win64_close_threadpool_timer as *const () as usize,
        ),
        (
            "CreateThreadpoolWait",
            win64_create_threadpool_wait as *const () as usize,
        ),
        (
            "SetThreadpoolWait",
            win64_set_threadpool_wait as *const () as usize,
        ),
        (
            "WaitForThreadpoolWaitCallbacks",
            win64_wait_for_threadpool_wait_callbacks as *const () as usize,
        ),
        (
            "CloseThreadpoolWait",
            win64_close_threadpool_wait as *const () as usize,
        ),
        (
            "CallbackMayRunLong",
            win64_callback_may_run_long as *const () as usize,
        ),
        (
            "DisassociateCurrentThreadFromCallback",
            win64_disassociate_current_thread_from_callback as *const () as usize,
        ),
        (
            "FreeLibraryWhenCallbackReturns",
            win64_free_library_when_callback_returns as *const () as usize,
        ),
        (
            "QueueUserWorkItem",
            win64_queue_user_work_item as *const () as usize,
        ),
    ];

    for (name, addr) in fns {
        registry.register_fn("kernelbase", name, addr);
    }
}
