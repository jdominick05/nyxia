//! Clean-room Win32 Threadpool (`kernel32` / `kernelbase`) HLE.

use crate::tls_bridge::call_guest;
use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::exports::ExportRegistry;
use crate::kernel::{
    ERROR_INVALID_PARAMETER, ERROR_SUCCESS, GuestEntryOutcome, KernelContext, WAIT_OBJECT_0,
    WAIT_TIMEOUT, WorkerContextGuard, run_guest_entry_catching_faults, set_last_error,
};

struct InFlightGuard<'a> {
    in_flight: &'a Mutex<usize>,
    cv: &'a Condvar,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        let mut count = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_sub(1);
        self.cv.notify_all();
    }
}

fn enter_tp_worker_ctx(
    parent_ctx: Option<&Arc<KernelContext>>,
    catch_faults: bool,
) -> Option<WorkerContextGuard> {
    parent_ctx.map(|ctx| {
        if catch_faults {
            WorkerContextGuard::enter_without_tls_notify(ctx)
        } else {
            WorkerContextGuard::enter(ctx)
        }
    })
}

fn invoke_tp_callback(
    parent_ctx: Option<&Arc<KernelContext>>,
    worker_ctx: Option<&mut WorkerContextGuard>,
    catch_faults: bool,
    notify_tls_attach: bool,
    label: &'static str,
    // The callback call alone: it runs with the guest's static TLS.
    invoke: impl FnOnce() + Copy,
) -> bool {
    if catch_faults {
        crate::exception_dispatch::ensure_thread_stack_guarantee();
        let outcome = run_guest_entry_catching_faults(|| {
            if notify_tls_attach && let Some(ctx) = parent_ctx {
                // SAFETY: Called after entering KernelContext and static TLS.
                unsafe { ctx.modules().notify_thread_tls(true) };
            }
            call_guest(invoke);
            0
        });
        match outcome {
            GuestEntryOutcome::Exited(_) => false,
            GuestEntryOutcome::Faulted {
                exception_code,
                rip,
            } => {
                if let Some(guard) = worker_ctx {
                    guard.skip_tls_detach();
                }
                if let Some(ctx) = parent_ctx {
                    let tid = nyxia_os::current_thread_id() as u32;
                    ctx.record_worker_fault(tid, exception_code, rip);
                }
                if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::Exception) {
                    let rva = crate::seh::lookup_module_base_for_pc(rip)
                        .map(|base| rip.saturating_sub(base));
                    match rva {
                        Some(rva) => crate::trace::record_hle_call(format!(
                            "{label} fault recovered (code={exception_code:#x}, rva={rva:#x})"
                        )),
                        None => crate::trace::record_hle_call(format!(
                            "{label} fault recovered (code={exception_code:#x})"
                        )),
                    }
                }
                true
            }
        }
    } else {
        call_guest(invoke);
        false
    }
}

const FILETIME_UNIX_DIFF_100NS: u64 = 116_444_736_000_000_000;

struct WorkState {
    handle: usize,
    callback: usize,
    context: usize,
    generation: AtomicU64,
    cancelled: AtomicBool,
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

struct WorkJob {
    state: Arc<WorkState>,
    generation: u64,
    parent_ctx: Option<Arc<KernelContext>>,
    catch_faults: bool,
}

const MAX_WORK_QUEUE_LEN: usize = 4096;
const WORK_POOL_STACK_BYTES: usize = 2 * 1024 * 1024;

thread_local! {
    static IS_TP_WORK_POOL_THREAD: Cell<bool> = const { Cell::new(false) };
}

struct WorkPoolInner {
    queue: VecDeque<WorkJob>,
    spawned_workers: usize,
    idle_workers: usize,
    max_workers: usize,
}

struct WorkPool {
    inner: Mutex<WorkPoolInner>,
    not_empty: Condvar,
    not_full: Condvar,
}

struct WorkerExitGuard {
    pool: &'static WorkPool,
}

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        let mut inner = self.pool.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.spawned_workers = inner.spawned_workers.saturating_sub(1);
    }
}

fn default_work_pool_max_workers() -> usize {
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4)
        .clamp(4, 16)
}

static WORK_POOL: LazyLock<WorkPool> = LazyLock::new(|| WorkPool {
    inner: Mutex::new(WorkPoolInner {
        queue: VecDeque::new(),
        spawned_workers: 0,
        idle_workers: 0,
        max_workers: default_work_pool_max_workers(),
    }),
    not_empty: Condvar::new(),
    not_full: Condvar::new(),
});

fn run_work_job(job: WorkJob) {
    let WorkJob {
        state,
        generation,
        parent_ctx,
        catch_faults,
    } = job;
    let _in_flight = InFlightGuard {
        in_flight: &state.in_flight,
        cv: &state.cv,
    };
    if !state.cancelled.load(Ordering::Acquire)
        && state.generation.load(Ordering::Acquire) == generation
        && crate::error::may_invoke_guest_callback(state.callback)
    {
        let mut worker_ctx = enter_tp_worker_ctx(parent_ctx.as_ref(), catch_faults);
        // SAFETY: `state.callback` is a guest `PTP_WORK_CALLBACK`.
        let cb: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, usize, usize)) =
            unsafe { std::mem::transmute(state.callback) };
        let _ = invoke_tp_callback(
            parent_ctx.as_ref(),
            worker_ctx.as_mut(),
            catch_faults,
            true,
            "Threadpool work callback",
            || unsafe { cb(0, state.context, state.handle) },
        );
    }
    // Drop `parent_ctx` before `_in_flight` so callers returning from
    // `WaitForThreadpoolWorkCallbacks` do not observe an extra live ref.
    drop(parent_ctx);
}

fn work_pool_worker_loop(pool: &'static WorkPool) {
    IS_TP_WORK_POOL_THREAD.with(|flag| flag.set(true));
    let _exit_guard = WorkerExitGuard { pool };
    loop {
        let job = {
            let mut inner = pool.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.idle_workers += 1;
            let job = loop {
                if let Some(job) = inner.queue.pop_front() {
                    break job;
                }
                inner = pool
                    .not_empty
                    .wait(inner)
                    .unwrap_or_else(|e| e.into_inner());
            };
            inner.idle_workers = inner.idle_workers.saturating_sub(1);
            if inner.queue.len() < MAX_WORK_QUEUE_LEN {
                pool.not_full.notify_one();
            }
            job
        };
        run_work_job(job);
    }
}

fn enqueue_work_job(pool: &'static WorkPool, job: WorkJob) {
    let is_pool_worker = IS_TP_WORK_POOL_THREAD.with(Cell::get);
    let should_spawn = {
        let mut inner = pool.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !is_pool_worker {
            while inner.queue.len() >= MAX_WORK_QUEUE_LEN {
                inner = pool.not_full.wait(inner).unwrap_or_else(|e| e.into_inner());
            }
        }
        inner.queue.push_back(job);
        let spawn =
            inner.queue.len() > inner.idle_workers && inner.spawned_workers < inner.max_workers;
        if spawn {
            inner.spawned_workers += 1;
        }
        pool.not_empty.notify_one();
        spawn
    };

    if should_spawn {
        let spawned = std::thread::Builder::new()
            .name("nyxia-tp-work".to_string())
            .stack_size(WORK_POOL_STACK_BYTES)
            .spawn(move || work_pool_worker_loop(pool));
        if spawned.is_err() {
            let fallback_job = {
                let mut inner = pool.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.spawned_workers = inner.spawned_workers.saturating_sub(1);
                if inner.spawned_workers == 0 {
                    inner.queue.pop_front()
                } else {
                    None
                }
            };
            if let Some(job) = fallback_job {
                run_work_job(job);
            }
        }
    }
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

fn due_time_to_duration(due_100ns: i64) -> Duration {
    if due_100ns < 0 {
        let ticks = due_100ns.unsigned_abs();
        Duration::from_nanos(ticks.saturating_mul(100))
    } else if due_100ns == 0 {
        Duration::ZERO
    } else {
        let unix_100ns = (due_100ns as u64).saturating_sub(FILETIME_UNIX_DIFF_100NS);
        let target = UNIX_EPOCH + Duration::from_nanos(unix_100ns.saturating_mul(100));
        target
            .duration_since(SystemTime::now())
            .unwrap_or(Duration::ZERO)
    }
}

fn sleep_interruptible(
    total: Duration,
    cancelled: &AtomicBool,
    generation: &AtomicU64,
    expected_gen: u64,
) -> bool {
    let deadline = Instant::now() + total;
    loop {
        if cancelled.load(Ordering::Acquire) || generation.load(Ordering::Acquire) != expected_gen {
            return false;
        }
        let now = Instant::now();
        if now >= deadline {
            return true;
        }
        let rem = deadline.saturating_duration_since(now);
        std::thread::sleep(rem.min(Duration::from_millis(10)));
    }
}

nyxia_guest_fn! {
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
        generation: AtomicU64::new(0),
        cancelled: AtomicBool::new(false),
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
}

nyxia_guest_fn! {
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
    state.cancelled.store(false, Ordering::Release);
    let generation = state.generation.load(Ordering::Acquire);
    {
        let mut count = state.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        *count += 1;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "SubmitThreadpoolWork(pwk={pwk:#x}, cb={:#x}, ctx={:#x})",
            state.callback, state.context
        ));
    }
    let parent_ctx = KernelContext::current();
    let catch_faults = parent_ctx
        .as_deref()
        .is_some_and(KernelContext::should_catch_worker_faults);
    enqueue_work_job(
        &WORK_POOL,
        WorkJob {
            state,
            generation,
            parent_ctx,
            catch_faults,
        },
    );
}
}

nyxia_guest_fn! {
/// `WaitForThreadpoolWorkCallbacks(pwk, fCancelPendingCallbacks)`.
pub extern "win64" fn win64_wait_for_threadpool_work_callbacks(
    pwk: usize,
    f_cancel_pending_callbacks: i32,
) {
    let state = WORK_TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&pwk)
        .cloned();
    let Some(state) = state else {
        return;
    };
    if f_cancel_pending_callbacks != 0 {
        state.cancelled.store(true, Ordering::Release);
        state.generation.fetch_add(1, Ordering::AcqRel);
    }
    let mut count = state.in_flight.lock().unwrap_or_else(|e| e.into_inner());
    let _observed = (*count > 0).then(|| crate::kernel::observe_guest_wait(&[0]));
    while *count > 0 {
        count = state.cv.wait(count).unwrap_or_else(|e| e.into_inner());
    }
}
}

nyxia_guest_fn! {
/// `CloseThreadpoolWork(pwk)`.
pub extern "win64" fn win64_close_threadpool_work(pwk: usize) {
    if let Some(state) = WORK_TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&pwk)
    {
        state.cancelled.store(true, Ordering::Release);
        state.generation.fetch_add(1, Ordering::AcqRel);
    }
}
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "SetThreadpoolTimer(pti={pti:#x}, due_100ns={due_100ns}, period_ms={ms_period})"
        ));
    }
    let initial_delay = due_time_to_duration(due_100ns);
    let parent_ctx = KernelContext::current();
    let catch_faults = parent_ctx
        .as_deref()
        .is_some_and(KernelContext::should_catch_worker_faults);
    std::thread::spawn(move || {
        if sleep_interruptible(
            initial_delay,
            &state.cancelled,
            &state.generation,
            generation,
        ) {
            let mut worker_ctx: Option<WorkerContextGuard> = None;
            let mut tls_attached = !catch_faults;
            loop {
                if state.cancelled.load(Ordering::Acquire)
                    || state.generation.load(Ordering::Acquire) != generation
                {
                    break;
                }
                {
                    let mut count = state.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                    *count += 1;
                }
                let _in_flight = InFlightGuard {
                    in_flight: &state.in_flight,
                    cv: &state.cv,
                };
                if worker_ctx.is_none() {
                    worker_ctx = enter_tp_worker_ctx(parent_ctx.as_ref(), catch_faults);
                }
                if let Some(ref c) = parent_ctx {
                    c.modules().sync_active_guest_static_tls();
                }
                if !crate::error::may_invoke_guest_callback(state.callback) {
                    break;
                }
                // SAFETY: `state.callback` is a guest `PTP_TIMER_CALLBACK`.
                let cb: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, usize, usize)) =
                    unsafe { std::mem::transmute(state.callback) };
                let notify_tls_attach = !tls_attached;
                tls_attached = true;
                let faulted = invoke_tp_callback(
                    parent_ctx.as_ref(),
                    worker_ctx.as_mut(),
                    catch_faults,
                    notify_tls_attach,
                    "Threadpool timer callback",
                    || unsafe { cb(0, state.context, state.handle) },
                );
                if faulted || ms_period == 0 {
                    drop(worker_ctx.take());
                    break;
                }
                drop(_in_flight);
                if !sleep_interruptible(
                    Duration::from_millis(u64::from(ms_period)),
                    &state.cancelled,
                    &state.generation,
                    generation,
                ) {
                    break;
                }
            }
        }
    });
}
}

nyxia_guest_fn! {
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
        state.generation.fetch_add(1, Ordering::AcqRel);
    }
    let mut count = state.in_flight.lock().unwrap_or_else(|e| e.into_inner());
    let _observed = (*count > 0).then(|| crate::kernel::observe_guest_wait(&[0]));
    while *count > 0 {
        count = state.cv.wait(count).unwrap_or_else(|e| e.into_inner());
    }
}
}

nyxia_guest_fn! {
/// `CloseThreadpoolTimer(pti)`.
pub extern "win64" fn win64_close_threadpool_timer(pti: usize) {
    if let Some(state) = TIMER_TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&pti)
    {
        state.cancelled.store(true, Ordering::Release);
        state.generation.fetch_add(1, Ordering::AcqRel);
    }
}
}

nyxia_guest_fn! {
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
}

nyxia_guest_fn! {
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
    let timeout: Option<Duration> = if pft_timeout.is_null() {
        None
    } else {
        // SAFETY: Checked non-null above.
        Some(due_time_to_duration(unsafe { *pft_timeout }))
    };
    {
        let mut count = state.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        *count += 1;
    }
    let parent_ctx = KernelContext::current();
    let catch_faults = parent_ctx
        .as_deref()
        .is_some_and(KernelContext::should_catch_worker_faults);
    std::thread::spawn(move || {
        let _in_flight = InFlightGuard {
            in_flight: &state.in_flight,
            cv: &state.cv,
        };
        let deadline = timeout.map(|d| Instant::now() + d);
        let wait_result = if let Some(ref c) = parent_ctx {
            loop {
                if state.cancelled.load(Ordering::Acquire)
                    || state.generation.load(Ordering::Acquire) != generation
                {
                    break WAIT_TIMEOUT;
                }
                let slice_ms = match deadline {
                    None => 20,
                    Some(dl) => {
                        let now = Instant::now();
                        if now >= dl {
                            break c.wait_for_single_object(h, 0);
                        }
                        dl.saturating_duration_since(now).as_millis().min(20) as u32
                    }
                };
                let res = c.wait_for_single_object(h, slice_ms);
                if res != WAIT_TIMEOUT {
                    break res;
                }
                if let Some(dl) = deadline
                    && Instant::now() >= dl
                {
                    break WAIT_TIMEOUT;
                }
            }
        } else {
            WAIT_OBJECT_0
        };
        if !state.cancelled.load(Ordering::Acquire)
            && state.generation.load(Ordering::Acquire) == generation
            && crate::error::may_invoke_guest_callback(state.callback)
        {
            let mut worker_ctx = enter_tp_worker_ctx(parent_ctx.as_ref(), catch_faults);
            // SAFETY: `state.callback` is a guest `PTP_WAIT_CALLBACK`.
            let cb: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize, usize, usize, u32)) =
                unsafe { std::mem::transmute(state.callback) };
            let _ = invoke_tp_callback(
                parent_ctx.as_ref(),
                worker_ctx.as_mut(),
                catch_faults,
                true,
                "Threadpool wait callback",
                || unsafe { cb(0, state.context, state.handle, wait_result) },
            );
        }
    });
}
}

nyxia_guest_fn! {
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
        state.generation.fetch_add(1, Ordering::AcqRel);
    }
    let mut count = state.in_flight.lock().unwrap_or_else(|e| e.into_inner());
    let _observed = (*count > 0).then(|| crate::kernel::observe_guest_wait(&[0]));
    while *count > 0 {
        count = state.cv.wait(count).unwrap_or_else(|e| e.into_inner());
    }
}
}

nyxia_guest_fn! {
/// `CloseThreadpoolWait(pwa)`.
pub extern "win64" fn win64_close_threadpool_wait(pwa: usize) {
    if let Some(state) = WAIT_TABLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&pwa)
    {
        state.cancelled.store(true, Ordering::Release);
        state.generation.fetch_add(1, Ordering::AcqRel);
    }
}
}

nyxia_guest_fn! {
/// `CallbackMayRunLong(pci)`.
pub extern "win64" fn win64_callback_may_run_long(_pci: usize) -> i32 {
    1
}
}

nyxia_guest_fn! {
/// `DisassociateCurrentThreadFromCallback(pci)`.
pub extern "win64" fn win64_disassociate_current_thread_from_callback(_pci: usize) {}
}

nyxia_guest_fn! {
/// `FreeLibraryWhenCallbackReturns(pci, mod)`.
pub extern "win64" fn win64_free_library_when_callback_returns(_pci: usize, _mod_handle: usize) {}
}

nyxia_guest_fn! {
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
    if !crate::error::may_invoke_guest_callback(function) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "QueueUserWorkItem(fn={function:#x}, ctx={context:#x}) -> 1"
        ));
    }
    let parent_ctx = KernelContext::current();
    let catch_faults = parent_ctx
        .as_deref()
        .is_some_and(KernelContext::should_catch_worker_faults);
    std::thread::spawn(move || {
        let mut worker_ctx = enter_tp_worker_ctx(parent_ctx.as_ref(), catch_faults);
        // SAFETY: `function` is a guest `LPTHREAD_START_ROUTINE`.
        let cb: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(usize) -> u32)= unsafe { std::mem::transmute(function) };
        let _ = invoke_tp_callback(
            parent_ctx.as_ref(),
            worker_ctx.as_mut(),
            catch_faults,
            true,
            "QueueUserWorkItem callback",
            || {
                let _ = unsafe { cb(context) };
            },
        );
    });
    set_last_error(ERROR_SUCCESS);
    1
}
}

/// Register all Win32 Threadpool exports on `"kernelbase"` (aliased to `"kernel32"`).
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::mpsc;

    fn wait_with_timeout<F: FnOnce() + Send + 'static>(timeout: Duration, wait_fn: F) -> bool {
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            wait_fn();
            let _ = tx.send(());
        });
        let completed = rx.recv_timeout(timeout).is_ok();
        if completed {
            let _ = handle.join();
        }
        completed
    }

    #[test]
    fn pooled_work_reuses_workers_across_500_items_and_cancels_while_queued() {
        struct StressState {
            executed: AtomicUsize,
            tids: Mutex<HashSet<u64>>,
        }

        nyxia_guest_fn! {
            unsafe extern "win64" fn stress_cb(_inst: usize, ctx: usize, _work: usize) {
                let state = unsafe { &*(ctx as *const StressState) };
                state.executed.fetch_add(1, Ordering::Relaxed);
                let tid = nyxia_os::current_thread_id();
                state
                    .tids
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(tid);
            }
        }

        let stress = Box::new(StressState {
            executed: AtomicUsize::new(0),
            tids: Mutex::new(HashSet::new()),
        });
        let ctx_ptr = (&*stress) as *const StressState as usize;
        let work = win64_create_threadpool_work(
            stress_cb as *const () as usize,
            ctx_ptr,
            std::ptr::null(),
        );
        assert_ne!(work, 0);

        for _ in 0..500 {
            win64_submit_threadpool_work(work);
        }

        assert!(
            wait_with_timeout(Duration::from_secs(10), move || {
                win64_wait_for_threadpool_work_callbacks(work, 0);
            }),
            "WaitForThreadpoolWorkCallbacks timed out on 500-item stress batch"
        );
        assert_eq!(stress.executed.load(Ordering::Acquire), 500);
        let unique_tids = stress.tids.lock().unwrap_or_else(|e| e.into_inner()).len();
        let max_workers = WORK_POOL
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .max_workers;
        assert!(
            unique_tids >= 1 && unique_tids <= max_workers,
            "expected pooled worker reuse (1..={max_workers}), saw {unique_tids} unique tids"
        );

        // Cancellation while queued: block all pool workers briefly with a gate,
        // enqueue pending callbacks, then call WaitForThreadpoolWorkCallbacks(pwk, 1).
        struct GateState {
            started: AtomicUsize,
            gate: Arc<nyxia_os::test_wait::BoundedGate>,
        }
        struct DrainGateGuard {
            gate: Arc<nyxia_os::test_wait::BoundedGate>,
            work: usize,
        }
        impl Drop for DrainGateGuard {
            fn drop(&mut self) {
                self.gate.release();
                let work = self.work;
                let _ = wait_with_timeout(Duration::from_secs(5), move || {
                    win64_wait_for_threadpool_work_callbacks(work, 0);
                });
                win64_close_threadpool_work(self.work);
            }
        }
        nyxia_guest_fn! {
            unsafe extern "win64" fn gate_cb(_inst: usize, ctx: usize, _work: usize) {
                let g = unsafe { &*(ctx as *const GateState) };
                g.started.fetch_add(1, Ordering::AcqRel);
                let _ = g.gate.wait_timeout(nyxia_os::test_wait::DEFAULT_TIMEOUT);
            }
        }
        let gate_signal = nyxia_os::test_wait::BoundedGate::new();
        let gate = Arc::new(GateState {
            started: AtomicUsize::new(0),
            gate: Arc::clone(&gate_signal),
        });
        let gate_work = win64_create_threadpool_work(
            gate_cb as *const () as usize,
            Arc::as_ptr(&gate) as usize,
            std::ptr::null(),
        );
        // Declared after `gate` so unwinding opens the gate and drains `gate_work` before
        // `gate` is freed, preventing both global-pool hangs and raw-pointer UAF.
        let _drain_gate = DrainGateGuard {
            gate: Arc::clone(&gate_signal),
            work: gate_work,
        };
        for _ in 0..max_workers {
            win64_submit_threadpool_work(gate_work);
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while gate.started.load(Ordering::Acquire) < max_workers && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(gate.started.load(Ordering::Acquire), max_workers);

        let cancel_hits = Box::new(AtomicUsize::new(0));
        nyxia_guest_fn! {
            unsafe extern "win64" fn cancel_cb(_inst: usize, ctx: usize, _work: usize) {
                let counter = unsafe { &*(ctx as *const AtomicUsize) };
                counter.fetch_add(1, Ordering::Relaxed);
            }
        }
        let cancel_work = win64_create_threadpool_work(
            cancel_cb as *const () as usize,
            (&*cancel_hits) as *const AtomicUsize as usize,
            std::ptr::null(),
        );
        for _ in 0..32 {
            win64_submit_threadpool_work(cancel_work);
        }

        let waiter = std::thread::spawn(move || {
            win64_wait_for_threadpool_work_callbacks(cancel_work, 1);
        });
        // Give WaitForThreadpoolWorkCallbacks(cancel=1) a moment to flip cancelled/generation
        // before releasing the gate so all 32 queued items observe cancellation at dequeue.
        std::thread::sleep(Duration::from_millis(20));
        gate_signal.release();
        assert!(
            wait_with_timeout(Duration::from_secs(5), move || {
                waiter.join().unwrap();
                win64_wait_for_threadpool_work_callbacks(gate_work, 0);
            }),
            "cancelled queued work or gate work failed to drain"
        );
        assert_eq!(
            cancel_hits.load(Ordering::Acquire),
            0,
            "queued work item executed after cancel"
        );

        win64_close_threadpool_work(cancel_work);
        drop(_drain_gate);
        win64_close_threadpool_work(work);
    }
}
