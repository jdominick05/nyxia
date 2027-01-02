//! Guest synchronization primitives, timers, and wait methods on [`KernelContext`].

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use nyxia_os::{
    EventResetMode, HostEvent, HostMutex, HostSemaphore, MultiWaitResult, WaitResult, Waitable,
    wait_multiple,
};

use crate::error::{HleError, HleResult};
use crate::handles::{HleHandle, WaitableHandle};

use super::{
    CONDITION_VARIABLE_LOCKMODE_SHARED, ERROR_ACCESS_DENIED, ERROR_INVALID_HANDLE,
    ERROR_INVALID_PARAMETER, ERROR_SUCCESS, ERROR_TIMEOUT, INFINITE, KernelContext,
    MAXIMUM_WAIT_OBJECTS, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT, set_last_error,
};

const SLOW_WAIT_THRESHOLD_US: u128 = 100_000; // 100 ms

/// Zero-allocation hooks invoked around a blocking guest wait or sleep.
#[derive(Clone, Copy, Debug)]
pub struct GuestWaitObserver {
    /// Called before a guest thread blocks, with the handles it waits on (none for a sleep).
    /// Returns `Some(token)` to invoke [`Self::on_exit`] when the thread resumes, or `None`
    /// to skip the exit callback.
    pub on_enter: fn(&[u64]) -> Option<usize>,
    /// Called with the token returned by [`Self::on_enter`] when the wait finishes.
    pub on_exit: fn(usize),
}

/// Stack-allocated RAII guard returned by [`observe_guest_wait`].
#[must_use]
pub struct GuestWaitGuard {
    on_exit: Option<fn(usize)>,
    token: usize,
}

impl GuestWaitGuard {
    /// A no-op guard that invokes no observer callback on drop.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            on_exit: None,
            token: 0,
        }
    }
}

impl Drop for GuestWaitGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(on_exit) = self.on_exit.take() {
            on_exit(self.token);
        }
    }
}

static GUEST_WAIT_OBSERVER: std::sync::OnceLock<GuestWaitObserver> = std::sync::OnceLock::new();

/// Observe guest waits and sleeps. The first call wins.
pub fn set_guest_wait_observer(observer: GuestWaitObserver) {
    let _ = GUEST_WAIT_OBSERVER.set(observer);
}

#[inline]
pub(crate) fn observe_guest_wait(handles: &[u64]) -> GuestWaitGuard {
    let Some(observer) = GUEST_WAIT_OBSERVER.get() else {
        return GuestWaitGuard::empty();
    };
    match (observer.on_enter)(handles) {
        Some(token) => GuestWaitGuard {
            on_exit: Some(observer.on_exit),
            token,
        },
        None => GuestWaitGuard::empty(),
    }
}

/// Zero-overhead probe for instrumenting blocking synchronization waits.
///
/// When `stderr` tracing is disabled `start()` stores `None` and never calls `Instant::now()`.
struct WaitTraceProbe {
    started: Option<Instant>,
}

impl WaitTraceProbe {
    fn start() -> Self {
        Self {
            started: crate::trace::hle_trace_stderr_enabled().then(Instant::now),
        }
    }

    fn finish(&self) -> Option<u128> {
        self.started.map(|started| started.elapsed().as_micros())
    }
}

fn log_slow_wait_trace(
    waited_us: u128,
    timed_out: bool,
    failed: bool,
    timeout_ms: u32,
    render: impl FnOnce() -> String,
) {
    if (waited_us >= SLOW_WAIT_THRESHOLD_US || (timed_out && timeout_ms != 0) || failed)
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::SlowWait)
    {
        crate::trace::record_hle_call(render());
    }
}

#[derive(Debug, Default)]
struct SrwInner {
    readers: u32,
    writer: bool,
    waiting_writers: u32,
}

#[derive(Debug, Default)]
pub(super) struct SrwLockState {
    inner: Mutex<SrwInner>,
    cv: Condvar,
}

impl SrwLockState {
    fn acquire_exclusive(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.writer || g.readers > 0 {
            let _observed = observe_guest_wait(&[0]);
            g.waiting_writers = g.waiting_writers.saturating_add(1);
            while g.writer || g.readers > 0 {
                g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            g.waiting_writers = g.waiting_writers.saturating_sub(1);
        }
        g.writer = true;
    }

    fn try_acquire_exclusive(&self) -> bool {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.writer || g.readers > 0 {
            false
        } else {
            g.writer = true;
            true
        }
    }

    fn release_exclusive(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.writer = false;
        self.cv.notify_all();
    }

    fn acquire_shared(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let _observed = (g.writer || g.waiting_writers > 0).then(|| observe_guest_wait(&[0]));
        while g.writer || g.waiting_writers > 0 {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        g.readers = g.readers.saturating_add(1);
    }

    fn try_acquire_shared(&self) -> bool {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.writer || g.waiting_writers > 0 {
            false
        } else {
            g.readers = g.readers.saturating_add(1);
            true
        }
    }

    fn release_shared(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.readers = g.readers.saturating_sub(1);
        if g.readers == 0 {
            self.cv.notify_all();
        }
    }
}

#[derive(Debug)]
struct CondWaiter {
    woken: Mutex<bool>,
    cv: Condvar,
}

impl CondWaiter {
    fn new() -> Self {
        Self {
            woken: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    fn mark_woken(&self) {
        let mut g = self.woken.lock().unwrap_or_else(|e| e.into_inner());
        *g = true;
    }

    fn notify(&self) {
        self.cv.notify_one();
    }

    fn is_woken(&self) -> bool {
        *self.woken.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait_timeout(&self, timeout: Option<Duration>) -> bool {
        let deadline = timeout.and_then(|d| Instant::now().checked_add(d));
        let mut g = self.woken.lock().unwrap_or_else(|e| e.into_inner());
        let _observed = (!*g && timeout != Some(Duration::ZERO)).then(|| observe_guest_wait(&[0]));
        while !*g {
            if let Some(dl) = deadline {
                let now = Instant::now();
                if now >= dl {
                    return false;
                }
                let (ng, res) = self
                    .cv
                    .wait_timeout(g, dl.saturating_duration_since(now))
                    .unwrap_or_else(|e| e.into_inner());
                g = ng;
                if *g {
                    return true;
                }
                if res.timed_out() {
                    return false;
                }
            } else {
                g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        }
        true
    }
}

#[derive(Debug, Default)]
pub(super) struct CondVarState {
    waiters: Mutex<VecDeque<Arc<CondWaiter>>>,
}

impl CondVarState {
    fn register_waiter(&self) -> Arc<CondWaiter> {
        let w = Arc::new(CondWaiter::new());
        self.waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(Arc::clone(&w));
        w
    }

    /// Remove `waiter` if it is still queued.
    ///
    /// Returns `true` if `waiter` was still queued and removed, or `false` if a concurrent
    /// `wake_one`/`wake_all` already popped and flagged it under the queue lock.
    fn remove_waiter(&self, waiter: &Arc<CondWaiter>) -> bool {
        let mut guard = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
        let before = guard.len();
        guard.retain(|entry| !Arc::ptr_eq(entry, waiter));
        guard.len() < before
    }

    /// Finalize a timed-out wait: remove `waiter` if still queued, otherwise treat an
    /// already-popped-and-flagged waiter as woken so no wake token is lost.
    fn resolve_timeout(&self, waiter: &Arc<CondWaiter>) -> bool {
        let was_queued = self.remove_waiter(waiter);
        !was_queued && waiter.is_woken()
    }

    fn wake_one(&self) {
        let w = {
            let mut guard = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
            let popped = guard.pop_front();
            if let Some(ref waiter) = popped {
                waiter.mark_woken();
            }
            popped
        };
        if let Some(waiter) = w {
            waiter.notify();
        }
    }

    fn wake_all(&self) {
        let all: Vec<Arc<CondWaiter>> = {
            let mut guard = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
            let drained: Vec<Arc<CondWaiter>> = guard.drain(..).collect();
            for waiter in &drained {
                waiter.mark_woken();
            }
            drained
        };
        for waiter in all {
            waiter.notify();
        }
    }
}

impl KernelContext {
    /// Guest `QueryPerformanceCounter`.
    #[must_use]
    pub fn query_performance_counter(&self) -> u64 {
        self.clock.now_ticks()
    }

    /// Guest `QueryPerformanceFrequency`.
    #[must_use]
    pub fn query_performance_frequency(&self) -> u64 {
        self.clock.frequency_hz()
    }

    /// Guest `Sleep`.
    pub fn sleep_ms(&self, millis: u32) {
        self.clock.sleep(Duration::from_millis(u64::from(millis)));
    }

    /// Guest `CreateEventA` (unnamed synchronization event).
    pub fn create_event(&self, manual_reset: bool, initial_state: bool) -> u64 {
        let mode = if manual_reset {
            EventResetMode::Manual
        } else {
            EventResetMode::Auto
        };
        let event = Arc::new(HostEvent::new(mode, initial_state));
        let h = self.handles.insert_event(event);
        set_last_error(ERROR_SUCCESS);
        h.raw()
    }

    /// Guest `SetEvent`.
    pub fn set_event(&self, handle: u64) -> HleResult<()> {
        let ev = self.handles.get_event(HleHandle::from_raw(handle))?;
        ev.set();
        set_last_error(ERROR_SUCCESS);
        Ok(())
    }

    /// Guest `ResetEvent`.
    pub fn reset_event(&self, handle: u64) -> HleResult<()> {
        let ev = self.handles.get_event(HleHandle::from_raw(handle))?;
        ev.reset();
        set_last_error(ERROR_SUCCESS);
        Ok(())
    }

    /// Guest `WaitForSingleObject` returning `WAIT_OBJECT_0`, `WAIT_TIMEOUT`, or `WAIT_FAILED`.
    ///
    /// Supports Event, Thread, Semaphore, and Mutex handles.
    pub fn wait_for_single_object(&self, handle: u64, timeout_ms: u32) -> u32 {
        let probe = WaitTraceProbe::start();
        let Ok(waitable) = self.handles.get_waitable(HleHandle::from_raw(handle)) else {
            set_last_error(ERROR_INVALID_HANDLE);
            if probe.finish().is_some() {
                log_slow_wait_trace(0, false, true, timeout_ms, || {
                    format!(
                        "WaitForSingleObject(h={handle:#x}, timeout_ms={timeout_ms}) -> result={WAIT_FAILED:#x} (waited_us=0)"
                    )
                });
            }
            return WAIT_FAILED;
        };
        let timeout = if timeout_ms == INFINITE {
            None
        } else {
            Some(Duration::from_millis(u64::from(timeout_ms)))
        };
        let w = as_os_waitable(&waitable);
        let observed = if timeout_ms == 0 {
            GuestWaitGuard::empty()
        } else {
            observe_guest_wait(&[handle])
        };
        let waited = wait_multiple(&[w], false, timeout);
        drop(observed);
        let result = match waited {
            Ok(MultiWaitResult::Signaled(_)) => {
                set_last_error(ERROR_SUCCESS);
                WAIT_OBJECT_0
            }
            Ok(MultiWaitResult::TimedOut) => {
                set_last_error(ERROR_SUCCESS);
                WAIT_TIMEOUT
            }
            Err(_) => {
                set_last_error(ERROR_INVALID_PARAMETER);
                WAIT_FAILED
            }
        };
        if let Some(waited_us) = probe.finish() {
            log_slow_wait_trace(
                waited_us,
                result == WAIT_TIMEOUT,
                result == WAIT_FAILED,
                timeout_ms,
                || {
                    format!(
                        "WaitForSingleObject(h={handle:#x}, timeout_ms={timeout_ms}) -> result={result:#x} (waited_us={waited_us})"
                    )
                },
            );
        }
        result
    }

    /// Guest `WaitForMultipleObjects` across Event, Thread, Semaphore, and Mutex handles.
    pub fn wait_for_multiple_objects(
        &self,
        handles: &[u64],
        wait_all: bool,
        timeout_ms: u32,
    ) -> u32 {
        let probe = WaitTraceProbe::start();
        let count = handles.len();
        let h0 = handles.first().copied();
        let render = |result: u32, waited_us: u128| -> String {
            match h0 {
                Some(h0) => format!(
                    "WaitForMultipleObjects(count={count}, wait_all={wait_all}, h0={h0:#x}, timeout_ms={timeout_ms}) -> result={result:#x} (waited_us={waited_us})"
                ),
                None => format!(
                    "WaitForMultipleObjects(count={count}, wait_all={wait_all}, timeout_ms={timeout_ms}) -> result={result:#x} (waited_us={waited_us})"
                ),
            }
        };
        if handles.is_empty() || handles.len() > MAXIMUM_WAIT_OBJECTS {
            set_last_error(ERROR_INVALID_PARAMETER);
            if probe.finish().is_some() {
                log_slow_wait_trace(0, false, true, timeout_ms, || render(WAIT_FAILED, 0));
            }
            return WAIT_FAILED;
        }
        let mut owned = Vec::with_capacity(handles.len());
        for &raw in handles {
            let Ok(w) = self.handles.get_waitable(HleHandle::from_raw(raw)) else {
                set_last_error(ERROR_INVALID_HANDLE);
                if probe.finish().is_some() {
                    log_slow_wait_trace(0, false, true, timeout_ms, || render(WAIT_FAILED, 0));
                }
                return WAIT_FAILED;
            };
            owned.push(w);
        }
        let waitables: Vec<Waitable<'_>> = owned.iter().map(as_os_waitable).collect();
        let timeout = if timeout_ms == INFINITE {
            None
        } else {
            Some(Duration::from_millis(u64::from(timeout_ms)))
        };
        let observed = if timeout_ms == 0 {
            GuestWaitGuard::empty()
        } else {
            observe_guest_wait(handles)
        };
        let waited = wait_multiple(&waitables, wait_all, timeout);
        drop(observed);
        let result = match waited {
            Ok(MultiWaitResult::Signaled(idx)) => {
                set_last_error(ERROR_SUCCESS);
                WAIT_OBJECT_0.saturating_add(idx as u32)
            }
            Ok(MultiWaitResult::TimedOut) => {
                set_last_error(ERROR_SUCCESS);
                WAIT_TIMEOUT
            }
            Err(_) => {
                set_last_error(ERROR_INVALID_PARAMETER);
                WAIT_FAILED
            }
        };
        if let Some(waited_us) = probe.finish() {
            log_slow_wait_trace(
                waited_us,
                result == WAIT_TIMEOUT,
                result == WAIT_FAILED,
                timeout_ms,
                || render(result, waited_us),
            );
        }
        result
    }

    /// Guest `CreateSemaphoreA` / `CreateSemaphoreW`.
    pub fn create_semaphore(&self, initial_count: i32, max_count: i32) -> u64 {
        if initial_count < 0 || max_count <= 0 || initial_count > max_count {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Ok(sem) = HostSemaphore::new(initial_count as u32, max_count as u32) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let h = self.handles.insert_semaphore(Arc::new(sem));
        set_last_error(ERROR_SUCCESS);
        h.raw()
    }

    /// Guest `ReleaseSemaphore`.
    pub fn release_semaphore(&self, handle: u64, release_count: i32) -> HleResult<u32> {
        if release_count <= 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return Err(HleError::InvalidArgument(
                "ReleaseSemaphore count must be positive".into(),
            ));
        }
        let sem = self
            .handles
            .get_semaphore(HleHandle::from_raw(handle))
            .inspect_err(|_| set_last_error(ERROR_INVALID_HANDLE))?;
        let prev = sem
            .release(release_count as u32)
            .inspect_err(|_| set_last_error(ERROR_INVALID_PARAMETER))?;
        set_last_error(ERROR_SUCCESS);
        Ok(prev)
    }

    /// Guest `CreateMutexA` / `CreateMutexW`.
    pub fn create_mutex(&self, initial_owner: bool) -> u64 {
        let mtx = Arc::new(HostMutex::new(initial_owner));
        let h = self.handles.insert_mutex(mtx);
        set_last_error(ERROR_SUCCESS);
        h.raw()
    }

    /// Guest `ReleaseMutex`.
    pub fn release_mutex(&self, handle: u64) -> HleResult<()> {
        let mtx = self
            .handles
            .get_mutex(HleHandle::from_raw(handle))
            .inspect_err(|_| set_last_error(ERROR_INVALID_HANDLE))?;
        mtx.release()
            .inspect_err(|_| set_last_error(ERROR_ACCESS_DENIED))?;
        set_last_error(ERROR_SUCCESS);
        Ok(())
    }

    fn get_or_insert_cs(&self, addr: usize) -> Arc<HostMutex> {
        let mut guard = self
            .critical_sections
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            guard
                .entry(addr)
                .or_insert_with(|| Arc::new(HostMutex::new(false))),
        )
    }

    /// Guest `InitializeCriticalSection` / `InitializeCriticalSectionAndSpinCount`.
    pub fn initialize_critical_section(&self, addr: usize) {
        if addr != 0 {
            let mut guard = self
                .critical_sections
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.insert(addr, Arc::new(HostMutex::new(false)));
        }
    }

    /// Guest `EnterCriticalSection`.
    pub fn enter_critical_section(&self, addr: usize) {
        if addr != 0 {
            let mtx = self.get_or_insert_cs(addr);
            // Only a contended section is a wait; this is called far too often to observe all.
            if !mtx.try_acquire() {
                let _observed = observe_guest_wait(&[0]);
                let _ = mtx.wait();
            }
        }
    }

    /// Guest `TryEnterCriticalSection`.
    #[must_use]
    pub fn try_enter_critical_section(&self, addr: usize) -> bool {
        addr != 0 && self.get_or_insert_cs(addr).try_acquire()
    }

    /// Guest `LeaveCriticalSection`.
    pub fn leave_critical_section(&self, addr: usize) {
        if addr != 0 {
            let mtx = self.get_or_insert_cs(addr);
            let _ = mtx.release();
        }
    }

    /// Guest `DeleteCriticalSection`.
    pub fn delete_critical_section(&self, addr: usize) {
        if addr != 0 {
            let mut guard = self
                .critical_sections
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.remove(&addr);
        }
    }

    fn get_or_insert_srw(&self, addr: usize) -> Arc<SrwLockState> {
        let mut guard = self.srw_locks.lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            guard
                .entry(addr)
                .or_insert_with(|| Arc::new(SrwLockState::default())),
        )
    }

    /// Guest `InitializeSRWLock`.
    pub fn initialize_srw_lock(&self, addr: usize) {
        if addr != 0 {
            let mut guard = self.srw_locks.lock().unwrap_or_else(|e| e.into_inner());
            guard.insert(addr, Arc::new(SrwLockState::default()));
        }
    }

    /// Guest `AcquireSRWLockExclusive`.
    pub fn acquire_srw_exclusive(&self, addr: usize) {
        if addr != 0 {
            self.get_or_insert_srw(addr).acquire_exclusive();
        }
    }

    /// Guest `TryAcquireSRWLockExclusive`.
    #[must_use]
    pub fn try_acquire_srw_exclusive(&self, addr: usize) -> bool {
        addr != 0 && self.get_or_insert_srw(addr).try_acquire_exclusive()
    }

    /// Guest `ReleaseSRWLockExclusive`.
    pub fn release_srw_exclusive(&self, addr: usize) {
        if addr != 0 {
            self.get_or_insert_srw(addr).release_exclusive();
        }
    }

    /// Guest `AcquireSRWLockShared`.
    pub fn acquire_srw_shared(&self, addr: usize) {
        if addr != 0 {
            self.get_or_insert_srw(addr).acquire_shared();
        }
    }

    /// Guest `TryAcquireSRWLockShared`.
    #[must_use]
    pub fn try_acquire_srw_shared(&self, addr: usize) -> bool {
        addr != 0 && self.get_or_insert_srw(addr).try_acquire_shared()
    }

    /// Guest `ReleaseSRWLockShared`.
    pub fn release_srw_shared(&self, addr: usize) {
        if addr != 0 {
            self.get_or_insert_srw(addr).release_shared();
        }
    }

    fn get_or_insert_cv(&self, addr: usize) -> Arc<CondVarState> {
        let mut guard = self.cond_vars.lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            guard
                .entry(addr)
                .or_insert_with(|| Arc::new(CondVarState::default())),
        )
    }

    /// Guest `InitializeConditionVariable`.
    pub fn initialize_condition_variable(&self, addr: usize) {
        if addr != 0 {
            let mut guard = self.cond_vars.lock().unwrap_or_else(|e| e.into_inner());
            guard.insert(addr, Arc::new(CondVarState::default()));
        }
    }

    /// Guest `WakeConditionVariable`.
    pub fn wake_condition_variable(&self, addr: usize) {
        if addr != 0 {
            self.get_or_insert_cv(addr).wake_one();
        }
    }

    /// Guest `WakeAllConditionVariable`.
    pub fn wake_all_condition_variable(&self, addr: usize) {
        if addr != 0 {
            self.get_or_insert_cv(addr).wake_all();
        }
    }

    /// Purge address-keyed synchronization primitives inside `[start, end)`.
    ///
    /// Called only on successful `VirtualFree(..., MEM_RELEASE)` so released VA ranges do not
    /// leak map entries or leave stale lock/CV state across future VA reuse.
    pub(super) fn purge_sync_primitives_in_range(&self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        self.critical_sections
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|&addr, _| addr < start || addr >= end);
        self.srw_locks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|&addr, _| addr < start || addr >= end);
        self.cond_vars
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|&addr, _| addr < start || addr >= end);
    }

    /// Guest `SleepConditionVariableCS`.
    pub fn sleep_condition_variable_cs(
        &self,
        cv_addr: usize,
        cs_addr: usize,
        timeout_ms: u32,
    ) -> bool {
        let probe = WaitTraceProbe::start();
        if cv_addr == 0 || cs_addr == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            if probe.finish().is_some() {
                log_slow_wait_trace(0, false, true, timeout_ms, || {
                    format!(
                        "SleepConditionVariableCS(cv={cv_addr:#x}, cs={cs_addr:#x}, timeout_ms={timeout_ms}) -> result=0 (waited_us=0)"
                    )
                });
            }
            return false;
        }
        let cv = self.get_or_insert_cv(cv_addr);
        let cs = self.get_or_insert_cs(cs_addr);
        if !cs.is_owned_by_current_thread() {
            set_last_error(ERROR_ACCESS_DENIED);
            if let Some(waited_us) = probe.finish() {
                log_slow_wait_trace(waited_us, false, true, timeout_ms, || {
                    format!(
                        "SleepConditionVariableCS(cv={cv_addr:#x}, cs={cs_addr:#x}, timeout_ms={timeout_ms}) -> result=0 (waited_us={waited_us})"
                    )
                });
            }
            return false;
        }
        let waiter = cv.register_waiter();
        let Ok(recursion_count) = cs.release_all() else {
            if !cv.remove_waiter(&waiter) {
                // Defensive: if a concurrent wake popped our waiter before removal, forward it
                // so a real sleeper cannot lose a wake token.
                cv.wake_one();
            }
            set_last_error(ERROR_ACCESS_DENIED);
            if let Some(waited_us) = probe.finish() {
                log_slow_wait_trace(waited_us, false, true, timeout_ms, || {
                    format!(
                        "SleepConditionVariableCS(cv={cv_addr:#x}, cs={cs_addr:#x}, timeout_ms={timeout_ms}) -> result=0 (waited_us={waited_us})"
                    )
                });
            }
            return false;
        };
        let timeout =
            (timeout_ms != INFINITE).then(|| Duration::from_millis(u64::from(timeout_ms)));
        let mut woken = waiter.wait_timeout(timeout);
        if !woken {
            woken = cv.resolve_timeout(&waiter);
        }
        cs.reacquire_count(recursion_count);
        if woken {
            set_last_error(ERROR_SUCCESS);
        } else {
            set_last_error(ERROR_TIMEOUT);
        }
        if let Some(waited_us) = probe.finish() {
            log_slow_wait_trace(waited_us, !woken, false, timeout_ms, || {
                format!(
                    "SleepConditionVariableCS(cv={cv_addr:#x}, cs={cs_addr:#x}, timeout_ms={timeout_ms}) -> result={} (waited_us={waited_us})",
                    i32::from(woken)
                )
            });
        }
        woken
    }

    /// Guest `SleepConditionVariableSRW`.
    pub fn sleep_condition_variable_srw(
        &self,
        cv_addr: usize,
        srw_addr: usize,
        timeout_ms: u32,
        flags: u32,
    ) -> bool {
        let probe = WaitTraceProbe::start();
        if cv_addr == 0 || srw_addr == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            if probe.finish().is_some() {
                log_slow_wait_trace(0, false, true, timeout_ms, || {
                    format!(
                        "SleepConditionVariableSRW(cv={cv_addr:#x}, srw={srw_addr:#x}, timeout_ms={timeout_ms}, flags={flags:#x}) -> result=0 (waited_us=0)"
                    )
                });
            }
            return false;
        }
        let cv = self.get_or_insert_cv(cv_addr);
        let srw = self.get_or_insert_srw(srw_addr);
        let shared = (flags & CONDITION_VARIABLE_LOCKMODE_SHARED) != 0;
        let waiter = cv.register_waiter();
        if shared {
            srw.release_shared();
        } else {
            srw.release_exclusive();
        }
        let timeout =
            (timeout_ms != INFINITE).then(|| Duration::from_millis(u64::from(timeout_ms)));
        let mut woken = waiter.wait_timeout(timeout);
        if !woken {
            woken = cv.resolve_timeout(&waiter);
        }
        if shared {
            srw.acquire_shared();
        } else {
            srw.acquire_exclusive();
        }
        if woken {
            set_last_error(ERROR_SUCCESS);
        } else {
            set_last_error(ERROR_TIMEOUT);
        }
        if let Some(waited_us) = probe.finish() {
            log_slow_wait_trace(waited_us, !woken, false, timeout_ms, || {
                format!(
                    "SleepConditionVariableSRW(cv={cv_addr:#x}, srw={srw_addr:#x}, timeout_ms={timeout_ms}, flags={flags:#x}) -> result={} (waited_us={waited_us})",
                    i32::from(woken)
                )
            });
        }
        woken
    }

    /// Guest `WaitOnAddress`.
    ///
    /// # Safety
    /// `address` and `compare_address` must be readable for `address_size` bytes.
    pub unsafe fn wait_on_address(
        &self,
        address: *const u8,
        compare_address: *const u8,
        address_size: usize,
        timeout_ms: u32,
    ) -> bool {
        let probe = WaitTraceProbe::start();
        if address.is_null() || compare_address.is_null() || !matches!(address_size, 1 | 2 | 4 | 8)
        {
            set_last_error(ERROR_INVALID_PARAMETER);
            if probe.finish().is_some() {
                log_slow_wait_trace(0, false, true, timeout_ms, || {
                    format!(
                        "WaitOnAddress(addr={:#x}, size={address_size}, timeout_ms={timeout_ms}) -> result=0 (waited_us=0)",
                        address as usize
                    )
                });
            }
            return false;
        }
        // SAFETY: caller guarantees `compare_address` is readable for `address_size` bytes.
        let cmp = unsafe { std::slice::from_raw_parts(compare_address, address_size) };
        let timeout =
            (timeout_ms != INFINITE).then(|| Duration::from_millis(u64::from(timeout_ms)));
        let observed = if timeout_ms == 0 {
            GuestWaitGuard::empty()
        } else {
            observe_guest_wait(&[0])
        };
        // SAFETY: caller guarantees `address` is readable for `address_size` bytes.
        let waited = unsafe {
            self.address_wait_table
                .wait_on_address(address, cmp, timeout)
        };
        drop(observed);
        let (ok, timed_out, failed) = match waited {
            Ok(WaitResult::Signaled) => {
                set_last_error(ERROR_SUCCESS);
                (true, false, false)
            }
            Ok(WaitResult::TimedOut) => {
                set_last_error(ERROR_TIMEOUT);
                (false, true, false)
            }
            Err(_) => {
                set_last_error(ERROR_INVALID_PARAMETER);
                (false, false, true)
            }
        };
        if let Some(waited_us) = probe.finish() {
            log_slow_wait_trace(waited_us, timed_out, failed, timeout_ms, || {
                format!(
                    "WaitOnAddress(addr={:#x}, size={address_size}, timeout_ms={timeout_ms}) -> result={} (waited_us={waited_us})",
                    address as usize,
                    i32::from(ok)
                )
            });
        }
        ok
    }

    /// Guest `WakeByAddressSingle`.
    pub fn wake_by_address_single(&self, address: usize) {
        self.address_wait_table.wake_single(address);
    }

    /// Guest `WakeByAddressAll`.
    pub fn wake_by_address_all(&self, address: usize) {
        self.address_wait_table.wake_all(address);
    }
}

fn as_os_waitable(handle: &WaitableHandle) -> Waitable<'_> {
    match handle {
        WaitableHandle::Event(ev) => Waitable::Event(ev),
        WaitableHandle::Semaphore(sem) => Waitable::Semaphore(sem),
        WaitableHandle::Mutex(mtx) => Waitable::Mutex(mtx),
        WaitableHandle::Thread(th) => Waitable::Event(&th.done_event),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    use nyxia_os::{ALLOCATION_GRANULARITY, default_clock, default_memory};
    use nyxia_vfs::LooseDirVfs;

    use super::{CondVarState, KernelContext, SrwLockState};
    use crate::kernel::{
        MEM_COALESCE_PLACEHOLDERS, MEM_COMMIT, MEM_DECOMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE,
        MEM_RESERVE, PAGE_READWRITE,
    };

    fn make_test_ctx() -> Arc<KernelContext> {
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-sync-unit-{}-{:?}",
            std::process::id(),
            thread::current().id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let vfs = Arc::new(LooseDirVfs::open(&dir).unwrap());
        KernelContext::new(vfs, default_memory().into(), default_clock().into())
    }

    #[test]
    fn cond_var_resolve_timeout_preserves_popped_wake_one_and_all() {
        let cv = CondVarState::default();
        let w1 = cv.register_waiter();
        let w2 = cv.register_waiter();

        // Simulate `wake_one` popping and flagging `w1` right before `w1` finalizes a timeout.
        cv.wake_one();
        assert!(w1.is_woken());
        assert!(!w2.is_woken());
        assert!(cv.resolve_timeout(&w1));

        // `w2` was still queued and unflagged, so its timeout removes it cleanly.
        assert!(!cv.resolve_timeout(&w2));
        assert!(cv.waiters.lock().unwrap().is_empty());

        // Same linearization for `wake_all`.
        let w3 = cv.register_waiter();
        let w4 = cv.register_waiter();
        cv.wake_all();
        assert!(cv.resolve_timeout(&w3));
        assert!(cv.resolve_timeout(&w4));
        assert!(cv.waiters.lock().unwrap().is_empty());
    }

    #[test]
    fn cond_var_stress_timeout_vs_wake_one_loses_zero_wakes() {
        let cv = Arc::new(CondVarState::default());

        for iter in 0..120u64 {
            let short_timeout = Duration::from_micros(50 + (iter % 7) * 50);

            let cv_a = Arc::clone(&cv);
            let w_a = cv_a.register_waiter();
            let h_a = thread::spawn(move || {
                let mut woken = w_a.wait_timeout(Some(short_timeout));
                if !woken {
                    woken = cv_a.resolve_timeout(&w_a);
                }
                woken
            });

            let cv_b = Arc::clone(&cv);
            let w_b = cv_b.register_waiter();
            let h_b = thread::spawn(move || {
                let mut woken = w_b.wait_timeout(Some(Duration::from_secs(2)));
                if !woken {
                    woken = cv_b.resolve_timeout(&w_b);
                }
                woken
            });

            cv.wake_one();

            let woke_a = h_a.join().unwrap();
            if woke_a {
                cv.wake_all();
                let _ = h_b.join().unwrap();
            } else {
                let woke_b = h_b.join().unwrap();
                assert!(
                    woke_b,
                    "lost wake_one token on iteration {iter}: waiter A timed out and waiter B also timed out"
                );
            }
        }
    }

    #[test]
    fn srw_lock_writer_preference_gates_new_shared_acquires() {
        let srw = Arc::new(SrwLockState::default());

        // Reader 1 acquires shared.
        srw.acquire_shared();
        assert!(srw.try_acquire_shared());
        srw.release_shared();

        // Spawn writer attempting exclusive acquire while reader 1 holds shared.
        let srw_writer = Arc::clone(&srw);
        let writer_acquired = Arc::new(AtomicBool::new(false));
        let writer_acquired_clone = Arc::clone(&writer_acquired);
        let writer_thread = thread::spawn(move || {
            srw_writer.acquire_exclusive();
            writer_acquired_clone.store(true, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(15));
            srw_writer.release_exclusive();
        });

        // Wait until the writer increments `waiting_writers`.
        let start = Instant::now();
        while srw.inner.lock().unwrap().waiting_writers == 0 {
            assert!(
                start.elapsed() < Duration::from_secs(2),
                "writer failed to queue"
            );
            thread::yield_now();
        }

        // While a writer is queued, new shared readers must be gated out.
        assert!(!srw.try_acquire_shared());
        assert!(!writer_acquired.load(Ordering::SeqCst));

        // Releasing the existing reader lets the waiting writer proceed promptly.
        srw.release_shared();
        writer_thread.join().unwrap();
        assert!(writer_acquired.load(Ordering::SeqCst));

        // Once the writer finishes, shared acquisition works again.
        assert!(srw.try_acquire_shared());
        srw.release_shared();
    }

    #[test]
    fn virtual_free_purges_sync_maps_only_on_mem_release() {
        let ctx = make_test_ctx();
        let g = ALLOCATION_GRANULARITY;

        let base_a = ctx.virtual_alloc(0, 2 * g, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        let base_b = ctx.virtual_alloc(0, g, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        assert_ne!(base_a, 0);
        assert_ne!(base_b, 0);

        let cs_a = base_a + 0x40;
        let srw_a = base_a + 0x100;
        let cv_a = base_a + 0x200;
        let cs_b = base_b + 0x40;
        let srw_b = base_b + 0x100;
        let cv_b = base_b + 0x200;

        ctx.initialize_critical_section(cs_a);
        ctx.initialize_srw_lock(srw_a);
        ctx.initialize_condition_variable(cv_a);
        ctx.initialize_critical_section(cs_b);
        ctx.initialize_srw_lock(srw_b);
        ctx.initialize_condition_variable(cv_b);

        // MEM_DECOMMIT must preserve sync entries because the VA reservation still exists.
        assert!(ctx.virtual_free(base_a, g, MEM_DECOMMIT));
        assert!(ctx.critical_sections.lock().unwrap().contains_key(&cs_a));
        assert!(ctx.srw_locks.lock().unwrap().contains_key(&srw_a));
        assert!(ctx.cond_vars.lock().unwrap().contains_key(&cv_a));

        // MEM_RELEASE must purge all sync entries in [base_a, base_a + 2*g) and keep base_b.
        assert!(ctx.virtual_free(base_a, 0, MEM_RELEASE));
        assert!(!ctx.critical_sections.lock().unwrap().contains_key(&cs_a));
        assert!(!ctx.srw_locks.lock().unwrap().contains_key(&srw_a));
        assert!(!ctx.cond_vars.lock().unwrap().contains_key(&cv_a));
        assert!(ctx.critical_sections.lock().unwrap().contains_key(&cs_b));
        assert!(ctx.srw_locks.lock().unwrap().contains_key(&srw_b));
        assert!(ctx.cond_vars.lock().unwrap().contains_key(&cv_b));

        // Placeholder split and coalesce keep the range reserved and must NOT purge sync entries.
        let ph = ctx.virtual_alloc_placeholder(0, 2 * g, 0);
        assert_ne!(ph, 0);
        let ph_cs = ph + 0x80;
        let ph_srw = ph + g + 0x80;
        let ph_cv = ph + g + 0x100;
        ctx.initialize_critical_section(ph_cs);
        ctx.initialize_srw_lock(ph_srw);
        ctx.initialize_condition_variable(ph_cv);

        assert!(ctx.virtual_free(ph, g, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER));
        assert!(ctx.critical_sections.lock().unwrap().contains_key(&ph_cs));
        assert!(ctx.srw_locks.lock().unwrap().contains_key(&ph_srw));
        assert!(ctx.cond_vars.lock().unwrap().contains_key(&ph_cv));

        assert!(ctx.virtual_free(ph, 2 * g, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS));
        assert!(ctx.critical_sections.lock().unwrap().contains_key(&ph_cs));
        assert!(ctx.srw_locks.lock().unwrap().contains_key(&ph_srw));
        assert!(ctx.cond_vars.lock().unwrap().contains_key(&ph_cv));

        // Full MEM_RELEASE of the placeholder purges its sync entries.
        assert!(ctx.virtual_free(ph, 0, MEM_RELEASE));
        assert!(!ctx.critical_sections.lock().unwrap().contains_key(&ph_cs));
        assert!(!ctx.srw_locks.lock().unwrap().contains_key(&ph_srw));
        assert!(!ctx.cond_vars.lock().unwrap().contains_key(&ph_cv));

        assert!(ctx.virtual_free(base_b, 0, MEM_RELEASE));
        assert!(!ctx.critical_sections.lock().unwrap().contains_key(&cs_b));
        assert!(!ctx.srw_locks.lock().unwrap().contains_key(&srw_b));
        assert!(!ctx.cond_vars.lock().unwrap().contains_key(&cv_b));
    }
}
