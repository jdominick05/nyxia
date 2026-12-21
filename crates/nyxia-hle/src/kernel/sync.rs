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
}

#[derive(Debug, Default)]
pub(super) struct SrwLockState {
    inner: Mutex<SrwInner>,
    cv: Condvar,
}

impl SrwLockState {
    fn acquire_exclusive(&self) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        while g.writer || g.readers > 0 {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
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
        while g.writer {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        g.readers = g.readers.saturating_add(1);
    }

    fn try_acquire_shared(&self) -> bool {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.writer {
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

    fn wake(&self) {
        let mut g = self.woken.lock().unwrap_or_else(|e| e.into_inner());
        *g = true;
        self.cv.notify_one();
    }

    fn wait_timeout(&self, timeout: Option<Duration>) -> bool {
        let deadline = timeout.and_then(|d| Instant::now().checked_add(d));
        let mut g = self.woken.lock().unwrap_or_else(|e| e.into_inner());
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

    fn remove_waiter(&self, waiter: &Arc<CondWaiter>) {
        self.waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|entry| !Arc::ptr_eq(entry, waiter));
    }

    fn wake_one(&self) {
        let w = self
            .waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front();
        if let Some(waiter) = w {
            waiter.wake();
        }
    }

    fn wake_all(&self) {
        let all: Vec<Arc<CondWaiter>> = self
            .waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
            .collect();
        for waiter in all {
            waiter.wake();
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
        let result = match wait_multiple(&[w], false, timeout) {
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
        let result = match wait_multiple(&waitables, wait_all, timeout) {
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
            let _ = mtx.wait();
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
        let waiter = cv.register_waiter();
        let _ = cs.release();
        let timeout =
            (timeout_ms != INFINITE).then(|| Duration::from_millis(u64::from(timeout_ms)));
        let woken = waiter.wait_timeout(timeout);
        if !woken {
            cv.remove_waiter(&waiter);
        }
        let _ = cs.wait();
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
        let woken = waiter.wait_timeout(timeout);
        if !woken {
            cv.remove_waiter(&waiter);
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
        // SAFETY: caller guarantees `address` is readable for `address_size` bytes.
        let (ok, timed_out, failed) = match unsafe {
            self.address_wait_table
                .wait_on_address(address, cmp, timeout)
        } {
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
