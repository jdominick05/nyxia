//! Platform-neutral synchronization primitives (`HostEvent`, `HostSemaphore`,
//! `HostMutex`, `AddressWaitTable`, and `wait_multiple`).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use crate::error::{OsError, OsResult};
use crate::thread::{HostThreadHandle, current_thread_id};

/// Reset behavior for [`HostEvent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EventResetMode {
    /// Stays signaled until [`HostEvent::reset`] is explicitly called.
    Manual,
    /// Automatically resets to non-signaled after releasing a single waiter.
    Auto,
}

/// Outcome of a wait operation on a single synchronization primitive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WaitResult {
    /// The primitive became signaled (or a permit/lock was acquired).
    Signaled,
    /// The timeout elapsed before the primitive became signaled.
    TimedOut,
}

/// Outcome of [`wait_multiple`] across a slice of [`Waitable`] objects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MultiWaitResult {
    /// When `wait_all` is `false`, the zero-based index of the object that was signaled.
    /// When `wait_all` is `true`, `0` indicates all objects were acquired.
    Signaled(usize),
    /// The timeout elapsed before the wait condition was satisfied.
    TimedOut,
}

#[derive(Debug)]
struct MultiWaiter {
    seq: Mutex<u64>,
    cv: Condvar,
}

impl MultiWaiter {
    fn new() -> Self {
        Self {
            seq: Mutex::new(0),
            cv: Condvar::new(),
        }
    }

    fn current_seq(&self) -> u64 {
        *self.seq.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn notify(&self) {
        let mut guard = self.seq.lock().unwrap_or_else(|e| e.into_inner());
        *guard = guard.wrapping_add(1);
        self.cv.notify_all();
    }

    fn wait_since(&self, seen_seq: u64, deadline: Option<Instant>) -> bool {
        let mut guard = self.seq.lock().unwrap_or_else(|e| e.into_inner());
        while *guard == seen_seq {
            if let Some(dl) = deadline {
                let now = Instant::now();
                if now >= dl {
                    return false;
                }
                let (next_guard, res) = self
                    .cv
                    .wait_timeout(guard, dl.saturating_duration_since(now))
                    .unwrap_or_else(|e| e.into_inner());
                guard = next_guard;
                if *guard != seen_seq {
                    return true;
                }
                if res.timed_out() {
                    return false;
                }
            } else {
                guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
        }
        true
    }
}

#[derive(Debug, Default)]
struct WaitBroadcaster {
    subscribers: Mutex<Vec<Weak<MultiWaiter>>>,
}

impl WaitBroadcaster {
    fn subscribe(&self, waiter: &Arc<MultiWaiter>) {
        let mut guard = self.subscribers.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|w| w.strong_count() > 0);
        guard.push(Arc::downgrade(waiter));
    }

    fn notify_all(&self) {
        let mut guard = self.subscribers.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|w| {
            if let Some(waiter) = w.upgrade() {
                waiter.notify();
                true
            } else {
                false
            }
        });
    }
}

#[derive(Debug)]
struct EventState {
    signaled: bool,
}

/// Cross-platform manual- or auto-reset event primitive.
#[derive(Debug)]
pub struct HostEvent {
    mode: EventResetMode,
    state: Mutex<EventState>,
    cv: Condvar,
    broadcaster: WaitBroadcaster,
}

impl HostEvent {
    /// Create a new [`HostEvent`] with the given reset mode and initial signaled state.
    #[must_use]
    pub fn new(mode: EventResetMode, initial_state: bool) -> Self {
        Self {
            mode,
            state: Mutex::new(EventState {
                signaled: initial_state,
            }),
            cv: Condvar::new(),
            broadcaster: WaitBroadcaster::default(),
        }
    }

    /// Return the configured [`EventResetMode`].
    #[must_use]
    pub const fn mode(&self) -> EventResetMode {
        self.mode
    }

    /// Transition the event to the signaled state, waking waiting threads.
    pub fn set(&self) {
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.signaled = true;
            match self.mode {
                EventResetMode::Manual => self.cv.notify_all(),
                EventResetMode::Auto => self.cv.notify_one(),
            }
        }
        self.broadcaster.notify_all();
    }

    /// Transition the event to the non-signaled state.
    pub fn reset(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.signaled = false;
    }

    /// Non-blocking check of whether the event is currently signaled.
    ///
    /// Does **not** consume an auto-reset signal.
    #[must_use]
    pub fn is_signaled(&self) -> bool {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.signaled
    }

    /// Non-blocking acquire: returns `true` if signaled (and consumes auto-reset signal).
    pub fn try_acquire(&self) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.signaled {
            return false;
        }
        if self.mode == EventResetMode::Auto {
            guard.signaled = false;
        }
        true
    }

    /// Block until the event becomes signaled.
    ///
    /// For [`EventResetMode::Auto`], consumes the signal before returning.
    pub fn wait(&self) -> WaitResult {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !guard.signaled {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        if self.mode == EventResetMode::Auto {
            guard.signaled = false;
        }
        WaitResult::Signaled
    }

    /// Block until the event becomes signaled or `timeout` elapses.
    ///
    /// For [`EventResetMode::Auto`], consumes the signal only when returning
    /// [`WaitResult::Signaled`].
    pub fn wait_timeout(&self, timeout: Duration) -> WaitResult {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.signaled {
            if self.mode == EventResetMode::Auto {
                guard.signaled = false;
            }
            return WaitResult::Signaled;
        }
        if timeout.is_zero() {
            return WaitResult::TimedOut;
        }

        let Some(deadline) = Instant::now().checked_add(timeout) else {
            drop(guard);
            return self.wait();
        };

        while !guard.signaled {
            let now = Instant::now();
            if now >= deadline {
                return WaitResult::TimedOut;
            }
            let remaining = deadline.saturating_duration_since(now);
            let (next_guard, wait_res) = self
                .cv
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
            if guard.signaled {
                break;
            }
            if wait_res.timed_out() {
                return WaitResult::TimedOut;
            }
        }

        if self.mode == EventResetMode::Auto {
            guard.signaled = false;
        }
        WaitResult::Signaled
    }
}

#[derive(Debug)]
struct SemaphoreState {
    count: u32,
}

/// Cross-platform counting semaphore primitive.
#[derive(Debug)]
pub struct HostSemaphore {
    max_count: u32,
    state: Mutex<SemaphoreState>,
    cv: Condvar,
    broadcaster: WaitBroadcaster,
}

impl HostSemaphore {
    /// Create a counting semaphore with `initial_count` permits and `max_count` cap.
    pub fn new(initial_count: u32, max_count: u32) -> OsResult<Self> {
        if max_count == 0 || initial_count > max_count {
            return Err(OsError::InvalidArgument(
                "invalid semaphore initial or maximum count",
            ));
        }
        Ok(Self {
            max_count,
            state: Mutex::new(SemaphoreState {
                count: initial_count,
            }),
            cv: Condvar::new(),
            broadcaster: WaitBroadcaster::default(),
        })
    }

    /// Return `true` if at least one permit is currently available without consuming it.
    #[must_use]
    pub fn is_available(&self) -> bool {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.count > 0
    }

    /// Attempt to acquire one permit without blocking.
    pub fn try_acquire(&self) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.count > 0 {
            guard.count -= 1;
            true
        } else {
            false
        }
    }

    /// Release `count` permits back to the semaphore, returning the previous count.
    pub fn release(&self, count: u32) -> OsResult<u32> {
        if count == 0 {
            return Err(OsError::InvalidArgument(
                "semaphore release count must be non-zero",
            ));
        }
        let prev = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let prev = guard.count;
            let next = prev
                .checked_add(count)
                .filter(|&v| v <= self.max_count)
                .ok_or(OsError::InvalidArgument("semaphore count exceeds maximum"))?;
            guard.count = next;
            if count == 1 {
                self.cv.notify_one();
            } else {
                self.cv.notify_all();
            }
            prev
        };
        self.broadcaster.notify_all();
        Ok(prev)
    }

    /// Acquire one permit, blocking until available.
    pub fn wait(&self) -> WaitResult {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while guard.count == 0 {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        guard.count -= 1;
        WaitResult::Signaled
    }

    /// Acquire one permit, blocking at most `timeout`.
    pub fn wait_timeout(&self, timeout: Duration) -> WaitResult {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.count > 0 {
            guard.count -= 1;
            return WaitResult::Signaled;
        }
        if timeout.is_zero() {
            return WaitResult::TimedOut;
        }

        let Some(deadline) = Instant::now().checked_add(timeout) else {
            drop(guard);
            return self.wait();
        };

        while guard.count == 0 {
            let now = Instant::now();
            if now >= deadline {
                return WaitResult::TimedOut;
            }
            let remaining = deadline.saturating_duration_since(now);
            let (next_guard, wait_res) = self
                .cv
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
            if guard.count > 0 {
                break;
            }
            if wait_res.timed_out() {
                return WaitResult::TimedOut;
            }
        }

        guard.count -= 1;
        WaitResult::Signaled
    }
}

#[derive(Debug)]
struct MutexState {
    owner_thread: Option<u64>,
    recursion_count: u32,
}

/// Cross-platform recursive, owner-tracked mutex primitive.
#[derive(Debug)]
pub struct HostMutex {
    state: Mutex<MutexState>,
    cv: Condvar,
    broadcaster: WaitBroadcaster,
}

impl HostMutex {
    /// Create a new [`HostMutex`], optionally owned by the calling thread.
    #[must_use]
    pub fn new(initial_owner: bool) -> Self {
        let (owner_thread, recursion_count) = if initial_owner {
            (Some(current_thread_id()), 1)
        } else {
            (None, 0)
        };
        Self {
            state: Mutex::new(MutexState {
                owner_thread,
                recursion_count,
            }),
            cv: Condvar::new(),
            broadcaster: WaitBroadcaster::default(),
        }
    }

    /// Return `true` if the mutex is currently unowned or owned by the calling thread.
    #[must_use]
    pub fn is_available_for_current_thread(&self) -> bool {
        let tid = current_thread_id();
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.owner_thread.is_none() || guard.owner_thread == Some(tid)
    }

    /// Return `true` if the mutex is currently held by any thread.
    #[must_use]
    pub fn is_owned(&self) -> bool {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.owner_thread.is_some()
    }

    /// Return `true` if the mutex is currently owned by the calling thread.
    #[must_use]
    pub fn is_owned_by_current_thread(&self) -> bool {
        let tid = current_thread_id();
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.owner_thread == Some(tid) && guard.recursion_count > 0
    }

    /// Attempt to acquire ownership without blocking.
    pub fn try_acquire(&self) -> bool {
        let tid = current_thread_id();
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.owner_thread.is_none() || guard.owner_thread == Some(tid) {
            guard.owner_thread = Some(tid);
            guard.recursion_count = guard.recursion_count.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Acquire ownership of the mutex, blocking until available.
    pub fn wait(&self) -> WaitResult {
        let tid = current_thread_id();
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while guard.owner_thread.is_some() && guard.owner_thread != Some(tid) {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        guard.owner_thread = Some(tid);
        guard.recursion_count = guard.recursion_count.saturating_add(1);
        WaitResult::Signaled
    }

    /// Acquire ownership of the mutex, blocking at most `timeout`.
    pub fn wait_timeout(&self, timeout: Duration) -> WaitResult {
        let tid = current_thread_id();
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.owner_thread.is_none() || guard.owner_thread == Some(tid) {
            guard.owner_thread = Some(tid);
            guard.recursion_count = guard.recursion_count.saturating_add(1);
            return WaitResult::Signaled;
        }
        if timeout.is_zero() {
            return WaitResult::TimedOut;
        }

        let Some(deadline) = Instant::now().checked_add(timeout) else {
            drop(guard);
            return self.wait();
        };

        while guard.owner_thread.is_some() && guard.owner_thread != Some(tid) {
            let now = Instant::now();
            if now >= deadline {
                return WaitResult::TimedOut;
            }
            let remaining = deadline.saturating_duration_since(now);
            let (next_guard, wait_res) = self
                .cv
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
            if guard.owner_thread.is_none() || guard.owner_thread == Some(tid) {
                break;
            }
            if wait_res.timed_out() {
                return WaitResult::TimedOut;
            }
        }

        guard.owner_thread = Some(tid);
        guard.recursion_count = guard.recursion_count.saturating_add(1);
        WaitResult::Signaled
    }

    /// Release one recursive acquisition held by the calling thread.
    pub fn release(&self) -> OsResult<()> {
        let tid = current_thread_id();
        let became_free = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.owner_thread != Some(tid) || guard.recursion_count == 0 {
                return Err(OsError::InvalidArgument(
                    "calling thread does not own HostMutex",
                ));
            }
            guard.recursion_count -= 1;
            if guard.recursion_count == 0 {
                guard.owner_thread = None;
                self.cv.notify_one();
                true
            } else {
                false
            }
        };
        if became_free {
            self.broadcaster.notify_all();
        }
        Ok(())
    }

    /// Release all recursive acquisitions held by the calling thread, returning the
    /// previous recursion count.
    ///
    /// Returns [`OsError::InvalidArgument`] if the calling thread does not own the mutex.
    pub fn release_all(&self) -> OsResult<u32> {
        let tid = current_thread_id();
        let prev_count = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.owner_thread != Some(tid) || guard.recursion_count == 0 {
                return Err(OsError::InvalidArgument(
                    "calling thread does not own HostMutex",
                ));
            }
            let prev = guard.recursion_count;
            guard.recursion_count = 0;
            guard.owner_thread = None;
            self.cv.notify_one();
            prev
        };
        self.broadcaster.notify_all();
        Ok(prev_count)
    }

    /// Block until the mutex is unowned (or already owned by the calling thread), then
    /// restore ownership with the exact recursion `count`.
    ///
    /// If `count == 0`, this is a no-op so the non-zero recursion invariant is preserved.
    pub fn reacquire_count(&self, count: u32) {
        if count == 0 {
            return;
        }
        let tid = current_thread_id();
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while guard.owner_thread.is_some() && guard.owner_thread != Some(tid) {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        guard.owner_thread = Some(tid);
        guard.recursion_count = count;
    }
}

/// Borrowed reference to any waitable `nyxia-os` synchronization object.
#[derive(Debug, Clone, Copy)]
pub enum Waitable<'a> {
    /// Manual- or auto-reset event.
    Event(&'a HostEvent),
    /// Counting semaphore.
    Semaphore(&'a HostSemaphore),
    /// Owner-tracked recursive mutex.
    Mutex(&'a HostMutex),
    /// Spawned thread handle (signaled upon thread exit).
    Thread(&'a HostThreadHandle),
}

impl Waitable<'_> {
    fn subscribe(&self, waiter: &Arc<MultiWaiter>) {
        match self {
            Self::Event(ev) => ev.broadcaster.subscribe(waiter),
            Self::Semaphore(sem) => sem.broadcaster.subscribe(waiter),
            Self::Mutex(mtx) => mtx.broadcaster.subscribe(waiter),
            Self::Thread(th) => th.completion_event().broadcaster.subscribe(waiter),
        }
    }

    fn is_ready(&self) -> bool {
        match self {
            Self::Event(ev) => ev.is_signaled(),
            Self::Semaphore(sem) => sem.is_available(),
            Self::Mutex(mtx) => mtx.is_available_for_current_thread(),
            Self::Thread(th) => th.is_finished(),
        }
    }

    fn try_acquire(&self) -> bool {
        match self {
            Self::Event(ev) => ev.try_acquire(),
            Self::Semaphore(sem) => sem.try_acquire(),
            Self::Mutex(mtx) => mtx.try_acquire(),
            Self::Thread(th) => th.is_finished(),
        }
    }
}

static WAIT_ALL_LOCK: Mutex<()> = Mutex::new(());

/// Wait for either any one (`wait_all = false`) or all (`wait_all = true`) objects in `objects`
/// without busy-spinning.
pub fn wait_multiple(
    objects: &[Waitable<'_>],
    wait_all: bool,
    timeout: Option<Duration>,
) -> OsResult<MultiWaitResult> {
    if objects.is_empty() {
        return Err(OsError::InvalidArgument(
            "wait_multiple requires at least one waitable object",
        ));
    }

    let deadline = match timeout {
        Some(d) if d.is_zero() => {
            return Ok(try_wait_multiple_once(objects, wait_all)
                .map_or(MultiWaitResult::TimedOut, MultiWaitResult::Signaled));
        }
        Some(d) => Instant::now().checked_add(d),
        None => None,
    };

    let waiter = Arc::new(MultiWaiter::new());
    for obj in objects {
        obj.subscribe(&waiter);
    }

    loop {
        let seen_seq = waiter.current_seq();
        if let Some(idx) = try_wait_multiple_once(objects, wait_all) {
            return Ok(MultiWaitResult::Signaled(idx));
        }
        if !waiter.wait_since(seen_seq, deadline) {
            if let Some(idx) = try_wait_multiple_once(objects, wait_all) {
                return Ok(MultiWaitResult::Signaled(idx));
            }
            return Ok(MultiWaitResult::TimedOut);
        }
    }
}

fn try_wait_multiple_once(objects: &[Waitable<'_>], wait_all: bool) -> Option<usize> {
    if !wait_all {
        for (idx, obj) in objects.iter().enumerate() {
            if obj.try_acquire() {
                return Some(idx);
            }
        }
        return None;
    }

    let _all_guard = WAIT_ALL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if objects.iter().all(Waitable::is_ready) {
        let mut acquired_count = 0usize;
        let mut ok = true;
        for obj in objects {
            if obj.try_acquire() {
                acquired_count += 1;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            return Some(0);
        }
        // Best-effort rollback for any mutex/semaphore/auto-reset event acquired before a race.
        for obj in &objects[..acquired_count] {
            match obj {
                Waitable::Event(ev) if ev.mode() == EventResetMode::Auto => {
                    ev.set();
                }
                Waitable::Semaphore(sem) => {
                    let _ = sem.release(1);
                }
                Waitable::Mutex(mtx) => {
                    let _ = mtx.release();
                }
                Waitable::Event(_) | Waitable::Thread(_) => {}
            }
        }
    }
    None
}

#[derive(Debug)]
struct AddressWaiter {
    woken: Mutex<bool>,
    cv: Condvar,
}

impl AddressWaiter {
    fn new() -> Self {
        Self {
            woken: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    fn mark_woken(&self) {
        let mut guard = self.woken.lock().unwrap_or_else(|e| e.into_inner());
        *guard = true;
    }

    fn notify(&self) {
        self.cv.notify_one();
    }

    fn is_woken(&self) -> bool {
        *self.woken.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait_timeout(&self, deadline: Option<Instant>) -> WaitResult {
        let mut guard = self.woken.lock().unwrap_or_else(|e| e.into_inner());
        while !*guard {
            if let Some(dl) = deadline {
                let now = Instant::now();
                if now >= dl {
                    return WaitResult::TimedOut;
                }
                let (next_guard, res) = self
                    .cv
                    .wait_timeout(guard, dl.saturating_duration_since(now))
                    .unwrap_or_else(|e| e.into_inner());
                guard = next_guard;
                if *guard {
                    return WaitResult::Signaled;
                }
                if res.timed_out() {
                    return WaitResult::TimedOut;
                }
            } else {
                guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
        }
        WaitResult::Signaled
    }
}

/// Clean-room address-keyed wait table (`WaitOnAddress` / `WakeByAddressSingle` / `WakeByAddressAll`).
#[derive(Debug, Default)]
pub struct AddressWaitTable {
    waiters: Mutex<HashMap<usize, VecDeque<Arc<AddressWaiter>>>>,
}

impl AddressWaitTable {
    /// Create an empty [`AddressWaitTable`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Remove `waiter` from `key`'s queue if it is still queued.
    ///
    /// Returns `true` if `waiter` was still queued and removed, or `false` if a concurrent
    /// wake already popped and flagged it under the queue lock.
    fn remove_waiter(&self, key: usize, waiter: &Arc<AddressWaiter>) -> bool {
        let mut guard = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
        let mut removed = false;
        if let Some(queue) = guard.get_mut(&key) {
            let before = queue.len();
            queue.retain(|entry| !Arc::ptr_eq(entry, waiter));
            removed = queue.len() < before;
            if queue.is_empty() {
                guard.remove(&key);
            }
        }
        removed
    }

    /// Finalize a timed-out wait: remove `waiter` if still queued, otherwise treat an
    /// already-popped-and-flagged waiter as [`WaitResult::Signaled`] so no wake token is lost.
    fn resolve_timeout(&self, key: usize, waiter: &Arc<AddressWaiter>) -> WaitResult {
        let was_queued = self.remove_waiter(key, waiter);
        if !was_queued && waiter.is_woken() {
            WaitResult::Signaled
        } else {
            WaitResult::TimedOut
        }
    }

    /// Block if the 1, 2, 4, or 8 bytes at `address` equal `compare`, until woken or `timeout` elapses.
    ///
    /// Returns [`WaitResult::Signaled`] immediately if `*address != *compare`, or once woken.
    ///
    /// # Safety
    ///
    /// `address` must be non-null and readable for `compare.len()` bytes.
    pub unsafe fn wait_on_address(
        &self,
        address: *const u8,
        compare: &[u8],
        timeout: Option<Duration>,
    ) -> OsResult<WaitResult> {
        if address.is_null() {
            return Err(OsError::InvalidArgument("wait_on_address address is null"));
        }
        if !matches!(compare.len(), 1 | 2 | 4 | 8) {
            return Err(OsError::InvalidArgument(
                "wait_on_address size must be 1, 2, 4, or 8 bytes",
            ));
        }

        let key = address as usize;
        let waiter = {
            let mut guard = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: caller guarantees `address` is readable for `compare.len()` bytes.
            let matches = unsafe { bytes_equal_at(address, compare) };
            if !matches {
                return Ok(WaitResult::Signaled);
            }
            if matches!(timeout, Some(d) if d.is_zero()) {
                return Ok(WaitResult::TimedOut);
            }
            let w = Arc::new(AddressWaiter::new());
            guard.entry(key).or_default().push_back(Arc::clone(&w));
            w
        };

        let deadline = timeout.and_then(|d| Instant::now().checked_add(d));
        let res = waiter.wait_timeout(deadline);
        if res == WaitResult::TimedOut {
            return Ok(self.resolve_timeout(key, &waiter));
        }
        Ok(res)
    }

    /// Wake at most one thread waiting on `address`.
    pub fn wake_single(&self, address: usize) {
        let waiter = {
            let mut guard = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
            let w = guard.get_mut(&address).and_then(VecDeque::pop_front);
            if let Some(ref popped) = w {
                popped.mark_woken();
            }
            if guard.get(&address).is_some_and(VecDeque::is_empty) {
                guard.remove(&address);
            }
            w
        };
        if let Some(w) = waiter {
            w.notify();
        }
    }

    /// Wake all threads currently waiting on `address`.
    pub fn wake_all(&self, address: usize) {
        let waiters = {
            let mut guard = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
            let removed = guard.remove(&address);
            if let Some(ref queue) = removed {
                for w in queue {
                    w.mark_woken();
                }
            }
            removed
        };
        if let Some(queue) = waiters {
            for w in queue {
                w.notify();
            }
        }
    }
}

/// # Safety
/// `address` must be readable for `compare.len()` bytes (1, 2, 4, or 8).
unsafe fn bytes_equal_at(address: *const u8, compare: &[u8]) -> bool {
    let addr_val = address as usize;
    match compare.len() {
        1 => {
            // SAFETY: 1-byte aligned read from valid `address`.
            let v = unsafe { (&*(address.cast::<AtomicU8>())).load(Ordering::SeqCst) };
            v == compare[0]
        }
        2 if addr_val.is_multiple_of(2) => {
            // SAFETY: 2-byte aligned read from valid `address`.
            let v = unsafe { (&*(address.cast::<AtomicU16>())).load(Ordering::SeqCst) };
            v.to_le_bytes() == compare
        }
        4 if addr_val.is_multiple_of(4) => {
            // SAFETY: 4-byte aligned read from valid `address`.
            let v = unsafe { (&*(address.cast::<AtomicU32>())).load(Ordering::SeqCst) };
            v.to_le_bytes() == compare
        }
        8 if addr_val.is_multiple_of(8) => {
            // SAFETY: 8-byte aligned read from valid `address`.
            let v = unsafe { (&*(address.cast::<AtomicU64>())).load(Ordering::SeqCst) };
            v.to_le_bytes() == compare
        }
        n => {
            let mut buf = [0u8; 8];
            for (i, slot) in buf[..n].iter_mut().enumerate() {
                // SAFETY: `address + i` is within `compare.len()` readable bytes.
                *slot = unsafe { std::ptr::read_volatile(address.add(i)) };
            }
            &buf[..n] == compare
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::{Duration, Instant};

    use super::{AddressWaitTable, AddressWaiter, WaitResult};

    #[test]
    fn address_wait_table_resolve_timeout_preserves_popped_wake_single_and_all() {
        let table = AddressWaitTable::new();
        let key = 0x1000usize;

        let w1 = Arc::new(AddressWaiter::new());
        let w2 = Arc::new(AddressWaiter::new());
        {
            let mut guard = table.waiters.lock().unwrap();
            let q = guard.entry(key).or_default();
            q.push_back(Arc::clone(&w1));
            q.push_back(Arc::clone(&w2));
        }

        // Simulate `wake_single` popping and flagging `w1` right as `w1` times out.
        table.wake_single(key);
        assert!(w1.is_woken());
        assert!(!w2.is_woken());
        assert_eq!(table.resolve_timeout(key, &w1), WaitResult::Signaled);

        // `w2` is still queued and unflagged, so its timeout removes it cleanly.
        assert_eq!(table.resolve_timeout(key, &w2), WaitResult::TimedOut);
        assert!(table.waiters.lock().unwrap().is_empty());

        // Same linearization for `wake_all`.
        let w3 = Arc::new(AddressWaiter::new());
        let w4 = Arc::new(AddressWaiter::new());
        {
            let mut guard = table.waiters.lock().unwrap();
            let q = guard.entry(key).or_default();
            q.push_back(Arc::clone(&w3));
            q.push_back(Arc::clone(&w4));
        }
        table.wake_all(key);
        assert_eq!(table.resolve_timeout(key, &w3), WaitResult::Signaled);
        assert_eq!(table.resolve_timeout(key, &w4), WaitResult::Signaled);
        assert!(table.waiters.lock().unwrap().is_empty());
    }

    #[test]
    fn address_wait_table_stress_timeout_vs_wake_single_loses_zero_wakes() {
        let table = Arc::new(AddressWaitTable::new());
        let key = 0x2000usize;

        for iter in 0..120u64 {
            let short_timeout = Duration::from_micros(50 + (iter % 7) * 50);
            let w_a = Arc::new(AddressWaiter::new());
            let w_b = Arc::new(AddressWaiter::new());
            {
                let mut guard = table.waiters.lock().unwrap();
                let q = guard.entry(key).or_default();
                q.push_back(Arc::clone(&w_a));
                q.push_back(Arc::clone(&w_b));
            }

            let barrier = Arc::new(Barrier::new(3));

            let t_a = Arc::clone(&table);
            let b_a = Arc::clone(&barrier);
            let h_a = thread::spawn(move || {
                b_a.wait();
                let res = w_a.wait_timeout(Instant::now().checked_add(short_timeout));
                if res == WaitResult::TimedOut {
                    t_a.resolve_timeout(key, &w_a)
                } else {
                    res
                }
            });

            let t_b = Arc::clone(&table);
            let b_b = Arc::clone(&barrier);
            let h_b = thread::spawn(move || {
                b_b.wait();
                let res = w_b.wait_timeout(Instant::now().checked_add(Duration::from_secs(2)));
                if res == WaitResult::TimedOut {
                    t_b.resolve_timeout(key, &w_b)
                } else {
                    res
                }
            });

            barrier.wait();
            table.wake_single(key);

            let res_a = h_a.join().unwrap();
            if res_a == WaitResult::Signaled {
                // Waiter A consumed the wake token; wake B so it exits promptly.
                table.wake_all(key);
                let _ = h_b.join().unwrap();
            } else {
                // Waiter A timed out without consuming the wake token, so waiter B MUST have
                // received that single wake rather than hanging until its 2s timeout.
                let res_b = h_b.join().unwrap();
                assert_eq!(
                    res_b,
                    WaitResult::Signaled,
                    "lost wake_single token on iteration {iter}: waiter A timed out and waiter B also timed out"
                );
            }
        }
    }
}
