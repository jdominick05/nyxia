//! Platform-neutral synchronization primitives (`HostEvent`, `HostSemaphore`).

use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::error::{OsError, OsResult};

/// Reset behavior for [`HostEvent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EventResetMode {
    /// Stays signaled until [`HostEvent::reset`] is explicitly called.
    Manual,
    /// Automatically resets to non-signaled after releasing a single waiter.
    Auto,
}

/// Outcome of a wait operation on a synchronization primitive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WaitResult {
    /// The primitive became signaled (or a permit was acquired).
    Signaled,
    /// The timeout elapsed before the primitive became signaled.
    TimedOut,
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
        }
    }

    /// Return the configured [`EventResetMode`].
    #[must_use]
    pub const fn mode(&self) -> EventResetMode {
        self.mode
    }

    /// Transition the event to the signaled state, waking waiting threads.
    pub fn set(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.signaled = true;
        match self.mode {
            EventResetMode::Manual => self.cv.notify_all(),
            EventResetMode::Auto => self.cv.notify_one(),
        }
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
        })
    }

    /// Release `count` permits back to the semaphore, returning the previous count.
    pub fn release(&self, count: u32) -> OsResult<u32> {
        if count == 0 {
            return Err(OsError::InvalidArgument(
                "semaphore release count must be non-zero",
            ));
        }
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
