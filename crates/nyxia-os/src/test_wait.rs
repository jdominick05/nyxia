//! Bounded synchronization helpers for tests.
//!
//! Replaces unbounded `Barrier::wait`, `Condvar::wait`, `mpsc::Receiver::recv`,
//! and spin loops in multi-threaded tests so a failed assertion or a slow host
//! fails promptly with a clear message instead of hanging the test runner.

use std::fmt;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Default time limit for bounded test waits.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(5);

/// Reason a [`BoundedBarrier`] wait did not complete a round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitTimeout {
    /// Fewer than the required number of parties arrived before the deadline.
    TimedOut,
    /// Another party timed out or an abort guard cancelled the barrier.
    Aborted,
}

impl fmt::Display for WaitTimeout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TimedOut => f.write_str("timed out waiting for peer threads"),
            Self::Aborted => f.write_str("barrier aborted by another thread or unwind"),
        }
    }
}

struct BarrierState {
    generation: u64,
    arrived: usize,
    aborted: bool,
}

/// Reusable multi-party barrier with a time limit and explicit abort support.
///
/// Once any party times out or [`Self::abort`] is called, every current and
/// subsequent waiter wakes immediately with [`WaitTimeout::Aborted`] rather
/// than blocking indefinitely during stack unwinding.
pub struct BoundedBarrier {
    parties: usize,
    state: Mutex<BarrierState>,
    cv: Condvar,
}

impl BoundedBarrier {
    /// Create a barrier for `parties` threads.
    #[must_use]
    pub fn new(parties: usize) -> Arc<Self> {
        Arc::new(Self {
            parties,
            state: Mutex::new(BarrierState {
                generation: 0,
                arrived: 0,
                aborted: false,
            }),
            cv: Condvar::new(),
        })
    }

    /// Wait until all parties arrive for the current round, or until `timeout`
    /// elapses or the barrier is aborted.
    pub fn wait_timeout(&self, timeout: Duration) -> Result<(), WaitTimeout> {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if state.aborted {
            return Err(WaitTimeout::Aborted);
        }
        let my_gen = state.generation;
        state.arrived += 1;
        if state.arrived >= self.parties {
            state.arrived = 0;
            state.generation = state.generation.wrapping_add(1);
            self.cv.notify_all();
            return Ok(());
        }
        let deadline = Instant::now() + timeout;
        while state.generation == my_gen && !state.aborted {
            let now = Instant::now();
            if now >= deadline {
                state.aborted = true;
                self.cv.notify_all();
                return Err(WaitTimeout::TimedOut);
            }
            let (next, _) = self
                .cv
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(|p| p.into_inner());
            state = next;
        }
        if state.generation != my_gen {
            Ok(())
        } else {
            Err(WaitTimeout::Aborted)
        }
    }

    /// Wait up to [`DEFAULT_TIMEOUT`] for all parties to arrive, panicking with
    /// `label` on timeout or abort.
    pub fn wait(&self, label: &str) {
        if let Err(err) = self.wait_timeout(DEFAULT_TIMEOUT) {
            panic!(
                "{label}: {err} (parties={}, limit={DEFAULT_TIMEOUT:?})",
                self.parties
            );
        }
    }

    /// Abort the barrier, waking every waiting thread immediately.
    pub fn abort(&self) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.aborted = true;
        self.cv.notify_all();
    }

    /// Return a guard that calls [`Self::abort`] on drop.
    ///
    /// Declare this guard after any worker pool (or inside `std::thread::scope`)
    /// so unwinding aborts parked workers before they are joined.
    #[must_use]
    pub fn abort_guard(self: &Arc<Self>) -> BarrierAbortGuard {
        BarrierAbortGuard {
            barrier: Arc::clone(self),
        }
    }
}

/// RAII guard that calls [`BoundedBarrier::abort`] when dropped.
pub struct BarrierAbortGuard {
    barrier: Arc<BoundedBarrier>,
}

impl Drop for BarrierAbortGuard {
    fn drop(&mut self) {
        self.barrier.abort();
    }
}

/// One-shot manual-reset gate with bounded waits and drop-safe release.
pub struct BoundedGate {
    open: Mutex<bool>,
    cv: Condvar,
}

impl BoundedGate {
    /// Create a closed gate.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            open: Mutex::new(false),
            cv: Condvar::new(),
        })
    }

    /// Open the gate and wake all waiting threads.
    pub fn release(&self) {
        let mut open = self.open.lock().unwrap_or_else(|p| p.into_inner());
        *open = true;
        self.cv.notify_all();
    }

    /// Return whether [`Self::release`] has been called.
    #[must_use]
    pub fn is_released(&self) -> bool {
        *self.open.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Block until the gate opens or `timeout` elapses. Returns `true` if opened.
    #[must_use]
    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut open = self.open.lock().unwrap_or_else(|p| p.into_inner());
        while !*open {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (next, _) = self
                .cv
                .wait_timeout(open, deadline - now)
                .unwrap_or_else(|p| p.into_inner());
            open = next;
        }
        true
    }

    /// Wait up to [`DEFAULT_TIMEOUT`] for the gate to open, panicking with
    /// `label` if the deadline elapses.
    pub fn wait(&self, label: &str) {
        assert!(
            self.wait_timeout(DEFAULT_TIMEOUT),
            "{label}: gate did not open within {DEFAULT_TIMEOUT:?}"
        );
    }

    /// Return a guard that calls [`Self::release`] on drop.
    ///
    /// Declare this guard after any worker pool (or inside `std::thread::scope`)
    /// so unwinding unblocks parked workers before they are joined.
    #[must_use]
    pub fn release_guard(self: &Arc<Self>) -> GateReleaseGuard {
        GateReleaseGuard {
            gate: Arc::clone(self),
        }
    }
}

/// RAII guard that calls [`BoundedGate::release`] when dropped.
pub struct GateReleaseGuard {
    gate: Arc<BoundedGate>,
}

impl Drop for GateReleaseGuard {
    fn drop(&mut self) {
        self.gate.release();
    }
}

/// Receive one value from `rx` within `timeout`, panicking with `label` on
/// timeout or disconnect.
pub fn recv_timeout<T>(rx: &Receiver<T>, timeout: Duration, label: &str) -> T {
    match rx.recv_timeout(timeout) {
        Ok(value) => value,
        Err(RecvTimeoutError::Timeout) => {
            panic!("{label}: timed out after {timeout:?}");
        }
        Err(RecvTimeoutError::Disconnected) => {
            panic!("{label}: channel disconnected before message arrived");
        }
    }
}

/// Poll `pred` with `std::thread::yield_now` until it returns `true` or
/// `timeout` elapses, panicking with `label` on timeout.
pub fn wait_until(timeout: Duration, label: &str, mut pred: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout;
    while !pred() {
        assert!(
            Instant::now() < deadline,
            "{label}: condition not met within {timeout:?}"
        );
        std::thread::yield_now();
    }
}
