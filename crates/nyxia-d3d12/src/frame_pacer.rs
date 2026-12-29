//! Clock-injected Xbox console frame pacing state machine (`SetFrameIntervalX`,
//! `ScheduleFrameEventX`, `WaitFrameEventX`, and `PresentX` completion tracking).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::fence::FenceEventSignaler;

/// Spin-tail threshold for sub-millisecond deadline waits (`1.5 ms`).
const SPIN_TAIL_US: u64 = 1_500;

/// Monotonic microsecond clock interface injected into [`FramePacer`].
pub trait PacerClock: Send + Sync {
    /// Current monotonic timestamp in microseconds.
    fn now_us(&self) -> u64;

    /// Sleep or advance virtual time by `duration` when a fake clock is injected.
    fn sleep(&self, duration: Duration);

    /// Short busy-wait step used during the sub-millisecond spin tail.
    fn spin_until_us(&self, deadline_us: u64) {
        while self.now_us() < deadline_us {
            std::hint::spin_loop();
        }
    }

    /// Whether [`FramePacer`] should block on a real [`Condvar::wait_timeout`].
    ///
    /// Fake test clocks return `false` so waits advance deterministically via [`Self::sleep`].
    fn uses_real_condvar(&self) -> bool {
        true
    }

    /// Whether [`FramePacer`] may spawn a lazy background thread to deliver
    /// delayed `ScheduleFrameEventX` signals asynchronously.
    fn supports_background_timer(&self) -> bool {
        true
    }
}

/// Default wall-clock [`PacerClock`] backed by [`std::time::Instant`].
#[derive(Debug)]
pub struct StdPacerClock {
    epoch: Instant,
}

impl StdPacerClock {
    /// Create a [`StdPacerClock`] anchored at the current instant.
    #[must_use]
    pub fn new() -> Self {
        Self {
            epoch: Instant::now(),
        }
    }
}

impl Default for StdPacerClock {
    fn default() -> Self {
        Self::new()
    }
}

impl PacerClock for StdPacerClock {
    fn now_us(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_micros()).unwrap_or(u64::MAX)
    }

    fn sleep(&self, duration: Duration) {
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::Pacing);
        std::thread::sleep(duration);
    }
}

fn wait_with_clock<'a, T>(
    clock: &dyn PacerClock,
    cv: &Condvar,
    guard: MutexGuard<'a, T>,
    duration: Duration,
    mutex: &'a Mutex<T>,
) -> (MutexGuard<'a, T>, bool) {
    let _cost = crate::frame_cost::scope(crate::frame_cost::Category::Pacing);
    if clock.uses_real_condvar() {
        let (guard, res) = cv.wait_timeout(guard, duration).unwrap_or_else(|e| {
            let (g, r) = e.into_inner();
            (g, r)
        });
        (guard, res.timed_out())
    } else {
        drop(guard);
        clock.sleep(duration);
        (mutex.lock().unwrap_or_else(|e| e.into_inner()), true)
    }
}

/// Result returned by [`FramePacer::wait_frame_event`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameWaitOutcome {
    /// Monotonically allocated non-zero frame pipeline token.
    pub token: u64,
    /// `true` if `timeout_ms` elapsed before latency backpressure or origin deadline cleared.
    pub timed_out: bool,
    /// Target frame origin timestamp in clock microseconds for this wait.
    pub origin_us: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ScheduledEvent {
    target_us: u64,
    seq: u64,
    handle: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct EventSlotState {
    delay_us: u32,
    last_waited_frame: Option<u64>,
}

struct PacerState {
    period_us: u32,
    max_frame_latency: u32,
    current_frame_index: u64,
    current_origin_us: u64,
    events: HashMap<u32, EventSlotState>,
    issued_frames: u64,
    completed_presents: u64,
    last_completed_token: u64,
    event_seq: u64,
    scheduled: BinaryHeap<Reverse<ScheduledEvent>>,
    shutdown: bool,
}

struct PacerShared {
    clock: Arc<dyn PacerClock>,
    signaler: Option<FenceEventSignaler>,
    state: Mutex<PacerState>,
    cv: Condvar,
    timer_started: AtomicBool,
}

impl PacerShared {
    fn drain_due_events_locked(state: &mut PacerState, now_us: u64) -> Vec<usize> {
        let mut due = Vec::new();
        while let Some(&Reverse(ev)) = state.scheduled.peek() {
            if ev.target_us <= now_us {
                state.scheduled.pop();
                due.push(ev.handle);
            } else {
                break;
            }
        }
        due
    }

    fn signal_handles(&self, handles: Vec<usize>) {
        if let Some(signaler) = &self.signaler {
            for h in handles {
                if h != 0 {
                    signaler(h as *mut c_void);
                }
            }
        }
    }
}

/// Phase-locked Xbox frame pacing controller shared between `DeviceState` and `CommandQueueState`.
pub struct FramePacer {
    shared: Arc<PacerShared>,
    token_counter: AtomicU64,
    timer_thread: Mutex<Option<JoinHandle<()>>>,
}

impl FramePacer {
    /// Construct a [`FramePacer`] using [`StdPacerClock`] and an optional event signaler.
    #[must_use]
    pub fn new(signaler: Option<FenceEventSignaler>) -> Self {
        Self::with_clock(Arc::new(StdPacerClock::new()), signaler)
    }

    /// Construct a [`FramePacer`] with an injected [`PacerClock`] (for deterministic tests).
    #[must_use]
    pub fn with_clock(clock: Arc<dyn PacerClock>, signaler: Option<FenceEventSignaler>) -> Self {
        Self {
            shared: Arc::new(PacerShared {
                clock,
                signaler,
                state: Mutex::new(PacerState {
                    period_us: 0,
                    max_frame_latency: 0,
                    current_frame_index: 0,
                    current_origin_us: 0,
                    events: HashMap::new(),
                    issued_frames: 0,
                    completed_presents: 0,
                    last_completed_token: 0,
                    event_seq: 0,
                    scheduled: BinaryHeap::new(),
                    shutdown: false,
                }),
                cv: Condvar::new(),
                timer_started: AtomicBool::new(false),
            }),
            token_counter: AtomicU64::new(0),
            timer_thread: Mutex::new(None),
        }
    }

    /// Allocate the next monotonically increasing non-zero frame pipeline token.
    pub fn allocate_token(&self) -> u64 {
        loop {
            let next = self
                .token_counter
                .fetch_add(1, Ordering::Relaxed)
                .wrapping_add(1);
            if next != 0 {
                return next;
            }
        }
    }

    /// Configure pacing period and latency backpressure (`SetFrameIntervalX`, slot 78).
    ///
    /// Setting `period_us == 0` disables pacing and wakes any blocked waiters immediately.
    pub fn configure(&self, period_us: u32, max_frame_latency: u32) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        let period_changed = state.period_us != period_us;
        let latency_changed = state.max_frame_latency != max_frame_latency;
        state.period_us = period_us;
        state.max_frame_latency = max_frame_latency;
        if period_us == 0 || period_changed || latency_changed {
            state.current_frame_index = 0;
            state.current_origin_us = 0;
            for ev in state.events.values_mut() {
                ev.last_waited_frame = None;
            }
            state.issued_frames = 0;
            state.completed_presents = 0;
        }
        self.shared.cv.notify_all();
    }

    /// Wake all threads currently blocked in `WaitFrameEventX` and signal the timer thread
    /// to exit cleanly during session shutdown.
    pub fn request_stop(&self) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.shutdown = true;
        self.shared.cv.notify_all();
    }

    /// Return the currently configured `(period_us, max_frame_latency)`.
    #[must_use]
    pub fn config(&self) -> (u32, u32) {
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        (state.period_us, state.max_frame_latency)
    }

    /// Record a completed `PresentX` submission to release `max_frame_latency` backpressure.
    pub fn record_present(&self, token: u64) {
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::PresentPacer);
        let due = {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if token != 0 {
                if state.completed_presents < state.issued_frames {
                    state.completed_presents = state.completed_presents.saturating_add(1);
                }
                if token > state.last_completed_token {
                    state.last_completed_token = token;
                }
            }
            let now = self.shared.clock.now_us();
            let due = PacerShared::drain_due_events_locked(&mut state, now);
            self.shared.cv.notify_all();
            due
        };
        self.shared.signal_handles(due);
    }

    /// Return `(issued_frames, completed_presents, last_completed_token)`.
    #[must_use]
    pub fn progress_snapshot(&self) -> (u64, u64, u64) {
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        (
            state.issued_frames,
            state.completed_presents,
            state.last_completed_token,
        )
    }

    /// Enqueue a delayed frame event (`ScheduleFrameEventX`, slot 79) for `event = 0`.
    pub fn schedule_frame_event(&self, delay_us: u32, handle: usize) {
        self.schedule_frame_event_for(0, delay_us, handle);
    }

    /// Enqueue a delayed frame event (`ScheduleFrameEventX`, slot 79) for the given `event` ID
    /// relative to the current frame origin (or `clock.now_us()` when unanchored).
    pub fn schedule_frame_event_for(&self, event: u32, delay_us: u32, handle: usize) {
        let now = self.shared.clock.now_us();
        let (immediate, need_thread) = {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.events.entry(event).or_default().delay_us = delay_us;
            if handle == 0 {
                return;
            }
            let base = if state.current_origin_us > 0 {
                state.current_origin_us
            } else {
                now
            };
            let target_us = base.saturating_add(u64::from(delay_us));
            if target_us <= now {
                let mut due = PacerShared::drain_due_events_locked(&mut state, now);
                due.push(handle);
                (due, false)
            } else {
                let seq = state.event_seq;
                state.event_seq = state.event_seq.wrapping_add(1);
                state.scheduled.push(Reverse(ScheduledEvent {
                    target_us,
                    seq,
                    handle,
                }));
                let due = PacerShared::drain_due_events_locked(&mut state, now);
                self.shared.cv.notify_all();
                (due, self.shared.clock.supports_background_timer())
            }
        };
        if need_thread {
            self.ensure_timer_thread();
        }
        self.shared.signal_handles(immediate);
    }

    /// Synchronously flush and signal all scheduled frame events due at or before `now_us()`.
    pub fn poll_due_events(&self) -> usize {
        let due = {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            let now = self.shared.clock.now_us();
            PacerShared::drain_due_events_locked(&mut state, now)
        };
        let count = due.len();
        self.shared.signal_handles(due);
        count
    }

    /// Wait for the next frame origin (`WaitFrameEventX`, slot 80) for `event = 0`.
    ///
    /// When `period_us == 0`, this is a non-blocking no-op that only allocates a token.
    pub fn wait_frame_event(&self, timeout_ms: u32) -> FrameWaitOutcome {
        self.wait_frame_event_for(0, timeout_ms, true)
    }

    /// Wait for the next frame origin for `event = 0`, optionally skipping token allocation
    /// when the caller supplied a null output pointer.
    pub fn wait_frame_event_opt_token(
        &self,
        timeout_ms: u32,
        want_token: bool,
    ) -> FrameWaitOutcome {
        self.wait_frame_event_for(0, timeout_ms, want_token)
    }

    /// Wait for the next frame origin for `event` (`WaitFrameEventX`, slot 80).
    ///
    /// - When `timeout_ms == 0` (poll), never sleeps, never blocks, never increments
    ///   `issued_frames`, and never advances the shared frame timeline or `last_waited_frame`;
    ///   drains due scheduled handles and returns immediately with a fresh non-zero token when
    ///   `want_token == true`.
    /// - When `timeout_ms > 0`, phase-locks to `origin(frame) + delay_us(event)` without
    ///   blocking on `max_frame_latency`, advancing `current_frame_index` only when `event` has
    ///   already been satisfied for the current frame.
    pub fn wait_frame_event_for(
        &self,
        event: u32,
        timeout_ms: u32,
        want_token: bool,
    ) -> FrameWaitOutcome {
        let token = if want_token { self.allocate_token() } else { 0 };
        let start_now = self.shared.clock.now_us();
        let timeout_deadline_us = match timeout_ms {
            u32::MAX => u64::MAX,
            ms => start_now.saturating_add(u64::from(ms).saturating_mul(1_000)),
        };

        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        let due_initial = PacerShared::drain_due_events_locked(&mut state, start_now);

        if state.period_us == 0 {
            let timed_out = timeout_ms > 0 && state.shutdown;
            drop(state);
            self.shared.signal_handles(due_initial);
            return FrameWaitOutcome {
                token,
                timed_out,
                origin_us: start_now,
            };
        }

        // Poll path: never sleep, never block, and never mutate shared timeline / counters.
        if timeout_ms == 0 {
            let origin_us = if state.current_origin_us > 0 {
                state.current_origin_us
            } else {
                start_now
            };
            drop(state);
            self.shared.signal_handles(due_initial);
            return FrameWaitOutcome {
                token,
                timed_out: false,
                origin_us,
            };
        }

        // Release the lock briefly to signal any already-due events before waiting.
        if !due_initial.is_empty() {
            drop(state);
            self.shared.signal_handles(due_initial);
            state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.period_us == 0 {
                let now = self.shared.clock.now_us();
                return FrameWaitOutcome {
                    token,
                    timed_out: state.shutdown,
                    origin_us: now,
                };
            }
        }

        // Wait for phase-locked `origin(frame) + delay_us(event)`, re-anchoring on >2-period
        // overruns. Never block on `max_frame_latency` so multi-event frames or loading pauses
        // without `PresentX` cannot deadlock.
        let mut timed_out = false;
        let origin_us = loop {
            if state.shutdown {
                timed_out = true;
                break self.shared.clock.now_us();
            }
            let period = u64::from(state.period_us);
            if period == 0 {
                break self.shared.clock.now_us();
            }
            let now = self.shared.clock.now_us();
            let event_slot = state.events.get(&event).copied().unwrap_or_default();
            let delay_us = u64::from(event_slot.delay_us);

            // Anchor the timeline once before sleeping so a non-zero `delay_us` on the first
            // blocking wait cannot drift `target_us` forward on every loop iteration.
            if state.current_origin_us == 0 {
                state.current_origin_us = now;
                state.current_frame_index = 0;
            }

            let (advances_frame, candidate_frame, candidate_origin, target_us) =
                if event_slot.last_waited_frame == Some(state.current_frame_index) {
                    let next_origin = state.current_origin_us.saturating_add(period);
                    let next_frame = state.current_frame_index.saturating_add(1);
                    (
                        true,
                        next_frame,
                        next_origin,
                        next_origin.saturating_add(delay_us),
                    )
                } else {
                    (
                        false,
                        state.current_frame_index,
                        state.current_origin_us,
                        state.current_origin_us.saturating_add(delay_us),
                    )
                };

            if now >= target_us {
                let max_drift = period.saturating_mul(2);
                let resolved_origin = if advances_frame {
                    let behind = now - target_us;
                    if behind > max_drift {
                        // Re-anchor after a >2-frame stall to prevent catch-up bursts.
                        state.current_origin_us = now;
                        state.current_frame_index = candidate_frame;
                        now
                    } else {
                        state.current_origin_us = candidate_origin;
                        state.current_frame_index = candidate_frame;
                        candidate_origin
                    }
                } else if now > candidate_origin.saturating_add(max_drift) {
                    // Re-anchor when a late-joining event observes a >2-period stall so it never
                    // returns a stale origin timestamp.
                    state.current_origin_us = now;
                    now
                } else {
                    candidate_origin
                };
                state.events.entry(event).or_default().last_waited_frame =
                    Some(state.current_frame_index);
                if want_token {
                    state.issued_frames = state.issued_frames.saturating_add(1);
                }
                break resolved_origin;
            }

            if now >= timeout_deadline_us {
                timed_out = true;
                break state.current_origin_us.max(now);
            }

            let wait_target = target_us.min(timeout_deadline_us);
            let rem = wait_target - now;
            if rem > SPIN_TAIL_US {
                let sleep_us = rem - SPIN_TAIL_US;
                let (ng, _cv_to) = wait_with_clock(
                    self.shared.clock.as_ref(),
                    &self.shared.cv,
                    state,
                    Duration::from_micros(sleep_us),
                    &self.shared.state,
                );
                state = ng;
                if state.shutdown {
                    timed_out = true;
                    break self.shared.clock.now_us();
                }
                continue;
            }
            // Drop the lock across the short spin tail so `PresentX` / `SetFrameIntervalX` /
            // `request_stop` never contend with the spinning thread.
            drop(state);
            self.shared.clock.spin_until_us(wait_target);
            state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        };

        let now_after = self.shared.clock.now_us();
        let due_after = PacerShared::drain_due_events_locked(&mut state, now_after);
        drop(state);
        self.shared.signal_handles(due_after);

        FrameWaitOutcome {
            token,
            timed_out,
            origin_us,
        }
    }

    fn ensure_timer_thread(&self) {
        if self.shared.timer_started.load(Ordering::Acquire) {
            return;
        }
        let mut slot = self.timer_thread.lock().unwrap_or_else(|e| e.into_inner());
        if self.shared.timer_started.load(Ordering::Acquire) {
            return;
        }
        let shared = Arc::clone(&self.shared);
        if let Ok(handle) = std::thread::Builder::new()
            .name("nyxia-frame-pacer".to_string())
            .spawn(move || pacer_timer_loop(shared))
        {
            *slot = Some(handle);
            self.shared.timer_started.store(true, Ordering::Release);
        }
    }
}

fn pacer_timer_loop(shared: Arc<PacerShared>) {
    crate::frame_cost::mark_background_thread();
    loop {
        let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.shutdown {
            break;
        }
        let now = shared.clock.now_us();
        let due = PacerShared::drain_due_events_locked(&mut state, now);
        if !due.is_empty() {
            drop(state);
            shared.signal_handles(due);
            continue;
        }
        let Some(&Reverse(next)) = state.scheduled.peek() else {
            state = shared.cv.wait(state).unwrap_or_else(|e| e.into_inner());
            if state.shutdown {
                break;
            }
            continue;
        };
        let rem = next.target_us.saturating_sub(now);
        if rem > SPIN_TAIL_US {
            let _ = wait_with_clock(
                shared.clock.as_ref(),
                &shared.cv,
                state,
                Duration::from_micros(rem - SPIN_TAIL_US),
                &shared.state,
            );
        } else {
            drop(state);
            shared.clock.spin_until_us(next.target_us);
        }
    }
}

impl Drop for FramePacer {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.shutdown = true;
            self.shared.cv.notify_all();
        }
        if let Some(handle) = self
            .timer_thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakePacerClock {
        now_us: AtomicU64,
    }

    impl FakePacerClock {
        fn new(start_us: u64) -> Arc<Self> {
            Arc::new(Self {
                now_us: AtomicU64::new(start_us),
            })
        }

        fn advance_us(&self, delta: u64) {
            self.now_us.fetch_add(delta, Ordering::AcqRel);
        }

        fn set_time_us(&self, t: u64) {
            self.now_us.store(t, Ordering::Release);
        }
    }

    impl PacerClock for FakePacerClock {
        fn now_us(&self) -> u64 {
            self.now_us.load(Ordering::Acquire)
        }

        fn sleep(&self, duration: Duration) {
            let dur_us = u64::try_from(duration.as_micros()).unwrap_or(u64::MAX);
            self.now_us.fetch_add(dur_us, Ordering::AcqRel);
        }

        fn spin_until_us(&self, deadline_us: u64) {
            self.now_us.fetch_max(deadline_us, Ordering::AcqRel);
        }

        fn uses_real_condvar(&self) -> bool {
            false
        }

        fn supports_background_timer(&self) -> bool {
            false
        }
    }

    #[test]
    fn unconfigured_period_zero_is_non_blocking_noop() {
        let clock = FakePacerClock::new(1_000_000);
        let pacer = FramePacer::with_clock(Arc::clone(&clock) as Arc<dyn PacerClock>, None);
        let out1 = pacer.wait_frame_event(500);
        let out2 = pacer.wait_frame_event(500);
        assert_eq!(out1.token, 1);
        assert_eq!(out2.token, 2);
        assert!(!out1.timed_out);
        assert!(!out2.timed_out);
        // Fake clock must not advance at all.
        assert_eq!(clock.now_us(), 1_000_000);
    }

    #[test]
    fn phase_locked_60hz_and_30hz_deadlines() {
        let clock = FakePacerClock::new(100_000);
        let pacer = FramePacer::with_clock(Arc::clone(&clock) as Arc<dyn PacerClock>, None);
        // 60 Hz = 16_666 us, latency 2.
        pacer.configure(16_666, 2);

        let f0 = pacer.wait_frame_event(100);
        assert!(!f0.timed_out);
        assert_eq!(f0.origin_us, 100_000);
        pacer.record_present(f0.token);

        let f1 = pacer.wait_frame_event(100);
        assert!(!f1.timed_out);
        assert_eq!(f1.origin_us, 116_666);
        assert_eq!(clock.now_us(), 116_666);
        pacer.record_present(f1.token);

        // Work takes 5 ms -> still lands phase-locked at 133_332 us.
        clock.advance_us(5_000);
        let f2 = pacer.wait_frame_event(100);
        assert!(!f2.timed_out);
        assert_eq!(f2.origin_us, 133_332);
        assert_eq!(clock.now_us(), 133_332);
        pacer.record_present(f2.token);

        // Reconfigure to 30 Hz (33_333 us).
        pacer.configure(33_333, 2);
        let g0 = pacer.wait_frame_event(100);
        assert_eq!(g0.origin_us, 133_332);
        pacer.record_present(g0.token);
        let g1 = pacer.wait_frame_event(100);
        assert_eq!(g1.origin_us, 166_665);
        assert_eq!(clock.now_us(), 166_665);
    }

    #[test]
    fn stall_over_two_periods_reanchors_without_catchup_burst() {
        let clock = FakePacerClock::new(100_000);
        let pacer = FramePacer::with_clock(Arc::clone(&clock) as Arc<dyn PacerClock>, None);
        pacer.configure(16_666, 2);

        let f0 = pacer.wait_frame_event(100);
        assert_eq!(f0.origin_us, 100_000);
        pacer.record_present(f0.token);

        // Simulate a 200 ms stall (> 2 * 16.666 ms).
        clock.set_time_us(300_000);
        let f1 = pacer.wait_frame_event(100);
        assert!(!f1.timed_out);
        assert_eq!(f1.origin_us, 300_000);
        pacer.record_present(f1.token);

        // Next frame must wait one full period from the re-anchored origin (NO catch-up burst!).
        let f2 = pacer.wait_frame_event(100);
        assert!(!f2.timed_out);
        assert_eq!(f2.origin_us, 316_666);
        assert_eq!(clock.now_us(), 316_666);
    }

    #[test]
    fn timeout_ms_honored_on_origin_wait_without_latency_deadlock() {
        let clock = FakePacerClock::new(100_000);
        let pacer = FramePacer::with_clock(Arc::clone(&clock) as Arc<dyn PacerClock>, None);
        pacer.configure(33_333, 1);

        let f0 = pacer.wait_frame_event(100);
        assert!(!f0.timed_out);
        assert_eq!(f0.origin_us, 100_000);

        // f0 has NOT presented yet and max_frame_latency == 1: waiting 10 ms times out cleanly
        // at the origin deadline (110_000), NOT deadlocked on latency backpressure.
        let origin_to = pacer.wait_frame_event(10);
        assert!(origin_to.timed_out);
        assert_eq!(clock.now_us(), 110_000);

        // Waiting 25 ms reaches the 133_333 origin cleanly even before f0 presents.
        let f1 = pacer.wait_frame_event(25);
        assert!(!f1.timed_out);
        assert_eq!(f1.origin_us, 133_333);
        assert_eq!(clock.now_us(), 133_333);

        // Completing PresentX records telemetry; untokened PresentX (token == 0) does not.
        pacer.record_present(f0.token);
        pacer.record_present(0);
        let (issued, completed, last_tok) = pacer.progress_snapshot();
        assert_eq!(issued, 2);
        assert_eq!(completed, 1);
        assert_eq!(last_tok, f0.token);

        // Reconfiguring resets counters cleanly.
        pacer.configure(16_666, 2);
        let (issued2, completed2, _) = pacer.progress_snapshot();
        assert_eq!(issued2, 0);
        assert_eq!(completed2, 0);
    }

    #[test]
    fn interleaved_poll_and_blocking_waits_never_deadlock_with_overruns() {
        let clock = FakePacerClock::new(1_000_000);
        let pacer = FramePacer::with_clock(Arc::clone(&clock) as Arc<dyn PacerClock>, None);
        let period: u32 = 33_333;
        pacer.configure(period, 3);
        pacer.schedule_frame_event_for(0, 0, 0);
        pacer.schedule_frame_event_for(2, 0, 0);

        let mut seen_tokens = std::collections::HashSet::new();
        let mut prev_origin = 0u64;
        for frame in 0..25u64 {
            let before_poll = clock.now_us();
            let poll = pacer.wait_frame_event_for(0, 0, true);
            assert!(!poll.timed_out);
            assert_ne!(poll.token, 0);
            assert!(seen_tokens.insert(poll.token));
            // Poll must never sleep or advance the clock.
            assert_eq!(clock.now_us(), before_poll);
            // Poll must never increment issued_frames.
            assert_eq!(pacer.progress_snapshot().0, frame);

            // Inject > 2 * period_us overruns on several frames.
            let is_overrun = matches!(frame, 5 | 10 | 15 | 20);
            if is_overrun {
                clock.advance_us(u64::from(period) * 4);
            }

            let waited = pacer.wait_frame_event_for(2, u32::MAX, true);
            assert!(!waited.timed_out);
            assert_ne!(waited.token, 0);
            assert!(seen_tokens.insert(waited.token));
            assert_eq!(pacer.progress_snapshot().0, frame + 1);

            if frame == 0 {
                assert_eq!(waited.origin_us, 1_000_000);
            } else if is_overrun {
                // Re-anchored to overrun timestamp.
                assert_eq!(waited.origin_us, clock.now_us());
            } else {
                // Single-period cadence (never double-slept or halved FPS).
                assert_eq!(waited.origin_us, prev_origin + u64::from(period));
            }
            prev_origin = waited.origin_us;
            pacer.record_present(poll.token);
        }
        assert_eq!(seen_tokens.len(), 50);
    }

    #[test]
    fn multiple_blocking_waits_without_present_never_deadlock() {
        let clock = FakePacerClock::new(200_000);
        let pacer = FramePacer::with_clock(Arc::clone(&clock) as Arc<dyn PacerClock>, None);
        let period: u32 = 16_666;
        pacer.configure(period, 1);

        let mut expected_origin = 200_000u64;
        for _ in 0..10 {
            let e0 = pacer.wait_frame_event_for(0, 100, true);
            let e2 = pacer.wait_frame_event_for(2, 100, true);
            assert!(!e0.timed_out);
            assert!(!e2.timed_out);
            // Both events in the same frame share the same origin without double-sleeping.
            assert_eq!(e0.origin_us, expected_origin);
            assert_eq!(e2.origin_us, expected_origin);
            assert_eq!(clock.now_us(), expected_origin);
            expected_origin += u64::from(period);
        }
        assert_eq!(pacer.progress_snapshot().1, 0);
    }

    #[test]
    fn request_stop_unblocks_infinite_wait_immediately() {
        let pacer = Arc::new(FramePacer::new(None));
        // Long period so the test would hang for 60s if request_stop failed to wake the waiter.
        pacer.configure(60_000_000, 1);
        let anchor = pacer.wait_frame_event_for(2, 100, true);
        assert!(!anchor.timed_out);

        let pacer_bg = Arc::clone(&pacer);
        let started = Instant::now();
        let handle = std::thread::spawn(move || pacer_bg.wait_frame_event_for(2, u32::MAX, true));

        std::thread::sleep(Duration::from_millis(20));
        pacer.request_stop();

        let outcome = handle.join().expect("waiter thread panicked");
        assert!(outcome.timed_out);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "request_stop took too long: {:?}",
            started.elapsed()
        );

        // Calling wait after stop also returns immediately.
        let after = pacer.wait_frame_event_for(2, u32::MAX, true);
        assert!(after.timed_out);
    }

    #[test]
    fn frame_sink_request_stop_wakes_registered_frame_pacer() {
        let sink = Arc::new(crate::dxgi::FrameSink::new());
        let pacer = Arc::new(FramePacer::new(None));
        pacer.configure(60_000_000, 1);
        let pacer_weak = Arc::downgrade(&pacer);
        let stop_hook: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            if let Some(p) = pacer_weak.upgrade() {
                p.request_stop();
            }
        });
        sink.register_stop_listener(Arc::downgrade(&stop_hook));

        let anchor = pacer.wait_frame_event_for(2, 100, true);
        assert!(!anchor.timed_out);

        let pacer_bg = Arc::clone(&pacer);
        let started = Instant::now();
        let handle = std::thread::spawn(move || pacer_bg.wait_frame_event_for(2, u32::MAX, true));

        std::thread::sleep(Duration::from_millis(20));
        sink.request_stop();

        let outcome = handle.join().expect("waiter thread panicked");
        assert!(outcome.timed_out);
        assert!(started.elapsed() < Duration::from_secs(2));
        drop(stop_hook);
    }

    #[test]
    fn unanchored_nonzero_delay_anchors_once_and_late_joiner_reanchors_after_stall() {
        let clock = FakePacerClock::new(100_000);
        let pacer = FramePacer::with_clock(Arc::clone(&clock) as Arc<dyn PacerClock>, None);
        let period: u32 = 16_666;
        pacer.configure(period, 2);

        // Configure a non-zero delay before any frame origin has been anchored.
        pacer.schedule_frame_event_for(2, 4_000, 0);
        let first = pacer.wait_frame_event_for(2, 100, true);
        assert!(!first.timed_out);
        assert_eq!(first.origin_us, 100_000);
        assert_eq!(clock.now_us(), 104_000);

        // Simulate a > 2 * period stall, then join with a different event ID (event = 0).
        clock.set_time_us(200_000);
        let late = pacer.wait_frame_event_for(0, 100, true);
        assert!(!late.timed_out);
        assert_eq!(late.origin_us, 200_000);

        // Next frame for event = 0 must pace one full period from the re-anchored origin.
        let next = pacer.wait_frame_event_for(0, 100, true);
        assert!(!next.timed_out);
        assert_eq!(next.origin_us, 200_000 + u64::from(period));
        assert_eq!(clock.now_us(), 200_000 + u64::from(period));
    }

    #[test]
    fn schedule_frame_event_signals_at_origin_plus_delay_in_order() {
        let clock = FakePacerClock::new(50_000);
        let signaled: Arc<Mutex<Vec<(usize, u64)>>> = Arc::new(Mutex::new(Vec::new()));
        let sig_c = Arc::clone(&signaled);
        let clk_c = Arc::clone(&clock);
        let signaler: FenceEventSignaler = Arc::new(move |h| {
            sig_c.lock().unwrap().push((h as usize, clk_c.now_us()));
        });
        let pacer =
            FramePacer::with_clock(Arc::clone(&clock) as Arc<dyn PacerClock>, Some(signaler));
        pacer.configure(16_666, 2);

        let f0 = pacer.wait_frame_event(100);
        assert_eq!(f0.origin_us, 50_000);

        // Schedule later event first, earlier event second -> must fire in target order.
        pacer.schedule_frame_event(10_000, 0xBB);
        pacer.schedule_frame_event(4_000, 0xAA);
        assert_eq!(pacer.poll_due_events(), 0);

        clock.set_time_us(53_999);
        assert_eq!(pacer.poll_due_events(), 0);

        clock.set_time_us(54_000);
        assert_eq!(pacer.poll_due_events(), 1);

        clock.set_time_us(60_500);
        assert_eq!(pacer.poll_due_events(), 1);

        let got = signaled.lock().unwrap().clone();
        assert_eq!(got, vec![(0xAA, 54_000), (0xBB, 60_500)]);
    }
}
