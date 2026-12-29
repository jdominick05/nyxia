use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::runtime::RuntimeState;

/// Grace window for startup PSO compilation activity before transitioning away from the
/// zero-readback startup progress screen when `frames_presented == 1`.
pub(crate) const STARTUP_PIPELINE_ACTIVITY_WINDOW: Duration = Duration::from_secs(2);

/// Idle grace after the last pipeline creation or in-flight compile before the in-game
/// compilation pill hides.
pub(crate) const COMPILATION_PILL_IDLE_GRACE: Duration = Duration::from_millis(3500);

/// Linear fade-out tail at the end of [`COMPILATION_PILL_IDLE_GRACE`].
pub(crate) const COMPILATION_PILL_FADE_DURATION: Duration = Duration::from_millis(750);

/// Rolling window retained for guest-PSO preparation throughput (`PSOs/s`).
pub(crate) const PIPELINE_RATE_WINDOW: Duration = Duration::from_secs(3);

/// Minimum elapsed time since the last guest `Present` advance before the app triggers a
/// presenter-side native overlay re-present to keep non-interactive overlays (compilation pill,
/// corner toasts, HUD updates) visibly live.
pub(crate) const NATIVE_OVERLAY_REPRESENT_STALL_THRESHOLD: Duration = Duration::from_millis(250);

/// Minimum interval between consecutive presenter-side native overlay re-presents during a guest
/// `Present` stall for non-interactive overlays (bounded to at most 4 Hz).
pub(crate) const NATIVE_OVERLAY_REPRESENT_INTERVAL: Duration = Duration::from_millis(250);

/// Minimum elapsed time since the last guest `Present` advance before interactive `Shift+Tab`
/// overlay edits trigger a presenter-side re-present (keeps paused/stalled menus fluid).
pub(crate) const INTERACTIVE_OVERLAY_REPRESENT_STALL_THRESHOLD: Duration =
    Duration::from_millis(32);

/// Minimum interval between consecutive interactive `Shift+Tab` re-presents when overlay geometry
/// changed during a pause/stall (~60 Hz ceiling).
pub(crate) const INTERACTIVE_OVERLAY_REPRESENT_INTERVAL: Duration = Duration::from_millis(16);

/// Minimum elapsed span required before reporting a rolling `PSOs/s` throughput value,
/// guarding against zero or sub-frame jitter spikes.
const PIPELINE_RATE_MIN_ELAPSED: Duration = Duration::from_millis(100);

/// Compute the compilation pill opacity (`0.0..=1.0`) from the elapsed idle duration since
/// the last pipeline/PSO activity.
///
/// Returns `1.0` while active or before the final [`COMPILATION_PILL_FADE_DURATION`] of
/// [`COMPILATION_PILL_IDLE_GRACE`], then fades linearly from `1.0` to `0.0` across that tail,
/// clamping to `0.0` at or past [`COMPILATION_PILL_IDLE_GRACE`].
#[must_use]
pub(crate) fn compilation_pill_fade_alpha(idle: Duration) -> f32 {
    let fade_start = COMPILATION_PILL_IDLE_GRACE.saturating_sub(COMPILATION_PILL_FADE_DURATION);
    if idle <= fade_start {
        return 1.0;
    }
    if idle >= COMPILATION_PILL_IDLE_GRACE {
        return 0.0;
    }
    let remaining = COMPILATION_PILL_IDLE_GRACE
        .saturating_sub(idle)
        .as_secs_f32();
    let fade_secs = COMPILATION_PILL_FADE_DURATION.as_secs_f32();
    if fade_secs <= 0.0 {
        0.0
    } else {
        (remaining / fade_secs).clamp(0.0, 1.0)
    }
}

/// Compute rolling guest-PSO throughput (`PSOs/s`) from a chronological `(timestamp, total)`
/// sample deque over [`PIPELINE_RATE_WINDOW`].
///
/// Samples older than [`PIPELINE_RATE_WINDOW`] relative to `now` (or timestamped after `now`)
/// are ignored. Returns `None` when no positive progress occurred or when elapsed time is zero
/// or below [`PIPELINE_RATE_MIN_ELAPSED`].
#[must_use]
pub(crate) fn rolling_pso_rate(samples: &VecDeque<(Instant, u64)>, now: Instant) -> Option<f64> {
    let mut first: Option<(Instant, u64)> = None;
    let mut last: Option<(Instant, u64)> = None;
    for &(ts, count) in samples {
        let Some(age) = now.checked_duration_since(ts) else {
            continue;
        };
        if age > PIPELINE_RATE_WINDOW {
            continue;
        }
        if first.is_none() {
            first = Some((ts, count));
        }
        last = Some((ts, count));
    }
    let (first_ts, first_count) = first?;
    let (_last_ts, last_count) = last?;
    let delta = last_count.saturating_sub(first_count);
    if delta == 0 {
        return None;
    }
    let elapsed = now.checked_duration_since(first_ts)?;
    if elapsed < PIPELINE_RATE_MIN_ELAPSED {
        return None;
    }
    let secs = elapsed.as_secs_f64();
    if secs <= 0.0 || !secs.is_finite() {
        return None;
    }
    let rate = delta as f64 / secs;
    (rate.is_finite() && rate > 0.0).then_some(rate)
}

/// Live snapshot rendered by the in-game compilation pill.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CompilationPillState {
    /// Host pipelines created since the current compilation burst began.
    pub created_in_burst: u64,
    /// Total host pipelines created by the session so far.
    pub total_created: u64,
    /// Guest PSOs prepared (translated and validated) since the current burst began.
    ///
    /// Tracked separately from host pipelines: under deferred pipeline creation the host count
    /// stays at 0 until first bind while this one advances.
    pub psos_prepared_in_burst: u64,
    /// Total guest PSOs prepared by this session so far (per-session delta, not the global).
    pub psos_prepared_total: u64,
    /// `true` while compilation is in flight or before the fade-out tail begins; `false` during
    /// the final [`COMPILATION_PILL_FADE_DURATION`] fade-out.
    pub active: bool,
    /// Rolling guest-PSO preparation throughput (`PSOs/s`) over [`PIPELINE_RATE_WINDOW`].
    pub psos_per_sec: Option<f64>,
    /// Opacity factor (`0.0..=1.0`): `1.0` while in flight or before the final
    /// [`COMPILATION_PILL_FADE_DURATION`] of [`COMPILATION_PILL_IDLE_GRACE`], then smoothly fading
    /// to `0.0`.
    pub fade_alpha: f32,
}

/// Tracks shader/PSO creation activity at every frame count.
///
/// Drives two surfaces: the startup progress screen (while the first compilation burst is
/// still advancing) and the in-game compilation pill (`idle -> compiling -> fade-out -> hidden`)
/// for bursts after startup has settled.
#[derive(Debug, Clone)]
pub(crate) struct StartupPipelineTracker {
    last_pipeline_count: u64,
    /// Process-global `pso_created_total` observed at the first poll; later totals are reported
    /// as session deltas so a second launch in the same process never false-triggers.
    pso_baseline: Option<u64>,
    /// Prepared PSOs seen so far this session (delta over `pso_baseline`).
    last_pso_count: u64,
    /// Short rolling window of `(timestamp, psos_prepared_total)` pruned to [`PIPELINE_RATE_WINDOW`].
    pso_samples: VecDeque<(Instant, u64)>,
    last_activity_at: Option<Instant>,
    /// Most recent instant at which guest PSO preparation (`pso_created_total`) advanced.
    ///
    /// Tracked separately from `last_activity_at` so background host prewarm workers advancing
    /// `pipeline_count` cannot hold the full-screen startup modal open past frame 2.
    last_pso_activity_at: Option<Instant>,
    /// Most recent instant at which compilation was observed in flight (or just finished).
    last_in_flight_at: Option<Instant>,
    /// Live count of host pipeline creations and shader translations currently in flight.
    in_flight_compiles: u64,
    /// Highest `frames_presented` count observed so far this session.
    last_frames_presented: u64,
    /// Most recent instant at which `frames_presented` increased.
    ///
    /// Used at `frames_presented >= 2` so only actively advancing frames allow background host
    /// prewarm to hand off to the compilation pill, while a frozen frame during a synchronous
    /// compile retains full startup-screen protection.
    last_frame_advance_at: Option<Instant>,
    frame_one_seen_at: Option<Instant>,
    /// Latched once the startup burst has gone idle after the first presented frame.
    startup_over: bool,
    /// Host pipeline count when the current compilation burst began.
    burst_base_count: u64,
    /// Prepared-PSO count when the current compilation burst began.
    burst_base_pso: u64,
}

impl Default for StartupPipelineTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl StartupPipelineTracker {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            last_pipeline_count: 0,
            pso_baseline: None,
            last_pso_count: 0,
            pso_samples: VecDeque::new(),
            last_activity_at: None,
            last_pso_activity_at: None,
            last_in_flight_at: None,
            in_flight_compiles: 0,
            last_frames_presented: 0,
            last_frame_advance_at: None,
            frame_one_seen_at: None,
            startup_over: false,
            burst_base_count: 0,
            burst_base_pso: 0,
        }
    }

    /// Construct with the process-global prepared-PSO counter already baselined.
    ///
    /// Call this when the session is created so PSOs prepared between guest-thread spawn and the
    /// first frame poll count toward this session instead of being folded into the baseline.
    #[must_use]
    pub(crate) const fn with_pso_baseline(pso_created_global: u64) -> Self {
        let mut tracker = Self::new();
        tracker.pso_baseline = Some(pso_created_global);
        tracker
    }

    fn activity_within(&self, now: Instant, window: Duration) -> bool {
        self.last_activity_at
            .is_some_and(|t| now.saturating_duration_since(t) < window)
    }

    fn pso_activity_within(&self, now: Instant, window: Duration) -> bool {
        self.last_pso_activity_at
            .is_some_and(|t| now.saturating_duration_since(t) < window)
    }

    fn frame_advanced_within(&self, now: Instant, window: Duration) -> bool {
        self.last_frame_advance_at
            .is_some_and(|t| now.saturating_duration_since(t) < window)
    }

    fn last_pill_activity_at(&self) -> Option<Instant> {
        match (self.last_activity_at, self.last_in_flight_at) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    fn pill_activity_within(&self, now: Instant, window: Duration) -> bool {
        self.last_pill_activity_at()
            .is_some_and(|t| now.saturating_duration_since(t) < window)
    }

    fn record_pso_sample(&mut self, pso_count: u64, pso_advanced: bool, now: Instant) {
        while let Some(&(ts, _)) = self.pso_samples.front() {
            if now.saturating_duration_since(ts) > PIPELINE_RATE_WINDOW {
                self.pso_samples.pop_front();
            } else {
                break;
            }
        }
        if !pso_advanced && !(self.pso_samples.is_empty() && self.last_activity_at.is_none()) {
            return;
        }
        if let Some(&mut (last_ts, ref mut last_count)) = self.pso_samples.back_mut() {
            if last_ts == now {
                *last_count = (*last_count).max(pso_count);
                return;
            }
            if *last_count == pso_count {
                return;
            }
        }
        self.pso_samples.push_back((now, pso_count));
    }

    /// Prepared PSOs observed this session (delta over the first-poll global baseline).
    #[must_use]
    pub(crate) const fn psos_prepared(&self) -> u64 {
        self.last_pso_count
    }

    /// Rolling guest-PSO preparation throughput (`PSOs/s`) over [`PIPELINE_RATE_WINDOW`].
    #[must_use]
    pub(crate) fn psos_per_sec(&self, now: Instant) -> Option<f64> {
        rolling_pso_rate(&self.pso_samples, now)
    }

    /// Elapsed duration since the most recent pipeline/PSO activity, or `None` if no activity
    /// has been observed yet this session.
    #[must_use]
    pub(crate) fn idle_for(&self, now: Instant) -> Option<Duration> {
        self.last_activity_at
            .map(|t| now.saturating_duration_since(t))
    }

    /// Elapsed duration since `frames_presented` last increased, or `None` if no guest `Present`
    /// has advanced yet this session.
    #[must_use]
    pub(crate) fn time_since_last_frame_advance(&self, now: Instant) -> Option<Duration> {
        self.last_frame_advance_at
            .map(|t| now.saturating_duration_since(t))
    }

    /// Record `(frames_presented, host pipeline_count, global pso_created_count, in_flight_compiles)`
    /// at every frame count and return `true` while the *startup* compilation burst should keep
    /// the progress screen visible.
    ///
    /// `pso_created_global` is the process-global prepared-PSO counter; the first call seeds its
    /// baseline and only later advancement counts as activity. Combined activity (`last_activity_at`)
    /// is refreshed when either the host pipeline count or the prepared-PSO count advances
    /// (deferred pipelines keep the host count at 0 while PSOs are still being prepared). While
    /// `in_flight_compiles > 0`, the pill stays active at full opacity and burst baselines are
    /// preserved without disturbing `idle_for` (which tracks completed ticks for the startup
    /// screen's slow-shader notice).
    ///
    /// At `frames_presented == 0`, startup stays active until latched off. At
    /// `frames_presented == 1` — or whenever `frames_presented >= 2` has stalled without advancing
    /// within [`STARTUP_PIPELINE_ACTIVITY_WINDOW`] — any recent host/PSO activity, initial grace,
    /// or in-flight compile keeps the startup screen visible so synchronous compiles never flash
    /// a frozen or black frame. Once `frames_presented >= 2` is actively advancing within
    /// [`STARTUP_PIPELINE_ACTIVITY_WINDOW`], only recent guest PSO preparation
    /// (`last_pso_activity_at`) or initial grace keeps the startup screen visible so ongoing
    /// background prewarm hands off to [`Self::compilation_pill`] instead of locking the modal
    /// over the live surface.
    ///
    /// Startup ends (latched) the first time the startup barrier goes idle after the first
    /// presented frame; later bursts are reported through [`Self::compilation_pill`] instead.
    pub(crate) fn update(
        &mut self,
        frames_presented: u64,
        pipeline_count: u64,
        pso_created_global: u64,
        in_flight_compiles: u64,
        now: Instant,
    ) -> bool {
        let baseline = *self.pso_baseline.get_or_insert(pso_created_global);
        let pso_count = pso_created_global.saturating_sub(baseline);
        let host_advanced = pipeline_count > self.last_pipeline_count;
        let pso_advanced = pso_count > self.last_pso_count;
        let was_in_flight = self.in_flight_compiles > 0;
        let is_in_flight = in_flight_compiles > 0;
        self.record_pso_sample(pso_count, pso_advanced, now);
        let burst_active =
            was_in_flight || self.pill_activity_within(now, COMPILATION_PILL_IDLE_GRACE);
        if (host_advanced || pso_advanced || is_in_flight) && !burst_active {
            self.burst_base_count = self.last_pipeline_count;
            self.burst_base_pso = self.last_pso_count;
        }
        if host_advanced {
            self.last_pipeline_count = pipeline_count;
        }
        if pso_advanced {
            self.last_pso_count = pso_count;
            self.last_pso_activity_at = Some(now);
        }
        if host_advanced || pso_advanced {
            self.last_activity_at = Some(now);
        }
        if is_in_flight || was_in_flight {
            self.last_in_flight_at = Some(now);
        }
        self.in_flight_compiles = in_flight_compiles;
        if frames_presented > self.last_frames_presented {
            self.last_frames_presented = frames_presented;
            self.last_frame_advance_at = Some(now);
        }
        if frames_presented == 0 {
            return !self.startup_over;
        }
        if frames_presented >= 1 {
            self.frame_one_seen_at.get_or_insert(now);
        }
        let in_initial_grace = self.last_pipeline_count == 0
            && self.last_pso_count == 0
            && self.frame_one_seen_at.is_some_and(|t| {
                now.saturating_duration_since(t) < STARTUP_PIPELINE_ACTIVITY_WINDOW
            });
        let frames_advancing = frames_presented >= 2
            && self.frame_advanced_within(now, STARTUP_PIPELINE_ACTIVITY_WINDOW);
        let compiling = if frames_advancing {
            let recent_pso = self.pso_activity_within(now, STARTUP_PIPELINE_ACTIVITY_WINDOW);
            recent_pso || in_initial_grace
        } else {
            let recent_activity = self.activity_within(now, STARTUP_PIPELINE_ACTIVITY_WINDOW);
            recent_activity || in_initial_grace || is_in_flight
        };
        if !compiling {
            self.startup_over = true;
        }
        compiling && !self.startup_over
    }

    /// Live in-game pill state, or `None` while idle (before a burst, or once the idle grace
    /// has elapsed with nothing in flight).
    ///
    /// This does not consult the startup latch: the caller suppresses the pill while the startup
    /// screen is visible (see [`compilation_pill_visible`]). That lets a compile burst that is
    /// still advancing after the startup screen hides (first-nonblack capture launches) show the
    /// pill immediately instead of waiting for a 2s idle gap.
    #[must_use]
    pub(crate) fn compilation_pill(&self, now: Instant) -> Option<CompilationPillState> {
        let (active, fade_alpha) = if self.in_flight_compiles > 0 {
            (true, 1.0)
        } else {
            let idle = now.saturating_duration_since(self.last_pill_activity_at()?);
            if idle >= COMPILATION_PILL_IDLE_GRACE {
                return None;
            }
            let fade_start =
                COMPILATION_PILL_IDLE_GRACE.saturating_sub(COMPILATION_PILL_FADE_DURATION);
            (idle <= fade_start, compilation_pill_fade_alpha(idle))
        };
        Some(CompilationPillState {
            created_in_burst: self
                .last_pipeline_count
                .saturating_sub(self.burst_base_count),
            total_created: self.last_pipeline_count,
            psos_prepared_in_burst: self.last_pso_count.saturating_sub(self.burst_base_pso),
            psos_prepared_total: self.last_pso_count,
            active,
            psos_per_sec: self.psos_per_sec(now),
            fade_alpha,
        })
    }
}

/// Return `true` while the startup pipeline/shader-cache progress screen should stay visible.
///
/// - When `capture_first_nonblack` is `true`, stays visible across all-black initial `Present`
///   frames until a non-black frame has been latched by [`nyxia_d3d12::FrameSink`].
/// - Otherwise (zero-readback native startup), stays visible while `frames_presented == 0` or
///   while the startup compilation burst is still advancing, at any frame count. Callers pass
///   [`StartupPipelineTracker::update`], which latches off once startup has settled.
#[must_use]
pub(crate) fn should_show_startup_screen(
    runtime_state: &RuntimeState,
    first_nonblack_seen: bool,
    capture_first_nonblack: bool,
    frames_presented: u64,
    startup_compiling_pipelines: bool,
) -> bool {
    if !matches!(
        runtime_state,
        RuntimeState::Starting | RuntimeState::Running { .. }
    ) {
        return false;
    }
    if capture_first_nonblack {
        !first_nonblack_seen
    } else {
        frames_presented == 0 || startup_compiling_pipelines
    }
}

/// Decide whether the in-game compilation pill is shown.
///
/// Only the pill honours `show_compilation_indicator`; the startup barrier screen is
/// unconditional so disabling the pill can never recreate a blank black startup screen.
#[must_use]
pub(crate) fn compilation_pill_visible(
    show_compilation_indicator: bool,
    startup_screen_visible: bool,
    pill: Option<CompilationPillState>,
) -> bool {
    show_compilation_indicator && !startup_screen_visible && pill.is_some()
}

/// Pure gating decision for whether the game window should trigger a presenter-side
/// `represent_native_overlay()` repaint to keep unified GPU overlays (`Shift+Tab`, compilation
/// pill, corner toasts, or freshly changed HUD state) visibly live while guest `Present` calls
/// are paused or stalled.
///
/// Returns `true` only when:
/// - the window is not closing (`!closing`) and the native swapchain surface is shown
///   (`show_native_surface`);
/// - when `overlay_open` is `true` and guest `Present` has been idle for more than
///   [`INTERACTIVE_OVERLAY_REPRESENT_STALL_THRESHOLD`] (or `None`), fires at
///   [`INTERACTIVE_OVERLAY_REPRESENT_INTERVAL`] (`16 ms`) when `overlay_changed` is `true`, or
///   [`NATIVE_OVERLAY_REPRESENT_INTERVAL`] (`250 ms`) otherwise;
/// - otherwise, when `compilation_pill_visible || toast_active || overlay_changed` and guest
///   `Present` has been stalled for more than [`NATIVE_OVERLAY_REPRESENT_STALL_THRESHOLD`]
///   (`250 ms`, or `None`), fires at [`NATIVE_OVERLAY_REPRESENT_INTERVAL`] (`250 ms`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub(crate) fn should_represent_native_overlay(
    show_native_surface: bool,
    overlay_open: bool,
    compilation_pill_visible: bool,
    toast_active: bool,
    overlay_changed: bool,
    closing: bool,
    frame_stall: Option<Duration>,
    last_represent_at: Option<Instant>,
    now: Instant,
) -> bool {
    if closing || !show_native_surface {
        return false;
    }
    if overlay_open {
        let stalled = frame_stall.is_none_or(|d| d > INTERACTIVE_OVERLAY_REPRESENT_STALL_THRESHOLD);
        if !stalled {
            return false;
        }
        let interval = if overlay_changed {
            INTERACTIVE_OVERLAY_REPRESENT_INTERVAL
        } else {
            NATIVE_OVERLAY_REPRESENT_INTERVAL
        };
        return last_represent_at.is_none_or(|t| now.saturating_duration_since(t) >= interval);
    }
    if !compilation_pill_visible && !toast_active && !overlay_changed {
        return false;
    }
    let stalled = frame_stall.is_none_or(|d| d > NATIVE_OVERLAY_REPRESENT_STALL_THRESHOLD);
    if !stalled {
        return false;
    }
    last_represent_at
        .is_none_or(|t| now.saturating_duration_since(t) >= NATIVE_OVERLAY_REPRESENT_INTERVAL)
}
