//! Lock-free, O(1) bounded phase timers for D3D12 startup caches, guest PSO creation, and host
//! queue submission CPU duration.
//!
//! All accumulators store atomic `u64` nanoseconds (converting to microseconds on snapshot) and
//! `fetch_max` high-water marks so sub-microsecond operations accumulate accurately without
//! locking or heap allocation on hot paths.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::pso_lifecycle::PsoStageKind;

/// Plain-data read-only snapshot of one bounded D3D12 phase timer (`count`, cumulative and max us).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12PhaseTimerSnapshot {
    /// Number of recorded samples.
    pub count: u64,
    /// Cumulative elapsed duration in microseconds (converted from nanosecond accumulators).
    pub total_us: u64,
    /// Worst (maximum) single-sample duration in microseconds.
    pub max_us: u64,
}

impl D3d12PhaseTimerSnapshot {
    /// Component-wise delta against `baseline`.
    ///
    /// `count` and `total_us` use saturating subtraction; `max_us` is reported when it strictly
    /// exceeded `baseline.max_us`, or `0` otherwise.
    #[must_use]
    pub const fn saturating_sub(self, baseline: Self) -> Self {
        Self {
            count: self.count.saturating_sub(baseline.count),
            total_us: self.total_us.saturating_sub(baseline.total_us),
            max_us: if self.max_us > baseline.max_us {
                self.max_us
            } else {
                0
            },
        }
    }
}

/// Plain-data read-only snapshot of [`D3d12PhaseTimers`].
///
/// Per-stage arrays are indexed `[graphics, mesh, compute]` matching [`PsoStageKind`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12PhaseTimersSnapshot {
    /// Persistent `.spvcache` disk load duration.
    pub spvcache_load: D3d12PhaseTimerSnapshot,
    /// Vulkan `VkPipelineCache` load and initialization duration.
    pub vk_pipeline_cache_init: D3d12PhaseTimerSnapshot,
    /// Overall guest `Create*PipelineState` wall-clock duration (`count`, cumulative and max us).
    pub guest_pso_create: D3d12PhaseTimerSnapshot,
    /// Per-stage guest `Create*PipelineState` wall-clock duration (`[graphics, mesh, compute]`).
    pub guest_pso_create_by_stage: [D3d12PhaseTimerSnapshot; 3],
    /// Host `CommandQueue` `ExecuteCommandLists` submission CPU duration (`count`, cumulative and
    /// worst/max us), including any driver-side `vkQueueSubmit` backpressure.
    pub queue_submit: D3d12PhaseTimerSnapshot,
}

impl D3d12PhaseTimersSnapshot {
    /// Component-wise delta against `baseline`.
    #[must_use]
    pub const fn saturating_sub(self, baseline: Self) -> Self {
        Self {
            spvcache_load: self.spvcache_load.saturating_sub(baseline.spvcache_load),
            vk_pipeline_cache_init: self
                .vk_pipeline_cache_init
                .saturating_sub(baseline.vk_pipeline_cache_init),
            guest_pso_create: self
                .guest_pso_create
                .saturating_sub(baseline.guest_pso_create),
            guest_pso_create_by_stage: [
                self.guest_pso_create_by_stage[0]
                    .saturating_sub(baseline.guest_pso_create_by_stage[0]),
                self.guest_pso_create_by_stage[1]
                    .saturating_sub(baseline.guest_pso_create_by_stage[1]),
                self.guest_pso_create_by_stage[2]
                    .saturating_sub(baseline.guest_pso_create_by_stage[2]),
            ],
            queue_submit: self.queue_submit.saturating_sub(baseline.queue_submit),
        }
    }
}

#[derive(Debug, Default)]
struct AtomicPhaseTimerNs {
    count: AtomicU64,
    total_ns: AtomicU64,
    max_ns: AtomicU64,
}

impl AtomicPhaseTimerNs {
    const fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            total_ns: AtomicU64::new(0),
            max_ns: AtomicU64::new(0),
        }
    }

    #[inline]
    fn record_ns(&self, ns: u64) {
        self.count.fetch_add(1, Ordering::Relaxed);
        self.total_ns.fetch_add(ns, Ordering::Relaxed);
        self.max_ns.fetch_max(ns, Ordering::Relaxed);
    }

    #[inline]
    fn snapshot(&self) -> D3d12PhaseTimerSnapshot {
        D3d12PhaseTimerSnapshot {
            count: self.count.load(Ordering::Acquire),
            total_us: self.total_ns.load(Ordering::Acquire) / 1_000,
            max_us: self.max_ns.load(Ordering::Acquire) / 1_000,
        }
    }

    #[inline]
    fn reset_max(&self) {
        self.max_ns.store(0, Ordering::Release);
    }

    #[inline]
    fn reset(&self) {
        self.count.store(0, Ordering::Release);
        self.total_ns.store(0, Ordering::Release);
        self.max_ns.store(0, Ordering::Release);
    }
}

/// Lock-free, O(1) bounded phase timers for D3D12 startup caches, guest PSO creation, and host
/// queue submission CPU duration.
#[derive(Debug, Default)]
pub struct D3d12PhaseTimers {
    spvcache_load: AtomicPhaseTimerNs,
    vk_pipeline_cache_init: AtomicPhaseTimerNs,
    guest_pso_create: AtomicPhaseTimerNs,
    guest_pso_create_by_stage: [AtomicPhaseTimerNs; 3],
    queue_submit: AtomicPhaseTimerNs,
}

impl D3d12PhaseTimers {
    /// Construct a zero-initialized D3D12 phase timer set.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            spvcache_load: AtomicPhaseTimerNs::new(),
            vk_pipeline_cache_init: AtomicPhaseTimerNs::new(),
            guest_pso_create: AtomicPhaseTimerNs::new(),
            guest_pso_create_by_stage: [const { AtomicPhaseTimerNs::new() }; 3],
            queue_submit: AtomicPhaseTimerNs::new(),
        }
    }

    /// Record one `.spvcache` disk load duration in nanoseconds.
    #[inline]
    pub fn record_spvcache_load_ns(&self, ns: u64) {
        self.spvcache_load.record_ns(ns);
    }

    /// Record one `VkPipelineCache` load/init duration in nanoseconds.
    #[inline]
    pub fn record_vk_pipeline_cache_init_ns(&self, ns: u64) {
        self.vk_pipeline_cache_init.record_ns(ns);
    }

    /// Record one guest `Create*PipelineState` duration in nanoseconds for `stage`.
    #[inline]
    pub fn record_guest_pso_create_ns(&self, stage: PsoStageKind, ns: u64) {
        self.guest_pso_create.record_ns(ns);
        self.guest_pso_create_by_stage[stage as usize].record_ns(ns);
    }

    /// Record one host `CommandQueue` `ExecuteCommandLists` submission CPU duration in nanoseconds.
    #[inline]
    pub fn record_queue_submit_ns(&self, ns: u64) {
        self.queue_submit.record_ns(ns);
    }

    /// Capture a plain-data read-only snapshot of all phase timers.
    #[must_use]
    pub fn snapshot(&self) -> D3d12PhaseTimersSnapshot {
        D3d12PhaseTimersSnapshot {
            spvcache_load: self.spvcache_load.snapshot(),
            vk_pipeline_cache_init: self.vk_pipeline_cache_init.snapshot(),
            guest_pso_create: self.guest_pso_create.snapshot(),
            guest_pso_create_by_stage: [
                self.guest_pso_create_by_stage[0].snapshot(),
                self.guest_pso_create_by_stage[1].snapshot(),
                self.guest_pso_create_by_stage[2].snapshot(),
            ],
            queue_submit: self.queue_submit.snapshot(),
        }
    }

    /// Begin a new measurement session by clearing high-water `max_us` marks while keeping
    /// cumulative `count`/`total_ns` monotonic, and return the session baseline snapshot (with all
    /// `max_us` fields set to `0`).
    ///
    /// Repeat sessions in the same process therefore report their own session high-water marks via
    /// `after.saturating_sub(baseline)` even when below a prior session's peak.
    #[must_use]
    pub fn begin_session(&self) -> D3d12PhaseTimersSnapshot {
        self.spvcache_load.reset_max();
        self.vk_pipeline_cache_init.reset_max();
        self.guest_pso_create.reset_max();
        for stage in &self.guest_pso_create_by_stage {
            stage.reset_max();
        }
        self.queue_submit.reset_max();
        let mut baseline = self.snapshot();
        baseline.spvcache_load.max_us = 0;
        baseline.vk_pipeline_cache_init.max_us = 0;
        baseline.guest_pso_create.max_us = 0;
        for stage in &mut baseline.guest_pso_create_by_stage {
            stage.max_us = 0;
        }
        baseline.queue_submit.max_us = 0;
        baseline
    }

    /// Reset all phase timers to zero.
    pub fn reset(&self) {
        self.spvcache_load.reset();
        self.vk_pipeline_cache_init.reset();
        self.guest_pso_create.reset();
        for stage in &self.guest_pso_create_by_stage {
            stage.reset();
        }
        self.queue_submit.reset();
    }
}

static D3D12_PHASE_TIMERS: D3d12PhaseTimers = D3d12PhaseTimers::new();

#[inline]
fn duration_to_ns(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

/// Access the process-global [`D3d12PhaseTimers`] accumulators.
#[must_use]
pub fn d3d12_phase_timers() -> &'static D3d12PhaseTimers {
    &D3D12_PHASE_TIMERS
}

/// Snapshot the process-global [`D3d12PhaseTimers`] counters.
#[must_use]
pub fn snapshot_d3d12_phase_timers() -> D3d12PhaseTimersSnapshot {
    D3D12_PHASE_TIMERS.snapshot()
}

/// Begin a new measurement session on the process-global [`D3d12PhaseTimers`] by clearing
/// high-water `max_us` marks and returning the session baseline.
#[must_use]
pub fn begin_d3d12_phase_timers_session() -> D3d12PhaseTimersSnapshot {
    D3D12_PHASE_TIMERS.begin_session()
}

/// Reset the process-global [`D3d12PhaseTimers`] counters to zero.
pub fn reset_d3d12_phase_timers() {
    D3D12_PHASE_TIMERS.reset();
}

/// Record one `.spvcache` load duration (nanoseconds) into the process-global phase timers.
#[inline]
pub fn record_spvcache_load_ns(ns: u64) {
    D3D12_PHASE_TIMERS.record_spvcache_load_ns(ns);
}

/// Record one `VkPipelineCache` init duration (nanoseconds) into the process-global phase timers.
#[inline]
pub fn record_vk_pipeline_cache_init_ns(ns: u64) {
    D3D12_PHASE_TIMERS.record_vk_pipeline_cache_init_ns(ns);
}

/// Record one `VkPipelineCache` init [`Duration`] into the process-global phase timers.
#[inline]
pub fn record_vk_pipeline_cache_init_duration(d: Duration) {
    D3D12_PHASE_TIMERS.record_vk_pipeline_cache_init_ns(duration_to_ns(d));
}

/// Record one guest `Create*PipelineState` duration (nanoseconds) into the process-global phase timers.
#[inline]
pub fn record_guest_pso_create_ns(stage: PsoStageKind, ns: u64) {
    D3D12_PHASE_TIMERS.record_guest_pso_create_ns(stage, ns);
}

/// Record one host `CommandQueue` `ExecuteCommandLists` submission CPU duration (nanoseconds) into
/// the process-global phase timers.
#[inline]
pub fn record_queue_submit_ns(ns: u64) {
    D3D12_PHASE_TIMERS.record_queue_submit_ns(ns);
}

/// RAII wall-clock timer recording guest `Create*PipelineState` duration on drop so every
/// early-return path is accounted for.
#[derive(Debug)]
pub struct GuestPsoCreateTimer {
    stage: PsoStageKind,
    started: Instant,
    _cost: crate::frame_cost::Scope,
}

impl GuestPsoCreateTimer {
    /// Start timing a guest `Create*PipelineState` call for `stage`.
    #[must_use]
    pub fn new(stage: PsoStageKind) -> Self {
        Self {
            stage,
            started: Instant::now(),
            _cost: crate::frame_cost::scope(crate::frame_cost::Category::PsoCreate),
        }
    }
}

impl Drop for GuestPsoCreateTimer {
    fn drop(&mut self) {
        record_guest_pso_create_ns(self.stage, duration_to_ns(self.started.elapsed()));
    }
}
