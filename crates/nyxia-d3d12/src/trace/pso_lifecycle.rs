//! Lock-free PSO lifecycle telemetry: shader translation vs. host pipeline creation timers,
//! created / unique / materialized / bound counters, and the demand-compile stall histogram.
//!
//! Everything here is always on (independent of `NYXIA_TRACE_D3D12`) and allocation-free so the
//! values reach `--probe-summary-json` without requiring trace stderr output. Counters are split
//! by [`PsoStageKind`] (graphics, mesh, compute) so cold-start cost can be attributed to the
//! stage that actually pays it.
//!
//! # Definitions
//!
//! * `shader_translate_us_*`: wall-clock microseconds spent translating guest shader bytecode to
//!   SPIR-V inside `Create*PipelineState` (including shader-cache hits and failed translations).
//! * `host_pipeline_create_us_*`: wall-clock microseconds spent inside the host Vulkan pipeline
//!   creation call (`create_host_graphics_pipeline`, `create_host_mesh_pipeline`, and the compute
//!   host call), whether it ran eagerly at `Create*` time or on demand at first bind.
//! * `pso_created_total_*`: successful guest `Create*PipelineState` calls that returned a live
//!   (non-`Unavailable`) PSO object. Independent of host materialization.
//! * `pso_unique_canonical_*`: distinct canonical pipeline templates created, i.e. the number of
//!   canonical-registry misses. Graphics, mesh and compute all deduplicate identical translated
//!   PSOs, so this is at most `pso_created_total_*`.
//! * `pso_materialized_*`: host pipeline objects actually created (a graphics template that is
//!   bound with two topologies materializes twice).
//! * `pso_bound_unique_*`: distinct canonical templates bound at least once.
//! * `pso_demand_compile_*`: host materializations performed on demand at first bind or draw, with
//!   the caller-observed stall (`count`, `us_total`, `us_max`, and a log2 microsecond histogram).
//! * `pso_deferred_create_errors`: fresh deferred host materialization failures (demand or
//!   prewarm), counted once by the single-flight leader. A memoized deterministic failure replayed
//!   by a later bind is not counted again. At bind time a Windows-origin list latches the failure as
//!   a recording error (failing `Close`); an Xbox-origin list binds a skipped `Unavailable` PSO
//!   instead and `Close` stays `S_OK`.
//! * `pso_prewarm_*`: background prewarm pool accounting. `enqueued` jobs were accepted into the
//!   bounded queue, `completed` jobs led a host compile, `deduped_or_already_ready` jobs found the
//!   pipeline already materialized (or being compiled by a demand bind) and so coalesced into
//!   one compile, `dropped` jobs were refused because the bounded queue was full (or shut down),
//!   and `failed` jobs hit a host compile error (a deterministic error is memoized so a later demand
//!   bind replays it; a transient one is retried), `throttled_waits` counts dequeue waits due to
//!   memory pressure (including pause at `0`), `effective_limit` is the most recent dynamic
//!   concurrency cap gauge derived from memory headroom, and `cold_compute_mode` is the active
//!   tri-state `NYXIA_PREWARM_COLD_COMPUTE` policy gauge (`0` = auto, `1` = force off, `2` = force on).
//! * `usage_journal_*`: persistent usage-history accounting (counts only, no digests or paths).
//!   `loaded` entries were read from the journal file, `matched_on_create` newly created canonical
//!   templates had a record, `prewarm_enqueued` journal-driven jobs entered the prewarm queue,
//!   `prewarmed_before_bind` journal-prewarmed pipelines were already compiled at their first bind,
//!   `prewarmed_unused` is the live gauge of journal-prewarmed pipelines not (yet) bound, and
//!   `unexpected_demand_compiles` counts demand compiles the non-empty journal did not predict.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use super::milestones::gpu_execution_milestones;

/// Number of log2 microsecond buckets in the demand-compile stall histogram.
///
/// Bucket `i` counts stalls in `[2^i, 2^(i+1))` microseconds (bucket `0` also absorbs `0` and `1`),
/// and the final bucket absorbs everything at or above `2^(N-1)` microseconds (about 8.4 seconds).
pub const PSO_DEMAND_COMPILE_HIST_BUCKETS: usize = 24;

/// Number of compact log4 millisecond buckets in the host-create duration histogram.
///
/// Thresholds:
/// - `0`: `< 1 ms` (`< 1_000 us`)
/// - `1`: `[1, 4) ms`
/// - `2`: `[4, 16) ms`
/// - `3`: `[16, 64) ms`
/// - `4`: `[64, 256) ms`
/// - `5`: `[256, 1024) ms`
/// - `6`: `[1024, 4096) ms`
/// - `7`: `>= 4096 ms`
pub const PSO_HOST_CREATE_HIST_BUCKETS: usize = 8;

/// Process-wide cap on slow-pipeline diagnostic lines emitted via `NYXIA_TRACE_SLOW_PIPELINE_MS`.
pub const PSO_SLOW_PIPELINE_LOG_CAP: u32 = 256;

/// Pipeline family a lifecycle counter is attributed to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PsoStageKind {
    /// Vertex + pixel graphics pipelines.
    Graphics = 0,
    /// Mesh-only (`MS` + `PS`) pipelines.
    Mesh = 1,
    /// Compute pipelines.
    Compute = 2,
}

impl PsoStageKind {
    #[inline]
    const fn idx(self) -> usize {
        self as usize
    }

    /// Static lowercase stage label for diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Graphics => "graphics",
            Self::Mesh => "mesh",
            Self::Compute => "compute",
        }
    }
}

/// Materialization path that led a host pipeline compile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PsoMaterializeKind {
    /// Lazy demand compilation at bind or draw time.
    Demand = 0,
    /// Background prewarm worker compilation.
    Prewarm = 1,
    /// Eager creation inside `Create*PipelineState`.
    Eager = 2,
}

impl PsoMaterializeKind {
    #[inline]
    const fn idx(self) -> usize {
        self as usize
    }

    /// Static lowercase materialization-kind label for diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Demand => "demand",
            Self::Prewarm => "prewarm",
            Self::Eager => "eager",
        }
    }
}

/// Map a host-create duration in microseconds to its compact log4-ms histogram bucket.
#[must_use]
pub const fn pso_host_create_duration_bucket(us: u64) -> usize {
    if us < 1_000 {
        0
    } else if us < 4_000 {
        1
    } else if us < 16_000 {
        2
    } else if us < 64_000 {
        3
    } else if us < 256_000 {
        4
    } else if us < 1_024_000 {
        5
    } else if us < 4_096_000 {
        6
    } else {
        7
    }
}

/// Map a demand-compile stall in microseconds to its histogram bucket.
#[must_use]
pub const fn pso_demand_compile_bucket(us: u64) -> usize {
    let clamped = if us == 0 { 1 } else { us };
    let bits = u64::BITS - clamped.leading_zeros();
    let idx = (bits - 1) as usize;
    if idx >= PSO_DEMAND_COMPILE_HIST_BUCKETS {
        PSO_DEMAND_COMPILE_HIST_BUCKETS - 1
    } else {
        idx
    }
}

/// Approximate the `pct` percentile (for example `0.99`) of a demand-compile histogram as the
/// exclusive upper bound of the bucket containing it, in microseconds.
///
/// Returns `None` for an empty histogram. The final bucket reports `u64::MAX` because it is
/// unbounded above.
#[must_use]
pub fn pso_demand_compile_percentile_upper_us(
    hist: &[u64; PSO_DEMAND_COMPILE_HIST_BUCKETS],
    pct: f64,
) -> Option<u64> {
    let total: u64 = hist.iter().fold(0u64, |a, b| a.saturating_add(*b));
    if total == 0 {
        return None;
    }
    let pct = pct.clamp(0.0, 1.0);
    // Ceiling rank, at least 1.
    let target = ((total as f64) * pct).ceil().max(1.0) as u64;
    let mut seen = 0u64;
    for (i, count) in hist.iter().enumerate() {
        seen = seen.saturating_add(*count);
        if seen >= target {
            return Some(if i + 1 >= PSO_DEMAND_COMPILE_HIST_BUCKETS {
                u64::MAX
            } else {
                1u64 << (i + 1)
            });
        }
    }
    Some(u64::MAX)
}

/// Always-on atomic PSO lifecycle counters (embedded in `GpuExecutionMilestones`).
#[derive(Debug, Default)]
pub struct PsoLifecycleCounters {
    shader_translate_us: [AtomicU64; 3],
    host_pipeline_create_us: [AtomicU64; 3],
    created_total: [AtomicU64; 3],
    unique_canonical: [AtomicU64; 3],
    materialized: [AtomicU64; 3],
    /// Indexed `[kind][stage]`: `[demand, prewarm, eager]` x `[graphics, mesh, compute]`.
    materialized_by_kind: [[AtomicU64; 3]; 3],
    /// Indexed `[kind][stage]`: `[demand, prewarm, eager]` x `[graphics, mesh, compute]`.
    host_create_us_by_kind: [[AtomicU64; 3]; 3],
    host_create_inflight_total: AtomicU64,
    host_create_inflight: [AtomicU64; 3],
    host_create_inflight_peak_total: AtomicU64,
    host_create_inflight_peak: [AtomicU64; 3],
    host_create_overlapping_calls: [AtomicU64; 3],
    host_create_duration_us_max: [AtomicU64; 3],
    host_create_duration_hist: [AtomicU64; PSO_HOST_CREATE_HIST_BUCKETS],
    bound_unique: [AtomicU64; 3],
    demand_compile_count: AtomicU64,
    demand_compile_us_total: AtomicU64,
    demand_compile_us_max: AtomicU64,
    demand_compile_hist: [AtomicU64; PSO_DEMAND_COMPILE_HIST_BUCKETS],
    deferred_create_errors: AtomicU64,
    prewarm_enqueued: AtomicU64,
    prewarm_completed: AtomicU64,
    prewarm_deduped_or_already_ready: AtomicU64,
    prewarm_dropped: AtomicU64,
    prewarm_failed: AtomicU64,
    prewarm_worker_count: AtomicU64,
    prewarm_active_workers_peak: AtomicU64,
    prewarm_worker_busy_us_total: AtomicU64,
    prewarm_queue_depth_peak: AtomicU64,
    prewarm_throttled_waits: AtomicU64,
    prewarm_effective_limit: AtomicU64,
    prewarm_cold_compute_mode: AtomicU64,
    usage_journal_loaded: AtomicU64,
    usage_journal_matched_on_create: AtomicU64,
    usage_journal_prewarm_enqueued: AtomicU64,
    usage_journal_prewarmed_before_bind: AtomicU64,
    usage_journal_prewarmed_unused: AtomicU64,
    usage_journal_unexpected_demand_compiles: AtomicU64,
}

/// Plain-data snapshot of [`PsoLifecycleCounters`]. Per-stage arrays are indexed
/// `[graphics, mesh, compute]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PsoLifecycleSnapshot {
    /// Microseconds spent translating shaders to SPIR-V, per stage.
    pub shader_translate_us: [u64; 3],
    /// Microseconds spent in host pipeline creation, per stage.
    pub host_pipeline_create_us: [u64; 3],
    /// Successful guest `Create*PipelineState` calls, per stage.
    pub created_total: [u64; 3],
    /// Distinct canonical templates created, per stage.
    pub unique_canonical: [u64; 3],
    /// Host pipeline objects created, per stage.
    pub materialized: [u64; 3],
    /// Host pipeline objects created by `[demand, prewarm, eager][graphics, mesh, compute]`.
    pub materialized_by_kind: [[u64; 3]; 3],
    /// Microseconds spent in host pipeline creation by `[demand, prewarm, eager][graphics, mesh, compute]`.
    pub host_create_us_by_kind: [[u64; 3]; 3],
    /// High-water mark of concurrent host pipeline creation calls across all stages.
    pub host_create_inflight_peak_total: u64,
    /// High-water mark of concurrent host pipeline creation calls, per stage.
    pub host_create_inflight_peak: [u64; 3],
    /// Host pipeline creation calls that entered while another same-stage call was in flight.
    pub host_create_overlapping_calls: [u64; 3],
    /// Largest single host pipeline creation call duration in microseconds, per stage.
    pub host_create_duration_us_max: [u64; 3],
    /// Compact log4-ms duration histogram across all host pipeline creation calls.
    pub host_create_duration_hist: [u64; PSO_HOST_CREATE_HIST_BUCKETS],
    /// Distinct canonical templates bound at least once, per stage.
    pub bound_unique: [u64; 3],
    /// Host materializations performed on demand.
    pub demand_compile_count: u64,
    /// Total caller-observed demand-compile stall in microseconds.
    pub demand_compile_us_total: u64,
    /// Largest caller-observed demand-compile stall in microseconds (high-water mark).
    pub demand_compile_us_max: u64,
    /// Log2 microsecond histogram of demand-compile stalls.
    pub demand_compile_hist: [u64; PSO_DEMAND_COMPILE_HIST_BUCKETS],
    /// Deferred host materialization failures latched as recording errors.
    pub deferred_create_errors: u64,
    /// Prewarm jobs accepted into the bounded background queue.
    pub prewarm_enqueued: u64,
    /// Prewarm jobs that led a host pipeline compile.
    pub prewarm_completed: u64,
    /// Prewarm requests that found the pipeline already materialized or in flight.
    pub prewarm_deduped_or_already_ready: u64,
    /// Prewarm requests dropped because the bounded queue was full or shut down.
    pub prewarm_dropped: u64,
    /// Prewarm jobs whose host compile failed.
    pub prewarm_failed: u64,
    /// Configured prewarm worker thread count (gauge).
    pub prewarm_worker_count: u64,
    /// High-water mark of simultaneously executing prewarm workers.
    pub prewarm_active_workers_peak: u64,
    /// Cumulative prewarm worker busy time in microseconds across all workers.
    pub prewarm_worker_busy_us_total: u64,
    /// High-water mark of queued prewarm jobs waiting for a worker.
    pub prewarm_queue_depth_peak: u64,
    /// Times a prewarm worker waited because memory pressure capped concurrency (including pause at 0).
    pub prewarm_throttled_waits: u64,
    /// Most recent dynamic prewarm worker concurrency limit derived from memory headroom (gauge).
    pub prewarm_effective_limit: u64,
    /// Active tri-state `NYXIA_PREWARM_COLD_COMPUTE` policy gauge (`0` = auto, `1` = force off,
    /// `2` = force on).
    pub prewarm_cold_compute_mode: u64,
    /// Usage-journal entries loaded from the persisted file at device attach.
    pub usage_journal_loaded: u64,
    /// Newly created canonical templates the journal had a record for.
    pub usage_journal_matched_on_create: u64,
    /// Journal-driven prewarm jobs accepted into the bounded queue.
    pub usage_journal_prewarm_enqueued: u64,
    /// Journal-prewarmed pipelines that were already compiled when first bound.
    pub usage_journal_prewarmed_before_bind: u64,
    /// Journal-prewarmed pipelines compiled but not (yet) bound this session (live gauge).
    pub usage_journal_prewarmed_unused: u64,
    /// Demand compiles of pipelines the loaded (non-empty) journal did not predict.
    pub usage_journal_unexpected_demand_compiles: u64,
}

const fn sub3(a: [u64; 3], b: [u64; 3]) -> [u64; 3] {
    [
        a[0].saturating_sub(b[0]),
        a[1].saturating_sub(b[1]),
        a[2].saturating_sub(b[2]),
    ]
}

const fn sub3x3(a: [[u64; 3]; 3], b: [[u64; 3]; 3]) -> [[u64; 3]; 3] {
    [sub3(a[0], b[0]), sub3(a[1], b[1]), sub3(a[2], b[2])]
}

const fn sub_host_hist(
    a: [u64; PSO_HOST_CREATE_HIST_BUCKETS],
    b: [u64; PSO_HOST_CREATE_HIST_BUCKETS],
) -> [u64; PSO_HOST_CREATE_HIST_BUCKETS] {
    let mut out = [0u64; PSO_HOST_CREATE_HIST_BUCKETS];
    let mut i = 0;
    while i < PSO_HOST_CREATE_HIST_BUCKETS {
        out[i] = a[i].saturating_sub(b[i]);
        i += 1;
    }
    out
}

const fn sub_hist(
    a: [u64; PSO_DEMAND_COMPILE_HIST_BUCKETS],
    b: [u64; PSO_DEMAND_COMPILE_HIST_BUCKETS],
) -> [u64; PSO_DEMAND_COMPILE_HIST_BUCKETS] {
    let mut out = [0u64; PSO_DEMAND_COMPILE_HIST_BUCKETS];
    let mut i = 0;
    while i < PSO_DEMAND_COMPILE_HIST_BUCKETS {
        out[i] = a[i].saturating_sub(b[i]);
        i += 1;
    }
    out
}

impl PsoLifecycleSnapshot {
    /// Component-wise saturating difference (`self - baseline`).
    ///
    /// `demand_compile_us_max` is a high-water mark, so the delta keeps `self`'s value.
    #[must_use]
    pub const fn saturating_sub(self, baseline: Self) -> Self {
        Self {
            shader_translate_us: sub3(self.shader_translate_us, baseline.shader_translate_us),
            host_pipeline_create_us: sub3(
                self.host_pipeline_create_us,
                baseline.host_pipeline_create_us,
            ),
            created_total: sub3(self.created_total, baseline.created_total),
            unique_canonical: sub3(self.unique_canonical, baseline.unique_canonical),
            materialized: sub3(self.materialized, baseline.materialized),
            materialized_by_kind: sub3x3(self.materialized_by_kind, baseline.materialized_by_kind),
            host_create_us_by_kind: sub3x3(
                self.host_create_us_by_kind,
                baseline.host_create_us_by_kind,
            ),
            // High-water marks keep `self`, matching `demand_compile_us_max`.
            host_create_inflight_peak_total: self.host_create_inflight_peak_total,
            host_create_inflight_peak: self.host_create_inflight_peak,
            host_create_overlapping_calls: sub3(
                self.host_create_overlapping_calls,
                baseline.host_create_overlapping_calls,
            ),
            host_create_duration_us_max: self.host_create_duration_us_max,
            host_create_duration_hist: sub_host_hist(
                self.host_create_duration_hist,
                baseline.host_create_duration_hist,
            ),
            bound_unique: sub3(self.bound_unique, baseline.bound_unique),
            demand_compile_count: self
                .demand_compile_count
                .saturating_sub(baseline.demand_compile_count),
            demand_compile_us_total: self
                .demand_compile_us_total
                .saturating_sub(baseline.demand_compile_us_total),
            demand_compile_us_max: self.demand_compile_us_max,
            demand_compile_hist: sub_hist(self.demand_compile_hist, baseline.demand_compile_hist),
            deferred_create_errors: self
                .deferred_create_errors
                .saturating_sub(baseline.deferred_create_errors),
            prewarm_enqueued: self
                .prewarm_enqueued
                .saturating_sub(baseline.prewarm_enqueued),
            prewarm_completed: self
                .prewarm_completed
                .saturating_sub(baseline.prewarm_completed),
            prewarm_deduped_or_already_ready: self
                .prewarm_deduped_or_already_ready
                .saturating_sub(baseline.prewarm_deduped_or_already_ready),
            prewarm_dropped: self
                .prewarm_dropped
                .saturating_sub(baseline.prewarm_dropped),
            prewarm_failed: self.prewarm_failed.saturating_sub(baseline.prewarm_failed),
            // Gauges and high-water marks keep `self`, matching `demand_compile_us_max`.
            prewarm_worker_count: self.prewarm_worker_count,
            prewarm_active_workers_peak: self.prewarm_active_workers_peak,
            prewarm_worker_busy_us_total: self
                .prewarm_worker_busy_us_total
                .saturating_sub(baseline.prewarm_worker_busy_us_total),
            prewarm_queue_depth_peak: self.prewarm_queue_depth_peak,
            prewarm_throttled_waits: self
                .prewarm_throttled_waits
                .saturating_sub(baseline.prewarm_throttled_waits),
            // Live gauges keep `self`, matching `prewarm_worker_count`.
            prewarm_effective_limit: self.prewarm_effective_limit,
            prewarm_cold_compute_mode: self.prewarm_cold_compute_mode,
            usage_journal_loaded: self
                .usage_journal_loaded
                .saturating_sub(baseline.usage_journal_loaded),
            usage_journal_matched_on_create: self
                .usage_journal_matched_on_create
                .saturating_sub(baseline.usage_journal_matched_on_create),
            usage_journal_prewarm_enqueued: self
                .usage_journal_prewarm_enqueued
                .saturating_sub(baseline.usage_journal_prewarm_enqueued),
            usage_journal_prewarmed_before_bind: self
                .usage_journal_prewarmed_before_bind
                .saturating_sub(baseline.usage_journal_prewarmed_before_bind),
            // Live gauge: the delta keeps the current value like `demand_compile_us_max`.
            usage_journal_prewarmed_unused: self.usage_journal_prewarmed_unused,
            usage_journal_unexpected_demand_compiles: self
                .usage_journal_unexpected_demand_compiles
                .saturating_sub(baseline.usage_journal_unexpected_demand_compiles),
        }
    }
}

fn load3(a: &[AtomicU64; 3]) -> [u64; 3] {
    std::array::from_fn(|i| a[i].load(Ordering::Acquire))
}

fn load3x3(a: &[[AtomicU64; 3]; 3]) -> [[u64; 3]; 3] {
    std::array::from_fn(|i| load3(&a[i]))
}

impl PsoLifecycleCounters {
    /// Construct a zero-initialized counter set.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            shader_translate_us: [const { AtomicU64::new(0) }; 3],
            host_pipeline_create_us: [const { AtomicU64::new(0) }; 3],
            created_total: [const { AtomicU64::new(0) }; 3],
            unique_canonical: [const { AtomicU64::new(0) }; 3],
            materialized: [const { AtomicU64::new(0) }; 3],
            materialized_by_kind: [const { [const { AtomicU64::new(0) }; 3] }; 3],
            host_create_us_by_kind: [const { [const { AtomicU64::new(0) }; 3] }; 3],
            host_create_inflight_total: AtomicU64::new(0),
            host_create_inflight: [const { AtomicU64::new(0) }; 3],
            host_create_inflight_peak_total: AtomicU64::new(0),
            host_create_inflight_peak: [const { AtomicU64::new(0) }; 3],
            host_create_overlapping_calls: [const { AtomicU64::new(0) }; 3],
            host_create_duration_us_max: [const { AtomicU64::new(0) }; 3],
            host_create_duration_hist: [const { AtomicU64::new(0) }; PSO_HOST_CREATE_HIST_BUCKETS],
            bound_unique: [const { AtomicU64::new(0) }; 3],
            demand_compile_count: AtomicU64::new(0),
            demand_compile_us_total: AtomicU64::new(0),
            demand_compile_us_max: AtomicU64::new(0),
            demand_compile_hist: [const { AtomicU64::new(0) }; PSO_DEMAND_COMPILE_HIST_BUCKETS],
            deferred_create_errors: AtomicU64::new(0),
            prewarm_enqueued: AtomicU64::new(0),
            prewarm_completed: AtomicU64::new(0),
            prewarm_deduped_or_already_ready: AtomicU64::new(0),
            prewarm_dropped: AtomicU64::new(0),
            prewarm_failed: AtomicU64::new(0),
            prewarm_worker_count: AtomicU64::new(0),
            prewarm_active_workers_peak: AtomicU64::new(0),
            prewarm_worker_busy_us_total: AtomicU64::new(0),
            prewarm_queue_depth_peak: AtomicU64::new(0),
            prewarm_throttled_waits: AtomicU64::new(0),
            prewarm_effective_limit: AtomicU64::new(0),
            prewarm_cold_compute_mode: AtomicU64::new(0),
            usage_journal_loaded: AtomicU64::new(0),
            usage_journal_matched_on_create: AtomicU64::new(0),
            usage_journal_prewarm_enqueued: AtomicU64::new(0),
            usage_journal_prewarmed_before_bind: AtomicU64::new(0),
            usage_journal_prewarmed_unused: AtomicU64::new(0),
            usage_journal_unexpected_demand_compiles: AtomicU64::new(0),
        }
    }

    /// Add `us` to the shader-translation timer for `stage`.
    pub fn add_shader_translate_us(&self, stage: PsoStageKind, us: u64) {
        self.shader_translate_us[stage.idx()].fetch_add(us, Ordering::Relaxed);
    }

    /// Add `us` to the host-pipeline-creation timer for `stage`.
    pub fn add_host_pipeline_create_us(&self, stage: PsoStageKind, us: u64) {
        self.host_pipeline_create_us[stage.idx()].fetch_add(us, Ordering::Relaxed);
    }

    /// Add `us` to the host-pipeline-creation timer for `stage` and `kind`.
    pub fn add_host_create_us_for_kind(
        &self,
        stage: PsoStageKind,
        kind: PsoMaterializeKind,
        us: u64,
    ) {
        self.host_pipeline_create_us[stage.idx()].fetch_add(us, Ordering::Relaxed);
        self.host_create_us_by_kind[kind.idx()][stage.idx()].fetch_add(us, Ordering::Relaxed);
    }

    /// Count one successful guest `Create*PipelineState` for `stage`.
    pub fn add_created(&self, stage: PsoStageKind) {
        self.created_total[stage.idx()].fetch_add(1, Ordering::Relaxed);
    }

    /// Count one newly created canonical template for `stage`.
    pub fn add_unique_canonical(&self, stage: PsoStageKind) {
        self.unique_canonical[stage.idx()].fetch_add(1, Ordering::Relaxed);
    }

    /// Count one host pipeline object created for `stage`.
    pub fn add_materialized(&self, stage: PsoStageKind) {
        self.materialized[stage.idx()].fetch_add(1, Ordering::Relaxed);
    }

    /// Count one host pipeline object created for `stage` and `kind` (leader only).
    pub fn add_materialized_for_kind(&self, stage: PsoStageKind, kind: PsoMaterializeKind) {
        self.materialized[stage.idx()].fetch_add(1, Ordering::Relaxed);
        self.materialized_by_kind[kind.idx()][stage.idx()].fetch_add(1, Ordering::Relaxed);
    }

    /// Record entry into a real host pipeline creation call.
    ///
    /// Returns `(entry_inflight_total, entry_inflight_stage)`.
    pub fn enter_host_create(&self, stage: PsoStageKind) -> (u64, u64) {
        let prev_total = self
            .host_create_inflight_total
            .fetch_add(1, Ordering::AcqRel);
        let new_total = prev_total.saturating_add(1);
        self.host_create_inflight_peak_total
            .fetch_max(new_total, Ordering::Relaxed);
        let idx = stage.idx();
        let prev_stage = self.host_create_inflight[idx].fetch_add(1, Ordering::AcqRel);
        let new_stage = prev_stage.saturating_add(1);
        self.host_create_inflight_peak[idx].fetch_max(new_stage, Ordering::Relaxed);
        if prev_stage > 0 {
            self.host_create_overlapping_calls[idx].fetch_add(1, Ordering::Relaxed);
        }
        (new_total, new_stage)
    }

    /// Record exit from a real host pipeline creation call of duration `us`.
    pub fn exit_host_create(&self, stage: PsoStageKind, us: u64) {
        let idx = stage.idx();
        self.host_create_inflight[idx].fetch_sub(1, Ordering::AcqRel);
        self.host_create_inflight_total
            .fetch_sub(1, Ordering::AcqRel);
        self.host_create_duration_us_max[idx].fetch_max(us, Ordering::Relaxed);
        self.host_create_duration_hist[pso_host_create_duration_bucket(us)]
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Set the configured prewarm worker count gauge.
    pub fn set_prewarm_worker_count(&self, count: u64) {
        self.prewarm_worker_count.store(count, Ordering::Relaxed);
    }

    /// Record a new active prewarm worker count, updating the peak.
    pub fn observe_prewarm_active_workers(&self, active: u64) {
        self.prewarm_active_workers_peak
            .fetch_max(active, Ordering::Relaxed);
    }

    /// Add `us` of prewarm worker busy time.
    pub fn add_prewarm_worker_busy_us(&self, us: u64) {
        self.prewarm_worker_busy_us_total
            .fetch_add(us, Ordering::Relaxed);
    }

    /// Record a new prewarm queue depth, updating the peak.
    pub fn observe_prewarm_queue_depth(&self, depth: u64) {
        self.prewarm_queue_depth_peak
            .fetch_max(depth, Ordering::Relaxed);
    }

    /// Count one prewarm worker wait caused by memory-pressure throttling.
    pub fn add_prewarm_throttled_wait(&self) {
        self.prewarm_throttled_waits.fetch_add(1, Ordering::Relaxed);
    }

    /// Set the most recent dynamic prewarm worker concurrency limit gauge.
    pub fn set_prewarm_effective_limit(&self, limit: u64) {
        self.prewarm_effective_limit.store(limit, Ordering::Relaxed);
    }

    /// Set the active tri-state `NYXIA_PREWARM_COLD_COMPUTE` policy gauge (`0` = auto,
    /// `1` = force off, `2` = force on).
    pub fn set_prewarm_cold_compute_mode(&self, mode: u64) {
        self.prewarm_cold_compute_mode
            .store(mode, Ordering::Relaxed);
    }

    /// Count the first bind of one canonical template for `stage`.
    pub fn add_bound_unique(&self, stage: PsoStageKind) {
        self.bound_unique[stage.idx()].fetch_add(1, Ordering::Relaxed);
    }

    /// Record one on-demand materialization stall of `us` microseconds.
    pub fn add_demand_compile(&self, us: u64) {
        self.demand_compile_count.fetch_add(1, Ordering::Relaxed);
        self.demand_compile_us_total
            .fetch_add(us, Ordering::Relaxed);
        self.demand_compile_us_max.fetch_max(us, Ordering::Relaxed);
        self.demand_compile_hist[pso_demand_compile_bucket(us)].fetch_add(1, Ordering::Relaxed);
    }

    /// Count one deferred host materialization failure latched at bind time.
    pub fn add_deferred_create_error(&self) {
        self.deferred_create_errors.fetch_add(1, Ordering::Relaxed);
    }

    /// Count one prewarm job accepted into the bounded queue.
    pub fn add_prewarm_enqueued(&self) {
        self.prewarm_enqueued.fetch_add(1, Ordering::Relaxed);
    }

    /// Count one prewarm job that led a host pipeline compile.
    pub fn add_prewarm_completed(&self) {
        self.prewarm_completed.fetch_add(1, Ordering::Relaxed);
    }

    /// Count one prewarm request that found the pipeline already ready or in flight.
    pub fn add_prewarm_deduped_or_already_ready(&self) {
        self.prewarm_deduped_or_already_ready
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Count one prewarm request dropped by the bounded queue.
    pub fn add_prewarm_dropped(&self) {
        self.prewarm_dropped.fetch_add(1, Ordering::Relaxed);
    }

    /// Count one prewarm job whose host compile failed.
    pub fn add_prewarm_failed(&self) {
        self.prewarm_failed.fetch_add(1, Ordering::Relaxed);
    }

    /// Add `n` entries loaded from the persisted usage journal.
    pub fn add_usage_journal_loaded(&self, n: u64) {
        self.usage_journal_loaded.fetch_add(n, Ordering::Relaxed);
    }

    /// Count one newly created canonical template matched by the usage journal.
    pub fn add_usage_journal_matched_on_create(&self) {
        self.usage_journal_matched_on_create
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Count one journal-driven prewarm job accepted into the bounded queue.
    pub fn add_usage_journal_prewarm_enqueued(&self) {
        self.usage_journal_prewarm_enqueued
            .fetch_add(1, Ordering::Relaxed);
    }

    /// A journal-enqueued prewarm job led a compile that no bind has used yet: raise the
    /// prewarmed-but-unused gauge.
    pub fn add_usage_journal_prewarm_compiled(&self) {
        self.usage_journal_prewarmed_unused
            .fetch_add(1, Ordering::Relaxed);
    }

    /// A journal-prewarmed pipeline was bound for the first time: count it as prewarmed before
    /// bind and lower the prewarmed-but-unused gauge.
    pub fn add_usage_journal_prewarmed_before_bind(&self) {
        self.usage_journal_prewarmed_before_bind
            .fetch_add(1, Ordering::Relaxed);
        self.sub_usage_journal_prewarmed_unused();
    }

    /// Take back one speculative [`Self::add_usage_journal_prewarm_compiled`] increment (the
    /// compile turned out to be a repeat, or the pipeline was already bound).
    pub fn add_usage_journal_prewarm_revoked(&self) {
        self.sub_usage_journal_prewarmed_unused();
    }

    /// Saturating decrement of the prewarmed-but-unused gauge.
    fn sub_usage_journal_prewarmed_unused(&self) {
        let mut current = self.usage_journal_prewarmed_unused.load(Ordering::Relaxed);
        while current > 0 {
            match self.usage_journal_prewarmed_unused.compare_exchange_weak(
                current,
                current - 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(seen) => current = seen,
            }
        }
    }

    /// Count one demand compile the loaded journal did not predict.
    pub fn add_usage_journal_unexpected_demand_compile(&self) {
        self.usage_journal_unexpected_demand_compiles
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Capture a plain-data snapshot.
    #[must_use]
    pub fn snapshot(&self) -> PsoLifecycleSnapshot {
        PsoLifecycleSnapshot {
            shader_translate_us: load3(&self.shader_translate_us),
            host_pipeline_create_us: load3(&self.host_pipeline_create_us),
            created_total: load3(&self.created_total),
            unique_canonical: load3(&self.unique_canonical),
            materialized: load3(&self.materialized),
            materialized_by_kind: load3x3(&self.materialized_by_kind),
            host_create_us_by_kind: load3x3(&self.host_create_us_by_kind),
            host_create_inflight_peak_total: self
                .host_create_inflight_peak_total
                .load(Ordering::Acquire),
            host_create_inflight_peak: load3(&self.host_create_inflight_peak),
            host_create_overlapping_calls: load3(&self.host_create_overlapping_calls),
            host_create_duration_us_max: load3(&self.host_create_duration_us_max),
            host_create_duration_hist: std::array::from_fn(|i| {
                self.host_create_duration_hist[i].load(Ordering::Acquire)
            }),
            bound_unique: load3(&self.bound_unique),
            demand_compile_count: self.demand_compile_count.load(Ordering::Acquire),
            demand_compile_us_total: self.demand_compile_us_total.load(Ordering::Acquire),
            demand_compile_us_max: self.demand_compile_us_max.load(Ordering::Acquire),
            demand_compile_hist: std::array::from_fn(|i| {
                self.demand_compile_hist[i].load(Ordering::Acquire)
            }),
            deferred_create_errors: self.deferred_create_errors.load(Ordering::Acquire),
            prewarm_enqueued: self.prewarm_enqueued.load(Ordering::Acquire),
            prewarm_completed: self.prewarm_completed.load(Ordering::Acquire),
            prewarm_deduped_or_already_ready: self
                .prewarm_deduped_or_already_ready
                .load(Ordering::Acquire),
            prewarm_dropped: self.prewarm_dropped.load(Ordering::Acquire),
            prewarm_failed: self.prewarm_failed.load(Ordering::Acquire),
            prewarm_worker_count: self.prewarm_worker_count.load(Ordering::Acquire),
            prewarm_active_workers_peak: self.prewarm_active_workers_peak.load(Ordering::Acquire),
            prewarm_worker_busy_us_total: self.prewarm_worker_busy_us_total.load(Ordering::Acquire),
            prewarm_queue_depth_peak: self.prewarm_queue_depth_peak.load(Ordering::Acquire),
            prewarm_throttled_waits: self.prewarm_throttled_waits.load(Ordering::Acquire),
            prewarm_effective_limit: self.prewarm_effective_limit.load(Ordering::Acquire),
            prewarm_cold_compute_mode: self.prewarm_cold_compute_mode.load(Ordering::Acquire),
            usage_journal_loaded: self.usage_journal_loaded.load(Ordering::Acquire),
            usage_journal_matched_on_create: self
                .usage_journal_matched_on_create
                .load(Ordering::Acquire),
            usage_journal_prewarm_enqueued: self
                .usage_journal_prewarm_enqueued
                .load(Ordering::Acquire),
            usage_journal_prewarmed_before_bind: self
                .usage_journal_prewarmed_before_bind
                .load(Ordering::Acquire),
            usage_journal_prewarmed_unused: self
                .usage_journal_prewarmed_unused
                .load(Ordering::Acquire),
            usage_journal_unexpected_demand_compiles: self
                .usage_journal_unexpected_demand_compiles
                .load(Ordering::Acquire),
        }
    }

    /// Reset every counter to zero.
    pub fn reset(&self) {
        for arr in [
            &self.shader_translate_us,
            &self.host_pipeline_create_us,
            &self.created_total,
            &self.unique_canonical,
            &self.materialized,
            &self.host_create_inflight,
            &self.host_create_inflight_peak,
            &self.host_create_overlapping_calls,
            &self.host_create_duration_us_max,
            &self.bound_unique,
        ] {
            for c in arr {
                c.store(0, Ordering::Release);
            }
        }
        for row in self
            .materialized_by_kind
            .iter()
            .chain(self.host_create_us_by_kind.iter())
        {
            for c in row {
                c.store(0, Ordering::Release);
            }
        }
        self.host_create_inflight_total.store(0, Ordering::Release);
        self.host_create_inflight_peak_total
            .store(0, Ordering::Release);
        for c in &self.host_create_duration_hist {
            c.store(0, Ordering::Release);
        }
        self.demand_compile_count.store(0, Ordering::Release);
        self.demand_compile_us_total.store(0, Ordering::Release);
        self.demand_compile_us_max.store(0, Ordering::Release);
        for c in &self.demand_compile_hist {
            c.store(0, Ordering::Release);
        }
        self.deferred_create_errors.store(0, Ordering::Release);
        self.prewarm_enqueued.store(0, Ordering::Release);
        self.prewarm_completed.store(0, Ordering::Release);
        self.prewarm_deduped_or_already_ready
            .store(0, Ordering::Release);
        self.prewarm_dropped.store(0, Ordering::Release);
        self.prewarm_failed.store(0, Ordering::Release);
        self.prewarm_worker_count.store(0, Ordering::Release);
        self.prewarm_active_workers_peak.store(0, Ordering::Release);
        self.prewarm_worker_busy_us_total
            .store(0, Ordering::Release);
        self.prewarm_queue_depth_peak.store(0, Ordering::Release);
        self.prewarm_throttled_waits.store(0, Ordering::Release);
        self.prewarm_effective_limit.store(0, Ordering::Release);
        self.prewarm_cold_compute_mode.store(0, Ordering::Release);
        for c in [
            &self.usage_journal_loaded,
            &self.usage_journal_matched_on_create,
            &self.usage_journal_prewarm_enqueued,
            &self.usage_journal_prewarmed_before_bind,
            &self.usage_journal_prewarmed_unused,
            &self.usage_journal_unexpected_demand_compiles,
        ] {
            c.store(0, Ordering::Release);
        }
    }
}

#[inline]
fn elapsed_us(t0: Instant) -> u64 {
    u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX)
}

/// Add shader-translation microseconds to the process-global counters.
pub fn record_shader_translate_us(stage: PsoStageKind, us: u64) {
    gpu_execution_milestones()
        .pso
        .add_shader_translate_us(stage, us);
}

/// Add host-pipeline-creation microseconds to the process-global counters.
pub fn record_host_pipeline_create_us(stage: PsoStageKind, us: u64) {
    gpu_execution_milestones()
        .pso
        .add_host_pipeline_create_us(stage, us);
}

/// Add host-pipeline-creation microseconds to both total and per-kind process-global counters.
pub fn record_host_create_us_for_kind(stage: PsoStageKind, kind: PsoMaterializeKind, us: u64) {
    gpu_execution_milestones()
        .pso
        .add_host_create_us_for_kind(stage, kind, us);
}

/// Count one successful guest `Create*PipelineState` on the process-global counters.
pub fn record_pso_created(stage: PsoStageKind) {
    gpu_execution_milestones().pso.add_created(stage);
}

/// Count one newly created canonical template on the process-global counters.
pub fn record_pso_unique_canonical(stage: PsoStageKind) {
    gpu_execution_milestones().pso.add_unique_canonical(stage);
}

/// Count one host pipeline object created on the process-global counters.
pub fn record_pso_materialized(stage: PsoStageKind) {
    gpu_execution_milestones().pso.add_materialized(stage);
}

/// Count one host pipeline object created for `stage` and `kind` on the process-global counters.
pub fn record_pso_materialized_for_kind(stage: PsoStageKind, kind: PsoMaterializeKind) {
    gpu_execution_milestones()
        .pso
        .add_materialized_for_kind(stage, kind);
}

/// Set the configured prewarm worker count gauge on the process-global counters.
pub fn record_pso_prewarm_worker_count(count: u64) {
    gpu_execution_milestones()
        .pso
        .set_prewarm_worker_count(count);
}

/// Update the active prewarm worker peak on the process-global counters.
pub fn record_pso_prewarm_active_workers(active: u64) {
    gpu_execution_milestones()
        .pso
        .observe_prewarm_active_workers(active);
}

/// Add prewarm worker busy microseconds on the process-global counters.
pub fn record_pso_prewarm_worker_busy_us(us: u64) {
    gpu_execution_milestones()
        .pso
        .add_prewarm_worker_busy_us(us);
}

/// Update the prewarm queue depth peak on the process-global counters.
pub fn record_pso_prewarm_queue_depth(depth: u64) {
    gpu_execution_milestones()
        .pso
        .observe_prewarm_queue_depth(depth);
}

/// Count one prewarm worker wait caused by memory-pressure throttling on the process-global counters.
pub fn record_pso_prewarm_throttled_wait() {
    gpu_execution_milestones().pso.add_prewarm_throttled_wait();
}

/// Set the dynamic prewarm worker concurrency limit gauge on the process-global counters.
pub fn record_pso_prewarm_effective_limit(limit: u64) {
    gpu_execution_milestones()
        .pso
        .set_prewarm_effective_limit(limit);
}

/// Set the active tri-state `NYXIA_PREWARM_COLD_COMPUTE` policy gauge on the process-global
/// counters (`0` = auto, `1` = force off, `2` = force on).
pub fn record_pso_prewarm_cold_compute_mode(mode: u64) {
    gpu_execution_milestones()
        .pso
        .set_prewarm_cold_compute_mode(mode);
}

/// Count the first bind of one canonical template on the process-global counters.
pub fn record_pso_bound_unique(stage: PsoStageKind) {
    gpu_execution_milestones().pso.add_bound_unique(stage);
}

/// Record one on-demand materialization stall on the process-global counters.
pub fn record_pso_demand_compile(us: u64) {
    gpu_execution_milestones().pso.add_demand_compile(us);
}

/// Count one deferred materialization failure on the process-global counters.
pub fn record_pso_deferred_create_error() {
    gpu_execution_milestones().pso.add_deferred_create_error();
}

/// Count one prewarm job accepted into the bounded queue on the process-global counters.
pub fn record_pso_prewarm_enqueued() {
    gpu_execution_milestones().pso.add_prewarm_enqueued();
}

/// Count one prewarm job that led a host compile on the process-global counters.
pub fn record_pso_prewarm_completed() {
    gpu_execution_milestones().pso.add_prewarm_completed();
}

/// Count one prewarm request that found the pipeline already ready (or in flight) on the
/// process-global counters.
pub fn record_pso_prewarm_deduped_or_already_ready() {
    gpu_execution_milestones()
        .pso
        .add_prewarm_deduped_or_already_ready();
}

/// Count one prewarm request dropped by the bounded queue on the process-global counters.
pub fn record_pso_prewarm_dropped() {
    gpu_execution_milestones().pso.add_prewarm_dropped();
}

/// Count one failed prewarm compile on the process-global counters.
pub fn record_pso_prewarm_failed() {
    gpu_execution_milestones().pso.add_prewarm_failed();
}

/// Add `n` loaded usage-journal entries on the process-global counters.
pub fn record_usage_journal_loaded(n: u64) {
    gpu_execution_milestones().pso.add_usage_journal_loaded(n);
}

/// Count one newly created canonical template matched by the usage journal.
pub fn record_usage_journal_matched_on_create() {
    gpu_execution_milestones()
        .pso
        .add_usage_journal_matched_on_create();
}

/// Count one journal-driven prewarm job accepted into the bounded queue.
pub fn record_usage_journal_prewarm_enqueued() {
    gpu_execution_milestones()
        .pso
        .add_usage_journal_prewarm_enqueued();
}

/// A journal-enqueued prewarm job led a compile that no bind has used yet.
pub fn record_usage_journal_prewarm_compiled() {
    gpu_execution_milestones()
        .pso
        .add_usage_journal_prewarm_compiled();
}

/// Take back one speculative prewarm-compiled gauge increment.
pub fn record_usage_journal_prewarm_revoked() {
    gpu_execution_milestones()
        .pso
        .add_usage_journal_prewarm_revoked();
}

/// A journal-prewarmed pipeline was bound for the first time.
pub fn record_usage_journal_prewarmed_before_bind() {
    gpu_execution_milestones()
        .pso
        .add_usage_journal_prewarmed_before_bind();
}

/// Count one demand compile the loaded journal did not predict.
pub fn record_usage_journal_unexpected_demand_compile() {
    gpu_execution_milestones()
        .pso
        .add_usage_journal_unexpected_demand_compile();
}

/// Which timer a [`PsoPhaseTimer`] feeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PsoPhase {
    Translate,
    HostCreate(Option<PsoMaterializeKind>),
}

/// RAII wall-clock timer adding its elapsed microseconds to the matching process-global
/// per-stage counter on drop, so every early-return path is measured.
#[derive(Debug)]
pub struct PsoPhaseTimer {
    stage: PsoStageKind,
    phase: PsoPhase,
    started: Instant,
}

impl PsoPhaseTimer {
    /// Start timing shader translation for `stage`.
    #[must_use]
    pub fn translate(stage: PsoStageKind) -> Self {
        Self {
            stage,
            phase: PsoPhase::Translate,
            started: Instant::now(),
        }
    }

    /// Start timing host pipeline creation for `stage` (unsplit total only).
    #[must_use]
    pub fn host_create(stage: PsoStageKind) -> Self {
        Self {
            stage,
            phase: PsoPhase::HostCreate(None),
            started: Instant::now(),
        }
    }

    /// Start timing host pipeline creation for `stage` and `kind` (updates both unsplit total
    /// and per-kind×stage total).
    #[must_use]
    pub fn host_create_for_kind(stage: PsoStageKind, kind: PsoMaterializeKind) -> Self {
        Self {
            stage,
            phase: PsoPhase::HostCreate(Some(kind)),
            started: Instant::now(),
        }
    }

    /// Elapsed microseconds since this timer started.
    #[must_use]
    pub fn elapsed_us(&self) -> u64 {
        elapsed_us(self.started)
    }

    /// Stop the timer now (equivalent to dropping it).
    pub fn stop(self) {}
}

impl Drop for PsoPhaseTimer {
    fn drop(&mut self) {
        let us = elapsed_us(self.started);
        match self.phase {
            PsoPhase::Translate => record_shader_translate_us(self.stage, us),
            PsoPhase::HostCreate(None) => record_host_pipeline_create_us(self.stage, us),
            PsoPhase::HostCreate(Some(kind)) => {
                record_host_create_us_for_kind(self.stage, kind, us);
            }
        }
    }
}

/// RAII concurrency and duration guard wrapping a single real host pipeline creation call.
///
/// Tracks total and per-stage in-flight peaks, same-stage overlapping calls, per-stage max call
/// duration, and the compact log4-ms duration histogram. Decrements in-flight counters on drop so
/// errors and unwinds never leak a count.
#[derive(Debug)]
pub struct HostCreateInflightGuard {
    stage: PsoStageKind,
    started: Instant,
    entry_inflight_total: u64,
    entry_inflight_stage: u64,
}

impl HostCreateInflightGuard {
    /// Enter a real host pipeline creation call for `stage`.
    #[must_use]
    pub fn new(stage: PsoStageKind) -> Self {
        let (entry_inflight_total, entry_inflight_stage) =
            gpu_execution_milestones().pso.enter_host_create(stage);
        Self {
            stage,
            started: Instant::now(),
            entry_inflight_total,
            entry_inflight_stage,
        }
    }

    /// Total in-flight host pipeline creations at the moment this guard entered (including self).
    #[must_use]
    pub const fn entry_inflight_total(&self) -> u64 {
        self.entry_inflight_total
    }

    /// Same-stage in-flight host pipeline creations at entry (including self).
    #[must_use]
    pub const fn entry_inflight_stage(&self) -> u64 {
        self.entry_inflight_stage
    }
}

impl Drop for HostCreateInflightGuard {
    fn drop(&mut self) {
        let us = elapsed_us(self.started);
        gpu_execution_milestones()
            .pso
            .exit_host_create(self.stage, us);
    }
}

/// Parse `NYXIA_TRACE_SLOW_PIPELINE_MS`: a positive integer millisecond threshold.
/// Unset, zero, or unparsable disables slow-pipeline logging (`None`).
#[must_use]
pub fn parse_slow_pipeline_threshold_ms(raw: Option<&str>) -> Option<u64> {
    raw.and_then(|text| text.trim().parse::<u64>().ok())
        .filter(|&ms| ms > 0)
}

/// Cached threshold from `NYXIA_TRACE_SLOW_PIPELINE_MS` (read once per process).
#[must_use]
pub fn slow_pipeline_threshold_ms() -> Option<u64> {
    use std::sync::OnceLock;
    static THRESHOLD_MS: OnceLock<Option<u64>> = OnceLock::new();
    *THRESHOLD_MS.get_or_init(|| {
        parse_slow_pipeline_threshold_ms(
            std::env::var("NYXIA_TRACE_SLOW_PIPELINE_MS")
                .ok()
                .as_deref(),
        )
    })
}

/// Pure single-line, address-free formatter for a slow host pipeline creation diagnostic.
#[must_use]
pub fn format_slow_pipeline_trace(
    stage: PsoStageKind,
    kind: PsoMaterializeKind,
    spirv_words: usize,
    translate_us: u64,
    host_create_us: u64,
    inflight_total: u64,
    inflight_stage: u64,
) -> String {
    format!(
        "[nyxia-d3d12] slow_pipeline stage={} kind={} spirv_words={spirv_words} translate_us={translate_us} host_create_us={host_create_us} inflight_total={inflight_total} inflight_stage={inflight_stage}",
        stage.as_str(),
        kind.as_str(),
    )
}

/// Emit one capped, address-free `slow_pipeline` line to stderr when
/// `NYXIA_TRACE_SLOW_PIPELINE_MS` is configured and `translate_us + host_create_us` meets it.
///
/// The disabled path performs a single `OnceLock` check with zero formatting or allocations.
#[allow(clippy::too_many_arguments)]
pub fn trace_slow_pipeline_if_enabled(
    stage: PsoStageKind,
    kind: PsoMaterializeKind,
    spirv_words: usize,
    translate_us: u64,
    host_create_us: u64,
    inflight_total: u64,
    inflight_stage: u64,
) {
    let Some(threshold_ms) = slow_pipeline_threshold_ms() else {
        return;
    };
    let threshold_us = threshold_ms.saturating_mul(1_000);
    if translate_us.saturating_add(host_create_us) < threshold_us {
        return;
    }
    static EMITTED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let mut prev = EMITTED.load(Ordering::Relaxed);
    loop {
        if prev >= PSO_SLOW_PIPELINE_LOG_CAP {
            return;
        }
        match EMITTED.compare_exchange_weak(prev, prev + 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(cur) => prev = cur,
        }
    }
    eprintln!(
        "{}",
        format_slow_pipeline_trace(
            stage,
            kind,
            spirv_words,
            translate_us,
            host_create_us,
            inflight_total,
            inflight_stage,
        )
    );
}

/// Process-wide lock-free telemetry for the `#934` DXIL VA->BDA translation pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DxilVaPassMetricsSnapshot {
    /// Number of DXIL compute modules emitted with the shared `DontInline` VA->BDA helper.
    pub modules_translated: u64,
    /// Cumulative SPIR-V words added by the VA->BDA pass across translated modules.
    pub total_word_delta: u64,
    /// Maximum SPIR-V word delta observed for any single translated module.
    pub max_word_delta: u64,
    /// Cumulative microseconds spent emitting the DXIL VA->BDA pass.
    pub total_compile_us: u64,
    /// Maximum single-module compile time in microseconds.
    pub max_compile_us: u64,
}

static DXIL_VA_PASS_MODULES: AtomicU64 = AtomicU64::new(0);
static DXIL_VA_PASS_WORDS_TOTAL: AtomicU64 = AtomicU64::new(0);
static DXIL_VA_PASS_WORDS_MAX: AtomicU64 = AtomicU64::new(0);
static DXIL_VA_PASS_COMPILE_US_TOTAL: AtomicU64 = AtomicU64::new(0);
static DXIL_VA_PASS_COMPILE_US_MAX: AtomicU64 = AtomicU64::new(0);

/// Record one DXIL compute module translated with the `#934` VA->BDA helper.
pub fn record_dxil_va_pass_metrics(word_delta: u64, compile_us: u64) {
    DXIL_VA_PASS_MODULES.fetch_add(1, Ordering::Relaxed);
    DXIL_VA_PASS_WORDS_TOTAL.fetch_add(word_delta, Ordering::Relaxed);
    DXIL_VA_PASS_WORDS_MAX.fetch_max(word_delta, Ordering::Relaxed);
    DXIL_VA_PASS_COMPILE_US_TOTAL.fetch_add(compile_us, Ordering::Relaxed);
    DXIL_VA_PASS_COMPILE_US_MAX.fetch_max(compile_us, Ordering::Relaxed);
}

/// Snapshot the process-wide `#934` DXIL VA->BDA pass metrics.
#[must_use]
pub fn snapshot_dxil_va_pass_metrics() -> DxilVaPassMetricsSnapshot {
    DxilVaPassMetricsSnapshot {
        modules_translated: DXIL_VA_PASS_MODULES.load(Ordering::Relaxed),
        total_word_delta: DXIL_VA_PASS_WORDS_TOTAL.load(Ordering::Relaxed),
        max_word_delta: DXIL_VA_PASS_WORDS_MAX.load(Ordering::Relaxed),
        total_compile_us: DXIL_VA_PASS_COMPILE_US_TOTAL.load(Ordering::Relaxed),
        max_compile_us: DXIL_VA_PASS_COMPILE_US_MAX.load(Ordering::Relaxed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_create_duration_bucket_thresholds() {
        assert_eq!(pso_host_create_duration_bucket(0), 0);
        assert_eq!(pso_host_create_duration_bucket(999), 0);
        assert_eq!(pso_host_create_duration_bucket(1_000), 1);
        assert_eq!(pso_host_create_duration_bucket(3_999), 1);
        assert_eq!(pso_host_create_duration_bucket(4_000), 2);
        assert_eq!(pso_host_create_duration_bucket(16_000), 3);
        assert_eq!(pso_host_create_duration_bucket(64_000), 4);
        assert_eq!(pso_host_create_duration_bucket(256_000), 5);
        assert_eq!(pso_host_create_duration_bucket(1_024_000), 6);
        assert_eq!(pso_host_create_duration_bucket(4_096_000), 7);
        assert_eq!(pso_host_create_duration_bucket(u64::MAX), 7);
    }

    #[test]
    fn slow_pipeline_parser_and_formatter_are_address_free() {
        assert_eq!(parse_slow_pipeline_threshold_ms(None), None);
        assert_eq!(parse_slow_pipeline_threshold_ms(Some("")), None);
        assert_eq!(parse_slow_pipeline_threshold_ms(Some("0")), None);
        assert_eq!(parse_slow_pipeline_threshold_ms(Some("abc")), None);
        assert_eq!(parse_slow_pipeline_threshold_ms(Some("-5")), None);
        assert_eq!(parse_slow_pipeline_threshold_ms(Some(" 25 ")), Some(25));
        assert_eq!(parse_slow_pipeline_threshold_ms(Some("1")), Some(1));

        let line = format_slow_pipeline_trace(
            PsoStageKind::Compute,
            PsoMaterializeKind::Prewarm,
            1234,
            500,
            25_000,
            3,
            2,
        );
        assert_eq!(
            line,
            "[nyxia-d3d12] slow_pipeline stage=compute kind=prewarm spirv_words=1234 translate_us=500 host_create_us=25000 inflight_total=3 inflight_stage=2"
        );
        assert!(!line.contains("0x"));
        assert!(!line.contains('\\'));
        assert!(!line.contains('/'));
    }

    #[test]
    fn inflight_kind_and_pool_counters_snapshot_saturating_sub_and_reset() {
        let c = PsoLifecycleCounters::new();
        let baseline = c.snapshot();

        c.add_materialized_for_kind(PsoStageKind::Compute, PsoMaterializeKind::Demand);
        c.add_host_create_us_for_kind(PsoStageKind::Compute, PsoMaterializeKind::Demand, 1_500);
        c.add_materialized_for_kind(PsoStageKind::Mesh, PsoMaterializeKind::Prewarm);
        c.add_host_create_us_for_kind(PsoStageKind::Mesh, PsoMaterializeKind::Prewarm, 5_000);
        c.add_materialized_for_kind(PsoStageKind::Graphics, PsoMaterializeKind::Eager);
        c.add_host_create_us_for_kind(PsoStageKind::Graphics, PsoMaterializeKind::Eager, 200);

        let (t1, s1) = c.enter_host_create(PsoStageKind::Compute);
        assert_eq!((t1, s1), (1, 1));
        let (t2, s2) = c.enter_host_create(PsoStageKind::Compute);
        assert_eq!((t2, s2), (2, 2));
        let (t3, s3) = c.enter_host_create(PsoStageKind::Graphics);
        assert_eq!((t3, s3), (3, 1));
        c.exit_host_create(PsoStageKind::Graphics, 200);
        c.exit_host_create(PsoStageKind::Compute, 1_500);
        c.exit_host_create(PsoStageKind::Compute, 20_000);

        c.set_prewarm_worker_count(8);
        c.observe_prewarm_active_workers(3);
        c.observe_prewarm_active_workers(2);
        c.add_prewarm_worker_busy_us(4_200);
        c.observe_prewarm_queue_depth(9);
        c.add_prewarm_throttled_wait();
        c.add_prewarm_throttled_wait();
        c.set_prewarm_effective_limit(2);
        c.set_prewarm_cold_compute_mode(u64::from(crate::pipeline_prewarm::COLD_COMPUTE_AUTO));
        assert_eq!(
            c.snapshot().prewarm_cold_compute_mode,
            u64::from(crate::pipeline_prewarm::COLD_COMPUTE_AUTO)
        );
        c.set_prewarm_cold_compute_mode(u64::from(crate::pipeline_prewarm::COLD_COMPUTE_FORCE_OFF));
        assert_eq!(
            c.snapshot().prewarm_cold_compute_mode,
            u64::from(crate::pipeline_prewarm::COLD_COMPUTE_FORCE_OFF)
        );
        c.set_prewarm_cold_compute_mode(u64::from(crate::pipeline_prewarm::COLD_COMPUTE_FORCE_ON));

        let snap = c.snapshot();
        assert_eq!(snap.materialized, [1, 1, 1]);
        assert_eq!(snap.materialized_by_kind[0], [0, 0, 1]);
        assert_eq!(snap.materialized_by_kind[1], [0, 1, 0]);
        assert_eq!(snap.materialized_by_kind[2], [1, 0, 0]);
        assert_eq!(snap.host_pipeline_create_us, [200, 5_000, 1_500]);
        assert_eq!(snap.host_create_us_by_kind[0], [0, 0, 1_500]);
        assert_eq!(snap.host_create_us_by_kind[1], [0, 5_000, 0]);
        assert_eq!(snap.host_create_us_by_kind[2], [200, 0, 0]);
        assert_eq!(snap.host_create_inflight_peak_total, 3);
        assert_eq!(snap.host_create_inflight_peak, [1, 0, 2]);
        assert_eq!(snap.host_create_overlapping_calls, [0, 0, 1]);
        assert_eq!(snap.host_create_duration_us_max, [200, 0, 20_000]);
        assert_eq!(snap.host_create_duration_hist[0], 1);
        assert_eq!(snap.host_create_duration_hist[1], 1);
        assert_eq!(snap.host_create_duration_hist[3], 1);
        assert_eq!(snap.prewarm_worker_count, 8);
        assert_eq!(snap.prewarm_active_workers_peak, 3);
        assert_eq!(snap.prewarm_worker_busy_us_total, 4_200);
        assert_eq!(snap.prewarm_queue_depth_peak, 9);
        assert_eq!(snap.prewarm_throttled_waits, 2);
        assert_eq!(snap.prewarm_effective_limit, 2);
        assert_eq!(snap.prewarm_cold_compute_mode, 2);

        // Delta subtracts monotonic totals and keeps high-water marks/gauges.
        let delta = snap.saturating_sub(snap);
        assert_eq!(delta.materialized_by_kind, [[0; 3]; 3]);
        assert_eq!(delta.host_create_us_by_kind, [[0; 3]; 3]);
        assert_eq!(delta.host_create_overlapping_calls, [0; 3]);
        assert_eq!(
            delta.host_create_duration_hist,
            [0; PSO_HOST_CREATE_HIST_BUCKETS]
        );
        assert_eq!(delta.prewarm_worker_busy_us_total, 0);
        assert_eq!(delta.host_create_inflight_peak_total, 3);
        assert_eq!(delta.host_create_inflight_peak, [1, 0, 2]);
        assert_eq!(delta.host_create_duration_us_max, [200, 0, 20_000]);
        assert_eq!(delta.prewarm_worker_count, 8);
        assert_eq!(delta.prewarm_active_workers_peak, 3);
        assert_eq!(delta.prewarm_queue_depth_peak, 9);
        assert_eq!(delta.prewarm_throttled_waits, 0);
        assert_eq!(delta.prewarm_effective_limit, 2);
        assert_eq!(delta.prewarm_cold_compute_mode, 2);
        assert_eq!(snap.saturating_sub(baseline), snap);

        c.reset();
        assert_eq!(c.snapshot(), PsoLifecycleSnapshot::default());
    }
}
