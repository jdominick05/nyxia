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
//!   bind replays it; a transient one is retried).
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
            &self.bound_unique,
        ] {
            for c in arr {
                c.store(0, Ordering::Release);
            }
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
    HostCreate,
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

    /// Start timing host pipeline creation for `stage`.
    #[must_use]
    pub fn host_create(stage: PsoStageKind) -> Self {
        Self {
            stage,
            phase: PsoPhase::HostCreate,
            started: Instant::now(),
        }
    }

    /// Stop the timer now (equivalent to dropping it).
    pub fn stop(self) {}
}

impl Drop for PsoPhaseTimer {
    fn drop(&mut self) {
        let us = elapsed_us(self.started);
        match self.phase {
            PsoPhase::Translate => record_shader_translate_us(self.stage, us),
            PsoPhase::HostCreate => record_host_pipeline_create_us(self.stage, us),
        }
    }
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
