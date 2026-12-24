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
//! * `pso_unique_canonical_*`: distinct canonical pipeline templates created. For graphics this is
//!   the number of canonical-registry misses; mesh and compute do not deduplicate yet, so it
//!   currently equals `pso_created_total_*` for those stages.
//! * `pso_materialized_*`: host pipeline objects actually created (a graphics template that is
//!   bound with two topologies materializes twice).
//! * `pso_bound_unique_*`: distinct canonical templates bound at least once.
//! * `pso_demand_compile_*`: host materializations performed on demand at first bind or draw, with
//!   the caller-observed stall (`count`, `us_total`, `us_max`, and a log2 microsecond histogram).
//! * `pso_deferred_create_errors`: deferred host materialization failures latched as command-list
//!   recording errors at bind time.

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
