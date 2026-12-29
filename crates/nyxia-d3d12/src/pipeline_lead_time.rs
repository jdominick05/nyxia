//! Creation-to-first-bind PSO lead-time and compilation lifecycle telemetry (#1099).
//!
//! Tracks exact wall-clock and stall-adjusted lead time between canonical PSO creation
//! (`Create*PipelineState`) and its first bind (`SetPipelineState`), distinguishing
//! already-ready prewarm hits (`blocked_guest = false`) from compiles or waits on in-flight
//! compilations (`blocked_guest = true`).
//!
//! # Exact non-overlapping demand stall clock
//!
//! [`DemandStallClock`] integrates the **union** of intervals during which at least one guest
//! thread is blocked waiting on synchronous demand compilation. Overlapping waits across
//! multiple guest threads are counted only once, guaranteeing
//! `stall_adjusted_lead_us <= wall_lead_us` and avoiding underflow.
//!
//! # Privacy
//!
//! All trace lines and snapshot records carry only a 16-hex-char content digest prefix,
//! stage/kind enum tokens, sequence numbers, byte/word counts, and microsecond durations —
//! never paths, pointers, title names, or shader bytecode.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

/// Default raw stage bytecode threshold (32 KiB) classifying a PSO as heavy.
pub const DEFAULT_HEAVY_BYTECODE_BYTES: u64 = 32_768;
/// Default cap on opt-in `NYXIA_TRACE_PSO_LEAD_TIME=1` stderr lines per tracker.
pub const DEFAULT_TRACE_PSO_LEAD_TIME_CAP: u64 = 2048;
/// Threshold (1 second in microseconds) classifying a demand compile as slow.
pub const SLOW_DEMAND_COMPILE_US: u64 = 1_000_000;
/// Maximum number of entries retained in `top_slow_first_binds`.
pub const TOP_SLOW_FIRST_BINDS_CAP: usize = 32;
/// Maximum raw lead-time samples retained per histogram/percentile bucket list.
const MAX_LEAD_SAMPLES: usize = 65_536;

/// Parse an optional truthy environment flag (`1`, `true`, `yes`, `on`, ASCII case-insensitive).
fn parse_truthy_env(raw: Option<&str>) -> bool {
    raw.is_some_and(|text| {
        matches!(
            text.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Parse `NYXIA_PREWARM_HEAVY_BYTECODE_BYTES` (default [`DEFAULT_HEAVY_BYTECODE_BYTES`]).
#[must_use]
pub fn parse_heavy_bytecode_bytes(raw: Option<&str>) -> u64 {
    raw.and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_HEAVY_BYTECODE_BYTES)
}

/// Parse `NYXIA_TRACE_PSO_LEAD_TIME_CAP` (default [`DEFAULT_TRACE_PSO_LEAD_TIME_CAP`]).
#[must_use]
pub fn parse_trace_lead_time_cap(raw: Option<&str>) -> u64 {
    raw.and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_TRACE_PSO_LEAD_TIME_CAP)
}

/// Parse `NYXIA_TRACE_PSO_LEAD_TIME_MIN_COMPILE_MS` into microseconds (default `0`).
#[must_use]
pub fn parse_trace_min_compile_us(raw: Option<&str>) -> u64 {
    raw.and_then(|s| s.trim().parse::<u64>().ok())
        .map_or(0, |ms| ms.saturating_mul(1000))
}

/// Configuration for [`PsoLeadTimeTracker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PsoLeadTimeConfig {
    /// Raw stage bytecode byte threshold classifying a PSO as heavy.
    pub heavy_bytecode_threshold_bytes: u64,
    /// Emit `[nyxia-pso-lead]` lines to stderr on first bind.
    pub trace_enabled: bool,
    /// Maximum number of stderr lines emitted by this tracker.
    pub trace_cap: u64,
    /// Minimum `translate_us + driver_compile_us` required to emit a trace line.
    pub trace_min_compile_us: u64,
}

impl Default for PsoLeadTimeConfig {
    fn default() -> Self {
        Self {
            heavy_bytecode_threshold_bytes: DEFAULT_HEAVY_BYTECODE_BYTES,
            trace_enabled: false,
            trace_cap: DEFAULT_TRACE_PSO_LEAD_TIME_CAP,
            trace_min_compile_us: 0,
        }
    }
}

impl PsoLeadTimeConfig {
    /// Read configuration from environment variables (`NYXIA_PREWARM_HEAVY_BYTECODE_BYTES`,
    /// `NYXIA_TRACE_PSO_LEAD_TIME`, `NYXIA_TRACE_PSO_LEAD_TIME_CAP`,
    /// `NYXIA_TRACE_PSO_LEAD_TIME_MIN_COMPILE_MS`).
    #[must_use]
    pub fn from_env() -> Self {
        Self {
            heavy_bytecode_threshold_bytes: parse_heavy_bytecode_bytes(
                std::env::var("NYXIA_PREWARM_HEAVY_BYTECODE_BYTES")
                    .ok()
                    .as_deref(),
            ),
            trace_enabled: parse_truthy_env(
                std::env::var("NYXIA_TRACE_PSO_LEAD_TIME").ok().as_deref(),
            ),
            trace_cap: parse_trace_lead_time_cap(
                std::env::var("NYXIA_TRACE_PSO_LEAD_TIME_CAP")
                    .ok()
                    .as_deref(),
            ),
            trace_min_compile_us: parse_trace_min_compile_us(
                std::env::var("NYXIA_TRACE_PSO_LEAD_TIME_MIN_COMPILE_MS")
                    .ok()
                    .as_deref(),
            ),
        }
    }
}

/// Pipeline stage family for lead-time telemetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LeadTimeStage {
    Graphics = 0,
    Mesh = 1,
    Compute = 2,
}

impl LeadTimeStage {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Graphics => "graphics",
            Self::Mesh => "mesh",
            Self::Compute => "compute",
        }
    }
}

/// Materialization kind that produced the host pipeline for a template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LeadTimeMaterializeKind {
    Demand = 0,
    Prewarm = 1,
    Eager = 2,
}

impl LeadTimeMaterializeKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Demand => "demand",
            Self::Prewarm => "prewarm",
            Self::Eager => "eager",
        }
    }

    #[inline]
    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Prewarm,
            2 => Self::Eager,
            _ => Self::Demand,
        }
    }
}

/// Per-stage counter triple (`graphics`, `mesh`, `compute`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageCounts {
    pub graphics: u64,
    pub mesh: u64,
    pub compute: u64,
}

impl StageCounts {
    fn add_stage(&mut self, stage: LeadTimeStage) {
        match stage {
            LeadTimeStage::Graphics => self.graphics = self.graphics.saturating_add(1),
            LeadTimeStage::Mesh => self.mesh = self.mesh.saturating_add(1),
            LeadTimeStage::Compute => self.compute = self.compute.saturating_add(1),
        }
    }

    fn merge_from(&mut self, other: Self) {
        self.graphics = self.graphics.saturating_add(other.graphics);
        self.mesh = self.mesh.saturating_add(other.mesh);
        self.compute = self.compute.saturating_add(other.compute);
    }
}

/// Percentile summary in milliseconds for lead-time distributions.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LeadTimePercentilesMs {
    pub count: u64,
    pub min: f64,
    pub p50: f64,
    pub p95: f64,
    pub max: f64,
}

impl LeadTimePercentilesMs {
    /// Compute percentiles from raw microsecond samples (sorted in place).
    #[must_use]
    pub fn from_samples_us(samples: &mut [u64]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        samples.sort_unstable();
        let len = samples.len();
        let pick = |pct: f64| -> f64 {
            let idx = (((len - 1) as f64) * pct).round() as usize;
            samples[idx.min(len - 1)] as f64 / 1000.0
        };
        Self {
            count: len as u64,
            min: samples[0] as f64 / 1000.0,
            p50: pick(0.50),
            p95: pick(0.95),
            max: samples[len - 1] as f64 / 1000.0,
        }
    }
}

/// Snapshot of `HeavyCompileGate` state and counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeavyGateSnapshot {
    pub heavy_bytecode_threshold_bytes: u64,
    pub heavy_max_inflight: usize,
    pub reserved_peak_bytes: u64,
    pub speculative_memory_deferrals: u64,
    pub speculative_heavy_deferrals: u64,
    pub speculative_demand_yields: u64,
    pub demand_heavy_compiles: u64,
    pub journal_cold_miss_fallbacks: u64,
    pub warm_journal_heavy_parallel_hits: u64,
}

impl HeavyGateSnapshot {
    fn merge_from(&mut self, other: Self) {
        if self.heavy_bytecode_threshold_bytes == 0 {
            self.heavy_bytecode_threshold_bytes = other.heavy_bytecode_threshold_bytes;
        }
        self.heavy_max_inflight = self.heavy_max_inflight.max(other.heavy_max_inflight);
        self.reserved_peak_bytes = self.reserved_peak_bytes.max(other.reserved_peak_bytes);
        self.speculative_memory_deferrals = self
            .speculative_memory_deferrals
            .saturating_add(other.speculative_memory_deferrals);
        self.speculative_heavy_deferrals = self
            .speculative_heavy_deferrals
            .saturating_add(other.speculative_heavy_deferrals);
        self.speculative_demand_yields = self
            .speculative_demand_yields
            .saturating_add(other.speculative_demand_yields);
        self.demand_heavy_compiles = self
            .demand_heavy_compiles
            .saturating_add(other.demand_heavy_compiles);
        self.journal_cold_miss_fallbacks = self
            .journal_cold_miss_fallbacks
            .saturating_add(other.journal_cold_miss_fallbacks);
        self.warm_journal_heavy_parallel_hits = self
            .warm_journal_heavy_parallel_hits
            .saturating_add(other.warm_journal_heavy_parallel_hits);
    }
}

/// Privacy-safe record for one first-bound PSO in `top_slow_first_binds`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FirstBindRecord {
    pub stage: LeadTimeStage,
    pub key_prefix: String,
    pub create_seq: u64,
    pub first_bind_seq: u64,
    pub raw_bytecode_bytes: u32,
    pub spirv_words: u32,
    pub translate_us: u64,
    pub driver_compile_us: u64,
    pub wall_lead_us: u64,
    pub stall_adjusted_lead_us: u64,
    pub blocked_guest: bool,
    pub guest_wait_us: u64,
    pub materialize_kind: LeadTimeMaterializeKind,
}

impl FirstBindRecord {
    fn total_compile_us(&self) -> u64 {
        self.translate_us.saturating_add(self.driver_compile_us)
    }

    fn is_slow(&self) -> bool {
        self.total_compile_us() >= SLOW_DEMAND_COMPILE_US
            || (self.blocked_guest && self.guest_wait_us >= SLOW_DEMAND_COMPILE_US)
    }

    /// Format a privacy-safe single-line `[nyxia-pso-lead]` diagnostic trace.
    #[must_use]
    pub fn format_trace_line(&self) -> String {
        format!(
            "[nyxia-pso-lead] stage={} key={} create_seq={} first_bind_seq={} raw_bytes={} spirv_words={} translate_us={} driver_us={} wall_lead_us={} adj_lead_us={} blocked_guest={} guest_wait_us={} kind={}",
            self.stage.as_str(),
            self.key_prefix,
            self.create_seq,
            self.first_bind_seq,
            self.raw_bytecode_bytes,
            self.spirv_words,
            self.translate_us,
            self.driver_compile_us,
            self.wall_lead_us,
            self.stall_adjusted_lead_us,
            self.blocked_guest,
            self.guest_wait_us,
            self.materialize_kind.as_str(),
        )
    }
}

/// Telemetry handles attached to a unique canonical pipeline template.
#[derive(Clone)]
pub(crate) struct TemplateTelemetry {
    pub(crate) tracker: Arc<PsoLeadTimeTracker>,
    pub(crate) meta: Arc<PsoCreationMeta>,
    pub(crate) heavy_gate: Arc<crate::pipeline_prewarm::HeavyCompileGate>,
}

/// RAII guard bracketing a synchronous `Demand` block (both stall clock and heavy gate).
pub(crate) struct DemandBlockScope<'a> {
    clock_guard: Option<GuestBlockGuard<'a>>,
    _gate_guard: Option<crate::pipeline_prewarm::DemandCompileGuard>,
    wait_out: &'a std::cell::Cell<u64>,
}

impl<'a> DemandBlockScope<'a> {
    pub(crate) fn enter(
        telemetry: Option<&'a TemplateTelemetry>,
        raw_bytecode_bytes: u32,
        is_leader: bool,
        blocked_out: &'a std::cell::Cell<bool>,
        wait_out: &'a std::cell::Cell<u64>,
    ) -> Self {
        blocked_out.set(true);
        let (clock_guard, gate_guard) = match telemetry {
            Some(t) => (
                Some(t.tracker.clock().enter_guest_block()),
                Some(
                    t.heavy_gate
                        .acquire_demand_guard(raw_bytecode_bytes, is_leader),
                ),
            ),
            None => (None, None),
        };
        Self {
            clock_guard,
            _gate_guard: gate_guard,
            wait_out,
        }
    }
}

impl Drop for DemandBlockScope<'_> {
    fn drop(&mut self) {
        if let Some(g) = self.clock_guard.take() {
            self.wait_out.set(g.finish());
        }
    }
}

/// Check whether a completed demand compile should trigger an urgent debounced
/// `pipeline_usage.bin` flush (`>= 1s`).
#[inline]
#[must_use]
pub(crate) fn is_slow_compile_us(translate_us: u64, driver_compile_us: u64) -> bool {
    translate_us.saturating_add(driver_compile_us) >= SLOW_DEMAND_COMPILE_US
}

/// Complete privacy-safe snapshot of PSO lead-time and heavy-gate telemetry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PsoLeadTimeSnapshot {
    pub created_by_stage: StageCounts,
    pub created_heavy_by_stage: StageCounts,
    pub first_bound_by_stage: StageCounts,
    pub first_bound_heavy_by_stage: StageCounts,
    pub blocked_guest_count: u64,
    pub blocked_guest_heavy_count: u64,
    pub blocked_guest_us_total: u64,
    pub prewarm_ready_hits: u64,
    pub demand_wall_lead_ms: LeadTimePercentilesMs,
    pub demand_adj_lead_ms: LeadTimePercentilesMs,
    pub slow_demand_wall_lead_ms: LeadTimePercentilesMs,
    pub slow_demand_adj_lead_ms: LeadTimePercentilesMs,
    pub heavy_gate: HeavyGateSnapshot,
    pub slow_demand_journal_flushes: u64,
    pub top_slow_first_binds: Vec<FirstBindRecord>,
}

/// Format the first 8 bytes of a content digest as 16 lowercase hex chars.
#[must_use]
pub fn format_digest_prefix_16(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(16);
    for b in &digest[..8] {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Compute `(wall_lead_us, stall_adjusted_lead_us)` with saturating arithmetic so
/// `stall_adjusted_lead_us <= wall_lead_us` always holds.
#[inline]
#[must_use]
pub const fn compute_lead_times(
    created_at_us: u64,
    created_stall_us: u64,
    first_bind_at_us: u64,
    first_bind_stall_us: u64,
) -> (u64, u64) {
    let wall_lead_us = first_bind_at_us.saturating_sub(created_at_us);
    let intervening_stall_us = first_bind_stall_us.saturating_sub(created_stall_us);
    let stall_adjusted_lead_us = wall_lead_us.saturating_sub(intervening_stall_us);
    (wall_lead_us, stall_adjusted_lead_us)
}

#[derive(Default)]
struct DemandStallClockInner {
    active_blockers: usize,
    stall_start_us: u64,
    accumulated_stall_us: u64,
}

/// Exact non-overlapping wall-clock demand-compilation stall integrator.
///
/// The internal mutex is acquired **only** when a synchronous demand compile starts or ends
/// blocking guest execution (or when snapshotting at PSO creation / first bind), never on
/// cache hits or draws.
pub struct DemandStallClock {
    origin: Instant,
    inner: Mutex<DemandStallClockInner>,
}

impl Default for DemandStallClock {
    fn default() -> Self {
        Self::new()
    }
}

impl DemandStallClock {
    #[must_use]
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
            inner: Mutex::new(DemandStallClockInner::default()),
        }
    }

    /// Monotonic microseconds elapsed since this clock was constructed.
    #[inline]
    #[must_use]
    pub fn now_us(&self) -> u64 {
        u64::try_from(self.origin.elapsed().as_micros()).unwrap_or(u64::MAX)
    }

    /// Mark that one guest thread began blocking on synchronous demand compilation at `now_us`.
    pub fn begin_guest_block(&self, now_us: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.active_blockers == 0 {
            inner.stall_start_us = now_us;
        }
        inner.active_blockers = inner.active_blockers.saturating_add(1);
    }

    /// Mark that one guest thread finished blocking on synchronous demand compilation at `now_us`.
    pub fn end_guest_block(&self, now_us: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.active_blockers == 0 {
            return;
        }
        inner.active_blockers -= 1;
        if inner.active_blockers == 0 {
            inner.accumulated_stall_us = inner
                .accumulated_stall_us
                .saturating_add(now_us.saturating_sub(inner.stall_start_us));
        }
    }

    /// Cumulative non-overlapping wall-clock demand stall microseconds as of `now_us`.
    #[must_use]
    pub fn cumulative_stall_us(&self, now_us: u64) -> u64 {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let active = if inner.active_blockers > 0 {
            now_us.saturating_sub(inner.stall_start_us)
        } else {
            0
        };
        inner.accumulated_stall_us.saturating_add(active)
    }

    /// Acquire an RAII guard bracketing a synchronous guest-blocking wait/compile.
    #[must_use]
    pub fn enter_guest_block(&self) -> GuestBlockGuard<'_> {
        let start_us = self.now_us();
        self.begin_guest_block(start_us);
        GuestBlockGuard {
            clock: self,
            start_us,
            finished: false,
        }
    }
}

/// RAII guard that releases a [`DemandStallClock`] block interval even on panic or error.
pub struct GuestBlockGuard<'a> {
    clock: &'a DemandStallClock,
    start_us: u64,
    finished: bool,
}

impl GuestBlockGuard<'_> {
    /// Start timestamp in microseconds captured when the block began.
    #[inline]
    #[must_use]
    pub const fn start_us(&self) -> u64 {
        self.start_us
    }

    /// Explicitly finish the block and return the elapsed wait microseconds.
    pub fn finish(mut self) -> u64 {
        let end_us = self.clock.now_us();
        self.clock.end_guest_block(end_us);
        self.finished = true;
        end_us.saturating_sub(self.start_us)
    }
}

impl Drop for GuestBlockGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let end_us = self.clock.now_us();
            self.clock.end_guest_block(end_us);
            self.finished = true;
        }
    }
}

const COMPILE_KIND_UNSET: u8 = u8::MAX;

/// Per-canonical-template creation and compilation metadata for lead-time telemetry.
pub struct PsoCreationMeta {
    create_seq: u64,
    created_at_us: u64,
    created_stall_us: u64,
    raw_bytecode_bytes: u32,
    stage: LeadTimeStage,
    key_digest: [u8; 32],
    is_heavy: bool,
    first_bind_recorded: AtomicBool,
    compiled_recorded: AtomicBool,
    spirv_words: AtomicU32,
    translate_us: AtomicU64,
    driver_compile_us: AtomicU64,
    materialize_kind: AtomicU8,
}

/// Snapshot captured at the start of the first demand bind, BEFORE waiting on compilation.
#[derive(Clone, Copy, Debug)]
pub struct ClaimedFirstBind {
    pub first_bind_seq: u64,
    pub wall_lead_us: u64,
    pub stall_adjusted_lead_us: u64,
}

impl PsoCreationMeta {
    #[must_use]
    pub fn create_seq(&self) -> u64 {
        self.create_seq
    }

    #[must_use]
    pub fn created_at_us(&self) -> u64 {
        self.created_at_us
    }

    #[must_use]
    pub fn created_stall_us(&self) -> u64 {
        self.created_stall_us
    }

    #[must_use]
    pub fn raw_bytecode_bytes(&self) -> u32 {
        self.raw_bytecode_bytes
    }

    #[must_use]
    pub fn is_heavy(&self) -> bool {
        self.is_heavy
    }

    #[must_use]
    pub fn stage(&self) -> LeadTimeStage {
        self.stage
    }

    /// Record compilation output once (from the leader thread on first successful host create).
    pub fn record_compiled(
        &self,
        spirv_words: u32,
        translate_us: u64,
        driver_compile_us: u64,
        kind: LeadTimeMaterializeKind,
    ) {
        if self
            .compiled_recorded
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            self.spirv_words.store(spirv_words, Ordering::Release);
            self.translate_us.store(translate_us, Ordering::Release);
            self.driver_compile_us
                .store(driver_compile_us, Ordering::Release);
            self.materialize_kind.store(kind as u8, Ordering::Release);
        }
    }

    /// Read recorded `(spirv_words, translate_us, driver_compile_us, materialize_kind)`.
    #[must_use]
    pub fn compiled_info(&self) -> (u32, u64, u64, LeadTimeMaterializeKind) {
        if !self.compiled_recorded.load(Ordering::Acquire) {
            return (0, 0, 0, LeadTimeMaterializeKind::Demand);
        }
        (
            self.spirv_words.load(Ordering::Acquire),
            self.translate_us.load(Ordering::Acquire),
            self.driver_compile_us.load(Ordering::Acquire),
            LeadTimeMaterializeKind::from_u8(self.materialize_kind.load(Ordering::Acquire)),
        )
    }

    /// Attempt to claim the first-bind recording slot BEFORE waiting on compilation.
    ///
    /// Fast path returns `None` on a relaxed load after the first bind has been recorded.
    pub fn try_claim_first_bind(&self, tracker: &PsoLeadTimeTracker) -> Option<ClaimedFirstBind> {
        if self.first_bind_recorded.load(Ordering::Relaxed) {
            return None;
        }
        if self
            .first_bind_recorded
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return None;
        }
        let first_bind_at_us = tracker.clock.now_us();
        let first_bind_stall_us = tracker.clock.cumulative_stall_us(first_bind_at_us);
        let first_bind_seq = tracker.next_first_bind_seq.fetch_add(1, Ordering::Relaxed);
        let (wall_lead_us, stall_adjusted_lead_us) = compute_lead_times(
            self.created_at_us,
            self.created_stall_us,
            first_bind_at_us,
            first_bind_stall_us,
        );
        Some(ClaimedFirstBind {
            first_bind_seq,
            wall_lead_us,
            stall_adjusted_lead_us,
        })
    }

    /// Release a first-bind claim if the materialization returned an error so a later retry can
    /// record cleanly.
    pub fn release_first_bind_claim(&self) {
        self.first_bind_recorded.store(false, Ordering::Release);
    }

    /// Finalize a claimed first bind and record it on `tracker`.
    pub fn finish_first_bind(
        &self,
        tracker: &PsoLeadTimeTracker,
        claimed: ClaimedFirstBind,
        blocked_guest: bool,
        guest_wait_us: u64,
    ) {
        let (spirv_words, translate_us, driver_compile_us, materialize_kind) = self.compiled_info();
        let record = FirstBindRecord {
            stage: self.stage,
            key_prefix: format_digest_prefix_16(&self.key_digest),
            create_seq: self.create_seq,
            first_bind_seq: claimed.first_bind_seq,
            raw_bytecode_bytes: self.raw_bytecode_bytes,
            spirv_words,
            translate_us,
            driver_compile_us,
            wall_lead_us: claimed.wall_lead_us,
            stall_adjusted_lead_us: claimed.stall_adjusted_lead_us,
            blocked_guest,
            guest_wait_us,
            materialize_kind,
        };
        tracker.record_first_bind(self.is_heavy, record);
    }
}

#[derive(Default)]
struct LeadTimeState {
    created_by_stage: StageCounts,
    created_heavy_by_stage: StageCounts,
    first_bound_by_stage: StageCounts,
    first_bound_heavy_by_stage: StageCounts,
    blocked_guest_count: u64,
    blocked_guest_heavy_count: u64,
    blocked_guest_us_total: u64,
    prewarm_ready_hits: u64,
    wall_lead_us: Vec<u64>,
    adj_lead_us: Vec<u64>,
    slow_wall_lead_us: Vec<u64>,
    slow_adj_lead_us: Vec<u64>,
    top_slow_first_binds: Vec<FirstBindRecord>,
}

impl LeadTimeState {
    fn push_sample(dst: &mut Vec<u64>, val: u64) {
        if dst.len() < MAX_LEAD_SAMPLES {
            dst.push(val);
        }
    }

    fn insert_top_slow(&mut self, record: FirstBindRecord) {
        let score = record.total_compile_us();
        if self.top_slow_first_binds.len() == TOP_SLOW_FIRST_BINDS_CAP
            && let Some(last) = self.top_slow_first_binds.last()
            && score < last.total_compile_us()
        {
            return;
        }
        self.top_slow_first_binds.push(record);
        self.top_slow_first_binds.sort_by(|a, b| {
            b.total_compile_us()
                .cmp(&a.total_compile_us())
                .then(b.wall_lead_us.cmp(&a.wall_lead_us))
                .then(a.first_bind_seq.cmp(&b.first_bind_seq))
        });
        self.top_slow_first_binds.truncate(TOP_SLOW_FIRST_BINDS_CAP);
    }
}

/// Raw mergeable snapshot used internally to aggregate live + retired devices accurately.
#[derive(Clone, Default)]
pub(crate) struct PsoLeadTimeRawData {
    created_by_stage: StageCounts,
    created_heavy_by_stage: StageCounts,
    first_bound_by_stage: StageCounts,
    first_bound_heavy_by_stage: StageCounts,
    blocked_guest_count: u64,
    blocked_guest_heavy_count: u64,
    blocked_guest_us_total: u64,
    prewarm_ready_hits: u64,
    wall_lead_us: Vec<u64>,
    adj_lead_us: Vec<u64>,
    slow_wall_lead_us: Vec<u64>,
    slow_adj_lead_us: Vec<u64>,
    heavy_gate: HeavyGateSnapshot,
    slow_demand_journal_flushes: u64,
    top_slow_first_binds: Vec<FirstBindRecord>,
}

impl PsoLeadTimeRawData {
    fn merge_from(&mut self, other: Self) {
        self.created_by_stage.merge_from(other.created_by_stage);
        self.created_heavy_by_stage
            .merge_from(other.created_heavy_by_stage);
        self.first_bound_by_stage
            .merge_from(other.first_bound_by_stage);
        self.first_bound_heavy_by_stage
            .merge_from(other.first_bound_heavy_by_stage);
        self.blocked_guest_count = self
            .blocked_guest_count
            .saturating_add(other.blocked_guest_count);
        self.blocked_guest_heavy_count = self
            .blocked_guest_heavy_count
            .saturating_add(other.blocked_guest_heavy_count);
        self.blocked_guest_us_total = self
            .blocked_guest_us_total
            .saturating_add(other.blocked_guest_us_total);
        self.prewarm_ready_hits = self
            .prewarm_ready_hits
            .saturating_add(other.prewarm_ready_hits);
        let rem_wall = MAX_LEAD_SAMPLES.saturating_sub(self.wall_lead_us.len());
        self.wall_lead_us
            .extend(other.wall_lead_us.into_iter().take(rem_wall));
        let rem_adj = MAX_LEAD_SAMPLES.saturating_sub(self.adj_lead_us.len());
        self.adj_lead_us
            .extend(other.adj_lead_us.into_iter().take(rem_adj));
        let rem_sw = MAX_LEAD_SAMPLES.saturating_sub(self.slow_wall_lead_us.len());
        self.slow_wall_lead_us
            .extend(other.slow_wall_lead_us.into_iter().take(rem_sw));
        let rem_sa = MAX_LEAD_SAMPLES.saturating_sub(self.slow_adj_lead_us.len());
        self.slow_adj_lead_us
            .extend(other.slow_adj_lead_us.into_iter().take(rem_sa));
        self.heavy_gate.merge_from(other.heavy_gate);
        self.slow_demand_journal_flushes = self
            .slow_demand_journal_flushes
            .saturating_add(other.slow_demand_journal_flushes);
        self.top_slow_first_binds.extend(other.top_slow_first_binds);
        self.top_slow_first_binds.sort_by(|a, b| {
            b.total_compile_us()
                .cmp(&a.total_compile_us())
                .then(b.wall_lead_us.cmp(&a.wall_lead_us))
                .then(a.first_bind_seq.cmp(&b.first_bind_seq))
        });
        self.top_slow_first_binds.truncate(TOP_SLOW_FIRST_BINDS_CAP);
    }

    fn into_snapshot(mut self) -> PsoLeadTimeSnapshot {
        PsoLeadTimeSnapshot {
            created_by_stage: self.created_by_stage,
            created_heavy_by_stage: self.created_heavy_by_stage,
            first_bound_by_stage: self.first_bound_by_stage,
            first_bound_heavy_by_stage: self.first_bound_heavy_by_stage,
            blocked_guest_count: self.blocked_guest_count,
            blocked_guest_heavy_count: self.blocked_guest_heavy_count,
            blocked_guest_us_total: self.blocked_guest_us_total,
            prewarm_ready_hits: self.prewarm_ready_hits,
            demand_wall_lead_ms: LeadTimePercentilesMs::from_samples_us(&mut self.wall_lead_us),
            demand_adj_lead_ms: LeadTimePercentilesMs::from_samples_us(&mut self.adj_lead_us),
            slow_demand_wall_lead_ms: LeadTimePercentilesMs::from_samples_us(
                &mut self.slow_wall_lead_us,
            ),
            slow_demand_adj_lead_ms: LeadTimePercentilesMs::from_samples_us(
                &mut self.slow_adj_lead_us,
            ),
            heavy_gate: self.heavy_gate,
            slow_demand_journal_flushes: self.slow_demand_journal_flushes,
            top_slow_first_binds: self.top_slow_first_binds,
        }
    }
}

/// Device-scoped tracker for PSO creation-to-first-bind lead times and compilation stalls.
pub struct PsoLeadTimeTracker {
    config: PsoLeadTimeConfig,
    clock: DemandStallClock,
    next_create_seq: AtomicU64,
    next_first_bind_seq: AtomicU64,
    trace_emitted: AtomicU64,
    state: Mutex<LeadTimeState>,
    heavy_gate: Mutex<Option<Weak<crate::pipeline_prewarm::HeavyCompileGate>>>,
    usage_journal: Mutex<Option<Weak<crate::pipeline_usage::PipelineUsageJournal>>>,
    session_epoch: AtomicU64,
}

impl Default for PsoLeadTimeTracker {
    fn default() -> Self {
        Self::new(PsoLeadTimeConfig::default())
    }
}

impl PsoLeadTimeTracker {
    #[must_use]
    pub fn new(config: PsoLeadTimeConfig) -> Self {
        Self {
            config,
            clock: DemandStallClock::new(),
            next_create_seq: AtomicU64::new(1),
            next_first_bind_seq: AtomicU64::new(1),
            trace_emitted: AtomicU64::new(0),
            state: Mutex::new(LeadTimeState::default()),
            heavy_gate: Mutex::new(None),
            usage_journal: Mutex::new(None),
            session_epoch: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub fn from_env() -> Self {
        Self::new(PsoLeadTimeConfig::from_env())
    }

    #[inline]
    #[must_use]
    pub fn clock(&self) -> &DemandStallClock {
        &self.clock
    }

    #[inline]
    #[must_use]
    pub fn heavy_bytecode_threshold_bytes(&self) -> u64 {
        self.config.heavy_bytecode_threshold_bytes
    }

    pub(crate) fn attach_heavy_gate(&self, gate: &Arc<crate::pipeline_prewarm::HeavyCompileGate>) {
        *self.heavy_gate.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::downgrade(gate));
    }

    pub(crate) fn attach_usage_journal(
        &self,
        journal: &Arc<crate::pipeline_usage::PipelineUsageJournal>,
    ) {
        *self.usage_journal.lock().unwrap_or_else(|p| p.into_inner()) =
            Some(Arc::downgrade(journal));
    }

    pub(crate) fn set_session_epoch(&self, epoch: u64) {
        self.session_epoch.store(epoch, Ordering::Release);
    }

    pub(crate) fn session_epoch(&self) -> u64 {
        self.session_epoch.load(Ordering::Acquire)
    }

    /// Register one newly created unique canonical PSO template.
    #[must_use]
    pub fn register_created(
        &self,
        stage: LeadTimeStage,
        key_digest: [u8; 32],
        raw_bytecode_bytes: u32,
    ) -> Arc<PsoCreationMeta> {
        let created_at_us = self.clock.now_us();
        let created_stall_us = self.clock.cumulative_stall_us(created_at_us);
        let create_seq = self.next_create_seq.fetch_add(1, Ordering::Relaxed);
        let is_heavy = u64::from(raw_bytecode_bytes) >= self.config.heavy_bytecode_threshold_bytes;
        {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.created_by_stage.add_stage(stage);
            if is_heavy {
                st.created_heavy_by_stage.add_stage(stage);
            }
        }
        Arc::new(PsoCreationMeta {
            create_seq,
            created_at_us,
            created_stall_us,
            raw_bytecode_bytes,
            stage,
            key_digest,
            is_heavy,
            first_bind_recorded: AtomicBool::new(false),
            compiled_recorded: AtomicBool::new(false),
            spirv_words: AtomicU32::new(0),
            translate_us: AtomicU64::new(0),
            driver_compile_us: AtomicU64::new(0),
            materialize_kind: AtomicU8::new(COMPILE_KIND_UNSET),
        })
    }

    fn record_first_bind(&self, is_heavy: bool, record: FirstBindRecord) {
        let should_trace = self.config.trace_enabled
            && record.total_compile_us() >= self.config.trace_min_compile_us
            && self.trace_emitted.load(Ordering::Relaxed) < self.config.trace_cap;
        let trace_line = if should_trace {
            let prev = self.trace_emitted.fetch_add(1, Ordering::Relaxed);
            (prev < self.config.trace_cap).then(|| record.format_trace_line())
        } else {
            None
        };

        {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.first_bound_by_stage.add_stage(record.stage);
            if is_heavy {
                st.first_bound_heavy_by_stage.add_stage(record.stage);
            }
            if record.blocked_guest {
                st.blocked_guest_count = st.blocked_guest_count.saturating_add(1);
                if is_heavy {
                    st.blocked_guest_heavy_count = st.blocked_guest_heavy_count.saturating_add(1);
                }
                st.blocked_guest_us_total = st
                    .blocked_guest_us_total
                    .saturating_add(record.guest_wait_us);
            } else {
                st.prewarm_ready_hits = st.prewarm_ready_hits.saturating_add(1);
            }
            LeadTimeState::push_sample(&mut st.wall_lead_us, record.wall_lead_us);
            LeadTimeState::push_sample(&mut st.adj_lead_us, record.stall_adjusted_lead_us);
            if record.is_slow() {
                LeadTimeState::push_sample(&mut st.slow_wall_lead_us, record.wall_lead_us);
                LeadTimeState::push_sample(&mut st.slow_adj_lead_us, record.stall_adjusted_lead_us);
            }
            st.insert_top_slow(record);
        }

        if let Some(line) = trace_line {
            eprintln!("{line}");
        }
    }

    pub(crate) fn snapshot_raw(&self) -> PsoLeadTimeRawData {
        let heavy_gate = self
            .heavy_gate
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .and_then(Weak::upgrade)
            .map_or_else(
                || HeavyGateSnapshot {
                    heavy_bytecode_threshold_bytes: self.config.heavy_bytecode_threshold_bytes,
                    ..HeavyGateSnapshot::default()
                },
                |g| g.snapshot(),
            );
        let slow_demand_journal_flushes = self
            .usage_journal
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .and_then(Weak::upgrade)
            .map_or(0, |j| j.slow_demand_flushes());
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        PsoLeadTimeRawData {
            created_by_stage: st.created_by_stage,
            created_heavy_by_stage: st.created_heavy_by_stage,
            first_bound_by_stage: st.first_bound_by_stage,
            first_bound_heavy_by_stage: st.first_bound_heavy_by_stage,
            blocked_guest_count: st.blocked_guest_count,
            blocked_guest_heavy_count: st.blocked_guest_heavy_count,
            blocked_guest_us_total: st.blocked_guest_us_total,
            prewarm_ready_hits: st.prewarm_ready_hits,
            wall_lead_us: st.wall_lead_us.clone(),
            adj_lead_us: st.adj_lead_us.clone(),
            slow_wall_lead_us: st.slow_wall_lead_us.clone(),
            slow_adj_lead_us: st.slow_adj_lead_us.clone(),
            heavy_gate,
            slow_demand_journal_flushes,
            top_slow_first_binds: st.top_slow_first_binds.clone(),
        }
    }

    /// Capture a plain-data snapshot of all lead-time telemetry collected so far.
    #[must_use]
    pub fn snapshot(&self) -> PsoLeadTimeSnapshot {
        self.snapshot_raw().into_snapshot()
    }
}

// ---------------------------------------------------------------------------------------------
// Global session aggregation (follows the `bvh_telemetry` epoch pattern)
// ---------------------------------------------------------------------------------------------

struct GlobalLeadTimeRegistry {
    epoch: u64,
    live: Vec<Weak<PsoLeadTimeTracker>>,
    retired: Option<PsoLeadTimeRawData>,
}

fn global_lead_time() -> &'static Mutex<GlobalLeadTimeRegistry> {
    static GLOBAL: OnceLock<Mutex<GlobalLeadTimeRegistry>> = OnceLock::new();
    GLOBAL.get_or_init(|| {
        Mutex::new(GlobalLeadTimeRegistry {
            epoch: 1,
            live: Vec::new(),
            retired: None,
        })
    })
}

/// Start a fresh global PSO lead-time telemetry session (called at `--launch` / probe startup).
pub fn begin_pso_lead_time_session() {
    let mut g = global_lead_time().lock().unwrap_or_else(|p| p.into_inner());
    g.epoch = g.epoch.wrapping_add(1).max(1);
    g.live.clear();
    g.retired = None;
}

/// Register a device-scoped tracker with the global session registry.
pub(crate) fn register_global_lead_time_tracker(tracker: &Arc<PsoLeadTimeTracker>) {
    let mut g = global_lead_time().lock().unwrap_or_else(|p| p.into_inner());
    tracker.set_session_epoch(g.epoch);
    let tracker_ptr = Arc::as_ptr(tracker);
    g.live
        .retain(|w| w.strong_count() > 0 && !std::ptr::eq(w.as_ptr(), tracker_ptr));
    g.live.push(Arc::downgrade(tracker));
}

/// Fold a dropped device's tracker into the current session's retired aggregate.
pub(crate) fn retire_global_lead_time_tracker(tracker: &PsoLeadTimeTracker) {
    let snap = tracker.snapshot_raw();
    let tracker_epoch = tracker.session_epoch();
    let mut g = global_lead_time().lock().unwrap_or_else(|p| p.into_inner());
    let tracker_ptr = tracker as *const PsoLeadTimeTracker;
    g.live
        .retain(|w| w.strong_count() > 0 && !std::ptr::eq(w.as_ptr(), tracker_ptr));
    if tracker_epoch == g.epoch {
        match g.retired.as_mut() {
            Some(acc) => acc.merge_from(snap),
            None => g.retired = Some(snap),
        }
    }
}

/// Aggregate lead-time telemetry across all live and retired devices in the current session.
#[must_use]
pub fn snapshot_global_pso_lead_time() -> Option<PsoLeadTimeSnapshot> {
    let (epoch, live, retired) = {
        let mut g = global_lead_time().lock().unwrap_or_else(|p| p.into_inner());
        let mut live = Vec::with_capacity(g.live.len());
        g.live.retain(|w| match w.upgrade() {
            Some(arc) => {
                live.push(arc);
                true
            }
            None => false,
        });
        (g.epoch, live, g.retired.clone())
    };
    let mut acc = retired;
    for tracker in live {
        if tracker.session_epoch() != epoch {
            continue;
        }
        let raw = tracker.snapshot_raw();
        match acc.as_mut() {
            Some(dst) => dst.merge_from(raw),
            None => acc = Some(raw),
        }
    }
    acc.map(PsoLeadTimeRawData::into_snapshot)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn demand_stall_clock_single_thread_and_overlapping_threads_never_double_count() {
        let clock = DemandStallClock::new();
        assert_eq!(clock.cumulative_stall_us(100), 0);

        // Single non-overlapping interval: [100, 350] => 250.
        clock.begin_guest_block(100);
        assert_eq!(clock.cumulative_stall_us(200), 100);
        clock.end_guest_block(350);
        assert_eq!(clock.cumulative_stall_us(500), 250);

        // Two overlapping intervals: [500, 800] U [600, 950] => union is [500, 950] => +450 = 700.
        clock.begin_guest_block(500);
        clock.begin_guest_block(600);
        assert_eq!(clock.cumulative_stall_us(700), 450);
        clock.end_guest_block(800);
        assert_eq!(clock.cumulative_stall_us(850), 600);
        clock.end_guest_block(950);
        assert_eq!(clock.cumulative_stall_us(1000), 700);

        // Nested/reversed release order: [1000, 1200] U [1050, 1100] => +200 = 900.
        clock.begin_guest_block(1000);
        clock.begin_guest_block(1050);
        clock.end_guest_block(1100);
        clock.end_guest_block(1200);
        assert_eq!(clock.cumulative_stall_us(2000), 900);
    }

    #[test]
    fn stall_adjusted_lead_excludes_intervening_and_own_stall_and_never_underflows() {
        // Normal case: created at 100 (stall 10), bound at 1000 (stall 310)
        // wall = 900, intervening = 300, adj = 600.
        let (wall, adj) = compute_lead_times(100, 10, 1000, 310);
        assert_eq!(wall, 900);
        assert_eq!(adj, 600);
        assert!(adj <= wall);

        // Intervening stall larger than wall lead (clock skew / edge): saturates at 0.
        let (wall, adj) = compute_lead_times(100, 0, 200, 500);
        assert_eq!(wall, 100);
        assert_eq!(adj, 0);

        // Verify claim captures stall BEFORE this bind's own compile begins.
        let tracker = PsoLeadTimeTracker::new(PsoLeadTimeConfig::default());
        let before_create_us = tracker.clock().now_us();
        let meta = tracker.register_created(LeadTimeStage::Compute, [0xAB; 32], 1024);
        std::thread::sleep(std::time::Duration::from_millis(2));
        let claimed = meta.try_claim_first_bind(&tracker).expect("first claim");
        let after_claim_us = tracker.clock().now_us();
        // Now simulate this bind's own demand block.
        let guard = tracker.clock().enter_guest_block();
        std::thread::sleep(std::time::Duration::from_millis(10));
        let wait_us = guard.finish();
        meta.record_compiled(200, 1000, wait_us, LeadTimeMaterializeKind::Demand);
        meta.finish_first_bind(&tracker, claimed, true, wait_us);

        let snap = tracker.snapshot();
        assert_eq!(snap.blocked_guest_count, 1);
        assert_eq!(snap.prewarm_ready_hits, 0);
        let rec = &snap.top_slow_first_binds[0];
        assert_eq!(rec.key_prefix, "abababababababab");
        assert!(rec.stall_adjusted_lead_us <= rec.wall_lead_us);
        let pre_compile_upper_us = after_claim_us.saturating_sub(before_create_us);
        assert!(
            rec.wall_lead_us >= 1000 && rec.wall_lead_us <= pre_compile_upper_us,
            "own compile time must not inflate wall_lead_us (wall={}, upper={}, wait={wait_us})",
            rec.wall_lead_us,
            pre_compile_upper_us
        );
    }

    #[test]
    fn concurrent_guest_block_guards_release_cleanly_on_panic() {
        let clock = Arc::new(DemandStallClock::new());
        let barrier = Arc::new(Barrier::new(2));
        let c1 = Arc::clone(&clock);
        let b1 = Arc::clone(&barrier);
        let t1 = std::thread::spawn(move || {
            let _g = c1.enter_guest_block();
            b1.wait();
            panic!("simulated demand compile panic");
        });
        let c2 = Arc::clone(&clock);
        let b2 = Arc::clone(&barrier);
        let t2 = std::thread::spawn(move || {
            let _g = c2.enter_guest_block();
            b2.wait();
            std::thread::sleep(std::time::Duration::from_millis(20));
        });
        assert!(t1.join().is_err());
        t2.join().unwrap();
        let at_done = clock.cumulative_stall_us(clock.now_us());
        std::thread::sleep(std::time::Duration::from_millis(15));
        let after = clock.cumulative_stall_us(clock.now_us());
        assert_eq!(
            at_done, after,
            "stall clock must stop integrating after all guards drop (even on panic)"
        );
    }

    #[test]
    fn heavy_and_prewarm_ready_counters_and_top_slow_sorting() {
        let cfg = PsoLeadTimeConfig {
            heavy_bytecode_threshold_bytes: 32_768,
            ..PsoLeadTimeConfig::default()
        };
        let tracker = PsoLeadTimeTracker::new(cfg);

        // Light prewarm-ready compute PSO
        let c_light = tracker.register_created(LeadTimeStage::Compute, [1; 32], 1024);
        c_light.record_compiled(100, 100, 200, LeadTimeMaterializeKind::Prewarm);
        let cl1 = c_light.try_claim_first_bind(&tracker).unwrap();
        c_light.finish_first_bind(&tracker, cl1, false, 0);
        // Second bind is ignored.
        assert!(c_light.try_claim_first_bind(&tracker).is_none());

        // Heavy demand-blocked mesh PSO (>= 1s slow compile)
        let m_heavy = tracker.register_created(LeadTimeStage::Mesh, [2; 32], 40_000);
        m_heavy.record_compiled(500_000, 300_000, 900_000, LeadTimeMaterializeKind::Demand);
        let cl2 = m_heavy.try_claim_first_bind(&tracker).unwrap();
        m_heavy.finish_first_bind(&tracker, cl2, true, 1_200_000);

        // Unbound heavy graphics PSO
        let _g_heavy = tracker.register_created(LeadTimeStage::Graphics, [3; 32], 32_768);

        let snap = tracker.snapshot();
        assert_eq!(
            snap.created_by_stage,
            StageCounts {
                graphics: 1,
                mesh: 1,
                compute: 1
            }
        );
        assert_eq!(
            snap.created_heavy_by_stage,
            StageCounts {
                graphics: 1,
                mesh: 1,
                compute: 0
            }
        );
        assert_eq!(
            snap.first_bound_by_stage,
            StageCounts {
                graphics: 0,
                mesh: 1,
                compute: 1
            }
        );
        assert_eq!(
            snap.first_bound_heavy_by_stage,
            StageCounts {
                graphics: 0,
                mesh: 1,
                compute: 0
            }
        );
        assert_eq!(snap.prewarm_ready_hits, 1);
        assert_eq!(snap.blocked_guest_count, 1);
        assert_eq!(snap.blocked_guest_heavy_count, 1);
        assert_eq!(snap.blocked_guest_us_total, 1_200_000);
        assert_eq!(snap.demand_wall_lead_ms.count, 2);
        assert_eq!(snap.slow_demand_wall_lead_ms.count, 1);
        assert_eq!(snap.top_slow_first_binds.len(), 2);
        assert_eq!(snap.top_slow_first_binds[0].stage, LeadTimeStage::Mesh);
        assert_eq!(
            snap.top_slow_first_binds[1].materialize_kind,
            LeadTimeMaterializeKind::Prewarm
        );
        let line = snap.top_slow_first_binds[0].format_trace_line();
        assert!(line.starts_with("[nyxia-pso-lead] stage=mesh key=0202020202020202 "));
        assert!(line.contains("blocked_guest=true"));
    }
}
