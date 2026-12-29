//! Bounded, prioritized background prewarm pool for host pipeline materialization.
//!
//! Demand compilation (first `SetPipelineState` / draw / dispatch) stays correct and synchronous
//! regardless of this pool: prewarm is strictly an optimization. A prewarm job calls the **exact
//! same** per-template `SingleFlightMap` path as a demand bind, so a demand bind racing a prewarm
//! job (or two prewarm jobs for the same template) coalesce into one host compile and never
//! compile twice.
//!
//! * **Bounded, memory-aware workers.** `NYXIA_PIPELINE_PREWARM_THREADS` sets the explicit worker
//!   cap (`0` disables prewarm, capped at `16`), bypassing the static RAM-tier cap. When unset or
//!   unparsable, [`default_threads_for_cpu_and_ram`] reserves 4 logical cores
//!   (`n.saturating_sub(4).clamp(1, 16)`) and caps by total physical RAM (`<= 16 GiB -> 2`,
//!   `<= 36 GiB -> 4`, `<= 64 GiB -> 8`, `> 64 GiB -> 16`; unknown RAM uses the CPU default).
//!   At dequeue time, a rate-limited OS memory probe (Windows `GlobalMemoryStatusEx`, Linux
//!   `/proc/meminfo` `MemAvailable`, fail-open elsewhere or on probe error) dynamically caps
//!   in-flight workers for **both** default and explicit configurations (`< 6 GiB` avail RAM or
//!   `< 8 GiB` avail commit -> `2`; `< 3 GiB` / `< 4 GiB` -> `1`; `< 1.5 GiB` / `< 2 GiB` -> `0`,
//!   pausing background dequeues while on-demand first-use binds continue unaffected). On Windows,
//!   workers run at `THREAD_PRIORITY_BELOW_NORMAL`. Workers are spawned lazily on the first
//!   accepted job, so devices that never prewarm never create a thread.
//! * **Prioritized queue.** Jobs are ordered by `(rank, seq)`: a lower `rank` runs first and equal
//!   ranks run in submission order. A usage-history source can therefore enqueue first-use rank
//!   order directly.
//! * **Bounded, non-blocking queue.** `NYXIA_PIPELINE_PREWARM_QUEUE` (default
//!   [`DEFAULT_QUEUE_CAPACITY`]). When full, the lowest-priority queued job is evicted for a
//!   strictly better one; otherwise the new job is dropped. `enqueue` never blocks.
//! * **Clean shutdown.** [`PipelinePrewarmPool::shutdown`] (also run on drop, i.e. from
//!   `DeviceState::drop`) discards queued jobs and joins the workers; a worker only finishes the
//!   job it is already running.
//!
//! The default policy is usage-ranked when a usage journal has loaded entries; on fresh installs
//! (no usage journal or zero loaded entries), unseen canonical compute PSOs auto-prewarm at
//! `RANK_BACKGROUND` unless `NYXIA_PREWARM_COLD_COMPUTE` is explicitly false. Graphics and mesh
//! remain demand-only for unseen pipelines unless enqueued (the opt-in `NYXIA_PREWARM_MESH=1`
//! experiment hook, [`parse_prewarm_mesh`]).

use std::collections::BTreeMap;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use gantry_host_api::pipeline::PrimitiveTopology;
use gantry_host_api::{GpuResult, HostGpu};

use crate::host_handle::DeferredHostHandleReaper;
use crate::mesh_compute_templates::{ComputePipelineTemplate, MeshPipelineTemplate};
use crate::pipeline::{GraphicsPipelineTemplate, MaterializeKind};
use crate::pipeline_flight::FlightRole;
use crate::pipeline_lead_time::{HeavyGateSnapshot, parse_heavy_bytecode_bytes};

/// Demand compiles and waits of every device in the process.
static DEMAND_COMPILES_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

/// Whether the guest waits for a pipeline compile at a bind or draw now. Compiles inside
/// `Create*PipelineState` (`NYXIA_EAGER_PIPELINES=1`, a diagnostic mode) are not counted.
#[must_use]
pub fn demand_compile_in_flight() -> bool {
    DEMAND_COMPILES_IN_FLIGHT.load(Ordering::Acquire) > 0
}

/// Available physical RAM and, where the OS gives it, free commit, in bytes.
#[must_use]
pub fn host_memory_headroom() -> Option<(u64, Option<u64>)> {
    probe_system_memory().map(|m| (m.avail_phys_bytes, m.avail_commit_bytes))
}

/// Default bounded queue capacity (jobs waiting for a worker).
pub(crate) const DEFAULT_QUEUE_CAPACITY: usize = 4096;
/// Hard upper bound on worker threads regardless of the environment.
const MAX_THREADS: usize = 16;
const GIB: u64 = 1024 * 1024 * 1024;
/// Static RAM-tier upper boundaries (inclusive) for default worker sizing.
const RAM_TIER_LOW_BYTES: u64 = 16 * GIB;
const RAM_TIER_MID_BYTES: u64 = 36 * GIB;
const RAM_TIER_HIGH_BYTES: u64 = 64 * GIB;
/// Dynamic throttling thresholds on available physical RAM and (on Windows) available commit.
const THROTTLE_CRITICAL_AVAIL_PHYS_BYTES: u64 = 1536 * 1024 * 1024; // 1.5 GiB
const THROTTLE_CRITICAL_AVAIL_COMMIT_BYTES: u64 = 2 * GIB;
const THROTTLE_HIGH_AVAIL_PHYS_BYTES: u64 = 3 * GIB;
const THROTTLE_HIGH_AVAIL_COMMIT_BYTES: u64 = 4 * GIB;
const THROTTLE_MODERATE_AVAIL_PHYS_BYTES: u64 = 6 * GIB;
const THROTTLE_MODERATE_AVAIL_COMMIT_BYTES: u64 = 8 * GIB;
/// Rate limit between OS memory probes.
const DEFAULT_MEMORY_PROBE_INTERVAL: Duration = Duration::from_millis(250);
/// Bounded backoff while a worker is parked on memory-pressure throttling.
const DEFAULT_THROTTLE_POLL_INTERVAL: Duration = Duration::from_millis(250);
/// Rank used by producers with no usage history (runs after every history-ranked job).
pub(crate) const RANK_BACKGROUND: u32 = u32::MAX;
/// Tri-state `NYXIA_PREWARM_COLD_COMPUTE` mode: automatic (on when no usage journal has entries).
pub(crate) const COLD_COMPUTE_AUTO: u8 = 0;
/// Tri-state `NYXIA_PREWARM_COLD_COMPUTE` mode: explicitly disabled.
pub(crate) const COLD_COMPUTE_FORCE_OFF: u8 = 1;
/// Tri-state `NYXIA_PREWARM_COLD_COMPUTE` mode: explicitly enabled.
pub(crate) const COLD_COMPUTE_FORCE_ON: u8 = 2;

/// Default estimated compiler working-set reservation for a speculative heavy prewarm job (2 GiB).
const DEFAULT_SPECULATIVE_HEAVY_RESERVE_MB: u64 = 2048;
/// Estimated compiler working-set reservation for a speculative light prewarm job (128 MiB).
const SPECULATIVE_LIGHT_RESERVE_BYTES: u64 = 128 * 1024 * 1024;
/// Default available physical RAM floor that must remain AFTER subtracting speculative reservations.
const DEFAULT_SPECULATIVE_MIN_AVAIL_PHYS_MB: u64 = 6144;
/// Default available commit floor that must remain AFTER subtracting speculative reservations.
const DEFAULT_SPECULATIVE_MIN_AVAIL_COMMIT_MB: u64 = 8192;
/// Default elapsed threshold (ms) for a journal-ranked heavy job to count as a warm cache hit
/// (and in-flight timeout that immediately trips `ColdFallback`).
const DEFAULT_WARM_HIT_MAX_MS: u64 = 1_000;
/// Default elapsed threshold (ms) for a journal-ranked heavy job in `ColdFallback` to count
/// toward recovering `VerifiedWarm`.
const DEFAULT_WARM_RECOVERY_HIT_MAX_MS: u64 = 500;
/// Default consecutive fast hits required to recover from `ColdFallback` to `VerifiedWarm`.
const DEFAULT_WARM_RECOVERY_CONSECUTIVE_HITS: u32 = 3;
const MIB: u64 = 1024 * 1024;

/// Configuration for [`HeavyCompileGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HeavyCompileGateConfig {
    /// Raw stage bytecode byte threshold classifying a PSO as heavy.
    pub(crate) heavy_bytecode_threshold_bytes: u64,
    /// Maximum combined in-flight heavy compiles (`demand_heavy + prewarm_heavy`) before
    /// deferring prewarm heavy jobs.
    pub(crate) heavy_max_inflight: usize,
    /// Memory reservation bytes charged per heavy prewarm/speculative job.
    pub(crate) heavy_reserve_bytes: u64,
    /// Memory reservation bytes charged per light speculative job.
    pub(crate) light_speculative_reserve_bytes: u64,
    /// Minimum available physical RAM that must remain AFTER subtracting reservations.
    pub(crate) min_avail_phys_bytes: u64,
    /// Minimum available commit headroom (Windows) that must remain AFTER subtracting reservations.
    pub(crate) min_avail_commit_bytes: u64,
    /// Maximum elapsed milliseconds for a journal-ranked heavy job to verify a warm cache hit
    /// (and in-flight timeout that immediately trips `ColdFallback`).
    pub(crate) warm_hit_max_ms: u64,
    /// Maximum elapsed milliseconds for a journal-ranked heavy job in `ColdFallback` to count
    /// toward recovering `VerifiedWarm`.
    pub(crate) warm_recovery_hit_max_ms: u64,
    /// Consecutive fast hits (`< warm_recovery_hit_max_ms`) required to recover from
    /// `ColdFallback` back to `VerifiedWarm`.
    pub(crate) warm_recovery_consecutive_hits: u32,
}

impl Default for HeavyCompileGateConfig {
    fn default() -> Self {
        Self {
            heavy_bytecode_threshold_bytes: crate::pipeline_lead_time::DEFAULT_HEAVY_BYTECODE_BYTES,
            heavy_max_inflight: default_heavy_max_inflight_for_ram(None),
            heavy_reserve_bytes: DEFAULT_SPECULATIVE_HEAVY_RESERVE_MB * MIB,
            light_speculative_reserve_bytes: SPECULATIVE_LIGHT_RESERVE_BYTES,
            min_avail_phys_bytes: DEFAULT_SPECULATIVE_MIN_AVAIL_PHYS_MB * MIB,
            min_avail_commit_bytes: DEFAULT_SPECULATIVE_MIN_AVAIL_COMMIT_MB * MIB,
            warm_hit_max_ms: DEFAULT_WARM_HIT_MAX_MS,
            warm_recovery_hit_max_ms: DEFAULT_WARM_RECOVERY_HIT_MAX_MS,
            warm_recovery_consecutive_hits: DEFAULT_WARM_RECOVERY_CONSECUTIVE_HITS,
        }
    }
}

/// RAM-tiered default for `NYXIA_PREWARM_HEAVY_MAX_INFLIGHT`:
/// `<= 36 GiB -> 1`, `<= 64 GiB -> 2`, `> 64 GiB -> 4` (unknown RAM -> `2`).
#[must_use]
pub(crate) fn default_heavy_max_inflight_for_ram(total_ram_bytes: Option<u64>) -> usize {
    match total_ram_bytes {
        Some(bytes) if bytes <= RAM_TIER_MID_BYTES => 1,
        Some(bytes) if bytes <= RAM_TIER_HIGH_BYTES => 2,
        Some(_) => 4,
        None => 2,
    }
}

/// Parse `NYXIA_PREWARM_HEAVY_MAX_INFLIGHT` (clamped `1..=16`; unset falls back to RAM tier).
#[must_use]
pub(crate) fn parse_heavy_max_inflight(raw: Option<&str>, total_ram_bytes: Option<u64>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .map_or_else(
            || default_heavy_max_inflight_for_ram(total_ram_bytes),
            |v| v.clamp(1, MAX_THREADS),
        )
}

fn parse_mib_env(raw: Option<&str>, default_mib: u64) -> u64 {
    raw.and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(default_mib)
        .saturating_mul(MIB)
}

impl HeavyCompileGateConfig {
    /// Read gate settings from environment variables.
    #[must_use]
    pub(crate) fn from_env() -> Self {
        let total_ram_bytes = probe_system_memory().map(|s| s.total_phys_bytes);
        Self {
            heavy_bytecode_threshold_bytes: parse_heavy_bytecode_bytes(
                std::env::var("NYXIA_PREWARM_HEAVY_BYTECODE_BYTES")
                    .ok()
                    .as_deref(),
            ),
            heavy_max_inflight: parse_heavy_max_inflight(
                std::env::var("NYXIA_PREWARM_HEAVY_MAX_INFLIGHT")
                    .ok()
                    .as_deref(),
                total_ram_bytes,
            ),
            heavy_reserve_bytes: parse_mib_env(
                std::env::var("NYXIA_PREWARM_SPECULATIVE_RESERVE_MB")
                    .ok()
                    .as_deref(),
                DEFAULT_SPECULATIVE_HEAVY_RESERVE_MB,
            ),
            light_speculative_reserve_bytes: SPECULATIVE_LIGHT_RESERVE_BYTES,
            min_avail_phys_bytes: parse_mib_env(
                std::env::var("NYXIA_PREWARM_SPECULATIVE_MIN_AVAIL_PHYS_MB")
                    .ok()
                    .as_deref(),
                DEFAULT_SPECULATIVE_MIN_AVAIL_PHYS_MB,
            ),
            min_avail_commit_bytes: parse_mib_env(
                std::env::var("NYXIA_PREWARM_SPECULATIVE_MIN_AVAIL_COMMIT_MB")
                    .ok()
                    .as_deref(),
                DEFAULT_SPECULATIVE_MIN_AVAIL_COMMIT_MB,
            ),
            warm_hit_max_ms: DEFAULT_WARM_HIT_MAX_MS,
            warm_recovery_hit_max_ms: DEFAULT_WARM_RECOVERY_HIT_MAX_MS,
            warm_recovery_consecutive_hits: DEFAULT_WARM_RECOVERY_CONSECUTIVE_HITS,
        }
    }
}

/// Reason a prewarm candidate was deferred by [`HeavyCompileGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeferReason {
    /// A synchronous guest-blocking demand compile is active (strict demand priority).
    DemandYield,
    /// Combined heavy compiles (`demand_heavy + prewarm_heavy`) reached `heavy_max_inflight`.
    HeavySaturated,
    /// Available physical/commit memory minus active speculative reservations is below floor.
    MemoryHeadroom,
}

/// Adaptive cache-warmth probe state for non-speculative journal-ranked heavy jobs.
///
/// A usage-journal entry alone does not guarantee a Vulkan pipeline-cache hit (e.g. after a
/// driver upgrade, cache eviction, or partial cache). Session start is therefore [`Unverified`],
/// running the first journal-ranked heavy job strictly under conservative cold-miss gating.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum WarmProbeState {
    /// Initial state before the first journal-ranked heavy job completes.
    #[default]
    Unverified,
    /// Recent journal-ranked heavy jobs completed fast (warm pipeline cache hit).
    VerifiedWarm,
    /// An unverified or warm-mode journal heavy job was slow; stay strictly conservative until
    /// `warm_recovery_consecutive_hits` consecutive fast hits complete.
    ColdFallback { consecutive_fast_hits: u32 },
}

struct InFlightWarmHeavy {
    token: u64,
    started_at: Instant,
    fallback_tripped: bool,
}

#[derive(Default)]
struct HeavyGateInner {
    demand_any_inflight: usize,
    demand_heavy_inflight: usize,
    prewarm_heavy_inflight: usize,
    reserved_speculative_bytes: u64,
    reserved_peak_bytes: u64,
    speculative_memory_deferrals: u64,
    speculative_heavy_deferrals: u64,
    speculative_demand_yields: u64,
    demand_heavy_compiles: u64,
    warm_probe_state: WarmProbeState,
    in_flight_warm_heavy: Vec<InFlightWarmHeavy>,
    next_warm_token: u64,
    journal_cold_miss_fallbacks: u64,
    warm_journal_heavy_parallel_hits: u64,
}

/// Demand-aware concurrency cap, strict demand priority, and atomic memory reservation gate
/// shared by [`PipelinePrewarmPool`] and synchronous `Demand` compilation paths.
pub(crate) struct HeavyCompileGate {
    config: HeavyCompileGateConfig,
    inner: Mutex<HeavyGateInner>,
    cv: Condvar,
    wake_cb: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

impl HeavyCompileGate {
    #[must_use]
    pub(crate) fn new(config: HeavyCompileGateConfig) -> Self {
        Self {
            config,
            inner: Mutex::new(HeavyGateInner::default()),
            cv: Condvar::new(),
            wake_cb: Mutex::new(None),
        }
    }

    #[must_use]
    pub(crate) fn from_env() -> Self {
        Self::new(HeavyCompileGateConfig::from_env())
    }

    #[inline]
    pub(crate) fn is_heavy(&self, raw_bytecode_bytes: u32) -> bool {
        u64::from(raw_bytecode_bytes) >= self.config.heavy_bytecode_threshold_bytes
    }

    /// Register a callback invoked (outside `inner`) whenever a demand or prewarm guard drops,
    /// waking parked prewarm workers immediately instead of waiting for the throttle poll timer.
    pub(crate) fn register_wake(&self, cb: Arc<dyn Fn() + Send + Sync>) {
        *self.wake_cb.lock().unwrap_or_else(|p| p.into_inner()) = Some(cb);
    }

    fn notify_waiters(&self) {
        self.cv.notify_all();
        let cb = self
            .wake_cb
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        if let Some(cb) = cb {
            cb();
        }
    }

    /// Register an active synchronous `Demand` compile or wait.
    ///
    /// **Never blocks** on speculative or prewarm work (zero deadlock risk).
    pub(crate) fn acquire_demand_guard(
        self: &Arc<Self>,
        raw_bytecode_bytes: u32,
        count_heavy_compile: bool,
    ) -> DemandCompileGuard {
        let is_heavy = self.is_heavy(raw_bytecode_bytes);
        DEMAND_COMPILES_IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
        {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            inner.demand_any_inflight = inner.demand_any_inflight.saturating_add(1);
            if is_heavy {
                inner.demand_heavy_inflight = inner.demand_heavy_inflight.saturating_add(1);
                if count_heavy_compile {
                    inner.demand_heavy_compiles = inner.demand_heavy_compiles.saturating_add(1);
                }
            }
        }
        DemandCompileGuard {
            gate: Arc::clone(self),
            is_heavy,
        }
    }

    fn detect_inflight_slow_miss_locked(&self, inner: &mut HeavyGateInner, now: Instant) {
        let cold_miss_detect = Duration::from_millis(self.config.warm_hit_max_ms);
        let mut tripped = false;
        for entry in &mut inner.in_flight_warm_heavy {
            if !entry.fallback_tripped && now.duration_since(entry.started_at) >= cold_miss_detect {
                entry.fallback_tripped = true;
                tripped = true;
            }
        }
        if tripped && matches!(inner.warm_probe_state, WarmProbeState::VerifiedWarm) {
            inner.warm_probe_state = WarmProbeState::ColdFallback {
                consecutive_fast_hits: 0,
            };
            inner.journal_cold_miss_fallbacks = inner.journal_cold_miss_fallbacks.saturating_add(1);
        }
    }

    fn heavy_cap_for_locked(&self, inner: &HeavyGateInner, is_journal_heavy: bool) -> usize {
        if is_journal_heavy && matches!(inner.warm_probe_state, WarmProbeState::Unverified) {
            1
        } else {
            self.config.heavy_max_inflight
        }
    }

    /// Fast, probe-free check used while scanning the prewarm queue under the queue lock.
    pub(crate) fn peek_deferral(
        &self,
        is_heavy: bool,
        is_speculative: bool,
    ) -> Option<DeferReason> {
        let now = Instant::now();
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        self.detect_inflight_slow_miss_locked(&mut inner, now);
        if (is_speculative && inner.demand_any_inflight > 0)
            || (is_heavy && inner.demand_heavy_inflight > 0)
        {
            return Some(DeferReason::DemandYield);
        }
        if is_heavy {
            let is_journal_heavy = !is_speculative;
            let warm_bypass =
                is_journal_heavy && matches!(inner.warm_probe_state, WarmProbeState::VerifiedWarm);
            if !warm_bypass {
                let cap = self.heavy_cap_for_locked(&inner, is_journal_heavy);
                if inner
                    .demand_heavy_inflight
                    .saturating_add(inner.prewarm_heavy_inflight)
                    >= cap
                {
                    return Some(DeferReason::HeavySaturated);
                }
            }
        }
        None
    }

    pub(crate) fn record_deferral(&self, reason: DeferReason) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        match reason {
            DeferReason::DemandYield => {
                inner.speculative_demand_yields = inner.speculative_demand_yields.saturating_add(1);
            }
            DeferReason::HeavySaturated => {
                inner.speculative_heavy_deferrals =
                    inner.speculative_heavy_deferrals.saturating_add(1);
            }
            DeferReason::MemoryHeadroom => {
                inner.speculative_memory_deferrals =
                    inner.speculative_memory_deferrals.saturating_add(1);
            }
        }
    }

    /// Atomically verify demand priority, heavy concurrency cap, and memory headroom (using a
    /// freshly sampled OS snapshot supplied by the caller outside all locks), then reserve the
    /// job's working-set bytes and heavy slot under `inner`.
    pub(crate) fn try_acquire_prewarm_slot(
        self: &Arc<Self>,
        is_heavy: bool,
        is_speculative: bool,
        snapshot: Option<SystemMemorySnapshot>,
    ) -> Result<PrewarmSlotGuard, DeferReason> {
        let now = Instant::now();
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        self.detect_inflight_slow_miss_locked(&mut inner, now);
        if (is_speculative && inner.demand_any_inflight > 0)
            || (is_heavy && inner.demand_heavy_inflight > 0)
        {
            inner.speculative_demand_yields = inner.speculative_demand_yields.saturating_add(1);
            return Err(DeferReason::DemandYield);
        }
        let is_journal_heavy = is_heavy && !is_speculative;
        let warm_bypass =
            is_journal_heavy && matches!(inner.warm_probe_state, WarmProbeState::VerifiedWarm);
        let job_reserve = if warm_bypass {
            0
        } else if is_heavy {
            self.config.heavy_reserve_bytes
        } else if is_speculative {
            self.config.light_speculative_reserve_bytes
        } else {
            0
        };
        if is_heavy && !warm_bypass {
            let cap = self.heavy_cap_for_locked(&inner, is_journal_heavy);
            if inner
                .demand_heavy_inflight
                .saturating_add(inner.prewarm_heavy_inflight)
                >= cap
            {
                inner.speculative_heavy_deferrals =
                    inner.speculative_heavy_deferrals.saturating_add(1);
                return Err(DeferReason::HeavySaturated);
            }
        }
        if job_reserve > 0
            && let Some(snap) = snapshot
        {
            let total_reserved = inner.reserved_speculative_bytes.saturating_add(job_reserve);
            let phys_ok = snap.avail_phys_bytes.saturating_sub(total_reserved)
                >= self.config.min_avail_phys_bytes;
            let commit_ok = snap.avail_commit_bytes.is_none_or(|c| {
                c.saturating_sub(total_reserved) >= self.config.min_avail_commit_bytes
            });
            if !phys_ok || !commit_ok {
                inner.speculative_memory_deferrals =
                    inner.speculative_memory_deferrals.saturating_add(1);
                return Err(DeferReason::MemoryHeadroom);
            }
        }
        if is_heavy {
            inner.prewarm_heavy_inflight = inner.prewarm_heavy_inflight.saturating_add(1);
        }
        if job_reserve > 0 {
            inner.reserved_speculative_bytes =
                inner.reserved_speculative_bytes.saturating_add(job_reserve);
            inner.reserved_peak_bytes = inner
                .reserved_peak_bytes
                .max(inner.reserved_speculative_bytes);
        }
        let warm_token = if warm_bypass {
            let token = inner.next_warm_token;
            inner.next_warm_token = inner.next_warm_token.wrapping_add(1);
            inner.in_flight_warm_heavy.push(InFlightWarmHeavy {
                token,
                started_at: now,
                fallback_tripped: false,
            });
            Some(token)
        } else {
            None
        };
        Ok(PrewarmSlotGuard {
            gate: Some(Arc::clone(self)),
            is_heavy,
            is_speculative,
            warm_token,
            started_at: Some(now),
            reserved_bytes: job_reserve,
            led_compile: false,
        })
    }

    fn record_journal_heavy_completion_locked(
        &self,
        inner: &mut HeavyGateInner,
        elapsed: Duration,
        was_warm_bypass: bool,
        already_tripped: bool,
    ) {
        let warm_hit_max = Duration::from_millis(self.config.warm_hit_max_ms);
        let warm_recovery_max = Duration::from_millis(self.config.warm_recovery_hit_max_ms);
        let required_hits = self.config.warm_recovery_consecutive_hits.max(1);
        if elapsed >= warm_hit_max {
            match inner.warm_probe_state {
                WarmProbeState::Unverified | WarmProbeState::VerifiedWarm => {
                    inner.warm_probe_state = WarmProbeState::ColdFallback {
                        consecutive_fast_hits: 0,
                    };
                    if !already_tripped {
                        inner.journal_cold_miss_fallbacks =
                            inner.journal_cold_miss_fallbacks.saturating_add(1);
                    }
                }
                WarmProbeState::ColdFallback {
                    ref mut consecutive_fast_hits,
                } => {
                    *consecutive_fast_hits = 0;
                }
            }
        } else {
            if was_warm_bypass {
                inner.warm_journal_heavy_parallel_hits =
                    inner.warm_journal_heavy_parallel_hits.saturating_add(1);
            }
            match inner.warm_probe_state {
                WarmProbeState::Unverified => {
                    inner.warm_probe_state = WarmProbeState::VerifiedWarm;
                }
                WarmProbeState::VerifiedWarm => {}
                WarmProbeState::ColdFallback {
                    ref mut consecutive_fast_hits,
                } => {
                    if elapsed < warm_recovery_max {
                        *consecutive_fast_hits = consecutive_fast_hits.saturating_add(1);
                        if *consecutive_fast_hits >= required_hits {
                            inner.warm_probe_state = WarmProbeState::VerifiedWarm;
                        }
                    } else {
                        *consecutive_fast_hits = 0;
                    }
                }
            }
        }
    }

    /// Plain-data snapshot of gate counters and peak reservation.
    #[must_use]
    pub(crate) fn snapshot(&self) -> HeavyGateSnapshot {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        HeavyGateSnapshot {
            heavy_bytecode_threshold_bytes: self.config.heavy_bytecode_threshold_bytes,
            heavy_max_inflight: self.config.heavy_max_inflight,
            reserved_peak_bytes: inner.reserved_peak_bytes,
            speculative_memory_deferrals: inner.speculative_memory_deferrals,
            speculative_heavy_deferrals: inner.speculative_heavy_deferrals,
            speculative_demand_yields: inner.speculative_demand_yields,
            demand_heavy_compiles: inner.demand_heavy_compiles,
            journal_cold_miss_fallbacks: inner.journal_cold_miss_fallbacks,
            warm_journal_heavy_parallel_hits: inner.warm_journal_heavy_parallel_hits,
        }
    }
}

/// RAII guard for an active synchronous `Demand` compile/wait.
pub(crate) struct DemandCompileGuard {
    gate: Arc<HeavyCompileGate>,
    is_heavy: bool,
}

impl Drop for DemandCompileGuard {
    fn drop(&mut self) {
        DEMAND_COMPILES_IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
        {
            let mut inner = self.gate.inner.lock().unwrap_or_else(|p| p.into_inner());
            inner.demand_any_inflight = inner.demand_any_inflight.saturating_sub(1);
            if self.is_heavy {
                inner.demand_heavy_inflight = inner.demand_heavy_inflight.saturating_sub(1);
            }
        }
        self.gate.notify_waiters();
    }
}

/// RAII guard releasing a prewarm worker's heavy slot and speculative memory reservation on drop.
pub(crate) struct PrewarmSlotGuard {
    gate: Option<Arc<HeavyCompileGate>>,
    is_heavy: bool,
    is_speculative: bool,
    warm_token: Option<u64>,
    started_at: Option<Instant>,
    reserved_bytes: u64,
    /// Set to `true` only when the job actually ran and led its single-flight compile
    /// (`FlightRole::Led`), preventing no-op `Hit`/`Waited`/error/discarded slots from certifying
    /// `VerifiedWarm` or advancing `ColdFallback` recovery.
    led_compile: bool,
}

impl PrewarmSlotGuard {
    const fn noop() -> Self {
        Self {
            gate: None,
            is_heavy: false,
            is_speculative: false,
            warm_token: None,
            started_at: None,
            reserved_bytes: 0,
            led_compile: false,
        }
    }

    /// Record that the guarded prewarm job actually ran and led its compile (`FlightRole::Led`).
    pub(crate) fn mark_compile_led(&mut self) {
        self.led_compile = true;
    }
}

impl Drop for PrewarmSlotGuard {
    fn drop(&mut self) {
        let Some(gate) = self.gate.take() else {
            return;
        };
        let elapsed = self.started_at.map(|s| s.elapsed());
        {
            let mut inner = gate.inner.lock().unwrap_or_else(|p| p.into_inner());
            if self.is_heavy {
                inner.prewarm_heavy_inflight = inner.prewarm_heavy_inflight.saturating_sub(1);
            }
            if self.reserved_bytes > 0 {
                inner.reserved_speculative_bytes = inner
                    .reserved_speculative_bytes
                    .saturating_sub(self.reserved_bytes);
            }
            let was_warm_bypass = self.warm_token.is_some();
            let already_tripped = if let Some(token) = self.warm_token.take() {
                inner
                    .in_flight_warm_heavy
                    .iter()
                    .position(|e| e.token == token)
                    .map(|idx| inner.in_flight_warm_heavy.swap_remove(idx).fallback_tripped)
                    .unwrap_or(false)
            } else {
                false
            };
            if self.led_compile
                && self.is_heavy
                && !self.is_speculative
                && let Some(elapsed) = elapsed
            {
                gate.record_journal_heavy_completion_locked(
                    &mut inner,
                    elapsed,
                    was_warm_bypass,
                    already_tripped,
                );
            }
        }
        gate.notify_waiters();
    }
}

/// What a prewarm job materializes.
///
/// The graphics and compute variants are produced by the usage-history prewarm source (#765);
/// only the mesh experiment hook feeds the pool today.
#[allow(dead_code)]
pub(crate) enum PrewarmTarget {
    /// One topology variant of a graphics template.
    Graphics(Arc<GraphicsPipelineTemplate>, PrimitiveTopology),
    /// A mesh template.
    Mesh(Arc<MeshPipelineTemplate>),
    /// A compute template.
    Compute(Arc<ComputePipelineTemplate>),
}

impl PrewarmTarget {
    /// Total raw stage bytecode size known before translation.
    fn raw_bytecode_bytes(&self) -> u32 {
        match self {
            Self::Graphics(t, _) => t.raw_bytecode_bytes(),
            Self::Mesh(t) => t.raw_bytecode_bytes(),
            Self::Compute(t) => t.raw_bytecode_bytes(),
        }
    }

    /// Whether the host pipeline already exists (nothing to compile).
    fn is_ready(&self) -> bool {
        match self {
            Self::Graphics(t, topo) => t.is_variant_materialized(*topo),
            Self::Mesh(t) => t.is_materialized(),
            Self::Compute(t) => t.is_materialized(),
        }
    }

    /// Run the shared single-flight materialization path.
    fn run(
        &self,
        host: &Arc<dyn HostGpu>,
        reaper: &Arc<DeferredHostHandleReaper>,
    ) -> GpuResult<FlightRole> {
        match self {
            Self::Graphics(t, topo) => t
                .materialize_owned_role(host, reaper, *topo, MaterializeKind::Prewarm)
                .map(|(_, role)| role),
            Self::Mesh(t) => t
                .materialize_owned(host, reaper, MaterializeKind::Prewarm)
                .map(|(_, role)| role),
            Self::Compute(t) => t
                .materialize_owned(host, reaper, MaterializeKind::Prewarm)
                .map(|(_, role)| role),
        }
    }
}

/// Result of [`PipelinePrewarmPool::enqueue`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EnqueueOutcome {
    /// Accepted into the queue.
    Queued,
    /// Accepted; a lower-priority queued job was evicted to make room.
    QueuedEvictedWorse,
    /// The pipeline was already materialized: nothing to do.
    AlreadyReady,
    /// The queue was full of equal-or-better jobs, or the pool is shut down / disabled.
    Dropped,
}

/// Sizing of a [`PipelinePrewarmPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrewarmConfig {
    /// Worker thread count (`0` disables prewarm entirely).
    pub(crate) threads: usize,
    /// Maximum number of queued jobs.
    pub(crate) queue_capacity: usize,
}

impl PrewarmConfig {
    /// Read `NYXIA_PIPELINE_PREWARM_THREADS` / `NYXIA_PIPELINE_PREWARM_QUEUE`.
    pub(crate) fn from_env() -> Self {
        Self {
            threads: parse_prewarm_threads(
                std::env::var("NYXIA_PIPELINE_PREWARM_THREADS")
                    .ok()
                    .as_deref(),
            ),
            queue_capacity: parse_prewarm_queue_capacity(
                std::env::var("NYXIA_PIPELINE_PREWARM_QUEUE")
                    .ok()
                    .as_deref(),
            ),
        }
    }
}

/// Snapshot of host memory headroom used for prewarm sizing and dynamic throttling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SystemMemorySnapshot {
    /// Total installed physical RAM in bytes.
    pub total_phys_bytes: u64,
    /// Currently available physical RAM in bytes.
    pub avail_phys_bytes: u64,
    /// Currently available commit headroom in bytes (`ullAvailPageFile` on Windows; `None` on
    /// Linux where `CommitLimit` depends on overcommit policy, and on unsupported platforms).
    pub avail_commit_bytes: Option<u64>,
}

/// Injectable memory probe callback used by [`PipelinePrewarmPool`].
type MemoryProbeFn = Arc<dyn Fn() -> Option<SystemMemorySnapshot> + Send + Sync>;

/// Query host memory headroom via `GlobalMemoryStatusEx` on Windows.
#[cfg(windows)]
pub(crate) fn probe_system_memory() -> Option<SystemMemorySnapshot> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    const _: () = assert!(std::mem::size_of::<MemoryStatusEx>() == 64);

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `status` is initialized with `dw_length == size_of::<MemoryStatusEx>()` and valid
    // for writes for the duration of the call.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 {
        return None;
    }
    Some(SystemMemorySnapshot {
        total_phys_bytes: status.ull_total_phys,
        avail_phys_bytes: status.ull_avail_phys,
        avail_commit_bytes: Some(status.ull_avail_page_file),
    })
}

/// Query host memory headroom via `/proc/meminfo` on Linux.
#[cfg(target_os = "linux")]
pub(crate) fn probe_system_memory() -> Option<SystemMemorySnapshot> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_linux_meminfo(&text)
}

/// Parse `MemTotal` and `MemAvailable` from Linux `/proc/meminfo` text.
#[cfg(any(target_os = "linux", test))]
fn parse_linux_meminfo(text: &str) -> Option<SystemMemorySnapshot> {
    fn parse_kib_field(rest: &str) -> Option<u64> {
        let mut parts = rest.split_whitespace();
        let value = parts.next()?.parse::<u64>().ok()?;
        if parts.next().is_some_and(|u| !u.eq_ignore_ascii_case("kB")) {
            return None;
        }
        value.checked_mul(1024)
    }

    let mut total_phys_bytes = None;
    let mut avail_phys_bytes = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_phys_bytes = parse_kib_field(rest);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_phys_bytes = parse_kib_field(rest);
        }
    }
    Some(SystemMemorySnapshot {
        total_phys_bytes: total_phys_bytes?,
        avail_phys_bytes: avail_phys_bytes?,
        // Linux `CommitLimit` is overcommit-dependent; throttle on `MemAvailable` alone.
        avail_commit_bytes: None,
    })
}

/// Unsupported platforms fail open by returning `None`.
#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) fn probe_system_memory() -> Option<SystemMemorySnapshot> {
    None
}

/// Compute the default prewarm worker count for `n` logical CPUs (4 under max, clamped to `1..=16`).
#[must_use]
pub(crate) fn default_threads_for(n: usize) -> usize {
    n.saturating_sub(4).clamp(1, MAX_THREADS)
}

/// Compute the default prewarm worker count for `cpus` logical CPUs and optional total RAM.
///
/// When `total_ram_bytes` is known, caps the CPU default by RAM tier:
/// `<= 16 GiB -> 2`, `<= 36 GiB -> 4`, `<= 64 GiB -> 8`, `> 64 GiB -> MAX_THREADS`.
/// When `total_ram_bytes` is `None`, returns [`default_threads_for`]`(cpus)`.
#[must_use]
pub(crate) fn default_threads_for_cpu_and_ram(cpus: usize, total_ram_bytes: Option<u64>) -> usize {
    let cpu_default = default_threads_for(cpus);
    match total_ram_bytes {
        Some(bytes) => {
            let ram_cap = if bytes <= RAM_TIER_LOW_BYTES {
                2
            } else if bytes <= RAM_TIER_MID_BYTES {
                4
            } else if bytes <= RAM_TIER_HIGH_BYTES {
                8
            } else {
                MAX_THREADS
            };
            cpu_default.min(ram_cap).max(1)
        }
        None => cpu_default,
    }
}

/// Compute the dynamic concurrent prewarm worker limit from a memory snapshot.
///
/// Fails open (returns `configured`) when `snapshot` is `None`. When `configured == 0`, always
/// returns `0`. Applies to both default and explicit `NYXIA_PIPELINE_PREWARM_THREADS`.
#[must_use]
pub(crate) fn effective_worker_limit(
    snapshot: Option<SystemMemorySnapshot>,
    configured: usize,
) -> usize {
    if configured == 0 {
        return 0;
    }
    let Some(snapshot) = snapshot else {
        return configured;
    };
    let low_phys = snapshot.avail_phys_bytes;
    let low_commit = snapshot.avail_commit_bytes;
    if low_phys < THROTTLE_CRITICAL_AVAIL_PHYS_BYTES
        || low_commit.is_some_and(|c| c < THROTTLE_CRITICAL_AVAIL_COMMIT_BYTES)
    {
        0
    } else if low_phys < THROTTLE_HIGH_AVAIL_PHYS_BYTES
        || low_commit.is_some_and(|c| c < THROTTLE_HIGH_AVAIL_COMMIT_BYTES)
    {
        configured.min(1)
    } else if low_phys < THROTTLE_MODERATE_AVAIL_PHYS_BYTES
        || low_commit.is_some_and(|c| c < THROTTLE_MODERATE_AVAIL_COMMIT_BYTES)
    {
        configured.min(2)
    } else {
        configured
    }
}

/// Whether `NYXIA_PIPELINE_PREWARM_THREADS` was explicitly supplied or should fall back to default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ParsedPrewarmThreads {
    /// Explicit environment value (already clamped to `MAX_THREADS`; bypasses static RAM tier cap).
    Explicit(usize),
    /// Unset or unparsable; fall back to [`default_threads_for_cpu_and_ram`].
    Default,
}

/// Parse `NYXIA_PIPELINE_PREWARM_THREADS` while preserving whether it was explicit.
#[must_use]
pub(crate) fn parse_prewarm_threads_setting(raw: Option<&str>) -> ParsedPrewarmThreads {
    raw.and_then(|text| text.trim().parse::<usize>().ok())
        .map_or(ParsedPrewarmThreads::Default, |n| {
            ParsedPrewarmThreads::Explicit(n.min(MAX_THREADS))
        })
}

#[cfg(test)]
fn resolve_prewarm_threads(raw: Option<&str>, cpus: usize, total_ram_bytes: Option<u64>) -> usize {
    match parse_prewarm_threads_setting(raw) {
        ParsedPrewarmThreads::Explicit(n) => n,
        ParsedPrewarmThreads::Default => default_threads_for_cpu_and_ram(cpus, total_ram_bytes),
    }
}

fn default_threads() -> usize {
    let total_ram_bytes = probe_system_memory().map(|s| s.total_phys_bytes);
    std::thread::available_parallelism()
        .map(|n| default_threads_for_cpu_and_ram(n.get(), total_ram_bytes))
        .unwrap_or(2)
}

/// Parse `NYXIA_PIPELINE_PREWARM_THREADS`: a non-negative integer (clamped to a hard maximum,
/// `0` disables prewarm, bypassing the static RAM tier cap); unset or unparsable falls back to
/// [`default_threads_for_cpu_and_ram`].
#[must_use]
pub(crate) fn parse_prewarm_threads(raw: Option<&str>) -> usize {
    match parse_prewarm_threads_setting(raw) {
        ParsedPrewarmThreads::Explicit(n) => n,
        ParsedPrewarmThreads::Default => default_threads(),
    }
}

/// Parse `NYXIA_PIPELINE_PREWARM_QUEUE`: a positive integer; unset, zero or unparsable falls back
/// to [`DEFAULT_QUEUE_CAPACITY`].
#[must_use]
pub(crate) fn parse_prewarm_queue_capacity(raw: Option<&str>) -> usize {
    raw.and_then(|text| text.trim().parse::<usize>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(DEFAULT_QUEUE_CAPACITY)
}

fn parse_truthy_env(raw: Option<&str>) -> bool {
    raw.is_some_and(|text| {
        matches!(
            text.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Parse the optional `NYXIA_PREWARM_MESH` experiment flag (explicit truthy values only).
#[must_use]
pub(crate) fn parse_prewarm_mesh(raw: Option<&str>) -> bool {
    parse_truthy_env(raw)
}

/// Parse the optional tri-state `NYXIA_PREWARM_COLD_COMPUTE` flag.
///
/// * `"1" | "true" | "yes" | "on"` (trimmed, ASCII case-insensitive) -> `Some(true)` (force on)
/// * `"0" | "false" | "no" | "off"` (trimmed, ASCII case-insensitive) -> `Some(false)` (force off)
/// * unset or unparsable -> `None` (auto: on when the usage journal is absent or empty)
#[must_use]
pub(crate) fn parse_prewarm_cold_compute(raw: Option<&str>) -> Option<bool> {
    let text = raw?.trim().to_ascii_lowercase();
    match text.as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// Encode a parsed tri-state `NYXIA_PREWARM_COLD_COMPUTE` value for `DeviceState`.
#[must_use]
pub(crate) fn encode_cold_compute_mode(parsed: Option<bool>) -> u8 {
    match parsed {
        None => COLD_COMPUTE_AUTO,
        Some(false) => COLD_COMPUTE_FORCE_OFF,
        Some(true) => COLD_COMPUTE_FORCE_ON,
    }
}

/// Evaluate whether an unseen canonical compute PSO should enqueue at [`RANK_BACKGROUND`].
#[must_use]
pub(crate) fn should_prewarm_cold_compute(mode: u8, journal_loaded_entries: usize) -> bool {
    match mode {
        COLD_COMPUTE_FORCE_ON => true,
        COLD_COMPUTE_FORCE_OFF => false,
        _ => journal_loaded_entries == 0,
    }
}

#[cfg(windows)]
fn lower_current_thread_priority() {
    const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
    }

    // SAFETY: `GetCurrentThread` returns a pseudo-handle valid for the calling thread; lowering
    // priority is best-effort so prewarm never starves guest or driver threads.
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}

#[cfg(not(windows))]
fn lower_current_thread_priority() {}

struct MemoryProbeState {
    last_sampled: Option<Instant>,
    last_snapshot: Option<SystemMemorySnapshot>,
}

/// Rate-limited cache around an OS or injected memory probe.
///
/// Uses its own mutex strictly separate from the queue lock so the probe never runs while holding
/// the queue lock and concurrent workers cannot stampede the OS probe.
struct MemoryProbeCache {
    probe: MemoryProbeFn,
    interval: Duration,
    state: Mutex<MemoryProbeState>,
}

impl MemoryProbeCache {
    fn new(probe: MemoryProbeFn, interval: Duration) -> Self {
        Self {
            probe,
            interval,
            state: Mutex::new(MemoryProbeState {
                last_sampled: None,
                last_snapshot: None,
            }),
        }
    }

    fn sample(&self) -> Option<SystemMemorySnapshot> {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let now = Instant::now();
        if let Some(last) = guard.last_sampled {
            if now.duration_since(last) < self.interval {
                return guard.last_snapshot;
            }
        }
        let snapshot = (self.probe)();
        guard.last_sampled = Some(Instant::now());
        guard.last_snapshot = snapshot;
        snapshot
    }

    /// Bypass the rate-limit cache and take a fresh OS memory probe (used before reserving
    /// heavy or speculative prewarm work so concurrent workers cannot stampede one cached sample).
    fn sample_fresh(&self) -> Option<SystemMemorySnapshot> {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let snapshot = (self.probe)();
        guard.last_sampled = Some(Instant::now());
        guard.last_snapshot = snapshot;
        snapshot
    }
}

/// RAII guard guaranteeing `Queue::in_flight` is decremented even on unexpected unwinds.
struct InFlightGuard<'a>(&'a Shared);

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.finish_job();
    }
}

struct PrewarmJob {
    target: PrewarmTarget,
    raw_bytecode_bytes: u32,
    is_speculative: bool,
}

struct Queue {
    /// Pending jobs ordered by `(rank, seq)`: the first entry runs next, the last is the first
    /// eviction candidate.
    jobs: BTreeMap<(u32, u64), PrewarmJob>,
    next_seq: u64,
    in_flight: usize,
    shutdown: bool,
    /// Number of worker threads currently parked in the empty-queue `work.wait(q)` loop.
    #[cfg(test)]
    parked_idle_workers: usize,
}

struct Shared {
    queue: Mutex<Queue>,
    /// Signalled when a job is queued, an in-flight job completes, a gate guard drops, or
    /// shutdown begins.
    work: Condvar,
    /// Signalled when the queue drains and no job is running (test synchronization).
    idle: Condvar,
    memory_probe: MemoryProbeCache,
    throttle_poll_interval: Duration,
    configured_threads: usize,
    heavy_gate: Arc<HeavyCompileGate>,
    host: Arc<dyn HostGpu>,
    reaper: Arc<DeferredHostHandleReaper>,
    capacity: usize,
    /// Last worker limit sampled by this pool (the telemetry gauge is process-global).
    #[cfg(test)]
    last_effective_limit: std::sync::atomic::AtomicUsize,
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Block until an eligible job is available and memory headroom/gate checks allow dequeuing
    /// it (returning the job paired with panic-safe `in_flight` and `PrewarmSlotGuard` guards), or
    /// shutdown begins (returning `None`).
    fn next_job(&self) -> Option<(PrewarmTarget, InFlightGuard<'_>, PrewarmSlotGuard)> {
        loop {
            {
                let mut q = self.lock();
                while !q.shutdown && q.jobs.is_empty() {
                    #[cfg(test)]
                    {
                        q.parked_idle_workers += 1;
                        if q.in_flight == 0 {
                            self.idle.notify_all();
                        }
                    }
                    q = self.work.wait(q).unwrap_or_else(|p| p.into_inner());
                    #[cfg(test)]
                    {
                        q.parked_idle_workers -= 1;
                    }
                }
                if q.shutdown {
                    return None;
                }
            }

            // Sample the rate-limited memory probe strictly outside the queue lock.
            let snapshot = self.memory_probe.sample();
            let limit = effective_worker_limit(snapshot, self.configured_threads);
            crate::trace::record_pso_prewarm_effective_limit(limit as u64);
            #[cfg(test)]
            self.last_effective_limit
                .store(limit, std::sync::atomic::Ordering::SeqCst);

            let mut skip_heavy = false;
            let mut skip_speculative = false;
            let mut peek_defer_to_record: Option<DeferReason> = None;
            let mut gate_defer_recorded = false;

            loop {
                let candidate = {
                    let q = self.lock();
                    if q.shutdown {
                        return None;
                    }
                    if q.jobs.is_empty() {
                        None
                    } else if q.in_flight >= limit {
                        // Throttled: `in_flight >= limit` (including `limit == 0` critical pause).
                        crate::trace::record_pso_prewarm_throttled_wait();
                        let _ = self
                            .work
                            .wait_timeout(q, self.throttle_poll_interval)
                            .unwrap_or_else(|p| p.into_inner());
                        break;
                    } else {
                        let mut chosen = None;
                        for (&key, job) in &q.jobs {
                            let is_heavy = self.heavy_gate.is_heavy(job.raw_bytecode_bytes);
                            let is_spec = job.is_speculative;
                            if (skip_heavy && is_heavy) || (skip_speculative && is_spec) {
                                continue;
                            }
                            if let Some(reason) = self.heavy_gate.peek_deferral(is_heavy, is_spec) {
                                peek_defer_to_record.get_or_insert(reason);
                                continue;
                            }
                            chosen = Some((key, is_heavy, is_spec));
                            break;
                        }
                        if chosen.is_none() {
                            if !gate_defer_recorded && let Some(reason) = peek_defer_to_record {
                                self.heavy_gate.record_deferral(reason);
                            }
                            let _ = self
                                .work
                                .wait_timeout(q, self.throttle_poll_interval)
                                .unwrap_or_else(|p| p.into_inner());
                            break;
                        }
                        chosen
                    }
                };

                let Some((key, is_heavy, is_spec)) = candidate else {
                    break;
                };

                if !is_heavy && !is_spec {
                    let mut q = self.lock();
                    if q.shutdown {
                        return None;
                    }
                    if q.in_flight >= limit {
                        break;
                    }
                    if let Some(job) = q.jobs.remove(&key) {
                        q.in_flight += 1;
                        let active = q.in_flight as u64;
                        let guard = InFlightGuard(self);
                        drop(q);
                        crate::trace::record_pso_prewarm_active_workers(active);
                        return Some((job.target, guard, PrewarmSlotGuard::noop()));
                    }
                    continue;
                }

                // Heavy or speculative job: take a fresh OS memory probe outside all locks, then
                // check+reserve atomically under the gate mutex (zero TOCTOU stampede).
                let fresh = self.memory_probe.sample_fresh();
                match self
                    .heavy_gate
                    .try_acquire_prewarm_slot(is_heavy, is_spec, fresh)
                {
                    Ok(slot_guard) => {
                        let mut q = self.lock();
                        if q.shutdown {
                            drop(slot_guard);
                            return None;
                        }
                        if q.in_flight >= limit {
                            drop(slot_guard);
                            break;
                        }
                        if let Some(job) = q.jobs.remove(&key) {
                            q.in_flight += 1;
                            let active = q.in_flight as u64;
                            let guard = InFlightGuard(self);
                            drop(q);
                            crate::trace::record_pso_prewarm_active_workers(active);
                            return Some((job.target, guard, slot_guard));
                        }
                        // Another worker popped `key`; release slot reservation and rescan.
                        drop(slot_guard);
                    }
                    Err(DeferReason::HeavySaturated) => {
                        gate_defer_recorded = true;
                        skip_heavy = true;
                    }
                    Err(DeferReason::DemandYield) => {
                        gate_defer_recorded = true;
                        if is_heavy {
                            skip_heavy = true;
                        }
                        if is_spec {
                            skip_speculative = true;
                        }
                    }
                    Err(DeferReason::MemoryHeadroom) => {
                        gate_defer_recorded = true;
                        if is_heavy {
                            skip_heavy = true;
                        } else if is_spec {
                            skip_speculative = true;
                        }
                    }
                }
            }
        }
    }

    fn finish_job(&self) {
        let mut q = self.lock();
        q.in_flight = q.in_flight.saturating_sub(1);
        if q.jobs.is_empty() && q.in_flight == 0 {
            self.idle.notify_all();
        } else if !q.jobs.is_empty() {
            // Wake one parked/throttled worker so it re-evaluates `in_flight < effective_limit`.
            self.work.notify_one();
        }
    }

    fn run_job(&self, job: PrewarmTarget, slot: &mut PrewarmSlotGuard) {
        let started = std::time::Instant::now();
        let outcome =
            std::panic::catch_unwind(AssertUnwindSafe(|| job.run(&self.host, &self.reaper)));
        let busy_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        crate::trace::record_pso_prewarm_worker_busy_us(busy_us);
        match outcome {
            Ok(Ok(FlightRole::Led)) => {
                slot.mark_compile_led();
                crate::trace::record_pso_prewarm_completed();
            }
            Ok(Ok(FlightRole::Hit | FlightRole::Waited)) => {
                crate::trace::record_pso_prewarm_deduped_or_already_ready();
            }
            Ok(Err(_)) | Err(_) => crate::trace::record_pso_prewarm_failed(),
        }
        // Release the template references (and any host handle retirement they trigger) before
        // reporting idle.
        drop(job);
    }

    fn worker_loop(&self) {
        while let Some((job, _in_flight, mut slot)) = self.next_job() {
            self.run_job(job, &mut slot);
        }
    }
}

/// Device-scoped bounded background pipeline prewarm pool.
pub(crate) struct PipelinePrewarmPool {
    shared: Arc<Shared>,
    threads: usize,
    workers_started: AtomicBool,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl PipelinePrewarmPool {
    /// Create a pool materializing through `host` and retiring through `reaper`. No thread is
    /// spawned until the first job is accepted.
    #[cfg(test)]
    pub(crate) fn new(
        host: Arc<dyn HostGpu>,
        reaper: Arc<DeferredHostHandleReaper>,
        config: PrewarmConfig,
    ) -> Self {
        Self::new_with_gate(host, reaper, config, Arc::new(HeavyCompileGate::from_env()))
    }

    /// Create a pool sharing an explicit [`HeavyCompileGate`] with synchronous demand compiles.
    pub(crate) fn new_with_gate(
        host: Arc<dyn HostGpu>,
        reaper: Arc<DeferredHostHandleReaper>,
        config: PrewarmConfig,
        heavy_gate: Arc<HeavyCompileGate>,
    ) -> Self {
        Self::new_with_probe_and_gate(
            host,
            reaper,
            config,
            heavy_gate,
            Arc::new(probe_system_memory),
            DEFAULT_MEMORY_PROBE_INTERVAL,
            DEFAULT_THROTTLE_POLL_INTERVAL,
        )
    }

    #[cfg(test)]
    fn new_with_probe(
        host: Arc<dyn HostGpu>,
        reaper: Arc<DeferredHostHandleReaper>,
        config: PrewarmConfig,
        memory_probe: MemoryProbeFn,
        probe_interval: Duration,
        throttle_poll_interval: Duration,
    ) -> Self {
        Self::new_with_probe_and_gate(
            host,
            reaper,
            config,
            Arc::new(HeavyCompileGate::new(HeavyCompileGateConfig::default())),
            memory_probe,
            probe_interval,
            throttle_poll_interval,
        )
    }

    fn new_with_probe_and_gate(
        host: Arc<dyn HostGpu>,
        reaper: Arc<DeferredHostHandleReaper>,
        config: PrewarmConfig,
        heavy_gate: Arc<HeavyCompileGate>,
        memory_probe: MemoryProbeFn,
        probe_interval: Duration,
        throttle_poll_interval: Duration,
    ) -> Self {
        crate::trace::record_pso_prewarm_worker_count(config.threads as u64);
        crate::trace::record_pso_prewarm_effective_limit(config.threads as u64);
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue {
                jobs: BTreeMap::new(),
                next_seq: 0,
                in_flight: 0,
                shutdown: false,
                #[cfg(test)]
                parked_idle_workers: 0,
            }),
            work: Condvar::new(),
            idle: Condvar::new(),
            memory_probe: MemoryProbeCache::new(memory_probe, probe_interval),
            throttle_poll_interval,
            configured_threads: config.threads,
            heavy_gate: Arc::clone(&heavy_gate),
            host,
            reaper,
            capacity: config.queue_capacity.max(1),
            #[cfg(test)]
            last_effective_limit: std::sync::atomic::AtomicUsize::new(config.threads),
        });
        let weak_shared = Arc::downgrade(&shared);
        heavy_gate.register_wake(Arc::new(move || {
            if let Some(s) = weak_shared.upgrade() {
                s.work.notify_all();
            }
        }));
        Self {
            shared,
            threads: config.threads,
            workers_started: AtomicBool::new(false),
            workers: Mutex::new(Vec::new()),
        }
    }

    /// Whether prewarm is enabled (`NYXIA_PIPELINE_PREWARM_THREADS` is not `0`).
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn enabled(&self) -> bool {
        self.threads > 0
    }

    /// Whether the pool's target host supports native [`PrimitiveTopology::RectList`].
    #[must_use]
    pub(crate) fn supports_rect_list(&self) -> bool {
        self.shared.host.features().rect_list
    }

    /// Queue `target` with priority `rank` (lower runs first, ties in submission order).
    ///
    /// Never blocks and never compiles on the caller's thread.
    pub(crate) fn enqueue(&self, rank: u32, target: PrewarmTarget) -> EnqueueOutcome {
        let raw_bytecode_bytes = target.raw_bytecode_bytes();
        let is_speculative = rank == RANK_BACKGROUND;
        self.enqueue_internal(rank, target, raw_bytecode_bytes, is_speculative)
    }

    #[cfg(test)]
    pub(crate) fn enqueue_with_meta(
        &self,
        rank: u32,
        target: PrewarmTarget,
        raw_bytecode_bytes: u32,
        is_speculative: bool,
    ) -> EnqueueOutcome {
        self.enqueue_internal(rank, target, raw_bytecode_bytes, is_speculative)
    }

    fn enqueue_internal(
        &self,
        rank: u32,
        target: PrewarmTarget,
        raw_bytecode_bytes: u32,
        is_speculative: bool,
    ) -> EnqueueOutcome {
        if target.is_ready() {
            crate::trace::record_pso_prewarm_deduped_or_already_ready();
            return EnqueueOutcome::AlreadyReady;
        }
        if self.threads == 0 {
            crate::trace::record_pso_prewarm_dropped();
            return EnqueueOutcome::Dropped;
        }
        let (outcome, evicted, depth) = {
            let mut q = self.shared.lock();
            if q.shutdown {
                drop(q);
                crate::trace::record_pso_prewarm_dropped();
                return EnqueueOutcome::Dropped;
            }
            let seq = q.next_seq;
            q.next_seq = q.next_seq.wrapping_add(1);
            let mut evicted = None;
            let mut outcome = EnqueueOutcome::Queued;
            if q.jobs.len() >= self.shared.capacity {
                // Evict the lowest-priority job only for a strictly better newcomer.
                let worst_rank = q.jobs.last_key_value().map(|((r, _), _)| *r);
                if worst_rank.is_some_and(|worst| rank < worst) {
                    evicted = q.jobs.pop_last().map(|(_, job)| job.target);
                    outcome = EnqueueOutcome::QueuedEvictedWorse;
                } else {
                    drop(q);
                    crate::trace::record_pso_prewarm_dropped();
                    return EnqueueOutcome::Dropped;
                }
            }
            q.jobs.insert(
                (rank, seq),
                PrewarmJob {
                    target,
                    raw_bytecode_bytes,
                    is_speculative,
                },
            );
            let depth = q.jobs.len() as u64;
            (outcome, evicted, depth)
        };
        crate::trace::record_pso_prewarm_queue_depth(depth);
        crate::trace::record_pso_prewarm_enqueued();
        if evicted.is_some() {
            crate::trace::record_pso_prewarm_dropped();
        }
        // Drop the evicted job's template references outside the queue lock.
        drop(evicted);
        self.shared.work.notify_one();
        self.ensure_workers();
        outcome
    }

    fn ensure_workers(&self) {
        if self.workers_started.swap(true, Ordering::AcqRel) {
            return;
        }
        let mut workers = self.workers.lock().unwrap_or_else(|p| p.into_inner());
        for i in 0..self.threads {
            let shared = Arc::clone(&self.shared);
            // Prewarm is best effort: a failed spawn just leaves fewer workers.
            if let Ok(handle) = std::thread::Builder::new()
                .name(format!("nyxia-pso-prewarm-{i}"))
                .spawn(move || {
                    lower_current_thread_priority();
                    shared.worker_loop();
                })
            {
                workers.push(handle);
            }
        }
    }

    /// Discard queued jobs and join every worker. Idempotent; a worker finishes only the job it is
    /// already running.
    pub(crate) fn shutdown(&self) {
        let discarded = {
            let mut q = self.shared.lock();
            q.shutdown = true;
            std::mem::take(&mut q.jobs)
        };
        self.shared.work.notify_all();
        self.shared.idle.notify_all();
        drop(discarded);
        let handles = std::mem::take(&mut *self.workers.lock().unwrap_or_else(|p| p.into_inner()));
        let current = std::thread::current().id();
        for handle in handles {
            if handle.thread().id() != current {
                let _ = handle.join();
            }
        }
    }

    /// Number of queued (not yet running) jobs.
    #[cfg(test)]
    pub(crate) fn queue_len(&self) -> usize {
        self.shared.lock().jobs.len()
    }

    /// Wait until this pool's last sampled worker limit equals `expected`.
    #[cfg(test)]
    pub(crate) fn wait_effective_limit(&self, expected: usize, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            let limit = self
                .shared
                .last_effective_limit
                .load(std::sync::atomic::Ordering::SeqCst);
            if limit == expected {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Number of live worker threads.
    #[cfg(test)]
    pub(crate) fn worker_count(&self) -> usize {
        self.workers.lock().unwrap().len()
    }

    /// Pop the next job without any worker (deterministic ordering tests).
    #[cfg(test)]
    pub(crate) fn pop_next_for_test(&self) -> Option<PrewarmTarget> {
        self.shared
            .lock()
            .jobs
            .pop_first()
            .map(|(_, job)| job.target)
    }

    /// Block until the queue is empty, no job is running, and every spawned worker has returned to
    /// the empty-queue idle wait (guaranteeing no worker retains a stale sampled throttle limit
    /// across phase transitions), or `timeout` elapses.
    #[cfg(test)]
    pub(crate) fn wait_idle(&self, timeout: std::time::Duration) -> bool {
        let expected_workers = self.workers.lock().unwrap_or_else(|p| p.into_inner()).len();
        let deadline = std::time::Instant::now() + timeout;
        let mut woke_throttled = false;
        let mut q = self.shared.lock();
        while !(q.jobs.is_empty()
            && q.in_flight == 0
            && (q.shutdown || q.parked_idle_workers >= expected_workers))
        {
            if q.jobs.is_empty() && q.in_flight == 0 && !q.shutdown && !woke_throttled {
                woke_throttled = true;
                self.shared.work.notify_all();
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                return false;
            }
            q = self
                .shared
                .idle
                .wait_timeout(q, deadline - now)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
        true
    }
}

impl Drop for PipelinePrewarmPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(avail_phys_bytes: u64, avail_commit_bytes: Option<u64>) -> SystemMemorySnapshot {
        SystemMemorySnapshot {
            total_phys_bytes: 32 * GIB,
            avail_phys_bytes,
            avail_commit_bytes,
        }
    }

    fn normal_snapshot() -> SystemMemorySnapshot {
        snapshot(16 * GIB, Some(24 * GIB))
    }

    fn fixed_probe(value: Option<SystemMemorySnapshot>) -> MemoryProbeFn {
        Arc::new(move || value)
    }

    #[test]
    fn default_threads_for_cpu_and_ram_caps_by_tier_and_fails_open() {
        let cases = [
            // 32 GiB host with 16 CPUs starts at 4 workers.
            (16, Some(32 * GIB), 4),
            // <= 16 GiB caps at 2.
            (16, Some(16 * GIB), 2),
            (16, Some(8 * GIB), 2),
            // CPU bound still wins when below the RAM cap.
            (4, Some(16 * GIB), 1),
            (0, Some(32 * GIB), 1),
            // Upper boundary of 36 GiB tier.
            (16, Some(36 * GIB), 4),
            (16, Some(36 * GIB + 1), 8),
            // 64 GiB caps at 8.
            (16, Some(64 * GIB), 8),
            (20, Some(64 * GIB), 8),
            // > 64 GiB caps at MAX_THREADS (16), so 16 CPUs -> cpu_default (12), 24 CPUs -> 16.
            (16, Some(128 * GIB), 12),
            (24, Some(128 * GIB), 16),
            // Unknown total RAM falls back to the CPU default.
            (16, None, 12),
            (20, None, 16),
            (6, None, 2),
        ];
        for (cpus, ram, expected) in cases {
            assert_eq!(
                default_threads_for_cpu_and_ram(cpus, ram),
                expected,
                "cpus={cpus}, ram={ram:?} should default to {expected}"
            );
        }
    }

    #[test]
    fn effective_worker_limit_transitions_and_linux_commit_none() {
        let normal = snapshot(16 * GIB, Some(24 * GIB));
        let mod_phys = snapshot(6 * GIB - 1, Some(24 * GIB));
        let mod_commit = snapshot(16 * GIB, Some(8 * GIB - 1));
        let high_phys = snapshot(3 * GIB - 1, Some(24 * GIB));
        let high_commit = snapshot(16 * GIB, Some(4 * GIB - 1));
        let crit_phys = snapshot(THROTTLE_CRITICAL_AVAIL_PHYS_BYTES - 1, Some(24 * GIB));
        let crit_commit = snapshot(16 * GIB, Some(2 * GIB - 1));

        // 4 -> 2 -> 1 -> 0 -> 4 transitions on both phys RAM and Windows commit.
        assert_eq!(effective_worker_limit(Some(normal), 4), 4);
        assert_eq!(effective_worker_limit(Some(mod_phys), 4), 2);
        assert_eq!(effective_worker_limit(Some(mod_commit), 4), 2);
        assert_eq!(effective_worker_limit(Some(high_phys), 4), 1);
        assert_eq!(effective_worker_limit(Some(high_commit), 4), 1);
        assert_eq!(effective_worker_limit(Some(crit_phys), 4), 0);
        assert_eq!(effective_worker_limit(Some(crit_commit), 4), 0);
        assert_eq!(effective_worker_limit(Some(normal), 4), 4);

        // Exact lower boundary values stay in the less-severe tier.
        assert_eq!(
            effective_worker_limit(Some(snapshot(6 * GIB, Some(8 * GIB))), 4),
            4
        );
        assert_eq!(
            effective_worker_limit(Some(snapshot(3 * GIB, Some(4 * GIB))), 4),
            2
        );
        assert_eq!(
            effective_worker_limit(
                Some(snapshot(THROTTLE_CRITICAL_AVAIL_PHYS_BYTES, Some(2 * GIB))),
                4
            ),
            1
        );

        // Linux (`avail_commit_bytes: None`) throttles on `avail_phys_bytes` alone.
        assert_eq!(effective_worker_limit(Some(snapshot(16 * GIB, None)), 4), 4);
        assert_eq!(effective_worker_limit(Some(snapshot(5 * GIB, None)), 4), 2);
        assert_eq!(effective_worker_limit(Some(snapshot(2 * GIB, None)), 4), 1);
        assert_eq!(effective_worker_limit(Some(snapshot(1 * GIB, None)), 4), 0);

        // Probe failure fails open; configured 0 stays 0.
        assert_eq!(effective_worker_limit(None, 4), 4);
        assert_eq!(effective_worker_limit(None, 12), 12);
        assert_eq!(effective_worker_limit(None, 0), 0);
        assert_eq!(effective_worker_limit(Some(normal), 0), 0);

        // Explicit higher configured counts still throttle dynamically under pressure.
        assert_eq!(effective_worker_limit(Some(normal), 12), 12);
        assert_eq!(effective_worker_limit(Some(mod_phys), 12), 2);
        assert_eq!(effective_worker_limit(Some(high_phys), 12), 1);
        assert_eq!(effective_worker_limit(Some(crit_phys), 12), 0);
    }

    #[test]
    fn explicit_env_bypasses_static_ram_cap_but_default_uses_it() {
        assert_eq!(
            parse_prewarm_threads_setting(None),
            ParsedPrewarmThreads::Default
        );
        assert_eq!(
            parse_prewarm_threads_setting(Some("bogus")),
            ParsedPrewarmThreads::Default
        );
        assert_eq!(
            parse_prewarm_threads_setting(Some("12")),
            ParsedPrewarmThreads::Explicit(12)
        );
        assert_eq!(
            parse_prewarm_threads_setting(Some("999")),
            ParsedPrewarmThreads::Explicit(MAX_THREADS)
        );

        // On a 16-CPU / 16-GiB host, unset/invalid falls back to RAM cap (2); 32 GiB -> 4.
        assert_eq!(resolve_prewarm_threads(None, 16, Some(16 * GIB)), 2);
        assert_eq!(
            resolve_prewarm_threads(Some("invalid"), 16, Some(32 * GIB)),
            4
        );
        // Explicit override bypasses the static RAM tier cap (still clamped to MAX_THREADS).
        assert_eq!(resolve_prewarm_threads(Some("12"), 16, Some(16 * GIB)), 12);
        assert_eq!(
            resolve_prewarm_threads(Some("99"), 16, Some(16 * GIB)),
            MAX_THREADS
        );
        assert_eq!(resolve_prewarm_threads(Some("0"), 16, Some(32 * GIB)), 0);
    }

    #[test]
    fn parse_linux_meminfo_extracts_phys_and_leaves_commit_none() {
        let sample = "\
MemTotal:       33554432 kB
MemFree:         2097152 kB
MemAvailable:    8388608 kB
SwapTotal:       4194304 kB
";
        assert_eq!(
            parse_linux_meminfo(sample),
            Some(SystemMemorySnapshot {
                total_phys_bytes: 32 * GIB,
                avail_phys_bytes: 8 * GIB,
                avail_commit_bytes: None,
            })
        );
        assert_eq!(parse_linux_meminfo("MemTotal: 1024 kB\n"), None);
        assert_eq!(
            parse_linux_meminfo("MemTotal: 1024 MB\nMemAvailable: 512 kB\n"),
            None
        );
    }

    #[test]
    fn memory_probe_cache_rate_limits_samples() {
        use std::sync::atomic::AtomicUsize;

        let calls = Arc::new(AtomicUsize::new(0));
        let calls_clone = Arc::clone(&calls);
        let cache = MemoryProbeCache::new(
            Arc::new(move || {
                calls_clone.fetch_add(1, Ordering::SeqCst);
                Some(normal_snapshot())
            }),
            Duration::from_millis(200),
        );
        for _ in 0..5 {
            assert_eq!(cache.sample(), Some(normal_snapshot()));
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1, "cached within interval");
    }

    /// Releases the current gate on drop.
    struct ReleaseGateOnDrop(Arc<Mutex<Arc<Gate>>>);

    impl Drop for ReleaseGateOnDrop {
        fn drop(&mut self) {
            self.0.lock().unwrap_or_else(|p| p.into_inner()).release();
        }
    }

    #[test]
    fn live_throttle_transitions_4_to_2_to_1_to_0_to_4_and_demand_unaffected() {
        let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let fx = Fixture::new();
        let active_gate = Arc::new(Mutex::new(Gate::new()));
        let (entered_tx, entered_rx) = mpsc::channel::<u32>();
        let entered_tx = Mutex::new(entered_tx);
        let hook_gate = Arc::clone(&active_gate);
        *fx.host.compute_create_hook.lock().unwrap() = Some(Arc::new(move |marker| {
            // Marker 99 is the on-demand bind executed while prewarm is paused at 0.
            if marker == 99 {
                return;
            }
            let gate = Arc::clone(&hook_gate.lock().unwrap());
            let _ = entered_tx.lock().unwrap().send(marker);
            gate.wait();
        }));

        let probe_state = Arc::new(Mutex::new(Some(normal_snapshot())));
        let probe_reader = Arc::clone(&probe_state);
        let pool = PipelinePrewarmPool::new_with_probe(
            Arc::clone(&fx.host_arc),
            Arc::clone(&fx.reaper),
            PrewarmConfig {
                threads: 4,
                queue_capacity: 16,
            },
            Arc::new(move || *probe_reader.lock().unwrap()),
            Duration::ZERO,
            Duration::from_millis(15),
        );
        // Declared after `pool` so a failed assertion unblocks its workers before the pool joins
        // them, instead of hanging the suite.
        let _release_on_unwind = ReleaseGateOnDrop(Arc::clone(&active_gate));

        let reset_gate = || {
            let new_gate = Gate::new();
            let old = std::mem::replace(&mut *active_gate.lock().unwrap(), Arc::clone(&new_gate));
            old.release();
            new_gate
        };

        // Phase 1: Normal -> 4 concurrent workers.
        for marker in 1..=4 {
            assert_eq!(
                pool.enqueue(0, compute_job(&fx, marker)),
                EnqueueOutcome::Queued
            );
        }
        for _ in 0..4 {
            entered_rx
                .recv_timeout(TIMEOUT)
                .expect("all 4 workers entered under normal headroom");
        }
        assert!(pool.wait_effective_limit(4, TIMEOUT));
        active_gate.lock().unwrap().release();
        assert!(pool.wait_idle(TIMEOUT));

        // Phase 2: Moderate -> capped at 2 concurrent workers.
        let gate2 = reset_gate();
        *probe_state.lock().unwrap() = Some(snapshot(5 * GIB, Some(24 * GIB)));
        for marker in 10..=13 {
            assert_eq!(
                pool.enqueue(0, compute_job(&fx, marker)),
                EnqueueOutcome::Queued
            );
        }
        for _ in 0..2 {
            entered_rx
                .recv_timeout(TIMEOUT)
                .expect("2 workers entered under moderate pressure");
        }
        assert!(
            entered_rx.recv_timeout(Duration::from_millis(120)).is_err(),
            "third worker must stay throttled at limit=2"
        );
        assert_eq!(pool.queue_len(), 2);
        assert!(pool.wait_effective_limit(2, TIMEOUT));
        gate2.release();
        assert!(pool.wait_idle(TIMEOUT));
        for _ in 0..2 {
            entered_rx
                .recv_timeout(TIMEOUT)
                .expect("remaining 2 jobs completed after release");
        }

        // Phase 3: High -> capped at 1 concurrent worker.
        let gate3 = reset_gate();
        *probe_state.lock().unwrap() = Some(snapshot(2 * GIB, Some(24 * GIB)));
        for marker in 20..=23 {
            assert_eq!(
                pool.enqueue(0, compute_job(&fx, marker)),
                EnqueueOutcome::Queued
            );
        }
        entered_rx
            .recv_timeout(TIMEOUT)
            .expect("1 worker entered under high pressure");
        assert!(
            entered_rx.recv_timeout(Duration::from_millis(120)).is_err(),
            "second worker must stay throttled at limit=1"
        );
        assert_eq!(pool.queue_len(), 3);
        assert!(pool.wait_effective_limit(1, TIMEOUT));
        gate3.release();
        assert!(pool.wait_idle(TIMEOUT));
        for _ in 0..3 {
            entered_rx
                .recv_timeout(TIMEOUT)
                .expect("remaining 3 jobs completed after release");
        }

        // Phase 4: Critical -> paused at 0; on-demand compilation proceeds unaffected.
        let gate4 = reset_gate();
        let waits_before = crate::trace::snapshot_gpu_execution_milestones()
            .pso
            .prewarm_throttled_waits;
        *probe_state.lock().unwrap() = Some(snapshot(GIB, Some(24 * GIB)));
        assert_eq!(
            pool.enqueue(0, compute_job(&fx, 30)),
            EnqueueOutcome::Queued
        );
        assert_eq!(
            pool.enqueue(0, compute_job(&fx, 31)),
            EnqueueOutcome::Queued
        );
        assert!(
            entered_rx.recv_timeout(Duration::from_millis(120)).is_err(),
            "no prewarm job may dequeue while paused at limit=0"
        );
        assert_eq!(pool.queue_len(), 2);
        assert!(pool.wait_effective_limit(0, TIMEOUT));
        let wait_deadline = Instant::now() + TIMEOUT;
        while crate::trace::snapshot_gpu_execution_milestones()
            .pso
            .prewarm_throttled_waits
            <= waits_before
        {
            assert!(
                Instant::now() < wait_deadline,
                "throttled_waits must increment while parked at 0"
            );
            std::thread::sleep(Duration::from_millis(5));
        }

        let demand_tmpl = Arc::new(fx.compute(99, None));
        demand_tmpl
            .get_or_create_owned(&fx.host_arc, &fx.reaper)
            .expect("on-demand compilation succeeds while prewarm is paused");
        assert!(demand_tmpl.is_materialized());

        // Phase 5: Recovery to normal -> limit returns to 4 and queued jobs drain.
        *probe_state.lock().unwrap() = Some(normal_snapshot());
        for _ in 0..2 {
            entered_rx
                .recv_timeout(TIMEOUT)
                .expect("queued jobs resume after memory recovers");
        }
        assert!(pool.wait_effective_limit(4, TIMEOUT));
        gate4.release();
        assert!(pool.wait_idle(TIMEOUT));
    }

    #[test]
    fn shutdown_while_parked_at_zero_exits_promptly() {
        let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let fx = Fixture::new();
        let before = crate::trace::snapshot_gpu_execution_milestones().pso;
        let pool = Arc::new(PipelinePrewarmPool::new_with_probe(
            Arc::clone(&fx.host_arc),
            Arc::clone(&fx.reaper),
            PrewarmConfig {
                threads: 4,
                queue_capacity: 8,
            },
            fixed_probe(Some(snapshot(GIB, Some(GIB)))),
            Duration::ZERO,
            Duration::from_millis(500),
        ));
        for marker in 1..=3 {
            assert_eq!(
                pool.enqueue(0, compute_job(&fx, marker)),
                EnqueueOutcome::Queued
            );
        }
        // Wait until at least one worker has parked on the critical limit.
        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::trace::snapshot_gpu_execution_milestones()
            .pso
            .prewarm_throttled_waits
            <= before.prewarm_throttled_waits
        {
            assert!(Instant::now() < deadline, "worker did not park at limit=0");
            std::thread::sleep(Duration::from_millis(5));
        }

        let (done_tx, done_rx) = mpsc::channel();
        let closer = {
            let pool = Arc::clone(&pool);
            std::thread::spawn(move || {
                pool.shutdown();
                let _ = done_tx.send(());
            })
        };
        done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("shutdown wakes workers parked at limit=0 promptly");
        closer.join().unwrap();
        assert!(fx.host.compute_create_markers().is_empty());
        assert_eq!(pool.queue_len(), 0);
        assert_eq!(pool.worker_count(), 0);
    }

    #[test]
    fn probe_failure_fails_open_without_throttling() {
        let fx = Fixture::new();
        let gate = Gate::new();
        let (entered_tx, entered_rx) = mpsc::channel::<u32>();
        let entered_tx = Mutex::new(entered_tx);
        let hook_gate = Arc::clone(&gate);
        *fx.host.compute_create_hook.lock().unwrap() = Some(Arc::new(move |marker| {
            let _ = entered_tx.lock().unwrap().send(marker);
            hook_gate.wait();
        }));
        let pool = PipelinePrewarmPool::new_with_probe(
            Arc::clone(&fx.host_arc),
            Arc::clone(&fx.reaper),
            PrewarmConfig {
                threads: 4,
                queue_capacity: 8,
            },
            fixed_probe(None),
            Duration::ZERO,
            Duration::from_millis(20),
        );
        for marker in 1..=4 {
            assert_eq!(
                pool.enqueue(0, compute_job(&fx, marker)),
                EnqueueOutcome::Queued
            );
        }
        for _ in 0..4 {
            entered_rx
                .recv_timeout(TIMEOUT)
                .expect("all 4 workers run when probe returns None");
        }
        gate.release();
        assert!(pool.wait_idle(TIMEOUT));
    }

    #[test]
    fn in_flight_guard_decrements_on_unwind() {
        let fx = Fixture::new();
        let pool = PipelinePrewarmPool::new_with_probe(
            Arc::clone(&fx.host_arc),
            Arc::clone(&fx.reaper),
            PrewarmConfig {
                threads: 1,
                queue_capacity: 4,
            },
            fixed_probe(Some(normal_snapshot())),
            Duration::ZERO,
            Duration::from_millis(20),
        );
        pool.shared.lock().in_flight = 1;
        let shared = Arc::clone(&pool.shared);
        let res = std::panic::catch_unwind(AssertUnwindSafe(move || {
            let _guard = InFlightGuard(&shared);
            panic!("simulated unexpected unwind");
        }));
        assert!(res.is_err());
        assert_eq!(pool.shared.lock().in_flight, 0);
    }

    #[test]
    fn default_threads_for_reserves_headroom_and_clamps() {
        let cases = [
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 1),
            (5, 1),
            (6, 2),
            (8, 4),
            (12, 8),
            (16, 12),
            (20, 16),
            (32, 16),
        ];
        for (cores, expected) in cases {
            assert_eq!(
                default_threads_for(cores),
                expected,
                "cores={cores} should default to {expected} prewarm workers"
            );
        }
    }

    #[test]
    fn cold_compute_mode_tri_state_parser_and_policy() {
        assert_eq!(parse_prewarm_cold_compute(None), None);
        assert_eq!(parse_prewarm_cold_compute(Some("")), None);
        assert_eq!(parse_prewarm_cold_compute(Some("bogus")), None);
        assert_eq!(parse_prewarm_cold_compute(Some("0")), Some(false));
        assert_eq!(parse_prewarm_cold_compute(Some("false")), Some(false));
        assert_eq!(parse_prewarm_cold_compute(Some(" NO ")), Some(false));
        assert_eq!(parse_prewarm_cold_compute(Some("Off")), Some(false));
        assert_eq!(parse_prewarm_cold_compute(Some("1")), Some(true));
        assert_eq!(parse_prewarm_cold_compute(Some(" true ")), Some(true));
        assert_eq!(parse_prewarm_cold_compute(Some("Yes")), Some(true));
        assert_eq!(parse_prewarm_cold_compute(Some("on")), Some(true));

        assert!(should_prewarm_cold_compute(COLD_COMPUTE_AUTO, 0));
        assert!(!should_prewarm_cold_compute(COLD_COMPUTE_AUTO, 1));
        assert!(!should_prewarm_cold_compute(COLD_COMPUTE_FORCE_OFF, 0));
        assert!(!should_prewarm_cold_compute(COLD_COMPUTE_FORCE_OFF, 5));
        assert!(should_prewarm_cold_compute(COLD_COMPUTE_FORCE_ON, 0));
        assert!(should_prewarm_cold_compute(COLD_COMPUTE_FORCE_ON, 5));
    }

    #[test]
    fn env_parsers_clamp_and_fall_back() {
        assert!(parse_prewarm_threads(None) >= 1);
        assert!(parse_prewarm_threads(None) <= MAX_THREADS);
        assert_eq!(parse_prewarm_threads(Some("0")), 0);
        assert_eq!(parse_prewarm_threads(Some(" 3 ")), 3);
        assert_eq!(parse_prewarm_threads(Some("9999")), MAX_THREADS);
        assert_eq!(
            parse_prewarm_threads(Some("bogus")),
            parse_prewarm_threads(None)
        );
        assert_eq!(parse_prewarm_queue_capacity(None), DEFAULT_QUEUE_CAPACITY);
        assert_eq!(
            parse_prewarm_queue_capacity(Some("0")),
            DEFAULT_QUEUE_CAPACITY
        );
        assert_eq!(parse_prewarm_queue_capacity(Some("12")), 12);
        assert!(!parse_prewarm_mesh(None));
        assert!(!parse_prewarm_mesh(Some("0")));
        assert!(parse_prewarm_mesh(Some(" TRUE ")));
        assert!(parse_prewarm_mesh(Some("1")));
        assert_eq!(parse_prewarm_cold_compute(None), None);
        assert_eq!(parse_prewarm_cold_compute(Some("0")), Some(false));
        assert_eq!(parse_prewarm_cold_compute(Some("false")), Some(false));
        assert_eq!(parse_prewarm_cold_compute(Some("1")), Some(true));
        assert_eq!(parse_prewarm_cold_compute(Some(" true ")), Some(true));
        assert_eq!(parse_prewarm_cold_compute(Some("Yes")), Some(true));
        assert_eq!(parse_prewarm_cold_compute(Some("on")), Some(true));
    }

    use std::sync::mpsc;
    use std::time::Duration;

    use crate::mesh_compute_templates::tests::{Fixture, Gate};

    const TIMEOUT: Duration = Duration::from_secs(20);
    /// Marker of the job that parks its worker until the test releases the gate.
    const BLOCKER: u32 = 100;

    /// A pool over a fresh recording host whose compute create of marker `BLOCKER` parks until
    /// released (announcing entry on the returned channel).
    fn blocked_pool(
        fx: &Fixture,
        config: PrewarmConfig,
    ) -> (PipelinePrewarmPool, Arc<Gate>, mpsc::Receiver<()>) {
        let gate = Gate::new();
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let entered_tx = Mutex::new(entered_tx);
        let hook_gate = Arc::clone(&gate);
        *fx.host.compute_create_hook.lock().unwrap() = Some(Arc::new(move |marker| {
            if marker == BLOCKER {
                let _ = entered_tx.lock().unwrap().send(());
                hook_gate.wait();
            }
        }));
        let pool = PipelinePrewarmPool::new_with_probe(
            Arc::clone(&fx.host_arc),
            Arc::clone(&fx.reaper),
            config,
            fixed_probe(Some(normal_snapshot())),
            Duration::ZERO,
            Duration::from_millis(20),
        );
        (pool, gate, entered_rx)
    }

    fn compute_job(fx: &Fixture, marker: u32) -> PrewarmTarget {
        PrewarmTarget::Compute(Arc::new(fx.compute(marker, None)))
    }

    #[test]
    fn jobs_run_in_rank_then_submission_order() {
        let fx = Fixture::new();
        let (pool, gate, entered) = blocked_pool(
            &fx,
            PrewarmConfig {
                threads: 1,
                queue_capacity: 16,
            },
        );
        assert_eq!(pool.worker_count(), 0, "workers spawn lazily");
        assert_eq!(
            pool.enqueue(0, compute_job(&fx, BLOCKER)),
            EnqueueOutcome::Queued
        );
        entered.recv_timeout(TIMEOUT).expect("worker parked");
        // The single worker is busy: these queue up and must drain by (rank, seq).
        for (rank, marker) in [(5, 5), (1, 1), (5, 6), (3, 3), (1, 2)] {
            assert_eq!(
                pool.enqueue(rank, compute_job(&fx, marker)),
                EnqueueOutcome::Queued
            );
        }
        assert_eq!(pool.queue_len(), 5);
        gate.release();
        assert!(pool.wait_idle(TIMEOUT));
        assert_eq!(
            fx.host.compute_create_markers(),
            vec![BLOCKER, 1, 2, 3, 5, 6],
            "lowest rank first; equal ranks in submission order"
        );
    }

    #[test]
    fn pop_order_is_rank_then_sequence_without_workers() {
        let fx = Fixture::new();
        let pool = PipelinePrewarmPool::new(
            Arc::clone(&fx.host_arc),
            Arc::clone(&fx.reaper),
            PrewarmConfig {
                threads: 1,
                queue_capacity: 16,
            },
        );
        // Insert directly: no worker has started because `ensure_workers` is only reached through
        // `enqueue`, so the queue order itself can be inspected deterministically.
        {
            let mut q = pool.shared.lock();
            for (seq, (rank, marker)) in [(9u32, 9u32), (2, 2), (9, 10), (2, 3)]
                .into_iter()
                .enumerate()
            {
                q.jobs.insert(
                    (rank, seq as u64),
                    PrewarmJob {
                        target: compute_job(&fx, marker),
                        raw_bytecode_bytes: 0,
                        is_speculative: false,
                    },
                );
            }
        }
        let mut order = Vec::new();
        while let Some(PrewarmTarget::Compute(t)) = pool.pop_next_for_test() {
            order.push(t.cs_words().expect("born-resolved test template")[1]);
        }
        assert_eq!(order, vec![2, 3, 9, 10]);
    }
    #[test]
    fn bounded_queue_never_blocks_evicts_worst_and_drops_equal_or_worse() {
        let fx = Fixture::new();
        let (pool, gate, entered) = blocked_pool(
            &fx,
            PrewarmConfig {
                threads: 1,
                queue_capacity: 2,
            },
        );
        let before = crate::trace::snapshot_gpu_execution_milestones();
        assert_eq!(
            pool.enqueue(0, compute_job(&fx, BLOCKER)),
            EnqueueOutcome::Queued
        );
        entered.recv_timeout(TIMEOUT).expect("worker parked");
        assert_eq!(pool.enqueue(5, compute_job(&fx, 5)), EnqueueOutcome::Queued);
        assert_eq!(pool.enqueue(6, compute_job(&fx, 6)), EnqueueOutcome::Queued);
        // Full: strictly worse or equal-to-worst newcomers are dropped without blocking.
        assert_eq!(
            pool.enqueue(7, compute_job(&fx, 7)),
            EnqueueOutcome::Dropped
        );
        assert_eq!(
            pool.enqueue(6, compute_job(&fx, 8)),
            EnqueueOutcome::Dropped
        );
        // A strictly better newcomer evicts the lowest-priority queued job.
        assert_eq!(
            pool.enqueue(1, compute_job(&fx, 1)),
            EnqueueOutcome::QueuedEvictedWorse
        );
        assert_eq!(pool.queue_len(), 2);
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert!(delta.pso.prewarm_dropped >= 3, "2 drops + 1 eviction");
        assert!(delta.pso.prewarm_enqueued >= 4);

        gate.release();
        assert!(pool.wait_idle(TIMEOUT));
        assert_eq!(fx.host.compute_create_markers(), vec![BLOCKER, 1, 5]);
    }

    #[test]
    fn prewarm_and_demand_bind_coalesce_into_one_compile() {
        let fx = Fixture::new();
        let (pool, gate, entered) = blocked_pool(
            &fx,
            PrewarmConfig {
                threads: 2,
                queue_capacity: 8,
            },
        );
        let tmpl = Arc::new(fx.compute(BLOCKER, None));
        let before = crate::trace::snapshot_gpu_execution_milestones();
        assert_eq!(
            pool.enqueue(0, PrewarmTarget::Compute(Arc::clone(&tmpl))),
            EnqueueOutcome::Queued
        );
        entered
            .recv_timeout(TIMEOUT)
            .expect("prewarm leader entered");

        // A demand bind racing the in-flight prewarm waits for it instead of compiling again.
        let demand = {
            let tmpl = Arc::clone(&tmpl);
            let host = Arc::clone(&fx.host_arc);
            let reaper = Arc::clone(&fx.reaper);
            std::thread::spawn(move || tmpl.get_or_create_owned(&host, &reaper).map(|o| o.id()))
        };
        // A second prewarm request for the same template also coalesces.
        assert_eq!(
            pool.enqueue(0, PrewarmTarget::Compute(Arc::clone(&tmpl))),
            EnqueueOutcome::Queued
        );
        std::thread::sleep(Duration::from_millis(100));
        gate.release();
        let id = demand.join().unwrap().expect("demand bind");
        assert!(pool.wait_idle(TIMEOUT));

        assert_eq!(
            fx.host.compute_create_markers(),
            vec![BLOCKER],
            "prewarm + demand bind + duplicate prewarm compile exactly once"
        );
        assert_eq!(tmpl.materialized_id(), Some(id));
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert!(delta.pso.prewarm_completed >= 1);
        assert!(delta.pso.prewarm_deduped_or_already_ready >= 1);

        // Once ready, further prewarm requests are not even queued.
        assert_eq!(
            pool.enqueue(0, PrewarmTarget::Compute(tmpl)),
            EnqueueOutcome::AlreadyReady
        );
    }

    #[test]
    fn failed_prewarm_is_counted_and_a_later_demand_bind_retries() {
        let fx = Fixture::new();
        let pool = PipelinePrewarmPool::new(
            Arc::clone(&fx.host_arc),
            Arc::clone(&fx.reaper),
            PrewarmConfig {
                threads: 1,
                queue_capacity: 4,
            },
        );
        let tmpl = Arc::new(fx.compute(4, None));
        fx.host.fail_compute.store(true, Ordering::SeqCst);
        let before = crate::trace::snapshot_gpu_execution_milestones();
        pool.enqueue(0, PrewarmTarget::Compute(Arc::clone(&tmpl)));
        assert!(pool.wait_idle(TIMEOUT));
        assert!(!tmpl.is_materialized());
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert!(delta.pso.prewarm_failed >= 1);

        fx.host.fail_compute.store(false, Ordering::SeqCst);
        tmpl.get_or_create_owned(&fx.host_arc, &fx.reaper)
            .expect("demand bind retries and succeeds");
        assert!(tmpl.is_materialized());
    }

    #[test]
    fn workers_spawn_lazily_and_stay_bounded() {
        let fx = Fixture::new();
        let pool = PipelinePrewarmPool::new(
            Arc::clone(&fx.host_arc),
            Arc::clone(&fx.reaper),
            PrewarmConfig {
                threads: 3,
                queue_capacity: 8,
            },
        );
        assert!(pool.enabled());
        assert_eq!(pool.worker_count(), 0);
        for marker in 1..=6 {
            pool.enqueue(0, compute_job(&fx, marker));
        }
        assert_eq!(
            pool.worker_count(),
            3,
            "exactly the configured worker count"
        );
        assert!(pool.wait_idle(TIMEOUT));
        assert_eq!(fx.host.compute_create_markers().len(), 6);
    }

    #[test]
    fn disabled_pool_drops_everything_and_never_spawns() {
        let fx = Fixture::new();
        let pool = PipelinePrewarmPool::new(
            Arc::clone(&fx.host_arc),
            Arc::clone(&fx.reaper),
            PrewarmConfig {
                threads: 0,
                queue_capacity: 8,
            },
        );
        assert!(!pool.enabled());
        assert_eq!(
            pool.enqueue(0, compute_job(&fx, 1)),
            EnqueueOutcome::Dropped
        );
        assert_eq!(pool.worker_count(), 0);
        assert_eq!(pool.queue_len(), 0);
        assert!(fx.host.compute_create_markers().is_empty());
    }

    #[test]
    fn shutdown_discards_queued_jobs_joins_workers_and_rejects_new_ones() {
        let fx = Fixture::new();
        let (pool, gate, entered) = blocked_pool(
            &fx,
            PrewarmConfig {
                threads: 1,
                queue_capacity: 8,
            },
        );
        let pool = Arc::new(pool);
        pool.enqueue(0, compute_job(&fx, BLOCKER));
        entered.recv_timeout(TIMEOUT).expect("worker parked");
        for marker in 1..=3 {
            pool.enqueue(1, compute_job(&fx, marker));
        }
        assert_eq!(pool.queue_len(), 3);

        let (done_tx, done_rx) = mpsc::channel();
        let closer = {
            let pool = Arc::clone(&pool);
            std::thread::spawn(move || {
                pool.shutdown();
                let _ = done_tx.send(());
            })
        };
        // The worker is parked inside a compile: shutdown waits for that one job only.
        assert!(done_rx.recv_timeout(Duration::from_millis(150)).is_err());
        gate.release();
        done_rx
            .recv_timeout(TIMEOUT)
            .expect("shutdown completes once the running job finishes");
        closer.join().unwrap();

        assert_eq!(
            fx.host.compute_create_markers(),
            vec![BLOCKER],
            "queued jobs are discarded, never run"
        );
        assert_eq!(pool.queue_len(), 0);
        assert_eq!(pool.worker_count(), 0);
        assert_eq!(
            pool.enqueue(0, compute_job(&fx, 9)),
            EnqueueOutcome::Dropped,
            "no new work after shutdown"
        );
        // Idempotent.
        pool.shutdown();
    }

    #[test]
    fn graphics_and_mesh_targets_materialize_through_the_same_path() {
        let fx = Fixture::new();
        let pool = PipelinePrewarmPool::new(
            Arc::clone(&fx.host_arc),
            Arc::clone(&fx.reaper),
            PrewarmConfig {
                threads: 1,
                queue_capacity: 8,
            },
        );
        let mesh = Arc::new(fx.mesh(1));
        pool.enqueue(0, PrewarmTarget::Mesh(Arc::clone(&mesh)));
        let gfx = Arc::new(crate::pipeline::GraphicsPipelineTemplate::new(
            fx.rs,
            Arc::new(vec![0x0723_0203, 1]),
            Arc::new(vec![0x0723_0203, 2]),
            Vec::new(),
            Vec::new(),
            vec![gantry_host_api::pipeline::RenderTargetState::new(
                gantry_host_api::resource::Format::R8G8B8A8Unorm,
            )],
            None,
            gantry_host_api::pipeline::DepthState::default(),
            gantry_host_api::pipeline::RasterState::default(),
            1,
            PrimitiveTopology::TriangleList,
            None,
            None,
            crate::pipeline::GraphicsVariantCache::new(),
            None,
        ));
        pool.enqueue(
            0,
            PrewarmTarget::Graphics(Arc::clone(&gfx), PrimitiveTopology::LineList),
        );
        assert!(pool.wait_idle(TIMEOUT));
        assert!(mesh.is_materialized());
        assert!(gfx.is_variant_materialized(PrimitiveTopology::LineList));
        assert!(!gfx.is_variant_materialized(PrimitiveTopology::TriangleList));
        assert_eq!(fx.host.mesh_create_count(), 1);
    }

    #[test]
    fn device_drop_joins_prewarm_workers_without_hanging() {
        let fx = Fixture::new();
        let gate = Gate::new();
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let entered_tx = Mutex::new(entered_tx);
        let hook_gate = Arc::clone(&gate);
        *fx.host.compute_create_hook.lock().unwrap() = Some(Arc::new(move |_| {
            let _ = entered_tx.lock().unwrap().send(());
            hook_gate.wait();
        }));
        let dev = crate::create_device(Arc::clone(&fx.host_arc));
        let tmpl = Arc::new(fx.compute(1, None));
        // The device pool materializes through the device's own host.
        let outcome = dev
            .state
            .prewarm
            .enqueue(0, PrewarmTarget::Compute(Arc::clone(&tmpl)));
        if outcome == EnqueueOutcome::Dropped {
            // `NYXIA_PIPELINE_PREWARM_THREADS=0` in the environment: nothing to verify.
            return;
        }
        entered_rx
            .recv_timeout(TIMEOUT)
            .expect("device worker parked in a compile");

        // The worker is parked inside a compile: dropping the device must wait for that job
        // (joining the worker) and then return instead of hanging or abandoning the thread.
        let releaser = {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(150));
                gate.release();
            })
        };
        let started = std::time::Instant::now();
        drop(dev);
        assert!(
            started.elapsed() >= Duration::from_millis(100),
            "drop joined the worker that was mid-compile"
        );
        releaser.join().unwrap();
        assert!(tmpl.is_materialized(), "the running job finished");
    }

    #[test]
    fn pool_telemetry_records_worker_count_active_peak_busy_us_and_queue_depth() {
        let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let fx = Fixture::new();
        let gate = Gate::new();
        let (entered_tx, entered_rx) = mpsc::channel::<u32>();
        let entered_tx = Mutex::new(entered_tx);
        let hook_gate = Arc::clone(&gate);
        *fx.host.compute_create_hook.lock().unwrap() = Some(Arc::new(move |marker| {
            if marker == 1 || marker == 2 {
                let _ = entered_tx.lock().unwrap().send(marker);
                hook_gate.wait();
            }
        }));
        let before = crate::trace::snapshot_gpu_execution_milestones().pso;
        let pool = PipelinePrewarmPool::new_with_probe(
            Arc::clone(&fx.host_arc),
            Arc::clone(&fx.reaper),
            PrewarmConfig {
                threads: 2,
                queue_capacity: 16,
            },
            fixed_probe(Some(normal_snapshot())),
            Duration::ZERO,
            Duration::from_millis(20),
        );
        // Enqueue 2 blocking jobs so both workers stay active, then 3 queued jobs to drive depth.
        assert_eq!(pool.enqueue(0, compute_job(&fx, 1)), EnqueueOutcome::Queued);
        assert_eq!(pool.enqueue(0, compute_job(&fx, 2)), EnqueueOutcome::Queued);
        entered_rx
            .recv_timeout(TIMEOUT)
            .expect("first worker parked");
        entered_rx
            .recv_timeout(TIMEOUT)
            .expect("second worker parked");
        for marker in 3..=5 {
            assert_eq!(
                pool.enqueue(1, compute_job(&fx, marker)),
                EnqueueOutcome::Queued
            );
        }
        std::thread::sleep(Duration::from_millis(20));
        gate.release();
        assert!(pool.wait_idle(TIMEOUT));
        let delta = crate::trace::snapshot_gpu_execution_milestones()
            .pso
            .saturating_sub(before);
        assert!(delta.prewarm_active_workers_peak >= 2);
        assert!(delta.prewarm_queue_depth_peak >= 3);
        assert!(delta.prewarm_worker_busy_us_total >= 15_000);
        // Configured gauge matches the pool we created (unless another parallel test overwrote it
        // after `new`, so just verify it is non-zero).
        assert!(delta.prewarm_worker_count > 0);
    }

    #[test]
    fn first_bind_blocked_guest_distinguishes_ready_prewarm_demand_and_inflight_waiter() {
        use crate::pipeline_lead_time::{
            LeadTimeMaterializeKind, LeadTimeStage, PsoLeadTimeConfig, PsoLeadTimeTracker,
            TemplateTelemetry,
        };

        let fx = Fixture::new();
        let tracker = Arc::new(PsoLeadTimeTracker::new(PsoLeadTimeConfig::default()));
        let gate = Arc::new(HeavyCompileGate::new(HeavyCompileGateConfig::default()));
        tracker.attach_heavy_gate(&gate);
        let pool = PipelinePrewarmPool::new_with_probe_and_gate(
            Arc::clone(&fx.host_arc),
            Arc::clone(&fx.reaper),
            PrewarmConfig {
                threads: 2,
                queue_capacity: 16,
            },
            Arc::clone(&gate),
            fixed_probe(Some(normal_snapshot())),
            Duration::ZERO,
            Duration::from_millis(10),
        );

        let make_compute = |marker: u32, raw_bytes: u32| {
            let meta =
                tracker.register_created(LeadTimeStage::Compute, [marker as u8; 32], raw_bytes);
            Arc::new(fx.compute(marker, None).with_telemetry(TemplateTelemetry {
                tracker: Arc::clone(&tracker),
                meta,
                heavy_gate: Arc::clone(&gate),
            }))
        };

        // 1. Prewarm completes before first bind -> blocked_guest == false.
        let t_ready = make_compute(1, 512);
        assert_eq!(
            pool.enqueue(0, PrewarmTarget::Compute(Arc::clone(&t_ready))),
            EnqueueOutcome::Queued
        );
        assert!(pool.wait_idle(TIMEOUT));
        t_ready
            .get_or_create_owned(&fx.host_arc, &fx.reaper)
            .expect("ready hit");

        // 2. Pure demand compile -> blocked_guest == true.
        let t_demand = make_compute(2, 512);
        t_demand
            .get_or_create_owned(&fx.host_arc, &fx.reaper)
            .expect("demand compile");

        // 3. Coalesced demand waiter joining an in-flight prewarm -> blocked_guest == true.
        let compile_gate = Gate::new();
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let entered_tx = Mutex::new(entered_tx);
        let hook_gate = Arc::clone(&compile_gate);
        *fx.host.compute_create_hook.lock().unwrap() = Some(Arc::new(move |marker| {
            if marker == 3 {
                let _ = entered_tx.lock().unwrap().send(());
                hook_gate.wait();
            }
        }));
        let t_wait = make_compute(3, 512);
        assert_eq!(
            pool.enqueue(0, PrewarmTarget::Compute(Arc::clone(&t_wait))),
            EnqueueOutcome::Queued
        );
        entered_rx
            .recv_timeout(TIMEOUT)
            .expect("prewarm entered marker 3");
        let waiter = {
            let t = Arc::clone(&t_wait);
            let h = Arc::clone(&fx.host_arc);
            let r = Arc::clone(&fx.reaper);
            std::thread::spawn(move || t.get_or_create_owned(&h, &r).expect("waiter ok"))
        };
        // Give the waiter thread a moment to join the in-flight slot before releasing the compile.
        std::thread::sleep(Duration::from_millis(25));
        compile_gate.release();
        waiter.join().unwrap();
        assert!(pool.wait_idle(TIMEOUT));

        let snap = tracker.snapshot();
        assert_eq!(snap.first_bound_by_stage.compute, 3);
        assert_eq!(
            snap.prewarm_ready_hits, 1,
            "only the already-ready prewarm hit"
        );
        assert_eq!(
            snap.blocked_guest_count, 2,
            "both pure demand and in-flight prewarm waiter must report blocked_guest=true"
        );
        let by_seq: std::collections::HashMap<u64, _> = snap
            .top_slow_first_binds
            .iter()
            .map(|r| (r.create_seq, r))
            .collect();
        assert!(!by_seq[&1].blocked_guest);
        assert_eq!(
            by_seq[&1].materialize_kind,
            LeadTimeMaterializeKind::Prewarm
        );
        assert!(by_seq[&2].blocked_guest);
        assert_eq!(by_seq[&2].materialize_kind, LeadTimeMaterializeKind::Demand);
        assert!(by_seq[&3].blocked_guest);
        assert_eq!(
            by_seq[&3].materialize_kind,
            LeadTimeMaterializeKind::Prewarm
        );
    }

    #[test]
    fn heavy_gate_respects_demand_priority_light_bypass_and_heavy_cap() {
        let fx = Fixture::new();
        let cfg = HeavyCompileGateConfig {
            heavy_bytecode_threshold_bytes: 32_768,
            heavy_max_inflight: 1,
            heavy_reserve_bytes: 512 * MIB,
            light_speculative_reserve_bytes: 64 * MIB,
            min_avail_phys_bytes: 4 * GIB,
            min_avail_commit_bytes: 4 * GIB,
            ..HeavyCompileGateConfig::default()
        };
        let gate = Arc::new(HeavyCompileGate::new(cfg));
        let (done_tx, done_rx) = mpsc::channel::<u32>();
        let done_tx = Mutex::new(done_tx);
        *fx.host.compute_create_hook.lock().unwrap() = Some(Arc::new(move |marker| {
            let _ = done_tx.lock().unwrap().send(marker);
        }));
        let pool = PipelinePrewarmPool::new_with_probe_and_gate(
            Arc::clone(&fx.host_arc),
            Arc::clone(&fx.reaper),
            PrewarmConfig {
                threads: 2,
                queue_capacity: 16,
            },
            Arc::clone(&gate),
            fixed_probe(Some(snapshot(16 * GIB, Some(16 * GIB)))),
            Duration::ZERO,
            Duration::from_millis(20),
        );

        // Hold a synchronous heavy demand compile: speculative heavy MUST yield, while a light
        // journal-ranked job runs immediately.
        let demand_guard = gate.acquire_demand_guard(40_000, true);
        assert_eq!(
            pool.enqueue_with_meta(RANK_BACKGROUND, compute_job(&fx, 10), 40_000, true),
            EnqueueOutcome::Queued
        );
        assert_eq!(
            pool.enqueue_with_meta(0, compute_job(&fx, 11), 40_000, false),
            EnqueueOutcome::Queued
        );
        assert_eq!(
            pool.enqueue_with_meta(1, compute_job(&fx, 12), 1024, false),
            EnqueueOutcome::Queued
        );
        assert_eq!(
            done_rx
                .recv_timeout(TIMEOUT)
                .expect("light job bypassed heavy cap"),
            12
        );
        assert!(
            done_rx.recv_timeout(Duration::from_millis(80)).is_err(),
            "heavy prewarm jobs must wait while demand heavy holds the slot"
        );
        let mid_snap = gate.snapshot();
        assert_eq!(mid_snap.demand_heavy_compiles, 1);
        assert!(mid_snap.speculative_demand_yields > 0);

        // Dropping demand guard wakes workers promptly to run the deferred heavy jobs.
        drop(demand_guard);
        let mut finished = vec![
            done_rx.recv_timeout(TIMEOUT).expect("first heavy resumed"),
            done_rx.recv_timeout(TIMEOUT).expect("second heavy resumed"),
        ];
        finished.sort_unstable();
        assert_eq!(finished, vec![10, 11]);
        assert!(pool.wait_idle(TIMEOUT));
    }

    #[test]
    fn heavy_gate_atomic_memory_reservation_prevents_two_worker_stampede() {
        let cfg = HeavyCompileGateConfig {
            heavy_bytecode_threshold_bytes: 32_768,
            heavy_max_inflight: 4,
            heavy_reserve_bytes: 2 * GIB,
            light_speculative_reserve_bytes: 128 * MIB,
            min_avail_phys_bytes: 6 * GIB,
            min_avail_commit_bytes: 8 * GIB,
            ..HeavyCompileGateConfig::default()
        };
        let gate = Arc::new(HeavyCompileGate::new(cfg));
        // Only enough headroom for ONE 2 GiB reservation above the 6 GiB floor (9 - 2 = 7 >= 6,
        // but 9 - 4 = 5 < 6).
        let snap = Some(snapshot(9 * GIB, Some(16 * GIB)));
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let outcomes: Vec<_> = (0..2)
            .map(|_| {
                let g = Arc::clone(&gate);
                let b = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    b.wait();
                    g.try_acquire_prewarm_slot(true, true, snap)
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect();

        let acquired = outcomes.iter().filter(|r| r.is_ok()).count();
        let deferred = outcomes
            .iter()
            .filter(|r| matches!(r, Err(DeferReason::MemoryHeadroom)))
            .count();
        assert_eq!(
            acquired, 1,
            "only one worker may reserve 2 GiB out of 3 GiB headroom"
        );
        assert_eq!(deferred, 1, "second worker must defer atomically");

        let g_snap = gate.snapshot();
        assert_eq!(g_snap.reserved_peak_bytes, 2 * GIB);
        assert_eq!(g_snap.speculative_memory_deferrals, 1);

        // Dropping the held guard releases the reservation cleanly so the next job succeeds.
        drop(outcomes);
        let retry = gate
            .try_acquire_prewarm_slot(true, true, snap)
            .expect("reservation released on drop");
        drop(retry);
        assert_eq!(gate.snapshot().reserved_peak_bytes, 2 * GIB);
    }

    fn warm_probe_test_config(heavy_max_inflight: usize) -> HeavyCompileGateConfig {
        HeavyCompileGateConfig {
            heavy_bytecode_threshold_bytes: 32_768,
            heavy_max_inflight,
            heavy_reserve_bytes: 2 * GIB,
            light_speculative_reserve_bytes: 128 * MIB,
            min_avail_phys_bytes: 6 * GIB,
            min_avail_commit_bytes: 8 * GIB,
            warm_hit_max_ms: 240,
            warm_recovery_hit_max_ms: 120,
            warm_recovery_consecutive_hits: 3,
        }
    }

    fn complete_led(mut guard: PrewarmSlotGuard) {
        guard.mark_compile_led();
        drop(guard);
    }

    #[test]
    fn warm_probe_unverified_to_verified_warm_unlocks_parallel_journal_heavy() {
        let fx = Fixture::new();
        // Use heavy_max_inflight=4 to prove Unverified still serializes probe #1 to 1.
        let gate = Arc::new(HeavyCompileGate::new(warm_probe_test_config(4)));
        // Tight headroom: only 1 GiB above the 6 GiB floor (enough for 0 conservative 2 GiB
        // reserves, while ample headroom allows 1 conservative reserve).
        let ample = Some(snapshot(9 * GIB, Some(16 * GIB)));
        let tight = Some(snapshot(7 * GIB, Some(16 * GIB)));

        // First journal heavy job runs strictly conservatively (capped at 1 + 2 GiB reserve).
        let probe = gate
            .try_acquire_prewarm_slot(true, false, ample)
            .expect("probe #1 acquires");
        assert_eq!(
            gate.try_acquire_prewarm_slot(true, false, ample).err(),
            Some(DeferReason::HeavySaturated),
            "second journal heavy must defer while Unverified probe #1 is running"
        );
        assert_eq!(gate.snapshot().reserved_peak_bytes, 2 * GIB);

        // Probe #1 leads a fast compile (< warm_hit_max_ms) -> transitions to VerifiedWarm.
        complete_led(probe);
        assert_eq!(gate.snapshot().journal_cold_miss_fallbacks, 0);

        // Now even with tight headroom (cannot fit a 2 GiB reserve) and heavy_max_inflight=1 pool,
        // 3 journal heavy jobs acquire concurrently with zero additional reservation.
        let g1 = gate
            .try_acquire_prewarm_slot(true, false, tight)
            .expect("warm #1 bypasses reserve");
        let g2 = gate
            .try_acquire_prewarm_slot(true, false, tight)
            .expect("warm #2 runs in parallel");
        let g3 = gate
            .try_acquire_prewarm_slot(true, false, tight)
            .expect("warm #3 runs in parallel");
        // Parallel warm hits are counted on led completion, not on acquire.
        assert_eq!(gate.snapshot().warm_journal_heavy_parallel_hits, 0);
        complete_led(g1);
        complete_led(g2);
        complete_led(g3);
        let mid = gate.snapshot();
        assert_eq!(mid.reserved_peak_bytes, 2 * GIB);
        assert_eq!(mid.warm_journal_heavy_parallel_hits, 3);
        assert_eq!(mid.speculative_memory_deferrals, 0);

        // End-to-end pool test: with heavy_max_inflight=1 and tight memory, 2 journal heavy jobs
        // run concurrently once the gate is VerifiedWarm.
        let pool_gate = Arc::new(HeavyCompileGate::new(warm_probe_test_config(1)));
        let probe_guard = pool_gate
            .try_acquire_prewarm_slot(true, false, ample)
            .expect("seed warm probe");
        complete_led(probe_guard);

        let barrier = Arc::new(std::sync::Barrier::new(2));
        let entered = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hook_barrier = Arc::clone(&barrier);
        let hook_entered = Arc::clone(&entered);
        *fx.host.compute_create_hook.lock().unwrap() = Some(Arc::new(move |_| {
            hook_entered.fetch_add(1, Ordering::SeqCst);
            // Only returns once BOTH journal heavy workers are inside create simultaneously.
            hook_barrier.wait();
        }));
        let pool = PipelinePrewarmPool::new_with_probe_and_gate(
            Arc::clone(&fx.host_arc),
            Arc::clone(&fx.reaper),
            PrewarmConfig {
                threads: 2,
                queue_capacity: 8,
            },
            Arc::clone(&pool_gate),
            fixed_probe(tight),
            Duration::ZERO,
            Duration::from_millis(10),
        );
        assert_eq!(
            pool.enqueue_with_meta(0, compute_job(&fx, 1), 40_000, false),
            EnqueueOutcome::Queued
        );
        assert_eq!(
            pool.enqueue_with_meta(1, compute_job(&fx, 2), 40_000, false),
            EnqueueOutcome::Queued
        );
        assert!(pool.wait_idle(TIMEOUT));
        assert_eq!(entered.load(Ordering::SeqCst), 2);
        let end_snap = pool_gate.snapshot();
        assert_eq!(end_snap.warm_journal_heavy_parallel_hits, 2);
        assert_eq!(end_snap.speculative_memory_deferrals, 0);
        assert_eq!(end_snap.speculative_heavy_deferrals, 0);
    }

    #[test]
    fn warm_probe_non_led_outcomes_do_not_certify_warmth_or_advance_recovery() {
        let fx = Fixture::new();
        let gate = Arc::new(HeavyCompileGate::new(warm_probe_test_config(1)));
        let ample = Some(snapshot(9 * GIB, Some(16 * GIB)));
        let tight = Some(snapshot(7 * GIB, Some(16 * GIB)));

        // Discarded slot (never marked led) must leave gate Unverified.
        drop(
            gate.try_acquire_prewarm_slot(true, false, ample)
                .expect("discarded slot"),
        );
        assert_eq!(
            gate.try_acquire_prewarm_slot(true, false, tight).err(),
            Some(DeferReason::MemoryHeadroom),
            "discarded slot must not certify VerifiedWarm"
        );

        // End-to-end fast Hit (template already materialized before run_job) must NOT certify
        // VerifiedWarm.
        let already_ready = Arc::new(fx.compute(99, None));
        let _ = already_ready
            .get_or_create_owned(&fx.host_arc, &fx.reaper)
            .expect("pre-materialize");
        let pool = PipelinePrewarmPool::new_with_probe_and_gate(
            Arc::clone(&fx.host_arc),
            Arc::clone(&fx.reaper),
            PrewarmConfig {
                threads: 1,
                queue_capacity: 8,
            },
            Arc::clone(&gate),
            fixed_probe(ample),
            Duration::ZERO,
            Duration::from_millis(10),
        );
        let mut slot = gate
            .try_acquire_prewarm_slot(true, false, ample)
            .expect("probe slot for fast Hit");
        pool.shared
            .run_job(PrewarmTarget::Compute(already_ready), &mut slot);
        drop(slot);
        assert_eq!(
            gate.try_acquire_prewarm_slot(true, false, tight).err(),
            Some(DeferReason::MemoryHeadroom),
            "fast Hit must not certify VerifiedWarm"
        );

        // Enter ColdFallback via a genuine slow Led compile.
        let slow = gate
            .try_acquire_prewarm_slot(true, false, ample)
            .expect("slow probe");
        std::thread::sleep(Duration::from_millis(280));
        complete_led(slow);
        assert_eq!(gate.snapshot().journal_cold_miss_fallbacks, 1);

        // 5 non-led drops in ColdFallback must NOT advance recovery.
        for _ in 0..5 {
            drop(
                gate.try_acquire_prewarm_slot(true, false, ample)
                    .expect("non-led drop in ColdFallback"),
            );
        }
        assert_eq!(
            gate.try_acquire_prewarm_slot(true, false, tight).err(),
            Some(DeferReason::MemoryHeadroom),
            "non-led drops must not recover VerifiedWarm from ColdFallback"
        );
    }

    #[test]
    fn warm_probe_unverified_slow_miss_enters_cold_fallback() {
        let gate = Arc::new(HeavyCompileGate::new(warm_probe_test_config(1)));
        let ample = Some(snapshot(9 * GIB, Some(16 * GIB)));
        let tight = Some(snapshot(7 * GIB, Some(16 * GIB)));

        // Slow probe #1 (>= 240 ms) trips ColdFallback and increments journal_cold_miss_fallbacks.
        let probe = gate
            .try_acquire_prewarm_slot(true, false, ample)
            .expect("probe #1 acquires");
        std::thread::sleep(Duration::from_millis(280));
        complete_led(probe);
        assert_eq!(gate.snapshot().journal_cold_miss_fallbacks, 1);

        // Tight headroom cannot satisfy the 2 GiB reserve in ColdFallback -> MemoryHeadroom.
        assert_eq!(
            gate.try_acquire_prewarm_slot(true, false, tight).err(),
            Some(DeferReason::MemoryHeadroom)
        );
        // Ample headroom allows exactly 1 conservative journal heavy job; second defers.
        let j2 = gate
            .try_acquire_prewarm_slot(true, false, ample)
            .expect("cold fallback #1 acquires");
        assert_eq!(
            gate.try_acquire_prewarm_slot(true, false, ample).err(),
            Some(DeferReason::HeavySaturated)
        );
        assert_eq!(gate.snapshot().warm_journal_heavy_parallel_hits, 0);
        drop(j2);
    }

    #[test]
    fn warm_probe_inflight_slow_miss_trips_cold_fallback_before_completion() {
        let gate = Arc::new(HeavyCompileGate::new(warm_probe_test_config(1)));
        let ample = Some(snapshot(9 * GIB, Some(16 * GIB)));
        let tight = Some(snapshot(7 * GIB, Some(16 * GIB)));

        // Verify warm cache first.
        complete_led(
            gate.try_acquire_prewarm_slot(true, false, ample)
                .expect("fast probe"),
        );

        // Start one warm-mode journal heavy job and let it run past warm_hit_max_ms (240 ms).
        let slow_warm = gate
            .try_acquire_prewarm_slot(true, false, tight)
            .expect("warm job acquires");
        assert_eq!(gate.snapshot().warm_journal_heavy_parallel_hits, 0);
        std::thread::sleep(Duration::from_millis(280));

        // While slow_warm is still in-flight, the next journal heavy job immediately detects it,
        // trips ColdFallback, increments journal_cold_miss_fallbacks, and defers.
        assert_eq!(
            gate.peek_deferral(true, false),
            Some(DeferReason::HeavySaturated)
        );
        assert_eq!(gate.snapshot().journal_cold_miss_fallbacks, 1);
        assert_eq!(
            gate.try_acquire_prewarm_slot(true, false, tight).err(),
            Some(DeferReason::HeavySaturated)
        );

        // Completing the slow warm job must NOT double-increment journal_cold_miss_fallbacks and
        // must NOT count as a warm parallel hit.
        complete_led(slow_warm);
        assert_eq!(gate.snapshot().journal_cold_miss_fallbacks, 1);
        assert_eq!(gate.snapshot().warm_journal_heavy_parallel_hits, 0);

        // Gate remains in ColdFallback: tight memory defers on the 2 GiB reserve.
        assert_eq!(
            gate.try_acquire_prewarm_slot(true, false, tight).err(),
            Some(DeferReason::MemoryHeadroom)
        );
    }

    #[test]
    fn warm_probe_cold_fallback_requires_three_consecutive_fast_hits_to_recover() {
        let gate = Arc::new(HeavyCompileGate::new(warm_probe_test_config(1)));
        let ample = Some(snapshot(9 * GIB, Some(16 * GIB)));
        let tight = Some(snapshot(7 * GIB, Some(16 * GIB)));

        // Enter ColdFallback.
        let slow = gate
            .try_acquire_prewarm_slot(true, false, ample)
            .expect("probe");
        std::thread::sleep(Duration::from_millis(280));
        complete_led(slow);
        assert_eq!(gate.snapshot().journal_cold_miss_fallbacks, 1);

        // 2 fast hits are not enough to recover.
        for _ in 0..2 {
            complete_led(
                gate.try_acquire_prewarm_slot(true, false, ample)
                    .expect("fast recovery hit"),
            );
        }
        assert_eq!(
            gate.try_acquire_prewarm_slot(true, false, tight).err(),
            Some(DeferReason::MemoryHeadroom),
            "still ColdFallback after only 2 fast hits"
        );

        // A single slow hit resets consecutive_fast_hits to 0 (no duplicate fallback increment).
        let slow_reset = gate
            .try_acquire_prewarm_slot(true, false, ample)
            .expect("slow reset hit");
        std::thread::sleep(Duration::from_millis(280));
        complete_led(slow_reset);
        assert_eq!(gate.snapshot().journal_cold_miss_fallbacks, 1);

        // After reset, 2 fast hits still aren't enough.
        for _ in 0..2 {
            complete_led(
                gate.try_acquire_prewarm_slot(true, false, ample)
                    .expect("post-reset fast hit"),
            );
        }
        assert_eq!(
            gate.try_acquire_prewarm_slot(true, false, tight).err(),
            Some(DeferReason::MemoryHeadroom),
            "reset streak must still be ColdFallback after 2 fast hits"
        );

        // A mid-range hit (between recovery 120 ms and slow 240 ms) also resets the streak.
        let mid_hit = gate
            .try_acquire_prewarm_slot(true, false, ample)
            .expect("mid hit");
        std::thread::sleep(Duration::from_millis(170));
        complete_led(mid_hit);
        assert_eq!(gate.snapshot().journal_cold_miss_fallbacks, 1);

        // 3 consecutive fast hits now recover VerifiedWarm.
        for _ in 0..3 {
            complete_led(
                gate.try_acquire_prewarm_slot(true, false, ample)
                    .expect("recovery fast hit"),
            );
        }
        let g1 = gate
            .try_acquire_prewarm_slot(true, false, tight)
            .expect("recovered warm #1");
        let g2 = gate
            .try_acquire_prewarm_slot(true, false, tight)
            .expect("recovered warm #2");
        complete_led(g1);
        complete_led(g2);
        assert_eq!(gate.snapshot().warm_journal_heavy_parallel_hits, 2);
    }

    #[test]
    fn warm_probe_speculative_jobs_never_bypass_verified_warm() {
        let gate = Arc::new(HeavyCompileGate::new(warm_probe_test_config(1)));
        let ample = Some(snapshot(9 * GIB, Some(16 * GIB)));
        let tight = Some(snapshot(7 * GIB, Some(16 * GIB)));

        // Enter VerifiedWarm via a fast led journal probe.
        complete_led(
            gate.try_acquire_prewarm_slot(true, false, ample)
                .expect("fast probe"),
        );

        // Light demand compile yields speculative jobs (both heavy and light) while allowing
        // VerifiedWarm journal heavy jobs to proceed.
        let light_demand = gate.acquire_demand_guard(1024, false);
        assert_eq!(
            gate.peek_deferral(true, true),
            Some(DeferReason::DemandYield)
        );
        assert_eq!(
            gate.try_acquire_prewarm_slot(true, true, ample).err(),
            Some(DeferReason::DemandYield)
        );
        assert_eq!(
            gate.try_acquire_prewarm_slot(false, true, ample).err(),
            Some(DeferReason::DemandYield)
        );
        let warm_during_light_demand = gate
            .try_acquire_prewarm_slot(true, false, tight)
            .expect("journal heavy unaffected by light demand");
        complete_led(warm_during_light_demand);
        drop(light_demand);

        // Speculative heavy still requires the 2 GiB reserve on tight headroom.
        assert_eq!(
            gate.try_acquire_prewarm_slot(true, true, tight).err(),
            Some(DeferReason::MemoryHeadroom)
        );
        // On ample headroom, speculative heavy enforces heavy_max_inflight=1 and reserves 2 GiB.
        let spec1 = gate
            .try_acquire_prewarm_slot(true, true, ample)
            .expect("spec #1 acquires");
        assert_eq!(
            gate.try_acquire_prewarm_slot(true, true, ample).err(),
            Some(DeferReason::HeavySaturated)
        );
        assert_eq!(gate.snapshot().reserved_peak_bytes, 2 * GIB);
        drop(spec1);

        // With heavy_max_inflight=4 in VerifiedWarm, two speculative heavy jobs still contend on
        // the atomic 2 GiB reservation.
        let gate4 = Arc::new(HeavyCompileGate::new(warm_probe_test_config(4)));
        complete_led(
            gate4
                .try_acquire_prewarm_slot(true, false, ample)
                .expect("fast probe 4"),
        );
        let s1 = gate4
            .try_acquire_prewarm_slot(true, true, ample)
            .expect("spec4 #1 reserves 2 GiB");
        assert_eq!(
            gate4.try_acquire_prewarm_slot(true, true, ample).err(),
            Some(DeferReason::MemoryHeadroom),
            "speculative heavy #2 must still reserve 2 GiB even when VerifiedWarm"
        );
        drop(s1);
    }

    #[test]
    fn warm_probe_verified_warm_yields_to_heavy_demand() {
        let fx = Fixture::new();
        let gate = Arc::new(HeavyCompileGate::new(warm_probe_test_config(2)));
        let ample = Some(snapshot(16 * GIB, Some(16 * GIB)));

        // Enter VerifiedWarm via a fast led journal probe.
        complete_led(
            gate.try_acquire_prewarm_slot(true, false, ample)
                .expect("fast probe"),
        );

        // While heavy demand is active, even VerifiedWarm journal heavy jobs MUST yield.
        let heavy_demand = gate.acquire_demand_guard(40_000, true);
        assert_eq!(
            gate.peek_deferral(true, false),
            Some(DeferReason::DemandYield)
        );
        assert_eq!(
            gate.try_acquire_prewarm_slot(true, false, ample).err(),
            Some(DeferReason::DemandYield)
        );

        let (done_tx, done_rx) = mpsc::channel::<u32>();
        let done_tx = Mutex::new(done_tx);
        *fx.host.compute_create_hook.lock().unwrap() = Some(Arc::new(move |marker| {
            let _ = done_tx.lock().unwrap().send(marker);
        }));
        let pool = PipelinePrewarmPool::new_with_probe_and_gate(
            Arc::clone(&fx.host_arc),
            Arc::clone(&fx.reaper),
            PrewarmConfig {
                threads: 2,
                queue_capacity: 8,
            },
            Arc::clone(&gate),
            fixed_probe(ample),
            Duration::ZERO,
            Duration::from_millis(15),
        );
        assert_eq!(
            pool.enqueue_with_meta(0, compute_job(&fx, 42), 40_000, false),
            EnqueueOutcome::Queued
        );
        assert!(
            done_rx.recv_timeout(Duration::from_millis(80)).is_err(),
            "VerifiedWarm journal heavy must yield while demand_heavy_inflight > 0"
        );
        assert!(gate.snapshot().speculative_demand_yields > 0);

        drop(heavy_demand);
        assert_eq!(
            done_rx
                .recv_timeout(TIMEOUT)
                .expect("journal heavy resumes once demand guard drops"),
            42
        );
        assert!(pool.wait_idle(TIMEOUT));
    }
}
