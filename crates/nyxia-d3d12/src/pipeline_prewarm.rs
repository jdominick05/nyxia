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

#[cfg(test)]
pub(crate) struct ManualClock {
    base: Instant,
    offset_ms: std::sync::atomic::AtomicU64,
}

#[cfg(test)]
impl ManualClock {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            base: Instant::now(),
            offset_ms: std::sync::atomic::AtomicU64::new(0),
        })
    }

    fn now(&self) -> Instant {
        self.base + Duration::from_millis(self.offset_ms.load(Ordering::Acquire))
    }

    pub(crate) fn advance(&self, delta: Duration) {
        self.offset_ms.fetch_add(
            u64::try_from(delta.as_millis()).unwrap_or(u64::MAX),
            Ordering::AcqRel,
        );
    }
}

/// Demand-aware concurrency cap, strict demand priority, and atomic memory reservation gate
/// shared by [`PipelinePrewarmPool`] and synchronous `Demand` compilation paths.
pub(crate) struct HeavyCompileGate {
    config: HeavyCompileGateConfig,
    inner: Mutex<HeavyGateInner>,
    cv: Condvar,
    wake_cb: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    #[cfg(test)]
    clock: Option<Arc<ManualClock>>,
}

impl HeavyCompileGate {
    #[must_use]
    pub(crate) fn new(config: HeavyCompileGateConfig) -> Self {
        Self {
            config,
            inner: Mutex::new(HeavyGateInner::default()),
            cv: Condvar::new(),
            wake_cb: Mutex::new(None),
            #[cfg(test)]
            clock: None,
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn new_with_manual_clock(
        config: HeavyCompileGateConfig,
        clock: Arc<ManualClock>,
    ) -> Self {
        Self {
            config,
            inner: Mutex::new(HeavyGateInner::default()),
            cv: Condvar::new(),
            wake_cb: Mutex::new(None),
            clock: Some(clock),
        }
    }

    fn now(&self) -> Instant {
        #[cfg(test)]
        if let Some(clock) = &self.clock {
            return clock.now();
        }
        Instant::now()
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
        let now = self.now();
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
        let now = self.now();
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
        let elapsed = self
            .started_at
            .map(|s| gate.now().saturating_duration_since(s));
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
                            drop(q);
                            drop(slot_guard);
                            return None;
                        }
                        if q.in_flight >= limit {
                            drop(q);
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
                        // Another worker popped `key`; drop the queue lock before releasing
                        // `slot_guard` so its wake callback can synchronize with `queue`.
                        drop(q);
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
        while let Some((job, in_flight, mut slot)) = self.next_job() {
            self.run_job(job, &mut slot);
            // Release the heavy slot, memory reservation, and warm-probe update before
            // `finish_job` wakes waiting workers or signals `idle`.
            drop(slot);
            drop(in_flight);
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
                let _q = s.lock();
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
        if self.shared.lock().shutdown {
            return;
        }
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

    /// Snapshot of queue/worker idle state for test failure diagnostics.
    #[cfg(test)]
    pub(crate) fn idle_debug_state(&self) -> (usize, usize, usize, usize, bool) {
        let expected_workers = self.workers.lock().unwrap_or_else(|p| p.into_inner()).len();
        let q = self.shared.lock();
        (
            q.jobs.len(),
            q.in_flight,
            q.parked_idle_workers,
            expected_workers,
            q.shutdown,
        )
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
mod tests;
