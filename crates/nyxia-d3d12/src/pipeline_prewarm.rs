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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use gantry_host_api::pipeline::PrimitiveTopology;
use gantry_host_api::{GpuResult, HostGpu};

use crate::host_handle::DeferredHostHandleReaper;
use crate::mesh_compute_templates::{ComputePipelineTemplate, MeshPipelineTemplate};
use crate::pipeline::{GraphicsPipelineTemplate, MaterializeKind};
use crate::pipeline_flight::FlightRole;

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
}

/// RAII guard guaranteeing `Queue::in_flight` is decremented even on unexpected unwinds.
struct InFlightGuard<'a>(&'a Shared);

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.finish_job();
    }
}

struct Queue {
    /// Pending jobs ordered by `(rank, seq)`: the first entry runs next, the last is the first
    /// eviction candidate.
    jobs: BTreeMap<(u32, u64), PrewarmTarget>,
    next_seq: u64,
    in_flight: usize,
    shutdown: bool,
}

struct Shared {
    queue: Mutex<Queue>,
    /// Signalled when a job is queued, an in-flight job completes, or shutdown begins.
    work: Condvar,
    /// Signalled when the queue drains and no job is running (test synchronization).
    idle: Condvar,
    memory_probe: MemoryProbeCache,
    throttle_poll_interval: Duration,
    configured_threads: usize,
    host: Arc<dyn HostGpu>,
    reaper: Arc<DeferredHostHandleReaper>,
    capacity: usize,
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Block until a job is available and memory headroom allows dequeuing it (returning the job
    /// paired with a panic-safe `in_flight` guard), or shutdown begins (returning `None`).
    fn next_job(&self) -> Option<(PrewarmTarget, InFlightGuard<'_>)> {
        loop {
            {
                let mut q = self.lock();
                while !q.shutdown && q.jobs.is_empty() {
                    q = self.work.wait(q).unwrap_or_else(|p| p.into_inner());
                }
                if q.shutdown {
                    return None;
                }
            }

            // Sample the rate-limited memory probe strictly outside the queue lock.
            let snapshot = self.memory_probe.sample();
            let limit = effective_worker_limit(snapshot, self.configured_threads);
            crate::trace::record_pso_prewarm_effective_limit(limit as u64);

            let mut q = self.lock();
            if q.shutdown {
                return None;
            }
            if q.jobs.is_empty() {
                continue;
            }
            if q.in_flight < limit {
                let (_, job) = q.jobs.pop_first().expect("checked non-empty");
                q.in_flight += 1;
                let active = q.in_flight as u64;
                let guard = InFlightGuard(self);
                drop(q);
                crate::trace::record_pso_prewarm_active_workers(active);
                return Some((job, guard));
            }
            // Throttled: `in_flight >= limit` (including `limit == 0` critical pause).
            crate::trace::record_pso_prewarm_throttled_wait();
            let _ = self
                .work
                .wait_timeout(q, self.throttle_poll_interval)
                .unwrap_or_else(|p| p.into_inner());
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

    fn run_job(&self, job: PrewarmTarget) {
        let started = std::time::Instant::now();
        let outcome =
            std::panic::catch_unwind(AssertUnwindSafe(|| job.run(&self.host, &self.reaper)));
        let busy_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        crate::trace::record_pso_prewarm_worker_busy_us(busy_us);
        match outcome {
            Ok(Ok(FlightRole::Led)) => crate::trace::record_pso_prewarm_completed(),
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
        while let Some((job, _in_flight)) = self.next_job() {
            self.run_job(job);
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
    pub(crate) fn new(
        host: Arc<dyn HostGpu>,
        reaper: Arc<DeferredHostHandleReaper>,
        config: PrewarmConfig,
    ) -> Self {
        Self::new_with_probe(
            host,
            reaper,
            config,
            Arc::new(probe_system_memory),
            DEFAULT_MEMORY_PROBE_INTERVAL,
            DEFAULT_THROTTLE_POLL_INTERVAL,
        )
    }

    fn new_with_probe(
        host: Arc<dyn HostGpu>,
        reaper: Arc<DeferredHostHandleReaper>,
        config: PrewarmConfig,
        memory_probe: MemoryProbeFn,
        probe_interval: Duration,
        throttle_poll_interval: Duration,
    ) -> Self {
        crate::trace::record_pso_prewarm_worker_count(config.threads as u64);
        crate::trace::record_pso_prewarm_effective_limit(config.threads as u64);
        Self {
            shared: Arc::new(Shared {
                queue: Mutex::new(Queue {
                    jobs: BTreeMap::new(),
                    next_seq: 0,
                    in_flight: 0,
                    shutdown: false,
                }),
                work: Condvar::new(),
                idle: Condvar::new(),
                memory_probe: MemoryProbeCache::new(memory_probe, probe_interval),
                throttle_poll_interval,
                configured_threads: config.threads,
                host,
                reaper,
                capacity: config.queue_capacity.max(1),
            }),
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
                    evicted = q.jobs.pop_last().map(|(_, job)| job);
                    outcome = EnqueueOutcome::QueuedEvictedWorse;
                } else {
                    drop(q);
                    crate::trace::record_pso_prewarm_dropped();
                    return EnqueueOutcome::Dropped;
                }
            }
            q.jobs.insert((rank, seq), target);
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

    /// Number of live worker threads.
    #[cfg(test)]
    pub(crate) fn worker_count(&self) -> usize {
        self.workers.lock().unwrap().len()
    }

    /// Pop the next job without any worker (deterministic ordering tests).
    #[cfg(test)]
    pub(crate) fn pop_next_for_test(&self) -> Option<PrewarmTarget> {
        self.shared.lock().jobs.pop_first().map(|(_, job)| job)
    }

    /// Block until the queue is empty and no job is running, or `timeout` elapses.
    #[cfg(test)]
    pub(crate) fn wait_idle(&self, timeout: std::time::Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        let mut q = self.shared.lock();
        while !(q.jobs.is_empty() && q.in_flight == 0) {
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
        assert_eq!(
            crate::trace::snapshot_gpu_execution_milestones()
                .pso
                .prewarm_effective_limit,
            4
        );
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
        assert_eq!(
            crate::trace::snapshot_gpu_execution_milestones()
                .pso
                .prewarm_effective_limit,
            2
        );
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
        assert_eq!(
            crate::trace::snapshot_gpu_execution_milestones()
                .pso
                .prewarm_effective_limit,
            1
        );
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
        let snap_paused = crate::trace::snapshot_gpu_execution_milestones().pso;
        assert_eq!(snap_paused.prewarm_effective_limit, 0);
        assert!(
            snap_paused.prewarm_throttled_waits > waits_before,
            "throttled_waits must increment while parked at 0"
        );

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
        assert_eq!(
            crate::trace::snapshot_gpu_execution_milestones()
                .pso
                .prewarm_effective_limit,
            4
        );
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
                q.jobs.insert((rank, seq as u64), compute_job(&fx, marker));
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
}
