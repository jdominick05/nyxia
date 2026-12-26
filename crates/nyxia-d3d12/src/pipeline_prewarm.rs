//! Bounded, prioritized background prewarm pool for host pipeline materialization.
//!
//! Demand compilation (first `SetPipelineState` / draw / dispatch) stays correct and synchronous
//! regardless of this pool: prewarm is strictly an optimization. A prewarm job calls the **exact
//! same** per-template `SingleFlightMap` path as a demand bind, so a demand bind racing a prewarm
//! job (or two prewarm jobs for the same template) coalesce into one host compile and never
//! compile twice.
//!
//! * **Bounded workers.** `NYXIA_PIPELINE_PREWARM_THREADS` (default: 4 under available
//!   parallelism via `n.saturating_sub(4).clamp(1, 16)`; `0` disables prewarm, capped at `16`)
//!   so the pool never starves guest or driver threads. On Windows, workers run at
//!   `THREAD_PRIORITY_BELOW_NORMAL`. Workers are spawned lazily on the first accepted job, so
//!   devices that never prewarm never create a thread.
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

/// Compute the default prewarm worker count for `n` logical CPUs (4 under max, clamped to `1..=16`).
#[must_use]
pub(crate) fn default_threads_for(n: usize) -> usize {
    n.saturating_sub(4).clamp(1, MAX_THREADS)
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| default_threads_for(n.get()))
        .unwrap_or(2)
}

/// Parse `NYXIA_PIPELINE_PREWARM_THREADS`: a non-negative integer (clamped to a hard maximum,
/// `0` disables prewarm); unset or unparsable falls back to the default.
#[must_use]
pub(crate) fn parse_prewarm_threads(raw: Option<&str>) -> usize {
    raw.and_then(|text| text.trim().parse::<usize>().ok())
        .map_or_else(default_threads, |n| n.min(MAX_THREADS))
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
    /// Signalled when a job is queued or shutdown begins.
    work: Condvar,
    /// Signalled when the queue drains and no job is running (test synchronization).
    idle: Condvar,
    host: Arc<dyn HostGpu>,
    reaper: Arc<DeferredHostHandleReaper>,
    capacity: usize,
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Block until a job is available (returning it) or shutdown begins (returning `None`).
    fn next_job(&self) -> Option<PrewarmTarget> {
        let mut q = self.lock();
        loop {
            if q.shutdown {
                return None;
            }
            if let Some((_, job)) = q.jobs.pop_first() {
                q.in_flight += 1;
                let active = q.in_flight as u64;
                drop(q);
                crate::trace::record_pso_prewarm_active_workers(active);
                return Some(job);
            }
            q = self.work.wait(q).unwrap_or_else(|p| p.into_inner());
        }
    }

    fn finish_job(&self) {
        let mut q = self.lock();
        q.in_flight = q.in_flight.saturating_sub(1);
        if q.jobs.is_empty() && q.in_flight == 0 {
            self.idle.notify_all();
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
        while let Some(job) = self.next_job() {
            self.run_job(job);
            self.finish_job();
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
        crate::trace::record_pso_prewarm_worker_count(config.threads as u64);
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
        let pool =
            PipelinePrewarmPool::new(Arc::clone(&fx.host_arc), Arc::clone(&fx.reaper), config);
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
        let pool = PipelinePrewarmPool::new(
            Arc::clone(&fx.host_arc),
            Arc::clone(&fx.reaper),
            PrewarmConfig {
                threads: 2,
                queue_capacity: 16,
            },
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
