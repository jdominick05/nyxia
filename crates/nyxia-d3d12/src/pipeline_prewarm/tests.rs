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
    let deadline = Instant::now() + TIMEOUT;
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
        .recv_timeout(TIMEOUT)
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
    let _release_on_unwind = gate.release_guard();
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
    let _release_on_unwind = gate.release_guard();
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
    let _release_on_unwind = gate.release_guard();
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
    let _release_on_unwind = gate.release_guard();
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
    let _release_on_unwind = gate.release_guard();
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
    let _release_on_unwind = gate.release_guard();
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
    let released = Arc::new(AtomicBool::new(false));
    let releaser = {
        let gate = Arc::clone(&gate);
        let released = Arc::clone(&released);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(150));
            released.store(true, Ordering::Release);
            gate.release();
        })
    };
    drop(dev);
    assert!(
        released.load(Ordering::Acquire),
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
    let _release_on_unwind = gate.release_guard();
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
        let meta = tracker.register_created(LeadTimeStage::Compute, [marker as u8; 32], raw_bytes);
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
    let _release_compile_on_unwind = compile_gate.release_guard();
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
    let stall_before = tracker
        .clock()
        .cumulative_stall_us(tracker.clock().now_us());
    let waiter = {
        let t = Arc::clone(&t_wait);
        let h = Arc::clone(&fx.host_arc);
        let r = Arc::clone(&fx.reaper);
        std::thread::spawn(move || t.get_or_create_owned(&h, &r).expect("waiter ok"))
    };
    // Wait until the waiter has found the in-flight slot and entered DemandBlockScope
    // (on_block(false)), which starts the demand stall clock before slot.wait().
    let wait_deadline = Instant::now() + TIMEOUT;
    while tracker
        .clock()
        .cumulative_stall_us(tracker.clock().now_us())
        <= stall_before
    {
        assert!(
            Instant::now() < wait_deadline,
            "waiter did not enter in-flight demand block within {TIMEOUT:?}"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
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
    use nyxia_os::test_wait::{BoundedBarrier, DEFAULT_TIMEOUT, WaitTimeout};

    let fx = Fixture::new();
    let clock = ManualClock::new();
    // Use heavy_max_inflight=4 to prove Unverified still serializes probe #1 to 1.
    let gate = Arc::new(HeavyCompileGate::new_with_manual_clock(
        warm_probe_test_config(4),
        clock,
    ));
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
    // run concurrently once the gate is VerifiedWarm. A manual clock keeps host scheduling
    // delays from falsely tripping ColdFallback; a bounded barrier prevents shutdown hangs.
    let pool_clock = ManualClock::new();
    let pool_gate = Arc::new(HeavyCompileGate::new_with_manual_clock(
        warm_probe_test_config(1),
        pool_clock,
    ));
    let probe_guard = pool_gate
        .try_acquire_prewarm_slot(true, false, ample)
        .expect("seed warm probe");
    complete_led(probe_guard);

    let barrier = BoundedBarrier::new(2);
    let entered = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let barrier_err: Arc<Mutex<Option<WaitTimeout>>> = Arc::new(Mutex::new(None));
    let hook_barrier = Arc::clone(&barrier);
    let hook_entered = Arc::clone(&entered);
    let hook_err = Arc::clone(&barrier_err);
    *fx.host.compute_create_hook.lock().unwrap() = Some(Arc::new(move |_| {
        hook_entered.fetch_add(1, Ordering::SeqCst);
        // Only returns once BOTH journal heavy workers are inside create simultaneously,
        // or fails boundedly instead of blocking pool shutdown.
        if let Err(err) = hook_barrier.wait_timeout(DEFAULT_TIMEOUT) {
            *hook_err.lock().unwrap_or_else(|p| p.into_inner()) = Some(err);
        }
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
    // Declared after `pool` so unwinding aborts the barrier before `pool.drop()` joins workers.
    let _abort_on_unwind = barrier.abort_guard();
    assert_eq!(
        pool.enqueue_with_meta(0, compute_job(&fx, 1), 40_000, false),
        EnqueueOutcome::Queued
    );
    assert_eq!(
        pool.enqueue_with_meta(1, compute_job(&fx, 2), 40_000, false),
        EnqueueOutcome::Queued
    );
    let idle_limit = DEFAULT_TIMEOUT + Duration::from_secs(2);
    let idle = pool.wait_idle(idle_limit);
    let timed_out = *barrier_err.lock().unwrap_or_else(|p| p.into_inner());
    assert!(
        timed_out.is_none(),
        "both VerifiedWarm journal-heavy workers did not run concurrently within {DEFAULT_TIMEOUT:?}: {timed_out:?} (entered={})",
        entered.load(Ordering::SeqCst)
    );
    assert!(
        idle,
        "prewarm pool did not drain within {idle_limit:?} (entered={})",
        entered.load(Ordering::SeqCst)
    );
    assert_eq!(entered.load(Ordering::SeqCst), 2);
    let end_snap = pool_gate.snapshot();
    assert_eq!(end_snap.warm_journal_heavy_parallel_hits, 2);
    assert_eq!(end_snap.speculative_memory_deferrals, 0);
    assert_eq!(end_snap.speculative_heavy_deferrals, 0);
}

#[test]
fn warm_probe_non_led_outcomes_do_not_certify_warmth_or_advance_recovery() {
    let fx = Fixture::new();
    let clock = ManualClock::new();
    let gate = Arc::new(HeavyCompileGate::new_with_manual_clock(
        warm_probe_test_config(1),
        Arc::clone(&clock),
    ));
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
    clock.advance(Duration::from_millis(280));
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
    let clock = ManualClock::new();
    let gate = Arc::new(HeavyCompileGate::new_with_manual_clock(
        warm_probe_test_config(1),
        Arc::clone(&clock),
    ));
    let ample = Some(snapshot(9 * GIB, Some(16 * GIB)));
    let tight = Some(snapshot(7 * GIB, Some(16 * GIB)));

    // Slow probe #1 (>= 240 ms) trips ColdFallback and increments journal_cold_miss_fallbacks.
    let probe = gate
        .try_acquire_prewarm_slot(true, false, ample)
        .expect("probe #1 acquires");
    clock.advance(Duration::from_millis(280));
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
    let clock = ManualClock::new();
    let gate = Arc::new(HeavyCompileGate::new_with_manual_clock(
        warm_probe_test_config(1),
        Arc::clone(&clock),
    ));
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
    clock.advance(Duration::from_millis(280));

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
    let clock = ManualClock::new();
    let gate = Arc::new(HeavyCompileGate::new_with_manual_clock(
        warm_probe_test_config(1),
        Arc::clone(&clock),
    ));
    let ample = Some(snapshot(9 * GIB, Some(16 * GIB)));
    let tight = Some(snapshot(7 * GIB, Some(16 * GIB)));

    // Enter ColdFallback.
    let slow = gate
        .try_acquire_prewarm_slot(true, false, ample)
        .expect("probe");
    clock.advance(Duration::from_millis(280));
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
    clock.advance(Duration::from_millis(280));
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
    clock.advance(Duration::from_millis(170));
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
    let clock = ManualClock::new();
    let gate = Arc::new(HeavyCompileGate::new_with_manual_clock(
        warm_probe_test_config(1),
        clock,
    ));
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
    let gate4 = Arc::new(HeavyCompileGate::new_with_manual_clock(
        warm_probe_test_config(4),
        ManualClock::new(),
    ));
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
    let gate = Arc::new(HeavyCompileGate::new_with_manual_clock(
        warm_probe_test_config(2),
        ManualClock::new(),
    ));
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
