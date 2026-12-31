use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use gantry_host_api::{GpuError, GpuResult};

use super::budget::Budget;
use super::jobs::{Request, Waited};
use super::stale::{self, Writes};
use super::{
    Interval, TEST_LOCK, UNKNOWN_KEPT_PRESENTS, admission, drain, jobs, note_session_revoked,
    parse_limit,
};

pub(super) fn lock() -> MutexGuard<'static, ()> {
    let guard = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    super::reset_budget_for_test();
    guard
}

fn interval(presents: u64) -> Interval {
    Interval {
        limit: Duration::from_secs(8),
        ceiling: Duration::from_secs(15),
        heavy_bytes: 0,
        presents,
        since_present: Duration::ZERO,
    }
}

#[test]
fn an_interval_shares_one_limit_and_then_a_small_reserve() {
    let mut budget = Budget::default();
    let start = Instant::now();
    let deadline = start + Duration::from_secs(8);
    assert_eq!(budget.until(&interval(1), start), deadline);
    // A later wait of the same interval ends with the first one's.
    let later = start + Duration::from_secs(5);
    assert_eq!(budget.until(&interval(1), later), deadline);
    budget.charge(&interval(1), start, deadline);
    // Past it: a grace each, until the reserve is spent.
    let mut now = deadline;
    let mut waited = Duration::ZERO;
    loop {
        let until = budget.until(&interval(1), now);
        if until == now {
            break;
        }
        assert!(until - now <= Duration::from_millis(100));
        waited += until - now;
        budget.charge(&interval(1), now, until);
        now = until;
    }
    assert_eq!(waited, Duration::from_secs(2));
    // A present starts over.
    assert_eq!(
        budget.until(&interval(2), now),
        now + Duration::from_secs(8)
    );
}

#[test]
fn a_late_first_wait_ends_at_the_ceiling_after_the_present() {
    let now = Instant::now();
    let after = |seconds| Interval {
        since_present: Duration::from_secs(seconds),
        ..interval(seconds)
    };
    let mut budget = Budget::default();
    assert_eq!(budget.until(&after(12), now), now + Duration::from_secs(3));
    // Past the ceiling nothing is waited for.
    assert_eq!(budget.until(&after(20), now), now);
}

#[test]
fn the_reserve_stays_within_the_ceiling_and_within_a_smaller_limit() {
    let now = Instant::now();
    let ms = Duration::from_millis;
    let at = |presents, since_ms| Interval {
        since_present: ms(since_ms),
        ..interval(presents)
    };
    let mut budget = Budget::default();
    // A first wait 14 s after the present has one second left, and nothing after it.
    assert_eq!(budget.until(&at(1, 14_000), now), now + ms(1_000));
    let then = now + ms(1_000);
    assert_eq!(budget.until(&at(1, 15_000), then), then);
    // A slice of the reserve ends at the ceiling.
    assert_eq!(budget.until(&at(2, 6_000), now), now + ms(8_000));
    assert_eq!(
        budget.until(&at(2, 14_950), now + ms(8_950)),
        now + ms(9_000)
    );
    // A limit set below the default is the whole of the waiting.
    let small = Interval {
        limit: ms(250),
        ..interval(3)
    };
    assert_eq!(budget.until(&small, now), now + ms(250));
    assert_eq!(budget.until(&small, now + ms(250)), now + ms(250));
    // A limit too large to add to a time ends at the ceiling.
    let huge = Interval {
        limit: ms(u64::MAX),
        ..interval(4)
    };
    assert_eq!(budget.until(&huge, now), now + ms(15_000));
}

#[test]
fn the_limit_is_on_unless_switched_off() {
    assert_eq!(parse_limit(None), Some(Duration::from_secs(8)));
    assert_eq!(parse_limit(Some("250")), Some(Duration::from_millis(250)));
    assert_eq!(
        parse_limit(Some("not a number")),
        Some(Duration::from_secs(8))
    );
    assert_eq!(parse_limit(Some("0")), None);
    assert_eq!(parse_limit(Some("off")), None);
    assert_eq!(parse_limit(Some("OFF")), None);
}

#[test]
fn large_compiles_run_side_by_side_as_far_as_cores_and_memory_allow() {
    let mib = |mib: u64| mib << 20;
    let beside = |running, before, free: u64| {
        admission::may_start(
            &vec![Some(mib(before)); running],
            4,
            Some((mib(free), None)),
        )
    };
    // One that runs alone always starts.
    assert!(beside(0, 0, 0));
    // One that has taken nothing yet keeps its need reserved, however long it has run.
    assert!(beside(1, 1664, 1664));
    assert!(!beside(1, 1663, 1663));
    // What it has taken is in the free memory already and is not reserved twice.
    assert!(beside(1, 1664, 1152));
    assert!(!beside(1, 1663, 1151));
    // One fall is counted once for all that run: two have 1024 to show and 300 are gone.
    assert!(!beside(2, 2175, 1875));
    assert!(beside(2, 2176, 1876));
    // The cores limit, and commit counts like physical memory.
    assert!(!beside(4, 1 << 20, 1 << 20));
    assert!(!admission::may_start(
        &[Some(0)],
        4,
        Some((mib(8192), Some(mib(1024))))
    ));
}

#[test]
fn a_long_compile_does_not_hide_what_later_ones_still_need() {
    let mib = |mib: u64| mib << 20;
    let beside = |started: &[u64], free: u64| {
        let started: Vec<_> = started.iter().map(|&at| Some(mib(at))).collect();
        admission::may_start(&started, 8, Some((mib(free), None)))
    };
    // One has run since 3500 MiB were free, and the title has taken most of that since.
    assert!(beside(&[3500], 1237));
    // The next has just started and has taken nothing yet: a third has to wait for it.
    assert!(!beside(&[3500, 1237], 1237));
    assert!(!beside(&[3500, 1663], 1663));
    assert!(beside(&[3500, 1664], 1664));
    // Once it has taken its part, that is no longer reserved.
    assert!(beside(&[3500, 1664], 1152));
    // Two young ones have 1024 to show between them, whatever the old one saw.
    assert!(!beside(&[3500, 2175, 2175], 1875));
    assert!(beside(&[3500, 2176, 2176], 1876));
    // Without a reading at the start nothing counts as taken.
    assert!(!admission::may_start(&[None], 8, Some((mib(1663), None))));
    assert!(admission::may_start(&[None], 8, Some((mib(1664), None))));
}

#[test]
fn core_and_ram_tiers_cap_small_hosts_and_16gb_machines() {
    let gib = |g: u64| g << 30;
    // 1-, 2-, and 4-core hosts always serialize large compiles so the title keeps cores.
    assert_eq!(admission::compile_cap_for(1, Some(gib(64))), 1);
    assert_eq!(admission::compile_cap_for(2, Some(gib(64))), 1);
    assert_eq!(admission::compile_cap_for(4, Some(gib(64))), 1);
    // 16 GiB hosts cap at 2 concurrent large compiles even with many cores.
    assert_eq!(admission::compile_cap_for(16, Some(gib(16))), 2);
    assert_eq!(admission::compile_cap_for(8, Some(gib(16))), 2);
    // 32 GiB caps at 4; 64 GiB caps at 8; unknown RAM (e.g. macOS) caps at 2.
    assert_eq!(admission::compile_cap_for(16, Some(gib(32))), 4);
    assert_eq!(admission::compile_cap_for(16, Some(gib(64))), 8);
    assert_eq!(admission::compile_cap_for(16, None), 2);
    assert_eq!(admission::compile_cap_for(2, None), 1);
}

#[test]
fn a_cancelled_compile_gets_no_turn() {
    assert!(admission::enter(|| true).is_none());
}

/// A compile that does not end until the test lets it go, and says when it is entered.
struct Held {
    entered: Receiver<()>,
    release: Sender<()>,
    ran: Arc<AtomicUsize>,
}

fn held_job(key: u64, device: u64, heavy: bool) -> (Arc<jobs::Job>, Held) {
    let (enter, entered) = channel();
    let (release, gate) = channel::<()>();
    let ran = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&ran);
    let gate = Mutex::new(gate);
    let job = jobs::start(
        Request {
            key: (key, None),
            device,
            stage: "compute",
            digest: [1; 32],
            heavy,
        },
        move || -> GpuResult<()> {
            enter.send(()).ok();
            gate.lock().unwrap().recv().ok();
            count.fetch_add(1, Ordering::SeqCst);
            Ok(())
        },
    )
    .expect("a compile thread");
    (
        job,
        Held {
            entered,
            release,
            ran,
        },
    )
}

const SOON: Duration = Duration::from_secs(20);

#[test]
fn two_large_compiles_are_both_under_way_before_either_ends() {
    let _guard = lock();
    let (first, a) = held_job(0x1001, 1, true);
    let (second, b) = held_job(0x1002, 1, true);
    a.entered.recv_timeout(SOON).expect("the first");
    // The second follows once the first counts as settled at the latest.
    b.entered.recv_timeout(SOON).expect("the second beside it");
    // A small one takes no turn.
    let (third, c) = held_job(0x1003, 1, false);
    c.entered.recv_timeout(SOON).expect("the small one");
    for held in [&a, &b, &c] {
        held.release.send(()).unwrap();
    }
    drain(1);
    assert_eq!(
        [a.ran, b.ran, c.ran].map(|ran| ran.load(Ordering::SeqCst)),
        [1, 1, 1]
    );
    drop((first, second, third));
}

#[test]
fn threads_that_wait_at_once_share_one_deadline() {
    let _guard = lock();
    let (first, a) = held_job(0x2001, 2, false);
    let (second, b) = held_job(0x2002, 2, false);
    let interval = Interval {
        limit: Duration::from_secs(2),
        ceiling: Duration::from_secs(10),
        ..interval(2_000_001)
    };
    let started = Instant::now();
    std::thread::scope(|scope| {
        let wait = |job: Arc<jobs::Job>| {
            scope.spawn(move || assert_eq!(job.wait(&interval), Waited::Left { first: true }))
        };
        wait(Arc::clone(&first));
        std::thread::sleep(Duration::from_secs(1));
        wait(Arc::clone(&second));
    });
    let took = started.elapsed();
    assert!(took >= Duration::from_millis(1980), "{took:?}");
    // Two deadlines would be three seconds.
    assert!(took < Duration::from_millis(2900), "one deadline: {took:?}");
    assert_eq!(first.wait(&interval), Waited::Left { first: false });
    a.release.send(()).unwrap();
    b.release.send(()).unwrap();
    drain(2);
    assert_eq!(first.wait(&interval), Waited::Ready(Ok(())));
}

#[test]
fn a_dispatch_is_waited_for_as_long_as_the_title_presents() {
    let _guard = lock();
    const CEILING: Duration = Duration::from_millis(500);
    let (job, held) = held_job(0x2101, 4, false);
    let presented = Mutex::new(Instant::now());
    let since = || presented.lock().unwrap().elapsed();
    // Presents go on for three ceilings and then stop: the wait ends one ceiling later.
    let started = Instant::now();
    let waited = std::thread::scope(|scope| {
        scope.spawn(|| {
            while started.elapsed() < CEILING * 3 {
                *presented.lock().unwrap() = Instant::now();
                std::thread::sleep(Duration::from_millis(20));
            }
        });
        job.wait_unless_stalled(CEILING, since)
    });
    assert_eq!(waited, Waited::Left { first: true });
    assert!(started.elapsed() >= CEILING * 4 - Duration::from_millis(40));
    // Given up on once: not waited for again, though presents are there.
    *presented.lock().unwrap() = Instant::now();
    assert_eq!(
        job.wait_unless_stalled(CEILING, since),
        Waited::Left { first: false }
    );
    held.release.send(()).unwrap();
    drain(4);
    assert_eq!(
        job.wait_unless_stalled(CEILING, since),
        Waited::Ready(Ok(()))
    );
}

#[test]
fn a_compile_that_ends_while_the_title_presents_is_used() {
    let _guard = lock();
    let (job, held) = held_job(0x2102, 5, false);
    let waited = std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(Duration::from_millis(600));
            held.release.send(()).unwrap();
        });
        // Longer than the ceiling, but a present was never far off.
        job.wait_unless_stalled(Duration::from_millis(300), || Duration::from_millis(10))
    });
    assert_eq!(waited, Waited::Ready(Ok(())));
    drain(5);
}

#[test]
fn closing_a_device_waits_for_its_running_compiles_and_clears_its_stale_entries() {
    let _guard = lock();
    stale::clear_all();
    let (job, held) = held_job(0x3001, 3, true);
    held.entered.recv_timeout(SOON).expect("running");
    stale::mark(0x3001, 3, &writes(&[(0x8000, 0x100)]));
    stale::mark(0x3002, 99, &writes(&[(0x9000, 0x100)]));
    let (done, finished) = channel();
    let drain_thread = std::thread::spawn(move || {
        drain(3);
        done.send(()).unwrap();
    });
    assert!(finished.recv_timeout(Duration::from_millis(200)).is_err());
    held.release.send(()).unwrap();
    finished.recv_timeout(SOON).expect("drained");
    drain_thread.join().unwrap();
    assert_eq!(held.ran.load(Ordering::SeqCst), 1);
    // Device 3's stale entries were cleared; device 99's remain intact.
    assert!(!stale::blocks(0x8000, 4, 0));
    assert!(stale::blocks(0x9000, 4, 0));
    stale::clear_all();
    drop(job);
}

#[test]
fn panicking_heavy_compile_unblocks_waiters_and_releases_admission_slot() {
    let _guard = lock();
    // Fill 3 of the 4 test-cap heavy slots so a leaked slot on unwind blocks the 5th job.
    let mut blockers = Vec::new();
    for i in 0..3 {
        let (job, held) = held_job(0x3100 + i, 6, true);
        held.entered.recv_timeout(SOON).expect("blocker entered");
        blockers.push((job, held));
    }
    let panicking = jobs::start(
        Request {
            key: (0x3104, None),
            device: 6,
            stage: "graphics",
            digest: [2; 32],
            heavy: true,
        },
        || -> GpuResult<()> {
            panic!("synthetic compile panic");
        },
    )
    .expect("compile thread");
    let res = panicking.wait(&interval(3_100_000));
    assert_eq!(
        res,
        Waited::Ready(Err(GpuError::InvalidArgument(
            "pipeline materialization panicked"
        )))
    );
    // Admission slot was released on unwind: the 5th heavy compile enters while all 3 blockers
    // still hold their slots.
    let (next, held) = held_job(0x3105, 6, true);
    held.entered
        .recv_timeout(SOON)
        .expect("next heavy ran while 3 slots were still held");
    held.release.send(()).unwrap();
    for (_, blocker) in &blockers {
        blocker.release.send(()).unwrap();
    }
    drain(6);
    assert_eq!(next.result(), Some(Ok(())));
}

#[test]
fn two_waiters_on_one_job_report_first_left_only_once() {
    let _guard = lock();
    let (job, held) = held_job(0x3201, 7, false);
    let short = Interval {
        limit: Duration::from_millis(80),
        ceiling: Duration::from_secs(2),
        ..interval(3_200_000)
    };
    let (first_a, first_b) = std::thread::scope(|scope| {
        let j1 = Arc::clone(&job);
        let j2 = Arc::clone(&job);
        let a = scope.spawn(move || j1.wait(&short));
        let b = scope.spawn(move || j2.wait(&short));
        (a.join().unwrap(), b.join().unwrap())
    });
    let firsts = usize::from(first_a == Waited::Left { first: true })
        + usize::from(first_b == Waited::Left { first: true });
    assert_eq!(firsts, 1, "a={first_a:?} b={first_b:?}");
    held.release.send(()).unwrap();
    drain(7);
    assert_eq!(job.wait(&short), Waited::Ready(Ok(())));
}

#[test]
fn session_revoke_cancels_queued_heavy_job_without_running_compile() {
    let _guard = lock();
    // Fill all 4 test-cap heavy slots so the 5th job queues in `admission::enter`.
    let mut blockers = Vec::new();
    for i in 0..4 {
        let (job, held) = held_job(0x3300 + i, 8, true);
        held.entered.recv_timeout(SOON).expect("blocker entered");
        blockers.push((job, held));
    }
    let revoked = Arc::new(AtomicBool::new(false));
    let check_revoked = Arc::clone(&revoked);
    let ran = Arc::new(AtomicUsize::new(0));
    let ran_clone = Arc::clone(&ran);
    let dropped_capture = Arc::new(AtomicBool::new(false));
    struct DropFlag(Arc<AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let capture = DropFlag(Arc::clone(&dropped_capture));
    let queued = jobs::start_with_revoke_check(
        Request {
            key: (0x3310, None),
            device: 9,
            stage: "compute",
            digest: [3; 32],
            heavy: true,
        },
        move || -> GpuResult<()> {
            let _keep = capture;
            ran_clone.fetch_add(1, Ordering::SeqCst);
            Ok(())
        },
        Some(Arc::new(move || check_revoked.load(Ordering::Acquire))),
    )
    .expect("queued thread");

    // Revoke session 9 while device 8's blockers still hold every heavy slot.
    revoked.store(true, Ordering::Release);
    note_session_revoked();
    let result = queued
        .wait_done_timeout(SOON)
        .expect("queued job did not cancel");
    assert_eq!(result, Err(GpuError::DeviceLost));
    assert_eq!(ran.load(Ordering::SeqCst), 0, "compile must not have run");
    assert!(
        dropped_capture.load(Ordering::Acquire),
        "compile captures must drop before waiters wake"
    );

    for (_, held) in &blockers {
        held.release.send(()).unwrap();
    }
    drain(8);
    drain(9);
}

#[test]
fn session_revoked_before_worker_starts_cancels_queued_heavy_and_light_jobs() {
    let _guard = lock();
    // Fill all 4 test-cap heavy slots so the heavy job queues in `admission::enter`.
    let mut blockers = Vec::new();
    for i in 0..4 {
        let (job, held) = held_job(0x3400 + i, 12, true);
        held.entered.recv_timeout(SOON).expect("blocker entered");
        blockers.push((job, held));
    }

    // Revoke BEFORE spawning the workers, reproducing the race where `note_session_revoked()`
    // runs before `Job::run` starts executing on its worker thread.
    let revoked = Arc::new(AtomicBool::new(true));
    note_session_revoked();

    struct DropFlag(Arc<AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let spawn = |key: u64, heavy: bool| {
        let check = Arc::clone(&revoked);
        let ran = Arc::new(AtomicUsize::new(0));
        let ran_bg = Arc::clone(&ran);
        let dropped = Arc::new(AtomicBool::new(false));
        let capture = DropFlag(Arc::clone(&dropped));
        let job = jobs::start_with_revoke_check(
            Request {
                key: (key, None),
                device: 13,
                stage: "compute",
                digest: [4; 32],
                heavy,
            },
            move || -> GpuResult<()> {
                let _keep = capture;
                ran_bg.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
            Some(Arc::new(move || check.load(Ordering::Acquire))),
        )
        .expect("compile thread");
        (job, ran, dropped)
    };

    let (heavy_job, heavy_ran, heavy_dropped) = spawn(0x3410, true);
    let (light_job, light_ran, light_dropped) = spawn(0x3411, false);

    assert_eq!(
        heavy_job
            .wait_done_timeout(SOON)
            .expect("pre-revoked heavy job did not cancel"),
        Err(GpuError::DeviceLost)
    );
    assert_eq!(
        light_job
            .wait_done_timeout(SOON)
            .expect("pre-revoked light job did not cancel"),
        Err(GpuError::DeviceLost)
    );
    assert_eq!(heavy_ran.load(Ordering::SeqCst), 0);
    assert_eq!(light_ran.load(Ordering::SeqCst), 0);
    assert!(heavy_dropped.load(Ordering::Acquire));
    assert!(light_dropped.load(Ordering::Acquire));

    for (_, held) in &blockers {
        held.release.send(()).unwrap();
    }
    drain(12);
    drain(13);
}

fn writes(ranges: &[(u64, u64)]) -> Writes {
    Writes {
        ranges: ranges.to_vec(),
        unknown: false,
    }
}

#[test]
fn what_a_left_out_dispatch_may_have_written_blocks_reads_until_it_runs() {
    let _guard = lock();
    stale::clear_all();
    stale::mark(0x11, 10, &writes(&[(0x1000, 0x100)]));
    stale::mark(0x11, 10, &writes(&[(0x4000, 0x10)]));
    assert!(stale::blocks(0x10f0, 4, 0) && stale::blocks(0x4000, 4, 0));
    assert!(!stale::blocks(0x1100, 0x100, 0) && !stale::blocks(0x3ff0, 0x10, 0));
    assert!(
        stale::blocks(0, 4, 0),
        "no address, so it may be any of them"
    );
    // A known range stays stale after the compile, until the dispatch runs.
    stale::compiled(0x11, true);
    assert!(stale::blocks(0x1000, 4, 100));
    stale::ran(0x11);
    assert!(!stale::any());
}

#[test]
fn unknown_writes_block_every_read_and_are_forgotten_in_time() {
    let _guard = lock();
    stale::clear_all();
    let unknown = Writes {
        ranges: Vec::new(),
        unknown: true,
    };
    stale::mark(0x12, 11, &unknown);
    assert!(stale::blocks(0x9999, 4, 0));
    // However many presents pass while it compiles.
    assert!(stale::blocks(0x9999, 4, 1000));
    stale::compiled(0x12, true);
    assert!(stale::blocks(0x9999, 4, 1000));
    assert!(stale::blocks(0x9999, 4, 1000 + UNKNOWN_KEPT_PRESENTS - 1));
    assert!(!stale::blocks(0x9999, 4, 1000 + UNKNOWN_KEPT_PRESENTS));
    assert!(!stale::any());
    // A pipeline that cannot be made is left out for good and blocks nothing, as ever.
    stale::mark(0x13, 11, &unknown);
    stale::compiled(0x13, false);
    assert!(!stale::any());
}

#[test]
fn stale_wait_guard_cleans_up_without_leaving_out_and_preserves_left_out_entries() {
    let _guard = lock();
    stale::clear_all();
    let unknown = Writes {
        ranges: Vec::new(),
        unknown: true,
    };

    // Empty writes take no entry.
    assert!(stale::begin_wait(0x20, 20, &Writes::default()).is_none());
    assert!(!stale::any());

    // Two waiters in `Waiting`: `compiled(true)` while waiting leaves cleanup to `WaitGuard::drop`,
    // and the entry is removed once the last waiter leaves without leaving out work.
    let g1 = stale::begin_wait(0x21, 20, &unknown).expect("first wait guard");
    let g2 = stale::begin_wait(0x21, 20, &unknown).expect("second wait guard");
    assert!(stale::blocks(0x1000, 4, 0));
    stale::compiled(0x21, true);
    drop(g1);
    assert!(stale::any(), "second waiter is still active");
    drop(g2);
    assert!(!stale::any(), "no dispatch was left out");

    // Promoting `Waiting -> Compiling` via `mark` survives `WaitGuard::drop`, then `compiled(true)`
    // moves to `Compiled` and expires after `UNKNOWN_KEPT_PRESENTS`.
    let g3 = stale::begin_wait(0x22, 20, &unknown).expect("wait guard");
    stale::mark(0x22, 20, &unknown);
    drop(g3);
    assert!(stale::blocks(0x1000, 4, 100));
    stale::compiled(0x22, true);
    assert!(stale::blocks(0x1000, 4, 100));
    assert!(stale::blocks(0x1000, 4, 100 + UNKNOWN_KEPT_PRESENTS - 1));
    assert!(!stale::blocks(0x1000, 4, 100 + UNKNOWN_KEPT_PRESENTS));
    assert!(!stale::any());

    // A failed compile removes a `Waiting` entry immediately; dropping the guard afterwards is safe.
    let g4 = stale::begin_wait(0x23, 20, &writes(&[(0x2000, 0x40)])).expect("wait guard");
    stale::compiled(0x23, false);
    assert!(!stale::any());
    drop(g4);
    assert!(!stale::any());
}

#[test]
fn finish_and_mark_left_out_serialize_under_job_state_without_stranding_compiling() {
    let _guard = lock();
    stale::clear_all();
    let unknown = Writes {
        ranges: Vec::new(),
        unknown: true,
    };

    // 1. Both sides of the result/STALE handoff must hold `Job::state` while updating `STALE`,
    // eliminating the cross-lock Store-Load race. Probe from a separate thread so we never depend
    // on same-thread `Mutex::try_lock` behavior on any OS.
    let checked_job = Arc::new(jobs::Job::new_for_test(40));
    let checks = Arc::new(AtomicUsize::new(0));
    let job_for_hook = Arc::clone(&checked_job);
    let checks_for_hook = Arc::clone(&checks);
    {
        let _hook = stale::install_handoff_hook(move || {
            let held = std::thread::scope(|s| {
                s.spawn(|| job_for_hook.is_state_locked_for_test())
                    .join()
                    .unwrap()
            });
            assert!(
                held,
                "Job::state must stay locked across the result/STALE handoff"
            );
            checks_for_hook.fetch_add(1, Ordering::Relaxed);
        });
        checked_job.mark_left_out_stale(0x4101, 40, None, &unknown);
        checked_job.finish_for_test(0x4101, Ok(()));
    }
    assert_eq!(checks.load(Ordering::Relaxed), 2);
    assert!(!stale::is_compiling(0x4101));
    assert!(stale::blocks(0x1000, 4, 100));
    assert!(!stale::blocks(0x1000, 4, 100 + UNKNOWN_KEPT_PRESENTS));
    assert!(!stale::any());

    // 2. Bad order: `finish(Ok)` runs before `mark_left_out_stale` (with an active `WaitGuard`).
    // The entry must enter `Phase::Compiled` directly (never stranded in `Phase::Compiling`),
    // survive `WaitGuard::drop`, block reads for the skipped dispatch, and expire cleanly.
    let job_ok = jobs::Job::new_for_test(41);
    let guard = job_ok
        .begin_wait_stale(0x4102, 41, None, &unknown)
        .expect("waiting guard before finish");
    job_ok.finish_for_test(0x4102, Ok(()));
    job_ok.mark_left_out_stale(0x4102, 41, None, &unknown);
    drop(guard);
    assert!(!stale::is_compiling(0x4102));
    assert!(stale::blocks(0x1000, 4, 200));
    assert!(!stale::blocks(0x1000, 4, 200 + UNKNOWN_KEPT_PRESENTS));
    assert!(!stale::any());
    assert!(
        job_ok
            .begin_wait_stale(0x4102, 41, None, &unknown)
            .is_none(),
        "begin_wait_stale after finish must not insert a Waiting entry"
    );
    assert!(!stale::any());

    // 3. Both orders on compile error leave no stale entry behind.
    let job_err_a = jobs::Job::new_for_test(42);
    job_err_a.mark_left_out_stale(0x4103, 42, None, &unknown);
    assert!(stale::is_compiling(0x4103));
    job_err_a.finish_for_test(0x4103, Err(GpuError::DeviceLost));
    assert!(!stale::any());

    let job_err_b = jobs::Job::new_for_test(43);
    job_err_b.finish_for_test(0x4104, Err(GpuError::DeviceLost));
    job_err_b.mark_left_out_stale(0x4104, 43, None, &unknown);
    assert!(!stale::any());
}

#[test]
fn a_failed_compile_has_had_its_last_say_before_the_pipeline_is_tried_again() {
    const PIPELINE: u64 = 0x4301;
    let _guard = lock();
    stale::clear_all();
    let failing = Arc::new(jobs::Job::new_for_test(45));
    jobs::list_for_test((PIPELINE, None), &failing);
    let (marked_tx, marked) = channel();
    let retry = Arc::new(Mutex::new(None));
    {
        let retry_in_hook = Arc::clone(&retry);
        let _hook = stale::install_handoff_hook(move || {
            // The pipeline is tried again, and a dispatch of it left out, while the failed
            // compile is still ending.
            let marked_tx = marked_tx.clone();
            let thread = std::thread::spawn(move || {
                let (job, held) = held_job(PIPELINE, 45, false);
                let unknown = Writes {
                    ranges: Vec::new(),
                    unknown: true,
                };
                job.mark_left_out_stale(PIPELINE, 45, None, &unknown);
                marked_tx.send(()).ok();
                (job, held)
            });
            // Long enough to get as far as it can.
            marked.recv_timeout(Duration::from_millis(300)).ok();
            *retry_in_hook.lock().unwrap() = Some(thread);
        });
        failing.finish_for_test(PIPELINE, Err(GpuError::DeviceLost));
    }
    let thread = retry.lock().unwrap().take().expect("the hook ran");
    let (job, held) = thread.join().expect("retried");
    assert!(!Arc::ptr_eq(&job, &failing), "a new compile");
    assert!(
        stale::is_compiling(PIPELINE),
        "what the retry left out is still noted"
    );
    held.release.send(()).unwrap();
    drain(45);
    stale::clear_all();
}

#[test]
fn a_late_waiter_of_a_failed_compile_leaves_the_entry_of_its_retry() {
    const PIPELINE: u64 = 0x4302;
    let _guard = lock();
    stale::clear_all();
    let first = writes(&[(0x1000, 0x40)]);
    let second = writes(&[(0x8000, 0x40)]);

    let failed = jobs::Job::new_for_test(46);
    let late = failed
        .begin_wait_stale(PIPELINE, 46, None, &first)
        .expect("waiting");
    failed.finish_for_test(PIPELINE, Err(GpuError::DeviceLost));
    assert!(!stale::any());

    // The retry waits. The first waiter wakes up only now.
    let retry = jobs::Job::new_for_test(46);
    let waiting = retry
        .begin_wait_stale(PIPELINE, 46, None, &second)
        .expect("waiting again");
    drop(late);
    assert!(stale::blocks(0x8000, 4, 0), "the retry still waits");

    // It gave up at the ceiling and notes what it left out only now.
    failed.mark_left_out_stale(PIPELINE, 46, None, &first);
    assert!(stale::blocks(0x8000, 4, 0), "the retry still waits");
    assert!(!stale::blocks(0x1000, 4, 0));

    retry.mark_left_out_stale(PIPELINE, 46, None, &second);
    drop(waiting);
    failed.mark_left_out_stale(PIPELINE, 46, None, &first);
    assert!(stale::is_compiling(PIPELINE));
    stale::clear_all();
}

/// Held compiles on every thread there is for small ones, all of them running.
fn all_small_threads_busy(key: u64, device: u64) -> Vec<(Arc<jobs::Job>, Held)> {
    let (threads, _) = admission::compile_threads();
    let held: Vec<_> = (0..threads as u64)
        .map(|i| held_job(key + i, device, false))
        .collect();
    for (_, held) in &held {
        held.entered.recv_timeout(SOON).expect("running");
    }
    held
}

#[test]
fn a_compile_without_a_thread_waits_in_the_queue_and_is_not_compiling() {
    let _guard = lock();
    let busy = all_small_threads_busy(0x4400, 46);
    let compiles = || super::pipeline_wait_snapshot().background_compiles;
    let before = compiles();
    let (queued, next) = held_job(0x44F0, 46, false);
    let (other, gone) = held_job(0x44F1, 47, false);
    assert!(
        next.entered
            .recv_timeout(Duration::from_millis(300))
            .is_err(),
        "no thread for it yet"
    );
    assert_eq!(queued.age(), Duration::ZERO);
    assert_eq!(compiles(), before);
    // Closing a device does not wait for a thread for what it has queued.
    drain(47);
    assert_eq!(other.result(), Some(Err(super::COMPILING)));
    assert_eq!(gone.ran.load(Ordering::SeqCst), 0);

    busy[0].1.release.send(()).unwrap();
    next.entered.recv_timeout(SOON).expect("the free thread");
    assert_eq!(compiles(), before + 1);
    for (_, held) in &busy[1..] {
        held.release.send(()).unwrap();
    }
    next.release.send(()).unwrap();
    drain(46);
}

#[test]
fn a_compile_that_is_waited_for_goes_ahead_of_those_nobody_waits_for() {
    let _guard = lock();
    let busy = all_small_threads_busy(0x4500, 48);
    let (_unawaited, first) = held_job(0x45F0, 48, false);
    let (awaited, second) = held_job(0x45F1, 48, false);
    std::thread::scope(|scope| {
        // Bounded, so that a failure ends the test.
        let from = Instant::now();
        let awaited_here = &awaited;
        let waiter =
            scope.spawn(move || awaited_here.wait_unless_stalled(SOON * 2, move || from.elapsed()));
        let started = Instant::now();
        while !awaited.is_wanted() {
            assert!(started.elapsed() < SOON);
            std::thread::sleep(Duration::from_millis(1));
        }
        busy[0].1.release.send(()).unwrap();
        second
            .entered
            .recv_timeout(SOON)
            .expect("the one waited for");
        assert!(first.entered.try_recv().is_err(), "queued before it");
        second.release.send(()).unwrap();
        assert_eq!(waiter.join().unwrap(), Waited::Ready(Ok(())));
    });
    first.release.send(()).unwrap();
    for (_, held) in &busy[1..] {
        held.release.send(()).unwrap();
    }
    drain(48);
}

#[test]
fn compile_threads_are_bounded_by_cores_and_memory() {
    let gib = |g: u64| g << 30;
    let threads = admission::compile_threads_for;
    assert_eq!(threads(16, Some(gib(64))), (24, 8));
    assert_eq!(threads(64, Some(gib(128))), (24, 8));
    assert_eq!(threads(16, Some(gib(32))), (12, 4));
    assert_eq!(threads(16, Some(gib(16))), (6, 2));
    assert_eq!(threads(16, None), (14, 2));
    assert_eq!(threads(4, Some(gib(64))), (7, 1));
    assert_eq!(threads(1, None), (3, 1));
}

#[test]
fn older_present_interval_never_resets_or_charges_newer_budget() {
    let mut budget = Budget::default();
    let t0 = Instant::now();
    let d2 = budget.until(&interval(2), t0);
    assert_eq!(d2, t0 + Duration::from_secs(8));
    budget.charge(&interval(2), t0, d2);

    // Spend 100 ms of interval 2's 2 s reserve.
    let g1 = budget.until(&interval(2), d2);
    assert_eq!(g1, d2 + Duration::from_millis(100));
    budget.charge(&interval(2), d2, g1);

    // A late waiter from older interval 1 must get `now` immediately and must not reset or
    // charge interval 2's state.
    assert_eq!(budget.until(&interval(1), g1), g1);
    budget.charge(&interval(1), t0, g1 + Duration::from_secs(5));

    // Interval 2 must still have exactly 1900 ms of reserve left (not reset to 8 s, not drained).
    let mut now = g1;
    let mut remaining_reserve = Duration::ZERO;
    loop {
        let until = budget.until(&interval(2), now);
        if until == now {
            break;
        }
        remaining_reserve += until - now;
        budget.charge(&interval(2), now, until);
        now = until;
    }
    assert_eq!(remaining_reserve, Duration::from_millis(1900));

    // Once interval 2 is exhausted, an older interval still cannot hand out a fresh limit to
    // itself or to subsequent interval 2 waiters.
    assert_eq!(budget.until(&interval(1), now), now);
    budget.charge(&interval(1), t0, now + Duration::from_secs(1));
    assert_eq!(budget.until(&interval(2), now), now);

    // A strictly newer interval resets normally and gets a fresh 8 s limit.
    assert_eq!(
        budget.until(&interval(3), now),
        now + Duration::from_secs(8)
    );

    // Exercise the shared `BUDGET` through `Job::wait_quietly` as well.
    let _guard = lock();
    super::exhaust_budget_for_test(10);
    let (job, held) = held_job(0x4201, 44, false);
    assert_eq!(job.wait_quietly(&interval(9)), None);
    assert_eq!(job.wait_quietly(&interval(10)), None);
    held.release.send(()).unwrap();
    drain(44);
}

#[test]
fn present_interval_read_retries_across_concurrent_present_and_bounds_retries() {
    // Before the first present (`count == 0`): returns `None` without even reading age.
    let mut age_reads = 0usize;
    assert_eq!(
        crate::trace::read_present_interval_ms(
            || 0,
            || {
                age_reads += 1;
                Some(123)
            },
        ),
        None
    );
    assert_eq!(age_reads, 0);

    // Cleared session (`age == None`): returns `None`.
    assert_eq!(crate::trace::read_present_interval_ms(|| 10, || None), None);

    // Simulate a present occurring right between reading `age_ms` (old 14.9 s age of interval 10)
    // and the second `read_presents()` (now 11): retry must pick up `(11, 0)`, never `(11, 14_900)`.
    let current_presents = std::cell::Cell::new(10u64);
    let mut current_age_ms = 14_900u64;
    let mut fired_present = false;
    let (presents, age_ms) = crate::trace::read_present_interval_ms(
        || current_presents.get(),
        || {
            let observed_age = current_age_ms;
            if !fired_present {
                fired_present = true;
                current_age_ms = 0;
                current_presents.set(11);
            }
            Some(observed_age)
        },
    )
    .expect("consistent present interval");
    assert_eq!((presents, age_ms), (11, 0));

    // Feeding the consistent pair into `Budget::until` grants the full 8 s limit instead of the
    // 100 ms deadline that the torn `(11, 14_900)` pair would have fixed for all waiters.
    let now = Instant::now();
    let mut budget = Budget::default();
    let consistent = Interval {
        since_present: Duration::from_millis(age_ms),
        ..interval(presents)
    };
    assert_eq!(budget.until(&consistent, now), now + Duration::from_secs(8));

    // Bounded retry: if presents advance on every single read, the loop terminates promptly and
    // reports the newest count with age `0 ms` (never the old age and never `None`).
    let mut step_presents = 20u64;
    let mut bounded_age_reads = 0usize;
    let bounded = crate::trace::read_present_interval_ms(
        || {
            step_presents += 1;
            step_presents
        },
        || {
            bounded_age_reads += 1;
            Some(14_900)
        },
    );
    assert_eq!(bounded_age_reads, 4);
    assert_eq!(bounded, Some((step_presents, 0)));

    // Live milestone path: `record_presented_frame` + `present_interval_ms` returns a matching
    // pair after a real present.
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let before = crate::trace::snapshot_gpu_execution_milestones().presented_frames;
    crate::trace::record_presented_frame();
    let (live_presents, live_age_ms) =
        crate::trace::present_interval_ms().expect("live present interval");
    assert!(live_presents >= before + 1);
    assert!(live_age_ms < 5_000, "fresh present age was {live_age_ms}ms");
}
