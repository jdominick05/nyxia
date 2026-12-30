//! A pipeline that is not compiled yet holds the guest's frame only so long.
//!
//! A title may watch its own frames: one that goes half a minute without a present can give up
//! for the rest of the run. So a compile runs on a thread of its own, and the thread that needs
//! it waits with a limit. Past the limit the work of that pipeline is left out, counted and named
//! in the skip log, the compile goes on, and the pipeline is used from the next time it is bound
//! after it is ready. Large compiles run side by side ([`admission`]).
//! No more than so many compile threads exist; what has none yet waits in a queue ([`queue`]).
//!
//! - Every bind's wait after the last present shares one limit, [`DEFAULT_LIMIT`] from the first
//!   of them; past it each further pipeline gets [`GRACE`], at most [`RESERVE`] in all. A limit
//!   set below the default has no such reserve. A pipeline once given up on is not waited for
//!   again.
//! - A compute dispatch is waited for until the title has gone [`CEILING`] without a present,
//!   whatever it writes. It may be the only one of its kind, a buffer filled once and read for
//!   minutes; nothing tells that before it has run, and it cannot be run later, when its
//!   constants, descriptors and resources have moved on. While other threads present, the wait
//!   goes on; only a compile that long on the presenting thread loses the dispatch. No wait,
//!   of either kind, goes past [`CEILING`] after the last present.
//! - What a left-out dispatch would have written is stale, so an `ExecuteIndirect` that reads
//!   there is left out as well ([`stale`]).
//! - Everything before the first present, and a run with the limit off, is compiled where it is
//!   needed, as before.
//!
//! What is left out is stale afterwards, or undefined where it was never written. Nothing is
//! cleared: with bindless and address-based access it is not known what a dispatch writes. What
//! a shader reads as an address or a count out of such memory is not guarded.

mod admission;
mod budget;
mod jobs;
mod queue;
mod stale;
mod templates;

#[cfg(test)]
mod tests;

/// Held by the tests that use the shared budget, compile jobs or stale set.
#[cfg(test)]
pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(not(test))]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};
use std::time::Duration;
#[cfg(test)]
use std::time::Instant;

use gantry_host_api::GpuError;

pub(crate) use jobs::{Job, Waited, any_background_compile};
#[cfg(test)]
pub(crate) use jobs::{Request, start};
pub(crate) use stale::{Writes, any as anything_stale, forget as forget_stale, ran as stale_ran};
#[cfg(test)]
pub(crate) use stale::{clear_all as clear_stale_for_test, mark as mark_stale};
pub(crate) use templates::{compute, mesh, variant, variant_owned};

/// Monotonic template identity counter shared across graphics, mesh, and compute templates so
/// `JOBS` and `STALE` keys are never reused after a template is dropped.
static NEXT_TEMPLATE_ID: AtomicU64 = AtomicU64::new(1);

/// Allocate a unique non-zero template identity (`Relaxed`: single atomic modification order).
pub(crate) fn next_template_id() -> u64 {
    NEXT_TEMPLATE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Exhaust the current test present interval's wait budget so bounded waits time out immediately
/// without sleeping for real time.
#[cfg(test)]
pub(crate) fn exhaust_budget_for_test(presents: u64) {
    budget::BUDGET
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .exhaust_for_test(presents);
}

/// Reset the shared test wait budget back to its initial state between `TEST_LOCK` tests so
/// monotonic interval checks never depend on test execution order.
#[cfg(test)]
pub(crate) fn reset_budget_for_test() {
    budget::BUDGET
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .reset_for_test();
}

/// What a pipeline that is not ready yet is refused with, and named by in the skip log.
pub(crate) const COMPILING: GpuError = GpuError::Unsupported("compiling");
/// Left out although its bindings do not say what it writes.
pub(crate) const WRITES_UNKNOWN: &str = "compiling_writes_unknown";

/// Milliseconds of compile waiting after a present; `0` or `off` waits for every compile, as
/// before.
pub const PIPELINE_WAIT_ENV: &str = "NYXIA_PIPELINE_WAIT_MS";

// ---------------------------------------------------------------------------------------------
// Limits (single place, with the reason for each)
// ---------------------------------------------------------------------------------------------

/// Default shared bind-wait budget per present interval from its first wait: long enough for
/// ordinary compiles to finish in-frame while leaving headroom below [`CEILING`].
const DEFAULT_LIMIT: Duration = Duration::from_secs(8);
/// Half of a ~30 s frame watchdog with headroom for the rest of the frame: no bind or compute
/// dispatch wait goes past it.
#[cfg_attr(test, allow(dead_code))]
const CEILING: Duration = Duration::from_secs(15);
/// Per-pipeline wait slice once the interval limit is spent, so fast late-arriving compiles can
/// still finish in the same interval without stalling it.
const GRACE: Duration = Duration::from_millis(100);
/// Total cap across all [`GRACE`] slices in one present interval; the slices end at [`CEILING`]
/// like every wait.
const RESERVE: Duration = Duration::from_secs(2);

/// Free physical RAM (and on Windows, free commit) that no additional concurrent large compile
/// may consume: 500 MiB safety floor for the OS and title plus margin.
const FLOOR_BYTES: u64 = 640 << 20;
/// Conservative working-set reservation per concurrent large compile until its allocation shows
/// up in live free-memory readings (checked against `free_ram_drop_mib` in the log).
const PER_COMPILE_BYTES: u64 = 512 << 20;
/// Memory-sampler polling and admission-waiter recheck cadence: prompt enough to notice freed
/// memory without spinning on OS probes.
const SAMPLE_INTERVAL: Duration = Duration::from_millis(200);
/// Logical cores kept free for the title, driver and OS before starting extra large compiles.
const RESERVED_TITLE_CORES: usize = 4;
/// Minimum concurrent large compiles: one always runs; 2- and 4-core hosts run large compiles
/// one at a time so the title keeps cores to render and present.
const MIN_PARALLEL_HEAVY: usize = 1;
/// Hard ceiling on concurrent large compiles regardless of core count and RAM, capping driver
/// and translator contention.
const MAX_PARALLEL_HEAVY: usize = 8;
/// Total-RAM tier bounds and caps (matching `pipeline_prewarm`): keep a high-core 16 GiB
/// machine or a platform without a live free-RAM probe (e.g. macOS) from launching too many
/// large compiles before their allocations show up.
const RAM_TIER_16_GIB: u64 = 16 << 30;
const RAM_TIER_36_GIB: u64 = 36 << 30;
const RAM_TIER_64_GIB: u64 = 64 << 30;
const RAM_CAP_16_GIB: usize = 2;
const RAM_CAP_36_GIB: usize = 4;
const RAM_CAP_64_GIB: usize = 8;
const UNKNOWN_RAM_CAP: usize = 2;

/// Most compile threads, small and large compiles together: each may hold a whole translation,
/// and a title can ask for hundreds of pipelines in one frame.
const MAX_COMPILE_THREADS: usize = 32;
/// Fewest on a machine with one or two cores, so that a waited-for compile has a thread beside
/// long ones.
const MIN_COMPILE_THREADS: usize = 4;
/// Caps for small machines and for one whose memory cannot be probed.
const THREADS_16_GIB: usize = 8;
const THREADS_36_GIB: usize = 16;
const THREADS_UNKNOWN_RAM: usize = 16;

/// Per-thread stack size for `nyxia-pso-compile` workers: the translator recurses as deeply as
/// the offline warm workers allow for.
const COMPILE_STACK_BYTES: usize = 64 << 20;
/// Minimum duration for logging a completed large compile that was not given up on, recording
/// `free_ram_drop_mib` for tuning [`PER_COMPILE_BYTES`].
const REPORTED_SLOW_COMPILE: Duration = Duration::from_secs(2);

/// Presents after a compiled pipeline finishes before a left-out dispatch with unknown writes
/// is forgotten: a per-frame dispatch rebinds long before then; a one-shot dispatch never will.
pub(crate) const UNKNOWN_KEPT_PRESENTS: u64 = 4;
/// Largest descriptor-table UAV range scanned when classifying a pending compute dispatch's
/// written addresses; wider (e.g. bindless/unbounded) ranges classify as unknown writes.
pub(crate) const MAX_SEARCHED_UAV_SLOTS: u32 = 4096;

fn parse_limit(value: Option<&str>) -> Option<Duration> {
    match value.map(str::trim) {
        Some(text) if text.eq_ignore_ascii_case("off") => None,
        Some(text) => match text.parse::<u64>() {
            Ok(0) => None,
            Ok(ms) => Some(Duration::from_millis(ms)),
            Err(_) => Some(DEFAULT_LIMIT),
        },
        None => Some(DEFAULT_LIMIT),
    }
}

/// Where the present interval stands.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Interval {
    pub(crate) limit: Duration,
    pub(crate) ceiling: Duration,
    /// Bytecode from this size on takes its turn among the large compiles.
    pub(crate) heavy_bytes: u64,
    /// Presents so far; a new number starts a new interval.
    pub(crate) presents: u64,
    pub(crate) since_present: Duration,
}

/// `None` when compiles are waited for as long as they take: switched off, or nothing has been
/// presented yet.
#[cfg(not(test))]
pub(crate) fn interval() -> Option<Interval> {
    static LIMIT: OnceLock<Option<Duration>> = OnceLock::new();
    let limit =
        (*LIMIT.get_or_init(|| parse_limit(std::env::var(PIPELINE_WAIT_ENV).ok().as_deref())))?;
    let (presents, since_present_ms) = crate::trace::present_interval_ms()?;
    static HEAVY: OnceLock<u64> = OnceLock::new();
    Some(Interval {
        limit,
        ceiling: CEILING,
        heavy_bytes: *HEAVY.get_or_init(|| {
            crate::pipeline_prewarm::HeavyCompileGateConfig::from_env()
                .heavy_bytecode_threshold_bytes
        }),
        presents,
        since_present: Duration::from_millis(since_present_ms),
    })
}

/// How long the title has been without a present, read anew each time.
#[cfg(not(test))]
pub(crate) fn since_last_present() -> Duration {
    crate::trace::ms_since_last_present().map_or(Duration::MAX, Duration::from_millis)
}

/// Tests switch it on for their own thread.
#[cfg(test)]
pub(crate) fn interval() -> Option<Interval> {
    TEST_INTERVAL.with(std::cell::Cell::get)
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_INTERVAL: std::cell::Cell<Option<Interval>> =
        const { std::cell::Cell::new(None) };
    pub(crate) static TEST_PRESENTED: std::cell::Cell<Option<Instant>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn since_last_present() -> Duration {
    TEST_PRESENTED
        .get()
        .map_or(Duration::MAX, |at| at.elapsed())
}

#[derive(Default)]
struct Counters {
    background_compiles: AtomicU64,
    left_out_graphics: AtomicU64,
    left_out_compute: AtomicU64,
    left_out_compute_writes_unknown: AtomicU64,
    indirect_left_out: AtomicU64,
    lists_with_gap: AtomicU64,
    replayed_lists_with_gap: AtomicU64,
}

static COUNTERS: Counters = Counters {
    background_compiles: AtomicU64::new(0),
    left_out_graphics: AtomicU64::new(0),
    left_out_compute: AtomicU64::new(0),
    left_out_compute_writes_unknown: AtomicU64::new(0),
    indirect_left_out: AtomicU64::new(0),
    lists_with_gap: AtomicU64::new(0),
    replayed_lists_with_gap: AtomicU64::new(0),
};

/// `Release`-stored whenever any command list records a compiling/stale gap; `Acquire`-loaded
/// by [`crate::skip_ledger::any_skip`] so `ExecuteCommandLists` stamps gap counters even when a
/// list only skipped stale `ExecuteIndirect` calls and has no skip-ledger rows.
static ANY_GAP: AtomicBool = AtomicBool::new(false);

/// Whether any work in this process was left out because a pipeline was compiling or stale.
pub(crate) fn any_gap() -> bool {
    ANY_GAP.load(Ordering::Acquire)
}

/// Record that a list recorded a compiling/stale gap so submission stamps its gap counters.
pub(crate) fn mark_any_gap() {
    ANY_GAP.store(true, Ordering::Release);
}

/// A `SessionHostGpu` was revoked: end the queued compiles that belong to it, which releases
/// their template/host/reaper references, and remove its stale entries, without waiting for
/// running compiles.
pub(crate) fn note_session_revoked() {
    jobs::cancel_revoked();
    // Full `SeqCst` fence between `RevocableHost::revoke` (already published before this call)
    // and `stale::clear_revoked_sessions`'s read of `ENTRIES`/`STALE`. Paired with the `SeqCst`
    // fence in `wait_for_compute` between `mark_left_out_stale` and `refused_by_closed_session`:
    // by C++20/Rust fence-fence SC coherence, at least one side sees the other on x86-64 and
    // ARM64 so a revoked session cannot strand a stale entry.
    fence(Ordering::SeqCst);
    stale::clear_revoked_sessions();
}

/// Cancel queued compiles for `device`, wait for its running compiles to finish and release
/// their handles, and drop any stale-output entries recorded for `device`.
pub(crate) fn drain(device: u64) {
    jobs::drain(device);
    stale::clear_device(device);
}

/// What the limit did in this process, for the run summary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineWaitSnapshot {
    pub background_compiles: u64,
    /// Pipelines given up on, each counted once.
    pub left_out_graphics: u64,
    pub left_out_compute: u64,
    pub left_out_compute_writes_unknown: u64,
    /// `ExecuteIndirect` calls left out because their arguments may be stale.
    pub indirect_left_out: u64,
    /// Submitted command lists that lack work because a pipeline was not ready.
    pub lists_with_gap: u64,
    /// Of those, submissions of such a list again, without a `Reset` in between.
    pub replayed_lists_with_gap: u64,
    /// The least free physical memory seen while a background compile ran.
    pub lowest_free_ram_mib: Option<u64>,
}

/// What the limit did so far.
#[must_use]
pub fn pipeline_wait_snapshot() -> PipelineWaitSnapshot {
    let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
    PipelineWaitSnapshot {
        background_compiles: load(&COUNTERS.background_compiles),
        left_out_graphics: load(&COUNTERS.left_out_graphics),
        left_out_compute: load(&COUNTERS.left_out_compute),
        left_out_compute_writes_unknown: load(&COUNTERS.left_out_compute_writes_unknown),
        indirect_left_out: load(&COUNTERS.indirect_left_out),
        lists_with_gap: load(&COUNTERS.lists_with_gap),
        replayed_lists_with_gap: load(&COUNTERS.replayed_lists_with_gap),
        lowest_free_ram_mib: admission::lowest_free_ram_mib(),
    }
}

/// A list with work left out has been submitted, `before` times already since its `Reset`.
pub(crate) fn note_submitted_gap(before: u32) {
    let counter = if before == 0 {
        &COUNTERS.lists_with_gap
    } else {
        &COUNTERS.replayed_lists_with_gap
    };
    counter.fetch_add(1, Ordering::Relaxed);
}

/// Count and name a pipeline the first time it is given up on for `reason`.
pub(crate) fn note_left_out(job: &Job, reason: &'static str, held: Duration) {
    mark_any_gap();
    let counter = match (job.stage(), reason) {
        (_, WRITES_UNKNOWN) => &COUNTERS.left_out_compute_writes_unknown,
        ("compute", _) => &COUNTERS.left_out_compute,
        _ => &COUNTERS.left_out_graphics,
    };
    counter.fetch_add(1, Ordering::Relaxed);
    eprintln!(
        "[nyxia-d3d12] pipeline_wait left_out stage={} shader={} reason={reason} held_ms={} \
         compiling_ms={}",
        job.stage(),
        job.shader(),
        held.as_millis(),
        job.age().as_millis()
    );
}

/// Whether an `ExecuteIndirect` must not read `len` bytes at a guest address.
pub(crate) fn reads_stale(address: u64, len: u64) -> bool {
    stale::any() && interval().is_some_and(|i| stale::blocks(address, len, i.presents))
}

/// Count an `ExecuteIndirect` left out for stale arguments, and say so now and then.
pub(crate) fn note_indirect_left_out() {
    mark_any_gap();
    let count = COUNTERS.indirect_left_out.fetch_add(1, Ordering::Relaxed) + 1;
    if count.is_power_of_two() {
        eprintln!("[nyxia-d3d12] pipeline_wait left_out indirect reason=stale_arguments n={count}");
    }
}
