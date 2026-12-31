//! Which large compiles run side by side: as many as cores and free memory allow. One that runs
//! alone always starts. Which of the queued ones takes a free turn is [`super::queue`]'s choice.

use std::collections::{BTreeMap, VecDeque};
#[cfg(not(test))]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Instant;

use super::{
    FLOOR_BYTES, MAX_COMPILE_THREADS, MAX_PARALLEL_HEAVY, MIN_COMPILE_THREADS, MIN_PARALLEL_HEAVY,
    PER_COMPILE_BYTES, RAM_CAP_16_GIB, RAM_CAP_36_GIB, RAM_CAP_64_GIB, RAM_TIER_16_GIB,
    RAM_TIER_36_GIB, RAM_TIER_64_GIB, RESERVED_TITLE_CORES, SAMPLE_INTERVAL, THREADS_16_GIB,
    THREADS_36_GIB, THREADS_UNKNOWN_RAM, UNKNOWN_RAM_CAP,
};

/// Concurrency cap for large compiles given `cores` logical CPUs and optional total RAM.
///
/// Leaves [`RESERVED_TITLE_CORES`] for the title, driver and OS (running large compiles one at a
/// time on 1–4 core hosts), and applies static RAM-tier ceilings so a high-core 16 GiB host or a
/// platform whose live free memory cannot be probed (e.g. macOS) cannot start too many large
/// compiles before their allocations show up.
pub(super) fn compile_cap_for(cores: usize, total_ram_bytes: Option<u64>) -> usize {
    let by_cores = cores
        .saturating_sub(RESERVED_TITLE_CORES)
        .clamp(MIN_PARALLEL_HEAVY, MAX_PARALLEL_HEAVY);
    let by_ram = match total_ram_bytes {
        Some(bytes) if bytes <= RAM_TIER_16_GIB => RAM_CAP_16_GIB,
        Some(bytes) if bytes <= RAM_TIER_36_GIB => RAM_CAP_36_GIB,
        Some(bytes) if bytes <= RAM_TIER_64_GIB => RAM_CAP_64_GIB,
        Some(_) => MAX_PARALLEL_HEAVY,
        None => UNKNOWN_RAM_CAP,
    };
    by_cores.min(by_ram).max(MIN_PARALLEL_HEAVY)
}

/// Compile threads for `cores` logical CPUs and optional total RAM, as
/// `(for small compiles, for large ones)`: together at most [`MAX_COMPILE_THREADS`], and as many
/// for large ones as may run at once.
pub(super) fn compile_threads_for(cores: usize, total_ram_bytes: Option<u64>) -> (usize, usize) {
    let by_ram = match total_ram_bytes {
        Some(bytes) if bytes <= RAM_TIER_16_GIB => THREADS_16_GIB,
        Some(bytes) if bytes <= RAM_TIER_36_GIB => THREADS_36_GIB,
        Some(_) => MAX_COMPILE_THREADS,
        None => THREADS_UNKNOWN_RAM,
    };
    let all = cores
        .saturating_mul(2)
        .clamp(MIN_COMPILE_THREADS, MAX_COMPILE_THREADS)
        .min(by_ram);
    let large = compile_cap_for(cores, total_ram_bytes).min(all - 1);
    (all - large, large)
}

#[cfg(not(test))]
pub(super) fn compile_threads() -> (usize, usize) {
    static THREADS: OnceLock<(usize, usize)> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        let total_ram = crate::pipeline_prewarm::probe_system_memory().map(|m| m.total_phys_bytes);
        compile_threads_for(cores, total_ram)
    })
}

/// Tests do not depend on the CI runner's core count or installed RAM.
#[cfg(test)]
pub(super) fn compile_threads() -> (usize, usize) {
    compile_threads_for(8, Some(RAM_TIER_64_GIB))
}

#[cfg(not(test))]
fn compile_cap() -> usize {
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let total_ram = crate::pipeline_prewarm::probe_system_memory().map(|m| m.total_phys_bytes);
    compile_cap_for(cores, total_ram)
}

/// Tests do not depend on the CI runner's core count or installed RAM.
#[cfg(test)]
fn compile_cap() -> usize {
    compile_cap_for(8, Some(RAM_TIER_64_GIB))
}

/// Free physical memory and, where the OS has one, free commit.
type Free = (u64, Option<u64>);

#[cfg(not(test))]
fn free() -> Option<Free> {
    crate::pipeline_prewarm::probe_system_memory()
        .map(|m| (m.avail_phys_bytes, m.avail_commit_bytes))
}

/// Tests do not depend on how full the machine is.
#[cfg(test)]
fn free() -> Option<Free> {
    Some((64 << 30, None))
}

/// What the running compiles need and have not yet taken, given the free memory when each started,
/// oldest first, and the free memory now.
///
/// One fall in free memory is counted once, however many run. It can only stand for compiles that
/// ran while it happened, so the youngest ones are also looked at without the older: what was
/// allocated during one long compile says nothing about those that have just started.
fn not_yet_taken(started_with: &[Option<u64>], now: u64) -> u64 {
    let mut most_free = 0;
    let mut unshown = 0;
    for (younger, start) in started_with.iter().rev().enumerate() {
        most_free = most_free.max(start.unwrap_or(0));
        let need = PER_COMPILE_BYTES.saturating_mul(younger as u64 + 1);
        unshown = unshown.max(need.saturating_sub(most_free.saturating_sub(now)));
    }
    unshown
}

/// Whether one more may start beside those running, given the free memory when each of them
/// started, oldest first. What they need and have not yet taken stays reserved for as long as
/// they run.
pub(super) fn may_start(started_with: &[Option<u64>], cap: usize, free: Option<Free>) -> bool {
    if started_with.is_empty() {
        return true;
    }
    if started_with.len() >= cap {
        return false;
    }
    // Unknown memory still obeys `cap` (which caps unknown-RAM platforms at `UNKNOWN_RAM_CAP`).
    free.is_none_or(|(phys, commit)| {
        let need = FLOOR_BYTES
            .saturating_add(not_yet_taken(started_with, phys))
            .saturating_add(PER_COMPILE_BYTES);
        phys >= need && commit.is_none_or(|c| c >= need)
    })
}

struct Running {
    free_at_start: Option<u64>,
    free_low: Option<u64>,
}

#[derive(Default)]
struct Gate {
    next: u64,
    waiting: VecDeque<u64>,
    /// By ticket, so oldest first: turns are given in that order.
    running: BTreeMap<u64, Running>,
    sampling: bool,
}

static GATE: Mutex<Option<Gate>> = Mutex::new(None);
static CHANGED: Condvar = Condvar::new();
static LOWEST_FREE_MIB: AtomicU64 = AtomicU64::new(u64::MAX);

fn gate() -> MutexGuard<'static, Option<Gate>> {
    GATE.lock().unwrap_or_else(|p| p.into_inner())
}

pub(super) fn lowest_free_ram_mib() -> Option<u64> {
    Some(LOWEST_FREE_MIB.load(Ordering::Relaxed)).filter(|&mib| mib != u64::MAX)
}

/// The right to compile; given back on drop.
pub(super) struct Slot(u64);

impl Slot {
    /// How far free memory fell while this one ran: its own need, and whatever else was
    /// allocated meanwhile.
    pub(super) fn free_drop_mib(&self) -> u64 {
        let now = free().map(|(phys, _)| phys);
        gate()
            .get_or_insert_with(Gate::default)
            .running
            .get(&self.0)
            .and_then(|run| {
                let start = run.free_at_start?;
                let low = match (run.free_low, now) {
                    (Some(low), Some(now)) => low.min(now),
                    (Some(low), None) => low,
                    (None, Some(now)) => now,
                    (None, None) => start,
                };
                Some(start.saturating_sub(low) >> 20)
            })
            .unwrap_or(0)
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        gate()
            .get_or_insert_with(Gate::default)
            .running
            .remove(&self.0);
        CHANGED.notify_all();
    }
}

/// Note the free memory while anything compiles; exits promptly once the last slot drops.
fn sample() {
    loop {
        let now = free().map(|(phys, _)| phys);
        let mut guard = gate();
        let state = guard.get_or_insert_with(Gate::default);
        if state.running.is_empty() {
            state.sampling = false;
            return;
        }
        if let Some(now) = now {
            LOWEST_FREE_MIB.fetch_min(now >> 20, Ordering::Relaxed);
            for run in state.running.values_mut() {
                run.free_low = Some(run.free_low.map_or(now, |low| low.min(now)));
            }
        }
        let next = Instant::now() + SAMPLE_INTERVAL;
        loop {
            let state = guard.get_or_insert_with(Gate::default);
            if state.running.is_empty() {
                state.sampling = false;
                return;
            }
            let left = next.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            guard = CHANGED
                .wait_timeout(guard, left)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
    }
}

/// Wait for a turn. `None` once `cancelled` says so.
pub(super) fn enter(cancelled: impl Fn() -> bool) -> Option<Slot> {
    let cap = compile_cap();
    let mut guard = gate();
    let ticket = {
        let state = guard.get_or_insert_with(Gate::default);
        state.next += 1;
        state.waiting.push_back(state.next);
        state.next
    };
    loop {
        let should_probe = {
            let state = guard.get_or_insert_with(Gate::default);
            if cancelled() {
                state.waiting.retain(|&other| other != ticket);
                CHANGED.notify_all();
                return None;
            }
            state.waiting.front() == Some(&ticket)
                && (state.running.is_empty() || state.running.len() < cap)
        };
        if should_probe {
            // Probe OS memory strictly outside `GATE` so slow probes never stall waiters.
            drop(guard);
            let memory = free();
            guard = gate();
            let state = guard.get_or_insert_with(Gate::default);
            if cancelled() {
                state.waiting.retain(|&other| other != ticket);
                CHANGED.notify_all();
                return None;
            }
            let started_with: Vec<Option<u64>> = state
                .running
                .values()
                .map(|run| run.free_at_start)
                .collect();
            if state.waiting.front() == Some(&ticket) && may_start(&started_with, cap, memory) {
                state.waiting.pop_front();
                let phys = memory.map(|(phys, _)| phys);
                state.running.insert(
                    ticket,
                    Running {
                        free_at_start: phys,
                        free_low: phys,
                    },
                );
                if !std::mem::replace(&mut state.sampling, true)
                    && std::thread::Builder::new()
                        .name("nyxia-pso-memory".into())
                        .spawn(sample)
                        .is_err()
                {
                    state.sampling = false;
                }
                CHANGED.notify_all();
                return Some(Slot(ticket));
            }
        }
        guard = CHANGED
            .wait_timeout(guard, SAMPLE_INTERVAL)
            .unwrap_or_else(|p| p.into_inner())
            .0;
    }
}

/// A compile was cancelled or a session was revoked: those waiting for a turn look again.
pub(super) fn wake() {
    let _gate = gate();
    CHANGED.notify_all();
}
