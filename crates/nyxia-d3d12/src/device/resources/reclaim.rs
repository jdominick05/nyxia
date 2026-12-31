//! Giving video memory back to the driver: when its budget is nearly used up, when the system runs
//! short of memory it can promise, and once when the host refuses an allocation.
//!
//! Nothing here widens what may go: every eviction is an idle pass of `#1158`, which keeps what a
//! descriptor slot or a token in descriptor memory names.
//!
//! Locks: [`retry_after_reclaim`] is entered with no Nyxia lock held, the inline cache's use
//! guard included. It may wait for an idle pass that is running (the pass lock) and then at most
//! [`WAIT_FOR_GPU`] for the GPU, holding nothing while it waits. The [`Pressure`] lock is a leaf:
//! the host is asked outside it.

use std::time::{Duration, Instant};

use gantry_host_api::HostGpu;
use gantry_host_api::resource::MemoryClass;

use super::super::DeviceState;
use crate::resource::DeviceTimeline;

/// Above this share of the budget, passes are sized to what is above it.
const HIGH_WATER_PERCENT: u64 = 90;
/// Commit that stays free for the rest of the system and for what the title allocates next: this
/// part of the installed RAM, at most [`MAX_COMMIT_RESERVE`]. Where the system promises memory
/// before it is used (Windows), device memory counts too, so a card with much memory can use up
/// the commit long before its own budget.
const COMMIT_RESERVE_RAM_PART: u64 = 5;
const MAX_COMMIT_RESERVE: u64 = 6 << 30;
/// The host is asked for its budget at most this often.
const CHECK_INTERVAL: Duration = Duration::from_millis(250);
/// Time between two passes while over the high water mark.
const PASS_INTERVAL_OVER: Duration = Duration::from_secs(1);
/// The idle age of a pass over the mark.
const AGE_OVER: Duration = Duration::from_secs(10);
/// The idle age once a pass over the mark gave back less than it was asked for. Not on shared
/// memory: what is sent again comes out of the same RAM.
const AGE_STILL_OVER: Duration = Duration::from_secs(1);
/// The longest a refused allocation waits for the GPU.
pub(super) const WAIT_FOR_GPU: Duration = Duration::from_millis(500);
/// No further wait this long after one that did not get the allocation through.
const WAIT_BACKOFF: Duration = Duration::from_secs(1);

/// Free commit and installed RAM.
pub(super) type Commit = (u64, u64);

/// Bytes in use above the high water mark, or missing from the system's commit reserve if that is
/// more. Free space inside the host's own blocks is not in use, since a later allocation takes it.
/// A host without memory statistics (one that is closed) is asked for nothing on account of the
/// commit.
pub(super) fn overshoot(host: &dyn HostGpu, commit: Option<Commit>) -> u64 {
    let stats = host.memory_stats();
    let unused = stats.as_ref().map_or(0, |stats| {
        [stats.device, stats.device_host_coherent]
            .iter()
            .map(|kind| kind.block_bytes.saturating_sub(kind.used_bytes))
            .sum()
    });
    // No budget is reported as none or as zero.
    let over_budget = host.memory_budget_usage().map_or(0, |budget| {
        if budget.device_local_budget == 0 {
            return 0;
        }
        budget
            .device_local_usage
            .saturating_sub(budget.device_local_budget / 100 * HIGH_WATER_PERCENT)
    });
    let short = stats
        .and(commit)
        .map_or(0, |commit| commit_shortage(commit, unused));
    over_budget.saturating_sub(unused).max(short)
}

/// What is missing from the reserve. `unused` bytes in the host's blocks serve later textures but
/// nothing else in the system, and stay charged until a whole block is empty: they stand for at
/// most half of the reserve.
fn commit_shortage((free, ram): Commit, unused: u64) -> u64 {
    let reserve = (ram / COMMIT_RESERVE_RAM_PART).min(MAX_COMMIT_RESERVE);
    reserve
        .saturating_sub(unused.min(reserve / 2))
        .saturating_sub(free)
}

/// Free commit and installed RAM, where the system promises memory before it is used.
#[cfg(all(windows, not(test)))]
pub(super) fn system_commit() -> Option<Commit> {
    let memory = crate::pipeline_prewarm::probe_system_memory()?;
    Some((memory.avail_commit_bytes?, memory.total_phys_bytes))
}

/// No commit limit to go by.
#[cfg(all(not(windows), not(test)))]
pub(super) fn system_commit() -> Option<Commit> {
    None
}

/// What a pass over the high water mark is to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Asked {
    pub(super) min_age: Duration,
    /// What is above the mark and not already on its way out.
    pub(super) max_bytes: u64,
}

#[derive(Default)]
pub(super) struct Pressure {
    next_check: Option<Instant>,
    next_pass: Option<Instant>,
    /// The last pass over the mark retired less than it was asked to.
    short: bool,
    /// A pass runs or waits on its own thread; no other one is started meanwhile.
    pub(super) pass_spawned: bool,
    no_wait_until: Option<Instant>,
    refused: u64,
}

impl Pressure {
    /// Whether the budget is to be asked at `now`.
    pub(super) fn take_check(&mut self, now: Instant) -> bool {
        if self.next_pass.is_some_and(|at| now < at) || self.next_check.is_some_and(|at| now < at) {
            return false;
        }
        self.next_check = Some(now + CHECK_INTERVAL);
        true
    }

    /// What the pass starting at `now` is to do, `None` if nothing is above the mark.
    /// `leaving` is what earlier passes retired and the GPU has not let go of yet.
    pub(super) fn plan(
        &mut self,
        overshoot: u64,
        leaving: u64,
        unified_memory: bool,
        now: Instant,
    ) -> Option<Asked> {
        if overshoot == 0 {
            self.short = false;
            return None;
        }
        self.next_pass = Some(now + PASS_INTERVAL_OVER);
        Some(Asked {
            min_age: if self.short && !unified_memory {
                AGE_STILL_OVER
            } else {
                AGE_OVER
            },
            max_bytes: overshoot.saturating_sub(leaving),
        })
    }

    pub(super) fn note_retired(&mut self, asked: Asked, bytes: u64) {
        self.short = bytes < asked.max_bytes;
    }

    fn may_wait(&self, now: Instant) -> bool {
        self.no_wait_until.is_none_or(|at| now >= at)
    }

    /// Count a refusal that outlasted a reclaim; returns the count if it is one to log.
    fn refused_again(&mut self, now: Instant) -> Option<u64> {
        self.no_wait_until = Some(now + WAIT_BACKOFF);
        self.refused += 1;
        self.refused.is_power_of_two().then_some(self.refused)
    }
}

/// Poll until everything submitted so far has completed, or for `limit`. The queues' own bounded
/// waits are not used: one that times out marks its queue as failed.
pub(super) fn wait_for_submitted(timeline: &DeviceTimeline, limit: Duration) -> bool {
    let tickets = timeline.snapshot_tickets();
    let deadline = Instant::now() + limit;
    loop {
        match timeline.tickets_completed(&tickets) {
            Ok(true) => return true,
            Ok(false) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(1));
            }
            Ok(false) | Err(()) => return false,
        }
    }
}

/// Give back what can be given back now: one forced idle pass, a wait for the GPU if something is
/// retired, and a reap of everything that is ready. See the module docs for what the caller may hold.
pub(super) fn reclaim(state: &DeviceState) {
    let cache = &state.xbox_inline_textures;
    let host = &*state.host;
    cache.evict_idle_now(host, &state.upload_tracker);
    // Only what is retired and still waits for the GPU can come free by waiting.
    let retired = cache.has_retired()
        || state.deferred_texture_reaper.pending_count() > 0
        || state.deferred_buffer_reaper.pending_count() > 0;
    if retired && cache.pressure().may_wait(Instant::now()) {
        wait_for_submitted(&state.device_timeline, WAIT_FOR_GPU);
    }
    cache.reap_up_to(host, usize::MAX);
    state.deferred_texture_reaper.reap_completed(host);
    state.deferred_buffer_reaper.reap_completed(host);
}

/// Note that the host refused an allocation again after [`reclaim`].
pub(super) fn note_refused_again(state: &DeviceState) {
    let count = state
        .xbox_inline_textures
        .pressure()
        .refused_again(Instant::now());
    if let Some(count) = count {
        eprintln!("[nyxia-d3d12] Allocation refused again after a reclaim: count={count}");
    }
}

/// Run `create`, an allocation in `memory`; if the host refused video memory, [`reclaim`] and run
/// it once more.
pub(in crate::device) fn retry_after_reclaim<T, E>(
    state: &DeviceState,
    memory: MemoryClass,
    refused: impl Fn(&E) -> bool,
    mut create: impl FnMut() -> Result<T, E>,
) -> Result<T, E> {
    // Also from here: nothing is submitted while a title only creates.
    state
        .xbox_inline_textures
        .evict_for_budget(&state.host, &state.upload_tracker);
    let first = create();
    // Evicting textures gives no host memory back.
    let video = matches!(
        memory,
        MemoryClass::Device | MemoryClass::DeviceHostCoherent
    );
    if !video || !first.as_ref().err().is_some_and(&refused) {
        return first;
    }
    reclaim(state);
    let second = create();
    if second.as_ref().err().is_some_and(&refused) {
        note_refused_again(state);
    }
    second
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_commit_reserve_follows_the_installed_ram() {
        const GIB: u64 = 1 << 30;
        // A fifth of the RAM, at most 6 GiB.
        assert_eq!(commit_shortage((6 * GIB, 32 * GIB), 0), 0);
        assert_eq!(commit_shortage((5 * GIB, 32 * GIB), 0), GIB);
        assert_eq!(commit_shortage((2 * GIB, 64 * GIB), 0), 4 * GIB);
        assert_eq!(commit_shortage((3 * GIB, 15 * GIB), 0), 0);
        assert_eq!(commit_shortage((0, 15 * GIB), 0), 3 * GIB);
        // Free space in the host's blocks covers at most half of it.
        assert_eq!(commit_shortage((4 * GIB, 32 * GIB), GIB), GIB);
        assert_eq!(commit_shortage((3 * GIB, 32 * GIB), 20 * GIB), 0);
        assert_eq!(commit_shortage((GIB, 32 * GIB), 20 * GIB), 2 * GIB);
    }

    #[test]
    fn a_pass_over_the_mark_is_sized_to_it_and_shortens_the_age_only_when_short() {
        let now = Instant::now();
        for unified in [false, true] {
            let mut pressure = Pressure::default();
            assert_eq!(pressure.plan(0, 0, unified, now), None);
            let first = pressure.plan(100, 30, unified, now).expect("over");
            assert_eq!(first.min_age, AGE_OVER);
            assert_eq!(first.max_bytes, 70);
            pressure.note_retired(first, 70);
            assert_eq!(
                pressure.plan(100, 0, unified, now).unwrap().min_age,
                first.min_age
            );
            pressure.note_retired(first, 69);
            let age = pressure.plan(100, 0, unified, now).unwrap().min_age;
            let expected = if unified { AGE_OVER } else { AGE_STILL_OVER };
            assert_eq!(age, expected, "unified={unified}");
        }
    }

    #[test]
    fn the_budget_is_asked_at_most_so_often_and_not_right_after_a_pass_over_the_mark() {
        let now = Instant::now();
        let short_of = |interval: Duration| interval - Duration::from_millis(1);
        let mut pressure = Pressure::default();
        assert!(pressure.take_check(now));
        assert!(!pressure.take_check(now + short_of(CHECK_INTERVAL)));
        let next = now + CHECK_INTERVAL;
        assert!(pressure.take_check(next));
        // Nothing above the mark: only the check interval holds.
        assert_eq!(pressure.plan(0, 0, false, next), None);
        let started = next + CHECK_INTERVAL;
        assert!(pressure.take_check(started));
        assert!(pressure.plan(1, 0, false, started).is_some());
        assert!(!pressure.take_check(started + short_of(PASS_INTERVAL_OVER)));
        assert!(pressure.take_check(started + PASS_INTERVAL_OVER));
    }

    #[test]
    fn a_refusal_after_a_reclaim_stops_the_waiting_for_a_while() {
        let now = Instant::now();
        let mut pressure = Pressure::default();
        assert!(pressure.may_wait(now));
        assert_eq!(pressure.refused_again(now), Some(1));
        assert_eq!(pressure.refused_again(now), Some(2));
        assert_eq!(pressure.refused_again(now), None);
        assert!(!pressure.may_wait(now));
        assert!(pressure.may_wait(now + WAIT_BACKOFF));
    }
}
