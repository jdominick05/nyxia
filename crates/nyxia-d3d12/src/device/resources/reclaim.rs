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
/// High-water mark for live host image views, leaving headroom below Gantry's 65,536 bindless
/// `IMAGE_SLOTS` ceiling so unbound inline textures are reclaimed during bursts before descriptor
/// writes fail with `image slots exhausted`.
pub(super) const IMAGE_VIEW_HIGH_WATER: u64 = 40_000;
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
/// The idle age of a pass triggered by image-view slot pressure. Kept non-zero so the two-pass
/// `unbound_since` invariant prevents evicting newly created textures before their first bind.
const AGE_VIEW_PRESSURE: Duration = Duration::from_secs(1);
/// The longest a refused allocation waits for the GPU.
pub(super) const WAIT_FOR_GPU: Duration = Duration::from_millis(500);
/// No further wait this long after one that did not get the allocation through.
const WAIT_BACKOFF: Duration = Duration::from_secs(1);

/// Free commit and installed RAM.
pub(super) type Commit = (u64, u64);

/// Pressure above the byte budget / commit reserve and above [`IMAGE_VIEW_HIGH_WATER`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Overshoot {
    /// Bytes in use above the high water mark, or missing from the system's commit reserve.
    pub(super) bytes: u64,
    /// Live host image views above [`IMAGE_VIEW_HIGH_WATER`].
    pub(super) views: u64,
}

impl Overshoot {
    pub(super) fn any(self) -> bool {
        self.bytes > 0 || self.views > 0
    }
}

/// Bytes in use above the high water mark (or missing from the system's commit reserve if that is
/// more), and live host image views above [`IMAGE_VIEW_HIGH_WATER`]. Free space inside the host's
/// own blocks is not in use, since a later allocation takes it. A host without memory statistics
/// (one that is closed) is asked for nothing on account of commit or image-view count.
pub(super) fn overshoot(host: &dyn HostGpu, commit: Option<Commit>) -> Overshoot {
    let stats = host.memory_stats();
    let unused = stats.as_ref().map_or(0, |stats| {
        [stats.device, stats.device_host_coherent]
            .iter()
            .map(|kind| kind.block_bytes.saturating_sub(kind.used_bytes))
            .sum()
    });
    let views = stats.as_ref().map_or(0, |stats| {
        stats.live_image_views.saturating_sub(IMAGE_VIEW_HIGH_WATER)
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
    Overshoot {
        bytes: over_budget.saturating_sub(unused).max(short),
        views,
    }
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
    /// Bytes above the mark and not already on their way out.
    pub(super) max_bytes: u64,
    /// Image views above [`IMAGE_VIEW_HIGH_WATER`] and not already on their way out.
    pub(super) max_views: u64,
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

    /// Earliest instant at which [`Self::take_check`] can next return `true`.
    pub(super) fn next_check_at(&self) -> Option<Instant> {
        match (self.next_pass, self.next_check) {
            (Some(pass), Some(check)) => Some(pass.max(check)),
            (pass, check) => pass.or(check),
        }
    }

    /// What the pass starting at `now` is to do, `None` if nothing is above the mark.
    /// `leaving_bytes` and `leaving_views` are what earlier passes retired and the GPU has not
    /// let go of yet.
    pub(super) fn plan(
        &mut self,
        overshoot: Overshoot,
        leaving_bytes: u64,
        leaving_views: u64,
        unified_memory: bool,
        now: Instant,
    ) -> Option<Asked> {
        if !overshoot.any() {
            self.short = false;
            return None;
        }
        self.next_pass = Some(now + PASS_INTERVAL_OVER);
        let byte_age = if self.short && !unified_memory {
            AGE_STILL_OVER
        } else {
            AGE_OVER
        };
        let min_age = match (overshoot.bytes > 0, overshoot.views > 0) {
            (true, true) => byte_age.min(AGE_VIEW_PRESSURE),
            (false, true) => AGE_VIEW_PRESSURE,
            (true, false) => byte_age,
            (false, false) => unreachable!(),
        };
        Some(Asked {
            min_age,
            max_bytes: overshoot.bytes.saturating_sub(leaving_bytes),
            max_views: overshoot.views.saturating_sub(leaving_views),
        })
    }

    /// Record what a pressured pass retired.
    ///
    /// Byte shortfall enables [`AGE_STILL_OVER`] on discrete GPUs. Pure view-slot pressure already
    /// runs at [`AGE_VIEW_PRESSURE`] and never alters byte shortfall. When `views == 0` under a
    /// pure view ask and `reclaimable_views` is `false`, `next_pass` backs off to `idle_interval`
    /// so non-reclaimable bound/non-inline views do not spin at [`PASS_INTERVAL_OVER`].
    pub(super) fn note_retired(
        &mut self,
        asked: Asked,
        bytes: u64,
        views: u64,
        reclaimable_views: bool,
        now: Instant,
        idle_interval: Duration,
    ) {
        if asked.max_bytes > 0 {
            self.short = bytes < asked.max_bytes;
        }
        if asked.max_bytes == 0 && asked.max_views > 0 && views == 0 && !reclaimable_views {
            self.next_pass = Some(now + idle_interval);
        }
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
        let idle = Duration::from_secs(5);
        for unified in [false, true] {
            let mut pressure = Pressure::default();
            assert_eq!(
                pressure.plan(Overshoot::default(), 0, 0, unified, now),
                None
            );
            let first = pressure
                .plan(
                    Overshoot {
                        bytes: 100,
                        views: 0,
                    },
                    30,
                    0,
                    unified,
                    now,
                )
                .expect("over");
            assert_eq!(first.min_age, AGE_OVER);
            assert_eq!(first.max_bytes, 70);
            assert_eq!(first.max_views, 0);
            pressure.note_retired(first, 70, 0, false, now, idle);
            assert_eq!(
                pressure
                    .plan(
                        Overshoot {
                            bytes: 100,
                            views: 0,
                        },
                        0,
                        0,
                        unified,
                        now,
                    )
                    .unwrap()
                    .min_age,
                first.min_age
            );
            pressure.note_retired(first, 69, 0, false, now, idle);
            let age = pressure
                .plan(
                    Overshoot {
                        bytes: 100,
                        views: 0,
                    },
                    0,
                    0,
                    unified,
                    now,
                )
                .unwrap()
                .min_age;
            let expected = if unified { AGE_OVER } else { AGE_STILL_OVER };
            assert_eq!(age, expected, "unified={unified}");
        }
    }

    #[test]
    fn view_slot_pressure_plans_separately_from_bytes_and_preserves_short_flag() {
        let now = Instant::now();
        let idle = Duration::from_secs(5);
        for unified in [false, true] {
            let mut pressure = Pressure::default();
            // Pure view pressure uses AGE_VIEW_PRESSURE (non-zero 1s) even on unified memory and
            // subtracts pending retired views.
            let view_ask = pressure
                .plan(
                    Overshoot {
                        bytes: 0,
                        views: 50,
                    },
                    0,
                    20,
                    unified,
                    now,
                )
                .expect("view pressure");
            assert_eq!(view_ask.min_age, AGE_VIEW_PRESSURE);
            assert!(view_ask.min_age > Duration::ZERO);
            assert_eq!(view_ask.max_bytes, 0);
            assert_eq!(view_ask.max_views, 30);

            // Retiring 0 views with candidates still aging stays on PASS_INTERVAL_OVER.
            pressure.note_retired(view_ask, 0, 0, true, now, idle);
            assert!(!pressure.take_check(now + PASS_INTERVAL_OVER - Duration::from_millis(1)));
            assert!(pressure.take_check(now + PASS_INTERVAL_OVER));

            // Pure view shortfall must not shorten a subsequent byte-only pass.
            let byte_ask = pressure
                .plan(
                    Overshoot {
                        bytes: 100,
                        views: 0,
                    },
                    0,
                    0,
                    unified,
                    now + PASS_INTERVAL_OVER,
                )
                .expect("byte pressure");
            assert_eq!(byte_ask.min_age, AGE_OVER);

            // A short byte pass sets `short = true`, and an intervening pure view pass must leave
            // that state unchanged so the next byte-only pass keeps AGE_STILL_OVER (discrete).
            pressure.note_retired(byte_ask, 99, 0, false, now + PASS_INTERVAL_OVER, idle);
            let intervening_view = pressure
                .plan(
                    Overshoot {
                        bytes: 0,
                        views: 10,
                    },
                    0,
                    0,
                    unified,
                    now + PASS_INTERVAL_OVER,
                )
                .expect("intervening view");
            pressure.note_retired(
                intervening_view,
                0,
                10,
                false,
                now + PASS_INTERVAL_OVER,
                idle,
            );
            let next_byte = pressure
                .plan(
                    Overshoot {
                        bytes: 100,
                        views: 0,
                    },
                    0,
                    0,
                    unified,
                    now + PASS_INTERVAL_OVER,
                )
                .expect("next byte");
            let expected_after_short = if unified { AGE_OVER } else { AGE_STILL_OVER };
            assert_eq!(next_byte.min_age, expected_after_short, "unified={unified}");

            // When both byte and view pressure are active, take the shorter age so view pressure
            // is not delayed by AGE_OVER.
            let both = pressure
                .plan(
                    Overshoot {
                        bytes: 100,
                        views: 10,
                    },
                    40,
                    3,
                    unified,
                    now + PASS_INTERVAL_OVER,
                )
                .expect("both");
            assert_eq!(both.min_age, AGE_VIEW_PRESSURE);
            assert_eq!(both.max_bytes, 60);
            assert_eq!(both.max_views, 7);

            // All view overshoot already pending retirement still plans at PASS_INTERVAL_OVER so
            // timed_pass wakes up to reap completed retirements.
            let covered = pressure
                .plan(
                    Overshoot {
                        bytes: 0,
                        views: 10,
                    },
                    0,
                    15,
                    unified,
                    now + PASS_INTERVAL_OVER,
                )
                .expect("covered");
            assert_eq!(covered.max_bytes, 0);
            assert_eq!(covered.max_views, 0);
            pressure.note_retired(covered, 0, 0, false, now + PASS_INTERVAL_OVER, idle);
            assert!(!pressure.take_check(
                now + PASS_INTERVAL_OVER + PASS_INTERVAL_OVER - Duration::from_millis(1)
            ));
            assert!(pressure.take_check(now + PASS_INTERVAL_OVER + PASS_INTERVAL_OVER));
        }
    }

    #[test]
    fn view_pressure_without_reclaimable_candidates_backs_off_to_idle_interval() {
        let now = Instant::now();
        let idle = Duration::from_secs(5);
        let mut pressure = Pressure::default();
        let ask = pressure
            .plan(
                Overshoot {
                    bytes: 0,
                    views: 10,
                },
                0,
                0,
                false,
                now,
            )
            .expect("view ask");
        pressure.note_retired(ask, 0, 0, false, now, idle);
        assert!(!pressure.take_check(now + PASS_INTERVAL_OVER));
        assert!(!pressure.take_check(now + idle - Duration::from_millis(1)));
        assert!(pressure.take_check(now + idle));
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
        assert_eq!(pressure.plan(Overshoot::default(), 0, 0, false, next), None);
        let started = next + CHECK_INTERVAL;
        assert!(pressure.take_check(started));
        assert!(
            pressure
                .plan(Overshoot { bytes: 1, views: 0 }, 0, 0, false, started,)
                .is_some()
        );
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
