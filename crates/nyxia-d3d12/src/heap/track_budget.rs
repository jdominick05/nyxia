//! When noting the writes to a heap costs more than reading all of it: what the tracked
//! take + scan cost (the writers' faults included) is compared with what full scan-only reads of
//! the same heap take. Resolve, commit, and host descriptor writes are excluded from both sides.

use std::time::Duration;

/// What a first write to a protected page costs the thread that makes it, as measured on 64 KiB
/// section views. The sync cannot see it, so it is added.
const FAULT_COST: Duration = Duration::from_micros(3);
/// Full reads timed before a heap is tracked for the first time.
pub(super) const WARMUP_FULL_READS: usize = 4;
/// Full reads whose median stands for what one costs.
const SAMPLES: usize = 5;
/// Syncs read in full after giving up, doubled each time up to the longest.
const FIRST_WAIT: u32 = 64;
const PARTIAL_LONGEST_WAIT: u32 = 256;
const LONGEST_WAIT: u32 = 1024;
/// Tracked syncs in a row after which the next wait is the first one again.
const SETTLED: u32 = 256;
/// Consecutive over-budget syncs required before giving up when watched coverage is high or partial.
const BURST_TOLERANCE: u32 = 4;
/// Extra margin divisor for partial-coverage heaps (`25% <= watched < 80%`): adds `full / 4`
/// (+25%, i.e. 1.25x `full`) to the comparison limit so scan-time jitter on the unwatched portion
/// does not cause repeated give-up/restart thrashing.
const PARTIAL_MARGIN_DIVISOR: u32 = 4;

#[derive(Default)]
pub(super) struct Budget {
    full: [Duration; SAMPLES],
    full_reads: usize,
    /// Moving average of what the tracked syncs cost.
    average: Option<Duration>,
    wait: u32,
    kept: u32,
    over_budget: u32,
}

impl Budget {
    pub(super) fn full_read(&mut self, took: Duration) {
        self.full[self.full_reads % SAMPLES] = took;
        self.full_reads = self.full_reads.wrapping_add(1);
    }

    pub(super) fn full_reads(&self) -> usize {
        self.full_reads
    }

    fn full(&self) -> Option<Duration> {
        let mut samples = self.full;
        let samples = &mut samples[..self.full_reads.min(SAMPLES)];
        samples.sort_unstable();
        samples.get(samples.len() / 2).copied()
    }

    /// A tracked sync's take + scan took `took` (excluding resolve, commit, and host writes), and
    /// `written_pages` pages had been written since the one before. Where tracking costs more than
    /// full scan-only reads, returns how many syncs to read the whole heap for, with its pages
    /// left writable.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn tracked(&mut self, took: Duration, written_pages: usize) -> Option<u32> {
        self.tracked_with_coverage(took, written_pages, 0, 0)
    }

    /// Like [`Self::tracked`], tolerating transient burst spikes when at least 25% of the heap's
    /// pages are actively watched so a short scene-load spike does not disable tracking for long
    /// stretches while sustained high fault rates still back off cleanly.
    ///
    /// Partial coverage (`25% <= watched < 80%`) applies a +25% deadband
    /// (`limit = full + full / 4`) to absorb scan-time jitter on the unwatched tail pages that
    /// remain scanned every sync alongside `take()` overhead, and caps its backoff wait at
    /// [`PARTIAL_LONGEST_WAIT`] so tracking re-engages promptly once steady-state resumes.
    /// High coverage (`>= 80%`) and low coverage (`< 25%`) compare directly against `full`.
    pub(super) fn tracked_with_coverage(
        &mut self,
        took: Duration,
        written_pages: usize,
        watched_pages: usize,
        total_pages: usize,
    ) -> Option<u32> {
        let faults = FAULT_COST.saturating_mul(u32::try_from(written_pages).unwrap_or(u32::MAX));
        let cost = took.saturating_add(faults);
        let average = self
            .average
            .map_or(cost, |average| (average * 3 + cost) / 4);
        let high_coverage = total_pages > 0
            && (watched_pages as u128).saturating_mul(5) >= (total_pages as u128).saturating_mul(4);
        let partial_coverage = total_pages > 0
            && !high_coverage
            && (watched_pages as u128).saturating_mul(4) >= total_pages as u128;
        let limit = self.full().map(|full| {
            if partial_coverage {
                full.saturating_add(full / PARTIAL_MARGIN_DIVISOR)
            } else {
                full
            }
        });
        // Nothing to compare with yet, or within budget (including partial-coverage deadband).
        if limit.is_none_or(|limit| average <= limit) {
            self.average = Some(average);
            self.over_budget = 0;
            self.kept = self.kept.saturating_add(1);
            if self.kept >= SETTLED {
                self.wait = 0;
            }
            return None;
        }
        if high_coverage || partial_coverage {
            if limit.is_some_and(|limit| cost <= limit) {
                // This sync itself is already back under budget; let the EWMA decay without
                // counting the recovering sync against burst tolerance.
                self.average = Some(average);
                self.over_budget = 0;
                self.kept = self.kept.saturating_add(1);
                if self.kept >= SETTLED {
                    self.wait = 0;
                }
                return None;
            }
            self.over_budget = self.over_budget.saturating_add(1);
            if self.over_budget < BURST_TOLERANCE {
                self.average = Some(average);
                self.kept = 0;
                return None;
            }
        }
        let max_wait = if partial_coverage {
            PARTIAL_LONGEST_WAIT
        } else {
            LONGEST_WAIT
        };
        let wait = self.wait.clamp(FIRST_WAIT, max_wait);
        self.wait = (wait * 2).min(max_wait);
        self.average = None;
        self.kept = 0;
        self.over_budget = 0;
        Some(wait)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: Duration = Duration::from_millis(1);

    #[test]
    fn cheap_takes_are_kept_and_dear_ones_given_up_for_longer_each_time() {
        let mut budget = Budget::default();
        // No full read to compare with.
        assert_eq!(budget.tracked(20 * MS, 0), None);
        for _ in 0..SAMPLES {
            budget.full_read(MS);
        }
        let mut budget = Budget {
            average: None,
            ..budget
        };
        assert_eq!(budget.tracked(MS / 10, 10), None);
        // 4,000 pages: the reader alone is near the full read, the faults are far above it.
        assert_eq!(budget.tracked(MS, 4_000), Some(FIRST_WAIT));
        assert_eq!(budget.tracked(MS, 4_000), Some(FIRST_WAIT * 2));
        for _ in 0..8 {
            budget.tracked(MS, 4_000);
        }
        assert_eq!(budget.tracked(MS, 4_000), Some(LONGEST_WAIT));
        // A long quiet stretch forgets it.
        for _ in 0..SETTLED {
            assert_eq!(budget.tracked(MS / 10, 0), None);
        }
        assert_eq!(budget.tracked(20 * MS, 0), Some(FIRST_WAIT));
    }

    #[test]
    fn one_slow_full_read_does_not_set_the_measure() {
        let mut budget = Budget::default();
        budget.full_read(100 * MS);
        for _ in 0..3 {
            budget.full_read(MS);
        }
        assert_eq!(budget.full(), Some(MS));
        assert_eq!(budget.tracked(2 * MS, 0), Some(FIRST_WAIT));
    }

    #[test]
    fn high_coverage_tolerates_transient_bursts_and_backs_off_on_sustained_cost() {
        let mut budget = Budget::default();
        for _ in 0..SAMPLES {
            budget.full_read(MS);
        }
        // 80%+ watched: 1..BURST_TOLERANCE-1 spikes do not disable tracking.
        for _ in 0..(BURST_TOLERANCE - 1) {
            assert_eq!(budget.tracked_with_coverage(MS, 4_000, 80, 100), None);
        }
        // Recovering to a cheap sync resets the burst streak.
        for _ in 0..8 {
            assert_eq!(budget.tracked_with_coverage(MS / 10, 0, 80, 100), None);
        }
        // Sustained over-budget fault rate across BURST_TOLERANCE syncs backs off.
        for _ in 0..(BURST_TOLERANCE - 1) {
            assert_eq!(budget.tracked_with_coverage(2 * MS, 4_000, 80, 100), None);
        }
        assert_eq!(
            budget.tracked_with_coverage(2 * MS, 4_000, 80, 100),
            Some(FIRST_WAIT)
        );
        // Below 25% watched: immediate backoff is preserved.
        assert_eq!(
            budget.tracked_with_coverage(2 * MS, 4_000, 24, 100),
            Some(FIRST_WAIT * 2)
        );
    }

    #[test]
    fn partial_coverage_tolerates_bursts_and_caps_backoff_wait() {
        let mut budget = Budget::default();
        for _ in 0..SAMPLES {
            budget.full_read(MS);
        }
        // Exactly 25% and 29% watched tolerate transient bursts below BURST_TOLERANCE.
        for watched in [25, 29, 79] {
            for _ in 0..(BURST_TOLERANCE - 1) {
                assert_eq!(
                    budget.tracked_with_coverage(2 * MS, 4_000, watched, 100),
                    None,
                    "watched={watched}"
                );
            }
            // A recovering sync under budget resets the burst streak.
            assert_eq!(
                budget.tracked_with_coverage(MS / 10, 0, watched, 100),
                None,
                "recover watched={watched}"
            );
            // Reset EWMA cleanly for next iteration.
            for _ in 0..16 {
                assert_eq!(budget.tracked_with_coverage(MS / 10, 0, watched, 100), None);
            }
        }
        // Sustained over-budget fault rates at 29% back off cleanly: 64 -> 128 -> 256 -> 256.
        for expected in [
            FIRST_WAIT,
            FIRST_WAIT * 2,
            PARTIAL_LONGEST_WAIT,
            PARTIAL_LONGEST_WAIT,
        ] {
            for _ in 0..(BURST_TOLERANCE - 1) {
                assert_eq!(budget.tracked_with_coverage(2 * MS, 4_000, 29, 100), None);
            }
            assert_eq!(
                budget.tracked_with_coverage(2 * MS, 4_000, 29, 100),
                Some(expected)
            );
        }
        // 24% watched (below 25% threshold) backs off immediately with no burst tolerance and
        // retains the full LONGEST_WAIT cap.
        assert_eq!(
            budget.tracked_with_coverage(2 * MS, 4_000, 24, 100),
            Some(PARTIAL_LONGEST_WAIT)
        );
        assert_eq!(
            budget.tracked_with_coverage(2 * MS, 4_000, 24, 100),
            Some(PARTIAL_LONGEST_WAIT * 2)
        );
        assert_eq!(
            budget.tracked_with_coverage(2 * MS, 4_000, 24, 100),
            Some(LONGEST_WAIT)
        );
    }

    #[test]
    fn partial_coverage_deadband_absorbs_jitter_and_preserves_high_and_low_limits() {
        let new_budget = || {
            let mut budget = Budget::default();
            for _ in 0..SAMPLES {
                budget.full_read(MS);
            }
            budget
        };

        // Partial coverage (25%, 29%, 79%): sustained 110% and exact 125% stay tracked, and
        // alternating jitter across the deadband stays tracked without flapping.
        for watched in [25, 29, 79] {
            let mut budget = new_budget();
            for _ in 0..64 {
                assert_eq!(
                    budget.tracked_with_coverage(Duration::from_micros(1_100), 0, watched, 100),
                    None,
                    "110% sustained watched={watched}"
                );
            }
            for _ in 0..64 {
                assert_eq!(
                    budget.tracked_with_coverage(Duration::from_micros(1_250), 0, watched, 100),
                    None,
                    "125% boundary watched={watched}"
                );
            }
            for i in 0..64 {
                let took = if i % 2 == 0 {
                    Duration::from_micros(1_100)
                } else {
                    Duration::from_micros(1_300)
                };
                assert_eq!(
                    budget.tracked_with_coverage(took, 0, watched, 100),
                    None,
                    "jitter i={i} watched={watched}"
                );
            }
            // Sustained cost just above 125% (1.26 ms) eventually drives the EWMA above the
            // deadband and backs off cleanly.
            let mut backoff = None;
            for _ in 0..16 {
                backoff =
                    budget.tracked_with_coverage(Duration::from_micros(1_260), 0, watched, 100);
                if backoff.is_some() {
                    break;
                }
            }
            assert_eq!(backoff, Some(FIRST_WAIT), "backoff watched={watched}");
            // On a fresh EWMA, sustained cost above 125% backs off after exactly BURST_TOLERANCE.
            let mut fresh = new_budget();
            for _ in 0..(BURST_TOLERANCE - 1) {
                assert_eq!(
                    fresh.tracked_with_coverage(Duration::from_micros(1_260), 0, watched, 100),
                    None,
                    "fresh over deadband watched={watched}"
                );
            }
            assert_eq!(
                fresh.tracked_with_coverage(Duration::from_micros(1_260), 0, watched, 100),
                Some(FIRST_WAIT),
                "fresh backoff watched={watched}"
            );
        }

        // Settling at 110% on 29% watched resets the backoff wait to FIRST_WAIT.
        let mut budget = new_budget();
        for _ in 0..BURST_TOLERANCE {
            budget.tracked_with_coverage(2 * MS, 4_000, 29, 100);
        }
        for _ in 0..SETTLED {
            assert_eq!(
                budget.tracked_with_coverage(Duration::from_micros(1_100), 0, 29, 100),
                None
            );
        }
        for _ in 0..(BURST_TOLERANCE - 1) {
            assert_eq!(budget.tracked_with_coverage(2 * MS, 4_000, 29, 100), None);
        }
        assert_eq!(
            budget.tracked_with_coverage(2 * MS, 4_000, 29, 100),
            Some(FIRST_WAIT)
        );

        // High coverage (80%+) keeps the exact `full` limit (110% backs off after BURST_TOLERANCE).
        let mut budget = new_budget();
        for _ in 0..(BURST_TOLERANCE - 1) {
            assert_eq!(
                budget.tracked_with_coverage(Duration::from_micros(1_100), 0, 80, 100),
                None
            );
        }
        assert_eq!(
            budget.tracked_with_coverage(Duration::from_micros(1_100), 0, 80, 100),
            Some(FIRST_WAIT)
        );

        // Low coverage (24%) keeps exact `full` limit and immediate backoff (no deadband, no burst).
        let mut budget = new_budget();
        assert_eq!(
            budget.tracked_with_coverage(Duration::from_micros(1_100), 0, 24, 100),
            Some(FIRST_WAIT)
        );
    }
}
