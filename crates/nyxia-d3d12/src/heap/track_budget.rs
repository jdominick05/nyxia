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
const LONGEST_WAIT: u32 = 1024;
/// Tracked syncs in a row after which the next wait is the first one again.
const SETTLED: u32 = 256;

#[derive(Default)]
pub(super) struct Budget {
    full: [Duration; SAMPLES],
    full_reads: usize,
    /// Moving average of what the tracked syncs cost.
    average: Option<Duration>,
    wait: u32,
    kept: u32,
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
    pub(super) fn tracked(&mut self, took: Duration, written_pages: usize) -> Option<u32> {
        let faults = FAULT_COST.saturating_mul(u32::try_from(written_pages).unwrap_or(u32::MAX));
        let cost = took.saturating_add(faults);
        let average = self
            .average
            .map_or(cost, |average| (average * 3 + cost) / 4);
        // Nothing to compare with yet.
        if self.full().is_none_or(|full| average <= full) {
            self.average = Some(average);
            self.kept = self.kept.saturating_add(1);
            if self.kept >= SETTLED {
                self.wait = 0;
            }
            return None;
        }
        let wait = self.wait.clamp(FIRST_WAIT, LONGEST_WAIT);
        self.wait = wait * 2;
        self.average = None;
        self.kept = 0;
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
}
