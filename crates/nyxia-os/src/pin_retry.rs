//! Running a memory call again while pages that it moves are pinned.

use std::time::{Duration, Instant};

/// Which guest memory operation is requesting import eviction from a pin releaser.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinReleaseScope {
    /// Physical page remap/unmap (`XMemMapPhysicalPages*`, `XMemUnmapPhysicalPages`,
    /// `UpdatePageMappingsX`). Owners must evict only `MEM_PHYSICAL`-overlapping imports so
    /// unrelated non-physical slabs remain cached.
    PhysicalOnly,
    /// Virtual memory release or decommit (`VirtualFree` with `MEM_RELEASE`,
    /// `MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER`, or `MEM_DECOMMIT`). Owners must evict all
    /// overlapping imports (including non-physical slabs).
    All,
}

/// How long a call runs again while it keeps meeting a pin.
#[derive(Clone, Copy, Debug)]
pub struct PinRetry {
    /// Attempts in all.
    pub max_attempts: usize,
    /// Attempts after which the thread only yields; later ones sleep for a millisecond.
    pub yield_attempts: usize,
    /// Time from the end of the first pinned attempt after which the next attempt is the last.
    pub max_wait: Duration,
}

/// Run `attempt` until it no longer meets a pin, within `policy`. It returns its value and whether
/// a pin stopped it, and is told when no further attempt will follow.
///
/// The `max_wait` clock starts once the first attempt reports a pin, so an initial attempt that
/// legitimately waits on GPU work does not consume the retry window before the first retry.
pub fn retry_over_pins<T>(policy: PinRetry, mut attempt: impl FnMut(bool) -> (T, bool)) -> T {
    let mut retry_started: Option<Instant> = None;
    let mut number = 0usize;
    loop {
        let time_exhausted =
            retry_started.is_some_and(|started| started.elapsed() >= policy.max_wait);
        let is_last = number.saturating_add(1) >= policy.max_attempts || time_exhausted;
        let (value, pinned) = attempt(is_last);
        if !pinned || is_last {
            return value;
        }
        retry_started.get_or_insert_with(Instant::now);
        if number < policy.yield_attempts {
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
        number += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_yields_then_succeeds_when_pin_clears() {
        let policy = PinRetry {
            max_attempts: 100,
            yield_attempts: 64,
            max_wait: Duration::from_secs(2),
        };
        let mut flags = Vec::new();
        let out = retry_over_pins(policy, |is_last| {
            flags.push(is_last);
            if flags.len() == 4 {
                ("ok", false)
            } else {
                ("pinned", true)
            }
        });
        assert_eq!(out, "ok");
        assert_eq!(flags, [false, false, false, false]);
    }

    #[test]
    fn retry_stops_promptly_when_slow_attempt_exceeds_max_wait() {
        let policy = PinRetry {
            max_attempts: usize::MAX,
            yield_attempts: 64,
            max_wait: Duration::from_millis(20),
        };
        let mut flags = Vec::new();
        let out = retry_over_pins(policy, |is_last| {
            flags.push(is_last);
            if !is_last {
                std::thread::sleep(Duration::from_millis(30));
            }
            ("pinned", true)
        });
        assert_eq!(out, "pinned");
        // Attempt 0 starts the retry clock once it sees a pin; attempt 1 then exceeds `max_wait`,
        // so attempt 2 must already be the final attempt instead of running `yield_attempts` slow
        // iterations.
        assert_eq!(flags, [false, false, true]);
    }

    #[test]
    fn slow_first_attempt_followed_by_short_pin_still_retries_and_succeeds() {
        let policy = PinRetry {
            max_attempts: usize::MAX,
            yield_attempts: 64,
            max_wait: Duration::from_millis(80),
        };
        let mut flags = Vec::new();
        let mut pin_until: Option<Instant> = None;
        let out = retry_over_pins(policy, |is_last| {
            flags.push(is_last);
            if flags.len() == 1 {
                // Attempt 0 takes longer than the entire retry limit (e.g. GPU eviction wait).
                std::thread::sleep(Duration::from_millis(100));
                return ("pinned", true);
            }
            if flags.len() == 2 {
                // One short transient pin right after attempt 0 must still get retried.
                pin_until = Some(Instant::now() + Duration::from_millis(5));
                return ("pinned", true);
            }
            if pin_until.is_some_and(|until| Instant::now() < until) {
                ("pinned", true)
            } else {
                ("ok", false)
            }
        });
        assert_eq!(out, "ok");
        assert!(
            flags.len() >= 3,
            "expected at least one retry after the short pin, got {flags:?}"
        );
        assert!(!flags[0] && !flags[1]);
    }

    #[test]
    fn retry_marks_only_final_attempt_when_max_attempts_reached() {
        let policy = PinRetry {
            max_attempts: 3,
            yield_attempts: 64,
            max_wait: Duration::from_secs(5),
        };
        let mut flags = Vec::new();
        let out = retry_over_pins(policy, |is_last| {
            flags.push(is_last);
            ("pinned", true)
        });
        assert_eq!(out, "pinned");
        assert_eq!(flags, [false, false, true]);
    }
}
