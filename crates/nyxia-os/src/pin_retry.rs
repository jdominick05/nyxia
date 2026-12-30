//! Running a memory call again while pages that it moves are pinned.

use std::time::{Duration, Instant};

/// How long a call runs again while it keeps meeting a pin.
#[derive(Clone, Copy, Debug)]
pub struct PinRetry {
    /// Attempts in all.
    pub max_attempts: usize,
    /// Attempts after which the thread only yields; later ones sleep for a millisecond.
    pub yield_attempts: usize,
    /// Total time from the start of the call after which the next attempt is the last.
    pub max_wait: Duration,
}

/// Run `attempt` until it no longer meets a pin, within `policy`. It returns its value and whether
/// a pin stopped it, and is told when no further attempt will follow.
pub fn retry_over_pins<T>(policy: PinRetry, mut attempt: impl FnMut(bool) -> (T, bool)) -> T {
    let started = Instant::now();
    let mut number = 0usize;
    loop {
        let time_exhausted = number > 0 && started.elapsed() >= policy.max_wait;
        let is_last = number.saturating_add(1) >= policy.max_attempts || time_exhausted;
        let (value, pinned) = attempt(is_last);
        if !pinned || is_last {
            return value;
        }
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
        // Attempt 0 exceeded `max_wait`, so attempt 1 must already be the final attempt instead
        // of running `yield_attempts` slow iterations before starting the clock.
        assert_eq!(flags, [false, true]);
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
