//! Neutral high-resolution monotonic clock trait.

use std::time::Duration;

/// Cross-platform monotonic high-resolution clock and wait interface.
pub trait HostClock: Send + Sync {
    /// Current monotonic counter value in platform ticks.
    fn now_ticks(&self) -> u64;

    /// Counter frequency in ticks per second (Hz).
    fn frequency_hz(&self) -> u64;

    /// Current monotonic timestamp converted to nanoseconds.
    fn now_nanos(&self) -> u64 {
        let ticks = self.now_ticks();
        let freq = self.frequency_hz().max(1);
        ((u128::from(ticks) * 1_000_000_000u128) / u128::from(freq)) as u64
    }

    /// Sleep the calling thread for at least `duration`.
    fn sleep(&self, duration: Duration);

    /// Sleep the calling thread until `deadline_nanos` (as measured by [`Self::now_nanos`]).
    ///
    /// Uses [`Self::sleep`] while more than `1.5 ms` remains, then finishes with a
    /// [`std::hint::spin_loop`] tail for sub-millisecond deadline precision.
    fn sleep_until_nanos(&self, deadline_nanos: u64) {
        const SPIN_TAIL_NS: u64 = 1_500_000;
        let now = self.now_nanos();
        if now >= deadline_nanos {
            return;
        }
        let remaining = deadline_nanos - now;
        if remaining > SPIN_TAIL_NS {
            self.sleep(Duration::from_nanos(remaining - SPIN_TAIL_NS));
        }
        while self.now_nanos() < deadline_nanos {
            std::hint::spin_loop();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    use super::HostClock;

    struct FakeClock {
        now_ns: AtomicU64,
        sleeps: Mutex<Vec<Duration>>,
    }

    impl FakeClock {
        fn new(initial_ns: u64) -> Self {
            Self {
                now_ns: AtomicU64::new(initial_ns),
                sleeps: Mutex::new(Vec::new()),
            }
        }
    }

    impl HostClock for FakeClock {
        fn now_ticks(&self) -> u64 {
            self.now_ns.load(Ordering::Acquire)
        }

        fn frequency_hz(&self) -> u64 {
            1_000_000_000
        }

        fn sleep(&self, duration: Duration) {
            self.sleeps.lock().unwrap().push(duration);
            self.now_ns
                .fetch_add(duration.as_nanos() as u64, Ordering::AcqRel);
        }
    }

    #[test]
    fn sleep_until_nanos_uses_coarse_sleep_leaving_spin_tail() {
        let clock = FakeClock::new(10_000_000);
        // Remaining = 10 ms -> coarse sleep 8.5 ms, then spin tail crosses 20 ms.
        // In our fake clock, advance inside `sleep` to the target so the spin loop exits cleanly.
        struct JumpingFakeClock {
            now_ns: AtomicU64,
            sleeps: Mutex<Vec<Duration>>,
        }
        impl HostClock for JumpingFakeClock {
            fn now_ticks(&self) -> u64 {
                self.now_ns.load(Ordering::Acquire)
            }
            fn frequency_hz(&self) -> u64 {
                1_000_000_000
            }
            fn sleep(&self, duration: Duration) {
                self.sleeps.lock().unwrap().push(duration);
                self.now_ns
                    .fetch_add(duration.as_nanos() as u64 + 1_500_000, Ordering::AcqRel);
            }
        }

        let jclock = JumpingFakeClock {
            now_ns: AtomicU64::new(10_000_000),
            sleeps: Mutex::new(Vec::new()),
        };
        jclock.sleep_until_nanos(20_000_000);
        let recorded = jclock.sleeps.lock().unwrap().clone();
        assert_eq!(recorded, vec![Duration::from_nanos(8_500_000)]);
        assert_eq!(jclock.now_nanos(), 20_000_000);

        // Already past deadline: no sleep issued.
        clock.sleep_until_nanos(5_000_000);
        assert!(clock.sleeps.lock().unwrap().is_empty());
    }
}
