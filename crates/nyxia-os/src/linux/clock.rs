use std::time::Duration;

use crate::clock::HostClock;

/// Linux `clock_gettime(CLOCK_MONOTONIC)` [`HostClock`] backend.
#[derive(Debug, Default, Clone, Copy)]
pub struct LinuxClock;

impl LinuxClock {
    /// Construct a [`LinuxClock`] instance.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl HostClock for LinuxClock {
    fn now_ticks(&self) -> u64 {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `ts` is valid stack storage for `CLOCK_MONOTONIC`.
        let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
        if rc != 0 {
            return 0;
        }
        (ts.tv_sec.max(0) as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(ts.tv_nsec.max(0) as u64)
    }

    fn frequency_hz(&self) -> u64 {
        1_000_000_000
    }

    fn sleep(&self, duration: Duration) {
        std::thread::sleep(duration);
    }
}
