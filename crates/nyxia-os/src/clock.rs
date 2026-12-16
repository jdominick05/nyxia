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
}
