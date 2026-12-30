//! How long the next wait for a compile may be, shared by every thread of a present interval.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::{DEFAULT_LIMIT, GRACE, Interval, RESERVE};

/// The waiting of one present interval.
#[derive(Debug, Default)]
pub(super) struct Budget {
    presents: u64,
    /// The interval's limit counts from its first wait, and never past the ceiling.
    deadline: Option<Instant>,
    /// Spent of [`RESERVE`].
    past: Duration,
}

impl Budget {
    /// Advance to a strictly newer present interval; older intervals never reset or modify state.
    fn enter(&mut self, interval: &Interval) {
        if interval.presents > self.presents {
            *self = Self {
                presents: interval.presents,
                ..Self::default()
            };
        }
    }

    /// Until when a wait that starts `now` may last: never past the ceiling after the last
    /// present.
    ///
    /// A waiter from an older present interval gets `now` immediately without touching the active
    /// interval's state.
    pub(super) fn until(&mut self, interval: &Interval, now: Instant) -> Instant {
        if interval.presents < self.presents {
            return now;
        }
        self.enter(interval);
        let ceiling = now + interval.ceiling.saturating_sub(interval.since_present);
        // A limit too large to add to a time is past the ceiling.
        let deadline = *self.deadline.get_or_insert_with(|| {
            now.checked_add(interval.limit)
                .map_or(ceiling, |limit| limit.min(ceiling))
        });
        if now < deadline {
            return deadline;
        }
        // A limit set below the default is the whole of the waiting.
        let reserve = if interval.limit < DEFAULT_LIMIT {
            Duration::ZERO
        } else {
            RESERVE
        };
        ceiling.min(now + GRACE.min(reserve.saturating_sub(self.past)))
    }

    /// Account a wait from `from` to `to`, charging only the interval it belongs to.
    pub(super) fn charge(&mut self, interval: &Interval, from: Instant, to: Instant) {
        if interval.presents != self.presents {
            return;
        }
        if let Some(deadline) = self.deadline {
            self.past = self
                .past
                .saturating_add(to.saturating_duration_since(from.max(deadline)));
        }
    }

    #[cfg(test)]
    pub(super) fn exhaust_for_test(&mut self, presents: u64) {
        self.presents = presents;
        self.deadline = Some(Instant::now());
        self.past = RESERVE;
    }

    #[cfg(test)]
    pub(super) fn reset_for_test(&mut self) {
        *self = Self::default();
    }
}

pub(super) static BUDGET: Mutex<Budget> = Mutex::new(Budget {
    presents: 0,
    deadline: None,
    past: Duration::ZERO,
});
