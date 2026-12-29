//! A set that forgets its old members, for what idle eviction remembers (`#1158`).

use std::collections::HashSet;
use std::hash::Hash;
use std::time::{Duration, Instant};

/// How long a member is remembered at least; it is gone after twice this.
const KEEP: Duration = Duration::from_secs(10 * 60);

/// Two generations: inserts fill `current`, and the older one is dropped when the next starts.
/// Only inserts age the set, so it never holds more than two generations of them.
pub(crate) struct RecentSet<T> {
    current: HashSet<T>,
    previous: HashSet<T>,
    started: Instant,
}

impl<T> Default for RecentSet<T> {
    fn default() -> Self {
        Self {
            current: HashSet::new(),
            previous: HashSet::new(),
            started: Instant::now(),
        }
    }
}

impl<T: Eq + Hash> RecentSet<T> {
    pub(crate) fn insert(&mut self, now: Instant, member: T) {
        let age = now.saturating_duration_since(self.started);
        if age >= KEEP {
            self.previous = std::mem::take(&mut self.current);
            if age >= 2 * KEEP {
                self.previous.clear();
            }
            self.started = now;
        }
        self.current.insert(member);
    }

    /// Forget `member`; `true` if it was remembered.
    pub(crate) fn remove(&mut self, member: &T) -> bool {
        let current = self.current.remove(member);
        self.previous.remove(member) || current
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn members_stay_for_one_period_and_are_gone_after_two() {
        let mut set = RecentSet::default();
        let start = set.started;
        set.insert(start + KEEP / 2, 1);
        set.insert(start + KEEP, 2);
        assert!(set.remove(&1), "one rotation keeps it");
        set.insert(start + KEEP, 1);
        set.insert(start + 2 * KEEP, 3);
        assert!(set.remove(&1));
        set.insert(start + 3 * KEEP, 4);
        assert!(!set.remove(&2), "the second rotation drops it");
        set.insert(start + 6 * KEEP, 5);
        assert!(
            !set.remove(&3) && !set.remove(&4),
            "a long pause drops both"
        );
        assert!(set.remove(&5) && !set.remove(&5));
    }
}
