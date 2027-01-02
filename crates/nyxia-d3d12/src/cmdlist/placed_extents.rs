//! The logical extents of live placed buffers, and the search for those over an address.

use std::collections::{BTreeMap, HashMap};

use super::cover_list::{CoverList, Covered};

/// `(token, base, logical_size)` of a large extent.
impl Covered for (u64, u64, u64) {
    fn span(&self) -> (u64, u64) {
        (self.1, self.2)
    }
}

#[derive(Default)]
pub(super) struct PlacedBufferExtentInner {
    /// Small/normal placed-buffer logical ranges (`size <= BUFFER_ADDR_LARGE_THRESHOLD`) keyed by
    /// base guest GPU VA. Each bucket stores `(token, logical_size)` in ascending insertion order.
    pub(super) by_base: BTreeMap<u64, Vec<(u64, u64)>>,
    /// Global maximum logical size of any entry currently in `by_base` (bounded by
    /// `BUFFER_ADDR_LARGE_THRESHOLD` unless empty).
    pub(super) small_max_size: u64,
    /// Large placed-buffer logical ranges (`size > BUFFER_ADDR_LARGE_THRESHOLD`):
    /// `(token, base, logical_size)`.
    pub(super) large: CoverList<(u64, u64, u64)>,
    /// Reverse index from unique registration token to `(base, is_large)` for O(log N) removal.
    pub(super) by_token: HashMap<u64, (u64, bool)>,
    /// Monotonic token counter preserving LIFO newest-covering-entry resolution.
    pub(super) next_token: u64,
}

impl PlacedBufferExtentInner {
    /// The bytes left from `address` in the newest extent over it, and in the longest one.
    pub(super) fn newest_and_longest(&self, address: u64) -> Option<(u64, u64)> {
        if address == 0 || (self.small_max_size == 0 && self.large.len() == 0) {
            return None;
        }
        let mut newest: Option<(u64, u64)> = None;
        let mut longest = 0;
        let mut over = |token: u64, base: u64, size: u64| {
            let offset = address - base;
            if offset >= size {
                return;
            }
            let left = size - offset;
            if newest.is_none_or(|(held, _)| token > held) {
                newest = Some((token, left));
            }
            longest = longest.max(left);
        };
        if self.small_max_size > 0 {
            let min_base = address.saturating_sub(self.small_max_size - 1);
            for (&base, bucket) in self.by_base.range(min_base..=address) {
                for &(token, size) in bucket {
                    over(token, base, size);
                }
            }
        }
        self.large
            .covering(address, |&(token, base, size)| over(token, base, size));
        newest.map(|(_, left)| (left, longest))
    }
}
