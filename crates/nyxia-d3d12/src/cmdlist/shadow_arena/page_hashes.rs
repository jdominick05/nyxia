//! Guest page hashes of one `Shadow` range: one per 4 KiB page it touches, with no cap.
//!
//! The hashes sit in blocks aligned to the slab, so merging and splitting ranges moves blocks
//! instead of copying every hash, and dropping a range frees its hashes.

use super::PAGE_HASH_UNTRACKED;

/// Pages whose hashes one block holds (256 KiB of slab).
pub(super) const BLOCK_PAGES: u64 = 64;

type Block = [u64; BLOCK_PAGES as usize];

fn untracked_block() -> Box<Block> {
    Box::new([PAGE_HASH_UNTRACKED; BLOCK_PAGES as usize])
}

/// Hashes of the slab pages `[first, end)`, `PAGE_HASH_UNTRACKED` where a page has none.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PageHashes {
    first: u64,
    end: u64,
    /// The blocks from the one holding `first` to the one holding `end - 1`. Slots outside
    /// `[first, end)` are untracked, so equal contents compare equal.
    blocks: Vec<Box<Block>>,
}

impl PageHashes {
    /// The hashes of `[first, end)` taken over from `parts`, ascending ranges inside it. Pages no
    /// part holds are untracked. Where two parts share a page, a tracked hash wins.
    pub(super) fn merged(first: u64, end: u64, parts: impl IntoIterator<Item = Self>) -> Self {
        if first >= end {
            return Self::default();
        }
        let base = first / BLOCK_PAGES;
        let count = (end - 1) / BLOCK_PAGES - base + 1;
        let mut blocks: Vec<Option<Box<Block>>> = Vec::new();
        blocks.resize_with(usize::try_from(count).unwrap_or(0), || None);
        for part in parts {
            let at = (part.first / BLOCK_PAGES).saturating_sub(base);
            for (rel, block) in part.blocks.into_iter().enumerate() {
                let Some(slot) = blocks.get_mut(at as usize + rel) else {
                    break;
                };
                match slot {
                    None => *slot = Some(block),
                    Some(held) => {
                        for (mine, theirs) in held.iter_mut().zip(block.iter()) {
                            if *theirs != PAGE_HASH_UNTRACKED {
                                *mine = *theirs;
                            }
                        }
                    }
                }
            }
        }
        Self {
            first,
            end,
            blocks: blocks
                .into_iter()
                .map(|b| b.unwrap_or_else(untracked_block))
                .collect(),
        }
    }

    /// Cut into the pages below `left_end` and the pages from `right_first` on. Either side is
    /// `None` when not wanted; the block they share is copied, every other block moves.
    pub(super) fn split(
        mut self,
        left_end: Option<u64>,
        right_first: Option<u64>,
    ) -> (Option<Self>, Option<Self>) {
        let base = self.first / BLOCK_PAGES;
        let block_of = |page: u64| (page / BLOCK_PAGES - base) as usize;
        let left_end = left_end.map(|e| e.clamp(self.first, self.end));
        let right_first = right_first.map(|f| f.clamp(self.first, self.end));
        let left_blocks = left_end
            .filter(|&e| e > self.first)
            .map(|e| block_of(e - 1) + 1);
        let right = right_first.filter(|&f| f < self.end).map(|first| {
            let at = block_of(first);
            let mut blocks = self.blocks.split_off(at);
            // The left side keeps the shared block.
            if left_blocks.is_some_and(|n| n > at)
                && let Some(shared) = blocks.first()
            {
                self.blocks.push(shared.clone());
            }
            if let Some(head) = blocks.first_mut() {
                head[..(first % BLOCK_PAGES) as usize].fill(PAGE_HASH_UNTRACKED);
            }
            Self {
                first,
                end: self.end,
                blocks,
            }
        });
        let left = left_end.zip(left_blocks).map(|(end, count)| {
            let mut blocks = self.blocks;
            blocks.truncate(count);
            blocks.shrink_to_fit();
            if let Some(tail) = blocks.last_mut()
                && !end.is_multiple_of(BLOCK_PAGES)
            {
                tail[(end % BLOCK_PAGES) as usize..].fill(PAGE_HASH_UNTRACKED);
            }
            Self {
                first: self.first,
                end,
                blocks,
            }
        });
        (left, right)
    }

    fn slot(&self, page: u64) -> Option<(usize, usize)> {
        (self.first <= page && page < self.end).then(|| {
            (
                (page / BLOCK_PAGES - self.first / BLOCK_PAGES) as usize,
                (page % BLOCK_PAGES) as usize,
            )
        })
    }

    /// The hash of `page`, `None` outside the range.
    #[must_use]
    pub fn get(&self, page: u64) -> Option<u64> {
        self.slot(page).map(|(block, at)| self.blocks[block][at])
    }

    /// Store the hash of `page`; a page outside the range is ignored.
    pub(super) fn set(&mut self, page: u64, hash: u64) {
        if let Some((block, at)) = self.slot(page) {
            self.blocks[block][at] = hash;
        }
    }

    /// Pages the range holds a hash slot for.
    #[must_use]
    pub const fn len(&self) -> u64 {
        self.end - self.first
    }

    /// Whether the range has no pages.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.first >= self.end
    }

    /// Every slot in page order.
    #[must_use]
    pub fn to_vec(&self) -> Vec<u64> {
        (self.first..self.end)
            .filter_map(|page| self.get(page))
            .collect()
    }

    /// `(page, hash)` of every tracked page, ascending.
    pub(super) fn tracked(&self) -> impl Iterator<Item = (u64, u64)> {
        let base = self.first / BLOCK_PAGES * BLOCK_PAGES;
        self.blocks.iter().enumerate().flat_map(move |(n, block)| {
            let start = base + n as u64 * BLOCK_PAGES;
            block
                .iter()
                .enumerate()
                .filter(|&(_, &hash)| hash != PAGE_HASH_UNTRACKED)
                .map(move |(at, &hash)| (start + at as u64, hash))
        })
    }

    /// Call `visit` with every untracked page of `[from, to)` inside the range, ascending.
    pub(super) fn for_each_untracked(&self, from: u64, to: u64, mut visit: impl FnMut(u64)) {
        let (from, to) = (from.max(self.first), to.min(self.end));
        let mut page = from;
        while page < to {
            let (block, at) = (
                (page / BLOCK_PAGES - self.first / BLOCK_PAGES) as usize,
                page % BLOCK_PAGES,
            );
            let stop = (page - at + BLOCK_PAGES).min(to);
            let slots = &self.blocks[block][at as usize..(at + stop - page) as usize];
            // Most blocks are fully tracked.
            if slots.contains(&PAGE_HASH_UNTRACKED) {
                for (rel, &hash) in slots.iter().enumerate() {
                    if hash == PAGE_HASH_UNTRACKED {
                        visit(page + rel as u64);
                    }
                }
            }
            page = stop;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::super::{OWNERSHIP_HASH_PAGE_BYTES as PAGE, SlabOwnershipMap};
    use super::*;

    /// A stand-in for the hash of the guest bytes of `[start, end)`.
    fn hash_of(start: u64, end: u64) -> u64 {
        (start << 32 | end).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1
    }

    /// Promote the way the arena does: only the sub-pages the plan named have a hash ready.
    fn promote(map: &mut SlabOwnershipMap, start: u64, end: u64) -> bool {
        let ready: HashSet<(u64, u64)> = map
            .plan_promote(start, end, true, true)
            .subpages_to_hash
            .into_iter()
            .collect();
        map.promote(start, end, &mut |s, e| {
            if ready.contains(&(s, e)) {
                hash_of(s, e)
            } else {
                PAGE_HASH_UNTRACKED
            }
        })
    }

    /// Every page of every range holds the hash of exactly the bytes the range owns in it.
    fn assert_all_pages_tracked(map: &SlabOwnershipMap) {
        for range in map.ranges() {
            let pages: Vec<u64> = (range.first_page()..range.last_page_excl()).collect();
            assert_eq!(range.guest_page_hashes.len(), pages.len() as u64);
            for page in pages {
                let start = (page * PAGE).max(range.start);
                let end = ((page + 1) * PAGE).min(range.end);
                assert_eq!(
                    range.page_hash(page),
                    Some(hash_of(start, end)),
                    "page {page} of [{}, {})",
                    range.start,
                    range.end
                );
            }
        }
        let tracked: usize = map
            .ranges()
            .iter()
            .map(|r| (r.last_page_excl() - r.first_page()) as usize)
            .sum();
        assert_eq!(map.snapshot_tracked_subpages().len(), tracked);
    }

    #[test]
    fn a_range_of_any_size_tracks_every_page_through_splits_and_merges() {
        const GIB: u64 = 1 << 30;
        let mut map = SlabOwnershipMap::new(GIB);
        promote(&mut map, 0, GIB);
        assert_eq!(map.snapshot_tracked_subpages().len() as u64, GIB / PAGE);

        // A hole far past the first 256 MiB, then the same page again.
        let hole = 700 << 20;
        assert!(map.invalidate(hole, hole + PAGE, None));
        assert_eq!(map.ranges().len(), 2);
        assert_all_pages_tracked(&map);
        let plan = map.plan_promote(hole, hole + PAGE, true, true);
        assert_eq!(plan.subpages_to_hash, vec![(hole, hole + PAGE)]);
        promote(&mut map, hole, hole + PAGE);
        assert_eq!(map.ranges().len(), 1);
        assert_all_pages_tracked(&map);
    }

    #[test]
    fn every_owned_page_stays_tracked_under_random_promotes_and_invalidations() {
        const TOTAL: u64 = 700 * PAGE;
        for (seed, max_ranges) in [(1u64, 4096), (2, 3), (3, 1), (4, 8)] {
            let mut map = SlabOwnershipMap::with_max_ranges(TOTAL, max_ranges);
            let mut state = seed;
            let mut next = |below: u64| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 33) % below
            };
            for _ in 0..600 {
                // Half the bounds are page aligned, the rest cut into a page.
                let mut bound = |limit: u64| {
                    let at = next(limit);
                    if next(2) == 0 { at / PAGE * PAGE } else { at }
                };
                let start = bound(TOTAL);
                let end = (start + 1 + bound(90 * PAGE)).min(TOTAL);
                if next(3) == 0 {
                    // Splitting a range may pass the cap.
                    map.invalidate(start, end, Some(&mut hash_of));
                } else if promote(&mut map, start, end) {
                    // A promotion that adds pages restores it.
                    assert!(map.ranges().len() <= max_ranges);
                }
                assert_all_pages_tracked(&map);
            }
        }
    }

    #[test]
    fn a_page_that_could_not_be_read_is_left_out_of_the_reconcile_walk() {
        let mut map = SlabOwnershipMap::new(4 * PAGE);
        map.promote(0, 4 * PAGE, &mut |s, e| {
            if s == PAGE {
                PAGE_HASH_UNTRACKED
            } else {
                hash_of(s, e)
            }
        });
        // The walk reads only what this returns, so a page that becomes readable later is not
        // taken for a CPU write that would drop GPU-written bytes.
        let walked: Vec<u64> = map
            .snapshot_tracked_subpages()
            .iter()
            .map(|&(start, ..)| start / PAGE)
            .collect();
        assert_eq!(walked, vec![0, 2, 3]);
    }

    #[test]
    fn ranges_compare_by_their_pages_only() {
        let mut whole = PageHashes::merged(10, 300, []);
        for page in 10..300 {
            whole.set(page, page);
        }
        let (left, right) = whole.clone().split(Some(100), Some(101));
        let (left, right) = (left.unwrap(), right.unwrap());
        assert_eq!(left.to_vec(), (10..100).collect::<Vec<_>>());
        assert_eq!(right.to_vec(), (101..300).collect::<Vec<_>>());
        let mut again = PageHashes::merged(10, 300, [left, right]);
        assert_eq!(again.get(100), Some(PAGE_HASH_UNTRACKED));
        again.set(100, 100);
        assert_eq!(again, whole);
    }
}
