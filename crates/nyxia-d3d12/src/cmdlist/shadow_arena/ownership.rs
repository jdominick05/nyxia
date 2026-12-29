//! Range-level CPU/GPU ownership map, clamped sub-page hashing, and cap-merge planning for
//! `ShadowArena` (`#1066`, `#1070`, `#1072`).

use super::page_hashes::PageHashes;
use super::{MAX_OWNERSHIP_RANGES, OWNERSHIP_HASH_PAGE_BYTES, PAGE_HASH_UNTRACKED};
use crate::mem_ledger::TileRecord;
use crate::rt_control::shadow_late_pages::RangeSizes;

/// Pages from the start of each range that every reconcile walk reads (256 MiB).
pub(super) const NEAR_PAGES: u64 = 65_536;
/// Size of the slab-aligned blocks in which the pages past them are read, in turn (8 MiB). One walk
/// of a map reads whole blocks until it has this many pages.
pub(super) const FAR_SLICE_PAGES: u64 = 2_048;

const PRIME1: u64 = 0x9E37_79B1_85EB_CA87;
const PRIME2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const PRIME3: u64 = 0x1656_67B1_9E37_79F9;

#[inline]
fn hash_round(state: u64, word: &[u8; 8]) -> u64 {
    (state ^ u64::from_le_bytes(*word).wrapping_mul(PRIME2))
        .rotate_left(27)
        .wrapping_mul(PRIME1)
        .wrapping_add(PRIME3)
}

/// Fast, dependency-free 64-bit hash over a 4 KiB guest-RAM page (never returns `0`).
///
/// Four independent lanes, so the CPU is not held to one multiply chain. Every step is a
/// bijection of the value it changes, so bytes that differ only within one 8-byte word always
/// hash differently, which is what makes a single CPU write visible for certain.
#[inline]
pub(crate) fn hash_page_bytes(bytes: &[u8]) -> u64 {
    let seed: u64 = 0xCBF2_9CE4_8422_2325 ^ (bytes.len() as u64).wrapping_mul(PRIME1);
    let mut lanes = [
        seed,
        seed.wrapping_add(PRIME1),
        seed.wrapping_add(PRIME2),
        seed.wrapping_add(PRIME3),
    ];
    let (blocks, rest) = bytes.as_chunks::<32>();
    for block in blocks {
        let (words, _) = block.as_chunks::<8>();
        for (lane, word) in lanes.iter_mut().zip(words) {
            *lane = hash_round(*lane, word);
        }
    }
    let mut h = lanes[0]
        .rotate_left(1)
        .wrapping_add(lanes[1].rotate_left(7))
        .wrapping_add(lanes[2].rotate_left(12))
        .wrapping_add(lanes[3].rotate_left(18));
    let (words, tail) = rest.as_chunks::<8>();
    for word in words {
        h = hash_round(h, word);
    }
    for &b in tail {
        h ^= u64::from(b).wrapping_mul(PRIME2);
        h = h.rotate_left(11).wrapping_mul(PRIME1);
    }
    // SplitMix64 avalanche finalizer.
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    if h == PAGE_HASH_UNTRACKED { 1 } else { h }
}

/// Authoritative owner of a byte subrange within a shadowed UMA slab (`#1066`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeOwner {
    /// Live guest CPU-coherent slab memory holds the latest bytes (default for every slab).
    Guest,
    /// GPU-only `S_shadow` chunks hold the latest bytes.
    Shadow,
}

/// Classification of a half-open slab byte range `[start, end)` against [`SlabOwnershipMap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeClassification {
    /// Every byte in `[start, end)` is owned by [`RangeOwner::Guest`].
    AllGuest,
    /// Every byte in `[start, end)` is owned by [`RangeOwner::Shadow`].
    AllShadow,
    /// `[start, end)` contains both [`RangeOwner::Guest`] and [`RangeOwner::Shadow`] bytes.
    Mixed,
}

/// Promotion policy when transitioning `[start, end)` to [`RangeOwner::Shadow`] (`#1066`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromoteMode {
    /// Copy any unpromoted `Guest` gaps in-band (`guest slab -> shadow chunks`) with pre-copy
    /// and post-copy visibility barriers before updating ownership.
    ReadModifyWrite,
    /// Skip pre-copy because the GPU operation will overwrite the entire promoted range
    /// (`CopyBuffer` dst, full `ClearUAV`).
    FullOverwrite,
}

/// One coalesced `Shadow`-owned byte interval `[start, end)` with per-4 KiB guest-RAM page hashes
/// captured at promotion time (`#1066`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShadowRange {
    /// Inclusive slab-relative byte start.
    pub start: u64,
    /// Exclusive slab-relative byte end (`start < end <= total_bytes`).
    pub end: u64,
    /// Fast 64-bit guest-RAM hashes of every 4 KiB page the range touches.
    /// Entries equal to `0` (`PAGE_HASH_UNTRACKED`) indicate unreadable/untracked pages.
    pub guest_page_hashes: PageHashes,
}

impl ShadowRange {
    /// First 4 KiB slab page index overlapping `[self.start, self.end)`.
    #[inline]
    #[must_use]
    pub const fn first_page(&self) -> u64 {
        self.start / OWNERSHIP_HASH_PAGE_BYTES
    }

    /// Exclusive last 4 KiB slab page index overlapping `[self.start, self.end)`.
    #[inline]
    #[must_use]
    pub const fn last_page_excl(&self) -> u64 {
        self.end.div_ceil(OWNERSHIP_HASH_PAGE_BYTES)
    }

    /// Look up the stored 4 KiB page hash for `page_idx`, if tracked on this range.
    #[inline]
    #[must_use]
    pub fn page_hash(&self, page_idx: u64) -> Option<u64> {
        self.guest_page_hashes.get(page_idx)
    }

    /// One range over `[start, end)` that takes over the hashes of `sources`, the ranges it
    /// absorbs (ascending, inside it). A page keeps its hash only if its clamped bytes are the
    /// same as before; every other page is hashed with `subrange_hasher`.
    fn joined(
        start: u64,
        end: u64,
        sources: Vec<Self>,
        subrange_hasher: &mut dyn FnMut(u64, u64) -> u64,
    ) -> Self {
        let parts: Vec<PageHashes> = sources
            .into_iter()
            .map(|mut source| {
                // Only the first and last page of a range are clamped by it.
                for page in [source.first_page(), source.last_page_excl() - 1] {
                    if clamped_subpage_bounds(source.start, source.end, page)
                        != clamped_subpage_bounds(start, end, page)
                    {
                        source.guest_page_hashes.set(page, PAGE_HASH_UNTRACKED);
                    }
                }
                source.guest_page_hashes
            })
            .collect();
        let first = start / OWNERSHIP_HASH_PAGE_BYTES;
        let last = end.div_ceil(OWNERSHIP_HASH_PAGE_BYTES);
        let mut hashes = PageHashes::merged(first, last, parts);
        let mut untracked = Vec::new();
        hashes.for_each_untracked(first, last, |page| untracked.push(page));
        for page in untracked {
            let (sub_s, sub_e) = clamped_subpage_bounds(start, end, page);
            if sub_s < sub_e {
                hashes.set(page, subrange_hasher(sub_s, sub_e));
            }
        }
        Self {
            start,
            end,
            guest_page_hashes: hashes,
        }
    }

    /// Push the clamped sub-pages of `[start, end)` that `joined` would have to hash,
    /// ascending.
    fn push_unhashed_subpages(start: u64, end: u64, sources: &[Self], out: &mut Vec<(u64, u64)>) {
        let mut push = |page: u64| {
            let (sub_s, sub_e) = clamped_subpage_bounds(start, end, page);
            if sub_s < sub_e {
                out.push((sub_s, sub_e));
            }
        };
        // First page not yet decided.
        let mut next = start / OWNERSHIP_HASH_PAGE_BYTES;
        for source in sources {
            let first = source.first_page();
            let last = source.last_page_excl() - 1;
            (next..first).for_each(&mut push);
            let clamp_kept = |page: u64| {
                clamped_subpage_bounds(source.start, source.end, page)
                    == clamped_subpage_bounds(start, end, page)
            };
            if first >= next {
                if source.page_hash(first) == Some(PAGE_HASH_UNTRACKED) || !clamp_kept(first) {
                    push(first);
                }
                next = first + 1;
            }
            if last >= next {
                source
                    .guest_page_hashes
                    .for_each_untracked(next, last, &mut push);
                if source.page_hash(last) == Some(PAGE_HASH_UNTRACKED) || !clamp_kept(last) {
                    push(last);
                }
                next = last + 1;
            }
        }
        (next..end.div_ceil(OWNERSHIP_HASH_PAGE_BYTES)).for_each(&mut push);
    }
}

/// Compute the clamped slab-relative byte sub-range `[sub_start, sub_end)` owned by a
/// [`ShadowRange`] `[range_start, range_end)` within 4 KiB page `page_idx` (`#1070`).
#[inline]
pub(crate) fn clamped_subpage_bounds(
    range_start: u64,
    range_end: u64,
    page_idx: u64,
) -> (u64, u64) {
    let page_start = page_idx.saturating_mul(OWNERSHIP_HASH_PAGE_BYTES);
    let page_end = page_start.saturating_add(OWNERSHIP_HASH_PAGE_BYTES);
    (page_start.max(range_start), page_end.min(range_end))
}

/// Normalize a list of `[start, end)` spans in place (drop empty spans, sort, and coalesce
/// overlapping/adjacent spans).
pub(super) fn normalize_spans(spans: &mut Vec<(u64, u64)>) {
    spans.retain(|&(s, e)| s < e);
    if spans.len() <= 1 {
        return;
    }
    spans.sort_unstable();
    let mut write = 0usize;
    for read in 1..spans.len() {
        let (s, e) = spans[read];
        if s <= spans[write].1 {
            spans[write].1 = spans[write].1.max(e);
        } else {
            write += 1;
            spans[write] = (s, e);
        }
    }
    spans.truncate(write + 1);
}

/// Compute `needed \ covered` where `covered` is already normalized (sorted, disjoint).
pub(super) fn subtract_sorted_spans(
    needed: &mut Vec<(u64, u64)>,
    covered: &[(u64, u64)],
) -> Vec<(u64, u64)> {
    normalize_spans(needed);
    if needed.is_empty() || covered.is_empty() {
        return std::mem::take(needed);
    }
    let mut out = Vec::new();
    let mut cov_idx = 0usize;
    for &(mut s, e) in needed.iter() {
        while cov_idx < covered.len() && covered[cov_idx].1 <= s {
            cov_idx += 1;
        }
        let mut ci = cov_idx;
        while ci < covered.len() && covered[ci].0 < e {
            let (cs, ce) = covered[ci];
            if cs > s {
                out.push((s, cs.min(e)));
            }
            s = s.max(ce);
            if s >= e {
                break;
            }
            ci += 1;
        }
        if s < e {
            out.push((s, e));
        }
    }
    out
}

/// Merge `added` spans into an already-normalized `covered` list.
pub(super) fn merge_into_sorted_spans(covered: &mut Vec<(u64, u64)>, added: &[(u64, u64)]) {
    if added.is_empty() {
        return;
    }
    covered.extend_from_slice(added);
    normalize_spans(covered);
}

/// Promotion plan produced by [`SlabOwnershipMap::plan_promote`] strictly prior to committing
/// `Shadow` ownership (`#1070`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PromotePlan {
    /// `Guest`-owned gaps `[start, end) \ shadow_ranges` (copied under `ReadModifyWrite`, skipped
    /// under `FullOverwrite`).
    pub promote_gaps: Vec<(u64, u64)>,
    /// `Guest`-owned gaps `[left.end, right.start)` that will be absorbed by `max_ranges` cap
    /// enforcement merges. MUST ALWAYS be copied `guest -> shadow` before committing `Shadow`
    /// ownership — even under `PromoteMode::FullOverwrite`.
    pub cap_merge_gaps: Vec<(u64, u64)>,
    /// Pre-existing tracked clamped boundary sub-pages `(old_start, old_end, stored_hash)` whose
    /// clamped bounds would change during this promotion (either by plain coalescing with
    /// `[start, end)` or by `max_ranges` cap-merge). Callers MUST reconcile these against live
    /// guest RAM and invalidate any mismatched sub-pages via
    /// [`SlabOwnershipMap::apply_modified_subpages`] BEFORE emitting gap copies or re-baselining
    /// hashes so coherent CPU writes are never laundered into a wider baseline.
    pub boundary_subpages_to_verify: Vec<(u64, u64, u64)>,
    /// Clamped `(sub_start, sub_end)` sub-pages whose guest-RAM hashes must be computed outside
    /// locks prior to committing [`SlabOwnershipMap::promote`].
    pub subpages_to_hash: Vec<(u64, u64)>,
}

/// Authoritative per-slab ownership map over `[0, total_bytes)` (`#1066`, `#1070`).
///
/// Maintains sorted, strictly disjoint, coalesced [`ShadowRange`] entries capped at `max_ranges`
/// (default [`MAX_OWNERSHIP_RANGES`]). Every byte not covered by `ranges` is owned by
/// [`RangeOwner::Guest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlabOwnershipMap {
    total_bytes: u64,
    max_ranges: usize,
    invalidation_seq: u64,
    ranges: Vec<ShadowRange>,
    /// Ever-promoted tile history for the memory ledger (`#1155`); not ownership state.
    tiles: TileRecord,
    /// By slab block, since when it has waited: twice the number of the walk that last read its
    /// pages past the near ones, or one less than twice that of the walk that first found it
    /// there, so that a block never read goes first among those of one walk. Zero for a block
    /// the last walk did not find there: one that comes back queues anew.
    far_visits: Vec<u64>,
    /// Walks of this map so far.
    walks: u64,
}

impl SlabOwnershipMap {
    /// Construct an ownership map covering `[0, total_bytes)` initialized to 100% `Guest` with
    /// range cap [`MAX_OWNERSHIP_RANGES`].
    #[must_use]
    pub fn new(total_bytes: u64) -> Self {
        Self::with_max_ranges(total_bytes, MAX_OWNERSHIP_RANGES)
    }

    /// Construct an ownership map covering `[0, total_bytes)` with an explicit `max_ranges` cap
    /// (clamped to at least `1`).
    #[must_use]
    pub fn with_max_ranges(total_bytes: u64, max_ranges: usize) -> Self {
        Self {
            total_bytes,
            max_ranges: max_ranges.max(1),
            invalidation_seq: 0,
            ranges: Vec::new(),
            tiles: TileRecord::default(),
            far_visits: Vec::new(),
            walks: 0,
        }
    }

    /// Total slab byte length governed by this map.
    #[inline]
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Configured maximum number of disjoint [`ShadowRange`] entries retained by this map.
    #[inline]
    #[must_use]
    pub const fn max_ranges(&self) -> usize {
        self.max_ranges
    }

    /// Monotonic counter incremented whenever [`Self::invalidate`] removes any `Shadow` bytes.
    #[inline]
    #[must_use]
    pub(crate) const fn invalidation_seq(&self) -> u64 {
        self.invalidation_seq
    }

    #[cfg(test)]
    pub(crate) fn set_max_ranges_for_test(&mut self, max_ranges: usize) {
        self.max_ranges = max_ranges.max(1);
    }

    /// Current sorted, disjoint, coalesced `Shadow`-owned ranges.
    #[inline]
    #[must_use]
    pub fn ranges(&self) -> &[ShadowRange] {
        &self.ranges
    }

    /// Return `true` when the entire slab is currently [`RangeOwner::Guest`].
    #[inline]
    #[must_use]
    pub fn is_all_guest(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Classify `[start, end)` (clamped to `[0, total_bytes]`) as `AllGuest`, `AllShadow`, or
    /// `Mixed`.
    #[must_use]
    pub fn classify(&self, start: u64, end: u64) -> RangeClassification {
        let s = start.min(self.total_bytes);
        let e = end.min(self.total_bytes);
        if s >= e || self.ranges.is_empty() {
            return RangeClassification::AllGuest;
        }
        let idx = self.ranges.partition_point(|r| r.end <= s);
        let Some(first) = self.ranges.get(idx) else {
            return RangeClassification::AllGuest;
        };
        if first.start >= e {
            return RangeClassification::AllGuest;
        }
        if first.start <= s && first.end >= e {
            return RangeClassification::AllShadow;
        }
        RangeClassification::Mixed
    }

    /// Compute the sorted, disjoint `Guest`-owned gaps `[start, end) \ shadow_ranges`.
    #[must_use]
    pub fn guest_gaps(&self, start: u64, end: u64) -> Vec<(u64, u64)> {
        let s = start.min(self.total_bytes);
        let e = end.min(self.total_bytes);
        if s >= e {
            return Vec::new();
        }
        if self.ranges.is_empty() {
            return vec![(s, e)];
        }
        let idx = self.ranges.partition_point(|r| r.end <= s);
        let mut cursor = s;
        let mut gaps = Vec::new();
        for r in &self.ranges[idx..] {
            if r.start >= e {
                break;
            }
            if r.start > cursor {
                gaps.push((cursor, r.start.min(e)));
            }
            cursor = cursor.max(r.end);
            if cursor >= e {
                break;
            }
        }
        if cursor < e {
            gaps.push((cursor, e));
        }
        gaps
    }

    /// Return sorted, disjoint sub-intervals of `[start, end)` owned by [`RangeOwner::Shadow`].
    #[must_use]
    pub fn overlapping_shadow_ranges(&self, start: u64, end: u64) -> Vec<(u64, u64)> {
        let s = start.min(self.total_bytes);
        let e = end.min(self.total_bytes);
        if s >= e || self.ranges.is_empty() {
            return Vec::new();
        }
        let idx = self.ranges.partition_point(|r| r.end <= s);
        let mut out = Vec::new();
        for r in &self.ranges[idx..] {
            if r.start >= e {
                break;
            }
            let ov_s = r.start.max(s);
            let ov_e = r.end.min(e);
            if ov_s < ov_e {
                out.push((ov_s, ov_e));
            }
        }
        out
    }

    /// Partition `[start, end)` into contiguous `(sub_start, sub_end, owner)` pieces covering the
    /// entire clamped span in ascending order.
    #[must_use]
    pub fn partition_range(&self, start: u64, end: u64) -> Vec<(u64, u64, RangeOwner)> {
        let s = start.min(self.total_bytes);
        let e = end.min(self.total_bytes);
        if s >= e {
            return Vec::new();
        }
        if self.ranges.is_empty() {
            return vec![(s, e, RangeOwner::Guest)];
        }
        let idx = self.ranges.partition_point(|r| r.end <= s);
        let mut cursor = s;
        let mut out = Vec::new();
        for r in &self.ranges[idx..] {
            if r.start >= e {
                break;
            }
            if r.start > cursor {
                out.push((cursor, r.start.min(e), RangeOwner::Guest));
            }
            let sh_s = cursor.max(r.start);
            let sh_e = e.min(r.end);
            if sh_s < sh_e {
                out.push((sh_s, sh_e, RangeOwner::Shadow));
                cursor = sh_e;
            }
            if cursor >= e {
                break;
            }
        }
        if cursor < e {
            out.push((cursor, e, RangeOwner::Guest));
        }
        out
    }

    /// Compute the exact sorted, disjoint `Guest`-owned gaps `[left.end, right.start)` that
    /// promoting `[start, end)` will absorb to keep `self.ranges.len() <= self.max_ranges`
    /// (`#1070`).
    ///
    /// Returns an empty vector in O(log N) with zero allocations whenever promoting `[start, end)`
    /// does not exceed `self.max_ranges`.
    #[must_use]
    pub fn plan_cap_merge_gaps(&self, start: u64, end: u64) -> Vec<(u64, u64)> {
        self.plan_promote(start, end, false, false).cap_merge_gaps
    }

    /// Collect every tracked clamped boundary sub-page `(old_start, old_end, stored_hash)` of
    /// `ex` whose stored hash would not be preserved verbatim inside merged interval `[iv_s, iv_e)`
    /// because its clamped `[sub_start, sub_end)` changed. Only the first and last page of a
    /// range are clamped by it.
    fn collect_changed_boundary_subpages(
        ex: &ShadowRange,
        iv_s: u64,
        iv_e: u64,
        out: &mut Vec<(u64, u64, u64)>,
    ) {
        if (iv_s == ex.start && iv_e == ex.end) || ex.guest_page_hashes.is_empty() {
            return;
        }
        let first = ex.first_page();
        let last = ex.last_page_excl().saturating_sub(1);
        for page_idx in [Some(first), (last != first).then_some(last)]
            .into_iter()
            .flatten()
        {
            let Some(h) = ex.page_hash(page_idx) else {
                continue;
            };
            let (old_s, old_e) = clamped_subpage_bounds(ex.start, ex.end, page_idx);
            if h != PAGE_HASH_UNTRACKED
                && old_s < old_e
                && (old_s, old_e) != clamped_subpage_bounds(iv_s, iv_e, page_idx)
            {
                out.push((old_s, old_e, h));
            }
        }
    }

    /// Return every pre-existing tracked clamped boundary sub-page `(old_start, old_end,
    /// stored_hash)` whose clamped bounds would change if `[start, end)` were promoted now
    /// (`#1070`).
    #[must_use]
    pub fn plan_promote_boundary_subpages_to_verify(
        &self,
        start: u64,
        end: u64,
    ) -> Vec<(u64, u64, u64)> {
        let s = start.min(self.total_bytes);
        let e = end.min(self.total_bytes);
        if s >= e || self.ranges.is_empty() || self.classify(s, e) == RangeClassification::AllShadow
        {
            return Vec::new();
        }
        let idx = self.ranges.partition_point(|r| r.end < s);
        let mut merged_start = s;
        let mut merged_end = e;
        let mut merge_end = idx;
        while merge_end < self.ranges.len() && self.ranges[merge_end].start <= merged_end {
            merged_start = merged_start.min(self.ranges[merge_end].start);
            merged_end = merged_end.max(self.ranges[merge_end].end);
            merge_end += 1;
        }
        let post_len = self.ranges.len() - (merge_end - idx) + 1;
        let mut out = Vec::new();
        if post_len <= self.max_ranges {
            for ex in &self.ranges[idx..merge_end] {
                Self::collect_changed_boundary_subpages(ex, merged_start, merged_end, &mut out);
            }
            return out;
        }
        let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(post_len);
        for r in &self.ranges[..idx] {
            intervals.push((r.start, r.end));
        }
        intervals.push((merged_start, merged_end));
        for r in &self.ranges[merge_end..] {
            intervals.push((r.start, r.end));
        }
        while intervals.len() > self.max_ranges {
            let mut best_i = 0usize;
            let mut best_gap = u64::MAX;
            for i in 0..(intervals.len() - 1) {
                let gap = intervals[i + 1].0.saturating_sub(intervals[i].1);
                if gap < best_gap {
                    best_gap = gap;
                    best_i = i;
                }
            }
            let (_, r_e) = intervals.remove(best_i + 1);
            intervals[best_i].1 = r_e;
        }
        let mut iv_idx = 0usize;
        for ex in &self.ranges {
            while iv_idx < intervals.len() && intervals[iv_idx].1 < ex.end {
                iv_idx += 1;
            }
            if let Some(&(iv_s, iv_e)) = intervals.get(iv_idx) {
                Self::collect_changed_boundary_subpages(ex, iv_s, iv_e, &mut out);
            }
        }
        out
    }

    /// Compute the full pre-commit plan for promoting `[start, end)` (`#1070`):
    /// - `promote_gaps`: `Guest` gaps inside `[start, end)` (when `include_promote_gaps`).
    /// - `cap_merge_gaps`: `Guest` gaps `[left.end, right.start)` absorbed by `max_ranges` cap
    ///   merges (always populated, even under `FullOverwrite`).
    /// - `boundary_subpages_to_verify`: pre-existing tracked clamped boundary sub-pages whose
    ///   clamped bounds would change during plain coalescing or cap-merge (when `include_hashes`).
    /// - `subpages_to_hash`: clamped `(sub_start, sub_end)` sub-pages whose hashes must be
    ///   computed outside locks prior to committing [`Self::promote`] (when `include_hashes`).
    #[must_use]
    pub fn plan_promote(
        &self,
        start: u64,
        end: u64,
        include_promote_gaps: bool,
        include_hashes: bool,
    ) -> PromotePlan {
        let s = start.min(self.total_bytes);
        let e = end.min(self.total_bytes);
        if s >= e || self.classify(s, e) == RangeClassification::AllShadow {
            return PromotePlan::default();
        }
        let promote_gaps = if include_promote_gaps {
            self.guest_gaps(s, e)
        } else {
            Vec::new()
        };

        let idx = self.ranges.partition_point(|r| r.end < s);
        let mut merged_start = s;
        let mut merged_end = e;
        let mut merge_end = idx;
        while merge_end < self.ranges.len() && self.ranges[merge_end].start <= merged_end {
            merged_start = merged_start.min(self.ranges[merge_end].start);
            merged_end = merged_end.max(self.ranges[merge_end].end);
            merge_end += 1;
        }

        let mut subpages_to_hash = Vec::new();
        let post_len = self.ranges.len() - (merge_end - idx) + 1;
        let mut cap_merge_gaps = Vec::new();
        let mut boundary_subpages_to_verify = Vec::new();
        if post_len > self.max_ranges {
            let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(post_len);
            intervals.extend(self.ranges[..idx].iter().map(|r| (r.start, r.end)));
            intervals.push((merged_start, merged_end));
            intervals.extend(self.ranges[merge_end..].iter().map(|r| (r.start, r.end)));

            while intervals.len() > self.max_ranges {
                let mut best_i = 0usize;
                let mut best_gap = u64::MAX;
                for i in 0..(intervals.len() - 1) {
                    let gap = intervals[i + 1].0.saturating_sub(intervals[i].1);
                    if gap < best_gap {
                        best_gap = gap;
                        best_i = i;
                    }
                }
                let (r_s, r_e) = intervals.remove(best_i + 1);
                let l_e = intervals[best_i].1;
                if l_e < r_s {
                    cap_merge_gaps.push((l_e, r_s));
                }
                intervals[best_i].1 = r_e;
            }
            normalize_spans(&mut cap_merge_gaps);
            if include_hashes {
                let mut at = 0usize;
                for &(iv_s, iv_e) in &intervals {
                    let from = at;
                    while at < self.ranges.len() && self.ranges[at].end <= iv_e {
                        at += 1;
                    }
                    let sources = &self.ranges[from..at];
                    // An interval that is one untouched range keeps all it has.
                    if let [only] = sources
                        && (only.start, only.end) == (iv_s, iv_e)
                    {
                        continue;
                    }
                    ShadowRange::push_unhashed_subpages(iv_s, iv_e, sources, &mut subpages_to_hash);
                    for ex in sources {
                        Self::collect_changed_boundary_subpages(
                            ex,
                            iv_s,
                            iv_e,
                            &mut boundary_subpages_to_verify,
                        );
                    }
                }
            }
        } else if include_hashes {
            let sources = &self.ranges[idx..merge_end];
            ShadowRange::push_unhashed_subpages(
                merged_start,
                merged_end,
                sources,
                &mut subpages_to_hash,
            );
            for ex in sources {
                Self::collect_changed_boundary_subpages(
                    ex,
                    merged_start,
                    merged_end,
                    &mut boundary_subpages_to_verify,
                );
            }
        }

        if subpages_to_hash.len() > 1 {
            subpages_to_hash.sort_unstable();
            subpages_to_hash.dedup();
        }
        PromotePlan {
            promote_gaps,
            cap_merge_gaps,
            boundary_subpages_to_verify,
            subpages_to_hash,
        }
    }

    /// Return the clamped `(sub_start, sub_end)` boundary sub-pages whose stored hashes must be
    /// refreshed when [`Self::invalidate`] trims or splits existing ranges mid-page (`#1070`).
    #[must_use]
    pub fn plan_invalidate_boundary_subpages(&self, start: u64, end: u64) -> Vec<(u64, u64)> {
        let s = start.min(self.total_bytes);
        let e = end.min(self.total_bytes);
        if s >= e || self.ranges.is_empty() {
            return Vec::new();
        }
        let idx = self.ranges.partition_point(|r| r.end <= s);
        if idx >= self.ranges.len() || self.ranges[idx].start >= e {
            return Vec::new();
        }
        let mut scan_end = idx;
        while scan_end < self.ranges.len() && self.ranges[scan_end].start < e {
            scan_end += 1;
        }
        let mut out = Vec::with_capacity(2);
        for old in &self.ranges[idx..scan_end] {
            if old.start < s && !s.is_multiple_of(OWNERSHIP_HASH_PAGE_BYTES) {
                let page_idx = s / OWNERSHIP_HASH_PAGE_BYTES;
                let (sub_s, sub_e) = clamped_subpage_bounds(old.start, s, page_idx);
                if sub_s < sub_e && !out.contains(&(sub_s, sub_e)) {
                    out.push((sub_s, sub_e));
                }
            }
            if old.end > e && !e.is_multiple_of(OWNERSHIP_HASH_PAGE_BYTES) {
                let page_idx = e / OWNERSHIP_HASH_PAGE_BYTES;
                let (sub_s, sub_e) = clamped_subpage_bounds(e, old.end, page_idx);
                if sub_s < sub_e && !out.contains(&(sub_s, sub_e)) {
                    out.push((sub_s, sub_e));
                }
            }
        }
        out
    }

    /// Record every later promotion in `tiles`.
    pub(crate) fn with_tile_record(mut self, tiles: TileRecord) -> Self {
        self.tiles = tiles;
        self
    }

    /// Bytes currently owned by `Shadow`.
    pub(crate) fn shadow_owned_bytes(&self) -> u64 {
        self.ranges.iter().fold(0, |acc, r| {
            acc.saturating_add(r.end.saturating_sub(r.start))
        })
    }

    /// Promote `[start, end)` to [`RangeOwner::Shadow`], coalescing overlapping/adjacent ranges
    /// and preserving existing clamped sub-page hashes while computing hashes via
    /// `subrange_hasher(sub_start, sub_end)` for every newly covered page or boundary page whose
    /// clamped `[sub_start, sub_end)` changed (`#1066`, `#1070`).
    ///
    /// Callers emitting GPU work MUST first copy both `promote_gaps` (for `ReadModifyWrite`) and
    /// `cap_merge_gaps` (for BOTH `ReadModifyWrite` and `FullOverwrite`) planned by
    /// [`Self::plan_promote`] before committing `promote`.
    /// Returns `true` iff at least one byte transitioned from `Guest -> Shadow`.
    pub fn promote(
        &mut self,
        start: u64,
        end: u64,
        subrange_hasher: &mut dyn FnMut(u64, u64) -> u64,
    ) -> bool {
        let s = start.min(self.total_bytes);
        let e = end.min(self.total_bytes);
        if s >= e {
            return false;
        }
        if self.classify(s, e) == RangeClassification::AllShadow {
            return false;
        }
        loop {
            let to_verify = self.plan_promote_boundary_subpages_to_verify(s, e);
            if to_verify.is_empty() {
                break;
            }
            let mut modified = Vec::new();
            for (old_s, old_e, old_hash) in to_verify {
                let cur_hash = subrange_hasher(old_s, old_e);
                if cur_hash != PAGE_HASH_UNTRACKED && cur_hash != old_hash {
                    modified.push((old_s, old_e, old_hash));
                }
            }
            if modified.is_empty() {
                break;
            }
            if self.apply_modified_subpages(&modified) == 0 {
                break;
            }
        }
        let idx = self.ranges.partition_point(|r| r.end < s);
        let mut merged_start = s;
        let mut merged_end = e;
        let mut merge_end = idx;
        while merge_end < self.ranges.len() && self.ranges[merge_end].start <= merged_end {
            merged_start = merged_start.min(self.ranges[merge_end].start);
            merged_end = merged_end.max(self.ranges[merge_end].end);
            merge_end += 1;
        }

        self.tiles.mark(merged_start, merged_end);
        let sources: Vec<ShadowRange> = self.ranges.drain(idx..merge_end).collect();
        let merged = ShadowRange::joined(merged_start, merged_end, sources, subrange_hasher);
        self.ranges.insert(idx, merged);

        while self.ranges.len() > self.max_ranges {
            let mut best_i = 0usize;
            let mut best_gap = u64::MAX;
            for i in 0..(self.ranges.len() - 1) {
                let gap = self.ranges[i + 1].start.saturating_sub(self.ranges[i].end);
                if gap < best_gap {
                    best_gap = gap;
                    best_i = i;
                }
            }
            let pair: Vec<ShadowRange> = self.ranges.drain(best_i..best_i + 2).collect();
            let (new_start, new_end) = (pair[0].start, pair[1].end);
            let merged = ShadowRange::joined(new_start, new_end, pair, subrange_hasher);
            self.ranges.insert(best_i, merged);
            // A cap merge also promotes the gap between the two ranges.
            self.tiles.mark(new_start, new_end);
        }
        true
    }

    /// Subtract `[start, end)` from `Shadow` ownership (transitioning overlapping bytes back to
    /// [`RangeOwner::Guest`]), trimming or splitting ranges and their clamped sub-page hashes
    /// (`#1066`, `#1070`).
    ///
    /// When an invalidated span trims mid-page, refreshes the surviving boundary page's clamped
    /// `(sub_start, sub_end)` hash via `boundary_hasher` (or clears it to `PAGE_HASH_UNTRACKED`
    /// if no hasher was provided so a stale wider-span hash cannot cause false invalidations).
    /// Returns `true` iff at least one byte transitioned from `Shadow -> Guest`.
    pub fn invalidate(
        &mut self,
        start: u64,
        end: u64,
        mut boundary_hasher: Option<&mut dyn FnMut(u64, u64) -> u64>,
    ) -> bool {
        let s = start.min(self.total_bytes);
        let e = end.min(self.total_bytes);
        if s >= e || self.ranges.is_empty() {
            return false;
        }
        let idx = self.ranges.partition_point(|r| r.end <= s);
        if idx >= self.ranges.len() || self.ranges[idx].start >= e {
            return false;
        }
        let mut scan_end = idx;
        while scan_end < self.ranges.len() && self.ranges[scan_end].start < e {
            scan_end += 1;
        }
        let removed: Vec<ShadowRange> = self.ranges.drain(idx..scan_end).collect();
        let mut replacements: Vec<ShadowRange> = Vec::with_capacity(2);
        for old in removed {
            let keep_left = old.start < s;
            let keep_right = old.end > e;
            let (left_hashes, right_hashes) = old.guest_page_hashes.split(
                keep_left.then(|| s.div_ceil(OWNERSHIP_HASH_PAGE_BYTES)),
                keep_right.then_some(e / OWNERSHIP_HASH_PAGE_BYTES),
            );
            if let Some(mut hashes) = left_hashes {
                if !s.is_multiple_of(OWNERSHIP_HASH_PAGE_BYTES) {
                    let page = s / OWNERSHIP_HASH_PAGE_BYTES;
                    let (sub_s, sub_e) = clamped_subpage_bounds(old.start, s, page);
                    hashes.set(
                        page,
                        match boundary_hasher.as_deref_mut() {
                            Some(hasher) if sub_s < sub_e => hasher(sub_s, sub_e),
                            _ => PAGE_HASH_UNTRACKED,
                        },
                    );
                }
                replacements.push(ShadowRange {
                    start: old.start,
                    end: s,
                    guest_page_hashes: hashes,
                });
            }
            if let Some(mut hashes) = right_hashes {
                if !e.is_multiple_of(OWNERSHIP_HASH_PAGE_BYTES) {
                    let page = e / OWNERSHIP_HASH_PAGE_BYTES;
                    let (sub_s, sub_e) = clamped_subpage_bounds(e, old.end, page);
                    hashes.set(
                        page,
                        match boundary_hasher.as_deref_mut() {
                            Some(hasher) if sub_s < sub_e => hasher(sub_s, sub_e),
                            _ => PAGE_HASH_UNTRACKED,
                        },
                    );
                }
                replacements.push(ShadowRange {
                    start: e,
                    end: old.end,
                    guest_page_hashes: hashes,
                });
            }
        }
        self.ranges.splice(idx..idx, replacements);
        self.invalidation_seq = self.invalidation_seq.wrapping_add(1);
        true
    }

    /// Add this map's ranges to the counts by size.
    pub(super) fn add_range_sizes(&self, sizes: &mut RangeSizes) {
        for r in &self.ranges {
            sizes.add(r.end - r.start);
        }
    }

    /// How many of `subpages` lie `past` pages or more into their range, and the length of the
    /// longest range.
    pub(super) fn pages_past(&self, subpages: &[(u64, u64, u64)], past: u64) -> (u64, u64) {
        let count = subpages
            .iter()
            .filter(|&&(start, ..)| {
                let at = self.ranges.partition_point(|r| r.end <= start);
                self.ranges
                    .get(at)
                    .is_some_and(|r| start / OWNERSHIP_HASH_PAGE_BYTES >= r.first_page() + past)
            })
            .count();
        let longest = self.ranges.iter().map(|r| r.end - r.start).max();
        (count as u64, longest.unwrap_or(0))
    }

    /// Snapshot `(sub_start, sub_end, stored_hash)` for every tracked clamped sub-page across all
    /// active `Shadow` ranges so callers can re-hash guest RAM strictly outside the ownership lock
    /// (`#1070`).
    #[must_use]
    pub fn snapshot_tracked_subpages(&self) -> Vec<(u64, u64, u64)> {
        let pages = self
            .ranges
            .iter()
            .map(|r| r.guest_page_hashes.len())
            .sum::<u64>();
        let mut subpages = Vec::with_capacity(usize::try_from(pages).unwrap_or(0));
        for r in &self.ranges {
            for (page_idx, h) in r.guest_page_hashes.tracked() {
                let (sub_start, sub_end) = clamped_subpage_bounds(r.start, r.end, page_idx);
                if sub_start < sub_end {
                    subpages.push((sub_start, sub_end, h));
                }
            }
        }
        subpages
    }

    /// The sub-pages one reconcile walk reads, ascending: those of the first `NEAR_PAGES` pages
    /// of each range, and those of the pages past them in the blocks that have waited longest.
    /// Also returns how many such blocks there are: each is read within that many walks, however
    /// ranges are promoted and invalidated in between, so a CPU write there is seen that many
    /// walks late at most.
    pub(super) fn snapshot_walk_subpages(&mut self) -> (Vec<(u64, u64, u64)>, u64) {
        self.walks += 1;
        // `(range, first far page, end)` of every range longer than the near pages.
        let far: Vec<(usize, u64, u64)> = self
            .ranges
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                let first = r.first_page() + NEAR_PAGES;
                let end = r.last_page_excl();
                (first < end).then_some((i, first, end))
            })
            .collect();
        let mut blocks: Vec<u64> = far
            .iter()
            .flat_map(|&(_, first, end)| first / FAR_SLICE_PAGES..=(end - 1) / FAR_SLICE_PAGES)
            .collect();
        blocks.dedup();
        if let Some(&last) = blocks.last()
            && self.far_visits.len() <= last as usize
        {
            self.far_visits.resize(last as usize + 1, 0);
        }
        // A block that is no longer far forgets its wait. Kept, it would put a block that comes
        // back ahead of those that stayed.
        let mut present = blocks.iter().copied().peekable();
        for (block, visit) in (0u64..).zip(self.far_visits.iter_mut()) {
            if present.next_if_eq(&block).is_none() {
                *visit = 0;
            }
        }
        // A new block waits from now on, so blocks that keep appearing cannot hold back others.
        let (arrived, read) = (2 * self.walks - 1, 2 * self.walks);
        for &block in &blocks {
            let visit = &mut self.far_visits[block as usize];
            if *visit == 0 {
                *visit = arrived;
            }
        }
        let far_blocks = blocks.len() as u64;
        blocks.sort_unstable_by_key(|&block| (self.far_visits[block as usize], block));
        let mut picked: Vec<(usize, u64, u64)> = Vec::new();
        let mut pages = 0;
        for block in blocks {
            if pages >= FAR_SLICE_PAGES {
                break;
            }
            self.far_visits[block as usize] = read;
            let (low, high) = (block * FAR_SLICE_PAGES, (block + 1) * FAR_SLICE_PAGES);
            for &(i, first, end) in &far {
                let (from, to) = (first.max(low), end.min(high));
                if from < to {
                    pages += to - from;
                    picked.push((i, from, to));
                }
            }
        }
        picked.sort_unstable();
        let mut picked = picked.into_iter().peekable();
        let mut subpages = Vec::new();
        for (i, r) in self.ranges.iter().enumerate() {
            let mut read = |from: u64, to: u64| {
                for page in from..to {
                    let Some(hash) = r.page_hash(page).filter(|&h| h != PAGE_HASH_UNTRACKED) else {
                        continue;
                    };
                    let (sub_start, sub_end) = clamped_subpage_bounds(r.start, r.end, page);
                    if sub_start < sub_end {
                        subpages.push((sub_start, sub_end, hash));
                    }
                }
            };
            let first = r.first_page();
            read(first, r.last_page_excl().min(first + NEAR_PAGES));
            while let Some((_, from, to)) = picked.next_if(|&(at, ..)| at == i) {
                read(from, to);
            }
        }
        (subpages, far_blocks)
    }

    /// The range that still tracks exactly the sub-page `[s, e)` with `hash`.
    fn range_tracking(&self, s: u64, e: u64, hash: u64) -> Option<usize> {
        let page = s / OWNERSHIP_HASH_PAGE_BYTES;
        let from = self.ranges.partition_point(|r| r.end <= s);
        self.ranges[from..]
            .iter()
            .take_while(|r| r.start < e)
            .position(|r| {
                r.start <= s
                    && r.end >= e
                    && clamped_subpage_bounds(r.start, r.end, page) == (s, e)
                    && r.page_hash(page) == Some(hash)
            })
            .map(|at| from + at)
    }

    /// Track the sub-page `[start, end)` with `new` from now on, if it is still tracked with
    /// `old`. It stays `Shadow`.
    pub fn rebaseline_subpage(&mut self, start: u64, end: u64, old: u64, new: u64) -> bool {
        let Some(at) = self.range_tracking(start, end, old) else {
            return false;
        };
        self.ranges[at]
            .guest_page_hashes
            .set(start / OWNERSHIP_HASH_PAGE_BYTES, new);
        // A promotion that hashed a boundary page before this computes it again.
        self.invalidation_seq = self.invalidation_seq.wrapping_add(1);
        true
    }

    /// Invalidate ONLY the exact clamped `(sub_start, sub_end)` slices in `modified_subpages`
    /// (`(sub_start, sub_end, expected_old_hash)`) whose owning [`ShadowRange`] still holds that
    /// exact clamped sub-range and `expected_old_hash`, leaving unrelated neighbor `ShadowRange`s
    /// sharing the same 4 KiB page untouched (`#1070`).
    ///
    /// Returns the number of invalidated sub-pages.
    pub fn apply_modified_subpages(&mut self, modified_subpages: &[(u64, u64, u64)]) -> u64 {
        if modified_subpages.is_empty() || self.ranges.is_empty() {
            return 0;
        }
        let mut invalidated_subpages = 0u64;
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for &(sub_start, sub_end, expected_old) in modified_subpages {
            let s = sub_start.min(self.total_bytes);
            let e = sub_end.min(self.total_bytes);
            if s >= e {
                continue;
            }
            if self.range_tracking(s, e, expected_old).is_none() {
                continue;
            }
            invalidated_subpages = invalidated_subpages.saturating_add(1);
            if let Some(last) = spans.last_mut()
                && last.1 == s
            {
                last.1 = e;
            } else {
                spans.push((s, e));
            }
        }
        for (s, e) in spans {
            let _ = self.invalidate(s, e, None);
        }
        invalidated_subpages
    }

    /// Convenience synchronous sub-page hash reconciliation for pure unit tests and single-lock
    /// use (`#1070`).
    pub fn reconcile_subpage_hashes(
        &mut self,
        subrange_hasher: &mut dyn FnMut(u64, u64) -> u64,
    ) -> u64 {
        let tracked = self.snapshot_tracked_subpages();
        let mut modified = Vec::new();
        for (sub_start, sub_end, old_hash) in tracked {
            let cur_hash = subrange_hasher(sub_start, sub_end);
            if cur_hash != PAGE_HASH_UNTRACKED && cur_hash != old_hash {
                modified.push((sub_start, sub_end, old_hash));
            }
        }
        self.apply_modified_subpages(&modified)
    }
}

#[cfg(test)]
mod pages_past_tests {
    use super::*;

    #[test]
    fn a_page_is_counted_by_its_offset_into_its_own_range() {
        const PAGE: u64 = OWNERSHIP_HASH_PAGE_BYTES;
        let mut map = SlabOwnershipMap::new(64 * PAGE);
        map.promote(0, 16 * PAGE, &mut |_, _| 1);
        map.promote(32 * PAGE, 36 * PAGE, &mut |_, _| 1);
        let changed = [3, 8, 15, 33, 40].map(|p| (p * PAGE, (p + 1) * PAGE, 1));
        // Pages 8 and 15; page 33 is near the start of its range and page 40 is in none.
        assert_eq!(map.pages_past(&changed, 8), (2, 16 * PAGE));
    }

    #[test]
    fn walks_read_the_near_pages_every_time_and_the_rest_in_turn() {
        const PAGE: u64 = OWNERSHIP_HASH_PAGE_BYTES;
        let pages = NEAR_PAGES + 2 * FAR_SLICE_PAGES + 100;
        let mut map = SlabOwnershipMap::new(pages * PAGE);
        map.promote(0, pages * PAGE, &mut |_, _| 1);
        let mut seen = std::collections::HashSet::new();
        for walk in 0..6 {
            let (read, cycle) = map.snapshot_walk_subpages();
            assert_eq!(cycle, 3);
            let far = read.len() as u64 - NEAR_PAGES;
            assert!(
                (1..2 * FAR_SLICE_PAGES).contains(&far),
                "walk {walk}: {far}"
            );
            assert!(read.windows(2).all(|w| w[0].0 < w[1].0), "walk {walk}");
            assert_eq!(read[NEAR_PAGES as usize - 1].0, (NEAR_PAGES - 1) * PAGE);
            seen.extend(read.iter().map(|&(start, ..)| start / PAGE));
            if walk == 2 {
                assert_eq!(seen.len() as u64, pages);
            }
        }
    }

    #[test]
    fn a_far_page_is_read_within_the_cycle_while_ranges_split_and_merge() {
        const PAGE: u64 = OWNERSHIP_HASH_PAGE_BYTES;
        const BLOCKS: u64 = 4;
        let pages = NEAR_PAGES + BLOCKS * FAR_SLICE_PAGES;
        let mut map = SlabOwnershipMap::new(pages * PAGE);
        map.promote(0, pages * PAGE, &mut |_, _| 1);
        // Splitting two blocks into the range moves the far part by two blocks and back.
        let cut = 2 * FAR_SLICE_PAGES * PAGE;
        let target = (pages - 1) * PAGE;
        let mut waited = 0;
        for walk in 0..40 {
            let (read, _) = map.snapshot_walk_subpages();
            waited += 1;
            if read.iter().any(|&(start, ..)| start == target) {
                waited = 0;
            }
            assert!(waited < BLOCKS, "walk {walk}");
            if walk % 3 == 0 {
                map.invalidate(cut, cut + PAGE, None);
            } else {
                map.promote(cut, cut + PAGE, &mut |_, _| 1);
            }
        }
    }

    #[test]
    fn a_block_that_comes_back_does_not_go_ahead_of_those_that_stayed() {
        const PAGE: u64 = OWNERSHIP_HASH_PAGE_BYTES;
        const BLOCKS: u64 = 4;
        let pages = NEAR_PAGES + BLOCKS * FAR_SLICE_PAGES;
        let mut map = SlabOwnershipMap::new(pages * PAGE);
        map.promote(0, pages * PAGE, &mut |_, _| 1);
        // Every block but the first leaves and comes back.
        let cut = (NEAR_PAGES + FAR_SLICE_PAGES) * PAGE;
        let stayed = NEAR_PAGES * PAGE;
        let reads_it = |map: &mut SlabOwnershipMap| {
            let (read, _) = map.snapshot_walk_subpages();
            read.iter().any(|&(start, ..)| start == stayed)
        };
        for _ in 0..BLOCKS {
            map.snapshot_walk_subpages();
        }
        map.invalidate(cut, pages * PAGE, None);
        assert!(reads_it(&mut map));
        assert!(reads_it(&mut map));
        map.promote(cut, pages * PAGE, &mut |_, _| 1);
        assert!(
            reads_it(&mut map),
            "it has waited longer than those that came back"
        );
    }
}
