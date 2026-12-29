//! Range-level CPU/GPU ownership map, clamped sub-page hashing, and cap-merge planning for
//! `ShadowArena` (`#1066`, `#1070`, `#1072`).

use std::sync::atomic::{AtomicU32, Ordering};

use super::{
    MAX_HASHED_PAGES_PER_RANGE, MAX_OWNERSHIP_RANGES, OWNERSHIP_HASH_PAGE_BYTES,
    PAGE_HASH_UNTRACKED,
};
use crate::mem_ledger::TileRecord;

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
    /// Fast 64-bit guest-RAM hashes for 4 KiB pages `[first_page .. first_page + len)`.
    /// Entries equal to `0` (`PAGE_HASH_UNTRACKED`) indicate unreadable/untracked pages.
    pub guest_page_hashes: Vec<u64>,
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
        let first = self.first_page();
        let rel = usize::try_from(page_idx.checked_sub(first)?).ok()?;
        self.guest_page_hashes.get(rel).copied()
    }

    fn slice_hashes_for(&self, new_start: u64, new_end: u64) -> Vec<u64> {
        let new_first = new_start / OWNERSHIP_HASH_PAGE_BYTES;
        let new_last_excl = new_end.div_ceil(OWNERSHIP_HASH_PAGE_BYTES);
        let page_count = usize::try_from(new_last_excl.saturating_sub(new_first))
            .unwrap_or(usize::MAX)
            .min(MAX_HASHED_PAGES_PER_RANGE);
        let old_first = self.first_page();
        let mut out = Vec::with_capacity(page_count);
        for i in 0..page_count {
            let page_idx = new_first + i as u64;
            let h = page_idx
                .checked_sub(old_first)
                .and_then(|rel| usize::try_from(rel).ok())
                .and_then(|idx| self.guest_page_hashes.get(idx).copied())
                .unwrap_or(PAGE_HASH_UNTRACKED);
            out.push(h);
        }
        out
    }
}

/// Say once, as a coalesced range outgrows the pages hashed to see CPU writes
/// (`NYXIA_RT_DIAG_VALIDATE=1`). `before` are the lengths of the ranges merged into it.
fn note_unchecked_range(start: u64, len: u64, before: [u64; 2]) {
    static SAID: AtomicU32 = AtomicU32::new(0);
    let Some(line) = unchecked_range_line(start, len, before) else {
        return;
    };
    if crate::rt_control::rt_diag_validate_env_enabled()
        && SAID.fetch_add(1, Ordering::Relaxed) < 32
    {
        eprintln!("{line}");
    }
}

fn unchecked_range_line(start: u64, len: u64, before: [u64; 2]) -> Option<String> {
    let checked = MAX_HASHED_PAGES_PER_RANGE as u64 * OWNERSHIP_HASH_PAGE_BYTES;
    (len > checked && before.iter().all(|&b| b <= checked)).then(|| {
        format!(
            "[nyxia-rt-validate] shadow_range_over_hashed_pages slab_offset={start} bytes={len} hashed_bytes={checked}"
        )
    })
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
    /// clamped bounds would change (or whose hash would be dropped past
    /// [`MAX_HASHED_PAGES_PER_RANGE`]) during this promotion (either by plain coalescing with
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
    /// (either because its clamped `[sub_start, sub_end)` changed or because its page index fell
    /// past [`MAX_HASHED_PAGES_PER_RANGE`]).
    fn collect_changed_boundary_subpages(
        ex: &ShadowRange,
        iv_s: u64,
        iv_e: u64,
        out: &mut Vec<(u64, u64, u64)>,
    ) {
        if (iv_s == ex.start && iv_e == ex.end) || ex.guest_page_hashes.is_empty() {
            return;
        }
        let ex_first = ex.first_page();
        let iv_first = iv_s / OWNERSHIP_HASH_PAGE_BYTES;
        let iv_last_excl = iv_e.div_ceil(OWNERSHIP_HASH_PAGE_BYTES);
        let iv_page_span = iv_last_excl.saturating_sub(iv_first);
        let iv_hashed_cap = iv_page_span.min(MAX_HASHED_PAGES_PER_RANGE as u64);

        let check_page = |page_idx: u64, out: &mut Vec<(u64, u64, u64)>| {
            let Some(h) = ex.page_hash(page_idx) else {
                return;
            };
            if h == PAGE_HASH_UNTRACKED {
                return;
            }
            let (old_s, old_e) = clamped_subpage_bounds(ex.start, ex.end, page_idx);
            if old_s >= old_e {
                return;
            }
            let (new_s, new_e) = clamped_subpage_bounds(iv_s, iv_e, page_idx);
            let dropped_by_cap = page_idx
                .checked_sub(iv_first)
                .is_none_or(|d| d >= iv_hashed_cap);
            if (old_s, old_e) != (new_s, new_e) || dropped_by_cap {
                out.push((old_s, old_e, h));
            }
        };

        if iv_page_span <= MAX_HASHED_PAGES_PER_RANGE as u64 {
            let first_p = ex_first;
            let last_p = ex.last_page_excl().saturating_sub(1);
            check_page(first_p, out);
            if last_p != first_p {
                check_page(last_p, out);
            }
        } else {
            for rel in 0..ex.guest_page_hashes.len() {
                check_page(ex_first + rel as u64, out);
            }
        }
    }

    /// Return every pre-existing tracked clamped boundary sub-page `(old_start, old_end,
    /// stored_hash)` whose clamped bounds would change (or whose hash would be dropped past
    /// [`MAX_HASHED_PAGES_PER_RANGE`]) if `[start, end)` were promoted now (`#1070`).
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
        if include_hashes {
            let first_page = merged_start / OWNERSHIP_HASH_PAGE_BYTES;
            let last_page_excl = merged_end.div_ceil(OWNERSHIP_HASH_PAGE_BYTES);
            let page_count = usize::try_from(last_page_excl.saturating_sub(first_page))
                .unwrap_or(usize::MAX)
                .min(MAX_HASHED_PAGES_PER_RANGE);
            for rel in 0..page_count {
                let page_idx = first_page + rel as u64;
                let (sub_s, sub_e) = clamped_subpage_bounds(merged_start, merged_end, page_idx);
                let preserved = self.ranges[idx..merge_end].iter().any(|ex| {
                    clamped_subpage_bounds(ex.start, ex.end, page_idx) == (sub_s, sub_e)
                        && ex
                            .page_hash(page_idx)
                            .is_some_and(|h| h != PAGE_HASH_UNTRACKED)
                });
                if !preserved && sub_s < sub_e {
                    subpages_to_hash.push((sub_s, sub_e));
                }
            }
        }

        let post_len = self.ranges.len() - (merge_end - idx) + 1;
        let mut cap_merge_gaps = Vec::new();
        let mut boundary_subpages_to_verify = Vec::new();
        if post_len > self.max_ranges {
            let mut intervals: Vec<(u64, u64, Option<usize>)> = Vec::with_capacity(post_len);
            for (orig_i, r) in self.ranges[..idx].iter().enumerate() {
                intervals.push((r.start, r.end, Some(orig_i)));
            }
            intervals.push((merged_start, merged_end, None));
            for (rel_i, r) in self.ranges[merge_end..].iter().enumerate() {
                intervals.push((r.start, r.end, Some(merge_end + rel_i)));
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
                let (r_s, r_e, r_orig) = intervals.remove(best_i + 1);
                let (l_s, l_e, l_orig) = intervals[best_i];
                if l_e < r_s {
                    cap_merge_gaps.push((l_e, r_s));
                }
                if include_hashes {
                    let new_first = l_s / OWNERSHIP_HASH_PAGE_BYTES;
                    let new_last_excl = r_e.div_ceil(OWNERSHIP_HASH_PAGE_BYTES);
                    let new_count = usize::try_from(new_last_excl.saturating_sub(new_first))
                        .unwrap_or(usize::MAX)
                        .min(MAX_HASHED_PAGES_PER_RANGE);
                    for rel in 0..new_count {
                        let page_idx = new_first + rel as u64;
                        let (sub_s, sub_e) = clamped_subpage_bounds(l_s, r_e, page_idx);
                        if sub_s >= sub_e {
                            continue;
                        }
                        let preserved_left = clamped_subpage_bounds(l_s, l_e, page_idx)
                            == (sub_s, sub_e)
                            && l_orig.map_or(true, |oi| {
                                self.ranges[oi]
                                    .page_hash(page_idx)
                                    .is_some_and(|h| h != PAGE_HASH_UNTRACKED)
                            });
                        let preserved_right = clamped_subpage_bounds(r_s, r_e, page_idx)
                            == (sub_s, sub_e)
                            && r_orig.map_or(true, |oi| {
                                self.ranges[oi]
                                    .page_hash(page_idx)
                                    .is_some_and(|h| h != PAGE_HASH_UNTRACKED)
                            });
                        if !preserved_left && !preserved_right {
                            subpages_to_hash.push((sub_s, sub_e));
                        }
                    }
                }
                intervals[best_i] = (l_s, r_e, None);
            }
            normalize_spans(&mut cap_merge_gaps);
            if include_hashes {
                let mut iv_idx = 0usize;
                for ex in &self.ranges {
                    while iv_idx < intervals.len() && intervals[iv_idx].1 < ex.end {
                        iv_idx += 1;
                    }
                    if let Some(&(iv_s, iv_e, _)) = intervals.get(iv_idx) {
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
            for ex in &self.ranges[idx..merge_end] {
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
        let longest_before = self.ranges[idx..merge_end]
            .iter()
            .map(|r| r.end - r.start)
            .max()
            .unwrap_or(0);
        note_unchecked_range(merged_start, merged_end - merged_start, [longest_before, 0]);
        let first_page = merged_start / OWNERSHIP_HASH_PAGE_BYTES;
        let last_page_excl = merged_end.div_ceil(OWNERSHIP_HASH_PAGE_BYTES);
        let page_count = usize::try_from(last_page_excl.saturating_sub(first_page))
            .unwrap_or(usize::MAX)
            .min(MAX_HASHED_PAGES_PER_RANGE);
        let mut hashes = vec![PAGE_HASH_UNTRACKED; page_count];
        for existing in &self.ranges[idx..merge_end] {
            let ex_first = existing.first_page();
            for (rel, &h) in existing.guest_page_hashes.iter().enumerate() {
                if h == PAGE_HASH_UNTRACKED {
                    continue;
                }
                let page_idx = ex_first + rel as u64;
                if let Some(dst_rel) = page_idx
                    .checked_sub(first_page)
                    .and_then(|d| usize::try_from(d).ok())
                    && dst_rel < hashes.len()
                    && clamped_subpage_bounds(existing.start, existing.end, page_idx)
                        == clamped_subpage_bounds(merged_start, merged_end, page_idx)
                {
                    hashes[dst_rel] = h;
                }
            }
        }
        for (rel, slot) in hashes.iter_mut().enumerate() {
            if *slot == PAGE_HASH_UNTRACKED {
                let page_idx = first_page + rel as u64;
                let (sub_s, sub_e) = clamped_subpage_bounds(merged_start, merged_end, page_idx);
                if sub_s < sub_e {
                    *slot = subrange_hasher(sub_s, sub_e);
                }
            }
        }
        self.ranges.splice(
            idx..merge_end,
            std::iter::once(ShadowRange {
                start: merged_start,
                end: merged_end,
                guest_page_hashes: hashes,
            }),
        );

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
            let right = self.ranges.remove(best_i + 1);
            let left = &mut self.ranges[best_i];
            let old_left_start = left.start;
            let old_left_end = left.end;
            let new_start = left.start;
            let new_end = right.end;
            note_unchecked_range(
                new_start,
                new_end - new_start,
                [old_left_end - old_left_start, right.end - right.start],
            );
            let new_first = new_start / OWNERSHIP_HASH_PAGE_BYTES;
            let new_last_excl = new_end.div_ceil(OWNERSHIP_HASH_PAGE_BYTES);
            let new_count = usize::try_from(new_last_excl.saturating_sub(new_first))
                .unwrap_or(usize::MAX)
                .min(MAX_HASHED_PAGES_PER_RANGE);
            let mut merged_hashes = vec![PAGE_HASH_UNTRACKED; new_count];
            for (rel, &h) in left.guest_page_hashes.iter().enumerate() {
                if h == PAGE_HASH_UNTRACKED {
                    continue;
                }
                let page_idx = new_first + rel as u64;
                if rel < merged_hashes.len()
                    && clamped_subpage_bounds(old_left_start, old_left_end, page_idx)
                        == clamped_subpage_bounds(new_start, new_end, page_idx)
                {
                    merged_hashes[rel] = h;
                }
            }
            let r_first = right.first_page();
            for (rel, &h) in right.guest_page_hashes.iter().enumerate() {
                if h == PAGE_HASH_UNTRACKED {
                    continue;
                }
                let page_idx = r_first + rel as u64;
                if let Some(dst_rel) = page_idx
                    .checked_sub(new_first)
                    .and_then(|d| usize::try_from(d).ok())
                    && dst_rel < merged_hashes.len()
                    && clamped_subpage_bounds(right.start, right.end, page_idx)
                        == clamped_subpage_bounds(new_start, new_end, page_idx)
                {
                    merged_hashes[dst_rel] = h;
                }
            }
            for (rel, slot) in merged_hashes.iter_mut().enumerate() {
                if *slot == PAGE_HASH_UNTRACKED {
                    let page_idx = new_first + rel as u64;
                    let (sub_s, sub_e) = clamped_subpage_bounds(new_start, new_end, page_idx);
                    if sub_s < sub_e {
                        *slot = subrange_hasher(sub_s, sub_e);
                    }
                }
            }
            left.end = new_end;
            left.guest_page_hashes = merged_hashes;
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
        let mut replacements: Vec<ShadowRange> = Vec::with_capacity(2);
        for old in &self.ranges[idx..scan_end] {
            if old.start < s {
                let left_end = s;
                let mut left_hashes = old.slice_hashes_for(old.start, left_end);
                if !left_end.is_multiple_of(OWNERSHIP_HASH_PAGE_BYTES) {
                    let boundary_page = left_end / OWNERSHIP_HASH_PAGE_BYTES;
                    let left_first = old.start / OWNERSHIP_HASH_PAGE_BYTES;
                    if let Some(rel) = boundary_page
                        .checked_sub(left_first)
                        .and_then(|d| usize::try_from(d).ok())
                        && rel < left_hashes.len()
                    {
                        let (sub_s, sub_e) =
                            clamped_subpage_bounds(old.start, left_end, boundary_page);
                        left_hashes[rel] = match boundary_hasher.as_deref_mut() {
                            Some(hasher) if sub_s < sub_e => hasher(sub_s, sub_e),
                            _ => PAGE_HASH_UNTRACKED,
                        };
                    }
                }
                replacements.push(ShadowRange {
                    start: old.start,
                    end: left_end,
                    guest_page_hashes: left_hashes,
                });
            }
            if old.end > e {
                let right_start = e;
                let mut right_hashes = old.slice_hashes_for(right_start, old.end);
                if !right_start.is_multiple_of(OWNERSHIP_HASH_PAGE_BYTES)
                    && !right_hashes.is_empty()
                {
                    let boundary_page = right_start / OWNERSHIP_HASH_PAGE_BYTES;
                    let (sub_s, sub_e) =
                        clamped_subpage_bounds(right_start, old.end, boundary_page);
                    right_hashes[0] = match boundary_hasher.as_deref_mut() {
                        Some(hasher) if sub_s < sub_e => hasher(sub_s, sub_e),
                        _ => PAGE_HASH_UNTRACKED,
                    };
                }
                replacements.push(ShadowRange {
                    start: right_start,
                    end: old.end,
                    guest_page_hashes: right_hashes,
                });
            }
        }
        self.ranges.splice(idx..scan_end, replacements);
        self.invalidation_seq = self.invalidation_seq.wrapping_add(1);
        true
    }

    /// Snapshot `(sub_start, sub_end, stored_hash)` for every tracked clamped sub-page across all
    /// active `Shadow` ranges so callers can re-hash guest RAM strictly outside the ownership lock
    /// (`#1070`).
    #[must_use]
    pub fn snapshot_tracked_subpages(&self) -> Vec<(u64, u64, u64)> {
        let mut subpages = Vec::new();
        for r in &self.ranges {
            let first = r.first_page();
            for (rel, &h) in r.guest_page_hashes.iter().enumerate() {
                if h != PAGE_HASH_UNTRACKED {
                    let page_idx = first + rel as u64;
                    let (sub_start, sub_end) = clamped_subpage_bounds(r.start, r.end, page_idx);
                    if sub_start < sub_end {
                        subpages.push((sub_start, sub_end, h));
                    }
                }
            }
        }
        subpages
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
            let page_idx = s / OWNERSHIP_HASH_PAGE_BYTES;
            let idx = self.ranges.partition_point(|r| r.end <= s);
            let still_matches = self.ranges[idx..]
                .iter()
                .take_while(|r| r.start < e)
                .any(|r| {
                    r.start <= s
                        && r.end >= e
                        && clamped_subpage_bounds(r.start, r.end, page_idx) == (s, e)
                        && r.page_hash(page_idx) == Some(expected_old)
                });
            if !still_matches {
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
mod tests {
    use super::*;

    #[test]
    fn a_range_is_named_when_it_first_outgrows_the_hashed_pages() {
        let checked = MAX_HASHED_PAGES_PER_RANGE as u64 * OWNERSHIP_HASH_PAGE_BYTES;
        assert!(unchecked_range_line(0, checked, [0, 0]).is_none());
        assert_eq!(
            unchecked_range_line(4096, checked + 1, [checked, 0]).as_deref(),
            Some(
                "[nyxia-rt-validate] shadow_range_over_hashed_pages slab_offset=4096 bytes=268435457 hashed_bytes=268435456"
            )
        );
        // Growth of a range that was already over is not said again.
        assert!(unchecked_range_line(0, checked * 2, [checked + 1, 0]).is_none());
        assert!(unchecked_range_line(0, checked * 2, [1, checked + 1]).is_none());
    }
}
