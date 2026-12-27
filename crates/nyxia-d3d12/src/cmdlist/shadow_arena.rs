//! Device-scoped retained GPU-only shadow arena cache for diagnostic execution of
//! `#715`-guarded mutating compute dispatches targeting coarse host-imported UMA slabs (`#1015`,
//! `#1046`, `#1066`).
//!
//! # Range-Level CPU/GPU Ownership Contract (`#1066`)
//!
//! - Shadow chunk buffers (`MemoryClass::Device`) are allocated lazily on first promotion with an
//!   empty [`SlabOwnershipMap`] (`100%` [`RangeOwner::Guest`]) — no synchronous full-slab initial
//!   copy submission and no blocking fence wait.
//! - GPU writes promote only their target `[start, end)` range to [`RangeOwner::Shadow`] via
//!   [`ShadowArenaOwner::promote_range_to_shadow`]:
//!   - [`PromoteMode::ReadModifyWrite`] copies only unpromoted `Guest` gaps in-band (`guest slab ->
//!     shadow chunks`) with a transfer-to-shader visibility barrier before promoting.
//!   - [`PromoteMode::FullOverwrite`] skips pre-copy (`CopyBuffer` dst, full `ClearUAV`).
//! - **Shadow writes are NEVER copied back to live guest CPU memory.**
//! - Explicit API CPU writes (`Unmap`, `GuestVaSync` / `ShadowBacking` upload flushes,
//!   `write_readback_bytes`, deferred `PendingGuestUmaCopy`) call
//!   [`ShadowArenaOwner::invalidate_cpu_range`] / [`ShadowArenaOwner::invalidate_cpu_va_range`],
//!   transitioning `[start, end)` back to [`RangeOwner::Guest`] and bumping `generation`.
//! - Coherent zero-copy UMA CPU writes are detected at submit / pre-dispatch VA-table sync via
//!   4 KiB guest-RAM page hashing over active `shadow_ranges` only
//!   ([`ShadowArenaOwner::reconcile_coherent_cpu_writes`]), splitting only modified 4 KiB pages
//!   back to [`RangeOwner::Guest`].
//! - Eviction (automatically triggered on [`BufferAddressRegistry::remove_by_id`]), replacement,
//!   and device drop retire shadow chunk buffers strictly through the shared
//!   [`DeferredBufferReaper`] timeline (never destroying live GPU buffers synchronously).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock, Weak};
use std::time::Duration;

use gantry_host_api::command::{Barrier, BufferCopy, BufferRange, CommandListKind};
use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use gantry_host_api::{BufferId, CommandListId, GpuError, GpuResult, HostGpu};

use super::uma::{BufferAddressRegistry, ShadowEvictTarget};
use crate::exports::{GuestMemoryPinner, VirtualAllocationQueryCallback};
use crate::resource::{DeferredBufferReaper, DeviceTimeline, is_committed_readable_guest_range};

/// Hard cap on distinct admitted mutating shadow subranges retained for follow-up validation
/// (`#1016`).
pub const MAX_RECORDED_MUTATING_SHADOW_SUBRANGES: usize = 16;

/// Maximum byte length recorded per admitted mutating shadow subrange (`#1016`).
pub const MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES: u64 = 65_536;

/// Retained constant for API compatibility (`#1046`, `#1066`). Lazy shadow allocation performs no
/// synchronous initial-fill fence wait.
pub const DEFAULT_SHADOW_INITIAL_FILL_TIMEOUT: Duration = Duration::from_secs(5);

/// Page granularity (4 KiB) used for coherent zero-copy UMA CPU-write hash tracking (`#1066`).
pub const OWNERSHIP_HASH_PAGE_BYTES: u64 = 4096;

/// Defensive cap on coalesced [`ShadowRange`] entries retained per [`SlabOwnershipMap`] (`#1066`).
///
/// If ever exceeded, the two adjacent ranges with the smallest gap are merged so tracking memory
/// stays O(1) bounded.
pub const MAX_OWNERSHIP_RANGES: usize = 4096;

/// Defensive cap on tracked 4 KiB guest-RAM page hashes stored per single [`ShadowRange`]
/// (256 MiB per range) so unclamped giant promotions stay bounded in CPU time and memory.
pub const MAX_HASHED_PAGES_PER_RANGE: usize = 65_536;

/// Compatibility alias for [`MAX_OWNERSHIP_RANGES`].
pub const MAX_WRITTEN_INTERVALS: usize = MAX_OWNERSHIP_RANGES;

/// Retained compatibility constant (`#1062`, `#1064`; superseded by [`SlabOwnershipMap`] in `#1066`).
pub const MAX_WRITTEN_ANCHORS: usize = 4096;

/// Sentinel hash stored when a 4 KiB guest page was unreadable, uncommitted, or had no guest
/// virtual-allocation query wired at promotion time (`0` is never produced by [`hash_page_bytes`]).
pub(crate) const PAGE_HASH_UNTRACKED: u64 = 0;

/// Fast, dependency-free 64-bit hash over a 4 KiB guest-RAM page (never returns `0`).
#[inline]
pub(crate) fn hash_page_bytes(bytes: &[u8]) -> u64 {
    const PRIME1: u64 = 0x9E37_79B1_85EB_CA87;
    const PRIME2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const PRIME3: u64 = 0x1656_67B1_9E37_79F9;
    let mut h: u64 = 0xCBF2_9CE4_8422_2325 ^ (bytes.len() as u64).wrapping_mul(PRIME1);
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        h ^= word.wrapping_mul(PRIME2);
        h = h.rotate_left(27).wrapping_mul(PRIME1).wrapping_add(PRIME3);
    }
    for &b in chunks.remainder() {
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
    /// Copy any unpromoted `Guest` gaps in-band (`guest slab -> shadow chunks`) with a
    /// transfer-to-shader barrier before updating ownership.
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
fn normalize_spans(spans: &mut Vec<(u64, u64)>) {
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
fn subtract_sorted_spans(needed: &mut Vec<(u64, u64)>, covered: &[(u64, u64)]) -> Vec<(u64, u64)> {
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
fn merge_into_sorted_spans(covered: &mut Vec<(u64, u64)>, added: &[(u64, u64)]) {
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
            // Simulate the exact closest-adjacent-pair cap merges performed by `promote`.
            // Third tuple element records `Some(orig_idx)` if unmodified from `self.ranges`,
            // or `None` if newly created/merged during this promotion.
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
        // Reconcile any pre-existing tracked boundary sub-pages whose clamped bounds would change
        // (either by coalescing with `[s, e)` or by `max_ranges` cap-merge) BEFORE coalescing or
        // re-baselining hashes so coherent CPU writes to pre-existing `Shadow` bytes are
        // invalidated back to `RangeOwner::Guest` instead of being laundered into a wider hash
        // (`#1070`).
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
        // First range with `r.end >= s` (adjacent `r.end == s` coalesces).
        let idx = self.ranges.partition_point(|r| r.end < s);
        let mut merged_start = s;
        let mut merged_end = e;
        let mut merge_end = idx;
        while merge_end < self.ranges.len() && self.ranges[merge_end].start <= merged_end {
            merged_start = merged_start.min(self.ranges[merge_end].start);
            merged_end = merged_end.max(self.ranges[merge_end].end);
            merge_end += 1;
        }

        let first_page = merged_start / OWNERSHIP_HASH_PAGE_BYTES;
        let last_page_excl = merged_end.div_ceil(OWNERSHIP_HASH_PAGE_BYTES);
        let page_count = usize::try_from(last_page_excl.saturating_sub(first_page))
            .unwrap_or(usize::MAX)
            .min(MAX_HASHED_PAGES_PER_RANGE);
        let mut hashes = vec![PAGE_HASH_UNTRACKED; page_count];
        // Preserve existing page hashes ONLY when the clamped `[sub_start, sub_end)` on that page
        // is identical after merging; any boundary page whose clamped span grew will be re-hashed.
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
        // Populate hashes for newly promoted pages and resized boundary pages.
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

        // Enforce `self.max_ranges` by merging the closest adjacent pair (matching
        // `plan_promote` / `plan_cap_merge_gaps` selection order deterministically).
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
            // Confirm a range still owns the exact clamped sub-range `[s, e)` with `expected_old`
            // on `page_idx`.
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

/// Hard cap on recent RT compute dispatches and shadow-redirected copy plans retained for
/// one-shot `DeviceLost` diagnostics (`#1064`).
pub(crate) const SHADOW_DIAG_RING_CAP: usize = 8;

/// Privacy-safe POD summary of one recent RT/shadow compute dispatch retained in the bounded
/// `DeviceLost` diagnostic ring (`#1064`). Only populated when `ShadowArena` mode is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShadowRtDispatchDiagEntry {
    /// Leading 8 bytes of the compute PSO BLAKE3 digest (formatted as 16 lowercase hex chars).
    pub(crate) pso_hash_prefix: [u8; 8],
    /// Static pass classification (`"rt_va_builder"`, `"rt_bvh_traversal"`, or `"shadow_psb"`).
    pub(crate) kind: &'static str,
    /// Recorded dispatch grid `[gx, gy, gz]`.
    pub(crate) grid: [u32; 3],
    /// Count of live shadowed slabs in `ShadowArenaOwner` at dispatch time.
    pub(crate) shadow_slabs: u32,
}

/// Privacy-safe POD summary of one recent shadow-redirected `CopyBuffer` plan retained in the
/// bounded `DeviceLost` diagnostic ring (`#1064`). Only populated when `ShadowArena` mode is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShadowCopyPlanDiagEntry {
    pub(crate) src_off: u64,
    pub(crate) dst_off: u64,
    pub(crate) len: u64,
    pub(crate) src_shadowed: bool,
    pub(crate) src_guest_fallback: bool,
    pub(crate) dst_shadowed: bool,
    pub(crate) sub_copies: u32,
}

/// Plain-data snapshot of the bounded `DeviceLost` shadow diagnostic ring (`#1064`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ShadowDiagRingSnapshot {
    pub(crate) rt_dispatches: Vec<ShadowRtDispatchDiagEntry>,
    pub(crate) shadow_copies: Vec<ShadowCopyPlanDiagEntry>,
}

#[derive(Default)]
struct ShadowDiagRing {
    rt_dispatches: VecDeque<ShadowRtDispatchDiagEntry>,
    shadow_copies: VecDeque<ShadowCopyPlanDiagEntry>,
}

static SHADOW_DIAG_RING: OnceLock<Mutex<ShadowDiagRing>> = OnceLock::new();
static SHADOW_DIAG_RING_TOUCHED: AtomicBool = AtomicBool::new(false);

/// Lock-free check returning `true` when at least one RT dispatch or shadow copy plan has been
/// recorded in the `ShadowArena` `DeviceLost` diagnostic ring (`#1064`).
#[inline]
pub(crate) fn has_shadow_diag_ring_entries() -> bool {
    SHADOW_DIAG_RING_TOUCHED.load(Ordering::Acquire)
}

fn shadow_diag_ring() -> &'static Mutex<ShadowDiagRing> {
    SHADOW_DIAG_RING.get_or_init(|| {
        Mutex::new(ShadowDiagRing {
            rt_dispatches: VecDeque::with_capacity(SHADOW_DIAG_RING_CAP),
            shadow_copies: VecDeque::with_capacity(SHADOW_DIAG_RING_CAP),
        })
    })
}

/// Record one recent RT/shadow compute dispatch in the bounded `DeviceLost` diagnostic ring
/// (`#1064`). Callers must invoke this strictly when `ShadowArena` mode is active.
pub(crate) fn record_shadow_rt_dispatch_diag(
    shader_digest: Option<[u8; 32]>,
    kind: &'static str,
    grid: [u32; 3],
    shadow_slabs: usize,
) {
    let mut pso_hash_prefix = [0u8; 8];
    if let Some(digest) = shader_digest {
        pso_hash_prefix.copy_from_slice(&digest[..8]);
    }
    let entry = ShadowRtDispatchDiagEntry {
        pso_hash_prefix,
        kind,
        grid,
        shadow_slabs: u32::try_from(shadow_slabs).unwrap_or(u32::MAX),
    };
    let mut ring = shadow_diag_ring().lock().unwrap_or_else(|p| p.into_inner());
    if ring.rt_dispatches.len() >= SHADOW_DIAG_RING_CAP {
        ring.rt_dispatches.pop_front();
    }
    ring.rt_dispatches.push_back(entry);
    SHADOW_DIAG_RING_TOUCHED.store(true, Ordering::Release);
}

/// Record one shadow-redirected `CopyBuffer` plan in the bounded `DeviceLost` diagnostic ring
/// (`#1064`). Invoked strictly from `emit_shadow_aware_buffer_copy` when `ShadowArena` mode is
/// active and the copy redirected `src` and/or `dst`.
pub(crate) fn record_shadow_copy_plan_diag(entry: ShadowCopyPlanDiagEntry) {
    let mut ring = shadow_diag_ring().lock().unwrap_or_else(|p| p.into_inner());
    if ring.shadow_copies.len() >= SHADOW_DIAG_RING_CAP {
        ring.shadow_copies.pop_front();
    }
    ring.shadow_copies.push_back(entry);
    SHADOW_DIAG_RING_TOUCHED.store(true, Ordering::Release);
}

/// Snapshot the bounded `DeviceLost` shadow diagnostic ring without allocating if never touched.
#[must_use]
pub(crate) fn snapshot_shadow_diag_ring() -> ShadowDiagRingSnapshot {
    let Some(cell) = SHADOW_DIAG_RING.get() else {
        return ShadowDiagRingSnapshot::default();
    };
    let ring = cell.lock().unwrap_or_else(|p| p.into_inner());
    ShadowDiagRingSnapshot {
        rt_dispatches: ring.rt_dispatches.iter().copied().collect(),
        shadow_copies: ring.shadow_copies.iter().copied().collect(),
    }
}

#[cfg(test)]
pub(crate) fn clear_shadow_diag_ring_for_test() {
    SHADOW_DIAG_RING_TOUCHED.store(false, Ordering::Release);
    if let Some(cell) = SHADOW_DIAG_RING.get() {
        let mut ring = cell.lock().unwrap_or_else(|p| p.into_inner());
        ring.rt_dispatches.clear();
        ring.shadow_copies.clear();
    }
}

/// One GPU-only (`MemoryClass::Device`) chunk backing part or all of a shadowed UMA slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadowChunk {
    /// Byte offset of this chunk relative to the start of the guest slab.
    pub offset: u64,
    /// Byte length of this chunk (`1..=host.features().max_buffer_bytes`).
    pub size: u64,
    /// GPU-only host buffer backing this chunk.
    pub buffer_id: BufferId,
    /// Verified non-zero host `VkDeviceAddress` for `buffer_id`.
    pub shadow_bda: u64,
}

/// Retained device-scoped shadow entry for one host-imported UMA slab `BufferId`.
#[derive(Debug)]
pub struct ShadowArenaEntry {
    /// Monotonic identifier unique to this created/refreshed shadow generation.
    pub entry_id: u64,
    /// Backing guest slab host `BufferId`.
    pub slab_id: BufferId,
    /// Guest virtual base address of the slab at creation time.
    pub guest_base: u64,
    /// Registered slab byte size at creation time.
    pub slab_size: u64,
    /// `BufferAddressRegistry` entry sequence number (`RawBackingEntry::seq`) at creation time.
    pub slab_generation: u64,
    /// Verified non-zero host `VkDeviceAddress` of `slab_id` at creation time.
    pub slab_host_bda: u64,
    /// Contiguous GPU-only shadow chunks covering `[0 .. total_bytes)` of the slab.
    pub chunks: Vec<ShadowChunk>,
    /// Total shadowed byte length (`sum(chunk.size)`).
    pub total_bytes: u64,
    /// Authoritative range-level CPU/GPU ownership map over `[0, total_bytes)` (`#1066`).
    /// Starts 100% [`RangeOwner::Guest`] (empty `shadow_ranges`) on lazy creation or refresh.
    ownership: Mutex<SlabOwnershipMap>,
}

/// Error returned when resolving a root descriptor against [`ShadowArenaOwner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowResolveError {
    /// No active shadow exists for the referenced `BufferId`.
    NotShadowed,
    /// The descriptor address lies outside the shadowed slab's host BDA range.
    InvalidOffset,
    /// The descriptor's `(offset, size)` crosses a shadow chunk boundary and cannot be expressed
    /// as a single rooted `BufferView`.
    CrossesChunkBoundary,
}

impl ShadowArenaEntry {
    /// Resolve a slab-relative `(offset, size)` range to `(shadow_bda, size, chunk_buffer_id)`.
    ///
    /// Fails closed with [`ShadowResolveError::CrossesChunkBoundary`] when `[offset, offset + size)`
    /// spans more than one shadow chunk.
    pub fn resolve_range(
        &self,
        offset: u64,
        size: u64,
    ) -> Result<(u64, u64, BufferId), ShadowResolveError> {
        let Some(chunk) = self.chunks.iter().find(|c| {
            offset >= c.offset && c.offset.checked_add(c.size).is_some_and(|end| offset < end)
        }) else {
            return Err(ShadowResolveError::InvalidOffset);
        };
        let off_in_chunk = offset - chunk.offset;
        let chunk_rem = chunk.size - off_in_chunk;
        if size > chunk_rem {
            return Err(ShadowResolveError::CrossesChunkBoundary);
        }
        let Some(bda) = chunk.shadow_bda.checked_add(off_in_chunk) else {
            return Err(ShadowResolveError::InvalidOffset);
        };
        Ok((bda, size, chunk.buffer_id))
    }

    /// Resolve a slab-relative `(offset, size)` range to `(chunk_buffer_id, offset_in_chunk, shadow_bda)`.
    ///
    /// Fails closed with [`ShadowResolveError::CrossesChunkBoundary`] when `[offset, offset + size)`
    /// spans more than one shadow chunk.
    pub fn resolve_chunk_range(
        &self,
        offset: u64,
        size: u64,
    ) -> Result<(BufferId, u64, u64), ShadowResolveError> {
        let Some(chunk) = self.chunks.iter().find(|c| {
            offset >= c.offset && c.offset.checked_add(c.size).is_some_and(|end| offset < end)
        }) else {
            return Err(ShadowResolveError::InvalidOffset);
        };
        let off_in_chunk = offset - chunk.offset;
        let chunk_rem = chunk.size - off_in_chunk;
        if size > chunk_rem {
            return Err(ShadowResolveError::CrossesChunkBoundary);
        }
        let Some(bda) = chunk.shadow_bda.checked_add(off_in_chunk) else {
            return Err(ShadowResolveError::InvalidOffset);
        };
        Ok((chunk.buffer_id, off_in_chunk, bda))
    }

    /// Resolve a slab host BDA `(orig_host_addr, size)` to `(shadow_bda, size, chunk_buffer_id)`.
    pub fn resolve_host_addr(
        &self,
        orig_host_addr: u64,
        size: u64,
    ) -> Result<(u64, u64, BufferId), ShadowResolveError> {
        let Some(offset) = orig_host_addr.checked_sub(self.slab_host_bda) else {
            return Err(ShadowResolveError::InvalidOffset);
        };
        self.resolve_range(offset, size)
    }

    /// Compute the remaining bytes inside the shadow chunk containing `offset`, or `0` if out of
    /// range.
    #[must_use]
    pub fn chunk_remaining(&self, offset: u64) -> u64 {
        let Some(chunk) = self.chunks.iter().find(|c| {
            offset >= c.offset && c.offset.checked_add(c.size).is_some_and(|end| offset < end)
        }) else {
            return 0;
        };
        chunk.size.saturating_sub(offset - chunk.offset)
    }

    /// Export a range-partitioned VA-table override descriptor for this shadowed slab (`#1066`).
    #[must_use]
    pub fn to_va_override(&self) -> ShadowVaOverride {
        let shadow_ranges = {
            let map = self.ownership.lock().unwrap_or_else(|p| p.into_inner());
            map.ranges().iter().map(|r| (r.start, r.end)).collect()
        };
        ShadowVaOverride {
            guest_base: self.guest_base,
            slab_size: self.slab_size,
            slab_generation: self.slab_generation,
            slab_host_bda: self.slab_host_bda,
            chunks: self
                .chunks
                .iter()
                .map(|c| (c.offset, c.size, c.shadow_bda))
                .collect(),
            shadow_ranges,
        }
    }

    /// Classify `[start, end)` against this slab's [`SlabOwnershipMap`].
    #[must_use]
    pub fn classify_range(&self, start: u64, end: u64) -> RangeClassification {
        self.ownership
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .classify(start, end)
    }

    /// Return the sorted, disjoint `Guest`-owned gaps in `[start, end)`.
    #[must_use]
    pub fn guest_gaps(&self, start: u64, end: u64) -> Vec<(u64, u64)> {
        self.ownership
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .guest_gaps(start, end)
    }

    /// Return the sorted, disjoint sub-intervals of `[start, end)` owned by `Shadow`.
    #[must_use]
    pub fn overlapping_shadow_ranges(&self, start: u64, end: u64) -> Vec<(u64, u64)> {
        self.ownership
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .overlapping_shadow_ranges(start, end)
    }

    /// Partition `[start, end)` (clamped to `[0, total_bytes]`) into contiguous ascending
    /// `(sub_start, sub_end, owner)` spans according to this slab's [`SlabOwnershipMap`].
    #[must_use]
    pub fn partition_range(&self, start: u64, end: u64) -> Vec<(u64, u64, RangeOwner)> {
        self.ownership
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .partition_range(start, end)
    }

    /// Compatibility helper returning [`Self::overlapping_shadow_ranges`].
    #[must_use]
    pub fn overlapping_written_intervals(&self, start: u64, end: u64) -> Vec<(u64, u64)> {
        self.overlapping_shadow_ranges(start, end)
    }

    /// Record `[slab_offset, slab_offset + len)` as `Shadow`-owned without emitting a GPU copy
    /// (test-only metadata helper; runtime paths MUST use
    /// [`ShadowArenaOwner::promote_range_to_shadow`] so any unpromoted or cap-merged gaps are
    /// copied `guest -> shadow` in-band before transitioning ownership).
    #[cfg(test)]
    pub fn record_written_range(&self, slab_offset: u64, len: u64) -> bool {
        if len == 0 || self.total_bytes == 0 {
            return false;
        }
        let end = slab_offset.saturating_add(len);
        self.ownership
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .promote(slab_offset, end, &mut |_, _| PAGE_HASH_UNTRACKED)
    }

    /// Override this entry's [`SlabOwnershipMap`] cap in unit tests so cap-merge gap-promotion
    /// paths can be exercised deterministically at small range counts (`#1070`).
    #[cfg(test)]
    pub(crate) fn set_max_ownership_ranges_for_test(&self, max_ranges: usize) {
        self.ownership
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .set_max_ranges_for_test(max_ranges);
    }

    /// Snapshot all currently `Shadow`-owned intervals `(start, end)` on this shadow entry.
    #[must_use]
    pub fn shadow_ranges_snapshot(&self) -> Vec<(u64, u64)> {
        self.ownership
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .ranges()
            .iter()
            .map(|r| (r.start, r.end))
            .collect()
    }

    /// Compatibility test snapshot returning [`Self::shadow_ranges_snapshot`].
    #[cfg(test)]
    #[must_use]
    pub fn written_intervals_snapshot(&self) -> Vec<(u64, u64)> {
        self.shadow_ranges_snapshot()
    }
}

/// Immutable per-slab override passed into `build_va_table_snapshot_with_overrides` so every
/// VA-translated reader/writer (including software BVH traversal) resolves `Owner::Guest` ranges
/// to live guest slab BDA (`VA_ENTRY_FLAG_WRITE_PROTECTED`) and `Owner::Shadow` ranges to writable
/// GPU-only shadow chunk BDA(s) (`#1066`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShadowVaOverride {
    /// Expected `RawBackingEntry::base`.
    pub guest_base: u64,
    /// Expected `RawBackingEntry::size`.
    pub slab_size: u64,
    /// Expected `RawBackingEntry::seq`.
    pub slab_generation: u64,
    /// Verified non-zero host BDA of the underlying live guest slab buffer.
    pub slab_host_bda: u64,
    /// Ordered shadow chunk tuples `(slab_offset, chunk_size, shadow_bda)`.
    pub chunks: Vec<(u64, u64, u64)>,
    /// Sorted, disjoint, coalesced slab-relative half-open `Shadow`-owned byte intervals
    /// `(start, end)`. Every byte outside `shadow_ranges` is `Owner::Guest`.
    pub shadow_ranges: Vec<(u64, u64)>,
}

/// Bounded record of an admitted mutating shadow root-descriptor subrange exposed for `#1016`'s
/// BVH validator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MutatingShadowSubrange {
    /// Backing guest slab `BufferId`.
    pub slab_id: BufferId,
    /// Monotonic [`ShadowArenaEntry::entry_id`] identifying the exact live shadow generation from
    /// which `chunk_buffer_id` was resolved (`#1046`).
    pub entry_id: u64,
    /// GPU-only shadow chunk `BufferId` holding `slab_offset`.
    pub chunk_buffer_id: BufferId,
    /// Exact byte offset of the bound UAV/root descriptor inside the slab.
    pub slab_offset: u64,
    /// Exact byte offset inside `chunk_buffer_id`.
    pub chunk_offset: u64,
    /// Bounded span starting at `slab_offset` (`<= MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES`).
    pub len: u64,
    /// Bound descriptor's clamped extent inside the shadowed slab starting at `slab_offset`
    /// (`bound_size.min(entry.slab_size.min(entry.total_bytes).saturating_sub(slab_offset))`,
    /// always `>= len`), allowing `#1043`/`#1044`'s BVH validator to distinguish sampled-window
    /// truncation from pointers extending past the bound descriptor's clamped extent.
    pub allocation_len: u64,
}

/// Insert `sub` into a bounded [`MutatingShadowSubrange`] list deduplicated by canonical identity
/// `(slab_id, entry_id, slab_offset, len)`.
///
/// When an entry with the same canonical key already exists, updates its `allocation_len` in place
/// to the maximum observed clamped bound extent so multiple dispatches or command lists in one
/// batch never double-count the same byte slice (`#1046`).
pub(crate) fn push_or_merge_mutating_subrange(
    list: &mut Vec<MutatingShadowSubrange>,
    sub: MutatingShadowSubrange,
) {
    if let Some(existing) = list.iter_mut().find(|r| {
        r.slab_id == sub.slab_id
            && r.entry_id == sub.entry_id
            && r.slab_offset == sub.slab_offset
            && r.len == sub.len
    }) {
        existing.allocation_len = existing.allocation_len.max(sub.allocation_len);
        return;
    }
    if list.len() < MAX_RECORDED_MUTATING_SHADOW_SUBRANGES {
        list.push(sub);
    }
}

/// Outcome returned by [`ShadowArenaOwner::ensure_shadow`].
#[derive(Clone, Debug)]
pub struct ShadowArenaEnsureOutcome {
    /// `true` when new shadow chunk buffer(s) were allocated, filled, and published.
    pub created_new: bool,
    /// `true` when an existing shadow entry for the same `BufferId` was replaced in place because
    /// its `(guest_base, slab_size, slab_generation)` changed.
    pub refreshed: bool,
    /// Live retained shadow entry.
    pub entry: Arc<ShadowArenaEntry>,
}

/// Result of comparing pre- and post-dispatch bytes across a synthetic bounded buffer with
/// test-defined guard/canary margins outside `[intended_start .. intended_end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyntheticCanaryCheck {
    /// Number of bytes mutated strictly outside `[intended_start .. intended_end)`.
    pub overshoot_bytes: usize,
    /// Byte offset of the first detected out-of-span mutation, if any.
    pub first_overshoot_offset: Option<usize>,
}

/// Verify a synthetic bounded buffer where `[intended_start .. intended_end)` is the known
/// intended write span and every byte outside that range acts as a canary/guard margin.
///
/// Increments `diag_shadow_overshoot_writes` strictly when out-of-span mutations are detected.
/// Never invoke this on live multi-suballocation UMA arenas (where a bound descriptor's size is
/// the slab remainder and writes outside a single suballocation are legitimate).
#[must_use]
pub fn verify_synthetic_canary_span(
    pre: &[u8],
    post: &[u8],
    intended_start: usize,
    intended_end: usize,
) -> SyntheticCanaryCheck {
    let min_len = pre.len().min(post.len());
    let s = intended_start.min(min_len);
    let e = intended_end.min(min_len).max(s);
    let mut overshoot_bytes = 0usize;
    let mut first_overshoot_offset: Option<usize> = None;
    for i in (0..s).chain(e..min_len) {
        if pre[i] != post[i] {
            if first_overshoot_offset.is_none() {
                first_overshoot_offset = Some(i);
            }
            overshoot_bytes += 1;
        }
    }
    if pre.len() != post.len() {
        let extra = pre.len().abs_diff(post.len());
        if first_overshoot_offset.is_none() {
            first_overshoot_offset = Some(min_len);
        }
        overshoot_bytes = overshoot_bytes.saturating_add(extra);
    }
    if overshoot_bytes > 0 {
        crate::trace::record_diag_shadow_overshoot_write();
    }
    SyntheticCanaryCheck {
        overshoot_bytes,
        first_overshoot_offset,
    }
}

#[derive(Default)]
struct ShadowArenaState {
    entries: HashMap<BufferId, Arc<ShadowArenaEntry>>,
    mutating_subranges: Vec<MutatingShadowSubrange>,
    retired_for_drop: bool,
}

/// Lightweight POD query slice registered weakly in [`ACTIVE_SHADOW_ARENAS`] so Windows VEH
/// handlers can inspect shadowed guest VA membership strictly via `try_lock` / `try_read` without
/// ever blocking or retaining strong handles to `HostGpu`, `BufferAddressRegistry`, or
/// `DeferredBufferReaper` (`#1046`, `#1050`).
struct ShadowArenaQueryState {
    /// Lock-free fast-path indicator (`false` while no shadow entries exist).
    has_shadows: AtomicBool,
    /// Lock-free count of live shadowed slab entries (for lightweight diagnostics, `#1064`).
    live_slab_count: AtomicUsize,
    state: Mutex<ShadowArenaState>,
    /// Weak handle to the device's [`BufferAddressRegistry`] for non-blocking `sparse_aliases`
    /// resolution in [`try_query_shadowed_guest_va`]. Guaranteed strongly held by
    /// `ShadowArenaCore` while registered in [`ACTIVE_SHADOW_ARENAS`] because
    /// [`ShadowArenaOwner::drop`] unregisters under the write lock before dropping `core`.
    buffer_addrs: Weak<BufferAddressRegistry>,
}

impl ShadowArenaQueryState {
    fn new(buffer_addrs: Weak<BufferAddressRegistry>) -> Self {
        Self {
            has_shadows: AtomicBool::new(false),
            live_slab_count: AtomicUsize::new(0),
            state: Mutex::new(ShadowArenaState::default()),
            buffer_addrs,
        }
    }
}

#[inline]
fn entry_contains_va(entry: &ShadowArenaEntry, va: u64) -> bool {
    entry.guest_base != 0
        && va >= entry.guest_base
        && entry
            .guest_base
            .checked_add(entry.slab_size)
            .is_some_and(|end| va < end)
}

static ACTIVE_SHADOW_ARENAS: OnceLock<RwLock<Vec<Weak<ShadowArenaQueryState>>>> = OnceLock::new();

fn active_shadow_arenas() -> &'static RwLock<Vec<Weak<ShadowArenaQueryState>>> {
    ACTIVE_SHADOW_ARENAS.get_or_init(|| RwLock::new(Vec::new()))
}

fn register_active_shadow_arena(query: &Arc<ShadowArenaQueryState>) {
    let mut guard = active_shadow_arenas()
        .write()
        .unwrap_or_else(|p| p.into_inner());
    guard.retain(|w| w.strong_count() > 0);
    let weak = Arc::downgrade(query);
    if !guard.iter().any(|w| Weak::ptr_eq(w, &weak)) {
        guard.push(weak);
    }
}

fn unregister_active_shadow_arena(query: &Arc<ShadowArenaQueryState>) {
    let Some(registry) = ACTIVE_SHADOW_ARENAS.get() else {
        return;
    };
    let mut guard = registry.write().unwrap_or_else(|p| p.into_inner());
    let weak = Arc::downgrade(query);
    guard.retain(|w| w.strong_count() > 0 && !Weak::ptr_eq(w, &weak));
}

/// Non-blocking query returning whether `va` (either directly or via an active
/// `UpdatePageMappingsX` sparse alias resolved through [`BufferAddressRegistry::try_translate_lookup_va`])
/// falls within `[entry.guest_base, entry.guest_base + entry.slab_size)` of any currently live
/// shadow arena entry across active devices (`#1046`, `#1050`).
///
/// Safe to invoke from a Windows VEH handler: uses strictly `try_read()` / `try_lock()` and
/// returns `None` if any lock is contended rather than blocking.
#[must_use]
pub fn try_query_shadowed_guest_va(va: u64) -> Option<bool> {
    if va == 0 {
        return Some(false);
    }
    let Some(registry) = ACTIVE_SHADOW_ARENAS.get() else {
        return Some(false);
    };
    let Ok(guard) = registry.try_read() else {
        return None;
    };
    let mut saw_contended = false;
    for weak in guard.iter() {
        let Some(query) = weak.upgrade() else {
            continue;
        };
        if !query.has_shadows.load(Ordering::Acquire) {
            continue;
        }
        let Ok(state) = query.state.try_lock() else {
            saw_contended = true;
            continue;
        };
        if state
            .entries
            .values()
            .any(|entry| entry_contains_va(entry, va))
        {
            return Some(true);
        }
        if let Some(buffer_addrs) = query.buffer_addrs.upgrade() {
            match buffer_addrs.try_translate_lookup_va(va) {
                Some(Some(backing_va)) => {
                    if state
                        .entries
                        .values()
                        .any(|entry| entry_contains_va(entry, backing_va))
                    {
                        return Some(true);
                    }
                }
                Some(None) => {}
                None => {
                    saw_contended = true;
                }
            }
        }
    }
    if saw_contended { None } else { Some(false) }
}

struct SlabInFlightState {
    done: bool,
    result: Option<Result<(), GpuError>>,
}

struct SlabInFlight {
    state: Mutex<SlabInFlightState>,
    cv: Condvar,
}

/// Snapshot of internal `#1066` range-ownership telemetry counters on [`ShadowArenaOwner`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowOwnershipTelemetry {
    /// Total range promotions (`Guest -> Shadow`) that changed ownership.
    pub promotions: u64,
    /// Total in-band `ReadModifyWrite` gap copy spans emitted (`guest slab -> shadow chunks`).
    pub gap_copies: u64,
    /// Total explicit API CPU-write invalidations (`Shadow -> Guest`) that changed ownership.
    pub cpu_invalidations: u64,
    /// Total 4 KiB pages invalidated via coherent zero-copy guest-RAM hash reconciliation.
    pub coherent_page_invalidations: u64,
}

/// Result of resolving a GPU buffer read against [`ShadowArenaOwner`] (`#1066`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedShadowBuffer {
    /// Host `BufferId` to read from (live guest slab or GPU-only shadow chunk).
    pub buffer_id: BufferId,
    /// Byte offset inside `buffer_id`.
    pub offset: u64,
    /// Host `VkDeviceAddress` at `(buffer_id, offset)`.
    pub bda: u64,
    /// `true` when routed to a GPU-only shadow chunk; `false` when routed to live guest slab.
    pub is_shadow: bool,
}

struct ShadowArenaCore {
    host: Arc<dyn HostGpu>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    deferred_buffer_reaper: Arc<DeferredBufferReaper>,
    device_timeline: OnceLock<Arc<DeviceTimeline>>,
    virtual_allocation_query: OnceLock<VirtualAllocationQueryCallback>,
    memory_pinner: OnceLock<Arc<dyn GuestMemoryPinner>>,
    /// Monotonic generation bumped on every shadow creation, replacement, eviction, promotion,
    /// invalidation, or teardown.
    generation: AtomicU64,
    /// Monotonic unique ID assigned to each newly created/refreshed [`ShadowArenaEntry`].
    next_entry_id: AtomicU64,
    /// Retained timeout setting (kept for API compatibility; lazy allocation does not wait).
    initial_fill_timeout_ns: AtomicU64,
    /// Monotonic epoch bumped on submission, fence completion, explicit unmap, or promotion so
    /// [`ShadowArenaOwner::reconcile_coherent_cpu_writes`] deduplicates redundant back-to-back
    /// dispatch polls within the same CPU epoch.
    reconcile_epoch: AtomicU64,
    /// Last `reconcile_epoch` reconciled by [`ShadowArenaOwner::reconcile_coherent_cpu_writes`].
    last_reconciled_epoch: AtomicU64,
    /// Diagnostic telemetry counters (never alter `summary.json` schema).
    promotions: AtomicU64,
    gap_copies: AtomicU64,
    cpu_invalidations: AtomicU64,
    coherent_page_invalidations: AtomicU64,
    query: Arc<ShadowArenaQueryState>,
    /// Per-slab single-flight map coordinating concurrent creations of the same `slab_id` without
    /// serializing distinct slabs or holding locks across GPU allocations.
    in_flight: Mutex<HashMap<BufferId, Arc<SlabInFlight>>>,
}

struct SingleFlightGuard<'a> {
    core: &'a ShadowArenaCore,
    slab_id: BufferId,
    slot: Arc<SlabInFlight>,
    completed: bool,
}

impl SingleFlightGuard<'_> {
    fn finish(mut self, res: Result<(), GpuError>) {
        self.completed = true;
        {
            let mut map = self
                .core
                .in_flight
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if map
                .get(&self.slab_id)
                .is_some_and(|cur| Arc::ptr_eq(cur, &self.slot))
            {
                map.remove(&self.slab_id);
            }
        }
        let mut st = self.slot.state.lock().unwrap_or_else(|p| p.into_inner());
        st.done = true;
        st.result = Some(res);
        self.slot.cv.notify_all();
    }
}

impl Drop for SingleFlightGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            {
                let mut map = self
                    .core
                    .in_flight
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                if map
                    .get(&self.slab_id)
                    .is_some_and(|cur| Arc::ptr_eq(cur, &self.slot))
                {
                    map.remove(&self.slab_id);
                }
            }
            let mut st = self.slot.state.lock().unwrap_or_else(|p| p.into_inner());
            st.done = true;
            st.result = Some(Err(GpuError::InvalidHandle));
            self.slot.cv.notify_all();
        }
    }
}

struct CopyEpochPinGuard<'a> {
    timeline: Option<&'a DeviceTimeline>,
    epoch: u64,
}

impl<'a> CopyEpochPinGuard<'a> {
    fn pin(timeline: Option<&'a DeviceTimeline>) -> Self {
        let epoch = timeline.map_or(0, DeviceTimeline::pin_recording_epoch);
        Self { timeline, epoch }
    }
}

impl Drop for CopyEpochPinGuard<'_> {
    fn drop(&mut self) {
        if let Some(tl) = self.timeline
            && self.epoch != 0
        {
            tl.release_recording_epoch(self.epoch);
        }
    }
}

impl ShadowArenaCore {
    fn evict_shadow(&self, slab_id: BufferId) -> bool {
        let removed = {
            let mut state = self.query.state.lock().unwrap_or_else(|p| p.into_inner());
            let old = state.entries.remove(&slab_id);
            if old.is_some() {
                self.query
                    .live_slab_count
                    .store(state.entries.len(), Ordering::Release);
                self.query
                    .has_shadows
                    .store(!state.entries.is_empty(), Ordering::Release);
                self.generation.fetch_add(1, Ordering::AcqRel);
            }
            old
        };
        if let Some(entry) = removed {
            for c in &entry.chunks {
                self.deferred_buffer_reaper
                    .retire_buffer(&*self.host, c.buffer_id, c.size);
            }
            true
        } else {
            false
        }
    }

    fn retire_all_for_device_drop(&self) {
        let mut to_retire = Vec::new();
        {
            let mut state = self.query.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.retired_for_drop {
                return;
            }
            state.retired_for_drop = true;
            for (_, entry) in state.entries.drain() {
                for c in &entry.chunks {
                    to_retire.push((c.buffer_id, c.size));
                }
            }
            state.mutating_subranges.clear();
            self.query.live_slab_count.store(0, Ordering::Release);
            self.query.has_shadows.store(false, Ordering::Release);
            self.generation.fetch_add(1, Ordering::AcqRel);
        }
        for (buf_id, size) in to_retire {
            self.deferred_buffer_reaper
                .retire_buffer(&*self.host, buf_id, size);
        }
    }

    /// Return `true` iff both `virtual_allocation_query` and `memory_pinner` are wired so guest
    /// RAM sub-pages can be safely pinned and hashed (`#1070`).
    #[inline]
    fn can_hash_guest_memory(&self) -> bool {
        self.virtual_allocation_query.get().is_some() && self.memory_pinner.get().is_some()
    }

    /// Safely hash the exact clamped guest-RAM sub-range `[guest_base + sub_start .. guest_base + sub_end)`
    /// strictly outside all arena locks (`#1070`).
    ///
    /// Fails closed to [`PAGE_HASH_UNTRACKED`] (`0`) whenever `virtual_allocation_query` OR
    /// `memory_pinner` is absent, or when the sub-range is uncommitted, unreadable, or unpinnable
    /// (never dereferencing guest memory without an active [`GuestMemoryPin`]).
    fn hash_guest_subrange(&self, guest_base: u64, sub_start: u64, sub_end: u64) -> u64 {
        if sub_start >= sub_end {
            return PAGE_HASH_UNTRACKED;
        }
        let Some(query) = self.virtual_allocation_query.get() else {
            return PAGE_HASH_UNTRACKED;
        };
        let Some(pinner) = self.memory_pinner.get() else {
            return PAGE_HASH_UNTRACKED;
        };
        let len = sub_end - sub_start;
        let Ok(len_usize) = usize::try_from(len) else {
            return PAGE_HASH_UNTRACKED;
        };
        if len_usize == 0 || len_usize > isize::MAX as usize {
            return PAGE_HASH_UNTRACKED;
        }
        let Some(sub_va) = guest_base.checked_add(sub_start) else {
            return PAGE_HASH_UNTRACKED;
        };
        let Ok(sub_ptr) = usize::try_from(sub_va) else {
            return PAGE_HASH_UNTRACKED;
        };
        if sub_ptr == 0 || !is_committed_readable_guest_range(query, sub_va, len) {
            return PAGE_HASH_UNTRACKED;
        }
        let Some(_pin) = pinner.pin_readable(sub_ptr, len_usize) else {
            return PAGE_HASH_UNTRACKED;
        };
        // Re-verify readability strictly under `_pin` to eliminate any TOCTOU window.
        if !is_committed_readable_guest_range(query, sub_va, len) {
            return PAGE_HASH_UNTRACKED;
        }
        // SAFETY: `is_committed_readable_guest_range` confirmed `[sub_va .. sub_va + len)` is
        // committed and CPU-readable while `_pin` is held, and `len_usize <= isize::MAX`.
        let slice = unsafe { std::slice::from_raw_parts(sub_ptr as *const u8, len_usize) };
        hash_page_bytes(slice)
    }

    fn build_and_publish_shadow(
        &self,
        slab_id: BufferId,
        _timeout: Duration,
    ) -> GpuResult<ShadowArenaEnsureOutcome> {
        // Re-check fast path under `state -> buffer_addrs` before allocating GPU buffers.
        let raw = {
            let state = self.query.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.retired_for_drop {
                return Err(GpuError::DeviceLost);
            }
            let Some(raw) = self.buffer_addrs.lookup_backing_by_id(slab_id) else {
                return Err(GpuError::InvalidHandle);
            };
            if raw.size == 0 {
                return Err(GpuError::InvalidArgument("shadow slab has zero size"));
            }
            if let Some(existing) = state.entries.get(&slab_id)
                && existing.guest_base == raw.base
                && existing.slab_size == raw.size
                && existing.slab_generation == raw.seq
            {
                return Ok(ShadowArenaEnsureOutcome {
                    created_new: false,
                    refreshed: false,
                    entry: Arc::clone(existing),
                });
            }
            raw
        };

        // Pin a recording epoch (when wired) across host queries so concurrent eviction cannot
        // destroy `slab_id` while we inspect its BDA and size.
        let epoch_pin = CopyEpochPinGuard::pin(self.device_timeline.get().map(Arc::as_ref));

        // Allocate lazy GPU-only shadow chunks strictly outside ALL locks (`#1066`).
        // Ownership starts 100% `RangeOwner::Guest` (empty `shadow_ranges`) with ZERO synchronous
        // initial-fill copy submission and ZERO fence wait.
        let slab_host_bda = self.host.buffer_address(slab_id)?;
        if slab_host_bda == 0 {
            return Err(GpuError::Unsupported("shadow slab missing BDA"));
        }
        let host_slab_size = self.host.buffer_desc(slab_id)?.size;
        drop(epoch_pin);

        let eff_size = raw.size.min(host_slab_size);
        if eff_size == 0 {
            return Err(GpuError::InvalidArgument("shadow slab has zero host size"));
        }
        let chunk_cap = self.host.features().max_buffer_bytes;
        if chunk_cap == 0 {
            return Err(GpuError::OutOfRange);
        }

        let shadow_usage = BufferUsage {
            shader_read: true,
            unordered_access: true,
            constant: true,
            copy_source: true,
            copy_dest: true,
            vertex: true,
            index: true,
            indirect: true,
        };

        let mut chunks: Vec<ShadowChunk> = Vec::new();
        let mut offset = 0u64;
        while offset < eff_size {
            let chunk_len = (eff_size - offset).min(chunk_cap);
            let desc = BufferDesc::new(chunk_len, shadow_usage).in_memory(MemoryClass::Device);
            let buf_id = match self.host.create_buffer(&desc) {
                Ok(id) => id,
                Err(err) => {
                    for c in chunks {
                        self.host.destroy_buffer(c.buffer_id);
                    }
                    return Err(err);
                }
            };
            let shadow_bda = match self.host.buffer_address(buf_id) {
                Ok(bda) if bda != 0 => bda,
                Ok(_) => {
                    self.host.destroy_buffer(buf_id);
                    for c in chunks {
                        self.host.destroy_buffer(c.buffer_id);
                    }
                    return Err(GpuError::Unsupported("shadow chunk missing BDA"));
                }
                Err(err) => {
                    self.host.destroy_buffer(buf_id);
                    for c in chunks {
                        self.host.destroy_buffer(c.buffer_id);
                    }
                    return Err(err);
                }
            };
            chunks.push(ShadowChunk {
                offset,
                size: chunk_len,
                buffer_id: buf_id,
                shadow_bda,
            });
            offset += chunk_len;
        }

        let entry_id = self.next_entry_id.fetch_add(1, Ordering::Relaxed);
        let new_entry = Arc::new(ShadowArenaEntry {
            entry_id,
            slab_id,
            guest_base: raw.base,
            slab_size: raw.size,
            slab_generation: raw.seq,
            slab_host_bda,
            chunks,
            total_bytes: eff_size,
            ownership: Mutex::new(SlabOwnershipMap::new(eff_size)),
        });

        let mut to_retire: Vec<(BufferId, u64)> = Vec::new();
        let pub_outcome: Result<(bool, bool, bool, Arc<ShadowArenaEntry>), GpuError> = {
            let mut state = self.query.state.lock().unwrap_or_else(|p| p.into_inner());
            // Revalidate `BufferAddressRegistry` strictly under `state` lock (`state ->
            // buffer_addrs.entries.read()`, linearizable with `remove_by_id` which drops
            // `entries.write()` before calling `evict_shadow`) so evicted or generation-changed
            // slabs can never be published as zombie entries (`#1046`).
            let still_valid = self
                .buffer_addrs
                .lookup_backing_by_id(slab_id)
                .is_some_and(|cur| {
                    cur.base == raw.base && cur.size == raw.size && cur.seq == raw.seq
                });
            if state.retired_for_drop {
                for c in &new_entry.chunks {
                    to_retire.push((c.buffer_id, c.size));
                }
                Err(GpuError::DeviceLost)
            } else if !still_valid {
                for c in &new_entry.chunks {
                    to_retire.push((c.buffer_id, c.size));
                }
                Err(GpuError::InvalidHandle)
            } else if let Some(existing) = state.entries.get(&slab_id)
                && existing.guest_base == raw.base
                && existing.slab_size == raw.size
                && existing.slab_generation == raw.seq
            {
                for c in &new_entry.chunks {
                    to_retire.push((c.buffer_id, c.size));
                }
                Ok((false, false, false, Arc::clone(existing)))
            } else {
                let replaced = state.entries.insert(slab_id, Arc::clone(&new_entry));
                let was_refresh = replaced.is_some();
                if let Some(old) = replaced {
                    for c in &old.chunks {
                        to_retire.push((c.buffer_id, c.size));
                    }
                }
                self.query
                    .live_slab_count
                    .store(state.entries.len(), Ordering::Release);
                self.query.has_shadows.store(true, Ordering::Release);
                self.generation.fetch_add(1, Ordering::AcqRel);
                Ok((true, true, was_refresh, new_entry))
            }
        };

        for (buf_id, size) in to_retire {
            self.deferred_buffer_reaper
                .retire_buffer(&*self.host, buf_id, size);
        }

        let (installed, outcome_created, outcome_refreshed, entry) = pub_outcome?;
        if installed {
            crate::trace::record_diag_shadow_slab_created(entry.total_bytes);
            if outcome_refreshed {
                crate::trace::record_diag_shadow_refresh();
            }
        }
        Ok(ShadowArenaEnsureOutcome {
            created_new: outcome_created,
            refreshed: outcome_refreshed,
            entry,
        })
    }
}

impl ShadowEvictTarget for ShadowArenaCore {
    fn evict_slab(&self, slab_id: BufferId) {
        let _ = self.evict_shadow(slab_id);
    }
}

/// Planned host buffer-copy sequence produced by
/// [`ShadowArenaOwner::plan_shadow_aware_buffer_copies`] (`#1054`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShadowAwareBufferCopyPlan {
    /// Contiguous host [`BufferCopy`] sub-spans covering `[0 .. len)` in order.
    pub copies: Vec<BufferCopy>,
    /// `true` when at least one sub-span redirected `src` to a shadow chunk buffer.
    pub src_shadowed: bool,
    /// `true` when `src_id` is a shadowed slab and at least one sub-span read from live guest
    /// `src_id` (no overlapping `written_intervals` or `written_anchors`) (`#1062`).
    pub src_guest_fallback: bool,
    /// `true` when `dst_id` resolved to a live shadow entry.
    pub dst_shadowed: bool,
}

#[inline]
fn resolve_shadow_chunk_span(
    entry: &ShadowArenaEntry,
    offset: u64,
) -> Option<(BufferId, u64, u64)> {
    let chunk = entry.chunks.iter().find(|c| {
        offset >= c.offset && c.offset.checked_add(c.size).is_some_and(|end| offset < end)
    })?;
    let off_in_chunk = offset - chunk.offset;
    let avail = chunk.size - off_in_chunk;
    Some((chunk.buffer_id, off_in_chunk, avail))
}

/// Execute `copy` on `cmd`, redirecting shadowed source and/or destination UMA slab buffers to
/// their retained GPU-only shadow chunk buffer(s) with transfer visibility barriers (`#1054`).
///
/// When `shadow_arena` is `None`, has no active shadows, or neither endpoint is shadowed, emits
/// the single original `host.copy_buffer(cmd, &copy)` directly with zero barriers and zero heap
/// allocation.
pub(crate) fn emit_shadow_aware_buffer_copy(
    host: &dyn HostGpu,
    cmd: CommandListId,
    cmd_kind: CommandListKind,
    copy: BufferCopy,
    shadow_arena: Option<&ShadowArenaOwner>,
    anchors_enabled: bool,
) -> GpuResult<()> {
    let Some(sa) = shadow_arena.filter(|sa| sa.has_any()) else {
        return host.copy_buffer(cmd, &copy);
    };
    let plan = sa.plan_shadow_aware_buffer_copies_with_anchors(
        copy.src.buffer,
        copy.src.offset,
        copy.dst_buffer,
        copy.dst_offset,
        copy.src.size,
        anchors_enabled,
    )?;
    if !plan.src_shadowed && !plan.dst_shadowed {
        let res = host.copy_buffer(cmd, &copy);
        if res.is_ok() && plan.src_guest_fallback && copy.src.size > 0 {
            crate::trace::record_diag_shadow_copy_src_guest_fallback();
        }
        return res;
    }
    if plan.src_shadowed && copy.src.size > 0 {
        if host.features().global_barriers {
            let gb = crate::enhanced_barriers::adapt_global_barrier_for_kind(
                GlobalBarrier::new(
                    SyncStages::ALL,
                    MemoryAccess::ANY_WRITE,
                    SyncStages::COPY,
                    MemoryAccess::COPY_READ,
                ),
                cmd_kind,
            );
            host.global_barriers(cmd, &[gb])?;
        } else {
            let pre_state = if cmd_kind == CommandListKind::Copy {
                ResourceState::Common
            } else {
                ResourceState::UnorderedAccess
            };
            let mut seen_bufs: Vec<BufferId> = Vec::new();
            let mut barriers = Vec::new();
            for sub in &plan.copies {
                if sub.src.buffer != copy.src.buffer && !seen_bufs.contains(&sub.src.buffer) {
                    seen_bufs.push(sub.src.buffer);
                    barriers.push(Barrier::buffer(
                        sub.src.buffer,
                        pre_state,
                        ResourceState::CopySource,
                    ));
                }
            }
            if !barriers.is_empty() {
                host.barriers(cmd, &barriers)?;
            }
        }
    }
    for sub in &plan.copies {
        host.copy_buffer(cmd, sub)?;
    }
    if copy.src.size > 0 {
        if plan.src_shadowed {
            crate::trace::record_diag_shadow_copy_src_shadow_hit();
        }
        if plan.src_guest_fallback {
            crate::trace::record_diag_shadow_copy_src_guest_fallback();
        }
        if plan.src_shadowed && plan.src_guest_fallback {
            crate::trace::record_diag_shadow_copy_hybrid_split();
        }
        record_shadow_copy_plan_diag(ShadowCopyPlanDiagEntry {
            src_off: copy.src.offset,
            dst_off: copy.dst_offset,
            len: copy.src.size,
            src_shadowed: plan.src_shadowed,
            src_guest_fallback: plan.src_guest_fallback,
            dst_shadowed: plan.dst_shadowed,
            sub_copies: u32::try_from(plan.copies.len()).unwrap_or(u32::MAX),
        });
    }
    if plan.dst_shadowed && copy.src.size > 0 {
        // Destination copy overwrites `[dst_offset, dst_offset + size)` completely: promote via
        // `FullOverwrite` (skipping redundant pre-copy) and snapshot 4 KiB guest page hashes.
        let _ = sa.promote_range_to_shadow(
            host,
            cmd,
            cmd_kind,
            copy.dst_buffer,
            copy.dst_offset,
            copy.src.size,
            PromoteMode::FullOverwrite,
        )?;
        if host.features().global_barriers {
            let gb = crate::enhanced_barriers::adapt_global_barrier_for_kind(
                GlobalBarrier::new(
                    SyncStages::COPY,
                    MemoryAccess::COPY_WRITE,
                    SyncStages::ALL,
                    MemoryAccess::ANY_READ.union(MemoryAccess::ANY_WRITE),
                ),
                cmd_kind,
            );
            host.global_barriers(cmd, &[gb])?;
        } else {
            let post_state = if cmd_kind == CommandListKind::Copy {
                ResourceState::Common
            } else {
                ResourceState::UnorderedAccess
            };
            let mut seen_bufs: Vec<BufferId> = Vec::new();
            let mut barriers = Vec::new();
            for sub in &plan.copies {
                if !seen_bufs.contains(&sub.dst_buffer) {
                    seen_bufs.push(sub.dst_buffer);
                    barriers.push(Barrier::buffer(
                        sub.dst_buffer,
                        ResourceState::CopyDest,
                        post_state,
                    ));
                }
            }
            if !barriers.is_empty() {
                host.barriers(cmd, &barriers)?;
            }
        }
    }
    Ok(())
}

/// Reconcile sparse buffer-view descriptor slots on `heap` against live [`ShadowArenaOwner`]
/// ownership (`#1066`).
///
/// - Skips `is_rtas` views unconditionally (raw guest VA stays untouched for `F_va`).
/// - Promotes `is_uav` buffer views on shadowed slabs via [`PromoteMode::ReadModifyWrite`] and
///   points them at `S_shadow`.
/// - Routes read-only CBV/SRV buffer views on shadowed slabs by [`RangeClassification`]:
///   `AllGuest` -> live guest host BDA; `AllShadow` -> `S_shadow`; `Mixed` -> promote remaining
///   `Guest` gaps in-band (`ReadModifyWrite`) and point at `S_shadow`.
/// - Reverts any previously redirected slot whose slab was evicted back to `guest_host_bda`.
/// - Never holds `heap.slots` or `heap.buffer_view_meta` locks across `promote_range_to_shadow`
///   or host copy/barrier calls.
pub(crate) fn reconcile_heap_buffer_views_for_shadow(
    host: &dyn HostGpu,
    cmd: CommandListId,
    cmd_kind: CommandListKind,
    heap: &crate::heap::HeapEntry,
    shadow_arena: &ShadowArenaOwner,
) -> GpuResult<()> {
    if heap.desc.ty != crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV {
        return Ok(());
    }
    let Some(host_heap) = heap.host_heap_id() else {
        return Ok(());
    };
    let shadow_gen = shadow_arena.generation();
    if shadow_gen != 0 && heap.last_reconciled_shadow_gen.load(Ordering::Acquire) == shadow_gen {
        return Ok(());
    }
    let mut snapshot: Vec<(u32, crate::heap::BufferViewMeta)> = {
        let map = heap
            .buffer_view_meta
            .read()
            .unwrap_or_else(|p| p.into_inner());
        if map.is_empty() {
            heap.last_reconciled_shadow_gen
                .store(shadow_gen, Ordering::Release);
            return Ok(());
        }
        map.iter().map(|(&slot, &meta)| (slot, meta)).collect()
    };
    // Deterministic slot order: promote UAV slots first so overlapping SRV/CBV slots on the same
    // heap always observe post-UAV-promotion ownership regardless of HashMap iteration order.
    snapshot.sort_unstable_by_key(|(slot, _)| *slot);
    for &(_, meta) in &snapshot {
        if meta.is_rtas || meta.size == 0 || !meta.is_uav {
            continue;
        }
        if let Some(slab_id) = meta.slab_id
            && let Some(entry) = shadow_arena.get(slab_id)
            && entry.resolve_range(meta.slab_offset, meta.size).is_ok()
        {
            let _ = shadow_arena.promote_range_to_shadow(
                host,
                cmd,
                cmd_kind,
                slab_id,
                meta.slab_offset,
                meta.size,
                PromoteMode::ReadModifyWrite,
            )?;
        }
    }

    let mut updates: Vec<(
        u32,
        crate::heap::BufferViewMeta,
        gantry_host_api::descriptor::BufferView,
        bool,
    )> = Vec::new();
    for (slot, meta) in snapshot {
        if meta.is_rtas || meta.size == 0 {
            continue;
        }
        let Some(slab_id) = meta.slab_id else {
            continue;
        };
        let desired: Option<(u64, bool)> = match shadow_arena.get(slab_id) {
            None => meta
                .currently_shadow
                .then_some((meta.guest_host_bda, false)),
            Some(entry) => {
                if meta.is_uav {
                    if let Ok((shadow_bda, _, _)) = entry.resolve_range(meta.slab_offset, meta.size)
                    {
                        let _ = shadow_arena.promote_range_to_shadow(
                            host,
                            cmd,
                            cmd_kind,
                            slab_id,
                            meta.slab_offset,
                            meta.size,
                            PromoteMode::ReadModifyWrite,
                        )?;
                        Some((shadow_bda, true))
                    } else {
                        None
                    }
                } else {
                    let end = meta.slab_offset.saturating_add(meta.size);
                    match entry.classify_range(meta.slab_offset, end) {
                        RangeClassification::AllGuest => Some((meta.guest_host_bda, false)),
                        RangeClassification::AllShadow => entry
                            .resolve_range(meta.slab_offset, meta.size)
                            .ok()
                            .map(|(shadow_bda, _, _)| (shadow_bda, true)),
                        RangeClassification::Mixed => {
                            if let Ok((shadow_bda, _, _)) =
                                entry.resolve_range(meta.slab_offset, meta.size)
                            {
                                let _ = shadow_arena.promote_range_to_shadow(
                                    host,
                                    cmd,
                                    cmd_kind,
                                    slab_id,
                                    meta.slab_offset,
                                    meta.size,
                                    PromoteMode::ReadModifyWrite,
                                )?;
                                Some((shadow_bda, true))
                            } else {
                                None
                            }
                        }
                    }
                }
            }
        };
        if let Some((desired_bda, desired_shadow)) = desired
            && (desired_shadow != meta.currently_shadow || desired_bda == 0)
        {
            if desired_bda == 0 {
                continue;
            }
            let bv = gantry_host_api::descriptor::BufferView {
                address: desired_bda,
                size: meta.size,
                stride: meta.stride,
                format: meta.format,
            };
            updates.push((slot, meta, bv, desired_shadow));
        }
    }

    if !updates.is_empty() {
        let mut applied: Vec<(u32, crate::heap::BufferViewMeta, bool)> =
            Vec::with_capacity(updates.len());
        {
            let mut slots = heap.slots.write().unwrap_or_else(|p| p.into_inner());
            for (slot, meta, bv, desired_shadow) in updates {
                let Some(cur_slot) = slots.get_mut(slot as usize) else {
                    continue;
                };
                // Only update if the slot still holds a matching buffer descriptor (never clobber
                // a concurrently rewritten texture/sampler/different-size view).
                let still_matching = matches!(
                    cur_slot,
                    crate::heap::CpuDescriptorSlot::Shader(
                        gantry_host_api::descriptor::Descriptor::Buffer(cur_bv)
                    ) if cur_bv.size == meta.size && cur_bv.stride == meta.stride && cur_bv.format == meta.format
                );
                if !still_matching {
                    continue;
                }
                let desc = gantry_host_api::descriptor::Descriptor::Buffer(bv);
                host.write_descriptors(host_heap, slot, &[desc])?;
                host.descriptors_written(gantry_host_api::descriptor::DescriptorRange::new(
                    host_heap, slot, 1,
                ));
                *cur_slot = crate::heap::CpuDescriptorSlot::Shader(desc);
                applied.push((slot, meta, desired_shadow));
            }
        }
        if !applied.is_empty() {
            let mut map = heap
                .buffer_view_meta
                .write()
                .unwrap_or_else(|p| p.into_inner());
            for (slot, snap_meta, desired_shadow) in applied {
                if let Some(cur_meta) = map.get_mut(&slot)
                    && cur_meta.slab_id == snap_meta.slab_id
                    && cur_meta.slab_offset == snap_meta.slab_offset
                    && cur_meta.size == snap_meta.size
                    && cur_meta.is_uav == snap_meta.is_uav
                {
                    cur_meta.currently_shadow = desired_shadow;
                }
            }
        }
    }

    heap.last_reconciled_shadow_gen
        .store(shadow_arena.generation(), Ordering::Release);
    Ok(())
}

/// Reconcile every unique descriptor heap referenced by `heaps` against `shadow_arena` (`#1066`).
pub(crate) fn reconcile_heaps_for_shadow<'a>(
    host: &dyn HostGpu,
    cmd: CommandListId,
    cmd_kind: CommandListKind,
    heaps: impl IntoIterator<Item = &'a crate::heap::HeapEntry>,
    shadow_arena: &ShadowArenaOwner,
) -> GpuResult<()> {
    if !shadow_arena.has_any() {
        return Ok(());
    }
    let mut seen: Vec<usize> = Vec::new();
    for heap in heaps {
        let ptr = heap as *const crate::heap::HeapEntry as usize;
        if seen.contains(&ptr) {
            continue;
        }
        seen.push(ptr);
        reconcile_heap_buffer_views_for_shadow(host, cmd, cmd_kind, heap, shadow_arena)?;
    }
    Ok(())
}

/// Device-scoped owner for retained GPU-only shadow arenas (`#1015`, `#1046`, `#1066`).
pub struct ShadowArenaOwner {
    core: Arc<ShadowArenaCore>,
}

impl ShadowArenaOwner {
    /// Construct a new lazily-initialized [`ShadowArenaOwner`] sharing the device's
    /// [`BufferAddressRegistry`] and [`DeferredBufferReaper`].
    ///
    /// Automatically wires a weak eviction hook into `buffer_addrs` (so every `remove_by_id`
    /// evicts the matching shadow entry) and registers a lightweight VEH query slice in the
    /// process-global shadow VA registry.
    #[must_use]
    pub fn new(
        host: Arc<dyn HostGpu>,
        buffer_addrs: Arc<BufferAddressRegistry>,
        deferred_buffer_reaper: Arc<DeferredBufferReaper>,
    ) -> Self {
        let query = Arc::new(ShadowArenaQueryState::new(Arc::downgrade(&buffer_addrs)));
        register_active_shadow_arena(&query);
        let core = Arc::new(ShadowArenaCore {
            host,
            buffer_addrs: Arc::clone(&buffer_addrs),
            deferred_buffer_reaper,
            device_timeline: OnceLock::new(),
            virtual_allocation_query: OnceLock::new(),
            memory_pinner: OnceLock::new(),
            generation: AtomicU64::new(0),
            next_entry_id: AtomicU64::new(1),
            initial_fill_timeout_ns: AtomicU64::new(
                u64::try_from(DEFAULT_SHADOW_INITIAL_FILL_TIMEOUT.as_nanos()).unwrap_or(u64::MAX),
            ),
            reconcile_epoch: AtomicU64::new(1),
            last_reconciled_epoch: AtomicU64::new(0),
            promotions: AtomicU64::new(0),
            gap_copies: AtomicU64::new(0),
            cpu_invalidations: AtomicU64::new(0),
            coherent_page_invalidations: AtomicU64::new(0),
            query,
            in_flight: Mutex::new(HashMap::new()),
        });
        let weak_evict: Weak<dyn ShadowEvictTarget> =
            Arc::downgrade(&core) as Weak<dyn ShadowEvictTarget>;
        buffer_addrs.attach_shadow_evict_hook(weak_evict);
        Self { core }
    }

    /// Attach the owning device's [`DeviceTimeline`] so shadow queries and BVH readbacks can pin
    /// epochs against concurrent eviction.
    #[must_use]
    pub fn with_device_timeline(self, timeline: Arc<DeviceTimeline>) -> Self {
        let _ = self.core.device_timeline.set(timeline);
        self
    }

    /// Attach guest virtual-memory query and readable page-pinning callbacks so range promotion
    /// and coherent reconciliation can safely hash 4 KiB guest-RAM pages without ever
    /// dereferencing unmapped or `MEM_RESERVE` memory (`#1066`).
    #[must_use]
    pub fn with_guest_memory_hooks(
        self,
        virtual_allocation_query: Option<VirtualAllocationQueryCallback>,
        memory_pinner: Option<Arc<dyn GuestMemoryPinner>>,
    ) -> Self {
        if let Some(q) = virtual_allocation_query {
            let _ = self.core.virtual_allocation_query.set(q);
        }
        if let Some(p) = memory_pinner {
            let _ = self.core.memory_pinner.set(p);
        }
        self
    }

    /// Snapshot internal range-ownership telemetry counters (`#1066`).
    #[must_use]
    pub fn ownership_telemetry(&self) -> ShadowOwnershipTelemetry {
        ShadowOwnershipTelemetry {
            promotions: self.core.promotions.load(Ordering::Relaxed),
            gap_copies: self.core.gap_copies.load(Ordering::Relaxed),
            cpu_invalidations: self.core.cpu_invalidations.load(Ordering::Relaxed),
            coherent_page_invalidations: self
                .core
                .coherent_page_invalidations
                .load(Ordering::Relaxed),
        }
    }

    /// Access the device's [`BufferAddressRegistry`] paired with this shadow arena (`#1054`).
    #[inline]
    pub(crate) fn buffer_addrs(&self) -> &BufferAddressRegistry {
        &self.core.buffer_addrs
    }

    /// Query the verified non-zero host BDA of a live buffer on the paired host GPU (`#1060`).
    #[inline]
    pub(crate) fn host_buffer_address(&self, id: BufferId) -> Option<u64> {
        self.core
            .host
            .buffer_address(id)
            .ok()
            .filter(|&bda| bda != 0)
    }

    /// Advance the coherent reconciliation epoch so the next
    /// [`Self::reconcile_coherent_cpu_writes`] call re-hashes active `Shadow` 4 KiB pages.
    #[inline]
    pub fn advance_reconcile_epoch(&self) {
        if !self.has_any() {
            return;
        }
        self.core.reconcile_epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Emit in-band `guest slab -> shadow chunks` `CopyBuffer` operations for every `(gap_start,
    /// gap_end)` in `gaps`, splitting cleanly at shadow chunk boundaries, followed by a
    /// `TransferWrite -> ShaderRead | ShaderWrite` visibility barrier (`#1066`, `#1070`).
    fn emit_in_band_guest_to_shadow_copies(
        &self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        cmd_kind: CommandListKind,
        slab_id: BufferId,
        entry: &ShadowArenaEntry,
        gaps: &[(u64, u64)],
    ) -> GpuResult<()> {
        let mut copied_chunks: Vec<BufferId> = Vec::new();
        let mut emitted_copies = 0u64;
        for &(gap_start, gap_end) in gaps {
            let mut cur = gap_start;
            while cur < gap_end {
                let (chunk_buf, off_in_chunk, chunk_avail) =
                    resolve_shadow_chunk_span(entry, cur).ok_or(GpuError::OutOfRange)?;
                let take = (gap_end - cur).min(chunk_avail);
                if take == 0 {
                    return Err(GpuError::OutOfRange);
                }
                let copy = BufferCopy::new(
                    BufferRange::new(slab_id, cur, take),
                    chunk_buf,
                    off_in_chunk,
                );
                host.copy_buffer(cmd, &copy)?;
                emitted_copies = emitted_copies.saturating_add(1);
                if !copied_chunks.contains(&chunk_buf) {
                    copied_chunks.push(chunk_buf);
                }
                cur += take;
            }
        }
        if emitted_copies > 0 {
            self.core
                .gap_copies
                .fetch_add(emitted_copies, Ordering::Relaxed);
            if host.features().global_barriers {
                let gb = crate::enhanced_barriers::adapt_global_barrier_for_kind(
                    GlobalBarrier::new(
                        SyncStages::COPY,
                        MemoryAccess::COPY_WRITE,
                        SyncStages::ALL,
                        MemoryAccess::SHADER_READ
                            .union(MemoryAccess::SHADER_WRITE)
                            .union(MemoryAccess::ANY_READ)
                            .union(MemoryAccess::ANY_WRITE),
                    ),
                    cmd_kind,
                );
                host.global_barriers(cmd, &[gb])?;
            } else {
                let post_state = if cmd_kind == CommandListKind::Copy {
                    ResourceState::Common
                } else {
                    ResourceState::UnorderedAccess
                };
                let barriers: Vec<Barrier> = copied_chunks
                    .into_iter()
                    .map(|buf| Barrier::buffer(buf, ResourceState::CopyDest, post_state))
                    .collect();
                if !barriers.is_empty() {
                    host.barriers(cmd, &barriers)?;
                }
            }
        }
        Ok(())
    }

    /// Promote `[start, start + len)` on shadowed slab `slab_id` from `Guest` to `Shadow`
    /// (`#1066`, `#1070`).
    ///
    /// - Under [`PromoteMode::ReadModifyWrite`], copies BOTH `promote_gaps` (`[start, end) \
    ///   shadow_ranges`) AND any `cap_merge_gaps` (`[left.end, right.start)` absorbed to stay
    ///   within `max_ranges`) in-band (`guest slab -> shadow chunks`) with a transfer-to-shader
    ///   visibility barrier strictly outside all locks.
    /// - Under [`PromoteMode::FullOverwrite`], skips `promote_gaps` inside `[start, end)` but
    ///   **ALWAYS** copies any `cap_merge_gaps` in-band with a visibility barrier so zero
    ///   uninitialized guest bytes ever transition to `RangeOwner::Shadow`.
    /// - Re-verifies under `entry.ownership` lock before committing, retrying any newly discovered
    ///   gaps or clamped sub-pages if ownership mutated concurrently.
    /// - Returns `Ok(true)` iff at least one byte transitioned `Guest -> Shadow`.
    #[allow(clippy::too_many_arguments)]
    pub fn promote_range_to_shadow(
        &self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        cmd_kind: CommandListKind,
        slab_id: BufferId,
        start: u64,
        len: u64,
        mode: PromoteMode,
    ) -> GpuResult<bool> {
        if !self.has_any() || len == 0 {
            return Ok(false);
        }
        let Some(entry) = self.get(slab_id) else {
            return Ok(false);
        };
        let clamped_start = start.min(entry.total_bytes);
        let clamped_end = start.saturating_add(len).min(entry.total_bytes);
        if clamped_start >= clamped_end {
            return Ok(false);
        }

        let mut copied_spans: Vec<(u64, u64)> = Vec::new();
        let mut precomputed_subpages: HashMap<(u64, u64), u64> = HashMap::new();
        let mut verified_boundaries: HashMap<(u64, u64), (u64, u64)> = HashMap::new();
        let mut observed_invalidation_seq: Option<u64> = None;
        let can_hash = self.core.can_hash_guest_memory();

        let changed = loop {
            enum PromoteWork {
                VerifyBoundaries(Vec<(u64, u64, u64)>),
                CopyAndHash {
                    missing_copies: Vec<(u64, u64)>,
                    missing_subpages: Vec<(u64, u64)>,
                },
            }

            let work = {
                let mut map = entry.ownership.lock().unwrap_or_else(|p| p.into_inner());
                if map.classify(clamped_start, clamped_end) == RangeClassification::AllShadow {
                    return Ok(false);
                }
                let cur_inv_seq = map.invalidation_seq();
                if observed_invalidation_seq.is_some_and(|prev| prev != cur_inv_seq) {
                    copied_spans.clear();
                    precomputed_subpages.clear();
                    verified_boundaries.clear();
                }
                observed_invalidation_seq = Some(cur_inv_seq);

                let plan = map.plan_promote(
                    clamped_start,
                    clamped_end,
                    mode == PromoteMode::ReadModifyWrite,
                    can_hash,
                );
                // 0. Reconcile any pre-existing tracked boundary sub-pages whose clamped bounds
                //    would change (plain expand OR cap-merge) BEFORE emitting copies or
                //    re-baselining hashes so coherent CPU writes are never laundered (`#1070`).
                let unverified: Vec<(u64, u64, u64)> = if can_hash {
                    plan.boundary_subpages_to_verify
                        .into_iter()
                        .filter(|&(old_s, old_e, old_h)| {
                            !matches!(
                                verified_boundaries.get(&(old_s, old_e)),
                                Some(&(exp_h, _)) if exp_h == old_h
                            )
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                if !unverified.is_empty() {
                    PromoteWork::VerifyBoundaries(unverified)
                } else {
                    let mut needed_copies = plan.promote_gaps;
                    needed_copies.extend(plan.cap_merge_gaps);
                    let missing_copies = subtract_sorted_spans(&mut needed_copies, &copied_spans);
                    let missing_subpages: Vec<(u64, u64)> = plan
                        .subpages_to_hash
                        .into_iter()
                        .filter(|sub| !precomputed_subpages.contains_key(sub))
                        .collect();

                    if missing_copies.is_empty() && missing_subpages.is_empty() {
                        break map.promote(clamped_start, clamped_end, &mut |sub_s, sub_e| {
                            precomputed_subpages
                                .get(&(sub_s, sub_e))
                                .copied()
                                .or_else(|| {
                                    verified_boundaries
                                        .get(&(sub_s, sub_e))
                                        .map(|&(_, cur_h)| cur_h)
                                })
                                .unwrap_or(PAGE_HASH_UNTRACKED)
                        });
                    }
                    PromoteWork::CopyAndHash {
                        missing_copies,
                        missing_subpages,
                    }
                }
            };

            match work {
                PromoteWork::VerifyBoundaries(unverified) => {
                    let mut modified: Vec<(u64, u64, u64)> = Vec::new();
                    for (old_s, old_e, old_h) in unverified {
                        let cur_h = self
                            .core
                            .hash_guest_subrange(entry.guest_base, old_s, old_e);
                        if cur_h != PAGE_HASH_UNTRACKED && cur_h != old_h {
                            modified.push((old_s, old_e, old_h));
                        } else {
                            verified_boundaries.insert((old_s, old_e), (old_h, cur_h));
                        }
                    }
                    if !modified.is_empty() {
                        let inv = {
                            let mut map = entry.ownership.lock().unwrap_or_else(|p| p.into_inner());
                            map.apply_modified_subpages(&modified)
                        };
                        if inv > 0 {
                            self.core
                                .coherent_page_invalidations
                                .fetch_add(inv, Ordering::Relaxed);
                            self.core.generation.fetch_add(1, Ordering::AcqRel);
                        }
                    }
                }
                PromoteWork::CopyAndHash {
                    missing_copies,
                    missing_subpages,
                } => {
                    // 1. Emit in-band gap copies (`guest slab -> shadow chunks`) + visibility
                    //    barrier strictly outside all locks.
                    if !missing_copies.is_empty() {
                        self.emit_in_band_guest_to_shadow_copies(
                            host,
                            cmd,
                            cmd_kind,
                            slab_id,
                            &entry,
                            &missing_copies,
                        )?;
                        merge_into_sorted_spans(&mut copied_spans, &missing_copies);
                    }

                    // 2. Hash missing clamped sub-pages strictly outside locks (under
                    //    `GuestMemoryPinner`).
                    for (sub_s, sub_e) in missing_subpages {
                        let h = self
                            .core
                            .hash_guest_subrange(entry.guest_base, sub_s, sub_e);
                        precomputed_subpages.insert((sub_s, sub_e), h);
                    }
                }
            }
        };

        if changed {
            self.core.promotions.fetch_add(1, Ordering::Relaxed);
            self.core.generation.fetch_add(1, Ordering::AcqRel);
            self.core.reconcile_epoch.fetch_add(1, Ordering::AcqRel);
        }
        Ok(changed)
    }

    /// Host-BDA variant of [`Self::promote_range_to_shadow`].
    #[allow(clippy::too_many_arguments)]
    pub fn promote_host_addr_to_shadow(
        &self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        cmd_kind: CommandListKind,
        slab_id: BufferId,
        orig_host_addr: u64,
        len: u64,
        mode: PromoteMode,
    ) -> GpuResult<bool> {
        if !self.has_any() || len == 0 {
            return Ok(false);
        }
        let Some(entry) = self.get(slab_id) else {
            return Ok(false);
        };
        let Some(slab_offset) = orig_host_addr.checked_sub(entry.slab_host_bda) else {
            return Ok(false);
        };
        self.promote_range_to_shadow(host, cmd, cmd_kind, slab_id, slab_offset, len, mode)
    }

    /// Unified consumer read router (`#1066`): resolves a GPU read of `(buf_id, offset, len)`
    /// against `SlabOwnershipMap`:
    /// - Not shadowed -> returns `Ok(None)`.
    /// - `AllGuest` -> returns `Ok(Some(guest))` (`is_shadow = false`, zero copies).
    /// - `AllShadow` -> returns `Ok(Some(shadow_chunk))` (`is_shadow = true`, zero copies).
    /// - `Mixed` -> promotes remaining `Guest` gaps in-band (`PromoteMode::ReadModifyWrite`) and
    ///   returns `Ok(Some(shadow_chunk))` (`is_shadow = true`).
    ///
    /// Fails closed with [`GpuError::OutOfRange`] if a `Shadow` or `Mixed` read crosses a shadow
    /// chunk boundary.
    pub fn resolve_read_buffer(
        &self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        cmd_kind: CommandListKind,
        buf_id: BufferId,
        offset: u64,
        len: u64,
    ) -> GpuResult<Option<ResolvedShadowBuffer>> {
        if !self.has_any() || len == 0 {
            return Ok(None);
        }
        let Some(entry) = self.get(buf_id) else {
            return Ok(None);
        };
        let end = offset.checked_add(len).ok_or(GpuError::OutOfRange)?;
        if end > entry.total_bytes {
            return Err(GpuError::OutOfRange);
        }
        let class = entry.classify_range(offset, end);
        match class {
            RangeClassification::AllGuest => {
                let bda = entry
                    .slab_host_bda
                    .checked_add(offset)
                    .ok_or(GpuError::OutOfRange)?;
                Ok(Some(ResolvedShadowBuffer {
                    buffer_id: buf_id,
                    offset,
                    bda,
                    is_shadow: false,
                }))
            }
            RangeClassification::AllShadow => {
                let (bda, _, chunk_buf) = entry
                    .resolve_range(offset, len)
                    .map_err(|_| GpuError::OutOfRange)?;
                let (_, off_in_chunk, _) =
                    resolve_shadow_chunk_span(&entry, offset).ok_or(GpuError::OutOfRange)?;
                Ok(Some(ResolvedShadowBuffer {
                    buffer_id: chunk_buf,
                    offset: off_in_chunk,
                    bda,
                    is_shadow: true,
                }))
            }
            RangeClassification::Mixed => {
                // Verify the range fits within a single chunk BEFORE emitting in-band gap copies.
                let (bda, _, chunk_buf) = entry
                    .resolve_range(offset, len)
                    .map_err(|_| GpuError::OutOfRange)?;
                let (_, off_in_chunk, _) =
                    resolve_shadow_chunk_span(&entry, offset).ok_or(GpuError::OutOfRange)?;
                let _ = self.promote_range_to_shadow(
                    host,
                    cmd,
                    cmd_kind,
                    buf_id,
                    offset,
                    len,
                    PromoteMode::ReadModifyWrite,
                )?;
                Ok(Some(ResolvedShadowBuffer {
                    buffer_id: chunk_buf,
                    offset: off_in_chunk,
                    bda,
                    is_shadow: true,
                }))
            }
        }
    }

    /// Explicitly invalidate `[start, start + len)` on shadowed slab `slab_id` back to
    /// [`RangeOwner::Guest`] after a CPU write (`Unmap`, `GuestVaSync` / `ShadowBacking` flush,
    /// `write_readback_bytes`, or deferred guest UMA copy) (`#1066`, `#1070`).
    ///
    /// Lock-free and zero-cost when `!self.has_any()`. Refreshes surviving clamped boundary
    /// sub-page hashes strictly outside the ownership lock and bumps `generation` iff any `Shadow`
    /// bytes transitioned back to `Guest`.
    pub fn invalidate_cpu_range(&self, slab_id: BufferId, start: u64, len: u64) -> bool {
        if !self.has_any() || len == 0 {
            return false;
        }
        let Some(entry) = self.get(slab_id) else {
            return false;
        };
        let s = start.min(entry.total_bytes);
        let e = start.saturating_add(len).min(entry.total_bytes);
        if s >= e {
            return false;
        }
        let can_hash = self.core.can_hash_guest_memory();
        let mut precomputed: HashMap<(u64, u64), u64> = HashMap::new();
        let changed = loop {
            let missing_boundaries = {
                let mut map = entry.ownership.lock().unwrap_or_else(|p| p.into_inner());
                if map.classify(s, e) == RangeClassification::AllGuest {
                    return false;
                }
                let needed = if can_hash {
                    map.plan_invalidate_boundary_subpages(s, e)
                } else {
                    Vec::new()
                };
                let missing: Vec<(u64, u64)> = needed
                    .into_iter()
                    .filter(|sub| !precomputed.contains_key(sub))
                    .collect();
                if missing.is_empty() {
                    if can_hash {
                        let mut lookup = |sub_s: u64, sub_e: u64| -> u64 {
                            precomputed
                                .get(&(sub_s, sub_e))
                                .copied()
                                .unwrap_or(PAGE_HASH_UNTRACKED)
                        };
                        break map.invalidate(s, e, Some(&mut lookup));
                    }
                    break map.invalidate(s, e, None);
                }
                missing
            };
            for (sub_s, sub_e) in missing_boundaries {
                let h = self
                    .core
                    .hash_guest_subrange(entry.guest_base, sub_s, sub_e);
                precomputed.insert((sub_s, sub_e), h);
            }
        };
        if changed {
            self.core.cpu_invalidations.fetch_add(1, Ordering::Relaxed);
            self.core.generation.fetch_add(1, Ordering::AcqRel);
        }
        changed
    }

    /// Guest-VA variant of [`Self::invalidate_cpu_range`]: resolves `[guest_va, guest_va + len)`
    /// against live shadowed slabs (both direct guest VA ranges and `UpdatePageMappingsX` sparse
    /// aliases) and invalidates every overlapping `Shadow` subrange back to [`RangeOwner::Guest`].
    pub fn invalidate_cpu_va_range(&self, guest_va: u64, len: u64) -> bool {
        if !self.has_any() || guest_va == 0 || len == 0 {
            return false;
        }
        let mut any_changed = false;
        // 1. Direct/sparse lookup via `BufferAddressRegistry`.
        if let Some((slab_id, slab_off)) = self.core.buffer_addrs.resolve_uma_slab_for_va(guest_va)
        {
            any_changed |= self.invalidate_cpu_range(slab_id, slab_off, len);
        }
        // 2. Scan live shadowed entries directly in case `[guest_va, guest_va + len)` overlaps a
        //    shadowed slab without starting at an alias head.
        let end_va = guest_va.saturating_add(len);
        let targets: Vec<(BufferId, u64, u64)> = {
            let state = self
                .core
                .query
                .state
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let mut out = Vec::new();
            for entry in state.entries.values() {
                if entry.guest_base == 0 || entry.total_bytes == 0 {
                    continue;
                }
                let entry_end = entry.guest_base.saturating_add(entry.total_bytes);
                let ov_s = guest_va.max(entry.guest_base);
                let ov_e = end_va.min(entry_end);
                if ov_s < ov_e {
                    out.push((entry.slab_id, ov_s - entry.guest_base, ov_e - ov_s));
                }
            }
            out
        };
        for (slab_id, off, sub_len) in targets {
            any_changed |= self.invalidate_cpu_range(slab_id, off, sub_len);
        }
        any_changed
    }

    /// Detect coherent zero-copy UMA CPU writes over active `Shadow` 4 KiB pages, deduplicated by
    /// submission/fence epoch (`#1066`).
    ///
    /// Lock-free `Relaxed` fast path when no shadow entries exist. Returns the number of 4 KiB
    /// pages invalidated back to [`RangeOwner::Guest`].
    pub fn reconcile_coherent_cpu_writes(&self) -> u64 {
        if !self.core.query.has_shadows.load(Ordering::Relaxed) {
            return 0;
        }
        let cur_epoch = self.core.reconcile_epoch.load(Ordering::Acquire);
        if self.core.last_reconciled_epoch.load(Ordering::Acquire) == cur_epoch {
            return 0;
        }
        let invalidated = self.reconcile_coherent_cpu_writes_force();
        self.core
            .last_reconciled_epoch
            .store(cur_epoch, Ordering::Release);
        invalidated
    }

    /// Unconditionally re-hash all tracked clamped guest-RAM sub-pages covering active `Shadow`
    /// ranges and subtract ONLY each modified `[sub_start, sub_end)` slice back to
    /// [`RangeOwner::Guest`], bumping `generation` if any sub-page changed (`#1066`, `#1070`).
    ///
    /// Fails closed (returning `0` without dereferencing guest RAM) when `virtual_allocation_query`
    /// or `memory_pinner` is not wired.
    pub fn reconcile_coherent_cpu_writes_force(&self) -> u64 {
        if !self.core.query.has_shadows.load(Ordering::Relaxed) {
            return 0;
        }
        if !self.core.can_hash_guest_memory() {
            return 0;
        }
        let entries: Vec<Arc<ShadowArenaEntry>> = {
            let state = self
                .core
                .query
                .state
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            state.entries.values().cloned().collect()
        };
        let mut total_invalidated_subpages = 0u64;
        for entry in entries {
            let tracked = {
                let map = entry.ownership.lock().unwrap_or_else(|p| p.into_inner());
                map.snapshot_tracked_subpages()
            };
            if tracked.is_empty() {
                continue;
            }
            let mut modified: Vec<(u64, u64, u64)> = Vec::new();
            for (sub_start, sub_end, old_hash) in tracked {
                let cur_hash = self
                    .core
                    .hash_guest_subrange(entry.guest_base, sub_start, sub_end);
                if cur_hash != PAGE_HASH_UNTRACKED && cur_hash != old_hash {
                    modified.push((sub_start, sub_end, old_hash));
                }
            }
            if modified.is_empty() {
                continue;
            }
            let inv = {
                let mut map = entry.ownership.lock().unwrap_or_else(|p| p.into_inner());
                map.apply_modified_subpages(&modified)
            };
            total_invalidated_subpages = total_invalidated_subpages.saturating_add(inv);
        }
        if total_invalidated_subpages > 0 {
            self.core
                .coherent_page_invalidations
                .fetch_add(total_invalidated_subpages, Ordering::Relaxed);
            self.core.generation.fetch_add(1, Ordering::AcqRel);
        }
        total_invalidated_subpages
    }

    /// Metadata-only promotion of `[slab_offset, slab_offset + len)` on `slab_id` for unit tests
    /// (snapshots clamped guest sub-page hashes when hooks are wired and bumps `generation` if
    /// ownership changed).
    ///
    /// Because this method has no command list on which to emit `guest -> shadow` copies, it
    /// refuses to silently absorb uncopied `max_ranges` cap-merge gaps (`#1070`); runtime paths
    /// MUST use [`Self::promote_range_to_shadow`].
    pub fn record_gpu_written_range(&self, slab_id: BufferId, slab_offset: u64, len: u64) {
        if !self.has_any() || len == 0 {
            return;
        }
        let Some(entry) = self.get(slab_id) else {
            return;
        };
        let s = slab_offset.min(entry.total_bytes);
        let e = slab_offset.saturating_add(len).min(entry.total_bytes);
        if s >= e {
            return;
        }
        let can_hash = self.core.can_hash_guest_memory();
        let mut precomputed: HashMap<(u64, u64), u64> = HashMap::new();
        let mut verified_boundaries: HashMap<(u64, u64), (u64, u64)> = HashMap::new();
        let mut observed_invalidation_seq: Option<u64> = None;
        let changed = loop {
            enum RecordWork {
                VerifyBoundaries(Vec<(u64, u64, u64)>),
                HashSubpages(Vec<(u64, u64)>),
            }
            let work = {
                let mut map = entry.ownership.lock().unwrap_or_else(|p| p.into_inner());
                if map.classify(s, e) == RangeClassification::AllShadow {
                    return;
                }
                let cur_inv_seq = map.invalidation_seq();
                if observed_invalidation_seq.is_some_and(|prev| prev != cur_inv_seq) {
                    precomputed.clear();
                    verified_boundaries.clear();
                }
                observed_invalidation_seq = Some(cur_inv_seq);

                let plan = map.plan_promote(s, e, false, can_hash);
                let unverified: Vec<(u64, u64, u64)> = if can_hash {
                    plan.boundary_subpages_to_verify
                        .into_iter()
                        .filter(|&(old_s, old_e, old_h)| {
                            !matches!(
                                verified_boundaries.get(&(old_s, old_e)),
                                Some(&(exp_h, _)) if exp_h == old_h
                            )
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                if !unverified.is_empty() {
                    RecordWork::VerifyBoundaries(unverified)
                } else {
                    if !plan.cap_merge_gaps.is_empty() {
                        // Never silently transition uncopied cap-merge guest gaps to `Shadow`.
                        return;
                    }
                    let missing: Vec<(u64, u64)> = plan
                        .subpages_to_hash
                        .into_iter()
                        .filter(|sub| !precomputed.contains_key(sub))
                        .collect();
                    if missing.is_empty() {
                        break map.promote(s, e, &mut |sub_s, sub_e| {
                            precomputed
                                .get(&(sub_s, sub_e))
                                .copied()
                                .or_else(|| {
                                    verified_boundaries
                                        .get(&(sub_s, sub_e))
                                        .map(|&(_, cur_h)| cur_h)
                                })
                                .unwrap_or(PAGE_HASH_UNTRACKED)
                        });
                    }
                    RecordWork::HashSubpages(missing)
                }
            };
            match work {
                RecordWork::VerifyBoundaries(unverified) => {
                    let mut modified = Vec::new();
                    for (old_s, old_e, old_h) in unverified {
                        let cur_h = self
                            .core
                            .hash_guest_subrange(entry.guest_base, old_s, old_e);
                        if cur_h != PAGE_HASH_UNTRACKED && cur_h != old_h {
                            modified.push((old_s, old_e, old_h));
                        } else {
                            verified_boundaries.insert((old_s, old_e), (old_h, cur_h));
                        }
                    }
                    if !modified.is_empty() {
                        let inv = {
                            let mut map = entry.ownership.lock().unwrap_or_else(|p| p.into_inner());
                            map.apply_modified_subpages(&modified)
                        };
                        if inv > 0 {
                            self.core
                                .coherent_page_invalidations
                                .fetch_add(inv, Ordering::Relaxed);
                            self.core.generation.fetch_add(1, Ordering::AcqRel);
                        }
                    }
                }
                RecordWork::HashSubpages(missing_subpages) => {
                    for (sub_s, sub_e) in missing_subpages {
                        let h = self
                            .core
                            .hash_guest_subrange(entry.guest_base, sub_s, sub_e);
                        precomputed.insert((sub_s, sub_e), h);
                    }
                }
            }
        };
        if changed {
            self.core.promotions.fetch_add(1, Ordering::Relaxed);
            self.core.generation.fetch_add(1, Ordering::AcqRel);
            self.core.reconcile_epoch.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Record `[orig_host_addr - entry.slab_host_bda, ... + len)` as `Shadow`-owned on `slab_id`.
    pub fn record_gpu_written_host_addr(&self, slab_id: BufferId, orig_host_addr: u64, len: u64) {
        if !self.has_any() || len == 0 {
            return;
        }
        let Some(entry) = self.get(slab_id) else {
            return;
        };
        let Some(slab_offset) = orig_host_addr.checked_sub(entry.slab_host_bda) else {
            return;
        };
        self.record_gpu_written_range(slab_id, slab_offset, len);
    }

    /// Plan one or more host [`BufferCopy`] operations for copying `len` bytes from
    /// `(src_id, src_off)` to `(dst_id, dst_off)`, splitting strictly by source
    /// [`SlabOwnershipMap`] boundaries (`Owner::Guest` -> guest slab, `Owner::Shadow` -> shadow
    /// chunks) and shadow chunk boundaries (`#1054`, `#1060`, `#1066`).
    pub fn plan_shadow_aware_buffer_copies(
        &self,
        src_id: BufferId,
        src_off: u64,
        dst_id: BufferId,
        dst_off: u64,
        len: u64,
    ) -> GpuResult<ShadowAwareBufferCopyPlan> {
        self.plan_shadow_aware_buffer_copies_with_anchors(
            src_id, src_off, dst_id, dst_off, len, false,
        )
    }

    /// Same as [`Self::plan_shadow_aware_buffer_copies`] (`_anchors_enabled` accepted for call-site
    /// compatibility and ignored now that `#1066`'s [`SlabOwnershipMap`] is authoritative).
    pub fn plan_shadow_aware_buffer_copies_with_anchors(
        &self,
        src_id: BufferId,
        src_off: u64,
        dst_id: BufferId,
        dst_off: u64,
        len: u64,
        _anchors_enabled: bool,
    ) -> GpuResult<ShadowAwareBufferCopyPlan> {
        let orig = BufferCopy::new(BufferRange::new(src_id, src_off, len), dst_id, dst_off);
        if !self.has_any() || len == 0 {
            return Ok(ShadowAwareBufferCopyPlan {
                copies: vec![orig],
                src_shadowed: false,
                src_guest_fallback: false,
                dst_shadowed: false,
            });
        }
        let (src_shadow, dst_shadow) = {
            let state = self
                .core
                .query
                .state
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            (
                state.entries.get(&src_id).cloned(),
                state.entries.get(&dst_id).cloned(),
            )
        };
        if src_shadow.is_none() && dst_shadow.is_none() {
            return Ok(ShadowAwareBufferCopyPlan {
                copies: vec![orig],
                src_shadowed: false,
                src_guest_fallback: false,
                dst_shadowed: false,
            });
        }
        let src_end = src_off.checked_add(len).ok_or(GpuError::OutOfRange)?;
        let dst_end = dst_off.checked_add(len).ok_or(GpuError::OutOfRange)?;
        if let Some(entry) = src_shadow.as_deref()
            && src_end > entry.total_bytes
        {
            return Err(GpuError::OutOfRange);
        }
        if let Some(entry) = dst_shadow.as_deref()
            && dst_end > entry.total_bytes
        {
            return Err(GpuError::OutOfRange);
        }
        let src_written_overlaps = match src_shadow.as_deref() {
            Some(entry) => entry.overlapping_shadow_ranges(src_off, src_end),
            None => Vec::new(),
        };
        if dst_shadow.is_none() && src_written_overlaps.is_empty() {
            return Ok(ShadowAwareBufferCopyPlan {
                copies: vec![orig],
                src_shadowed: false,
                src_guest_fallback: src_shadow.is_some(),
                dst_shadowed: false,
            });
        }
        let mut copies = Vec::new();
        let mut copied = 0u64;
        let mut overlap_idx = 0usize;
        let mut any_src_shadowed = false;
        let mut any_src_guest_fallback = false;
        while copied < len {
            let rem = len - copied;
            let cur_src_off = src_off + copied;
            let cur_dst_off = dst_off + copied;
            while overlap_idx < src_written_overlaps.len()
                && src_written_overlaps[overlap_idx].1 <= cur_src_off
            {
                overlap_idx += 1;
            }
            let (eff_src_id, eff_src_off, src_avail, this_src_shadowed) =
                if let Some(&(ov_start, ov_end)) = src_written_overlaps.get(overlap_idx) {
                    if cur_src_off < ov_start {
                        (src_id, cur_src_off, rem.min(ov_start - cur_src_off), false)
                    } else {
                        let entry = src_shadow
                            .as_deref()
                            .expect("src_written_overlaps requires src_shadow");
                        let (chunk_buf, off_in_chunk, chunk_avail) =
                            resolve_shadow_chunk_span(entry, cur_src_off)
                                .ok_or(GpuError::OutOfRange)?;
                        let ov_rem = ov_end - cur_src_off;
                        (
                            chunk_buf,
                            off_in_chunk,
                            rem.min(ov_rem).min(chunk_avail),
                            true,
                        )
                    }
                } else {
                    (src_id, cur_src_off, rem, false)
                };
            let (eff_dst_id, eff_dst_off, dst_avail) = match dst_shadow.as_deref() {
                Some(entry) => {
                    resolve_shadow_chunk_span(entry, cur_dst_off).ok_or(GpuError::OutOfRange)?
                }
                None => (dst_id, cur_dst_off, rem),
            };
            let span = rem.min(src_avail).min(dst_avail);
            if span == 0 {
                return Err(GpuError::OutOfRange);
            }
            if this_src_shadowed {
                any_src_shadowed = true;
            } else if src_shadow.is_some() {
                any_src_guest_fallback = true;
            }
            copies.push(BufferCopy::new(
                BufferRange::new(eff_src_id, eff_src_off, span),
                eff_dst_id,
                eff_dst_off,
            ));
            copied += span;
        }
        Ok(ShadowAwareBufferCopyPlan {
            copies,
            src_shadowed: any_src_shadowed,
            src_guest_fallback: any_src_guest_fallback,
            dst_shadowed: dst_shadow.is_some(),
        })
    }

    /// Access the attached [`DeviceTimeline`], if wired.
    #[inline]
    pub(crate) fn device_timeline(&self) -> Option<&Arc<DeviceTimeline>> {
        self.core.device_timeline.get()
    }

    /// Override the bounded fence wait timeout used by [`Self::ensure_shadow`] (for tests and
    /// diagnostics).
    pub fn set_initial_fill_timeout(&self, timeout: Duration) {
        let ns = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
        self.core
            .initial_fill_timeout_ns
            .store(ns, Ordering::Release);
    }

    fn configured_initial_fill_timeout(&self) -> Duration {
        Duration::from_nanos(self.core.initial_fill_timeout_ns.load(Ordering::Acquire))
    }

    /// Monotonic generation counter bumped whenever a shadow entry is created, replaced, or
    /// evicted. Used to invalidate root-flush caches and GPU VA->BDA table snapshots.
    #[inline]
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.core.generation.load(Ordering::Acquire)
    }

    /// Lock-free fast check returning `true` when at least one shadow entry is live.
    #[inline]
    #[must_use]
    pub fn has_any(&self) -> bool {
        self.core.query.has_shadows.load(Ordering::Acquire)
    }

    /// Lock-free count of currently live shadowed slab entries (`#1064`).
    #[inline]
    #[must_use]
    pub fn live_slab_count(&self) -> usize {
        self.core.query.live_slab_count.load(Ordering::Acquire)
    }

    /// Look up the live shadow entry for `slab_id`, if any.
    #[must_use]
    pub fn get(&self, slab_id: BufferId) -> Option<Arc<ShadowArenaEntry>> {
        if !self.has_any() {
            return None;
        }
        let state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        state.entries.get(&slab_id).cloned()
    }

    /// Return `true` when a live shadow entry already exists for `slab_id` and matches its
    /// current `(guest_base, slab_size, slab_generation)` metadata in [`BufferAddressRegistry`].
    #[must_use]
    pub fn has_current_shadow(&self, slab_id: BufferId) -> bool {
        if !self.has_any() {
            return false;
        }
        let state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let Some(existing) = state.entries.get(&slab_id) else {
            return false;
        };
        let Some(raw) = self.core.buffer_addrs.lookup_backing_by_id(slab_id) else {
            return false;
        };
        existing.guest_base == raw.base
            && existing.slab_size == raw.size
            && existing.slab_generation == raw.seq
    }

    /// Return `true` when `subrange` still references the currently live shadow entry for
    /// `subrange.slab_id` with matching `entry_id` and a live chunk `subrange.chunk_buffer_id`
    /// covering `[subrange.chunk_offset .. subrange.chunk_offset + subrange.len)` (`#1046`).
    #[must_use]
    pub fn is_subrange_live(&self, subrange: &MutatingShadowSubrange) -> bool {
        if !self.has_any() {
            return false;
        }
        let state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let Some(entry) = state.entries.get(&subrange.slab_id) else {
            return false;
        };
        if entry.entry_id != subrange.entry_id {
            return false;
        }
        entry.chunks.iter().any(|c| {
            c.buffer_id == subrange.chunk_buffer_id
                && subrange
                    .chunk_offset
                    .checked_add(subrange.len)
                    .is_some_and(|end| end <= c.size)
        })
    }

    /// Snapshot all live shadow entries as a VA-table override map keyed by slab `BufferId`.
    ///
    /// Lock-free and allocation-free when no shadow entries exist.
    #[must_use]
    pub fn snapshot_va_overrides(&self) -> HashMap<BufferId, ShadowVaOverride> {
        if !self.has_any() {
            return HashMap::new();
        }
        let state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        state
            .entries
            .iter()
            .map(|(&id, entry)| (id, entry.to_va_override()))
            .collect()
    }

    /// Resolve a bound root descriptor referencing `slab_id` to its shadow `(bda, size, chunk_id)`.
    ///
    /// Fails closed with [`ShadowResolveError::CrossesChunkBoundary`] when `[offset, offset + size)`
    /// crosses a chunk boundary.
    pub fn resolve_root_descriptor(
        &self,
        slab_id: BufferId,
        orig_host_addr: u64,
        size: u64,
    ) -> Result<(u64, u64, BufferId), ShadowResolveError> {
        if !self.has_any() {
            return Err(ShadowResolveError::NotShadowed);
        }
        let state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let Some(entry) = state.entries.get(&slab_id) else {
            return Err(ShadowResolveError::NotShadowed);
        };
        entry.resolve_host_addr(orig_host_addr, size)
    }

    /// Locate a live shadowed slab whose original host BDA range contains `orig_host_addr`,
    /// returning `(slab_id, slab_offset, entry)` (`#1066`).
    #[must_use]
    pub fn find_by_slab_bda(
        &self,
        orig_host_addr: u64,
    ) -> Option<(BufferId, u64, Arc<ShadowArenaEntry>)> {
        if !self.has_any() {
            return None;
        }
        let state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        for entry in state.entries.values() {
            if let Some(end) = entry.slab_host_bda.checked_add(entry.total_bytes)
                && orig_host_addr >= entry.slab_host_bda
                && orig_host_addr < end
            {
                return Some((
                    entry.slab_id,
                    orig_host_addr - entry.slab_host_bda,
                    Arc::clone(entry),
                ));
            }
        }
        None
    }

    /// Resolve a raw host BDA during command-list replay when only `(address, size)` is retained.
    ///
    /// Classifies `[slab_offset, slab_offset + size)` against `SlabOwnershipMap`:
    /// - `AllGuest` -> `Ok(None)` (keep live guest BDA).
    /// - `AllShadow` -> `Ok(Some((shadow_bda, shadow_size)))`.
    /// - `Mixed` -> `Ok(Some((shadow_bda, shadow_size)))` (caller should promote gaps outside any
    ///   render pass when emitting replay commands).
    pub fn resolve_by_slab_bda(
        &self,
        orig_host_addr: u64,
        size: u64,
    ) -> Result<Option<(u64, u64)>, ShadowResolveError> {
        let Some((_, slab_offset, entry)) = self.find_by_slab_bda(orig_host_addr) else {
            return Ok(None);
        };
        let end = slab_offset.saturating_add(size);
        if entry.classify_range(slab_offset, end) == RangeClassification::AllGuest {
            return Ok(None);
        }
        let (bda, sz, _) = entry.resolve_range(slab_offset, size)?;
        Ok(Some((bda, sz)))
    }

    /// Ensure a retained GPU-only shadow arena exists for `slab_id`, allocating chunked
    /// `MemoryClass::Device` buffers at `host.features().max_buffer_bytes`, immediately submitting
    /// a one-way `CommandListKind::Copy` fill (`guest slab -> shadow chunks`) with a bounded fence
    /// wait, and revalidating `(guest_base, slab_size, slab_generation)` before publication.
    ///
    /// Must be called **outside** the command-list `recording` mutex. Never holds
    /// [`ShadowArenaOwner`] or [`BufferAddressRegistry`] locks across GPU buffer allocation or
    /// fence waits, and coordinates concurrent creation per `slab_id` without serializing distinct
    /// slabs.
    pub fn ensure_shadow(&self, slab_id: BufferId) -> GpuResult<ShadowArenaEnsureOutcome> {
        self.ensure_shadow_with_timeout(slab_id, self.configured_initial_fill_timeout())
    }

    /// Same as [`Self::ensure_shadow`] with an explicit bounded fence wait `timeout`.
    pub fn ensure_shadow_with_timeout(
        &self,
        slab_id: BufferId,
        timeout: Duration,
    ) -> GpuResult<ShadowArenaEnsureOutcome> {
        for _attempt in 0..3 {
            // Fast path: already shadowed at the current `(guest_base, slab_size, seq)`.
            {
                let state = self
                    .core
                    .query
                    .state
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                if state.retired_for_drop {
                    return Err(GpuError::DeviceLost);
                }
                let Some(raw) = self.core.buffer_addrs.lookup_backing_by_id(slab_id) else {
                    return Err(GpuError::InvalidHandle);
                };
                if raw.size == 0 {
                    return Err(GpuError::InvalidArgument("shadow slab has zero size"));
                }
                if let Some(existing) = state.entries.get(&slab_id)
                    && existing.guest_base == raw.base
                    && existing.slab_size == raw.size
                    && existing.slab_generation == raw.seq
                {
                    return Ok(ShadowArenaEnsureOutcome {
                        created_new: false,
                        refreshed: false,
                        entry: Arc::clone(existing),
                    });
                }
            }

            enum FlightRole {
                Leader(Arc<SlabInFlight>),
                Waiter(Arc<SlabInFlight>),
            }

            let role = {
                let mut map = self
                    .core
                    .in_flight
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                if let Some(existing) = map.get(&slab_id) {
                    FlightRole::Waiter(Arc::clone(existing))
                } else {
                    let slot = Arc::new(SlabInFlight {
                        state: Mutex::new(SlabInFlightState {
                            done: false,
                            result: None,
                        }),
                        cv: Condvar::new(),
                    });
                    map.insert(slab_id, Arc::clone(&slot));
                    FlightRole::Leader(slot)
                }
            };

            match role {
                FlightRole::Waiter(slot) => {
                    let res = {
                        let mut st = slot.state.lock().unwrap_or_else(|p| p.into_inner());
                        while !st.done {
                            st = slot.cv.wait(st).unwrap_or_else(|p| p.into_inner());
                        }
                        st.result.unwrap_or(Err(GpuError::InvalidHandle))
                    };
                    match res {
                        Ok(()) => continue,
                        Err(err) => return Err(err),
                    }
                }
                FlightRole::Leader(slot) => {
                    let guard = SingleFlightGuard {
                        core: &self.core,
                        slab_id,
                        slot,
                        completed: false,
                    };
                    let outcome = self.core.build_and_publish_shadow(slab_id, timeout);
                    guard.finish(outcome.as_ref().map(|_| ()).map_err(|&e| e));
                    return outcome;
                }
            }
        }
        Err(GpuError::InvalidHandle)
    }

    /// Evict the shadow entry for `slab_id` (if present), bump the generation counter so VA tables
    /// and root flushes observe the eviction, and retire all chunk buffers via
    /// [`DeferredBufferReaper`].
    pub fn evict_shadow(&self, slab_id: BufferId) -> bool {
        self.core.evict_shadow(slab_id)
    }

    /// Record an admitted mutating shadow root-descriptor subrange (bounded to
    /// [`MAX_RECORDED_MUTATING_SHADOW_SUBRANGES`] distinct `(slab_id, entry_id, slab_offset, len)`
    /// entries with `len <= MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES`) for `#1016`'s BVH
    /// validator.
    pub fn record_mutating_subrange(
        &self,
        slab_id: BufferId,
        orig_host_addr: u64,
        bound_size: u64,
    ) {
        let _ = self.record_and_resolve_mutating_subrange(slab_id, orig_host_addr, bound_size);
    }

    /// Resolve a mutating shadow root-descriptor subrange and record it in the arena-wide bounded
    /// list (deduplicated by `(slab_id, entry_id, slab_offset, len)` keeping the maximum clamped
    /// `allocation_len`).
    ///
    /// Always returns the resolved [`MutatingShadowSubrange`] when the slab/offset is valid — even
    /// after the arena-wide lifetime list reaches its cap — so per-command-list tracking in
    /// `#1016` remains exact for each submitted batch.
    pub(crate) fn record_and_resolve_mutating_subrange(
        &self,
        slab_id: BufferId,
        orig_host_addr: u64,
        bound_size: u64,
    ) -> Option<MutatingShadowSubrange> {
        if !self.has_any() {
            return None;
        }
        let mut state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let entry = state.entries.get(&slab_id)?;
        let entry_id = entry.entry_id;
        let slab_offset = orig_host_addr.checked_sub(entry.slab_host_bda)?;
        let chunk = entry.chunks.iter().find(|c| {
            slab_offset >= c.offset
                && c.offset
                    .checked_add(c.size)
                    .is_some_and(|end| slab_offset < end)
        })?;
        let chunk_buffer_id = chunk.buffer_id;
        let chunk_offset = slab_offset - chunk.offset;
        let max_len = (chunk.size - chunk_offset).min(MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES);
        let len = bound_size.min(max_len);
        if len == 0 {
            return None;
        }
        let remaining_allocation = entry
            .slab_size
            .min(entry.total_bytes)
            .saturating_sub(slab_offset);
        let allocation_len = bound_size.min(remaining_allocation).max(len);
        let subrange = MutatingShadowSubrange {
            slab_id,
            entry_id,
            chunk_buffer_id,
            slab_offset,
            chunk_offset,
            len,
            allocation_len,
        };
        push_or_merge_mutating_subrange(&mut state.mutating_subranges, subrange);
        Some(subrange)
    }

    /// Snapshot the bounded list of admitted mutating shadow subranges (`#1016`).
    #[must_use]
    pub fn recorded_mutating_subranges(&self) -> Vec<MutatingShadowSubrange> {
        let state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        state.mutating_subranges.clone()
    }

    /// Retire every retained shadow chunk buffer into [`DeferredBufferReaper`] so
    /// `DeviceState::drop` destroys them under its single `wait_idle()` quiesce pass.
    pub(crate) fn retire_all_for_device_drop(&self) {
        self.core.retire_all_for_device_drop();
    }

    /// Test helper holding the query state mutex to deterministically exercise VEH-safe
    /// lock-contention paths (`#1050`).
    #[cfg(test)]
    pub(crate) fn lock_query_state_for_test(&self) -> impl Drop + '_ {
        self.core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    }
}

impl Drop for ShadowArenaOwner {
    fn drop(&mut self) {
        self.core.retire_all_for_device_drop();
        unregister_active_shadow_arena(&self.core.query);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::mock::MockHost;

    #[test]
    fn record_mutating_subrange_captures_remaining_allocation_len() {
        let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let reaper = Arc::new(DeferredBufferReaper::new_detached());
        let owner = ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        );

        let slab_size: u64 = 256 * 1024; // 256 KiB (> 64 KiB readback cap)
        let slab_buf = host
            .create_buffer(
                &BufferDesc::new(
                    slab_size,
                    BufferUsage {
                        shader_read: true,
                        unordered_access: true,
                        copy_source: true,
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("create slab");
        let slab_bda = host.buffer_address(slab_buf).expect("slab bda");
        buffer_addrs.insert_uma_slab(0x4000_0000, slab_size, slab_buf);

        let outcome = owner.ensure_shadow(slab_buf).expect("ensure shadow");

        // 1. Bound span larger than the 64 KiB readback window but within the slab:
        //    `len` caps at 64 KiB, `allocation_len` preserves the full bound span (160 KiB).
        let sub_large = owner
            .record_and_resolve_mutating_subrange(slab_buf, slab_bda + 4096, 160 * 1024)
            .expect("large subrange");
        assert_eq!(sub_large.entry_id, outcome.entry.entry_id);
        assert_eq!(sub_large.slab_offset, 4096);
        assert_eq!(sub_large.len, MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES);
        assert_eq!(sub_large.allocation_len, 160 * 1024);
        assert!(sub_large.allocation_len >= sub_large.len);

        // 2. Bound span larger than remaining slab bytes clamps `allocation_len` to remaining slab.
        let sub_clamped = owner
            .record_and_resolve_mutating_subrange(slab_buf, slab_bda + 128 * 1024, 512 * 1024)
            .expect("clamped subrange");
        assert_eq!(sub_clamped.slab_offset, 128 * 1024);
        assert_eq!(sub_clamped.len, MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES);
        assert_eq!(sub_clamped.allocation_len, slab_size - 128 * 1024);

        // 3. Bound span smaller than 64 KiB: both `len` and `allocation_len` equal bound span.
        let sub_small = owner
            .record_and_resolve_mutating_subrange(slab_buf, slab_bda + 8192, 2048)
            .expect("small subrange");
        assert_eq!(sub_small.len, 2048);
        assert_eq!(sub_small.allocation_len, 2048);

        // 4. Same canonical `(slab_id, entry_id, slab_offset, len)` with a larger `allocation_len`
        //    merges in place keeping max `allocation_len` (no double-counting).
        let sub_diff_alloc = owner
            .record_and_resolve_mutating_subrange(slab_buf, slab_bda + 4096, 200 * 1024)
            .expect("merged allocation_len subrange");
        assert_eq!(
            sub_diff_alloc.len,
            MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES
        );
        assert_eq!(sub_diff_alloc.allocation_len, 200 * 1024);

        let recorded = owner.recorded_mutating_subranges();
        assert_eq!(recorded.len(), 3);
        assert_eq!(recorded[0], sub_diff_alloc);
        assert_eq!(recorded[1], sub_clamped);
        assert_eq!(recorded[2], sub_small);

        host.destroy_buffer(slab_buf);
    }
}
