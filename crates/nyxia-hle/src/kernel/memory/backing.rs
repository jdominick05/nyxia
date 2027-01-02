use std::collections::BTreeMap;

/// Single validated, coalesced Xbox GPU virtual-memory page mapping operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhysicalPageMappingOp {
    /// Alias `byte_len` bytes from `[backing_va .. backing_va + byte_len)` into
    /// `[dest_va .. dest_va + byte_len)`.
    Map {
        /// 64 KiB-aligned destination `MEM_PHYSICAL` guest virtual address.
        dest_va: u64,
        /// 64 KiB-aligned source `MEM_PHYSICAL` backing virtual address.
        backing_va: u64,
        /// Non-zero byte length (multiple of 64 KiB).
        byte_len: u64,
    },
    /// Unmap `byte_len` bytes at `[dest_va .. dest_va + byte_len)` while preserving
    /// the underlying `MEM_PHYSICAL` reservation.
    Unmap {
        /// 64 KiB-aligned destination `MEM_PHYSICAL` guest virtual address.
        dest_va: u64,
        /// Non-zero byte length (multiple of 64 KiB).
        byte_len: u64,
    },
}

/// Result of attempting a validated batch of Xbox GPU virtual-memory page mapping operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhysicalPageMappingOutcome {
    /// Every operation in the batch succeeded.
    Applied,
    /// Phase-1 validation rejected the batch before any mutation because a destination range
    /// overlapped an active guest virtual-memory pin (may be transient).
    OverlappingPin,
    /// Validation or host OS mapping failed for a non-pin reason.
    Failed,
}

/// Result of resolving a guest virtual address range `[va .. va + size)` through live
/// `UpdatePageMappingsX` physical-page aliases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackingAlias {
    /// No byte of `[va .. va + size)` overlaps any live `UpdatePageMappingsX` alias destination
    /// (regular memory, static `MEM_PHYSICAL`, or unmapped outside tracked aliases).
    NotAliased,
    /// The entire `[va .. va + size)` lies within a single contiguous `UpdatePageMappingsX`
    /// destination run aliasing `[backing_va .. backing_va + size)` inside a stable physical
    /// backing pool, and that backing range is not itself an active alias destination.
    ContiguousBacking {
        /// Corresponding guest virtual address in the stable physical backing pool.
        backing_va: u64,
    },
    /// `[va .. va + size)` overlaps at least one live `UpdatePageMappingsX` alias destination
    /// (or chains through another aliased destination), so it cannot be covered by a single
    /// contiguous stable backing run.
    NonContiguousOrUnmapped,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BackingAliasRun {
    /// Non-zero byte length of this contiguous alias run.
    pub(super) len: u64,
    /// Corresponding backing-pool guest virtual address for `dest_start`.
    pub(super) backing_start: u64,
}

/// Power-of-two upper-bound size class for a non-zero interval length `len`.
///
/// Every `len` in bucket `c` satisfies `len <= class_max_len(c)` (and `len > class_max_len(c - 1)`
/// for `c > 0`), so backing-range queries bound their lower scan key tightly per size class even
/// when unrelated giant aliases coexist with many small ones.
#[inline]
fn len_class(len: u64) -> u8 {
    (u64::BITS - (len - 1).leading_zeros()) as u8
}

/// Inclusive maximum byte length stored in [`len_class`] bucket `class`.
#[inline]
fn class_max_len(class: u8) -> u64 {
    if class >= 64 { u64::MAX } else { 1u64 << class }
}

/// Coalescing interval map tracking live `UpdatePageMappingsX` `[dest_start .. dest_end) ->
/// backing_start` physical-page aliases.
///
/// Invariants:
/// - Every entry `(dest_start, BackingAliasRun { len, backing_start })` satisfies `len > 0`,
///   `dest_start.checked_add(len).is_some()`, and `backing_start.checked_add(len).is_some()`.
/// - All destination intervals `[dest_start .. dest_start + len)` are pairwise disjoint.
/// - Adjacent entries `(d1, r1)` and `(d2, r2)` with `d1 + r1.len == d2` never satisfy
///   `r1.backing_start + r1.len == r2.backing_start` (such runs are always coalesced).
/// - `backing_buckets` mirrors `entries` 1-to-1 partitioned by [`len_class`], keyed by
///   `(backing_start, dest_start) -> len` (supporting multiple destinations aliasing the same
///   backing VA). Only non-empty buckets are kept.
/// - When `entries` is non-empty, `min_dest` is the minimum `dest_start` and `max_dest_end` is the
///   maximum `dest_start + len`.
#[derive(Debug, Default)]
pub(super) struct BackingAliasTable {
    pub(super) entries: BTreeMap<u64, BackingAliasRun>,
    backing_buckets: Vec<(u8, BTreeMap<(u64, u64), u64>)>,
    min_dest: u64,
    max_dest_end: u64,
}

impl BackingAliasTable {
    fn insert_backing_index(&mut self, dest_start: u64, run: BackingAliasRun) {
        let class = len_class(run.len);
        match self
            .backing_buckets
            .binary_search_by_key(&class, |&(c, _)| c)
        {
            Ok(idx) => {
                self.backing_buckets[idx]
                    .1
                    .insert((run.backing_start, dest_start), run.len);
            }
            Err(idx) => {
                let mut map = BTreeMap::new();
                map.insert((run.backing_start, dest_start), run.len);
                self.backing_buckets.insert(idx, (class, map));
            }
        }
    }

    fn remove_backing_index(&mut self, dest_start: u64, run: BackingAliasRun) {
        let class = len_class(run.len);
        if let Ok(idx) = self
            .backing_buckets
            .binary_search_by_key(&class, |&(c, _)| c)
        {
            let removed = self.backing_buckets[idx]
                .1
                .remove(&(run.backing_start, dest_start));
            debug_assert_eq!(removed, Some(run.len));
            if self.backing_buckets[idx].1.is_empty() {
                self.backing_buckets.remove(idx);
            }
        } else {
            debug_assert!(false, "backing_buckets missing class {class}");
        }
    }

    fn insert_entry(&mut self, dest_start: u64, run: BackingAliasRun) {
        debug_assert!(run.len > 0);
        debug_assert!(!self.entries.contains_key(&dest_start));
        let dest_end = dest_start.saturating_add(run.len);
        if self.entries.is_empty() {
            self.min_dest = dest_start;
            self.max_dest_end = dest_end;
        } else {
            if dest_start < self.min_dest {
                self.min_dest = dest_start;
            }
            if dest_end > self.max_dest_end {
                self.max_dest_end = dest_end;
            }
        }
        self.entries.insert(dest_start, run);
        self.insert_backing_index(dest_start, run);
    }

    fn remove_entry(&mut self, dest_start: u64) -> Option<BackingAliasRun> {
        let run = self.entries.remove(&dest_start)?;
        self.remove_backing_index(dest_start, run);
        if self.entries.is_empty() {
            self.min_dest = u64::MAX;
            self.max_dest_end = 0;
        } else {
            if dest_start == self.min_dest {
                self.min_dest = self.entries.first_key_value().map_or(u64::MAX, |(&d, _)| d);
            }
            if dest_start.saturating_add(run.len) == self.max_dest_end {
                self.max_dest_end = self
                    .entries
                    .last_key_value()
                    .map_or(0, |(&d, r)| d.saturating_add(r.len));
            }
        }
        Some(run)
    }

    /// Remove and split any tracked alias intervals whose destination overlaps
    /// `[range_start .. range_end)`. Returns `true` if any interval was modified or removed.
    pub(super) fn remove_dest_range(&mut self, range_start: u64, range_end: u64) -> bool {
        if range_start >= range_end
            || self.entries.is_empty()
            || range_start >= self.max_dest_end
            || range_end <= self.min_dest
        {
            return false;
        }
        let mut overlapping: Vec<(u64, BackingAliasRun)> = Vec::new();
        if let Some((&prev_start, &prev_run)) = self.entries.range(..range_start).next_back()
            && prev_start.saturating_add(prev_run.len) > range_start
        {
            overlapping.push((prev_start, prev_run));
        }
        for (&start, &run) in self.entries.range(range_start..range_end) {
            overlapping.push((start, run));
        }
        let changed = !overlapping.is_empty();
        for (start, run) in overlapping {
            self.remove_entry(start);
            let end = start.saturating_add(run.len);
            if start < range_start {
                self.insert_entry(
                    start,
                    BackingAliasRun {
                        len: range_start - start,
                        backing_start: run.backing_start,
                    },
                );
            }
            if end > range_end {
                let delta = range_end - start;
                self.insert_entry(
                    range_end,
                    BackingAliasRun {
                        len: end - range_end,
                        backing_start: run.backing_start.saturating_add(delta),
                    },
                );
            }
        }
        changed
    }

    /// Remove and split any tracked alias intervals whose backing range overlaps
    /// `[range_start .. range_end)`. Returns `true` if any interval was modified or removed.
    ///
    /// Called on backing-side teardown/overwrite (`VirtualFree`, `MEM_DECOMMIT`,
    /// `XMemUnmapPhysicalPages`, `XMemMapPhysicalPages`) so freed-and-reused backing VAs never
    /// silently re-alias stale destinations.
    pub(super) fn remove_backing_range(&mut self, range_start: u64, range_end: u64) -> bool {
        if range_start >= range_end || self.entries.is_empty() {
            return false;
        }
        let mut affected: Vec<(u64, BackingAliasRun)> = Vec::new();
        for &(class, ref map) in &self.backing_buckets {
            let max_len = class_max_len(class);
            let min_b_start = range_start.saturating_sub(max_len.saturating_sub(1));
            for (&(b_start, dest_start), &len) in map.range((min_b_start, 0)..(range_end, 0)) {
                if b_start.saturating_add(len) > range_start {
                    affected.push((
                        dest_start,
                        BackingAliasRun {
                            len,
                            backing_start: b_start,
                        },
                    ));
                }
            }
        }
        let changed = !affected.is_empty();
        for (dest_start, run) in affected {
            self.remove_entry(dest_start);
            let b_start = run.backing_start;
            let b_end = b_start.saturating_add(run.len);
            let ov_start = b_start.max(range_start);
            let ov_end = b_end.min(range_end);
            if ov_start > b_start {
                self.insert_entry(
                    dest_start,
                    BackingAliasRun {
                        len: ov_start - b_start,
                        backing_start: b_start,
                    },
                );
            }
            if ov_end < b_end {
                let delta = ov_end - b_start;
                self.insert_entry(
                    dest_start.saturating_add(delta),
                    BackingAliasRun {
                        len: b_end - ov_end,
                        backing_start: ov_end,
                    },
                );
            }
        }
        changed
    }

    /// Drop/split every alias interval whose destination OR backing range overlaps
    /// `[range_start .. range_end)`. Returns `true` if any interval was modified or removed.
    pub(super) fn clear_range(&mut self, range_start: u64, range_end: u64) -> bool {
        let dest_changed = self.remove_dest_range(range_start, range_end);
        let backing_changed = self.remove_backing_range(range_start, range_end);
        dest_changed || backing_changed
    }

    /// Insert `[dest_start .. dest_start + len) -> backing_start`, replacing any overlapping
    /// destination intervals and coalescing contiguous left/right neighbors.
    pub(super) fn insert_and_coalesce(&mut self, dest_start: u64, backing_start: u64, len: u64) {
        if len == 0 {
            return;
        }
        let Some(dest_end) = dest_start.checked_add(len) else {
            return;
        };
        if backing_start.checked_add(len).is_none() {
            return;
        }
        self.remove_dest_range(dest_start, dest_end);

        let mut merged_dest = dest_start;
        let mut merged_backing = backing_start;
        let mut merged_len = len;

        if let Some((&prev_dest, &prev_run)) = self.entries.range(..merged_dest).next_back()
            && prev_dest.checked_add(prev_run.len) == Some(merged_dest)
            && prev_run.backing_start.checked_add(prev_run.len) == Some(merged_backing)
        {
            self.remove_entry(prev_dest);
            merged_dest = prev_dest;
            merged_backing = prev_run.backing_start;
            merged_len = prev_run.len.saturating_add(merged_len);
        }

        if let Some(merged_end) = merged_dest.checked_add(merged_len)
            && let Some((&next_dest, &next_run)) = self.entries.range(merged_end..).next()
            && next_dest == merged_end
            && merged_backing.checked_add(merged_len) == Some(next_run.backing_start)
        {
            self.remove_entry(next_dest);
            merged_len = merged_len.saturating_add(next_run.len);
        }

        self.insert_entry(
            merged_dest,
            BackingAliasRun {
                len: merged_len,
                backing_start: merged_backing,
            },
        );
    }

    /// Return `true` if any active alias destination interval overlaps `[start .. end)`.
    #[inline]
    fn has_overlapping_dest(&self, start: u64, end: u64) -> bool {
        if start >= end
            || self.entries.is_empty()
            || start >= self.max_dest_end
            || end <= self.min_dest
        {
            return false;
        }
        self.entries
            .range(..end)
            .next_back()
            .is_some_and(|(&d, run)| d.saturating_add(run.len) > start)
    }

    /// Resolve `[va .. va + size)` through live destination -> backing alias intervals.
    pub(super) fn resolve(&self, va: u64, size: u64) -> BackingAlias {
        if va == 0 || size == 0 || self.entries.is_empty() || va >= self.max_dest_end {
            return BackingAlias::NotAliased;
        }
        let Some(end) = va.checked_add(size) else {
            let overlaps = self
                .entries
                .range(..=va)
                .next_back()
                .is_some_and(|(&d, r)| d.saturating_add(r.len) > va)
                || self.entries.range(va..).next().is_some();
            return if overlaps {
                BackingAlias::NonContiguousOrUnmapped
            } else {
                BackingAlias::NotAliased
            };
        };
        if end <= self.min_dest {
            return BackingAlias::NotAliased;
        }
        let Some((&dest_start, &run)) = self.entries.range(..end).next_back() else {
            return BackingAlias::NotAliased;
        };
        let dest_end = dest_start.saturating_add(run.len);
        if dest_end <= va {
            return BackingAlias::NotAliased;
        }
        if va < dest_start || end > dest_end {
            return BackingAlias::NonContiguousOrUnmapped;
        }
        let offset = va - dest_start;
        let Some(backing_va) = run.backing_start.checked_add(offset) else {
            return BackingAlias::NonContiguousOrUnmapped;
        };
        let Some(backing_end) = backing_va.checked_add(size) else {
            return BackingAlias::NonContiguousOrUnmapped;
        };
        // Reject chained aliases where the resolved backing range is itself an active
        // `UpdatePageMappingsX` destination, ensuring pins land only on stable pool VAs.
        if self.has_overlapping_dest(backing_va, backing_end) {
            return BackingAlias::NonContiguousOrUnmapped;
        }
        BackingAlias::ContiguousBacking { backing_va }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_invariants(table: &BackingAliasTable) {
        if table.entries.is_empty() {
            assert!(table.backing_buckets.is_empty());
            assert_eq!(table.max_dest_end, 0);
            return;
        }
        let (&first_d, _) = table.entries.first_key_value().unwrap();
        let (&last_d, last_r) = table.entries.last_key_value().unwrap();
        assert_eq!(table.min_dest, first_d);
        assert_eq!(table.max_dest_end, last_d.saturating_add(last_r.len));

        let mut prev: Option<(u64, BackingAliasRun)> = None;
        let mut indexed = 0usize;
        for (&d, &r) in &table.entries {
            assert!(r.len > 0);
            assert!(d.checked_add(r.len).is_some());
            assert!(r.backing_start.checked_add(r.len).is_some());
            if let Some((pd, pr)) = prev {
                let pend = pd + pr.len;
                assert!(
                    pend <= d,
                    "overlapping dest entries: {pd:#x}..{pend:#x} vs {d:#x}"
                );
                if pend == d {
                    assert_ne!(
                        pr.backing_start + pr.len,
                        r.backing_start,
                        "uncoalesced adjacent entries at {d:#x}"
                    );
                }
            }
            let class = len_class(r.len);
            let bidx = table
                .backing_buckets
                .binary_search_by_key(&class, |&(c, _)| c)
                .expect("bucket exists");
            assert_eq!(
                table.backing_buckets[bidx].1.get(&(r.backing_start, d)),
                Some(&r.len)
            );
            indexed += 1;
            prev = Some((d, r));
        }
        let mut bucket_total = 0usize;
        let mut prev_class: Option<u8> = None;
        for &(c, ref map) in &table.backing_buckets {
            assert!(!map.is_empty(), "empty bucket {c} must be removed");
            if let Some(pc) = prev_class {
                assert!(pc < c, "buckets must stay strictly sorted");
            }
            for (&(b_start, dest_start), &len) in map {
                assert_eq!(len_class(len), c);
                let run = table
                    .entries
                    .get(&dest_start)
                    .copied()
                    .expect("entry exists");
                assert_eq!(run.backing_start, b_start);
                assert_eq!(run.len, len);
            }
            bucket_total += map.len();
            prev_class = Some(c);
        }
        assert_eq!(bucket_total, indexed);
    }

    fn linear_remove_backing(
        ref_map: &mut BTreeMap<u64, BackingAliasRun>,
        range_start: u64,
        range_end: u64,
    ) -> bool {
        if range_start >= range_end || ref_map.is_empty() {
            return false;
        }
        let affected: Vec<(u64, BackingAliasRun)> = ref_map
            .iter()
            .filter_map(|(&d, &r)| {
                let b_start = r.backing_start;
                let b_end = b_start.saturating_add(r.len);
                (b_start < range_end && b_end > range_start).then_some((d, r))
            })
            .collect();
        let changed = !affected.is_empty();
        for (d, r) in affected {
            ref_map.remove(&d);
            let b_start = r.backing_start;
            let b_end = b_start.saturating_add(r.len);
            let ov_start = b_start.max(range_start);
            let ov_end = b_end.min(range_end);
            if ov_start > b_start {
                ref_map.insert(
                    d,
                    BackingAliasRun {
                        len: ov_start - b_start,
                        backing_start: b_start,
                    },
                );
            }
            if ov_end < b_end {
                let delta = ov_end - b_start;
                ref_map.insert(
                    d.saturating_add(delta),
                    BackingAliasRun {
                        len: b_end - ov_end,
                        backing_start: ov_end,
                    },
                );
            }
        }
        changed
    }

    fn linear_remove_dest(
        ref_map: &mut BTreeMap<u64, BackingAliasRun>,
        range_start: u64,
        range_end: u64,
    ) -> bool {
        if range_start >= range_end || ref_map.is_empty() {
            return false;
        }
        let overlapping: Vec<(u64, BackingAliasRun)> = ref_map
            .iter()
            .filter_map(|(&d, &r)| {
                (d < range_end && d.saturating_add(r.len) > range_start).then_some((d, r))
            })
            .collect();
        let changed = !overlapping.is_empty();
        for (d, r) in overlapping {
            ref_map.remove(&d);
            let end = d.saturating_add(r.len);
            if d < range_start {
                ref_map.insert(
                    d,
                    BackingAliasRun {
                        len: range_start - d,
                        backing_start: r.backing_start,
                    },
                );
            }
            if end > range_end {
                let delta = range_end - d;
                ref_map.insert(
                    range_end,
                    BackingAliasRun {
                        len: end - range_end,
                        backing_start: r.backing_start.saturating_add(delta),
                    },
                );
            }
        }
        changed
    }

    fn linear_insert(
        ref_map: &mut BTreeMap<u64, BackingAliasRun>,
        dest_start: u64,
        backing_start: u64,
        len: u64,
    ) {
        if len == 0
            || dest_start.checked_add(len).is_none()
            || backing_start.checked_add(len).is_none()
        {
            return;
        }
        linear_remove_dest(ref_map, dest_start, dest_start + len);
        let mut md = dest_start;
        let mut mb = backing_start;
        let mut ml = len;
        if let Some((&pd, &pr)) = ref_map.range(..md).next_back()
            && pd.checked_add(pr.len) == Some(md)
            && pr.backing_start.checked_add(pr.len) == Some(mb)
        {
            ref_map.remove(&pd);
            md = pd;
            mb = pr.backing_start;
            ml += pr.len;
        }
        if let Some((&nd, &nr)) = ref_map.range(md + ml..).next()
            && nd == md + ml
            && mb.checked_add(ml) == Some(nr.backing_start)
        {
            ref_map.remove(&nd);
            ml += nr.len;
        }
        ref_map.insert(
            md,
            BackingAliasRun {
                len: ml,
                backing_start: mb,
            },
        );
    }

    #[test]
    fn len_class_and_max_len_boundaries() {
        for len in [
            1u64,
            2,
            3,
            4,
            5,
            65_535,
            65_536,
            65_537,
            (1 << 24),
            (1 << 24) + 1,
            u64::MAX - 1,
            u64::MAX,
        ] {
            let c = len_class(len);
            let max_len = class_max_len(c);
            assert!(len <= max_len, "len={len} class={c} max_len={max_len}");
            if c > 0 {
                assert!(
                    len > class_max_len(c - 1),
                    "len={len} class={c} prev_max={}",
                    class_max_len(c - 1)
                );
            }
        }
    }

    #[test]
    fn indexed_table_matches_linear_reference_across_aliases_splits_and_coalescing() {
        const PAGE: u64 = 0x1_0000;
        let mut table = BackingAliasTable::default();
        let mut ref_map: BTreeMap<u64, BackingAliasRun> = BTreeMap::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let dest_bases = [0x1000_0000u64, 0x2000_0000, 0x3000_0000];
        let backing_base = 0x8000_0000u64;

        for step in 0..2000usize {
            let op = next() % 10;
            let dest_base = dest_bases[(next() as usize) % dest_bases.len()];
            let d_page = next() % 32;
            let b_page = next() % 24;
            let len_pages = if step % 29 == 0 {
                // Mix in a large multi-bucket run periodically.
                1 + (next() % 16) * 16
            } else {
                1 + (next() % 6)
            };
            let d_start = dest_base + d_page * PAGE;
            let b_start = backing_base + b_page * PAGE;
            let len = len_pages * PAGE;

            match op {
                0..=4 => {
                    // Occasional chained alias onto another dest range.
                    let src = if next() % 7 == 0 {
                        dest_bases[0] + (next() % 16) * PAGE
                    } else {
                        b_start
                    };
                    table.insert_and_coalesce(d_start, src, len);
                    linear_insert(&mut ref_map, d_start, src, len);
                }
                5..=6 => {
                    let got = table.remove_backing_range(b_start, b_start + len);
                    let expected = linear_remove_backing(&mut ref_map, b_start, b_start + len);
                    assert_eq!(
                        got, expected,
                        "remove_backing_range mismatch at step {step}"
                    );
                }
                7 => {
                    let got = table.remove_dest_range(d_start, d_start + len);
                    let expected = linear_remove_dest(&mut ref_map, d_start, d_start + len);
                    assert_eq!(got, expected, "remove_dest_range mismatch at step {step}");
                }
                _ => {
                    let start = if next() % 2 == 0 { b_start } else { d_start };
                    let got = table.clear_range(start, start + len);
                    let d_ch = linear_remove_dest(&mut ref_map, start, start + len);
                    let b_ch = linear_remove_backing(&mut ref_map, start, start + len);
                    assert_eq!(got, d_ch || b_ch, "clear_range mismatch at step {step}");
                }
            }
            assert_eq!(table.entries, ref_map, "entries mismatch at step {step}");
            assert_invariants(&table);

            // Spot-check resolve bounds fast path including below min_dest and above max_dest_end.
            assert_eq!(table.resolve(0x0001_0000, PAGE), BackingAlias::NotAliased);
            assert_eq!(table.resolve(0xF000_0000, PAGE), BackingAlias::NotAliased);
            if let Some((&d, &r)) = table.entries.iter().next() {
                let expected =
                    if table
                        .entries
                        .range(..r.backing_start + r.len)
                        .any(|(&od, or_)| {
                            od < r.backing_start + r.len && od + or_.len > r.backing_start
                        })
                    {
                        BackingAlias::NonContiguousOrUnmapped
                    } else {
                        BackingAlias::ContiguousBacking {
                            backing_va: r.backing_start,
                        }
                    };
                assert_eq!(table.resolve(d, r.len), expected);
            }
        }

        // Drain completely and verify empty fast-path state.
        table.clear_range(0, u64::MAX);
        assert!(table.entries.is_empty());
        assert_invariants(&table);
    }

    #[test]
    fn remove_backing_range_handles_multiple_destinations_same_backing() {
        const PAGE: u64 = 0x1_0000;
        let mut table = BackingAliasTable::default();
        // Three destinations all aliasing overlapping regions of the same backing pool.
        table.insert_and_coalesce(0x1000_0000, 0x8000_0000, 4 * PAGE);
        table.insert_and_coalesce(0x2000_0000, 0x8000_0000, 2 * PAGE);
        table.insert_and_coalesce(0x3000_0000, 0x8000_0000 + PAGE, 4 * PAGE);
        assert_invariants(&table);

        // Punch out backing page 1: splits dest 1 & 3, trims dest 2 to page 0.
        assert!(table.remove_backing_range(0x8000_0000 + PAGE, 0x8000_0000 + 2 * PAGE));
        assert_invariants(&table);

        assert_eq!(
            table.resolve(0x1000_0000, PAGE),
            BackingAlias::ContiguousBacking {
                backing_va: 0x8000_0000
            }
        );
        assert_eq!(
            table.resolve(0x1000_0000 + PAGE, PAGE),
            BackingAlias::NotAliased
        );
        assert_eq!(
            table.resolve(0x1000_0000 + 2 * PAGE, 2 * PAGE),
            BackingAlias::ContiguousBacking {
                backing_va: 0x8000_0000 + 2 * PAGE
            }
        );
        assert_eq!(
            table.resolve(0x2000_0000, PAGE),
            BackingAlias::ContiguousBacking {
                backing_va: 0x8000_0000
            }
        );
        assert_eq!(
            table.resolve(0x2000_0000 + PAGE, PAGE),
            BackingAlias::NotAliased
        );
        assert_eq!(table.resolve(0x3000_0000, PAGE), BackingAlias::NotAliased);
        assert_eq!(
            table.resolve(0x3000_0000 + PAGE, 3 * PAGE),
            BackingAlias::ContiguousBacking {
                backing_va: 0x8000_0000 + 2 * PAGE
            }
        );
    }
}
