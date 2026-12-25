use std::collections::BTreeMap;

/// Result of attempting a physical-page map or unmap against a guest virtual range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PhysicalMapTargetOutcome {
    /// Range belongs to a `MEM_PHYSICAL` reservation and the operation succeeded.
    Mapped,
    /// Range belongs to a non-`MEM_PHYSICAL` reservation (caller may use fallback).
    NotPhysical,
    /// Range is unmapped, pinned, misaligned, or the host OS call failed.
    Failed,
}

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

/// Coalescing interval map tracking live `UpdatePageMappingsX` `[dest_start .. dest_end) ->
/// backing_start` physical-page aliases.
///
/// Invariants:
/// - Every entry `(dest_start, BackingAliasRun { len, backing_start })` satisfies `len > 0`,
///   `dest_start.checked_add(len).is_some()`, and `backing_start.checked_add(len).is_some()`.
/// - All destination intervals `[dest_start .. dest_start + len)` are pairwise disjoint.
/// - Adjacent entries `(d1, r1)` and `(d2, r2)` with `d1 + r1.len == d2` never satisfy
///   `r1.backing_start + r1.len == r2.backing_start` (such runs are always coalesced).
#[derive(Debug, Default)]
pub(super) struct BackingAliasTable {
    pub(super) entries: BTreeMap<u64, BackingAliasRun>,
}

impl BackingAliasTable {
    /// Remove and split any tracked alias intervals whose destination overlaps
    /// `[range_start .. range_end)`.
    pub(super) fn remove_dest_range(&mut self, range_start: u64, range_end: u64) {
        if range_start >= range_end || self.entries.is_empty() {
            return;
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
        for (start, run) in overlapping {
            self.entries.remove(&start);
            let end = start.saturating_add(run.len);
            if start < range_start {
                self.entries.insert(
                    start,
                    BackingAliasRun {
                        len: range_start - start,
                        backing_start: run.backing_start,
                    },
                );
            }
            if end > range_end {
                let delta = range_end - start;
                self.entries.insert(
                    range_end,
                    BackingAliasRun {
                        len: end - range_end,
                        backing_start: run.backing_start.saturating_add(delta),
                    },
                );
            }
        }
    }

    /// Remove and split any tracked alias intervals whose backing range overlaps
    /// `[range_start .. range_end)`.
    ///
    /// Called on backing-side teardown/overwrite (`VirtualFree`, `MEM_DECOMMIT`,
    /// `XMemUnmapPhysicalPages`, `XMemMapPhysicalPages`) so freed-and-reused backing VAs never
    /// silently re-alias stale destinations.
    pub(super) fn remove_backing_range(&mut self, range_start: u64, range_end: u64) {
        if range_start >= range_end || self.entries.is_empty() {
            return;
        }
        let affected: Vec<(u64, BackingAliasRun)> = self
            .entries
            .iter()
            .filter_map(|(&dest_start, &run)| {
                let b_start = run.backing_start;
                let b_end = b_start.saturating_add(run.len);
                (b_start < range_end && b_end > range_start).then_some((dest_start, run))
            })
            .collect();
        for (dest_start, run) in affected {
            self.entries.remove(&dest_start);
            let b_start = run.backing_start;
            let b_end = b_start.saturating_add(run.len);
            let ov_start = b_start.max(range_start);
            let ov_end = b_end.min(range_end);
            if ov_start > b_start {
                self.entries.insert(
                    dest_start,
                    BackingAliasRun {
                        len: ov_start - b_start,
                        backing_start: b_start,
                    },
                );
            }
            if ov_end < b_end {
                let delta = ov_end - b_start;
                self.entries.insert(
                    dest_start.saturating_add(delta),
                    BackingAliasRun {
                        len: b_end - ov_end,
                        backing_start: ov_end,
                    },
                );
            }
        }
    }

    /// Drop/split every alias interval whose destination OR backing range overlaps
    /// `[range_start .. range_end)`.
    pub(super) fn clear_range(&mut self, range_start: u64, range_end: u64) {
        self.remove_dest_range(range_start, range_end);
        self.remove_backing_range(range_start, range_end);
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
            merged_dest = prev_dest;
            merged_backing = prev_run.backing_start;
            merged_len = prev_run.len.saturating_add(merged_len);
        }

        if let Some(merged_end) = merged_dest.checked_add(merged_len)
            && let Some((&next_dest, &next_run)) = self.entries.range(merged_end..).next()
            && next_dest == merged_end
            && merged_backing.checked_add(merged_len) == Some(next_run.backing_start)
        {
            self.entries.remove(&next_dest);
            merged_len = merged_len.saturating_add(next_run.len);
        }

        self.entries.insert(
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
        if start >= end || self.entries.is_empty() {
            return false;
        }
        self.entries
            .range(..end)
            .next_back()
            .is_some_and(|(&d, run)| d.saturating_add(run.len) > start)
    }

    /// Resolve `[va .. va + size)` through live destination -> backing alias intervals.
    pub(super) fn resolve(&self, va: u64, size: u64) -> BackingAlias {
        if va == 0 || size == 0 || self.entries.is_empty() {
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
