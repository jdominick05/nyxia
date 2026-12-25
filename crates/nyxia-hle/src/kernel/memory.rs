//! Guest virtual memory tracking, run-length page state, pinning, and `Virtual*` methods.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, RwLock};

use nyxia_os::{
    ALLOCATION_GRANULARITY, MemoryProtection, PhysicalMapping, PhysicalSection, VirtualRegion,
};

use crate::error::{HleError, HleResult};

use super::{
    ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, ERROR_SUCCESS,
    KernelContext, MEM_COALESCE_PLACEHOLDERS, MEM_COMMIT, MEM_DECOMMIT, MEM_PHYSICAL,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE, PAGE_EXECUTE_READ,
    PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_NOCACHE,
    PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOMBINE, PAGE_WRITECOPY, set_last_error,
};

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

#[derive(Debug)]
pub(super) struct HostReservation {
    pub(super) region: VirtualRegion,
    pub(super) piece_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PageState {
    pub(super) committed: bool,
    pub(super) protection: u32,
}

impl PageState {
    pub(super) const UNCOMMITTED: Self = Self {
        committed: false,
        protection: PAGE_NOACCESS,
    };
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

#[derive(Debug, Clone)]
pub(super) struct PhysicalBackingRun {
    /// Length of this contiguous run in bytes (non-zero, multiple of 64 KiB).
    pub(super) len: usize,
    /// Shared anonymous backing section owning the physical pages.
    pub(super) section: Arc<PhysicalSection>,
    /// Byte offset inside `section` corresponding to this run's start VA (multiple of 64 KiB).
    pub(super) section_offset: u64,
}

#[derive(Debug)]
pub(super) struct GuestAllocation {
    pub(super) region: VirtualRegion,
    reservation_base: usize,
    pub(super) is_placeholder: bool,
    was_placeholder: bool,
    pub(super) is_physical: bool,
    xmem_flags: u64,
    pub(super) page_count: usize,
    /// Coalesced run-length map keyed by run start page index (`0 <= k < page_count`).
    ///
    /// Invariants:
    /// - When `page_count == 0`, `runs` is empty.
    /// - When `page_count > 0`, `0` is always a key, every key is `< page_count`,
    ///   and no two adjacent entries share the same [`PageState`].
    pub(super) runs: BTreeMap<usize, PageState>,
    /// Coalesced physical-section backing runs keyed by relative byte offset from
    /// `region.base()` (always 64 KiB-aligned, pairwise disjoint, coalesced when
    /// adjacent entries share the same `Arc<PhysicalSection>` and contiguous offset).
    pub(super) physical_runs: BTreeMap<usize, PhysicalBackingRun>,
    pub(super) page_size: usize,
}

impl GuestAllocation {
    pub(super) fn new_runs(page_count: usize, initial: PageState) -> BTreeMap<usize, PageState> {
        let mut runs = BTreeMap::new();
        if page_count > 0 {
            runs.insert(0, initial);
        }
        runs
    }

    pub(super) fn placeholder(
        region: VirtualRegion,
        reservation_base: usize,
        page_size: usize,
        xmem_flags: u64,
    ) -> Self {
        let page_count = region.size() / page_size;
        Self {
            region,
            reservation_base,
            is_placeholder: true,
            was_placeholder: false,
            is_physical: false,
            xmem_flags,
            page_count,
            runs: Self::new_runs(page_count, PageState::UNCOMMITTED),
            physical_runs: BTreeMap::new(),
            page_size,
        }
    }

    pub(super) fn contains(&self, addr: usize, size: usize) -> bool {
        let base = self.region.base();
        let Some(end) = addr.checked_add(size) else {
            return false;
        };
        addr >= base && end <= base + self.region.size()
    }

    /// Return `(start_idx, end_idx, state)` for the coalesced run covering `page_idx` in O(log R).
    pub(super) fn run_at(&self, page_idx: usize) -> (usize, usize, PageState) {
        debug_assert!(page_idx < self.page_count);
        let (&start, &state) = self
            .runs
            .range(..=page_idx)
            .next_back()
            .expect("non-empty GuestAllocation must contain a run covering page_idx");
        let end = self
            .runs
            .range((page_idx + 1)..)
            .next()
            .map_or(self.page_count, |(&next_start, _)| next_start);
        (start, end, state)
    }

    /// Set every page in `range` to `state`, maintaining run coalescing invariants.
    pub(super) fn set_range_state(&mut self, range: std::ops::Range<usize>, state: PageState) {
        if range.start >= range.end {
            return;
        }
        debug_assert!(range.end <= self.page_count);
        if range.end < self.page_count {
            let trailing_state = self.run_at(range.end).2;
            self.runs.entry(range.end).or_insert(trailing_state);
        }
        let to_remove: Vec<usize> = self
            .runs
            .range(range.start..range.end)
            .map(|(&k, _)| k)
            .collect();
        for k in to_remove {
            self.runs.remove(&k);
        }
        let pred_matches = self
            .runs
            .range(..range.start)
            .next_back()
            .is_some_and(|(_, &s)| s == state);
        if !pred_matches {
            self.runs.insert(range.start, state);
        }
        if range.end < self.page_count && self.runs.get(&range.end).copied() == Some(state) {
            self.runs.remove(&range.end);
        }
    }

    /// Update `protection` for every page in `range` while preserving each run's `committed` flag,
    /// coalescing any newly identical adjacent runs, and returning the old protection at `range.start`.
    pub(super) fn set_range_protection(
        &mut self,
        range: std::ops::Range<usize>,
        protection: u32,
    ) -> u32 {
        if range.start >= range.end {
            return if range.start < self.page_count {
                self.run_at(range.start).2.protection
            } else {
                PAGE_NOACCESS
            };
        }
        debug_assert!(range.end <= self.page_count);
        let old_start_state = self.run_at(range.start).2;
        let old_protection = old_start_state.protection;
        if range.end < self.page_count {
            let trailing_state = self.run_at(range.end).2;
            self.runs.entry(range.end).or_insert(trailing_state);
        }
        self.runs.entry(range.start).or_insert(old_start_state);

        let mut prev_state = self.runs.range(..range.start).next_back().map(|(_, &s)| s);
        let mut to_remove = Vec::new();
        for (&k, state) in self.runs.range_mut(range.start..range.end) {
            state.protection = protection;
            if prev_state == Some(*state) {
                to_remove.push(k);
            } else {
                prev_state = Some(*state);
            }
        }
        for k in to_remove {
            self.runs.remove(&k);
        }
        if range.end < self.page_count && prev_state == self.runs.get(&range.end).copied() {
            self.runs.remove(&range.end);
        }
        old_protection
    }

    /// Verify every run overlapping `range` is committed and CPU-readable in O(log R + touched runs).
    pub(super) fn is_range_committed_and_readable(&self, range: std::ops::Range<usize>) -> bool {
        self.is_range_committed_with(range, is_readable_win32_protection)
    }

    /// Verify every run overlapping `range` is committed and CPU-writable in O(log R + touched runs).
    pub(super) fn is_range_committed_and_writable(&self, range: std::ops::Range<usize>) -> bool {
        self.is_range_committed_with(range, is_writable_win32_protection)
    }

    pub(super) fn is_range_committed_with(
        &self,
        range: std::ops::Range<usize>,
        pred: fn(u32) -> bool,
    ) -> bool {
        if range.start >= range.end {
            return true;
        }
        debug_assert!(range.end <= self.page_count);
        let Some((_, &first_state)) = self.runs.range(..=range.start).next_back() else {
            return false;
        };
        if !first_state.committed || !pred(first_state.protection) {
            return false;
        }
        self.runs
            .range((range.start + 1)..range.end)
            .all(|(_, &state)| state.committed && pred(state.protection))
    }

    /// Return `true` if any run overlapping `range` is committed in O(log R + touched runs).
    pub(super) fn has_committed_in_range(&self, range: std::ops::Range<usize>) -> bool {
        if range.start >= range.end {
            return false;
        }
        debug_assert!(range.end <= self.page_count);
        if self
            .runs
            .range(..=range.start)
            .next_back()
            .is_some_and(|(_, &state)| state.committed)
        {
            return true;
        }
        self.runs
            .range((range.start + 1)..range.end)
            .any(|(_, &state)| state.committed)
    }

    pub(super) fn has_committed_pages(&self) -> bool {
        self.runs.values().any(|s| s.committed)
    }

    pub(super) fn reset_uncommitted(&mut self) {
        self.runs = Self::new_runs(self.page_count, PageState::UNCOMMITTED);
        self.physical_runs.clear();
    }

    /// Remove and split any tracked physical backing runs overlapping `[range_start, range_end)`.
    pub(super) fn clear_physical_range(&mut self, range_start: usize, range_end: usize) {
        if range_start >= range_end || self.physical_runs.is_empty() {
            return;
        }
        let mut overlapping: Vec<(usize, PhysicalBackingRun)> = Vec::new();
        if let Some((&prev_start, prev_run)) = self.physical_runs.range(..range_start).next_back()
            && prev_start.saturating_add(prev_run.len) > range_start
        {
            overlapping.push((prev_start, prev_run.clone()));
        }
        for (&start, run) in self.physical_runs.range(range_start..range_end) {
            overlapping.push((start, run.clone()));
        }
        for (start, run) in overlapping {
            self.physical_runs.remove(&start);
            let end = start.saturating_add(run.len);
            if start < range_start {
                self.physical_runs.insert(
                    start,
                    PhysicalBackingRun {
                        len: range_start - start,
                        section: Arc::clone(&run.section),
                        section_offset: run.section_offset,
                    },
                );
            }
            if end > range_end {
                let delta = (range_end - start) as u64;
                self.physical_runs.insert(
                    range_end,
                    PhysicalBackingRun {
                        len: end - range_end,
                        section: run.section,
                        section_offset: run.section_offset.saturating_add(delta),
                    },
                );
            }
        }
    }

    /// Replace tracked physical backing runs in `[rel_offset, rel_offset + total_len)` with
    /// `runs` (each `run.va_offset` relative to `rel_offset`), coalescing adjacent runs.
    pub(super) fn set_physical_runs(
        &mut self,
        rel_offset: usize,
        total_len: usize,
        runs: &[PhysicalMapping],
    ) {
        let Some(range_end) = rel_offset.checked_add(total_len) else {
            return;
        };
        self.clear_physical_range(rel_offset, range_end);
        for run in runs {
            if run.len == 0 {
                continue;
            }
            let Some(key) = rel_offset.checked_add(run.va_offset) else {
                continue;
            };
            self.physical_runs.insert(
                key,
                PhysicalBackingRun {
                    len: run.len,
                    section: Arc::clone(&run.section),
                    section_offset: run.section_offset,
                },
            );
            self.coalesce_physical_run_at(key);
        }
    }

    fn coalesce_physical_run_at(&mut self, key: usize) {
        let Some(cur) = self.physical_runs.get(&key).cloned() else {
            return;
        };
        let mut merged_key = key;
        let mut merged = cur;

        if let Some((&prev_key, prev)) = self.physical_runs.range(..merged_key).next_back()
            && prev_key.checked_add(prev.len) == Some(merged_key)
            && Arc::ptr_eq(&prev.section, &merged.section)
            && prev.section_offset.checked_add(prev.len as u64) == Some(merged.section_offset)
        {
            merged = PhysicalBackingRun {
                len: prev.len + merged.len,
                section: Arc::clone(&prev.section),
                section_offset: prev.section_offset,
            };
            self.physical_runs.remove(&merged_key);
            merged_key = prev_key;
            self.physical_runs.insert(merged_key, merged.clone());
        }

        if let Some(merged_end) = merged_key.checked_add(merged.len)
            && let Some((&next_key, next)) = self.physical_runs.range(merged_end..).next()
            && next_key == merged_end
            && Arc::ptr_eq(&merged.section, &next.section)
            && merged.section_offset.checked_add(merged.len as u64) == Some(next.section_offset)
        {
            merged.len += next.len;
            self.physical_runs.remove(&next_key);
            self.physical_runs.insert(merged_key, merged);
        }
    }

    /// Resolve `[rel_offset, rel_offset + total_len)` into coalesced [`PhysicalMapping`] runs
    /// with `va_offset` relative to `rel_offset`.
    ///
    /// Returns `None` if this allocation is not `MEM_PHYSICAL`, is a placeholder, or if any
    /// page in the requested range is unmapped or unreadable.
    pub(super) fn resolve_physical_subrange(
        &self,
        rel_offset: usize,
        total_len: usize,
    ) -> Option<Vec<PhysicalMapping>> {
        if !self.is_physical
            || self.is_placeholder
            || total_len == 0
            || !rel_offset.is_multiple_of(ALLOCATION_GRANULARITY)
            || !total_len.is_multiple_of(ALLOCATION_GRANULARITY)
        {
            return None;
        }
        let end = rel_offset.checked_add(total_len)?;
        if end > self.region.size() {
            return None;
        }
        let first_page = rel_offset / self.page_size;
        let last_page = end / self.page_size;
        if !self.is_range_committed_and_readable(first_page..last_page) {
            return None;
        }
        let mut cursor = rel_offset;
        let mut out: Vec<PhysicalMapping> = Vec::new();
        while cursor < end {
            let (&run_start, run) = self.physical_runs.range(..=cursor).next_back()?;
            let run_end = run_start.checked_add(run.len)?;
            if run_end <= cursor {
                return None;
            }
            let slice_end = end.min(run_end);
            let slice_len = slice_end - cursor;
            let delta = (cursor - run_start) as u64;
            let sec_offset = run.section_offset.checked_add(delta)?;
            let va_offset = cursor - rel_offset;
            if let Some(last) = out.last_mut()
                && Arc::ptr_eq(&last.section, &run.section)
                && last.va_offset.checked_add(last.len) == Some(va_offset)
                && last.section_offset.checked_add(last.len as u64) == Some(sec_offset)
            {
                last.len += slice_len;
            } else {
                out.push(PhysicalMapping {
                    va_offset,
                    len: slice_len,
                    section: Arc::clone(&run.section),
                    section_offset: sec_offset,
                });
            }
            cursor = slice_end;
        }
        Some(out)
    }
}

pub(super) fn is_readable_win32_protection(protect: u32) -> bool {
    let base = protect & 0xFF;
    base != 0 && base != PAGE_NOACCESS && base != PAGE_EXECUTE && (protect & PAGE_GUARD) == 0
}

pub(super) fn is_writable_win32_protection(protect: u32) -> bool {
    matches!(
        protect & 0xFF,
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
    ) && (protect & PAGE_GUARD) == 0
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PinnedRange {
    pub(super) id: u64,
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) writable: bool,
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
    entries: BTreeMap<u64, BackingAliasRun>,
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

#[derive(Debug, Default)]
pub(super) struct VirtualMemoryState {
    pub(super) allocations: BTreeMap<usize, GuestAllocation>,
    pub(super) reservations: HashMap<usize, HostReservation>,
    pub(super) pinned_ranges: Vec<PinnedRange>,
    pub(super) next_pin_id: u64,
    pub(super) page_mapping_aliases: BackingAliasTable,
}

impl VirtualMemoryState {
    /// Locate the unique live allocation containing `[addr, addr + size)` in O(log N) time.
    ///
    /// Relies on the invariant that `allocations` is keyed by `alloc.region.base()` and all live
    /// allocation regions are pairwise disjoint.
    pub(super) fn find_containing(&self, addr: usize, size: usize) -> Option<&GuestAllocation> {
        let (&base, alloc) = self.allocations.range(..=addr).next_back()?;
        debug_assert_eq!(base, alloc.region.base());
        alloc.contains(addr, size).then_some(alloc)
    }

    fn has_overlapping_pin(&self, start: usize, end: usize) -> bool {
        self.pinned_ranges
            .iter()
            .any(|pin| start < pin.end && pin.start < end)
    }

    fn has_overlapping_writable_pin(&self, start: usize, end: usize) -> bool {
        self.pinned_ranges
            .iter()
            .any(|pin| pin.writable && start < pin.end && pin.start < end)
    }

    fn host_region_for(&self, reservation_base: usize) -> Option<VirtualRegion> {
        self.reservations.get(&reservation_base).map(|reservation| {
            VirtualRegion::from_raw(
                reservation.region.base(),
                reservation.region.size(),
                reservation.region.is_write_watched(),
            )
        })
    }

    fn insert_reservation_and_piece(&mut self, region: VirtualRegion, piece: GuestAllocation) {
        let host_base = region.base();
        self.reservations.insert(
            host_base,
            HostReservation {
                region,
                piece_count: 1,
            },
        );
        self.allocations.insert(piece.region.base(), piece);
    }

    fn remove_piece_and_release_if_last(
        &mut self,
        base: usize,
    ) -> Option<(GuestAllocation, Option<VirtualRegion>)> {
        let alloc = self.allocations.remove(&base)?;
        let reservation_base = alloc.reservation_base;
        let mut host_region_to_free = None;
        if let Some(reservation) = self.reservations.get_mut(&reservation_base) {
            reservation.piece_count = reservation.piece_count.saturating_sub(1);
            if reservation.piece_count == 0 {
                host_region_to_free = self
                    .reservations
                    .remove(&reservation_base)
                    .map(|reservation| reservation.region);
            }
        }
        Some((alloc, host_region_to_free))
    }
}

/// Lifetime guard pinning a committed, CPU-readable guest virtual-memory range against
/// `VirtualFree(MEM_DECOMMIT | MEM_RELEASE)` and `VirtualProtect` calls that revoke readability.
pub struct VirtualRangePin {
    state: Arc<RwLock<VirtualMemoryState>>,
    pin_id: u64,
}

impl Drop for VirtualRangePin {
    fn drop(&mut self) {
        let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard
            .pinned_ranges
            .iter()
            .position(|pin| pin.id == self.pin_id)
        {
            guard.pinned_ranges.swap_remove(pos);
        }
    }
}

/// Full geometry of the tracked guest `VirtualAlloc` allocation containing an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtualAllocationInfo {
    /// Base address returned by the guest `VirtualAlloc` (64 KiB-aligned).
    pub allocation_base: usize,
    /// Full reserved size of that allocation in bytes (64 KiB-aligned).
    pub allocation_size: usize,
    /// Base address of the contiguous same-commit/same-protection run containing the queried address.
    pub region_base: usize,
    /// Size in bytes of that contiguous run.
    pub region_size: usize,
    /// Whether the page containing the queried address is committed.
    pub committed: bool,
    /// Win32 page protection bits of the page containing the queried address.
    pub protection: u32,
    /// Whether the containing reservation was allocated with `MEM_PHYSICAL`.
    pub is_physical: bool,
}

impl KernelContext {
    /// Guest `VirtualAlloc` implementation backed by [`nyxia_os::HostMemory`].
    ///
    /// Returns the base virtual address on success, or `0` on failure.
    pub fn virtual_alloc(
        &self,
        addr: usize,
        size: usize,
        alloc_type: u32,
        win32_protect: u32,
    ) -> usize {
        if size == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(prot) = win32_to_memory_protection(win32_protect) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        let wants_reserve = (alloc_type & MEM_RESERVE) != 0;
        let wants_commit = (alloc_type & MEM_COMMIT) != 0;
        if !wants_reserve && !wants_commit {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }

        let page_size = self.memory.page_size();

        if wants_reserve || addr == 0 {
            let reserve_size = match align_up_usize(size, ALLOCATION_GRANULARITY) {
                Some(s) => s,
                None => {
                    set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    return 0;
                }
            };
            let hint = if addr != 0 { Some(addr) } else { None };
            let region = match self
                .memory
                .reserve_at(hint, reserve_size, ALLOCATION_GRANULARITY)
            {
                Ok(r) => r,
                Err(_) => {
                    set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    return 0;
                }
            };
            let base = region.base();
            let host_size = region.size();
            let write_watch = region.is_write_watched();
            let page_count = host_size / page_size;
            let mut piece = GuestAllocation {
                region: VirtualRegion::from_raw(base, host_size, write_watch),
                reservation_base: base,
                is_placeholder: false,
                was_placeholder: false,
                is_physical: false,
                xmem_flags: 0,
                page_count,
                runs: GuestAllocation::new_runs(page_count, PageState::UNCOMMITTED),
                physical_runs: BTreeMap::new(),
                page_size,
            };

            if wants_commit {
                let commit_size = match align_up_usize(size, page_size) {
                    Some(s) => s.min(host_size),
                    None => {
                        let _ = self.memory.free(region);
                        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                        return 0;
                    }
                };
                if self
                    .memory
                    .commit(&piece.region, 0, commit_size, prot)
                    .is_err()
                {
                    let _ = self.memory.free(region);
                    set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    return 0;
                }
                let committed_pages = commit_size / page_size;
                piece.set_range_state(
                    0..committed_pages,
                    PageState {
                        committed: true,
                        protection: win32_protect,
                    },
                );
            }

            let mut guard = self
                .virtual_memory
                .write()
                .unwrap_or_else(|e| e.into_inner());
            guard.insert_reservation_and_piece(region, piece);
            set_last_error(ERROR_SUCCESS);
            return base;
        }

        // Commit inside an existing guest reservation piece.
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let (target_base, reservation_base, page_start, page_end, is_placeholder) = {
            let Some(alloc) = guard.find_containing(addr, size) else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return 0;
            };
            let base = alloc.region.base();
            let page_start = align_down_usize(addr - base, alloc.page_size);
            let page_end = match align_up_usize((addr - base) + size, alloc.page_size) {
                Some(e) if e <= alloc.region.size() => e,
                _ => {
                    set_last_error(ERROR_INVALID_ADDRESS);
                    return 0;
                }
            };
            (
                base,
                alloc.reservation_base,
                page_start,
                page_end,
                alloc.is_placeholder,
            )
        };
        if is_placeholder {
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        }
        if (!is_readable_win32_protection(win32_protect)
            && guard.has_overlapping_pin(target_base + page_start, target_base + page_end))
            || (!is_writable_win32_protection(win32_protect)
                && guard
                    .has_overlapping_writable_pin(target_base + page_start, target_base + page_end))
        {
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        }
        let Some(host_region) = guard.host_region_for(reservation_base) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        };
        let host_offset = (target_base - reservation_base) + page_start;
        let commit_len = page_end - page_start;
        if self
            .memory
            .commit(&host_region, host_offset, commit_len, prot)
            .is_err()
        {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return 0;
        }
        let Some(alloc) = guard.allocations.get_mut(&target_base) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        };
        let first_idx = page_start / alloc.page_size;
        let last_idx = page_end / alloc.page_size;
        alloc.set_range_state(
            first_idx..last_idx,
            PageState {
                committed: true,
                protection: win32_protect,
            },
        );
        set_last_error(ERROR_SUCCESS);
        target_base + page_start
    }

    /// Reserve a placeholder address range for `XMemVirtualAlloc` with
    /// `MEM_RESERVE | MEM_RESERVE_PLACEHOLDER`.
    ///
    /// Placeholder pages are reserved and uncommitted (`PAGE_NOACCESS`) until replaced.
    pub fn virtual_alloc_placeholder(&self, addr: usize, size: usize, xmem_flags: u64) -> usize {
        if size == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if addr != 0 && !addr.is_multiple_of(ALLOCATION_GRANULARITY) {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(reserve_size) = align_up_usize(size, ALLOCATION_GRANULARITY) else {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return 0;
        };
        let hint = if addr != 0 { Some(addr) } else { None };
        let region =
            match self
                .memory
                .reserve_physical_at(hint, reserve_size, ALLOCATION_GRANULARITY)
            {
                Ok(region) => region,
                Err(_) => {
                    set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    return 0;
                }
            };
        let base = region.base();
        let host_size = region.size();
        let write_watch = region.is_write_watched();
        let page_size = self.memory.page_size();
        let piece = GuestAllocation::placeholder(
            VirtualRegion::from_raw(base, host_size, write_watch),
            base,
            page_size,
            xmem_flags,
        );
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        guard.insert_reservation_and_piece(region, piece);
        set_last_error(ERROR_SUCCESS);
        base
    }

    /// Reserve a `MEM_PHYSICAL` virtual address range suitable for real physical-page
    /// aliasing via `XMemMapPhysicalPages` / `XMemMapPhysicalPagesScatter`.
    ///
    /// Pages start reserved and uncommitted (`PAGE_NOACCESS`) until physical pages are mapped.
    pub fn virtual_alloc_physical(&self, addr: usize, size: usize, xmem_flags: u64) -> usize {
        if size == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        if addr != 0 && !addr.is_multiple_of(ALLOCATION_GRANULARITY) {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let Some(reserve_size) = align_up_usize(size, ALLOCATION_GRANULARITY) else {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return 0;
        };
        let hint = if addr != 0 { Some(addr) } else { None };
        let region =
            match self
                .memory
                .reserve_physical_at(hint, reserve_size, ALLOCATION_GRANULARITY)
            {
                Ok(region) => region,
                Err(_) => {
                    set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    return 0;
                }
            };
        let base = region.base();
        let host_size = region.size();
        let write_watch = region.is_write_watched();
        let page_size = self.memory.page_size();
        let page_count = host_size / page_size;
        let piece = GuestAllocation {
            region: VirtualRegion::from_raw(base, host_size, write_watch),
            reservation_base: base,
            is_placeholder: false,
            was_placeholder: false,
            is_physical: true,
            xmem_flags,
            page_count,
            runs: GuestAllocation::new_runs(page_count, PageState::UNCOMMITTED),
            physical_runs: BTreeMap::new(),
            page_size,
        };
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        guard.insert_reservation_and_piece(region, piece);
        set_last_error(ERROR_SUCCESS);
        base
    }

    /// Return `Some(true)` when `[addr, addr + size)` lies inside a `MEM_PHYSICAL` reservation,
    /// `Some(false)` for a regular reservation, or `None` when not contained in any live allocation.
    #[must_use]
    pub(crate) fn is_physical_range(&self, addr: usize, size: usize) -> Option<bool> {
        let guard = self
            .virtual_memory
            .read()
            .unwrap_or_else(|e| e.into_inner());
        guard
            .find_containing(addr, size)
            .map(|alloc| alloc.is_physical)
    }

    /// Map contiguous physical-section runs into `[addr, addr + total_len)`.
    ///
    /// Each entry's `va_offset` in `runs` is relative to `addr`.
    pub(crate) fn map_physical_runs(
        &self,
        addr: usize,
        total_len: usize,
        runs: &[PhysicalMapping],
    ) -> PhysicalMapTargetOutcome {
        if addr == 0
            || total_len == 0
            || !addr.is_multiple_of(ALLOCATION_GRANULARITY)
            || !total_len.is_multiple_of(ALLOCATION_GRANULARITY)
        {
            set_last_error(ERROR_INVALID_PARAMETER);
            return PhysicalMapTargetOutcome::Failed;
        }
        let Some(end) = addr.checked_add(total_len) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return PhysicalMapTargetOutcome::Failed;
        };
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let Some((base, reservation_base, is_physical, is_placeholder, page_size)) =
            guard.find_containing(addr, total_len).map(|a| {
                (
                    a.region.base(),
                    a.reservation_base,
                    a.is_physical,
                    a.is_placeholder,
                    a.page_size,
                )
            })
        else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return PhysicalMapTargetOutcome::Failed;
        };
        if !is_physical {
            return PhysicalMapTargetOutcome::NotPhysical;
        }
        if is_placeholder || guard.has_overlapping_pin(addr, end) {
            set_last_error(ERROR_INVALID_ADDRESS);
            return PhysicalMapTargetOutcome::Failed;
        }
        let Some(host_region) = guard.host_region_for(reservation_base) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return PhysicalMapTargetOutcome::Failed;
        };
        let rel_offset = addr - base;
        let host_offset = (base - reservation_base) + rel_offset;
        let host_runs: Vec<PhysicalMapping> = runs
            .iter()
            .map(|r| PhysicalMapping {
                va_offset: host_offset + r.va_offset,
                len: r.len,
                section: Arc::clone(&r.section),
                section_offset: r.section_offset,
            })
            .collect();
        if self
            .memory
            .map_physical_runs(&host_region, host_offset, total_len, &host_runs)
            .is_err()
        {
            set_last_error(ERROR_INVALID_ADDRESS);
            return PhysicalMapTargetOutcome::Failed;
        }
        let Some(alloc) = guard.allocations.get_mut(&base) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return PhysicalMapTargetOutcome::Failed;
        };
        let first_idx = rel_offset / page_size;
        let last_idx = (rel_offset + total_len) / page_size;
        alloc.set_range_state(first_idx..last_idx, PageState::UNCOMMITTED);
        for run in runs {
            let r_first = (rel_offset + run.va_offset) / page_size;
            let r_last = (rel_offset + run.va_offset + run.len) / page_size;
            alloc.set_range_state(
                r_first..r_last,
                PageState {
                    committed: true,
                    protection: PAGE_READWRITE,
                },
            );
        }
        alloc.set_physical_runs(rel_offset, total_len, runs);
        guard
            .page_mapping_aliases
            .clear_range(addr as u64, end as u64);
        set_last_error(ERROR_SUCCESS);
        PhysicalMapTargetOutcome::Mapped
    }

    /// Unmap physical-page views overlapping `[addr, addr + total_len)` while preserving
    /// the underlying `MEM_PHYSICAL` reservation.
    pub(crate) fn unmap_physical_range(
        &self,
        addr: usize,
        total_len: usize,
    ) -> PhysicalMapTargetOutcome {
        if addr == 0
            || total_len == 0
            || !addr.is_multiple_of(ALLOCATION_GRANULARITY)
            || !total_len.is_multiple_of(ALLOCATION_GRANULARITY)
        {
            set_last_error(ERROR_INVALID_PARAMETER);
            return PhysicalMapTargetOutcome::Failed;
        }
        let Some(end) = addr.checked_add(total_len) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return PhysicalMapTargetOutcome::Failed;
        };
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let Some((base, reservation_base, is_physical, is_placeholder, page_size)) =
            guard.find_containing(addr, total_len).map(|a| {
                (
                    a.region.base(),
                    a.reservation_base,
                    a.is_physical,
                    a.is_placeholder,
                    a.page_size,
                )
            })
        else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return PhysicalMapTargetOutcome::Failed;
        };
        if !is_physical {
            return PhysicalMapTargetOutcome::NotPhysical;
        }
        if is_placeholder || guard.has_overlapping_pin(addr, end) {
            set_last_error(ERROR_INVALID_ADDRESS);
            return PhysicalMapTargetOutcome::Failed;
        }
        let Some(host_region) = guard.host_region_for(reservation_base) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return PhysicalMapTargetOutcome::Failed;
        };
        let rel_offset = addr - base;
        let host_offset = (base - reservation_base) + rel_offset;
        if self
            .memory
            .unmap_physical(&host_region, host_offset, total_len)
            .is_err()
        {
            set_last_error(ERROR_INVALID_ADDRESS);
            return PhysicalMapTargetOutcome::Failed;
        }
        let Some(alloc) = guard.allocations.get_mut(&base) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return PhysicalMapTargetOutcome::Failed;
        };
        let first_idx = rel_offset / page_size;
        let last_idx = (rel_offset + total_len) / page_size;
        alloc.set_range_state(first_idx..last_idx, PageState::UNCOMMITTED);
        alloc.clear_physical_range(rel_offset, rel_offset + total_len);
        guard
            .page_mapping_aliases
            .clear_range(addr as u64, end as u64);
        set_last_error(ERROR_SUCCESS);
        PhysicalMapTargetOutcome::Mapped
    }

    /// Resolve a 64 KiB-aligned backing range `[backing_va, backing_va + total_len)` inside a
    /// `MEM_PHYSICAL` reservation into coalesced [`PhysicalMapping`] runs.
    ///
    /// Returns `None` if any page in the range is unmapped, unreadable, out of bounds, or not
    /// backed by a `MEM_PHYSICAL` reservation.
    #[must_use]
    pub fn resolve_physical_runs(
        &self,
        backing_va: usize,
        total_len: usize,
    ) -> Option<Vec<PhysicalMapping>> {
        if backing_va == 0
            || total_len == 0
            || !backing_va.is_multiple_of(ALLOCATION_GRANULARITY)
            || !total_len.is_multiple_of(ALLOCATION_GRANULARITY)
        {
            return None;
        }
        backing_va.checked_add(total_len)?;
        let guard = self
            .virtual_memory
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let alloc = guard.find_containing(backing_va, total_len)?;
        let rel_offset = backing_va - alloc.region.base();
        alloc.resolve_physical_subrange(rel_offset, total_len)
    }

    /// Resolve `[va .. va + size)` through live `UpdatePageMappingsX` physical-page aliases.
    #[must_use]
    pub fn resolve_backing_alias(&self, va: u64, size: u64) -> BackingAlias {
        let guard = self
            .virtual_memory
            .read()
            .unwrap_or_else(|e| e.into_inner());
        guard.page_mapping_aliases.resolve(va, size)
    }

    /// Atomically validate and apply a batch of Xbox GPU virtual-memory page mapping operations.
    ///
    /// Every destination range and source backing range is validated and resolved under the
    /// `virtual_memory` write lock before any OS mapping mutation occurs, so a failing trailing
    /// operation leaves all prior mappings untouched.
    pub fn apply_xbox_page_mappings(&self, ops: &[PhysicalPageMappingOp]) -> bool {
        if ops.is_empty() {
            return true;
        }
        enum PreparedOp {
            Map {
                dest_base: usize,
                reservation_base: usize,
                rel_offset: usize,
                total_len: usize,
                page_size: usize,
                backing_va: u64,
                runs: Vec<PhysicalMapping>,
            },
            Unmap {
                dest_base: usize,
                reservation_base: usize,
                rel_offset: usize,
                total_len: usize,
                page_size: usize,
            },
        }

        let op_count = ops.len();
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let mut prepared = Vec::with_capacity(op_count);

        for (op_idx, op) in ops.iter().enumerate() {
            match *op {
                PhysicalPageMappingOp::Map {
                    dest_va,
                    backing_va,
                    byte_len,
                } => {
                    let (Ok(dest), Ok(backing), Ok(total_len)) = (
                        usize::try_from(dest_va),
                        usize::try_from(backing_va),
                        usize::try_from(byte_len),
                    ) else {
                        set_last_error(ERROR_INVALID_PARAMETER);
                        trace_xbox_page_mapping_rejected(
                            op_idx,
                            op_count,
                            "map",
                            byte_len,
                            "invalid_param",
                        );
                        return false;
                    };
                    if dest == 0
                        || backing == 0
                        || total_len == 0
                        || !dest.is_multiple_of(ALLOCATION_GRANULARITY)
                        || !backing.is_multiple_of(ALLOCATION_GRANULARITY)
                        || !total_len.is_multiple_of(ALLOCATION_GRANULARITY)
                    {
                        set_last_error(ERROR_INVALID_PARAMETER);
                        trace_xbox_page_mapping_rejected(
                            op_idx,
                            op_count,
                            "map",
                            byte_len,
                            "invalid_param",
                        );
                        return false;
                    }
                    let (Some(dest_end), Some(_)) =
                        (dest.checked_add(total_len), backing.checked_add(total_len))
                    else {
                        set_last_error(ERROR_INVALID_PARAMETER);
                        trace_xbox_page_mapping_rejected(
                            op_idx,
                            op_count,
                            "map",
                            byte_len,
                            "invalid_param",
                        );
                        return false;
                    };
                    if guard.has_overlapping_pin(dest, dest_end) {
                        set_last_error(ERROR_INVALID_ADDRESS);
                        trace_xbox_page_mapping_rejected(
                            op_idx,
                            op_count,
                            "map",
                            byte_len,
                            "overlapping_pin",
                        );
                        return false;
                    }
                    let (dest_base, reservation_base, page_size) =
                        match lookup_physical_dest(&guard, dest, total_len) {
                            Ok(info) => info,
                            Err(reason) => {
                                set_last_error(ERROR_INVALID_ADDRESS);
                                trace_xbox_page_mapping_rejected(
                                    op_idx, op_count, "map", byte_len, reason,
                                );
                                return false;
                            }
                        };
                    let Some(src) = guard.find_containing(backing, total_len) else {
                        set_last_error(ERROR_INVALID_ADDRESS);
                        trace_xbox_page_mapping_rejected(
                            op_idx,
                            op_count,
                            "map",
                            byte_len,
                            "backing_not_found",
                        );
                        return false;
                    };
                    let src_rel = backing - src.region.base();
                    let Some(runs) = src.resolve_physical_subrange(src_rel, total_len) else {
                        set_last_error(ERROR_INVALID_ADDRESS);
                        trace_xbox_page_mapping_rejected(
                            op_idx,
                            op_count,
                            "map",
                            byte_len,
                            "backing_subrange_missing",
                        );
                        return false;
                    };
                    prepared.push(PreparedOp::Map {
                        dest_base,
                        reservation_base,
                        rel_offset: dest - dest_base,
                        total_len,
                        page_size,
                        backing_va,
                        runs,
                    });
                }
                PhysicalPageMappingOp::Unmap { dest_va, byte_len } => {
                    let (Ok(dest), Ok(total_len)) =
                        (usize::try_from(dest_va), usize::try_from(byte_len))
                    else {
                        set_last_error(ERROR_INVALID_PARAMETER);
                        trace_xbox_page_mapping_rejected(
                            op_idx,
                            op_count,
                            "unmap",
                            byte_len,
                            "invalid_param",
                        );
                        return false;
                    };
                    if dest == 0
                        || total_len == 0
                        || !dest.is_multiple_of(ALLOCATION_GRANULARITY)
                        || !total_len.is_multiple_of(ALLOCATION_GRANULARITY)
                    {
                        set_last_error(ERROR_INVALID_PARAMETER);
                        trace_xbox_page_mapping_rejected(
                            op_idx,
                            op_count,
                            "unmap",
                            byte_len,
                            "invalid_param",
                        );
                        return false;
                    }
                    let Some(dest_end) = dest.checked_add(total_len) else {
                        set_last_error(ERROR_INVALID_PARAMETER);
                        trace_xbox_page_mapping_rejected(
                            op_idx,
                            op_count,
                            "unmap",
                            byte_len,
                            "invalid_param",
                        );
                        return false;
                    };
                    if guard.has_overlapping_pin(dest, dest_end) {
                        set_last_error(ERROR_INVALID_ADDRESS);
                        trace_xbox_page_mapping_rejected(
                            op_idx,
                            op_count,
                            "unmap",
                            byte_len,
                            "overlapping_pin",
                        );
                        return false;
                    }
                    let (dest_base, reservation_base, page_size) =
                        match lookup_physical_dest(&guard, dest, total_len) {
                            Ok(info) => info,
                            Err(reason) => {
                                set_last_error(ERROR_INVALID_ADDRESS);
                                trace_xbox_page_mapping_rejected(
                                    op_idx, op_count, "unmap", byte_len, reason,
                                );
                                return false;
                            }
                        };
                    prepared.push(PreparedOp::Unmap {
                        dest_base,
                        reservation_base,
                        rel_offset: dest - dest_base,
                        total_len,
                        page_size,
                    });
                }
            }
        }

        for (op_idx, op) in prepared.into_iter().enumerate() {
            match op {
                PreparedOp::Map {
                    dest_base,
                    reservation_base,
                    rel_offset,
                    total_len,
                    page_size,
                    backing_va,
                    runs,
                } => {
                    let Some(host_region) = guard.host_region_for(reservation_base) else {
                        set_last_error(ERROR_INVALID_ADDRESS);
                        trace_xbox_page_mapping_rejected(
                            op_idx,
                            op_count,
                            "map",
                            total_len as u64,
                            "reservation_missing",
                        );
                        return false;
                    };
                    let host_offset = (dest_base - reservation_base) + rel_offset;
                    let host_runs: Vec<PhysicalMapping> = runs
                        .iter()
                        .map(|r| PhysicalMapping {
                            va_offset: host_offset + r.va_offset,
                            len: r.len,
                            section: Arc::clone(&r.section),
                            section_offset: r.section_offset,
                        })
                        .collect();
                    if self
                        .memory
                        .map_physical_runs(&host_region, host_offset, total_len, &host_runs)
                        .is_err()
                    {
                        set_last_error(ERROR_INVALID_ADDRESS);
                        trace_xbox_page_mapping_rejected(
                            op_idx,
                            op_count,
                            "map",
                            total_len as u64,
                            "os_map_err",
                        );
                        return false;
                    }
                    let Some(alloc) = guard.allocations.get_mut(&dest_base) else {
                        set_last_error(ERROR_INVALID_ADDRESS);
                        trace_xbox_page_mapping_rejected(
                            op_idx,
                            op_count,
                            "map",
                            total_len as u64,
                            "dest_alloc_missing",
                        );
                        return false;
                    };
                    let first_idx = rel_offset / page_size;
                    let last_idx = (rel_offset + total_len) / page_size;
                    alloc.set_range_state(first_idx..last_idx, PageState::UNCOMMITTED);
                    for run in &runs {
                        let r_first = (rel_offset + run.va_offset) / page_size;
                        let r_last = (rel_offset + run.va_offset + run.len) / page_size;
                        alloc.set_range_state(
                            r_first..r_last,
                            PageState {
                                committed: true,
                                protection: PAGE_READWRITE,
                            },
                        );
                    }
                    alloc.set_physical_runs(rel_offset, total_len, &runs);
                    let dest_start = (dest_base + rel_offset) as u64;
                    let dest_end = dest_start.saturating_add(total_len as u64);
                    guard
                        .page_mapping_aliases
                        .remove_backing_range(dest_start, dest_end);
                    guard.page_mapping_aliases.insert_and_coalesce(
                        dest_start,
                        backing_va,
                        total_len as u64,
                    );
                }
                PreparedOp::Unmap {
                    dest_base,
                    reservation_base,
                    rel_offset,
                    total_len,
                    page_size,
                } => {
                    let Some(host_region) = guard.host_region_for(reservation_base) else {
                        set_last_error(ERROR_INVALID_ADDRESS);
                        trace_xbox_page_mapping_rejected(
                            op_idx,
                            op_count,
                            "unmap",
                            total_len as u64,
                            "reservation_missing",
                        );
                        return false;
                    };
                    let host_offset = (dest_base - reservation_base) + rel_offset;
                    if self
                        .memory
                        .unmap_physical(&host_region, host_offset, total_len)
                        .is_err()
                    {
                        set_last_error(ERROR_INVALID_ADDRESS);
                        trace_xbox_page_mapping_rejected(
                            op_idx,
                            op_count,
                            "unmap",
                            total_len as u64,
                            "os_unmap_err",
                        );
                        return false;
                    }
                    let Some(alloc) = guard.allocations.get_mut(&dest_base) else {
                        set_last_error(ERROR_INVALID_ADDRESS);
                        trace_xbox_page_mapping_rejected(
                            op_idx,
                            op_count,
                            "unmap",
                            total_len as u64,
                            "dest_alloc_missing",
                        );
                        return false;
                    };
                    let first_idx = rel_offset / page_size;
                    let last_idx = (rel_offset + total_len) / page_size;
                    alloc.set_range_state(first_idx..last_idx, PageState::UNCOMMITTED);
                    alloc.clear_physical_range(rel_offset, rel_offset + total_len);
                    let dest_start = (dest_base + rel_offset) as u64;
                    let dest_end = dest_start.saturating_add(total_len as u64);
                    guard.page_mapping_aliases.clear_range(dest_start, dest_end);
                }
            }
        }
        set_last_error(ERROR_SUCCESS);
        true
    }

    /// Replace an exact placeholder piece for `XMemVirtualAlloc` with
    /// `MEM_REPLACE_PLACEHOLDER`. Returns the base address on success, or `0` on failure.
    pub fn virtual_replace_placeholder(
        &self,
        addr: usize,
        size: usize,
        alloc_type: u32,
        win32_protect: u32,
        xmem_flags: u64,
    ) -> usize {
        if addr == 0 || size == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let wants_commit = (alloc_type & MEM_COMMIT) != 0;
        let prot = if wants_commit {
            match win32_to_memory_protection(win32_protect) {
                Some(prot) => prot,
                None => {
                    set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                }
            }
        } else {
            MemoryProtection::NoAccess
        };
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let Some((reservation_base, is_placeholder, region_base, region_size, page_size)) =
            guard.allocations.get(&addr).map(|a| {
                (
                    a.reservation_base,
                    a.is_placeholder,
                    a.region.base(),
                    a.region.size(),
                    a.page_size,
                )
            })
        else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        };
        if !is_placeholder || region_base != addr || region_size != size {
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        }
        let is_physical = (alloc_type & MEM_PHYSICAL) != 0 && !wants_commit;
        if wants_commit {
            let Some(host_region) = guard.host_region_for(reservation_base) else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return 0;
            };
            let host_offset = addr - reservation_base;
            if self
                .memory
                .commit(&host_region, host_offset, size, prot)
                .is_err()
            {
                set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                return 0;
            }
        }
        let Some(alloc) = guard.allocations.get_mut(&addr) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        };
        if wants_commit {
            let pages = size / page_size;
            alloc.set_range_state(
                0..pages,
                PageState {
                    committed: true,
                    protection: win32_protect,
                },
            );
        }
        alloc.is_placeholder = false;
        alloc.was_placeholder = true;
        alloc.is_physical = is_physical;
        alloc.xmem_flags = xmem_flags;
        set_last_error(ERROR_SUCCESS);
        addr
    }

    /// Query the tracked virtual memory region containing `addr`.
    ///
    /// Returns `(region_base, allocation_base, region_size, is_committed, win32_protect)`
    /// for the contiguous sub-range of pages sharing the same commit state and protection.
    #[must_use]
    pub fn query_virtual_region(&self, addr: usize) -> Option<(usize, usize, usize, bool, u32)> {
        let guard = self
            .virtual_memory
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let alloc = guard.find_containing(addr, 1)?;
        let base = alloc.region.base();
        let page_idx = (addr - base) / alloc.page_size;
        let (start_idx, end_idx, state) = alloc.run_at(page_idx);
        let region_base = base + start_idx * alloc.page_size;
        let region_size = (end_idx - start_idx) * alloc.page_size;
        Some((
            region_base,
            base,
            region_size,
            state.committed,
            state.protection,
        ))
    }

    /// Query the full tracked `VirtualAlloc` allocation containing `addr`.
    ///
    /// Returns `None` when `addr` is outside every live guest allocation.
    #[must_use]
    pub fn query_virtual_allocation(&self, addr: usize) -> Option<VirtualAllocationInfo> {
        let guard = self
            .virtual_memory
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let alloc = guard.find_containing(addr, 1)?;
        let base = alloc.region.base();
        let page_idx = (addr - base) / alloc.page_size;
        let (start_idx, end_idx, state) = alloc.run_at(page_idx);
        let region_base = base + start_idx * alloc.page_size;
        let region_size = (end_idx - start_idx) * alloc.page_size;
        Some(VirtualAllocationInfo {
            allocation_base: base,
            allocation_size: alloc.region.size(),
            region_base,
            region_size,
            committed: state.committed,
            protection: state.protection,
            is_physical: alloc.is_physical,
        })
    }

    /// Pin `[addr .. addr + size)` if it is completely covered by non-placeholder committed,
    /// CPU-readable guest virtual pages.
    ///
    /// While the returned [`VirtualRangePin`] is alive, `virtual_free` (`MEM_DECOMMIT` /
    /// `MEM_RELEASE` / `MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER`) and `virtual_protect` calls that
    /// revoke CPU readability fail closed with `ERROR_INVALID_ADDRESS` for any overlapping range.
    #[must_use]
    pub fn pin_virtual_range(&self, addr: usize, size: usize) -> Option<VirtualRangePin> {
        self.pin_virtual_range_inner(addr, size, false)
    }

    /// Pin `[addr .. addr + size)` if it is completely covered by committed, CPU-writable guest
    /// virtual pages.
    ///
    /// While the returned [`VirtualRangePin`] is alive, `virtual_free`, `virtual_protect`, and
    /// `virtual_alloc` recommit calls that decommit, release, or revoke writability fail closed
    /// with `ERROR_INVALID_ADDRESS` for any overlapping range.
    #[must_use]
    pub fn pin_virtual_range_writable(&self, addr: usize, size: usize) -> Option<VirtualRangePin> {
        self.pin_virtual_range_inner(addr, size, true)
    }

    fn pin_virtual_range_inner(
        &self,
        addr: usize,
        size: usize,
        writable: bool,
    ) -> Option<VirtualRangePin> {
        if addr == 0 || size == 0 {
            return None;
        }
        let end = addr.checked_add(size)?;
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let mut cursor = addr;
        while cursor < end {
            let alloc = guard.find_containing(cursor, 1)?;
            if alloc.is_placeholder {
                return None;
            }
            let base = alloc.region.base();
            let alloc_end = base.checked_add(alloc.region.size())?;
            let chunk_end = end.min(alloc_end);
            let first_page = (cursor - base) / alloc.page_size;
            let last_page = (chunk_end - base).div_ceil(alloc.page_size);
            let valid = if writable {
                alloc.is_range_committed_and_writable(first_page..last_page)
            } else {
                alloc.is_range_committed_and_readable(first_page..last_page)
            };
            if !valid {
                return None;
            }
            if chunk_end <= cursor {
                return None;
            }
            cursor = chunk_end;
        }
        guard.next_pin_id = guard.next_pin_id.wrapping_add(1);
        if guard.next_pin_id == 0 {
            guard.next_pin_id = 1;
        }
        let pin_id = guard.next_pin_id;
        guard.pinned_ranges.push(PinnedRange {
            id: pin_id,
            start: addr,
            end,
            writable,
        });
        Some(VirtualRangePin {
            state: Arc::clone(&self.virtual_memory),
            pin_id,
        })
    }

    /// Guest `VirtualProtect` implementation returning the previous Win32 protection bits.
    pub fn virtual_protect(&self, addr: usize, size: usize, new_protect: u32) -> HleResult<u32> {
        if size == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return Err(HleError::InvalidArgument(
                "VirtualProtect size must be non-zero".into(),
            ));
        }
        let Some(prot) = win32_to_memory_protection(new_protect) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return Err(HleError::InvalidArgument(format!(
                "unsupported Win32 protection {new_protect:#x}"
            )));
        };

        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let (target_base, reservation_base, page_start, page_end, is_placeholder) = {
            let Some(alloc) = guard.find_containing(addr, size) else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return Err(HleError::InvalidArgument(
                    "address range does not belong to any guest allocation".into(),
                ));
            };
            let base = alloc.region.base();
            let page_start = align_down_usize(addr - base, alloc.page_size);
            let page_end = align_up_usize((addr - base) + size, alloc.page_size)
                .filter(|&e| e <= alloc.region.size())
                .ok_or_else(|| {
                    set_last_error(ERROR_INVALID_ADDRESS);
                    HleError::InvalidArgument("VirtualProtect range overflow".into())
                })?;
            (
                base,
                alloc.reservation_base,
                page_start,
                page_end,
                alloc.is_placeholder,
            )
        };
        if is_placeholder {
            set_last_error(ERROR_INVALID_ADDRESS);
            return Err(HleError::InvalidArgument(
                "cannot protect placeholder pages before replacement".into(),
            ));
        }
        if !is_readable_win32_protection(new_protect)
            && guard.has_overlapping_pin(target_base + page_start, target_base + page_end)
        {
            set_last_error(ERROR_INVALID_ADDRESS);
            return Err(HleError::InvalidArgument(
                "cannot revoke readability on a pinned guest allocation".into(),
            ));
        }
        if !is_writable_win32_protection(new_protect)
            && guard.has_overlapping_writable_pin(target_base + page_start, target_base + page_end)
        {
            set_last_error(ERROR_INVALID_ADDRESS);
            return Err(HleError::InvalidArgument(
                "cannot revoke writability on a writable-pinned guest allocation".into(),
            ));
        }
        let Some(host_region) = guard.host_region_for(reservation_base) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return Err(HleError::InvalidArgument(
                "host reservation missing for guest allocation".into(),
            ));
        };
        let host_offset = (target_base - reservation_base) + page_start;
        self.memory
            .protect(&host_region, host_offset, page_end - page_start, prot)?;
        let Some(alloc) = guard.allocations.get_mut(&target_base) else {
            set_last_error(ERROR_INVALID_ADDRESS);
            return Err(HleError::InvalidArgument(
                "address range does not belong to any guest allocation".into(),
            ));
        };
        let first_idx = page_start / alloc.page_size;
        let last_idx = page_end / alloc.page_size;
        let old = alloc.set_range_protection(first_idx..last_idx, new_protect);
        set_last_error(ERROR_SUCCESS);
        Ok(old)
    }

    /// Guest `VirtualFree` implementation (`MEM_RELEASE`, `MEM_DECOMMIT`, and placeholder
    /// split/coalesce/free-back modifiers).
    pub fn virtual_free(&self, addr: usize, size: usize, free_type: u32) -> bool {
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());

        if free_type == MEM_RELEASE {
            if size != 0 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return false;
            }
            let Some((alloc_base, alloc_size, reservation_base, is_physical, needs_decommit)) =
                guard.allocations.get(&addr).map(|a| {
                    (
                        a.region.base(),
                        a.region.size(),
                        a.reservation_base,
                        a.is_physical,
                        a.has_committed_pages(),
                    )
                })
            else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            };
            let alloc_end = alloc_base + alloc_size;
            if guard.has_overlapping_pin(alloc_base, alloc_end) {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
            let is_last_piece = guard
                .reservations
                .get(&reservation_base)
                .is_some_and(|r| r.piece_count <= 1);
            if !is_last_piece {
                let Some(host_region) = guard.host_region_for(reservation_base) else {
                    set_last_error(ERROR_INVALID_ADDRESS);
                    return false;
                };
                let host_offset = alloc_base - reservation_base;
                if is_physical {
                    if self
                        .memory
                        .unmap_physical(&host_region, host_offset, alloc_size)
                        .is_err()
                    {
                        set_last_error(ERROR_INVALID_ADDRESS);
                        return false;
                    }
                } else if needs_decommit
                    && self
                        .memory
                        .decommit(&host_region, host_offset, alloc_size)
                        .is_err()
                {
                    set_last_error(ERROR_INVALID_ADDRESS);
                    return false;
                }
            }
            let Some((_alloc, host_region_to_free)) = guard.remove_piece_and_release_if_last(addr)
            else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            };
            guard
                .page_mapping_aliases
                .clear_range(alloc_base as u64, alloc_end as u64);
            self.purge_sync_primitives_in_range(alloc_base, alloc_end);
            drop(guard);
            if let Some(region) = host_region_to_free
                && self.memory.free(region).is_err()
            {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
            set_last_error(ERROR_SUCCESS);
            return true;
        }

        if free_type == (MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) {
            let Some(alloc) = guard.allocations.get(&addr) else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            };
            if alloc.region.base() != addr {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
            if alloc.is_placeholder {
                if size == 0
                    || !size.is_multiple_of(ALLOCATION_GRANULARITY)
                    || size >= alloc.region.size()
                {
                    set_last_error(ERROR_INVALID_PARAMETER);
                    return false;
                }
                let total_size = alloc.region.size();
                let reservation_base = alloc.reservation_base;
                let page_size = alloc.page_size;
                let xmem_flags = alloc.xmem_flags;
                let write_watch = alloc.region.is_write_watched();
                let upper_base = addr + size;

                guard.allocations.remove(&addr);
                guard.allocations.insert(
                    addr,
                    GuestAllocation::placeholder(
                        VirtualRegion::from_raw(addr, size, write_watch),
                        reservation_base,
                        page_size,
                        xmem_flags,
                    ),
                );
                guard.allocations.insert(
                    upper_base,
                    GuestAllocation::placeholder(
                        VirtualRegion::from_raw(upper_base, total_size - size, write_watch),
                        reservation_base,
                        page_size,
                        xmem_flags,
                    ),
                );
                if let Some(reservation) = guard.reservations.get_mut(&reservation_base) {
                    reservation.piece_count = reservation.piece_count.saturating_add(1);
                }
                set_last_error(ERROR_SUCCESS);
                return true;
            }
            if size == 0 && alloc.was_placeholder {
                let total_size = alloc.region.size();
                let reservation_base = alloc.reservation_base;
                let is_physical = alloc.is_physical;
                let needs_decommit = alloc.has_committed_pages();
                if guard.has_overlapping_pin(addr, addr + total_size) {
                    set_last_error(ERROR_INVALID_ADDRESS);
                    return false;
                }
                let Some(host_region) = guard.host_region_for(reservation_base) else {
                    set_last_error(ERROR_INVALID_ADDRESS);
                    return false;
                };
                let host_offset = addr - reservation_base;
                if is_physical {
                    if self
                        .memory
                        .unmap_physical(&host_region, host_offset, total_size)
                        .is_err()
                    {
                        set_last_error(ERROR_INVALID_ADDRESS);
                        return false;
                    }
                } else if needs_decommit
                    && self
                        .memory
                        .decommit(&host_region, host_offset, total_size)
                        .is_err()
                {
                    set_last_error(ERROR_INVALID_ADDRESS);
                    return false;
                }
                if let Some(alloc_mut) = guard.allocations.get_mut(&addr) {
                    alloc_mut.reset_uncommitted();
                    alloc_mut.is_placeholder = true;
                    alloc_mut.was_placeholder = false;
                    alloc_mut.is_physical = false;
                }
                guard
                    .page_mapping_aliases
                    .clear_range(addr as u64, (addr + total_size) as u64);
                set_last_error(ERROR_SUCCESS);
                return true;
            }
            set_last_error(ERROR_INVALID_PARAMETER);
            return false;
        }

        if free_type == (MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) {
            if size == 0 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return false;
            }
            let Some(first) = guard.allocations.get(&addr) else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            };
            if !first.is_placeholder || first.region.base() != addr {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
            let reservation_base = first.reservation_base;
            let page_size = first.page_size;
            let xmem_flags = first.xmem_flags;
            let write_watch = first.region.is_write_watched();

            let mut pieces: Vec<(usize, usize)> = Vec::new();
            let mut cursor = addr;
            let mut remaining = size;
            while let Some(piece) = guard.allocations.get(&cursor) {
                if !piece.is_placeholder || piece.reservation_base != reservation_base {
                    break;
                }
                let piece_size = piece.region.size();
                if piece_size > remaining {
                    break;
                }
                pieces.push((cursor, piece_size));
                if piece_size == remaining {
                    remaining = 0;
                    break;
                }
                remaining -= piece_size;
                let Some(next) = cursor.checked_add(piece_size) else {
                    remaining = usize::MAX;
                    break;
                };
                cursor = next;
            }
            if remaining != 0 || pieces.len() < 2 {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
            for &(piece_base, _) in &pieces {
                guard.allocations.remove(&piece_base);
            }
            let combined = GuestAllocation::placeholder(
                VirtualRegion::from_raw(addr, size, write_watch),
                reservation_base,
                page_size,
                xmem_flags,
            );
            guard.allocations.insert(addr, combined);
            if let Some(reservation) = guard.reservations.get_mut(&reservation_base) {
                reservation.piece_count = reservation
                    .piece_count
                    .saturating_sub(pieces.len().saturating_sub(1));
            }
            set_last_error(ERROR_SUCCESS);
            return true;
        }

        if free_type == MEM_DECOMMIT {
            if size == 0 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return false;
            }
            let Some((base, reservation_base, page_start, page_end, is_placeholder)) =
                guard.find_containing(addr, size).and_then(|alloc| {
                    let base = alloc.region.base();
                    let page_start = align_down_usize(addr - base, alloc.page_size);
                    let page_end = align_up_usize((addr - base) + size, alloc.page_size)
                        .filter(|&e| e <= alloc.region.size())?;
                    Some((
                        base,
                        alloc.reservation_base,
                        page_start,
                        page_end,
                        alloc.is_placeholder,
                    ))
                })
            else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            };
            if is_placeholder {
                set_last_error(ERROR_SUCCESS);
                return true;
            }
            if guard.has_overlapping_pin(base + page_start, base + page_end) {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
            let (first_idx, last_idx) = {
                let Some(alloc) = guard.allocations.get(&base) else {
                    set_last_error(ERROR_INVALID_ADDRESS);
                    return false;
                };
                let first_idx = page_start / alloc.page_size;
                let last_idx = page_end / alloc.page_size;
                if !alloc.has_committed_in_range(first_idx..last_idx) {
                    set_last_error(ERROR_SUCCESS);
                    return true;
                }
                (first_idx, last_idx)
            };
            let Some(host_region) = guard.host_region_for(reservation_base) else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            };
            let host_offset = (base - reservation_base) + page_start;
            if self
                .memory
                .decommit(&host_region, host_offset, page_end - page_start)
                .is_err()
            {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
            if let Some(alloc) = guard.allocations.get_mut(&base) {
                alloc.set_range_state(first_idx..last_idx, PageState::UNCOMMITTED);
                if alloc.is_physical
                    && page_start.is_multiple_of(ALLOCATION_GRANULARITY)
                    && page_end.is_multiple_of(ALLOCATION_GRANULARITY)
                {
                    alloc.clear_physical_range(page_start, page_end);
                }
            }
            guard
                .page_mapping_aliases
                .clear_range((base + page_start) as u64, (base + page_end) as u64);
            set_last_error(ERROR_SUCCESS);
            return true;
        }

        set_last_error(ERROR_INVALID_PARAMETER);
        false
    }
}

fn lookup_physical_dest(
    guard: &VirtualMemoryState,
    dest: usize,
    total_len: usize,
) -> Result<(usize, usize, usize), &'static str> {
    let Some(alloc) = guard.find_containing(dest, total_len) else {
        return Err("dest_not_found");
    };
    if alloc.is_placeholder {
        return Err("dest_is_placeholder");
    }
    if !alloc.is_physical {
        return Err("dest_not_physical");
    }
    if !guard.reservations.contains_key(&alloc.reservation_base) {
        return Err("reservation_missing");
    }
    Ok((alloc.region.base(), alloc.reservation_base, alloc.page_size))
}

fn trace_xbox_page_mapping_rejected(
    op_idx: usize,
    op_count: usize,
    kind: &'static str,
    byte_len: u64,
    reason: &'static str,
) {
    if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::XboxPageMappings) {
        crate::trace::record_hle_call(format!(
            "apply_xbox_page_mappings rejected op_idx={op_idx} op_count={op_count} kind={kind} byte_len={byte_len} reason={reason}"
        ));
    }
}

pub(super) fn win32_to_memory_protection(prot: u32) -> Option<MemoryProtection> {
    let base = prot & !(PAGE_GUARD | PAGE_NOCACHE | PAGE_WRITECOMBINE);
    match base {
        PAGE_NOACCESS => Some(MemoryProtection::NoAccess),
        PAGE_READONLY => Some(MemoryProtection::ReadOnly),
        PAGE_READWRITE | PAGE_WRITECOPY => Some(MemoryProtection::ReadWrite),
        PAGE_EXECUTE => Some(MemoryProtection::Execute),
        PAGE_EXECUTE_READ => Some(MemoryProtection::ExecuteRead),
        PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY => Some(MemoryProtection::ExecuteReadWrite),
        _ => None,
    }
}

pub(super) fn align_down_usize(val: usize, align: usize) -> usize {
    val & !(align - 1)
}

pub(super) fn align_up_usize(val: usize, align: usize) -> Option<usize> {
    let mask = align - 1;
    val.checked_add(mask).map(|v| v & !mask)
}

#[cfg(test)]
mod physical_backing_tests {
    use std::sync::Arc;

    use nyxia_os::{
        ALLOCATION_GRANULARITY, HostClock, HostMemory, PhysicalMapping, PhysicalSection,
        default_clock, default_memory,
    };
    use nyxia_vfs::{LooseDirVfs, TitleVfs};

    use super::{
        ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, KernelContext, MEM_COMMIT, MEM_RELEASE,
        MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, PhysicalMapTargetOutcome,
        PhysicalPageMappingOp,
    };
    use crate::kernel::get_last_error;
    use crate::trace::{
        HLE_TRACE_CAPACITY, HLE_XBOX_PAGE_MAPPINGS_TRACE_LIMIT, clear_hle_trace,
        hle_trace_stderr_enabled, lock_trace_for_test, recent_hle_calls, set_hle_trace_stderr,
    };

    struct TraceRestoreGuard {
        prev: bool,
    }

    impl Drop for TraceRestoreGuard {
        fn drop(&mut self) {
            clear_hle_trace();
            set_hle_trace_stderr(self.prev);
        }
    }

    fn recent_xbox_page_mapping_traces() -> Vec<String> {
        recent_hle_calls(HLE_TRACE_CAPACITY)
            .into_iter()
            .filter(|line| line.contains("apply_xbox_page_mappings rejected "))
            .collect()
    }

    fn assert_line_has_no_hex_addr(line: &str, addrs: &[u64]) {
        for &addr in addrs {
            if addr == 0 {
                continue;
            }
            let lower = format!("{addr:x}");
            let upper = format!("{addr:X}");
            assert!(
                !line.contains(&lower) && !line.contains(&upper),
                "trace line must not expose raw guest address ({lower}): {line}"
            );
        }
    }

    fn test_kernel() -> Arc<KernelContext> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-vm-map-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(&dir).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
        let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
        let clock: Arc<dyn HostClock> = Arc::from(default_clock());
        KernelContext::new(vfs, mem, clock)
    }

    #[test]
    fn physical_backing_runs_split_coalesce_cross_section_and_release() {
        let ctx = test_kernel();
        let pages = 6usize;
        let total = pages * ALLOCATION_GRANULARITY;

        let backing = ctx.virtual_alloc_physical(0, total, 0);
        let dest = ctx.virtual_alloc_physical(0, total, 0);
        assert_ne!(backing, 0);
        assert_ne!(dest, 0);

        // Two distinct sections backing pages 0..3 and 3..6 (cross-section boundary).
        let sec_a = Arc::new(PhysicalSection::allocate(3 * ALLOCATION_GRANULARITY).unwrap());
        let sec_b = Arc::new(PhysicalSection::allocate(3 * ALLOCATION_GRANULARITY).unwrap());
        let runs = [
            PhysicalMapping {
                va_offset: 0,
                len: 3 * ALLOCATION_GRANULARITY,
                section: Arc::clone(&sec_a),
                section_offset: 0,
            },
            PhysicalMapping {
                va_offset: 3 * ALLOCATION_GRANULARITY,
                len: 3 * ALLOCATION_GRANULARITY,
                section: Arc::clone(&sec_b),
                section_offset: 0,
            },
        ];
        assert_eq!(
            ctx.map_physical_runs(backing, total, &runs),
            PhysicalMapTargetOutcome::Mapped
        );

        // Resolving across the section boundary yields 2 contiguous runs tiling 0..4*64K.
        let cross = ctx
            .resolve_physical_runs(
                backing + 2 * ALLOCATION_GRANULARITY,
                3 * ALLOCATION_GRANULARITY,
            )
            .expect("cross-section backing span must resolve");
        assert_eq!(cross.len(), 2);
        assert_eq!(cross[0].va_offset, 0);
        assert_eq!(cross[0].len, ALLOCATION_GRANULARITY);
        assert_eq!(cross[0].section_offset, (2 * ALLOCATION_GRANULARITY) as u64);
        assert!(Arc::ptr_eq(&cross[0].section, &sec_a));
        assert_eq!(cross[1].va_offset, ALLOCATION_GRANULARITY);
        assert_eq!(cross[1].len, 2 * ALLOCATION_GRANULARITY);
        assert_eq!(cross[1].section_offset, 0);
        assert!(Arc::ptr_eq(&cross[1].section, &sec_b));

        // Alias all 6 pages into `dest`.
        assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: dest as u64,
            backing_va: backing as u64,
            byte_len: total as u64,
        }]));
        for p in 0..pages {
            unsafe {
                *(backing as *mut u8).add(p * ALLOCATION_GRANULARITY) = 0x40 + p as u8;
                assert_eq!(
                    *(dest as *const u8).add(p * ALLOCATION_GRANULARITY),
                    0x40 + p as u8
                );
            }
        }

        // Unmap interior slice (pages 2..4) and verify split geometry & surviving data.
        assert!(
            ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Unmap {
                dest_va: (dest + 2 * ALLOCATION_GRANULARITY) as u64,
                byte_len: (2 * ALLOCATION_GRANULARITY) as u64,
            }])
        );
        let left = ctx.query_virtual_allocation(dest).unwrap();
        assert_eq!(left.region_base, dest);
        assert_eq!(left.region_size, 2 * ALLOCATION_GRANULARITY);
        assert!(left.committed);
        assert_eq!(left.protection, PAGE_READWRITE);
        let hole = ctx
            .query_virtual_allocation(dest + 2 * ALLOCATION_GRANULARITY)
            .unwrap();
        assert_eq!(hole.region_base, dest + 2 * ALLOCATION_GRANULARITY);
        assert_eq!(hole.region_size, 2 * ALLOCATION_GRANULARITY);
        assert!(!hole.committed);
        assert_eq!(hole.protection, PAGE_NOACCESS);
        let right = ctx
            .query_virtual_allocation(dest + 4 * ALLOCATION_GRANULARITY)
            .unwrap();
        assert_eq!(right.region_base, dest + 4 * ALLOCATION_GRANULARITY);
        assert_eq!(right.region_size, 2 * ALLOCATION_GRANULARITY);
        assert!(right.committed);
        assert_eq!(right.protection, PAGE_READWRITE);

        // Surviving pages remain live-aliased.
        for p in [0usize, 1, 4, 5] {
            unsafe {
                let marker = 0x90 + p as u8;
                *(backing as *mut u8).add(p * ALLOCATION_GRANULARITY) = marker;
                assert_eq!(*(dest as *const u8).add(p * ALLOCATION_GRANULARITY), marker);
            }
        }

        // Check `physical_runs` splits cleanly inside `dest`.
        {
            let guard = ctx.virtual_memory.read().unwrap();
            let alloc = guard.allocations.get(&dest).unwrap();
            let keys: Vec<usize> = alloc.physical_runs.keys().copied().collect();
            assert_eq!(
                keys,
                vec![0, 4 * ALLOCATION_GRANULARITY],
                "interior unmap must leave prefix and suffix runs"
            );
            assert_eq!(alloc.physical_runs[&0].len, 2 * ALLOCATION_GRANULARITY);
            assert!(Arc::ptr_eq(&alloc.physical_runs[&0].section, &sec_a));
            assert_eq!(alloc.physical_runs[&0].section_offset, 0);
            assert_eq!(
                alloc.physical_runs[&(4 * ALLOCATION_GRANULARITY)].len,
                2 * ALLOCATION_GRANULARITY
            );
            assert!(Arc::ptr_eq(
                &alloc.physical_runs[&(4 * ALLOCATION_GRANULARITY)].section,
                &sec_b
            ));
            assert_eq!(
                alloc.physical_runs[&(4 * ALLOCATION_GRANULARITY)].section_offset,
                ALLOCATION_GRANULARITY as u64
            );
        }

        // Remap hole (pages 2..4) and verify coalescing back to exactly 2 section runs.
        assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: (dest + 2 * ALLOCATION_GRANULARITY) as u64,
            backing_va: (backing + 2 * ALLOCATION_GRANULARITY) as u64,
            byte_len: (2 * ALLOCATION_GRANULARITY) as u64,
        }]));
        {
            let guard = ctx.virtual_memory.read().unwrap();
            let alloc = guard.allocations.get(&dest).unwrap();
            let keys: Vec<usize> = alloc.physical_runs.keys().copied().collect();
            assert_eq!(keys, vec![0, 3 * ALLOCATION_GRANULARITY]);
        }

        // Partial unmap of the backing pool (pages 1..3):
        // - `dest` keeps its own Arc<PhysicalSection> refs and remains intact
        // - unmapped backing hole fails `resolve_physical_runs`
        // - atomic batch with valid op 0 + unmapped backing op 1 leaves `dest` untouched
        assert_eq!(
            ctx.unmap_physical_range(backing + ALLOCATION_GRANULARITY, 2 * ALLOCATION_GRANULARITY),
            PhysicalMapTargetOutcome::Mapped
        );
        assert!(
            ctx.resolve_physical_runs(backing + ALLOCATION_GRANULARITY, ALLOCATION_GRANULARITY)
                .is_none()
        );
        assert!(
            ctx.resolve_physical_runs(backing, ALLOCATION_GRANULARITY)
                .is_some()
        );
        assert!(
            ctx.resolve_physical_runs(
                backing + 3 * ALLOCATION_GRANULARITY,
                3 * ALLOCATION_GRANULARITY
            )
            .is_some()
        );
        assert!(!ctx.apply_xbox_page_mappings(&[
            PhysicalPageMappingOp::Unmap {
                dest_va: dest as u64,
                byte_len: ALLOCATION_GRANULARITY as u64,
            },
            PhysicalPageMappingOp::Map {
                dest_va: (dest + ALLOCATION_GRANULARITY) as u64,
                backing_va: (backing + ALLOCATION_GRANULARITY) as u64,
                byte_len: ALLOCATION_GRANULARITY as u64,
            },
        ]));
        assert!(ctx.query_virtual_allocation(dest).unwrap().committed);
        assert!(
            ctx.query_virtual_allocation(dest + 2 * ALLOCATION_GRANULARITY)
                .unwrap()
                .committed
        );

        assert!(ctx.virtual_free(dest, 0, super::MEM_RELEASE));
        assert!(ctx.virtual_free(backing, 0, super::MEM_RELEASE));
        assert!(
            ctx.resolve_physical_runs(backing, ALLOCATION_GRANULARITY)
                .is_none()
        );
    }

    #[test]
    fn apply_xbox_page_mappings_rejection_tracing_reason_codes_and_address_free() {
        let _lock = lock_trace_for_test();
        let _restore = TraceRestoreGuard {
            prev: hle_trace_stderr_enabled(),
        };
        clear_hle_trace();

        let ctx = test_kernel();
        let g = ALLOCATION_GRANULARITY;
        let g_u64 = g as u64;

        // Backing physical allocation: page 0 is mapped, page 1 stays unmapped.
        let backing = ctx.virtual_alloc_physical(0, 2 * g, 0);
        assert_ne!(backing, 0);
        let sec = Arc::new(PhysicalSection::allocate(g).unwrap());
        let run = PhysicalMapping {
            va_offset: 0,
            len: g,
            section: Arc::clone(&sec),
            section_offset: 0,
        };
        assert_eq!(
            ctx.map_physical_runs(backing, g, &[run]),
            PhysicalMapTargetOutcome::Mapped
        );

        let dest_phys = ctx.virtual_alloc_physical(0, 2 * g, 0);
        let dest_regular = ctx.virtual_alloc(0, g, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        let dest_placeholder = ctx.virtual_alloc_placeholder(0, g, 0);
        assert_ne!(dest_phys, 0);
        assert_ne!(dest_regular, 0);
        assert_ne!(dest_placeholder, 0);

        // Synthetic 64 KiB-aligned addresses guaranteed not to belong to any tracked allocation.
        let unmapped_dest: u64 = 0x0000_5A5A_CAFE_0000;
        let unmapped_backing: u64 = 0x0000_5B5B_BEEF_0000;
        assert!(
            ctx.query_virtual_allocation(unmapped_dest as usize)
                .is_none()
        );
        assert!(
            ctx.query_virtual_allocation(unmapped_backing as usize)
                .is_none()
        );

        let sensitive_addrs = [
            backing as u64,
            (backing + g) as u64,
            dest_phys as u64,
            dest_regular as u64,
            dest_placeholder as u64,
            unmapped_dest,
            unmapped_backing,
        ];

        // Disabled stderr tracing emits nothing and consumes no budget.
        set_hle_trace_stderr(false);
        assert!(!ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: unmapped_dest,
            backing_va: backing as u64,
            byte_len: g_u64,
        }]));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert!(recent_xbox_page_mapping_traces().is_empty());

        set_hle_trace_stderr(true);

        // 1. invalid_param (misaligned byte_len on map)
        clear_hle_trace();
        assert!(!ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: dest_phys as u64,
            backing_va: backing as u64,
            byte_len: 4096,
        }]));
        assert_eq!(get_last_error(), ERROR_INVALID_PARAMETER);
        let entries = recent_xbox_page_mapping_traces();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].contains(
            "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=map byte_len=4096 reason=invalid_param"
        ));
        assert_line_has_no_hex_addr(&entries[0], &sensitive_addrs);

        // 2. invalid_param (zero dest_va on unmap)
        clear_hle_trace();
        assert!(
            !ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Unmap {
                dest_va: 0,
                byte_len: g_u64,
            }])
        );
        assert_eq!(get_last_error(), ERROR_INVALID_PARAMETER);
        let entries = recent_xbox_page_mapping_traces();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].contains(&format!(
            "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=unmap byte_len={g_u64} reason=invalid_param"
        )));

        // 3. invalid_param (checked_add overflow on map)
        clear_hle_trace();
        let overflow_va = (usize::MAX - g + 1) as u64;
        assert!(!ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: overflow_va,
            backing_va: backing as u64,
            byte_len: g_u64,
        }]));
        assert_eq!(get_last_error(), ERROR_INVALID_PARAMETER);
        let entries = recent_xbox_page_mapping_traces();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].contains(&format!(
            "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=map byte_len={g_u64} reason=invalid_param"
        )));
        assert_line_has_no_hex_addr(&entries[0], &[overflow_va, backing as u64]);

        // 4. dest_not_found (op_idx=1 in a 2-op batch, verifying op_idx and op_count)
        clear_hle_trace();
        assert!(!ctx.apply_xbox_page_mappings(&[
            PhysicalPageMappingOp::Map {
                dest_va: dest_phys as u64,
                backing_va: backing as u64,
                byte_len: g_u64,
            },
            PhysicalPageMappingOp::Map {
                dest_va: unmapped_dest,
                backing_va: backing as u64,
                byte_len: g_u64,
            },
        ]));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        let entries = recent_xbox_page_mapping_traces();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].contains(&format!(
            "apply_xbox_page_mappings rejected op_idx=1 op_count=2 kind=map byte_len={g_u64} reason=dest_not_found"
        )));
        assert_line_has_no_hex_addr(&entries[0], &sensitive_addrs);

        // 5. dest_not_physical (map and unmap)
        clear_hle_trace();
        assert!(!ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: dest_regular as u64,
            backing_va: backing as u64,
            byte_len: g_u64,
        }]));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert!(
            !ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Unmap {
                dest_va: dest_regular as u64,
                byte_len: g_u64,
            }])
        );
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        let entries = recent_xbox_page_mapping_traces();
        assert_eq!(entries.len(), 2);
        assert!(entries[0].contains(&format!(
            "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=map byte_len={g_u64} reason=dest_not_physical"
        )));
        assert!(entries[1].contains(&format!(
            "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=unmap byte_len={g_u64} reason=dest_not_physical"
        )));
        for line in &entries {
            assert_line_has_no_hex_addr(line, &sensitive_addrs);
        }

        // 6. dest_is_placeholder (map and unmap)
        clear_hle_trace();
        assert!(!ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: dest_placeholder as u64,
            backing_va: backing as u64,
            byte_len: g_u64,
        }]));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert!(
            !ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Unmap {
                dest_va: dest_placeholder as u64,
                byte_len: g_u64,
            }])
        );
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        let entries = recent_xbox_page_mapping_traces();
        assert_eq!(entries.len(), 2);
        assert!(entries[0].contains(&format!(
            "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=map byte_len={g_u64} reason=dest_is_placeholder"
        )));
        assert!(entries[1].contains(&format!(
            "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=unmap byte_len={g_u64} reason=dest_is_placeholder"
        )));
        for line in &entries {
            assert_line_has_no_hex_addr(line, &sensitive_addrs);
        }

        // 7. backing_not_found
        clear_hle_trace();
        assert!(!ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: dest_phys as u64,
            backing_va: unmapped_backing,
            byte_len: g_u64,
        }]));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        let entries = recent_xbox_page_mapping_traces();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].contains(&format!(
            "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=map byte_len={g_u64} reason=backing_not_found"
        )));
        assert_line_has_no_hex_addr(&entries[0], &sensitive_addrs);

        // 8. backing_subrange_missing (page 1 of `backing` is unmapped)
        clear_hle_trace();
        assert!(!ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: dest_phys as u64,
            backing_va: (backing + g) as u64,
            byte_len: g_u64,
        }]));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        let entries = recent_xbox_page_mapping_traces();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].contains(&format!(
            "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=map byte_len={g_u64} reason=backing_subrange_missing"
        )));
        assert_line_has_no_hex_addr(&entries[0], &sensitive_addrs);

        // 9. overlapping_pin (map page 0 into dest_phys, pin it, reject map & unmap)
        assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: dest_phys as u64,
            backing_va: backing as u64,
            byte_len: g_u64,
        }]));
        let pin = ctx
            .pin_virtual_range(dest_phys, g)
            .expect("mapped physical page should be pinnable");
        clear_hle_trace();
        assert!(!ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: dest_phys as u64,
            backing_va: backing as u64,
            byte_len: g_u64,
        }]));
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        assert!(
            !ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Unmap {
                dest_va: dest_phys as u64,
                byte_len: g_u64,
            }])
        );
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        let entries = recent_xbox_page_mapping_traces();
        assert_eq!(entries.len(), 2);
        assert!(entries[0].contains(&format!(
            "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=map byte_len={g_u64} reason=overlapping_pin"
        )));
        assert!(entries[1].contains(&format!(
            "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=unmap byte_len={g_u64} reason=overlapping_pin"
        )));
        for line in &entries {
            assert_line_has_no_hex_addr(line, &sensitive_addrs);
        }
        drop(pin);

        // 10. reservation_missing (temporarily detach reservation entry, then restore cleanly)
        clear_hle_trace();
        let removed_res = ctx
            .virtual_memory
            .write()
            .unwrap()
            .reservations
            .remove(&dest_phys)
            .expect("dest_phys should have a host reservation");
        assert!(
            !ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Unmap {
                dest_va: dest_phys as u64,
                byte_len: g_u64,
            }])
        );
        assert_eq!(get_last_error(), ERROR_INVALID_ADDRESS);
        ctx.virtual_memory
            .write()
            .unwrap()
            .reservations
            .insert(dest_phys, removed_res);
        let entries = recent_xbox_page_mapping_traces();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].contains(&format!(
            "apply_xbox_page_mappings rejected op_idx=0 op_count=1 kind=unmap byte_len={g_u64} reason=reservation_missing"
        )));
        assert_line_has_no_hex_addr(&entries[0], &sensitive_addrs);

        assert!(ctx.virtual_free(dest_phys, 0, MEM_RELEASE));
        assert!(ctx.virtual_free(dest_regular, 0, MEM_RELEASE));
        assert!(ctx.virtual_free(dest_placeholder, 0, MEM_RELEASE));
        assert!(ctx.virtual_free(backing, 0, MEM_RELEASE));
    }

    #[test]
    fn apply_xbox_page_mappings_rejection_tracing_is_capped() {
        let _lock = lock_trace_for_test();
        let _restore = TraceRestoreGuard {
            prev: hle_trace_stderr_enabled(),
        };
        clear_hle_trace();

        let ctx = test_kernel();
        let op = PhysicalPageMappingOp::Unmap {
            dest_va: 0,
            byte_len: ALLOCATION_GRANULARITY as u64,
        };

        set_hle_trace_stderr(false);
        assert!(!ctx.apply_xbox_page_mappings(&[op]));
        assert!(recent_xbox_page_mapping_traces().is_empty());

        set_hle_trace_stderr(true);
        for _ in 0..(HLE_XBOX_PAGE_MAPPINGS_TRACE_LIMIT + 5) {
            assert!(!ctx.apply_xbox_page_mappings(&[op]));
        }
        assert_eq!(
            recent_xbox_page_mapping_traces().len(),
            HLE_XBOX_PAGE_MAPPINGS_TRACE_LIMIT
        );

        // clear_hle_trace resets the XboxPageMappings cap.
        clear_hle_trace();
        assert!(!ctx.apply_xbox_page_mappings(&[op]));
        assert_eq!(recent_xbox_page_mapping_traces().len(), 1);
    }

    #[test]
    fn backing_alias_map_unmap_partial_remap_coalesce_chain_and_teardown() {
        use super::{BackingAlias, MEM_DECOMMIT};

        let ctx = test_kernel();
        let g = ALLOCATION_GRANULARITY;
        let g64 = g as u64;
        let pages = 6usize;
        let total = pages * g;

        let backing = ctx.virtual_alloc_physical(0, total, 0);
        let dest = ctx.virtual_alloc_physical(0, total, 0);
        let dest2 = ctx.virtual_alloc_physical(0, 2 * g, 0);
        assert!(backing != 0 && dest != 0 && dest2 != 0);

        let sec = Arc::new(PhysicalSection::allocate(total).unwrap());
        let init_run = PhysicalMapping {
            va_offset: 0,
            len: total,
            section: Arc::clone(&sec),
            section_offset: 0,
        };
        assert_eq!(
            ctx.map_physical_runs(backing, total, &[init_run]),
            PhysicalMapTargetOutcome::Mapped
        );

        // Unaliased queries return NotAliased (including static MEM_PHYSICAL backing pool).
        assert_eq!(ctx.resolve_backing_alias(0, 256), BackingAlias::NotAliased);
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64, 0),
            BackingAlias::NotAliased
        );
        assert_eq!(
            ctx.resolve_backing_alias(backing as u64, 256),
            BackingAlias::NotAliased
        );
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64, 256),
            BackingAlias::NotAliased
        );

        // 1. Map dest[0..4) -> backing[0..4) in two separate contiguous calls -> coalesces into
        //    a single contiguous interval covering straddling spans.
        assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: dest as u64,
            backing_va: backing as u64,
            byte_len: 2 * g64,
        }]));
        assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: dest as u64 + 2 * g64,
            backing_va: backing as u64 + 2 * g64,
            byte_len: 2 * g64,
        }]));
        {
            let guard = ctx.virtual_memory.read().unwrap();
            assert_eq!(guard.page_mapping_aliases.entries.len(), 1);
        }
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64 + 2 * g64 - 0x100, 0x200),
            BackingAlias::ContiguousBacking {
                backing_va: backing as u64 + 2 * g64 - 0x100,
            }
        );
        // Span extending past mapped [0..4) into unmapped page 4 -> NonContiguousOrUnmapped.
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64 + 4 * g64 - 0x100, 0x200),
            BackingAlias::NonContiguousOrUnmapped
        );
        // Unmapped page 4 wholly outside alias -> NotAliased.
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64 + 4 * g64, 0x100),
            BackingAlias::NotAliased
        );

        // 2. Partial remap of interior page 1 -> backing[5] splits into 3 intervals:
        //    page 1 resolves to backing[5], straddling boundaries return NonContiguousOrUnmapped.
        assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: dest as u64 + g64,
            backing_va: backing as u64 + 5 * g64,
            byte_len: g64,
        }]));
        {
            let guard = ctx.virtual_memory.read().unwrap();
            assert_eq!(guard.page_mapping_aliases.entries.len(), 3);
        }
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64 + g64 + 0x123, 0x40),
            BackingAlias::ContiguousBacking {
                backing_va: backing as u64 + 5 * g64 + 0x123,
            }
        );
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64 + g64 - 0x10, 0x20),
            BackingAlias::NonContiguousOrUnmapped
        );
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64 + 2 * g64 - 0x10, 0x20),
            BackingAlias::NonContiguousOrUnmapped
        );

        // Remapping page 1 back to backing[1] coalesces left+right back into 1 interval.
        assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: dest as u64 + g64,
            backing_va: backing as u64 + g64,
            byte_len: g64,
        }]));
        {
            let guard = ctx.virtual_memory.read().unwrap();
            assert_eq!(guard.page_mapping_aliases.entries.len(), 1);
        }
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64 + g64 - 0x10, 0x20),
            BackingAlias::ContiguousBacking {
                backing_va: backing as u64 + g64 - 0x10,
            }
        );

        // 3. Chained alias rejection: dest2[0..1) -> dest[0..1) -> backing[0..1).
        //    dest[0] still resolves to backing[0], while dest2[0] is rejected as
        //    NonContiguousOrUnmapped because its backing (`dest`) is itself an alias destination.
        assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: dest2 as u64,
            backing_va: dest as u64,
            byte_len: g64,
        }]));
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64 + 0x40, 0x80),
            BackingAlias::ContiguousBacking {
                backing_va: backing as u64 + 0x40,
            }
        );
        assert_eq!(
            ctx.resolve_backing_alias(dest2 as u64 + 0x40, 0x80),
            BackingAlias::NonContiguousOrUnmapped
        );

        // 4. Failed multi-op validation leaves alias table completely untouched.
        assert!(!ctx.apply_xbox_page_mappings(&[
            PhysicalPageMappingOp::Unmap {
                dest_va: dest as u64,
                byte_len: g64,
            },
            PhysicalPageMappingOp::Map {
                dest_va: dest as u64 + g64,
                backing_va: 0, // invalid -> fails validation phase
                byte_len: g64,
            },
        ]));
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64 + 0x40, 0x80),
            BackingAlias::ContiguousBacking {
                backing_va: backing as u64 + 0x40,
            }
        );

        // 5. Unmapping dest[0..1) drops both dest[0] (dest side) and dest2[0] (backing side).
        assert!(
            ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Unmap {
                dest_va: dest as u64,
                byte_len: g64,
            }])
        );
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64 + 0x40, 0x80),
            BackingAlias::NotAliased
        );
        assert_eq!(
            ctx.resolve_backing_alias(dest2 as u64 + 0x40, 0x80),
            BackingAlias::NotAliased
        );
        // dest[1..4) survived intact.
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64 + g64 + 0x40, 0x80),
            BackingAlias::ContiguousBacking {
                backing_va: backing as u64 + g64 + 0x40,
            }
        );

        // 6. Backing-side unmap (`XMemUnmapPhysicalPages` -> `unmap_physical_range`) splits
        //    dest[1..4) by dropping backing[2], leaving dest[1] and dest[3] intact.
        assert_eq!(
            ctx.unmap_physical_range(backing + 2 * g, g),
            PhysicalMapTargetOutcome::Mapped
        );
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64 + g64 + 0x40, 0x80),
            BackingAlias::ContiguousBacking {
                backing_va: backing as u64 + g64 + 0x40,
            }
        );
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64 + 2 * g64 + 0x40, 0x80),
            BackingAlias::NotAliased
        );
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64 + 3 * g64 + 0x40, 0x80),
            BackingAlias::ContiguousBacking {
                backing_va: backing as u64 + 3 * g64 + 0x40,
            }
        );

        // 7. Backing-side overwrite via `map_physical_runs` clears aliases for the overwritten
        //    backing page (`backing[1]`), while leaving `dest[3]` intact.
        let sec2 = Arc::new(PhysicalSection::allocate(g).unwrap());
        assert_eq!(
            ctx.map_physical_runs(
                backing + g,
                g,
                &[PhysicalMapping {
                    va_offset: 0,
                    len: g,
                    section: sec2,
                    section_offset: 0,
                }],
            ),
            PhysicalMapTargetOutcome::Mapped
        );
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64 + g64 + 0x40, 0x80),
            BackingAlias::NotAliased
        );
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64 + 3 * g64 + 0x40, 0x80),
            BackingAlias::ContiguousBacking {
                backing_va: backing as u64 + 3 * g64 + 0x40,
            }
        );

        // 8. `VirtualFree(MEM_RELEASE)` on the backing pool clears all remaining aliases whose
        //    backing resided inside that freed reservation so a later allocation reusing the same
        //    VA cannot silently re-alias stale destinations.
        assert!(ctx.virtual_free(backing, 0, MEM_RELEASE));
        assert_eq!(
            ctx.resolve_backing_alias(dest as u64 + 3 * g64 + 0x40, 0x80),
            BackingAlias::NotAliased
        );

        // 9. `VirtualFree(MEM_DECOMMIT)` clears aliases covering the decommitted range.
        let backing2 = ctx.virtual_alloc_physical(0, g, 0);
        let dest3 = ctx.virtual_alloc_physical(0, g, 0);
        let sec3 = Arc::new(PhysicalSection::allocate(g).unwrap());
        assert_eq!(
            ctx.map_physical_runs(
                backing2,
                g,
                &[PhysicalMapping {
                    va_offset: 0,
                    len: g,
                    section: sec3,
                    section_offset: 0,
                }],
            ),
            PhysicalMapTargetOutcome::Mapped
        );
        assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: dest3 as u64,
            backing_va: backing2 as u64,
            byte_len: g64,
        }]));
        assert_eq!(
            ctx.resolve_backing_alias(dest3 as u64, 0x100),
            BackingAlias::ContiguousBacking {
                backing_va: backing2 as u64,
            }
        );
        assert!(ctx.virtual_free(backing2, g, MEM_DECOMMIT));
        assert_eq!(
            ctx.resolve_backing_alias(dest3 as u64, 0x100),
            BackingAlias::NotAliased
        );

        assert!(ctx.virtual_free(dest, 0, MEM_RELEASE));
        assert!(ctx.virtual_free(dest2, 0, MEM_RELEASE));
        assert!(ctx.virtual_free(dest3, 0, MEM_RELEASE));
        assert!(ctx.virtual_free(backing2, 0, MEM_RELEASE));
    }

    #[test]
    fn backing_alias_concurrent_query_vs_remap_never_observes_torn_state() {
        use super::BackingAlias;
        use std::sync::atomic::{AtomicBool, Ordering};

        let ctx = test_kernel();
        let g = ALLOCATION_GRANULARITY;
        let g64 = g as u64;
        let backing = ctx.virtual_alloc_physical(0, 4 * g, 0);
        let dest = ctx.virtual_alloc_physical(0, 2 * g, 0);
        assert!(backing != 0 && dest != 0);

        let sec = Arc::new(PhysicalSection::allocate(4 * g).unwrap());
        assert_eq!(
            ctx.map_physical_runs(
                backing,
                4 * g,
                &[PhysicalMapping {
                    va_offset: 0,
                    len: 4 * g,
                    section: sec,
                    section_offset: 0,
                }],
            ),
            PhysicalMapTargetOutcome::Mapped
        );
        assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
            dest_va: dest as u64,
            backing_va: backing as u64,
            byte_len: 2 * g64,
        }]));

        let done = Arc::new(AtomicBool::new(false));
        let reader_ctx = Arc::clone(&ctx);
        let reader_done = Arc::clone(&done);
        let b0 = backing as u64;
        let b2 = backing as u64 + 2 * g64;
        let d0 = dest as u64;

        let reader = std::thread::spawn(move || {
            let mut iters = 0usize;
            while !reader_done.load(Ordering::Acquire) || iters < 64 {
                let res = reader_ctx.resolve_backing_alias(d0 + 0x100, 2 * g64 - 0x200);
                // Every atomic batch maps all 2 pages contiguously to either b0 or b2 (or
                // unmaps both together), so a torn half-remapped NonContiguousOrUnmapped state
                // must never be observed.
                let ok = match res {
                    BackingAlias::NotAliased => true,
                    BackingAlias::ContiguousBacking { backing_va } => {
                        backing_va == b0 + 0x100 || backing_va == b2 + 0x100
                    }
                    BackingAlias::NonContiguousOrUnmapped => false,
                };
                assert!(
                    ok,
                    "unexpected alias resolution during concurrent atomic remap: {res:?}"
                );
                iters += 1;
            }
        });

        for i in 0..80 {
            let target_backing = if i % 2 == 0 { b2 } else { b0 };
            assert!(ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Map {
                dest_va: d0,
                backing_va: target_backing,
                byte_len: 2 * g64,
            }]));
            if i % 7 == 0 {
                assert!(
                    ctx.apply_xbox_page_mappings(&[PhysicalPageMappingOp::Unmap {
                        dest_va: d0,
                        byte_len: 2 * g64,
                    }])
                );
            }
        }
        done.store(true, Ordering::Release);
        reader.join().unwrap();

        assert!(ctx.virtual_free(dest, 0, MEM_RELEASE));
        assert!(ctx.virtual_free(backing, 0, MEM_RELEASE));
    }
}
