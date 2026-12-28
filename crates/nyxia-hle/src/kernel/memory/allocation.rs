use std::collections::BTreeMap;
use std::sync::Arc;

use nyxia_os::{ALLOCATION_GRANULARITY, PhysicalMapping, PhysicalSection, VirtualRegion};

use crate::kernel::PAGE_NOACCESS;

use super::helpers::{is_readable_win32_protection, is_writable_win32_protection};
use super::ledger::{GuestCharge, GuestMemoryLedger};
use super::types::{
    GpuHeapAllocation, GuestGpuHeapAllocator, HostBackingKind, VirtualAllocationOrigin,
};

#[derive(Debug)]
pub(in crate::kernel) struct HostReservation {
    pub(in crate::kernel) region: VirtualRegion,
    pub(super) piece_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::kernel) struct PageState {
    pub(in crate::kernel) committed: bool,
    pub(in crate::kernel) protection: u32,
}

impl PageState {
    pub(in crate::kernel) const UNCOMMITTED: Self = Self {
        committed: false,
        protection: PAGE_NOACCESS,
    };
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
pub(in crate::kernel) struct GuestAllocation {
    pub(super) region: VirtualRegion,
    pub(super) reservation_base: usize,
    pub(super) is_placeholder: bool,
    pub(super) was_placeholder: bool,
    pub(super) is_physical: bool,
    pub(super) is_gpu_coherent: bool,
    pub(super) origin: VirtualAllocationOrigin,
    pub(super) backing_kind: HostBackingKind,
    pub(super) xmem_flags: u64,
    pub(in crate::kernel) page_count: usize,
    /// Coalesced run-length map keyed by run start page index (`0 <= k < page_count`).
    ///
    /// Invariants:
    /// - When `page_count == 0`, `runs` is empty.
    /// - When `page_count > 0`, `0` is always a key, every key is `< page_count`,
    ///   and no two adjacent entries share the same [`PageState`].
    pub(in crate::kernel) runs: BTreeMap<usize, PageState>,
    /// Coalesced physical-section backing runs keyed by relative byte offset from
    /// `region.base()` (always 64 KiB-aligned, pairwise disjoint, coalesced when
    /// adjacent entries share the same `Arc<PhysicalSection>` and contiguous offset).
    pub(super) physical_runs: BTreeMap<usize, PhysicalBackingRun>,
    pub(super) page_size: usize,
    /// Committed bytes counted in the owning context's ledger; detached until tracked.
    pub(in crate::kernel) charge: GuestCharge,
}

impl GuestAllocation {
    /// Count this allocation's current committed and section-backed bytes in `ledger`.
    pub(super) fn attach_charge(&mut self, ledger: Arc<GuestMemoryLedger>) {
        let committed = self.committed_pages_in(0..self.page_count) * self.page_size;
        let section = self.physical_runs.values().map(|run| run.len).sum();
        self.charge = GuestCharge::new(
            ledger,
            self.origin,
            self.is_external_gpu_heap(),
            committed,
            section,
        );
    }

    /// Committed pages in `range` in O(touched runs * log R).
    fn committed_pages_in(&self, range: std::ops::Range<usize>) -> usize {
        let mut cursor = range.start;
        let mut committed = 0;
        while cursor < range.end.min(self.page_count) {
            let (_, run_end, state) = self.run_at(cursor);
            let upto = run_end.min(range.end);
            if state.committed {
                committed += upto - cursor;
            }
            cursor = upto;
        }
        committed
    }

    pub(super) fn new_runs(page_count: usize, initial: PageState) -> BTreeMap<usize, PageState> {
        let mut runs = BTreeMap::new();
        if page_count > 0 {
            runs.insert(0, initial);
        }
        runs
    }

    pub(in crate::kernel) fn placeholder(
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
            is_gpu_coherent: false,
            origin: VirtualAllocationOrigin::XMemVirtualAlloc,
            backing_kind: HostBackingKind::PhysicalPlaceholder,
            xmem_flags,
            page_count,
            runs: Self::new_runs(page_count, PageState::UNCOMMITTED),
            physical_runs: BTreeMap::new(),
            page_size,
            charge: GuestCharge::default(),
        }
    }

    pub(super) fn is_external_gpu_heap(&self) -> bool {
        matches!(self.backing_kind, HostBackingKind::ExternalGpuHeap(_))
    }

    pub(in crate::kernel) fn take_external_gpu_heap(
        &mut self,
    ) -> Option<(GpuHeapAllocation, Arc<dyn GuestGpuHeapAllocator>)> {
        match &mut self.backing_kind {
            HostBackingKind::ExternalGpuHeap(backing) => backing.take(),
            HostBackingKind::OsVirtual | HostBackingKind::PhysicalPlaceholder => None,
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
    pub(in crate::kernel) fn run_at(&self, page_idx: usize) -> (usize, usize, PageState) {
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
    pub(in crate::kernel) fn set_range_state(
        &mut self,
        range: std::ops::Range<usize>,
        state: PageState,
    ) {
        if range.start >= range.end {
            return;
        }
        debug_assert!(range.end <= self.page_count);
        if self.charge.is_attached() {
            let removed = self.committed_pages_in(range.clone()) * self.page_size;
            let added = if state.committed {
                range.len() * self.page_size
            } else {
                0
            };
            self.charge.replace_committed(removed, added);
        }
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
    pub(in crate::kernel) fn set_range_protection(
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
    pub(in crate::kernel) fn is_range_committed_and_readable(
        &self,
        range: std::ops::Range<usize>,
    ) -> bool {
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
    pub(in crate::kernel) fn has_committed_in_range(&self, range: std::ops::Range<usize>) -> bool {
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

    pub(in crate::kernel) fn has_committed_pages(&self) -> bool {
        self.runs.values().any(|s| s.committed)
    }

    pub(in crate::kernel) fn reset_uncommitted(&mut self) {
        self.runs = Self::new_runs(self.page_count, PageState::UNCOMMITTED);
        self.physical_runs.clear();
        self.charge.clear();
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
            self.charge
                .remove_section(end.min(range_end).saturating_sub(start.max(range_start)));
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
            self.charge.add_section(run.len);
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
