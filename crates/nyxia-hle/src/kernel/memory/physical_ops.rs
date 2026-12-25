use std::sync::Arc;

use nyxia_os::{ALLOCATION_GRANULARITY, PhysicalMapping};

use crate::kernel::{
    ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, ERROR_SUCCESS, KernelContext, PAGE_READWRITE,
    set_last_error,
};

use super::allocation::PageState;
use super::backing::{
    BackingAlias, PhysicalMapTargetOutcome, PhysicalPageMappingOp, PhysicalPageMappingOutcome,
};
use super::state::VirtualMemoryState;

impl KernelContext {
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
        self.apply_xbox_page_mappings_attempt(ops, true) == PhysicalPageMappingOutcome::Applied
    }

    /// Atomically validate and apply a batch of Xbox GPU virtual-memory page mapping operations,
    /// distinguishing phase-1 [`PhysicalPageMappingOutcome::OverlappingPin`] rejections from
    /// non-retryable failures.
    ///
    /// When `trace_overlapping_pin` is `false`, transient `overlapping_pin` rejections skip
    /// emitting a capped HLE trace line so bounded retry callers only trace once on exhaustion.
    pub fn apply_xbox_page_mappings_attempt(
        &self,
        ops: &[PhysicalPageMappingOp],
        trace_overlapping_pin: bool,
    ) -> PhysicalPageMappingOutcome {
        if ops.is_empty() {
            return PhysicalPageMappingOutcome::Applied;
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
                        return PhysicalPageMappingOutcome::Failed;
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
                        return PhysicalPageMappingOutcome::Failed;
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
                        return PhysicalPageMappingOutcome::Failed;
                    };
                    if guard.has_overlapping_pin(dest, dest_end) {
                        set_last_error(ERROR_INVALID_ADDRESS);
                        if trace_overlapping_pin {
                            trace_xbox_page_mapping_rejected(
                                op_idx,
                                op_count,
                                "map",
                                byte_len,
                                "overlapping_pin",
                            );
                        }
                        return PhysicalPageMappingOutcome::OverlappingPin;
                    }
                    let (dest_base, reservation_base, page_size) =
                        match lookup_physical_dest(&guard, dest, total_len) {
                            Ok(info) => info,
                            Err(reason) => {
                                set_last_error(ERROR_INVALID_ADDRESS);
                                trace_xbox_page_mapping_rejected(
                                    op_idx, op_count, "map", byte_len, reason,
                                );
                                return PhysicalPageMappingOutcome::Failed;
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
                        return PhysicalPageMappingOutcome::Failed;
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
                        return PhysicalPageMappingOutcome::Failed;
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
                        return PhysicalPageMappingOutcome::Failed;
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
                        return PhysicalPageMappingOutcome::Failed;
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
                        return PhysicalPageMappingOutcome::Failed;
                    };
                    if guard.has_overlapping_pin(dest, dest_end) {
                        set_last_error(ERROR_INVALID_ADDRESS);
                        if trace_overlapping_pin {
                            trace_xbox_page_mapping_rejected(
                                op_idx,
                                op_count,
                                "unmap",
                                byte_len,
                                "overlapping_pin",
                            );
                        }
                        return PhysicalPageMappingOutcome::OverlappingPin;
                    }
                    let (dest_base, reservation_base, page_size) =
                        match lookup_physical_dest(&guard, dest, total_len) {
                            Ok(info) => info,
                            Err(reason) => {
                                set_last_error(ERROR_INVALID_ADDRESS);
                                trace_xbox_page_mapping_rejected(
                                    op_idx, op_count, "unmap", byte_len, reason,
                                );
                                return PhysicalPageMappingOutcome::Failed;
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
                        return PhysicalPageMappingOutcome::Failed;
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
                        return PhysicalPageMappingOutcome::Failed;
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
                        return PhysicalPageMappingOutcome::Failed;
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
                        return PhysicalPageMappingOutcome::Failed;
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
                        return PhysicalPageMappingOutcome::Failed;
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
                        return PhysicalPageMappingOutcome::Failed;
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
        PhysicalPageMappingOutcome::Applied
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
