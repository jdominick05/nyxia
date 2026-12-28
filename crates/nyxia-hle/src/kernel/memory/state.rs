use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, RwLock};

use nyxia_os::VirtualRegion;

use super::allocation::{GuestAllocation, HostReservation};
use super::backing::BackingAliasTable;
use super::ledger::GuestMemoryLedger;
use super::types::VirtualAllocationOrigin;

#[derive(Debug, Clone, Copy)]
pub(in crate::kernel) struct PinnedRange {
    pub(in crate::kernel) id: u64,
    pub(in crate::kernel) start: usize,
    pub(in crate::kernel) end: usize,
    pub(in crate::kernel) writable: bool,
    /// Held for the lifetime of a zero-copy import rather than a short read or write.
    pub(in crate::kernel) import: bool,
}

#[derive(Debug, Default)]
pub(in crate::kernel) struct VirtualMemoryState {
    pub(in crate::kernel) allocations: BTreeMap<usize, GuestAllocation>,
    pub(in crate::kernel) reservations: HashMap<usize, HostReservation>,
    pub(in crate::kernel) pinned_ranges: Vec<PinnedRange>,
    pub(super) next_pin_id: u64,
    pub(super) page_mapping_aliases: BackingAliasTable,
    pub(super) ledger: Arc<GuestMemoryLedger>,
}

impl VirtualMemoryState {
    /// Locate the unique live allocation containing `[addr, addr + size)` in O(log N) time.
    ///
    /// Relies on the invariant that `allocations` is keyed by `alloc.region.base()` and all live
    /// allocation regions are pairwise disjoint.
    pub(in crate::kernel) fn find_containing(
        &self,
        addr: usize,
        size: usize,
    ) -> Option<&GuestAllocation> {
        let (&base, alloc) = self.allocations.range(..=addr).next_back()?;
        debug_assert_eq!(base, alloc.region.base());
        alloc.contains(addr, size).then_some(alloc)
    }

    pub(super) fn has_overlapping_pin(&self, start: usize, end: usize) -> bool {
        self.pinned_ranges
            .iter()
            .any(|pin| start < pin.end && pin.start < end)
    }

    pub(super) fn has_overlapping_allocation(&self, start: usize, end: usize) -> bool {
        if start >= end || self.allocations.is_empty() {
            return false;
        }
        self.allocations
            .range(..end)
            .next_back()
            .is_some_and(|(&base, alloc)| base.saturating_add(alloc.region.size()) > start)
    }

    pub(super) fn has_overlapping_writable_pin(&self, start: usize, end: usize) -> bool {
        self.pinned_ranges
            .iter()
            .any(|pin| pin.writable && start < pin.end && pin.start < end)
    }

    pub(super) fn host_region_for(&self, reservation_base: usize) -> Option<VirtualRegion> {
        self.reservations.get(&reservation_base).map(|reservation| {
            VirtualRegion::from_raw(
                reservation.region.base(),
                reservation.region.size(),
                reservation.region.is_write_watched(),
            )
        })
    }

    pub(super) fn insert_reservation_and_piece(
        &mut self,
        region: VirtualRegion,
        piece: GuestAllocation,
    ) {
        let host_base = region.base();
        self.reservations.insert(
            host_base,
            HostReservation {
                region,
                piece_count: 1,
            },
        );
        self.insert_allocation(piece);
    }

    /// Track `piece` and start counting its committed bytes.
    pub(super) fn insert_allocation(&mut self, mut piece: GuestAllocation) {
        piece.attach_charge(Arc::clone(&self.ledger));
        self.allocations.insert(piece.region.base(), piece);
    }

    /// Count a release or decommit of `[start, end)` that a pin is about to reject.
    pub(super) fn note_rejected_free(&self, start: usize, end: usize) {
        let import_pinned = self
            .pinned_ranges
            .iter()
            .any(|pin| pin.import && start < pin.end && pin.start < end);
        self.ledger
            .record_rejected_free(import_pinned, end.saturating_sub(start));
    }

    pub(super) fn remove_piece_and_release_if_last(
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
    pub(super) state: Arc<RwLock<VirtualMemoryState>>,
    pub(super) pin_id: u64,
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
    /// Whether the containing reservation is backed by an external GPU-coherent heap (e.g. ReBAR).
    pub is_gpu_coherent: bool,
    /// Allocation origin category recorded when the reservation was created.
    pub origin: VirtualAllocationOrigin,
}
