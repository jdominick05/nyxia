use std::collections::{BTreeMap, HashMap};
#[cfg(test)]
use std::num::NonZeroUsize;
use std::sync::Arc;

use nyxia_os::VirtualRegion;

use super::allocation::{GuestAllocation, HostReservation};
use super::backing::BackingAliasTable;
use super::ledger::GuestMemoryLedger;
use super::pin_release::PinReleaseState;
#[cfg(test)]
use super::pins::VirtualRangePin;
use super::pins::{PinOverlap, PinTable};
use super::types::VirtualAllocationOrigin;

#[derive(Debug, Default)]
pub(in crate::kernel) struct VirtualMemoryState {
    pub(in crate::kernel) allocations: BTreeMap<usize, GuestAllocation>,
    pub(in crate::kernel) reservations: HashMap<usize, HostReservation>,
    pub(super) pins: PinTable,
    pub(super) page_mapping_aliases: BackingAliasTable,
    pub(in crate::kernel) ledger: Arc<GuestMemoryLedger>,
    pub(super) pin_release: PinReleaseState,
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
        self.pins.has_overlapping_pin(start, end)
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
        self.pins.has_overlapping_writable_pin(start, end)
    }

    /// Check whether any live pin overlaps `[start, end)` without recording a final rejection.
    pub(super) fn check_free_pin(&self, start: usize, end: usize) -> PinOverlap {
        self.pins.check_overlap_for_free(start, end)
    }

    /// Record a final pin-rejected free in the guest memory ledger.
    pub(super) fn record_rejected_free_for_overlap(
        &self,
        overlap: PinOverlap,
        start: usize,
        end: usize,
    ) {
        match overlap {
            PinOverlap::None => {}
            PinOverlap::Other => {
                self.ledger
                    .record_rejected_free(false, end.saturating_sub(start));
            }
            PinOverlap::Import => {
                self.ledger
                    .record_rejected_free(true, end.saturating_sub(start));
            }
        }
    }

    /// Insert a synthetic pin directly into the pin table for tests that bypass page-state
    /// validation (such as verifying decommit rejects a pin before skipping uncommitted pages).
    #[cfg(test)]
    pub(in crate::kernel) fn insert_test_pin(
        &self,
        start: usize,
        end: usize,
        writable: bool,
        import: bool,
    ) -> VirtualRangePin {
        let start = NonZeroUsize::new(start).expect("test pin start must be non-zero");
        self.pins.insert(start, end, writable, import)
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

/// Returned by [`crate::kernel::KernelContext::try_query_virtual_allocation`] when a writer
/// currently holds the guest virtual-memory lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtualMemoryBusy;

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
