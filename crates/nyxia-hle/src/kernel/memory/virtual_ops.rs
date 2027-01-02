use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::sync::Arc;

use nyxia_os::pin_retry::retry_over_pins;
use nyxia_os::{ALLOCATION_GRANULARITY, MemoryProtection, VirtualRegion};

use crate::error::{HleError, HleResult};
use crate::kernel::{
    ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, ERROR_SUCCESS,
    KernelContext, MEM_COALESCE_PLACEHOLDERS, MEM_COMMIT, MEM_DECOMMIT, MEM_PHYSICAL,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_RESERVE, set_last_error,
};

use super::allocation::{GuestAllocation, PageState};
use super::helpers::{
    align_down_usize, align_up_usize, is_readable_win32_protection, is_writable_win32_protection,
    win32_to_memory_protection,
};
use super::ledger::GuestCharge;
use super::physical_change::PIN_WAIT;
use super::pin_release::PinReleaseScope;
use super::pins::{PinOverlap, VirtualRangePin, VirtualRangePinBatch};
use super::state::{VirtualAllocationInfo, VirtualMemoryState};
use super::types::{
    ExternalGpuHeapBacking, GUEST_VA_LIMIT_40BIT, GuestGpuHeapAllocator, HostBackingKind,
    VirtualAllocationOrigin,
};

/// Whether every page of `[addr, end)` is committed and CPU-readable, or CPU-writable if
/// `writable`, in allocations that are not placeholders.
fn range_allows(state: &VirtualMemoryState, addr: usize, end: usize, writable: bool) -> bool {
    let mut cursor = addr;
    while cursor < end {
        let Some(alloc) = state.find_containing(cursor, 1) else {
            return false;
        };
        if alloc.is_placeholder {
            return false;
        }
        let base = alloc.region.base();
        let Some(alloc_end) = base.checked_add(alloc.region.size()) else {
            return false;
        };
        let chunk_end = end.min(alloc_end);
        let first_page = (cursor - base) / alloc.page_size;
        let last_page = (chunk_end - base).div_ceil(alloc.page_size);
        let valid = if writable {
            alloc.is_range_committed_and_writable(first_page..last_page)
        } else {
            alloc.is_range_committed_and_readable(first_page..last_page)
        };
        if !valid || chunk_end <= cursor {
            return false;
        }
        cursor = chunk_end;
    }
    true
}

impl KernelContext {
    /// Install an optional external GPU-coherent heap allocator (for example, ReBAR slabs)
    /// used by [`Self::virtual_alloc_graphics`]. May only be set once per context.
    ///
    /// Returns `true` if installed, or `false` if an allocator was already set.
    pub fn set_gpu_heap_allocator(&self, allocator: Arc<dyn GuestGpuHeapAllocator>) -> bool {
        self.gpu_heap_allocator.set(allocator).is_ok()
    }

    /// Return the installed external GPU-coherent heap allocator, if any.
    #[must_use]
    pub fn gpu_heap_allocator(&self) -> Option<&Arc<dyn GuestGpuHeapAllocator>> {
        self.gpu_heap_allocator.get()
    }

    /// Set the opt-in [`RebarEligibilityMode`] controlling which committed `XMemVirtualAlloc`
    /// calls may route into [`Self::virtual_alloc_graphics`].
    pub fn set_rebar_eligibility_mode(&self, mode: super::types::RebarEligibilityMode) {
        self.rebar_eligibility_mode
            .store(mode as u8, std::sync::atomic::Ordering::Release);
    }

    /// Return the currently configured [`RebarEligibilityMode`].
    #[must_use]
    pub fn rebar_eligibility_mode(&self) -> super::types::RebarEligibilityMode {
        super::types::RebarEligibilityMode::from_u8(
            self.rebar_eligibility_mode
                .load(std::sync::atomic::Ordering::Acquire),
        )
    }

    /// Attempt to satisfy a `MEM_GRAPHICS` virtual allocation from the installed
    /// [`GuestGpuHeapAllocator`].
    ///
    /// Only activates when `requested_addr == 0`, `MEM_COMMIT` is set, `MEM_PHYSICAL` is not
    /// set, an allocator is installed, and the returned slab fits strictly within the 40-bit
    /// guest VA ceiling (`base + size <= 1 << 40`), is 64 KiB-aligned, covers the aligned
    /// request size, and does not overlap any existing allocation. Invalid or over-ceiling
    /// slabs are retired immediately and `None` is returned so the caller can fall back cleanly
    /// to OS virtual memory.
    pub fn virtual_alloc_graphics(
        &self,
        requested_addr: usize,
        size: usize,
        allocation_type: u32,
        protect: u32,
    ) -> Option<usize> {
        if requested_addr != 0 || size == 0 || (allocation_type & MEM_PHYSICAL) != 0 {
            return None;
        }
        let _ = win32_to_memory_protection(protect)?;
        if (allocation_type & MEM_COMMIT) == 0 {
            return None;
        }
        let allocator = self.gpu_heap_allocator.get()?;
        let aligned_size = align_up_usize(size, ALLOCATION_GRANULARITY)?;
        let alloc = allocator.try_alloc(aligned_size, ALLOCATION_GRANULARITY)?;
        let page_size = self.memory.page_size();
        let valid_end = alloc.base.checked_add(alloc.size);
        let fits_40bit = valid_end.is_some_and(|end| (end as u64) <= GUEST_VA_LIMIT_40BIT);
        if alloc.base == 0
            || alloc.size < aligned_size
            || !alloc.base.is_multiple_of(ALLOCATION_GRANULARITY)
            || !alloc.size.is_multiple_of(page_size)
            || !fits_40bit
        {
            allocator.retire(alloc);
            return None;
        }
        let end = valid_end.unwrap_or(0);
        let page_count = alloc.size / page_size;
        let piece = GuestAllocation {
            region: VirtualRegion::from_raw(alloc.base, alloc.size, false),
            reservation_base: alloc.base,
            is_placeholder: false,
            was_placeholder: false,
            is_physical: false,
            is_gpu_coherent: true,
            origin: VirtualAllocationOrigin::XMemGraphics,
            backing_kind: HostBackingKind::ExternalGpuHeap(ExternalGpuHeapBacking::new(
                alloc,
                Arc::clone(allocator),
            )),
            xmem_flags: 0,
            page_count,
            runs: GuestAllocation::new_runs(
                page_count,
                PageState {
                    committed: true,
                    protection: protect,
                },
            ),
            physical_runs: BTreeMap::new(),
            page_size,
            charge: GuestCharge::default(),
        };
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if guard.has_overlapping_allocation(alloc.base, end) {
            drop(guard);
            // Dropping `piece` retires `alloc` outside the lock via `ExternalGpuHeapBacking::drop`.
            return None;
        }
        guard.insert_allocation(piece);
        set_last_error(ERROR_SUCCESS);
        Some(alloc.base)
    }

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
        self.virtual_alloc_with_origin(
            addr,
            size,
            alloc_type,
            win32_protect,
            VirtualAllocationOrigin::VirtualAlloc,
        )
    }

    /// Guest `VirtualAlloc` implementation tagging newly created reservations with `origin`.
    ///
    /// Returns the base virtual address on success, or `0` on failure.
    pub fn virtual_alloc_with_origin(
        &self,
        addr: usize,
        size: usize,
        alloc_type: u32,
        win32_protect: u32,
        origin: VirtualAllocationOrigin,
    ) -> usize {
        self.virtual_alloc_with_origin_and_align(
            addr,
            size,
            alloc_type,
            win32_protect,
            origin,
            ALLOCATION_GRANULARITY,
        )
    }

    /// Guest `VirtualAlloc` implementation tagging newly created reservations with `origin` and
    /// enforcing an explicit power-of-two `alignment >= ALLOCATION_GRANULARITY`.
    ///
    /// Returns the base virtual address on success, or `0` on failure.
    pub fn virtual_alloc_with_origin_and_align(
        &self,
        addr: usize,
        size: usize,
        alloc_type: u32,
        win32_protect: u32,
        origin: VirtualAllocationOrigin,
        alignment: usize,
    ) -> usize {
        if size == 0 || alignment < ALLOCATION_GRANULARITY || !alignment.is_power_of_two() {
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
            let region = match if addr != 0 {
                self.memory.reserve_at(Some(addr), reserve_size, alignment)
            } else {
                self.memory.reserve(reserve_size, alignment)
            } {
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
                is_gpu_coherent: false,
                origin,
                backing_kind: HostBackingKind::OsVirtual,
                xmem_flags: 0,
                page_count,
                runs: GuestAllocation::new_runs(page_count, PageState::UNCOMMITTED),
                physical_runs: BTreeMap::new(),
                page_size,
                charge: GuestCharge::default(),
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
        let (
            target_base,
            reservation_base,
            page_start,
            page_end,
            is_placeholder,
            is_external_gpu_heap,
        ) = {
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
                alloc.is_external_gpu_heap(),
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
        if is_external_gpu_heap {
            // External GPU-coherent slabs stay mapped and committed; never call OS VirtualAlloc.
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
            return target_base + page_start;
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
            is_gpu_coherent: false,
            origin: VirtualAllocationOrigin::MemPhysical,
            backing_kind: HostBackingKind::PhysicalPlaceholder,
            xmem_flags,
            page_count,
            runs: GuestAllocation::new_runs(page_count, PageState::UNCOMMITTED),
            physical_runs: BTreeMap::new(),
            page_size,
            charge: GuestCharge::default(),
        };
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        guard.insert_reservation_and_piece(region, piece);
        set_last_error(ERROR_SUCCESS);
        base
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
        if is_physical {
            alloc.origin = VirtualAllocationOrigin::MemPhysical;
            alloc
                .charge
                .set_origin(VirtualAllocationOrigin::MemPhysical);
        }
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

    fn query_virtual_allocation_in_state(
        guard: &super::state::VirtualMemoryState,
        addr: usize,
    ) -> Option<VirtualAllocationInfo> {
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
            is_gpu_coherent: alloc.is_gpu_coherent,
            origin: alloc.origin,
        })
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
        Self::query_virtual_allocation_in_state(&guard, addr)
    }

    /// Non-blocking variant of [`Self::query_virtual_allocation`].
    ///
    /// Returns `Ok(info)` when the `virtual_memory` read lock is immediately available, or
    /// `Err(VirtualMemoryBusy)` when a writer currently holds it (for example during an OS VM
    /// syscall).
    pub fn try_query_virtual_allocation(
        &self,
        addr: usize,
    ) -> Result<Option<VirtualAllocationInfo>, super::state::VirtualMemoryBusy> {
        let guard = match self.virtual_memory.try_read() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                return Err(super::state::VirtualMemoryBusy);
            }
        };
        Ok(Self::query_virtual_allocation_in_state(&guard, addr))
    }

    /// Query the read-only logical XMem extent (`XMemAlloc` `requested_size` or `XMemMapping`
    /// interval) covering `addr`, if any.
    #[must_use]
    pub fn query_guest_logical_extent(
        &self,
        addr: usize,
    ) -> Option<crate::gamecore::GuestLogicalExtent> {
        crate::gamecore::query_xmem_logical_extent(addr)
    }

    /// Pin `[addr .. addr + size)` if it is completely covered by non-placeholder committed,
    /// CPU-readable guest virtual pages.
    ///
    /// While the returned [`VirtualRangePin`] is alive, `virtual_free` (`MEM_DECOMMIT` /
    /// `MEM_RELEASE` / `MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER`) and `virtual_protect` calls that
    /// revoke CPU readability fail closed with `ERROR_INVALID_ADDRESS` for any overlapping range.
    #[must_use]
    pub fn pin_virtual_range(&self, addr: usize, size: usize) -> Option<VirtualRangePin> {
        self.pin_virtual_range_inner(addr, size, false, false)
    }

    /// Atomically validate and pin all non-placeholder, committed, CPU-readable `(addr, size)`
    /// entries in `ranges` under a single `virtual_memory` read lock and a single `PinShard::slab`
    /// lock.
    ///
    /// Returns `(batch_pin, valid)` where `valid.len() == ranges.len()` and every index `i` with
    /// `valid[i] == true` is guaranteed committed, CPU-readable, and pinned until `batch_pin` is
    /// dropped.
    #[must_use]
    pub fn pin_virtual_ranges_readable(
        &self,
        ranges: &[(usize, usize)],
    ) -> (VirtualRangePinBatch, Vec<bool>) {
        if ranges.is_empty() {
            return (VirtualRangePinBatch::empty(), Vec::new());
        }
        let mut valid = vec![false; ranges.len()];
        let mut valid_ranges = Vec::with_capacity(ranges.len());
        let guard = self
            .virtual_memory
            .read()
            .unwrap_or_else(|e| e.into_inner());
        for (i, &(addr, size)) in ranges.iter().enumerate() {
            let Some(start) = NonZeroUsize::new(addr) else {
                continue;
            };
            if size == 0 {
                continue;
            }
            let Some(end) = addr.checked_add(size) else {
                continue;
            };
            if range_allows(&guard, addr, end, false) {
                valid[i] = true;
                valid_ranges.push((start, end));
            }
        }
        let batch_pin = guard.pins.insert_batch(&valid_ranges, false, false);
        (batch_pin, valid)
    }

    /// Query and pin all non-placeholder, committed, CPU-readable sub-runs intersecting
    /// `[range_start, range_end)` aligned inward to `align_step` relative to `align_base` under
    /// a single `virtual_memory` read lock, coalescing contiguous readable runs so fewer pins are
    /// inserted.
    ///
    /// Stops at the first unmapped address or after `max_steps` region steps, matching per-region
    /// `query_virtual_allocation` + `pin_virtual_range` traversal without repeated lock
    /// acquisitions or per-page re-walks.
    #[must_use]
    pub fn query_and_pin_readable_runs(
        &self,
        range_start: usize,
        range_end: usize,
        align_base: usize,
        align_step: usize,
        max_steps: usize,
    ) -> Vec<(usize, usize, VirtualRangePin)> {
        if range_start < align_base || range_end <= range_start || align_step == 0 || max_steps == 0
        {
            return Vec::new();
        }
        let guard = self
            .virtual_memory
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        let mut pending: Option<(usize, usize)> = None;
        let flush_pending =
            |pending: &mut Option<(usize, usize)>,
             out: &mut Vec<(usize, usize, VirtualRangePin)>| {
                let Some((raw_start, raw_end)) = pending.take() else {
                    return;
                };
                let (Some(rel_start), Some(rel_end)) = (
                    raw_start.checked_sub(align_base),
                    raw_end.checked_sub(align_base),
                ) else {
                    return;
                };
                let Some(aligned_rel_start) =
                    rel_start.div_ceil(align_step).checked_mul(align_step)
                else {
                    return;
                };
                let aligned_rel_end = (rel_end / align_step) * align_step;
                if aligned_rel_start >= aligned_rel_end {
                    return;
                }
                let (Some(sub_addr), Some(sub_end)) = (
                    align_base.checked_add(aligned_rel_start),
                    align_base.checked_add(aligned_rel_end),
                ) else {
                    return;
                };
                let Some(start) = NonZeroUsize::new(sub_addr) else {
                    return;
                };
                let pin = guard.pins.insert(start, sub_end, false, false);
                out.push((sub_addr, sub_end - sub_addr, pin));
            };

        let mut cursor = range_start;
        let mut steps = 0usize;
        while cursor < range_end && steps < max_steps {
            steps += 1;
            let Some(alloc) = guard.find_containing(cursor, 1) else {
                break;
            };
            let alloc_base = alloc.region.base();
            let page_idx = (cursor - alloc_base) / alloc.page_size;
            let (start_idx, end_idx, state) = alloc.run_at(page_idx);
            let region_base = alloc_base + start_idx * alloc.page_size;
            let region_size = (end_idx - start_idx) * alloc.page_size;
            if region_size == 0 {
                break;
            }
            let Some(region_end) = region_base.checked_add(region_size) else {
                break;
            };
            if cursor < region_base || region_end <= cursor {
                break;
            }
            let sub_end = region_end.min(range_end);
            if !alloc.is_placeholder
                && state.committed
                && is_readable_win32_protection(state.protection)
            {
                match &mut pending {
                    Some((_, end)) if *end == cursor => *end = sub_end,
                    _ => {
                        flush_pending(&mut pending, &mut out);
                        pending = Some((cursor, sub_end));
                    }
                }
            } else {
                flush_pending(&mut pending, &mut out);
            }
            cursor = sub_end;
        }
        flush_pending(&mut pending, &mut out);
        out
    }

    /// [`Self::pin_virtual_range`] for a pin held as long as a zero-copy import of the range.
    ///
    /// Pinning behaves identically; only the rejected-free counters tell the two apart.
    #[must_use]
    pub fn pin_virtual_range_for_import(
        &self,
        addr: usize,
        size: usize,
    ) -> Option<VirtualRangePin> {
        self.pin_virtual_range_inner(addr, size, false, true)
    }

    /// Pin `[addr .. addr + size)` if it is completely covered by committed, CPU-writable guest
    /// virtual pages.
    ///
    /// While the returned [`VirtualRangePin`] is alive, `virtual_free`, `virtual_protect`, and
    /// `virtual_alloc` recommit calls that decommit, release, or revoke writability fail closed
    /// with `ERROR_INVALID_ADDRESS` for any overlapping range.
    #[must_use]
    pub fn pin_virtual_range_writable(&self, addr: usize, size: usize) -> Option<VirtualRangePin> {
        self.pin_virtual_range_inner(addr, size, true, false)
    }

    /// Whether [`Self::pin_virtual_range_writable`] would succeed now. Takes no pin and changes
    /// nothing, so no guest `VirtualFree` or `VirtualProtect` can fail because of the question.
    #[must_use]
    pub fn is_virtual_range_writable(&self, addr: usize, size: usize) -> bool {
        let Some(end) = addr.checked_add(size).filter(|_| addr != 0 && size != 0) else {
            return false;
        };
        let guard = self
            .virtual_memory
            .read()
            .unwrap_or_else(|e| e.into_inner());
        range_allows(&guard, addr, end, true)
    }

    /// Pins handed out so far, so that a test can tell whether a call took one.
    #[cfg(test)]
    pub(crate) fn virtual_pins_taken(&self) -> u64 {
        let guard = self
            .virtual_memory
            .read()
            .unwrap_or_else(|e| e.into_inner());
        guard.pins.pins_taken()
    }

    fn pin_virtual_range_inner(
        &self,
        addr: usize,
        size: usize,
        writable: bool,
        import: bool,
    ) -> Option<VirtualRangePin> {
        let start = NonZeroUsize::new(addr)?;
        if size == 0 {
            return None;
        }
        let end = addr.checked_add(size)?;
        let guard = self
            .virtual_memory
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if !range_allows(&guard, addr, end, writable) {
            return None;
        }
        Some(guard.pins.insert(start, end, writable, import))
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
        let (
            target_base,
            reservation_base,
            page_start,
            page_end,
            is_placeholder,
            is_external_gpu_heap,
        ) = {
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
                alloc.is_external_gpu_heap(),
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
        if !is_external_gpu_heap {
            let Some(host_region) = guard.host_region_for(reservation_base) else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return Err(HleError::InvalidArgument(
                    "host reservation missing for guest allocation".into(),
                ));
            };
            let host_offset = (target_base - reservation_base) + page_start;
            self.memory
                .protect(&host_region, host_offset, page_end - page_start, prot)?;
        }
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

    fn run_virtual_free_with_pin_retry(
        &self,
        op: &'static str,
        mut attempt: impl FnMut() -> Result<(), FreeAttemptErr>,
    ) -> bool {
        let mut released = Vec::new();
        let mut retries = 0usize;
        let mut met_pin = false;
        let result = retry_over_pins(PIN_WAIT, |is_last| {
            let res = attempt();
            let pinned = match res {
                Err(FreeAttemptErr::Pinned {
                    kind: PinOverlap::Import,
                    start,
                    end,
                }) => {
                    met_pin = true;
                    if !is_last {
                        let req = [(start as u64, end as u64)];
                        released.extend(self.release_guest_imports(&req, PinReleaseScope::All));
                        retries += 1;
                    }
                    true
                }
                Err(FreeAttemptErr::Pinned {
                    kind: PinOverlap::Other,
                    ..
                }) => {
                    // Non-evictable pin (with zero overlapping import pins): fail fast without
                    // invoking import releasers or spinning for `PIN_WAIT`.
                    met_pin = true;
                    false
                }
                _ => false,
            };
            (res, pinned)
        });
        if met_pin {
            let refused_by_pin = matches!(result, Err(FreeAttemptErr::Pinned { .. }));
            self.note_pinned_change(op, &released, retries, refused_by_pin);
        }
        match result {
            Ok(()) => {
                set_last_error(ERROR_SUCCESS);
                true
            }
            Err(FreeAttemptErr::BadParam) => {
                set_last_error(ERROR_INVALID_PARAMETER);
                false
            }
            Err(FreeAttemptErr::InvalidAddress) => {
                set_last_error(ERROR_INVALID_ADDRESS);
                false
            }
            Err(FreeAttemptErr::Pinned { kind, start, end }) => {
                let guard = self
                    .virtual_memory
                    .read()
                    .unwrap_or_else(|e| e.into_inner());
                guard.record_rejected_free_for_overlap(kind, start, end);
                drop(guard);
                set_last_error(ERROR_INVALID_ADDRESS);
                false
            }
        }
    }

    /// Guest `VirtualFree` implementation (`MEM_RELEASE`, `MEM_DECOMMIT`, and placeholder
    /// split/coalesce/free-back modifiers).
    ///
    /// Release and decommit operations that meet an import pin drop the `virtual_memory` lock,
    /// invoke registered guest pin releasers with [`PinReleaseScope::All`], and retry with full
    /// re-validation up to the shared pin-wait bound. Ranges blocked only by non-evictable pins
    /// fail fast without invoking import releasers or spinning.
    pub fn virtual_free(&self, addr: usize, size: usize, free_type: u32) -> bool {
        if free_type == MEM_RELEASE {
            if size != 0 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return false;
            }
            return self.run_virtual_free_with_pin_retry("VirtualFree(MEM_RELEASE)", || {
                let mut guard = self
                    .virtual_memory
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                let Some((
                    alloc_base,
                    alloc_size,
                    reservation_base,
                    is_physical,
                    is_external_gpu_heap,
                    needs_decommit,
                )) = guard.allocations.get(&addr).map(|a| {
                    (
                        a.region.base(),
                        a.region.size(),
                        a.reservation_base,
                        a.is_physical,
                        a.is_external_gpu_heap(),
                        a.has_committed_pages(),
                    )
                })
                else {
                    return Err(FreeAttemptErr::InvalidAddress);
                };
                let alloc_end = alloc_base.saturating_add(alloc_size);
                match guard.check_free_pin(alloc_base, alloc_end) {
                    PinOverlap::None => {}
                    kind => {
                        return Err(FreeAttemptErr::Pinned {
                            kind,
                            start: alloc_base,
                            end: alloc_end,
                        });
                    }
                }
                if is_external_gpu_heap {
                    let Some(mut alloc) = guard.allocations.remove(&addr) else {
                        return Err(FreeAttemptErr::InvalidAddress);
                    };
                    let external_retire = alloc.take_external_gpu_heap();
                    let cleared = guard
                        .page_mapping_aliases
                        .clear_range(alloc_base as u64, alloc_end as u64);
                    self.purge_sync_primitives_in_range(alloc_base, alloc_end);
                    drop(guard);
                    if cleared {
                        self.notify_guest_sparse_aliases_cleared(&[(
                            alloc_base as u64,
                            alloc_end as u64,
                        )]);
                    }
                    if let Some((gpu_alloc, gpu_allocator)) = external_retire {
                        gpu_allocator.retire(gpu_alloc);
                    }
                    return Ok(());
                }
                let is_last_piece = guard
                    .reservations
                    .get(&reservation_base)
                    .is_some_and(|r| r.piece_count <= 1);
                if !is_last_piece {
                    let Some(host_region) = guard.host_region_for(reservation_base) else {
                        return Err(FreeAttemptErr::InvalidAddress);
                    };
                    let host_offset = alloc_base - reservation_base;
                    if is_physical {
                        if self
                            .memory
                            .unmap_physical(&host_region, host_offset, alloc_size)
                            .is_err()
                        {
                            return Err(FreeAttemptErr::InvalidAddress);
                        }
                    } else if needs_decommit
                        && self
                            .memory
                            .decommit(&host_region, host_offset, alloc_size)
                            .is_err()
                    {
                        return Err(FreeAttemptErr::InvalidAddress);
                    }
                }
                let Some((_alloc, host_region_to_free)) =
                    guard.remove_piece_and_release_if_last(addr)
                else {
                    return Err(FreeAttemptErr::InvalidAddress);
                };
                let cleared = guard
                    .page_mapping_aliases
                    .clear_range(alloc_base as u64, alloc_end as u64);
                self.purge_sync_primitives_in_range(alloc_base, alloc_end);
                drop(guard);
                if cleared {
                    self.notify_guest_sparse_aliases_cleared(&[(
                        alloc_base as u64,
                        alloc_end as u64,
                    )]);
                }
                if let Some(region) = host_region_to_free
                    && self.memory.free(region).is_err()
                {
                    return Err(FreeAttemptErr::InvalidAddress);
                }
                Ok(())
            });
        }

        if free_type == (MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) {
            return self.run_virtual_free_with_pin_retry(
                "VirtualFree(MEM_PRESERVE_PLACEHOLDER)",
                || {
                    let mut guard = self
                        .virtual_memory
                        .write()
                        .unwrap_or_else(|e| e.into_inner());
                    let Some(alloc) = guard.allocations.get(&addr) else {
                        return Err(FreeAttemptErr::InvalidAddress);
                    };
                    if alloc.region.base() != addr {
                        return Err(FreeAttemptErr::InvalidAddress);
                    }
                    if alloc.is_placeholder {
                        if size == 0
                            || !size.is_multiple_of(ALLOCATION_GRANULARITY)
                            || size >= alloc.region.size()
                        {
                            return Err(FreeAttemptErr::BadParam);
                        }
                        let total_size = alloc.region.size();
                        let reservation_base = alloc.reservation_base;
                        let page_size = alloc.page_size;
                        let xmem_flags = alloc.xmem_flags;
                        let write_watch = alloc.region.is_write_watched();
                        let upper_base = addr + size;

                        guard.allocations.remove(&addr);
                        guard.insert_allocation(GuestAllocation::placeholder(
                            VirtualRegion::from_raw(addr, size, write_watch),
                            reservation_base,
                            page_size,
                            xmem_flags,
                        ));
                        guard.insert_allocation(GuestAllocation::placeholder(
                            VirtualRegion::from_raw(upper_base, total_size - size, write_watch),
                            reservation_base,
                            page_size,
                            xmem_flags,
                        ));
                        if let Some(reservation) = guard.reservations.get_mut(&reservation_base) {
                            reservation.piece_count = reservation.piece_count.saturating_add(1);
                        }
                        return Ok(());
                    }
                    if size == 0 && alloc.was_placeholder {
                        let total_size = alloc.region.size();
                        let alloc_end = addr.saturating_add(total_size);
                        let reservation_base = alloc.reservation_base;
                        let is_physical = alloc.is_physical;
                        let needs_decommit = alloc.has_committed_pages();
                        match guard.check_free_pin(addr, alloc_end) {
                            PinOverlap::None => {}
                            kind => {
                                return Err(FreeAttemptErr::Pinned {
                                    kind,
                                    start: addr,
                                    end: alloc_end,
                                });
                            }
                        }
                        let Some(host_region) = guard.host_region_for(reservation_base) else {
                            return Err(FreeAttemptErr::InvalidAddress);
                        };
                        let host_offset = addr - reservation_base;
                        if is_physical {
                            if self
                                .memory
                                .unmap_physical(&host_region, host_offset, total_size)
                                .is_err()
                            {
                                return Err(FreeAttemptErr::InvalidAddress);
                            }
                        } else if needs_decommit
                            && self
                                .memory
                                .decommit(&host_region, host_offset, total_size)
                                .is_err()
                        {
                            return Err(FreeAttemptErr::InvalidAddress);
                        }
                        if let Some(alloc_mut) = guard.allocations.get_mut(&addr) {
                            alloc_mut.reset_uncommitted();
                            alloc_mut.is_placeholder = true;
                            alloc_mut.was_placeholder = false;
                            alloc_mut.is_physical = false;
                            // A physical replace relabelled the charge; placeholders start as this origin.
                            alloc_mut
                                .charge
                                .set_origin(VirtualAllocationOrigin::XMemVirtualAlloc);
                        }
                        let cleared = guard
                            .page_mapping_aliases
                            .clear_range(addr as u64, alloc_end as u64);
                        drop(guard);
                        if cleared {
                            self.notify_guest_sparse_aliases_cleared(&[(
                                addr as u64,
                                alloc_end as u64,
                            )]);
                        }
                        return Ok(());
                    }
                    Err(FreeAttemptErr::BadParam)
                },
            );
        }

        if free_type == (MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) {
            let mut guard = self
                .virtual_memory
                .write()
                .unwrap_or_else(|e| e.into_inner());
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
            guard.insert_allocation(combined);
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
            return self.run_virtual_free_with_pin_retry("VirtualFree(MEM_DECOMMIT)", || {
                let mut guard = self
                    .virtual_memory
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                let Some((
                    base,
                    reservation_base,
                    page_start,
                    page_end,
                    is_placeholder,
                    is_external_gpu_heap,
                )) = guard.find_containing(addr, size).and_then(|alloc| {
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
                        alloc.is_external_gpu_heap(),
                    ))
                })
                else {
                    return Err(FreeAttemptErr::InvalidAddress);
                };
                if is_placeholder {
                    return Ok(());
                }
                let free_start = base.saturating_add(page_start);
                let free_end = base.saturating_add(page_end);
                match guard.check_free_pin(free_start, free_end) {
                    PinOverlap::None => {}
                    kind => {
                        return Err(FreeAttemptErr::Pinned {
                            kind,
                            start: free_start,
                            end: free_end,
                        });
                    }
                }
                if is_external_gpu_heap {
                    // Keep external GPU-coherent slabs mapped until `MEM_RELEASE`; never call OS decommit.
                    return Ok(());
                }
                let (first_idx, last_idx) = {
                    let Some(alloc) = guard.allocations.get(&base) else {
                        return Err(FreeAttemptErr::InvalidAddress);
                    };
                    let first_idx = page_start / alloc.page_size;
                    let last_idx = page_end / alloc.page_size;
                    if !alloc.has_committed_in_range(first_idx..last_idx) {
                        return Ok(());
                    }
                    (first_idx, last_idx)
                };
                let Some(host_region) = guard.host_region_for(reservation_base) else {
                    return Err(FreeAttemptErr::InvalidAddress);
                };
                let host_offset = (base - reservation_base) + page_start;
                if self
                    .memory
                    .decommit(&host_region, host_offset, page_end - page_start)
                    .is_err()
                {
                    return Err(FreeAttemptErr::InvalidAddress);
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
                let cleared = guard
                    .page_mapping_aliases
                    .clear_range(free_start as u64, free_end as u64);
                drop(guard);
                if cleared {
                    self.notify_guest_sparse_aliases_cleared(&[(
                        free_start as u64,
                        free_end as u64,
                    )]);
                }
                Ok(())
            });
        }

        set_last_error(ERROR_INVALID_PARAMETER);
        false
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FreeAttemptErr {
    BadParam,
    InvalidAddress,
    Pinned {
        kind: PinOverlap,
        start: usize,
        end: usize,
    },
}

#[cfg(test)]
mod query_and_pin_tests {
    use crate::kernel::{
        KernelContext, MEM_COMMIT, MEM_DECOMMIT, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY,
        PAGE_READWRITE,
    };

    #[test]
    fn query_and_pin_readable_runs_coalesces_respects_gaps_and_blocks_free() {
        let dir =
            std::env::temp_dir().join(format!("nyxia-query-and-pin-runs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let vfs = std::sync::Arc::new(nyxia_vfs::LooseDirVfs::open(&dir).expect("open temp vfs"));
        let ctx = KernelContext::new(
            vfs,
            nyxia_os::default_memory().into(),
            nyxia_os::default_clock().into(),
        );
        let page = ctx.memory.page_size();
        let total = page * 6;
        let base = ctx.virtual_alloc(0, total, MEM_RESERVE, PAGE_NOACCESS);
        assert_ne!(base, 0);

        // Layout: [RW][RO][NOACCESS][RW][UNCOMMITTED][RW]
        assert_ne!(ctx.virtual_alloc(base, page, MEM_COMMIT, PAGE_READWRITE), 0);
        assert_ne!(
            ctx.virtual_alloc(base + page, page, MEM_COMMIT, PAGE_READONLY),
            0
        );
        assert_ne!(
            ctx.virtual_alloc(base + 2 * page, page, MEM_COMMIT, PAGE_NOACCESS),
            0
        );
        assert_ne!(
            ctx.virtual_alloc(base + 3 * page, page, MEM_COMMIT, PAGE_READWRITE),
            0
        );
        assert_ne!(
            ctx.virtual_alloc(base + 5 * page, page, MEM_COMMIT, PAGE_READWRITE),
            0
        );

        let before_pins = ctx.virtual_pins_taken();
        let runs = ctx.query_and_pin_readable_runs(base, base + total, base, 32, 64);
        assert_eq!(runs.len(), 3, "adjacent RW+RO must coalesce into one pin");
        assert_eq!(ctx.virtual_pins_taken() - before_pins, 3);
        assert_eq!((runs[0].0, runs[0].1), (base, 2 * page));
        assert_eq!((runs[1].0, runs[1].1), (base + 3 * page, page));
        assert_eq!((runs[2].0, runs[2].1), (base + 5 * page, page));

        // Active pins must block revoking readability and decommit.
        assert!(ctx.virtual_protect(base, page, PAGE_NOACCESS).is_err());
        assert!(!ctx.virtual_free(base + 3 * page, page, MEM_DECOMMIT));

        // `max_steps` stops early cleanly.
        let limited = ctx.query_and_pin_readable_runs(base, base + total, base, 32, 2);
        assert_eq!(limited.len(), 1);
        assert_eq!((limited[0].0, limited[0].1), (base, 2 * page));
        drop(limited);

        // Inward alignment relative to `align_base` and `align_step`.
        let aligned = ctx.query_and_pin_readable_runs(base + 1, base + 65, base, 32, 64);
        assert_eq!(aligned.len(), 1);
        assert_eq!((aligned[0].0, aligned[0].1), (base + 32, 32));
        drop(aligned);

        // Unmapped address past the end stops traversal cleanly.
        let past_end =
            ctx.query_and_pin_readable_runs(base + 5 * page, base + 12 * page, base, 32, 64);
        assert_eq!(past_end.len(), 1);
        assert_eq!((past_end[0].0, past_end[0].1), (base + 5 * page, page));
        drop(past_end);

        // Dropping the pins restores normal protect/decommit.
        drop(runs);
        assert!(ctx.virtual_protect(base, page, PAGE_NOACCESS).is_ok());
        assert!(ctx.virtual_free(base + 3 * page, page, MEM_DECOMMIT));
    }

    #[test]
    fn pin_virtual_ranges_readable_validates_mixed_ranges_and_blocks_free_until_drop() {
        let dir =
            std::env::temp_dir().join(format!("nyxia-pin-ranges-batch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let vfs = std::sync::Arc::new(nyxia_vfs::LooseDirVfs::open(&dir).expect("open temp vfs"));
        let ctx = KernelContext::new(
            vfs,
            nyxia_os::default_memory().into(),
            nyxia_os::default_clock().into(),
        );
        let page = ctx.memory.page_size();
        let total = page * 5;
        let base = ctx.virtual_alloc(0, total, MEM_RESERVE, PAGE_NOACCESS);
        assert_ne!(base, 0);

        // Layout: [RW][RO][NOACCESS][UNCOMMITTED][RW]
        assert_ne!(ctx.virtual_alloc(base, page, MEM_COMMIT, PAGE_READWRITE), 0);
        assert_ne!(
            ctx.virtual_alloc(base + page, page, MEM_COMMIT, PAGE_READONLY),
            0
        );
        assert_ne!(
            ctx.virtual_alloc(base + 2 * page, page, MEM_COMMIT, PAGE_NOACCESS),
            0
        );
        assert_ne!(
            ctx.virtual_alloc(base + 4 * page, page, MEM_COMMIT, PAGE_READWRITE),
            0
        );

        let placeholder = ctx.virtual_alloc_placeholder(0, 64 * 1024, 0);
        assert_ne!(placeholder, 0);

        // Empty batch takes zero pins.
        let before = ctx.virtual_pins_taken();
        let (empty_pin, empty_valid) = ctx.pin_virtual_ranges_readable(&[]);
        assert!(empty_valid.is_empty());
        assert_eq!(ctx.virtual_pins_taken(), before);
        drop(empty_pin);

        let ranges = [
            (0usize, page),          // 0: null address -> invalid
            (base, 0usize),          // 1: zero size -> invalid
            (usize::MAX - 16, 64),   // 2: overflow -> invalid
            (base, page),            // 3: RW -> valid
            (base + page, page),     // 4: RO -> valid
            (base + 2 * page, page), // 5: NOACCESS -> invalid
            (base + 3 * page, page), // 6: uncommitted -> invalid
            (base + 4 * page, page), // 7: RW -> valid
            (base, 3 * page),        // 8: spans into NOACCESS -> invalid
            (placeholder, page),     // 9: placeholder -> invalid
            (base + total, page),    // 10: unmapped -> invalid
        ];
        let (batch_pin, valid) = ctx.pin_virtual_ranges_readable(&ranges);
        assert_eq!(
            valid,
            vec![
                false, false, false, true, true, false, false, true, false, false, false
            ]
        );
        assert_eq!(ctx.virtual_pins_taken() - before, 3);

        // Active batch pin must block revoking readability and decommit on every valid range.
        assert!(ctx.virtual_protect(base, page, PAGE_NOACCESS).is_err());
        assert!(
            ctx.virtual_protect(base + page, page, PAGE_NOACCESS)
                .is_err()
        );
        assert!(!ctx.virtual_free(base + 4 * page, page, MEM_DECOMMIT));

        // Invalid uncommitted/noaccess ranges are unaffected by the batch pin.
        assert!(
            ctx.virtual_protect(base + 2 * page, page, PAGE_READONLY)
                .is_ok()
        );

        // Dropping the batch pin restores normal protect/decommit on every pinned range.
        drop(batch_pin);
        assert!(ctx.virtual_protect(base, page, PAGE_NOACCESS).is_ok());
        assert!(
            ctx.virtual_protect(base + page, page, PAGE_NOACCESS)
                .is_ok()
        );
        assert!(ctx.virtual_free(base + 4 * page, page, MEM_DECOMMIT));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
