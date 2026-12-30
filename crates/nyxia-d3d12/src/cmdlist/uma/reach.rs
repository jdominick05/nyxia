//! What lies behind an address a shader holds. A shader may build its own buffer description from
//! that address, with no limit of its own, so the host buffer is all that ends a read: the longest
//! placed buffer over the address, the connected guest memory behind it, and where the first window
//! over memory that no placed buffer describes goes.

use super::*;
use crate::exports::VirtualAllocationQueryCallback;
use crate::resource::ActiveHostImportRegistry;

/// Regions one walk over guest memory visits at most.
const MAX_WALK_STEPS: usize = 65_536;
/// How far past a window's end the guest memory is followed.
const MAX_CONNECTED: u64 = 4 << 30;

/// Bytes from `address` on that are committed, readable, without a gap and of the guest
/// allocation at `allocation_base`, up to `limit`.
pub(crate) fn connected_bytes(
    query: &VirtualAllocationQueryCallback,
    address: u64,
    allocation_base: usize,
    limit: u64,
) -> u64 {
    let end = address.saturating_add(limit);
    let mut at = address;
    for _ in 0..MAX_WALK_STEPS {
        if at >= end {
            break;
        }
        let Some(info) = usize::try_from(at).ok().and_then(|at| query(at)) else {
            break;
        };
        if !info.committed
            || !is_readable_page_protection(info.protection)
            || info.allocation_base != allocation_base
        {
            break;
        }
        let region_end = (info.region_base as u64).saturating_add(info.region_size as u64);
        if region_end <= at {
            break;
        }
        at = region_end;
    }
    at.min(end) - address
}

/// Committed bytes of the guest allocation at `allocation_base`, gaps left out.
pub(crate) fn committed_bytes(
    query: &VirtualAllocationQueryCallback,
    allocation_base: usize,
    allocation_size: usize,
) -> u64 {
    let end = (allocation_base as u64).saturating_add(allocation_size as u64);
    let mut at = allocation_base as u64;
    let mut committed = 0;
    for _ in 0..MAX_WALK_STEPS {
        if at >= end {
            break;
        }
        let Some(info) = usize::try_from(at).ok().and_then(|at| query(at)) else {
            break;
        };
        let region_end = (info.region_base as u64).saturating_add(info.region_size as u64);
        if info.allocation_base != allocation_base || region_end <= at {
            break;
        }
        if info.committed {
            committed += region_end.min(end) - at;
        }
        at = region_end;
    }
    committed
}

impl PlacedBufferExtentInner {
    fn longest_remaining(&self, address: u64) -> Option<u64> {
        let left = |base: u64, size: u64| {
            let offset = address.checked_sub(base)?;
            (offset < size).then(|| size - offset)
        };
        let small = (self.small_max_size > 0).then(|| {
            let from = address.saturating_sub(self.small_max_size - 1);
            self.by_base
                .range(from..=address)
                .flat_map(|(&base, bucket)| {
                    bucket.iter().filter_map(move |&(_, size)| left(base, size))
                })
                .max()
        });
        let large = self
            .large
            .iter()
            .filter_map(|&(_, base, size)| left(base, size))
            .max();
        small.flatten().max(large)
    }
}

impl BufferAddressRegistry {
    /// The longest rest of any placed buffer that covers `gpu_va`. Placed buffers may lie over
    /// one another, and a shader may mean any of them.
    pub(crate) fn longest_placed_remaining(&self, gpu_va: u64) -> Option<u64> {
        if gpu_va == 0 {
            return None;
        }
        let longest = |address| {
            self.placed_extents
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .longest_remaining(address)
        };
        longest(gpu_va).or_else(|| {
            let effective = self.translate_lookup_va(gpu_va, 1);
            (effective != gpu_va).then(|| longest(effective))?
        })
    }
}

impl UmaAutoImporter {
    /// Note for the counts of short root views how far the guest memory of a window goes on past
    /// its end. Asked here, at the import, so that binding a view asks the guest nothing.
    pub(super) fn note_reach(&self, buffer: BufferId, end: u64) {
        let Some(query) = &self.virtual_allocation_query else {
            return;
        };
        let last = end.checked_sub(1).and_then(|at| usize::try_from(at).ok());
        let Some(info) = last.and_then(|at| query(at)) else {
            return;
        };
        let past_end = connected_bytes(query, end, info.allocation_base, MAX_CONNECTED);
        crate::short_views::note_window(
            buffer,
            past_end,
            info.allocation_base,
            info.allocation_size,
        );
    }

    /// What the counts of short root views read: the guest memory query and the live imports.
    pub(crate) fn reach_sources(
        &self,
    ) -> (
        Option<VirtualAllocationQueryCallback>,
        ActiveHostImportRegistry,
    ) {
        (
            self.virtual_allocation_query.clone(),
            (*self.active_host_imports).clone(),
        )
    }

    /// The window to import for `va` in physical memory instead of `window`. Where no placed
    /// buffer describes the memory, nothing says how far a shader reads, so as much is left
    /// behind the address as one window holds.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn raw_reach(
        &self,
        query: &VirtualAllocationQueryCallback,
        va: u64,
        min_span: u64,
        span_base: u64,
        align: u64,
        cap: u64,
        window: (u64, u64),
    ) -> (u64, u64) {
        if self.buffer_addrs.longest_placed_remaining(va).is_some() {
            return window;
        }
        self.raw_window(query, va, min_span, span_base, align, cap, window)
            .unwrap_or(window)
    }

    /// The first window over `va` in raw memory, if it does better than `old`, further forward
    /// or as far and lower down: it starts at the named address and goes forward for its full size. It
    /// reaches down instead where memory or another window leaves it shorter than that, so that
    /// names in falling order do not make one small window each.
    #[allow(clippy::too_many_arguments)]
    fn raw_window(
        &self,
        query: &VirtualAllocationQueryCallback,
        va: u64,
        min_span: u64,
        span_base: u64,
        align: u64,
        cap: u64,
        old: (u64, u64),
    ) -> Option<(u64, u64)> {
        let info = query(usize::try_from(va).ok()?)?;
        let granule = align_up_u64(UMA_AUTO_IMPORT_GRANULARITY.min(cap), align)?;
        let floor = align_up_u64(span_base, align)?;
        let named = align_down_u64(va, granule).max(floor);
        if named > va || cap < granule {
            return None;
        }
        let forward = connected_bytes(query, va, info.allocation_base, cap);
        let mut end = align_down_u64(named.saturating_add(cap).min(va + forward), align);
        let mut old_end = old.0.saturating_add(old.1);
        if let Some(next) = self.active_host_imports.next_start_above(va) {
            let next = align_down_u64(next, align);
            end = end.min(next);
            old_end = old_end.min(next);
        }
        let start = align_up_u64(end.saturating_sub(cap), align)?
            .max(floor)
            .min(named);
        if end < old_end || (end == old_end && start >= old.0) {
            return None;
        }
        (va.checked_add(min_span)? <= end).then(|| (start, end - start))
    }
}
