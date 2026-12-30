//! What lies behind an address a shader holds. A shader may build its own buffer description from
//! that address, with no limit of its own, so the host buffer is all that ends a read: the longest
//! placed buffer over the address, the connected guest memory behind it, and where the first window
//! over memory that no placed buffer describes goes.

use super::*;
use crate::exports::VirtualAllocationQueryCallback;
use crate::resource::ActiveHostImportRegistry;

/// Regions the walk that places a window visits at most; the window bounds it too.
pub(super) const MAX_WALK_STEPS: usize = 65_536;
/// Regions one slice of a walk made for the counts visits at most: it runs on the bind path.
const WALK_SLICE: usize = 256;
/// How far past a window's end the guest memory is followed.
const MAX_CONNECTED: u64 = 4 << 30;

/// Bytes from `address` on that are committed, readable, without a gap and of the guest
/// allocation at `allocation_base`, up to `limit`; and whether `steps` regions did not end it.
pub(super) fn connected_bytes(
    query: &VirtualAllocationQueryCallback,
    address: u64,
    allocation_base: usize,
    limit: u64,
    steps: usize,
) -> (u64, bool) {
    let end = address.saturating_add(limit);
    let mut at = address;
    for _ in 0..steps {
        if at >= end {
            return (at.min(end) - address, false);
        }
        let region_end = usize::try_from(at)
            .ok()
            .and_then(|at| query(at))
            .filter(|info| {
                info.committed
                    && is_readable_page_protection(info.protection)
                    && info.allocation_base == allocation_base
            })
            .map(|info| (info.region_base as u64).saturating_add(info.region_size as u64))
            .filter(|&region_end| region_end > at);
        let Some(region_end) = region_end else {
            return (at - address, false);
        };
        at = region_end;
    }
    (at.min(end) - address, at < end)
}

/// What lies behind the window that ends at `end`: the connected bytes of the same guest
/// allocation, whether one slice did not reach their end, and the allocation's base and size.
pub(crate) fn past_window(
    query: &VirtualAllocationQueryCallback,
    end: u64,
) -> Option<(u64, bool, usize, usize)> {
    let info = query(usize::try_from(end.checked_sub(1)?).ok()?)?;
    let (past, cut) = connected_bytes(query, end, info.allocation_base, MAX_CONNECTED, WALK_SLICE);
    Some((past, cut, info.allocation_base, info.allocation_size))
}

/// One slice of the count of the committed bytes of the guest allocation at `allocation_base`,
/// from `from` on: the bytes found, and where the next slice starts if this one did not finish.
pub(crate) fn committed_slice(
    query: &VirtualAllocationQueryCallback,
    allocation_base: usize,
    allocation_size: usize,
    from: u64,
) -> (u64, Option<u64>) {
    let end = (allocation_base as u64).saturating_add(allocation_size as u64);
    let mut at = from;
    let mut committed = 0;
    for _ in 0..WALK_SLICE {
        if at >= end {
            return (committed, None);
        }
        let Some(info) = usize::try_from(at).ok().and_then(|at| query(at)) else {
            return (committed, None);
        };
        let region_end = (info.region_base as u64).saturating_add(info.region_size as u64);
        if info.allocation_base != allocation_base || region_end <= at {
            return (committed, None);
        }
        if info.committed {
            committed += region_end.min(end) - at;
        }
        at = region_end;
    }
    (committed, (at < end).then_some(at))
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
    /// Note a window for the counts of short root views. This is called under the importer's
    /// lock, so the guest memory behind the window is asked later, by the binding that needs it.
    pub(super) fn note_reach(&self, buffer: BufferId, end: u64) {
        if let Some(query) = &self.virtual_allocation_query {
            crate::short_views::note_window(buffer, end, query.clone());
        }
    }

    /// The live imports, which the counts of short root views compare allocations against.
    pub(crate) fn live_imports(&self) -> ActiveHostImportRegistry {
        (*self.active_host_imports).clone()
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
        // A live import that ends inside the window: the proposal starts behind it, which is what
        // the reservation would make of it. One that covers `va` is left to the reservation, which
        // refuses it.
        let end = window.0.saturating_add(window.1);
        let window = match self.active_host_imports.end_at_or_below(va) {
            Some(below) if below <= va && below > window.0 => (below, end - below),
            _ => window,
        };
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
        let mut floor = align_up_u64(span_base, align)?;
        if let Some(below) = self.active_host_imports.end_at_or_below(va) {
            if below > va {
                return None;
            }
            floor = floor.max(align_up_u64(below, align)?);
        }
        let named = align_down_u64(va, granule).max(floor);
        if named > va || cap < granule {
            return None;
        }
        let (forward, _) = connected_bytes(query, va, info.allocation_base, cap, MAX_WALK_STEPS);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exports::GuestVirtualAllocation;
    use std::sync::Arc;

    const MIB: u64 = 1 << 20;
    const BASE: u64 = 1 << 30;
    const ALIGN: u64 = 64 << 10;

    /// 64 MiB of physical memory, reported in regions of `region` bytes.
    fn guest(region: u64) -> VirtualAllocationQueryCallback {
        Arc::new(move |addr: usize| {
            let at = addr as u64;
            (BASE..BASE + 64 * MIB)
                .contains(&at)
                .then(|| GuestVirtualAllocation {
                    allocation_base: BASE as usize,
                    allocation_size: (64 * MIB) as usize,
                    region_base: (at - (at - BASE) % region) as usize,
                    region_size: region as usize,
                    committed: true,
                    protection: 0x04,
                    is_physical: true,
                })
        })
    }

    #[test]
    fn a_raw_window_is_proposed_behind_a_live_import_below_it() {
        let query = guest(64 * MIB);
        let importer = UmaAutoImporter::new(
            Arc::new(gantry_host_api::mock::MockHost::new()),
            Arc::new(BufferAddressRegistry::default()),
            Some(Arc::clone(&query)),
            None,
            true,
        );
        let va = BASE + 58 * MIB;
        let (_, _, _below) = importer
            .active_host_imports
            .try_reserve_clamped(
                (BASE + 40 * MIB) as usize,
                ALIGN as usize,
                (BASE + 40 * MIB) as usize,
                (BASE + 56 * MIB) as usize,
                ALIGN as usize,
            )
            .expect("the import below");
        // What the window computation proposes reaches down into the live import.
        let proposed = (BASE + 48 * MIB, 16 * MIB);
        let window = importer.raw_reach(&query, va, 256, BASE, ALIGN, 16 * MIB, proposed);
        assert_eq!(window, (BASE + 56 * MIB, 8 * MIB));
        let (start, end, _window) = importer
            .active_host_imports
            .try_reserve_clamped(
                va as usize,
                256,
                window.0 as usize,
                (window.0 + window.1) as usize,
                ALIGN as usize,
            )
            .expect("free");
        assert_eq!((start as u64, end as u64 - start as u64), window);

        // An address a live import holds gets no window of its own, and no reservation.
        let held = BASE + 50 * MIB;
        assert!(
            importer
                .raw_window(&query, held, 256, BASE, ALIGN, 16 * MIB, proposed)
                .is_none()
        );
        assert!(
            importer
                .active_host_imports
                .try_reserve_clamped(
                    held as usize,
                    256,
                    proposed.0 as usize,
                    (proposed.0 + proposed.1) as usize,
                    ALIGN as usize,
                )
                .is_none()
        );
    }

    #[test]
    fn the_committed_count_goes_on_where_a_slice_stopped() {
        let query = guest(ALIGN);
        let bytes = (64 * MIB) as usize;
        let (first, next) = committed_slice(&query, BASE as usize, bytes, BASE);
        assert_eq!(first, WALK_SLICE as u64 * ALIGN);
        assert_eq!(next, Some(BASE + first));
        let mut total = first;
        let mut from = next;
        while let Some(at) = from {
            let (found, after) = committed_slice(&query, BASE as usize, bytes, at);
            total += found;
            from = after;
        }
        assert_eq!(total, 64 * MIB);
        let (past, cut, base, size) = past_window(&query, BASE + MIB).expect("a window");
        assert_eq!(
            (past, cut, base as u64, size as u64),
            (WALK_SLICE as u64 * ALIGN, true, BASE, 64 * MIB)
        );
    }
}

impl BufferAddressRegistry {
    /// The entry over `address` whose host memory there is at `host_address`, as `(buffer,
    /// offset, bytes left)`. Several entries can cover one address, and the newest need not be
    /// the one a view was made from. One with `min_span` bytes left wins over a shorter one,
    /// then the newest.
    pub(crate) fn resolve_at_host_address(
        &self,
        host: &dyn HostGpu,
        address: u64,
        min_span: u64,
        host_address: u64,
    ) -> Option<(BufferId, u64, u64)> {
        // An aliased address translates by the span: a view cut short by its buffer only does
        // so for its first byte.
        let whole = self.translate_lookup_va(address, min_span);
        let first = self.translate_lookup_va(address, 1);
        let entries = self.entries.read().unwrap_or_else(|p| p.into_inner());
        let mut best: Option<((bool, u64), BufferId, u64, u64)> = None;
        for at in [Some(whole), (first != whole).then_some(first)]
            .into_iter()
            .flatten()
        {
            entries.for_each_covering(at, |seq, base, size, id, _| {
                let offset = at - base;
                let left = size - offset;
                let rank = (left >= min_span, seq);
                if best.is_some_and(|(held, ..)| rank <= held) {
                    return;
                }
                let found = host.buffer_address(id).ok().filter(|&b| b != 0);
                if found.and_then(|b| b.checked_add(offset)) == Some(host_address) {
                    best = Some((rank, id, offset, left));
                }
            });
        }
        best.map(|(_, id, offset, left)| (id, offset, left))
    }
}
