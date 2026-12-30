//! Windows that lie over the ones already live, for root views. Imports of one stretch of memory
//! follow one another, so an address near the end of its window has little behind it, whatever
//! the guest means by the address: a shader that walks on from it leaves the host buffer. A
//! second import that starts nearer holds it.
//!
//! Such a window is listed apart and only root views look there, which are resolved anew for each
//! list. Everything else that keeps a window's address or buffer (table views, tokens, placed
//! resources, vertex and index buffers, the address table) would keep a dead one when a memory
//! call takes the window away for pages far from what it names. It is not reserved in the
//! registry either; it is counted and released like the other windows.

use super::further::{HeldWindow, keep};
use super::reach::{MAX_WALK_STEPS, connected_bytes};
use super::*;
use crate::exports::VirtualAllocationQueryCallback;
use std::sync::atomic::Ordering::Relaxed;

/// Refused ranges kept, at most.
const MAX_REFUSED: usize = 1024;

/// What a lookup gives: buffer, device address, bytes behind it, imported window, ReBAR.
type Found = (BufferId, u64, u64, bool, bool);

impl UmaAutoImporter {
    /// For a view bound at `va` with `have` bytes behind it: a window with as many bytes behind
    /// the address as the reach asks for, if the guest memory goes on that far. A further window
    /// is added to `held`, the windows of the list that binds it. `None` leaves the view as it is.
    pub(crate) fn reach_behind(
        &self,
        va: u64,
        have: u64,
        held: &mut Vec<HeldWindow>,
    ) -> Option<Found> {
        let reach = self.reach_bytes();
        if reach <= have {
            return None;
        }
        match self.resolve_backing_alias(va, 1) {
            BackingAlias::NotAliased => self.reach_at(va, have, reach, held),
            // Through a page mapping, what lies behind the address is the rest of the
            // contiguous piece, not what follows in the backing pool.
            BackingAlias::ContiguousBacking { backing_va } => {
                let rest = self
                    .buffer_addrs
                    .resolve_sparse_alias_remaining(va)?
                    .min(reach);
                let piece = BackingAlias::ContiguousBacking { backing_va };
                if rest <= have || self.resolve_backing_alias(va, rest) != piece {
                    return None;
                }
                let (id, address, rem, imported, rebar) =
                    self.reach_at(backing_va, have, rest, held)?;
                Some((id, address, rem.min(rest), imported, rebar))
            }
            BackingAlias::NonContiguousOrUnmapped => None,
        }
    }

    /// `reach_behind` for the address `va` of the memory itself, with at most `limit` bytes
    /// asked for behind it.
    fn reach_at(
        &self,
        va: u64,
        have: u64,
        limit: u64,
        held: &mut Vec<HeldWindow>,
    ) -> Option<Found> {
        if let Some(found) = self.longer(va, limit, held) {
            return Some(found);
        }
        // Without host imports there is no window to make, and a copy does not give a root view
        // its GPU writes back.
        let importing = self
            .host
            .host_memory_import_alignment()
            .is_some_and(|a| a != 0 && a.is_power_of_two());
        let query = self
            .virtual_allocation_query
            .as_ref()
            .filter(|_| importing)?;
        // How far the guest's allocation goes on is asked at each such bind: it may commit more
        // at any time.
        let info = query(usize::try_from(va).ok()?)?;
        let (wanted, _) = connected_bytes(query, va, info.allocation_base, limit, MAX_WALK_STEPS);
        // The guest's memory ends here: the address is not short.
        if wanted <= have {
            return None;
        }
        if let Some(found) = self.longer(va, wanted, held) {
            return Some(found);
        }
        let mut state = self
            .imported_regions
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        // Another thread may have made it meanwhile.
        if let Some(found) = self.longer(va, wanted, held) {
            return Some(found);
        }
        self.bridge_locked(&mut state, query, va, wanted, self.reach_bytes(), held);
        drop(state);
        self.longer(va, wanted, held)
    }

    /// The first window over `va`, if it ends with fewer than `least` bytes behind it, or if a
    /// lookup found another import's buffer there. No other first window can be made there, so
    /// that other one is a copy. `found` is the buffer of the lookup and its bytes behind `va`.
    pub(crate) fn cut_window(
        &self,
        va: u64,
        least: u64,
        found: Option<(BufferId, u64)>,
    ) -> Option<Found> {
        let va = match self.resolve_backing_alias(va, least) {
            BackingAlias::ContiguousBacking { backing_va } => backing_va,
            BackingAlias::NotAliased => va,
            BackingAlias::NonContiguousOrUnmapped => return None,
        };
        let end = self.active_host_imports.end_at_or_below(va)?;
        // What ends where the window ends is the window, and needs no lock to be told apart.
        if end <= va || (end - va >= least && found.is_none_or(|(_, rem)| rem == end - va)) {
            return None;
        }
        let state = self
            .imported_regions
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let slab = state.slabs.iter().rev().find(|slab| {
            !slab.range_guard.is_further() && va >= slab.base && va - slab.base < slab.size
        })?;
        // Through a page mapping, the window's own buffer is found to end with the mapping.
        if end - va >= least && found.is_some_and(|(buffer, _)| buffer == slab.buf_id) {
            return None;
        }
        let offset = va - slab.base;
        let address = self.host.buffer_address(slab.buf_id).ok()?;
        (address != 0).then(|| {
            let address = address.saturating_add(offset);
            (slab.buf_id, address, slab.size - offset, true, false)
        })
    }

    /// The window with `wanted` bytes behind `va`: the first windows, then the further ones,
    /// which nothing else looks at.
    fn longer(&self, va: u64, wanted: u64, held: &mut Vec<HeldWindow>) -> Option<Found> {
        let (id, address, rem, provenance) = self
            .buffer_addrs
            .resolve_host_address_covering_raw_with_full_provenance(&*self.host, va, wanted)
            .or_else(|| self.find_further(va, wanted, held))?;
        Some((
            id,
            address,
            rem,
            provenance.is_uma_slab,
            provenance.is_rebar_coherent,
        ))
    }

    /// A view got no further window and none could be dropped. Printed at the first time and
    /// at each doubling.
    fn say_no_room(&self, va: u64, wanted: u64) {
        static TIMES: AtomicU64 = AtomicU64::new(0);
        let times = TIMES.fetch_add(1, Relaxed) + 1;
        if !times.is_power_of_two() {
            return;
        }
        let (further, further_bytes) = self.active_host_imports.further();
        let (held, pending) = self.further_held_and_pending();
        eprintln!(
            "[nyxia-d3d12] no_further_window times={times} address={va:#x} wanted={wanted} \
             imports={} further={further} further_bytes={further_bytes} held_by_lists={held} \
             waiting_for_gpu={pending} imported_bytes={} budget={}",
            self.active_host_imports.live() + further,
            self.active_host_imports.imported_bytes(),
            self.further.host_budget.load(Relaxed)
        );
    }

    /// Make one window over the live ones hold all of `[va, va + wanted)`, if it can be done.
    fn bridge_locked(
        &self,
        state: &mut UmaImporterState,
        query: &VirtualAllocationQueryCallback,
        va: u64,
        wanted: u64,
        reach: u64,
        held: &mut Vec<HeldWindow>,
    ) {
        let Some((start, end)) = self.bridge_range(query, va, wanted, reach) else {
            return;
        };
        // A pin laid now would hold up the call that is taking these pages away.
        if self.is_unmapping(start, end) {
            return;
        }
        let refused = || {
            self.further
                .refused
                .lock()
                .unwrap_or_else(|p| p.into_inner())
        };
        if refused().contains(&(start, end)) {
            return;
        }
        // A refusal that costs a pin or a driver call is not asked for again, until a memory
        // call or a dropped window may have changed the answer.
        let remember = || {
            let mut refused = refused();
            if refused.len() >= MAX_REFUSED {
                refused.clear();
            }
            refused.insert((start, end));
        };
        let size = end - start;
        let (Ok(start_usize), Ok(size_usize)) = (usize::try_from(start), usize::try_from(size))
        else {
            return;
        };
        let Some(pinner) = self.memory_pinner.as_ref() else {
            return;
        };
        if self.resolve_backing_alias(start, size) != BackingAlias::NotAliased {
            return;
        }
        let Some(pin) = pinner.pin_import_readable(start_usize, size_usize) else {
            remember();
            return;
        };
        // A remap may have come in before the pin.
        if self.resolve_backing_alias(start, size) != BackingAlias::NotAliased {
            remember();
            return;
        }
        if !self.make_room(state, size) {
            self.say_no_room(va, wanted);
            return;
        }
        let usage = BufferUsage {
            copy_source: true,
            copy_dest: true,
            vertex: true,
            index: true,
            constant: true,
            shader_read: true,
            unordered_access: true,
            indirect: true,
        };
        let desc = BufferDesc::new(size, usage).in_memory(MemoryClass::Upload);
        // This import lies over one that is live, which Gantry's contract for
        // `import_host_buffer` does not allow: it asks for ranges that do not overlap. Its
        // host makes no check of that and hands the pointer to Vulkan. There, the description
        // of `VkImportMemoryHostPointerInfoEXT` lets an application import the same payload
        // more than once and lets an implementation fail that, and no valid-usage rule forbids
        // it. Issue 6 of `VK_EXT_external_memory_host` says the extension does not guarantee
        // it, that on some platforms it may result in undefined behavior, and that the
        // application has to avoid that. An offline probe on one AMD card under Windows read
        // and wrote through both imports, with no validation error. A failure is taken below.
        // SAFETY: `bridge_range` found `[start, end)` committed and readable, `pin` keeps it so
        // until the buffer is destroyed, as for the other imports, and both ends are multiples
        // of the import alignment. The overlap is not covered by the contract; see above.
        let Ok(buf_id) = (unsafe { self.host.import_host_buffer(&desc, start_usize) }) else {
            remember();
            return;
        };
        state.slabs.push(ImportedUmaSlab {
            base: start,
            size,
            buf_id,
            pin,
            range_guard: self.active_host_imports.unreserved(size),
            touches_physical: true,
        });
        // Held before it can be found.
        keep(held, &self.further.add(buf_id));
        self.further.registry.insert_uma_slab(start, size, buf_id);
        self.note_reach(buf_id, end);
        crate::frame_inspect::register_buffer_if_enabled(&self.host, buf_id);
    }

    /// The range of a window over `[va, va + wanted)`. Where a live window holds `va`, it lies
    /// as far before and behind that window's end as the reach, so that it serves every address
    /// near that end.
    fn bridge_range(
        &self,
        query: &VirtualAllocationQueryCallback,
        va: u64,
        wanted: u64,
        reach: u64,
    ) -> Option<(u64, u64)> {
        let align = self
            .host
            .host_memory_import_alignment()
            .filter(|&a| a != 0 && a.is_power_of_two())?;
        let granule = align_up_u64(UMA_AUTO_IMPORT_GRANULARITY, align)?;
        let held_end = self
            .active_host_imports
            .end_at_or_below(va)
            .filter(|&end| end > va);
        let low = held_end.map_or(va, |end| end.saturating_sub(reach).min(va));
        let low = align_down_u64(low, granule);
        let need = va.checked_add(wanted)?;
        let high = need.max(held_end.map_or(0, |end| end.saturating_add(reach)));
        let high = align_up_u64(high, granule)?;
        // A hole or an uncommitted stretch before the address falls back to starting at it.
        covering_range(query, low, high, va, need, align)
            .or_else(|| covering_range(query, align_down_u64(va, granule), high, va, need, align))
    }
}

/// The committed, readable range from `from` forward, up to `high`, if it holds `[va, need)`.
/// It stays in the guest allocation that holds `va` and in its kind of memory: a window pins what
/// it covers, and the guest frees its allocations one by one.
fn covering_range(
    query: &VirtualAllocationQueryCallback,
    from: u64,
    high: u64,
    va: u64,
    need: u64,
    align: u64,
) -> Option<(u64, u64)> {
    let own = query(usize::try_from(va).ok()?)?;
    let from = from.max(align_up_u64(
        u64::try_from(own.allocation_base).ok()?,
        align,
    )?);
    let mut at = from;
    for _ in 0..MAX_WALK_STEPS {
        if at >= high {
            break;
        }
        let region_end = usize::try_from(at)
            .ok()
            .and_then(|at| query(at))
            .filter(|info| {
                info.committed
                    && is_readable_page_protection(info.protection)
                    && info.allocation_base == own.allocation_base
                    && info.is_physical == own.is_physical
            })
            .map(|info| (info.region_base as u64).saturating_add(info.region_size as u64))
            .filter(|&region_end| region_end > at);
        let Some(region_end) = region_end else {
            break;
        };
        at = region_end;
    }
    let end = high.min(align_down_u64(at, align));
    (from <= va && need <= end).then_some((from, end))
}
