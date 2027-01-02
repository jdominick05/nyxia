//! Evicting `MEM_PHYSICAL` UMA slabs and placed-buffer imports for guest page mapping calls.
//!
//! # Lock Order
//!
//! 1. `UmaAutoImporter::imported_regions` -> `EvictableExternalHostImport` ->
//!    `BufferAddressRegistry::entries` (via `remove_entries_by_id`, and `insert_uma_slab` where
//!    a placed buffer's import is lent on).
//! 2. `imported_regions` is always dropped before notifying `ShadowEvictTarget`
//!    (`ShadowArenaCore::evict_shadow` -> `DeferredBufferReaper`), before calling
//!    `DeviceTimeline` / `DeferredBufferReaper`, and before waiting on GPU work or destroying
//!    host buffers. This prevents a re-entrant `GuestAllocation::free()` -> title `XMemFree`
//!    hook -> `XMemMapPhysicalPages` -> `pin_releaser()` cycle from self-deadlocking on
//!    `imported_regions`.
//! 3. `KernelContext::virtual_memory` is never held across `pin_releaser()`.

use std::sync::atomic::{Ordering, fence};
use std::sync::{Arc, PoisonError};

use super::*;
use crate::exports::{
    PinReleaseScope, PinReleaser, SparseAliasClearer, WeakPinReleaser, WeakSparseAliasClearer,
};

/// Scope selecting which cached UMA slabs are eligible for eviction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EvictSlabScope {
    /// Evict only `MEM_PHYSICAL` slabs (`touches_physical == true`) and evictable placed
    /// `MEM_PHYSICAL` imports. Used by `UpdatePageMappingsX` and `change_physical` so physical
    /// remaps never disturb unrelated non-physical slabs.
    PhysicalOnly,
    /// Evict all overlapping UMA slabs (both `MEM_PHYSICAL` and non-physical `VirtualAlloc` /
    /// `XMemAllocDefault` slabs) and evictable placed imports. Used by `VirtualFree`
    /// (`MEM_RELEASE`, `MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER`, `MEM_DECOMMIT`) so unmapping or
    /// decommitting pinned non-physical memory cleanly evicts its GPU imports first.
    All,
    /// Evict only overlapping cached UMA auto-import slabs (both `MEM_PHYSICAL` and non-physical),
    /// preserving all registered evictable placed-buffer imports. Used when installing descriptor
    /// heap write-tracking no-import exclusions so pre-existing explicit placed buffers remain live.
    AutoOnly,
}

impl UmaAutoImporter {
    /// Evict every cached `MEM_PHYSICAL` [`ImportedUmaSlab`] AND every registered live
    /// `MEM_PHYSICAL` placed-buffer external host import whose `[base .. base + size)` overlaps
    /// any half-open `[start .. end)` interval in `ranges`.
    ///
    /// Returns the number of evicted imports.
    pub(crate) fn evict_overlapping_slabs(&self, ranges: &[(u64, u64)]) -> usize {
        self.evict_overlapping_slabs_detailed(ranges, EvictSlabScope::PhysicalOnly)
            .len()
    }

    /// Evict every overlapping slab matching `scope` and registered evictable placed-buffer import,
    /// returning `(base, size)` for each import actually removed by this call.
    ///
    /// Removes evicted handles from [`BufferAddressRegistry`] entries before releasing
    /// `self.imported_regions`, notifies shadow-arena eviction strictly after releasing
    /// `self.imported_regions`, and then either defers destruction through
    /// [`crate::resource::DeferredBufferReaper`] while an active recording epoch may still
    /// reference the handle or waits for submitted GPU work within the timeline bounds before
    /// destroying each host buffer and dropping its pin and active-import range guard. If
    /// quiescence fails, both the pin and range guard are leaked (`std::mem::forget`) and
    /// `destroy_buffer` is skipped (fail-closed, matching [`Self::drop`]).
    ///
    /// Physical slabs may be aliased by live placed `ID3D12Resource` instances: eviction sets each
    /// slab's or evictable placed import's monotonic `evicted` flag (`SeqCst`) and executes a
    /// `SeqCst` fence before inspecting `DeviceTimeline` so subsequent resource uses re-acquire
    /// live memory or refuse cleanly, while active recording epochs defer destruction.
    ///
    /// Under [`EvictSlabScope::PhysicalOnly`], non-physical slabs are left cached so physical
    /// remaps never disturb unrelated `VirtualAlloc` / `XMemAllocDefault` slabs. Under
    /// [`EvictSlabScope::All`], overlapping non-physical slabs are also evicted so `VirtualFree`
    /// can safely unmap or decommit pinned regions without UAF. Under [`EvictSlabScope::AutoOnly`],
    /// overlapping cached UMA slabs (both physical and non-physical) are evicted while registered
    /// evictable placed-buffer imports are left untouched. `GuestVaSync` fallback buffers on
    /// `MEM_PHYSICAL` hold only transient pins and are untouched.
    pub(crate) fn evict_overlapping_slabs_detailed(
        &self,
        ranges: &[(u64, u64)],
        scope: EvictSlabScope,
    ) -> Vec<(u64, u64)> {
        if ranges.is_empty() {
            return Vec::new();
        }
        let active_reaper = self.deferred_buffer_reaper.clone().or_else(|| {
            self.upload_tracker
                .as_ref()
                .map(|u| u.deferred_buffer_reaper())
        });
        // Reap any previously deferred evicted slabs whose recording epochs/tickets have now
        // completed so retry loops release pins promptly even when no live slab remains.
        if let Some(ref reaper) = active_reaper {
            let _ = reaper.reap_completed(&*self.host);
        }
        let range_overlaps_any = |base: u64, size: u64| {
            let end_va = base.saturating_add(size);
            ranges
                .iter()
                .any(|&(start, end)| start < end && base < end && start < end_va)
        };
        let slab_overlaps_any = |slab: &ImportedUmaSlab| {
            (matches!(scope, EvictSlabScope::All | EvictSlabScope::AutoOnly)
                || slab.touches_physical)
                && range_overlaps_any(slab.base, slab.size)
        };
        let (evicted_slabs, evicted_placed, shadow_evict_ids, evicted_spans): (
            Vec<ImportedUmaSlab>,
            Vec<ExternalHostImportBacking>,
            Vec<BufferId>,
            Vec<(u64, u64)>,
        ) = {
            let mut state = self
                .imported_regions
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let mut removed_slabs = Vec::new();
            let mut removed_ids = Vec::new();
            let mut spans = Vec::new();
            if state.slabs.iter().any(slab_overlaps_any) {
                let mut kept = Vec::with_capacity(state.slabs.len());
                for slab in state.slabs.drain(..) {
                    if slab_overlaps_any(&slab) {
                        slab.evicted.store(true, Ordering::SeqCst);
                        if self.buffer_addrs.remove_entries_by_id(slab.buf_id) {
                            removed_ids.push(slab.buf_id);
                        }
                        spans.push((slab.base, slab.size));
                        removed_slabs.push(slab);
                    } else {
                        kept.push(slab);
                    }
                }
                state.slabs = kept;
            }
            let mut removed_placed = Vec::new();
            if scope != EvictSlabScope::AutoOnly && !state.evictable_placed_imports.is_empty() {
                let mut kept_placed = Vec::with_capacity(state.evictable_placed_imports.len());
                for weak in state.evictable_placed_imports.drain(..) {
                    let Some(arc) = weak.upgrade() else {
                        continue;
                    };
                    let taken = {
                        let mut slot = arc.lock().unwrap_or_else(PoisonError::into_inner);
                        match slot.as_ref() {
                            Some(b) if range_overlaps_any(b.base, b.size) => slot.take(),
                            Some(_) => None,
                            None => {
                                // Already torn down by `ResourceInner::drop`; drop the dead entry.
                                continue;
                            }
                        }
                    };
                    if let Some(backing) = taken {
                        backing.evicted.store(true, Ordering::SeqCst);
                        if self.buffer_addrs.remove_entries_by_id(backing.buf_id) {
                            removed_ids.push(backing.buf_id);
                        }
                        spans.push((backing.base, backing.size));
                        removed_placed.push(backing);
                    } else {
                        kept_placed.push(weak);
                    }
                }
                state.evictable_placed_imports = kept_placed;
            }
            (removed_slabs, removed_placed, removed_ids, spans)
        };
        for id in shadow_evict_ids {
            self.buffer_addrs.notify_shadow_evict(id);
        }
        if evicted_spans.is_empty() {
            return evicted_spans;
        }
        // Pair with the `SeqCst` fence in `Recording::ensure_recording_epoch` so either every
        // concurrent recorder sees `evicted == true` (`SeqCst` load) or `current_epoch` /
        // `is_epoch_active_pinned` observes its active epoch and defers `destroy_buffer`.
        fence(Ordering::SeqCst);
        let descriptors = active_reaper
            .as_ref()
            .and_then(|r| r.descriptors())
            .filter(|d| d.has_any_buffer_descriptors());
        let slab_host_ranges: Vec<Option<(u64, u64)>> = evicted_slabs
            .iter()
            .map(|slab| {
                descriptors.as_ref().and_then(|_| {
                    crate::resource::buffer_bda_range(&*self.host, slab.buf_id, slab.size)
                })
            })
            .collect();
        let placed_host_ranges: Vec<Option<(u64, u64)>> = evicted_placed
            .iter()
            .map(|backing| {
                descriptors.as_ref().and_then(|_| {
                    crate::resource::buffer_bda_range(&*self.host, backing.buf_id, backing.size)
                })
            })
            .collect();
        let scrub_ranges: Vec<(u64, u64)> = slab_host_ranges
            .iter()
            .chain(placed_host_ranges.iter())
            .copied()
            .flatten()
            .collect();
        // Phase 1: immediately invalidate tokens and mark dead BDA ranges without mutating live
        // host descriptor heaps while GPU work may still be in flight.
        if !scrub_ranges.is_empty()
            && let Some(ref descriptors) = descriptors
        {
            let _ = descriptors.invalidate_buffer_views(&scrub_ranges);
        }
        if let Some(ref timeline) = self.device_timeline {
            // Capture `current_epoch()` strictly BEFORE `snapshot_tickets()` so any open or
            // closed-unsubmitted command list referencing these slabs is either pinned in
            // `active` or recorded in `in_flight` with its queue ticket (`#1046`).
            let retire_epoch = timeline.current_epoch();
            let tickets = timeline.snapshot_tickets();
            if timeline.is_epoch_active_pinned(retire_epoch) {
                // An open or closed-unsubmitted command list may still reference these slab
                // `BufferId`s: never call `host.destroy_buffer` or drop `slab.pin` synchronously!
                // Retire through `DeferredBufferReaper` (retaining both the host handle and pin
                // until the recording epoch finishes, so callers observe the pin cleanly), or
                // fail closed if no reaper is attached.
                if let Some(reaper) = active_reaper {
                    for (slab, host_bda_range) in
                        evicted_slabs.into_iter().zip(slab_host_ranges.into_iter())
                    {
                        reaper.retire_or_drain_on_resource_drop(
                            &*self.host,
                            crate::resource::RetiredBuffer {
                                buf_id: slab.buf_id,
                                estimated_bytes: slab.size,
                                host_bda_range,
                                pin: Some(slab.pin),
                                range_guard: Some(slab.range_guard),
                                guest_allocation: None,
                                tickets: Vec::new(),
                                retire_epoch: 0,
                            },
                        );
                    }
                    for (backing, host_bda_range) in evicted_placed
                        .into_iter()
                        .zip(placed_host_ranges.into_iter())
                    {
                        reaper.retire_or_drain_on_resource_drop(
                            &*self.host,
                            crate::resource::RetiredBuffer {
                                buf_id: backing.buf_id,
                                estimated_bytes: backing.size,
                                host_bda_range,
                                pin: Some(backing.pin),
                                range_guard: Some(backing.range_guard),
                                guest_allocation: None,
                                tickets: Vec::new(),
                                retire_epoch: 0,
                            },
                        );
                    }
                } else {
                    for slab in evicted_slabs {
                        std::mem::forget(slab.pin);
                        std::mem::forget(slab.range_guard);
                    }
                    for backing in evicted_placed {
                        std::mem::forget(backing.pin);
                        std::mem::forget(backing.range_guard);
                    }
                }
                return evicted_spans;
            }
            let quiesced = timeline
                .wait_tickets_bounded(&tickets, crate::resource::DEFAULT_TIMELINE_RECLAIM_TIMEOUT)
                .is_ok()
                && timeline
                    .wait_epoch_submitted_bounded(
                        retire_epoch,
                        crate::resource::DEFAULT_TIMELINE_RECLAIM_TIMEOUT,
                    )
                    .is_ok();
            // Phase 2: scrub host descriptor heap slots strictly before destroying evicted buffers.
            if quiesced
                && !scrub_ranges.is_empty()
                && let Some(ref descriptors) = descriptors
            {
                let _ = descriptors.scrub_buffer_views(&*self.host, &scrub_ranges);
            }
            self.finish_eviction(quiesced, evicted_slabs, evicted_placed);
            return evicted_spans;
        }
        let quiesced = self.host.wait_idle().is_ok();
        if quiesced
            && !scrub_ranges.is_empty()
            && let Some(ref descriptors) = descriptors
        {
            let _ = descriptors.scrub_buffer_views(&*self.host, &scrub_ranges);
        }
        self.finish_eviction(quiesced, evicted_slabs, evicted_placed);
        evicted_spans
    }

    fn finish_eviction(
        &self,
        quiesced: bool,
        evicted_slabs: Vec<ImportedUmaSlab>,
        evicted_placed: Vec<ExternalHostImportBacking>,
    ) {
        if quiesced {
            for slab in evicted_slabs {
                self.host.destroy_buffer(slab.buf_id);
                drop(slab.pin);
                drop(slab.range_guard);
            }
            for backing in evicted_placed {
                self.host.destroy_buffer(backing.buf_id);
                drop(backing.pin);
                drop(backing.range_guard);
            }
        } else {
            for slab in evicted_slabs {
                std::mem::forget(slab.pin);
                std::mem::forget(slab.range_guard);
            }
            for backing in evicted_placed {
                std::mem::forget(backing.pin);
                std::mem::forget(backing.range_guard);
            }
        }
    }

    /// The hook that the guest's memory calls ask. It does not keep the importer alive.
    pub(crate) fn pin_releaser(self: &Arc<Self>) -> PinReleaser {
        let importer = Arc::downgrade(self);
        Arc::new(move |ranges, scope| {
            let Some(importer) = importer.upgrade() else {
                return Vec::new();
            };
            let evict_scope = match scope {
                PinReleaseScope::PhysicalOnly => EvictSlabScope::PhysicalOnly,
                PinReleaseScope::All => EvictSlabScope::All,
            };
            let evicted = importer.evict_overlapping_slabs_detailed(ranges, evict_scope);
            // Keep `sparse_aliases` coherent with `nyxia-hle`'s `BackingAliasTable` across
            // unmap/decommit/remap even when no UMA slab was evicted. Runs outside
            // `evict_overlapping_slabs_detailed` so `UpdatePageMappingsX`'s own pre-apply retry
            // path is untouched.
            importer
                .buffer_addrs
                .clear_sparse_aliases_for_ranges(ranges);
            evicted
        })
    }

    /// Weak reference to this importer's retained pin releaser. The strong closure lives on
    /// `self.imported_regions` (capturing only `Weak<UmaAutoImporter>`, so no cycle exists) and
    /// drops automatically when the last owner of this importer drops.
    pub(crate) fn weak_pin_releaser(self: &Arc<Self>) -> WeakPinReleaser {
        let mut state = self
            .imported_regions
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let releaser = state
            .pin_releaser
            .get_or_insert_with(|| self.pin_releaser());
        Arc::downgrade(releaser)
    }

    /// Lightweight callback clearing `sparse_aliases` overlapping the cleared guest VA ranges
    /// without evicting UMA slabs or waiting on GPU work. Does not keep the importer alive.
    pub(crate) fn sparse_alias_clearer(self: &Arc<Self>) -> SparseAliasClearer {
        let importer = Arc::downgrade(self);
        Arc::new(move |ranges| {
            if let Some(importer) = importer.upgrade() {
                importer
                    .buffer_addrs
                    .clear_sparse_aliases_for_ranges(ranges);
            }
        })
    }

    /// Weak reference to this importer's retained sparse-alias clearer, sharing the lifetime of
    /// `self.imported_regions` without introducing a reference cycle.
    pub(crate) fn weak_sparse_alias_clearer(self: &Arc<Self>) -> WeakSparseAliasClearer {
        let mut state = self
            .imported_regions
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let clearer = state
            .sparse_alias_clearer
            .get_or_insert_with(|| self.sparse_alias_clearer());
        Arc::downgrade(clearer)
    }
}

#[cfg(test)]
impl UmaAutoImporter {
    /// Insert a synthetic cached UMA auto-import slab for unit tests covering eviction scopes.
    pub(crate) fn insert_test_slab(
        &self,
        base: u64,
        size: u64,
        buf_id: BufferId,
        pin: Box<dyn crate::exports::GuestMemoryPin>,
        range_guard: crate::resource::HostImportRangeGuard,
        touches_physical: bool,
    ) -> Arc<AtomicBool> {
        let evicted = Arc::new(AtomicBool::new(false));
        let mut state = self
            .imported_regions
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        state.slabs.push(ImportedUmaSlab {
            base,
            size,
            buf_id,
            pin,
            range_guard,
            touches_physical,
            evicted: Arc::clone(&evicted),
        });
        self.buffer_addrs.insert_uma_slab(base, size, buf_id);
        evicted
    }
}
