//! Taking cached imports away from memory that is about to be mapped elsewhere.

use super::*;

impl UmaAutoImporter {
    /// Evict every cached `MEM_PHYSICAL` [`ImportedUmaSlab`] AND every registered live
    /// `MEM_PHYSICAL` placed-buffer external host import whose `[base .. base + size)` overlaps
    /// any half-open `[start .. end)` interval in `ranges`.
    ///
    /// Removes evicted handles from [`BufferAddressRegistry`] before releasing the internal lock,
    /// drains the GPU once via `host.wait_idle()`, then destroys each host buffer and drops its
    /// pin and active-import range guard. If `wait_idle()` fails, both the pin and range guard are
    /// leaked (`std::mem::forget`) and `destroy_buffer` is skipped (fail-closed, matching
    /// [`Self::drop`]).
    ///
    /// Non-physical slabs (which may be aliased by placed `ID3D12Resource` instances) and
    /// `GuestVaSync` fallback buffers (which hold no permanent pin on `MEM_PHYSICAL`) are never
    /// evicted.
    pub(crate) fn evict_overlapping_slabs(&self, ranges: &[(u64, u64)]) -> usize {
        if ranges.is_empty() {
            return 0;
        }
        let active_reaper = self.deferred_buffer_reaper.clone().or_else(|| {
            self.upload_tracker
                .as_ref()
                .map(|u| u.deferred_buffer_reaper())
        });
        // Reap any previously deferred evicted slabs whose recording epochs/tickets have now
        // completed so `UpdatePageMappingsX` retry loops release pins promptly.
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
            slab.touches_physical && range_overlaps_any(slab.base, slab.size)
        };
        let (evicted_slabs, evicted_placed): (
            Vec<ImportedUmaSlab>,
            Vec<ExternalHostImportBacking>,
        ) = {
            let mut state = self
                .imported_regions
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let mut removed_slabs = Vec::new();
            if state.slabs.iter().any(slab_overlaps_any) {
                let mut kept = Vec::with_capacity(state.slabs.len());
                for slab in state.slabs.drain(..) {
                    if slab_overlaps_any(&slab) {
                        if slab.range_guard.is_further() {
                            self.further.remove(slab.buf_id);
                        } else {
                            self.buffer_addrs.remove_by_id(slab.buf_id);
                        }
                        crate::short_views::forget_window(slab.buf_id);
                        removed_slabs.push(slab);
                    } else {
                        kept.push(slab);
                    }
                }
                state.slabs = kept;
                // What the driver refused may be taken now.
                let mut refused = self
                    .further
                    .refused
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                refused.clear();
            }
            let mut removed_placed = Vec::new();
            if !state.evictable_placed_imports.is_empty() {
                let mut kept_placed = Vec::with_capacity(state.evictable_placed_imports.len());
                for weak in state.evictable_placed_imports.drain(..) {
                    let Some(arc) = weak.upgrade() else {
                        continue;
                    };
                    let taken = {
                        let mut slot = arc.lock().unwrap_or_else(|p| p.into_inner());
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
                        self.buffer_addrs.remove_by_id(backing.buf_id);
                        removed_placed.push(backing);
                    } else {
                        kept_placed.push(weak);
                    }
                }
                state.evictable_placed_imports = kept_placed;
            }
            (removed_slabs, removed_placed)
        };
        let evicted_count = evicted_slabs.len() + evicted_placed.len();
        if evicted_count == 0 {
            return 0;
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
                // until the recording epoch finishes, so `UpdatePageMappingsX` observes
                // `OverlappingPin` cleanly), or fail closed if no reaper is attached.
                if let Some(reaper) = active_reaper {
                    for slab in evicted_slabs {
                        reaper.retire_or_drain_on_resource_drop(
                            &*self.host,
                            crate::resource::RetiredBuffer {
                                buf_id: slab.buf_id,
                                estimated_bytes: slab.size,
                                pin: Some(slab.pin),
                                range_guard: Some(slab.range_guard),
                                guest_allocation: None,
                                tickets: Vec::new(),
                                retire_epoch: 0,
                            },
                        );
                    }
                    for backing in evicted_placed {
                        reaper.retire_or_drain_on_resource_drop(
                            &*self.host,
                            crate::resource::RetiredBuffer {
                                buf_id: backing.buf_id,
                                estimated_bytes: backing.size,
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
                return evicted_count;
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
            return evicted_count;
        }
        let quiesced = self.host.wait_idle().is_ok();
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
        evicted_count
    }
}
