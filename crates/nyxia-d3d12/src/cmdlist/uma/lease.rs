//! Slab leases and on-demand re-acquisition for placed buffers over imported UMA slabs.

use super::*;

/// Resolved host buffer backing over a UMA slab (or ReBAR slab),
/// paired with its monotonic eviction flag (`None` for non-evictable backings).
#[derive(Clone)]
pub(crate) struct SlabLease {
    pub(crate) buf_id: BufferId,
    pub(crate) host_offset: u64,
    pub(crate) map_addr: usize,
    pub(crate) evicted: Option<Arc<AtomicBool>>,
}

impl UmaAutoImporter {
    /// Return the owning device's timeline tracker, if attached.
    #[inline]
    pub(crate) fn device_timeline(&self) -> Option<&Arc<crate::resource::DeviceTimeline>> {
        self.device_timeline.as_ref()
    }

    /// Return whether `[va .. va + size)` overlaps any active host-import exclusion range.
    #[inline]
    pub(crate) fn overlaps_excluded(&self, va: u64, size: u64) -> bool {
        let (Ok(va_usize), Ok(size_usize)) = (usize::try_from(va), usize::try_from(size)) else {
            return false;
        };
        self.active_host_imports
            .overlaps_excluded(va_usize, size_usize)
    }

    /// Return `Some((buf_id, va - slab_base))` if `self` already owns a slab covering
    /// `[va .. va + size)` without performing any new host import.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn find_existing_slab(&self, va: u64, size: u64) -> Option<(BufferId, u64)> {
        self.find_existing_slab_lease(va, size)
            .map(|lease| (lease.buf_id, lease.host_offset))
    }

    /// Return a [`SlabLease`] if `self` already owns a live slab covering `[va .. va + size)`
    /// without performing any new host import.
    pub(crate) fn find_existing_slab_lease(&self, va: u64, size: u64) -> Option<SlabLease> {
        if !self.is_xbox || va == 0 || size == 0 {
            return None;
        }
        let state = self
            .imported_regions
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        Self::find_covering_slab_lease(&state.slabs, va, size)
    }

    pub(super) fn find_covering_slab_lease(
        slabs: &[ImportedUmaSlab],
        va: u64,
        size: u64,
    ) -> Option<SlabLease> {
        let req_end = va.checked_add(size)?;
        let map_addr = usize::try_from(va).ok()?;
        for slab in slabs.iter().rev() {
            let slab_end = slab.base.saturating_add(slab.size);
            if va >= slab.base && req_end <= slab_end && !slab.evicted.load(Ordering::SeqCst) {
                return Some(SlabLease {
                    buf_id: slab.buf_id,
                    host_offset: va - slab.base,
                    map_addr,
                    evicted: slab.touches_physical.then(|| Arc::clone(&slab.evicted)),
                });
            }
        }
        None
    }

    /// Lend the import that a live placed buffer made over `[va .. va + size)`. Other buffers
    /// use it from now on, so it becomes one of the importer's slabs: it no longer goes when
    /// the buffer that made it is released, only when its memory is taken back.
    fn adopt_covering_placed_locked(
        &self,
        state: &mut UmaImporterState,
        va: u64,
        size: u64,
    ) -> Option<SlabLease> {
        let req_end = va.checked_add(size)?;
        let covers = |backing: &ExternalHostImportBacking| {
            va >= backing.base
                && req_end <= backing.base.saturating_add(backing.size)
                && !backing.evicted.load(Ordering::SeqCst)
        };
        let backing = state
            .evictable_placed_imports
            .iter()
            .rev()
            .find_map(|weak| {
                let slot_arc = weak.upgrade()?;
                let mut slot = slot_arc.lock().unwrap_or_else(|p| p.into_inner());
                if slot.as_ref().is_some_and(covers) {
                    slot.take()
                } else {
                    None
                }
            })?;
        let (base, bytes, buf_id) = (backing.base, backing.size, backing.buf_id);
        state.slabs.push(ImportedUmaSlab {
            base,
            size: bytes,
            buf_id,
            pin: backing.pin,
            range_guard: backing.range_guard,
            touches_physical: true,
            evicted: backing.evicted,
        });
        self.buffer_addrs.insert_uma_slab(base, bytes, buf_id);
        self.note_reach(buf_id, base.saturating_add(bytes));
        Self::find_covering_slab_lease(&state.slabs, va, size)
    }

    /// Resolve a covering live host slab (or ReBAR slab) for `[va .. va + size)`, lend a placed
    /// buffer's import as a new slab, or import a fresh committed readable Xbox UMA slab.
    ///
    /// Returns a [`SlabLease`] carrying the host handle, offset, CPU-accessible VA, and monotonic
    /// eviction flag (for `MEM_PHYSICAL` imports), or a static reason string on refusal.
    pub(crate) fn resolve_or_import_slab_lease(
        &self,
        va: u64,
        size: u64,
    ) -> Result<SlabLease, &'static str> {
        if !self.is_xbox {
            return Err("not_xbox");
        }
        if va == 0 {
            return Err("zero_va");
        }
        if size == 0 {
            return Err("zero_size");
        }
        if size > self.max_window {
            return Err("exceeds_max_window");
        }
        if va.checked_add(size).is_none() {
            return Err("overflow");
        }
        let query = self.virtual_allocation_query.as_ref();
        let align = self
            .host
            .host_memory_import_alignment()
            .filter(|&a| a != 0 && a.is_power_of_two());
        for attempt in 0..3usize {
            let target_va = match self.resolve_backing_alias(va, size) {
                BackingAlias::ContiguousBacking { backing_va } => {
                    if backing_va == 0 {
                        return Err("unmapped");
                    }
                    if backing_va.checked_add(size).is_none() {
                        return Err("overflow");
                    }
                    backing_va
                }
                BackingAlias::NonContiguousOrUnmapped => return Err("non_contiguous_alias"),
                BackingAlias::NotAliased => va,
            };
            if let Some(slab) = self.try_resolve_and_register_rebar(target_va, size) {
                self.rebar_telemetry.record_uma_direct_hit();
                let Ok(map_addr) = usize::try_from(target_va) else {
                    return Err("overflow");
                };
                return Ok(SlabLease {
                    buf_id: slab.buffer_id,
                    host_offset: target_va - slab.base_va as u64,
                    map_addr,
                    evicted: None,
                });
            }
            let Some(align) = align else {
                return Err("no_import_align");
            };
            let Some(query) = query else {
                return Err("no_query");
            };
            if self.memory_pinner.is_none() {
                return Err("no_pinner");
            }
            let Ok(target_va_usize) = usize::try_from(target_va) else {
                return Err("overflow");
            };
            {
                let state = self
                    .imported_regions
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                if let Some(lease) = Self::find_covering_slab_lease(&state.slabs, target_va, size) {
                    return Ok(lease);
                }
            }
            let initial_is_physical = query(target_va_usize).is_some_and(|info| info.is_physical);
            let phys_cap = physical_window_cap(target_va, size, align).unwrap_or(self.max_window);
            let span_cap = if initial_is_physical {
                self.max_window.min(phys_cap)
            } else {
                self.max_window
            };
            let (span_base, span_size) =
                contiguous_committed_readable_span(query, target_va, size, span_cap)?;
            let touches_physical = range_touches_physical_allocation(query, target_va, size);
            let window_cap = if touches_physical {
                if self.max_window == 0 {
                    0
                } else {
                    effective_uma_max_window(phys_cap, self.max_window, align)
                }
            } else {
                self.max_window
            };
            let Some((win_start, win_size)) = compute_uma_auto_import_window_with_cap(
                target_va, size, span_base, span_size, align, window_cap,
            ) else {
                return Err("unaligned");
            };
            let Some(win_end) = win_start.checked_add(win_size) else {
                return Err("overflow");
            };
            if win_end.saturating_sub(target_va) < size {
                return Err("unaligned");
            }
            if !is_committed_readable_guest_range(query, win_start, win_size) {
                return Err("unreadable");
            }
            let mut state = self
                .imported_regions
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Some(lease) = Self::find_covering_slab_lease(&state.slabs, target_va, size) {
                return Ok(lease);
            }
            match self.try_import_clamped_slab_locked(
                &mut state.slabs,
                target_va_usize,
                size,
                win_start,
                win_end,
                align,
            ) {
                Ok((slab_base, _slab_size, buf_id)) => {
                    let evicted = state
                        .slabs
                        .last()
                        .filter(|s| s.buf_id == buf_id && s.touches_physical)
                        .map(|s| Arc::clone(&s.evicted));
                    return Ok(SlabLease {
                        buf_id,
                        host_offset: target_va - slab_base,
                        map_addr: target_va_usize,
                        evicted,
                    });
                }
                Err("alias_changed") if attempt + 1 < 3 => continue,
                Err("import_overlap") => {
                    if let Some(lease) =
                        self.adopt_covering_placed_locked(&mut state, target_va, size)
                    {
                        return Ok(lease);
                    }
                    if let Ok(size_usize) = usize::try_from(size)
                        && self
                            .active_host_imports
                            .overlaps_excluded(target_va_usize, size_usize)
                    {
                        if let Some(fb) = state.fallback_buffers.iter().rev().find(|fb| {
                            let fb_end = fb.base.saturating_add(fb.size);
                            target_va >= fb.base && target_va.saturating_add(size) <= fb_end
                        }) {
                            return Ok(SlabLease {
                                buf_id: fb.buf_id,
                                host_offset: target_va - fb.base,
                                map_addr: target_va_usize,
                                evicted: None,
                            });
                        }
                        if let Ok((fb_base, _fb_size, buf_id)) = self
                            .try_create_guest_va_sync_fallback_locked(
                                &mut state,
                                target_va,
                                size,
                                query,
                                "import_overlap",
                                true,
                            )
                        {
                            return Ok(SlabLease {
                                buf_id,
                                host_offset: target_va - fb_base,
                                map_addr: target_va_usize,
                                evicted: None,
                            });
                        }
                    }
                    return Err("import_overlap");
                }
                Err(reason) => return Err(reason),
            }
        }
        Err("alias_changed")
    }
}

/// Largest window over physical memory for a buffer at `va`: the usual one, or as much as the
/// buffer takes with both ends moved out to `align`.
fn physical_window_cap(va: u64, size: u64, align: u64) -> Option<u64> {
    let end = align_up_u64(va.checked_add(size)?, align)?;
    Some(MAX_PHYSICAL_UMA_IMPORT_WINDOW.max(end - align_down_u64(va, align)))
}

#[cfg(test)]
mod cap_tests {
    use super::*;

    #[test]
    fn a_large_buffer_off_the_alignment_still_fits_its_window() {
        const ALIGN: u64 = 64 << 10;
        const SIZE: u64 = 16 << 20;
        let base = 1 << 32;
        let va = base + 256;
        let cap = physical_window_cap(va, SIZE, ALIGN).unwrap();
        assert_eq!(cap, SIZE + ALIGN);
        let (start, len) =
            compute_uma_auto_import_window_with_cap(va, SIZE, base, 32 << 20, ALIGN, cap).unwrap();
        assert!(
            start <= va && start + len >= va + SIZE,
            "{start:#x} {len:#x}"
        );
        assert_eq!(physical_window_cap(base, 4096, ALIGN), Some(SIZE));
        assert_eq!(physical_window_cap(u64::MAX - 1, 4096, ALIGN), None);
    }
}
