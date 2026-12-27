//! Coherent 4 KiB sub-page CPU-write reconciliation and safe live-heap descriptor guard
//! (`#1066`, `#1070`, `#1072`).

use std::sync::Arc;
use std::sync::atomic::Ordering;

use gantry_host_api::command::CommandListKind;
use gantry_host_api::{CommandListId, GpuResult, HostGpu};

use super::PAGE_HASH_UNTRACKED;
use super::owner::{ShadowArenaEntry, ShadowArenaOwner};

/// Safe command-list recording hook for shader-visible descriptor heaps (`#1072`).
///
/// # Why Live-Heap Mutation Is Forbidden
///
/// In `VkHost`, every shader-visible `CBV_SRV_UAV` descriptor heap is a single persistently-mapped
/// `Upload` `VkBuffer` written immediately via unsynchronized CPU `memcpy`
/// (`HostGpu::write_descriptors`). Overwriting live V# records during command-list recording races
/// against earlier GPU submissions executing from that heap — exposing uninitialized `S_shadow`
/// VRAM before the new list's gap copy submits and tearing 64-bit V# BDAs across PCIe/L2.
///
/// This helper therefore emits **zero** `host.write_descriptors` / `host.descriptors_written`
/// calls, leaves `heap.slots` and `HeapEntry::buffer_view_meta` intact (metadata remains used by
/// `ClearUnorderedAccessView*` and `is_rtas` root harvesting in `bvh_validate.rs`), and performs
/// no un-redirected heap-slot promotions. It only records `shadow_arena.generation()` in
/// `heap.last_reconciled_shadow_gen` so callers skip redundant checks.
pub(crate) fn reconcile_heap_buffer_views_for_shadow(
    _host: &dyn HostGpu,
    _cmd: CommandListId,
    _cmd_kind: CommandListKind,
    heap: &crate::heap::HeapEntry,
    shadow_arena: &ShadowArenaOwner,
) -> GpuResult<()> {
    if heap.desc.ty != crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV {
        return Ok(());
    }
    if heap.host_heap_id().is_none() {
        return Ok(());
    }
    let shadow_gen = shadow_arena.generation();
    if shadow_gen != 0 && heap.last_reconciled_shadow_gen.load(Ordering::Acquire) == shadow_gen {
        return Ok(());
    }
    heap.last_reconciled_shadow_gen
        .store(shadow_gen, Ordering::Release);
    Ok(())
}

/// Safe recording hook over every unique descriptor heap referenced by `heaps` (`#1072`).
///
/// Emits zero unsynchronized live-heap `host.write_descriptors` mutations and zero GPU copies.
pub(crate) fn reconcile_heaps_for_shadow<'a>(
    host: &dyn HostGpu,
    cmd: CommandListId,
    cmd_kind: CommandListKind,
    heaps: impl IntoIterator<Item = &'a crate::heap::HeapEntry>,
    shadow_arena: &ShadowArenaOwner,
) -> GpuResult<()> {
    if !shadow_arena.has_any() {
        return Ok(());
    }
    let mut seen: Vec<usize> = Vec::new();
    for heap in heaps {
        let ptr = heap as *const crate::heap::HeapEntry as usize;
        if seen.contains(&ptr) {
            continue;
        }
        seen.push(ptr);
        reconcile_heap_buffer_views_for_shadow(host, cmd, cmd_kind, heap, shadow_arena)?;
    }
    Ok(())
}

impl ShadowArenaOwner {
    /// Advance the coherent reconciliation epoch so the next
    /// [`Self::reconcile_coherent_cpu_writes`] call re-hashes active `Shadow` 4 KiB pages.
    #[inline]
    pub fn advance_reconcile_epoch(&self) {
        if !self.has_any() {
            return;
        }
        self.core.reconcile_epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Detect coherent zero-copy UMA CPU writes over active `Shadow` 4 KiB pages, deduplicated by
    /// submission/fence epoch (`#1066`).
    ///
    /// Lock-free `Relaxed` fast path when no shadow entries exist. Returns the number of 4 KiB
    /// pages invalidated back to `RangeOwner::Guest`.
    pub fn reconcile_coherent_cpu_writes(&self) -> u64 {
        if !self.core.query.has_shadows.load(Ordering::Relaxed) {
            return 0;
        }
        let cur_epoch = self.core.reconcile_epoch.load(Ordering::Acquire);
        if self.core.last_reconciled_epoch.load(Ordering::Acquire) == cur_epoch {
            return 0;
        }
        let invalidated = self.reconcile_coherent_cpu_writes_force();
        self.core
            .last_reconciled_epoch
            .store(cur_epoch, Ordering::Release);
        invalidated
    }

    /// Unconditionally re-hash all tracked clamped guest-RAM sub-pages covering active `Shadow`
    /// ranges and subtract ONLY each modified `[sub_start, sub_end)` slice back to
    /// `RangeOwner::Guest`, bumping `generation` if any sub-page changed (`#1066`, `#1070`).
    ///
    /// Fails closed (returning `0` without dereferencing guest RAM) when `virtual_allocation_query`
    /// or `memory_pinner` is not wired.
    pub fn reconcile_coherent_cpu_writes_force(&self) -> u64 {
        if !self.core.query.has_shadows.load(Ordering::Relaxed) {
            return 0;
        }
        if !self.core.can_hash_guest_memory() {
            return 0;
        }
        let entries: Vec<Arc<ShadowArenaEntry>> = {
            let state = self
                .core
                .query
                .state
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            state.entries.values().cloned().collect()
        };
        let mut total_invalidated_subpages = 0u64;
        for entry in entries {
            let tracked = {
                let map = entry.ownership.lock().unwrap_or_else(|p| p.into_inner());
                map.snapshot_tracked_subpages()
            };
            if tracked.is_empty() {
                continue;
            }
            let mut modified: Vec<(u64, u64, u64)> = Vec::new();
            for (sub_start, sub_end, old_hash) in tracked {
                let cur_hash = self
                    .core
                    .hash_guest_subrange(entry.guest_base, sub_start, sub_end);
                if cur_hash != PAGE_HASH_UNTRACKED && cur_hash != old_hash {
                    modified.push((sub_start, sub_end, old_hash));
                }
            }
            if modified.is_empty() {
                continue;
            }
            let inv = {
                let mut map = entry.ownership.lock().unwrap_or_else(|p| p.into_inner());
                map.apply_modified_subpages(&modified)
            };
            total_invalidated_subpages = total_invalidated_subpages.saturating_add(inv);
        }
        if total_invalidated_subpages > 0 {
            self.core
                .coherent_page_invalidations
                .fetch_add(total_invalidated_subpages, Ordering::Relaxed);
            self.core.generation.fetch_add(1, Ordering::AcqRel);
        }
        total_invalidated_subpages
    }
}
