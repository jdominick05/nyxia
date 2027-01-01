//! Coherent 4 KiB sub-page CPU-write reconciliation, safe recording-time live-heap guard, and
//! submit-safe descriptor-table shadow reconciliation (`#1066`, `#1070`, `#1072`, `#1084`).

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Duration;

use gantry_host_api::command::CommandListKind;
use gantry_host_api::descriptor::{BufferView, Descriptor, DescriptorRange};
use gantry_host_api::{CommandListId, DescriptorHeapId, GpuError, GpuResult, HostGpu};

use crate::heap::{BufferViewMeta, CpuDescriptorSlot, HeapEntry};
use crate::queue::ScratchBufferReaper;

use super::owner::{ShadowArenaEntry, ShadowArenaOwner};
use super::ownership::NEAR_PAGES;
use super::ownership::{PromoteMode, RangeClassification};
use super::walk::modified_subpages;

/// Bounded timeout when draining in-flight submissions referencing a descriptor heap or waiting on
/// a pre-submit shadow gap-fill copy command list (`#1084`).
pub(crate) const SHADOW_DESC_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

/// Outcome of [`reconcile_heaps_for_submit`] (`#1084`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SubmitHeapReconcileOutcome {
    /// Reconciliation finished (either fast-path skipped or applied cleanly).
    Ok,
    /// Host reported `GpuError::DeviceLost` while preparing/draining; caller must fail closed
    /// without mutating descriptors or submitting the pending batch.
    DeviceLost,
}

type HeapQueueTicket = (usize, Weak<ScratchBufferReaper>, u64);

#[derive(Default)]
struct HeapShadowTicketRegistry {
    by_host_id: HashMap<DescriptorHeapId, Vec<(Weak<HeapEntry>, Vec<HeapQueueTicket>)>>,
}

static HEAP_SHADOW_TICKETS: OnceLock<Mutex<HeapShadowTicketRegistry>> = OnceLock::new();

fn heap_shadow_tickets() -> &'static Mutex<HeapShadowTicketRegistry> {
    HEAP_SHADOW_TICKETS.get_or_init(|| Mutex::new(HeapShadowTicketRegistry::default()))
}

/// Record that GPU submission `(reaper, ticket)` references shader-visible `CBV_SRV_UAV` `heap`
/// (`#1084`).
///
/// Keyed by `(DescriptorHeapId, Weak<HeapEntry>)` so host-handle reuse or heap drop cannot alias
/// or leak entries. Callers invoke this strictly after `HostGpu::submit` accepts the batch.
pub(crate) fn record_heap_submit_ticket(
    heap: &Arc<HeapEntry>,
    reaper: &Arc<ScratchBufferReaper>,
    ticket: u64,
) {
    if ticket == 0 {
        return;
    }
    let Some(host_heap) = heap.host_heap_id() else {
        return;
    };
    let reaper_key = Arc::as_ptr(reaper) as usize;
    let heap_weak = Arc::downgrade(heap);
    let reaper_weak = Arc::downgrade(reaper);

    let mut reg = heap_shadow_tickets()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let entries = reg.by_host_id.entry(host_heap).or_default();
    entries.retain(|(w, tickets)| w.strong_count() > 0 && !tickets.is_empty());
    let slot = if let Some((_, tickets)) = entries
        .iter_mut()
        .find(|(w, _)| Weak::ptr_eq(w, &heap_weak))
    {
        tickets
    } else {
        entries.push((heap_weak, Vec::new()));
        &mut entries.last_mut().expect("just pushed").1
    };
    slot.retain(|(_, rw, _)| rw.strong_count() > 0);
    if let Some((_, _, existing)) = slot.iter_mut().find(|(k, _, _)| *k == reaper_key) {
        *existing = (*existing).max(ticket);
    } else {
        slot.push((reaper_key, reaper_weak, ticket));
    }
}

/// Snapshot all live `(reaper_key, reaper, ticket)` tuples recorded for `heap` without holding
/// any lock across GPU fence waits (`#1084`).
pub(crate) fn snapshot_heap_submit_tickets(
    heap: &Arc<HeapEntry>,
) -> Vec<(usize, Arc<ScratchBufferReaper>, u64)> {
    let Some(host_heap) = heap.host_heap_id() else {
        return Vec::new();
    };
    let heap_weak = Arc::downgrade(heap);
    let mut reg = heap_shadow_tickets()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let Some(entries) = reg.by_host_id.get_mut(&host_heap) else {
        return Vec::new();
    };
    entries.retain(|(w, _)| w.strong_count() > 0);
    let mut out = Vec::new();
    if let Some((_, tickets)) = entries
        .iter_mut()
        .find(|(w, _)| Weak::ptr_eq(w, &heap_weak))
    {
        tickets.retain(|(k, rw, t)| {
            if let Some(arc) = rw.upgrade() {
                out.push((*k, arc, *t));
                true
            } else {
                false
            }
        });
    }
    if entries.is_empty() {
        reg.by_host_id.remove(&host_heap);
    }
    out
}

/// Prune tickets `<= completed_ticket` on `(heap, reaper_key)` after a wait succeeds (`#1084`).
fn prune_completed_heap_ticket(heap: &Arc<HeapEntry>, reaper_key: usize, completed_ticket: u64) {
    let Some(host_heap) = heap.host_heap_id() else {
        return;
    };
    let heap_weak = Arc::downgrade(heap);
    let mut reg = heap_shadow_tickets()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let Some(entries) = reg.by_host_id.get_mut(&host_heap) else {
        return;
    };
    if let Some((_, tickets)) = entries
        .iter_mut()
        .find(|(w, _)| Weak::ptr_eq(w, &heap_weak))
    {
        tickets.retain(|(k, rw, t)| {
            rw.strong_count() > 0 && (*k != reaper_key || *t > completed_ticket)
        });
    }
    entries.retain(|(w, tickets)| w.strong_count() > 0 && !tickets.is_empty());
    if entries.is_empty() {
        reg.by_host_id.remove(&host_heap);
    }
}

/// Safe command-list recording hook for shader-visible descriptor heaps (`#1072`, `#1084`).
///
/// # Why Live-Heap Mutation Is Forbidden During Recording
///
/// In `VkHost`, every shader-visible `CBV_SRV_UAV` descriptor heap is a single persistently-mapped
/// `Upload` `VkBuffer` written immediately via unsynchronized CPU `memcpy`
/// (`HostGpu::write_descriptors`). Overwriting live V# records during command-list recording races
/// against earlier GPU submissions executing from that heap — exposing uninitialized `S_shadow`
/// VRAM before the new list's gap copy submits and tearing 64-bit V# BDAs across PCIe/L2.
///
/// Descriptor-table and bindless shadow patching is performed strictly at submission time by
/// [`reconcile_heaps_for_submit`], after draining any prior in-flight submissions referencing the
/// target heap and completing any required `guest -> shadow` gap-fill copies. This recording-time
/// hook therefore emits **zero** `host.write_descriptors` / `host.descriptors_written` /
/// `host.copy_buffer` calls, leaves `heap.slots` and `HeapEntry::buffer_view_meta` intact, and
/// leaves `heap.last_reconciled_shadow_gen` unadvanced so submission-time reconciliation still
/// inspects the heap.
#[cfg(test)]
pub(crate) fn reconcile_heap_buffer_views_for_shadow(
    _host: &dyn HostGpu,
    _cmd: CommandListId,
    _cmd_kind: CommandListKind,
    _heap: &HeapEntry,
    _shadow_arena: &ShadowArenaOwner,
) -> GpuResult<()> {
    Ok(())
}

/// Safe recording hook over every unique descriptor heap referenced by `heaps` (`#1072`, `#1084`).
///
/// Emits zero unsynchronized live-heap `host.write_descriptors` mutations and zero GPU copies.
pub(crate) fn reconcile_heaps_for_shadow<'a>(
    _host: &dyn HostGpu,
    _cmd: CommandListId,
    _cmd_kind: CommandListKind,
    _heaps: impl IntoIterator<Item = &'a HeapEntry>,
    _shadow_arena: &ShadowArenaOwner,
) -> GpuResult<()> {
    Ok(())
}

struct HeapSlotSnapshot {
    slot: u32,
    meta: BufferViewMeta,
    cur_bda: u64,
}

struct DirtyHeapPatch {
    slot: u32,
    expected_meta: BufferViewMeta,
    target_bda: u64,
    target_is_shadow: bool,
}

#[inline]
fn slot_current_bda(slots: &[CpuDescriptorSlot], slot: u32) -> u64 {
    match slots.get(slot as usize) {
        Some(CpuDescriptorSlot::Shader(Descriptor::Buffer(bv))) => bv.address,
        _ => 0,
    }
}

/// Submit-safe descriptor-table and bindless `CBV_SRV_UAV` heap reconciliation (`#1084`).
///
/// # Ordering & Race-Freedom Contract
///
/// 1. **Zero-overhead steady-state fast path:** heaps whose `last_reconciled_shadow_gen()` matches
///    `shadow_arena.generation()` (or, when `!shadow_arena.has_any()`, whose
///    `has_shadow_patched_slots()` is `false`) are skipped with a single atomic load, zero mutex
///    locks, zero fence waits, and zero `write_descriptors` calls.
/// 2. **Gap-fill before redirect:** for `is_uav` and `RangeClassification::Mixed` buffer views
///    whose full `[slab_offset, slab_offset + size)` fits in a single shadow chunk and within
///    `entry.total_bytes`, unpromoted `Guest` gaps (and `max_ranges` cap-merge gaps) are copied
///    `guest slab -> shadow chunks` inside a lazily created `gap_cmd` (`PromoteMode::ReadModifyWrite`).
///    That `gap_cmd` is submitted and waited on **before** any descriptor is patched to `S_shadow`.
///    Views that cross a chunk boundary, exceed `entry.total_bytes`, fail promotion, or remain
///    `Mixed` due to concurrent CPU invalidation are **never** pointed at `S_shadow`.
/// 3. **Drain before live-heap mutation:** before calling `host.write_descriptors` on any heap with
///    non-empty dirty patches, every live prior GPU submission ticket referencing that heap is
///    drained with a bounded wait (no heap or shadow locks held across the wait).
/// 4. **RTAS preservation:** `meta.is_rtas == true` views are never promoted, rewritten, or mutated
///    in `buffer_view_meta`, `heap.slots`, or host descriptors.
/// 5. **Cross-queue TOCTOU closure & lock order (`#1084`):**
///    - Normal submits acquire `shadow_arena.read_reconcile_gate()` strictly across
///      `{ queue.timeline.lock(); host.submit(...); record_heap_submit_ticket(...); }`.
///    - Phase C waits on `gap_cmd` and drains currently visible heap tickets outside the gate so
///      other queues remain unblocked during long GPU waits.
///    - Phase D (only when at least one heap has applicable dirty patches) acquires
///      `shadow_arena.write_reconcile_gate()`, re-snapshots any live tickets that arrived before
///      the write lock was acquired, drains them via `wait_for_ticket_gpu` (zero `slots`,
///      `buffer_view_meta`, `queue.timeline`, or `ShadowArena` locks held across the wait), and
///      only then writes descriptors under `heap.slots.write()` -> `heap.buffer_view_meta.write()`
///      (matching `device/descriptors/copy.rs`).
///    - Both the initial snapshot and Phase D acquire `heap.slots` before `heap.buffer_view_meta`
///      and leave `last_reconciled_shadow_gen` unadvanced if any slot raced or failed so the next
///      submit retries cleanly.
pub(crate) fn reconcile_heaps_for_submit<F>(
    host: &dyn HostGpu,
    heaps: &[Arc<HeapEntry>],
    shadow_arena: &ShadowArenaOwner,
    mut submit_and_wait_gap_cmd: F,
) -> SubmitHeapReconcileOutcome
where
    F: FnMut(CommandListId, Duration) -> Result<(usize, u64), GpuError>,
{
    if heaps.is_empty() {
        return SubmitHeapReconcileOutcome::Ok;
    }
    let sa_has_any = shadow_arena.has_any();
    let initial_gen = shadow_arena.generation();

    let mut dirty_heaps: Vec<Arc<HeapEntry>> = Vec::new();
    for heap in heaps {
        if heap.desc.ty != crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
            || (heap.desc.flags & crate::types::D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) == 0
            || heap.host_heap_id().is_none()
        {
            continue;
        }
        let needs_check = if sa_has_any {
            initial_gen == 0 || heap.last_reconciled_shadow_gen() != initial_gen
        } else {
            heap.has_shadow_patched_slots()
        };
        if needs_check && !dirty_heaps.iter().any(|h| Arc::ptr_eq(h, heap)) {
            dirty_heaps.push(Arc::clone(heap));
        }
    }
    if dirty_heaps.is_empty() {
        return SubmitHeapReconcileOutcome::Ok;
    }
    // Snapshot sparse buffer-view metadata + current written BDAs deterministically, preserving
    // `slots` -> `buffer_view_meta` lock order to match Phase D and `device/descriptors/copy.rs`.
    let mut snapshots: Vec<Vec<HeapSlotSnapshot>> = Vec::with_capacity(dirty_heaps.len());
    let mut initial_any_shadow_meta: Vec<bool> = Vec::with_capacity(dirty_heaps.len());
    for heap in &dirty_heaps {
        let mut items: Vec<HeapSlotSnapshot> = Vec::new();
        let mut any_shadow = false;
        let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
        let mut meta_map = heap
            .buffer_view_meta
            .write()
            .unwrap_or_else(|p| p.into_inner());
        // Views that came out of their tokens have no buffer yet. They get it under the lock
        // that the snapshot is taken under: none can be synced between the two.
        crate::heap::fill_slabs(meta_map.values_mut(), host, shadow_arena.buffer_addrs());
        if !meta_map.is_empty() {
            for (&slot, &meta) in meta_map.iter() {
                if meta.currently_shadow {
                    any_shadow = true;
                }
                if meta.is_rtas || meta.size == 0 {
                    continue;
                }
                items.push(HeapSlotSnapshot {
                    slot,
                    meta,
                    cur_bda: slot_current_bda(&slots, slot),
                });
            }
        }
        drop(meta_map);
        drop(slots);
        items.sort_unstable_by_key(|s| s.slot);
        snapshots.push(items);
        initial_any_shadow_meta.push(any_shadow);
    }

    let mut heap_had_error: Vec<bool> = vec![false; dirty_heaps.len()];
    let mut heap_used_gap_cmd: Vec<bool> = vec![false; dirty_heaps.len()];
    let mut gap_cmd: Option<CommandListId> = None;
    let mut gap_cmd_has_copies = false;

    let mut ensure_gap_cmd = || -> GpuResult<CommandListId> {
        if let Some(cmd) = gap_cmd {
            return Ok(cmd);
        }
        let cmd = host.create_command_list(CommandListKind::Copy)?;
        if let Err(e) = host.begin_command_list(cmd) {
            host.destroy_command_list(cmd);
            return Err(e);
        }
        gap_cmd = Some(cmd);
        Ok(cmd)
    };

    // Phase A: promote UAV slots first, then Mixed non-UAV slots, into the lazy pre-submit copy
    // command list so overlapping SRV/CBV slots observe post-promotion ownership deterministically.
    if sa_has_any {
        for pass_uav in [true, false] {
            for (heap_idx, items) in snapshots.iter().enumerate() {
                for item in items {
                    if item.meta.is_uav != pass_uav {
                        continue;
                    }
                    let Some(slab_id) = item.meta.slab_id else {
                        continue;
                    };
                    let Some(entry) = shadow_arena.get(slab_id) else {
                        continue;
                    };
                    let Some(end) = item.meta.slab_offset.checked_add(item.meta.size) else {
                        continue;
                    };
                    if end > entry.total_bytes {
                        continue;
                    }
                    if entry
                        .resolve_range(item.meta.slab_offset, item.meta.size)
                        .is_err()
                    {
                        continue;
                    }
                    let class = entry.classify_range(item.meta.slab_offset, end);
                    let needs_promote = if pass_uav {
                        class != RangeClassification::AllShadow
                    } else {
                        class == RangeClassification::Mixed
                    };
                    if !needs_promote {
                        continue;
                    }
                    let cmd = match ensure_gap_cmd() {
                        Ok(c) => c,
                        Err(GpuError::DeviceLost) => {
                            return SubmitHeapReconcileOutcome::DeviceLost;
                        }
                        Err(_) => {
                            heap_had_error[heap_idx] = true;
                            continue;
                        }
                    };
                    let prev_gap_copies = shadow_arena.ownership_telemetry().gap_copies;
                    match shadow_arena.promote_range_to_shadow_immediate(
                        host,
                        cmd,
                        CommandListKind::Copy,
                        slab_id,
                        item.meta.slab_offset,
                        item.meta.size,
                        PromoteMode::ReadModifyWrite,
                    ) {
                        Ok(_) => {
                            if shadow_arena.ownership_telemetry().gap_copies > prev_gap_copies {
                                gap_cmd_has_copies = true;
                                heap_used_gap_cmd[heap_idx] = true;
                            }
                        }
                        Err(GpuError::DeviceLost) => {
                            let _ = host.end_command_list(cmd);
                            host.destroy_command_list(cmd);
                            return SubmitHeapReconcileOutcome::DeviceLost;
                        }
                        Err(_) => {
                            heap_had_error[heap_idx] = true;
                        }
                    }
                }
            }
        }
    }

    // Phase B: compute minimal per-heap dirty descriptor patches against post-promotion ownership.
    let final_gen = shadow_arena.generation();
    let final_sa_has_any = shadow_arena.has_any();
    let mut patches_per_heap: Vec<Vec<DirtyHeapPatch>> = Vec::with_capacity(dirty_heaps.len());
    for items in &snapshots {
        let mut patches = Vec::new();
        for item in items {
            let meta = item.meta;
            let desired: Option<(u64, bool)> =
                match meta.slab_id.and_then(|id| shadow_arena.get(id)) {
                    None => (meta.currently_shadow && meta.guest_host_bda != 0)
                        .then_some((meta.guest_host_bda, false)),
                    Some(entry) => {
                        let end = meta.slab_offset.checked_add(meta.size);
                        match end.map(|e| (e, entry.classify_range(meta.slab_offset, e))) {
                            Some((_, RangeClassification::AllGuest)) => (meta.currently_shadow
                                && meta.guest_host_bda != 0)
                                .then_some((meta.guest_host_bda, false)),
                            Some((e, RangeClassification::AllShadow)) if e <= entry.total_bytes => {
                                match entry.resolve_range(meta.slab_offset, meta.size) {
                                    Ok((shadow_bda, _, _)) if shadow_bda != 0 => {
                                        Some((shadow_bda, true))
                                    }
                                    _ => (meta.currently_shadow && meta.guest_host_bda != 0)
                                        .then_some((meta.guest_host_bda, false)),
                                }
                            }
                            // `Mixed`, out-of-bounds, or chunk-crossing views MUST NEVER point at
                            // unpromoted `S_shadow` memory (`#1070`, `#1072`, `#1084`).
                            _ => (meta.currently_shadow && meta.guest_host_bda != 0)
                                .then_some((meta.guest_host_bda, false)),
                        }
                    }
                };
            if let Some((target_bda, target_is_shadow)) = desired
                && target_bda != 0
                && (target_bda != item.cur_bda || target_is_shadow != meta.currently_shadow)
            {
                patches.push(DirtyHeapPatch {
                    slot: item.slot,
                    expected_meta: meta,
                    target_bda,
                    target_is_shadow,
                });
            }
        }
        patches_per_heap.push(patches);
    }

    // Phase C: submit & wait on `gap_cmd` (if copies were emitted), then drain all live prior
    // submissions referencing any heap that has dirty patches. Zero locks held across waits.
    let mut drained_tickets: HashMap<usize, u64> = HashMap::new();
    let mut heap_skip_patches: Vec<bool> = vec![false; dirty_heaps.len()];

    if let Some(cmd) = gap_cmd {
        if gap_cmd_has_copies {
            match host.end_command_list(cmd) {
                Ok(()) => match submit_and_wait_gap_cmd(cmd, SHADOW_DESC_WAIT_TIMEOUT) {
                    Ok((reaper_key, gap_ticket)) => {
                        drained_tickets
                            .entry(reaper_key)
                            .and_modify(|v| *v = (*v).max(gap_ticket))
                            .or_insert(gap_ticket);
                    }
                    Err(GpuError::DeviceLost) => {
                        return SubmitHeapReconcileOutcome::DeviceLost;
                    }
                    Err(_) => {
                        // Fail safe: never patch any heap to `S_shadow` whose gap fill was not
                        // confirmed complete.
                        for (idx, used) in heap_used_gap_cmd.iter().enumerate() {
                            if *used {
                                heap_skip_patches[idx] = true;
                                heap_had_error[idx] = true;
                            }
                        }
                    }
                },
                Err(GpuError::DeviceLost) => {
                    host.destroy_command_list(cmd);
                    return SubmitHeapReconcileOutcome::DeviceLost;
                }
                Err(_) => {
                    host.destroy_command_list(cmd);
                    for (idx, used) in heap_used_gap_cmd.iter().enumerate() {
                        if *used {
                            heap_skip_patches[idx] = true;
                            heap_had_error[idx] = true;
                        }
                    }
                }
            }
        } else {
            let _ = host.end_command_list(cmd);
            host.destroy_command_list(cmd);
        }
    }

    let any_dirty_patches = patches_per_heap.iter().any(|p| !p.is_empty());
    if any_dirty_patches {
        for (heap_idx, (heap, patches)) in
            dirty_heaps.iter().zip(patches_per_heap.iter()).enumerate()
        {
            if patches.is_empty() || heap_skip_patches[heap_idx] {
                continue;
            }
            let live_tickets = snapshot_heap_submit_tickets(heap);
            for (reaper_key, reaper, ticket) in live_tickets {
                if drained_tickets
                    .get(&reaper_key)
                    .is_some_and(|&done| done >= ticket)
                {
                    prune_completed_heap_ticket(heap, reaper_key, ticket);
                    continue;
                }
                match reaper.wait_for_ticket_gpu(ticket, SHADOW_DESC_WAIT_TIMEOUT) {
                    Ok(()) => {
                        drained_tickets
                            .entry(reaper_key)
                            .and_modify(|v| *v = (*v).max(ticket))
                            .or_insert(ticket);
                        prune_completed_heap_ticket(heap, reaper_key, ticket);
                    }
                    Err(GpuError::DeviceLost) => {
                        return SubmitHeapReconcileOutcome::DeviceLost;
                    }
                    Err(_) => {
                        heap_skip_patches[heap_idx] = true;
                        heap_had_error[heap_idx] = true;
                        break;
                    }
                }
            }
        }
    }

    // Phase D: acquire the exclusive `heap_reconcile_gate` write guard only when at least one heap
    // has dirty descriptor patches to apply. Re-snapshot and drain any live tickets that arrived
    // on other queues after Phase C before mutating host descriptors so zero concurrent submits can
    // slip into the snapshot-to-patch window (`#1084`). Preserves `heap_reconcile_gate.write()` ->
    // `HEAP_SHADOW_TICKETS` (dropped immediately) -> `wait_for_ticket_gpu` -> `slots.write()` ->
    // `buffer_view_meta.write()` lock order.
    let has_applicable_patches = patches_per_heap
        .iter()
        .enumerate()
        .any(|(idx, p)| !p.is_empty() && !heap_skip_patches[idx]);
    let _reconcile_write_guard =
        has_applicable_patches.then(|| shadow_arena.write_reconcile_gate());
    if has_applicable_patches {
        for (heap_idx, (heap, patches)) in
            dirty_heaps.iter().zip(patches_per_heap.iter()).enumerate()
        {
            if patches.is_empty() || heap_skip_patches[heap_idx] {
                continue;
            }
            let live_tickets = snapshot_heap_submit_tickets(heap);
            for (reaper_key, reaper, ticket) in live_tickets {
                if drained_tickets
                    .get(&reaper_key)
                    .is_some_and(|&done| done >= ticket)
                {
                    prune_completed_heap_ticket(heap, reaper_key, ticket);
                    continue;
                }
                match reaper.wait_for_ticket_gpu(ticket, SHADOW_DESC_WAIT_TIMEOUT) {
                    Ok(()) => {
                        drained_tickets
                            .entry(reaper_key)
                            .and_modify(|v| *v = (*v).max(ticket))
                            .or_insert(ticket);
                        prune_completed_heap_ticket(heap, reaper_key, ticket);
                    }
                    Err(GpuError::DeviceLost) => {
                        return SubmitHeapReconcileOutcome::DeviceLost;
                    }
                    Err(_) => {
                        heap_skip_patches[heap_idx] = true;
                        heap_had_error[heap_idx] = true;
                        break;
                    }
                }
            }
        }
    }

    for (heap_idx, (heap, patches)) in dirty_heaps
        .iter()
        .zip(patches_per_heap.into_iter())
        .enumerate()
    {
        if heap_skip_patches[heap_idx] {
            continue;
        }
        if patches.is_empty() {
            if !heap_had_error[heap_idx] {
                if final_gen != 0 {
                    heap.set_reconciled_shadow_state(final_gen, initial_any_shadow_meta[heap_idx]);
                } else if !final_sa_has_any && !initial_any_shadow_meta[heap_idx] {
                    heap.set_reconciled_shadow_state(0, false);
                }
            }
            continue;
        }
        let Some(host_heap) = heap.host_heap_id() else {
            continue;
        };
        let _ordered = heap.order.all();
        let mut slots = heap.slots.write().unwrap_or_else(|p| p.into_inner());
        let mut meta_map = heap
            .buffer_view_meta
            .write()
            .unwrap_or_else(|p| p.into_inner());
        let mut bda_changes: Vec<(u32, CpuDescriptorSlot, CpuDescriptorSlot)> = Vec::new();
        for patch in patches {
            let Some(live_meta) = meta_map.get_mut(&patch.slot) else {
                heap_had_error[heap_idx] = true;
                continue;
            };
            if *live_meta != patch.expected_meta || live_meta.is_rtas || live_meta.size == 0 {
                heap_had_error[heap_idx] = true;
                continue;
            }
            // Re-verify live ownership immediately before mutating the host descriptor so a
            // concurrent CPU invalidation or eviction cannot expose stale/uninitialized `S_shadow`.
            let ownership_ok = if patch.target_is_shadow {
                live_meta
                    .slab_id
                    .and_then(|id| shadow_arena.get(id))
                    .is_some_and(|entry| {
                        live_meta
                            .slab_offset
                            .checked_add(live_meta.size)
                            .is_some_and(|end| {
                                end <= entry.total_bytes
                                    && entry.classify_range(live_meta.slab_offset, end)
                                        == RangeClassification::AllShadow
                                    && entry
                                        .resolve_range(live_meta.slab_offset, live_meta.size)
                                        .is_ok_and(|(bda, _, _)| bda == patch.target_bda)
                            })
                    })
            } else {
                match live_meta.slab_id.and_then(|id| shadow_arena.get(id)) {
                    None => true,
                    Some(entry) => match live_meta.slab_offset.checked_add(live_meta.size) {
                        None => true,
                        Some(end) if end > entry.total_bytes => true,
                        Some(end) => {
                            entry.classify_range(live_meta.slab_offset, end)
                                != RangeClassification::AllShadow
                                || entry
                                    .resolve_range(live_meta.slab_offset, live_meta.size)
                                    .is_err()
                        }
                    },
                }
            };
            if !ownership_ok {
                heap_had_error[heap_idx] = true;
                continue;
            }
            let Some(target_slot) = slots.get_mut(patch.slot as usize) else {
                heap_had_error[heap_idx] = true;
                continue;
            };
            let bv = BufferView {
                address: patch.target_bda,
                size: live_meta.size,
                stride: live_meta.stride,
                format: live_meta.format,
            };
            let desc = Descriptor::Buffer(bv);
            match host.write_descriptors(host_heap, patch.slot, &[desc]) {
                Ok(()) => {
                    host.descriptors_written(DescriptorRange::new(host_heap, patch.slot, 1));
                    let old_slot = *target_slot;
                    let new_slot = CpuDescriptorSlot::Shader(desc);
                    *target_slot = new_slot;
                    heap.mark_slot_written(patch.slot);
                    bda_changes.push((patch.slot, old_slot, new_slot));
                    live_meta.currently_shadow = patch.target_is_shadow;
                }
                Err(GpuError::DeviceLost) => {
                    let any_shadow_remaining = meta_map.values().any(|m| m.currently_shadow);
                    drop(meta_map);
                    for (slot, old_slot, new_slot) in bda_changes {
                        heap.track_buffer_bda_slot_change(slot, old_slot, new_slot);
                    }
                    drop(slots);
                    heap.set_shadow_patched_flag(any_shadow_remaining);
                    return SubmitHeapReconcileOutcome::DeviceLost;
                }
                Err(_) => {
                    heap_had_error[heap_idx] = true;
                }
            }
        }
        let any_shadow_remaining = meta_map.values().any(|m| m.currently_shadow);
        drop(meta_map);
        for (slot, old_slot, new_slot) in bda_changes {
            heap.track_buffer_bda_slot_change(slot, old_slot, new_slot);
        }
        drop(slots);
        if !heap_had_error[heap_idx] && final_gen != 0 {
            heap.set_reconciled_shadow_state(final_gen, any_shadow_remaining);
        } else if !heap_had_error[heap_idx] && !final_sa_has_any && !any_shadow_remaining {
            heap.set_reconciled_shadow_state(0, false);
        } else {
            heap.set_shadow_patched_flag(any_shadow_remaining);
        }
    }

    SubmitHeapReconcileOutcome::Ok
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
    /// submission/fence epoch (`#1066`). One walk runs at a time: a caller that finds one running
    /// waits for it, and walks itself only if that walk began before the caller's epoch.
    ///
    /// Lock-free `Relaxed` fast path when no shadow entries exist. Returns the number of written
    /// 4 KiB pages queued to be copied into their shadow.
    pub fn reconcile_coherent_cpu_writes(&self) -> u64 {
        if !self.core.query.has_shadows.load(Ordering::Relaxed) {
            return 0;
        }
        let cur_epoch = self.core.reconcile_epoch.load(Ordering::Acquire);
        let reconciled = || self.core.last_reconciled_epoch.load(Ordering::Acquire) >= cur_epoch;
        if reconciled() {
            return 0;
        }
        let _walk = self
            .core
            .reconcile_walk
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        // The walk waited for may have started after this caller's epoch: it then read every
        // write made before that epoch, and it has applied what it found.
        if reconciled() {
            return 0;
        }
        // This walk starts after every advance so far, so it serves them all.
        let covers = self.core.reconcile_epoch.load(Ordering::Acquire);
        let invalidated = self.reconcile_coherent_cpu_writes_force();
        self.core
            .last_reconciled_epoch
            .store(covers, Ordering::Release);
        invalidated
    }

    /// Unconditionally re-hash all tracked clamped guest-RAM sub-pages covering active `Shadow`
    /// ranges and queue ONLY each modified `[sub_start, sub_end)` slice to be copied into the
    /// shadow by the next pre-submit flush. Ownership does not change (`#1066`, `#1070`).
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
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::ShadowReconcile);
        let mut hashed_bytes = 0u64;
        let entries: Vec<Arc<ShadowArenaEntry>> = {
            let state = self
                .core
                .query
                .state
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            state.entries.values().cloned().collect()
        };
        let mut total_written_pages = 0u64;
        let diag = crate::rt_control::rt_diag_validate_env_enabled();
        let started = diag.then(std::time::Instant::now);
        let mut walk = crate::rt_control::shadow_late_pages::Walk::default();
        for entry in entries {
            let (tracked, far_cycle) = {
                let mut map = entry.ownership.lock().unwrap_or_else(|p| p.into_inner());
                if diag {
                    map.add_range_sizes(&mut walk.ranges);
                }
                map.snapshot_walk_subpages()
            };
            if tracked.is_empty() {
                continue;
            }
            walk.read_something = true;
            for &(sub_start, sub_end, _) in &tracked {
                hashed_bytes = hashed_bytes.saturating_add(sub_end.saturating_sub(sub_start));
            }
            let modified = modified_subpages(&self.core, entry.guest_base, &tracked);
            if modified.is_empty() && !diag {
                continue;
            }
            if diag {
                let map = entry.ownership.lock().unwrap_or_else(|p| p.into_inner());
                let (late, longest) = map.pages_past(&modified, NEAR_PAGES);
                walk.late_pages += late;
                walk.longest_range = walk.longest_range.max(longest);
                walk.far_cycle = walk.far_cycle.max(far_cycle);
            }
            let (pages, bytes) = self.keep_written(&entry, &modified);
            total_written_pages += pages;
            walk.recopied_pages += pages;
            walk.recopied_bytes += bytes;
        }
        crate::frame_cost::add_shadow_bytes_hashed(hashed_bytes);
        walk.read_bytes = hashed_bytes;
        if let Some(started) = started.filter(|_| walk.read_something) {
            walk.took = started.elapsed();
            crate::rt_control::shadow_late_pages::note_walk(&walk);
        }
        self.core.note_written_pages(total_written_pages);
        total_written_pages
    }
}
