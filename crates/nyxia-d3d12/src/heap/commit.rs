//! Writing what a descriptor scan resolved to the host and to the heap's CPU mirror.
//!
//! In three passes: choose the slots that still need writing, hand them to the host in runs of
//! neighbours, then record the accepted ones. Each pass locks the heap's side tables once, and
//! none of them holds the mirror or a side table across a host call. The caller holds the slots in
//! the heap's `order` throughout, which is what keeps two commits of one slot apart.

use std::time::{Duration, Instant};

use gantry_host_api::descriptor::{Descriptor, DescriptorRange};
use gantry_host_api::{DescriptorHeapId, HostGpu, TextureViewId};

use crate::frame_cost::DescriptorMirrorCost;

use super::registry::{ClearedTokenCandidate, ResolvedMirrorEntry};
use super::storage::{
    BufferViewMeta, CpuDescriptorSlot, HeapEntry, SlotMap, UavTextureSubresource,
    apply_buffer_bda_slot_change, apply_texture_view_slot_change, slot_buffer_bda,
    slot_texture_view_id,
};

/// What a commit did.
pub(super) struct Committed {
    /// Slots whose new descriptor the host accepted.
    pub(super) mirrored: u64,
    /// Slots the host was given a null descriptor for.
    pub(super) cleared: u64,
    /// Whether every slot now is what the scan read and the host accepted every write.
    pub(super) undisturbed: bool,
}

/// Reusable scratch buffers for [`record`] carried inside [`HostWriteScratch`].
#[derive(Default)]
struct RecordScratch {
    tex_changes: Vec<(u32, Option<TextureViewId>, Option<TextureViewId>)>,
    bda_changes: Vec<(u32, Option<u64>, Option<u64>)>,
    uav_remove_slots: Vec<u32>,
    buf_remove_slots: Vec<u32>,
}

/// Reusable scratch buffers carried across pieces in [`Target::commit_all`].
#[derive(Default)]
struct HostWriteScratch {
    run: Vec<Descriptor>,
    run_descs: Vec<Descriptor>,
    run_spans: Vec<(u32, usize, usize)>,
    split_stack: Vec<(usize, usize)>,
    refused: Vec<u32>,
    record: RecordScratch,
}

/// The host side of one commit.
struct HostWrites<'a> {
    host: &'a dyn HostGpu,
    heap: DescriptorHeapId,
    timing: bool,
    cost: &'a mut DescriptorMirrorCost,
    run: &'a mut Vec<Descriptor>,
    run_descs: &'a mut Vec<Descriptor>,
    run_spans: &'a mut Vec<(u32, usize, usize)>,
    split_stack: &'a mut Vec<(usize, usize)>,
}

impl HostWrites<'_> {
    fn write_slice(
        host: &dyn HostGpu,
        heap: DescriptorHeapId,
        timing: bool,
        cost: &mut DescriptorMirrorCost,
        first: u32,
        descriptors: &[Descriptor],
    ) -> bool {
        let started = timing.then(Instant::now);
        let accepted = host.write_descriptors(heap, first, descriptors).is_ok();
        if accepted {
            let count = descriptors.len() as u32;
            host.descriptors_written(DescriptorRange::new(heap, first, count));
        }
        cost.host += started.map_or(Duration::ZERO, |at| at.elapsed());
        cost.host_writes += 1;
        accepted
    }

    /// Write a contiguous run `items[start..end]` that already failed as a whole by iteratively
    /// halving (`mid = len / 2`). Processing left halves before right halves preserves exact
    /// left-to-right write order, in-order compaction into `items[kept..]`, and ascending
    /// refused-slot order. Accepted sub-runs keep batched `descriptors_written` notifications;
    /// only failing singletons are recorded in `refused`.
    #[allow(clippy::too_many_arguments)]
    fn write_contiguous_split<T: Copy>(
        &mut self,
        items: &mut [T],
        start: usize,
        end: usize,
        kept: &mut usize,
        slot: &impl Fn(&T) -> u32,
        descriptor: &impl Fn(&T) -> Descriptor,
        mut refused: Option<&mut Vec<u32>>,
    ) {
        self.split_stack.clear();
        let mid = start + (end - start) / 2;
        if end > mid {
            self.split_stack.push((mid, end));
        }
        if mid > start {
            self.split_stack.push((start, mid));
        }
        while let Some((lo, hi)) = self.split_stack.pop() {
            let len = hi - lo;
            let first = slot(&items[lo]);
            self.run.clear();
            for item in &items[lo..hi] {
                self.run.push(descriptor(item));
            }
            if Self::write_slice(
                self.host,
                self.heap,
                self.timing,
                self.cost,
                first,
                self.run,
            ) {
                items.copy_within(lo..hi, *kept);
                *kept += len;
            } else if len == 1 {
                if let Some(ref mut out) = refused {
                    out.push(first);
                }
            } else {
                let m = lo + len / 2;
                self.split_stack.push((m, hi));
                self.split_stack.push((lo, m));
            }
        }
    }

    /// Write `items` in runs of neighbouring slots and keep, in order, the ones the host
    /// accepted. All contiguous runs for the piece are offered together via a single
    /// [`HostGpu::write_descriptor_runs`] call so hosts can amortise locking and timeline polling.
    /// Single-run pieces call [`HostGpu::write_descriptors`] directly. If a batch or run is
    /// refused, falls back to the per-run loop with binary splitting so valid sub-runs stay
    /// batched and a stale token (a destroyed texture, say) does not abort its neighbours. Returns
    /// `(all_accepted, kept_len)` where `items[..kept_len]` holds the accepted entries in order;
    /// failing singletons are written to `refused` when provided.
    fn write_runs<T: Copy>(
        &mut self,
        items: &mut [T],
        slot: impl Fn(&T) -> u32,
        descriptor: impl Fn(&T) -> Descriptor,
        mut refused: Option<&mut Vec<u32>>,
    ) -> (bool, usize) {
        if let Some(ref mut out) = refused {
            out.clear();
        }
        if items.is_empty() {
            return (true, 0);
        }
        self.run_descs.clear();
        self.run_spans.clear();
        let mut next = 0;
        while next < items.len() {
            let start = next;
            let first = slot(&items[start]);
            let desc_start = self.run_descs.len();
            self.run_descs.push(descriptor(&items[start]));
            next += 1;
            while next < items.len()
                && first.checked_add((next - start) as u32) == Some(slot(&items[next]))
            {
                self.run_descs.push(descriptor(&items[next]));
                next += 1;
            }
            self.run_spans
                .push((first, desc_start, self.run_descs.len()));
        }
        if self.run_spans.len() == 1 {
            let first = self.run_spans[0].0;
            if Self::write_slice(
                self.host,
                self.heap,
                self.timing,
                self.cost,
                first,
                self.run_descs,
            ) {
                return (true, items.len());
            }
            if items.len() == 1 {
                if let Some(ref mut out) = refused {
                    out.push(first);
                }
                return (false, 0);
            }
            let total_len = items.len();
            let mut kept = 0;
            self.write_contiguous_split(
                items,
                0,
                total_len,
                &mut kept,
                &slot,
                &descriptor,
                refused.as_deref_mut(),
            );
            return (false, kept);
        }
        {
            const STACK_BATCH_RUNS: usize = 32;
            let mut stack_runs: [(u32, &[Descriptor]); STACK_BATCH_RUNS] =
                [(0, &[]); STACK_BATCH_RUNS];
            let heap_runs: Vec<(u32, &[Descriptor])>;
            let batch_runs: &[(u32, &[Descriptor])] = if self.run_spans.len() <= STACK_BATCH_RUNS {
                for (dst, &(first, desc_start, desc_end)) in
                    stack_runs.iter_mut().zip(self.run_spans.iter())
                {
                    *dst = (first, &self.run_descs[desc_start..desc_end]);
                }
                &stack_runs[..self.run_spans.len()]
            } else {
                heap_runs = self
                    .run_spans
                    .iter()
                    .map(|&(first, desc_start, desc_end)| {
                        (first, &self.run_descs[desc_start..desc_end])
                    })
                    .collect();
                &heap_runs
            };
            let started = self.timing.then(Instant::now);
            let accepted = self
                .host
                .write_descriptor_runs(self.heap, batch_runs)
                .is_ok();
            if accepted {
                for &(first, desc_start, desc_end) in &*self.run_spans {
                    let count = (desc_end - desc_start) as u32;
                    self.host
                        .descriptors_written(DescriptorRange::new(self.heap, first, count));
                }
            }
            self.cost.host += started.map_or(Duration::ZERO, |at| at.elapsed());
            self.cost.host_writes += 1;
            if accepted {
                return (true, items.len());
            }
        }
        let mut all_accepted = true;
        let (mut next, mut kept) = (0, 0);
        for span_idx in 0..self.run_spans.len() {
            let (first, desc_start, desc_end) = self.run_spans[span_idx];
            let len = desc_end - desc_start;
            let start = next;
            let end = start + len;
            next = end;
            if Self::write_slice(
                self.host,
                self.heap,
                self.timing,
                self.cost,
                first,
                &self.run_descs[desc_start..desc_end],
            ) {
                items.copy_within(start..end, kept);
                kept += len;
                continue;
            }
            all_accepted = false;
            if len == 1 {
                if let Some(ref mut out) = refused {
                    out.push(first);
                }
                continue;
            }
            self.write_contiguous_split(
                items,
                start,
                end,
                &mut kept,
                &slot,
                &descriptor,
                refused.as_deref_mut(),
            );
        }
        (all_accepted, kept)
    }
}

/// Zero-allocation in-place compaction for `Copy` slices, returning the kept prefix length.
#[inline]
fn retain_in_place<T: Copy>(items: &mut [T], mut keep: impl FnMut(&T) -> bool) -> usize {
    let mut kept = 0;
    for i in 0..items.len() {
        if keep(&items[i]) {
            if kept != i {
                items[kept] = items[i];
            }
            kept += 1;
        }
    }
    kept
}

/// Returns whether an existing slot's [`BufferViewMeta`] matches the metadata decoded from an
/// Xbox token.
///
/// Mutable `currently_shadow` state is ignored (matching token deduplication), and an inline
/// buffer `view_token` (`token_meta.slab_id == None`) matches a richer `Create*View` entry when
/// every encoded field agrees.
pub(super) fn buffer_view_meta_matches_token(
    existing: Option<BufferViewMeta>,
    token_meta: Option<BufferViewMeta>,
) -> bool {
    match (existing, token_meta) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.size == b.size
                && a.stride == b.stride
                && a.format == b.format
                && a.is_uav == b.is_uav
                && a.is_rtas == b.is_rtas
                && a.guest_va == b.guest_va
                && a.guest_host_bda == b.guest_host_bda
                && (b.slab_id.is_none()
                    || (a.slab_id == b.slab_id && a.slab_offset == b.slab_offset))
        }
        _ => false,
    }
}

/// Filter `resolved` and `cleared` for heaps without `last_synced` (e.g. non-shader-visible
/// staging heaps), dropping entries whose CPU mirror, UAV subresource metadata, and buffer-view
/// metadata already match the decoded token or null clear state.
pub(super) fn retain_untracked_changes(
    slots: &[CpuDescriptorSlot],
    uavs: &SlotMap<UavTextureSubresource>,
    buffers: &SlotMap<BufferViewMeta>,
    null: Descriptor,
    resolved: &mut Vec<ResolvedMirrorEntry>,
    cleared: &mut Vec<ClearedTokenCandidate>,
) {
    let (kept_resolved, kept_cleared) =
        retain_untracked_changes_slices(slots, uavs, buffers, null, resolved, cleared);
    resolved.truncate(kept_resolved);
    cleared.truncate(kept_cleared);
}

fn retain_untracked_changes_slices(
    slots: &[CpuDescriptorSlot],
    uavs: &SlotMap<UavTextureSubresource>,
    buffers: &SlotMap<BufferViewMeta>,
    null: Descriptor,
    resolved: &mut [ResolvedMirrorEntry],
    cleared: &mut [ClearedTokenCandidate],
) -> (usize, usize) {
    let kept_resolved = retain_in_place(resolved, |item| {
        let same_descriptor = slots
            .get(item.slot as usize)
            .is_some_and(|current| *current == CpuDescriptorSlot::Shader(item.desc));
        let same_uav = uavs.get(&item.slot).copied() == item.uav_subresource;
        let same_buf =
            buffer_view_meta_matches_token(buffers.get(&item.slot).copied(), item.buffer_view_meta);
        !(same_descriptor && same_uav && same_buf)
    });
    let kept_cleared = retain_in_place(cleared, |item| {
        !slot_already_clear(slots, uavs, buffers, null, item.slot)
    });
    (kept_resolved, kept_cleared)
}

#[inline]
fn slot_already_clear(
    slots: &[CpuDescriptorSlot],
    uavs: &SlotMap<UavTextureSubresource>,
    buffers: &SlotMap<BufferViewMeta>,
    null: Descriptor,
    slot: u32,
) -> bool {
    slots.get(slot as usize).is_none_or(|current| {
        matches!(current, CpuDescriptorSlot::Empty)
            || (*current == CpuDescriptorSlot::Shader(null)
                && !uavs.contains_key(&slot)
                && !buffers.contains_key(&slot))
    })
}

/// Keep the slots that still need writing. Returns `(undisturbed, kept_resolved, kept_cleared)`
/// where `undisturbed` is `false` when another sync has brought a slot to something else than the
/// scan read. Mostly it brought it to the same: threads sync the tables they bind while a
/// submission scans the whole heap.
fn choose(
    entry: &HeapEntry,
    null: Descriptor,
    uses_last_synced: bool,
    resolved: &mut [ResolvedMirrorEntry],
    cleared: &mut [ClearedTokenCandidate],
) -> (bool, usize, usize) {
    if !uses_last_synced {
        let slots = entry.slots.read().unwrap_or_else(|p| p.into_inner());
        let uavs = entry
            .uav_subresources
            .read()
            .unwrap_or_else(|p| p.into_inner());
        let buffers = entry
            .buffer_view_meta
            .read()
            .unwrap_or_else(|p| p.into_inner());
        let (kept_resolved, kept_cleared) =
            retain_untracked_changes_slices(&slots, &uavs, &buffers, null, resolved, cleared);
        return (true, kept_resolved, kept_cleared);
    }
    let mut undisturbed = true;
    let word = |slot: u32| entry.last_synced.get(slot as usize).unwrap_or(0);
    let kept_resolved = retain_in_place(resolved, |item| {
        let now = word(item.slot);
        undisturbed &= now == item.prev_w1 || now == item.packed_w1;
        now == item.prev_w1
    });
    // Filter `cleared` by `last_synced` before taking any side-table read locks.
    let mut kept_cleared = retain_in_place(cleared, |item| {
        let now = word(item.slot);
        if now != item.prev_w1 {
            undisturbed &= now == item.judged_w1;
            return false;
        }
        true
    });
    if kept_cleared == 0 {
        return (undisturbed, kept_resolved, 0);
    }
    let slots = entry.slots.read().unwrap_or_else(|p| p.into_inner());
    let null_slot = CpuDescriptorSlot::Shader(null);
    let any_null_slot = cleared[..kept_cleared]
        .iter()
        .any(|item| slots.get(item.slot as usize) == Some(&null_slot));
    let uavs = any_null_slot.then(|| {
        entry
            .uav_subresources
            .read()
            .unwrap_or_else(|p| p.into_inner())
    });
    let buffers = any_null_slot.then(|| {
        entry
            .buffer_view_meta
            .read()
            .unwrap_or_else(|p| p.into_inner())
    });
    kept_cleared = retain_in_place(&mut cleared[..kept_cleared], |item| {
        let already_clear = slots.get(item.slot as usize).is_none_or(|current| {
            matches!(current, CpuDescriptorSlot::Empty)
                || (*current == null_slot
                    && !uavs.as_ref().is_some_and(|m| m.contains_key(&item.slot))
                    && !buffers.as_ref().is_some_and(|m| m.contains_key(&item.slot)))
        });
        if !already_clear {
            return true;
        }
        if item.prev_w1 != item.judged_w1 {
            entry.set_last_synced_word(item.slot, item.judged_w1);
        }
        false
    });
    (undisturbed, kept_resolved, kept_cleared)
}

/// Record the written slots in the CPU mirror and its side tables.
///
/// Only acquires exclusive write locks for side tables that actually gain, change, or lose entries
/// in this batch.
fn record(
    entry: &HeapEntry,
    null: Descriptor,
    uses_last_synced: bool,
    resolved: &[ResolvedMirrorEntry],
    cleared: &[ClearedTokenCandidate],
    scratch: &mut RecordScratch,
) {
    if resolved.is_empty() && cleared.is_empty() {
        return;
    }
    scratch.tex_changes.clear();
    scratch.bda_changes.clear();
    scratch.uav_remove_slots.clear();
    scratch.buf_remove_slots.clear();
    // Lock order: `slots` -> `texture_view_slots` -> `buffer_bda_slots` -> `uav_subresources` ->
    // `buffer_view_meta` -> `last_synced.set`.
    let mut slots = entry.slots.write().unwrap_or_else(|p| p.into_inner());
    // Under exclusive `slots.write()`, no other thread can mark a slot empty, so if every slot
    // is already marked written we can skip per-slot bitmap checks for the whole piece.
    let written_tracker = entry.written_slots().filter(|t| !t.all_written());
    let mut uav_inserts = false;
    let mut buf_meta_inserts = false;

    let mut apply_slot = |slot: u32, descriptor: Descriptor| -> Option<CpuDescriptorSlot> {
        let current = slots.get_mut(slot as usize)?;
        let old = *current;
        let new = CpuDescriptorSlot::Shader(descriptor);
        let (old_view, new_view) = (slot_texture_view_id(old), slot_texture_view_id(new));
        let (old_bda, new_bda) = (slot_buffer_bda(old), slot_buffer_bda(new));
        *current = new;
        if let Some(tracker) = written_tracker {
            tracker.mark_written_slot(slot);
        }
        if old_view != new_view {
            scratch.tex_changes.push((slot, old_view, new_view));
        }
        if old_bda != new_bda {
            scratch.bda_changes.push((slot, old_bda, new_bda));
        }
        Some(old)
    };

    for item in resolved {
        let Some(old) = apply_slot(item.slot, item.desc) else {
            continue;
        };
        if item.uav_subresource.is_some() {
            uav_inserts = true;
        } else if slot_texture_view_id(old).is_some() {
            scratch.uav_remove_slots.push(item.slot);
        }
        if item.buffer_view_meta.is_some() {
            buf_meta_inserts = true;
        } else if matches!(old, CpuDescriptorSlot::Shader(Descriptor::Buffer(_))) {
            scratch.buf_remove_slots.push(item.slot);
        }
    }
    for item in cleared {
        let Some(old) = apply_slot(item.slot, null) else {
            continue;
        };
        // Invariant: side-table entries are paired with matching slot kinds under `SlotOrder`
        // (see `HeapEntry::set_uav_subresource` / `HeapEntry::set_buffer_view_meta`).
        if slot_texture_view_id(old).is_some() {
            scratch.uav_remove_slots.push(item.slot);
        } else if matches!(old, CpuDescriptorSlot::Shader(Descriptor::Buffer(_))) {
            scratch.buf_remove_slots.push(item.slot);
        }
    }

    if !scratch.tex_changes.is_empty() {
        let mut views = entry
            .texture_view_slots
            .write()
            .unwrap_or_else(|p| p.into_inner());
        for &(slot, old_view, new_view) in &scratch.tex_changes {
            apply_texture_view_slot_change(&mut views, slot, old_view, new_view);
        }
    }
    if !scratch.bda_changes.is_empty() {
        let mut buffer_bdas = entry
            .buffer_bda_slots
            .write()
            .unwrap_or_else(|p| p.into_inner());
        for &(slot, old_bda, new_bda) in &scratch.bda_changes {
            apply_buffer_bda_slot_change(&mut buffer_bdas, slot, old_bda, new_bda);
        }
    }

    // Because `SlotOrder` and `slots.write()` are held, no other writer can change these maps for
    // any slot in this batch between the read probe and the write lock.
    let uav_remove_start = if !scratch.uav_remove_slots.is_empty() {
        let uavs = entry
            .uav_subresources
            .read()
            .unwrap_or_else(|p| p.into_inner());
        if uavs.is_empty() {
            None
        } else {
            scratch
                .uav_remove_slots
                .iter()
                .position(|slot| uavs.contains_key(slot))
        }
    } else {
        None
    };
    if uav_inserts || uav_remove_start.is_some() {
        let mut uavs = entry
            .uav_subresources
            .write()
            .unwrap_or_else(|p| p.into_inner());
        if uav_inserts {
            for item in resolved {
                if let Some(subresource) = item.uav_subresource {
                    uavs.insert(item.slot, subresource);
                }
            }
        }
        if let Some(pos) = uav_remove_start {
            for &slot in &scratch.uav_remove_slots[pos..] {
                uavs.remove(&slot);
            }
        }
    }

    let buf_remove_start = if !scratch.buf_remove_slots.is_empty() {
        let buffers = entry
            .buffer_view_meta
            .read()
            .unwrap_or_else(|p| p.into_inner());
        if buffers.is_empty() {
            None
        } else {
            scratch
                .buf_remove_slots
                .iter()
                .position(|slot| buffers.contains_key(slot))
        }
    } else {
        None
    };
    if buf_meta_inserts || buf_remove_start.is_some() {
        let mut buffers = entry
            .buffer_view_meta
            .write()
            .unwrap_or_else(|p| p.into_inner());
        if buf_meta_inserts {
            for item in resolved {
                if let Some(meta) = item.buffer_view_meta {
                    buffers.insert(item.slot, meta);
                }
            }
            // The next shadow reconciliation has to look at the newly written slots.
            entry.clear_reconciled_shadow_gen_preserving_patched();
        }
        if let Some(pos) = buf_remove_start {
            for &slot in &scratch.buf_remove_slots[pos..] {
                buffers.remove(&slot);
            }
        }
    }

    // Store `last_synced` words last, after the mirror and every side table (`SyncedWords`).
    if uses_last_synced {
        for item in resolved {
            entry.set_last_synced_word(item.slot, item.packed_w1);
        }
        for item in cleared {
            entry.set_last_synced_word(item.slot, item.judged_w1);
        }
    }
}

/// Empty the slots whose new descriptor the host refused. The title replaced what they held, so
/// the old descriptor must not stay readable: a shader that expects a texture would take the
/// address in an old buffer view for a texture index. Their last judged words are forgotten: the
/// next sync offers the new descriptor again, and also takes the old one if the title writes it
/// back. Returns how many slots it emptied.
fn empty_refused(
    writes: &mut HostWrites<'_>,
    entry: &HeapEntry,
    null: Descriptor,
    uses_last_synced: bool,
    refused: &mut Vec<u32>,
    record_scratch: &mut RecordScratch,
) -> u64 {
    if refused.is_empty() {
        return 0;
    }
    {
        let slots = entry.slots.read().unwrap_or_else(|p| p.into_inner());
        refused.retain(|&slot| {
            slots.get(slot as usize).is_some_and(|current| {
                !matches!(current, CpuDescriptorSlot::Empty)
                    && *current != CpuDescriptorSlot::Shader(null)
            })
        });
    }
    if refused.is_empty() {
        return 0;
    }
    let (_, kept) = writes.write_runs(refused, |&slot| slot, |_| null, None);
    refused.truncate(kept);
    let emptied: Vec<ClearedTokenCandidate> = refused
        .iter()
        .map(|&slot| {
            entry.tracking.note_stale(slot..slot.saturating_add(1));
            ClearedTokenCandidate {
                slot,
                prev_w1: 0,
                judged_w1: 0,
            }
        })
        .collect();
    record(entry, null, uses_last_synced, &[], &emptied, record_scratch);
    emptied.len() as u64
}

/// Slots a commit holds in `SlotOrder` at once.
///
/// Sized larger so multi-run pieces batch cleanly through [`HostGpu::write_descriptor_runs`]
/// (amortising host lock acquisition and timeline polling) while still bounding `SlotOrder`
/// hold time.
const PIECE_SLOTS: usize = 1024;

/// Where the slots of a sync go.
#[derive(Clone, Copy)]
pub(super) struct Target<'a> {
    pub(super) host: &'a dyn HostGpu,
    pub(super) host_heap: DescriptorHeapId,
    pub(super) entry: &'a HeapEntry,
    pub(super) null: Descriptor,
    pub(super) uses_last_synced: bool,
    pub(super) timing: bool,
}

impl Committed {
    const NOTHING: Self = Self {
        mirrored: 0,
        cleared: 0,
        undisturbed: true,
    };

    fn add(&mut self, other: &Self) {
        self.mirrored += other.mirrored;
        self.cleared += other.cleared;
        self.undisturbed &= other.undisturbed;
    }
}

impl Target<'_> {
    /// [`commit`], holding the slots in the heap's `order` in [`PIECE_SLOTS`]-slot pieces.
    ///
    /// `slots.write()` is heap-wide and `write_descriptor_runs` takes Gantry's heap write lock
    /// once per piece, so committing serially over mutable chunks with reused scratch buffers
    /// avoids copying entries between pieces and batches contiguous runs through a single host
    /// call per piece without `scan_pool` dispatch overhead or cross-thread lock bouncing while
    /// still releasing `SlotOrder` between pieces.
    pub(super) fn commit_all(
        self,
        mut resolved: Vec<ResolvedMirrorEntry>,
        mut cleared: Vec<ClearedTokenCandidate>,
        cost: &mut DescriptorMirrorCost,
    ) -> Committed {
        let mut scratch = HostWriteScratch::default();
        if resolved.len() + cleared.len() <= PIECE_SLOTS {
            return self.commit_piece(&mut resolved, &mut cleared, &mut scratch, cost);
        }
        let mut all = Committed::NOTHING;
        for chunk in resolved.chunks_mut(PIECE_SLOTS) {
            all.add(&self.commit_piece(chunk, &mut [], &mut scratch, cost));
        }
        for chunk in cleared.chunks_mut(PIECE_SLOTS) {
            all.add(&self.commit_piece(&mut [], chunk, &mut scratch, cost));
        }
        all
    }

    fn commit_piece(
        self,
        resolved: &mut [ResolvedMirrorEntry],
        cleared: &mut [ClearedTokenCandidate],
        scratch: &mut HostWriteScratch,
        cost: &mut DescriptorMirrorCost,
    ) -> Committed {
        let clock = || self.timing.then(Instant::now);
        let spent = |start: Option<Instant>| start.map_or(Duration::ZERO, |at| at.elapsed());
        let locking = clock();
        let resolved_slots = resolved.iter().map(|item| item.slot);
        let cleared_slots = cleared.iter().map(|item| item.slot);
        let _ordered = self.entry.order.some(resolved_slots.chain(cleared_slots));
        cost.lock += spent(locking);
        let committing = clock();
        let done = commit_with_scratch(
            self.host,
            self.host_heap,
            self.entry,
            self.null,
            self.uses_last_synced,
            resolved,
            cleared,
            self.timing,
            scratch,
            cost,
        )
        .0;
        cost.commit += spent(committing);
        done
    }
}

/// Write `resolved` descriptors and a `null` one for each of `cleared` to the host, and record
/// what it accepted. The caller holds all their slots in the heap's `order`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn commit(
    host: &dyn HostGpu,
    host_heap: DescriptorHeapId,
    entry: &HeapEntry,
    null: Descriptor,
    uses_last_synced: bool,
    resolved: &mut Vec<ResolvedMirrorEntry>,
    cleared: &mut Vec<ClearedTokenCandidate>,
    timing: bool,
    cost: &mut DescriptorMirrorCost,
) -> Committed {
    let (committed, resolved_len, cleared_len) = commit_with_scratch(
        host,
        host_heap,
        entry,
        null,
        uses_last_synced,
        resolved,
        cleared,
        timing,
        &mut HostWriteScratch::default(),
        cost,
    );
    resolved.truncate(resolved_len);
    cleared.truncate(cleared_len);
    committed
}

#[allow(clippy::too_many_arguments)]
fn commit_with_scratch(
    host: &dyn HostGpu,
    host_heap: DescriptorHeapId,
    entry: &HeapEntry,
    null: Descriptor,
    uses_last_synced: bool,
    resolved: &mut [ResolvedMirrorEntry],
    cleared: &mut [ClearedTokenCandidate],
    timing: bool,
    scratch: &mut HostWriteScratch,
    cost: &mut DescriptorMirrorCost,
) -> (Committed, usize, usize) {
    let (mut undisturbed, resolved_len, cleared_len) =
        choose(entry, null, uses_last_synced, resolved, cleared);
    let resolved = &mut resolved[..resolved_len];
    let cleared = &mut cleared[..cleared_len];
    let mut writes = HostWrites {
        host,
        heap: host_heap,
        timing,
        cost,
        run: &mut scratch.run,
        run_descs: &mut scratch.run_descs,
        run_spans: &mut scratch.run_spans,
        split_stack: &mut scratch.split_stack,
    };
    let (resolved_ok, resolved_kept) = writes.write_runs(
        resolved,
        |item| item.slot,
        |item| item.desc,
        Some(&mut scratch.refused),
    );
    undisturbed &= resolved_ok;
    let resolved = &resolved[..resolved_kept];
    let (cleared_ok, cleared_kept) = writes.write_runs(cleared, |item| item.slot, |_| null, None);
    undisturbed &= cleared_ok;
    let cleared = &cleared[..cleared_kept];
    record(
        entry,
        null,
        uses_last_synced,
        resolved,
        cleared,
        &mut scratch.record,
    );
    let emptied = empty_refused(
        &mut writes,
        entry,
        null,
        uses_last_synced,
        &mut scratch.refused,
        &mut scratch.record,
    );
    (
        Committed {
            mirrored: resolved.len() as u64,
            cleared: cleared.len() as u64 + emptied,
            undisturbed,
        },
        resolved_kept,
        cleared_kept,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::descriptor::{BufferView, DescriptorHeapDesc, DescriptorKind};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{BufferDesc, BufferUsage};

    #[test]
    fn a_refused_descriptor_costs_only_its_own_slot() {
        let host = MockHost::new();
        let heap = host
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                8,
            ))
            .expect("heap");
        let buffer = host
            .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT))
            .expect("buffer");
        let address = host.buffer_address(buffer).expect("address");
        let good = Descriptor::Buffer(BufferView::raw(address, 16));
        // A raw view has to start on a multiple of four.
        let bad = Descriptor::Buffer(BufferView::raw(address + 2, 16));
        let mut items = vec![(0u32, good), (1, bad), (2, good), (4, good)];
        let mut cost = DescriptorMirrorCost::default();
        let mut scratch = HostWriteScratch::default();
        let mut writes = HostWrites {
            host: &host,
            heap,
            timing: false,
            cost: &mut cost,
            run: &mut scratch.run,
            run_descs: &mut scratch.run_descs,
            run_spans: &mut scratch.run_spans,
            split_stack: &mut scratch.split_stack,
        };
        let (accepted, kept_len) = writes.write_runs(
            &mut items,
            |item| item.0,
            |item| item.1,
            Some(&mut scratch.refused),
        );
        items.truncate(kept_len);
        assert!(!accepted);
        assert_eq!(scratch.refused, [1]);
        let kept: Vec<u32> = items.iter().map(|item| item.0).collect();
        assert_eq!(kept, [0, 2, 4]);
        // Batched attempt (1) fails, then per-run + binary-split fallback:
        // [0,1,2] fails, [0] ok, [1,2] fails, [1] fails, [2] ok, then [4] ok.
        assert_eq!(cost.host_writes, 7);
    }

    #[test]
    fn binary_split_refused_run_of_32_minimizes_writes_and_keeps_batches() {
        let host = MockHost::new();
        let heap = host
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                32,
            ))
            .expect("heap");
        let buffer = host
            .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT))
            .expect("buffer");
        let address = host.buffer_address(buffer).expect("address");
        let good = Descriptor::Buffer(BufferView::raw(address, 16));
        let bad = Descriptor::Buffer(BufferView::raw(address + 2, 16));

        for bad_slot in [0u32, 13, 31] {
            let mut items: Vec<(u32, Descriptor)> = (0u32..32)
                .map(|s| (s, if s == bad_slot { bad } else { good }))
                .collect();
            let mut cost = DescriptorMirrorCost::default();
            let mut scratch = HostWriteScratch::default();
            let mut writes = HostWrites {
                host: &host,
                heap,
                timing: false,
                cost: &mut cost,
                run: &mut scratch.run,
                run_descs: &mut scratch.run_descs,
                run_spans: &mut scratch.run_spans,
                split_stack: &mut scratch.split_stack,
            };
            let (accepted, kept_len) = writes.write_runs(
                &mut items,
                |item| item.0,
                |item| item.1,
                Some(&mut scratch.refused),
            );
            items.truncate(kept_len);
            assert!(!accepted);
            assert_eq!(scratch.refused, [bad_slot]);
            let expected: Vec<u32> = (0u32..32).filter(|&s| s != bad_slot).collect();
            let kept: Vec<u32> = items.iter().map(|item| item.0).collect();
            assert_eq!(kept, expected);
            // Depth 0 (32) + 5 binary-split levels (2 calls each) = 11 (vs 33 per-slot).
            assert_eq!(cost.host_writes, 11, "bad_slot={bad_slot}");
        }

        // Two bad slots in the same 32-slot run still recover the exact accepted & refused sets.
        let mut items: Vec<(u32, Descriptor)> = (0u32..32)
            .map(|s| (s, if s == 5 || s == 20 { bad } else { good }))
            .collect();
        let mut cost = DescriptorMirrorCost::default();
        let mut scratch = HostWriteScratch::default();
        let mut writes = HostWrites {
            host: &host,
            heap,
            timing: false,
            cost: &mut cost,
            run: &mut scratch.run,
            run_descs: &mut scratch.run_descs,
            run_spans: &mut scratch.run_spans,
            split_stack: &mut scratch.split_stack,
        };
        let (accepted, kept_len) = writes.write_runs(
            &mut items,
            |item| item.0,
            |item| item.1,
            Some(&mut scratch.refused),
        );
        items.truncate(kept_len);
        assert!(!accepted);
        assert_eq!(scratch.refused, [5, 20]);
        let expected: Vec<u32> = (0u32..32).filter(|&s| s != 5 && s != 20).collect();
        assert_eq!(
            items.iter().map(|item| item.0).collect::<Vec<_>>(),
            expected
        );
        assert!(cost.host_writes < 33);

        // Single-slot refused run makes exactly 1 host call.
        let mut single = vec![(7u32, bad)];
        let mut cost = DescriptorMirrorCost::default();
        let mut writes = HostWrites {
            host: &host,
            heap,
            timing: false,
            cost: &mut cost,
            run: &mut scratch.run,
            run_descs: &mut scratch.run_descs,
            run_spans: &mut scratch.run_spans,
            split_stack: &mut scratch.split_stack,
        };
        let (accepted, kept_len) = writes.write_runs(
            &mut single,
            |item| item.0,
            |item| item.1,
            Some(&mut scratch.refused),
        );
        single.truncate(kept_len);
        assert!(!accepted);
        assert_eq!(scratch.refused, [7]);
        assert!(single.is_empty());
        assert_eq!(cost.host_writes, 1);
    }

    fn make_test_heap(
        host: &std::sync::Arc<dyn HostGpu>,
        count: u32,
    ) -> (std::sync::Arc<HeapEntry>, DescriptorHeapId) {
        use crate::host_handle::OwnedDescriptorHeap;
        use crate::types::{
            D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        };
        let mut desc = DescriptorHeapDesc::new(DescriptorKind::ShaderResourceView, count);
        desc.shader_visible = true;
        let host_heap = host.create_descriptor_heap(&desc).expect("heap");
        let (storage, slots) =
            super::super::storage::try_alloc_descriptor_heap_storage(count).expect("storage");
        let entry = std::sync::Arc::new(HeapEntry {
            order: super::super::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: count,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: Some(std::sync::Arc::new(OwnedDescriptorHeap::new_detached(
                std::sync::Arc::clone(host),
                host_heap,
            ))),
            slots: std::sync::RwLock::new(slots),
            texture_view_slots: Default::default(),
            buffer_bda_slots: Default::default(),
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: std::sync::atomic::AtomicU64::new(0),
            last_synced: vec![0u64; count as usize].into(),
            cpu_backing: super::super::storage::HeapCpuBacking::Owned(
                super::super::storage::OwnedHeapBacking::Heap(storage),
            ),
            com_ptr: std::sync::atomic::AtomicUsize::new(0),
            tracking: Default::default(),
        });
        (entry, host_heap)
    }

    fn make_buf_meta(bda: u64, size: u64, is_uav: bool) -> BufferViewMeta {
        BufferViewMeta {
            slab_id: None,
            slab_offset: 0,
            size,
            stride: 0,
            format: None,
            is_uav,
            is_rtas: false,
            guest_va: bda,
            guest_host_bda: bda,
            currently_shadow: false,
        }
    }

    #[test]
    fn buffer_view_meta_matches_token_ignores_shadow_and_accepts_inline_slab_none() {
        let host = MockHost::new();
        let buf = host
            .create_buffer(&BufferDesc::new(
                256,
                BufferUsage {
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            ))
            .expect("buf");
        let bda = host.buffer_address(buf).expect("bda");
        let rich = BufferViewMeta {
            slab_id: Some(buf),
            slab_offset: 64,
            currently_shadow: true,
            ..make_buf_meta(bda, 128, true)
        };
        let inline_tok = make_buf_meta(bda, 128, true);
        let table_tok = BufferViewMeta {
            slab_id: Some(buf),
            slab_offset: 64,
            currently_shadow: false,
            ..make_buf_meta(bda, 128, true)
        };
        let wrong_uav = make_buf_meta(bda, 128, false);
        let wrong_off = BufferViewMeta {
            slab_id: Some(buf),
            slab_offset: 128,
            ..make_buf_meta(bda, 128, true)
        };

        assert!(buffer_view_meta_matches_token(None, None));
        assert!(buffer_view_meta_matches_token(Some(rich), Some(inline_tok)));
        assert!(buffer_view_meta_matches_token(Some(rich), Some(table_tok)));
        assert!(!buffer_view_meta_matches_token(Some(rich), Some(wrong_uav)));
        assert!(!buffer_view_meta_matches_token(Some(rich), Some(wrong_off)));
        assert!(!buffer_view_meta_matches_token(Some(rich), None));
        assert!(!buffer_view_meta_matches_token(None, Some(inline_tok)));
    }

    #[test]
    fn record_updates_only_touched_side_tables_and_handles_replacements() {
        use gantry_host_api::resource::{Format, TextureDesc, TextureUsage, TextureViewDesc};
        let host: std::sync::Arc<dyn HostGpu> = std::sync::Arc::new(MockHost::new());
        let (entry, _host_heap) = make_test_heap(&host, 8);
        let null = Descriptor::Buffer(BufferView::raw(0, 0));

        let buf = host
            .create_buffer(&BufferDesc::new(
                512,
                BufferUsage {
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            ))
            .expect("buf");
        let bda = host.buffer_address(buf).expect("bda");
        let buf_desc = Descriptor::Buffer(BufferView::raw(bda, 128));
        let buf_meta = make_buf_meta(bda, 128, true);

        let tex = host
            .create_texture(&TextureDesc::texture_2d(
                4,
                4,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    unordered_access: true,
                    ..TextureUsage::NONE
                },
            ))
            .expect("tex");
        let tex_view = host
            .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
            .expect("view");
        let tex_desc = Descriptor::StorageTexture(tex_view);
        let uav_sub = UavTextureSubresource {
            base_mip: 0,
            base_layer: 1,
            layer_count: 2,
        };

        let mut scratch = RecordScratch::default();
        // 1. Pure buffer run updates `buffer_bda_slots` + `buffer_view_meta` and clears shadow gen
        //    while preserving the patched MSB flag.
        entry.set_reconciled_shadow_state(42, true);
        record(
            &entry,
            null,
            true,
            &[ResolvedMirrorEntry {
                slot: 0,
                prev_w1: 0,
                packed_w1: 11,
                desc: buf_desc,
                uav_subresource: None,
                buffer_view_meta: Some(buf_meta),
            }],
            &[],
            &mut scratch,
        );
        assert_eq!(entry.last_reconciled_shadow_gen(), 0);
        assert!(entry.has_shadow_patched_slots());
        assert_eq!(
            entry
                .buffer_bda_slots
                .read()
                .unwrap()
                .get(&bda)
                .map(|s| s.iter().collect::<Vec<_>>()),
            Some(vec![0u32])
        );
        assert_eq!(entry.get_buffer_view_meta(0), Some(buf_meta));
        assert!(entry.texture_view_slots.read().unwrap().is_empty());
        assert!(entry.uav_subresources.read().unwrap().is_empty());
        assert_eq!(entry.last_synced.get(0), Some(11));

        // 2. Pure texture run updates `texture_view_slots` + `uav_subresources` without touching
        //    `buffer_bda_slots` or clearing `last_reconciled_shadow_gen`.
        entry.set_reconciled_shadow_state(77, false);
        record(
            &entry,
            null,
            true,
            &[ResolvedMirrorEntry {
                slot: 1,
                prev_w1: 0,
                packed_w1: 22,
                desc: tex_desc,
                uav_subresource: Some(uav_sub),
                buffer_view_meta: None,
            }],
            &[],
            &mut scratch,
        );
        assert_eq!(entry.last_reconciled_shadow_gen(), 77);
        assert!(!entry.has_shadow_patched_slots());
        assert_eq!(
            entry
                .texture_view_slots
                .read()
                .unwrap()
                .get(&tex_view)
                .map(|s| s.iter().collect::<Vec<_>>()),
            Some(vec![1u32])
        );
        assert_eq!(entry.get_uav_subresource(1), Some(uav_sub));
        assert_eq!(
            entry
                .buffer_bda_slots
                .read()
                .unwrap()
                .get(&bda)
                .map(|s| s.iter().collect::<Vec<_>>()),
            Some(vec![0u32])
        );
        assert_eq!(entry.get_buffer_view_meta(0), Some(buf_meta));

        // 3. Swap: replace buffer at slot 0 with texture, and texture at slot 1 with buffer.
        let buf_desc_2 = Descriptor::Buffer(BufferView::raw(bda + 128, 64));
        let buf_meta_2 = make_buf_meta(bda + 128, 64, false);
        record(
            &entry,
            null,
            true,
            &[
                ResolvedMirrorEntry {
                    slot: 0,
                    prev_w1: 11,
                    packed_w1: 33,
                    desc: tex_desc,
                    uav_subresource: None,
                    buffer_view_meta: None,
                },
                ResolvedMirrorEntry {
                    slot: 1,
                    prev_w1: 22,
                    packed_w1: 44,
                    desc: buf_desc_2,
                    uav_subresource: None,
                    buffer_view_meta: Some(buf_meta_2),
                },
            ],
            &[],
            &mut scratch,
        );
        assert_eq!(entry.get_buffer_view_meta(0), None);
        assert!(!entry.buffer_bda_slots.read().unwrap().contains_key(&bda));
        assert_eq!(
            entry
                .buffer_bda_slots
                .read()
                .unwrap()
                .get(&(bda + 128))
                .map(|s| s.iter().collect::<Vec<_>>()),
            Some(vec![1u32])
        );
        assert_eq!(entry.get_buffer_view_meta(1), Some(buf_meta_2));
        assert_eq!(entry.get_uav_subresource(1), None);
        assert_eq!(
            entry
                .texture_view_slots
                .read()
                .unwrap()
                .get(&tex_view)
                .map(|s| s.iter().collect::<Vec<_>>()),
            Some(vec![0u32])
        );
        assert_eq!(entry.last_reconciled_shadow_gen(), 0);
        assert_eq!(entry.last_synced.get(0), Some(33));
        assert_eq!(entry.last_synced.get(1), Some(44));

        // 4. Clearing slot 1 removes `buffer_bda_slots` and `buffer_view_meta`.
        record(
            &entry,
            null,
            true,
            &[],
            &[ClearedTokenCandidate {
                slot: 1,
                prev_w1: 44,
                judged_w1: 0,
            }],
            &mut scratch,
        );
        assert!(entry.buffer_bda_slots.read().unwrap().is_empty());
        assert_eq!(entry.get_buffer_view_meta(1), None);
        assert_eq!(entry.last_synced.get(1), Some(0));
    }

    #[test]
    fn choose_defers_locks_and_filters_cleared_by_last_synced() {
        let host: std::sync::Arc<dyn HostGpu> = std::sync::Arc::new(MockHost::new());
        let (entry, _host_heap) = make_test_heap(&host, 4);
        let null = Descriptor::Buffer(BufferView::raw(0, 0));
        let buf = host
            .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT))
            .expect("buf");
        let bda = host.buffer_address(buf).expect("bda");
        let buf_desc = Descriptor::Buffer(BufferView::raw(bda, 64));

        // Slot 0: already synced to a different word matching `judged_w1` -> undisturbed = true.
        entry.set_last_synced_word(0, 77);
        // Slot 1: already synced to an unrelated word -> undisturbed = false.
        entry.set_last_synced_word(1, 88);
        // Slot 2: matches `prev_w1`, holds non-null buffer -> kept.
        entry.set_slot_tracked(2, CpuDescriptorSlot::Shader(buf_desc));
        entry.set_last_synced_word(2, 10);
        // Slot 3: matches `prev_w1`, already `Shader(null)` with buffer_view_meta -> kept.
        entry.set_slot_tracked(3, CpuDescriptorSlot::Shader(null));
        entry.set_buffer_view_meta(3, Some(make_buf_meta(bda, 64, false)));
        entry.set_last_synced_word(3, 20);

        // Case 1: all cleared filtered by `last_synced` (undisturbed case).
        let mut resolved = Vec::new();
        let mut cleared = vec![ClearedTokenCandidate {
            slot: 0,
            prev_w1: 1,
            judged_w1: 77,
        }];
        assert!(choose(&entry, null, true, &mut resolved, &mut cleared).0);
        assert_eq!(choose(&entry, null, true, &mut resolved, &mut cleared).2, 0);

        // Case 2: cleared filtered by `last_synced` (disturbed case).
        let mut cleared = vec![ClearedTokenCandidate {
            slot: 1,
            prev_w1: 2,
            judged_w1: 99,
        }];
        let (undisturbed, _, kept_cleared) =
            choose(&entry, null, true, &mut resolved, &mut cleared);
        assert!(!undisturbed);
        assert_eq!(kept_cleared, 0);

        // Case 3: slot 2 non-null and slot 3 null-with-meta both remain.
        let mut cleared = vec![
            ClearedTokenCandidate {
                slot: 2,
                prev_w1: 10,
                judged_w1: 0,
            },
            ClearedTokenCandidate {
                slot: 3,
                prev_w1: 20,
                judged_w1: 0,
            },
        ];
        let (undisturbed, _, kept_cleared) =
            choose(&entry, null, true, &mut resolved, &mut cleared);
        assert!(undisturbed);
        cleared.truncate(kept_cleared);
        assert_eq!(
            cleared.iter().map(|c| c.slot).collect::<Vec<_>>(),
            vec![2, 3]
        );

        // Removing slot 3's meta allows `choose` to drop it and advance `last_synced`.
        entry.set_buffer_view_meta(3, None);
        let (undisturbed, _, kept_cleared) =
            choose(&entry, null, true, &mut resolved, &mut cleared);
        assert!(undisturbed);
        cleared.truncate(kept_cleared);
        assert_eq!(cleared.iter().map(|c| c.slot).collect::<Vec<_>>(), vec![2]);
        assert_eq!(entry.last_synced.get(3), Some(0));
    }

    #[test]
    fn record_filters_removal_candidates_by_previous_slot_kind_and_reuses_scratch() {
        use gantry_host_api::resource::{Format, TextureDesc, TextureUsage, TextureViewDesc};
        let host: std::sync::Arc<dyn HostGpu> = std::sync::Arc::new(MockHost::new());
        let (entry, _host_heap) = make_test_heap(&host, 4);
        let null = Descriptor::Buffer(BufferView::raw(0, 0));

        let buf = host
            .create_buffer(&BufferDesc::new(
                256,
                BufferUsage {
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            ))
            .expect("buf");
        let bda = host.buffer_address(buf).expect("bda");
        let buf_desc = Descriptor::Buffer(BufferView::raw(bda, 64));
        let buf_meta = make_buf_meta(bda, 64, true);

        let tex = host
            .create_texture(&TextureDesc::texture_2d(
                4,
                4,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    unordered_access: true,
                    ..TextureUsage::NONE
                },
            ))
            .expect("tex");
        let tex_view = host
            .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
            .expect("view");
        let tex_desc = Descriptor::StorageTexture(tex_view);
        let uav_sub = UavTextureSubresource {
            base_mip: 0,
            base_layer: 0,
            layer_count: 1,
        };

        entry.set_slot_tracked(0, CpuDescriptorSlot::Shader(tex_desc));
        entry.set_uav_subresource(0, Some(uav_sub));
        entry.set_slot_tracked(1, CpuDescriptorSlot::Shader(buf_desc));
        entry.set_buffer_view_meta(1, Some(buf_meta));

        let mut scratch = RecordScratch::default();
        // Clearing slot 0 (texture) queues only `uav_remove_slots`; clearing slot 1 (buffer)
        // queues only `buf_remove_slots`; slot 2 (empty) queues neither.
        record(
            &entry,
            null,
            true,
            &[],
            &[
                ClearedTokenCandidate {
                    slot: 0,
                    prev_w1: 1,
                    judged_w1: 0,
                },
                ClearedTokenCandidate {
                    slot: 1,
                    prev_w1: 2,
                    judged_w1: 0,
                },
                ClearedTokenCandidate {
                    slot: 2,
                    prev_w1: 3,
                    judged_w1: 0,
                },
            ],
            &mut scratch,
        );
        assert_eq!(scratch.uav_remove_slots, vec![0]);
        assert_eq!(scratch.buf_remove_slots, vec![1]);
        assert_eq!(entry.get_uav_subresource(0), None);
        assert_eq!(entry.get_buffer_view_meta(1), None);

        let uav_cap = scratch.uav_remove_slots.capacity();
        let buf_cap = scratch.buf_remove_slots.capacity();
        // Second call with empty old slots clears candidate lists without reallocating.
        record(
            &entry,
            null,
            true,
            &[ResolvedMirrorEntry {
                slot: 3,
                prev_w1: 0,
                packed_w1: 42,
                desc: buf_desc,
                uav_subresource: None,
                buffer_view_meta: Some(buf_meta),
            }],
            &[],
            &mut scratch,
        );
        assert!(scratch.uav_remove_slots.is_empty());
        assert!(scratch.buf_remove_slots.is_empty());
        assert_eq!(scratch.uav_remove_slots.capacity(), uav_cap);
        assert_eq!(scratch.buf_remove_slots.capacity(), buf_cap);
        assert_eq!(entry.get_buffer_view_meta(3), Some(buf_meta));
    }

    #[test]
    fn commit_all_splits_large_batches_across_pieces_without_dropping_slots() {
        let host: std::sync::Arc<dyn HostGpu> = std::sync::Arc::new(MockHost::new());
        let total = (PIECE_SLOTS + 64) as u32;
        let (entry, host_heap) = make_test_heap(&host, total);
        let null = Descriptor::Buffer(BufferView::raw(0, 0));
        let buf = host
            .create_buffer(&BufferDesc::new(
                512,
                BufferUsage {
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            ))
            .expect("buf");
        let bda = host.buffer_address(buf).expect("bda");

        let resolved: Vec<ResolvedMirrorEntry> = (0..(PIECE_SLOTS + 32) as u32)
            .map(|slot| ResolvedMirrorEntry {
                slot,
                prev_w1: 0,
                packed_w1: u64::from(slot) + 100,
                desc: Descriptor::Buffer(BufferView::raw(bda, 16)),
                uav_subresource: None,
                buffer_view_meta: Some(make_buf_meta(bda, 16, false)),
            })
            .collect();
        let cleared: Vec<ClearedTokenCandidate> = ((PIECE_SLOTS + 32) as u32..total)
            .map(|slot| {
                entry.set_last_synced_word(slot, 999);
                ClearedTokenCandidate {
                    slot,
                    prev_w1: 999,
                    judged_w1: 0,
                }
            })
            .collect();
        // Seed cleared slots non-empty so `choose` retains them.
        for item in &cleared {
            entry.set_slot_tracked(
                item.slot,
                CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(bda, 16))),
            );
        }

        let target = Target {
            host: &*host,
            host_heap,
            entry: &entry,
            null,
            uses_last_synced: true,
            timing: false,
        };
        let mut cost = DescriptorMirrorCost::default();
        let committed = target.commit_all(resolved, cleared, &mut cost);
        assert!(committed.undisturbed);
        assert_eq!(committed.mirrored, (PIECE_SLOTS + 32) as u64);
        assert_eq!(committed.cleared, 32);
        assert_eq!(
            entry
                .buffer_bda_slots
                .read()
                .unwrap()
                .get(&bda)
                .map(super::super::storage::SlotSet::len),
            Some(PIECE_SLOTS + 32)
        );
        for slot in (PIECE_SLOTS + 32) as u32..total {
            assert_eq!(entry.last_synced.get(slot as usize), Some(0));
            assert_eq!(entry.get_buffer_view_meta(slot), None);
        }
    }

    #[test]
    fn commit_all_multi_piece_refused_slots_preserve_order_and_empties_old_entries() {
        let host: std::sync::Arc<dyn HostGpu> = std::sync::Arc::new(MockHost::new());
        let resolved_count = PIECE_SLOTS * 2 + 16;
        let cleared_count = 16usize;
        let total = (resolved_count + cleared_count) as u32;
        let (entry, host_heap) = make_test_heap(&host, total);
        let null = Descriptor::Buffer(BufferView::raw(0, 0));
        let buf = host
            .create_buffer(&BufferDesc::new(
                512,
                BufferUsage {
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            ))
            .expect("buf");
        let bda = host.buffer_address(buf).expect("bda");
        let good = Descriptor::Buffer(BufferView::raw(bda, 16));
        let bad = Descriptor::Buffer(BufferView::raw(bda + 2, 16));
        let bad_slots = [
            5u32,
            (PIECE_SLOTS + 17) as u32,
            (PIECE_SLOTS * 2 + 3) as u32,
        ];

        for &slot in &bad_slots {
            entry.set_slot_tracked(slot, CpuDescriptorSlot::Shader(good));
            entry.set_buffer_view_meta(slot, Some(make_buf_meta(bda, 16, false)));
            entry.set_last_synced_word(slot, 55);
        }
        let resolved: Vec<ResolvedMirrorEntry> = (0..resolved_count as u32)
            .map(|slot| {
                let is_bad = bad_slots.contains(&slot);
                ResolvedMirrorEntry {
                    slot,
                    prev_w1: if is_bad { 55 } else { 0 },
                    packed_w1: u64::from(slot) + 1000,
                    desc: if is_bad { bad } else { good },
                    uav_subresource: None,
                    buffer_view_meta: Some(make_buf_meta(bda, 16, false)),
                }
            })
            .collect();
        let cleared: Vec<ClearedTokenCandidate> = (resolved_count as u32..total)
            .map(|slot| {
                entry.set_slot_tracked(slot, CpuDescriptorSlot::Shader(good));
                entry.set_buffer_view_meta(slot, Some(make_buf_meta(bda, 16, false)));
                entry.set_last_synced_word(slot, 77);
                ClearedTokenCandidate {
                    slot,
                    prev_w1: 77,
                    judged_w1: 0,
                }
            })
            .collect();

        let target = Target {
            host: &*host,
            host_heap,
            entry: &entry,
            null,
            uses_last_synced: true,
            timing: false,
        };
        let mut cost = DescriptorMirrorCost::default();
        let committed = target.commit_all(resolved, cleared, &mut cost);
        assert!(!committed.undisturbed);
        assert_eq!(
            committed.mirrored,
            (resolved_count - bad_slots.len()) as u64
        );
        assert_eq!(committed.cleared, (cleared_count + bad_slots.len()) as u64);
        for slot in 0..resolved_count as u32 {
            if bad_slots.contains(&slot) {
                assert_eq!(entry.last_synced.get(slot as usize), Some(0));
                assert_eq!(entry.get_buffer_view_meta(slot), None);
                assert_eq!(
                    entry.slots.read().unwrap()[slot as usize],
                    CpuDescriptorSlot::Shader(null)
                );
            } else {
                assert_eq!(
                    entry.last_synced.get(slot as usize),
                    Some(u64::from(slot) + 1000)
                );
                assert!(entry.get_buffer_view_meta(slot).is_some());
            }
        }
        for slot in resolved_count as u32..total {
            assert_eq!(entry.last_synced.get(slot as usize), Some(0));
            assert_eq!(entry.get_buffer_view_meta(slot), None);
        }
    }

    /// Minimal spy host wrapping `MockHost` to verify `write_descriptor_runs` batching,
    /// `write_descriptors` fallback, and `descriptors_written` notifications.
    struct BatchSpyHost {
        inner: MockHost,
        fail_batch: bool,
        batch_calls: std::sync::Mutex<Vec<(DescriptorHeapId, Vec<(u32, usize)>)>>,
        single_calls: std::sync::Mutex<Vec<(DescriptorHeapId, u32, usize)>>,
        notified: std::sync::Mutex<Vec<DescriptorRange>>,
    }

    impl BatchSpyHost {
        fn new(fail_batch: bool) -> Self {
            Self {
                inner: MockHost::new(),
                fail_batch,
                batch_calls: std::sync::Mutex::new(Vec::new()),
                single_calls: std::sync::Mutex::new(Vec::new()),
                notified: std::sync::Mutex::new(Vec::new()),
            }
        }
    }

    impl HostGpu for BatchSpyHost {
        fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &gantry_host_api::device::Features {
            self.inner.features()
        }
        fn create_buffer(
            &self,
            desc: &BufferDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: gantry_host_api::BufferId) {
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(
            &self,
            buffer: gantry_host_api::BufferId,
        ) -> gantry_host_api::GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(
            &self,
            buffer: gantry_host_api::BufferId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: gantry_host_api::BufferId,
            offset: u64,
            size: u64,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(
            &self,
            desc: &gantry_host_api::resource::TextureDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: gantry_host_api::TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(
            &self,
            texture: gantry_host_api::TextureId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(
            &self,
            desc: &gantry_host_api::resource::TextureViewDesc,
        ) -> gantry_host_api::GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.inner.destroy_texture_view(view);
        }
        fn create_descriptor_heap(
            &self,
            desc: &DescriptorHeapDesc,
        ) -> gantry_host_api::GpuResult<DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(heap);
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first: u32,
            descriptors: &[Descriptor],
        ) -> gantry_host_api::GpuResult<()> {
            self.single_calls
                .lock()
                .unwrap()
                .push((heap, first, descriptors.len()));
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn write_descriptor_runs(
            &self,
            heap: DescriptorHeapId,
            runs: &[(u32, &[Descriptor])],
        ) -> gantry_host_api::GpuResult<()> {
            self.batch_calls.lock().unwrap().push((
                heap,
                runs.iter().map(|&(first, d)| (first, d.len())).collect(),
            ));
            if self.fail_batch {
                return Err(gantry_host_api::GpuError::InvalidArgument(
                    "synthetic batch refusal",
                ));
            }
            for &(first, descriptors) in runs {
                if !descriptors.is_empty() {
                    self.inner.write_descriptors(heap, first, descriptors)?;
                }
            }
            Ok(())
        }
        fn copy_descriptors(
            &self,
            copies: &[gantry_host_api::descriptor::DescriptorCopy],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.notified.lock().unwrap().push(range);
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, signature: gantry_host_api::RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: gantry_host_api::GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: gantry_host_api::ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(
            &self,
            kind: gantry_host_api::command::CommandListKind,
        ) -> gantry_host_api::GpuResult<gantry_host_api::CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: gantry_host_api::CommandListId) {
            self.inner.destroy_command_list(list);
        }
        fn begin_command_list(
            &self,
            list: gantry_host_api::CommandListId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.begin_command_list(list)
        }
        fn end_command_list(
            &self,
            list: gantry_host_api::CommandListId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(
            &self,
            list: gantry_host_api::CommandListId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.reset_command_list(list)
        }
        fn barriers(
            &self,
            list: gantry_host_api::CommandListId,
            barriers: &[gantry_host_api::command::Barrier],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::BufferCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::TextureCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_buffer_to_texture(list, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)
        }
        fn clear_render_target(
            &self,
            list: gantry_host_api::CommandListId,
            view: TextureViewId,
            color: [f32; 4],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.clear_render_target(list, view, color)
        }
        fn clear_depth_stencil(
            &self,
            list: gantry_host_api::CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.clear_depth_stencil(list, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            list: gantry_host_api::CommandListId,
            desc: &gantry_host_api::command::RenderPassDesc<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(
            &self,
            list: gantry_host_api::CommandListId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.end_render_pass(list)
        }
        fn set_viewports(
            &self,
            list: gantry_host_api::CommandListId,
            viewports: &[gantry_host_api::command::Viewport],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(
            &self,
            list: gantry_host_api::CommandListId,
            scissors: &[gantry_host_api::command::ScissorRect],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_scissors(list, scissors)
        }
        fn bind_graphics_pipeline(
            &self,
            list: gantry_host_api::CommandListId,
            pipeline: gantry_host_api::GraphicsPipelineId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, pipeline)
        }
        fn bind_compute_pipeline(
            &self,
            list: gantry_host_api::CommandListId,
            pipeline: gantry_host_api::ComputePipelineId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.bind_compute_pipeline(list, pipeline)
        }
        fn set_root_constants(
            &self,
            list: gantry_host_api::CommandListId,
            constants: gantry_host_api::command::RootConstants<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_root_constants(list, constants)
        }
        fn set_root_descriptor(
            &self,
            list: gantry_host_api::CommandListId,
            descriptor: gantry_host_api::command::RootDescriptor,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_root_descriptor(list, descriptor)
        }
        fn set_descriptor_table(
            &self,
            list: gantry_host_api::CommandListId,
            table: gantry_host_api::command::DescriptorTable<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_descriptor_table(list, table)
        }
        fn set_vertex_buffers(
            &self,
            list: gantry_host_api::CommandListId,
            first_slot: u32,
            views: &[gantry_host_api::command::VertexBufferView],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_vertex_buffers(list, first_slot, views)
        }
        fn set_index_buffer(
            &self,
            list: gantry_host_api::CommandListId,
            view: gantry_host_api::command::IndexBufferView,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_index_buffer(list, view)
        }
        fn draw(
            &self,
            list: gantry_host_api::CommandListId,
            args: gantry_host_api::command::DrawArgs,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.draw(list, args)
        }
        fn draw_indexed(
            &self,
            list: gantry_host_api::CommandListId,
            args: gantry_host_api::command::DrawIndexedArgs,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.draw_indexed(list, args)
        }
        fn dispatch(
            &self,
            list: gantry_host_api::CommandListId,
            args: gantry_host_api::command::DispatchArgs,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.dispatch(list, args)
        }
        fn create_fence(
            &self,
            initial_value: u64,
        ) -> gantry_host_api::GpuResult<gantry_host_api::FenceId> {
            self.inner.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: gantry_host_api::FenceId) {
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: gantry_host_api::FenceId) -> gantry_host_api::GpuResult<u64> {
            self.inner.fence_value(fence)
        }
        fn submit(
            &self,
            desc: &gantry_host_api::command::SubmitDesc<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_fence(
            &self,
            fence: gantry_host_api::FenceId,
            value: u64,
            timeout_ns: Option<u64>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn wait_idle(&self) -> gantry_host_api::GpuResult<()> {
            self.inner.wait_idle()
        }
        fn create_swapchain(
            &self,
            desc: &gantry_host_api::swapchain::SwapchainDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(
            &self,
            swapchain: gantry_host_api::SwapchainId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            timeout_ns: Option<u64>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            image: gantry_host_api::swapchain::AcquiredImage,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            width: u32,
            height: u32,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
    }

    #[test]
    fn write_runs_batches_multiple_contiguous_runs_into_one_call() {
        let host = BatchSpyHost::new(false);
        let heap = host
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                16,
            ))
            .expect("heap");
        let buffer = host
            .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT))
            .expect("buffer");
        let address = host.buffer_address(buffer).expect("address");
        let good = Descriptor::Buffer(BufferView::raw(address, 16));
        let mut items = vec![(0u32, good), (1, good), (5, good), (8, good), (9, good)];
        let mut cost = DescriptorMirrorCost::default();
        let mut scratch = HostWriteScratch::default();
        let mut writes = HostWrites {
            host: &host,
            heap,
            timing: false,
            cost: &mut cost,
            run: &mut scratch.run,
            run_descs: &mut scratch.run_descs,
            run_spans: &mut scratch.run_spans,
            split_stack: &mut scratch.split_stack,
        };
        let (accepted, kept_len) = writes.write_runs(
            &mut items,
            |item| item.0,
            |item| item.1,
            Some(&mut scratch.refused),
        );
        items.truncate(kept_len);
        assert!(accepted);
        assert!(scratch.refused.is_empty());
        assert_eq!(items.len(), 5);
        assert_eq!(cost.host_writes, 1);
        assert_eq!(
            *host.batch_calls.lock().unwrap(),
            vec![(heap, vec![(0, 2), (5, 1), (8, 2)])]
        );
        assert!(host.single_calls.lock().unwrap().is_empty());
        let notified: Vec<(u32, u32)> = host
            .notified
            .lock()
            .unwrap()
            .iter()
            .map(|r| {
                assert_eq!(r.heap, heap);
                (r.first, r.count)
            })
            .collect();
        assert_eq!(notified, vec![(0, 2), (5, 1), (8, 2)]);
    }

    #[test]
    fn write_runs_single_run_uses_write_descriptors_directly() {
        let host = BatchSpyHost::new(true);
        let heap = host
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                8,
            ))
            .expect("heap");
        let buffer = host
            .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT))
            .expect("buffer");
        let address = host.buffer_address(buffer).expect("address");
        let good = Descriptor::Buffer(BufferView::raw(address, 16));
        let mut items = vec![(2u32, good), (3, good), (4, good)];
        let mut cost = DescriptorMirrorCost::default();
        let mut scratch = HostWriteScratch::default();
        let mut writes = HostWrites {
            host: &host,
            heap,
            timing: false,
            cost: &mut cost,
            run: &mut scratch.run,
            run_descs: &mut scratch.run_descs,
            run_spans: &mut scratch.run_spans,
            split_stack: &mut scratch.split_stack,
        };
        let (accepted, kept_len) = writes.write_runs(
            &mut items,
            |item| item.0,
            |item| item.1,
            Some(&mut scratch.refused),
        );
        items.truncate(kept_len);
        assert!(accepted);
        assert!(scratch.refused.is_empty());
        assert_eq!(items.len(), 3);
        assert_eq!(cost.host_writes, 1);
        assert!(host.batch_calls.lock().unwrap().is_empty());
        assert_eq!(*host.single_calls.lock().unwrap(), vec![(heap, 2, 3)]);
        let notified: Vec<(u32, u32)> = host
            .notified
            .lock()
            .unwrap()
            .iter()
            .map(|r| {
                assert_eq!(r.heap, heap);
                (r.first, r.count)
            })
            .collect();
        assert_eq!(notified, vec![(2, 3)]);
    }

    #[test]
    fn write_runs_refused_batch_falls_back_to_per_run_and_binary_split() {
        let host = BatchSpyHost::new(true);
        let heap = host
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                16,
            ))
            .expect("heap");
        let buffer = host
            .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT))
            .expect("buffer");
        let address = host.buffer_address(buffer).expect("address");
        let good = Descriptor::Buffer(BufferView::raw(address, 16));
        let bad = Descriptor::Buffer(BufferView::raw(address + 2, 16));
        let mut items = vec![
            (0u32, good),
            (1, bad),
            (2, good),
            (5, bad),
            (8, good),
            (9, good),
            (10, bad),
            (11, good),
        ];
        let mut cost = DescriptorMirrorCost::default();
        let mut scratch = HostWriteScratch::default();
        let mut writes = HostWrites {
            host: &host,
            heap,
            timing: false,
            cost: &mut cost,
            run: &mut scratch.run,
            run_descs: &mut scratch.run_descs,
            run_spans: &mut scratch.run_spans,
            split_stack: &mut scratch.split_stack,
        };
        let (accepted, kept_len) = writes.write_runs(
            &mut items,
            |item| item.0,
            |item| item.1,
            Some(&mut scratch.refused),
        );
        items.truncate(kept_len);
        assert!(!accepted);
        assert_eq!(scratch.refused, [1, 5, 10]);
        let kept: Vec<u32> = items.iter().map(|item| item.0).collect();
        assert_eq!(kept, [0, 2, 8, 9, 11]);
        // One failed batch attempt covering all three runs.
        assert_eq!(
            *host.batch_calls.lock().unwrap(),
            vec![(heap, vec![(0, 3), (5, 1), (8, 4)])]
        );
        // Only accepted fallback runs/sub-runs notify descriptors_written.
        let notified: Vec<(u32, u32)> = host
            .notified
            .lock()
            .unwrap()
            .iter()
            .map(|r| {
                assert_eq!(r.heap, heap);
                (r.first, r.count)
            })
            .collect();
        assert_eq!(notified, vec![(0, 1), (2, 1), (8, 2), (11, 1)]);
        // 1 batch + [0,1,2](fail),[0](ok),[1,2](fail),[1](fail),[2](ok) + [5](fail)
        // + [8..11](fail),[8,9](ok),[10,11](fail),[10](fail),[11](ok) = 12.
        assert_eq!(cost.host_writes, 12);
    }
}
