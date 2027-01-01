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

/// Reusable scratch buffers carried across pieces in [`Target::commit_all`].
#[derive(Default)]
struct HostWriteScratch {
    run: Vec<Descriptor>,
    split_stack: Vec<(usize, usize)>,
    refused: Vec<u32>,
}

/// The host side of one commit.
struct HostWrites<'a> {
    host: &'a dyn HostGpu,
    heap: DescriptorHeapId,
    timing: bool,
    cost: &'a mut DescriptorMirrorCost,
    run: &'a mut Vec<Descriptor>,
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
    /// accepted. A refused run is binary-split so valid sub-runs stay batched and a stale token
    /// (a destroyed texture, say) does not abort its neighbours. Returns `true` when every slot
    /// was accepted; failing singletons are written to `refused` when provided.
    fn write_runs<T: Copy>(
        &mut self,
        items: &mut Vec<T>,
        slot: impl Fn(&T) -> u32,
        descriptor: impl Fn(&T) -> Descriptor,
        mut refused: Option<&mut Vec<u32>>,
    ) -> bool {
        if let Some(ref mut out) = refused {
            out.clear();
        }
        let mut all_accepted = true;
        let (mut next, mut kept) = (0, 0);
        while next < items.len() {
            let start = next;
            let first = slot(&items[start]);
            self.run.clear();
            self.run.push(descriptor(&items[start]));
            next += 1;
            while next < items.len()
                && first.checked_add((next - start) as u32) == Some(slot(&items[next]))
            {
                self.run.push(descriptor(&items[next]));
                next += 1;
            }
            if Self::write_slice(
                self.host,
                self.heap,
                self.timing,
                self.cost,
                first,
                self.run,
            ) {
                items.copy_within(start..next, kept);
                kept += next - start;
                continue;
            }
            all_accepted = false;
            if next - start == 1 {
                if let Some(ref mut out) = refused {
                    out.push(first);
                }
                continue;
            }
            self.write_contiguous_split(
                items,
                start,
                next,
                &mut kept,
                &slot,
                &descriptor,
                refused.as_deref_mut(),
            );
        }
        items.truncate(kept);
        all_accepted
    }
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
    resolved.retain(|item| {
        let same_descriptor = slots
            .get(item.slot as usize)
            .is_some_and(|current| *current == CpuDescriptorSlot::Shader(item.desc));
        let same_uav = uavs.get(&item.slot).copied() == item.uav_subresource;
        let same_buf =
            buffer_view_meta_matches_token(buffers.get(&item.slot).copied(), item.buffer_view_meta);
        !(same_descriptor && same_uav && same_buf)
    });
    cleared.retain(|item| !slot_already_clear(slots, uavs, buffers, null, item.slot));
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

/// Keep the slots that still need writing. Returns `false` when another sync has brought one of
/// them to something else than the scan read. Mostly it brought it to the same: threads sync the
/// tables they bind while a submission scans the whole heap.
fn choose(
    entry: &HeapEntry,
    null: Descriptor,
    uses_last_synced: bool,
    resolved: &mut Vec<ResolvedMirrorEntry>,
    cleared: &mut Vec<ClearedTokenCandidate>,
) -> bool {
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
        retain_untracked_changes(&slots, &uavs, &buffers, null, resolved, cleared);
        return true;
    }
    let mut undisturbed = true;
    let word = |slot: u32| entry.last_synced.get(slot as usize).unwrap_or(0);
    resolved.retain(|item| {
        let now = word(item.slot);
        undisturbed &= now == item.prev_w1 || now == item.packed_w1;
        now == item.prev_w1
    });
    if cleared.is_empty() {
        return undisturbed;
    }
    let slots = entry.slots.read().unwrap_or_else(|p| p.into_inner());
    let uavs = entry
        .uav_subresources
        .read()
        .unwrap_or_else(|p| p.into_inner());
    let buffers = entry
        .buffer_view_meta
        .read()
        .unwrap_or_else(|p| p.into_inner());
    cleared.retain(|item| {
        let now = word(item.slot);
        if now != item.prev_w1 {
            undisturbed &= now == item.judged_w1;
            return false;
        }
        if !slot_already_clear(&slots, &uavs, &buffers, null, item.slot) {
            return true;
        }
        if item.prev_w1 != item.judged_w1 {
            entry.set_last_synced_word(item.slot, item.judged_w1);
        }
        false
    });
    undisturbed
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
) {
    if resolved.is_empty() && cleared.is_empty() {
        return;
    }
    // Lock order: `slots` -> `texture_view_slots` -> `buffer_bda_slots` -> `uav_subresources` ->
    // `buffer_view_meta` -> `last_synced.set`.
    let mut slots = entry.slots.write().unwrap_or_else(|p| p.into_inner());
    // Under exclusive `slots.write()`, no other thread can mark a slot empty, so if every slot
    // is already marked written we can skip per-slot bitmap checks for the whole piece.
    let written_tracker = entry.written_slots().filter(|t| !t.all_written());
    let mut tex_changes: Vec<(u32, Option<TextureViewId>, Option<TextureViewId>)> = Vec::new();
    let mut bda_changes: Vec<(u32, Option<u64>, Option<u64>)> = Vec::new();
    let mut uav_inserts = false;
    let mut uav_maybe_removes = false;
    let mut buf_meta_inserts = false;
    let mut buf_meta_maybe_removes = false;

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
            tex_changes.push((slot, old_view, new_view));
        }
        if old_bda != new_bda {
            bda_changes.push((slot, old_bda, new_bda));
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
            uav_maybe_removes = true;
        }
        if item.buffer_view_meta.is_some() {
            buf_meta_inserts = true;
        } else if matches!(old, CpuDescriptorSlot::Shader(Descriptor::Buffer(_))) {
            buf_meta_maybe_removes = true;
        }
    }
    for item in cleared {
        let Some(old) = apply_slot(item.slot, null) else {
            continue;
        };
        if !matches!(old, CpuDescriptorSlot::Empty) {
            uav_maybe_removes = true;
            buf_meta_maybe_removes = true;
        }
    }

    if !tex_changes.is_empty() {
        let mut views = entry
            .texture_view_slots
            .write()
            .unwrap_or_else(|p| p.into_inner());
        for (slot, old_view, new_view) in tex_changes {
            apply_texture_view_slot_change(&mut views, slot, old_view, new_view);
        }
    }
    if !bda_changes.is_empty() {
        let mut buffer_bdas = entry
            .buffer_bda_slots
            .write()
            .unwrap_or_else(|p| p.into_inner());
        for (slot, old_bda, new_bda) in bda_changes {
            apply_buffer_bda_slot_change(&mut buffer_bdas, slot, old_bda, new_bda);
        }
    }

    // Because `SlotOrder` and `slots.write()` are held, no other writer can change these maps for
    // any slot in this batch between the read probe and the write lock.
    let needs_uav_write = uav_inserts
        || (uav_maybe_removes && {
            let uavs = entry
                .uav_subresources
                .read()
                .unwrap_or_else(|p| p.into_inner());
            !uavs.is_empty()
                && (resolved
                    .iter()
                    .any(|item| item.uav_subresource.is_none() && uavs.contains_key(&item.slot))
                    || cleared.iter().any(|item| uavs.contains_key(&item.slot)))
        });
    if needs_uav_write {
        let mut uavs = entry
            .uav_subresources
            .write()
            .unwrap_or_else(|p| p.into_inner());
        for item in resolved {
            match item.uav_subresource {
                Some(subresource) => {
                    uavs.insert(item.slot, subresource);
                }
                None if !uavs.is_empty() => {
                    uavs.remove(&item.slot);
                }
                None => {}
            }
        }
        if !uavs.is_empty() {
            for item in cleared {
                uavs.remove(&item.slot);
            }
        }
    }

    let needs_buf_meta_write = buf_meta_inserts
        || (buf_meta_maybe_removes && {
            let buffers = entry
                .buffer_view_meta
                .read()
                .unwrap_or_else(|p| p.into_inner());
            !buffers.is_empty()
                && (resolved.iter().any(|item| {
                    item.buffer_view_meta.is_none() && buffers.contains_key(&item.slot)
                }) || cleared.iter().any(|item| buffers.contains_key(&item.slot)))
        });
    if needs_buf_meta_write {
        let mut new_buffer_view = false;
        let mut buffers = entry
            .buffer_view_meta
            .write()
            .unwrap_or_else(|p| p.into_inner());
        for item in resolved {
            match item.buffer_view_meta {
                Some(meta) => {
                    buffers.insert(item.slot, meta);
                    new_buffer_view = true;
                }
                None if !buffers.is_empty() => {
                    buffers.remove(&item.slot);
                }
                None => {}
            }
        }
        if !buffers.is_empty() {
            for item in cleared {
                buffers.remove(&item.slot);
            }
        }
        if new_buffer_view {
            // The next shadow reconciliation has to look at the newly written slots.
            entry.clear_reconciled_shadow_gen_preserving_patched();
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
    writes.write_runs(refused, |&slot| slot, |_| null, None);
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
    record(entry, null, uses_last_synced, &[], &emptied);
    emptied.len() as u64
}

/// Slots a commit holds in `SlotOrder` at once.
const PIECE_SLOTS: usize = 256;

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
    /// At the pinned Gantry revision, `write_descriptors` serializes inside Gantry's heap write
    /// lock and `slots.write()` is heap-wide, so committing serially with a single pair of reused
    /// scratch buffers avoids `scan_pool` dispatch overhead, double `.to_vec()` copies, and
    /// cross-thread lock bouncing while still releasing `SlotOrder` between pieces.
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
        let mut piece_resolved = Vec::with_capacity(resolved.len().min(PIECE_SLOTS));
        let mut piece_cleared = Vec::with_capacity(cleared.len().min(PIECE_SLOTS));
        for chunk in resolved.chunks(PIECE_SLOTS) {
            piece_resolved.clear();
            piece_resolved.extend_from_slice(chunk);
            piece_cleared.clear();
            all.add(&self.commit_piece(
                &mut piece_resolved,
                &mut piece_cleared,
                &mut scratch,
                cost,
            ));
        }
        for chunk in cleared.chunks(PIECE_SLOTS) {
            piece_resolved.clear();
            piece_cleared.clear();
            piece_cleared.extend_from_slice(chunk);
            all.add(&self.commit_piece(
                &mut piece_resolved,
                &mut piece_cleared,
                &mut scratch,
                cost,
            ));
        }
        all
    }

    fn commit_piece(
        self,
        resolved: &mut Vec<ResolvedMirrorEntry>,
        cleared: &mut Vec<ClearedTokenCandidate>,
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
        );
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
    commit_with_scratch(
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
    )
}

#[allow(clippy::too_many_arguments)]
fn commit_with_scratch(
    host: &dyn HostGpu,
    host_heap: DescriptorHeapId,
    entry: &HeapEntry,
    null: Descriptor,
    uses_last_synced: bool,
    resolved: &mut Vec<ResolvedMirrorEntry>,
    cleared: &mut Vec<ClearedTokenCandidate>,
    timing: bool,
    scratch: &mut HostWriteScratch,
    cost: &mut DescriptorMirrorCost,
) -> Committed {
    let mut undisturbed = choose(entry, null, uses_last_synced, resolved, cleared);
    let mut writes = HostWrites {
        host,
        heap: host_heap,
        timing,
        cost,
        run: &mut scratch.run,
        split_stack: &mut scratch.split_stack,
    };
    undisturbed &= writes.write_runs(
        resolved,
        |item| item.slot,
        |item| item.desc,
        Some(&mut scratch.refused),
    );
    undisturbed &= writes.write_runs(cleared, |item| item.slot, |_| null, None);
    record(entry, null, uses_last_synced, resolved, cleared);
    let emptied = empty_refused(
        &mut writes,
        entry,
        null,
        uses_last_synced,
        &mut scratch.refused,
    );
    Committed {
        mirrored: resolved.len() as u64,
        cleared: cleared.len() as u64 + emptied,
        undisturbed,
    }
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
            split_stack: &mut scratch.split_stack,
        };
        assert!(!writes.write_runs(
            &mut items,
            |item| item.0,
            |item| item.1,
            Some(&mut scratch.refused),
        ));
        assert_eq!(scratch.refused, [1]);
        let kept: Vec<u32> = items.iter().map(|item| item.0).collect();
        assert_eq!(kept, [0, 2, 4]);
        // Binary split: [0,1,2] fails, [0] ok, [1,2] fails, [1] fails, [2] ok, then [4] ok.
        assert_eq!(cost.host_writes, 6);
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
                split_stack: &mut scratch.split_stack,
            };
            assert!(!writes.write_runs(
                &mut items,
                |item| item.0,
                |item| item.1,
                Some(&mut scratch.refused),
            ));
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
            split_stack: &mut scratch.split_stack,
        };
        assert!(!writes.write_runs(
            &mut items,
            |item| item.0,
            |item| item.1,
            Some(&mut scratch.refused),
        ));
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
            split_stack: &mut scratch.split_stack,
        };
        assert!(!writes.write_runs(
            &mut single,
            |item| item.0,
            |item| item.1,
            Some(&mut scratch.refused),
        ));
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
        );
        assert!(entry.buffer_bda_slots.read().unwrap().is_empty());
        assert_eq!(entry.get_buffer_view_meta(1), None);
        assert_eq!(entry.last_synced.get(1), Some(0));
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
}
