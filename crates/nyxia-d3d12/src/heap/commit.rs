//! Writing what a descriptor scan resolved to the host and to the heap's CPU mirror.
//!
//! In three passes: choose the slots that still need writing, hand them to the host in runs of
//! neighbours, then record the accepted ones. Each pass locks the heap's side tables once, and
//! none of them holds the mirror or a side table across a host call. The caller holds the slots in
//! the heap's `order` throughout, which is what keeps two commits of one slot apart.

use std::mem::MaybeUninit;
use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};

use gantry_host_api::descriptor::{Descriptor, DescriptorRange};
use gantry_host_api::{DescriptorHeapId, HostGpu, TextureViewId};

use crate::frame_cost::DescriptorMirrorCost;

use super::registry::{ClearedTokenCandidate, ResolvedMirrorEntry};
use super::storage::{
    BDA_BUCKET_SHIFT, BdaBucketChange, BdaBucketOp, BufferViewMeta, CpuDescriptorSlot, HeapEntry,
    NO_BDA_BUCKET, SlotMap, UavTextureSubresource,
};
use super::synced_words;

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
    bda_changes: Vec<BdaBucketChange>,
    bda_ops: Vec<BdaBucketOp>,
    uav_inserts: Vec<(u32, UavTextureSubresource)>,
    buf_meta_inserts: Vec<(u32, BufferViewMeta)>,
    uav_remove_slots: Vec<u32>,
    buf_remove_slots: Vec<u32>,
}

/// Extract `(texture_view_id, bda_bucket, is_buffer)` from a [`Descriptor`] in a single match.
#[inline]
fn descriptor_meta(desc: Descriptor) -> (Option<TextureViewId>, u64, bool) {
    match desc {
        Descriptor::Texture(view) | Descriptor::StorageTexture(view) => {
            (Some(view), NO_BDA_BUCKET, false)
        }
        Descriptor::Buffer(view) => {
            let bucket = if view.address != 0 && view.size != 0 {
                view.address >> BDA_BUCKET_SHIFT
            } else {
                NO_BDA_BUCKET
            };
            (None, bucket, true)
        }
        _ => (None, NO_BDA_BUCKET, false),
    }
}

/// Extract `(texture_view_id, bda_bucket, is_buffer)` from a [`CpuDescriptorSlot`] in a single
/// match.
#[inline]
fn slot_meta(slot: CpuDescriptorSlot) -> (Option<TextureViewId>, u64, bool) {
    match slot {
        CpuDescriptorSlot::Shader(desc) => descriptor_meta(desc),
        _ => (None, NO_BDA_BUCKET, false),
    }
}

/// Prefetch an upcoming `last_synced` word on x86_64.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn prefetch_word(words: &[std::sync::atomic::AtomicU64], slot: u32) {
    let idx = slot as usize;
    if idx < words.len() {
        // SAFETY: `idx < words.len()`, strictly inside the live `words` slice.
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                words.as_ptr().add(idx).cast(),
            );
        }
    }
}

#[derive(Clone, Copy)]
struct CombinedWrite {
    slot: u32,
    orig_idx: u32,
    is_resolved: bool,
}

const _: () = assert!(std::mem::size_of::<CombinedWrite>() <= 12);

/// How far ahead random `Vec<CpuDescriptorSlot>` accesses prefetch into L1/L2 on x86_64.
#[cfg(target_arch = "x86_64")]
const SLOT_PREFETCH_AHEAD: usize = 8;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn prefetch_slot(slots: &[CpuDescriptorSlot], slot: u32) {
    let idx = slot as usize;
    if idx < slots.len() {
        // SAFETY: `idx < slots.len()`, strictly inside the live `slots` slice.
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                slots.as_ptr().add(idx).cast(),
            );
        }
    }
}

/// Reusable scratch buffers carried across pieces in [`Target::commit_all`].
#[derive(Default)]
struct HostWriteScratch {
    run: Vec<Descriptor>,
    run_descs: Vec<Descriptor>,
    run_spans: Vec<(u32, usize, usize)>,
    split_stack: Vec<(usize, usize)>,
    refused: Vec<u32>,
    combined: Vec<CombinedWrite>,
    combined_refused: Vec<u32>,
    resolved_kept_mask: Vec<bool>,
    accepted_resolved: Vec<ResolvedMirrorEntry>,
    accepted_cleared: Vec<ClearedTokenCandidate>,
    record: RecordScratch,
}

impl HostWriteScratch {
    /// Trim any vector that grew past `cap` (e.g. from an oversized test batch) while keeping
    /// steady-state `<= PIECE_SLOTS` allocations untouched across `commit_all` calls.
    fn trim_to_cap(&mut self, cap: usize) {
        fn trim<T>(v: &mut Vec<T>, cap: usize) {
            if v.capacity() > cap {
                v.clear();
                v.shrink_to(cap);
            }
        }
        trim(&mut self.run, cap);
        trim(&mut self.run_descs, cap);
        trim(&mut self.run_spans, cap);
        trim(&mut self.split_stack, cap);
        trim(&mut self.refused, cap);
        trim(&mut self.combined, cap);
        trim(&mut self.combined_refused, cap);
        trim(&mut self.resolved_kept_mask, cap);
        trim(&mut self.accepted_resolved, cap);
        trim(&mut self.accepted_cleared, cap);
        trim(&mut self.record.tex_changes, cap);
        trim(&mut self.record.bda_changes, cap);
        trim(&mut self.record.bda_ops, cap.saturating_mul(2));
        trim(&mut self.record.uav_inserts, cap);
        trim(&mut self.record.buf_meta_inserts, cap);
        trim(&mut self.record.uav_remove_slots, cap);
        trim(&mut self.record.buf_remove_slots, cap);
    }
}

/// Maximum per-vector capacity retained in the thread-local [`HostWriteScratch`] between
/// `commit_all` calls so bursty callers never retain unbounded memory per thread.
const MAX_RETAINED_SCRATCH_SLOTS: usize = PIECE_SLOTS;

thread_local! {
    static COMMIT_SCRATCH: std::cell::RefCell<Option<HostWriteScratch>> =
        const { std::cell::RefCell::new(None) };
}

/// Panic-safe and re-entrancy-safe borrow guard over the thread-local [`HostWriteScratch`].
struct ScratchGuard(Option<HostWriteScratch>);

impl ScratchGuard {
    #[inline]
    fn acquire() -> Self {
        let scratch = COMMIT_SCRATCH
            .with(|slot| slot.try_borrow_mut().ok().and_then(|mut s| s.take()))
            .unwrap_or_default();
        Self(Some(scratch))
    }

    #[inline]
    fn get_mut(&mut self) -> &mut HostWriteScratch {
        self.0.as_mut().expect("scratch live until drop")
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        let Some(mut scratch) = self.0.take() else {
            return;
        };
        scratch.trim_to_cap(MAX_RETAINED_SCRATCH_SLOTS);
        let _ = COMMIT_SCRATCH.with(|slot| {
            if let Ok(mut cached) = slot.try_borrow_mut() {
                *cached = Some(scratch);
            }
        });
    }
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
        self.run_descs.reserve(items.len());
        self.run_spans.clear();
        let mut next = 0;
        while next < items.len() {
            let first = slot(&items[next]);
            let mut prev = first;
            let desc_start = self.run_descs.len();
            self.run_descs.push(descriptor(&items[next]));
            next += 1;
            while next < items.len() {
                let cur = slot(&items[next]);
                if prev.checked_add(1) != Some(cur) {
                    break;
                }
                self.run_descs.push(descriptor(&items[next]));
                prev = cur;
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
            // 1024 uninitialized run entries on the stack (no zero-fill memset) keep scattered
            // pieces up to 1024 runs allocation-free.
            const STACK_BATCH_RUNS: usize = 1024;
            let mut stack_runs: [MaybeUninit<(u32, &[Descriptor])>; STACK_BATCH_RUNS] =
                [const { MaybeUninit::uninit() }; STACK_BATCH_RUNS];
            let heap_runs: Vec<(u32, &[Descriptor])>;
            let span_count = self.run_spans.len();
            let batch_runs: &[(u32, &[Descriptor])] = if span_count <= STACK_BATCH_RUNS {
                for (dst, &(first, desc_start, desc_end)) in
                    stack_runs.iter_mut().zip(self.run_spans.iter())
                {
                    dst.write((first, &self.run_descs[desc_start..desc_end]));
                }
                // SAFETY: Every element in `stack_runs[..span_count]` was just initialized above.
                unsafe { std::slice::from_raw_parts(stack_runs.as_ptr().cast(), span_count) }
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
    uavs: Option<&SlotMap<UavTextureSubresource>>,
    buffers: Option<&SlotMap<BufferViewMeta>>,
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
    uavs: Option<&SlotMap<UavTextureSubresource>>,
    buffers: Option<&SlotMap<BufferViewMeta>>,
    null: Descriptor,
    resolved: &mut [ResolvedMirrorEntry],
    cleared: &mut [ClearedTokenCandidate],
) -> (usize, usize) {
    let kept_resolved = retain_in_place(resolved, |item| {
        let same_descriptor = slots
            .get(item.slot as usize)
            .is_some_and(|current| *current == CpuDescriptorSlot::Shader(item.desc));
        let same_uav = uavs.and_then(|map| map.get(&item.slot).copied()) == item.uav_subresource;
        let same_buf = buffer_view_meta_matches_token(
            buffers.and_then(|map| map.get(&item.slot).copied()),
            item.buffer_view_meta,
        );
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
    uavs: Option<&SlotMap<UavTextureSubresource>>,
    buffers: Option<&SlotMap<BufferViewMeta>>,
    null: Descriptor,
    slot: u32,
) -> bool {
    slots.get(slot as usize).is_none_or(|current| {
        matches!(current, CpuDescriptorSlot::Empty)
            || (*current == CpuDescriptorSlot::Shader(null)
                && uavs.is_none_or(|map| !map.contains_key(&slot))
                && buffers.is_none_or(|map| !map.contains_key(&slot)))
    })
}

/// Keep the slots that still need writing. Returns
/// `(undisturbed, kept_resolved, kept_cleared, resolved_sorted, cleared_sorted)` where
/// `undisturbed` is `false` when another sync has brought a slot to something else than the
/// scan read. Mostly it brought it to the same: threads sync the tables they bind while a
/// submission scans the whole heap.
fn choose(
    entry: &HeapEntry,
    null: Descriptor,
    uses_last_synced: bool,
    resolved: &mut [ResolvedMirrorEntry],
    cleared: &mut [ClearedTokenCandidate],
) -> (bool, usize, usize, bool, bool) {
    if !uses_last_synced {
        let slots = entry.slots.read().unwrap_or_else(|p| p.into_inner());
        let uavs = entry.has_uav_subresources().then(|| {
            entry
                .uav_subresources
                .read()
                .unwrap_or_else(|p| p.into_inner())
        });
        let buffers = entry.has_buffer_view_meta().then(|| {
            entry
                .buffer_view_meta
                .read()
                .unwrap_or_else(|p| p.into_inner())
        });
        let (kept_resolved, kept_cleared) = retain_untracked_changes_slices(
            &slots,
            uavs.as_deref(),
            buffers.as_deref(),
            null,
            resolved,
            cleared,
        );
        let resolved_sorted = resolved[..kept_resolved]
            .windows(2)
            .all(|w| w[0].slot <= w[1].slot);
        let cleared_sorted = cleared[..kept_cleared]
            .windows(2)
            .all(|w| w[0].slot <= w[1].slot);
        return (
            true,
            kept_resolved,
            kept_cleared,
            resolved_sorted,
            cleared_sorted,
        );
    }
    let mut undisturbed = true;
    let words = entry.last_synced.as_slice();
    let mut kept_resolved = 0usize;
    let mut resolved_sorted = true;
    let mut prev_resolved_slot = 0u32;
    for i in 0..resolved.len() {
        #[cfg(target_arch = "x86_64")]
        if i + SLOT_PREFETCH_AHEAD < resolved.len() {
            prefetch_word(words, resolved[i + SLOT_PREFETCH_AHEAD].slot);
        }
        let item = resolved[i];
        let now = words
            .get(item.slot as usize)
            .map_or(0, synced_words::load_relaxed);
        undisturbed &= now == item.prev_w1 || now == item.packed_w1;
        if now == item.prev_w1 {
            if kept_resolved > 0 && item.slot < prev_resolved_slot {
                resolved_sorted = false;
            }
            prev_resolved_slot = item.slot;
            if kept_resolved != i {
                resolved[kept_resolved] = item;
            }
            kept_resolved += 1;
        }
    }
    // Filter `cleared` by `last_synced` before taking any side-table read locks.
    let mut kept_cleared = 0usize;
    for i in 0..cleared.len() {
        #[cfg(target_arch = "x86_64")]
        if i + SLOT_PREFETCH_AHEAD < cleared.len() {
            prefetch_word(words, cleared[i + SLOT_PREFETCH_AHEAD].slot);
        }
        let item = cleared[i];
        let now = words
            .get(item.slot as usize)
            .map_or(0, synced_words::load_relaxed);
        if now != item.prev_w1 {
            undisturbed &= now == item.judged_w1;
            continue;
        }
        if kept_cleared != i {
            cleared[kept_cleared] = item;
        }
        kept_cleared += 1;
    }
    if kept_cleared == 0 {
        return (undisturbed, kept_resolved, 0, resolved_sorted, true);
    }
    // One Acquire fence pairs with the Release fence in `record` (and Release stores elsewhere)
    // before reading `slots` or any side table.
    fence(Ordering::Acquire);
    let slots = entry.slots.read().unwrap_or_else(|p| p.into_inner());
    let null_slot = CpuDescriptorSlot::Shader(null);
    let has_uavs = entry.has_uav_subresources();
    let has_buf_meta = entry.has_buffer_view_meta();
    let mut uavs = None;
    let mut buffers = None;
    let mut write_idx = 0;
    let mut cleared_sorted = true;
    let mut prev_cleared_slot = 0u32;
    for read_idx in 0..kept_cleared {
        #[cfg(target_arch = "x86_64")]
        if read_idx + SLOT_PREFETCH_AHEAD < kept_cleared {
            prefetch_slot(&slots, cleared[read_idx + SLOT_PREFETCH_AHEAD].slot);
        }
        let item = cleared[read_idx];
        let already_clear = match slots.get(item.slot as usize) {
            None | Some(CpuDescriptorSlot::Empty) => true,
            Some(current) if *current == null_slot => {
                // Lock order: `slots` -> `uav_subresources` -> `buffer_view_meta`.
                let has_uav_entry = if has_uavs {
                    let uav_map = uavs.get_or_insert_with(|| {
                        entry
                            .uav_subresources
                            .read()
                            .unwrap_or_else(|p| p.into_inner())
                    });
                    uav_map.contains_key(&item.slot)
                } else {
                    false
                };
                if has_uav_entry {
                    false
                } else if has_buf_meta {
                    let buf_map = buffers.get_or_insert_with(|| {
                        entry
                            .buffer_view_meta
                            .read()
                            .unwrap_or_else(|p| p.into_inner())
                    });
                    !buf_map.contains_key(&item.slot)
                } else {
                    true
                }
            }
            Some(_) => false,
        };
        if already_clear {
            if item.prev_w1 != item.judged_w1 {
                entry.set_last_synced_word(item.slot, item.judged_w1);
            }
            continue;
        }
        if write_idx > 0 && item.slot < prev_cleared_slot {
            cleared_sorted = false;
        }
        prev_cleared_slot = item.slot;
        if write_idx != read_idx {
            cleared[write_idx] = item;
        }
        write_idx += 1;
    }
    kept_cleared = write_idx;
    (
        undisturbed,
        kept_resolved,
        kept_cleared,
        resolved_sorted,
        cleared_sorted,
    )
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
    scratch.uav_inserts.clear();
    scratch.buf_meta_inserts.clear();
    scratch.uav_remove_slots.clear();
    scratch.buf_remove_slots.clear();
    // Lock order: `slots` -> `texture_view_slots` -> `buffer_bda_slots` -> `uav_subresources` ->
    // `buffer_view_meta` -> `last_synced` (Release fence + relaxed stores).
    let mut slots = entry.slots.write().unwrap_or_else(|p| p.into_inner());
    // Under exclusive `slots.write()`, no other thread can mark a slot empty, so if every slot
    // is already marked written we can skip per-slot bitmap checks for the whole piece.
    let written_tracker = entry.written_slots().filter(|t| !t.all_written());
    let has_uavs = entry.has_uav_subresources();
    let has_buf_meta = entry.has_buffer_view_meta();

    #[inline]
    fn note_written_slot(
        tracker: Option<&crate::heap::WrittenSlotTracker>,
        run_start: &mut u32,
        run_len: &mut u32,
        slot: u32,
    ) {
        let Some(tracker) = tracker else {
            return;
        };
        if *run_len == 0 {
            *run_start = slot;
            *run_len = 1;
        } else if run_start.checked_add(*run_len) == Some(slot) {
            *run_len += 1;
        } else {
            tracker.mark_written_range(*run_start, *run_len);
            *run_start = slot;
            *run_len = 1;
        }
    }

    #[inline]
    fn flush_written_run(
        tracker: Option<&crate::heap::WrittenSlotTracker>,
        run_start: &mut u32,
        run_len: &mut u32,
    ) {
        if *run_len > 0 {
            if let Some(tracker) = tracker {
                tracker.mark_written_range(*run_start, *run_len);
            }
            *run_len = 0;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn apply_slot_with_meta(
        slots: &mut [CpuDescriptorSlot],
        written_tracker: Option<&crate::heap::WrittenSlotTracker>,
        written_run_start: &mut u32,
        written_run_len: &mut u32,
        tex_changes: &mut Vec<(u32, Option<TextureViewId>, Option<TextureViewId>)>,
        bda_changes: &mut Vec<BdaBucketChange>,
        slot: u32,
        descriptor: Descriptor,
        new_view: Option<TextureViewId>,
        new_bucket: u64,
    ) -> Option<(Option<TextureViewId>, bool)> {
        let current = slots.get_mut(slot as usize)?;
        let (old_view, old_bucket, old_is_buffer) = slot_meta(*current);
        *current = CpuDescriptorSlot::Shader(descriptor);
        note_written_slot(written_tracker, written_run_start, written_run_len, slot);
        if old_view != new_view {
            tex_changes.push((slot, old_view, new_view));
        }
        if old_bucket != new_bucket {
            bda_changes.push(BdaBucketChange {
                slot,
                old_bucket,
                new_bucket,
            });
        }
        Some((old_view, old_is_buffer))
    }

    let (mut written_run_start, mut written_run_len) = (0u32, 0u32);
    for (idx, item) in resolved.iter().enumerate() {
        #[cfg(target_arch = "x86_64")]
        if let Some(next) = resolved.get(idx + SLOT_PREFETCH_AHEAD) {
            prefetch_slot(&slots, next.slot);
        }
        let (new_view, new_bucket, _) = descriptor_meta(item.desc);
        let Some((old_view, old_is_buffer)) = apply_slot_with_meta(
            &mut slots,
            written_tracker,
            &mut written_run_start,
            &mut written_run_len,
            &mut scratch.tex_changes,
            &mut scratch.bda_changes,
            item.slot,
            item.desc,
            new_view,
            new_bucket,
        ) else {
            continue;
        };
        if let Some(subresource) = item.uav_subresource {
            scratch.uav_inserts.push((item.slot, subresource));
        } else if has_uavs && old_view.is_some() {
            scratch.uav_remove_slots.push(item.slot);
        }
        if let Some(meta) = item.buffer_view_meta {
            scratch.buf_meta_inserts.push((item.slot, meta));
        } else if has_buf_meta && old_is_buffer {
            scratch.buf_remove_slots.push(item.slot);
        }
    }
    flush_written_run(
        written_tracker,
        &mut written_run_start,
        &mut written_run_len,
    );
    let (null_view, null_bucket, _) = descriptor_meta(null);
    for (idx, item) in cleared.iter().enumerate() {
        #[cfg(target_arch = "x86_64")]
        if let Some(next) = cleared.get(idx + SLOT_PREFETCH_AHEAD) {
            prefetch_slot(&slots, next.slot);
        }
        let Some((old_view, old_is_buffer)) = apply_slot_with_meta(
            &mut slots,
            written_tracker,
            &mut written_run_start,
            &mut written_run_len,
            &mut scratch.tex_changes,
            &mut scratch.bda_changes,
            item.slot,
            null,
            null_view,
            null_bucket,
        ) else {
            continue;
        };
        // Invariant: side-table entries are paired with matching slot kinds under `SlotOrder`
        // (see `HeapEntry::set_uav_subresource` / `HeapEntry::set_buffer_view_meta`).
        if has_uavs && old_view.is_some() {
            scratch.uav_remove_slots.push(item.slot);
        } else if has_buf_meta && old_is_buffer {
            scratch.buf_remove_slots.push(item.slot);
        }
    }
    flush_written_run(
        written_tracker,
        &mut written_run_start,
        &mut written_run_len,
    );

    if !scratch.tex_changes.is_empty() {
        let mut views = entry
            .texture_view_slots
            .write()
            .unwrap_or_else(|p| p.into_inner());
        views.apply_changes(&scratch.tex_changes);
    }
    if !scratch.bda_changes.is_empty() {
        let mut buffer_bdas = entry
            .buffer_bda_slots
            .write()
            .unwrap_or_else(|p| p.into_inner());
        buffer_bdas.apply_bucket_changes_with_scratch(&scratch.bda_changes, &mut scratch.bda_ops);
    }

    // Because `SlotOrder` and `slots.write()` are held, acquire each touched side table's write
    // lock at most once (avoiding the previous read-probe then write-lock double acquisition).
    if !scratch.uav_inserts.is_empty() {
        let mut uavs = entry.uav_subresources.write_tracked();
        let had_existing = !uavs.is_empty();
        uavs.insert_batch(&scratch.uav_inserts);
        if had_existing && !scratch.uav_remove_slots.is_empty() {
            uavs.remove_batch(&scratch.uav_remove_slots);
        }
    } else if !scratch.uav_remove_slots.is_empty() && entry.has_uav_subresources() {
        let mut uavs = entry.uav_subresources.write_tracked();
        uavs.remove_batch(&scratch.uav_remove_slots);
    }

    if !scratch.buf_meta_inserts.is_empty() {
        let mut buffers = entry.buffer_view_meta.write_tracked();
        let had_existing = !buffers.is_empty();
        buffers.insert_batch(&scratch.buf_meta_inserts);
        // The next shadow reconciliation has to look at the newly written slots.
        entry.clear_reconciled_shadow_gen_preserving_patched();
        if had_existing && !scratch.buf_remove_slots.is_empty() {
            buffers.remove_batch(&scratch.buf_remove_slots);
        }
    } else if !scratch.buf_remove_slots.is_empty() && entry.has_buffer_view_meta() {
        let mut buffers = entry.buffer_view_meta.write_tracked();
        buffers.remove_batch(&scratch.buf_remove_slots);
    }

    // Store `last_synced` words last, after the mirror and every side table (`SyncedWords`).
    // A single Release fence synchronizes with every reader's Acquire load/fence observing any of
    // the subsequent Relaxed stores.
    if uses_last_synced {
        let words = entry.last_synced.as_slice();
        if !words.is_empty() {
            fence(Ordering::Release);
            for (idx, item) in resolved.iter().enumerate() {
                #[cfg(target_arch = "x86_64")]
                if let Some(next) = resolved.get(idx + SLOT_PREFETCH_AHEAD) {
                    prefetch_word(words, next.slot);
                }
                if let Some(word) = words.get(item.slot as usize) {
                    synced_words::store_relaxed(word, item.packed_w1);
                }
            }
            for (idx, item) in cleared.iter().enumerate() {
                #[cfg(target_arch = "x86_64")]
                if let Some(next) = cleared.get(idx + SLOT_PREFETCH_AHEAD) {
                    prefetch_word(words, next.slot);
                }
                if let Some(word) = words.get(item.slot as usize) {
                    synced_words::store_relaxed(word, item.judged_w1);
                }
            }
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
/// Sized so large per-frame descriptor batches (~60k slots) acquire `SlotOrder`, `slots.write()`,
/// side-table write locks, and [`HostGpu::write_descriptor_runs`] 4x fewer times than 4,096-slot
/// pieces while still bounding per-piece lock hold time and scratch memory.
const PIECE_SLOTS: usize = 16384;

/// Acquire the `SlotOrder` stripes covering `resolved` and `cleared` slots using shift/mask
/// deduplication and early exit once all 64 stripes are set.
///
/// Matches `SlotOrder`'s striping (`SLOTS_PER_BLOCK = 64`, `LOCKS = 64`) so large pieces skip
/// per-slot division and stop scanning as soon as every stripe bit is covered.
fn acquire_piece_order<'a>(
    order: &'a super::SlotOrder,
    resolved: &[ResolvedMirrorEntry],
    cleared: &[ClearedTokenCandidate],
) -> super::SomeSlots<'a> {
    const STRIPE_SHIFT: u32 = 6; // matches SlotOrder::SLOTS_PER_BLOCK = 64
    const STRIPE_MASK: u32 = 63; // matches SlotOrder::LOCKS = 64
    const ALL_STRIPES_RANGE: (u32, u32) = (0, 64 * 64);

    let mut mask = 0u64;
    let mut last_stripe = u32::MAX;
    for item in resolved {
        let stripe = (item.slot >> STRIPE_SHIFT) & STRIPE_MASK;
        if stripe != last_stripe {
            last_stripe = stripe;
            mask |= 1u64 << stripe;
            if mask == u64::MAX {
                return order.ranges(std::iter::once(ALL_STRIPES_RANGE));
            }
        }
    }
    for item in cleared {
        let stripe = (item.slot >> STRIPE_SHIFT) & STRIPE_MASK;
        if stripe != last_stripe {
            last_stripe = stripe;
            mask |= 1u64 << stripe;
            if mask == u64::MAX {
                return order.ranges(std::iter::once(ALL_STRIPES_RANGE));
            }
        }
    }
    struct StripeMaskIter(u64);
    impl Iterator for StripeMaskIter {
        type Item = u32;
        #[inline]
        fn next(&mut self) -> Option<u32> {
            if self.0 == 0 {
                return None;
            }
            let bit = self.0.trailing_zeros();
            self.0 &= self.0 - 1;
            Some(bit)
        }
    }
    order.ranges(StripeMaskIter(mask).map(|stripe| (stripe << STRIPE_SHIFT, 1)))
}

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
    /// Commit already-sliced `resolved` and `cleared` batches (such as stack arrays for
    /// single-slot `CopyDescriptors*` syncs) without allocating `Vec`s.
    pub(super) fn commit_slices(
        self,
        resolved: &mut [ResolvedMirrorEntry],
        cleared: &mut [ClearedTokenCandidate],
        cost: &mut DescriptorMirrorCost,
    ) -> Committed {
        if resolved.is_empty() && cleared.is_empty() {
            return Committed::NOTHING;
        }
        let mut scratch_guard = ScratchGuard::acquire();
        let scratch = scratch_guard.get_mut();
        if resolved.len() + cleared.len() <= PIECE_SLOTS {
            return self.commit_piece(resolved, cleared, scratch, cost);
        }
        let mut all = Committed::NOTHING;
        let mut r_idx = 0;
        let mut c_idx = 0;
        while r_idx < resolved.len() || c_idx < cleared.len() {
            let r_take = (resolved.len() - r_idx).min(PIECE_SLOTS);
            let c_take = (cleared.len() - c_idx).min(PIECE_SLOTS - r_take);
            all.add(&self.commit_piece(
                &mut resolved[r_idx..r_idx + r_take],
                &mut cleared[c_idx..c_idx + c_take],
                scratch,
                cost,
            ));
            r_idx += r_take;
            c_idx += c_take;
        }
        all
    }

    pub(super) fn commit_all(
        self,
        resolved: &mut Vec<ResolvedMirrorEntry>,
        cleared: &mut Vec<ClearedTokenCandidate>,
        cost: &mut DescriptorMirrorCost,
    ) -> Committed {
        self.commit_slices(resolved, cleared, cost)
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
        let _ordered = acquire_piece_order(&self.entry.order, resolved, cleared);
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
    let (mut undisturbed, resolved_len, cleared_len, resolved_sorted, cleared_sorted) =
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
    let (resolved_kept, cleared_kept) = if cleared.is_empty() {
        let (resolved_ok, kept) = writes.write_runs(
            resolved,
            |item| item.slot,
            |item| item.desc,
            Some(&mut scratch.refused),
        );
        undisturbed &= resolved_ok;
        (kept, 0)
    } else if resolved.is_empty() {
        scratch.refused.clear();
        let (cleared_ok, kept) = writes.write_runs(cleared, |item| item.slot, |_| null, None);
        undisturbed &= cleared_ok;
        (0, kept)
    } else {
        // Combine resolved and cleared entries for this piece under one `write_descriptor_runs`
        // call. The producer guarantees each slot appears in `resolved` XOR `cleared`.
        assert!(resolved.len() <= u32::MAX as usize && cleared.len() <= u32::MAX as usize);
        scratch.combined.clear();
        scratch.combined.reserve(resolved.len() + cleared.len());
        if resolved_sorted && cleared_sorted {
            let (mut ri, mut ci) = (0usize, 0usize);
            while ri < resolved.len() && ci < cleared.len() {
                debug_assert_ne!(
                    resolved[ri].slot, cleared[ci].slot,
                    "commit_all requires resolved and cleared slots to be disjoint"
                );
                if resolved[ri].slot < cleared[ci].slot {
                    scratch.combined.push(CombinedWrite {
                        slot: resolved[ri].slot,
                        orig_idx: ri as u32,
                        is_resolved: true,
                    });
                    ri += 1;
                } else {
                    scratch.combined.push(CombinedWrite {
                        slot: cleared[ci].slot,
                        orig_idx: ci as u32,
                        is_resolved: false,
                    });
                    ci += 1;
                }
            }
            for (ri, item) in resolved.iter().enumerate().skip(ri) {
                scratch.combined.push(CombinedWrite {
                    slot: item.slot,
                    orig_idx: ri as u32,
                    is_resolved: true,
                });
            }
            for (ci, item) in cleared.iter().enumerate().skip(ci) {
                scratch.combined.push(CombinedWrite {
                    slot: item.slot,
                    orig_idx: ci as u32,
                    is_resolved: false,
                });
            }
        } else {
            for (ri, item) in resolved.iter().enumerate() {
                scratch.combined.push(CombinedWrite {
                    slot: item.slot,
                    orig_idx: ri as u32,
                    is_resolved: true,
                });
            }
            for (ci, item) in cleared.iter().enumerate() {
                scratch.combined.push(CombinedWrite {
                    slot: item.slot,
                    orig_idx: ci as u32,
                    is_resolved: false,
                });
            }
            scratch.combined.sort_unstable_by_key(|w| w.slot);
            debug_assert!(
                scratch.combined.windows(2).all(|w| w[0].slot != w[1].slot),
                "commit_all requires resolved and cleared slots to be disjoint"
            );
        }

        let (all_ok, kept) = writes.write_runs(
            &mut scratch.combined,
            |item| item.slot,
            |item| {
                if item.is_resolved {
                    resolved[item.orig_idx as usize].desc
                } else {
                    null
                }
            },
            Some(&mut scratch.combined_refused),
        );
        undisturbed &= all_ok;
        scratch.refused.clear();
        if all_ok {
            (resolved.len(), cleared.len())
        } else {
            scratch.resolved_kept_mask.clear();
            scratch.resolved_kept_mask.resize(resolved.len(), false);
            scratch.accepted_resolved.clear();
            scratch.accepted_cleared.clear();
            for &w in &scratch.combined[..kept] {
                let idx = w.orig_idx as usize;
                if w.is_resolved {
                    scratch.resolved_kept_mask[idx] = true;
                    scratch.accepted_resolved.push(resolved[idx]);
                } else {
                    scratch.accepted_cleared.push(cleared[idx]);
                }
            }
            for (i, item) in resolved.iter().enumerate() {
                if !scratch.resolved_kept_mask[i] {
                    scratch.refused.push(item.slot);
                }
            }
            if !resolved_sorted {
                scratch.refused.sort_unstable();
            }
            let r_len = scratch.accepted_resolved.len();
            let c_len = scratch.accepted_cleared.len();
            resolved[..r_len].copy_from_slice(&scratch.accepted_resolved);
            cleared[..c_len].copy_from_slice(&scratch.accepted_cleared);
            (r_len, c_len)
        }
    };
    let resolved = &resolved[..resolved_kept];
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
            entry.buffer_bda_slots.read().unwrap().bucket_slots(bda),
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
            entry.buffer_bda_slots.read().unwrap().bucket_slots(bda),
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
        assert!(!entry.buffer_bda_slots.read().unwrap().contains_slot(bda, 0));
        assert_eq!(
            entry
                .buffer_bda_slots
                .read()
                .unwrap()
                .bucket_slots(bda + 128),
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
        let (undisturbed, _, kept_cleared, _, _) =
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
        let (undisturbed, _, kept_cleared, _, _) =
            choose(&entry, null, true, &mut resolved, &mut cleared);
        assert!(undisturbed);
        cleared.truncate(kept_cleared);
        assert_eq!(
            cleared.iter().map(|c| c.slot).collect::<Vec<_>>(),
            vec![2, 3]
        );

        // Removing slot 3's meta allows `choose` to drop it and advance `last_synced`.
        entry.set_buffer_view_meta(3, None);
        let (undisturbed, _, kept_cleared, _, _) =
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
        let host: std::sync::Arc<dyn HostGpu> = std::sync::Arc::new(BatchSpyHost::new_large());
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

        let mut resolved: Vec<ResolvedMirrorEntry> = (0..(PIECE_SLOTS + 32) as u32)
            .map(|slot| ResolvedMirrorEntry {
                slot,
                prev_w1: 0,
                packed_w1: u64::from(slot) + 100,
                desc: Descriptor::Buffer(BufferView::raw(bda, 16)),
                uav_subresource: None,
                buffer_view_meta: Some(make_buf_meta(bda, 16, false)),
            })
            .collect();
        let mut cleared: Vec<ClearedTokenCandidate> = ((PIECE_SLOTS + 32) as u32..total)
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
        let committed = target.commit_all(&mut resolved, &mut cleared, &mut cost);
        assert!(committed.undisturbed);
        assert_eq!(committed.mirrored, (PIECE_SLOTS + 32) as u64);
        assert_eq!(committed.cleared, 32);
        assert_eq!(
            entry.buffer_bda_slots.read().unwrap().bucket_len(bda),
            Some(PIECE_SLOTS + 32)
        );
        for slot in (PIECE_SLOTS + 32) as u32..total {
            assert_eq!(entry.last_synced.get(slot as usize), Some(0));
            assert_eq!(entry.get_buffer_view_meta(slot), None);
        }
    }

    #[test]
    fn commit_all_multi_piece_refused_slots_preserve_order_and_empties_old_entries() {
        let host: std::sync::Arc<dyn HostGpu> = std::sync::Arc::new(BatchSpyHost::new_large());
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
        let mut resolved: Vec<ResolvedMirrorEntry> = (0..resolved_count as u32)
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
        let mut cleared: Vec<ClearedTokenCandidate> = (resolved_count as u32..total)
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
        let committed = target.commit_all(&mut resolved, &mut cleared, &mut cost);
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
        /// Emulate descriptor heaps larger than `MockHost`'s 4096-slot limit while still
        /// validating every descriptor through `inner`.
        virtual_large_heap: bool,
        batch_calls: std::sync::Mutex<Vec<(DescriptorHeapId, Vec<(u32, usize)>)>>,
        single_calls: std::sync::Mutex<Vec<(DescriptorHeapId, u32, usize)>>,
        notified: std::sync::Mutex<Vec<DescriptorRange>>,
    }

    impl BatchSpyHost {
        fn new(fail_batch: bool) -> Self {
            Self {
                inner: MockHost::new(),
                fail_batch,
                virtual_large_heap: false,
                batch_calls: std::sync::Mutex::new(Vec::new()),
                single_calls: std::sync::Mutex::new(Vec::new()),
                notified: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn new_large() -> Self {
            Self {
                inner: MockHost::new(),
                fail_batch: false,
                virtual_large_heap: true,
                batch_calls: std::sync::Mutex::new(Vec::new()),
                single_calls: std::sync::Mutex::new(Vec::new()),
                notified: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn validate_or_write_large(
            &self,
            heap: DescriptorHeapId,
            first: u32,
            descriptors: &[Descriptor],
        ) -> gantry_host_api::GpuResult<()> {
            if !self.virtual_large_heap
                || (first as usize)
                    .checked_add(descriptors.len())
                    .is_some_and(|end| end <= 4096)
            {
                return self.inner.write_descriptors(heap, first, descriptors);
            }
            for desc in descriptors {
                self.inner.write_descriptors(heap, 0, &[*desc])?;
            }
            Ok(())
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
            if self.virtual_large_heap && desc.count > 4096 {
                let mut clamped = *desc;
                clamped.count = 4096;
                return self.inner.create_descriptor_heap(&clamped);
            }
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
            self.validate_or_write_large(heap, first, descriptors)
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
                    self.validate_or_write_large(heap, first, descriptors)?;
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
            if !self.virtual_large_heap
                || (range.first as usize)
                    .checked_add(range.count as usize)
                    .is_some_and(|end| end <= 4096)
            {
                self.inner.descriptors_written(range);
            }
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

    #[test]
    fn commit_all_combines_resolved_and_cleared_under_one_host_batch() {
        let spy = std::sync::Arc::new(BatchSpyHost::new(false));
        let host: std::sync::Arc<dyn HostGpu> = spy.clone();
        let total = 16u32;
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

        // Interleaved resolved and cleared slots: [0, 1, 2, 3] and [8, 9].
        let mut resolved = vec![
            ResolvedMirrorEntry {
                slot: 0,
                prev_w1: 0,
                packed_w1: 10,
                desc: good,
                uav_subresource: None,
                buffer_view_meta: Some(make_buf_meta(bda, 16, false)),
            },
            ResolvedMirrorEntry {
                slot: 2,
                prev_w1: 0,
                packed_w1: 12,
                desc: good,
                uav_subresource: None,
                buffer_view_meta: Some(make_buf_meta(bda, 16, false)),
            },
            ResolvedMirrorEntry {
                slot: 9,
                prev_w1: 0,
                packed_w1: 19,
                desc: good,
                uav_subresource: None,
                buffer_view_meta: Some(make_buf_meta(bda, 16, false)),
            },
        ];
        for slot in [1u32, 3, 8] {
            entry.set_slot_tracked(slot, CpuDescriptorSlot::Shader(good));
            entry.set_buffer_view_meta(slot, Some(make_buf_meta(bda, 16, false)));
            entry.set_last_synced_word(slot, 99);
        }
        let mut cleared = vec![
            ClearedTokenCandidate {
                slot: 1,
                prev_w1: 99,
                judged_w1: 0,
            },
            ClearedTokenCandidate {
                slot: 3,
                prev_w1: 99,
                judged_w1: 0,
            },
            ClearedTokenCandidate {
                slot: 8,
                prev_w1: 99,
                judged_w1: 0,
            },
        ];
        let target = Target {
            host: &*host,
            host_heap,
            entry: &entry,
            null,
            uses_last_synced: true,
            timing: false,
        };
        let mut cost = DescriptorMirrorCost::default();
        let committed = target.commit_all(&mut resolved, &mut cleared, &mut cost);
        assert!(committed.undisturbed);
        assert_eq!(committed.mirrored, 3);
        assert_eq!(committed.cleared, 3);
        assert_eq!(cost.host_writes, 1);
        assert_eq!(
            *spy.batch_calls.lock().unwrap(),
            vec![(host_heap, vec![(0, 4), (8, 2)])]
        );
        assert!(spy.single_calls.lock().unwrap().is_empty());
        for slot in [0u32, 2, 9] {
            assert!(entry.get_buffer_view_meta(slot).is_some());
        }
        for slot in [1u32, 3, 8] {
            assert_eq!(entry.get_buffer_view_meta(slot), None);
            assert_eq!(entry.last_synced.get(slot as usize), Some(0));
        }
    }

    #[test]
    fn commit_all_combined_piece_handles_mixed_boundary_and_refused_resolved_slot() {
        let host: std::sync::Arc<dyn HostGpu> = std::sync::Arc::new(BatchSpyHost::new_large());
        let resolved_count = PIECE_SLOTS - 4;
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
        let bad_slot = (resolved_count - 2) as u32;

        entry.set_slot_tracked(bad_slot, CpuDescriptorSlot::Shader(good));
        entry.set_buffer_view_meta(bad_slot, Some(make_buf_meta(bda, 16, false)));
        entry.set_last_synced_word(bad_slot, 55);

        let mut resolved: Vec<ResolvedMirrorEntry> = (0..resolved_count as u32)
            .map(|slot| ResolvedMirrorEntry {
                slot,
                prev_w1: if slot == bad_slot { 55 } else { 0 },
                packed_w1: u64::from(slot) + 100,
                desc: if slot == bad_slot { bad } else { good },
                uav_subresource: None,
                buffer_view_meta: Some(make_buf_meta(bda, 16, false)),
            })
            .collect();
        let mut cleared: Vec<ClearedTokenCandidate> = (resolved_count as u32..total)
            .map(|slot| {
                entry.set_slot_tracked(slot, CpuDescriptorSlot::Shader(good));
                entry.set_buffer_view_meta(slot, Some(make_buf_meta(bda, 16, false)));
                entry.set_last_synced_word(slot, 88);
                ClearedTokenCandidate {
                    slot,
                    prev_w1: 88,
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
        let committed = target.commit_all(&mut resolved, &mut cleared, &mut cost);
        assert!(!committed.undisturbed);
        assert_eq!(committed.mirrored, (resolved_count - 1) as u64);
        assert_eq!(committed.cleared, (cleared_count + 1) as u64);
        assert_eq!(entry.get_buffer_view_meta(bad_slot), None);
        assert_eq!(entry.last_synced.get(bad_slot as usize), Some(0));
        for slot in resolved_count as u32..total {
            assert_eq!(entry.get_buffer_view_meta(slot), None);
            assert_eq!(entry.last_synced.get(slot as usize), Some(0));
        }
        assert_eq!(PIECE_SLOTS, 16384);
    }

    #[test]
    fn record_single_lock_updates_side_tables_when_inserting_and_removing_together() {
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
        let buf_desc = Descriptor::Buffer(BufferView::raw(bda, 16));
        let buf_meta = make_buf_meta(bda, 16, true);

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

        // Seed slot 0 as texture UAV and slot 1 as buffer UAV.
        entry.set_slot_tracked(0, CpuDescriptorSlot::Shader(tex_desc));
        entry.set_uav_subresource(0, Some(uav_sub));
        entry.set_slot_tracked(1, CpuDescriptorSlot::Shader(buf_desc));
        entry.set_buffer_view_meta(1, Some(buf_meta));

        // Insert new texture UAV at slot 2 while removing old at slot 0, and insert new buffer
        // meta at slot 3 while removing old at slot 1.
        let mut scratch = RecordScratch::default();
        record(
            &entry,
            null,
            true,
            &[
                ResolvedMirrorEntry {
                    slot: 2,
                    prev_w1: 0,
                    packed_w1: 22,
                    desc: tex_desc,
                    uav_subresource: Some(uav_sub),
                    buffer_view_meta: None,
                },
                ResolvedMirrorEntry {
                    slot: 3,
                    prev_w1: 0,
                    packed_w1: 33,
                    desc: buf_desc,
                    uav_subresource: None,
                    buffer_view_meta: Some(buf_meta),
                },
            ],
            &[
                ClearedTokenCandidate {
                    slot: 0,
                    prev_w1: 1,
                    judged_w1: 0,
                },
                ClearedTokenCandidate {
                    slot: 1,
                    prev_w1: 1,
                    judged_w1: 0,
                },
            ],
            &mut scratch,
        );
        assert_eq!(entry.get_uav_subresource(0), None);
        assert_eq!(entry.get_uav_subresource(2), Some(uav_sub));
        assert_eq!(entry.get_buffer_view_meta(1), None);
        assert_eq!(entry.get_buffer_view_meta(3), Some(buf_meta));
    }

    #[test]
    fn record_skips_same_bucket_bda_changes_and_tracks_cross_bucket_transitions() {
        const BUCKET_BYTES: u64 = 1u64 << 22; // 4 MiB
        let host: std::sync::Arc<dyn HostGpu> = std::sync::Arc::new(MockHost::new());
        let (entry, _host_heap) = make_test_heap(&host, 4);
        let null = Descriptor::Buffer(BufferView::raw(0, 0));

        use super::super::storage::bda_bucket_opt;
        let bda_a = BUCKET_BYTES * 2 + 0x100;
        let bda_same_bucket = BUCKET_BYTES * 2 + 0x2000;
        let bda_next_bucket = BUCKET_BYTES * 3 + 0x100;
        assert_eq!(
            bda_bucket_opt(Some(bda_a)),
            bda_bucket_opt(Some(bda_same_bucket))
        );
        assert_ne!(
            bda_bucket_opt(Some(bda_a)),
            bda_bucket_opt(Some(bda_next_bucket))
        );

        let desc_a = Descriptor::Buffer(BufferView::raw(bda_a, 64));
        let desc_same = Descriptor::Buffer(BufferView::raw(bda_same_bucket, 128));
        let desc_next = Descriptor::Buffer(BufferView::raw(bda_next_bucket, 64));
        let meta_a = make_buf_meta(bda_a, 64, false);
        let meta_same = make_buf_meta(bda_same_bucket, 128, false);
        let meta_next = make_buf_meta(bda_next_bucket, 64, false);

        // 1. Empty -> bda_a populates `bda_changes` and indexes slot 0 in bucket 2.
        let mut scratch = RecordScratch::default();
        record(
            &entry,
            null,
            true,
            &[ResolvedMirrorEntry {
                slot: 0,
                prev_w1: 0,
                packed_w1: 10,
                desc: desc_a,
                uav_subresource: None,
                buffer_view_meta: Some(meta_a),
            }],
            &[],
            &mut scratch,
        );
        assert_eq!(scratch.bda_changes.len(), 1);
        assert_eq!(
            entry.buffer_bda_slots.read().unwrap().bucket_slots(bda_a),
            Some(vec![0u32])
        );
        assert_eq!(entry.last_synced.get(0), Some(10));

        // 2. Same 4 MiB bucket rotation updates mirror, `buffer_view_meta`, and `last_synced`
        //    with zero `bda_changes` entries pushed and preserves the bucket membership.
        record(
            &entry,
            null,
            true,
            &[ResolvedMirrorEntry {
                slot: 0,
                prev_w1: 10,
                packed_w1: 20,
                desc: desc_same,
                uav_subresource: None,
                buffer_view_meta: Some(meta_same),
            }],
            &[],
            &mut scratch,
        );
        assert!(scratch.bda_changes.is_empty());
        assert_eq!(
            entry.slots.read().unwrap()[0],
            CpuDescriptorSlot::Shader(desc_same)
        );
        assert_eq!(entry.get_buffer_view_meta(0), Some(meta_same));
        assert_eq!(
            entry.buffer_bda_slots.read().unwrap().bucket_slots(bda_a),
            Some(vec![0u32])
        );
        assert_eq!(entry.last_synced.get(0), Some(20));

        // 3. Cross-bucket transition records the change and moves slot 0 from bucket 2 to bucket 3.
        record(
            &entry,
            null,
            true,
            &[ResolvedMirrorEntry {
                slot: 0,
                prev_w1: 20,
                packed_w1: 30,
                desc: desc_next,
                uav_subresource: None,
                buffer_view_meta: Some(meta_next),
            }],
            &[],
            &mut scratch,
        );
        assert_eq!(scratch.bda_changes.len(), 1);
        assert_eq!(
            entry.buffer_bda_slots.read().unwrap().bucket_slots(bda_a),
            None
        );
        assert_eq!(
            entry
                .buffer_bda_slots
                .read()
                .unwrap()
                .bucket_slots(bda_next_bucket),
            Some(vec![0u32])
        );
        assert_eq!(entry.get_buffer_view_meta(0), Some(meta_next));
        assert_eq!(entry.last_synced.get(0), Some(30));

        // 4. Clearing a buffer slot records the bucket removal and clears the index.
        record(
            &entry,
            null,
            true,
            &[],
            &[ClearedTokenCandidate {
                slot: 0,
                prev_w1: 30,
                judged_w1: 0,
            }],
            &mut scratch,
        );
        assert_eq!(scratch.bda_changes.len(), 1);
        assert!(entry.buffer_bda_slots.read().unwrap().is_empty());
        assert_eq!(entry.get_buffer_view_meta(0), None);
        assert_eq!(entry.last_synced.get(0), Some(0));
    }

    #[test]
    fn record_single_pass_collects_inserts_skips_oob_and_batches_last_synced() {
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
        let buf_desc = Descriptor::Buffer(BufferView::raw(bda, 32));
        let buf_meta = make_buf_meta(bda, 32, true);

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
            base_mip: 1,
            base_layer: 2,
            layer_count: 3,
        };

        // Pre-populate slot 2 as a buffer UAV to verify removal alongside inserts.
        entry.set_slot_tracked(2, CpuDescriptorSlot::Shader(buf_desc));
        entry.set_buffer_view_meta(2, Some(buf_meta));
        entry.set_last_synced_word(2, 77);

        let mut scratch = RecordScratch::default();
        // Include an out-of-bounds slot (99) carrying both side-table payloads; it must be skipped.
        record(
            &entry,
            null,
            true,
            &[
                ResolvedMirrorEntry {
                    slot: 0,
                    prev_w1: 0,
                    packed_w1: 101,
                    desc: tex_desc,
                    uav_subresource: Some(uav_sub),
                    buffer_view_meta: None,
                },
                ResolvedMirrorEntry {
                    slot: 1,
                    prev_w1: 0,
                    packed_w1: 102,
                    desc: buf_desc,
                    uav_subresource: None,
                    buffer_view_meta: Some(buf_meta),
                },
                ResolvedMirrorEntry {
                    slot: 99,
                    prev_w1: 0,
                    packed_w1: 999,
                    desc: tex_desc,
                    uav_subresource: Some(uav_sub),
                    buffer_view_meta: Some(buf_meta),
                },
            ],
            &[ClearedTokenCandidate {
                slot: 2,
                prev_w1: 77,
                judged_w1: 5,
            }],
            &mut scratch,
        );
        assert_eq!(scratch.uav_inserts, vec![(0, uav_sub)]);
        assert_eq!(scratch.buf_meta_inserts, vec![(1, buf_meta)]);
        assert_eq!(scratch.buf_remove_slots, vec![2]);
        assert_eq!(entry.get_uav_subresource(0), Some(uav_sub));
        assert_eq!(entry.get_buffer_view_meta(1), Some(buf_meta));
        assert_eq!(entry.get_buffer_view_meta(2), None);
        assert_eq!(entry.get_uav_subresource(99), None);
        assert_eq!(entry.get_buffer_view_meta(99), None);
        assert_eq!(entry.last_synced.get(0), Some(101));
        assert_eq!(entry.last_synced.get(1), Some(102));
        assert_eq!(entry.last_synced.get(2), Some(5));

        let uav_cap = scratch.uav_inserts.capacity();
        let buf_cap = scratch.buf_meta_inserts.capacity();
        record(
            &entry,
            null,
            true,
            &[ResolvedMirrorEntry {
                slot: 3,
                prev_w1: 0,
                packed_w1: 103,
                desc: Descriptor::Texture(tex_view),
                uav_subresource: None,
                buffer_view_meta: None,
            }],
            &[],
            &mut scratch,
        );
        assert!(scratch.uav_inserts.is_empty());
        assert!(scratch.buf_meta_inserts.is_empty());
        assert_eq!(scratch.uav_inserts.capacity(), uav_cap);
        assert_eq!(scratch.buf_meta_inserts.capacity(), buf_cap);
        assert_eq!(entry.last_synced.get(3), Some(103));
    }

    #[test]
    fn choose_single_pass_cleared_handles_mixed_empty_null_and_non_null() {
        let host: std::sync::Arc<dyn HostGpu> = std::sync::Arc::new(MockHost::new());
        let (entry, _host_heap) = make_test_heap(&host, 7);
        let null = Descriptor::Buffer(BufferView::raw(0, 0));
        let buf = host
            .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT))
            .expect("buf");
        let bda = host.buffer_address(buf).expect("bda");
        let buf_desc = Descriptor::Buffer(BufferView::raw(bda, 64));
        let uav_sub = UavTextureSubresource {
            base_mip: 0,
            base_layer: 0,
            layer_count: 1,
        };
        let buf_meta = make_buf_meta(bda, 64, false);

        // Slot 0: Empty -> already clear, advance last_synced.
        entry.set_last_synced_word(0, 10);
        // Slot 1: Shader(null), no meta -> already clear, advance last_synced.
        entry.set_slot_tracked(1, CpuDescriptorSlot::Shader(null));
        entry.set_last_synced_word(1, 20);
        // Slot 2: Shader(null) with uav_subresource -> kept.
        entry.set_slot_tracked(2, CpuDescriptorSlot::Shader(null));
        entry.set_uav_subresource(2, Some(uav_sub));
        entry.set_last_synced_word(2, 30);
        // Slot 3: Shader(null) with buffer_view_meta -> kept.
        entry.set_slot_tracked(3, CpuDescriptorSlot::Shader(null));
        entry.set_buffer_view_meta(3, Some(buf_meta));
        entry.set_last_synced_word(3, 40);
        // Slot 4: Shader(null) with both uav_subresource and buffer_view_meta -> kept.
        entry.set_slot_tracked(4, CpuDescriptorSlot::Shader(null));
        entry.set_uav_subresource(4, Some(uav_sub));
        entry.set_buffer_view_meta(4, Some(buf_meta));
        entry.set_last_synced_word(4, 50);
        // Slot 5: non-null Shader(buf) -> kept.
        entry.set_slot_tracked(5, CpuDescriptorSlot::Shader(buf_desc));
        entry.set_last_synced_word(5, 60);
        // Slot 6: last_synced already diverged from prev_w1 and judged_w1 -> undisturbed=false.
        entry.set_last_synced_word(6, 999);

        let mut resolved = Vec::new();
        let mut cleared = vec![
            ClearedTokenCandidate {
                slot: 0,
                prev_w1: 10,
                judged_w1: 11,
            },
            ClearedTokenCandidate {
                slot: 1,
                prev_w1: 20,
                judged_w1: 21,
            },
            ClearedTokenCandidate {
                slot: 2,
                prev_w1: 30,
                judged_w1: 0,
            },
            ClearedTokenCandidate {
                slot: 3,
                prev_w1: 40,
                judged_w1: 0,
            },
            ClearedTokenCandidate {
                slot: 4,
                prev_w1: 50,
                judged_w1: 0,
            },
            ClearedTokenCandidate {
                slot: 5,
                prev_w1: 60,
                judged_w1: 0,
            },
            ClearedTokenCandidate {
                slot: 6,
                prev_w1: 70,
                judged_w1: 0,
            },
        ];
        let (undisturbed, kept_resolved, kept_cleared, _, _) =
            choose(&entry, null, true, &mut resolved, &mut cleared);
        assert!(!undisturbed);
        assert_eq!(kept_resolved, 0);
        cleared.truncate(kept_cleared);
        assert_eq!(
            cleared.iter().map(|c| c.slot).collect::<Vec<_>>(),
            vec![2, 3, 4, 5]
        );
        assert_eq!(entry.last_synced.get(0), Some(11));
        assert_eq!(entry.last_synced.get(1), Some(21));
        assert_eq!(entry.last_synced.get(2), Some(30));
        assert_eq!(entry.last_synced.get(3), Some(40));
        assert_eq!(entry.last_synced.get(4), Some(50));
        assert_eq!(entry.last_synced.get(5), Some(60));
        assert_eq!(entry.last_synced.get(6), Some(999));

        // Verify out-of-bounds slot is treated as already clear without panicking.
        let mut oob = vec![ClearedTokenCandidate {
            slot: 99,
            prev_w1: 0,
            judged_w1: 0,
        }];
        let (undisturbed, _, kept_oob, _, _) = choose(&entry, null, true, &mut resolved, &mut oob);
        assert!(undisturbed);
        assert_eq!(kept_oob, 0);
    }

    #[test]
    fn write_runs_handles_more_than_32_and_more_than_256_scattered_runs() {
        for run_count in [64usize, 300usize, 600usize] {
            let host = BatchSpyHost::new(false);
            let heap = host
                .create_descriptor_heap(&DescriptorHeapDesc::new(
                    DescriptorKind::ShaderResourceView,
                    (run_count * 2) as u32,
                ))
                .expect("heap");
            let buffer = host
                .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT))
                .expect("buffer");
            let address = host.buffer_address(buffer).expect("address");
            let good = Descriptor::Buffer(BufferView::raw(address, 16));
            let mut items: Vec<(u32, Descriptor)> =
                (0..run_count).map(|i| ((i * 2) as u32, good)).collect();
            let expected_runs: Vec<(u32, usize)> =
                (0..run_count).map(|i| ((i * 2) as u32, 1)).collect();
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
            assert!(accepted, "run_count={run_count}");
            assert_eq!(kept_len, run_count, "run_count={run_count}");
            assert!(scratch.refused.is_empty(), "run_count={run_count}");
            assert_eq!(cost.host_writes, 1, "run_count={run_count}");
            assert_eq!(
                *host.batch_calls.lock().unwrap(),
                vec![(heap, expected_runs)],
                "run_count={run_count}"
            );
            assert!(host.single_calls.lock().unwrap().is_empty());
            assert_eq!(host.notified.lock().unwrap().len(), run_count);
        }
    }

    #[test]
    fn empty_side_table_guards_stay_synchronized_and_batch_written_ranges() {
        let host: std::sync::Arc<dyn HostGpu> = std::sync::Arc::new(MockHost::new());
        let (entry, _host_heap) = make_test_heap(&host, 128);
        let null = Descriptor::Buffer(BufferView::raw(0, 0));
        let buf = host
            .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT))
            .expect("buf");
        let bda = host.buffer_address(buf).expect("bda");
        let buf_desc = Descriptor::Buffer(BufferView::raw(bda, 64));
        let buf_meta = make_buf_meta(bda, 64, false);

        assert!(!entry.has_uav_subresources());
        assert!(!entry.has_buffer_view_meta());

        // Populating contiguous buffer descriptors without metadata keeps both side-table flags
        // false while batch-marking `written_slots`.
        let mut scratch = RecordScratch::default();
        let resolved: Vec<ResolvedMirrorEntry> = (0..70u32)
            .map(|slot| ResolvedMirrorEntry {
                slot,
                prev_w1: 0,
                packed_w1: u64::from(slot + 1),
                desc: buf_desc,
                uav_subresource: None,
                buffer_view_meta: None,
            })
            .collect();
        record(&entry, null, true, &resolved, &[], &mut scratch);
        assert!(!entry.has_uav_subresources());
        assert!(!entry.has_buffer_view_meta());
        assert!(
            entry
                .written_slots()
                .expect("tracker")
                .range_all_written(0, 70)
        );
        assert!(
            !entry
                .written_slots()
                .expect("tracker")
                .range_all_written(70, 1)
        );

        // Clearing those slots with empty side tables keeps both flags false.
        let cleared: Vec<ClearedTokenCandidate> = (0..70u32)
            .map(|slot| ClearedTokenCandidate {
                slot,
                prev_w1: u64::from(slot + 1),
                judged_w1: 0,
            })
            .collect();
        record(&entry, null, true, &[], &cleared, &mut scratch);
        assert!(!entry.has_uav_subresources());
        assert!(!entry.has_buffer_view_meta());

        // `choose` on `uses_last_synced = true` and `false` handles empty side tables accurately.
        let mut choose_resolved = Vec::new();
        let mut choose_cleared = vec![ClearedTokenCandidate {
            slot: 0,
            prev_w1: 0,
            judged_w1: 0,
        }];
        let (undisturbed, _, kept_cleared, _, _) = choose(
            &entry,
            null,
            true,
            &mut choose_resolved,
            &mut choose_cleared,
        );
        assert!(undisturbed);
        assert_eq!(kept_cleared, 0);
        let mut choose_cleared_untracked = vec![ClearedTokenCandidate {
            slot: 0,
            prev_w1: 0,
            judged_w1: 0,
        }];
        let (_, _, kept_untracked, _, _) = choose(
            &entry,
            null,
            false,
            &mut choose_resolved,
            &mut choose_cleared_untracked,
        );
        assert_eq!(kept_untracked, 0);

        // Inserting one `BufferViewMeta` flips `has_buffer_view_meta` to true, and clearing it
        // flips it back to false.
        record(
            &entry,
            null,
            true,
            &[ResolvedMirrorEntry {
                slot: 10,
                prev_w1: 0,
                packed_w1: 99,
                desc: buf_desc,
                uav_subresource: None,
                buffer_view_meta: Some(buf_meta),
            }],
            &[],
            &mut scratch,
        );
        assert!(entry.has_buffer_view_meta());
        assert!(!entry.has_uav_subresources());

        record(
            &entry,
            null,
            true,
            &[],
            &[ClearedTokenCandidate {
                slot: 10,
                prev_w1: 99,
                judged_w1: 0,
            }],
            &mut scratch,
        );
        assert!(!entry.has_buffer_view_meta());
        assert!(!entry.has_uav_subresources());
    }

    #[test]
    fn acquire_piece_order_matches_stripe_exclusion_for_partial_and_saturated_pieces() {
        let order = super::super::SlotOrder::default();
        let null = Descriptor::Buffer(BufferView::raw(0, 0));
        let make_res = |slot: u32| ResolvedMirrorEntry {
            slot,
            prev_w1: 0,
            packed_w1: 1,
            desc: null,
            uav_subresource: None,
            buffer_view_meta: None,
        };
        let make_clr = |slot: u32| ClearedTokenCandidate {
            slot,
            prev_w1: 1,
            judged_w1: 0,
        };

        // Partial stripes: blocks overlapping stripe 3 while leaving stripe 2 unblocked.
        let held_partial = acquire_piece_order(
            &order,
            &[make_res(5), make_res(6)],
            &[make_clr(3 * 64 + 10)],
        );
        let order_ref = &order;
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            // Disjoint stripe 2 proceeds immediately.
            let _free = order_ref.some(std::iter::once(2 * 64 + 1));
            drop(_free);
            // Overlapping stripe 3 waits until `held_partial` drops.
            scope.spawn(move || {
                started_tx.send(()).unwrap();
                let _g = order_ref.some(std::iter::once(3 * 64 + 10));
                let _ = done_tx.send(());
            });
            started_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("contender started");
            assert!(
                done_rx
                    .recv_timeout(std::time::Duration::from_millis(50))
                    .is_err(),
                "partial piece must block stripe 3"
            );
            drop(held_partial);
            done_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("contender proceeds after partial drop");
        });
        // Saturated piece covering all 64 stripes (early exit path) blocks a contending writer
        // on stripe 0 until released, then lets it proceed immediately.
        let all_res: Vec<ResolvedMirrorEntry> = (0..(64u32 * 64 + 512)).map(make_res).collect();
        let held_full = acquire_piece_order(&order, &all_res, &[]);
        let order_ref = &order;
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                started_tx.send(()).unwrap();
                let _g = order_ref.some(std::iter::once(63 * 64 + 7));
                let _ = done_tx.send(());
            });
            started_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("contender started");
            assert!(
                done_rx
                    .recv_timeout(std::time::Duration::from_millis(50))
                    .is_err(),
                "saturated piece must block stripe 63"
            );
            drop(held_full);
            done_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .expect("contender proceeds after drop");
        });

        // Empty input does not deadlock or panic.
        drop(acquire_piece_order(&order, &[], &[]));
    }

    #[test]
    fn commit_all_empty_and_thread_local_scratch_reuse_work_cleanly() {
        let host: std::sync::Arc<dyn HostGpu> = std::sync::Arc::new(BatchSpyHost::new_large());
        let (entry, host_heap) = make_test_heap(&host, 16);
        let null = Descriptor::Buffer(BufferView::raw(0, 0));
        let target = Target {
            host: &*host,
            host_heap,
            entry: &entry,
            null,
            uses_last_synced: true,
            timing: false,
        };
        let mut cost = DescriptorMirrorCost::default();
        let mut empty_resolved = Vec::new();
        let mut empty_cleared = Vec::new();
        let empty = target.commit_all(&mut empty_resolved, &mut empty_cleared, &mut cost);
        assert!(empty.undisturbed);
        assert_eq!(empty.mirrored, 0);
        assert_eq!(empty.cleared, 0);
        assert_eq!(cost.host_writes, 0);

        // Run `choose` on unsorted vs sorted inputs and verify returned sortedness flags.
        let mut unsorted_r = vec![
            ResolvedMirrorEntry {
                slot: 5,
                prev_w1: 0,
                packed_w1: 1,
                desc: null,
                uav_subresource: None,
                buffer_view_meta: None,
            },
            ResolvedMirrorEntry {
                slot: 2,
                prev_w1: 0,
                packed_w1: 2,
                desc: null,
                uav_subresource: None,
                buffer_view_meta: None,
            },
        ];
        let mut empty_c = Vec::new();
        let (_, kept_r, _, r_sorted, c_sorted) =
            choose(&entry, null, true, &mut unsorted_r, &mut empty_c);
        assert_eq!(kept_r, 2);
        assert!(!r_sorted);
        assert!(c_sorted);
        unsorted_r.reverse();
        let (_, kept_r, _, r_sorted, _) = choose(&entry, null, true, &mut unsorted_r, &mut empty_c);
        assert_eq!(kept_r, 2);
        assert!(r_sorted);
    }
}
