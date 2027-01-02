//! Shader descriptor writes and CPU/host descriptor-copy handlers.

use crate::heap::{
    BufferViewMeta, CpuDescriptorSlot, DeferredTextureViewReaper, DescriptorRegistry,
    HeapCpuBacking, HeapEntry, MAX_DESCRIPTOR_HEAP_DESCRIPTORS, ResolvedCpuDescriptor, SomeSlots,
    UavTextureSubresource, XboxCopyTokenSlot, apply_slot_map_run, is_token_word,
    snapshot_slot_map_range,
};
use crate::trace::{trace_device_slot, trace_xbox_copy_desc_sv};
use crate::types::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
};
use gantry_host_api::descriptor::{Descriptor, DescriptorCopy, DescriptorRange};
use gantry_host_api::resource::{TextureViewDesc, TextureViewDimension};
use gantry_host_api::{HostGpu, TextureViewId};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::Arc;

use super::super::{DeviceOrigin, DeviceState, ID3D12Device, is_active_device};

pub(in crate::device) fn write_shader_descriptor(
    state: &DeviceState,
    heap: &HeapEntry,
    slot: u32,
    desc: Descriptor,
) -> bool {
    write_shader_descriptor_full(state, heap, slot, desc, None, None)
}

pub(in crate::device) fn write_shader_descriptor_with_buffer_meta(
    state: &DeviceState,
    heap: &HeapEntry,
    slot: u32,
    desc: Descriptor,
    buf_meta: Option<BufferViewMeta>,
) -> bool {
    write_shader_descriptor_full(state, heap, slot, desc, None, buf_meta)
}

pub(in crate::device) fn write_shader_descriptor_with_uav_subresource(
    state: &DeviceState,
    heap: &HeapEntry,
    slot: u32,
    desc: Descriptor,
    uav_sub: Option<UavTextureSubresource>,
) -> bool {
    write_shader_descriptor_full(state, heap, slot, desc, uav_sub, None)
}

#[inline]
fn descriptor_kind_meta(desc: Descriptor) -> (Option<TextureViewId>, Option<u64>, bool) {
    match desc {
        Descriptor::Texture(view) | Descriptor::StorageTexture(view) => (Some(view), None, false),
        Descriptor::Buffer(view) => {
            let bda = (view.address != 0 && view.size != 0).then_some(view.address);
            (None, bda, true)
        }
        _ => (None, None, false),
    }
}

#[inline]
fn slot_kind_meta(slot: CpuDescriptorSlot) -> (Option<TextureViewId>, Option<u64>, bool) {
    match slot {
        CpuDescriptorSlot::Shader(desc) => descriptor_kind_meta(desc),
        _ => (None, None, false),
    }
}

fn write_shader_descriptor_full(
    state: &DeviceState,
    heap: &HeapEntry,
    slot: u32,
    desc: Descriptor,
    uav_sub: Option<UavTextureSubresource>,
    buf_meta: Option<BufferViewMeta>,
) -> bool {
    if slot >= heap.desc.num_descriptors {
        return false;
    }
    let Some(host_heap) = heap.host_heap_id() else {
        return false;
    };
    let is_xbox = state.device_origin == DeviceOrigin::Xbox;
    // Hold the shared scrub gate across token interning, host write, and mirror commit so a
    // concurrent `scrub_texture_views` cannot invalidate/scrub a view mid-write.
    let _scrub_guard = state.descriptors.lock_scrub_read();
    // Never publish or intern a retired texture view or a dead buffer device address.
    let (desc_view, desc_bda, _desc_is_buffer) = descriptor_kind_meta(desc);
    let is_retired = desc_view.is_some_and(|view| state.descriptors.is_texture_view_retired(view))
        || desc_bda.is_some_and(|bda| state.descriptors.is_buffer_bda_dead(bda));
    let (effective_desc, effective_uav_sub, effective_buf_meta, eff_view, eff_bda) = if is_retired {
        let Some(null_desc) = crate::heap::null_descriptor_for_heap(heap.desc.ty) else {
            return false;
        };
        (null_desc, None, None, None, None)
    } else {
        (desc, uav_sub, buf_meta, desc_view, desc_bda)
    };
    // Intern token BEFORE locking `heap.slots` to preserve strict lock order (`tokens` alone).
    let token_words = (is_xbox && !is_retired)
        .then(|| {
            state.descriptors.intern_xbox_token_with_meta(
                heap.desc.ty,
                effective_desc,
                effective_uav_sub,
                effective_buf_meta,
            )
        })
        .flatten();
    let _ordered = heap.order.some(std::iter::once(slot));
    if state
        .host
        .write_descriptors(host_heap, slot, &[effective_desc])
        .is_err()
    {
        return false;
    }
    state
        .host
        .descriptors_written(DescriptorRange::new(host_heap, slot, 1));
    let new_slot = CpuDescriptorSlot::Shader(effective_desc);
    let mut slots = heap.slots.write().unwrap_or_else(|p| p.into_inner());
    let Some(target) = slots.get_mut(slot as usize) else {
        return false;
    };
    let old_slot = *target;
    *target = new_slot;
    let (old_view, old_bda, old_is_buffer) = slot_kind_meta(old_slot);
    heap.mark_slot_written(slot);
    if old_view != eff_view {
        heap.track_texture_view_id_change(slot, old_view, eff_view);
    }
    if eff_bda.is_some() {
        state.descriptors.note_buffer_descriptor_present();
    }
    if old_bda != eff_bda {
        heap.track_buffer_bda_value_change(slot, old_bda, eff_bda);
    }
    // Invariant: side-table entries are paired with matching slot kinds under `SlotOrder`
    // (see `HeapEntry::set_uav_subresource` / `HeapEntry::set_buffer_view_meta`).
    if effective_uav_sub.is_some() || (old_view.is_some() && heap.has_uav_subresources()) {
        heap.set_uav_subresource(slot, effective_uav_sub);
    }
    if effective_buf_meta.is_some() || (old_is_buffer && heap.has_buffer_view_meta()) {
        heap.set_buffer_view_meta(slot, effective_buf_meta);
    }
    drop(slots);
    if is_xbox {
        let words = token_words.unwrap_or([0; 4]);
        let _ = state.descriptors.write_xbox_slot_token(heap, slot, words);
    }
    true
}

/// Maximum descriptor-copy ranges accepted per call.
///
/// Aligned with the per-heap descriptor safety cap so copies covering a maximum-size heap
/// (including one single-descriptor range per slot) are not rejected. Larger range arrays are
/// refused safely before dereferencing guest arrays.
const MAX_DESCRIPTOR_COPY_RANGES: u32 = MAX_DESCRIPTOR_HEAP_DESCRIPTORS;

/// Maximum total descriptors copied in one call (bounded snapshot/copy memory).
///
/// This is eight times the per-heap safety cap; a copy spanning more total descriptors across
/// many heaps hits this documented bounded implementation cap rather than allocating unbounded
/// memory.
const MAX_DESCRIPTOR_COPY_TOTAL: u64 = (MAX_DESCRIPTOR_HEAP_DESCRIPTORS as u64) * 8;

#[derive(Clone)]
struct DescriptorCopyRange {
    entry: Arc<HeapEntry>,
    start_slot: u32,
    count: u32,
}

#[cfg(not(test))]
pub(in crate::device) struct DescriptorCopyChunk {
    pub(in crate::device) dst_entry: Arc<HeapEntry>,
    pub(in crate::device) dst_slot: u32,
    pub(in crate::device) src_entry: Arc<HeapEntry>,
    pub(in crate::device) src_slot: u32,
    pub(in crate::device) count: u32,
}

#[cfg(test)]
pub(crate) struct DescriptorCopyChunk {
    pub(crate) dst_entry: Arc<HeapEntry>,
    pub(crate) dst_slot: u32,
    pub(crate) src_entry: Arc<HeapEntry>,
    pub(crate) src_slot: u32,
    pub(crate) count: u32,
}

struct PreparedDescriptorWrite {
    dst_entry: Arc<HeapEntry>,
    dst_slot: u32,
    replacement: CpuDescriptorSlot,
}

fn validate_copy_range(
    resolved: ResolvedCpuDescriptor,
    count: u32,
    heaps_type: u32,
    is_source: bool,
    device_origin: DeviceOrigin,
) -> Option<DescriptorCopyRange> {
    if heaps_type > D3D12_DESCRIPTOR_HEAP_TYPE_DSV {
        return None;
    }
    let entry = resolved.entry;
    if entry.desc.ty != heaps_type {
        return None;
    }
    if is_source
        && device_origin == DeviceOrigin::Windows
        && (entry.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) != 0
    {
        return None;
    }
    let end = resolved.slot.checked_add(count)?;
    if end > entry.desc.num_descriptors {
        return None;
    }
    Some(DescriptorCopyRange {
        entry,
        start_slot: resolved.slot,
        count,
    })
}

unsafe fn parse_copy_ranges(
    dev: &ID3D12Device,
    num_ranges: u32,
    starts: *const c_void,
    sizes: *const u32,
    heaps_type: u32,
    is_source: bool,
    total: &mut u64,
) -> Option<Vec<DescriptorCopyRange>> {
    if num_ranges > MAX_DESCRIPTOR_COPY_RANGES {
        return None;
    }
    if num_ranges == 0 {
        return Some(Vec::new());
    }
    if starts.is_null() || (starts as usize) % align_of::<D3D12_CPU_DESCRIPTOR_HANDLE>() != 0 {
        return None;
    }
    if !sizes.is_null() && (sizes as usize) % align_of::<u32>() != 0 {
        return None;
    }
    let mut ranges = Vec::new();
    ranges.try_reserve_exact(num_ranges as usize).ok()?;
    for i in 0..num_ranges {
        let idx = i as usize;
        // SAFETY: `starts` was checked non-null and aligned for `num_ranges` handles.
        let handle = unsafe {
            std::ptr::read_unaligned((starts as *const D3D12_CPU_DESCRIPTOR_HANDLE).add(idx))
        };
        let count = if sizes.is_null() {
            1
        } else {
            // SAFETY: `sizes` was checked non-null and aligned for `num_ranges` u32 values.
            unsafe { std::ptr::read_unaligned(sizes.add(idx)) }
        };
        let resolved = dev.state.descriptors.resolve_cpu_handle(handle)?;
        let range = validate_copy_range(
            resolved,
            count,
            heaps_type,
            is_source,
            dev.state.device_origin,
        )?;
        *total = total.checked_add(u64::from(count))?;
        if *total > MAX_DESCRIPTOR_COPY_TOTAL {
            return None;
        }
        ranges.push(range);
    }
    Some(ranges)
}

fn build_copy_chunks(
    dest: &[DescriptorCopyRange],
    src: &[DescriptorCopyRange],
    total: u64,
) -> Option<Vec<DescriptorCopyChunk>> {
    if total == 0 {
        return Some(Vec::new());
    }
    let cap = dest.len().checked_add(src.len())?;
    let mut chunks = Vec::new();
    chunks.try_reserve(cap).ok()?;
    let mut di = 0usize;
    let mut si = 0usize;
    let mut d_off = 0u32;
    let mut s_off = 0u32;
    let mut copied = 0u64;
    loop {
        while di < dest.len() && d_off >= dest[di].count {
            di += 1;
            d_off = 0;
        }
        while si < src.len() && s_off >= src[si].count {
            si += 1;
            s_off = 0;
        }
        if di >= dest.len() || si >= src.len() {
            break;
        }
        let d_rem = dest[di].count - d_off;
        let s_rem = src[si].count - s_off;
        let n = d_rem.min(s_rem);
        if n == 0 {
            return None;
        }
        let dst_slot = dest[di].start_slot.checked_add(d_off)?;
        let src_slot = src[si].start_slot.checked_add(s_off)?;
        let dst_end = dst_slot.checked_add(n)?;
        let src_end = src_slot.checked_add(n)?;
        if dst_end > dest[di].entry.desc.num_descriptors
            || src_end > src[si].entry.desc.num_descriptors
        {
            return None;
        }
        chunks.push(DescriptorCopyChunk {
            dst_entry: Arc::clone(&dest[di].entry),
            dst_slot,
            src_entry: Arc::clone(&src[si].entry),
            src_slot,
            count: n,
        });
        d_off = d_off.checked_add(n)?;
        s_off = s_off.checked_add(n)?;
        copied = copied.checked_add(u64::from(n))?;
        if copied > total {
            return None;
        }
    }
    if copied != total {
        return None;
    }
    Some(chunks)
}

fn snapshot_copy_sources(
    chunks: &[DescriptorCopyChunk],
    total: u64,
) -> Option<Vec<CpuDescriptorSlot>> {
    let total_usize = usize::try_from(total).ok()?;
    let mut snapshot = Vec::new();
    snapshot.try_reserve_exact(total_usize).ok()?;
    for chunk in chunks {
        let src_slots = chunk
            .src_entry
            .slots
            .read()
            .unwrap_or_else(|p| p.into_inner());
        let start = chunk.src_slot as usize;
        let end = start.checked_add(chunk.count as usize)?;
        let range = src_slots.get(start..end)?;
        let new_len = snapshot.len().checked_add(range.len())?;
        if new_len > total_usize {
            return None;
        }
        snapshot.extend_from_slice(range);
    }
    Some(snapshot)
}

#[cfg(not(test))]
pub(in crate::device) fn copy_host_descriptor_chunks(
    host: &dyn HostGpu,
    descriptors: &DescriptorRegistry,
    device_origin: DeviceOrigin,
    chunks: &[DescriptorCopyChunk],
    total: u64,
) -> bool {
    copy_host_descriptor_chunks_inner(host, descriptors, device_origin, chunks, total)
}

#[cfg(test)]
pub(crate) fn copy_host_descriptor_chunks(
    host: &dyn HostGpu,
    descriptors: &DescriptorRegistry,
    device_origin: DeviceOrigin,
    chunks: &[DescriptorCopyChunk],
    total: u64,
) -> bool {
    copy_host_descriptor_chunks_inner(host, descriptors, device_origin, chunks, total)
}

/// Hold the slots that `chunks` read and write. Until this drops no source changes between the
/// reading of its mirror and the copy on the host, and no other writer comes between the copy and
/// the record of it.
fn hold_copied_slots<'a>(chunks: &'a [DescriptorCopyChunk]) -> Vec<SomeSlots<'a>> {
    let mut heaps: Vec<&'a Arc<HeapEntry>> = Vec::new();
    for heap in chunks
        .iter()
        .flat_map(|chunk| [&chunk.src_entry, &chunk.dst_entry])
    {
        if !heaps.iter().any(|known| Arc::ptr_eq(known, heap)) {
            heaps.push(heap);
        }
    }
    heaps.sort_unstable_by_key(|heap| Arc::as_ptr(heap));
    let hold = |heap: &&'a Arc<HeapEntry>| {
        let heap: &'a Arc<HeapEntry> = heap;
        let read = chunks
            .iter()
            .filter(|chunk| Arc::ptr_eq(heap, &chunk.src_entry))
            .map(|chunk| (chunk.src_slot, chunk.count));
        let written = chunks
            .iter()
            .filter(|chunk| Arc::ptr_eq(heap, &chunk.dst_entry))
            .map(|chunk| (chunk.dst_slot, chunk.count));
        heap.order.ranges(read.chain(written))
    };
    heaps.iter().map(hold).collect()
}

/// Zero-allocation fastpath for single-slot shader descriptor copies (`CBV_SRV_UAV` / `SAMPLER`).
///
/// Mirrors the exact lock ordering (`scrub_gate` read -> `SlotOrder` -> `src_slots` / side tables
/// -> `tokens` -> `dst_slots` -> side tables -> Xbox token write), retired-view/dead-BDA
/// nullification, and `Empty` slot handling of [`copy_host_descriptor_chunks_inner`] without
/// allocating any temporary `Vec`s.
fn copy_single_shader_descriptor(
    host: &dyn HostGpu,
    descriptors: &DescriptorRegistry,
    device_origin: DeviceOrigin,
    dst_entry: &Arc<HeapEntry>,
    dst_slot: u32,
    src_entry: &Arc<HeapEntry>,
    src_slot: u32,
) -> bool {
    let is_xbox = device_origin == DeviceOrigin::Xbox;
    let is_untracked_owned_src = is_xbox
        && src_entry.last_synced.is_empty()
        && matches!(src_entry.cpu_backing, HeapCpuBacking::Owned(_));
    let mut cand_token_words: Option<[u64; 4]> = None;
    if is_xbox {
        if !is_untracked_owned_src {
            let (_, words) = descriptors.sync_copy_source_single(host, src_entry, src_slot);
            cand_token_words = words;
        }
        if (src_entry.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) != 0 {
            trace_xbox_copy_desc_sv(1);
        }
    }
    let same_slot = Arc::ptr_eq(src_entry, dst_entry) && src_slot == dst_slot;
    let mut did_untracked_sync = false;
    loop {
        let _scrub_guard = descriptors.lock_scrub_read();
        let (_ord_a, _ord_b);
        if Arc::ptr_eq(src_entry, dst_entry) {
            let pair = [src_slot, dst_slot];
            let slots = if same_slot { &pair[..1] } else { &pair[..] };
            _ord_a = src_entry.order.some(slots.iter().copied());
            _ord_b = None;
        } else if Arc::as_ptr(src_entry) < Arc::as_ptr(dst_entry) {
            _ord_a = src_entry.order.some(std::iter::once(src_slot));
            _ord_b = Some(dst_entry.order.some(std::iter::once(dst_slot)));
        } else {
            _ord_a = dst_entry.order.some(std::iter::once(dst_slot));
            _ord_b = Some(src_entry.order.some(std::iter::once(src_slot)));
        }
        let src_val = {
            let src_slots = src_entry.slots.read().unwrap_or_else(|p| p.into_inner());
            let Some(&val) = src_slots.get(src_slot as usize) else {
                return false;
            };
            val
        };
        let (src_view, src_bda, src_is_buffer) = slot_kind_meta(src_val);
        let uav_meta = (src_view.is_some() && src_entry.has_uav_subresources())
            .then(|| src_entry.get_uav_subresource(src_slot))
            .flatten();
        let buf_meta = (src_is_buffer && src_entry.has_buffer_view_meta())
            .then(|| src_entry.get_buffer_view_meta(src_slot))
            .flatten();
        let mut validated_token_words: Option<[u64; 4]> = None;
        if is_untracked_owned_src
            && let HeapCpuBacking::Owned(ref storage) = src_entry.cpu_backing
            && let Some(cell) = storage.get(src_slot as usize)
        {
            let words = cell.load_words();
            let coherent = if is_token_word(words[0]) {
                match src_val {
                    CpuDescriptorSlot::Shader(desc)
                        if descriptors.validate_xbox_token_matches(
                            words,
                            dst_entry.desc.ty,
                            desc,
                            uav_meta,
                            buf_meta,
                        ) =>
                    {
                        validated_token_words = Some(words);
                        true
                    }
                    _ => false,
                }
            } else {
                matches!(src_val, CpuDescriptorSlot::Empty)
                    || (crate::heap::null_descriptor_for_heap(src_entry.desc.ty)
                        .is_some_and(|nd| src_val == CpuDescriptorSlot::Shader(nd))
                        && uav_meta.is_none()
                        && buf_meta.is_none())
            };
            if !coherent && !did_untracked_sync {
                drop(_ord_b);
                drop(_ord_a);
                drop(_scrub_guard);
                let apart = crate::frame_cost::off_submit_sync();
                descriptors.sync_heap_range(host, src_entry, src_slot, 1, "copy_src");
                drop(apart);
                did_untracked_sync = true;
                continue;
            }
        }
        let is_retired = src_view.is_some_and(|view| descriptors.is_texture_view_retired(view))
            || src_bda.is_some_and(|bda| descriptors.is_buffer_bda_dead(bda));
        if same_slot && !is_retired {
            descriptors.record_copied_run_stats(1, 1);
            return true;
        }
        let (Some(dst_heap), Some(src_heap)) = (dst_entry.host_heap_id(), src_entry.host_heap_id())
        else {
            return false;
        };
        let null_desc = if is_retired {
            let Some(nd) = crate::heap::null_descriptor_for_heap(dst_entry.desc.ty) else {
                return false;
            };
            Some(nd)
        } else {
            None
        };
        if !is_retired {
            let copy = [DescriptorCopy::new(
                DescriptorRange::new(dst_heap, dst_slot, 1),
                DescriptorRange::new(src_heap, src_slot, 1),
            )];
            if host.copy_descriptors(&copy).is_err() {
                return false;
            }
            host.descriptors_written(DescriptorRange::new(dst_heap, dst_slot, 1));
        } else if let Some(nd) = null_desc
            && host.write_descriptors(dst_heap, dst_slot, &[nd]).is_ok()
        {
            host.descriptors_written(DescriptorRange::new(dst_heap, dst_slot, 1));
        }
        // Validate any pre-read source token words before locking `dst_entry.slots` to preserve
        // strict lock order (`tokens` -> `slots`), falling back to `intern_xbox_token_with_meta`
        // whenever validation fails.
        let token_words: Option<[u64; 4]> = if is_xbox {
            if is_retired {
                Some([0; 4])
            } else {
                match src_val {
                    CpuDescriptorSlot::Shader(desc) => {
                        if let Some(words) = validated_token_words {
                            Some(words)
                        } else if let Some(words) = cand_token_words
                            && descriptors.validate_xbox_token_matches(
                                words,
                                dst_entry.desc.ty,
                                desc,
                                uav_meta,
                                buf_meta,
                            )
                        {
                            Some(words)
                        } else {
                            Some(
                                descriptors
                                    .intern_xbox_token_with_meta(
                                        dst_entry.desc.ty,
                                        desc,
                                        uav_meta,
                                        buf_meta,
                                    )
                                    .unwrap_or([0; 4]),
                            )
                        }
                    }
                    CpuDescriptorSlot::Empty => Some([0; 4]),
                    _ => None,
                }
            }
        } else {
            None
        };
        let effective = if is_retired && let Some(nd) = null_desc {
            CpuDescriptorSlot::Shader(nd)
        } else {
            src_val
        };
        let eff_uav = (!is_retired).then_some(uav_meta).flatten();
        let eff_buf = (!is_retired).then_some(buf_meta).flatten();
        let eff_view = (!is_retired).then_some(src_view).flatten();
        let eff_bda = (!is_retired).then_some(src_bda).flatten();
        let mut dst_slots = dst_entry.slots.write().unwrap_or_else(|p| p.into_inner());
        let Some(target) = dst_slots.get_mut(dst_slot as usize) else {
            return false;
        };
        let old = *target;
        *target = effective;
        let (old_view, old_bda, old_is_buffer) = slot_kind_meta(old);
        if matches!(effective, CpuDescriptorSlot::Empty) {
            dst_entry.mark_slot_empty(dst_slot);
        } else {
            dst_entry.mark_slot_written(dst_slot);
        }
        if old_view != eff_view {
            dst_entry.track_texture_view_id_change(dst_slot, old_view, eff_view);
        }
        if eff_bda.is_some() {
            descriptors.note_buffer_descriptor_present();
        }
        if old_bda != eff_bda {
            dst_entry.track_buffer_bda_value_change(dst_slot, old_bda, eff_bda);
        }
        // Invariant: side-table entries are paired with matching slot kinds under `SlotOrder`
        // (see `HeapEntry::set_uav_subresource` / `HeapEntry::set_buffer_view_meta`).
        if eff_uav.is_some() || (old_view.is_some() && dst_entry.has_uav_subresources()) {
            dst_entry.set_uav_subresource(dst_slot, eff_uav);
        }
        if eff_buf.is_some() || (old_is_buffer && dst_entry.has_buffer_view_meta()) {
            dst_entry.set_buffer_view_meta(dst_slot, eff_buf);
        }
        drop(dst_slots);
        if let Some(words) = token_words {
            let _ = descriptors.write_xbox_slot_token(dst_entry, dst_slot, words);
        }
        descriptors.record_copied_run_stats(1, 1);
        return true;
    }
}

fn copy_host_descriptor_chunks_inner(
    host: &dyn HostGpu,
    descriptors: &DescriptorRegistry,
    device_origin: DeviceOrigin,
    chunks: &[DescriptorCopyChunk],
    total: u64,
) -> bool {
    if chunks.is_empty() {
        return true;
    }
    if chunks.len() == 1 && chunks[0].count == 1 {
        let chunk = &chunks[0];
        return copy_single_shader_descriptor(
            host,
            descriptors,
            device_origin,
            &chunk.dst_entry,
            chunk.dst_slot,
            &chunk.src_entry,
            chunk.src_slot,
        );
    }
    let is_xbox = device_origin == DeviceOrigin::Xbox;
    if is_xbox {
        let mut sv_copied = 0u64;
        let mut idx = 0usize;
        while idx < chunks.len() {
            let src_entry = &chunks[idx].src_entry;
            let src_start = chunks[idx].src_slot;
            let mut src_count = chunks[idx].count;
            idx += 1;
            while idx < chunks.len() {
                let next = &chunks[idx];
                let Some(expected) = src_start.checked_add(src_count) else {
                    break;
                };
                if !Arc::ptr_eq(src_entry, &next.src_entry) || next.src_slot != expected {
                    break;
                }
                let Some(combined) = src_count.checked_add(next.count) else {
                    break;
                };
                if src_start
                    .checked_add(combined)
                    .is_none_or(|end| end > src_entry.desc.num_descriptors)
                {
                    break;
                }
                src_count = combined;
                idx += 1;
            }
            // Mirror any raw-copied Xbox tokens in the source range before snapshotting or
            // copying so chained `Create*View -> memcpy -> CopyDescriptors*` stays coherent.
            let apart = crate::frame_cost::off_submit_sync();
            descriptors.sync_copy_source_range(host, src_entry, src_start, src_count);
            drop(apart);
            if (src_entry.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) != 0 {
                sv_copied = sv_copied.saturating_add(u64::from(src_count));
            }
        }
        if sv_copied > 0 {
            trace_xbox_copy_desc_sv(sv_copied);
        }
    }
    // Hold the shared scrub gate AFTER `sync_heap_range` completes (never nesting two read locks
    // on the same thread) across source snapshot, host copy, and destination mirror/token commit.
    let _scrub_guard = descriptors.lock_scrub_read();
    let (_single_ord_a, _single_ord_b, _multi_ord);
    if chunks.len() == 1 {
        let c = &chunks[0];
        if Arc::ptr_eq(&c.src_entry, &c.dst_entry) {
            _single_ord_a = Some(
                c.src_entry
                    .order
                    .ranges([(c.src_slot, c.count), (c.dst_slot, c.count)].into_iter()),
            );
            _single_ord_b = None;
        } else if Arc::as_ptr(&c.src_entry) < Arc::as_ptr(&c.dst_entry) {
            _single_ord_a = Some(
                c.src_entry
                    .order
                    .ranges(std::iter::once((c.src_slot, c.count))),
            );
            _single_ord_b = Some(
                c.dst_entry
                    .order
                    .ranges(std::iter::once((c.dst_slot, c.count))),
            );
        } else {
            _single_ord_a = Some(
                c.dst_entry
                    .order
                    .ranges(std::iter::once((c.dst_slot, c.count))),
            );
            _single_ord_b = Some(
                c.src_entry
                    .order
                    .ranges(std::iter::once((c.src_slot, c.count))),
            );
        }
        _multi_ord = None;
    } else {
        _single_ord_a = None;
        _single_ord_b = None;
        _multi_ord = Some(hold_copied_slots(chunks));
    }
    let Some(snapshot) = snapshot_copy_sources(chunks, total) else {
        return false;
    };
    let retired_flags = descriptors.filter_retired_slots(&snapshot);
    let mut uav_snapshot: Option<Vec<Option<UavTextureSubresource>>> = None;
    let mut buf_meta_snapshot: Option<Vec<Option<BufferViewMeta>>> = None;
    {
        let mut prefix = 0usize;
        for chunk in chunks {
            if !snapshot_slot_map_range(
                &chunk.src_entry.uav_subresources,
                chunk.src_slot,
                chunk.count,
                prefix,
                snapshot.len(),
                &mut uav_snapshot,
            ) || !snapshot_slot_map_range(
                &chunk.src_entry.buffer_view_meta,
                chunk.src_slot,
                chunk.count,
                prefix,
                snapshot.len(),
                &mut buf_meta_snapshot,
            ) {
                return false;
            }
            prefix += chunk.count as usize;
        }
    }
    if retired_flags.is_none() && chunks.len() == 1 {
        let chunk = &chunks[0];
        let (Some(dst_heap), Some(src_heap)) = (
            chunk.dst_entry.host_heap_id(),
            chunk.src_entry.host_heap_id(),
        ) else {
            return false;
        };
        let single_copy = [DescriptorCopy::new(
            DescriptorRange::new(dst_heap, chunk.dst_slot, chunk.count),
            DescriptorRange::new(src_heap, chunk.src_slot, chunk.count),
        )];
        if host.copy_descriptors(&single_copy).is_err() {
            return false;
        }
    } else {
        let mut copies = Vec::new();
        if let Some(ref retired) = retired_flags {
            let mut cursor = 0usize;
            for chunk in chunks {
                let (Some(dst_heap), Some(src_heap)) = (
                    chunk.dst_entry.host_heap_id(),
                    chunk.src_entry.host_heap_id(),
                ) else {
                    return false;
                };
                let count = chunk.count as usize;
                let Some(slice_end) = cursor.checked_add(count) else {
                    return false;
                };
                let Some(mask) = retired.get(cursor..slice_end) else {
                    return false;
                };
                let mut i = 0usize;
                while i < count {
                    if mask[i] {
                        i += 1;
                        continue;
                    }
                    let run_start = i;
                    while i < count && !mask[i] {
                        i += 1;
                    }
                    let run_len = (i - run_start) as u32;
                    copies.push(DescriptorCopy::new(
                        DescriptorRange::new(dst_heap, chunk.dst_slot + run_start as u32, run_len),
                        DescriptorRange::new(src_heap, chunk.src_slot + run_start as u32, run_len),
                    ));
                }
                cursor = slice_end;
            }
        } else {
            if copies.try_reserve_exact(chunks.len()).is_err() {
                return false;
            }
            for chunk in chunks {
                let (Some(dst_heap), Some(src_heap)) = (
                    chunk.dst_entry.host_heap_id(),
                    chunk.src_entry.host_heap_id(),
                ) else {
                    return false;
                };
                copies.push(DescriptorCopy::new(
                    DescriptorRange::new(dst_heap, chunk.dst_slot, chunk.count),
                    DescriptorRange::new(src_heap, chunk.src_slot, chunk.count),
                ));
            }
        }
        if !copies.is_empty() && host.copy_descriptors(&copies).is_err() {
            return false;
        }
    }
    let mut chunk_idx = 0usize;
    let mut cursor = 0usize;
    let mut copied_runs = 0u64;
    let mut copied_slots = 0u64;
    while chunk_idx < chunks.len() {
        let run_start_chunk = chunk_idx;
        let run_cursor = cursor;
        let dst_entry = &chunks[run_start_chunk].dst_entry;
        let dst_start = chunks[run_start_chunk].dst_slot;
        let mut run_count = chunks[run_start_chunk].count;
        chunk_idx += 1;
        while chunk_idx < chunks.len() {
            let next = &chunks[chunk_idx];
            let Some(expected_dst) = dst_start.checked_add(run_count) else {
                break;
            };
            if !Arc::ptr_eq(dst_entry, &next.dst_entry) || next.dst_slot != expected_dst {
                break;
            }
            let Some(combined) = run_count.checked_add(next.count) else {
                break;
            };
            if dst_start
                .checked_add(combined)
                .is_none_or(|end| end > dst_entry.desc.num_descriptors)
            {
                break;
            }
            run_count = combined;
            chunk_idx += 1;
        }
        let run_chunks = &chunks[run_start_chunk..chunk_idx];
        let run_count_usize = run_count as usize;
        let Some(run_end_cursor) = run_cursor.checked_add(run_count_usize) else {
            return false;
        };
        let Some(run_src_slice) = snapshot.get(run_cursor..run_end_cursor) else {
            return false;
        };
        let Some(dst_end_slot) = dst_start.checked_add(run_count) else {
            return false;
        };
        if dst_end_slot > dst_entry.desc.num_descriptors {
            return false;
        }
        let start = dst_start as usize;
        let Some(end) = start.checked_add(run_count_usize) else {
            return false;
        };
        let run_retired = retired_flags
            .as_ref()
            .and_then(|flags| flags.get(run_cursor..run_end_cursor));
        let has_retired = run_retired.is_some_and(|m| m.iter().any(|&r| r));
        let null_desc = if has_retired {
            let Some(null_desc) = crate::heap::null_descriptor_for_heap(dst_entry.desc.ty) else {
                return false;
            };
            Some(null_desc)
        } else {
            None
        };
        // Emit host notifications and retired null overwrites per chunk in exact chunk order.
        let mut chunk_off = 0usize;
        for chunk in run_chunks {
            let c_len = chunk.count as usize;
            let chunk_retired = run_retired.and_then(|m| m.get(chunk_off..chunk_off + c_len));
            let chunk_has_retired = chunk_retired.is_some_and(|m| m.iter().any(|&r| r));
            if !chunk_has_retired {
                if let Some(dst_heap) = chunk.dst_entry.host_heap_id() {
                    host.descriptors_written(DescriptorRange::new(
                        dst_heap,
                        chunk.dst_slot,
                        chunk.count,
                    ));
                }
            } else if let (Some(dst_heap), Some(mask), Some(null_desc)) =
                (chunk.dst_entry.host_heap_id(), chunk_retired, null_desc)
            {
                // Notify host for copied live sub-ranges and overwrite retired sub-ranges with
                // null so no retired TextureViewId is copied host-to-host or exposed to dst (#1089).
                let mut i = 0usize;
                while i < c_len {
                    let is_ret = mask[i];
                    let sub_start = i;
                    while i < c_len && mask[i] == is_ret {
                        i += 1;
                    }
                    let sub_len = (i - sub_start) as u32;
                    let sub_dst = chunk.dst_slot + sub_start as u32;
                    if is_ret {
                        let nulls = vec![null_desc; sub_len as usize];
                        if host.write_descriptors(dst_heap, sub_dst, &nulls).is_ok() {
                            host.descriptors_written(DescriptorRange::new(
                                dst_heap, sub_dst, sub_len,
                            ));
                        } else {
                            for off in 0..sub_len {
                                let s = sub_dst + off;
                                if host.write_descriptors(dst_heap, s, &[null_desc]).is_ok() {
                                    host.descriptors_written(DescriptorRange::new(dst_heap, s, 1));
                                }
                            }
                        }
                    } else {
                        host.descriptors_written(DescriptorRange::new(dst_heap, sub_dst, sub_len));
                    }
                }
            }
            chunk_off += c_len;
        }
        if run_count > 0 {
            let uav_run = uav_snapshot
                .as_deref()
                .and_then(|u| u.get(run_cursor..run_end_cursor));
            let buf_meta_run = buf_meta_snapshot
                .as_deref()
                .and_then(|b| b.get(run_cursor..run_end_cursor));
            // Resolve/intern all Xbox tokens for this contiguous destination run BEFORE locking
            // `dst_entry.slots` to preserve strict lock order (`tokens` -> `slots`).
            let token_words = if is_xbox {
                let mut inputs = Vec::new();
                if inputs.try_reserve_exact(run_count_usize).is_err() {
                    return false;
                }
                for (i, slot_val) in run_src_slice.iter().enumerate() {
                    if run_retired.is_some_and(|m| m[i]) {
                        inputs.push(XboxCopyTokenSlot::Zero);
                        continue;
                    }
                    match *slot_val {
                        CpuDescriptorSlot::Shader(desc) => {
                            let uav_sub = uav_run.and_then(|u| u[i]);
                            let buf_meta = buf_meta_run.and_then(|b| b[i]);
                            inputs.push(XboxCopyTokenSlot::Descriptor {
                                desc,
                                uav_subresource: uav_sub,
                                buffer_view_meta: buf_meta,
                            });
                        }
                        CpuDescriptorSlot::Empty => inputs.push(XboxCopyTokenSlot::Zero),
                        _ => inputs.push(XboxCopyTokenSlot::Skip),
                    }
                }
                let Some(words) = descriptors.intern_xbox_token_batch(dst_entry.desc.ty, &inputs)
                else {
                    return false;
                };
                Some(words)
            } else {
                None
            };
            let mut dst_slots = dst_entry.slots.write().unwrap_or_else(|p| p.into_inner());
            let Some(dst_slice) = dst_slots.get_mut(start..end) else {
                return false;
            };
            let mut index_guard = None;
            let mut bda_changes: Vec<(u32, Option<u64>, Option<u64>)> = Vec::new();
            let mut saw_buffer_bda = false;
            for (i, (dst, &src)) in dst_slice.iter_mut().zip(run_src_slice.iter()).enumerate() {
                let effective = if run_retired.is_some_and(|m| m[i])
                    && let Some(nd) = null_desc
                {
                    CpuDescriptorSlot::Shader(nd)
                } else {
                    src
                };
                let old = *dst;
                *dst = effective;
                let dst_slot = dst_start + i as u32;
                if matches!(effective, CpuDescriptorSlot::Empty) {
                    dst_entry.mark_slot_empty(dst_slot);
                } else {
                    dst_entry.mark_slot_written(dst_slot);
                }
                let (old_view, old_bda, _) = slot_kind_meta(old);
                let (new_view, new_bda, _) = slot_kind_meta(effective);
                if old_view != new_view {
                    let index = index_guard.get_or_insert_with(|| {
                        dst_entry
                            .texture_view_slots
                            .write()
                            .unwrap_or_else(|p| p.into_inner())
                    });
                    crate::heap::apply_texture_view_slot_change(
                        index, dst_slot, old_view, new_view,
                    );
                }
                if new_bda.is_some() {
                    saw_buffer_bda = true;
                }
                if old_bda != new_bda {
                    bda_changes.push((dst_slot, old_bda, new_bda));
                }
            }
            drop(index_guard);
            if !bda_changes.is_empty() {
                let mut index = dst_entry
                    .buffer_bda_slots
                    .write()
                    .unwrap_or_else(|p| p.into_inner());
                index.apply_changes(&bda_changes);
            }
            if saw_buffer_bda {
                descriptors.note_buffer_descriptor_present();
            }
            let _ = apply_slot_map_run(
                &dst_entry.uav_subresources,
                dst_start,
                run_count,
                uav_run,
                run_retired,
            );
            if apply_slot_map_run(
                &dst_entry.buffer_view_meta,
                dst_start,
                run_count,
                buf_meta_run,
                run_retired,
            ) {
                dst_entry.clear_reconciled_shadow_gen_preserving_patched();
            }
            drop(dst_slots);
            if let Some(ref words) = token_words {
                descriptors.write_xbox_slot_tokens_run(dst_entry, dst_start, words);
            }
            copied_runs = copied_runs.saturating_add(1);
            copied_slots = copied_slots.saturating_add(u64::from(run_count));
        }
        cursor = run_end_cursor;
    }
    if copied_slots > 0 || copied_runs > 0 {
        descriptors.record_copied_run_stats(copied_slots, copied_runs);
    }
    cursor == snapshot.len()
}

fn destroy_texture_views(host: &dyn HostGpu, views: &[TextureViewId]) {
    for &view in views {
        host.destroy_texture_view(view);
    }
}

fn copy_cpu_view_descriptor_chunks(
    host: &dyn HostGpu,
    reaper: &DeferredTextureViewReaper,
    chunks: &[DescriptorCopyChunk],
    heaps_type: u32,
    total: u64,
) -> bool {
    if chunks.is_empty() {
        return true;
    }
    let Ok(total_usize) = usize::try_from(total) else {
        return false;
    };
    let Some(snapshot) = snapshot_copy_sources(chunks, total) else {
        return false;
    };
    let mut writes = Vec::new();
    if writes.try_reserve_exact(total_usize).is_err() {
        return false;
    }
    let mut old_views = Vec::new();
    if old_views.try_reserve_exact(total_usize).is_err() {
        return false;
    }
    let mut prepared_views = Vec::new();
    if prepared_views.try_reserve_exact(total_usize).is_err() {
        return false;
    }
    let mut cursor = 0usize;
    for chunk in chunks {
        let count = chunk.count as usize;
        let Some(slice_end) = cursor.checked_add(count) else {
            destroy_texture_views(host, &prepared_views);
            return false;
        };
        let Some(src_slice) = snapshot.get(cursor..slice_end) else {
            destroy_texture_views(host, &prepared_views);
            return false;
        };
        for (offset, slot) in src_slice.iter().enumerate() {
            let Some(dst_slot) = chunk.dst_slot.checked_add(offset as u32) else {
                destroy_texture_views(host, &prepared_views);
                return false;
            };
            if dst_slot >= chunk.dst_entry.desc.num_descriptors {
                destroy_texture_views(host, &prepared_views);
                return false;
            }
            let replacement = match *slot {
                CpuDescriptorSlot::Empty => CpuDescriptorSlot::Empty,
                CpuDescriptorSlot::NullRtv if heaps_type == D3D12_DESCRIPTOR_HEAP_TYPE_RTV => {
                    CpuDescriptorSlot::NullRtv
                }
                CpuDescriptorSlot::NullDsv if heaps_type == D3D12_DESCRIPTOR_HEAP_TYPE_DSV => {
                    CpuDescriptorSlot::NullDsv
                }
                CpuDescriptorSlot::Rtv {
                    texture,
                    format,
                    width,
                    height,
                    mip,
                    ..
                } if heaps_type == D3D12_DESCRIPTOR_HEAP_TYPE_RTV => {
                    let Ok(view) = host.create_texture_view(
                        &TextureViewDesc::level_zero(texture, format).with_mips(mip, 1),
                    ) else {
                        destroy_texture_views(host, &prepared_views);
                        return false;
                    };
                    prepared_views.push(view);
                    CpuDescriptorSlot::Rtv {
                        view,
                        texture,
                        format,
                        width,
                        height,
                        mip,
                    }
                }
                CpuDescriptorSlot::Dsv {
                    texture,
                    format,
                    mip,
                    base_layer,
                    layer_count,
                    res_dxgi_fmt,
                    res_flags,
                    ..
                } if heaps_type == D3D12_DESCRIPTOR_HEAP_TYPE_DSV => {
                    let mut view_desc =
                        TextureViewDesc::level_zero(texture, format).with_mips(mip, 1);
                    view_desc.base_layer = base_layer;
                    view_desc.layer_count = layer_count;
                    if layer_count > 1 {
                        view_desc.dimension = TextureViewDimension::D2Array;
                    }
                    let Ok(view) = host.create_texture_view(&view_desc) else {
                        destroy_texture_views(host, &prepared_views);
                        return false;
                    };
                    prepared_views.push(view);
                    CpuDescriptorSlot::Dsv {
                        view,
                        texture,
                        format,
                        mip,
                        base_layer,
                        layer_count,
                        res_dxgi_fmt,
                        res_flags,
                    }
                }
                _ => {
                    destroy_texture_views(host, &prepared_views);
                    return false;
                }
            };
            writes.push(PreparedDescriptorWrite {
                dst_entry: Arc::clone(&chunk.dst_entry),
                dst_slot,
                replacement,
            });
        }
        cursor = slice_end;
    }
    if cursor != snapshot.len() || writes.len() != total_usize {
        destroy_texture_views(host, &prepared_views);
        return false;
    }
    let mut write_idx = 0usize;
    let mut copied_runs = 0u64;
    let mut copied_slots = 0u64;
    while write_idx < writes.len() {
        let run_start = write_idx;
        let dst_entry = &writes[run_start].dst_entry;
        let mut expected_slot = writes[run_start].dst_slot;
        write_idx += 1;
        while write_idx < writes.len() {
            let Some(next_slot) = expected_slot.checked_add(1) else {
                break;
            };
            let next = &writes[write_idx];
            if !Arc::ptr_eq(dst_entry, &next.dst_entry) || next.dst_slot != next_slot {
                break;
            }
            expected_slot = next_slot;
            write_idx += 1;
        }
        let mut stale_views = Vec::new();
        {
            let mut dst_slots = dst_entry.slots.write().unwrap_or_else(|p| p.into_inner());
            for write in &writes[run_start..write_idx] {
                let Some(target) = dst_slots.get_mut(write.dst_slot as usize) else {
                    if let CpuDescriptorSlot::Rtv { view, .. }
                    | CpuDescriptorSlot::Dsv { view, .. } = write.replacement
                    {
                        stale_views.push(view);
                    }
                    continue;
                };
                if let CpuDescriptorSlot::Rtv { view, .. } | CpuDescriptorSlot::Dsv { view, .. } =
                    *target
                {
                    old_views.push(view);
                }
                *target = write.replacement;
            }
        }
        destroy_texture_views(host, &stale_views);
        copied_runs = copied_runs.saturating_add(1);
        copied_slots = copied_slots.saturating_add((write_idx - run_start) as u64);
    }
    reaper.retire_batch(&old_views);
    crate::frame_cost::add_descriptor_copy(copied_slots, copied_runs);
    true
}

fn copy_descriptor_ranges(
    dev: &ID3D12Device,
    heaps_type: u32,
    dest: &[DescriptorCopyRange],
    src: &[DescriptorCopyRange],
    total: u64,
) {
    if total == 0 {
        return;
    }
    let Some(chunks) = build_copy_chunks(dest, src, total) else {
        return;
    };
    if chunks.is_empty() {
        return;
    }
    match heaps_type {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => {
            let _ = copy_host_descriptor_chunks(
                &*dev.state.host,
                &dev.state.descriptors,
                dev.state.device_origin,
                &chunks,
                total,
            );
        }
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV | D3D12_DESCRIPTOR_HEAP_TYPE_DSV => {
            let _ = copy_cpu_view_descriptor_chunks(
                &*dev.state.host,
                &dev.state.deferred_view_reaper,
                &chunks,
                heaps_type,
                total,
            );
        }
        _ => {}
    }
}

nyxia_guest_fn! {
pub(in crate::device) unsafe extern "win64" fn dev_copy_descriptors(
    this: *mut c_void,
    num_dest_ranges: u32,
    dest_range_starts: *const c_void,
    dest_range_sizes: *const u32,
    num_src_ranges: u32,
    src_range_starts: *const c_void,
    src_range_sizes: *const u32,
    heaps_type: u32,
) {
    trace_device_slot(23, "CopyDescriptors", this);
    if !is_active_device(this) {
        return;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered device pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    if heaps_type > D3D12_DESCRIPTOR_HEAP_TYPE_DSV {
        return;
    }
    let mut dest_total = 0u64;
    let mut src_total = 0u64;
    // SAFETY: `parse_copy_ranges` validates count caps, pointer presence/alignment, and reads
    // only within the validated range counts.
    let Some(dest_ranges) = (unsafe {
        parse_copy_ranges(
            dev,
            num_dest_ranges,
            dest_range_starts,
            dest_range_sizes,
            heaps_type,
            false,
            &mut dest_total,
        )
    }) else {
        return;
    };
    // SAFETY: Same as destination range parsing.
    let Some(src_ranges) = (unsafe {
        parse_copy_ranges(
            dev,
            num_src_ranges,
            src_range_starts,
            src_range_sizes,
            heaps_type,
            true,
            &mut src_total,
        )
    }) else {
        return;
    };
    if dest_total != src_total {
        return;
    }
    copy_descriptor_ranges(dev, heaps_type, &dest_ranges, &src_ranges, dest_total);
}
}

nyxia_guest_fn! {
pub(in crate::device) unsafe extern "win64" fn dev_copy_descriptors_simple(
    this: *mut c_void,
    num_descriptors: u32,
    dest_range_start: D3D12_CPU_DESCRIPTOR_HANDLE,
    src_range_start: D3D12_CPU_DESCRIPTOR_HANDLE,
    heaps_type: u32,
) {
    trace_device_slot(24, "CopyDescriptorsSimple", this);
    if !is_active_device(this) {
        return;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered device pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    if heaps_type > D3D12_DESCRIPTOR_HEAP_TYPE_DSV {
        return;
    }
    if num_descriptors == 0 || u64::from(num_descriptors) > MAX_DESCRIPTOR_COPY_TOTAL {
        return;
    }
    let Some(dst_resolved) = dev.state.descriptors.resolve_cpu_handle(dest_range_start) else {
        return;
    };
    let Some(src_resolved) = dev.state.descriptors.resolve_cpu_handle(src_range_start) else {
        return;
    };
    let Some(dst_range) = validate_copy_range(
        dst_resolved,
        num_descriptors,
        heaps_type,
        false,
        dev.state.device_origin,
    ) else {
        return;
    };
    let Some(src_range) = validate_copy_range(
        src_resolved,
        num_descriptors,
        heaps_type,
        true,
        dev.state.device_origin,
    ) else {
        return;
    };
    if num_descriptors == 1
        && matches!(
            heaps_type,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        )
    {
        let _ = copy_single_shader_descriptor(
            &*dev.state.host,
            &dev.state.descriptors,
            dev.state.device_origin,
            &dst_range.entry,
            dst_range.start_slot,
            &src_range.entry,
            src_range.start_slot,
        );
        return;
    }
    let chunk = DescriptorCopyChunk {
        dst_entry: dst_range.entry,
        dst_slot: dst_range.start_slot,
        src_entry: src_range.entry,
        src_slot: src_range.start_slot,
        count: num_descriptors,
    };
    let total = u64::from(num_descriptors);
    match heaps_type {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => {
            let _ = copy_host_descriptor_chunks(
                &*dev.state.host,
                &dev.state.descriptors,
                dev.state.device_origin,
                std::slice::from_ref(&chunk),
                total,
            );
        }
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV | D3D12_DESCRIPTOR_HEAP_TYPE_DSV => {
            let _ = copy_cpu_view_descriptor_chunks(
                &*dev.state.host,
                &dev.state.deferred_view_reaper,
                std::slice::from_ref(&chunk),
                heaps_type,
                total,
            );
        }
        _ => {}
    }
}
}

#[cfg(test)]
mod single_slot_copy_tests {
    use super::*;
    use crate::heap::{
        DESCRIPTOR_HANDLE_INCREMENT, HeapCpuBacking, new_test_heap_entry,
        try_alloc_descriptor_heap_storage,
    };
    use crate::placement::PlacementBacking;
    use crate::types::D3D12_DESCRIPTOR_HEAP_DESC;
    use gantry_host_api::descriptor::{BufferView, DescriptorHeapDesc, DescriptorKind};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{BufferDesc, BufferUsage, Format, TextureDesc, TextureUsage};
    use std::collections::HashSet;
    use std::sync::RwLock;
    use std::sync::atomic::{AtomicU64, AtomicUsize};

    struct TestPinner(usize, usize);
    struct TestPin;
    impl crate::exports::GuestMemoryPin for TestPin {}
    impl crate::exports::GuestMemoryPinner for TestPinner {
        fn pin_readable(
            &self,
            addr: usize,
            size: usize,
        ) -> Option<Box<dyn crate::exports::GuestMemoryPin>> {
            let end = addr.checked_add(size)?;
            (addr >= self.0 && end <= self.0 + self.1)
                .then(|| Box::new(TestPin) as Box<dyn crate::exports::GuestMemoryPin>)
        }
        fn pin_writable(
            &self,
            addr: usize,
            size: usize,
        ) -> Option<Box<dyn crate::exports::GuestMemoryPin>> {
            self.pin_readable(addr, size)
        }
    }

    fn make_placed_heap(host: &Arc<dyn HostGpu>, count: u32, address: usize) -> Arc<HeapEntry> {
        let host_heap = host
            .create_descriptor_heap(&DescriptorHeapDesc {
                kind: DescriptorKind::ShaderResourceView,
                count,
                shader_visible: true,
            })
            .expect("host heap");
        Arc::new(HeapEntry {
            order: crate::heap::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: count,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: Some(Arc::new(
                crate::host_handle::OwnedDescriptorHeap::new_detached(Arc::clone(host), host_heap),
            )),
            slots: RwLock::new(vec![CpuDescriptorSlot::Empty; count as usize]),
            texture_view_slots: Default::default(),
            buffer_bda_slots: Default::default(),
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: vec![0u64; count as usize].into(),
            cpu_backing: HeapCpuBacking::Placed(PlacementBacking {
                address,
                byte_len: count as usize * DESCRIPTOR_HANDLE_INCREMENT,
            }),
            com_ptr: AtomicUsize::new(0),
            tracking: Default::default(),
        })
    }

    fn read_words(storage: &[crate::heap::CpuDescriptorSlotStorage], slot: usize) -> [u64; 4] {
        // SAFETY: `CpuDescriptorSlotStorage` is `#[repr(C, align(32))]` wrapping `[AtomicU64; 4]`,
        // and no concurrent writer is active during test assertions.
        unsafe { *storage.as_ptr().cast::<[u64; 4]>().add(slot) }
    }

    fn make_texture_view(host: &dyn HostGpu) -> TextureViewId {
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
        host.create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
            .expect("view")
    }

    #[test]
    fn single_slot_copy_covers_same_cross_heap_self_uav_bufmeta_empty_and_retired() {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let reg = DescriptorRegistry::new();
        let (dst_backing, _) = try_alloc_descriptor_heap_storage(8).expect("dst backing");
        let dst_base = dst_backing.as_ptr() as usize;
        let (src_backing, _) = try_alloc_descriptor_heap_storage(8).expect("src backing");
        let src_base = src_backing.as_ptr() as usize;
        // Cover only `dst_backing` so Xbox `sync_copy_source_range` on `src_placed` leaves
        // intentionally seeded retired/dead mirror slots intact for direct nullification testing.
        reg.set_memory_hooks(
            None,
            Some(Arc::new(TestPinner(
                dst_base,
                8 * DESCRIPTOR_HANDLE_INCREMENT,
            ))),
        );

        let a = new_test_heap_entry(&host, 8);
        let b = new_test_heap_entry(&host, 8);
        let dst_placed = make_placed_heap(&host, 8, dst_base);
        let src_placed = make_placed_heap(&host, 8, src_base);
        reg.try_insert(Arc::clone(&a)).expect("a");
        reg.try_insert(Arc::clone(&b)).expect("b");
        reg.try_insert(Arc::clone(&dst_placed)).expect("dst");
        reg.try_insert(Arc::clone(&src_placed)).expect("src");

        let view_live = make_texture_view(&*host);
        let view_uav = make_texture_view(&*host);
        let view_retired = make_texture_view(&*host);
        let buf = host
            .create_buffer(&BufferDesc::new(
                512,
                BufferUsage {
                    constant: true,
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            ))
            .expect("buf");
        let bda = host.buffer_address(buf).expect("bda");
        let dead_buf = host
            .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT))
            .expect("dead");
        let dead_bda = host.buffer_address(dead_buf).expect("dead bda");

        let uav_sub = UavTextureSubresource {
            base_mip: 0,
            base_layer: 2,
            layer_count: 1,
        };
        let buf_meta = BufferViewMeta {
            slab_id: Some(buf),
            slab_offset: 64,
            size: 128,
            stride: 0,
            format: None,
            is_uav: true,
            is_rtas: false,
            guest_va: 0x4000_0000,
            guest_host_bda: bda,
            currently_shadow: false,
        };
        let buf_desc = Descriptor::Buffer(BufferView::raw(bda, 128));
        let uav_desc = Descriptor::StorageTexture(view_uav);
        let tex_desc = Descriptor::Texture(view_live);
        let null_slot = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)));

        // Cross-heap Windows copies in both pointer orders (`a -> b` and `b -> a`).
        a.set_slot_tracked(0, CpuDescriptorSlot::Shader(uav_desc));
        a.set_uav_subresource(0, Some(uav_sub));
        let before = reg.write_test_counters();
        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Windows,
            &b,
            3,
            &a,
            0,
        ));
        let after = reg.write_test_counters();
        assert_eq!((after.2 - before.2, after.3 - before.3), (1, 1));
        assert_eq!(
            b.slots.read().unwrap()[3],
            CpuDescriptorSlot::Shader(uav_desc)
        );
        assert_eq!(b.get_uav_subresource(3), Some(uav_sub));
        assert!(b.has_uav_subresources());
        assert!(b.written_slots().unwrap().range_all_written(3, 1));

        // Same-heap copy (`b[3] -> b[5]`) and self-copy (`b[5] -> b[5]`).
        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Windows,
            &b,
            5,
            &b,
            3,
        ));
        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Windows,
            &b,
            5,
            &b,
            5,
        ));
        assert_eq!(
            b.slots.read().unwrap()[5],
            CpuDescriptorSlot::Shader(uav_desc)
        );
        assert_eq!(b.get_uav_subresource(5), Some(uav_sub));

        // Reverse pointer order copy (`b[5] -> a[2]`) and overwrite with empty clears UAV meta +
        // marks slot unwritten.
        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Windows,
            &a,
            2,
            &b,
            5,
        ));
        assert_eq!(a.get_uav_subresource(2), Some(uav_sub));
        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Windows,
            &a,
            2,
            &b,
            7, // Empty
        ));
        assert_eq!(a.slots.read().unwrap()[2], CpuDescriptorSlot::Empty);
        assert_eq!(a.get_uav_subresource(2), None);
        assert!(!a.written_slots().unwrap().range_all_written(2, 1));

        // Xbox single-slot copies: live texture token, inline buffer view token + meta, retired
        // texture view nullification, dead buffer BDA nullification, and empty slot zero token.
        let tok_tex = reg
            .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, tex_desc, None)
            .expect("tex tok");
        let tok_buf = reg
            .intern_xbox_token_with_meta(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                buf_desc,
                None,
                Some(buf_meta),
            )
            .expect("buf tok");
        let _tok_retired = reg
            .intern_xbox_token(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                Descriptor::Texture(view_retired),
                None,
            )
            .expect("retired tok");
        src_placed.set_slot_tracked(0, CpuDescriptorSlot::Shader(tex_desc));
        src_placed.set_slot_tracked(1, CpuDescriptorSlot::Shader(buf_desc));
        src_placed.set_buffer_view_meta(1, Some(buf_meta));
        src_placed.set_slot_tracked(
            2,
            CpuDescriptorSlot::Shader(Descriptor::Texture(view_retired)),
        );
        src_placed.set_slot_tracked(
            3,
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(dead_bda, 64))),
        );
        src_placed.set_slot_tracked(4, CpuDescriptorSlot::Empty);
        assert_eq!(
            reg.invalidate_texture_view_tokens(&HashSet::from([view_retired])),
            1
        );
        reg.invalidate_buffer_views(&[(dead_bda, 64)]);

        dst_placed.set_reconciled_shadow_state(55, false);
        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Xbox,
            &dst_placed,
            0,
            &src_placed,
            0,
        ));
        assert_eq!(read_words(&dst_backing, 0), tok_tex);
        assert_eq!(dst_placed.last_synced.get(0), Some(tok_tex[1]));
        assert_eq!(dst_placed.last_reconciled_shadow_gen(), 55);

        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Xbox,
            &dst_placed,
            1,
            &src_placed,
            1,
        ));
        assert_eq!(read_words(&dst_backing, 1), tok_buf);
        assert_eq!(dst_placed.last_synced.get(1), Some(tok_buf[1]));
        assert_eq!(dst_placed.get_buffer_view_meta(1), Some(buf_meta));
        assert!(dst_placed.has_buffer_view_meta());
        assert_eq!(dst_placed.last_reconciled_shadow_gen(), 0);

        // Overwriting buffer meta slot with live texture clears `buffer_view_meta` and flips flag.
        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Xbox,
            &dst_placed,
            1,
            &src_placed,
            0,
        ));
        assert_eq!(dst_placed.get_buffer_view_meta(1), None);
        assert!(!dst_placed.has_buffer_view_meta());

        // Retired texture view -> nullified + zero token + `last_synced == 0`.
        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Xbox,
            &dst_placed,
            2,
            &src_placed,
            2,
        ));
        assert_eq!(dst_placed.slots.read().unwrap()[2], null_slot);
        assert_eq!(read_words(&dst_backing, 2), [0; 4]);
        assert_eq!(dst_placed.last_synced.get(2), Some(0));

        // Dead buffer BDA -> nullified + zero token + `last_synced == 0`.
        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Xbox,
            &dst_placed,
            3,
            &src_placed,
            3,
        ));
        assert_eq!(dst_placed.slots.read().unwrap()[3], null_slot);
        assert_eq!(read_words(&dst_backing, 3), [0; 4]);
        assert_eq!(dst_placed.last_synced.get(3), Some(0));

        // Empty slot -> `Empty` + zero token + `last_synced == 0` + unwritten.
        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Xbox,
            &dst_placed,
            0,
            &src_placed,
            4,
        ));
        assert_eq!(
            dst_placed.slots.read().unwrap()[0],
            CpuDescriptorSlot::Empty
        );
        assert_eq!(read_words(&dst_backing, 0), [0; 4]);
        assert_eq!(dst_placed.last_synced.get(0), Some(0));
        assert!(!dst_placed.written_slots().unwrap().range_all_written(0, 1));
    }

    #[test]
    fn write_shader_descriptor_full_tracks_and_clears_side_tables_and_handles_retired() {
        use crate::device::create_device_with_callbacks_and_origin;

        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let dev = create_device_with_callbacks_and_origin(
            Arc::clone(&host),
            None,
            None,
            None,
            None,
            None,
            DeviceOrigin::Xbox,
        );
        let (backing, _) = try_alloc_descriptor_heap_storage(4).expect("backing");
        let base = backing.as_ptr() as usize;
        dev.state.descriptors.set_memory_hooks(
            None,
            Some(Arc::new(TestPinner(base, 4 * DESCRIPTOR_HANDLE_INCREMENT))),
        );
        let heap = make_placed_heap(&host, 4, base);
        dev.state
            .descriptors
            .try_insert(Arc::clone(&heap))
            .expect("insert heap");

        let view_uav = make_texture_view(&*host);
        let view_retired = make_texture_view(&*host);
        let buf = host
            .create_buffer(&BufferDesc::new(
                512,
                BufferUsage {
                    constant: true,
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            ))
            .expect("buf");
        let bda = host.buffer_address(buf).expect("bda");
        let uav_sub = UavTextureSubresource {
            base_mip: 0,
            base_layer: 1,
            layer_count: 1,
        };
        let buf_meta = BufferViewMeta {
            slab_id: Some(buf),
            slab_offset: 0,
            size: 128,
            stride: 0,
            format: None,
            is_uav: true,
            is_rtas: false,
            guest_va: 0x5000_0000,
            guest_host_bda: bda,
            currently_shadow: false,
        };
        let uav_desc = Descriptor::StorageTexture(view_uav);
        let buf_desc = Descriptor::Buffer(BufferView::raw(bda, 128));
        let null_desc = Descriptor::Buffer(BufferView::raw(0, 0));

        // 1. Write UAV texture with subresource metadata.
        assert!(write_shader_descriptor_with_uav_subresource(
            &dev.state,
            &heap,
            0,
            uav_desc,
            Some(uav_sub),
        ));
        assert_eq!(
            heap.slots.read().unwrap()[0],
            CpuDescriptorSlot::Shader(uav_desc)
        );
        assert_eq!(heap.get_uav_subresource(0), Some(uav_sub));
        assert!(heap.has_uav_subresources());
        assert_ne!(read_words(&backing, 0), [0; 4]);

        // 2. Overwrite UAV texture slot with buffer descriptor: clears `uav_subresources`, sets
        // `buffer_view_meta`, and updates token words.
        assert!(write_shader_descriptor_with_buffer_meta(
            &dev.state,
            &heap,
            0,
            buf_desc,
            Some(buf_meta),
        ));
        assert_eq!(
            heap.slots.read().unwrap()[0],
            CpuDescriptorSlot::Shader(buf_desc)
        );
        assert_eq!(heap.get_uav_subresource(0), None);
        assert!(!heap.has_uav_subresources());
        assert_eq!(heap.get_buffer_view_meta(0), Some(buf_meta));
        assert!(heap.has_buffer_view_meta());
        assert_ne!(read_words(&backing, 0), [0; 4]);

        // 3. Overwrite buffer slot with retired texture view: nullifies slot, clears
        // `buffer_view_meta`, and writes zero token.
        assert_eq!(
            dev.state
                .descriptors
                .invalidate_texture_view_tokens(&HashSet::from([view_retired])),
            0
        );
        assert!(write_shader_descriptor(
            &dev.state,
            &heap,
            0,
            Descriptor::Texture(view_retired),
        ));
        assert_eq!(
            heap.slots.read().unwrap()[0],
            CpuDescriptorSlot::Shader(null_desc)
        );
        assert_eq!(heap.get_buffer_view_meta(0), None);
        assert!(!heap.has_buffer_view_meta());
        assert_eq!(read_words(&backing, 0), [0; 4]);
    }

    #[test]
    fn single_chunk_multi_slot_copy_covers_same_cross_and_reverse_ptr_orders() {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let reg = DescriptorRegistry::new();
        let a = new_test_heap_entry(&host, 8);
        let b = new_test_heap_entry(&host, 8);
        reg.try_insert(Arc::clone(&a)).expect("a");
        reg.try_insert(Arc::clone(&b)).expect("b");

        let view0 = make_texture_view(&*host);
        let view1 = make_texture_view(&*host);
        let buf = host
            .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT))
            .expect("buf");
        let bda = host.buffer_address(buf).expect("bda");
        let uav_sub = UavTextureSubresource {
            base_mip: 0,
            base_layer: 3,
            layer_count: 1,
        };
        let buf_meta = BufferViewMeta {
            slab_id: Some(buf),
            slab_offset: 0,
            size: 64,
            stride: 0,
            format: None,
            is_uav: false,
            is_rtas: false,
            guest_va: 0x6000_0000,
            guest_host_bda: bda,
            currently_shadow: false,
        };

        let slots = [
            CpuDescriptorSlot::Shader(Descriptor::StorageTexture(view0)),
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(bda, 64))),
            CpuDescriptorSlot::Shader(Descriptor::Texture(view1)),
            CpuDescriptorSlot::Empty,
        ];
        for (i, s) in slots.iter().enumerate() {
            a.set_slot_tracked(i as u32, *s);
        }
        a.set_uav_subresource(0, Some(uav_sub));
        a.set_buffer_view_meta(1, Some(buf_meta));

        // Cross-heap `a[0..4] -> b[2..6]`.
        let chunk_ab = DescriptorCopyChunk {
            dst_entry: Arc::clone(&b),
            dst_slot: 2,
            src_entry: Arc::clone(&a),
            src_slot: 0,
            count: 4,
        };
        assert!(copy_host_descriptor_chunks(
            &*host,
            &reg,
            DeviceOrigin::Windows,
            std::slice::from_ref(&chunk_ab),
            4,
        ));
        assert_eq!(&b.slots.read().unwrap()[2..6], &slots);
        assert_eq!(b.get_uav_subresource(2), Some(uav_sub));
        assert_eq!(b.get_buffer_view_meta(3), Some(buf_meta));

        // Same-heap overlapping copy `b[2..6] -> b[4..8]` (count=4).
        let chunk_bb = DescriptorCopyChunk {
            dst_entry: Arc::clone(&b),
            dst_slot: 4,
            src_entry: Arc::clone(&b),
            src_slot: 2,
            count: 4,
        };
        assert!(copy_host_descriptor_chunks(
            &*host,
            &reg,
            DeviceOrigin::Windows,
            std::slice::from_ref(&chunk_bb),
            4,
        ));
        assert_eq!(&b.slots.read().unwrap()[4..8], &slots);
        assert_eq!(b.get_uav_subresource(4), Some(uav_sub));
        assert_eq!(b.get_buffer_view_meta(5), Some(buf_meta));

        // Reverse pointer order `b[4..8] -> a[4..8]`.
        let chunk_ba = DescriptorCopyChunk {
            dst_entry: Arc::clone(&a),
            dst_slot: 4,
            src_entry: Arc::clone(&b),
            src_slot: 4,
            count: 4,
        };
        assert!(copy_host_descriptor_chunks(
            &*host,
            &reg,
            DeviceOrigin::Windows,
            std::slice::from_ref(&chunk_ba),
            4,
        ));
        assert_eq!(&a.slots.read().unwrap()[4..8], &slots);
        assert_eq!(a.get_uav_subresource(4), Some(uav_sub));
        assert_eq!(a.get_buffer_view_meta(5), Some(buf_meta));
    }

    fn make_owned_heap(
        host: &Arc<dyn HostGpu>,
        ty: u32,
        count: u32,
        shader_visible: bool,
    ) -> Arc<HeapEntry> {
        let kind = if ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER {
            DescriptorKind::Sampler
        } else {
            DescriptorKind::ShaderResourceView
        };
        let host_heap = host
            .create_descriptor_heap(&DescriptorHeapDesc {
                kind,
                count,
                shader_visible,
            })
            .expect("host heap");
        let (storage, slots) = try_alloc_descriptor_heap_storage(count).expect("storage");
        let last_synced = if shader_visible {
            vec![0u64; count as usize].into()
        } else {
            Default::default()
        };
        Arc::new(HeapEntry {
            order: crate::heap::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty,
                num_descriptors: count,
                flags: if shader_visible {
                    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
                } else {
                    0
                },
                node_mask: 0,
            },
            host_heap: Some(Arc::new(
                crate::host_handle::OwnedDescriptorHeap::new_detached(Arc::clone(host), host_heap),
            )),
            slots: RwLock::new(slots),
            texture_view_slots: Default::default(),
            buffer_bda_slots: Default::default(),
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced,
            cpu_backing: HeapCpuBacking::Owned(crate::heap::OwnedHeapBacking::Heap(storage)),
            com_ptr: AtomicUsize::new(0),
            tracking: Default::default(),
        })
    }

    fn read_owned_words(entry: &HeapEntry, slot: usize) -> [u64; 4] {
        let HeapCpuBacking::Owned(ref storage) = entry.cpu_backing else {
            panic!("expected owned heap");
        };
        storage.get(slot).expect("slot").load_words()
    }

    #[test]
    fn single_slot_copy_propagates_validated_tokens_without_reintern() {
        use gantry_host_api::descriptor::SamplerDesc;

        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let reg = DescriptorRegistry::new();
        let (placed_src_backing, _) = try_alloc_descriptor_heap_storage(8).expect("src backing");
        let placed_src_base = placed_src_backing.as_ptr() as usize;
        let (placed_dst_backing, _) = try_alloc_descriptor_heap_storage(8).expect("dst backing");
        let placed_dst_base = placed_dst_backing.as_ptr() as usize;
        reg.set_memory_hooks(
            None,
            Some(Arc::new(TestPinner(
                placed_src_base.min(placed_dst_base),
                placed_src_base.max(placed_dst_base) + 8 * DESCRIPTOR_HANDLE_INCREMENT
                    - placed_src_base.min(placed_dst_base),
            ))),
        );

        let staging = make_owned_heap(&host, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8, false);
        let sv_owned_a = make_owned_heap(&host, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8, true);
        let sv_owned_b = make_owned_heap(&host, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8, true);
        let placed_src = make_placed_heap(&host, 8, placed_src_base);
        let placed_dst = make_placed_heap(&host, 8, placed_dst_base);
        let samp_src = make_owned_heap(&host, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 4, false);
        let samp_dst = make_owned_heap(&host, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 4, true);
        for h in [
            &staging,
            &sv_owned_a,
            &sv_owned_b,
            &placed_src,
            &placed_dst,
            &samp_src,
            &samp_dst,
        ] {
            reg.try_insert(Arc::clone(h)).expect("insert heap");
        }

        let view_a = make_texture_view(&*host);
        let view_b = make_texture_view(&*host);
        let view_uav = make_texture_view(&*host);
        let buf = host
            .create_buffer(&BufferDesc::new(
                512,
                BufferUsage {
                    constant: true,
                    unordered_access: true,
                    ..BufferUsage::NONE
                },
            ))
            .expect("buf");
        let bda = host.buffer_address(buf).expect("bda");
        let tex_a = Descriptor::Texture(view_a);
        let tex_b = Descriptor::Texture(view_b);
        let uav_desc = Descriptor::StorageTexture(view_uav);
        let uav_sub = UavTextureSubresource {
            base_mip: 1,
            base_layer: 2,
            layer_count: 3,
        };
        let buf_desc = Descriptor::Buffer(BufferView::raw(bda, 128));
        let fmt_buf_desc = Descriptor::Buffer(BufferView {
            address: bda + 128,
            size: 64,
            stride: 0,
            format: Some(Format::R32G32B32A32Float),
        });
        let buf_meta = BufferViewMeta {
            slab_id: Some(buf),
            slab_offset: 0,
            size: 128,
            stride: 0,
            format: None,
            is_uav: true,
            is_rtas: false,
            guest_va: 0x7000_0000,
            guest_host_bda: bda,
            currently_shadow: false,
        };

        let tok_a = reg
            .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, tex_a, None)
            .expect("tok a");
        let tok_b = reg
            .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, tex_b, None)
            .expect("tok b");
        let tok_uav = reg
            .intern_xbox_token(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                uav_desc,
                Some(uav_sub),
            )
            .expect("tok uav");
        let tok_buf = reg
            .intern_xbox_token_with_meta(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                buf_desc,
                None,
                Some(buf_meta),
            )
            .expect("tok buf");
        let tok_fmt_buf = reg
            .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, fmt_buf_desc, None)
            .expect("tok fmt buf");

        // Seed untracked Owned staging heap (`last_synced` is empty).
        staging.set_slot_tracked(0, CpuDescriptorSlot::Shader(tex_a));
        assert!(reg.write_xbox_slot_token(&staging, 0, tok_a));
        staging.set_slot_tracked(1, CpuDescriptorSlot::Shader(uav_desc));
        staging.set_uav_subresource(1, Some(uav_sub));
        assert!(reg.write_xbox_slot_token(&staging, 1, tok_uav));
        staging.set_slot_tracked(2, CpuDescriptorSlot::Shader(buf_desc));
        staging.set_buffer_view_meta(2, Some(buf_meta));
        assert!(reg.write_xbox_slot_token(&staging, 2, tok_buf));
        staging.set_slot_tracked(3, CpuDescriptorSlot::Shader(fmt_buf_desc));
        assert!(reg.write_xbox_slot_token(&staging, 3, tok_fmt_buf));

        // 1. Untracked Owned staging -> tracked Owned SV: zero token table exclusive locks / dedup hits.
        let before = reg.write_test_counters();
        for slot in 0..4u32 {
            assert!(copy_single_shader_descriptor(
                &*host,
                &reg,
                DeviceOrigin::Xbox,
                &sv_owned_a,
                slot,
                &staging,
                slot,
            ));
        }
        let after = reg.write_test_counters();
        assert_eq!((after.0 - before.0, after.1 - before.1), (0, 0));
        assert_eq!(read_owned_words(&sv_owned_a, 0), tok_a);
        assert_eq!(read_owned_words(&sv_owned_a, 1), tok_uav);
        assert_eq!(read_owned_words(&sv_owned_a, 2), tok_buf);
        assert_eq!(read_owned_words(&sv_owned_a, 3), tok_fmt_buf);
        assert_eq!(sv_owned_a.get_uav_subresource(1), Some(uav_sub));
        assert_eq!(sv_owned_a.get_buffer_view_meta(2), Some(buf_meta));

        // 2. Tracked Owned SV -> tracked Owned SV: bit-exact propagation, zero dedup hits.
        let before = reg.write_test_counters();
        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Xbox,
            &sv_owned_b,
            0,
            &sv_owned_a,
            0,
        ));
        let after = reg.write_test_counters();
        assert_eq!((after.0 - before.0, after.1 - before.1), (0, 0));
        assert_eq!(read_owned_words(&sv_owned_b, 0), tok_a);
        assert_eq!(sv_owned_b.last_synced.get(0), Some(tok_a[1]));

        // 3. Tracked Placed SV (unchanged) -> Placed SV: bit-exact propagation, zero dedup hits.
        placed_src.set_slot_tracked(0, CpuDescriptorSlot::Shader(tex_a));
        assert!(reg.write_xbox_slot_token(&placed_src, 0, tok_a));
        let before = reg.write_test_counters();
        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Xbox,
            &placed_dst,
            0,
            &placed_src,
            0,
        ));
        let after = reg.write_test_counters();
        assert_eq!((after.0 - before.0, after.1 - before.1), (0, 0));
        assert_eq!(read_words(&placed_dst_backing, 0), tok_a);

        // 4. Placed SV with bad checksum matching `last_synced`: falls back to canonical intern.
        let mut bad_tok = tok_a;
        bad_tok[2] ^= 0xDEAD_BEEF;
        placed_src.set_slot_tracked(1, CpuDescriptorSlot::Shader(tex_a));
        assert!(reg.write_xbox_slot_token(&placed_src, 1, bad_tok));
        let before = reg.write_test_counters();
        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Xbox,
            &placed_dst,
            1,
            &placed_src,
            1,
        ));
        let after = reg.write_test_counters();
        assert_eq!(after.0 - before.0, 0);
        assert_eq!(after.1 - before.1, 1);
        assert_eq!(read_words(&placed_dst_backing, 1), tok_a);

        // 5. Untracked Owned staging with guest raw-copied different valid token: syncs and
        // propagates the new descriptor and token.
        assert!(reg.write_xbox_slot_token(&staging, 0, tok_b));
        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Xbox,
            &sv_owned_b,
            1,
            &staging,
            0,
        ));
        assert_eq!(
            sv_owned_b.slots.read().unwrap()[1],
            CpuDescriptorSlot::Shader(tex_b)
        );
        assert_eq!(read_owned_words(&sv_owned_b, 1), tok_b);

        // 6. Post-SRV-refresh: `rebind_texture_view_and_retire` updates the table record in place;
        // single-slot copy propagates the same token words with zero dedup hits.
        let view_b2 = make_texture_view(&*host);
        assert_eq!(
            reg.rebind_texture_view_and_retire(&*host, view_b, view_b2),
            crate::heap::RebindOutcome::ReboundAndRetired(2)
        );
        let before = reg.write_test_counters();
        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Xbox,
            &sv_owned_b,
            2,
            &staging,
            0,
        ));
        let after = reg.write_test_counters();
        assert_eq!((after.0 - before.0, after.1 - before.1), (0, 0));
        assert_eq!(
            sv_owned_b.slots.read().unwrap()[2],
            CpuDescriptorSlot::Shader(Descriptor::Texture(view_b2))
        );
        assert_eq!(read_owned_words(&sv_owned_b, 2), tok_b);

        // 7. Post-eviction/retired view on Owned SV heap: `sync_copy_source_single` clears the
        // retired source slot to `null_desc`, so the copy writes `null_desc` and its inline null
        // token (never propagating the retired `tok_a`).
        let null_desc = Descriptor::Buffer(BufferView::raw(0, 0));
        let null_tok = reg
            .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, null_desc, None)
            .expect("null tok");
        assert_eq!(
            reg.invalidate_texture_view_tokens(&HashSet::from([view_a])),
            1
        );
        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Xbox,
            &sv_owned_b,
            3,
            &sv_owned_a,
            0,
        ));
        assert_eq!(
            sv_owned_b.slots.read().unwrap()[3],
            CpuDescriptorSlot::Shader(null_desc)
        );
        let dst_retired_words = read_owned_words(&sv_owned_b, 3);
        assert_ne!(dst_retired_words, tok_a);
        assert_eq!(dst_retired_words, null_tok);

        // 8. Sampler float sign bit mismatch (`-0.0` token vs `+0.0` slot) rejects fast reuse and
        // falls back to intern (producing `tok_pos` for the `+0.0` mirror slot).
        let samp_pos = Descriptor::Sampler(SamplerDesc {
            min_lod: 0.0,
            ..SamplerDesc::default()
        });
        let samp_neg = Descriptor::Sampler(SamplerDesc {
            min_lod: -0.0,
            ..SamplerDesc::default()
        });
        let tok_pos = reg
            .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, samp_pos, None)
            .expect("tok pos");
        let tok_neg = reg
            .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, samp_neg, None)
            .expect("tok neg");
        assert_ne!(tok_pos, tok_neg);
        samp_src.set_slot_tracked(0, CpuDescriptorSlot::Shader(samp_pos));
        assert!(reg.write_xbox_slot_token(&samp_src, 0, tok_neg));
        let before = reg.write_test_counters();
        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Xbox,
            &samp_dst,
            0,
            &samp_src,
            0,
        ));
        let after = reg.write_test_counters();
        assert_eq!(after.1 - before.1, 1);
        assert_eq!(
            samp_dst.slots.read().unwrap()[0],
            CpuDescriptorSlot::Shader(samp_pos)
        );
        assert_eq!(read_owned_words(&samp_dst, 0), tok_pos);

        // 9. Self-copy on live slot preserves descriptor, token, and UAV subresource.
        assert!(copy_single_shader_descriptor(
            &*host,
            &reg,
            DeviceOrigin::Xbox,
            &sv_owned_a,
            1,
            &sv_owned_a,
            1,
        ));
        assert_eq!(
            sv_owned_a.slots.read().unwrap()[1],
            CpuDescriptorSlot::Shader(uav_desc)
        );
        assert_eq!(sv_owned_a.get_uav_subresource(1), Some(uav_sub));
        assert_eq!(read_owned_words(&sv_owned_a, 1), tok_uav);
    }
}
