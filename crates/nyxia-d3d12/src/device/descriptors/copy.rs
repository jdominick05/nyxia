//! Shader descriptor writes and CPU/host descriptor-copy handlers.

use crate::heap::{
    BufferViewMeta, CpuDescriptorSlot, DeferredTextureViewReaper, DescriptorRegistry, HeapEntry,
    MAX_DESCRIPTOR_HEAP_DESCRIPTORS, ResolvedCpuDescriptor, UavTextureSubresource,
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
    // Never publish or intern a retired texture view (e.g., late write racing eviction, `#1089`).
    let is_retired = crate::heap::descriptor_texture_view_id(desc)
        .is_some_and(|view| state.descriptors.is_texture_view_retired(view));
    let (effective_desc, effective_uav_sub, effective_buf_meta) = if is_retired {
        let Some(null_desc) = crate::heap::null_descriptor_for_heap(heap.desc.ty) else {
            return false;
        };
        (null_desc, None, None)
    } else {
        (desc, uav_sub, buf_meta)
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
    let mut slots = heap.slots.write().unwrap_or_else(|p| p.into_inner());
    let Some(&old_slot) = slots.get(slot as usize) else {
        return false;
    };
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
    slots[slot as usize] = new_slot;
    heap.mark_slot_written(slot);
    heap.track_texture_view_slot_change(slot, old_slot, new_slot);
    heap.set_uav_subresource(slot, effective_uav_sub);
    heap.set_buffer_view_meta(slot, effective_buf_meta);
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
    let is_xbox = device_origin == DeviceOrigin::Xbox;
    if is_xbox {
        let mut sv_copied = 0u64;
        for chunk in chunks {
            // Mirror any raw-copied Xbox tokens in the source range before snapshotting or
            // copying so chained `Create*View -> memcpy -> CopyDescriptors*` stays coherent.
            let apart = crate::frame_cost::off_submit_sync();
            descriptors.sync_heap_range(
                host,
                &chunk.src_entry,
                chunk.src_slot,
                chunk.count,
                "copy_src",
            );
            drop(apart);
            if (chunk.src_entry.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) != 0 {
                sv_copied = sv_copied.saturating_add(u64::from(chunk.count));
            }
        }
        if sv_copied > 0 {
            trace_xbox_copy_desc_sv(sv_copied);
        }
    }
    // Hold the shared scrub gate AFTER `sync_heap_range` completes (never nesting two read locks
    // on the same thread) across source snapshot, host copy, and destination mirror/token commit.
    let _scrub_guard = descriptors.lock_scrub_read();
    let Some(snapshot) = snapshot_copy_sources(chunks, total) else {
        return false;
    };
    let retired_flags = descriptors.filter_retired_slots(&snapshot);
    let uav_snapshot: Option<Vec<Option<UavTextureSubresource>>> =
        (is_xbox || retired_flags.is_some()).then(|| {
            let mut out = Vec::with_capacity(snapshot.len());
            for chunk in chunks {
                for i in 0..chunk.count {
                    out.push(chunk.src_entry.get_uav_subresource(chunk.src_slot + i));
                }
            }
            out
        });
    let buf_meta_snapshot: Vec<Option<BufferViewMeta>> = {
        let mut out = Vec::with_capacity(snapshot.len());
        for chunk in chunks {
            for i in 0..chunk.count {
                out.push(chunk.src_entry.get_buffer_view_meta(chunk.src_slot + i));
            }
        }
        out
    };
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
    let mut cursor = 0usize;
    for chunk in chunks {
        let count = chunk.count as usize;
        let Some(slice_end) = cursor.checked_add(count) else {
            return false;
        };
        let Some(src_slice) = snapshot.get(cursor..slice_end) else {
            return false;
        };
        let chunk_retired = retired_flags
            .as_ref()
            .and_then(|flags| flags.get(cursor..slice_end));
        let has_retired = chunk_retired.is_some_and(|m| m.iter().any(|&r| r));
        let null_desc = if has_retired {
            let Some(null_desc) = crate::heap::null_descriptor_for_heap(chunk.dst_entry.desc.ty)
            else {
                return false;
            };
            Some(null_desc)
        } else {
            None
        };
        if !has_retired {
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
            // Notify host for copied live sub-ranges and overwrite retired sub-ranges with null
            // so no retired TextureViewId is copied host-to-host or exposed to dst (#1089).
            let mut i = 0usize;
            while i < count {
                let is_ret = mask[i];
                let run_start = i;
                while i < count && mask[i] == is_ret {
                    i += 1;
                }
                let run_len = (i - run_start) as u32;
                let dst_start = chunk.dst_slot + run_start as u32;
                if is_ret {
                    let nulls = vec![null_desc; run_len as usize];
                    if host.write_descriptors(dst_heap, dst_start, &nulls).is_ok() {
                        host.descriptors_written(DescriptorRange::new(
                            dst_heap, dst_start, run_len,
                        ));
                    } else {
                        for off in 0..run_len {
                            let s = dst_start + off;
                            if host.write_descriptors(dst_heap, s, &[null_desc]).is_ok() {
                                host.descriptors_written(DescriptorRange::new(dst_heap, s, 1));
                            }
                        }
                    }
                } else {
                    host.descriptors_written(DescriptorRange::new(dst_heap, dst_start, run_len));
                }
            }
        }
        let start = chunk.dst_slot as usize;
        let Some(end) = start.checked_add(count) else {
            return false;
        };
        let mut dst_slots = chunk
            .dst_entry
            .slots
            .write()
            .unwrap_or_else(|p| p.into_inner());
        let Some(dst_slice) = dst_slots.get_mut(start..end) else {
            return false;
        };
        let mut index_guard = None;
        for (i, (dst, &src)) in dst_slice.iter_mut().zip(src_slice.iter()).enumerate() {
            let effective = if chunk_retired.is_some_and(|m| m[i])
                && let Some(nd) = null_desc
            {
                CpuDescriptorSlot::Shader(nd)
            } else {
                src
            };
            let old = *dst;
            *dst = effective;
            let dst_slot = chunk.dst_slot + i as u32;
            if matches!(effective, CpuDescriptorSlot::Empty) {
                chunk.dst_entry.mark_slot_empty(dst_slot);
            } else {
                chunk.dst_entry.mark_slot_written(dst_slot);
            }
            let old_view = crate::heap::slot_texture_view_id(old);
            let new_view = crate::heap::slot_texture_view_id(effective);
            if old_view != new_view {
                let index = index_guard.get_or_insert_with(|| {
                    chunk
                        .dst_entry
                        .texture_view_slots
                        .write()
                        .unwrap_or_else(|p| p.into_inner())
                });
                crate::heap::apply_texture_view_slot_change(index, dst_slot, old_view, new_view);
            }
        }
        drop(index_guard);
        drop(dst_slots);
        if has_retired {
            let mask = chunk_retired.expect("checked has_retired");
            for (i, &is_ret) in mask.iter().enumerate() {
                let dst_slot = chunk.dst_slot + i as u32;
                if is_ret {
                    chunk.dst_entry.set_uav_subresource(dst_slot, None);
                    chunk.dst_entry.set_buffer_view_meta(dst_slot, None);
                } else {
                    let uav = uav_snapshot
                        .as_ref()
                        .and_then(|u| u.get(cursor + i).copied().flatten());
                    let buf_meta = buf_meta_snapshot.get(cursor + i).copied().flatten();
                    chunk.dst_entry.set_uav_subresource(dst_slot, uav);
                    chunk.dst_entry.set_buffer_view_meta(dst_slot, buf_meta);
                }
            }
        } else {
            chunk.dst_entry.copy_uav_subresources_from(
                &chunk.src_entry,
                chunk.src_slot,
                chunk.dst_slot,
                chunk.count,
            );
            chunk.dst_entry.copy_buffer_view_meta_from(
                &chunk.src_entry,
                chunk.src_slot,
                chunk.dst_slot,
                chunk.count,
            );
        }
        if is_xbox && let Some(ref uavs) = uav_snapshot {
            for (i, slot_val) in src_slice.iter().enumerate() {
                let dst_slot = chunk.dst_slot + i as u32;
                if chunk_retired.is_some_and(|m| m[i]) {
                    let _ = descriptors.write_xbox_slot_token(&chunk.dst_entry, dst_slot, [0; 4]);
                    continue;
                }
                match *slot_val {
                    CpuDescriptorSlot::Shader(desc) => {
                        let uav_sub = uavs.get(cursor + i).copied().flatten();
                        let buf_meta = buf_meta_snapshot.get(cursor + i).copied().flatten();
                        descriptors.record_xbox_slot_token_with_meta(
                            &chunk.dst_entry,
                            dst_slot,
                            desc,
                            uav_sub,
                            buf_meta,
                        );
                    }
                    CpuDescriptorSlot::Empty => {
                        let _ =
                            descriptors.write_xbox_slot_token(&chunk.dst_entry, dst_slot, [0; 4]);
                    }
                    _ => {}
                }
            }
        }
        cursor = slice_end;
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
    for write in &writes {
        let old_view = {
            let mut dst_slots = write
                .dst_entry
                .slots
                .write()
                .unwrap_or_else(|p| p.into_inner());
            let Some(target) = dst_slots.get_mut(write.dst_slot as usize) else {
                drop(dst_slots);
                if let CpuDescriptorSlot::Rtv { view, .. } | CpuDescriptorSlot::Dsv { view, .. } =
                    write.replacement
                {
                    host.destroy_texture_view(view);
                }
                continue;
            };
            let old = match *target {
                CpuDescriptorSlot::Rtv { view, .. } | CpuDescriptorSlot::Dsv { view, .. } => {
                    Some(view)
                }
                _ => None,
            };
            *target = write.replacement;
            old
        };
        if let Some(old) = old_view {
            old_views.push(old);
        }
    }
    reaper.retire_batch(&old_views);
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
    let dest_ranges = [dst_range];
    let src_ranges = [src_range];
    copy_descriptor_ranges(
        dev,
        heaps_type,
        &dest_ranges,
        &src_ranges,
        u64::from(num_descriptors),
    );
}
}
