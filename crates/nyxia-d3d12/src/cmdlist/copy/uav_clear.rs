//! Unordered-access view clear handlers (`ClearUnorderedAccessViewUint`, `ClearUnorderedAccessViewFloat`).

use crate::heap::{CpuDescriptorSlot, UavTextureSubresource, decode_gpu_handle};
use crate::resource::{
    BufferHandleResolution, BufferSubrangeResolution, DirtyState, ID3D12Resource, ResourceHandle,
};
use crate::trace::{DepthUavSyncDiag, is_depth_uav_sync_target, trace_depth_uav_sync_op};
use crate::types::{
    D3D12_COMMAND_LIST_TYPE_COPY, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_RECT, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
};
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferRange, BufferTextureCopy, ClearColor, CommandListKind,
    Extent3, Offset3, TextureSubresource,
};
use gantry_host_api::descriptor::{BufferView, Descriptor};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
};
use gantry_host_api::{BufferId, GpuError, TextureViewId};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::Arc;

use super::super::barriers::{
    mark_dual_plane_dirty, sync_dual_plane_depth_to_storage, transition_dual_backing_range,
};
use super::super::epoch_pin::EpochForLookup;
use super::super::recording::ReplayOpRef;
use super::super::roots::ffi_array;
use super::super::{ID3D12GraphicsCommandList, is_active_cmdlist};
use super::footprint::uav_staging_row_pitch;
use super::rects::{clip_d3d12_rects, rects_cover_whole_view};
use super::texel::{
    MAX_UAV_CLEAR_STAGING_BYTES, UAV_BUFFER_CLEAR_CHUNK_BYTES, pack_uav_clear_texel_float,
    pack_uav_clear_texel_uint,
};
use crate::trace::{CopyPath, record_copy_path};

#[derive(Clone, Copy)]
enum UavClearValue {
    Uint([u32; 4]),
    Float([f32; 4]),
}

#[derive(Clone, Copy)]
enum UavSlot {
    Buffer(BufferView),
    StorageTexture {
        view_id: TextureViewId,
        subresource: Option<UavTextureSubresource>,
    },
}

/// Offset and length of a view in its resource, by the guest addresses of both. They stay as they
/// are when the memory behind the resource is mapped anew, which moves its host address. `None`
/// when the view has no guest address or starts outside the resource.
fn guest_view_range(view_va: u64, view_size: u64, base: u64, width: u64) -> Option<(u64, u64)> {
    if view_va == 0 || base == 0 {
        return None;
    }
    let offset = view_va.checked_sub(base).filter(|offset| *offset < width)?;
    Some((offset, view_size.min(width - offset)))
}

/// Shared implementation for `ClearUnorderedAccessViewUint` (slot 49) and
/// `ClearUnorderedAccessViewFloat` (slot 50).
///
/// Validates `this`, CPU/GPU descriptor handles, `p_resource` alignment, `values` non-null, and
/// `p_rects` layout before reading `values`, `p_rects`, or `p_resource`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
unsafe fn record_clear_uav(
    op: &'static str,
    this: *mut c_void,
    view_gpu_handle: D3D12_GPU_DESCRIPTOR_HANDLE,
    view_cpu_handle: D3D12_CPU_DESCRIPTOR_HANDLE,
    p_resource: *mut c_void,
    values_non_null: bool,
    read_value: impl FnOnce() -> UavClearValue,
    num_rects: u32,
    p_rects: *const D3D12_RECT,
) {
    if !is_active_cmdlist(this) {
        return;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // Validate CPU descriptor handle, heap type, and slot kind before reading `p_resource` or `values`.
    let Some(resolved) = obj.state.descriptors.resolve_cpu_handle(view_cpu_handle) else {
        return;
    };
    if resolved.entry.desc.ty != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV {
        return;
    }
    if obj.state.is_xbox {
        let should_sync = if !resolved.entry.last_synced.is_empty() {
            true
        } else {
            let is_empty = matches!(
                resolved
                    .entry
                    .slots
                    .read()
                    .unwrap_or_else(|p| p.into_inner())
                    .get(resolved.slot as usize),
                Some(CpuDescriptorSlot::Empty)
            );
            let has_token = matches!(
                &resolved.entry.cpu_backing,
                crate::heap::HeapCpuBacking::Owned(storage)
                    if storage
                        .get(resolved.slot as usize)
                        .is_some_and(|cell| crate::heap::is_token_word(cell.load_word0()))
            );
            is_empty || has_token
        };
        if should_sync {
            let _apart = crate::frame_cost::off_submit_sync();
            obj.state.descriptors.sync_heap_range(
                &*obj.state.host,
                &resolved.entry,
                resolved.slot,
                1,
                "clear_uav",
            );
        }
    }
    let (uav_slot, buffer_view_meta) = {
        let slots = resolved
            .entry
            .slots
            .read()
            .unwrap_or_else(|p| p.into_inner());
        let slot = match slots.get(resolved.slot as usize) {
            Some(CpuDescriptorSlot::Shader(Descriptor::Buffer(bv))) => UavSlot::Buffer(*bv),
            Some(CpuDescriptorSlot::Shader(Descriptor::StorageTexture(view_id))) => {
                UavSlot::StorageTexture {
                    view_id: *view_id,
                    subresource: resolved.entry.get_uav_subresource(resolved.slot),
                }
            }
            _ => return,
        };
        let meta = resolved.entry.get_buffer_view_meta(resolved.slot);
        (slot, meta)
    };
    // Validate GPU descriptor handle against a live shader-visible CBV_SRV_UAV heap.
    let Some((gpu_heap_id, gpu_slot)) = decode_gpu_handle(view_gpu_handle) else {
        return;
    };
    let Some(gpu_heap) = obj.state.descriptors.get(gpu_heap_id) else {
        return;
    };
    if gpu_heap.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE == 0
        || gpu_heap.desc.ty != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        || gpu_slot >= gpu_heap.desc.num_descriptors
    {
        return;
    }
    if p_resource.is_null() || !(p_resource as usize).is_multiple_of(align_of::<ID3D12Resource>()) {
        return;
    }
    if !values_non_null {
        return;
    }
    let rects: Vec<D3D12_RECT> = if num_rects > 0 {
        // SAFETY: `ffi_array` checks non-null, alignment, and byte-size overflow before reading.
        let Some(slice) = (unsafe { ffi_array(p_rects, num_rects, u32::MAX) }) else {
            return;
        };
        slice.to_vec()
    } else {
        Vec::new()
    };
    let value = read_value();
    // SAFETY: `p_resource` was checked non-null and aligned to `ID3D12Resource`.
    let Some(res) = (unsafe { ID3D12Resource::from_raw(p_resource) }) else {
        return;
    };

    // A buffer is looked up under an epoch, and given back if the clear comes to nothing.
    let epoch = if matches!(res.state.inner.handle, ResourceHandle::Buffer(_)) {
        // A closed list: going on, a `Reset` could come in and leave the lookup without one.
        let Some(epoch) = EpochForLookup::take_if_open(obj) else {
            return;
        };
        Some(epoch)
    } else {
        None
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed || rec.list_type == D3D12_COMMAND_LIST_TYPE_COPY {
        return;
    }

    match (uav_slot, res.state.inner.handle) {
        (UavSlot::Buffer(bv), ResourceHandle::Buffer(_)) => {
            let buf_size = res.state.inner.desc.width;
            let named = buffer_view_meta.and_then(|meta| {
                guest_view_range(
                    meta.guest_va,
                    meta.size,
                    res.state.inner.gpu_address,
                    buf_size,
                )
            });
            let subrange_hint = named.or_else(|| {
                (bv.size > 0 && bv.address >= res.state.inner.gpu_address).then(|| {
                    let off = bv.address - res.state.inner.gpu_address;
                    (off, bv.size.min(buf_size.saturating_sub(off)))
                })
            });
            let (resolved_buf, resolved_host_off, span_base_rel) =
                match res.state.inner.try_buffer_handle_fast() {
                    Some(Ok(h)) => (h.buf_id, h.host_offset, 0u64),
                    Some(Err(())) => {
                        let mut pinned_epoch = rec.recording_epoch;
                        drop(rec);
                        let (again, found) = 'found: {
                            for _ in 0..3 {
                                let sub_result = if let Some((off, len)) = subrange_hint {
                                    match res.state.inner.resolve_buffer_subrange(off, len, op) {
                                        BufferSubrangeResolution::Ready(sub) => {
                                            Some((sub.buf_id, sub.host_offset, off))
                                        }
                                        BufferSubrangeResolution::NotBuffer
                                        | BufferSubrangeResolution::Refused(_) => break,
                                    }
                                } else {
                                    match res.state.inner.resolve_buffer_handle(op) {
                                        BufferHandleResolution::Ready(_) => None,
                                        BufferHandleResolution::NotBuffer
                                        | BufferHandleResolution::Refused(_) => break,
                                    }
                                };
                                let mut again = obj
                                    .state
                                    .recording
                                    .lock()
                                    .unwrap_or_else(|p| p.into_inner());
                                if again.closed || again.list_type == D3D12_COMMAND_LIST_TYPE_COPY {
                                    return;
                                }
                                again.ensure_recording_epoch();
                                if let Some(Ok(h)) = res.state.inner.try_buffer_handle_fast() {
                                    break 'found (again, (h.buf_id, h.host_offset, 0u64));
                                }
                                if let Some(sub) = sub_result
                                    && pinned_epoch.is_some()
                                    && again.recording_epoch == pinned_epoch
                                {
                                    break 'found (again, sub);
                                }
                                pinned_epoch = again.recording_epoch;
                            }
                            return;
                        };
                        rec = again;
                        found
                    }
                    None => return,
                };
            let dst_buf = resolved_buf;
            let shadow_mode = obj.state.rt_control.diag_psb_uma_mode()
                == crate::rt_control::DiagPsbUmaMode::ShadowArena;
            let active_shadow = shadow_mode
                .then(|| obj.state.shadow_arena().map(Arc::as_ref))
                .flatten()
                .filter(|sa| sa.has_any());
            let dst_shadow = active_shadow.and_then(|sa| sa.get(dst_buf));
            if res.state.inner.memory_class != MemoryClass::Device && dst_shadow.is_none() {
                return;
            }
            let host_base_off = resolved_host_off;
            let (view_off, view_len) = if let Some(range) = named {
                range
            } else if span_base_rel == 0
                && let Some(meta) = buffer_view_meta
                    // A view that came out of its token has no buffer yet: here it is the cleared
                    // one. Asked only now, as the buffer a view names may be destroyed.
                    .map(|meta| crate::heap::with_slab(meta, &*obj.state.host, |_| Some(dst_buf)))
                    .filter(|meta| {
                        meta.slab_id == Some(dst_buf) && meta.slab_offset >= host_base_off
                    })
            {
                let off = meta.slab_offset - host_base_off;
                (off, meta.size.min(buf_size.saturating_sub(off)))
            } else if let Some(range) = subrange_hint {
                range
            } else {
                (0, buf_size)
            };
            if view_len == 0 {
                return;
            }
            let (fill_bytes, elem_size): ([u8; 16], usize) = if let Some(fmt) = bv.format {
                if fmt.is_block_compressed() {
                    return;
                }
                let Some(packed) = (match value {
                    UavClearValue::Uint(v) => pack_uav_clear_texel_uint(fmt, v),
                    UavClearValue::Float(v) => pack_uav_clear_texel_float(fmt, v),
                }) else {
                    return;
                };
                packed
            } else if bv.stride > 4 && !rects.is_empty() {
                // Public D3D12 leaves structured-buffer ClearUAV rect units ambiguous; fail closed.
                return;
            } else {
                let mut word = [0u8; 16];
                let w = match value {
                    UavClearValue::Uint(v) => v[0].to_le_bytes(),
                    UavClearValue::Float(v) => v[0].to_bits().to_le_bytes(),
                };
                word[0..4].copy_from_slice(&w);
                (word, 4)
            };
            let elem_size_u64 = elem_size as u64;
            let spans: Vec<(u64, u64)> = if rects.is_empty() {
                vec![(view_off, view_len)]
            } else {
                let elem_count = (view_len / elem_size_u64) as i64;
                let mut out = Vec::with_capacity(rects.len());
                for r in &rects {
                    if r.top <= 0 && r.bottom >= 1 {
                        let x0 = i64::from(r.left).max(0);
                        let x1 = i64::from(r.right).min(elem_count);
                        if x0 < x1 {
                            out.push((
                                view_off + (x0 as u64) * elem_size_u64,
                                ((x1 - x0) as u64) * elem_size_u64,
                            ));
                        }
                    }
                }
                out
            };
            let Some(max_span_len) = spans.iter().map(|&(_, len)| len).max() else {
                return;
            };
            if max_span_len == 0 {
                return;
            }
            if let Some(epoch) = epoch {
                epoch.keep();
            }
            // Zero-staging fast path via RFC 0025 `fill_buffer` when the host supports it and
            // every span is a non-empty 4-byte-aligned slice of a 4-byte-repeating pattern.
            let can_fill_buffer = obj.state.host.features().transfer_clears_and_resolve
                && elem_size == 4
                && spans.iter().all(|&(off, len)| {
                    off.is_multiple_of(4)
                        && len > 0
                        && len.is_multiple_of(4)
                        && off.checked_add(len).is_some_and(|end| end <= buf_size)
                });
            if can_fill_buffer {
                let word = u32::from_le_bytes([
                    fill_bytes[0],
                    fill_bytes[1],
                    fill_bytes[2],
                    fill_bytes[3],
                ]);
                rec.end_pass_if_active(&*obj.state.host);
                let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
                    return;
                };
                if let (Some(sa), Some(entry)) = (active_shadow, dst_shadow.as_ref()) {
                    let cmd_kind = rec
                        .active_segment()
                        .map_or(CommandListKind::Graphics, |s| s.kind);
                    if cmd_kind != CommandListKind::Copy
                        && let Err(e) =
                            rec.restore_shadow_indirect_chunks_to_uav(&*obj.state.host, cmd)
                    {
                        rec.record_err_for(op, Err(e));
                        return;
                    }
                    for (off, len) in spans {
                        let Some(dst_off) = off
                            .checked_sub(span_base_rel)
                            .and_then(|rel| rel.checked_add(host_base_off))
                        else {
                            rec.record_err_for(op, Err(GpuError::OutOfRange));
                            return;
                        };
                        if let Err(e) = sa.promote_range_to_shadow(
                            &*obj.state.host,
                            cmd,
                            cmd_kind,
                            dst_buf,
                            dst_off,
                            len,
                            super::super::shadow_arena::PromoteMode::FullOverwrite,
                        ) {
                            rec.record_err_for(op, Err(e));
                            return;
                        }
                        let end = dst_off.saturating_add(len);
                        let mut span_res = Ok(());
                        for chunk in &entry.chunks {
                            let s = dst_off.max(chunk.offset);
                            let e = end.min(chunk.offset.saturating_add(chunk.size));
                            if s < e {
                                let to_dst = Barrier::buffer(
                                    chunk.buffer_id,
                                    ResourceState::UnorderedAccess,
                                    ResourceState::CopyDest,
                                );
                                let _ = obj.state.host.barriers(cmd, &[to_dst]);
                                let sub_fill =
                                    BufferFill::new(chunk.buffer_id, s - chunk.offset, e - s, word);
                                if let Err(err) = obj.state.host.fill_buffer(cmd, &sub_fill) {
                                    span_res = Err(err);
                                    break;
                                }
                                let to_uav = Barrier::buffer(
                                    chunk.buffer_id,
                                    ResourceState::CopyDest,
                                    ResourceState::UnorderedAccess,
                                );
                                let _ = obj.state.host.barriers(cmd, &[to_uav]);
                            }
                        }
                        let orig_fill = BufferFill::new(dst_buf, dst_off, len, word);
                        rec.record_op_for(op, span_res, ReplayOpRef::FillBuffer(&orig_fill));
                    }
                    return;
                }
                let barrier_to_dst = Barrier::buffer(
                    dst_buf,
                    ResourceState::UnorderedAccess,
                    ResourceState::CopyDest,
                );
                let r = obj.state.host.barriers(cmd, &[barrier_to_dst]);
                rec.record_op_for(op, r, ReplayOpRef::Barriers(&[barrier_to_dst]));
                for (off, len) in spans {
                    let Some(dst_off) = off
                        .checked_sub(span_base_rel)
                        .and_then(|rel| rel.checked_add(host_base_off))
                    else {
                        rec.record_err_for(op, Err(GpuError::OutOfRange));
                        return;
                    };
                    let fill = BufferFill::new(dst_buf, dst_off, len, word);
                    let r = obj.state.host.fill_buffer(cmd, &fill);
                    rec.record_op_for(op, r, ReplayOpRef::FillBuffer(&fill));
                }
                let barrier_to_uav = Barrier::buffer(
                    dst_buf,
                    ResourceState::CopyDest,
                    ResourceState::UnorderedAccess,
                );
                let r = obj.state.host.barriers(cmd, &[barrier_to_uav]);
                rec.record_op_for(op, r, ReplayOpRef::Barriers(&[barrier_to_uav]));
                return;
            }
            // Keep the staging chunk size an exact multiple of `elem_size` when splitting large
            // clears so every chunk starts cleanly on an element boundary.
            let chunk_cap =
                UAV_BUFFER_CLEAR_CHUNK_BYTES - (UAV_BUFFER_CLEAR_CHUNK_BYTES % elem_size_u64);
            let chunk_bytes = max_span_len.min(chunk_cap.max(elem_size_u64));
            let staging_desc = BufferDesc::new(
                chunk_bytes,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload);
            let staging_id = match obj.state.host.create_buffer(&staging_desc) {
                Ok(id) => id,
                Err(e) => {
                    rec.record_err_for(op, Err(e));
                    return;
                }
            };
            let chunk_len = chunk_bytes as usize;
            let mut pattern = vec![0u8; chunk_len];
            for (i, byte) in pattern.iter_mut().enumerate() {
                *byte = fill_bytes[i % elem_size];
            }
            let fill_res = obj
                .state
                .host
                .map_buffer(staging_id, 0, chunk_bytes)
                .and_then(|mut mapped| {
                    let write_res = mapped.write(0, &pattern);
                    obj.state.host.unmap_buffer(mapped);
                    write_res
                });
            if let Err(e) = fill_res {
                obj.state.host.destroy_buffer(staging_id);
                rec.record_err_for(op, Err(e));
                return;
            }
            rec.scratch_buffers.push(staging_id);
            rec.end_pass_if_active(&*obj.state.host);
            let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
                return;
            };
            if let (Some(sa), Some(entry)) = (active_shadow, dst_shadow.as_ref()) {
                let cmd_kind = rec
                    .active_segment()
                    .map_or(CommandListKind::Graphics, |s| s.kind);
                if cmd_kind != CommandListKind::Copy
                    && let Err(e) = rec.restore_shadow_indirect_chunks_to_uav(&*obj.state.host, cmd)
                {
                    rec.record_err_for(op, Err(e));
                    return;
                }
                for (off, len) in spans {
                    let mut cursor = off;
                    let mut remaining = len;
                    while remaining > 0 {
                        let take = remaining.min(chunk_bytes);
                        let Some(dst_cursor) = cursor
                            .checked_sub(span_base_rel)
                            .and_then(|rel| rel.checked_add(host_base_off))
                        else {
                            rec.record_err_for(op, Err(GpuError::OutOfRange));
                            return;
                        };
                        if let Err(e) = sa.promote_range_to_shadow(
                            &*obj.state.host,
                            cmd,
                            cmd_kind,
                            dst_buf,
                            dst_cursor,
                            take,
                            super::super::shadow_arena::PromoteMode::FullOverwrite,
                        ) {
                            rec.record_err_for(op, Err(e));
                            return;
                        }
                        let end = dst_cursor.saturating_add(take);
                        let mut copy_res = Ok(());
                        for chunk in &entry.chunks {
                            let s = dst_cursor.max(chunk.offset);
                            let e = end.min(chunk.offset.saturating_add(chunk.size));
                            if s < e {
                                let to_dst = Barrier::buffer(
                                    chunk.buffer_id,
                                    ResourceState::UnorderedAccess,
                                    ResourceState::CopyDest,
                                );
                                let _ = obj.state.host.barriers(cmd, &[to_dst]);
                                let sub_copy = BufferCopy::new(
                                    BufferRange::new(staging_id, s - dst_cursor, e - s),
                                    chunk.buffer_id,
                                    s - chunk.offset,
                                );
                                if let Err(err) = obj.state.host.copy_buffer(cmd, &sub_copy) {
                                    copy_res = Err(err);
                                    break;
                                }
                                let to_uav = Barrier::buffer(
                                    chunk.buffer_id,
                                    ResourceState::CopyDest,
                                    ResourceState::UnorderedAccess,
                                );
                                let _ = obj.state.host.barriers(cmd, &[to_uav]);
                            }
                        }
                        let orig_copy = BufferCopy::new(
                            BufferRange::new(staging_id, 0, take),
                            dst_buf,
                            dst_cursor,
                        );
                        rec.record_op_for(op, copy_res, ReplayOpRef::CopyBuffer(&orig_copy));
                        cursor += take;
                        remaining -= take;
                    }
                }
                return;
            }
            let barrier_to_dst = Barrier::buffer(
                dst_buf,
                ResourceState::UnorderedAccess,
                ResourceState::CopyDest,
            );
            let r = obj.state.host.barriers(cmd, &[barrier_to_dst]);
            rec.record_op_for(op, r, ReplayOpRef::Barriers(&[barrier_to_dst]));
            for (off, len) in spans {
                let mut cursor = off;
                let mut remaining = len;
                while remaining > 0 {
                    let take = remaining.min(chunk_bytes);
                    let Some(dst_cursor) = cursor
                        .checked_sub(span_base_rel)
                        .and_then(|rel| rel.checked_add(host_base_off))
                    else {
                        rec.record_err_for(op, Err(GpuError::OutOfRange));
                        return;
                    };
                    let copy =
                        BufferCopy::new(BufferRange::new(staging_id, 0, take), dst_buf, dst_cursor);
                    let r = obj.state.host.copy_buffer(cmd, &copy);
                    rec.record_op_for(op, r, ReplayOpRef::CopyBuffer(&copy));
                    cursor += take;
                    remaining -= take;
                }
            }
            let barrier_to_uav = Barrier::buffer(
                dst_buf,
                ResourceState::CopyDest,
                ResourceState::UnorderedAccess,
            );
            let r = obj.state.host.barriers(cmd, &[barrier_to_uav]);
            rec.record_op_for(op, r, ReplayOpRef::Barriers(&[barrier_to_uav]));
        }
        (
            UavSlot::StorageTexture {
                view_id,
                subresource,
            },
            ResourceHandle::Texture { id: tex_id, format },
        ) => {
            let res_dim = res.state.inner.desc.dimension;
            if !matches!(
                res_dim,
                D3D12_RESOURCE_DIMENSION_TEXTURE1D
                    | D3D12_RESOURCE_DIMENSION_TEXTURE2D
                    | D3D12_RESOURCE_DIMENSION_TEXTURE3D
            ) || format.is_block_compressed()
            {
                return;
            }
            let Some(sub) = subresource else {
                return;
            };
            if sub.layer_count == 0 {
                return;
            }
            let mip_levels = u32::from(res.state.inner.desc.mip_levels).max(1);
            let array_layers = if res_dim == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                1
            } else {
                u32::from(res.state.inner.desc.depth_or_array_size).max(1)
            };
            if sub.base_mip >= mip_levels
                || sub
                    .base_layer
                    .checked_add(sub.layer_count)
                    .is_none_or(|end| end > array_layers)
            {
                return;
            }
            let dual = res.state.inner.dual_depth_uav.as_ref();
            if dual.is_some()
                && (res_dim != D3D12_RESOURCE_DIMENSION_TEXTURE2D || sub.layer_count != 1)
            {
                return;
            }
            let (tex_id, format, dual_aspect) = if let Some(dual) = dual {
                let Some((aspect, storage_id, storage_fmt)) = dual.storage_for_view(view_id) else {
                    return;
                };
                (storage_id, storage_fmt, Some(aspect))
            } else {
                (tex_id, format, None)
            };
            let Some(bpp) = format.bytes_per_pixel() else {
                return;
            };
            let (tex_w, tex_h, tex_d) = match obj.state.host.texture_desc(tex_id) {
                Ok(td) => td.mip_extent(sub.base_mip),
                Err(_) => {
                    let Ok(base_w) = u32::try_from(res.state.inner.desc.width) else {
                        return;
                    };
                    if base_w == 0
                        || (res_dim != D3D12_RESOURCE_DIMENSION_TEXTURE1D
                            && res.state.inner.desc.height == 0)
                    {
                        return;
                    }
                    let w = base_w.checked_shr(sub.base_mip).unwrap_or(0).max(1);
                    let h = if res_dim == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
                        1
                    } else {
                        res.state
                            .inner
                            .desc
                            .height
                            .checked_shr(sub.base_mip)
                            .unwrap_or(0)
                            .max(1)
                    };
                    let d = if res_dim == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                        u32::from(res.state.inner.desc.depth_or_array_size)
                            .checked_shr(sub.base_mip)
                            .unwrap_or(0)
                            .max(1)
                    } else {
                        1
                    };
                    (w, h, d)
                }
            };
            let clipped_rects = if rects.is_empty() {
                Vec::new()
            } else {
                clip_d3d12_rects(&rects, tex_w, tex_h)
            };
            let covers_whole =
                rects.is_empty() || rects_cover_whole_view(&clipped_rects, tex_w, tex_h);
            if !covers_whole {
                record_copy_path(CopyPath::ClearPartialRects);
                if clipped_rects.is_empty() {
                    // Every rectangle is empty or outside the mip view: clean no-op.
                    return;
                }
            }
            if is_depth_uav_sync_target(res.state.inner.desc.format, res.state.inner.desc.flags) {
                trace_depth_uav_sync_op(&DepthUavSyncDiag {
                    op,
                    res_dxgi_fmt: res.state.inner.desc.format,
                    res_flags: res.state.inner.desc.flags,
                    subresource: sub.base_mip + sub.base_layer * mip_levels,
                    before: "UnorderedAccess",
                    after: "UnorderedAccess",
                    before_raw: 0,
                    after_raw: 0,
                    sync_dir: "clear_uav",
                });
            }
            if let (Some(dual), Some(aspect)) = (dual, dual_aspect) {
                rec.end_pass_if_active(&*obj.state.host);
                let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
                    return;
                };
                sync_dual_plane_depth_to_storage(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    dual,
                    aspect,
                    tex_id,
                    format,
                    op,
                    &res.state.inner.desc,
                    sub.base_mip,
                    1,
                    sub.base_layer,
                    sub.layer_count,
                    None,
                    Some(ResourceState::UnorderedAccess),
                );
                transition_dual_backing_range(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    dual,
                    Some(aspect),
                    sub.base_mip,
                    1,
                    sub.base_layer,
                    sub.layer_count,
                    ResourceState::UnorderedAccess,
                );
            }
            let range = SubresourceRange {
                aspect: format.aspect(),
                base_mip: sub.base_mip,
                mip_count: 1,
                base_layer: sub.base_layer,
                layer_count: sub.layer_count,
            };
            // Zero-staging fast path via RFC 0025 `clear_color_texture` (takes precedence over
            // `clear_render_target` so any uncompressed color UAV texture clears without a render
            // pass and with full 32-bit precision for integer formats).
            if covers_whole
                && obj.state.host.features().transfer_clears_and_resolve
                && format.aspect() == TextureAspect::Color
                && !format.is_depth()
                && !format.is_block_compressed()
            {
                let clear_color = match value {
                    UavClearValue::Uint(v) if format.is_unsigned_integer() => {
                        Some(ClearColor::Uint(v))
                    }
                    UavClearValue::Uint(v) if format.is_signed_integer() => {
                        Some(ClearColor::Int([
                            v[0] as i32,
                            v[1] as i32,
                            v[2] as i32,
                            v[3] as i32,
                        ]))
                    }
                    UavClearValue::Float(v) if !format.is_integer() => Some(ClearColor::Float(v)),
                    _ => None,
                };
                if let Some(color) = clear_color {
                    rec.end_pass_if_active(&*obj.state.host);
                    let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
                        return;
                    };
                    let barrier_to_dst = Barrier::texture(
                        tex_id,
                        range,
                        ResourceState::UnorderedAccess,
                        ResourceState::CopyDest,
                    );
                    let r = obj.state.host.barriers(cmd, &[barrier_to_dst]);
                    rec.record_op_for(op, r, ReplayOpRef::Barriers(&[barrier_to_dst]));
                    let r = obj
                        .state
                        .host
                        .clear_color_texture(cmd, tex_id, range, color);
                    rec.record_op_for(
                        op,
                        r,
                        ReplayOpRef::ClearColorTexture {
                            texture: tex_id,
                            subresource: range,
                            color,
                        },
                    );
                    let barrier_to_uav = Barrier::texture(
                        tex_id,
                        range,
                        ResourceState::CopyDest,
                        ResourceState::UnorderedAccess,
                    );
                    let r = obj.state.host.barriers(cmd, &[barrier_to_uav]);
                    rec.record_op_for(op, r, ReplayOpRef::Barriers(&[barrier_to_uav]));
                    if let (Some(dual), Some(aspect)) = (dual, dual_aspect) {
                        mark_dual_plane_dirty(
                            dual,
                            aspect,
                            sub.base_mip,
                            1,
                            sub.base_layer,
                            sub.layer_count,
                            DirtyState::StorageDirty,
                            None,
                            Some(ResourceState::UnorderedAccess),
                        );
                    }
                    return;
                }
            }
            // Fast path: full-view float clear on an RT-capable single-layer 2D texture.
            if covers_whole
                && res_dim == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && sub.layer_count == 1
                && !format.is_integer()
                && (res.state.inner.desc.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0
                && let UavClearValue::Float(color) = value
            {
                rec.end_pass_if_active(&*obj.state.host);
                let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
                    return;
                };
                let barrier_to_rt = Barrier::texture(
                    tex_id,
                    range,
                    ResourceState::UnorderedAccess,
                    ResourceState::RenderTarget,
                );
                let r = obj.state.host.barriers(cmd, &[barrier_to_rt]);
                rec.record_op_for(op, r, ReplayOpRef::Barriers(&[barrier_to_rt]));
                let r = obj.state.host.clear_render_target(cmd, view_id, color);
                rec.record_op_for(
                    op,
                    r,
                    ReplayOpRef::ClearRenderTarget {
                        view: view_id,
                        color,
                    },
                );
                let barrier_to_uav = Barrier::texture(
                    tex_id,
                    range,
                    ResourceState::RenderTarget,
                    ResourceState::UnorderedAccess,
                );
                let r = obj.state.host.barriers(cmd, &[barrier_to_uav]);
                rec.record_op_for(op, r, ReplayOpRef::Barriers(&[barrier_to_uav]));
                if let (Some(dual), Some(aspect)) = (dual, dual_aspect) {
                    mark_dual_plane_dirty(
                        dual,
                        aspect,
                        sub.base_mip,
                        1,
                        sub.base_layer,
                        1,
                        DirtyState::StorageDirty,
                        None,
                        Some(ResourceState::UnorderedAccess),
                    );
                }
                return;
            }
            // Exact staging path (all Uint clears, non-RT textures, 1D/2D/array/3D views, and
            // rect clears on any mip level).
            let Some((texel, texel_len)) = (match value {
                UavClearValue::Uint(v) => pack_uav_clear_texel_uint(format, v),
                UavClearValue::Float(v) => pack_uav_clear_texel_float(format, v),
            }) else {
                return;
            };
            struct PreparedRect {
                x0: u32,
                y0: u32,
                w: u32,
                h: u32,
                row_pitch: u32,
                slice_pitch: u32,
                buffer: BufferId,
            }
            let raw_rects: Vec<(u32, u32, u32, u32)> = if covers_whole {
                vec![(0, 0, tex_w, tex_h)]
            } else {
                clipped_rects
                    .iter()
                    .map(|r| (r.x, r.y, r.width, r.height))
                    .collect()
            };
            let mut prepared: Vec<PreparedRect> = Vec::with_capacity(raw_rects.len());
            for (x0, y0, w, h) in raw_rects {
                let Some(row_bytes_u64) = u64::from(w).checked_mul(u64::from(bpp)) else {
                    continue;
                };
                let Some(row_pitch) = uav_staging_row_pitch(row_bytes_u64, bpp) else {
                    continue;
                };
                let row_pitch_u64 = u64::from(row_pitch);
                let Some(staging_size) = row_pitch_u64.checked_mul(u64::from(h)) else {
                    continue;
                };
                if staging_size == 0 || staging_size > MAX_UAV_CLEAR_STAGING_BYTES {
                    continue;
                }
                let Ok(slice_pitch) = u32::try_from(staging_size) else {
                    continue;
                };
                let staging_desc = BufferDesc::new(
                    staging_size,
                    BufferUsage {
                        copy_source: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload);
                let staging_id = match obj.state.host.create_buffer(&staging_desc) {
                    Ok(id) => id,
                    Err(e) => {
                        rec.record_err_for(op, Err(e));
                        continue;
                    }
                };
                let mut row = vec![0u8; row_pitch as usize];
                let row_bytes = row_bytes_u64 as usize;
                for px in 0..(w as usize) {
                    let start = px * texel_len;
                    let end = start + texel_len;
                    if end <= row_bytes {
                        row[start..end].copy_from_slice(&texel[..texel_len]);
                    }
                }
                let fill_res = obj
                    .state
                    .host
                    .map_buffer(staging_id, 0, staging_size)
                    .and_then(|mut mapped| {
                        let mut write_res = Ok(());
                        for y in 0..u64::from(h) {
                            if let Err(e) = mapped.write(y * row_pitch_u64, &row) {
                                write_res = Err(e);
                                break;
                            }
                        }
                        obj.state.host.unmap_buffer(mapped);
                        write_res
                    });
                if let Err(e) = fill_res {
                    obj.state.host.destroy_buffer(staging_id);
                    rec.record_err_for(op, Err(e));
                    continue;
                }
                rec.scratch_buffers.push(staging_id);
                prepared.push(PreparedRect {
                    x0,
                    y0,
                    w,
                    h,
                    row_pitch,
                    slice_pitch,
                    buffer: staging_id,
                });
            }
            if prepared.is_empty() {
                return;
            }
            rec.end_pass_if_active(&*obj.state.host);
            let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
                return;
            };
            let barrier_to_dst = Barrier::texture(
                tex_id,
                range,
                ResourceState::UnorderedAccess,
                ResourceState::CopyDest,
            );
            let r = obj.state.host.barriers(cmd, &[barrier_to_dst]);
            rec.record_op_for(op, r, ReplayOpRef::Barriers(&[barrier_to_dst]));
            for rect in prepared {
                if res_dim == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                    let slice_range = SubresourceRange {
                        aspect: format.aspect(),
                        base_mip: sub.base_mip,
                        mip_count: 1,
                        base_layer: 0,
                        layer_count: 1,
                    };
                    for z in 0..tex_d {
                        let copy = BufferTextureCopy {
                            buffer: rect.buffer,
                            buffer_offset: 0,
                            row_pitch: rect.row_pitch,
                            slice_pitch: rect.slice_pitch,
                            texture: TextureSubresource {
                                texture: tex_id,
                                subresource: slice_range,
                                offset: Offset3::new(rect.x0, rect.y0, z),
                            },
                            extent: Extent3::new(rect.w, rect.h, 1),
                        };
                        let r = obj.state.host.copy_buffer_to_texture(cmd, &copy);
                        rec.record_op_for(op, r, ReplayOpRef::CopyBufferToTexture(&copy));
                    }
                } else {
                    for layer in sub.base_layer..sub.base_layer.saturating_add(sub.layer_count) {
                        let layer_range = SubresourceRange {
                            aspect: format.aspect(),
                            base_mip: sub.base_mip,
                            mip_count: 1,
                            base_layer: layer,
                            layer_count: 1,
                        };
                        let copy = BufferTextureCopy {
                            buffer: rect.buffer,
                            buffer_offset: 0,
                            row_pitch: rect.row_pitch,
                            slice_pitch: rect.slice_pitch,
                            texture: TextureSubresource {
                                texture: tex_id,
                                subresource: layer_range,
                                offset: Offset3::new(rect.x0, rect.y0, 0),
                            },
                            extent: Extent3::new(rect.w, rect.h, 1),
                        };
                        let r = obj.state.host.copy_buffer_to_texture(cmd, &copy);
                        rec.record_op_for(op, r, ReplayOpRef::CopyBufferToTexture(&copy));
                    }
                }
            }
            let barrier_to_uav = Barrier::texture(
                tex_id,
                range,
                ResourceState::CopyDest,
                ResourceState::UnorderedAccess,
            );
            let r = obj.state.host.barriers(cmd, &[barrier_to_uav]);
            rec.record_op_for(op, r, ReplayOpRef::Barriers(&[barrier_to_uav]));
            if let (Some(dual), Some(aspect)) = (dual, dual_aspect) {
                mark_dual_plane_dirty(
                    dual,
                    aspect,
                    sub.base_mip,
                    1,
                    sub.base_layer,
                    sub.layer_count,
                    DirtyState::StorageDirty,
                    None,
                    Some(ResourceState::UnorderedAccess),
                );
            }
        }
        _ => {}
    }
}

nyxia_guest_fn! {
/// `ID3D12GraphicsCommandList::ClearUnorderedAccessViewUint` (public slot 49).
pub(in crate::cmdlist) unsafe extern "win64" fn cmd_clear_unordered_access_view_uint(
    this: *mut c_void,
    view_gpu_handle: D3D12_GPU_DESCRIPTOR_HANDLE,
    view_cpu_handle: D3D12_CPU_DESCRIPTOR_HANDLE,
    p_resource: *mut c_void,
    values: *const [u32; 4],
    num_rects: u32,
    p_rects: *const D3D12_RECT,
) {
    // SAFETY: `record_clear_uav` validates `this`, handles, resource alignment, `values` non-null,
    // and `p_rects` layout before invoking the closure to read `values`.
    unsafe {
        record_clear_uav(
            "ClearUnorderedAccessViewUint",
            this,
            view_gpu_handle,
            view_cpu_handle,
            p_resource,
            !values.is_null(),
            || UavClearValue::Uint(std::ptr::read_unaligned(values)),
            num_rects,
            p_rects,
        );
    }
}
}

nyxia_guest_fn! {
/// `ID3D12GraphicsCommandList::ClearUnorderedAccessViewFloat` (public slot 50).
pub(in crate::cmdlist) unsafe extern "win64" fn cmd_clear_unordered_access_view_float(
    this: *mut c_void,
    view_gpu_handle: D3D12_GPU_DESCRIPTOR_HANDLE,
    view_cpu_handle: D3D12_CPU_DESCRIPTOR_HANDLE,
    p_resource: *mut c_void,
    values: *const [f32; 4],
    num_rects: u32,
    p_rects: *const D3D12_RECT,
) {
    // SAFETY: `record_clear_uav` validates `this`, handles, resource alignment, `values` non-null,
    // and `p_rects` layout before invoking the closure to read `values`.
    unsafe {
        record_clear_uav(
            "ClearUnorderedAccessViewFloat",
            this,
            view_gpu_handle,
            view_cpu_handle,
            p_resource,
            !values.is_null(),
            || UavClearValue::Float(std::ptr::read_unaligned(values)),
            num_rects,
            p_rects,
        );
    }
}
}

#[cfg(test)]
mod range_tests {
    use super::guest_view_range;

    #[test]
    fn a_view_keeps_its_offset_when_the_memory_behind_the_buffer_moves() {
        let base = 0x1_0000_0000;
        assert_eq!(
            guest_view_range(base + 1024, 1024, base, 4096),
            Some((1024, 1024))
        );
        // Cut at the end of the resource.
        assert_eq!(
            guest_view_range(base + 4000, 1024, base, 4096),
            Some((4000, 96))
        );
        // Outside the resource, or without a guest address, the host address decides.
        assert_eq!(guest_view_range(base + 4096, 16, base, 4096), None);
        assert_eq!(guest_view_range(base - 1, 16, base, 4096), None);
        assert_eq!(guest_view_range(0, 16, base, 4096), None);
        assert_eq!(guest_view_range(base, 16, 0, 4096), None);
    }
}
