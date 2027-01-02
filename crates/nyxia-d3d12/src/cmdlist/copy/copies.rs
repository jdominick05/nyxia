//! Buffer and texture copy handlers (`CopyBufferRegion`, `CopyTextureRegion`, `CopyResource`).

use crate::resource::{DirtyState, DualDepthUavState, ID3D12Resource, ResourceHandle};
use crate::trace::{
    CopyPath, DepthUavSyncDiag, is_depth_or_typeless_texture, opaque_buffer_id, opaque_texture_id,
    record_copy_path, trace_cmdlist_copy, trace_depth_uav_sync_op,
};
use crate::types::{
    D3D12_BOX, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
    DXGI_FORMAT_B4G4R4A4_UNORM, unpack_b4g4r4a4_to_b8g8r8a8,
};
use gantry_host_api::command::{
    BufferCopy, BufferRange, BufferTextureCopy, CommandListKind, Extent3, Offset3, TextureCopy,
    TextureSubresource,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, TextureAspect, TextureDimension,
};
use gantry_host_api::{CommandListId, GpuError, HostGpu};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::Arc;

use super::super::barriers::{
    decode_d3d12_plane, default_subresource_extent, mark_dual_plane_dirty, mark_dual_range_dirty,
    single_texture_subresource, sync_dual_plane_storage_to_depth, sync_dual_range_storage_to_depth,
};
use super::super::epoch_pin::{
    resolve_buffer_subrange_for_recording, resolve_two_buffer_subranges_for_recording,
};
use super::super::readback::PendingB4g4r4a4Readback;
use super::super::recording::{Recording, ReplayOpRef};
use super::super::{ID3D12GraphicsCommandList, ffi_read_aligned, ffi_read_opt_aligned};
use super::footprint::{
    buffer_texture_copy_byte_span, clamp_bc_edge_extent, footprint_slice_pitch_and_origin_offset,
};
use super::mips::{MipChain, record_mip_chain};

fn subresource_plane(rd: &D3D12_RESOURCE_DESC, subresource_index: u32) -> u32 {
    let mips = u32::from(rd.mip_levels).max(1);
    let layers = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(rd.depth_or_array_size).max(1)
    };
    decode_d3d12_plane(subresource_index, mips, layers)
}

#[allow(clippy::too_many_arguments)]
fn sync_dual_subresource_storage_to_depth(
    host: &dyn HostGpu,
    rec: &mut Recording,
    cmd: CommandListId,
    dual: &DualDepthUavState,
    sub: &TextureSubresource,
    op_name: &'static str,
    rd: &D3D12_RESOURCE_DESC,
    after_depth_state: Option<ResourceState>,
) {
    let aspect = sub.subresource.aspect;
    if matches!(aspect, TextureAspect::Depth | TextureAspect::Stencil) {
        if let Some((storage_id, storage_fmt)) = dual.storage_for_aspect(aspect) {
            sync_dual_plane_storage_to_depth(
                host,
                rec,
                cmd,
                dual,
                aspect,
                storage_id,
                storage_fmt,
                op_name,
                rd,
                sub.subresource.base_mip,
                1,
                sub.subresource.base_layer,
                1,
                after_depth_state,
                None,
            );
        }
    } else {
        sync_dual_range_storage_to_depth(
            host,
            rec,
            cmd,
            dual,
            op_name,
            rd,
            sub.subresource.base_mip,
            1,
            sub.subresource.base_layer,
            1,
            after_depth_state,
            None,
        );
    }
}

nyxia_guest_fn! {
pub(in crate::cmdlist) unsafe extern "win64" fn cmd_copy_buffer_region(
    this: *mut c_void,
    dst_resource: *mut c_void,
    dst_offset: u64,
    src_resource: *mut c_void,
    src_offset: u64,
    num_bytes: u64,
) {
    // SAFETY: Valid command list and resource pointers.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12Resource` pointers.
    let (Some(dst), Some(src)) = (unsafe { ID3D12Resource::from_raw(dst_resource) }, unsafe {
        ID3D12Resource::from_raw(src_resource)
    }) else {
        return;
    };
    if !dst.state.inner.is_buffer() || !src.state.inner.is_buffer() {
        return;
    }
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fresh = rec.recording_epoch.is_none();
    let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
        return;
    };
    let Some((mut rec, cmd, dst_h, src_h)) = resolve_two_buffer_subranges_for_recording(
        obj,
        rec,
        cmd,
        fresh,
        &dst.state.inner,
        dst_offset,
        num_bytes,
        &src.state.inner,
        src_offset,
        num_bytes,
        "CopyBufferRegion",
    ) else {
        return;
    };
    rec.end_pass_if_active(&*obj.state.host);
    let (dst_buf, src_buf) = (dst_h.buf_id, src_h.buf_id);
    let (dst_off, src_off) = (dst_h.host_offset, src_h.host_offset);
    let copy = BufferCopy::new(
        BufferRange::new(src_buf, src_off, num_bytes),
        dst_buf,
        dst_off,
    );
    let shadow_mode = obj.state.rt_control.diag_psb_uma_mode()
        == crate::rt_control::DiagPsbUmaMode::ShadowArena;
    let active_shadow = shadow_mode
        .then(|| obj.state.shadow_arena().map(Arc::as_ref))
        .flatten();
    let cmd_kind = rec
        .active_segment()
        .map_or(CommandListKind::Graphics, |s| s.kind);
    if cmd_kind != CommandListKind::Copy
        && let Err(e) = rec.restore_shadow_indirect_chunks_to_uav(&*obj.state.host, cmd)
    {
        rec.record_err_for("ShadowRestoreIndirectChunks", Err(e));
        return;
    }
    let r = super::super::shadow_arena::emit_shadow_aware_buffer_copy(
        &*obj.state.host,
        cmd,
        cmd_kind,
        copy,
        active_shadow,
        obj.state.rt_control.diag_shadow_anchors_enabled(),
    );
    // Retain the original (pre-redirect) `BufferCopy` in `replay_ops` so replaying after shadow
    // creation, refresh, or eviction resolves against the live `ShadowArenaOwner` state (`#1054`).
    rec.record_op_for("CopyBufferRegion", r, ReplayOpRef::CopyBuffer(&copy));
}
}
nyxia_guest_fn! {
pub(in crate::cmdlist) unsafe extern "win64" fn cmd_copy_texture_region(
    this: *mut c_void,
    dst_loc: *const D3D12_TEXTURE_COPY_LOCATION,
    dst_x: u32,
    dst_y: u32,
    dst_z: u32,
    src_loc: *const D3D12_TEXTURE_COPY_LOCATION,
    src_box: *const D3D12_BOX,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // Validate nullability and natural alignment of `dst_loc`, `src_loc`, and optional `src_box`
    // before reading any of them, then copy each once into an owned value before resource
    // resolution, taking the recording lock, or ending any active render pass.
    // `src_box == NULL` remains valid and denotes a whole-subresource copy.
    if dst_loc.is_null()
        || !(dst_loc as usize).is_multiple_of(align_of::<D3D12_TEXTURE_COPY_LOCATION>())
        || src_loc.is_null()
        || !(src_loc as usize).is_multiple_of(align_of::<D3D12_TEXTURE_COPY_LOCATION>())
        || (!src_box.is_null() && !(src_box as usize).is_multiple_of(align_of::<D3D12_BOX>()))
    {
        return;
    }
    // SAFETY: Non-null and natural alignment of `dst_loc`, `src_loc`, and any non-null `src_box`
    // were validated above; each is copied once into an owned value.
    let Some(dst) = (unsafe { ffi_read_aligned(dst_loc) }) else {
        return;
    };
    // SAFETY: Validated non-null and aligned above.
    let Some(src) = (unsafe { ffi_read_aligned(src_loc) }) else {
        return;
    };
    // SAFETY: Validated null or aligned above.
    let Some(src_box_val) = (unsafe { ffi_read_opt_aligned(src_box) }) else {
        return;
    };
    if dst.resource.is_null()
        || src.resource.is_null()
        || !(dst.resource as usize).is_multiple_of(align_of::<ID3D12Resource>())
        || !(src.resource as usize).is_multiple_of(align_of::<ID3D12Resource>())
    {
        return;
    }
    // SAFETY: Both resource pointers were checked non-null and aligned to `ID3D12Resource`.
    let (Some(dst_res), Some(src_res)) =
        (unsafe { ID3D12Resource::from_raw(dst.resource) }, unsafe {
            ID3D12Resource::from_raw(src.resource)
        })
    else {
        return;
    };
    let (box_extent, src_offset) = match src_box_val {
        None => (None, Offset3::ZERO),
        Some(b) => {
            // Public D3D12: an empty source box is a no-op.
            if b.left >= b.right || b.top >= b.bottom || b.front >= b.back {
                record_copy_path(CopyPath::RegionEmptyBox);
                return;
            }
            (
                Some(Extent3::new(
                    b.right - b.left,
                    b.bottom - b.top,
                    b.back - b.front,
                )),
                Offset3::new(b.left, b.top, b.front),
            )
        }
    };

    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fresh = rec.recording_epoch.is_none();
    let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
        return;
    };

    let emit_copy_trace = |rd: &crate::types::D3D12_RESOURCE_DESC,
                           loc: &D3D12_TEXTURE_COPY_LOCATION,
                           state: &'static str,
                           sync_dir: &'static str| {
        if is_depth_or_typeless_texture(rd.format, rd.flags) {
            let subresource = if loc.ty == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX {
                // SAFETY: `loc.ty == SUBRESOURCE_INDEX`.
                unsafe { loc.u.subresource_index }
            } else {
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES
            };
            trace_depth_uav_sync_op(&DepthUavSyncDiag {
                op: "CopyTextureRegion",
                res_dxgi_fmt: rd.format,
                res_flags: rd.flags,
                subresource,
                before: state,
                after: state,
                before_raw: 0,
                after_raw: 0,
                sync_dir,
            });
        }
    };

    match (
        dst.ty,
        dst_res.state.inner.handle,
        src.ty,
        src_res.state.inner.handle,
    ) {
        // Texture -> Buffer
        (
            D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            ResourceHandle::Buffer(_),
            D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            ResourceHandle::Texture { id: tex_id, format },
        ) => {
            // SAFETY: `src.ty == SUBRESOURCE_INDEX` and `dst.ty == PLACED_FOOTPRINT`.
            let src_sub_index = unsafe { src.u.subresource_index };
            let fp = unsafe { dst.u.placed_footprint };
            let src_sub = single_texture_subresource(
                tex_id,
                format,
                &src_res.state.inner.desc,
                src_sub_index,
                true,
            );
            let src_mip_ext = default_subresource_extent(
                &src_res.state.inner.desc,
                src_sub.subresource.base_mip,
            );
            let extent = match box_extent {
                Some(b) => clamp_bc_edge_extent(format, src_mip_ext, src_offset, b),
                // The whole subresource, no further than the footprint reaches. A footprint
                // larger than the subresource does not widen the copy.
                None => Extent3::new(
                    fp.width.max(1).min(src_mip_ext.width),
                    fp.height.max(1).min(src_mip_ext.height),
                    fp.depth.max(1).min(src_mip_ext.depth),
                ),
            };
            let is_b4g4r4a4 = src_res.state.inner.desc.format == DXGI_FORMAT_B4G4R4A4_UNORM
                && format == Format::B8G8R8A8Unorm;
            let (dst_res_off, dst_res_span) = if is_b4g4r4a4 {
                if extent.width == 0 || extent.height == 0 || extent.depth == 0 {
                    return;
                }
                let Some(dst_row_bytes) = extent.width.checked_mul(2) else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let fp_h = fp.height.max(extent.height);
                let Some(dst_slice_pitch) = u64::from(fp.row_pitch).checked_mul(u64::from(fp_h))
                else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let dst_origin_off = u64::from(dst_z)
                    .checked_mul(dst_slice_pitch)
                    .and_then(|v| {
                        v.checked_add(u64::from(dst_y).checked_mul(u64::from(fp.row_pitch))?)
                    })
                    .and_then(|v| v.checked_add(u64::from(dst_x).checked_mul(2)?));
                let Some(base_off) = dst_origin_off.and_then(|v| fp.offset.checked_add(v)) else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let Some(span) = u64::from(extent.depth - 1)
                    .checked_mul(dst_slice_pitch)
                    .and_then(|v| {
                        v.checked_add(
                            u64::from(extent.height - 1).checked_mul(u64::from(fp.row_pitch))?,
                        )
                    })
                    .and_then(|v| v.checked_add(u64::from(dst_row_bytes)))
                else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                (base_off, span)
            } else {
                let Ok((slice_pitch, dst_origin_off)) = footprint_slice_pitch_and_origin_offset(
                    format,
                    src_sub.subresource.aspect,
                    &fp,
                    extent,
                    Offset3::new(dst_x, dst_y, dst_z),
                ) else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let Some(base_off) = fp.offset.checked_add(dst_origin_off) else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let span = buffer_texture_copy_byte_span(format, fp.row_pitch, slice_pitch, extent);
                (base_off, span)
            };
            let Some((mut rec, cmd, dst_h)) = resolve_buffer_subrange_for_recording(
                obj,
                rec,
                cmd,
                fresh,
                &dst_res.state.inner,
                dst_res_off,
                dst_res_span,
                "CopyTextureRegion",
            ) else {
                return;
            };
            rec.end_pass_if_active(&*obj.state.host);
            let buf_id = dst_h.buf_id;
            let dst_host_off = dst_h.host_offset;
            if let Some(dual) = src_res.state.inner.dual_depth_uav.as_ref() {
                sync_dual_subresource_storage_to_depth(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    dual,
                    &src_sub,
                    "CopyTextureRegion",
                    &src_res.state.inner.desc,
                    Some(ResourceState::CopySource),
                );
            }
            emit_copy_trace(&dst_res.state.inner.desc, &dst, "CopyDest", "copy_dst");
            emit_copy_trace(&src_res.state.inner.desc, &src, "CopySource", "copy_src");
            let mut is_b4g4r4a4_staging = false;
            let copy = if is_b4g4r4a4 {
                is_b4g4r4a4_staging = true;
                if extent.width == 0 || extent.height == 0 || extent.depth == 0 {
                    return;
                }
                let Some(dst_row_bytes) = extent.width.checked_mul(2) else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                if fp.row_pitch < dst_row_bytes {
                    rec.record_err_for(
                        "CopyTextureRegion",
                        Err(GpuError::InvalidArgument("row pitch is too small")),
                    );
                    return;
                }
                let fp_h = fp.height.max(extent.height);
                let Some(dst_slice_pitch) = u64::from(fp.row_pitch).checked_mul(u64::from(fp_h))
                else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let dst_base_off = dst_res_off;
                let Some(dst_end) = dst_base_off.checked_add(dst_res_span) else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                if dst_end > dst_res.state.inner.desc.width {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                }
                let Some(staging_row_bytes) = extent.width.checked_mul(4) else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let Some(staging_row_pitch) =
                    staging_row_bytes.checked_next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)
                else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let Some(staging_slice_pitch) = staging_row_pitch.checked_mul(extent.height) else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let Some(staging_size) =
                    u64::from(staging_slice_pitch).checked_mul(u64::from(extent.depth))
                else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let staging_desc = BufferDesc::new(
                    staging_size,
                    BufferUsage {
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Readback);
                let staging_id = match obj.state.host.create_buffer(&staging_desc) {
                    Ok(id) => id,
                    Err(e) => {
                        rec.record_err_for("CopyTextureRegion", Err(e));
                        return;
                    }
                };
                rec.scratch_buffers.push(staging_id);
                rec.pending_b4g4r4a4_readbacks.push(PendingB4g4r4a4Readback {
                    staging_id,
                    staging_row_pitch,
                    staging_slice_pitch,
                    dst_res: Arc::clone(&dst_res.state.inner),
                    dst_buf_id: buf_id,
                    dst_base_off,
                    dst_row_pitch: fp.row_pitch,
                    dst_slice_pitch,
                    extent,
                });
                BufferTextureCopy {
                    buffer: staging_id,
                    buffer_offset: 0,
                    row_pitch: staging_row_pitch,
                    slice_pitch: staging_slice_pitch,
                    texture: src_sub.at(src_offset),
                    extent,
                }
            } else {
                if dst_x != 0 || dst_y != 0 || dst_z != 0 {
                    record_copy_path(CopyPath::RegionToBufferOffset);
                }
                let (slice_pitch, _) = match footprint_slice_pitch_and_origin_offset(
                    format,
                    src_sub.subresource.aspect,
                    &fp,
                    extent,
                    Offset3::new(dst_x, dst_y, dst_z),
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        rec.record_err_for("CopyTextureRegion", Err(e));
                        return;
                    }
                };
                BufferTextureCopy {
                    buffer: buf_id,
                    buffer_offset: dst_host_off,
                    row_pitch: fp.row_pitch,
                    slice_pitch,
                    texture: src_sub.at(src_offset),
                    extent,
                }
            };
            let mut exec_copy = copy;
            let mut dst_shadow_chunk = None;
            let shadow_mode = obj.state.rt_control.diag_psb_uma_mode()
                == crate::rt_control::DiagPsbUmaMode::ShadowArena;
            if !is_b4g4r4a4_staging
                && shadow_mode
                && let Some(sa) = obj.state.shadow_arena().map(Arc::as_ref)
                && sa.has_any()
                && let Some(entry) = sa.get(copy.buffer)
            {
                let span = buffer_texture_copy_byte_span(
                    format,
                    copy.row_pitch,
                    copy.slice_pitch,
                    copy.extent,
                );
                if span > 0
                    && let Ok((chunk_buf, off_in_chunk, _)) =
                        entry.resolve_chunk_range(copy.buffer_offset, span)
                {
                    let cmd_kind = rec
                        .active_segment()
                        .map_or(CommandListKind::Graphics, |s| s.kind);
                    if cmd_kind != CommandListKind::Copy
                        && let Err(e) =
                            rec.restore_shadow_indirect_chunks_to_uav(&*obj.state.host, cmd)
                    {
                        rec.record_err_for("ShadowRestoreIndirectChunks", Err(e));
                        return;
                    }
                    match sa.promote_range_to_shadow(
                        &*obj.state.host,
                        cmd,
                        cmd_kind,
                        copy.buffer,
                        copy.buffer_offset,
                        span,
                        super::super::shadow_arena::PromoteMode::ReadModifyWrite,
                    ) {
                        Ok(_) => {
                            let to_dst = gantry_host_api::command::Barrier::buffer(
                                chunk_buf,
                                ResourceState::UnorderedAccess,
                                ResourceState::CopyDest,
                            );
                            let _ = obj.state.host.barriers(cmd, &[to_dst]);
                            exec_copy.buffer = chunk_buf;
                            exec_copy.buffer_offset = off_in_chunk;
                            dst_shadow_chunk = Some(chunk_buf);
                        }
                        Err(e) => {
                            rec.record_err_for("CopyTextureRegion", Err(e));
                            return;
                        }
                    }
                }
            }
            let r = obj.state.host.copy_texture_to_buffer(cmd, &exec_copy);
            if r.is_ok()
                && let Some(chunk_buf) = dst_shadow_chunk
            {
                let to_uav = gantry_host_api::command::Barrier::buffer(
                    chunk_buf,
                    ResourceState::CopyDest,
                    ResourceState::UnorderedAccess,
                );
                let _ = obj.state.host.barriers(cmd, &[to_uav]);
            }
            rec.record_op_for(
                "CopyTextureRegion",
                r,
                ReplayOpRef::CopyTextureToBuffer(&copy),
            );
            trace_cmdlist_copy(
                "CopyTextureRegion",
                "tex_to_buf",
                opaque_texture_id(tex_id),
                opaque_buffer_id(buf_id),
                u64::from(extent.width),
                extent.height,
                extent.depth,
            );
        }
        // Buffer -> Texture
        (
            D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            ResourceHandle::Texture { id: tex_id, format },
            D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            ResourceHandle::Buffer(_),
        ) => {
            // SAFETY: `dst.ty == SUBRESOURCE_INDEX` and `src.ty == PLACED_FOOTPRINT`.
            let dst_sub_index = unsafe { dst.u.subresource_index };
            let fp = unsafe { src.u.placed_footprint };
            let dst_sub = single_texture_subresource(
                tex_id,
                format,
                &dst_res.state.inner.desc,
                dst_sub_index,
                true,
            );
            let dst_offset = Offset3::new(dst_x, dst_y, dst_z);
            let dst_mip_ext = default_subresource_extent(
                &dst_res.state.inner.desc,
                dst_sub.subresource.base_mip,
            );
            let raw_extent = box_extent.unwrap_or_else(|| {
                Extent3::new(fp.width.max(1), fp.height.max(1), fp.depth.max(1))
            });
            let extent = clamp_bc_edge_extent(format, dst_mip_ext, dst_offset, raw_extent);
            let is_b4g4r4a4 = dst_res.state.inner.desc.format == DXGI_FORMAT_B4G4R4A4_UNORM
                && format == Format::B8G8R8A8Unorm;
            let (src_res_off, src_res_span) = if is_b4g4r4a4 {
                if extent.width == 0 || extent.height == 0 || extent.depth == 0 {
                    return;
                }
                let Some(src_row_bytes) = extent.width.checked_mul(2) else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let fp_h = fp.height.max(extent.height);
                let Some(src_slice_pitch) = u64::from(fp.row_pitch).checked_mul(u64::from(fp_h))
                else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let src_origin_off = u64::from(src_offset.z)
                    .checked_mul(src_slice_pitch)
                    .and_then(|v| {
                        v.checked_add(u64::from(src_offset.y).checked_mul(u64::from(fp.row_pitch))?)
                    })
                    .and_then(|v| v.checked_add(u64::from(src_offset.x).checked_mul(2)?));
                let Some(base_off) = src_origin_off.and_then(|v| fp.offset.checked_add(v)) else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let Some(span) = u64::from(extent.depth - 1)
                    .checked_mul(src_slice_pitch)
                    .and_then(|v| {
                        v.checked_add(
                            u64::from(extent.height - 1).checked_mul(u64::from(fp.row_pitch))?,
                        )
                    })
                    .and_then(|v| v.checked_add(u64::from(src_row_bytes)))
                else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                (base_off, span)
            } else {
                let Ok((slice_pitch, src_origin_off)) = footprint_slice_pitch_and_origin_offset(
                    format,
                    dst_sub.subresource.aspect,
                    &fp,
                    extent,
                    src_offset,
                ) else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let Some(base_off) = fp.offset.checked_add(src_origin_off) else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let span = buffer_texture_copy_byte_span(format, fp.row_pitch, slice_pitch, extent);
                (base_off, span)
            };
            let Some((mut rec, cmd, src_h)) = resolve_buffer_subrange_for_recording(
                obj,
                rec,
                cmd,
                fresh,
                &src_res.state.inner,
                src_res_off,
                src_res_span,
                "CopyTextureRegion",
            ) else {
                return;
            };
            rec.end_pass_if_active(&*obj.state.host);
            let buf_id = src_h.buf_id;
            let src_host_off = src_h.host_offset;
            if let Some(dual) = dst_res.state.inner.dual_depth_uav.as_ref() {
                sync_dual_subresource_storage_to_depth(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    dual,
                    &dst_sub,
                    "CopyTextureRegion",
                    &dst_res.state.inner.desc,
                    Some(ResourceState::CopyDest),
                );
            }
            emit_copy_trace(&dst_res.state.inner.desc, &dst, "CopyDest", "copy_dst");
            emit_copy_trace(&src_res.state.inner.desc, &src, "CopySource", "copy_src");
            let mut is_b4g4r4a4_staging = false;
            let copy = if is_b4g4r4a4 {
                is_b4g4r4a4_staging = true;
                if extent.width == 0 || extent.height == 0 || extent.depth == 0 {
                    return;
                }
                let Some(src_row_bytes) = extent.width.checked_mul(2) else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                if fp.row_pitch < src_row_bytes {
                    rec.record_err_for(
                        "CopyTextureRegion",
                        Err(GpuError::InvalidArgument("row pitch is too small")),
                    );
                    return;
                }
                let Some(dst_row_bytes) = extent.width.checked_mul(4) else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let Some(dst_row_pitch) =
                    dst_row_bytes.checked_next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)
                else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let Some(dst_slice_pitch) = dst_row_pitch.checked_mul(extent.height) else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let Some(staging_size) =
                    u64::from(dst_slice_pitch).checked_mul(u64::from(extent.depth))
                else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let fp_h = fp.height.max(extent.height);
                let Some(src_slice_pitch) = u64::from(fp.row_pitch).checked_mul(u64::from(fp_h))
                else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let src_base_off = src_host_off;
                if usize::try_from(src_res_span).is_err() {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                }
                let src_span = src_res_span;
                // Flush any persistently mapped CPU shadow writes into the host buffer first.
                let _ = src_res.state.inner.flush_upload_if_mapped();
                let mut src_bytes = vec![0u8; src_span as usize];
                let read_res = obj
                    .state
                    .host
                    .map_buffer(buf_id, src_base_off, src_span)
                    .and_then(|mut mapped| {
                        let r = mapped.read(0, &mut src_bytes);
                        obj.state.host.unmap_buffer(mapped);
                        r
                    });
                if let Err(e) = read_res {
                    rec.record_err_for("CopyTextureRegion", Err(e));
                    return;
                }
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
                        rec.record_err_for("CopyTextureRegion", Err(e));
                        return;
                    }
                };
                let mut dst_row = vec![0u8; dst_row_bytes as usize];
                let write_res = obj
                    .state
                    .host
                    .map_buffer(staging_id, 0, staging_size)
                    .and_then(|mut mapped| {
                        let mut r = Ok(());
                        'outer: for z in 0..u64::from(extent.depth) {
                            for y in 0..u64::from(extent.height) {
                                let src_off = (z * src_slice_pitch + y * u64::from(fp.row_pitch))
                                    as usize;
                                let src_end = src_off + src_row_bytes as usize;
                                unpack_b4g4r4a4_to_b8g8r8a8(
                                    &src_bytes[src_off..src_end],
                                    &mut dst_row,
                                );
                                let dst_off =
                                    z * u64::from(dst_slice_pitch) + y * u64::from(dst_row_pitch);
                                if let Err(e) = mapped.write(dst_off, &dst_row) {
                                    r = Err(e);
                                    break 'outer;
                                }
                            }
                        }
                        obj.state.host.unmap_buffer(mapped);
                        r
                    });
                if let Err(e) = write_res {
                    obj.state.host.destroy_buffer(staging_id);
                    rec.record_err_for("CopyTextureRegion", Err(e));
                    return;
                }
                rec.scratch_buffers.push(staging_id);
                BufferTextureCopy {
                    buffer: staging_id,
                    buffer_offset: 0,
                    row_pitch: dst_row_pitch,
                    slice_pitch: dst_slice_pitch,
                    texture: dst_sub.at(Offset3::new(dst_x, dst_y, dst_z)),
                    extent,
                }
            } else {
                if src_offset != Offset3::ZERO {
                    record_copy_path(CopyPath::RegionFromBufferOrigin);
                }
                let (slice_pitch, _) = match footprint_slice_pitch_and_origin_offset(
                    format,
                    dst_sub.subresource.aspect,
                    &fp,
                    extent,
                    src_offset,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        rec.record_err_for("CopyTextureRegion", Err(e));
                        return;
                    }
                };
                BufferTextureCopy {
                    buffer: buf_id,
                    buffer_offset: src_host_off,
                    row_pitch: fp.row_pitch,
                    slice_pitch,
                    texture: dst_sub.at(dst_offset),
                    extent,
                }
            };
            let mut exec_copy = copy;
            let mut src_shadow_chunk = None;
            let shadow_mode = obj.state.rt_control.diag_psb_uma_mode()
                == crate::rt_control::DiagPsbUmaMode::ShadowArena;
            if !is_b4g4r4a4_staging
                && shadow_mode
                && let Some(sa) = obj.state.shadow_arena().map(Arc::as_ref)
                && sa.has_any()
            {
                let span = buffer_texture_copy_byte_span(
                    format,
                    copy.row_pitch,
                    copy.slice_pitch,
                    copy.extent,
                );
                let cmd_kind = rec
                    .active_segment()
                    .map_or(CommandListKind::Graphics, |s| s.kind);
                if cmd_kind != CommandListKind::Copy
                    && span > 0
                    && let Some(entry) = sa.get(copy.buffer)
                    && let Some(end) = copy.buffer_offset.checked_add(span)
                    && end <= entry.total_bytes
                    && entry.classify_range(copy.buffer_offset, end)
                        != super::super::shadow_arena::RangeClassification::AllGuest
                    && let Ok((_, _, chunk_buf)) = entry.resolve_range(copy.buffer_offset, span)
                    && let Err(e) =
                        rec.restore_shadow_chunk_indirect_to_uav(&*obj.state.host, cmd, chunk_buf)
                {
                    rec.record_err_for("CopyTextureRegion", Err(e));
                    return;
                }
                match sa.resolve_read_buffer(
                    &*obj.state.host,
                    cmd,
                    cmd_kind,
                    copy.buffer,
                    copy.buffer_offset,
                    span,
                ) {
                    Ok(Some(resolved)) if resolved.is_shadow => {
                        if let Err(e) = rec.restore_shadow_chunk_indirect_to_uav(
                            &*obj.state.host,
                            cmd,
                            resolved.buffer_id,
                        ) {
                            rec.record_err_for("CopyTextureRegion", Err(e));
                            return;
                        }
                        let barrier = gantry_host_api::command::Barrier::buffer(
                            resolved.buffer_id,
                            ResourceState::UnorderedAccess,
                            ResourceState::CopySource,
                        );
                        if let Err(e) = obj.state.host.barriers(cmd, &[barrier]) {
                            rec.record_err_for("CopyTextureRegion", Err(e));
                            return;
                        }
                        exec_copy.buffer = resolved.buffer_id;
                        exec_copy.buffer_offset = resolved.offset;
                        src_shadow_chunk = Some(resolved.buffer_id);
                    }
                    Ok(_) => {}
                    Err(e) => {
                        rec.record_err_for("CopyTextureRegion", Err(e));
                        return;
                    }
                }
            }
            let r = obj.state.host.copy_buffer_to_texture(cmd, &exec_copy);
            if let Some(chunk_buf) = src_shadow_chunk {
                let to_uav = gantry_host_api::command::Barrier::buffer(
                    chunk_buf,
                    ResourceState::CopySource,
                    ResourceState::UnorderedAccess,
                );
                if let Err(e) = obj.state.host.barriers(cmd, &[to_uav]) {
                    rec.record_err_for("CopyTextureRegion", Err(e));
                }
            }
            rec.record_op_for(
                "CopyTextureRegion",
                r,
                ReplayOpRef::CopyBufferToTexture(&copy),
            );
            trace_cmdlist_copy(
                "CopyTextureRegion",
                "buf_to_tex",
                opaque_buffer_id(buf_id),
                opaque_texture_id(tex_id),
                u64::from(extent.width),
                extent.height,
                extent.depth,
            );
            if let Some(dual) = dst_res.state.inner.dual_depth_uav.as_ref() {
                let dst_aspect = dst_sub.subresource.aspect;
                if matches!(dst_aspect, TextureAspect::Depth | TextureAspect::Stencil) {
                    mark_dual_plane_dirty(
                        dual,
                        dst_aspect,
                        dst_sub.subresource.base_mip,
                        1,
                        dst_sub.subresource.base_layer,
                        1,
                        DirtyState::DepthDirty,
                        Some(ResourceState::CopyDest),
                        None,
                    );
                } else {
                    mark_dual_range_dirty(
                        dual,
                        dst_sub.subresource.base_mip,
                        1,
                        dst_sub.subresource.base_layer,
                        1,
                        DirtyState::DepthDirty,
                        Some(ResourceState::CopyDest),
                        None,
                    );
                }
            }
        }
        // Texture -> Texture
        (
            D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            ResourceHandle::Texture {
                id: dst_tex,
                format: dst_fmt,
            },
            D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            ResourceHandle::Texture {
                id: src_tex,
                format: src_fmt,
            },
        ) => {
            rec.end_pass_if_active(&*obj.state.host);
            // SAFETY: both `dst.ty` and `src.ty` are `SUBRESOURCE_INDEX`.
            let dst_sub_index = unsafe { dst.u.subresource_index };
            let src_sub_index = unsafe { src.u.subresource_index };
            let dst_plane = subresource_plane(&dst_res.state.inner.desc, dst_sub_index);
            let src_plane = subresource_plane(&src_res.state.inner.desc, src_sub_index);
            let split_aspect =
                src_fmt.has_stencil() != dst_fmt.has_stencil() || src_plane > 0 || dst_plane > 0;
            let dst_sub = single_texture_subresource(
                dst_tex,
                dst_fmt,
                &dst_res.state.inner.desc,
                dst_sub_index,
                split_aspect,
            );
            let src_sub = single_texture_subresource(
                src_tex,
                src_fmt,
                &src_res.state.inner.desc,
                src_sub_index,
                split_aspect,
            );
            if let Some(dual) = src_res.state.inner.dual_depth_uav.as_ref() {
                sync_dual_subresource_storage_to_depth(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    dual,
                    &src_sub,
                    "CopyTextureRegion",
                    &src_res.state.inner.desc,
                    Some(ResourceState::CopySource),
                );
            }
            if let Some(dual) = dst_res.state.inner.dual_depth_uav.as_ref() {
                sync_dual_subresource_storage_to_depth(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    dual,
                    &dst_sub,
                    "CopyTextureRegion",
                    &dst_res.state.inner.desc,
                    Some(ResourceState::CopyDest),
                );
            }
            emit_copy_trace(&dst_res.state.inner.desc, &dst, "CopyDest", "copy_dst");
            emit_copy_trace(&src_res.state.inner.desc, &src, "CopySource", "copy_src");
            let src_mip_ext = default_subresource_extent(
                &src_res.state.inner.desc,
                src_sub.subresource.base_mip,
            );
            let extent = match box_extent {
                Some(b) => clamp_bc_edge_extent(src_fmt, src_mip_ext, src_offset, b),
                None => src_mip_ext,
            };
            let copy = TextureCopy {
                src: src_sub.at(src_offset),
                dst: dst_sub.at(Offset3::new(dst_x, dst_y, dst_z)),
                extent,
            };
            let r = obj.state.host.copy_texture(cmd, &copy);
            rec.record_op_for("CopyTextureRegion", r, ReplayOpRef::CopyTexture(&copy));
            trace_cmdlist_copy(
                "CopyTextureRegion",
                "tex_to_tex",
                opaque_texture_id(src_tex),
                opaque_texture_id(dst_tex),
                u64::from(extent.width),
                extent.height,
                extent.depth,
            );
            if let Some(dual) = dst_res.state.inner.dual_depth_uav.as_ref() {
                let dst_aspect = dst_sub.subresource.aspect;
                if matches!(dst_aspect, TextureAspect::Depth | TextureAspect::Stencil) {
                    mark_dual_plane_dirty(
                        dual,
                        dst_aspect,
                        dst_sub.subresource.base_mip,
                        1,
                        dst_sub.subresource.base_layer,
                        1,
                        DirtyState::DepthDirty,
                        Some(ResourceState::CopyDest),
                        None,
                    );
                } else {
                    mark_dual_range_dirty(
                        dual,
                        dst_sub.subresource.base_mip,
                        1,
                        dst_sub.subresource.base_layer,
                        1,
                        DirtyState::DepthDirty,
                        Some(ResourceState::CopyDest),
                        None,
                    );
                }
            }
        }
        _ => {}
    }
}
}

nyxia_guest_fn! {
pub(in crate::cmdlist) unsafe extern "win64" fn cmd_copy_resource(
    this: *mut c_void,
    dst_resource: *mut c_void,
    src_resource: *mut c_void,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12Resource` pointers.
    let (Some(dst), Some(src)) = (unsafe { ID3D12Resource::from_raw(dst_resource) }, unsafe {
        ID3D12Resource::from_raw(src_resource)
    }) else {
        return;
    };
    // What is copied onto itself holds what it would be given, and the host refuses such a copy.
    // Two resources can stand for one texture.
    let onto_itself = match (dst.state.inner.handle, src.state.inner.handle) {
        (ResourceHandle::Texture { id: dst, .. }, ResourceHandle::Texture { id: src, .. }) => {
            dst == src
        }
        _ => std::ptr::eq(dst, src),
    };
    if onto_itself {
        return;
    }
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let fresh = rec.recording_epoch.is_none();
    let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
        return;
    };
    match (dst.state.inner.handle, src.state.inner.handle) {
        (ResourceHandle::Buffer(_), ResourceHandle::Buffer(_)) => {
            let size = dst.state.inner.desc.width.min(src.state.inner.desc.width);
            let Some((mut rec, cmd, dst_h, src_h)) = resolve_two_buffer_subranges_for_recording(
                obj,
                rec,
                cmd,
                fresh,
                &dst.state.inner,
                0,
                size,
                &src.state.inner,
                0,
                size,
                "CopyResource",
            ) else {
                return;
            };
            rec.end_pass_if_active(&*obj.state.host);
            let (dst_buf, src_buf) = (dst_h.buf_id, src_h.buf_id);
            let dst_off = dst_h.host_offset;
            let src_off = src_h.host_offset;
            if dst_off.checked_add(size).is_none() || src_off.checked_add(size).is_none() {
                rec.record_err_for("CopyResource", Err(GpuError::OutOfRange));
                return;
            }
            let copy = BufferCopy::new(BufferRange::new(src_buf, src_off, size), dst_buf, dst_off);
            let shadow_mode = obj.state.rt_control.diag_psb_uma_mode()
                == crate::rt_control::DiagPsbUmaMode::ShadowArena;
            let active_shadow = shadow_mode
                .then(|| obj.state.shadow_arena().map(Arc::as_ref))
                .flatten();
            let cmd_kind = rec
                .active_segment()
                .map_or(CommandListKind::Graphics, |s| s.kind);
            if cmd_kind != CommandListKind::Copy
                && let Err(e) = rec.restore_shadow_indirect_chunks_to_uav(&*obj.state.host, cmd)
            {
                rec.record_err_for("ShadowRestoreIndirectChunks", Err(e));
                return;
            }
            let r = super::super::shadow_arena::emit_shadow_aware_buffer_copy(
                &*obj.state.host,
                cmd,
                cmd_kind,
                copy,
                active_shadow,
                obj.state.rt_control.diag_shadow_anchors_enabled(),
            );
            // Retain the original (pre-redirect) `BufferCopy` in `replay_ops` so replaying after
            // shadow creation, refresh, or eviction resolves against live shadow state (`#1054`).
            rec.record_op_for("CopyResource", r, ReplayOpRef::CopyBuffer(&copy));
            trace_cmdlist_copy(
                "CopyResource",
                "buf_to_buf",
                opaque_buffer_id(src_buf),
                opaque_buffer_id(dst_buf),
                size,
                1,
                1,
            );
        }
        (
            ResourceHandle::Texture {
                id: dst_tex,
                format: dst_fmt,
            },
            ResourceHandle::Texture {
                id: src_tex,
                format: src_fmt,
            },
        ) => {
            rec.end_pass_if_active(&*obj.state.host);
            if let Some(dual) = src.state.inner.dual_depth_uav.as_ref() {
                sync_dual_range_storage_to_depth(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    dual,
                    "CopyResource",
                    &src.state.inner.desc,
                    0,
                    dual.mip_levels,
                    0,
                    dual.depth_or_array,
                    Some(ResourceState::CopySource),
                    None,
                );
            }
            if let Some(dual) = dst.state.inner.dual_depth_uav.as_ref() {
                sync_dual_range_storage_to_depth(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    dual,
                    "CopyResource",
                    &dst.state.inner.desc,
                    0,
                    dual.mip_levels,
                    0,
                    dual.depth_or_array,
                    Some(ResourceState::CopyDest),
                    None,
                );
            }
            if is_depth_or_typeless_texture(dst.state.inner.desc.format, dst.state.inner.desc.flags)
            {
                trace_depth_uav_sync_op(&DepthUavSyncDiag {
                    op: "CopyResource",
                    res_dxgi_fmt: dst.state.inner.desc.format,
                    res_flags: dst.state.inner.desc.flags,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    before: "CopyDest",
                    after: "CopyDest",
                    before_raw: 0,
                    after_raw: 0,
                    sync_dir: "copy_dst",
                });
            }
            if is_depth_or_typeless_texture(src.state.inner.desc.format, src.state.inner.desc.flags)
            {
                trace_depth_uav_sync_op(&DepthUavSyncDiag {
                    op: "CopyResource",
                    res_dxgi_fmt: src.state.inner.desc.format,
                    res_flags: src.state.inner.desc.flags,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    before: "CopySource",
                    after: "CopySource",
                    before_raw: 0,
                    after_raw: 0,
                    sync_dir: "copy_src",
                });
            }
            let (mip_levels, array_layers, base_w, base_h, base_d, is_1d, is_3d) =
                match obj.state.host.texture_desc(src_tex) {
                    Ok(td) => (
                        td.mip_levels.max(1),
                        td.array_layers.max(1),
                        td.width.max(1),
                        td.height.max(1),
                        td.depth.max(1),
                        td.dimension == TextureDimension::D1,
                        td.dimension == TextureDimension::D3,
                    ),
                    Err(_) => {
                        let rd = &src.state.inner.desc;
                        let is_1d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
                        let is_3d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
                        (
                            u32::from(rd.mip_levels).max(1),
                            if is_3d {
                                1
                            } else {
                                u32::from(rd.depth_or_array_size).max(1)
                            },
                            rd.width.min(u64::from(u32::MAX)).max(1) as u32,
                            if is_1d { 1 } else { rd.height.max(1) },
                            if is_3d {
                                u32::from(rd.depth_or_array_size).max(1)
                            } else {
                                1
                            },
                            is_1d,
                            is_3d,
                        )
                    }
                };
            let source_has_several = mip_levels > 1 || array_layers > 1;
            // Both resources have the same counts in a valid call; a mip or slice that only
            // the source has is left out rather than failing the list.
            let (mip_levels, array_layers) = match obj.state.host.texture_desc(dst_tex) {
                Ok(td) => (
                    mip_levels.min(td.mip_levels.max(1)),
                    array_layers.min(td.array_layers.max(1)),
                ),
                Err(_) => (mip_levels, array_layers),
            };
            record_copy_path(CopyPath::Resource);
            if source_has_several {
                record_copy_path(CopyPath::ResourceMultiSubresource);
            }
            let chain = MipChain {
                format: src_fmt,
                src: (src_tex, src_fmt.aspect()),
                dst: (dst_tex, dst_fmt.aspect()),
                mips: mip_levels,
                slices: array_layers,
            };
            let any_ok = record_mip_chain(&*obj.state.host, &mut rec, cmd, &chain, |mip| {
                Extent3::new(
                    base_w.checked_shr(mip).unwrap_or(0).max(1),
                    if is_1d {
                        1
                    } else {
                        base_h.checked_shr(mip).unwrap_or(0).max(1)
                    },
                    if is_3d {
                        base_d.checked_shr(mip).unwrap_or(0).max(1)
                    } else {
                        1
                    },
                )
            });
            trace_cmdlist_copy(
                "CopyResource",
                "tex_to_tex",
                opaque_texture_id(src_tex),
                opaque_texture_id(dst_tex),
                u64::from(base_w),
                base_h,
                if is_3d { base_d } else { array_layers },
            );
            if any_ok && let Some(dual) = dst.state.inner.dual_depth_uav.as_ref() {
                mark_dual_range_dirty(
                    dual,
                    0,
                    dual.mip_levels,
                    0,
                    dual.depth_or_array,
                    DirtyState::DepthDirty,
                    Some(ResourceState::CopyDest),
                    None,
                );
            }
        }
        _ => {}
    }
}
}
