//! Resource/buffer/texture copies, clears (RTV/DSV/UAV), and MSAA resolve handlers.

use crate::heap::{CpuDescriptorSlot, UavTextureSubresource, decode_gpu_handle};
use crate::resource::{DirtyState, DualDepthUavState, ID3D12Resource, ResourceHandle};
use crate::trace::{
    DepthUavSyncDiag, d3d12_trace_enabled, is_depth_or_typeless_texture, is_depth_uav_sync_target,
    opaque_buffer_id, opaque_texture_id, trace_cmdlist_copy, trace_depth_uav_sync_op,
};
use crate::types::{
    D3D12_BOX, D3D12_CLEAR_FLAG_DEPTH, D3D12_CLEAR_FLAG_STENCIL, D3D12_CLEAR_FLAGS,
    D3D12_COMMAND_LIST_TYPE_COPY, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_GPU_DESCRIPTOR_HANDLE,
    D3D12_RECT, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, DXGI_FORMAT,
    DXGI_FORMAT_B4G4R4A4_UNORM, DXGI_FORMAT_UNKNOWN, dxgi_to_format, unpack_b4g4r4a4_to_b8g8r8a8,
};
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferRange, BufferTextureCopy, ClearColor, CommandListKind,
    Extent3, Offset3, TextureCopy, TextureResolve, TextureSubresource,
};
use gantry_host_api::descriptor::{BufferView, Descriptor};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    copy_compatible,
};
use gantry_host_api::{BufferId, CommandListId, GpuError, HostGpu, TextureViewId};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::barriers::{
    decode_d3d12_plane, default_subresource_extent, mark_dual_plane_dirty, mark_dual_range_dirty,
    single_texture_subresource, sync_dual_plane_depth_to_storage, sync_dual_plane_storage_to_depth,
    sync_dual_range_storage_to_depth, transition_dual_backing_range,
};
use super::readback::PendingB4g4r4a4Readback;
use super::recording::{Recording, ReplayOp};
use super::roots::ffi_array;
use super::{
    ID3D12GraphicsCommandList, default_kind_for_type, ffi_read_aligned, ffi_read_opt_aligned,
    is_active_cmdlist,
};

/// Validate optional clear-rectangle array arguments (`NumRects`, `pRects`) before handle
/// resolution, recording lock, render-pass ending, or host calls.
///
/// Public D3D12 permits `num_rects == 0` (ignoring `rects`, including `NULL`) for a full-view
/// clear. Positive counts require a non-null, naturally aligned `D3D12_RECT` pointer and a
/// checked slice-safe byte layout via [`ffi_array`]. Because `HostGpu` clear APIs take no
/// sub-rectangle list, validated non-empty rect arrays currently still execute as a full clear.
///
/// # Safety
///
/// When `num_rects > 0` and `rects` is non-null and aligned for `D3D12_RECT`, the caller must
/// guarantee that `rects` points to `num_rects` initialized, readable `D3D12_RECT` values.
unsafe fn validate_clear_rects(num_rects: u32, rects: *const D3D12_RECT) -> bool {
    if num_rects == 0 {
        return true;
    }
    // SAFETY: Caller guarantees readable `D3D12_RECT` elements when non-null and aligned;
    // `ffi_array` rejects null, misaligned, and overflowing layouts without dereferencing.
    unsafe { ffi_array(rects, num_rects, u32::MAX) }.is_some()
}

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
pub(super) unsafe extern "win64" fn cmd_copy_buffer_region(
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
    let (ResourceHandle::Buffer(dst_buf), ResourceHandle::Buffer(src_buf)) =
        (dst.state.inner.handle, src.state.inner.handle)
    else {
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(cmd) = rec.active_segment_id_pinned() else {
        return;
    };
    let (Some(dst_off), Some(src_off)) = (
        dst_offset.checked_add(dst.state.inner.host_buffer_offset()),
        src_offset.checked_add(src.state.inner.host_buffer_offset()),
    ) else {
        rec.record_err_for("CopyBufferRegion", Err(GpuError::OutOfRange));
        return;
    };
    let copy = BufferCopy::new(
        BufferRange::new(src_buf, src_off, num_bytes),
        dst_buf,
        dst_off,
    );
    let r = obj.state.host.copy_buffer(cmd, &copy);
    rec.record_op_for("CopyBufferRegion", r, ReplayOp::CopyBuffer(copy));
}
}
nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_copy_texture_region(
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
        Some(b) => (
            Some(Extent3::new(
                b.right.saturating_sub(b.left),
                b.bottom.saturating_sub(b.top),
                b.back.saturating_sub(b.front).max(1),
            )),
            Offset3::new(b.left, b.top, b.front),
        ),
    };

    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(cmd) = rec.active_segment_id_pinned() else {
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
            ResourceHandle::Buffer(buf_id),
            D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            ResourceHandle::Texture { id: tex_id, format },
        ) => {
            // SAFETY: `src.ty == SUBRESOURCE_INDEX`.
            let src_sub_index = unsafe { src.u.subresource_index };
            let src_sub = single_texture_subresource(
                tex_id,
                format,
                &src_res.state.inner.desc,
                src_sub_index,
                true,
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
            emit_copy_trace(&dst_res.state.inner.desc, &dst, "CopyDest", "copy_dst");
            emit_copy_trace(&src_res.state.inner.desc, &src, "CopySource", "copy_src");
            // SAFETY: `dst.ty == PLACED_FOOTPRINT`.
            let fp = unsafe { dst.u.placed_footprint };
            let extent = box_extent.unwrap_or_else(|| {
                Extent3::new(fp.width.max(1), fp.height.max(1), fp.depth.max(1))
            });
            let copy = if src_res.state.inner.desc.format == DXGI_FORMAT_B4G4R4A4_UNORM
                && format == Format::B8G8R8A8Unorm
            {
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
                let dst_origin_off = u64::from(dst_z)
                    .checked_mul(dst_slice_pitch)
                    .and_then(|v| {
                        v.checked_add(u64::from(dst_y).checked_mul(u64::from(fp.row_pitch))?)
                    })
                    .and_then(|v| v.checked_add(u64::from(dst_x).checked_mul(2)?));
                let Some(dst_base_off) = dst_origin_off.and_then(|v| fp.offset.checked_add(v))
                else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let dst_span = u64::from(extent.depth - 1)
                    .checked_mul(dst_slice_pitch)
                    .and_then(|v| {
                        v.checked_add(
                            u64::from(extent.height - 1).checked_mul(u64::from(fp.row_pitch))?,
                        )
                    })
                    .and_then(|v| v.checked_add(u64::from(dst_row_bytes)));
                let Some(dst_end) = dst_span.and_then(|n| dst_base_off.checked_add(n)) else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                if dst_end > dst_res.state.inner.desc.width {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                }
                let Some(host_dst_base_off) =
                    dst_base_off.checked_add(dst_res.state.inner.host_buffer_offset())
                else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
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
                    dst_base_off: host_dst_base_off,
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
                let Some(buffer_offset) =
                    fp.offset.checked_add(dst_res.state.inner.host_buffer_offset())
                else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let slice_pitch = fp.row_pitch.saturating_mul(extent.height);
                BufferTextureCopy {
                    buffer: buf_id,
                    buffer_offset,
                    row_pitch: fp.row_pitch,
                    slice_pitch,
                    texture: src_sub.at(src_offset),
                    extent,
                }
            };
            let r = obj.state.host.copy_texture_to_buffer(cmd, &copy);
            rec.record_op_for(
                "CopyTextureRegion",
                r,
                ReplayOp::CopyTextureToBuffer(copy),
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
            ResourceHandle::Buffer(buf_id),
        ) => {
            // SAFETY: `dst.ty == SUBRESOURCE_INDEX`.
            let dst_sub_index = unsafe { dst.u.subresource_index };
            let dst_sub = single_texture_subresource(
                tex_id,
                format,
                &dst_res.state.inner.desc,
                dst_sub_index,
                true,
            );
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
            // SAFETY: `src.ty == PLACED_FOOTPRINT`.
            let fp = unsafe { src.u.placed_footprint };
            let extent = box_extent.unwrap_or_else(|| {
                Extent3::new(fp.width.max(1), fp.height.max(1), fp.depth.max(1))
            });
            let copy = if dst_res.state.inner.desc.format == DXGI_FORMAT_B4G4R4A4_UNORM
                && format == Format::B8G8R8A8Unorm
            {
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
                let src_origin_off = u64::from(src_offset.z)
                    .checked_mul(src_slice_pitch)
                    .and_then(|v| {
                        v.checked_add(u64::from(src_offset.y).checked_mul(u64::from(fp.row_pitch))?)
                    })
                    .and_then(|v| v.checked_add(u64::from(src_offset.x).checked_mul(2)?));
                let Some(src_base_off) = src_origin_off
                    .and_then(|v| fp.offset.checked_add(v))
                    .and_then(|v| v.checked_add(src_res.state.inner.host_buffer_offset()))
                else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let src_span = u64::from(extent.depth - 1)
                    .checked_mul(src_slice_pitch)
                    .and_then(|v| {
                        v.checked_add(
                            u64::from(extent.height - 1).checked_mul(u64::from(fp.row_pitch))?,
                        )
                    })
                    .and_then(|v| v.checked_add(u64::from(src_row_bytes)));
                let Some(src_span) = src_span.filter(|&n| usize::try_from(n).is_ok()) else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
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
                let Some(buffer_offset) =
                    fp.offset.checked_add(src_res.state.inner.host_buffer_offset())
                else {
                    rec.record_err_for("CopyTextureRegion", Err(GpuError::OutOfRange));
                    return;
                };
                let slice_pitch = fp.row_pitch.saturating_mul(extent.height);
                BufferTextureCopy {
                    buffer: buf_id,
                    buffer_offset,
                    row_pitch: fp.row_pitch,
                    slice_pitch,
                    texture: dst_sub.at(Offset3::new(dst_x, dst_y, dst_z)),
                    extent,
                }
            };
            let r = obj.state.host.copy_buffer_to_texture(cmd, &copy);
            rec.record_op_for(
                "CopyTextureRegion",
                r,
                ReplayOp::CopyBufferToTexture(copy),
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
            let extent = box_extent.unwrap_or_else(|| {
                default_subresource_extent(&src_res.state.inner.desc, src_sub.subresource.base_mip)
            });
            let copy = TextureCopy {
                src: src_sub.at(src_offset),
                dst: dst_sub.at(Offset3::new(dst_x, dst_y, dst_z)),
                extent,
            };
            let r = obj.state.host.copy_texture(cmd, &copy);
            rec.record_op_for("CopyTextureRegion", r, ReplayOp::CopyTexture(copy));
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
pub(super) unsafe extern "win64" fn cmd_copy_resource(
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
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(cmd) = rec.active_segment_id_pinned() else {
        return;
    };
    match (dst.state.inner.handle, src.state.inner.handle) {
        (ResourceHandle::Buffer(dst_buf), ResourceHandle::Buffer(src_buf)) => {
            let size = dst.state.inner.desc.width.min(src.state.inner.desc.width);
            let dst_off = dst.state.inner.host_buffer_offset();
            let src_off = src.state.inner.host_buffer_offset();
            if dst_off.checked_add(size).is_none() || src_off.checked_add(size).is_none() {
                rec.record_err_for("CopyResource", Err(GpuError::OutOfRange));
                return;
            }
            let copy = BufferCopy::new(BufferRange::new(src_buf, src_off, size), dst_buf, dst_off);
            let r = obj.state.host.copy_buffer(cmd, &copy);
            rec.record_op_for("CopyResource", r, ReplayOp::CopyBuffer(copy));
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
            let extent = Extent3::new(
                src.state.inner.desc.width as u32,
                src.state.inner.desc.height,
                u32::from(src.state.inner.desc.depth_or_array_size).max(1),
            );
            let copy = TextureCopy {
                src: TextureSubresource::whole(src_tex, src_fmt.aspect()),
                dst: TextureSubresource::whole(dst_tex, dst_fmt.aspect()),
                extent,
            };
            let r = obj.state.host.copy_texture(cmd, &copy);
            rec.record_op_for("CopyResource", r, ReplayOp::CopyTexture(copy));
            trace_cmdlist_copy(
                "CopyResource",
                "tex_to_tex",
                opaque_texture_id(src_tex),
                opaque_texture_id(dst_tex),
                u64::from(extent.width),
                extent.height,
                extent.depth,
            );
            if let Some(dual) = dst.state.inner.dual_depth_uav.as_ref() {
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
nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_clear_depth_stencil_view(
    this: *mut c_void,
    dsv: D3D12_CPU_DESCRIPTOR_HANDLE,
    clear_flags: D3D12_CLEAR_FLAGS,
    depth: f32,
    stencil: u8,
    num_rects: u32,
    rects: *const D3D12_RECT,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearDepthStencilView",
            "null_this",
            1,
            false,
            true,
        );
        return;
    };
    // Validate rect array arguments before handle resolution, pass ending, or host calls.
    // Valid non-empty rect arrays still perform a full clear because `HostGpu` depth-stencil
    // clear APIs take no sub-rectangles.
    // SAFETY: Caller guarantees `num_rects` readable `D3D12_RECT` values when non-null and
    // aligned; invalid pointers/counts are rejected before dereferencing.
    if !unsafe { validate_clear_rects(num_rects, rects) } {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearDepthStencilView",
            "invalid_rects",
            1,
            false,
            true,
        );
        return;
    }
    let Some(resolved) = obj.state.descriptors.resolve_cpu_handle(dsv) else {
        let reason = if dsv.ptr == 0 {
            "zero_handle"
        } else {
            "unresolved"
        };
        crate::trace::trace_cmdlist_rt_rejected("ClearDepthStencilView", reason, 1, false, true);
        return;
    };
    if resolved.entry.desc.ty != D3D12_DESCRIPTOR_HEAP_TYPE_DSV {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearDepthStencilView",
            "wrong_heap",
            1,
            false,
            true,
        );
        return;
    }
    let (view, dsv_tex_id, dsv_mip, dsv_base_layer, dsv_layer_count, dsv_res_dxgi_fmt, dsv_res_flags) = {
        let slots = resolved
            .entry
            .slots
            .read()
            .unwrap_or_else(|p| p.into_inner());
        match slots.get(resolved.slot as usize) {
            Some(CpuDescriptorSlot::Dsv {
                view,
                texture,
                mip,
                base_layer,
                layer_count,
                res_dxgi_fmt,
                res_flags,
                ..
            }) => (
                *view,
                *texture,
                *mip,
                *base_layer,
                *layer_count,
                *res_dxgi_fmt,
                *res_flags,
            ),
            _ => {
                crate::trace::trace_cmdlist_rt_rejected(
                    "ClearDepthStencilView",
                    "slot_empty",
                    1,
                    false,
                    true,
                );
                return;
            }
        }
    };
    if is_depth_or_typeless_texture(dsv_res_dxgi_fmt, dsv_res_flags) {
        trace_depth_uav_sync_op(&DepthUavSyncDiag {
            op: "ClearDepthStencilView",
            res_dxgi_fmt: dsv_res_dxgi_fmt,
            res_flags: dsv_res_flags,
            subresource: dsv_mip,
            before: "DepthStencilWrite",
            after: "DepthStencilWrite",
            before_raw: clear_flags,
            after_raw: 0,
            sync_dir: "clear_dsv",
        });
    }
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(cmd) = rec.active_segment_id_pinned() else {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearDepthStencilView",
            "no_segment",
            1,
            false,
            true,
        );
        return;
    };
    let dual = obj
        .state
        .dual_depth_uav_textures
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .get(&dsv_tex_id)
        .cloned();
    let clear_d = (clear_flags & D3D12_CLEAR_FLAG_DEPTH) != 0;
    let clear_s = (clear_flags & D3D12_CLEAR_FLAG_STENCIL) != 0;
    let selective = obj.state.host.features().selective_depth_stencil_clears && (clear_d != clear_s);
    if let Some(dual) = dual {
        let dummy_desc = D3D12_RESOURCE_DESC {
            format: dsv_res_dxgi_fmt,
            flags: dsv_res_flags,
            ..Default::default()
        };
        if selective {
            let cleared_aspect = if clear_d {
                TextureAspect::Depth
            } else {
                TextureAspect::Stencil
            };
            if let Some((storage_id, storage_fmt)) = dual.storage_for_aspect(cleared_aspect) {
                sync_dual_plane_storage_to_depth(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    &dual,
                    cleared_aspect,
                    storage_id,
                    storage_fmt,
                    "ClearDepthStencilView",
                    &dummy_desc,
                    dsv_mip,
                    1,
                    dsv_base_layer,
                    dsv_layer_count,
                    Some(ResourceState::DepthStencilWrite),
                    None,
                );
            }
            mark_dual_plane_dirty(
                &dual,
                cleared_aspect,
                dsv_mip,
                1,
                dsv_base_layer,
                dsv_layer_count,
                DirtyState::DepthDirty,
                Some(ResourceState::DepthStencilWrite),
                None,
            );
        } else {
            sync_dual_range_storage_to_depth(
                &*obj.state.host,
                &mut rec,
                cmd,
                &dual,
                "ClearDepthStencilView",
                &dummy_desc,
                dsv_mip,
                1,
                dsv_base_layer,
                dsv_layer_count,
                Some(ResourceState::DepthStencilWrite),
                None,
            );
            mark_dual_range_dirty(
                &dual,
                dsv_mip,
                1,
                dsv_base_layer,
                dsv_layer_count,
                DirtyState::DepthDirty,
                Some(ResourceState::DepthStencilWrite),
                None,
            );
        }
    }
    let (r, op) = if selective {
            let d = clear_d.then_some(depth);
            let s = clear_s.then_some(stencil);
            (
                obj.state.host.clear_depth_stencil_planes(cmd, view, d, s),
                ReplayOp::ClearDepthStencilPlanes {
                    view,
                    depth: d,
                    stencil: s,
                },
            )
        } else {
            (
                obj.state
                    .host
                    .clear_depth_stencil(cmd, view, depth, stencil),
                ReplayOp::ClearDepthStencil {
                    view,
                    depth,
                    stencil,
                },
            )
        };
    if r.is_ok() {
        rec.push_replay_op(op);
    } else if let Err(e) = &r {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearDepthStencilView",
            crate::trace::classify_host_pipeline_error(e),
            1,
            false,
            true,
        );
    }
    rec.record_err_for("ClearDepthStencilView", r);
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_clear_render_target_view(
    this: *mut c_void,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    color_rgba: *const [f32; 4],
    num_rects: u32,
    rects: *const D3D12_RECT,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearRenderTargetView",
            "null_this",
            1,
            false,
            false,
        );
        return;
    };
    if color_rgba.is_null() {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearRenderTargetView",
            "null_color",
            1,
            false,
            false,
        );
        return;
    }
    // Validate rect array arguments before handle resolution, reading `color_rgba`, pass ending,
    // or host calls. Valid non-empty rect arrays still perform a full clear because
    // `HostGpu::clear_render_target` takes no sub-rectangles.
    // SAFETY: Caller guarantees `num_rects` readable `D3D12_RECT` values when non-null and
    // aligned; invalid pointers/counts are rejected before dereferencing.
    if !unsafe { validate_clear_rects(num_rects, rects) } {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearRenderTargetView",
            "invalid_rects",
            1,
            false,
            false,
        );
        return;
    }
    let Some(resolved) = obj.state.descriptors.resolve_cpu_handle(rtv) else {
        let reason = if rtv.ptr == 0 {
            "zero_handle"
        } else {
            "unresolved"
        };
        crate::trace::trace_cmdlist_rt_rejected("ClearRenderTargetView", reason, 1, false, false);
        return;
    };
    if resolved.entry.desc.ty != D3D12_DESCRIPTOR_HEAP_TYPE_RTV {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearRenderTargetView",
            "wrong_heap",
            1,
            false,
            false,
        );
        return;
    }
    let (view, rtv_tex_id) = {
        let slots = resolved
            .entry
            .slots
            .read()
            .unwrap_or_else(|p| p.into_inner());
        match slots.get(resolved.slot as usize) {
            Some(CpuDescriptorSlot::Rtv { view, texture, .. }) => (*view, *texture),
            _ => {
                crate::trace::trace_cmdlist_rt_rejected(
                    "ClearRenderTargetView",
                    "slot_empty",
                    1,
                    false,
                    false,
                );
                return;
            }
        }
    };
    // SAFETY: Checked non-null; the fixed four-float scalar color is read once with an unaligned
    // read after the RTV handle/type/slot is validated, so no alignment precondition applies.
    let color = unsafe { std::ptr::read_unaligned(color_rgba) };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(cmd) = rec.active_segment_id_pinned() else {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearRenderTargetView",
            "no_segment",
            1,
            false,
            false,
        );
        return;
    };
    let r = obj.state.host.clear_render_target(cmd, view, color);
    match &r {
        Ok(()) => {
            rec.push_replay_op(ReplayOp::ClearRenderTarget { view, color });
            crate::trace::record_render_target_clear();
            crate::trace::trace_cmdlist_rt_event(
                "ClearRenderTargetView",
                1,
                false,
                Some(rtv_tex_id),
            );
            crate::trace::trace_cmdlist_clear_rt_color(
                color[0] != 0.0 || color[1] != 0.0 || color[2] != 0.0,
                color[3] != 0.0,
            );
        }
        Err(e) => {
            crate::trace::trace_cmdlist_rt_rejected(
                "ClearRenderTargetView",
                crate::trace::classify_host_pipeline_error(e),
                1,
                false,
                false,
            );
        }
    }
    rec.record_err_for("ClearRenderTargetView", r);
}
}
/// Hard cap on per-call staging allocation size for texture `ClearUAV` lowering (64 MiB).
const MAX_UAV_CLEAR_STAGING_BYTES: u64 = 64 * 1024 * 1024;

/// Reusable upload staging buffer size for chunked buffer `ClearUAV` lowering (256 KiB).
const UAV_BUFFER_CLEAR_CHUNK_BYTES: u64 = 256 * 1024;

pub(super) fn align_up_u64(val: u64, align: u64) -> Option<u64> {
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

/// Convert an IEEE-754 `f32` to `f16` bits using round-to-nearest-even.
pub(super) fn f32_to_f16_bits(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        let nan_mant = (mant >> 13).max(1) as u16;
        return sign | 0x7C00 | nan_mant;
    }
    if exp == 0 {
        return sign;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased >= -14 {
        let half_exp = ((unbiased + 15) as u32) << 10;
        let round_bit = 0x0000_1000;
        let sticky = mant & 0x0000_0FFF;
        let half_mant = mant >> 13;
        let mut res = half_exp | half_mant;
        if (mant & round_bit) != 0 && (sticky != 0 || (half_mant & 1) != 0) {
            res += 1;
            if res >= 0x7C00 {
                return sign | 0x7C00;
            }
        }
        return sign | (res as u16);
    }
    if unbiased >= -25 {
        let shift = (-14 - unbiased) as u32;
        let sig = mant | 0x0080_0000;
        let right = shift + 13;
        let half_mant = sig >> right;
        let rem_mask = (1u32 << right) - 1;
        let rem = sig & rem_mask;
        let halfway = 1u32 << (right - 1);
        let mut res = half_mant;
        if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
            res += 1;
        }
        return sign | (res as u16);
    }
    sign
}

/// Convert a non-negative `f32` to an unsigned float with a 5-bit exponent (bias 15) and
/// `mant_bits` mantissa bits (6 for `R11G11B10Float` R/G, 5 for B).
pub(super) fn f32_to_ufloat_bits(f: f32, mant_bits: u32) -> u32 {
    if f.is_nan() {
        return (0x1F << mant_bits) | 1;
    }
    if f <= 0.0 {
        return 0;
    }
    let bits = f.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return 0x1F << mant_bits;
    }
    if exp == 0 {
        return 0;
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return 0x1F << mant_bits;
    }
    let shift = 23 - mant_bits;
    if unbiased >= -14 {
        let u_exp = ((unbiased + 15) as u32) << mant_bits;
        let u_mant = mant >> shift;
        let rem_mask = (1u32 << shift) - 1;
        let rem = mant & rem_mask;
        let halfway = 1u32 << (shift - 1);
        let mut res = u_exp | u_mant;
        if rem > halfway || (rem == halfway && (u_mant & 1) != 0) {
            res += 1;
            if res >= (0x1F << mant_bits) {
                return 0x1F << mant_bits;
            }
        }
        return res;
    }
    let right = (-14 - unbiased) as u32 + shift;
    if right >= 25 {
        return 0;
    }
    let sig = mant | 0x0080_0000;
    let u_mant = sig >> right;
    let rem_mask = (1u32 << right) - 1;
    let rem = sig & rem_mask;
    let halfway = 1u32 << (right - 1);
    let mut res = u_mant;
    if rem > halfway || (rem == halfway && (u_mant & 1) != 0) {
        res += 1;
    }
    res
}

fn float_to_unorm(f: f32, max_val: u32) -> u32 {
    if f.is_nan() || f <= 0.0 {
        0
    } else if f >= 1.0 {
        max_val
    } else {
        (f * max_val as f32 + 0.5).floor() as u32
    }
}

fn linear_to_srgb(f: f32) -> f32 {
    if f.is_nan() || f <= 0.0 {
        0.0
    } else if f >= 1.0 {
        1.0
    } else if f <= 0.003_130_8 {
        f * 12.92
    } else {
        1.055 * f.powf(1.0 / 2.4) - 0.055
    }
}

fn float_to_snorm(f: f32, max_mag: i32) -> i32 {
    if f.is_nan() || f == 0.0 {
        0
    } else if f >= 1.0 {
        max_mag
    } else if f <= -1.0 {
        -max_mag
    } else {
        let scaled = f * max_mag as f32;
        if scaled >= 0.0 {
            (scaled + 0.5).floor() as i32
        } else {
            (scaled - 0.5).ceil() as i32
        }
    }
}

/// Pack a `ClearUnorderedAccessViewUint` color value into one little-endian texel.
///
/// Returns `None` for depth/stencil, block-compressed, shared-exponent, or unmapped formats.
pub(super) fn pack_uav_clear_texel_uint(format: Format, v: [u32; 4]) -> Option<([u8; 16], usize)> {
    let mut out = [0u8; 16];
    let len = match format {
        Format::R32G32B32A32Float | Format::R32G32B32A32Uint | Format::R32G32B32A32Sint => {
            out[0..4].copy_from_slice(&v[0].to_le_bytes());
            out[4..8].copy_from_slice(&v[1].to_le_bytes());
            out[8..12].copy_from_slice(&v[2].to_le_bytes());
            out[12..16].copy_from_slice(&v[3].to_le_bytes());
            16
        }
        Format::R32G32B32Float => {
            out[0..4].copy_from_slice(&v[0].to_le_bytes());
            out[4..8].copy_from_slice(&v[1].to_le_bytes());
            out[8..12].copy_from_slice(&v[2].to_le_bytes());
            12
        }
        Format::R32G32Float | Format::R32G32Uint | Format::R32G32Sint => {
            out[0..4].copy_from_slice(&v[0].to_le_bytes());
            out[4..8].copy_from_slice(&v[1].to_le_bytes());
            8
        }
        Format::R32Float | Format::R32Uint | Format::R32Sint => {
            out[0..4].copy_from_slice(&v[0].to_le_bytes());
            4
        }
        Format::R16G16B16A16Float
        | Format::R16G16B16A16Unorm
        | Format::R16G16B16A16Snorm
        | Format::R16G16B16A16Uint
        | Format::R16G16B16A16Sint => {
            out[0..2].copy_from_slice(&(v[0] as u16).to_le_bytes());
            out[2..4].copy_from_slice(&(v[1] as u16).to_le_bytes());
            out[4..6].copy_from_slice(&(v[2] as u16).to_le_bytes());
            out[6..8].copy_from_slice(&(v[3] as u16).to_le_bytes());
            8
        }
        Format::R16G16Float
        | Format::R16G16Unorm
        | Format::R16G16Snorm
        | Format::R16G16Uint
        | Format::R16G16Sint => {
            out[0..2].copy_from_slice(&(v[0] as u16).to_le_bytes());
            out[2..4].copy_from_slice(&(v[1] as u16).to_le_bytes());
            4
        }
        Format::R16Float
        | Format::R16Unorm
        | Format::R16Snorm
        | Format::R16Uint
        | Format::R16Sint => {
            out[0..2].copy_from_slice(&(v[0] as u16).to_le_bytes());
            2
        }
        Format::R8G8B8A8Unorm
        | Format::R8G8B8A8UnormSrgb
        | Format::R8G8B8A8Snorm
        | Format::R8G8B8A8Uint
        | Format::R8G8B8A8Sint => {
            out[0] = v[0] as u8;
            out[1] = v[1] as u8;
            out[2] = v[2] as u8;
            out[3] = v[3] as u8;
            4
        }
        Format::B8G8R8A8Unorm | Format::B8G8R8A8UnormSrgb => {
            out[0] = v[2] as u8;
            out[1] = v[1] as u8;
            out[2] = v[0] as u8;
            out[3] = v[3] as u8;
            4
        }
        Format::R8G8Unorm | Format::R8G8Snorm | Format::R8G8Uint | Format::R8G8Sint => {
            out[0] = v[0] as u8;
            out[1] = v[1] as u8;
            2
        }
        Format::R8Unorm | Format::R8Snorm | Format::R8Uint | Format::R8Sint => {
            out[0] = v[0] as u8;
            1
        }
        Format::A8Unorm => {
            out[0] = v[3] as u8;
            1
        }
        Format::R10G10B10A2Unorm | Format::R10G10B10A2Uint => {
            let packed = (v[0] & 0x3FF)
                | ((v[1] & 0x3FF) << 10)
                | ((v[2] & 0x3FF) << 20)
                | ((v[3] & 0x3) << 30);
            out[0..4].copy_from_slice(&packed.to_le_bytes());
            4
        }
        Format::R11G11B10Float => {
            let packed = (v[0] & 0x7FF) | ((v[1] & 0x7FF) << 11) | ((v[2] & 0x3FF) << 22);
            out[0..4].copy_from_slice(&packed.to_le_bytes());
            4
        }
        _ => return None,
    };
    Some((out, len))
}

/// Pack a `ClearUnorderedAccessViewFloat` color value into one little-endian texel.
///
/// Returns `None` for integer, depth/stencil, block-compressed, shared-exponent, or unmapped
/// formats.
pub(super) fn pack_uav_clear_texel_float(format: Format, v: [f32; 4]) -> Option<([u8; 16], usize)> {
    let mut out = [0u8; 16];
    let len = match format {
        Format::R32G32B32A32Float => {
            out[0..4].copy_from_slice(&v[0].to_bits().to_le_bytes());
            out[4..8].copy_from_slice(&v[1].to_bits().to_le_bytes());
            out[8..12].copy_from_slice(&v[2].to_bits().to_le_bytes());
            out[12..16].copy_from_slice(&v[3].to_bits().to_le_bytes());
            16
        }
        Format::R32G32B32Float => {
            out[0..4].copy_from_slice(&v[0].to_bits().to_le_bytes());
            out[4..8].copy_from_slice(&v[1].to_bits().to_le_bytes());
            out[8..12].copy_from_slice(&v[2].to_bits().to_le_bytes());
            12
        }
        Format::R32G32Float => {
            out[0..4].copy_from_slice(&v[0].to_bits().to_le_bytes());
            out[4..8].copy_from_slice(&v[1].to_bits().to_le_bytes());
            8
        }
        Format::R32Float => {
            out[0..4].copy_from_slice(&v[0].to_bits().to_le_bytes());
            4
        }
        Format::R16G16B16A16Float => {
            out[0..2].copy_from_slice(&f32_to_f16_bits(v[0]).to_le_bytes());
            out[2..4].copy_from_slice(&f32_to_f16_bits(v[1]).to_le_bytes());
            out[4..6].copy_from_slice(&f32_to_f16_bits(v[2]).to_le_bytes());
            out[6..8].copy_from_slice(&f32_to_f16_bits(v[3]).to_le_bytes());
            8
        }
        Format::R16G16Float => {
            out[0..2].copy_from_slice(&f32_to_f16_bits(v[0]).to_le_bytes());
            out[2..4].copy_from_slice(&f32_to_f16_bits(v[1]).to_le_bytes());
            4
        }
        Format::R16Float => {
            out[0..2].copy_from_slice(&f32_to_f16_bits(v[0]).to_le_bytes());
            2
        }
        Format::R16G16B16A16Unorm => {
            out[0..2].copy_from_slice(&(float_to_unorm(v[0], 65535) as u16).to_le_bytes());
            out[2..4].copy_from_slice(&(float_to_unorm(v[1], 65535) as u16).to_le_bytes());
            out[4..6].copy_from_slice(&(float_to_unorm(v[2], 65535) as u16).to_le_bytes());
            out[6..8].copy_from_slice(&(float_to_unorm(v[3], 65535) as u16).to_le_bytes());
            8
        }
        Format::R16G16Unorm => {
            out[0..2].copy_from_slice(&(float_to_unorm(v[0], 65535) as u16).to_le_bytes());
            out[2..4].copy_from_slice(&(float_to_unorm(v[1], 65535) as u16).to_le_bytes());
            4
        }
        Format::R16Unorm => {
            out[0..2].copy_from_slice(&(float_to_unorm(v[0], 65535) as u16).to_le_bytes());
            2
        }
        Format::R16G16B16A16Snorm => {
            out[0..2].copy_from_slice(&(float_to_snorm(v[0], 32767) as i16).to_le_bytes());
            out[2..4].copy_from_slice(&(float_to_snorm(v[1], 32767) as i16).to_le_bytes());
            out[4..6].copy_from_slice(&(float_to_snorm(v[2], 32767) as i16).to_le_bytes());
            out[6..8].copy_from_slice(&(float_to_snorm(v[3], 32767) as i16).to_le_bytes());
            8
        }
        Format::R16G16Snorm => {
            out[0..2].copy_from_slice(&(float_to_snorm(v[0], 32767) as i16).to_le_bytes());
            out[2..4].copy_from_slice(&(float_to_snorm(v[1], 32767) as i16).to_le_bytes());
            4
        }
        Format::R16Snorm => {
            out[0..2].copy_from_slice(&(float_to_snorm(v[0], 32767) as i16).to_le_bytes());
            2
        }
        Format::R8G8B8A8Unorm => {
            out[0] = float_to_unorm(v[0], 255) as u8;
            out[1] = float_to_unorm(v[1], 255) as u8;
            out[2] = float_to_unorm(v[2], 255) as u8;
            out[3] = float_to_unorm(v[3], 255) as u8;
            4
        }
        Format::R8G8B8A8UnormSrgb => {
            out[0] = float_to_unorm(linear_to_srgb(v[0]), 255) as u8;
            out[1] = float_to_unorm(linear_to_srgb(v[1]), 255) as u8;
            out[2] = float_to_unorm(linear_to_srgb(v[2]), 255) as u8;
            out[3] = float_to_unorm(v[3], 255) as u8;
            4
        }
        Format::B8G8R8A8Unorm => {
            out[0] = float_to_unorm(v[2], 255) as u8;
            out[1] = float_to_unorm(v[1], 255) as u8;
            out[2] = float_to_unorm(v[0], 255) as u8;
            out[3] = float_to_unorm(v[3], 255) as u8;
            4
        }
        Format::B8G8R8A8UnormSrgb => {
            out[0] = float_to_unorm(linear_to_srgb(v[2]), 255) as u8;
            out[1] = float_to_unorm(linear_to_srgb(v[1]), 255) as u8;
            out[2] = float_to_unorm(linear_to_srgb(v[0]), 255) as u8;
            out[3] = float_to_unorm(v[3], 255) as u8;
            4
        }
        Format::R8G8Unorm => {
            out[0] = float_to_unorm(v[0], 255) as u8;
            out[1] = float_to_unorm(v[1], 255) as u8;
            2
        }
        Format::R8Unorm => {
            out[0] = float_to_unorm(v[0], 255) as u8;
            1
        }
        Format::A8Unorm => {
            out[0] = float_to_unorm(v[3], 255) as u8;
            1
        }
        Format::R8G8B8A8Snorm => {
            out[0] = (float_to_snorm(v[0], 127) as i8) as u8;
            out[1] = (float_to_snorm(v[1], 127) as i8) as u8;
            out[2] = (float_to_snorm(v[2], 127) as i8) as u8;
            out[3] = (float_to_snorm(v[3], 127) as i8) as u8;
            4
        }
        Format::R8G8Snorm => {
            out[0] = (float_to_snorm(v[0], 127) as i8) as u8;
            out[1] = (float_to_snorm(v[1], 127) as i8) as u8;
            2
        }
        Format::R8Snorm => {
            out[0] = (float_to_snorm(v[0], 127) as i8) as u8;
            1
        }
        Format::R10G10B10A2Unorm => {
            let packed = float_to_unorm(v[0], 1023)
                | (float_to_unorm(v[1], 1023) << 10)
                | (float_to_unorm(v[2], 1023) << 20)
                | (float_to_unorm(v[3], 3) << 30);
            out[0..4].copy_from_slice(&packed.to_le_bytes());
            4
        }
        Format::R11G11B10Float => {
            let packed = f32_to_ufloat_bits(v[0], 6)
                | (f32_to_ufloat_bits(v[1], 6) << 11)
                | (f32_to_ufloat_bits(v[2], 5) << 22);
            out[0..4].copy_from_slice(&packed.to_le_bytes());
            4
        }
        _ => return None,
    };
    Some((out, len))
}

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
    let uav_slot = {
        let slots = resolved
            .entry
            .slots
            .read()
            .unwrap_or_else(|p| p.into_inner());
        match slots.get(resolved.slot as usize) {
            Some(CpuDescriptorSlot::Shader(Descriptor::Buffer(bv))) => UavSlot::Buffer(*bv),
            Some(CpuDescriptorSlot::Shader(Descriptor::StorageTexture(view_id))) => {
                UavSlot::StorageTexture {
                    view_id: *view_id,
                    subresource: resolved.entry.get_uav_subresource(resolved.slot),
                }
            }
            _ => return,
        }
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

    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed || rec.list_type == D3D12_COMMAND_LIST_TYPE_COPY {
        return;
    }

    match (uav_slot, res.state.inner.handle) {
        (UavSlot::Buffer(bv), ResourceHandle::Buffer(dst_buf)) => {
            if res.state.inner.memory_class != MemoryClass::Device {
                return;
            }
            let buf_size = res.state.inner.desc.width;
            let (view_off, view_len) = if bv.size > 0 && bv.address >= res.state.inner.gpu_address {
                let off = bv.address - res.state.inner.gpu_address;
                (off, bv.size.min(buf_size.saturating_sub(off)))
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
            let host_base_off = res.state.inner.host_buffer_offset();
            if can_fill_buffer {
                let word = u32::from_le_bytes([
                    fill_bytes[0],
                    fill_bytes[1],
                    fill_bytes[2],
                    fill_bytes[3],
                ]);
                rec.end_pass_if_active(&*obj.state.host);
                let Some(cmd) = rec.active_segment_id_pinned() else {
                    return;
                };
                let barrier_to_dst = Barrier::buffer(
                    dst_buf,
                    ResourceState::UnorderedAccess,
                    ResourceState::CopyDest,
                );
                let r = obj.state.host.barriers(cmd, &[barrier_to_dst]);
                rec.record_op_for(op, r, ReplayOp::Barriers(vec![barrier_to_dst]));
                for (off, len) in spans {
                    let Some(dst_off) = off.checked_add(host_base_off) else {
                        rec.record_err_for(op, Err(GpuError::OutOfRange));
                        return;
                    };
                    let fill = BufferFill::new(dst_buf, dst_off, len, word);
                    let r = obj.state.host.fill_buffer(cmd, &fill);
                    rec.record_op_for(op, r, ReplayOp::FillBuffer(fill));
                }
                let barrier_to_uav = Barrier::buffer(
                    dst_buf,
                    ResourceState::CopyDest,
                    ResourceState::UnorderedAccess,
                );
                let r = obj.state.host.barriers(cmd, &[barrier_to_uav]);
                rec.record_op_for(op, r, ReplayOp::Barriers(vec![barrier_to_uav]));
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
            let Some(cmd) = rec.active_segment_id_pinned() else {
                return;
            };
            let barrier_to_dst = Barrier::buffer(
                dst_buf,
                ResourceState::UnorderedAccess,
                ResourceState::CopyDest,
            );
            let r = obj.state.host.barriers(cmd, &[barrier_to_dst]);
            rec.record_op_for(op, r, ReplayOp::Barriers(vec![barrier_to_dst]));
            for (off, len) in spans {
                let mut cursor = off;
                let mut remaining = len;
                while remaining > 0 {
                    let take = remaining.min(chunk_bytes);
                    let Some(dst_cursor) = cursor.checked_add(host_base_off) else {
                        rec.record_err_for(op, Err(GpuError::OutOfRange));
                        return;
                    };
                    let copy =
                        BufferCopy::new(BufferRange::new(staging_id, 0, take), dst_buf, dst_cursor);
                    let r = obj.state.host.copy_buffer(cmd, &copy);
                    rec.record_op_for(op, r, ReplayOp::CopyBuffer(copy));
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
            rec.record_op_for(op, r, ReplayOp::Barriers(vec![barrier_to_uav]));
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
                let Some(cmd) = rec.active_segment_id_pinned() else {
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
                    1,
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
                    1,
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
            if rects.is_empty()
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
                    let Some(cmd) = rec.active_segment_id_pinned() else {
                        return;
                    };
                    let barrier_to_dst = Barrier::texture(
                        tex_id,
                        range,
                        ResourceState::UnorderedAccess,
                        ResourceState::CopyDest,
                    );
                    let r = obj.state.host.barriers(cmd, &[barrier_to_dst]);
                    rec.record_op_for(op, r, ReplayOp::Barriers(vec![barrier_to_dst]));
                    let r = obj
                        .state
                        .host
                        .clear_color_texture(cmd, tex_id, range, color);
                    rec.record_op_for(
                        op,
                        r,
                        ReplayOp::ClearColorTexture {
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
                    rec.record_op_for(op, r, ReplayOp::Barriers(vec![barrier_to_uav]));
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
            }
            // Keep RT-clear and staging-buffer fallbacks scoped strictly to single-layer 2D
            // textures (the staging path derives row/slice sizes from `desc.height`).
            if res_dim != D3D12_RESOURCE_DIMENSION_TEXTURE2D || sub.layer_count != 1 {
                return;
            }
            // Fast path: full-view float clear on an RT-capable texture.
            if rects.is_empty()
                && (res.state.inner.desc.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0
                && let UavClearValue::Float(color) = value
            {
                rec.end_pass_if_active(&*obj.state.host);
                let Some(cmd) = rec.active_segment_id_pinned() else {
                    return;
                };
                let barrier_to_rt = Barrier::texture(
                    tex_id,
                    range,
                    ResourceState::UnorderedAccess,
                    ResourceState::RenderTarget,
                );
                let r = obj.state.host.barriers(cmd, &[barrier_to_rt]);
                rec.record_op_for(op, r, ReplayOp::Barriers(vec![barrier_to_rt]));
                let r = obj.state.host.clear_render_target(cmd, view_id, color);
                rec.record_op_for(
                    op,
                    r,
                    ReplayOp::ClearRenderTarget {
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
                rec.record_op_for(op, r, ReplayOp::Barriers(vec![barrier_to_uav]));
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
            // Exact staging path (all Uint clears, non-RT textures, and rect clears).
            let Some((texel, texel_len)) = (match value {
                UavClearValue::Uint(v) => pack_uav_clear_texel_uint(format, v),
                UavClearValue::Float(v) => pack_uav_clear_texel_float(format, v),
            }) else {
                return;
            };
            let Ok(base_w) = u32::try_from(res.state.inner.desc.width) else {
                return;
            };
            let tex_w = base_w.checked_shr(sub.base_mip).unwrap_or(0).max(1);
            let tex_h = res
                .state
                .inner
                .desc
                .height
                .checked_shr(sub.base_mip)
                .unwrap_or(0)
                .max(1);
            if base_w == 0 || res.state.inner.desc.height == 0 {
                return;
            }
            struct PreparedRect {
                x0: u32,
                y0: u32,
                w: u32,
                h: u32,
                row_pitch: u32,
                slice_pitch: u32,
                buffer: BufferId,
            }
            let raw_rects: Vec<(u32, u32, u32, u32)> = if rects.is_empty() {
                vec![(0, 0, tex_w, tex_h)]
            } else {
                let mut out = Vec::with_capacity(rects.len());
                for r in &rects {
                    let x0 = i64::from(r.left).clamp(0, i64::from(tex_w)) as u32;
                    let y0 = i64::from(r.top).clamp(0, i64::from(tex_h)) as u32;
                    let x1 = i64::from(r.right).clamp(0, i64::from(tex_w)) as u32;
                    let y1 = i64::from(r.bottom).clamp(0, i64::from(tex_h)) as u32;
                    if x0 < x1 && y0 < y1 {
                        out.push((x0, y0, x1 - x0, y1 - y0));
                    }
                }
                out
            };
            let mut prepared: Vec<PreparedRect> = Vec::with_capacity(raw_rects.len());
            for (x0, y0, w, h) in raw_rects {
                let Some(row_bytes_u64) = u64::from(w).checked_mul(u64::from(bpp)) else {
                    continue;
                };
                let Some(row_pitch_u64) = align_up_u64(row_bytes_u64, 256) else {
                    continue;
                };
                let Ok(row_pitch) = u32::try_from(row_pitch_u64) else {
                    continue;
                };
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
            let Some(cmd) = rec.active_segment_id_pinned() else {
                return;
            };
            let barrier_to_dst = Barrier::texture(
                tex_id,
                range,
                ResourceState::UnorderedAccess,
                ResourceState::CopyDest,
            );
            let r = obj.state.host.barriers(cmd, &[barrier_to_dst]);
            rec.record_op_for(op, r, ReplayOp::Barriers(vec![barrier_to_dst]));
            for rect in prepared {
                let copy = BufferTextureCopy {
                    buffer: rect.buffer,
                    buffer_offset: 0,
                    row_pitch: rect.row_pitch,
                    slice_pitch: rect.slice_pitch,
                    texture: TextureSubresource {
                        texture: tex_id,
                        subresource: range,
                        offset: Offset3::new(rect.x0, rect.y0, 0),
                    },
                    extent: Extent3::texture_2d(rect.w, rect.h),
                };
                let r = obj.state.host.copy_buffer_to_texture(cmd, &copy);
                rec.record_op_for(op, r, ReplayOp::CopyBufferToTexture(copy));
            }
            let barrier_to_uav = Barrier::texture(
                tex_id,
                range,
                ResourceState::CopyDest,
                ResourceState::UnorderedAccess,
            );
            let r = obj.state.host.barriers(cmd, &[barrier_to_uav]);
            rec.record_op_for(op, r, ReplayOp::Barriers(vec![barrier_to_uav]));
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
        }
        _ => {}
    }
}

nyxia_guest_fn! {
/// `ID3D12GraphicsCommandList::ClearUnorderedAccessViewUint` (public slot 49).
pub(super) unsafe extern "win64" fn cmd_clear_unordered_access_view_uint(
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
pub(super) unsafe extern "win64" fn cmd_clear_unordered_access_view_float(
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

nyxia_guest_fn! {
/// `ID3D12GraphicsCommandList::ResolveSubresource` (public slot 19).
///
/// Single-sample (`1 -> 1`) resolves lower directly to `HostGpu::copy_texture`. True MSAA resolves
/// (`src_samples > 1 -> 1`) lower to RFC 0025 `HostGpu::resolve_texture` on `Graphics` lists when
/// `Features::transfer_clears_and_resolve` is enabled and formats match RFC 0025 constraints
/// (exact format match, uncompressed color aspect). When the feature is disabled, MSAA resolves
/// emit a one-shot diagnostic under `NYXIA_TRACE_D3D12` and return without calling `copy_texture`
/// or poisoning `rec.last_error`.
pub(super) unsafe extern "win64" fn cmd_resolve_subresource(
    this: *mut c_void,
    p_dst_resource: *mut c_void,
    dst_subresource: u32,
    p_src_resource: *mut c_void,
    src_subresource: u32,
    format: DXGI_FORMAT,
) {
    if !is_active_cmdlist(this) {
        return;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if p_dst_resource.is_null()
        || p_src_resource.is_null()
        || !(p_dst_resource as usize).is_multiple_of(align_of::<ID3D12Resource>())
        || !(p_src_resource as usize).is_multiple_of(align_of::<ID3D12Resource>())
    {
        return;
    }
    // SAFETY: Both resource pointers were checked non-null and aligned to `ID3D12Resource`.
    let (Some(dst), Some(src)) = (
        unsafe { ID3D12Resource::from_raw(p_dst_resource) },
        unsafe { ID3D12Resource::from_raw(p_src_resource) },
    ) else {
        return;
    };
    let (
        ResourceHandle::Texture {
            id: dst_tex,
            format: dst_fmt,
        },
        ResourceHandle::Texture {
            id: src_tex,
            format: src_fmt,
        },
    ) = (dst.state.inner.handle, src.state.inner.handle)
    else {
        return;
    };
    if format != DXGI_FORMAT_UNKNOWN {
        let Some(resolve_fmt) = dxgi_to_format(format) else {
            return;
        };
        if resolve_fmt.aspect() != src_fmt.aspect()
            || resolve_fmt.aspect() != dst_fmt.aspect()
            || !copy_compatible(src_fmt, resolve_fmt)
            || !copy_compatible(resolve_fmt, dst_fmt)
        {
            return;
        }
    }
    if !copy_compatible(src_fmt, dst_fmt) {
        return;
    }
    let src_desc = &src.state.inner.desc;
    let dst_desc = &dst.state.inner.desc;
    if src_desc.dimension != dst_desc.dimension {
        return;
    }
    let decode_subresource = |desc: &crate::types::D3D12_RESOURCE_DESC, idx: u32| {
        let mip_levels = u32::from(desc.mip_levels).max(1);
        let array_layers = if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            1
        } else {
            u32::from(desc.depth_or_array_size).max(1)
        };
        let total = mip_levels.checked_mul(array_layers)?;
        if idx >= total {
            return None;
        }
        Some((idx % mip_levels, idx / mip_levels))
    };
    let (Some((src_mip, src_layer)), Some((dst_mip, dst_layer))) = (
        decode_subresource(src_desc, src_subresource),
        decode_subresource(dst_desc, dst_subresource),
    ) else {
        return;
    };
    if dst_tex.is(src_tex) && dst_subresource == src_subresource {
        return;
    }
    let mip_extent = |desc: &crate::types::D3D12_RESOURCE_DESC, mip: u32| {
        let w = u32::try_from(desc.width).unwrap_or(u32::MAX);
        let sw = w.checked_shr(mip).unwrap_or(0).max(1);
        let sh = desc.height.checked_shr(mip).unwrap_or(0).max(1);
        let sd = if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            u32::from(desc.depth_or_array_size)
                .checked_shr(mip)
                .unwrap_or(0)
                .max(1)
        } else {
            1
        };
        Extent3::new(sw, sh, sd)
    };
    let src_ext = mip_extent(src_desc, src_mip);
    let dst_ext = mip_extent(dst_desc, dst_mip);
    if src_ext != dst_ext {
        return;
    }

    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed || rec.list_type == D3D12_COMMAND_LIST_TYPE_COPY {
        return;
    }
    let src_samples = src_desc.sample_desc.count.max(1);
    let dst_samples = dst_desc.sample_desc.count.max(1);
    if src_samples == 1 && dst_samples == 1 {
        rec.end_pass_if_active(&*obj.state.host);
        let Some(cmd) = rec.active_segment_id_pinned() else {
            return;
        };
        let copy = TextureCopy {
            src: TextureSubresource {
                texture: src_tex,
                subresource: SubresourceRange {
                    aspect: src_fmt.aspect(),
                    base_mip: src_mip,
                    mip_count: 1,
                    base_layer: src_layer,
                    layer_count: 1,
                },
                offset: Offset3::ZERO,
            },
            dst: TextureSubresource {
                texture: dst_tex,
                subresource: SubresourceRange {
                    aspect: dst_fmt.aspect(),
                    base_mip: dst_mip,
                    mip_count: 1,
                    base_layer: dst_layer,
                    layer_count: 1,
                },
                offset: Offset3::ZERO,
            },
            extent: src_ext,
        };
        let r = obj.state.host.copy_texture(cmd, &copy);
        rec.record_op_for("ResolveSubresource", r, ReplayOp::CopyTexture(copy));
        trace_cmdlist_copy(
            "ResolveSubresource",
            "copy",
            opaque_texture_id(src_tex),
            opaque_texture_id(dst_tex),
            u64::from(src_ext.width),
            src_ext.height,
            src_ext.depth,
        );
    } else if src_samples > 1 && dst_samples == 1 {
        if obj.state.host.features().transfer_clears_and_resolve {
            if default_kind_for_type(rec.list_type) != CommandListKind::Graphics {
                return;
            }
            if src_fmt != dst_fmt
                || src_fmt.aspect() != TextureAspect::Color
                || src_fmt.is_block_compressed()
                || (format != DXGI_FORMAT_UNKNOWN && dxgi_to_format(format) != Some(src_fmt))
            {
                return;
            }
            rec.end_pass_if_active(&*obj.state.host);
            let Some(cmd) = rec.ensure_segment_kind(&*obj.state.host, CommandListKind::Graphics)
            else {
                return;
            };
            let resolve = TextureResolve::new(
                TextureSubresource {
                    texture: src_tex,
                    subresource: SubresourceRange {
                        aspect: TextureAspect::Color,
                        base_mip: src_mip,
                        mip_count: 1,
                        base_layer: src_layer,
                        layer_count: 1,
                    },
                    offset: Offset3::ZERO,
                },
                TextureSubresource {
                    texture: dst_tex,
                    subresource: SubresourceRange {
                        aspect: TextureAspect::Color,
                        base_mip: dst_mip,
                        mip_count: 1,
                        base_layer: dst_layer,
                        layer_count: 1,
                    },
                    offset: Offset3::ZERO,
                },
                src_ext,
            );
            let r = obj.state.host.resolve_texture(cmd, &resolve);
            rec.record_op_for("ResolveSubresource", r, ReplayOp::ResolveTexture(resolve));
            trace_cmdlist_copy(
                "ResolveSubresource",
                "resolve",
                opaque_texture_id(src_tex),
                opaque_texture_id(dst_tex),
                u64::from(src_ext.width),
                src_ext.height,
                src_ext.depth,
            );
            return;
        }
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if d3d12_trace_enabled() && !LOGGED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "[nyxia-d3d12] ResolveSubresource: MSAA resolve ({src_samples}->{dst_samples}) unsupported on pinned HostGpu; skipping"
            );
        }
    }
}
}
