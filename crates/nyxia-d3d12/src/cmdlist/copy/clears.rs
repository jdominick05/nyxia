//! Render-target and depth-stencil view clear handlers (`ClearRenderTargetView`, `ClearDepthStencilView`).

use crate::heap::CpuDescriptorSlot;
use crate::resource::DirtyState;
use crate::trace::{DepthUavSyncDiag, is_depth_or_typeless_texture, trace_depth_uav_sync_op};
use crate::types::{
    D3D12_CLEAR_FLAG_DEPTH, D3D12_CLEAR_FLAG_STENCIL, D3D12_CLEAR_FLAGS,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_RECT, D3D12_RESOURCE_DESC,
};
use gantry_host_api::resource::{ResourceState, TextureAspect};
use std::ffi::c_void;
use std::mem::align_of;

use super::super::ID3D12GraphicsCommandList;
use super::super::barriers::{
    mark_dual_plane_dirty, mark_dual_range_dirty, sync_dual_plane_storage_to_depth,
    sync_dual_range_storage_to_depth,
};
use super::super::recording::ReplayOp;
use super::super::roots::checked_ffi_slice_len;

/// Validate optional clear-rectangle array arguments (`NumRects`, `pRects`) before handle
/// resolution, recording lock, render-pass ending, or host calls without dereferencing memory.
///
/// Public D3D12 permits `num_rects == 0` (ignoring `rects`, including `NULL`) for a full-view
/// clear. Positive counts require a non-null, naturally aligned `D3D12_RECT` pointer and a
/// checked slice-safe byte layout via [`checked_ffi_slice_len`]. Because `HostGpu` clear APIs
/// take no sub-rectangle list and element memory is never read, we validate pointer/layout
/// metadata directly without forming a `&[D3D12_RECT]` slice over unread memory.
fn validate_clear_rects(num_rects: u32, rects: *const D3D12_RECT) -> bool {
    if num_rects == 0 {
        return true;
    }
    !rects.is_null()
        && (rects as usize).is_multiple_of(align_of::<D3D12_RECT>())
        && checked_ffi_slice_len::<D3D12_RECT>(num_rects as usize).is_some()
}

nyxia_guest_fn! {
pub(in crate::cmdlist) unsafe extern "win64" fn cmd_clear_depth_stencil_view(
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
    if !validate_clear_rects(num_rects, rects) {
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
    let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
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
pub(in crate::cmdlist) unsafe extern "win64" fn cmd_clear_render_target_view(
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
    if !validate_clear_rects(num_rects, rects) {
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
    let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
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
