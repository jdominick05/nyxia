//! Render-target and depth-stencil view clear handlers (`ClearRenderTargetView`, `ClearDepthStencilView`).

use crate::heap::CpuDescriptorSlot;
use crate::resource::DirtyState;
use crate::trace::{DepthUavSyncDiag, is_depth_or_typeless_texture, trace_depth_uav_sync_op};
use crate::types::{
    D3D12_CLEAR_FLAG_DEPTH, D3D12_CLEAR_FLAG_STENCIL, D3D12_CLEAR_FLAGS,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_RECT, D3D12_RESOURCE_DESC,
};
use gantry_host_api::command::{
    ColorAttachment, CommandListKind, DepthAttachment, LoadOp, Rect, RenderPassDesc, StoreOp,
};
use gantry_host_api::resource::{ResourceState, TextureAspect};
use std::ffi::c_void;

use super::super::ID3D12GraphicsCommandList;
use super::super::barriers::{
    mark_dual_plane_dirty, mark_dual_range_dirty, sync_dual_plane_storage_to_depth,
    sync_dual_range_storage_to_depth,
};
use super::super::recording::ReplayOpRef;
use super::super::roots::ffi_array;
use super::rects::{clip_d3d12_rects, rects_cover_whole_view};
use crate::trace::{CopyPath, record_copy_path};

/// Validate and read optional clear-rectangle array arguments (`NumRects`, `pRects`) before
/// handle resolution, recording lock, render-pass ending, or host calls.
///
/// Public D3D12 permits `num_rects == 0` (ignoring `rects`, including `NULL` or unaligned
/// pointers) for a full-view clear. Positive counts require a non-null, naturally aligned
/// `D3D12_RECT` pointer and a checked slice-safe byte layout.
unsafe fn read_clear_rects<'a>(
    num_rects: u32,
    rects: *const D3D12_RECT,
) -> Option<&'a [D3D12_RECT]> {
    if num_rects == 0 {
        return Some(&[]);
    }
    // SAFETY: Caller passes `num_rects` valid `D3D12_RECT` structs when accepted; `ffi_array`
    // validates non-null, alignment, and checked byte-size overflow before forming the slice.
    unsafe { ffi_array(rects, num_rects, u32::MAX) }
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
    // SAFETY: `read_clear_rects` checks `num_rects == 0` or validates non-null, alignment, and
    // slice-length overflow before reading elements.
    let Some(rect_slice) = (unsafe { read_clear_rects(num_rects, rects) }) else {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearDepthStencilView",
            "invalid_rects",
            1,
            false,
            true,
        );
        return;
    };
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
    let (
        view,
        dsv_tex_id,
        dsv_format,
        dsv_mip,
        dsv_base_layer,
        dsv_layer_count,
        dsv_res_dxgi_fmt,
        dsv_res_flags,
    ) = {
        let slots = resolved
            .entry
            .slots
            .read()
            .unwrap_or_else(|p| p.into_inner());
        match slots.get(resolved.slot as usize) {
            Some(CpuDescriptorSlot::Dsv {
                view,
                texture,
                format,
                mip,
                base_layer,
                layer_count,
                res_dxgi_fmt,
                res_flags,
            }) => (
                *view,
                *texture,
                *format,
                *mip,
                *base_layer,
                *layer_count,
                *res_dxgi_fmt,
                *res_flags,
            ),
            Some(CpuDescriptorSlot::NullDsv) => {
                // Public D3D12: clearing a null DSV descriptor discards writes.
                return;
            }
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
    let clear_d = (clear_flags & D3D12_CLEAR_FLAG_DEPTH) != 0;
    let clear_s_req = (clear_flags & D3D12_CLEAR_FLAG_STENCIL) != 0;
    let clear_s = clear_s_req && dsv_format.has_stencil();
    if !clear_d && !clear_s {
        // Neither depth nor a present stencil plane is requested: clean no-op.
        return;
    }

    // Clip explicit clear rectangles against the view's mip dimensions.
    let partial_rects: Option<Vec<Rect>> = if rect_slice.is_empty() {
        None
    } else if let Ok(td) = obj.state.host.texture_desc(dsv_tex_id) {
        let (view_w, view_h, _) = td.mip_extent(dsv_mip);
        let clipped = clip_d3d12_rects(rect_slice, view_w, view_h);
        let covers = rects_cover_whole_view(&clipped, view_w, view_h);
        if !covers {
            record_copy_path(CopyPath::ClearPartialRects);
        }
        if clipped.is_empty() {
            // Every rectangle is empty or outside the view: clean no-op.
            return;
        }
        if covers { None } else { Some(clipped) }
    } else {
        // Without the size the rectangles cannot be clipped, and clearing the whole view would
        // clear more than was asked.
        record_copy_path(CopyPath::ClearSizeUnknown);
        return;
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

    // Use render-pass clear (`LoadOp::Clear` / `LoadOp::Load` + `StoreOp::Store`) when explicit
    // partial rectangles are given, or when selectively clearing one plane of a combined
    // depth/stencil format on a host without `Features::selective_depth_stencil_clears`.
    let selective_planes = dsv_format.has_stencil() && (clear_d != clear_s);
    let use_pass_clear = partial_rects.is_some()
        || (selective_planes && !obj.state.host.features().selective_depth_stencil_clears);

    let Some(cmd) = (if use_pass_clear {
        rec.ensure_segment_kind(&*obj.state.host, CommandListKind::Graphics)
    } else {
        rec.active_segment_id_pinned(&*obj.state.host)
    }) else {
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
    let selective_direct =
        !use_pass_clear && obj.state.host.features().selective_depth_stencil_clears && (clear_d != clear_s_req);
    let selective_dual = selective_direct || (use_pass_clear && selective_planes);

    if let Some(dual) = dual.as_ref() {
        let dummy_desc = D3D12_RESOURCE_DESC {
            format: dsv_res_dxgi_fmt,
            flags: dsv_res_flags,
            ..Default::default()
        };
        if selective_dual {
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
                    dual,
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
        } else {
            sync_dual_range_storage_to_depth(
                &*obj.state.host,
                &mut rec,
                cmd,
                dual,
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
    }

    let mut any_ok = false;
    if use_pass_clear {
        let depth_att = DepthAttachment {
            view,
            depth_load: if clear_d { LoadOp::Clear } else { LoadOp::Load },
            depth_store: StoreOp::Store,
            stencil_load: if clear_s { LoadOp::Clear } else { LoadOp::Load },
            stencil_store: StoreOp::Store,
            clear_depth: if clear_d { depth } else { 0.0 },
            clear_stencil: stencil,
            read_only: false,
            stencil_read_only: None,
        };
        let areas: Vec<Option<Rect>> = match partial_rects {
            Some(rects) => rects.into_iter().map(Some).collect(),
            None => vec![None],
        };
        for area in areas {
            let mut desc = RenderPassDesc::color(&[]).with_depth(depth_att);
            if let Some(r) = area {
                desc = desc.in_area(r);
            }
            let r = obj.state.host.begin_render_pass(cmd, &desc);
            if r.is_ok() {
                rec.push_replay_op(ReplayOpRef::BeginRenderPass {
                    colors: &[],
                    depth: Some(depth_att),
                    area,
                });
                let end_r = obj.state.host.end_render_pass(cmd);
                if end_r.is_ok() {
                    rec.push_replay_op(ReplayOpRef::EndRenderPass);
                    any_ok = true;
                } else {
                    if let Err(e) = &end_r {
                        crate::trace::trace_cmdlist_rt_rejected(
                            "ClearDepthStencilView",
                            crate::trace::classify_host_pipeline_error(e),
                            1,
                            false,
                            true,
                        );
                    }
                    rec.record_err_for("ClearDepthStencilView", end_r);
                    break;
                }
            } else {
                if let Err(e) = &r {
                    crate::trace::trace_cmdlist_rt_rejected(
                        "ClearDepthStencilView",
                        crate::trace::classify_host_pipeline_error(e),
                        1,
                        false,
                        true,
                    );
                }
                rec.record_err_for("ClearDepthStencilView", r);
                break;
            }
        }
    } else {
        let (r, op) = if selective_direct {
            let d = clear_d.then_some(depth);
            let s = clear_s_req.then_some(stencil);
            (
                obj.state.host.clear_depth_stencil_planes(cmd, view, d, s),
                ReplayOpRef::ClearDepthStencilPlanes {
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
                ReplayOpRef::ClearDepthStencil {
                    view,
                    depth,
                    stencil,
                },
            )
        };
        if r.is_ok() {
            rec.push_replay_op(op);
            any_ok = true;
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

    if any_ok && let Some(dual) = dual.as_ref() {
        if selective_dual {
            let cleared_aspect = if clear_d {
                TextureAspect::Depth
            } else {
                TextureAspect::Stencil
            };
            mark_dual_plane_dirty(
                dual,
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
            mark_dual_range_dirty(
                dual,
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
    // or host calls.
    // SAFETY: `read_clear_rects` checks `num_rects == 0` or validates non-null, alignment, and
    // slice-length overflow before reading elements.
    let Some(rect_slice) = (unsafe { read_clear_rects(num_rects, rects) }) else {
        crate::trace::trace_cmdlist_rt_rejected(
            "ClearRenderTargetView",
            "invalid_rects",
            1,
            false,
            false,
        );
        return;
    };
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
    let (view, rtv_tex_id, rtv_mip, fallback_w, fallback_h) = {
        let slots = resolved
            .entry
            .slots
            .read()
            .unwrap_or_else(|p| p.into_inner());
        match slots.get(resolved.slot as usize) {
            Some(CpuDescriptorSlot::Rtv {
                view,
                texture,
                width,
                height,
                mip,
                ..
            }) => (*view, *texture, *mip, *width, *height),
            Some(CpuDescriptorSlot::NullRtv) => {
                // Public D3D12: clearing a null RTV descriptor discards writes.
                return;
            }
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

    let partial_rects: Option<Vec<Rect>> = if rect_slice.is_empty() {
        None
    } else {
        let (view_w, view_h) = match obj.state.host.texture_desc(rtv_tex_id) {
            Ok(td) => {
                let (w, h, _) = td.mip_extent(rtv_mip);
                (w, h)
            }
            Err(_) => (
                fallback_w.checked_shr(rtv_mip).unwrap_or(0).max(1),
                fallback_h.checked_shr(rtv_mip).unwrap_or(0).max(1),
            ),
        };
        let clipped = clip_d3d12_rects(rect_slice, view_w, view_h);
        let covers = rects_cover_whole_view(&clipped, view_w, view_h);
        if !covers {
            record_copy_path(CopyPath::ClearPartialRects);
        }
        if clipped.is_empty() {
            // Every rectangle is empty or outside the view: clean no-op.
            return;
        }
        if covers { None } else { Some(clipped) }
    };

    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);

    if let Some(clipped) = partial_rects {
        let Some(cmd) = rec.ensure_segment_kind(&*obj.state.host, CommandListKind::Graphics) else {
            crate::trace::trace_cmdlist_rt_rejected(
                "ClearRenderTargetView",
                "no_segment",
                1,
                false,
                false,
            );
            return;
        };
        let att = ColorAttachment::clear(view, color);
        let mut all_ok = true;
        for area in clipped {
            let colors = [att];
            let desc = RenderPassDesc::color(&colors).in_area(area);
            let r = obj.state.host.begin_render_pass(cmd, &desc);
            if r.is_ok() {
                rec.push_replay_op(ReplayOpRef::BeginRenderPass {
                    colors: &colors,
                    depth: None,
                    area: Some(area),
                });
                let end_r = obj.state.host.end_render_pass(cmd);
                if end_r.is_ok() {
                    rec.push_replay_op(ReplayOpRef::EndRenderPass);
                } else {
                    if let Err(e) = &end_r {
                        crate::trace::trace_cmdlist_rt_rejected(
                            "ClearRenderTargetView",
                            crate::trace::classify_host_pipeline_error(e),
                            1,
                            false,
                            false,
                        );
                    }
                    rec.record_err_for("ClearRenderTargetView", end_r);
                    all_ok = false;
                    break;
                }
            } else {
                if let Err(e) = &r {
                    crate::trace::trace_cmdlist_rt_rejected(
                        "ClearRenderTargetView",
                        crate::trace::classify_host_pipeline_error(e),
                        1,
                        false,
                        false,
                    );
                }
                rec.record_err_for("ClearRenderTargetView", r);
                all_ok = false;
                break;
            }
        }
        if all_ok {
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
        return;
    }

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
            rec.push_replay_op(ReplayOpRef::ClearRenderTarget { view, color });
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
