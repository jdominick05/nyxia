//! MSAA subresource resolve handler (`ResolveSubresource`).

use crate::resource::{DirtyState, ID3D12Resource, ResourceHandle};
use crate::trace::{d3d12_trace_enabled, opaque_texture_id, trace_cmdlist_copy};
use crate::types::{
    D3D12_COMMAND_LIST_TYPE_COPY, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, DXGI_FORMAT, DXGI_FORMAT_UNKNOWN, dxgi_to_format,
};
use gantry_host_api::command::{
    CommandListKind, Extent3, Offset3, TextureCopy, TextureResolve, TextureSubresource,
};
use gantry_host_api::resource::{ResourceState, SubresourceRange, TextureAspect, copy_compatible};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::atomic::{AtomicBool, Ordering};

use super::super::barriers::{mark_dual_range_dirty, sync_dual_range_storage_to_depth};
use super::super::recording::ReplayOpRef;
use super::super::{ID3D12GraphicsCommandList, default_kind_for_type, is_active_cmdlist};

nyxia_guest_fn! {
/// `ID3D12GraphicsCommandList::ResolveSubresource` (public slot 19).
///
/// Single-sample (`1 -> 1`) resolves lower directly to `HostGpu::copy_texture`. True MSAA resolves
/// (`src_samples > 1 -> 1`) lower to RFC 0025 `HostGpu::resolve_texture` on `Graphics` lists when
/// `Features::transfer_clears_and_resolve` is enabled and formats match RFC 0025 constraints
/// (exact format match, uncompressed color aspect). When the feature is disabled, MSAA resolves
/// emit a one-shot diagnostic under `NYXIA_TRACE_D3D12` and return without calling `copy_texture`
/// or poisoning `rec.last_error`.
pub(in crate::cmdlist) unsafe extern "win64" fn cmd_resolve_subresource(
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
        let sh = if desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
            1
        } else {
            desc.height.checked_shr(mip).unwrap_or(0).max(1)
        };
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
        let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
            return;
        };
        if let Some(dual) = src.state.inner.dual_depth_uav.as_ref() {
            sync_dual_range_storage_to_depth(
                &*obj.state.host,
                &mut rec,
                cmd,
                dual,
                "ResolveSubresource",
                src_desc,
                src_mip,
                1,
                src_layer,
                1,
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
                "ResolveSubresource",
                dst_desc,
                dst_mip,
                1,
                dst_layer,
                1,
                Some(ResourceState::CopyDest),
                None,
            );
        }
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
        let ok = r.is_ok();
        rec.record_op_for("ResolveSubresource", r, ReplayOpRef::CopyTexture(&copy));
        trace_cmdlist_copy(
            "ResolveSubresource",
            "copy",
            opaque_texture_id(src_tex),
            opaque_texture_id(dst_tex),
            u64::from(src_ext.width),
            src_ext.height,
            src_ext.depth,
        );
        if ok && let Some(dual) = dst.state.inner.dual_depth_uav.as_ref() {
            mark_dual_range_dirty(
                dual,
                dst_mip,
                1,
                dst_layer,
                1,
                DirtyState::DepthDirty,
                Some(ResourceState::CopyDest),
                None,
            );
        }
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
            rec.record_op_for("ResolveSubresource", r, ReplayOpRef::ResolveTexture(&resolve));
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
