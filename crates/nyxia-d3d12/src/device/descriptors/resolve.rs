//! Descriptor destination resolution, format/aspect mapping, and UAV subresource helpers.

use crate::heap::{ResolvedCpuDescriptor, UavTextureSubresource};
use crate::resource::{ChildViewRegistration, DualDepthUavState, TextureViewCacheKey};
use crate::types::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_TYPE, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_UAV_DIMENSION_TEXTURE1D, D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
    D3D12_UAV_DIMENSION_TEXTURE2D, D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
    D3D12_UAV_DIMENSION_TEXTURE3D, DXGI_FORMAT, DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
    DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_X16_TYPELESS_G8_UINT, dxgi_to_format,
};
use gantry_host_api::resource::{Format, TextureAspect, TextureViewDesc, TextureViewDimension};
use gantry_host_api::{GpuResult, TextureViewId};

use super::super::resources::InlineViewRegistration;
use super::super::{DeviceState, ID3D12Device};

pub(in crate::device) fn resolve_descriptor_destination(
    dev: &ID3D12Device,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    expected_type: D3D12_DESCRIPTOR_HEAP_TYPE,
) -> Option<ResolvedCpuDescriptor> {
    let resolved = dev.state.descriptors.resolve_cpu_handle(dest)?;
    if resolved.entry.desc.ty != expected_type {
        return None;
    }
    if resolved.slot >= resolved.entry.desc.num_descriptors {
        return None;
    }
    Some(resolved)
}

pub(in crate::device) fn resolve_or_auto_import_xbox_host_address(
    dev: &DeviceState,
    guest_va: u64,
    min_span_bytes: u64,
) -> Result<(u64, u64), &'static str> {
    dev.uma_importer
        .resolve_or_auto_import_host_address(guest_va, min_span_bytes)
}

pub(in crate::device) const DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: DXGI_FORMAT = 21;

pub(in crate::device) const DXGI_FORMAT_X32_TYPELESS_G8X24_UINT: DXGI_FORMAT = 22;

pub(in crate::device) const DXGI_FORMAT_R24_UNORM_X8_TYPELESS: DXGI_FORMAT = 46;

pub(in crate::device) const DXGI_FORMAT_X24_TYPELESS_G8_UINT: DXGI_FORMAT = 47;

/// Returns the combined depth-stencil [`Format`] when `view_dxgi_fmt` is a DXGI
/// single-plane depth-only or stencil-only SRV view format matching `resource_fmt`.
pub(in crate::device) fn depth_stencil_plane_srv_format(
    view_dxgi_fmt: DXGI_FORMAT,
    resource_fmt: Format,
) -> Option<Format> {
    match (view_dxgi_fmt, resource_fmt) {
        (
            DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
            | DXGI_FORMAT_X32_TYPELESS_G8X24_UINT
            | DXGI_FORMAT_R16_UNORM_X8_TYPELESS
            | DXGI_FORMAT_X16_TYPELESS_G8_UINT,
            Format::D32FloatS8Uint,
        ) => Some(Format::D32FloatS8Uint),
        (
            DXGI_FORMAT_R24_UNORM_X8_TYPELESS | DXGI_FORMAT_X24_TYPELESS_G8_UINT,
            Format::D24UnormS8Uint,
        ) => Some(Format::D24UnormS8Uint),
        _ => None,
    }
}

/// Resolves the storage companion format requested for a dual depth+UAV resource view.
///
/// Maps depth/stencil plane alias formats to their bit-compatible color companion formats
/// (`R32Float` for depth aliases on `D32FloatS8Uint`, `R32Uint` for `R24_UNORM_X8_TYPELESS` on
/// `D24UnormS8Uint`, and `R8Uint` for stencil aliases on combined depth-stencil formats), and
/// applies lossless `R16_UNORM`/`R16_UNORM_X8_TYPELESS` -> `R32Float` promotion on Xbox
/// `DXGI_FORMAT_D16_UNORM_S8_UINT` resources backed by `Format::D32FloatS8Uint`.
pub(in crate::device) fn resolve_dual_uav_storage_format(
    dual: &DualDepthUavState,
    view_dxgi_fmt: DXGI_FORMAT,
) -> Result<Format, &'static str> {
    if view_dxgi_fmt == DXGI_FORMAT_UNKNOWN {
        return dual.sole_storage_format().ok_or("unknown_uav_format");
    }
    let mapped = match (dual.depth_format, view_dxgi_fmt) {
        (
            Format::D32FloatS8Uint,
            DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS | DXGI_FORMAT_R16_UNORM_X8_TYPELESS,
        ) => Some(Format::R32Float),
        (Format::D24UnormS8Uint, DXGI_FORMAT_R24_UNORM_X8_TYPELESS) => Some(Format::R32Uint),
        (
            Format::D32FloatS8Uint,
            DXGI_FORMAT_X32_TYPELESS_G8X24_UINT | DXGI_FORMAT_X16_TYPELESS_G8_UINT,
        )
        | (Format::D24UnormS8Uint, DXGI_FORMAT_X24_TYPELESS_G8_UINT) => Some(Format::R8Uint),
        _ => dxgi_to_format(view_dxgi_fmt),
    };
    mapped
        .map(|fmt| {
            DualDepthUavState::resolve_storage_view_format(
                dual.guest_dxgi_format,
                dual.depth_format,
                view_dxgi_fmt,
                fmt,
            )
        })
        .ok_or("unsupported_format")
}

/// Maps D3D12 depth-aliasing SRV formats (`R16_UNORM` on `D16Unorm`, `R32_FLOAT` on
/// `D32Float`) to the backing depth format for non-dual depth textures.
///
/// Dual depth+UAV textures route `R16_UNORM` and `R32_FLOAT` SRVs to their color storage
/// companion instead, so callers must only invoke this on non-dual textures.
pub(in crate::device) fn resolve_non_dual_depth_srv_format(
    resource_fmt: Format,
    view_fmt: Format,
) -> Format {
    match (resource_fmt, view_fmt) {
        (Format::D16Unorm, Format::R16Unorm) => Format::D16Unorm,
        (Format::D32Float, Format::R32Float) => Format::D32Float,
        _ => view_fmt,
    }
}

/// Selects the [`TextureAspect`] for a shader resource view.
///
/// Sampled image descriptors cannot use combined `TextureAspect::DepthStencil`.
/// For `D32FloatS8Uint` and `D24UnormS8Uint`, stencil-plane DXGI view formats
/// (`22` / `47` / `120`) select [`TextureAspect::Stencil`], while depth-plane formats
/// (`21` / `46` / `119`), `DXGI_FORMAT_UNKNOWN`, and combined formats select
/// [`TextureAspect::Depth`].
pub(in crate::device) fn srv_aspect_for_format(
    view_dxgi_fmt: DXGI_FORMAT,
    target_fmt: Format,
) -> TextureAspect {
    match target_fmt {
        Format::D32FloatS8Uint
            if matches!(
                view_dxgi_fmt,
                DXGI_FORMAT_X32_TYPELESS_G8X24_UINT | DXGI_FORMAT_X16_TYPELESS_G8_UINT
            ) =>
        {
            TextureAspect::Stencil
        }
        Format::D32FloatS8Uint => TextureAspect::Depth,
        Format::D24UnormS8Uint if view_dxgi_fmt == DXGI_FORMAT_X24_TYPELESS_G8_UINT => {
            TextureAspect::Stencil
        }
        Format::D24UnormS8Uint => TextureAspect::Depth,
        _ => target_fmt.aspect(),
    }
}

pub(in crate::device) struct ResolvedUavSubresource {
    pub(in crate::device) mip_slice: u32,
    pub(in crate::device) base_layer: u32,
    pub(in crate::device) layer_count: u32,
    pub(in crate::device) uav_sub: Option<UavTextureSubresource>,
}

/// Resolve a `(resource_dimension, uav_view_dimension)` pair for texture UAV creation.
///
/// Shared by public slot 19 (`CreateUnorderedAccessView`) and Xbox slot 71
/// (`CreateUnorderedAccessViewX`) so both origins agree on supported shapes.
pub(in crate::device) fn resolve_uav_texture_view_dimension(
    res_dim: u32,
    view_dim: u32,
) -> Option<TextureViewDimension> {
    match (res_dim, view_dim) {
        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_UAV_DIMENSION_TEXTURE1D) => {
            Some(TextureViewDimension::D1)
        }
        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            Some(TextureViewDimension::D1Array)
        }
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_UAV_DIMENSION_TEXTURE2D) => {
            Some(TextureViewDimension::D2)
        }
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            Some(TextureViewDimension::D2Array)
        }
        (D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_UAV_DIMENSION_TEXTURE3D) => {
            Some(TextureViewDimension::D3)
        }
        _ => None,
    }
}

/// Validate and decode a texture UAV subresource window for both standard and Xbox paths.
///
/// For `Texture3D`, Vulkan `layer_count` is always `1` (never the W-slice extent). Only
/// full-depth 3D views (`first_w_slice == 0 && (w_size == 0 || w_size == u32::MAX ||
/// w_size >= mip_depth)`) populate `uav_sub`, preventing `ClearUnorderedAccessView*` from
/// over-clearing partial-W views.
pub(in crate::device) fn resolve_uav_texture_subresource(
    res_dim: u32,
    view_dimension: TextureViewDimension,
    depth_or_array: u16,
    mip_levels: u16,
    first_element_or_mip: u64,
    num_elements_or_plane: u32,
) -> Result<ResolvedUavSubresource, &'static str> {
    let tex_mips = u32::from(mip_levels).max(1);
    let tex_layers = if res_dim == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(depth_or_array).max(1)
    };
    let mip_slice = (first_element_or_mip & 0xFFFF_FFFF) as u32;
    if mip_slice >= tex_mips {
        return Err("invalid_subresource");
    }
    match view_dimension {
        TextureViewDimension::D1 | TextureViewDimension::D2 => Ok(ResolvedUavSubresource {
            mip_slice,
            base_layer: 0,
            layer_count: 1,
            uav_sub: Some(UavTextureSubresource {
                base_mip: mip_slice,
                base_layer: 0,
                layer_count: 1,
            }),
        }),
        TextureViewDimension::D1Array | TextureViewDimension::D2Array => {
            let first_layer = (first_element_or_mip >> 32) as u32;
            if first_layer >= tex_layers {
                return Err("invalid_subresource");
            }
            let rem = tex_layers - first_layer;
            let count = if num_elements_or_plane == 0 || num_elements_or_plane == u32::MAX {
                rem
            } else {
                num_elements_or_plane.min(rem)
            };
            if count == 0 {
                return Err("invalid_subresource");
            }
            Ok(ResolvedUavSubresource {
                mip_slice,
                base_layer: first_layer,
                layer_count: count,
                uav_sub: Some(UavTextureSubresource {
                    base_mip: mip_slice,
                    base_layer: first_layer,
                    layer_count: count,
                }),
            })
        }
        TextureViewDimension::D3 => {
            let first_w_slice = (first_element_or_mip >> 32) as u32;
            let w_size = num_elements_or_plane;
            let depth = u32::from(depth_or_array).max(1);
            let mip_depth = depth.checked_shr(mip_slice).unwrap_or(0).max(1);
            if first_w_slice >= mip_depth {
                return Err("invalid_subresource");
            }
            let full_depth =
                first_w_slice == 0 && (w_size == 0 || w_size == u32::MAX || w_size >= mip_depth);
            let uav_sub = full_depth.then_some(UavTextureSubresource {
                base_mip: mip_slice,
                base_layer: 0,
                layer_count: 1,
            });
            Ok(ResolvedUavSubresource {
                mip_slice,
                base_layer: 0,
                layer_count: 1,
                uav_sub,
            })
        }
        _ => Err("unsupported_dimension"),
    }
}

/// Look up or create a deduplicated resource child [`TextureViewId`] on
/// `state.deferred_texture_reaper`.
///
/// Returns `Ok((view_id, tracked))` where `tracked == false` only when the reaper is
/// closed/detached/quiesce-failed and did not store `view_id` (so the caller should destroy it on
/// descriptor-write failure). Never holds the reaper lock across `HostGpu::create_texture_view`
/// or `HostGpu::destroy_texture_view`; any concurrent race loser is destroyed immediately outside
/// locks.
pub(in crate::device) fn acquire_resource_child_view(
    state: &DeviceState,
    view_desc: &TextureViewDesc,
    is_uav: bool,
    measure_cost: bool,
) -> GpuResult<(TextureViewId, bool)> {
    let key = TextureViewCacheKey::from_desc(view_desc, is_uav);
    if let Some(existing) = state
        .deferred_texture_reaper
        .find_child_view(view_desc.texture, &key)
    {
        return Ok((existing, true));
    }
    let view_cost = measure_cost
        .then(|| crate::frame_cost::scope(crate::frame_cost::Category::TextureImageView));
    let created = state.host.create_texture_view(view_desc)?;
    drop(view_cost);
    match state
        .deferred_texture_reaper
        .register_or_get_child_view(view_desc.texture, key, created)
    {
        ChildViewRegistration::Inserted(view_id) => Ok((view_id, true)),
        ChildViewRegistration::Existing(winner) => {
            // Never-published losing handle: destroy immediately outside all locks.
            state.host.destroy_texture_view(created);
            Ok((winner, true))
        }
        ChildViewRegistration::Untracked(view_id) => Ok((view_id, false)),
    }
}

/// Look up or create a deduplicated inline [`TextureViewId`] on `state.xbox_inline_textures`.
///
/// The returned `TextureViewId` is always owned by `InlineTextureCache` (live entry, pending
/// retired entry, or `unindexed_views`) and must never be destroyed by the caller on
/// descriptor-write failure. Never holds `InlineTextureCache::inner` across
/// `HostGpu::create_texture_view` or `HostGpu::destroy_texture_view`; any concurrent race loser
/// is destroyed immediately outside locks.
pub(in crate::device) fn acquire_inline_texture_view(
    state: &DeviceState,
    view_desc: &TextureViewDesc,
    is_uav: bool,
    track_srv: bool,
) -> GpuResult<TextureViewId> {
    let key = TextureViewCacheKey::from_desc(view_desc, is_uav);
    if let Some(existing) = state
        .xbox_inline_textures
        .find_cached_view(view_desc.texture, &key)
    {
        return Ok(existing);
    }
    let view_cost = crate::frame_cost::scope(crate::frame_cost::Category::TextureImageView);
    let created = state.host.create_texture_view(view_desc)?;
    drop(view_cost);
    let srv_meta = track_srv.then_some((*view_desc, view_desc.base_mip));
    match state
        .xbox_inline_textures
        .register_or_get_view(view_desc.texture, key, created, srv_meta)
    {
        InlineViewRegistration::Registered(view_id) => Ok(view_id),
        InlineViewRegistration::Existing(winner) => {
            // Never-published losing handle: destroy immediately outside all locks.
            state.host.destroy_texture_view(created);
            Ok(winner)
        }
    }
}
