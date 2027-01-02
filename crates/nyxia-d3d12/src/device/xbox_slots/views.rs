//! Xbox-origin sampler (slot 61), SRV (slot 70), and UAV (slot 71) descriptor-view handlers.

use crate::com::{E_FAIL, E_INVALIDARG, GUID, HRESULT, S_OK};
use crate::heap::BufferViewMeta;
use crate::resource::DualDepthUavState;
use crate::trace::{
    DepthUavViewDiag, XboxCreateSrvXInlineMeta, classify_host_pipeline_error,
    is_depth_or_typeless_texture, trace_depth_uav_view, trace_device_slot,
    trace_va_translate_miss_with_span, trace_xbox_create_sampler_x,
    trace_xbox_create_shader_resource_view_x_with_meta, trace_xbox_create_unordered_access_view_x,
};
use crate::types::{
    D3D12_BUFFER_SRV_FLAG_RAW, D3D12_BUFFER_UAV_FLAG_RAW, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_STATES, D3D12_SAMPLER_DESC_X,
    D3D12_SHADER_RESOURCE_VIEW_DESC_X, D3D12_SRV_DIMENSION_BUFFER,
    D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_SRV_DIMENSION_TEXTURE1D,
    D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
    D3D12_SRV_DIMENSION_TEXTURE3D, D3D12_SRV_DIMENSION_TEXTURECUBE,
    D3D12_SRV_DIMENSION_TEXTURECUBEARRAY, D3D12_UAV_DIMENSION_BUFFER,
    D3D12_UNORDERED_ACCESS_VIEW_DESC_X, DXGI_FORMAT_UNKNOWN, d3d12_sampler_x_to_gantry,
    dxgi_to_format,
};
use gantry_host_api::descriptor::{BufferView, Descriptor};
use gantry_host_api::resource::{TextureViewDesc, TextureViewDimension};
use std::ffi::c_void;
use std::sync::atomic::Ordering;

use super::super::descriptors::{
    ResolvedUavSubresource, acquire_inline_texture_view, acquire_resource_child_view,
    depth_stencil_plane_srv_format, format_name, is_valid_rtas_srv_location,
    resolve_descriptor_destination, resolve_dual_uav_storage_format,
    resolve_non_dual_depth_srv_format, resolve_or_auto_import_xbox_host_address,
    resolve_uav_texture_subresource, resolve_uav_texture_view_dimension, srv_aspect_for_format,
    write_shader_descriptor, write_shader_descriptor_with_buffer_meta,
    write_shader_descriptor_with_uav_subresource,
};
use super::super::resources::resolve_xbox_texture_for_view;
use super::super::{DeviceOrigin, ID3D12Device, is_active_device};

struct XboxCreateSamplerXTrace {
    desc: Option<D3D12_SAMPLER_DESC_X>,
    status: &'static str,
}

nyxia_guest_fn! {
/// Console-origin slot-61 extended sampler descriptor creation (`CreateSamplerX`).
///
/// Observed Win64 call shape: `rcx = this`, `rdx = p_desc` (`*const D3D12_SAMPLER_DESC_X`),
/// `r8 = dest_descriptor` (8-byte `D3D12_CPU_DESCRIPTOR_HANDLE` value); trailing register word
/// is unread. Returns `S_OK` on success (zero in `rax` for void-like callers) or `E_INVALIDARG`
/// / `E_FAIL` on invalid arguments or write failure.
pub(in crate::device) unsafe extern "win64" fn dev_xbox_create_sampler_x(
    this: *mut c_void,
    a1: usize,
    a2: usize,
    _a3: usize,
) -> HRESULT {
    let dest = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: a2 };
    let mut trace = XboxCreateSamplerXTrace {
        desc: None,
        status: "skipped-invalid-device",
    };
    // SAFETY: Validation of `this`, `dest`, and `p_desc` happens inside the inner helper.
    let hr = unsafe {
        xbox_create_sampler_x_inner(this, a1 as *const D3D12_SAMPLER_DESC_X, dest, &mut trace)
    };
    trace_xbox_create_sampler_x(this, trace.desc.as_ref(), dest, trace.status, hr);
    hr
}
}

unsafe fn xbox_create_sampler_x_inner(
    this: *mut c_void,
    p_desc: *const D3D12_SAMPLER_DESC_X,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    trace: &mut XboxCreateSamplerXTrace,
) -> HRESULT {
    trace_device_slot(61, "CreateSamplerX", this);
    if !is_active_device(this) {
        trace.status = "skipped-invalid-device";
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace.status = "skipped-invalid-device";
        return E_INVALIDARG;
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        trace.status = "skipped-wrong-origin";
        return E_INVALIDARG;
    }
    if p_desc.is_null() {
        trace.status = "skipped-null-desc";
        return E_INVALIDARG;
    }
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
    else {
        trace.status = "skipped-invalid-handle";
        return E_INVALIDARG;
    };
    // SAFETY: `p_desc` was checked non-null; copied once with an unaligned 84-byte read.
    let desc = unsafe { std::ptr::read_unaligned(p_desc) };
    trace.desc = Some(desc);
    let sampler = d3d12_sampler_x_to_gantry(&desc);
    if write_shader_descriptor(
        &dev.state,
        &resolved.entry,
        resolved.slot,
        Descriptor::Sampler(sampler),
    ) {
        trace.status = "written";
        S_OK
    } else {
        trace.status = "host-write-failed";
        E_FAIL
    }
}

pub(in crate::device) struct XboxCreateSrvXTrace {
    pub(in crate::device) desc: Option<D3D12_SHADER_RESOURCE_VIEW_DESC_X>,
    pub(in crate::device) status: &'static str,
    pub(in crate::device) inline_meta: Option<XboxCreateSrvXInlineMeta>,
}

nyxia_guest_fn! {
/// Console-origin slot-70 extended shader resource view creation (`CreateShaderResourceViewX`).
///
/// Shares the Win64 `ID3D12Device8::CreatePlacedResource1` vtable signature; only the four
/// register arguments (`rcx = this`, `rdx = p_resource_desc`, `r8 = p_srv_desc_x`,
/// `r9 = dest_descriptor`) are read and trailing stack parameters are never touched.
#[allow(clippy::too_many_arguments)]
pub(in crate::device) unsafe extern "win64" fn dev_xbox_create_shader_resource_view_x(
    this: *mut c_void,
    p_resource_desc: *mut c_void,
    p_srv_desc_x: u64,
    dest_descriptor: *const D3D12_RESOURCE_DESC1,
    _arg4: D3D12_RESOURCE_STATES,
    _arg5: *const c_void,
    _arg6: *const GUID,
    _arg7: *mut *mut c_void,
) -> HRESULT {
    let dest = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: dest_descriptor as usize,
    };
    let mut trace = XboxCreateSrvXTrace {
        desc: None,
        status: "skipped-invalid-device",
        inline_meta: None,
    };
    // SAFETY: Pointer validation happens inside the inner helper; trailing stack args are ignored.
    let hr = unsafe {
        xbox_create_shader_resource_view_x_inner(
            this,
            p_resource_desc.cast::<D3D12_RESOURCE_DESC>(),
            p_srv_desc_x as *const D3D12_SHADER_RESOURCE_VIEW_DESC_X,
            dest,
            &mut trace,
        )
    };
    trace_xbox_create_shader_resource_view_x_with_meta(
        this,
        trace.desc.as_ref(),
        dest,
        trace.status,
        hr,
        trace.inline_meta,
    );
    hr
}
}

/// Resolve `(address, rem, placed_rem, meta_slab)` for an Xbox buffer SRV/UAV.
///
/// Fast path (steady-state already-registered VA without ReBAR resolver): one `entries` read lock
/// and zero redundant `placed_extents` / `backing_alias_resolver` calls. Falls back cleanly to
/// `resolve_or_auto_import_xbox_host_address` on miss.
fn resolve_xbox_buffer_view(
    dev: &super::super::DeviceState,
    guest_addr: u64,
    requested_size: u64,
    method: &'static str,
) -> Option<(
    u64,
    u64,
    Option<u64>,
    Option<(gantry_host_api::BufferId, u64)>,
)> {
    if !dev.uma_importer.has_rebar_resolver()
        && let Some(fast) =
            dev.buffer_addrs
                .resolve_xbox_buffer_view_fast(&*dev.host, guest_addr, requested_size)
    {
        return Some((
            fast.host_addr,
            fast.rem,
            fast.placed_rem,
            Some((fast.slab_id, fast.slab_offset)),
        ));
    }
    let placed_rem = dev.buffer_addrs.resolve_placed_remaining(guest_addr);
    let lookup_span = placed_rem
        .map_or(requested_size, |r| requested_size.min(r))
        .max(1);
    let (address, rem) =
        match resolve_or_auto_import_xbox_host_address(dev, guest_addr, lookup_span) {
            Ok(res) => res,
            Err(reason) => {
                trace_va_translate_miss_with_span(method, reason, lookup_span);
                return None;
            }
        };
    let placed_rem = dev
        .buffer_addrs
        .resolve_placed_remaining(guest_addr)
        .or(placed_rem);
    Some((address, rem, placed_rem, None))
}

pub(in crate::device) unsafe fn xbox_create_shader_resource_view_x_inner(
    this: *mut c_void,
    p_resource_desc: *const D3D12_RESOURCE_DESC,
    p_srv_desc_x: *const D3D12_SHADER_RESOURCE_VIEW_DESC_X,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    trace: &mut XboxCreateSrvXTrace,
) -> HRESULT {
    trace_device_slot(70, "CreateShaderResourceViewX", this);
    if !is_active_device(this) {
        trace.status = "skipped-invalid-device";
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace.status = "skipped-invalid-device";
        return E_INVALIDARG;
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        trace.status = "skipped-wrong-origin";
        return E_INVALIDARG;
    }
    if p_srv_desc_x.is_null() {
        trace.status = "skipped-null-desc";
        return E_INVALIDARG;
    }
    // SAFETY: `p_srv_desc_x` was checked non-null; copied with an unaligned read.
    let srv_desc = unsafe { std::ptr::read_unaligned(p_srv_desc_x) };
    if srv_desc.view_dimension != D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE
        && p_resource_desc.is_null()
    {
        trace.status = "skipped-null-desc";
        return E_INVALIDARG;
    }
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    else {
        trace.status = "skipped-invalid-handle";
        return E_INVALIDARG;
    };
    trace.desc = Some(srv_desc);

    if srv_desc.view_dimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE {
        let location = if srv_desc.first_element_or_mip != 0 {
            srv_desc.first_element_or_mip
        } else {
            srv_desc.gpu_virtual_address
        };
        let valid = is_valid_rtas_srv_location(location);
        let bv = if valid {
            BufferView::raw(location, 0)
        } else {
            BufferView::raw(0, 0)
        };
        let rtas_meta = valid.then_some(BufferViewMeta {
            slab_id: None,
            slab_offset: 0,
            size: 0,
            stride: 0,
            format: None,
            is_uav: false,
            is_rtas: true,
            guest_va: location,
            guest_host_bda: location,
            currently_shadow: false,
        });
        return if write_shader_descriptor_with_buffer_meta(
            &dev.state,
            &resolved.entry,
            resolved.slot,
            Descriptor::Buffer(bv),
            rtas_meta,
        ) {
            trace.status = if valid { "written" } else { "null-written" };
            S_OK
        } else {
            trace.status = "host-write-failed";
            E_FAIL
        };
    }

    // SAFETY: `p_resource_desc` was checked non-null for all non-RTAS dimensions; copied with an unaligned read.
    let res_desc = unsafe { std::ptr::read_unaligned(p_resource_desc) };

    if res_desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER
        && srv_desc.view_dimension == D3D12_SRV_DIMENSION_BUFFER
    {
        let is_raw = (srv_desc.flags & D3D12_BUFFER_SRV_FLAG_RAW) != 0;
        let stride = if is_raw {
            0
        } else {
            srv_desc.structure_byte_stride
        };
        let typed_fmt = if !is_raw && stride == 0 && srv_desc.format != DXGI_FORMAT_UNKNOWN {
            dxgi_to_format(srv_desc.format)
        } else {
            None
        };
        let elem_bytes = if stride > 0 {
            u64::from(stride)
        } else if let Some(fmt) = typed_fmt {
            u64::from(fmt.bytes_per_pixel().unwrap_or(4))
        } else {
            4
        };
        let offset = srv_desc.first_element_or_mip.saturating_mul(elem_bytes);
        let requested_size = if srv_desc.num_elements_or_mips > 0 {
            u64::from(srv_desc.num_elements_or_mips).saturating_mul(elem_bytes)
        } else {
            res_desc.width
        };
        if srv_desc.gpu_virtual_address == 0 {
            return if write_shader_descriptor(
                &dev.state,
                &resolved.entry,
                resolved.slot,
                Descriptor::Buffer(BufferView::raw(0, 0)),
            ) {
                trace.status = "null-written";
                S_OK
            } else {
                trace.status = "host-write-failed";
                E_FAIL
            };
        }
        let Some(guest_addr) = srv_desc.gpu_virtual_address.checked_add(offset) else {
            trace_va_translate_miss_with_span(
                "CreateShaderResourceViewX",
                "overflow",
                requested_size,
            );
            trace.status = "unmapped-va";
            return S_OK;
        };
        let Some((address, rem, placed_rem, fast_slab)) = resolve_xbox_buffer_view(
            &dev.state,
            guest_addr,
            requested_size,
            "CreateShaderResourceViewX",
        ) else {
            trace.status = "unmapped-va";
            return S_OK;
        };
        let bounded_rem = placed_rem.map_or(rem, |logical_rem| rem.min(logical_rem));
        let raw_size = requested_size.min(bounded_rem);
        let unit = if stride > 0 {
            u64::from(stride)
        } else if let Some(fmt) = typed_fmt {
            u64::from(fmt.bytes_per_pixel().unwrap_or(4))
        } else {
            1
        };
        let size = if unit > 1 {
            (raw_size / unit) * unit
        } else {
            raw_size
        };
        if size == 0 {
            trace_va_translate_miss_with_span(
                "CreateShaderResourceViewX",
                "empty_range",
                requested_size,
            );
            trace.status = "unmapped-va";
            return S_OK;
        }
        let bv = BufferView {
            address,
            size,
            stride,
            format: typed_fmt,
        };
        let buf_meta = fast_slab
            .or_else(|| {
                dev.state
                    .buffer_addrs
                    .resolve_covering(guest_addr, size.max(1))
                    .or_else(|| dev.state.buffer_addrs.resolve(guest_addr))
                    .map(|(slab_id, slab_offset, _)| (slab_id, slab_offset))
            })
            .map(|(slab_id, slab_offset)| BufferViewMeta {
                slab_id: Some(slab_id),
                slab_offset,
                size,
                stride,
                format: typed_fmt,
                is_uav: false,
                is_rtas: false,
                guest_va: guest_addr,
                guest_host_bda: address,
                currently_shadow: false,
            });
        if write_shader_descriptor_with_buffer_meta(
            &dev.state,
            &resolved.entry,
            resolved.slot,
            Descriptor::Buffer(bv),
            buf_meta,
        ) {
            trace.status = "written";
            S_OK
        } else {
            trace.status = "host-write-failed";
            E_FAIL
        }
    } else if let Some(view_dimension) = match (res_desc.dimension, srv_desc.view_dimension) {
        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_SRV_DIMENSION_TEXTURE1D) => {
            Some(TextureViewDimension::D1)
        }
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2D) => {
            Some(TextureViewDimension::D2)
        }
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2DARRAY) => {
            Some(TextureViewDimension::D2Array)
        }
        (D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_SRV_DIMENSION_TEXTURE3D) => {
            Some(TextureViewDimension::D3)
        }
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURECUBE) => {
            Some(TextureViewDimension::Cube)
        }
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURECUBEARRAY) => {
            Some(TextureViewDimension::CubeArray)
        }
        _ => None,
    } {
        let should_trace_desc = is_depth_or_typeless_texture(res_desc.format, res_desc.flags);
        let emit_trace = |entry_is_depth: bool,
                          res_depth_or_array: u16,
                          res_mips: u16,
                          resolved_fmt: &'static str,
                          base_mip: u32,
                          mip_count: u32,
                          base_layer: u32,
                          layer_count: u32,
                          status: &'static str,
                          backing: Option<&'static str>| {
            if should_trace_desc || entry_is_depth || backing.is_some() {
                trace_depth_uav_view(&DepthUavViewDiag {
                    slot: 70,
                    method: "XboxCreateShaderResourceViewX",
                    res_dxgi_fmt: res_desc.format,
                    res_flags: res_desc.flags,
                    res_width: res_desc.width,
                    res_height: res_desc.height,
                    res_depth_or_array,
                    res_mips,
                    view_dim: srv_desc.view_dimension,
                    view_dxgi_fmt: srv_desc.format,
                    resolved_fmt,
                    base_mip,
                    mip_count,
                    base_layer,
                    layer_count,
                    status,
                    backing,
                });
            }
        };
        if srv_desc.gpu_virtual_address == 0 {
            return if write_shader_descriptor(
                &dev.state,
                &resolved.entry,
                resolved.slot,
                Descriptor::Buffer(BufferView::raw(0, 0)),
            ) {
                emit_trace(
                    false,
                    res_desc.depth_or_array_size,
                    res_desc.mip_levels,
                    "none",
                    0,
                    0,
                    0,
                    0,
                    "null_written",
                    None,
                );
                trace.status = "null-written";
                S_OK
            } else {
                emit_trace(
                    false,
                    res_desc.depth_or_array_size,
                    res_desc.mip_levels,
                    "none",
                    0,
                    0,
                    0,
                    0,
                    "host_write_failed",
                    None,
                );
                trace.status = "host-write-failed";
                E_FAIL
            };
        }
        // `_in_use` keeps idle eviction off the texture until its view is in the slot and
        // registered.
        let (_in_use, resolved_tex) = resolve_xbox_texture_for_view(
            &dev.state,
            &res_desc,
            srv_desc.gpu_virtual_address,
            srv_desc.format,
            false,
        );
        let (entry, is_inline, uploaded_bytes) = match resolved_tex {
            Ok(resolved_tex) => resolved_tex,
            Err(status) => {
                emit_trace(
                    false,
                    res_desc.depth_or_array_size,
                    res_desc.mip_levels,
                    "none",
                    0,
                    0,
                    0,
                    0,
                    status,
                    None,
                );
                trace.status = status;
                return S_OK;
            }
        };
        trace.inline_meta = Some(XboxCreateSrvXInlineMeta {
            inline: is_inline,
            layout: res_desc.layout,
            uploaded: uploaded_bytes,
        });
        let dual = dev
            .state
            .dual_depth_uav_textures
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&entry.texture_id)
            .cloned();
        let entry_is_depth = entry.format.is_depth() || dual.is_some();
        let view_fmt = if srv_desc.format == DXGI_FORMAT_UNKNOWN {
            dxgi_to_format(res_desc.format)
                .or_else(|| depth_stencil_plane_srv_format(res_desc.format, entry.format))
                .unwrap_or(entry.format)
        } else if let Some(fmt) = dxgi_to_format(srv_desc.format)
            .or_else(|| depth_stencil_plane_srv_format(srv_desc.format, entry.format))
        {
            fmt
        } else {
            emit_trace(
                entry_is_depth,
                entry.depth_or_array,
                entry.mip_levels,
                "none",
                0,
                0,
                0,
                0,
                "unsupported_format",
                None,
            );
            trace.status = "unsupported_format";
            return S_OK;
        };
        let view_fmt_name = format_name(view_fmt);
        let tex_mips = u32::from(entry.mip_levels).max(1);
        let tex_layers = if entry.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            1
        } else {
            u32::from(entry.depth_or_array).max(1)
        };
        let base_mip = (srv_desc.first_element_or_mip & 0xFFFF_FFFF) as u32;
        let raw_mip_levels = (srv_desc.first_element_or_mip >> 32) as u32;
        if base_mip >= tex_mips {
            emit_trace(
                entry_is_depth,
                entry.depth_or_array,
                entry.mip_levels,
                view_fmt_name,
                base_mip,
                0,
                0,
                0,
                "invalid_subresource",
                None,
            );
            trace.status = "invalid-subresource";
            return S_OK;
        }
        let remaining_mips = tex_mips - base_mip;
        let mip_count = if raw_mip_levels == u32::MAX {
            remaining_mips
        } else if raw_mip_levels == 0 {
            1
        } else {
            raw_mip_levels.min(remaining_mips)
        };
        let (base_layer, layer_count) = match view_dimension {
            TextureViewDimension::D1 | TextureViewDimension::D2 | TextureViewDimension::D3 => {
                (0u32, 1u32)
            }
            TextureViewDimension::D2Array => {
                let first = srv_desc.num_elements_or_mips;
                if first >= tex_layers {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        base_mip,
                        mip_count,
                        first,
                        0,
                        "invalid_subresource",
                        None,
                    );
                    trace.status = "invalid-subresource";
                    return S_OK;
                }
                let rem = tex_layers - first;
                let raw_count = srv_desc.structure_byte_stride;
                let count = if raw_count == 0 || raw_count == u32::MAX {
                    rem
                } else {
                    raw_count.min(rem)
                };
                if count == 0 {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        base_mip,
                        mip_count,
                        first,
                        0,
                        "invalid_subresource",
                        None,
                    );
                    trace.status = "invalid-subresource";
                    return S_OK;
                }
                (first, count)
            }
            TextureViewDimension::Cube => {
                if tex_layers < 6 || entry.width != u64::from(entry.height) {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        base_mip,
                        mip_count,
                        0,
                        6,
                        "invalid_subresource",
                        None,
                    );
                    trace.status = "invalid-subresource";
                    return S_OK;
                }
                (0, 6)
            }
            TextureViewDimension::CubeArray => {
                let first = srv_desc.num_elements_or_mips;
                if first % 6 != 0 || first >= tex_layers || entry.width != u64::from(entry.height) {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        base_mip,
                        mip_count,
                        first,
                        0,
                        "invalid_subresource",
                        None,
                    );
                    trace.status = "invalid-subresource";
                    return S_OK;
                }
                let rem = tex_layers - first;
                if rem < 6 {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        base_mip,
                        mip_count,
                        first,
                        0,
                        "invalid_subresource",
                        None,
                    );
                    trace.status = "invalid-subresource";
                    return S_OK;
                }
                let raw_cubes = srv_desc.structure_byte_stride;
                let count = if raw_cubes == 0 || raw_cubes == u32::MAX {
                    (rem / 6) * 6
                } else {
                    match raw_cubes.checked_mul(6) {
                        Some(n) if n <= rem => n,
                        _ => {
                            emit_trace(
                                entry_is_depth,
                                entry.depth_or_array,
                                entry.mip_levels,
                                view_fmt_name,
                                base_mip,
                                mip_count,
                                first,
                                0,
                                "invalid_subresource",
                                None,
                            );
                            trace.status = "invalid-subresource";
                            return S_OK;
                        }
                    }
                };
                if count == 0 {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        base_mip,
                        mip_count,
                        first,
                        0,
                        "invalid_subresource",
                        None,
                    );
                    trace.status = "invalid-subresource";
                    return S_OK;
                }
                (first, count)
            }
            _ => {
                emit_trace(
                    entry_is_depth,
                    entry.depth_or_array,
                    entry.mip_levels,
                    view_fmt_name,
                    base_mip,
                    mip_count,
                    0,
                    0,
                    "unsupported_dimension",
                    None,
                );
                trace.status = "unsupported_dimension";
                return S_OK;
            }
        };
        let (target_id, target_fmt, backing) = if let Some(ref dual) = dual {
            if srv_desc.format == DXGI_FORMAT_UNKNOWN || view_fmt == dual.depth_format {
                (dual.depth_id, dual.depth_format, Some("depth"))
            } else {
                let storage_fmt = DualDepthUavState::resolve_storage_view_format(
                    dual.guest_dxgi_format,
                    dual.depth_format,
                    srv_desc.format,
                    view_fmt,
                );
                if DualDepthUavState::compatible_storage_format(dual.depth_format, storage_fmt) {
                    match dual.ensure_storage(&*dev.state.host, storage_fmt) {
                        Ok((sid, _)) => (sid, storage_fmt, Some("storage")),
                        Err(status) => {
                            emit_trace(
                                entry_is_depth,
                                entry.depth_or_array,
                                entry.mip_levels,
                                format_name(storage_fmt),
                                base_mip,
                                mip_count,
                                base_layer,
                                layer_count,
                                status,
                                Some("storage"),
                            );
                            trace.status = status;
                            return S_OK;
                        }
                    }
                } else {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        format_name(storage_fmt),
                        base_mip,
                        mip_count,
                        base_layer,
                        layer_count,
                        "incompatible_view_format",
                        None,
                    );
                    trace.status = "incompatible_view_format";
                    return S_OK;
                }
            }
        } else {
            (
                entry.texture_id,
                resolve_non_dual_depth_srv_format(entry.format, view_fmt),
                None,
            )
        };
        let target_fmt_name = format_name(target_fmt);
        let aspect_dxgi_fmt = if srv_desc.format == DXGI_FORMAT_UNKNOWN {
            res_desc.format
        } else {
            srv_desc.format
        };
        let view_desc = TextureViewDesc {
            texture: target_id,
            dimension: view_dimension,
            format: target_fmt,
            aspect: srv_aspect_for_format(aspect_dxgi_fmt, target_fmt),
            base_mip,
            mip_count,
            base_layer,
            layer_count,
        };
        let (view_id, tracked) = if is_inline {
            match acquire_inline_texture_view(&dev.state, &view_desc, false, dual.is_none()) {
                Ok(id) => (id, true),
                Err(err) => {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        target_fmt_name,
                        base_mip,
                        mip_count,
                        base_layer,
                        layer_count,
                        classify_host_pipeline_error(&err),
                        backing,
                    );
                    trace.status = "host-view-failed";
                    return S_OK;
                }
            }
        } else {
            match acquire_resource_child_view(&dev.state, &view_desc, false, true) {
                Ok(res) => res,
                Err(err) => {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        target_fmt_name,
                        base_mip,
                        mip_count,
                        base_layer,
                        layer_count,
                        classify_host_pipeline_error(&err),
                        backing,
                    );
                    trace.status = "host-view-failed";
                    return S_OK;
                }
            }
        };
        if write_shader_descriptor(
            &dev.state,
            &resolved.entry,
            resolved.slot,
            Descriptor::Texture(view_id),
        ) {
            if let Some(ref dual) = dual {
                if backing == Some("depth") {
                    dual.has_depth_srv.store(true, Ordering::Release);
                } else if backing == Some("storage")
                    && let Some(aspect) =
                        DualDepthUavState::storage_sync_aspect(dual.depth_format, target_fmt)
                {
                    dual.mark_storage_srv_for_aspect(aspect);
                }
            }
            crate::frame_inspect::register_shader_view_if_enabled(
                &dev.state.host,
                view_id,
                target_id,
                entry.width,
                entry.height,
                target_fmt,
                base_mip,
                base_layer,
                false,
            );
            emit_trace(
                entry_is_depth,
                entry.depth_or_array,
                entry.mip_levels,
                target_fmt_name,
                base_mip,
                mip_count,
                base_layer,
                layer_count,
                "ok",
                backing,
            );
            trace.status = "written";
            S_OK
        } else {
            if !tracked {
                dev.state.host.destroy_texture_view(view_id);
            }
            emit_trace(
                entry_is_depth,
                entry.depth_or_array,
                entry.mip_levels,
                target_fmt_name,
                base_mip,
                mip_count,
                base_layer,
                layer_count,
                "host_write_failed",
                backing,
            );
            trace.status = "host-write-failed";
            E_FAIL
        }
    } else {
        if res_desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER
            && is_depth_or_typeless_texture(res_desc.format, res_desc.flags)
        {
            trace_depth_uav_view(&DepthUavViewDiag {
                slot: 70,
                method: "XboxCreateShaderResourceViewX",
                res_dxgi_fmt: res_desc.format,
                res_flags: res_desc.flags,
                res_width: res_desc.width,
                res_height: res_desc.height,
                res_depth_or_array: res_desc.depth_or_array_size,
                res_mips: res_desc.mip_levels,
                view_dim: srv_desc.view_dimension,
                view_dxgi_fmt: srv_desc.format,
                resolved_fmt: "none",
                base_mip: 0,
                mip_count: 0,
                base_layer: 0,
                layer_count: 0,
                status: "unsupported_dimension",
                backing: None,
            });
        }
        trace.status = "unsupported_dimension";
        S_OK
    }
}

struct XboxCreateUavXTrace {
    desc: Option<D3D12_UNORDERED_ACCESS_VIEW_DESC_X>,
    status: &'static str,
}

nyxia_guest_fn! {
/// Console-origin slot-71 extended unordered access view creation (`CreateUnorderedAccessViewX`).
///
/// Shares the Win64 `ID3D12Device8::CreateSamplerFeedbackUnorderedAccessView` vtable signature
/// (`rcx = this`, `rdx = p_resource_desc`, `r8 = p_uav_desc_x`, `r9 = dest_descriptor`).
pub(in crate::device) unsafe extern "win64" fn dev_xbox_create_unordered_access_view_x(
    this: *mut c_void,
    p_resource_desc: *mut c_void,
    p_uav_desc_x: *mut c_void,
    dest_descriptor: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let mut trace = XboxCreateUavXTrace {
        desc: None,
        status: "skipped-invalid-device",
    };
    // SAFETY: Pointer validation happens inside the inner helper.
    unsafe {
        xbox_create_unordered_access_view_x_inner(
            this,
            p_resource_desc.cast::<D3D12_RESOURCE_DESC>(),
            p_uav_desc_x.cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC_X>(),
            dest_descriptor,
            &mut trace,
        );
    }
    trace_xbox_create_unordered_access_view_x(
        this,
        trace.desc.as_ref(),
        dest_descriptor,
        trace.status,
    );
}
}

unsafe fn xbox_create_unordered_access_view_x_inner(
    this: *mut c_void,
    p_resource_desc: *const D3D12_RESOURCE_DESC,
    p_uav_desc_x: *const D3D12_UNORDERED_ACCESS_VIEW_DESC_X,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    trace: &mut XboxCreateUavXTrace,
) {
    trace_device_slot(71, "CreateUnorderedAccessViewX", this);
    if !is_active_device(this) {
        trace.status = "skipped-invalid-device";
        return;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace.status = "skipped-invalid-device";
        return;
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        trace.status = "skipped-wrong-origin";
        return;
    }
    if p_resource_desc.is_null() || p_uav_desc_x.is_null() {
        trace.status = "skipped-null-desc";
        return;
    }
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    else {
        trace.status = "skipped-invalid-handle";
        return;
    };
    // SAFETY: Both descriptor pointers were checked non-null; copied with unaligned reads.
    let res_desc = unsafe { std::ptr::read_unaligned(p_resource_desc) };
    let uav_desc = unsafe { std::ptr::read_unaligned(p_uav_desc_x) };
    trace.desc = Some(uav_desc);

    if res_desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER
        && uav_desc.view_dimension == D3D12_UAV_DIMENSION_BUFFER
    {
        let is_raw = (uav_desc.flags & D3D12_BUFFER_UAV_FLAG_RAW) != 0;
        let stride = if is_raw {
            0
        } else {
            uav_desc.structure_byte_stride
        };
        let typed_fmt = if !is_raw && stride == 0 && uav_desc.format != DXGI_FORMAT_UNKNOWN {
            dxgi_to_format(uav_desc.format)
        } else {
            None
        };
        let elem_bytes = if stride > 0 {
            u64::from(stride)
        } else if let Some(fmt) = typed_fmt {
            u64::from(fmt.bytes_per_pixel().unwrap_or(4))
        } else {
            4
        };
        let offset = uav_desc.first_element_or_mip.saturating_mul(elem_bytes);
        let requested_size = if uav_desc.num_elements_or_plane > 0 {
            u64::from(uav_desc.num_elements_or_plane).saturating_mul(elem_bytes)
        } else {
            res_desc.width
        };
        if uav_desc.gpu_virtual_address == 0 {
            if write_shader_descriptor(
                &dev.state,
                &resolved.entry,
                resolved.slot,
                Descriptor::Buffer(BufferView::raw(0, 0)),
            ) {
                trace.status = "null-written";
            } else {
                trace.status = "host-write-failed";
            }
            return;
        }
        let Some(guest_addr) = uav_desc.gpu_virtual_address.checked_add(offset) else {
            trace_va_translate_miss_with_span(
                "CreateUnorderedAccessViewX",
                "overflow",
                requested_size,
            );
            trace.status = "unmapped-va";
            return;
        };
        let Some((address, rem, placed_rem, fast_slab)) = resolve_xbox_buffer_view(
            &dev.state,
            guest_addr,
            requested_size,
            "CreateUnorderedAccessViewX",
        ) else {
            trace.status = "unmapped-va";
            return;
        };
        let bounded_rem = placed_rem.map_or(rem, |logical_rem| rem.min(logical_rem));
        let raw_size = requested_size.min(bounded_rem);
        let unit = if stride > 0 {
            u64::from(stride)
        } else if let Some(fmt) = typed_fmt {
            u64::from(fmt.bytes_per_pixel().unwrap_or(4))
        } else {
            1
        };
        let size = if unit > 1 {
            (raw_size / unit) * unit
        } else {
            raw_size
        };
        if size == 0 {
            trace_va_translate_miss_with_span(
                "CreateUnorderedAccessViewX",
                "empty_range",
                requested_size,
            );
            trace.status = "unmapped-va";
            return;
        }
        let bv = BufferView {
            address,
            size,
            stride,
            format: typed_fmt,
        };
        let buf_meta = fast_slab
            .or_else(|| {
                dev.state
                    .buffer_addrs
                    .resolve_covering(guest_addr, size.max(1))
                    .or_else(|| dev.state.buffer_addrs.resolve(guest_addr))
                    .map(|(slab_id, slab_offset, _)| (slab_id, slab_offset))
            })
            .map(|(slab_id, slab_offset)| BufferViewMeta {
                slab_id: Some(slab_id),
                slab_offset,
                size,
                stride,
                format: typed_fmt,
                is_uav: true,
                is_rtas: false,
                guest_va: guest_addr,
                guest_host_bda: address,
                currently_shadow: false,
            });
        if write_shader_descriptor_with_buffer_meta(
            &dev.state,
            &resolved.entry,
            resolved.slot,
            Descriptor::Buffer(bv),
            buf_meta,
        ) {
            trace.status = "written";
        } else {
            trace.status = "host-write-failed";
        }
    } else if let Some(view_dimension) =
        resolve_uav_texture_view_dimension(res_desc.dimension, uav_desc.view_dimension)
    {
        let should_trace_desc = is_depth_or_typeless_texture(res_desc.format, res_desc.flags);
        let emit_trace = |entry_is_depth: bool,
                          res_depth_or_array: u16,
                          res_mips: u16,
                          resolved_fmt: &'static str,
                          base_mip: u32,
                          mip_count: u32,
                          base_layer: u32,
                          layer_count: u32,
                          status: &'static str,
                          backing: Option<&'static str>| {
            if should_trace_desc || entry_is_depth || backing.is_some() {
                trace_depth_uav_view(&DepthUavViewDiag {
                    slot: 71,
                    method: "XboxCreateUnorderedAccessViewX",
                    res_dxgi_fmt: res_desc.format,
                    res_flags: res_desc.flags,
                    res_width: res_desc.width,
                    res_height: res_desc.height,
                    res_depth_or_array,
                    res_mips,
                    view_dim: uav_desc.view_dimension,
                    view_dxgi_fmt: uav_desc.format,
                    resolved_fmt,
                    base_mip,
                    mip_count,
                    base_layer,
                    layer_count,
                    status,
                    backing,
                });
            }
        };
        if uav_desc.gpu_virtual_address == 0 {
            if write_shader_descriptor(
                &dev.state,
                &resolved.entry,
                resolved.slot,
                Descriptor::Buffer(BufferView::raw(0, 0)),
            ) {
                emit_trace(
                    false,
                    res_desc.depth_or_array_size,
                    res_desc.mip_levels,
                    "none",
                    0,
                    0,
                    0,
                    0,
                    "null_written",
                    None,
                );
                trace.status = "null-written";
            } else {
                emit_trace(
                    false,
                    res_desc.depth_or_array_size,
                    res_desc.mip_levels,
                    "none",
                    0,
                    0,
                    0,
                    0,
                    "host_write_failed",
                    None,
                );
                trace.status = "host-write-failed";
            }
            return;
        }
        // `_in_use` keeps idle eviction off the texture until its view is in the slot and
        // registered.
        let (_in_use, resolved_tex) = resolve_xbox_texture_for_view(
            &dev.state,
            &res_desc,
            uav_desc.gpu_virtual_address,
            uav_desc.format,
            true,
        );
        let (entry, is_inline, _uploaded_bytes) = match resolved_tex {
            Ok(resolved_tex) => resolved_tex,
            Err(status) => {
                emit_trace(
                    false,
                    res_desc.depth_or_array_size,
                    res_desc.mip_levels,
                    "none",
                    0,
                    0,
                    0,
                    0,
                    status,
                    None,
                );
                trace.status = status;
                return;
            }
        };
        let dual = dev
            .state
            .dual_depth_uav_textures
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&entry.texture_id)
            .cloned();
        let entry_is_depth = entry.format.is_depth() || dual.is_some();
        let view_fmt = if let Some(ref dual) = dual {
            match resolve_dual_uav_storage_format(dual, uav_desc.format) {
                Ok(fmt) => fmt,
                Err(status) => {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        "none",
                        0,
                        0,
                        0,
                        0,
                        status,
                        Some("storage"),
                    );
                    trace.status = status;
                    return;
                }
            }
        } else if uav_desc.format == DXGI_FORMAT_UNKNOWN {
            dxgi_to_format(res_desc.format).unwrap_or(entry.format)
        } else if let Some(fmt) = dxgi_to_format(uav_desc.format) {
            fmt
        } else {
            emit_trace(
                entry_is_depth,
                entry.depth_or_array,
                entry.mip_levels,
                "none",
                0,
                0,
                0,
                0,
                "unsupported_format",
                None,
            );
            trace.status = "unsupported_format";
            return;
        };
        let view_fmt_name = format_name(view_fmt);
        let ResolvedUavSubresource {
            mip_slice,
            base_layer,
            layer_count,
            uav_sub,
        } = match resolve_uav_texture_subresource(
            entry.dimension,
            view_dimension,
            entry.depth_or_array,
            entry.mip_levels,
            uav_desc.first_element_or_mip,
            uav_desc.num_elements_or_plane,
        ) {
            Ok(sub) => sub,
            Err(status) => {
                let raw_mip = (uav_desc.first_element_or_mip & 0xFFFF_FFFF) as u32;
                let raw_first_layer = (uav_desc.first_element_or_mip >> 32) as u32;
                emit_trace(
                    entry_is_depth,
                    entry.depth_or_array,
                    entry.mip_levels,
                    view_fmt_name,
                    raw_mip,
                    1,
                    raw_first_layer,
                    0,
                    status,
                    dual.as_ref().map(|_| "storage"),
                );
                trace.status = if status == "invalid_subresource" {
                    "invalid-subresource"
                } else {
                    status
                };
                return;
            }
        };
        let (target_id, backing) = if let Some(ref dual) = dual {
            match dual.ensure_storage(&*dev.state.host, view_fmt) {
                Ok((sid, _)) => (sid, Some("storage")),
                Err(status) => {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        mip_slice,
                        1,
                        base_layer,
                        layer_count,
                        status,
                        Some("storage"),
                    );
                    trace.status = status;
                    return;
                }
            }
        } else {
            (entry.texture_id, None)
        };
        let view_desc = TextureViewDesc {
            texture: target_id,
            dimension: view_dimension,
            format: view_fmt,
            aspect: view_fmt.aspect(),
            base_mip: mip_slice,
            mip_count: 1,
            base_layer,
            layer_count,
        };
        let (view_id, tracked) = if is_inline {
            match acquire_inline_texture_view(&dev.state, &view_desc, true, false) {
                Ok(id) => (id, true),
                Err(err) => {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        mip_slice,
                        1,
                        base_layer,
                        layer_count,
                        classify_host_pipeline_error(&err),
                        backing,
                    );
                    trace.status = "host-view-failed";
                    return;
                }
            }
        } else {
            match acquire_resource_child_view(&dev.state, &view_desc, true, true) {
                Ok(res) => res,
                Err(err) => {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        mip_slice,
                        1,
                        base_layer,
                        layer_count,
                        classify_host_pipeline_error(&err),
                        backing,
                    );
                    trace.status = "host-view-failed";
                    return;
                }
            }
        };
        if write_shader_descriptor_with_uav_subresource(
            &dev.state,
            &resolved.entry,
            resolved.slot,
            Descriptor::StorageTexture(view_id),
            uav_sub,
        ) {
            if let Some(ref dual) = dual
                && let Some(aspect) =
                    DualDepthUavState::storage_sync_aspect(dual.depth_format, view_fmt)
            {
                dual.register_uav_view_aspect(view_id, aspect);
            }
            crate::frame_inspect::register_shader_view_if_enabled(
                &dev.state.host,
                view_id,
                target_id,
                entry.width,
                entry.height,
                view_fmt,
                mip_slice,
                base_layer,
                true,
            );
            emit_trace(
                entry_is_depth,
                entry.depth_or_array,
                entry.mip_levels,
                view_fmt_name,
                mip_slice,
                1,
                base_layer,
                layer_count,
                "ok",
                backing,
            );
            trace.status = "written";
        } else {
            if !tracked {
                dev.state.host.destroy_texture_view(view_id);
            }
            emit_trace(
                entry_is_depth,
                entry.depth_or_array,
                entry.mip_levels,
                view_fmt_name,
                mip_slice,
                1,
                base_layer,
                layer_count,
                "host_write_failed",
                backing,
            );
            trace.status = "host-write-failed";
        }
    } else {
        if res_desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER
            && is_depth_or_typeless_texture(res_desc.format, res_desc.flags)
        {
            trace_depth_uav_view(&DepthUavViewDiag {
                slot: 71,
                method: "XboxCreateUnorderedAccessViewX",
                res_dxgi_fmt: res_desc.format,
                res_flags: res_desc.flags,
                res_width: res_desc.width,
                res_height: res_desc.height,
                res_depth_or_array: res_desc.depth_or_array_size,
                res_mips: res_desc.mip_levels,
                view_dim: uav_desc.view_dimension,
                view_dxgi_fmt: uav_desc.format,
                resolved_fmt: "none",
                base_mip: 0,
                mip_count: 0,
                base_layer: 0,
                layer_count: 0,
                status: "unsupported_dimension",
                backing: None,
            });
        }
        trace.status = "unsupported_dimension";
    }
}
