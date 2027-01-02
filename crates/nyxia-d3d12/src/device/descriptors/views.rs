//! Constant buffer, shader resource, unordered access, render target, and depth-stencil view handlers.

use crate::format_name::format_name;
use crate::heap::{BufferViewMeta, CpuDescriptorSlot, UavTextureSubresource};
use crate::resource::{
    BufferSubrangeResolution, DualDepthUavState, ID3D12Resource, ResolvedBufferSubrange,
    ResourceHandle, ScopedTimelineEpoch,
};
use crate::trace::{
    DepthUavViewDiag, classify_host_pipeline_error, is_depth_or_typeless_texture,
    trace_create_rtas_srv, trace_depth_uav_view, trace_device_slot, trace_rtv_dsv_create,
    trace_va_translate_miss_with_span,
};
use crate::types::{
    D3D12_CONSTANT_BUFFER_VIEW_DESC, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DEPTH_STENCIL_VIEW_DESC,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DSV_DIMENSION_TEXTURE1D,
    D3D12_DSV_DIMENSION_TEXTURE1DARRAY, D3D12_DSV_DIMENSION_TEXTURE2D,
    D3D12_DSV_DIMENSION_TEXTURE2DARRAY, D3D12_DSV_DIMENSION_TEXTURE2DMS,
    D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY, D3D12_DSV_DIMENSION_UNKNOWN,
    D3D12_RENDER_TARGET_VIEW_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
    D3D12_SRV_DIMENSION_TEXTURE1D, D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
    D3D12_SRV_DIMENSION_TEXTURE2DARRAY, D3D12_SRV_DIMENSION_TEXTURE2DMS,
    D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY, D3D12_SRV_DIMENSION_TEXTURE3D,
    D3D12_SRV_DIMENSION_TEXTURECUBE, D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
    D3D12_UNORDERED_ACCESS_VIEW_DESC, DXGI_FORMAT_UNKNOWN, dxgi_to_format,
};
use gantry_host_api::descriptor::{BufferView, Descriptor};
use gantry_host_api::resource::{Format, TextureViewDesc, TextureViewDimension};
use std::ffi::c_void;
use std::sync::atomic::Ordering;

use super::super::{DeviceOrigin, DeviceState, ID3D12Device};
use super::copy::{
    write_shader_descriptor, write_shader_descriptor_with_buffer_meta,
    write_shader_descriptor_with_uav_subresource,
};
use super::resolve::{
    acquire_resource_child_view, depth_stencil_plane_srv_format, resolve_descriptor_destination,
    resolve_dual_uav_storage_format, resolve_non_dual_depth_srv_format,
    resolve_or_auto_import_xbox_host_address, resolve_uav_texture_subresource,
    resolve_uav_texture_view_dimension, srv_aspect_for_format,
};

const XBOX_CBV_REGISTER_STRIDE: u32 = 16;

nyxia_guest_fn! {
pub(in crate::device) unsafe extern "win64" fn dev_create_constant_buffer_view(
    this: *mut c_void,
    desc: *const D3D12_CONSTANT_BUFFER_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    trace_device_slot(17, "CreateConstantBufferView", this);
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    else {
        return;
    };
    let null_view = Descriptor::Buffer(BufferView::raw(0, 0));
    if desc.is_null() {
        let _ = write_shader_descriptor(&dev.state, &resolved.entry, resolved.slot, null_view);
        return;
    }
    // SAFETY: Checked non-null.
    let d = unsafe { *desc };
    if d.buffer_location == 0 || d.size_in_bytes == 0 {
        let _ = write_shader_descriptor(&dev.state, &resolved.entry, resolved.slot, null_view);
        return;
    }
    let (address, size) = match resolve_or_auto_import_xbox_host_address(
        &dev.state,
        d.buffer_location,
        u64::from(d.size_in_bytes).max(1),
    ) {
        Ok((host_addr, rem)) => {
            let clamped = u64::from(d.size_in_bytes).min(rem);
            if clamped == 0 && dev.state.device_origin == DeviceOrigin::Xbox {
                return;
            }
            (host_addr, clamped)
        }
        Err(reason) if dev.state.device_origin == DeviceOrigin::Xbox => {
            trace_va_translate_miss_with_span(
                "CreateConstantBufferView",
                reason,
                u64::from(d.size_in_bytes),
            );
            return;
        }
        Err(_) => (d.buffer_location, u64::from(d.size_in_bytes)),
    };
    let stride = u64::from(XBOX_CBV_REGISTER_STRIDE);
    let buffer_view = if dev.state.device_origin == DeviceOrigin::Xbox && size >= stride {
        // GFX10 constant buffers are arrays of 16-byte (float4) constant registers.
        // Floor clamped sizes to a multiple of 16 so Gantry encodes V#.STRIDE = 16 and
        // V#.NUM_RECORDS = aligned_size / 16 without rejecting non-multiple remainders.
        // Keep sub-16-byte CBVs raw so scalar loads and register 0 remain readable rather
        // than collapsing a tiny allocation to a null descriptor.
        let aligned_size = size & !(stride - 1);
        BufferView::structured(address, aligned_size, XBOX_CBV_REGISTER_STRIDE)
    } else {
        BufferView::raw(address, size)
    };
    let view = Descriptor::Buffer(buffer_view);
    let buf_meta = if buffer_view.size > 0 {
        dev.state
            .buffer_addrs
            .resolve_covering(d.buffer_location, buffer_view.size.max(1))
            .or_else(|| dev.state.buffer_addrs.resolve(d.buffer_location))
            .map(|(slab_id, slab_offset, _)| BufferViewMeta {
                slab_id: Some(slab_id),
                slab_offset,
                size: buffer_view.size,
                stride: buffer_view.stride,
                format: buffer_view.format,
                is_uav: false,
                is_rtas: false,
                guest_va: d.buffer_location,
                guest_host_bda: buffer_view.address,
                currently_shadow: false,
            })
    } else {
        None
    };
    let _ = write_shader_descriptor_with_buffer_meta(
        &dev.state,
        &resolved.entry,
        resolved.slot,
        view,
        buf_meta,
    );
}
}

enum ResolvedBufferBase {
    Ready {
        buf_id: Option<gantry_host_api::BufferId>,
        base: u64,
        avail: Option<u64>,
        slab_offset_base: u64,
    },
    Null,
    Unmapped,
}

/// Resolve the host base device address and available byte span for a buffer SRV/UAV subrange.
///
/// - `resolved.host_offset` already includes `offset` (resource-relative byte offset), so `base`
///   is `addr + resolved.host_offset` and `avail` is measured from byte `offset` to the end of
///   the resource (`res.desc.width - offset`) intersected with
///   `host.buffer_desc(resolved.buf_id).size - resolved.host_offset` when available.
/// - On Xbox auto-import fallback, translates `res.gpu_address + offset` and intersects `rem`
///   with `res.desc.width - offset` when non-zero.
/// - Otherwise (`res.gpu_address + offset`), `avail` is `Some(res.desc.width - offset)` when
///   non-zero.
fn resolve_buffer_view_base_and_avail(
    dev: &DeviceState,
    res: &crate::resource::ResourceInner,
    resolved: ResolvedBufferSubrange,
    offset: u64,
    requested_size: u64,
    op_name: &'static str,
) -> ResolvedBufferBase {
    let res_width = res.desc.width;
    let res_rem = (res_width > 0).then(|| res_width.saturating_sub(offset));
    if let Some(addr) = dev
        .host
        .buffer_address(resolved.buf_id)
        .ok()
        .filter(|&b| b != 0)
    {
        let host_off = resolved.host_offset;
        let Some(base) = addr.checked_add(host_off) else {
            return ResolvedBufferBase::Null;
        };
        let host_rem = dev
            .host
            .buffer_desc(resolved.buf_id)
            .ok()
            .map(|bd| bd.size.saturating_sub(host_off));
        let avail = match (res_rem, host_rem) {
            (Some(r), Some(rem)) => Some(r.min(rem)),
            (Some(r), None) => Some(r),
            (None, Some(rem)) => Some(rem),
            (None, None) => None,
        };
        ResolvedBufferBase::Ready {
            buf_id: Some(resolved.buf_id),
            base,
            avail,
            slab_offset_base: host_off,
        }
    } else if dev.device_origin == DeviceOrigin::Xbox {
        let Some(sub_va) = res.gpu_address.checked_add(offset) else {
            return ResolvedBufferBase::Null;
        };
        let min_span = match res_rem {
            Some(r) => requested_size.min(r),
            None => requested_size,
        }
        .max(1);
        match resolve_or_auto_import_xbox_host_address(dev, sub_va, min_span) {
            Ok((base, rem)) => {
                let avail = Some(match res_rem {
                    Some(r) => r.min(rem),
                    None => rem,
                });
                let live_entry = dev
                    .buffer_addrs
                    .resolve_covering(sub_va, min_span)
                    .or_else(|| dev.buffer_addrs.resolve(sub_va));
                ResolvedBufferBase::Ready {
                    buf_id: live_entry.map(|(id, _, _)| id),
                    base,
                    avail,
                    slab_offset_base: live_entry
                        .map_or(resolved.host_offset, |(_, slab_off, _)| slab_off),
                }
            }
            Err(reason) => {
                // If `res.gpu_address` itself resolves to a backing buffer shorter than `offset`,
                // this view is out-of-bounds rather than unmapped: emit a null view so callers
                // overwrite any stale descriptor slot.
                if offset > 0
                    && matches!(
                        resolve_or_auto_import_xbox_host_address(dev, res.gpu_address, 1),
                        Ok((_, rem)) if offset >= rem
                    )
                {
                    return ResolvedBufferBase::Null;
                }
                trace_va_translate_miss_with_span(op_name, reason, min_span);
                ResolvedBufferBase::Unmapped
            }
        }
    } else {
        let Some(base) = res.gpu_address.checked_add(offset) else {
            return ResolvedBufferBase::Null;
        };
        ResolvedBufferBase::Ready {
            buf_id: Some(resolved.buf_id),
            base,
            avail: res_rem,
            slab_offset_base: resolved.host_offset,
        }
    }
}

/// Clamp `(offset, requested_size)` against `avail` bytes from `base` and construct a Gantry
/// [`BufferView`].
///
/// Emits `BufferView::raw(0, 0)` when `offset >= avail`, when the clamped size is `0`, or when
/// `base + offset` overflows. Floors clamped sizes for structured/typed views to an exact multiple
/// of their element stride/texel width so Gantry never rejects a truncated trailing element.
fn build_clamped_buffer_view(
    base: u64,
    avail: Option<u64>,
    offset: u64,
    requested_size: u64,
    stride: u32,
    format: Option<Format>,
) -> BufferView {
    let clamped_size = match avail {
        Some(avail_bytes) => {
            if offset >= avail_bytes {
                return BufferView::raw(0, 0);
            }
            requested_size.min(avail_bytes - offset)
        }
        None => requested_size,
    };
    let unit = if stride > 0 {
        u64::from(stride)
    } else if let Some(fmt) = format {
        u64::from(fmt.bytes_per_pixel().unwrap_or(4))
    } else {
        1
    };
    let clamped_size = if unit > 1 {
        (clamped_size / unit) * unit
    } else {
        clamped_size
    };
    if clamped_size == 0 {
        return BufferView::raw(0, 0);
    }
    let Some(address) = base.checked_add(offset) else {
        return BufferView::raw(0, 0);
    };
    BufferView {
        address,
        size: clamped_size,
        stride,
        format,
    }
}

/// Validate a raytracing acceleration structure SRV `Location` guest VA before encoding
/// `BufferView::raw(location, 0)` into a descriptor slot.
///
/// Requires a non-zero, 4-byte-aligned, canonical low-half 48-bit address (`(location >> 48) == 0`
/// and `BufferView::is_canonical_48bit_range(location, 0)`) so Gantry's `write_descriptors`
/// encodes `[lo, hi, 0, 0]` cleanly and never rejects a non-canonical address.
#[inline]
pub(in crate::device) const fn is_valid_rtas_srv_location(location: u64) -> bool {
    location != 0
        && location.is_multiple_of(4)
        && (location >> 48) == 0
        && BufferView::is_canonical_48bit_range(location, 0)
}

nyxia_guest_fn! {
pub(in crate::device) unsafe extern "win64" fn dev_create_shader_resource_view(
    this: *mut c_void,
    resource: *mut c_void,
    desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    trace_device_slot(18, "CreateShaderResourceView", this);
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    else {
        return;
    };
    if !desc.is_null() {
        // SAFETY: Checked non-null; copied with an unaligned read.
        let d = unsafe { std::ptr::read_unaligned(desc) };
        if d.view_dimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE {
            let location = d.first_element_or_mip;
            let valid = dev.state.device_origin == DeviceOrigin::Xbox
                && is_valid_rtas_srv_location(location);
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
            let ok = write_shader_descriptor_with_buffer_meta(
                &dev.state,
                &resolved.entry,
                resolved.slot,
                Descriptor::Buffer(bv),
                rtas_meta,
            );
            let status = if !ok {
                "host-write-failed"
            } else if valid {
                "written"
            } else if dev.state.device_origin != DeviceOrigin::Xbox {
                "null-non-xbox"
            } else {
                "null-invalid-location"
            };
            trace_create_rtas_srv(this, !resource.is_null(), dest, location, status);
            return;
        }
    }
    if resource.is_null() {
        let _ = write_shader_descriptor(
            &dev.state,
            &resolved.entry,
            resolved.slot,
            Descriptor::Buffer(BufferView::raw(0, 0)),
        );
        return;
    }
    // SAFETY: Valid `ID3D12Resource`.
    let Some(res) = (unsafe { ID3D12Resource::from_raw(resource) }) else {
        return;
    };
    let _epoch = res
        .state
        .inner
        .has_dynamic_import()
        .then(|| ScopedTimelineEpoch::pin(&dev.state.device_timeline));
    if res.state.inner.is_buffer() {
        let (offset, requested_size, stride, buf_fmt) = if desc.is_null() {
            (0u64, res.state.inner.desc.width, 0u32, None)
        } else {
            // SAFETY: Checked non-null.
            let d = unsafe { &*desc };
            let stride = d.structure_byte_stride;
            let typed_fmt = if stride == 0 && d.format != DXGI_FORMAT_UNKNOWN {
                dxgi_to_format(d.format)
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
            (
                d.first_element_or_mip.saturating_mul(elem_bytes),
                u64::from(d.num_elements_or_mips).saturating_mul(elem_bytes),
                stride,
                typed_fmt,
            )
        };
        let res_width = res.state.inner.desc.width;
        let resolve_len = if res_width > 0 {
            requested_size.min(res_width.saturating_sub(offset))
        } else {
            requested_size
        };
        if res_width > 0 && (offset >= res_width || resolve_len == 0) {
            let _ = write_shader_descriptor_with_buffer_meta(
                &dev.state,
                &resolved.entry,
                resolved.slot,
                Descriptor::Buffer(BufferView::raw(0, 0)),
                None,
            );
            return;
        }
        match res.state.inner.resolve_buffer_subrange(
            offset,
            resolve_len,
            "CreateShaderResourceView",
        ) {
            BufferSubrangeResolution::Ready(resolved_buf) => {
                let (bv, view_buf_id, slab_offset_base) = match resolve_buffer_view_base_and_avail(
                    &dev.state,
                    &res.state.inner,
                    resolved_buf,
                    offset,
                    requested_size,
                    "CreateShaderResourceView",
                ) {
                    ResolvedBufferBase::Ready {
                        buf_id,
                        base,
                        avail,
                        slab_offset_base,
                    } => (
                        build_clamped_buffer_view(base, avail, 0, requested_size, stride, buf_fmt),
                        buf_id,
                        slab_offset_base,
                    ),
                    ResolvedBufferBase::Null => (BufferView::raw(0, 0), None, 0),
                    ResolvedBufferBase::Unmapped => return,
                };
                let buf_meta = if bv.size > 0 {
                    let slab_offset = view_buf_id
                        .and_then(|id| dev.state.host.buffer_address(id).ok())
                        .filter(|&b| b != 0)
                        .and_then(|b| bv.address.checked_sub(b))
                        .unwrap_or(slab_offset_base);
                    let guest_va = if res.state.inner.gpu_address != 0 {
                        res.state.inner.gpu_address.saturating_add(offset)
                    } else {
                        0
                    };
                    Some(BufferViewMeta {
                        slab_id: view_buf_id,
                        slab_offset,
                        size: bv.size,
                        stride: bv.stride,
                        format: bv.format,
                        is_uav: false,
                        is_rtas: false,
                        guest_va,
                        guest_host_bda: bv.address,
                        currently_shadow: false,
                    })
                } else {
                    None
                };
                let _ = write_shader_descriptor_with_buffer_meta(
                    &dev.state,
                    &resolved.entry,
                    resolved.slot,
                    Descriptor::Buffer(bv),
                    buf_meta,
                );
            }
            BufferSubrangeResolution::Refused(_) | BufferSubrangeResolution::NotBuffer => {}
        }
        return;
    }
    {
        {
            let ResourceHandle::Texture { id, format } = res.state.inner.handle else {
                return;
            };
            let rd = res.state.inner.desc;
            let dual = res.state.inner.dual_depth_uav.as_ref();
            let tex_mips = u32::from(rd.mip_levels).max(1);
            let tex_layers = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                1
            } else {
                u32::from(rd.depth_or_array_size).max(1)
            };
            let should_trace =
                dual.is_some() || is_depth_or_typeless_texture(rd.format, rd.flags) || format.is_depth();
            let (view_fmt, view_dxgi_fmt, view_dim, view_dimension, base_mip, mip_count, base_layer, layer_count, sub_err) =
                if desc.is_null() {
                    let vdim = match rd.dimension {
                        D3D12_RESOURCE_DIMENSION_TEXTURE1D if tex_layers > 1 => {
                            TextureViewDimension::D1Array
                        }
                        D3D12_RESOURCE_DIMENSION_TEXTURE1D => TextureViewDimension::D1,
                        D3D12_RESOURCE_DIMENSION_TEXTURE3D => TextureViewDimension::D3,
                        _ if tex_layers > 1 => TextureViewDimension::D2Array,
                        _ => TextureViewDimension::D2,
                    };
                    (
                        format,
                        DXGI_FORMAT_UNKNOWN,
                        0,
                        vdim,
                        0,
                        tex_mips,
                        0,
                        if tex_layers > 1 { tex_layers } else { 1 },
                        None,
                    )
                } else {
                    // SAFETY: Checked non-null.
                    let d = unsafe { &*desc };
                    let fmt = if d.format == DXGI_FORMAT_UNKNOWN {
                        format
                    } else {
                        dxgi_to_format(d.format)
                            .or_else(|| depth_stencil_plane_srv_format(d.format, format))
                            .unwrap_or(format)
                    };
                    let is_ms = matches!(
                        d.view_dimension,
                        D3D12_SRV_DIMENSION_TEXTURE2DMS | D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY
                    );
                    let (base_mip, raw_mip_hi) = if is_ms {
                        (0u32, 0u32)
                    } else {
                        (
                            (d.first_element_or_mip & 0xFFFF_FFFF) as u32,
                            (d.first_element_or_mip >> 32) as u32,
                        )
                    };
                    let vdim = match (rd.dimension, d.view_dimension) {
                        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_SRV_DIMENSION_TEXTURE1D) => {
                            TextureViewDimension::D1
                        }
                        (
                            D3D12_RESOURCE_DIMENSION_TEXTURE1D,
                            D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
                        ) => TextureViewDimension::D1Array,
                        (
                            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            D3D12_SRV_DIMENSION_TEXTURE2DARRAY
                            | D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY,
                        ) => TextureViewDimension::D2Array,
                        (D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_SRV_DIMENSION_TEXTURE3D) => {
                            TextureViewDimension::D3
                        }
                        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURECUBE) => {
                            TextureViewDimension::Cube
                        }
                        (
                            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
                        ) => TextureViewDimension::CubeArray,
                        _ => TextureViewDimension::D2,
                    };
                    let remaining_mips = tex_mips.saturating_sub(base_mip);
                    let is_array_or_cube = matches!(
                        d.view_dimension,
                        D3D12_SRV_DIMENSION_TEXTURE1DARRAY
                            | D3D12_SRV_DIMENSION_TEXTURE2DARRAY
                            | D3D12_SRV_DIMENSION_TEXTURECUBE
                            | D3D12_SRV_DIMENSION_TEXTURECUBEARRAY
                    );
                    let mip_count = if is_ms {
                        1
                    } else if raw_mip_hi != 0 {
                        if raw_mip_hi == u32::MAX {
                            remaining_mips.max(1)
                        } else {
                            raw_mip_hi.min(remaining_mips.max(1))
                        }
                    } else if !is_array_or_cube && d.num_elements_or_mips != 0 {
                        if d.num_elements_or_mips == u32::MAX {
                            remaining_mips.max(1)
                        } else {
                            d.num_elements_or_mips.max(1)
                        }
                    } else {
                        1
                    };
                    let (base_layer, layer_count, err) = if base_mip >= tex_mips && is_array_or_cube {
                        (0, 0, Some("invalid_subresource"))
                    } else {
                        match d.view_dimension {
                            D3D12_SRV_DIMENSION_TEXTURE1DARRAY
                            | D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                                let first = d.num_elements_or_mips;
                                if first >= tex_layers {
                                    (first, 0, Some("invalid_subresource"))
                                } else {
                                    let rem = tex_layers - first;
                                    let raw = d.structure_byte_stride;
                                    let count = if raw == 0 || raw == u32::MAX {
                                        rem
                                    } else {
                                        raw.min(rem)
                                    };
                                    if count == 0 {
                                        (first, 0, Some("invalid_subresource"))
                                    } else {
                                        (first, count, None)
                                    }
                                }
                            }
                            D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY => {
                                let first = (d.first_element_or_mip & 0xFFFF_FFFF) as u32;
                                if first >= tex_layers {
                                    (first, 0, Some("invalid_subresource"))
                                } else {
                                    let rem = tex_layers - first;
                                    let raw = (d.first_element_or_mip >> 32) as u32;
                                    let count = if raw == 0 || raw == u32::MAX {
                                        rem
                                    } else {
                                        raw.min(rem)
                                    };
                                    if count == 0 {
                                        (first, 0, Some("invalid_subresource"))
                                    } else {
                                        (first, count, None)
                                    }
                                }
                            }
                            D3D12_SRV_DIMENSION_TEXTURECUBE => {
                                if tex_layers < 6 || rd.width != u64::from(rd.height) {
                                    (0, 6, Some("invalid_subresource"))
                                } else {
                                    (0, 6, None)
                                }
                            }
                            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                                let first = d.num_elements_or_mips;
                                let rem = tex_layers.saturating_sub(first);
                                if first % 6 != 0
                                    || first >= tex_layers
                                    || rd.width != u64::from(rd.height)
                                    || rem < 6
                                {
                                    (first, 0, Some("invalid_subresource"))
                                } else {
                                    let raw_cubes = d.structure_byte_stride;
                                    let count = if raw_cubes == 0 || raw_cubes == u32::MAX {
                                        Some((rem / 6) * 6)
                                    } else {
                                        raw_cubes.checked_mul(6).filter(|&n| n > 0 && n <= rem)
                                    };
                                    match count {
                                        Some(c) => (first, c, None),
                                        None => (first, 0, Some("invalid_subresource")),
                                    }
                                }
                            }
                            _ => (0, 1, None),
                        }
                    };
                    (
                        fmt,
                        d.format,
                        d.view_dimension,
                        vdim,
                        base_mip,
                        mip_count,
                        base_layer,
                        layer_count,
                        err,
                    )
                };
            let (target_id, target_fmt, backing, route_err) = if let Some(dual) = dual {
                if view_dxgi_fmt == DXGI_FORMAT_UNKNOWN || view_fmt == dual.depth_format {
                    (dual.depth_id, dual.depth_format, Some("depth"), None)
                } else {
                    let storage_fmt = DualDepthUavState::resolve_storage_view_format(
                        dual.guest_dxgi_format,
                        dual.depth_format,
                        view_dxgi_fmt,
                        view_fmt,
                    );
                    if DualDepthUavState::compatible_storage_format(dual.depth_format, storage_fmt)
                    {
                        match dual.ensure_storage(&*dev.state.host, storage_fmt) {
                            Ok((sid, _)) => (sid, storage_fmt, Some("storage"), None),
                            Err(e) => (dual.depth_id, storage_fmt, Some("storage"), Some(e)),
                        }
                    } else {
                        (
                            dual.depth_id,
                            storage_fmt,
                            None,
                            Some("incompatible_view_format"),
                        )
                    }
                }
            } else {
                (id, resolve_non_dual_depth_srv_format(format, view_fmt), None, None)
            };
            let status = if let Some(err) = sub_err.or(route_err) {
                err
            } else {
                let view_desc = TextureViewDesc {
                    texture: target_id,
                    dimension: view_dimension,
                    format: target_fmt,
                    aspect: srv_aspect_for_format(view_dxgi_fmt, target_fmt),
                    base_mip,
                    mip_count,
                    base_layer,
                    layer_count,
                };
                match acquire_resource_child_view(&dev.state, &view_desc, false, false) {
                    Ok((view_id, tracked)) => {
                        if !write_shader_descriptor(
                            &dev.state,
                            &resolved.entry,
                            resolved.slot,
                            Descriptor::Texture(view_id),
                        ) {
                            if !tracked {
                                dev.state.host.destroy_texture_view(view_id);
                            }
                            "host_write_failed"
                        } else {
                            crate::frame_inspect::register_shader_view_if_enabled(
                                &dev.state.host,
                                view_id,
                                target_id,
                                rd.width,
                                rd.height,
                                target_fmt,
                                base_mip,
                                base_layer,
                                false,
                            );
                            if let Some(dual) = dual {
                                if backing == Some("depth") {
                                    dual.has_depth_srv.store(true, Ordering::Release);
                                } else if backing == Some("storage")
                                    && let Some(aspect) = DualDepthUavState::storage_sync_aspect(
                                        dual.depth_format,
                                        target_fmt,
                                    )
                                {
                                    dual.mark_storage_srv_for_aspect(aspect);
                                }
                            }
                            "ok"
                        }
                    }
                    Err(err) => classify_host_pipeline_error(&err),
                }
            };
            if should_trace {
                trace_depth_uav_view(&DepthUavViewDiag {
                    slot: 18,
                    method: "CreateShaderResourceView",
                    res_dxgi_fmt: rd.format,
                    res_flags: rd.flags,
                    res_width: rd.width,
                    res_height: rd.height,
                    res_depth_or_array: rd.depth_or_array_size,
                    res_mips: rd.mip_levels,
                    view_dim,
                    view_dxgi_fmt,
                    resolved_fmt: format_name(target_fmt),
                    base_mip,
                    mip_count,
                    base_layer,
                    layer_count,
                    status,
                    backing,
                });
            }
        }
    }
}
}

nyxia_guest_fn! {
pub(in crate::device) unsafe extern "win64" fn dev_create_unordered_access_view(
    this: *mut c_void,
    resource: *mut c_void,
    _counter_resource: *mut c_void,
    desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    trace_device_slot(19, "CreateUnorderedAccessView", this);
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    else {
        return;
    };
    if resource.is_null() {
        let _ = write_shader_descriptor(
            &dev.state,
            &resolved.entry,
            resolved.slot,
            Descriptor::Buffer(BufferView::raw(0, 0)),
        );
        return;
    }
    // SAFETY: Valid `ID3D12Resource`.
    let Some(res) = (unsafe { ID3D12Resource::from_raw(resource) }) else {
        return;
    };
    let _epoch = res
        .state
        .inner
        .has_dynamic_import()
        .then(|| ScopedTimelineEpoch::pin(&dev.state.device_timeline));
    if res.state.inner.is_buffer() {
        let (offset, requested_size, stride, buf_fmt) = if desc.is_null() {
            (0u64, res.state.inner.desc.width, 0u32, None)
        } else {
            // SAFETY: Checked non-null.
            let d = unsafe { &*desc };
            let stride = d.structure_byte_stride;
            let typed_fmt = if stride == 0 && d.format != DXGI_FORMAT_UNKNOWN {
                dxgi_to_format(d.format)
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
            (
                d.first_element_or_mip.saturating_mul(elem_bytes),
                u64::from(d.num_elements_or_plane).saturating_mul(elem_bytes),
                stride,
                typed_fmt,
            )
        };
        let res_width = res.state.inner.desc.width;
        let resolve_len = if res_width > 0 {
            requested_size.min(res_width.saturating_sub(offset))
        } else {
            requested_size
        };
        if res_width > 0 && (offset >= res_width || resolve_len == 0) {
            let _ = write_shader_descriptor_with_buffer_meta(
                &dev.state,
                &resolved.entry,
                resolved.slot,
                Descriptor::Buffer(BufferView::raw(0, 0)),
                None,
            );
            return;
        }
        match res.state.inner.resolve_buffer_subrange(
            offset,
            resolve_len,
            "CreateUnorderedAccessView",
        ) {
            BufferSubrangeResolution::Ready(resolved_buf) => {
                let (bv, view_buf_id, slab_offset_base) = match resolve_buffer_view_base_and_avail(
                    &dev.state,
                    &res.state.inner,
                    resolved_buf,
                    offset,
                    requested_size,
                    "CreateUnorderedAccessView",
                ) {
                    ResolvedBufferBase::Ready {
                        buf_id,
                        base,
                        avail,
                        slab_offset_base,
                    } => (
                        build_clamped_buffer_view(base, avail, 0, requested_size, stride, buf_fmt),
                        buf_id,
                        slab_offset_base,
                    ),
                    ResolvedBufferBase::Null => (BufferView::raw(0, 0), None, 0),
                    ResolvedBufferBase::Unmapped => return,
                };
                let buf_meta = if bv.size > 0 {
                    let slab_offset = view_buf_id
                        .and_then(|id| dev.state.host.buffer_address(id).ok())
                        .filter(|&b| b != 0)
                        .and_then(|b| bv.address.checked_sub(b))
                        .unwrap_or(slab_offset_base);
                    let guest_va = if res.state.inner.gpu_address != 0 {
                        res.state.inner.gpu_address.saturating_add(offset)
                    } else {
                        0
                    };
                    Some(BufferViewMeta {
                        slab_id: view_buf_id,
                        slab_offset,
                        size: bv.size,
                        stride: bv.stride,
                        format: bv.format,
                        is_uav: true,
                        is_rtas: false,
                        guest_va,
                        guest_host_bda: bv.address,
                        currently_shadow: false,
                    })
                } else {
                    None
                };
                let _ = write_shader_descriptor_with_buffer_meta(
                    &dev.state,
                    &resolved.entry,
                    resolved.slot,
                    Descriptor::Buffer(bv),
                    buf_meta,
                );
            }
            BufferSubrangeResolution::Refused(_) | BufferSubrangeResolution::NotBuffer => {}
        }
        return;
    }
    {
        {
            let ResourceHandle::Texture { id, format } = res.state.inner.handle else {
                return;
            };
            let rd = res.state.inner.desc;
            let res_dim = rd.dimension;
            let tex_layers = if res_dim == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                1
            } else {
                u32::from(rd.depth_or_array_size).max(1)
            };
            let (
                view_fmt,
                view_dxgi_fmt,
                view_dim,
                view_dimension,
                base_mip,
                base_layer,
                layer_count,
                uav_sub,
                sub_err,
            ) = if desc.is_null() {
                match res_dim {
                    D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
                        let vdim = if tex_layers > 1 {
                            TextureViewDimension::D1Array
                        } else {
                            TextureViewDimension::D1
                        };
                        let sub = UavTextureSubresource {
                            base_mip: 0,
                            base_layer: 0,
                            layer_count: tex_layers,
                        };
                        (
                            format,
                            DXGI_FORMAT_UNKNOWN,
                            0,
                            vdim,
                            0,
                            0,
                            tex_layers,
                            Some(sub),
                            None,
                        )
                    }
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
                        let vdim = if tex_layers > 1 {
                            TextureViewDimension::D2Array
                        } else {
                            TextureViewDimension::D2
                        };
                        let sub = UavTextureSubresource {
                            base_mip: 0,
                            base_layer: 0,
                            layer_count: tex_layers,
                        };
                        (
                            format,
                            DXGI_FORMAT_UNKNOWN,
                            0,
                            vdim,
                            0,
                            0,
                            tex_layers,
                            Some(sub),
                            None,
                        )
                    }
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
                        let sub = UavTextureSubresource {
                            base_mip: 0,
                            base_layer: 0,
                            layer_count: 1,
                        };
                        (
                            format,
                            DXGI_FORMAT_UNKNOWN,
                            0,
                            TextureViewDimension::D3,
                            0,
                            0,
                            1,
                            Some(sub),
                            None,
                        )
                    }
                    _ => (
                        format,
                        DXGI_FORMAT_UNKNOWN,
                        0,
                        TextureViewDimension::D2,
                        0,
                        0,
                        0,
                        None,
                        Some("unsupported_dimension"),
                    ),
                }
            } else {
                // SAFETY: Checked non-null.
                let d = unsafe { &*desc };
                let fmt = if d.format == DXGI_FORMAT_UNKNOWN {
                    format
                } else {
                    dxgi_to_format(d.format).unwrap_or(format)
                };
                let raw_mip = (d.first_element_or_mip & 0xFFFF_FFFF) as u32;
                let Some(vdim) = resolve_uav_texture_view_dimension(res_dim, d.view_dimension)
                else {
                    let dual = res.state.inner.dual_depth_uav.as_ref();
                    if dual.is_some()
                        || is_depth_or_typeless_texture(rd.format, rd.flags)
                        || format.is_depth()
                    {
                        trace_depth_uav_view(&DepthUavViewDiag {
                            slot: 19,
                            method: "CreateUnorderedAccessView",
                            res_dxgi_fmt: rd.format,
                            res_flags: rd.flags,
                            res_width: rd.width,
                            res_height: rd.height,
                            res_depth_or_array: rd.depth_or_array_size,
                            res_mips: rd.mip_levels,
                            view_dim: d.view_dimension,
                            view_dxgi_fmt: d.format,
                            resolved_fmt: format_name(fmt),
                            base_mip: raw_mip,
                            mip_count: 1,
                            base_layer: 0,
                            layer_count: 0,
                            status: "unsupported_dimension",
                            backing: dual.map(|_| "storage"),
                        });
                    }
                    return;
                };
                match resolve_uav_texture_subresource(
                    res_dim,
                    vdim,
                    rd.depth_or_array_size,
                    rd.mip_levels,
                    d.first_element_or_mip,
                    d.num_elements_or_plane,
                ) {
                    Ok(resolved_sub) => (
                        fmt,
                        d.format,
                        d.view_dimension,
                        vdim,
                        resolved_sub.mip_slice,
                        resolved_sub.base_layer,
                        resolved_sub.layer_count,
                        resolved_sub.uav_sub,
                        None,
                    ),
                    Err(err) => (
                        fmt,
                        d.format,
                        d.view_dimension,
                        vdim,
                        raw_mip,
                        0,
                        0,
                        None,
                        Some(err),
                    ),
                }
            };
            let dual = res.state.inner.dual_depth_uav.as_ref();
            let should_trace =
                dual.is_some() || is_depth_or_typeless_texture(rd.format, rd.flags) || format.is_depth();
            let (target_id, target_fmt, backing, route_err) = if let Some(err) = sub_err {
                (id, view_fmt, dual.map(|_| "storage"), Some(err))
            } else if let Some(dual) = dual {
                match resolve_dual_uav_storage_format(dual, view_dxgi_fmt) {
                    Err(e) => (dual.depth_id, view_fmt, Some("storage"), Some(e)),
                    Ok(rf) => match dual.ensure_storage(&*dev.state.host, rf) {
                        Ok((sid, _)) => (sid, rf, Some("storage"), None),
                        Err(e) => (dual.depth_id, rf, Some("storage"), Some(e)),
                    },
                }
            } else {
                (id, view_fmt, None, None)
            };
            let status = if let Some(err) = route_err {
                err
            } else {
                let mut view_desc =
                    TextureViewDesc::level_zero(target_id, target_fmt).with_mips(base_mip, 1);
                view_desc.dimension = view_dimension;
                view_desc.base_layer = base_layer;
                view_desc.layer_count = layer_count;
                match acquire_resource_child_view(&dev.state, &view_desc, true, false) {
                    Ok((view_id, tracked)) => {
                        if write_shader_descriptor_with_uav_subresource(
                            &dev.state,
                            &resolved.entry,
                            resolved.slot,
                            Descriptor::StorageTexture(view_id),
                            uav_sub,
                        ) {
                            crate::frame_inspect::register_shader_view_if_enabled(
                                &dev.state.host,
                                view_id,
                                target_id,
                                rd.width,
                                rd.height,
                                target_fmt,
                                base_mip,
                                base_layer,
                                true,
                            );
                            if let Some(dual) = dual
                                && let Some(aspect) = DualDepthUavState::storage_sync_aspect(
                                    dual.depth_format,
                                    target_fmt,
                                )
                            {
                                dual.register_uav_view_aspect(view_id, aspect);
                            }
                            "ok"
                        } else {
                            if !tracked {
                                dev.state.host.destroy_texture_view(view_id);
                            }
                            "host_write_failed"
                        }
                    }
                    Err(err) => classify_host_pipeline_error(&err),
                }
            };
            if should_trace {
                trace_depth_uav_view(&DepthUavViewDiag {
                    slot: 19,
                    method: "CreateUnorderedAccessView",
                    res_dxgi_fmt: rd.format,
                    res_flags: rd.flags,
                    res_width: rd.width,
                    res_height: rd.height,
                    res_depth_or_array: rd.depth_or_array_size,
                    res_mips: rd.mip_levels,
                    view_dim,
                    view_dxgi_fmt,
                    resolved_fmt: format_name(target_fmt),
                    base_mip,
                    mip_count: 1,
                    base_layer,
                    layer_count,
                    status,
                    backing,
                });
            }
        }
    }
}
}

nyxia_guest_fn! {
pub(in crate::device) unsafe extern "win64" fn dev_create_render_target_view(
    this: *mut c_void,
    resource: *mut c_void,
    desc: *const D3D12_RENDER_TARGET_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    trace_device_slot(20, "CreateRenderTargetView", this);
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace_rtv_dsv_create("RTV", "null_dev", "none", "none", 0, 0);
        return;
    };
    if resource.is_null() {
        if desc.is_null() {
            trace_rtv_dsv_create("RTV", "null_res", "none", "none", 0, 0);
            return;
        }
        let Some(resolved) =
            resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_RTV)
        else {
            trace_rtv_dsv_create("RTV", "bad_dest", "null", "none", 0, 0);
            return;
        };
        let old_view = {
            let mut slots = resolved
                .entry
                .slots
                .write()
                .unwrap_or_else(|p| p.into_inner());
            let Some(target) = slots.get_mut(resolved.slot as usize) else {
                trace_rtv_dsv_create("RTV", "slot_oob", "null", "none", 0, 0);
                return;
            };
            let old = match *target {
                CpuDescriptorSlot::Rtv { view, .. } => Some(view),
                _ => None,
            };
            *target = CpuDescriptorSlot::NullRtv;
            old
        };
        if let Some(old) = old_view {
            dev.state.deferred_view_reaper.retire(old);
        }
        // SAFETY: Checked non-null above.
        let d = unsafe { std::ptr::read_unaligned(desc) };
        trace_rtv_dsv_create("RTV", "null_desc", "null", "none", d.view_dimension, d.mip_slice);
        return;
    }
    // SAFETY: Valid `ID3D12Resource`.
    let Some(res) = (unsafe { ID3D12Resource::from_raw(resource) }) else {
        trace_rtv_dsv_create("RTV", "null_res", "none", "none", 0, 0);
        return;
    };
    let ResourceHandle::Texture { id, format } = res.state.inner.handle else {
        trace_rtv_dsv_create("RTV", "not_texture", "none", "none", 0, 0);
        return;
    };
    let tex_fmt = format_name(format);
    let Some(resolved) = resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_RTV)
    else {
        trace_rtv_dsv_create("RTV", "bad_dest", tex_fmt, "none", 0, 0);
        return;
    };
    let (view_fmt, dim, base_mip) = if desc.is_null() {
        (format, 0, 0)
    } else {
        // SAFETY: Checked non-null.
        let d = unsafe { &*desc };
        let fmt = if d.format == DXGI_FORMAT_UNKNOWN {
            format
        } else {
            dxgi_to_format(d.format).unwrap_or(format)
        };
        (fmt, d.view_dimension, d.mip_slice)
    };
    let view_fmt_name = format_name(view_fmt);
    let view_id = match dev
        .state
        .host
        .create_texture_view(&TextureViewDesc::level_zero(id, view_fmt).with_mips(base_mip, 1))
    {
        Ok(view_id) => view_id,
        Err(err) => {
            trace_rtv_dsv_create(
                "RTV",
                classify_host_pipeline_error(&err),
                tex_fmt,
                view_fmt_name,
                dim,
                base_mip,
            );
            return;
        }
    };
    let old_view = {
        let mut slots = resolved
            .entry
            .slots
            .write()
            .unwrap_or_else(|p| p.into_inner());
        let Some(target) = slots.get_mut(resolved.slot as usize) else {
            drop(slots);
            dev.state.host.destroy_texture_view(view_id);
            trace_rtv_dsv_create("RTV", "slot_oob", tex_fmt, view_fmt_name, dim, base_mip);
            return;
        };
        let old = match *target {
            CpuDescriptorSlot::Rtv { view, .. } => Some(view),
            _ => None,
        };
        *target = CpuDescriptorSlot::Rtv {
            view: view_id,
            texture: id,
            format: view_fmt,
            width: res.state.inner.desc.width as u32,
            height: res.state.inner.desc.height,
            mip: base_mip,
        };
        old
    };
    if let Some(old) = old_view
        && old != view_id
    {
        dev.state.deferred_view_reaper.retire(old);
    }
    crate::resource::register_trace_rtv_resource(&dev.state.host, id, &res.state.inner);
    crate::frame_inspect::register_texture_view_if_enabled(
        &dev.state.host,
        view_id,
        id,
        &res.state.inner,
        view_fmt,
        base_mip,
        0,
        false,
    );
    trace_rtv_dsv_create("RTV", "ok", tex_fmt, view_fmt_name, dim, base_mip);
}
}

nyxia_guest_fn! {
pub(in crate::device) unsafe extern "win64" fn dev_create_depth_stencil_view(
    this: *mut c_void,
    resource: *mut c_void,
    desc: *const D3D12_DEPTH_STENCIL_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    trace_device_slot(21, "CreateDepthStencilView", this);
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace_rtv_dsv_create("DSV", "null_dev", "none", "none", 0, 0);
        return;
    };
    if resource.is_null() {
        if desc.is_null() {
            trace_rtv_dsv_create("DSV", "null_res", "none", "none", 0, 0);
            return;
        }
        let Some(resolved) =
            resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_DSV)
        else {
            trace_rtv_dsv_create("DSV", "bad_dest", "null", "none", 0, 0);
            return;
        };
        let old_view = {
            let mut slots = resolved
                .entry
                .slots
                .write()
                .unwrap_or_else(|p| p.into_inner());
            let Some(target) = slots.get_mut(resolved.slot as usize) else {
                trace_rtv_dsv_create("DSV", "slot_oob", "null", "none", 0, 0);
                return;
            };
            let old = match *target {
                CpuDescriptorSlot::Dsv { view, .. } => Some(view),
                _ => None,
            };
            *target = CpuDescriptorSlot::NullDsv;
            old
        };
        if let Some(old) = old_view {
            dev.state.deferred_view_reaper.retire(old);
        }
        // SAFETY: Checked non-null above.
        let d = unsafe { std::ptr::read_unaligned(desc) };
        trace_rtv_dsv_create("DSV", "null_desc", "null", "none", d.view_dimension, d.mip_slice);
        return;
    }
    // SAFETY: Valid `ID3D12Resource`.
    let Some(res) = (unsafe { ID3D12Resource::from_raw(resource) }) else {
        trace_rtv_dsv_create("DSV", "null_res", "none", "none", 0, 0);
        return;
    };
    let ResourceHandle::Texture { id, format } = res.state.inner.handle else {
        trace_rtv_dsv_create("DSV", "not_texture", "none", "none", 0, 0);
        return;
    };
    let rd = res.state.inner.desc;
    let dual = res.state.inner.dual_depth_uav.as_ref();
    let backing = dual.map(|_| "depth");
    let should_trace =
        dual.is_some() || is_depth_or_typeless_texture(rd.format, rd.flags) || format.is_depth();
    let tex_fmt = format_name(format);
    let Some(resolved) = resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_DSV)
    else {
        trace_rtv_dsv_create("DSV", "bad_dest", tex_fmt, "none", 0, 0);
        if should_trace {
            trace_depth_uav_view(&DepthUavViewDiag {
                slot: 21,
                method: "CreateDepthStencilView",
                res_dxgi_fmt: rd.format,
                res_flags: rd.flags,
                res_width: rd.width,
                res_height: rd.height,
                res_depth_or_array: rd.depth_or_array_size,
                res_mips: rd.mip_levels,
                view_dim: 0,
                view_dxgi_fmt: DXGI_FORMAT_UNKNOWN,
                resolved_fmt: "none",
                base_mip: 0,
                mip_count: 1,
                base_layer: 0,
                layer_count: 1,
                status: "bad_dest",
                backing,
            });
        }
        return;
    };
    let tex_mips = u32::from(rd.mip_levels).max(1);
    let tex_layers = u32::from(rd.depth_or_array_size).max(1);
    let (view_fmt, view_dxgi_fmt, dim, view_dimension, base_mip, base_layer, layer_count, sub_err) =
        if desc.is_null() {
            let vdim = match rd.dimension {
                D3D12_RESOURCE_DIMENSION_TEXTURE1D if tex_layers > 1 => {
                    TextureViewDimension::D1Array
                }
                D3D12_RESOURCE_DIMENSION_TEXTURE1D => TextureViewDimension::D1,
                _ if tex_layers > 1 => TextureViewDimension::D2Array,
                _ => TextureViewDimension::D2,
            };
            (
                format,
                DXGI_FORMAT_UNKNOWN,
                D3D12_DSV_DIMENSION_UNKNOWN,
                vdim,
                0,
                0,
                tex_layers,
                None,
            )
        } else {
            // SAFETY: Checked non-null.
            let d = unsafe { &*desc };
            let fmt = if d.format == DXGI_FORMAT_UNKNOWN {
                format
            } else {
                dxgi_to_format(d.format).unwrap_or(format)
            };
            match d.view_dimension {
                D3D12_DSV_DIMENSION_TEXTURE1D => (
                    fmt,
                    d.format,
                    d.view_dimension,
                    TextureViewDimension::D1,
                    d.mip_slice,
                    0,
                    1,
                    (d.mip_slice >= tex_mips).then_some("invalid_subresource"),
                ),
                D3D12_DSV_DIMENSION_TEXTURE1DARRAY => {
                    let first = d.first_array_slice;
                    let rem = tex_layers.saturating_sub(first);
                    let count = if d.array_size == 0 || d.array_size == u32::MAX {
                        rem
                    } else {
                        d.array_size.min(rem)
                    };
                    let err = (d.mip_slice >= tex_mips || first >= tex_layers || count == 0)
                        .then_some("invalid_subresource");
                    (
                        fmt,
                        d.format,
                        d.view_dimension,
                        TextureViewDimension::D1Array,
                        d.mip_slice,
                        first,
                        count,
                        err,
                    )
                }
                D3D12_DSV_DIMENSION_TEXTURE2DARRAY => {
                    let first = d.first_array_slice;
                    let rem = tex_layers.saturating_sub(first);
                    let count = if d.array_size == 0 || d.array_size == u32::MAX {
                        rem
                    } else {
                        d.array_size.min(rem)
                    };
                    let err = (d.mip_slice >= tex_mips || first >= tex_layers || count == 0)
                        .then_some("invalid_subresource");
                    (
                        fmt,
                        d.format,
                        d.view_dimension,
                        TextureViewDimension::D2Array,
                        d.mip_slice,
                        first,
                        count,
                        err,
                    )
                }
                D3D12_DSV_DIMENSION_TEXTURE2DMS => (
                    fmt,
                    d.format,
                    d.view_dimension,
                    TextureViewDimension::D2,
                    0,
                    0,
                    1,
                    None,
                ),
                D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY => {
                    // Win32 `D3D12_TEX2DMS_ARRAY_DSV` starts at `+0x0C` with `FirstArraySlice`,
                    // followed by `ArraySize` at `+0x10`.
                    let first = d.mip_slice;
                    let raw_size = d.first_array_slice;
                    let rem = tex_layers.saturating_sub(first);
                    let count = if raw_size == 0 || raw_size == u32::MAX {
                        rem
                    } else {
                        raw_size.min(rem)
                    };
                    let err =
                        (first >= tex_layers || count == 0).then_some("invalid_subresource");
                    (
                        fmt,
                        d.format,
                        d.view_dimension,
                        TextureViewDimension::D2Array,
                        0,
                        first,
                        count,
                        err,
                    )
                }
                D3D12_DSV_DIMENSION_UNKNOWN | D3D12_DSV_DIMENSION_TEXTURE2D | _ => (
                    fmt,
                    d.format,
                    d.view_dimension,
                    TextureViewDimension::D2,
                    d.mip_slice,
                    0,
                    1,
                    (d.mip_slice >= tex_mips).then_some("invalid_subresource"),
                ),
            }
        };
    let view_fmt_name = format_name(view_fmt);
    let dual_err = dual.and_then(|d| {
        if view_fmt != d.depth_format {
            Some("incompatible_depth_format")
        } else {
            None
        }
    });
    if let Some(status) = sub_err.or(dual_err) {
        trace_rtv_dsv_create("DSV", status, tex_fmt, view_fmt_name, dim, base_mip);
        if should_trace {
            trace_depth_uav_view(&DepthUavViewDiag {
                slot: 21,
                method: "CreateDepthStencilView",
                res_dxgi_fmt: rd.format,
                res_flags: rd.flags,
                res_width: rd.width,
                res_height: rd.height,
                res_depth_or_array: rd.depth_or_array_size,
                res_mips: rd.mip_levels,
                view_dim: dim,
                view_dxgi_fmt,
                resolved_fmt: view_fmt_name,
                base_mip,
                mip_count: 1,
                base_layer,
                layer_count,
                status,
                backing,
            });
        }
        return;
    }
    let target_id = dual.map_or(id, |d| d.depth_id);
    let view_desc = TextureViewDesc {
        texture: target_id,
        dimension: view_dimension,
        format: view_fmt,
        aspect: view_fmt.aspect(),
        base_mip,
        mip_count: 1,
        base_layer,
        layer_count,
    };
    let view_id = match dev.state.host.create_texture_view(&view_desc) {
        Ok(view_id) => view_id,
        Err(err) => {
            let status = classify_host_pipeline_error(&err);
            trace_rtv_dsv_create("DSV", status, tex_fmt, view_fmt_name, dim, base_mip);
            if should_trace {
                trace_depth_uav_view(&DepthUavViewDiag {
                    slot: 21,
                    method: "CreateDepthStencilView",
                    res_dxgi_fmt: rd.format,
                    res_flags: rd.flags,
                    res_width: rd.width,
                    res_height: rd.height,
                    res_depth_or_array: rd.depth_or_array_size,
                    res_mips: rd.mip_levels,
                    view_dim: dim,
                    view_dxgi_fmt,
                    resolved_fmt: view_fmt_name,
                    base_mip,
                    mip_count: 1,
                    base_layer,
                    layer_count,
                    status,
                    backing,
                });
            }
            return;
        }
    };
    let old_view = {
        let mut slots = resolved
            .entry
            .slots
            .write()
            .unwrap_or_else(|p| p.into_inner());
        let Some(target) = slots.get_mut(resolved.slot as usize) else {
            drop(slots);
            dev.state.host.destroy_texture_view(view_id);
            trace_rtv_dsv_create("DSV", "slot_oob", tex_fmt, view_fmt_name, dim, base_mip);
            if should_trace {
                trace_depth_uav_view(&DepthUavViewDiag {
                    slot: 21,
                    method: "CreateDepthStencilView",
                    res_dxgi_fmt: rd.format,
                    res_flags: rd.flags,
                    res_width: rd.width,
                    res_height: rd.height,
                    res_depth_or_array: rd.depth_or_array_size,
                    res_mips: rd.mip_levels,
                    view_dim: dim,
                    view_dxgi_fmt,
                    resolved_fmt: view_fmt_name,
                    base_mip,
                    mip_count: 1,
                    base_layer,
                    layer_count,
                    status: "slot_oob",
                    backing,
                });
            }
            return;
        };
        let old = match *target {
            CpuDescriptorSlot::Dsv { view, .. } => Some(view),
            _ => None,
        };
        *target = CpuDescriptorSlot::Dsv {
            view: view_id,
            texture: target_id,
            format: view_fmt,
            mip: base_mip,
            base_layer,
            layer_count,
            res_dxgi_fmt: rd.format,
            res_flags: rd.flags,
        };
        old
    };
    if let Some(old) = old_view
        && old != view_id
    {
        dev.state.deferred_view_reaper.retire(old);
    }
    crate::frame_inspect::register_texture_view_if_enabled(
        &dev.state.host,
        view_id,
        target_id,
        &res.state.inner,
        view_fmt,
        base_mip,
        base_layer,
        true,
    );
    trace_rtv_dsv_create("DSV", "ok", tex_fmt, view_fmt_name, dim, base_mip);
    if should_trace {
        trace_depth_uav_view(&DepthUavViewDiag {
            slot: 21,
            method: "CreateDepthStencilView",
            res_dxgi_fmt: rd.format,
            res_flags: rd.flags,
            res_width: rd.width,
            res_height: rd.height,
            res_depth_or_array: rd.depth_or_array_size,
            res_mips: rd.mip_levels,
            view_dim: dim,
            view_dxgi_fmt,
            resolved_fmt: view_fmt_name,
            base_mip,
            mip_count: 1,
            base_layer,
            layer_count,
            status: "ok",
            backing,
        });
    }
}
}
