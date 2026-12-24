//! Descriptor heaps, CBV/SRV/UAV/RTV/DSV/sampler views, and descriptor copying.

use crate::com::{E_FAIL, E_INVALIDARG, E_OUTOFMEMORY, GUID, HRESULT, S_FALSE, S_OK};
use crate::heap::{
    CpuDescriptorSlot, DESCRIPTOR_HANDLE_INCREMENT, DeferredTextureViewReaper, DescriptorRegistry,
    HeapCpuBacking, HeapEntry, MAX_DESCRIPTOR_HEAP_DESCRIPTORS, OwnedHeapBacking,
    RegistryInsertError, ResolvedCpuDescriptor, UavTextureSubresource,
    new_descriptor_heap_with_last_synced, try_alloc_descriptor_heap_backing_or_release,
    try_alloc_descriptor_heap_last_synced, try_alloc_descriptor_heap_mirror,
    try_alloc_descriptor_heap_storage,
};
use crate::placement::{
    DescriptorPlacementExtension, classify_placement_extension, read_placement_extension,
    validate_placement_range,
};
use crate::resource::{DualDepthUavState, ID3D12Resource, ResourceHandle};
use crate::trace::{
    DepthUavViewDiag, classify_host_pipeline_error, is_depth_or_typeless_texture,
    trace_create_descriptor_heap, trace_create_sampler2, trace_depth_uav_view, trace_device_slot,
    trace_rtv_dsv_create, trace_va_translate_miss_with_span, trace_xbox_copy_desc_sv,
};
use crate::types::{
    D3D12_CONSTANT_BUFFER_VIEW_DESC, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DEPTH_STENCIL_VIEW_DESC,
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_DSV_DIMENSION_TEXTURE1D,
    D3D12_DSV_DIMENSION_TEXTURE1DARRAY, D3D12_DSV_DIMENSION_TEXTURE2D,
    D3D12_DSV_DIMENSION_TEXTURE2DARRAY, D3D12_DSV_DIMENSION_TEXTURE2DMS,
    D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY, D3D12_DSV_DIMENSION_UNKNOWN,
    D3D12_RENDER_TARGET_VIEW_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_SAMPLER_DESC,
    D3D12_SAMPLER_DESC2, D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SRV_DIMENSION_TEXTURE1D,
    D3D12_SRV_DIMENSION_TEXTURE2DARRAY, D3D12_SRV_DIMENSION_TEXTURE3D,
    D3D12_SRV_DIMENSION_TEXTURECUBE, D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
    D3D12_UAV_DIMENSION_TEXTURE1D, D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
    D3D12_UAV_DIMENSION_TEXTURE2D, D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
    D3D12_UAV_DIMENSION_TEXTURE3D, D3D12_UNORDERED_ACCESS_VIEW_DESC, DXGI_FORMAT,
    DXGI_FORMAT_R16_UNORM_X8_TYPELESS, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_X16_TYPELESS_G8_UINT,
    d3d12_sampler_desc2_to_gantry, d3d12_sampler_to_gantry, dxgi_to_format,
};
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
    SamplerBorder, SamplerReduction,
};
use gantry_host_api::resource::{Format, TextureAspect, TextureViewDesc, TextureViewDimension};
use gantry_host_api::{DescriptorHeapId, GpuError, HostGpu, TextureViewId};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::{
    DEVICE_NODE_COUNT, DeviceOrigin, DeviceState, ID3D12Device, is_active_device,
    return_com_interface,
};

const DESCRIPTOR_HEAP_BACKING_NONE: &str = "none";

const DESCRIPTOR_HEAP_BACKING_CBV_SRV_UAV: &str = "host-cbv-srv-uav";

const DESCRIPTOR_HEAP_BACKING_SAMPLER: &str = "host-sampler";

const DESCRIPTOR_HEAP_BACKING_CPU_ONLY: &str = "cpu-only";

const DESCRIPTOR_HEAP_BACKING_PLACED_CBV_SRV_UAV: &str = "placed-cbv-srv-uav";

const DESCRIPTOR_HEAP_BACKING_PLACED_SAMPLER: &str = "placed-sampler";

const DESCRIPTOR_HEAP_BACKING_PLACED_CPU_ONLY: &str = "placed-cpu-only";

pub(super) fn is_valid_node_mask(node_mask: u32, node_count: u32) -> bool {
    if node_mask == 0 {
        return true;
    }
    if node_mask.count_ones() != 1 {
        return false;
    }
    if node_count >= 32 {
        return true;
    }
    let valid_bits = (1u32 << node_count) - 1;
    node_mask & !valid_bits == 0
}

pub(super) fn validate_descriptor_heap_desc(desc: &D3D12_DESCRIPTOR_HEAP_DESC) -> HRESULT {
    if desc.num_descriptors == 0 {
        return E_INVALIDARG;
    }
    if desc.num_descriptors > MAX_DESCRIPTOR_HEAP_DESCRIPTORS {
        return E_OUTOFMEMORY;
    }
    if desc.flags & !D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE != 0 {
        return E_INVALIDARG;
    }
    if !is_valid_node_mask(desc.node_mask, DEVICE_NODE_COUNT) {
        return E_INVALIDARG;
    }
    match desc.ty {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV | D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => S_OK,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV | D3D12_DESCRIPTOR_HEAP_TYPE_DSV => {
            if desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE != 0 {
                E_INVALIDARG
            } else {
                S_OK
            }
        }
        _ => E_INVALIDARG,
    }
}

fn map_descriptor_heap_host_error(error: GpuError) -> HRESULT {
    match error {
        GpuError::OutOfMemory => E_OUTOFMEMORY,
        _ => E_FAIL,
    }
}

fn create_descriptor_heap_inner(
    this: *mut c_void,
    desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
    riid: *const GUID,
    pp_heap: *mut *mut c_void,
    desc_out: &mut Option<D3D12_DESCRIPTOR_HEAP_DESC>,
    riid_out: &mut Option<GUID>,
) -> (HRESULT, &'static str) {
    create_descriptor_heap_inner_with_probe(
        this,
        desc,
        riid,
        pp_heap,
        desc_out,
        riid_out,
        read_placement_extension,
        validate_placement_range,
    )
}

pub(super) fn create_descriptor_heap_inner_with_probe<R, V>(
    this: *mut c_void,
    desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
    riid: *const GUID,
    pp_heap: *mut *mut c_void,
    desc_out: &mut Option<D3D12_DESCRIPTOR_HEAP_DESC>,
    riid_out: &mut Option<GUID>,
    read_extension: R,
    validate_range: V,
) -> (HRESULT, &'static str)
where
    R: FnOnce(*const D3D12_DESCRIPTOR_HEAP_DESC) -> Option<DescriptorPlacementExtension>,
    V: FnOnce(usize, usize) -> bool,
{
    if !is_active_device(this) {
        if !pp_heap.is_null() && (pp_heap as usize).is_multiple_of(align_of::<*mut c_void>()) {
            // SAFETY: Checked non-null and pointer-aligned caller output slot.
            unsafe { *pp_heap = std::ptr::null_mut() };
        }
        return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered device pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
    };
    if pp_heap.is_null() {
        // Capability-test path: validate the descriptor but never read `riid`, probe the
        // extension, allocate storage, or call the host.
        if desc.is_null() {
            return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
        }
        // SAFETY: Checked non-null caller descriptor; copied once with an unaligned read.
        let d = unsafe { std::ptr::read_unaligned(desc) };
        *desc_out = Some(d);
        let hr = validate_descriptor_heap_desc(&d);
        if hr != S_OK {
            return (hr, DESCRIPTOR_HEAP_BACKING_NONE);
        }
        return (S_FALSE, DESCRIPTOR_HEAP_BACKING_NONE);
    }
    if !(pp_heap as usize).is_multiple_of(align_of::<*mut c_void>()) {
        return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
    }
    // Clear the caller output before any fallible work.
    // SAFETY: `pp_heap` was checked non-null and pointer-aligned.
    unsafe { *pp_heap = std::ptr::null_mut() };
    if desc.is_null() {
        return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
    }
    // SAFETY: Checked non-null caller descriptor; copied once with an unaligned read.
    let d = unsafe { std::ptr::read_unaligned(desc) };
    *desc_out = Some(d);
    let validation = validate_descriptor_heap_desc(&d);
    if validation != S_OK {
        return (validation, DESCRIPTOR_HEAP_BACKING_NONE);
    }
    let riid_copy = if riid.is_null() {
        None
    } else {
        // SAFETY: Checked non-null caller IID; copied once with an unaligned read.
        let guid = unsafe { std::ptr::read_unaligned(riid) };
        *riid_out = Some(guid);
        Some(guid)
    };
    // Placement detection happens only after descriptor validation and only for real creation.
    let extension = read_extension(desc);
    let placement_backing = match classify_placement_extension(&d, extension, validate_range) {
        Ok(backing) => backing,
        Err(hr) => return (hr, DESCRIPTOR_HEAP_BACKING_NONE),
    };
    if let Some(backing) = placement_backing {
        if !dev
            .state
            .descriptors
            .cpu_range_available(backing.address, backing.byte_len)
        {
            return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
        }
    }
    let placed = placement_backing.is_some();
    let shader_visible = d.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE != 0;
    // Create the host heap before allocating local storage/mirror so a host size/memory refusal
    // cannot trigger an eager multi-MiB local allocation first.
    let mut host_heap: Option<DescriptorHeapId> = None;
    let backing_label = match d.ty {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => {
            let mut hd =
                DescriptorHeapDesc::new(DescriptorKind::ShaderResourceView, d.num_descriptors);
            hd.shader_visible = shader_visible;
            match dev.state.host.create_descriptor_heap(&hd) {
                Ok(id) => {
                    host_heap = Some(id);
                    if placed {
                        DESCRIPTOR_HEAP_BACKING_PLACED_CBV_SRV_UAV
                    } else {
                        DESCRIPTOR_HEAP_BACKING_CBV_SRV_UAV
                    }
                }
                Err(error) => {
                    return (
                        map_descriptor_heap_host_error(error),
                        DESCRIPTOR_HEAP_BACKING_NONE,
                    );
                }
            }
        }
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => {
            let mut hd = DescriptorHeapDesc::new(DescriptorKind::Sampler, d.num_descriptors);
            hd.shader_visible = shader_visible;
            match dev.state.host.create_descriptor_heap(&hd) {
                Ok(id) => {
                    host_heap = Some(id);
                    if placed {
                        DESCRIPTOR_HEAP_BACKING_PLACED_SAMPLER
                    } else {
                        DESCRIPTOR_HEAP_BACKING_SAMPLER
                    }
                }
                Err(error) => {
                    return (
                        map_descriptor_heap_host_error(error),
                        DESCRIPTOR_HEAP_BACKING_NONE,
                    );
                }
            }
        }
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV | D3D12_DESCRIPTOR_HEAP_TYPE_DSV => {
            if placed {
                DESCRIPTOR_HEAP_BACKING_PLACED_CPU_ONLY
            } else {
                DESCRIPTOR_HEAP_BACKING_CPU_ONLY
            }
        }
        _ => return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE),
    };
    let allocate_last_synced = dev.state.device_origin == DeviceOrigin::Xbox;
    let allocated: Result<(HeapCpuBacking, Vec<CpuDescriptorSlot>, Vec<u64>), HRESULT> =
        match placement_backing {
            Some(placed_backing) => try_alloc_descriptor_heap_backing_or_release(
                host_heap,
                || {
                    let mirror = try_alloc_descriptor_heap_mirror(d.num_descriptors)?;
                    let last_synced =
                        try_alloc_descriptor_heap_last_synced(&d, allocate_last_synced)?;
                    Ok((HeapCpuBacking::Placed(placed_backing), mirror, last_synced))
                },
                |id| dev.state.host.destroy_descriptor_heap(id),
            ),
            None => {
                let want_watched = dev.state.device_origin == DeviceOrigin::Xbox
                    && shader_visible
                    && (d.ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
                        || d.ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
                    && d.num_descriptors > 0;
                let dirty_tracker = if want_watched {
                    dev.state.upload_tracker.dirty_page_tracker()
                } else {
                    None
                };
                try_alloc_descriptor_heap_backing_or_release(
                    host_heap,
                    || {
                        let byte_len =
                            (d.num_descriptors as usize).checked_mul(DESCRIPTOR_HANDLE_INCREMENT);
                        let owned = if let (Some(tracker), Some(len)) = (dirty_tracker, byte_len)
                            && let Some(memory) = tracker.allocate_watched(len)
                            && memory.capacity() >= len
                            && memory.base_addr() != 0
                            && memory
                                .base_addr()
                                .is_multiple_of(DESCRIPTOR_HANDLE_INCREMENT)
                        {
                            let mirror = try_alloc_descriptor_heap_mirror(d.num_descriptors)?;
                            (
                                OwnedHeapBacking::Watched {
                                    memory,
                                    num_descriptors: d.num_descriptors as usize,
                                },
                                mirror,
                            )
                        } else {
                            let (storage, mirror) =
                                try_alloc_descriptor_heap_storage(d.num_descriptors)?;
                            (OwnedHeapBacking::Heap(storage), mirror)
                        };
                        let last_synced =
                            try_alloc_descriptor_heap_last_synced(&d, allocate_last_synced)?;
                        Ok((HeapCpuBacking::Owned(owned.0), owned.1, last_synced))
                    },
                    |id| dev.state.host.destroy_descriptor_heap(id),
                )
            }
        };
    let (cpu_backing, slots, last_synced) = match allocated {
        Ok(allocated) => allocated,
        Err(hr) => return (hr, DESCRIPTOR_HEAP_BACKING_NONE),
    };
    let heap = match new_descriptor_heap_with_last_synced(
        Arc::clone(&dev.state.host),
        Arc::clone(&dev.state.descriptors),
        Arc::clone(&dev.state.deferred_view_reaper),
        Arc::clone(&dev.state.deferred_host_handle_reaper),
        d,
        host_heap,
        cpu_backing,
        slots,
        last_synced,
    ) {
        Ok(heap) => heap,
        Err(RegistryInsertError::RangeConflict) => {
            return (E_INVALIDARG, DESCRIPTOR_HEAP_BACKING_NONE);
        }
        Err(RegistryInsertError::IdExhausted) => {
            return (E_OUTOFMEMORY, DESCRIPTOR_HEAP_BACKING_NONE);
        }
    };
    let hr = match riid_copy {
        Some(guid) => return_com_interface(heap, &guid as *const GUID, pp_heap),
        None => return_com_interface(heap, std::ptr::null(), pp_heap),
    };
    (hr, backing_label)
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_create_descriptor_heap(
    this: *mut c_void,
    desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
    riid: *const GUID,
    pp_heap: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(14, "CreateDescriptorHeap", this);
    let mut desc_copy = None;
    let mut riid_copy = None;
    let (hr, backing) =
        create_descriptor_heap_inner(this, desc, riid, pp_heap, &mut desc_copy, &mut riid_copy);
    trace_create_descriptor_heap(this, desc_copy, pp_heap.is_null(), riid_copy, backing, hr);
    hr
}
}

nyxia_guest_fn! {
/// `ID3D12Device::GetDescriptorHandleIncrementSize` (slot 15): uniform `32` bytes per slot.
///
/// Public docs leave the increment implementation/device specific (it includes padding), but
/// this crate's CPU/GPU handles are self-encoded by `heap.rs` with the single stride
/// `DESCRIPTOR_HANDLE_INCREMENT = 32`, so every `D3D12_DESCRIPTOR_HEAP_TYPE` (including valid
/// types `0..=3`) returns `32` to keep guest handle arithmetic and decoding consistent.
pub(super) unsafe extern "win64" fn dev_get_descriptor_handle_increment_size(
    this: *mut c_void,
    _ty: D3D12_DESCRIPTOR_HEAP_TYPE,
) -> u32 {
    trace_device_slot(15, "GetDescriptorHandleIncrementSize", this);
    DESCRIPTOR_HANDLE_INCREMENT as u32
}
}

pub(super) fn resolve_descriptor_destination(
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

pub(super) fn resolve_or_auto_import_xbox_host_address(
    dev: &DeviceState,
    guest_va: u64,
    min_span_bytes: u64,
) -> Result<(u64, u64), &'static str> {
    dev.uma_importer
        .resolve_or_auto_import_host_address(guest_va, min_span_bytes)
}

const XBOX_CBV_REGISTER_STRIDE: u32 = 16;

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_create_constant_buffer_view(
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
    let _ = write_shader_descriptor(&dev.state, &resolved.entry, resolved.slot, view);
}
}

pub(super) const DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: DXGI_FORMAT = 21;

pub(super) const DXGI_FORMAT_X32_TYPELESS_G8X24_UINT: DXGI_FORMAT = 22;

pub(super) const DXGI_FORMAT_R24_UNORM_X8_TYPELESS: DXGI_FORMAT = 46;

pub(super) const DXGI_FORMAT_X24_TYPELESS_G8_UINT: DXGI_FORMAT = 47;

/// Returns the combined depth-stencil [`Format`] when `view_dxgi_fmt` is a DXGI
/// single-plane depth-only or stencil-only SRV view format matching `resource_fmt`.
pub(super) fn depth_stencil_plane_srv_format(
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
pub(super) fn resolve_dual_uav_storage_format(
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
pub(super) fn resolve_non_dual_depth_srv_format(resource_fmt: Format, view_fmt: Format) -> Format {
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
pub(super) fn srv_aspect_for_format(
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

enum ResolvedBufferBase {
    Ready { base: u64, avail: Option<u64> },
    Null,
    Unmapped,
}

/// Resolve the host base device address and available byte span for a buffer SRV/UAV.
///
/// - When `HostGpu::buffer_address` returns a non-zero address, `base` is
///   `addr + res.host_buffer_offset()`. `res.desc.width` is already this resource's own byte span
///   starting at `host_buffer_offset()` (including aliased UMA slab views covering
///   `(host_buffer_offset .. host_buffer_offset + desc.width)`), intersected with
///   `host.buffer_desc(buf_id).size - host_buffer_offset()` when available so the view never
///   overruns the backing host buffer.
/// - On Xbox auto-import fallback, `avail` intersects `rem` with `res.desc.width` when non-zero.
/// - Otherwise (`res.gpu_address`), `avail` is `Some(res.desc.width)` when non-zero.
fn resolve_buffer_view_base_and_avail(
    dev: &DeviceState,
    res: &crate::resource::ResourceInner,
    buf_id: gantry_host_api::BufferId,
    offset: u64,
    requested_size: u64,
    op_name: &'static str,
) -> ResolvedBufferBase {
    let res_width = res.desc.width;
    if let Some(addr) = dev.host.buffer_address(buf_id).ok().filter(|&b| b != 0) {
        let host_off = res.host_buffer_offset();
        let Some(base) = addr.checked_add(host_off) else {
            return ResolvedBufferBase::Null;
        };
        let host_rem = dev
            .host
            .buffer_desc(buf_id)
            .ok()
            .map(|bd| bd.size.saturating_sub(host_off));
        let avail = match (res_width > 0, host_rem) {
            (true, Some(rem)) => Some(res_width.min(rem)),
            (true, None) => Some(res_width),
            (false, Some(rem)) => Some(rem),
            (false, None) => None,
        };
        ResolvedBufferBase::Ready { base, avail }
    } else if dev.device_origin == DeviceOrigin::Xbox {
        let requested_end = offset.saturating_add(requested_size);
        let min_span = if res_width > 0 {
            requested_end.min(res_width)
        } else {
            requested_end
        }
        .max(1);
        match resolve_or_auto_import_xbox_host_address(dev, res.gpu_address, min_span) {
            Ok((base, rem)) => {
                let avail = Some(if res_width > 0 {
                    res_width.min(rem)
                } else {
                    rem
                });
                ResolvedBufferBase::Ready { base, avail }
            }
            Err(reason) => {
                trace_va_translate_miss_with_span(op_name, reason, min_span);
                ResolvedBufferBase::Unmapped
            }
        }
    } else {
        ResolvedBufferBase::Ready {
            base: res.gpu_address,
            avail: (res_width > 0).then_some(res_width),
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

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_create_shader_resource_view(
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
    match res.state.inner.handle {
        ResourceHandle::Buffer(buf_id) => {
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
            let bv = match resolve_buffer_view_base_and_avail(
                &dev.state,
                &res.state.inner,
                buf_id,
                offset,
                requested_size,
                "CreateShaderResourceView",
            ) {
                ResolvedBufferBase::Ready { base, avail } => {
                    build_clamped_buffer_view(base, avail, offset, requested_size, stride, buf_fmt)
                }
                ResolvedBufferBase::Null => BufferView::raw(0, 0),
                ResolvedBufferBase::Unmapped => return,
            };
            let _ = write_shader_descriptor(
                &dev.state,
                &resolved.entry,
                resolved.slot,
                Descriptor::Buffer(bv),
            );
        }
        ResourceHandle::Texture { id, format } => {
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
                        1,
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
                    let base_mip = (d.first_element_or_mip & 0xFFFF_FFFF) as u32;
                    let raw_mip_hi = (d.first_element_or_mip >> 32) as u32;
                    let vdim = match (rd.dimension, d.view_dimension) {
                        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_SRV_DIMENSION_TEXTURE1D) => {
                            TextureViewDimension::D1
                        }
                        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2DARRAY) => {
                            TextureViewDimension::D2Array
                        }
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
                        D3D12_SRV_DIMENSION_TEXTURE2DARRAY
                            | D3D12_SRV_DIMENSION_TEXTURECUBE
                            | D3D12_SRV_DIMENSION_TEXTURECUBEARRAY
                    );
                    let mip_count = if raw_mip_hi != 0 {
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
                            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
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
                match dev.state.host.create_texture_view(&view_desc) {
                    Ok(view_id) => {
                        dev.state
                            .deferred_texture_reaper
                            .register_child_view(target_id, view_id);
                        if !write_shader_descriptor(
                            &dev.state,
                            &resolved.entry,
                            resolved.slot,
                            Descriptor::Texture(view_id),
                        ) {
                            dev.state.host.destroy_texture_view(view_id);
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

pub(super) struct ResolvedUavSubresource {
    pub(super) mip_slice: u32,
    pub(super) base_layer: u32,
    pub(super) layer_count: u32,
    pub(super) uav_sub: Option<UavTextureSubresource>,
}

/// Resolve a `(resource_dimension, uav_view_dimension)` pair for texture UAV creation.
///
/// Shared by public slot 19 (`CreateUnorderedAccessView`) and Xbox slot 71
/// (`CreateUnorderedAccessViewX`) so both origins agree on supported shapes.
pub(super) fn resolve_uav_texture_view_dimension(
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
pub(super) fn resolve_uav_texture_subresource(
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

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_create_unordered_access_view(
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
    match res.state.inner.handle {
        ResourceHandle::Buffer(buf_id) => {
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
            let bv = match resolve_buffer_view_base_and_avail(
                &dev.state,
                &res.state.inner,
                buf_id,
                offset,
                requested_size,
                "CreateUnorderedAccessView",
            ) {
                ResolvedBufferBase::Ready { base, avail } => {
                    build_clamped_buffer_view(base, avail, offset, requested_size, stride, buf_fmt)
                }
                ResolvedBufferBase::Null => BufferView::raw(0, 0),
                ResolvedBufferBase::Unmapped => return,
            };
            let _ = write_shader_descriptor(
                &dev.state,
                &resolved.entry,
                resolved.slot,
                Descriptor::Buffer(bv),
            );
        }
        ResourceHandle::Texture { id, format } => {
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
                match dev.state.host.create_texture_view(&view_desc) {
                    Ok(view_id) => {
                        dev.state
                            .deferred_texture_reaper
                            .register_child_view(target_id, view_id);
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
                            dev.state.host.destroy_texture_view(view_id);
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

pub(super) use crate::format_name::format_name;

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_create_render_target_view(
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
pub(super) unsafe extern "win64" fn dev_create_depth_stencil_view(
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

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_create_sampler(
    this: *mut c_void,
    desc: *const D3D12_SAMPLER_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    trace_device_slot(22, "CreateSampler", this);
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return;
    };
    if desc.is_null() {
        return;
    }
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
    else {
        return;
    };
    // SAFETY: Checked non-null.
    let sampler = d3d12_sampler_to_gantry(unsafe { &*desc });
    let _ = write_shader_descriptor(
        &dev.state,
        &resolved.entry,
        resolved.slot,
        Descriptor::Sampler(sampler),
    );
}
}

pub(super) fn write_shader_descriptor(
    state: &DeviceState,
    heap: &HeapEntry,
    slot: u32,
    desc: Descriptor,
) -> bool {
    write_shader_descriptor_with_uav_subresource(state, heap, slot, desc, None)
}

pub(super) fn write_shader_descriptor_with_uav_subresource(
    state: &DeviceState,
    heap: &HeapEntry,
    slot: u32,
    desc: Descriptor,
    uav_sub: Option<UavTextureSubresource>,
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
    // Intern token BEFORE locking `heap.slots` to preserve strict lock order (`tokens` alone).
    let token_words = is_xbox
        .then(|| {
            state
                .descriptors
                .intern_xbox_token(heap.desc.ty, desc, uav_sub)
        })
        .flatten();
    let mut slots = heap.slots.write().unwrap_or_else(|p| p.into_inner());
    let Some(target) = slots.get_mut(slot as usize) else {
        return false;
    };
    if state
        .host
        .write_descriptors(host_heap, slot, &[desc])
        .is_err()
    {
        return false;
    }
    state
        .host
        .descriptors_written(DescriptorRange::new(host_heap, slot, 1));
    *target = CpuDescriptorSlot::Shader(desc);
    heap.set_uav_subresource(slot, uav_sub);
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

pub(super) struct DescriptorCopyChunk {
    pub(super) dst_entry: Arc<HeapEntry>,
    pub(super) dst_slot: u32,
    pub(super) src_entry: Arc<HeapEntry>,
    pub(super) src_slot: u32,
    pub(super) count: u32,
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

pub(super) fn copy_host_descriptor_chunks(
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
            descriptors.sync_heap_range(
                host,
                &chunk.src_entry,
                chunk.src_slot,
                chunk.count,
                "copy_src",
            );
            if (chunk.src_entry.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) != 0 {
                sv_copied = sv_copied.saturating_add(u64::from(chunk.count));
            }
        }
        if sv_copied > 0 {
            trace_xbox_copy_desc_sv(sv_copied);
        }
    }
    let mut copies = Vec::new();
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
    // Hold the shared scrub gate AFTER `sync_heap_range` completes (never nesting two read locks
    // on the same thread) across source snapshot, host copy, and destination mirror/token commit.
    let _scrub_guard = descriptors.lock_scrub_read();
    let Some(snapshot) = snapshot_copy_sources(chunks, total) else {
        return false;
    };
    let uav_snapshot: Option<Vec<Option<UavTextureSubresource>>> = is_xbox.then(|| {
        let mut out = Vec::with_capacity(snapshot.len());
        for chunk in chunks {
            for i in 0..chunk.count {
                out.push(chunk.src_entry.get_uav_subresource(chunk.src_slot + i));
            }
        }
        out
    });
    if host.copy_descriptors(&copies).is_err() {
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
        if let Some(dst_heap) = chunk.dst_entry.host_heap_id() {
            host.descriptors_written(DescriptorRange::new(dst_heap, chunk.dst_slot, chunk.count));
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
        dst_slice.copy_from_slice(src_slice);
        drop(dst_slots);
        chunk.dst_entry.copy_uav_subresources_from(
            &chunk.src_entry,
            chunk.src_slot,
            chunk.dst_slot,
            chunk.count,
        );
        if let Some(ref uavs) = uav_snapshot {
            for (i, slot_val) in src_slice.iter().enumerate() {
                let dst_slot = chunk.dst_slot + i as u32;
                match *slot_val {
                    CpuDescriptorSlot::Shader(desc) => {
                        let uav_sub = uavs.get(cursor + i).copied().flatten();
                        descriptors.record_xbox_slot_token(
                            &chunk.dst_entry,
                            dst_slot,
                            desc,
                            uav_sub,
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
pub(super) unsafe extern "win64" fn dev_copy_descriptors(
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
pub(super) unsafe extern "win64" fn dev_copy_descriptors_simple(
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

struct CreateSampler2Trace {
    desc: Option<D3D12_SAMPLER_DESC2>,
    status: &'static str,
}

nyxia_guest_fn! {
/// `ID3D12Device11::CreateSampler2` (slot 79, Windows-origin public ABI).
///
/// ABI-widened wrapper: on Windows-origin devices `rdx` is `pDesc` and `r8` is the 8-byte
/// `DestDescriptor` handle value; any trailing words are unread. The public method returns
/// `void`, so the wrapper returns `S_OK` in `eax` and callers ignore it.
pub(super) unsafe extern "win64" fn dev_create_sampler2(
    this: *mut c_void,
    a1: usize,
    a2: usize,
    _a3: usize,
    _a4: usize,
) -> HRESULT {
    let mut trace = CreateSampler2Trace {
        desc: None,
        status: "skipped-invalid-device",
    };
    let dest = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: a2 };
    // SAFETY: Windows-origin slot 79 passes the public `(pDesc, DestDescriptor)` layout.
    unsafe { sampler2_inner(this, a1 as *const D3D12_SAMPLER_DESC2, dest, &mut trace) };
    trace_create_sampler2(this, trace.desc, dest, trace.status);
    S_OK
}
}

/// Checked `CreateSampler2` core: validates the destination sampler-heap handle before reading
/// `p_desc`, converts `D3D12_SAMPLER_DESC2` to a legacy or extended Gantry sampler descriptor,
/// and only flushes/updates the local slot after a successful host descriptor write.
unsafe fn sampler2_inner(
    this: *mut c_void,
    p_desc: *const D3D12_SAMPLER_DESC2,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    trace: &mut CreateSampler2Trace,
) {
    trace_device_slot(79, "CreateSampler2", this);
    if !is_active_device(this) {
        trace.status = "skipped-invalid-device";
        return;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace.status = "skipped-invalid-device";
        return;
    };
    // Validate the destination handle before touching `p_desc`.
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
    else {
        trace.status = "skipped-invalid-handle";
        return;
    };
    let slot = resolved.slot;
    let heap = resolved.entry;
    if heap.host_heap.is_none() {
        trace.status = "skipped-invalid-handle";
        return;
    }
    {
        let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
        if slots.get(slot as usize).is_none() {
            trace.status = "skipped-invalid-handle";
            return;
        }
    }
    let Some(host_heap) = heap.host_heap_id() else {
        trace.status = "skipped-invalid-handle";
        return;
    };
    if p_desc.is_null() {
        trace.status = "skipped-null-desc";
        return;
    }
    // SAFETY: Non-null guest descriptor pointer; copied once with an unaligned 56-byte read.
    let desc = unsafe { std::ptr::read_unaligned(p_desc) };
    trace.desc = Some(desc);
    let Some(ex) = d3d12_sampler_desc2_to_gantry(&desc) else {
        trace.status = "skipped-unsupported-desc";
        return;
    };
    let descriptor = if let Some(legacy) = ex.to_legacy() {
        Descriptor::Sampler(legacy)
    } else {
        let features = dev.state.host.features();
        if !features.extended_samplers {
            trace.status = "skipped-unsupported-feature";
            return;
        }
        if ex.reduction != SamplerReduction::WeightedAverage && !features.sampler_reduction {
            trace.status = "skipped-unsupported-feature";
            return;
        }
        if matches!(ex.border.canonical(), SamplerBorder::CustomFloat(_))
            && !features.sampler_custom_border_colors
        {
            trace.status = "skipped-unsupported-feature";
            return;
        }
        Descriptor::SamplerEx(ex)
    };
    match dev
        .state
        .host
        .write_descriptors(host_heap, slot, &[descriptor])
    {
        Ok(()) => {
            dev.state
                .host
                .descriptors_written(DescriptorRange::new(host_heap, slot, 1));
            let mut slots = heap.slots.write().unwrap_or_else(|p| p.into_inner());
            if let Some(target) = slots.get_mut(slot as usize) {
                *target = CpuDescriptorSlot::Shader(descriptor);
                heap.set_uav_subresource(slot, None);
            }
            trace.status = "written";
        }
        Err(error) => {
            trace.status = match error {
                GpuError::InvalidArgument(_) => "skipped-invalid",
                GpuError::Unsupported(_) => "skipped-unsupported",
                GpuError::OutOfRange => "skipped-out-of-range",
                _ => "skipped-host-error",
            };
        }
    }
}
