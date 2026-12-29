//! Xbox-origin placed (slot 133) and committed-resource-3 (slot 127) creation handlers.

use crate::com::{E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, GUID, HRESULT, S_FALSE, S_OK};
use crate::exports::BackingAlias;
use crate::resource::{
    DualDepthUavState, ExternalHostImportBacking, GuestVaSync, ResourceHandle,
    XboxTextureGuestBacking, compute_xbox_texture_layout, is_committed_readable_guest_range,
    new_resource_with_aliased_host_import_and_drop_hook, new_resource_with_drop_hook,
    new_resource_with_dual_depth_uav_and_reaper, new_resource_with_evictable_external_host_import,
    new_resource_with_external_host_import_and_drop_hook,
    new_resource_with_guest_allocation_and_xbox_texture_backing,
    new_resource_with_guest_va_sync_and_drop_hook,
    new_resource_with_xbox_texture_backing_and_reaper, range_touches_physical_allocation,
};
use crate::trace::{
    CreateResourceFailureDiag, ResourceHeapDiag, ResourceInitialSpecDiag,
    trace_xbox_create_committed_resource3, trace_xbox_create_placed_resource_x,
};
use crate::types::{
    D3D12_BARRIER_LAYOUT, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_MIP_REGION, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE, DXGI_FORMAT,
    DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_D16_UNORM_S8_UINT, DXGI_FORMAT_D24_UNORM_S8_UINT,
    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R16_TYPELESS,
    DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
    DXGI_SAMPLE_DESC, XBOX_CONSOLE_RESOURCE_FLAGS_MASK, d3d12_committed_resource_footprint,
    d3d12_guest_committed_resource_attributes,
};
use gantry_host_api::resource::{
    BufferDesc, Format, MemoryClass, ResourceState, TextureDesc, TextureUsage,
};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::{Arc, Mutex};

use super::super::resources::{
    CommittedBackingError, GantryResourceDesc, build_committed_xbox_texture_backing,
    classify_committed_heap_flags, create_committed_buffer_with_guest,
    create_committed_texture_with_guest, d3d12_resource_desc_to_gantry_with_state,
    fail_resource_create, fail_resource_create_host, map_resource_host_error,
    register_committed_xbox_texture_va, validate_committed_heap_properties,
    validate_committed_resource_shape, validate_resource_barrier_layout,
    xbox_committed_texture_layout_and_footprint,
};
use super::super::{
    DeviceOrigin, ID3D12Device, TextureVaEntry, is_active_device,
    range_touches_other_physical_allocation, return_com_resource,
};

struct XboxCreatePlacedResourceXTrace {
    desc: Option<D3D12_RESOURCE_DESC>,
    riid: Option<GUID>,
    capability_probe: bool,
    backing: &'static str,
}

nyxia_guest_fn! {
/// Console-origin device discovery slot 133 (`CreatePlacedResourceX`).
///
/// Public console call shape: `(this, D3D12_GPU_VIRTUAL_ADDRESS ResourceLocation,
/// const D3D12_RESOURCE_DESC* pDesc, D3D12_BARRIER_LAYOUT InitialLayout,
/// const D3D12_CLEAR_VALUE* pOptimizedClearValue, REFIID riid, void** ppvResource)`.
/// Stack words are consumed through the widened 11-word
/// [`crate::xbox_device::XboxDeviceExtensionFn`] signature; the four trailing words are
/// ignored and `pOptimizedClearValue` is observed only for presence.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "win64" fn dev_xbox_create_placed_resource_x(
    this: *mut c_void,
    resource_location: usize,
    p_desc: usize,
    initial_layout: usize,
    p_optimized_clear_value: usize,
    riid: usize,
    ppv_resource: usize,
    _arg7: usize,
    _arg8: usize,
    _arg9: usize,
    _arg10: usize,
) -> i32 {
    let initial_layout = initial_layout as D3D12_BARRIER_LAYOUT;
    let mut trace = XboxCreatePlacedResourceXTrace {
        desc: None,
        riid: None,
        capability_probe: false,
        backing: "none",
    };
    // SAFETY: Same pointer contract as this thunk; validation happens inside the inner helper.
    let hr = unsafe {
        xbox_create_placed_resource_x_inner(
            this,
            resource_location as u64,
            p_desc as *const D3D12_RESOURCE_DESC,
            initial_layout,
            p_optimized_clear_value as *const c_void,
            riid as *const GUID,
            ppv_resource as *mut *mut c_void,
            &mut trace,
        )
    };
    trace_xbox_create_placed_resource_x(
        this,
        resource_location as u64,
        trace.desc,
        initial_layout,
        p_optimized_clear_value != 0,
        trace.riid.as_ref(),
        trace.capability_probe,
        trace.backing,
        hr,
    );
    hr
}
}

/// Clamp initial states incompatible with a dual depth+UAV primary depth backing.
///
/// Vulkan depth images cannot carry `STORAGE` or `COLOR_ATTACHMENT` usage, so an initial
/// `UnorderedAccess` or `RenderTarget` state must start the depth backing in `Common`.
fn clamp_dual_depth_initial_state(state: ResourceState) -> ResourceState {
    match state {
        ResourceState::UnorderedAccess | ResourceState::RenderTarget => ResourceState::Common,
        other => other,
    }
}

/// Xbox-origin slot-133 opt-in descriptor translation for single-sample depth+UAV textures
/// (single-aspect depth and combined depth-stencil formats).
///
/// Public PC paths MUST keep calling [`d3d12_resource_desc_to_gantry_with_state`] directly so
/// depth+RT/UAV continues returning `E_INVALIDARG`.
pub(in crate::device) fn xbox_slot133_dual_depth_uav_desc(
    rd: &D3D12_RESOURCE_DESC,
    initial_state: ResourceState,
) -> Option<Result<GantryResourceDesc, HRESULT>> {
    let allow_ds = (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0;
    let allow_uav = (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
    if !(allow_ds && allow_uav) {
        return None;
    }
    if (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0 {
        return Some(Err(E_INVALIDARG));
    }
    let depth_format = match rd.format {
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_D16_UNORM => Format::D16Unorm,
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT => Format::D32Float,
        DXGI_FORMAT_R32G8X24_TYPELESS
        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        | DXGI_FORMAT_D16_UNORM_S8_UINT => Format::D32FloatS8Uint,
        DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_D24_UNORM_S8_UINT => Format::D24UnormS8Uint,
        _ => return None,
    };
    if rd.sample_desc.count > 1 {
        return Some(Err(E_NOTIMPL));
    }
    if !matches!(
        rd.dimension,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D | D3D12_RESOURCE_DIMENSION_TEXTURE2D
    ) {
        return Some(Err(E_INVALIDARG));
    }
    let usage = TextureUsage {
        sampled: true,
        render_target: false,
        depth_stencil: true,
        unordered_access: false,
        copy_source: true,
        copy_dest: true,
    };
    let tex_desc = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        TextureDesc::texture_1d(rd.width as u32, depth_format, usage)
    } else {
        TextureDesc::texture_2d(rd.width as u32, rd.height, depth_format, usage)
    }
    .with_layers(u32::from(rd.depth_or_array_size).max(1))
    .with_mips(u32::from(rd.mip_levels).max(1))
    .in_memory(MemoryClass::Device)
    .starting_in(clamp_dual_depth_initial_state(initial_state));
    Some(Ok(GantryResourceDesc::Texture(tex_desc, depth_format)))
}

/// Register a placed buffer's logical `(resource_location, logical_size)` extent in `buffer_addrs`
/// and return an `on_drop` cleanup hook removing that extent (and `owned_buf_id`, if this resource
/// owns a dedicated host buffer entry in `buffer_addrs`).
fn register_placed_buffer_drop_hook(
    buffer_addrs: &Arc<crate::cmdlist::BufferAddressRegistry>,
    resource_location: u64,
    logical_size: u64,
    owned_buf_id: Option<gantry_host_api::BufferId>,
) -> Box<dyn FnOnce() + Send + Sync> {
    let token = buffer_addrs.insert_placed_extent(resource_location, logical_size);
    let buffer_addrs = Arc::clone(buffer_addrs);
    Box::new(move || {
        if let Some(buf_id) = owned_buf_id {
            buffer_addrs.remove_by_id(buf_id);
        }
        if let Some(token) = token {
            buffer_addrs.remove_placed_extent(token);
        }
    })
}

#[allow(clippy::too_many_arguments)]
pub(in crate::device) fn compute_placed_buffer_import_size(
    resource_location: u64,
    logical_size: u64,
    align: Option<u64>,
) -> Option<u64> {
    let align = align.filter(|&a| a > 0)?;
    if resource_location == 0 || logical_size == 0 || resource_location % align != 0 {
        return None;
    }
    let import_size = logical_size.checked_next_multiple_of(align)?;
    let end = resource_location.checked_add(import_size)?;
    let _ = (
        usize::try_from(resource_location).ok()?,
        usize::try_from(import_size).ok()?,
        usize::try_from(end).ok()?,
    );
    Some(import_size)
}

unsafe fn xbox_create_placed_resource_x_inner(
    this: *mut c_void,
    resource_location: u64,
    p_desc: *const D3D12_RESOURCE_DESC,
    initial_layout: D3D12_BARRIER_LAYOUT,
    p_optimized_clear_value: *const c_void,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
    trace: &mut XboxCreatePlacedResourceXTrace,
) -> HRESULT {
    let mut diag = CreateResourceFailureDiag::new("XboxCreatePlacedResourceX", 133, "", S_OK);
    diag.initial = Some(ResourceInitialSpecDiag::Layout(initial_layout));
    diag.clear_present = !p_optimized_clear_value.is_null();
    diag.memory_class = Some(MemoryClass::Device);
    diag.heap = Some(ResourceHeapDiag::XboxPlacedX {
        memory_class: MemoryClass::Device,
        location_present: resource_location != 0,
    });
    if !ppv_resource.is_null() {
        if (ppv_resource as usize) % align_of::<*mut c_void>() != 0 {
            return fail_resource_create(&mut diag, "invalid_out_ptr", E_INVALIDARG);
        }
        // SAFETY: Non-null, aligned out pointer; zeroed once before validation.
        unsafe { *ppv_resource = std::ptr::null_mut() };
    }
    if !is_active_device(this) {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        return fail_resource_create(&mut diag, "invalid_origin", E_INVALIDARG);
    }
    if resource_location == 0 || p_desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    // SAFETY: Non-null guest descriptor pointer; copied once with an unaligned read.
    let rd = unsafe { std::ptr::read_unaligned(p_desc) };
    trace.desc = Some(rd);
    diag.desc = Some(rd);
    let initial_state = match validate_resource_barrier_layout(&rd, initial_layout) {
        Ok(state) => state,
        Err(hr) => return fail_resource_create(&mut diag, "invalid_barrier_layout", hr),
    };
    let (gantry_desc, is_dual_depth_uav) =
        match xbox_slot133_dual_depth_uav_desc(&rd, initial_state) {
            Some(Ok(desc)) => (desc, true),
            Some(Err(hr)) => {
                return fail_resource_create(&mut diag, "dual_depth_uav_rejected", hr);
            }
            None => match d3d12_resource_desc_to_gantry_with_state(
                &rd,
                MemoryClass::Device,
                initial_state,
            ) {
                Ok(desc) => (desc, false),
                Err(hr) => return fail_resource_create(&mut diag, "desc_to_gantry_failed", hr),
            },
        };
    if ppv_resource.is_null() {
        trace.capability_probe = true;
        return S_FALSE;
    }
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
    trace.riid = riid_copy;
    let riid_ptr: *const GUID = match riid_copy.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    let res = match gantry_desc {
        GantryResourceDesc::Buffer(buf_desc) => {
            // ReBAR direct slab aliasing (`#1075`): check `rebar_resolver` first and validate full
            // containment `[resource_location .. resource_location + rd.width)` inside the slab.
            // Aliased placed resources MUST NOT destroy `slab.buffer_id` or call
            // `buffer_addrs.remove_by_id(slab.buffer_id)` on drop.
            let rebar_match = dev.state.rebar_resolver.as_ref().and_then(|resolver| {
                let va_usize = usize::try_from(resource_location).ok()?;
                let size_usize = usize::try_from(rd.width).ok()?;
                let slab = resolver(va_usize, size_usize)?;
                let offset =
                    crate::cmdlist::validate_rebar_slab_covers(slab, resource_location, rd.width)?;
                Some((slab, offset))
            });
            if let Some((slab, slab_offset)) = rebar_match {
                let slab_base = slab.base_va as u64;
                let slab_size = slab.size as u64;
                if dev.state.buffer_addrs.insert_rebar_slab(
                    slab_base,
                    slab_size,
                    slab.buffer_id,
                    slab.gpu_bda,
                ) {
                    dev.state.rebar_telemetry.record_slab_registered(slab_size);
                }
                dev.state.rebar_telemetry.record_placed_alias_hit();
                diag.memory_class = Some(MemoryClass::Upload);
                diag.heap = Some(ResourceHeapDiag::XboxPlacedX {
                    memory_class: MemoryClass::Upload,
                    location_present: true,
                });
                trace.backing = "buffer-rebar-alias";
                let on_drop = register_placed_buffer_drop_hook(
                    &dev.state.buffer_addrs,
                    resource_location,
                    rd.width,
                    None,
                );
                new_resource_with_aliased_host_import_and_drop_hook(
                    Arc::clone(&dev.state.host),
                    ResourceHandle::Buffer(slab.buffer_id),
                    slab_offset,
                    rd,
                    D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                    D3D12_HEAP_FLAG_NONE,
                    MemoryClass::Upload,
                    resource_location,
                    &dev.state.upload_tracker,
                    resource_location as usize,
                    Arc::clone(&dev.state.uma_importer) as Arc<dyn std::any::Any + Send + Sync>,
                    Some(on_drop),
                )
            } else {
                let alias = dev
                    .state
                    .uma_importer
                    .resolve_backing_alias(resource_location, rd.width);
                let (effective_va, is_contiguous_alias, is_non_contiguous_alias) = match alias {
                    BackingAlias::ContiguousBacking { backing_va } => (backing_va, true, false),
                    BackingAlias::NonContiguousOrUnmapped => (resource_location, false, true),
                    BackingAlias::NotAliased => (resource_location, false, false),
                };
                if let Some(query) = dev
                    .state
                    .virtual_allocation_query
                    .as_ref()
                    .cloned()
                    .filter(|q| is_committed_readable_guest_range(q, effective_va, rd.width))
                {
                    diag.memory_class = Some(MemoryClass::Upload);
                    diag.heap = Some(ResourceHeapDiag::XboxPlacedX {
                        memory_class: MemoryClass::Upload,
                        location_present: true,
                    });
                    let upload_buf_desc = BufferDesc {
                        memory: MemoryClass::Upload,
                        ..buf_desc
                    };
                    let req_touches_physical =
                        range_touches_physical_allocation(&query, effective_va, rd.width);
                    // Translate via `backing_alias_resolver` FIRST:
                    // - `ContiguousBacking { backing_va }`: resolve/import/alias a zero-copy slab in
                    //   the stable backing pool at `backing_va` (NEVER pinning or importing `dest_va`).
                    // - `NonContiguousOrUnmapped`: skip zero-copy imports and fall back cleanly to
                    //   transient-pinned `buffer-upload-sync`.
                    // - `NotAliased`: alias a non-physical slab directly, or for static `MEM_PHYSICAL`
                    //   reuse any covering slab first, then prefer evictable direct import (falling
                    //   back to `resolve_or_import_slab` for unaligned/overlapping static physical).
                    let initial_slab = if is_non_contiguous_alias {
                        None
                    } else if is_contiguous_alias || !req_touches_physical {
                        dev.state
                            .uma_importer
                            .resolve_or_import_slab_with_va(resource_location, rd.width)
                    } else {
                        dev.state
                            .uma_importer
                            .find_existing_slab(effective_va, rd.width)
                            .map(|(buf_id, offset)| (buf_id, offset, effective_va))
                    };
                    if let Some((slab_buf_id, slab_offset, slab_va)) = initial_slab {
                        // Do not insert `(slab_va, rd.width, slab_buf_id)` into `buffer_addrs`:
                        // `UmaAutoImporter` already registered the covering `(slab_base, slab_size,
                        // slab_buf_id)` entry (keyed by `backing_va` for aliased ranges), and
                        // `BufferAddressRegistry` translates `dest_va -> backing_va` automatically.
                        trace.backing = "buffer-uma-alias";
                        let on_drop = register_placed_buffer_drop_hook(
                            &dev.state.buffer_addrs,
                            resource_location,
                            rd.width,
                            None,
                        );
                        new_resource_with_aliased_host_import_and_drop_hook(
                            Arc::clone(&dev.state.host),
                            ResourceHandle::Buffer(slab_buf_id),
                            slab_offset,
                            rd,
                            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                            D3D12_HEAP_FLAG_NONE,
                            MemoryClass::Upload,
                            resource_location,
                            &dev.state.upload_tracker,
                            slab_va as usize,
                            Arc::clone(&dev.state.uma_importer)
                                as Arc<dyn std::any::Any + Send + Sync>,
                            Some(on_drop),
                        )
                    } else {
                        let candidate_import_size = (!is_non_contiguous_alias)
                            .then(|| {
                                compute_placed_buffer_import_size(
                                    effective_va,
                                    rd.width,
                                    dev.state.host.host_memory_import_alignment(),
                                )
                            })
                            .flatten();
                        let import_touches_physical = candidate_import_size.is_some_and(|size| {
                            range_touches_physical_allocation(&query, effective_va, size)
                        });
                        let tail_bleeds_other_physical =
                            candidate_import_size.is_some_and(|size| {
                                if size <= rd.width {
                                    return false;
                                }
                                let Some(tail_start) = effective_va.checked_add(rd.width) else {
                                    return true;
                                };
                                let tail_len = size - rd.width;
                                let last_req_phys_base = usize::try_from(tail_start - 1)
                                    .ok()
                                    .and_then(|addr| query(addr))
                                    .filter(|info| info.is_physical)
                                    .map(|info| info.allocation_base);
                                range_touches_other_physical_allocation(
                                    &query,
                                    tail_start,
                                    tail_len,
                                    last_req_phys_base,
                                )
                            });
                        let import_size = candidate_import_size.filter(|&size| {
                            !tail_bleeds_other_physical
                                && is_committed_readable_guest_range(&query, effective_va, size)
                                && dev
                                    .state
                                    .uma_importer
                                    .resolve_backing_alias(effective_va, size)
                                    == BackingAlias::NotAliased
                        });
                        enum PlacedExternalImport {
                            Direct(
                                gantry_host_api::BufferId,
                                Box<dyn crate::exports::GuestMemoryPin>,
                                crate::resource::HostImportRangeGuard,
                            ),
                            Evictable(
                                gantry_host_api::BufferId,
                                crate::resource::EvictableExternalHostImport,
                            ),
                        }
                        let imported_backing = if let Some(import_size) = import_size {
                            if let Some(range_guard) = dev
                                .state
                                .active_host_imports
                                .try_reserve(effective_va as usize, import_size as usize)
                            {
                                // Tail pages past `rd.width` up to the rounded `import_size` stay pinned
                                // for the lifetime of the imported buffer (or until evicted by
                                // `UpdatePageMappingsX` for a previously static `MEM_PHYSICAL` range).
                                if let Some(pin) = dev.state.memory_pinner.as_ref().and_then(|p| {
                                    p.pin_import_readable(
                                        effective_va as usize,
                                        import_size as usize,
                                    )
                                }) {
                                    // Post-pin ABA guard: verify `effective_va` did not become an
                                    // `UpdatePageMappingsX` destination just before `pin` was acquired.
                                    if dev
                                        .state
                                        .uma_importer
                                        .resolve_backing_alias(effective_va, import_size)
                                        != BackingAlias::NotAliased
                                    {
                                        drop(pin);
                                        drop(range_guard);
                                        None
                                    } else {
                                        let import_buf_desc = BufferDesc {
                                            size: import_size,
                                            ..upload_buf_desc
                                        };
                                        // SAFETY: `is_committed_readable_guest_range` verified coverage
                                        // for `[effective_va .. effective_va + import_size)`,
                                        // `range_guard` reserves that range against overlapping live
                                        // host imports across the device, and `pin` prevents release,
                                        // decommit, or readability revocation until after `wait_idle()`
                                        // and `destroy_buffer()` in `ResourceInner::drop` or
                                        // `evict_overlapping_slabs` (both leak via `mem::forget` if
                                        // `wait_idle()` fails); base and `import_size` are multiples
                                        // of `host_memory_import_alignment()`.
                                        match unsafe {
                                            dev.state.host.import_host_buffer(
                                                &import_buf_desc,
                                                effective_va as usize,
                                            )
                                        } {
                                            Ok(buf_id) => {
                                                let mut range_guard = range_guard;
                                                range_guard.mark_guest_import();
                                                dev.state.buffer_addrs.insert(
                                                    effective_va,
                                                    rd.width,
                                                    buf_id,
                                                );
                                                if import_touches_physical {
                                                    let evictable = Arc::new(Mutex::new(Some(
                                                        ExternalHostImportBacking {
                                                            base: effective_va,
                                                            size: import_size,
                                                            buf_id,
                                                            pin,
                                                            range_guard,
                                                        },
                                                    )));
                                                    dev.state
                                                        .uma_importer
                                                        .register_evictable_placed_import(
                                                            Arc::downgrade(&evictable),
                                                        );
                                                    Some(PlacedExternalImport::Evictable(
                                                        buf_id, evictable,
                                                    ))
                                                } else {
                                                    Some(PlacedExternalImport::Direct(
                                                        buf_id,
                                                        pin,
                                                        range_guard,
                                                    ))
                                                }
                                            }
                                            Err(_) => {
                                                drop(pin);
                                                drop(range_guard);
                                                None
                                            }
                                        }
                                    }
                                } else {
                                    drop(range_guard);
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(imported) = imported_backing {
                            trace.backing = "buffer-imported";
                            match imported {
                                PlacedExternalImport::Direct(buf_id, pin, range_guard) => {
                                    let on_drop = register_placed_buffer_drop_hook(
                                        &dev.state.buffer_addrs,
                                        resource_location,
                                        rd.width,
                                        Some(buf_id),
                                    );
                                    new_resource_with_external_host_import_and_drop_hook(
                                        Arc::clone(&dev.state.host),
                                        ResourceHandle::Buffer(buf_id),
                                        rd,
                                        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                                        D3D12_HEAP_FLAG_NONE,
                                        MemoryClass::Upload,
                                        resource_location,
                                        &dev.state.upload_tracker,
                                        effective_va as usize,
                                        pin,
                                        range_guard,
                                        Some(on_drop),
                                    )
                                }
                                PlacedExternalImport::Evictable(buf_id, evictable) => {
                                    let on_drop = register_placed_buffer_drop_hook(
                                        &dev.state.buffer_addrs,
                                        resource_location,
                                        rd.width,
                                        Some(buf_id),
                                    );
                                    new_resource_with_evictable_external_host_import(
                                        Arc::clone(&dev.state.host),
                                        ResourceHandle::Buffer(buf_id),
                                        rd,
                                        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                                        D3D12_HEAP_FLAG_NONE,
                                        MemoryClass::Upload,
                                        resource_location,
                                        &dev.state.upload_tracker,
                                        effective_va as usize,
                                        evictable,
                                        on_drop,
                                    )
                                }
                            }
                        } else if !is_non_contiguous_alias
                            && !is_contiguous_alias
                            && req_touches_physical
                            && let Some((slab_buf_id, slab_offset, slab_va)) = dev
                                .state
                                .uma_importer
                                .resolve_or_import_slab_with_va(resource_location, rd.width)
                        {
                            // Unaligned or overlapping static `MEM_PHYSICAL` placed buffer: coalesce
                            // onto a bounded zero-copy slab instead of falling back to `GuestVaSync`.
                            trace.backing = "buffer-uma-alias";
                            let on_drop = register_placed_buffer_drop_hook(
                                &dev.state.buffer_addrs,
                                resource_location,
                                rd.width,
                                None,
                            );
                            new_resource_with_aliased_host_import_and_drop_hook(
                                Arc::clone(&dev.state.host),
                                ResourceHandle::Buffer(slab_buf_id),
                                slab_offset,
                                rd,
                                D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                                D3D12_HEAP_FLAG_NONE,
                                MemoryClass::Upload,
                                resource_location,
                                &dev.state.upload_tracker,
                                slab_va as usize,
                                Arc::clone(&dev.state.uma_importer)
                                    as Arc<dyn std::any::Any + Send + Sync>,
                                Some(on_drop),
                            )
                        } else {
                            let buf_id = match dev.state.host.create_buffer(&upload_buf_desc) {
                                Ok(id) => id,
                                Err(error) => {
                                    trace.backing = "none";
                                    return fail_resource_create_host(
                                        &mut diag,
                                        "host_create_buffer_failed",
                                        error,
                                        map_resource_host_error(error),
                                    );
                                }
                            };
                            let use_transient_pinner = req_touches_physical
                                || import_touches_physical
                                || is_non_contiguous_alias;
                            let initial_bytes: Option<Vec<u8>> =
                                if is_committed_readable_guest_range(&query, effective_va, rd.width)
                                {
                                    if use_transient_pinner
                                        && let Some(pinner) = dev.state.memory_pinner.as_ref()
                                    {
                                        // Hold a short-lived transient pin across the initial snapshot
                                        // read and drop it BEFORE mapping/uploading to the host buffer.
                                        if let Some(transient_pin) = pinner
                                            .pin_readable(effective_va as usize, rd.width as usize)
                                        {
                                            let bytes = if is_committed_readable_guest_range(
                                                &query,
                                                effective_va,
                                                rd.width,
                                            ) {
                                                // SAFETY: `transient_pin` keeps
                                                // `[effective_va .. effective_va + rd.width)` committed
                                                // and CPU-readable, and
                                                // `is_committed_readable_guest_range` verified the span.
                                                let src = unsafe {
                                                    std::slice::from_raw_parts(
                                                        effective_va as usize as *const u8,
                                                        rd.width as usize,
                                                    )
                                                };
                                                Some(src.to_vec())
                                            } else {
                                                None
                                            };
                                            drop(transient_pin);
                                            bytes
                                        } else {
                                            None
                                        }
                                    } else {
                                        // SAFETY: `is_committed_readable_guest_range` verified that
                                        // `[effective_va .. effective_va + rd.width)` is committed,
                                        // CPU-readable, and fits in `usize`.
                                        let src = unsafe {
                                            std::slice::from_raw_parts(
                                                effective_va as usize as *const u8,
                                                rd.width as usize,
                                            )
                                        };
                                        // Snapshot once so `last_flushed` matches the exact bytes uploaded
                                        // to host even if the guest mutates `effective_va` concurrently.
                                        Some(src.to_vec())
                                    }
                                } else {
                                    None
                                };
                            let mut initial_snapshot = None;
                            if let Some(initial) = initial_bytes {
                                let mut mapped =
                                    match dev.state.host.map_buffer(buf_id, 0, rd.width) {
                                        Ok(m) => m,
                                        Err(error) => {
                                            dev.state.host.destroy_buffer(buf_id);
                                            trace.backing = "none";
                                            return fail_resource_create_host(
                                                &mut diag,
                                                "host_map_failed",
                                                error,
                                                map_resource_host_error(error),
                                            );
                                        }
                                    };
                                let write_res = mapped.write(0, &initial);
                                dev.state.host.unmap_buffer(mapped);
                                if let Err(error) = write_res {
                                    dev.state.host.destroy_buffer(buf_id);
                                    trace.backing = "none";
                                    return fail_resource_create_host(
                                        &mut diag,
                                        "host_write_failed",
                                        error,
                                        map_resource_host_error(error),
                                    );
                                }
                                initial_snapshot = Some(initial);
                            }
                            dev.state
                                .buffer_addrs
                                .insert(effective_va, rd.width, buf_id);
                            trace.backing = "buffer-upload-sync";
                            let transient_pinner = use_transient_pinner
                                .then(|| dev.state.memory_pinner.clone())
                                .flatten();
                            let guest_va_sync = match initial_snapshot {
                                Some(initial) => GuestVaSync::with_initial_and_transient_pinner(
                                    effective_va as usize,
                                    rd.width as usize,
                                    query,
                                    initial,
                                    transient_pinner,
                                ),
                                None => GuestVaSync::with_transient_pinner(
                                    effective_va as usize,
                                    rd.width as usize,
                                    query,
                                    transient_pinner,
                                ),
                            };
                            let on_drop = register_placed_buffer_drop_hook(
                                &dev.state.buffer_addrs,
                                resource_location,
                                rd.width,
                                Some(buf_id),
                            );
                            new_resource_with_guest_va_sync_and_drop_hook(
                                Arc::clone(&dev.state.host),
                                ResourceHandle::Buffer(buf_id),
                                rd,
                                D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                                D3D12_HEAP_FLAG_NONE,
                                MemoryClass::Upload,
                                resource_location,
                                &dev.state.upload_tracker,
                                guest_va_sync,
                                Some(on_drop),
                            )
                        }
                    }
                } else {
                    let buf_id = match dev.state.host.create_buffer(&buf_desc) {
                        Ok(id) => id,
                        Err(error) => {
                            trace.backing = "none";
                            return fail_resource_create_host(
                                &mut diag,
                                "host_create_buffer_failed",
                                error,
                                map_resource_host_error(error),
                            );
                        }
                    };
                    dev.state
                        .buffer_addrs
                        .insert(resource_location, rd.width, buf_id);
                    trace.backing = "buffer";
                    let on_drop = register_placed_buffer_drop_hook(
                        &dev.state.buffer_addrs,
                        resource_location,
                        rd.width,
                        Some(buf_id),
                    );
                    new_resource_with_drop_hook(
                        Arc::clone(&dev.state.host),
                        ResourceHandle::Buffer(buf_id),
                        rd,
                        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                        D3D12_HEAP_FLAG_NONE,
                        MemoryClass::Device,
                        resource_location,
                        &dev.state.upload_tracker,
                        on_drop,
                        Arc::clone(&dev.state.deferred_texture_reaper),
                    )
                }
            }
        }
        GantryResourceDesc::Texture(mut tex_desc, format) => {
            let maybe_xbox_backing = if !is_dual_depth_uav {
                dev.state
                    .virtual_allocation_query
                    .as_ref()
                    .cloned()
                    .and_then(|query| {
                        let layout = compute_xbox_texture_layout(&rd)?;
                        Some((query, layout))
                    })
            } else {
                None
            };
            if let Some((_, ref layout)) = maybe_xbox_backing
                && rd.mip_levels == 0
            {
                tex_desc.mip_levels = layout.mip_levels;
            }
            let tex_id = match dev.state.host.create_texture(&tex_desc) {
                Ok(id) => id,
                Err(error) => {
                    trace.backing = "none";
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_texture_failed",
                        error,
                        map_resource_host_error(error),
                    );
                }
            };
            let entry = TextureVaEntry {
                texture_id: tex_id,
                format,
                dimension: rd.dimension,
                width: u64::from(tex_desc.width),
                height: tex_desc.height,
                depth_or_array: if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                    tex_desc.depth as u16
                } else {
                    tex_desc.array_layers as u16
                },
                mip_levels: tex_desc.mip_levels as u16,
            };
            let texture_addrs = Arc::clone(&dev.state.texture_addrs);
            texture_addrs.insert(resource_location, entry);
            if is_dual_depth_uav {
                let dual = Arc::new(DualDepthUavState::new(
                    tex_id,
                    rd.format,
                    format,
                    rd.dimension,
                    tex_desc.width,
                    tex_desc.height,
                    tex_desc.array_layers,
                    tex_desc.mip_levels,
                    tex_desc.initial_state,
                ));
                let dual_registry = Arc::clone(&dev.state.dual_depth_uav_textures);
                dual_registry
                    .write()
                    .unwrap_or_else(|p| p.into_inner())
                    .insert(tex_id, Arc::clone(&dual));
                let on_drop: Box<dyn FnOnce() + Send + Sync> = Box::new(move || {
                    dual_registry
                        .write()
                        .unwrap_or_else(|p| p.into_inner())
                        .remove(&tex_id);
                    texture_addrs.remove(resource_location, tex_id);
                });
                trace.backing = "texture-dual-depth-uav";
                let res = new_resource_with_dual_depth_uav_and_reaper(
                    Arc::clone(&dev.state.host),
                    ResourceHandle::Texture { id: tex_id, format },
                    rd,
                    D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                    D3D12_HEAP_FLAG_NONE,
                    MemoryClass::Device,
                    resource_location,
                    &dev.state.upload_tracker,
                    dual,
                    on_drop,
                    Arc::clone(&dev.state.deferred_texture_reaper),
                );
                res.state
                    .inner
                    .set_tracked_texture_state(tex_desc.initial_state);
                res
            } else if let Some((query, layout)) = maybe_xbox_backing {
                let backing = Arc::new(
                    XboxTextureGuestBacking::new_with_reaper(
                        resource_location as usize,
                        layout,
                        query,
                        rd.format,
                        format,
                        tex_id,
                        tex_desc.initial_state,
                        Arc::clone(dev.state.upload_tracker.staging_reaper()),
                    )
                    .with_memory_pinner(dev.state.memory_pinner.clone()),
                );
                let allow_initial_upload = (rd.flags
                    & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                        | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
                    == 0;
                let track_pending_if_zero = (rd.flags
                    & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                        | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
                        | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
                    == 0;
                let _ = backing.upload_initial_or_mark_pending(
                    &dev.state.host,
                    allow_initial_upload,
                    track_pending_if_zero,
                );
                let initial_sub0_state = backing.tracked_state(0).unwrap_or(tex_desc.initial_state);
                let on_drop: Box<dyn FnOnce() + Send + Sync> = Box::new(move || {
                    texture_addrs.remove(resource_location, tex_id);
                });
                trace.backing = "texture-xbox-uma";
                let res = new_resource_with_xbox_texture_backing_and_reaper(
                    Arc::clone(&dev.state.host),
                    ResourceHandle::Texture { id: tex_id, format },
                    rd,
                    D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                    D3D12_HEAP_FLAG_NONE,
                    MemoryClass::Device,
                    resource_location,
                    &dev.state.upload_tracker,
                    backing,
                    on_drop,
                    Arc::clone(&dev.state.deferred_texture_reaper),
                );
                res.state
                    .inner
                    .set_tracked_texture_state(initial_sub0_state);
                res
            } else {
                let on_drop: Box<dyn FnOnce() + Send + Sync> = Box::new(move || {
                    texture_addrs.remove(resource_location, tex_id);
                });
                trace.backing = "texture";
                let res = new_resource_with_drop_hook(
                    Arc::clone(&dev.state.host),
                    ResourceHandle::Texture { id: tex_id, format },
                    rd,
                    D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                    D3D12_HEAP_FLAG_NONE,
                    MemoryClass::Device,
                    resource_location,
                    &dev.state.upload_tracker,
                    on_drop,
                    Arc::clone(&dev.state.deferred_texture_reaper),
                );
                res.state
                    .inner
                    .set_tracked_texture_state(tex_desc.initial_state);
                res
            }
        }
    };
    let hr = return_com_resource(res, riid_ptr, ppv_resource);
    if hr < 0 {
        return fail_resource_create(&mut diag, "com_qi_failed", hr);
    }
    hr
}

const _: () = {
    assert!(std::mem::size_of::<D3D12_RESOURCE_DESC1>() == 64);
    assert!(std::mem::offset_of!(D3D12_RESOURCE_DESC1, dimension) == 0);
    assert!(std::mem::offset_of!(D3D12_RESOURCE_DESC1, alignment) == 8);
    assert!(std::mem::offset_of!(D3D12_RESOURCE_DESC1, width) == 16);
    assert!(std::mem::offset_of!(D3D12_RESOURCE_DESC1, height) == 24);
    assert!(std::mem::offset_of!(D3D12_RESOURCE_DESC1, depth_or_array_size) == 28);
    assert!(std::mem::offset_of!(D3D12_RESOURCE_DESC1, mip_levels) == 30);
    assert!(std::mem::offset_of!(D3D12_RESOURCE_DESC1, format) == 32);
    assert!(std::mem::offset_of!(D3D12_RESOURCE_DESC1, sample_desc) == 36);
    assert!(std::mem::offset_of!(D3D12_RESOURCE_DESC1, layout) == 44);
    assert!(std::mem::offset_of!(D3D12_RESOURCE_DESC1, flags) == 48);
    assert!(std::mem::offset_of!(D3D12_RESOURCE_DESC1, sampler_feedback_mip_region) == 52);
    assert!(std::mem::size_of::<D3D12_MIP_REGION>() == 12);
    assert!(std::mem::offset_of!(D3D12_MIP_REGION, width) == 0);
    assert!(std::mem::offset_of!(D3D12_MIP_REGION, height) == 4);
    assert!(std::mem::offset_of!(D3D12_MIP_REGION, depth) == 8);
};

fn decode_resource_desc1(bytes: &[u8; 64]) -> D3D12_RESOURCE_DESC1 {
    D3D12_RESOURCE_DESC1 {
        dimension: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        alignment: u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]),
        width: u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]),
        height: u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]),
        depth_or_array_size: u16::from_le_bytes([bytes[28], bytes[29]]),
        mip_levels: u16::from_le_bytes([bytes[30], bytes[31]]),
        format: u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]),
        sample_desc: DXGI_SAMPLE_DESC {
            count: u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]),
            quality: u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]),
        },
        layout: u32::from_le_bytes([bytes[44], bytes[45], bytes[46], bytes[47]]),
        flags: u32::from_le_bytes([bytes[48], bytes[49], bytes[50], bytes[51]]),
        sampler_feedback_mip_region: D3D12_MIP_REGION {
            width: u32::from_le_bytes([bytes[52], bytes[53], bytes[54], bytes[55]]),
            height: u32::from_le_bytes([bytes[56], bytes[57], bytes[58], bytes[59]]),
            depth: u32::from_le_bytes([bytes[60], bytes[61], bytes[62], bytes[63]]),
        },
    }
}

/// Read the full 64-byte [`D3D12_RESOURCE_DESC1`] through the bounded readability probe
/// without any raw unguarded dereference.
fn read_resource_desc1_bounded(
    p_desc: *const D3D12_RESOURCE_DESC1,
) -> Option<D3D12_RESOURCE_DESC1> {
    let bytes = crate::placement::read_guest_bytes::<64>(p_desc as usize)?;
    Some(decode_resource_desc1(&bytes))
}

/// Classify a copied `D3D12_RESOURCE_DESC1::SamplerFeedbackMipRegion` tail.
///
/// - `None` (unreadable descriptor/tail range) -> `Err(E_INVALIDARG)` (ABI violation).
/// - Any nonzero `width`, `height`, or `depth` -> `Err(E_NOTIMPL)` (matches
///   `sampler_feedback_tier: 0`).
/// - All-zero tail -> `Ok(())`.
fn classify_desc1_sampler_feedback_tail(tail: Option<D3D12_MIP_REGION>) -> Result<(), HRESULT> {
    let Some(region) = tail else {
        return Err(E_INVALIDARG);
    };
    if region.width != 0 || region.height != 0 || region.depth != 0 {
        return Err(E_NOTIMPL);
    }
    Ok(())
}

struct XboxCreateCommittedResource3Trace {
    heap_properties: Option<D3D12_HEAP_PROPERTIES>,
    heap_flags: D3D12_HEAP_FLAGS,
    desc: Option<D3D12_RESOURCE_DESC>,
    layout: D3D12_BARRIER_LAYOUT,
    clear_present: bool,
    protected_present: bool,
    num_castable_formats: u32,
    riid: Option<GUID>,
    capability_probe: bool,
    backing: &'static str,
}

nyxia_guest_fn! {
/// Console-origin device discovery slot 127 (enhanced-barrier committed-resource creation).
///
/// Public `ID3D12Device10::CreateCommittedResource3` Win64 call shape:
/// `rcx = this`, `rdx = pHeapProperties`, `r8d = HeapFlags`, `r9 = pDesc`,
/// `[rsp+0x28] = InitialLayout`, `[rsp+0x30] = pOptimizedClearValue`,
/// `[rsp+0x38] = pProtectedSession`, `[rsp+0x40] = NumCastableFormats`,
/// `[rsp+0x48] = pCastableFormats`, `[rsp+0x50] = riidResource`,
/// `[rsp+0x58] = ppvResource`. The full 64-byte `D3D12_RESOURCE_DESC1` caller shape
/// (including the 12-byte `SamplerFeedbackMipRegion` tail at offsets `52..64`) is confirmed
/// by bounded live Xbox-origin verification recorded in
/// `designs/m8u-xbox-slot127-committed-plan.md` §14 (issue `#176`), superseding the earlier
/// 52-byte prefix-only guard. The descriptor is read through a bounded readability probe:
/// unreadable ranges return `E_INVALIDARG` and nonzero sampler-feedback tails return
/// `E_NOTIMPL` (matching `sampler_feedback_tier: 0`) before host mutation.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "win64" fn dev_xbox_create_committed_resource3(
    this: *mut c_void,
    p_heap_properties: usize,
    heap_flags: usize,
    p_desc: usize,
    initial_layout: usize,
    p_optimized_clear_value: usize,
    p_protected_session: usize,
    num_castable_formats: usize,
    p_castable_formats: usize,
    riid: usize,
    ppv_resource: usize,
) -> i32 {
    let heap_flags = heap_flags as D3D12_HEAP_FLAGS;
    let initial_layout = initial_layout as D3D12_BARRIER_LAYOUT;
    let num_castable_formats = num_castable_formats as u32;
    let mut trace = XboxCreateCommittedResource3Trace {
        heap_properties: None,
        heap_flags,
        desc: None,
        layout: initial_layout,
        clear_present: p_optimized_clear_value != 0,
        protected_present: p_protected_session != 0,
        num_castable_formats,
        riid: None,
        capability_probe: false,
        backing: "none",
    };
    // SAFETY: Same pointer contract as this thunk; validation happens inside the inner helper.
    let hr = unsafe {
        xbox_create_committed_resource3_inner(
            this,
            p_heap_properties as *const D3D12_HEAP_PROPERTIES,
            heap_flags,
            p_desc as *const D3D12_RESOURCE_DESC1,
            initial_layout,
            p_optimized_clear_value as *const c_void,
            p_protected_session as *mut c_void,
            num_castable_formats,
            p_castable_formats as *const DXGI_FORMAT,
            riid as *const GUID,
            ppv_resource as *mut *mut c_void,
            &mut trace,
        )
    };
    trace_xbox_create_committed_resource3(
        this,
        trace.heap_properties,
        trace.heap_flags,
        trace.desc,
        trace.layout,
        trace.clear_present,
        trace.protected_present,
        trace.num_castable_formats,
        trace.riid.as_ref(),
        trace.capability_probe,
        trace.backing,
        hr,
    );
    hr
}
}

#[allow(clippy::too_many_arguments)]
unsafe fn xbox_create_committed_resource3_inner(
    this: *mut c_void,
    p_heap_properties: *const D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial_layout: D3D12_BARRIER_LAYOUT,
    p_optimized_clear_value: *const c_void,
    p_protected_session: *mut c_void,
    num_castable_formats: u32,
    p_castable_formats: *const DXGI_FORMAT,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
    trace: &mut XboxCreateCommittedResource3Trace,
) -> HRESULT {
    let mut diag = CreateResourceFailureDiag::new("XboxCreateCommittedResource3", 127, "", S_OK);
    diag.initial = Some(ResourceInitialSpecDiag::Layout(initial_layout));
    diag.clear_present = !p_optimized_clear_value.is_null();
    diag.protected_present = !p_protected_session.is_null();
    diag.castable_formats = num_castable_formats;
    if !ppv_resource.is_null() {
        if (ppv_resource as usize) % align_of::<*mut c_void>() != 0 {
            return fail_resource_create(&mut diag, "invalid_out_ptr", E_INVALIDARG);
        }
        // SAFETY: Non-null, aligned out pointer; zeroed once before any other validation.
        unsafe { *ppv_resource = std::ptr::null_mut() };
    }
    if !is_active_device(this) {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        return fail_resource_create(&mut diag, "invalid_origin", E_INVALIDARG);
    }
    if p_heap_properties.is_null() || p_desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    // SAFETY: Non-null guest heap-properties pointer; copied once with an unaligned 20-byte read.
    let hp = unsafe { std::ptr::read_unaligned(p_heap_properties) };
    trace.heap_properties = Some(hp);
    diag.heap = Some(ResourceHeapDiag::Committed {
        props: hp,
        flags: heap_flags,
    });
    // Read the full 64-byte `D3D12_RESOURCE_DESC1` through the bounded readability probe;
    // unreadable descriptor/tail memory is an ABI violation (`E_INVALIDARG`).
    let Some(desc1) = read_resource_desc1_bounded(p_desc) else {
        let hr = classify_desc1_sampler_feedback_tail(None).unwrap_err();
        return fail_resource_create(&mut diag, "unreadable_desc1", hr);
    };
    let rd = desc1.prefix();
    trace.desc = Some(rd);
    diag.desc = Some(rd);
    let memory_class = match validate_committed_heap_properties(&hp) {
        Ok(class) => class,
        Err(hr) => return fail_resource_create(&mut diag, "invalid_heap_properties", hr),
    };
    diag.memory_class = Some(memory_class);
    if let Err(hr) = classify_committed_heap_flags(heap_flags) {
        return fail_resource_create(&mut diag, "invalid_heap_flags", hr);
    }
    let allowed_console_resource_flags = if dev.state.device_origin == DeviceOrigin::Xbox {
        XBOX_CONSOLE_RESOURCE_FLAGS_MASK
    } else {
        D3D12_RESOURCE_FLAG_NONE
    };
    if let Err(hr) = validate_committed_resource_shape(
        &rd,
        heap_flags,
        memory_class,
        allowed_console_resource_flags,
    ) {
        return fail_resource_create(&mut diag, "invalid_resource_shape", hr);
    }
    let initial_state = match validate_resource_barrier_layout(&rd, initial_layout) {
        Ok(state) => state,
        Err(hr) => return fail_resource_create(&mut diag, "invalid_barrier_layout", hr),
    };
    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER && !p_optimized_clear_value.is_null() {
        return fail_resource_create(&mut diag, "buffer_clear_value", E_INVALIDARG);
    }
    if let Err(hr) = classify_desc1_sampler_feedback_tail(Some(desc1.sampler_feedback_mip_region)) {
        return fail_resource_create(&mut diag, "unsupported_sampler_feedback_tail", hr);
    }
    if !p_protected_session.is_null() {
        return fail_resource_create(&mut diag, "protected_session_notimpl", E_NOTIMPL);
    }
    if num_castable_formats != 0 {
        if p_castable_formats.is_null() {
            return fail_resource_create(&mut diag, "castable_formats_null", E_INVALIDARG);
        }
        return fail_resource_create(&mut diag, "castable_formats_notimpl", E_NOTIMPL);
    }
    let gantry_desc =
        match d3d12_resource_desc_to_gantry_with_state(&rd, memory_class, initial_state) {
            Ok(desc) => desc,
            Err(hr) => return fail_resource_create(&mut diag, "desc_to_gantry_failed", hr),
        };
    if ppv_resource.is_null() {
        trace.capability_probe = true;
        return S_FALSE;
    }
    // Read `riidResource` exactly once after all pointer arguments have been validated.
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
    trace.riid = riid_copy;
    let riid_ptr: *const GUID = match riid_copy.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    let Some(base_footprint) = d3d12_committed_resource_footprint(&rd) else {
        return fail_resource_create(&mut diag, "footprint_overflow", E_OUTOFMEMORY);
    };
    let (xbox_tex_layout, footprint) =
        xbox_committed_texture_layout_and_footprint(dev.state.device_origin, &rd, base_footprint);
    diag.footprint_bytes = Some(footprint);
    let attributes = d3d12_guest_committed_resource_attributes(footprint);
    let allocator = dev.state.resource_allocator.as_ref();
    let (
        handle,
        gpu_address,
        buffer_registration,
        guest_allocation,
        xbox_backing,
        on_drop,
        initial_tex_state,
    ) = match gantry_desc {
        GantryResourceDesc::Buffer(buf_desc) => match create_committed_buffer_with_guest(
            &dev.state.host,
            allocator,
            &dev.state.deferred_texture_reaper,
            &dev.state.deferred_buffer_reaper,
            &dev.state.active_host_imports,
            dev.state.virtual_allocation_query.as_ref(),
            &buf_desc,
            footprint,
            attributes,
        ) {
            Ok((buf_id, guest)) => {
                let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
                trace.backing = "buffer";
                let buffer_addrs = Arc::clone(&dev.state.buffer_addrs);
                let on_drop: Box<dyn FnOnce() + Send + Sync> = Box::new(move || {
                    buffer_addrs.remove_by_id(buf_id);
                });
                (
                    ResourceHandle::Buffer(buf_id),
                    addr,
                    Some((addr, rd.width, buf_id)),
                    guest,
                    None,
                    Some(on_drop),
                    gantry_host_api::resource::ResourceState::Common,
                )
            }
            Err(CommittedBackingError::OutOfMemory) => {
                return fail_resource_create(&mut diag, "guest_alloc_oom", E_OUTOFMEMORY);
            }
            Err(CommittedBackingError::Host(error)) => {
                return fail_resource_create_host(
                    &mut diag,
                    "host_create_buffer_failed",
                    error,
                    map_resource_host_error(error),
                );
            }
        },
        GantryResourceDesc::Texture(mut tex_desc, format) => {
            if let Some(ref layout) = xbox_tex_layout
                && rd.mip_levels == 0
            {
                tex_desc.mip_levels = layout.mip_levels;
            }
            match create_committed_texture_with_guest(
                &dev.state.host,
                allocator,
                &dev.state.deferred_texture_reaper,
                &dev.state.deferred_buffer_reaper,
                &tex_desc,
                footprint,
                attributes,
            ) {
                Ok((tex_id, guest)) => {
                    let xbox_backing = build_committed_xbox_texture_backing(
                        guest.as_ref(),
                        xbox_tex_layout,
                        footprint,
                        &rd,
                        format,
                        tex_id,
                        tex_desc.initial_state,
                        dev.state.upload_tracker.staging_reaper(),
                    );
                    let (gpu_address, on_drop) = register_committed_xbox_texture_va(
                        &dev.state,
                        guest.as_ref(),
                        &rd,
                        &tex_desc,
                        format,
                        tex_id,
                    );
                    trace.backing = "texture";
                    (
                        ResourceHandle::Texture { id: tex_id, format },
                        gpu_address,
                        None,
                        guest,
                        xbox_backing,
                        on_drop,
                        tex_desc.initial_state,
                    )
                }
                Err(CommittedBackingError::OutOfMemory) => {
                    return fail_resource_create(&mut diag, "guest_alloc_oom", E_OUTOFMEMORY);
                }
                Err(CommittedBackingError::Host(error)) => {
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_texture_failed",
                        error,
                        map_resource_host_error(error),
                    );
                }
            }
        }
    };
    let res = new_resource_with_guest_allocation_and_xbox_texture_backing(
        Arc::clone(&dev.state.host),
        handle,
        rd,
        hp,
        heap_flags,
        memory_class,
        gpu_address,
        &dev.state.upload_tracker,
        false,
        guest_allocation,
        xbox_backing,
        on_drop,
        Arc::clone(&dev.state.deferred_texture_reaper),
    );
    res.state.inner.set_tracked_texture_state(initial_tex_state);
    let hr = return_com_resource(res, riid_ptr, ppv_resource);
    if hr == S_OK {
        if let Some((addr, size, buf_id)) = buffer_registration {
            dev.state.buffer_addrs.insert(addr, size, buf_id);
        }
    } else if hr < 0 {
        return fail_resource_create(&mut diag, "com_qi_failed", hr);
    }
    hr
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT_R8G8B8A8_UNORM};

    #[test]
    fn classify_desc1_sampler_feedback_tail_matrix() {
        assert_eq!(
            classify_desc1_sampler_feedback_tail(Some(D3D12_MIP_REGION {
                width: 0,
                height: 0,
                depth: 0,
            })),
            Ok(())
        );
        assert_eq!(
            classify_desc1_sampler_feedback_tail(None),
            Err(E_INVALIDARG)
        );
        for region in [
            D3D12_MIP_REGION {
                width: 1,
                height: 0,
                depth: 0,
            },
            D3D12_MIP_REGION {
                width: 0,
                height: 1,
                depth: 0,
            },
            D3D12_MIP_REGION {
                width: 0,
                height: 0,
                depth: 1,
            },
            D3D12_MIP_REGION {
                width: 4,
                height: 8,
                depth: 2,
            },
        ] {
            assert_eq!(
                classify_desc1_sampler_feedback_tail(Some(region)),
                Err(E_NOTIMPL),
                "nonzero tail {region:?} must return E_NOTIMPL"
            );
        }
    }

    #[test]
    fn decode_resource_desc1_roundtrips_all_fields_ignoring_internal_padding() {
        let expected = D3D12_RESOURCE_DESC1 {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 65_536,
            width: 1920,
            height: 1080,
            depth_or_array_size: 2,
            mip_levels: 4,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 4,
                quality: 1,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | XBOX_CONSOLE_RESOURCE_FLAGS_MASK,
            sampler_feedback_mip_region: D3D12_MIP_REGION {
                width: 16,
                height: 32,
                depth: 1,
            },
        };
        let mut raw = [0xAAu8; 64];
        // SAFETY: Copy the initialized fields of `expected` into `raw` and poison bytes 4..8.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&expected as *const D3D12_RESOURCE_DESC1).cast::<u8>(),
                raw.as_mut_ptr(),
                64,
            );
        }
        raw[4..8].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        assert_eq!(decode_resource_desc1(&raw), expected);
    }

    #[test]
    fn read_resource_desc1_bounded_reads_stack_desc_and_rejects_null() {
        let expected = D3D12_RESOURCE_DESC1::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            64,
            64,
            D3D12_RESOURCE_FLAG_NONE,
        );
        assert_eq!(read_resource_desc1_bounded(&expected), Some(expected));
        assert_eq!(read_resource_desc1_bounded(std::ptr::null()), None);
    }

    #[test]
    fn slot127_emits_privacy_safe_diagnostic_stages_for_nonzero_and_unreadable_desc1() {
        use crate::device::create_device_with_callbacks_and_origin;
        use crate::trace::with_captured_create_resource_failures;
        use crate::types::{D3D12_BARRIER_LAYOUT_COMMON, D3D12_HEAP_PROPERTIES};
        use gantry_host_api::mock::MockHost;

        let host = Arc::new(MockHost::new());
        let dev = create_device_with_callbacks_and_origin(
            host,
            None,
            None,
            None,
            None,
            None,
            DeviceOrigin::Xbox,
        );
        let this = dev.as_ptr() as *mut c_void;
        let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let mut nonzero_desc1 = D3D12_RESOURCE_DESC1::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            64,
            64,
            D3D12_RESOURCE_FLAG_NONE,
        );
        nonzero_desc1.sampler_feedback_mip_region = D3D12_MIP_REGION {
            width: 0x1234_5678,
            height: 0,
            depth: 0,
        };

        let (_, diags) = with_captured_create_resource_failures(|| {
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr_nonzero = unsafe {
                dev_xbox_create_committed_resource3(
                    this,
                    &hp as *const D3D12_HEAP_PROPERTIES as usize,
                    D3D12_HEAP_FLAG_NONE as usize,
                    &nonzero_desc1 as *const D3D12_RESOURCE_DESC1 as usize,
                    D3D12_BARRIER_LAYOUT_COMMON as usize,
                    0,
                    0,
                    0,
                    0,
                    0,
                    &mut out as *mut *mut c_void as usize,
                )
            };
            assert_eq!(hr_nonzero, E_NOTIMPL);
            assert!(out.is_null());

            let mut out2: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr_unreadable = unsafe {
                dev_xbox_create_committed_resource3(
                    this,
                    &hp as *const D3D12_HEAP_PROPERTIES as usize,
                    D3D12_HEAP_FLAG_NONE as usize,
                    0x1000usize,
                    D3D12_BARRIER_LAYOUT_COMMON as usize,
                    0,
                    0,
                    0,
                    0,
                    0,
                    &mut out2 as *mut *mut c_void as usize,
                )
            };
            assert_eq!(hr_unreadable, E_INVALIDARG);
            assert!(out2.is_null());
        });

        assert_eq!(diags.len(), 2);
        assert_eq!(diags[0].slot, 127);
        assert_eq!(diags[0].stage, "unsupported_sampler_feedback_tail");
        assert_eq!(diags[0].hr, E_NOTIMPL);
        let diag0_text = format!("{:?}", diags[0]);
        assert!(!diag0_text.contains("305419896"));
        assert!(!diag0_text.contains("12345678"));

        assert_eq!(diags[1].slot, 127);
        assert_eq!(diags[1].stage, "unreadable_desc1");
        assert_eq!(diags[1].hr, E_INVALIDARG);
    }
}
