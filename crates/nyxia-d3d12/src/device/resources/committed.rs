//! Committed resource creation and guest backing helpers.

use crate::com::{
    E_FAIL, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, GUID, HRESULT, S_FALSE, S_OK,
};
use crate::exports::{
    GuestAllocationOutcome, GuestResourceAllocator, GuestVirtualAllocation,
    VirtualAllocationQueryCallback,
};
use crate::resource::{
    DeferredBufferReaper, DeferredTextureReaper, GuestAllocation, ResourceHandle,
    XboxTextureGuestBacking, XboxTextureLayout, XboxTextureStagingReaper,
    compute_xbox_texture_layout, new_resource_with_guest_allocation_and_xbox_texture_backing,
};
use crate::trace::{
    CreateResourceFailureDiag, InlineTextureResidencyTelemetry, ResourceHeapDiag,
    ResourceInitialSpecDiag, trace_device_slot,
};
use crate::types::{
    D3D12_BARRIER_LAYOUT, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, D3D12_HEAP_FLAGS,
    D3D12_HEAP_PROPERTIES, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATES, DXGI_FORMAT, d3d12_committed_resource_footprint,
    d3d12_guest_committed_resource_attributes, d3d12_state_to_gantry,
};
use gantry_host_api::resource::{BufferDesc, Format, MemoryClass, ResourceState, TextureDesc};
use gantry_host_api::{BufferId, GpuError, HostGpu, TextureId};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::Arc;

use super::super::sync::console_texture_bytes;
use super::super::{
    DeviceOrigin, DeviceState, ID3D12Device, TextureVaEntry, is_active_device, return_com_resource,
};
use super::{
    GantryResourceDesc, InitialResourceSpec, classify_committed_heap_flags,
    d3d12_resource_desc_to_gantry, d3d12_resource_desc_to_gantry_with_state, fail_resource_create,
    fail_resource_create_host, map_resource_host_error, read_and_validate_desc1,
    retry_after_reclaim, validate_committed_heap_properties, validate_committed_resource_shape,
    validate_resource_barrier_layout, with_resolved_mip_levels,
};

/// Failure of committed-resource host/guest backing before any `ResourceInner` exists.
pub(in crate::device) enum CommittedBackingError {
    /// Guest allocator failed or returned an unusable zero address.
    OutOfMemory,
    /// Host resource creation or fallback creation failed with the underlying error.
    Host(GpuError),
}

impl CommittedBackingError {
    /// The host had no memory, as opposed to the guest allocator.
    pub(in crate::device) fn host_out_of_memory(&self) -> bool {
        matches!(self, Self::Host(GpuError::OutOfMemory))
    }
}

fn committed_buffer_import_eligible(
    host: &Arc<dyn HostGpu>,
    buf_desc: &BufferDesc,
    address: usize,
    footprint: u64,
) -> bool {
    // Host memory import is backed by host-visible/upload memory in the host backend, not
    // device-local VRAM. Only committed buffers on CPU-visible heaps (UPLOAD/READBACK)
    // semantically expect host memory; DEFAULT/device-local buffers must keep normal
    // device-local host allocations to preserve GPU locality and bandwidth.
    if !buf_desc.memory.is_host_visible() {
        return false;
    }
    let Some(alignment) = host.host_memory_import_alignment() else {
        return false;
    };
    if alignment == 0 || address == 0 || footprint < buf_desc.size {
        return false;
    }
    let Ok(address_u64) = u64::try_from(address) else {
        return false;
    };
    address_u64 % alignment == 0 && footprint % alignment == 0
}

fn drain_reapers_for_oom(
    host: &dyn HostGpu,
    deferred_texture_reaper: &DeferredTextureReaper,
    deferred_buffer_reaper: &DeferredBufferReaper,
) -> bool {
    let drained_buffers = deferred_buffer_reaper.drain_live_for_oom(host);
    let drained_textures = deferred_texture_reaper.drain_live_for_oom(host);
    drained_buffers || drained_textures
}

/// The guest allocation comes first and is kept while a refused host creation is tried again, so
/// that nothing else can take its place in between.
pub(in crate::device) fn create_committed_buffer_with_guest(
    state: &DeviceState,
    allocator: Option<&Arc<dyn GuestResourceAllocator>>,
    buf_desc: &BufferDesc,
    footprint: u64,
    attributes: u64,
) -> Result<(BufferId, Option<GuestAllocation>), CommittedBackingError> {
    let host = &state.host;
    let deferred_texture_reaper = &state.deferred_texture_reaper;
    let deferred_buffer_reaper = &state.deferred_buffer_reaper;
    let active_host_imports = &state.active_host_imports;
    let virtual_allocation_query = state.virtual_allocation_query.as_ref();
    let create_host_buf = || {
        let created = retry_after_reclaim(
            state,
            buf_desc.memory,
            |error| matches!(error, GpuError::OutOfMemory),
            || match host.create_buffer(buf_desc) {
                Ok(id) => Ok(id),
                Err(GpuError::OutOfMemory)
                    if drain_reapers_for_oom(
                        host.as_ref(),
                        deferred_texture_reaper,
                        deferred_buffer_reaper,
                    ) =>
                {
                    host.create_buffer(buf_desc)
                }
                Err(err) => Err(err),
            },
        );
        if let Ok(id) = created {
            deferred_buffer_reaper.note_live_buffer(host.as_ref(), id, buf_desc.size);
        }
        created
    };
    let Some(allocator) = allocator else {
        return create_host_buf()
            .map(|id| (id, None))
            .map_err(CommittedBackingError::Host);
    };
    let size = usize::try_from(footprint).map_err(|_| CommittedBackingError::OutOfMemory)?;
    let outcome = match allocator.allocate(size, attributes) {
        GuestAllocationOutcome::Failed
            if drain_reapers_for_oom(
                host.as_ref(),
                deferred_texture_reaper,
                deferred_buffer_reaper,
            ) =>
        {
            allocator.allocate(size, attributes)
        }
        other => other,
    };
    match outcome {
        GuestAllocationOutcome::Skipped => create_host_buf()
            .map(|id| (id, None))
            .map_err(CommittedBackingError::Host),
        GuestAllocationOutcome::Failed => Err(CommittedBackingError::OutOfMemory),
        GuestAllocationOutcome::Allocated(address) if address != 0 => {
            // Keep `#687`'s `!touches_physical` guard for committed buffers because
            // `GuestAllocation` registers no kernel pin (so a subsequent remap could otherwise
            // succeed while a zero-copy import still aliases the old VA).
            let touches_physical = virtual_allocation_query.is_some_and(|q| {
                crate::resource::range_touches_physical_allocation(q, address as u64, footprint)
            });
            let (host_result, import_range) = if !touches_physical
                && committed_buffer_import_eligible(host, buf_desc, address, footprint)
                && let Some(range_guard) = active_host_imports.try_reserve(address, size)
            {
                let import_desc = BufferDesc {
                    size: footprint,
                    ..*buf_desc
                };
                // SAFETY: `address` was returned by the guest resource allocator for this
                // footprint-sized committed guest allocation and stays valid through the
                // paired free after `destroy_buffer` and device quiescence; `range_guard`
                // reserves `[address .. address + size)` against overlapping live host
                // imports across the device (leaked via `mem::forget` if `wait_idle()` fails),
                // `address` and `footprint` are multiples of the host import alignment,
                // host/device access is externally synchronized through the resource's
                // Map/submit lifecycle, and only CPU-visible Upload/Readback heaps reach this
                // import path (DEFAULT stays on device-local host allocations).
                match unsafe { host.import_host_buffer(&import_desc, address) } {
                    Ok(id) => {
                        deferred_buffer_reaper.note_live_buffer(
                            host.as_ref(),
                            id,
                            import_desc.size,
                        );
                        let mut range_guard = range_guard;
                        range_guard.mark_guest_import();
                        (Ok(id), Some(range_guard))
                    }
                    Err(_) => {
                        drop(range_guard);
                        (create_host_buf(), None)
                    }
                }
            } else {
                (create_host_buf(), None)
            };
            match host_result {
                Ok(buf_id) => {
                    let allocation = match import_range {
                        Some(range_guard) => GuestAllocation::new_imported(
                            Arc::clone(allocator),
                            address,
                            attributes,
                            range_guard,
                        ),
                        None => {
                            GuestAllocation::new(Arc::clone(allocator), address, attributes, false)
                        }
                    };
                    Ok((buf_id, Some(allocation)))
                }
                Err(error) => {
                    drop(import_range);
                    allocator.free(address, attributes);
                    Err(CommittedBackingError::Host(error))
                }
            }
        }
        GuestAllocationOutcome::Allocated(_) => Err(CommittedBackingError::OutOfMemory),
    }
}

/// Compute optional Xbox texture layout metadata and enlarged committed footprint.
///
/// Windows-origin devices keep the original footprint. On an Xbox-origin device the textures
/// that [`console_texture_bytes`] covers take that size; every other resource keeps the original
/// footprint. Where there is a `layout`, the footprint covers `layout.total_size`.
pub(in crate::device) fn xbox_committed_texture_layout_and_footprint(
    origin: DeviceOrigin,
    rd: &D3D12_RESOURCE_DESC,
    footprint: u64,
) -> (Option<XboxTextureLayout>, u64) {
    if origin != DeviceOrigin::Xbox {
        return (None, footprint);
    }
    // Take from the guest what the allocation queries state for the same descriptor.
    let footprint = console_texture_bytes(rd)
        .and_then(|bytes| {
            bytes.checked_next_multiple_of(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT)
        })
        .unwrap_or(footprint);
    let Some(layout) = compute_xbox_texture_layout(rd) else {
        return (None, footprint);
    };
    let effective = footprint.max(layout.total_size as u64);
    (Some(layout), effective)
}

/// Build an owned-range query callback confirming `[base .. base + alloc_size)` is committed and
/// CPU-readable.
///
/// Committed `GuestAllocation`s from `XMemAlloc` can be satisfied by the host heap or standalone
/// OS virtual reservations absent from `KernelContext::allocations`, so bounds checks validate
/// directly against the owned allocation range.
pub(in crate::device) fn owned_committed_allocation_query(
    base: usize,
    alloc_size: usize,
) -> VirtualAllocationQueryCallback {
    const PAGE_READWRITE: u32 = 0x04;
    let end = base.checked_add(alloc_size);
    Arc::new(move |addr: usize| {
        let Some(end) = end else {
            return None;
        };
        if base == 0 || alloc_size == 0 || addr < base || addr >= end {
            return None;
        }
        Some(GuestVirtualAllocation {
            allocation_base: base,
            allocation_size: alloc_size,
            region_base: base,
            region_size: alloc_size,
            committed: true,
            protection: PAGE_READWRITE,
            is_physical: false,
        })
    })
}

/// Attach an [`XboxTextureGuestBacking`] to a committed Xbox color texture backed by an owned
/// [`GuestAllocation`] covering at least `layout.total_size` bytes.
///
/// The owned [`GuestAllocation`] is retained by `ResourceInner` / `RetiredTexture` until after
/// `XboxTextureGuestBacking::mark_destroyed` + `destroy_host_resources` complete, and may reside
/// on the host heap outside `KernelContext::virtual_memory`, so `memory_pinner` stays `None`.
#[allow(clippy::too_many_arguments)]
pub(in crate::device) fn build_committed_xbox_texture_backing(
    guest: Option<&GuestAllocation>,
    layout: Option<XboxTextureLayout>,
    alloc_size: u64,
    rd: &D3D12_RESOURCE_DESC,
    format: Format,
    tex_id: TextureId,
    initial_state: ResourceState,
    reaper: &Arc<XboxTextureStagingReaper>,
    telemetry: Arc<InlineTextureResidencyTelemetry>,
) -> Option<Arc<XboxTextureGuestBacking>> {
    let guest = guest?;
    let layout = layout?;
    let alloc_size_usize = usize::try_from(alloc_size).ok()?;
    if alloc_size_usize < layout.total_size {
        return None;
    }
    let query = owned_committed_allocation_query(guest.address, alloc_size_usize);
    Some(Arc::new(
        XboxTextureGuestBacking::new_with_reaper(
            guest.address,
            layout,
            query,
            rd.format,
            format,
            tex_id,
            initial_state,
            Arc::clone(reaper),
        )
        .with_telemetry(telemetry),
    ))
}

/// Register an Xbox-origin committed texture's guest VA in `dev.texture_addrs` and return
/// `(gpu_address, on_drop)` where `on_drop` removes `(gpu_address, tex_id)` before host
/// texture destruction and guest allocation release.
///
/// Returns `(0, None)` on Windows-origin devices or whenever no non-zero guest allocation backs
/// the texture.
pub(in crate::device) fn register_committed_xbox_texture_va(
    dev: &DeviceState,
    guest: Option<&GuestAllocation>,
    rd: &D3D12_RESOURCE_DESC,
    tex_desc: &TextureDesc,
    format: Format,
    tex_id: TextureId,
) -> (u64, Option<Box<dyn FnOnce() + Send + Sync>>) {
    if dev.device_origin != DeviceOrigin::Xbox {
        return (0, None);
    }
    let Some(guest_va) = guest.map(|g| g.address as u64).filter(|&addr| addr != 0) else {
        return (0, None);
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
    let texture_addrs = Arc::clone(&dev.texture_addrs);
    texture_addrs.insert(guest_va, entry);
    let on_drop: Box<dyn FnOnce() + Send + Sync> = Box::new(move || {
        texture_addrs.remove(guest_va, tex_id);
    });
    (guest_va, Some(on_drop))
}

#[allow(clippy::too_many_arguments)]
pub(in crate::device) fn create_committed_texture_with_guest(
    host: &Arc<dyn HostGpu>,
    allocator: Option<&Arc<dyn GuestResourceAllocator>>,
    deferred_texture_reaper: &DeferredTextureReaper,
    deferred_buffer_reaper: &DeferredBufferReaper,
    tex_desc: &TextureDesc,
    footprint: u64,
    attributes: u64,
) -> Result<(TextureId, Option<GuestAllocation>), CommittedBackingError> {
    let tex_id = match host.create_texture(tex_desc) {
        Ok(id) => id,
        Err(GpuError::OutOfMemory)
            if drain_reapers_for_oom(
                host.as_ref(),
                deferred_texture_reaper,
                deferred_buffer_reaper,
            ) =>
        {
            host.create_texture(tex_desc)
                .map_err(CommittedBackingError::Host)?
        }
        Err(err) => return Err(CommittedBackingError::Host(err)),
    };
    let Some(allocator) = allocator else {
        return Ok((tex_id, None));
    };
    let Ok(size) = usize::try_from(footprint) else {
        host.destroy_texture(tex_id);
        return Err(CommittedBackingError::OutOfMemory);
    };
    let outcome = match allocator.allocate(size, attributes) {
        GuestAllocationOutcome::Failed
            if drain_reapers_for_oom(
                host.as_ref(),
                deferred_texture_reaper,
                deferred_buffer_reaper,
            ) =>
        {
            allocator.allocate(size, attributes)
        }
        other => other,
    };
    match outcome {
        GuestAllocationOutcome::Skipped => Ok((tex_id, None)),
        GuestAllocationOutcome::Failed => {
            host.destroy_texture(tex_id);
            Err(CommittedBackingError::OutOfMemory)
        }
        GuestAllocationOutcome::Allocated(address) if address != 0 => Ok((
            tex_id,
            Some(GuestAllocation::new(
                Arc::clone(allocator),
                address,
                attributes,
                false,
            )),
        )),
        GuestAllocationOutcome::Allocated(_) => {
            host.destroy_texture(tex_id);
            Err(CommittedBackingError::OutOfMemory)
        }
    }
}

nyxia_guest_fn! {
pub(in crate::device) unsafe extern "win64" fn dev_create_committed_resource(
    this: *mut c_void,
    heap_properties: *const D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    desc: *const D3D12_RESOURCE_DESC,
    initial_resource_state: D3D12_RESOURCE_STATES,
    optimized_clear_value: *const c_void,
    riid: *const GUID,
    pp_resource: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(27, "CreateCommittedResource", this);
    let mut diag = CreateResourceFailureDiag::new("CreateCommittedResource", 27, "", S_OK);
    diag.initial = Some(ResourceInitialSpecDiag::State(initial_resource_state));
    diag.clear_present = !optimized_clear_value.is_null();
    if pp_resource.is_null() {
        return fail_resource_create(&mut diag, "invalid_out_ptr", E_POINTER);
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_resource = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    };
    if heap_properties.is_null() || desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    // SAFETY: Checked non-null.
    let hp = unsafe { *heap_properties };
    // SAFETY: Checked non-null.
    let rd = unsafe { *desc };
    diag.heap = Some(ResourceHeapDiag::Committed {
        props: hp,
        flags: heap_flags,
    });
    diag.desc = Some(rd);
    let Some(memory_class) = hp.to_memory_class() else {
        return fail_resource_create(&mut diag, "invalid_heap_properties", E_INVALIDARG);
    };
    diag.memory_class = Some(memory_class);

    let gantry_desc = match d3d12_resource_desc_to_gantry(&rd, memory_class, initial_resource_state)
    {
        Ok(d) => d,
        Err(hr) => return fail_resource_create(&mut diag, "desc_to_gantry_failed", hr),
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
        GantryResourceDesc::Buffer(buf_desc) => {
            match create_committed_buffer_with_guest(
                &dev.state,
                allocator,
                &buf_desc,
                footprint,
                attributes,
            ) {
                Ok((buf_id, guest)) => {
                    let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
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
                        E_FAIL,
                    );
                }
            }
        }
        GantryResourceDesc::Texture(mut tex_desc, format) => {
            if let Some(ref layout) = xbox_tex_layout
                && rd.mip_levels == 0
            {
                tex_desc.mip_levels = layout.mip_levels;
            }
            match retry_after_reclaim(
                &dev.state,
                MemoryClass::Device,
                CommittedBackingError::host_out_of_memory,
                || {
                    create_committed_texture_with_guest(
                        &dev.state.host,
                        allocator,
                        &dev.state.deferred_texture_reaper,
                        &dev.state.deferred_buffer_reaper,
                        &tex_desc,
                        footprint,
                        attributes,
                    )
                },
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
                        dev.state.xbox_inline_textures.shared_telemetry(),
                    );
                    let (gpu_address, on_drop) = register_committed_xbox_texture_va(
                        &dev.state,
                        guest.as_ref(),
                        &rd,
                        &tex_desc,
                        format,
                        tex_id,
                    );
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
                        E_FAIL,
                    );
                }
            }
        }
    };

    let res = new_resource_with_guest_allocation_and_xbox_texture_backing(
        Arc::clone(&dev.state.host),
        handle,
        with_resolved_mip_levels(rd),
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
    res.state
        .inner
        .set_tracked_texture_state(initial_tex_state);
    let hr = return_com_resource(this, res, riid, pp_resource);
    if hr == S_OK
        && let Some((addr, width, buf_id)) = buffer_registration
    {
        dev.state.buffer_addrs.insert(addr, width, buf_id);
    } else if hr < 0 {
        return fail_resource_create(&mut diag, "com_qi_failed", hr);
    }
    hr
}
}

nyxia_guest_fn! {
/// `ID3D12Device8::CreateCommittedResource2` (slot 69).
pub(in crate::device) unsafe extern "win64" fn dev_create_committed_resource2(
    this: *mut c_void,
    p_heap_properties: *const D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial_resource_state: D3D12_RESOURCE_STATES,
    p_optimized_clear_value: *const c_void,
    p_protected_session: *mut c_void,
    riid_resource: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(69, "CreateCommittedResource2", this);
    // SAFETY: Caller passes public Win64 `CreateCommittedResource2` arguments.
    unsafe {
        create_committed_resource_public_inner(
            "CreateCommittedResource2",
            69,
            this,
            p_heap_properties,
            heap_flags,
            p_desc,
            InitialResourceSpec::State(initial_resource_state),
            p_optimized_clear_value,
            p_protected_session,
            0,
            std::ptr::null(),
            riid_resource,
            ppv_resource,
        )
    }
}
}

nyxia_guest_fn! {
/// `ID3D12Device10::CreateCommittedResource3` (slot 76).
pub(in crate::device) unsafe extern "win64" fn dev_create_committed_resource3(
    this: *mut c_void,
    p_heap_properties: *const D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial_layout: D3D12_BARRIER_LAYOUT,
    p_optimized_clear_value: *const c_void,
    p_protected_session: *mut c_void,
    num_castable_formats: usize,
    p_castable_formats: *const DXGI_FORMAT,
    riid_resource: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(76, "CreateCommittedResource3", this);
    // A `UINT` argument: the upper half of its stack word is not defined.
    let num_castable_formats = num_castable_formats as u32;
    // SAFETY: Caller passes public Win64 `CreateCommittedResource3` arguments.
    unsafe {
        create_committed_resource_public_inner(
            "CreateCommittedResource3",
            76,
            this,
            p_heap_properties,
            heap_flags,
            p_desc,
            InitialResourceSpec::Layout(initial_layout),
            p_optimized_clear_value,
            p_protected_session,
            num_castable_formats,
            p_castable_formats,
            riid_resource,
            ppv_resource,
        )
    }
}
}

#[allow(clippy::too_many_arguments)]
unsafe fn create_committed_resource_public_inner(
    method: &'static str,
    slot: u32,
    this: *mut c_void,
    p_heap_properties: *const D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial: InitialResourceSpec,
    p_optimized_clear_value: *const c_void,
    p_protected_session: *mut c_void,
    num_castable_formats: u32,
    p_castable_formats: *const DXGI_FORMAT,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    let mut diag = CreateResourceFailureDiag::new(method, slot, "", S_OK);
    diag.initial = Some(match initial {
        InitialResourceSpec::State(state) => ResourceInitialSpecDiag::State(state),
        InitialResourceSpec::Layout(layout) => ResourceInitialSpecDiag::Layout(layout),
    });
    diag.clear_present = !p_optimized_clear_value.is_null();
    diag.protected_present = !p_protected_session.is_null();
    diag.castable_formats = num_castable_formats;
    if !ppv_resource.is_null() {
        if !(ppv_resource as usize).is_multiple_of(align_of::<*mut c_void>()) {
            return fail_resource_create(&mut diag, "invalid_out_ptr", E_INVALIDARG);
        }
        // SAFETY: Non-null, aligned out pointer; zeroed once before any fallible validation.
        unsafe { *ppv_resource = std::ptr::null_mut() };
    }
    if !is_active_device(this) {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    };
    if p_heap_properties.is_null() || p_desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    // SAFETY: Non-null guest heap-properties pointer; copied once with an unaligned read.
    let hp = unsafe { std::ptr::read_unaligned(p_heap_properties) };
    diag.heap = Some(ResourceHeapDiag::Committed {
        props: hp,
        flags: heap_flags,
    });
    // SAFETY: Non-null public `D3D12_RESOURCE_DESC1` pointer.
    let rd = match unsafe { read_and_validate_desc1(p_desc, &mut diag) } {
        Ok(desc) => desc,
        Err(hr) => return fail_resource_create(&mut diag, "invalid_desc1", hr),
    };
    let memory_class = match validate_committed_heap_properties(&hp) {
        Ok(class) => class,
        Err(hr) => return fail_resource_create(&mut diag, "invalid_heap_properties", hr),
    };
    diag.memory_class = Some(memory_class);
    if let Err(hr) = classify_committed_heap_flags(heap_flags) {
        return fail_resource_create(&mut diag, "invalid_heap_flags", hr);
    }
    // Public slots 69 and 76 strictly forbid console-only resource flag bits.
    if let Err(hr) =
        validate_committed_resource_shape(&rd, heap_flags, memory_class, D3D12_RESOURCE_FLAG_NONE)
    {
        return fail_resource_create(&mut diag, "invalid_resource_shape", hr);
    }
    let initial_state = match initial {
        InitialResourceSpec::State(state) => d3d12_state_to_gantry(state),
        InitialResourceSpec::Layout(layout) => {
            match validate_resource_barrier_layout(&rd, layout) {
                Ok(state) => state,
                Err(hr) => return fail_resource_create(&mut diag, "invalid_barrier_layout", hr),
            }
        }
    };
    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER && !p_optimized_clear_value.is_null() {
        return fail_resource_create(&mut diag, "buffer_clear_value", E_INVALIDARG);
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
        return S_FALSE;
    }
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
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
            &dev.state, allocator, &buf_desc, footprint, attributes,
        ) {
            Ok((buf_id, guest)) => {
                let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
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
            match retry_after_reclaim(
                &dev.state,
                MemoryClass::Device,
                CommittedBackingError::host_out_of_memory,
                || {
                    create_committed_texture_with_guest(
                        &dev.state.host,
                        allocator,
                        &dev.state.deferred_texture_reaper,
                        &dev.state.deferred_buffer_reaper,
                        &tex_desc,
                        footprint,
                        attributes,
                    )
                },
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
                        dev.state.xbox_inline_textures.shared_telemetry(),
                    );
                    let (gpu_address, on_drop) = register_committed_xbox_texture_va(
                        &dev.state,
                        guest.as_ref(),
                        &rd,
                        &tex_desc,
                        format,
                        tex_id,
                    );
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
        with_resolved_mip_levels(rd),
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
    let hr = return_com_resource(this, res, riid_ptr, ppv_resource);
    if hr == S_OK
        && let Some((addr, size, buf_id)) = buffer_registration
    {
        dev.state.buffer_addrs.insert(addr, size, buf_id);
    } else if hr < 0 {
        return fail_resource_create(&mut diag, "com_qi_failed", hr);
    }
    hr
}
