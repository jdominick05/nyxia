//! Reserved resources, memory heaps, and existing-address heap opening.

use crate::com::{
    E_FAIL, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, GUID, HRESULT, S_FALSE, S_OK,
};
use crate::device::return_device_child;
use crate::heap::new_memory_heap;
use crate::resource::{ResourceHandle, new_reserved_resource_with_reaper_and_drop_hook};
use crate::trace::{
    CreateResourceFailureDiag, ResourceInitialSpecDiag, trace_create_reserved_resource2,
    trace_device_slot, trace_open_existing_heap_from_address,
};
use crate::types::{
    D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
    D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_FLAG_SHARED, D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT, D3D12_MEMORY_POOL_L0, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, DXGI_FORMAT,
    DXGI_FORMAT_UNKNOWN, dxgi_resource_to_format,
};
use gantry_host_api::GpuError;
use gantry_host_api::resource::{MemoryClass, MemoryHeapDesc};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::Arc;

use super::super::{ID3D12Device, is_active_device, return_com_resource};
use super::{
    GantryResourceDesc, PUBLIC_RESOURCE_FLAGS_MASK, UNSUPPORTED_RESOURCE_FLAGS_MASK,
    d3d12_resource_desc_to_gantry_with_state, fail_resource_create, fail_resource_create_host,
    map_resource_host_error, retry_after_reclaim, validate_resource_barrier_layout,
    with_resolved_mip_levels,
};

struct CreateReservedResource2Trace {
    desc: Option<D3D12_RESOURCE_DESC>,
    layout: D3D12_BARRIER_LAYOUT,
    clear_present: bool,
    protected_present: bool,
    num_castable_formats: u32,
    riid: Option<GUID>,
    capability_probe: bool,
    backing: &'static str,
}

fn validate_reserved_resource_shape(rd: &D3D12_RESOURCE_DESC) -> Result<(), HRESULT> {
    if rd.flags & !PUBLIC_RESOURCE_FLAGS_MASK != 0 {
        return Err(E_INVALIDARG);
    }
    if rd.flags & UNSUPPORTED_RESOURCE_FLAGS_MASK != 0 {
        return Err(E_NOTIMPL);
    }
    if rd.alignment != 0 && rd.alignment != D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT {
        return Err(E_INVALIDARG);
    }
    match rd.dimension {
        D3D12_RESOURCE_DIMENSION_BUFFER => {
            if rd.width == 0
                || rd.height != 1
                || rd.depth_or_array_size != 1
                || rd.mip_levels != 1
                || rd.format != DXGI_FORMAT_UNKNOWN
                || rd.sample_desc.count != 1
                || rd.sample_desc.quality != 0
                || rd.layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR
            {
                return Err(E_INVALIDARG);
            }
            Ok(())
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE1D
        | D3D12_RESOURCE_DIMENSION_TEXTURE2D
        | D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
            if rd.width == 0
                || rd.width > u32::MAX as u64
                || rd.height == 0
                || rd.depth_or_array_size == 0
            {
                return Err(E_INVALIDARG);
            }
            if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && rd.height != 1 {
                return Err(E_INVALIDARG);
            }
            if dxgi_resource_to_format(rd.format, rd.flags).is_none() {
                return Err(E_INVALIDARG);
            }
            if rd.layout != D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE {
                return Err(E_INVALIDARG);
            }
            Ok(())
        }
        _ => Err(E_INVALIDARG),
    }
}

nyxia_guest_fn! {
/// `ID3D12Device10::CreateReservedResource2` (slot 78, Windows-origin public ABI).
///
/// ABI-widened wrapper: on Windows-origin devices `rdx = pDesc`, `r8d = InitialLayout`,
/// `r9 = pOptimizedClearValue`, stack `[+0x28] = pProtectedSession`,
/// `[+0x30] = NumCastableFormats`, `[+0x38] = pCastableFormats`, `[+0x40] = riid`,
/// `[+0x48] = ppvResource`. Reinterprets those public register/stack positions, runs the
/// typed validation/backing core, and returns its `HRESULT`.
pub(in crate::device) unsafe extern "win64" fn dev_create_reserved_resource2(
    this: *mut c_void,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    a5: usize,
    a6: usize,
    a7: usize,
    a8: usize,
) -> HRESULT {
    let mut trace = CreateReservedResource2Trace {
        desc: None,
        layout: D3D12_BARRIER_LAYOUT_UNDEFINED,
        clear_present: false,
        protected_present: false,
        num_castable_formats: 0,
        riid: None,
        capability_probe: false,
        backing: "none",
    };
    // SAFETY: Windows-origin slot 78 passes the public nine-argument CreateReservedResource2
    // layout in the registers and stack words reinterpreted here.
    let hr = unsafe {
        create_reserved_resource2_inner(
            this,
            a1 as *const D3D12_RESOURCE_DESC,
            a2 as u32,
            a3 as *const c_void,
            a4 as *mut c_void,
            a5 as u32,
            a6 as *const DXGI_FORMAT,
            a7 as *const GUID,
            a8 as *mut *mut c_void,
            &mut trace,
        )
    };
    trace_create_reserved_resource2(
        this,
        trace.desc,
        trace.layout,
        trace.clear_present,
        trace.protected_present,
        trace.num_castable_formats,
        trace.riid,
        trace.capability_probe,
        trace.backing,
        hr,
    );
    hr
}
}

#[allow(clippy::too_many_arguments)]
unsafe fn create_reserved_resource2_inner(
    this: *mut c_void,
    p_desc: *const D3D12_RESOURCE_DESC,
    initial_layout: D3D12_BARRIER_LAYOUT,
    p_optimized_clear_value: *const c_void,
    p_protected_session: *mut c_void,
    num_castable_formats: u32,
    p_castable_formats: *const DXGI_FORMAT,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
    trace: &mut CreateReservedResource2Trace,
) -> HRESULT {
    trace_device_slot(78, "CreateReservedResource2", this);
    let mut diag = CreateResourceFailureDiag::new("CreateReservedResource2", 78, "", S_OK);
    diag.initial = Some(ResourceInitialSpecDiag::Layout(initial_layout));
    diag.clear_present = !p_optimized_clear_value.is_null();
    diag.protected_present = !p_protected_session.is_null();
    diag.castable_formats = num_castable_formats;
    diag.memory_class = Some(MemoryClass::Device);
    if !ppv_resource.is_null() {
        if (ppv_resource as usize) % align_of::<*mut c_void>() != 0 {
            return fail_resource_create(&mut diag, "invalid_out_ptr", E_INVALIDARG);
        }
        // SAFETY: Non-null, aligned out pointer; zeroed once before any validation.
        unsafe { *ppv_resource = std::ptr::null_mut() };
    }
    if !is_active_device(this) {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    };
    if p_desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    // SAFETY: Non-null guest descriptor pointer; copied once with an unaligned 56-byte read.
    let rd = unsafe { std::ptr::read_unaligned(p_desc) };
    trace.desc = Some(rd);
    trace.layout = initial_layout;
    trace.clear_present = !p_optimized_clear_value.is_null();
    trace.protected_present = !p_protected_session.is_null();
    diag.desc = Some(rd);
    let initial_state = match validate_resource_barrier_layout(&rd, initial_layout) {
        Ok(state) => state,
        Err(hr) => return fail_resource_create(&mut diag, "invalid_barrier_layout", hr),
    };
    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER && !p_optimized_clear_value.is_null() {
        return fail_resource_create(&mut diag, "buffer_clear_value", E_INVALIDARG);
    }
    if !p_protected_session.is_null() {
        return fail_resource_create(&mut diag, "protected_session_notimpl", E_NOTIMPL);
    }
    trace.num_castable_formats = num_castable_formats;
    if num_castable_formats != 0 {
        if p_castable_formats.is_null() {
            return fail_resource_create(&mut diag, "castable_formats_null", E_INVALIDARG);
        }
        return fail_resource_create(&mut diag, "castable_formats_notimpl", E_NOTIMPL);
    }
    if let Err(hr) = validate_reserved_resource_shape(&rd) {
        return fail_resource_create(&mut diag, "invalid_resource_shape", hr);
    }
    let gantry_desc =
        match d3d12_resource_desc_to_gantry_with_state(&rd, MemoryClass::Device, initial_state) {
            Ok(desc) => desc,
            Err(hr) => return fail_resource_create(&mut diag, "desc_to_gantry_failed", hr),
        };
    let sparse = dev.state.host.features().sparse_resources;
    let backing = if sparse { "sparse" } else { "none" };
    if ppv_resource.is_null() {
        trace.capability_probe = true;
        trace.backing = backing;
        return if sparse {
            S_FALSE
        } else {
            fail_resource_create(&mut diag, "sparse_not_supported", E_NOTIMPL)
        };
    }
    // Read `riid` exactly once after all pointer arguments have been validated.
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
    trace.riid = riid_copy;
    if !sparse {
        trace.backing = "none";
        return fail_resource_create(&mut diag, "sparse_not_supported", E_NOTIMPL);
    }
    trace.backing = "sparse";
    let (handle, gpu_address, initial_tex_state, on_drop) = match gantry_desc {
        GantryResourceDesc::Buffer(buf_desc) => {
            let buf_id = match dev.state.host.create_reserved_buffer(&buf_desc) {
                Ok(id) => id,
                Err(error) => {
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_reserved_buffer_failed",
                        error,
                        map_resource_host_error(error),
                    );
                }
            };
            let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
            dev.state.descriptors.note_live_buffer_range(addr, rd.width);
            dev.state.buffer_addrs.insert(addr, rd.width, buf_id);
            let buffer_addrs = Arc::clone(&dev.state.buffer_addrs);
            let on_drop: Box<dyn FnOnce() + Send + Sync> = Box::new(move || {
                buffer_addrs.remove_by_id(buf_id);
            });
            (
                ResourceHandle::Buffer(buf_id),
                addr,
                gantry_host_api::resource::ResourceState::Common,
                Some(on_drop),
            )
        }
        GantryResourceDesc::Texture(tex_desc, format) => {
            let tex_id = match dev.state.host.create_reserved_texture(&tex_desc) {
                Ok(id) => id,
                Err(error) => {
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_reserved_texture_failed",
                        error,
                        map_resource_host_error(error),
                    );
                }
            };
            (
                ResourceHandle::Texture { id: tex_id, format },
                0,
                tex_desc.initial_state,
                None,
            )
        }
    };
    let res = new_reserved_resource_with_reaper_and_drop_hook(
        Arc::clone(&dev.state.host),
        handle,
        with_resolved_mip_levels(rd),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        gpu_address,
        &dev.state.upload_tracker,
        on_drop,
        Arc::clone(&dev.state.deferred_texture_reaper),
    );
    res.state.inner.set_tracked_texture_state(initial_tex_state);
    let riid_ptr: *const GUID = match trace.riid.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    let hr = return_com_resource(this, res, riid_ptr, ppv_resource);
    if hr < 0 {
        return fail_resource_create(&mut diag, "com_qi_failed", hr);
    }
    hr
}

nyxia_guest_fn! {
pub(in crate::device) unsafe extern "win64" fn dev_create_heap(
    this: *mut c_void,
    desc: *const D3D12_HEAP_DESC,
    riid: *const GUID,
    ppv_heap: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(28, "CreateHeap", this);
    if ppv_heap.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *ppv_heap = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if desc.is_null() {
        return E_INVALIDARG;
    }
    if !dev.state.host.features().placed_resources {
        return E_NOTIMPL;
    }
    // SAFETY: Checked non-null.
    let hd = unsafe { *desc };
    let Some(memory_class) = hd.properties.to_memory_class() else {
        return E_INVALIDARG;
    };
    let mut heap_desc = MemoryHeapDesc::new(hd.size_in_bytes, memory_class);
    if hd.alignment != 0 {
        heap_desc = heap_desc.with_alignment(hd.alignment);
    }
    let heap_id = match retry_after_reclaim(
        &dev.state,
        memory_class,
        |error| matches!(error, GpuError::OutOfMemory),
        || dev.state.host.create_heap(&heap_desc),
    ) {
        Ok(id) => id,
        Err(GpuError::OutOfMemory) => return E_OUTOFMEMORY,
        Err(GpuError::Unsupported(_)) => return E_NOTIMPL,
        Err(_) => return E_FAIL,
    };
    let heap = new_memory_heap(Arc::clone(&dev.state.host), heap_id, hd, memory_class);
    return_device_child(this, heap, riid, ppv_heap)
}
}

nyxia_guest_fn! {
/// `ID3D12Device4::CreateHeap1` (slot 54).
pub(in crate::device) unsafe extern "win64" fn dev_create_heap1(
    this: *mut c_void,
    p_desc: *const D3D12_HEAP_DESC,
    p_protected_session: *mut c_void,
    riid: *const GUID,
    ppv_heap: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(54, "CreateHeap1", this);
    if !ppv_heap.is_null() {
        if !(ppv_heap as usize).is_multiple_of(align_of::<*mut c_void>()) {
            return E_INVALIDARG;
        }
        // SAFETY: Non-null, aligned out pointer; zeroed before fallible validation.
        unsafe { *ppv_heap = std::ptr::null_mut() };
    }
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if p_desc.is_null() {
        return E_INVALIDARG;
    }
    if !p_protected_session.is_null() {
        return E_NOTIMPL;
    }
    if !dev.state.host.features().placed_resources {
        return E_NOTIMPL;
    }
    if ppv_heap.is_null() {
        // SAFETY: `p_desc` is non-null; copied once with an unaligned read.
        let hd = unsafe { std::ptr::read_unaligned(p_desc) };
        if hd.properties.to_memory_class().is_none() {
            return E_INVALIDARG;
        }
        return S_FALSE;
    }
    // SAFETY: Protected session is null and `ppv_heap` is non-null and aligned; delegate to slot 28.
    unsafe { dev_create_heap(this, p_desc, riid, ppv_heap) }
}
}

struct OpenExistingHeapTrace {
    allocation: Option<crate::exports::GuestVirtualAllocation>,
    desc: Option<D3D12_HEAP_DESC>,
}

nyxia_guest_fn! {
/// `ID3D12Device3::OpenExistingHeapFromAddress` (slot 48).
///
/// Reads `riid` once into a local copy; `pAddress` is opaque and never dereferenced.
pub(in crate::device) unsafe extern "win64" fn dev_open_existing_heap_from_address(
    this: *mut c_void,
    p_address: *const c_void,
    riid: *const GUID,
    ppv_heap: *mut *mut c_void,
) -> HRESULT {
    // Read the guest IID exactly once into a local copy; never dereference `riid` again.
    // SAFETY: `riid` is only dereferenced when non-null, per caller contract.
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        Some(unsafe { *riid })
    };
    let mut trace = OpenExistingHeapTrace {
        allocation: None,
        desc: None,
    };
    // SAFETY: Same pointer contract as this thunk; opaque arguments are forwarded untouched.
    let hr = unsafe {
        open_existing_heap_inner(this, p_address, riid_copy.as_ref(), ppv_heap, &mut trace)
    };
    trace_open_existing_heap_from_address(
        this,
        p_address,
        riid_copy,
        trace.allocation,
        trace.desc,
        hr,
    );
    hr
}
}

unsafe fn open_existing_heap_inner(
    this: *mut c_void,
    p_address: *const c_void,
    riid: Option<&GUID>,
    ppv_heap: *mut *mut c_void,
    trace: &mut OpenExistingHeapTrace,
) -> HRESULT {
    trace_device_slot(48, "OpenExistingHeapFromAddress", this);
    if ppv_heap.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *ppv_heap = std::ptr::null_mut() };
    if p_address.is_null() {
        return E_INVALIDARG;
    }
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let Some(query) = dev.state.virtual_allocation_query.as_ref().cloned() else {
        return E_NOTIMPL;
    };
    let Some(geom) = query(p_address as usize) else {
        return E_INVALIDARG;
    };
    trace.allocation = Some(geom);

    let placement_alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as usize;
    if !geom.committed
        || geom.allocation_base != p_address as usize
        || geom.allocation_size == 0
        || geom.allocation_size % placement_alignment != 0
        || geom
            .allocation_base
            .checked_add(geom.allocation_size)
            .is_none()
    {
        return E_INVALIDARG;
    }
    let features = dev.state.host.features();
    let max_buffer_bytes = features.max_buffer_bytes;
    let size = match u64::try_from(geom.allocation_size) {
        Ok(size)
            if size <= i64::MAX as u64 && (max_buffer_bytes == 0 || size <= max_buffer_bytes) =>
        {
            size
        }
        _ => return E_OUTOFMEMORY,
    };
    if !features.placed_resources {
        return E_NOTIMPL;
    }
    let desc = D3D12_HEAP_DESC {
        size_in_bytes: size,
        properties: D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_CUSTOM,
            cpu_page_property: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            memory_pool_preference: D3D12_MEMORY_POOL_L0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        },
        alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
        flags: D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER,
    };
    trace.desc = Some(desc);
    let heap_desc = MemoryHeapDesc::new(size, MemoryClass::Upload)
        .with_alignment(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
    let heap_id = match dev.state.host.create_heap(&heap_desc) {
        Ok(id) => id,
        Err(GpuError::OutOfMemory) => return E_OUTOFMEMORY,
        Err(GpuError::Unsupported(_)) => return E_NOTIMPL,
        Err(_) => return E_FAIL,
    };
    let heap = new_memory_heap(
        Arc::clone(&dev.state.host),
        heap_id,
        desc,
        MemoryClass::Upload,
    );
    let riid_ptr: *const GUID = match riid {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    return_device_child(this, heap, riid_ptr, ppv_heap)
}
