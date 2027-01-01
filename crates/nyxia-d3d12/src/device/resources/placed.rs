//! Placed resource creation and placed-buffer extent registration.

use crate::com::{E_FAIL, E_INVALIDARG, E_NOTIMPL, E_POINTER, GUID, HRESULT, S_FALSE, S_OK};
use crate::heap::ID3D12Heap;
use crate::resource::{ResourceHandle, new_resource_with_drop_hook, new_resource_with_reaper};
use crate::trace::{
    CreateResourceFailureDiag, ResourceHeapDiag, ResourceInitialSpecDiag, trace_device_slot,
};
use crate::types::{
    D3D12_BARRIER_LAYOUT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATES, DXGI_FORMAT,
    d3d12_state_to_gantry,
};
use gantry_host_api::GpuError;
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::Arc;

use super::super::{ID3D12Device, is_active_device, return_com_resource};
use super::{
    GantryResourceDesc, InitialResourceSpec, d3d12_resource_desc_to_gantry,
    d3d12_resource_desc_to_gantry_with_state, fail_resource_create, fail_resource_create_host,
    map_resource_host_error, read_and_validate_desc1, validate_committed_resource_shape,
    validate_resource_barrier_layout, with_resolved_mip_levels,
};

nyxia_guest_fn! {
pub(in crate::device) unsafe extern "win64" fn dev_create_placed_resource(
    this: *mut c_void,
    p_heap: *mut c_void,
    heap_offset: u64,
    desc: *const D3D12_RESOURCE_DESC,
    initial_resource_state: D3D12_RESOURCE_STATES,
    optimized_clear_value: *const c_void,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(29, "CreatePlacedResource", this);
    let mut diag = CreateResourceFailureDiag::new("CreatePlacedResource", 29, "", S_OK);
    diag.initial = Some(ResourceInitialSpecDiag::State(initial_resource_state));
    diag.clear_present = !optimized_clear_value.is_null();
    if ppv_resource.is_null() {
        return fail_resource_create(&mut diag, "invalid_out_ptr", E_POINTER);
    }
    // SAFETY: Checked non-null.
    unsafe { *ppv_resource = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return fail_resource_create(&mut diag, "invalid_device", E_INVALIDARG);
    };
    // SAFETY: Valid `ID3D12Heap`.
    let Some(heap) = (unsafe { ID3D12Heap::from_raw(p_heap) }) else {
        return fail_resource_create(&mut diag, "heap_invalid", E_INVALIDARG);
    };
    let memory_class = heap.state.memory_class;
    diag.memory_class = Some(memory_class);
    diag.heap = Some(ResourceHeapDiag::Placed {
        heap_type: heap.state.desc.properties.ty,
        heap_flags: heap.state.desc.flags,
        heap_size: heap.state.desc.size_in_bytes,
        heap_offset,
        memory_class,
    });
    if desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    if !dev.state.host.features().placed_resources {
        return fail_resource_create(&mut diag, "placed_not_supported", E_NOTIMPL);
    }
    // SAFETY: Checked non-null.
    let rd = unsafe { *desc };
    diag.desc = Some(rd);
    let gantry_desc = match d3d12_resource_desc_to_gantry(&rd, memory_class, initial_resource_state)
    {
        Ok(d) => d,
        Err(hr) => return fail_resource_create(&mut diag, "desc_to_gantry_failed", hr),
    };

    let (handle, gpu_address, initial_tex_state, on_drop) = match gantry_desc {
        GantryResourceDesc::Buffer(buf_desc) => {
            let buf_id = match dev.state.host.create_placed_buffer(
                heap.state.heap_id,
                heap_offset,
                &buf_desc,
            ) {
                Ok(id) => id,
                Err(error) => {
                    let hr = if matches!(error, GpuError::Unsupported(_)) {
                        E_NOTIMPL
                    } else {
                        E_FAIL
                    };
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_placed_buffer_failed",
                        error,
                        hr,
                    );
                }
            };
            let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
            dev.state
                .descriptors
                .note_live_buffer_range(addr, rd.width);
            dev.state.buffer_addrs.insert(addr, rd.width, buf_id);
            let placed_extent_token = dev.state.buffer_addrs.insert_placed_extent(addr, rd.width);
            let buffer_addrs = Arc::clone(&dev.state.buffer_addrs);
            let on_drop: Box<dyn FnOnce() + Send + Sync> = Box::new(move || {
                buffer_addrs.remove_by_id(buf_id);
                if let Some(token) = placed_extent_token {
                    buffer_addrs.remove_placed_extent(token);
                }
            });
            (
                ResourceHandle::Buffer(buf_id),
                addr,
                gantry_host_api::resource::ResourceState::Common,
                Some(on_drop),
            )
        }
        GantryResourceDesc::Texture(tex_desc, format) => {
            let tex_id = match dev.state.host.create_placed_texture(
                heap.state.heap_id,
                heap_offset,
                &tex_desc,
            ) {
                Ok(id) => id,
                Err(error) => {
                    let hr = if matches!(error, GpuError::Unsupported(_)) {
                        E_NOTIMPL
                    } else {
                        E_FAIL
                    };
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_placed_texture_failed",
                        error,
                        hr,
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

    let resolved_rd = with_resolved_mip_levels(rd);
    let res = match on_drop {
        Some(hook) => new_resource_with_drop_hook(
            Arc::clone(&dev.state.host),
            handle,
            resolved_rd,
            heap.state.desc.properties,
            heap.state.desc.flags,
            memory_class,
            gpu_address,
            &dev.state.upload_tracker,
            hook,
            Arc::clone(&dev.state.deferred_texture_reaper),
        ),
        None => new_resource_with_reaper(
            Arc::clone(&dev.state.host),
            handle,
            resolved_rd,
            heap.state.desc.properties,
            heap.state.desc.flags,
            memory_class,
            gpu_address,
            &dev.state.upload_tracker,
            Arc::clone(&dev.state.deferred_texture_reaper),
        ),
    };
    res.state
        .inner
        .set_tracked_texture_state(initial_tex_state);
    let hr = return_com_resource(this, res, riid, ppv_resource);
    if hr < 0 {
        return fail_resource_create(&mut diag, "com_qi_failed", hr);
    }
    hr
}
}

nyxia_guest_fn! {
/// `ID3D12Device8::CreatePlacedResource1` (slot 70).
pub(in crate::device) unsafe extern "win64" fn dev_create_placed_resource1(
    this: *mut c_void,
    p_heap: *mut c_void,
    heap_offset: u64,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial_state: D3D12_RESOURCE_STATES,
    p_optimized_clear_value: *const c_void,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(70, "CreatePlacedResource1", this);
    // SAFETY: Caller passes public Win64 `CreatePlacedResource1` arguments.
    unsafe {
        create_placed_resource_public_inner(
            "CreatePlacedResource1",
            70,
            this,
            p_heap,
            heap_offset,
            p_desc,
            InitialResourceSpec::State(initial_state),
            p_optimized_clear_value,
            0,
            std::ptr::null(),
            riid,
            ppv_resource,
        )
    }
}
}

nyxia_guest_fn! {
/// `ID3D12Device10::CreatePlacedResource2` (slot 77).
pub(in crate::device) unsafe extern "win64" fn dev_create_placed_resource2(
    this: *mut c_void,
    p_heap: *mut c_void,
    heap_offset: u64,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial_layout: D3D12_BARRIER_LAYOUT,
    p_optimized_clear_value: *const c_void,
    num_castable_formats: u32,
    p_castable_formats: *const DXGI_FORMAT,
    riid: *const GUID,
    ppv_resource: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(77, "CreatePlacedResource2", this);
    // SAFETY: Caller passes public Win64 `CreatePlacedResource2` arguments.
    unsafe {
        create_placed_resource_public_inner(
            "CreatePlacedResource2",
            77,
            this,
            p_heap,
            heap_offset,
            p_desc,
            InitialResourceSpec::Layout(initial_layout),
            p_optimized_clear_value,
            num_castable_formats,
            p_castable_formats,
            riid,
            ppv_resource,
        )
    }
}
}

#[allow(clippy::too_many_arguments)]
unsafe fn create_placed_resource_public_inner(
    method: &'static str,
    slot: u32,
    this: *mut c_void,
    p_heap: *mut c_void,
    heap_offset: u64,
    p_desc: *const D3D12_RESOURCE_DESC1,
    initial: InitialResourceSpec,
    p_optimized_clear_value: *const c_void,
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
    if p_heap.is_null() || !(p_heap as usize).is_multiple_of(align_of::<ID3D12Heap>()) {
        return fail_resource_create(&mut diag, "heap_invalid", E_INVALIDARG);
    }
    // SAFETY: `p_heap` is non-null and aligned to `ID3D12Heap`.
    let Some(heap) = (unsafe { ID3D12Heap::from_raw(p_heap) }) else {
        return fail_resource_create(&mut diag, "heap_invalid", E_INVALIDARG);
    };
    diag.memory_class = Some(heap.state.memory_class);
    diag.heap = Some(ResourceHeapDiag::Placed {
        heap_type: heap.state.desc.properties.ty,
        heap_flags: heap.state.desc.flags,
        heap_size: heap.state.desc.size_in_bytes,
        heap_offset,
        memory_class: heap.state.memory_class,
    });
    if p_desc.is_null() {
        return fail_resource_create(&mut diag, "null_arg", E_INVALIDARG);
    }
    if !dev.state.host.features().placed_resources {
        return fail_resource_create(&mut diag, "placed_not_supported", E_NOTIMPL);
    }
    // SAFETY: Non-null public `D3D12_RESOURCE_DESC1` pointer.
    let rd = match unsafe { read_and_validate_desc1(p_desc, &mut diag) } {
        Ok(desc) => desc,
        Err(hr) => return fail_resource_create(&mut diag, "invalid_desc1", hr),
    };
    // Public slots 70 and 77 strictly forbid console-only resource flag bits.
    if let Err(hr) = validate_committed_resource_shape(
        &rd,
        heap.state.desc.flags,
        heap.state.memory_class,
        D3D12_RESOURCE_FLAG_NONE,
    ) {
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
    if num_castable_formats != 0 {
        if p_castable_formats.is_null() {
            return fail_resource_create(&mut diag, "castable_formats_null", E_INVALIDARG);
        }
        return fail_resource_create(&mut diag, "castable_formats_notimpl", E_NOTIMPL);
    }
    let gantry_desc =
        match d3d12_resource_desc_to_gantry_with_state(&rd, heap.state.memory_class, initial_state)
        {
            Ok(desc) => desc,
            Err(hr) => return fail_resource_create(&mut diag, "desc_to_gantry_failed", hr),
        };
    if ppv_resource.is_null() {
        let req = match &gantry_desc {
            GantryResourceDesc::Buffer(buf_desc) => {
                dev.state.host.buffer_memory_requirements(buf_desc)
            }
            GantryResourceDesc::Texture(tex_desc, _) => {
                dev.state.host.texture_memory_requirements(tex_desc)
            }
        };
        let req = match req {
            Ok(r) => r,
            Err(error) => {
                return fail_resource_create_host(
                    &mut diag,
                    "memory_requirements_failed",
                    error,
                    map_resource_host_error(error),
                );
            }
        };
        diag.footprint_bytes = Some(req.size);
        diag.alloc_align = Some(req.alignment);
        if req.alignment == 0
            || !heap_offset.is_multiple_of(req.alignment)
            || heap_offset
                .checked_add(req.size)
                .is_none_or(|end| end > heap.state.desc.size_in_bytes)
        {
            return fail_resource_create(&mut diag, "heap_offset_invalid", E_INVALIDARG);
        }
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
    let (handle, gpu_address, buffer_registration, initial_tex_state, on_drop) = match gantry_desc {
        GantryResourceDesc::Buffer(buf_desc) => {
            let buf_id = match dev.state.host.create_placed_buffer(
                heap.state.heap_id,
                heap_offset,
                &buf_desc,
            ) {
                Ok(id) => id,
                Err(error) => {
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_placed_buffer_failed",
                        error,
                        map_resource_host_error(error),
                    );
                }
            };
            let addr = dev.state.host.buffer_address(buf_id).unwrap_or(0);
            dev.state.descriptors.note_live_buffer_range(addr, rd.width);
            let placed_extent_token = dev.state.buffer_addrs.insert_placed_extent(addr, rd.width);
            let buffer_addrs = Arc::clone(&dev.state.buffer_addrs);
            let on_drop: Box<dyn FnOnce() + Send + Sync> = Box::new(move || {
                buffer_addrs.remove_by_id(buf_id);
                if let Some(token) = placed_extent_token {
                    buffer_addrs.remove_placed_extent(token);
                }
            });
            (
                ResourceHandle::Buffer(buf_id),
                addr,
                Some((addr, rd.width, buf_id)),
                gantry_host_api::resource::ResourceState::Common,
                Some(on_drop),
            )
        }
        GantryResourceDesc::Texture(tex_desc, format) => {
            let tex_id = match dev.state.host.create_placed_texture(
                heap.state.heap_id,
                heap_offset,
                &tex_desc,
            ) {
                Ok(id) => id,
                Err(error) => {
                    return fail_resource_create_host(
                        &mut diag,
                        "host_create_placed_texture_failed",
                        error,
                        map_resource_host_error(error),
                    );
                }
            };
            (
                ResourceHandle::Texture { id: tex_id, format },
                0,
                None,
                tex_desc.initial_state,
                None,
            )
        }
    };
    let resolved_rd = with_resolved_mip_levels(rd);
    let res = match on_drop {
        Some(hook) => new_resource_with_drop_hook(
            Arc::clone(&dev.state.host),
            handle,
            resolved_rd,
            heap.state.desc.properties,
            heap.state.desc.flags,
            heap.state.memory_class,
            gpu_address,
            &dev.state.upload_tracker,
            hook,
            Arc::clone(&dev.state.deferred_texture_reaper),
        ),
        None => new_resource_with_reaper(
            Arc::clone(&dev.state.host),
            handle,
            resolved_rd,
            heap.state.desc.properties,
            heap.state.desc.flags,
            heap.state.memory_class,
            gpu_address,
            &dev.state.upload_tracker,
            Arc::clone(&dev.state.deferred_texture_reaper),
        ),
    };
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
