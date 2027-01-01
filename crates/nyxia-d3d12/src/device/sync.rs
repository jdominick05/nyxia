//! Queues, allocators, command lists, fences, query heaps, command signatures, shader cache sessions, and allocation-info queries.

use crate::allocator::new_command_allocator_for_origin;
use crate::cmdlist::{
    CommandListState, new_closed_command_list_with_reaper_and_timeline,
    new_closed_xbox_command_list_with_uma_allocator_reaper_and_timeline,
    new_command_list_with_reaper_and_timeline,
    new_xbox_command_list_with_uma_allocator_reaper_and_timeline,
};
use crate::com::{
    ComImpl, ComPtr, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER, GUID, HRESULT,
    IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST, IID_IUNKNOWN, S_FALSE, S_OK,
};
use crate::command_signature::{
    new_command_signature, parse_and_validate_desc as parse_command_signature_desc,
    sample_trace_info as sample_command_signature_trace_info,
};
use crate::device::return_device_child;
use crate::device_registry;
use crate::fence::new_fence_with_flags;
use crate::query_heap::{new_query_heap, validate_query_heap_desc};
use crate::queue::new_command_queue_for_device;
use crate::queue::note_queue_device;
use crate::resource::gfx10_swizzle::{
    Gfx10SwizzleMode, elem_bytes_log2, max_num_mips_in_tail, mip_tail_dim,
};
use crate::shader_cache::new_shader_cache_session;
use crate::trace::{
    trace_allocation_info_desc, trace_create_command_signature, trace_create_query_heap,
    trace_create_shader_cache_session, trace_device_slot, trace_xbox_get_resource_allocation_info1,
};
use crate::types::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_BUNDLE, D3D12_COMMAND_LIST_TYPE_COMPUTE,
    D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
    D3D12_COMMAND_SIGNATURE_DESC, D3D12_FENCE_FLAGS, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    D3D12_QUERY_HEAP_DESC, D3D12_RESOURCE_ALLOCATION_INFO, D3D12_RESOURCE_ALLOCATION_INFO1,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED,
    D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR, D3D12_SHADER_CACHE_MODE_DISK,
    D3D12_SHADER_CACHE_MODE_MEMORY, D3D12_SHADER_CACHE_SESSION_DESC,
    D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
    D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT, dxgi_format_block_info, is_linear_texture_layout,
};
use gantry_host_api::HostGpu;
use gantry_host_api::resource::{MemoryClass, MemoryHeapDesc};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::Arc;

use super::resources::{GantryResourceDesc, d3d12_resource_desc_to_gantry};
use super::{DeviceOrigin, ID3D12Device, is_active_device, return_com_interface};

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_create_command_queue(
    this: *mut c_void,
    desc: *const D3D12_COMMAND_QUEUE_DESC,
    riid: *const GUID,
    pp_command_queue: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(8, "CreateCommandQueue", this);
    if pp_command_queue.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_command_queue = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Checked non-null.
    let q = new_command_queue_for_device(
        Arc::clone(&dev.state.host),
        Arc::clone(&dev.state.upload_tracker),
        Arc::clone(&dev.state.descriptors),
        unsafe { *desc },
        dev.state.device_origin,
        Some(Arc::clone(&dev.state.uma_importer)),
        Some(Arc::clone(&dev.state.buffer_addrs)),
        dev.state.virtual_allocation_query.clone(),
    );
    q.state.set_frame_pacer(Some(Arc::clone(&dev.state.frame_pacer)));
    q.state
        .set_rt_timestamps(Some(Arc::clone(&dev.state.rt_timestamps)));
    q.state
        .set_guest_memory_access(
            dev.state.virtual_allocation_query.clone(),
            dev.state.memory_pinner.clone(),
        );
    // SAFETY: Unique freshly created `ComPtr` not yet exposed to any other thread.
    unsafe {
        (*q.as_ptr())
            .state
            .set_value_sync_scheduler(Arc::clone(&dev.state.value_sync_scheduler));
    }
    note_queue_device(q.as_void_ptr(), this);
    return_device_child(this, q, riid, pp_command_queue)
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_create_command_allocator(
    this: *mut c_void,
    ty: D3D12_COMMAND_LIST_TYPE,
    riid: *const GUID,
    pp_allocator: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(9, "CreateCommandAllocator", this);
    if pp_allocator.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_allocator = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let alloc = new_command_allocator_for_origin(ty, dev.state.device_origin);
    return_device_child(this, alloc, riid, pp_allocator)
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_create_command_list(
    this: *mut c_void,
    _node_mask: u32,
    ty: D3D12_COMMAND_LIST_TYPE,
    _allocator: *mut c_void,
    initial_state: *mut c_void,
    riid: *const GUID,
    pp_command_list: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(12, "CreateCommandList", this);
    if pp_command_list.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_command_list = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let cl_res = match dev.state.device_origin {
        DeviceOrigin::Windows => new_command_list_with_reaper_and_timeline(
            Arc::clone(&dev.state.host),
            Arc::clone(&dev.state.descriptors),
            Arc::clone(&dev.state.buffer_addrs),
            Arc::clone(&dev.state.deferred_host_handle_reaper),
            Some(Arc::clone(&dev.state.device_timeline)),
            Some(Arc::clone(&dev.state.va_table)),
            Arc::clone(&dev.state.rt_control),
            Some(Arc::clone(&dev.state.rt_timestamps)),
            ty,
            initial_state,
        ),
        DeviceOrigin::Xbox => new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
            Arc::clone(&dev.state.host),
            Arc::clone(&dev.state.descriptors),
            Arc::clone(&dev.state.buffer_addrs),
            Arc::clone(&dev.state.dual_depth_uav_textures),
            Some(Arc::clone(&dev.state.uma_importer)),
            dev.state.resource_allocator.clone(),
            Arc::clone(&dev.state.deferred_host_handle_reaper),
            Some(Arc::clone(&dev.state.device_timeline)),
            Some(Arc::clone(&dev.state.va_table)),
            Arc::clone(&dev.state.rt_control),
            Some(Arc::clone(&dev.state.rt_timestamps)),
            ty,
            initial_state,
        ),
    };
    let Ok(cl) = cl_res else {
        return E_FAIL;
    };
    cl.state
        .set_guest_logical_extent_query(dev.state.guest_logical_extent_query.clone());
    cl.state
        .set_shadow_arena(Arc::clone(&dev.state.shadow_arena));
    cl.state
        .set_bvh_telemetry(Arc::clone(&dev.state.bvh_telemetry));
    cl.state.set_skip_textures(crate::cmdlist::SkipTextures {
        views: Arc::downgrade(&dev.state.deferred_texture_reaper),
        addresses: Arc::clone(&dev.state.texture_addrs),
    });
    return_device_child(this, cl, riid, pp_command_list)
}
}

nyxia_guest_fn! {
/// `ID3D12Device4::CreateCommandList1` (slot 51): create a command list in the closed state.
pub(super) unsafe extern "win64" fn dev_create_command_list1(
    this: *mut c_void,
    _node_mask: u32,
    ty: D3D12_COMMAND_LIST_TYPE,
    flags: u32,
    riid: *const GUID,
    pp_command_list: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(51, "CreateCommandList1", this);
    if !pp_command_list.is_null() {
        if !(pp_command_list as usize).is_multiple_of(align_of::<*mut c_void>()) {
            return E_INVALIDARG;
        }
        // SAFETY: Non-null, aligned out pointer.
        unsafe { *pp_command_list = std::ptr::null_mut() };
    }
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if flags != 0
        || !matches!(
            ty,
            D3D12_COMMAND_LIST_TYPE_DIRECT
                | D3D12_COMMAND_LIST_TYPE_BUNDLE
                | D3D12_COMMAND_LIST_TYPE_COMPUTE
                | D3D12_COMMAND_LIST_TYPE_COPY
        )
    {
        return E_INVALIDARG;
    }
    if riid.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `riid` was checked non-null; copied once with an unaligned read.
    let iid = unsafe { std::ptr::read_unaligned(riid) };
    if pp_command_list.is_null() {
        let supported = iid == IID_IUNKNOWN
            || CommandListState::IIDS.contains(&iid)
            || iid == IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST;
        return if supported { S_FALSE } else { E_NOINTERFACE };
    }
    let cl_res = match dev.state.device_origin {
        DeviceOrigin::Windows => new_closed_command_list_with_reaper_and_timeline(
            Arc::clone(&dev.state.host),
            Arc::clone(&dev.state.descriptors),
            Arc::clone(&dev.state.buffer_addrs),
            Arc::clone(&dev.state.deferred_host_handle_reaper),
            Some(Arc::clone(&dev.state.device_timeline)),
            Some(Arc::clone(&dev.state.va_table)),
            Arc::clone(&dev.state.rt_control),
            Some(Arc::clone(&dev.state.rt_timestamps)),
            ty,
        ),
        DeviceOrigin::Xbox => new_closed_xbox_command_list_with_uma_allocator_reaper_and_timeline(
            Arc::clone(&dev.state.host),
            Arc::clone(&dev.state.descriptors),
            Arc::clone(&dev.state.buffer_addrs),
            Arc::clone(&dev.state.dual_depth_uav_textures),
            Some(Arc::clone(&dev.state.uma_importer)),
            dev.state.resource_allocator.clone(),
            Arc::clone(&dev.state.deferred_host_handle_reaper),
            Some(Arc::clone(&dev.state.device_timeline)),
            Some(Arc::clone(&dev.state.va_table)),
            Arc::clone(&dev.state.rt_control),
            Some(Arc::clone(&dev.state.rt_timestamps)),
            ty,
        ),
    };
    let Ok(cl) = cl_res else {
        return E_FAIL;
    };
    cl.state
        .set_guest_logical_extent_query(dev.state.guest_logical_extent_query.clone());
    cl.state
        .set_shadow_arena(Arc::clone(&dev.state.shadow_arena));
    cl.state
        .set_bvh_telemetry(Arc::clone(&dev.state.bvh_telemetry));
    cl.state.set_skip_textures(crate::cmdlist::SkipTextures {
        views: Arc::downgrade(&dev.state.deferred_texture_reaper),
        addresses: Arc::clone(&dev.state.texture_addrs),
    });
    return_device_child(this, cl, &iid, pp_command_list)
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_create_fence(
    this: *mut c_void,
    initial_value: u64,
    flags: D3D12_FENCE_FLAGS,
    riid: *const GUID,
    pp_fence: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(36, "CreateFence", this);
    if pp_fence.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null.
    unsafe { *pp_fence = std::ptr::null_mut() };
    // SAFETY: Valid `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    let Ok(fence_id) = dev.state.host.create_fence(initial_value) else {
        return E_FAIL;
    };
    let fence = new_fence_with_flags(
        Arc::clone(&dev.state.host),
        fence_id,
        initial_value,
        flags,
        dev.state.event_signaler.clone(),
    );
    fence
        .state
        .set_value_sync_scheduler(Arc::downgrade(&dev.state.value_sync_scheduler));
    return_device_child(this, fence, riid, pp_fence)
}
}

nyxia_guest_fn! {
/// `ID3D12Device::CreateQueryHeap` (slot 39).
pub(super) unsafe extern "win64" fn dev_create_query_heap(
    this: *mut c_void,
    p_desc: *const D3D12_QUERY_HEAP_DESC,
    riid: *const GUID,
    ppv_heap: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(39, "CreateQueryHeap", this);
    if ppv_heap.is_null() {
        trace_create_query_heap(this, None, None, E_POINTER);
        return E_POINTER;
    }
    // SAFETY: `ppv_heap` was checked non-null.
    unsafe { *ppv_heap = std::ptr::null_mut() };
    if !is_active_device(this) {
        trace_create_query_heap(this, None, None, E_INVALIDARG);
        return E_INVALIDARG;
    }
    if p_desc.is_null() || riid.is_null() {
        trace_create_query_heap(this, None, None, E_INVALIDARG);
        return E_INVALIDARG;
    }
    // SAFETY: `riid` was checked non-null; `read_unaligned` handles arbitrary alignment.
    let iid = unsafe { riid.read_unaligned() };
    // SAFETY: `p_desc` was checked non-null.
    let desc = match unsafe { validate_query_heap_desc(p_desc) } {
        Ok(d) => d,
        Err(hr) => {
            trace_create_query_heap(this, None, Some(iid), hr);
            return hr;
        }
    };
    // SAFETY: `is_active_device(this)` confirmed `this` is a live `ID3D12Device`.
    let Some(dev_ptr) = (unsafe { ComPtr::from_raw_addref(this as *mut ID3D12Device) }) else {
        trace_create_query_heap(this, Some(desc), Some(iid), E_INVALIDARG);
        return E_INVALIDARG;
    };
    let heap = new_query_heap(dev_ptr, desc);
    let hr = return_com_interface(heap, &iid, ppv_heap);
    trace_create_query_heap(this, Some(desc), Some(iid), hr);
    hr
}
}

nyxia_guest_fn! {
/// `ID3D12Device::CreateCommandSignature` (slot 41).
pub(super) unsafe extern "win64" fn dev_create_command_signature(
    this: *mut c_void,
    p_desc: *const D3D12_COMMAND_SIGNATURE_DESC,
    p_root_signature: *mut c_void,
    riid: *const GUID,
    ppv_command_signature: *mut *mut c_void,
) -> HRESULT {
    trace_device_slot(41, "CreateCommandSignature", this);
    let root_sig_present = !p_root_signature.is_null();
    if ppv_command_signature.is_null() {
        trace_create_command_signature(this, None, root_sig_present, None, "null_ppv", E_POINTER);
        return E_POINTER;
    }
    // SAFETY: `ppv_command_signature` was checked non-null.
    unsafe { *ppv_command_signature = std::ptr::null_mut() };
    if !is_active_device(this) {
        trace_create_command_signature(
            this,
            None,
            root_sig_present,
            None,
            "invalid_device",
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed `this` is a live `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        trace_create_command_signature(
            this,
            None,
            root_sig_present,
            None,
            "invalid_device",
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    };
    if p_desc.is_null() {
        trace_create_command_signature(
            this,
            None,
            root_sig_present,
            None,
            "null_desc",
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    }
    if riid.is_null() {
        // SAFETY: `p_desc` was checked non-null; `sample_command_signature_trace_info` only
        // reads `p_argument_descs` when non-null and within `1..=MAX_COMMAND_SIGNATURE_ARGS`.
        let raw_desc = unsafe { p_desc.read_unaligned() };
        let trace_info = unsafe { sample_command_signature_trace_info(&raw_desc) };
        trace_create_command_signature(
            this,
            Some(trace_info),
            root_sig_present,
            None,
            "null_riid",
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    }
    // SAFETY: `riid` was checked non-null; `read_unaligned` handles arbitrary alignment.
    let iid = unsafe { riid.read_unaligned() };
    // SAFETY: `p_desc` was checked non-null; caller guarantees valid argument slice and optional
    // root signature pointer when non-null.
    let (trace_info, validated) = match unsafe {
        parse_command_signature_desc(p_desc, p_root_signature, dev.state.device_origin)
    } {
        Ok(parsed) => parsed,
        Err(err) => {
            trace_create_command_signature(
                this,
                err.trace_info,
                root_sig_present,
                Some(iid),
                err.reason,
                err.hr,
            );
            return err.hr;
        }
    };
    // SAFETY: `is_active_device(this)` confirmed `this` is a live `ID3D12Device`.
    let Some(dev_ptr) = (unsafe { ComPtr::from_raw_addref(this as *mut ID3D12Device) }) else {
        trace_create_command_signature(
            this,
            Some(trace_info),
            root_sig_present,
            Some(iid),
            "invalid_device",
            E_INVALIDARG,
        );
        return E_INVALIDARG;
    };
    let sig = new_command_signature(dev_ptr, validated);
    let hr = return_com_interface(sig, &iid, ppv_command_signature);
    let reason = if hr == S_OK { "ok" } else { "qi_failed" };
    trace_create_command_signature(
        this,
        Some(trace_info),
        root_sig_present,
        Some(iid),
        reason,
        hr,
    );
    hr
}
}

struct CreateShaderCacheSessionTrace {
    desc: Option<D3D12_SHADER_CACHE_SESSION_DESC>,
    riid: Option<GUID>,
}

nyxia_guest_fn! {
/// `ID3D12Device9::CreateShaderCacheSession` (slot 73, Windows-origin public Windows ABI).
///
/// The public Windows call supplies only the first four registers (`this`, `pDesc`, `riid`,
/// `ppvSession`); the trailing console-extension stack parameters are unused on this path.
/// Reads `pDesc` and `riid` at most once each after pointer/device validation and never
/// dereferences `this` unless it is a live registered device.
pub(super) unsafe extern "win64" fn dev_create_shader_cache_session(
    this: *mut c_void,
    desc: *const c_void,
    riid: *const c_void,
    ppv_session: *mut c_void,
    _console_riid: *const GUID,
    _console_out: *mut *mut c_void,
) -> HRESULT {
    let mut trace = CreateShaderCacheSessionTrace {
        desc: None,
        riid: None,
    };
    // SAFETY: Windows-origin slot 73 passes the public four-register argument layout.
    let hr = unsafe {
        create_shader_cache_session_inner(
            this,
            desc.cast::<D3D12_SHADER_CACHE_SESSION_DESC>(),
            riid.cast::<GUID>(),
            ppv_session.cast::<*mut c_void>(),
            &mut trace,
        )
    };
    trace_create_shader_cache_session(this, trace.desc, trace.riid, hr);
    hr
}
}

unsafe fn create_shader_cache_session_inner(
    this: *mut c_void,
    desc: *const D3D12_SHADER_CACHE_SESSION_DESC,
    riid: *const GUID,
    ppv_session: *mut *mut c_void,
    trace: &mut CreateShaderCacheSessionTrace,
) -> HRESULT {
    trace_device_slot(73, "CreateShaderCacheSession", this);
    if ppv_session.is_null() {
        return E_POINTER;
    }
    if (ppv_session as usize) % align_of::<*mut c_void>() != 0 {
        return E_INVALIDARG;
    }
    // SAFETY: `ppv_session` is non-null and aligned; zero the out pointer once on every path.
    unsafe { *ppv_session = std::ptr::null_mut() };
    if desc.is_null() {
        return E_INVALIDARG;
    }
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(_dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Caller passes a readable 48-byte descriptor at `desc`; copied once unaligned.
    let desc_val = unsafe { std::ptr::read_unaligned(desc) };
    trace.desc = Some(desc_val);
    if desc_val.mode != D3D12_SHADER_CACHE_MODE_MEMORY
        && desc_val.mode != D3D12_SHADER_CACHE_MODE_DISK
    {
        return E_INVALIDARG;
    }
    if desc_val.flags
        & !(D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED | D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR)
        != 0
    {
        return E_INVALIDARG;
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
    let session = new_shader_cache_session(desc_val);
    return_device_child(this, session, riid_ptr, ppv_session)
}

nyxia_guest_fn! {
/// `ID3D12Device::GetResourceAllocationInfo` (slot 25) with dual-convention sret support:
/// `rcx = arg1`, `rdx = arg2`, `r8d = visible_mask`, `r9d = num_resource_descs`, and
/// `resource_descs` on the stack. If `arg1` is a registered live device pointer this is the MSVC
/// member form (`this = arg1`, `result = arg2`); otherwise it is the guest sret-first form
/// (`result = arg1`, `this = arg2`). When both are registered devices the write is refused. The
/// aggregate is written only through a non-null, aligned, non-device `result`, which is returned
/// in `rax`; an unregistered `this` never dereferences device state. Per-descriptor sizing is
/// shared with Xbox discovery slot 108 via [`resource_alloc_info_for_desc`].
pub(super) unsafe extern "win64" fn dev_get_resource_allocation_info(
    arg1: *mut c_void,
    arg2: *mut c_void,
    _visible_mask: u32,
    num_resource_descs: u32,
    resource_descs: *const D3D12_RESOURCE_DESC,
) -> *mut D3D12_RESOURCE_ALLOCATION_INFO {
    let call = device_registry::resolve_sret_call(arg1, arg2);
    trace_device_slot(25, "GetResourceAllocationInfo", call.this);
    if call.result.is_null()
        || call.result_refused_device
        || (call.result as usize) % align_of::<D3D12_RESOURCE_ALLOCATION_INFO>() != 0
    {
        return std::ptr::null_mut();
    }
    let result = call.result as *mut D3D12_RESOURCE_ALLOCATION_INFO;
    if !call.this_is_device {
        // SAFETY: `result` was resolved as non-device, checked non-null and aligned, and is
        // caller-provided writable out storage; `this` is never dereferenced.
        unsafe { *result = D3D12_RESOURCE_ALLOCATION_INFO::default() };
        return result;
    }
    let Some(dev) = (unsafe { ID3D12Device::from_raw(call.this) }) else {
        // SAFETY: `result` was checked non-null and is caller-provided writable out storage.
        unsafe { *result = D3D12_RESOURCE_ALLOCATION_INFO::default() };
        return result;
    };
    if num_resource_descs == 0 || resource_descs.is_null() {
        // SAFETY: `result` was checked non-null and is caller-provided writable out storage.
        unsafe { *result = D3D12_RESOURCE_ALLOCATION_INFO::default() };
        return result;
    }
    let write_invalid = || {
        // SAFETY: `result` was checked non-null and is caller-provided writable out storage.
        unsafe {
            *result = D3D12_RESOURCE_ALLOCATION_INFO {
                size_in_bytes: u64::MAX,
                alignment: 0,
            };
        }
        result
    };
    let count = num_resource_descs as usize;
    let Some(desc_bytes) = count.checked_mul(std::mem::size_of::<D3D12_RESOURCE_DESC>()) else {
        return write_invalid();
    };
    if desc_bytes > isize::MAX as usize {
        return write_invalid();
    }
    let mut total_size = 0u64;
    let mut max_align = 1u64;
    for i in 0..count {
        // SAFETY: `resource_descs` is non-null, `count * size_of::<D3D12_RESOURCE_DESC>()` fits
        // in `isize`, and the caller supplies `num_resource_descs` readable descriptors.
        let rd = unsafe { std::ptr::read_unaligned(resource_descs.add(i)) };
        let answer =
            resource_alloc_info_for_desc(dev.state.host.as_ref(), dev.state.device_origin, &rd);
        trace_allocation_info_desc(25, i, count, &rd, answer);
        let Some((size, align)) = answer else {
            return write_invalid();
        };
        let Some(aligned_offset) = align_up_checked(total_size, align) else {
            return write_invalid();
        };
        let Some(next_total) = aligned_offset.checked_add(size) else {
            return write_invalid();
        };
        total_size = next_total;
        max_align = max_align.max(align);
    }
    // SAFETY: `result` was checked non-null and is caller-provided writable out storage.
    unsafe {
        *result = D3D12_RESOURCE_ALLOCATION_INFO {
            size_in_bytes: total_size,
            alignment: max_align,
        };
    }
    result
}
}

fn align_up_checked(value: u64, align: u64) -> Option<u64> {
    debug_assert!(align.is_power_of_two());
    value.checked_add(align - 1).map(|v| v & !(align - 1))
}

fn normalize_pow2_align(align: u64) -> Option<u64> {
    if align.is_power_of_two() {
        Some(align)
    } else {
        align.checked_next_power_of_two()
    }
}

pub(super) fn xbox_fallback_format_block_info(fmt: DXGI_FORMAT) -> Option<(u64, u64)> {
    if let Some((dim, bytes)) = dxgi_format_block_info(fmt) {
        return Some((u64::from(dim), u64::from(bytes)));
    }
    match fmt {
        // Standard typeless and depth/stencil view DXGI formats not covered by
        // `dxgi_format_block_info`.
        1 => Some((1, 16)),              // DXGI_FORMAT_R32G32B32A32_TYPELESS
        5 | 7 | 8 => Some((1, 12)),      // DXGI_FORMAT_R32G32B32_{TYPELESS,UINT,SINT}
        9 => Some((1, 8)),               // DXGI_FORMAT_R16G16B16A16_TYPELESS
        15 => Some((1, 8)),              // DXGI_FORMAT_R32G32_TYPELESS
        19 => Some((1, 8)),              // DXGI_FORMAT_R32G8X24_TYPELESS
        21 => Some((1, 8)),              // DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
        22 => Some((1, 8)),              // DXGI_FORMAT_X32_TYPELESS_G8X24_UINT
        23 => Some((1, 4)),              // DXGI_FORMAT_R10G10B10A2_TYPELESS
        27 => Some((1, 4)),              // DXGI_FORMAT_R8G8B8A8_TYPELESS
        33 => Some((1, 4)),              // DXGI_FORMAT_R16G16_TYPELESS
        39 => Some((1, 4)),              // DXGI_FORMAT_R32_TYPELESS
        44 => Some((1, 4)),              // DXGI_FORMAT_R24G8_TYPELESS
        46 => Some((1, 4)),              // DXGI_FORMAT_R24_UNORM_X8_TYPELESS
        47 => Some((1, 4)),              // DXGI_FORMAT_X24_TYPELESS_G8_UINT
        48 => Some((1, 2)),              // DXGI_FORMAT_R8G8_TYPELESS
        53 => Some((1, 2)),              // DXGI_FORMAT_R16_TYPELESS
        60 => Some((1, 1)),              // DXGI_FORMAT_R8_TYPELESS
        90 => Some((1, 4)),              // DXGI_FORMAT_B8G8R8A8_TYPELESS
        92 => Some((1, 4)),              // DXGI_FORMAT_B8G8R8X8_TYPELESS
        118 | 119 | 120 => Some((1, 4)), // Xbox D16_UNORM_S8_UINT & plane SRV views
        0 => None,
        _ => Some((1, 4)),
    }
}

fn max_valid_mip_count(rd: &D3D12_RESOURCE_DESC) -> u64 {
    let is_1d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    let is_3d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let base_w = rd.width.max(1);
    let base_h = if is_1d {
        1
    } else {
        u64::from(rd.height).max(1)
    };
    let base_d = if is_3d {
        u64::from(rd.depth_or_array_size).max(1)
    } else {
        1
    };
    let max_dim = base_w.max(base_h).max(base_d);
    64 - u64::from(max_dim.leading_zeros())
}

fn expanded_mip_count(rd: &D3D12_RESOURCE_DESC) -> u64 {
    u64::from(rd.resolved_mip_levels())
}

pub(super) fn estimate_texture_size(rd: &D3D12_RESOURCE_DESC) -> Option<u64> {
    if rd.width == 0 {
        return None;
    }
    let (block_dim, block_bytes) = xbox_fallback_format_block_info(rd.format)?;
    let is_1d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    let is_3d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let base_w = rd.width;
    let base_h = if is_1d {
        1
    } else {
        u64::from(rd.height).max(1)
    };
    let base_d = if is_3d {
        u64::from(rd.depth_or_array_size).max(1)
    } else {
        1
    };
    let array = if is_3d {
        1
    } else {
        u64::from(rd.depth_or_array_size).max(1)
    };
    let mip_count = expanded_mip_count(rd);
    let samples = u64::from(rd.sample_desc.count).max(1);
    let linear = is_linear_texture_layout(rd.layout);
    let pitch_align = u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let mut total = 0u64;
    for mip in 0..mip_count {
        let (w, h, d) = if mip >= 64 {
            (1, 1, 1)
        } else {
            (
                (base_w >> mip).max(1),
                (base_h >> mip).max(1),
                if is_3d { (base_d >> mip).max(1) } else { 1 },
            )
        };
        let blocks_w = w.div_ceil(block_dim);
        let blocks_h = h.div_ceil(block_dim);
        let raw_row_bytes = blocks_w.checked_mul(block_bytes)?;
        let row_pitch = if linear {
            raw_row_bytes.checked_next_multiple_of(pitch_align)?
        } else {
            raw_row_bytes
        };
        let mip_bytes = row_pitch
            .checked_mul(blocks_h)?
            .checked_mul(d)?
            .checked_mul(samples)?;
        total = total.checked_add(mip_bytes)?;
    }
    total.checked_mul(array)
}

const D3D12_SMALL_ALIGNMENT: u64 = 0x1000;
const D3D12_SMALL_RESOURCE_MAX_TILES: u64 = 16;

fn gfx10_tile_shape(
    mode: Gfx10SwizzleMode,
    dimension: D3D12_RESOURCE_DIMENSION,
    block_bytes: u64,
) -> Option<(u32, u32, u32)> {
    let elem_bytes = u32::try_from(block_bytes).ok()?;
    let elem_log2 = elem_bytes_log2(elem_bytes)?;
    match dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
            let block_size = u64::try_from(mode.block_size()).ok()?;
            Some((u32::try_from(block_size / block_bytes).ok()?, 1, 1))
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => mode.block_dims(elem_log2, false),
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => mode.block_dims(elem_log2, true),
        _ => None,
    }
}

/// Compute the AMD GFX10 tiled byte size for a non-MSAA texture under `mode`, optionally enforcing
/// an upper bound `max_tiles` on total hardware tiles.
///
/// Reuses [`Gfx10SwizzleMode::block_dims`], [`Gfx10SwizzleMode::block_size_log2`], [`mip_tail_dim`],
/// and [`max_num_mips_in_tail`] from [`crate::resource::gfx10_swizzle`], matching
/// [`crate::resource::gfx10_swizzle::compute_gfx10_surface_layout`] across both thin 1D/2D
/// (`num_groups = array`) and thick 3D (`num_groups = base_d.div_ceil(tile_d)`).
///
/// - Micro-tiled modes (`SW_256B_S` / `SW_256B_D`, 1D/2D only) emit no mip tail and pad every mip
///   independently to `(tile_w, tile_h)`.
/// - Macro-tiled modes (`SW_4KB_*` / `SW_64KB_*`) emit no mip tail for single-mip textures
///   (`mip_count <= 1`). Multi-mip textures accumulate per-group tiles (`tiles_w * tiles_h` for
///   each standalone mip, plus `1` tile for the packed tail starting at the first mip satisfying
///   `blocks_w <= tail_max_w && blocks_h <= tail_max_h && (mip_count - mip) <= max_mips_in_tail`),
///   then multiply by `num_groups` (matching AMD PAL `addrlib` `surfSize = mipChainSliceSize * numSlices`).
pub(super) fn gfx10_tiled_texture_size(
    mode: Gfx10SwizzleMode,
    rd: &D3D12_RESOURCE_DESC,
    max_tiles: Option<u64>,
) -> Option<u64> {
    if rd.width == 0 || rd.sample_desc.count > 1 {
        return None;
    }
    let (block_dim, block_bytes) = xbox_fallback_format_block_info(rd.format)?;
    let (tile_w_u32, tile_h_u32, tile_d_u32) = gfx10_tile_shape(mode, rd.dimension, block_bytes)?;
    let (tile_w, tile_h, tile_d) = (
        u64::from(tile_w_u32),
        u64::from(tile_h_u32),
        u64::from(tile_d_u32),
    );
    let block_size = u64::try_from(mode.block_size()).ok()?;
    let is_1d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    let is_3d = rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let is_thin = !is_3d;
    let base_w = rd.width;
    let base_h = if is_1d {
        1
    } else {
        u64::from(rd.height).max(1)
    };
    let num_groups = if is_3d {
        u64::from(rd.depth_or_array_size).max(1).div_ceil(tile_d)
    } else {
        u64::from(rd.depth_or_array_size).max(1)
    };
    let max_tiles_per_group = match max_tiles {
        Some(cap) => {
            if num_groups > cap {
                return None;
            }
            Some(cap / num_groups)
        }
        None => None,
    };
    let mip_count = expanded_mip_count(rd);
    let tiles_per_group = if mode.is_micro_tiled() {
        let mut tiles = 0u64;
        for mip in 0..mip_count {
            let (w, h) = if mip >= 64 {
                (1, 1)
            } else {
                ((base_w >> mip).max(1), (base_h >> mip).max(1))
            };
            let blocks_w = w.div_ceil(block_dim);
            let blocks_h = h.div_ceil(block_dim);
            let mip_tiles = blocks_w
                .div_ceil(tile_w)
                .checked_mul(blocks_h.div_ceil(tile_h))?;
            tiles = tiles.checked_add(mip_tiles)?;
            if max_tiles_per_group.is_some_and(|cap| tiles > cap) {
                return None;
            }
        }
        tiles
    } else if mip_count <= 1 {
        let blocks_w = base_w.div_ceil(block_dim);
        let blocks_h = base_h.div_ceil(block_dim);
        let tiles = blocks_w
            .div_ceil(tile_w)
            .checked_mul(blocks_h.div_ceil(tile_h))?;
        if max_tiles_per_group.is_some_and(|cap| tiles > cap) {
            return None;
        }
        tiles
    } else {
        let block_size_log2 = mode.block_size_log2();
        let (tail_max_w, tail_max_h, _) =
            mip_tail_dim(block_size_log2, is_thin, tile_w_u32, tile_h_u32, tile_d_u32);
        let tail_max_w = u64::from(tail_max_w.max(1));
        let tail_max_h = u64::from(tail_max_h.max(1));
        let max_mips_in_tail = u64::from(max_num_mips_in_tail(block_size_log2, is_thin));
        let mut tiles = 0u64;
        for mip in 0..mip_count {
            let (w, h) = if mip >= 64 {
                (1, 1)
            } else {
                ((base_w >> mip).max(1), (base_h >> mip).max(1))
            };
            let blocks_w = w.div_ceil(block_dim);
            let blocks_h = h.div_ceil(block_dim);
            if blocks_w <= tail_max_w
                && blocks_h <= tail_max_h
                && (mip_count - mip) <= max_mips_in_tail
            {
                tiles = tiles.checked_add(1)?;
                if max_tiles_per_group.is_some_and(|cap| tiles > cap) {
                    return None;
                }
                break;
            }
            let mip_tiles = blocks_w
                .div_ceil(tile_w)
                .checked_mul(blocks_h.div_ceil(tile_h))?;
            tiles = tiles.checked_add(mip_tiles)?;
            if max_tiles_per_group.is_some_and(|cap| tiles > cap) {
                return None;
            }
        }
        tiles
    };
    let total_tiles = tiles_per_group.checked_mul(num_groups)?;
    if max_tiles.is_some_and(|cap| total_tiles > cap) {
        return None;
    }
    total_tiles.checked_mul(block_size)
}

/// Compute the AMD GFX10 `SW_4KB_S` 4 KiB tile-padded size for an eligible small texture, or
/// `None` when the descriptor is ineligible or exceeds the 16-tile (64 KiB) small-resource cap.
///
/// Delegates to [`gfx10_tiled_texture_size`] with [`Gfx10SwizzleMode::Sw4KBS`] and
/// `max_tiles = Some(16)`. Returns `None` to fall back cleanly to default (64 KiB) or MSAA
/// placement rules.
pub(super) fn small_resource_texture_size(rd: &D3D12_RESOURCE_DESC) -> Option<u64> {
    if rd.alignment != D3D12_SMALL_ALIGNMENT
        || rd.width == 0
        || rd.sample_desc.count > 1
        || is_linear_texture_layout(rd.layout)
        || !(rd.layout == D3D12_TEXTURE_LAYOUT_UNKNOWN || (0x101..=0x1FF).contains(&rd.layout))
        || (rd.flags
            & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
            != 0
    {
        return None;
    }
    gfx10_tiled_texture_size(
        Gfx10SwizzleMode::Sw4KBS,
        rd,
        Some(D3D12_SMALL_RESOURCE_MAX_TILES),
    )
}

/// The size of a 32-bit depth and 8-bit stencil texture: its two planes. A mip chain or several
/// samples take the packed estimate of each plane, on a 64 KiB boundary.
fn console_depth_stencil_bytes(rd: &D3D12_RESOURCE_DESC) -> Option<u64> {
    if rd.dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || !nyxia_os::surface::is_depth32_stencil8(rd.format)
    {
        return None;
    }
    if rd.mip_levels == 1 && rd.sample_desc.count <= 1 {
        let (depth, stencil) = nyxia_os::surface::depth32_stencil8_bytes(
            rd.width,
            u64::from(rd.height),
            u64::from(rd.depth_or_array_size),
            rd.layout,
        )?;
        return depth.checked_add(stencil);
    }
    let plane = |format| {
        estimate_texture_size(&D3D12_RESOURCE_DESC { format, ..*rd })?
            .checked_next_multiple_of(MemoryHeapDesc::DEFAULT_ALIGNMENT)
    };
    // `DXGI_FORMAT_R32_TYPELESS` for depth, `DXGI_FORMAT_R8_TYPELESS` for stencil.
    plane(39)?.checked_add(plane(60)?)
}

/// The size `rd` takes on a console, for the textures [`nyxia_os::surface`] covers: 2D colour
/// with one sample and one mip level, and every 2D texture of 32-bit depth with 8-bit stencil.
/// The allocation queries and the creation both use it.
pub(super) fn console_texture_bytes(rd: &D3D12_RESOURCE_DESC) -> Option<u64> {
    if let Some(bytes) = console_depth_stencil_bytes(rd) {
        return Some(bytes);
    }
    if rd.dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || rd.mip_levels != 1
        || rd.sample_desc.count > 1
        || (rd.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0
    {
        return None;
    }
    let (block_dim, block_bytes) = xbox_fallback_format_block_info(rd.format)?;
    nyxia_os::surface::texture_2d_bytes(&nyxia_os::surface::Texture2d {
        width: rd.width.div_ceil(block_dim),
        height: u64::from(rd.height).div_ceil(block_dim),
        layers: u64::from(rd.depth_or_array_size),
        bytes_per_element: block_bytes,
        layout: rd.layout,
        gpu_written: (rd.flags
            & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
                | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
            != 0,
    })
}

pub(super) fn resource_alloc_info_for_desc(
    host: &dyn HostGpu,
    origin: DeviceOrigin,
    rd: &D3D12_RESOURCE_DESC,
) -> Option<(u64, u64)> {
    const D3D12_DEFAULT_ALIGNMENT: u64 = MemoryHeapDesc::DEFAULT_ALIGNMENT;
    const D3D12_DEFAULT_MSAA_ALIGNMENT: u64 = 0x40_0000;

    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        if rd.width == 0 {
            return None;
        }
        if origin == DeviceOrigin::Xbox {
            let align = normalize_pow2_align(rd.alignment.max(D3D12_DEFAULT_ALIGNMENT))?;
            let size = align_up_checked(rd.width, align)?;
            return Some((size, align));
        }
        let host_req = d3d12_resource_desc_to_gantry(rd, MemoryClass::Device, 0)
            .ok()
            .and_then(|g| match g {
                GantryResourceDesc::Buffer(buf_desc) => {
                    host.buffer_memory_requirements(&buf_desc).ok()
                }
                GantryResourceDesc::Texture(_, _) => None,
            });
        let (raw_size, host_align) = match host_req {
            Some(req) => (req.size.max(rd.width), req.alignment),
            None => (rd.width, 0),
        };
        let align =
            normalize_pow2_align(host_align.max(rd.alignment).max(D3D12_DEFAULT_ALIGNMENT))?;
        let size = align_up_checked(raw_size, align)?;
        return Some((size, align));
    }

    if !matches!(
        rd.dimension,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D
            | D3D12_RESOURCE_DIMENSION_TEXTURE2D
            | D3D12_RESOURCE_DIMENSION_TEXTURE3D
    ) || rd.width == 0
    {
        return None;
    }

    let small_size = small_resource_texture_size(rd);
    let is_msaa = rd.sample_desc.count > 1;
    if origin == DeviceOrigin::Xbox {
        if let Some(size) = small_size {
            return Some((size, D3D12_SMALL_ALIGNMENT));
        }
        let is_rt_or_ds = (rd.flags
            & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
            != 0;
        let explicit_mode = Gfx10SwizzleMode::from_d3d12_layout(rd.layout);
        let tiled_size = if !is_msaa
            && !is_rt_or_ds
            && !is_linear_texture_layout(rd.layout)
            && (rd.layout == D3D12_TEXTURE_LAYOUT_UNKNOWN || explicit_mode.is_some())
            && expanded_mip_count(rd) <= max_valid_mip_count(rd)
        {
            let mode = explicit_mode.unwrap_or(Gfx10SwizzleMode::Sw4KBS);
            gfx10_tiled_texture_size(mode, rd, None)
        } else {
            None
        };
        let raw_size = match console_texture_bytes(rd).or(tiled_size) {
            Some(size) => size,
            None => estimate_texture_size(rd)?,
        };
        let base_default = if is_msaa && rd.alignment >= D3D12_DEFAULT_MSAA_ALIGNMENT {
            D3D12_DEFAULT_MSAA_ALIGNMENT
        } else {
            D3D12_DEFAULT_ALIGNMENT
        };
        let align = normalize_pow2_align(rd.alignment.max(base_default))?;
        let size = align_up_checked(raw_size.max(1), align)?;
        return Some((size, align));
    }

    let mut gantry_rd = *rd;
    if gantry_rd.mip_levels == 0 {
        gantry_rd.mip_levels = rd.resolved_mip_levels();
    }
    let host_req = d3d12_resource_desc_to_gantry(&gantry_rd, MemoryClass::Device, 0)
        .ok()
        .and_then(|g| match g {
            GantryResourceDesc::Texture(tex_desc, _) => {
                host.texture_memory_requirements(&tex_desc).ok()
            }
            GantryResourceDesc::Buffer(_) => None,
        });

    let arch_size = small_size.or_else(|| estimate_texture_size(rd));
    let (raw_size, host_align) = match host_req {
        Some(req) if req.size > 0 => (
            arch_size.map_or(req.size, |s| req.size.max(s)),
            req.alignment,
        ),
        _ => (arch_size?, 0),
    };

    let want_small = small_size.is_some()
        && raw_size <= D3D12_DEFAULT_ALIGNMENT
        && host_align <= D3D12_SMALL_ALIGNMENT;
    let align = if want_small {
        D3D12_SMALL_ALIGNMENT
    } else {
        let base_default = if is_msaa && rd.alignment >= D3D12_DEFAULT_MSAA_ALIGNMENT {
            D3D12_DEFAULT_MSAA_ALIGNMENT
        } else {
            D3D12_DEFAULT_ALIGNMENT
        };
        normalize_pow2_align(host_align.max(rd.alignment).max(base_default))?
    };
    let size = align_up_checked(raw_size.max(1), align)?;
    Some((size, align))
}

nyxia_guest_fn! {
/// Xbox-origin discovery slot 108 (`GetResourceAllocationInfo1`) with dual-convention `sret`
/// support returning the output pointer in `rax`.
///
/// Accepts both MSVC member form (`arg1 = this`, `arg2 = result`) and guest sret-first form
/// (`arg1 = result`, `arg2 = this`) via [`device_registry::resolve_sret_call`]. Uses
/// architectural D3D12 placement sizing on `DeviceOrigin::Xbox` (4 KiB small / 64 KiB default /
/// 4 MiB MSAA) with a deterministic mip/block-size calculation rather than desktop Vulkan host
/// memory requirements, so fixed-budget console aliasing pools are not inflated by driver padding.
pub(crate) unsafe extern "win64" fn dev_xbox_get_resource_allocation_info1(
    arg1: *mut c_void,
    arg2: *mut c_void,
    _visible_mask: u32,
    num_resource_descs: u32,
    p_resource_descs: *const D3D12_RESOURCE_DESC,
    p_resource_allocation_info1: *mut D3D12_RESOURCE_ALLOCATION_INFO1,
) -> *mut D3D12_RESOURCE_ALLOCATION_INFO {
    let info1_present = !p_resource_allocation_info1.is_null();
    let call = device_registry::resolve_sret_call(arg1, arg2);
    if call.result.is_null()
        || call.result_refused_device
        || (call.result as usize) % align_of::<D3D12_RESOURCE_ALLOCATION_INFO>() != 0
    {
        trace_xbox_get_resource_allocation_info1(
            call.this,
            num_resource_descs,
            u64::MAX,
            0,
            info1_present,
        );
        return std::ptr::null_mut();
    }
    let result = call.result as *mut D3D12_RESOURCE_ALLOCATION_INFO;
    let write_fail = |size: u64, align: u64| {
        // SAFETY: `result` was verified non-null, non-device, and properly aligned above.
        unsafe {
            *result = D3D12_RESOURCE_ALLOCATION_INFO {
                size_in_bytes: size,
                alignment: align,
            };
        }
        trace_xbox_get_resource_allocation_info1(
            call.this,
            num_resource_descs,
            size,
            align,
            info1_present,
        );
        result
    };
    if !call.this_is_device {
        return write_fail(u64::MAX, 0);
    }
    let Some(dev) = (unsafe { ID3D12Device::from_raw(call.this) }) else {
        return write_fail(u64::MAX, 0);
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        return write_fail(u64::MAX, 0);
    }
    if num_resource_descs == 0 {
        return write_fail(0, 0);
    }
    if p_resource_descs.is_null() {
        return write_fail(u64::MAX, 0);
    }
    if info1_present
        && (p_resource_allocation_info1 as usize) % align_of::<D3D12_RESOURCE_ALLOCATION_INFO1>()
            != 0
    {
        return write_fail(u64::MAX, 0);
    }
    let count = num_resource_descs as usize;
    let desc_bytes = count.checked_mul(std::mem::size_of::<D3D12_RESOURCE_DESC>());
    let info1_bytes = if info1_present {
        count.checked_mul(std::mem::size_of::<D3D12_RESOURCE_ALLOCATION_INFO1>())
    } else {
        Some(0)
    };
    let (Some(db), Some(ib)) = (desc_bytes, info1_bytes) else {
        return write_fail(u64::MAX, 0);
    };
    if db > isize::MAX as usize || ib > isize::MAX as usize {
        return write_fail(u64::MAX, 0);
    }

    let mut total_size = 0u64;
    let mut max_align = 1u64;
    for i in 0..count {
        // SAFETY: `p_resource_descs` is non-null, `count * size_of::<D3D12_RESOURCE_DESC>()`
        // fits in `isize`, and the caller supplies `num_resource_descs` readable descriptors.
        let rd = unsafe { std::ptr::read_unaligned(p_resource_descs.add(i)) };
        let answer =
            resource_alloc_info_for_desc(dev.state.host.as_ref(), dev.state.device_origin, &rd);
        trace_allocation_info_desc(108, i, count, &rd, answer);
        let Some((size, align)) = answer else {
            return write_fail(u64::MAX, 0);
        };
        let Some(aligned_offset) = align_up_checked(total_size, align) else {
            return write_fail(u64::MAX, 0);
        };
        let Some(next_total) = aligned_offset.checked_add(size) else {
            return write_fail(u64::MAX, 0);
        };
        if info1_present {
            // SAFETY: `p_resource_allocation_info1` is non-null, aligned, and within `isize`
            // bounds for `num_resource_descs` writable entries.
            unsafe {
                std::ptr::write(
                    p_resource_allocation_info1.add(i),
                    D3D12_RESOURCE_ALLOCATION_INFO1 {
                        offset: aligned_offset,
                        alignment: align,
                        size_in_bytes: size,
                    },
                );
            }
        }
        total_size = next_total;
        max_align = max_align.max(align);
    }
    // SAFETY: `result` was verified non-null, non-device, and properly aligned above.
    unsafe {
        *result = D3D12_RESOURCE_ALLOCATION_INFO {
            size_in_bytes: total_size,
            alignment: max_align,
        };
    }
    trace_xbox_get_resource_allocation_info1(
        call.this,
        num_resource_descs,
        total_size,
        max_align,
        info1_present,
    );
    result
}
}

unsafe fn get_copyable_footprints_inner(
    resource_desc: *const D3D12_RESOURCE_DESC,
    first_subresource: u32,
    num_subresources: u32,
    base_offset: u64,
    layouts: *mut D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    num_rows: *mut u32,
    row_size_in_bytes: *mut u64,
    total_bytes: *mut u64,
) {
    if resource_desc.is_null() {
        if !total_bytes.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *total_bytes = u64::MAX };
        }
        return;
    }
    // SAFETY: Checked non-null.
    let rd = unsafe { &*resource_desc };
    let align_up_u32 = |v: u32, align: u32| -> u32 { (v + align - 1) & !(align - 1) };
    let align_up_u64 = |v: u64, align: u64| -> u64 { (v + align - 1) & !(align - 1) };

    if rd.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        if first_subresource == 0 && num_subresources > 0 {
            let width = rd.width as u32;
            let row_pitch = align_up_u32(width, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            if !layouts.is_null() {
                // SAFETY: Caller provides at least `num_subresources` entries.
                unsafe {
                    *layouts = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        offset: base_offset,
                        format: rd.format,
                        width,
                        height: 1,
                        depth: 1,
                        row_pitch,
                    };
                }
            }
            if !num_rows.is_null() {
                // SAFETY: Checked non-null.
                unsafe { *num_rows = 1 };
            }
            if !row_size_in_bytes.is_null() {
                // SAFETY: Checked non-null.
                unsafe { *row_size_in_bytes = rd.width };
            }
        }
        if !total_bytes.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *total_bytes = rd.width };
        }
        return;
    }

    let Some((block_dim, block_bytes)) = dxgi_format_block_info(rd.format) else {
        if !total_bytes.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *total_bytes = u64::MAX };
        }
        return;
    };

    // Footprint sizes are 32 bit: a wider texture has none.
    let Ok(width) = u32::try_from(rd.width) else {
        if !total_bytes.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *total_bytes = u64::MAX };
        }
        return;
    };
    let base_w = width.max(1);
    let base_h = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        1
    } else {
        rd.height.max(1)
    };
    let base_d = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u32::from(rd.depth_or_array_size).max(1)
    } else {
        1
    };
    let mip_levels = u32::from(rd.resolved_mip_levels());
    let array_size = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(rd.depth_or_array_size).max(1)
    };
    let total_subresources = mip_levels.saturating_mul(array_size);
    let mut cur_offset = base_offset;
    let mut computed_total = 0u64;

    for i in 0..num_subresources {
        let sub = first_subresource + i;
        if sub >= total_subresources {
            if !total_bytes.is_null() {
                // SAFETY: Checked non-null.
                unsafe { *total_bytes = u64::MAX };
            }
            return;
        }
        let mip = sub % mip_levels;
        // A described mip count can pass 32, where a side is down to one.
        let side = |base: u32| base.checked_shr(mip).unwrap_or(0).max(1);
        let w = side(base_w);
        let h = side(base_h);
        let d = side(base_d);

        let blocks_w = w.div_ceil(block_dim);
        let rows = h.div_ceil(block_dim);
        let footprint_w = blocks_w.saturating_mul(block_dim);
        let footprint_h = rows.saturating_mul(block_dim);
        let row_size = blocks_w.saturating_mul(block_bytes);
        let row_pitch = align_up_u32(row_size, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);

        if i > 0 {
            cur_offset = align_up_u64(cur_offset, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
        }

        if !layouts.is_null() {
            // SAFETY: Caller provides at least `num_subresources` entries.
            unsafe {
                *layouts.add(i as usize) = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    offset: cur_offset,
                    format: rd.format,
                    width: footprint_w,
                    height: footprint_h,
                    depth: d,
                    row_pitch,
                };
            }
        }
        if !num_rows.is_null() {
            // SAFETY: Caller provides at least `num_subresources` entries.
            unsafe { *num_rows.add(i as usize) = rows };
        }
        if !row_size_in_bytes.is_null() {
            // SAFETY: Caller provides at least `num_subresources` entries.
            unsafe { *row_size_in_bytes.add(i as usize) = u64::from(row_size) };
        }

        let total_rows = u64::from(rows).saturating_mul(u64::from(d));
        let sub_tight_bytes = total_rows
            .saturating_sub(1)
            .saturating_mul(u64::from(row_pitch))
            .saturating_add(u64::from(row_size));
        computed_total = (cur_offset - base_offset).saturating_add(sub_tight_bytes);
        cur_offset = cur_offset.saturating_add(total_rows.saturating_mul(u64::from(row_pitch)));
    }

    if !total_bytes.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *total_bytes = computed_total };
    }
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn dev_get_copyable_footprints(
    this: *mut c_void,
    resource_desc: *const D3D12_RESOURCE_DESC,
    first_subresource: u32,
    num_subresources: u32,
    base_offset: u64,
    layouts: *mut D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    num_rows: *mut u32,
    row_size_in_bytes: *mut u64,
    total_bytes: *mut u64,
) {
    trace_device_slot(38, "GetCopyableFootprints", this);
    // SAFETY: Caller passes Win64 `GetCopyableFootprints` arguments.
    unsafe {
        get_copyable_footprints_inner(
            resource_desc,
            first_subresource,
            num_subresources,
            base_offset,
            layouts,
            num_rows,
            row_size_in_bytes,
            total_bytes,
        );
    }
}
}

#[allow(clippy::too_many_arguments)]
unsafe fn get_resource_allocation_info_array(
    slot: u32,
    method: &'static str,
    arg1: *mut c_void,
    arg2: *mut c_void,
    num_resource_descs: u32,
    p_resource_descs: *const c_void,
    is_desc1: bool,
    p_resource_allocation_info1: *mut D3D12_RESOURCE_ALLOCATION_INFO1,
) -> *mut D3D12_RESOURCE_ALLOCATION_INFO {
    let call = device_registry::resolve_sret_call(arg1, arg2);
    trace_device_slot(slot, method, call.this);
    if call.result.is_null()
        || call.result_refused_device
        || !(call.result as usize).is_multiple_of(align_of::<D3D12_RESOURCE_ALLOCATION_INFO>())
    {
        return std::ptr::null_mut();
    }
    let result = call.result.cast::<D3D12_RESOURCE_ALLOCATION_INFO>();
    let write_pair = |size: u64, align: u64| {
        // SAFETY: `result` was verified non-null, non-device, and aligned above.
        unsafe {
            *result = D3D12_RESOURCE_ALLOCATION_INFO {
                size_in_bytes: size,
                alignment: align,
            };
        }
        result
    };
    if !call.this_is_device {
        return write_pair(u64::MAX, 0);
    }
    // SAFETY: `call.this_is_device` confirmed a live registered `ID3D12Device`.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(call.this) }) else {
        return write_pair(u64::MAX, 0);
    };
    if num_resource_descs == 0 {
        return write_pair(0, 0);
    }
    if p_resource_descs.is_null() {
        return write_pair(u64::MAX, 0);
    }
    let info1_present = !p_resource_allocation_info1.is_null();
    if info1_present
        && !(p_resource_allocation_info1 as usize)
            .is_multiple_of(align_of::<D3D12_RESOURCE_ALLOCATION_INFO1>())
    {
        return write_pair(u64::MAX, 0);
    }
    let count = num_resource_descs as usize;
    let desc_stride = if is_desc1 {
        std::mem::size_of::<D3D12_RESOURCE_DESC1>()
    } else {
        std::mem::size_of::<D3D12_RESOURCE_DESC>()
    };
    let Some(desc_bytes) = count.checked_mul(desc_stride) else {
        return write_pair(u64::MAX, 0);
    };
    let info1_bytes = if info1_present {
        count.checked_mul(std::mem::size_of::<D3D12_RESOURCE_ALLOCATION_INFO1>())
    } else {
        Some(0)
    };
    if desc_bytes > isize::MAX as usize || info1_bytes.is_none_or(|b| b > isize::MAX as usize) {
        return write_pair(u64::MAX, 0);
    }

    let mut staged = if info1_present {
        Vec::with_capacity(count)
    } else {
        Vec::new()
    };
    let mut total_size = 0u64;
    let mut max_align = 1u64;
    for i in 0..count {
        let rd = if is_desc1 {
            // SAFETY: Caller supplies `num_resource_descs` readable `D3D12_RESOURCE_DESC1` entries.
            let d1 = unsafe {
                std::ptr::read_unaligned(p_resource_descs.cast::<D3D12_RESOURCE_DESC1>().add(i))
            };
            let region = d1.sampler_feedback_mip_region;
            if region.width != 0 || region.height != 0 || region.depth != 0 {
                return write_pair(u64::MAX, 0);
            }
            d1.prefix()
        } else {
            // SAFETY: Caller supplies `num_resource_descs` readable `D3D12_RESOURCE_DESC` entries.
            unsafe {
                std::ptr::read_unaligned(p_resource_descs.cast::<D3D12_RESOURCE_DESC>().add(i))
            }
        };
        let answer =
            resource_alloc_info_for_desc(dev.state.host.as_ref(), dev.state.device_origin, &rd);
        trace_allocation_info_desc(slot, i, count, &rd, answer);
        let Some((size, align)) = answer else {
            return write_pair(u64::MAX, 0);
        };
        let Some(aligned_offset) = align_up_checked(total_size, align) else {
            return write_pair(u64::MAX, 0);
        };
        let Some(next_total) = aligned_offset.checked_add(size) else {
            return write_pair(u64::MAX, 0);
        };
        if info1_present {
            staged.push(D3D12_RESOURCE_ALLOCATION_INFO1 {
                offset: aligned_offset,
                alignment: align,
                size_in_bytes: size,
            });
        }
        total_size = next_total;
        max_align = max_align.max(align);
    }

    if info1_present {
        for (i, entry) in staged.into_iter().enumerate() {
            // SAFETY: `p_resource_allocation_info1` was checked non-null, aligned, and within
            // `isize` bounds for `count` writable entries.
            unsafe { std::ptr::write(p_resource_allocation_info1.add(i), entry) };
        }
    }
    write_pair(total_size, max_align)
}

nyxia_guest_fn! {
/// `ID3D12Device4::GetResourceAllocationInfo1` (slot 56) with dual-convention `sret` support.
pub(super) unsafe extern "win64" fn dev_get_resource_allocation_info1(
    arg1: *mut c_void,
    arg2: *mut c_void,
    _visible_mask: u32,
    num_resource_descs: u32,
    resource_descs: *const D3D12_RESOURCE_DESC,
    resource_allocation_info1: *mut c_void,
) -> *mut D3D12_RESOURCE_ALLOCATION_INFO {
    // SAFETY: Caller passes Win64 `GetResourceAllocationInfo1` arguments.
    unsafe {
        get_resource_allocation_info_array(
            56,
            "GetResourceAllocationInfo1",
            arg1,
            arg2,
            num_resource_descs,
            resource_descs.cast::<c_void>(),
            false,
            resource_allocation_info1.cast::<D3D12_RESOURCE_ALLOCATION_INFO1>(),
        )
    }
}
}

nyxia_guest_fn! {
/// `ID3D12Device8::GetResourceAllocationInfo2` (slot 68) with dual-convention `sret` support.
pub(super) unsafe extern "win64" fn dev_get_resource_allocation_info2(
    arg1: *mut c_void,
    arg2: *mut c_void,
    _visible_mask: u32,
    num_resource_descs: u32,
    resource_descs: *const c_void,
    resource_allocation_info1: *mut c_void,
) -> *mut D3D12_RESOURCE_ALLOCATION_INFO {
    // SAFETY: Caller passes Win64 `GetResourceAllocationInfo2` arguments.
    unsafe {
        get_resource_allocation_info_array(
            68,
            "GetResourceAllocationInfo2",
            arg1,
            arg2,
            num_resource_descs,
            resource_descs,
            true,
            resource_allocation_info1.cast::<D3D12_RESOURCE_ALLOCATION_INFO1>(),
        )
    }
}
}

nyxia_guest_fn! {
/// `ID3D12Device8::GetCopyableFootprints1` (slot 72): lower `D3D12_RESOURCE_DESC1` prefix to
/// `GetCopyableFootprints`.
pub(super) unsafe extern "win64" fn dev_get_copyable_footprints1(
    this: *mut c_void,
    resource_desc: *const c_void,
    first_subresource: u32,
    num_subresources: u32,
    base_offset: u64,
    layouts: *mut c_void,
    num_rows: *mut u32,
    row_size_in_bytes: *mut u64,
    total_bytes: *mut u64,
) {
    trace_device_slot(72, "GetCopyableFootprints1", this);
    if !is_active_device(this) {
        return;
    }
    if resource_desc.is_null() {
        if !total_bytes.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *total_bytes = u64::MAX };
        }
        return;
    }
    // SAFETY: Non-null guest `D3D12_RESOURCE_DESC1` pointer; copied once with an unaligned read.
    let desc1 = unsafe { std::ptr::read_unaligned(resource_desc.cast::<D3D12_RESOURCE_DESC1>()) };
    let region = desc1.sampler_feedback_mip_region;
    if region.width != 0 || region.height != 0 || region.depth != 0 {
        if !total_bytes.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *total_bytes = u64::MAX };
        }
        return;
    }
    let prefix = desc1.prefix();
    // SAFETY: `prefix` is a valid stack `D3D12_RESOURCE_DESC`; output pointers match the Win64
    // `GetCopyableFootprints` contract.
    unsafe {
        get_copyable_footprints_inner(
            &prefix,
            first_subresource,
            num_subresources,
            base_offset,
            layouts.cast::<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>(),
            num_rows,
            row_size_in_bytes,
            total_bytes,
        );
    }
}
}
