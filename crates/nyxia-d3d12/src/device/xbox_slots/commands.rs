//! Xbox-origin command-list (slot 73) and command-queue (slot 48) creation handlers.

use crate::cmdlist::new_xbox_command_list_with_uma_allocator_reaper_and_timeline;
use crate::com::{
    E_FAIL, E_INVALIDARG, E_POINTER, GUID, HRESULT, IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST,
    IID_ID3D12GRAPHICS_COMMAND_LIST,
};
use crate::device::return_device_child;
use crate::queue::new_command_queue_for_device;
use crate::queue::note_queue_device;
use crate::trace::{
    trace_device_slot, trace_xbox_create_command_list, trace_xbox_create_command_queue,
};
use crate::types::{D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_QUEUE_DESC};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::Arc;

use super::super::{DeviceOrigin, ID3D12Device, is_active_device};

struct XboxCreateCommandListTrace {
    ty: Option<D3D12_COMMAND_LIST_TYPE>,
    riid: Option<GUID>,
}

nyxia_guest_fn! {
/// Console-origin `ID3D12Device` slot-73 command-list creation extension (`CreateCommandListX`).
///
/// Observed live slot-73 Win64 layout: `rcx = this`, `rdx = console descriptor pointer whose
/// first little-endian `u32` is the [`D3D12_COMMAND_LIST_TYPE`]`, `r8 = ID3D12CommandAllocator`,
/// `r9 = optional initial ID3D12PipelineState`, stack arg 5 = `REFIID riid`, stack arg 6 =
/// `void **ppCommandList`. Only the first four bytes of the descriptor are read (unaligned);
/// `allocator` and `initial_state` are passed through without dereferencing by this handler.
pub(in crate::device) unsafe extern "win64" fn dev_xbox_create_command_list_x(
    this: *mut c_void,
    desc: *const c_void,
    allocator: *const c_void,
    initial_state: *mut c_void,
    riid: *const GUID,
    pp_command_list: *mut *mut c_void,
) -> HRESULT {
    let mut trace = XboxCreateCommandListTrace {
        ty: None,
        riid: None,
    };
    // SAFETY: Same pointer contract as this thunk; validation happens inside.
    let hr = unsafe {
        xbox_create_command_list_x_inner(
            this,
            desc,
            allocator,
            initial_state,
            riid,
            pp_command_list,
            &mut trace,
        )
    };
    trace_xbox_create_command_list(this, trace.ty, trace.riid, hr);
    hr
}
}

unsafe fn xbox_create_command_list_x_inner(
    this: *mut c_void,
    desc: *const c_void,
    allocator: *const c_void,
    initial_state: *mut c_void,
    riid: *const GUID,
    pp_command_list: *mut *mut c_void,
    trace: &mut XboxCreateCommandListTrace,
) -> HRESULT {
    trace_device_slot(73, "CreateCommandListX", this);
    if pp_command_list.is_null() {
        return E_POINTER;
    }
    if (pp_command_list as usize) % align_of::<*mut c_void>() != 0 {
        return E_INVALIDARG;
    }
    // SAFETY: `pp_command_list` is non-null and aligned; zero the out pointer once on every path.
    unsafe { *pp_command_list = std::ptr::null_mut() };
    if desc.is_null() || allocator.is_null() {
        return E_INVALIDARG;
    }
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Caller passes a readable console descriptor; only the first word is read unaligned.
    let ty = unsafe { std::ptr::read_unaligned(desc.cast::<D3D12_COMMAND_LIST_TYPE>()) };
    trace.ty = Some(ty);
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
    trace.riid = riid_copy;
    let Ok(command_list) = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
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
    ) else {
        return E_FAIL;
    };
    command_list
        .state
        .set_guest_logical_extent_query(dev.state.guest_logical_extent_query.clone());
    command_list
        .state
        .set_shadow_arena(Arc::clone(&dev.state.shadow_arena));
    command_list
        .state
        .set_bvh_telemetry(Arc::clone(&dev.state.bvh_telemetry));
    command_list
        .state
        .set_skip_textures(crate::cmdlist::SkipTextures {
            views: Arc::downgrade(&dev.state.deferred_texture_reaper),
            addresses: Arc::clone(&dev.state.texture_addrs),
        });
    let mapped_riid: Option<GUID> = match riid_copy {
        Some(guid) if guid == IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST => {
            Some(IID_ID3D12GRAPHICS_COMMAND_LIST)
        }
        other => other,
    };
    let riid_ptr: *const GUID = match mapped_riid.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    return_device_child(this, command_list, riid_ptr, pp_command_list)
}

struct XboxCommandQueueTrace {
    desc: Option<D3D12_COMMAND_QUEUE_DESC>,
    riid: Option<GUID>,
}

nyxia_guest_fn! {
/// Console-origin `ID3D12Device` slot-48 command-queue creation extension (`CreateCommandQueueX`).
///
/// The live console descriptor maps directly to the public [`D3D12_COMMAND_QUEUE_DESC`] fields
/// (`Type` at +0, `Priority` at +4, `Flags` at +8, `NodeMask` at +12); it is read unaligned and
/// bounded to 16 bytes.
pub(in crate::device) unsafe extern "win64" fn dev_xbox_create_command_queue_x(
    this: *mut c_void,
    desc_ptr: *const c_void,
    riid: *const GUID,
    ppv_queue: *mut *mut c_void,
) -> HRESULT {
    let mut trace = XboxCommandQueueTrace {
        desc: None,
        riid: None,
    };
    // SAFETY: Same pointer contract as this thunk; validation happens inside.
    let hr =
        unsafe { xbox_create_command_queue_x_inner(this, desc_ptr, riid, ppv_queue, &mut trace) };
    trace_xbox_create_command_queue(this, trace.desc, trace.riid, hr);
    hr
}
}

unsafe fn xbox_create_command_queue_x_inner(
    this: *mut c_void,
    desc_ptr: *const c_void,
    riid: *const GUID,
    ppv_queue: *mut *mut c_void,
    trace: &mut XboxCommandQueueTrace,
) -> HRESULT {
    trace_device_slot(48, "CreateCommandQueueX", this);
    if ppv_queue.is_null() {
        return E_POINTER;
    }
    // SAFETY: Checked non-null; the out pointer is zeroed once on every path below.
    unsafe { *ppv_queue = std::ptr::null_mut() };
    if desc_ptr.is_null() {
        return E_INVALIDARG;
    }
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        return E_INVALIDARG;
    }
    // SAFETY: Caller passes a readable 16-byte console command-queue descriptor at `desc_ptr`;
    // the first 16 bytes are the public `D3D12_COMMAND_QUEUE_DESC` field order.
    let desc = unsafe { std::ptr::read_unaligned(desc_ptr.cast::<D3D12_COMMAND_QUEUE_DESC>()) };
    trace.desc = Some(desc);
    // Read the caller IID once, after pointer and device-origin validation has passed.
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null.
        Some(unsafe { *riid })
    };
    trace.riid = riid_copy;
    let riid_ptr: *const GUID = match riid_copy.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    let queue = new_command_queue_for_device(
        Arc::clone(&dev.state.host),
        Arc::clone(&dev.state.upload_tracker),
        Arc::clone(&dev.state.descriptors),
        desc,
        dev.state.device_origin,
        Some(Arc::clone(&dev.state.uma_importer)),
        Some(Arc::clone(&dev.state.buffer_addrs)),
        dev.state.virtual_allocation_query.clone(),
    );
    queue
        .state
        .set_frame_pacer(Some(Arc::clone(&dev.state.frame_pacer)));
    queue
        .state
        .set_rt_timestamps(Some(Arc::clone(&dev.state.rt_timestamps)));
    queue.state.set_guest_memory_access(
        dev.state.virtual_allocation_query.clone(),
        dev.state.memory_pinner.clone(),
    );
    // SAFETY: Unique freshly created `ComPtr` not yet exposed to any other thread.
    unsafe {
        (*queue.as_ptr())
            .state
            .set_value_sync_scheduler(Arc::clone(&dev.state.value_sync_scheduler));
    }
    note_queue_device(queue.as_void_ptr(), this);
    return_device_child(this, queue, riid_ptr, ppv_queue)
}
