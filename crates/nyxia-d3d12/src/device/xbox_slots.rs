//! Xbox-origin extended device slots and `ID3D12DeviceX` handlers.

use crate::cmdlist::new_xbox_command_list_with_uma_allocator_reaper_and_timeline;
use crate::com::{
    E_FAIL, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, GUID, HRESULT,
    IID_ID3D12_XBOX_GRAPHICS_COMMAND_LIST, IID_ID3D12GRAPHICS_COMMAND_LIST, S_FALSE, S_OK,
};
use crate::exports::BackingAlias;
use crate::heap::UavTextureSubresource;
use crate::queue::new_command_queue_for_device;
use crate::resource::{
    DualDepthUavState, ExternalHostImportBacking, GuestVaSync, ResourceHandle,
    XboxTextureGuestBacking, compute_xbox_texture_layout, is_committed_readable_guest_range,
    new_resource, new_resource_with_aliased_host_import, new_resource_with_drop_hook,
    new_resource_with_dual_depth_uav_and_reaper, new_resource_with_evictable_external_host_import,
    new_resource_with_external_host_import_and_drop_hook,
    new_resource_with_guest_allocation_and_xbox_texture_backing, new_resource_with_guest_va_sync,
    new_resource_with_xbox_texture_backing_and_reaper, range_touches_physical_allocation,
};
use crate::trace::{
    CreateResourceFailureDiag, DepthUavViewDiag, ResourceHeapDiag, ResourceInitialSpecDiag,
    XboxCreateSrvXInlineMeta, classify_host_pipeline_error, d3d12_trace_enabled,
    is_depth_or_typeless_texture, trace_create_pipeline_state_slot, trace_depth_uav_view,
    trace_device_slot, trace_va_translate_miss_with_span, trace_xbox_create_command_list,
    trace_xbox_create_command_queue, trace_xbox_create_committed_resource3,
    trace_xbox_create_compute_pipeline_state_x, trace_xbox_create_placed_resource_x,
    trace_xbox_create_sampler_x, trace_xbox_create_shader_resource_view_x_with_meta,
    trace_xbox_create_unordered_access_view_x, trace_xbox_map_virtual_memory_x,
    trace_xbox_schedule_frame_event_x, trace_xbox_set_frame_interval_x,
};
use crate::types::{
    D3D12_BARRIER_LAYOUT, D3D12_BUFFER_SRV_FLAG_RAW, D3D12_BUFFER_UAV_FLAG_RAW,
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_QUEUE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_FLAGS,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_PIPELINE_STATE_STREAM_DESC,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATES, D3D12_SAMPLER_DESC_X,
    D3D12_SHADER_RESOURCE_VIEW_DESC_X, D3D12_SRV_DIMENSION_BUFFER, D3D12_SRV_DIMENSION_TEXTURE1D,
    D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
    D3D12_SRV_DIMENSION_TEXTURE3D, D3D12_SRV_DIMENSION_TEXTURECUBE,
    D3D12_SRV_DIMENSION_TEXTURECUBEARRAY, D3D12_UAV_DIMENSION_BUFFER,
    D3D12_UNORDERED_ACCESS_VIEW_DESC_X, DXGI_FORMAT, DXGI_FORMAT_D16_UNORM,
    DXGI_FORMAT_D16_UNORM_S8_UINT, DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT,
    DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R24G8_TYPELESS,
    DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_UNKNOWN,
    XBOX_CONSOLE_RESOURCE_FLAGS_MASK, d3d12_committed_resource_footprint,
    d3d12_guest_committed_resource_attributes, d3d12_sampler_x_to_gantry, dxgi_to_format,
};
use gantry_host_api::descriptor::{BufferView, Descriptor};
use gantry_host_api::resource::{
    BufferDesc, Format, MemoryClass, ResourceState, TextureDesc, TextureUsage, TextureViewDesc,
    TextureViewDimension,
};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::descriptors::{
    depth_stencil_plane_srv_format, format_name, resolve_descriptor_destination,
    resolve_dual_uav_storage_format, resolve_non_dual_depth_srv_format,
    resolve_or_auto_import_xbox_host_address, srv_aspect_for_format, write_shader_descriptor,
    write_shader_descriptor_with_uav_subresource,
};
use super::pipelines::{
    CreatePipelineStateTrace, create_compute_pipeline_state_object, create_pipeline_state_inner,
    validate_compute_pipeline_state,
};
use super::resources::{
    CommittedBackingError, GantryResourceDesc, build_committed_xbox_texture_backing,
    classify_committed_heap_flags, create_committed_buffer_with_guest,
    create_committed_texture_with_guest, d3d12_resource_desc_to_gantry_with_state,
    fail_resource_create, fail_resource_create_host, map_resource_host_error,
    read_resource_desc_prefix, register_committed_xbox_texture_va, resolve_or_create_xbox_texture,
    validate_committed_heap_properties, validate_committed_resource_shape,
    validate_resource_barrier_layout, xbox_committed_texture_layout_and_footprint,
};
use super::{
    DeviceOrigin, ID3D12Device, TextureVaEntry, XboxVirtualMemoryMapping, is_active_device,
    range_touches_other_physical_allocation, return_com_interface, return_com_resource,
};

nyxia_guest_fn! {
/// Xbox-origin device discovery slot 86 (`CreatePipelineState` stream handler).
///
/// Shares the widened [`crate::xbox_device::XboxDeviceExtensionFn`] signature; only the first
/// four register words (`this`, `desc`, `riid`, `pp_pipeline_state`) are interpreted and all
/// trailing stack words are ignored. Windows-origin callers receive `E_NOTIMPL` without
/// dereferencing any argument other than checking the live device header.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "win64" fn dev_xbox_create_pipeline_state(
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
    _arg4: usize,
    _arg5: usize,
    _arg6: usize,
    _arg7: usize,
    _arg8: usize,
    _arg9: usize,
    _arg10: usize,
) -> i32 {
    if !is_active_device(this) {
        return E_INVALIDARG;
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        return E_NOTIMPL;
    }
    let desc = arg1 as *const D3D12_PIPELINE_STATE_STREAM_DESC;
    let riid = arg2 as *const GUID;
    let pp_pipeline_state = arg3 as *mut *mut c_void;
    let mut trace = CreatePipelineStateTrace {
        kind: "none",
        ..Default::default()
    };
    // SAFETY: Same pointer validation contract as `dev_create_pipeline_state`.
    let hr =
        unsafe { create_pipeline_state_inner(this, desc, riid, pp_pipeline_state, &mut trace, 86) };
    trace_create_pipeline_state_slot(
        86,
        this,
        trace.stream_present,
        trace.kind,
        trace.subobject_count,
        trace.subobject_mask,
        trace.riid.as_ref(),
        !pp_pipeline_state.is_null(),
        hr,
    );
    hr
}
}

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
pub(super) unsafe extern "win64" fn dev_xbox_create_command_list_x(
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
        ty,
        initial_state,
    ) else {
        return E_FAIL;
    };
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
    return_com_interface(command_list, riid_ptr, pp_command_list)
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
pub(super) unsafe extern "win64" fn dev_xbox_create_command_queue_x(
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
        dev.state.virtual_allocation_query.clone(),
    );
    queue
        .state
        .set_frame_pacer(Some(Arc::clone(&dev.state.frame_pacer)));
    return_com_interface(queue, riid_ptr, ppv_queue)
}

nyxia_guest_fn! {
/// Console-origin slot-78 `SetFrameIntervalX` (observed Xbox ABI, ABI-widened wrapper).
///
/// Observed live layout: `rcx = this`, `rdx = pOutput` (opaque output pointer, may be null),
/// `r8d = PeriodMicroseconds`, `r9d = MaxFrameLatency`, `[rsp+0x28] = Flags`; returns
/// `HRESULT`. Trailing words of the widened signature are unread. `pOutput` is never
/// dereferenced; the interval/latency values are recorded on the device as pacing state.
pub(super) unsafe extern "win64" fn dev_xbox_set_frame_interval_x(
    this: *mut c_void,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    _a5: usize,
    _a6: usize,
    _a7: usize,
    _a8: usize,
) -> HRESULT {
    let output_present = a1 != 0;
    let period_us = a2 as u32;
    let max_frame_latency = a3 as u32;
    let flags = a4 as u32;
    // SAFETY: Same pointer contract as this thunk; opaque output pointer is never read.
    let hr =
        unsafe { xbox_set_frame_interval_x_inner(this, a1, period_us, max_frame_latency, flags) };
    trace_xbox_set_frame_interval_x(
        this,
        output_present,
        period_us,
        max_frame_latency,
        flags,
        hr,
    );
    hr
}
}

unsafe fn xbox_set_frame_interval_x_inner(
    this: *mut c_void,
    p_output: usize,
    period_us: u32,
    max_frame_latency: u32,
    _flags: u32,
) -> HRESULT {
    trace_device_slot(78, "SetFrameIntervalX", this);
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
    // `p_output` is an opaque output pointer and is never dereferenced in this handler.
    let _ = p_output;
    dev.state
        .xbox_frame_interval_us
        .store(period_us, Ordering::Relaxed);
    dev.state
        .xbox_frame_latency
        .store(max_frame_latency, Ordering::Relaxed);
    dev.state
        .frame_pacer
        .configure(period_us, max_frame_latency);
    S_OK
}

nyxia_guest_fn! {
/// Console-origin slot-79 `ScheduleFrameEventX` (observed Xbox ABI, ABI-widened wrapper).
///
/// Observed live layout: `rcx = this`, `edx = Event`, `r8d = DelayMicroseconds`,
/// `r9 = hEvent` (opaque event handle, may be null), `[rsp+0x28] = Flags`; returns
/// `HRESULT`. `hEvent` is never dereferenced or signalled; accepted scheduling calls are
/// counted on the device.
pub(super) unsafe extern "win64" fn dev_xbox_schedule_frame_event_x(
    this: *mut c_void,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
) -> HRESULT {
    let event = a1 as u32;
    let delay_us = a2 as u32;
    let handle_present = a3 != 0;
    let flags = a4 as u32;
    // SAFETY: Same pointer contract as this thunk; opaque event handle is never read.
    let hr = unsafe { xbox_schedule_frame_event_x_inner(this, event, delay_us, a3, flags) };
    trace_xbox_schedule_frame_event_x(this, event, delay_us, handle_present, flags, hr);
    hr
}
}

unsafe fn xbox_schedule_frame_event_x_inner(
    this: *mut c_void,
    event: u32,
    delay_us: u32,
    h_event: usize,
    _flags: u32,
) -> HRESULT {
    trace_device_slot(79, "ScheduleFrameEventX", this);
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
    dev.state
        .xbox_frame_event_count
        .fetch_add(1, Ordering::Relaxed);
    dev.state
        .frame_pacer
        .schedule_frame_event_for(event, delay_us, h_event);
    S_OK
}

/// Cap on stderr trace lines emitted by Xbox-origin slot-80 `WaitFrameEventX`.
const XBOX_WAIT_FRAME_EVENT_X_TRACE_CAP: u32 = 8;

/// Allocate the next monotonically increasing non-zero frame pipeline token.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn allocate_frame_pipeline_token(counter: &AtomicU64) -> u64 {
    loop {
        let next = counter.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        if next != 0 {
            return next;
        }
    }
}

fn trace_xbox_wait_frame_event_x(
    event: u32,
    timeout_ms: u32,
    flags: u32,
    token_out_present: bool,
    token: Option<u64>,
    hr: HRESULT,
) {
    static COUNT: AtomicU32 = AtomicU32::new(0);
    if !d3d12_trace_enabled() {
        return;
    }
    if COUNT.load(Ordering::Relaxed) >= XBOX_WAIT_FRAME_EVENT_X_TRACE_CAP {
        return;
    }
    if COUNT.fetch_add(1, Ordering::Relaxed) >= XBOX_WAIT_FRAME_EVENT_X_TRACE_CAP {
        return;
    }
    let token_out_label = if token_out_present { "present" } else { "null" };
    let hr_str = crate::trace::format_hr(hr);
    match token {
        Some(value) => eprintln!(
            "[nyxia-d3d12] WaitFrameEventX(slot=80, event={event}, timeout_ms={timeout_ms}, flags={flags:#x}, token_out={token_out_label}, token={value}) -> hr={hr_str}"
        ),
        None => eprintln!(
            "[nyxia-d3d12] WaitFrameEventX(slot=80, event={event}, timeout_ms={timeout_ms}, flags={flags:#x}, token_out={token_out_label}, token=none) -> hr={hr_str}"
        ),
    }
}

nyxia_guest_fn! {
/// Console-origin slot-80 `WaitFrameEventX` (discovery index 0, byte offset `0x280`).
///
/// Matches the public Microsoft GDK `ID3D12Device::WaitFrameEventX` call shape:
/// `rcx = this`, `edx = Event`, `r8d = TimeoutInMilliseconds`, `r9 = pOpt` (opaque, ignored),
/// `[rsp+0x28] = Flags`, `[rsp+0x30] = pOutToken` (`*mut u64`, optional); trailing words of the
/// 11-word [`crate::xbox_device::XboxDeviceExtensionFn`] signature are ignored.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "win64" fn dev_xbox_wait_frame_event_x(
    this: *mut c_void,
    event: usize,
    timeout_ms: usize,
    _p_opt: usize,
    flags: usize,
    p_out_token: usize,
    _a6: usize,
    _a7: usize,
    _a8: usize,
    _a9: usize,
    _a10: usize,
) -> i32 {
    let event_u32 = event as u32;
    let timeout_u32 = timeout_ms as u32;
    let flags_u32 = flags as u32;
    let token_out_present = p_out_token != 0;
    // SAFETY: Caller follows the Win64 `XboxDeviceExtensionFn` ABI; `p_out_token` is only
    // written after checking non-null and 8-byte alignment.
    let (hr, token) =
        unsafe { xbox_wait_frame_event_x_inner(this, event_u32, timeout_u32, p_out_token) };
    trace_xbox_wait_frame_event_x(
        event_u32,
        timeout_u32,
        flags_u32,
        token_out_present,
        token,
        hr,
    );
    hr
}
}

unsafe fn xbox_wait_frame_event_x_inner(
    this: *mut c_void,
    event: u32,
    timeout_ms: u32,
    p_out_token: usize,
) -> (HRESULT, Option<u64>) {
    if !is_active_device(this) {
        return (E_INVALIDARG, None);
    }
    // SAFETY: `is_active_device(this)` confirmed a live registered `ID3D12Device` pointer.
    let Some(dev) = (unsafe { ID3D12Device::from_raw(this) }) else {
        return (E_INVALIDARG, None);
    };
    if dev.state.device_origin != DeviceOrigin::Xbox {
        return (E_NOTIMPL, None);
    }
    if p_out_token != 0 && !p_out_token.is_multiple_of(align_of::<u64>()) {
        return (E_INVALIDARG, None);
    }
    let outcome = dev
        .state
        .frame_pacer
        .wait_frame_event_for(event, timeout_ms, p_out_token != 0);
    let token = if p_out_token != 0 {
        let allocated = outcome.token;
        dev.state
            .frame_pipeline_token
            .fetch_max(allocated, Ordering::Relaxed);
        // SAFETY: `p_out_token` is non-null and 8-byte aligned; caller owns the output slot.
        unsafe {
            *(p_out_token as *mut u64) = allocated;
        }
        Some(allocated)
    } else {
        None
    };
    (S_OK, token)
}

/// Page size in bytes assumed by Xbox-origin slot-74 virtual memory mappings (`64 KiB`).
const XBOX_VIRTUAL_PAGE_SIZE: u64 = 65_536;

nyxia_guest_fn! {
/// Console-origin slot-74 virtual memory GPU page mapping (`MapVirtualMemoryX`).
///
/// Observed Win64 call shape: `rcx = this`, `rdx = virtual_address`,
/// `r8d = num_pages`, `r9 = p_out` (`*mut u64`); returns `HRESULT`.
pub(super) unsafe extern "win64" fn dev_xbox_map_virtual_memory_x(
    this: *mut c_void,
    a1: usize,
    a2: usize,
    a3: usize,
) -> HRESULT {
    let va = a1 as u64;
    let num_pages = a2 as u32;
    let p_out = a3 as *mut u64;
    let mut byte_len = 0u64;
    let mut out_va = 0u64;
    // SAFETY: Validation of `this` and `p_out` happens inside the inner helper.
    let hr = unsafe {
        xbox_map_virtual_memory_x_inner(
            this,
            a1 as *const c_void,
            num_pages,
            p_out,
            &mut byte_len,
            &mut out_va,
        )
    };
    trace_xbox_map_virtual_memory_x(this, va, num_pages, byte_len, out_va, hr);
    hr
}
}

unsafe fn xbox_map_virtual_memory_x_inner(
    this: *mut c_void,
    virtual_address: *const c_void,
    num_pages: u32,
    p_out: *mut u64,
    out_byte_len: &mut u64,
    out_va: &mut u64,
) -> HRESULT {
    trace_device_slot(74, "MapVirtualMemoryX", this);
    if p_out.is_null() {
        return E_POINTER;
    }
    if !(p_out as usize).is_multiple_of(align_of::<u64>()) {
        return E_INVALIDARG;
    }
    // SAFETY: `p_out` was checked non-null and 8-byte aligned; zeroed before validation failures.
    unsafe { *p_out = 0 };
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
    if virtual_address.is_null() || num_pages == 0 {
        return E_INVALIDARG;
    }
    let Some(byte_len) = u64::from(num_pages).checked_mul(XBOX_VIRTUAL_PAGE_SIZE) else {
        return E_INVALIDARG;
    };
    let va = virtual_address as u64;
    let mut mappings = dev
        .state
        .xbox_virtual_mappings
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    mappings.push(XboxVirtualMemoryMapping {
        va,
        num_pages,
        byte_len,
    });
    // SAFETY: `p_out` was checked non-null and 8-byte aligned.
    unsafe { *p_out = va };
    *out_byte_len = byte_len;
    *out_va = va;
    S_OK
}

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
pub(super) unsafe extern "win64" fn dev_xbox_create_sampler_x(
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

pub(super) struct XboxCreateSrvXTrace {
    pub(super) desc: Option<D3D12_SHADER_RESOURCE_VIEW_DESC_X>,
    pub(super) status: &'static str,
    pub(super) inline_meta: Option<XboxCreateSrvXInlineMeta>,
}

nyxia_guest_fn! {
/// Console-origin slot-70 extended shader resource view creation (`CreateShaderResourceViewX`).
///
/// Shares the Win64 `ID3D12Device8::CreatePlacedResource1` vtable signature; only the four
/// register arguments (`rcx = this`, `rdx = p_resource_desc`, `r8 = p_srv_desc_x`,
/// `r9 = dest_descriptor`) are read and trailing stack parameters are never touched.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "win64" fn dev_xbox_create_shader_resource_view_x(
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

pub(super) unsafe fn xbox_create_shader_resource_view_x_inner(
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
    if p_resource_desc.is_null() || p_srv_desc_x.is_null() {
        trace.status = "skipped-null-desc";
        return E_INVALIDARG;
    }
    let Some(resolved) =
        resolve_descriptor_destination(dev, dest, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    else {
        trace.status = "skipped-invalid-handle";
        return E_INVALIDARG;
    };
    // SAFETY: Both descriptor pointers were checked non-null; copied with unaligned reads.
    let res_desc = unsafe { std::ptr::read_unaligned(p_resource_desc) };
    let srv_desc = unsafe { std::ptr::read_unaligned(p_srv_desc_x) };
    trace.desc = Some(srv_desc);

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
        let (address, rem) = match resolve_or_auto_import_xbox_host_address(
            &dev.state,
            guest_addr,
            requested_size.max(1),
        ) {
            Ok(res) => res,
            Err(reason) => {
                trace_va_translate_miss_with_span(
                    "CreateShaderResourceViewX",
                    reason,
                    requested_size.max(1),
                );
                trace.status = "unmapped-va";
                return S_OK;
            }
        };
        let size = requested_size.min(rem);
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
        if write_shader_descriptor(
            &dev.state,
            &resolved.entry,
            resolved.slot,
            Descriptor::Buffer(bv),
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
        let (entry, is_inline, uploaded_bytes) = match resolve_or_create_xbox_texture(
            &dev.state,
            &res_desc,
            srv_desc.gpu_virtual_address,
            srv_desc.format,
            false,
        ) {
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
            entry.format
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
        let view_desc = TextureViewDesc {
            texture: target_id,
            dimension: view_dimension,
            format: target_fmt,
            aspect: srv_aspect_for_format(srv_desc.format, target_fmt),
            base_mip,
            mip_count,
            base_layer,
            layer_count,
        };
        let view_id = match dev.state.host.create_texture_view(&view_desc) {
            Ok(id) => id,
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
        };
        if !is_inline {
            dev.state
                .deferred_texture_reaper
                .register_child_view(target_id, view_id);
        }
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
            if is_inline {
                dev.state
                    .xbox_inline_texture_views
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push(view_id);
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
            dev.state.host.destroy_texture_view(view_id);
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
pub(super) unsafe extern "win64" fn dev_xbox_create_unordered_access_view_x(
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
        let (address, rem) = match resolve_or_auto_import_xbox_host_address(
            &dev.state,
            guest_addr,
            requested_size.max(1),
        ) {
            Ok(res) => res,
            Err(reason) => {
                trace_va_translate_miss_with_span(
                    "CreateUnorderedAccessViewX",
                    reason,
                    requested_size.max(1),
                );
                trace.status = "unmapped-va";
                return;
            }
        };
        let size = requested_size.min(rem);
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
        if write_shader_descriptor(
            &dev.state,
            &resolved.entry,
            resolved.slot,
            Descriptor::Buffer(bv),
        ) {
            trace.status = "written";
        } else {
            trace.status = "host-write-failed";
        }
    } else if let Some(view_dimension) = match (res_desc.dimension, uav_desc.view_dimension) {
        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 2) => Some(TextureViewDimension::D1),
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 4) => Some(TextureViewDimension::D2),
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 5) => Some(TextureViewDimension::D2Array),
        (D3D12_RESOURCE_DIMENSION_TEXTURE3D, 8) => Some(TextureViewDimension::D3),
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
        let (entry, is_inline, _uploaded_bytes) = match resolve_or_create_xbox_texture(
            &dev.state,
            &res_desc,
            uav_desc.gpu_virtual_address,
            uav_desc.format,
            true,
        ) {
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
            entry.format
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
        let tex_mips = u32::from(entry.mip_levels).max(1);
        let tex_layers = if entry.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            1
        } else {
            u32::from(entry.depth_or_array).max(1)
        };
        let mip_slice = (uav_desc.first_element_or_mip & 0xFFFF_FFFF) as u32;
        if mip_slice >= tex_mips {
            emit_trace(
                entry_is_depth,
                entry.depth_or_array,
                entry.mip_levels,
                view_fmt_name,
                mip_slice,
                1,
                0,
                0,
                "invalid_subresource",
                dual.as_ref().map(|_| "storage"),
            );
            trace.status = "invalid-subresource";
            return;
        }
        let (base_layer, layer_count, uav_sub) = match view_dimension {
            TextureViewDimension::D1 | TextureViewDimension::D3 => (0u32, 1u32, None),
            TextureViewDimension::D2 => (
                0u32,
                1u32,
                Some(UavTextureSubresource {
                    base_mip: mip_slice,
                    base_layer: 0,
                    layer_count: 1,
                }),
            ),
            TextureViewDimension::D2Array => {
                let first_layer = (uav_desc.first_element_or_mip >> 32) as u32;
                if first_layer >= tex_layers {
                    emit_trace(
                        entry_is_depth,
                        entry.depth_or_array,
                        entry.mip_levels,
                        view_fmt_name,
                        mip_slice,
                        1,
                        first_layer,
                        0,
                        "invalid_subresource",
                        dual.as_ref().map(|_| "storage"),
                    );
                    trace.status = "invalid-subresource";
                    return;
                }
                let rem = tex_layers - first_layer;
                let raw_count = uav_desc.num_elements_or_plane;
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
                        mip_slice,
                        1,
                        first_layer,
                        0,
                        "invalid_subresource",
                        dual.as_ref().map(|_| "storage"),
                    );
                    trace.status = "invalid-subresource";
                    return;
                }
                (
                    first_layer,
                    count,
                    Some(UavTextureSubresource {
                        base_mip: mip_slice,
                        base_layer: first_layer,
                        layer_count: count,
                    }),
                )
            }
            _ => {
                emit_trace(
                    entry_is_depth,
                    entry.depth_or_array,
                    entry.mip_levels,
                    view_fmt_name,
                    mip_slice,
                    1,
                    0,
                    0,
                    "unsupported_dimension",
                    dual.as_ref().map(|_| "storage"),
                );
                trace.status = "unsupported_dimension";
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
        let view_id = match dev.state.host.create_texture_view(&view_desc) {
            Ok(id) => id,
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
        };
        if !is_inline {
            dev.state
                .deferred_texture_reaper
                .register_child_view(target_id, view_id);
        }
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
            if is_inline {
                dev.state
                    .xbox_inline_texture_views
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push(view_id);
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
            dev.state.host.destroy_texture_view(view_id);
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
pub(super) fn xbox_slot133_dual_depth_uav_desc(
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

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_placed_buffer_import_size(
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
                    new_resource_with_aliased_host_import(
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
                        Arc::clone(&dev.state.uma_importer) as Arc<dyn std::any::Any + Send + Sync>,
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
                    let tail_bleeds_other_physical = candidate_import_size.is_some_and(|size| {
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
                                p.pin_readable(effective_va as usize, import_size as usize)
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
                                let buffer_addrs = Arc::clone(&dev.state.buffer_addrs);
                                let on_drop: Box<dyn FnOnce() + Send + Sync> =
                                    Box::new(move || {
                                        buffer_addrs.remove_by_id(buf_id);
                                    });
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
                                let buffer_addrs = Arc::clone(&dev.state.buffer_addrs);
                                let on_drop: Box<dyn FnOnce() + Send + Sync> =
                                    Box::new(move || {
                                        buffer_addrs.remove_by_id(buf_id);
                                    });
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
                        new_resource_with_aliased_host_import(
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
                            if is_committed_readable_guest_range(&query, effective_va, rd.width) {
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
                            let mut mapped = match dev.state.host.map_buffer(buf_id, 0, rd.width) {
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
                        new_resource_with_guest_va_sync(
                            Arc::clone(&dev.state.host),
                            ResourceHandle::Buffer(buf_id),
                            rd,
                            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                            D3D12_HEAP_FLAG_NONE,
                            MemoryClass::Upload,
                            resource_location,
                            &dev.state.upload_tracker,
                            guest_va_sync,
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
                new_resource(
                    Arc::clone(&dev.state.host),
                    ResourceHandle::Buffer(buf_id),
                    rd,
                    D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                    D3D12_HEAP_FLAG_NONE,
                    MemoryClass::Device,
                    resource_location,
                    &dev.state.upload_tracker,
                )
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
                let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
                    resource_location as usize,
                    layout,
                    query,
                    rd.format,
                    format,
                    tex_id,
                    tex_desc.initial_state,
                    Arc::clone(dev.state.upload_tracker.staging_reaper()),
                ));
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
/// Public `CreateCommittedResource3`-style Win64 call shape:
/// `rcx = this`, `rdx = pHeapProperties`, `r8d = HeapFlags`, `r9 = pDesc`,
/// `[rsp+0x28] = InitialLayout`, `[rsp+0x30] = pOptimizedClearValue`,
/// `[rsp+0x38] = pProtectedSession`, `[rsp+0x40] = NumCastableFormats`,
/// `[rsp+0x48] = pCastableFormats`, `[rsp+0x50] = riidResource`,
/// `[rsp+0x58] = ppvResource`. The descriptor is read only through its common 52-byte
/// prefix (through `Flags`); the `D3D12_RESOURCE_DESC1` sampler-feedback tail is never read.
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
            p_desc as *const D3D12_RESOURCE_DESC,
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
    p_desc: *const D3D12_RESOURCE_DESC,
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
    // SAFETY: Non-null guest descriptor pointer; only the common 52-byte prefix is read.
    let rd = unsafe { read_resource_desc_prefix(p_desc) };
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

struct XboxCreateComputePipelineStateXTrace {
    desc: Option<D3D12_COMPUTE_PIPELINE_STATE_DESC>,
    riid: Option<GUID>,
}

nyxia_guest_fn! {
/// Console-origin `ID3D12Device` slot-62 compute pipeline-state creation extension
/// (`CreateComputePipelineStateX`).
///
/// Observed console Win64 call shape: `rcx = this`, `rdx = desc`
/// (`*const D3D12_COMPUTE_PIPELINE_STATE_DESC`), `r8d = extension_count`, `r9 = extensions`
/// (opaque, never dereferenced), `[rsp+0x28] = riid`, `[rsp+0x30] = pp_pipeline_state`.
/// Only the low 32 bits of `r8` are consumed; the two stack words are read by the widened
/// [`ID3D12DeviceSlot62Fn`] parameter list.
pub(crate) unsafe extern "win64" fn dev_xbox_create_compute_pipeline_state_x(
    this: *mut c_void,
    desc: usize,
    extension_count: usize,
    extensions: usize,
    riid: usize,
    pp_pipeline_state: usize,
) -> HRESULT {
    let extension_count = extension_count as u32;
    let mut trace = XboxCreateComputePipelineStateXTrace {
        desc: None,
        riid: None,
    };
    // SAFETY: Same pointer contract as this thunk; validation happens inside the inner helper.
    let hr = unsafe {
        xbox_create_compute_pipeline_state_x_inner(
            this,
            desc as *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
            extension_count,
            extensions as *const c_void,
            riid as *const GUID,
            pp_pipeline_state as *mut *mut c_void,
            &mut trace,
        )
    };
    trace_xbox_create_compute_pipeline_state_x(
        this,
        extension_count,
        extensions != 0,
        trace.desc,
        trace.riid.as_ref(),
        pp_pipeline_state != 0,
        hr,
    );
    hr
}
}

#[allow(clippy::too_many_arguments)]
unsafe fn xbox_create_compute_pipeline_state_x_inner(
    this: *mut c_void,
    desc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
    extension_count: u32,
    extensions: *const c_void,
    riid: *const GUID,
    pp_pipeline_state: *mut *mut c_void,
    trace: &mut XboxCreateComputePipelineStateXTrace,
) -> HRESULT {
    trace_device_slot(62, "CreateComputePipelineStateX", this);
    if pp_pipeline_state.is_null() {
        return E_POINTER;
    }
    if (pp_pipeline_state as usize) % align_of::<*mut c_void>() != 0 {
        return E_INVALIDARG;
    }
    // SAFETY: Non-null, aligned out pointer; zeroed once before any other validation.
    unsafe { *pp_pipeline_state = std::ptr::null_mut() };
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
    if desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Non-null guest descriptor pointer; copied once with an unaligned 56-byte read.
    let d = unsafe { std::ptr::read_unaligned(desc.cast::<D3D12_COMPUTE_PIPELINE_STATE_DESC>()) };
    trace.desc = Some(d);
    let (root_sig, rs_meta) = match unsafe { validate_compute_pipeline_state(&d) } {
        Ok(validated) => validated,
        Err(hr) => return hr,
    };
    if extension_count != 0 {
        if extensions.is_null() {
            return E_INVALIDARG;
        }
        return E_NOTIMPL;
    }
    let pso = match unsafe { create_compute_pipeline_state_object(dev, &d, root_sig, &rs_meta) } {
        Ok(pso) => pso,
        Err(hr) => return hr,
    };
    // Read `riid` exactly once only after validation, compilation, and host creation succeed.
    let riid_copy: Option<GUID> = if riid.is_null() {
        None
    } else {
        // SAFETY: Caller passes a readable GUID when `riid` is non-null; unaligned read allowed.
        Some(unsafe { std::ptr::read_unaligned(riid) })
    };
    trace.riid = riid_copy;
    let riid_ptr: *const GUID = match riid_copy.as_ref() {
        Some(guid) => guid as *const GUID,
        None => std::ptr::null(),
    };
    return_com_interface(pso, riid_ptr, pp_pipeline_state)
}
