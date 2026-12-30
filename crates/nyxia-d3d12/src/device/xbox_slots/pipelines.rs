//! Xbox-origin pipeline-state device slots (`CreatePipelineState` slot 86 and `CreateComputePipelineStateX` slot 62).

use crate::com::{E_INVALIDARG, E_NOTIMPL, E_POINTER, GUID, HRESULT};
use crate::device::return_device_child;
use crate::trace::{
    record_pso_create_call, trace_create_pipeline_state_slot, trace_device_slot,
    trace_xbox_create_compute_pipeline_state_x,
};
use crate::types::{D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_PIPELINE_STATE_STREAM_DESC};
use std::ffi::c_void;
use std::mem::align_of;

use super::super::pipelines::{
    CreatePipelineStateTrace, create_compute_pipeline_state_object, create_pipeline_state_inner,
    validate_compute_pipeline_state,
};
use super::super::{DeviceOrigin, ID3D12Device, is_active_device};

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
    record_pso_create_call(62);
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
    return_device_child(this, pso, riid_ptr, pp_pipeline_state)
}
