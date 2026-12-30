//! Xbox `PresentX` slot handler and its trace helpers.

use std::ffi::c_void;
use std::mem::{align_of, size_of};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::com::{E_INVALIDARG, HRESULT};
use crate::resource::{ID3D12Resource, ResourceHandle};

use super::diag::emit_queue_diag_line;
use super::planes::read_planes;
use super::{
    D3D12XBOX_PRESENT_PLANE_PARAMETERS, ID3D12CommandQueue, QUEUE_PRESENT_X_INITIAL_CAP,
    QUEUE_PRESENT_X_MULTIPLANE_CAP, QUEUE_PRESENT_X_SAMPLE_WINDOWS,
    XBOX_QUEUE_PRESENT_X_MAX_PLANES, is_active_queue,
};

nyxia_guest_fn! {
/// Xbox `ID3D12CommandQueue::PresentX` handler (vtable slot `32`, discovery index `13`,
/// byte offset `0x100`).
///
/// Validates the active queue pointer and plane count (`1..=4`). One plane is presented by
/// [`CommandQueueState::present_resource_ptr`], and needs a resource; several are composed by
/// `CommandQueueState::present_planes`, which leaves out what it cannot show.
pub(super) unsafe extern "win64" fn xbox_queue_present_x(
    this: *mut c_void,
    plane_count: usize,
    p_plane_params: usize,
    _p_present_params: usize,
) -> i32 {
    if !is_active_queue(this) {
        trace_present_x(0, 0, 0, None, None, E_INVALIDARG);
        return E_INVALIDARG;
    }
    let planes = plane_count as u32;
    if !(1..=XBOX_QUEUE_PRESENT_X_MAX_PLANES).contains(&planes) || p_plane_params == 0 {
        trace_present_x(planes, 0, 0, None, None, E_INVALIDARG);
        return E_INVALIDARG;
    }
    // SAFETY: Caller passes a readable array of at least `planes` elements of
    // `D3D12XBOX_PRESENT_PLANE_PARAMETERS`; `read_unaligned` tolerates arbitrary alignment.
    let plane0 = unsafe {
        std::ptr::read_unaligned(p_plane_params as *const D3D12XBOX_PRESENT_PLANE_PARAMETERS)
    };
    let missing = plane0.resource_count == 0 || plane0.pp_resources.is_null();
    if planes == 1 && missing {
        trace_present_x(planes, plane0.token, plane0.resource_count, None, None, E_INVALIDARG);
        return E_INVALIDARG;
    }
    // SAFETY: `plane0.pp_resources` was checked non-null and `plane0.resource_count > 0`;
    // `read_unaligned` tolerates arbitrary alignment.
    let res_ptr = if missing {
        std::ptr::null_mut()
    } else {
        unsafe { std::ptr::read_unaligned(plane0.pp_resources) }
    };
    // SAFETY: `this` is registered in `ACTIVE_QUEUES`, so it refers to a live
    // `ID3D12CommandQueue` COM object for the duration of this call.
    let Some(queue) = (unsafe { ID3D12CommandQueue::from_raw(this) }) else {
        trace_present_x(planes, plane0.token, plane0.resource_count, None, None, E_INVALIDARG);
        return E_INVALIDARG;
    };
    let (trace_call, plane0_tex, plane1_tex) = if crate::trace::d3d12_trace_enabled() {
        let call = should_emit_present_x_trace(
            &QUEUE_PRESENT_X_TRACE_ORDINAL,
            &QUEUE_PRESENT_X_MULTIPLANE_COUNT,
            planes,
        );
        let (p0, p1) = if call.is_some() {
            let p0 = live_resource_texture_id(res_ptr);
            let p1 = if planes >= 2 {
                // SAFETY: `planes >= 2`, so caller supplies at least 2 elements at the 72-byte
                // `D3D12XBOX_PRESENT_PLANE_PARAMETERS` stride; `read_unaligned` tolerates arbitrary
                // alignment, and `plane_resource0_texture_id` validates pointers before reading.
                (p_plane_params as usize)
                    .checked_add(size_of::<D3D12XBOX_PRESENT_PLANE_PARAMETERS>())
                    .and_then(|addr| unsafe {
                        let plane1 = std::ptr::read_unaligned(
                            addr as *const D3D12XBOX_PRESENT_PLANE_PARAMETERS,
                        );
                        plane_resource0_texture_id(&plane1)
                    })
            } else {
                None
            };
            (p0, p1)
        } else {
            (None, None)
        };
        (call, p0, p1)
    } else {
        (None, None, None)
    };
    let hr = if planes == 1 {
        // SAFETY: `present_resource_ptr` rejects null and misaligned resource pointers.
        unsafe { queue.state.present_resource_ptr(res_ptr) }
    } else {
        // SAFETY: The caller supplies `planes` plane parameters, checked to be at most four.
        let all = unsafe { read_planes(p_plane_params, planes) };
        queue.state.present_planes(&all)
    };
    if hr == crate::com::S_OK {
        queue.state.notify_present_x_completed(plane0.token);
    }
    if let Some(call) = trace_call {
        emit_queue_diag_line(&format_present_x_trace(
            call,
            planes,
            plane0.token,
            plane0.resource_count,
            plane0_tex,
            plane1_tex,
            hr,
        ));
    }
    hr
}
}

/// Safely extract an opaque texture ID from a live `ID3D12Resource` pointer, validating
/// non-nullness, alignment, and `ACTIVE_RESOURCES` membership before dereferencing.
pub(super) fn live_resource_texture_id(res_ptr: *mut c_void) -> Option<u64> {
    if res_ptr.is_null()
        || !(res_ptr as usize).is_multiple_of(align_of::<ID3D12Resource>())
        || !crate::resource::is_active_resource(res_ptr)
    {
        return None;
    }
    // SAFETY: `res_ptr` was checked non-null, aligned, and registered in `ACTIVE_RESOURCES`.
    let res = unsafe { ID3D12Resource::from_raw(res_ptr) }?;
    match res.state.inner.handle {
        ResourceHandle::Texture { id, .. } => Some(crate::trace::opaque_texture_id(id)),
        ResourceHandle::Buffer(_) => None,
    }
}

/// Safely extract the first resource's opaque texture ID from a copied `PresentX` plane struct.
///
/// # Safety
/// If `plane.pp_resources` is non-null and `plane.resource_count > 0`, it must point to at least
/// one readable `*mut c_void`.
pub(super) unsafe fn plane_resource0_texture_id(
    plane: &D3D12XBOX_PRESENT_PLANE_PARAMETERS,
) -> Option<u64> {
    if plane.resource_count == 0
        || plane.pp_resources.is_null()
        || !(plane.pp_resources as usize).is_multiple_of(align_of::<*mut c_void>())
    {
        return None;
    }
    // SAFETY: `pp_resources` was checked non-null, aligned, and `resource_count > 0`.
    let res_ptr = unsafe { std::ptr::read_unaligned(plane.pp_resources) };
    live_resource_texture_id(res_ptr)
}

/// Process-wide `PresentX` call counter; touched only when `NYXIA_TRACE_D3D12` is set.
static QUEUE_PRESENT_X_TRACE_ORDINAL: AtomicU64 = AtomicU64::new(0);

/// Separate cap counter for the first 8 `PresentX` calls with `plane_count > 1`.
static QUEUE_PRESENT_X_MULTIPLANE_COUNT: AtomicU32 = AtomicU32::new(0);

pub(super) fn format_present_x_trace(
    call: u64,
    plane_count: u32,
    token: u64,
    resource_count: u32,
    plane0_tex: Option<u64>,
    plane1_tex: Option<u64>,
    hr: HRESULT,
) -> String {
    let mut p0 = String::with_capacity(20);
    let mut p1 = String::with_capacity(20);
    match plane0_tex {
        Some(id) => p0.push_str(&id.to_string()),
        None => p0.push_str("none"),
    }
    match plane1_tex {
        Some(id) => p1.push_str(&id.to_string()),
        None => p1.push_str("none"),
    }
    format!(
        "[nyxia-d3d12] ID3D12CommandQueue::PresentX (call={call}, plane_count={plane_count}, token={token}, resource_count={resource_count}, plane0_tex={p0}, plane1_tex={p1}) -> hr={}",
        crate::trace::format_hr(hr)
    )
}

pub(super) fn should_emit_present_x_trace(
    ordinal_counter: &AtomicU64,
    multiplane_counter: &AtomicU32,
    plane_count: u32,
) -> Option<u64> {
    let ordinal = ordinal_counter.fetch_add(1, Ordering::Relaxed);
    if crate::trace::should_trace_sampled_ordinal(
        ordinal,
        QUEUE_PRESENT_X_INITIAL_CAP,
        QUEUE_PRESENT_X_SAMPLE_WINDOWS,
    ) {
        return Some(ordinal);
    }
    if plane_count > 1
        && crate::trace::take_saturating_trace_budget(
            multiplane_counter,
            QUEUE_PRESENT_X_MULTIPLANE_CAP,
        )
    {
        return Some(ordinal);
    }
    None
}

fn trace_present_x(
    plane_count: u32,
    token: u64,
    resource_count: u32,
    plane0_tex: Option<u64>,
    plane1_tex: Option<u64>,
    hr: HRESULT,
) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    let Some(call) = should_emit_present_x_trace(
        &QUEUE_PRESENT_X_TRACE_ORDINAL,
        &QUEUE_PRESENT_X_MULTIPLANE_COUNT,
        plane_count,
    ) else {
        return;
    };
    emit_queue_diag_line(&format_present_x_trace(
        call,
        plane_count,
        token,
        resource_count,
        plane0_tex,
        plane1_tex,
        hr,
    ));
}
