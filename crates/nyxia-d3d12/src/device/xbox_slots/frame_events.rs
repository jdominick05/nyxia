//! Xbox-origin frame pacing and event slots (`SetFrameIntervalX` slot 78, `ScheduleFrameEventX` slot 79, `WaitFrameEventX` slot 80).

use crate::com::{E_INVALIDARG, E_NOTIMPL, HRESULT, S_OK};
use crate::trace::{
    d3d12_trace_enabled, trace_device_slot, trace_xbox_schedule_frame_event_x,
    trace_xbox_set_frame_interval_x,
};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use super::super::{DeviceOrigin, ID3D12Device, is_active_device};

nyxia_guest_fn! {
/// Console-origin slot-78 `SetFrameIntervalX` (observed Xbox ABI, ABI-widened wrapper).
///
/// Observed live layout: `rcx = this`, `rdx = pOutput` (opaque output pointer, may be null),
/// `r8d = PeriodMicroseconds`, `r9d = MaxFrameLatency`, `[rsp+0x28] = Flags`; returns
/// `HRESULT`. Trailing words of the widened signature are unread. `pOutput` is never
/// dereferenced; the interval/latency values are recorded on the device as pacing state.
pub(in crate::device) unsafe extern "win64" fn dev_xbox_set_frame_interval_x(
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
pub(in crate::device) unsafe extern "win64" fn dev_xbox_schedule_frame_event_x(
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
pub(in crate::device) fn allocate_frame_pipeline_token(counter: &AtomicU64) -> u64 {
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
