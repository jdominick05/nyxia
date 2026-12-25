use std::ffi::c_void;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::gdk::{E_NOINTERFACE, E_POINTER, S_OK};
use crate::heap::HEAP_ZERO_MEMORY;
use crate::kernel::abi;
use crate::win32_extra::GUID;
use crate::xaudio2::WaveFormatEx;

use super::helpers::{default_stereo_float_extensible, query_interface_impl, write_null_ppv};
use super::types::{
    DEFAULT_BUFFER_FRAMES, DEFAULT_PERIOD_HNS, E_OUTOFMEMORY, IID_IAUDIO_CLIENT,
    WaveFormatExtensible,
};

/// COM vtable for `IAudioClient` (15 slots).
#[repr(C)]
pub struct IAudioClientVtbl {
    /// Slot 0: `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 1: `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 2: `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 3: `IAudioClient::Initialize`.
    pub initialize: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            i64,
            i64,
            *const WaveFormatEx,
            *const GUID,
        ) -> i32
    ),
    /// Slot 4: `IAudioClient::GetBufferSize`.
    pub get_buffer_size:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
    /// Slot 5: `IAudioClient::GetStreamLatency`.
    pub get_stream_latency:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut i64) -> i32),
    /// Slot 6: `IAudioClient::GetCurrentPadding`.
    pub get_current_padding:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
    /// Slot 7: `IAudioClient::IsFormatSupported`.
    pub is_format_supported: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const WaveFormatEx,
            *mut *mut WaveFormatEx,
        ) -> i32
    ),
    /// Slot 8: `IAudioClient::GetMixFormat`.
    pub get_mix_format:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut WaveFormatEx) -> i32),
    /// Slot 9: `IAudioClient::GetDevicePeriod`.
    pub get_device_period:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut i64, *mut i64) -> i32),
    /// Slot 10: `IAudioClient::Start`.
    pub start: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// Slot 11: `IAudioClient::Stop`.
    pub stop: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// Slot 12: `IAudioClient::Reset`.
    pub reset: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// Slot 13: `IAudioClient::SetEventHandle`.
    pub set_event_handle:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32),
    /// Slot 14: `IAudioClient::GetService`.
    pub get_service: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
}

#[repr(C)]
struct AudioClientObject {
    vtbl: *const IAudioClientVtbl,
    ref_count: AtomicU32,
}

pub(super) fn new_audio_client() -> *mut c_void {
    Box::into_raw(Box::new(AudioClientObject {
        vtbl: &*AUDIO_CLIENT_VTBL,
        ref_count: AtomicU32::new(1),
    }))
    .cast::<c_void>()
}

// ============================================================================
// IAudioClient implementation
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn ac_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to shared `IUnknown::QueryInterface` helper.
    unsafe {
        query_interface_impl(this, riid, ppv, ac_add_ref, |iid| {
            iid == IID_IAUDIO_CLIENT
        })
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `AudioClientObject`.
    let obj = unsafe { &*this.cast::<AudioClientObject>() };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `AudioClientObject`.
    let obj = unsafe { &*this.cast::<AudioClientObject>() };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped.
        drop(unsafe { Box::from_raw(this.cast::<AudioClientObject>()) });
    }
    prev.saturating_sub(1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_initialize(
    _this: *mut c_void,
    _share_mode: u32,
    _stream_flags: u32,
    _hns_buffer_duration: i64,
    _hns_periodicity: i64,
    _p_format: *const WaveFormatEx,
    _audio_session_guid: *const GUID,
) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_get_buffer_size(
    _this: *mut c_void,
    p_num_buffer_frames: *mut u32,
) -> i32 {
    if p_num_buffer_frames.is_null() {
        return E_POINTER;
    }
    // SAFETY: `p_num_buffer_frames` is non-null.
    unsafe { *p_num_buffer_frames = DEFAULT_BUFFER_FRAMES };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_get_stream_latency(
    _this: *mut c_void,
    phns_latency: *mut i64,
) -> i32 {
    if phns_latency.is_null() {
        return E_POINTER;
    }
    // SAFETY: `phns_latency` is non-null.
    unsafe { *phns_latency = DEFAULT_PERIOD_HNS };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_get_current_padding(
    _this: *mut c_void,
    p_num_padding_frames: *mut u32,
) -> i32 {
    if p_num_padding_frames.is_null() {
        return E_POINTER;
    }
    // SAFETY: `p_num_padding_frames` is non-null.
    unsafe { *p_num_padding_frames = 0 };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_is_format_supported(
    _this: *mut c_void,
    _share_mode: u32,
    p_format: *const WaveFormatEx,
    pp_closest_match: *mut *mut WaveFormatEx,
) -> i32 {
    if !pp_closest_match.is_null() {
        // SAFETY: `pp_closest_match` is non-null.
        unsafe { *pp_closest_match = std::ptr::null_mut() };
    }
    if p_format.is_null() {
        return E_POINTER;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_get_mix_format(
    _this: *mut c_void,
    pp_device_format: *mut *mut WaveFormatEx,
) -> i32 {
    if pp_device_format.is_null() {
        return E_POINTER;
    }
    // SAFETY: `pp_device_format` is non-null.
    unsafe { *pp_device_format = std::ptr::null_mut() };
    let heap = abi::win64_get_process_heap();
    let ptr = abi::win64_heap_alloc(
        heap,
        HEAP_ZERO_MEMORY,
        std::mem::size_of::<WaveFormatExtensible>(),
    );
    if ptr == 0 {
        return E_OUTOFMEMORY;
    }
    let fmt = default_stereo_float_extensible();
    let out = ptr as *mut WaveFormatExtensible;
    // SAFETY: `win64_heap_alloc` returned a writable 40-byte buffer.
    unsafe {
        std::ptr::write_unaligned(out, fmt);
        *pp_device_format = out.cast::<WaveFormatEx>();
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_get_device_period(
    _this: *mut c_void,
    phns_default_device_period: *mut i64,
    phns_minimum_device_period: *mut i64,
) -> i32 {
    if phns_default_device_period.is_null() && phns_minimum_device_period.is_null() {
        return E_POINTER;
    }
    if !phns_default_device_period.is_null() {
        // SAFETY: non-null checked above.
        unsafe { *phns_default_device_period = DEFAULT_PERIOD_HNS };
    }
    if !phns_minimum_device_period.is_null() {
        // SAFETY: non-null checked above.
        unsafe { *phns_minimum_device_period = DEFAULT_PERIOD_HNS };
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_start(_this: *mut c_void) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_stop(_this: *mut c_void) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_reset(_this: *mut c_void) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_set_event_handle(
    _this: *mut c_void,
    _event_handle: *mut c_void,
) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn ac_get_service(
    _this: *mut c_void,
    _riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(ppv) } {
        return E_POINTER;
    }
    E_NOINTERFACE
}
}

static AUDIO_CLIENT_VTBL: LazyLock<IAudioClientVtbl> = LazyLock::new(|| {
    let mut v = IAudioClientVtbl {
        query_interface: ac_query_interface,
        add_ref: ac_add_ref,
        release: ac_release,
        initialize: ac_initialize,
        get_buffer_size: ac_get_buffer_size,
        get_stream_latency: ac_get_stream_latency,
        get_current_padding: ac_get_current_padding,
        is_format_supported: ac_is_format_supported,
        get_mix_format: ac_get_mix_format,
        get_device_period: ac_get_device_period,
        start: ac_start,
        stop: ac_stop,
        reset: ac_reset,
        set_event_handle: ac_set_event_handle,
        get_service: ac_get_service,
    };
    // SAFETY: `IAudioClientVtbl` is `#[repr(C)]` containing only fn pointers.
    unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
    v
});
