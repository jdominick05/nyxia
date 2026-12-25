use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::gdk::{E_INVALIDARG, E_NOINTERFACE, E_POINTER, S_OK};
use crate::kernel::KernelContext;
use crate::win32_extra::GUID;
use crate::xaudio2::WaveFormatEx;

use super::helpers::{
    default_mono_float_format, is_supported_spatial_format, query_interface_impl, read_guid,
    write_null_ppv,
};
use super::types::{
    AUDCLNT_E_UNSUPPORTED_FORMAT, AUDIO_OBJECT_TYPE_BACK_LEFT, AUDIO_OBJECT_TYPE_BACK_RIGHT,
    AUDIO_OBJECT_TYPE_FRONT_CENTER, AUDIO_OBJECT_TYPE_FRONT_LEFT, AUDIO_OBJECT_TYPE_FRONT_RIGHT,
    AUDIO_OBJECT_TYPE_LOW_FREQUENCY, AUDIO_OBJECT_TYPE_SIDE_LEFT, AUDIO_OBJECT_TYPE_SIDE_RIGHT,
    DEFAULT_BUFFER_FRAMES, IID_IAUDIO_FORMAT_ENUMERATOR, IID_ISPATIAL_AUDIO_CLIENT,
    IID_ISPATIAL_AUDIO_OBJECT, IID_ISPATIAL_AUDIO_OBJECT_BASE,
    IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE,
    IID_IUNKNOWN, MAX_DYNAMIC_OBJECT_COUNT, PropVariant, SPATIAL_OBJECT_BUFFER_BYTES,
    SPTLAUDCLNT_E_STREAM_NOT_AVAILABLE, SpatialAudioObjectRenderStreamActivationParams, VT_BLOB,
};

const SPATIAL_PUMP_PERIOD: Duration = Duration::from_millis(10);

/// COM vtable for `ISpatialAudioClient` (11 slots).
#[repr(C)]
pub struct ISpatialAudioClientVtbl {
    /// Slot 0: `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 1: `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 2: `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 3: `ISpatialAudioClient::GetStaticObjectPosition`.
    pub get_static_object_position: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *mut f32, *mut f32, *mut f32) -> i32
    ),
    /// Slot 4: `ISpatialAudioClient::GetNativeStaticObjectTypeMask`.
    pub get_native_static_object_type_mask:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
    /// Slot 5: `ISpatialAudioClient::GetMaxDynamicObjectCount`.
    pub get_max_dynamic_object_count:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
    /// Slot 6: `ISpatialAudioClient::GetSupportedAudioObjectFormatEnumerator`.
    pub get_supported_audio_object_format_enumerator:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32),
    /// Slot 7: `ISpatialAudioClient::GetMaxFrameCount`.
    pub get_max_frame_count: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const WaveFormatEx, *mut u32) -> i32
    ),
    /// Slot 8: `ISpatialAudioClient::IsAudioObjectFormatSupported`.
    pub is_audio_object_format_supported:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const WaveFormatEx) -> i32),
    /// Slot 9: `ISpatialAudioClient::IsSpatialAudioStreamAvailable`.
    pub is_spatial_audio_stream_available: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> i32
    ),
    /// Slot 10: `ISpatialAudioClient::ActivateSpatialAudioStream`.
    pub activate_spatial_audio_stream: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const PropVariant,
            *const GUID,
            *mut *mut c_void,
        ) -> i32
    ),
}

/// COM vtable for `IAudioFormatEnumerator` (5 slots).
#[repr(C)]
pub struct IAudioFormatEnumeratorVtbl {
    /// Slot 0: `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 1: `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 2: `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 3: `IAudioFormatEnumerator::GetCount`.
    pub get_count: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
    /// Slot 4: `IAudioFormatEnumerator::GetFormat`.
    pub get_format: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *mut *mut WaveFormatEx) -> i32
    ),
}

/// COM vtable for `ISpatialAudioObjectRenderStream` (11 slots).
#[repr(C)]
pub struct ISpatialAudioObjectRenderStreamVtbl {
    /// Slot 0: `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 1: `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 2: `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 3: `ISpatialAudioObjectRenderStreamBase::GetAvailableDynamicObjectCount`.
    pub get_available_dynamic_object_count:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
    /// Slot 4: `ISpatialAudioObjectRenderStreamBase::GetService`.
    pub get_service: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 5: `ISpatialAudioObjectRenderStreamBase::Start`.
    pub start: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// Slot 6: `ISpatialAudioObjectRenderStreamBase::Stop`.
    pub stop: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// Slot 7: `ISpatialAudioObjectRenderStreamBase::Reset`.
    pub reset: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// Slot 8: `ISpatialAudioObjectRenderStreamBase::BeginUpdatingAudioObjects`.
    pub begin_updating_audio_objects:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> i32),
    /// Slot 9: `ISpatialAudioObjectRenderStreamBase::EndUpdatingAudioObjects`.
    pub end_updating_audio_objects:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> i32),
    /// Slot 10: `ISpatialAudioObjectRenderStream::ActivateSpatialAudioObject`.
    pub activate_spatial_audio_object:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32),
}

/// COM vtable for `ISpatialAudioObject` (9 slots).
#[repr(C)]
pub struct ISpatialAudioObjectVtbl {
    /// Slot 0: `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32
    ),
    /// Slot 1: `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 2: `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
    /// Slot 3: `ISpatialAudioObjectBase::GetBuffer`.
    pub get_buffer:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut u8, *mut u32) -> i32),
    /// Slot 4: `ISpatialAudioObjectBase::SetEndOfStream`.
    pub set_end_of_stream: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32) -> i32),
    /// Slot 5: `ISpatialAudioObjectBase::IsActive`.
    pub is_active: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut i32) -> i32),
    /// Slot 6: `ISpatialAudioObjectBase::GetAudioObjectType`.
    pub get_audio_object_type:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32),
    /// Slot 7: `ISpatialAudioObject::SetPosition`.
    pub set_position:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, f32, f32, f32) -> i32),
    /// Slot 8: `ISpatialAudioObject::SetVolume`.
    pub set_volume: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, f32) -> i32),
}

#[repr(C)]
struct SpatialAudioClientObject {
    vtbl: *const ISpatialAudioClientVtbl,
    ref_count: AtomicU32,
}

#[repr(C)]
struct AudioFormatEnumeratorObject {
    vtbl: *const IAudioFormatEnumeratorVtbl,
    ref_count: AtomicU32,
    format: Box<WaveFormatEx>,
}

struct RenderStreamState {
    started: bool,
    updating: bool,
    stop_signal: Option<Arc<(Mutex<bool>, Condvar)>>,
    pump_thread: Option<JoinHandle<()>>,
}

#[repr(C)]
struct SpatialAudioObjectRenderStreamObject {
    vtbl: *const ISpatialAudioObjectRenderStreamVtbl,
    ref_count: AtomicU32,
    max_dynamic_object_count: u32,
    event_handle: u64,
    kernel_ctx: Option<Weak<KernelContext>>,
    state: Mutex<RenderStreamState>,
}

impl SpatialAudioObjectRenderStreamObject {
    fn stop_pump(&self, clear_updating: bool) {
        let (stop_signal, pump_thread) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.started = false;
            if clear_updating {
                st.updating = false;
            }
            (st.stop_signal.take(), st.pump_thread.take())
        };
        if let Some(sig) = stop_signal {
            let (lock, cv) = &*sig;
            let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
            *stopped = true;
            cv.notify_all();
        }
        if let Some(handle) = pump_thread {
            let _ = handle.join();
        }
    }
}

impl Drop for SpatialAudioObjectRenderStreamObject {
    fn drop(&mut self) {
        self.stop_pump(true);
    }
}

#[repr(C)]
struct SpatialAudioObject {
    vtbl: *const ISpatialAudioObjectVtbl,
    ref_count: AtomicU32,
    obj_type: u32,
    active: AtomicBool,
    position: Mutex<[f32; 3]>,
    volume_bits: AtomicU32,
    buffer: Box<[u8; SPATIAL_OBJECT_BUFFER_BYTES]>,
}

pub(super) fn new_spatial_audio_client() -> *mut c_void {
    Box::into_raw(Box::new(SpatialAudioClientObject {
        vtbl: &*SPATIAL_AUDIO_CLIENT_VTBL,
        ref_count: AtomicU32::new(1),
    }))
    .cast::<c_void>()
}

fn new_audio_format_enumerator() -> *mut c_void {
    Box::into_raw(Box::new(AudioFormatEnumeratorObject {
        vtbl: &*AUDIO_FORMAT_ENUMERATOR_VTBL,
        ref_count: AtomicU32::new(1),
        format: Box::new(default_mono_float_format()),
    }))
    .cast::<c_void>()
}

fn new_spatial_audio_render_stream(
    max_dynamic_object_count: u32,
    event_handle: u64,
    kernel_ctx: Option<Weak<KernelContext>>,
) -> *mut c_void {
    Box::into_raw(Box::new(SpatialAudioObjectRenderStreamObject {
        vtbl: &*SPATIAL_AUDIO_OBJECT_RENDER_STREAM_VTBL,
        ref_count: AtomicU32::new(1),
        max_dynamic_object_count: max_dynamic_object_count.min(MAX_DYNAMIC_OBJECT_COUNT),
        event_handle,
        kernel_ctx,
        state: Mutex::new(RenderStreamState {
            started: false,
            updating: false,
            stop_signal: None,
            pump_thread: None,
        }),
    }))
    .cast::<c_void>()
}

fn new_spatial_audio_object(obj_type: u32) -> *mut c_void {
    Box::into_raw(Box::new(SpatialAudioObject {
        vtbl: &*SPATIAL_AUDIO_OBJECT_VTBL,
        ref_count: AtomicU32::new(1),
        obj_type,
        active: AtomicBool::new(true),
        position: Mutex::new([0.0, 0.0, 0.0]),
        volume_bits: AtomicU32::new(1.0f32.to_bits()),
        buffer: Box::new([0u8; SPATIAL_OBJECT_BUFFER_BYTES]),
    }))
    .cast::<c_void>()
}

// ============================================================================
// ISpatialAudioClient implementation
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn sac_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to shared `IUnknown::QueryInterface` helper.
    unsafe {
        query_interface_impl(this, riid, ppv, sac_add_ref, |iid| {
            iid == IID_ISPATIAL_AUDIO_CLIENT
        })
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `SpatialAudioClientObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioClientObject>() };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `SpatialAudioClientObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioClientObject>() };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped.
        drop(unsafe { Box::from_raw(this.cast::<SpatialAudioClientObject>()) });
    }
    prev.saturating_sub(1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_get_static_object_position(
    _this: *mut c_void,
    obj_type: u32,
    x: *mut f32,
    y: *mut f32,
    z: *mut f32,
) -> i32 {
    if x.is_null() || y.is_null() || z.is_null() {
        return E_POINTER;
    }
    let (px, py, pz) = match obj_type {
        AUDIO_OBJECT_TYPE_FRONT_LEFT => (-1.0, 0.0, 1.0),
        AUDIO_OBJECT_TYPE_FRONT_RIGHT => (1.0, 0.0, 1.0),
        AUDIO_OBJECT_TYPE_FRONT_CENTER => (0.0, 0.0, 1.0),
        AUDIO_OBJECT_TYPE_LOW_FREQUENCY => (0.0, -1.0, 1.0),
        AUDIO_OBJECT_TYPE_BACK_LEFT => (-1.0, 0.0, -1.0),
        AUDIO_OBJECT_TYPE_BACK_RIGHT => (1.0, 0.0, -1.0),
        AUDIO_OBJECT_TYPE_SIDE_LEFT => (-1.0, 0.0, 0.0),
        AUDIO_OBJECT_TYPE_SIDE_RIGHT => (1.0, 0.0, 0.0),
        _ => (0.0, 0.0, 0.0),
    };
    // SAFETY: `x`, `y`, and `z` were verified non-null above.
    unsafe {
        *x = px;
        *y = py;
        *z = pz;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_get_native_static_object_type_mask(
    _this: *mut c_void,
    mask: *mut u32,
) -> i32 {
    if mask.is_null() {
        return E_POINTER;
    }
    // SAFETY: `mask` is non-null.
    unsafe { *mask = AUDIO_OBJECT_TYPE_FRONT_LEFT | AUDIO_OBJECT_TYPE_FRONT_RIGHT };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_get_max_dynamic_object_count(
    _this: *mut c_void,
    value: *mut u32,
) -> i32 {
    if value.is_null() {
        return E_POINTER;
    }
    // SAFETY: `value` is non-null.
    unsafe { *value = MAX_DYNAMIC_OBJECT_COUNT };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_get_supported_format_enumerator(
    _this: *mut c_void,
    enumerator: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(enumerator) } {
        return E_POINTER;
    }
    // SAFETY: `enumerator` was verified non-null above.
    unsafe { *enumerator = new_audio_format_enumerator() };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_get_max_frame_count(
    _this: *mut c_void,
    object_format: *const WaveFormatEx,
    frame_count_per_buffer: *mut u32,
) -> i32 {
    if object_format.is_null() || frame_count_per_buffer.is_null() {
        return E_POINTER;
    }
    // SAFETY: `frame_count_per_buffer` is non-null.
    unsafe { *frame_count_per_buffer = DEFAULT_BUFFER_FRAMES };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_is_audio_object_format_supported(
    _this: *mut c_void,
    object_format: *const WaveFormatEx,
) -> i32 {
    if object_format.is_null() {
        return E_POINTER;
    }
    // SAFETY: `object_format` is non-null.
    if unsafe { is_supported_spatial_format(object_format) } {
        S_OK
    } else {
        AUDCLNT_E_UNSUPPORTED_FORMAT
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_is_spatial_audio_stream_available(
    _this: *mut c_void,
    stream_uuid: *const GUID,
    _auxiliary_info: *const c_void,
) -> i32 {
    // SAFETY: checks null before reading.
    let Some(iid) = (unsafe { read_guid(stream_uuid) }) else {
        return E_POINTER;
    };
    if iid == IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM {
        S_OK
    } else {
        SPTLAUDCLNT_E_STREAM_NOT_AVAILABLE
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn sac_activate_spatial_audio_stream(
    _this: *mut c_void,
    activation_params: *const PropVariant,
    riid: *const GUID,
    stream: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(stream) } {
        return E_POINTER;
    }
    // SAFETY: checks null before reading.
    let Some(target_iid) = (unsafe { read_guid(riid) }) else {
        return E_INVALIDARG;
    };
    if target_iid != IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM
        && target_iid != IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE
        && target_iid != IID_IUNKNOWN
    {
        return E_NOINTERFACE;
    }
    if activation_params.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `activation_params` is non-null.
    let pv = unsafe { std::ptr::read_unaligned(activation_params) };
    if pv.vt != VT_BLOB
        || (pv.cb_size as usize) < std::mem::size_of::<SpatialAudioObjectRenderStreamActivationParams>()
        || pv.p_blob_data.is_null()
    {
        return E_INVALIDARG;
    }
    // SAFETY: validated `cb_size >= 40` and non-null `p_blob_data`.
    let params = unsafe {
        std::ptr::read_unaligned(
            pv.p_blob_data
                .cast::<SpatialAudioObjectRenderStreamActivationParams>(),
        )
    };
    let kernel_ctx = KernelContext::current().map(|c| Arc::downgrade(&c));
    // SAFETY: `stream` was verified non-null above.
    unsafe {
        *stream = new_spatial_audio_render_stream(
            params.max_dynamic_object_count,
            params.event_handle,
            kernel_ctx,
        );
    }
    S_OK
}
}

// ============================================================================
// IAudioFormatEnumerator implementation
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn afe_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to shared `IUnknown::QueryInterface` helper.
    unsafe {
        query_interface_impl(this, riid, ppv, afe_add_ref, |iid| {
            iid == IID_IAUDIO_FORMAT_ENUMERATOR
        })
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn afe_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `AudioFormatEnumeratorObject`.
    let obj = unsafe { &*this.cast::<AudioFormatEnumeratorObject>() };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn afe_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `AudioFormatEnumeratorObject`.
    let obj = unsafe { &*this.cast::<AudioFormatEnumeratorObject>() };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped.
        drop(unsafe { Box::from_raw(this.cast::<AudioFormatEnumeratorObject>()) });
    }
    prev.saturating_sub(1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn afe_get_count(_this: *mut c_void, count: *mut u32) -> i32 {
    if count.is_null() {
        return E_POINTER;
    }
    // SAFETY: `count` is non-null.
    unsafe { *count = 1 };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn afe_get_format(
    this: *mut c_void,
    index: u32,
    format: *mut *mut WaveFormatEx,
) -> i32 {
    if format.is_null() {
        return E_POINTER;
    }
    // SAFETY: `format` is non-null.
    unsafe { *format = std::ptr::null_mut() };
    if index != 0 {
        return E_INVALIDARG;
    }
    // SAFETY: `this` is a valid `AudioFormatEnumeratorObject`.
    let obj = unsafe { &mut *this.cast::<AudioFormatEnumeratorObject>() };
    // SAFETY: `format` is non-null and `obj.format` is heap-pinned for the object lifetime.
    unsafe { *format = (&raw mut *obj.format) };
    S_OK
}
}

// ============================================================================
// ISpatialAudioObjectRenderStream implementation
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn rs_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to shared `IUnknown::QueryInterface` helper.
    unsafe {
        query_interface_impl(this, riid, ppv, rs_add_ref, |iid| {
            iid == IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM
                || iid == IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE
        })
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `SpatialAudioObjectRenderStreamObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObjectRenderStreamObject>() };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `SpatialAudioObjectRenderStreamObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObjectRenderStreamObject>() };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped; `Drop` stops and joins any pacing thread.
        drop(unsafe { Box::from_raw(this.cast::<SpatialAudioObjectRenderStreamObject>()) });
    }
    prev.saturating_sub(1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_get_available_dynamic_object_count(
    this: *mut c_void,
    value: *mut u32,
) -> i32 {
    if value.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `SpatialAudioObjectRenderStreamObject`, `value` is non-null.
    let obj = unsafe { &*this.cast::<SpatialAudioObjectRenderStreamObject>() };
    unsafe { *value = obj.max_dynamic_object_count };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_get_service(
    _this: *mut c_void,
    _riid: *const GUID,
    service: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(service) } {
        return E_POINTER;
    }
    E_NOINTERFACE
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_start(this: *mut c_void) -> i32 {
    // SAFETY: `this` is a valid `SpatialAudioObjectRenderStreamObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObjectRenderStreamObject>() };
    let mut st = obj.state.lock().unwrap_or_else(|e| e.into_inner());
    if st.started {
        return S_OK;
    }
    st.started = true;
    if obj.event_handle != 0
        && let Some(ctx_weak) = obj.kernel_ctx.clone()
    {
        let event_handle = obj.event_handle;
        let stop_signal = Arc::new((Mutex::new(false), Condvar::new()));
        let stop_clone = Arc::clone(&stop_signal);
        let spawned = std::thread::Builder::new()
            .name("nyxia-spatial-audio-pump".to_string())
            .spawn(move || {
                let Some(ctx) = ctx_weak.upgrade() else {
                    return;
                };
                if ctx.set_event(event_handle).is_err() {
                    return;
                }
                let (lock, cv) = &*stop_clone;
                loop {
                    let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if *stopped {
                        break;
                    }
                    let (guard, _) = cv
                        .wait_timeout_while(stopped, SPATIAL_PUMP_PERIOD, |s| !*s)
                        .unwrap_or_else(|e| e.into_inner());
                    stopped = guard;
                    if *stopped {
                        break;
                    }
                    drop(stopped);
                    if ctx.set_event(event_handle).is_err() {
                        break;
                    }
                }
            });
        if let Ok(handle) = spawned {
            st.stop_signal = Some(stop_signal);
            st.pump_thread = Some(handle);
        }
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_stop(this: *mut c_void) -> i32 {
    // SAFETY: `this` is a valid `SpatialAudioObjectRenderStreamObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObjectRenderStreamObject>() };
    obj.stop_pump(false);
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_reset(this: *mut c_void) -> i32 {
    // SAFETY: `this` is a valid `SpatialAudioObjectRenderStreamObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObjectRenderStreamObject>() };
    obj.stop_pump(true);
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_begin_updating_audio_objects(
    this: *mut c_void,
    available_dynamic_object_count: *mut u32,
    frame_count_per_buffer: *mut u32,
) -> i32 {
    if available_dynamic_object_count.is_null() || frame_count_per_buffer.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `SpatialAudioObjectRenderStreamObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObjectRenderStreamObject>() };
    {
        let mut st = obj.state.lock().unwrap_or_else(|e| e.into_inner());
        st.updating = true;
    }
    // SAFETY: both output pointers were verified non-null above.
    unsafe {
        *available_dynamic_object_count = obj.max_dynamic_object_count;
        *frame_count_per_buffer = DEFAULT_BUFFER_FRAMES;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_end_updating_audio_objects(this: *mut c_void) -> i32 {
    // SAFETY: `this` is a valid `SpatialAudioObjectRenderStreamObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObjectRenderStreamObject>() };
    let mut st = obj.state.lock().unwrap_or_else(|e| e.into_inner());
    st.updating = false;
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn rs_activate_spatial_audio_object(
    _this: *mut c_void,
    obj_type: u32,
    audio_object: *mut *mut c_void,
) -> i32 {
    // SAFETY: validates and zeroes output pointer.
    if !unsafe { write_null_ppv(audio_object) } {
        return E_POINTER;
    }
    // SAFETY: `audio_object` was verified non-null above.
    unsafe { *audio_object = new_spatial_audio_object(obj_type) };
    S_OK
}
}

// ============================================================================
// ISpatialAudioObject implementation
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn so_query_interface(
    this: *mut c_void,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: delegates to shared `IUnknown::QueryInterface` helper.
    unsafe {
        query_interface_impl(this, riid, ppv, so_add_ref, |iid| {
            iid == IID_ISPATIAL_AUDIO_OBJECT || iid == IID_ISPATIAL_AUDIO_OBJECT_BASE
        })
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn so_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `SpatialAudioObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObject>() };
    obj.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn so_release(this: *mut c_void) -> u32 {
    // SAFETY: `this` is a valid `SpatialAudioObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObject>() };
    let prev = obj.ref_count.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: last reference dropped.
        drop(unsafe { Box::from_raw(this.cast::<SpatialAudioObject>()) });
    }
    prev.saturating_sub(1)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn so_get_buffer(
    this: *mut c_void,
    buffer: *mut *mut u8,
    buffer_length: *mut u32,
) -> i32 {
    if buffer.is_null() || buffer_length.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `SpatialAudioObject`; both out pointers are non-null.
    let obj = unsafe { &mut *this.cast::<SpatialAudioObject>() };
    unsafe {
        *buffer = obj.buffer.as_mut_ptr();
        *buffer_length = SPATIAL_OBJECT_BUFFER_BYTES as u32;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn so_set_end_of_stream(this: *mut c_void, _frame_count: u32) -> i32 {
    // SAFETY: `this` is a valid `SpatialAudioObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObject>() };
    obj.active.store(false, Ordering::Release);
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn so_is_active(this: *mut c_void, is_active: *mut i32) -> i32 {
    if is_active.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `SpatialAudioObject`, `is_active` is non-null.
    let obj = unsafe { &*this.cast::<SpatialAudioObject>() };
    unsafe { *is_active = i32::from(obj.active.load(Ordering::Acquire)) };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn so_get_audio_object_type(
    this: *mut c_void,
    audio_object_type: *mut u32,
) -> i32 {
    if audio_object_type.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `SpatialAudioObject`, `audio_object_type` is non-null.
    let obj = unsafe { &*this.cast::<SpatialAudioObject>() };
    unsafe { *audio_object_type = obj.obj_type };
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn so_set_position(this: *mut c_void, x: f32, y: f32, z: f32) -> i32 {
    // SAFETY: `this` is a valid `SpatialAudioObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObject>() };
    let mut pos = obj.position.lock().unwrap_or_else(|e| e.into_inner());
    *pos = [x, y, z];
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn so_set_volume(this: *mut c_void, volume: f32) -> i32 {
    if !volume.is_finite() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` is a valid `SpatialAudioObject`.
    let obj = unsafe { &*this.cast::<SpatialAudioObject>() };
    obj.volume_bits
        .store(volume.clamp(0.0, 1.0).to_bits(), Ordering::Release);
    S_OK
}
}

static SPATIAL_AUDIO_CLIENT_VTBL: LazyLock<ISpatialAudioClientVtbl> = LazyLock::new(|| {
    let mut v = ISpatialAudioClientVtbl {
        query_interface: sac_query_interface,
        add_ref: sac_add_ref,
        release: sac_release,
        get_static_object_position: sac_get_static_object_position,
        get_native_static_object_type_mask: sac_get_native_static_object_type_mask,
        get_max_dynamic_object_count: sac_get_max_dynamic_object_count,
        get_supported_audio_object_format_enumerator: sac_get_supported_format_enumerator,
        get_max_frame_count: sac_get_max_frame_count,
        is_audio_object_format_supported: sac_is_audio_object_format_supported,
        is_spatial_audio_stream_available: sac_is_spatial_audio_stream_available,
        activate_spatial_audio_stream: sac_activate_spatial_audio_stream,
    };
    // SAFETY: `ISpatialAudioClientVtbl` is `#[repr(C)]` containing only fn pointers.
    unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
    v
});

static AUDIO_FORMAT_ENUMERATOR_VTBL: LazyLock<IAudioFormatEnumeratorVtbl> = LazyLock::new(|| {
    let mut v = IAudioFormatEnumeratorVtbl {
        query_interface: afe_query_interface,
        add_ref: afe_add_ref,
        release: afe_release,
        get_count: afe_get_count,
        get_format: afe_get_format,
    };
    // SAFETY: `IAudioFormatEnumeratorVtbl` is `#[repr(C)]` containing only fn pointers.
    unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
    v
});

static SPATIAL_AUDIO_OBJECT_RENDER_STREAM_VTBL: LazyLock<ISpatialAudioObjectRenderStreamVtbl> =
    LazyLock::new(|| {
        let mut v = ISpatialAudioObjectRenderStreamVtbl {
            query_interface: rs_query_interface,
            add_ref: rs_add_ref,
            release: rs_release,
            get_available_dynamic_object_count: rs_get_available_dynamic_object_count,
            get_service: rs_get_service,
            start: rs_start,
            stop: rs_stop,
            reset: rs_reset,
            begin_updating_audio_objects: rs_begin_updating_audio_objects,
            end_updating_audio_objects: rs_end_updating_audio_objects,
            activate_spatial_audio_object: rs_activate_spatial_audio_object,
        };
        // SAFETY: `ISpatialAudioObjectRenderStreamVtbl` is `#[repr(C)]` containing only fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    });

static SPATIAL_AUDIO_OBJECT_VTBL: LazyLock<ISpatialAudioObjectVtbl> = LazyLock::new(|| {
    let mut v = ISpatialAudioObjectVtbl {
        query_interface: so_query_interface,
        add_ref: so_add_ref,
        release: so_release,
        get_buffer: so_get_buffer,
        set_end_of_stream: so_set_end_of_stream,
        is_active: so_is_active,
        get_audio_object_type: so_get_audio_object_type,
        set_position: so_set_position,
        set_volume: so_set_volume,
    };
    // SAFETY: `ISpatialAudioObjectVtbl` is `#[repr(C)]` containing only fn pointers.
    unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
    v
});
