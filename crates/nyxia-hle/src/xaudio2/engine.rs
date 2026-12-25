//! `IXAudio2` engine state, shutdown lifecycle, and Win64 COM interface implementation.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::JoinHandle;

use nyxia_os::{HostAudio, HostClock, RingBufferAudio};

use crate::gdk::{E_INVALIDARG, E_POINTER, S_OK};
use crate::kernel::{KernelContext, KernelShutdownListener};

use super::abi::{
    IID_IXAUDIO2, IXAudio2Vtbl, WaveFormatEx, XAudio2PerformanceData, XAudio2VoiceDetails,
};
use super::callbacks::{CallbackExecSync, EngineCallbackEntry};
use super::mixer::audio_thread_loop;
use super::voice::{
    MasteringVoiceObject, SourceVoiceObject, SourceVoiceState, VoiceCursor, mastering_voice_vtbl,
    source_voice_vtbl,
};

pub(super) struct XAudio2EngineState {
    pub(super) ring: Arc<RingBufferAudio>,
    pub(super) clock: Arc<dyn HostClock>,
    pub(super) running: AtomicBool,
    pub(super) shutdown: AtomicBool,
    pub(super) master_volume: Mutex<f32>,
    pub(super) total_source_voices: AtomicU32,
    pub(super) active_source_voices: AtomicU32,
    pub(super) parent_ctx: Option<Weak<KernelContext>>,
    pub(super) voices: Mutex<Vec<Arc<SourceVoiceState>>>,
    pub(super) engine_callbacks: Mutex<Vec<Arc<EngineCallbackEntry>>>,
    pub(super) has_engine_callbacks: AtomicBool,
    pub(super) wake_pending: Mutex<bool>,
    pub(super) wake_cv: Condvar,
    pub(super) audio_thread: Mutex<Option<JoinHandle<()>>>,
}

impl XAudio2EngineState {
    pub(super) fn notify_audio_thread(&self) {
        let mut pending = self.wake_pending.lock().unwrap_or_else(|e| e.into_inner());
        *pending = true;
        self.wake_cv.notify_all();
    }

    pub(super) fn ensure_audio_thread(self: &Arc<Self>) {
        if self.shutdown.load(Ordering::Acquire) {
            return;
        }
        let mut thread_guard = self.audio_thread.lock().unwrap_or_else(|e| e.into_inner());
        if self.shutdown.load(Ordering::Acquire) || thread_guard.is_some() {
            return;
        }
        let parent_ctx = self.parent_ctx.clone();
        if let Some(ref weak_ctx) = parent_ctx
            && let Some(ctx) = weak_ctx.upgrade()
        {
            let listener: Weak<dyn KernelShutdownListener> =
                Arc::downgrade(self) as Weak<dyn KernelShutdownListener>;
            ctx.register_shutdown_listener(listener);
        }
        let engine = Arc::clone(self);
        let handle = std::thread::Builder::new()
            .name("nyxia-xaudio2".into())
            .spawn(move || {
                // Only `Weak<KernelContext>` crosses into the thread so dropping the last
                // external `Arc<KernelContext>` triggers `KernelContext::drop` cleanly.
                audio_thread_loop(engine, parent_ctx);
            })
            .ok();
        *thread_guard = handle;
    }

    pub(super) fn shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
        self.notify_audio_thread();
        let handle = self
            .audio_thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(handle) = handle
            && handle.thread().id() != std::thread::current().id()
        {
            let _ = handle.join();
        }
    }
}

impl KernelShutdownListener for XAudio2EngineState {
    fn on_kernel_shutdown(&self) {
        self.shutdown();
    }
}

impl Drop for XAudio2EngineState {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[repr(C)]
pub(super) struct XAudio2Object {
    pub(super) lp_vtbl: *const IXAudio2Vtbl,
    pub(super) refcount: AtomicU32,
    pub(super) engine: Arc<XAudio2EngineState>,
}

// ============================================================================
// IXAudio2 methods
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn xa2_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: `this`, `riid`, and `ppv` are forwarded directly to `query_interface_checked`.
    unsafe {
        crate::dstorage::query_interface_checked(
            this,
            riid,
            ppv,
            &[crate::dstorage::IID_IUNKNOWN, IID_IXAUDIO2],
            xa2_add_ref,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xa2_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XAudio2Object`.
    let obj = unsafe { &*(this as *const XAudio2Object) };
    obj.refcount.fetch_add(1, Ordering::AcqRel) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xa2_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a heap-allocated `XAudio2Object`.
    let obj = unsafe { &*(this as *const XAudio2Object) };
    let prev = obj.refcount.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        obj.engine.shutdown();
        // SAFETY: last reference dropped; reclaim `Box<XAudio2Object>`.
        unsafe {
            drop(Box::from_raw(this as *mut XAudio2Object));
        }
        0
    } else {
        prev - 1
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xa2_register_for_callbacks(
    this: *mut c_void,
    p_callback: *mut c_void,
) -> i32 {
    if this.is_null() || p_callback.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` points to a live `XAudio2Object`.
    let obj = unsafe { &*(this as *const XAudio2Object) };
    let ptr = p_callback as usize;
    {
        let mut guard = obj
            .engine
            .engine_callbacks
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if guard.iter().any(|entry| entry.ptr == ptr) {
            return S_OK;
        }
        guard.push(Arc::new(EngineCallbackEntry {
            ptr,
            exec: CallbackExecSync::new(),
        }));
        obj.engine
            .has_engine_callbacks
            .store(true, Ordering::Release);
    }
    obj.engine.ensure_audio_thread();
    obj.engine.notify_audio_thread();
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xa2_unregister_for_callbacks(
    this: *mut c_void,
    p_callback: *mut c_void,
) {
    if this.is_null() || p_callback.is_null() {
        return;
    }
    // SAFETY: `this` points to a live `XAudio2Object`.
    let obj = unsafe { &*(this as *const XAudio2Object) };
    let ptr = p_callback as usize;
    let removed = {
        let mut guard = obj
            .engine
            .engine_callbacks
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let pos = guard.iter().position(|entry| entry.ptr == ptr);
        let entry = pos.map(|i| guard.remove(i));
        obj.engine
            .has_engine_callbacks
            .store(!guard.is_empty(), Ordering::Release);
        entry
    };
    if let Some(entry) = removed {
        entry.exec.stop_and_wait();
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xa2_create_source_voice(
    this: *mut c_void,
    pp_source_voice: *mut *mut c_void,
    p_source_format: *const WaveFormatEx,
    flags: u32,
    _max_frequency_ratio: f32,
    p_callback: *mut c_void,
    _p_send_list: *const c_void,
    _p_effect_chain: *const c_void,
) -> i32 {
    if this.is_null() || pp_source_voice.is_null() || p_source_format.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` and `p_source_format` are valid pointers.
    let obj = unsafe { &*(this as *const XAudio2Object) };
    let fmt = unsafe { std::ptr::read_unaligned(p_source_format) };
    if fmt.n_channels == 0 || fmt.n_samples_per_sec == 0 {
        return E_INVALIDARG;
    }

    obj.engine
        .total_source_voices
        .fetch_add(1, Ordering::Relaxed);

    let cb = (!p_callback.is_null()).then_some(p_callback as usize);
    let state = Arc::new(SourceVoiceState {
        volume: Mutex::new(1.0),
        freq_ratio: Mutex::new(1.0),
        sample_rate: fmt.n_samples_per_sec,
        started: AtomicBool::new(false),
        samples_played: AtomicU64::new(0),
        p_callback: cb,
        queue: Mutex::new(VecDeque::new()),
        cursor: Mutex::new(VoiceCursor::default()),
        flushed_contexts: Mutex::new(VecDeque::new()),
        current_buffer_context: AtomicUsize::new(0),
        in_flight_buffers: AtomicU32::new(0),
        callback_exec: CallbackExecSync::new(),
    });
    obj.engine
        .voices
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Arc::clone(&state));
    if cb.is_some() {
        obj.engine.ensure_audio_thread();
    }

    let voice = Box::new(SourceVoiceObject {
        lp_vtbl: source_voice_vtbl(),
        details: XAudio2VoiceDetails {
            creation_flags: flags,
            active_flags: flags,
            input_channels: u32::from(fmt.n_channels),
            input_sample_rate: fmt.n_samples_per_sec,
        },
        format: fmt,
        state,
        engine: Arc::clone(&obj.engine),
    });
    // SAFETY: `pp_source_voice` is non-null and writable.
    unsafe {
        *pp_source_voice = Box::into_raw(voice) as *mut c_void;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xa2_create_submix_voice(
    this: *mut c_void,
    pp_submix_voice: *mut *mut c_void,
    input_channels: u32,
    input_sample_rate: u32,
    flags: u32,
    _processing_stage: u32,
    _p_send_list: *const c_void,
    _p_effect_chain: *const c_void,
) -> i32 {
    if this.is_null() || pp_submix_voice.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `XAudio2Object`.
    let obj = unsafe { &*(this as *const XAudio2Object) };
    let voice = Box::new(MasteringVoiceObject {
        lp_vtbl: mastering_voice_vtbl(),
        details: XAudio2VoiceDetails {
            creation_flags: flags,
            active_flags: flags,
            input_channels: input_channels.max(2),
            input_sample_rate: if input_sample_rate == 0 {
                48_000
            } else {
                input_sample_rate
            },
        },
        volume: Mutex::new(1.0),
        engine: Arc::clone(&obj.engine),
    });
    // SAFETY: `pp_submix_voice` is non-null and writable.
    unsafe {
        *pp_submix_voice = Box::into_raw(voice) as *mut c_void;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xa2_create_mastering_voice(
    this: *mut c_void,
    pp_mastering_voice: *mut *mut c_void,
    input_channels: u32,
    input_sample_rate: u32,
    flags: u32,
    _sz_device_id: *const u16,
    _p_effect_chain: *const c_void,
    _stream_category: u32,
) -> i32 {
    if this.is_null() || pp_mastering_voice.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `XAudio2Object`.
    let obj = unsafe { &*(this as *const XAudio2Object) };
    let voice = Box::new(MasteringVoiceObject {
        lp_vtbl: mastering_voice_vtbl(),
        details: XAudio2VoiceDetails {
            creation_flags: flags,
            active_flags: flags,
            input_channels: if input_channels == 0 {
                u32::from(obj.engine.ring.channels())
            } else {
                input_channels
            },
            input_sample_rate: if input_sample_rate == 0 {
                obj.engine.ring.sample_rate_hz()
            } else {
                input_sample_rate
            },
        },
        volume: Mutex::new(1.0),
        engine: Arc::clone(&obj.engine),
    });
    // SAFETY: `pp_mastering_voice` is non-null and writable.
    unsafe {
        *pp_mastering_voice = Box::into_raw(voice) as *mut c_void;
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xa2_start_engine(this: *mut c_void) -> i32 {
    if this.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` points to a valid `XAudio2Object`.
    let obj = unsafe { &*(this as *const XAudio2Object) };
    obj.engine.running.store(true, Ordering::Release);
    obj.engine.notify_audio_thread();
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xa2_stop_engine(this: *mut c_void) {
    if this.is_null() {
        return;
    }
    // SAFETY: `this` points to a valid `XAudio2Object`.
    let obj = unsafe { &*(this as *const XAudio2Object) };
    obj.engine.running.store(false, Ordering::Release);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xa2_commit_changes(_this: *mut c_void, _operation_set: u32) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xa2_get_performance_data(
    this: *mut c_void,
    p_perf_data: *mut XAudio2PerformanceData,
) {
    if this.is_null() || p_perf_data.is_null() {
        return;
    }
    // SAFETY: `this` and `p_perf_data` are valid.
    let obj = unsafe { &*(this as *const XAudio2Object) };
    let metrics = obj.engine.ring.metrics();
    let perf = XAudio2PerformanceData {
        current_latency_in_samples: metrics.buffered_samples as u32,
        glitches_since_engine_started: metrics.underrun_count as u32,
        active_source_voice_count: obj.engine.active_source_voices.load(Ordering::Relaxed),
        total_source_voice_count: obj.engine.total_source_voices.load(Ordering::Relaxed),
        ..Default::default()
    };
    // SAFETY: `p_perf_data` is non-null and writable (packed(1), possibly unaligned).
    unsafe {
        std::ptr::write_unaligned(p_perf_data, perf);
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xa2_set_debug_configuration(
    _this: *mut c_void,
    _p_debug_configuration: *const c_void,
    _p_reserved: *mut c_void,
) {
}
}

pub(super) fn xaudio2_vtbl() -> &'static IXAudio2Vtbl {
    static VTBL: std::sync::OnceLock<IXAudio2Vtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IXAudio2Vtbl {
            query_interface: xa2_query_interface,
            add_ref: xa2_add_ref,
            release: xa2_release,
            register_for_callbacks: xa2_register_for_callbacks,
            unregister_for_callbacks: xa2_unregister_for_callbacks,
            create_source_voice: xa2_create_source_voice,
            create_submix_voice: xa2_create_submix_voice,
            create_mastering_voice: xa2_create_mastering_voice,
            start_engine: xa2_start_engine,
            stop_engine: xa2_stop_engine,
            commit_changes: xa2_commit_changes,
            get_performance_data: xa2_get_performance_data,
            set_debug_configuration: xa2_set_debug_configuration,
        };
        // SAFETY: `IXAudio2Vtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}
