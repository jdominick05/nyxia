//! `IXAudio2Voice`, `IXAudio2MasteringVoice`, and `IXAudio2SourceVoice` COM implementations.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::gdk::{E_POINTER, S_OK};

use super::abi::{
    IXAudio2MasteringVoiceVtbl, IXAudio2SourceVoiceVtbl, IXAudio2VoiceVtbl, WaveFormatEx,
    XAUDIO2_END_OF_STREAM, XAudio2Buffer, XAudio2VoiceDetails, XAudio2VoiceState,
};
use super::callbacks::CallbackExecSync;
use super::engine::XAudio2EngineState;
use super::mixer::{
    advance_voice_cursor, convert_to_stereo_f32, flush_unsubmitted_to_ring,
    submit_buffer_audio_to_ring, voice_uses_async_thread,
};

#[repr(C)]
pub(super) struct MasteringVoiceObject {
    pub(super) lp_vtbl: *const IXAudio2MasteringVoiceVtbl,
    pub(super) details: XAudio2VoiceDetails,
    pub(super) volume: Mutex<f32>,
    pub(super) engine: Arc<XAudio2EngineState>,
}

pub(super) struct QueuedAudioBuffer {
    pub(super) stereo_f32: Vec<f32>,
    pub(super) frames: u64,
    pub(super) context: usize,
    pub(super) end_of_stream: bool,
    pub(super) submitted_to_ring: bool,
}

#[derive(Default)]
pub(super) struct VoiceCursor {
    /// Sample offset already accounted as played inside `queue.front()`.
    pub(super) current_offset: u64,
    /// Last monotonic clock timestamp (ns) observed while the voice was playing.
    pub(super) last_tick_ns: Option<u64>,
    /// Next expected due timestamp (ns) when the current front buffer completes.
    pub(super) next_due_ns: Option<u64>,
    /// Fractional sample remainder accumulated across ticks.
    pub(super) frac_samples: f64,
    /// Whether `OnBufferStart` has been delivered for the current front buffer.
    pub(super) front_started: bool,
}

pub(super) struct SourceVoiceState {
    pub(super) volume: Mutex<f32>,
    pub(super) freq_ratio: Mutex<f32>,
    pub(super) sample_rate: u32,
    pub(super) started: AtomicBool,
    pub(super) samples_played: AtomicU64,
    pub(super) p_callback: Option<usize>,
    pub(super) queue: Mutex<VecDeque<QueuedAudioBuffer>>,
    pub(super) cursor: Mutex<VoiceCursor>,
    pub(super) flushed_contexts: Mutex<VecDeque<usize>>,
    pub(super) current_buffer_context: AtomicUsize,
    pub(super) in_flight_buffers: AtomicU32,
    pub(super) callback_exec: CallbackExecSync,
}

#[repr(C)]
pub(super) struct SourceVoiceObject {
    pub(super) lp_vtbl: *const IXAudio2SourceVoiceVtbl,
    pub(super) details: XAudio2VoiceDetails,
    pub(super) format: WaveFormatEx,
    pub(super) state: Arc<SourceVoiceState>,
    pub(super) engine: Arc<XAudio2EngineState>,
}

// ============================================================================
// Common IXAudio2Voice stubs + Mastering/Source methods
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn voice_set_output_voices(
    _this: *mut c_void,
    _p_send_list: *const c_void,
) -> i32 {
    S_OK
}
}
nyxia_guest_fn! {
unsafe extern "win64" fn voice_set_effect_chain(
    _this: *mut c_void,
    _p_effect_chain: *const c_void,
) -> i32 {
    S_OK
}
}
nyxia_guest_fn! {
unsafe extern "win64" fn voice_enable_effect(
    _this: *mut c_void,
    _effect_index: u32,
    _operation_set: u32,
) -> i32 {
    S_OK
}
}
nyxia_guest_fn! {
unsafe extern "win64" fn voice_disable_effect(
    _this: *mut c_void,
    _effect_index: u32,
    _operation_set: u32,
) -> i32 {
    S_OK
}
}
nyxia_guest_fn! {
unsafe extern "win64" fn voice_get_effect_state(
    _this: *mut c_void,
    _effect_index: u32,
    p_enabled: *mut u32,
) {
    if !p_enabled.is_null() {
        // SAFETY: `p_enabled` is non-null.
        unsafe {
            *p_enabled = 0;
        }
    }
}
}
nyxia_guest_fn! {
unsafe extern "win64" fn voice_set_effect_parameters(
    _this: *mut c_void,
    _effect_index: u32,
    _p_parameters: *const c_void,
    _parameters_byte_size: u32,
    _operation_set: u32,
) -> i32 {
    S_OK
}
}
nyxia_guest_fn! {
unsafe extern "win64" fn voice_get_effect_parameters(
    _this: *mut c_void,
    _effect_index: u32,
    _p_parameters: *mut c_void,
    _parameters_byte_size: u32,
) -> i32 {
    S_OK
}
}
nyxia_guest_fn! {
unsafe extern "win64" fn voice_set_filter_parameters(
    _this: *mut c_void,
    _p_parameters: *const c_void,
    _operation_set: u32,
) -> i32 {
    S_OK
}
}
nyxia_guest_fn! {
unsafe extern "win64" fn voice_get_filter_parameters(
    _this: *mut c_void,
    _p_parameters: *mut c_void,
) {
}
}
nyxia_guest_fn! {
unsafe extern "win64" fn voice_set_output_filter_parameters(
    _this: *mut c_void,
    _p_destination_voice: *mut c_void,
    _p_parameters: *const c_void,
    _operation_set: u32,
) -> i32 {
    S_OK
}
}
nyxia_guest_fn! {
unsafe extern "win64" fn voice_get_output_filter_parameters(
    _this: *mut c_void,
    _p_destination_voice: *mut c_void,
    _p_parameters: *mut c_void,
) {
}
}
nyxia_guest_fn! {
unsafe extern "win64" fn voice_set_channel_volumes(
    _this: *mut c_void,
    _channels: u32,
    _p_volumes: *const f32,
    _operation_set: u32,
) -> i32 {
    S_OK
}
}
nyxia_guest_fn! {
unsafe extern "win64" fn voice_get_channel_volumes(
    _this: *mut c_void,
    channels: u32,
    p_volumes: *mut f32,
) {
    if !p_volumes.is_null() {
        for i in 0..channels as usize {
            // SAFETY: caller guarantees `p_volumes` has `channels` elements.
            unsafe {
                *p_volumes.add(i) = 1.0;
            }
        }
    }
}
}
nyxia_guest_fn! {
unsafe extern "win64" fn voice_set_output_matrix(
    _this: *mut c_void,
    _p_destination_voice: *mut c_void,
    _source_channels: u32,
    _destination_channels: u32,
    _p_level_matrix: *const f32,
    _operation_set: u32,
) -> i32 {
    S_OK
}
}
nyxia_guest_fn! {
unsafe extern "win64" fn voice_get_output_matrix(
    _this: *mut c_void,
    _p_destination_voice: *mut c_void,
    _source_channels: u32,
    _destination_channels: u32,
    _p_level_matrix: *mut f32,
) {
}
}

// MasteringVoice specifics
nyxia_guest_fn! {
unsafe extern "win64" fn master_get_voice_details(
    this: *mut c_void,
    p_voice_details: *mut XAudio2VoiceDetails,
) {
    if this.is_null() || p_voice_details.is_null() {
        return;
    }
    // SAFETY: `this` and `p_voice_details` are valid (packed(1), possibly unaligned).
    let v = unsafe { &*(this as *const MasteringVoiceObject) };
    unsafe {
        std::ptr::write_unaligned(p_voice_details, v.details);
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn master_set_volume(
    this: *mut c_void,
    volume: f32,
    _operation_set: u32,
) -> i32 {
    if this.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` points to a valid `MasteringVoiceObject`.
    let v = unsafe { &*(this as *const MasteringVoiceObject) };
    *v.volume.lock().unwrap_or_else(|e| e.into_inner()) = volume;
    *v.engine
        .master_volume
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = volume;
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn master_get_volume(this: *mut c_void, p_volume: *mut f32) {
    if this.is_null() || p_volume.is_null() {
        return;
    }
    // SAFETY: `this` and `p_volume` are valid.
    let v = unsafe { &*(this as *const MasteringVoiceObject) };
    let vol = *v.volume.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        *p_volume = vol;
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn master_destroy_voice(this: *mut c_void) {
    if !this.is_null() {
        // SAFETY: `this` was allocated via `Box::into_raw` in `create_mastering_voice`.
        unsafe {
            drop(Box::from_raw(this as *mut MasteringVoiceObject));
        }
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn master_get_channel_mask(
    _this: *mut c_void,
    p_channel_mask: *mut u32,
) -> i32 {
    if p_channel_mask.is_null() {
        return E_POINTER;
    }
    // SAFETY: `p_channel_mask` is non-null and writable (`SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT = 3`).
    unsafe {
        *p_channel_mask = 0x3;
    }
    S_OK
}
}

pub(super) fn mastering_voice_vtbl() -> &'static IXAudio2MasteringVoiceVtbl {
    static VTBL: std::sync::OnceLock<IXAudio2MasteringVoiceVtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IXAudio2MasteringVoiceVtbl {
            base: IXAudio2VoiceVtbl {
                get_voice_details: master_get_voice_details,
                set_output_voices: voice_set_output_voices,
                set_effect_chain: voice_set_effect_chain,
                enable_effect: voice_enable_effect,
                disable_effect: voice_disable_effect,
                get_effect_state: voice_get_effect_state,
                set_effect_parameters: voice_set_effect_parameters,
                get_effect_parameters: voice_get_effect_parameters,
                set_filter_parameters: voice_set_filter_parameters,
                get_filter_parameters: voice_get_filter_parameters,
                set_output_filter_parameters: voice_set_output_filter_parameters,
                get_output_filter_parameters: voice_get_output_filter_parameters,
                set_volume: master_set_volume,
                get_volume: master_get_volume,
                set_channel_volumes: voice_set_channel_volumes,
                get_channel_volumes: voice_get_channel_volumes,
                set_output_matrix: voice_set_output_matrix,
                get_output_matrix: voice_get_output_matrix,
                destroy_voice: master_destroy_voice,
            },
            get_channel_mask: master_get_channel_mask,
        };
        // SAFETY: `IXAudio2MasteringVoiceVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

// SourceVoice specifics
nyxia_guest_fn! {
unsafe extern "win64" fn source_get_voice_details(
    this: *mut c_void,
    p_voice_details: *mut XAudio2VoiceDetails,
) {
    if this.is_null() || p_voice_details.is_null() {
        return;
    }
    // SAFETY: `this` and `p_voice_details` are valid (packed(1), possibly unaligned).
    let v = unsafe { &*(this as *const SourceVoiceObject) };
    unsafe {
        std::ptr::write_unaligned(p_voice_details, v.details);
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn source_set_volume(
    this: *mut c_void,
    volume: f32,
    _operation_set: u32,
) -> i32 {
    if this.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` points to a valid `SourceVoiceObject`.
    let v = unsafe { &*(this as *const SourceVoiceObject) };
    *v.state.volume.lock().unwrap_or_else(|e| e.into_inner()) = volume;
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn source_get_volume(this: *mut c_void, p_volume: *mut f32) {
    if this.is_null() || p_volume.is_null() {
        return;
    }
    // SAFETY: `this` and `p_volume` are valid.
    let v = unsafe { &*(this as *const SourceVoiceObject) };
    let vol = *v.state.volume.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        *p_volume = vol;
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn source_destroy_voice(this: *mut c_void) {
    if !this.is_null() {
        // SAFETY: `this` was allocated via `Box::into_raw` in `create_source_voice`.
        let v = unsafe { Box::from_raw(this as *mut SourceVoiceObject) };
        v.state.callback_exec.stop_and_wait();
        v.engine
            .voices
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|entry| !Arc::ptr_eq(entry, &v.state));
        v.state
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        v.state
            .flushed_contexts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        if v.state.started.load(Ordering::Acquire) {
            v.engine
                .active_source_voices
                .fetch_sub(1, Ordering::Relaxed);
        }
        v.engine.total_source_voices.fetch_sub(1, Ordering::Relaxed);
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn source_start(this: *mut c_void, _flags: u32, _operation_set: u32) -> i32 {
    if this.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` points to a valid `SourceVoiceObject`.
    let v = unsafe { &*(this as *const SourceVoiceObject) };
    if !v.state.started.swap(true, Ordering::AcqRel) {
        v.engine
            .active_source_voices
            .fetch_add(1, Ordering::Relaxed);
        v.state
            .cursor
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_tick_ns = Some(v.engine.clock.now_nanos());
    }
    if voice_uses_async_thread(&v.state, &v.engine) {
        v.engine.ensure_audio_thread();
        v.engine.notify_audio_thread();
    } else if v.engine.running.load(Ordering::Acquire) {
        flush_unsubmitted_to_ring(&v.engine, &v.state);
        let now_ns = v.engine.clock.now_nanos();
        let _ = advance_voice_cursor(&v.state, now_ns, false);
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn source_stop(_this: *mut c_void, _flags: u32, _operation_set: u32) -> i32 {
    if _this.is_null() {
        return E_POINTER;
    }
    // SAFETY: `_this` points to a valid `SourceVoiceObject`.
    let v = unsafe { &*(_this as *const SourceVoiceObject) };
    if v.state.started.swap(false, Ordering::AcqRel) {
        v.engine
            .active_source_voices
            .fetch_sub(1, Ordering::Relaxed);
        v.state
            .cursor
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_tick_ns = None;
    }
    if voice_uses_async_thread(&v.state, &v.engine) {
        v.engine.notify_audio_thread();
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn source_submit_source_buffer(
    this: *mut c_void,
    p_buffer: *const XAudio2Buffer,
    _p_buffer_wma: *const c_void,
) -> i32 {
    if this.is_null() || p_buffer.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` and `p_buffer` are non-null and valid (packed(1), possibly unaligned).
    let v = unsafe { &*(this as *const SourceVoiceObject) };
    let buf = unsafe { std::ptr::read_unaligned(p_buffer) };
    let flags = buf.flags;
    let audio_bytes = buf.audio_bytes;
    let p_audio_data = buf.p_audio_data;
    let play_begin = buf.play_begin;
    let play_length = buf.play_length;
    let p_context = buf.p_context;

    if audio_bytes > 0 && p_audio_data.is_null() {
        return E_POINTER;
    }
    let raw = if audio_bytes == 0 {
        &[][..]
    } else {
        // SAFETY: `p_audio_data` is non-null and valid for `audio_bytes`.
        unsafe { std::slice::from_raw_parts(p_audio_data, audio_bytes as usize) }
    };

    let (mut stereo, mut frames) = match convert_to_stereo_f32(&v.format, raw) {
        Ok(res) => res,
        Err(hr) => return hr,
    };

    if play_begin > 0 || play_length > 0 {
        let start = (play_begin as usize).min(frames as usize);
        let len = if play_length == 0 {
            (frames as usize).saturating_sub(start)
        } else {
            (play_length as usize).min((frames as usize).saturating_sub(start))
        };
        stereo = stereo[start * 2..(start + len) * 2].to_vec();
        frames = len as u64;
    }

    let mut submitted_to_ring = false;
    if !voice_uses_async_thread(&v.state, &v.engine)
        && v.state.started.load(Ordering::Acquire)
        && v.engine.running.load(Ordering::Acquire)
    {
        submit_buffer_audio_to_ring(&v.state, &v.engine, &mut stereo);
        submitted_to_ring = true;
    }
    {
        let mut queue = v.state.queue.lock().unwrap_or_else(|e| e.into_inner());
        let was_empty = queue.is_empty();
        if was_empty {
            let mut cursor = v.state.cursor.lock().unwrap_or_else(|e| e.into_inner());
            cursor.last_tick_ns = if v.state.started.load(Ordering::Acquire) {
                Some(v.engine.clock.now_nanos())
            } else {
                None
            };
            cursor.frac_samples = 0.0;
            cursor.next_due_ns = None;
        }
        queue.push_back(QueuedAudioBuffer {
            stereo_f32: stereo,
            frames,
            context: p_context as usize,
            end_of_stream: (flags & XAUDIO2_END_OF_STREAM) != 0,
            submitted_to_ring,
        });
    }
    if voice_uses_async_thread(&v.state, &v.engine) {
        v.engine.ensure_audio_thread();
        v.engine.notify_audio_thread();
    } else if v.state.started.load(Ordering::Acquire) && v.engine.running.load(Ordering::Acquire) {
        let now_ns = v.engine.clock.now_nanos();
        let _ = advance_voice_cursor(&v.state, now_ns, false);
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn source_flush_source_buffers(this: *mut c_void) -> i32 {
    if this.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` points to a valid `SourceVoiceObject`.
    let v = unsafe { &*(this as *const SourceVoiceObject) };
    let flushed: Vec<usize> = {
        let mut guard = v.state.queue.lock().unwrap_or_else(|e| e.into_inner());
        let mut cursor = v.state.cursor.lock().unwrap_or_else(|e| e.into_inner());
        cursor.current_offset = 0;
        cursor.last_tick_ns = None;
        cursor.next_due_ns = None;
        cursor.frac_samples = 0.0;
        cursor.front_started = false;
        v.state.in_flight_buffers.store(0, Ordering::Release);
        v.state.current_buffer_context.store(0, Ordering::Release);
        guard.drain(..).map(|b| b.context).collect()
    };
    if v.state.p_callback.is_some() && !flushed.is_empty() {
        v.state
            .flushed_contexts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(flushed);
        v.engine.ensure_audio_thread();
        v.engine.notify_audio_thread();
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn source_discontinuity(_this: *mut c_void) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn source_exit_loop(_this: *mut c_void, _operation_set: u32) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn source_get_state(
    this: *mut c_void,
    p_voice_state: *mut XAudio2VoiceState,
    _flags: u32,
) {
    if this.is_null() || p_voice_state.is_null() {
        return;
    }
    // SAFETY: `this` and `p_voice_state` are valid (packed(1), possibly unaligned).
    let v = unsafe { &*(this as *const SourceVoiceObject) };
    if v.state.p_callback.is_none()
        && v.state.started.load(Ordering::Acquire)
        && v.engine.running.load(Ordering::Acquire)
    {
        let now_ns = v.engine.clock.now_nanos();
        let _ = advance_voice_cursor(&v.state, now_ns, false);
    }
    let queue_guard = v.state.queue.lock().unwrap_or_else(|e| e.into_inner());
    let in_flight = v.state.in_flight_buffers.load(Ordering::Acquire);
    let current_ctx = if in_flight > 0 {
        v.state.current_buffer_context.load(Ordering::Acquire) as *mut c_void
    } else {
        queue_guard
            .front()
            .map_or(std::ptr::null_mut(), |b| b.context as *mut c_void)
    };
    let state = XAudio2VoiceState {
        p_current_buffer_context: current_ctx,
        buffers_queued: queue_guard.len() as u32,
        samples_played: v.state.samples_played.load(Ordering::Acquire),
    };
    drop(queue_guard);
    unsafe {
        std::ptr::write_unaligned(p_voice_state, state);
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn source_set_frequency_ratio(
    this: *mut c_void,
    ratio: f32,
    _operation_set: u32,
) -> i32 {
    if this.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` points to a valid `SourceVoiceObject`.
    let v = unsafe { &*(this as *const SourceVoiceObject) };
    *v.state.freq_ratio.lock().unwrap_or_else(|e| e.into_inner()) = ratio;
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn source_get_frequency_ratio(this: *mut c_void, p_ratio: *mut f32) {
    if this.is_null() || p_ratio.is_null() {
        return;
    }
    // SAFETY: `this` and `p_ratio` are valid.
    let v = unsafe { &*(this as *const SourceVoiceObject) };
    let r = *v.state.freq_ratio.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        *p_ratio = r;
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn source_set_source_sample_rate(
    this: *mut c_void,
    _new_source_sample_rate: u32,
) -> i32 {
    if this.is_null() {
        return E_POINTER;
    }
    S_OK
}
}

pub(super) fn source_voice_vtbl() -> &'static IXAudio2SourceVoiceVtbl {
    static VTBL: std::sync::OnceLock<IXAudio2SourceVoiceVtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IXAudio2SourceVoiceVtbl {
            base: IXAudio2VoiceVtbl {
                get_voice_details: source_get_voice_details,
                set_output_voices: voice_set_output_voices,
                set_effect_chain: voice_set_effect_chain,
                enable_effect: voice_enable_effect,
                disable_effect: voice_disable_effect,
                get_effect_state: voice_get_effect_state,
                set_effect_parameters: voice_set_effect_parameters,
                get_effect_parameters: voice_get_effect_parameters,
                set_filter_parameters: voice_set_filter_parameters,
                get_filter_parameters: voice_get_filter_parameters,
                set_output_filter_parameters: voice_set_output_filter_parameters,
                get_output_filter_parameters: voice_get_output_filter_parameters,
                set_volume: source_set_volume,
                get_volume: source_get_volume,
                set_channel_volumes: voice_set_channel_volumes,
                get_channel_volumes: voice_get_channel_volumes,
                set_output_matrix: voice_set_output_matrix,
                get_output_matrix: voice_get_output_matrix,
                destroy_voice: source_destroy_voice,
            },
            start: source_start,
            stop: source_stop,
            submit_source_buffer: source_submit_source_buffer,
            flush_source_buffers: source_flush_source_buffers,
            discontinuity: source_discontinuity,
            exit_loop: source_exit_loop,
            get_state: source_get_state,
            set_frequency_ratio: source_set_frequency_ratio,
            get_frequency_ratio: source_get_frequency_ratio,
            set_source_sample_rate: source_set_source_sample_rate,
        };
        // SAFETY: `IXAudio2SourceVoiceVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}
