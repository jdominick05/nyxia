//! Clean-room Win64 COM `XAudio2` HLE over `nyxia_os::RingBufferAudio`.
//!
//! Implemented strictly from public Microsoft XAudio2 documentation.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use nyxia_os::{HostAudio, RingBufferAudio};

use crate::exports::ExportRegistry;
use crate::gdk::{E_FAIL, E_INVALIDARG, E_POINTER, S_OK};
use crate::kernel::KernelContext;

/// `E_NOINTERFACE` (`0x80004002`).
pub const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
/// `WAVE_FORMAT_PCM` (`1`).
pub const WAVE_FORMAT_PCM: u16 = 1;
/// `WAVE_FORMAT_IEEE_FLOAT` (`3`).
pub const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
/// `WAVE_FORMAT_EXTENSIBLE` (`0xFFFE`).
pub const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// Win32 `WAVEFORMATEX` (`#[repr(C)]`, 18 bytes).
#[repr(C, packed(2))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WaveFormatEx {
    /// Waveform-audio format type (`WAVE_FORMAT_PCM = 1`, `WAVE_FORMAT_IEEE_FLOAT = 3`).
    pub w_format_tag: u16,
    /// Number of channels (`1` = mono, `2` = stereo).
    pub n_channels: u16,
    /// Sample rate in samples per second (Hz).
    pub n_samples_per_sec: u32,
    /// Required average data-transfer rate in bytes per second.
    pub n_avg_bytes_per_sec: u32,
    /// Block alignment in bytes.
    pub n_block_align: u16,
    /// Bits per sample (`16` for PCM16, `32` for IEEE Float32).
    pub w_bits_per_sample: u16,
    /// Size in bytes of extra format information.
    pub cb_size: u16,
}

/// Public `XAUDIO2_BUFFER` (`#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XAudio2Buffer {
    /// Buffer flags (e.g., `XAUDIO2_END_OF_STREAM`).
    pub flags: u32,
    /// Size of the audio data buffer in bytes.
    pub audio_bytes: u32,
    /// Pointer to audio sample data.
    pub p_audio_data: *const u8,
    /// First sample in the buffer to play.
    pub play_begin: u32,
    /// Number of samples to play (`0` = entire buffer).
    pub play_length: u32,
    /// First sample of the loop region.
    pub loop_begin: u32,
    /// Length of the loop region in samples.
    pub loop_length: u32,
    /// Number of times to loop.
    pub loop_count: u32,
    /// User-supplied context pointer returned in `XAUDIO2_VOICE_STATE`.
    pub p_context: *mut c_void,
}

/// Public `XAUDIO2_VOICE_STATE` (`#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XAudio2VoiceState {
    /// Context pointer of the buffer currently being processed (or null).
    pub p_current_buffer_context: *mut c_void,
    /// Number of audio buffers currently queued on the voice.
    pub buffers_queued: u32,
    /// Total number of samples played by this voice since creation or last discontinuity.
    pub samples_played: u64,
}

impl Default for XAudio2VoiceState {
    fn default() -> Self {
        Self {
            p_current_buffer_context: std::ptr::null_mut(),
            buffers_queued: 0,
            samples_played: 0,
        }
    }
}

/// Public `XAUDIO2_VOICE_DETAILS` (`#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XAudio2VoiceDetails {
    /// Creation flags passed to voice creation.
    pub creation_flags: u32,
    /// Active voice flags.
    pub active_flags: u32,
    /// Number of input channels expected by the voice.
    pub input_channels: u32,
    /// Input sample rate expected by the voice.
    pub input_sample_rate: u32,
}

/// Public `XAUDIO2_PERFORMANCE_DATA` (`#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XAudio2PerformanceData {
    /// CPU cycles spent on audio processing since the last query.
    pub audio_cycles_since_last_query: u64,
    /// Total CPU cycles since the last query.
    pub total_cycles_since_last_query: u64,
    /// Minimum CPU cycles spent on any single quantum.
    pub minimum_cycles_per_quantum: u32,
    /// Maximum CPU cycles spent on any single quantum.
    pub maximum_cycles_per_quantum: u32,
    /// Total memory usage in bytes.
    pub memory_usage_in_bytes: u32,
    /// Current audio latency in samples.
    pub current_latency_in_samples: u32,
    /// Number of audio glitches since engine start.
    pub glitches_since_engine_started: u32,
    /// Active source voices.
    pub active_source_voice_count: u32,
    /// Total source voices.
    pub total_source_voice_count: u32,
    /// Active submix voices.
    pub active_submix_voice_count: u32,
    /// Active resamplers.
    pub active_resampler_count: u32,
    /// Active matrix mixers.
    pub active_matrix_mix_count: u32,
    /// Active XMA source voices.
    pub active_xma_source_voices: u32,
    /// XMA memory used in bytes.
    pub xma_memory_used_in_bytes: u32,
}

/// COM vtable for `IXAudio2`.
#[repr(C)]
pub struct IXAudio2Vtbl {
    /// `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IXAudio2::RegisterForCallbacks`.
    pub register_for_callbacks: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, p_callback: *mut c_void) -> i32
    ),
    /// `IXAudio2::UnregisterForCallbacks`.
    pub unregister_for_callbacks:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, p_callback: *mut c_void)),
    /// `IXAudio2::CreateSourceVoice`.
    pub create_source_voice: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            pp_source_voice: *mut *mut c_void,
            p_source_format: *const WaveFormatEx,
            flags: u32,
            max_frequency_ratio: f32,
            p_callback: *mut c_void,
            p_send_list: *const c_void,
            p_effect_chain: *const c_void,
        ) -> i32
    ),
    /// `IXAudio2::CreateSubmixVoice`.
    pub create_submix_voice: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            pp_submix_voice: *mut *mut c_void,
            input_channels: u32,
            input_sample_rate: u32,
            flags: u32,
            processing_stage: u32,
            p_send_list: *const c_void,
            p_effect_chain: *const c_void,
        ) -> i32
    ),
    /// `IXAudio2::CreateMasteringVoice`.
    pub create_mastering_voice: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            pp_mastering_voice: *mut *mut c_void,
            input_channels: u32,
            input_sample_rate: u32,
            flags: u32,
            sz_device_id: *const u16,
            p_effect_chain: *const c_void,
            stream_category: u32,
        ) -> i32
    ),
    /// `IXAudio2::StartEngine`.
    pub start_engine: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// `IXAudio2::StopEngine`.
    pub stop_engine: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void)),
    /// `IXAudio2::CommitChanges`.
    pub commit_changes:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, operation_set: u32) -> i32),
    /// `IXAudio2::GetPerformanceData`.
    pub get_performance_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, p_perf_data: *mut XAudio2PerformanceData)
    ),
    /// `IXAudio2::SetDebugConfiguration`.
    pub set_debug_configuration: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            p_debug_configuration: *const c_void,
            p_reserved: *mut c_void,
        )
    ),
}

/// Base COM vtable for `IXAudio2Voice` (shared prefix of mastering, submix, and source voices).
#[repr(C)]
pub struct IXAudio2VoiceVtbl {
    /// `IXAudio2Voice::GetVoiceDetails`.
    pub get_voice_details: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, p_voice_details: *mut XAudio2VoiceDetails)
    ),
    /// `IXAudio2Voice::SetOutputVoices`.
    pub set_output_voices: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, p_send_list: *const c_void) -> i32
    ),
    /// `IXAudio2Voice::SetEffectChain`.
    pub set_effect_chain: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, p_effect_chain: *const c_void) -> i32
    ),
    /// `IXAudio2Voice::EnableEffect`.
    pub enable_effect: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, effect_index: u32, operation_set: u32) -> i32
    ),
    /// `IXAudio2Voice::DisableEffect`.
    pub disable_effect: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, effect_index: u32, operation_set: u32) -> i32
    ),
    /// `IXAudio2Voice::GetEffectState`.
    pub get_effect_state: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, effect_index: u32, p_enabled: *mut u32)
    ),
    /// `IXAudio2Voice::SetEffectParameters`.
    pub set_effect_parameters: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            effect_index: u32,
            p_parameters: *const c_void,
            parameters_byte_size: u32,
            operation_set: u32,
        ) -> i32
    ),
    /// `IXAudio2Voice::GetEffectParameters`.
    pub get_effect_parameters: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            effect_index: u32,
            p_parameters: *mut c_void,
            parameters_byte_size: u32,
        ) -> i32
    ),
    /// `IXAudio2Voice::SetFilterParameters`.
    pub set_filter_parameters: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            p_parameters: *const c_void,
            operation_set: u32,
        ) -> i32
    ),
    /// `IXAudio2Voice::GetFilterParameters`.
    pub get_filter_parameters:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, p_parameters: *mut c_void)),
    /// `IXAudio2Voice::SetOutputFilterParameters`.
    pub set_output_filter_parameters: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            p_destination_voice: *mut c_void,
            p_parameters: *const c_void,
            operation_set: u32,
        ) -> i32
    ),
    /// `IXAudio2Voice::GetOutputFilterParameters`.
    pub get_output_filter_parameters: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            p_destination_voice: *mut c_void,
            p_parameters: *mut c_void,
        )
    ),
    /// `IXAudio2Voice::SetVolume`.
    pub set_volume: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, volume: f32, operation_set: u32) -> i32
    ),
    /// `IXAudio2Voice::GetVolume`.
    pub get_volume:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, p_volume: *mut f32)),
    /// `IXAudio2Voice::SetChannelVolumes`.
    pub set_channel_volumes: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            channels: u32,
            p_volumes: *const f32,
            operation_set: u32,
        ) -> i32
    ),
    /// `IXAudio2Voice::GetChannelVolumes`.
    pub get_channel_volumes: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, channels: u32, p_volumes: *mut f32)
    ),
    /// `IXAudio2Voice::SetOutputMatrix`.
    pub set_output_matrix: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            p_destination_voice: *mut c_void,
            source_channels: u32,
            destination_channels: u32,
            p_level_matrix: *const f32,
            operation_set: u32,
        ) -> i32
    ),
    /// `IXAudio2Voice::GetOutputMatrix`.
    pub get_output_matrix: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            p_destination_voice: *mut c_void,
            source_channels: u32,
            destination_channels: u32,
            p_level_matrix: *mut f32,
        )
    ),
    /// `IXAudio2Voice::DestroyVoice`.
    pub destroy_voice: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void)),
}

/// COM vtable for `IXAudio2MasteringVoice`.
#[repr(C)]
pub struct IXAudio2MasteringVoiceVtbl {
    /// Inherited `IXAudio2Voice` methods.
    pub base: IXAudio2VoiceVtbl,
    /// `IXAudio2MasteringVoice::GetChannelMask`.
    pub get_channel_mask: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, p_channel_mask: *mut u32) -> i32
    ),
}

/// COM vtable for `IXAudio2SourceVoice`.
#[repr(C)]
pub struct IXAudio2SourceVoiceVtbl {
    /// Inherited `IXAudio2Voice` methods.
    pub base: IXAudio2VoiceVtbl,
    /// `IXAudio2SourceVoice::Start`.
    pub start: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, flags: u32, operation_set: u32) -> i32
    ),
    /// `IXAudio2SourceVoice::Stop`.
    pub stop: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, flags: u32, operation_set: u32) -> i32
    ),
    /// `IXAudio2SourceVoice::SubmitSourceBuffer`.
    pub submit_source_buffer: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            p_buffer: *const XAudio2Buffer,
            p_buffer_wma: *const c_void,
        ) -> i32
    ),
    /// `IXAudio2SourceVoice::FlushSourceBuffers`.
    pub flush_source_buffers:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// `IXAudio2SourceVoice::Discontinuity`.
    pub discontinuity: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> i32),
    /// `IXAudio2SourceVoice::ExitLoop`.
    pub exit_loop:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, operation_set: u32) -> i32),
    /// `IXAudio2SourceVoice::GetState`.
    pub get_state: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            p_voice_state: *mut XAudio2VoiceState,
            flags: u32,
        )
    ),
    /// `IXAudio2SourceVoice::SetFrequencyRatio`.
    pub set_frequency_ratio: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, ratio: f32, operation_set: u32) -> i32
    ),
    /// `IXAudio2SourceVoice::GetFrequencyRatio`.
    pub get_frequency_ratio:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, p_ratio: *mut f32)),
    /// `IXAudio2SourceVoice::SetSourceSampleRate`.
    pub set_source_sample_rate: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, new_source_sample_rate: u32) -> i32
    ),
}

struct XAudio2EngineState {
    ring: Arc<RingBufferAudio>,
    running: AtomicBool,
    master_volume: Mutex<f32>,
    total_source_voices: AtomicU32,
    active_source_voices: AtomicU32,
}

#[repr(C)]
struct XAudio2Object {
    lp_vtbl: *const IXAudio2Vtbl,
    refcount: AtomicU32,
    engine: Arc<XAudio2EngineState>,
}

#[repr(C)]
struct MasteringVoiceObject {
    lp_vtbl: *const IXAudio2MasteringVoiceVtbl,
    details: XAudio2VoiceDetails,
    volume: Mutex<f32>,
    engine: Arc<XAudio2EngineState>,
}

struct QueuedAudioBuffer {
    stereo_f32: Vec<f32>,
    frames: u64,
    context: usize,
}

#[repr(C)]
struct SourceVoiceObject {
    lp_vtbl: *const IXAudio2SourceVoiceVtbl,
    details: XAudio2VoiceDetails,
    format: WaveFormatEx,
    volume: Mutex<f32>,
    freq_ratio: Mutex<f32>,
    started: AtomicBool,
    samples_played: AtomicU64,
    queue: Mutex<VecDeque<QueuedAudioBuffer>>,
    engine: Arc<XAudio2EngineState>,
}

fn convert_to_stereo_f32(format: &WaveFormatEx, raw: &[u8]) -> Result<(Vec<f32>, u64), i32> {
    let channels = format.n_channels as usize;
    let bits = format.w_bits_per_sample;
    let tag = format.w_format_tag;
    if channels == 0 {
        return Err(E_INVALIDARG);
    }

    let mono_or_stereo_frames = match (tag, bits) {
        (WAVE_FORMAT_PCM, 16) => {
            let bytes_per_frame = channels * 2;
            if bytes_per_frame == 0 {
                return Err(E_INVALIDARG);
            }
            let frames = raw.len() / bytes_per_frame;
            let mut out = Vec::with_capacity(frames * 2);
            for frame in 0..frames {
                let base = frame * bytes_per_frame;
                let s0 = i16::from_le_bytes([raw[base], raw[base + 1]]) as f32 / 32768.0;
                let s1 = if channels >= 2 {
                    i16::from_le_bytes([raw[base + 2], raw[base + 3]]) as f32 / 32768.0
                } else {
                    s0
                };
                out.push(s0);
                out.push(s1);
            }
            (out, frames as u64)
        }
        (WAVE_FORMAT_IEEE_FLOAT | WAVE_FORMAT_EXTENSIBLE, 32) => {
            let bytes_per_frame = channels * 4;
            if bytes_per_frame == 0 {
                return Err(E_INVALIDARG);
            }
            let frames = raw.len() / bytes_per_frame;
            let mut out = Vec::with_capacity(frames * 2);
            for frame in 0..frames {
                let base = frame * bytes_per_frame;
                let s0 =
                    f32::from_le_bytes([raw[base], raw[base + 1], raw[base + 2], raw[base + 3]]);
                let s1 = if channels >= 2 {
                    f32::from_le_bytes([raw[base + 4], raw[base + 5], raw[base + 6], raw[base + 7]])
                } else {
                    s0
                };
                out.push(s0);
                out.push(s1);
            }
            (out, frames as u64)
        }
        _ => return Err(E_INVALIDARG),
    };

    Ok(mono_or_stereo_frames)
}

fn push_buffer_to_ring(voice: &SourceVoiceObject, mut stereo: Vec<f32>, frames: u64) {
    let v_vol = *voice.volume.lock().unwrap_or_else(|e| e.into_inner());
    let m_vol = *voice
        .engine
        .master_volume
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let gain = v_vol * m_vol;
    if (gain - 1.0).abs() > f32::EPSILON {
        for s in &mut stereo {
            *s *= gain;
        }
    }
    let _ = voice.engine.ring.submit_pcm_f32(&stereo);
    voice.samples_played.fetch_add(frames, Ordering::AcqRel);
}

fn drain_source_queue(voice: &SourceVoiceObject) {
    if !voice.started.load(Ordering::Acquire) || !voice.engine.running.load(Ordering::Acquire) {
        return;
    }
    loop {
        let next = {
            let mut guard = voice.queue.lock().unwrap_or_else(|e| e.into_inner());
            guard.pop_front()
        };
        let Some(buf) = next else {
            break;
        };
        push_buffer_to_ring(voice, buf.stereo_f32, buf.frames);
    }
}

// ============================================================================
// IXAudio2 methods
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn xa2_query_interface(
    this: *mut c_void,
    _riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` is a valid `XAudio2Object`; increment refcount.
    unsafe {
        xa2_add_ref(this);
        *ppv = this;
    }
    S_OK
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
    _this: *mut c_void,
    _p_callback: *mut c_void,
) -> i32 {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xa2_unregister_for_callbacks(
    _this: *mut c_void,
    _p_callback: *mut c_void,
) {
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn xa2_create_source_voice(
    this: *mut c_void,
    pp_source_voice: *mut *mut c_void,
    p_source_format: *const WaveFormatEx,
    flags: u32,
    _max_frequency_ratio: f32,
    _p_callback: *mut c_void,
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

    let voice = Box::new(SourceVoiceObject {
        lp_vtbl: source_voice_vtbl(),
        details: XAudio2VoiceDetails {
            creation_flags: flags,
            active_flags: flags,
            input_channels: u32::from(fmt.n_channels),
            input_sample_rate: fmt.n_samples_per_sec,
        },
        format: fmt,
        volume: Mutex::new(1.0),
        freq_ratio: Mutex::new(1.0),
        started: AtomicBool::new(false),
        samples_played: AtomicU64::new(0),
        queue: Mutex::new(VecDeque::new()),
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
    // SAFETY: `p_perf_data` is non-null and writable.
    unsafe {
        *p_perf_data = perf;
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

fn xaudio2_vtbl() -> &'static IXAudio2Vtbl {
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
    // SAFETY: `this` and `p_voice_details` are valid.
    let v = unsafe { &*(this as *const MasteringVoiceObject) };
    unsafe {
        *p_voice_details = v.details;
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

fn mastering_voice_vtbl() -> &'static IXAudio2MasteringVoiceVtbl {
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
    // SAFETY: `this` and `p_voice_details` are valid.
    let v = unsafe { &*(this as *const SourceVoiceObject) };
    unsafe {
        *p_voice_details = v.details;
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
    *v.volume.lock().unwrap_or_else(|e| e.into_inner()) = volume;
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
    let vol = *v.volume.lock().unwrap_or_else(|e| e.into_inner());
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
        if v.started.load(Ordering::Acquire) {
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
    if !v.started.swap(true, Ordering::AcqRel) {
        v.engine
            .active_source_voices
            .fetch_add(1, Ordering::Relaxed);
    }
    drain_source_queue(v);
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
    if v.started.swap(false, Ordering::AcqRel) {
        v.engine
            .active_source_voices
            .fetch_sub(1, Ordering::Relaxed);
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
    // SAFETY: `this` and `p_buffer` are non-null and valid.
    let v = unsafe { &*(this as *const SourceVoiceObject) };
    let buf = unsafe { *p_buffer };
    if buf.audio_bytes > 0 && buf.p_audio_data.is_null() {
        return E_POINTER;
    }
    let raw = if buf.audio_bytes == 0 {
        &[][..]
    } else {
        // SAFETY: `p_audio_data` is non-null and valid for `audio_bytes`.
        unsafe { std::slice::from_raw_parts(buf.p_audio_data, buf.audio_bytes as usize) }
    };

    let (mut stereo, mut frames) = match convert_to_stereo_f32(&v.format, raw) {
        Ok(res) => res,
        Err(hr) => return hr,
    };

    if buf.play_begin > 0 || buf.play_length > 0 {
        let start = (buf.play_begin as usize).min(frames as usize);
        let len = if buf.play_length == 0 {
            (frames as usize).saturating_sub(start)
        } else {
            (buf.play_length as usize).min((frames as usize).saturating_sub(start))
        };
        stereo = stereo[start * 2..(start + len) * 2].to_vec();
        frames = len as u64;
    }

    if v.started.load(Ordering::Acquire) && v.engine.running.load(Ordering::Acquire) {
        push_buffer_to_ring(v, stereo, frames);
    } else {
        v.queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(QueuedAudioBuffer {
                stereo_f32: stereo,
                frames,
                context: buf.p_context as usize,
            });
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
    v.queue.lock().unwrap_or_else(|e| e.into_inner()).clear();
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
    // SAFETY: `this` and `p_voice_state` are valid.
    let v = unsafe { &*(this as *const SourceVoiceObject) };
    let queue_guard = v.queue.lock().unwrap_or_else(|e| e.into_inner());
    let state = XAudio2VoiceState {
        p_current_buffer_context: queue_guard
            .front()
            .map_or(std::ptr::null_mut(), |b| b.context as *mut c_void),
        buffers_queued: queue_guard.len() as u32,
        samples_played: v.samples_played.load(Ordering::Acquire),
    };
    unsafe {
        *p_voice_state = state;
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
    *v.freq_ratio.lock().unwrap_or_else(|e| e.into_inner()) = ratio;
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
    let r = *v.freq_ratio.lock().unwrap_or_else(|e| e.into_inner());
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

fn source_voice_vtbl() -> &'static IXAudio2SourceVoiceVtbl {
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

nyxia_guest_fn! {
/// `XAudio2Create(ppXAudio2, Flags, XAudio2Processor) -> HRESULT`.
///
/// # Safety
///
/// `pp_xaudio2` must be a valid writable pointer to receive the `IXAudio2*` COM interface.
pub unsafe extern "win64" fn win64_xaudio2_create(
    pp_xaudio2: *mut *mut c_void,
    flags: u32,
    xaudio2_processor: u32,
) -> i32 {
    if pp_xaudio2.is_null() {
        crate::trace::record_hle_call(format!(
            "XAudio2Create(ppXAudio2=0x0, flags={flags:#x}, proc={xaudio2_processor:#x}) -> {E_POINTER:#x}"
        ));
        return E_POINTER;
    }
    let ring = match KernelContext::current() {
        Some(ctx) => Arc::clone(ctx.audio()),
        None => match RingBufferAudio::new(48_000, 2, 32_768) {
            Ok(r) => Arc::new(r),
            Err(_) => {
                crate::trace::record_hle_call(format!(
                    "XAudio2Create(ppXAudio2={:#x}, flags={flags:#x}, proc={xaudio2_processor:#x}) -> {E_FAIL:#x}",
                    pp_xaudio2 as usize
                ));
                return E_FAIL;
            }
        },
    };
    let engine = Arc::new(XAudio2EngineState {
        ring,
        running: AtomicBool::new(true),
        master_volume: Mutex::new(1.0),
        total_source_voices: AtomicU32::new(0),
        active_source_voices: AtomicU32::new(0),
    });
    let obj = Box::new(XAudio2Object {
        lp_vtbl: xaudio2_vtbl(),
        refcount: AtomicU32::new(1),
        engine,
    });
    let ptr = Box::into_raw(obj) as *mut c_void;
    // SAFETY: `pp_xaudio2` is non-null and writable.
    unsafe {
        *pp_xaudio2 = ptr;
    }
    crate::trace::record_hle_call(format!(
        "XAudio2Create(ppXAudio2={:#x}, flags={flags:#x}, proc={xaudio2_processor:#x}) -> S_OK ({:#x})",
        pp_xaudio2 as usize, ptr as usize
    ));
    S_OK
}
}

/// Register `xaudio2_9.dll` and `xaudio2_9redist.dll` exports.
pub fn register_xaudio2_exports(registry: &mut ExportRegistry) {
    let create_addr = win64_xaudio2_create as *const () as usize;
    registry.register_fn("xaudio2_9", "XAudio2Create", create_addr);
    registry.register_ordinal("xaudio2_9", 1, create_addr);
    registry.register_alias("xaudio2_9redist", "xaudio2_9");
}
