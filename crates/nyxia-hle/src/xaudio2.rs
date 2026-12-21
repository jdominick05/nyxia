//! Clean-room Win64 COM `XAudio2` HLE over `nyxia_os::RingBufferAudio`.
//!
//! Implemented strictly from public Microsoft XAudio2 documentation.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::Duration;

use nyxia_os::{HostAudio, RingBufferAudio};

use crate::exports::ExportRegistry;
use crate::gdk::{E_FAIL, E_INVALIDARG, E_POINTER, S_OK};
use crate::kernel::{KernelContext, KernelShutdownListener};
use crate::tls::GuestStaticTlsGuard;

/// `E_NOINTERFACE` (`0x80004002`).
pub const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
/// `WAVE_FORMAT_PCM` (`1`).
pub const WAVE_FORMAT_PCM: u16 = 1;
/// `WAVE_FORMAT_IEEE_FLOAT` (`3`).
pub const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
/// `WAVE_FORMAT_EXTENSIBLE` (`0xFFFE`).
pub const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
/// `XAUDIO2_END_OF_STREAM` (`0x0040`).
pub const XAUDIO2_END_OF_STREAM: u32 = 0x0040;

const AUDIO_QUANTUM: Duration = Duration::from_millis(5);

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

/// Public `XAUDIO2_BUFFER` (`#pragma pack(push, 1)`, 44 bytes).
#[repr(C, packed(1))]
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
    /// User-supplied context pointer returned in `XAUDIO2_VOICE_STATE` and voice callbacks.
    pub p_context: *mut c_void,
}

/// Public `XAUDIO2_VOICE_STATE` (`#pragma pack(push, 1)`, 20 bytes).
#[repr(C, packed(1))]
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

/// Public `XAUDIO2_VOICE_DETAILS` (`#pragma pack(push, 1)`, 16 bytes).
#[repr(C, packed(1))]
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

/// Public `XAUDIO2_PERFORMANCE_DATA` (`#pragma pack(push, 1)`, 64 bytes: 2 `u64` + 12 `u32`).
#[repr(C, packed(1))]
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

// Compile-time verification against public Microsoft `xaudio2.h` (`#pragma pack(push, 1)`).
const _: () = {
    assert!(std::mem::size_of::<XAudio2Buffer>() == 44);
    assert!(std::mem::offset_of!(XAudio2Buffer, p_context) == 0x24);
    assert!(std::mem::size_of::<XAudio2VoiceState>() == 20);
    assert!(std::mem::offset_of!(XAudio2VoiceState, samples_played) == 0x0C);
    assert!(std::mem::size_of::<XAudio2VoiceDetails>() == 16);
    assert!(std::mem::size_of::<XAudio2PerformanceData>() == 64);
};

/// Clean-room C++ vtable for `IXAudio2VoiceCallback` (no `IUnknown` prefix per public `xaudio2.h`).
#[repr(C)]
pub struct IXAudio2VoiceCallbackVtbl {
    /// Slot 0: `IXAudio2VoiceCallback::OnVoiceProcessingPassStart`.
    pub on_voice_processing_pass_start:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, bytes_required: u32)),
    /// Slot 1: `IXAudio2VoiceCallback::OnVoiceProcessingPassEnd`.
    pub on_voice_processing_pass_end:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void)),
    /// Slot 2: `IXAudio2VoiceCallback::OnStreamEnd`.
    pub on_stream_end: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void)),
    /// Slot 3: `IXAudio2VoiceCallback::OnBufferStart`.
    pub on_buffer_start: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, p_buffer_context: *mut c_void)
    ),
    /// Slot 4: `IXAudio2VoiceCallback::OnBufferEnd`.
    pub on_buffer_end: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, p_buffer_context: *mut c_void)
    ),
    /// Slot 5: `IXAudio2VoiceCallback::OnLoopEnd`.
    pub on_loop_end: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, p_buffer_context: *mut c_void)
    ),
    /// Slot 6: `IXAudio2VoiceCallback::OnVoiceError`.
    pub on_voice_error: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, p_buffer_context: *mut c_void, error: i32)
    ),
}

/// Clean-room C++ vtable for `IXAudio2EngineCallback` (no `IUnknown` prefix per public `xaudio2.h`).
#[repr(C)]
pub struct IXAudio2EngineCallbackVtbl {
    /// Slot 0: `IXAudio2EngineCallback::OnProcessingPassStart`.
    pub on_processing_pass_start: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void)),
    /// Slot 1: `IXAudio2EngineCallback::OnProcessingPassEnd`.
    pub on_processing_pass_end: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void)),
    /// Slot 2: `IXAudio2EngineCallback::OnCriticalError`.
    pub on_critical_error:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, error: i32)),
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

struct CallbackExecState {
    executing: bool,
    thread_id: Option<std::thread::ThreadId>,
}

struct CallbackExecSync {
    stopped: AtomicBool,
    state: Mutex<CallbackExecState>,
    cv: Condvar,
}

impl CallbackExecSync {
    fn new() -> Self {
        Self {
            stopped: AtomicBool::new(false),
            state: Mutex::new(CallbackExecState {
                executing: false,
                thread_id: None,
            }),
            cv: Condvar::new(),
        }
    }

    fn try_enter(&self) -> Option<CallbackExecGuard<'_>> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.stopped.load(Ordering::Acquire) {
            return None;
        }
        guard.executing = true;
        guard.thread_id = Some(std::thread::current().id());
        Some(CallbackExecGuard { sync: self })
    }

    fn stop_and_wait(&self) {
        let current = std::thread::current().id();
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.stopped.store(true, Ordering::Release);
        while guard.executing && guard.thread_id != Some(current) {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }
}

struct CallbackExecGuard<'a> {
    sync: &'a CallbackExecSync,
}

impl Drop for CallbackExecGuard<'_> {
    fn drop(&mut self) {
        let mut guard = self.sync.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.executing = false;
        guard.thread_id = None;
        self.sync.cv.notify_all();
    }
}

struct EngineCallbackEntry {
    ptr: usize,
    exec: CallbackExecSync,
}

/// Read a vtable slot address safely without forming a reference over potentially null slots.
unsafe fn read_vtbl_slot(obj_addr: usize, slot_index: usize) -> usize {
    if obj_addr == 0 {
        return 0;
    }
    // SAFETY: caller guarantees `obj_addr` points to a live C++ interface with a vtable pointer.
    let vtbl_addr = unsafe { std::ptr::read_unaligned(obj_addr as *const usize) };
    if vtbl_addr == 0 {
        return 0;
    }
    // SAFETY: `slot_index` is within the fixed public XAudio2 callback vtable layout.
    unsafe {
        std::ptr::read_unaligned(
            (vtbl_addr + slot_index * std::mem::size_of::<usize>()) as *const usize,
        )
    }
}

fn invoke_voice_pass_start(cb_addr: usize, bytes_required: u32) {
    // SAFETY: `cb_addr` is guarded by `CallbackExecSync` while active.
    let fn_addr = unsafe { read_vtbl_slot(cb_addr, 0) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return;
    }
    type FnTy = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u32));
    // SAFETY: slot 0 matches `IXAudio2VoiceCallback::OnVoiceProcessingPassStart`.
    let f: FnTy = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
    unsafe { f(cb_addr as *mut c_void, bytes_required) };
}

fn invoke_voice_pass_end(cb_addr: usize) {
    let fn_addr = unsafe { read_vtbl_slot(cb_addr, 1) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return;
    }
    type FnTy = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void));
    // SAFETY: slot 1 matches `IXAudio2VoiceCallback::OnVoiceProcessingPassEnd`.
    let f: FnTy = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
    unsafe { f(cb_addr as *mut c_void) };
}

fn invoke_voice_stream_end(cb_addr: usize) {
    let fn_addr = unsafe { read_vtbl_slot(cb_addr, 2) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return;
    }
    type FnTy = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void));
    // SAFETY: slot 2 matches `IXAudio2VoiceCallback::OnStreamEnd`.
    let f: FnTy = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
    unsafe { f(cb_addr as *mut c_void) };
}

fn invoke_voice_buffer_start(cb_addr: usize, context: usize) {
    let fn_addr = unsafe { read_vtbl_slot(cb_addr, 3) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return;
    }
    type FnTy = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void));
    // SAFETY: slot 3 matches `IXAudio2VoiceCallback::OnBufferStart`.
    let f: FnTy = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
    unsafe { f(cb_addr as *mut c_void, context as *mut c_void) };
}

fn invoke_voice_buffer_end(cb_addr: usize, context: usize) {
    let fn_addr = unsafe { read_vtbl_slot(cb_addr, 4) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return;
    }
    type FnTy = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut c_void));
    // SAFETY: slot 4 matches `IXAudio2VoiceCallback::OnBufferEnd`.
    let f: FnTy = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
    unsafe { f(cb_addr as *mut c_void, context as *mut c_void) };
}

fn invoke_engine_pass_start(cb_addr: usize) {
    let fn_addr = unsafe { read_vtbl_slot(cb_addr, 0) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return;
    }
    type FnTy = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void));
    // SAFETY: slot 0 matches `IXAudio2EngineCallback::OnProcessingPassStart`.
    let f: FnTy = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
    unsafe { f(cb_addr as *mut c_void) };
}

fn invoke_engine_pass_end(cb_addr: usize) {
    let fn_addr = unsafe { read_vtbl_slot(cb_addr, 1) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return;
    }
    type FnTy = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void));
    // SAFETY: slot 1 matches `IXAudio2EngineCallback::OnProcessingPassEnd`.
    let f: FnTy = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
    unsafe { f(cb_addr as *mut c_void) };
}

struct XAudio2EngineState {
    ring: Arc<RingBufferAudio>,
    running: AtomicBool,
    shutdown: AtomicBool,
    master_volume: Mutex<f32>,
    total_source_voices: AtomicU32,
    active_source_voices: AtomicU32,
    parent_ctx: Option<Weak<KernelContext>>,
    voices: Mutex<Vec<Arc<SourceVoiceState>>>,
    engine_callbacks: Mutex<Vec<Arc<EngineCallbackEntry>>>,
    has_engine_callbacks: AtomicBool,
    wake_pending: Mutex<bool>,
    wake_cv: Condvar,
    audio_thread: Mutex<Option<JoinHandle<()>>>,
}

impl XAudio2EngineState {
    fn notify_audio_thread(&self) {
        let mut pending = self.wake_pending.lock().unwrap_or_else(|e| e.into_inner());
        *pending = true;
        self.wake_cv.notify_all();
    }

    fn ensure_audio_thread(self: &Arc<Self>) {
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

    fn shutdown(&self) {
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
    end_of_stream: bool,
}

struct SourceVoiceState {
    volume: Mutex<f32>,
    freq_ratio: Mutex<f32>,
    started: AtomicBool,
    samples_played: AtomicU64,
    p_callback: Option<usize>,
    queue: Mutex<VecDeque<QueuedAudioBuffer>>,
    flushed_contexts: Mutex<VecDeque<usize>>,
    current_buffer_context: AtomicUsize,
    in_flight_buffers: AtomicU32,
    callback_exec: CallbackExecSync,
}

#[repr(C)]
struct SourceVoiceObject {
    lp_vtbl: *const IXAudio2SourceVoiceVtbl,
    details: XAudio2VoiceDetails,
    format: WaveFormatEx,
    state: Arc<SourceVoiceState>,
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
        (WAVE_FORMAT_PCM | WAVE_FORMAT_EXTENSIBLE, 16) => {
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

fn push_buffer_to_ring(
    state: &SourceVoiceState,
    engine: &XAudio2EngineState,
    mut stereo: Vec<f32>,
    frames: u64,
) {
    if !stereo.is_empty() {
        let v_vol = *state.volume.lock().unwrap_or_else(|e| e.into_inner());
        let m_vol = *engine
            .master_volume
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let gain = v_vol * m_vol;
        if (gain - 1.0).abs() > f32::EPSILON {
            for s in &mut stereo {
                *s *= gain;
            }
        }
        let _ = engine.ring.submit_pcm_f32(&stereo);
    }
    if frames > 0 {
        state.samples_played.fetch_add(frames, Ordering::AcqRel);
    }
}

fn voice_uses_async_thread(state: &SourceVoiceState, engine: &XAudio2EngineState) -> bool {
    state.p_callback.is_some() || engine.has_engine_callbacks.load(Ordering::Acquire)
}

fn drain_source_queue_sync(voice: &SourceVoiceObject) {
    if !voice.state.started.load(Ordering::Acquire) || !voice.engine.running.load(Ordering::Acquire)
    {
        return;
    }
    loop {
        let next = {
            let mut guard = voice.state.queue.lock().unwrap_or_else(|e| e.into_inner());
            guard.pop_front()
        };
        let Some(buf) = next else {
            break;
        };
        push_buffer_to_ring(&voice.state, &voice.engine, buf.stereo_f32, buf.frames);
    }
}

fn audio_thread_process_voice(engine: &XAudio2EngineState, voice: &SourceVoiceState) {
    let Some(_guard) = voice.callback_exec.try_enter() else {
        return;
    };

    // 1. Drain any flushed buffer contexts from `FlushSourceBuffers`.
    let flushed: Vec<usize> = {
        let mut guard = voice
            .flushed_contexts
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.drain(..).collect()
    };
    if let Some(cb) = voice.p_callback {
        for ctx in flushed {
            if voice.callback_exec.is_stopped() || engine.shutdown.load(Ordering::Acquire) {
                return;
            }
            invoke_voice_buffer_end(cb, ctx);
        }
    }

    if !voice.started.load(Ordering::Acquire)
        || voice.callback_exec.is_stopped()
        || engine.shutdown.load(Ordering::Acquire)
    {
        return;
    }

    if let Some(cb) = voice.p_callback {
        invoke_voice_pass_start(cb, 0);
        while voice.started.load(Ordering::Acquire)
            && !voice.callback_exec.is_stopped()
            && !engine.shutdown.load(Ordering::Acquire)
        {
            let next = {
                let mut guard = voice.queue.lock().unwrap_or_else(|e| e.into_inner());
                guard.pop_front()
            };
            let Some(buf) = next else {
                break;
            };
            voice
                .current_buffer_context
                .store(buf.context, Ordering::Release);
            voice.in_flight_buffers.fetch_add(1, Ordering::AcqRel);
            invoke_voice_buffer_start(cb, buf.context);
            push_buffer_to_ring(voice, engine, buf.stereo_f32, buf.frames);
            voice.in_flight_buffers.fetch_sub(1, Ordering::AcqRel);
            voice.current_buffer_context.store(0, Ordering::Release);
            if voice.callback_exec.is_stopped() || engine.shutdown.load(Ordering::Acquire) {
                return;
            }
            invoke_voice_buffer_end(cb, buf.context);
            if buf.end_of_stream
                && !voice.callback_exec.is_stopped()
                && !engine.shutdown.load(Ordering::Acquire)
            {
                invoke_voice_stream_end(cb);
            }
        }
        if !voice.callback_exec.is_stopped() && !engine.shutdown.load(Ordering::Acquire) {
            invoke_voice_pass_end(cb);
        }
    } else {
        while voice.started.load(Ordering::Acquire)
            && !voice.callback_exec.is_stopped()
            && !engine.shutdown.load(Ordering::Acquire)
        {
            let next = {
                let mut guard = voice.queue.lock().unwrap_or_else(|e| e.into_inner());
                guard.pop_front()
            };
            let Some(buf) = next else {
                break;
            };
            push_buffer_to_ring(voice, engine, buf.stereo_f32, buf.frames);
        }
    }
}

fn audio_thread_loop(engine: Arc<XAudio2EngineState>, parent_ctx: Option<Weak<KernelContext>>) {
    let mut tls_guard: Option<GuestStaticTlsGuard> = None;
    let mut tls_attached = false;
    if let Some(ref weak_ctx) = parent_ctx {
        let Some(ctx) = weak_ctx.upgrade() else {
            return;
        };
        let _kernel_guard = KernelContext::enter(&ctx);
        tls_guard = ctx.modules().enter_guest_static_tls().ok();
        ctx.modules().sync_active_guest_static_tls();
        // SAFETY: `notify_thread_tls(true)` runs while KernelContext and static TLS are active.
        unsafe { ctx.modules().notify_thread_tls(true) };
        tls_attached = true;
    }

    loop {
        if engine.shutdown.load(Ordering::Acquire) {
            break;
        }
        {
            let mut pending = engine
                .wake_pending
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !*pending && !engine.shutdown.load(Ordering::Acquire) {
                let (ng, _) = engine
                    .wake_cv
                    .wait_timeout(pending, AUDIO_QUANTUM)
                    .unwrap_or_else(|e| e.into_inner());
                pending = ng;
            }
            if engine.shutdown.load(Ordering::Acquire) {
                break;
            }
            *pending = false;
        }

        if !engine.running.load(Ordering::Acquire) {
            continue;
        }

        // Bind `KernelContext` strictly for this processing pass so zero strong
        // `Arc<KernelContext>` references remain held while parked on `wake_cv`.
        let _pass_kernel_guard = match parent_ctx {
            Some(ref weak_ctx) => {
                let Some(ctx) = weak_ctx.upgrade() else {
                    break;
                };
                ctx.modules().sync_active_guest_static_tls();
                Some(KernelContext::enter(&ctx))
            }
            None => None,
        };

        // Snapshot registered engine callbacks without holding lock during dispatch.
        let eng_cbs: Vec<Arc<EngineCallbackEntry>> = engine
            .engine_callbacks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .cloned()
            .collect();

        for ec in &eng_cbs {
            if engine.shutdown.load(Ordering::Acquire) {
                break;
            }
            if let Some(_guard) = ec.exec.try_enter() {
                invoke_engine_pass_start(ec.ptr);
            }
        }
        if engine.shutdown.load(Ordering::Acquire) {
            break;
        }

        // Snapshot registered source voices without holding lock during dispatch.
        let voices: Vec<Arc<SourceVoiceState>> = engine
            .voices
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .cloned()
            .collect();

        for voice in &voices {
            if engine.shutdown.load(Ordering::Acquire) {
                break;
            }
            audio_thread_process_voice(&engine, voice);
        }
        if engine.shutdown.load(Ordering::Acquire) {
            break;
        }

        for ec in &eng_cbs {
            if engine.shutdown.load(Ordering::Acquire) {
                break;
            }
            if let Some(_guard) = ec.exec.try_enter() {
                invoke_engine_pass_end(ec.ptr);
            }
        }
    }

    if tls_attached
        && let Some(ref weak_ctx) = parent_ctx
        && let Some(ctx) = weak_ctx.upgrade()
    {
        let _kernel_guard = KernelContext::enter(&ctx);
        ctx.modules().sync_active_guest_static_tls();
        // SAFETY: `notify_thread_tls(false)` runs while KernelContext and static TLS are active.
        unsafe { ctx.modules().notify_thread_tls(false) };
    }
    drop(tls_guard);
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
        started: AtomicBool::new(false),
        samples_played: AtomicU64::new(0),
        p_callback: cb,
        queue: Mutex::new(VecDeque::new()),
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
    }
    if voice_uses_async_thread(&v.state, &v.engine) {
        v.engine.ensure_audio_thread();
        v.engine.notify_audio_thread();
    } else {
        drain_source_queue_sync(v);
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

    if voice_uses_async_thread(&v.state, &v.engine) {
        v.state
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(QueuedAudioBuffer {
                stereo_f32: stereo,
                frames,
                context: p_context as usize,
                end_of_stream: (flags & XAUDIO2_END_OF_STREAM) != 0,
            });
        v.engine.ensure_audio_thread();
        v.engine.notify_audio_thread();
    } else if v.state.started.load(Ordering::Acquire) && v.engine.running.load(Ordering::Acquire) {
        push_buffer_to_ring(&v.state, &v.engine, stereo, frames);
    } else {
        v.state
            .queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back(QueuedAudioBuffer {
                stereo_f32: stereo,
                frames,
                context: p_context as usize,
                end_of_stream: (flags & XAUDIO2_END_OF_STREAM) != 0,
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
    let flushed: Vec<usize> = {
        let mut guard = v.state.queue.lock().unwrap_or_else(|e| e.into_inner());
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
        buffers_queued: queue_guard.len() as u32 + in_flight,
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
    let current_ctx = KernelContext::current();
    let (ring, parent_ctx) = match current_ctx {
        Some(ctx) => (Arc::clone(ctx.audio()), Some(Arc::downgrade(&ctx))),
        None => match RingBufferAudio::new(48_000, 2, 32_768) {
            Ok(r) => (Arc::new(r), None),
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
        shutdown: AtomicBool::new(false),
        master_volume: Mutex::new(1.0),
        total_source_voices: AtomicU32::new(0),
        active_source_voices: AtomicU32::new(0),
        parent_ctx,
        voices: Mutex::new(Vec::new()),
        engine_callbacks: Mutex::new(Vec::new()),
        has_engine_callbacks: AtomicBool::new(false),
        wake_pending: Mutex::new(false),
        wake_cv: Condvar::new(),
        audio_thread: Mutex::new(None),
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread::ThreadId;

    #[repr(C)]
    struct TestVoiceCallback {
        vtbl: *const IXAudio2VoiceCallbackVtbl,
        events: Mutex<Vec<(&'static str, usize, ThreadId)>>,
        cv: Condvar,
    }

    impl TestVoiceCallback {
        fn new(vtbl: &'static IXAudio2VoiceCallbackVtbl) -> Box<Self> {
            Box::new(Self {
                vtbl,
                events: Mutex::new(Vec::new()),
                cv: Condvar::new(),
            })
        }

        fn record(&self, name: &'static str, ctx: usize) {
            let mut g = self.events.lock().unwrap();
            g.push((name, ctx, std::thread::current().id()));
            self.cv.notify_all();
        }

        fn wait_until<F: Fn(&[(&'static str, usize, ThreadId)]) -> bool>(
            &self,
            timeout: Duration,
            pred: F,
        ) -> Vec<(&'static str, usize, ThreadId)> {
            let deadline = std::time::Instant::now() + timeout;
            let mut g = self.events.lock().unwrap();
            while !pred(&g) {
                let now = std::time::Instant::now();
                if now >= deadline {
                    break;
                }
                let (ng, _) = self.cv.wait_timeout(g, deadline - now).unwrap();
                g = ng;
            }
            g.clone()
        }
    }

    nyxia_guest_fn! {
        unsafe extern "win64" fn test_on_voice_pass_start(this: *mut c_void, bytes_required: u32) {
            let cb = unsafe { &*(this as *const TestVoiceCallback) };
            cb.record("pass_start", bytes_required as usize);
        }
    }
    nyxia_guest_fn! {
        unsafe extern "win64" fn test_on_voice_pass_end(this: *mut c_void) {
            let cb = unsafe { &*(this as *const TestVoiceCallback) };
            cb.record("pass_end", 0);
        }
    }
    nyxia_guest_fn! {
        unsafe extern "win64" fn test_on_stream_end(this: *mut c_void) {
            let cb = unsafe { &*(this as *const TestVoiceCallback) };
            cb.record("stream_end", 0);
        }
    }
    nyxia_guest_fn! {
        unsafe extern "win64" fn test_on_buffer_start(this: *mut c_void, ctx: *mut c_void) {
            let cb = unsafe { &*(this as *const TestVoiceCallback) };
            cb.record("buffer_start", ctx as usize);
        }
    }
    nyxia_guest_fn! {
        unsafe extern "win64" fn test_on_buffer_end(this: *mut c_void, ctx: *mut c_void) {
            let cb = unsafe { &*(this as *const TestVoiceCallback) };
            cb.record("buffer_end", ctx as usize);
        }
    }
    nyxia_guest_fn! {
        unsafe extern "win64" fn test_on_loop_end(_this: *mut c_void, _ctx: *mut c_void) {}
    }
    nyxia_guest_fn! {
        unsafe extern "win64" fn test_on_voice_error(
            _this: *mut c_void,
            _ctx: *mut c_void,
            _err: i32,
        ) {}
    }

    static VOICE_CB_VTBL: IXAudio2VoiceCallbackVtbl = IXAudio2VoiceCallbackVtbl {
        on_voice_processing_pass_start: test_on_voice_pass_start,
        on_voice_processing_pass_end: test_on_voice_pass_end,
        on_stream_end: test_on_stream_end,
        on_buffer_start: test_on_buffer_start,
        on_buffer_end: test_on_buffer_end,
        on_loop_end: test_on_loop_end,
        on_voice_error: test_on_voice_error,
    };

    #[repr(C)]
    struct TestEngineCallback {
        vtbl: *const IXAudio2EngineCallbackVtbl,
        starts: AtomicU32,
        ends: AtomicU32,
        last_tid: Mutex<Option<ThreadId>>,
    }

    nyxia_guest_fn! {
        unsafe extern "win64" fn test_eng_pass_start(this: *mut c_void) {
            let cb = unsafe { &*(this as *const TestEngineCallback) };
            cb.starts.fetch_add(1, Ordering::AcqRel);
            *cb.last_tid.lock().unwrap() = Some(std::thread::current().id());
        }
    }
    nyxia_guest_fn! {
        unsafe extern "win64" fn test_eng_pass_end(this: *mut c_void) {
            let cb = unsafe { &*(this as *const TestEngineCallback) };
            cb.ends.fetch_add(1, Ordering::AcqRel);
        }
    }
    nyxia_guest_fn! {
        unsafe extern "win64" fn test_eng_critical_error(_this: *mut c_void, _err: i32) {}
    }

    static ENGINE_CB_VTBL: IXAudio2EngineCallbackVtbl = IXAudio2EngineCallbackVtbl {
        on_processing_pass_start: test_eng_pass_start,
        on_processing_pass_end: test_eng_pass_end,
        on_critical_error: test_eng_critical_error,
    };

    unsafe fn create_test_xa2() -> *mut c_void {
        let mut xa2_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(unsafe { win64_xaudio2_create(&mut xa2_ptr, 0, 0) }, S_OK);
        assert!(!xa2_ptr.is_null());
        xa2_ptr
    }

    fn pcm16_stereo_fmt(tag: u16) -> WaveFormatEx {
        WaveFormatEx {
            w_format_tag: tag,
            n_channels: 2,
            n_samples_per_sec: 48_000,
            n_avg_bytes_per_sec: 48_000 * 4,
            n_block_align: 4,
            w_bits_per_sample: 16,
            cb_size: 0,
        }
    }

    #[test]
    fn packed_abi_layouts_match_public_xaudio2_header() {
        assert_eq!(std::mem::size_of::<XAudio2Buffer>(), 44);
        assert_eq!(std::mem::offset_of!(XAudio2Buffer, p_context), 0x24);
        assert_eq!(std::mem::size_of::<XAudio2VoiceState>(), 20);
        assert_eq!(
            std::mem::offset_of!(XAudio2VoiceState, samples_played),
            0x0C
        );
        assert_eq!(std::mem::size_of::<XAudio2VoiceDetails>(), 16);
        assert_eq!(std::mem::size_of::<XAudio2PerformanceData>(), 64);
    }

    #[test]
    fn extensible_16bit_pcm_converts_to_stereo_f32() {
        let fmt = pcm16_stereo_fmt(WAVE_FORMAT_EXTENSIBLE);
        let samples: [i16; 4] = [16_384, -16_384, 8_192, -8_192];
        let raw: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let (stereo, frames) = convert_to_stereo_f32(&fmt, &raw).expect("extensible pcm16");
        assert_eq!(frames, 2);
        assert_eq!(stereo.len(), 4);
        assert!((stereo[0] - 0.5).abs() < 1e-4);
        assert!((stereo[1] + 0.5).abs() < 1e-4);
        assert!((stereo[2] - 0.25).abs() < 1e-4);
        assert!((stereo[3] + 0.25).abs() < 1e-4);
    }

    #[test]
    fn voice_callbacks_dispatch_non_reentrantly_for_pcm_and_zero_byte_eos() {
        let submitter_tid = std::thread::current().id();
        let xa2_ptr = unsafe { create_test_xa2() };
        let xa2 = unsafe { &*(xa2_ptr as *const XAudio2Object) };
        let vtbl = xaudio2_vtbl();

        let mut cb_box = TestVoiceCallback::new(&VOICE_CB_VTBL);
        let cb_ptr = (&mut *cb_box) as *mut TestVoiceCallback as *mut c_void;

        let fmt = pcm16_stereo_fmt(WAVE_FORMAT_PCM);
        let mut src_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (vtbl.create_source_voice)(
                    xa2_ptr,
                    &mut src_ptr,
                    &fmt,
                    0,
                    2.0,
                    cb_ptr,
                    std::ptr::null(),
                    std::ptr::null(),
                )
            },
            S_OK
        );
        let src_vtbl = source_voice_vtbl();

        let pcm_samples: [i16; 4] = [16_384, -16_384, 8_192, -8_192];
        let pcm_bytes: Vec<u8> = pcm_samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let ctx1: usize = 0x1111_2222_3333_4444;
        let ctx2: usize = 0x5555_6666_7777_8888;

        let buf1 = XAudio2Buffer {
            flags: 0,
            audio_bytes: pcm_bytes.len() as u32,
            p_audio_data: pcm_bytes.as_ptr(),
            play_begin: 0,
            play_length: 0,
            loop_begin: 0,
            loop_length: 0,
            loop_count: 0,
            p_context: ctx1 as *mut c_void,
        };
        let buf2 = XAudio2Buffer {
            flags: XAUDIO2_END_OF_STREAM,
            audio_bytes: 0,
            p_audio_data: std::ptr::null(),
            play_begin: 0,
            play_length: 0,
            loop_begin: 0,
            loop_length: 0,
            loop_count: 0,
            p_context: ctx2 as *mut c_void,
        };

        assert_eq!(
            unsafe { (src_vtbl.submit_source_buffer)(src_ptr, &buf1, std::ptr::null()) },
            S_OK
        );
        assert_eq!(
            unsafe { (src_vtbl.submit_source_buffer)(src_ptr, &buf2, std::ptr::null()) },
            S_OK
        );
        assert_eq!(unsafe { (src_vtbl.start)(src_ptr, 0, 0) }, S_OK);

        // No callback may have run synchronously on the submitter thread.
        {
            let g = cb_box.events.lock().unwrap();
            assert!(
                g.iter().all(|(_, _, tid)| *tid != submitter_tid),
                "voice callback ran re-entrantly on submitter thread"
            );
        }

        let events = cb_box.wait_until(Duration::from_secs(2), |ev| {
            ev.iter().any(|(name, _, _)| *name == "stream_end")
                && ev.iter().any(|(name, _, _)| *name == "pass_end")
        });

        let pass_start_idx = events
            .iter()
            .position(|(n, _, _)| *n == "pass_start")
            .expect("OnVoiceProcessingPassStart");
        let b1_start_idx = events
            .iter()
            .position(|(n, c, _)| *n == "buffer_start" && *c == ctx1)
            .expect("OnBufferStart(ctx1)");
        let b1_end_idx = events
            .iter()
            .position(|(n, c, _)| *n == "buffer_end" && *c == ctx1)
            .expect("OnBufferEnd(ctx1)");
        let b2_start_idx = events
            .iter()
            .position(|(n, c, _)| *n == "buffer_start" && *c == ctx2)
            .expect("OnBufferStart(ctx2)");
        let b2_end_idx = events
            .iter()
            .position(|(n, c, _)| *n == "buffer_end" && *c == ctx2)
            .expect("OnBufferEnd(ctx2)");
        let stream_end_idx = events
            .iter()
            .position(|(n, _, _)| *n == "stream_end")
            .expect("OnStreamEnd");
        let pass_end_idx = events
            .iter()
            .rposition(|(n, _, _)| *n == "pass_end")
            .expect("OnVoiceProcessingPassEnd");

        assert!(pass_start_idx < b1_start_idx);
        assert!(b1_start_idx < b1_end_idx);
        assert!(b1_end_idx < b2_start_idx);
        assert!(b2_start_idx < b2_end_idx);
        assert!(b2_end_idx < stream_end_idx);
        assert!(stream_end_idx < pass_end_idx);
        assert!(events.iter().all(|(_, _, tid)| *tid != submitter_tid));

        let mut drained = [0.0f32; 4];
        assert_eq!(xa2.engine.ring.drain_pcm_f32(&mut drained), 4);
        assert!((drained[0] - 0.5).abs() < 1e-4);

        let mut state = XAudio2VoiceState::default();
        unsafe { (src_vtbl.get_state)(src_ptr, &mut state, 0) };
        let (queued, played) = (state.buffers_queued, state.samples_played);
        assert_eq!(queued, 0);
        assert_eq!(played, 2);

        unsafe {
            (src_vtbl.base.destroy_voice)(src_ptr);
            assert_eq!((vtbl.release)(xa2_ptr), 0);
        }
    }

    #[test]
    fn engine_callbacks_register_dedup_fire_and_unregister_cleanly() {
        let submitter_tid = std::thread::current().id();
        let xa2_ptr = unsafe { create_test_xa2() };
        let vtbl = xaudio2_vtbl();

        let mut ec = Box::new(TestEngineCallback {
            vtbl: &ENGINE_CB_VTBL,
            starts: AtomicU32::new(0),
            ends: AtomicU32::new(0),
            last_tid: Mutex::new(None),
        });
        let ec_ptr = (&mut *ec) as *mut TestEngineCallback as *mut c_void;

        assert_eq!(
            unsafe { (vtbl.register_for_callbacks)(xa2_ptr, std::ptr::null_mut()) },
            E_POINTER
        );
        assert_eq!(
            unsafe { (vtbl.register_for_callbacks)(xa2_ptr, ec_ptr) },
            S_OK
        );
        // Duplicate registration must be deduplicated.
        assert_eq!(
            unsafe { (vtbl.register_for_callbacks)(xa2_ptr, ec_ptr) },
            S_OK
        );
        {
            let xa2 = unsafe { &*(xa2_ptr as *const XAudio2Object) };
            assert_eq!(xa2.engine.engine_callbacks.lock().unwrap().len(), 1);
        }

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while ec.ends.load(Ordering::Acquire) == 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(ec.starts.load(Ordering::Acquire) >= 1);
        assert!(ec.ends.load(Ordering::Acquire) >= 1);
        assert_ne!(*ec.last_tid.lock().unwrap(), Some(submitter_tid));

        unsafe { (vtbl.unregister_for_callbacks)(xa2_ptr, ec_ptr) };
        let starts_after = ec.starts.load(Ordering::Acquire);
        let ends_after = ec.ends.load(Ordering::Acquire);
        std::thread::sleep(Duration::from_millis(25));
        assert_eq!(ec.starts.load(Ordering::Acquire), starts_after);
        assert_eq!(ec.ends.load(Ordering::Acquire), ends_after);

        assert_eq!(unsafe { (vtbl.release)(xa2_ptr) }, 0);
    }

    #[test]
    fn flush_source_buffers_delivers_on_buffer_end_for_callback_voice() {
        let xa2_ptr = unsafe { create_test_xa2() };
        let vtbl = xaudio2_vtbl();
        let mut cb_box = TestVoiceCallback::new(&VOICE_CB_VTBL);
        let cb_ptr = (&mut *cb_box) as *mut TestVoiceCallback as *mut c_void;

        let fmt = pcm16_stereo_fmt(WAVE_FORMAT_PCM);
        let mut src_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (vtbl.create_source_voice)(
                    xa2_ptr,
                    &mut src_ptr,
                    &fmt,
                    0,
                    2.0,
                    cb_ptr,
                    std::ptr::null(),
                    std::ptr::null(),
                )
            },
            S_OK
        );
        let src_vtbl = source_voice_vtbl();

        let pcm_bytes = [0u8; 8];
        let ctx_a: usize = 0xAAA1;
        let ctx_b: usize = 0xBBB2;
        for ctx in [ctx_a, ctx_b] {
            let buf = XAudio2Buffer {
                flags: 0,
                audio_bytes: pcm_bytes.len() as u32,
                p_audio_data: pcm_bytes.as_ptr(),
                play_begin: 0,
                play_length: 0,
                loop_begin: 0,
                loop_length: 0,
                loop_count: 0,
                p_context: ctx as *mut c_void,
            };
            assert_eq!(
                unsafe { (src_vtbl.submit_source_buffer)(src_ptr, &buf, std::ptr::null()) },
                S_OK
            );
        }

        // Voice is NOT started; flushing must clear the queue immediately and fire OnBufferEnd asynchronously.
        assert_eq!(unsafe { (src_vtbl.flush_source_buffers)(src_ptr) }, S_OK);
        let mut state = XAudio2VoiceState::default();
        unsafe { (src_vtbl.get_state)(src_ptr, &mut state, 0) };
        let queued = state.buffers_queued;
        assert_eq!(queued, 0);

        let events = cb_box.wait_until(Duration::from_secs(2), |ev| {
            ev.iter().filter(|(n, _, _)| *n == "buffer_end").count() >= 2
        });
        let flushed_ctxs: Vec<usize> = events
            .iter()
            .filter(|(n, _, _)| *n == "buffer_end")
            .map(|(_, c, _)| *c)
            .collect();
        assert_eq!(flushed_ctxs, vec![ctx_a, ctx_b]);
        assert!(events.iter().all(|(n, _, _)| *n != "buffer_start"));

        unsafe {
            (src_vtbl.base.destroy_voice)(src_ptr);
            assert_eq!((vtbl.release)(xa2_ptr), 0);
        }
    }

    #[test]
    fn unaligned_packed_buffer_and_voice_state_round_trip() {
        let xa2_ptr = unsafe { create_test_xa2() };
        let vtbl = xaudio2_vtbl();
        let fmt = pcm16_stereo_fmt(WAVE_FORMAT_EXTENSIBLE);
        let mut src_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (vtbl.create_source_voice)(
                    xa2_ptr,
                    &mut src_ptr,
                    &fmt,
                    0,
                    2.0,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                )
            },
            S_OK
        );
        let src_vtbl = source_voice_vtbl();

        let pcm_bytes = [0u8; 8];
        let expected_ctx: usize = 0xDEAD_BEEF_CAFE_BABE;
        let buf = XAudio2Buffer {
            flags: 0,
            audio_bytes: pcm_bytes.len() as u32,
            p_audio_data: pcm_bytes.as_ptr(),
            play_begin: 0,
            play_length: 0,
            loop_begin: 0,
            loop_length: 0,
            loop_count: 0,
            p_context: expected_ctx as *mut c_void,
        };

        // Place `XAUDIO2_BUFFER` and `XAUDIO2_VOICE_STATE` at an intentionally odd (+1) byte offset.
        let mut raw_buf = [0u8; 44 + 8];
        let buf_ptr = unsafe { raw_buf.as_mut_ptr().add(1) } as *mut XAudio2Buffer;
        unsafe { std::ptr::write_unaligned(buf_ptr, buf) };
        assert_eq!(
            unsafe { std::ptr::read_unaligned(raw_buf.as_ptr().add(1 + 0x24) as *const usize) },
            expected_ctx
        );

        assert_eq!(
            unsafe { (src_vtbl.submit_source_buffer)(src_ptr, buf_ptr, std::ptr::null()) },
            S_OK
        );

        let mut raw_state = [0xAAu8; 20 + 8];
        let state_ptr = unsafe { raw_state.as_mut_ptr().add(1) } as *mut XAudio2VoiceState;
        unsafe { (src_vtbl.get_state)(src_ptr, state_ptr, 0) };
        let state = unsafe { std::ptr::read_unaligned(state_ptr) };
        let (cur_ctx, queued, played) = (
            state.p_current_buffer_context as usize,
            state.buffers_queued,
            state.samples_played,
        );
        assert_eq!(cur_ctx, expected_ctx);
        assert_eq!(queued, 1);
        assert_eq!(played, 0);
        // Bytes past the 20-byte packed struct must remain untouched.
        assert_eq!(raw_state[21], 0xAA);
        assert_eq!(raw_state[22], 0xAA);
        assert_eq!(raw_state[23], 0xAA);
        assert_eq!(raw_state[24], 0xAA);

        unsafe {
            (src_vtbl.base.destroy_voice)(src_ptr);
            assert_eq!((vtbl.release)(xa2_ptr), 0);
        }
    }

    #[test]
    fn dropping_kernel_context_without_release_stops_audio_thread() {
        let dir = std::env::temp_dir().join(format!(
            "nyxia_xa2_drop_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let vfs: Arc<dyn nyxia_vfs::TitleVfs> =
            Arc::new(nyxia_vfs::LooseDirVfs::open(&dir).unwrap());
        let ctx = KernelContext::new(
            vfs,
            nyxia_os::default_memory().into(),
            nyxia_os::default_clock().into(),
        );
        let weak_ctx = Arc::downgrade(&ctx);
        let guard = KernelContext::enter(&ctx);

        let xa2_ptr = unsafe { create_test_xa2() };
        let vtbl = xaudio2_vtbl();
        let engine = {
            let xa2 = unsafe { &*(xa2_ptr as *const XAudio2Object) };
            Arc::clone(&xa2.engine)
        };

        let mut ec = Box::new(TestEngineCallback {
            vtbl: &ENGINE_CB_VTBL,
            starts: AtomicU32::new(0),
            ends: AtomicU32::new(0),
            last_tid: Mutex::new(None),
        });
        let ec_ptr = (&mut *ec) as *mut TestEngineCallback as *mut c_void;
        assert_eq!(
            unsafe { (vtbl.register_for_callbacks)(xa2_ptr, ec_ptr) },
            S_OK
        );

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while ec.ends.load(Ordering::Acquire) == 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(ec.starts.load(Ordering::Acquire) >= 1);
        assert!(ec.ends.load(Ordering::Acquire) >= 1);

        // Drop the guard and last external `Arc<KernelContext>` without calling
        // `unload_modules`, `unload_without_detach`, or `IXAudio2::Release`.
        drop(guard);
        drop(ctx);

        let stop_deadline = std::time::Instant::now() + Duration::from_secs(2);
        while (weak_ctx.upgrade().is_some()
            || !engine.shutdown.load(Ordering::Acquire)
            || engine.audio_thread.lock().unwrap().is_some())
            && std::time::Instant::now() < stop_deadline
        {
            std::thread::sleep(Duration::from_millis(2));
        }

        assert!(
            weak_ctx.upgrade().is_none(),
            "audio thread kept KernelContext alive after last external Arc dropped"
        );
        assert!(
            engine.shutdown.load(Ordering::Acquire),
            "KernelContext::drop must trigger XAudio2 shutdown listener"
        );
        assert!(
            engine.audio_thread.lock().unwrap().is_none(),
            "KernelContext::drop must clear and join the audio thread handle"
        );

        let starts_after = ec.starts.load(Ordering::Acquire);
        let ends_after = ec.ends.load(Ordering::Acquire);
        std::thread::sleep(Duration::from_millis(25));
        assert_eq!(ec.starts.load(Ordering::Acquire), starts_after);
        assert_eq!(ec.ends.load(Ordering::Acquire), ends_after);

        // Reclaim the COM object cleanly; repeated `shutdown()` must be a safe no-op.
        assert_eq!(unsafe { (vtbl.release)(xa2_ptr) }, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn destroy_voice_prevents_further_callbacks_and_release_joins_cleanly() {
        let xa2_ptr = unsafe { create_test_xa2() };
        let vtbl = xaudio2_vtbl();
        let mut cb_box = TestVoiceCallback::new(&VOICE_CB_VTBL);
        let cb_ptr = (&mut *cb_box) as *mut TestVoiceCallback as *mut c_void;

        let fmt = pcm16_stereo_fmt(WAVE_FORMAT_PCM);
        let mut src_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (vtbl.create_source_voice)(
                    xa2_ptr,
                    &mut src_ptr,
                    &fmt,
                    0,
                    2.0,
                    cb_ptr,
                    std::ptr::null(),
                    std::ptr::null(),
                )
            },
            S_OK
        );
        let src_vtbl = source_voice_vtbl();
        assert_eq!(unsafe { (src_vtbl.start)(src_ptr, 0, 0) }, S_OK);
        let _ = cb_box.wait_until(Duration::from_secs(2), |ev| !ev.is_empty());

        unsafe { (src_vtbl.base.destroy_voice)(src_ptr) };
        let count_after_destroy = cb_box.events.lock().unwrap().len();
        std::thread::sleep(Duration::from_millis(25));
        assert_eq!(cb_box.events.lock().unwrap().len(), count_after_destroy);

        assert_eq!(unsafe { (vtbl.release)(xa2_ptr) }, 0);
    }
}
