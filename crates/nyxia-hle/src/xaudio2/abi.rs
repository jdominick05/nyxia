//! XAudio2 Win64 COM IIDs, constants, packed ABI structures, and vtable layouts.

use std::ffi::c_void;

/// `E_NOINTERFACE` (`0x80004002`).
pub const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
/// Canonical `IID_IXAudio2` (`{2B02E3CF-2E0B-4ec3-BE45-1B2A3FE7210D}`, XAudio 2.9 `XAudio2.h`).
pub const IID_IXAUDIO2: [u8; 16] = [
    0xCF, 0xE3, 0x02, 0x2B, 0x0B, 0x2E, 0xC3, 0x4E, 0xBE, 0x45, 0x1B, 0x2A, 0x3F, 0xE7, 0x21, 0x0D,
];
/// `WAVE_FORMAT_PCM` (`1`).
pub const WAVE_FORMAT_PCM: u16 = 1;
/// `WAVE_FORMAT_IEEE_FLOAT` (`3`).
pub const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
/// `WAVE_FORMAT_EXTENSIBLE` (`0xFFFE`).
pub const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
/// `XAUDIO2_END_OF_STREAM` (`0x0040`).
pub const XAUDIO2_END_OF_STREAM: u32 = 0x0040;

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
