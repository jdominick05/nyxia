//! Clean-room Win64 COM `XAudio2` HLE over `nyxia_os::RingBufferAudio`.
//!
//! Implemented strictly from public Microsoft XAudio2 documentation.

mod abi;
mod callbacks;
mod engine;
mod exports;
mod mixer;
mod voice;

#[cfg(test)]
mod tests;

pub use self::abi::{
    E_NOINTERFACE, IID_IXAUDIO2, IXAudio2EngineCallbackVtbl, IXAudio2MasteringVoiceVtbl,
    IXAudio2SourceVoiceVtbl, IXAudio2VoiceCallbackVtbl, IXAudio2VoiceVtbl, IXAudio2Vtbl,
    WAVE_FORMAT_EXTENSIBLE, WAVE_FORMAT_IEEE_FLOAT, WAVE_FORMAT_PCM, WaveFormatEx,
    XAUDIO2_END_OF_STREAM, XAudio2Buffer, XAudio2PerformanceData, XAudio2VoiceDetails,
    XAudio2VoiceState,
};
pub use self::exports::{register_xaudio2_exports, win64_xaudio2_create};

#[cfg(test)]
use std::collections::VecDeque;
#[cfg(test)]
use std::ffi::c_void;
#[cfg(test)]
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
#[cfg(test)]
use std::sync::{Arc, Condvar, Mutex};
#[cfg(test)]
use std::time::Duration;

#[cfg(test)]
use nyxia_os::{HostClock, RingBufferAudio};

#[cfg(test)]
use crate::gdk::{E_INVALIDARG, E_POINTER, S_OK};
#[cfg(test)]
use crate::kernel::KernelContext;

#[cfg(test)]
use self::callbacks::CallbackExecSync;
#[cfg(test)]
use self::engine::{XAudio2EngineState, XAudio2Object, xaudio2_vtbl};
#[cfg(test)]
use self::mixer::{
    VoiceBoundaryEvent, advance_voice_cursor, convert_to_stereo_f32, flush_unsubmitted_to_ring,
};
#[cfg(test)]
use self::voice::{
    QueuedAudioBuffer, SourceVoiceObject, SourceVoiceState, VoiceCursor, source_voice_vtbl,
};
