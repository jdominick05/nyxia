//! Neutral trait seams for Slice 2+ audio and input backends (and re-exports for [`HostThread`]).

use crate::error::OsResult;
pub use crate::thread::HostThread;

/// Neutral thread scheduling priority hint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ThreadPriority {
    /// Background / low priority.
    Low,
    /// Standard scheduling priority.
    #[default]
    Normal,
    /// Elevated scheduling priority.
    High,
    /// Time-critical audio/render thread priority.
    TimeCritical,
}

/// Neutral host audio output seam (Slice 2+).
pub trait HostAudio: Send + Sync {
    /// Output sample rate in Hz (e.g. `48000`).
    fn sample_rate_hz(&self) -> u32;

    /// Number of interleaved output channels (e.g. `2` or `6`).
    fn channels(&self) -> u16;

    /// Queue interleaved `f32` PCM samples for playback.
    fn submit_pcm_f32(&self, interleaved: &[f32]) -> OsResult<usize>;
}

/// Neutral controller/keyboard input event (Slice 2+).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InputEvent {
    /// Button pressed/released bitmask update for controller slot `pad`.
    GamepadButtons {
        /// Controller slot index.
        pad: u8,
        /// Platform-neutral button mask.
        buttons: u32,
    },
    /// Key state transition.
    Key {
        /// Virtual scan code.
        scancode: u32,
        /// `true` on press, `false` on release.
        pressed: bool,
    },
}

/// Neutral host input polling seam (Slice 2+).
pub trait HostInput: Send + Sync {
    /// Drain pending input events into `out`, returning event count.
    fn poll_events(&self, out: &mut Vec<InputEvent>) -> OsResult<usize>;
}
