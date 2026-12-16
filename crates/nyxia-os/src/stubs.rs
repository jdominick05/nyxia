//! Neutral trait seams for Slice 2+ threading, audio, and input backends.

use crate::error::OsResult;

/// Neutral thread scheduling priority hint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ThreadPriority {
    /// Background / low priority.
    Low,
    /// Standard scheduling priority.
    Normal,
    /// Elevated scheduling priority.
    High,
    /// Time-critical audio/render thread priority.
    TimeCritical,
}

/// Neutral host thread management seam (Slice 2+).
pub trait HostThread: Send + Sync {
    /// Set a human-readable debug name for the calling thread.
    fn set_current_name(&self, name: &str) -> OsResult<()>;

    /// Apply a scheduling priority hint to the calling thread.
    fn set_current_priority(&self, priority: ThreadPriority) -> OsResult<()>;

    /// Logical hardware concurrency count.
    fn hardware_concurrency(&self) -> usize;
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
