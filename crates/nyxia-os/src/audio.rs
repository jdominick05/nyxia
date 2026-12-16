//! Clean-room bounded ring-buffer [`HostAudio`] backend.

use std::collections::VecDeque;
use std::sync::Mutex;

use crate::error::{OsError, OsResult};
use crate::stubs::HostAudio;

/// Snapshot of [`RingBufferAudio`] throughput and underrun/overrun counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AudioMetrics {
    /// Total interleaved samples passed to [`HostAudio::submit_pcm_f32`].
    pub submitted_samples: u64,
    /// Total samples dropped because the bounded ring buffer was full.
    pub dropped_samples: u64,
    /// Number of [`RingBufferAudio::drain_pcm_f32`] calls that experienced a partial or empty read.
    pub underrun_count: u64,
    /// Total missing samples zero-filled across underrun reads.
    pub underrun_samples: u64,
    /// Current number of samples buffered in the ring.
    pub buffered_samples: usize,
    /// Maximum number of samples the ring can hold.
    pub capacity_samples: usize,
}

#[derive(Debug)]
struct RingState {
    buffer: VecDeque<f32>,
    submitted_samples: u64,
    dropped_samples: u64,
    underrun_count: u64,
    underrun_samples: u64,
}

/// Thread-safe bounded PCM ring-buffer implementing [`HostAudio`].
#[derive(Debug)]
pub struct RingBufferAudio {
    sample_rate_hz: u32,
    channels: u16,
    capacity_samples: usize,
    state: Mutex<RingState>,
}

impl RingBufferAudio {
    /// Create a new [`RingBufferAudio`] with the given sample rate, channel count, and sample capacity.
    pub fn new(sample_rate_hz: u32, channels: u16, capacity_samples: usize) -> OsResult<Self> {
        if sample_rate_hz == 0 {
            return Err(OsError::InvalidArgument(
                "audio sample_rate_hz must be non-zero",
            ));
        }
        if channels == 0 {
            return Err(OsError::InvalidArgument("audio channels must be non-zero"));
        }
        if capacity_samples == 0 {
            return Err(OsError::InvalidArgument(
                "audio capacity_samples must be non-zero",
            ));
        }
        Ok(Self {
            sample_rate_hz,
            channels,
            capacity_samples,
            state: Mutex::new(RingState {
                buffer: VecDeque::with_capacity(capacity_samples),
                submitted_samples: 0,
                dropped_samples: 0,
                underrun_count: 0,
                underrun_samples: 0,
            }),
        })
    }

    /// Maximum sample capacity of the ring buffer.
    #[must_use]
    pub const fn capacity_samples(&self) -> usize {
        self.capacity_samples
    }

    /// Drain up to `out.len()` interleaved `f32` samples into `out`.
    ///
    /// Returns the number of samples actually read from the ring buffer. Any
    /// remaining tail `out[read..]` is zero-filled with silence and counted as
    /// an underrun.
    pub fn drain_pcm_f32(&self, out: &mut [f32]) -> usize {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let available = guard.buffer.len();
        let to_read = available.min(out.len());
        for slot in &mut out[..to_read] {
            *slot = guard.buffer.pop_front().unwrap_or(0.0);
        }
        if to_read < out.len() {
            let missing = out.len() - to_read;
            out[to_read..].fill(0.0);
            guard.underrun_count = guard.underrun_count.saturating_add(1);
            guard.underrun_samples = guard.underrun_samples.saturating_add(missing as u64);
        }
        to_read
    }

    /// Discard all currently buffered samples without altering cumulative metrics.
    pub fn clear(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.buffer.clear();
    }

    /// Return a consistent snapshot of [`AudioMetrics`].
    #[must_use]
    pub fn metrics(&self) -> AudioMetrics {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        AudioMetrics {
            submitted_samples: guard.submitted_samples,
            dropped_samples: guard.dropped_samples,
            underrun_count: guard.underrun_count,
            underrun_samples: guard.underrun_samples,
            buffered_samples: guard.buffer.len(),
            capacity_samples: self.capacity_samples,
        }
    }
}

impl HostAudio for RingBufferAudio {
    fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    fn channels(&self) -> u16 {
        self.channels
    }

    fn submit_pcm_f32(&self, interleaved: &[f32]) -> OsResult<usize> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.submitted_samples = guard
            .submitted_samples
            .saturating_add(interleaved.len() as u64);
        let free = self.capacity_samples.saturating_sub(guard.buffer.len());
        let accept = free.min(interleaved.len());
        guard.buffer.extend(&interleaved[..accept]);
        let dropped = interleaved.len() - accept;
        if dropped > 0 {
            guard.dropped_samples = guard.dropped_samples.saturating_add(dropped as u64);
        }
        Ok(accept)
    }
}
