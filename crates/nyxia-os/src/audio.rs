//! Clean-room bounded ring-buffer [`HostAudio`] backend.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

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

/// Lightweight host audio playback stream draining [`RingBufferAudio`] to speakers.
///
/// On Windows, opens a `winmm` `waveOut` PCM device with a 4-buffer (~20 ms each) ring
/// and degrades gracefully to a silent drain loop when no audio hardware is present
/// (for example on headless CI runners). On non-Windows targets, drains the ring
/// silently without requiring OS audio development libraries.
#[derive(Debug)]
pub struct AudioPlaybackStream {
    stop: Arc<AtomicBool>,
    join_handle: Option<JoinHandle<()>>,
}

impl AudioPlaybackStream {
    /// Start a background playback thread draining `ring` at full volume until dropped or
    /// [`Self::stop`] is called.
    #[must_use]
    pub fn start(ring: Arc<RingBufferAudio>, muted: Arc<AtomicBool>) -> Self {
        Self::start_with_volume(ring, muted, Arc::new(AtomicU32::new(1.0f32.to_bits())))
    }

    /// Start a background playback thread draining `ring` with a shared atomic master gain
    /// (`f32::to_bits()` in `0.0..=1.0`) until dropped or [`Self::stop`] is called.
    #[must_use]
    pub fn start_with_volume(
        ring: Arc<RingBufferAudio>,
        muted: Arc<AtomicBool>,
        volume_bits: Arc<AtomicU32>,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let handle = thread::Builder::new()
            .name("nyxia-audio-out".to_string())
            .spawn(move || {
                playback_thread_main(&ring, &muted, &volume_bits, &stop_bg);
            })
            .ok();
        Self {
            stop,
            join_handle: handle,
        }
    }

    /// Signal the playback thread to stop without blocking.
    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
    }

    /// Signal the playback thread to stop and join it.
    pub fn stop(&mut self) {
        self.request_stop();
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for AudioPlaybackStream {
    fn drop(&mut self) {
        self.stop();
    }
}

fn decode_volume_gain(bits: u32) -> f32 {
    let raw = f32::from_bits(bits);
    if raw.is_finite() {
        raw.clamp(0.0, 1.0)
    } else {
        1.0
    }
}

fn fill_i16_from_ring(
    ring: &RingBufferAudio,
    muted: &AtomicBool,
    volume_bits: &AtomicU32,
    scratch: &mut [f32],
    out: &mut [i16],
) {
    debug_assert_eq!(scratch.len(), out.len());
    let read = ring.drain_pcm_f32(scratch);
    if muted.load(Ordering::Acquire) || read == 0 {
        out.fill(0);
        return;
    }
    let gain = decode_volume_gain(volume_bits.load(Ordering::Acquire));
    if gain == 0.0 {
        out.fill(0);
        return;
    }
    for (dst, &src) in out.iter_mut().zip(scratch.iter()) {
        let clamped = (src * gain).clamp(-1.0, 1.0);
        *dst = (clamped * 32767.0).round() as i16;
    }
}

fn silent_drain_loop(ring: &RingBufferAudio, stop: &AtomicBool, samples_per_buf: usize) {
    let mut scratch = vec![0.0f32; samples_per_buf];
    while !stop.load(Ordering::Acquire) {
        let _ = ring.drain_pcm_f32(&mut scratch);
        thread::sleep(Duration::from_millis(20));
    }
}

#[cfg(windows)]
fn playback_thread_main(
    ring: &RingBufferAudio,
    muted: &AtomicBool,
    volume_bits: &AtomicU32,
    stop: &AtomicBool,
) {
    use windows_sys::Win32::Media::Audio::{
        CALLBACK_NULL, HWAVEOUT, WAVE_FORMAT_PCM, WAVE_MAPPER, WAVEFORMATEX, WAVEHDR, WHDR_DONE,
        waveOutClose, waveOutOpen, waveOutPrepareHeader, waveOutReset, waveOutUnprepareHeader,
        waveOutWrite,
    };

    const MMSYSERR_NOERROR: u32 = 0;
    const NUM_BUFFERS: usize = 4;

    let sample_rate = ring.sample_rate_hz();
    let channels = ring.channels();
    if sample_rate == 0 || channels == 0 {
        return;
    }

    let frames_per_buf = (sample_rate / 50).max(64) as usize;
    let samples_per_buf = frames_per_buf * (channels as usize);
    let bytes_per_buf = (samples_per_buf * std::mem::size_of::<i16>()) as u32;

    let block_align = channels.saturating_mul(2);
    let wfx = WAVEFORMATEX {
        wFormatTag: WAVE_FORMAT_PCM as u16,
        nChannels: channels,
        nSamplesPerSec: sample_rate,
        nAvgBytesPerSec: sample_rate.saturating_mul(u32::from(block_align)),
        nBlockAlign: block_align,
        wBitsPerSample: 16,
        cbSize: 0,
    };

    let mut hwo: HWAVEOUT = std::ptr::null_mut();
    // SAFETY: `hwo` and `wfx` are valid stack locals for the duration of `waveOutOpen`.
    let open_res = unsafe { waveOutOpen(&mut hwo, WAVE_MAPPER, &wfx, 0, 0, CALLBACK_NULL) };
    if open_res != MMSYSERR_NOERROR || hwo.is_null() {
        // Headless CI or systems without an audio output device degrade to silent drain.
        silent_drain_loop(ring, stop, samples_per_buf);
        return;
    }

    let mut pcm_bufs: Vec<Box<[i16]>> = (0..NUM_BUFFERS)
        .map(|_| vec![0i16; samples_per_buf].into_boxed_slice())
        .collect();
    let mut hdrs: Vec<WAVEHDR> = pcm_bufs
        .iter_mut()
        .map(|buf| WAVEHDR {
            lpData: buf.as_mut_ptr().cast(),
            dwBufferLength: bytes_per_buf,
            dwBytesRecorded: 0,
            dwUser: 0,
            dwFlags: 0,
            dwLoops: 0,
            lpNext: std::ptr::null_mut(),
            reserved: 0,
        })
        .collect();

    let hdr_size = std::mem::size_of::<WAVEHDR>() as u32;
    let mut prepared = [false; NUM_BUFFERS];
    let mut in_queue = [false; NUM_BUFFERS];
    let mut scratch = vec![0.0f32; samples_per_buf];
    let mut any_primed = false;

    for i in 0..NUM_BUFFERS {
        // SAFETY: `hdrs[i]` points to `pcm_bufs[i]` which stays pinned on the heap for the loop.
        let prep_res = unsafe { waveOutPrepareHeader(hwo, &mut hdrs[i], hdr_size) };
        if prep_res == MMSYSERR_NOERROR {
            prepared[i] = true;
            fill_i16_from_ring(ring, muted, volume_bits, &mut scratch, &mut pcm_bufs[i]);
            // SAFETY: Header is prepared and buffer remains valid until `waveOutUnprepareHeader`.
            if unsafe { waveOutWrite(hwo, &mut hdrs[i], hdr_size) } == MMSYSERR_NOERROR {
                in_queue[i] = true;
                any_primed = true;
            }
        }
    }

    if !any_primed {
        // SAFETY: No buffers are queued; unprepare any prepared headers and close device.
        unsafe {
            for i in 0..NUM_BUFFERS {
                if prepared[i] {
                    let _ = waveOutUnprepareHeader(hwo, &mut hdrs[i], hdr_size);
                }
            }
            let _ = waveOutClose(hwo);
        }
        silent_drain_loop(ring, stop, samples_per_buf);
        return;
    }

    while !stop.load(Ordering::Acquire) {
        let mut any_submitted = false;
        for i in 0..NUM_BUFFERS {
            let ready = !in_queue[i] || (hdrs[i].dwFlags & WHDR_DONE) != 0;
            if prepared[i] && ready {
                fill_i16_from_ring(ring, muted, volume_bits, &mut scratch, &mut pcm_bufs[i]);
                // SAFETY: Header was returned (`WHDR_DONE`) or never queued and remains prepared.
                if unsafe { waveOutWrite(hwo, &mut hdrs[i], hdr_size) } == MMSYSERR_NOERROR {
                    in_queue[i] = true;
                    any_submitted = true;
                } else {
                    in_queue[i] = false;
                }
            }
        }
        if !any_submitted {
            thread::sleep(Duration::from_millis(5));
        }
    }

    // SAFETY: `hwo` is valid; reset marks queued headers `WHDR_DONE` before unpreparing.
    unsafe {
        if waveOutReset(hwo) != MMSYSERR_NOERROR {
            for _ in 0..40 {
                let all_done =
                    (0..NUM_BUFFERS).all(|i| !in_queue[i] || (hdrs[i].dwFlags & WHDR_DONE) != 0);
                if all_done {
                    break;
                }
                thread::sleep(Duration::from_millis(5));
            }
        }
        for i in 0..NUM_BUFFERS {
            if prepared[i] && (!in_queue[i] || (hdrs[i].dwFlags & WHDR_DONE) != 0) {
                let _ = waveOutUnprepareHeader(hwo, &mut hdrs[i], hdr_size);
            }
        }
        let _ = waveOutClose(hwo);
    }
}

#[cfg(not(windows))]
fn playback_thread_main(
    ring: &RingBufferAudio,
    _muted: &AtomicBool,
    _volume_bits: &AtomicU32,
    stop: &AtomicBool,
) {
    let frames_per_buf = (ring.sample_rate_hz() / 50).max(64) as usize;
    let samples_per_buf = frames_per_buf * (ring.channels().max(1) as usize);
    silent_drain_loop(ring, stop, samples_per_buf);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_playback_stream_starts_and_stops_cleanly() {
        let ring = Arc::new(RingBufferAudio::new(48_000, 2, 8192).expect("valid ring"));
        let muted = Arc::new(AtomicBool::new(true));
        let samples = vec![0.25f32; 960];
        let _ = ring.submit_pcm_f32(&samples);

        let mut stream = AudioPlaybackStream::start(Arc::clone(&ring), Arc::clone(&muted));
        thread::sleep(Duration::from_millis(40));
        muted.store(false, Ordering::Release);
        let _ = ring.submit_pcm_f32(&samples);
        thread::sleep(Duration::from_millis(40));
        stream.stop();
        // Calling stop twice or dropping after stop must be idempotent.
        stream.stop();
    }

    #[test]
    fn fill_i16_respects_volume_gain_and_mute() {
        let ring = RingBufferAudio::new(48_000, 2, 16).expect("valid ring");
        let muted = AtomicBool::new(false);
        let volume = AtomicU32::new(1.0f32.to_bits());
        let mut scratch = [0.0f32; 4];
        let mut out = [0i16; 4];

        // Full volume
        let _ = ring.submit_pcm_f32(&[0.5, -0.5, 1.0, -1.0]);
        fill_i16_from_ring(&ring, &muted, &volume, &mut scratch, &mut out);
        assert_eq!(out, [16384, -16384, 32767, -32767]);

        // Half volume
        volume.store(0.5f32.to_bits(), Ordering::Release);
        let _ = ring.submit_pcm_f32(&[0.5, -0.5, 1.0, -1.0]);
        fill_i16_from_ring(&ring, &muted, &volume, &mut scratch, &mut out);
        assert_eq!(out, [8192, -8192, 16384, -16384]);

        // Zero volume silences output
        volume.store(0.0f32.to_bits(), Ordering::Release);
        let _ = ring.submit_pcm_f32(&[0.5, -0.5, 1.0, -1.0]);
        fill_i16_from_ring(&ring, &muted, &volume, &mut scratch, &mut out);
        assert_eq!(out, [0, 0, 0, 0]);

        // Mute overrides non-zero gain
        volume.store(1.0f32.to_bits(), Ordering::Release);
        muted.store(true, Ordering::Release);
        let _ = ring.submit_pcm_f32(&[0.5, -0.5, 1.0, -1.0]);
        fill_i16_from_ring(&ring, &muted, &volume, &mut scratch, &mut out);
        assert_eq!(out, [0, 0, 0, 0]);

        // Out-of-range and NaN gains normalize safely
        assert_eq!(decode_volume_gain((-0.5f32).to_bits()), 0.0);
        assert_eq!(decode_volume_gain(2.5f32.to_bits()), 1.0);
        assert_eq!(decode_volume_gain(f32::NAN.to_bits()), 1.0);
        assert_eq!(decode_volume_gain(f32::INFINITY.to_bits()), 1.0);
    }

    #[test]
    fn audio_playback_stream_with_volume_starts_and_stops() {
        let ring = Arc::new(RingBufferAudio::new(48_000, 2, 4096).expect("valid ring"));
        let muted = Arc::new(AtomicBool::new(false));
        let volume = Arc::new(AtomicU32::new(0.4f32.to_bits()));
        let _ = ring.submit_pcm_f32(&[0.25f32; 256]);
        let mut stream = AudioPlaybackStream::start_with_volume(ring, muted, volume);
        thread::sleep(Duration::from_millis(25));
        stream.stop();
    }
}
