//! XAudio2 PCM/float conversion, playback cursor pacing, and async audio processing thread.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Weak};
use std::time::Duration;

use nyxia_os::HostAudio;

use crate::gdk::E_INVALIDARG;
use crate::kernel::KernelContext;
use crate::tls::GuestStaticTlsGuard;

use super::abi::{WAVE_FORMAT_EXTENSIBLE, WAVE_FORMAT_IEEE_FLOAT, WAVE_FORMAT_PCM, WaveFormatEx};
use super::callbacks::{
    EngineCallbackEntry, invoke_engine_pass_end, invoke_engine_pass_start, invoke_voice_buffer_end,
    invoke_voice_buffer_start, invoke_voice_pass_end, invoke_voice_pass_start,
    invoke_voice_stream_end,
};
use super::engine::XAudio2EngineState;
use super::voice::SourceVoiceState;

const AUDIO_QUANTUM: Duration = Duration::from_millis(5);

pub(super) fn convert_to_stereo_f32(
    format: &WaveFormatEx,
    raw: &[u8],
) -> Result<(Vec<f32>, u64), i32> {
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

pub(super) fn submit_buffer_audio_to_ring(
    state: &SourceVoiceState,
    engine: &XAudio2EngineState,
    stereo: &mut Vec<f32>,
) {
    if !stereo.is_empty() {
        let v_vol = *state.volume.lock().unwrap_or_else(|e| e.into_inner());
        let m_vol = *engine
            .master_volume
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let gain = v_vol * m_vol;
        if (gain - 1.0).abs() > f32::EPSILON {
            for s in stereo.iter_mut() {
                *s *= gain;
            }
        }
        let _ = engine.ring.submit_pcm_f32(stereo);
        stereo.clear();
    }
}

/// Immediately submit any unsubmitted queued buffers to the output ring so audio
/// never underruns while `samples_played` and buffer callbacks pace in real time.
pub(super) fn flush_unsubmitted_to_ring(engine: &XAudio2EngineState, voice: &SourceVoiceState) {
    let mut to_submit = Vec::new();
    {
        let mut queue = voice.queue.lock().unwrap_or_else(|e| e.into_inner());
        for buf in queue.iter_mut() {
            if !buf.submitted_to_ring {
                buf.submitted_to_ring = true;
                to_submit.push(std::mem::take(&mut buf.stereo_f32));
            }
        }
    }
    for mut stereo in to_submit {
        submit_buffer_audio_to_ring(voice, engine, &mut stereo);
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum VoiceBoundaryEvent {
    BufferStart(usize),
    BufferEnd(usize),
    StreamEnd,
}

/// Advance a voice's monotonic playback cursor by elapsed `HostClock` time,
/// updating `samples_played` smoothly and returning boundary events to deliver
/// outside all locks.
pub(super) fn advance_voice_cursor(
    voice: &SourceVoiceState,
    now_ns: u64,
    emit_callbacks: bool,
) -> (Vec<VoiceBoundaryEvent>, u64) {
    let freq_ratio = (*voice.freq_ratio.lock().unwrap_or_else(|e| e.into_inner())).max(0.0);
    let sample_rate = voice.sample_rate.max(1);
    let mut events = Vec::new();
    let mut queue = voice.queue.lock().unwrap_or_else(|e| e.into_inner());
    let mut cursor = voice.cursor.lock().unwrap_or_else(|e| e.into_inner());

    let prev_ns = cursor.last_tick_ns.unwrap_or(now_ns);
    cursor.last_tick_ns = Some(now_ns);
    let elapsed_ns = now_ns.saturating_sub(prev_ns);

    let frames_f = (elapsed_ns as f64) * 1e-9 * f64::from(sample_rate) * f64::from(freq_ratio)
        + cursor.frac_samples;
    let whole_frames = if frames_f.is_finite() && frames_f > 0.0 {
        frames_f.floor() as u64
    } else {
        0
    };
    cursor.frac_samples = if frames_f.is_finite() && frames_f > 0.0 {
        (frames_f - (whole_frames as f64)).max(0.0)
    } else {
        0.0
    };

    let mut remaining_budget = whole_frames;
    let mut total_played_delta = 0u64;

    while let Some(front) = queue.front() {
        let front_frames = front.frames;
        let front_ctx = front.context;
        let front_eos = front.end_of_stream;

        if !cursor.front_started {
            cursor.front_started = true;
            voice
                .current_buffer_context
                .store(front_ctx, Ordering::Release);
            voice.in_flight_buffers.store(1, Ordering::Release);
            if emit_callbacks {
                events.push(VoiceBoundaryEvent::BufferStart(front_ctx));
            }
        }

        let buf_rem = front_frames.saturating_sub(cursor.current_offset);
        if front_frames == 0 || remaining_budget >= buf_rem {
            // Cursor crosses the end of the front buffer.
            remaining_budget = remaining_budget.saturating_sub(buf_rem);
            total_played_delta = total_played_delta.saturating_add(buf_rem);
            let _ = queue.pop_front();
            cursor.current_offset = 0;
            cursor.front_started = false;
            cursor.next_due_ns = None;
            voice.in_flight_buffers.store(0, Ordering::Release);
            voice.current_buffer_context.store(0, Ordering::Release);
            if emit_callbacks {
                events.push(VoiceBoundaryEvent::BufferEnd(front_ctx));
                if front_eos {
                    events.push(VoiceBoundaryEvent::StreamEnd);
                }
            }
        } else {
            // Still inside the front buffer; advance smoothly and compute next due timestamp.
            cursor.current_offset = cursor.current_offset.saturating_add(remaining_budget);
            total_played_delta = total_played_delta.saturating_add(remaining_budget);
            let frames_left = front_frames.saturating_sub(cursor.current_offset);
            let rate = f64::from(sample_rate) * f64::from(freq_ratio);
            cursor.next_due_ns = if rate > 0.0 {
                let due_ns = ((frames_left as f64) / rate) * 1e9;
                Some(now_ns.saturating_add(due_ns.ceil() as u64))
            } else {
                None
            };
            break;
        }
    }

    if queue.is_empty() {
        cursor.next_due_ns = None;
        cursor.current_offset = 0;
        cursor.front_started = false;
        cursor.last_tick_ns = None;
        cursor.frac_samples = 0.0;
        voice.in_flight_buffers.store(0, Ordering::Release);
        voice.current_buffer_context.store(0, Ordering::Release);
    }

    if total_played_delta > 0 {
        voice
            .samples_played
            .fetch_add(total_played_delta, Ordering::AcqRel);
    }

    (events, total_played_delta)
}

pub(super) fn voice_uses_async_thread(
    state: &SourceVoiceState,
    engine: &XAudio2EngineState,
) -> bool {
    state.p_callback.is_some() || engine.has_engine_callbacks.load(Ordering::Acquire)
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
        voice
            .cursor
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_tick_ns = None;
        return;
    }

    // Submit newly queued audio immediately so the host playback ring never underruns.
    flush_unsubmitted_to_ring(engine, voice);

    let now_ns = engine.clock.now_nanos();
    if let Some(cb) = voice.p_callback {
        invoke_voice_pass_start(cb, 0);
        let (events, _) = advance_voice_cursor(voice, now_ns, true);
        for ev in events {
            if voice.callback_exec.is_stopped() || engine.shutdown.load(Ordering::Acquire) {
                return;
            }
            match ev {
                VoiceBoundaryEvent::BufferStart(ctx) => invoke_voice_buffer_start(cb, ctx),
                VoiceBoundaryEvent::BufferEnd(ctx) => invoke_voice_buffer_end(cb, ctx),
                VoiceBoundaryEvent::StreamEnd => invoke_voice_stream_end(cb),
            }
        }
        if !voice.callback_exec.is_stopped() && !engine.shutdown.load(Ordering::Acquire) {
            invoke_voice_pass_end(cb);
        }
    } else {
        let _ = advance_voice_cursor(voice, now_ns, false);
    }
}

pub(super) fn audio_thread_loop(
    engine: Arc<XAudio2EngineState>,
    parent_ctx: Option<Weak<KernelContext>>,
) {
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
