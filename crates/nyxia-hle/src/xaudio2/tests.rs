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
        ev.iter()
            .position(|(name, _, _)| *name == "stream_end")
            .is_some_and(|se_idx| {
                ev[se_idx + 1..]
                    .iter()
                    .any(|(name, _, _)| *name == "pass_end")
            })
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
    let vfs: Arc<dyn nyxia_vfs::TitleVfs> = Arc::new(nyxia_vfs::LooseDirVfs::open(&dir).unwrap());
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

#[test]
fn fake_clock_paces_samples_played_and_boundary_callbacks() {
    struct FakeClock(AtomicU64);
    impl HostClock for FakeClock {
        fn now_ticks(&self) -> u64 {
            self.0.load(Ordering::Acquire)
        }
        fn frequency_hz(&self) -> u64 {
            1_000_000_000
        }
        fn sleep(&self, d: Duration) {
            self.0.fetch_add(d.as_nanos() as u64, Ordering::AcqRel);
        }
    }

    let clock = Arc::new(FakeClock(AtomicU64::new(1_000_000_000)));
    let ring = Arc::new(RingBufferAudio::new(48_000, 2, 16_384).unwrap());
    let voice = SourceVoiceState {
        volume: Mutex::new(1.0),
        freq_ratio: Mutex::new(1.0),
        sample_rate: 48_000,
        started: AtomicBool::new(true),
        samples_played: AtomicU64::new(0),
        p_callback: Some(0xDEAD),
        queue: Mutex::new(VecDeque::from([
            QueuedAudioBuffer {
                stereo_f32: vec![0.25; 480 * 2],
                frames: 480, // 10 ms at 48 kHz
                context: 0x11,
                end_of_stream: false,
                submitted_to_ring: false,
            },
            QueuedAudioBuffer {
                stereo_f32: vec![0.5; 240 * 2],
                frames: 240, // 5 ms at 48 kHz
                context: 0x22,
                end_of_stream: true,
                submitted_to_ring: false,
            },
        ])),
        cursor: Mutex::new(VoiceCursor::default()),
        flushed_contexts: Mutex::new(VecDeque::new()),
        current_buffer_context: AtomicUsize::new(0),
        in_flight_buffers: AtomicU32::new(0),
        callback_exec: CallbackExecSync::new(),
    };
    let engine = XAudio2EngineState {
        ring: Arc::clone(&ring),
        clock: Arc::clone(&clock) as Arc<dyn HostClock>,
        running: AtomicBool::new(true),
        shutdown: AtomicBool::new(false),
        master_volume: Mutex::new(1.0),
        total_source_voices: AtomicU32::new(1),
        active_source_voices: AtomicU32::new(1),
        parent_ctx: None,
        voices: Mutex::new(Vec::new()),
        engine_callbacks: Mutex::new(Vec::new()),
        has_engine_callbacks: AtomicBool::new(false),
        wake_pending: Mutex::new(false),
        wake_cv: Condvar::new(),
        audio_thread: Mutex::new(None),
    };

    // Output ring submission happens immediately even before cursor advances.
    flush_unsubmitted_to_ring(&engine, &voice);
    assert_eq!(ring.metrics().buffered_samples, (480 + 240) * 2);

    // t = 0 ms: Buffer 1 starts, 0 samples played.
    let (ev0, d0) = advance_voice_cursor(&voice, clock.now_nanos(), true);
    assert_eq!(ev0, vec![VoiceBoundaryEvent::BufferStart(0x11)]);
    assert_eq!(d0, 0);
    assert_eq!(voice.samples_played.load(Ordering::Acquire), 0);
    assert_eq!(voice.queue.lock().unwrap().len(), 2);

    // t = +5 ms: 240 frames played, still inside Buffer 1 (no BufferEnd yet).
    clock.0.fetch_add(5_000_000, Ordering::AcqRel);
    let (ev1, d1) = advance_voice_cursor(&voice, clock.now_nanos(), true);
    assert!(ev1.is_empty());
    assert_eq!(d1, 240);
    assert_eq!(voice.samples_played.load(Ordering::Acquire), 240);
    assert_eq!(voice.queue.lock().unwrap().len(), 2);

    // Switch freq_ratio to 2.0 and advance +2.5 ms (= 240 frames at 2x speed):
    // finishes Buffer 1, starts Buffer 2.
    *voice.freq_ratio.lock().unwrap() = 2.0;
    clock.0.fetch_add(2_500_000, Ordering::AcqRel);
    let (ev2, d2) = advance_voice_cursor(&voice, clock.now_nanos(), true);
    assert_eq!(
        ev2,
        vec![
            VoiceBoundaryEvent::BufferEnd(0x11),
            VoiceBoundaryEvent::BufferStart(0x22),
        ]
    );
    assert_eq!(d2, 240);
    assert_eq!(voice.samples_played.load(Ordering::Acquire), 480);
    assert_eq!(voice.queue.lock().unwrap().len(), 1);

    // Stop pauses cursor anchor so elapsed time while stopped is ignored.
    voice.cursor.lock().unwrap().last_tick_ns = None;
    clock.0.fetch_add(100_000_000, Ordering::AcqRel);
    let (ev3, d3) = advance_voice_cursor(&voice, clock.now_nanos(), true);
    assert!(ev3.is_empty());
    assert_eq!(d3, 0);
    assert_eq!(voice.samples_played.load(Ordering::Acquire), 480);

    // Advance +2.5 ms at 2x speed (= 240 frames): finishes Buffer 2 + emits StreamEnd.
    clock.0.fetch_add(2_500_000, Ordering::AcqRel);
    let (ev4, d4) = advance_voice_cursor(&voice, clock.now_nanos(), true);
    assert_eq!(
        ev4,
        vec![
            VoiceBoundaryEvent::BufferEnd(0x22),
            VoiceBoundaryEvent::StreamEnd,
        ]
    );
    assert_eq!(d4, 240);
    assert_eq!(voice.samples_played.load(Ordering::Acquire), 720);
    assert_eq!(voice.queue.lock().unwrap().len(), 0);
    assert_eq!(voice.in_flight_buffers.load(Ordering::Acquire), 0);
}

#[test]
fn no_callback_voice_uses_paced_cursor_instead_of_instant_drain() {
    let xa2_ptr = unsafe { create_test_xa2() };
    let vtbl = xaudio2_vtbl();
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
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
            )
        },
        S_OK
    );
    let src_vtbl = source_voice_vtbl();
    assert_eq!(unsafe { (src_vtbl.start)(src_ptr, 0, 0) }, S_OK);

    // Submit 48,000 frames (1 full second at 48 kHz).
    let pcm = vec![0u8; 48_000 * 4];
    let buf = XAudio2Buffer {
        flags: 0,
        audio_bytes: pcm.len() as u32,
        p_audio_data: pcm.as_ptr(),
        play_begin: 0,
        play_length: 0,
        loop_begin: 0,
        loop_length: 0,
        loop_count: 0,
        p_context: 0x1234 as *mut c_void,
    };
    assert_eq!(
        unsafe { (src_vtbl.submit_source_buffer)(src_ptr, &buf, std::ptr::null()) },
        S_OK
    );
    let mut state = XAudio2VoiceState::default();
    unsafe { (src_vtbl.get_state)(src_ptr, &mut state, 0) };
    let (queued, played) = (state.buffers_queued, state.samples_played);
    assert_eq!(
        queued, 1,
        "1-second buffer must remain queued right after submit"
    );
    assert!(
        played < 48_000,
        "no-callback samples_played must pace in real time, got {played}"
    );

    unsafe {
        (src_vtbl.base.destroy_voice)(src_ptr);
        assert_eq!((vtbl.release)(xa2_ptr), 0);
    }
}

#[test]
fn idle_time_after_start_is_not_credited_to_later_submitted_buffer() {
    struct FakeClock(AtomicU64);
    impl HostClock for FakeClock {
        fn now_ticks(&self) -> u64 {
            self.0.load(Ordering::Acquire)
        }
        fn frequency_hz(&self) -> u64 {
            1_000_000_000
        }
        fn sleep(&self, d: Duration) {
            self.0.fetch_add(d.as_nanos() as u64, Ordering::AcqRel);
        }
    }

    let clock = Arc::new(FakeClock(AtomicU64::new(1_000_000_000)));
    let ring = Arc::new(RingBufferAudio::new(48_000, 2, 16_384).unwrap());
    let engine = Arc::new(XAudio2EngineState {
        ring,
        clock: Arc::clone(&clock) as Arc<dyn HostClock>,
        running: AtomicBool::new(true),
        shutdown: AtomicBool::new(false),
        master_volume: Mutex::new(1.0),
        total_source_voices: AtomicU32::new(1),
        active_source_voices: AtomicU32::new(0),
        parent_ctx: None,
        voices: Mutex::new(Vec::new()),
        engine_callbacks: Mutex::new(Vec::new()),
        has_engine_callbacks: AtomicBool::new(false),
        wake_pending: Mutex::new(false),
        wake_cv: Condvar::new(),
        audio_thread: Mutex::new(None),
    });
    let voice_state = Arc::new(SourceVoiceState {
        volume: Mutex::new(1.0),
        freq_ratio: Mutex::new(1.0),
        sample_rate: 48_000,
        started: AtomicBool::new(false),
        samples_played: AtomicU64::new(0),
        p_callback: None,
        queue: Mutex::new(VecDeque::new()),
        cursor: Mutex::new(VoiceCursor::default()),
        flushed_contexts: Mutex::new(VecDeque::new()),
        current_buffer_context: AtomicUsize::new(0),
        in_flight_buffers: AtomicU32::new(0),
        callback_exec: CallbackExecSync::new(),
    });
    let voice_obj = Box::new(SourceVoiceObject {
        lp_vtbl: source_voice_vtbl(),
        details: XAudio2VoiceDetails {
            creation_flags: 0,
            active_flags: 0,
            input_channels: 2,
            input_sample_rate: 48_000,
        },
        format: pcm16_stereo_fmt(WAVE_FORMAT_PCM),
        state: Arc::clone(&voice_state),
        engine: Arc::clone(&engine),
    });
    let voice_ptr = Box::into_raw(voice_obj) as *mut c_void;
    let src_vtbl = source_voice_vtbl();

    // Start voice while queue is empty, then stay idle for 500 ms.
    assert_eq!(unsafe { (src_vtbl.start)(voice_ptr, 0, 0) }, S_OK);
    clock.0.fetch_add(500_000_000, Ordering::AcqRel);
    let _ = advance_voice_cursor(&voice_state, clock.now_nanos(), false);
    assert!(voice_state.cursor.lock().unwrap().last_tick_ns.is_none());

    // Submit a 10 ms (480 frame @ 48 kHz) buffer: idle 500 ms MUST NOT consume it.
    let pcm = vec![0u8; 480 * 4];
    let buf = XAudio2Buffer {
        flags: 0,
        audio_bytes: pcm.len() as u32,
        p_audio_data: pcm.as_ptr(),
        play_begin: 0,
        play_length: 0,
        loop_begin: 0,
        loop_length: 0,
        loop_count: 0,
        p_context: 0x55 as *mut c_void,
    };
    assert_eq!(
        unsafe { (src_vtbl.submit_source_buffer)(voice_ptr, &buf, std::ptr::null()) },
        S_OK
    );
    let mut st = XAudio2VoiceState::default();
    unsafe { (src_vtbl.get_state)(voice_ptr, &mut st, 0) };
    let (queued0, played0) = (st.buffers_queued, st.samples_played);
    assert_eq!(queued0, 1);
    assert_eq!(played0, 0);

    // Advance +5 ms -> half played (240 frames), still queued.
    clock.0.fetch_add(5_000_000, Ordering::AcqRel);
    unsafe { (src_vtbl.get_state)(voice_ptr, &mut st, 0) };
    let (queued1, played1) = (st.buffers_queued, st.samples_played);
    assert_eq!(queued1, 1);
    assert_eq!(played1, 240);

    // Advance another +5 ms -> all 480 frames played and dequeued.
    clock.0.fetch_add(5_000_000, Ordering::AcqRel);
    unsafe { (src_vtbl.get_state)(voice_ptr, &mut st, 0) };
    let (queued2, played2) = (st.buffers_queued, st.samples_played);
    assert_eq!(queued2, 0);
    assert_eq!(played2, 480);

    // Now repeat on an async/callback path: stay idle 500 ms after drain, submit again,
    // verify cursor resets on empty -> non-empty transition instead of consuming immediately.
    let cb_voice_state = Arc::new(SourceVoiceState {
        volume: Mutex::new(1.0),
        freq_ratio: Mutex::new(1.0),
        sample_rate: 48_000,
        started: AtomicBool::new(true),
        samples_played: AtomicU64::new(0),
        p_callback: Some(0xDEAD),
        queue: Mutex::new(VecDeque::new()),
        cursor: Mutex::new(VoiceCursor::default()),
        flushed_contexts: Mutex::new(VecDeque::new()),
        current_buffer_context: AtomicUsize::new(0),
        in_flight_buffers: AtomicU32::new(0),
        callback_exec: CallbackExecSync::new(),
    });
    let cb_voice_obj = Box::new(SourceVoiceObject {
        lp_vtbl: source_voice_vtbl(),
        details: XAudio2VoiceDetails {
            creation_flags: 0,
            active_flags: 0,
            input_channels: 2,
            input_sample_rate: 48_000,
        },
        format: pcm16_stereo_fmt(WAVE_FORMAT_PCM),
        state: Arc::clone(&cb_voice_state),
        engine: Arc::clone(&engine),
    });
    let cb_voice_ptr = Box::into_raw(cb_voice_obj) as *mut c_void;
    clock.0.fetch_add(500_000_000, Ordering::AcqRel);
    let _ = advance_voice_cursor(&cb_voice_state, clock.now_nanos(), true);
    assert!(cb_voice_state.cursor.lock().unwrap().last_tick_ns.is_none());
    // Push directly onto the empty queue with the same empty->non-empty reset logic
    // used by `submit_source_buffer` (without spawning the real audio thread).
    {
        let mut queue = cb_voice_state.queue.lock().unwrap();
        let was_empty = queue.is_empty();
        if was_empty {
            let mut cursor = cb_voice_state.cursor.lock().unwrap();
            cursor.last_tick_ns = Some(clock.now_nanos());
            cursor.frac_samples = 0.0;
            cursor.next_due_ns = None;
        }
        queue.push_back(QueuedAudioBuffer {
            stereo_f32: vec![0.0; 480 * 2],
            frames: 480,
            context: 0x66,
            end_of_stream: false,
            submitted_to_ring: true,
        });
    }
    let (ev_start, d_start) = advance_voice_cursor(&cb_voice_state, clock.now_nanos(), true);
    assert_eq!(ev_start, vec![VoiceBoundaryEvent::BufferStart(0x66)]);
    assert_eq!(d_start, 0);
    assert_eq!(cb_voice_state.queue.lock().unwrap().len(), 1);
    assert_eq!(cb_voice_state.samples_played.load(Ordering::Acquire), 0);

    unsafe {
        (src_vtbl.base.destroy_voice)(cb_voice_ptr);
        (src_vtbl.base.destroy_voice)(voice_ptr);
    }
}

#[test]
fn ixaudio2_query_interface_validates_iids_and_null_guards() {
    let xa2_ptr = unsafe { create_test_xa2() };
    let vtbl = xaudio2_vtbl();

    // Supported IIDs: IUnknown and IXAudio2 (2.9) -> S_OK, *ppv = this, AddRef incremented.
    for ok_iid in [crate::dstorage::IID_IUNKNOWN, IID_IXAUDIO2] {
        let mut out: *mut c_void = std::ptr::null_mut();
        // SAFETY: live `XAudio2Object` and valid 16-byte IID.
        unsafe {
            assert_eq!(
                (vtbl.query_interface)(xa2_ptr, ok_iid.as_ptr(), &mut out),
                S_OK
            );
            assert_eq!(out, xa2_ptr);
            // Releasing the QI reference brings refcount back to 1.
            assert_eq!((vtbl.release)(out), 1);
        }
    }

    // Unsupported IIDs (arbitrary + older XAudio 2.8 IID) -> E_NOINTERFACE, *ppv zeroed,
    // refcount unchanged.
    let xaudio28_iid: [u8; 16] = [
        0xc8, 0xda, 0xd8, 0x60, 0xa1, 0x5a, 0x8e, 0x4e, 0xb5, 0x97, 0x2f, 0x5e, 0x28, 0x83, 0xd4,
        0x84,
    ];
    for bad_iid in [[0xAAu8; 16], xaudio28_iid] {
        let mut out: *mut c_void = xa2_ptr;
        // SAFETY: live `XAudio2Object` and valid 16-byte IID.
        unsafe {
            assert_eq!(
                (vtbl.query_interface)(xa2_ptr, bad_iid.as_ptr(), &mut out),
                E_NOINTERFACE
            );
        }
        assert!(out.is_null(), "*ppv must be zeroed on E_NOINTERFACE");
    }

    // Null riid -> E_POINTER, *ppv zeroed, refcount unchanged.
    let mut out_null_riid: *mut c_void = xa2_ptr;
    // SAFETY: exercising null `riid` guard.
    unsafe {
        assert_eq!(
            (vtbl.query_interface)(xa2_ptr, std::ptr::null(), &mut out_null_riid),
            E_POINTER
        );
    }
    assert!(out_null_riid.is_null(), "*ppv must be zeroed on null riid");

    // Null ppv -> E_POINTER; null this -> E_INVALIDARG.
    let mut out_null_this: *mut c_void = std::ptr::null_mut();
    // SAFETY: exercising null `ppv` and null `this` guards.
    unsafe {
        assert_eq!(
            (vtbl.query_interface)(xa2_ptr, IID_IXAUDIO2.as_ptr(), std::ptr::null_mut()),
            E_POINTER
        );
        assert_eq!(
            (vtbl.query_interface)(
                std::ptr::null_mut(),
                IID_IXAUDIO2.as_ptr(),
                &mut out_null_this
            ),
            E_INVALIDARG
        );
        // Only the initial reference remains.
        assert_eq!((vtbl.release)(xa2_ptr), 0);
    }
}
