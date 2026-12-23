use nyxia_hle::{nyxia_guest_fn, nyxia_guest_fn_ptr};
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nyxia_hle::dstorage::{
    ByHandleFileInformation, DSTORAGE_REQUEST_DESTINATION_MEMORY, DSTORAGE_REQUEST_SOURCE_FILE,
    DStorageConfiguration, DStorageDestination, DStorageDestinationMemory, DStorageErrorRecord,
    DStorageQueueDesc, DStorageRequest, DStorageRequestOptions, DStorageSource, DStorageSourceFile,
    E_FILE_NOT_FOUND, E_HANDLE_EOF, E_NOTIMPL, IDStorageFactoryVtbl, IDStorageFileVtbl,
    IDStorageQueueVtbl, IDStorageStatusArrayVtbl,
};
use nyxia_hle::gdk::{
    DEFAULT_USER_GAMERTAG, DEFAULT_USER_LOCAL_ID, DEFAULT_USER_XUID, E_ABORT,
    E_INSUFFICIENT_BUFFER, E_INVALIDARG, E_NOINTERFACE, E_PENDING, E_POINTER, GdkGuid,
    LocalUserProfile, MAX_USER_GAMERTAG_BYTES, S_OK, SYNTHETIC_XBOX_TITLE_ID, SYNTHETIC_XUID,
    XAsyncBlock, XGameRuntimeOptions, XSYSTEM_DEVICE_TYPE_XBOX_SERIES_S,
    XSYSTEM_DEVICE_TYPE_XBOX_SERIES_X, XTaskQueueDispatchMode, XTaskQueueHandle, XTaskQueuePort,
    XUSER_GAMERTAG_COMPONENT_CLASSIC, XUSER_GAMERTAG_COMPONENT_MODERN,
    XUSER_GAMERTAG_COMPONENT_MODERN_SUFFIX, XUSER_GAMERTAG_COMPONENT_UNIQUE_MODERN,
    XUSER_STATE_SIGNED_IN, XUserHandle, local_user_profile, sanitize_user_gamertag,
    set_local_user_profile, win64_initialize_api_impl, win64_initialize_api_impl_ex,
    win64_initialize_api_impl_ex2, win64_query_api_impl, win64_uninitialize_api_impl,
    win64_xasync_cancel, win64_xasync_get_result_size, win64_xasync_get_status, win64_xasync_wait,
    win64_xerror_report, win64_xerror_set_callback, win64_xerror_set_options,
    win64_xgame_get_xbox_title_id, win64_xgame_runtime_initialize,
    win64_xgame_runtime_initialize_internal, win64_xgame_runtime_initialize_with_options,
    win64_xgame_runtime_uninitialize, win64_xsystem_get_analytics_info,
    win64_xsystem_get_app_specific_device_id, win64_xsystem_get_console_id,
    win64_xsystem_get_device_type, win64_xsystem_get_installation_id,
    win64_xsystem_get_xbox_live_sandbox_id, win64_xtask_queue_close_handle,
    win64_xtask_queue_create, win64_xtask_queue_dispatch, win64_xtask_queue_duplicate_handle,
    win64_xtask_queue_get_current_process_task_queue,
    win64_xtask_queue_set_current_process_task_queue, win64_xtask_queue_submit_callback,
    win64_xthread_assert_not_time_sensitive, win64_xthread_is_time_sensitive,
    win64_xthread_set_time_sensitive, win64_xuser_add_async, win64_xuser_add_result,
    win64_xuser_close_handle, win64_xuser_duplicate_handle, win64_xuser_get_gamertag,
    win64_xuser_get_id, win64_xuser_get_state,
};
use nyxia_hle::pe::ImportSymbol;
use nyxia_hle::xaudio2::{
    IXAudio2MasteringVoiceVtbl, IXAudio2SourceVoiceVtbl, IXAudio2Vtbl, WAVE_FORMAT_IEEE_FLOAT,
    WAVE_FORMAT_PCM, WaveFormatEx, XAudio2Buffer, XAudio2VoiceState,
};
use nyxia_hle::{KernelContext, register_gdk_exports};
use nyxia_os::{default_clock, default_memory};
use nyxia_vfs::{LooseDirVfs, SzvdOptions, SzvdReader, SzvdWriter, TitleVfs};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        use std::sync::atomic::AtomicU64;
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-hle-gdk-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[repr(C)]
struct ComObject<V> {
    lp_vtbl: *const V,
}

static PROFILE_TEST_LOCK: Mutex<()> = Mutex::new(());

struct RestoreProfileGuard(LocalUserProfile);

impl Drop for RestoreProfileGuard {
    fn drop(&mut self) {
        set_local_user_profile(self.0.clone());
    }
}

#[test]
fn gdk_runtime_task_queue_async_user_and_system_info() {
    let _profile_guard = PROFILE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = RestoreProfileGuard(local_user_profile());
    set_local_user_profile(LocalUserProfile::default());
    assert_eq!(win64_xgame_runtime_initialize(), S_OK);

    // 1. Export registry includes xgameruntime, xaudio2_9, xaudio2_9redist, and dstorage.
    let mut reg = nyxia_hle::ExportRegistry::new();
    register_gdk_exports(&mut reg);
    assert!(
        reg.resolve(
            "xgameruntime.dll",
            &ImportSymbol::Name {
                name: "XGameRuntimeInitialize".into(),
                hint: 0,
            }
        )
        .is_some()
    );
    assert!(
        reg.resolve(
            "xgameruntime.dll",
            &ImportSymbol::Name {
                name: "XAsyncWait".into(),
                hint: 0,
            }
        )
        .is_some()
    );
    assert!(
        reg.resolve(
            "xaudio2_9redist.dll",
            &ImportSymbol::Name {
                name: "XAudio2Create".into(),
                hint: 0,
            }
        )
        .is_some()
    );
    assert!(
        reg.resolve(
            "dstorage.dll",
            &ImportSymbol::Name {
                name: "DStorageGetFactory".into(),
                hint: 0,
            }
        )
        .is_some()
    );

    // 2. Manual XTaskQueue + XUserAddAsync + XTaskQueueDispatch + XUser*
    let mut queue: XTaskQueueHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            win64_xtask_queue_create(
                XTaskQueueDispatchMode::Manual as u32,
                XTaskQueueDispatchMode::Manual as u32,
                &mut queue,
            ),
            S_OK
        );
    }
    assert!(!queue.is_null());

    static CALLBACK_RAN: AtomicBool = AtomicBool::new(false);
    nyxia_guest_fn! {
    unsafe extern "win64" fn on_user_added(block: *mut XAsyncBlock) {
            unsafe {
                let flag = &*((*block).context as *const AtomicBool);
                flag.store(true, Ordering::Release);
            }
        }
    }

    let mut async_block = XAsyncBlock {
        queue,
        context: (&CALLBACK_RAN as *const AtomicBool) as *mut c_void,
        callback: Some(on_user_added),
        internal: [0u8; 32],
    };

    unsafe {
        assert_eq!(win64_xuser_add_async(0, &mut async_block), S_OK);
        assert_eq!(win64_xasync_wait(&mut async_block, 1_000), S_OK);
        assert_eq!(win64_xasync_get_status(&mut async_block, false), S_OK);
        let mut res_size = 0usize;
        assert_eq!(
            win64_xasync_get_result_size(&mut async_block, &mut res_size),
            S_OK
        );
        assert_eq!(res_size, 8);
    }

    // Completion callback was queued on Manual completion port; dispatch it.
    assert!(!CALLBACK_RAN.load(Ordering::Acquire));
    assert!(win64_xtask_queue_dispatch(
        queue,
        XTaskQueuePort::Completion as u32,
        0
    ));
    assert!(CALLBACK_RAN.load(Ordering::Acquire));
    assert!(!win64_xtask_queue_dispatch(
        queue,
        XTaskQueuePort::Completion as u32,
        0
    ));

    let mut user: XUserHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(win64_xuser_add_result(&mut async_block, &mut user), S_OK);
    }
    assert!(!user.is_null());

    let mut xuid = 0u64;
    let mut state = 99u32;
    let mut used = 0usize;
    let mut small_buf = [0u8; 4];
    let mut tag_buf = [0u8; 64];
    unsafe {
        assert_eq!(win64_xuser_get_id(user, &mut xuid), S_OK);
        assert_eq!(xuid, SYNTHETIC_XUID);
        assert_eq!(win64_xuser_get_state(user, &mut state), S_OK);
        assert_eq!(state, XUSER_STATE_SIGNED_IN);
        assert_eq!(
            win64_xuser_get_gamertag(user, 0, small_buf.len(), small_buf.as_mut_ptr(), &mut used),
            E_INSUFFICIENT_BUFFER
        );
        assert_eq!(used, DEFAULT_USER_GAMERTAG.len() + 1);
        assert_eq!(
            win64_xuser_get_gamertag(user, 0, tag_buf.len(), tag_buf.as_mut_ptr(), &mut used),
            S_OK
        );
        assert_eq!(&tag_buf[..used], b"Nyxia User\0");
    }

    let mut dup_user: XUserHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(win64_xuser_duplicate_handle(user, &mut dup_user), S_OK);
    }
    win64_xuser_close_handle(user);
    win64_xuser_close_handle(dup_user);

    // 3. System info & Title ID
    assert_eq!(XSYSTEM_DEVICE_TYPE_XBOX_SERIES_S, 6);
    assert_eq!(XSYSTEM_DEVICE_TYPE_XBOX_SERIES_X, 7);
    assert_eq!(
        win64_xsystem_get_device_type(),
        XSYSTEM_DEVICE_TYPE_XBOX_SERIES_X
    );
    assert_eq!(win64_xsystem_get_device_type(), 7);
    let mut id_buf = [0u8; 64];
    let mut id_used = 0usize;
    let mut title_id = 0u32;
    unsafe {
        assert_eq!(
            win64_xsystem_get_console_id(id_buf.len(), id_buf.as_mut_ptr(), &mut id_used),
            S_OK
        );
        assert!(id_used > 1 && id_buf[id_used - 1] == 0);
        assert_eq!(
            win64_xsystem_get_app_specific_device_id(
                id_buf.len(),
                id_buf.as_mut_ptr(),
                &mut id_used
            ),
            S_OK
        );
        assert!(id_used > 1 && id_buf[id_used - 1] == 0);
        assert_eq!(win64_xgame_get_xbox_title_id(&mut title_id), S_OK);
        assert_eq!(title_id, SYNTHETIC_XBOX_TITLE_ID);
    }

    // 4. ThreadPool queue + XTaskQueueDuplicateHandle
    let mut dup_queue: XTaskQueueHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            win64_xtask_queue_duplicate_handle(queue, &mut dup_queue),
            S_OK
        );
    }
    win64_xtask_queue_close_handle(queue);
    win64_xtask_queue_close_handle(dup_queue);

    let mut tp_queue: XTaskQueueHandle = std::ptr::null_mut();
    static TP_COUNT: AtomicUsize = AtomicUsize::new(0);
    nyxia_guest_fn! {
    unsafe extern "win64" fn on_tp_work(ctx: *mut c_void, _canceled: bool) {
            unsafe {
                let counter = &*(ctx as *const AtomicUsize);
                counter.fetch_add(1, Ordering::AcqRel);
            }
        }
    }
    unsafe {
        assert_eq!(
            win64_xtask_queue_create(
                XTaskQueueDispatchMode::ThreadPool as u32,
                XTaskQueueDispatchMode::Immediate as u32,
                &mut tp_queue,
            ),
            S_OK
        );
        assert_eq!(
            win64_xtask_queue_submit_callback(
                tp_queue,
                XTaskQueuePort::Work as u32,
                (&TP_COUNT as *const AtomicUsize) as *mut c_void,
                Some(on_tp_work),
            ),
            S_OK
        );
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    while TP_COUNT.load(Ordering::Acquire) == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(TP_COUNT.load(Ordering::Acquire), 1);
    win64_xtask_queue_close_handle(tp_queue);

    // 5. XAsyncCancel on uninitialized/pending block returns E_PENDING/E_ABORT cleanly.
    let mut empty_block = XAsyncBlock::default();
    unsafe {
        assert_ne!(win64_xasync_get_status(&mut empty_block, false), E_PENDING);
        win64_xasync_cancel(&mut empty_block);
        assert_ne!(win64_xasync_get_status(&mut empty_block, false), E_ABORT);
    }

    win64_xgame_runtime_uninitialize();
}

#[cfg(not(target_arch = "x86_64"))]
#[test]
fn gdk_host_callbacks_run_and_guest_span_callbacks_are_skipped() {
    assert_eq!(win64_xgame_runtime_initialize(), S_OK);

    static HOST_COUNT: AtomicUsize = AtomicUsize::new(0);
    nyxia_guest_fn! {
    unsafe extern "win64" fn on_host_work(ctx: *mut c_void, _canceled: bool) {
            unsafe {
                let counter = &*(ctx as *const AtomicUsize);
                counter.fetch_add(1, Ordering::AcqRel);
            }
        }
    }

    let mut queue: XTaskQueueHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            win64_xtask_queue_create(
                XTaskQueueDispatchMode::Manual as u32,
                XTaskQueueDispatchMode::Manual as u32,
                &mut queue,
            ),
            S_OK
        );
        assert_eq!(
            win64_xtask_queue_submit_callback(
                queue,
                XTaskQueuePort::Work as u32,
                (&HOST_COUNT as *const AtomicUsize) as *mut c_void,
                Some(on_host_work),
            ),
            S_OK
        );
    }
    assert!(win64_xtask_queue_dispatch(
        queue,
        XTaskQueuePort::Work as u32,
        0
    ));
    assert_eq!(HOST_COUNT.load(Ordering::Acquire), 1);

    let span_base = on_host_work as *const () as usize;
    let _span = nyxia_hle::seh::register_module_span(span_base, 1);
    unsafe {
        assert_eq!(
            win64_xtask_queue_submit_callback(
                queue,
                XTaskQueuePort::Work as u32,
                (&HOST_COUNT as *const AtomicUsize) as *mut c_void,
                Some(on_host_work),
            ),
            S_OK
        );
    }
    assert!(win64_xtask_queue_dispatch(
        queue,
        XTaskQueuePort::Work as u32,
        0
    ));
    assert_eq!(
        HOST_COUNT.load(Ordering::Acquire),
        1,
        "guest-span callback must not run on a non-x86 host"
    );

    win64_xtask_queue_close_handle(queue);
    win64_xgame_runtime_uninitialize();
}

#[test]
fn xaudio2_pcm16_stereo_and_f32_mono_mix_into_ring_buffer() {
    let temp = TempDir::new("xaudio2");
    let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(temp.path()).unwrap());
    let ctx = KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()));
    let _guard = KernelContext::enter(&ctx);

    let exports = KernelContext::default_exports();
    let create_addr = exports
        .resolve(
            "xaudio2_9.dll",
            &ImportSymbol::Name {
                name: "XAudio2Create".into(),
                hint: 0,
            },
        )
        .expect("XAudio2Create export");
    let xaudio2_create: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut *mut c_void, u32, u32) -> i32
    ) = unsafe { std::mem::transmute(create_addr) };

    let mut xa2_ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(xaudio2_create(&mut xa2_ptr, 0, 0), S_OK);
    }
    assert!(!xa2_ptr.is_null());

    let xa2 = unsafe { &*(xa2_ptr as *const ComObject<IXAudio2Vtbl>) };
    let vtbl = unsafe { &*xa2.lp_vtbl };

    let mut master_ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            (vtbl.create_mastering_voice)(
                xa2_ptr,
                &mut master_ptr,
                2,
                48_000,
                0,
                std::ptr::null(),
                std::ptr::null(),
                0,
            ),
            S_OK
        );
    }
    assert!(!master_ptr.is_null());

    // Voice 1: PCM16 stereo (2 frames)
    let fmt_pcm16 = WaveFormatEx {
        w_format_tag: WAVE_FORMAT_PCM,
        n_channels: 2,
        n_samples_per_sec: 48_000,
        n_avg_bytes_per_sec: 48_000 * 4,
        n_block_align: 4,
        w_bits_per_sample: 16,
        cb_size: 0,
    };
    let mut src1_ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            (vtbl.create_source_voice)(
                xa2_ptr,
                &mut src1_ptr,
                &fmt_pcm16,
                0,
                2.0,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
            ),
            S_OK
        );
    }

    let pcm16_samples: [i16; 4] = [16_384, -16_384, 8_192, -8_192];
    let pcm16_bytes: Vec<u8> = pcm16_samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    let buf1 = XAudio2Buffer {
        flags: 0,
        audio_bytes: pcm16_bytes.len() as u32,
        p_audio_data: pcm16_bytes.as_ptr(),
        play_begin: 0,
        play_length: 0,
        loop_begin: 0,
        loop_length: 0,
        loop_count: 0,
        p_context: std::ptr::null_mut(),
    };

    let src1 = unsafe { &*(src1_ptr as *const ComObject<IXAudio2SourceVoiceVtbl>) };
    let src1_vtbl = unsafe { &*src1.lp_vtbl };
    let mut state = XAudio2VoiceState::default();
    unsafe {
        assert_eq!(
            (src1_vtbl.submit_source_buffer)(src1_ptr, &buf1, std::ptr::null()),
            S_OK
        );
        (src1_vtbl.get_state)(src1_ptr, &mut state, 0);
        let (buffers_queued, samples_played) = (state.buffers_queued, state.samples_played);
        assert_eq!(buffers_queued, 1);
        assert_eq!(samples_played, 0);

        assert_eq!((src1_vtbl.start)(src1_ptr, 0, 0), S_OK);
        // Samples play out in real time (2 frames @ 48 kHz = ~42 us).
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(100);
        loop {
            (src1_vtbl.get_state)(src1_ptr, &mut state, 0);
            if state.buffers_queued == 0 && state.samples_played == 2 {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for voice 1 paced playback"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let (buffers_queued, samples_played) = (state.buffers_queued, state.samples_played);
        assert_eq!(buffers_queued, 0);
        assert_eq!(samples_played, 2);
    }

    // Voice 2: IEEE Float32 mono (2 frames -> duplicated to stereo = 4 samples)
    let fmt_f32 = WaveFormatEx {
        w_format_tag: WAVE_FORMAT_IEEE_FLOAT,
        n_channels: 1,
        n_samples_per_sec: 48_000,
        n_avg_bytes_per_sec: 48_000 * 4,
        n_block_align: 4,
        w_bits_per_sample: 32,
        cb_size: 0,
    };
    let mut src2_ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            (vtbl.create_source_voice)(
                xa2_ptr,
                &mut src2_ptr,
                &fmt_f32,
                0,
                2.0,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
            ),
            S_OK
        );
    }
    let f32_samples: [f32; 2] = [0.25, -0.75];
    let f32_bytes: Vec<u8> = f32_samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    let buf2 = XAudio2Buffer {
        flags: 0,
        audio_bytes: f32_bytes.len() as u32,
        p_audio_data: f32_bytes.as_ptr(),
        play_begin: 0,
        play_length: 0,
        loop_begin: 0,
        loop_length: 0,
        loop_count: 0,
        p_context: std::ptr::null_mut(),
    };
    let src2 = unsafe { &*(src2_ptr as *const ComObject<IXAudio2SourceVoiceVtbl>) };
    let src2_vtbl = unsafe { &*src2.lp_vtbl };
    unsafe {
        assert_eq!(
            (src2_vtbl.submit_source_buffer)(src2_ptr, &buf2, std::ptr::null()),
            S_OK
        );
        assert_eq!((src2_vtbl.start)(src2_ptr, 0, 0), S_OK);
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(100);
        loop {
            (src2_vtbl.get_state)(src2_ptr, &mut state, 0);
            if state.buffers_queued == 0 && state.samples_played == 2 {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for voice 2 paced playback"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let samples_played = state.samples_played;
        assert_eq!(samples_played, 2);
    }

    // Drain RingBufferAudio and assert exact converted samples
    let mut drained = [0.0f32; 8];
    let read = ctx.audio().drain_pcm_f32(&mut drained);
    assert_eq!(read, 8);
    assert!((drained[0] - 0.5).abs() < 1e-4);
    assert!((drained[1] + 0.5).abs() < 1e-4);
    assert!((drained[2] - 0.25).abs() < 1e-4);
    assert!((drained[3] + 0.25).abs() < 1e-4);
    assert!((drained[4] - 0.25).abs() < 1e-6);
    assert!((drained[5] - 0.25).abs() < 1e-6);
    assert!((drained[6] + 0.75).abs() < 1e-6);
    assert!((drained[7] + 0.75).abs() < 1e-6);

    // Cleanup COM objects
    let master = unsafe { &*(master_ptr as *const ComObject<IXAudio2MasteringVoiceVtbl>) };
    let master_vtbl = unsafe { &*master.lp_vtbl };
    unsafe {
        (src1_vtbl.base.destroy_voice)(src1_ptr);
        (src2_vtbl.base.destroy_voice)(src2_ptr);
        (master_vtbl.base.destroy_voice)(master_ptr);
        assert_eq!((vtbl.release)(xa2_ptr), 0);
    }
}

#[test]
fn dstorage_szvd_archive_read_status_and_error_record() {
    let temp = TempDir::new("dstorage");
    let content_dir = temp.path().join("content");
    fs::create_dir_all(content_dir.join("assets")).unwrap();

    let payload: Vec<u8> = (0..256u32)
        .map(|i| (i.wrapping_mul(7) & 0xFF) as u8)
        .collect();
    fs::write(content_dir.join("assets/hero.bin"), &payload).unwrap();

    let szvd_path = temp.path().join("title.szvd");
    SzvdWriter::pack_dir(&content_dir, &szvd_path, SzvdOptions::default()).unwrap();
    let vfs: Arc<dyn TitleVfs> = Arc::new(SzvdReader::open(&szvd_path).unwrap());

    let ctx = KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()));
    let _guard = KernelContext::enter(&ctx);

    let exports = KernelContext::default_exports();
    let set_cfg_addr = exports
        .resolve(
            "dstorage.dll",
            &ImportSymbol::Name {
                name: "DStorageSetConfiguration".into(),
                hint: 0,
            },
        )
        .expect("DStorageSetConfiguration export");
    let get_factory_addr = exports
        .resolve(
            "dstorage.dll",
            &ImportSymbol::Name {
                name: "DStorageGetFactory".into(),
                hint: 0,
            },
        )
        .expect("DStorageGetFactory export");

    let dstorage_set_cfg: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const DStorageConfiguration) -> i32
    ) = unsafe { std::mem::transmute(set_cfg_addr) };
    let dstorage_get_factory: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*const u8, *mut *mut c_void) -> i32
    ) = unsafe { std::mem::transmute(get_factory_addr) };

    let cfg = DStorageConfiguration::default();
    let mut factory_ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(dstorage_set_cfg(&cfg), S_OK);
        assert_eq!(
            dstorage_get_factory(std::ptr::null(), &mut factory_ptr),
            S_OK
        );
    }
    assert!(!factory_ptr.is_null());

    let factory = unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryVtbl>) };
    let factory_vtbl = unsafe { &*factory.lp_vtbl };

    // Missing file returns E_FILE_NOT_FOUND
    let missing_w: Vec<u16> = "D:\\assets\\missing.bin\0".encode_utf16().collect();
    let mut missing_file_ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            (factory_vtbl.open_file)(
                factory_ptr,
                missing_w.as_ptr(),
                std::ptr::null(),
                &mut missing_file_ptr,
            ),
            E_FILE_NOT_FOUND
        );
    }

    // Open real file inside .szvd
    let hero_w: Vec<u16> = "D:\\assets\\hero.bin\0".encode_utf16().collect();
    let mut file_ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            (factory_vtbl.open_file)(
                factory_ptr,
                hero_w.as_ptr(),
                std::ptr::null(),
                &mut file_ptr,
            ),
            S_OK
        );
    }
    assert!(!file_ptr.is_null());

    let file = unsafe { &*(file_ptr as *const ComObject<IDStorageFileVtbl>) };
    let file_vtbl = unsafe { &*file.lp_vtbl };
    let mut info = ByHandleFileInformation::default();
    unsafe {
        assert_eq!((file_vtbl.get_file_information)(file_ptr, &mut info), S_OK);
    }
    assert_eq!(info.n_file_size_low, payload.len() as u32);
    assert_eq!(info.n_file_size_high, 0);

    // Create queue & status array
    let q_desc = DStorageQueueDesc {
        source_type: DSTORAGE_REQUEST_SOURCE_FILE,
        capacity: 64,
        priority: 0,
        name: std::ptr::null(),
        device: std::ptr::null_mut(),
    };
    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    let mut status_ptr: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            (factory_vtbl.create_queue)(factory_ptr, &q_desc, std::ptr::null(), &mut queue_ptr),
            S_OK
        );
        assert_eq!(
            (factory_vtbl.create_status_array)(
                factory_ptr,
                4,
                std::ptr::null(),
                std::ptr::null(),
                &mut status_ptr,
            ),
            S_OK
        );
    }

    let queue = unsafe { &*(queue_ptr as *const ComObject<IDStorageQueueVtbl>) };
    let queue_vtbl = unsafe { &*queue.lp_vtbl };
    let status = unsafe { &*(status_ptr as *const ComObject<IDStorageStatusArrayVtbl>) };
    let status_vtbl = unsafe { &*status.lp_vtbl };

    // Read slice [64..192] (128 bytes) from .szvd into guest_buf
    let mut guest_buf = vec![0u8; 128];
    let req = DStorageRequest {
        options: DStorageRequestOptions::new(
            DSTORAGE_REQUEST_SOURCE_FILE,
            DSTORAGE_REQUEST_DESTINATION_MEMORY,
            0,
        ),
        source: DStorageSource {
            file: DStorageSourceFile {
                source: file_ptr,
                offset: 64,
                size: 128,
            },
        },
        destination: DStorageDestination {
            memory: DStorageDestinationMemory {
                buffer: guest_buf.as_mut_ptr() as *mut c_void,
                size: 128,
            },
        },
        uncompressed_size: 128,
        cancellation_tag: 0x1234,
        name: std::ptr::null(),
    };

    unsafe {
        (queue_vtbl.enqueue_request)(queue_ptr, &req);
        (queue_vtbl.enqueue_status)(queue_ptr, status_ptr, 0);
        assert!(!(status_vtbl.is_complete)(status_ptr, 0));
        (queue_vtbl.submit)(queue_ptr);
        assert!((status_vtbl.is_complete)(status_ptr, 0));
        assert_eq!((status_vtbl.get_hresult)(status_ptr, 0), S_OK);
    }
    assert_eq!(&guest_buf[..], &payload[64..192]);

    // Out-of-bounds read produces an error record
    let bad_req = DStorageRequest {
        options: DStorageRequestOptions::new(
            DSTORAGE_REQUEST_SOURCE_FILE,
            DSTORAGE_REQUEST_DESTINATION_MEMORY,
            0,
        ),
        source: DStorageSource {
            file: DStorageSourceFile {
                source: file_ptr,
                offset: 200,
                size: 128,
            },
        },
        destination: DStorageDestination {
            memory: DStorageDestinationMemory {
                buffer: guest_buf.as_mut_ptr() as *mut c_void,
                size: 128,
            },
        },
        uncompressed_size: 128,
        cancellation_tag: 0xDEAD_BEEF,
        name: std::ptr::null(),
    };
    let mut err_rec = DStorageErrorRecord::default();
    unsafe {
        (queue_vtbl.enqueue_request)(queue_ptr, &bad_req);
        (queue_vtbl.enqueue_status)(queue_ptr, status_ptr, 1);
        (queue_vtbl.submit)(queue_ptr);
        assert!((status_vtbl.is_complete)(status_ptr, 1));
        assert_eq!((status_vtbl.get_hresult)(status_ptr, 1), E_HANDLE_EOF);
        (queue_vtbl.retrieve_error_record)(queue_ptr, &mut err_rec);
        assert_eq!(err_rec.failure_count, 1);
        assert_eq!(err_rec.first_failure_hresult, E_HANDLE_EOF);
        assert_eq!(err_rec.failed_request_tag, 0xDEAD_BEEF);

        // Second retrieve is cleared
        (queue_vtbl.retrieve_error_record)(queue_ptr, &mut err_rec);
        assert_eq!(err_rec.failure_count, 0);

        // Non-zero compression format fails cleanly with E_NOTIMPL instead of copying raw bytes
        let compressed_req = DStorageRequest {
            options: DStorageRequestOptions::new(
                DSTORAGE_REQUEST_SOURCE_FILE,
                DSTORAGE_REQUEST_DESTINATION_MEMORY,
                1,
            ),
            source: DStorageSource {
                file: DStorageSourceFile {
                    source: file_ptr,
                    offset: 0,
                    size: 64,
                },
            },
            destination: DStorageDestination {
                memory: DStorageDestinationMemory {
                    buffer: guest_buf.as_mut_ptr() as *mut c_void,
                    size: 128,
                },
            },
            uncompressed_size: 128,
            cancellation_tag: 0xCAFE_BABE,
            name: std::ptr::null(),
        };
        (queue_vtbl.enqueue_request)(queue_ptr, &compressed_req);
        (queue_vtbl.enqueue_status)(queue_ptr, status_ptr, 2);
        (queue_vtbl.submit)(queue_ptr);
        assert!((status_vtbl.is_complete)(status_ptr, 2));
        assert_eq!((status_vtbl.get_hresult)(status_ptr, 2), E_NOTIMPL);
        (queue_vtbl.retrieve_error_record)(queue_ptr, &mut err_rec);
        assert_eq!(err_rec.failure_count, 1);
        assert_eq!(err_rec.first_failure_hresult, E_NOTIMPL);
        assert_eq!(err_rec.failed_request_tag, 0xCAFE_BABE);

        (queue_vtbl.close)(queue_ptr);
        (queue_vtbl.release)(queue_ptr);
        (status_vtbl.release)(status_ptr);
        (file_vtbl.close)(file_ptr);
        (file_vtbl.release)(file_ptr);
        (factory_vtbl.release)(factory_ptr);
    }
}

#[test]
fn dstorage_request_layout_matches_dstorage_h() {
    assert_eq!(std::mem::size_of::<DStorageRequestOptions>(), 16);
    assert_eq!(std::mem::size_of::<DStorageRequest>(), 104);
    assert_eq!(std::mem::offset_of!(DStorageRequest, options), 0);
    assert_eq!(std::mem::offset_of!(DStorageRequest, source), 16);
    assert_eq!(std::mem::offset_of!(DStorageRequest, destination), 40);
    assert_eq!(std::mem::offset_of!(DStorageRequest, uncompressed_size), 80);
    assert_eq!(std::mem::offset_of!(DStorageRequest, cancellation_tag), 88);
    assert_eq!(std::mem::offset_of!(DStorageRequest, name), 96);
}

#[test]
fn gdk_xgameruntime_expansion_system_process_queue_thread_and_error() {
    let opts = XGameRuntimeOptions {
        game_config_source: 0,
        game_config: std::ptr::null(),
    };
    unsafe {
        assert_eq!(win64_xgame_runtime_initialize_with_options(&opts), S_OK);
        assert_eq!(win64_xgame_runtime_initialize_internal(1, &opts), S_OK);
    }

    // XSystemGetAnalyticsInfo
    let analytics = win64_xsystem_get_analytics_info();
    assert_eq!(analytics.os_version.major, 10);
    assert_eq!(analytics.hosting_os_version.major, 10);
    let family = std::ffi::CStr::from_bytes_until_nul(&analytics.family)
        .unwrap()
        .to_str()
        .unwrap();
    let form = std::ffi::CStr::from_bytes_until_nul(&analytics.form)
        .unwrap()
        .to_str()
        .unwrap();
    assert_eq!(family, "Xbox");
    assert_eq!(form, "Xbox Series X");

    // XSystemGetConsoleId & XSystemGetXboxLiveSandboxId
    let mut buf = [0u8; 64];
    let mut used = 0usize;
    unsafe {
        assert_eq!(
            win64_xsystem_get_console_id(4, buf.as_mut_ptr(), &mut used),
            E_INSUFFICIENT_BUFFER
        );
        assert_eq!(used, 39);
        assert_eq!(
            win64_xsystem_get_console_id(buf.len(), buf.as_mut_ptr(), &mut used),
            S_OK
        );
        assert_eq!(&buf[..used], b"00000000.00000000.00000000.00000000.00\0");

        assert_eq!(
            win64_xsystem_get_xbox_live_sandbox_id(2, buf.as_mut_ptr(), &mut used),
            E_INSUFFICIENT_BUFFER
        );
        assert_eq!(used, 7);
        assert_eq!(
            win64_xsystem_get_xbox_live_sandbox_id(buf.len(), buf.as_mut_ptr(), &mut used),
            S_OK
        );
        assert_eq!(&buf[..used], b"RETAIL\0");
    }

    // XSystemGetInstallationId
    let mut guid = GdkGuid {
        data1: 0,
        data2: 0,
        data3: 0,
        data4: [0; 8],
    };
    unsafe {
        assert_eq!(win64_xsystem_get_installation_id(&mut guid), S_OK);
    }
    assert_ne!(guid.data1, 0);

    // XTaskQueueGetCurrentProcessTaskQueue + XTaskQueueDuplicateHandle + XTaskQueueCloseHandle
    let mut ptq: XTaskQueueHandle = std::ptr::null_mut();
    let mut dup: XTaskQueueHandle = std::ptr::null_mut();
    unsafe {
        assert!(win64_xtask_queue_get_current_process_task_queue(&mut ptq));
        assert!(!ptq.is_null());
        assert_eq!(win64_xtask_queue_duplicate_handle(ptq, &mut dup), S_OK);
        assert_eq!(dup, ptq);
    }
    win64_xtask_queue_close_handle(dup);
    win64_xtask_queue_close_handle(ptq);

    // Process default queue must still be alive after closing caller handles.
    // Keep `ptq2` open until we restore the original process queue below.
    let mut ptq2: XTaskQueueHandle = std::ptr::null_mut();
    unsafe {
        assert!(win64_xtask_queue_get_current_process_task_queue(&mut ptq2));
        assert_eq!(ptq2, ptq);
    }

    // XTaskQueueSetCurrentProcessTaskQueue
    let mut custom: XTaskQueueHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            win64_xtask_queue_create(
                XTaskQueueDispatchMode::Manual as u32,
                XTaskQueueDispatchMode::Manual as u32,
                &mut custom,
            ),
            S_OK
        );
        win64_xtask_queue_set_current_process_task_queue(custom);
        let mut fetched: XTaskQueueHandle = std::ptr::null_mut();
        assert!(win64_xtask_queue_get_current_process_task_queue(
            &mut fetched
        ));
        assert_eq!(fetched, custom);
        win64_xtask_queue_close_handle(fetched);
        // Restore previous process queue BEFORE closing `ptq2` and `custom`.
        win64_xtask_queue_set_current_process_task_queue(ptq2);
        win64_xtask_queue_close_handle(ptq2);
        win64_xtask_queue_close_handle(custom);
    }

    // XThreadSetTimeSensitive / XThreadIsTimeSensitive / XThreadAssertNotTimeSensitive
    assert!(!win64_xthread_is_time_sensitive());
    assert_eq!(win64_xthread_set_time_sensitive(true), S_OK);
    assert!(win64_xthread_is_time_sensitive());
    assert_eq!(win64_xthread_set_time_sensitive(false), S_OK);
    assert!(!win64_xthread_is_time_sensitive());
    win64_xthread_assert_not_time_sensitive();

    // XErrorSetOptions & XErrorSetCallback
    nyxia_guest_fn! {
    unsafe extern "win64" fn err_cb(_hr: i32, _msg: *const u8, _ctx: *mut c_void) -> bool {
            true
        }
    }
    win64_xerror_set_options(1, 2);
    win64_xerror_set_callback(Some(err_cb), std::ptr::null_mut());

    win64_xgame_runtime_uninitialize();
    win64_xgame_runtime_uninitialize();
}

#[test]
fn gdk_api_impl_and_xerror_report() {
    // 1. Export registry includes all 6 new xgameruntime exports.
    let mut reg = nyxia_hle::ExportRegistry::new();
    register_gdk_exports(&mut reg);
    for name in [
        "InitializeApiImpl",
        "InitializeApiImplEx",
        "InitializeApiImplEx2",
        "UninitializeApiImpl",
        "QueryApiImpl",
        "XErrorReport",
    ] {
        assert!(
            reg.resolve(
                "xgameruntime.dll",
                &ImportSymbol::Name {
                    name: name.into(),
                    hint: 0,
                }
            )
            .is_some(),
            "missing export {name} in xgameruntime.dll"
        );
    }

    // 2. InitializeApiImpl / Ex / Ex2 + balanced UninitializeApiImpl.
    unsafe {
        assert_eq!(win64_initialize_api_impl(0x0001_0000, 0x1234), S_OK);
        assert_eq!(win64_initialize_api_impl_ex(0x0001_0000, 0x1234, 0x3), S_OK);
        assert_eq!(
            win64_initialize_api_impl_ex2(0x0001_0000, 0x1234, 0xDEAD_BEEFusize as *const c_void),
            S_OK
        );
        win64_uninitialize_api_impl();
        win64_uninitialize_api_impl();
        win64_uninitialize_api_impl();
    }

    // 3. QueryApiImpl pointer validation & mixed-endian GUID formatting.
    let provider: [u8; 16] = [
        0x78, 0x56, 0x34, 0x12, // Data1 LE -> 12345678
        0xBC, 0x9A, // Data2 LE -> 9ABC
        0xF0, 0xDE, // Data3 LE -> DEF0
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, // Data4 BE
    ];
    let iid: [u8; 16] = [
        0x04, 0x03, 0x02, 0x01, // Data1 LE -> 01020304
        0x06, 0x05, // Data2 LE -> 0506
        0x08, 0x07, // Data3 LE -> 0708
        0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x00, // Data4 BE
    ];
    let mut out_ptr: *mut c_void = 0x1234usize as *mut c_void;
    unsafe {
        assert_eq!(
            win64_query_api_impl(&provider, &iid, std::ptr::null_mut()),
            E_POINTER
        );

        assert_eq!(
            win64_query_api_impl(std::ptr::null(), &iid, &mut out_ptr),
            E_INVALIDARG
        );
        assert!(out_ptr.is_null());

        out_ptr = 0x1234usize as *mut c_void;
        assert_eq!(
            win64_query_api_impl(&provider, std::ptr::null(), &mut out_ptr),
            E_INVALIDARG
        );
        assert!(out_ptr.is_null());

        nyxia_hle::clear_hle_trace();
        out_ptr = 0x1234usize as *mut c_void;
        assert_eq!(
            win64_query_api_impl(&provider, &iid, &mut out_ptr),
            E_NOINTERFACE
        );
        assert!(out_ptr.is_null());
    }
    let trace = nyxia_hle::recent_hle_calls(16);
    assert!(trace.iter().any(|line| line.contains(
        "QueryApiImpl(provider={12345678-9ABC-DEF0-1122-334455667788}, iid={01020304-0506-0708-99AA-BBCCDDEEFF00}) -> E_NOINTERFACE"
    )));

    // 4. XErrorReport returns 0 (false) for null, normal C-string, and >512-byte buffer.
    let long_msg = [b'A'; 600];
    unsafe {
        assert_eq!(win64_xerror_report(-2147467259, std::ptr::null()), 0);
        assert_eq!(
            win64_xerror_report(-2147467259, b"test error\0".as_ptr()),
            0
        );
        assert_eq!(win64_xerror_report(-2147467259, long_msg.as_ptr()), 0);
    }
}

#[test]
fn local_user_profile_sanitizes_and_serves_gamertag_components() {
    let _profile_guard = PROFILE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _restore = RestoreProfileGuard(local_user_profile());

    // Blank / whitespace falls back to default; zero xuid/local_id fall back to defaults.
    assert_eq!(sanitize_user_gamertag(""), DEFAULT_USER_GAMERTAG);
    assert_eq!(sanitize_user_gamertag("   \t\n  "), DEFAULT_USER_GAMERTAG);
    let sanitized = set_local_user_profile(LocalUserProfile {
        gamertag: "   ".to_string(),
        xuid: 0,
        local_id: 0,
    });
    assert_eq!(sanitized.gamertag, DEFAULT_USER_GAMERTAG);
    assert_eq!(sanitized.xuid, DEFAULT_USER_XUID);
    assert_eq!(sanitized.local_id, DEFAULT_USER_LOCAL_ID);

    // UTF-8 clamping never splits a multibyte code point.
    let multibyte = "é".repeat(20); // 40 UTF-8 bytes
    let clamped = sanitize_user_gamertag(&multibyte);
    assert!(clamped.len() <= MAX_USER_GAMERTAG_BYTES);
    assert_eq!(clamped, "é".repeat(16));

    // Custom profile flows through XUserAddAsync -> XUserGetId & XUserGetGamertag.
    let custom_xuid = 0x0009_0000_0000_1234u64;
    let custom_tag = "  Custom Player  ";
    let installed = set_local_user_profile(LocalUserProfile {
        gamertag: custom_tag.to_string(),
        xuid: custom_xuid,
        local_id: 7,
    });
    assert_eq!(installed.gamertag, "Custom Player");
    assert_eq!(installed.xuid, custom_xuid);
    assert_eq!(installed.local_id, 7);

    let mut async_block = XAsyncBlock::default();
    let mut user: XUserHandle = std::ptr::null_mut();
    let mut xuid = 0u64;
    let mut buf = [0u8; 64];
    let mut used: usize;
    unsafe {
        assert_eq!(win64_xuser_add_async(0, &mut async_block), S_OK);
        assert_eq!(win64_xuser_add_result(&mut async_block, &mut user), S_OK);
        assert_eq!(win64_xuser_get_id(user, &mut xuid), S_OK);
        assert_eq!(xuid, custom_xuid);

        for comp in [
            XUSER_GAMERTAG_COMPONENT_CLASSIC,
            XUSER_GAMERTAG_COMPONENT_MODERN,
            XUSER_GAMERTAG_COMPONENT_UNIQUE_MODERN,
        ] {
            used = 0;
            buf.fill(0xAA);
            assert_eq!(
                win64_xuser_get_gamertag(user, comp, buf.len(), buf.as_mut_ptr(), &mut used),
                S_OK
            );
            assert_eq!(&buf[..used], b"Custom Player\0");
        }

        used = 0;
        buf.fill(0xAA);
        assert_eq!(
            win64_xuser_get_gamertag(
                user,
                XUSER_GAMERTAG_COMPONENT_MODERN_SUFFIX,
                buf.len(),
                buf.as_mut_ptr(),
                &mut used
            ),
            S_OK
        );
        assert_eq!(used, 1);
        assert_eq!(&buf[..used], b"\0");

        win64_xuser_close_handle(user);
    }
}
