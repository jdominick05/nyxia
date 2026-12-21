use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use gantry_host::context::Context as GantryContext;
use nyxia_hle::dstorage::{
    DSTORAGE_REQUEST_DESTINATION_MEMORY, DSTORAGE_REQUEST_SOURCE_FILE, DStorageConfiguration,
    DStorageDestination, DStorageDestinationMemory, DStorageQueueDesc, DStorageRequest,
    DStorageRequestOptions, DStorageSource, DStorageSourceFile, IDStorageFactoryVtbl,
    IDStorageFileVtbl, IDStorageQueueVtbl, IDStorageStatusArrayVtbl,
};
use nyxia_hle::gdk::{
    S_OK, XAsyncBlock, XSYSTEM_DEVICE_TYPE_XBOX_SERIES_X, XTaskQueueDispatchMode, XTaskQueueHandle,
    XTaskQueuePort, XUserHandle, win64_xasync_wait, win64_xgame_runtime_initialize,
    win64_xsystem_get_device_type, win64_xtask_queue_close_handle, win64_xtask_queue_create,
    win64_xtask_queue_dispatch, win64_xuser_add_async, win64_xuser_add_result,
    win64_xuser_close_handle, win64_xuser_get_gamertag,
};
use nyxia_hle::pe::ImportSymbol;
use nyxia_hle::xaudio2::{
    IXAudio2MasteringVoiceVtbl, IXAudio2SourceVoiceVtbl, IXAudio2Vtbl, WAVE_FORMAT_PCM,
    WaveFormatEx, XAudio2Buffer,
};
use nyxia_hle::{KernelContext, nyxia_guest_fn, nyxia_guest_fn_ptr};
use nyxia_os::{GamepadState, HostAudio, RingBufferAudio, default_clock, default_memory};
use nyxia_vfs::{LayeredVfs, SzvdReader, TitleVfs};

use super::extra_pages::build_gdk_stream_payload;
use super::szvd::{build_bench_szvd, resolve_or_materialize_bench_szvd};
use super::types::BenchPage;

#[derive(Debug, Clone, Copy)]
pub(super) struct XboxGdkDiagResult {
    pub(super) user_ok: bool,
    pub(super) task_ok: bool,
    pub(super) dstorage_ok: bool,
    pub(super) xaudio_ok: bool,
    pub(super) audio_peak: f32,
}

pub(super) fn fill_srv_payload_for_page(
    page: BenchPage,
    frame_idx: u64,
    jitter: [f32; 2],
    gp: &GamepadState,
    audio_peak: f32,
    vfs_ok: bool,
    gdk_diag: &XboxGdkDiagResult,
) -> Vec<u8> {
    let mut floats: Vec<f32> = Vec::new();
    match page {
        BenchPage::Compute | BenchPage::DxilSm6 | BenchPage::DxilSm66 => {}
        BenchPage::Raster3d => {
            let angle = (frame_idx as f32) * 0.05;
            floats.extend_from_slice(&[angle.sin(), angle.cos(), 0.0, 0.0]);
        }
        BenchPage::Textures => {
            // 16x16 procedural RGBA8-packed u32 texels
            let mut words = Vec::with_capacity(256);
            for ty in 0..16u32 {
                for tx in 0..16u32 {
                    let r = ((tx * 16) ^ (ty * 16)) & 0xFF;
                    let g = (ty * 16) & 0xFF;
                    let b = (tx * 16) & 0xFF;
                    words.push(0xFF00_0000 | (b << 16) | (g << 8) | r);
                }
            }
            let mut bytes = Vec::with_capacity(words.len() * 4);
            for w in words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            return bytes;
        }
        BenchPage::Temporal => {
            let phase = (frame_idx as f32) * 0.08;
            let prev_phase = if frame_idx == 0 {
                phase
            } else {
                ((frame_idx - 1) as f32) * 0.08
            };
            floats.extend_from_slice(&[jitter[0], jitter[1], phase, prev_phase]);
        }
        BenchPage::Fsr4Fg => {
            let phase = (frame_idx as f32) * 0.16;
            let prev_phase = if frame_idx == 0 {
                phase
            } else {
                ((frame_idx - 1) as f32) * 0.16
            };
            floats.extend_from_slice(&[jitter[0], jitter[1], phase, prev_phase]);
        }
        BenchPage::Io => {
            let stick_x = (gp.thumb_lx as f32) / 32768.0;
            let stick_y = normalize_stick_y(gp.thumb_ly);
            let lt_norm = f32::from(gp.left_trigger) / 255.0;
            let rt_norm = f32::from(gp.right_trigger) / 255.0;
            let btn_norm = if gp.buttons != 0 { 1.0f32 } else { 0.0 };
            let activity = btn_norm.max(lt_norm).max(rt_norm);
            let vfs_flag = if vfs_ok { 1.0 } else { 0.0 };
            let phase = (frame_idx as f32) * 0.07;
            floats.extend_from_slice(&[activity, stick_x, stick_y, audio_peak, vfs_flag, phase]);
        }
        BenchPage::BvhRt => {
            let t = (frame_idx as f32) * 0.04;
            let s0_x = -0.42 + 0.12 * t.sin();
            let s0_y = 0.08 + 0.06 * t.cos();
            let s0_z = -0.25;
            let s0_r2 = 0.44 * 0.44;
            let s1_x = 0.48 - 0.10 * t.sin();
            let s1_y = -0.04;
            let s1_z = -0.45 + 0.12 * t.cos();
            let s1_r2 = 0.34 * 0.34;
            floats.extend_from_slice(&[
                s0_x, s0_y, s0_z, s0_r2, s1_x, s1_y, s1_z, s1_r2, -1.2, -0.65, -1.2, 1.2, 0.85, 0.6,
            ]);
        }
        BenchPage::XboxGdk => {
            let phase = (frame_idx as f32) * 0.08;
            floats.extend_from_slice(&[
                if gdk_diag.user_ok { 1.0 } else { 0.0 },
                if gdk_diag.task_ok { 1.0 } else { 0.0 },
                if gdk_diag.dstorage_ok { 1.0 } else { 0.0 },
                if gdk_diag.xaudio_ok { 1.0 } else { 0.0 },
                gdk_diag.audio_peak,
                phase,
            ]);
        }
    }
    let mut bytes = vec![0u8; (floats.len() * 4).max(256)];
    for (i, f) in floats.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    bytes
}

pub(super) fn open_bench_vfs() -> Result<(Arc<LayeredVfs>, bool)> {
    let temp_szvd = std::env::temp_dir().join(format!(
        "nyxia-bench-rt-{}-{:?}.szvd",
        std::process::id(),
        std::thread::current().id()
    ));
    let bench_path = match resolve_or_materialize_bench_szvd() {
        Ok(p) => p,
        Err(_) => {
            build_bench_szvd(&temp_szvd)?;
            temp_szvd.clone()
        }
    };
    let reader = SzvdReader::open(&bench_path)?;
    let vfs_ok = reader.verify().is_ok();
    let vfs = Arc::new(LayeredVfs::new(vec![Arc::new(reader)])?);
    let _ = fs::remove_file(&temp_szvd);
    Ok((vfs, vfs_ok))
}

pub(super) fn exercise_xbox_gdk_diagnostics(vfs: &Arc<LayeredVfs>) -> XboxGdkDiagResult {
    use std::ffi::c_void;

    let vfs_dyn: Arc<dyn TitleVfs> = Arc::clone(vfs) as Arc<dyn TitleVfs>;
    let ctx = KernelContext::new(
        vfs_dyn,
        Arc::from(default_memory()),
        Arc::from(default_clock()),
    );
    let _guard = KernelContext::enter(&ctx);

    // 1. XGameRuntimeInitialize + XSystemGetDeviceType + XTaskQueue + XUserAddAsync
    let mut user_ok = false;
    let mut task_ok = false;
    if win64_xgame_runtime_initialize() == S_OK {
        let dev_ok = win64_xsystem_get_device_type() == XSYSTEM_DEVICE_TYPE_XBOX_SERIES_X;

        let mut queue: XTaskQueueHandle = std::ptr::null_mut();
        let q_ok = unsafe {
            win64_xtask_queue_create(
                XTaskQueueDispatchMode::Manual as u32,
                XTaskQueueDispatchMode::Manual as u32,
                &mut queue,
            )
        } == S_OK
            && !queue.is_null();

        if q_ok {
            let cb_ran = AtomicBool::new(false);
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
                context: (&cb_ran as *const AtomicBool) as *mut c_void,
                callback: Some(on_user_added),
                internal: [0u8; 32],
            };
            let add_ok = unsafe { win64_xuser_add_async(0, &mut async_block) } == S_OK
                && unsafe { win64_xasync_wait(&mut async_block, 1_000) } == S_OK;
            let dispatched =
                win64_xtask_queue_dispatch(queue, XTaskQueuePort::Completion as u32, 0);
            task_ok = add_ok && dispatched && cb_ran.load(Ordering::Acquire);

            let mut user_handle: XUserHandle = std::ptr::null_mut();
            if unsafe { win64_xuser_add_result(&mut async_block, &mut user_handle) } == S_OK
                && !user_handle.is_null()
            {
                let mut tag_buf = [0u8; 32];
                let mut written = 0usize;
                let expected_tag = nyxia_hle::local_user_profile().gamertag;
                let tag_ok = unsafe {
                    win64_xuser_get_gamertag(
                        user_handle,
                        0,
                        tag_buf.len(),
                        tag_buf.as_mut_ptr(),
                        &mut written,
                    )
                } == S_OK
                    && written > 0
                    && tag_buf[..written - 1] == *expected_tag.as_bytes();
                user_ok = dev_ok && tag_ok;
                let _ = win64_xuser_close_handle(user_handle);
            }
            let _ = win64_xtask_queue_close_handle(queue);
        }
    }

    // 2. DirectStorage readback from nyxia-bench.szvd (assets/gdk_stream.bin)
    #[repr(C)]
    struct ComObject<V> {
        lp_vtbl: *const V,
    }
    let mut dstorage_ok = false;
    let exports = KernelContext::default_exports();
    if let Some(get_factory_addr) = exports.resolve(
        "dstorage.dll",
        &ImportSymbol::Name {
            name: "DStorageGetFactory".into(),
            hint: 0,
        },
    ) {
        if let Some(set_cfg_addr) = exports.resolve(
            "dstorage.dll",
            &ImportSymbol::Name {
                name: "DStorageSetConfiguration".into(),
                hint: 0,
            },
        ) {
            let dstorage_set_cfg: nyxia_guest_fn_ptr!(
                unsafe extern "win64" fn(*const DStorageConfiguration) -> i32
            ) = unsafe { std::mem::transmute(set_cfg_addr) };
            let cfg = DStorageConfiguration::default();
            unsafe {
                let _ = dstorage_set_cfg(&cfg);
            }
        }
        let dstorage_get_factory: nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(*const u8, *mut *mut c_void) -> i32
        ) = unsafe { std::mem::transmute(get_factory_addr) };
        let mut factory_ptr: *mut c_void = std::ptr::null_mut();
        if unsafe { dstorage_get_factory(std::ptr::null(), &mut factory_ptr) } == S_OK
            && !factory_ptr.is_null()
        {
            let factory = unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryVtbl>) };
            let factory_vtbl = unsafe { &*factory.lp_vtbl };
            let path_w: Vec<u16> = "D:\\assets\\gdk_stream.bin\0".encode_utf16().collect();
            let mut file_ptr: *mut c_void = std::ptr::null_mut();
            if unsafe {
                (factory_vtbl.open_file)(
                    factory_ptr,
                    path_w.as_ptr(),
                    std::ptr::null(),
                    &mut file_ptr,
                )
            } == S_OK
                && !file_ptr.is_null()
            {
                let q_desc = DStorageQueueDesc {
                    source_type: DSTORAGE_REQUEST_SOURCE_FILE,
                    capacity: 16,
                    priority: 0,
                    name: std::ptr::null(),
                    device: std::ptr::null_mut(),
                };
                let mut queue_ptr: *mut c_void = std::ptr::null_mut();
                let mut status_ptr: *mut c_void = std::ptr::null_mut();
                let q_ok = unsafe {
                    (factory_vtbl.create_queue)(
                        factory_ptr,
                        &q_desc,
                        std::ptr::null(),
                        &mut queue_ptr,
                    )
                } == S_OK
                    && !queue_ptr.is_null();
                let s_ok = unsafe {
                    (factory_vtbl.create_status_array)(
                        factory_ptr,
                        2,
                        std::ptr::null(),
                        std::ptr::null(),
                        &mut status_ptr,
                    )
                } == S_OK
                    && !status_ptr.is_null();
                if q_ok && s_ok {
                    let expected = build_gdk_stream_payload();
                    let mut guest_buf = vec![0u8; expected.len()];
                    let req = DStorageRequest {
                        options: DStorageRequestOptions::new(
                            DSTORAGE_REQUEST_SOURCE_FILE,
                            DSTORAGE_REQUEST_DESTINATION_MEMORY,
                            0,
                        ),
                        source: DStorageSource {
                            file: DStorageSourceFile {
                                source: file_ptr,
                                offset: 0,
                                size: expected.len() as u32,
                            },
                        },
                        destination: DStorageDestination {
                            memory: DStorageDestinationMemory {
                                buffer: guest_buf.as_mut_ptr() as *mut c_void,
                                size: expected.len() as u32,
                            },
                        },
                        uncompressed_size: expected.len() as u32,
                        cancellation_tag: 0x52,
                        name: std::ptr::null(),
                    };
                    let queue = unsafe { &*(queue_ptr as *const ComObject<IDStorageQueueVtbl>) };
                    let queue_vtbl = unsafe { &*queue.lp_vtbl };
                    let status =
                        unsafe { &*(status_ptr as *const ComObject<IDStorageStatusArrayVtbl>) };
                    let status_vtbl = unsafe { &*status.lp_vtbl };
                    unsafe {
                        (queue_vtbl.enqueue_request)(queue_ptr, &req);
                        (queue_vtbl.enqueue_status)(queue_ptr, status_ptr, 0);
                        (queue_vtbl.submit)(queue_ptr);
                        if (status_vtbl.is_complete)(status_ptr, 0)
                            && (status_vtbl.get_hresult)(status_ptr, 0) == S_OK
                        {
                            dstorage_ok = guest_buf == expected;
                        }
                        (status_vtbl.release)(status_ptr);
                        (queue_vtbl.release)(queue_ptr);
                    }
                }
                let file = unsafe { &*(file_ptr as *const ComObject<IDStorageFileVtbl>) };
                let file_vtbl = unsafe { &*file.lp_vtbl };
                unsafe {
                    (file_vtbl.release)(file_ptr);
                }
            }
            unsafe {
                (factory_vtbl.release)(factory_ptr);
            }
        }
    }

    // 3. XAudio2 deterministic stereo PCM16 chord -> RingBufferAudio
    let mut xaudio_ok = false;
    let mut audio_peak = 0.0f32;
    if let Some(create_addr) = exports.resolve(
        "xaudio2_9.dll",
        &ImportSymbol::Name {
            name: "XAudio2Create".into(),
            hint: 0,
        },
    ) {
        let xaudio2_create: nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(*mut *mut c_void, u32, u32) -> i32
        ) = unsafe { std::mem::transmute(create_addr) };
        let mut xa2_ptr: *mut c_void = std::ptr::null_mut();
        if unsafe { xaudio2_create(&mut xa2_ptr, 0, 0) } == S_OK && !xa2_ptr.is_null() {
            let xa2 = unsafe { &*(xa2_ptr as *const ComObject<IXAudio2Vtbl>) };
            let vtbl = unsafe { &*xa2.lp_vtbl };
            let mut master_ptr: *mut c_void = std::ptr::null_mut();
            if unsafe {
                (vtbl.create_mastering_voice)(
                    xa2_ptr,
                    &mut master_ptr,
                    2,
                    48_000,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                )
            } == S_OK
                && !master_ptr.is_null()
            {
                let fmt_pcm16 = WaveFormatEx {
                    w_format_tag: WAVE_FORMAT_PCM,
                    n_channels: 2,
                    n_samples_per_sec: 48_000,
                    n_avg_bytes_per_sec: 48_000 * 4,
                    n_block_align: 4,
                    w_bits_per_sample: 16,
                    cb_size: 0,
                };
                let mut src_ptr: *mut c_void = std::ptr::null_mut();
                if unsafe {
                    (vtbl.create_source_voice)(
                        xa2_ptr,
                        &mut src_ptr,
                        &fmt_pcm16,
                        0,
                        2.0,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                    )
                } == S_OK
                    && !src_ptr.is_null()
                {
                    let mut pcm16 = Vec::with_capacity(512 * 2);
                    for i in 0..512usize {
                        let t = i as f32 / 48_000.0;
                        let s_l = ((t * 440.0 * std::f32::consts::TAU).sin() * 0.45
                            + (t * 659.25 * std::f32::consts::TAU).sin() * 0.35)
                            * 24_000.0;
                        let s_r = ((t * 554.37 * std::f32::consts::TAU).sin() * 0.45
                            + (t * 659.25 * std::f32::consts::TAU).sin() * 0.35)
                            * 24_000.0;
                        pcm16.push(s_l.round() as i16);
                        pcm16.push(s_r.round() as i16);
                    }
                    let pcm_bytes: Vec<u8> = pcm16.iter().flat_map(|s| s.to_le_bytes()).collect();
                    let buf = XAudio2Buffer {
                        flags: 0,
                        audio_bytes: pcm_bytes.len() as u32,
                        p_audio_data: pcm_bytes.as_ptr(),
                        play_begin: 0,
                        play_length: 0,
                        loop_begin: 0,
                        loop_length: 0,
                        loop_count: 0,
                        p_context: std::ptr::null_mut(),
                    };
                    let src = unsafe { &*(src_ptr as *const ComObject<IXAudio2SourceVoiceVtbl>) };
                    let src_vtbl = unsafe { &*src.lp_vtbl };
                    unsafe {
                        let _ = (src_vtbl.submit_source_buffer)(src_ptr, &buf, std::ptr::null());
                        let _ = (src_vtbl.start)(src_ptr, 0, 0);
                        (src_vtbl.base.destroy_voice)(src_ptr);
                    }
                    let mut drained = vec![0.0f32; 512 * 2];
                    let count = ctx.audio().drain_pcm_f32(&mut drained);
                    if count > 0 {
                        audio_peak = drained[..count]
                            .iter()
                            .fold(0.0f32, |acc, &v| acc.max(v.abs()))
                            .clamp(0.0, 1.0);
                        xaudio_ok = audio_peak > 0.05;
                    }
                }
                let master =
                    unsafe { &*(master_ptr as *const ComObject<IXAudio2MasteringVoiceVtbl>) };
                let master_vtbl = unsafe { &*master.lp_vtbl };
                unsafe {
                    (master_vtbl.base.destroy_voice)(master_ptr);
                }
            }
            unsafe {
                (vtbl.release)(xa2_ptr);
            }
        }
    }

    XboxGdkDiagResult {
        user_ok,
        task_ok,
        dstorage_ok,
        xaudio_ok,
        audio_peak,
    }
}

pub(super) fn exercise_io_diagnostics(vfs_ok: bool) -> f32 {
    let mut peak = 0.75f32;
    if let Ok(audio) = RingBufferAudio::new(48_000, 2, 2048) {
        let mut samples = [0.0f32; 256];
        for (i, s) in samples.iter_mut().enumerate() {
            let phase = (i as f32) * (440.0 * std::f32::consts::TAU / 48_000.0);
            *s = phase.sin() * 0.8;
        }
        let _ = audio.submit_pcm_f32(&samples);
        let mut drained = [0.0f32; 256];
        let count = audio.drain_pcm_f32(&mut drained);
        if count > 0 {
            peak = drained
                .iter()
                .fold(0.0f32, |acc, &v| acc.max(v.abs()))
                .clamp(0.1, 1.0);
        }
    }
    if !vfs_ok {
        peak *= 0.5;
    }
    peak
}

/// Return `true` when validation was requested and `VK_LAYER_KHRONOS_validation`
/// is actually installed on the host Vulkan loader.
pub(super) fn is_validation_layer_active(
    vk_ctx: &GantryContext,
    validation_requested: bool,
) -> bool {
    validation_requested
        && unsafe { vk_ctx.entry.enumerate_instance_layer_properties() }
            .map(|layers| {
                layers.iter().any(|layer| {
                    // SAFETY: Vulkan guarantees `layer_name` is a NUL-terminated C string.
                    unsafe { std::ffi::CStr::from_ptr(layer.layer_name.as_ptr()) }.to_string_lossy()
                        == "VK_LAYER_KHRONOS_validation"
                })
            })
            .unwrap_or(false)
}

pub(super) fn normalize_stick_y(thumb_ly: i16) -> f32 {
    let y = -(thumb_ly as f32) / 32768.0;
    if y == 0.0 { 0.0 } else { y }
}

pub(super) fn compute_frame_timing_stats(frame_times_ms: &[f64]) -> (f64, f64, f64, f64) {
    if frame_times_ms.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut sorted: Vec<f64> = frame_times_ms
        .iter()
        .copied()
        .map(|v| v.max(1e-6))
        .collect();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let median_ms = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };
    let p95_idx = ((0.95 * n as f64).ceil() as usize)
        .saturating_sub(1)
        .min(n - 1);
    let p95_ms = sorted[p95_idx];
    let avg_ms = sorted.iter().sum::<f64>() / n as f64;
    let uncapped_fps = 1000.0 / median_ms.max(1e-6);
    (median_ms, p95_ms, avg_ms, uncapped_fps)
}
