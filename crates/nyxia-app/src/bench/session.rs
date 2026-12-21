use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use gantry_host::context::{Context as GantryContext, validation_errors};
use gantry_host::vkhost::VkHost;
use gantry_host_api::HostGpu;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, CommandListKind, DispatchArgs, RootConstants, RootDescriptor,
    SubmitDesc,
};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use nyxia_d3d12::shader::ShaderCache;
use nyxia_d3d12::{FrameSink, PresentedFrame};
use nyxia_os::{HostAudio, RingBufferAudio, VirtualInput, default_clock};

use crate::gpu_upscale::{GpuUpscaleParams, GpuUpscalePipelines};
use crate::runtime::RuntimeState;
use crate::upscale::{Fsr4Tier, Halton23, UpscalerBackend};

use super::diagnostics::{
    exercise_io_diagnostics, exercise_xbox_gdk_diagnostics, fill_srv_payload_for_page,
    is_validation_layer_active, open_bench_vfs,
};
use super::runner::{DxilSm66Runner, create_page_pipeline};
use super::types::{BENCH_HEIGHT, BENCH_WIDTH, BenchPage, BenchSessionSettings};

/// Pleasant stereo harmonic synthesizer for Page 5 (`5: I/O & Audio`).
struct Page5AudioSynth {
    phase_a: f32,
    phase_b: f32,
    env_phase: f32,
    beep_phase: f32,
    beep_frames_left: usize,
    scratch: Vec<f32>,
}

impl Page5AudioSynth {
    fn new() -> Self {
        Self {
            phase_a: 0.0,
            phase_b: 0.0,
            env_phase: 0.0,
            beep_phase: 0.0,
            beep_frames_left: 0,
            scratch: Vec::with_capacity(4096),
        }
    }

    fn trigger_beep(&mut self, sample_rate: u32) {
        self.beep_frames_left = (sample_rate / 12) as usize;
    }

    fn pump(&mut self, ring: &RingBufferAudio) -> f32 {
        const TARGET_BUFFERED_SAMPLES: usize = 3840; // ~40 ms stereo @ 48 kHz
        let sr = ring.sample_rate_hz().max(1) as f32;
        let buffered = ring.metrics().buffered_samples;
        let needed_frames = TARGET_BUFFERED_SAMPLES.saturating_sub(buffered) / 2;
        if needed_frames == 0 {
            return 0.35;
        }

        let inc_a = std::f32::consts::TAU * 440.0 / sr;
        let inc_b = std::f32::consts::TAU * 554.37 / sr;
        let inc_env = std::f32::consts::TAU * 1.5 / sr;
        let inc_beep = std::f32::consts::TAU * 660.0 / sr;

        self.scratch.clear();
        self.scratch.reserve(needed_frames * 2);
        let mut peak = 0.0f32;

        for _ in 0..needed_frames {
            let env = 0.65 + 0.35 * self.env_phase.sin();
            let chime = (self.phase_a.sin() * 0.65 + self.phase_b.sin() * 0.35) * 0.18 * env;
            let beep = if self.beep_frames_left > 0 {
                self.beep_frames_left -= 1;
                self.beep_phase.sin() * 0.16
            } else {
                0.0
            };
            let left = (chime + beep).clamp(-0.9, 0.9);
            let right = (chime * 0.95 + beep).clamp(-0.9, 0.9);
            peak = peak.max(left.abs()).max(right.abs());
            self.scratch.push(left);
            self.scratch.push(right);

            self.phase_a = (self.phase_a + inc_a) % std::f32::consts::TAU;
            self.phase_b = (self.phase_b + inc_b) % std::f32::consts::TAU;
            self.env_phase = (self.env_phase + inc_env) % std::f32::consts::TAU;
            self.beep_phase = (self.beep_phase + inc_beep) % std::f32::consts::TAU;
        }

        let _ = ring.submit_pcm_f32(&self.scratch);
        (peak * 3.0).clamp(0.15, 1.0)
    }
}

/// Interactive background session thread for `Nyxia Capability Bench`.
#[allow(clippy::too_many_arguments)]
pub fn run_bench_session_thread(
    device: Option<usize>,
    validation: bool,
    frame_sink: Arc<FrameSink>,
    input_target: Arc<Mutex<Option<Arc<VirtualInput>>>>,
    logs: Arc<Mutex<Vec<String>>>,
    state: Arc<Mutex<RuntimeState>>,
    val_errs: Arc<AtomicUsize>,
    settings: Arc<Mutex<BenchSessionSettings>>,
    pause_flag: Arc<AtomicBool>,
    audio_ring: Option<Arc<RingBufferAudio>>,
) {
    let baseline = validation_errors();
    let res = run_bench_session_inner(
        device,
        validation,
        &frame_sink,
        &input_target,
        &logs,
        &state,
        &settings,
        &pause_flag,
        audio_ring.as_deref(),
    );
    let errs = validation_errors().saturating_sub(baseline);
    val_errs.store(errs, Ordering::Release);

    if let Err(err) = res {
        logs.lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(format!("Bench session error: {err:#}"));
        *state.lock().unwrap_or_else(|p| p.into_inner()) = RuntimeState::Failed(format!("{err:#}"));
    } else {
        *state.lock().unwrap_or_else(|p| p.into_inner()) = RuntimeState::Stopped;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_bench_session_inner(
    device: Option<usize>,
    validation: bool,
    frame_sink: &Arc<FrameSink>,
    input_target: &Arc<Mutex<Option<Arc<VirtualInput>>>>,
    logs: &Arc<Mutex<Vec<String>>>,
    state: &Arc<Mutex<RuntimeState>>,
    settings: &Arc<Mutex<BenchSessionSettings>>,
    pause_flag: &Arc<AtomicBool>,
    audio_ring: Option<&RingBufferAudio>,
) -> Result<()> {
    let push_log = |msg: String| {
        let mut g = logs.lock().unwrap_or_else(|p| p.into_inner());
        if g.len() > 200 {
            g.remove(0);
        }
        g.push(msg);
    };

    let (vfs, vfs_ok) = open_bench_vfs()?;
    push_log(format!(
        "Loaded nyxia-bench.szvd (BLAKE3 verify={})",
        if vfs_ok { "PASS" } else { "FAIL" }
    ));

    let vk_ctx = GantryContext::new(validation, device, None)
        .map_err(|e| anyhow!("Vulkan 1.3 initialization failed: {e}"))?;
    let validation_active = is_validation_layer_active(&vk_ctx, validation);
    let host: Arc<dyn HostGpu> =
        Arc::new(VkHost::new(vk_ctx).map_err(|e| anyhow!("Gantry VkHost creation failed: {e}"))?);
    let adapter_name = host.adapter_info().name.clone();
    push_log(format!(
        "GPU adapter ready: {adapter_name} (validation={})",
        if validation_active {
            "active"
        } else {
            "inactive"
        }
    ));
    *state.lock().unwrap_or_else(|p| p.into_inner()) = RuntimeState::Running { adapter_name };

    let vinput = Arc::new(VirtualInput::new());
    *input_target.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::clone(&vinput));

    let cache = ShaderCache::new();
    let mut pipelines = Vec::with_capacity(BenchPage::ALL.len());
    for &p in &BenchPage::ALL {
        if p != BenchPage::DxilSm66 {
            pipelines.push((p, create_page_pipeline(&host, &cache, &vfs, p)?));
        }
    }
    let mut sm66_runner = DxilSm66Runner::new(&host, &vfs)?;
    let fsr4_tier = {
        let adapter = host.adapter_info();
        Fsr4Tier::classify_with_pci(&adapter.name, adapter.vendor_id, adapter.device_id).0
    };

    let max_pixels = (BENCH_WIDTH as u64) * (BENCH_HEIGHT as u64);
    let uav_usage = BufferUsage {
        copy_source: true,
        shader_read: true,
        unordered_access: true,
        ..BufferUsage::NONE
    };
    let color_uav = host.create_buffer(
        &BufferDesc::new(max_pixels * 4, uav_usage).in_memory(MemoryClass::Device),
    )?;
    let depth_uav = host.create_buffer(
        &BufferDesc::new(max_pixels * 4, uav_usage).in_memory(MemoryClass::Device),
    )?;
    let mv_uav = host.create_buffer(
        &BufferDesc::new(max_pixels * 8, uav_usage).in_memory(MemoryClass::Device),
    )?;
    let srv_size = 2048u64;
    let srv_upload = host.create_buffer(
        &BufferDesc::new(
            srv_size,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    let srv_buf = host.create_buffer(
        &BufferDesc::new(
            srv_size,
            BufferUsage {
                copy_dest: true,
                shader_read: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Device),
    )?;
    let color_rb = host.create_buffer(
        &BufferDesc::new(max_pixels * 4, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let mut gpu_upscale = GpuUpscalePipelines::new(&host, BENCH_WIDTH, BENCH_HEIGHT)?;
    let cmd = host.create_command_list(CommandListKind::Compute)?;
    let fence = host.create_fence(0)?;

    let clock = default_clock();
    let started = Instant::now();
    let base_audio_peak = exercise_io_diagnostics(vfs_ok);
    let gdk_diag = exercise_xbox_gdk_diagnostics(&vfs);
    let mut audio_synth = Page5AudioSynth::new();
    let mut prev_page = settings
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .active_page;
    let mut active_backend = settings.lock().unwrap_or_else(|p| p.into_inner()).backend;
    let mut active_quality = settings.lock().unwrap_or_else(|p| p.into_inner()).quality;
    let mut frame_idx = 0u64;
    let mut fence_val = 0u64;
    let mut initialized_res = false;
    let mut color_state = ResourceState::Common;
    let mut depth_state = ResourceState::Common;
    let mut mv_state = ResourceState::Common;
    let mut next_deadline_ns = clock.now_nanos();
    let mut prev_buttons = 0u32;
    let mut prev_triggers_active = false;

    while !frame_sink.is_stop_requested() {
        if pause_flag.load(Ordering::Acquire) {
            if let Some(ring) = audio_ring {
                ring.clear();
            }
            std::thread::sleep(Duration::from_millis(25));
            continue;
        }

        let gp = vinput.gamepad_state(0).unwrap_or_default();
        let newly_pressed = gp.buttons & !prev_buttons;
        prev_buttons = gp.buttons;
        let triggers_active = gp.left_trigger > 32 || gp.right_trigger > 32;
        let trigger_rising = triggers_active && !prev_triggers_active;
        prev_triggers_active = triggers_active;

        {
            let mut s = settings.lock().unwrap_or_else(|p| p.into_inner());
            if newly_pressed & 0x0004 != 0 {
                // D-pad Left -> decrease workload
                s.workload_level = s.workload_level.saturating_sub(1).max(1);
            }
            if newly_pressed & 0x0008 != 0 {
                // D-pad Right -> increase workload
                s.workload_level = (s.workload_level + 1).min(16);
            }
        }

        let cfg = settings.lock().unwrap_or_else(|p| p.into_inner()).clone();
        let page = cfg.active_page;
        let mut need_reset = frame_idx == 0;
        if cfg.backend != active_backend {
            active_backend = cfg.backend;
            need_reset = true;
        }
        if cfg.quality != active_quality {
            active_quality = cfg.quality;
            need_reset = true;
        }
        if page != prev_page {
            need_reset = true;
        }
        if need_reset {
            gpu_upscale.reset();
        }
        let audio_peak = if let Some(ring) = audio_ring {
            if page == BenchPage::Io {
                if newly_pressed != 0 || trigger_rising {
                    audio_synth.trigger_beep(ring.sample_rate_hz());
                }
                audio_synth.pump(ring)
            } else {
                if prev_page == BenchPage::Io {
                    ring.clear();
                }
                base_audio_peak
            }
        } else {
            base_audio_peak
        };
        prev_page = page;
        let display_rgba = if page == BenchPage::DxilSm66 {
            let mut out = Vec::new();
            sm66_runner.render_frame(
                BENCH_WIDTH,
                BENCH_HEIGHT,
                cfg.workload_level.max(1),
                frame_idx,
                &mut out,
            )?;
            out
        } else {
            let pipe = &pipelines
                .iter()
                .find(|(p, _)| *p == page)
                .expect("all non-SM66 pipelines initialized")
                .1;

            let use_gpu_upscale = (page == BenchPage::Temporal
                && cfg.backend != UpscalerBackend::Off)
                || page == BenchPage::Fsr4Fg;
            let [rw, rh] = if use_gpu_upscale {
                cfg.quality.render_size([BENCH_WIDTH, BENCH_HEIGHT])
            } else {
                [BENCH_WIDTH, BENCH_HEIGHT]
            };
            let jitter = if use_gpu_upscale {
                Halton23::jitter_for_frame(frame_idx)
            } else {
                [0.0, 0.0]
            };

            if pipe.with_srv {
                let payload = fill_srv_payload_for_page(
                    page, frame_idx, jitter, &gp, audio_peak, vfs_ok, &gdk_diag,
                );
                let mut mapped = host.map_buffer(srv_upload, 0, payload.len() as u64)?;
                mapped.write(0, &payload)?;
                host.unmap_buffer(mapped);
            }

            let r_pixels = (rw as u64) * (rh as u64);
            host.begin_command_list(cmd)?;
            let mut pre_barriers = Vec::with_capacity(5);
            if !initialized_res {
                pre_barriers.push(Barrier::buffer(
                    color_rb,
                    ResourceState::Common,
                    ResourceState::CopyDest,
                ));
                pre_barriers.push(Barrier::buffer(
                    srv_buf,
                    ResourceState::Common,
                    ResourceState::CopyDest,
                ));
                initialized_res = true;
            } else {
                pre_barriers.push(Barrier::buffer(
                    srv_buf,
                    ResourceState::ShaderResource,
                    ResourceState::CopyDest,
                ));
            }
            if color_state != ResourceState::UnorderedAccess {
                pre_barriers.push(Barrier::buffer(
                    color_uav,
                    color_state,
                    ResourceState::UnorderedAccess,
                ));
            }
            if depth_state != ResourceState::UnorderedAccess {
                pre_barriers.push(Barrier::buffer(
                    depth_uav,
                    depth_state,
                    ResourceState::UnorderedAccess,
                ));
                depth_state = ResourceState::UnorderedAccess;
            }
            if mv_state != ResourceState::UnorderedAccess {
                pre_barriers.push(Barrier::buffer(
                    mv_uav,
                    mv_state,
                    ResourceState::UnorderedAccess,
                ));
                mv_state = ResourceState::UnorderedAccess;
            }
            host.barriers(cmd, &pre_barriers)?;

            if pipe.with_srv {
                host.copy_buffer(
                    cmd,
                    &BufferCopy::new(BufferRange::new(srv_upload, 0, srv_size), srv_buf, 0),
                )?;
            }
            host.barriers(
                cmd,
                &[Barrier::buffer(
                    srv_buf,
                    ResourceState::CopyDest,
                    ResourceState::ShaderResource,
                )],
            )?;

            host.bind_compute_pipeline(cmd, pipe.pso)?;
            host.set_root_constants(
                cmd,
                RootConstants::new(0, &[rw, rh, cfg.workload_level.max(1), frame_idx as u32]),
            )?;
            host.set_root_descriptor(
                cmd,
                RootDescriptor {
                    parameter: 1,
                    address: host.buffer_address(color_uav)?,
                    size: max_pixels * 4,
                },
            )?;
            if pipe.extra_uavs >= 2 {
                host.set_root_descriptor(
                    cmd,
                    RootDescriptor {
                        parameter: 2,
                        address: host.buffer_address(depth_uav)?,
                        size: max_pixels * 4,
                    },
                )?;
                host.set_root_descriptor(
                    cmd,
                    RootDescriptor {
                        parameter: 3,
                        address: host.buffer_address(mv_uav)?,
                        size: max_pixels * 8,
                    },
                )?;
            }
            if pipe.with_srv {
                let srv_slot = 2 + pipe.extra_uavs as u32;
                host.set_root_descriptor(
                    cmd,
                    RootDescriptor {
                        parameter: srv_slot,
                        address: host.buffer_address(srv_buf)?,
                        size: srv_size,
                    },
                )?;
            }

            host.dispatch(cmd, DispatchArgs::new(rw.div_ceil(8), rh.div_ceil(8), 1))?;
            let out_bytes = if use_gpu_upscale {
                host.barriers(
                    cmd,
                    &[
                        Barrier::buffer(
                            color_uav,
                            ResourceState::UnorderedAccess,
                            ResourceState::ShaderResource,
                        ),
                        Barrier::buffer(
                            mv_uav,
                            ResourceState::UnorderedAccess,
                            ResourceState::ShaderResource,
                        ),
                    ],
                )?;
                color_state = ResourceState::ShaderResource;
                mv_state = ResourceState::ShaderResource;

                let params = GpuUpscaleParams {
                    render_size: [rw, rh],
                    display_size: [BENCH_WIDTH, BENCH_HEIGHT],
                    jitter_px: jitter,
                    sharpness: cfg.sharpness,
                    reset: need_reset,
                    use_fsr4: page == BenchPage::Fsr4Fg || cfg.backend == UpscalerBackend::Fsr4,
                    fsr4_tier,
                };
                if page == BenchPage::Fsr4Fg {
                    gpu_upscale.record_fsr4_fg_split(&host, cmd, color_uav, mv_uav, &params)?;
                } else {
                    gpu_upscale.record_temporal_upscale(&host, cmd, color_uav, mv_uav, &params)?;
                }
                host.copy_buffer(
                    cmd,
                    &BufferCopy::new(
                        BufferRange::new(gpu_upscale.final_display_uav, 0, max_pixels * 4),
                        color_rb,
                        0,
                    ),
                )?;
                max_pixels * 4
            } else {
                host.barriers(
                    cmd,
                    &[Barrier::buffer(
                        color_uav,
                        ResourceState::UnorderedAccess,
                        ResourceState::CopySource,
                    )],
                )?;
                color_state = ResourceState::CopySource;
                host.copy_buffer(
                    cmd,
                    &BufferCopy::new(BufferRange::new(color_uav, 0, r_pixels * 4), color_rb, 0),
                )?;
                r_pixels * 4
            };
            host.end_command_list(cmd)?;

            fence_val += 1;
            host.submit(&SubmitDesc::new(&[cmd]).signalling(fence, fence_val))?;
            host.wait_fence(fence, fence_val, Some(5_000_000_000))?;

            let mut display_rgba = vec![0u8; out_bytes as usize];
            {
                let mut mapped = host.map_buffer(color_rb, 0, out_bytes)?;
                mapped.read(0, &mut display_rgba)?;
                host.unmap_buffer(mapped);
            }
            display_rgba
        };

        frame_sink.publish(PresentedFrame {
            frame_index: frame_idx + 1,
            width: BENCH_WIDTH,
            height: BENCH_HEIGHT,
            rgba8: display_rgba,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        });
        frame_idx += 1;

        let interval_ns = cfg.frame_cap.target_interval_ns();
        if interval_ns > 0 {
            next_deadline_ns += interval_ns;
            let now_ns = clock.now_nanos();
            if next_deadline_ns > now_ns {
                std::thread::sleep(Duration::from_nanos(next_deadline_ns - now_ns));
            } else {
                next_deadline_ns = now_ns;
            }
        }
    }

    Ok(())
}
