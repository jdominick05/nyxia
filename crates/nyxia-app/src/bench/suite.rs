use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context as AnyhowContext, Result, anyhow, ensure};
use gantry_host::context::{Context as GantryContext, validation_errors};
use gantry_host::vkhost::VkHost;
use gantry_host_api::HostGpu;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, CommandListKind, DispatchArgs, RootConstants, RootDescriptor,
    SubmitDesc,
};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use nyxia_d3d12::shader::ShaderCache;
use nyxia_os::GamepadState;

use crate::gpu_upscale::{GpuUpscaleParams, GpuUpscalePipelines};
use crate::headless_png::encode_rgba_png;
use crate::library::encode_hex;
use crate::upscale::{Fsr4Tier, Halton23, UpscalerBackend, UpscalerQuality};

use super::diagnostics::{
    compute_frame_timing_stats, exercise_io_diagnostics, exercise_xbox_gdk_diagnostics,
    fill_srv_payload_for_page, is_validation_layer_active, open_bench_vfs,
};
use super::runner::{DxilSm66Runner, create_page_pipeline};
use super::types::{
    BENCH_HEIGHT, BENCH_WIDTH, BenchFeaturesReport, BenchPage, BenchPageReport, BenchSuiteReport,
};

/// Run the full 9-page (or single-page) benchmark suite on Gantry `VkHost`,
/// optionally dumping PNGs into `dump_dir`, and returning a privacy-safe [`BenchSuiteReport`].
pub fn run_bench_suite(
    pages: &[BenchPage],
    frames_per_page: u64,
    warmup_frames: Option<u64>,
    device: Option<usize>,
    validation: bool,
    dump_dir: Option<&Path>,
    upscaler_backend: UpscalerBackend,
    upscaler_quality: UpscalerQuality,
    workload_level: u32,
) -> Result<BenchSuiteReport> {
    ensure!(
        !pages.is_empty(),
        "at least one bench page must be selected"
    );
    let frames_per_page = frames_per_page.max(1);
    let requested_warmup = warmup_frames.unwrap_or(if frames_per_page > 1 { 10 } else { 0 });
    let (vfs, vfs_ok) = open_bench_vfs()?;

    let vk_ctx = GantryContext::new(validation, device, None)
        .map_err(|e| anyhow!("Vulkan 1.3 initialization failed: {e}"))?;
    let validation_active = is_validation_layer_active(&vk_ctx, validation);
    let host: Arc<dyn HostGpu> =
        Arc::new(VkHost::new(vk_ctx).map_err(|e| anyhow!("Gantry VkHost creation failed: {e}"))?);

    let adapter = host.adapter_info();
    let dev = host.device_info();
    let features = host.features();
    let (fsr4_tier, fsr4_label) =
        Fsr4Tier::classify_with_pci(&adapter.name, adapter.vendor_id, adapter.device_id);

    let cache = ShaderCache::new();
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

    let audio_peak = exercise_io_diagnostics(vfs_ok);
    let gdk_diag = exercise_xbox_gdk_diagnostics(&vfs);
    let mut fence_val = 0u64;
    let mut initialized_res = false;
    #[allow(unused_assignments)]
    let mut color_state = ResourceState::Common;
    let mut depth_state = ResourceState::Common;
    let mut mv_state = ResourceState::Common;
    let mut page_reports = Vec::with_capacity(pages.len());

    if let Some(dir) = dump_dir {
        fs::create_dir_all(dir).with_context(|| format!("create dump dir {}", dir.display()))?;
    }

    for &page in pages {
        let page_baseline_errs = validation_errors();
        let mut final_rgba = Vec::new();
        let page_warmup = if page == BenchPage::Fsr4Fg && requested_warmup == 0 {
            1
        } else {
            requested_warmup
        };
        let dispatch_frames = page_warmup + frames_per_page;
        let mut frame_times_ms = Vec::with_capacity(frames_per_page as usize);
        let (rw, rh) = if page == BenchPage::DxilSm66 {
            let mut sm66 = DxilSm66Runner::new(&host, &vfs)?;
            for f_idx in 0..dispatch_frames {
                let frame_started = (f_idx >= page_warmup).then(Instant::now);
                sm66.render_frame(
                    BENCH_WIDTH,
                    BENCH_HEIGHT,
                    workload_level.max(1),
                    f_idx,
                    &mut final_rgba,
                )?;
                if let Some(t0) = frame_started {
                    frame_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
            }
            (BENCH_WIDTH, BENCH_HEIGHT)
        } else {
            let pipe = create_page_pipeline(&host, &cache, &vfs, page)?;
            gpu_upscale.reset();
            let use_gpu_upscale = (page == BenchPage::Temporal
                && upscaler_backend != UpscalerBackend::Off)
                || page == BenchPage::Fsr4Fg;
            let [rw, rh] = if use_gpu_upscale {
                upscaler_quality.render_size([BENCH_WIDTH, BENCH_HEIGHT])
            } else {
                [BENCH_WIDTH, BENCH_HEIGHT]
            };
            let r_pixels = (rw as u64) * (rh as u64);

            for f_idx in 0..dispatch_frames {
                let frame_started = (f_idx >= page_warmup).then(Instant::now);
                let jitter = if use_gpu_upscale {
                    Halton23::jitter_for_frame(f_idx)
                } else {
                    [0.0, 0.0]
                };

                if pipe.with_srv {
                    let payload = fill_srv_payload_for_page(
                        page,
                        f_idx,
                        jitter,
                        &GamepadState::default(),
                        audio_peak,
                        vfs_ok,
                        &gdk_diag,
                    );
                    let mut mapped = host.map_buffer(srv_upload, 0, payload.len() as u64)?;
                    mapped.write(0, &payload)?;
                    host.unmap_buffer(mapped);
                }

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
                    RootConstants::new(0, &[rw, rh, workload_level.max(1), f_idx as u32]),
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

                let gx = rw.div_ceil(8);
                let gy = rh.div_ceil(8);
                host.dispatch(cmd, DispatchArgs::new(gx, gy, 1))?;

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
                        sharpness: if page == BenchPage::Fsr4Fg {
                            0.15
                        } else {
                            0.35
                        },
                        reset: f_idx == 0,
                        use_fsr4: page == BenchPage::Fsr4Fg
                            || upscaler_backend == UpscalerBackend::Fsr4,
                        fsr4_tier,
                    };
                    if page == BenchPage::Fsr4Fg {
                        gpu_upscale.record_fsr4_fg_split(&host, cmd, color_uav, mv_uav, &params)?;
                    } else {
                        gpu_upscale
                            .record_temporal_upscale(&host, cmd, color_uav, mv_uav, &params)?;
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

                final_rgba.resize(out_bytes as usize, 0);
                {
                    let mut mapped = host.map_buffer(color_rb, 0, out_bytes)?;
                    mapped.read(0, &mut final_rgba)?;
                    host.unmap_buffer(mapped);
                }
                if let Some(t0) = frame_started {
                    frame_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
            }
            (rw, rh)
        };

        let (median_frame_ms, p95_frame_ms, avg_frame_ms, uncapped_fps) =
            compute_frame_timing_stats(&frame_times_ms);
        let page_val_errs = validation_errors().saturating_sub(page_baseline_errs);
        let blake3_hex = encode_hex(blake3::hash(&final_rgba).as_bytes());

        let png_filename = if let Some(dir) = dump_dir {
            let name = page.png_filename();
            let png_bytes =
                encode_rgba_png(BENCH_WIDTH as usize, BENCH_HEIGHT as usize, &final_rgba)?;
            fs::write(dir.join(name), png_bytes)?;
            Some(name.to_string())
        } else {
            None
        };

        let status = if page_val_errs == 0 {
            "PASS".to_string()
        } else {
            "FAIL".to_string()
        };

        page_reports.push(BenchPageReport {
            page: page.id().to_string(),
            status,
            render_size: [rw, rh],
            display_size: [BENCH_WIDTH, BENCH_HEIGHT],
            frames: frames_per_page,
            warmup_frames: page_warmup,
            median_frame_ms,
            p95_frame_ms,
            avg_frame_ms,
            uncapped_fps,
            validation_errors: page_val_errs,
            readback_blake3: blake3_hex,
            png_filename,
        });
    }

    Ok(BenchSuiteReport {
        schema_version: 1,
        nyxia_version: crate::version::full_version_string(),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        adapter_name: adapter.name.clone(),
        vendor_id: adapter.vendor_id,
        device_id: adapter.device_id,
        api_version: format!("{}.{}", dev.api_version.0, dev.api_version.1),
        driver_version: format!("{}.{}", dev.driver_version.0, dev.driver_version.1),
        validation_requested: validation,
        validation_active,
        features: BenchFeaturesReport {
            timeline_fences: features.timeline_fences,
            dynamic_rendering: features.dynamic_rendering,
            descriptor_buffers: features.descriptor_buffers,
            mesh_shaders: features.mesh_shaders,
            placed_resources: features.placed_resources,
            fsr4_tier: fsr4_label.to_string(),
        },
        pages: page_reports,
    })
}

/// CLI entry point for `--bench`.
pub fn run_bench_cli(
    page_arg: &str,
    frames: u64,
    warmup: Option<u64>,
    device: Option<usize>,
    validation: bool,
    dump_dir: Option<&Path>,
    json_report: Option<&Path>,
) -> Result<()> {
    let pages: Vec<BenchPage> = if page_arg.eq_ignore_ascii_case("all") {
        BenchPage::ALL.to_vec()
    } else {
        vec![BenchPage::from_cli_str(page_arg)?]
    };

    let report = run_bench_suite(
        &pages,
        frames,
        warmup,
        device,
        validation,
        dump_dir,
        UpscalerBackend::BuiltInTemporal,
        UpscalerQuality::Quality,
        4,
    )?;

    if let Some(json_path) = json_report {
        if let Some(parent) = json_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let pretty = serde_json::to_string_pretty(&report)?;
        fs::write(json_path, pretty)?;
    }

    for p in &report.pages {
        println!(
            "nyxia bench {}: page={} | render={}x{} | display={}x{} | warmup={} | frames={} | median_ms={:.2} | p95_ms={:.2} | avg_ms={:.2} | fps={:.1} | validation_active={} | validation_errors={} | blake3={}",
            p.status,
            p.page,
            p.render_size[0],
            p.render_size[1],
            p.display_size[0],
            p.display_size[1],
            p.warmup_frames,
            p.frames,
            p.median_frame_ms,
            p.p95_frame_ms,
            p.avg_frame_ms,
            p.uncapped_fps,
            report.validation_active,
            p.validation_errors,
            &p.readback_blake3[..12],
        );
    }

    let failed = report
        .pages
        .iter()
        .filter(|p| p.status != "PASS" || p.validation_errors > 0)
        .count();
    ensure!(
        failed == 0,
        "nyxia bench failed: {failed} page(s) failed or reported Vulkan validation errors"
    );
    Ok(())
}
