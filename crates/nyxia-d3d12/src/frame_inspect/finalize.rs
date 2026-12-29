//! End-of-frame capture finalization: buffer readbacks, patch stats, PNG export, and JSON write.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use gantry_host_api::command::{BufferCopy, BufferRange, CommandListKind, Offset3, SubmitDesc};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use gantry_host_api::{BufferId, HostGpu, TextureId};

use crate::dxgi::{StagingReadback, compute_readback_layout};
use crate::resource::{ResourceHandle, ResourceInner};
use crate::trace::opaque_texture_id;
use crate::types::D3D12_RESOURCE_DIMENSION_TEXTURE2D;

use super::boundary::finalize_boundary_samples;
use super::config::{
    FrameInspectConfig, MAX_BUFFER_READ_BYTES, MAX_BUFFER_READ_WORDS, MAX_BUFFER_SAMPLES,
};
use super::decode::{
    DecodedStats, FormatClass, IntegerStats, convert_raw_to_export_rgba8, decode_region_stats,
    format_token, inspect_format_spec, merge_depth_stats, merge_integer_stats,
    sample_patch_regions,
};
use super::graph::{
    BufferSampleReport, DescriptorSlotSampleReport, FrameInspectReport, PassRecord,
    PatchSampleReport, TargetReport, build_producer_consumer_graph, serialize_report_json,
};
use super::harvest::{ActiveCapture, CapturedTexture};
use super::indirect::finalize_indirect_captures;
use super::png::{encode_rgba_png, estimate_rgba_png_bytes};
use super::registry::{REGISTRIES, host_key, registries};
use super::state::compute_skip_counter_deltas;

fn target_role(t: &CapturedTexture) -> &'static str {
    if t.is_presented {
        "presented"
    } else if t.is_depth {
        "depth"
    } else {
        match inspect_format_spec(t.format).map(|s| s.class) {
            Some(FormatClass::HdrFloat) => "hdr_color",
            Some(FormatClass::Integer) => "integer",
            _ => "color",
        }
    }
}

fn png_priority_key(t: &CapturedTexture) -> (u8, std::cmp::Reverse<u64>, u64) {
    let tier = if t.is_presented {
        0
    } else if t.is_depth {
        1
    } else if matches!(
        inspect_format_spec(t.format).map(|s| s.class),
        Some(FormatClass::HdrFloat | FormatClass::Integer)
    ) {
        // Packed lighting/radiance UAVs (integer or HDR float) share the HDR tier so they are
        // never starved by the `png_targets` cap behind LDR color targets.
        2
    } else {
        3
    };
    let area = u64::from(t.width).saturating_mul(u64::from(t.height));
    (tier, std::cmp::Reverse(area), opaque_texture_id(t.tex_id))
}

fn classify_copy_error(err: &gantry_host_api::GpuError) -> &'static str {
    match err {
        gantry_host_api::GpuError::InvalidArgument(msg) if msg.contains("not a copy source") => {
            "not_copy_source"
        }
        gantry_host_api::GpuError::InvalidArgument(msg) if msg.contains("one sample") => "msaa",
        gantry_host_api::GpuError::InvalidArgument(msg) if msg.contains("aspect") => {
            "unsupported_depth_aspect"
        }
        gantry_host_api::GpuError::Unsupported(msg) => msg,
        gantry_host_api::GpuError::OutOfMemory => "out_of_memory",
        gantry_host_api::GpuError::DeviceLost => "device_lost",
        _ => "copy_failed",
    }
}

fn write_file_atomic(path: &Path, bytes: &[u8]) -> Result<(), &'static str> {
    let tmp_name = path
        .file_name()
        .map(|n| format!("{}.tmp", n.to_string_lossy()))
        .ok_or("invalid_filename")?;
    let tmp_path = path.with_file_name(tmp_name);
    std::fs::write(&tmp_path, bytes).map_err(|_| "write_tmp_failed")?;
    if std::fs::rename(&tmp_path, path).is_err() {
        // Windows rename may fail when destination already exists; fall back to replace.
        let _ = std::fs::remove_file(path);
        if std::fs::rename(&tmp_path, path).is_err() {
            let _ = std::fs::remove_file(&tmp_path);
            return Err("rename_failed");
        }
    }
    Ok(())
}

/// Decode up to [`MAX_BUFFER_READ_WORDS`] little-endian 32-bit words from `raw` into parallel
/// `u32`/`f32` vectors plus `nan_mask`/`inf_mask` bitmasks.
#[must_use]
pub(crate) fn decode_buffer_words(raw: &[u8]) -> (Vec<u32>, Vec<f32>, u32, u32) {
    let word_count = (raw.len() / 4).min(MAX_BUFFER_READ_WORDS);
    let mut words_u32 = Vec::with_capacity(word_count);
    let mut words_f32 = Vec::with_capacity(word_count);
    let mut nan_mask = 0u32;
    let mut inf_mask = 0u32;
    for i in 0..word_count {
        let base = i * 4;
        let w = u32::from_le_bytes([raw[base], raw[base + 1], raw[base + 2], raw[base + 3]]);
        let f = f32::from_bits(w);
        if f.is_nan() {
            nan_mask |= 1u32 << i;
        } else if f.is_infinite() {
            inf_mask |= 1u32 << i;
        }
        words_u32.push(w);
        words_f32.push(f);
    }
    (words_u32, words_f32, nan_mask, inf_mask)
}

/// Resolve every unique watched `BufferView` in the **host-BDA** domain, copy up to 64 bytes
/// (4-byte aligned, bounded by `max_bytes`) via a one-shot `CommandListKind::Copy` command list,
/// decode words, and backfill `buffer_sample_index` on `slot_samples`.
fn finalize_buffer_samples(
    host: &Arc<dyn HostGpu>,
    hkey: usize,
    watched_views: &[(u64, u64)],
    slot_samples: &mut [DescriptorSlotSampleReport],
    max_bytes: u64,
    bytes_used: u64,
) -> (Vec<BufferSampleReport>, u64) {
    if watched_views.is_empty() {
        return (Vec::new(), 0);
    }
    let reg_buffers: Vec<(BufferId, u64, u64)> = registries()
        .buffers
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .iter()
        .filter(|&(&(hk, _), _)| hk == hkey)
        .map(|(&(_, bid), &(base_bda, size))| (bid, base_bda, size))
        .collect();

    struct PlannedRead {
        sample_idx: usize,
        buf_id: BufferId,
        src_offset: u64,
        byte_len: u64,
        dst_offset: u64,
    }

    let mut samples: Vec<BufferSampleReport> = Vec::with_capacity(watched_views.len());
    let mut index_by_view: HashMap<(u64, u64), usize> = HashMap::with_capacity(watched_views.len());
    let mut planned: Vec<PlannedRead> = Vec::new();
    let mut total_staging: u64 = 0;

    for &(address, bv_size) in watched_views.iter().take(MAX_BUFFER_SAMPLES) {
        let sample_idx = samples.len();
        index_by_view.insert((address, bv_size), sample_idx);

        // Find a registered live buffer whose host BDA range covers `address`, then re-verify
        // against `HostGpu::buffer_address` / `buffer_desc` strictly in the host-BDA domain.
        let mut resolved: Option<(BufferId, u64, u64, bool)> = None;
        for &(buf_id, reg_base, reg_size) in &reg_buffers {
            if address < reg_base || address >= reg_base.saturating_add(reg_size) {
                continue;
            }
            let Ok(live_base) = host.buffer_address(buf_id) else {
                continue;
            };
            if live_base == 0 {
                continue;
            }
            let Ok(live_desc) = host.buffer_desc(buf_id) else {
                continue;
            };
            let Some(offset) = address.checked_sub(live_base) else {
                continue;
            };
            if offset >= live_desc.size {
                continue;
            }
            let remaining = live_desc.size.saturating_sub(offset);
            resolved = Some((buf_id, offset, remaining, live_desc.usage.copy_source));
            break;
        }

        let Some((buf_id, src_offset, remaining, copy_source)) = resolved else {
            samples.push(BufferSampleReport {
                address,
                offset: 0,
                byte_len: 0,
                words_u32: Vec::new(),
                words_f32: Vec::new(),
                nan_mask: 0,
                inf_mask: 0,
                skip_reason: Some("buffer_unresolved"),
            });
            continue;
        };
        if !copy_source {
            samples.push(BufferSampleReport {
                address,
                offset: src_offset,
                byte_len: 0,
                words_u32: Vec::new(),
                words_f32: Vec::new(),
                nan_mask: 0,
                inf_mask: 0,
                skip_reason: Some("not_copy_source"),
            });
            continue;
        }
        let byte_len = MAX_BUFFER_READ_BYTES.min(remaining).min(bv_size) & !3;
        if byte_len == 0 {
            samples.push(BufferSampleReport {
                address,
                offset: src_offset,
                byte_len: 0,
                words_u32: Vec::new(),
                words_f32: Vec::new(),
                nan_mask: 0,
                inf_mask: 0,
                skip_reason: Some("zero_length"),
            });
            continue;
        }
        if bytes_used
            .saturating_add(total_staging)
            .saturating_add(byte_len)
            > max_bytes
        {
            samples.push(BufferSampleReport {
                address,
                offset: src_offset,
                byte_len: 0,
                words_u32: Vec::new(),
                words_f32: Vec::new(),
                nan_mask: 0,
                inf_mask: 0,
                skip_reason: Some("budget_exceeded"),
            });
            continue;
        }
        let dst_offset = total_staging;
        total_staging = total_staging.saturating_add(byte_len);
        samples.push(BufferSampleReport {
            address,
            offset: src_offset,
            byte_len,
            words_u32: Vec::new(),
            words_f32: Vec::new(),
            nan_mask: 0,
            inf_mask: 0,
            skip_reason: None,
        });
        planned.push(PlannedRead {
            sample_idx,
            buf_id,
            src_offset,
            byte_len,
            dst_offset,
        });
    }

    let mut charged: u64 = 0;
    if !planned.is_empty() {
        let _ = host.wait_idle();
        let staging_desc = BufferDesc::new(
            total_staging,
            BufferUsage {
                copy_dest: true,
                ..Default::default()
            },
        )
        .in_memory(MemoryClass::Readback);
        let fail_all = |samples: &mut [BufferSampleReport], reason: &'static str| {
            for p in &planned {
                samples[p.sample_idx].byte_len = 0;
                samples[p.sample_idx].skip_reason = Some(reason);
            }
        };
        let init = (|| {
            let staging = host.create_buffer(&staging_desc)?;
            let cmd = match host.create_command_list(CommandListKind::Copy) {
                Ok(c) => c,
                Err(e) => {
                    host.destroy_buffer(staging);
                    return Err(e);
                }
            };
            let fence = match host.create_fence(0) {
                Ok(f) => f,
                Err(e) => {
                    host.destroy_command_list(cmd);
                    host.destroy_buffer(staging);
                    return Err(e);
                }
            };
            Ok((staging, cmd, fence))
        })();

        match init {
            Err(_) => fail_all(&mut samples, "readback_init_failed"),
            Ok((staging, cmd, fence)) => {
                let mut recorded_ok: Vec<&PlannedRead> = Vec::with_capacity(planned.len());
                let begin_res = host.begin_command_list(cmd);
                if begin_res.is_ok() {
                    for p in &planned {
                        let copy = BufferCopy {
                            src: BufferRange::new(p.buf_id, p.src_offset, p.byte_len),
                            dst_buffer: staging,
                            dst_offset: p.dst_offset,
                        };
                        match host.copy_buffer(cmd, &copy) {
                            Ok(()) => recorded_ok.push(p),
                            Err(_) => {
                                samples[p.sample_idx].byte_len = 0;
                                samples[p.sample_idx].skip_reason = Some("copy_failed");
                            }
                        }
                    }
                    let end_res = host.end_command_list(cmd);
                    if end_res.is_ok() && !recorded_ok.is_empty() {
                        let cmds = [cmd];
                        let submit = SubmitDesc::new(&cmds).signalling(fence, 1);
                        if host.submit(&submit).is_ok() && host.wait_fence(fence, 1, None).is_ok() {
                            if let Ok(mut mapped) = host.map_buffer(staging, 0, total_staging) {
                                let mut buf = [0u8; MAX_BUFFER_READ_BYTES as usize];
                                for p in &recorded_ok {
                                    let len = p.byte_len as usize;
                                    if mapped.read(p.dst_offset, &mut buf[..len]).is_ok() {
                                        let (words_u32, words_f32, nan_mask, inf_mask) =
                                            decode_buffer_words(&buf[..len]);
                                        let s = &mut samples[p.sample_idx];
                                        s.words_u32 = words_u32;
                                        s.words_f32 = words_f32;
                                        s.nan_mask = nan_mask;
                                        s.inf_mask = inf_mask;
                                        charged = charged.saturating_add(p.byte_len);
                                    } else {
                                        samples[p.sample_idx].byte_len = 0;
                                        samples[p.sample_idx].skip_reason = Some("readback_failed");
                                    }
                                }
                                host.unmap_buffer(mapped);
                            } else {
                                for p in &recorded_ok {
                                    samples[p.sample_idx].byte_len = 0;
                                    samples[p.sample_idx].skip_reason = Some("readback_failed");
                                }
                            }
                        } else {
                            let _ = host.wait_idle();
                            for p in &recorded_ok {
                                samples[p.sample_idx].byte_len = 0;
                                samples[p.sample_idx].skip_reason = Some("readback_failed");
                            }
                        }
                    } else if end_res.is_err() {
                        for p in &recorded_ok {
                            samples[p.sample_idx].byte_len = 0;
                            samples[p.sample_idx].skip_reason = Some("readback_failed");
                        }
                    }
                } else {
                    fail_all(&mut samples, "readback_failed");
                }
                host.destroy_fence(fence);
                host.destroy_command_list(cmd);
                host.destroy_buffer(staging);
            }
        }
    }

    // Backfill `buffer_sample_index` on watched buffer descriptor-slot snapshots.
    for slot in slot_samples.iter_mut() {
        if slot.kind == "buffer"
            && let (Some(addr), Some(size)) = (slot.address, slot.size)
        {
            slot.buffer_sample_index = index_by_view.get(&(addr, size)).copied();
        }
    }

    (samples, charged)
}

/// Core end-of-frame capture finalization running strictly outside any active render pass.
pub(super) fn finalize_capture(
    host: &Arc<dyn HostGpu>,
    config: &FrameInspectConfig,
    mut cap: ActiveCapture,
    end_frame: u64,
    presented_tex: Option<&Arc<ResourceInner>>,
) -> FrameInspectReport {
    let end_milestones = crate::trace::snapshot_gpu_execution_milestones();
    let skip_deltas = compute_skip_counter_deltas(cap.baseline_milestones, end_milestones);

    let hkey = host_key(host);
    if let Some(inner) = presented_tex
        && let ResourceHandle::Texture { id, .. } = inner.handle
    {
        let submission_index = cap.next_submission_index;
        let tref = cap.retain_texture_inner(hkey, id, inner, true, false);
        let oid = tref
            .as_ref()
            .map_or_else(|| opaque_texture_id(id), |t| t.tex_id);
        let _ = cap.push_pass(PassRecord {
            pass_ordinal: 0,
            kind: "present",
            submission_index,
            rtvs: Vec::new(),
            dsv: None,
            writes: Vec::new(),
            reads: vec![oid],
            viewport: None,
            scissor: None,
            depth_test: None,
            depth_write: None,
            blend0_enabled: None,
            write_mask0: None,
            pso_ordinal: None,
            pso_hash: None,
            pso_stage: None,
            draw_count: 0,
            indirect_count: 0,
            dispatch_count: 0,
            pso_draws: Vec::new(),
            pso_draws_truncated: false,
            indirect_args: Vec::new(),
        });
    }

    let graph = build_producer_consumer_graph(&cap.passes);

    // Decode pass-boundary pre/post patches first: this waits for the frame's GPU work, then
    // releases every staging buffer. Their staging bytes were charged at registration.
    let (pass_boundary_samples, boundary_bytes, boundary_truncated) =
        finalize_boundary_samples(host, &mut cap.boundary);
    cap.truncated |= boundary_truncated;

    // Perform bounded host-BDA GPU buffer readbacks after boundary finalization's idle wait.
    let mut descriptor_slot_samples = cap.descriptor_slot_samples;
    let (buffer_samples, buffer_bytes) = finalize_buffer_samples(
        host,
        hkey,
        &cap.watched_buffer_views,
        &mut descriptor_slot_samples,
        config.max_bytes,
        boundary_bytes,
    );

    // Read back and decode watched indirect draw argument tuples (single-arg GPU buffers).
    let (indirect_bytes, indirect_truncated) = finalize_indirect_captures(
        host,
        hkey,
        &mut cap.passes,
        &cap.pending_indirect_captures,
        config.max_bytes,
        boundary_bytes.saturating_add(buffer_bytes),
    );
    cap.truncated |= indirect_truncated;

    // Order targets belonging to the finalizing host deterministically:
    // presented -> depth -> largest HDR -> largest color.
    let mut ordered: Vec<CapturedTexture> = cap
        .retained_textures
        .into_values()
        .filter(|t| t.host_key == hkey)
        .collect();
    ordered.sort_by_key(png_priority_key);

    let out_dir = Path::new(&config.out_dir);
    let dir_ok = std::fs::create_dir_all(out_dir).is_ok();
    let mut readback = StagingReadback::new(Arc::clone(host)).ok();
    let mut bytes_used: u64 = boundary_bytes
        .saturating_add(buffer_bytes)
        .saturating_add(indirect_bytes);
    let mut png_written: usize = 0;
    let mut png_attempted_ids: HashSet<(usize, TextureId)> = HashSet::new();
    let mut reports: Vec<TargetReport> = Vec::with_capacity(ordered.len());

    // Tier 1: sample 16x16 clamped diagnostic patches for every target texture.
    for target in &ordered {
        let oid = opaque_texture_id(target.tex_id);
        let role = target_role(target);
        let cur_state = target.inner.current_texture_state();

        if target.inner.desc.dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
            reports.push(TargetReport {
                tex_id: oid,
                role,
                width: target.width,
                height: target.height,
                sample_count: target.sample_count,
                format: target.format,
                tracked_state: cur_state,
                skip_reason: Some("not_2d_texture"),
                patches: Vec::new(),
                depth_summary: None,
                integer_summary: None,
                png_file: None,
                png_skip_reason: Some("not_2d_texture"),
            });
            continue;
        }
        if target.sample_count > 1 {
            reports.push(TargetReport {
                tex_id: oid,
                role,
                width: target.width,
                height: target.height,
                sample_count: target.sample_count,
                format: target.format,
                tracked_state: cur_state,
                skip_reason: Some("msaa"),
                patches: Vec::new(),
                depth_summary: None,
                integer_summary: None,
                png_file: None,
                png_skip_reason: Some("msaa"),
            });
            continue;
        }
        let Some(spec) = inspect_format_spec(target.format) else {
            reports.push(TargetReport {
                tex_id: oid,
                role,
                width: target.width,
                height: target.height,
                sample_count: target.sample_count,
                format: target.format,
                tracked_state: cur_state,
                skip_reason: Some("unsupported_format"),
                patches: Vec::new(),
                depth_summary: None,
                integer_summary: None,
                png_file: None,
                png_skip_reason: Some("unsupported_format"),
            });
            continue;
        };

        let mut patches = Vec::with_capacity(4);
        let mut depth_patches = Vec::new();
        let mut integer_patches = Vec::new();
        let mut target_skip_reason: Option<&'static str> = None;

        for region in sample_patch_regions(target.width, target.height) {
            let Ok((_, _, slice_pitch)) = compute_readback_layout(
                region.extent.width,
                region.extent.height,
                spec.bytes_per_texel,
            ) else {
                patches.push(PatchSampleReport {
                    name: region.name,
                    offset: [region.offset.x, region.offset.y],
                    extent: [region.extent.width, region.extent.height],
                    stats: None,
                    skip_reason: Some("layout_overflow"),
                });
                continue;
            };
            if bytes_used.saturating_add(slice_pitch) > config.max_bytes {
                patches.push(PatchSampleReport {
                    name: region.name,
                    offset: [region.offset.x, region.offset.y],
                    extent: [region.extent.width, region.extent.height],
                    stats: None,
                    skip_reason: Some("budget_exceeded"),
                });
                continue;
            }
            let Some(rb) = readback.as_mut() else {
                target_skip_reason = Some("readback_init_failed");
                patches.push(PatchSampleReport {
                    name: region.name,
                    offset: [region.offset.x, region.offset.y],
                    extent: [region.extent.width, region.extent.height],
                    stats: None,
                    skip_reason: Some("readback_init_failed"),
                });
                continue;
            };

            let state_now = target.inner.current_texture_state();
            match rb.readback_subrect_raw(
                target.tex_id,
                region.offset,
                region.extent,
                target.format,
                spec.bytes_per_texel,
                spec.aspect,
                state_now,
            ) {
                Ok((raw, row_pitch)) => {
                    bytes_used = bytes_used.saturating_add(slice_pitch);
                    if state_now == ResourceState::Undefined {
                        target
                            .inner
                            .set_tracked_texture_state(ResourceState::Common);
                    }
                    match decode_region_stats(
                        &raw,
                        region.extent.width,
                        region.extent.height,
                        row_pitch as usize,
                        target.format,
                    ) {
                        Ok(stats) => {
                            match stats {
                                DecodedStats::Depth(ref ds) => depth_patches.push(ds.clone()),
                                DecodedStats::Integer(ref is) => integer_patches.push(is.clone()),
                                DecodedStats::Color(_) => {}
                            }
                            patches.push(PatchSampleReport {
                                name: region.name,
                                offset: [region.offset.x, region.offset.y],
                                extent: [region.extent.width, region.extent.height],
                                stats: Some(stats),
                                skip_reason: None,
                            });
                        }
                        Err(reason) => {
                            patches.push(PatchSampleReport {
                                name: region.name,
                                offset: [region.offset.x, region.offset.y],
                                extent: [region.extent.width, region.extent.height],
                                stats: None,
                                skip_reason: Some(reason),
                            });
                        }
                    }
                }
                Err(err) => {
                    let reason = classify_copy_error(&err);
                    target_skip_reason = Some(reason);
                    patches.push(PatchSampleReport {
                        name: region.name,
                        offset: [region.offset.x, region.offset.y],
                        extent: [region.extent.width, region.extent.height],
                        stats: None,
                        skip_reason: Some(reason),
                    });
                    // Stop probing additional patches on a texture rejected for usage/MSAA/aspect.
                    break;
                }
            }
        }

        let depth_refs: Vec<_> = depth_patches.iter().collect();
        let depth_summary = merge_depth_stats(&depth_refs);
        let integer_refs: Vec<_> = integer_patches.iter().collect();
        let integer_summary = merge_integer_stats(&integer_refs);

        reports.push(TargetReport {
            tex_id: oid,
            role,
            width: target.width,
            height: target.height,
            sample_count: target.sample_count,
            format: target.format,
            tracked_state: target.inner.current_texture_state(),
            skip_reason: target_skip_reason,
            patches,
            depth_summary,
            integer_summary,
            png_file: None,
            png_skip_reason: None,
        });
    }

    // Tier 2: selective full-resolution PNG exports strictly bounded by `max_bytes` and `png_targets`.
    for (idx, target) in ordered.iter().enumerate() {
        let rep = &mut reports[idx];
        if rep.skip_reason.is_some() {
            if rep.png_skip_reason.is_none() {
                rep.png_skip_reason = rep.skip_reason;
            }
            continue;
        }
        if !dir_ok {
            rep.png_skip_reason = Some("out_dir_unavailable");
            continue;
        }
        if png_written >= config.png_targets {
            rep.png_skip_reason = Some("png_target_limit");
            continue;
        }
        if !png_attempted_ids.insert((target.host_key, target.tex_id)) {
            continue;
        }
        let Some(spec) = inspect_format_spec(target.format) else {
            rep.png_skip_reason = Some("unsupported_format");
            continue;
        };
        let Ok((_, _, full_slice_pitch)) =
            compute_readback_layout(target.width, target.height, spec.bytes_per_texel)
        else {
            rep.png_skip_reason = Some("layout_overflow");
            continue;
        };
        let Some(est_png_bytes) =
            estimate_rgba_png_bytes(target.width as usize, target.height as usize)
        else {
            rep.png_skip_reason = Some("png_size_overflow");
            continue;
        };
        let total_needed = full_slice_pitch.saturating_add(est_png_bytes);
        if bytes_used.saturating_add(total_needed) > config.max_bytes {
            rep.png_skip_reason = Some("budget_exceeded");
            continue;
        }
        let Some(rb) = readback.as_mut() else {
            rep.png_skip_reason = Some("readback_init_failed");
            continue;
        };
        let state_now = target.inner.current_texture_state();
        let extent = gantry_host_api::command::Extent3::new(target.width, target.height, 1);
        match rb.readback_subrect_raw(
            target.tex_id,
            Offset3::ZERO,
            extent,
            target.format,
            spec.bytes_per_texel,
            spec.aspect,
            state_now,
        ) {
            Ok((raw, row_pitch)) => {
                bytes_used = bytes_used.saturating_add(full_slice_pitch);
                if state_now == ResourceState::Undefined {
                    target
                        .inner
                        .set_tracked_texture_state(ResourceState::Common);
                    rep.tracked_state = ResourceState::Common;
                }
                let mut integer_max_abs: Option<[u64; 4]> = None;
                let depth_range = if spec.class == FormatClass::Depth {
                    if let Ok(DecodedStats::Depth(full_depth)) = decode_region_stats(
                        &raw,
                        target.width,
                        target.height,
                        row_pitch as usize,
                        target.format,
                    ) {
                        let range = (full_depth.min_depth, full_depth.max_depth);
                        rep.depth_summary = Some(full_depth);
                        Some(range)
                    } else {
                        rep.depth_summary
                            .as_ref()
                            .map(|d| (d.min_depth, d.max_depth))
                    }
                } else {
                    None
                };
                if spec.class == FormatClass::Integer {
                    // Full-frame exact stats give the observed per-channel range for the log
                    // scale (mirrors the depth path) and replace the patch-merged summary.
                    integer_max_abs = if let Ok(DecodedStats::Integer(full)) = decode_region_stats(
                        &raw,
                        target.width,
                        target.height,
                        row_pitch as usize,
                        target.format,
                    ) {
                        let range = full.max_abs();
                        rep.integer_summary = Some(full);
                        Some(range)
                    } else {
                        rep.integer_summary.as_ref().map(IntegerStats::max_abs)
                    };
                }

                let rgba = match convert_raw_to_export_rgba8(
                    &raw,
                    target.width,
                    target.height,
                    row_pitch as usize,
                    target.format,
                    depth_range,
                    integer_max_abs,
                ) {
                    Ok(buf) => buf,
                    Err(reason) => {
                        rep.png_skip_reason = Some(reason);
                        continue;
                    }
                };
                let png_bytes =
                    match encode_rgba_png(target.width as usize, target.height as usize, &rgba) {
                        Ok(buf) => buf,
                        Err(reason) => {
                            rep.png_skip_reason = Some(reason);
                            continue;
                        }
                    };
                let png_len = png_bytes.len() as u64;
                if bytes_used.saturating_add(png_len) > config.max_bytes {
                    rep.png_skip_reason = Some("budget_exceeded");
                    continue;
                }
                let filename = format!(
                    "target_{:02}_{}_tex{}_{}.png",
                    png_written,
                    rep.role,
                    rep.tex_id,
                    format_token(target.format)
                );
                let out_path = out_dir.join(&filename);
                match write_file_atomic(&out_path, &png_bytes) {
                    Ok(()) => {
                        bytes_used = bytes_used.saturating_add(png_len);
                        png_written += 1;
                        rep.png_file = Some(filename);
                    }
                    Err(reason) => {
                        rep.png_skip_reason = Some(reason);
                    }
                }
            }
            Err(err) => {
                rep.png_skip_reason = Some(classify_copy_error(&err));
            }
        }
    }

    drop(readback);

    let rt_ts_delta = cap
        .rt_timestamps_guard
        .map(crate::rt_control::RtTimestampCaptureGuard::finish)
        .unwrap_or_default();
    let rt_timestamps = (!rt_ts_delta.is_empty() || crate::rt_control::rt_timestamps_env_enabled())
        .then_some(rt_ts_delta);
    let bvh_telemetry = crate::rt_control::snapshot_global_bvh_telemetry();
    let bvh_rays = crate::rt_control::snapshot_global_bvh_rays().map(|report| report.rays);
    let bvh_val_delta = cap
        .bvh_validation_guard
        .map(crate::rt_control::BvhValidationCaptureGuard::finish)
        .unwrap_or_default();
    let bvh_validation = (!bvh_val_delta.is_empty()
        || crate::rt_control::rt_diag_validate_env_enabled())
    .then_some(bvh_val_delta);
    let report = FrameInspectReport {
        start_frame: cap.start_frame,
        end_frame,
        truncated: cap.truncated,
        bytes_used,
        max_bytes: config.max_bytes,
        png_targets_limit: config.png_targets,
        png_exports_written: png_written,
        skip_deltas,
        skip_events: cap.skip_events,
        passes: cap.passes,
        graph,
        targets: reports,
        pass_boundary_samples,
        descriptor_slot_samples,
        buffer_samples,
        rt_timestamps,
        bvh_telemetry,
        bvh_rays,
        bvh_validation,
    };

    if dir_ok {
        let json = serialize_report_json(&report);
        let _ = write_file_atomic(&out_dir.join("frame_inspect.json"), json.as_bytes());
    }

    if let Some(regs) = REGISTRIES.get() {
        #[cfg(not(test))]
        regs.clear();
        #[cfg(test)]
        regs.clear_host(hkey);
    }
    report
}
