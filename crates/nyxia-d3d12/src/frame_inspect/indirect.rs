//! Opt-in indirect draw argument tuple capture for `frame_inspect` (`#929`).
//!
//! Snapshots indirect draw capture metadata at record time (zero overhead when `Off`/`Done`),
//! attaches additive `indirect_args` entries to `PassRecord` during harvest for watched
//! PSOs/passes, and reads back + decodes GPU argument/count buffers at finalize using the
//! existing one-shot `CommandListKind::Copy` staging pattern.

use std::sync::Arc;

use gantry_host_api::command::{BufferCopy, BufferRange, CommandListKind, SubmitDesc};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
use gantry_host_api::{BufferId, HostGpu};

use crate::resource::ResourceInner;

use super::config::MAX_INDIRECT_TUPLES_PER_CAPTURE;
use super::graph::PassRecord;
use super::harvest::ActiveCapture;

/// Supported indirect draw/dispatch argument kinds decoded by `frame_inspect`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndirectDrawKind {
    /// `D3D12_DRAW_ARGUMENTS`: 4 `u32` words (16 bytes).
    Draw,
    /// `D3D12_DRAW_INDEXED_ARGUMENTS`: 5 `u32` words (20 bytes; 4th word is `i32` base vertex bits).
    DrawIndexed,
    /// `D3D12_DISPATCH_MESH_ARGUMENTS`: 3 `u32` words (12 bytes).
    DispatchMesh,
    /// `D3D12_DISPATCH_ARGUMENTS`: 3 `u32` words (12 bytes).
    Dispatch,
}

impl IndirectDrawKind {
    /// Static JSON kind token.
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Draw => "draw",
            Self::DrawIndexed => "draw_indexed",
            Self::DispatchMesh => "dispatch_mesh",
            Self::Dispatch => "dispatch",
        }
    }

    /// Number of 32-bit words in one indirect argument tuple.
    #[must_use]
    pub(crate) const fn word_count(self) -> usize {
        match self {
            Self::Draw => 4,
            Self::DrawIndexed => 5,
            Self::DispatchMesh | Self::Dispatch => 3,
        }
    }

    /// Minimum byte size of one indirect argument record (`word_count * 4`).
    #[must_use]
    pub(crate) const fn record_bytes(self) -> u32 {
        (self.word_count() * 4) as u32
    }
}

/// Source backing one recorded indirect draw argument capture.
#[derive(Clone)]
pub(crate) enum IndirectCaptureSource {
    /// Deferred GPU readback at capture finalize (single-argument `ExecuteIndirect` path).
    GpuBuffer {
        /// Backing argument resource retained strongly until finalize.
        arg_resource: Arc<ResourceInner>,
        arg_buf_id: BufferId,
        arg_host_offset: u64,
        arg_address: u64,
        /// Optional backing count resource retained strongly until finalize.
        count_resource: Option<Arc<ResourceInner>>,
        count_buf_id: Option<BufferId>,
        count_host_offset: Option<u64>,
        count_address: Option<u64>,
    },
    /// Tuples decoded at record time from host-visible bytes already snapshotted by
    /// CPU-expanded multi-argument `ExecuteIndirect`.
    CpuSnapshot {
        arg_address: u64,
        arg_host_offset: u64,
        tuples: Vec<Vec<u32>>,
        truncated: bool,
        truncation_reason: Option<&'static str>,
    },
}

/// Per-command-list indirect draw capture snapshot recorded strictly while `is_capturing()`.
#[derive(Clone)]
pub(crate) struct LocalIndirectCapture {
    pub(crate) kind: IndirectDrawKind,
    pub(crate) pso_ordinal: Option<u64>,
    /// 0-based `BeginRenderPass` index within the command list, if recorded inside a pass.
    pub(crate) local_pass_index: Option<u32>,
    /// Flat replay-op index of the corresponding `Dispatch` / `DispatchIndirect` /
    /// `DispatchIndirectEx` op within the command list (used to resolve compute captures outside
    /// render passes).
    pub(crate) replay_op_index: Option<u32>,
    pub(crate) max_command_count: u32,
    pub(crate) stride: u32,
    pub(crate) source: IndirectCaptureSource,
}

/// Additive per-pass indirect draw argument capture entry emitted in `PassRecord::indirect_args`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct IndirectArgCaptureReport {
    pub(crate) kind: &'static str,
    pub(crate) pso_ordinal: Option<u64>,
    pub(crate) address: u64,
    pub(crate) offset: u64,
    pub(crate) stride: u32,
    pub(crate) max_command_count: u32,
    pub(crate) count_address: Option<u64>,
    pub(crate) count_word: Option<u32>,
    /// `"gpu_readback"` or `"cpu_expanded"`.
    pub(crate) source: &'static str,
    /// Decoded argument tuples (`Draw` = 4, `DrawIndexed` = 5, `DispatchMesh`/`Dispatch` = 3 `u32` words).
    pub(crate) tuples: Vec<Vec<u32>>,
    pub(crate) truncated: bool,
    pub(crate) truncation_reason: Option<&'static str>,
    pub(crate) skip_reason: Option<&'static str>,
}

/// Pending GPU-backed indirect draw capture awaiting end-of-frame readback in `finalize_capture`.
pub(super) struct PendingIndirectCapture {
    pub(super) pass_idx: usize,
    pub(super) entry_idx: usize,
    pub(super) host_key: usize,
    pub(super) kind: IndirectDrawKind,
    pub(super) stride: u32,
    pub(super) max_command_count: u32,
    pub(super) arg_resource: Arc<ResourceInner>,
    pub(super) arg_buf_id: BufferId,
    pub(super) arg_host_offset: u64,
    pub(super) count_resource: Option<Arc<ResourceInner>>,
    pub(super) count_buf_id: Option<BufferId>,
    pub(super) count_host_offset: Option<u64>,
}

/// Pure clamped read plan computed for one indirect argument buffer capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IndirectTuplePlan {
    /// Number of argument tuples to read and decode.
    pub(crate) tuple_count: u32,
    /// Exact byte span required to cover all `tuple_count` tuples (`0` when `tuple_count == 0`).
    pub(crate) read_bytes: u64,
    /// Whether the requested count was clamped by buffer bounds or the per-capture tuple cap.
    pub(crate) truncated: bool,
    /// Explicit truncation reason when `truncated == true`.
    pub(crate) truncation_reason: Option<&'static str>,
}

/// Compute a bounds-checked, stride-validated indirect argument tuple read plan.
///
/// Validates:
/// - `stride >= kind.record_bytes()` (otherwise `Err("stride_smaller_than_record")`),
/// - `stride` is 4-byte aligned (otherwise `Err("unaligned_stride")`),
/// - clamps `max_command_count` by `count_override` when a count buffer word was read,
/// - clamps the effective count to the number of complete records fitting inside
///   `available_bytes` (returning `Err("buffer_too_small")` when `effective_count > 0` and not
///   even one complete record fits),
/// - caps tuples at `tuple_cap`, reporting explicit truncation reasons.
pub(crate) fn plan_indirect_tuples(
    kind: IndirectDrawKind,
    stride: u32,
    max_command_count: u32,
    count_override: Option<u32>,
    available_bytes: u64,
    tuple_cap: u32,
) -> Result<IndirectTuplePlan, &'static str> {
    let rec_bytes = kind.record_bytes();
    if stride < rec_bytes {
        return Err("stride_smaller_than_record");
    }
    if !stride.is_multiple_of(4) {
        return Err("unaligned_stride");
    }
    let effective_count = match count_override {
        Some(c) => max_command_count.min(c),
        None => max_command_count,
    };
    if effective_count == 0 {
        return Ok(IndirectTuplePlan {
            tuple_count: 0,
            read_bytes: 0,
            truncated: false,
            truncation_reason: None,
        });
    }
    let rec_bytes_u64 = u64::from(rec_bytes);
    let stride_u64 = u64::from(stride);
    let fit_count = if available_bytes < rec_bytes_u64 {
        0u64
    } else {
        1u64.saturating_add((available_bytes - rec_bytes_u64) / stride_u64)
    };
    if fit_count == 0 {
        return Err("buffer_too_small");
    }

    let mut tuple_count = effective_count;
    let mut truncated = false;
    let mut truncation_reason: Option<&'static str> = None;

    if u64::from(tuple_count) > fit_count {
        tuple_count = u32::try_from(fit_count).unwrap_or(u32::MAX);
        truncated = true;
        truncation_reason = Some("buffer_bounds_clamped");
    }
    if tuple_count > tuple_cap {
        tuple_count = tuple_cap;
        truncated = true;
        if truncation_reason.is_none() {
            truncation_reason = Some("tuple_cap_exceeded");
        }
    }
    let read_bytes = if tuple_count == 0 {
        0
    } else {
        stride_u64
            .checked_mul(u64::from(tuple_count - 1))
            .and_then(|span| span.checked_add(rec_bytes_u64))
            .ok_or("span_overflow")?
    };

    Ok(IndirectTuplePlan {
        tuple_count,
        read_bytes,
        truncated,
        truncation_reason,
    })
}

/// Decode `tuple_count` indirect argument tuples of `kind` spaced by `stride` bytes from `raw`.
#[must_use]
pub(crate) fn decode_indirect_tuples(
    kind: IndirectDrawKind,
    stride: u32,
    tuple_count: u32,
    raw: &[u8],
) -> Vec<Vec<u32>> {
    let words_per_tuple = kind.word_count();
    let rec_bytes = kind.record_bytes() as usize;
    let stride_usize = stride as usize;
    let mut out = Vec::with_capacity(tuple_count as usize);
    for i in 0..(tuple_count as usize) {
        let Some(base) = i.checked_mul(stride_usize) else {
            break;
        };
        let Some(end) = base.checked_add(rec_bytes) else {
            break;
        };
        let Some(rec) = raw.get(base..end) else {
            break;
        };
        let mut tuple = Vec::with_capacity(words_per_tuple);
        for w in 0..words_per_tuple {
            let off = w * 4;
            tuple.push(u32::from_le_bytes([
                rec[off],
                rec[off + 1],
                rec[off + 2],
                rec[off + 3],
            ]));
        }
        out.push(tuple);
    }
    out
}

/// Whether indirect draw argument capture should retain an entry for a pass writing `writes`
/// with active PSO `pso_ordinal`.
#[inline]
pub(super) fn is_watched_indirect(
    cap: &ActiveCapture,
    writes: &[u64],
    pso_ordinal: Option<u64>,
) -> bool {
    let writes_watched =
        !cap.watch_tex_ids.is_empty() && writes.iter().any(|w| cap.watch_tex_ids.contains(w));
    let pso_watched =
        !cap.watch_psos.is_empty() && pso_ordinal.is_some_and(|o| cap.watch_psos.contains(&o));
    writes_watched || pso_watched
}

/// Compute remaining readable byte length within a backing `ResourceInner` starting at
/// `host_offset`, intersected with the live host `BufferDesc::size`.
fn clamped_remaining_bytes(
    resource: &ResourceInner,
    host_offset: u64,
    host_base_offset: u64,
    live_host_size: u64,
) -> u64 {
    let host_rem = live_host_size.saturating_sub(host_offset);
    let logical_off = host_offset.saturating_sub(host_base_offset);
    let logical_rem = resource.desc.width.saturating_sub(logical_off);
    host_rem.min(logical_rem)
}

/// Execute a batch of `(src_buf, src_offset, byte_len, dst_offset)` copies into a single
/// temporary `MemoryClass::Readback` staging buffer and invoke `on_bytes` with the readback bytes.
struct StagedCopyJob {
    tag: usize,
    src_buf: BufferId,
    src_offset: u64,
    byte_len: u64,
    dst_offset: u64,
}

enum StagedBatchOutcome {
    InitFailed,
    ReadbackFailed,
    Completed(Vec<(usize, Result<Vec<u8>, &'static str>)>),
}

fn execute_staged_buffer_reads(
    host: &Arc<dyn HostGpu>,
    total_staging: u64,
    jobs: &[StagedCopyJob],
) -> StagedBatchOutcome {
    if jobs.is_empty() || total_staging == 0 {
        return StagedBatchOutcome::Completed(Vec::new());
    }
    let staging_desc = BufferDesc::new(
        total_staging,
        BufferUsage {
            copy_dest: true,
            ..Default::default()
        },
    )
    .in_memory(MemoryClass::Readback);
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

    let Ok((staging, cmd, fence)) = init else {
        return StagedBatchOutcome::InitFailed;
    };

    let outcome = (|| {
        if host.begin_command_list(cmd).is_err() {
            return StagedBatchOutcome::ReadbackFailed;
        }
        let mut results: Vec<(usize, Result<Vec<u8>, &'static str>)> =
            Vec::with_capacity(jobs.len());
        let mut recorded_ok: Vec<&StagedCopyJob> = Vec::with_capacity(jobs.len());
        for job in jobs {
            let copy = BufferCopy {
                src: BufferRange::new(job.src_buf, job.src_offset, job.byte_len),
                dst_buffer: staging,
                dst_offset: job.dst_offset,
            };
            match host.copy_buffer(cmd, &copy) {
                Ok(()) => recorded_ok.push(job),
                Err(_) => results.push((job.tag, Err("copy_failed"))),
            }
        }
        if host.end_command_list(cmd).is_err() {
            return StagedBatchOutcome::ReadbackFailed;
        }
        if recorded_ok.is_empty() {
            return StagedBatchOutcome::Completed(results);
        }
        let cmds = [cmd];
        let submit = SubmitDesc::new(&cmds).signalling(fence, 1);
        if host.submit(&submit).is_err() || host.wait_fence(fence, 1, None).is_err() {
            let _ = host.wait_idle();
            return StagedBatchOutcome::ReadbackFailed;
        }
        let Ok(mut mapped) = host.map_buffer(staging, 0, total_staging) else {
            return StagedBatchOutcome::ReadbackFailed;
        };
        for job in recorded_ok {
            let Ok(len) = usize::try_from(job.byte_len) else {
                results.push((job.tag, Err("readback_failed")));
                continue;
            };
            let mut buf = vec![0u8; len];
            if mapped.read(job.dst_offset, &mut buf).is_ok() {
                results.push((job.tag, Ok(buf)));
            } else {
                results.push((job.tag, Err("readback_failed")));
            }
        }
        host.unmap_buffer(mapped);
        StagedBatchOutcome::Completed(results)
    })();

    host.destroy_fence(fence);
    host.destroy_command_list(cmd);
    host.destroy_buffer(staging);
    outcome
}

/// Finalize all pending GPU-backed indirect draw argument captures for `hkey`:
/// 1. Read back optional 4-byte `count_address` words first so huge `max_command_count` values
///    are clamped before staging argument bytes.
/// 2. Plan, clamp, copy, and decode argument tuples by [`IndirectDrawKind`].
/// 3. Charge staging bytes against `max_bytes` and populate explicit `skip_reason` /
///    `truncation_reason` on each [`PassRecord::indirect_args`] entry.
///
/// Returns `(bytes_charged, any_truncated)`.
pub(super) fn finalize_indirect_captures(
    host: &Arc<dyn HostGpu>,
    hkey: usize,
    passes: &mut [PassRecord],
    pending: &[PendingIndirectCapture],
    max_bytes: u64,
    bytes_used: u64,
) -> (u64, bool) {
    let relevant: Vec<usize> = pending
        .iter()
        .enumerate()
        .filter(|(_, p)| p.host_key == hkey)
        .map(|(idx, _)| idx)
        .collect();
    if relevant.is_empty() {
        return (0, false);
    }

    let _ = host.wait_idle();
    // The copies below are submitted past the device's queues, so only this keeps a buffer that
    // is looked up here from being destroyed when the title maps its memory anew.
    let _epochs: Vec<_> = relevant
        .iter()
        .flat_map(|&idx| {
            let p = &pending[idx];
            let count = p.count_resource.as_ref();
            [
                count.and_then(|resource| resource.pin_dynamic_timeline_epoch()),
                p.arg_resource.pin_dynamic_timeline_epoch(),
            ]
        })
        .flatten()
        .collect();
    let mut charged: u64 = 0;
    let mut any_truncated = false;
    let mut count_words: Vec<Option<u32>> = vec![None; pending.len()];
    let mut skipped_in_phase1: Vec<bool> = vec![false; pending.len()];

    // Phase 1: read back 4-byte count words when `count_buf_id` is present.
    let mut count_jobs: Vec<StagedCopyJob> = Vec::new();
    let mut count_staging_bytes: u64 = 0;
    for &idx in &relevant {
        let p = &pending[idx];
        let (Some(cnt_res), Some(cnt_buf_id), Some(cnt_host_off)) = (
            p.count_resource.as_ref(),
            p.count_buf_id,
            p.count_host_offset,
        ) else {
            continue;
        };
        let Some(report) = passes
            .get_mut(p.pass_idx)
            .and_then(|pass| pass.indirect_args.get_mut(p.entry_idx))
        else {
            skipped_in_phase1[idx] = true;
            continue;
        };
        let Some(live_cnt) = cnt_res
            .current_live_buffer_no_import()
            .filter(|live| live.buf_id == cnt_buf_id)
        else {
            report.skip_reason = Some("count_buffer_evicted");
            skipped_in_phase1[idx] = true;
            continue;
        };
        let Ok(live_desc) = host.buffer_desc(live_cnt.buf_id) else {
            report.skip_reason = Some("count_buffer_unresolved");
            skipped_in_phase1[idx] = true;
            continue;
        };
        if !live_desc.usage.copy_source {
            report.skip_reason = Some("count_not_copy_source");
            skipped_in_phase1[idx] = true;
            continue;
        }
        let rem =
            clamped_remaining_bytes(cnt_res, cnt_host_off, live_cnt.host_offset, live_desc.size);
        if rem < 4 {
            report.skip_reason = Some("count_buffer_oob");
            skipped_in_phase1[idx] = true;
            continue;
        }
        if bytes_used
            .saturating_add(count_staging_bytes)
            .saturating_add(4)
            > max_bytes
        {
            report.skip_reason = Some("budget_exceeded");
            any_truncated = true;
            skipped_in_phase1[idx] = true;
            continue;
        }
        count_jobs.push(StagedCopyJob {
            tag: idx,
            src_buf: cnt_buf_id,
            src_offset: cnt_host_off,
            byte_len: 4,
            dst_offset: count_staging_bytes,
        });
        count_staging_bytes = count_staging_bytes.saturating_add(4);
    }

    if !count_jobs.is_empty() {
        match execute_staged_buffer_reads(host, count_staging_bytes, &count_jobs) {
            StagedBatchOutcome::InitFailed => {
                for job in &count_jobs {
                    skipped_in_phase1[job.tag] = true;
                    let p = &pending[job.tag];
                    if let Some(report) = passes
                        .get_mut(p.pass_idx)
                        .and_then(|pass| pass.indirect_args.get_mut(p.entry_idx))
                    {
                        report.skip_reason = Some("readback_init_failed");
                    }
                }
            }
            StagedBatchOutcome::ReadbackFailed => {
                for job in &count_jobs {
                    skipped_in_phase1[job.tag] = true;
                    let p = &pending[job.tag];
                    if let Some(report) = passes
                        .get_mut(p.pass_idx)
                        .and_then(|pass| pass.indirect_args.get_mut(p.entry_idx))
                    {
                        report.skip_reason = Some("count_readback_failed");
                    }
                }
            }
            StagedBatchOutcome::Completed(results) => {
                for (idx, res) in results {
                    let p = &pending[idx];
                    let report = passes
                        .get_mut(p.pass_idx)
                        .and_then(|pass| pass.indirect_args.get_mut(p.entry_idx));
                    match res {
                        Ok(bytes) if bytes.len() == 4 => {
                            let w = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                            count_words[idx] = Some(w);
                            charged = charged.saturating_add(4);
                            if let Some(rep) = report {
                                rep.count_word = Some(w);
                            }
                        }
                        Ok(_) => {
                            skipped_in_phase1[idx] = true;
                            if let Some(rep) = report {
                                rep.skip_reason = Some("count_readback_failed");
                            }
                        }
                        Err(reason) => {
                            skipped_in_phase1[idx] = true;
                            if let Some(rep) = report {
                                rep.skip_reason = Some(reason);
                            }
                        }
                    }
                }
            }
        }
    }

    // Phase 2: plan clamped argument reads and copy into one shared staging buffer.
    let mut arg_jobs: Vec<StagedCopyJob> = Vec::new();
    let mut arg_plans: Vec<Option<IndirectTuplePlan>> = vec![None; pending.len()];
    let mut arg_staging_bytes: u64 = 0;

    for &idx in &relevant {
        if skipped_in_phase1[idx] {
            continue;
        }
        let p = &pending[idx];
        let Some(report) = passes
            .get_mut(p.pass_idx)
            .and_then(|pass| pass.indirect_args.get_mut(p.entry_idx))
        else {
            continue;
        };
        let Some(live_arg) = p
            .arg_resource
            .current_live_buffer_no_import()
            .filter(|live| live.buf_id == p.arg_buf_id)
        else {
            report.skip_reason = Some("buffer_evicted");
            continue;
        };
        let Ok(live_desc) = host.buffer_desc(live_arg.buf_id) else {
            report.skip_reason = Some("buffer_unresolved");
            continue;
        };
        if !live_desc.usage.copy_source {
            report.skip_reason = Some("not_copy_source");
            continue;
        }
        let available = clamped_remaining_bytes(
            &p.arg_resource,
            p.arg_host_offset,
            live_arg.host_offset,
            live_desc.size,
        );
        let plan = match plan_indirect_tuples(
            p.kind,
            p.stride,
            p.max_command_count,
            count_words[idx],
            available,
            MAX_INDIRECT_TUPLES_PER_CAPTURE,
        ) {
            Ok(plan) => plan,
            Err(reason) => {
                report.skip_reason = Some(reason);
                if reason == "buffer_too_small" {
                    report.truncated = true;
                    report.truncation_reason = Some("buffer_bounds_clamped");
                    any_truncated = true;
                }
                continue;
            }
        };
        report.truncated = plan.truncated;
        report.truncation_reason = plan.truncation_reason;
        if plan.truncated {
            any_truncated = true;
        }
        if plan.tuple_count == 0 || plan.read_bytes == 0 {
            continue;
        }
        if bytes_used
            .saturating_add(charged)
            .saturating_add(arg_staging_bytes)
            .saturating_add(plan.read_bytes)
            > max_bytes
        {
            report.skip_reason = Some("budget_exceeded");
            report.truncated = true;
            report.truncation_reason.get_or_insert("budget_exceeded");
            any_truncated = true;
            continue;
        }
        arg_plans[idx] = Some(plan);
        arg_jobs.push(StagedCopyJob {
            tag: idx,
            src_buf: p.arg_buf_id,
            src_offset: p.arg_host_offset,
            byte_len: plan.read_bytes,
            dst_offset: arg_staging_bytes,
        });
        arg_staging_bytes = arg_staging_bytes.saturating_add(plan.read_bytes);
    }

    if !arg_jobs.is_empty() {
        match execute_staged_buffer_reads(host, arg_staging_bytes, &arg_jobs) {
            StagedBatchOutcome::InitFailed => {
                for job in &arg_jobs {
                    let p = &pending[job.tag];
                    if let Some(report) = passes
                        .get_mut(p.pass_idx)
                        .and_then(|pass| pass.indirect_args.get_mut(p.entry_idx))
                    {
                        report.skip_reason = Some("readback_init_failed");
                    }
                }
            }
            StagedBatchOutcome::ReadbackFailed => {
                for job in &arg_jobs {
                    let p = &pending[job.tag];
                    if let Some(report) = passes
                        .get_mut(p.pass_idx)
                        .and_then(|pass| pass.indirect_args.get_mut(p.entry_idx))
                    {
                        report.skip_reason = Some("readback_failed");
                    }
                }
            }
            StagedBatchOutcome::Completed(results) => {
                for (idx, res) in results {
                    let p = &pending[idx];
                    let Some(report) = passes
                        .get_mut(p.pass_idx)
                        .and_then(|pass| pass.indirect_args.get_mut(p.entry_idx))
                    else {
                        continue;
                    };
                    match res {
                        Ok(bytes) => {
                            if let Some(plan) = arg_plans[idx] {
                                report.tuples = decode_indirect_tuples(
                                    p.kind,
                                    p.stride,
                                    plan.tuple_count,
                                    &bytes,
                                );
                                charged = charged.saturating_add(plan.read_bytes);
                            }
                        }
                        Err(reason) => {
                            report.skip_reason = Some(reason);
                        }
                    }
                }
            }
        }
    }

    (charged, any_truncated)
}
