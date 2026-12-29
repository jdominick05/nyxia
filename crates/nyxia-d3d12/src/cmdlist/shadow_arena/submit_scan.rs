//! Submit-time Loop 3 scan (`#1157`): a title may fill its task buffer after `Dispatch()` and
//! before `ExecuteCommandLists`, so the record-time scan finds no destination. This step reads the
//! recorded task buffers again, shadows and promotes the destinations, and names the lists of the
//! batch whose recorded host segments no longer match, so the queue replays them.
//!
//! The scan never waits for in-flight GPU work: a buffer such work has not finished writing is
//! read as it is, and counted as `still_zero` when it holds no address yet.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use gantry_host_api::{BufferId, CommandListId, GpuError, GpuResult};

use super::deferred_scan::{
    MAX_INDIRECT_VA_SLABS_PER_DISPATCH, MAX_INDIRECT_WRITTEN_RANGES, read_task_buffer,
    resolve_va_write_logical_extent,
};
use super::extent_diag::ExtentSource;
use super::owner::ShadowArenaOwner;
use super::ownership::RangeClassification;
use crate::cmdlist::ID3D12GraphicsCommandList;
use crate::cmdlist::recording::ReplayOp;
use crate::rt_control::DiagPsbUmaMode;
use crate::trace::ShadowSubmitScanCounts;

/// A range this step moved from guest to shadow ownership.
#[derive(Clone, Copy)]
struct PromotedSpan {
    slab_id: BufferId,
    /// The shadow the range was promoted in.
    entry_id: u64,
    start: u64,
    end: u64,
    slab_host_bda: u64,
}

/// Outcome of a submit-time scan that requires replay or changed ownership.
pub(crate) struct SubmitScanBatch {
    forced: Vec<bool>,
    promoted: Vec<PromotedSpan>,
}

impl SubmitScanBatch {
    /// Whether the list at `index` of the batch must be replayed.
    pub(crate) fn forces_replay(&self, index: usize) -> bool {
        self.forced.get(index).copied().unwrap_or(false)
    }

    /// Give the promoted ranges back to the guest after a replay failure, so the originally
    /// recorded segments and every reader of these ranges agree again.
    pub(crate) fn revert(self, sa: &ShadowArenaOwner) {
        revert_spans(sa, &self.promoted);
        crate::trace::record_diag_shadow_submit_scan(&ShadowSubmitScanCounts {
            failures: 1,
            ..ShadowSubmitScanCounts::default()
        });
    }
}

fn revert_spans(sa: &ShadowArenaOwner, spans: &[PromotedSpan]) {
    for span in spans {
        // A shadow evicted or rebuilt since holds ownership that is not this call's to undo.
        if let Some(entry) = sa.get(span.slab_id)
            && entry.entry_id == span.entry_id
        {
            sa.invalidate_entry_range(&entry, span.start, span.end - span.start);
        }
    }
}

/// Task bytes of one record, copied under the recording lock.
struct CopiedScan {
    list: usize,
    candidates: Vec<u64>,
    generation: u64,
}

/// A destination one scan resolved.
struct Target {
    list: usize,
    slab_id: BufferId,
    slab_off: u64,
    va: u64,
    generation: u64,
}

/// Read the scan records of `command_lists`, promote what they now name, and report which lists
/// need replay. `Ok(None)` means nothing changes. Only a lost device is an error.
///
/// Call with no recording, timeline or heap-gate lock held, before any list is materialized.
///
/// # Safety
///
/// Every non-null pointer in `command_lists` must be a live `ID3D12GraphicsCommandList`.
pub(crate) unsafe fn run_submit_scans(
    sa: &ShadowArenaOwner,
    command_lists: &[*mut c_void],
    submit_and_wait: impl FnOnce(CommandListId, Duration) -> GpuResult<()>,
) -> GpuResult<Option<SubmitScanBatch>> {
    // A list without records can still hold a VA table that predates an earlier promotion.
    if sa.lists_with_submit_scans() == 0 && sa.submit_scan_promotion_generation() == 0 {
        return Ok(None);
    }
    log_totals_if_due();
    let started = Instant::now();
    let mut counts = ShadowSubmitScanCounts::default();
    let mut lists = Vec::with_capacity(command_lists.len());
    for &ptr in command_lists {
        // SAFETY: Caller guarantees each non-null pointer is a live command list.
        let Some(list) = (unsafe { ID3D12GraphicsCommandList::from_raw(ptr) }) else {
            return Ok(None);
        };
        lists.push(list);
    }
    let copied = copy_task_buffers(sa, &lists, &mut counts);
    let targets = resolve_targets(sa, copied, &mut counts);
    ensure_target_shadows(sa, &targets, &mut counts);

    let mut promoted: Vec<PromotedSpan> = Vec::new();
    // Lists whose recording predates a promotion of a destination they scan.
    let mut stale = vec![false; lists.len()];
    let mut shadowed: Vec<&Target> = Vec::new();
    for target in &targets {
        if !sa.has_current_shadow(target.slab_id) {
            continue;
        }
        let Some(entry) = sa.get(target.slab_id) else {
            continue;
        };
        let remaining = entry.chunk_remaining(target.slab_off);
        let known = resolve_va_write_logical_extent(sa.buffer_addrs(), target.va);
        sa.note_write_extent(
            ExtentSource::SubmitScan,
            target.slab_id,
            target.slab_off,
            known,
        );
        let len = known.map_or(remaining, |r| r.min(remaining));
        let end = target.slab_off.saturating_add(len).min(entry.total_bytes);
        if target.slab_off >= end {
            continue;
        }
        if entry.classify_range(target.slab_off, end) == RangeClassification::AllShadow {
            shadowed.push(target);
            continue;
        }
        let gaps = entry.guest_gaps(target.slab_off, end);
        match sa.promote_range_to_shadow_at_submit(target.slab_id, target.slab_off, len) {
            Ok(changed) => {
                if changed {
                    // Noted at once so another queue's scan does not treat this as old.
                    sa.note_submit_scan_promotion();
                    counts.ranges_promoted += 1;
                    promoted.extend(gaps.into_iter().map(|(start, end)| PromotedSpan {
                        slab_id: target.slab_id,
                        entry_id: entry.entry_id,
                        start,
                        end,
                        slab_host_bda: entry.slab_host_bda,
                    }));
                }
                shadowed.push(target);
            }
            Err(_) => counts.failures += 1,
        }
    }
    if !promoted.is_empty() {
        // Flush now rather than with the batch so a failing copy can still be undone.
        match sa.flush_pending_pre_submit_copies(sa.host(), submit_and_wait) {
            Ok(_) => {}
            Err(GpuError::DeviceLost) => return Err(GpuError::DeviceLost),
            Err(_) => {
                revert_spans(sa, &promoted);
                promoted.clear();
                shadowed.clear();
                counts.failures += 1;
            }
        }
    }
    let promotion_generation = sa.submit_scan_promotion_generation();
    for target in shadowed {
        if target.generation < promotion_generation {
            stale[target.list] = true;
        }
    }
    for (list, stale) in lists.iter().zip(&mut stale) {
        if has_va_table_older_than(list, promotion_generation) {
            *stale = true;
        }
    }
    counts.stale_lists = stale.iter().filter(|&&s| s).count() as u64;
    if counts == ShadowSubmitScanCounts::default() {
        return Ok(None);
    }
    let forced: Vec<bool> = lists
        .iter()
        .zip(stale)
        .map(|(list, stale)| stale || (!promoted.is_empty() && list_touches(list, &promoted)))
        .collect();
    counts.cpu_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    crate::trace::record_diag_shadow_submit_scan(&counts);
    let changes = !promoted.is_empty() || forced.iter().any(|&f| f);
    Ok(changes.then_some(SubmitScanBatch { forced, promoted }))
}

fn copy_task_buffers(
    sa: &ShadowArenaOwner,
    lists: &[&ID3D12GraphicsCommandList],
    counts: &mut ShadowSubmitScanCounts,
) -> Vec<CopiedScan> {
    let mut copied = Vec::new();
    for (index, list) in lists.iter().enumerate() {
        if list.state.rt_control.diag_psb_uma_mode() != DiagPsbUmaMode::ShadowArena
            || !list.state.rt_control.diag_shadow_loop3_enabled()
        {
            continue;
        }
        let va_query = list.state.virtual_allocation_query();
        let pinner = list.state.memory_pinner();
        let rec = list
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if !rec.closed {
            continue;
        }
        for scan in rec.loop3_scans.scans() {
            counts.scans += 1;
            let inline_block = scan.buffer.buf_id.and_then(|buf_id| {
                rec.inline_upload_blocks
                    .iter()
                    .find(|block| block.buf_id == buf_id)
            });
            let Some(bytes) = read_task_buffer(
                sa,
                &scan.buffer,
                u64::from(scan.stride),
                scan.task_cap,
                va_query.as_ref(),
                pinner.as_deref(),
                inline_block,
            ) else {
                counts.failures += 1;
                continue;
            };
            let mut candidates = Vec::new();
            bytes.for_each_candidate_va(
                scan.stride as usize,
                scan.field_offsets.iter().map(|&o| o as usize),
                |va| candidates.push(va),
            );
            if candidates.is_empty() {
                counts.still_zero += 1;
                continue;
            }
            counts.addresses_found += candidates.len() as u64;
            copied.push(CopiedScan {
                list: index,
                candidates,
                generation: scan.shadow_generation,
            });
        }
    }
    copied
}

fn resolve_targets(
    sa: &ShadowArenaOwner,
    copied: Vec<CopiedScan>,
    counts: &mut ShadowSubmitScanCounts,
) -> Vec<Target> {
    let mut targets = Vec::new();
    for scan in copied {
        let mut slabs: Vec<BufferId> = Vec::new();
        let mut found: BTreeMap<u64, (BufferId, u64)> = BTreeMap::new();
        for va in scan.candidates {
            let Some((slab_id, slab_off)) = sa.buffer_addrs().resolve_uma_slab_for_va(va) else {
                continue;
            };
            let new_slab = !slabs.contains(&slab_id);
            if (new_slab && slabs.len() >= MAX_INDIRECT_VA_SLABS_PER_DISPATCH)
                || found.len() >= MAX_INDIRECT_WRITTEN_RANGES
            {
                counts.refusals += 1;
                continue;
            }
            if new_slab {
                slabs.push(slab_id);
            }
            found.insert(va, (slab_id, slab_off));
        }
        targets.extend(found.into_iter().map(|(va, (slab_id, slab_off))| Target {
            list: scan.list,
            slab_id,
            slab_off,
            va,
            generation: scan.generation,
        }));
    }
    targets
}

fn ensure_target_shadows(
    sa: &ShadowArenaOwner,
    targets: &[Target],
    counts: &mut ShadowSubmitScanCounts,
) {
    let mut seen: Vec<BufferId> = Vec::new();
    for target in targets {
        if seen.contains(&target.slab_id) {
            continue;
        }
        seen.push(target.slab_id);
        match sa.ensure_shadow_for_submit_scan(target.slab_id) {
            Ok(Some(bytes)) => counts.bytes_allocated += bytes,
            Ok(None) => {
                counts.refusals += 1;
                counts.memory_refusals += 1;
            }
            Err(_) => counts.failures += 1,
        }
    }
}

/// Whether the recorded segments of `list` use a VA table built before shadow generation
/// `promotion_generation`, so their writes to ranges promoted since would be dropped.
fn has_va_table_older_than(list: &ID3D12GraphicsCommandList, promotion_generation: u64) -> bool {
    promotion_generation != 0
        && list.state.rt_control.diag_psb_uma_mode() == DiagPsbUmaMode::ShadowArena
        && list
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .oldest_va_table_shadow_generation
            .is_some_and(|oldest| oldest < promotion_generation)
}

/// Shortest time between two `kind=submit_scan` lines.
const LOG_INTERVAL: Duration = Duration::from_millis(500);

/// Print the session totals when they changed (`NYXIA_RT_DIAG_VALIDATE=1`), so a run stopped
/// before it writes a summary still shows them. Never submits or waits for GPU work.
fn log_totals_if_due() {
    static LAST: Mutex<Option<(Instant, String)>> = Mutex::new(None);
    if !crate::rt_control::rt_diag_validate_env_enabled() {
        return;
    }
    let Ok(mut last) = LAST.try_lock() else {
        return;
    };
    if last
        .as_ref()
        .is_some_and(|(at, _)| at.elapsed() < LOG_INTERVAL)
    {
        return;
    }
    let line = format_totals(&crate::trace::snapshot_gpu_execution_milestones());
    if last.as_ref().is_none_or(|(_, previous)| *previous != line) {
        eprintln!("{line}");
    }
    *last = Some((Instant::now(), line));
}

fn format_totals(m: &crate::trace::GpuExecutionMilestonesSnapshot) -> String {
    format!(
        "[nyxia-rt-validate] loop3_diag kind=submit_scan scans={} addresses={} promoted={} replayed={} stale_lists={} still_zero={} refusals={} memory_refusals={} dropped={} failures={} new_shadow_bytes={} cpu_us={}",
        m.diag_shadow_submit_scan_scans,
        m.diag_shadow_submit_scan_addresses_found,
        m.diag_shadow_submit_scan_ranges_promoted,
        m.diag_shadow_submit_scan_lists_replayed,
        m.diag_shadow_submit_scan_stale_lists,
        m.diag_shadow_submit_scan_still_zero,
        m.diag_shadow_submit_scan_refusals,
        m.diag_shadow_submit_scan_memory_refusals,
        m.diag_shadow_submit_scan_records_dropped,
        m.diag_shadow_submit_scan_failures,
        m.diag_shadow_submit_scan_bytes_allocated,
        m.diag_shadow_submit_scan_cpu_us,
    )
}

fn overlaps(start: u64, len: u64, lo: u64, hi: u64) -> bool {
    start < hi && start.saturating_add(len.max(1)) > lo
}

/// Whether replaying `list` would differ from its recorded segments once `spans` are promoted: it
/// binds a VA table, or names one of the ranges by address or buffer. Descriptor tables are
/// patched in place at submit and need no replay.
fn list_touches(list: &ID3D12GraphicsCommandList, spans: &[PromotedSpan]) -> bool {
    let address = |start: u64, len: u64| {
        spans.iter().any(|s| {
            overlaps(
                start,
                len,
                s.slab_host_bda.saturating_add(s.start),
                s.slab_host_bda.saturating_add(s.end),
            )
        })
    };
    let buffer = |id: BufferId, start: u64, len: u64| {
        spans
            .iter()
            .any(|s| s.slab_id == id && overlaps(start, len, s.start, s.end))
    };
    let texel_span = |copy: &gantry_host_api::command::BufferTextureCopy| {
        u64::from(copy.slice_pitch)
            .max(u64::from(copy.row_pitch).saturating_mul(u64::from(copy.extent.height.max(1))))
            .saturating_mul(u64::from(copy.extent.depth.max(1)))
    };
    let rec = list
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.segments
        .iter()
        .flat_map(|segment| &segment.replay_ops)
        .any(|op| match op {
            ReplayOp::SetVaTableRootConstants { .. } => true,
            ReplayOp::SetRootDescriptor(d) | ReplayOp::SetMutatingRootDescriptor(d) => {
                address(d.address, d.size)
            }
            ReplayOp::CopyBuffer(c) => {
                buffer(c.src.buffer, c.src.offset, c.src.size)
                    || buffer(c.dst_buffer, c.dst_offset, c.src.size)
            }
            ReplayOp::CopyBufferToTexture(c) | ReplayOp::CopyTextureToBuffer(c) => {
                buffer(c.buffer, c.buffer_offset, texel_span(c))
            }
            ReplayOp::FillBuffer(f) => buffer(f.buffer, f.offset, f.size),
            ReplayOp::SetVertexBuffers { views, .. } => {
                views.iter().any(|v| buffer(v.buffer, v.offset, v.size))
            }
            ReplayOp::SetIndexBuffer(v) => buffer(v.buffer, v.offset, v.size),
            ReplayOp::DispatchIndirect(a) => address(*a, 12),
            ReplayOp::DispatchIndirectEx(args)
            | ReplayOp::DrawIndirect(args)
            | ReplayOp::DrawIndexedIndirect(args)
            | ReplayOp::DrawMeshTasksIndirect(args) => {
                let span =
                    u64::from(args.count.max(1)).saturating_mul(u64::from(args.stride.max(20)));
                address(args.address, span) || args.count_address.is_some_and(|a| address(a, 4))
            }
            _ => false,
        })
}
