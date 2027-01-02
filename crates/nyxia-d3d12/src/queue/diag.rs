//! Shared bounded diagnostics, error sanitization, and trace helpers for `ID3D12CommandQueue`.

use std::ffi::c_void;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use gantry_host_api::GpuError;

use crate::com::{E_NOTIMPL, HRESULT};
use crate::types::D3D12_COMMAND_QUEUE_DESC;

use super::{
    QUEUE_EXECUTE_COMMAND_LISTS_X_TRACE_CAP, QUEUE_RESUME_X_TRACE_CAP, QUEUE_SUSPEND_X_TRACE_CAP,
    XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_SLOT, XBOX_QUEUE_EXT_BASE_SLOT, XBOX_QUEUE_EXT_SLOT_COUNT,
};

pub(super) fn ext_slot_index(slot: u32) -> Option<usize> {
    let index = slot.checked_sub(XBOX_QUEUE_EXT_BASE_SLOT)?;
    let index = usize::try_from(index).ok()?;
    (index < XBOX_QUEUE_EXT_SLOT_COUNT).then_some(index)
}

pub(super) fn mark_first_hit(mask: &AtomicU64, index: usize) -> bool {
    if index >= XBOX_QUEUE_EXT_SLOT_COUNT || index >= u64::BITS as usize {
        return false;
    }
    let bit = 1u64 << index;
    mask.fetch_or(bit, Ordering::Relaxed) & bit == 0
}

pub(super) fn format_ext_slot_trace(
    slot: u32,
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) -> String {
    format!(
        "[nyxia-d3d12] ID3D12CommandQueue.ext_slot[{slot}] (this={this:p}, a1={arg1:#x}, a2={arg2:#x}, a3={arg3:#x}) -> hr={}",
        crate::trace::format_hr(E_NOTIMPL)
    )
}

pub(super) fn trace_queue_ext_slot(
    index: usize,
    this: *mut c_void,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    if index >= XBOX_QUEUE_EXT_SLOT_COUNT {
        return;
    }
    let slot = XBOX_QUEUE_EXT_BASE_SLOT + index as u32;
    if ext_slot_index(slot) != Some(index) {
        return;
    }
    static HIT_MASK: AtomicU64 = AtomicU64::new(0);
    if !mark_first_hit(&HIT_MASK, index) {
        return;
    }
    eprintln!("{}", format_ext_slot_trace(slot, this, arg1, arg2, arg3));
}

/// Process-wide cap on always-on queue failure warning lines.
pub(super) const QUEUE_SUBMIT_WARN_CAP: u32 = 8;

/// Process-wide cap on `NYXIA_TRACE_D3D12`-gated successful-submit trace lines.
pub(super) const QUEUE_SUBMIT_TRACE_CAP: u32 = 64;

/// Maximum characters kept for each of the debug and display error portions.
pub(super) const QUEUE_DIAG_ERROR_TEXT_MAX_CHARS: usize = 120;

/// Fixed suppression notice emitted once after the failure warning cap is reached.
const QUEUE_SUBMIT_SUPPRESSED_NOTICE: &str = "[nyxia-d3d12] ID3D12CommandQueue diagnostics: further submit failure warnings suppressed (cap=8 per process)";

/// Queue operation named in a diagnostic line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QueueDiagOperation {
    ExecuteCommandLists,
    Signal,
    Wait,
}

impl QueueDiagOperation {
    fn label(self) -> &'static str {
        match self {
            QueueDiagOperation::ExecuteCommandLists => "ExecuteCommandLists",
            QueueDiagOperation::Signal => "Signal",
            QueueDiagOperation::Wait => "Wait",
        }
    }
}

/// Stage of a queue operation that failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QueueDiagStage {
    FlushUploads,
    #[cfg(test)]
    CreateCommandList,
    #[cfg(test)]
    BeginCommandList,
    #[cfg(test)]
    EndCommandList,
    Replay,
    ReaperFailed,
    BvhValidateWait,
    ShadowPreSubmitFlush,
    ShadowDescReconcileWait,
    Submit,
}

impl QueueDiagStage {
    fn label(self) -> &'static str {
        match self {
            QueueDiagStage::FlushUploads => "flush_uploads",
            #[cfg(test)]
            QueueDiagStage::CreateCommandList => "create_command_list",
            #[cfg(test)]
            QueueDiagStage::BeginCommandList => "begin_command_list",
            #[cfg(test)]
            QueueDiagStage::EndCommandList => "end_command_list",
            QueueDiagStage::Replay => "replay",
            QueueDiagStage::ReaperFailed => "reaper_failed",
            QueueDiagStage::BvhValidateWait => "bvh_validate_wait",
            QueueDiagStage::ShadowPreSubmitFlush => "shadow_pre_submit_flush",
            QueueDiagStage::ShadowDescReconcileWait => "shadow_desc_reconcile_wait",
            QueueDiagStage::Submit => "submit",
        }
    }
}

/// Outcome rendered by the pure queue diagnostic formatter.
pub(super) enum QueueDiagOutcome<'a> {
    Ok,
    Failed(&'a GpuError),
}

/// Pure single-line formatter shared by failure warnings and success traces.
///
/// Takes no pointers or guest memory and performs no environment read, atomic access,
/// stderr write, or global-state mutation.
pub(super) fn format_queue_submit_diag(
    operation: QueueDiagOperation,
    stage: QueueDiagStage,
    desc: D3D12_COMMAND_QUEUE_DESC,
    command_lists: u32,
    segments: usize,
    fence_value: Option<u64>,
    resubmitted: Option<bool>,
    outcome: QueueDiagOutcome<'_>,
) -> String {
    let fence = match fence_value {
        Some(value) => format!(", fence_value={value}"),
        None => String::new(),
    };
    let resubmit = match resubmitted {
        Some(value) => format!(", resubmitted={value}"),
        None => String::new(),
    };
    match outcome {
        QueueDiagOutcome::Ok => format!(
            "[nyxia-d3d12] ID3D12CommandQueue::{} {} ok: queue={{type={}, priority={}, flags={:#x}, node_mask={:#x}}}{fence}, command_lists={command_lists}, segments={segments}{resubmit}",
            operation.label(),
            stage.label(),
            desc.ty,
            desc.priority,
            desc.flags,
            desc.node_mask,
        ),
        QueueDiagOutcome::Failed(error) => format!(
            "[nyxia-d3d12] ID3D12CommandQueue::{} {} failed: queue={{type={}, priority={}, flags={:#x}, node_mask={:#x}}}{fence}, command_lists={command_lists}, segments={segments}{resubmit}, error={}",
            operation.label(),
            stage.label(),
            desc.ty,
            desc.priority,
            desc.flags,
            desc.node_mask,
            format_gpu_error(error),
        ),
    }
}

/// Render a `GpuError` as bounded single-line `<Debug> (<sanitized Display>)` text.
///
/// Formats through `Debug` and `Display` only, so the non-exhaustive Gantry enum can grow
/// without changes here.
pub(super) fn format_gpu_error(error: &GpuError) -> String {
    format!(
        "{} ({})",
        sanitize_diag_text(&format!("{error:?}"), QUEUE_DIAG_ERROR_TEXT_MAX_CHARS),
        sanitize_diag_text(&format!("{error}"), QUEUE_DIAG_ERROR_TEXT_MAX_CHARS),
    )
}

/// Sanitize arbitrary error text into one printable, character-bounded fragment.
///
/// Iterates by `char` so multi-byte UTF-8 is never split, escapes control characters so
/// one error cannot inject extra log lines, and stops after `max_chars` input characters
/// with a trailing `...` when truncated.
pub(super) fn sanitize_diag_text(text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut taken = 0usize;
    let mut truncated = false;
    for ch in text.chars() {
        if taken >= max_chars {
            truncated = true;
            break;
        }
        match ch {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{2028}' => out.push_str("\\u{2028}"),
            '\u{2029}' => out.push_str("\\u{2029}"),
            c if c.is_control() => {
                out.push_str(&format!("\\u{{{:04x}}}", c as u32));
            }
            c => out.push(c),
        }
        taken += 1;
    }
    if truncated {
        out.push_str("...");
    }
    out
}

/// Emit one queue diagnostic line to stderr, ignoring any write error.
pub(super) fn emit_queue_diag_line(line: &str) {
    use std::io::Write as _;
    let _ = writeln!(std::io::stderr().lock(), "{line}");
}

/// Process-wide `SuspendX` trace counter; touched only when `NYXIA_TRACE_D3D12` is set.
static QUEUE_SUSPEND_X_TRACE_STATE: AtomicU32 = AtomicU32::new(0);

/// Process-wide `ResumeX` trace counter; touched only when `NYXIA_TRACE_D3D12` is set.
static QUEUE_RESUME_X_TRACE_STATE: AtomicU32 = AtomicU32::new(0);

fn format_suspend_x_trace(flags: u32, hr: HRESULT) -> String {
    format!(
        "[nyxia-d3d12] ID3D12CommandQueue::SuspendX (flags={flags:#x}) -> hr={}",
        crate::trace::format_hr(hr)
    )
}

fn format_resume_x_trace(hr: HRESULT) -> String {
    format!(
        "[nyxia-d3d12] ID3D12CommandQueue::ResumeX -> hr={}",
        crate::trace::format_hr(hr)
    )
}

pub(super) fn trace_suspend_x(flags: u32, hr: HRESULT) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    if !claim_queue_trace_slot(
        &QUEUE_SUSPEND_X_TRACE_STATE,
        true,
        QUEUE_SUSPEND_X_TRACE_CAP,
    ) {
        return;
    }
    emit_queue_diag_line(&format_suspend_x_trace(flags, hr));
}

pub(super) fn trace_resume_x(hr: HRESULT) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    if !claim_queue_trace_slot(&QUEUE_RESUME_X_TRACE_STATE, true, QUEUE_RESUME_X_TRACE_CAP) {
        return;
    }
    emit_queue_diag_line(&format_resume_x_trace(hr));
}

/// Compute `(max_rgb, max_alpha, nonzero_px)` over tightly-packed RGBA8 bytes.
pub(super) fn compute_rgba8_pixel_stats(rgba8: &[u8]) -> (u8, u8, u64) {
    let mut max_rgb = 0u8;
    let mut max_alpha = 0u8;
    let mut nonzero_px = 0u64;
    for px in rgba8.chunks_exact(4) {
        let rgb = px[0].max(px[1]).max(px[2]);
        if rgb > max_rgb {
            max_rgb = rgb;
        }
        if px[3] > max_alpha {
            max_alpha = px[3];
        }
        if (px[0] | px[1] | px[2] | px[3]) != 0 {
            nonzero_px += 1;
        }
    }
    (max_rgb, max_alpha, nonzero_px)
}

/// Process-wide `ExecuteCommandListsX` trace counter; touched only when `NYXIA_TRACE_D3D12` is set.
static QUEUE_EXECUTE_COMMAND_LISTS_X_TRACE_STATE: AtomicU32 = AtomicU32::new(0);

fn format_execute_command_lists_x_trace(
    num_command_lists: u32,
    frame_pipeline_token: u64,
    flags: u32,
    hr: HRESULT,
) -> String {
    format!(
        "[nyxia-d3d12] ID3D12CommandQueue::ExecuteCommandListsX(slot={XBOX_QUEUE_EXECUTE_COMMAND_LISTS_X_SLOT}, count={num_command_lists}, token={frame_pipeline_token}, flags={flags:#x}) -> hr={}",
        crate::trace::format_hr(hr)
    )
}

pub(super) fn trace_execute_command_lists_x(
    num_command_lists: u32,
    frame_pipeline_token: u64,
    flags: u32,
    hr: HRESULT,
) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    if !claim_queue_trace_slot(
        &QUEUE_EXECUTE_COMMAND_LISTS_X_TRACE_STATE,
        true,
        QUEUE_EXECUTE_COMMAND_LISTS_X_TRACE_CAP,
    ) {
        return;
    }
    emit_queue_diag_line(&format_execute_command_lists_x_trace(
        num_command_lists,
        frame_pipeline_token,
        flags,
        hr,
    ));
}

/// Process-wide failure warning counter; touched only on failure paths.
static QUEUE_SUBMIT_WARN_STATE: AtomicU32 = AtomicU32::new(0);

/// Process-wide successful-submit trace counter; touched only when trace is enabled.
static QUEUE_SUBMIT_TRACE_STATE: AtomicU32 = AtomicU32::new(0);

/// Decision returned by the pure bounded-claim gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QueueDiagDecision {
    Emit,
    SuppressedNotice,
    Drop,
}

/// Saturating increment returning the previous value.
///
/// Never wraps: at `u32::MAX` the counter stays put and `u32::MAX` is returned.
fn increment_saturating(counter: &AtomicU32) -> u32 {
    let mut current = counter.load(Ordering::Relaxed);
    loop {
        if current == u32::MAX {
            return current;
        }
        match counter.compare_exchange_weak(
            current,
            current + 1,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return current,
            Err(actual) => current = actual,
        }
    }
}

/// Claim one bounded failure-diagnostic slot from `counter`.
pub(super) fn claim_queue_diag_slot(counter: &AtomicU32, cap: u32) -> QueueDiagDecision {
    let prev = increment_saturating(counter);
    if prev < cap {
        QueueDiagDecision::Emit
    } else if prev == cap {
        QueueDiagDecision::SuppressedNotice
    } else {
        QueueDiagDecision::Drop
    }
}

/// Claim one bounded successful-submit trace slot.
///
/// Returns `false` before touching `counter` when `enabled` is `false`.
pub(super) fn claim_queue_trace_slot(counter: &AtomicU32, enabled: bool, cap: u32) -> bool {
    if !enabled {
        return false;
    }
    increment_saturating(counter) < cap
}

/// Process-wide one-shot guard ensuring `[nyxia-d3d12] device_lost_shadow_diag ...` prints at
/// most once per process (`#1064`).
static DEVICE_LOST_SHADOW_DIAG_EMITTED: AtomicBool = AtomicBool::new(false);

fn format_hex_prefix_8(bytes: [u8; 8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(16);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Pure single-line privacy-safe formatter for the one-shot `DeviceLost` shadow diagnostic dump
/// (`#1064`). Emits strictly numeric counts, 16-char lowercase hex hash prefixes, offsets/sizes,
/// and boolean flags — zero paths, raw host pointers, guest VAs, or title strings.
pub(super) fn format_device_lost_shadow_diag(
    milestones: &crate::trace::GpuExecutionMilestonesSnapshot,
    bvh: Option<crate::rt_control::BvhTelemetrySnapshot>,
    ring: &crate::cmdlist::shadow_arena::ShadowDiagRingSnapshot,
    ownership: crate::cmdlist::shadow_arena::ShadowOwnershipTelemetry,
) -> String {
    let mut out = format!(
        "[nyxia-d3d12] device_lost_shadow_diag diag_shadow_copy_src_shadow_hits={} diag_shadow_copy_src_guest_fallbacks={} diag_shadow_copy_hybrid_splits={} ownership={{promotions={},gap_copies={},cpu_invalidations={},coherent_page_invalidations={},pre_submit_flushes={},pre_submit_copy_bytes={}}}",
        milestones.diag_shadow_copy_src_shadow_hits,
        milestones.diag_shadow_copy_src_guest_fallbacks,
        milestones.diag_shadow_copy_hybrid_splits,
        ownership.promotions,
        ownership.gap_copies,
        ownership.cpu_invalidations,
        ownership.coherent_page_invalidations,
        ownership.pre_submit_flushes,
        ownership.pre_submit_copy_bytes,
    );
    match bvh {
        Some(b) => {
            let _ = write!(
                out,
                " bvh={{box16={},box32={},tri={},tri_hits={},box_hits={},invalid={},tri_bad={},translate_invalid={}}}",
                b.box16_tests,
                b.box32_tests,
                b.tri_tests,
                b.tri_hits,
                b.box_hits,
                b.invalid_nodes,
                b.tri_bad_or_degenerate,
                b.translate_invalid_nodes,
            );
        }
        None => {
            out.push_str(" bvh=none");
        }
    }
    out.push_str(" rt_dispatches=[");
    for (i, d) in ring.rt_dispatches.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{pso_hash={},kind={},grid={}x{}x{},shadow_slabs={}}}",
            format_hex_prefix_8(d.pso_hash_prefix),
            d.kind,
            d.grid[0],
            d.grid[1],
            d.grid[2],
            d.shadow_slabs,
        );
    }
    out.push_str("] shadow_copies=[");
    for (i, c) in ring.shadow_copies.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{src_off={:#x},dst_off={:#x},len={},src_shadowed={},src_guest_fallback={},dst_shadowed={},sub_copies={}}}",
            c.src_off,
            c.dst_off,
            c.len,
            c.src_shadowed,
            c.src_guest_fallback,
            c.dst_shadowed,
            c.sub_copies,
        );
    }
    out.push(']');
    out
}

/// Emit the one-shot `DeviceLost` shadow diagnostic line through `emit` at most once per `guard`
/// (`#1064`). Evaluates `capture` strictly after claiming `guard` so readbacks run at most once.
/// Returns `true` iff this call claimed the guard and emitted the line.
pub(super) fn emit_device_lost_shadow_diag_once_with<F, E>(
    guard: &AtomicBool,
    error: &GpuError,
    capture: F,
    mut emit: E,
) -> bool
where
    F: FnOnce() -> (
        crate::trace::GpuExecutionMilestonesSnapshot,
        Option<crate::rt_control::BvhTelemetrySnapshot>,
        crate::cmdlist::shadow_arena::ShadowDiagRingSnapshot,
        crate::cmdlist::shadow_arena::ShadowOwnershipTelemetry,
    ),
    E: FnMut(&str),
{
    if !matches!(error, GpuError::DeviceLost) {
        return false;
    }
    if guard.swap(true, Ordering::AcqRel) {
        return false;
    }
    let (milestones, bvh, ring, ownership) = capture();
    let line = format_device_lost_shadow_diag(&milestones, bvh, &ring, ownership);
    emit(&line);
    true
}

#[inline]
fn shadow_diag_active() -> bool {
    crate::rt_control::env_diag_psb_uma_mode() == crate::rt_control::DiagPsbUmaMode::ShadowArena
        || crate::cmdlist::shadow_arena::has_shadow_diag_ring_entries()
        || crate::trace::gpu_execution_milestones()
            .diag_shadow_slabs_created
            .load(Ordering::Acquire)
            > 0
        || crate::trace::gpu_execution_milestones()
            .diag_shadow_admitted
            .load(Ordering::Acquire)
            > 0
}

fn maybe_emit_device_lost_shadow_diag(error: &GpuError) {
    if !matches!(error, GpuError::DeviceLost) || !shadow_diag_active() {
        return;
    }
    let _ = emit_device_lost_shadow_diag_once_with(
        &DEVICE_LOST_SHADOW_DIAG_EMITTED,
        error,
        || {
            (
                crate::trace::snapshot_gpu_execution_milestones(),
                crate::rt_control::snapshot_global_bvh_telemetry(),
                crate::cmdlist::shadow_arena::snapshot_shadow_diag_ring(),
                crate::cmdlist::shadow_arena::snapshot_global_shadow_ownership_telemetry(),
            )
        },
        emit_queue_diag_line,
    );
}

/// Always-on bounded failure diagnostic, independent of `NYXIA_TRACE_D3D12`.
pub(super) fn report_queue_diag_failure(
    operation: QueueDiagOperation,
    stage: QueueDiagStage,
    desc: D3D12_COMMAND_QUEUE_DESC,
    command_lists: u32,
    segments: usize,
    fence_value: Option<u64>,
    resubmitted: Option<bool>,
    error: &GpuError,
) {
    maybe_emit_device_lost_shadow_diag(error);
    match claim_queue_diag_slot(&QUEUE_SUBMIT_WARN_STATE, QUEUE_SUBMIT_WARN_CAP) {
        QueueDiagDecision::Emit => {
            let line = format_queue_submit_diag(
                operation,
                stage,
                desc,
                command_lists,
                segments,
                fence_value,
                resubmitted,
                QueueDiagOutcome::Failed(error),
            );
            emit_queue_diag_line(&line);
        }
        QueueDiagDecision::SuppressedNotice => {
            emit_queue_diag_line(QUEUE_SUBMIT_SUPPRESSED_NOTICE);
        }
        QueueDiagDecision::Drop => {}
    }
}

/// Gated, bounded successful-submit trace; zero-cost when `NYXIA_TRACE_D3D12` is unset.
pub(super) fn trace_queue_submit_ok(
    operation: QueueDiagOperation,
    desc: D3D12_COMMAND_QUEUE_DESC,
    command_lists: u32,
    segments: usize,
    fence_value: Option<u64>,
) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    if !claim_queue_trace_slot(
        &QUEUE_SUBMIT_TRACE_STATE,
        crate::trace::d3d12_trace_enabled(),
        QUEUE_SUBMIT_TRACE_CAP,
    ) {
        return;
    }
    let line = format_queue_submit_diag(
        operation,
        QueueDiagStage::Submit,
        desc,
        command_lists,
        segments,
        fence_value,
        None,
        QueueDiagOutcome::Ok,
    );
    emit_queue_diag_line(&line);
}

#[cfg(test)]
mod device_lost_shadow_diag_tests {
    use super::*;
    use crate::cmdlist::shadow_arena::{
        ShadowCopyPlanDiagEntry, ShadowDiagRingSnapshot, ShadowRtDispatchDiagEntry,
    };
    use crate::rt_control::BvhTelemetrySnapshot;
    use crate::trace::GpuExecutionMilestonesSnapshot;

    #[test]
    fn device_lost_shadow_diag_emits_once_and_formats_privacy_safe_fields() {
        let guard = AtomicBool::new(false);
        let mut lines: Vec<String> = Vec::new();
        let milestones = GpuExecutionMilestonesSnapshot {
            diag_shadow_copy_src_shadow_hits: 11,
            diag_shadow_copy_src_guest_fallbacks: 4,
            diag_shadow_copy_hybrid_splits: 2,
            ..Default::default()
        };
        let bvh = Some(BvhTelemetrySnapshot {
            box16_tests: 100,
            box32_tests: 200,
            tri_tests: 300,
            tri_hits: 40,
            box_hits: 50,
            invalid_nodes: 3,
            tri_bad_or_degenerate: 1,
            translate_invalid_nodes: 2,
            ..Default::default()
        });
        let ring = ShadowDiagRingSnapshot {
            rt_dispatches: vec![ShadowRtDispatchDiagEntry {
                pso_hash_prefix: [0xde, 0xad, 0xbe, 0xef, 0x01, 0x23, 0x45, 0x67],
                kind: "rt_bvh_traversal",
                grid: [32, 16, 1],
                shadow_slabs: 5,
            }],
            shadow_copies: vec![ShadowCopyPlanDiagEntry {
                src_off: 0x1000,
                dst_off: 0x2000,
                len: 4096,
                src_shadowed: true,
                src_guest_fallback: true,
                dst_shadowed: false,
                sub_copies: 3,
            }],
        };

        let ownership = crate::cmdlist::shadow_arena::ShadowOwnershipTelemetry {
            promotions: 7,
            gap_copies: 9,
            cpu_invalidations: 3,
            coherent_page_invalidations: 5,
            pre_submit_flushes: 4,
            pre_submit_copy_bytes: 16384,
        };

        // Non-DeviceLost errors never trigger the one-shot shadow dump.
        assert!(!emit_device_lost_shadow_diag_once_with(
            &guard,
            &GpuError::Timeout,
            || (milestones, bvh, ring.clone(), ownership),
            |s| lines.push(s.to_string()),
        ));
        assert!(lines.is_empty());
        assert!(!guard.load(Ordering::Acquire));

        // First DeviceLost emits once.
        assert!(emit_device_lost_shadow_diag_once_with(
            &guard,
            &GpuError::DeviceLost,
            || (milestones, bvh, ring.clone(), ownership),
            |s| lines.push(s.to_string()),
        ));
        assert_eq!(lines.len(), 1);
        let line = &lines[0];
        assert!(line.starts_with("[nyxia-d3d12] device_lost_shadow_diag "));
        assert!(line.contains("diag_shadow_copy_src_shadow_hits=11"));
        assert!(line.contains("diag_shadow_copy_src_guest_fallbacks=4"));
        assert!(line.contains("diag_shadow_copy_hybrid_splits=2"));
        assert!(line.contains(
            "ownership={promotions=7,gap_copies=9,cpu_invalidations=3,coherent_page_invalidations=5,pre_submit_flushes=4,pre_submit_copy_bytes=16384}"
        ));
        assert!(line.contains(
            "bvh={box16=100,box32=200,tri=300,tri_hits=40,box_hits=50,invalid=3,tri_bad=1,translate_invalid=2}"
        ));
        assert!(line.contains(
            "rt_dispatches=[{pso_hash=deadbeef01234567,kind=rt_bvh_traversal,grid=32x16x1,shadow_slabs=5}]"
        ));
        assert!(line.contains(
            "shadow_copies=[{src_off=0x1000,dst_off=0x2000,len=4096,src_shadowed=true,src_guest_fallback=true,dst_shadowed=false,sub_copies=3}]"
        ));
        assert!(!line.contains('\n'));

        // Subsequent DeviceLost does NOT emit again (and never invokes capture).
        let mut captured_second = false;
        assert!(!emit_device_lost_shadow_diag_once_with(
            &guard,
            &GpuError::DeviceLost,
            || {
                captured_second = true;
                (milestones, None, ring.clone(), ownership)
            },
            |s| lines.push(s.to_string()),
        ));
        assert!(!captured_second);
        assert_eq!(lines.len(), 1);
    }
}
