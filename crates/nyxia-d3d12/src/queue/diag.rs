//! Shared bounded diagnostics, error sanitization, and trace helpers for `ID3D12CommandQueue`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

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
    CreateCommandList,
    BeginCommandList,
    EndCommandList,
    Replay,
    ReaperFailed,
    BvhValidateWait,
    Submit,
}

impl QueueDiagStage {
    fn label(self) -> &'static str {
        match self {
            QueueDiagStage::FlushUploads => "flush_uploads",
            QueueDiagStage::CreateCommandList => "create_command_list",
            QueueDiagStage::BeginCommandList => "begin_command_list",
            QueueDiagStage::EndCommandList => "end_command_list",
            QueueDiagStage::Replay => "replay",
            QueueDiagStage::ReaperFailed => "reaper_failed",
            QueueDiagStage::BvhValidateWait => "bvh_validate_wait",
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
