//! Ordered run-outcome verdict classifier.
//!
//! Classifies how a run ended from `stderr.log` (in exact line order) and
//! `summary.json`, enforcing the causal rule that any `DeviceLost` or
//! `session_host closed` line appearing after `"Guest faulted"` is a teardown
//! consequence and NEVER a graphics fault.
//!
//! # Decision Table
//!
//! Rows are evaluated top to bottom; the first matching row decides `verdict`
//! and `remarks`.
//!
//! | Row | Graphics fault | Fault in log | Watchdog | Stop line | `summary.json` status | Frames after watchdog | Verdict | Remarks |
//! |---|---|---|---|---|---|---|---|---|
//! | 1 | yes (pre-fault) | any | any | any | any | any | `graphics_fault` | watchdogs before first graphics-fault line (all if summary-only) |
//! | 2 | no | none or worker | any | no | `RUNNING` (or periodic) | any | `still_running` | all watchdogs |
//! | 3 | no | none or worker | any | yes | not `FAULTED` (or none) | any | `asked_to_close` | all watchdogs |
//! | 4 | no | none or worker | any | no | `EXITED`, `TIMEOUT`, `MAP_OK`, or `INIT_OK` | any | `asked_to_close` | all watchdogs |
//! | 5 | no | `main` (`Guest faulted`), or none/worker (not matched by rows 2-4) | unrecovered candidate | any if `main`/`FAULTED`, else no | any if `main`, else `FAULTED` / none / other | no | `guest_watchdog` | watchdogs earlier than fatal watchdog |
//! | 6 | no | `main` (`Guest faulted`) | none, recovered, or unrecovered with frames after | any | any | any (`yes` if matching unrecovered) | `guest_fault_main_thread` | watchdogs before `Guest faulted` |
//! | 7 | no | none or worker | none, recovered, or unrecovered with frames after | any | `FAULTED` | any (`yes` if unrecovered) | `guest_fault_main_thread` | all watchdogs |
//! | 8 | no | worker (non-watchdog `worker_fault_recovery`) | none, recovered, or unrecovered with frames after | no | none or other | any (`yes` if unrecovered) | `guest_fault_other_thread` | all watchdogs |
//! | 9 | no | none | none, recovered, or unrecovered with frames after | no | none or other | any (`yes` if unrecovered) | `unknown` | all watchdogs |
//!
//! Input definitions:
//!
//! - **Graphics fault (`yes` = pre-fault):** any of:
//!   1. non-informational `[vk-fault]` before `Guest faulted`;
//!   2. `device_lost_submissions=<N>` (`N > 0`) in `stderr.log` before `Guest faulted`;
//!   3. `[nyxia-frame] gpu_fault` or `[nyxia-d3d12] device_lost_shadow_diag` before
//!      `Guest faulted`, any stop line, and `session_host closed`;
//!   4. informational `[vk-fault]` (`VK_EXT_device_fault not enabled`) before
//!      `Guest faulted` paired with queue `DeviceLost` before `Guest faulted`,
//!      any stop line, and `session_host closed` (an earlier recovered or
//!      SEH-handled `[nyxia-veh]` fault does not block this);
//!   5. `summary.json` `device_lost_submissions > 0` or
//!      `gpu_milestones.diag_psb_uma_gpu_faults > 0` when neither `Guest faulted`
//!      nor `session_host closed` exists, or `frame_cost.snapshot == "gpu_fault"`
//!      when no `Guest faulted` line exists.
//! - **Fault in log:** `main` is `"Guest faulted"` or
//!   `"guest faulted during boot-probe entry"`; `worker` is a
//!   `[nyxia-kernel] worker_fault_recovery` line not matching a watchdog, or a
//!   `Worker Faults Recovered:` line whose `count` (default 1) exceeds the
//!   number of watchdogs recovered by `worker_fault_recovery`, with no `main`
//!   line.
//! - **Watchdog:** a `[nyxia-veh] guest fault` whose context line reports
//!   `ms_since_present >= 25_000`. It is an **unrecovered candidate** only when
//!   not matched by `worker_fault_recovery`, not logged after `Guest faulted`,
//!   not conflicting with `Guest faulted`'s exception code or RVA, and not
//!   superseded (before `Guest faulted`, when present) by a distinctly later
//!   (`> 1 s`, or `> 20` lines where a time is missing) unrecovered
//!   non-watchdog guest fault or later watchdog.
//! - **Stop line:** `[nyxia-app] session stop`,
//!   `[nyxia-d3d12] first Present after exit request`,
//!   `Guest returned exit code`, or `[nyxia-boot] ... status=EXITED`.
//! - **`summary.json` status:** `RUNNING` includes an absent status whose
//!   `frame_cost.snapshot == "periodic"`. `none or other` covers a missing,
//!   empty, or truncated `summary.json`, `ERROR`, or an unrecognized status.
//! - **Frames after watchdog:** a `[nyxia-frame]` or `[nyxia-frame-gpu]` line
//!   logged after the watchdog's context line (and before `Guest faulted` when
//!   present).

use std::path::Path;

use serde::Serialize;

use crate::formats::{
    FaultParser, ParsedFault, is_vk_fault_informational, parse_device_lost_submissions,
    parse_nyxia_frame, parse_nyxia_frame_gpu, parse_session_stop,
};
use crate::log_stream::{clip_line, contains_ascii_case_insensitive, stream_lines};
use crate::summary::{RunSummary, SummaryLoad};

/// Minimum `ms_since_present` on a `[nyxia-veh]` guest fault treated as the
/// guest's own ~30 s render/hang watchdog (`crates/nyxia-app/src/boot_cli/veh.rs:328`).
pub const WATCHDOG_MIN_MS_SINCE_PRESENT: u64 = 25_000;

/// Maximum characters kept per evidence line.
const MAX_EVIDENCE_CHARS: usize = 320;

/// Maximum recovered watchdog remarks retained in one verdict report.
const MAX_REMARKS: usize = 32;

/// Classification of how a run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VerdictKind {
    /// Vulkan host fault (`[vk-fault]`, `device_lost_submissions`, or pre-fault GPU loss).
    GraphicsFault,
    /// Guest fault on the main thread followed by closed-session refusals.
    GuestFaultMainThread,
    /// Guest fault recovered on a non-main worker thread.
    GuestFaultOtherThread,
    /// Guest's own hang watchdog fault after roughly 30 s without a present.
    GuestWatchdog,
    /// Session closed because the user, harness, capture, or timeout asked it to stop.
    AskedToClose,
    /// Session summary reports `RUNNING` and no terminal event occurred.
    StillRunning,
    /// Evidence is missing, truncated, or inconclusive.
    Unknown,
}

impl VerdictKind {
    /// Stable lowercase token matching serialized JSON.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GraphicsFault => "graphics_fault",
            Self::GuestFaultMainThread => "guest_fault_main_thread",
            Self::GuestFaultOtherThread => "guest_fault_other_thread",
            Self::GuestWatchdog => "guest_watchdog",
            Self::AskedToClose => "asked_to_close",
            Self::StillRunning => "still_running",
            Self::Unknown => "unknown",
        }
    }
}

/// One piece of proving evidence in log order (or from `summary.json`).
#[derive(Debug, Clone, Serialize)]
pub struct EvidenceItem {
    /// 1-based line number in `stderr.log`, or `null` for `summary.json` facts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<u64>,
    /// Source file (`"stderr.log"` or `"summary.json"`).
    pub source: &'static str,
    /// Short semantic role tag.
    pub role: &'static str,
    /// Exact trimmed log line (or structured summary fact).
    pub text: String,
}

/// A guest hang-watchdog event from which the run recovered and continued.
#[derive(Debug, Clone, Serialize)]
pub struct WatchdogRemark {
    /// 1-based line number of the `[nyxia-veh]` watchdog context (or header) in `stderr.log`.
    pub line: u64,
    /// Elapsed run time in milliseconds (`t_ms` on the `[nyxia-veh]` header), when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub t_ms: Option<u64>,
    /// Milliseconds since the last present (`ms_since_present` on the `[nyxia-veh]` context line).
    pub ms_since_present: u64,
    /// Whether a matching `[nyxia-kernel] worker_fault_recovery` line recovered this fault.
    pub recovered_by_worker_fault_recovery: bool,
    /// Human-readable remark naming the recovered watchdog event and its time.
    pub text: String,
}

/// Complete verdict output for one run.
#[derive(Debug, Clone, Serialize)]
pub struct VerdictReport {
    pub verdict: VerdictKind,
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub remarks: Vec<WatchdogRemark>,
    pub evidence: Vec<EvidenceItem>,
    pub omitted_evidence: u64,
    pub truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EventKind {
    VkFault,
    VkFaultInfo,
    DeviceLostSubmissions(u64),
    FrameCostGpuFault,
    DeviceLostShadowDiag,
    QueueDeviceLost,
    SessionHostClosed,
    GuestFaultedMain { code: Option<u32>, rva: Option<u64> },
    VehGuestFault,
    VehGuestContextWatchdog,
    WorkerFaultRecovery,
    WorkerFaultSummary { count: Option<u64> },
    SessionStop,
    PresentAfterExitRequest,
    GuestExitedClean,
}

#[derive(Debug, Clone)]
struct TimelineEvent {
    line: u64,
    kind: EventKind,
    role: &'static str,
    text: String,
    stop_reason: Option<String>,
}

#[derive(Debug, Clone)]
struct WatchdogCandidate {
    header_line: u64,
    context_line: u64,
    t_ms: Option<u64>,
    ms_since_present: u64,
    exception_code: Option<u32>,
    rva: Option<u64>,
    recovered_by_worker_fault_recovery: bool,
    worker_recovery_line: Option<u64>,
}

struct VerdictDecision {
    verdict: VerdictKind,
    reason: String,
    detail: Option<String>,
    remarks: Vec<WatchdogRemark>,
    evidence: Vec<EvidenceItem>,
}

/// Analyze `stderr.log` (streamed) and `summary.json` to determine how a run ended.
#[must_use]
pub fn classify_run(
    stderr_path: Option<&Path>,
    summary: &SummaryLoad,
    max_evidence: usize,
) -> VerdictReport {
    let mut events: Vec<TimelineEvent> = Vec::new();
    let mut fault_parser = FaultParser::default();
    let mut notes: Vec<String> = Vec::new();
    let mut last_frame_before_guest_fault: Option<u64> = None;
    let mut seen_guest_faulted_main = false;

    if let Some(path) = stderr_path {
        match stream_lines(path, |line_no, line| {
            fault_parser.feed(line_no, line);
            let prev_len = events.len();
            collect_event(line_no, line, &mut events);
            if events[prev_len..]
                .iter()
                .any(|e| matches!(e.kind, EventKind::GuestFaultedMain { .. }))
            {
                seen_guest_faulted_main = true;
            }
            if !seen_guest_faulted_main
                && (parse_nyxia_frame(line_no, line).is_some()
                    || parse_nyxia_frame_gpu(line).is_some())
            {
                last_frame_before_guest_fault = Some(line_no);
            }
            true
        }) {
            Ok(stats) => {
                fault_parser.finish();
                if stats.non_utf8_lines > 0 {
                    notes.push(format!(
                        "{} stderr.log line(s) contained non-UTF-8 bytes and were decoded lossily",
                        stats.non_utf8_lines
                    ));
                }
                if stats.trailing_partial_line {
                    notes.push(
                        "stderr.log ends with an incomplete line (cut off or still growing)"
                            .to_owned(),
                    );
                }
            }
            Err(_) => {
                notes.push("stderr.log could not be read".to_owned());
            }
        }
    } else {
        notes.push("stderr.log is missing".to_owned());
    }

    if let Some(summary_note) = summary.note() {
        notes.push(summary_note);
    }

    // Add watchdog context events from parsed VEH blocks (so line numbers stay exact)
    // and collect candidate watchdog faults with recovery metadata.
    let mut watchdogs: Vec<WatchdogCandidate> = Vec::new();
    for fault in &fault_parser.faults {
        if fault.kind == "guest"
            && let Some(ms) = fault.ms_since_present
            && ms >= WATCHDOG_MIN_MS_SINCE_PRESENT
        {
            let ctx_line = fault.ms_since_present_line.unwrap_or(fault.line);
            let ctx_text = fault
                .context_text
                .clone()
                .unwrap_or_else(|| format!("ms_since_present={ms}"));
            events.push(TimelineEvent {
                line: ctx_line,
                kind: EventKind::VehGuestContextWatchdog,
                role: "watchdog_context",
                text: clip_line(&ctx_text, MAX_EVIDENCE_CHARS),
                stop_reason: None,
            });
            let worker_recovery_line = matching_worker_recovery_line(fault, &fault_parser.faults);
            watchdogs.push(WatchdogCandidate {
                header_line: fault.line,
                context_line: ctx_line,
                t_ms: fault.t_ms,
                ms_since_present: ms,
                exception_code: fault.exception_code.as_deref().and_then(parse_hex_u32),
                rva: fault.rva.as_deref().and_then(parse_hex_u64),
                recovered_by_worker_fault_recovery: worker_recovery_line.is_some(),
                worker_recovery_line,
            });
        }
    }
    events.sort_by_key(|e| e.line);
    watchdogs.sort_by_key(|w| w.header_line);

    let loaded_summary = summary.as_loaded();
    let mut decision = decide_verdict(
        &events,
        &fault_parser.faults,
        &watchdogs,
        last_frame_before_guest_fault,
        loaded_summary,
    );

    if decision.remarks.len() > MAX_REMARKS {
        let total_remarks = decision.remarks.len();
        decision.remarks.truncate(MAX_REMARKS);
        notes.push(format!(
            "remarks truncated: showing {MAX_REMARKS} of {total_remarks} recovered watchdog event(s)"
        ));
    }

    // Ensure proving log lines stay strictly in log order, followed by summary facts.
    decision.evidence.sort_by_key(|item| match item.line {
        Some(n) => (0u8, n),
        None => (1u8, 0),
    });

    let cap = max_evidence.max(1);
    let total = decision.evidence.len();
    let truncated = total > cap;
    let omitted_evidence = total.saturating_sub(cap) as u64;
    if truncated {
        decision.evidence.truncate(cap);
        notes.push(format!(
            "evidence truncated: showing {cap} of {total} proving item(s)"
        ));
    }

    let note = (!notes.is_empty()).then(|| notes.join("; "));
    VerdictReport {
        verdict: decision.verdict,
        reason: decision.reason,
        detail: decision.detail,
        remarks: decision.remarks,
        evidence: decision.evidence,
        omitted_evidence,
        truncated,
        note,
    }
}

fn collect_event(line_no: u64, line: &str, out: &mut Vec<TimelineEvent>) {
    // 1. Vulkan host reports: `[vk-fault]` (Gantry VkHost; tools/regression/correctness.py:102-112).
    if line.starts_with("[vk-fault]") {
        let info_only = is_vk_fault_informational(line);
        out.push(TimelineEvent {
            line: line_no,
            kind: if info_only {
                EventKind::VkFaultInfo
            } else {
                EventKind::VkFault
            },
            role: if info_only {
                "vk_fault_info"
            } else {
                "vk_fault"
            },
            text: clip_line(line, MAX_EVIDENCE_CHARS),
            stop_reason: None,
        });
        return;
    }

    // 2. Closed session wrapper refusal (crates/nyxia-d3d12/src/session_host/mod.rs:348).
    // Checked BEFORE generic DeviceLost so it is NEVER classified as a graphics fault.
    if line.starts_with("[nyxia-d3d12] session_host closed:") {
        out.push(TimelineEvent {
            line: line_no,
            kind: EventKind::SessionHostClosed,
            role: "closed_session_refusal",
            text: clip_line(line, MAX_EVIDENCE_CHARS),
            stop_reason: None,
        });
        return;
    }

    // 3. Explicit `device_lost_submissions=<N>` log counter.
    if let Some(count) = parse_device_lost_submissions(line)
        && count > 0
    {
        out.push(TimelineEvent {
            line: line_no,
            kind: EventKind::DeviceLostSubmissions(count),
            role: "device_lost_submissions",
            text: clip_line(line, MAX_EVIDENCE_CHARS),
            stop_reason: None,
        });
        return;
    }

    // 4. `[nyxia-frame] gpu_fault ...` (crates/nyxia-d3d12/src/frame_cost/mod.rs:1092).
    if line.starts_with("[nyxia-frame] gpu_fault ") {
        out.push(TimelineEvent {
            line: line_no,
            kind: EventKind::FrameCostGpuFault,
            role: "gpu_fault_frame",
            text: clip_line(line, MAX_EVIDENCE_CHARS),
            stop_reason: None,
        });
        return;
    }

    // 5. `[nyxia-d3d12] device_lost_shadow_diag ...` (crates/nyxia-d3d12/src/queue/diag.rs:486).
    if line.starts_with("[nyxia-d3d12] device_lost_shadow_diag ") {
        out.push(TimelineEvent {
            line: line_no,
            kind: EventKind::DeviceLostShadowDiag,
            role: "device_lost_shadow_diag",
            text: clip_line(line, MAX_EVIDENCE_CHARS),
            stop_reason: None,
        });
        return;
    }

    // 6. Main-thread guest fault (`crates/nyxia-app/src/runtime/session.rs:1331,1346`,
    //    `crates/nyxia-app/src/boot_cli/probe.rs:1478`).
    if line.contains("Guest faulted") || line.contains("guest faulted during boot-probe entry") {
        let (code, rva) = parse_guest_faulted_details(line);
        out.push(TimelineEvent {
            line: line_no,
            kind: EventKind::GuestFaultedMain { code, rva },
            role: "guest_fault_main",
            text: clip_line(line, MAX_EVIDENCE_CHARS),
            stop_reason: None,
        });
        return;
    }

    // 7. VEH guest fault header (`crates/nyxia-app/src/boot_cli/veh.rs:1180`).
    if line.starts_with("[nyxia-veh] guest fault ") {
        out.push(TimelineEvent {
            line: line_no,
            kind: EventKind::VehGuestFault,
            role: "veh_guest_fault",
            text: clip_line(line, MAX_EVIDENCE_CHARS),
            stop_reason: None,
        });
        return;
    }

    // 8. Worker-thread fault recovery (`crates/nyxia-hle/src/kernel/threads.rs:39-42`,
    //    `crates/nyxia-app/src/boot_cli/summary.rs:159`).
    if line.starts_with("[nyxia-kernel] worker_fault_recovery ") {
        out.push(TimelineEvent {
            line: line_no,
            kind: EventKind::WorkerFaultRecovery,
            role: "worker_fault_recovery",
            text: clip_line(line, MAX_EVIDENCE_CHARS),
            stop_reason: None,
        });
        return;
    }
    if line.starts_with("Worker Faults Recovered:") {
        out.push(TimelineEvent {
            line: line_no,
            kind: EventKind::WorkerFaultSummary {
                count: parse_worker_fault_summary_count(line),
            },
            role: "worker_fault_recovery",
            text: clip_line(line, MAX_EVIDENCE_CHARS),
            stop_reason: None,
        });
        return;
    }

    // 9. Requested session stop (`crates/nyxia-app/src/runtime/launch.rs:1080`).
    if let Some((reason, _elapsed)) = parse_session_stop(line) {
        out.push(TimelineEvent {
            line: line_no,
            kind: EventKind::SessionStop,
            role: "session_stop",
            text: clip_line(line, MAX_EVIDENCE_CHARS),
            stop_reason: Some(reason.to_owned()),
        });
        return;
    }

    // 10. Quiet-exit present notice (`crates/nyxia-d3d12/src/dxgi/frame_sink.rs:631`).
    if line.starts_with("[nyxia-d3d12] first Present after exit request ") {
        out.push(TimelineEvent {
            line: line_no,
            kind: EventKind::PresentAfterExitRequest,
            role: "exit_requested",
            text: clip_line(line, MAX_EVIDENCE_CHARS),
            stop_reason: None,
        });
        return;
    }

    // 11. Clean guest exit (`crates/nyxia-app/src/runtime/session.rs:1310`).
    if line.contains("Guest returned exit code ")
        || (line.starts_with("[nyxia-boot]") && line.contains("status=EXITED"))
    {
        out.push(TimelineEvent {
            line: line_no,
            kind: EventKind::GuestExitedClean,
            role: "guest_exited",
            text: clip_line(line, MAX_EVIDENCE_CHARS),
            stop_reason: None,
        });
        return;
    }

    // 12. Queue/D3D12 DeviceLost reports (`crates/nyxia-d3d12/src/queue/diag.rs:166`).
    // Must be evaluated in order against `GuestFaultedMain`, `SessionHostClosed`,
    // and `SessionStop` in `decide_verdict`.
    if (line.contains("DeviceLost") || contains_ascii_case_insensitive(line, "device lost"))
        && !line.contains("session_host closed")
        && !line.contains("checkpoint waiting=device_lost")
    {
        out.push(TimelineEvent {
            line: line_no,
            kind: EventKind::QueueDeviceLost,
            role: "device_lost",
            text: clip_line(line, MAX_EVIDENCE_CHARS),
            stop_reason: None,
        });
    }
}

fn decide_verdict(
    events: &[TimelineEvent],
    faults: &[ParsedFault],
    watchdogs: &[WatchdogCandidate],
    last_frame_before_guest_fault: Option<u64>,
    summary: Option<&RunSummary>,
) -> VerdictDecision {
    let first_guest_fault_event = events
        .iter()
        .find(|e| matches!(e.kind, EventKind::GuestFaultedMain { .. }));
    let first_guest_faulted_line = first_guest_fault_event.map(|e| e.line);
    let (gf_code, gf_rva) = match first_guest_fault_event.map(|e| e.kind) {
        Some(EventKind::GuestFaultedMain { code, rva }) => (code, rva),
        _ => (None, None),
    };
    let first_session_stop_line = events
        .iter()
        .find(|e| {
            matches!(
                e.kind,
                EventKind::SessionStop
                    | EventKind::PresentAfterExitRequest
                    | EventKind::GuestExitedClean
            )
        })
        .map(|e| e.line);
    let first_closed_session_line = events
        .iter()
        .find(|e| e.kind == EventKind::SessionHostClosed)
        .map(|e| e.line);

    let stop_event = events.iter().find(|e| e.kind == EventKind::SessionStop);
    let present_after_exit = events
        .iter()
        .any(|e| e.kind == EventKind::PresentAfterExitRequest);
    let guest_exited_clean = events.iter().any(|e| e.kind == EventKind::GuestExitedClean);
    let summary_status = summary.and_then(|s| s.status.as_deref());
    let summary_faulted = summary_status == Some("FAULTED");
    let ended_by_fault = first_guest_faulted_line.is_some() || summary_faulted;
    let summary_asked_to_close = matches!(
        summary_status,
        Some("TIMEOUT" | "EXITED" | "MAP_OK" | "INIT_OK")
    );
    let has_stop_or_exit =
        stop_event.is_some() || present_after_exit || guest_exited_clean || summary_asked_to_close;
    let summary_running = summary_status == Some("RUNNING")
        || (summary_status.is_none()
            && summary.is_some_and(|s| {
                s.frame_cost
                    .as_ref()
                    .is_some_and(|fc| fc.snapshot == "periodic")
            }));
    let recovered_watchdog_count = watchdogs
        .iter()
        .filter(|w| w.recovered_by_worker_fault_recovery)
        .count() as u64;
    let worker_summary_exceeds_watchdogs =
        |count: Option<u64>| count.unwrap_or(1) > recovered_watchdog_count;
    let has_non_watchdog_worker_fault = events.iter().any(|e| match e.kind {
        EventKind::WorkerFaultRecovery => !watchdogs
            .iter()
            .any(|w| w.worker_recovery_line == Some(e.line)),
        EventKind::WorkerFaultSummary { count } => worker_summary_exceeds_watchdogs(count),
        _ => false,
    });

    // Causal cutoffs: any "device lost" after `"Guest faulted"` is NEVER a graphics fault,
    // and queue/frame markers after a stop line or closed-session refusal are teardown noise.
    let before_guest_fault = |line: u64| first_guest_faulted_line.is_none_or(|g| line < g);
    let before_teardown = |line: u64| {
        before_guest_fault(line)
            && first_session_stop_line.is_none_or(|s| line < s)
            && first_closed_session_line.is_none_or(|c| line < c)
    };

    // --- Row 1: Graphics fault ---
    let has_vk_fault = events
        .iter()
        .any(|e| e.kind == EventKind::VkFault && before_guest_fault(e.line));
    let has_vk_fault_info = events
        .iter()
        .any(|e| e.kind == EventKind::VkFaultInfo && before_guest_fault(e.line));
    let has_log_dl_submits = events.iter().any(|e| {
        matches!(e.kind, EventKind::DeviceLostSubmissions(n) if n > 0) && before_guest_fault(e.line)
    });
    let has_pre_fault_gpu_marker = events.iter().any(|e| {
        matches!(
            e.kind,
            EventKind::FrameCostGpuFault | EventKind::DeviceLostShadowDiag
        ) && before_teardown(e.line)
    });
    let has_pre_fault_queue_dl = events
        .iter()
        .any(|e| e.kind == EventKind::QueueDeviceLost && before_teardown(e.line));

    let summary_dl_submits = summary.map_or(0, RunSummary::total_device_lost_submissions);
    let summary_psb_faults = summary.map_or(0, |s| s.gpu_milestones.diag_psb_uma_gpu_faults);
    let summary_gpu_fault_snapshot = summary.is_some_and(|s| {
        s.frame_cost
            .as_ref()
            .is_some_and(|fc| fc.snapshot == "gpu_fault")
    });

    // If `Guest faulted` happened in stderr.log and NO graphics-fault marker appeared
    // before it, summary-only GPU fault fields could reflect teardown after the fault.
    // Closed-session refusals during teardown (`session_host closed`) can also
    // increment `device_lost_submissions` or `diag_psb_uma_gpu_faults` on
    // `SessionHostGpu::DeviceLost`, whereas `frame_cost.snapshot == "gpu_fault"` is
    // latched only on inner-host `DeviceLost`.
    let summary_counters_unclosed = first_closed_session_line.is_none();
    let summary_proves_gpu_fault = first_guest_faulted_line.is_none()
        && ((summary_counters_unclosed && (summary_dl_submits > 0 || summary_psb_faults > 0))
            || summary_gpu_fault_snapshot);

    if has_vk_fault
        || has_log_dl_submits
        || has_pre_fault_gpu_marker
        || (has_vk_fault_info && has_pre_fault_queue_dl)
        || summary_proves_gpu_fault
    {
        let mut evidence = Vec::new();
        for e in events {
            let include = match e.kind {
                EventKind::VkFault
                | EventKind::VkFaultInfo
                | EventKind::DeviceLostSubmissions(_) => before_guest_fault(e.line),
                EventKind::FrameCostGpuFault
                | EventKind::DeviceLostShadowDiag
                | EventKind::QueueDeviceLost => before_teardown(e.line),
                _ => false,
            };
            if include {
                evidence.push(to_evidence(e));
            }
        }
        let first_gpu_fault_line = evidence.iter().filter_map(|item| item.line).min();
        if summary_counters_unclosed && summary_dl_submits > 0 {
            evidence.push(summary_fact(
                "device_lost_submissions",
                format!("summary.json device_lost_submissions={summary_dl_submits}"),
            ));
        }
        if summary_counters_unclosed && summary_psb_faults > 0 {
            evidence.push(summary_fact(
                "psb_gpu_fault",
                format!("summary.json gpu_milestones.diag_psb_uma_gpu_faults={summary_psb_faults}"),
            ));
        }
        if summary_gpu_fault_snapshot {
            evidence.push(summary_fact(
                "gpu_fault_snapshot",
                "summary.json frame_cost.snapshot=\"gpu_fault\"".to_owned(),
            ));
        }
        let detail = if has_vk_fault {
            "vk_fault"
        } else if has_log_dl_submits || (summary_counters_unclosed && summary_dl_submits > 0) {
            "device_lost_submissions"
        } else if summary_counters_unclosed && summary_psb_faults > 0 {
            "psb_uma_gpu_fault"
        } else {
            "gpu_fault"
        };
        let remarks: Vec<WatchdogRemark> = watchdogs
            .iter()
            .filter(|w| first_gpu_fault_line.is_none_or(|gl| w.header_line < gl))
            .map(make_watchdog_remark)
            .collect();
        return VerdictDecision {
            verdict: VerdictKind::GraphicsFault,
            reason:
                "Vulkan host reported a graphics fault or device-lost submission before any guest fault"
                    .to_owned(),
            detail: Some(detail.to_owned()),
            remarks,
            evidence,
        };
    }

    // --- Row 2: Still running (no fatal fault, no stop/exit, summary reports RUNNING/periodic) ---
    if !ended_by_fault && summary_running && !has_stop_or_exit {
        let recovered_refs: Vec<&WatchdogCandidate> = watchdogs.iter().collect();
        let mut evidence = Vec::new();
        if has_non_watchdog_worker_fault {
            for e in events {
                let include = match e.kind {
                    EventKind::VehGuestFault | EventKind::WorkerFaultRecovery => {
                        !is_recovered_watchdog_line(e.line, &recovered_refs)
                    }
                    EventKind::WorkerFaultSummary { count } => {
                        worker_summary_exceeds_watchdogs(count)
                    }
                    _ => false,
                };
                if include {
                    evidence.push(to_evidence(e));
                }
            }
        }
        if let Some(st) = summary_status {
            evidence.push(summary_fact(
                "summary_status",
                format!("summary.json status=\"{st}\""),
            ));
        }
        if let Some(fc) = summary.and_then(|s| s.frame_cost.as_ref()) {
            evidence.push(summary_fact(
                "frame_cost_snapshot",
                format!(
                    "summary.json frame_cost.snapshot=\"{}\" frames={}",
                    fc.snapshot, fc.frames
                ),
            ));
        }
        let (reason, detail) = if has_non_watchdog_worker_fault {
            (
                "Run summary reports RUNNING and stderr.log contains no terminal stop or fault marker (an earlier worker-thread fault was recovered)".to_owned(),
                Some("periodic_summary_with_worker_recovery".to_owned()),
            )
        } else {
            (
                "Run summary reports RUNNING and stderr.log contains no stop or fault marker"
                    .to_owned(),
                Some("periodic_summary".to_owned()),
            )
        };
        let remarks: Vec<WatchdogRemark> = watchdogs.iter().map(make_watchdog_remark).collect();
        return VerdictDecision {
            verdict: VerdictKind::StillRunning,
            reason,
            detail,
            remarks,
            evidence,
        };
    }

    // --- Rows 3-4: Asked to close (stop/exit line or clean summary status, no fatal fault) ---
    if !ended_by_fault && has_stop_or_exit {
        let recovered_refs: Vec<&WatchdogCandidate> = watchdogs.iter().collect();
        let mut evidence: Vec<EvidenceItem> = events
            .iter()
            .filter(|e| match e.kind {
                EventKind::SessionStop
                | EventKind::PresentAfterExitRequest
                | EventKind::GuestExitedClean
                | EventKind::SessionHostClosed => true,
                EventKind::WorkerFaultRecovery => {
                    has_non_watchdog_worker_fault
                        && !is_recovered_watchdog_line(e.line, &recovered_refs)
                }
                EventKind::WorkerFaultSummary { count } => {
                    has_non_watchdog_worker_fault && worker_summary_exceeds_watchdogs(count)
                }
                _ => false,
            })
            .map(to_evidence)
            .collect();
        if let Some(st) = summary_status {
            evidence.push(summary_fact(
                "summary_status",
                format!("summary.json status=\"{st}\""),
            ));
        }
        let detail = stop_event
            .and_then(|e| e.stop_reason.clone())
            .or_else(|| (summary_status == Some("TIMEOUT")).then(|| "timeout".to_owned()))
            .or_else(|| present_after_exit.then(|| "exit_requested".to_owned()))
            .or_else(|| summary_status.map(str::to_ascii_lowercase));
        let base_reason = match detail.as_deref() {
            Some("window_close") => "Run was closed by the user (window_close)".to_owned(),
            Some("app_exit") => "Run was closed by the user (app_exit)".to_owned(),
            Some("return_to_library") => {
                "Run was closed by the user (return_to_library)".to_owned()
            }
            Some("restart_title") => {
                "Run was closed by the user to restart the title (restart_title)".to_owned()
            }
            Some("timeout") => "Run was stopped by the launcher's time limit (timeout)".to_owned(),
            Some("capture_exit") => {
                "Run ended after completing a requested capture (capture_exit)".to_owned()
            }
            Some(r) => format!("Run ended because it was asked to close ({r})"),
            None => "Run ended cleanly after a close request".to_owned(),
        };
        let reason = if has_non_watchdog_worker_fault {
            format!("{base_reason} (an earlier worker-thread fault was recovered)")
        } else {
            base_reason
        };
        let remarks: Vec<WatchdogRemark> = watchdogs.iter().map(make_watchdog_remark).collect();
        return VerdictDecision {
            verdict: VerdictKind::AskedToClose,
            reason,
            detail,
            remarks,
            evidence,
        };
    }

    // --- Row 5: Unrecovered guest watchdog (single unified rule) ---
    if let Some(fatal_wd) = find_fatal_watchdog(
        watchdogs,
        faults,
        first_guest_faulted_line,
        gf_code,
        gf_rva,
        last_frame_before_guest_fault,
    ) {
        return build_watchdog_decision(events, watchdogs, fatal_wd, summary);
    }

    // --- Rows 6-7: Main-thread guest fault (`Guest faulted` line or `summary.json` `FAULTED`) ---
    if ended_by_fault {
        let recovered_watchdogs: Vec<&WatchdogCandidate> = watchdogs
            .iter()
            .filter(|w| first_guest_faulted_line.is_none_or(|g| w.header_line < g))
            .collect();
        let mut evidence: Vec<EvidenceItem> = events
            .iter()
            .filter(|e| {
                matches!(
                    e.kind,
                    EventKind::VehGuestFault
                        | EventKind::GuestFaultedMain { .. }
                        | EventKind::SessionHostClosed
                        | EventKind::QueueDeviceLost
                        | EventKind::SessionStop
                ) && !is_recovered_watchdog_line(e.line, &recovered_watchdogs)
            })
            .map(|e| {
                let mut item = to_evidence(e);
                if e.kind == EventKind::QueueDeviceLost {
                    item.role = "post_fault_device_lost";
                }
                item
            })
            .collect();
        if summary_faulted {
            evidence.push(summary_fact(
                "summary_status",
                "summary.json status=\"FAULTED\"".to_owned(),
            ));
        }
        let had_closed_or_dl = events.iter().any(|e| {
            matches!(
                e.kind,
                EventKind::SessionHostClosed | EventKind::QueueDeviceLost
            ) && first_guest_faulted_line.is_none_or(|g| e.line > g)
        });
        let reason = if had_closed_or_dl {
            "Guest faulted on the main thread; subsequent device-lost/refusal lines came from the closed session, not a graphics fault".to_owned()
        } else {
            "Guest faulted on the main thread".to_owned()
        };
        let remarks: Vec<WatchdogRemark> = recovered_watchdogs
            .into_iter()
            .map(make_watchdog_remark)
            .collect();
        return VerdictDecision {
            verdict: VerdictKind::GuestFaultMainThread,
            reason,
            detail: had_closed_or_dl.then(|| "followed_by_closed_session".to_owned()),
            remarks,
            evidence,
        };
    }

    // --- Row 8: Guest fault on another (worker) thread ---
    if has_non_watchdog_worker_fault {
        let recovered_refs: Vec<&WatchdogCandidate> = watchdogs.iter().collect();
        let mut evidence: Vec<EvidenceItem> = events
            .iter()
            .filter(|e| match e.kind {
                EventKind::VehGuestFault
                | EventKind::WorkerFaultRecovery
                | EventKind::SessionStop
                | EventKind::SessionHostClosed => {
                    !is_recovered_watchdog_line(e.line, &recovered_refs)
                }
                EventKind::WorkerFaultSummary { count } => worker_summary_exceeds_watchdogs(count),
                _ => false,
            })
            .map(to_evidence)
            .collect();
        if let Some(s) = summary
            && let Some(st) = &s.status
        {
            evidence.push(summary_fact(
                "summary_status",
                format!("summary.json status=\"{st}\""),
            ));
        }
        let remarks: Vec<WatchdogRemark> = watchdogs.iter().map(make_watchdog_remark).collect();
        return VerdictDecision {
            verdict: VerdictKind::GuestFaultOtherThread,
            reason: "Guest fault occurred on a non-main worker thread (worker_fault_recovery)"
                .to_owned(),
            detail: Some("worker_fault_recovery".to_owned()),
            remarks,
            evidence,
        };
    }

    // --- Row 9: Unknown ---
    // Include any ambiguous lines (such as a lone DeviceLost or VEH header without
    // main/worker confirmation) so the caller sees why the evidence did not decide.
    let recovered_refs: Vec<&WatchdogCandidate> = watchdogs.iter().collect();
    let mut evidence: Vec<EvidenceItem> = events
        .iter()
        .filter(|e| {
            !is_recovered_watchdog_line(e.line, &recovered_refs)
                && !matches!(
                    e.kind,
                    EventKind::WorkerFaultSummary { count }
                        if !worker_summary_exceeds_watchdogs(count)
                )
        })
        .map(to_evidence)
        .collect();
    if let Some(st) = summary_status {
        evidence.push(summary_fact(
            "summary_status",
            format!("summary.json status=\"{st}\""),
        ));
    }
    let reason = if evidence.is_empty() {
        "No decisive terminal, fault, or running evidence found in stderr.log or summary.json"
            .to_owned()
    } else {
        "Available log and summary lines do not decisively identify how the run ended".to_owned()
    };
    let remarks: Vec<WatchdogRemark> = watchdogs.iter().map(make_watchdog_remark).collect();
    VerdictDecision {
        verdict: VerdictKind::Unknown,
        reason,
        detail: None,
        remarks,
        evidence,
    }
}

fn find_fatal_watchdog<'a>(
    watchdogs: &'a [WatchdogCandidate],
    faults: &[ParsedFault],
    first_guest_faulted_line: Option<u64>,
    gf_code: Option<u32>,
    gf_rva: Option<u64>,
    last_frame_before_guest_fault: Option<u64>,
) -> Option<&'a WatchdogCandidate> {
    watchdogs.iter().rev().find(|w| {
        if w.recovered_by_worker_fault_recovery {
            return false;
        }
        if first_guest_faulted_line.is_some_and(|g| w.header_line > g) {
            return false;
        }
        if last_frame_before_guest_fault.is_some_and(|fl| fl > w.context_line) {
            return false;
        }
        if first_guest_faulted_line.is_some() {
            if let (Some(wc), Some(gc)) = (w.exception_code, gf_code)
                && wc != gc
            {
                return false;
            }
            if let (Some(wr), Some(gr)) = (w.rva, gf_rva)
                && wr != gr
            {
                return false;
            }
        }
        // If a distinctly later unrecovered non-watchdog guest fault or later watchdog
        // occurred (before `Guest faulted`, when present), the run continued past this
        // watchdog.
        let before_gf = |line: u64| first_guest_faulted_line.is_none_or(|g| line < g);
        // The distance in lines only counts where a time is missing: one fault prints up to
        // ninety lines of stack and sibling threads, so another a moment later is far below it.
        let well_after = |t_ms: Option<u64>, line: u64| match (t_ms, w.t_ms) {
            (Some(later), Some(watchdog)) => later > watchdog.saturating_add(1_000),
            _ => line > w.context_line.saturating_add(20),
        };
        let superseded_by_fault = faults.iter().any(|f| {
            f.kind == "guest"
                && f.line > w.context_line
                && before_gf(f.line)
                && f.ms_since_present
                    .is_none_or(|m| m < WATCHDOG_MIN_MS_SINCE_PRESENT)
                && matching_worker_recovery_line(f, faults).is_none()
                && well_after(f.t_ms, f.line)
        });
        let superseded_by_watchdog = watchdogs.iter().any(|other| {
            other.header_line > w.context_line
                && before_gf(other.header_line)
                && well_after(other.t_ms, other.header_line)
        });
        if superseded_by_fault || superseded_by_watchdog {
            return false;
        }
        true
    })
}

fn build_watchdog_decision(
    events: &[TimelineEvent],
    watchdogs: &[WatchdogCandidate],
    fatal_wd: &WatchdogCandidate,
    summary: Option<&RunSummary>,
) -> VerdictDecision {
    let earlier_recovered: Vec<&WatchdogCandidate> = watchdogs
        .iter()
        .filter(|w| w.header_line < fatal_wd.header_line)
        .collect();
    let earlier_recovered_worker_count = earlier_recovered
        .iter()
        .filter(|w| w.recovered_by_worker_fault_recovery)
        .count() as u64;
    let mut evidence: Vec<EvidenceItem> = events
        .iter()
        .filter(|e| match e.kind {
            EventKind::VehGuestFault
            | EventKind::VehGuestContextWatchdog
            | EventKind::GuestFaultedMain { .. }
            | EventKind::WorkerFaultRecovery
            | EventKind::SessionHostClosed
            | EventKind::QueueDeviceLost => !is_recovered_watchdog_line(e.line, &earlier_recovered),
            EventKind::WorkerFaultSummary { count } => {
                count.unwrap_or(1) > earlier_recovered_worker_count
            }
            _ => false,
        })
        .map(|e| {
            let mut item = to_evidence(e);
            if e.kind == EventKind::QueueDeviceLost {
                item.role = "post_fault_device_lost";
            }
            item
        })
        .collect();
    if let Some(s) = summary
        && let Some(st) = &s.status
    {
        evidence.push(summary_fact(
            "summary_status",
            format!("summary.json status=\"{st}\""),
        ));
    }
    let remarks: Vec<WatchdogRemark> = earlier_recovered
        .into_iter()
        .map(make_watchdog_remark)
        .collect();
    VerdictDecision {
        verdict: VerdictKind::GuestWatchdog,
        reason: format!(
            "Guest faulted after {} ms without a present (consistent with the guest's ~30 s hang watchdog)",
            fatal_wd.ms_since_present
        ),
        detail: Some(format!("ms_since_present={}", fatal_wd.ms_since_present)),
        remarks,
        evidence,
    }
}

fn is_recovered_watchdog_line(line: u64, recovered: &[&WatchdogCandidate]) -> bool {
    recovered.iter().any(|w| {
        line == w.header_line || line == w.context_line || w.worker_recovery_line == Some(line)
    })
}

fn make_watchdog_remark(w: &WatchdogCandidate) -> WatchdogRemark {
    let time_part = match w.t_ms {
        Some(t_ms) => format!("at t_ms={t_ms} "),
        None => String::new(),
    };
    let recovery_part = if w.recovered_by_worker_fault_recovery {
        ", worker_fault_recovery"
    } else {
        ""
    };
    let text = format!(
        "Recovered from guest hang watchdog {time_part}(ms_since_present={}, L{}{recovery_part}); run continued",
        w.ms_since_present, w.context_line
    );
    WatchdogRemark {
        line: w.context_line,
        t_ms: w.t_ms,
        ms_since_present: w.ms_since_present,
        recovered_by_worker_fault_recovery: w.recovered_by_worker_fault_recovery,
        text,
    }
}

fn matching_worker_recovery_line(guest: &ParsedFault, faults: &[ParsedFault]) -> Option<u64> {
    let g_code = guest.exception_code.as_deref().and_then(parse_hex_u32);
    let g_rva = guest.rva.as_deref().and_then(parse_hex_u64);
    for wf in faults {
        if wf.kind != "worker_recovery" || wf.line <= guest.line {
            continue;
        }
        if wf.line.saturating_sub(guest.line) > 500 {
            continue;
        }
        if let (Some(gt), Some(wt)) = (guest.t_ms, wf.t_ms)
            && (wt < gt || wt.saturating_sub(gt) > 5_000)
        {
            continue;
        }
        let wf_code = wf.exception_code.as_deref().and_then(parse_hex_u32);
        let wf_rva = wf.rva.as_deref().and_then(parse_hex_u64);
        if let (Some(gc), Some(wc)) = (g_code, wf_code)
            && gc != wc
        {
            continue;
        }
        if let (Some(gr), Some(wr)) = (g_rva, wf_rva)
            && gr != wr
        {
            continue;
        }
        let tid_ok = match wf.tid {
            Some(wtid) if guest.tid.is_some() || guest.guest_thread.is_some() => {
                guest.tid == Some(wtid) || guest.guest_thread == Some(u64::from(wtid))
            }
            _ => true,
        };
        if tid_ok {
            return Some(wf.line);
        }
    }
    None
}

fn parse_hex_u32(s: &str) -> Option<u32> {
    let hex = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))?;
    let len = hex.bytes().take_while(u8::is_ascii_hexdigit).count();
    let digits = hex.get(..len)?;
    if digits.is_empty() {
        return None;
    }
    u32::from_str_radix(digits, 16).ok()
}

fn parse_hex_u64(s: &str) -> Option<u64> {
    let hex = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))?;
    let len = hex.bytes().take_while(u8::is_ascii_hexdigit).count();
    let digits = hex.get(..len)?;
    if digits.is_empty() {
        return None;
    }
    u64::from_str_radix(digits, 16).ok()
}

fn parse_guest_faulted_details(line: &str) -> (Option<u32>, Option<u64>) {
    let code = line
        .find("exception=")
        .and_then(|i| parse_hex_u32(&line[i + "exception=".len()..]));
    let rva = line
        .find("rva=")
        .and_then(|i| parse_hex_u64(&line[i + "rva=".len()..]));
    (code, rva)
}

fn parse_worker_fault_summary_count(line: &str) -> Option<u64> {
    let rest = line.strip_prefix("Worker Faults Recovered:")?;
    rest.split_whitespace()
        .find_map(|tok| tok.strip_prefix("count=")?.parse::<u64>().ok())
}

fn to_evidence(event: &TimelineEvent) -> EvidenceItem {
    EvidenceItem {
        line: Some(event.line),
        source: "stderr.log",
        role: event.role,
        text: event.text.clone(),
    }
}

fn summary_fact(role: &'static str, text: String) -> EvidenceItem {
    EvidenceItem {
        line: None,
        source: "summary.json",
        role,
        text,
    }
}
