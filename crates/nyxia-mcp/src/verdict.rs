//! Ordered run-outcome verdict classifier.
//!
//! Classifies how a run ended from `stderr.log` (in exact line order) and
//! `summary.json`, enforcing the causal rule that any `DeviceLost` or
//! `session_host closed` line appearing after `"Guest faulted"` is a teardown
//! consequence and NEVER a graphics fault.

use std::path::Path;

use serde::Serialize;

use crate::formats::{
    FaultParser, is_vk_fault_informational, parse_device_lost_submissions, parse_session_stop,
};
use crate::log_stream::{clip_line, contains_ascii_case_insensitive, stream_lines};
use crate::summary::{RunSummary, SummaryLoad};

/// Minimum `ms_since_present` on a `[nyxia-veh]` guest fault treated as the
/// guest's own ~30 s render/hang watchdog (`crates/nyxia-app/src/boot_cli/veh.rs:328`).
pub const WATCHDOG_MIN_MS_SINCE_PRESENT: u64 = 25_000;

/// Maximum characters kept per evidence line.
const MAX_EVIDENCE_CHARS: usize = 320;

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

/// Complete verdict output for one run.
#[derive(Debug, Clone, Serialize)]
pub struct VerdictReport {
    pub verdict: VerdictKind,
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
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
    GuestFaultedMain,
    VehGuestFault,
    VehGuestContextWatchdog(u64),
    WorkerFaultRecovery,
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

    if let Some(path) = stderr_path {
        match stream_lines(path, |line_no, line| {
            fault_parser.feed(line_no, line);
            collect_event(line_no, line, &mut events);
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

    // Add watchdog context events from parsed VEH blocks (so line numbers stay exact).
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
                kind: EventKind::VehGuestContextWatchdog(ms),
                role: "watchdog_context",
                text: clip_line(&ctx_text, MAX_EVIDENCE_CHARS),
                stop_reason: None,
            });
        }
    }
    events.sort_by_key(|e| e.line);

    let loaded_summary = summary.as_loaded();
    let (verdict, reason, detail, mut all_evidence) = decide_verdict(&events, loaded_summary);

    // Ensure proving log lines stay strictly in log order, followed by summary facts.
    all_evidence.sort_by_key(|item| match item.line {
        Some(n) => (0u8, n),
        None => (1u8, 0),
    });

    let cap = max_evidence.max(1);
    let total = all_evidence.len();
    let truncated = total > cap;
    let omitted_evidence = total.saturating_sub(cap) as u64;
    if truncated {
        all_evidence.truncate(cap);
        notes.push(format!(
            "evidence truncated: showing {cap} of {total} proving item(s)"
        ));
    }

    let note = (!notes.is_empty()).then(|| notes.join("; "));
    VerdictReport {
        verdict,
        reason,
        detail,
        evidence: all_evidence,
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
        out.push(TimelineEvent {
            line: line_no,
            kind: EventKind::GuestFaultedMain,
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
    if line.starts_with("[nyxia-kernel] worker_fault_recovery ")
        || line.starts_with("Worker Faults Recovered:")
    {
        out.push(TimelineEvent {
            line: line_no,
            kind: EventKind::WorkerFaultRecovery,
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
    summary: Option<&RunSummary>,
) -> (VerdictKind, String, Option<String>, Vec<EvidenceItem>) {
    let first_guest_faulted_line = events
        .iter()
        .find(|e| e.kind == EventKind::GuestFaultedMain)
        .map(|e| e.line);
    let first_veh_fault_line = events
        .iter()
        .find(|e| e.kind == EventKind::VehGuestFault)
        .map(|e| e.line);
    let first_session_stop_line = events
        .iter()
        .find(|e| {
            matches!(
                e.kind,
                EventKind::SessionStop | EventKind::PresentAfterExitRequest
            )
        })
        .map(|e| e.line);
    let first_closed_session_line = events
        .iter()
        .find(|e| e.kind == EventKind::SessionHostClosed)
        .map(|e| e.line);

    // Causal cutoff: any "device lost" after `"Guest faulted"` is NEVER a graphics fault.
    let before_guest_fault = |line: u64| first_guest_faulted_line.is_none_or(|g| line < g);

    // --- 1. Graphics fault ---
    // Proven by:
    // - Non-informational `[vk-fault]` before any main-thread `Guest faulted`, OR
    // - `device_lost_submissions > 0` in log (before `Guest faulted`) or `summary.json`
    //   (unless `Guest faulted` happened first without an earlier `[vk-fault]`), OR
    // - `[nyxia-frame] gpu_fault`, `device_lost_shadow_diag`, `summary.frame_cost.snapshot == "gpu_fault"`,
    //   or `summary.gpu_milestones.diag_psb_uma_gpu_faults > 0` before any `Guest faulted` / stop / closed session, OR
    // - Informational `[vk-fault]` paired with a pre-fault, pre-stop `QueueDeviceLost`.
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
        ) && before_guest_fault(e.line)
            && first_session_stop_line.is_none_or(|s| e.line < s)
            && first_closed_session_line.is_none_or(|c| e.line < c)
    });
    let has_pre_fault_queue_dl = events.iter().any(|e| {
        e.kind == EventKind::QueueDeviceLost
            && before_guest_fault(e.line)
            && first_veh_fault_line.is_none_or(|v| e.line < v)
            && first_session_stop_line.is_none_or(|s| e.line < s)
            && first_closed_session_line.is_none_or(|c| e.line < c)
    });

    let summary_dl_submits = summary.map_or(0, RunSummary::total_device_lost_submissions);
    let summary_psb_faults = summary.map_or(0, |s| s.gpu_milestones.diag_psb_uma_gpu_faults);
    let summary_gpu_fault_snapshot = summary.is_some_and(|s| {
        s.frame_cost
            .as_ref()
            .is_some_and(|fc| fc.snapshot == "gpu_fault")
    });

    // If `Guest faulted` happened in stderr.log and NO graphics-fault marker appeared
    // before it, summary-only `gpu_fault` snapshot could reflect a closed-session
    // DeviceLost latched during teardown; never misclassify that as graphics_fault.
    let summary_proves_gpu_fault = first_guest_faulted_line.is_none()
        && (summary_dl_submits > 0 || summary_psb_faults > 0 || summary_gpu_fault_snapshot);

    if has_vk_fault
        || has_log_dl_submits
        || has_pre_fault_gpu_marker
        || (has_vk_fault_info && has_pre_fault_queue_dl)
        || summary_proves_gpu_fault
    {
        let mut evidence = Vec::new();
        for e in events {
            if matches!(
                e.kind,
                EventKind::VkFault
                    | EventKind::VkFaultInfo
                    | EventKind::DeviceLostSubmissions(_)
                    | EventKind::FrameCostGpuFault
                    | EventKind::DeviceLostShadowDiag
                    | EventKind::QueueDeviceLost
            ) && before_guest_fault(e.line)
            {
                evidence.push(to_evidence(e));
            }
        }
        if summary_dl_submits > 0 {
            evidence.push(summary_fact(
                "device_lost_submissions",
                format!("summary.json device_lost_submissions={summary_dl_submits}"),
            ));
        }
        if summary_psb_faults > 0 {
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
        } else if has_log_dl_submits || summary_dl_submits > 0 {
            "device_lost_submissions"
        } else if summary_psb_faults > 0 {
            "psb_uma_gpu_fault"
        } else {
            "gpu_fault"
        };
        return (
            VerdictKind::GraphicsFault,
            "Vulkan host reported a graphics fault or device-lost submission before any guest fault"
                .to_owned(),
            Some(detail.to_owned()),
            evidence,
        );
    }

    // --- 2. Guest watchdog (~30 s without a present) ---
    let watchdog_event = events.iter().find_map(|e| match e.kind {
        EventKind::VehGuestContextWatchdog(ms) => Some((e.line, ms)),
        _ => None,
    });
    if let Some((_wd_line, ms_since_present)) = watchdog_event {
        let mut evidence: Vec<EvidenceItem> = events
            .iter()
            .filter(|e| {
                matches!(
                    e.kind,
                    EventKind::VehGuestFault
                        | EventKind::VehGuestContextWatchdog(_)
                        | EventKind::GuestFaultedMain
                        | EventKind::WorkerFaultRecovery
                        | EventKind::SessionHostClosed
                        | EventKind::QueueDeviceLost
                )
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
        return (
            VerdictKind::GuestWatchdog,
            format!(
                "Guest faulted after {ms_since_present} ms without a present (consistent with the guest's ~30 s hang watchdog)"
            ),
            Some(format!("ms_since_present={ms_since_present}")),
            evidence,
        );
    }

    // --- 3. Guest fault on the main thread (and then closed session) ---
    let summary_faulted = summary
        .and_then(|s| s.status.as_deref())
        .is_some_and(|st| st == "FAULTED");
    if first_guest_faulted_line.is_some() || summary_faulted {
        let mut evidence: Vec<EvidenceItem> = events
            .iter()
            .filter(|e| {
                matches!(
                    e.kind,
                    EventKind::VehGuestFault
                        | EventKind::GuestFaultedMain
                        | EventKind::SessionHostClosed
                        | EventKind::QueueDeviceLost
                        | EventKind::SessionStop
                )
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
        return (
            VerdictKind::GuestFaultMainThread,
            reason,
            had_closed_or_dl.then(|| "followed_by_closed_session".to_owned()),
            evidence,
        );
    }

    let stop_event = events.iter().find(|e| e.kind == EventKind::SessionStop);
    let present_after_exit = events
        .iter()
        .any(|e| e.kind == EventKind::PresentAfterExitRequest);
    let guest_exited_clean = events.iter().any(|e| e.kind == EventKind::GuestExitedClean);
    let summary_status = summary.and_then(|s| s.status.as_deref());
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
    let has_worker_fault = events
        .iter()
        .any(|e| e.kind == EventKind::WorkerFaultRecovery);

    // --- 4. Still running (a recovered worker-thread fault does not end the session) ---
    if summary_running && !has_stop_or_exit {
        let mut evidence = Vec::new();
        if has_worker_fault {
            for e in events {
                if matches!(
                    e.kind,
                    EventKind::VehGuestFault | EventKind::WorkerFaultRecovery
                ) {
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
        let (reason, detail) = if has_worker_fault {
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
        return (VerdictKind::StillRunning, reason, detail, evidence);
    }

    // --- 5. Guest fault on another (worker) thread ---
    if has_worker_fault {
        let mut evidence: Vec<EvidenceItem> = events
            .iter()
            .filter(|e| {
                matches!(
                    e.kind,
                    EventKind::VehGuestFault
                        | EventKind::WorkerFaultRecovery
                        | EventKind::SessionStop
                        | EventKind::SessionHostClosed
                )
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
        return (
            VerdictKind::GuestFaultOtherThread,
            "Guest fault occurred on a non-main worker thread (worker_fault_recovery)".to_owned(),
            Some("worker_fault_recovery".to_owned()),
            evidence,
        );
    }

    // --- 6. Asked to close ---
    if has_stop_or_exit {
        let mut evidence: Vec<EvidenceItem> = events
            .iter()
            .filter(|e| {
                matches!(
                    e.kind,
                    EventKind::SessionStop
                        | EventKind::PresentAfterExitRequest
                        | EventKind::GuestExitedClean
                        | EventKind::SessionHostClosed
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
        let detail = stop_event
            .and_then(|e| e.stop_reason.clone())
            .or_else(|| present_after_exit.then(|| "exit_requested".to_owned()))
            .or_else(|| summary_status.map(str::to_ascii_lowercase));
        let reason = match detail.as_deref() {
            Some(r) => format!("Run ended because it was asked to close ({r})"),
            None => "Run ended cleanly after a close request".to_owned(),
        };
        return (VerdictKind::AskedToClose, reason, detail, evidence);
    }

    // --- 7. Unknown ---
    // Include any ambiguous lines (such as a lone DeviceLost or VEH header without
    // main/worker confirmation) so the caller sees why the evidence did not decide.
    let mut evidence: Vec<EvidenceItem> = events.iter().map(to_evidence).collect();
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
    (VerdictKind::Unknown, reason, None, evidence)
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
