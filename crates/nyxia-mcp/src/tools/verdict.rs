//! `verdict` tool: classify how a run ended with ordered proving lines.

use std::fmt::Write as _;

use serde_json::{Map, Value, json};

use crate::protocol::{CallToolResult, ToolDefinition};
use crate::sandbox::RunsRoot;
use crate::summary::load_summary;
use crate::verdict::classify_run;

use super::{opt_usize_clamped, read_only_annotations, req_str, sandbox_tool_error};

const DEFAULT_MAX_EVIDENCE: usize = 30;
const MAX_EVIDENCE: usize = 200;

/// MCP tool definition for `verdict`.
#[must_use]
pub fn definition() -> ToolDefinition {
    ToolDefinition {
        name: "verdict",
        title: "Run Verdict",
        description: "Determine how a run ended (graphics_fault, guest_fault_main_thread, guest_fault_other_thread, guest_watchdog, asked_to_close, still_running, or unknown) with the proving log lines in exact log order. A device-lost line after 'Guest faulted' is never called a graphics fault, and a guest hang watchdog from which the run recovered and continued is listed separately in `remarks` with its time rather than overriding how the run ended.",
        input_schema: json!({
            "type": "object",
            "properties": {
                "run": {
                    "type": "string",
                    "description": "Run folder name inside the runs directory."
                },
                "max_evidence": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_EVIDENCE,
                    "default": DEFAULT_MAX_EVIDENCE,
                    "description": "Maximum proving lines to return (default 30, max 200)."
                }
            },
            "required": ["run"],
            "additionalProperties": false
        }),
        output_schema: json!({
            "type": "object",
            "properties": {
                "run": { "type": "string" },
                "verdict": {
                    "type": "string",
                    "enum": [
                        "graphics_fault",
                        "guest_fault_main_thread",
                        "guest_fault_other_thread",
                        "guest_watchdog",
                        "asked_to_close",
                        "still_running",
                        "unknown"
                    ]
                },
                "reason": { "type": "string" },
                "detail": { "type": "string" },
                "remarks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "line": { "type": "integer" },
                            "t_ms": { "type": "integer" },
                            "ms_since_present": { "type": "integer" },
                            "recovered_by_worker_fault_recovery": { "type": "boolean" },
                            "text": { "type": "string" }
                        },
                        "required": [
                            "line",
                            "ms_since_present",
                            "recovered_by_worker_fault_recovery",
                            "text"
                        ]
                    }
                },
                "evidence": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "line": { "type": "integer" },
                            "source": { "type": "string" },
                            "role": { "type": "string" },
                            "text": { "type": "string" }
                        },
                        "required": ["source", "role", "text"]
                    }
                },
                "omitted_evidence": { "type": "integer" },
                "truncated": { "type": "boolean" },
                "note": { "type": "string" }
            },
            "required": ["run", "verdict", "reason", "evidence", "omitted_evidence", "truncated"]
        }),
        annotations: read_only_annotations("Run Verdict"),
    }
}

/// Execute the `verdict` tool.
#[must_use]
pub fn call(root: &RunsRoot, args: &Map<String, Value>) -> CallToolResult {
    let run = match req_str(args, "run") {
        Ok(r) => r,
        Err(err) => return err,
    };
    let max_evidence =
        match opt_usize_clamped(args, "max_evidence", DEFAULT_MAX_EVIDENCE, 1, MAX_EVIDENCE) {
            Ok(v) => v,
            Err(err) => return err,
        };
    let run_dir = match root.resolve_run_dir(run) {
        Ok(d) => d,
        Err(err) => return sandbox_tool_error(err),
    };
    let stderr_path = match root.resolve_optional_run_file(&run_dir, "stderr.log") {
        Ok(p) => p,
        Err(err) => return sandbox_tool_error(err),
    };
    let summary_path = match root.resolve_optional_run_file(&run_dir, "summary.json") {
        Ok(p) => p,
        Err(err) => return sandbox_tool_error(err),
    };

    let summary_load = load_summary(summary_path.as_deref());
    let report = classify_run(stderr_path.as_deref(), &summary_load, max_evidence);

    let mut text = format!(
        "Run: {}\nVerdict: {}\nReason: {}\n",
        run,
        report.verdict.as_str(),
        report.reason
    );
    if !report.remarks.is_empty() {
        text.push_str("Remarks:\n");
        for remark in &report.remarks {
            let _ = writeln!(text, "  - {}", remark.text);
        }
    }
    if !report.evidence.is_empty() {
        text.push_str("Evidence (in log order):\n");
        for item in &report.evidence {
            match item.line {
                Some(n) => {
                    let _ = writeln!(text, "  L{n} [{}] {}", item.role, item.text);
                }
                None => {
                    let _ = writeln!(text, "  {} [{}] {}", item.source, item.role, item.text);
                }
            }
        }
    }
    if let Some(note) = &report.note {
        let _ = writeln!(text, "Note: {note}");
    }

    let mut structured = json!({
        "run": run,
        "verdict": report.verdict,
        "reason": report.reason,
        "evidence": report.evidence,
        "omitted_evidence": report.omitted_evidence,
        "truncated": report.truncated,
    });
    if let Some(obj) = structured.as_object_mut() {
        if let Some(d) = report.detail {
            obj.insert("detail".to_owned(), Value::String(d));
        }
        if !report.remarks.is_empty() {
            obj.insert("remarks".to_owned(), json!(report.remarks));
        }
        if let Some(n) = report.note {
            obj.insert("note".to_owned(), Value::String(n));
        }
    }

    CallToolResult::ok_structured(text, structured)
}
