//! `faults` tool: guest faults with registers, `ms_since_present`, and nearby memory notes.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::formats::{FaultParser, ParsedFault, parse_nyxia_mem};
use crate::log_stream::{clip_line, stream_lines};
use crate::protocol::{CallToolResult, ToolDefinition};
use crate::sandbox::RunsRoot;
use crate::summary::load_summary;

use super::{
    opt_bool, opt_u64, opt_usize_clamped, read_only_annotations, req_str, sandbox_tool_error,
};

const DEFAULT_LIMIT: usize = 20;
const MAX_LIMIT: usize = 100;
const DEFAULT_MEMORY_WINDOW_LINES: u64 = 50;
const MAX_MEMORY_WINDOW_LINES: u64 = 500;
const MAX_MEMORY_NOTES_PER_FAULT: usize = 8;

#[derive(Debug, Clone, Serialize)]
struct NearbyMemoryNote {
    line: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    t_ms: Option<u64>,
    text: String,
}

#[derive(Debug, Clone, Serialize)]
struct FaultRecord {
    index: usize,
    line: u64,
    kind: String,
    exception_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    exception_code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rip: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    base: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rva: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tid: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    guest_thread: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    t_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    av_op: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fault_addr: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ms_since_present: Option<u64>,
    registers: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tls: Option<String>,
    memory_inspection: Vec<String>,
    stack_frames: Vec<String>,
    siblings: Vec<String>,
    nearby_memory_notes: Vec<NearbyMemoryNote>,
}

/// MCP tool definition for `faults`.
#[must_use]
pub fn definition() -> ToolDefinition {
    ToolDefinition {
        name: "faults",
        title: "Guest Faults & Context",
        description: "List guest (and optionally host) faults from [nyxia-veh] and [nyxia-kernel] worker_fault_recovery with CPU registers, time since the last present (ms_since_present), VEH memory inspection lines, and nearby [nyxia-mem]/[nyxia-xmem] notes. Default limit 20 (max 100).",
        input_schema: json!({
            "type": "object",
            "properties": {
                "run": {
                    "type": "string",
                    "description": "Run folder name inside the runs directory."
                },
                "include_host": {
                    "type": "boolean",
                    "default": true,
                    "description": "Include host/external VEH faults in addition to guest faults (default true)."
                },
                "memory_window_lines": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": MAX_MEMORY_WINDOW_LINES,
                    "default": DEFAULT_MEMORY_WINDOW_LINES,
                    "description": "Line window around each fault to collect [nyxia-mem]/[nyxia-xmem] notes (default 50, max 500; 0 disables nearby memory notes)."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_LIMIT,
                    "default": DEFAULT_LIMIT,
                    "description": "Maximum faults to return (default 20, max 100)."
                }
            },
            "required": ["run"],
            "additionalProperties": false
        }),
        output_schema: json!({
            "type": "object",
            "properties": {
                "run": { "type": "string" },
                "summary_counts": { "type": "object" },
                "total_faults": { "type": "integer" },
                "returned": { "type": "integer" },
                "truncated": { "type": "boolean" },
                "faults": { "type": "array" },
                "note": { "type": "string" }
            },
            "required": [
                "run",
                "summary_counts",
                "total_faults",
                "returned",
                "truncated",
                "faults"
            ]
        }),
        annotations: read_only_annotations("Guest Faults & Context"),
    }
}

/// Execute the `faults` tool.
#[must_use]
pub fn call(root: &RunsRoot, args: &Map<String, Value>) -> CallToolResult {
    let run = match req_str(args, "run") {
        Ok(r) => r,
        Err(err) => return err,
    };
    let include_host = match opt_bool(args, "include_host", true) {
        Ok(v) => v,
        Err(err) => return err,
    };
    let window_lines = match opt_u64(args, "memory_window_lines") {
        Ok(None) => DEFAULT_MEMORY_WINDOW_LINES,
        Ok(Some(v)) if v <= MAX_MEMORY_WINDOW_LINES => v,
        Ok(Some(_)) => {
            return CallToolResult::tool_error(format!(
                "argument 'memory_window_lines' must be between 0 and {MAX_MEMORY_WINDOW_LINES}"
            ));
        }
        Err(err) => return err,
    };
    let limit = match opt_usize_clamped(args, "limit", DEFAULT_LIMIT, 1, MAX_LIMIT) {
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

    let mut notes = Vec::new();
    let mut parser = FaultParser::default();
    let mut mem_events: Vec<NearbyMemoryNote> = Vec::new();

    if let Some(path) = stderr_path.as_deref() {
        match stream_lines(path, |line_no, line| {
            parser.feed(line_no, line);
            if line.starts_with("[nyxia-mem] ")
                || line.starts_with("[nyxia-xmem] ")
                || line.starts_with("[nyxia-images] ")
            {
                let t_ms = parse_nyxia_mem(line)
                    .map(|p| p.t_ms)
                    .or_else(|| extract_t_ms(line));
                mem_events.push(NearbyMemoryNote {
                    line: line_no,
                    t_ms,
                    text: clip_line(line, 260),
                });
            }
            true
        }) {
            Ok(stats) => {
                parser.finish();
                if stats.non_utf8_lines > 0 {
                    notes.push(format!(
                        "{} stderr.log line(s) had non-UTF-8 bytes (decoded lossily)",
                        stats.non_utf8_lines
                    ));
                }
            }
            Err(_) => notes.push("stderr.log could not be read".to_owned()),
        }
    } else {
        notes.push("stderr.log is missing".to_owned());
    }

    let summary_load = load_summary(summary_path.as_deref());
    let summary_counts = match summary_load.as_loaded() {
        Some(s) => json!({
            "guest_faults": s.faults.guest_faults,
            "guest_breakpoints": s.faults.guest_breakpoints,
            "host_fault_logs": s.faults.host_fault_logs,
        }),
        None => json!({
            "guest_faults": 0,
            "guest_breakpoints": 0,
            "host_fault_logs": 0,
        }),
    };

    let filtered: Vec<ParsedFault> = parser
        .faults
        .into_iter()
        .filter(|f| include_host || f.kind != "host")
        .collect();

    let total_faults = filtered.len();
    let truncated = total_faults > limit;
    if truncated {
        notes.push(format!(
            "fault list truncated: showing {limit} of {total_faults} fault(s)"
        ));
    }

    let records: Vec<FaultRecord> = filtered
        .into_iter()
        .take(limit)
        .enumerate()
        .map(|(idx, f)| {
            let nearby = collect_nearby_memory_notes(&f, &mem_events, window_lines);
            FaultRecord {
                index: idx + 1,
                line: f.line,
                kind: f.kind,
                exception_name: f.exception_name,
                exception_code: f.exception_code,
                rip: f.rip,
                base: f.base,
                rva: f.rva,
                tid: f.tid,
                guest_thread: f.guest_thread,
                t_ms: f.t_ms,
                av_op: f.av_op,
                fault_addr: f.fault_addr,
                ms_since_present: f.ms_since_present,
                registers: f.registers,
                tls: f.tls,
                memory_inspection: f.memory_inspection,
                stack_frames: f.stack_frames,
                siblings: f.siblings,
                nearby_memory_notes: nearby,
            }
        })
        .collect();

    let returned = records.len();
    let mut text = format!("Faults for {run}: {returned} of {total_faults}\n");
    for rec in &records {
        let _ = writeln!(
            text,
            "#{} L{} [{}] {} ({}) tid={} t_ms={} ms_since_present={} rva={}",
            rec.index,
            rec.line,
            rec.kind,
            rec.exception_name,
            rec.exception_code.as_deref().unwrap_or("?"),
            rec.tid.map_or_else(|| "?".to_owned(), |v| v.to_string()),
            rec.t_ms.map_or_else(|| "?".to_owned(), |v| v.to_string()),
            rec.ms_since_present
                .map_or_else(|| "none".to_owned(), |v| v.to_string()),
            rec.rva.as_deref().unwrap_or("?"),
        );
        if !rec.registers.is_empty() {
            let regs: String = rec
                .registers
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(" ");
            let _ = writeln!(text, "  regs: {regs}");
        }
        if !rec.nearby_memory_notes.is_empty() {
            let _ = writeln!(
                text,
                "  memory notes: {} nearby",
                rec.nearby_memory_notes.len()
            );
        }
    }
    let note = (!notes.is_empty()).then(|| notes.join("; "));
    if let Some(n) = &note {
        let _ = writeln!(text, "Note: {n}");
    }

    let mut structured = json!({
        "run": run,
        "summary_counts": summary_counts,
        "total_faults": total_faults,
        "returned": returned,
        "truncated": truncated,
        "faults": records,
    });
    if let Some(n) = note
        && let Some(obj) = structured.as_object_mut()
    {
        obj.insert("note".to_owned(), Value::String(n));
    }

    CallToolResult::ok_structured(text, structured)
}

fn extract_t_ms(line: &str) -> Option<u64> {
    for tok in line.split_whitespace() {
        if let Some(v) = tok.strip_prefix("t_ms=")
            && let Ok(n) = v.parse::<u64>()
        {
            return Some(n);
        }
    }
    None
}

fn collect_nearby_memory_notes(
    fault: &ParsedFault,
    mem_events: &[NearbyMemoryNote],
    window_lines: u64,
) -> Vec<NearbyMemoryNote> {
    if window_lines == 0 {
        return Vec::new();
    }
    let lo = fault.line.saturating_sub(window_lines);
    let hi = fault.line.saturating_add(window_lines);
    let mut matches: Vec<&NearbyMemoryNote> = mem_events
        .iter()
        .filter(|ev| {
            let in_line_window = ev.line >= lo && ev.line <= hi;
            let in_time_window = match (fault.t_ms, ev.t_ms) {
                (Some(ft), Some(et)) => ft.abs_diff(et) <= 5_000,
                _ => false,
            };
            in_line_window || in_time_window
        })
        .collect();
    if matches.is_empty() {
        // If no memory note fell within the window, include the closest preceding sample.
        return mem_events
            .iter()
            .rev()
            .find(|ev| ev.line <= fault.line)
            .cloned()
            .into_iter()
            .collect();
    }
    if matches.len() > MAX_MEMORY_NOTES_PER_FAULT {
        matches.sort_by_key(|ev| (ev.line.abs_diff(fault.line), ev.line));
        matches.truncate(MAX_MEMORY_NOTES_PER_FAULT);
        matches.sort_by_key(|ev| ev.line);
    }
    matches.into_iter().cloned().collect()
}
