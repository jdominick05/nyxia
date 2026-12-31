//! `frames` tool: frame times in a range or above a threshold with cost breakdown.

use std::collections::HashMap;
use std::fmt::Write as _;

use serde_json::{Map, Value, json};

use crate::formats::{ParsedFrameGpu, ParsedSlowFrame, parse_nyxia_frame, parse_nyxia_frame_gpu};
use crate::log_stream::stream_lines;
use crate::protocol::{CallToolResult, ToolDefinition};
use crate::sandbox::RunsRoot;
use crate::summary::load_summary;

use super::{
    opt_f64, opt_str, opt_u64, opt_usize_clamped, read_only_annotations, req_str, round2,
    sandbox_tool_error,
};

const DEFAULT_LIMIT: usize = 50;
const MAX_LIMIT: usize = 500;

/// MCP tool definition for `frames`.
#[must_use]
pub fn definition() -> ToolDefinition {
    ToolDefinition {
        name: "frames",
        title: "Frame Times & Cost Breakdown",
        description: "Query slow frame times in a frame range or above a millisecond limit, with per-category presenting-thread cost, guest CPU, unexplained time, other threads, GPU waits, submits, descriptor/upload costs, and optional GPU queue timings. Default limit 50 (max 500).",
        input_schema: json!({
            "type": "object",
            "properties": {
                "run": {
                    "type": "string",
                    "description": "Run folder name inside the runs directory."
                },
                "from_frame": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Inclusive lower bound on frame index."
                },
                "to_frame": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Inclusive upper bound on frame index."
                },
                "min_ms": {
                    "type": "number",
                    "minimum": 0.0,
                    "description": "Only include frames with total frame time >= min_ms."
                },
                "sort": {
                    "type": "string",
                    "enum": ["frame", "ms_desc", "longest"],
                    "default": "frame",
                    "description": "Sort order: ascending by frame number ('frame', default) or longest first ('ms_desc' or 'longest')."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_LIMIT,
                    "default": DEFAULT_LIMIT,
                    "description": "Maximum frames to return (default 50, max 500)."
                }
            },
            "required": ["run"],
            "additionalProperties": false
        }),
        output_schema: json!({
            "type": "object",
            "properties": {
                "run": { "type": "string" },
                "source": { "type": "string" },
                "total_matched": { "type": "integer" },
                "returned": { "type": "integer" },
                "truncated": { "type": "boolean" },
                "frames": { "type": "array" },
                "note": { "type": "string" }
            },
            "required": ["run", "source", "total_matched", "returned", "truncated", "frames"]
        }),
        annotations: read_only_annotations("Frame Times & Cost Breakdown"),
    }
}

/// Execute the `frames` tool.
#[must_use]
pub fn call(root: &RunsRoot, args: &Map<String, Value>) -> CallToolResult {
    let run = match req_str(args, "run") {
        Ok(r) => r,
        Err(err) => return err,
    };
    let from_frame = match opt_u64(args, "from_frame") {
        Ok(v) => v,
        Err(err) => return err,
    };
    let to_frame = match opt_u64(args, "to_frame") {
        Ok(v) => v,
        Err(err) => return err,
    };
    if let (Some(a), Some(b)) = (from_frame, to_frame)
        && a > b
    {
        return CallToolResult::tool_error("from_frame must be <= to_frame");
    }
    let min_ms = match opt_f64(args, "min_ms") {
        Ok(v) => v,
        Err(err) => return err,
    };
    if let Some(m) = min_ms
        && m < 0.0
    {
        return CallToolResult::tool_error("min_ms must be >= 0");
    }
    let sort_ms_desc = match opt_str(args, "sort") {
        Ok(None | Some("frame")) => false,
        Ok(Some("ms_desc" | "longest")) => true,
        Ok(Some(other)) => {
            return CallToolResult::tool_error(format!(
                "invalid sort '{other}' (expected 'frame', 'ms_desc', or 'longest')"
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
    let mut frames: Vec<ParsedSlowFrame> = Vec::new();
    let mut gpu_by_frame: HashMap<u64, ParsedFrameGpu> = HashMap::new();
    let mut source = "none";

    if let Some(path) = stderr_path.as_deref() {
        match stream_lines(path, |line_no, line| {
            if let Some(sf) = parse_nyxia_frame(line_no, line) {
                frames.push(sf);
            } else if let Some(gpu) = parse_nyxia_frame_gpu(line) {
                gpu_by_frame.insert(gpu.frame, gpu);
            }
            true
        }) {
            Ok(stats) => {
                if !frames.is_empty() {
                    source = "stderr.log";
                }
                if stats.non_utf8_lines > 0 {
                    notes.push(format!(
                        "{} stderr.log line(s) had non-UTF-8 bytes (decoded lossily)",
                        stats.non_utf8_lines
                    ));
                }
            }
            Err(_) => notes.push("stderr.log could not be read".to_owned()),
        }
    }

    for f in &mut frames {
        if let Some(gpu) = gpu_by_frame.get(&f.frame) {
            f.gpu = Some(gpu.clone());
        }
    }

    // Fall back to `summary.json` `frame_cost.worst` when `stderr.log` had no
    // `[nyxia-frame]` lines.
    if frames.is_empty() {
        let summary_load = load_summary(summary_path.as_deref());
        if let Some(s) = summary_load.as_loaded()
            && let Some(fc) = &s.frame_cost
            && !fc.worst.is_empty()
        {
            source = "summary.json";
            notes.push(
                "no [nyxia-frame] lines in stderr.log; showing summary.json frame_cost.worst"
                    .to_owned(),
            );
            for w in &fc.worst {
                frames.push(ParsedSlowFrame {
                    line: 0,
                    frame: w.frame,
                    ms: round2(w.ms),
                    present_thread_changed: w.present_thread_changed,
                    guest_cpu_ms: round2(w.guest_cpu_ms),
                    unexplained_ms: round2(w.unexplained_ms),
                    thread_ms: w.thread_ms.clone(),
                    other_threads_ms: w.other_threads_ms.clone(),
                    gpu_waits_ms: w.gpu_waits_ms.clone(),
                    longest_wait: None,
                    diagnostics_ms: 0.0,
                    submits: w.submits,
                    lists_created: w.lists_created,
                    lists_rebegun: w.lists_rebegun,
                    va_table_builds: w.va_table_builds,
                    va_table_repeat_gen_builds: w.va_table_repeat_gen_builds,
                    shadow_mb_hashed: round2(w.shadow_mb_hashed),
                    hard_faults: w.hard_faults,
                    readback_reason: w.readback_reason.clone(),
                    desc_scan_ms: (w.descriptors.slots > 0).then(|| round2(w.descriptors.ms)),
                    upload_staged_mb: (w.uploads.staged_bytes > 0)
                        .then(|| round2(w.uploads.staged_bytes as f64 / (1024.0 * 1024.0))),
                    gpu: w.gpu.as_ref().map(|g| ParsedFrameGpu {
                        frame: w.frame,
                        submits: g.submits,
                        direct_ms: round2(g.direct_ms),
                        compute_ms: round2(g.compute_ms),
                        copy_ms: round2(g.copy_ms),
                        other_ms: round2(g.other_ms),
                        spans: g.spans,
                        incomplete_submits: g.incomplete_submits,
                        busy_ms: 0.0,
                        idle_ms: 0.0,
                        covered_ms: 0.0,
                    }),
                });
            }
        }
    }

    frames.retain(|f| {
        if let Some(lo) = from_frame
            && f.frame < lo
        {
            return false;
        }
        if let Some(hi) = to_frame
            && f.frame > hi
        {
            return false;
        }
        if let Some(min) = min_ms
            && f.ms < min
        {
            return false;
        }
        true
    });

    if sort_ms_desc {
        frames.sort_by(|a, b| b.ms.total_cmp(&a.ms).then_with(|| a.frame.cmp(&b.frame)));
    } else {
        frames.sort_by_key(|f| (f.frame, f.line));
    }

    let total_matched = frames.len();
    let truncated = total_matched > limit;
    if truncated {
        frames.truncate(limit);
        notes.push(format!(
            "result truncated: showing {limit} of {total_matched} matching frame(s)"
        ));
    }
    let returned = frames.len();

    let mut text = format!("Frames ({source}): {returned} of {total_matched} matched\n");
    for f in &frames {
        let mut top: Vec<(&String, &f64)> = f.thread_ms.iter().collect();
        top.sort_by(|a, b| b.1.total_cmp(a.1));
        let top_str: String = top
            .into_iter()
            .take(4)
            .map(|(k, v)| format!("{k}={v:.1}"))
            .collect::<Vec<_>>()
            .join(" ");
        let _ = writeln!(
            text,
            "  frame={} ms={:.1} guest_cpu={:.1} unexplained={:.1} submits={} hard_faults={} [{}]",
            f.frame, f.ms, f.guest_cpu_ms, f.unexplained_ms, f.submits, f.hard_faults, top_str
        );
    }
    let note = (!notes.is_empty()).then(|| notes.join("; "));
    if let Some(n) = &note {
        let _ = writeln!(text, "Note: {n}");
    }

    let mut structured = json!({
        "run": run,
        "source": source,
        "total_matched": total_matched,
        "returned": returned,
        "truncated": truncated,
        "frames": frames,
    });
    if let Some(n) = note
        && let Some(obj) = structured.as_object_mut()
    {
        obj.insert("note".to_owned(), Value::String(n));
    }

    CallToolResult::ok_structured(text, structured)
}
