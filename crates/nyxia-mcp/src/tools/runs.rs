//! `runs` tool: list run subfolders with time, length, state, and last frame.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::UNIX_EPOCH;

use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::formats::{parse_nyxia_frame, parse_nyxia_mem, parse_session_stop, read_mem_csv};
use crate::log_stream::stream_lines;
use crate::pictures::discover_png_paths;
use crate::protocol::{CallToolResult, ToolDefinition};
use crate::sandbox::RunsRoot;
use crate::summary::load_summary;
use crate::verdict::{VerdictKind, classify_run};

use super::{opt_bool, opt_str, opt_usize_clamped, read_only_annotations, sandbox_tool_error};

const DEFAULT_LIMIT: usize = 50;
const MAX_LIMIT: usize = 500;

#[derive(Debug, Clone, Serialize)]
struct RunSummaryItem {
    run: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    modified_unix_s: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    elapsed_ms: Option<u64>,
    state: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_frame: Option<u64>,
    has_stderr: bool,
    has_summary: bool,
    has_mem_csv: bool,
    has_frame_inspect: bool,
    picture_count: usize,
}

impl RunSummaryItem {
    fn has_any_artifact(&self) -> bool {
        self.has_stderr
            || self.has_summary
            || self.has_mem_csv
            || self.has_frame_inspect
            || self.picture_count > 0
    }
}

fn is_non_run_dir_name(name: &str) -> bool {
    name.starts_with("vk_pipeline_cache.")
        || name.starts_with("spvcache.")
        || name.eq_ignore_ascii_case("tools")
}

/// MCP tool definition for `runs`.
#[must_use]
pub fn definition() -> ToolDefinition {
    ToolDefinition {
        name: "runs",
        title: "List Runs",
        description: "List run subfolders in the runs directory with last modified time, duration (elapsed_ms), state (running or ended), last observed frame, and present artifacts (including has_frame_inspect). Excludes cache/helper directories and empty non-run directories unless include_non_runs=true. Default limit 50 (max 500); includes a note when entries are omitted.",
        input_schema: json!({
            "type": "object",
            "properties": {
                "state": {
                    "type": "string",
                    "enum": ["running", "ended"],
                    "description": "Optional filter by run state."
                },
                "include_non_runs": {
                    "type": "boolean",
                    "default": false,
                    "description": "Include cache/helper directories (vk_pipeline_cache.*, spvcache.*, tools) and directories with no run artifacts (default false)."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_LIMIT,
                    "default": DEFAULT_LIMIT,
                    "description": "Maximum number of runs to return (default 50, max 500)."
                }
            },
            "additionalProperties": false
        }),
        output_schema: json!({
            "type": "object",
            "properties": {
                "runs": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "run": { "type": "string" },
                            "modified_unix_s": { "type": "integer" },
                            "elapsed_ms": { "type": "integer" },
                            "state": { "type": "string", "enum": ["running", "ended"] },
                            "last_frame": { "type": "integer" },
                            "has_stderr": { "type": "boolean" },
                            "has_summary": { "type": "boolean" },
                            "has_mem_csv": { "type": "boolean" },
                            "has_frame_inspect": { "type": "boolean" },
                            "picture_count": { "type": "integer" }
                        },
                        "required": [
                            "run",
                            "state",
                            "has_stderr",
                            "has_summary",
                            "has_mem_csv",
                            "has_frame_inspect",
                            "picture_count"
                        ]
                    }
                },
                "total": { "type": "integer" },
                "returned": { "type": "integer" },
                "truncated": { "type": "boolean" },
                "note": { "type": "string" }
            },
            "required": ["runs", "total", "returned", "truncated"]
        }),
        annotations: read_only_annotations("List Runs"),
    }
}

/// Execute the `runs` tool.
#[must_use]
pub fn call(root: &RunsRoot, args: &Map<String, Value>) -> CallToolResult {
    let state_filter = match opt_str(args, "state") {
        Ok(Some("running")) => Some("running"),
        Ok(Some("ended")) => Some("ended"),
        Ok(Some(other)) => {
            return CallToolResult::tool_error(format!(
                "invalid state filter '{other}' (expected 'running' or 'ended')"
            ));
        }
        Ok(None) => None,
        Err(err) => return err,
    };
    let include_non_runs = match opt_bool(args, "include_non_runs", false) {
        Ok(v) => v,
        Err(err) => return err,
    };
    let limit = match opt_usize_clamped(args, "limit", DEFAULT_LIMIT, 1, MAX_LIMIT) {
        Ok(v) => v,
        Err(err) => return err,
    };

    let entries = match root.list_runs() {
        Ok(e) => e,
        Err(err) => return sandbox_tool_error(err),
    };

    let mut items: Vec<RunSummaryItem> = Vec::with_capacity(entries.len());
    for entry in entries {
        if !include_non_runs && is_non_run_dir_name(&entry.name) {
            continue;
        }
        let item = inspect_run_entry(root, &entry.name, &entry.path);
        if !include_non_runs && !item.has_any_artifact() {
            continue;
        }
        if state_filter.is_some_and(|want| item.state != want) {
            continue;
        }
        items.push(item);
    }

    // Newest modified first, then lexicographical run name for deterministic order.
    items.sort_by(|a, b| {
        b.modified_unix_s
            .cmp(&a.modified_unix_s)
            .then_with(|| a.run.cmp(&b.run))
    });

    let total = items.len();
    let truncated = total > limit;
    if truncated {
        items.truncate(limit);
    }
    let returned = items.len();
    let note = truncated.then(|| {
        format!(
            "list truncated: showing {returned} of {total} run(s) (increase limit up to {MAX_LIMIT})"
        )
    });

    let mut text = format!("Runs: {returned} of {total}\n");
    for item in &items {
        let dur = item
            .elapsed_ms
            .map_or_else(|| "unknown".to_owned(), |ms| format!("{ms}ms"));
        let frame = item
            .last_frame
            .map_or_else(|| "none".to_owned(), |f| f.to_string());
        let mtime = item
            .modified_unix_s
            .map_or_else(|| "unknown".to_owned(), |t| t.to_string());
        let fi_tag = if item.has_frame_inspect {
            " | frame_inspect=yes"
        } else {
            ""
        };
        let _ = writeln!(
            text,
            "- {} | state={} | elapsed={} | last_frame={} | mtime_s={} | pngs={}{fi_tag}",
            item.run, item.state, dur, frame, mtime, item.picture_count
        );
    }
    if let Some(n) = &note {
        let _ = writeln!(text, "Note: {n}");
    }

    let mut structured = json!({
        "runs": items,
        "total": total,
        "returned": returned,
        "truncated": truncated,
    });
    if let Some(n) = note
        && let Some(obj) = structured.as_object_mut()
    {
        obj.insert("note".to_owned(), Value::String(n));
    }

    CallToolResult::ok_structured(text, structured)
}

fn inspect_run_entry(root: &RunsRoot, name: &str, run_dir: &Path) -> RunSummaryItem {
    let stderr_path = root
        .resolve_optional_run_file(run_dir, "stderr.log")
        .ok()
        .flatten();
    let summary_path = root
        .resolve_optional_run_file(run_dir, "summary.json")
        .ok()
        .flatten();
    let mem_csv_path = root
        .resolve_optional_run_file(run_dir, "mem.csv")
        .ok()
        .flatten();
    let frame_inspect_path = root
        .resolve_optional_run_file(run_dir, "frame_inspect/frame_inspect.json")
        .ok()
        .flatten();

    let summary_load = load_summary(summary_path.as_deref());
    let summary = summary_load.as_loaded();

    let mut last_frame = summary.and_then(|s| s.best_last_frame());
    let mut elapsed_ms = summary.and_then(|s| s.elapsed_ms);

    if let Some(path) = stderr_path.as_deref() {
        let _ = stream_lines(path, |line_no, line| {
            if let Some(sf) = parse_nyxia_frame(line_no, line) {
                last_frame = Some(last_frame.map_or(sf.frame, |cur| cur.max(sf.frame)));
            } else if let Some(mp) = parse_nyxia_mem(line) {
                elapsed_ms = Some(elapsed_ms.map_or(mp.t_ms, |cur| cur.max(mp.t_ms)));
            } else if let Some((_, Some(ms))) = parse_session_stop(line) {
                elapsed_ms = Some(elapsed_ms.map_or(ms, |cur| cur.max(ms)));
            }
            true
        });
    }

    if elapsed_ms.is_none()
        && let Some(csv_path) = mem_csv_path.as_deref()
        && let Ok(csv) = read_mem_csv(csv_path)
        && let Some(last) = csv.points.last()
    {
        elapsed_ms = Some(last.t_ms);
    }

    let verdict = classify_run(stderr_path.as_deref(), &summary_load, 4);
    let state = if verdict.verdict == VerdictKind::StillRunning {
        "running"
    } else {
        "ended"
    };

    let modified_unix_s = newest_mtime_unix_s(
        run_dir,
        stderr_path.as_deref(),
        summary_path.as_deref(),
        mem_csv_path.as_deref(),
        frame_inspect_path.as_deref(),
    );
    let picture_count = discover_png_paths(root, run_dir).len();

    RunSummaryItem {
        run: name.to_owned(),
        modified_unix_s,
        elapsed_ms,
        state,
        last_frame,
        has_stderr: stderr_path.is_some(),
        has_summary: summary_path.is_some(),
        has_mem_csv: mem_csv_path.is_some(),
        has_frame_inspect: frame_inspect_path.is_some(),
        picture_count,
    }
}

fn newest_mtime_unix_s(
    run_dir: &Path,
    stderr: Option<&Path>,
    summary: Option<&Path>,
    mem_csv: Option<&Path>,
    frame_inspect: Option<&Path>,
) -> Option<u64> {
    let mut best = path_mtime_s(run_dir);
    for p in [stderr, summary, mem_csv, frame_inspect]
        .into_iter()
        .flatten()
    {
        if let Some(t) = path_mtime_s(p) {
            best = Some(best.map_or(t, |cur| cur.max(t)));
        }
    }
    best
}

fn path_mtime_s(path: &Path) -> Option<u64> {
    fs::metadata(path)
        .ok()?
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()
        .map(|d| d.as_secs())
}
