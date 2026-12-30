//! `log` tool: streaming search over `stderr.log` with plain text or simple
//! wildcard pattern, tag filter, 1-based line range, and context lines.

use std::collections::VecDeque;
use std::fmt::Write as _;

use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::formats::{extract_tag, normalize_tag_filter};
use crate::log_stream::{TextMatcher, clip_line, stream_lines};
use crate::protocol::{CallToolResult, ToolDefinition};
use crate::sandbox::RunsRoot;

use super::{
    opt_bool, opt_str, opt_u64, opt_usize_clamped, read_only_annotations, req_str,
    sandbox_tool_error,
};

const DEFAULT_LIMIT: usize = 100;
const MAX_LIMIT: usize = 1000;
const MAX_CONTEXT: usize = 20;
const MAX_OUTPUT_LINE_CHARS: usize = 1024;

#[derive(Debug, Clone, Serialize)]
struct ContextLine {
    line: u64,
    text: String,
}

#[derive(Debug, Clone, Serialize)]
struct LogMatch {
    line: u64,
    text: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    before: Vec<ContextLine>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    after: Vec<ContextLine>,
}

/// MCP tool definition for `log`.
#[must_use]
pub fn definition() -> ToolDefinition {
    ToolDefinition {
        name: "log",
        title: "Search Run Log",
        description: "Stream-search a run's stderr.log by plain text or simple wildcard pattern (* and ?), optional tag (e.g. 'nyxia-frame' or '[nyxia-veh]'), 1-based line range (from_line..to_line), and surrounding context lines. Default limit 100 matches (max 1000); marks truncation explicitly.",
        input_schema: json!({
            "type": "object",
            "properties": {
                "run": {
                    "type": "string",
                    "description": "Run folder name inside the runs directory."
                },
                "query": {
                    "type": "string",
                    "description": "Plain substring (default) or wildcard pattern (when pattern=true) to match."
                },
                "pattern": {
                    "type": "boolean",
                    "default": false,
                    "description": "Treat query as a simple wildcard pattern (* matches any chars, ? matches one char)."
                },
                "case_sensitive": {
                    "type": "boolean",
                    "default": false,
                    "description": "Case-sensitive query matching (default false)."
                },
                "tag": {
                    "type": "string",
                    "description": "Filter by leading log tag, with or without brackets (e.g. 'nyxia-skip' or '[vk-fault]')."
                },
                "from_line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-based inclusive start line."
                },
                "to_line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-based inclusive end line."
                },
                "context": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": MAX_CONTEXT,
                    "default": 0,
                    "description": "Number of lines of before/after context per match (0..=20, default 0)."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_LIMIT,
                    "default": DEFAULT_LIMIT,
                    "description": "Maximum matches to return (1..=1000, default 100)."
                }
            },
            "required": ["run"],
            "additionalProperties": false
        }),
        output_schema: json!({
            "type": "object",
            "properties": {
                "run": { "type": "string" },
                "total_lines_scanned": { "type": "integer" },
                "matched_lines": { "type": "integer" },
                "returned_matches": { "type": "integer" },
                "non_utf8_lines": { "type": "integer" },
                "truncated": { "type": "boolean" },
                "matches": { "type": "array" },
                "note": { "type": "string" }
            },
            "required": [
                "run",
                "total_lines_scanned",
                "matched_lines",
                "returned_matches",
                "non_utf8_lines",
                "truncated",
                "matches"
            ]
        }),
        annotations: read_only_annotations("Search Run Log"),
    }
}

/// Execute the `log` tool.
#[must_use]
pub fn call(root: &RunsRoot, args: &Map<String, Value>) -> CallToolResult {
    let run = match req_str(args, "run") {
        Ok(r) => r,
        Err(err) => return err,
    };
    let query = match opt_str(args, "query") {
        Ok(v) => v.unwrap_or(""),
        Err(err) => return err,
    };
    let is_pattern = match opt_bool(args, "pattern", false) {
        Ok(v) => v,
        Err(err) => return err,
    };
    let case_sensitive = match opt_bool(args, "case_sensitive", false) {
        Ok(v) => v,
        Err(err) => return err,
    };
    let tag_filter = match opt_str(args, "tag") {
        Ok(Some(t)) if !t.trim().is_empty() => Some(normalize_tag_filter(t).to_ascii_lowercase()),
        Ok(_) => None,
        Err(err) => return err,
    };
    let from_line = match opt_u64(args, "from_line") {
        Ok(Some(0)) => return CallToolResult::tool_error("from_line is 1-based and must be >= 1"),
        Ok(v) => v,
        Err(err) => return err,
    };
    let to_line = match opt_u64(args, "to_line") {
        Ok(Some(0)) => return CallToolResult::tool_error("to_line is 1-based and must be >= 1"),
        Ok(v) => v,
        Err(err) => return err,
    };
    if let (Some(a), Some(b)) = (from_line, to_line)
        && a > b
    {
        return CallToolResult::tool_error("from_line must be <= to_line");
    }
    let context = match opt_usize_clamped(args, "context", 0, 0, MAX_CONTEXT) {
        Ok(v) => v,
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
        Ok(Some(p)) => p,
        Ok(None) => return CallToolResult::tool_error("stderr.log is missing in this run"),
        Err(err) => return sandbox_tool_error(err),
    };

    let matcher = TextMatcher::new(query, is_pattern, case_sensitive);
    let has_query = !query.is_empty();
    let mut ring: VecDeque<ContextLine> = VecDeque::with_capacity(context);
    let mut matches: Vec<LogMatch> = Vec::new();
    // Indices into `matches` that still need trailing `after` context lines.
    let mut awaiting_after: Vec<(usize, usize)> = Vec::new();
    let mut matched_lines: u64 = 0;
    let mut truncated = false;

    let stats = match stream_lines(&stderr_path, |line_no, line| {
        // Fill trailing `after` context for earlier kept matches first.
        if !awaiting_after.is_empty() {
            let clipped = clip_line(line, MAX_OUTPUT_LINE_CHARS);
            let mut next_pending = Vec::with_capacity(awaiting_after.len());
            for (idx, rem) in awaiting_after.drain(..) {
                matches[idx].after.push(ContextLine {
                    line: line_no,
                    text: clipped.clone(),
                });
                if rem > 1 {
                    next_pending.push((idx, rem - 1));
                }
            }
            awaiting_after = next_pending;
        }

        // Stop early once we passed `to_line` and filled all pending `after` context.
        if let Some(hi) = to_line
            && line_no > hi
        {
            return !awaiting_after.is_empty();
        }

        let in_range =
            from_line.is_none_or(|lo| line_no >= lo) && to_line.is_none_or(|hi| line_no <= hi);

        if in_range {
            let tag_ok = match &tag_filter {
                Some(want) => extract_tag(line).is_some_and(|got| got.eq_ignore_ascii_case(want)),
                None => true,
            };
            let query_ok = !has_query || matcher.is_match(line);

            if tag_ok && query_ok {
                matched_lines = matched_lines.saturating_add(1);
                if matches.len() < limit {
                    let idx = matches.len();
                    matches.push(LogMatch {
                        line: line_no,
                        text: clip_line(line, MAX_OUTPUT_LINE_CHARS),
                        before: ring.iter().cloned().collect(),
                        after: Vec::with_capacity(context),
                    });
                    if context > 0 {
                        awaiting_after.push((idx, context));
                    }
                } else {
                    truncated = true;
                }
            }
        }

        if context > 0 {
            if ring.len() == context {
                ring.pop_front();
            }
            ring.push_back(ContextLine {
                line: line_no,
                text: clip_line(line, MAX_OUTPUT_LINE_CHARS),
            });
        }

        // If we already hit the match limit and no `after` lines remain pending,
        // keep scanning only if counting total matches is cheap — wait: stopping
        // once `limit` matches + their `after` context are gathered keeps huge
        // 200,000-line log searches instant while still reporting `truncated: true`.
        !(truncated && awaiting_after.is_empty())
    }) {
        Ok(s) => s,
        Err(_) => return CallToolResult::tool_error("failed to stream stderr.log"),
    };

    let mut notes = Vec::new();
    if truncated {
        notes.push(format!(
            "matches capped at {limit} (stopped scanning after line {}; more matches may follow)",
            stats.lines_read
        ));
    }
    if stats.non_utf8_lines > 0 {
        notes.push(format!(
            "{} line(s) contained non-UTF-8 bytes and were decoded lossily",
            stats.non_utf8_lines
        ));
    }
    if stats.overlong_lines > 0 {
        notes.push(format!(
            "{} line(s) exceeded the per-line byte safety cap and were truncated",
            stats.overlong_lines
        ));
    }
    if stats.trailing_partial_line {
        notes.push("log ends with an incomplete line (cut off or still growing)".to_owned());
    }
    let note = (!notes.is_empty()).then(|| notes.join("; "));

    let mut text = format!(
        "Log search for {run}: {} match(es) returned (scanned {} lines)\n",
        matches.len(),
        stats.lines_read
    );
    for m in &matches {
        for b in &m.before {
            let _ = writeln!(text, "  L{}: {}", b.line, b.text);
        }
        let _ = writeln!(text, "> L{}: {}", m.line, m.text);
        for a in &m.after {
            let _ = writeln!(text, "  L{}: {}", a.line, a.text);
        }
    }
    if let Some(n) = &note {
        let _ = writeln!(text, "Note: {n}");
    }

    let mut structured = json!({
        "run": run,
        "total_lines_scanned": stats.lines_read,
        "matched_lines": matched_lines,
        "returned_matches": matches.len(),
        "non_utf8_lines": stats.non_utf8_lines,
        "truncated": truncated,
        "matches": matches,
    });
    if let Some(n) = note
        && let Some(obj) = structured.as_object_mut()
    {
        obj.insert("note".to_owned(), Value::String(n));
    }

    CallToolResult::ok_structured(text, structured)
}
