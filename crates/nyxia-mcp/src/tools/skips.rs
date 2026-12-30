//! `skips` tool: skipped draws and dispatches grouped by reason and shader.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::formats::{ParsedSkipRow, SkipAccumulator};
use crate::log_stream::stream_lines;
use crate::protocol::{CallToolResult, ToolDefinition};
use crate::sandbox::RunsRoot;
use crate::summary::{RunSummary, load_summary};

use super::{opt_str, opt_usize_clamped, read_only_annotations, req_str, sandbox_tool_error};

const DEFAULT_LIMIT: usize = 50;
const MAX_LIMIT: usize = 500;

#[derive(Debug, Clone, Serialize)]
struct SkipReasonGroup {
    reason: String,
    stage: String,
    rows: u64,
    recorded: u64,
    direct: u64,
    indirect: u64,
    submitted: u64,
}

#[derive(Debug, Clone, Serialize)]
struct SkipShaderGroup {
    shader_hash: String,
    stage: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    refusal: Option<String>,
    rows: u64,
    recorded: u64,
    submitted: u64,
}

/// MCP tool definition for `skips`.
#[must_use]
pub fn definition() -> ToolDefinition {
    ToolDefinition {
        name: "skips",
        title: "Skipped Draws & Dispatches",
        description: "Report skipped draws and dispatches from [nyxia-skip] ledger lines and summary.json milestones, grouped by reason and by shader hash with recorded/direct/indirect/submitted counts, plus how many recorded skips have no reason row in the log. Default row limit 50 (max 500).",
        input_schema: json!({
            "type": "object",
            "properties": {
                "run": {
                    "type": "string",
                    "description": "Run folder name inside the runs directory."
                },
                "stage": {
                    "type": "string",
                    "description": "Optional stage filter (e.g. 'compute', 'graphics', 'mesh')."
                },
                "reason": {
                    "type": "string",
                    "description": "Optional case-insensitive substring filter on skip reason."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_LIMIT,
                    "default": DEFAULT_LIMIT,
                    "description": "Maximum detailed rows to return (default 50, max 500)."
                }
            },
            "required": ["run"],
            "additionalProperties": false
        }),
        output_schema: json!({
            "type": "object",
            "properties": {
                "run": { "type": "string" },
                "total_recorded": { "type": "integer" },
                "explained_in_log": { "type": "integer" },
                "unexplained_in_log": { "type": "integer" },
                "summary_counters": { "type": "object" },
                "by_reason": { "type": "array" },
                "by_shader": { "type": "array" },
                "rows": { "type": "array" },
                "total_rows": { "type": "integer" },
                "returned_rows": { "type": "integer" },
                "truncated": { "type": "boolean" },
                "note": { "type": "string" }
            },
            "required": [
                "run",
                "total_recorded",
                "explained_in_log",
                "unexplained_in_log",
                "summary_counters",
                "by_reason",
                "by_shader",
                "rows",
                "total_rows",
                "returned_rows",
                "truncated"
            ]
        }),
        annotations: read_only_annotations("Skipped Draws & Dispatches"),
    }
}

/// Execute the `skips` tool.
#[must_use]
pub fn call(root: &RunsRoot, args: &Map<String, Value>) -> CallToolResult {
    let run = match req_str(args, "run") {
        Ok(r) => r,
        Err(err) => return err,
    };
    let stage_filter = match opt_str(args, "stage") {
        Ok(v) => v.map(str::to_ascii_lowercase),
        Err(err) => return err,
    };
    let reason_filter = match opt_str(args, "reason") {
        Ok(v) => v.map(str::to_ascii_lowercase),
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
    let mut acc = SkipAccumulator::default();
    if let Some(path) = stderr_path.as_deref() {
        match stream_lines(path, |_line_no, line| {
            acc.feed(line);
            true
        }) {
            Ok(stats) => {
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
    let summary = summary_load.as_loaded();
    let summary_counters = build_summary_counters(&acc, summary);
    let log_summary_total = acc.summary_recorded.saturating_add(acc.summary_unlisted);
    let summary_milestone_skips = summary.map_or(0, RunSummary::total_summary_skips);

    let all_rows = acc.into_rows();
    let mut all_row_recorded: u64 = 0;
    let mut explained_in_log: u64 = 0;
    for row in &all_rows {
        all_row_recorded = all_row_recorded.saturating_add(row.recorded);
        if !row.reason.trim().is_empty() {
            explained_in_log = explained_in_log.saturating_add(row.recorded);
        }
    }
    let total_recorded = all_row_recorded
        .max(log_summary_total)
        .max(summary_milestone_skips);
    let unexplained_in_log = total_recorded.saturating_sub(explained_in_log);
    if unexplained_in_log > 0 {
        notes.push(format!(
            "{unexplained_in_log} of {total_recorded} recorded skip(s) have no [nyxia-skip] row with a reason in stderr.log"
        ));
    }

    let mut rows: Vec<ParsedSkipRow> = all_rows
        .into_iter()
        .filter(|row| {
            if let Some(st) = &stage_filter
                && row.stage.to_ascii_lowercase() != *st
            {
                return false;
            }
            if let Some(rf) = &reason_filter
                && !row.reason.to_ascii_lowercase().contains(rf)
            {
                return false;
            }
            true
        })
        .collect();

    rows.sort_by(|a, b| {
        b.recorded
            .cmp(&a.recorded)
            .then_with(|| b.submitted.cmp(&a.submitted))
            .then_with(|| a.pipeline.cmp(&b.pipeline))
    });

    // Aggregate by (reason, stage) and by (shader_hash, stage, refusal) over all matching rows.
    let mut reason_map: BTreeMap<(String, String), SkipReasonGroup> = BTreeMap::new();
    let mut shader_map: BTreeMap<(String, String, Option<String>), SkipShaderGroup> =
        BTreeMap::new();

    for row in &rows {
        let r_entry = reason_map
            .entry((row.reason.clone(), row.stage.clone()))
            .or_insert_with(|| SkipReasonGroup {
                reason: row.reason.clone(),
                stage: row.stage.clone(),
                rows: 0,
                recorded: 0,
                direct: 0,
                indirect: 0,
                submitted: 0,
            });
        r_entry.rows += 1;
        r_entry.recorded = r_entry.recorded.saturating_add(row.recorded);
        r_entry.direct = r_entry.direct.saturating_add(row.direct);
        r_entry.indirect = r_entry.indirect.saturating_add(row.indirect);
        r_entry.submitted = r_entry.submitted.saturating_add(row.submitted);

        for sh in &row.shaders {
            let s_entry = shader_map
                .entry((sh.hash.clone(), sh.stage.clone(), sh.refusal.clone()))
                .or_insert_with(|| SkipShaderGroup {
                    shader_hash: sh.hash.clone(),
                    stage: sh.stage.clone(),
                    refusal: sh.refusal.clone(),
                    rows: 0,
                    recorded: 0,
                    submitted: 0,
                });
            s_entry.rows += 1;
            s_entry.recorded = s_entry.recorded.saturating_add(row.recorded);
            s_entry.submitted = s_entry.submitted.saturating_add(row.submitted);
        }
    }

    let mut by_reason: Vec<SkipReasonGroup> = reason_map.into_values().collect();
    by_reason.sort_by(|a, b| {
        b.recorded
            .cmp(&a.recorded)
            .then_with(|| a.reason.cmp(&b.reason))
    });

    let mut by_shader: Vec<SkipShaderGroup> = shader_map.into_values().collect();
    by_shader.sort_by(|a, b| {
        b.recorded
            .cmp(&a.recorded)
            .then_with(|| a.shader_hash.cmp(&b.shader_hash))
    });

    let total_rows = rows.len();
    let mut truncated = false;
    if rows.len() > limit {
        rows.truncate(limit);
        truncated = true;
        notes.push(format!(
            "detailed rows truncated: showing {limit} of {total_rows} row(s)"
        ));
    }
    if by_shader.len() > limit {
        let total_shaders = by_shader.len();
        by_shader.truncate(limit);
        truncated = true;
        notes.push(format!(
            "by_shader list truncated: showing {limit} of {total_shaders} shader(s)"
        ));
    }
    let returned_rows = rows.len();

    let mut text = format!(
        "Skips for {run}: recorded={total_recorded} (explained_in_log={explained_in_log}, without_log_row={unexplained_in_log}); {total_rows} row(s), {} reason group(s), {} shader group(s)\n",
        by_reason.len(),
        by_shader.len()
    );
    for g in by_reason.iter().take(15) {
        let _ = writeln!(
            text,
            "  [{}] reason=\"{}\" rows={} recorded={} (direct={} indirect={}) submitted={}",
            g.stage, g.reason, g.rows, g.recorded, g.direct, g.indirect, g.submitted
        );
    }
    let note = (!notes.is_empty()).then(|| notes.join("; "));
    if let Some(n) = &note {
        let _ = writeln!(text, "Note: {n}");
    }

    let mut structured = json!({
        "run": run,
        "total_recorded": total_recorded,
        "explained_in_log": explained_in_log,
        "unexplained_in_log": unexplained_in_log,
        "summary_counters": summary_counters,
        "by_reason": by_reason,
        "by_shader": by_shader,
        "rows": rows,
        "total_rows": total_rows,
        "returned_rows": returned_rows,
        "truncated": truncated,
    });
    if let Some(n) = note
        && let Some(obj) = structured.as_object_mut()
    {
        obj.insert("note".to_owned(), Value::String(n));
    }

    CallToolResult::ok_structured(text, structured)
}

fn build_summary_counters(acc: &SkipAccumulator, summary: Option<&RunSummary>) -> Value {
    let gm = summary.map(|s| &s.gpu_milestones);
    json!({
        "log_summary_rows": acc.summary_rows,
        "log_summary_recorded": acc.summary_recorded,
        "log_summary_unlisted": acc.summary_unlisted,
        "summary_milestone_skips": summary.map_or(0, RunSummary::total_summary_skips),
        "unavailable_psos_created": gm.map_or(0, |g| g.unavailable_psos_created),
        "unavailable_pso_draws_skipped": gm.map_or(0, |g| g.unavailable_pso_draws_skipped),
        "unavailable_pso_dispatches_skipped": gm.map_or(0, |g| g.unavailable_pso_dispatches_skipped),
        "inline_va_draws_skipped": gm.map_or(0, |g| g.inline_va_draws_skipped),
        "inline_va_dispatches_skipped": gm.map_or(0, |g| g.inline_va_dispatches_skipped),
        "unbounded_psb_bitcast_draws_skipped": gm.map_or(0, |g| g.unbounded_psb_bitcast_draws_skipped),
        "unbounded_psb_bitcast_dispatches_skipped": gm.map_or(0, |g| g.unbounded_psb_bitcast_dispatches_skipped),
        "rt_stage_gated_dispatches_skipped": gm.map_or(0, |g| g.rt_stage_gated_dispatches_skipped),
        "mesh_draws_skipped": gm.map_or(0, |g| g.mesh_draws_skipped),
        "direct_mesh_dispatch_skipped": summary.and_then(|s| s.direct_mesh_dispatch).map_or(0, |m| m.skipped),
    })
}
