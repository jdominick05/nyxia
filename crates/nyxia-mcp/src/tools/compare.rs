//! `compare` tool: compare two runs side by side, showing only clear differences.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::protocol::{CallToolResult, ToolDefinition};
use crate::sandbox::RunsRoot;

use super::overview::{RunOverview, collect_run_overview};
use super::{opt_f64, read_only_annotations, req_str, round2, sandbox_tool_error};

const DEFAULT_MIN_PCT_DIFF: f64 = 5.0;

#[derive(Debug, Clone, Serialize)]
struct DiffEntry {
    category: &'static str,
    metric: String,
    value_a: Value,
    value_b: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    delta: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    delta_pct: Option<f64>,
}

/// MCP tool definition for `compare`.
#[must_use]
pub fn definition() -> ToolDefinition {
    ToolDefinition {
        name: "compare",
        title: "Compare Two Runs",
        description: "Compare two runs side by side and report only metrics, verdicts, warnings, skips, memory peaks, and cache counters that clearly differ. Unchanged or noisy metrics below min_pct_diff are omitted.",
        input_schema: json!({
            "type": "object",
            "properties": {
                "run_a": {
                    "type": "string",
                    "description": "Baseline run folder name."
                },
                "run_b": {
                    "type": "string",
                    "description": "Candidate run folder name to compare against run_a."
                },
                "min_pct_diff": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1000.0,
                    "default": DEFAULT_MIN_PCT_DIFF,
                    "description": "Minimum relative percent change for continuous timing/memory metrics to count as clearly different (default 5.0)."
                }
            },
            "required": ["run_a", "run_b"],
            "additionalProperties": false
        }),
        output_schema: json!({
            "type": "object",
            "properties": {
                "run_a": { "type": "string" },
                "run_b": { "type": "string" },
                "min_pct_diff": { "type": "number" },
                "differences": { "type": "array" },
                "unchanged_metrics": { "type": "integer" },
                "note": { "type": "string" }
            },
            "required": ["run_a", "run_b", "min_pct_diff", "differences", "unchanged_metrics"]
        }),
        annotations: read_only_annotations("Compare Two Runs"),
    }
}

/// Execute the `compare` tool.
#[must_use]
pub fn call(root: &RunsRoot, args: &Map<String, Value>) -> CallToolResult {
    let run_a = match req_str(args, "run_a") {
        Ok(r) => r,
        Err(err) => return err,
    };
    let run_b = match req_str(args, "run_b") {
        Ok(r) => r,
        Err(err) => return err,
    };
    let min_pct = match opt_f64(args, "min_pct_diff") {
        Ok(None) => DEFAULT_MIN_PCT_DIFF,
        Ok(Some(v)) if (0.0..=1000.0).contains(&v) => v,
        Ok(Some(_)) => {
            return CallToolResult::tool_error("min_pct_diff must be between 0.0 and 1000.0");
        }
        Err(err) => return err,
    };

    let dir_a = match root.resolve_run_dir(run_a) {
        Ok(d) => d,
        Err(err) => return sandbox_tool_error(err),
    };
    let dir_b = match root.resolve_run_dir(run_b) {
        Ok(d) => d,
        Err(err) => return sandbox_tool_error(err),
    };

    let ov_a = match collect_run_overview(root, run_a, &dir_a, 5) {
        Ok(o) => o,
        Err(err) => return err,
    };
    let ov_b = match collect_run_overview(root, run_b, &dir_b, 5) {
        Ok(o) => o,
        Err(err) => return err,
    };

    let (diffs, unchanged) = diff_overviews(&ov_a, &ov_b, min_pct);

    let mut notes = Vec::new();
    if let Some(n) = &ov_a.note {
        notes.push(format!("{run_a}: {n}"));
    }
    if let Some(n) = &ov_b.note {
        notes.push(format!("{run_b}: {n}"));
    }
    if unchanged > 0 {
        notes.push(format!(
            "{unchanged} metric(s) were identical or within the {min_pct:.1}% threshold and omitted"
        ));
    }
    let note = (!notes.is_empty()).then(|| notes.join("; "));

    let mut text = format!(
        "Compare {run_a} vs {run_b}: {} clear difference(s) ({unchanged} omitted)\n",
        diffs.len()
    );
    for d in &diffs {
        match (d.delta, d.delta_pct) {
            (Some(delta), Some(pct)) => {
                let _ = writeln!(
                    text,
                    "  [{}] {}: {} -> {} (delta={:+.2}, {:+.1}%)",
                    d.category, d.metric, d.value_a, d.value_b, delta, pct
                );
            }
            (Some(delta), None) => {
                let _ = writeln!(
                    text,
                    "  [{}] {}: {} -> {} (delta={:+.2})",
                    d.category, d.metric, d.value_a, d.value_b, delta
                );
            }
            _ => {
                let _ = writeln!(
                    text,
                    "  [{}] {}: {} -> {}",
                    d.category, d.metric, d.value_a, d.value_b
                );
            }
        }
    }
    if let Some(n) = &note {
        let _ = writeln!(text, "Note: {n}");
    }

    let mut structured = json!({
        "run_a": run_a,
        "run_b": run_b,
        "min_pct_diff": min_pct,
        "differences": diffs,
        "unchanged_metrics": unchanged,
    });
    if let Some(n) = note
        && let Some(obj) = structured.as_object_mut()
    {
        obj.insert("note".to_owned(), Value::String(n));
    }

    CallToolResult::ok_structured(text, structured)
}

struct DiffBuilder {
    diffs: Vec<DiffEntry>,
    unchanged: usize,
    min_pct: f64,
}

impl DiffBuilder {
    fn new(min_pct: f64) -> Self {
        Self {
            diffs: Vec::new(),
            unchanged: 0,
            min_pct,
        }
    }

    fn cmp_str(&mut self, cat: &'static str, metric: &str, va: Option<&str>, vb: Option<&str>) {
        if va != vb {
            self.diffs.push(DiffEntry {
                category: cat,
                metric: metric.to_owned(),
                value_a: va.map_or(Value::Null, |s| Value::String(s.to_owned())),
                value_b: vb.map_or(Value::Null, |s| Value::String(s.to_owned())),
                delta: None,
                delta_pct: None,
            });
        } else {
            self.unchanged += 1;
        }
    }

    fn cmp_u64(&mut self, cat: &'static str, metric: &str, va: u64, vb: u64, pct_gate: bool) {
        if va == vb {
            self.unchanged += 1;
            return;
        }
        let delta = (vb as f64) - (va as f64);
        let pct = (va > 0).then(|| round2((delta / (va as f64)) * 100.0));
        let clearly_differs = if !pct_gate || va == 0 || vb == 0 {
            true
        } else {
            pct.is_some_and(|p| p.abs() >= self.min_pct)
        };
        if clearly_differs {
            self.diffs.push(DiffEntry {
                category: cat,
                metric: metric.to_owned(),
                value_a: json!(va),
                value_b: json!(vb),
                delta: Some(round2(delta)),
                delta_pct: pct,
            });
        } else {
            self.unchanged += 1;
        }
    }

    fn cmp_opt_f64(
        &mut self,
        cat: &'static str,
        metric: &str,
        va: Option<f64>,
        vb: Option<f64>,
        min_abs: f64,
    ) {
        match (va, vb) {
            (None, None) => self.unchanged += 1,
            (Some(x), None) | (None, Some(x)) if x.abs() < min_abs => self.unchanged += 1,
            (Some(x), None) => self.diffs.push(DiffEntry {
                category: cat,
                metric: metric.to_owned(),
                value_a: json!(round2(x)),
                value_b: Value::Null,
                delta: None,
                delta_pct: None,
            }),
            (None, Some(y)) => self.diffs.push(DiffEntry {
                category: cat,
                metric: metric.to_owned(),
                value_a: Value::Null,
                value_b: json!(round2(y)),
                delta: None,
                delta_pct: None,
            }),
            (Some(x), Some(y)) => {
                let delta = y - x;
                let pct = (x.abs() > 1e-6).then(|| round2((delta / x) * 100.0));
                let exceeds = delta.abs() >= min_abs
                    && (x.abs() <= 1e-6 || pct.is_some_and(|p| p.abs() >= self.min_pct));
                if exceeds {
                    self.diffs.push(DiffEntry {
                        category: cat,
                        metric: metric.to_owned(),
                        value_a: json!(round2(x)),
                        value_b: json!(round2(y)),
                        delta: Some(round2(delta)),
                        delta_pct: pct,
                    });
                } else {
                    self.unchanged += 1;
                }
            }
        }
    }
}

fn diff_overviews(a: &RunOverview, b: &RunOverview, min_pct: f64) -> (Vec<DiffEntry>, usize) {
    let mut d = DiffBuilder::new(min_pct);

    d.cmp_str(
        "outcome",
        "verdict",
        Some(a.verdict.as_str()),
        Some(b.verdict.as_str()),
    );
    d.cmp_str(
        "outcome",
        "status",
        a.status.as_deref(),
        b.status.as_deref(),
    );

    d.cmp_u64(
        "frames",
        "presented",
        a.frames.presented,
        b.frames.presented,
        true,
    );
    d.cmp_u64(
        "frames",
        "slow_frames",
        a.frames.slow_frames,
        b.frames.slow_frames,
        false,
    );
    d.cmp_opt_f64(
        "frames",
        "steady_p50_ms",
        a.frames.steady_p50_ms,
        b.frames.steady_p50_ms,
        1.0,
    );
    d.cmp_opt_f64(
        "frames",
        "steady_p95_ms",
        a.frames.steady_p95_ms,
        b.frames.steady_p95_ms,
        2.0,
    );
    d.cmp_opt_f64(
        "frames",
        "steady_p99_ms",
        a.frames.steady_p99_ms,
        b.frames.steady_p99_ms,
        2.0,
    );
    d.cmp_opt_f64(
        "frames",
        "worst_frame_ms",
        a.frames.worst_frame_ms,
        b.frames.worst_frame_ms,
        5.0,
    );

    d.cmp_opt_f64(
        "memory",
        "peak_commit_mb",
        a.memory_peaks.peak_commit_mb,
        b.memory_peaks.peak_commit_mb,
        16.0,
    );
    d.cmp_opt_f64(
        "memory",
        "peak_ram_mb",
        a.memory_peaks.peak_ram_mb,
        b.memory_peaks.peak_ram_mb,
        16.0,
    );
    d.cmp_opt_f64(
        "memory",
        "min_avail_ram_mb",
        a.memory_peaks.min_avail_ram_mb,
        b.memory_peaks.min_avail_ram_mb,
        16.0,
    );
    d.cmp_opt_f64(
        "memory",
        "min_commit_free_mb",
        a.memory_peaks.min_commit_free_mb,
        b.memory_peaks.min_commit_free_mb,
        16.0,
    );
    d.cmp_opt_f64(
        "memory",
        "peak_vram_mb",
        a.memory_peaks.peak_vram_mb,
        b.memory_peaks.peak_vram_mb,
        16.0,
    );

    d.cmp_str(
        "pipeline_store",
        "pipeline_cache_status",
        a.pipeline_store.pipeline_cache_status.as_deref(),
        b.pipeline_store.pipeline_cache_status.as_deref(),
    );
    d.cmp_str(
        "pipeline_store",
        "shader_cache_status",
        a.pipeline_store.shader_cache_status.as_deref(),
        b.pipeline_store.shader_cache_status.as_deref(),
    );
    d.cmp_u64(
        "pipeline_store",
        "shader_cache_hits",
        a.pipeline_store.shader_cache_hits,
        b.pipeline_store.shader_cache_hits,
        true,
    );
    d.cmp_u64(
        "pipeline_store",
        "shader_cache_misses",
        a.pipeline_store.shader_cache_misses,
        b.pipeline_store.shader_cache_misses,
        true,
    );
    d.cmp_u64(
        "pipeline_store",
        "pso_demand_compiles",
        a.pipeline_store.pso_demand_compiles,
        b.pipeline_store.pso_demand_compiles,
        true,
    );

    d.cmp_u64(
        "skips",
        "total_recorded",
        a.skips.total_recorded,
        b.skips.total_recorded,
        false,
    );
    d.cmp_u64(
        "skips",
        "unavailable_psos_created",
        a.skips.unavailable_psos_created,
        b.skips.unavailable_psos_created,
        false,
    );

    d.cmp_u64(
        "faults",
        "guest_faults",
        u64::from(a.faults.guest_faults),
        u64::from(b.faults.guest_faults),
        false,
    );
    d.cmp_u64(
        "faults",
        "guest_breakpoints",
        u64::from(a.faults.guest_breakpoints),
        u64::from(b.faults.guest_breakpoints),
        false,
    );
    d.cmp_u64(
        "faults",
        "host_fault_logs",
        u64::from(a.faults.host_fault_logs),
        u64::from(b.faults.host_fault_logs),
        false,
    );

    // Warning counts by kind.
    let warn_keys: BTreeSet<&String> = a
        .warnings_by_kind
        .keys()
        .chain(b.warnings_by_kind.keys())
        .collect();
    for key in warn_keys {
        let va = a.warnings_by_kind.get(key).copied().unwrap_or(0);
        let vb = b.warnings_by_kind.get(key).copied().unwrap_or(0);
        d.cmp_u64("warnings", &format!("warning.{key}"), va, vb, false);
    }

    // Skip reasons.
    let skip_keys: BTreeSet<&String> = a
        .skips
        .by_reason
        .keys()
        .chain(b.skips.by_reason.keys())
        .collect();
    for key in skip_keys {
        let va = a.skips.by_reason.get(key).copied().unwrap_or(0);
        let vb = b.skips.by_reason.get(key).copied().unwrap_or(0);
        d.cmp_u64("skips", &format!("skip_reason.{key}"), va, vb, false);
    }

    (d.diffs, d.unchanged)
}
