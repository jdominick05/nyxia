//! `memory` tool: course of RAM/commit and VRAM over time, reduced to a given
//! number of points while preserving endpoints and peaks.

use std::fmt::Write as _;

use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::formats::{MemCsvFormat, MemoryPoint, parse_nyxia_mem, read_mem_csv};
use crate::log_stream::stream_lines;
use crate::protocol::{CallToolResult, ToolDefinition};
use crate::sandbox::RunsRoot;
use crate::summary::{MemoryLedgerSample, load_summary};

use super::{
    opt_str, opt_usize_clamped, read_only_annotations, req_str, round2, sandbox_tool_error,
};

const DEFAULT_POINTS: usize = 60;
const MIN_POINTS: usize = 2;
const MAX_POINTS: usize = 1000;

#[derive(Debug, Clone, Default, Serialize)]
struct MemoryPeaks {
    #[serde(skip_serializing_if = "Option::is_none")]
    commit_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    min_avail_ram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    min_commit_free_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vram_budget_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu_allocated_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    unexplained_mb: Option<f64>,
}

/// MCP tool definition for `memory`.
#[must_use]
pub fn definition() -> ToolDefinition {
    ToolDefinition {
        name: "memory",
        title: "Memory & Video Memory Course",
        description: "Return the time course of process memory (commit/private, RAM/working set, unexplained), available system RAM/commit, and video memory (VRAM usage, budget, GPU allocated) from mem.csv (both compact `t,private,ws,avail_ram,commit_free` byte format and explicit unit-suffixed format), [nyxia-mem] stderr lines, or summary.json, reduced to at most `points` samples while preserving start, end, and peak spikes.",
        input_schema: json!({
            "type": "object",
            "properties": {
                "run": {
                    "type": "string",
                    "description": "Run folder name inside the runs directory."
                },
                "points": {
                    "type": "integer",
                    "minimum": MIN_POINTS,
                    "maximum": MAX_POINTS,
                    "default": DEFAULT_POINTS,
                    "description": "Maximum number of points to return (2..=1000, default 60)."
                },
                "source": {
                    "type": "string",
                    "enum": ["auto", "mem_csv", "stderr", "summary"],
                    "default": "auto",
                    "description": "Preferred data source: auto (mem.csv -> stderr [nyxia-mem] -> summary.json), mem_csv, stderr, or summary."
                }
            },
            "required": ["run"],
            "additionalProperties": false
        }),
        output_schema: json!({
            "type": "object",
            "properties": {
                "run": { "type": "string" },
                "source_used": { "type": "string" },
                "mem_csv_format": {
                    "type": "string",
                    "enum": ["compact_bytes", "unit_suffixed"]
                },
                "raw_samples": { "type": "integer" },
                "returned_points": { "type": "integer" },
                "downsampled": { "type": "boolean" },
                "peaks": { "type": "object" },
                "series": { "type": "array" },
                "note": { "type": "string" }
            },
            "required": [
                "run",
                "source_used",
                "raw_samples",
                "returned_points",
                "downsampled",
                "peaks",
                "series"
            ]
        }),
        annotations: read_only_annotations("Memory & Video Memory Course"),
    }
}

/// Execute the `memory` tool.
#[must_use]
pub fn call(root: &RunsRoot, args: &Map<String, Value>) -> CallToolResult {
    let run = match req_str(args, "run") {
        Ok(r) => r,
        Err(err) => return err,
    };
    let max_points = match opt_usize_clamped(args, "points", DEFAULT_POINTS, MIN_POINTS, MAX_POINTS)
    {
        Ok(v) => v,
        Err(err) => return err,
    };
    let source_pref = match opt_str(args, "source") {
        Ok(None | Some("auto")) => "auto",
        Ok(Some(s @ ("mem_csv" | "stderr" | "summary"))) => s,
        Ok(Some(other)) => {
            return CallToolResult::tool_error(format!(
                "invalid source '{other}' (expected 'auto', 'mem_csv', 'stderr', or 'summary')"
            ));
        }
        Err(err) => return err,
    };

    let run_dir = match root.resolve_run_dir(run) {
        Ok(d) => d,
        Err(err) => return sandbox_tool_error(err),
    };
    let mem_csv_path = match root.resolve_optional_run_file(&run_dir, "mem.csv") {
        Ok(p) => p,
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
    let mut source_used = "none";
    let mut mem_csv_format: Option<MemCsvFormat> = None;
    let mut samples: Vec<MemoryPoint> = Vec::new();

    if (source_pref == "auto" || source_pref == "mem_csv")
        && let Some(csv_path) = mem_csv_path.as_deref()
    {
        match read_mem_csv(csv_path) {
            Ok(csv) => {
                if csv.skipped_rows > 0 {
                    notes.push(format!(
                        "skipped {} malformed or partial row(s) in mem.csv",
                        csv.skipped_rows
                    ));
                }
                if csv.stats.trailing_partial_line {
                    notes.push(
                        "mem.csv ends with an incomplete line (cut off or still growing)"
                            .to_owned(),
                    );
                }
                if csv.stats.non_utf8_lines > 0 {
                    notes.push(format!(
                        "{} mem.csv line(s) had non-UTF-8 bytes",
                        csv.stats.non_utf8_lines
                    ));
                }
                if !csv.points.is_empty() {
                    samples = csv.points;
                    source_used = "mem.csv";
                    mem_csv_format = csv.format;
                }
            }
            Err(_) => notes.push("mem.csv could not be read".to_owned()),
        }
    }

    if samples.is_empty()
        && (source_pref == "auto" || source_pref == "stderr")
        && let Some(path) = stderr_path.as_deref()
    {
        match stream_lines(path, |_line_no, line| {
            if let Some(pt) = parse_nyxia_mem(line) {
                samples.push(pt);
            }
            true
        }) {
            Ok(stats) => {
                if stats.non_utf8_lines > 0 {
                    notes.push(format!(
                        "{} stderr.log line(s) had non-UTF-8 bytes (decoded lossily)",
                        stats.non_utf8_lines
                    ));
                }
                if !samples.is_empty() {
                    source_used = "stderr.log";
                }
            }
            Err(_) => notes.push("stderr.log could not be read".to_owned()),
        }
    }

    if samples.is_empty() && (source_pref == "auto" || source_pref == "summary") {
        let summary_load = load_summary(summary_path.as_deref());
        if let Some(s) = summary_load.as_loaded()
            && let Some(ml) = &s.memory_ledger
        {
            let mut pts = Vec::new();
            if let Some(p) = ledger_sample_to_point(&ml.peak_private) {
                pts.push(p);
            }
            if let Some(p) = ledger_sample_to_point(&ml.final_sample)
                && pts.first().is_none_or(|first| first.t_ms != p.t_ms)
            {
                pts.push(p);
            }
            pts.sort_by_key(|p| p.t_ms);
            if !pts.is_empty() {
                samples = pts;
                source_used = "summary.json";
                notes.push(
                    "only summary.json memory_ledger snapshots available (no mem.csv or [nyxia-mem] series)"
                        .to_owned(),
                );
            }
        }
    }

    let raw_samples = samples.len();
    let peaks = compute_peaks(&samples);
    let (series, downsampled) = downsample_peak_preserving(samples, max_points);
    if downsampled {
        notes.push(format!(
            "series reduced from {raw_samples} raw samples to {} points (preserving start, end, and bucket peaks)",
            series.len()
        ));
    }
    if raw_samples == 0 {
        notes.push("no memory samples found in mem.csv, stderr.log, or summary.json".to_owned());
    }

    let fmt_suffix = mem_csv_format
        .map(|f| format!(", format={}", f.description()))
        .unwrap_or_default();
    let mut text = format!(
        "Memory for {run} (source={source_used}{fmt_suffix}): {} point(s) from {raw_samples} sample(s)\n",
        series.len()
    );
    let _ = writeln!(
        text,
        "Peaks (MiB): commit={} ram={} vram={} vram_budget={} gpu_alloc={} unexplained={}",
        fmt_opt(peaks.commit_mb),
        fmt_opt(peaks.ram_mb),
        fmt_opt(peaks.vram_mb),
        fmt_opt(peaks.vram_budget_mb),
        fmt_opt(peaks.gpu_allocated_mb),
        fmt_opt(peaks.unexplained_mb),
    );
    if peaks.min_avail_ram_mb.is_some() || peaks.min_commit_free_mb.is_some() {
        let _ = writeln!(
            text,
            "System lows (MiB): min_avail_ram={} min_commit_free={}",
            fmt_opt(peaks.min_avail_ram_mb),
            fmt_opt(peaks.min_commit_free_mb),
        );
    }
    for pt in &series {
        if pt.avail_ram_mb.is_some() || pt.commit_free_mb.is_some() {
            let _ = writeln!(
                text,
                "  t_ms={} commit={} ram={} avail_ram={} commit_free={} vram={}",
                pt.t_ms,
                fmt_opt(pt.commit_mb),
                fmt_opt(pt.ram_mb),
                fmt_opt(pt.avail_ram_mb),
                fmt_opt(pt.commit_free_mb),
                fmt_opt(pt.vram_mb),
            );
        } else {
            let _ = writeln!(
                text,
                "  t_ms={} commit={} ram={} vram={}",
                pt.t_ms,
                fmt_opt(pt.commit_mb),
                fmt_opt(pt.ram_mb),
                fmt_opt(pt.vram_mb),
            );
        }
    }
    let note = (!notes.is_empty()).then(|| notes.join("; "));
    if let Some(n) = &note {
        let _ = writeln!(text, "Note: {n}");
    }

    let mut structured = json!({
        "run": run,
        "source_used": source_used,
        "raw_samples": raw_samples,
        "returned_points": series.len(),
        "downsampled": downsampled,
        "peaks": peaks,
        "series": series,
    });
    if let Some(obj) = structured.as_object_mut() {
        if let Some(fmt) = mem_csv_format {
            obj.insert(
                "mem_csv_format".to_owned(),
                Value::String(fmt.as_str().to_owned()),
            );
        }
        if let Some(n) = note {
            obj.insert("note".to_owned(), Value::String(n));
        }
    }

    CallToolResult::ok_structured(text, structured)
}

fn fmt_opt(v: Option<f64>) -> String {
    v.map_or_else(|| "-".to_owned(), |n| format!("{n:.1}"))
}

fn ledger_sample_to_point(sample: &MemoryLedgerSample) -> Option<MemoryPoint> {
    let b2mb = |b: u64| round2(b as f64 / (1024.0 * 1024.0));
    let commit_mb = sample.values.get("private_bytes").copied().map(b2mb);
    let ram_mb = sample.values.get("ws_bytes").copied().map(b2mb);
    let avail_ram_mb = sample.values.get("sys_available_bytes").copied().map(b2mb);
    let commit_free_mb = sample
        .values
        .get("commit_available_bytes")
        .copied()
        .map(b2mb);
    let vram_mb = sample.values.get("vram_bytes").copied().map(b2mb);
    let vram_budget_mb = sample.values.get("vram_budget_bytes").copied().map(b2mb);
    let gpu_allocated_mb = sample.values.get("gpu_allocated_bytes").copied().map(b2mb);
    let unexplained_mb = sample
        .unexplained_bytes
        .map(|b| round2(b as f64 / (1024.0 * 1024.0)));
    if commit_mb.is_none()
        && ram_mb.is_none()
        && avail_ram_mb.is_none()
        && commit_free_mb.is_none()
        && vram_mb.is_none()
        && gpu_allocated_mb.is_none()
    {
        return None;
    }
    Some(MemoryPoint {
        t_ms: sample.t_ms,
        commit_mb,
        ram_mb,
        avail_ram_mb,
        commit_free_mb,
        vram_mb,
        vram_budget_mb,
        gpu_allocated_mb,
        unexplained_mb,
    })
}

fn compute_peaks(samples: &[MemoryPoint]) -> MemoryPeaks {
    let mut peaks = MemoryPeaks::default();
    let max_into = |slot: &mut Option<f64>, val: Option<f64>| {
        if let Some(v) = val
            && v.is_finite()
        {
            let r = round2(v);
            *slot = Some(slot.map_or(r, |cur| cur.max(r)));
        }
    };
    let min_into = |slot: &mut Option<f64>, val: Option<f64>| {
        if let Some(v) = val
            && v.is_finite()
        {
            let r = round2(v);
            *slot = Some(slot.map_or(r, |cur| cur.min(r)));
        }
    };
    for s in samples {
        max_into(&mut peaks.commit_mb, s.commit_mb);
        max_into(&mut peaks.ram_mb, s.ram_mb);
        min_into(&mut peaks.min_avail_ram_mb, s.avail_ram_mb);
        min_into(&mut peaks.min_commit_free_mb, s.commit_free_mb);
        max_into(&mut peaks.vram_mb, s.vram_mb);
        max_into(&mut peaks.vram_budget_mb, s.vram_budget_mb);
        max_into(&mut peaks.gpu_allocated_mb, s.gpu_allocated_mb);
        max_into(&mut peaks.unexplained_mb, s.unexplained_mb);
    }
    peaks
}

fn round_point(mut p: MemoryPoint) -> MemoryPoint {
    p.commit_mb = p.commit_mb.map(round2);
    p.ram_mb = p.ram_mb.map(round2);
    p.avail_ram_mb = p.avail_ram_mb.map(round2);
    p.commit_free_mb = p.commit_free_mb.map(round2);
    p.vram_mb = p.vram_mb.map(round2);
    p.vram_budget_mb = p.vram_budget_mb.map(round2);
    p.gpu_allocated_mb = p.gpu_allocated_mb.map(round2);
    p.unexplained_mb = p.unexplained_mb.map(round2);
    p
}

/// Reduce `samples` to at most `max_points` (with `max_points >= 2`), always
/// preserving the first sample, the last sample, and the highest-pressure point
/// inside each interior bucket so spikes are never hidden.
fn downsample_peak_preserving(
    samples: Vec<MemoryPoint>,
    max_points: usize,
) -> (Vec<MemoryPoint>, bool) {
    let n = samples.len();
    if n <= max_points {
        return (samples.into_iter().map(round_point).collect(), false);
    }
    let mut out = Vec::with_capacity(max_points);
    out.push(round_point(samples[0].clone()));

    let middle = &samples[1..n - 1];
    let buckets = max_points - 2;
    if buckets > 0 && !middle.is_empty() {
        for b in 0..buckets {
            let start = b.saturating_mul(middle.len()) / buckets;
            let end = ((b + 1).saturating_mul(middle.len()) / buckets).max(start + 1);
            let slice = &middle[start..end.min(middle.len())];
            let best = slice
                .iter()
                .max_by(|a, b| score_point(a).total_cmp(&score_point(b)))
                .unwrap_or(&slice[0]);
            out.push(round_point(best.clone()));
        }
    }

    out.push(round_point(samples[n - 1].clone()));
    (out, true)
}

fn score_point(p: &MemoryPoint) -> f64 {
    if p.commit_mb.is_some()
        || p.ram_mb.is_some()
        || p.vram_mb.is_some()
        || p.gpu_allocated_mb.is_some()
    {
        p.commit_mb.unwrap_or(0.0).max(p.ram_mb.unwrap_or(0.0))
            + p.vram_mb
                .unwrap_or(0.0)
                .max(p.gpu_allocated_mb.unwrap_or(0.0))
    } else if let Some(avail) = p.avail_ram_mb.or(p.commit_free_mb) {
        -avail
    } else {
        0.0
    }
}
