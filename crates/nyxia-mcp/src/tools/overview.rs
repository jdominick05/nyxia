//! `overview` tool: one-page summary of a run (reused by `compare`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::formats::{
    MemCsvFormat, PipelineStoreLogCounters, SkipAccumulator, VehFaultKind, classify_veh_fault_line,
    classify_warning_kind, parse_nyxia_frame, parse_nyxia_mem, parse_session_stop, read_mem_csv,
};
use crate::log_stream::stream_lines;
use crate::pictures::discover_png_paths;
use crate::protocol::{CallToolResult, ToolDefinition};
use crate::sandbox::RunsRoot;
use crate::summary::{RunSummary, load_summary};
use crate::verdict::{VerdictKind, WatchdogRemark, classify_run};

use super::{opt_usize_clamped, read_only_annotations, req_str, round2, sandbox_tool_error};

const DEFAULT_LONGEST_FRAMES: usize = 5;
const MAX_LONGEST_FRAMES: usize = 20;

/// Compact representation of one longest frame for overview output.
#[derive(Debug, Clone, Serialize)]
pub struct LongestFrameItem {
    pub frame: u64,
    pub ms: f64,
    pub guest_cpu_ms: f64,
    pub unexplained_ms: f64,
    pub top_categories: Vec<(String, f64)>,
}

/// Frame statistics section of [`RunOverview`].
#[derive(Debug, Clone, Default, Serialize)]
pub struct OverviewFrames {
    pub presented: u64,
    pub slow_frames: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_frame: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub streaming_p50_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steady_p50_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steady_p95_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steady_p99_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steady_max_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worst_frame_ms: Option<f64>,
}

/// Pipeline and shader store counters section of [`RunOverview`].
#[derive(Debug, Clone, Default, Serialize)]
pub struct OverviewPipelineStore {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pipeline_cache_status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pipeline_cache_supplied_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pipeline_cache_driver_retained: Option<bool>,
    pub pipeline_cache_checkpoints: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shader_cache_status: Option<String>,
    pub shader_cache_loaded_compiled: u64,
    pub shader_cache_hits: u64,
    pub shader_cache_misses: u64,
    pub shader_cache_negative_hits: u64,
    pub shader_cache_budget_hits: u64,
    pub shader_cache_checkpoints: u64,
    pub pso_created_graphics: u64,
    pub pso_created_mesh: u64,
    pub pso_created_compute: u64,
    pub pso_materialized_graphics: u64,
    pub pso_materialized_mesh: u64,
    pub pso_materialized_compute: u64,
    pub pso_demand_compiles: u64,
    pub pso_prewarm_completed: u64,
    pub usage_journal_loaded: u64,
    pub usage_journal_prewarmed_before_bind: u64,
    pub vk_feedback_cache_hits: u64,
    pub vk_feedback_cache_misses: u64,
}

/// Peak memory, system-free lows, and video memory figures (MiB).
#[derive(Debug, Clone, Default, Serialize)]
pub struct OverviewMemoryPeaks {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_commit_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_ram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_avail_ram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_commit_free_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_vram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_budget_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_gpu_allocated_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_unexplained_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mem_csv_format: Option<MemCsvFormat>,
}

/// Skipped draws/dispatches/shaders section of [`RunOverview`].
#[derive(Debug, Clone, Default, Serialize)]
pub struct OverviewSkips {
    pub total_recorded: u64,
    pub explained_in_log: u64,
    pub unexplained_in_log: u64,
    pub distinct_rows: usize,
    pub summary_milestone_skips: u64,
    pub unavailable_psos_created: u64,
    pub by_reason: BTreeMap<String, u64>,
}

/// Fault counts section of [`RunOverview`].
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct OverviewFaultCounts {
    pub guest_faults: u32,
    pub guest_breakpoints: u32,
    pub host_fault_logs: u32,
}

/// Full one-page run overview data structure (also consumed by `compare`).
#[derive(Debug, Clone, Serialize)]
pub struct RunOverview {
    pub run: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
    pub verdict: VerdictKind,
    pub verdict_reason: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub verdict_remarks: Vec<WatchdogRemark>,
    pub frames: OverviewFrames,
    pub longest_frames: Vec<LongestFrameItem>,
    pub warnings_by_kind: BTreeMap<String, u64>,
    pub pipeline_store: OverviewPipelineStore,
    pub memory_peaks: OverviewMemoryPeaks,
    pub skips: OverviewSkips,
    pub faults: OverviewFaultCounts,
    pub picture_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// MCP tool definition for `overview`.
#[must_use]
pub fn definition() -> ToolDefinition {
    ToolDefinition {
        name: "overview",
        title: "Run Overview",
        description: "One-page summary of a run: frames, longest frames, how it ended (verdict), warnings by kind, pipeline/shader store counters, peaks of memory and video memory, lowest available system RAM, faults, and shaders/work skipped (including recorded skips without a log row).",
        input_schema: json!({
            "type": "object",
            "properties": {
                "run": {
                    "type": "string",
                    "description": "Run folder name inside the runs directory."
                },
                "longest_frames": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_LONGEST_FRAMES,
                    "default": DEFAULT_LONGEST_FRAMES,
                    "description": "Number of longest frames to include (default 5, max 20)."
                }
            },
            "required": ["run"],
            "additionalProperties": false
        }),
        output_schema: json!({
            "type": "object",
            "properties": {
                "run": { "type": "string" },
                "status": { "type": "string" },
                "elapsed_ms": { "type": "integer" },
                "verdict": { "type": "string" },
                "verdict_reason": { "type": "string" },
                "verdict_remarks": { "type": "array" },
                "frames": { "type": "object" },
                "longest_frames": { "type": "array" },
                "warnings_by_kind": { "type": "object" },
                "pipeline_store": { "type": "object" },
                "memory_peaks": { "type": "object" },
                "skips": { "type": "object" },
                "faults": { "type": "object" },
                "picture_count": { "type": "integer" },
                "note": { "type": "string" }
            },
            "required": [
                "run",
                "verdict",
                "verdict_reason",
                "frames",
                "longest_frames",
                "warnings_by_kind",
                "pipeline_store",
                "memory_peaks",
                "skips",
                "faults",
                "picture_count"
            ]
        }),
        annotations: read_only_annotations("Run Overview"),
    }
}

/// Collect overview data for `run_name` at `run_dir`.
pub fn collect_run_overview(
    root: &RunsRoot,
    run_name: &str,
    run_dir: &Path,
    longest_limit: usize,
) -> Result<RunOverview, CallToolResult> {
    let stderr_path = root
        .resolve_optional_run_file(run_dir, "stderr.log")
        .map_err(sandbox_tool_error)?;
    let summary_path = root
        .resolve_optional_run_file(run_dir, "summary.json")
        .map_err(sandbox_tool_error)?;
    let mem_csv_path = root
        .resolve_optional_run_file(run_dir, "mem.csv")
        .map_err(sandbox_tool_error)?;

    let summary_load = load_summary(summary_path.as_deref());
    let summary = summary_load.as_loaded();
    let verdict_report = classify_run(stderr_path.as_deref(), &summary_load, 10);

    let mut notes: Vec<String> = Vec::new();
    if let Some(sn) = summary_load.note() {
        notes.push(sn);
    }

    let mut warnings_by_kind: BTreeMap<String, u64> = BTreeMap::new();
    let mut skip_acc = SkipAccumulator::default();
    let mut store_logs = PipelineStoreLogCounters::default();
    let mut log_slow_frames: Vec<LongestFrameItem> = Vec::new();
    let mut log_slow_count: u64 = 0;
    let mut last_frame = summary.and_then(RunSummary::best_last_frame);
    let mut elapsed_ms = summary.and_then(|s| s.elapsed_ms);
    let mut peaks = OverviewMemoryPeaks::default();
    let mut log_guest_faults: u32 = 0;
    let mut log_guest_breakpoints: u32 = 0;
    let mut log_host_fault_logs: u32 = 0;

    if let Some(path) = stderr_path.as_deref() {
        match stream_lines(path, |line_no, line| {
            if let Some(kind) = classify_warning_kind(line) {
                *warnings_by_kind.entry(kind.to_owned()).or_insert(0) += 1;
            }
            skip_acc.feed(line);
            store_logs.feed(line);
            if let Some(veh_kind) = classify_veh_fault_line(line) {
                match veh_kind {
                    VehFaultKind::Guest { is_breakpoint } => {
                        log_guest_faults = log_guest_faults.saturating_add(1);
                        if is_breakpoint {
                            log_guest_breakpoints = log_guest_breakpoints.saturating_add(1);
                        }
                    }
                    VehFaultKind::Host => {
                        log_host_fault_logs = log_host_fault_logs.saturating_add(1);
                    }
                }
            }
            if let Some(sf) = parse_nyxia_frame(line_no, line) {
                log_slow_count = log_slow_count.saturating_add(1);
                last_frame = Some(last_frame.map_or(sf.frame, |cur| cur.max(sf.frame)));
                let mut cats: Vec<(String, f64)> = sf
                    .thread_ms
                    .into_iter()
                    .map(|(k, v)| (k, round2(v)))
                    .collect();
                cats.sort_by(|a, b| b.1.total_cmp(&a.1));
                cats.truncate(4);
                push_top_frame(
                    &mut log_slow_frames,
                    LongestFrameItem {
                        frame: sf.frame,
                        ms: round2(sf.ms),
                        guest_cpu_ms: round2(sf.guest_cpu_ms),
                        unexplained_ms: round2(sf.unexplained_ms),
                        top_categories: cats,
                    },
                    longest_limit,
                );
            } else if let Some(mp) = parse_nyxia_mem(line) {
                elapsed_ms = Some(elapsed_ms.map_or(mp.t_ms, |cur| cur.max(mp.t_ms)));
                update_peaks(
                    &mut peaks,
                    mp.commit_mb,
                    mp.ram_mb,
                    mp.avail_ram_mb,
                    mp.commit_free_mb,
                    mp.vram_mb,
                    mp.vram_budget_mb,
                    mp.gpu_allocated_mb,
                    mp.unexplained_mb,
                );
            } else if let Some((_, Some(ms))) = parse_session_stop(line) {
                elapsed_ms = Some(elapsed_ms.map_or(ms, |cur| cur.max(ms)));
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
                if stats.trailing_partial_line {
                    notes.push("stderr.log ends with an incomplete line".to_owned());
                }
            }
            Err(_) => notes.push("stderr.log could not be read".to_owned()),
        }
    } else {
        notes.push("stderr.log is missing".to_owned());
    }

    if let Some(csv_path) = mem_csv_path.as_deref() {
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
                    peaks.mem_csv_format = csv.format;
                }
                for mp in &csv.points {
                    elapsed_ms = Some(elapsed_ms.map_or(mp.t_ms, |cur| cur.max(mp.t_ms)));
                    update_peaks(
                        &mut peaks,
                        mp.commit_mb,
                        mp.ram_mb,
                        mp.avail_ram_mb,
                        mp.commit_free_mb,
                        mp.vram_mb,
                        mp.vram_budget_mb,
                        mp.gpu_allocated_mb,
                        mp.unexplained_mb,
                    );
                }
            }
            Err(_) => notes.push("mem.csv could not be read".to_owned()),
        }
    }

    if let Some(s) = summary {
        merge_summary_memory_peaks(s, &mut peaks);
        if log_slow_frames.is_empty()
            && let Some(fc) = &s.frame_cost
        {
            for w in &fc.worst {
                let mut cats: Vec<(String, f64)> = w
                    .thread_ms
                    .iter()
                    .map(|(k, &v)| (k.clone(), round2(v)))
                    .collect();
                cats.sort_by(|a, b| b.1.total_cmp(&a.1));
                cats.truncate(4);
                push_top_frame(
                    &mut log_slow_frames,
                    LongestFrameItem {
                        frame: w.frame,
                        ms: round2(w.ms),
                        guest_cpu_ms: round2(w.guest_cpu_ms),
                        unexplained_ms: round2(w.unexplained_ms),
                        top_categories: cats,
                    },
                    longest_limit,
                );
            }
        }
    }

    let frames = build_frames_section(summary, last_frame, log_slow_count, &log_slow_frames);
    let pipeline_store = build_pipeline_store(summary, &store_logs);
    let skips = build_skips_section(summary, skip_acc);
    let faults = match summary {
        Some(s) => OverviewFaultCounts {
            guest_faults: s.faults.guest_faults.max(log_guest_faults),
            guest_breakpoints: s.faults.guest_breakpoints.max(log_guest_breakpoints),
            host_fault_logs: s.faults.host_fault_logs.max(log_host_fault_logs),
        },
        None => OverviewFaultCounts {
            guest_faults: log_guest_faults,
            guest_breakpoints: log_guest_breakpoints,
            host_fault_logs: log_host_fault_logs,
        },
    };
    let picture_count = discover_png_paths(root, run_dir).len();

    Ok(RunOverview {
        run: run_name.to_owned(),
        status: summary.and_then(|s| s.status.clone()),
        elapsed_ms,
        verdict: verdict_report.verdict,
        verdict_reason: verdict_report.reason,
        verdict_remarks: verdict_report.remarks,
        frames,
        longest_frames: log_slow_frames,
        warnings_by_kind,
        pipeline_store,
        memory_peaks: peaks,
        skips,
        faults,
        picture_count,
        note: (!notes.is_empty()).then(|| notes.join("; ")),
    })
}

/// Execute the `overview` tool.
#[must_use]
pub fn call(root: &RunsRoot, args: &Map<String, Value>) -> CallToolResult {
    let run = match req_str(args, "run") {
        Ok(r) => r,
        Err(err) => return err,
    };
    let longest_limit = match opt_usize_clamped(
        args,
        "longest_frames",
        DEFAULT_LONGEST_FRAMES,
        1,
        MAX_LONGEST_FRAMES,
    ) {
        Ok(v) => v,
        Err(err) => return err,
    };
    let run_dir = match root.resolve_run_dir(run) {
        Ok(d) => d,
        Err(err) => return sandbox_tool_error(err),
    };
    let ov = match collect_run_overview(root, run, &run_dir, longest_limit) {
        Ok(o) => o,
        Err(err) => return err,
    };

    let mut text = String::new();
    let _ = writeln!(
        text,
        "Run: {} | Verdict: {} ({})",
        ov.run,
        ov.verdict.as_str(),
        ov.verdict_reason
    );
    for remark in &ov.verdict_remarks {
        let _ = writeln!(text, "Remark: {}", remark.text);
    }
    let _ = writeln!(
        text,
        "Frames: presented={} slow={} last_frame={} worst_ms={}",
        ov.frames.presented,
        ov.frames.slow_frames,
        ov.frames
            .last_frame
            .map_or_else(|| "none".to_owned(), |f| f.to_string()),
        ov.frames
            .worst_frame_ms
            .map_or_else(|| "none".to_owned(), |m| format!("{m:.1}"))
    );
    if !ov.longest_frames.is_empty() {
        text.push_str("Longest frames:\n");
        for f in &ov.longest_frames {
            let _ = writeln!(
                text,
                "  frame={} ms={:.1} guest_cpu={:.1} unexplained={:.1}",
                f.frame, f.ms, f.guest_cpu_ms, f.unexplained_ms
            );
        }
    }
    let csv_fmt_note = ov
        .memory_peaks
        .mem_csv_format
        .map(|f| format!(" (mem.csv: {})", f.as_str()))
        .unwrap_or_default();
    let _ = writeln!(
        text,
        "Memory peaks (MiB): commit={} ram={} vram={} vram_budget={}{csv_fmt_note}",
        opt_mb_str(ov.memory_peaks.peak_commit_mb),
        opt_mb_str(ov.memory_peaks.peak_ram_mb),
        opt_mb_str(ov.memory_peaks.peak_vram_mb),
        opt_mb_str(ov.memory_peaks.vram_budget_mb)
    );
    if ov.memory_peaks.min_avail_ram_mb.is_some() || ov.memory_peaks.min_commit_free_mb.is_some() {
        let _ = writeln!(
            text,
            "Lowest available RAM (MiB): avail_ram={} commit_free={}",
            opt_mb_str(ov.memory_peaks.min_avail_ram_mb),
            opt_mb_str(ov.memory_peaks.min_commit_free_mb)
        );
    }
    let _ = writeln!(
        text,
        "Pipeline store: vk_cache={} shader_cache={} hits={} misses={} demand_compiles={} prewarm_done={}",
        ov.pipeline_store
            .pipeline_cache_status
            .as_deref()
            .unwrap_or("unknown"),
        ov.pipeline_store
            .shader_cache_status
            .as_deref()
            .unwrap_or("unknown"),
        ov.pipeline_store.shader_cache_hits,
        ov.pipeline_store.shader_cache_misses,
        ov.pipeline_store.pso_demand_compiles,
        ov.pipeline_store.pso_prewarm_completed
    );
    let _ = writeln!(
        text,
        "Skips: recorded={} explained_in_log={} without_log_row={} rows={} summary_milestones={} unavailable_psos={}",
        ov.skips.total_recorded,
        ov.skips.explained_in_log,
        ov.skips.unexplained_in_log,
        ov.skips.distinct_rows,
        ov.skips.summary_milestone_skips,
        ov.skips.unavailable_psos_created
    );
    if ov.skips.unexplained_in_log > 0 {
        let _ = writeln!(
            text,
            "  ({} of {} recorded skip(s) have no [nyxia-skip] row with a reason in stderr.log)",
            ov.skips.unexplained_in_log, ov.skips.total_recorded
        );
    }
    if ov.faults.guest_faults > 0
        || ov.faults.guest_breakpoints > 0
        || ov.faults.host_fault_logs > 0
    {
        let _ = writeln!(
            text,
            "Faults: guest={} breakpoints={} host={}",
            ov.faults.guest_faults, ov.faults.guest_breakpoints, ov.faults.host_fault_logs
        );
    }
    if !ov.warnings_by_kind.is_empty() {
        text.push_str("Warnings by kind:");
        for (k, v) in &ov.warnings_by_kind {
            let _ = write!(text, " {k}={v}");
        }
        text.push('\n');
    }
    if let Some(note) = &ov.note {
        let _ = writeln!(text, "Note: {note}");
    }

    let structured = serde_json::to_value(&ov).unwrap_or_else(|_| json!({}));
    CallToolResult::ok_structured(text, structured)
}

fn opt_mb_str(val: Option<f64>) -> String {
    val.map_or_else(|| "none".to_owned(), |v| format!("{v:.1}"))
}

fn push_top_frame(list: &mut Vec<LongestFrameItem>, item: LongestFrameItem, limit: usize) {
    list.push(item);
    list.sort_by(|a, b| b.ms.total_cmp(&a.ms).then_with(|| a.frame.cmp(&b.frame)));
    list.truncate(limit);
}

fn max_opt(slot: &mut Option<f64>, val: Option<f64>) {
    if let Some(v) = val
        && v.is_finite()
    {
        let r = round2(v);
        *slot = Some(slot.map_or(r, |cur| cur.max(r)));
    }
}

fn min_opt(slot: &mut Option<f64>, val: Option<f64>) {
    if let Some(v) = val
        && v.is_finite()
    {
        let r = round2(v);
        *slot = Some(slot.map_or(r, |cur| cur.min(r)));
    }
}

#[allow(clippy::too_many_arguments)]
fn update_peaks(
    peaks: &mut OverviewMemoryPeaks,
    commit_mb: Option<f64>,
    ram_mb: Option<f64>,
    avail_ram_mb: Option<f64>,
    commit_free_mb: Option<f64>,
    vram_mb: Option<f64>,
    vram_budget_mb: Option<f64>,
    gpu_alloc_mb: Option<f64>,
    unexplained_mb: Option<f64>,
) {
    max_opt(&mut peaks.peak_commit_mb, commit_mb);
    max_opt(&mut peaks.peak_ram_mb, ram_mb);
    min_opt(&mut peaks.min_avail_ram_mb, avail_ram_mb);
    min_opt(&mut peaks.min_commit_free_mb, commit_free_mb);
    max_opt(&mut peaks.peak_vram_mb, vram_mb);
    max_opt(&mut peaks.vram_budget_mb, vram_budget_mb);
    max_opt(&mut peaks.peak_gpu_allocated_mb, gpu_alloc_mb);
    max_opt(&mut peaks.peak_unexplained_mb, unexplained_mb);
}

fn merge_summary_memory_peaks(s: &RunSummary, peaks: &mut OverviewMemoryPeaks) {
    let b2mb = |b: u64| b as f64 / (1024.0 * 1024.0);
    if let Some(fts) = &s.frame_time_stats
        && let Some(commit) = fts.peak_host_commit_bytes
    {
        max_opt(&mut peaks.peak_commit_mb, Some(b2mb(commit)));
    }
    if let Some(ml) = &s.memory_ledger {
        for sample in [&ml.peak_private, &ml.final_sample] {
            max_opt(
                &mut peaks.peak_commit_mb,
                sample
                    .values
                    .get("peak_private_bytes")
                    .or_else(|| sample.values.get("private_bytes"))
                    .copied()
                    .map(b2mb),
            );
            max_opt(
                &mut peaks.peak_ram_mb,
                sample
                    .values
                    .get("peak_ws_bytes")
                    .or_else(|| sample.values.get("ws_bytes"))
                    .copied()
                    .map(b2mb),
            );
            min_opt(
                &mut peaks.min_avail_ram_mb,
                sample.values.get("sys_available_bytes").copied().map(b2mb),
            );
            min_opt(
                &mut peaks.min_commit_free_mb,
                sample
                    .values
                    .get("commit_available_bytes")
                    .copied()
                    .map(b2mb),
            );
            max_opt(
                &mut peaks.peak_vram_mb,
                sample.values.get("vram_bytes").copied().map(b2mb),
            );
            max_opt(
                &mut peaks.vram_budget_mb,
                sample.values.get("vram_budget_bytes").copied().map(b2mb),
            );
            max_opt(
                &mut peaks.peak_gpu_allocated_mb,
                sample.values.get("gpu_allocated_bytes").copied().map(b2mb),
            );
            if let Some(unexp) = sample.unexplained_bytes {
                max_opt(
                    &mut peaks.peak_unexplained_mb,
                    Some(unexp as f64 / (1024.0 * 1024.0)),
                );
            }
        }
    }
}

fn build_frames_section(
    summary: Option<&RunSummary>,
    last_frame: Option<u64>,
    log_slow_count: u64,
    longest: &[LongestFrameItem],
) -> OverviewFrames {
    let presented = summary.map_or(0, |s| {
        s.frames_presented
            .max(s.gpu_milestones.presented_frames)
            .max(s.frame_cost.as_ref().map_or(0, |fc| fc.frames))
    });
    let slow_frames = summary
        .and_then(|s| s.frame_cost.as_ref())
        .map_or(log_slow_count, |fc| fc.slow_frames.max(log_slow_count));
    let fts = summary.and_then(|s| s.frame_time_stats.as_ref());
    let worst_frame_ms = longest
        .first()
        .map(|f| f.ms)
        .or_else(|| fts.map(|t| round2(t.steady_state.max_ms.max(t.streaming.max_ms))));

    OverviewFrames {
        presented,
        slow_frames,
        last_frame,
        streaming_p50_ms: fts
            .filter(|t| t.streaming.count > 0)
            .map(|t| round2(t.streaming.p50_ms)),
        steady_p50_ms: fts
            .filter(|t| t.steady_state.count > 0)
            .map(|t| round2(t.steady_state.p50_ms)),
        steady_p95_ms: fts
            .filter(|t| t.steady_state.count > 0)
            .map(|t| round2(t.steady_state.p95_ms)),
        steady_p99_ms: fts
            .filter(|t| t.steady_state.count > 0)
            .map(|t| round2(t.steady_state.p99_ms)),
        steady_max_ms: fts
            .filter(|t| t.steady_state.count > 0)
            .map(|t| round2(t.steady_state.max_ms)),
        worst_frame_ms,
    }
}

fn build_pipeline_store(
    summary: Option<&RunSummary>,
    logs: &PipelineStoreLogCounters,
) -> OverviewPipelineStore {
    let pc = summary.and_then(|s| s.pipeline_cache.as_ref());
    let sc = summary.and_then(|s| s.shader_cache.as_ref());
    let fb = summary.and_then(|s| s.vk_pipeline_feedback.as_ref());
    let gm = summary.map(|s| &s.gpu_milestones);

    let vk_feedback_cache_hits = fb.map_or(0, |f| {
        f.feedback_cache_hit_graphics
            .saturating_add(f.feedback_cache_hit_mesh)
            .saturating_add(f.feedback_cache_hit_compute)
    });
    let vk_feedback_cache_misses = fb.map_or(0, |f| {
        f.feedback_cache_miss_graphics
            .saturating_add(f.feedback_cache_miss_mesh)
            .saturating_add(f.feedback_cache_miss_compute)
    });

    OverviewPipelineStore {
        pipeline_cache_status: pc
            .map(|p| p.status.clone())
            .filter(|s| !s.is_empty())
            .or_else(|| logs.pipeline_cache_status.clone()),
        pipeline_cache_supplied_bytes: pc
            .map(|p| p.supplied_bytes)
            .or(logs.pipeline_cache_supplied_bytes),
        pipeline_cache_driver_retained: pc.and_then(|p| p.driver_retained_data),
        pipeline_cache_checkpoints: pc
            .and_then(|p| p.checkpoints)
            .map_or(logs.pipeline_cache_checkpoints, |c| {
                c.saves.max(logs.pipeline_cache_checkpoints)
            }),
        shader_cache_status: sc
            .map(|c| c.load_outcome.clone())
            .filter(|s| !s.is_empty())
            .or_else(|| logs.shader_cache_status.clone()),
        shader_cache_loaded_compiled: sc
            .map_or(logs.shader_cache_loaded_compiled.unwrap_or(0), |c| {
                c.loaded_compiled
            }),
        shader_cache_hits: sc.map_or(logs.shader_cache_hits.unwrap_or(0), |c| c.hits),
        shader_cache_misses: sc.map_or(logs.shader_cache_misses.unwrap_or(0), |c| c.misses),
        shader_cache_negative_hits: sc.map_or(0, |c| c.negative_hits),
        shader_cache_budget_hits: sc.map_or(0, |c| c.budget_hits),
        shader_cache_checkpoints: logs.shader_cache_checkpoints,
        pso_created_graphics: gm.map_or(0, |g| g.pso_created_total_graphics),
        pso_created_mesh: gm.map_or(0, |g| g.pso_created_total_mesh),
        pso_created_compute: gm.map_or(0, |g| g.pso_created_total_compute),
        pso_materialized_graphics: gm.map_or(0, |g| g.pso_materialized_graphics),
        pso_materialized_mesh: gm.map_or(0, |g| g.pso_materialized_mesh),
        pso_materialized_compute: gm.map_or(0, |g| g.pso_materialized_compute),
        pso_demand_compiles: gm.map_or(0, |g| g.pso_demand_compile_count),
        pso_prewarm_completed: gm.map_or(0, |g| g.pso_prewarm_completed),
        usage_journal_loaded: gm.map_or(logs.pipeline_usage_entries.unwrap_or(0), |g| {
            g.usage_journal_loaded
        }),
        usage_journal_prewarmed_before_bind: gm
            .map_or(0, |g| g.usage_journal_prewarmed_before_bind),
        vk_feedback_cache_hits,
        vk_feedback_cache_misses,
    }
}

fn build_skips_section(summary: Option<&RunSummary>, skip_acc: SkipAccumulator) -> OverviewSkips {
    let mut by_reason: BTreeMap<String, u64> = BTreeMap::new();
    let mut row_total: u64 = 0;
    let mut explained_in_log: u64 = 0;
    let mut distinct_rows = 0usize;
    for row in skip_acc.rows() {
        distinct_rows += 1;
        row_total = row_total.saturating_add(row.recorded);
        if !row.reason.trim().is_empty() {
            explained_in_log = explained_in_log.saturating_add(row.recorded);
            *by_reason.entry(row.reason.clone()).or_insert(0) += row.recorded;
        }
    }
    let summary_milestone_skips = summary.map_or(0, RunSummary::total_summary_skips);
    let log_summary_total = skip_acc
        .summary_recorded
        .saturating_add(skip_acc.summary_unlisted);
    let total_recorded = row_total
        .max(log_summary_total)
        .max(summary_milestone_skips);
    let unexplained_in_log = total_recorded.saturating_sub(explained_in_log);
    OverviewSkips {
        total_recorded,
        explained_in_log,
        unexplained_in_log,
        distinct_rows,
        summary_milestone_skips,
        unavailable_psos_created: summary.map_or(0, |s| s.gpu_milestones.unavailable_psos_created),
        by_reason,
    }
}
