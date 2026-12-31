//! `frame_inspect` tool: inspect `<run>/frame_inspect/frame_inspect.json` and
//! linked target PNGs in `<run>/frame_inspect/` without overflowing responses.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::pictures::discover_png_paths;
use crate::protocol::{CallToolResult, ToolDefinition};
use crate::sandbox::{RunsRoot, SandboxError};

use super::{
    opt_bool, opt_str, opt_u64, opt_usize_clamped, read_only_annotations, req_str, round2,
    sandbox_tool_error,
};

const DEFAULT_LIMIT: usize = 50;
const MAX_LIMIT: usize = 200;
/// Maximum `frame_inspect.json` file size read into memory (64 MiB).
const MAX_JSON_BYTES: u64 = 64 * 1024 * 1024;
const FRAME_INSPECT_DIR: &str = "frame_inspect";
const FRAME_INSPECT_JSON: &str = "frame_inspect/frame_inspect.json";
const MAX_SUMMARY_PNG_NAMES: usize = 20;

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct RawFrameInspect {
    schema_version: Option<u32>,
    sample_timing: Option<String>,
    start_frame: Option<u64>,
    end_frame: Option<u64>,
    truncated: bool,
    bytes_used: u64,
    max_bytes: u64,
    png_targets_limit: usize,
    png_exports_written: usize,
    skip_counter_deltas: SkipCounterDeltas,
    skip_events: Vec<SkipEventItem>,
    passes: Vec<RawPassRecord>,
    graph: Vec<RawGraphNode>,
    targets: Vec<RawTargetReport>,
    pass_boundary_samples: Vec<Value>,
    descriptor_slot_samples: Vec<Value>,
    buffer_samples: Vec<Value>,
    rt_timestamps: Option<Value>,
    bvh_telemetry: Option<Value>,
    bvh_validation: Option<Value>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
struct SkipCounterDeltas {
    unavailable_pso_draws: u64,
    unavailable_pso_dispatches: u64,
    inline_va_draws: u64,
    inline_va_dispatches: u64,
    unbounded_psb_bitcast_draws: u64,
    unbounded_psb_bitcast_dispatches: u64,
    rt_stage_gated_dispatches: u64,
}

impl SkipCounterDeltas {
    fn total(&self) -> u64 {
        self.unavailable_pso_draws
            .saturating_add(self.unavailable_pso_dispatches)
            .saturating_add(self.inline_va_draws)
            .saturating_add(self.inline_va_dispatches)
            .saturating_add(self.unbounded_psb_bitcast_draws)
            .saturating_add(self.unbounded_psb_bitcast_dispatches)
            .saturating_add(self.rt_stage_gated_dispatches)
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
struct SkipUnclampedRootParam {
    param_index: u32,
    kind: String,
    bound_size_bytes: u64,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
struct SkipBoundRootBuffer {
    param_index: u32,
    kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    opaque_buffer_id: Option<u64>,
    span: u64,
    clamped: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    guest_extent_source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    guest_extent_remaining_bytes: Option<u64>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
struct SkipBoundTableBuffer {
    param_index: u32,
    slot_index: u32,
    size_bytes: u64,
    stride: u32,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
struct SkipEventItem {
    class: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pso_ordinal: Option<u64>,
    reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pso_hash: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rt_kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    enclosing_pass_ordinal: Option<u32>,
    submission_index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    preceding_pass_ordinal: Option<u32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    bound_uavs: Vec<u64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    unclamped_root_params: Vec<SkipUnclampedRootParam>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    bound_root_buffers: Vec<SkipBoundRootBuffer>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    bound_table_buffers: Vec<SkipBoundTableBuffer>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    mutating_root_params: Vec<u32>,
    mutating_unknown_root: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    dispatch_grid: Option<[u32; 3]>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
struct TargetRef {
    tex_id: u64,
    width: u32,
    height: u32,
    format: String,
    state: String,
    mip_level: u32,
    array_layer: u32,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
struct ViewportSummary {
    x: Option<f32>,
    y: Option<f32>,
    width: Option<f32>,
    height: Option<f32>,
    min_depth: Option<f32>,
    max_depth: Option<f32>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
struct ScissorSummary {
    x: i32,
    y: i32,
    width: u32,
    height: u32,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
struct PassPsoDrawSummary {
    #[serde(skip_serializing_if = "Option::is_none")]
    pso_ordinal: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pso_stage: Option<String>,
    draw_count: u32,
    indirect_count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    depth_test: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    depth_write: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    blend0_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    write_mask0: Option<u32>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct RawPassRecord {
    pass_ordinal: u32,
    kind: String,
    submission_index: u32,
    rtvs: Vec<TargetRef>,
    dsv: Option<TargetRef>,
    writes: Vec<u64>,
    reads: Vec<u64>,
    viewport: Option<ViewportSummary>,
    scissor: Option<ScissorSummary>,
    depth_test: Option<bool>,
    depth_write: Option<bool>,
    blend0_enabled: Option<bool>,
    write_mask0: Option<u32>,
    pso_ordinal: Option<u64>,
    pso_hash: Option<String>,
    pso_stage: Option<String>,
    draw_count: u32,
    indirect_count: u32,
    dispatch_count: u32,
    pso_draws: Vec<PassPsoDrawSummary>,
    pso_draws_truncated: bool,
    indirect_args: Vec<Value>,
}

impl RawPassRecord {
    fn references_tex(&self, tex_id: u64) -> bool {
        self.rtvs.iter().any(|r| r.tex_id == tex_id)
            || self.dsv.as_ref().is_some_and(|d| d.tex_id == tex_id)
            || self.writes.contains(&tex_id)
            || self.reads.contains(&tex_id)
    }

    fn references_pso(&self, pso: u64) -> bool {
        self.pso_ordinal == Some(pso) || self.pso_draws.iter().any(|d| d.pso_ordinal == Some(pso))
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
struct RawGraphNode {
    #[allow(dead_code)]
    tex_id: u64,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
struct DecodedStats {
    #[serde(skip_serializing_if = "Option::is_none")]
    kind: Option<String>,
    pixel_count: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    min: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    center_px: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    nonzero_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    nonzero_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    min_depth: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_depth: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    center_depth: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    non_clear_vs_0_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    non_clear_vs_1_pct: Option<f64>,
    #[serde(default)]
    nan_count: u64,
    #[serde(default)]
    inf_count: u64,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
struct PatchSample {
    name: String,
    offset: Vec<u32>,
    extent: Vec<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stats: Option<DecodedStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    skip_reason: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct RawTargetReport {
    tex_id: u64,
    role: String,
    width: u32,
    height: u32,
    sample_count: u32,
    format: String,
    tracked_state: String,
    skip_reason: Option<String>,
    patches: Vec<PatchSample>,
    depth_summary: Option<DecodedStats>,
    integer_summary: Option<DecodedStats>,
    png_file: Option<String>,
    png_skip_reason: Option<String>,
}

#[derive(Debug, Serialize)]
struct TargetViewItem {
    tex_id: u64,
    role: String,
    width: u32,
    height: u32,
    sample_count: u32,
    format: String,
    tracked_state: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    skip_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    png_file: Option<String>,
    png_exists: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    png_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    png_skip_reason: Option<String>,
    patch_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    nonzero_pct_max: Option<f64>,
    nan_count: u64,
    inf_count: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    depth_summary: Option<DecodedStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    integer_summary: Option<DecodedStats>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    patches: Vec<PatchSample>,
}

#[derive(Debug, Serialize)]
struct PassViewItem {
    pass_ordinal: u32,
    kind: String,
    submission_index: u32,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    rtvs: Vec<TargetRef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dsv: Option<TargetRef>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    writes: Vec<u64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    reads: Vec<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    viewport: Option<ViewportSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scissor: Option<ScissorSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    depth_test: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    depth_write: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    blend0_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    write_mask0: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pso_ordinal: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pso_hash: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pso_stage: Option<String>,
    draw_count: u32,
    indirect_count: u32,
    dispatch_count: u32,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pso_draws: Vec<PassPsoDrawSummary>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pso_draws_truncated: bool,
    #[serde(skip_serializing_if = "is_zero_usize")]
    indirect_args_count: usize,
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViewKind {
    Summary,
    Targets,
    Passes,
    Skips,
}

impl ViewKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Summary => "summary",
            Self::Targets => "targets",
            Self::Passes => "passes",
            Self::Skips => "skips",
        }
    }
}

/// MCP tool definition for `frame_inspect`.
#[must_use]
pub fn definition() -> ToolDefinition {
    ToolDefinition {
        name: "frame_inspect",
        title: "Frame Inspect",
        description: "Inspect a run's frame_inspect/frame_inspect.json capture and linked PNGs under frame_inspect/. Supports bounded views: summary (default), targets, passes, and skips with optional filters and pagination (default limit 50, max 200).",
        input_schema: json!({
            "type": "object",
            "properties": {
                "run": {
                    "type": "string",
                    "description": "Run folder name inside the runs directory."
                },
                "view": {
                    "type": "string",
                    "enum": ["summary", "targets", "passes", "skips"],
                    "default": "summary",
                    "description": "Which slice of frame_inspect.json to return (default 'summary')."
                },
                "tex_id": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional texture ID filter for targets and passes referencing that target."
                },
                "format": {
                    "type": "string",
                    "description": "Optional case-insensitive substring filter on target format (targets view)."
                },
                "kind": {
                    "type": "string",
                    "description": "Optional case-insensitive substring filter on pass kind (passes view, e.g. graphics, compute, copy)."
                },
                "pso": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional PSO ordinal filter for passes and skips referencing that PSO."
                },
                "only_with_png": {
                    "type": "boolean",
                    "default": false,
                    "description": "When true in targets view, return only targets with a matching PNG file on disk."
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 0,
                    "description": "Pagination start offset for targets/passes/skips views (default 0)."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_LIMIT,
                    "default": DEFAULT_LIMIT,
                    "description": "Maximum entries to return for targets/passes/skips views (default 50, max 200)."
                }
            },
            "required": ["run"],
            "additionalProperties": false
        }),
        output_schema: json!({
            "type": "object",
            "properties": {
                "run": { "type": "string" },
                "view": { "type": "string", "enum": ["summary", "targets", "passes", "skips"] },
                "start_frame": { "type": "integer" },
                "end_frame": { "type": "integer" },
                "total": { "type": "integer" },
                "offset": { "type": "integer" },
                "limit": { "type": "integer" },
                "returned": { "type": "integer" },
                "truncated": { "type": "boolean" },
                "note": { "type": "string" },
                "targets": { "type": "array" },
                "passes": { "type": "array" },
                "skips": { "type": "array" },
                "skip_counter_deltas": { "type": "object" }
            },
            "required": ["run", "view"]
        }),
        annotations: read_only_annotations("Frame Inspect"),
    }
}

/// Execute the `frame_inspect` tool.
#[must_use]
pub fn call(root: &RunsRoot, args: &Map<String, Value>) -> CallToolResult {
    let run = match req_str(args, "run") {
        Ok(r) => r,
        Err(err) => return err,
    };
    let view = match opt_str(args, "view") {
        Ok(None) | Ok(Some("summary")) => ViewKind::Summary,
        Ok(Some("targets")) => ViewKind::Targets,
        Ok(Some("passes")) => ViewKind::Passes,
        Ok(Some("skips")) => ViewKind::Skips,
        Ok(Some(other)) => {
            return CallToolResult::tool_error(format!(
                "invalid view '{other}' (expected 'summary', 'targets', 'passes', or 'skips')"
            ));
        }
        Err(err) => return err,
    };
    let tex_id = match opt_u64(args, "tex_id") {
        Ok(v) => v,
        Err(err) => return err,
    };
    let format_filter = match opt_str(args, "format") {
        Ok(v) => v.map(str::to_ascii_lowercase),
        Err(err) => return err,
    };
    let kind_filter = match opt_str(args, "kind") {
        Ok(v) => v.map(str::to_ascii_lowercase),
        Err(err) => return err,
    };
    let pso_filter = match opt_u64(args, "pso") {
        Ok(v) => v,
        Err(err) => return err,
    };
    let only_with_png = match opt_bool(args, "only_with_png", false) {
        Ok(v) => v,
        Err(err) => return err,
    };
    let offset = match opt_u64(args, "offset") {
        Ok(v) => v.map_or(0usize, |n| usize::try_from(n).unwrap_or(usize::MAX)),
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
    let json_path = match root.resolve_file_in_run(&run_dir, FRAME_INSPECT_JSON) {
        Ok(p) => p,
        Err(SandboxError::NotFound) => {
            return CallToolResult::tool_error(format!(
                "frame_inspect capture not found for run '{run}' (missing {FRAME_INSPECT_JSON})"
            ));
        }
        Err(err) => return sandbox_tool_error(err),
    };

    let report = match read_and_parse_report(&json_path) {
        Ok(r) => r,
        Err(err) => return CallToolResult::tool_error(err),
    };

    let disk_pngs = discover_frame_inspect_pngs(root, &run_dir);
    let targets = build_target_items(&report.targets, &disk_pngs);

    match view {
        ViewKind::Summary => render_summary(run, &report, &targets, &disk_pngs),
        ViewKind::Targets => render_targets(
            run,
            &report,
            targets,
            tex_id,
            format_filter.as_deref(),
            only_with_png,
            offset,
            limit,
        ),
        ViewKind::Passes => render_passes(
            run,
            &report,
            tex_id,
            kind_filter.as_deref(),
            pso_filter,
            offset,
            limit,
        ),
        ViewKind::Skips => render_skips(run, &report, pso_filter, offset, limit),
    }
}

fn read_and_parse_report(path: &Path) -> Result<RawFrameInspect, String> {
    let file = File::open(path).map_err(|_| "failed to open frame_inspect.json".to_owned())?;
    let mut buf = Vec::new();
    file.take(MAX_JSON_BYTES.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|_| "failed to read frame_inspect.json".to_owned())?;
    if buf.is_empty() {
        return Err("frame_inspect.json is empty".to_owned());
    }
    if (buf.len() as u64) > MAX_JSON_BYTES {
        return Err("frame_inspect.json exceeds 64 MiB safety limit".to_owned());
    }
    serde_json::from_slice::<RawFrameInspect>(&buf)
        .map_err(|e| format!("invalid frame_inspect.json: {e}"))
}

fn discover_frame_inspect_pngs(root: &RunsRoot, run_dir: &Path) -> BTreeSet<String> {
    let Ok(fi_dir) = fs::canonicalize(run_dir.join(FRAME_INSPECT_DIR)) else {
        return BTreeSet::new();
    };
    if !fi_dir.is_dir() || !fi_dir.starts_with(root.root_path()) || !fi_dir.starts_with(run_dir) {
        return BTreeSet::new();
    }
    discover_png_paths(root, &fi_dir)
        .into_iter()
        .map(|(rel, _)| rel)
        .collect()
}

fn target_stats_rollup(t: &RawTargetReport) -> (Option<f64>, u64, u64) {
    let mut nonzero_max: Option<f64> = None;
    let mut nan_count = 0u64;
    let mut inf_count = 0u64;
    for patch in &t.patches {
        if let Some(stats) = &patch.stats {
            nan_count = nan_count.saturating_add(stats.nan_count);
            inf_count = inf_count.saturating_add(stats.inf_count);
            if let Some(nz) = stats.nonzero_pct
                && nz.is_finite()
            {
                nonzero_max = Some(nonzero_max.map_or(nz, |cur| cur.max(nz)));
            }
        }
    }
    if let Some(depth) = &t.depth_summary {
        nan_count = nan_count.saturating_add(depth.nan_count);
        inf_count = inf_count.saturating_add(depth.inf_count);
    }
    if let Some(int_sum) = &t.integer_summary
        && let Some(nz) = int_sum.nonzero_pct
        && nz.is_finite()
    {
        nonzero_max = Some(nonzero_max.map_or(nz, |cur| cur.max(nz)));
    }
    (nonzero_max.map(round2), nan_count, inf_count)
}

fn find_matching_disk_png(disk_pngs: &BTreeSet<String>, tex_id: u64) -> Option<String> {
    let mid_needle = format!("_tex{tex_id}_");
    let end_needle = format!("_tex{tex_id}.png");
    disk_pngs
        .iter()
        .find(|name| name.contains(&mid_needle) || name.ends_with(&end_needle))
        .cloned()
}

fn is_safe_png_file_name(name: &str) -> bool {
    !name.trim().is_empty()
        && name != "."
        && name != ".."
        && !name
            .chars()
            .any(|c| c == '/' || c == '\\' || c == ':' || c.is_control())
}

fn build_target_items(
    raw_targets: &[RawTargetReport],
    disk_pngs: &BTreeSet<String>,
) -> Vec<TargetViewItem> {
    raw_targets
        .iter()
        .map(|t| {
            let (png_file, png_exists) = match t.png_file.as_deref() {
                Some(name) if disk_pngs.contains(name) => (Some(name.to_owned()), true),
                Some(name) if is_safe_png_file_name(name) => (Some(name.to_owned()), false),
                Some(_) => (None, false),
                None => match find_matching_disk_png(disk_pngs, t.tex_id) {
                    Some(name) => (Some(name), true),
                    None => (None, false),
                },
            };
            let png_path = png_exists
                .then(|| {
                    png_file
                        .as_ref()
                        .map(|f| format!("{FRAME_INSPECT_DIR}/{f}"))
                })
                .flatten();
            let (nonzero_pct_max, nan_count, inf_count) = target_stats_rollup(t);
            TargetViewItem {
                tex_id: t.tex_id,
                role: t.role.clone(),
                width: t.width,
                height: t.height,
                sample_count: t.sample_count,
                format: t.format.clone(),
                tracked_state: t.tracked_state.clone(),
                skip_reason: t.skip_reason.clone(),
                png_file,
                png_exists,
                png_path,
                png_skip_reason: t.png_skip_reason.clone(),
                patch_count: t.patches.len(),
                nonzero_pct_max,
                nan_count,
                inf_count,
                depth_summary: t.depth_summary.clone(),
                integer_summary: t.integer_summary.clone(),
                patches: t.patches.clone(),
            }
        })
        .collect()
}

fn render_summary(
    run: &str,
    report: &RawFrameInspect,
    targets: &[TargetViewItem],
    disk_pngs: &BTreeSet<String>,
) -> CallToolResult {
    let mut passes_by_kind: BTreeMap<String, usize> = BTreeMap::new();
    for p in &report.passes {
        let key = if p.kind.is_empty() {
            "unknown".to_owned()
        } else {
            p.kind.clone()
        };
        *passes_by_kind.entry(key).or_insert(0) += 1;
    }

    let mut targets_by_role: BTreeMap<String, usize> = BTreeMap::new();
    let mut targets_with_png_file = 0usize;
    let mut targets_with_png_on_disk = 0usize;
    let mut targets_with_nan = 0usize;
    let mut targets_with_inf = 0usize;
    for t in targets {
        let role = if t.role.is_empty() {
            "unknown".to_owned()
        } else {
            t.role.clone()
        };
        *targets_by_role.entry(role).or_insert(0) += 1;
        if t.png_file.is_some() {
            targets_with_png_file += 1;
        }
        if t.png_exists {
            targets_with_png_on_disk += 1;
        }
        if t.nan_count > 0 {
            targets_with_nan += 1;
        }
        if t.inf_count > 0 {
            targets_with_inf += 1;
        }
    }

    let mut skips_by_reason: BTreeMap<String, usize> = BTreeMap::new();
    for s in &report.skip_events {
        let reason = if s.reason.is_empty() {
            "unknown".to_owned()
        } else {
            s.reason.clone()
        };
        *skips_by_reason.entry(reason).or_insert(0) += 1;
    }

    let png_files_sample: Vec<String> = disk_pngs
        .iter()
        .take(MAX_SUMMARY_PNG_NAMES)
        .cloned()
        .collect();
    let png_sample_truncated = disk_pngs.len() > png_files_sample.len();

    let mut text = format!(
        "Frame inspect for {run} (frames {}..={}, schema_version={}, truncated={})\n",
        report
            .start_frame
            .map_or_else(|| "?".to_owned(), |f| f.to_string()),
        report
            .end_frame
            .map_or_else(|| "?".to_owned(), |f| f.to_string()),
        report
            .schema_version
            .map_or_else(|| "?".to_owned(), |v| v.to_string()),
        report.truncated,
    );
    let _ = writeln!(
        text,
        "Passes: {} | Graph nodes: {} | Targets: {} (with_png_on_disk={}, png_files_on_disk={}, nan_targets={}, inf_targets={})",
        report.passes.len(),
        report.graph.len(),
        targets.len(),
        targets_with_png_on_disk,
        disk_pngs.len(),
        targets_with_nan,
        targets_with_inf,
    );
    if !passes_by_kind.is_empty() {
        text.push_str("Passes by kind:");
        for (k, v) in &passes_by_kind {
            let _ = write!(text, " {k}={v}");
        }
        text.push('\n');
    }
    if !targets_by_role.is_empty() {
        text.push_str("Targets by role:");
        for (k, v) in &targets_by_role {
            let _ = write!(text, " {k}={v}");
        }
        text.push('\n');
    }
    let _ = writeln!(
        text,
        "Skips: delta_total={} events={} (unavail_pso_draws={} unavail_pso_dispatches={} inline_va_draws={} inline_va_dispatches={} unbounded_psb_draws={} unbounded_psb_dispatches={} rt_stage_gated={})",
        report.skip_counter_deltas.total(),
        report.skip_events.len(),
        report.skip_counter_deltas.unavailable_pso_draws,
        report.skip_counter_deltas.unavailable_pso_dispatches,
        report.skip_counter_deltas.inline_va_draws,
        report.skip_counter_deltas.inline_va_dispatches,
        report.skip_counter_deltas.unbounded_psb_bitcast_draws,
        report.skip_counter_deltas.unbounded_psb_bitcast_dispatches,
        report.skip_counter_deltas.rt_stage_gated_dispatches,
    );
    let _ = writeln!(
        text,
        "Extra samples: pass_boundary={} descriptor_slot={} buffer={} | rt_timestamps={} bvh_telemetry={} bvh_validation={}",
        report.pass_boundary_samples.len(),
        report.descriptor_slot_samples.len(),
        report.buffer_samples.len(),
        report.rt_timestamps.is_some(),
        report.bvh_telemetry.is_some(),
        report.bvh_validation.is_some(),
    );

    let mut structured = json!({
        "run": run,
        "view": ViewKind::Summary.as_str(),
        "schema_version": report.schema_version,
        "sample_timing": report.sample_timing,
        "start_frame": report.start_frame,
        "end_frame": report.end_frame,
        "truncated": report.truncated,
        "bytes_used": report.bytes_used,
        "max_bytes": report.max_bytes,
        "png_targets_limit": report.png_targets_limit,
        "png_exports_written": report.png_exports_written,
        "png_files_on_disk": disk_pngs.len(),
        "png_files_sample": png_files_sample,
        "pass_count": report.passes.len(),
        "passes_by_kind": passes_by_kind,
        "graph_node_count": report.graph.len(),
        "target_count": targets.len(),
        "targets_with_png": targets_with_png_file,
        "targets_with_png_on_disk": targets_with_png_on_disk,
        "targets_with_nan": targets_with_nan,
        "targets_with_inf": targets_with_inf,
        "targets_by_role": targets_by_role,
        "skip_counter_deltas": report.skip_counter_deltas,
        "skip_event_count": report.skip_events.len(),
        "skips_by_reason": skips_by_reason,
        "pass_boundary_sample_count": report.pass_boundary_samples.len(),
        "descriptor_slot_sample_count": report.descriptor_slot_samples.len(),
        "buffer_sample_count": report.buffer_samples.len(),
        "has_rt_timestamps": report.rt_timestamps.is_some(),
        "has_bvh_telemetry": report.bvh_telemetry.is_some(),
        "has_bvh_validation": report.bvh_validation.is_some(),
    });
    if png_sample_truncated && let Some(obj) = structured.as_object_mut() {
        obj.insert(
            "note".to_owned(),
            Value::String(format!(
                "png_files_sample truncated: showing {} of {} PNG file(s)",
                png_files_sample.len(),
                disk_pngs.len()
            )),
        );
    }

    CallToolResult::ok_structured(text, structured)
}

#[allow(clippy::too_many_arguments)]
fn render_targets(
    run: &str,
    report: &RawFrameInspect,
    targets: Vec<TargetViewItem>,
    tex_id: Option<u64>,
    format_filter: Option<&str>,
    only_with_png: bool,
    offset: usize,
    limit: usize,
) -> CallToolResult {
    let filtered: Vec<TargetViewItem> = targets
        .into_iter()
        .filter(|t| tex_id.is_none_or(|want| t.tex_id == want))
        .filter(|t| format_filter.is_none_or(|want| t.format.to_ascii_lowercase().contains(want)))
        .filter(|t| !only_with_png || t.png_exists)
        .collect();

    let total = filtered.len();
    let page: Vec<TargetViewItem> = filtered.into_iter().skip(offset).take(limit).collect();
    let returned = page.len();
    let truncated = offset.saturating_add(returned) < total;
    let note = page_note("target", offset, returned, total, truncated);

    let mut text = format!(
        "Frame inspect targets for {run}: {returned} of {total} (offset={offset}, limit={limit})\n"
    );
    for t in &page {
        let png_tag = match (&t.png_path, t.png_exists, &t.png_file) {
            (Some(p), true, _) => format!("png={p}"),
            (_, false, Some(f)) => format!("png_missing={f}"),
            _ => t
                .png_skip_reason
                .as_deref()
                .map_or_else(|| "png=none".to_owned(), |r| format!("png_skip={r}")),
        };
        let nz_tag = t
            .nonzero_pct_max
            .map_or_else(|| "none".to_owned(), |v| format!("{v:.2}%"));
        let _ = writeln!(
            text,
            "- tex={} role={} {}x{} fmt={} state={} nonzero_max={} nan={} inf={} {png_tag}",
            t.tex_id,
            t.role,
            t.width,
            t.height,
            t.format,
            t.tracked_state,
            nz_tag,
            t.nan_count,
            t.inf_count,
        );
    }
    if let Some(n) = &note {
        let _ = writeln!(text, "Note: {n}");
    }

    let mut structured = json!({
        "run": run,
        "view": ViewKind::Targets.as_str(),
        "start_frame": report.start_frame,
        "end_frame": report.end_frame,
        "total": total,
        "offset": offset,
        "limit": limit,
        "returned": returned,
        "truncated": truncated,
        "targets": page,
    });
    if let Some(n) = note
        && let Some(obj) = structured.as_object_mut()
    {
        obj.insert("note".to_owned(), Value::String(n));
    }

    CallToolResult::ok_structured(text, structured)
}

fn render_passes(
    run: &str,
    report: &RawFrameInspect,
    tex_id: Option<u64>,
    kind_filter: Option<&str>,
    pso_filter: Option<u64>,
    offset: usize,
    limit: usize,
) -> CallToolResult {
    let filtered: Vec<PassViewItem> = report
        .passes
        .iter()
        .filter(|p| tex_id.is_none_or(|want| p.references_tex(want)))
        .filter(|p| kind_filter.is_none_or(|want| p.kind.to_ascii_lowercase().contains(want)))
        .filter(|p| pso_filter.is_none_or(|want| p.references_pso(want)))
        .map(|p| PassViewItem {
            pass_ordinal: p.pass_ordinal,
            kind: p.kind.clone(),
            submission_index: p.submission_index,
            rtvs: p.rtvs.clone(),
            dsv: p.dsv.clone(),
            writes: p.writes.clone(),
            reads: p.reads.clone(),
            viewport: p.viewport.clone(),
            scissor: p.scissor.clone(),
            depth_test: p.depth_test,
            depth_write: p.depth_write,
            blend0_enabled: p.blend0_enabled,
            write_mask0: p.write_mask0,
            pso_ordinal: p.pso_ordinal,
            pso_hash: p.pso_hash.clone(),
            pso_stage: p.pso_stage.clone(),
            draw_count: p.draw_count,
            indirect_count: p.indirect_count,
            dispatch_count: p.dispatch_count,
            pso_draws: p.pso_draws.clone(),
            pso_draws_truncated: p.pso_draws_truncated,
            indirect_args_count: p.indirect_args.len(),
        })
        .collect();

    let total = filtered.len();
    let page: Vec<PassViewItem> = filtered.into_iter().skip(offset).take(limit).collect();
    let returned = page.len();
    let truncated = offset.saturating_add(returned) < total;
    let note = page_note("pass", offset, returned, total, truncated);

    let mut text = format!(
        "Frame inspect passes for {run}: {returned} of {total} (offset={offset}, limit={limit})\n"
    );
    for p in &page {
        let pso = p
            .pso_ordinal
            .map_or_else(|| "none".to_owned(), |id| id.to_string());
        let _ = writeln!(
            text,
            "- pass={} kind={} sub={} pso={pso} draws={} indirect={} dispatches={} rtvs={} writes={} reads={}",
            p.pass_ordinal,
            p.kind,
            p.submission_index,
            p.draw_count,
            p.indirect_count,
            p.dispatch_count,
            p.rtvs.len(),
            p.writes.len(),
            p.reads.len(),
        );
    }
    if let Some(n) = &note {
        let _ = writeln!(text, "Note: {n}");
    }

    let mut structured = json!({
        "run": run,
        "view": ViewKind::Passes.as_str(),
        "start_frame": report.start_frame,
        "end_frame": report.end_frame,
        "total": total,
        "offset": offset,
        "limit": limit,
        "returned": returned,
        "truncated": truncated,
        "passes": page,
    });
    if let Some(n) = note
        && let Some(obj) = structured.as_object_mut()
    {
        obj.insert("note".to_owned(), Value::String(n));
    }

    CallToolResult::ok_structured(text, structured)
}

fn render_skips(
    run: &str,
    report: &RawFrameInspect,
    pso_filter: Option<u64>,
    offset: usize,
    limit: usize,
) -> CallToolResult {
    let filtered: Vec<&SkipEventItem> = report
        .skip_events
        .iter()
        .filter(|s| pso_filter.is_none_or(|want| s.pso_ordinal == Some(want)))
        .collect();

    let total = filtered.len();
    let page: Vec<&SkipEventItem> = filtered.into_iter().skip(offset).take(limit).collect();
    let returned = page.len();
    let truncated = offset.saturating_add(returned) < total;
    let note = page_note("skip event", offset, returned, total, truncated);

    let mut text = format!(
        "Frame inspect skips for {run}: {returned} of {total} event(s) (delta_total={}, offset={offset}, limit={limit})\n",
        report.skip_counter_deltas.total(),
    );
    for s in &page {
        let pso = s
            .pso_ordinal
            .map_or_else(|| "none".to_owned(), |id| id.to_string());
        let pass = s
            .enclosing_pass_ordinal
            .map_or_else(|| "none".to_owned(), |ord| ord.to_string());
        let _ = writeln!(
            text,
            "- class={} reason={} pso={pso} pass={pass} sub={}",
            s.class, s.reason, s.submission_index,
        );
    }
    if let Some(n) = &note {
        let _ = writeln!(text, "Note: {n}");
    }

    let mut structured = json!({
        "run": run,
        "view": ViewKind::Skips.as_str(),
        "start_frame": report.start_frame,
        "end_frame": report.end_frame,
        "skip_counter_deltas": report.skip_counter_deltas,
        "total": total,
        "offset": offset,
        "limit": limit,
        "returned": returned,
        "truncated": truncated,
        "skips": page,
    });
    if let Some(n) = note
        && let Some(obj) = structured.as_object_mut()
    {
        obj.insert("note".to_owned(), Value::String(n));
    }

    CallToolResult::ok_structured(text, structured)
}

fn page_note(
    noun: &str,
    offset: usize,
    returned: usize,
    total: usize,
    truncated: bool,
) -> Option<String> {
    if truncated {
        Some(format!(
            "list truncated: showing {returned} of {total} {noun}(s) from offset {offset} (use offset/limit up to {MAX_LIMIT})"
        ))
    } else if total > 0 && returned == 0 && offset >= total {
        Some(format!(
            "offset {offset} is past the end of {total} {noun}(s)"
        ))
    } else {
        None
    }
}
