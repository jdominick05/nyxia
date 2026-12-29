//! Frame timeline representation, explicit replay-op producer/consumer graph v1 builder,
//! and hand-emitted RFC 8259 JSON serializer (zero external dependencies).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use gantry_host_api::resource::{Format, ResourceState};

use super::decode::{ColorStats, DecodedStats, DepthStats, IntegerStats, format_token};
use super::indirect::IndirectArgCaptureReport;

/// Global skip-counter deltas across the captured single-frame window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SkipCounterDeltas {
    pub(crate) unavailable_pso_draws: u64,
    pub(crate) unavailable_pso_dispatches: u64,
    pub(crate) inline_va_draws: u64,
    pub(crate) inline_va_dispatches: u64,
    pub(crate) unbounded_psb_bitcast_draws: u64,
    pub(crate) unbounded_psb_bitcast_dispatches: u64,
    pub(crate) rt_stage_gated_dispatches: u64,
}

/// Inspector-local per-draw/dispatch skip event recorded while `Capturing`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CapturedSkipEvent {
    pub(crate) class: &'static str,
    pub(crate) pso_ordinal: Option<u64>,
    pub(crate) reason: &'static str,
    /// Optional 16-char lowercase hex prefix of the compute PSO's BLAKE3 digest (populated for
    /// RT stage-gated skips).
    pub(crate) pso_hash: Option<String>,
    /// Optional RT pass classification (`"rt_va_builder"` or `"rt_bvh_traversal"`) for RT
    /// stage-gated skips.
    pub(crate) rt_kind: Option<&'static str>,
    pub(crate) enclosing_pass_ordinal: Option<u32>,
    /// Zero-based index of the submitted command list within the captured frame window.
    pub(crate) submission_index: u32,
    /// Ordinal of the last timeline pass emitted before the skipped workload, if any.
    pub(crate) preceding_pass_ordinal: Option<u32>,
    /// Opaque texture IDs of UAV texture views bound at the skipped compute dispatch
    /// (descriptor tables only; capped at [`MAX_SKIP_BOUND_UAVS`]).
    pub(crate) bound_uavs: Vec<u64>,
    /// Root parameters currently marked unclamped UMA on PSB-bitcast skips (sorted by
    /// `param_index`, capped at [`MAX_SKIP_UNCLAMPED_ROOT_PARAMS`]).
    pub(crate) unclamped_root_params: Vec<SkipUnclampedRootParam>,
    /// Bound root descriptor buffer provenance on PSB-bitcast skips (sorted by `param_index`,
    /// capped at [`MAX_SKIP_BOUND_ROOT_BUFFERS`]; opaque buffer IDs only, never raw addresses).
    pub(crate) bound_root_buffers: Vec<SkipBoundRootBuffer>,
    /// Capped summary of table-bound `Descriptor::Buffer` entries on PSB-bitcast skips (no raw
    /// address and no `clamped` claim, since the gate tracks root descriptors only).
    pub(crate) bound_table_buffers: Vec<SkipBoundTableBuffer>,
    /// Sorted guest root descriptor parameter indices (`0..64`) proven able to reach a mutating
    /// PSB sink on PSB-bitcast skips (capped at [`MAX_SKIP_MUTATING_ROOT_PARAMS`]; sets
    /// `mutating_unknown_root = true` on truncation).
    pub(crate) mutating_root_params: Vec<u32>,
    /// `true` when any mutating PSB sink may derive from an unknown/untracked/table/heap/1-hop/
    /// VA-helper/`>= 64`/non-converged/truncated root, or when metadata is absent.
    pub(crate) mutating_unknown_root: bool,
    /// Direct `Dispatch` grid dimensions `[gx, gy, gz]`, or `None` for indirect/graphics skips.
    pub(crate) dispatch_grid: Option<[u32; 3]>,
}

/// Diagnostic summary of one unclamped UMA root descriptor parameter on a skip event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SkipUnclampedRootParam {
    pub(crate) param_index: u32,
    pub(crate) kind: &'static str,
    pub(crate) bound_size_bytes: u64,
}

/// Diagnostic summary of one bound root descriptor buffer on a skip event.
///
/// Uses `opaque_buffer_id` (never raw guest or host virtual addresses).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SkipBoundRootBuffer {
    pub(crate) param_index: u32,
    pub(crate) kind: &'static str,
    /// Opaque host `BufferId` token, or `None` when unresolvable at bind time.
    pub(crate) opaque_buffer_id: Option<u64>,
    pub(crate) size_bytes: u64,
    pub(crate) clamped: bool,
    /// Optional bind-time guest extent source (`"placed" | "sparse_alias" | "virtual_region" |
    /// "virtual_alloc" | "unknown"`).
    pub(crate) guest_extent_source: Option<&'static str>,
    /// Optional remaining bytes from the bound address within `guest_extent_source` (never a raw
    /// virtual address).
    pub(crate) guest_extent_remaining_bytes: Option<u64>,
}

/// Diagnostic summary of one table-bound `Descriptor::Buffer` entry on a skip event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SkipBoundTableBuffer {
    pub(crate) param_index: u32,
    pub(crate) slot_index: u32,
    pub(crate) size_bytes: u64,
    pub(crate) stride: u32,
}

/// Maximum UAV texture IDs recorded per skip event.
pub(crate) const MAX_SKIP_BOUND_UAVS: usize = 16;

/// Maximum unclamped root parameters recorded per skip event.
pub(crate) const MAX_SKIP_UNCLAMPED_ROOT_PARAMS: usize = 16;

/// Maximum bound root descriptor buffers recorded per skip event.
pub(crate) const MAX_SKIP_BOUND_ROOT_BUFFERS: usize = 16;

/// Maximum table-bound buffer descriptors recorded per skip event.
pub(crate) const MAX_SKIP_BOUND_TABLE_BUFFERS: usize = 16;

/// Maximum mutating root descriptor parameter indices recorded per skip event.
pub(crate) const MAX_SKIP_MUTATING_ROOT_PARAMS: usize = 16;

/// Summary of one texture attachment or target reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TargetRef {
    pub(crate) tex_id: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: Format,
    pub(crate) state: ResourceState,
    pub(crate) mip_level: u32,
    pub(crate) array_layer: u32,
}

/// Viewport summary recorded for a pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ViewportSummary {
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) width: f32,
    pub(crate) height: f32,
    pub(crate) min_depth: f32,
    pub(crate) max_depth: f32,
}

/// Scissor rectangle summary recorded for a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScissorSummary {
    pub(crate) x: i32,
    pub(crate) y: i32,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

/// Maximum distinct per-PSO draw summaries retained on one graphics pass before
/// [`PassRecord::pso_draws_truncated`] is set.
pub(crate) const MAX_PASS_PSO_DRAWS: usize = 64;

/// Draw/indirect counts attributed to one distinct fixed-function PSO summary within a pass.
///
/// Entries are keyed by the full `(pso_ordinal, pso_stage, depth_test, depth_write,
/// blend0_enabled, write_mask0)` tuple so unregistered PSOs (`pso_ordinal == None`) never
/// collapse distinct fixed-function states into one entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PassPsoDrawSummary {
    pub(crate) pso_ordinal: Option<u64>,
    pub(crate) pso_stage: Option<&'static str>,
    pub(crate) draw_count: u32,
    pub(crate) indirect_count: u32,
    pub(crate) depth_test: Option<bool>,
    pub(crate) depth_write: Option<bool>,
    pub(crate) blend0_enabled: Option<bool>,
    pub(crate) write_mask0: Option<u8>,
}

impl PassPsoDrawSummary {
    /// Whether `other` describes the same fixed-function summary tuple (counts ignored).
    pub(crate) fn same_key(&self, other: &Self) -> bool {
        self.pso_ordinal == other.pso_ordinal
            && self.pso_stage == other.pso_stage
            && self.depth_test == other.depth_test
            && self.depth_write == other.depth_write
            && self.blend0_enabled == other.blend0_enabled
            && self.write_mask0 == other.write_mask0
    }
}

/// Captured metadata for one timeline pass/action.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PassRecord {
    pub(crate) pass_ordinal: u32,
    pub(crate) kind: &'static str,
    pub(crate) submission_index: u32,
    pub(crate) rtvs: Vec<TargetRef>,
    pub(crate) dsv: Option<TargetRef>,
    pub(crate) writes: Vec<u64>,
    pub(crate) reads: Vec<u64>,
    pub(crate) viewport: Option<ViewportSummary>,
    pub(crate) scissor: Option<ScissorSummary>,
    pub(crate) depth_test: Option<bool>,
    pub(crate) depth_write: Option<bool>,
    pub(crate) blend0_enabled: Option<bool>,
    pub(crate) write_mask0: Option<u8>,
    pub(crate) pso_ordinal: Option<u64>,
    /// Optional 16-char lowercase hex prefix of the compute PSO's canonical shader digest
    /// (omitted from JSON when absent, matching `rt_timestamps.top_psos[].pso_hash`).
    pub(crate) pso_hash: Option<String>,
    pub(crate) pso_stage: Option<&'static str>,
    pub(crate) draw_count: u32,
    pub(crate) indirect_count: u32,
    pub(crate) dispatch_count: u32,
    /// Per-PSO breakdown of this pass's draws (graphics passes only; `[]` otherwise). The
    /// top-level scalar PSO fields above keep last-bound-PSO semantics.
    pub(crate) pso_draws: Vec<PassPsoDrawSummary>,
    /// `true` when more than [`MAX_PASS_PSO_DRAWS`] distinct PSO summaries were bound.
    pub(crate) pso_draws_truncated: bool,
    /// Opt-in indirect draw argument tuple captures for watched PSOs/passes (`[]` otherwise).
    pub(crate) indirect_args: Vec<IndirectArgCaptureReport>,
}

/// Producer/consumer edges for one `TextureId` touched during the frame (v1: explicit replay ops).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TextureGraphNode {
    pub(crate) tex_id: u64,
    pub(crate) producers: Vec<u32>,
    pub(crate) consumers: Vec<u32>,
}

/// Build the explicit replay-op producer/consumer graph v1 from harvested timeline passes.
///
/// For each `TextureId` touched by any pass:
/// - `producers` lists pass ordinals writing via RTV, DSV, Clear, or CopyDest (deduplicated, sorted).
/// - `consumers` lists pass ordinals reading via CopySource or Present (deduplicated, sorted).
#[must_use]
pub(crate) fn build_producer_consumer_graph(passes: &[PassRecord]) -> Vec<TextureGraphNode> {
    let mut nodes: BTreeMap<u64, TextureGraphNode> = BTreeMap::new();
    for pass in passes {
        for &tex_id in &pass.writes {
            let entry = nodes.entry(tex_id).or_insert_with(|| TextureGraphNode {
                tex_id,
                producers: Vec::new(),
                consumers: Vec::new(),
            });
            if entry.producers.last().copied() != Some(pass.pass_ordinal) {
                entry.producers.push(pass.pass_ordinal);
            }
        }
        for &tex_id in &pass.reads {
            let entry = nodes.entry(tex_id).or_insert_with(|| TextureGraphNode {
                tex_id,
                producers: Vec::new(),
                consumers: Vec::new(),
            });
            if entry.consumers.last().copied() != Some(pass.pass_ordinal) {
                entry.consumers.push(pass.pass_ordinal);
            }
        }
    }
    nodes.into_values().collect()
}

/// Decoded patch entry attached to a captured target report.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PatchSampleReport {
    pub(crate) name: &'static str,
    pub(crate) offset: [u32; 2],
    pub(crate) extent: [u32; 2],
    pub(crate) stats: Option<DecodedStats>,
    pub(crate) skip_reason: Option<&'static str>,
}

/// Full report for one target texture sampled at end of frame.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TargetReport {
    pub(crate) tex_id: u64,
    pub(crate) role: &'static str,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) sample_count: u32,
    pub(crate) format: Format,
    pub(crate) tracked_state: ResourceState,
    pub(crate) skip_reason: Option<&'static str>,
    pub(crate) patches: Vec<PatchSampleReport>,
    pub(crate) depth_summary: Option<DepthStats>,
    /// Exact integer summary for `FormatClass::Integer` targets:
    /// full-frame when the PNG export decoded the whole texture, otherwise merged from patches.
    pub(crate) integer_summary: Option<IntegerStats>,
    pub(crate) png_file: Option<String>,
    pub(crate) png_skip_reason: Option<&'static str>,
}

/// One decoded pass-boundary patch (`NYXIA_FRAME_INSPECT_WATCH_TEX_IDS`), sampled immediately
/// before (`"before"`) or after (`"after"`) a graphics pass's render-pass scope.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PassBoundarySampleReport {
    /// Timeline ordinal of the graphics pass, `None` when the pass was dropped by the pass cap.
    pub(crate) pass_ordinal: Option<u32>,
    pub(crate) submission_index: u32,
    pub(crate) tex_id: u64,
    /// `"before"` or `"after"`.
    pub(crate) phase: &'static str,
    /// Clamped diagnostic patch name (e.g. `"center"` or `"outer_top"`).
    pub(crate) patch: &'static str,
    pub(crate) format: Format,
    pub(crate) offset: [u32; 2],
    pub(crate) extent: [u32; 2],
    pub(crate) stats: Option<DecodedStats>,
    pub(crate) skip_reason: Option<&'static str>,
}

/// One watched descriptor-slot snapshot captured at consumption time (draw/dispatch) when the
/// pass writes a watched texture (`NYXIA_FRAME_INSPECT_WATCH_TEX_IDS`) or binds a watched PSO
/// (`NYXIA_FRAME_INSPECT_WATCH_PSOS`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DescriptorSlotSampleReport {
    /// Timeline ordinal of the graphics or compute pass, `None` when dropped by the pass cap.
    pub(crate) pass_ordinal: Option<u32>,
    pub(crate) submission_index: u32,
    pub(crate) pso_ordinal: Option<u64>,
    pub(crate) param: u32,
    pub(crate) slot: u32,
    /// `"unbound"` | `"empty"` | `"buffer"` | `"texture"` | `"storage_texture"` | `"sampler"`.
    pub(crate) kind: &'static str,
    /// Host-BDA buffer view address (present for `"buffer"` kind).
    pub(crate) address: Option<u64>,
    /// Buffer view byte size (present for `"buffer"` kind).
    pub(crate) size: Option<u64>,
    /// Buffer view element stride (present for `"buffer"` kind).
    pub(crate) stride: Option<u32>,
    /// Optional typed buffer view format name (present for `"buffer"` kind).
    pub(crate) format: Option<&'static str>,
    /// Optional index into [`FrameInspectReport::buffer_samples`] (for `"buffer"` kind).
    pub(crate) buffer_sample_index: Option<usize>,
    /// Opaque texture ID if registered (present for `"texture"` / `"storage_texture"` kinds).
    pub(crate) tex_id: Option<u64>,
}

/// One bounded end-of-frame GPU buffer readback sample for a unique watched `BufferView`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct BufferSampleReport {
    pub(crate) address: u64,
    pub(crate) offset: u64,
    pub(crate) byte_len: u64,
    pub(crate) words_u32: Vec<u32>,
    pub(crate) words_f32: Vec<f32>,
    pub(crate) nan_mask: u32,
    pub(crate) inf_mask: u32,
    pub(crate) skip_reason: Option<&'static str>,
}

/// Top-level JSON report emitted to `<out_dir>/frame_inspect.json`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FrameInspectReport {
    pub(crate) start_frame: u64,
    pub(crate) end_frame: u64,
    pub(crate) truncated: bool,
    pub(crate) bytes_used: u64,
    pub(crate) max_bytes: u64,
    pub(crate) png_targets_limit: usize,
    pub(crate) png_exports_written: usize,
    pub(crate) skip_deltas: SkipCounterDeltas,
    pub(crate) skip_events: Vec<CapturedSkipEvent>,
    pub(crate) passes: Vec<PassRecord>,
    pub(crate) graph: Vec<TextureGraphNode>,
    pub(crate) targets: Vec<TargetReport>,
    pub(crate) pass_boundary_samples: Vec<PassBoundarySampleReport>,
    pub(crate) descriptor_slot_samples: Vec<DescriptorSlotSampleReport>,
    pub(crate) buffer_samples: Vec<BufferSampleReport>,
    /// Opt-in internal RT GPU timestamp summary when `NYXIA_RT_TIMESTAMPS=1` is active.
    pub(crate) rt_timestamps: Option<crate::rt_control::RtTimestampsSnapshot>,
    /// Opt-in cumulative software BVH telemetry counters since device creation when
    /// `NYXIA_RT_BVH_TELEMETRY=1` is active (`#1019`). Counters are `u32` device-scope atomics
    /// and may wrap on very long runs.
    pub(crate) bvh_telemetry: Option<crate::rt_control::BvhTelemetrySnapshot>,
    /// Sampled rays of the session and of this capture, with `NYXIA_RT_BVH_TELEMETRY=1`.
    pub(crate) bvh_rays: Option<Vec<crate::rt_control::BvhRayRecord>>,
    /// Opt-in bounded BVH shadow-subrange validation summary when `NYXIA_RT_DIAG_VALIDATE=1` is
    /// active (`#1016`).
    pub(crate) bvh_validation: Option<crate::rt_control::BvhValidationSnapshot>,
}

fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_json_f32(out: &mut String, v: f32) {
    if v.is_finite() {
        let _ = write!(out, "{v}");
    } else {
        // RFC 8259 forbids NaN/Infinity tokens in JSON.
        out.push_str("null");
    }
}

fn push_json_f64(out: &mut String, v: f64) {
    if v.is_finite() {
        let _ = write!(out, "{v:.4}");
    } else {
        out.push_str("null");
    }
}

fn push_json_f32_arr4(out: &mut String, vals: [f32; 4]) {
    out.push('[');
    for (i, v) in vals.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_f32(out, v);
    }
    out.push(']');
}

fn push_json_i64_arr4(out: &mut String, vals: [i64; 4]) {
    out.push('[');
    for (i, v) in vals.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
}

fn push_json_f64_arr4(out: &mut String, vals: [f64; 4]) {
    out.push('[');
    for (i, v) in vals.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_f64(out, v);
    }
    out.push(']');
}

fn push_json_opt_str(out: &mut String, s: Option<&str>) {
    match s {
        Some(v) => push_json_escaped(out, v),
        None => out.push_str("null"),
    }
}

fn push_json_opt_u64(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

fn push_json_opt_u32(out: &mut String, v: Option<u32>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

fn push_json_opt_bool(out: &mut String, v: Option<bool>) {
    match v {
        Some(b) => out.push_str(if b { "true" } else { "false" }),
        None => out.push_str("null"),
    }
}

fn push_json_u32_slice(out: &mut String, vals: &[u32]) {
    out.push('[');
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
}

fn push_json_u64_slice(out: &mut String, vals: &[u64]) {
    out.push('[');
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
}

fn resource_state_token(state: ResourceState) -> String {
    format!("{state:?}")
}

fn push_target_ref(out: &mut String, t: &TargetRef) {
    out.push_str("{\"tex_id\":");
    let _ = write!(out, "{}", t.tex_id);
    out.push_str(",\"width\":");
    let _ = write!(out, "{}", t.width);
    out.push_str(",\"height\":");
    let _ = write!(out, "{}", t.height);
    out.push_str(",\"format\":");
    push_json_escaped(out, format_token(t.format));
    out.push_str(",\"state\":");
    push_json_escaped(out, &resource_state_token(t.state));
    let _ = write!(
        out,
        ",\"mip_level\":{},\"array_layer\":{}",
        t.mip_level, t.array_layer
    );
    out.push('}');
}

fn push_color_stats(out: &mut String, s: &ColorStats) {
    out.push_str("{\"kind\":\"color\",\"pixel_count\":");
    let _ = write!(out, "{}", s.pixel_count);
    out.push_str(",\"min\":");
    push_json_f32_arr4(out, s.min);
    out.push_str(",\"max\":");
    push_json_f32_arr4(out, s.max);
    out.push_str(",\"mean\":");
    push_json_f32_arr4(out, s.mean);
    out.push_str(",\"center_px\":");
    push_json_f32_arr4(out, s.center_px);
    out.push_str(",\"nonzero_pct\":");
    push_json_f64(out, s.nonzero_pct);
    out.push_str(",\"nan_count\":");
    let _ = write!(out, "{}", s.nan_count);
    out.push_str(",\"inf_count\":");
    let _ = write!(out, "{}", s.inf_count);
    out.push('}');
}

fn push_depth_stats(out: &mut String, s: &DepthStats) {
    out.push_str("{\"kind\":\"depth\",\"pixel_count\":");
    let _ = write!(out, "{}", s.pixel_count);
    out.push_str(",\"min_depth\":");
    push_json_f32(out, s.min_depth);
    out.push_str(",\"max_depth\":");
    push_json_f32(out, s.max_depth);
    out.push_str(",\"center_depth\":");
    push_json_f32(out, s.center_depth);
    out.push_str(",\"non_clear_vs_0_pct\":");
    push_json_f64(out, s.non_clear_vs_0_pct);
    out.push_str(",\"non_clear_vs_1_pct\":");
    push_json_f64(out, s.non_clear_vs_1_pct);
    out.push_str(",\"nan_count\":");
    let _ = write!(out, "{}", s.nan_count);
    out.push_str(",\"inf_count\":");
    let _ = write!(out, "{}", s.inf_count);
    out.push('}');
}

fn push_integer_stats(out: &mut String, s: &IntegerStats) {
    out.push_str("{\"kind\":\"integer\",\"pixel_count\":");
    let _ = write!(out, "{}", s.pixel_count);
    out.push_str(",\"min\":");
    push_json_i64_arr4(out, s.min);
    out.push_str(",\"max\":");
    push_json_i64_arr4(out, s.max);
    out.push_str(",\"mean\":");
    push_json_f64_arr4(out, s.mean);
    out.push_str(",\"center_px\":");
    push_json_i64_arr4(out, s.center_px);
    out.push_str(",\"nonzero_count\":");
    let _ = write!(out, "{}", s.nonzero_count);
    out.push_str(",\"nonzero_pct\":");
    push_json_f64(out, s.nonzero_pct);
    out.push('}');
}

/// Serialize optional decoded stats (`null` when absent).
fn push_decoded_stats(out: &mut String, stats: &Option<DecodedStats>) {
    match stats {
        Some(DecodedStats::Color(c)) => push_color_stats(out, c),
        Some(DecodedStats::Depth(d)) => push_depth_stats(out, d),
        Some(DecodedStats::Integer(i)) => push_integer_stats(out, i),
        None => out.push_str("null"),
    }
}

/// Serialize a [`FrameInspectReport`] into valid, privacy-safe RFC 8259 JSON.
#[must_use]
pub(crate) fn serialize_report_json(report: &FrameInspectReport) -> String {
    let mut out = String::with_capacity(4096);
    out.push_str("{\n");
    out.push_str("  \"schema_version\": 1,\n");
    out.push_str("  \"sample_timing\": \"end_of_frame\",\n");
    let _ = writeln!(out, "  \"start_frame\": {},", report.start_frame);
    let _ = writeln!(out, "  \"end_frame\": {},", report.end_frame);
    let _ = writeln!(out, "  \"truncated\": {},", report.truncated);
    let _ = writeln!(out, "  \"bytes_used\": {},", report.bytes_used);
    let _ = writeln!(out, "  \"max_bytes\": {},", report.max_bytes);
    let _ = writeln!(
        out,
        "  \"png_targets_limit\": {},",
        report.png_targets_limit
    );
    let _ = writeln!(
        out,
        "  \"png_exports_written\": {},",
        report.png_exports_written
    );

    // Frame-level skip counter deltas.
    out.push_str("  \"skip_counter_deltas\": {");
    let d = report.skip_deltas;
    let _ = write!(
        out,
        "\"unavailable_pso_draws\":{},\"unavailable_pso_dispatches\":{},\"inline_va_draws\":{},\"inline_va_dispatches\":{},\"unbounded_psb_bitcast_draws\":{},\"unbounded_psb_bitcast_dispatches\":{},\"rt_stage_gated_dispatches\":{}",
        d.unavailable_pso_draws,
        d.unavailable_pso_dispatches,
        d.inline_va_draws,
        d.inline_va_dispatches,
        d.unbounded_psb_bitcast_draws,
        d.unbounded_psb_bitcast_dispatches,
        d.rt_stage_gated_dispatches,
    );
    out.push_str("},\n");

    // Inspector-local skip events.
    out.push_str("  \"skip_events\": [");
    for (i, ev) in report.skip_events.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("\n    {\"class\":");
        push_json_escaped(&mut out, ev.class);
        out.push_str(",\"pso_ordinal\":");
        push_json_opt_u64(&mut out, ev.pso_ordinal);
        out.push_str(",\"reason\":");
        push_json_escaped(&mut out, ev.reason);
        if let Some(ref hash) = ev.pso_hash {
            out.push_str(",\"pso_hash\":");
            push_json_escaped(&mut out, hash);
        }
        if let Some(kind) = ev.rt_kind {
            out.push_str(",\"rt_kind\":");
            push_json_escaped(&mut out, kind);
        }
        out.push_str(",\"enclosing_pass_ordinal\":");
        push_json_opt_u32(&mut out, ev.enclosing_pass_ordinal);
        let _ = write!(out, ",\"submission_index\":{}", ev.submission_index);
        out.push_str(",\"preceding_pass_ordinal\":");
        push_json_opt_u32(&mut out, ev.preceding_pass_ordinal);
        out.push_str(",\"bound_uavs\":");
        push_json_u64_slice(&mut out, &ev.bound_uavs);
        out.push_str(",\"unclamped_root_params\":[");
        for (ri, rp) in ev.unclamped_root_params.iter().enumerate() {
            if ri > 0 {
                out.push(',');
            }
            let _ = write!(out, "{{\"param_index\":{},\"kind\":", rp.param_index);
            push_json_escaped(&mut out, rp.kind);
            let _ = write!(out, ",\"bound_size_bytes\":{}}}", rp.bound_size_bytes);
        }
        out.push_str("],\"bound_root_buffers\":[");
        for (ri, rb) in ev.bound_root_buffers.iter().enumerate() {
            if ri > 0 {
                out.push(',');
            }
            let _ = write!(out, "{{\"param_index\":{},\"kind\":", rb.param_index);
            push_json_escaped(&mut out, rb.kind);
            if let Some(id) = rb.opaque_buffer_id {
                let _ = write!(out, ",\"opaque_buffer_id\":{id}");
            }
            let _ = write!(
                out,
                ",\"span\":{},\"clamped\":{}",
                rb.size_bytes, rb.clamped
            );
            if let Some(src) = rb.guest_extent_source {
                out.push_str(",\"guest_extent_source\":");
                push_json_escaped(&mut out, src);
            }
            if let Some(rem) = rb.guest_extent_remaining_bytes {
                let _ = write!(out, ",\"guest_extent_remaining_bytes\":{rem}");
            }
            out.push('}');
        }
        out.push_str("],\"bound_table_buffers\":[");
        for (ri, tb) in ev.bound_table_buffers.iter().enumerate() {
            if ri > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"param_index\":{},\"slot_index\":{},\"size_bytes\":{},\"stride\":{}}}",
                tb.param_index, tb.slot_index, tb.size_bytes, tb.stride
            );
        }
        out.push_str("],\"mutating_root_params\":");
        push_json_u32_slice(&mut out, &ev.mutating_root_params);
        let _ = write!(
            out,
            ",\"mutating_unknown_root\":{},\"dispatch_grid\":",
            ev.mutating_unknown_root
        );
        match ev.dispatch_grid {
            Some([gx, gy, gz]) => {
                let _ = write!(out, "[{gx},{gy},{gz}]");
            }
            None => out.push_str("null"),
        }
        out.push('}');
    }
    if !report.skip_events.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("],\n");

    // Timeline passes.
    out.push_str("  \"passes\": [");
    for (i, p) in report.passes.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("\n    {\"pass_ordinal\":");
        let _ = write!(out, "{}", p.pass_ordinal);
        out.push_str(",\"kind\":");
        push_json_escaped(&mut out, p.kind);
        out.push_str(",\"submission_index\":");
        let _ = write!(out, "{}", p.submission_index);
        out.push_str(",\"rtvs\":[");
        for (ri, rtv) in p.rtvs.iter().enumerate() {
            if ri > 0 {
                out.push(',');
            }
            push_target_ref(&mut out, rtv);
        }
        out.push_str("],\"dsv\":");
        match &p.dsv {
            Some(dsv) => push_target_ref(&mut out, dsv),
            None => out.push_str("null"),
        }
        out.push_str(",\"writes\":");
        push_json_u64_slice(&mut out, &p.writes);
        out.push_str(",\"reads\":");
        push_json_u64_slice(&mut out, &p.reads);
        out.push_str(",\"viewport\":");
        match p.viewport {
            Some(vp) => {
                out.push_str("{\"x\":");
                push_json_f32(&mut out, vp.x);
                out.push_str(",\"y\":");
                push_json_f32(&mut out, vp.y);
                out.push_str(",\"width\":");
                push_json_f32(&mut out, vp.width);
                out.push_str(",\"height\":");
                push_json_f32(&mut out, vp.height);
                out.push_str(",\"min_depth\":");
                push_json_f32(&mut out, vp.min_depth);
                out.push_str(",\"max_depth\":");
                push_json_f32(&mut out, vp.max_depth);
                out.push('}');
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"scissor\":");
        match p.scissor {
            Some(sc) => {
                let _ = write!(
                    out,
                    "{{\"x\":{},\"y\":{},\"width\":{},\"height\":{}}}",
                    sc.x, sc.y, sc.width, sc.height
                );
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"depth_test\":");
        push_json_opt_bool(&mut out, p.depth_test);
        out.push_str(",\"depth_write\":");
        push_json_opt_bool(&mut out, p.depth_write);
        out.push_str(",\"blend0_enabled\":");
        push_json_opt_bool(&mut out, p.blend0_enabled);
        out.push_str(",\"write_mask0\":");
        push_json_opt_u32(&mut out, p.write_mask0.map(u32::from));
        out.push_str(",\"pso_ordinal\":");
        push_json_opt_u64(&mut out, p.pso_ordinal);
        if let Some(ref hash) = p.pso_hash {
            out.push_str(",\"pso_hash\":");
            push_json_escaped(&mut out, hash);
        }
        out.push_str(",\"pso_stage\":");
        push_json_opt_str(&mut out, p.pso_stage);
        let _ = write!(
            out,
            ",\"draw_count\":{},\"indirect_count\":{},\"dispatch_count\":{}",
            p.draw_count, p.indirect_count, p.dispatch_count
        );
        out.push_str(",\"pso_draws\":[");
        for (di, d) in p.pso_draws.iter().enumerate() {
            if di > 0 {
                out.push(',');
            }
            out.push_str("{\"pso_ordinal\":");
            push_json_opt_u64(&mut out, d.pso_ordinal);
            out.push_str(",\"pso_stage\":");
            push_json_opt_str(&mut out, d.pso_stage);
            let _ = write!(
                out,
                ",\"draw_count\":{},\"indirect_count\":{}",
                d.draw_count, d.indirect_count
            );
            out.push_str(",\"depth_test\":");
            push_json_opt_bool(&mut out, d.depth_test);
            out.push_str(",\"depth_write\":");
            push_json_opt_bool(&mut out, d.depth_write);
            out.push_str(",\"blend0_enabled\":");
            push_json_opt_bool(&mut out, d.blend0_enabled);
            out.push_str(",\"write_mask0\":");
            push_json_opt_u32(&mut out, d.write_mask0.map(u32::from));
            out.push('}');
        }
        let _ = write!(out, "],\"pso_draws_truncated\":{}", p.pso_draws_truncated);
        out.push_str(",\"indirect_args\":[");
        for (ii, ia) in p.indirect_args.iter().enumerate() {
            if ii > 0 {
                out.push(',');
            }
            out.push_str("{\"kind\":");
            push_json_escaped(&mut out, ia.kind);
            out.push_str(",\"pso_ordinal\":");
            push_json_opt_u64(&mut out, ia.pso_ordinal);
            out.push_str(",\"address\":");
            let addr_hex = format!("0x{:x}", ia.address);
            push_json_escaped(&mut out, &addr_hex);
            let _ = write!(
                out,
                ",\"offset\":{},\"stride\":{},\"max_command_count\":{},\"count_address\":",
                ia.offset, ia.stride, ia.max_command_count
            );
            match ia.count_address {
                Some(ca) => {
                    let ca_hex = format!("0x{ca:x}");
                    push_json_escaped(&mut out, &ca_hex);
                }
                None => out.push_str("null"),
            }
            out.push_str(",\"count_word\":");
            push_json_opt_u32(&mut out, ia.count_word);
            out.push_str(",\"source\":");
            push_json_escaped(&mut out, ia.source);
            out.push_str(",\"tuples\":[");
            for (ti, tuple) in ia.tuples.iter().enumerate() {
                if ti > 0 {
                    out.push(',');
                }
                push_json_u32_slice(&mut out, tuple);
            }
            let _ = write!(
                out,
                "],\"truncated\":{},\"truncation_reason\":",
                ia.truncated
            );
            push_json_opt_str(&mut out, ia.truncation_reason);
            out.push_str(",\"skip_reason\":");
            push_json_opt_str(&mut out, ia.skip_reason);
            out.push('}');
        }
        out.push_str("]}");
    }
    if !report.passes.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("],\n");

    // Producer/consumer graph v1.
    out.push_str("  \"graph\": [");
    for (i, node) in report.graph.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("\n    {\"tex_id\":");
        let _ = write!(out, "{}", node.tex_id);
        out.push_str(",\"producers\":");
        push_json_u32_slice(&mut out, &node.producers);
        out.push_str(",\"consumers\":");
        push_json_u32_slice(&mut out, &node.consumers);
        out.push('}');
    }
    if !report.graph.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("],\n");

    // Sampled target reports.
    out.push_str("  \"targets\": [");
    for (i, t) in report.targets.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("\n    {\"tex_id\":");
        let _ = write!(out, "{}", t.tex_id);
        out.push_str(",\"role\":");
        push_json_escaped(&mut out, t.role);
        let _ = write!(
            out,
            ",\"width\":{},\"height\":{},\"sample_count\":{}",
            t.width, t.height, t.sample_count
        );
        out.push_str(",\"format\":");
        push_json_escaped(&mut out, format_token(t.format));
        out.push_str(",\"tracked_state\":");
        push_json_escaped(&mut out, &resource_state_token(t.tracked_state));
        out.push_str(",\"skip_reason\":");
        push_json_opt_str(&mut out, t.skip_reason);
        out.push_str(",\"patches\":[");
        for (pi, patch) in t.patches.iter().enumerate() {
            if pi > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            push_json_escaped(&mut out, patch.name);
            let _ = write!(
                out,
                ",\"offset\":[{},{}],\"extent\":[{},{}],\"stats\":",
                patch.offset[0], patch.offset[1], patch.extent[0], patch.extent[1]
            );
            push_decoded_stats(&mut out, &patch.stats);
            out.push_str(",\"skip_reason\":");
            push_json_opt_str(&mut out, patch.skip_reason);
            out.push('}');
        }
        out.push_str("],\"depth_summary\":");
        match &t.depth_summary {
            Some(d) => push_depth_stats(&mut out, d),
            None => out.push_str("null"),
        }
        out.push_str(",\"integer_summary\":");
        match &t.integer_summary {
            Some(i) => push_integer_stats(&mut out, i),
            None => out.push_str("null"),
        }
        out.push_str(",\"png_file\":");
        push_json_opt_str(&mut out, t.png_file.as_deref());
        out.push_str(",\"png_skip_reason\":");
        push_json_opt_str(&mut out, t.png_skip_reason);
        out.push('}');
    }
    if !report.targets.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("],\n");

    // Pass-boundary pre/post patch samples (additive; `[]` unless watch ids were configured).
    out.push_str("  \"pass_boundary_samples\": [");
    for (i, s) in report.pass_boundary_samples.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("\n    {\"pass_ordinal\":");
        push_json_opt_u32(&mut out, s.pass_ordinal);
        let _ = write!(
            out,
            ",\"submission_index\":{},\"tex_id\":{},\"phase\":",
            s.submission_index, s.tex_id
        );
        push_json_escaped(&mut out, s.phase);
        out.push_str(",\"patch\":");
        push_json_escaped(&mut out, s.patch);
        out.push_str(",\"format\":");
        push_json_escaped(&mut out, format_token(s.format));
        let _ = write!(
            out,
            ",\"offset\":[{},{}],\"extent\":[{},{}],\"stats\":",
            s.offset[0], s.offset[1], s.extent[0], s.extent[1]
        );
        push_decoded_stats(&mut out, &s.stats);
        out.push_str(",\"skip_reason\":");
        push_json_opt_str(&mut out, s.skip_reason);
        out.push('}');
    }
    if !report.pass_boundary_samples.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("],\n");

    // Watched descriptor-slot snapshots (additive; `[]` unless watch desc slots were configured).
    out.push_str("  \"descriptor_slot_samples\": [");
    for (i, s) in report.descriptor_slot_samples.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("\n    {\"pass_ordinal\":");
        push_json_opt_u32(&mut out, s.pass_ordinal);
        let _ = write!(out, ",\"submission_index\":{}", s.submission_index);
        out.push_str(",\"pso_ordinal\":");
        push_json_opt_u64(&mut out, s.pso_ordinal);
        let _ = write!(out, ",\"param\":{},\"slot\":{},\"kind\":", s.param, s.slot);
        push_json_escaped(&mut out, s.kind);
        match s.kind {
            "buffer" => {
                out.push_str(",\"address\":");
                let addr_hex = format!("0x{:x}", s.address.unwrap_or(0));
                push_json_escaped(&mut out, &addr_hex);
                let _ = write!(
                    out,
                    ",\"size\":{},\"stride\":{}",
                    s.size.unwrap_or(0),
                    s.stride.unwrap_or(0)
                );
                out.push_str(",\"format\":");
                push_json_opt_str(&mut out, s.format);
                out.push_str(",\"buffer_sample_index\":");
                push_json_opt_u64(&mut out, s.buffer_sample_index.map(|n| n as u64));
            }
            "texture" | "storage_texture" => {
                out.push_str(",\"tex_id\":");
                push_json_opt_u64(&mut out, s.tex_id);
            }
            _ => {}
        }
        out.push('}');
    }
    if !report.descriptor_slot_samples.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("],\n");

    // End-of-frame GPU buffer readback samples (additive; `[]` unless watched buffer views exist).
    out.push_str("  \"buffer_samples\": [");
    for (i, b) in report.buffer_samples.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("\n    {\"address\":");
        let addr_hex = format!("0x{:x}", b.address);
        push_json_escaped(&mut out, &addr_hex);
        let _ = write!(
            out,
            ",\"offset\":{},\"byte_len\":{},\"words_u32\":",
            b.offset, b.byte_len
        );
        push_json_u32_slice(&mut out, &b.words_u32);
        out.push_str(",\"words_f32\":[");
        for (wi, &fv) in b.words_f32.iter().enumerate() {
            if wi > 0 {
                out.push(',');
            }
            push_json_f32(&mut out, fv);
        }
        let _ = write!(
            out,
            "],\"nan_mask\":{},\"inf_mask\":{},\"skip_reason\":",
            b.nan_mask, b.inf_mask
        );
        push_json_opt_str(&mut out, b.skip_reason);
        out.push('}');
    }
    if !report.buffer_samples.is_empty() {
        out.push_str("\n  ");
    }
    out.push(']');
    if let Some(ref rt_ts) = report.rt_timestamps {
        out.push_str(",\n  \"rt_timestamps\": {");
        let _ = write!(out, "\"builder_dispatches\":{},", rt_ts.builder_dispatches);
        out.push_str("\"builder_gpu_ms_total\":");
        push_json_f64(&mut out, rt_ts.builder_gpu_ms_total);
        out.push_str(",\"builder_gpu_ms_max\":");
        push_json_f64(&mut out, rt_ts.builder_gpu_ms_max);
        out.push_str(",\"builder_p50_us\":");
        push_json_f64(&mut out, rt_ts.builder_p50_us);
        out.push_str(",\"builder_p95_us\":");
        push_json_f64(&mut out, rt_ts.builder_p95_us);
        out.push_str(",\"builder_p99_us\":");
        push_json_f64(&mut out, rt_ts.builder_p99_us);
        let _ = write!(
            out,
            ",\"traversal_dispatches\":{},",
            rt_ts.traversal_dispatches
        );
        out.push_str("\"traversal_gpu_ms_total\":");
        push_json_f64(&mut out, rt_ts.traversal_gpu_ms_total);
        out.push_str(",\"traversal_gpu_ms_max\":");
        push_json_f64(&mut out, rt_ts.traversal_gpu_ms_max);
        out.push_str(",\"traversal_p50_us\":");
        push_json_f64(&mut out, rt_ts.traversal_p50_us);
        out.push_str(",\"traversal_p95_us\":");
        push_json_f64(&mut out, rt_ts.traversal_p95_us);
        out.push_str(",\"traversal_p99_us\":");
        push_json_f64(&mut out, rt_ts.traversal_p99_us);
        let _ = write!(out, ",\"dropped_samples\":{},", rt_ts.dropped_samples);
        out.push_str("\"top_psos\":[");
        for (i, p) in rt_ts.top_psos.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"pso_hash\":");
            push_json_escaped(&mut out, &p.pso_hash);
            out.push_str(",\"kind\":");
            push_json_escaped(&mut out, p.kind);
            let _ = write!(out, ",\"dispatches\":{},", p.dispatches);
            out.push_str("\"gpu_ms_total\":");
            push_json_f64(&mut out, p.gpu_ms_total);
            out.push_str(",\"gpu_ms_max\":");
            push_json_f64(&mut out, p.gpu_ms_max);
            out.push('}');
        }
        out.push_str("]}");
    }
    if let Some(ref rays) = report.bvh_rays {
        let _ = write!(
            out,
            ",\n  \"bvh_rays\": {}",
            crate::rt_control::rays_json(rays)
        );
    }
    if let Some(ref bvh_telem) = report.bvh_telemetry {
        out.push_str(",\n  \"bvh_telemetry\": {");
        let _ = write!(
            out,
            "\"box16_tests\":{},\"box32_tests\":{},\"tri_tests\":{},\"tri_hits\":{},\"box_hits\":{},\"invalid_nodes\":{},\"tri_bad_or_degenerate\":{},\"translate_invalid_nodes\":{},\"box_inverted_bounds_rejected\":{},\"box_hit_child_box\":{},\"box_hit_child_tri\":{},\"box_hit_child_instance\":{},\"box_hit_child_other\":{},\"box_nan_bounds_rejected\":{},\"box_ray_bad_rejected\":{},\"box_miss_slab\":{},\"fva_all_read_misses\":{},\"fva_null_read_misses\":{},\"fva_nonzero_read_misses\":{},\"fva_read_misses_non_bvh\":{},\"fva_wp_dropped_writes\":{},\"fva_write_misses_unmapped\":{}",
            bvh_telem.box16_tests,
            bvh_telem.box32_tests,
            bvh_telem.tri_tests,
            bvh_telem.tri_hits,
            bvh_telem.box_hits,
            bvh_telem.invalid_nodes,
            bvh_telem.tri_bad_or_degenerate,
            bvh_telem.translate_invalid_nodes,
            bvh_telem.box_inverted_bounds_rejected,
            bvh_telem.box_hit_child_box,
            bvh_telem.box_hit_child_tri,
            bvh_telem.box_hit_child_instance,
            bvh_telem.box_hit_child_other,
            bvh_telem.box_nan_bounds_rejected,
            bvh_telem.box_ray_bad_rejected,
            bvh_telem.box_miss_slab,
            bvh_telem.fva_all_read_misses,
            bvh_telem.fva_null_read_misses,
            bvh_telem.fva_nonzero_read_misses(),
            bvh_telem.fva_read_misses_non_bvh(),
            bvh_telem.fva_wp_dropped_writes,
            bvh_telem.fva_write_misses_unmapped,
        );
        let misses = bvh_telem.fva_path_misses;
        let _ = write!(
            out,
            ",\"fva_path_misses\":{{\"dxil_read\":{},\"dxil_write\":{},\"fssm_read\":{},\"fssm_write\":{}}}",
            misses.dxil_read, misses.dxil_write, misses.fssm_read, misses.fssm_write,
        );
        let samples = bvh_telem.fva_miss_samples_slice();
        if !samples.is_empty() {
            out.push_str(",\"fva_miss_samples\":[");
            for (si, sample) in samples.iter().enumerate() {
                if si > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{{\"path\":\"{}\",\"kind\":", sample.path.name());
                push_json_escaped(&mut out, sample.kind_name());
                let va_hex = format!("0x{:016x}", sample.guest_va);
                out.push_str(",\"guest_va\":");
                push_json_escaped(&mut out, &va_hex);
                let _ = write!(
                    out,
                    ",\"access_bytes\":{},\"shader_tag\":\"{:08x}\",\"pso_hash\":\"{}\",\"site\":{}}}",
                    sample.access_bytes,
                    sample.shader_tag,
                    crate::rt_control::resolve_shader_tag(sample.shader_tag),
                    sample.site
                );
            }
            out.push(']');
        }
        out.push('}');
    }
    if let Some(ref bvh_val) = report.bvh_validation {
        let _ = write!(
            out,
            ",\n  \"bvh_validation\": {{\"subranges_checked\":{},\"subranges_unchecked\":{},\"mutated_bytes\":{},\"populated_granules\":{},\"nonzero_after_bytes\":{},\"box16_child_ptrs\":{},\"box32_child_ptrs\":{},\"tri_child_ptrs\":{},\"valid_child_ptrs\":{},\"valid_box16_child_ptrs\":{},\"valid_box32_child_ptrs\":{},\"valid_tri_child_ptrs\":{},\"invalid_child_ptrs\":{},\"invalid_unsupported_tag\":{},\"invalid_outside_sampled_window\":{},\"invalid_arithmetic_overflow\":{},\"invalid_outside_allocation\":{},\"header_subranges\":{}}}",
            bvh_val.subranges_checked,
            bvh_val.subranges_unchecked,
            bvh_val.mutated_bytes,
            bvh_val.populated_granules,
            bvh_val.nonzero_after_bytes,
            bvh_val.box16_child_ptrs,
            bvh_val.box32_child_ptrs,
            bvh_val.tri_child_ptrs,
            bvh_val.valid_child_ptrs,
            bvh_val.valid_box16_child_ptrs,
            bvh_val.valid_box32_child_ptrs,
            bvh_val.valid_tri_child_ptrs,
            bvh_val.invalid_child_ptrs,
            bvh_val.invalid_unsupported_tag,
            bvh_val.invalid_outside_sampled_window,
            bvh_val.invalid_arithmetic_overflow,
            bvh_val.invalid_outside_allocation,
            bvh_val.header_subranges,
        );
    }
    out.push_str("\n}\n");
    out
}
