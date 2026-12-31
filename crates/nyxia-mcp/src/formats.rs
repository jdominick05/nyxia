//! Parsers for Nyxia diagnostic log lines and `mem.csv`.
//!
//! Each parser documents the exact workspace source location that emits the
//! format so any upstream format change can be tracked here:
//! - `[nyxia-frame]` slow frame: `crates/nyxia-d3d12/src/frame_cost/mod.rs:1392-1486`
//! - `[nyxia-frame]` in-progress (`gpu_fault`): `crates/nyxia-d3d12/src/frame_cost/mod.rs:1243-1261`
//! - `[nyxia-frame-gpu]`: `crates/nyxia-d3d12/src/frame_cost/gpu.rs:421-493`
//! - `[nyxia-skip]`: `crates/nyxia-d3d12/src/skip_ledger.rs:400-482`
//! - `[nyxia-veh]`: `crates/nyxia-app/src/boot_cli/veh.rs:250-520`, `1150-1385`
//! - `[nyxia-mem]`: `crates/nyxia-app/src/mem_ledger/fields.rs:55-80`, `207-509`
//! - `[nyxia-launch]`: `crates/nyxia-app/src/runtime/session.rs:1330-1354`,
//!   `crates/nyxia-app/src/game_window/launch.rs:633,704,717,722,761`
//! - `[nyxia-xmem]`: `crates/nyxia-hle/src/gamecore/xmem.rs:1134-1229,1330,1467,1716`
//! - `[nyxia-hle]` DirectStorage failures: `crates/nyxia-hle/src/dstorage/failures.rs:162,165`
//!   (and `[nyxia-dstorage]` accepted when emitted by harnesses/branches)
//! - `[nyxia-images]`: not currently emitted on `main` (texture/image ledger
//!   fields live under `[nyxia-mem]` in `crates/nyxia-app/src/mem_ledger/fields.rs`
//!   and `[nyxia-d3d12]` in `crates/nyxia-d3d12/src/resource/xbox_texture/guest_backing.rs:59`);
//!   recognized here as a known tag and warning category if present in a log.
//! - `[nyxia-app]`: `crates/nyxia-app/src/runtime/launch.rs:1080`,
//!   `crates/nyxia-app/src/pipeline_cache/load.rs:74,104,156`,
//!   `crates/nyxia-app/src/pipeline_cache/checkpoint.rs:199-237`,
//!   `crates/nyxia-app/src/pipeline_cache/saver.rs:116,133,259,379`,
//!   `crates/nyxia-app/src/pipeline_cache/shader_cache.rs:50-100`,
//!   `crates/nyxia-app/src/pipeline_cache/usage_journal.rs:52`
//! - `[nyxia-d3d12]`: `crates/nyxia-d3d12/src/session_host/mod.rs:348`,
//!   `crates/nyxia-d3d12/src/queue/diag.rs:155-177,486`,
//!   `crates/nyxia-d3d12/src/dxgi/frame_sink.rs:631`,
//!   `crates/nyxia-d3d12/src/frame_inspect/state.rs:214,463,488`
//! - `[nyxia-kernel]`: `crates/nyxia-hle/src/kernel/threads.rs:31-44`
//! - `[vk-fault]`: emitted by Gantry Vulkan host (see `tools/regression/correctness.py:102-112`)

use std::collections::BTreeMap;
use std::path::Path;

use nyxia_hle::{
    EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT, EXCEPTION_ILLEGAL_INSTRUCTION,
    EXCEPTION_INT_DIVIDE_BY_ZERO, EXCEPTION_PRIV_INSTRUCTION, EXCEPTION_SINGLE_STEP,
    EXCEPTION_STACK_OVERFLOW,
};
use serde::Serialize;

use crate::log_stream::{StreamStats, stream_lines};

/// Map a Win64 exception code to its documented name using the constants shared
/// with `crates/nyxia-hle/src/exception_dispatch.rs`.
/// Mirrors `crates/nyxia-app/src/boot_cli/summary.rs:134-144`.
#[must_use]
pub const fn exception_name_from_code(code: u32) -> &'static str {
    match code {
        EXCEPTION_ACCESS_VIOLATION => "EXCEPTION_ACCESS_VIOLATION",
        EXCEPTION_ILLEGAL_INSTRUCTION => "EXCEPTION_ILLEGAL_INSTRUCTION",
        EXCEPTION_INT_DIVIDE_BY_ZERO => "EXCEPTION_INT_DIVIDE_BY_ZERO",
        EXCEPTION_PRIV_INSTRUCTION => "EXCEPTION_PRIV_INSTRUCTION",
        EXCEPTION_STACK_OVERFLOW => "EXCEPTION_STACK_OVERFLOW",
        EXCEPTION_BREAKPOINT => "EXCEPTION_BREAKPOINT",
        EXCEPTION_SINGLE_STEP => "EXCEPTION_SINGLE_STEP",
        _ => "UNKNOWN_EXCEPTION",
    }
}

/// Extract the leading `[tag]` (without square brackets) from a log line.
#[must_use]
pub fn extract_tag(line: &str) -> Option<&str> {
    let rest = line.strip_prefix('[')?;
    let end = rest.find(']')?;
    let tag = &rest[..end];
    (!tag.is_empty() && !tag.contains(char::is_whitespace)).then_some(tag)
}

/// Normalize a user-supplied tag filter (`"nyxia-frame"` or `"[nyxia-frame]"`).
#[must_use]
pub fn normalize_tag_filter(tag: &str) -> &str {
    tag.trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or_else(|| tag.trim())
}

/// Classify a log line into a concise warning category if it represents a
/// warning or failure diagnostic.
///
/// Sources:
/// - `[nyxia-xmem] warn ...`: `crates/nyxia-hle/src/gamecore/xmem.rs:1134-1716`
/// - `[nyxia-hle] dstorage failure`: `crates/nyxia-hle/src/dstorage/failures.rs:162`
/// - `[nyxia-launch] warning:`: `crates/nyxia-app/src/game_window/launch.rs:633-761`
/// - `[nyxia-app] pipeline_cache warning:` / `teardown:`:
///   `crates/nyxia-app/src/pipeline_cache/load.rs:104,156`,
///   `crates/nyxia-app/src/game_window/launch.rs:686`
/// - `[nyxia-pipeline-cache] warning:`: `crates/nyxia-app/src/pipeline_cache/saver.rs:178`
/// - `[nyxia-shader-cache] warning:`: `crates/nyxia-app/src/pipeline_cache/shader_cache.rs:129-280`
/// - `[nyxia-pipeline-usage] warning:`: `crates/nyxia-app/src/pipeline_cache/usage_journal.rs:102-194`
/// - `[nyxia-spvcache] warning:`: `crates/nyxia-d3d12/src/shader_cold_blocks.rs:207-244`
/// - `[nyxia-shader-capture] warning:`: `crates/nyxia-d3d12/src/shader_capture/writer.rs:880`
/// - `[nyxia-d3d12] ID3D12CommandQueue::... failed:`: `crates/nyxia-d3d12/src/queue/diag.rs:166`
/// - `[nyxia-boot] warning:`: `crates/nyxia-app/src/boot_cli/probe.rs:1452-1468`
#[must_use]
pub fn classify_warning_kind(line: &str) -> Option<&'static str> {
    let tag = extract_tag(line)?;
    if matches!(
        tag,
        "nyxia-mem" | "nyxia-frame" | "nyxia-frame-gpu" | "nyxia-skip" | "nyxia-veh"
    ) {
        return None;
    }
    let lower = line.to_ascii_lowercase();
    match tag {
        "nyxia-xmem" if lower.contains(" warn ") => Some("xmem"),
        "nyxia-dstorage" if lower.contains("warn") || lower.contains("fail") => Some("dstorage"),
        "nyxia-hle" if lower.contains("dstorage failure") => Some("dstorage"),
        "nyxia-images" if lower.contains("warn") || lower.contains("fail") => Some("images"),
        "nyxia-launch" if lower.contains("warning:") => Some("launch"),
        "nyxia-boot" if lower.contains("warning:") => Some("boot"),
        "nyxia-pipeline-cache" if lower.contains("warning:") => Some("pipeline_cache"),
        "nyxia-shader-cache" if lower.contains("warning:") => Some("shader_cache"),
        "nyxia-pipeline-usage" if lower.contains("warning:") => Some("pipeline_usage"),
        "nyxia-spvcache" if lower.contains("warning:") => Some("spvcache"),
        "nyxia-shader-capture" if lower.contains("warning:") || lower.contains("disk limit") => {
            Some("shader_capture")
        }
        "nyxia-app" if lower.contains("pipeline_cache warning:") => Some("pipeline_cache"),
        "nyxia-app" if lower.contains("teardown:") => Some("teardown"),
        "nyxia-d3d12" if line.contains("session_host closed:") => Some("session_host_closed"),
        "nyxia-d3d12" if line.contains("ID3D12CommandQueue::") && line.contains(" failed:") => {
            Some("queue_submit_failed")
        }
        "nyxia-d3d12" if lower.contains("warning") || lower.contains("failed") => Some("d3d12"),
        "nyxia-kernel" if line.contains("worker_fault_recovery") => Some("worker_fault_recovery"),
        "vk-fault" => Some("vk_fault"),
        _ if lower.contains(" warning:") || lower.contains(" warn ") => Some("other_warning"),
        _ => None,
    }
}

/// Parsed `[nyxia-frame]` slow-frame line.
/// Source: `crates/nyxia-d3d12/src/frame_cost/mod.rs:1392-1486`.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ParsedSlowFrame {
    pub line: u64,
    pub frame: u64,
    pub ms: f64,
    pub present_thread_changed: bool,
    pub guest_cpu_ms: f64,
    pub unexplained_ms: f64,
    pub thread_ms: BTreeMap<String, f64>,
    pub other_threads_ms: BTreeMap<String, f64>,
    pub gpu_waits_ms: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub longest_wait: Option<String>,
    pub diagnostics_ms: f64,
    pub submits: u64,
    pub lists_created: u64,
    pub lists_rebegun: u64,
    pub va_table_builds: u64,
    pub va_table_repeat_gen_builds: u64,
    pub shadow_mb_hashed: f64,
    pub hard_faults: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub readback_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub desc_scan_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upload_staged_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu: Option<ParsedFrameGpu>,
}

/// Parsed `[nyxia-frame-gpu]` line.
/// Source: `crates/nyxia-d3d12/src/frame_cost/gpu.rs:421-493`.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ParsedFrameGpu {
    pub frame: u64,
    pub submits: u64,
    pub direct_ms: f64,
    pub compute_ms: f64,
    pub copy_ms: f64,
    pub other_ms: f64,
    pub spans: u64,
    pub incomplete_submits: u64,
    pub busy_ms: f64,
    pub idle_ms: f64,
    pub covered_ms: f64,
}

/// Parse a finite `f64`, rejecting `NaN`, `inf`, and `-inf`.
fn parse_finite_f64(s: &str) -> Option<f64> {
    s.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Parse a `[nyxia-frame] frame=<N> ms=<F> ...` line.
/// Source: `crates/nyxia-d3d12/src/frame_cost/mod.rs:1392-1486`.
#[must_use]
pub fn parse_nyxia_frame(line_no: u64, line: &str) -> Option<ParsedSlowFrame> {
    let rest = line.strip_prefix("[nyxia-frame] ")?;
    // In-progress lines have `{reason} frame=... unfinished_ms=...`, not `frame=... ms=...`.
    if !rest.starts_with("frame=") {
        return None;
    }
    let sections: Vec<&str> = rest.split(" | ").collect();
    let head = sections.first().copied().unwrap_or("");
    let (prefix_part, thread_part) = match head.split_once(" thread:") {
        Some((a, b)) => (a, Some(b)),
        None => (head, None),
    };

    let mut frame: Option<u64> = None;
    let mut ms: Option<f64> = None;
    let mut present_thread_changed = false;
    for tok in prefix_part.split_whitespace() {
        if tok == "present_thread_changed" {
            present_thread_changed = true;
        } else if let Some(v) = tok.strip_prefix("frame=") {
            frame = v.parse::<u64>().ok();
        } else if let Some(v) = tok.strip_prefix("ms=") {
            ms = parse_finite_f64(v);
        }
    }
    let frame = frame?;
    let ms = ms?;

    let mut out = ParsedSlowFrame {
        line: line_no,
        frame,
        ms,
        present_thread_changed,
        ..ParsedSlowFrame::default()
    };

    if let Some(tp) = thread_part {
        for tok in tp.split_whitespace() {
            if let Some((k, v)) = tok.split_once('=')
                && let Some(num) = parse_finite_f64(v)
            {
                match k {
                    "guest_cpu" => out.guest_cpu_ms = num,
                    "unexplained" => out.unexplained_ms = num,
                    _ => {
                        out.thread_ms.insert(k.to_owned(), num);
                    }
                }
            }
        }
    }

    for sec in sections.iter().skip(1) {
        let trimmed = sec.trim();
        if let Some(body) = trimmed.strip_prefix("other_threads:") {
            for tok in body.split_whitespace() {
                if let Some((k, v)) = tok.split_once('=')
                    && let Some(num) = parse_finite_f64(v)
                {
                    out.other_threads_ms.insert(k.to_owned(), num);
                }
            }
        } else if let Some(body) = trimmed.strip_prefix("gpu_waits_by_caller:") {
            for tok in body.split_whitespace() {
                if let Some(lw) = tok.strip_prefix("longest_wait=") {
                    out.longest_wait = Some(lw.to_owned());
                } else if let Some((k, v)) = tok.split_once('=')
                    && let Some(num) = parse_finite_f64(v)
                {
                    out.gpu_waits_ms.insert(k.to_owned(), num);
                }
            }
        } else {
            for tok in trimmed.split_whitespace() {
                if let Some((k, v)) = tok.split_once('=') {
                    match k {
                        "diagnostics_ms" => {
                            if let Some(n) = parse_finite_f64(v) {
                                out.diagnostics_ms = n;
                            }
                        }
                        "submits" => {
                            if let Ok(n) = v.parse::<u64>() {
                                out.submits = n;
                            }
                        }
                        "lists_created" => {
                            if let Ok(n) = v.parse::<u64>() {
                                out.lists_created = n;
                            }
                        }
                        "lists_rebegun" => {
                            if let Ok(n) = v.parse::<u64>() {
                                out.lists_rebegun = n;
                            }
                        }
                        "va_table_builds" => {
                            if let Ok(n) = v.parse::<u64>() {
                                out.va_table_builds = n;
                            }
                        }
                        "va_table_repeat_gen_builds" => {
                            if let Ok(n) = v.parse::<u64>() {
                                out.va_table_repeat_gen_builds = n;
                            }
                        }
                        "shadow_mb_hashed" => {
                            if let Some(n) = parse_finite_f64(v) {
                                out.shadow_mb_hashed = n;
                            }
                        }
                        "hard_faults" => {
                            if let Ok(n) = v.parse::<u64>() {
                                out.hard_faults = n;
                            }
                        }
                        "readback_reason" => {
                            out.readback_reason = Some(v.to_owned());
                        }
                        "desc_scan_ms" => {
                            if let Some(n) = parse_finite_f64(v) {
                                out.desc_scan_ms = Some(n);
                            }
                        }
                        "upload_staged_mb" => {
                            if let Some(n) = parse_finite_f64(v) {
                                out.upload_staged_mb = Some(n);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    Some(out)
}

/// Parse a `[nyxia-frame-gpu] frame=<N> ...` line.
/// Source: `crates/nyxia-d3d12/src/frame_cost/gpu.rs:421-493`.
#[must_use]
pub fn parse_nyxia_frame_gpu(line: &str) -> Option<ParsedFrameGpu> {
    let rest = line.strip_prefix("[nyxia-frame-gpu] ")?;
    let head = rest.split(" | ").next().unwrap_or(rest);
    let mut out = ParsedFrameGpu::default();
    let mut got_frame = false;
    for tok in head.split_whitespace() {
        if let Some((k, v)) = tok.split_once('=') {
            match k {
                "frame" => {
                    out.frame = v.parse::<u64>().ok()?;
                    got_frame = true;
                }
                "submits" => {
                    if let Ok(n) = v.parse::<u64>() {
                        out.submits = n;
                    }
                }
                "direct" => {
                    if let Some(n) = parse_finite_f64(v) {
                        out.direct_ms = n;
                    }
                }
                "compute" => {
                    if let Some(n) = parse_finite_f64(v) {
                        out.compute_ms = n;
                    }
                }
                "copy" => {
                    if let Some(n) = parse_finite_f64(v) {
                        out.copy_ms = n;
                    }
                }
                "other" => {
                    if let Some(n) = parse_finite_f64(v) {
                        out.other_ms = n;
                    }
                }
                "spans" => {
                    if let Ok(n) = v.parse::<u64>() {
                        out.spans = n;
                    }
                }
                "incomplete_submits" => {
                    if let Ok(n) = v.parse::<u64>() {
                        out.incomplete_submits = n;
                    }
                }
                "busy_ms" => {
                    if let Some(n) = parse_finite_f64(v) {
                        out.busy_ms = n;
                    }
                }
                "idle_ms" => {
                    if let Some(n) = parse_finite_f64(v) {
                        out.idle_ms = n;
                    }
                }
                "covered_ms" => {
                    if let Some(n) = parse_finite_f64(v) {
                        out.covered_ms = n;
                    }
                }
                _ => {}
            }
        }
    }
    got_frame.then_some(out)
}

/// One shader stage attached to a skipped pipeline row.
/// Source: `crates/nyxia-d3d12/src/skip_ledger.rs:412-420`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SkipShaderRef {
    pub stage: String,
    pub hash: String,
    pub refusal: Option<String>,
}

/// One deduplicated `[nyxia-skip]` ledger row.
/// Source: `crates/nyxia-d3d12/src/skip_ledger.rs:400-474`.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ParsedSkipRow {
    pub pipeline: String,
    pub stage: String,
    pub reason: String,
    pub shaders: Vec<SkipShaderRef>,
    pub calls: Vec<String>,
    pub recorded: u64,
    pub direct: u64,
    pub indirect: u64,
    pub submitted: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last: Option<String>,
}

/// Streaming accumulator for `[nyxia-skip]` lines.
///
/// `skip_ledger.rs` prints both `first submission` blocks and periodic doubling
/// `summary` tables; this accumulator merges repeated rows by
/// `(pipeline, stage, reason)` taking the maximum cumulative counts so rows are
/// never double-counted.
#[derive(Debug, Default)]
pub struct SkipAccumulator {
    rows: BTreeMap<(String, String, String), ParsedSkipRow>,
    active_key: Option<(String, String, String)>,
    pub summary_rows: u64,
    pub summary_recorded: u64,
    pub summary_unlisted: u64,
}

impl SkipAccumulator {
    /// Feed one line from `stderr.log`.
    pub fn feed(&mut self, line: &str) {
        let Some(rest) = line.strip_prefix("[nyxia-skip] ") else {
            self.active_key = None;
            return;
        };
        if let Some(summary_rest) = rest.strip_prefix("summary ") {
            self.active_key = None;
            for tok in summary_rest.split_whitespace() {
                if let Some(v) = tok
                    .strip_prefix("rows=")
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    self.summary_rows = self.summary_rows.max(v);
                } else if let Some(v) = tok
                    .strip_prefix("recorded=")
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    self.summary_recorded = self.summary_recorded.max(v);
                } else if let Some(v) = tok
                    .strip_prefix("unlisted=")
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    self.summary_unlisted = self.summary_unlisted.max(v);
                }
            }
            return;
        }

        let is_first_skip = rest.starts_with("first skip ");
        if let Some(header_body) = rest
            .strip_prefix("first skip ")
            .or_else(|| rest.strip_prefix("first submission "))
            .or_else(|| rest.strip_prefix("row "))
        {
            if let Some((pipeline, stage, reason)) = parse_skip_header(header_body) {
                let key = (pipeline.clone(), stage.clone(), reason.clone());
                let entry = self
                    .rows
                    .entry(key.clone())
                    .or_insert_with(|| ParsedSkipRow {
                        pipeline,
                        stage,
                        reason,
                        ..ParsedSkipRow::default()
                    });
                if is_first_skip {
                    entry.recorded = entry.recorded.max(1);
                }
                self.active_key = Some(key);
            } else {
                self.active_key = None;
            }
            return;
        }

        // Only indented (`  ...`) `[nyxia-skip]` lines continue the active row.
        if !rest.starts_with("  ") {
            self.active_key = None;
            return;
        }

        let Some(key) = self.active_key.clone() else {
            return;
        };
        let Some(row) = self.rows.get_mut(&key) else {
            return;
        };
        let trimmed = rest.trim();
        if let Some(shader_body) = trimmed.strip_prefix("shader ") {
            if let Some(shader_ref) = parse_skip_shader(shader_body)
                && !row.shaders.contains(&shader_ref)
            {
                row.shaders.push(shader_ref);
            }
        } else if let Some(call_body) = trimmed.strip_prefix("call: ") {
            if row.calls.len() < 8 && !row.calls.iter().any(|c| c == call_body) {
                row.calls.push(call_body.to_owned());
            }
        } else if trimmed.starts_with("recorded=") {
            parse_skip_counts(trimmed, row);
            self.active_key = None;
        }
    }

    /// Consume the accumulator and return all deduplicated rows.
    #[must_use]
    pub fn into_rows(self) -> Vec<ParsedSkipRow> {
        self.rows.into_values().collect()
    }

    /// Borrow current rows.
    #[must_use]
    pub fn rows(&self) -> impl Iterator<Item = &ParsedSkipRow> {
        self.rows.values()
    }
}

fn parse_skip_header(body: &str) -> Option<(String, String, String)> {
    let pipe_rest = body.strip_prefix("pipeline=")?;
    let (pipeline, after_pipe) = pipe_rest.split_once(' ')?;
    let stage_rest = after_pipe.strip_prefix("stage=")?;
    let (stage, after_stage) = stage_rest.split_once(' ')?;
    let reason_part = after_stage.strip_prefix("reason=")?;
    let reason = reason_part
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(reason_part);
    Some((pipeline.to_owned(), stage.to_owned(), reason.to_owned()))
}

fn parse_skip_shader(body: &str) -> Option<SkipShaderRef> {
    let (stage_hash, refusal_part) = body.split_once(" refusal=")?;
    let (stage, hash) = stage_hash.split_once('=')?;
    let refusal = if refusal_part == "none" {
        None
    } else {
        Some(
            refusal_part
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .unwrap_or(refusal_part)
                .to_owned(),
        )
    };
    Some(SkipShaderRef {
        stage: stage.to_owned(),
        hash: hash.to_owned(),
        refusal,
    })
}

fn parse_skip_counts(body: &str, row: &mut ParsedSkipRow) {
    for tok in body.split_whitespace() {
        if let Some(v) = tok
            .strip_prefix("recorded=")
            .and_then(|s| s.parse::<u64>().ok())
        {
            row.recorded = row.recorded.max(v);
        } else if let Some(v) = tok
            .strip_prefix("direct=")
            .and_then(|s| s.parse::<u64>().ok())
        {
            row.direct = row.direct.max(v);
        } else if let Some(v) = tok
            .strip_prefix("indirect=")
            .and_then(|s| s.parse::<u64>().ok())
        {
            row.indirect = row.indirect.max(v);
        } else if let Some(v) = tok
            .strip_prefix("submitted=")
            .and_then(|s| s.parse::<u64>().ok())
        {
            row.submitted = row.submitted.max(v);
        }
    }
    if let Some((_, after_first)) = body.split_once("first=[")
        && let Some((first, after_close)) = after_first.split_once(']')
    {
        if row.first.is_none()
            || (row.first.as_deref() == Some("not submitted yet") && first != "not submitted yet")
        {
            row.first = Some(first.to_owned());
        }
        if let Some((_, after_last)) = after_close.split_once("last=[")
            && let Some((last, _)) = after_last.split_once(']')
            && (row.last.is_none() || last != "not submitted yet")
        {
            row.last = Some(last.to_owned());
        }
    }
}

/// One parsed fault event from `[nyxia-veh]` or `[nyxia-kernel] worker_fault_recovery`.
/// Sources:
/// - `crates/nyxia-app/src/boot_cli/veh.rs:250-520,1150-1385`
/// - `crates/nyxia-hle/src/kernel/threads.rs:31-44`
#[derive(Debug, Clone, Default, Serialize)]
pub struct ParsedFault {
    pub line: u64,
    /// `"guest"`, `"host"`, `"reentrant"`, or `"worker_recovery"`.
    pub kind: String,
    pub exception_name: String,
    pub exception_code: Option<String>,
    pub rip: Option<String>,
    pub base: Option<String>,
    pub rva: Option<String>,
    pub tid: Option<u32>,
    pub guest_thread: Option<u64>,
    pub t_ms: Option<u64>,
    pub av_op: Option<String>,
    pub fault_addr: Option<String>,
    pub ms_since_present: Option<u64>,
    pub ms_since_present_line: Option<u64>,
    pub registers: BTreeMap<String, String>,
    pub tls: Option<String>,
    pub memory_inspection: Vec<String>,
    pub stack_frames: Vec<String>,
    pub siblings: Vec<String>,
    pub header_text: String,
    pub context_text: Option<String>,
}

/// Maximum line distance from a VEH fault header to attach an interleaved
/// `[nyxia-veh]   context` or `[nyxia-veh]   sibling` line.
const MAX_VEH_INTERLEAVE_SPAN: u64 = 200;

/// Maximum line gap from the previous VEH line of a fault to attach an
/// interleaved indented continuation line (`fault_mbi`, `stack[...]`, etc.).
const MAX_VEH_CONTINUATION_GAP: u64 = 64;

/// Summary classification of one `[nyxia-veh]` header line for fault counting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VehFaultKind {
    /// Guest fault (`is_breakpoint` is true for `0x80000003` / `BREAKPOINT`).
    Guest { is_breakpoint: bool },
    /// Host/external fault.
    Host,
}

/// Classify a `[nyxia-veh]` fault header line as a guest (optionally breakpoint)
/// or host fault, for tallying faults when `summary.json` is absent or truncated.
#[must_use]
pub fn classify_veh_fault_line(line: &str) -> Option<VehFaultKind> {
    let veh_rest = line.strip_prefix("[nyxia-veh] ")?;
    let fault = parse_veh_header(0, line, veh_rest)?;
    match fault.kind.as_str() {
        "guest" => {
            let is_breakpoint = fault
                .exception_code
                .as_deref()
                .is_some_and(|c| c.eq_ignore_ascii_case("0x80000003"))
                || fault
                    .exception_name
                    .eq_ignore_ascii_case("EXCEPTION_BREAKPOINT")
                || fault.exception_name.eq_ignore_ascii_case("BREAKPOINT");
            Some(VehFaultKind::Guest { is_breakpoint })
        }
        "host" => Some(VehFaultKind::Host),
        _ => None,
    }
}

/// Streaming parser for `[nyxia-veh]` blocks and `[nyxia-kernel] worker_fault_recovery`.
#[derive(Debug, Default)]
pub struct FaultParser {
    active_veh_idx: Option<usize>,
    active_veh_last_line: u64,
    pub faults: Vec<ParsedFault>,
}

impl FaultParser {
    /// Feed one line from `stderr.log`.
    pub fn feed(&mut self, line_no: u64, line: &str) {
        if let Some(veh_rest) = line.strip_prefix("[nyxia-veh] ") {
            if let Some(ctx_rest) = veh_rest.strip_prefix("  context ") {
                let mut ctx_tid: Option<u32> = None;
                let mut guest_thread: Option<u64> = None;
                let mut ms_since_present: Option<u64> = None;
                for tok in ctx_rest.split_whitespace() {
                    if let Some(v) = tok.strip_prefix("tid=").and_then(|s| s.parse::<u32>().ok()) {
                        ctx_tid = Some(v);
                    } else if let Some(v) = tok
                        .strip_prefix("guest_thread=")
                        .and_then(|s| s.parse::<u64>().ok())
                    {
                        guest_thread = Some(v);
                    } else if let Some(v) = tok.strip_prefix("ms_since_present=")
                        && v != "none"
                        && let Ok(ms) = v.parse::<u64>()
                    {
                        ms_since_present = Some(ms);
                    }
                }
                if let Some(idx) = self.find_context_target(line_no, ctx_tid) {
                    let target = &mut self.faults[idx];
                    target.context_text = Some(line.to_owned());
                    if let Some(tid) = ctx_tid {
                        target.tid.get_or_insert(tid);
                    }
                    if let Some(gt) = guest_thread {
                        target.guest_thread = Some(gt);
                    }
                    if let Some(ms) = ms_since_present {
                        target.ms_since_present = Some(ms);
                        target.ms_since_present_line = Some(line_no);
                    }
                    self.active_veh_idx = Some(idx);
                    self.active_veh_last_line = line_no;
                }
                return;
            }
            if let Some(sib_rest) = veh_rest.strip_prefix("  sibling ") {
                if let Some(idx) = self.find_sibling_target(line_no) {
                    let target = &mut self.faults[idx];
                    if target.siblings.len() < 16 {
                        target.siblings.push(sib_rest.to_owned());
                    }
                    self.active_veh_idx = Some(idx);
                    self.active_veh_last_line = line_no;
                }
                return;
            }
            if let Some(fault) = parse_veh_header(line_no, line, veh_rest) {
                self.faults.push(fault);
                self.active_veh_idx = Some(self.faults.len() - 1);
                self.active_veh_last_line = line_no;
                return;
            }
        }

        // Indented continuation lines belong to the active `[nyxia-veh]` block,
        // tolerating unrelated interleaved log lines within a bounded gap.
        if let Some(indented) = line.strip_prefix("  ")
            && let Some(idx) = self.active_veh_idx
            && line_no.saturating_sub(self.active_veh_last_line) <= MAX_VEH_CONTINUATION_GAP
            && line_no.saturating_sub(self.faults[idx].line) <= MAX_VEH_INTERLEAVE_SPAN
        {
            let active = &mut self.faults[idx];
            if is_register_line(indented) {
                for tok in indented.split_whitespace() {
                    if let Some((reg, val)) = tok.split_once('=') {
                        active.registers.insert(reg.to_owned(), val.to_owned());
                    }
                }
                self.active_veh_last_line = line_no;
                return;
            }
            if indented.starts_with("tls ") {
                active.tls = Some(indented.to_owned());
                self.active_veh_last_line = line_no;
                return;
            }
            if indented.starts_with("stack[") {
                if active.stack_frames.len() < 24 {
                    active.stack_frames.push(indented.to_owned());
                }
                self.active_veh_last_line = line_no;
                return;
            }
            if is_veh_memory_inspection_line(indented) {
                if active.memory_inspection.len() < 24 {
                    active.memory_inspection.push(indented.to_owned());
                }
                self.active_veh_last_line = line_no;
                return;
            }
        }

        if let Some(wf) = parse_worker_fault_recovery(line_no, line) {
            self.faults.push(wf);
        }
    }

    /// Finish streaming (kept for caller symmetry; faults are recorded in-place).
    pub fn finish(&mut self) {}

    fn find_context_target(&self, line_no: u64, ctx_tid: Option<u32>) -> Option<usize> {
        if let Some(tid) = ctx_tid
            && let Some((idx, _)) = self.faults.iter().enumerate().rev().find(|(_, f)| {
                f.kind != "worker_recovery"
                    && f.context_text.is_none()
                    && f.tid == Some(tid)
                    && line_no.saturating_sub(f.line) <= MAX_VEH_INTERLEAVE_SPAN
            })
        {
            return Some(idx);
        }
        self.faults
            .iter()
            .enumerate()
            .rev()
            .find(|(_, f)| {
                f.kind != "worker_recovery"
                    && f.context_text.is_none()
                    && (ctx_tid.is_none() || f.tid.is_none())
                    && line_no.saturating_sub(f.line) <= MAX_VEH_INTERLEAVE_SPAN
            })
            .map(|(idx, _)| idx)
    }

    fn find_sibling_target(&self, line_no: u64) -> Option<usize> {
        if let Some(idx) = self.active_veh_idx
            && line_no.saturating_sub(self.active_veh_last_line) <= MAX_VEH_CONTINUATION_GAP
            && line_no.saturating_sub(self.faults[idx].line) <= MAX_VEH_INTERLEAVE_SPAN
        {
            return Some(idx);
        }
        self.faults
            .iter()
            .enumerate()
            .rev()
            .find(|(_, f)| {
                f.kind != "worker_recovery"
                    && line_no.saturating_sub(f.line) <= MAX_VEH_INTERLEAVE_SPAN
            })
            .map(|(idx, _)| idx)
    }
}

fn is_veh_memory_inspection_line(indented: &str) -> bool {
    indented.starts_with("fault_mbi ")
        || indented.starts_with("rip_mbi ")
        || indented.starts_with("ret0=")
        || indented.starts_with("rip_bytes=")
        || indented.starts_with("rax_mbi ")
        || indented.starts_with("rcx_mbi ")
        || indented.starts_with("fault_shadow_va ")
        || indented.starts_with("rax_shadow_va ")
        || indented.starts_with("rcx_shadow_va ")
        || indented.starts_with("rax_mem[")
        || indented.starts_with("rcx_mem[")
        || indented.starts_with("rdx_mem[")
}

fn is_register_line(indented: &str) -> bool {
    indented.starts_with("rax=0x")
        || indented.starts_with("rbp=0x")
        || indented.starts_with("r12=0x")
}

fn parse_veh_header(line_no: u64, full_line: &str, veh_rest: &str) -> Option<ParsedFault> {
    let (kind, after_kind) = if let Some(r) = veh_rest.strip_prefix("guest fault ") {
        ("guest", r)
    } else if let Some(r) = veh_rest.strip_prefix("host/external fault ") {
        ("host", r)
    } else if let Some(r) = veh_rest.strip_prefix("reentrant fault ") {
        ("reentrant", r)
    } else {
        return None;
    };

    let mut fault = ParsedFault {
        line: line_no,
        kind: kind.to_owned(),
        header_text: full_line.to_owned(),
        ..ParsedFault::default()
    };

    for tok in after_kind.split_whitespace() {
        if let Some(code_inner) = tok.strip_prefix("(0x").and_then(|s| s.strip_suffix(')')) {
            fault.exception_code = Some(format!("0x{code_inner}"));
            if fault.exception_name.is_empty()
                && let Ok(code) = u32::from_str_radix(code_inner, 16)
            {
                fault.exception_name = exception_name_from_code(code).to_owned();
            }
        } else if let Some(v) = tok.strip_prefix("rip=") {
            fault.rip = Some(v.to_owned());
        } else if let Some(v) = tok
            .strip_prefix("base=")
            .or_else(|| tok.strip_prefix("host_base="))
        {
            fault.base = Some(v.to_owned());
        } else if let Some(v) = tok
            .strip_prefix("rva=")
            .or_else(|| tok.strip_prefix("host_rva="))
        {
            fault.rva = Some(v.to_owned());
        } else if let Some(v) = tok.strip_prefix("tid=").and_then(|s| s.parse::<u32>().ok()) {
            fault.tid = Some(v);
        } else if let Some(v) = tok
            .strip_prefix("t_ms=")
            .and_then(|s| s.parse::<u64>().ok())
        {
            fault.t_ms = Some(v);
        } else if let Some(v) = tok.strip_prefix("av=") {
            fault.av_op = Some(v.to_owned());
        } else if let Some(v) = tok.strip_prefix("fault_addr=") {
            fault.fault_addr = Some(v.to_owned());
        } else if fault.exception_name.is_empty() && !tok.contains('=') && tok != "-" {
            fault.exception_name = tok.to_owned();
        }
    }
    if fault.exception_name.is_empty() {
        fault.exception_name = "UNKNOWN_EXCEPTION".to_owned();
    }
    Some(fault)
}

/// Parse `[nyxia-kernel] worker_fault_recovery t_ms=... tid=... code=0x... rva=...`.
/// Source: `crates/nyxia-hle/src/kernel/threads.rs:31-44`.
#[must_use]
pub fn parse_worker_fault_recovery(line_no: u64, line: &str) -> Option<ParsedFault> {
    let rest = line.strip_prefix("[nyxia-kernel] worker_fault_recovery ")?;
    let mut fault = ParsedFault {
        line: line_no,
        kind: "worker_recovery".to_owned(),
        header_text: line.to_owned(),
        ..ParsedFault::default()
    };
    for tok in rest.split_whitespace() {
        if let Some(v) = tok
            .strip_prefix("t_ms=")
            .and_then(|s| s.parse::<u64>().ok())
        {
            fault.t_ms = Some(v);
        } else if let Some(v) = tok.strip_prefix("tid=").and_then(|s| s.parse::<u32>().ok()) {
            fault.tid = Some(v);
        } else if let Some(v) = tok.strip_prefix("code=") {
            fault.exception_code = Some(v.to_owned());
            if let Some(hex) = v.strip_prefix("0x").or_else(|| v.strip_prefix("0X"))
                && let Ok(code) = u32::from_str_radix(hex, 16)
            {
                fault.exception_name = exception_name_from_code(code).to_owned();
            }
        } else if let Some(v) = tok.strip_prefix("rva=")
            && v != "unknown"
        {
            fault.rva = Some(v.to_owned());
        }
    }
    if fault.exception_name.is_empty() {
        fault.exception_name = "UNKNOWN_EXCEPTION".to_owned();
    }
    Some(fault)
}

/// One memory and video-memory time-series sample (in MiB).
/// Sources:
/// - `[nyxia-mem]` lines: `crates/nyxia-app/src/mem_ledger/fields.rs:55-80,207-509`
/// - `mem.csv`: external sampler CSV alongside `stderr.log`
#[derive(Debug, Clone, Default, Serialize)]
pub struct MemoryPoint {
    pub t_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub avail_ram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit_free_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_budget_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_allocated_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unexplained_mb: Option<f64>,
}

/// Parse one `[nyxia-mem] t_ms=<u64> ...` line.
/// Source: `crates/nyxia-app/src/mem_ledger/fields.rs:55-80`.
#[must_use]
pub fn parse_nyxia_mem(line: &str) -> Option<MemoryPoint> {
    let rest = line.strip_prefix("[nyxia-mem] ")?;
    let mut point = MemoryPoint::default();
    let mut got_t = false;
    for tok in rest.split_whitespace() {
        if let Some((k, v)) = tok.split_once('=') {
            match k {
                "t_ms" => {
                    point.t_ms = v.parse::<u64>().ok()?;
                    got_t = true;
                }
                "commit_mb" | "private_mb" => {
                    if let Some(n) = parse_finite_f64(v) {
                        point.commit_mb = Some(n);
                    }
                }
                "ram_mb" | "ws_mb" => {
                    if let Some(n) = parse_finite_f64(v) {
                        point.ram_mb = Some(n);
                    }
                }
                "sys_available_mb" => {
                    if let Some(n) = parse_finite_f64(v) {
                        point.avail_ram_mb = Some(n);
                    }
                }
                "commit_available_mb" => {
                    if let Some(n) = parse_finite_f64(v) {
                        point.commit_free_mb = Some(n);
                    }
                }
                "vram_mb" => {
                    if let Some(n) = parse_finite_f64(v) {
                        point.vram_mb = Some(n);
                    }
                }
                "vram_budget_mb" => {
                    if let Some(n) = parse_finite_f64(v) {
                        point.vram_budget_mb = Some(n);
                    }
                }
                "gpu_allocated_mb" => {
                    if let Some(n) = parse_finite_f64(v) {
                        point.gpu_allocated_mb = Some(n);
                    }
                }
                "unexplained_mb" => {
                    if let Some(n) = parse_finite_f64(v) {
                        point.unexplained_mb = Some(n);
                    }
                }
                _ => {}
            }
        }
    }
    got_t.then_some(point)
}

/// Column layout detected from the header line of `mem.csv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MemCsvFormat {
    /// Compact byte-unit header (`t,private,ws,avail_ram,commit_free`): `t` in
    /// seconds, process and system memory columns in bytes.
    CompactBytes,
    /// Explicit unit-suffixed header (e.g. `t_ms,commit_mb,ram_mb,vram_mb`).
    UnitSuffixed,
}

impl MemCsvFormat {
    /// Stable lowercase identifier matching serialized JSON.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CompactBytes => "compact_bytes",
            Self::UnitSuffixed => "unit_suffixed",
        }
    }

    /// Short human-readable label explaining the detected header layout.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::CompactBytes => {
                "compact_bytes (t in s; private, ws, avail_ram, commit_free in bytes)"
            }
            Self::UnitSuffixed => "unit_suffixed (explicit _ms/_s/_mb/_bytes columns)",
        }
    }
}

/// Result of reading a `mem.csv` file.
#[derive(Debug, Default)]
pub struct MemCsvLoad {
    pub format: Option<MemCsvFormat>,
    pub points: Vec<MemoryPoint>,
    pub skipped_rows: u64,
    pub stats: StreamStats,
}

#[derive(Debug, Default)]
struct CsvColumnMap {
    format: Option<MemCsvFormat>,
    t_ms: Option<usize>,
    t_s: Option<usize>,
    commit_mb: Option<usize>,
    commit_bytes: Option<usize>,
    ram_mb: Option<usize>,
    ram_bytes: Option<usize>,
    avail_ram_mb: Option<usize>,
    avail_ram_bytes: Option<usize>,
    commit_free_mb: Option<usize>,
    commit_free_bytes: Option<usize>,
    vram_mb: Option<usize>,
    vram_bytes: Option<usize>,
    vram_budget_mb: Option<usize>,
    vram_budget_bytes: Option<usize>,
    gpu_allocated_mb: Option<usize>,
    gpu_allocated_bytes: Option<usize>,
    unexplained_mb: Option<usize>,
    unexplained_bytes: Option<usize>,
}

impl CsvColumnMap {
    fn from_header(header: &str) -> Self {
        let mut map = Self::default();
        let mut compact_hits = 0usize;
        let mut unit_hits = 0usize;
        for (idx, raw) in header.split(',').enumerate() {
            let col = raw
                .trim()
                .trim_start_matches('\u{feff}')
                .to_ascii_lowercase();
            match col.as_str() {
                // Compact byte-unit form: `t,private,ws,avail_ram,commit_free`
                "t" => {
                    map.t_s = Some(idx);
                    compact_hits += 1;
                }
                "private" => {
                    map.commit_bytes = Some(idx);
                    compact_hits += 1;
                }
                "ws" => {
                    map.ram_bytes = Some(idx);
                    compact_hits += 1;
                }
                "avail_ram" => {
                    map.avail_ram_bytes = Some(idx);
                    compact_hits += 1;
                }
                "commit_free" => {
                    map.commit_free_bytes = Some(idx);
                    compact_hits += 1;
                }
                // Explicit unit-suffixed form
                "t_ms" | "time_ms" | "elapsed_ms" | "ms" => {
                    map.t_ms = Some(idx);
                    unit_hits += 1;
                }
                "t_s" | "time_s" | "elapsed_s" | "seconds" | "sec" => {
                    map.t_s = Some(idx);
                    unit_hits += 1;
                }
                "commit_mb" | "commit_mib" | "private_mb" | "private_mib" => {
                    map.commit_mb = Some(idx);
                    unit_hits += 1;
                }
                "commit_bytes" | "private_bytes" => {
                    map.commit_bytes = Some(idx);
                    unit_hits += 1;
                }
                "ram_mb" | "ram_mib" | "ws_mb" | "ws_mib" | "working_set_mb"
                | "working_set_mib" | "rss_mb" | "rss_mib" => {
                    map.ram_mb = Some(idx);
                    unit_hits += 1;
                }
                "ram_bytes" | "ws_bytes" | "working_set_bytes" | "rss_bytes" => {
                    map.ram_bytes = Some(idx);
                    unit_hits += 1;
                }
                "avail_ram_mb" | "avail_ram_mib" => {
                    map.avail_ram_mb = Some(idx);
                    unit_hits += 1;
                }
                "avail_ram_bytes" => {
                    map.avail_ram_bytes = Some(idx);
                    unit_hits += 1;
                }
                "commit_free_mb" | "commit_free_mib" => {
                    map.commit_free_mb = Some(idx);
                    unit_hits += 1;
                }
                "commit_free_bytes" => {
                    map.commit_free_bytes = Some(idx);
                    unit_hits += 1;
                }
                "vram_mb" | "vram_mib" | "vram_usage_mb" | "vram_usage_mib" | "gpu_vram_mb" => {
                    map.vram_mb = Some(idx);
                    unit_hits += 1;
                }
                "vram_bytes" | "vram_usage_bytes" => {
                    map.vram_bytes = Some(idx);
                    unit_hits += 1;
                }
                "vram_budget_mb" | "vram_budget_mib" => {
                    map.vram_budget_mb = Some(idx);
                    unit_hits += 1;
                }
                "vram_budget_bytes" => {
                    map.vram_budget_bytes = Some(idx);
                    unit_hits += 1;
                }
                "gpu_allocated_mb" | "gpu_allocated_mib" | "gpu_mb" => {
                    map.gpu_allocated_mb = Some(idx);
                    unit_hits += 1;
                }
                "gpu_allocated_bytes" => {
                    map.gpu_allocated_bytes = Some(idx);
                    unit_hits += 1;
                }
                "unexplained_mb" | "unexplained_mib" => {
                    map.unexplained_mb = Some(idx);
                    unit_hits += 1;
                }
                "unexplained_bytes" => {
                    map.unexplained_bytes = Some(idx);
                    unit_hits += 1;
                }
                _ => {}
            }
        }
        if map.has_any_metric() {
            map.format = Some(if compact_hits > 0 && unit_hits == 0 {
                MemCsvFormat::CompactBytes
            } else {
                MemCsvFormat::UnitSuffixed
            });
        }
        map
    }

    fn has_any_metric(&self) -> bool {
        self.commit_mb.is_some()
            || self.commit_bytes.is_some()
            || self.ram_mb.is_some()
            || self.ram_bytes.is_some()
            || self.avail_ram_mb.is_some()
            || self.avail_ram_bytes.is_some()
            || self.commit_free_mb.is_some()
            || self.commit_free_bytes.is_some()
            || self.vram_mb.is_some()
            || self.vram_bytes.is_some()
            || self.gpu_allocated_mb.is_some()
            || self.gpu_allocated_bytes.is_some()
    }
}

/// Stream-parse a `mem.csv` file, tolerating non-UTF-8 bytes, truncated
/// trailing rows, and missing columns.
pub fn read_mem_csv(path: &Path) -> std::io::Result<MemCsvLoad> {
    let mut out = MemCsvLoad::default();
    let mut cols: Option<CsvColumnMap> = None;
    let mut row_index: u64 = 0;
    let mut last_point_line: Option<u64> = None;

    let stats = stream_lines(path, |line_no, line| {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return true;
        }
        if cols.is_none() {
            let parsed = CsvColumnMap::from_header(trimmed);
            if parsed.has_any_metric() {
                out.format = parsed.format;
                cols = Some(parsed);
                return true;
            }
        }
        let Some(map) = &cols else {
            out.skipped_rows = out.skipped_rows.saturating_add(1);
            return true;
        };
        let fields: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        let get_f64 = |opt: Option<usize>| -> Option<f64> {
            let s = *fields.get(opt?)?;
            if s.is_empty() {
                return None;
            }
            parse_finite_f64(s)
        };
        let t_ms = if let Some(v) = get_f64(map.t_ms) {
            v.max(0.0).round() as u64
        } else if let Some(v) = get_f64(map.t_s) {
            (v.max(0.0) * 1000.0).round() as u64
        } else {
            row_index.saturating_mul(1000)
        };
        let bytes_to_mb = |b: f64| b / (1024.0 * 1024.0);
        let commit_mb =
            get_f64(map.commit_mb).or_else(|| get_f64(map.commit_bytes).map(bytes_to_mb));
        let ram_mb = get_f64(map.ram_mb).or_else(|| get_f64(map.ram_bytes).map(bytes_to_mb));
        let avail_ram_mb =
            get_f64(map.avail_ram_mb).or_else(|| get_f64(map.avail_ram_bytes).map(bytes_to_mb));
        let commit_free_mb =
            get_f64(map.commit_free_mb).or_else(|| get_f64(map.commit_free_bytes).map(bytes_to_mb));
        let vram_mb = get_f64(map.vram_mb).or_else(|| get_f64(map.vram_bytes).map(bytes_to_mb));
        let vram_budget_mb =
            get_f64(map.vram_budget_mb).or_else(|| get_f64(map.vram_budget_bytes).map(bytes_to_mb));
        let gpu_allocated_mb = get_f64(map.gpu_allocated_mb)
            .or_else(|| get_f64(map.gpu_allocated_bytes).map(bytes_to_mb));
        let unexplained_mb =
            get_f64(map.unexplained_mb).or_else(|| get_f64(map.unexplained_bytes).map(bytes_to_mb));

        if commit_mb.is_none()
            && ram_mb.is_none()
            && avail_ram_mb.is_none()
            && commit_free_mb.is_none()
            && vram_mb.is_none()
            && gpu_allocated_mb.is_none()
        {
            out.skipped_rows = out.skipped_rows.saturating_add(1);
            return true;
        }
        row_index = row_index.saturating_add(1);
        last_point_line = Some(line_no);
        out.points.push(MemoryPoint {
            t_ms,
            commit_mb,
            ram_mb,
            avail_ram_mb,
            commit_free_mb,
            vram_mb,
            vram_budget_mb,
            gpu_allocated_mb,
            unexplained_mb,
        });
        true
    })?;
    if stats.trailing_partial_line && last_point_line == Some(stats.lines_read) {
        out.points.pop();
        out.skipped_rows = out.skipped_rows.saturating_add(1);
    }
    out.stats = stats;
    Ok(out)
}

/// Extract a numeric `device_lost_submissions=<N>` value from a log line if present.
#[must_use]
pub fn parse_device_lost_submissions(line: &str) -> Option<u64> {
    let idx = line.find("device_lost_submissions=")?;
    let rest = &line[idx + "device_lost_submissions=".len()..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u64>().ok()
}

/// Parse `[nyxia-app] session stop reason=<reason> elapsed_ms=<ms>`.
/// Source: `crates/nyxia-app/src/runtime/launch.rs:1080`.
#[must_use]
pub fn parse_session_stop(line: &str) -> Option<(&str, Option<u64>)> {
    let rest = line.strip_prefix("[nyxia-app] session stop ")?;
    let mut reason: Option<&str> = None;
    let mut elapsed_ms: Option<u64> = None;
    for tok in rest.split_whitespace() {
        if let Some(v) = tok.strip_prefix("reason=") {
            reason = Some(v);
        } else if let Some(v) = tok
            .strip_prefix("elapsed_ms=")
            .and_then(|s| s.parse::<u64>().ok())
        {
            elapsed_ms = Some(v);
        }
    }
    reason.map(|r| (r, elapsed_ms))
}

/// Parse `[vk-fault]` informational vs real fault lines.
/// Source: Gantry Vulkan host (see `tools/regression/correctness.py:102-112,761-785`).
#[must_use]
pub fn is_vk_fault_informational(line: &str) -> bool {
    line.starts_with("[vk-fault]")
        && line.contains("VK_EXT_device_fault not enabled")
        && !line.contains("res=")
}

/// Extract pipeline/shader store log counters when `summary.json` is absent or
/// incomplete.
/// Sources:
/// - `[nyxia-app] pipeline_cache init ...`: `crates/nyxia-app/src/pipeline_cache/load.rs:74`
/// - `[nyxia-app] pipeline_cache checkpoint ...`: `crates/nyxia-app/src/pipeline_cache/checkpoint.rs:199`
/// - `[nyxia-app] shader_cache load/save/checkpoint ...`: `crates/nyxia-app/src/pipeline_cache/shader_cache.rs:50-100`
/// - `[nyxia-app] pipeline_usage load ...`: `crates/nyxia-app/src/pipeline_cache/usage_journal.rs:52`
#[derive(Debug, Clone, Default, Serialize)]
pub struct PipelineStoreLogCounters {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pipeline_cache_status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pipeline_cache_supplied_bytes: Option<u64>,
    pub pipeline_cache_checkpoints: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shader_cache_status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shader_cache_loaded_compiled: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shader_cache_hits: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shader_cache_misses: Option<u64>,
    pub shader_cache_checkpoints: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pipeline_usage_entries: Option<u64>,
    pub shader_modules_moved_out: u64,
}

impl PipelineStoreLogCounters {
    /// Update counters from one `stderr.log` line.
    pub fn feed(&mut self, line: &str) {
        if let Some(rest) = line.strip_prefix("[nyxia-app] pipeline_cache init ") {
            for tok in rest.split_whitespace() {
                if let Some(v) = tok.strip_prefix("status=") {
                    self.pipeline_cache_status = Some(v.to_owned());
                } else if let Some(v) = tok
                    .strip_prefix("supplied_bytes=")
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    self.pipeline_cache_supplied_bytes = Some(v);
                }
            }
        } else if line.starts_with("[nyxia-app] pipeline_cache checkpoint bytes=") {
            self.pipeline_cache_checkpoints = self.pipeline_cache_checkpoints.saturating_add(1);
        } else if let Some(rest) = line.strip_prefix("[nyxia-app] shader_cache load ") {
            for tok in rest.split_whitespace() {
                if let Some(v) = tok.strip_prefix("status=") {
                    self.shader_cache_status = Some(v.to_owned());
                } else if let Some(v) = tok
                    .strip_prefix("compiled=")
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    self.shader_cache_loaded_compiled = Some(v);
                }
            }
        } else if let Some(rest) = line
            .strip_prefix("[nyxia-app] shader_cache save ")
            .or_else(|| line.strip_prefix("[nyxia-app] shader_cache checkpoint "))
        {
            if line.starts_with("[nyxia-app] shader_cache checkpoint ") {
                self.shader_cache_checkpoints = self.shader_cache_checkpoints.saturating_add(1);
            }
            for tok in rest.split_whitespace() {
                if let Some(v) = tok
                    .strip_prefix("hits=")
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    self.shader_cache_hits = Some(v);
                } else if let Some(v) = tok
                    .strip_prefix("misses=")
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    self.shader_cache_misses = Some(v);
                }
            }
        } else if let Some(rest) = line.strip_prefix("[nyxia-app] pipeline_usage load ") {
            for tok in rest.split_whitespace() {
                if let Some(v) = tok
                    .strip_prefix("entries=")
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    self.pipeline_usage_entries = Some(v);
                }
            }
        } else if let Some(rest) = line.strip_prefix("[nyxia-shader-cache] moved_out ") {
            for tok in rest.split_whitespace() {
                if let Some(v) = tok
                    .strip_prefix("modules=")
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    self.shader_modules_moved_out = self.shader_modules_moved_out.saturating_add(v);
                }
            }
        }
    }
}
