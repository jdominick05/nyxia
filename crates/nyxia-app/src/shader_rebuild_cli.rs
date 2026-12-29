//! CLI adapter for the offline shader cache rebuild (`--rebuild-shader-cache`).
//!
//! The engine lives in [`nyxia_d3d12::shader_capture`]; this module renders its result as text
//! and as privacy-safe JSON (counts, digests and translator reasons only) and compares it with
//! an earlier JSON report.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

mod pipelines;

use anyhow::{Context, Result, bail};
use nyxia_d3d12::shader_capture::{
    PipelineReplayOptions, RebuildEntry, RebuildOptions, RebuildReport, RebuildStatus,
    RebuildVariants, UNTRANSLATED_VA, rebuild_shader_cache,
};
use serde::{Deserialize, Serialize};

use crate::dxil_scan_cli::{probe_spirv_val, run_spirv_val_on_words, write_file_atomically};

const REPORT_KIND: &str = "nyxia.shader-rebuild";
const REPORT_SCHEMA_VERSION: u32 = 1;
/// Entries listed per section of the text report; the JSON report lists everything.
const TEXT_LIST_LIMIT: usize = 20;
/// Entries in the slowest and largest tables.
const TOP_LIMIT: usize = 20;

/// Extra variants selectable with `--variants`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum VariantArg {
    /// Software BVH telemetry both off and on.
    Telemetry,
    /// Both software BVH float modes.
    BvhFloat,
}

/// Arguments of one `--rebuild-shader-cache` run.
#[derive(Debug, Default)]
pub(crate) struct RebuildCliOptions<'a> {
    pub(crate) output: Option<&'a Path>,
    pub(crate) overwrite: bool,
    pub(crate) jobs: usize,
    pub(crate) variants: &'a [VariantArg],
    pub(crate) spirv_val: bool,
    pub(crate) require_va_translated: bool,
    pub(crate) json_report: Option<&'a Path>,
    pub(crate) baseline_json: Option<&'a Path>,
    pub(crate) only: &'a [String],
    pub(crate) max_words: Option<u64>,
    pub(crate) pipelines: Option<PipelineReplayOptions>,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
struct CountsJson {
    total: u64,
    compiled: u64,
    failed: u64,
    over_budget: u64,
    panicked: u64,
    invalid: u64,
}

impl CountsJson {
    fn add(&mut self, entry: &RebuildEntry) {
        self.add_outcome(entry.status, entry.invalid.is_some());
    }

    fn add_outcome(&mut self, status: RebuildStatus, invalid: bool) {
        self.total += 1;
        match status {
            RebuildStatus::Compiled => self.compiled += 1,
            RebuildStatus::OverBudget => self.over_budget += 1,
            RebuildStatus::Failed => self.failed += 1,
            RebuildStatus::Panicked => self.panicked += 1,
        }
        self.invalid += u64::from(invalid);
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
struct CaptureJson {
    inputs: u64,
    refusals: u64,
    inputs_without_bytes: u64,
    refusals_without_bytes: u64,
    pipelines_without_bytes: u64,
    segments_with_statistics: u64,
    damaged_segments: u64,
    unread_bytes: u64,
    unverified_drops: u64,
    /// `yes`, `no` or `unverified`.
    complete: String,
    incomplete_reasons: Vec<String>,
    unverified_reasons: Vec<String>,
    pipelines: u64,
    segments: u64,
    corrupt_records: u64,
    truncated_segments: u64,
    unreadable_segments: u64,
    unreadable_inputs: u64,
    dropped_queue: u64,
    dropped_disk_limit: u64,
    write_errors: u64,
    inputs_missing: u64,
    dropped_pipelines: u64,
    untranslated_pipeline_shaders: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct CacheJson {
    entries: u64,
    bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct EntryJson {
    id: String,
    variant: bool,
    shader: String,
    captured_reason: Option<String>,
    bucket: String,
    stage: String,
    cache_key: String,
    status: String,
    max_words: u64,
    words: u64,
    spirv_digest: Option<String>,
    interface_digest: Option<String>,
    reason: Option<String>,
    micros: u64,
    invalid: Option<String>,
}

impl EntryJson {
    fn passes(&self) -> bool {
        self.status == RebuildStatus::Compiled.as_str() && self.invalid.is_none()
    }

    fn compiled(&self) -> bool {
        self.status == RebuildStatus::Compiled.as_str()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct TopJson {
    id: String,
    bucket: String,
    words: u64,
    micros: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct ReportJson {
    kind: String,
    schema_version: u32,
    translator_fingerprint: String,
    compiler_epoch: u32,
    bvh_epoch: u32,
    capture: CaptureJson,
    env_mismatch_inputs: u64,
    key_mismatches: u64,
    totals: CountsJson,
    buckets: BTreeMap<String, CountsJson>,
    spirv_val: String,
    /// Modules this run handed to spirv-val.
    #[serde(default)]
    spirv_val_modules: u64,
    /// The keys that the captured pipelines ask for, when the run computed them.
    #[serde(default)]
    launch: Option<LaunchJson>,
    cache: Option<CacheJson>,
    cache_over_size_limit: bool,
    elapsed_ms: u64,
    translate_micros_total: u64,
    slowest: Vec<TopJson>,
    largest: Vec<TopJson>,
    entries: Vec<EntryJson>,
    /// Only with `--pipeline-shaders`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pipeline_shaders: Option<pipelines::PipelineShadersJson>,
}

/// Difference between an earlier report and this one, by input identity.
#[derive(Debug, Default, PartialEq, Eq)]
struct Comparison {
    newly_failing: Vec<String>,
    newly_passing: Vec<String>,
    changed_size: Vec<(String, u64, u64)>,
    changed_spirv: Vec<String>,
    changed_interface: Vec<String>,
    added: u64,
    added_failing: u64,
    removed: u64,
    /// Captured inputs that compiled in the baseline and are not in this run at all.
    missing: Vec<String>,
    /// Inputs per `(bucket, state before, state now)` whose state differs.
    status_changes: BTreeMap<(String, String, String), u64>,
    /// What spirv-val did then and now, when not the same.
    validator_differs: Option<(String, String)>,
    /// Outputs of inputs that compiled both times, by bucket.
    digests: BTreeMap<String, DigestCounts>,
}

impl Comparison {
    /// Inputs that compiled before and no longer do.
    fn lost(&self) -> usize {
        self.newly_failing.len() + self.missing.len()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DigestCounts {
    compared: u64,
    spirv_changed: u64,
    size_changed: u64,
    interface_changed: u64,
}

/// The status of an entry, with a compiled module the validator rejected told apart.
fn state(e: &EntryJson) -> String {
    if e.compiled() && !e.passes() {
        "invalid".to_owned()
    } else {
        e.status.clone()
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut out, byte| {
        let _ = write!(out, "{byte:02x}");
        out
    })
}

fn stage_name(entry: &RebuildEntry) -> String {
    format!("{:?}", entry.stage).to_ascii_lowercase()
}

fn top(entries: &[EntryJson], rank: impl Fn(&EntryJson) -> u64) -> Vec<TopJson> {
    let mut ranked: Vec<&EntryJson> = entries.iter().filter(|e| rank(e) > 0).collect();
    ranked.sort_by(|a, b| rank(b).cmp(&rank(a)).then_with(|| a.id.cmp(&b.id)));
    ranked
        .into_iter()
        .take(TOP_LIMIT)
        .map(|e| TopJson {
            id: e.id.clone(),
            bucket: e.bucket.clone(),
            words: e.words,
            micros: e.micros,
        })
        .collect()
}

fn to_json(report: &RebuildReport, spirv_val: &str) -> ReportJson {
    let mut totals = CountsJson::default();
    let mut buckets: BTreeMap<String, CountsJson> = BTreeMap::new();
    let entries: Vec<EntryJson> = report
        .entries
        .iter()
        .map(|entry| {
            totals.add(entry);
            buckets
                .entry(entry.bucket.as_str().to_owned())
                .or_default()
                .add(entry);
            EntryJson {
                id: hex(&entry.id),
                variant: entry.variant,
                shader: hex(&entry.shader_digest),
                captured_reason: entry.captured_reason.clone(),
                bucket: entry.bucket.as_str().to_owned(),
                stage: stage_name(entry),
                cache_key: hex(&entry.cache_digest),
                status: entry.status.as_str().to_owned(),
                max_words: entry.max_words,
                words: entry.words,
                spirv_digest: entry.spirv_digest.map(|d| hex(&d)),
                interface_digest: entry.interface_digest.map(|d| hex(&d)),
                reason: entry.reason.clone(),
                micros: entry.micros,
                invalid: entry.invalid.map(str::to_owned),
            }
        })
        .collect();
    let capture = report.capture;
    ReportJson {
        kind: REPORT_KIND.to_owned(),
        schema_version: REPORT_SCHEMA_VERSION,
        translator_fingerprint: hex(
            &nyxia_d3d12::shader_disk_cache::SHADER_CACHE_TRANSLATOR_FINGERPRINT,
        ),
        compiler_epoch: nyxia_d3d12::shader_capture::COMPILER_EPOCH,
        bvh_epoch: nyxia_d3d12::shader_capture::BVH_EPOCH,
        capture: CaptureJson {
            inputs: capture.inputs,
            refusals: capture.refusals,
            inputs_without_bytes: capture.inputs_without_bytes,
            refusals_without_bytes: capture.refusals_without_bytes,
            pipelines_without_bytes: capture.pipelines_without_bytes,
            segments_with_statistics: capture.segments_with_statistics,
            damaged_segments: capture.damaged_segments,
            unread_bytes: capture.unread_bytes,
            unverified_drops: capture.unverified_drops,
            complete: match (
                capture.incomplete_reasons().is_empty(),
                capture.unverified_reasons().is_empty(),
            ) {
                (false, _) => "no",
                (true, false) => "unverified",
                (true, true) => "yes",
            }
            .to_owned(),
            incomplete_reasons: capture.incomplete_reasons(),
            unverified_reasons: capture.unverified_reasons(),
            pipelines: capture.pipelines,
            segments: capture.segments,
            corrupt_records: capture.corrupt_records,
            truncated_segments: capture.truncated_segments,
            unreadable_segments: capture.unreadable_segments,
            unreadable_inputs: capture.unreadable_inputs,
            dropped_queue: capture.dropped_queue,
            dropped_disk_limit: capture.dropped_disk_limit,
            write_errors: capture.write_errors,
            inputs_missing: capture.inputs_missing,
            dropped_pipelines: capture.dropped_pipelines,
            untranslated_pipeline_shaders: capture.untranslated_pipeline_shaders,
        },
        env_mismatch_inputs: report.env_mismatch_inputs,
        key_mismatches: report.key_mismatches,
        totals,
        buckets,
        spirv_val: spirv_val.to_owned(),
        spirv_val_modules: 0,
        launch: report.launch.as_ref().map(|l| LaunchJson {
            pipelines: l.pipelines,
            added: l.added,
            not_asked: l.not_asked.iter().map(|id| hex(id)).collect(),
            checked: l.checked,
            missing: l.missing,
            absent_variants: l.absent_variants,
        }),
        cache: report.cache.map(|c| CacheJson {
            entries: c.entries,
            bytes: c.bytes,
        }),
        cache_over_size_limit: report.cache_over_size_limit,
        elapsed_ms: report.elapsed_ms,
        translate_micros_total: entries.iter().map(|e| e.micros).sum(),
        slowest: top(&entries, |e| e.micros),
        largest: top(&entries, |e| e.words),
        entries,
        pipeline_shaders: report.pipelines.as_ref().map(pipelines::to_json),
    }
}

fn compare(baseline: &ReportJson, current: &ReportJson) -> Comparison {
    let mut before: BTreeMap<&str, &EntryJson> = baseline
        .entries
        .iter()
        .map(|e| (e.id.as_str(), e))
        .collect();
    let mut out = Comparison::default();
    if baseline.spirv_val != current.spirv_val {
        out.validator_differs = Some((baseline.spirv_val.clone(), current.spirv_val.clone()));
    }
    for now in &current.entries {
        let Some(then) = before.remove(now.id.as_str()) else {
            out.added += 1;
            out.added_failing += u64::from(!now.passes());
            continue;
        };
        // A validator verdict only counts when both runs ran it.
        let validated = baseline.spirv_val == "ran" && current.spirv_val == "ran";
        let good = |e: &EntryJson| e.compiled() && (!validated || e.passes());
        if then.compiled() && (!now.compiled() || (good(then) && !good(now))) {
            out.newly_failing.push(now.id.clone());
        } else if !good(then) && good(now) {
            out.newly_passing.push(now.id.clone());
        }
        if state(then) != state(now) {
            *out.status_changes
                .entry((now.bucket.clone(), state(then), state(now)))
                .or_default() += 1;
        }
        if then.compiled() && now.compiled() {
            let digests = out.digests.entry(now.bucket.clone()).or_default();
            digests.compared += 1;
            if then.words != now.words {
                digests.size_changed += 1;
                out.changed_size
                    .push((now.id.clone(), then.words, now.words));
            }
            if then.spirv_digest != now.spirv_digest {
                digests.spirv_changed += 1;
                out.changed_spirv.push(now.id.clone());
            }
            if then.interface_digest != now.interface_digest {
                digests.interface_changed += 1;
                out.changed_interface.push(now.id.clone());
            }
        }
    }
    out.removed = before.len() as u64;
    for then in before.into_values() {
        // A variant is only there when it was asked for.
        if then.compiled() && !then.variant {
            *out.status_changes
                .entry((then.bucket.clone(), state(then), "missing".to_owned()))
                .or_default() += 1;
            out.missing.push(then.id.clone());
        }
    }
    out
}

fn load_report(path: &Path) -> Result<ReportJson> {
    #[derive(Deserialize)]
    struct Header {
        kind: Option<String>,
        schema_version: Option<u32>,
    }
    let text = fs::read_to_string(path).context("read the baseline report")?;
    let header: Header = serde_json::from_str(&text).context("parse the baseline report")?;
    if header.kind.as_deref() != Some(REPORT_KIND)
        || header.schema_version != Some(REPORT_SCHEMA_VERSION)
    {
        bail!(
            "the baseline is not a schema v{REPORT_SCHEMA_VERSION} --rebuild-shader-cache report"
        );
    }
    serde_json::from_str(&text).context("parse the baseline report")
}

fn short(id: &str) -> &str {
    id.get(..16).unwrap_or(id)
}

fn list<T>(out: &mut String, items: &[T], line: impl Fn(&T) -> String) {
    for item in items.iter().take(TEXT_LIST_LIMIT) {
        let _ = writeln!(out, "  {}", line(item));
    }
    if items.len() > TEXT_LIST_LIMIT {
        let _ = writeln!(out, "  ... {} more", items.len() - TEXT_LIST_LIMIT);
    }
}

fn counts_line(c: &CountsJson) -> String {
    format!(
        "total={} compiled={} failed={} over_budget={} panicked={} invalid={}",
        c.total, c.compiled, c.failed, c.over_budget, c.panicked, c.invalid
    )
}

/// What the capture folder holds and whether that is everything it speaks of.
fn render_capture(out: &mut String, c: &CaptureJson) {
    let _ = writeln!(
        out,
        "Capture: inputs={} refusals={} pipelines={} segments={}",
        c.inputs, c.refusals, c.pipelines, c.segments
    );
    let _ = writeln!(
        out,
        "Records without their bytes: inputs={} refusals={} pipelines={}",
        c.inputs_without_bytes, c.refusals_without_bytes, c.pipelines_without_bytes
    );
    let _ = writeln!(
        out,
        "Segments ending in a torn record: {} (the record being written when the process stopped \
         is lost)",
        c.truncated_segments
    );
    let unclosed = c.segments.saturating_sub(c.segments_with_statistics);
    let _ = writeln!(
        out,
        "Segments without statistics: {unclosed} (that process was stopped before it \
         could finish; what it still had queued is not counted)"
    );
    if c.damaged_segments > 0 {
        let _ = writeln!(
            out,
            "Damaged segments: {} ({} bytes not read)",
            c.damaged_segments, c.unread_bytes
        );
    }
    match c.complete.as_str() {
        "yes" => out.push_str("Capture complete: yes, for what was recorded\n"),
        "unverified" => {
            let _ = writeln!(
                out,
                "Capture complete: cannot be checked: {}",
                c.unverified_reasons.join("; ")
            );
        }
        _ => {
            let _ = writeln!(
                out,
                "Capture complete: NO: {}",
                c.incomplete_reasons
                    .iter()
                    .chain(&c.unverified_reasons)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("; ")
            );
        }
    }
}

fn render_text(report: &ReportJson) -> String {
    let c = &report.capture;
    let mut out = String::from("Offline shader rebuild\n");
    render_capture(&mut out, c);
    let _ = writeln!(
        out,
        "Capture losses: dropped_queue={} dropped_disk_limit={} write_errors={} \
         inputs_missing={} unreadable_inputs={} corrupt_records={} truncated_segments={} \
         unreadable_segments={}",
        c.dropped_queue,
        c.dropped_disk_limit,
        c.write_errors,
        c.inputs_missing,
        c.unreadable_inputs,
        c.corrupt_records,
        c.truncated_segments,
        c.unreadable_segments,
    );
    if c.dropped_pipelines > 0 || c.untranslated_pipeline_shaders > 0 {
        let _ = writeln!(
            out,
            "Pipelines: dropped={} shaders_never_translated={} (no options known, not rebuilt)",
            c.dropped_pipelines, c.untranslated_pipeline_shaders
        );
    }
    let _ = writeln!(out, "Translated: {}", counts_line(&report.totals));
    for (bucket, counts) in &report.buckets {
        let _ = writeln!(out, "  {bucket}: {}", counts_line(counts));
    }
    if report.env_mismatch_inputs > 0 {
        let _ = writeln!(
            out,
            "Skipped: {} inputs captured with a different NYXIA_FORCE_BVH_STUB state",
            report.env_mismatch_inputs
        );
    }
    if report.key_mismatches > 0 {
        let _ = writeln!(
            out,
            "ERROR: {} inputs captured by this build recompute a different cache key",
            report.key_mismatches
        );
    }
    let failures: Vec<&EntryJson> = report.entries.iter().filter(|e| !e.passes()).collect();
    if !failures.is_empty() {
        out.push_str("Failures:\n");
        list(&mut out, &failures, |e| {
            let what = match (&e.reason, &e.invalid) {
                (Some(reason), _) => reason.clone(),
                (None, Some(category)) => format!("spirv-val: {category}"),
                (None, None) => format!("words={} budget={}", e.words, e.max_words),
            };
            format!(
                "{} {} {} {}: {what}",
                short(&e.id),
                e.bucket,
                e.stage,
                e.status
            )
        });
    }
    let top_line = |t: &TopJson| {
        format!(
            "{} {} words={} micros={}",
            short(&t.id),
            t.bucket,
            t.words,
            t.micros
        )
    };
    out.push_str("Slowest:\n");
    list(&mut out, &report.slowest, top_line);
    out.push_str("Largest:\n");
    list(&mut out, &report.largest, top_line);
    if let Some(section) = &report.pipeline_shaders {
        pipelines::render(&mut out, section);
    }
    let _ = writeln!(
        out,
        "spirv-val: {} ({} modules checked)",
        report.spirv_val, report.spirv_val_modules
    );
    if let Some(l) = &report.launch {
        let _ = writeln!(
            out,
            "launch keys: pipelines={} inputs_added={} captured_not_asked={} looked_up={} \
             missing={} absent_unrequested_variants={}",
            l.pipelines,
            l.added,
            l.not_asked.len(),
            l.checked,
            l.missing
                .map_or_else(|| "no cache".to_owned(), |m| m.to_string()),
            l.absent_variants
        );
    }
    match &report.cache {
        Some(cache) => {
            let _ = writeln!(
                out,
                "Cache written: entries={} bytes={}",
                cache.entries, cache.bytes
            );
        }
        None if report.cache_over_size_limit => {
            out.push_str("Cache NOT written: it exceeds the shader cache size limit\n");
        }
        None => out.push_str("Cache not written\n"),
    }
    let _ = writeln!(
        out,
        "Time: {} ms wall, {} ms translating",
        report.elapsed_ms,
        report.translate_micros_total / 1000
    );
    out
}

fn render_comparison(c: &Comparison) -> String {
    let mut out = String::from("Compared with the baseline:\n");
    if let Some((before, now)) = &c.validator_differs {
        let _ = writeln!(
            out,
            "  note: spirv-val was \"{before}\" then and is \"{now}\" now, so its verdicts do not gate"
        );
    }
    let _ = writeln!(
        out,
        "  no_longer_compiling={} newly_compiling={} added={} (failing={}) removed={}",
        c.lost(),
        c.newly_passing.len(),
        c.added,
        c.added_failing,
        c.removed,
    );
    if c.status_changes.is_empty() {
        out.push_str("Status changes: none\n");
    } else {
        out.push_str("Status changes:\n");
        let _ = writeln!(
            out,
            "  {:<10} {:<12} {:<12} {:>6}",
            "bucket", "before", "now", "inputs"
        );
        for ((bucket, before, now), count) in &c.status_changes {
            let _ = writeln!(out, "  {bucket:<10} {before:<12} {now:<12} {count:>6}");
        }
    }
    out.push_str("Outputs of inputs compiled both times:\n");
    let _ = writeln!(
        out,
        "  {:<10} {:>8} {:>13} {:>12} {:>17}",
        "bucket", "compared", "spirv_changed", "size_changed", "interface_changed"
    );
    let mut total = DigestCounts::default();
    let row = |out: &mut String, name: &str, d: &DigestCounts| {
        let _ = writeln!(
            out,
            "  {name:<10} {:>8} {:>13} {:>12} {:>17}",
            d.compared, d.spirv_changed, d.size_changed, d.interface_changed
        );
    };
    for (bucket, d) in &c.digests {
        total.compared += d.compared;
        total.spirv_changed += d.spirv_changed;
        total.size_changed += d.size_changed;
        total.interface_changed += d.interface_changed;
        row(&mut out, bucket, d);
    }
    row(&mut out, "total", &total);
    if c.lost() > 0 {
        out.push_str("No longer compiling:\n");
        let lost: Vec<&String> = c.newly_failing.iter().chain(&c.missing).collect();
        list(&mut out, &lost, |id| short(id).to_owned());
    }
    if !c.newly_passing.is_empty() {
        out.push_str("Newly compiling:\n");
        list(&mut out, &c.newly_passing, |id| short(id).to_owned());
    }
    if !c.changed_size.is_empty() {
        out.push_str("Changed size:\n");
        list(&mut out, &c.changed_size, |(id, then, now)| {
            format!("{} {then} -> {now} words", short(id))
        });
    }
    if !c.changed_interface.is_empty() {
        out.push_str(
            "Note: a changed stage interface can make a launch request paired-stage keys that \
             the capture does not hold; those translate at first use.\n",
        );
    }
    out
}

/// Everything known about the selected inputs, for debugging a failure offline.
fn render_selected(report: &RebuildReport) -> String {
    let mut out = String::from("Selected:\n");
    for e in &report.entries {
        let _ = writeln!(
            out,
            "shader={} input={} bucket={} stage={}{}",
            hex(&e.shader_digest),
            hex(&e.id),
            e.bucket.as_str(),
            stage_name(e),
            if e.variant { " (variant)" } else { "" },
        );
        let _ = writeln!(
            out,
            "  status={} words={} budget={}",
            e.status.as_str(),
            e.words,
            e.max_words
        );
        if let Some(reason) = &e.reason {
            let _ = writeln!(out, "  reason: {reason}");
        }
        if let Some(reason) = &e.captured_reason {
            let _ = writeln!(out, "  at launch: {reason}");
        }
        if let Some(category) = e.invalid {
            let _ = writeln!(out, "  spirv-val: {category}");
        }
        for line in &e.window {
            let _ = writeln!(out, "    {line}");
        }
    }
    out
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct LaunchJson {
    pipelines: u64,
    added: u64,
    /// Identities of captured inputs that the pipelines no longer ask for.
    not_asked: Vec<String>,
    checked: u64,
    missing: Option<u64>,
    /// Keys of compute variants that were not asked for and are not in the cache.
    #[serde(default)]
    absent_variants: u64,
}

/// Modules this process handed to spirv-val.
static SPIRV_VAL_MODULES: AtomicU64 = AtomicU64::new(0);

fn counted_spirv_val(words: &[u32]) -> Option<&'static str> {
    SPIRV_VAL_MODULES.fetch_add(1, Ordering::Relaxed);
    run_spirv_val_on_words(words)
}

/// Compiled modules, of inputs and of pipeline requests, that keep a guest address.
fn untranslated(json: &ReportJson) -> usize {
    let marked = |invalid: &Option<String>| invalid.as_deref() == Some(UNTRANSLATED_VA);
    let requests = json.pipeline_shaders.iter().flat_map(|p| &p.requests);
    json.entries.iter().filter(|e| marked(&e.invalid)).count()
        + requests.filter(|r| marked(&r.invalid)).count()
}

/// Translate every input captured in `dir`, report, and optionally write the shader cache.
pub(crate) fn run_shader_rebuild_cli(dir: &Path, cli: &RebuildCliOptions<'_>) -> Result<()> {
    // Load the baseline first so a bad path or schema fails before the translation.
    let baseline = cli.baseline_json.map(load_report).transpose()?;
    let val_available = cli.spirv_val && probe_spirv_val();
    let spirv_val = match (cli.spirv_val, val_available) {
        (false, _) => "not requested",
        (true, false) => "unavailable",
        (true, true) => "ran",
    };
    let nothing_lost = |report: &RebuildReport| {
        let json = to_json(report, spirv_val);
        untranslated(&json) == 0
            && baseline
                .as_ref()
                .is_none_or(|base| compare(base, &json).lost() == 0)
    };
    let checked_before = SPIRV_VAL_MODULES.load(Ordering::Relaxed);
    let options = RebuildOptions {
        jobs: cli.jobs,
        variants: RebuildVariants {
            telemetry: cli.variants.contains(&VariantArg::Telemetry),
            bvh_float_mode: cli.variants.contains(&VariantArg::BvhFloat),
        },
        output: cli.output,
        overwrite: cli.overwrite,
        validator: if val_available {
            Some(&counted_spirv_val)
        } else {
            None
        },
        require_va_translated: cli.require_va_translated,
        only: cli.only,
        max_words: cli.max_words,
        accept: Some(&nothing_lost),
        pipelines: cli.pipelines,
    };
    let report = rebuild_shader_cache(dir, &options)?;
    let mut json = to_json(&report, spirv_val);
    json.spirv_val_modules = SPIRV_VAL_MODULES.load(Ordering::Relaxed) - checked_before;
    let mut text = render_text(&json);
    if !cli.only.is_empty() {
        text.push_str(&render_selected(&report));
        if let Some(replayed) = &report.pipelines {
            pipelines::render_selected(&mut text, replayed);
        }
    }
    let comparison = baseline.as_ref().map(|base| compare(base, &json));
    if let Some(comparison) = &comparison {
        text.push_str(&render_comparison(comparison));
    }
    if let Some(path) = cli.json_report {
        let mut bytes = serde_json::to_vec_pretty(&json)?;
        bytes.push(b'\n');
        write_file_atomically(path, &bytes)?;
    }
    crate::write_report_and_flush(io::stdout().lock(), &text)?;

    if json.key_mismatches > 0 {
        bail!(
            "shader rebuild: recomputed cache keys differ from the captured ones; no cache was \
             written"
        );
    }
    if json.env_mismatch_inputs > 0 {
        bail!(
            "shader rebuild: inputs were skipped and no cache was written; match the capture's \
             NYXIA_FORCE_BVH_STUB"
        );
    }
    if let Some(err) = &report.pipelines_error {
        bail!("shader rebuild: the captured pipelines could not be replayed: {err}");
    }
    if report
        .pipelines
        .as_ref()
        .is_some_and(|p| p.env_mismatch > 0)
    {
        bail!(
            "shader rebuild: compute pipelines were skipped; match the capture's \
             NYXIA_FORCE_BVH_STUB"
        );
    }
    let untranslated = untranslated(&json);
    if untranslated > 0 {
        bail!(
            "shader rebuild: {untranslated} modules leave a guest address untranslated; no cache \
             was written"
        );
    }
    if json.cache_over_size_limit {
        bail!("shader rebuild: the cache exceeds its size limit and was not written");
    }
    if let Some(comparison) = &comparison
        && comparison.lost() > 0
    {
        bail!(
            "shader rebuild: {} inputs that compiled before no longer do; no cache was written",
            comparison.lost()
        );
    }
    if cli.output.is_some() && json.cache.is_none() {
        bail!("shader rebuild: there was nothing to store and no cache was written");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use gantry_host_api::pipeline::ShaderStage;
    use nyxia_d3d12::ShaderCache;
    use nyxia_d3d12::shader_capture::{ShaderCapture, ShaderCaptureLimits};

    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "nyxia-shader-rebuild-cli-{label}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn rebuild_writes_a_cache_and_report_and_gates_on_new_failures() {
        let dir = temp_dir("gate");
        let captured = dir.join("captured");
        let capture =
            ShaderCapture::open(&captured, ShaderCaptureLimits::default()).expect("open capture");
        let mut live = ShaderCache::new();
        live.set_capture(Some(Arc::clone(&capture)));
        let good: Vec<u8> = [nyxia_d3d12::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        live.get_or_compile(&good, ShaderStage::Compute)
            .expect("passthrough");
        assert!(
            live.get_or_compile(b"not a shader", ShaderStage::Compute)
                .is_err()
        );
        assert_eq!(capture.flush().captured, 2);

        let out = dir.join("rebuilt.spvcache");
        let first = dir.join("first.json");
        let options = RebuildCliOptions {
            output: Some(&out),
            json_report: Some(&first),
            ..RebuildCliOptions::default()
        };
        // A failure alone is reported, not gated.
        run_shader_rebuild_cli(&captured, &options).expect("first run");
        let (loaded, _) = ShaderCache::load_from_path(&out);
        assert_eq!(loaded.len(), 2);
        let report = load_report(&first).expect("report");
        assert_eq!((report.totals.compiled, report.totals.failed), (1, 1));
        // The report is meant to be shared: it names neither the capture nor the output.
        let json = fs::read_to_string(&first).expect("json text");
        let private = dir
            .file_name()
            .expect("name")
            .to_string_lossy()
            .into_owned();
        assert!(!json.contains(&private), "{json}");
        assert_eq!(report.capture.inputs, 2);
        assert_eq!(report.capture.refusals, 1);
        assert_eq!(report.capture.complete, "yes", "{:?}", report.capture);
        let text = render_text(&report);
        for line in [
            "Capture: inputs=2 refusals=1 pipelines=0 segments=1",
            "Records without their bytes: inputs=0 refusals=0 pipelines=0",
            "Segments ending in a torn record: 0 ",
            "Segments without statistics: 0 ",
            "Capture complete: yes, for what was recorded",
        ] {
            assert!(text.contains(line), "missing {line:?} in {text}");
        }

        let against = |baseline: &Path| {
            run_shader_rebuild_cli(
                &captured,
                &RebuildCliOptions {
                    baseline_json: Some(baseline),
                    ..RebuildCliOptions::default()
                },
            )
        };
        against(&first).expect("unchanged");
        // The pipeline section is there only when asked for, and the gate does not read it.
        assert!(!json.contains("\"pipeline_shaders\""), "{json}");
        let with_pipelines = dir.join("pipelines.json");
        run_shader_rebuild_cli(
            &captured,
            &RebuildCliOptions {
                json_report: Some(&with_pipelines),
                baseline_json: Some(&first),
                pipelines: Some(PipelineReplayOptions::default()),
                ..RebuildCliOptions::default()
            },
        )
        .expect("with pipelines");
        let section = load_report(&with_pipelines).expect("report");
        assert_eq!(section.totals, report.totals);
        assert!(render_text(&section).contains("replayed=0 of 0"));
        assert!(!render_text(&report).contains("Pipeline shaders"));

        // The same report, claiming the failing input used to compile.
        let mut doctored = report.clone();
        for entry in &mut doctored.entries {
            entry.status = "compiled".to_owned();
            entry.words = 7;
        }
        let comparison = compare(&doctored, &report);
        assert_eq!(comparison.newly_failing.len(), 1);
        assert_eq!(comparison.changed_size.len(), 1);
        assert_eq!(compare(&report, &doctored).newly_passing.len(), 1);
        let table = render_comparison(&comparison);
        assert!(
            table.contains("no_longer_compiling=1 newly_compiling=0"),
            "{table}"
        );
        for row in [
            ["raw", "compiled", "failed", "1"].as_slice(),
            // compared, SPIR-V changed, size changed, interface changed
            &["total", "1", "0", "1", "0"],
        ] {
            assert!(
                table
                    .lines()
                    .any(|l| l.split_whitespace().eq(row.iter().copied())),
                "missing {row:?} in {table}"
            );
        }
        // An input that compiled before and is not in this run at all counts as lost too.
        let mut fewer = report.clone();
        fewer.entries.clear();
        let gone = compare(&report, &fewer);
        assert_eq!((gone.lost(), gone.missing.len()), (1, 1));
        assert!(render_comparison(&gone).contains("missing"));
        // A module the validator rejects gates only when both runs validated.
        let mut rejected = report.clone();
        let mut accepted = report.clone();
        for entry in &mut rejected.entries {
            entry.invalid = entry.compiled().then(|| "other".to_owned());
        }
        assert_eq!(compare(&accepted, &rejected).lost(), 0);
        assert!(render_comparison(&compare(&accepted, &rejected)).contains("invalid"));
        accepted.spirv_val = "ran".to_owned();
        rejected.spirv_val = "ran".to_owned();
        assert_eq!(compare(&accepted, &rejected).lost(), 1);
        assert_eq!(compare(&rejected, &accepted).newly_passing.len(), 1);
        rejected.spirv_val = "not requested".to_owned();
        assert!(render_comparison(&compare(&accepted, &rejected)).contains("do not gate"));
        // A variant that this run did not ask for is not a loss.
        let mut with_variant = report.clone();
        for entry in &mut with_variant.entries {
            entry.variant = true;
        }
        assert_eq!(compare(&with_variant, &fewer).lost(), 0);
        let doctored_path = dir.join("doctored.json");
        fs::write(&doctored_path, serde_json::to_vec(&doctored).expect("json")).expect("write");
        assert!(against(&doctored_path).is_err());

        // A rebuild that loses an input leaves the existing cache alone; an accepted one replaces it.
        let good_cache = fs::read(&out).expect("cache");
        fs::write(&out, b"an existing cache").expect("write");
        let replace = |baseline: &Path| {
            run_shader_rebuild_cli(
                &captured,
                &RebuildCliOptions {
                    output: Some(&out),
                    overwrite: true,
                    baseline_json: Some(baseline),
                    ..RebuildCliOptions::default()
                },
            )
        };
        let refused = replace(&doctored_path)
            .expect_err("lost an input")
            .to_string();
        assert!(refused.contains("no cache was written"), "{refused}");
        assert_eq!(fs::read(&out).expect("cache"), b"an existing cache");
        replace(&first).expect("unchanged");
        assert_eq!(fs::read(&out).expect("cache").len(), good_cache.len());

        // A baseline saved before the capture verdict was added still loads.
        let mut older = serde_json::to_value(&report).expect("value");
        older["capture"]
            .as_object_mut()
            .expect("capture")
            .retain(|key, _| key == "inputs" || key == "pipelines");
        let older_path = dir.join("older.json");
        fs::write(&older_path, serde_json::to_vec(&older).expect("json")).expect("write");
        against(&older_path).expect("older baseline");

        // A process killed while writing leaves a torn record and no statistics.
        let segment = fs::read_dir(&captured)
            .expect("list")
            .map(|e| e.expect("entry").path())
            .find(|p| p.extension().is_some_and(|e| e == "nyxcap"))
            .expect("segment");
        let bytes = fs::read(&segment).expect("read");
        let torn = captured.join("capture-torn.nyxcap");
        let mut header_and_tail = bytes[..52].to_vec();
        header_and_tail.extend_from_slice(b"NREC\x02\xff");
        fs::write(&torn, header_and_tail).expect("write");
        let after = dir.join("after.json");
        run_shader_rebuild_cli(
            &captured,
            &RebuildCliOptions {
                json_report: Some(&after),
                ..RebuildCliOptions::default()
            },
        )
        .expect("torn run");
        let text = render_text(&load_report(&after).expect("report"));
        for line in [
            "segments=2",
            "Segments ending in a torn record: 1 ",
            "Segments without statistics: 1 ",
            "Capture complete: yes, for what was recorded",
        ] {
            assert!(text.contains(line), "missing {line:?} in {text}");
        }

        // Another tool's report is refused before anything is translated.
        let foreign = dir.join("foreign.json");
        fs::write(&foreign, br#"{"schema_version":1}"#).expect("write");
        assert!(against(&foreign).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
