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

use anyhow::{Context, Result, bail};
use nyxia_d3d12::shader_capture::{
    RebuildEntry, RebuildOptions, RebuildReport, RebuildStatus, RebuildVariants,
    rebuild_shader_cache,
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
    pub(crate) json_report: Option<&'a Path>,
    pub(crate) baseline_json: Option<&'a Path>,
    pub(crate) only: &'a [String],
    pub(crate) max_words: Option<u64>,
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
        self.total += 1;
        match entry.status {
            RebuildStatus::Compiled => self.compiled += 1,
            RebuildStatus::OverBudget => self.over_budget += 1,
            RebuildStatus::Failed => self.failed += 1,
            RebuildStatus::Panicked => self.panicked += 1,
        }
        self.invalid += u64::from(entry.invalid.is_some());
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
struct CaptureJson {
    inputs: u64,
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
    cache: Option<CacheJson>,
    cache_over_size_limit: bool,
    elapsed_ms: u64,
    translate_micros_total: u64,
    slowest: Vec<TopJson>,
    largest: Vec<TopJson>,
    entries: Vec<EntryJson>,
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
    }
}

fn compare(baseline: &ReportJson, current: &ReportJson) -> Comparison {
    let mut before: BTreeMap<&str, &EntryJson> = baseline
        .entries
        .iter()
        .map(|e| (e.id.as_str(), e))
        .collect();
    let mut out = Comparison::default();
    for now in &current.entries {
        let Some(then) = before.remove(now.id.as_str()) else {
            out.added += 1;
            out.added_failing += u64::from(!now.passes());
            continue;
        };
        match (then.passes(), now.passes()) {
            (true, false) => out.newly_failing.push(now.id.clone()),
            (false, true) => out.newly_passing.push(now.id.clone()),
            _ => {}
        }
        if then.compiled() && now.compiled() {
            if then.words != now.words {
                out.changed_size
                    .push((now.id.clone(), then.words, now.words));
            }
            if then.spirv_digest != now.spirv_digest {
                out.changed_spirv.push(now.id.clone());
            }
            if then.interface_digest != now.interface_digest {
                out.changed_interface.push(now.id.clone());
            }
        }
    }
    out.removed = before.len() as u64;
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

fn render_text(report: &ReportJson) -> String {
    let c = &report.capture;
    let mut out = String::from("Offline shader rebuild\n");
    let _ = writeln!(
        out,
        "Capture: inputs={} pipelines={} processes={}",
        c.inputs, c.pipelines, c.segments
    );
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
    let _ = writeln!(out, "spirv-val: {}", report.spirv_val);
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
    let _ = writeln!(
        out,
        "  newly_failing={} newly_passing={} changed_size={} changed_spirv={} \
         changed_interface={} added={} (failing={}) removed={}",
        c.newly_failing.len(),
        c.newly_passing.len(),
        c.changed_size.len(),
        c.changed_spirv.len(),
        c.changed_interface.len(),
        c.added,
        c.added_failing,
        c.removed,
    );
    if !c.newly_failing.is_empty() {
        out.push_str("Newly failing:\n");
        list(&mut out, &c.newly_failing, |id| short(id).to_owned());
    }
    if !c.newly_passing.is_empty() {
        out.push_str("Newly passing:\n");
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

/// Translate every input captured in `dir`, report, and optionally write the shader cache.
pub(crate) fn run_shader_rebuild_cli(dir: &Path, cli: &RebuildCliOptions<'_>) -> Result<()> {
    // Load the baseline first so a bad path or schema fails before the translation.
    let baseline = cli.baseline_json.map(load_report).transpose()?;
    let val_available = cli.spirv_val && probe_spirv_val();
    let options = RebuildOptions {
        jobs: cli.jobs,
        variants: RebuildVariants {
            telemetry: cli.variants.contains(&VariantArg::Telemetry),
            bvh_float_mode: cli.variants.contains(&VariantArg::BvhFloat),
        },
        output: cli.output,
        overwrite: cli.overwrite,
        validator: if val_available {
            Some(&run_spirv_val_on_words)
        } else {
            None
        },
        only: cli.only,
        max_words: cli.max_words,
    };
    let report = rebuild_shader_cache(dir, &options)?;
    let spirv_val = match (cli.spirv_val, val_available) {
        (false, _) => "not requested",
        (true, false) => "unavailable",
        (true, true) => "ran",
    };
    let json = to_json(&report, spirv_val);
    let mut text = render_text(&json);
    if !cli.only.is_empty() {
        text.push_str(&render_selected(&report));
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
    if json.cache_over_size_limit {
        bail!("shader rebuild: the cache exceeds its size limit and was not written");
    }
    if let Some(comparison) = &comparison
        && !comparison.newly_failing.is_empty()
    {
        bail!(
            "shader rebuild: {} inputs newly fail",
            comparison.newly_failing.len()
        );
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
        let doctored_path = dir.join("doctored.json");
        fs::write(&doctored_path, serde_json::to_vec(&doctored).expect("json")).expect("write");
        assert!(against(&doctored_path).is_err());

        // Another tool's report is refused before anything is translated.
        let foreign = dir.join("foreign.json");
        fs::write(&foreign, br#"{"schema_version":1}"#).expect("write");
        assert!(against(&foreign).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
