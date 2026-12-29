//! Offline translation of every captured input with the current build.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use gantry_host_api::pipeline::ShaderStage;
use gfx10_spv::spirv::BvhFloatMode;

use super::launch::{LaunchPipelines, holds};
use super::pipeline_replay::{
    PipelineReplayOptions, PipelineReplayReport, device_of, replay_pipelines,
};
use super::record::{Capture, CaptureInput, InputRecord};
use super::writer::MAX_LISTED_DROPS;
use crate::dxbc::parse_dxbc_container;
use crate::pipeline::{
    FssmVaRewriteOutcome, parse_compute_spirv_meta_with_roots,
    parse_graphics_spirv_meta_with_roots, rewrite_fssm_mesh_va_table,
};
use crate::root_sig::NyrsRootSignature;
use crate::shader::{
    NyxsShaderPackage, ShaderCache, ShaderCacheKey, ShaderCompileOptions, ShaderCompileResult,
    TranslatorBucket, classify_shader_bucket,
};
use crate::shader_disk_cache::{
    SHADER_CACHE_TRANSLATOR_FINGERPRINT, sibling_shader_cache_wal_path,
};

/// Live translation threads have 8 MiB; offline workers get at least as much.
pub(super) const WORKER_STACK_BYTES: usize = 16 * 1024 * 1024;

/// SPIR-V validator: `None` when the module is valid, otherwise a short failure category.
pub type SpirvValidator = dyn Fn(&[u32]) -> Option<&'static str> + Sync;

/// Decides from a finished report whether the rebuilt cache may be written.
pub type RebuildGate<'a> = dyn Fn(&RebuildReport) -> bool + Sync + 'a;

/// Extra variants translated for every rooted compute input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RebuildVariants {
    /// Software BVH telemetry both off and on.
    pub telemetry: bool,
    /// Both software BVH float modes.
    pub bvh_float_mode: bool,
}

/// Settings of one offline rebuild.
#[derive(Default)]
pub struct RebuildOptions<'a> {
    /// Worker threads (`0` = one per core, at most 8). Bounds peak memory.
    pub jobs: usize,
    /// Extra variants.
    pub variants: RebuildVariants,
    /// Shader cache file to write; `None` only checks the translator.
    pub output: Option<&'a Path>,
    /// Replace an existing `output`.
    pub overwrite: bool,
    /// Validator run once on every compiled module.
    pub validator: Option<&'a SpirvValidator>,
    /// Also mark invalid a module in which a guest address is left untranslated: the launch
    /// skips its draws and dispatches.
    pub require_va_translated: bool,
    /// Translate only the inputs whose shader digest, input identity or captured cache key starts
    /// with one of these lowercase hex prefixes, and describe each in detail. Empty: everything.
    pub only: &'a [String],
    /// Word budget for this run instead of the captured one, to learn the size of an oversized
    /// module (`0` = unlimited). Such a run writes no cache.
    pub max_words: Option<u64>,
    /// Asked with the finished report (its `cache` still `None`) before `output` is written; `false`
    /// leaves an existing cache as it is.
    pub accept: Option<&'a RebuildGate<'a>>,
    /// Also translate the shaders of captured pipelines, after and apart from the inputs; neither
    /// the written cache nor the entries depend on it.
    pub pipelines: Option<PipelineReplayOptions>,
}

/// Why a rebuild could not run or could not write its cache.
#[derive(Debug, thiserror::Error)]
pub enum RebuildError {
    /// The directory holds no captured input.
    #[error("the capture directory holds no captured shader inputs")]
    NoInputs,
    /// A selection or another word budget would give a cache a launch cannot use.
    #[error("a shader cache is only written from every input at its captured word budget")]
    PartialOutput,
    /// No captured input starts with any of the selected prefixes.
    #[error("no captured input matches the selected digests")]
    NoMatch,
    /// The output cache or its write-ahead log exists and overwriting was not requested.
    #[error("the output shader cache already exists (pass --overwrite to replace it)")]
    OutputExists,
    /// Reading the capture or writing the cache failed.
    #[error("shader rebuild I/O failed: {0}")]
    Io(#[from] io::Error),
}

/// Outcome of one translation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RebuildStatus {
    /// SPIR-V within the word budget.
    Compiled,
    /// The module exceeds the host SPIR-V word budget the live launch used.
    OverBudget,
    /// The translator rejected the input.
    Failed,
    /// The translator panicked.
    Panicked,
}

impl RebuildStatus {
    /// Stable lowercase token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compiled => "compiled",
            Self::OverBudget => "over_budget",
            Self::Failed => "failed",
            Self::Panicked => "panicked",
        }
    }
}

/// One translated input or variant. Holds digests only.
#[derive(Clone, Debug)]
pub struct RebuildEntry {
    /// Build-independent identity of the input, used to compare two reports.
    pub id: [u8; 32],
    /// `true` when this input was generated as a variant of a captured one.
    pub variant: bool,
    /// BLAKE3 of the shader bytes, as in the skipped-work table.
    pub shader_digest: [u8; 32],
    /// Why the capturing launch had no usable translation, when it had none.
    pub captured_reason: Option<String>,
    /// Decoded operations around the failing code offset; only for selected inputs, and never
    /// part of a report file.
    pub window: Vec<String>,
    /// Translator family.
    pub bucket: TranslatorBucket,
    /// Shader stage.
    pub stage: ShaderStage,
    /// Cache key digest under the current build.
    pub cache_digest: [u8; 32],
    /// Outcome.
    pub status: RebuildStatus,
    /// Word budget the launch used (`0` = unlimited).
    pub max_words: u64,
    /// SPIR-V words (`0` for failures).
    pub words: u64,
    /// BLAKE3 of the SPIR-V bytes.
    pub spirv_digest: Option<[u8; 32]>,
    /// BLAKE3 of the subgroup size, inline samplers and parameter widths, which pipeline code
    /// feeds into the other stage's key.
    pub interface_digest: Option<[u8; 32]>,
    /// Failure reason, including the code offset when the translator reports one.
    pub reason: Option<String>,
    /// Translation wall time.
    pub micros: u64,
    /// Validator failure category.
    pub invalid: Option<&'static str>,
}

/// What the capture directory held.
#[derive(Clone, Copy, Debug, Default)]
pub struct RebuildCaptureInfo {
    /// Distinct captured inputs.
    pub inputs: u64,
    /// Inputs recorded as having had no usable translation.
    pub refusals: u64,
    /// Inputs whose shader bytes are not in the folder.
    pub inputs_without_bytes: u64,
    /// Refusals without their input or its bytes.
    pub refusals_without_bytes: u64,
    /// Pipelines naming a shader whose bytes are not in the folder.
    pub pipelines_without_bytes: u64,
    /// Segments holding statistics, which a process writes before it exits.
    pub segments_with_statistics: u64,
    /// Distinct captured pipelines.
    pub pipelines: u64,
    /// Segment files (one per capturing process).
    pub segments: u64,
    /// Records that failed their checksum or could not be decoded.
    pub corrupt_records: u64,
    /// Segments cut short, as after a killed process.
    pub truncated_segments: u64,
    /// Segments with a damaged record header, after which nothing is read.
    pub damaged_segments: u64,
    /// Bytes left unread after damaged headers.
    pub unread_bytes: u64,
    /// Segments that could not be read at all.
    pub unreadable_segments: u64,
    /// Inputs whose shader bytes are missing or damaged.
    pub unreadable_inputs: u64,
    /// Requests the capturing processes dropped with a full queue.
    pub dropped_queue: u64,
    /// Records dropped at the disk limit.
    pub dropped_disk_limit: u64,
    /// Records lost to write errors.
    pub write_errors: u64,
    /// Distinct inputs that were dropped and are still absent from the capture.
    pub inputs_missing: u64,
    /// Drops and write errors counted by processes that list no lost input, or could not list
    /// them all: whether they were made up for cannot be told.
    pub unverified_drops: u64,
    /// Pipeline records the capturing processes dropped with a full queue.
    pub dropped_pipelines: u64,
    /// Shaders of captured pipelines that no launch asked to translate: they are not inputs, and
    /// only replaying the pipelines translates them.
    pub untranslated_pipeline_shaders: u64,
}

impl RebuildCaptureInfo {
    /// What the folder is known to lack. What a killed process still had queued leaves no trace
    /// and is not judged, and neither is a record torn off the end of a segment while it was
    /// being written.
    #[must_use]
    pub fn incomplete_reasons(&self) -> Vec<String> {
        let mut reasons = Vec::new();
        let mut note = |count: u64, what: &str| {
            if count > 0 {
                reasons.push(format!("{count} {what}"));
            }
        };
        note(self.inputs_without_bytes, "inputs lack their shader bytes");
        note(self.refusals_without_bytes, "refusals lack their bytes");
        note(self.pipelines_without_bytes, "pipelines lack shader bytes");
        note(self.unreadable_segments, "segments cannot be read");
        note(self.damaged_segments, "segments are damaged part way");
        note(self.corrupt_records, "records are damaged");
        // Inputs whose bytes are there but cannot be used.
        note(
            self.unreadable_inputs
                .saturating_sub(self.inputs_without_bytes),
            "inputs have damaged bytes or root signatures",
        );
        note(self.inputs_missing, "dropped inputs were never captured");
        reasons
    }

    /// Counted losses the folder can neither show to be missing nor to have been made up for.
    #[must_use]
    pub fn unverified_reasons(&self) -> Vec<String> {
        let mut reasons = Vec::new();
        if self.unverified_drops > 0 {
            reasons.push(format!(
                "{} drops or write errors with no list of what was lost",
                self.unverified_drops
            ));
        }
        if self.dropped_pipelines > 0 {
            reasons.push(format!(
                "{} pipeline records dropped",
                self.dropped_pipelines
            ));
        }
        reasons
    }
}

/// The cache file that was written.
#[derive(Clone, Copy, Debug)]
pub struct RebuildCacheWritten {
    /// Entries in the file.
    pub entries: u64,
    /// File size.
    pub bytes: u64,
}

/// Result of one offline rebuild.
#[derive(Debug)]
pub struct RebuildReport {
    /// Entries sorted by identity.
    pub entries: Vec<RebuildEntry>,
    /// Capture contents and recorded losses.
    pub capture: RebuildCaptureInfo,
    /// Inputs skipped because `NYXIA_FORCE_BVH_STUB` differs from the capturing process.
    pub env_mismatch_inputs: u64,
    /// Inputs captured by this translator build whose recomputed cache key differs: something
    /// that enters the key was not captured.
    pub key_mismatches: u64,
    /// The written cache, if an output was given and accepted, it fit and no input was skipped or
    /// keyed differently.
    pub cache: Option<RebuildCacheWritten>,
    /// The cache exceeded its size limit and was not installed.
    pub cache_over_size_limit: bool,
    /// What the captured pipelines ask for, when the capture holds any and no shader is selected.
    pub launch: Option<RebuildLaunchKeys>,
    /// The replayed pipelines, when asked for.
    pub pipelines: Option<PipelineReplayReport>,
    /// Why the pipelines could not be replayed. The rest of the report still holds, and a cache
    /// may have been written.
    pub pipelines_error: Option<String>,
    /// Wall time.
    pub elapsed_ms: u64,
}

/// The requests that a launch of this build makes for the captured pipelines. Their options come
/// from this build, so they enter the cache besides the captured inputs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RebuildLaunchKeys {
    /// Captured graphics and mesh pipelines that were run.
    pub pipelines: u64,
    /// Inputs they ask for that the capture does not hold.
    pub added: u64,
    /// Identities of captured inputs of their shaders that they no longer ask for.
    pub not_asked: Vec<[u8; 32]>,
    /// Keys looked for in the written cache.
    pub checked: u64,
    /// Those that a launch would not find there, refusals aside; `None` without a written cache.
    pub missing: Option<u64>,
    /// Keys of compute variants that were not asked for and are not there.
    pub absent_variants: u64,
}

/// What looking the keys up in the written cache gave.
#[derive(Default)]
struct Lookup {
    checked: u64,
    missing: u64,
    absent_variants: u64,
}

type KeyId = ([u8; 32], u8);

fn key_id(digest: [u8; 32], stage: ShaderStage) -> KeyId {
    (digest, crate::shader::stage_key(stage))
}

/// The key that this build computes for `record`.
fn current_key(capture: &Capture, record: &InputRecord) -> Option<KeyId> {
    let bytes = capture.load_blob(&record.blob)?;
    if bytes.len() < 4 {
        return Some(key_id(record.cache_digest, record.stage));
    }
    let root_sig = record
        .root_sig
        .as_deref()
        .and_then(NyrsRootSignature::decode);
    let key = ShaderCache::cache_key(&bytes, record.stage, root_sig.as_ref(), record.options);
    Some(key_id(key.0, record.stage))
}

/// The requests of the pipelines on an empty cache, and then on the cache that this filled: what
/// pipeline creation asks for depends on what the cache already holds.
fn launch_inputs(launch: &LaunchPipelines<'_>) -> io::Result<BTreeMap<KeyId, CaptureInput>> {
    let mut cache = ShaderCache::new_uncaptured();
    let mut asked = BTreeMap::new();
    for _ in 0..2 {
        for input in launch.run(&mut cache)?.inputs.into_values() {
            let key = key_id(input.record.cache_digest, input.record.stage);
            asked.entry(key).or_insert(input);
        }
    }
    Ok(asked)
}

/// Run the pipelines once more on the written cache and look up every key: those they ask for,
/// and the keys of every rooted compute input with its captured options. The other telemetry
/// key of such an input counts as missing only when the variants were to be written.
fn check_written(
    capture: &Capture,
    launch: &LaunchPipelines<'_>,
    output: &Path,
    refused: &HashSet<KeyId>,
    telemetry_variants: bool,
) -> io::Result<Lookup> {
    let (mut used, _) = ShaderCache::load_from_path(output);
    let (written, _) = ShaderCache::load_from_path(output);
    let asked = launch.run(&mut used)?;
    let compute = || {
        capture
            .inputs
            .values()
            .map(|i| &i.record)
            .filter(|r| r.stage == ShaderStage::Compute && r.root_sig.is_some())
    };
    let stages = asked
        .inputs
        .iter()
        .filter(|(id, _)| !asked.refused.contains(*id))
        .map(|(_, i)| (&i.record, i.record.options, true));
    let captured = compute().map(|r| (r, r.options, true));
    // Last, so that a key that is also asked for as it stands counts as that.
    let flipped = compute().map(|r| {
        let options = ShaderCompileOptions {
            bvh_telemetry: !r.options.bvh_telemetry,
            ..r.options
        };
        (r, options, telemetry_variants)
    });
    let mut found = Lookup::default();
    let mut seen = HashSet::new();
    for (record, options, wanted) in stages.chain(captured).chain(flipped) {
        let record_now = InputRecord {
            options,
            ..record.clone()
        };
        let Some(key) = current_key(capture, &record_now) else {
            continue;
        };
        if refused.contains(&key) || !seen.insert(key) {
            continue;
        }
        let Some(bytes) = capture.load_blob(&record.blob) else {
            continue;
        };
        let held = holds(&written, &bytes, record, options);
        if wanted {
            found.checked += 1;
            found.missing += u64::from(!held);
        } else {
            found.absent_variants += u64::from(!held);
        }
    }
    Ok(found)
}

pub(super) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

fn interface_digest(result: &ShaderCompileResult) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&result.required_subgroup_size.unwrap_or(0).to_le_bytes());
    for sampler in result.inline_static_samplers.iter() {
        for word in sampler.words {
            hasher.update(&word.to_le_bytes());
        }
        hasher.update(&[u8::from(sampler.is_compare)]);
    }
    if let Some(widths) = result.param_widths {
        hasher.update(&widths.present_mask.to_le_bytes());
        hasher.update(&widths.rows);
    }
    *hasher.finalize().as_bytes()
}

fn spirv_digest(words: &[u32]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    let mut chunk = Vec::with_capacity(16 * 1024);
    for part in words.chunks(4096) {
        chunk.clear();
        chunk.extend(part.iter().flat_map(|w| w.to_le_bytes()));
        hasher.update(&chunk);
    }
    *hasher.finalize().as_bytes()
}

/// The captured options followed by the requested variants of them. Only rooted compute
/// translations read the BVH options.
fn option_variants(record: &InputRecord, variants: RebuildVariants) -> Vec<ShaderCompileOptions> {
    let base = record.options;
    let mut out = vec![base];
    if record.stage != ShaderStage::Compute || record.root_sig.is_none() {
        return out;
    }
    if variants.bvh_float_mode {
        out.push(ShaderCompileOptions {
            bvh_float_mode: match base.bvh_float_mode {
                BvhFloatMode::CheckedPortable => BvhFloatMode::NativeFloatPreserve,
                BvhFloatMode::NativeFloatPreserve => BvhFloatMode::CheckedPortable,
            },
            ..base
        });
    }
    if variants.telemetry {
        for i in 0..out.len() {
            let mut flipped = out[i];
            flipped.bvh_telemetry = !flipped.bvh_telemetry;
            out.push(flipped);
        }
    }
    out
}

/// What the first translation of a key measured; later hits of the key reuse it.
#[derive(Clone, Copy, Default)]
struct KeyMeasure {
    micros: u64,
    invalid: Option<&'static str>,
}

struct Worker<'a> {
    capture: &'a Capture,
    cache: &'a ShaderCache,
    options: &'a RebuildOptions<'a>,
    entries: Mutex<Vec<RebuildEntry>>,
    measures: Mutex<HashMap<ShaderCacheKey, KeyMeasure>>,
    env_force_bvh_stub: bool,
    env_mismatch: AtomicU64,
    unreadable: AtomicU64,
    key_mismatches: AtomicU64,
}

impl Worker<'_> {
    fn run(&self, input: &CaptureInput) {
        let record = &input.record;
        if record.env_force_bvh_stub != self.env_force_bvh_stub {
            self.env_mismatch.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let root_sig = record.root_sig.as_deref().map(NyrsRootSignature::decode);
        let (Some(bytes), false) = (
            self.capture.load_blob(&record.blob),
            matches!(root_sig, Some(None)),
        ) else {
            self.unreadable.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let root_sig = root_sig.flatten();
        let root_sig = root_sig.as_ref();
        // Too short to have a key; translation still reports the same error as the launch.
        let key_of = |options| {
            if bytes.len() < 4 {
                (record.cache_digest, crate::shader::stage_key(record.stage))
            } else {
                ShaderCache::cache_key(&bytes, record.stage, root_sig, options)
            }
        };
        if input.fingerprint == SHADER_CACHE_TRANSLATOR_FINGERPRINT
            && input.bvh_epoch == gfx10_spv::SPIRV_BVH_EPOCH
            && key_of(record.options).0 != record.cache_digest
        {
            self.key_mismatches.fetch_add(1, Ordering::Relaxed);
        }
        let mut done = HashSet::new();
        for (index, options) in option_variants(record, self.options.variants)
            .into_iter()
            .enumerate()
        {
            let key = key_of(options);
            if done.insert(key) {
                let id = InputRecord {
                    options,
                    ..record.clone()
                }
                .id();
                let entry = self.translate(record, &bytes, root_sig, options, key, id, index > 0);
                lock(&self.entries).push(entry);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn translate(
        &self,
        record: &InputRecord,
        bytes: &[u8],
        root_sig: Option<&NyrsRootSignature>,
        options: ShaderCompileOptions,
        key: ShaderCacheKey,
        id: [u8; 32],
        variant: bool,
    ) -> RebuildEntry {
        let mut entry = RebuildEntry {
            id,
            variant,
            shader_digest: record.blob,
            captured_reason: self
                .capture
                .refusals
                .get(&record.id())
                .map(|r| r.reason.clone()),
            window: Vec::new(),
            bucket: classify_shader_bucket(bytes),
            stage: record.stage,
            cache_digest: key.0,
            status: RebuildStatus::Failed,
            max_words: self.options.max_words.unwrap_or(record.max_words),
            words: 0,
            spirv_digest: None,
            interface_digest: None,
            reason: None,
            micros: 0,
            invalid: None,
        };
        let started = Instant::now();
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            self.cache.get_or_compile_with_root_options_and_budget(
                bytes,
                record.stage,
                root_sig,
                options,
                usize::try_from(self.options.max_words.unwrap_or(record.max_words))
                    .unwrap_or(usize::MAX),
            )
        }));
        let micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        match outcome {
            Ok(Ok(result)) => {
                let mut invalid = None;
                if let Some(words) = result.exceeded_budget_words {
                    entry.status = RebuildStatus::OverBudget;
                    entry.words = words as u64;
                } else {
                    entry.status = RebuildStatus::Compiled;
                    entry.words = result.words.len() as u64;
                    entry.spirv_digest = Some(spirv_digest(&result.words));
                    entry.interface_digest = Some(interface_digest(&result));
                    if !result.cache_hit {
                        invalid = verdict(&self.options, record.stage, &result.words, root_sig);
                    }
                }
                if !result.cache_hit {
                    let mut measures = lock(&self.measures);
                    let measure = measures.entry(key).or_default();
                    measure.micros = measure.micros.max(micros);
                    measure.invalid = measure.invalid.or(invalid);
                }
            }
            Ok(Err(err)) => {
                // The stored message, as the capture and the launch's skip table have it.
                entry.reason = Some(
                    self.cache
                        .failure_message(&key)
                        .unwrap_or_else(|| err.to_string()),
                );
                lock(&self.measures).entry(key).or_default().micros = micros;
            }
            Err(_) => {
                entry.status = RebuildStatus::Panicked;
                entry.reason = Some("translator panicked".to_owned());
                lock(&self.measures).entry(key).or_default().micros = micros;
            }
        }
        if !self.options.only.is_empty()
            && let Some(offset) = entry
                .reason
                .as_deref()
                .or(entry.captured_reason.as_deref())
                .and_then(code_offset)
        {
            entry.window = operation_window(bytes, offset);
        }
        entry
    }
}

/// Operations listed before and after the failing one.
const WINDOW_RADIUS: usize = 6;
/// `s_endpgm`.
const END_PROGRAM: [u8; 4] = 0xbf81_0000u32.to_le_bytes();

/// What is wrong with a compiled module, if anything.
pub(super) fn verdict(
    options: &RebuildOptions<'_>,
    stage: ShaderStage,
    words: &[u32],
    root_sig: Option<&NyrsRootSignature>,
) -> Option<&'static str> {
    options.validator.and_then(|v| v(words)).or_else(|| {
        (options.require_va_translated && leaves_guest_address(stage, words, root_sig))
            .then_some(UNTRANSLATED_VA)
    })
}

/// The category of a module that [`leaves_guest_address`].
pub const UNTRANSLATED_VA: &str = "untranslated_va";

/// Whether the launch would still find a guest address in the module, after the rewrite that it
/// applies to a mesh shader at pipeline creation. The same analysis as the rewrites use.
pub fn leaves_guest_address(
    stage: ShaderStage,
    words: &[u32],
    root_sig: Option<&NyrsRootSignature>,
) -> bool {
    let params = root_sig.map(|r| r.parameters.as_slice());
    if stage == ShaderStage::Compute {
        return parse_compute_spirv_meta_with_roots(words, params).uses_unrooted_bda;
    }
    let rewritten = match (stage, params) {
        (ShaderStage::Mesh, Some(params)) => match rewrite_fssm_mesh_va_table(words, params) {
            FssmVaRewriteOutcome::Rewritten { words, .. } => Some(words),
            _ => None,
        },
        _ => None,
    };
    let words = rewritten.as_deref().unwrap_or(words);
    parse_graphics_spirv_meta_with_roots(&[words], params).uses_unrooted_bda
}

/// The code offset of a `GFX10 code at 0x..` reason.
pub(super) fn code_offset(reason: &str) -> Option<usize> {
    let rest = reason.split_once("GFX10 code at 0x")?.1;
    let end = rest
        .find(|c: char| !c.is_ascii_hexdigit())
        .unwrap_or(rest.len());
    usize::from_str_radix(&rest[..end], 16).ok()
}

/// The GFX10 machine code a captured blob carries, if it carries any.
fn gfx10_code(bytes: &[u8]) -> Option<Vec<u8>> {
    if let Ok(package) = NyxsShaderPackage::decode(bytes) {
        return Some(package.code);
    }
    let dxil = parse_dxbc_container(bytes).ok()?.dxil_bytes?;
    crate::nobc_fssm::unpack_nobc_fssm(dxil)
        .ok()
        .map(|unpacked| unpacked.isa)
}

/// Offset, encoding and name of the operations around `offset`; no operands or words.
pub(super) fn operation_window(bytes: &[u8], offset: usize) -> Vec<String> {
    let Some(code) = gfx10_code(bytes) else {
        return Vec::new();
    };
    let line = |i: &gfx10_spv::gfx10::Instruction| {
        let mark = if i.offset == offset { '>' } else { ' ' };
        let name = i
            .name()
            .map_or_else(|| format!("opcode {:#x}", i.opcode), str::to_owned);
        format!("{mark} {:#06x} {:?} {name}", i.offset, i.encoding)
    };
    match gfx10_spv::gfx10::decode(&code) {
        Ok(all) => {
            let at = all.partition_point(|i| i.offset < offset);
            let first = at.saturating_sub(WINDOW_RADIUS);
            let last = all.len().min(at + WINDOW_RADIUS + 1);
            all[first..last].iter().map(line).collect()
        }
        // The decoder itself stopped there: decode up to it.
        Err(err) => {
            let mut head = code.get(..offset).unwrap_or(&code).to_vec();
            head.extend_from_slice(&END_PROGRAM);
            let mut out: Vec<String> = gfx10_spv::gfx10::decode(&head)
                .map(|all| {
                    let before: Vec<_> = all.iter().filter(|i| i.offset < offset).collect();
                    let first = before.len().saturating_sub(WINDOW_RADIUS);
                    before[first..].iter().map(|i| line(i)).collect()
                })
                .unwrap_or_default();
            out.push(format!("> {offset:#06x} not decodable: {err}"));
            out
        }
    }
}

pub(super) fn hex_starts_with(digest: &[u8; 32], prefix: &str) -> bool {
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    hex.starts_with(prefix)
}

fn path_with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

fn output_exists(output: &Path) -> bool {
    output.exists() || sibling_shader_cache_wal_path(output).exists()
}

/// Move the finished `tmp` to `output`. Without `overwrite` an existing file is never replaced,
/// even one created while translation ran.
fn install(tmp: &Path, output: &Path, overwrite: bool) -> Result<(), RebuildError> {
    if overwrite {
        fs::rename(tmp, output)?;
        // Its base generation no longer matches, so a leftover would only be ignored.
        let _ = fs::remove_file(sibling_shader_cache_wal_path(output));
        return Ok(());
    }
    if output_exists(output) {
        return Err(RebuildError::OutputExists);
    }
    match fs::hard_link(tmp, output) {
        Ok(()) => {
            let _ = fs::remove_file(tmp);
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => Err(RebuildError::OutputExists),
        // File systems without hard links.
        Err(_) => Ok(fs::rename(tmp, output)?),
    }
}

fn write_cache(
    cache: &ShaderCache,
    output: &Path,
    overwrite: bool,
) -> Result<(Option<RebuildCacheWritten>, bool), RebuildError> {
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let tmp = path_with_suffix(output, &format!(".rebuild-{}", std::process::id()));
    let result = cache
        .save_to_path(&tmp)
        .map_err(RebuildError::from)
        .and_then(|saved| {
            if saved.truncated_at_cap {
                return Ok((None, true));
            }
            if !saved.saved {
                return Ok((None, false));
            }
            install(&tmp, output, overwrite)?;
            Ok((
                Some(RebuildCacheWritten {
                    entries: saved.saved_entries,
                    bytes: saved.saved_bytes,
                }),
                false,
            ))
        });
    let _ = fs::remove_file(&tmp);
    result
}

fn untranslated_pipeline_shaders(capture: &Capture) -> u64 {
    let translated: HashSet<[u8; 32]> = capture.inputs.values().map(|i| i.record.blob).collect();
    let shaders: HashSet<[u8; 32]> = capture
        .pipelines
        .values()
        .flat_map(|p| p.stages.iter().map(|&(_, blob)| blob))
        .filter(|blob| !translated.contains(blob))
        .collect();
    shaders.len() as u64
}

/// Translate every input captured in `dir` with the current build and, when an output is given,
/// write the shader cache a launch would have produced for the same requests.
///
/// Runs on the CPU only. The process must have the same `NYXIA_FORCE_BVH_STUB` state as the
/// capture, or the affected inputs are skipped and counted.
pub fn rebuild_shader_cache(
    dir: &Path,
    options: &RebuildOptions<'_>,
) -> Result<RebuildReport, RebuildError> {
    let started = Instant::now();
    if options.output.is_some() && (!options.only.is_empty() || options.max_words.is_some()) {
        return Err(RebuildError::PartialOutput);
    }
    if let Some(output) = options.output
        && !options.overwrite
        && output_exists(output)
    {
        return Err(RebuildError::OutputExists);
    }
    let capture = Capture::read(dir)?;
    // Pipelines alone can be replayed, but they never make a cache.
    let replay_only =
        options.pipelines.is_some() && options.output.is_none() && !capture.pipelines.is_empty();
    if capture.inputs.is_empty() && !replay_only {
        return Err(RebuildError::NoInputs);
    }
    let inputs: Vec<&CaptureInput> = capture
        .inputs
        .iter()
        .filter(|(id, input)| {
            options.only.is_empty()
                || options.only.iter().any(|prefix| {
                    [&input.record.blob, *id, &input.record.cache_digest]
                        .into_iter()
                        .any(|digest| hex_starts_with(digest, prefix))
                })
        })
        .map(|(_, input)| input)
        .collect();
    // A selected shader may be one that only pipelines name.
    if inputs.is_empty() && options.pipelines.is_none() {
        return Err(RebuildError::NoMatch);
    }
    let max_jobs = match options.jobs {
        0 => std::thread::available_parallelism().map_or(1, |n| n.get().min(8)),
        n => n,
    };
    let device = device_of(&capture);
    let launch = (options.only.is_empty() && !capture.pipelines.is_empty()).then(|| {
        LaunchPipelines::new(
            &capture,
            device.f32_denorm_mode,
            options.max_words.unwrap_or(device.max_words),
            max_jobs,
        )
    });
    let derived = match &launch {
        Some(launch) => launch_inputs(launch)?,
        None => BTreeMap::new(),
    };
    let mut launch_keys = None;
    let mut inputs = inputs;
    if let Some(launch) = &launch {
        let names = launch.names();
        let mut held = HashSet::new();
        let mut not_asked = Vec::new();
        for (id, input) in &capture.inputs {
            let record = &input.record;
            let Some(key) = current_key(&capture, record) else {
                continue;
            };
            held.insert(key);
            let named = record.stage != ShaderStage::Compute
                && record
                    .root_sig
                    .as_deref()
                    .is_some_and(|rs| names.contains(&(record.blob, rs)));
            if named && !derived.contains_key(&key) {
                not_asked.push(*id);
            }
        }
        let before = inputs.len();
        inputs.extend(
            derived
                .iter()
                .filter(|(key, _)| !held.contains(*key))
                .map(|(_, input)| input),
        );
        launch_keys = Some(RebuildLaunchKeys {
            pipelines: launch.len() as u64,
            added: (inputs.len() - before) as u64,
            not_asked,
            checked: 0,
            missing: None,
            absent_variants: 0,
        });
    }
    let jobs = max_jobs.min(inputs.len());

    let cache = ShaderCache::new_uncaptured();
    let worker = Worker {
        capture: &capture,
        cache: &cache,
        options,
        entries: Mutex::new(Vec::new()),
        measures: Mutex::new(HashMap::new()),
        env_force_bvh_stub: crate::nobc_fssm::fssm_force_bvh_stub_enabled(),
        env_mismatch: AtomicU64::new(0),
        unreadable: AtomicU64::new(0),
        key_mismatches: AtomicU64::new(0),
    };
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| -> io::Result<()> {
        for _ in 0..jobs {
            std::thread::Builder::new()
                .name("nyxia-shader-rebuild".to_string())
                .stack_size(WORKER_STACK_BYTES)
                .spawn_scoped(scope, || {
                    while let Some(input) = inputs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        worker.run(input);
                    }
                })?;
        }
        Ok(())
    })?;

    let measures = worker
        .measures
        .into_inner()
        .unwrap_or_else(|p| p.into_inner());
    let mut by_id: BTreeMap<[u8; 32], RebuildEntry> = BTreeMap::new();
    for mut entry in worker
        .entries
        .into_inner()
        .unwrap_or_else(|p| p.into_inner())
    {
        let key = (entry.cache_digest, crate::shader::stage_key(entry.stage));
        if let Some(measure) = measures.get(&key) {
            entry.micros = measure.micros;
            if entry.status == RebuildStatus::Compiled {
                entry.invalid = measure.invalid;
            }
        }
        // A variant equal to a captured input is that input.
        match by_id.get(&entry.id) {
            Some(existing) if !existing.variant => {}
            _ => {
                by_id.insert(entry.id, entry);
            }
        }
    }

    let captured: HashSet<([u8; 32], u8)> = capture
        .inputs
        .values()
        .map(|i| {
            (
                i.record.cache_digest,
                crate::shader::stage_key(i.record.stage),
            )
        })
        .collect();
    let has_bytes = |blob: &[u8; 32]| capture.blobs.contains_key(blob);
    let input_has_bytes = |id: &[u8; 32]| {
        capture
            .inputs
            .get(id)
            .is_some_and(|i| has_bytes(&i.record.blob))
    };
    let mut info = RebuildCaptureInfo {
        inputs: capture.inputs.len() as u64,
        refusals: capture.refusals.len() as u64,
        inputs_without_bytes: capture
            .inputs
            .values()
            .filter(|i| !has_bytes(&i.record.blob))
            .count() as u64,
        refusals_without_bytes: capture
            .refusals
            .keys()
            .filter(|id| !input_has_bytes(id))
            .count() as u64,
        pipelines_without_bytes: capture
            .pipelines
            .values()
            .filter(|p| !p.stages.iter().all(|(_, blob)| has_bytes(blob)))
            .count() as u64,
        segments_with_statistics: capture.stats.len() as u64,
        untranslated_pipeline_shaders: untranslated_pipeline_shaders(&capture),
        pipelines: capture.pipelines.len() as u64,
        segments: capture.segments,
        corrupt_records: capture.corrupt_records,
        truncated_segments: capture.truncated_segments,
        damaged_segments: capture.damaged_segments,
        unread_bytes: capture.unread_bytes,
        unreadable_segments: capture.unreadable_segments,
        unreadable_inputs: worker.unreadable.into_inner(),
        ..RebuildCaptureInfo::default()
    };
    let mut missing = HashSet::new();
    for stats in &capture.stats {
        info.dropped_queue += stats.dropped_queue;
        info.dropped_disk_limit += stats.dropped_disk;
        info.write_errors += stats.write_errors;
        info.dropped_pipelines += stats.dropped_pipelines;
        let drops = stats.dropped_queue + stats.dropped_disk + stats.write_errors;
        if stats.dropped_keys.is_empty() || stats.dropped_keys.len() >= MAX_LISTED_DROPS {
            info.unverified_drops += drops;
        }
        missing.extend(
            stats
                .dropped_keys
                .iter()
                .filter(|key| !captured.contains(*key))
                .copied(),
        );
    }
    info.inputs_missing = missing.len() as u64;

    let env_mismatch_inputs = worker.env_mismatch.into_inner();
    let key_mismatches = worker.key_mismatches.into_inner();
    let mut report = RebuildReport {
        entries: by_id.into_values().collect(),
        capture: info,
        env_mismatch_inputs,
        key_mismatches,
        cache: None,
        cache_over_size_limit: false,
        launch: launch_keys,
        pipelines: None,
        pipelines_error: None,
        elapsed_ms: 0,
    };
    // A cache that lacks inputs, or that the caller rejects, must not replace a good one.
    if let Some(output) = options.output
        && env_mismatch_inputs == 0
        && key_mismatches == 0
        && options.accept.is_none_or(|accept| accept(&report))
    {
        (report.cache, report.cache_over_size_limit) =
            write_cache(&cache, output, options.overwrite)?;
    }
    // The translated inputs are not needed any more, and replaying takes memory of its own.
    drop(cache);
    if report.cache.is_some()
        && let (Some(launch), Some(output)) = (&launch, options.output)
    {
        let refused = report
            .entries
            .iter()
            .filter(|e| e.status != RebuildStatus::Compiled)
            .map(|e| key_id(e.cache_digest, e.stage))
            .collect();
        let found = check_written(
            &capture,
            launch,
            output,
            &refused,
            options.variants.telemetry,
        )?;
        if let Some(keys) = &mut report.launch {
            keys.checked = found.checked;
            keys.missing = Some(found.missing);
            keys.absent_variants = found.absent_variants;
        }
    }
    if let Some(replay) = options.pipelines {
        match replay_pipelines(&capture, options, replay, max_jobs) {
            Ok(replayed) if inputs.is_empty() && replayed.replayed == 0 => {
                return Err(RebuildError::NoMatch);
            }
            Ok(replayed) => report.pipelines = Some(replayed),
            Err(err) => report.pipelines_error = Some(err.to_string()),
        }
    }
    report.elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok(report)
}
