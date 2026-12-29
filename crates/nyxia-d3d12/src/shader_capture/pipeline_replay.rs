//! Offline translation of the shaders of captured pipelines, including the ones no launch has
//! asked for yet.
//!
//! A pipeline record holds its kind, base root signature and shader bytes, which is everything a
//! translation request is built from. Vertex layout, render-target formats and fixed-function
//! state reach only the host pipeline, or a rewrite of the finished module that cannot fail. The
//! options that come from the device and the environment are those the captured inputs were
//! requested with.
//!
//! The requests of a graphics or mesh pipeline are built as
//! [`translate_graphics_with_stage`](crate::graphics_translation) and
//! [`translate_mesh`](crate::mesh_translation) build them on an empty cache; a test holds the two
//! together. Where one stage fails, the live launch stops; here the other stage is still
//! translated, with what is known of its sibling, and the request is marked approximate.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use gantry_host_api::pipeline::ShaderStage;
use gfx10_spv::spirv::{BvhFloatMode, F32DenormMode};

use super::rebuild::{
    RebuildOptions, RebuildStatus, WORKER_STACK_BYTES, code_offset, hex_starts_with, lock,
    operation_window, verdict,
};
use super::record::{Capture, CapturePipelineKind, InputRecord, PipelineRecord};
use crate::root_sig::NyrsRootSignature;
use crate::shader::{
    ParamWidthsSpec, ShaderCache, ShaderCacheKey, ShaderCompileOptions, TranslatorBucket,
    classify_shader_bucket, stage_key,
};

/// Pipelines between two progress lines.
const PROGRESS_STEP: usize = 2000;

/// Which captured pipelines to replay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineReplayOptions {
    /// `[start, end)` of the pipelines in identity order; identities are hashes, so a range is
    /// also a sample. `None`: all of them.
    pub range: Option<(usize, usize)>,
}

/// Device- and environment-derived options, taken from the captured inputs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineReplayDevice {
    /// Denormal lowering.
    pub f32_denorm_mode: F32DenormMode,
    /// Software BVH float mode (compute).
    pub bvh_float_mode: BvhFloatMode,
    /// Software BVH telemetry (compute).
    pub bvh_telemetry: bool,
    /// Stubbed BVH (compute).
    pub force_bvh_stub: bool,
    /// Host SPIR-V word budget (`0` = unlimited).
    pub max_words: u64,
    /// State of the process-wide `NYXIA_FORCE_BVH_STUB` override (compute).
    pub env_force_bvh_stub: bool,
    /// Captured inputs these were taken from; with none, they are the defaults.
    pub observed_inputs: u64,
    /// Captured inputs requested with other values than these, each counted once.
    pub dissenting_inputs: u64,
}

/// One translation request the captured pipelines lead to. Holds digests only.
#[derive(Clone, Debug)]
pub struct PipelineRequest {
    /// Cache key digest under this build.
    pub cache_digest: [u8; 32],
    /// Shader stage.
    pub stage: ShaderStage,
    /// BLAKE3 of the shader bytes.
    pub shader_digest: [u8; 32],
    /// Translator family.
    pub bucket: TranslatorBucket,
    /// A launch already asked for this key.
    pub requested: bool,
    /// No launch asked for any translation of this shader.
    pub new_shader: bool,
    /// Its options rest on a sibling stage that has no usable translation.
    pub approximate: bool,
    /// Outcome.
    pub status: RebuildStatus,
    /// SPIR-V words (`0` for failures).
    pub words: u64,
    /// Failure reason.
    pub reason: Option<String>,
    /// Validator failure category.
    pub invalid: Option<&'static str>,
    /// Translation wall time.
    pub micros: u64,
    /// Operations around the failing code offset; only for selected shaders, and never part of a
    /// report file.
    pub window: Vec<String>,
}

/// A stage pair that pipeline creation refuses although both stages translate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineRefusedPair {
    pub producer_digest: [u8; 32],
    pub pixel_digest: [u8; 32],
    pub reason: &'static str,
    /// Captured pipelines that name the pair.
    pub pipelines: u64,
}

/// Result of replaying the captured pipelines.
#[derive(Clone, Debug, Default)]
pub struct PipelineReplayReport {
    /// Captured pipelines.
    pub pipelines: u64,
    /// Range replayed, in identity order.
    pub range: (u64, u64),
    /// Pipelines of the range that were replayed.
    pub replayed: u64,
    /// Pipelines of the range lacking shader bytes or a readable root signature.
    pub unreadable: u64,
    /// Pipelines whose replay itself panicked outside a translation.
    pub panicked: u64,
    /// Compute pipelines skipped because `NYXIA_FORCE_BVH_STUB` differs from the capturing
    /// process.
    pub env_mismatch: u64,
    /// Shader stages named by the replayed pipelines, repeats included.
    pub shader_references: u64,
    /// Distinct shaders among them.
    pub unique_shaders: u64,
    /// Distinct shaders among them that no launch asked to translate.
    pub new_shaders: u64,
    /// Keys a launch asked for, of shaders that the replayed pipelines name.
    pub launch_keys: u64,
    /// Those of them that the replay asked for too: how faithful the replay is.
    pub launch_keys_reproduced: u64,
    /// Options taken from the capture.
    pub device: PipelineReplayDevice,
    /// Distinct requests, ordered by key.
    pub requests: Vec<PipelineRequest>,
    /// Pairs that fail the linkage check, ordered by digests.
    pub refused_pairs: Vec<PipelineRefusedPair>,
}

/// What one translation of a key gave.
#[derive(Debug)]
struct Outcome {
    status: RebuildStatus,
    words: u64,
    reason: Option<String>,
    invalid: Option<&'static str>,
    inline_samplers: usize,
    param_widths: Option<ParamWidthsSpec>,
    micros: u64,
}

impl Outcome {
    fn compiled(&self) -> bool {
        self.status == RebuildStatus::Compiled
    }
}

struct Slot {
    outcome: OnceLock<Outcome>,
    shader_digest: [u8; 32],
    stage: ShaderStage,
    bucket: OnceLock<TranslatorBucket>,
    /// Some pipeline asked for it with fully known options.
    exact: AtomicBool,
}

/// One shader of a pipeline.
struct Shader<'a> {
    digest: [u8; 32],
    stage: ShaderStage,
    bytes: &'a [u8],
}

struct Replay<'a> {
    capture: &'a Capture,
    options: &'a RebuildOptions<'a>,
    device: PipelineReplayDevice,
    slots: Mutex<HashMap<ShaderCacheKey, Arc<Slot>>>,
    /// The process-wide override differs from the capture's, so compute shaders would be
    /// translated in a way the launch did not.
    env_differs: bool,
    unreadable: AtomicU64,
    panicked: AtomicU64,
    env_mismatch: AtomicU64,
    done: AtomicUsize,
    /// Refused pairs: reason and number of pipelines, by producer and pixel digest.
    refused: Mutex<BTreeMap<([u8; 32], [u8; 32]), (&'static str, u64)>>,
}

/// The most common value, ties going to the smallest encoding.
fn majority<T: Copy>(values: impl Iterator<Item = (u64, T)>, fallback: T) -> T {
    let mut counts: BTreeMap<u64, (u64, T)> = BTreeMap::new();
    for (code, value) in values {
        counts.entry(code).or_insert((0, value)).0 += 1;
    }
    counts
        .values()
        .rev()
        .max_by_key(|(count, _)| *count)
        .map_or(fallback, |&(_, value)| value)
}

pub(super) fn device_of(capture: &Capture) -> PipelineReplayDevice {
    let records = || capture.inputs.values().map(|i| &i.record);
    let rooted = || records().filter(|r| r.root_sig.is_some());
    let compute = || rooted().filter(|r| r.stage == ShaderStage::Compute);
    let f32_denorm_mode = majority(
        rooted().map(|r| {
            let mode = r.options.f32_denorm_mode;
            (u64::from(mode == F32DenormMode::HardwareFtz32), mode)
        }),
        F32DenormMode::default(),
    );
    let bvh_of = |r: &InputRecord| {
        let o = r.options;
        (o.bvh_float_mode, o.bvh_telemetry, o.force_bvh_stub)
    };
    let bvh = majority(
        compute().map(|r| {
            let o = r.options;
            let code = u64::from(o.bvh_float_mode == BvhFloatMode::NativeFloatPreserve)
                | u64::from(o.bvh_telemetry) << 1
                | u64::from(o.force_bvh_stub) << 2;
            (code, bvh_of(r))
        }),
        (BvhFloatMode::default(), false, false),
    );
    let max_words = majority(records().map(|r| (r.max_words, r.max_words)), 0);
    let env_force_bvh_stub = majority(
        records().map(|r| (u64::from(r.env_force_bvh_stub), r.env_force_bvh_stub)),
        crate::nobc_fssm::fssm_force_bvh_stub_enabled(),
    );
    let dissents = |r: &InputRecord| {
        r.max_words != max_words
            || r.env_force_bvh_stub != env_force_bvh_stub
            || (r.root_sig.is_some()
                && (r.options.f32_denorm_mode != f32_denorm_mode
                    || (r.stage == ShaderStage::Compute && bvh_of(r) != bvh)))
    };
    PipelineReplayDevice {
        f32_denorm_mode,
        bvh_float_mode: bvh.0,
        bvh_telemetry: bvh.1,
        force_bvh_stub: bvh.2,
        max_words,
        env_force_bvh_stub,
        observed_inputs: records().count() as u64,
        dissenting_inputs: records().filter(|r| dissents(r)).count() as u64,
    }
}

impl Replay<'_> {
    fn max_words(&self) -> u64 {
        self.options.max_words.unwrap_or(self.device.max_words)
    }

    fn translate(
        &self,
        shader: &Shader<'_>,
        root_sig: &NyrsRootSignature,
        options: ShaderCompileOptions,
        key: &ShaderCacheKey,
    ) -> Outcome {
        // One cache per key, so that no result depends on the order of the pipelines and no
        // module outlives its measurement.
        let cache = ShaderCache::new_uncaptured();
        let started = Instant::now();
        let result = catch_unwind(AssertUnwindSafe(|| {
            cache.get_or_compile_with_root_options_and_budget(
                shader.bytes,
                shader.stage,
                Some(root_sig),
                options,
                usize::try_from(self.max_words()).unwrap_or(usize::MAX),
            )
        }));
        let mut out = Outcome {
            status: RebuildStatus::Failed,
            words: 0,
            reason: None,
            invalid: None,
            inline_samplers: 0,
            param_widths: None,
            micros: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
        };
        match result {
            Ok(Ok(result)) => {
                out.inline_samplers = result.inline_static_samplers.len();
                out.param_widths = result.param_widths;
                if let Some(words) = result.exceeded_budget_words {
                    out.status = RebuildStatus::OverBudget;
                    out.words = words as u64;
                } else {
                    out.status = RebuildStatus::Compiled;
                    out.words = result.words.len() as u64;
                    out.invalid =
                        verdict(self.options, shader.stage, &result.words, Some(root_sig));
                }
            }
            Ok(Err(err)) => {
                out.reason = Some(
                    cache
                        .failure_message(key)
                        .unwrap_or_else(|| err.to_string()),
                );
            }
            Err(_) => {
                out.status = RebuildStatus::Panicked;
                out.reason = Some("translator panicked".to_owned());
            }
        }
        out
    }

    /// Translate one request once, however many pipelines lead to it.
    fn request(
        &self,
        shader: &Shader<'_>,
        root_sig: &NyrsRootSignature,
        options: ShaderCompileOptions,
        approximate: bool,
    ) -> Arc<Slot> {
        // Too short to have a key; translation reports the same error as a launch.
        let key = if shader.bytes.len() < 4 {
            (shader.digest, stage_key(shader.stage))
        } else {
            ShaderCache::cache_key(shader.bytes, shader.stage, Some(root_sig), options)
        };
        let slot = Arc::clone(lock(&self.slots).entry(key).or_insert_with(|| {
            Arc::new(Slot {
                outcome: OnceLock::new(),
                shader_digest: shader.digest,
                stage: shader.stage,
                bucket: OnceLock::new(),
                exact: AtomicBool::new(false),
            })
        }));
        if !approximate {
            slot.exact.store(true, Ordering::Relaxed);
        }
        slot.bucket
            .get_or_init(|| classify_shader_bucket(shader.bytes));
        slot.outcome
            .get_or_init(|| self.translate(shader, root_sig, options, &key));
        slot
    }

    /// The parameter widths of a translated stage, inferred from its bytes when the translation
    /// did not report them.
    fn param_widths(shader: &Shader<'_>, outcome: &Outcome) -> Option<ParamWidthsSpec> {
        outcome
            .param_widths
            .or_else(|| crate::dxbc::infer_dxbc_param_widths(shader.bytes, shader.stage).ok())
    }

    /// The widths a pixel shader is first compiled with next to `producer`, as on a cold cache.
    fn peek(producer: &Shader<'_>, pixel: &Shader<'_>) -> Option<ParamWidthsSpec> {
        let producer_pw =
            crate::dxbc::infer_dxbc_param_widths(producer.bytes, producer.stage).ok()?;
        if !producer_pw.has_half() {
            return None;
        }
        let pixel_pw =
            crate::dxbc::infer_dxbc_param_widths(pixel.bytes, ShaderStage::Fragment).ok()?;
        let merged = pixel_pw.merge(producer_pw);
        match (
            pixel_pw.to_gfx10_param_widths(),
            merged.to_gfx10_param_widths(),
        ) {
            (Ok(a), Ok(b)) if a != b => Some(merged),
            _ => None,
        }
    }

    /// A vertex or mesh shader with its pixel shader, if it has one.
    fn graphics(
        &self,
        kind: CapturePipelineKind,
        root_sig: &NyrsRootSignature,
        producer: &Shader<'_>,
        pixel: Option<&Shader<'_>>,
    ) {
        let mesh = kind == CapturePipelineKind::Mesh;
        let f32_denorm_mode = self.device.f32_denorm_mode;
        let base = ShaderCompileOptions {
            f32_denorm_mode,
            ..ShaderCompileOptions::default()
        };
        let mut initial_pw = None;
        let mut pixel_first = None;
        if let Some(pixel) = pixel {
            initial_pw = Self::peek(producer, pixel);
            let options = ShaderCompileOptions {
                param_widths: initial_pw,
                ..base
            };
            pixel_first = Some(self.request(pixel, root_sig, options, false));
        }
        let pixel_outcome = pixel_first.as_ref().and_then(|s| s.outcome.get());
        let approximate = pixel_outcome.is_some_and(|o| !o.compiled());
        let inline_count = pixel_outcome.map_or(0, |o| o.inline_samplers);
        let has_table = !root_sig.static_samplers.is_empty() || inline_count != 0;
        let base_offset =
            u32::try_from(root_sig.static_samplers.len().saturating_add(inline_count)).ok();
        let pixel_pw = pixel
            .zip(pixel_outcome)
            .and_then(|(shader, outcome)| Self::param_widths(shader, outcome))
            .unwrap_or_default();
        let paired = if mesh {
            pixel.is_some().then_some(pixel_pw)
        } else {
            pixel_pw.has_half().then_some(pixel_pw)
        };
        let options = ShaderCompileOptions {
            force_sampler_table: has_table,
            inline_sampler_base_offset: base_offset,
            param_widths: paired,
            ..base
        };
        let producer_slot = self.request(producer, root_sig, options, approximate);
        let Some(outcome) = producer_slot.outcome.get().filter(|o| o.compiled()) else {
            return;
        };
        let Some(pixel) = pixel else {
            return;
        };
        let effective = outcome.param_widths.or_else(|| {
            crate::dxbc::infer_dxbc_param_widths(producer.bytes, producer.stage)
                .ok()
                .map(|own| paired.map_or(own, |p| p.merge(own)))
        });
        let retry_force = !has_table && outcome.inline_samplers != 0;
        let retry_pw = effective.filter(ParamWidthsSpec::has_half).and_then(|pw| {
            let merged = pixel_pw.merge(pw);
            match (
                pixel_pw.to_gfx10_param_widths(),
                merged.to_gfx10_param_widths(),
            ) {
                (Ok(a), Ok(b)) if a != b => Some(merged),
                (Err(_), _) | (_, Err(_)) => Some(merged),
                _ => None,
            }
        });
        let retried = (retry_force || retry_pw.is_some()).then(|| {
            let options = ShaderCompileOptions {
                force_sampler_table: has_table || retry_force,
                param_widths: retry_pw.or(initial_pw),
                ..base
            };
            self.request(pixel, root_sig, options, approximate)
        });
        // Pipeline creation checks the pair after both stages have translated.
        let translated = retried
            .as_ref()
            .or(pixel_first.as_ref())
            .and_then(|s| s.outcome.get())
            .is_some_and(Outcome::compiled);
        if translated
            && let Err(err) = crate::nobc_fssm::check_stage_link(producer.bytes, pixel.bytes)
        {
            let reason = crate::trace::classify_shader_bridge_error(&err).1;
            let mut refused = lock(&self.refused);
            let entry = refused
                .entry((producer.digest, pixel.digest))
                .or_insert((reason, 0));
            entry.1 += 1;
        }
    }

    fn pipeline(&self, record: &PipelineRecord) {
        let root_sig = NyrsRootSignature::decode(&record.root_sig);
        let bytes: Option<Vec<Vec<u8>>> = record
            .stages
            .iter()
            .map(|(_, blob)| self.capture.load_blob(blob))
            .collect();
        let (Some(root_sig), Some(bytes)) = (root_sig, bytes) else {
            self.unreadable.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let shaders: Vec<Shader<'_>> = record
            .stages
            .iter()
            .zip(&bytes)
            .map(|(&(stage, digest), bytes)| Shader {
                digest,
                stage,
                bytes,
            })
            .collect();
        let pixel = shaders.iter().find(|s| s.stage == ShaderStage::Fragment);
        for shader in shaders.iter().filter(|s| s.stage != ShaderStage::Fragment) {
            if shader.stage == ShaderStage::Compute {
                if self.env_differs {
                    self.env_mismatch.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                let options = ShaderCompileOptions {
                    force_bvh_stub: self.device.force_bvh_stub,
                    bvh_float_mode: self.device.bvh_float_mode,
                    bvh_telemetry: self.device.bvh_telemetry,
                    f32_denorm_mode: self.device.f32_denorm_mode,
                    ..ShaderCompileOptions::default()
                };
                self.request(shader, &root_sig, options, false);
            } else {
                self.graphics(record.kind, &root_sig, shader, pixel);
            }
        }
    }

    fn run(&self, record: &PipelineRecord, total: usize) {
        if catch_unwind(AssertUnwindSafe(|| self.pipeline(record))).is_err() {
            self.panicked.fetch_add(1, Ordering::Relaxed);
        }
        let done = self.done.fetch_add(1, Ordering::Relaxed) + 1;
        if done.is_multiple_of(PROGRESS_STEP) {
            eprintln!("[nyxia-shader-rebuild] replayed {done}/{total} pipelines");
        }
    }
}

fn selected(only: &[String], digest: &[u8; 32]) -> bool {
    only.is_empty() || only.iter().any(|prefix| hex_starts_with(digest, prefix))
}

/// Replay the captured pipelines of `capture`. With `only`, just those naming a selected shader,
/// and just its requests are listed.
pub(super) fn replay_pipelines(
    capture: &Capture,
    options: &RebuildOptions<'_>,
    replay: PipelineReplayOptions,
    jobs: usize,
) -> io::Result<PipelineReplayReport> {
    let total = capture.pipelines.len();
    let (start, end) = replay.range.unwrap_or((0, total));
    let (start, end) = (start.min(total), end.clamp(start.min(total), total));
    let records: Vec<&PipelineRecord> = capture
        .pipelines
        .values()
        .skip(start)
        .take(end - start)
        .filter(|p| p.stages.iter().any(|(_, b)| selected(options.only, b)))
        .collect();
    let device = device_of(capture);
    let state = Replay {
        capture,
        options,
        env_differs: device.env_force_bvh_stub != crate::nobc_fssm::fssm_force_bvh_stub_enabled(),
        device,
        slots: Mutex::new(HashMap::new()),
        unreadable: AtomicU64::new(0),
        panicked: AtomicU64::new(0),
        env_mismatch: AtomicU64::new(0),
        done: AtomicUsize::new(0),
        refused: Mutex::new(BTreeMap::new()),
    };
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| -> io::Result<()> {
        for _ in 0..jobs.min(records.len()) {
            std::thread::Builder::new()
                .name("nyxia-pipeline-replay".to_string())
                .stack_size(WORKER_STACK_BYTES)
                .spawn_scoped(scope, || {
                    while let Some(record) = records.get(next.fetch_add(1, Ordering::Relaxed)) {
                        state.run(record, records.len());
                    }
                })?;
        }
        Ok(())
    })?;

    let launch_shaders: HashSet<[u8; 32]> =
        capture.inputs.values().map(|i| i.record.blob).collect();
    let launch_keys: HashMap<ShaderCacheKey, [u8; 32]> = capture
        .inputs
        .values()
        .map(|i| {
            let key = (i.record.cache_digest, stage_key(i.record.stage));
            (key, i.record.blob)
        })
        .collect();
    let shaders: HashSet<[u8; 32]> = records
        .iter()
        .flat_map(|p| p.stages.iter().map(|&(_, blob)| blob))
        .collect();
    let slots = state.slots.into_inner().unwrap_or_else(|p| p.into_inner());
    let mut report = PipelineReplayReport {
        pipelines: total as u64,
        range: (start as u64, end as u64),
        replayed: records.len() as u64,
        unreadable: state.unreadable.into_inner(),
        panicked: state.panicked.into_inner(),
        env_mismatch: state.env_mismatch.into_inner(),
        shader_references: records.iter().map(|p| p.stages.len() as u64).sum(),
        unique_shaders: shaders.len() as u64,
        new_shaders: shaders
            .iter()
            .filter(|s| !launch_shaders.contains(*s))
            .count() as u64,
        launch_keys: launch_keys
            .values()
            .filter(|b| shaders.contains(*b))
            .count() as u64,
        launch_keys_reproduced: launch_keys.keys().filter(|k| slots.contains_key(k)).count() as u64,
        device: state.device,
        requests: Vec::new(),
        refused_pairs: state
            .refused
            .into_inner()
            .unwrap_or_else(|p| p.into_inner())
            .into_iter()
            .filter(|((producer, pixel), _)| {
                selected(options.only, producer) || selected(options.only, pixel)
            })
            .map(
                |((producer_digest, pixel_digest), (reason, pipelines))| PipelineRefusedPair {
                    producer_digest,
                    pixel_digest,
                    reason,
                    pipelines,
                },
            )
            .collect(),
    };
    report.requests = slots
        .into_iter()
        .filter_map(|(key, slot)| {
            let slot = Arc::into_inner(slot)?;
            // A panic outside the translator leaves no outcome; the shader must not go missing.
            let outcome = slot.outcome.into_inner().unwrap_or_else(|| Outcome {
                status: RebuildStatus::Panicked,
                words: 0,
                reason: Some("panicked outside the translator".to_owned()),
                invalid: None,
                inline_samplers: 0,
                param_widths: None,
                micros: 0,
            });
            if !(selected(options.only, &slot.shader_digest) || selected(options.only, &key.0)) {
                return None;
            }
            let window = match outcome.reason.as_deref().and_then(code_offset) {
                Some(offset) if !options.only.is_empty() => capture
                    .load_blob(&slot.shader_digest)
                    .map(|bytes| operation_window(&bytes, offset))
                    .unwrap_or_default(),
                _ => Vec::new(),
            };
            Some(PipelineRequest {
                cache_digest: key.0,
                stage: slot.stage,
                shader_digest: slot.shader_digest,
                bucket: slot.bucket.into_inner().unwrap_or(TranslatorBucket::Raw),
                requested: launch_keys.contains_key(&key),
                new_shader: !launch_shaders.contains(&slot.shader_digest),
                approximate: !slot.exact.into_inner(),
                status: outcome.status,
                words: outcome.words,
                reason: outcome.reason,
                invalid: outcome.invalid,
                micros: outcome.micros,
                window,
            })
        })
        .collect();
    report
        .requests
        .sort_by_key(|r| (r.cache_digest, stage_key(r.stage)));
    Ok(report)
}
