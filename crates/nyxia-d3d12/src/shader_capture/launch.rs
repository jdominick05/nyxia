//! The requests a launch of this build makes for the captured pipelines. They go through the
//! launch's own stage translation, on a cache that records what it is asked for.
//!
//! The captured inputs hold the options that the capturing build computed from a shader's partner.
//! A change of the translator can change those options, and with them the keys.

use std::collections::{BTreeMap, HashSet};
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use gantry_host_api::pipeline::ShaderStage;
use gfx10_spv::spirv::F32DenormMode;

use super::rebuild::WORKER_STACK_BYTES;
use super::record::{Capture, CaptureInput, CapturePipelineKind, InputRecord, PipelineRecord};
use super::writer::{ShaderCapture, ShaderCaptureLimits};
use crate::graphics_translation::translate_graphics_stages;
use crate::mesh_translation::translate_mesh_stages;
use crate::root_sig::NyrsRootSignature;
use crate::shader::{ShaderCache, ShaderCompileOptions};

/// The captured graphics and mesh pipelines whose stages a launch asked for.
pub(super) struct LaunchPipelines<'a> {
    capture: &'a Capture,
    records: Vec<&'a PipelineRecord>,
    f32_denorm_mode: F32DenormMode,
    max_words: u64,
    jobs: usize,
}

/// What one pass over the pipelines asked a cache for.
pub(super) struct Asked {
    /// By input identity.
    pub(super) inputs: BTreeMap<[u8; 32], CaptureInput>,
    /// Identities of those without a usable translation.
    pub(super) refused: HashSet<[u8; 32]>,
}

/// A directory for the records of one pass, removed afterwards.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-launch-requests-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        if dir.exists() {
            std::fs::remove_dir_all(&dir)?;
        }
        std::fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl<'a> LaunchPipelines<'a> {
    /// A pipeline counts when every stage has an input with its root signature, or one of them
    /// was refused, after which a launch does not ask for the others.
    pub(super) fn new(
        capture: &'a Capture,
        f32_denorm_mode: F32DenormMode,
        max_words: u64,
        jobs: usize,
    ) -> Self {
        let mut asked = HashSet::new();
        let mut refused = HashSet::new();
        for (id, input) in &capture.inputs {
            let Some(root_sig) = &input.record.root_sig else {
                continue;
            };
            let name = (input.record.blob, root_sig.as_slice());
            asked.insert(name);
            if capture.refusals.contains_key(id) {
                refused.insert(name);
            }
        }
        let records = capture
            .pipelines
            .values()
            .filter(|p| p.kind != CapturePipelineKind::Compute)
            .filter(|p| {
                let name = |&(_, blob): &(ShaderStage, [u8; 32])| (blob, p.root_sig.as_slice());
                p.stages.iter().all(|s| asked.contains(&name(s)))
                    || p.stages.iter().any(|s| refused.contains(&name(s)))
            })
            .collect();
        Self {
            capture,
            records,
            f32_denorm_mode,
            max_words,
            jobs,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether one of the pipelines names `blob` with `root_sig`.
    pub(super) fn names(&self) -> HashSet<([u8; 32], &'a [u8])> {
        self.records
            .iter()
            .flat_map(|p| {
                p.stages
                    .iter()
                    .map(|&(_, blob)| (blob, p.root_sig.as_slice()))
            })
            .collect()
    }

    /// Translate the stages of every pipeline on `cache`, as pipeline creation does.
    pub(super) fn run(&self, cache: &mut ShaderCache) -> io::Result<Asked> {
        let scratch = Scratch::new()?;
        let limits = ShaderCaptureLimits {
            max_disk_bytes: u64::MAX,
            max_queued_bytes: usize::MAX,
            ..ShaderCaptureLimits::default()
        };
        let recorder = ShaderCapture::open(&scratch.0, limits).map_err(io::Error::other)?;
        cache.set_capture(Some(Arc::clone(&recorder)));
        let result = self.translate_all(cache);
        cache.set_capture(None);
        result?;
        let summary = recorder.flush();
        drop(recorder);
        let lost = summary.dropped_queue
            + summary.dropped_disk_limit
            + summary.write_errors
            + summary.inputs_missing;
        if lost != 0 {
            return Err(io::Error::other(format!(
                "{lost} requests of the launch pass were not recorded"
            )));
        }
        read_asked(&scratch.0)
    }

    fn translate_all(&self, cache: &ShaderCache) -> io::Result<()> {
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| -> io::Result<()> {
            for _ in 0..self.jobs.clamp(1, self.records.len().max(1)) {
                std::thread::Builder::new()
                    .name("nyxia-launch-requests".to_string())
                    .stack_size(WORKER_STACK_BYTES)
                    .spawn_scoped(scope, || {
                        while let Some(record) =
                            self.records.get(next.fetch_add(1, Ordering::Relaxed))
                        {
                            // A stage that fails or panics is what the launch would see too; the
                            // rebuild of its input reports it.
                            let _ = catch_unwind(AssertUnwindSafe(|| {
                                self.translate(cache, record);
                            }));
                        }
                    })?;
            }
            Ok(())
        })
    }

    fn translate(&self, cache: &ShaderCache, record: &PipelineRecord) {
        let Some(root_sig) = NyrsRootSignature::decode(&record.root_sig) else {
            return;
        };
        let shaders: Option<Vec<(ShaderStage, Vec<u8>)>> = record
            .stages
            .iter()
            .map(|&(stage, blob)| self.capture.load_blob(&blob).map(|bytes| (stage, bytes)))
            .collect();
        let Some(shaders) = shaders else {
            return;
        };
        let pixel = shaders
            .iter()
            .find(|(stage, _)| *stage == ShaderStage::Fragment)
            .map(|(_, bytes)| bytes.as_slice());
        let Some((_, producer)) = shaders
            .iter()
            .find(|(stage, _)| *stage != ShaderStage::Fragment)
        else {
            return;
        };
        let max_words = usize::try_from(self.max_words).unwrap_or(usize::MAX);
        match record.kind {
            CapturePipelineKind::Graphics => {
                let _ = translate_graphics_stages(
                    cache,
                    &root_sig,
                    producer,
                    pixel,
                    self.f32_denorm_mode,
                    max_words,
                    None,
                );
            }
            CapturePipelineKind::Mesh => {
                let _ = translate_mesh_stages(
                    cache,
                    &root_sig,
                    producer,
                    pixel,
                    self.f32_denorm_mode,
                    max_words,
                    None,
                );
            }
            CapturePipelineKind::Compute => {}
        }
    }
}

fn read_asked(dir: &Path) -> io::Result<Asked> {
    let read = Capture::read(dir)?;
    Ok(Asked {
        refused: read.refusals.keys().copied().collect(),
        inputs: read.inputs,
    })
}

/// Whether `cache` holds the entry that `record` asks for.
pub(super) fn holds(
    cache: &ShaderCache,
    bytes: &[u8],
    record: &InputRecord,
    options: ShaderCompileOptions,
) -> bool {
    let root_sig = record
        .root_sig
        .as_deref()
        .and_then(NyrsRootSignature::decode);
    cache.contains_entry(bytes, record.stage, root_sig.as_ref(), options)
}
