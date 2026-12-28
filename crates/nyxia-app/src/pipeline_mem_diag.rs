//! Offline per-pipeline memory attribution tool (`--pipeline-mem-diag`).
//!
//! Replays compiled SPIR-V entries from a persistent v6 Nyxia shader disk cache
//! (`NYXSPVC\0`) directly against a [`HostGpu`] without launching any title,
//! measuring host process memory (private bytes, working set) and Gantry
//! [`HostGpu::memory_stats`] / [`HostGpu::memory_budget_usage`] across
//! baseline, post-cache-load, post-host-init, per-batch, and optional
//! post-destroy checkpoints.
//!
//! - **Compute entries** are replayed 1:1 via `create_compute_pipeline` using a
//!   root signature inferred from the module's SPIR-V push-constant block.
//! - **Graphics entries** (`vertex`, `fragment`) cannot be reconstructed
//!   faithfully from single-stage shader cache entries alone; they are replayed
//!   as clearly-labelled synthetic attachment-less graphics pipelines
//!   (`"synthetic_graphics": true`) paired with a minimal stub opposite stage to
//!   establish a lower bound.
//! - **Task / Mesh / unknown stages** are counted as `skipped` with explicit
//!   reason tokens and never abort the run.
//! - **Strict privacy:** no host file paths, title names, user names, or shader
//!   disassembly are ever written to stdout or JSON. Entries are identified by
//!   ordinal, 16-hex-char BLAKE3 digest prefix, stage, and SPIR-V word count.

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use gantry_host::context::Context as GantryContext;
use gantry_host::vkhost::VkHost;
use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::device::{HostMemoryStats, MemoryBudgetUsage};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState,
    RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage, TableRange,
};
use gantry_host_api::{ComputePipelineId, GraphicsPipelineId, HostGpu, RootSignatureId};
use nyxia_d3d12::{
    ShaderCache, ShaderCacheEntriesSnapshot, ShaderDiskCacheLoadOutcome, TRANSLATOR_BUCKET_COUNT,
    TranslatorBucket,
};
use serde::{Deserialize, Serialize};

use crate::boot_summary::{PipelineCacheSummary, write_bytes_atomic};
use crate::perf_hud::query_process_memory_detail;
use crate::pipeline_cache::load_pipeline_cache_bytes_with_outcome;

/// JSON report schema version emitted by `--pipeline-mem-diag --json-report`.
pub(crate) const SCHEMA_VERSION: u32 = 1;

/// Default number of created pipelines per memory checkpoint batch.
pub(crate) const DEFAULT_BATCH_SIZE: usize = 16;

/// Default number of top heaviest pipelines / batches included in reports.
pub(crate) const DEFAULT_TOP_N: usize = 15;

/// Number of hex characters exposed in opaque entry digest prefixes (`8` bytes).
const DIGEST_PREFIX_BYTES: usize = 8;

/// Stage tags matching `nyxia_d3d12::shader::stage_key`.
const STAGE_TAG_VERTEX: u8 = 0;
const STAGE_TAG_FRAGMENT: u8 = 1;
const STAGE_TAG_COMPUTE: u8 = 2;
const STAGE_TAG_TASK: u8 = 3;
const STAGE_TAG_MESH: u8 = 4;

/// Ordered SPIR-V word-size bucket labels used in rollups.
const WORD_BUCKET_ORDER: [&str; 5] = ["<1k", "1k-10k", "10k-50k", "50k-200k", "200k+"];

/// D3D12 root signature cost limit enforced by `gantry-host` (`RFC 0008`).
const D3D12_ROOT_DWORDS_LIMIT: u32 = 64;

/// Single-range SRV descriptor table used when reconstructing `uvec2` root slots.
const SINGLE_SRV_RANGE: [TableRange; 1] = [TableRange::new(DescriptorKind::ShaderResourceView, 1)];

/// Filter selecting which shader stages to replay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum StageFilter {
    /// Replay compute shaders only (faithful 1:1 pipelines).
    Compute,
    /// Replay graphics stages only (synthetic attachment-less lower bound).
    Graphics,
    /// Replay both compute and graphics stages (default).
    #[default]
    All,
}

impl StageFilter {
    /// Parse a CLI `--stage` value for `--pipeline-mem-diag`.
    pub(crate) fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "compute" => Ok(Self::Compute),
            "graphics" => Ok(Self::Graphics),
            "all" => Ok(Self::All),
            _ => bail!("--stage for --pipeline-mem-diag must be compute, graphics, or all"),
        }
    }

    /// Stable lowercase token used in CLI, JSON, and stdout output.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Graphics => "graphics",
            Self::All => "all",
        }
    }

    fn matches_stage_tag(self, stage_tag: u8) -> bool {
        match self {
            Self::Compute => stage_tag == STAGE_TAG_COMPUTE,
            Self::Graphics => matches!(
                stage_tag,
                STAGE_TAG_VERTEX | STAGE_TAG_FRAGMENT | STAGE_TAG_TASK | STAGE_TAG_MESH
            ),
            Self::All => true,
        }
    }
}

/// Injectable process-memory snapshot for deterministic CPU-only unit testing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ProcessMemorySample {
    pub(crate) private_bytes: Option<u64>,
    pub(crate) working_set_bytes: Option<u64>,
    pub(crate) peak_private_bytes: Option<u64>,
    pub(crate) peak_working_set_bytes: Option<u64>,
}

/// Runtime options passed to the replay engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DiagRunOptions {
    pub(crate) stage_filter: StageFilter,
    pub(crate) max_pipelines: Option<usize>,
    pub(crate) batch_size: usize,
    pub(crate) destroy_pipelines_at_end: bool,
    pub(crate) top_n: usize,
}

impl Default for DiagRunOptions {
    fn default() -> Self {
        Self {
            stage_filter: StageFilter::All,
            max_pipelines: None,
            batch_size: DEFAULT_BATCH_SIZE,
            destroy_pipelines_at_end: false,
            top_n: DEFAULT_TOP_N,
        }
    }
}

/// Serializable subset of `gantry_host_api::device::HostMemoryStats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct GpuMemoryStatsJson {
    pub(crate) total_gpu_allocated_bytes: u64,
    pub(crate) allocator_block_bytes: u64,
    pub(crate) allocator_used_bytes: u64,
    pub(crate) dedicated_or_placed_heap_bytes: u64,
    pub(crate) imported_host_bytes: u64,
    pub(crate) cached_shader_modules: u64,
    pub(crate) cached_shader_module_spirv_bytes: u64,
    pub(crate) live_graphics_pipelines: u64,
    pub(crate) live_compute_pipelines: u64,
    pub(crate) live_image_views: u64,
    pub(crate) live_samplers: u64,
}

impl From<HostMemoryStats> for GpuMemoryStatsJson {
    fn from(s: HostMemoryStats) -> Self {
        Self {
            total_gpu_allocated_bytes: s.total_gpu_allocated_bytes(),
            allocator_block_bytes: s.allocator_block_bytes(),
            allocator_used_bytes: s.allocator_used_bytes(),
            dedicated_or_placed_heap_bytes: s.dedicated_or_placed_heap_bytes,
            imported_host_bytes: s.imported_host_bytes,
            cached_shader_modules: s.cached_shader_modules,
            cached_shader_module_spirv_bytes: s.cached_shader_module_spirv_bytes,
            live_graphics_pipelines: s.live_graphics_pipelines,
            live_compute_pipelines: s.live_compute_pipelines,
            live_image_views: s.live_image_views,
            live_samplers: s.live_samplers,
        }
    }
}

/// Combined host process + GPU memory sample recorded at each checkpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct MemorySampleJson {
    pub(crate) private_bytes: Option<u64>,
    pub(crate) working_set_bytes: Option<u64>,
    pub(crate) peak_private_bytes: Option<u64>,
    pub(crate) peak_working_set_bytes: Option<u64>,
    pub(crate) gpu_memory_stats: Option<GpuMemoryStatsJson>,
    pub(crate) vram_usage_bytes: Option<u64>,
    pub(crate) vram_budget_bytes: Option<u64>,
}

/// Signed delta between two [`MemorySampleJson`] values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct MemoryDeltaJson {
    pub(crate) private_bytes: Option<i64>,
    pub(crate) working_set_bytes: Option<i64>,
    pub(crate) cached_shader_modules: Option<i64>,
    pub(crate) cached_shader_module_spirv_bytes: Option<i64>,
    pub(crate) live_graphics_pipelines: Option<i64>,
    pub(crate) live_compute_pipelines: Option<i64>,
    pub(crate) total_gpu_allocated_bytes: Option<i64>,
    pub(crate) vram_usage_bytes: Option<i64>,
}

impl MemoryDeltaJson {
    fn between(from: &MemorySampleJson, to: &MemorySampleJson) -> Self {
        Self {
            private_bytes: opt_diff(from.private_bytes, to.private_bytes),
            working_set_bytes: opt_diff(from.working_set_bytes, to.working_set_bytes),
            cached_shader_modules: opt_diff(
                from.gpu_memory_stats.map(|s| s.cached_shader_modules),
                to.gpu_memory_stats.map(|s| s.cached_shader_modules),
            ),
            cached_shader_module_spirv_bytes: opt_diff(
                from.gpu_memory_stats
                    .map(|s| s.cached_shader_module_spirv_bytes),
                to.gpu_memory_stats
                    .map(|s| s.cached_shader_module_spirv_bytes),
            ),
            live_graphics_pipelines: opt_diff(
                from.gpu_memory_stats.map(|s| s.live_graphics_pipelines),
                to.gpu_memory_stats.map(|s| s.live_graphics_pipelines),
            ),
            live_compute_pipelines: opt_diff(
                from.gpu_memory_stats.map(|s| s.live_compute_pipelines),
                to.gpu_memory_stats.map(|s| s.live_compute_pipelines),
            ),
            total_gpu_allocated_bytes: opt_diff(
                from.gpu_memory_stats.map(|s| s.total_gpu_allocated_bytes),
                to.gpu_memory_stats.map(|s| s.total_gpu_allocated_bytes),
            ),
            vram_usage_bytes: opt_diff(from.vram_usage_bytes, to.vram_usage_bytes),
        }
    }
}

/// One named measurement checkpoint along the replay timeline.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct CheckpointJson {
    pub(crate) label: String,
    pub(crate) pipelines_created: usize,
    pub(crate) sample: MemorySampleJson,
    pub(crate) delta_from_prev: MemoryDeltaJson,
    pub(crate) delta_from_baseline: MemoryDeltaJson,
}

/// Privacy-safe summary of loading the v6 `.spvcache` file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DiskCacheLoadJson {
    pub(crate) status: String,
    pub(crate) file_bytes: u64,
    pub(crate) loaded_compiled: u64,
    pub(crate) loaded_exceeded_budget: u64,
    pub(crate) loaded_failed: u64,
    pub(crate) loaded_by_bucket: BTreeMap<String, u64>,
    pub(crate) dropped_by_bucket: BTreeMap<String, u64>,
    pub(crate) dropped_total: u64,
    pub(crate) materialize_failed: u64,
}

impl DiskCacheLoadJson {
    fn from_outcome(outcome: ShaderDiskCacheLoadOutcome, materialize_failed: u64) -> Self {
        let mut loaded_by_bucket = BTreeMap::new();
        let mut dropped_by_bucket = BTreeMap::new();
        let mut dropped_total = 0u64;
        for i in 0..TRANSLATOR_BUCKET_COUNT {
            let name = TranslatorBucket::ALL[i].as_str().to_owned();
            loaded_by_bucket.insert(name.clone(), outcome.loaded_by_bucket[i]);
            dropped_by_bucket.insert(name, outcome.dropped_by_bucket[i]);
            dropped_total = dropped_total.saturating_add(outcome.dropped_by_bucket[i]);
        }
        Self {
            status: outcome.status.as_str().to_owned(),
            file_bytes: outcome.file_bytes,
            loaded_compiled: outcome.loaded_compiled,
            loaded_exceeded_budget: outcome.loaded_exceeded_budget,
            loaded_failed: outcome.loaded_failed,
            loaded_by_bucket,
            dropped_by_bucket,
            dropped_total,
            materialize_failed,
        }
    }
}

/// Privacy-safe summary of optional `VkPipelineCache` seeding.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PipelineCacheSeedJson {
    pub(crate) supplied: bool,
    pub(crate) load_outcome: String,
    pub(crate) supplied_bytes: u64,
    pub(crate) init_status: Option<String>,
    pub(crate) post_init_bytes: Option<u64>,
    pub(crate) empty_baseline_bytes: Option<u64>,
    pub(crate) driver_retained_data: Option<bool>,
    pub(crate) replaced_with_empty: Option<bool>,
    pub(crate) reject_reason: Option<String>,
}

impl PipelineCacheSeedJson {
    pub(crate) fn not_supplied() -> Self {
        Self {
            supplied: false,
            load_outcome: "not_supplied".to_owned(),
            ..Self::default()
        }
    }

    fn from_summary(summary: &PipelineCacheSummary) -> Self {
        Self {
            supplied: true,
            load_outcome: summary.load_outcome.clone(),
            supplied_bytes: summary.supplied_bytes,
            init_status: Some(summary.status.clone()),
            post_init_bytes: summary.post_init_bytes,
            empty_baseline_bytes: summary.empty_baseline_bytes,
            driver_retained_data: summary.driver_retained_data,
            replaced_with_empty: Some(summary.replaced_with_empty),
            reject_reason: summary.reject_reason.clone(),
        }
    }
}

/// Aggregate pipeline replay counters.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct TotalsJson {
    pub(crate) snapshot_compiled: usize,
    pub(crate) snapshot_exceeded_budget: u64,
    pub(crate) snapshot_failed: u64,
    pub(crate) filtered_out_stage: usize,
    pub(crate) filtered_out_max: usize,
    pub(crate) attempted: usize,
    pub(crate) created_compute: usize,
    pub(crate) created_graphics: usize,
    pub(crate) skipped: usize,
    pub(crate) failed: usize,
    pub(crate) skip_reasons: BTreeMap<String, u64>,
    pub(crate) fail_reasons: BTreeMap<String, u64>,
}

/// Aggregated statistics for a stage or SPIR-V word-size bucket.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RollupRowJson {
    pub(crate) key: String,
    pub(crate) attempted: u64,
    pub(crate) created: u64,
    pub(crate) skipped: u64,
    pub(crate) failed: u64,
    pub(crate) total_spirv_words: u64,
    pub(crate) attributed_private_delta_bytes: i64,
    pub(crate) attributed_working_set_delta_bytes: i64,
}

/// Per-batch measurement record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct BatchRecordJson {
    pub(crate) batch_index: usize,
    pub(crate) start_ordinal: usize,
    pub(crate) end_ordinal: usize,
    pub(crate) count: usize,
    pub(crate) first_digest_prefix: String,
    pub(crate) stage_mix: BTreeMap<String, usize>,
    pub(crate) total_spirv_words: u64,
    pub(crate) synthetic_graphics: bool,
    pub(crate) delta_private_bytes: Option<i64>,
    pub(crate) normalized_private_bytes_per_pipeline: Option<i64>,
    pub(crate) delta_working_set_bytes: Option<i64>,
    pub(crate) checkpoint: CheckpointJson,
}

/// One entry in the deterministic top-N heaviest-pipelines ranking.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct TopPipelineJson {
    pub(crate) ordinal: usize,
    pub(crate) digest_prefix: String,
    pub(crate) stage: String,
    pub(crate) spirv_words: usize,
    pub(crate) synthetic_graphics: bool,
    pub(crate) batch_index: usize,
    pub(crate) normalized_private_bytes: Option<i64>,
    pub(crate) normalized_working_set_bytes: Option<i64>,
}

/// Post-destroy reclaim summary emitted when `--destroy-pipelines-at-end` is set.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ReclaimSummaryJson {
    pub(crate) destroyed_compute_pipelines: usize,
    pub(crate) destroyed_graphics_pipelines: usize,
    pub(crate) destroyed_root_signatures: usize,
    /// `post_destroy - pre_destroy` (negative means memory was returned).
    pub(crate) private_delta_bytes: Option<i64>,
    /// `post_destroy - pre_destroy` (negative means memory was returned).
    pub(crate) working_set_delta_bytes: Option<i64>,
    /// `post_destroy - pre_destroy` (negative means memory was returned).
    pub(crate) vram_usage_delta_bytes: Option<i64>,
    pub(crate) note: String,
}

/// Top-level versioned JSON report for `--pipeline-mem-diag`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PipelineMemDiagReport {
    pub(crate) schema_version: u32,
    pub(crate) synthetic_graphics: bool,
    pub(crate) stage_filter: String,
    pub(crate) batch_size: usize,
    pub(crate) max_pipelines: Option<usize>,
    pub(crate) destroy_pipelines_at_end: bool,
    pub(crate) adapter_name: Option<String>,
    pub(crate) disk_cache: DiskCacheLoadJson,
    pub(crate) pipeline_cache: PipelineCacheSeedJson,
    pub(crate) totals: TotalsJson,
    pub(crate) checkpoints: Vec<CheckpointJson>,
    pub(crate) batches: Vec<BatchRecordJson>,
    pub(crate) by_stage: Vec<RollupRowJson>,
    pub(crate) by_word_bucket: Vec<RollupRowJson>,
    pub(crate) top_pipelines: Vec<TopPipelineJson>,
    pub(crate) top_batches: Vec<BatchRecordJson>,
    pub(crate) reclaim: Option<ReclaimSummaryJson>,
    pub(crate) notes: Vec<String>,
}

/// Host initialization result returned by the caller-supplied factory.
pub(crate) struct InitializedHost {
    pub(crate) host: Arc<dyn HostGpu>,
    pub(crate) adapter_name: Option<String>,
    pub(crate) pipeline_cache: PipelineCacheSeedJson,
}

/// Real CLI entry point for `--pipeline-mem-diag`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_pipeline_mem_diag_cli(
    spvcache_path: &Path,
    pipeline_cache_path: Option<&Path>,
    device: Option<usize>,
    validation: bool,
    stage_filter: StageFilter,
    max_pipelines: Option<usize>,
    batch_size: usize,
    destroy_pipelines_at_end: bool,
    json_report: Option<&Path>,
) -> Result<()> {
    let opts = DiagRunOptions {
        stage_filter,
        max_pipelines,
        batch_size: batch_size.max(1),
        destroy_pipelines_at_end,
        top_n: DEFAULT_TOP_N,
    };

    let baseline = sample_process_memory();
    let (cache, disk_outcome) = ShaderCache::load_from_path(spvcache_path);
    let snapshot = cache.compiled_entries_snapshot();
    // Drop the cache promptly so snapshot words are not duplicated against
    // resident raw entries during pipeline replay.
    drop(cache);
    let post_cache = sample_process_memory();

    let report = run_replay_with_host(
        &snapshot,
        disk_outcome,
        opts,
        baseline,
        post_cache,
        || init_vk_host(device, validation, pipeline_cache_path),
        sample_process_memory,
    )?;

    if let Some(path) = json_report {
        let json = report_to_json_string(&report)?;
        write_bytes_atomic(path, json.as_bytes(), "--json-report", true)?;
    }

    let text = render_text_report(&report);
    let stdout = io::stdout();
    crate::write_report_and_flush(stdout.lock(), &text)?;
    Ok(())
}

fn init_vk_host(
    device: Option<usize>,
    validation: bool,
    pipeline_cache_path: Option<&Path>,
) -> Result<InitializedHost> {
    let vk_ctx = GantryContext::new(validation, device, None)
        .map_err(|e| anyhow::anyhow!("Vulkan 1.3 initialization failed: {e}"))?;
    if let Some(cache_path) = pipeline_cache_path {
        let (initial_bytes, load_outcome, load_warn) =
            load_pipeline_cache_bytes_with_outcome(cache_path);
        if let Some(warn) = load_warn {
            eprintln!("[nyxia-pipe-mem] pipeline_cache warning: {warn}");
        }
        let vk_host = Arc::new(
            VkHost::with_pipeline_cache(vk_ctx, &initial_bytes)
                .map_err(|e| anyhow::anyhow!("Gantry VkHost creation failed: {e}"))?,
        );
        let cache_init_status = vk_host.pipeline_cache_init_status();
        let summary = PipelineCacheSummary::from_init_status(cache_init_status, load_outcome);
        #[cfg(windows)]
        if let Some(warn) = crate::pipeline_cache::current_exe_amd_pipeline_cache_warning(
            vk_host.adapter_info().vendor_id,
            initial_bytes.len(),
        ) {
            eprintln!("{warn}");
        }
        let adapter_name = Some(vk_host.adapter_info().name.clone());
        Ok(InitializedHost {
            host: vk_host as Arc<dyn HostGpu>,
            adapter_name,
            pipeline_cache: PipelineCacheSeedJson::from_summary(&summary),
        })
    } else {
        let vk_host = Arc::new(
            VkHost::new(vk_ctx)
                .map_err(|e| anyhow::anyhow!("Gantry VkHost creation failed: {e}"))?,
        );
        let adapter_name = Some(vk_host.adapter_info().name.clone());
        Ok(InitializedHost {
            host: vk_host as Arc<dyn HostGpu>,
            adapter_name,
            pipeline_cache: PipelineCacheSeedJson::not_supplied(),
        })
    }
}

fn sample_process_memory() -> ProcessMemorySample {
    let d = query_process_memory_detail();
    ProcessMemorySample {
        private_bytes: d.private_bytes,
        working_set_bytes: d.working_set_bytes,
        peak_private_bytes: d.peak_private_bytes,
        peak_working_set_bytes: d.peak_working_set_bytes,
    }
}

fn combine_sample(
    proc_mem: ProcessMemorySample,
    gpu_stats: Option<HostMemoryStats>,
    vram: Option<MemoryBudgetUsage>,
) -> MemorySampleJson {
    MemorySampleJson {
        private_bytes: proc_mem.private_bytes,
        working_set_bytes: proc_mem.working_set_bytes,
        peak_private_bytes: proc_mem.peak_private_bytes,
        peak_working_set_bytes: proc_mem.peak_working_set_bytes,
        gpu_memory_stats: gpu_stats.map(GpuMemoryStatsJson::from),
        vram_usage_bytes: vram.map(|v| v.device_local_usage),
        vram_budget_bytes: vram.map(|v| v.device_local_budget),
    }
}

fn push_checkpoint(
    checkpoints: &mut Vec<CheckpointJson>,
    label: impl Into<String>,
    pipelines_created: usize,
    sample: MemorySampleJson,
    baseline: &MemorySampleJson,
) -> CheckpointJson {
    let prev = checkpoints.last().map_or(baseline, |c| &c.sample);
    let cp = CheckpointJson {
        label: label.into(),
        pipelines_created,
        sample,
        delta_from_prev: MemoryDeltaJson::between(prev, &sample),
        delta_from_baseline: MemoryDeltaJson::between(baseline, &sample),
    };
    checkpoints.push(cp.clone());
    cp
}

struct CreatedEntryMeta {
    ordinal: usize,
    digest_prefix: String,
    stage: &'static str,
    spirv_words: usize,
    synthetic_graphics: bool,
    word_bucket: &'static str,
}

/// Core replay engine generic over `Arc<dyn HostGpu>` and an injectable process
/// memory sampler so deterministic CPU-only tests run on `MockHost`.
pub(crate) fn run_replay_with_host<Init, Sample>(
    snapshot: &ShaderCacheEntriesSnapshot,
    disk_outcome: ShaderDiskCacheLoadOutcome,
    opts: DiagRunOptions,
    baseline_proc: ProcessMemorySample,
    post_cache_proc: ProcessMemorySample,
    init_host: Init,
    mut sample_proc: Sample,
) -> Result<PipelineMemDiagReport>
where
    Init: FnOnce() -> Result<InitializedHost>,
    Sample: FnMut() -> ProcessMemorySample,
{
    let batch_size = opts.batch_size.max(1);
    let baseline_sample = combine_sample(baseline_proc, None, None);
    let post_cache_sample = combine_sample(post_cache_proc, None, None);

    let mut checkpoints = Vec::new();
    push_checkpoint(
        &mut checkpoints,
        "baseline",
        0,
        baseline_sample,
        &baseline_sample,
    );
    push_checkpoint(
        &mut checkpoints,
        "post_shader_cache_load",
        0,
        post_cache_sample,
        &baseline_sample,
    );

    let init = init_host()?;
    let host = init.host;
    let post_host_sample = combine_sample(
        sample_proc(),
        host.memory_stats(),
        host.memory_budget_usage(),
    );
    push_checkpoint(
        &mut checkpoints,
        "post_host_init",
        0,
        post_host_sample,
        &baseline_sample,
    );

    let mut totals = TotalsJson {
        snapshot_compiled: snapshot.compiled.len(),
        snapshot_exceeded_budget: snapshot.exceeded_budget,
        snapshot_failed: snapshot.failed,
        ..TotalsJson::default()
    };

    let mut stage_rollups: BTreeMap<&'static str, RollupRowJson> = BTreeMap::new();
    let mut bucket_rollups: BTreeMap<&'static str, RollupRowJson> = WORD_BUCKET_ORDER
        .iter()
        .map(|&label| {
            (
                label,
                RollupRowJson {
                    key: label.to_owned(),
                    ..RollupRowJson::default()
                },
            )
        })
        .collect();

    let mut created_compute: Vec<ComputePipelineId> = Vec::new();
    let mut created_graphics: Vec<GraphicsPipelineId> = Vec::new();
    let mut root_sig_cache: HashMap<Vec<(u32, PushMember)>, RootSignatureId> = HashMap::new();
    let mut stub_vs_cache: HashMap<Vec<(u32, PushMember)>, Vec<u32>> = HashMap::new();
    let mut stub_fs_cache: HashMap<Vec<(u32, PushMember)>, Vec<u32>> = HashMap::new();
    let mut empty_root_sig: Option<RootSignatureId> = None;

    let max_root_dwords = host.features().max_root_constants_dwords;
    let mut any_synthetic_graphics = false;

    let mut batches: Vec<BatchRecordJson> = Vec::new();
    let mut all_created_entries: Vec<TopPipelineJson> = Vec::new();
    let mut current_batch: Vec<CreatedEntryMeta> = Vec::new();
    let mut next_batch_index = 0usize;

    let mut flush_batch = |batch: &mut Vec<CreatedEntryMeta>,
                           batches: &mut Vec<BatchRecordJson>,
                           all_created: &mut Vec<TopPipelineJson>,
                           checkpoints: &mut Vec<CheckpointJson>,
                           stage_rollups: &mut BTreeMap<&'static str, RollupRowJson>,
                           bucket_rollups: &mut BTreeMap<&'static str, RollupRowJson>,
                           total_created: usize,
                           sample_proc: &mut Sample| {
        if batch.is_empty() {
            return;
        }
        let sample = combine_sample(
            sample_proc(),
            host.memory_stats(),
            host.memory_budget_usage(),
        );
        let batch_index = next_batch_index;
        next_batch_index += 1;
        let cp = push_checkpoint(
            checkpoints,
            format!("batch_{batch_index:04}"),
            total_created,
            sample,
            &baseline_sample,
        );
        let count = batch.len();
        let count_i128 = count as i128;
        let delta_priv = cp.delta_from_prev.private_bytes;
        let delta_ws = cp.delta_from_prev.working_set_bytes;
        let norm_priv = delta_priv.map(|d| (i128::from(d) / count_i128) as i64);
        let norm_ws = delta_ws.map(|d| (i128::from(d) / count_i128) as i64);

        let mut stage_mix = BTreeMap::new();
        let mut total_words = 0u64;
        let mut batch_synthetic = false;
        let start_ordinal = batch[0].ordinal;
        let end_ordinal = batch[count - 1].ordinal;
        let first_digest_prefix = batch[0].digest_prefix.clone();

        for item in batch.drain(..) {
            *stage_mix.entry(item.stage.to_owned()).or_insert(0) += 1;
            total_words = total_words.saturating_add(item.spirv_words as u64);
            batch_synthetic |= item.synthetic_graphics;

            if let Some(d) = norm_priv {
                let row = stage_rollups
                    .entry(item.stage)
                    .or_insert_with(|| RollupRowJson {
                        key: item.stage.to_owned(),
                        ..RollupRowJson::default()
                    });
                row.attributed_private_delta_bytes =
                    row.attributed_private_delta_bytes.saturating_add(d);
                if let Some(brow) = bucket_rollups.get_mut(item.word_bucket) {
                    brow.attributed_private_delta_bytes =
                        brow.attributed_private_delta_bytes.saturating_add(d);
                }
            }
            if let Some(d) = norm_ws {
                let row = stage_rollups
                    .entry(item.stage)
                    .or_insert_with(|| RollupRowJson {
                        key: item.stage.to_owned(),
                        ..RollupRowJson::default()
                    });
                row.attributed_working_set_delta_bytes =
                    row.attributed_working_set_delta_bytes.saturating_add(d);
                if let Some(brow) = bucket_rollups.get_mut(item.word_bucket) {
                    brow.attributed_working_set_delta_bytes =
                        brow.attributed_working_set_delta_bytes.saturating_add(d);
                }
            }

            all_created.push(TopPipelineJson {
                ordinal: item.ordinal,
                digest_prefix: item.digest_prefix,
                stage: item.stage.to_owned(),
                spirv_words: item.spirv_words,
                synthetic_graphics: item.synthetic_graphics,
                batch_index,
                normalized_private_bytes: norm_priv,
                normalized_working_set_bytes: norm_ws,
            });
        }

        batches.push(BatchRecordJson {
            batch_index,
            start_ordinal,
            end_ordinal,
            count,
            first_digest_prefix,
            stage_mix,
            total_spirv_words: total_words,
            synthetic_graphics: batch_synthetic,
            delta_private_bytes: delta_priv,
            normalized_private_bytes_per_pipeline: norm_priv,
            delta_working_set_bytes: delta_ws,
            checkpoint: cp,
        });
    };

    for (ordinal, entry) in snapshot.compiled.iter().enumerate() {
        if !opts.stage_filter.matches_stage_tag(entry.stage_tag) {
            totals.filtered_out_stage += 1;
            continue;
        }
        if let Some(max) = opts.max_pipelines
            && totals.attempted >= max
        {
            totals.filtered_out_max += 1;
            continue;
        }

        totals.attempted += 1;
        let stage = stage_label(entry.stage_tag);
        let word_bucket = word_bucket_label(entry.word_count);
        let digest_prefix = format_digest_prefix(&entry.digest);

        let stage_row = stage_rollups.entry(stage).or_insert_with(|| RollupRowJson {
            key: stage.to_owned(),
            ..RollupRowJson::default()
        });
        stage_row.attempted = stage_row.attempted.saturating_add(1);
        stage_row.total_spirv_words = stage_row
            .total_spirv_words
            .saturating_add(entry.word_count as u64);

        let bucket_row = bucket_rollups
            .get_mut(word_bucket)
            .expect("all word bucket keys pre-populated");
        bucket_row.attempted = bucket_row.attempted.saturating_add(1);
        bucket_row.total_spirv_words = bucket_row
            .total_spirv_words
            .saturating_add(entry.word_count as u64);

        if entry.words.is_empty() {
            record_skip(&mut totals, stage_row, bucket_row, "empty_spirv");
            continue;
        }

        match entry.stage_tag {
            STAGE_TAG_COMPUTE => {
                let info = scan_spirv_meta(&entry.words, EXEC_MODEL_GL_COMPUTE);
                let rs = match get_or_create_root_sig(
                    host.as_ref(),
                    &info.push_members,
                    max_root_dwords,
                    &mut root_sig_cache,
                    &mut empty_root_sig,
                ) {
                    Ok(id) => id,
                    Err(reason) => {
                        record_fail(&mut totals, stage_row, bucket_row, reason);
                        continue;
                    }
                };
                let entry_point = info.entry_point.as_deref().unwrap_or("main");
                let mut desc = ComputePipelineDesc::new(
                    rs,
                    ShaderDesc::new(
                        ShaderStage::Compute,
                        ShaderCode::Spirv(&entry.words),
                        entry_point,
                    ),
                );
                if let Some(sg) = entry.required_subgroup_size {
                    desc = desc.with_subgroup_size(sg);
                }
                match host.create_compute_pipeline(&desc) {
                    Ok(id) => {
                        created_compute.push(id);
                        totals.created_compute += 1;
                        stage_row.created = stage_row.created.saturating_add(1);
                        bucket_row.created = bucket_row.created.saturating_add(1);
                        current_batch.push(CreatedEntryMeta {
                            ordinal,
                            digest_prefix,
                            stage,
                            spirv_words: entry.word_count,
                            synthetic_graphics: false,
                            word_bucket,
                        });
                    }
                    Err(err) => {
                        record_fail(&mut totals, stage_row, bucket_row, err.message());
                    }
                }
            }
            STAGE_TAG_VERTEX => {
                any_synthetic_graphics = true;
                let info = scan_spirv_meta(&entry.words, EXEC_MODEL_VERTEX);
                let rs = match get_or_create_root_sig(
                    host.as_ref(),
                    &info.push_members,
                    max_root_dwords,
                    &mut root_sig_cache,
                    &mut empty_root_sig,
                ) {
                    Ok(id) => id,
                    Err(reason) => {
                        record_fail(&mut totals, stage_row, bucket_row, reason);
                        continue;
                    }
                };
                let key = if info.push_members_supported {
                    info.push_members.clone()
                } else {
                    Vec::new()
                };
                let stub_fs = stub_fs_cache
                    .entry(key)
                    .or_insert_with_key(|members| build_stub_fragment_spirv(members));
                let vs_entry = info.entry_point.as_deref().unwrap_or("main");
                let desc = GraphicsPipelineDesc {
                    root_signature: rs,
                    vertex: ShaderDesc::new(
                        ShaderStage::Vertex,
                        ShaderCode::Spirv(&entry.words),
                        vs_entry,
                    ),
                    fragment: ShaderDesc::new(
                        ShaderStage::Fragment,
                        ShaderCode::Spirv(stub_fs),
                        "main",
                    ),
                    vertices: &[],
                    topology: PrimitiveTopology::TriangleList,
                    render_targets: &[],
                    depth_format: None,
                    depth: DepthState::default(),
                    raster: RasterState::default(),
                    sample_count: 1,
                };
                match host.create_graphics_pipeline(&desc) {
                    Ok(id) => {
                        created_graphics.push(id);
                        totals.created_graphics += 1;
                        stage_row.created = stage_row.created.saturating_add(1);
                        bucket_row.created = bucket_row.created.saturating_add(1);
                        current_batch.push(CreatedEntryMeta {
                            ordinal,
                            digest_prefix,
                            stage,
                            spirv_words: entry.word_count,
                            synthetic_graphics: true,
                            word_bucket,
                        });
                    }
                    Err(err) => {
                        record_fail(&mut totals, stage_row, bucket_row, err.message());
                    }
                }
            }
            STAGE_TAG_FRAGMENT => {
                any_synthetic_graphics = true;
                let info = scan_spirv_meta(&entry.words, EXEC_MODEL_FRAGMENT);
                let rs = match get_or_create_root_sig(
                    host.as_ref(),
                    &info.push_members,
                    max_root_dwords,
                    &mut root_sig_cache,
                    &mut empty_root_sig,
                ) {
                    Ok(id) => id,
                    Err(reason) => {
                        record_fail(&mut totals, stage_row, bucket_row, reason);
                        continue;
                    }
                };
                let key = if info.push_members_supported {
                    info.push_members.clone()
                } else {
                    Vec::new()
                };
                let stub_vs = stub_vs_cache
                    .entry(key)
                    .or_insert_with_key(|members| build_stub_vertex_spirv(members));
                let fs_entry = info.entry_point.as_deref().unwrap_or("main");
                let desc = GraphicsPipelineDesc {
                    root_signature: rs,
                    vertex: ShaderDesc::new(
                        ShaderStage::Vertex,
                        ShaderCode::Spirv(stub_vs),
                        "main",
                    ),
                    fragment: ShaderDesc::new(
                        ShaderStage::Fragment,
                        ShaderCode::Spirv(&entry.words),
                        fs_entry,
                    ),
                    vertices: &[],
                    topology: PrimitiveTopology::TriangleList,
                    render_targets: &[],
                    depth_format: None,
                    depth: DepthState::default(),
                    raster: RasterState::default(),
                    sample_count: 1,
                };
                match host.create_graphics_pipeline(&desc) {
                    Ok(id) => {
                        created_graphics.push(id);
                        totals.created_graphics += 1;
                        stage_row.created = stage_row.created.saturating_add(1);
                        bucket_row.created = bucket_row.created.saturating_add(1);
                        current_batch.push(CreatedEntryMeta {
                            ordinal,
                            digest_prefix,
                            stage,
                            spirv_words: entry.word_count,
                            synthetic_graphics: true,
                            word_bucket,
                        });
                    }
                    Err(err) => {
                        record_fail(&mut totals, stage_row, bucket_row, err.message());
                    }
                }
            }
            STAGE_TAG_TASK => {
                record_skip(&mut totals, stage_row, bucket_row, "task_stage_unsupported");
            }
            STAGE_TAG_MESH => {
                record_skip(&mut totals, stage_row, bucket_row, "mesh_stage_unsupported");
            }
            _ => {
                record_skip(&mut totals, stage_row, bucket_row, "unknown_stage");
            }
        }

        if current_batch.len() >= batch_size {
            let total_created = totals.created_compute + totals.created_graphics;
            flush_batch(
                &mut current_batch,
                &mut batches,
                &mut all_created_entries,
                &mut checkpoints,
                &mut stage_rollups,
                &mut bucket_rollups,
                total_created,
                &mut sample_proc,
            );
        }
    }

    if !current_batch.is_empty() {
        let total_created = totals.created_compute + totals.created_graphics;
        flush_batch(
            &mut current_batch,
            &mut batches,
            &mut all_created_entries,
            &mut checkpoints,
            &mut stage_rollups,
            &mut bucket_rollups,
            total_created,
            &mut sample_proc,
        );
    }

    let reclaim = if opts.destroy_pipelines_at_end {
        let pre_destroy = checkpoints.last().map_or(baseline_sample, |cp| cp.sample);
        let destroyed_compute = created_compute.len();
        let destroyed_graphics = created_graphics.len();
        for id in created_compute.drain(..) {
            host.destroy_compute_pipeline(id);
        }
        for id in created_graphics.drain(..) {
            host.destroy_graphics_pipeline(id);
        }
        let mut destroyed_root_signatures = 0usize;
        for (_, rs) in root_sig_cache.drain() {
            host.destroy_root_signature(rs);
            destroyed_root_signatures += 1;
        }
        if let Some(rs) = empty_root_sig.take() {
            host.destroy_root_signature(rs);
            destroyed_root_signatures += 1;
        }
        let post_destroy_sample = combine_sample(
            sample_proc(),
            host.memory_stats(),
            host.memory_budget_usage(),
        );
        push_checkpoint(
            &mut checkpoints,
            "post_pipeline_destroy",
            0,
            post_destroy_sample,
            &baseline_sample,
        );
        Some(ReclaimSummaryJson {
            destroyed_compute_pipelines: destroyed_compute,
            destroyed_graphics_pipelines: destroyed_graphics,
            destroyed_root_signatures,
            private_delta_bytes: opt_diff(
                pre_destroy.private_bytes,
                post_destroy_sample.private_bytes,
            ),
            working_set_delta_bytes: opt_diff(
                pre_destroy.working_set_bytes,
                post_destroy_sample.working_set_bytes,
            ),
            vram_usage_delta_bytes: opt_diff(
                pre_destroy.vram_usage_bytes,
                post_destroy_sample.vram_usage_bytes,
            ),
            note: "host allocators and drivers may retain freed pages after vkDestroyPipeline; post-destroy deltas represent a lower bound on driver reclaim".to_owned(),
        })
    } else {
        None
    };

    // Deterministic top-N pipelines: descending normalized private bytes, then
    // ascending (stage, digest_prefix, ordinal) for stable cross-run tie-breaking.
    all_created_entries.sort_by(|a, b| {
        let a_key = a.normalized_private_bytes.unwrap_or(i64::MIN);
        let b_key = b.normalized_private_bytes.unwrap_or(i64::MIN);
        b_key
            .cmp(&a_key)
            .then_with(|| a.stage.cmp(&b.stage))
            .then_with(|| a.digest_prefix.cmp(&b.digest_prefix))
            .then_with(|| a.ordinal.cmp(&b.ordinal))
    });
    all_created_entries.truncate(opts.top_n);

    // Deterministic top-N batches: descending normalized private bytes per pipeline,
    // tie-breaking ascending by batch_index.
    let mut top_batches = batches.clone();
    top_batches.sort_by(|a, b| {
        let a_key = a.normalized_private_bytes_per_pipeline.unwrap_or(i64::MIN);
        let b_key = b.normalized_private_bytes_per_pipeline.unwrap_or(i64::MIN);
        b_key
            .cmp(&a_key)
            .then_with(|| a.batch_index.cmp(&b.batch_index))
    });
    top_batches.truncate(opts.top_n);

    let by_stage: Vec<RollupRowJson> = stage_rollups.into_values().collect();
    let by_word_bucket: Vec<RollupRowJson> = WORD_BUCKET_ORDER
        .iter()
        .filter_map(|&k| bucket_rollups.remove(k))
        .collect();

    let mut notes = vec![
        "VkShaderModule lifetime is owned internally by Gantry's lease-guarded cache; per-module destroy is not exposed — inspect cached_shader_modules and cached_shader_module_spirv_bytes at each checkpoint.".to_owned(),
        "VkPipelineCache cannot be destroyed in-process; compare cold vs warm cache RAM across separate invocations with and without --pipeline-cache.".to_owned(),
    ];
    if any_synthetic_graphics {
        notes.push(
            "synthetic_graphics=true: shader caches store single-stage modules without paired VS+PS, root signatures, vertex inputs, or render-target state; graphics entries were replayed as attachment-less pipelines paired with minimal stubs as a lower bound.".to_owned(),
        );
    }

    Ok(PipelineMemDiagReport {
        schema_version: SCHEMA_VERSION,
        synthetic_graphics: any_synthetic_graphics,
        stage_filter: opts.stage_filter.as_str().to_owned(),
        batch_size,
        max_pipelines: opts.max_pipelines,
        destroy_pipelines_at_end: opts.destroy_pipelines_at_end,
        adapter_name: init.adapter_name,
        disk_cache: DiskCacheLoadJson::from_outcome(disk_outcome, snapshot.materialize_failed),
        pipeline_cache: init.pipeline_cache,
        totals,
        checkpoints,
        batches,
        by_stage,
        by_word_bucket,
        top_pipelines: all_created_entries,
        top_batches,
        reclaim,
        notes,
    })
}

fn record_skip(
    totals: &mut TotalsJson,
    stage_row: &mut RollupRowJson,
    bucket_row: &mut RollupRowJson,
    reason: &'static str,
) {
    totals.skipped += 1;
    stage_row.skipped = stage_row.skipped.saturating_add(1);
    bucket_row.skipped = bucket_row.skipped.saturating_add(1);
    *totals.skip_reasons.entry(reason.to_owned()).or_insert(0) += 1;
}

fn record_fail(
    totals: &mut TotalsJson,
    stage_row: &mut RollupRowJson,
    bucket_row: &mut RollupRowJson,
    reason: &'static str,
) {
    totals.failed += 1;
    stage_row.failed = stage_row.failed.saturating_add(1);
    bucket_row.failed = bucket_row.failed.saturating_add(1);
    *totals.fail_reasons.entry(reason.to_owned()).or_insert(0) += 1;
}

fn opt_diff(from: Option<u64>, to: Option<u64>) -> Option<i64> {
    let a = i128::from(from?);
    let b = i128::from(to?);
    Some((b - a).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64)
}

fn stage_label(stage_tag: u8) -> &'static str {
    match stage_tag {
        STAGE_TAG_VERTEX => "vertex",
        STAGE_TAG_FRAGMENT => "fragment",
        STAGE_TAG_COMPUTE => "compute",
        STAGE_TAG_TASK => "task",
        STAGE_TAG_MESH => "mesh",
        _ => "unknown",
    }
}

/// Classify a SPIR-V word count into its reporting bucket.
pub(crate) fn word_bucket_label(word_count: usize) -> &'static str {
    if word_count < 1_000 {
        "<1k"
    } else if word_count < 10_000 {
        "1k-10k"
    } else if word_count < 50_000 {
        "10k-50k"
    } else if word_count < 200_000 {
        "50k-200k"
    } else {
        "200k+"
    }
}

fn format_digest_prefix(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(DIGEST_PREFIX_BYTES * 2);
    for byte in &digest[..DIGEST_PREFIX_BYTES] {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Serialize a [`PipelineMemDiagReport`] to deterministic pretty JSON.
pub(crate) fn report_to_json_string(report: &PipelineMemDiagReport) -> Result<String> {
    serde_json::to_string_pretty(report).context("serialize pipeline memory diagnostic JSON report")
}

fn format_opt_mib(bytes: Option<u64>) -> String {
    match bytes {
        Some(b) => format!("{:.2}", b as f64 / (1024.0 * 1024.0)),
        None => "n/a".to_owned(),
    }
}

fn format_opt_signed_mib(bytes: Option<i64>) -> String {
    match bytes {
        Some(b) => format!("{:+.2}", b as f64 / (1024.0 * 1024.0)),
        None => "n/a".to_owned(),
    }
}

/// Render a concise, privacy-safe human-readable summary table for stdout.
pub(crate) fn render_text_report(report: &PipelineMemDiagReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "[nyxia-pipe-mem] schema={} stage={} batch_size={} synthetic_graphics={} destroy_at_end={}\n",
        report.schema_version,
        report.stage_filter,
        report.batch_size,
        report.synthetic_graphics,
        report.destroy_pipelines_at_end
    ));
    if let Some(name) = &report.adapter_name {
        out.push_str(&format!("Adapter: {name}\n"));
    }
    let dc = &report.disk_cache;
    out.push_str(&format!(
        "Disk Cache: status={} file_bytes={} compiled={} exceeded_budget={} failed={} dropped={} materialize_failed={}\n",
        dc.status,
        dc.file_bytes,
        dc.loaded_compiled,
        dc.loaded_exceeded_budget,
        dc.loaded_failed,
        dc.dropped_total,
        dc.materialize_failed
    ));
    if dc.dropped_total > 0 {
        let dropped: Vec<String> = dc
            .dropped_by_bucket
            .iter()
            .filter(|(_, count)| **count > 0)
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        out.push_str(&format!("  Dropped by bucket: {}\n", dropped.join(", ")));
    }
    let pc = &report.pipeline_cache;
    out.push_str(&format!(
        "Pipeline Cache: supplied={} load_outcome={} supplied_bytes={} init_status={}\n",
        pc.supplied,
        pc.load_outcome,
        pc.supplied_bytes,
        pc.init_status.as_deref().unwrap_or("none")
    ));
    let t = &report.totals;
    out.push_str(&format!(
        "Totals: snapshot_compiled={} filtered_stage={} filtered_max={} attempted={} created_compute={} created_graphics={} skipped={} failed={}\n",
        t.snapshot_compiled,
        t.filtered_out_stage,
        t.filtered_out_max,
        t.attempted,
        t.created_compute,
        t.created_graphics,
        t.skipped,
        t.failed
    ));
    if !t.skip_reasons.is_empty() {
        let items: Vec<String> = t
            .skip_reasons
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        out.push_str(&format!("  Skip reasons: {}\n", items.join(", ")));
    }
    if !t.fail_reasons.is_empty() {
        let items: Vec<String> = t
            .fail_reasons
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        out.push_str(&format!("  Fail reasons: {}\n", items.join(", ")));
    }

    out.push_str("\nCheckpoints:\n");
    out.push_str(
        "  label                    pipes  priv_MiB    ws_MiB  mods  spv_MiB  gfx_p  cmp_p  alloc_MiB  vram_MiB\n",
    );
    for cp in &report.checkpoints {
        let s = &cp.sample;
        let (mods, spv_mib, gfx_p, cmp_p, alloc_mib) = match s.gpu_memory_stats {
            Some(g) => (
                g.cached_shader_modules.to_string(),
                format!(
                    "{:.2}",
                    g.cached_shader_module_spirv_bytes as f64 / (1024.0 * 1024.0)
                ),
                g.live_graphics_pipelines.to_string(),
                g.live_compute_pipelines.to_string(),
                format!(
                    "{:.2}",
                    g.total_gpu_allocated_bytes as f64 / (1024.0 * 1024.0)
                ),
            ),
            None => (
                "n/a".to_owned(),
                "n/a".to_owned(),
                "n/a".to_owned(),
                "n/a".to_owned(),
                "n/a".to_owned(),
            ),
        };
        out.push_str(&format!(
            "  {:<24} {:>5} {:>9} {:>9} {:>5} {:>8} {:>6} {:>6} {:>10} {:>9}\n",
            cp.label,
            cp.pipelines_created,
            format_opt_mib(s.private_bytes),
            format_opt_mib(s.working_set_bytes),
            mods,
            spv_mib,
            gfx_p,
            cmp_p,
            alloc_mib,
            format_opt_mib(s.vram_usage_bytes),
        ));
    }

    if !report.by_stage.is_empty() {
        out.push_str("\nBy Stage:\n");
        for row in &report.by_stage {
            out.push_str(&format!(
                "  {:<10} attempted={:<5} created={:<5} skipped={:<5} failed={:<5} words={:<10} priv_dMiB={} ws_dMiB={}\n",
                row.key,
                row.attempted,
                row.created,
                row.skipped,
                row.failed,
                row.total_spirv_words,
                format_opt_signed_mib(Some(row.attributed_private_delta_bytes)),
                format_opt_signed_mib(Some(row.attributed_working_set_delta_bytes)),
            ));
        }
    }

    out.push_str("\nBy SPIR-V Word Bucket:\n");
    for row in &report.by_word_bucket {
        if row.attempted == 0 {
            continue;
        }
        out.push_str(&format!(
            "  {:<10} attempted={:<5} created={:<5} skipped={:<5} failed={:<5} words={:<10} priv_dMiB={} ws_dMiB={}\n",
            row.key,
            row.attempted,
            row.created,
            row.skipped,
            row.failed,
            row.total_spirv_words,
            format_opt_signed_mib(Some(row.attributed_private_delta_bytes)),
            format_opt_signed_mib(Some(row.attributed_working_set_delta_bytes)),
        ));
    }

    if !report.top_pipelines.is_empty() {
        out.push_str("\nTop Pipelines (by normalized private-byte delta):\n");
        for entry in &report.top_pipelines {
            out.push_str(&format!(
                "  #{} {} stage={} words={} batch={} synth={} priv_dMiB={} ws_dMiB={}\n",
                entry.ordinal,
                entry.digest_prefix,
                entry.stage,
                entry.spirv_words,
                entry.batch_index,
                entry.synthetic_graphics,
                format_opt_signed_mib(entry.normalized_private_bytes),
                format_opt_signed_mib(entry.normalized_working_set_bytes),
            ));
        }
    }

    if let Some(r) = &report.reclaim {
        out.push_str(&format!(
            "\nPost-Destroy Reclaim (negative = freed): compute={} graphics={} root_sigs={} priv_dMiB={} ws_dMiB={} vram_dMiB={}\n  Note: {}\n",
            r.destroyed_compute_pipelines,
            r.destroyed_graphics_pipelines,
            r.destroyed_root_signatures,
            format_opt_signed_mib(r.private_delta_bytes),
            format_opt_signed_mib(r.working_set_delta_bytes),
            format_opt_signed_mib(r.vram_usage_delta_bytes),
            r.note,
        ));
    }

    if !report.notes.is_empty() {
        out.push_str("\nNotes:\n");
        for note in &report.notes {
            out.push_str(&format!("  - {note}\n"));
        }
    }

    out
}

// ---------------------------------------------------------------------------
// Minimal SPIR-V metadata scanner, root signature inference, and stub pairing
// ---------------------------------------------------------------------------

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_6: u32 = 0x0001_0600;

const EXEC_MODEL_VERTEX: u32 = 0;
const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;

const OP_CAPABILITY: u32 = 17;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_COMPOSITE: u32 = 44;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_STORE: u32 = 62;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_LABEL: u32 = 248;
const OP_RETURN: u32 = 253;

const CAP_SHADER: u32 = 1;
const ADDR_MODEL_LOGICAL: u32 = 0;
const MEM_MODEL_GLSL450: u32 = 1;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const STORAGE_OUTPUT: u32 = 3;
const STORAGE_PUSH_CONSTANT: u32 = 9;
const DECORATION_BLOCK: u32 = 2;
const DECORATION_BUILT_IN: u32 = 11;
const DECORATION_OFFSET: u32 = 35;
const BUILTIN_POSITION: u32 = 0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PushMember {
    U32,
    UVec2,
    UVec4,
}

#[derive(Clone, Debug, Default)]
struct SpirvMeta {
    entry_point: Option<String>,
    push_members: Vec<(u32, PushMember)>,
    push_members_supported: bool,
}

#[derive(Clone, Copy)]
enum ScannedType {
    Int { width: u32, signed: bool },
    Vector { component: u32, count: u32 },
    Pointer { pointee: u32 },
}

fn decode_spirv_string(words: &[u32]) -> Option<String> {
    let mut bytes = Vec::new();
    for &word in words {
        for b in word.to_le_bytes() {
            if b == 0 {
                return String::from_utf8(bytes).ok();
            }
            bytes.push(b);
        }
    }
    None
}

fn scan_spirv_meta(words: &[u32], wanted_model: u32) -> SpirvMeta {
    let mut meta = SpirvMeta {
        entry_point: None,
        push_members: Vec::new(),
        push_members_supported: true,
    };
    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return meta;
    }

    let mut types: HashMap<u32, ScannedType> = HashMap::new();
    let mut structs: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut block_structs: Vec<u32> = Vec::new();
    let mut offsets: HashMap<(u32, u32), u32> = HashMap::new();
    let mut push_vars: Vec<u32> = Vec::new();

    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if count == 0 || at + count > words.len() {
            break;
        }
        let opcode = words[at] & 0xFFFF;
        let ops = &words[at + 1..at + count];
        match opcode {
            OP_ENTRY_POINT if ops.len() >= 3 && ops[0] == wanted_model => {
                if meta.entry_point.is_none() {
                    meta.entry_point = decode_spirv_string(&ops[2..]);
                }
            }
            OP_TYPE_INT if ops.len() >= 3 => {
                types.insert(
                    ops[0],
                    ScannedType::Int {
                        width: ops[1],
                        signed: ops[2] != 0,
                    },
                );
            }
            OP_TYPE_VECTOR if ops.len() >= 3 => {
                types.insert(
                    ops[0],
                    ScannedType::Vector {
                        component: ops[1],
                        count: ops[2],
                    },
                );
            }
            OP_TYPE_STRUCT if !ops.is_empty() => {
                structs.insert(ops[0], ops[1..].to_vec());
            }
            OP_TYPE_POINTER if ops.len() >= 3 => {
                types.insert(ops[0], ScannedType::Pointer { pointee: ops[2] });
            }
            OP_DECORATE if ops.len() >= 2 && ops[1] == DECORATION_BLOCK => {
                block_structs.push(ops[0]);
            }
            OP_MEMBER_DECORATE if ops.len() >= 4 && ops[2] == DECORATION_OFFSET => {
                offsets.insert((ops[0], ops[1]), ops[3]);
            }
            OP_VARIABLE if ops.len() >= 3 && ops[2] == STORAGE_PUSH_CONSTANT => {
                push_vars.push(ops[0]);
            }
            OP_FUNCTION => break,
            _ => {}
        }
        at += count;
    }

    if push_vars.is_empty() {
        return meta;
    }
    if push_vars.len() > 1 {
        meta.push_members_supported = false;
        return meta;
    }

    let push_ptr_ty = push_vars[0];
    let Some(ScannedType::Pointer { pointee }) = types.get(&push_ptr_ty).copied() else {
        meta.push_members_supported = false;
        return meta;
    };
    if !block_structs.contains(&pointee) {
        meta.push_members_supported = false;
        return meta;
    }
    let Some(member_types) = structs.get(&pointee) else {
        meta.push_members_supported = false;
        return meta;
    };
    let is_u32 = |id: u32| {
        matches!(
            types.get(&id),
            Some(ScannedType::Int {
                width: 32,
                signed: false
            })
        )
    };
    for (idx, &ty_id) in member_types.iter().enumerate() {
        let Some(&offset) = offsets.get(&(pointee, idx as u32)) else {
            meta.push_members_supported = false;
            meta.push_members.clear();
            return meta;
        };
        let member = match types.get(&ty_id) {
            Some(ScannedType::Int {
                width: 32,
                signed: false,
            }) => PushMember::U32,
            Some(ScannedType::Vector { component, count }) if is_u32(*component) => match *count {
                2 => PushMember::UVec2,
                4 => PushMember::UVec4,
                _ => {
                    meta.push_members_supported = false;
                    meta.push_members.clear();
                    return meta;
                }
            },
            _ => {
                meta.push_members_supported = false;
                meta.push_members.clear();
                return meta;
            }
        };
        meta.push_members.push((offset, member));
    }
    meta
}

/// Reconstruct a [`RootSignatureDesc`] whose `VkHost` push-constant block layout
/// matches `members` byte-for-byte, or return `None` when the shape cannot be
/// expressed within standard parameters.
fn build_matching_root_params(
    members: &[(u32, PushMember)],
    max_root_dwords: u32,
) -> Option<Vec<RootParameter<'static>>> {
    if members.is_empty() || members == [(0, PushMember::U32)] {
        return Some(Vec::new());
    }
    let mut params = Vec::new();
    let mut next_dword = 0u32;
    let mut cost_dwords = 0u32;
    let mut const_reg = 0u32;
    let mut table_reg = 0u32;
    let mut cbv_reg = 0u32;
    let mut i = 0;
    while i < members.len() {
        match members[i] {
            (offset, PushMember::U32) => {
                if offset != next_dword * 4 {
                    return None;
                }
                let start = i;
                while i < members.len()
                    && members[i].1 == PushMember::U32
                    && members[i].0 == (next_dword + (i - start) as u32) * 4
                {
                    i += 1;
                }
                let count = (i - start) as u32;
                cost_dwords = cost_dwords.checked_add(count)?;
                if cost_dwords > D3D12_ROOT_DWORDS_LIMIT {
                    return None;
                }
                params.push(RootParameter::Constants {
                    shader_register: const_reg,
                    register_space: 0,
                    dword_count: count,
                });
                const_reg += 1;
                next_dword = next_dword.checked_add(count)?;
            }
            (offset, PushMember::UVec2) => {
                let aligned = (next_dword + 1) & !1;
                if offset != aligned * 4 {
                    return None;
                }
                cost_dwords = cost_dwords.checked_add(1)?;
                if cost_dwords > D3D12_ROOT_DWORDS_LIMIT {
                    return None;
                }
                params.push(RootParameter::Table {
                    shader_register: table_reg,
                    register_space: 1,
                    ranges: &SINGLE_SRV_RANGE,
                });
                table_reg += 1;
                next_dword = aligned.checked_add(2)?;
                i += 1;
            }
            (offset, PushMember::UVec4) => {
                let aligned = (next_dword + 3) & !3;
                if offset != aligned * 4 {
                    return None;
                }
                cost_dwords = cost_dwords.checked_add(2)?;
                if cost_dwords > D3D12_ROOT_DWORDS_LIMIT {
                    return None;
                }
                params.push(RootParameter::Cbv {
                    shader_register: cbv_reg,
                    register_space: 2,
                });
                cbv_reg += 1;
                next_dword = aligned.checked_add(4)?;
                i += 1;
            }
        }
    }
    if next_dword > max_root_dwords {
        return None;
    }
    Some(params)
}

fn get_or_create_root_sig(
    host: &dyn HostGpu,
    push_members: &[(u32, PushMember)],
    max_root_dwords: u32,
    cache: &mut HashMap<Vec<(u32, PushMember)>, RootSignatureId>,
    empty_slot: &mut Option<RootSignatureId>,
) -> std::result::Result<RootSignatureId, &'static str> {
    if push_members.is_empty() || push_members == [(0, PushMember::U32)] {
        if let Some(id) = *empty_slot {
            return Ok(id);
        }
        let id = host
            .create_root_signature(&RootSignatureDesc::new(&[]))
            .map_err(|e| e.message())?;
        *empty_slot = Some(id);
        return Ok(id);
    }
    if let Some(&id) = cache.get(push_members) {
        return Ok(id);
    }
    let Some(params) = build_matching_root_params(push_members, max_root_dwords) else {
        if let Some(id) = *empty_slot {
            return Ok(id);
        }
        let id = host
            .create_root_signature(&RootSignatureDesc::new(&[]))
            .map_err(|e| e.message())?;
        *empty_slot = Some(id);
        return Ok(id);
    };
    let desc = RootSignatureDesc::new(&params);
    let id = host.create_root_signature(&desc).map_err(|e| e.message())?;
    cache.insert(push_members.to_vec(), id);
    Ok(id)
}

fn encode_inst(out: &mut Vec<u32>, opcode: u32, operands: &[u32]) {
    out.push((((operands.len() + 1) as u32) << 16) | opcode);
    out.extend_from_slice(operands);
}

fn emit_push_constant_decls(
    decorations: &mut Vec<u32>,
    types_and_vars: &mut Vec<u32>,
    interface_ids: &mut Vec<u32>,
    next_id: &mut u32,
    members: &[(u32, PushMember)],
) {
    if members.is_empty() {
        return;
    }
    let mut alloc = || {
        let id = *next_id;
        *next_id += 1;
        id
    };
    let needs_u32 = members.iter().any(|(_, m)| *m == PushMember::U32);
    let needs_v2 = members.iter().any(|(_, m)| *m == PushMember::UVec2);
    let needs_v4 = members.iter().any(|(_, m)| *m == PushMember::UVec4);
    let ty_u32 = if needs_u32 || needs_v2 || needs_v4 {
        let id = alloc();
        encode_inst(types_and_vars, OP_TYPE_INT, &[id, 32, 0]);
        Some(id)
    } else {
        None
    };
    let ty_uvec2 = needs_v2.then(|| {
        let id = alloc();
        encode_inst(types_and_vars, OP_TYPE_VECTOR, &[id, ty_u32.unwrap(), 2]);
        id
    });
    let ty_uvec4 = needs_v4.then(|| {
        let id = alloc();
        encode_inst(types_and_vars, OP_TYPE_VECTOR, &[id, ty_u32.unwrap(), 4]);
        id
    });

    let ty_struct = alloc();
    let mut struct_ops = Vec::with_capacity(1 + members.len());
    struct_ops.push(ty_struct);
    for (idx, &(offset, member)) in members.iter().enumerate() {
        let ty = match member {
            PushMember::U32 => ty_u32.unwrap(),
            PushMember::UVec2 => ty_uvec2.unwrap(),
            PushMember::UVec4 => ty_uvec4.unwrap(),
        };
        struct_ops.push(ty);
        encode_inst(
            decorations,
            OP_MEMBER_DECORATE,
            &[ty_struct, idx as u32, DECORATION_OFFSET, offset],
        );
    }
    encode_inst(decorations, OP_DECORATE, &[ty_struct, DECORATION_BLOCK]);
    encode_inst(types_and_vars, OP_TYPE_STRUCT, &struct_ops);

    let ty_ptr = alloc();
    encode_inst(
        types_and_vars,
        OP_TYPE_POINTER,
        &[ty_ptr, STORAGE_PUSH_CONSTANT, ty_struct],
    );
    let var_push = alloc();
    encode_inst(
        types_and_vars,
        OP_VARIABLE,
        &[ty_ptr, var_push, STORAGE_PUSH_CONSTANT],
    );
    interface_ids.push(var_push);
}

fn build_stub_fragment_spirv(push_members: &[(u32, PushMember)]) -> Vec<u32> {
    let mut next_id = 1u32;
    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };
    let main_id = alloc();
    let ty_void = alloc();
    let ty_fn = alloc();
    let label_id = alloc();

    let mut decorations = Vec::new();
    let mut types_and_vars = Vec::new();
    let mut interface_ids = Vec::new();

    encode_inst(&mut types_and_vars, OP_TYPE_VOID, &[ty_void]);
    encode_inst(&mut types_and_vars, OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    emit_push_constant_decls(
        &mut decorations,
        &mut types_and_vars,
        &mut interface_ids,
        &mut next_id,
        push_members,
    );

    let mut body = Vec::new();
    encode_inst(&mut body, OP_CAPABILITY, &[CAP_SHADER]);
    encode_inst(
        &mut body,
        OP_MEMORY_MODEL,
        &[ADDR_MODEL_LOGICAL, MEM_MODEL_GLSL450],
    );
    let main_name = u32::from_le_bytes(*b"main");
    let mut entry_ops = vec![EXEC_MODEL_FRAGMENT, main_id, main_name, 0];
    entry_ops.extend_from_slice(&interface_ids);
    encode_inst(&mut body, OP_ENTRY_POINT, &entry_ops);
    encode_inst(
        &mut body,
        OP_EXECUTION_MODE,
        &[main_id, EXEC_MODE_ORIGIN_UPPER_LEFT],
    );
    body.extend_from_slice(&decorations);
    body.extend_from_slice(&types_and_vars);
    encode_inst(&mut body, OP_FUNCTION, &[ty_void, main_id, 0, ty_fn]);
    encode_inst(&mut body, OP_LABEL, &[label_id]);
    encode_inst(&mut body, OP_RETURN, &[]);
    encode_inst(&mut body, OP_FUNCTION_END, &[]);

    let mut out = vec![SPIRV_MAGIC, SPIRV_VERSION_1_6, 0, next_id, 0];
    out.extend_from_slice(&body);
    out
}

fn build_stub_vertex_spirv(push_members: &[(u32, PushMember)]) -> Vec<u32> {
    let mut next_id = 1u32;
    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };
    let main_id = alloc();
    let ty_void = alloc();
    let ty_fn = alloc();
    let ty_f32 = alloc();
    let ty_vec4 = alloc();
    let ty_ptr_out_vec4 = alloc();
    let var_pos = alloc();
    let const_0 = alloc();
    let const_1 = alloc();
    let const_pos = alloc();
    let label_id = alloc();

    let mut decorations = Vec::new();
    let mut types_and_vars = Vec::new();
    let mut interface_ids = vec![var_pos];

    encode_inst(
        &mut decorations,
        OP_DECORATE,
        &[var_pos, DECORATION_BUILT_IN, BUILTIN_POSITION],
    );

    encode_inst(&mut types_and_vars, OP_TYPE_VOID, &[ty_void]);
    encode_inst(&mut types_and_vars, OP_TYPE_FUNCTION, &[ty_fn, ty_void]);
    encode_inst(&mut types_and_vars, OP_TYPE_FLOAT, &[ty_f32, 32]);
    encode_inst(&mut types_and_vars, OP_TYPE_VECTOR, &[ty_vec4, ty_f32, 4]);
    encode_inst(
        &mut types_and_vars,
        OP_TYPE_POINTER,
        &[ty_ptr_out_vec4, STORAGE_OUTPUT, ty_vec4],
    );
    encode_inst(
        &mut types_and_vars,
        OP_VARIABLE,
        &[ty_ptr_out_vec4, var_pos, STORAGE_OUTPUT],
    );
    encode_inst(
        &mut types_and_vars,
        OP_CONSTANT,
        &[ty_f32, const_0, 0.0f32.to_bits()],
    );
    encode_inst(
        &mut types_and_vars,
        OP_CONSTANT,
        &[ty_f32, const_1, 1.0f32.to_bits()],
    );
    encode_inst(
        &mut types_and_vars,
        OP_CONSTANT_COMPOSITE,
        &[ty_vec4, const_pos, const_0, const_0, const_0, const_1],
    );
    emit_push_constant_decls(
        &mut decorations,
        &mut types_and_vars,
        &mut interface_ids,
        &mut next_id,
        push_members,
    );

    let mut body = Vec::new();
    encode_inst(&mut body, OP_CAPABILITY, &[CAP_SHADER]);
    encode_inst(
        &mut body,
        OP_MEMORY_MODEL,
        &[ADDR_MODEL_LOGICAL, MEM_MODEL_GLSL450],
    );
    let main_name = u32::from_le_bytes(*b"main");
    let mut entry_ops = vec![EXEC_MODEL_VERTEX, main_id, main_name, 0];
    entry_ops.extend_from_slice(&interface_ids);
    encode_inst(&mut body, OP_ENTRY_POINT, &entry_ops);
    body.extend_from_slice(&decorations);
    body.extend_from_slice(&types_and_vars);
    encode_inst(&mut body, OP_FUNCTION, &[ty_void, main_id, 0, ty_fn]);
    encode_inst(&mut body, OP_LABEL, &[label_id]);
    encode_inst(&mut body, OP_STORE, &[var_pos, const_pos]);
    encode_inst(&mut body, OP_RETURN, &[]);
    encode_inst(&mut body, OP_FUNCTION_END, &[]);

    let mut out = vec![SPIRV_MAGIC, SPIRV_VERSION_1_6, 0, next_id, 0];
    out.extend_from_slice(&body);
    out
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
        DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
        ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
    };
    use gantry_host_api::descriptor::{
        Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
    };
    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::error::{GpuError, GpuResult};
    use gantry_host_api::handle::{
        BufferId, CommandListId, DescriptorHeapId, FenceId, SwapchainId, TextureId, TextureViewId,
    };
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::{
        BufferDesc, GpuAddress, MappedRange, TextureDesc, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use nyxia_d3d12::{ShaderCacheCompiledSnapshot, ShaderDiskCacheLoadStatus};

    use super::*;

    /// Forwarding wrapper over `MockHost` that exposes synthetic `memory_stats()` /
    /// `memory_budget_usage()` and optional pipeline-create rejection.
    struct TelemetryMockHost {
        inner: MockHost,
        live_compute: AtomicUsize,
        live_graphics: AtomicUsize,
        fail_every_n_compute: usize,
        compute_attempts: AtomicUsize,
    }

    impl TelemetryMockHost {
        fn new(fail_every_n_compute: usize) -> Self {
            Self {
                inner: MockHost::new(),
                live_compute: AtomicUsize::new(0),
                live_graphics: AtomicUsize::new(0),
                fail_every_n_compute,
                compute_attempts: AtomicUsize::new(0),
            }
        }
    }

    impl HostGpu for TelemetryMockHost {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &Features {
            self.inner.features()
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.inner.destroy_texture_view(view);
        }
        fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(heap);
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            let id = self.inner.create_graphics_pipeline(desc)?;
            self.live_graphics.fetch_add(1, Ordering::Relaxed);
            Ok(id)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
            self.live_graphics.fetch_sub(1, Ordering::Relaxed);
        }
        fn create_compute_pipeline(
            &self,
            desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            let n = self.compute_attempts.fetch_add(1, Ordering::Relaxed) + 1;
            if self.fail_every_n_compute > 0 && n.is_multiple_of(self.fail_every_n_compute) {
                return Err(GpuError::Unsupported("synthetic reject"));
            }
            let id = self.inner.create_compute_pipeline(desc)?;
            self.live_compute.fetch_add(1, Ordering::Relaxed);
            Ok(id)
        }
        fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline);
            self.live_compute.fetch_sub(1, Ordering::Relaxed);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: CommandListId) {
            self.inner.destroy_command_list(list);
        }
        fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(list)
        }
        fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(list)
        }
        fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer_to_texture(list, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)
        }
        fn clear_render_target(
            &self,
            list: CommandListId,
            view: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(list, view, color)
        }
        fn clear_depth_stencil(
            &self,
            list: CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(list, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(list)
        }
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissors)
        }
        fn bind_graphics_pipeline(
            &self,
            list: CommandListId,
            pipeline: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, pipeline)
        }
        fn bind_compute_pipeline(
            &self,
            list: CommandListId,
            pipeline: ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(list, pipeline)
        }
        fn set_root_constants(
            &self,
            list: CommandListId,
            constants: RootConstants<'_>,
        ) -> GpuResult<()> {
            self.inner.set_root_constants(list, constants)
        }
        fn set_root_descriptor(
            &self,
            list: CommandListId,
            descriptor: RootDescriptor,
        ) -> GpuResult<()> {
            self.inner.set_root_descriptor(list, descriptor)
        }
        fn set_descriptor_table(
            &self,
            list: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(list, table)
        }
        fn set_vertex_buffers(
            &self,
            list: CommandListId,
            first_slot: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(list, first_slot, views)
        }
        fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
            self.inner.set_index_buffer(list, view)
        }
        fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
            self.inner.draw(list, args)
        }
        fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
            self.inner.draw_indexed(list, args)
        }
        fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
            self.inner.dispatch(list, args)
        }
        fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: FenceId) {
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(fence)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.inner.wait_idle()
        }
        fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
        fn memory_stats(&self) -> Option<HostMemoryStats> {
            let cmp = self.live_compute.load(Ordering::Relaxed) as u64;
            let gfx = self.live_graphics.load(Ordering::Relaxed) as u64;
            Some(HostMemoryStats {
                cached_shader_modules: cmp + gfx,
                cached_shader_module_spirv_bytes: (cmp + gfx) * 4096,
                live_compute_pipelines: cmp,
                live_graphics_pipelines: gfx,
                ..HostMemoryStats::default()
            })
        }
        fn memory_budget_usage(&self) -> Option<MemoryBudgetUsage> {
            let cmp = self.live_compute.load(Ordering::Relaxed) as u64;
            let gfx = self.live_graphics.load(Ordering::Relaxed) as u64;
            Some(MemoryBudgetUsage {
                device_local_usage: (cmp + gfx) * (1024 * 1024),
                device_local_budget: 8 * 1024 * 1024 * 1024,
            })
        }
    }

    fn make_entry(
        digest_byte: u8,
        stage_tag: u8,
        word_count: usize,
    ) -> ShaderCacheCompiledSnapshot {
        let words = match stage_tag {
            STAGE_TAG_VERTEX => {
                let mut w = build_stub_vertex_spirv(&[]);
                w.resize(word_count.max(w.len()), 0x0001_0000);
                w
            }
            STAGE_TAG_FRAGMENT => {
                let mut w = build_stub_fragment_spirv(&[]);
                w.resize(word_count.max(w.len()), 0x0001_0000);
                w
            }
            _ => {
                let mut w = vec![SPIRV_MAGIC, SPIRV_VERSION_1_6, 0, 4, 0];
                let main = u32::from_le_bytes(*b"main");
                w.extend_from_slice(&[
                    (5 << 16) | OP_ENTRY_POINT,
                    EXEC_MODEL_GL_COMPUTE,
                    1,
                    main,
                    0,
                ]);
                if word_count > 0 {
                    w.resize(word_count.max(w.len()), 0x0001_0000);
                } else {
                    w.clear();
                }
                w
            }
        };
        let actual_words = words.len();
        ShaderCacheCompiledSnapshot {
            digest: [digest_byte; 32],
            stage_tag,
            bucket: TranslatorBucket::Raw,
            is_bvh: false,
            word_count: actual_words,
            required_subgroup_size: None,
            words: Arc::new(words),
        }
    }

    fn fake_outcome() -> ShaderDiskCacheLoadOutcome {
        ShaderDiskCacheLoadOutcome {
            status: ShaderDiskCacheLoadStatus::Loaded,
            loaded_compiled: 5,
            loaded_exceeded_budget: 1,
            loaded_failed: 2,
            loaded_by_bucket: [5, 0, 0, 0, 0],
            dropped_by_bucket: [0, 3, 0, 0, 1],
            file_bytes: 123_456,
        }
    }

    fn proc_sample(priv_mib: u64, ws_mib: u64) -> ProcessMemorySample {
        let mib = 1024 * 1024;
        ProcessMemorySample {
            private_bytes: Some(priv_mib * mib),
            working_set_bytes: Some(ws_mib * mib),
            peak_private_bytes: Some(priv_mib * mib),
            peak_working_set_bytes: Some(ws_mib * mib),
        }
    }

    #[test]
    fn mock_host_replay_covers_checkpoints_rollups_skip_fail_reclaim_and_privacy() {
        let snapshot = ShaderCacheEntriesSnapshot {
            compiled: vec![
                make_entry(0x01, STAGE_TAG_VERTEX, 512),
                make_entry(0x02, STAGE_TAG_FRAGMENT, 2_048),
                make_entry(0x03, STAGE_TAG_COMPUTE, 12_000),
                make_entry(0x04, STAGE_TAG_COMPUTE, 60_000),
                make_entry(0x05, STAGE_TAG_TASK, 200),
                make_entry(0x06, STAGE_TAG_MESH, 200),
                make_entry(0x07, 99, 200),
                make_entry(0x08, STAGE_TAG_COMPUTE, 0),
            ],
            materialize_failed: 1,
            exceeded_budget: 1,
            failed: 2,
        };

        let samples = [
            proc_sample(110, 120), // post_host_init
            proc_sample(114, 124), // batch 0 (VS +1, FS +1)
            proc_sample(120, 130), // batch 1 (CS #1 +1)
            proc_sample(115, 125), // post_pipeline_destroy
        ];
        let mut idx = 0usize;
        let report = run_replay_with_host(
            &snapshot,
            fake_outcome(),
            DiagRunOptions {
                stage_filter: StageFilter::All,
                max_pipelines: None,
                batch_size: 2,
                destroy_pipelines_at_end: true,
                top_n: 5,
            },
            proc_sample(100, 105),
            proc_sample(105, 110),
            || {
                Ok(InitializedHost {
                    host: Arc::new(TelemetryMockHost::new(2)),
                    adapter_name: Some("Mock Adapter".to_owned()),
                    pipeline_cache: PipelineCacheSeedJson::not_supplied(),
                })
            },
            || {
                let s = samples[idx.min(samples.len() - 1)];
                idx += 1;
                s
            },
        )
        .expect("replay succeeds");

        assert_eq!(report.schema_version, 1);
        assert!(report.synthetic_graphics);
        assert_eq!(report.disk_cache.dropped_total, 4);
        assert_eq!(report.disk_cache.materialize_failed, 1);
        assert_eq!(report.totals.created_graphics, 2);
        assert_eq!(report.totals.created_compute, 1);
        assert_eq!(report.totals.failed, 1);
        assert_eq!(report.totals.skipped, 4);
        assert_eq!(
            report.totals.skip_reasons.get("task_stage_unsupported"),
            Some(&1)
        );
        assert_eq!(
            report.totals.skip_reasons.get("mesh_stage_unsupported"),
            Some(&1)
        );
        assert_eq!(report.totals.skip_reasons.get("unknown_stage"), Some(&1));
        assert_eq!(report.totals.skip_reasons.get("empty_spirv"), Some(&1));
        assert_eq!(report.totals.fail_reasons.get("synthetic reject"), Some(&1));

        // Checkpoints: baseline, post_cache, post_host_init, batch_0000, batch_0001, post_destroy
        let labels: Vec<&str> = report
            .checkpoints
            .iter()
            .map(|c| c.label.as_str())
            .collect();
        assert_eq!(
            labels,
            vec![
                "baseline",
                "post_shader_cache_load",
                "post_host_init",
                "batch_0000",
                "batch_0001",
                "post_pipeline_destroy",
            ]
        );

        let reclaim = report.reclaim.as_ref().expect("reclaim summary");
        assert_eq!(reclaim.destroyed_compute_pipelines, 1);
        assert_eq!(reclaim.destroyed_graphics_pipelines, 2);
        assert_eq!(reclaim.private_delta_bytes, Some(-(5 * 1024 * 1024)));
        assert_eq!(reclaim.vram_usage_delta_bytes, Some(-(3 * 1024 * 1024)));

        // Top pipeline should be the +6 MiB compute batch entry (#03).
        assert_eq!(report.top_pipelines[0].stage, "compute");
        assert_eq!(report.top_pipelines[0].digest_prefix, "0303030303030303");
        assert_eq!(
            report.top_pipelines[0].normalized_private_bytes,
            Some(6 * 1024 * 1024)
        );

        // JSON round-trip & privacy assertions (no host paths or user directories).
        let json = report_to_json_string(&report).expect("serialize JSON");
        let parsed: PipelineMemDiagReport = serde_json::from_str(&json).expect("parse JSON");
        assert_eq!(parsed, report);
        let text = render_text_report(&report);
        for output in [&json, &text] {
            assert!(!output.contains("C:\\"), "no Windows path in output");
            assert!(!output.contains("/home/"), "no Unix home path in output");
            assert!(!output.contains(".spvcache"), "no cache path in output");
        }
        assert!(text.contains("Dropped by bucket: nobc_fssm=1, nyxs=3"));
    }

    #[test]
    fn stage_filter_max_pipelines_and_deterministic_tie_breaking() {
        let snapshot = ShaderCacheEntriesSnapshot {
            compiled: vec![
                make_entry(0x20, STAGE_TAG_COMPUTE, 500),
                make_entry(0x10, STAGE_TAG_COMPUTE, 500),
                make_entry(0x30, STAGE_TAG_COMPUTE, 500),
                make_entry(0x01, STAGE_TAG_VERTEX, 500),
            ],
            ..Default::default()
        };

        let mut tick = 0u64;
        let report = run_replay_with_host(
            &snapshot,
            fake_outcome(),
            DiagRunOptions {
                stage_filter: StageFilter::Compute,
                max_pipelines: Some(2),
                batch_size: 1,
                destroy_pipelines_at_end: false,
                top_n: 2,
            },
            proc_sample(10, 10),
            proc_sample(10, 10),
            || {
                Ok(InitializedHost {
                    host: Arc::new(TelemetryMockHost::new(0)),
                    adapter_name: None,
                    pipeline_cache: PipelineCacheSeedJson::not_supplied(),
                })
            },
            || {
                tick += 1;
                proc_sample(10 + tick * 2, 10 + tick * 2)
            },
        )
        .expect("replay succeeds");

        assert!(!report.synthetic_graphics);
        assert_eq!(report.totals.filtered_out_stage, 1);
        assert_eq!(report.totals.filtered_out_max, 1);
        assert_eq!(report.totals.created_compute, 2);
        assert_eq!(report.totals.created_graphics, 0);
        assert!(report.reclaim.is_none());
        // Both batches have equal +2 MiB delta, so tie-break orders by (stage, digest_prefix):
        // "1010..." before "2020...".
        assert_eq!(report.top_pipelines.len(), 2);
        assert_eq!(report.top_pipelines[0].digest_prefix, "1010101010101010");
        assert_eq!(report.top_pipelines[1].digest_prefix, "2020202020202020");
    }

    #[test]
    fn spirv_push_constant_scan_and_stub_round_trip() {
        let members = vec![
            (0, PushMember::U32),
            (8, PushMember::UVec2),
            (16, PushMember::UVec4),
        ];
        let stub_vs = build_stub_vertex_spirv(&members);
        let vs_meta = scan_spirv_meta(&stub_vs, EXEC_MODEL_VERTEX);
        assert_eq!(vs_meta.entry_point.as_deref(), Some("main"));
        assert!(vs_meta.push_members_supported);
        assert_eq!(vs_meta.push_members, members);

        let stub_fs = build_stub_fragment_spirv(&members);
        let fs_meta = scan_spirv_meta(&stub_fs, EXEC_MODEL_FRAGMENT);
        assert_eq!(fs_meta.entry_point.as_deref(), Some("main"));
        assert!(fs_meta.push_members_supported);
        assert_eq!(fs_meta.push_members, members);

        let params = build_matching_root_params(&members, 64).expect("reconstruct root params");
        assert_eq!(params.len(), 3);
        let host = MockHost::new();
        let rs = host
            .create_root_signature(&RootSignatureDesc::new(&params))
            .expect("MockHost accepts reconstructed root signature");
        host.destroy_root_signature(rs);
    }

    #[test]
    fn stage_filter_and_word_buckets_parse_and_classify() {
        assert_eq!(StageFilter::parse("compute").unwrap(), StageFilter::Compute);
        assert_eq!(
            StageFilter::parse("GRAPHICS").unwrap(),
            StageFilter::Graphics
        );
        assert_eq!(StageFilter::parse(" all ").unwrap(), StageFilter::All);
        assert!(StageFilter::parse("mesh").is_err());

        assert_eq!(word_bucket_label(0), "<1k");
        assert_eq!(word_bucket_label(999), "<1k");
        assert_eq!(word_bucket_label(1_000), "1k-10k");
        assert_eq!(word_bucket_label(10_000), "10k-50k");
        assert_eq!(word_bucket_label(50_000), "50k-200k");
        assert_eq!(word_bucket_label(200_000), "200k+");
    }
}
