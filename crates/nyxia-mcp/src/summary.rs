//! Tolerant deserialization of Nyxia `summary.json` files.
//!
//! Mirror of the JSON schema emitted by `crates/nyxia-app/src/boot_summary/`:
//! - Top-level `BootProbeSummary`: `crates/nyxia-app/src/boot_summary/probe.rs:117-279`
//! - `BootProbeStatus`, `BootFaultSummary`, `BootGpuMilestonesSummary`:
//!   `crates/nyxia-app/src/boot_summary/core.rs:19-558`
//! - `FrameCostSummary`, `SlowFrameSummary`, `SummarySnapshot`:
//!   `crates/nyxia-app/src/boot_summary/frame_cost.rs:10-156`
//! - `FrameTimeStatsSummary`, `FrameTimeBucketSummary`:
//!   `crates/nyxia-app/src/boot_summary/frame_times.rs:39-67`
//! - `MemoryLedgerSummary`, `MemoryLedgerSample`:
//!   `crates/nyxia-app/src/boot_summary/mem_ledger.rs:8-29`
//! - `HostResourcesSummary`, `ResourceMemoryProfileSummary`, `VramResidencySummary`,
//!   `FssmShaderCompilationSummary`:
//!   `crates/nyxia-app/src/boot_summary/resources.rs:5-343`
//! - `PipelineCacheSummary`, `ShaderCacheSummary`, `VkPipelineFeedbackSummary`:
//!   `crates/nyxia-app/src/boot_summary/telemetry.rs:80-520`
//! - `CheckpointSummary`: `crates/nyxia-app/src/pipeline_cache/checkpoint.rs:37-51`
//! - `DStorageSummary`: `crates/nyxia-app/src/boot_summary/dstorage.rs:31-58`
//! - `DirectMeshDispatchSummary`: `crates/nyxia-app/src/boot_summary/probe.rs:61-75`
//!
//! Every field uses `#[serde(default)]` and unknown fields are ignored so older,
//! newer, or partial summaries load cleanly without terminating the server.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Upper bound on bytes read from `summary.json` (32 MiB) so malformed files
/// cannot exhaust memory.
const MAX_SUMMARY_BYTES: u64 = 32 * 1024 * 1024;

/// Result of attempting to load `summary.json` from a run directory.
#[derive(Debug, Clone)]
pub enum SummaryLoad {
    /// `summary.json` was present and parsed cleanly.
    Loaded(Box<RunSummary>),
    /// `summary.json` does not exist in the run directory.
    Missing,
    /// `summary.json` exists but is truncated, growing mid-write, invalid UTF-8,
    /// or malformed JSON.
    Unreadable(String),
}

impl SummaryLoad {
    /// Return a reference to the loaded summary, if any.
    #[must_use]
    pub fn as_loaded(&self) -> Option<&RunSummary> {
        match self {
            Self::Loaded(s) => Some(s),
            Self::Missing | Self::Unreadable(_) => None,
        }
    }

    /// Short note describing a missing or corrupt summary, if applicable.
    #[must_use]
    pub fn note(&self) -> Option<String> {
        match self {
            Self::Loaded(_) => None,
            Self::Missing => Some("summary.json is missing".to_owned()),
            Self::Unreadable(reason) => Some(format!("summary.json could not be parsed: {reason}")),
        }
    }
}

/// Read and parse `summary.json` from `path`, tolerating missing, truncated,
/// non-UTF-8, or concurrently rewritten files without failing the server.
#[must_use]
pub fn load_summary(path: Option<&Path>) -> SummaryLoad {
    let Some(path) = path else {
        return SummaryLoad::Missing;
    };
    let Ok(file) = File::open(path) else {
        return SummaryLoad::Missing;
    };
    let mut buf = Vec::new();
    let read_res = file
        .take(MAX_SUMMARY_BYTES.saturating_add(1))
        .read_to_end(&mut buf);
    if read_res.is_err() {
        return SummaryLoad::Unreadable("I/O read error".to_owned());
    }
    if buf.is_empty() {
        return SummaryLoad::Unreadable("file is empty (possibly still being written)".to_owned());
    }
    if (buf.len() as u64) > MAX_SUMMARY_BYTES {
        return SummaryLoad::Unreadable("file exceeds 32 MiB safety limit".to_owned());
    }
    let text = String::from_utf8_lossy(&buf);
    match serde_json::from_str::<RunSummary>(&text) {
        Ok(summary) => SummaryLoad::Loaded(Box::new(summary)),
        Err(err) => SummaryLoad::Unreadable(format!("invalid or truncated JSON ({err})")),
    }
}

/// Top-level `summary.json` payload.
/// Source: `crates/nyxia-app/src/boot_summary/probe.rs:117-279`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RunSummary {
    /// Summary schema version (`BOOT_SUMMARY_SCHEMA_VERSION = 1`).
    pub schema_version: Option<u32>,
    /// Requested stage (`"map"`, `"init"`, `"entry"`).
    pub stage: Option<String>,
    /// Status token (`"RUNNING"`, `"EXITED"`, `"TIMEOUT"`, `"FAULTED"`, `"ERROR"`, `"MAP_OK"`, `"INIT_OK"`).
    pub status: Option<String>,
    /// Guest exit code for `EXITED` runs.
    pub exit_code: Option<i32>,
    /// Configured timeout in milliseconds.
    pub timeout_ms: Option<u64>,
    /// Elapsed runtime in milliseconds.
    pub elapsed_ms: Option<u64>,
    /// GPU runtime classification (`"vulkan_1_3"`, `"cpu_only_hle"`, etc.).
    pub gpu_runtime: Option<String>,
    /// VEH fault counters (`crates/nyxia-app/src/boot_summary/core.rs:84-91`).
    pub faults: FaultSummary,
    /// Total frames presented (`crates/nyxia-app/src/boot_summary/probe.rs:151`).
    pub frames_presented: u64,
    /// Index of last dumped frame, if present.
    pub last_frame_index: Option<u64>,
    /// Optional top-level `device_lost_submissions` counter when emitted directly.
    pub device_lost_submissions: u64,
    /// GPU execution milestones (`crates/nyxia-app/src/boot_summary/core.rs:111-558`).
    pub gpu_milestones: GpuMilestonesSummary,
    /// Host GPU resource telemetry (`crates/nyxia-app/src/boot_summary/resources.rs:18-48`).
    pub host_resources: Option<HostResourcesSummary>,
    /// `NOBC+FSSM` shader compilation counts (`crates/nyxia-app/src/boot_summary/resources.rs:51-71`).
    pub fssm_shader_compilation: FssmShaderCompilationSummary,
    /// Guest resource memory profile (`crates/nyxia-app/src/boot_summary/resources.rs:137-166`).
    pub resource_memory_profile: ResourceMemoryProfileSummary,
    /// Direct mesh dispatch counts (`crates/nyxia-app/src/boot_summary/probe.rs:61-75`).
    pub direct_mesh_dispatch: Option<DirectMeshDispatchSummary>,
    /// DirectStorage summary (`crates/nyxia-app/src/boot_summary/dstorage.rs:31-58`).
    pub dstorage: DStorageSummary,
    /// `VkPipelineCache` status and checkpoints (`crates/nyxia-app/src/boot_summary/telemetry.rs:230-258`).
    pub pipeline_cache: Option<PipelineCacheSummary>,
    /// Persistent SPIR-V `ShaderCache` counters (`crates/nyxia-app/src/boot_summary/telemetry.rs:475-512`).
    pub shader_cache: Option<ShaderCacheSummary>,
    /// Driver `VkPipelineCreationFeedback` metrics (`crates/nyxia-app/src/boot_summary/telemetry.rs:80-170`).
    pub vk_pipeline_feedback: Option<VkPipelineFeedbackSummary>,
    /// Streaming vs steady-state frame-time percentiles (`crates/nyxia-app/src/boot_summary/frame_times.rs:54-67`).
    pub frame_time_stats: Option<FrameTimeStatsSummary>,
    /// Memory ledger final and peak-private samples (`crates/nyxia-app/src/boot_summary/mem_ledger.rs:22-29`).
    pub memory_ledger: Option<MemoryLedgerSummary>,
    /// Slow-frame accounting and worst frames (`crates/nyxia-app/src/boot_summary/frame_cost.rs:120-156`).
    pub frame_cost: Option<FrameCostSummary>,
}

impl RunSummary {
    /// Total `device_lost_submissions` reported anywhere in `summary.json`.
    #[must_use]
    pub fn total_device_lost_submissions(&self) -> u64 {
        self.device_lost_submissions
            .max(self.gpu_milestones.device_lost_submissions)
    }

    /// Total skips reported by `summary.json` counters without double- or
    /// triple-counting overlapping mesh-draw counters (`direct_mesh_dispatch.skipped`
    /// and `gpu_milestones.mesh_draws_skipped` overlap with the per-reason draw
    /// skip counters, never with compute dispatch skip counters).
    #[must_use]
    pub fn total_summary_skips(&self) -> u64 {
        let mesh_skips = self
            .gpu_milestones
            .mesh_draws_skipped
            .max(self.direct_mesh_dispatch.map_or(0, |m| m.skipped));
        self.gpu_milestones
            .draw_skips_by_reason()
            .max(mesh_skips)
            .saturating_add(self.gpu_milestones.dispatch_skips_by_reason())
    }

    /// Best known last presented frame index from `summary.json`.
    #[must_use]
    pub fn best_last_frame(&self) -> Option<u64> {
        let mut best: Option<u64> = None;
        let mut consider = |v: u64| {
            if v > 0 || best.is_some() {
                best = Some(best.map_or(v, |b| b.max(v)));
            }
        };
        if self.frames_presented > 0 {
            consider(self.frames_presented);
        }
        if self.gpu_milestones.presented_frames > 0 {
            consider(self.gpu_milestones.presented_frames);
        }
        if let Some(idx) = self.last_frame_index {
            consider(idx);
        }
        if let Some(fc) = &self.frame_cost {
            if fc.frames > 0 {
                consider(fc.frames);
            }
            for w in &fc.worst {
                consider(w.frame);
            }
        }
        best
    }
}

/// Source: `crates/nyxia-app/src/boot_summary/core.rs:84-91`.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FaultSummary {
    /// Host/external fatal faults logged by VEH.
    pub host_fault_logs: u32,
    /// Recognized VEH faults at guest module addresses.
    pub guest_faults: u32,
    /// Subset of `guest_faults` that were `EXCEPTION_BREAKPOINT`.
    pub guest_breakpoints: u32,
}

/// Source: `crates/nyxia-app/src/boot_summary/core.rs:111-558`.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuMilestonesSummary {
    pub successful_compute_psos: u64,
    pub successful_graphics_psos: u64,
    pub successful_mesh_psos: u64,
    pub compute_dispatches: u64,
    pub draw_calls: u64,
    pub command_list_submissions: u64,
    pub completed_gpu_submissions: u64,
    pub presented_frames: u64,
    pub draw_calls_attempted: u64,
    pub draw_calls_rejected: u64,
    pub compute_dispatches_attempted: u64,
    pub compute_dispatches_rejected: u64,
    pub execute_indirect_calls: u64,
    pub cmdlist_close_errors: u64,
    pub cmdlist_reset_errors: u64,
    pub unavailable_psos_created: u64,
    pub unavailable_pso_draws_skipped: u64,
    pub unavailable_pso_dispatches_skipped: u64,
    pub inline_va_dispatches_skipped: u64,
    pub inline_va_draws_skipped: u64,
    pub unbounded_psb_bitcast_dispatches_skipped: u64,
    pub unbounded_psb_bitcast_draws_skipped: u64,
    pub diag_psb_uma_gpu_faults: u64,
    pub diag_shadow_overshoot_writes: u64,
    pub rt_stage_gated_dispatches_skipped: u64,
    pub pso_stream_rejects: u64,
    pub mesh_draws_recorded: u64,
    pub mesh_draws_skipped: u64,
    pub pso_created_total_graphics: u64,
    pub pso_created_total_mesh: u64,
    pub pso_created_total_compute: u64,
    pub pso_unique_canonical_graphics: u64,
    pub pso_unique_canonical_mesh: u64,
    pub pso_unique_canonical_compute: u64,
    pub pso_materialized_graphics: u64,
    pub pso_materialized_mesh: u64,
    pub pso_materialized_compute: u64,
    pub pso_demand_compile_count: u64,
    pub pso_demand_compile_us_total: u64,
    pub pso_deferred_create_errors: u64,
    pub pso_prewarm_enqueued: u64,
    pub pso_prewarm_completed: u64,
    pub pso_prewarm_deduped_or_already_ready: u64,
    pub pso_prewarm_dropped: u64,
    pub pso_prewarm_failed: u64,
    pub usage_journal_loaded: u64,
    pub usage_journal_matched_on_create: u64,
    pub usage_journal_prewarm_enqueued: u64,
    pub usage_journal_prewarmed_before_bind: u64,
    pub usage_journal_unexpected_demand_compiles: u64,
    /// Optional explicit device-lost submission counter if present.
    pub device_lost_submissions: u64,
}

impl GpuMilestonesSummary {
    /// Sum of mutually exclusive per-reason draw skip counters (`*_draws_skipped`).
    #[must_use]
    pub fn draw_skips_by_reason(&self) -> u64 {
        self.unavailable_pso_draws_skipped
            .saturating_add(self.inline_va_draws_skipped)
            .saturating_add(self.unbounded_psb_bitcast_draws_skipped)
    }

    /// Sum of mutually exclusive per-reason compute dispatch skip counters.
    #[must_use]
    pub fn dispatch_skips_by_reason(&self) -> u64 {
        self.unavailable_pso_dispatches_skipped
            .saturating_add(self.inline_va_dispatches_skipped)
            .saturating_add(self.unbounded_psb_bitcast_dispatches_skipped)
            .saturating_add(self.rt_stage_gated_dispatches_skipped)
    }

    /// Tracked draw/dispatch skips without double-counting `mesh_draws_skipped`
    /// against the per-reason draw skip counters.
    #[must_use]
    pub fn total_skips(&self) -> u64 {
        self.draw_skips_by_reason()
            .max(self.mesh_draws_skipped)
            .saturating_add(self.dispatch_skips_by_reason())
    }
}

/// Source: `crates/nyxia-app/src/boot_summary/probe.rs:61-75`.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DirectMeshDispatchSummary {
    pub recorded: u64,
    pub zero_groups: u64,
    pub skipped: u64,
    pub refused: u64,
}

/// Source: `crates/nyxia-app/src/boot_summary/resources.rs:18-48`.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HostResourcesSummary {
    pub live_buffer_bytes: u64,
    pub peak_buffer_bytes: u64,
    pub live_texture_estimated_bytes: u64,
    pub peak_texture_estimated_bytes: u64,
    pub live_heap_bytes: u64,
    pub peak_heap_bytes: u64,
}

/// Source: `crates/nyxia-app/src/boot_summary/resources.rs:51-71`.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FssmShaderCompilationSummary {
    pub strict_ok: u64,
    pub approx_fallback_ok: u64,
    pub bvh_software_ok: u64,
    pub approx_and_bvh_software_ok: u64,
    pub bvh_stub_fallback_ok: u64,
    pub approx_and_bvh_stub_ok: u64,
}

/// Source: `crates/nyxia-app/src/boot_summary/resources.rs:137-166`.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ResourceMemoryProfileSummary {
    pub buffers_peak_bytes: u64,
    pub buffer_cpu_shadow_peak_bytes: u64,
    pub textures_peak_bytes: u64,
    pub texture_cpu_shadow_peak_bytes: u64,
}

/// Source: `crates/nyxia-app/src/boot_summary/dstorage.rs:31-58`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DStorageSummary {
    pub status_enqueued: u64,
    pub status_completed_ok: u64,
    pub status_completed_err: u64,
    pub event_failed: u64,
    pub signal_failed: u64,
}

/// Source: `crates/nyxia-app/src/pipeline_cache/checkpoint.rs:37-51`.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CheckpointSummary {
    pub saves: u64,
    pub last_bytes: u64,
    pub total_ms: u64,
    pub protected_compile_ms: u64,
    pub put_off_low_memory: u64,
}

/// Source: `crates/nyxia-app/src/boot_summary/telemetry.rs:230-258`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PipelineCacheSummary {
    pub status: String,
    pub load_outcome: String,
    pub supplied_bytes: u64,
    pub post_init_bytes: Option<u64>,
    pub empty_baseline_bytes: Option<u64>,
    pub driver_retained_data: Option<bool>,
    pub replaced_with_empty: bool,
    pub reject_reason: Option<String>,
    pub vk_result: Option<i32>,
    pub checkpoints: Option<CheckpointSummary>,
}

/// Source: `crates/nyxia-app/src/boot_summary/telemetry.rs:475-512`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ShaderCacheSummary {
    pub load_outcome: String,
    pub loaded_compiled: u64,
    pub loaded_exceeded_budget: u64,
    pub loaded_failed: u64,
    pub hits: u64,
    pub misses: u64,
    pub negative_hits: u64,
    pub budget_hits: u64,
    pub saved: bool,
    pub saved_entries: u64,
    pub saved_bytes: u64,
}

/// Source: `crates/nyxia-app/src/boot_summary/telemetry.rs:80-170`.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct VkPipelineFeedbackSummary {
    pub physical_mesh_ok: u64,
    pub physical_mesh_err: u64,
    pub feedback_valid_graphics: u64,
    pub feedback_valid_mesh: u64,
    pub feedback_valid_compute: u64,
    pub feedback_cache_hit_graphics: u64,
    pub feedback_cache_hit_mesh: u64,
    pub feedback_cache_hit_compute: u64,
    pub feedback_cache_miss_graphics: u64,
    pub feedback_cache_miss_mesh: u64,
    pub feedback_cache_miss_compute: u64,
}

/// Source: `crates/nyxia-app/src/boot_summary/frame_times.rs:39-51`.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FrameTimeBucketSummary {
    pub count: u64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
}

/// Source: `crates/nyxia-app/src/boot_summary/frame_times.rs:54-67`.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FrameTimeStatsSummary {
    pub warmup_frames: u64,
    pub streaming: FrameTimeBucketSummary,
    pub steady_state: FrameTimeBucketSummary,
    pub peak_host_commit_bytes: Option<u64>,
}

/// Source: `crates/nyxia-app/src/boot_summary/mem_ledger.rs:8-19`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryLedgerSample {
    pub t_ms: u64,
    pub unexplained_bytes: Option<i64>,
    pub values: BTreeMap<String, u64>,
}

/// Source: `crates/nyxia-app/src/boot_summary/mem_ledger.rs:22-29`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryLedgerSummary {
    pub samples: u64,
    pub final_sample: MemoryLedgerSample,
    pub peak_private: MemoryLedgerSample,
}

/// Source: `crates/nyxia-app/src/boot_summary/frame_cost.rs:37-46`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FrameGpuSummary {
    pub direct_ms: f64,
    pub compute_ms: f64,
    pub copy_ms: f64,
    pub other_ms: f64,
    pub submits: u64,
    pub spans: u64,
    pub incomplete_submits: u64,
}

/// Source: `crates/nyxia-app/src/boot_summary/frame_cost.rs:50-61`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DescriptorScanSummary {
    pub submissions: u64,
    pub slots: u64,
    pub changed_blocks: u64,
    pub ms: f64,
    pub cpu_ms: f64,
}

/// Source: `crates/nyxia-app/src/boot_summary/frame_cost.rs:65-74`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct UploadCopySummary {
    pub snapshot_bytes: u64,
    pub staged_bytes: u64,
    pub baseline_bytes: u64,
    pub fresh_buffers: u64,
    pub scan_ms: f64,
    pub prepare_ms: f64,
    pub stage_ms: f64,
}

/// Source: `crates/nyxia-app/src/boot_summary/frame_cost.rs:78-108`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SlowFrameSummary {
    pub frame: u64,
    pub ms: f64,
    pub thread_ms: BTreeMap<String, f64>,
    pub guest_cpu_ms: f64,
    pub unexplained_ms: f64,
    pub other_threads_ms: BTreeMap<String, f64>,
    pub gpu_waits_ms: BTreeMap<String, f64>,
    pub submits: u64,
    pub lists_created: u64,
    pub lists_rebegun: u64,
    pub va_table_builds: u64,
    pub va_table_repeat_gen_builds: u64,
    pub shadow_mb_hashed: f64,
    pub descriptors: DescriptorScanSummary,
    pub uploads: UploadCopySummary,
    pub hard_faults: u64,
    pub present_thread_changed: bool,
    pub context: String,
    pub readback_reason: Option<String>,
    pub gpu: Option<FrameGpuSummary>,
}

/// Source: `crates/nyxia-app/src/boot_summary/frame_cost.rs:120-156`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FrameCostSummary {
    /// `"final"`, `"periodic"`, or `"gpu_fault"`.
    pub snapshot: String,
    pub limit_ms: u64,
    pub gpu_timing: bool,
    pub frames: u64,
    pub slow_frames: u64,
    pub in_progress_ms: f64,
    pub hard_faults: Option<u64>,
    pub slow_frames_hard_faults: u64,
    pub va_table_builds: u64,
    pub va_table_repeat_gen_builds: u64,
    pub worst: Vec<SlowFrameSummary>,
}
