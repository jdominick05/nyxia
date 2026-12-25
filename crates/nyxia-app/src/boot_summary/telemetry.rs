use gantry_host::vkhost::PipelineCacheInitStatus;
use serde::{Deserialize, Serialize};

use crate::pipeline_cache::{
    PipelineCacheLoadOutcome, pipeline_cache_init_status_str, pipeline_cache_reject_reason_str,
};

use super::execute_indirect::format_execute_indirect_summary;

/// Delta snapshots retained at probe/launch shutdown so `stderr` formatters render the exact
/// delta window serialized into `--probe-summary-json` without reconstructing snapshots.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Wave67StderrTelemetry {
    pub(crate) upload_flush: nyxia_d3d12::trace::UploadFlushSnapshot,
    pub(crate) resource_memory_profile: nyxia_d3d12::trace::ResourceMemoryProfileSnapshot,
    pub(crate) execute_indirect: nyxia_d3d12::trace::ExecuteIndirectTelemetrySnapshot,
    /// Delta-counted raw Xbox discovery slot stats (retains `first_caller`/`first_args` for
    /// local `stderr` diagnostics ONLY; never serialized to JSON).
    pub(crate) xbox_ext_slots: Vec<nyxia_d3d12::cmdlist::XboxExtSlotStat>,
    pub(crate) dstorage: nyxia_hle::dstorage::DStorageTelemetrySnapshot,
}

/// Format the concise Wave 67 shutdown diagnostic lines gated by D3D12/HLE trace flags.
pub(crate) fn format_wave67_telemetry_stderr_lines(
    telemetry: &Wave67StderrTelemetry,
    d3d12_trace_enabled: bool,
    hle_trace_enabled: bool,
) -> Vec<String> {
    let mut lines = Vec::new();
    if d3d12_trace_enabled {
        lines.push(nyxia_d3d12::cmdlist::format_xbox_cmdlist_ext_slot_summary(
            &telemetry.xbox_ext_slots,
        ));
        lines.push(format!(
            "[nyxia-d3d12] resource_memory_profile: {}",
            nyxia_d3d12::trace::format_resource_memory_profile_summary(
                &telemetry.resource_memory_profile
            )
        ));
        lines.push(format!(
            "[nyxia-d3d12] upload_flush_summary: {}",
            nyxia_d3d12::trace::format_upload_flush_summary(&telemetry.upload_flush)
        ));
        if let Some(ei_line) = format_execute_indirect_summary(&telemetry.execute_indirect) {
            lines.push(ei_line);
        }
    }
    if hle_trace_enabled || d3d12_trace_enabled {
        lines.push(format!(
            "[nyxia-hle] {}",
            nyxia_hle::dstorage::format_dstorage_telemetry_summary(&telemetry.dstorage)
        ));
    }
    lines
}

/// Emit concise Wave 67 shutdown diagnostic summaries to `stderr` when tracing is enabled.
pub(crate) fn emit_wave67_telemetry_stderr(
    telemetry: &Wave67StderrTelemetry,
    d3d12_trace_enabled: bool,
    hle_trace_enabled: bool,
) {
    for line in
        format_wave67_telemetry_stderr_lines(telemetry, d3d12_trace_enabled, hle_trace_enabled)
    {
        eprintln!("{line}");
    }
}

/// Driver-side `VkPipelineCreationFeedback` and split mesh physical pipeline metrics captured
/// from concrete `VkHost::pipeline_metrics()`.
///
/// Separate from `gpu_milestones` (`host_pipeline_create_us_*` are Nyxia wall-clock timers;
/// these fields report Vulkan driver-side feedback counts and durations).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct VkPipelineFeedbackSummary {
    /// Physical Vulkan mesh pipelines created successfully.
    pub(crate) physical_mesh_ok: u64,
    /// Physical Vulkan mesh pipeline creations that failed.
    pub(crate) physical_mesh_err: u64,
    /// Cumulative CPU duration inside `vkCreateGraphicsPipelines` for mesh pipelines (ns).
    pub(crate) vk_create_mesh_pipelines_ns: u64,
    /// Graphics pipelines for which the driver reported `VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT`.
    pub(crate) feedback_valid_graphics: u64,
    /// Mesh pipelines for which the driver reported `VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT`.
    pub(crate) feedback_valid_mesh: u64,
    /// Compute pipelines for which the driver reported `VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT`.
    pub(crate) feedback_valid_compute: u64,
    /// Graphics pipelines that hit the application `VkPipelineCache`.
    pub(crate) feedback_cache_hit_graphics: u64,
    /// Mesh pipelines that hit the application `VkPipelineCache`.
    pub(crate) feedback_cache_hit_mesh: u64,
    /// Compute pipelines that hit the application `VkPipelineCache`.
    pub(crate) feedback_cache_hit_compute: u64,
    /// Graphics pipelines that missed the application `VkPipelineCache`.
    pub(crate) feedback_cache_miss_graphics: u64,
    /// Mesh pipelines that missed the application `VkPipelineCache`.
    pub(crate) feedback_cache_miss_mesh: u64,
    /// Compute pipelines that missed the application `VkPipelineCache`.
    pub(crate) feedback_cache_miss_compute: u64,
    /// Pipelines accelerated via `VK_PIPELINE_CREATION_FEEDBACK_BASE_PIPELINE_ACCELERATION_BIT`.
    pub(crate) feedback_base_accel_count: u64,
    /// Cumulative driver-reported creation feedback duration for graphics pipelines (ns).
    pub(crate) feedback_duration_ns_graphics: u64,
    /// Cumulative driver-reported creation feedback duration for mesh pipelines (ns).
    pub(crate) feedback_duration_ns_mesh: u64,
    /// Cumulative driver-reported creation feedback duration for compute pipelines (ns).
    pub(crate) feedback_duration_ns_compute: u64,
}

impl VkPipelineFeedbackSummary {
    /// Construct a privacy-safe summary from concrete `VkHost::pipeline_metrics()`.
    pub(crate) fn from_metrics(metrics: gantry_host::vkhost::PipelineMetricsSnapshot) -> Self {
        Self {
            physical_mesh_ok: metrics.physical_mesh_ok,
            physical_mesh_err: metrics.physical_mesh_err,
            vk_create_mesh_pipelines_ns: metrics.vk_create_mesh_pipelines_ns,
            feedback_valid_graphics: metrics.feedback_valid_graphics,
            feedback_valid_mesh: metrics.feedback_valid_mesh,
            feedback_valid_compute: metrics.feedback_valid_compute,
            feedback_cache_hit_graphics: metrics.feedback_cache_hit_graphics,
            feedback_cache_hit_mesh: metrics.feedback_cache_hit_mesh,
            feedback_cache_hit_compute: metrics.feedback_cache_hit_compute,
            feedback_cache_miss_graphics: metrics.feedback_cache_miss_graphics,
            feedback_cache_miss_mesh: metrics.feedback_cache_miss_mesh,
            feedback_cache_miss_compute: metrics.feedback_cache_miss_compute,
            feedback_base_accel_count: metrics.feedback_base_accel_count,
            feedback_duration_ns_graphics: metrics.feedback_duration_ns_graphics,
            feedback_duration_ns_mesh: metrics.feedback_duration_ns_mesh,
            feedback_duration_ns_compute: metrics.feedback_duration_ns_compute,
        }
    }
}

/// Privacy-safe summary of `VkPipelineCache` loading and initialization.
///
/// Intentionally contains no host file paths, driver strings, or UUID bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PipelineCacheSummary {
    /// Stable `snake_case` initialization status token from `VkHost::pipeline_cache_init_status`.
    pub(crate) status: String,
    /// Outcome of loading the requested cache file (`"loaded"`, `"missing"`, or `"read_failed"`).
    pub(crate) load_outcome: String,
    /// Byte length of the cache blob supplied to `VkHost::with_pipeline_cache`.
    pub(crate) supplied_bytes: u64,
    /// Post-init cache byte size from a zero-allocation `vkGetPipelineCacheData` probe, if available.
    pub(crate) post_init_bytes: Option<u64>,
    /// Empty-cache baseline byte size measured on the `accepted` path, if available.
    pub(crate) empty_baseline_bytes: Option<u64>,
    /// Whether the post-init size exceeded the empty-cache baseline on the `accepted` path.
    pub(crate) driver_retained_data: Option<bool>,
    /// Whether supplied bytes were rejected and replaced with an empty fallback cache.
    pub(crate) replaced_with_empty: bool,
    /// Specific header validation rejection reason token, when `status == "header_rejected_fallback"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) reject_reason: Option<String>,
    /// Raw `VkResult` error code returned by `vkCreatePipelineCache`, when `status == "driver_rejected_fallback"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vk_result: Option<i32>,
}

impl PipelineCacheSummary {
    /// Construct a privacy-safe summary from `VkHost::pipeline_cache_init_status()` and the
    /// local cache file load outcome.
    pub(crate) fn from_init_status(
        status: PipelineCacheInitStatus,
        load_outcome: PipelineCacheLoadOutcome,
    ) -> Self {
        let (reject_reason, vk_result) = match status {
            PipelineCacheInitStatus::HeaderRejectedFallback { reason, .. } => (
                Some(pipeline_cache_reject_reason_str(reason).to_string()),
                None,
            ),
            PipelineCacheInitStatus::DriverRejectedFallback { vk_result, .. } => {
                (None, Some(vk_result))
            }
            PipelineCacheInitStatus::NotSupplied
            | PipelineCacheInitStatus::EmptySupplied
            | PipelineCacheInitStatus::Accepted { .. } => (None, None),
        };
        Self {
            status: pipeline_cache_init_status_str(status).to_string(),
            load_outcome: load_outcome.as_str().to_string(),
            supplied_bytes: u64::try_from(status.supplied_bytes()).unwrap_or(u64::MAX),
            post_init_bytes: status
                .post_init_bytes()
                .map(|n| u64::try_from(n).unwrap_or(u64::MAX)),
            empty_baseline_bytes: status
                .empty_baseline_bytes()
                .map(|n| u64::try_from(n).unwrap_or(u64::MAX)),
            driver_retained_data: status.driver_retained_data(),
            replaced_with_empty: status.was_replaced_with_empty(),
            reject_reason,
            vk_result,
        }
    }
}

/// Privacy-safe summary of persistent SPIR-V `ShaderCache` loading, runtime hits/misses, and save.
///
/// Intentionally contains no host file paths.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ShaderCacheSummary {
    /// Load status token (`"loaded"`, `"missing"`, `"corrupt"`, `"version_mismatch"`,
    /// `"fingerprint_mismatch"`, `"checksum_mismatch"`, `"oversize"`, `"read_failed"`, or `"disabled"`).
    pub(crate) load_outcome: String,
    /// Number of compiled SPIR-V entries loaded from disk.
    pub(crate) loaded_compiled: u64,
    /// Number of budget-exceeded negative entries loaded from disk.
    pub(crate) loaded_exceeded_budget: u64,
    /// Number of compilation-failure negative entries loaded from disk.
    pub(crate) loaded_failed: u64,
    /// Total cache hits recorded during the session.
    pub(crate) hits: u64,
    /// Total cache misses recorded during the session.
    pub(crate) misses: u64,
    /// Negative cache hits on deterministic compilation failures.
    pub(crate) negative_hits: u64,
    /// Cache hits that short-circuited due to cached budget-exceeded word counts.
    pub(crate) budget_hits: u64,
    /// Whether the cache file was written and renamed during teardown.
    pub(crate) saved: bool,
    /// Number of entries serialized into the saved file.
    pub(crate) saved_entries: u64,
    /// Total bytes written when saved.
    pub(crate) saved_bytes: u64,
}

impl ShaderCacheSummary {
    /// Construct a privacy-safe summary from load outcome, runtime stats, and save outcome.
    pub(crate) fn from_outcomes(
        load: nyxia_d3d12::ShaderDiskCacheLoadOutcome,
        stats: nyxia_d3d12::ShaderCacheStats,
        save: Option<nyxia_d3d12::ShaderDiskCacheSaveOutcome>,
    ) -> Self {
        let (saved, saved_entries, saved_bytes) = match save {
            Some(o) => (o.saved, o.saved_entries, o.saved_bytes),
            None => (false, 0, 0),
        };
        Self {
            load_outcome: load.status.as_str().to_string(),
            loaded_compiled: load.loaded_compiled,
            loaded_exceeded_budget: load.loaded_exceeded_budget,
            loaded_failed: load.loaded_failed,
            hits: stats.hits,
            misses: stats.misses,
            negative_hits: stats.negative_hits,
            budget_hits: stats.budget_hits,
            saved,
            saved_entries,
            saved_bytes,
        }
    }
}
