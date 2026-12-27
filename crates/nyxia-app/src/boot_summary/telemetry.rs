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
    /// Current in-flight physical `vkCreate*Pipelines` calls for graphics pipelines.
    #[serde(default)]
    pub(crate) vk_create_in_flight_graphics: u64,
    /// Current in-flight physical `vkCreate*Pipelines` calls for mesh pipelines.
    #[serde(default)]
    pub(crate) vk_create_in_flight_mesh: u64,
    /// Current in-flight physical `vkCreate*Pipelines` calls for compute pipelines.
    #[serde(default)]
    pub(crate) vk_create_in_flight_compute: u64,
    /// Current in-flight physical `vkCreate*Pipelines` calls across all stages.
    #[serde(default)]
    pub(crate) vk_create_in_flight_total: u64,
    /// Monotonic peak concurrent physical `vkCreate*Pipelines` calls for graphics pipelines.
    #[serde(default)]
    pub(crate) vk_create_peak_in_flight_graphics: u64,
    /// Monotonic peak concurrent physical `vkCreate*Pipelines` calls for mesh pipelines.
    #[serde(default)]
    pub(crate) vk_create_peak_in_flight_mesh: u64,
    /// Monotonic peak concurrent physical `vkCreate*Pipelines` calls for compute pipelines.
    #[serde(default)]
    pub(crate) vk_create_peak_in_flight_compute: u64,
    /// Monotonic peak concurrent physical `vkCreate*Pipelines` calls across all stages.
    #[serde(default)]
    pub(crate) vk_create_peak_in_flight_total: u64,
    /// Monotonic count of overlapping physical `vkCreate*Pipelines` calls for graphics pipelines.
    #[serde(default)]
    pub(crate) vk_create_overlapping_calls_graphics: u64,
    /// Monotonic count of overlapping physical `vkCreate*Pipelines` calls for mesh pipelines.
    #[serde(default)]
    pub(crate) vk_create_overlapping_calls_mesh: u64,
    /// Monotonic count of overlapping physical `vkCreate*Pipelines` calls for compute pipelines.
    #[serde(default)]
    pub(crate) vk_create_overlapping_calls_compute: u64,
    /// Monotonic count of overlapping physical `vkCreate*Pipelines` calls across all stages.
    #[serde(default)]
    pub(crate) vk_create_overlapping_calls_total: u64,
    /// Monotonic max single-call physical `vkCreate*Pipelines` wall duration for graphics (ns).
    #[serde(default)]
    pub(crate) vk_create_max_ns_graphics: u64,
    /// Monotonic max single-call physical `vkCreate*Pipelines` wall duration for mesh (ns).
    #[serde(default)]
    pub(crate) vk_create_max_ns_mesh: u64,
    /// Monotonic max single-call physical `vkCreate*Pipelines` wall duration for compute (ns).
    #[serde(default)]
    pub(crate) vk_create_max_ns_compute: u64,
    /// Monotonic 7-bucket log-scaled wall-duration histogram for physical graphics pipeline creation.
    #[serde(default)]
    pub(crate) vk_create_duration_hist_graphics:
        [u64; gantry_host::vkhost::VK_CREATE_DURATION_BUCKETS],
    /// Monotonic 7-bucket log-scaled wall-duration histogram for physical mesh pipeline creation.
    #[serde(default)]
    pub(crate) vk_create_duration_hist_mesh: [u64; gantry_host::vkhost::VK_CREATE_DURATION_BUCKETS],
    /// Monotonic 7-bucket log-scaled wall-duration histogram for physical compute pipeline creation.
    #[serde(default)]
    pub(crate) vk_create_duration_hist_compute:
        [u64; gantry_host::vkhost::VK_CREATE_DURATION_BUCKETS],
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
            vk_create_in_flight_graphics: metrics.vk_create_in_flight_graphics,
            vk_create_in_flight_mesh: metrics.vk_create_in_flight_mesh,
            vk_create_in_flight_compute: metrics.vk_create_in_flight_compute,
            vk_create_in_flight_total: metrics.vk_create_in_flight_total,
            vk_create_peak_in_flight_graphics: metrics.vk_create_peak_in_flight_graphics,
            vk_create_peak_in_flight_mesh: metrics.vk_create_peak_in_flight_mesh,
            vk_create_peak_in_flight_compute: metrics.vk_create_peak_in_flight_compute,
            vk_create_peak_in_flight_total: metrics.vk_create_peak_in_flight_total,
            vk_create_overlapping_calls_graphics: metrics.vk_create_overlapping_calls_graphics,
            vk_create_overlapping_calls_mesh: metrics.vk_create_overlapping_calls_mesh,
            vk_create_overlapping_calls_compute: metrics.vk_create_overlapping_calls_compute,
            vk_create_overlapping_calls_total: metrics.vk_create_overlapping_calls_total,
            vk_create_max_ns_graphics: metrics.vk_create_max_ns_graphics,
            vk_create_max_ns_mesh: metrics.vk_create_max_ns_mesh,
            vk_create_max_ns_compute: metrics.vk_create_max_ns_compute,
            vk_create_duration_hist_graphics: metrics.vk_create_duration_hist_graphics,
            vk_create_duration_hist_mesh: metrics.vk_create_duration_hist_mesh,
            vk_create_duration_hist_compute: metrics.vk_create_duration_hist_compute,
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

/// Per-PSO GPU timing breakdown entry emitted under `rt_timestamps.top_psos` (`#937`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct RtTimestampPsoSummary {
    /// 16-char lowercase hex prefix of the compute PSO's BLAKE3 shader digest.
    #[serde(default)]
    pub(crate) pso_hash: String,
    /// Structural RT pass classification (`"rt_va_builder"` or `"rt_bvh_traversal"`).
    #[serde(default)]
    pub(crate) kind: String,
    /// Number of timed dispatches harvested for this PSO.
    #[serde(default)]
    pub(crate) dispatches: u64,
    /// Cumulative GPU duration across harvested dispatches in milliseconds.
    #[serde(default)]
    pub(crate) gpu_ms_total: f64,
    /// Peak single-dispatch GPU duration in milliseconds.
    #[serde(default)]
    pub(crate) gpu_ms_max: f64,
}

/// Opt-in internal per-pass RT GPU timestamp summary (`NYXIA_RT_TIMESTAMPS=1`, `#937`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct RtTimestampsSummary {
    /// Completed VA-builder / non-BVH VA compute dispatches timed on the GPU.
    #[serde(default)]
    pub(crate) builder_dispatches: u64,
    /// Total GPU duration across timed VA-builder dispatches (ms).
    #[serde(default)]
    pub(crate) builder_gpu_ms_total: f64,
    /// Max single-dispatch GPU duration across timed VA-builder dispatches (ms).
    #[serde(default)]
    pub(crate) builder_gpu_ms_max: f64,
    /// Bounded histogram P50 latency across timed VA-builder dispatches (us).
    #[serde(default)]
    pub(crate) builder_p50_us: f64,
    /// Bounded histogram P95 latency across timed VA-builder dispatches (us).
    #[serde(default)]
    pub(crate) builder_p95_us: f64,
    /// Bounded histogram P99 latency across timed VA-builder dispatches (us).
    #[serde(default)]
    pub(crate) builder_p99_us: f64,
    /// Completed software-BVH traversal compute dispatches timed on the GPU.
    #[serde(default)]
    pub(crate) traversal_dispatches: u64,
    /// Total GPU duration across timed software-BVH traversal dispatches (ms).
    #[serde(default)]
    pub(crate) traversal_gpu_ms_total: f64,
    /// Max single-dispatch GPU duration across timed software-BVH traversal dispatches (ms).
    #[serde(default)]
    pub(crate) traversal_gpu_ms_max: f64,
    /// Bounded histogram P50 latency across timed software-BVH traversal dispatches (us).
    #[serde(default)]
    pub(crate) traversal_p50_us: f64,
    /// Bounded histogram P95 latency across timed software-BVH traversal dispatches (us).
    #[serde(default)]
    pub(crate) traversal_p95_us: f64,
    /// Bounded histogram P99 latency across timed software-BVH traversal dispatches (us).
    #[serde(default)]
    pub(crate) traversal_p99_us: f64,
    /// Samples dropped because the bounded timestamp ring was full (never stalls).
    #[serde(default)]
    pub(crate) dropped_samples: u64,
    /// Top per-PSO breakdown sorted descending by `gpu_ms_total` (up to 32 entries).
    #[serde(default)]
    pub(crate) top_psos: Vec<RtTimestampPsoSummary>,
}

impl RtTimestampsSummary {
    /// Construct a JSON-serializable summary from a `nyxia-d3d12` [`nyxia_d3d12::RtTimestampsSnapshot`].
    pub(crate) fn from_snapshot(snap: &nyxia_d3d12::RtTimestampsSnapshot) -> Self {
        Self {
            builder_dispatches: snap.builder_dispatches,
            builder_gpu_ms_total: snap.builder_gpu_ms_total,
            builder_gpu_ms_max: snap.builder_gpu_ms_max,
            builder_p50_us: snap.builder_p50_us,
            builder_p95_us: snap.builder_p95_us,
            builder_p99_us: snap.builder_p99_us,
            traversal_dispatches: snap.traversal_dispatches,
            traversal_gpu_ms_total: snap.traversal_gpu_ms_total,
            traversal_gpu_ms_max: snap.traversal_gpu_ms_max,
            traversal_p50_us: snap.traversal_p50_us,
            traversal_p95_us: snap.traversal_p95_us,
            traversal_p99_us: snap.traversal_p99_us,
            dropped_samples: snap.dropped_samples,
            top_psos: snap
                .top_psos
                .iter()
                .map(|p| RtTimestampPsoSummary {
                    pso_hash: p.pso_hash.clone(),
                    kind: p.kind.to_string(),
                    dispatches: p.dispatches,
                    gpu_ms_total: p.gpu_ms_total,
                    gpu_ms_max: p.gpu_ms_max,
                })
                .collect(),
        }
    }
}

/// Opt-in bounded BVH shadow-subrange validation summary (`NYXIA_RT_DIAG_VALIDATE=1`, `#1016`).
///
/// First-64KiB granule occupancy and pointer sanity summary over mutated shadow subranges using
/// `gfx10_spv::BvhSpec::rdna2_public_spec()` (tags `6`/`7` count as invalid; `empty_child` is
/// neither valid nor invalid; no undocumented header layout assumptions).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct BvhValidationSummary {
    /// Bounded shadow subranges successfully read back (pre + post) and validated.
    #[serde(default)]
    pub(crate) subranges_checked: u64,
    /// Bounded shadow subranges whose readback failed cleanly without failing submission.
    #[serde(default)]
    pub(crate) subranges_unchecked: u64,
    /// Bytes differing between pre- and post-submission readbacks.
    #[serde(default)]
    pub(crate) mutated_bytes: u64,
    /// Non-zero 64-byte granules observed in post-submission readbacks.
    #[serde(default)]
    pub(crate) populated_granules: u64,
    /// Non-zero bytes observed across post-submission readbacks.
    #[serde(default)]
    pub(crate) nonzero_after_bytes: u64,
    /// Child pointers decoded with `box16` tag (`4`).
    #[serde(default)]
    pub(crate) box16_child_ptrs: u64,
    /// Child pointers decoded with `box32` tag (`5`).
    #[serde(default)]
    pub(crate) box32_child_ptrs: u64,
    /// Child pointers decoded with `triangle` tags (`0..=3`).
    #[serde(default)]
    pub(crate) tri_child_ptrs: u64,
    /// Valid in-bounds child pointers with known tags (`0..=5`).
    #[serde(default)]
    pub(crate) valid_child_ptrs: u64,
    /// Valid in-bounds `box16` child pointers (tag `4`).
    #[serde(default)]
    pub(crate) valid_box16_child_ptrs: u64,
    /// Valid in-bounds `box32` child pointers (tag `5`).
    #[serde(default)]
    pub(crate) valid_box32_child_ptrs: u64,
    /// Valid in-bounds `triangle` child pointers (tags `0..=3`).
    #[serde(default)]
    pub(crate) valid_tri_child_ptrs: u64,
    /// Invalid child pointers (exact sum of the four disjoint failure buckets below).
    #[serde(default)]
    pub(crate) invalid_child_ptrs: u64,
    /// Non-empty child pointers carrying an unsupported tag (e.g. tags `6` or `7`).
    #[serde(default)]
    pub(crate) invalid_unsupported_tag: u64,
    /// Supported-tag child pointers extending past the sampled readback window while fitting
    /// within the remaining allocation extent.
    #[serde(default)]
    pub(crate) invalid_outside_sampled_window: u64,
    /// Supported-tag child pointers whose target byte offset or end calculation overflowed.
    #[serde(default)]
    pub(crate) invalid_arithmetic_overflow: u64,
    /// Supported-tag child pointers extending genuinely past the remaining allocation extent.
    #[serde(default)]
    pub(crate) invalid_outside_allocation: u64,
}

impl BvhValidationSummary {
    /// Construct a JSON-serializable summary from [`nyxia_d3d12::BvhValidationSnapshot`].
    pub(crate) fn from_snapshot(snap: &nyxia_d3d12::BvhValidationSnapshot) -> Self {
        Self {
            subranges_checked: snap.subranges_checked,
            subranges_unchecked: snap.subranges_unchecked,
            mutated_bytes: snap.mutated_bytes,
            populated_granules: snap.populated_granules,
            nonzero_after_bytes: snap.nonzero_after_bytes,
            box16_child_ptrs: snap.box16_child_ptrs,
            box32_child_ptrs: snap.box32_child_ptrs,
            tri_child_ptrs: snap.tri_child_ptrs,
            valid_child_ptrs: snap.valid_child_ptrs,
            valid_box16_child_ptrs: snap.valid_box16_child_ptrs,
            valid_box32_child_ptrs: snap.valid_box32_child_ptrs,
            valid_tri_child_ptrs: snap.valid_tri_child_ptrs,
            invalid_child_ptrs: snap.invalid_child_ptrs,
            invalid_unsupported_tag: snap.invalid_unsupported_tag,
            invalid_outside_sampled_window: snap.invalid_outside_sampled_window,
            invalid_arithmetic_overflow: snap.invalid_arithmetic_overflow,
            invalid_outside_allocation: snap.invalid_outside_allocation,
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
    /// Entries loaded per translator bucket (`[raw, nyxs, dxbc, dxil, nobc_fssm]`).
    #[serde(default, skip_serializing_if = "is_all_zero_buckets")]
    pub(crate) loaded_by_bucket: [u64; nyxia_d3d12::TRANSLATOR_BUCKET_COUNT],
    /// Entries dropped due to bucket fingerprint mismatch (`[raw, nyxs, dxbc, dxil, nobc_fssm]`).
    #[serde(default, skip_serializing_if = "is_all_zero_buckets")]
    pub(crate) dropped_by_bucket: [u64; nyxia_d3d12::TRANSLATOR_BUCKET_COUNT],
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

fn is_all_zero_buckets(buckets: &[u64; nyxia_d3d12::TRANSLATOR_BUCKET_COUNT]) -> bool {
    buckets.iter().all(|&v| v == 0)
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
            loaded_by_bucket: load.loaded_by_bucket,
            dropped_by_bucket: load.dropped_by_bucket,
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

/// Opt-in cumulative software BVH intersection telemetry counters since device creation
/// (`NYXIA_RT_BVH_TELEMETRY=1`, `#1019`).
///
/// Matches upstream `gfx10-spv` `BvhTelemetry::CountersAt` slot layout. Per-device counters are
/// cumulative `u32` device-scope atomics since device creation and may wrap on very long runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct BvhTelemetrySummary {
    /// Non-empty `box16` child slab tests (empty `u32::MAX` slots skipped).
    pub(crate) box16_tests: u32,
    /// Non-empty `box32` child slab tests (empty `u32::MAX` slots skipped).
    pub(crate) box32_tests: u32,
    /// Triangle node tests entered (including bad-ray entries).
    pub(crate) tri_tests: u32,
    /// Triangle node tests where `hit` is true.
    pub(crate) tri_hits: u32,
    /// Non-empty box child slab tests that hit.
    pub(crate) box_hits: u32,
    /// Active lanes reaching `invalid_blk` or `GuestVaHook` returning `0`.
    pub(crate) invalid_nodes: u32,
    /// Active lanes in `tri_tests` where T1/T2 input guards failed or `t_denom == 0.0`.
    #[serde(default)]
    pub(crate) tri_bad_or_degenerate: u32,
    /// Active lanes where `BvhAddressMode::GuestVaHook` returned `0` (a subset of `invalid_nodes`).
    #[serde(default)]
    pub(crate) translate_invalid_nodes: u32,
}

impl BvhTelemetrySummary {
    /// Convert from a `nyxia_d3d12::BvhTelemetrySnapshot`.
    pub(crate) const fn from_snapshot(snap: nyxia_d3d12::BvhTelemetrySnapshot) -> Self {
        Self {
            box16_tests: snap.box16_tests,
            box32_tests: snap.box32_tests,
            tri_tests: snap.tri_tests,
            tri_hits: snap.tri_hits,
            box_hits: snap.box_hits,
            invalid_nodes: snap.invalid_nodes,
            tri_bad_or_degenerate: snap.tri_bad_or_degenerate,
            translate_invalid_nodes: snap.translate_invalid_nodes,
        }
    }
}
