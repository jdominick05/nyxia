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
    // Without any switch, so that every launch says whether the title clamps.
    let clamps = super::SrvMinLodClampSummary::capture();
    eprintln!(
        "[nyxia-d3d12] srv_min_lod_clamps: views={} highest={} implausible={}",
        clamps.views, clamps.highest, clamps.implausible
    );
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
    /// Subranges recognised as headers and not walked.
    #[serde(default)]
    pub(crate) header_subranges: u64,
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
            header_subranges: snap.header_subranges,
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

/// Opt-in 4-stage `TLAS -> InstanceNode -> BLAS -> Triangle` traversal progression validation
/// summary (`NYXIA_RT_DIAG_VALIDATE=1`, `#1067`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct BvhTraversalValidateSummary {
    // Stage 1: TLAS Root
    #[serde(default)]
    pub(crate) tlas_roots_inspected: u64,
    #[serde(default)]
    pub(crate) tlas_root_unmapped: u64,
    #[serde(default)]
    pub(crate) tlas_root_zeroed: u64,
    #[serde(default)]
    pub(crate) tlas_root_inverted_aabb: u64,
    #[serde(default)]
    pub(crate) tlas_root_header: u64,
    // Stage 2: TLAS Internal
    #[serde(default)]
    pub(crate) tlas_box16_nodes: u64,
    #[serde(default)]
    pub(crate) tlas_box32_nodes: u64,
    #[serde(default)]
    pub(crate) tlas_box_inverted_aabb: u64,
    #[serde(default)]
    pub(crate) tlas_child_unmapped: u64,
    #[serde(default)]
    pub(crate) tlas_child_zeroed: u64,
    #[serde(default)]
    pub(crate) tlas_child_tag_counts: [u64; 8],
    // Stage 3: InstanceNode
    #[serde(default)]
    pub(crate) instance_nodes_inspected: u64,
    #[serde(default)]
    pub(crate) instance_node_unmapped: u64,
    #[serde(default)]
    pub(crate) instance_node_zeroed: u64,
    #[serde(default)]
    pub(crate) instance_xform_invalid: u64,
    #[serde(default)]
    pub(crate) instance_mask_zero: u64,
    #[serde(default)]
    pub(crate) instance_blas_sentinel: u64,
    #[serde(default)]
    pub(crate) instance_blas_unmapped: u64,
    #[serde(default)]
    pub(crate) instance_blas_zeroed: u64,
    // Stage 4: BLAS -> Triangle
    #[serde(default)]
    pub(crate) unique_blas_reached: u64,
    #[serde(default)]
    pub(crate) blas_root_inverted_aabb: u64,
    #[serde(default)]
    pub(crate) blas_root_header: u64,
    #[serde(default)]
    pub(crate) blas_box_inverted_aabb: u64,
    #[serde(default)]
    pub(crate) blas_child_unmapped: u64,
    #[serde(default)]
    pub(crate) blas_child_zeroed: u64,
    #[serde(default)]
    pub(crate) blas_reachable_tri_nodes: u64,
    #[serde(default)]
    pub(crate) blas_tri_zeroed: u64,
    #[serde(default)]
    pub(crate) blas_tri_degenerate: u64,
}

impl BvhTraversalValidateSummary {
    /// Construct a JSON-serializable summary from
    /// [`nyxia_d3d12::BvhTraversalValidateSnapshot`].
    pub(crate) const fn from_snapshot(snap: &nyxia_d3d12::BvhTraversalValidateSnapshot) -> Self {
        Self {
            tlas_roots_inspected: snap.tlas_roots_inspected,
            tlas_root_unmapped: snap.tlas_root_unmapped,
            tlas_root_zeroed: snap.tlas_root_zeroed,
            tlas_root_inverted_aabb: snap.tlas_root_inverted_aabb,
            tlas_root_header: snap.tlas_root_header,
            tlas_box16_nodes: snap.tlas_box16_nodes,
            tlas_box32_nodes: snap.tlas_box32_nodes,
            tlas_box_inverted_aabb: snap.tlas_box_inverted_aabb,
            tlas_child_unmapped: snap.tlas_child_unmapped,
            tlas_child_zeroed: snap.tlas_child_zeroed,
            tlas_child_tag_counts: snap.tlas_child_tag_counts,
            instance_nodes_inspected: snap.instance_nodes_inspected,
            instance_node_unmapped: snap.instance_node_unmapped,
            instance_node_zeroed: snap.instance_node_zeroed,
            instance_xform_invalid: snap.instance_xform_invalid,
            instance_mask_zero: snap.instance_mask_zero,
            instance_blas_sentinel: snap.instance_blas_sentinel,
            instance_blas_unmapped: snap.instance_blas_unmapped,
            instance_blas_zeroed: snap.instance_blas_zeroed,
            unique_blas_reached: snap.unique_blas_reached,
            blas_root_inverted_aabb: snap.blas_root_inverted_aabb,
            blas_root_header: snap.blas_root_header,
            blas_box_inverted_aabb: snap.blas_box_inverted_aabb,
            blas_child_unmapped: snap.blas_child_unmapped,
            blas_child_zeroed: snap.blas_child_zeroed,
            blas_reachable_tri_nodes: snap.blas_reachable_tri_nodes,
            blas_tri_zeroed: snap.blas_tri_zeroed,
            blas_tri_degenerate: snap.blas_tri_degenerate,
        }
    }
}

/// One serialized non-zero `F_va` missed-VA sample entry emitted under
/// `bvh_telemetry.fva_miss_samples` when populated (`#1140`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct FvaMissSampleSummary {
    /// Which translator's shader recorded it (`"dxil"` or `"fssm"`).
    #[serde(default)]
    pub(crate) path: String,
    /// Sample kind (`"nonzero_read_miss"`, `"wp_dropped_write"`, or `"unmapped_write_miss"`).
    pub(crate) kind: String,
    /// Offending 64-bit guest virtual address formatted as `0x{:016x}`.
    pub(crate) guest_va: String,
    /// Requested memory access width in bytes.
    pub(crate) access_bytes: u32,
    /// Tag of the shader that made the access, as eight hex digits.
    #[serde(default)]
    pub(crate) shader_tag: String,
    /// `pso_hash` prefix that tag resolves to, or `unknown` / `ambiguous`.
    #[serde(default)]
    pub(crate) pso_hash: String,
    /// Site number on the module's `va_sites` line.
    #[serde(default)]
    pub(crate) site: u32,
}

/// Non-zero `F_va` misses per translation path since the sample rings were last emptied.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct FvaPathMissesSummary {
    pub(crate) dxil_read: u32,
    pub(crate) dxil_write: u32,
    pub(crate) fssm_read: u32,
    pub(crate) fssm_write: u32,
}

/// Opt-in cumulative software BVH + `F_va` telemetry counters since device creation
/// (`NYXIA_RT_BVH_TELEMETRY=1`, `#1019`, `#1067`, `#1140`).
///
/// Slots `[0..16]` match upstream `gfx10-spv` `BvhTelemetry::CountersAt` (`gantry#236`);
/// slots `[16..20]` report Nyxia `F_va` read/null/write misses and write-protect drops alongside
/// derived `fva_nonzero_read_misses` / `fva_read_misses_non_bvh` and up to 128 non-zero missed-VA
/// samples when recorded. Per-device counters are cumulative `u32` device-scope atomics since
/// device creation and may wrap on very long runs.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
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
    /// Non-empty box child tests rejected for canonical `min > max` on any axis.
    #[serde(default)]
    pub(crate) box_inverted_bounds_rejected: u32,
    /// `box_hits` whose child pointer tag matches `box16` or `box32`.
    #[serde(default)]
    pub(crate) box_hit_child_box: u32,
    /// `box_hits` whose child pointer tag lies in triangle tags `0..=3`.
    #[serde(default)]
    pub(crate) box_hit_child_tri: u32,
    /// `box_hits` whose child pointer tag is `6` (`InstanceNode`).
    #[serde(default)]
    pub(crate) box_hit_child_instance: u32,
    /// `box_hits` with any other child pointer tag (e.g. tag `7`).
    #[serde(default)]
    pub(crate) box_hit_child_other: u32,
    /// Non-empty box child tests with valid ray where at least one bound was NaN.
    #[serde(default)]
    pub(crate) box_nan_bounds_rejected: u32,
    /// Non-empty box child tests where the ray failed R1 input guards.
    #[serde(default)]
    pub(crate) box_ray_bad_rejected: u32,
    /// Non-empty box child tests with valid ray and valid non-inverted bounds that missed.
    #[serde(default)]
    pub(crate) box_miss_slab: u32,
    /// Total `F_va(..., is_write = false)` unmapped read misses across BVH and non-BVH shaders.
    #[serde(default)]
    pub(crate) fva_all_read_misses: u32,
    /// `F_va(0, is_write = false)` null-pointer read misses (subset of `fva_all_read_misses`).
    #[serde(default)]
    pub(crate) fva_null_read_misses: u32,
    /// Derived non-zero `F_va` read misses (`fva_all_read_misses.saturating_sub(fva_null_read_misses)`).
    #[serde(default)]
    pub(crate) fva_nonzero_read_misses: u32,
    /// Derived non-BVH `F_va` read misses (`fva_all_read_misses.saturating_sub(translate_invalid_nodes)`).
    #[serde(default)]
    pub(crate) fva_read_misses_non_bvh: u32,
    /// `F_va(..., is_write = true)` hits on mapped `VA_ENTRY_FLAG_WRITE_PROTECTED` entries.
    #[serde(default)]
    pub(crate) fva_wp_dropped_writes: u32,
    /// `F_va(..., is_write = true)` unmapped write misses.
    #[serde(default)]
    pub(crate) fva_write_misses_unmapped: u32,
    /// Non-zero misses per translation path.
    #[serde(default)]
    pub(crate) fva_path_misses: FvaPathMissesSummary,
    /// Bounded sample ring of the first non-zero `F_va` misses (omitted when empty).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) fva_miss_samples: Vec<FvaMissSampleSummary>,
    /// The sampled rays as a whole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) rays: Option<BvhRaysSummary>,
}

/// What the sampled BVH rays say: are they plausible, is the root the same and sensible, is the
/// node data there.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct BvhRaysSummary {
    /// `no_rays`, `yes`, `some_bad` or `no`.
    pub(crate) rays_plausible: String,
    /// `no_rays`, `same_known_root`, `same_root_unconfirmed` or `varies`.
    pub(crate) root_check: String,
    /// `no_rays`, `present`, `partly` or `missing`.
    pub(crate) node_data: String,
    pub(crate) rays_sampled: u32,
    pub(crate) rays_dropped: u64,
    pub(crate) torn_steps: u32,
    pub(crate) bad_direction: u32,
    pub(crate) zero_extent: u32,
    pub(crate) first_node_unread: u32,
    pub(crate) first_node_all_zero: u32,
    pub(crate) distinct_first_node_pointers: u32,
    /// The most common first node pointers with their ray counts.
    pub(crate) first_node_pointers: Vec<(String, u32)>,
    pub(crate) distinct_bases: u32,
    pub(crate) base_is_known_root: u32,
    pub(crate) known_roots: u32,
    pub(crate) first_node_owner_guest: u32,
    pub(crate) first_node_owner_shadow: u32,
    pub(crate) first_node_owner_unmapped: u32,
    /// Recorded steps per ray to the number of rays with that many.
    pub(crate) steps_histogram: std::collections::BTreeMap<u32, u32>,
    /// Hit children of the sampled box tests by raw pointer tag, zero pointers apart.
    pub(crate) hit_child_tags: [u32; 8],
    pub(crate) hit_child_zero: u32,
    /// What rays did after their first hit on a child that is not a box or a triangle.
    pub(crate) after_leaf: std::collections::BTreeMap<String, u32>,
    pub(crate) unrewritten_bvh_modules: u64,
}

impl BvhRaysSummary {
    pub(crate) fn from_summary(s: nyxia_d3d12::BvhRaySummary) -> Self {
        Self {
            rays_plausible: s.rays_plausible.to_string(),
            root_check: s.root_check.to_string(),
            node_data: s.node_data.to_string(),
            rays_sampled: s.rays_sampled,
            rays_dropped: s.rays_dropped,
            torn_steps: s.torn_steps,
            bad_direction: s.bad_direction,
            zero_extent: s.zero_extent,
            first_node_unread: s.first_node_unread,
            first_node_all_zero: s.first_node_all_zero,
            distinct_first_node_pointers: s.distinct_first_node_pointers,
            first_node_pointers: s
                .first_node_pointers
                .into_iter()
                .map(|(pointer, rays)| (format!("0x{pointer:x}"), rays))
                .collect(),
            distinct_bases: s.distinct_bases,
            base_is_known_root: s.base_is_known_root,
            known_roots: s.known_roots,
            first_node_owner_guest: s.first_node_owner_guest,
            first_node_owner_shadow: s.first_node_owner_shadow,
            first_node_owner_unmapped: s.first_node_owner_unmapped,
            steps_histogram: s.steps_histogram,
            hit_child_tags: s.hit_child_tags,
            hit_child_zero: s.hit_child_zero,
            after_leaf: s
                .after_leaf
                .into_iter()
                .map(|(outcome, rays)| (outcome.to_string(), rays))
                .collect(),
            unrewritten_bvh_modules: s.unrewritten_bvh_modules,
        }
    }
}

impl BvhTelemetrySummary {
    /// Add the sampled rays of the session.
    pub(crate) fn with_sampled_rays(mut self) -> Self {
        self.rays = nyxia_d3d12::snapshot_global_bvh_rays()
            .map(|report| BvhRaysSummary::from_summary(report.summary));
        self
    }

    /// Convert from a `nyxia_d3d12::BvhTelemetrySnapshot`.
    pub(crate) fn from_snapshot(snap: nyxia_d3d12::BvhTelemetrySnapshot) -> Self {
        Self {
            box16_tests: snap.box16_tests,
            box32_tests: snap.box32_tests,
            tri_tests: snap.tri_tests,
            tri_hits: snap.tri_hits,
            box_hits: snap.box_hits,
            invalid_nodes: snap.invalid_nodes,
            tri_bad_or_degenerate: snap.tri_bad_or_degenerate,
            translate_invalid_nodes: snap.translate_invalid_nodes,
            box_inverted_bounds_rejected: snap.box_inverted_bounds_rejected,
            box_hit_child_box: snap.box_hit_child_box,
            box_hit_child_tri: snap.box_hit_child_tri,
            box_hit_child_instance: snap.box_hit_child_instance,
            box_hit_child_other: snap.box_hit_child_other,
            box_nan_bounds_rejected: snap.box_nan_bounds_rejected,
            box_ray_bad_rejected: snap.box_ray_bad_rejected,
            box_miss_slab: snap.box_miss_slab,
            fva_all_read_misses: snap.fva_all_read_misses,
            fva_null_read_misses: snap.fva_null_read_misses,
            fva_nonzero_read_misses: snap.fva_nonzero_read_misses(),
            fva_read_misses_non_bvh: snap.fva_read_misses_non_bvh(),
            fva_wp_dropped_writes: snap.fva_wp_dropped_writes,
            fva_write_misses_unmapped: snap.fva_write_misses_unmapped,
            fva_path_misses: FvaPathMissesSummary {
                dxil_read: snap.fva_path_misses.dxil_read,
                dxil_write: snap.fva_path_misses.dxil_write,
                fssm_read: snap.fva_path_misses.fssm_read,
                fssm_write: snap.fva_path_misses.fssm_write,
            },
            fva_miss_samples: snap
                .fva_miss_samples_slice()
                .iter()
                .map(|s| FvaMissSampleSummary {
                    path: s.path.name().to_string(),
                    kind: s.kind_name().to_string(),
                    guest_va: format!("0x{:016x}", s.guest_va),
                    access_bytes: s.access_bytes,
                    shader_tag: format!("{:08x}", s.shader_tag),
                    pso_hash: nyxia_d3d12::resolve_shader_tag(s.shader_tag),
                    site: s.site,
                })
                .collect(),
            rays: None,
        }
    }
}

/// Privacy-safe snapshot of [`crate::runtime::RebarGpuHeapAllocator`] counters (`#1078`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RebarAllocatorSummary {
    pub(crate) enabled: bool,
    pub(crate) budget_bytes: u64,
    #[serde(default)]
    pub(crate) attempts: u64,
    pub(crate) allocs: u64,
    pub(crate) bytes_allocated: u64,
    #[serde(default)]
    pub(crate) live_bytes: u64,
    pub(crate) peak_bytes: u64,
    pub(crate) fallbacks_budget: u64,
    pub(crate) fallbacks_headroom: u64,
    pub(crate) fallbacks_va_ceiling: u64,
    pub(crate) fallbacks_small: u64,
    pub(crate) fallbacks_driver: u64,
    pub(crate) retires: u64,
    pub(crate) destroyed: u64,
}

impl RebarAllocatorSummary {
    /// Disabled summary emitted when `NYXIA_REBAR_ALLOC` is off or unsupported.
    pub(crate) const fn disabled() -> Self {
        Self {
            enabled: false,
            budget_bytes: 0,
            attempts: 0,
            allocs: 0,
            bytes_allocated: 0,
            live_bytes: 0,
            peak_bytes: 0,
            fallbacks_budget: 0,
            fallbacks_headroom: 0,
            fallbacks_va_ceiling: 0,
            fallbacks_small: 0,
            fallbacks_driver: 0,
            retires: 0,
            destroyed: 0,
        }
    }

    /// Snapshot an active allocator.
    pub(crate) fn from_allocator(alloc: &crate::runtime::RebarGpuHeapAllocator) -> Self {
        let s = alloc.stats();
        Self {
            enabled: true,
            budget_bytes: alloc.effective_budget_bytes(),
            attempts: s.attempts,
            allocs: s.allocs,
            bytes_allocated: s.bytes_allocated,
            live_bytes: s.live_bytes,
            peak_bytes: s.peak_bytes,
            fallbacks_budget: s.fallbacks_budget,
            fallbacks_headroom: s.fallbacks_headroom,
            fallbacks_va_ceiling: s.fallbacks_va_ceiling,
            fallbacks_small: s.fallbacks_small,
            fallbacks_driver: s.fallbacks_driver,
            retires: s.retires,
            destroyed: s.destroyed,
        }
    }

    /// Format a concise `stderr` summary line for allocator counters.
    pub(crate) fn format_stderr_line(self) -> String {
        format!(
            "[nyxia-rebar] enabled={} budget_mib={} attempts={} allocs={} bytes_mib={} live_mib={} peak_mib={} retires={} destroyed={} fallbacks(budget={},headroom={},va_ceiling={},small={},driver={})",
            self.enabled,
            self.budget_bytes >> 20,
            self.attempts,
            self.allocs,
            self.bytes_allocated >> 20,
            self.live_bytes >> 20,
            self.peak_bytes >> 20,
            self.retires,
            self.destroyed,
            self.fallbacks_budget,
            self.fallbacks_headroom,
            self.fallbacks_va_ceiling,
            self.fallbacks_small,
            self.fallbacks_driver,
        )
    }
}

/// Privacy-safe snapshot of D3D12 ReBAR direct-aliasing and bypass counters (`#1078`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RebarD3d12Summary {
    pub(crate) uma_direct_hits: u64,
    pub(crate) placed_alias_hits: u64,
    pub(crate) shadow_bypasses: u64,
    pub(crate) slabs_registered: u64,
    pub(crate) bytes_registered: u64,
}

impl RebarD3d12Summary {
    /// Component-wise saturating difference between `after` and `before`.
    pub(crate) const fn delta(
        after: nyxia_d3d12::trace::RebarTelemetrySnapshot,
        before: nyxia_d3d12::trace::RebarTelemetrySnapshot,
    ) -> Self {
        Self {
            uma_direct_hits: after
                .rebar_uma_direct_hits
                .saturating_sub(before.rebar_uma_direct_hits),
            placed_alias_hits: after
                .rebar_placed_alias_hits
                .saturating_sub(before.rebar_placed_alias_hits),
            shadow_bypasses: after
                .rebar_shadow_bypasses
                .saturating_sub(before.rebar_shadow_bypasses),
            slabs_registered: after
                .rebar_slabs_registered
                .saturating_sub(before.rebar_slabs_registered),
            bytes_registered: after
                .rebar_bytes_registered
                .saturating_sub(before.rebar_bytes_registered),
        }
    }
}

/// Shadow slab count and cumulative byte count for one allocation origin bucket (`#1078`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ShadowOriginBucketSummary {
    pub(crate) count: u64,
    pub(crate) bytes: u64,
}

impl ShadowOriginBucketSummary {
    const fn from_bucket(b: nyxia_d3d12::trace::ShadowOriginBucket) -> Self {
        Self {
            count: b.count,
            bytes: b.bytes,
        }
    }
}

/// Privacy-safe breakdown of `ShadowArena` slab creations by guest allocator origin (`#1078`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ShadowSlabsByOriginSummary {
    pub(crate) xmem_graphics: ShadowOriginBucketSummary,
    pub(crate) xmem_virtual_alloc: ShadowOriginBucketSummary,
    pub(crate) virtual_alloc: ShadowOriginBucketSummary,
    pub(crate) xmem_alloc_default: ShadowOriginBucketSummary,
    pub(crate) mem_physical: ShadowOriginBucketSummary,
    pub(crate) unknown: ShadowOriginBucketSummary,
}

impl ShadowSlabsByOriginSummary {
    /// Convert a [`nyxia_d3d12::trace::ShadowSlabOriginSnapshot`] into a JSON summary.
    pub(crate) const fn from_snapshot(snap: nyxia_d3d12::trace::ShadowSlabOriginSnapshot) -> Self {
        Self {
            xmem_graphics: ShadowOriginBucketSummary::from_bucket(snap.xmem_graphics),
            xmem_virtual_alloc: ShadowOriginBucketSummary::from_bucket(snap.xmem_virtual_alloc),
            virtual_alloc: ShadowOriginBucketSummary::from_bucket(snap.virtual_alloc),
            xmem_alloc_default: ShadowOriginBucketSummary::from_bucket(snap.xmem_alloc_default),
            mem_physical: ShadowOriginBucketSummary::from_bucket(snap.mem_physical),
            unknown: ShadowOriginBucketSummary::from_bucket(snap.unknown),
        }
    }

    /// Total shadow slabs across all origin buckets.
    pub(crate) const fn total_count(self) -> u64 {
        self.xmem_graphics
            .count
            .saturating_add(self.xmem_virtual_alloc.count)
            .saturating_add(self.virtual_alloc.count)
            .saturating_add(self.xmem_alloc_default.count)
            .saturating_add(self.mem_physical.count)
            .saturating_add(self.unknown.count)
    }

    /// Format a single-line privacy-safe diagnostic summary for `stderr`.
    pub(crate) fn format_stderr_line(self) -> String {
        format!(
            "[nyxia-d3d12] shadow_slabs_by_origin: xmem_graphics=({},{}MiB) xmem_virtual_alloc=({},{}MiB) virtual_alloc=({},{}MiB) xmem_alloc_default=({},{}MiB) mem_physical=({},{}MiB) unknown=({},{}MiB)",
            self.xmem_graphics.count,
            self.xmem_graphics.bytes >> 20,
            self.xmem_virtual_alloc.count,
            self.xmem_virtual_alloc.bytes >> 20,
            self.virtual_alloc.count,
            self.virtual_alloc.bytes >> 20,
            self.xmem_alloc_default.count,
            self.xmem_alloc_default.bytes >> 20,
            self.mem_physical.count,
            self.mem_physical.bytes >> 20,
            self.unknown.count,
            self.unknown.bytes >> 20,
        )
    }
}

/// Privacy-safe summary of `ShadowArena` range-ownership and pre-submit copy flush counters
/// (`#1066`, `#1095`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ShadowOwnershipSummary {
    pub(crate) promotions: u64,
    pub(crate) gap_copies: u64,
    pub(crate) cpu_invalidations: u64,
    pub(crate) coherent_page_invalidations: u64,
    pub(crate) pre_submit_flushes: u64,
    pub(crate) pre_submit_copy_bytes: u64,
}

impl ShadowOwnershipSummary {
    /// Convert a [`nyxia_d3d12::ShadowOwnershipTelemetry`] snapshot into its JSON summary form.
    pub(crate) const fn from_snapshot(snap: nyxia_d3d12::ShadowOwnershipTelemetry) -> Self {
        Self {
            promotions: snap.promotions,
            gap_copies: snap.gap_copies,
            cpu_invalidations: snap.cpu_invalidations,
            coherent_page_invalidations: snap.coherent_page_invalidations,
            pre_submit_flushes: snap.pre_submit_flushes,
            pre_submit_copy_bytes: snap.pre_submit_copy_bytes,
        }
    }
}

/// Format a concise `stderr` summary for ReBAR D3D12 counters (`#1078`).
pub(crate) fn format_rebar_d3d12_stderr_line(s: RebarD3d12Summary) -> String {
    format!(
        "[nyxia-d3d12] rebar_d3d12: uma_direct_hits={} placed_alias_hits={} shadow_bypasses={} slabs_registered={} bytes_mib={}",
        s.uma_direct_hits,
        s.placed_alias_hits,
        s.shadow_bypasses,
        s.slabs_registered,
        s.bytes_registered >> 20,
    )
}

/// Format concise `stderr` summary lines for ReBAR allocator, D3D12 bypass, and
/// `shadow_slabs_by_origin` telemetry when enabled or active (`#1078`, `#1081`).
pub(crate) fn format_rebar_telemetry_stderr_lines(
    rebar_allocator: Option<RebarAllocatorSummary>,
    rebar_d3d12: Option<RebarD3d12Summary>,
    shadow_slabs_by_origin: Option<ShadowSlabsByOriginSummary>,
    d3d12_trace_enabled: bool,
) -> Vec<String> {
    let rebar_enabled = rebar_allocator.is_some_and(|a| a.enabled);
    let has_shadow_slabs = shadow_slabs_by_origin.is_some_and(|o| o.total_count() > 0);
    if !(rebar_enabled || has_shadow_slabs || d3d12_trace_enabled) {
        return Vec::new();
    }
    let mut lines = Vec::new();
    if let Some(a) = rebar_allocator {
        lines.push(a.format_stderr_line());
    }
    if let Some(d) = rebar_d3d12 {
        lines.push(format_rebar_d3d12_stderr_line(d));
    }
    if let Some(o) = shadow_slabs_by_origin {
        lines.push(o.format_stderr_line());
    }
    lines
}

/// Emit concise ReBAR and `shadow_slabs_by_origin` diagnostic lines to `stderr`.
pub(crate) fn emit_rebar_telemetry_stderr(
    rebar_allocator: Option<RebarAllocatorSummary>,
    rebar_d3d12: Option<RebarD3d12Summary>,
    shadow_slabs_by_origin: Option<ShadowSlabsByOriginSummary>,
    d3d12_trace_enabled: bool,
) {
    for line in format_rebar_telemetry_stderr_lines(
        rebar_allocator,
        rebar_d3d12,
        shadow_slabs_by_origin,
        d3d12_trace_enabled,
    ) {
        eprintln!("{line}");
    }
}
