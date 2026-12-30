use serde::{Deserialize, Serialize};

use crate::boot_cli::BootStage;

use super::core::{
    BOOT_SUMMARY_SCHEMA_VERSION, BootD3d12Summary, BootFaultSummary, BootGpuMilestonesSummary,
    BootHleSummary, BootProbeStatus, GpuRuntimeKind,
};
use super::dstorage::{DStorageSummary, XboxExtSlotSummary};
use super::execute_indirect::ExecuteIndirectSummary;
use super::frame_times::FrameTimeStatsSummary;
use super::resources::{
    FssmShaderCompilationSummary, HostResourcesSummary, ResourceMemoryProfileSummary,
    UploadFlushSummary, VramResidencySummary,
};
use super::telemetry::{
    BvhTelemetrySummary, BvhTraversalValidateSummary, BvhValidationSummary, PipelineCacheSummary,
    RebarAllocatorSummary, RebarD3d12Summary, RtTimestampsSummary, ShaderCacheSummary,
    ShadowOwnershipSummary, ShadowSlabsByOriginSummary, VkPipelineFeedbackSummary,
};
use super::timeline::{PhaseTimersSummary, TimeToFirst3dSummary};

/// Privacy-safe summary entry for a single `--dump-frame-at <FRAME=PATH>` target.
///
/// Intentionally contains no host file path.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct FrameAtDumpSummary {
    /// Requested minimum frame index (`FRAME` from `--dump-frame-at`).
    pub(crate) target_frame: u64,
    /// Whether this target was successfully persisted as a valid PNG.
    pub(crate) dumped: bool,
    /// Actual presented `frame_index` captured (`>= target_frame`), or `null` if not captured.
    pub(crate) captured_frame_index: Option<u64>,
    /// Pixel dimensions `[width, height]` of the captured frame, or `null` if not captured.
    pub(crate) dimensions: Option<[u32; 2]>,
}

/// Sets of the root signature already set, made over bound root arguments, per phase.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SameRootSignatureSetsSummary {
    /// `SetComputeRootSignature`.
    #[serde(default)]
    pub(crate) compute: u64,
    /// `SetGraphicsRootSignature`.
    #[serde(default)]
    pub(crate) graphics: u64,
}

impl SameRootSignatureSetsSummary {
    /// Read the process-wide counters.
    pub(crate) fn capture() -> Self {
        let sets = nyxia_d3d12::cmdlist::snapshot_same_root_signature_sets();
        Self {
            compute: sets.compute,
            graphics: sets.graphics,
        }
    }
}

/// What became of the direct `DispatchMesh` calls (Xbox command list slot 129).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DirectMeshDispatchSummary {
    /// Mesh draws recorded on the host.
    #[serde(default)]
    pub(crate) recorded: u64,
    /// Calls with a zero group count, which draw nothing.
    #[serde(default)]
    pub(crate) zero_groups: u64,
    /// Mesh draws dropped for a pipeline or recording reason.
    #[serde(default)]
    pub(crate) skipped: u64,
    /// Calls that did nothing: they did not look like a mesh draw, or exceeded a limit.
    #[serde(default)]
    pub(crate) refused: u64,
}

impl DirectMeshDispatchSummary {
    /// Read the process-wide counters.
    pub(crate) fn capture() -> Self {
        let stats = nyxia_d3d12::cmdlist::snapshot_direct_mesh_draw_stats();
        Self {
            recorded: stats.recorded,
            zero_groups: stats.zero_groups,
            skipped: stats.skipped,
            refused: stats.refused,
        }
    }
}

/// Privacy-safe console model token emitted in run summaries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ConsoleModelToken {
    /// Xbox Series X (`"series_x"`).
    #[default]
    SeriesX,
    /// Xbox Series S (`"series_s"`).
    SeriesS,
}

impl From<nyxia_hle::console_model::ConsoleModel> for ConsoleModelToken {
    fn from(model: nyxia_hle::console_model::ConsoleModel) -> Self {
        match model {
            nyxia_hle::console_model::ConsoleModel::SeriesX => Self::SeriesX,
            nyxia_hle::console_model::ConsoleModel::SeriesS => Self::SeriesS,
        }
    }
}

/// Console model reported to the title during the run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ConsoleModelSummary {
    /// Effective console model token (`"series_x"` or `"series_s"`).
    #[serde(default)]
    pub(crate) model: ConsoleModelToken,
    /// Whether `NYXIA_CONSOLE_MODEL` overrode the configured setting.
    #[serde(default)]
    pub(crate) env_override: bool,
    /// Reported total physical memory in MiB (`16384` or `10240`).
    #[serde(default)]
    pub(crate) memory_total_mib: u64,
    /// Reported available physical memory in MiB (`12288` or `7680`).
    #[serde(default)]
    pub(crate) memory_available_mib: u64,
}

impl ConsoleModelSummary {
    /// Build a summary from a [`nyxia_hle::console_model::ConsoleModelReport`].
    pub(crate) fn from_report(r: nyxia_hle::console_model::ConsoleModelReport) -> Self {
        Self {
            model: r.model.into(),
            env_override: r.env_override,
            memory_total_mib: r.memory_total_mib,
            memory_available_mib: r.memory_available_mib,
        }
    }
}

/// Guest threads and what was asked about the guest processor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct GuestCpuSummary {
    /// The answers of earlier builds were given (`NYXIA_GUEST_CPU=previous`).
    #[serde(default)]
    pub(crate) previous_answers: bool,
    /// Guest threads created, without the main thread.
    #[serde(default)]
    pub(crate) threads_created: u64,
    /// Calls that asked for the processor layout or count.
    #[serde(default)]
    pub(crate) layout_queries: u64,
    /// Affinity masks a thread asked for.
    #[serde(default)]
    pub(crate) affinity_sets: u64,
    /// Ideal processors a thread asked for.
    #[serde(default)]
    pub(crate) ideal_processor_sets: u64,
}

impl GuestCpuSummary {
    /// Read the process-wide counters.
    pub(crate) fn capture() -> Self {
        let r = nyxia_hle::guest_cpu::report();
        Self {
            previous_answers: r.previous_answers,
            threads_created: r.threads_created,
            layout_queries: r.layout_queries,
            affinity_sets: r.affinity_sets,
            ideal_processor_sets: r.ideal_processor_sets,
        }
    }
}

/// Deterministic, privacy-safe summary written by `--probe-summary-json <PATH>` (schema v1).
///
/// Field declaration order is the JSON serialization order. The summary intentionally contains
/// only fixed enum tokens, requested numeric inputs, the VFS-internal entry path, counters, and
/// elapsed time; no host paths, error strings, adapter names, addresses, handles, or raw logs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct BootProbeSummary {
    /// Summary schema version (`BOOT_SUMMARY_SCHEMA_VERSION`).
    pub(crate) schema_version: u32,
    /// Requested boot-probe stage (`map`, `init`, or `entry`).
    pub(crate) stage: BootStage,
    /// Completed terminal status or `ERROR` on the CLI error path.
    pub(crate) status: BootProbeStatus,
    /// Guest exit code, present only for completed `EXITED` entry runs.
    pub(crate) exit_code: Option<i32>,
    /// Requested timeout value passed to the probe.
    pub(crate) timeout_ms: u64,
    /// Elapsed probe execution milliseconds (saturating conversion, the only varying field).
    pub(crate) elapsed_ms: u64,
    /// Resolved normalized VFS-internal entry executable path (`null` on `ERROR`).
    pub(crate) entry: Option<String>,
    /// Privacy-safe GPU runtime classification.
    pub(crate) gpu_runtime: GpuRuntimeKind,
    /// VEH fault counters (zeros for map/ERROR/non-Windows/non-x86_64).
    pub(crate) faults: BootFaultSummary,
    /// HLE trace summary.
    pub(crate) hle: BootHleSummary,
    /// D3D12 trace summary.
    pub(crate) d3d12: BootD3d12Summary,
    /// Total frames presented to the DXGI frame sink during the probe.
    #[serde(default)]
    pub(crate) frames_presented: u64,
    /// Whether `--dump-first-frame` successfully persisted frame #0 as a valid PNG.
    #[serde(default)]
    pub(crate) first_frame_dumped: bool,
    /// Pixel dimensions `[width, height]` of the dumped first frame, or `null` if none was dumped.
    #[serde(default)]
    pub(crate) first_frame_dimensions: Option<[u32; 2]>,
    /// Whether `--dump-first-nonblack-frame` successfully persisted a non-black frame as a valid PNG.
    #[serde(default)]
    pub(crate) first_nonblack_frame_dumped: bool,
    /// Pixel dimensions `[width, height]` of the dumped first non-black frame, or `null` if none was dumped.
    #[serde(default)]
    pub(crate) first_nonblack_frame_dimensions: Option<[u32; 2]>,
    /// Zero-based presented frame index of the dumped first non-black frame, or `null` if none was dumped.
    #[serde(default)]
    pub(crate) first_nonblack_frame_index: Option<u64>,
    /// Whether `--dump-last-frame` successfully persisted the final presented frame as a valid PNG.
    #[serde(default)]
    pub(crate) last_frame_dumped: bool,
    /// Pixel dimensions `[width, height]` of the dumped final frame, or `null` if none was dumped.
    #[serde(default)]
    pub(crate) last_frame_dimensions: Option<[u32; 2]>,
    /// Presented `frame_index` of the dumped final frame, or `null` if none was dumped.
    #[serde(default)]
    pub(crate) last_frame_index: Option<u64>,
    /// Per-target privacy-safe outcomes for `--dump-frame-at <FRAME=PATH>` (no host file paths).
    #[serde(default)]
    pub(crate) frame_at_dumps: Vec<FrameAtDumpSummary>,
    /// GPU execution milestone counters observed during the probe.
    #[serde(default)]
    pub(crate) gpu_milestones: BootGpuMilestonesSummary,
    /// Live, peak, and cumulative host resource telemetry (`null` when no session host is active).
    #[serde(default)]
    pub(crate) host_resources: Option<HostResourcesSummary>,
    /// `NOBC+FSSM` shader compilation counters by strict vs fallback policy during the probe.
    #[serde(default)]
    pub(crate) fssm_shader_compilation: FssmShaderCompilationSummary,
    /// Mapped upload buffer flush telemetry counters observed during the probe.
    #[serde(default)]
    pub(crate) upload_flush: UploadFlushSummary,
    /// Guest resource lifecycle/residency and CPU shadow memory profile observed during the probe.
    #[serde(default)]
    pub(crate) resource_memory_profile: ResourceMemoryProfileSummary,
    /// Per-action-kind `ExecuteIndirect` recorded and rejected counts observed during the probe.
    #[serde(default)]
    pub(crate) execute_indirect: ExecuteIndirectSummary,
    /// Sets of the root signature already set that had root arguments to keep, since the process
    /// started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) same_root_signature_sets: Option<SameRootSignatureSetsSummary>,
    /// Sanitized (`slot` + `calls` only) Xbox command-list discovery slot counts observed during
    /// the probe, sorted descending by `calls` then ascending by `slot`.
    #[serde(default)]
    pub(crate) xbox_cmdlist_ext_slots: Vec<XboxExtSlotSummary>,
    /// Outcomes of the direct `DispatchMesh` calls since the process started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) direct_mesh_dispatch: Option<DirectMeshDispatchSummary>,
    /// Guest thread and processor counters since the process started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) guest_cpu: Option<GuestCpuSummary>,
    /// Console model reported to the title for the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) console_model: Option<ConsoleModelSummary>,
    /// DirectStorage completion-mechanism and BCPack telemetry observed during the probe.
    #[serde(default)]
    pub(crate) dstorage: DStorageSummary,
    /// Privacy-safe `VkPipelineCache` initialization diagnostics (omitted when `--pipeline-cache` was not supplied).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) pipeline_cache: Option<PipelineCacheSummary>,
    /// Privacy-safe persistent SPIR-V `ShaderCache` diagnostics (omitted when no shader cache path was active).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) shader_cache: Option<ShaderCacheSummary>,
    /// Driver-side `VkPipelineCreationFeedback` and split mesh physical pipeline metrics captured
    /// from concrete `VkHost::pipeline_metrics()` (omitted when no `VkHost` is active).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vk_pipeline_feedback: Option<VkPipelineFeedbackSummary>,
    /// Additive `time_to_first_3d` milestone timeline and host-commit boundary snapshots.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) time_to_first_3d: Option<TimeToFirst3dSummary>,
    /// Additive bounded phase timers for DirectStorage (`nyxia-hle`) and D3D12 (`nyxia-d3d12`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) phase_timers: Option<PhaseTimersSummary>,
    /// Opt-in internal per-pass RT GPU timestamp summary (`NYXIA_RT_TIMESTAMPS=1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) rt_timestamps: Option<RtTimestampsSummary>,
    /// Opt-in cumulative software BVH intersection telemetry counters since device creation
    /// (`NYXIA_RT_BVH_TELEMETRY=1`, `#1019`). Counters are `u32` device-scope atomics and may
    /// wrap on very long runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) bvh_telemetry: Option<BvhTelemetrySummary>,
    /// Opt-in bounded BVH shadow-subrange validation summary (`NYXIA_RT_DIAG_VALIDATE=1`, `#1016`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) bvh_validation: Option<BvhValidationSummary>,
    /// Opt-in 4-stage `TLAS -> InstanceNode -> BLAS -> Triangle` traversal progression summary
    /// (`NYXIA_RT_DIAG_VALIDATE=1`, `#1067`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) bvh_traversal_validate: Option<BvhTraversalValidateSummary>,
    /// Opt-in per-present frame-time P50/P95/P99 split into streaming/warmup and steady-state
    /// intervals (`--probe-summary-json` runs only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) frame_time_stats: Option<FrameTimeStatsSummary>,
    /// ReBAR guest graphics slab allocator counters (`#1078`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) rebar_allocator: Option<RebarAllocatorSummary>,
    /// D3D12 ReBAR direct-aliasing and `ShadowArena` bypass counters (`#1078`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) rebar_d3d12: Option<RebarD3d12Summary>,
    /// `ShadowArena` slab creation counts and bytes grouped by guest allocation origin (`#1078`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) shadow_slabs_by_origin: Option<ShadowSlabsByOriginSummary>,
    /// VRAM residency breakdown for inline Xbox textures, imported vs allocated buffers, and
    /// descriptor heaps (`#1083`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vram_residency: Option<VramResidencySummary>,
    /// `ShadowArena` range-ownership and pre-submit copy flush telemetry (`#1095`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) shadow_ownership: Option<ShadowOwnershipSummary>,
    /// PSO creation-to-first-bind lead-time and heavy-gate telemetry (`#1099`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) pso_lead_time: Option<super::pso_lead_time::PsoLeadTimeSummary>,
    /// Memory ledger final and peak-private-commit samples (`NYXIA_MEM_LEDGER=1`, `#1155`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) memory_ledger: Option<super::mem_ledger::MemoryLedgerSummary>,
    /// Slow-frame accounting (`NYXIA_SLOW_FRAME_MS`, on by default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) frame_cost: Option<super::frame_cost::FrameCostSummary>,
}

impl BootProbeSummary {
    /// Construct the `ERROR`-status summary used when the probe returns an error to the CLI.
    pub(crate) fn error(
        stage: BootStage,
        timeout_ms: u64,
        elapsed_ms: u64,
        trace_hle_requested: bool,
        d3d12_trace_enabled: bool,
    ) -> Self {
        Self {
            schema_version: BOOT_SUMMARY_SCHEMA_VERSION,
            stage,
            status: BootProbeStatus::Error,
            exit_code: None,
            timeout_ms,
            elapsed_ms,
            entry: None,
            gpu_runtime: GpuRuntimeKind::Unknown,
            faults: BootFaultSummary::default(),
            hle: BootHleSummary {
                trace_requested: trace_hle_requested,
                recent_calls_retained: 0,
            },
            d3d12: BootD3d12Summary {
                trace_enabled: d3d12_trace_enabled,
            },
            frames_presented: 0,
            first_frame_dumped: false,
            first_frame_dimensions: None,
            first_nonblack_frame_dumped: false,
            first_nonblack_frame_dimensions: None,
            first_nonblack_frame_index: None,
            last_frame_dumped: false,
            last_frame_dimensions: None,
            last_frame_index: None,
            frame_at_dumps: Vec::new(),
            gpu_milestones: BootGpuMilestonesSummary::default(),
            host_resources: None,
            fssm_shader_compilation: FssmShaderCompilationSummary::default(),
            upload_flush: UploadFlushSummary::default(),
            resource_memory_profile: ResourceMemoryProfileSummary::default(),
            execute_indirect: ExecuteIndirectSummary::default(),
            same_root_signature_sets: None,
            xbox_cmdlist_ext_slots: Vec::new(),
            direct_mesh_dispatch: None,
            guest_cpu: None,
            console_model: None,
            dstorage: DStorageSummary::default(),
            pipeline_cache: None,
            shader_cache: None,
            vk_pipeline_feedback: None,
            time_to_first_3d: None,
            phase_timers: None,
            rt_timestamps: None,
            bvh_telemetry: None,
            bvh_validation: None,
            bvh_traversal_validate: None,
            frame_time_stats: None,
            rebar_allocator: None,
            rebar_d3d12: None,
            shadow_slabs_by_origin: None,
            vram_residency: None,
            shadow_ownership: None,
            pso_lead_time: None,
            memory_ledger: None,
            frame_cost: None,
        }
    }
}
