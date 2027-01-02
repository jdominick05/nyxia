//! Boot-probe verbosity rendering, structured summary JSON writer, and D3D12 trace env setup.

mod core;
mod dstorage;
mod execute_indirect;
mod frame_cost;
mod frame_times;
mod io;
mod mem_ledger;
mod probe;
mod pso_lead_time;
mod render;
mod resources;
mod telemetry;
mod timeline;

#[cfg(test)]
mod tests;

pub(crate) use self::core::{
    BOOT_SUMMARY_SCHEMA_VERSION, BootD3d12Summary, BootFaultSummary, BootGpuMilestonesSummary,
    BootHleSummary, BootProbeStatus, BootVerbosity, D3D12_TRACE_ENV, GpuRuntimeKind,
};
#[allow(unused_imports)]
pub(crate) use self::dstorage::{
    DStorageBcPackModeSummary, DStorageSummary, XboxExtSlotSummary, dstorage_telemetry_delta,
    xbox_ext_slot_stats_delta, xbox_ext_slot_summaries_from_stats,
};
#[allow(unused_imports)]
pub(crate) use self::execute_indirect::{
    ExecuteIndirectKindSummary, ExecuteIndirectSummary, format_execute_indirect_summary,
};
#[allow(unused_imports)]
pub(crate) use self::frame_cost::{FrameCostReadOnly, FrameCostSummary, SummarySnapshot};
pub(crate) use self::frame_times::{
    FRAME_TIME_WARMUP_INTERVALS, FrameTimeBucketSummary, FrameTimeStatsSummary,
    FrameTimeStatsTracker,
};
pub(crate) use self::io::{ends_with_path_separator, write_bytes_atomic, write_summary_json};
pub(crate) use self::mem_ledger::{MemoryLedgerSample, MemoryLedgerSummary};
#[allow(unused_imports)]
pub(crate) use self::probe::ConsoleModelToken;
pub(crate) use self::probe::{
    BootProbeSummary, ConsoleModelSummary, DirectMeshDispatchSummary, FrameAtDumpSummary,
    GuestCpuSummary, SameRootSignatureSetsSummary,
};
#[allow(unused_imports)]
pub(crate) use self::pso_lead_time::{
    HeavyGateSummary, LeadTimePercentilesSummary, PsoLeadTimeSummary, PsoStageCountsSummary,
    SlowFirstBindSummary,
};
#[allow(unused_imports)]
pub(crate) use self::render::{
    apply_d3d12_trace_env, d3d12_trace_env_assignment, quiet_summary_line,
    render_boot_probe_stdout, verbose_diagnostic_line,
};
pub(crate) use self::resources::{
    BufferResidencySummary, FssmShaderCompilationSummary, HostResourcesSummary,
    InlineTextureResidencySummary, ResourceCounterSummary, ResourceMemoryProfileSummary,
    UploadFlushSummary, VramResidencySummary,
};
#[allow(unused_imports)]
pub(crate) use self::telemetry::{
    BvhTelemetrySummary, BvhTraversalValidateSummary, BvhValidationSummary, PipelineCacheSummary,
    RebarAllocatorSummary, RebarD3d12Summary, RebarModeSummary, RtTimestampPsoSummary,
    RtTimestampsSummary, ShaderCacheSummary, ShadowOriginBucketSummary, ShadowOwnershipSummary,
    ShadowSlabsByOriginSummary, VkPipelineFeedbackSummary, Wave67StderrTelemetry,
    emit_rebar_telemetry_stderr, emit_wave67_telemetry_stderr, emit_xbox_pre_heaps_slot_calls,
    emit_xmem_flags_stderr, format_rebar_d3d12_stderr_line, format_rebar_telemetry_stderr_lines,
    format_wave67_telemetry_stderr_lines, format_xmem_flags_stderr_line,
};
#[allow(unused_imports)]
pub(crate) use self::timeline::{
    D3d12GuestPsoCreateByStageSummary, D3d12PhaseTimersSummary, DStorageDecompressTimersSummary,
    DStoragePhaseTimersSummary, PhaseTimerSummary, PhaseTimersSummary, TimeToFirst3dSummary,
    TimeToFirst3dTracker,
};
