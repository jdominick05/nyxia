//! Boot-probe verbosity rendering, structured summary JSON writer, and D3D12 trace env setup.

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use gantry_host::vkhost::PipelineCacheInitStatus;

use crate::boot_cli::BootStage;
use crate::pipeline_cache::{
    PipelineCacheLoadOutcome, pipeline_cache_init_status_str, pipeline_cache_reject_reason_str,
};

/// Environment variable that enables bounded `nyxia-d3d12` stderr trace lines (presence-only).
pub(crate) const D3D12_TRACE_ENV: &str = "NYXIA_TRACE_D3D12";
/// Schema version emitted in `--probe-summary-json` files.
pub(crate) const BOOT_SUMMARY_SCHEMA_VERSION: u32 = 1;
/// Stable stdout tag for quiet and verbose boot-probe summary lines.
const BOOT_SUMMARY_TAG: &str = "[nyxia-boot]";

/// Presentation mode for `--boot-probe` stdout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BootVerbosity {
    /// Existing full report, byte-for-byte unchanged.
    Normal,
    /// Single machine-parseable `[nyxia-boot]` status line.
    Quiet,
    /// Full report plus one appended `[nyxia-boot] diagnostic ...` footer line.
    Verbose,
}

/// Stable terminal status identifier for boot-probe summaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub(crate) enum BootProbeStatus {
    /// `--stage map` completed after mapping modules and clean shutdown.
    MapOk,
    /// `--stage init` completed and cleanly detached modules.
    InitOk,
    /// `--stage entry` completed with a guest exit code.
    Exited,
    /// `--stage entry` timed out before the guest worker returned an exit code.
    Timeout,
    /// `--stage entry` recovered from an unhandled OS exception on a guest RIP.
    Faulted,
    /// The probe returned an error before reaching a completed terminal state.
    Error,
}

impl BootProbeStatus {
    /// Return the exact status token used in JSON and `[nyxia-boot]` stdout lines.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            BootProbeStatus::MapOk => "MAP_OK",
            BootProbeStatus::InitOk => "INIT_OK",
            BootProbeStatus::Exited => "EXITED",
            BootProbeStatus::Timeout => "TIMEOUT",
            BootProbeStatus::Faulted => "FAULTED",
            BootProbeStatus::Error => "ERROR",
        }
    }
}

/// Privacy-safe classification of the GPU runtime outcome for a boot probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum GpuRuntimeKind {
    /// Vulkan 1.3 runtime was initialized successfully.
    #[serde(rename = "vulkan_1_3")]
    Vulkan13,
    /// Vulkan was unavailable and the probe fell back to CPU-only HLE mode.
    #[serde(rename = "cpu_only_hle")]
    CpuOnlyHle,
    /// `--stage map` skips GPU runtime initialization entirely.
    #[serde(rename = "skipped_map_stage")]
    SkippedMapStage,
    /// GPU runtime outcome is unknown (for example, an error occurred before it was determined).
    #[serde(rename = "unknown")]
    Unknown,
}

impl GpuRuntimeKind {
    /// Return the exact `snake_case` token used in JSON and `[nyxia-boot]` stdout lines.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            GpuRuntimeKind::Vulkan13 => "vulkan_1_3",
            GpuRuntimeKind::CpuOnlyHle => "cpu_only_hle",
            GpuRuntimeKind::SkippedMapStage => "skipped_map_stage",
            GpuRuntimeKind::Unknown => "unknown",
        }
    }
}

/// Fault counters captured from the diagnostic VEH for a boot probe.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct BootFaultSummary {
    /// Host/external fatal guest-context faults claimed/logged by VEH (capped at 4).
    pub(crate) host_fault_logs: u32,
    /// Recognized VEH faults at guest module addresses.
    pub(crate) guest_faults: u32,
    /// Subset of `guest_faults` whose exception code is `EXCEPTION_BREAKPOINT`.
    pub(crate) guest_breakpoints: u32,
}

/// HLE trace summary fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct BootHleSummary {
    /// Whether `--trace-hle` was requested for the probe.
    pub(crate) trace_requested: bool,
    /// Number of entries retained in the bounded process-global HLE ring at probe completion.
    pub(crate) recent_calls_retained: usize,
}

/// D3D12 trace summary fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct BootD3d12Summary {
    /// Effective `NYXIA_TRACE_D3D12` presence after CLI env setup.
    pub(crate) trace_enabled: bool,
}

/// GPU execution milestone counters captured during a boot probe.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct BootGpuMilestonesSummary {
    /// Number of compute pipeline state objects created successfully.
    pub(crate) successful_compute_psos: u64,
    /// Number of graphics pipeline state objects created successfully (including mesh PSOs).
    pub(crate) successful_graphics_psos: u64,
    /// Number of MS-only mesh pipeline state objects created successfully.
    #[serde(default)]
    pub(crate) successful_mesh_psos: u64,
    /// Number of recorded compute dispatches that succeeded on the host command list.
    pub(crate) compute_dispatches: u64,
    /// Number of recorded draw and indexed-draw calls that succeeded on the host command list.
    pub(crate) draw_calls: u64,
    /// Number of non-empty `ExecuteCommandLists` submissions attempted on the host queue.
    pub(crate) command_list_submissions: u64,
    /// Host-accepted `ExecuteCommandLists` submissions (`HostGpu::submit` returned `Ok(())`).
    ///
    /// Not fence-retired GPU executions; deliberately excludes fence signal/wait submits and
    /// staging-readback submits so `completed_gpu_submissions <= command_list_submissions` holds.
    pub(crate) completed_gpu_submissions: u64,
    /// Frames presented via `IDXGISwapChain3::Present`/`Present1` or `CommandQueueState::present_resource`.
    pub(crate) presented_frames: u64,
    /// Number of `DrawInstanced` / `DrawIndexedInstanced` calls entered.
    #[serde(default)]
    pub(crate) draw_calls_attempted: u64,
    /// Number of `DrawInstanced` / `DrawIndexedInstanced` calls rejected or returning a host error.
    #[serde(default)]
    pub(crate) draw_calls_rejected: u64,
    /// Number of `Dispatch` calls entered.
    #[serde(default)]
    pub(crate) compute_dispatches_attempted: u64,
    /// Number of `Dispatch` calls rejected or returning a host error.
    #[serde(default)]
    pub(crate) compute_dispatches_rejected: u64,
    /// Number of `ExecuteIndirect` calls entered.
    #[serde(default)]
    pub(crate) execute_indirect_calls: u64,
    /// Number of `ClearRenderTargetView` calls that succeeded on the host command list.
    #[serde(default)]
    pub(crate) render_target_clears: u64,
    /// Number of command-list `Close` calls that returned `E_INVALIDARG` or `E_FAIL`.
    #[serde(default)]
    pub(crate) cmdlist_close_errors: u64,
    /// Number of command-list `Reset` / `ResetX` calls that returned `E_INVALIDARG` or `E_FAIL`.
    #[serde(default)]
    pub(crate) cmdlist_reset_errors: u64,
    /// Number of Xbox-origin `PipelineKind::Unavailable` fallback PSOs created.
    #[serde(default)]
    pub(crate) unavailable_psos_created: u64,
    /// Number of draw calls (including indirect draws) cleanly skipped under an unavailable PSO.
    #[serde(default)]
    pub(crate) unavailable_pso_draws_skipped: u64,
    /// Number of compute dispatches (including indirect dispatches) cleanly skipped under an unavailable PSO.
    #[serde(default)]
    pub(crate) unavailable_pso_dispatches_skipped: u64,
    /// Number of unrooted-BDA compute dispatches cleanly skipped by the Xbox guard.
    #[serde(default)]
    pub(crate) inline_va_dispatches_skipped: u64,
    /// Number of unrooted-BDA graphics draws cleanly skipped by the Xbox guard.
    #[serde(default)]
    pub(crate) inline_va_draws_skipped: u64,
    /// Number of rooted compute dispatches with unbounded `OpBitcast -> PhysicalStorageBuffer`
    /// cleanly skipped by the Xbox guard.
    #[serde(default)]
    pub(crate) unbounded_psb_bitcast_dispatches_skipped: u64,
    /// Number of rooted graphics draws with unbounded `OpBitcast -> PhysicalStorageBuffer`
    /// cleanly skipped by the Xbox guard.
    #[serde(default)]
    pub(crate) unbounded_psb_bitcast_draws_skipped: u64,
    /// Total `CreatePipelineState` / graphics PSO stream rejections recorded (always-on).
    #[serde(default)]
    pub(crate) pso_stream_rejects: u64,
    /// `CreatePipelineState` rejections for non-empty `AS`/`MS` mesh-stage subobjects (`24`/`25`).
    #[serde(default)]
    pub(crate) pso_stream_rejects_mesh_stage: u64,
    /// `CreatePipelineState` rejections for MS-only mesh streams (e.g. host lacks `mesh_shaders`).
    #[serde(default)]
    pub(crate) pso_stream_rejects_mesh_only: u64,
    /// `CreatePipelineState` rejections for AS+MS or AS-only streams (`E_NOTIMPL`).
    #[serde(default)]
    pub(crate) pso_stream_rejects_amp_mesh: u64,
    /// `CreatePipelineState` rejections for `unsupported_depth_bounds`.
    #[serde(default)]
    pub(crate) pso_stream_rejects_depth_bounds: u64,
    /// `CreatePipelineState` / graphics PSO rejections for `missing_ps`.
    #[serde(default)]
    pub(crate) pso_stream_rejects_missing_ps: u64,
    /// Count of distinct MS bytecode digests seen at `CreatePipelineState` (bounded; count only).
    #[serde(default)]
    pub(crate) mesh_pso_unique_ms_hashes: u64,
    /// Count of distinct AS bytecode digests seen at `CreatePipelineState` (bounded; count only).
    #[serde(default)]
    pub(crate) mesh_pso_unique_as_hashes: u64,
    /// Number of `SetPipelineState` binds targeting a mesh PSO (live or unavailable).
    #[serde(default)]
    pub(crate) mesh_pso_binds: u64,
    /// Number of `ExecuteIndirect(DispatchMesh)` draws recorded.
    #[serde(default)]
    pub(crate) mesh_draws_recorded: u64,
    /// Number of `ExecuteIndirect(DispatchMesh)` draws skipped or rejected.
    #[serde(default)]
    pub(crate) mesh_draws_skipped: u64,
    /// Microseconds spent translating guest shader bytecode to SPIR-V inside `Create*PipelineState` for graphics PSOs (includes shader-cache hits).
    #[serde(default)]
    pub(crate) shader_translate_us_graphics: u64,
    /// Microseconds spent translating guest shader bytecode to SPIR-V inside `Create*PipelineState` for mesh PSOs (includes shader-cache hits).
    #[serde(default)]
    pub(crate) shader_translate_us_mesh: u64,
    /// Microseconds spent translating guest shader bytecode to SPIR-V inside `Create*PipelineState` for compute PSOs (includes shader-cache hits).
    #[serde(default)]
    pub(crate) shader_translate_us_compute: u64,
    /// Microseconds spent inside host Vulkan pipeline creation for graphics PSOs (eager at `Create*` or on demand at first bind).
    #[serde(default)]
    pub(crate) host_pipeline_create_us_graphics: u64,
    /// Microseconds spent inside host Vulkan pipeline creation for mesh PSOs (eager at `Create*` or on demand at first bind).
    #[serde(default)]
    pub(crate) host_pipeline_create_us_mesh: u64,
    /// Microseconds spent inside host Vulkan pipeline creation for compute PSOs (eager at `Create*` or on demand at first bind).
    #[serde(default)]
    pub(crate) host_pipeline_create_us_compute: u64,
    /// Successful guest `Create*PipelineState` calls returning a live graphics PSO (independent of host materialization).
    #[serde(default)]
    pub(crate) pso_created_total_graphics: u64,
    /// Successful guest `Create*PipelineState` calls returning a live mesh PSO (independent of host materialization).
    #[serde(default)]
    pub(crate) pso_created_total_mesh: u64,
    /// Successful guest `Create*PipelineState` calls returning a live compute PSO (independent of host materialization).
    #[serde(default)]
    pub(crate) pso_created_total_compute: u64,
    /// Distinct canonical graphics pipeline templates created (canonical-registry misses).
    #[serde(default)]
    pub(crate) pso_unique_canonical_graphics: u64,
    /// Distinct canonical mesh pipeline templates created (canonical-registry misses).
    #[serde(default)]
    pub(crate) pso_unique_canonical_mesh: u64,
    /// Distinct canonical compute pipeline templates created (canonical-registry misses).
    #[serde(default)]
    pub(crate) pso_unique_canonical_compute: u64,
    /// Host pipeline objects created for graphics PSOs (one per materialized topology variant).
    #[serde(default)]
    pub(crate) pso_materialized_graphics: u64,
    /// Host pipeline objects created for mesh PSOs (one per materialized topology variant).
    #[serde(default)]
    pub(crate) pso_materialized_mesh: u64,
    /// Host pipeline objects created for compute PSOs (one per materialized topology variant).
    #[serde(default)]
    pub(crate) pso_materialized_compute: u64,
    /// Distinct graphics templates/PSOs bound at least once.
    #[serde(default)]
    pub(crate) pso_bound_unique_graphics: u64,
    /// Distinct mesh templates/PSOs bound at least once.
    #[serde(default)]
    pub(crate) pso_bound_unique_mesh: u64,
    /// Distinct compute templates/PSOs bound at least once.
    #[serde(default)]
    pub(crate) pso_bound_unique_compute: u64,
    /// Host pipeline materializations performed on demand at first bind/draw.
    #[serde(default)]
    pub(crate) pso_demand_compile_count: u64,
    /// Total caller-observed demand-compile stall in microseconds.
    #[serde(default)]
    pub(crate) pso_demand_compile_us_total: u64,
    /// Largest caller-observed demand-compile stall in microseconds.
    #[serde(default)]
    pub(crate) pso_demand_compile_us_max: u64,
    /// Log2 microsecond histogram of demand-compile stalls (bucket i is [2^i, 2^(i+1)) us;
    /// the last bucket is unbounded) for computing first-use stall percentiles.
    #[serde(default)]
    pub(crate) pso_demand_compile_hist_buckets: [u64; 24],
    /// Deferred host materialization failures latched as command-list recording errors.
    #[serde(default)]
    pub(crate) pso_deferred_create_errors: u64,
    /// Background prewarm jobs accepted into the bounded queue.
    #[serde(default)]
    pub(crate) pso_prewarm_enqueued: u64,
    /// Background prewarm jobs that led a host pipeline compile.
    #[serde(default)]
    pub(crate) pso_prewarm_completed: u64,
    /// Prewarm requests that found the pipeline already materialized or in flight (coalesced).
    #[serde(default)]
    pub(crate) pso_prewarm_deduped_or_already_ready: u64,
    /// Prewarm requests dropped because the bounded queue was full or shut down.
    #[serde(default)]
    pub(crate) pso_prewarm_dropped: u64,
    /// Prewarm jobs whose host compile failed.
    #[serde(default)]
    pub(crate) pso_prewarm_failed: u64,
    /// Persistent usage-journal entries loaded at device attach (count only).
    #[serde(default)]
    pub(crate) usage_journal_loaded: u64,
    /// Newly created canonical templates the usage journal had a record for.
    #[serde(default)]
    pub(crate) usage_journal_matched_on_create: u64,
    /// Journal-driven prewarm jobs accepted into the bounded queue.
    #[serde(default)]
    pub(crate) usage_journal_prewarm_enqueued: u64,
    /// Journal-prewarmed pipelines already compiled when first bound.
    #[serde(default)]
    pub(crate) usage_journal_prewarmed_before_bind: u64,
    /// Journal-prewarmed pipelines compiled but not (yet) bound (live gauge).
    #[serde(default)]
    pub(crate) usage_journal_prewarmed_unused: u64,
    /// Demand compiles of pipelines the loaded (non-empty) journal did not predict.
    #[serde(default)]
    pub(crate) usage_journal_unexpected_demand_compiles: u64,
}

/// Live, peak, and cumulative lifecycle counters for a single host resource kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ResourceCounterSummary {
    /// Currently live handles tracked by `SessionHostGpu`.
    pub(crate) live: u64,
    /// High-water mark of simultaneously live handles.
    pub(crate) peak: u64,
    /// Cumulative successful creations tracked.
    pub(crate) created: u64,
    /// Cumulative destructions of tracked live handles.
    pub(crate) destroyed: u64,
}

/// Host GPU resource telemetry snapshot captured from `SessionHostGpu`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct HostResourcesSummary {
    /// Tracked command lists.
    pub(crate) command_lists: ResourceCounterSummary,
    /// Tracked buffers (committed, imported, reserved, and placed).
    pub(crate) buffers: ResourceCounterSummary,
    /// Tracked textures (committed, reserved, and placed).
    pub(crate) textures: ResourceCounterSummary,
    /// Tracked texture views.
    pub(crate) texture_views: ResourceCounterSummary,
    /// Tracked graphics and mesh pipelines.
    pub(crate) graphics_pipelines: ResourceCounterSummary,
    /// Tracked compute pipelines.
    pub(crate) compute_pipelines: ResourceCounterSummary,
    /// Tracked explicit memory heaps.
    pub(crate) heaps: ResourceCounterSummary,
    /// Tracked descriptor heaps.
    pub(crate) descriptor_heaps: ResourceCounterSummary,
    /// Tracked fences.
    pub(crate) fences: ResourceCounterSummary,
    /// Tracked root signatures.
    pub(crate) root_signatures: ResourceCounterSummary,
    /// Live dedicated/virtual buffer bytes (excluding placed buffers).
    pub(crate) live_buffer_bytes: u64,
    /// Peak dedicated/virtual buffer bytes (excluding placed buffers).
    pub(crate) peak_buffer_bytes: u64,
    /// Live estimated mip-chain texture bytes (excluding placed textures).
    pub(crate) live_texture_estimated_bytes: u64,
    /// Peak estimated mip-chain texture bytes (excluding placed textures).
    pub(crate) peak_texture_estimated_bytes: u64,
    /// Live explicit memory heap bytes.
    pub(crate) live_heap_bytes: u64,
    /// Peak explicit memory heap bytes.
    pub(crate) peak_heap_bytes: u64,
}

/// `NOBC+FSSM` shader emission counts by strict vs fallback policy during a boot probe.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct FssmShaderCompilationSummary {
    /// Successful emissions under default `Strict` + `BvhMode::Refuse`.
    pub(crate) strict_ok: u64,
    /// Successful emissions that required `HelperLanePolicy::Approximate`.
    pub(crate) approx_fallback_ok: u64,
    /// Successful emissions that required `BvhMode::StubMiss`.
    pub(crate) bvh_stub_fallback_ok: u64,
    /// Successful emissions that required both `Approximate` and `BvhMode::StubMiss`.
    pub(crate) approx_and_bvh_stub_ok: u64,
}

const _: () = assert!(nyxia_d3d12::trace::UPLOAD_FLUSH_LATENCY_BUCKET_COUNT == 6);

/// Mapped upload buffer flush telemetry counters captured during a boot probe.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct UploadFlushSummary {
    /// Total upload flush calls (`submit_flush_calls + unmap_flush_calls`).
    pub(crate) upload_flush_calls: u64,
    /// Upload flush batch calls triggered by `ExecuteCommandLists`.
    pub(crate) submit_flush_calls: u64,
    /// Upload flush calls triggered by `ID3D12Resource::Unmap`.
    pub(crate) unmap_flush_calls: u64,
    /// Total individual buffer host writes performed.
    pub(crate) upload_flush_buffers: u64,
    /// Total bytes written to host upload buffers (`shadow_bytes + guest_va_sync_bytes`).
    pub(crate) upload_flush_bytes: u64,
    /// Bytes flushed from shadow-buffered `Upload` resources.
    pub(crate) shadow_bytes: u64,
    /// Bytes flushed from `GuestVaSync` UMA upload resources.
    pub(crate) guest_va_sync_bytes: u64,
    /// Cumulative wall microseconds spent flushing upload buffers.
    pub(crate) upload_flush_us: u64,
    /// Peak bytes flushed in a single `ExecuteCommandLists` submission.
    pub(crate) max_submission_flush_bytes: u64,
    /// Peak buffers flushed in a single `ExecuteCommandLists` submission.
    pub(crate) max_submission_flush_buffers: u64,
    /// Peak wall microseconds spent flushing in a single `ExecuteCommandLists` submission.
    pub(crate) max_submission_flush_us: u64,
    /// Upload buffers skipped because zero dirty bytes were pending.
    pub(crate) upload_flush_skipped_clean: u64,
    /// Cumulative wall microseconds spent in `ExecuteCommandLists` submit-batch upload flushes.
    #[serde(default)]
    pub(crate) submit_flush_us: u64,
    /// Cumulative wall microseconds spent in `ID3D12Resource::Unmap` upload flushes.
    #[serde(default)]
    pub(crate) unmap_flush_us: u64,
    /// Flush call counts bucketed by duration (`<100us`, `100us..1ms`, `1ms..10ms`,
    /// `10ms..100ms`, `100ms..500ms`, `>=500ms`).
    #[serde(default)]
    pub(crate) latency_buckets: [u64; 6],
    /// Longest single flush duration observed (microseconds) exceeding baseline (`0` otherwise).
    #[serde(default)]
    pub(crate) worst_flush_us: u64,
    /// Total bytes flushed during the worst-duration flush event (`0` if baseline not exceeded).
    #[serde(default)]
    pub(crate) worst_flush_bytes: u64,
    /// Number of buffers flushed during the worst-duration flush event (`0` if baseline not exceeded).
    #[serde(default)]
    pub(crate) worst_flush_buffers: u64,
    /// Largest single buffer flushed during the worst-duration flush event (`0` if baseline not exceeded).
    #[serde(default)]
    pub(crate) worst_single_buffer_bytes: u64,
}

/// Guest resource lifecycle, live/peak residency, and CPU shadow duplication profile.
///
/// Distinct from `HostResourcesSummary` (`SessionHostResourceStats`): do not sum byte totals
/// across the two structures. Peak fields report `0` when the session did not exceed baseline.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ResourceMemoryProfileSummary {
    /// Cumulative guest buffer resources created.
    pub(crate) buffers_created: u64,
    /// Cumulative guest buffer resources destroyed.
    pub(crate) buffers_destroyed: u64,
    /// Current live logical buffer bytes (aliased views contribute `0`).
    pub(crate) buffers_live_bytes: u64,
    /// Peak observed live logical buffer bytes exceeding baseline (`0` otherwise).
    pub(crate) buffers_peak_bytes: u64,
    /// Current live host-side CPU shadow/snapshot bytes allocated for buffers.
    pub(crate) buffer_cpu_shadow_bytes: u64,
    /// Peak observed host-side CPU shadow/snapshot bytes for buffers exceeding baseline.
    pub(crate) buffer_cpu_shadow_peak_bytes: u64,
    /// Cumulative guest texture resources created.
    pub(crate) textures_created: u64,
    /// Cumulative guest texture resources destroyed.
    pub(crate) textures_destroyed: u64,
    /// Current live estimated mip-chain bytes across guest textures.
    pub(crate) textures_live_bytes: u64,
    /// Peak observed live estimated mip-chain bytes across guest textures exceeding baseline.
    pub(crate) textures_peak_bytes: u64,
    /// Current live host-side CPU shadow/snapshot bytes allocated for textures.
    pub(crate) texture_cpu_shadow_bytes: u64,
    /// Peak observed host-side CPU shadow/snapshot bytes for textures exceeding baseline.
    pub(crate) texture_cpu_shadow_peak_bytes: u64,
    /// Cumulative reserved (`CreateReservedResource*`) guest resources created.
    pub(crate) reserved_created: u64,
    /// Cumulative reserved guest resources destroyed.
    pub(crate) reserved_destroyed: u64,
}

impl ResourceMemoryProfileSummary {
    /// Construct a summary from a `ResourceMemoryProfileSnapshot` (or delta snapshot).
    pub(crate) fn from_snapshot(
        snapshot: nyxia_d3d12::trace::ResourceMemoryProfileSnapshot,
    ) -> Self {
        Self {
            buffers_created: snapshot.buffers_created,
            buffers_destroyed: snapshot.buffers_destroyed,
            buffers_live_bytes: snapshot.buffers_live_bytes,
            buffers_peak_bytes: snapshot.buffers_peak_bytes,
            buffer_cpu_shadow_bytes: snapshot.buffer_cpu_shadow_bytes,
            buffer_cpu_shadow_peak_bytes: snapshot.buffer_cpu_shadow_peak_bytes,
            textures_created: snapshot.textures_created,
            textures_destroyed: snapshot.textures_destroyed,
            textures_live_bytes: snapshot.textures_live_bytes,
            textures_peak_bytes: snapshot.textures_peak_bytes,
            texture_cpu_shadow_bytes: snapshot.texture_cpu_shadow_bytes,
            texture_cpu_shadow_peak_bytes: snapshot.texture_cpu_shadow_peak_bytes,
            reserved_created: snapshot.reserved_created,
            reserved_destroyed: snapshot.reserved_destroyed,
        }
    }
}

/// Recorded vs rejected/skipped counts for one `ExecuteIndirect` action kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ExecuteIndirectKindSummary {
    /// Number of `ExecuteIndirect` calls successfully recorded for this kind.
    pub(crate) recorded: u64,
    /// Number of `ExecuteIndirect` calls rejected or skipped as unsupported for this kind.
    pub(crate) rejected: u64,
}

impl ExecuteIndirectKindSummary {
    fn from_counts(counts: nyxia_d3d12::trace::ExecuteIndirectKindCounts) -> Self {
        Self {
            recorded: counts.recorded,
            rejected: counts.rejected,
        }
    }
}

/// Per-action-kind `ExecuteIndirect` telemetry counters captured during a boot probe.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ExecuteIndirectSummary {
    /// `Draw` indirect counts.
    pub(crate) draw: ExecuteIndirectKindSummary,
    /// `DrawIndexed` indirect counts.
    pub(crate) draw_indexed: ExecuteIndirectKindSummary,
    /// `Dispatch` indirect counts.
    pub(crate) dispatch: ExecuteIndirectKindSummary,
    /// `DispatchMesh` indirect counts.
    pub(crate) dispatch_mesh: ExecuteIndirectKindSummary,
    /// `DispatchRays` indirect counts.
    pub(crate) dispatch_rays: ExecuteIndirectKindSummary,
    /// Console extended indirect action counts.
    pub(crate) xbox_ext: ExecuteIndirectKindSummary,
    /// Calls rejected before an action kind could be decoded.
    pub(crate) unknown: ExecuteIndirectKindSummary,
}

impl ExecuteIndirectSummary {
    /// Construct a summary from an `ExecuteIndirectTelemetrySnapshot` (or delta snapshot).
    pub(crate) fn from_snapshot(
        snapshot: nyxia_d3d12::trace::ExecuteIndirectTelemetrySnapshot,
    ) -> Self {
        Self {
            draw: ExecuteIndirectKindSummary::from_counts(snapshot.draw),
            draw_indexed: ExecuteIndirectKindSummary::from_counts(snapshot.draw_indexed),
            dispatch: ExecuteIndirectKindSummary::from_counts(snapshot.dispatch),
            dispatch_mesh: ExecuteIndirectKindSummary::from_counts(snapshot.dispatch_mesh),
            dispatch_rays: ExecuteIndirectKindSummary::from_counts(snapshot.dispatch_rays),
            xbox_ext: ExecuteIndirectKindSummary::from_counts(snapshot.xbox_ext),
            unknown: ExecuteIndirectKindSummary::from_counts(snapshot.unknown),
        }
    }
}

/// Privacy-safe summary of one invoked Xbox command-list discovery slot (`60..=255`).
///
/// Intentionally contains ONLY `slot` and `calls` — never raw `first_caller` or `first_args`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct XboxExtSlotSummary {
    /// Vtable slot index in `60..=255`.
    pub(crate) slot: u32,
    /// Number of discovery stub invocations recorded for this slot during the probe.
    pub(crate) calls: u64,
}

/// Per-mode DirectStorage BCPack telemetry counters for one non-zero `BcpackMode` (`1..=15`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DStorageBcPackModeSummary {
    /// 4-bit Xbox DirectStorage `BcpackMode` (`1..=15`; mode `0` is never emitted).
    pub(crate) mode: u8,
    /// Number of Xbox requests enqueued with this BCPack mode.
    pub(crate) requests: u64,
    /// Total destination bytes requested with this BCPack mode.
    pub(crate) dst_bytes: u64,
    /// Number of physical-page-destination Xbox requests with this BCPack mode.
    pub(crate) dst_phys_requests: u64,
}

/// Privacy-safe summary of DirectStorage completion-mechanism and BCPack telemetry.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DStorageSummary {
    /// Total `EnqueueStatus` operations accepted into queues.
    pub(crate) status_enqueued: u64,
    /// Total status array completions recorded with a success `HRESULT` (`>= 0`).
    pub(crate) status_completed_ok: u64,
    /// Total status array completions recorded with a failure `HRESULT` (`< 0`) or invalid slot.
    pub(crate) status_completed_err: u64,
    /// Total `EnqueueSetEvent` operations accepted into queues.
    pub(crate) event_enqueued: u64,
    /// Total queued event notifications successfully signaled during `Submit`.
    pub(crate) event_signaled: u64,
    /// Total queued event notifications that failed during `Submit`.
    pub(crate) event_failed: u64,
    /// Total `EnqueueSignal` operations accepted into queues.
    pub(crate) signal_enqueued: u64,
    /// Total queued `ID3D12Fence::Signal` invocations that returned a success `HRESULT` (`>= 0`).
    pub(crate) signal_signaled: u64,
    /// Total queued `ID3D12Fence::Signal` invocations that failed.
    pub(crate) signal_failed: u64,
    /// Count of distinct BCPack destination pages observed across all non-zero BCPack modes.
    pub(crate) bcpack_distinct_destinations: u64,
    /// Whether distinct BCPack destination tracking reached saturation.
    pub(crate) bcpack_distinct_destinations_saturated: bool,
    /// Non-zero per-mode BCPack counters (`mode >= 1` only, sorted ascending by `mode`).
    #[serde(default)]
    pub(crate) bcpack_modes: Vec<DStorageBcPackModeSummary>,
}

impl DStorageSummary {
    /// Construct a privacy-safe DirectStorage summary from a snapshot (or delta snapshot).
    ///
    /// Omits mode `0` (no BCPack) and any mode with zero requests.
    pub(crate) fn from_snapshot(snap: &nyxia_hle::dstorage::DStorageTelemetrySnapshot) -> Self {
        let mut bcpack_modes = Vec::new();
        for mode in 1..nyxia_hle::dstorage::DSTORAGE_BCPACK_MODE_COUNT {
            let requests = snap.bcpack_requests[mode];
            if requests == 0 {
                continue;
            }
            bcpack_modes.push(DStorageBcPackModeSummary {
                mode: mode as u8,
                requests,
                dst_bytes: snap.bcpack_dst_bytes[mode],
                dst_phys_requests: snap.bcpack_dst_phys_requests[mode],
            });
        }
        Self {
            status_enqueued: snap.status_enqueued,
            status_completed_ok: snap.status_completed_ok,
            status_completed_err: snap.status_completed_err,
            event_enqueued: snap.event_enqueued,
            event_signaled: snap.event_signaled,
            event_failed: snap.event_failed,
            signal_enqueued: snap.signal_enqueued,
            signal_signaled: snap.signal_signaled,
            signal_failed: snap.signal_failed,
            bcpack_distinct_destinations: snap.bcpack_distinct_dst_count,
            bcpack_distinct_destinations_saturated: snap.distinct_dst_saturated,
            bcpack_modes,
        }
    }
}

/// Compute component-wise saturating delta between two `DStorageTelemetrySnapshot` values.
///
/// Mode `0` is always zeroed. `distinct_dst_saturated` is preserved when `after` is saturated
/// and either `before` was not saturated or this delta observed at least one BCPack request.
pub(crate) fn dstorage_telemetry_delta(
    after: &nyxia_hle::dstorage::DStorageTelemetrySnapshot,
    before: &nyxia_hle::dstorage::DStorageTelemetrySnapshot,
) -> nyxia_hle::dstorage::DStorageTelemetrySnapshot {
    let mut bcpack_requests = [0u64; nyxia_hle::dstorage::DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_dst_bytes = [0u64; nyxia_hle::dstorage::DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_dst_phys_requests = [0u64; nyxia_hle::dstorage::DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_completed = [0u64; nyxia_hle::dstorage::DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_failed = [0u64; nyxia_hle::dstorage::DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_missing_tables = [0u64; nyxia_hle::dstorage::DSTORAGE_BCPACK_MODE_COUNT];
    let mut any_delta_bcpack = false;
    for mode in 1..nyxia_hle::dstorage::DSTORAGE_BCPACK_MODE_COUNT {
        bcpack_requests[mode] =
            after.bcpack_requests[mode].saturating_sub(before.bcpack_requests[mode]);
        bcpack_dst_bytes[mode] =
            after.bcpack_dst_bytes[mode].saturating_sub(before.bcpack_dst_bytes[mode]);
        bcpack_dst_phys_requests[mode] = after.bcpack_dst_phys_requests[mode]
            .saturating_sub(before.bcpack_dst_phys_requests[mode]);
        bcpack_completed[mode] =
            after.bcpack_completed[mode].saturating_sub(before.bcpack_completed[mode]);
        bcpack_failed[mode] = after.bcpack_failed[mode].saturating_sub(before.bcpack_failed[mode]);
        bcpack_missing_tables[mode] =
            after.bcpack_missing_tables[mode].saturating_sub(before.bcpack_missing_tables[mode]);
        if bcpack_requests[mode] > 0
            || bcpack_dst_bytes[mode] > 0
            || bcpack_dst_phys_requests[mode] > 0
            || bcpack_completed[mode] > 0
            || bcpack_failed[mode] > 0
            || bcpack_missing_tables[mode] > 0
        {
            any_delta_bcpack = true;
        }
    }
    nyxia_hle::dstorage::DStorageTelemetrySnapshot {
        status_enqueued: after.status_enqueued.saturating_sub(before.status_enqueued),
        status_completed_ok: after
            .status_completed_ok
            .saturating_sub(before.status_completed_ok),
        status_completed_err: after
            .status_completed_err
            .saturating_sub(before.status_completed_err),
        event_enqueued: after.event_enqueued.saturating_sub(before.event_enqueued),
        event_signaled: after.event_signaled.saturating_sub(before.event_signaled),
        event_failed: after.event_failed.saturating_sub(before.event_failed),
        signal_enqueued: after.signal_enqueued.saturating_sub(before.signal_enqueued),
        signal_signaled: after.signal_signaled.saturating_sub(before.signal_signaled),
        signal_failed: after.signal_failed.saturating_sub(before.signal_failed),
        bcpack_requests,
        bcpack_dst_bytes,
        bcpack_dst_phys_requests,
        bcpack_completed,
        bcpack_failed,
        bcpack_missing_tables,
        bcpack_distinct_dst_count: after
            .bcpack_distinct_dst_count
            .saturating_sub(before.bcpack_distinct_dst_count),
        distinct_dst_saturated: after.distinct_dst_saturated
            && (!before.distinct_dst_saturated || any_delta_bcpack),
    }
}

/// Compute per-slot saturating call-count delta against `before`, keeping only slots with
/// `calls > 0` sorted descending by `calls` then ascending by `slot`.
///
/// Retains raw `first_caller` and `first_args` from `after` strictly for local `stderr`
/// diagnostics; callers persisting JSON must pass the result through
/// [`xbox_ext_slot_summaries_from_stats`].
pub(crate) fn xbox_ext_slot_stats_delta(
    after: &[nyxia_d3d12::cmdlist::XboxExtSlotStat],
    before: &[nyxia_d3d12::cmdlist::XboxExtSlotStat],
) -> Vec<nyxia_d3d12::cmdlist::XboxExtSlotStat> {
    let before_counts: HashMap<u32, u64> = before.iter().map(|s| (s.slot, s.calls)).collect();
    let mut delta = Vec::new();
    for stat in after {
        let base = before_counts.get(&stat.slot).copied().unwrap_or(0);
        let calls = stat.calls.saturating_sub(base);
        if calls == 0 {
            continue;
        }
        delta.push(nyxia_d3d12::cmdlist::XboxExtSlotStat {
            slot: stat.slot,
            calls,
            first_caller: stat.first_caller,
            first_args: stat.first_args,
        });
    }
    delta.sort_unstable_by(|a, b| b.calls.cmp(&a.calls).then_with(|| a.slot.cmp(&b.slot)));
    delta
}

/// Sanitize raw `XboxExtSlotStat` entries into privacy-safe [`XboxExtSlotSummary`] records
/// (`slot` + `calls` only, omitting zero-call entries, sorted descending by `calls` then
/// ascending by `slot`).
pub(crate) fn xbox_ext_slot_summaries_from_stats(
    stats: &[nyxia_d3d12::cmdlist::XboxExtSlotStat],
) -> Vec<XboxExtSlotSummary> {
    let mut out: Vec<XboxExtSlotSummary> = stats
        .iter()
        .filter(|s| s.calls > 0)
        .map(|s| XboxExtSlotSummary {
            slot: s.slot,
            calls: s.calls,
        })
        .collect();
    out.sort_unstable_by(|a, b| b.calls.cmp(&a.calls).then_with(|| a.slot.cmp(&b.slot)));
    out
}

/// Format a concise single-line `stderr` summary for `ExecuteIndirect` telemetry when at least
/// one recorded or rejected call occurred; returns `None` when all counters are zero.
pub(crate) fn format_execute_indirect_summary(
    snap: &nyxia_d3d12::trace::ExecuteIndirectTelemetrySnapshot,
) -> Option<String> {
    use nyxia_d3d12::trace::ExecuteIndirectActionKind;

    let kinds = [
        (ExecuteIndirectActionKind::Draw, snap.draw),
        (ExecuteIndirectActionKind::DrawIndexed, snap.draw_indexed),
        (ExecuteIndirectActionKind::Dispatch, snap.dispatch),
        (ExecuteIndirectActionKind::DispatchMesh, snap.dispatch_mesh),
        (ExecuteIndirectActionKind::DispatchRays, snap.dispatch_rays),
        (ExecuteIndirectActionKind::XboxExt, snap.xbox_ext),
        (ExecuteIndirectActionKind::Unknown, snap.unknown),
    ];
    let total_recorded = kinds
        .iter()
        .fold(0u64, |acc, (_, counts)| acc.saturating_add(counts.recorded));
    let total_rejected = kinds
        .iter()
        .fold(0u64, |acc, (_, counts)| acc.saturating_add(counts.rejected));
    if total_recorded == 0 && total_rejected == 0 {
        return None;
    }
    let mut out = format!(
        "[nyxia-d3d12] execute_indirect_summary: total(recorded={total_recorded}, rejected={total_rejected})"
    );
    for (kind, counts) in kinds {
        if counts.recorded > 0 || counts.rejected > 0 {
            let _ = write!(
                out,
                " {}={}/{}",
                kind.as_str(),
                counts.recorded,
                counts.rejected
            );
        }
    }
    Some(out)
}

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

/// Deterministic, privacy-safe summary written by `--probe-summary-json <PATH>` (schema v1).
///
/// Field declaration order is the JSON serialization order. The summary intentionally contains
/// only fixed enum tokens, requested numeric inputs, the VFS-internal entry path, counters, and
/// elapsed time; no host paths, error strings, adapter names, addresses, handles, or raw logs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
    /// Sanitized (`slot` + `calls` only) Xbox command-list discovery slot counts observed during
    /// the probe, sorted descending by `calls` then ascending by `slot`.
    #[serde(default)]
    pub(crate) xbox_cmdlist_ext_slots: Vec<XboxExtSlotSummary>,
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
            xbox_cmdlist_ext_slots: Vec::new(),
            dstorage: DStorageSummary::default(),
            pipeline_cache: None,
            shader_cache: None,
            vk_pipeline_feedback: None,
        }
    }
}

/// Compute the environment assignment needed for `--trace-d3d12` without touching the process env.
pub(crate) fn d3d12_trace_env_assignment(
    trace_d3d12: bool,
) -> Option<(&'static str, &'static str)> {
    trace_d3d12.then_some((D3D12_TRACE_ENV, "1"))
}

/// Apply `--trace-d3d12` to the process environment and return effective trace presence.
///
/// Must be called once from `main` after CLI validation and before any runtime initialization or
/// worker thread spawn. When `trace_d3d12` is true and `NYXIA_TRACE_D3D12` is absent, sets the
/// variable to `"1"`. Returns whether `NYXIA_TRACE_D3D12` is present afterward (presence-only,
/// matching `nyxia-d3d12` semantics).
pub(crate) fn apply_d3d12_trace_env(trace_d3d12: bool) -> bool {
    if let Some((key, value)) = d3d12_trace_env_assignment(trace_d3d12)
        && std::env::var_os(key).is_none()
    {
        // SAFETY: This function is called exactly once from `main` immediately after CLI
        // validation and before any runtime initialization or worker thread spawn, so the
        // process is single-threaded here and no concurrent env access exists.
        unsafe { std::env::set_var(key, value) };
    }
    std::env::var_os(D3D12_TRACE_ENV).is_some()
}

fn exit_code_suffix(summary: &BootProbeSummary) -> String {
    match summary.exit_code {
        Some(code) => format!(" exit_code={code}"),
        None => String::new(),
    }
}

/// Render the one-line quiet stdout summary.
pub(crate) fn quiet_summary_line(summary: &BootProbeSummary) -> String {
    format!(
        "{BOOT_SUMMARY_TAG} stage={} status={}{} timeout_ms={} elapsed_ms={}\n",
        summary.stage.as_str(),
        summary.status.as_str(),
        exit_code_suffix(summary),
        summary.timeout_ms,
        summary.elapsed_ms
    )
}

/// Render the verbose diagnostic footer line.
pub(crate) fn verbose_diagnostic_line(summary: &BootProbeSummary) -> String {
    let dims_suffix = match summary.first_frame_dimensions {
        Some([w, h]) => format!(" first_frame_dims={w}x{h}"),
        None => String::new(),
    };
    let nonblack_suffix = if summary.first_nonblack_frame_dumped {
        let mut s = " first_nonblack_frame_dumped=true".to_string();
        if let Some([w, h]) = summary.first_nonblack_frame_dimensions {
            s.push_str(&format!(" first_nonblack_frame_dims={w}x{h}"));
        }
        if let Some(idx) = summary.first_nonblack_frame_index {
            s.push_str(&format!(" first_nonblack_frame_index={idx}"));
        }
        s
    } else {
        String::new()
    };
    let last_suffix = if summary.last_frame_dumped {
        let mut s = " last_frame_dumped=true".to_string();
        if let Some([w, h]) = summary.last_frame_dimensions {
            s.push_str(&format!(" last_frame_dims={w}x{h}"));
        }
        if let Some(idx) = summary.last_frame_index {
            s.push_str(&format!(" last_frame_index={idx}"));
        }
        s
    } else {
        String::new()
    };
    let frame_at_suffix = if !summary.frame_at_dumps.is_empty() {
        let dumped = summary.frame_at_dumps.iter().filter(|e| e.dumped).count();
        format!(" frame_at_dumped={dumped}/{}", summary.frame_at_dumps.len())
    } else {
        String::new()
    };
    format!(
        "{BOOT_SUMMARY_TAG} diagnostic stage={} status={}{} timeout_ms={} elapsed_ms={} gpu_runtime={} host_fault_logs={} guest_faults={} guest_breakpoints={} d3d12_trace_enabled={} hle_trace_requested={} hle_recent_calls_retained={} frames_presented={} first_frame_dumped={}{dims_suffix}{nonblack_suffix}{last_suffix}{frame_at_suffix}\n",
        summary.stage.as_str(),
        summary.status.as_str(),
        exit_code_suffix(summary),
        summary.timeout_ms,
        summary.elapsed_ms,
        summary.gpu_runtime.as_str(),
        summary.faults.host_fault_logs,
        summary.faults.guest_faults,
        summary.faults.guest_breakpoints,
        summary.d3d12.trace_enabled,
        summary.hle.trace_requested,
        summary.hle.recent_calls_retained,
        summary.frames_presented,
        summary.first_frame_dumped
    )
}

/// Render `--boot-probe` stdout according to the selected verbosity.
pub(crate) fn render_boot_probe_stdout(
    report: &str,
    summary: &BootProbeSummary,
    verbosity: BootVerbosity,
) -> String {
    match verbosity {
        BootVerbosity::Normal => report.to_string(),
        BootVerbosity::Quiet => quiet_summary_line(summary),
        BootVerbosity::Verbose => {
            let mut out = String::with_capacity(report.len() + 256);
            out.push_str(report);
            if !report.is_empty() && !report.ends_with('\n') {
                out.push('\n');
            }
            out.push_str(&verbose_diagnostic_line(summary));
            out
        }
    }
}

fn render_boot_summary_json(summary: &BootProbeSummary) -> Result<String> {
    let mut json = serde_json::to_string_pretty(summary)?;
    json.push('\n');
    Ok(json)
}

/// Maximum number of same-directory temp sibling names tried before giving up on collisions.
const MAX_TEMP_ATTEMPTS: u32 = 32;

/// Return `true` when `path` ends with a literal `/` or `\` separator byte.
///
/// Rust's `Path::file_name()` strips trailing separators, so callers validating output file paths
/// should also reject trailing separators explicitly.
pub(crate) fn ends_with_path_separator(path: &Path) -> bool {
    path.as_os_str()
        .as_encoded_bytes()
        .last()
        .is_some_and(|&byte| byte == b'/' || byte == b'\\')
}

fn temp_sibling_path(path: &Path, file_name: &OsStr, attempt: u32) -> PathBuf {
    let mut tmp_name = OsString::from(".");
    tmp_name.push(file_name);
    if attempt == 0 {
        tmp_name.push(format!(".tmp-{}", std::process::id()));
    } else {
        tmp_name.push(format!(".tmp-{}-{}", std::process::id(), attempt));
    }
    path.with_file_name(tmp_name)
}

/// Exclusively create a fresh temp sibling without following or overwriting existing files/symlinks.
fn open_unique_temp(
    path: &Path,
    file_name: &OsStr,
    flag_name: &str,
) -> Result<(fs::File, PathBuf)> {
    for attempt in 0..MAX_TEMP_ATTEMPTS {
        let tmp_path = temp_sibling_path(path, file_name, attempt);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((file, tmp_path)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("create {flag_name} temp file '{}'", tmp_path.display())
                });
            }
        }
    }
    bail!(
        "could not create a unique {flag_name} temp file next to '{}' after {MAX_TEMP_ATTEMPTS} attempts",
        path.display()
    )
}

/// Atomically write `bytes` to `path` via a same-directory temp sibling and rename.
///
/// Validates that `path` names a file (not empty, no trailing separator, non-empty `file_name`,
/// and not an existing directory), creates missing non-empty parent directories, exclusively
/// creates a unique temp sibling (`create_new`), optionally calls `sync_all`, verifies the temp
/// file length matches `bytes.len()` before renaming, and removes the temp file best-effort on
/// any failure.
pub(crate) fn write_bytes_atomic(
    path: &Path,
    bytes: &[u8],
    flag_name: &str,
    sync_before_rename: bool,
) -> Result<()> {
    if path.as_os_str().is_empty() || ends_with_path_separator(path) {
        bail!("{flag_name} path must name a file");
    }
    let Some(file_name) = path.file_name().filter(|name| !name.is_empty()) else {
        bail!("{flag_name} path must name a file");
    };
    if matches!(fs::metadata(path), Ok(meta) if meta.is_dir()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::IsADirectory,
            "destination path is a directory",
        ))
        .with_context(|| format!("{flag_name} path '{}' is a directory", path.display()));
    }
    let parent = path.parent();
    if let Some(parent) = parent
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "create parent directory for {flag_name} '{}'",
                path.display()
            )
        })?;
    }
    let (mut tmp_file, tmp_path) = open_unique_temp(path, file_name, flag_name)?;
    if let Err(err) = tmp_file.write_all(bytes) {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err(err)
            .with_context(|| format!("write {flag_name} temp file '{}'", tmp_path.display()));
    }
    if sync_before_rename && let Err(err) = tmp_file.sync_all() {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err(err)
            .with_context(|| format!("sync {flag_name} temp file '{}'", tmp_path.display()));
    }
    let expected_len = bytes.len() as u64;
    let actual_len = match tmp_file.metadata() {
        Ok(meta) => meta.len(),
        Err(err) => {
            drop(tmp_file);
            let _ = fs::remove_file(&tmp_path);
            return Err(err)
                .with_context(|| format!("stat {flag_name} temp file '{}'", tmp_path.display()));
        }
    };
    if actual_len != expected_len {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err(std::io::Error::new(
            std::io::ErrorKind::WriteZero,
            format!("size mismatch (expected {expected_len}, got {actual_len})"),
        ))
        .with_context(|| format!("verify {flag_name} temp file '{}'", tmp_path.display()));
    }
    drop(tmp_file);
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err).with_context(|| {
            format!(
                "rename {flag_name} temp file '{}' to '{}'",
                tmp_path.display(),
                path.display()
            )
        });
    }
    Ok(())
}

/// Atomically write the summary JSON to `path` (creating non-empty parent directories).
///
/// Serializes pretty JSON with a trailing newline, exclusively creates a same-directory temp
/// sibling (`create_new`, bounded collision suffixes) and renames it into place; on any failure
/// the temp file is removed best-effort.
pub(crate) fn write_summary_json(path: &Path, summary: &BootProbeSummary) -> Result<()> {
    let json = render_boot_summary_json(summary)?;
    write_bytes_atomic(path, json.as_bytes(), "--probe-summary-json", false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_summary(
        stage: BootStage,
        status: BootProbeStatus,
        exit_code: Option<i32>,
        entry: Option<&str>,
    ) -> BootProbeSummary {
        BootProbeSummary {
            schema_version: BOOT_SUMMARY_SCHEMA_VERSION,
            stage,
            status,
            exit_code,
            timeout_ms: 5000,
            elapsed_ms: 17,
            entry: entry.map(str::to_string),
            gpu_runtime: GpuRuntimeKind::CpuOnlyHle,
            faults: BootFaultSummary {
                host_fault_logs: 1,
                guest_faults: 2,
                guest_breakpoints: 3,
            },
            hle: BootHleSummary {
                trace_requested: true,
                recent_calls_retained: 5,
            },
            d3d12: BootD3d12Summary {
                trace_enabled: true,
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
            xbox_cmdlist_ext_slots: Vec::new(),
            dstorage: DStorageSummary::default(),
            pipeline_cache: None,
            shader_cache: None,
            vk_pipeline_feedback: None,
        }
    }

    fn sorted_object_keys(value: &serde_json::Value) -> Vec<&str> {
        let mut keys: Vec<&str> = value
            .as_object()
            .expect("JSON object")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        keys
    }

    #[test]
    fn summary_json_schema_statuses_and_key_order() {
        let cases = [
            (
                BootStage::Map,
                BootProbeStatus::MapOk,
                None,
                Some("app.exe"),
                "map",
                "MAP_OK",
            ),
            (
                BootStage::Init,
                BootProbeStatus::InitOk,
                None,
                Some("bin/app.exe"),
                "init",
                "INIT_OK",
            ),
            (
                BootStage::Entry,
                BootProbeStatus::Exited,
                Some(42),
                Some("app.exe"),
                "entry",
                "EXITED",
            ),
            (
                BootStage::Entry,
                BootProbeStatus::Timeout,
                None,
                Some("block_app.exe"),
                "entry",
                "TIMEOUT",
            ),
            (
                BootStage::Entry,
                BootProbeStatus::Faulted,
                None,
                Some("fault_app.exe"),
                "entry",
                "FAULTED",
            ),
        ];
        for (stage, status, exit_code, entry, expected_stage, expected_status) in cases {
            let summary = sample_summary(stage, status, exit_code, entry);
            let json = render_boot_summary_json(&summary).unwrap();
            assert!(json.ends_with('\n'), "missing trailing newline: {json}");
            let value: serde_json::Value = serde_json::from_str(&json).unwrap();
            assert_eq!(value["schema_version"], 1);
            assert_eq!(value["stage"], expected_stage);
            assert_eq!(value["status"], expected_status);
            match exit_code {
                Some(code) => assert_eq!(value["exit_code"], code),
                None => assert!(value["exit_code"].is_null()),
            }
            assert_eq!(value["timeout_ms"], 5000);
            assert_eq!(value["elapsed_ms"], 17);
            assert_eq!(value["entry"], entry.unwrap());
            assert_eq!(value["gpu_runtime"], "cpu_only_hle");
            assert_eq!(value["faults"]["host_fault_logs"], 1);
            assert_eq!(value["faults"]["guest_faults"], 2);
            assert_eq!(value["faults"]["guest_breakpoints"], 3);
            assert_eq!(value["hle"]["trace_requested"], true);
            assert_eq!(value["hle"]["recent_calls_retained"], 5);
            assert_eq!(value["d3d12"]["trace_enabled"], true);
            assert_eq!(value["frames_presented"], 0);
            assert_eq!(value["first_frame_dumped"], false);
            assert!(value["first_frame_dimensions"].is_null());
            assert_eq!(value["first_nonblack_frame_dumped"], false);
            assert!(value["first_nonblack_frame_dimensions"].is_null());
            assert!(value["first_nonblack_frame_index"].is_null());
            assert_eq!(value["last_frame_dumped"], false);
            assert!(value["last_frame_dimensions"].is_null());
            assert!(value["last_frame_index"].is_null());
            assert_eq!(value["frame_at_dumps"], serde_json::json!([]));
            assert_eq!(value["gpu_milestones"]["successful_compute_psos"], 0);
            assert_eq!(value["gpu_milestones"]["successful_graphics_psos"], 0);
            assert_eq!(value["gpu_milestones"]["compute_dispatches"], 0);
            assert_eq!(value["gpu_milestones"]["draw_calls"], 0);
            assert_eq!(value["gpu_milestones"]["command_list_submissions"], 0);
            assert_eq!(value["gpu_milestones"]["completed_gpu_submissions"], 0);
            assert_eq!(value["gpu_milestones"]["presented_frames"], 0);
            assert_eq!(value["gpu_milestones"]["draw_calls_attempted"], 0);
            assert_eq!(value["gpu_milestones"]["draw_calls_rejected"], 0);
            assert_eq!(value["gpu_milestones"]["compute_dispatches_attempted"], 0);
            assert_eq!(value["gpu_milestones"]["compute_dispatches_rejected"], 0);
            assert_eq!(value["gpu_milestones"]["execute_indirect_calls"], 0);
            assert_eq!(value["gpu_milestones"]["render_target_clears"], 0);
            assert_eq!(value["gpu_milestones"]["cmdlist_close_errors"], 0);
            assert_eq!(value["gpu_milestones"]["cmdlist_reset_errors"], 0);
            assert!(value["host_resources"].is_null());
            assert_eq!(value["fssm_shader_compilation"]["strict_ok"], 0);
            assert_eq!(value["fssm_shader_compilation"]["approx_fallback_ok"], 0);
            assert_eq!(value["fssm_shader_compilation"]["bvh_stub_fallback_ok"], 0);
            assert_eq!(
                value["fssm_shader_compilation"]["approx_and_bvh_stub_ok"],
                0
            );
            assert_eq!(
                sorted_object_keys(&value),
                vec![
                    "d3d12",
                    "dstorage",
                    "elapsed_ms",
                    "entry",
                    "execute_indirect",
                    "exit_code",
                    "faults",
                    "first_frame_dimensions",
                    "first_frame_dumped",
                    "first_nonblack_frame_dimensions",
                    "first_nonblack_frame_dumped",
                    "first_nonblack_frame_index",
                    "frame_at_dumps",
                    "frames_presented",
                    "fssm_shader_compilation",
                    "gpu_milestones",
                    "gpu_runtime",
                    "hle",
                    "host_resources",
                    "last_frame_dimensions",
                    "last_frame_dumped",
                    "last_frame_index",
                    "resource_memory_profile",
                    "schema_version",
                    "stage",
                    "status",
                    "timeout_ms",
                    "upload_flush",
                    "xbox_cmdlist_ext_slots",
                ]
            );
            assert_eq!(
                sorted_object_keys(&value["upload_flush"]),
                vec![
                    "guest_va_sync_bytes",
                    "latency_buckets",
                    "max_submission_flush_buffers",
                    "max_submission_flush_bytes",
                    "max_submission_flush_us",
                    "shadow_bytes",
                    "submit_flush_calls",
                    "submit_flush_us",
                    "unmap_flush_calls",
                    "unmap_flush_us",
                    "upload_flush_buffers",
                    "upload_flush_bytes",
                    "upload_flush_calls",
                    "upload_flush_skipped_clean",
                    "upload_flush_us",
                    "worst_flush_buffers",
                    "worst_flush_bytes",
                    "worst_flush_us",
                    "worst_single_buffer_bytes",
                ]
            );
            assert_eq!(
                sorted_object_keys(&value["resource_memory_profile"]),
                vec![
                    "buffer_cpu_shadow_bytes",
                    "buffer_cpu_shadow_peak_bytes",
                    "buffers_created",
                    "buffers_destroyed",
                    "buffers_live_bytes",
                    "buffers_peak_bytes",
                    "reserved_created",
                    "reserved_destroyed",
                    "texture_cpu_shadow_bytes",
                    "texture_cpu_shadow_peak_bytes",
                    "textures_created",
                    "textures_destroyed",
                    "textures_live_bytes",
                    "textures_peak_bytes",
                ]
            );
            assert_eq!(
                sorted_object_keys(&value["execute_indirect"]),
                vec![
                    "dispatch",
                    "dispatch_mesh",
                    "dispatch_rays",
                    "draw",
                    "draw_indexed",
                    "unknown",
                    "xbox_ext",
                ]
            );
            assert_eq!(value["xbox_cmdlist_ext_slots"], serde_json::json!([]));
            assert_eq!(
                sorted_object_keys(&value["dstorage"]),
                vec![
                    "bcpack_distinct_destinations",
                    "bcpack_distinct_destinations_saturated",
                    "bcpack_modes",
                    "event_enqueued",
                    "event_failed",
                    "event_signaled",
                    "signal_enqueued",
                    "signal_failed",
                    "signal_signaled",
                    "status_completed_err",
                    "status_completed_ok",
                    "status_enqueued",
                ]
            );
            assert_eq!(
                sorted_object_keys(&value["fssm_shader_compilation"]),
                vec![
                    "approx_and_bvh_stub_ok",
                    "approx_fallback_ok",
                    "bvh_stub_fallback_ok",
                    "strict_ok",
                ]
            );
            assert_eq!(
                sorted_object_keys(&value["gpu_milestones"]),
                vec![
                    "cmdlist_close_errors",
                    "cmdlist_reset_errors",
                    "command_list_submissions",
                    "completed_gpu_submissions",
                    "compute_dispatches",
                    "compute_dispatches_attempted",
                    "compute_dispatches_rejected",
                    "draw_calls",
                    "draw_calls_attempted",
                    "draw_calls_rejected",
                    "execute_indirect_calls",
                    "host_pipeline_create_us_compute",
                    "host_pipeline_create_us_graphics",
                    "host_pipeline_create_us_mesh",
                    "inline_va_dispatches_skipped",
                    "inline_va_draws_skipped",
                    "mesh_draws_recorded",
                    "mesh_draws_skipped",
                    "mesh_pso_binds",
                    "mesh_pso_unique_as_hashes",
                    "mesh_pso_unique_ms_hashes",
                    "presented_frames",
                    "pso_bound_unique_compute",
                    "pso_bound_unique_graphics",
                    "pso_bound_unique_mesh",
                    "pso_created_total_compute",
                    "pso_created_total_graphics",
                    "pso_created_total_mesh",
                    "pso_deferred_create_errors",
                    "pso_demand_compile_count",
                    "pso_demand_compile_hist_buckets",
                    "pso_demand_compile_us_max",
                    "pso_demand_compile_us_total",
                    "pso_materialized_compute",
                    "pso_materialized_graphics",
                    "pso_materialized_mesh",
                    "pso_prewarm_completed",
                    "pso_prewarm_deduped_or_already_ready",
                    "pso_prewarm_dropped",
                    "pso_prewarm_enqueued",
                    "pso_prewarm_failed",
                    "pso_stream_rejects",
                    "pso_stream_rejects_amp_mesh",
                    "pso_stream_rejects_depth_bounds",
                    "pso_stream_rejects_mesh_only",
                    "pso_stream_rejects_mesh_stage",
                    "pso_stream_rejects_missing_ps",
                    "pso_unique_canonical_compute",
                    "pso_unique_canonical_graphics",
                    "pso_unique_canonical_mesh",
                    "render_target_clears",
                    "shader_translate_us_compute",
                    "shader_translate_us_graphics",
                    "shader_translate_us_mesh",
                    "successful_compute_psos",
                    "successful_graphics_psos",
                    "successful_mesh_psos",
                    "unavailable_pso_dispatches_skipped",
                    "unavailable_pso_draws_skipped",
                    "unavailable_psos_created",
                    "unbounded_psb_bitcast_dispatches_skipped",
                    "unbounded_psb_bitcast_draws_skipped",
                    "usage_journal_loaded",
                    "usage_journal_matched_on_create",
                    "usage_journal_prewarm_enqueued",
                    "usage_journal_prewarmed_before_bind",
                    "usage_journal_prewarmed_unused",
                    "usage_journal_unexpected_demand_compiles",
                ]
            );
            assert_eq!(
                sorted_object_keys(&value["faults"]),
                vec!["guest_breakpoints", "guest_faults", "host_fault_logs"]
            );
            assert_eq!(
                sorted_object_keys(&value["hle"]),
                vec!["recent_calls_retained", "trace_requested"]
            );
            assert_eq!(sorted_object_keys(&value["d3d12"]), vec!["trace_enabled"]);
        }

        // ERROR summary constructor fields.
        let err = BootProbeSummary::error(BootStage::Entry, 300, 9, true, true);
        let err_json = render_boot_summary_json(&err).unwrap();
        let err_value: serde_json::Value = serde_json::from_str(&err_json).unwrap();
        assert_eq!(err_value["schema_version"], 1);
        assert_eq!(err_value["stage"], "entry");
        assert_eq!(err_value["status"], "ERROR");
        assert!(err_value["exit_code"].is_null());
        assert!(err_value["entry"].is_null());
        assert_eq!(err_value["timeout_ms"], 300);
        assert_eq!(err_value["elapsed_ms"], 9);
        assert_eq!(err_value["gpu_runtime"], "unknown");
        assert_eq!(err_value["faults"]["host_fault_logs"], 0);
        assert_eq!(err_value["faults"]["guest_faults"], 0);
        assert_eq!(err_value["faults"]["guest_breakpoints"], 0);
        assert_eq!(err_value["hle"]["trace_requested"], true);
        assert_eq!(err_value["hle"]["recent_calls_retained"], 0);
        assert_eq!(err_value["d3d12"]["trace_enabled"], true);
        assert_eq!(err_value["frames_presented"], 0);
        assert_eq!(err_value["first_frame_dumped"], false);
        assert!(err_value["first_frame_dimensions"].is_null());
        assert_eq!(err_value["first_nonblack_frame_dumped"], false);
        assert!(err_value["first_nonblack_frame_dimensions"].is_null());
        assert!(err_value["first_nonblack_frame_index"].is_null());
        assert_eq!(err_value["last_frame_dumped"], false);
        assert!(err_value["last_frame_dimensions"].is_null());
        assert!(err_value["last_frame_index"].is_null());
        assert_eq!(err_value["frame_at_dumps"], serde_json::json!([]));
        assert_eq!(err_value["gpu_milestones"]["successful_compute_psos"], 0);
        assert_eq!(err_value["gpu_milestones"]["successful_graphics_psos"], 0);
        assert_eq!(err_value["gpu_milestones"]["compute_dispatches"], 0);
        assert_eq!(err_value["gpu_milestones"]["draw_calls"], 0);
        assert_eq!(err_value["gpu_milestones"]["command_list_submissions"], 0);
        assert_eq!(err_value["gpu_milestones"]["completed_gpu_submissions"], 0);
        assert_eq!(err_value["gpu_milestones"]["presented_frames"], 0);
        assert!(err_value["host_resources"].is_null());
        assert_eq!(err_value["fssm_shader_compilation"]["strict_ok"], 0);
        assert_eq!(
            err_value["fssm_shader_compilation"]["approx_fallback_ok"],
            0
        );
        assert_eq!(
            err_value["fssm_shader_compilation"]["bvh_stub_fallback_ok"],
            0
        );
        assert_eq!(
            err_value["fssm_shader_compilation"]["approx_and_bvh_stub_ok"],
            0
        );

        // Legacy v1 JSON lacking the three additive frame fields still deserializes cleanly.
        let legacy_json = r#"{
  "schema_version": 1,
  "stage": "map",
  "status": "MAP_OK",
  "exit_code": null,
  "timeout_ms": 5000,
  "elapsed_ms": 12,
  "entry": "app.exe",
  "gpu_runtime": "skipped_map_stage",
  "faults": {
    "host_fault_logs": 0,
    "guest_faults": 0,
    "guest_breakpoints": 0
  },
  "hle": {
    "trace_requested": false,
    "recent_calls_retained": 0
  },
  "d3d12": {
    "trace_enabled": false
  }
}
"#;
        let legacy: BootProbeSummary = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(legacy.frames_presented, 0);
        assert!(!legacy.first_frame_dumped);
        assert_eq!(legacy.first_frame_dimensions, None);
        assert!(!legacy.first_nonblack_frame_dumped);
        assert_eq!(legacy.first_nonblack_frame_dimensions, None);
        assert_eq!(legacy.first_nonblack_frame_index, None);
        assert!(!legacy.last_frame_dumped);
        assert_eq!(legacy.last_frame_dimensions, None);
        assert_eq!(legacy.last_frame_index, None);
        assert!(legacy.frame_at_dumps.is_empty());
        assert_eq!(legacy.gpu_milestones, BootGpuMilestonesSummary::default());
        assert_eq!(legacy.host_resources, None);
        assert_eq!(
            legacy.fssm_shader_compilation,
            FssmShaderCompilationSummary::default()
        );
        assert_eq!(legacy.upload_flush, UploadFlushSummary::default());
        assert_eq!(
            legacy.resource_memory_profile,
            ResourceMemoryProfileSummary::default()
        );
        assert_eq!(legacy.execute_indirect, ExecuteIndirectSummary::default());
        assert!(legacy.xbox_cmdlist_ext_slots.is_empty());
        assert_eq!(legacy.dstorage, DStorageSummary::default());

        // Legacy v1 JSON with the original 7 gpu_milestones fields still deserializes cleanly.
        let legacy_milestones_json = r#"{
  "schema_version": 1,
  "stage": "entry",
  "status": "EXITED",
  "exit_code": 0,
  "timeout_ms": 5000,
  "elapsed_ms": 12,
  "entry": "app.exe",
  "gpu_runtime": "cpu_only_hle",
  "faults": {
    "host_fault_logs": 0,
    "guest_faults": 0,
    "guest_breakpoints": 0
  },
  "hle": {
    "trace_requested": false,
    "recent_calls_retained": 0
  },
  "d3d12": {
    "trace_enabled": false
  },
  "gpu_milestones": {
    "successful_compute_psos": 1,
    "successful_graphics_psos": 2,
    "compute_dispatches": 3,
    "draw_calls": 4,
    "command_list_submissions": 5,
    "completed_gpu_submissions": 5,
    "presented_frames": 6
  }
}
"#;
        let legacy_m: BootProbeSummary = serde_json::from_str(legacy_milestones_json).unwrap();
        assert_eq!(
            legacy_m.gpu_milestones,
            BootGpuMilestonesSummary {
                successful_compute_psos: 1,
                successful_graphics_psos: 2,
                compute_dispatches: 3,
                draw_calls: 4,
                command_list_submissions: 5,
                completed_gpu_submissions: 5,
                presented_frames: 6,
                ..BootGpuMilestonesSummary::default()
            }
        );

        // Non-zero values for all 8 new gpu_milestones fields round-trip cleanly.
        let mut rich = sample_summary(
            BootStage::Entry,
            BootProbeStatus::Exited,
            Some(0),
            Some("app.exe"),
        );
        rich.gpu_milestones = BootGpuMilestonesSummary {
            successful_compute_psos: 1,
            successful_graphics_psos: 2,
            compute_dispatches: 3,
            draw_calls: 4,
            command_list_submissions: 5,
            completed_gpu_submissions: 6,
            presented_frames: 7,
            draw_calls_attempted: 8,
            draw_calls_rejected: 9,
            compute_dispatches_attempted: 10,
            compute_dispatches_rejected: 11,
            execute_indirect_calls: 12,
            render_target_clears: 13,
            cmdlist_close_errors: 14,
            cmdlist_reset_errors: 15,
            unavailable_psos_created: 16,
            unavailable_pso_draws_skipped: 17,
            unavailable_pso_dispatches_skipped: 18,
            inline_va_dispatches_skipped: 19,
            inline_va_draws_skipped: 20,
            unbounded_psb_bitcast_dispatches_skipped: 21,
            unbounded_psb_bitcast_draws_skipped: 22,
            pso_stream_rejects: 23,
            pso_stream_rejects_mesh_stage: 24,
            pso_stream_rejects_mesh_only: 27,
            pso_stream_rejects_amp_mesh: 28,
            pso_stream_rejects_depth_bounds: 25,
            pso_stream_rejects_missing_ps: 26,
            successful_mesh_psos: 29,
            mesh_pso_unique_ms_hashes: 30,
            mesh_pso_unique_as_hashes: 31,
            mesh_pso_binds: 32,
            mesh_draws_recorded: 33,
            mesh_draws_skipped: 34,
            shader_translate_us_graphics: 101,
            shader_translate_us_mesh: 102,
            shader_translate_us_compute: 103,
            host_pipeline_create_us_graphics: 104,
            host_pipeline_create_us_mesh: 105,
            host_pipeline_create_us_compute: 106,
            pso_created_total_graphics: 107,
            pso_created_total_mesh: 108,
            pso_created_total_compute: 109,
            pso_unique_canonical_graphics: 110,
            pso_unique_canonical_mesh: 111,
            pso_unique_canonical_compute: 112,
            pso_materialized_graphics: 113,
            pso_materialized_mesh: 114,
            pso_materialized_compute: 115,
            pso_bound_unique_graphics: 116,
            pso_bound_unique_mesh: 117,
            pso_bound_unique_compute: 118,
            pso_demand_compile_count: 7,
            pso_demand_compile_us_total: 8_000,
            pso_demand_compile_us_max: 3_000,
            pso_demand_compile_hist_buckets: std::array::from_fn(|i| i as u64),
            pso_deferred_create_errors: 2,
            pso_prewarm_enqueued: 9,
            pso_prewarm_completed: 5,
            pso_prewarm_deduped_or_already_ready: 3,
            pso_prewarm_dropped: 1,
            pso_prewarm_failed: 0,
            usage_journal_loaded: 40,
            usage_journal_matched_on_create: 12,
            usage_journal_prewarm_enqueued: 14,
            usage_journal_prewarmed_before_bind: 10,
            usage_journal_prewarmed_unused: 3,
            usage_journal_unexpected_demand_compiles: 2,
        };
        let rich_json = render_boot_summary_json(&rich).unwrap();
        let rich_decoded: BootProbeSummary = serde_json::from_str(&rich_json).unwrap();
        assert_eq!(rich_decoded.gpu_milestones, rich.gpu_milestones);

        // Non-zero values for upload_flush round-trip cleanly.
        let mut with_upload = sample_summary(
            BootStage::Entry,
            BootProbeStatus::Exited,
            Some(0),
            Some("app.exe"),
        );
        with_upload.upload_flush = UploadFlushSummary {
            upload_flush_calls: 10,
            submit_flush_calls: 7,
            unmap_flush_calls: 3,
            upload_flush_buffers: 8,
            upload_flush_bytes: 32768,
            shadow_bytes: 28672,
            guest_va_sync_bytes: 4096,
            upload_flush_us: 42,
            max_submission_flush_bytes: 8192,
            max_submission_flush_buffers: 2,
            max_submission_flush_us: 11,
            upload_flush_skipped_clean: 4,
            submit_flush_us: 30,
            unmap_flush_us: 12,
            latency_buckets: [5, 3, 1, 1, 0, 0],
            worst_flush_us: 15_000,
            worst_flush_bytes: 16_384,
            worst_flush_buffers: 3,
            worst_single_buffer_bytes: 8_192,
        };
        let upload_json = render_boot_summary_json(&with_upload).unwrap();
        let upload_decoded: BootProbeSummary = serde_json::from_str(&upload_json).unwrap();
        assert_eq!(upload_decoded.upload_flush, with_upload.upload_flush);

        // All GPU runtime enum tokens serialize exactly.
        for (kind, token) in [
            (GpuRuntimeKind::Vulkan13, "vulkan_1_3"),
            (GpuRuntimeKind::CpuOnlyHle, "cpu_only_hle"),
            (GpuRuntimeKind::SkippedMapStage, "skipped_map_stage"),
            (GpuRuntimeKind::Unknown, "unknown"),
        ] {
            assert_eq!(serde_json::to_value(kind).unwrap(), token);
            assert_eq!(kind.as_str(), token);
        }

        // Deterministic top-level field order for a fixed summary.
        let fixed = render_boot_summary_json(&sample_summary(
            BootStage::Entry,
            BootProbeStatus::Exited,
            Some(42),
            Some("app.exe"),
        ))
        .unwrap();
        let positions: Vec<usize> = [
            "schema_version",
            "stage",
            "status",
            "exit_code",
            "timeout_ms",
            "elapsed_ms",
            "entry",
            "gpu_runtime",
            "faults",
            "hle",
            "d3d12",
            "frames_presented",
            "first_frame_dumped",
            "first_frame_dimensions",
            "first_nonblack_frame_dumped",
            "first_nonblack_frame_dimensions",
            "first_nonblack_frame_index",
            "last_frame_dumped",
            "last_frame_dimensions",
            "last_frame_index",
            "frame_at_dumps",
            "gpu_milestones",
            "host_resources",
            "fssm_shader_compilation",
            "upload_flush",
            "resource_memory_profile",
            "execute_indirect",
            "xbox_cmdlist_ext_slots",
            "dstorage",
        ]
        .iter()
        .map(|key| fixed.find(&format!("  \"{key}\":")).unwrap())
        .collect();
        assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn summary_json_escapes_weird_entry_and_excludes_host_paths() {
        let weird_entry = "dir/weird\"name\\sub\nfile.exe";
        let summary = sample_summary(
            BootStage::Entry,
            BootProbeStatus::Exited,
            Some(42),
            Some(weird_entry),
        );
        let json = render_boot_summary_json(&summary).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["entry"], weird_entry);
        assert!(json.contains("\\\""), "quote not escaped: {json}");
        assert!(json.contains("\\\\"), "backslash not escaped: {json}");
        assert!(json.contains("\\n"), "newline not escaped: {json}");

        // Host-side only test locals must never appear in summary JSON.
        let host_temp_dir = std::env::temp_dir();
        let host_archive_name = "synthetic-host-archive.szvd";
        assert!(!json.contains(&host_temp_dir.to_string_lossy().to_string()));
        assert!(!json.contains(host_archive_name));
        assert!(!json.contains(".szvd"));
        assert!(json.contains(weird_entry.split('"').next().unwrap()));
    }

    #[test]
    fn rendering_normal_quiet_verbose_and_error() {
        let exited = sample_summary(
            BootStage::Entry,
            BootProbeStatus::Exited,
            Some(42),
            Some("app.exe"),
        );
        let report_with_newline = "Boot Probe (Stage: entry):\nStatus: EXITED\n";
        let report_without_newline = "Boot Probe (Stage: entry):\nStatus: EXITED";

        assert_eq!(
            render_boot_probe_stdout(report_with_newline, &exited, BootVerbosity::Normal),
            report_with_newline
        );
        assert_eq!(
            render_boot_probe_stdout(report_without_newline, &exited, BootVerbosity::Normal),
            report_without_newline
        );
        assert_eq!(
            render_boot_probe_stdout(report_with_newline, &exited, BootVerbosity::Quiet),
            "[nyxia-boot] stage=entry status=EXITED exit_code=42 timeout_ms=5000 elapsed_ms=17\n"
        );
        let footer = "[nyxia-boot] diagnostic stage=entry status=EXITED exit_code=42 timeout_ms=5000 elapsed_ms=17 gpu_runtime=cpu_only_hle host_fault_logs=1 guest_faults=2 guest_breakpoints=3 d3d12_trace_enabled=true hle_trace_requested=true hle_recent_calls_retained=5 frames_presented=0 first_frame_dumped=false\n";
        assert_eq!(
            render_boot_probe_stdout(report_with_newline, &exited, BootVerbosity::Verbose),
            format!("{report_with_newline}{footer}")
        );
        assert_eq!(
            render_boot_probe_stdout(report_without_newline, &exited, BootVerbosity::Verbose),
            format!("{report_without_newline}\n{footer}")
        );
        assert_eq!(
            render_boot_probe_stdout("", &exited, BootVerbosity::Verbose),
            footer
        );

        let mut dumped = exited.clone();
        dumped.frames_presented = 3;
        dumped.first_frame_dumped = true;
        dumped.first_frame_dimensions = Some([64, 32]);
        let dumped_footer = "[nyxia-boot] diagnostic stage=entry status=EXITED exit_code=42 timeout_ms=5000 elapsed_ms=17 gpu_runtime=cpu_only_hle host_fault_logs=1 guest_faults=2 guest_breakpoints=3 d3d12_trace_enabled=true hle_trace_requested=true hle_recent_calls_retained=5 frames_presented=3 first_frame_dumped=true first_frame_dims=64x32\n";
        assert_eq!(
            render_boot_probe_stdout("", &dumped, BootVerbosity::Verbose),
            dumped_footer
        );

        let mut dumped_nb = dumped.clone();
        dumped_nb.first_nonblack_frame_dumped = true;
        dumped_nb.first_nonblack_frame_dimensions = Some([64, 32]);
        dumped_nb.first_nonblack_frame_index = Some(2);
        let dumped_nb_footer = "[nyxia-boot] diagnostic stage=entry status=EXITED exit_code=42 timeout_ms=5000 elapsed_ms=17 gpu_runtime=cpu_only_hle host_fault_logs=1 guest_faults=2 guest_breakpoints=3 d3d12_trace_enabled=true hle_trace_requested=true hle_recent_calls_retained=5 frames_presented=3 first_frame_dumped=true first_frame_dims=64x32 first_nonblack_frame_dumped=true first_nonblack_frame_dims=64x32 first_nonblack_frame_index=2\n";
        assert_eq!(
            render_boot_probe_stdout("", &dumped_nb, BootVerbosity::Verbose),
            dumped_nb_footer
        );

        let mut dumped_late = dumped_nb.clone();
        dumped_late.last_frame_dumped = true;
        dumped_late.last_frame_dimensions = Some([128, 64]);
        dumped_late.last_frame_index = Some(42);
        dumped_late.frame_at_dumps = vec![
            FrameAtDumpSummary {
                target_frame: 10,
                dumped: true,
                captured_frame_index: Some(12),
                dimensions: Some([128, 64]),
            },
            FrameAtDumpSummary {
                target_frame: 50,
                dumped: false,
                captured_frame_index: None,
                dimensions: None,
            },
        ];
        let dumped_late_footer = "[nyxia-boot] diagnostic stage=entry status=EXITED exit_code=42 timeout_ms=5000 elapsed_ms=17 gpu_runtime=cpu_only_hle host_fault_logs=1 guest_faults=2 guest_breakpoints=3 d3d12_trace_enabled=true hle_trace_requested=true hle_recent_calls_retained=5 frames_presented=3 first_frame_dumped=true first_frame_dims=64x32 first_nonblack_frame_dumped=true first_nonblack_frame_dims=64x32 first_nonblack_frame_index=2 last_frame_dumped=true last_frame_dims=128x64 last_frame_index=42 frame_at_dumped=1/2\n";
        assert_eq!(
            render_boot_probe_stdout("", &dumped_late, BootVerbosity::Verbose),
            dumped_late_footer
        );

        // Timeout/Map omit exit_code and render exact field order.
        let timeout = sample_summary(
            BootStage::Entry,
            BootProbeStatus::Timeout,
            None,
            Some("block_app.exe"),
        );
        assert_eq!(
            render_boot_probe_stdout("body", &timeout, BootVerbosity::Quiet),
            "[nyxia-boot] stage=entry status=TIMEOUT timeout_ms=5000 elapsed_ms=17\n"
        );
        let faulted = sample_summary(
            BootStage::Entry,
            BootProbeStatus::Faulted,
            None,
            Some("fault_app.exe"),
        );
        assert_eq!(
            render_boot_probe_stdout("body", &faulted, BootVerbosity::Quiet),
            "[nyxia-boot] stage=entry status=FAULTED timeout_ms=5000 elapsed_ms=17\n"
        );
        let map_ok = sample_summary(
            BootStage::Map,
            BootProbeStatus::MapOk,
            None,
            Some("app.exe"),
        );
        assert_eq!(
            render_boot_probe_stdout("body", &map_ok, BootVerbosity::Quiet),
            "[nyxia-boot] stage=map status=MAP_OK timeout_ms=5000 elapsed_ms=17\n"
        );

        // ERROR summary via constructor renders the quiet line without exit_code.
        let error = BootProbeSummary::error(BootStage::Map, 5000, 9, true, true);
        assert_eq!(
            render_boot_probe_stdout("body", &error, BootVerbosity::Quiet),
            "[nyxia-boot] stage=map status=ERROR timeout_ms=5000 elapsed_ms=9\n"
        );
    }

    #[test]
    fn write_summary_json_creates_parents_replaces_and_cleans_up_on_failure() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-boot-summary-write-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // Nested parent dirs are created; output ends with newline and parses.
        let target = tmp.join("nested").join("deeper").join("summary.json");
        let first = sample_summary(
            BootStage::Map,
            BootProbeStatus::MapOk,
            None,
            Some("app.exe"),
        );
        write_summary_json(&target, &first).unwrap();
        assert!(target.exists());
        let first_raw = fs::read_to_string(&target).unwrap();
        assert!(first_raw.ends_with('\n'));
        let first_value: serde_json::Value = serde_json::from_str(&first_raw).unwrap();
        assert_eq!(first_value["status"], "MAP_OK");

        // Second write atomically replaces the existing destination.
        let second = sample_summary(
            BootStage::Entry,
            BootProbeStatus::Exited,
            Some(42),
            Some("bin/app.exe"),
        );
        write_summary_json(&target, &second).unwrap();
        let second_raw = fs::read_to_string(&target).unwrap();
        let second_value: serde_json::Value = serde_json::from_str(&second_raw).unwrap();
        assert_eq!(second_value["status"], "EXITED");
        assert_eq!(second_value["exit_code"], 42);
        assert_eq!(second_value["entry"], "bin/app.exe");
        assert!(!second_raw.contains("\"MAP_OK\""));
        // No temp sibling left behind on success.
        let parent = target.parent().unwrap();
        assert!(fs::read_dir(parent).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".summary.json.tmp-")
        }));

        // Parent component that is a regular file fails cleanly without panicking.
        let blocker = tmp.join("blocker");
        fs::write(&blocker, b"not a directory").unwrap();
        let blocked_target = blocker.join("out.json");
        let err = write_summary_json(&blocked_target, &first).unwrap_err();
        assert!(!err.to_string().is_empty());
        assert!(!blocked_target.exists());

        // Rename failure (destination is a directory) leaves no temp sibling.
        let dir_target = tmp.join("target_dir");
        fs::create_dir_all(&dir_target).unwrap();
        let err = write_summary_json(&dir_target, &first).unwrap_err();
        assert!(!err.to_string().is_empty());
        assert!(dir_target.is_dir());
        let leftover_tmp = fs::read_dir(&tmp)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .any(|name| name.starts_with(".target_dir.tmp-"));
        assert!(
            !leftover_tmp,
            "temp sibling should be cleaned up on failure"
        );

        // Empty path and root/no-file-name paths are rejected with the exact message.
        let err = write_summary_json(Path::new(""), &first).unwrap_err();
        assert!(
            err.to_string()
                .contains("--probe-summary-json path must name a file"),
            "{err}"
        );
        let err = write_summary_json(Path::new(std::path::MAIN_SEPARATOR_STR), &first).unwrap_err();
        assert!(
            err.to_string()
                .contains("--probe-summary-json path must name a file"),
            "{err}"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn write_summary_json_retries_on_temp_collision_without_touching_existing_files() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-boot-summary-collision-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let target = tmp.join("out.json");
        let file_name = target.file_name().unwrap();
        let planted = temp_sibling_path(&target, file_name, 0);
        let planted_retry = temp_sibling_path(&target, file_name, 1);
        fs::write(&planted, b"pre-planted collision").unwrap();
        fs::write(&planted_retry, b"pre-planted retry collision").unwrap();

        let summary = sample_summary(
            BootStage::Map,
            BootProbeStatus::MapOk,
            None,
            Some("app.exe"),
        );
        write_summary_json(&target, &summary).unwrap();

        assert_eq!(fs::read(&planted).unwrap(), b"pre-planted collision");
        assert_eq!(
            fs::read(&planted_retry).unwrap(),
            b"pre-planted retry collision"
        );
        let written: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&target).unwrap()).unwrap();
        assert_eq!(written["status"], "MAP_OK");
        let planted_names: Vec<String> = [&planted, &planted_retry]
            .iter()
            .map(|path| path.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        let remaining_temp_names: Vec<String> = fs::read_dir(&tmp)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with(".out.json.tmp-"))
            .collect();
        assert_eq!(remaining_temp_names.len(), 2);
        assert!(
            remaining_temp_names
                .iter()
                .all(|name| planted_names.contains(name))
        );

        // Exhausting the bounded retry range fails closed without overwriting planted files.
        let exhausted_target = tmp.join("exhaust.json");
        let exhaust_name = exhausted_target.file_name().unwrap();
        for attempt in 0..MAX_TEMP_ATTEMPTS {
            let path = temp_sibling_path(&exhausted_target, exhaust_name, attempt);
            fs::write(&path, format!("planted-{attempt}")).unwrap();
        }
        let err = write_summary_json(&exhausted_target, &summary).unwrap_err();
        assert!(err.to_string().contains("after 32 attempts"), "{err}");
        assert!(!exhausted_target.exists());
        assert_eq!(
            fs::read(temp_sibling_path(&exhausted_target, exhaust_name, 0)).unwrap(),
            b"planted-0"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[cfg(unix)]
    #[test]
    fn write_summary_json_does_not_follow_planted_temp_symlink() {
        use std::os::unix::fs::symlink;

        let tmp = std::env::temp_dir().join(format!(
            "nyxia-boot-summary-symlink-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let target = tmp.join("out.json");
        let victim = tmp.join("victim.txt");
        fs::write(&victim, b"victim original").unwrap();
        let planted = temp_sibling_path(&target, target.file_name().unwrap(), 0);
        symlink(&victim, &planted).unwrap();

        let summary = sample_summary(
            BootStage::Map,
            BootProbeStatus::MapOk,
            None,
            Some("app.exe"),
        );
        write_summary_json(&target, &summary).unwrap();

        assert_eq!(fs::read(&victim).unwrap(), b"victim original");
        assert!(
            fs::symlink_metadata(&planted)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        let written: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&target).unwrap()).unwrap();
        assert_eq!(written["status"], "MAP_OK");
        let planted_name = planted.file_name().unwrap().to_string_lossy().into_owned();
        let remaining_temp_names: Vec<String> = fs::read_dir(&tmp)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with(".out.json.tmp-"))
            .collect();
        assert_eq!(remaining_temp_names, vec![planted_name]);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn d3d12_trace_env_assignment_is_pure() {
        assert_eq!(d3d12_trace_env_assignment(false), None);
        assert_eq!(
            d3d12_trace_env_assignment(true),
            Some(("NYXIA_TRACE_D3D12", "1"))
        );
        assert_eq!(D3D12_TRACE_ENV, "NYXIA_TRACE_D3D12");
    }

    #[test]
    fn write_bytes_atomic_syncs_rejects_trailing_separators_and_cleans_up() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-write-bytes-atomic-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        for bad in ["", "out/dir/", "out\\dir\\", "/"] {
            let err =
                write_bytes_atomic(Path::new(bad), b"abc", "--dump-first-frame", true).unwrap_err();
            assert!(
                err.to_string()
                    .contains("--dump-first-frame path must name a file"),
                "for {bad:?}: {err}"
            );
        }

        let target = tmp.join("nested").join("payload.bin");
        write_bytes_atomic(&target, b"frame-bytes", "--dump-first-frame", true).unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"frame-bytes");
        let parent = target.parent().unwrap();
        assert!(fs::read_dir(parent).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".payload.bin.tmp-")
        }));

        let dir_target = tmp.join("existing_dir");
        fs::create_dir_all(&dir_target).unwrap();
        let err = write_bytes_atomic(&dir_target, b"frame-bytes", "--dump-first-frame", true)
            .unwrap_err();
        assert!(!err.to_string().is_empty());
        assert!(dir_target.is_dir());
        assert!(fs::read_dir(&tmp).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".existing_dir.tmp-")
        }));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn apply_d3d12_trace_env_false_only_reads_presence() {
        let before = std::env::var_os(D3D12_TRACE_ENV).is_some();
        assert_eq!(apply_d3d12_trace_env(false), before);
        assert_eq!(std::env::var_os(D3D12_TRACE_ENV).is_some(), before);
    }

    #[test]
    fn pipeline_cache_summary_json_is_backward_compatible_and_privacy_safe() {
        use gantry_host::vkhost::PipelineCacheRejectReason;

        // Omitted when `None` (backward compatibility).
        let without_cache = sample_summary(
            BootStage::Entry,
            BootProbeStatus::Exited,
            Some(0),
            Some("app.exe"),
        );
        let without_json = render_boot_summary_json(&without_cache).unwrap();
        let without_value: serde_json::Value = serde_json::from_str(&without_json).unwrap();
        assert!(without_value.get("pipeline_cache").is_none());
        let decoded_without: BootProbeSummary = serde_json::from_str(&without_json).unwrap();
        assert_eq!(decoded_without.pipeline_cache, None);

        // Present with warm accepted status; omits optional reject_reason / vk_result.
        let mut with_warm = without_cache.clone();
        with_warm.pipeline_cache = Some(PipelineCacheSummary::from_init_status(
            PipelineCacheInitStatus::Accepted {
                supplied_bytes: 4096,
                post_init_bytes: Some(4096),
                empty_baseline_bytes: Some(52),
            },
            PipelineCacheLoadOutcome::Loaded,
        ));
        let warm_json = render_boot_summary_json(&with_warm).unwrap();
        let warm_value: serde_json::Value = serde_json::from_str(&warm_json).unwrap();
        let pc = &warm_value["pipeline_cache"];
        assert_eq!(pc["status"], "accepted");
        assert_eq!(pc["load_outcome"], "loaded");
        assert_eq!(pc["supplied_bytes"], 4096);
        assert_eq!(pc["post_init_bytes"], 4096);
        assert_eq!(pc["empty_baseline_bytes"], 52);
        assert_eq!(pc["driver_retained_data"], true);
        assert_eq!(pc["replaced_with_empty"], false);
        assert!(pc.get("reject_reason").is_none());
        assert!(pc.get("vk_result").is_none());
        let decoded_warm: BootProbeSummary = serde_json::from_str(&warm_json).unwrap();
        assert_eq!(decoded_warm.pipeline_cache, with_warm.pipeline_cache);

        // Header rejection round-trips `reject_reason`.
        let mut with_header_reject = without_cache.clone();
        with_header_reject.pipeline_cache = Some(PipelineCacheSummary::from_init_status(
            PipelineCacheInitStatus::HeaderRejectedFallback {
                supplied_bytes: 16,
                reason: PipelineCacheRejectReason::UuidMismatch,
                post_init_bytes: Some(52),
            },
            PipelineCacheLoadOutcome::Loaded,
        ));
        let header_json = render_boot_summary_json(&with_header_reject).unwrap();
        let header_value: serde_json::Value = serde_json::from_str(&header_json).unwrap();
        assert_eq!(
            header_value["pipeline_cache"]["status"],
            "header_rejected_fallback"
        );
        assert_eq!(
            header_value["pipeline_cache"]["reject_reason"],
            "uuid_mismatch"
        );
        assert!(header_value["pipeline_cache"].get("vk_result").is_none());
        assert_eq!(header_value["pipeline_cache"]["replaced_with_empty"], true);
        let decoded_header: BootProbeSummary = serde_json::from_str(&header_json).unwrap();
        assert_eq!(
            decoded_header.pipeline_cache,
            with_header_reject.pipeline_cache
        );

        // Driver rejection round-trips `vk_result`.
        let mut with_driver_reject = without_cache;
        with_driver_reject.pipeline_cache = Some(PipelineCacheSummary::from_init_status(
            PipelineCacheInitStatus::DriverRejectedFallback {
                supplied_bytes: 2048,
                vk_result: -1,
                post_init_bytes: Some(52),
            },
            PipelineCacheLoadOutcome::Loaded,
        ));
        let driver_json = render_boot_summary_json(&with_driver_reject).unwrap();
        let driver_value: serde_json::Value = serde_json::from_str(&driver_json).unwrap();
        assert_eq!(
            driver_value["pipeline_cache"]["status"],
            "driver_rejected_fallback"
        );
        assert_eq!(driver_value["pipeline_cache"]["vk_result"], -1);
        assert!(
            driver_value["pipeline_cache"]
                .get("reject_reason")
                .is_none()
        );
        let decoded_driver: BootProbeSummary = serde_json::from_str(&driver_json).unwrap();
        assert_eq!(
            decoded_driver.pipeline_cache,
            with_driver_reject.pipeline_cache
        );

        // Verify no host path leakage in serialized JSON.
        let host_temp_dir = std::env::temp_dir().to_string_lossy().to_string();
        for json in [&warm_json, &header_json, &driver_json] {
            assert!(!json.contains(&host_temp_dir));
            assert!(!json.contains("vk_pipeline_cache.bin"));
        }
    }

    #[test]
    fn shader_cache_summary_json_is_backward_compatible_and_privacy_safe() {
        let without = sample_summary(BootStage::Entry, BootProbeStatus::Exited, Some(0), None);
        let without_value = serde_json::to_value(&without).expect("serialize without");
        assert!(without_value.get("shader_cache").is_none());
        let decoded_without: BootProbeSummary =
            serde_json::from_value(without_value).expect("deserialize without");
        assert_eq!(decoded_without.shader_cache, None);

        let mut with_sc = sample_summary(BootStage::Entry, BootProbeStatus::Exited, Some(0), None);
        let load = nyxia_d3d12::ShaderDiskCacheLoadOutcome {
            status: nyxia_d3d12::ShaderDiskCacheLoadStatus::Loaded,
            loaded_compiled: 4,
            loaded_exceeded_budget: 1,
            loaded_failed: 2,
            file_bytes: 1024,
        };
        let stats = nyxia_d3d12::ShaderCacheStats {
            loaded_compiled: 4,
            loaded_exceeded_budget: 1,
            loaded_failed: 2,
            hits: 10,
            misses: 3,
            negative_hits: 2,
            budget_hits: 1,
            entries: 10,
            dirty: false,
        };
        let save = nyxia_d3d12::ShaderDiskCacheSaveOutcome {
            saved: true,
            saved_entries: 10,
            saved_bytes: 2048,
            truncated_at_cap: false,
        };
        with_sc.shader_cache = Some(ShaderCacheSummary::from_outcomes(load, stats, Some(save)));
        let sc_json = serde_json::to_string(&with_sc).expect("serialize with shader_cache");
        let sc_value: serde_json::Value = serde_json::from_str(&sc_json).expect("parse");
        let sc = &sc_value["shader_cache"];
        assert_eq!(sc["load_outcome"], "loaded");
        assert_eq!(sc["loaded_compiled"], 4);
        assert_eq!(sc["loaded_exceeded_budget"], 1);
        assert_eq!(sc["loaded_failed"], 2);
        assert_eq!(sc["hits"], 10);
        assert_eq!(sc["misses"], 3);
        assert_eq!(sc["negative_hits"], 2);
        assert_eq!(sc["budget_hits"], 1);
        assert_eq!(sc["saved"], true);
        assert_eq!(sc["saved_entries"], 10);
        assert_eq!(sc["saved_bytes"], 2048);
        assert!(!sc_json.contains(".spvcache"));
        let decoded: BootProbeSummary =
            serde_json::from_str(&sc_json).expect("round-trip shader_cache summary");
        assert_eq!(decoded.shader_cache, with_sc.shader_cache);
    }

    #[test]
    fn vk_pipeline_feedback_summary_json_is_backward_compatible_and_privacy_safe() {
        let without = sample_summary(BootStage::Entry, BootProbeStatus::Exited, Some(0), None);
        let without_value = serde_json::to_value(&without).expect("serialize without");
        assert!(without_value.get("vk_pipeline_feedback").is_none());
        let decoded_without: BootProbeSummary =
            serde_json::from_value(without_value).expect("deserialize without");
        assert_eq!(decoded_without.vk_pipeline_feedback, None);

        // Old JSON omitting `vk_pipeline_feedback` deserializes cleanly to defaults.
        let legacy_json = r#"{
  "schema_version": 1,
  "stage": "entry",
  "status": "EXITED",
  "exit_code": 0,
  "timeout_ms": 5000,
  "elapsed_ms": 17,
  "entry": "app.exe",
  "gpu_runtime": "vulkan_1_3",
  "faults": { "host_fault_logs": 0, "guest_faults": 0, "guest_breakpoints": 0 },
  "hle": { "trace_requested": false, "recent_calls_retained": 0 },
  "d3d12": { "trace_enabled": false }
}"#;
        let legacy: BootProbeSummary =
            serde_json::from_str(legacy_json).expect("deserialize legacy");
        assert_eq!(legacy.vk_pipeline_feedback, None);

        let metrics = gantry_host::vkhost::PipelineMetricsSnapshot {
            physical_mesh_ok: 11,
            physical_mesh_err: 2,
            vk_create_mesh_pipelines_ns: 33_000,
            feedback_valid_graphics: 44,
            feedback_valid_mesh: 13,
            feedback_valid_compute: 55,
            feedback_cache_hit_graphics: 30,
            feedback_cache_hit_mesh: 9,
            feedback_cache_hit_compute: 40,
            feedback_cache_miss_graphics: 14,
            feedback_cache_miss_mesh: 4,
            feedback_cache_miss_compute: 15,
            feedback_base_accel_count: 6,
            feedback_duration_ns_graphics: 120_000,
            feedback_duration_ns_mesh: 29_000,
            feedback_duration_ns_compute: 80_000,
            ..Default::default()
        };
        let mut with_fb = without;
        with_fb.vk_pipeline_feedback = Some(VkPipelineFeedbackSummary::from_metrics(metrics));
        let fb_json = render_boot_summary_json(&with_fb).expect("serialize with feedback");
        let fb_value: serde_json::Value = serde_json::from_str(&fb_json).expect("parse");
        let fb = &fb_value["vk_pipeline_feedback"];
        assert_eq!(fb["physical_mesh_ok"], 11);
        assert_eq!(fb["physical_mesh_err"], 2);
        assert_eq!(fb["vk_create_mesh_pipelines_ns"], 33_000);
        assert_eq!(fb["feedback_valid_graphics"], 44);
        assert_eq!(fb["feedback_valid_mesh"], 13);
        assert_eq!(fb["feedback_valid_compute"], 55);
        assert_eq!(fb["feedback_cache_hit_graphics"], 30);
        assert_eq!(fb["feedback_cache_hit_mesh"], 9);
        assert_eq!(fb["feedback_cache_hit_compute"], 40);
        assert_eq!(fb["feedback_cache_miss_graphics"], 14);
        assert_eq!(fb["feedback_cache_miss_mesh"], 4);
        assert_eq!(fb["feedback_cache_miss_compute"], 15);
        assert_eq!(fb["feedback_base_accel_count"], 6);
        assert_eq!(fb["feedback_duration_ns_graphics"], 120_000);
        assert_eq!(fb["feedback_duration_ns_mesh"], 29_000);
        assert_eq!(fb["feedback_duration_ns_compute"], 80_000);
        assert_eq!(
            sorted_object_keys(fb),
            vec![
                "feedback_base_accel_count",
                "feedback_cache_hit_compute",
                "feedback_cache_hit_graphics",
                "feedback_cache_hit_mesh",
                "feedback_cache_miss_compute",
                "feedback_cache_miss_graphics",
                "feedback_cache_miss_mesh",
                "feedback_duration_ns_compute",
                "feedback_duration_ns_graphics",
                "feedback_duration_ns_mesh",
                "feedback_valid_compute",
                "feedback_valid_graphics",
                "feedback_valid_mesh",
                "physical_mesh_err",
                "physical_mesh_ok",
                "vk_create_mesh_pipelines_ns",
            ]
        );
        let decoded: BootProbeSummary =
            serde_json::from_str(&fb_json).expect("round-trip vk_pipeline_feedback");
        assert_eq!(decoded.vk_pipeline_feedback, with_fb.vk_pipeline_feedback);
    }
}
