use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use nyxia_d3d12::trace::{GpuExecutionMilestonesSnapshot, snapshot_gpu_execution_milestones};
use nyxia_d3d12::{FssmEmitCounters, fssm_emit_counters};

use crate::boot_cli::{
    BootStage, FirstNonBlackFrameDumpOutcome, FirstNonBlackFrameDumper, LateFrameDumpOutcome,
    LateFrameDumper, fssm_summary_delta, host_resources_summary_from_stats,
    milestones_summary_from_snapshot, upload_flush_summary_from_snapshot,
};
use crate::boot_summary::{
    BOOT_SUMMARY_SCHEMA_VERSION, BootD3d12Summary, BootGpuMilestonesSummary, BootHleSummary,
    BootProbeStatus, BootProbeSummary, DStorageSummary, ExecuteIndirectSummary, FrameCostSummary,
    FssmShaderCompilationSummary, GpuRuntimeKind, HostResourcesSummary, PhaseTimersSummary,
    RebarAllocatorSummary, RebarD3d12Summary, ResourceMemoryProfileSummary,
    ShadowSlabsByOriginSummary, SummarySnapshot, TimeToFirst3dSummary, UploadFlushSummary,
    Wave67StderrTelemetry, XboxExtSlotSummary, dstorage_telemetry_delta,
    emit_rebar_telemetry_stderr, emit_wave67_telemetry_stderr, emit_xbox_pre_heaps_slot_calls,
    emit_xmem_flags_stderr, write_summary_json, xbox_ext_slot_stats_delta,
    xbox_ext_slot_summaries_from_stats,
};
use crate::runtime::{LaunchSessionTelemetry, RuntimeState};
use crate::ui::TitleWindowSession;

/// CLI parameters for `--launch <PATH>` forwarded into the live GUI on startup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchRequest {
    pub path: PathBuf,
    pub entry: Option<String>,
    pub device: Option<usize>,
    pub validation: bool,
    pub fullscreen: bool,
    pub timeout_ms: Option<u64>,
    pub trace_hle: bool,
    pub probe_summary_json: Option<PathBuf>,
    pub dump_first_nonblack_frame: Option<PathBuf>,
    pub dump_last_frame: Option<PathBuf>,
    pub dump_frame_at: Vec<(u64, PathBuf)>,
    pub(crate) debug_channel: Option<crate::debug_channel::ReservedDebugChannel>,
}

/// Per-window capture, timeout, and summary state attached only to `--launch` sessions.
pub struct CliLaunchState {
    pub timeout_ms: Option<u64>,
    pub trace_hle: bool,
    pub probe_summary_json: Option<PathBuf>,
    nonblack_dumper: Option<FirstNonBlackFrameDumper>,
    nonblack_spawn_error: Option<String>,
    late_dumper: Option<LateFrameDumper>,
    late_spawn_error: Option<String>,
    baseline_milestones: GpuExecutionMilestonesSnapshot,
    baseline_fssm: FssmEmitCounters,
    baseline_upload_flush: nyxia_d3d12::trace::UploadFlushSnapshot,
    baseline_resource_memory_profile: nyxia_d3d12::trace::ResourceMemoryProfileSnapshot,
    baseline_execute_indirect: nyxia_d3d12::trace::ExecuteIndirectTelemetrySnapshot,
    baseline_xbox_ext_slots: Vec<nyxia_d3d12::cmdlist::XboxExtSlotStat>,
    baseline_dstorage: nyxia_hle::dstorage::DStorageTelemetrySnapshot,
    baseline_d3d12_telemetry: nyxia_d3d12::trace::D3D12TelemetrySummary,
    baseline_shadow_ownership: nyxia_d3d12::ShadowOwnershipTelemetry,
    baseline_xmem_flags: nyxia_hle::XMemVirtualAllocStatsSnapshot,
    frame_time_tracker: Option<Arc<crate::boot_summary::FrameTimeStatsTracker>>,
    debug_view: Option<Arc<crate::debug_channel::DebugSessionView>>,
    debug_server: Option<crate::debug_channel::DebugChannelServer>,
    finalized: bool,
    /// When the running summary was last written.
    running_summary_at: Instant,
    fault_summary_written: bool,
}

/// How often a running session rewrites `--probe-summary-json`, so a killed run still has one.
const RUNNING_SUMMARY_INTERVAL: Duration = Duration::from_secs(30);

impl CliLaunchState {
    /// Construct launch capture state, spawning frame-dump watchers only when requested so
    /// native zero-readback presentation remains undisturbed by default.
    #[must_use]
    pub fn from_request(req: &LaunchRequest, frame_sink: Arc<nyxia_d3d12::FrameSink>) -> Self {
        let mut nonblack_dumper = None;
        let mut nonblack_spawn_error = None;
        if let Some(path) = &req.dump_first_nonblack_frame {
            match FirstNonBlackFrameDumper::spawn(Arc::clone(&frame_sink), path.clone()) {
                Ok(dumper) => nonblack_dumper = Some(dumper),
                Err(_) => {
                    nonblack_spawn_error =
                        Some("--dump-first-nonblack-frame watcher spawn failed".to_string());
                }
            }
        }

        let mut late_dumper = None;
        let mut late_spawn_error = None;
        if req.dump_last_frame.is_some() || !req.dump_frame_at.is_empty() {
            match LateFrameDumper::spawn(
                Arc::clone(&frame_sink),
                req.dump_last_frame.clone(),
                req.dump_frame_at.clone(),
            ) {
                Ok(dumper) => late_dumper = Some(dumper),
                Err(_) => {
                    late_spawn_error = Some("late-frame dump watcher spawn failed".to_string());
                }
            }
        }

        let frame_time_tracker = if req.probe_summary_json.is_some() {
            let tracker = Arc::new(crate::boot_summary::FrameTimeStatsTracker::new());
            tracker.attach_to_frame_sink(&frame_sink);
            Some(tracker)
        } else {
            None
        };

        nyxia_d3d12::begin_rt_timestamps_session();
        nyxia_d3d12::begin_bvh_validation_session();
        nyxia_d3d12::begin_bvh_telemetry_session();
        nyxia_d3d12::begin_pso_lead_time_session();

        Self {
            timeout_ms: req.timeout_ms,
            trace_hle: req.trace_hle,
            probe_summary_json: req.probe_summary_json.clone(),
            nonblack_dumper,
            nonblack_spawn_error,
            late_dumper,
            late_spawn_error,
            baseline_milestones: snapshot_gpu_execution_milestones(),
            baseline_fssm: fssm_emit_counters(),
            baseline_upload_flush: nyxia_d3d12::trace::snapshot_upload_flush_stats(),
            baseline_resource_memory_profile: nyxia_d3d12::trace::resource_memory_profile_snapshot(
            ),
            baseline_execute_indirect: nyxia_d3d12::trace::snapshot_execute_indirect_telemetry(),
            baseline_xbox_ext_slots: nyxia_d3d12::cmdlist::snapshot_xbox_cmdlist_ext_slot_stats(),
            baseline_dstorage: nyxia_hle::dstorage::dstorage_telemetry_snapshot(),
            baseline_d3d12_telemetry: nyxia_d3d12::trace::snapshot_global_d3d12_telemetry_summary(),
            baseline_shadow_ownership: nyxia_d3d12::snapshot_global_shadow_ownership_telemetry(),
            baseline_xmem_flags: nyxia_hle::xmem_virtual_alloc_stats(),
            frame_time_tracker,
            debug_view: None,
            debug_server: None,
            finalized: false,
            running_summary_at: Instant::now(),
            fault_summary_written: false,
        }
    }

    /// Construct launch capture state for `session`, additionally starting the opt-in local
    /// debug channel server when `--debug-channel` was requested.
    #[must_use]
    pub fn from_request_for_session(
        req: &LaunchRequest,
        session: &crate::runtime::LaunchSession,
    ) -> Self {
        let mut state = Self::from_request(req, Arc::clone(&session.frame_sink));
        if let Some(channel) = &req.debug_channel {
            let view = session.debug_session_view();
            match crate::debug_channel::DebugChannelServer::start_reserved(
                channel.clone(),
                Arc::clone(&view) as Arc<dyn crate::debug_channel::DebugDataProvider>,
            ) {
                Ok(server) => {
                    state.debug_view = Some(view);
                    state.debug_server = Some(server);
                }
                Err(err) => {
                    eprintln!(
                        "[nyxia-debug] warning: failed to start debug channel '{}': {err}",
                        channel.name()
                    );
                }
            }
        }
        state
    }
}

/// Pre-stop RT diagnostic summaries captured while [`nyxia_d3d12::SessionHostGpu`] is still live.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct PreStopRtDiagnostics {
    pub(crate) rt_timestamps: Option<crate::boot_summary::RtTimestampsSummary>,
    pub(crate) bvh_telemetry: Option<crate::boot_summary::BvhTelemetrySummary>,
    pub(crate) bvh_validation: Option<crate::boot_summary::BvhValidationSummary>,
    pub(crate) bvh_traversal_validate: Option<crate::boot_summary::BvhTraversalValidateSummary>,
    pub(crate) pso_lead_time: Option<crate::boot_summary::PsoLeadTimeSummary>,
}

/// `read_gpu_counters` copies the BVH counter buffers back and waits for that copy, which only
/// the end of a session may do.
fn snapshot_pre_stop_rt_diagnostics(read_gpu_counters: bool) -> PreStopRtDiagnostics {
    let rt_snap = nyxia_d3d12::snapshot_global_rt_timestamps();
    let rt_timestamps = (!rt_snap.is_empty() || nyxia_d3d12::rt_timestamps_env_enabled())
        .then(|| crate::boot_summary::RtTimestampsSummary::from_snapshot(&rt_snap));
    let bvh_telemetry = read_gpu_counters
        .then(nyxia_d3d12::snapshot_global_bvh_telemetry)
        .flatten()
        .map(crate::boot_summary::BvhTelemetrySummary::from_snapshot);
    let bvh_val_snap = nyxia_d3d12::snapshot_global_bvh_validation();
    let bvh_validation = (!bvh_val_snap.is_empty() || nyxia_d3d12::rt_diag_validate_env_enabled())
        .then(|| crate::boot_summary::BvhValidationSummary::from_snapshot(&bvh_val_snap));
    let bvh_trav_snap = nyxia_d3d12::snapshot_global_bvh_traversal_validation();
    let bvh_traversal_validate = (!bvh_trav_snap.is_empty()
        || nyxia_d3d12::rt_diag_validate_env_enabled())
    .then(|| crate::boot_summary::BvhTraversalValidateSummary::from_snapshot(&bvh_trav_snap));
    let pso_lead_time = nyxia_d3d12::snapshot_global_pso_lead_time()
        .map(|s| crate::boot_summary::PsoLeadTimeSummary::from_snapshot(&s));
    PreStopRtDiagnostics {
        rt_timestamps,
        bvh_telemetry,
        bvh_validation,
        bvh_traversal_validate,
        pso_lead_time,
    }
}

/// Pre-stop ReBAR and `ShadowArena` origin telemetry snapshots captured before teardown.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PreStopRebarTelemetry {
    pub(crate) rebar_allocator: Option<RebarAllocatorSummary>,
    pub(crate) rebar_d3d12: Option<RebarD3d12Summary>,
    pub(crate) shadow_slabs_by_origin: Option<ShadowSlabsByOriginSummary>,
    pub(crate) vram_residency: Option<crate::boot_summary::VramResidencySummary>,
    pub(crate) shadow_ownership: Option<crate::boot_summary::ShadowOwnershipSummary>,
}

const fn merge_rebar_allocator_summaries(
    pre: RebarAllocatorSummary,
    post: RebarAllocatorSummary,
) -> RebarAllocatorSummary {
    const fn max_u64(a: u64, b: u64) -> u64 {
        if a >= b { a } else { b }
    }
    RebarAllocatorSummary {
        enabled: pre.enabled || post.enabled,
        mode: if post.enabled { post.mode } else { pre.mode },
        budget_bytes: max_u64(pre.budget_bytes, post.budget_bytes),
        attempts: max_u64(pre.attempts, post.attempts),
        allocs: max_u64(pre.allocs, post.allocs),
        bytes_allocated: max_u64(pre.bytes_allocated, post.bytes_allocated),
        live_bytes: if post.enabled {
            post.live_bytes
        } else {
            pre.live_bytes
        },
        peak_bytes: max_u64(pre.peak_bytes, post.peak_bytes),
        fallbacks_budget: max_u64(pre.fallbacks_budget, post.fallbacks_budget),
        fallbacks_headroom: max_u64(pre.fallbacks_headroom, post.fallbacks_headroom),
        fallbacks_va_ceiling: max_u64(pre.fallbacks_va_ceiling, post.fallbacks_va_ceiling),
        fallbacks_small: max_u64(pre.fallbacks_small, post.fallbacks_small),
        fallbacks_driver: max_u64(pre.fallbacks_driver, post.fallbacks_driver),
        retires: max_u64(pre.retires, post.retires),
        destroyed: max_u64(pre.destroyed, post.destroyed),
    }
}

/// Build a privacy-safe [`BootProbeSummary`] from a completed `--launch` GUI session using
/// pre-stop RT diagnostic snapshots (`rt_timestamps`, `bvh_telemetry`, `bvh_validation`) captured
/// strictly before `SessionHostGpu` revocation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_launch_probe_summary(
    timed_out: bool,
    timeout_ms: Option<u64>,
    elapsed_ms: u64,
    runtime_state: &RuntimeState,
    telemetry: &LaunchSessionTelemetry,
    trace_hle: bool,
    recent_calls_retained: usize,
    frames_presented: u64,
    nonblack_outcome: &FirstNonBlackFrameDumpOutcome,
    late_outcome: &LateFrameDumpOutcome,
    gpu_milestones: BootGpuMilestonesSummary,
    host_resources: Option<HostResourcesSummary>,
    fssm_shader_compilation: FssmShaderCompilationSummary,
    upload_flush: UploadFlushSummary,
    resource_memory_profile: ResourceMemoryProfileSummary,
    execute_indirect: ExecuteIndirectSummary,
    xbox_cmdlist_ext_slots: Vec<XboxExtSlotSummary>,
    dstorage: DStorageSummary,
    time_to_first_3d: Option<TimeToFirst3dSummary>,
    phase_timers: Option<PhaseTimersSummary>,
    frame_time_stats: Option<crate::boot_summary::FrameTimeStatsSummary>,
    rt_diagnostics: PreStopRtDiagnostics,
    rebar_telemetry: PreStopRebarTelemetry,
) -> BootProbeSummary {
    let status = if timed_out {
        BootProbeStatus::Timeout
    } else if telemetry.faulted {
        BootProbeStatus::Faulted
    } else if matches!(
        runtime_state,
        RuntimeState::Failed(_) | RuntimeState::Diagnostics(_)
    ) {
        BootProbeStatus::Error
    } else {
        BootProbeStatus::Exited
    };
    let gpu_runtime = if telemetry.gpu_initialized {
        GpuRuntimeKind::Vulkan13
    } else {
        GpuRuntimeKind::Unknown
    };
    BootProbeSummary {
        schema_version: BOOT_SUMMARY_SCHEMA_VERSION,
        stage: BootStage::Entry,
        status,
        exit_code: telemetry.exit_code,
        timeout_ms: timeout_ms.unwrap_or(0),
        elapsed_ms,
        entry: telemetry.resolved_entry.clone(),
        gpu_runtime,
        faults: telemetry.faults,
        hle: BootHleSummary {
            trace_requested: trace_hle,
            recent_calls_retained,
        },
        d3d12: BootD3d12Summary {
            trace_enabled: std::env::var_os(crate::boot_summary::D3D12_TRACE_ENV).is_some(),
        },
        frames_presented: frames_presented
            .max(nonblack_outcome.frames_presented)
            .max(late_outcome.frames_presented),
        first_frame_dumped: false,
        first_frame_dimensions: None,
        first_nonblack_frame_dumped: nonblack_outcome.first_nonblack_frame_dumped,
        first_nonblack_frame_dimensions: nonblack_outcome.first_nonblack_frame_dimensions,
        first_nonblack_frame_index: nonblack_outcome.first_nonblack_frame_index,
        last_frame_dumped: late_outcome.last_frame_dumped,
        last_frame_dimensions: late_outcome.last_frame_dimensions,
        last_frame_index: late_outcome.last_frame_index,
        frame_at_dumps: late_outcome.summary_entries(),
        gpu_milestones,
        host_resources,
        fssm_shader_compilation,
        upload_flush,
        resource_memory_profile,
        execute_indirect,
        same_root_signature_sets: Some(crate::boot_summary::SameRootSignatureSetsSummary::capture()),
        direct_mesh_dispatch: Some(crate::boot_summary::DirectMeshDispatchSummary::capture()),
        guest_cpu: Some(crate::boot_summary::GuestCpuSummary::capture()),
        console_model: Some(crate::boot_summary::ConsoleModelSummary::from_report(
            telemetry
                .console_model
                .unwrap_or_else(nyxia_hle::console_model::report),
        )),
        xbox_cmdlist_ext_slots,
        dstorage,
        pipeline_cache: telemetry.pipeline_cache_summary.clone(),
        shader_cache: telemetry.shader_cache_summary.clone(),
        vk_pipeline_feedback: telemetry.vk_pipeline_feedback,
        time_to_first_3d,
        phase_timers,
        rt_timestamps: rt_diagnostics.rt_timestamps,
        bvh_telemetry: rt_diagnostics.bvh_telemetry,
        bvh_validation: rt_diagnostics.bvh_validation,
        bvh_traversal_validate: rt_diagnostics.bvh_traversal_validate,
        frame_time_stats,
        rebar_allocator: rebar_telemetry.rebar_allocator,
        rebar_d3d12: rebar_telemetry.rebar_d3d12,
        shadow_slabs_by_origin: rebar_telemetry.shadow_slabs_by_origin,
        vram_residency: rebar_telemetry.vram_residency,
        shadow_ownership: rebar_telemetry.shadow_ownership,
        pso_lead_time: rt_diagnostics.pso_lead_time,
        memory_ledger: None,
        frame_cost: None,
    }
}

/// Bounded wait for in-flight cache saves during `--launch` close/timeout teardown.
///
/// `CacheSaverSlots::flush_and_wait` returns immediately via condvar once any active teardown
/// owner and in-flight flushes complete, so small or fast saves exit without waiting for this full
/// budget. The larger bound allows multi-GiB `VkPipelineCache` writes (including pre-flush GPU
/// handle reclamation and atomic `sync_all()` persistence) to finish cleanly instead of abandoning
/// them mid-write on CLI exit (at the explicit tradeoff that a stuck flush delays exit by up to
/// 120 seconds).
pub(crate) const CLI_LAUNCH_CACHE_FLUSH_TIMEOUT: Duration = Duration::from_secs(120);

/// Wait for the caches of a stopped session to reach the disk, and say so if they did not. A save
/// that is cut off leaves the previous file, never half of one.
pub(crate) fn flush_caches_before_exit(session: &crate::runtime::LaunchSession) {
    if !session.flush_caches(CLI_LAUNCH_CACHE_FLUSH_TIMEOUT) {
        eprintln!(
            "[nyxia-app] teardown: the caches were not flushed after {} s; the files keep their \
             last complete save",
            CLI_LAUNCH_CACHE_FLUSH_TIMEOUT.as_secs()
        );
    }
}

struct PreStopLaunchSnapshot {
    delta_upload_flush: nyxia_d3d12::trace::UploadFlushSnapshot,
    delta_resource_memory_profile: nyxia_d3d12::trace::ResourceMemoryProfileSnapshot,
    delta_execute_indirect: nyxia_d3d12::trace::ExecuteIndirectTelemetrySnapshot,
    delta_xbox_ext_slots: Vec<nyxia_d3d12::cmdlist::XboxExtSlotStat>,
    delta_dstorage: nyxia_hle::dstorage::DStorageTelemetrySnapshot,
    elapsed_ms: u64,
    milestones: BootGpuMilestonesSummary,
    fssm: FssmShaderCompilationSummary,
    time_to_first_3d: TimeToFirst3dSummary,
    phase_timers: PhaseTimersSummary,
    rt_diagnostics: PreStopRtDiagnostics,
    rebar_allocator: RebarAllocatorSummary,
    rebar_d3d12: RebarD3d12Summary,
    shadow_slabs_by_origin: ShadowSlabsByOriginSummary,
    shadow_ownership: crate::boot_summary::ShadowOwnershipSummary,
    inline_textures: crate::boot_summary::InlineTextureResidencySummary,
    veh_faults: crate::boot_summary::BootFaultSummary,
    frame_time_stats: Option<crate::boot_summary::FrameTimeStatsSummary>,
    recent_calls_retained: usize,
}

fn snapshot_pre_stop_launch_metrics_with(
    cli_state: &CliLaunchState,
    started_at: std::time::Instant,
    time_to_first_3d: TimeToFirst3dSummary,
    phase_timers: PhaseTimersSummary,
    rebar_allocator: RebarAllocatorSummary,
) -> PreStopLaunchSnapshot {
    snapshot_launch_metrics(
        cli_state,
        started_at,
        time_to_first_3d,
        phase_timers,
        rebar_allocator,
        true,
    )
}

fn snapshot_launch_metrics(
    cli_state: &CliLaunchState,
    started_at: std::time::Instant,
    time_to_first_3d: TimeToFirst3dSummary,
    phase_timers: PhaseTimersSummary,
    rebar_allocator: RebarAllocatorSummary,
    read_gpu_counters: bool,
) -> PreStopLaunchSnapshot {
    let delta_upload_flush = nyxia_d3d12::trace::snapshot_upload_flush_stats()
        .saturating_sub(cli_state.baseline_upload_flush);
    let delta_resource_memory_profile = nyxia_d3d12::trace::resource_memory_profile_snapshot()
        .saturating_sub(cli_state.baseline_resource_memory_profile);
    let delta_execute_indirect = nyxia_d3d12::trace::snapshot_execute_indirect_telemetry()
        .saturating_sub(cli_state.baseline_execute_indirect);
    let after_xbox_ext_slots = nyxia_d3d12::cmdlist::snapshot_xbox_cmdlist_ext_slot_stats();
    let delta_xbox_ext_slots =
        xbox_ext_slot_stats_delta(&after_xbox_ext_slots, &cli_state.baseline_xbox_ext_slots);
    let after_dstorage = nyxia_hle::dstorage::dstorage_telemetry_snapshot();
    let delta_dstorage = dstorage_telemetry_delta(&after_dstorage, &cli_state.baseline_dstorage);
    let after_d3d12_telemetry = nyxia_d3d12::trace::snapshot_global_d3d12_telemetry_summary();
    let rebar_d3d12 = RebarD3d12Summary::delta(
        after_d3d12_telemetry.rebar,
        cli_state.baseline_d3d12_telemetry.rebar,
    );
    let shadow_slabs_by_origin = ShadowSlabsByOriginSummary::from_snapshot(
        after_d3d12_telemetry
            .shadow_slabs_by_origin
            .saturating_sub(cli_state.baseline_d3d12_telemetry.shadow_slabs_by_origin),
    );
    let shadow_ownership = crate::boot_summary::ShadowOwnershipSummary::from_snapshot(
        nyxia_d3d12::snapshot_global_shadow_ownership_telemetry()
            .saturating_sub(cli_state.baseline_shadow_ownership),
    );
    let inline_textures = crate::boot_summary::InlineTextureResidencySummary::from_snapshot(
        after_d3d12_telemetry
            .inline_textures
            .delta_since(cli_state.baseline_d3d12_telemetry.inline_textures),
    );
    let elapsed_ms = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
    let milestones = milestones_summary_from_snapshot(
        snapshot_gpu_execution_milestones().saturating_sub(cli_state.baseline_milestones),
    );
    let fssm = fssm_summary_delta(fssm_emit_counters(), cli_state.baseline_fssm);
    let rt_diagnostics = if cli_state.probe_summary_json.is_some() {
        snapshot_pre_stop_rt_diagnostics(read_gpu_counters)
    } else {
        PreStopRtDiagnostics::default()
    };
    let veh_faults = crate::runtime::LaunchSession::live_veh_faults_snapshot();
    let frame_time_stats = cli_state.frame_time_tracker.as_ref().map(|t| t.snapshot());
    let recent_calls_retained = nyxia_hle::recent_hle_calls(usize::MAX).len();
    PreStopLaunchSnapshot {
        delta_upload_flush,
        delta_resource_memory_profile,
        delta_execute_indirect,
        delta_xbox_ext_slots,
        delta_dstorage,
        elapsed_ms,
        milestones,
        fssm,
        time_to_first_3d,
        phase_timers,
        rt_diagnostics,
        rebar_allocator,
        rebar_d3d12,
        shadow_slabs_by_origin,
        shadow_ownership,
        inline_textures,
        veh_faults,
        frame_time_stats,
        recent_calls_retained,
    }
}

fn snapshot_pre_stop_launch_metrics(
    session: &crate::runtime::LaunchSession,
    cli_state: &CliLaunchState,
) -> PreStopLaunchSnapshot {
    snapshot_pre_stop_launch_metrics_with(
        cli_state,
        session.session_started_at(),
        session.time_to_first_3d_snapshot(),
        session.phase_timers_delta(),
        session.rebar_allocator_summary(),
    )
}

/// What the summary says beyond the pre-stop snapshot.
struct LaunchEnd<'a> {
    timed_out: bool,
    runtime_state: &'a RuntimeState,
    host_resources: Option<HostResourcesSummary>,
    nonblack_outcome: &'a FirstNonBlackFrameDumpOutcome,
    late_outcome: &'a LateFrameDumpOutcome,
    rebar_telemetry: PreStopRebarTelemetry,
    snapshot: SummarySnapshot,
}

fn compose_launch_summary(
    session: &crate::runtime::LaunchSession,
    cli_state: &CliLaunchState,
    pre: &PreStopLaunchSnapshot,
    end: LaunchEnd<'_>,
) -> BootProbeSummary {
    // Read post-flush telemetry and merge both pre-stop and post-teardown live VEH fault counts
    // element-wise via `.max(...)` so cache summaries capture post-flush saves while
    // timed-out/stalled sessions never lose live `[nyxia-veh]` fault counts.
    let mut telemetry = session.telemetry_snapshot_with_live_faults();
    telemetry.faults =
        crate::runtime::LaunchSession::merge_veh_faults(telemetry.faults, pre.veh_faults);
    let mut summary = build_launch_probe_summary(
        end.timed_out,
        cli_state.timeout_ms,
        pre.elapsed_ms,
        end.runtime_state,
        &telemetry,
        cli_state.trace_hle,
        pre.recent_calls_retained,
        session.frame_sink.frame_count(),
        end.nonblack_outcome,
        end.late_outcome,
        pre.milestones.clone(),
        end.host_resources,
        pre.fssm.clone(),
        upload_flush_summary_from_snapshot(pre.delta_upload_flush),
        ResourceMemoryProfileSummary::from_snapshot(pre.delta_resource_memory_profile),
        ExecuteIndirectSummary::from_snapshot(pre.delta_execute_indirect),
        xbox_ext_slot_summaries_from_stats(&pre.delta_xbox_ext_slots),
        DStorageSummary::from_snapshot(&pre.delta_dstorage),
        Some(pre.time_to_first_3d.clone()),
        Some(pre.phase_timers.clone()),
        pre.frame_time_stats.clone(),
        pre.rt_diagnostics.clone(),
        end.rebar_telemetry,
    );
    summary.memory_ledger = session.memory_ledger_summary();
    summary.frame_cost = FrameCostSummary::capture(end.snapshot);
    summary
}

/// Which running summary to write now, if any: one at once when the GPU is first lost, else one
/// per interval.
fn running_summary_due(
    since_last: Duration,
    device_lost: bool,
    fault_written: bool,
) -> Option<SummarySnapshot> {
    if device_lost && !fault_written {
        Some(SummarySnapshot::GpuFault)
    } else if since_last >= RUNNING_SUMMARY_INTERVAL {
        Some(SummarySnapshot::Periodic)
    } else {
        None
    }
}

/// Rewrite `--probe-summary-json` while the session runs: every
/// [`RUNNING_SUMMARY_INTERVAL`], and at once when the GPU is first reported lost. The write is
/// atomic, and the final write replaces it. Nothing here waits for the GPU.
pub(crate) fn write_running_launch_summary(win: &mut TitleWindowSession) {
    if let Some(cli_state) = win.launch_cli.as_mut() {
        write_running_summary(
            &win.session,
            cli_state,
            nyxia_d3d12::frame_cost::device_lost(),
        );
    }
}

pub(crate) fn write_running_summary(
    session: &crate::runtime::LaunchSession,
    cli_state: &mut CliLaunchState,
    device_lost: bool,
) {
    if cli_state.finalized {
        return;
    }
    let Some(summary_path) = cli_state.probe_summary_json.clone() else {
        return;
    };
    let Some(snapshot) = running_summary_due(
        cli_state.running_summary_at.elapsed(),
        device_lost,
        cli_state.fault_summary_written,
    ) else {
        return;
    };
    cli_state.running_summary_at = Instant::now();
    cli_state.fault_summary_written |= snapshot == SummarySnapshot::GpuFault;

    let runtime_state = session
        .state
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    let raw_host_stats = session.resource_stats();
    let buffer_residency = raw_host_stats
        .map(crate::boot_summary::BufferResidencySummary::from_host_stats)
        .unwrap_or_default();
    let pre = snapshot_launch_metrics(
        cli_state,
        session.session_started_at(),
        session.time_to_first_3d_snapshot(),
        session.phase_timers_delta(),
        session.rebar_allocator_summary(),
        false,
    );
    let frames_presented = session.frame_sink.frame_count();
    let nonblack_outcome = FirstNonBlackFrameDumpOutcome {
        frames_presented,
        ..FirstNonBlackFrameDumpOutcome::default()
    };
    let late_outcome = LateFrameDumpOutcome {
        frames_presented,
        ..LateFrameDumpOutcome::default()
    };
    let mut summary = compose_launch_summary(
        session,
        cli_state,
        &pre,
        LaunchEnd {
            timed_out: false,
            runtime_state: &runtime_state,
            host_resources: raw_host_stats.map(host_resources_summary_from_stats),
            nonblack_outcome: &nonblack_outcome,
            late_outcome: &late_outcome,
            rebar_telemetry: PreStopRebarTelemetry {
                rebar_allocator: Some(pre.rebar_allocator),
                rebar_d3d12: Some(pre.rebar_d3d12),
                shadow_slabs_by_origin: Some(pre.shadow_slabs_by_origin),
                vram_residency: Some(crate::boot_summary::VramResidencySummary {
                    inline_textures: pre.inline_textures,
                    buffer_residency,
                }),
                shadow_ownership: Some(pre.shadow_ownership),
            },
            snapshot,
        },
    );
    // A recovered fault does not end the session; `faults` still counts it.
    if matches!(
        runtime_state,
        RuntimeState::Starting | RuntimeState::Running { .. }
    ) {
        summary.status = BootProbeStatus::Running;
    }
    if write_summary_json(&summary_path, &summary).is_err() {
        eprintln!("[nyxia-launch] warning: failed to write the running --probe-summary-json");
    }
}

/// Idempotently stop a `--launch` session, flush caches and readbacks, finalize requested PNG
/// dumps, and write `--probe-summary-json` when configured.
///
/// Safe to invoke from window close, `Shift+Tab -> Return to library`, `--timeout-ms` expiry,
/// an exit-after-capture request, or `NyxiaApp::drop`; subsequent calls on an already-finalized
/// session are no-ops.
pub(crate) fn finalize_cli_launch_on_close(win: &mut TitleWindowSession, timed_out: bool) {
    let Some(cli_state) = win.launch_cli.as_mut() else {
        win.session.stop();
        return;
    };
    if cli_state.finalized {
        return;
    }
    cli_state.finalized = true;
    if let Some(view) = cli_state.debug_view.as_ref() {
        view.mark_shutting_down();
    }

    let runtime_state = win
        .session
        .state
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    let raw_host_stats = win.session.resource_stats();
    let host_resources = raw_host_stats.map(host_resources_summary_from_stats);
    let buffer_residency = raw_host_stats
        .map(crate::boot_summary::BufferResidencySummary::from_host_stats)
        .unwrap_or_default();

    // Stop new presents and drain completed async readbacks before revoking the host GPU.
    win.session.frame_sink.request_stop();
    win.session.frame_sink.flush_pending_readbacks();

    // Snapshot GPU milestones, Wave67 deltas, and timing metrics strictly BEFORE
    // `win.session.stop()` revokes `SessionHostGpu`.
    let d3d12_trace_enabled = nyxia_d3d12::trace::d3d12_trace_enabled();
    let hle_trace_enabled = cli_state.trace_hle || nyxia_hle::hle_trace_stderr_enabled();
    let has_rebar = win.session.has_rebar_allocator();
    let pre_stop_snapshot = (cli_state.probe_summary_json.is_some()
        || d3d12_trace_enabled
        || hle_trace_enabled
        || has_rebar)
        .then(|| snapshot_pre_stop_launch_metrics(&win.session, cli_state));

    win.session.stop();
    // A guest in a quiet exit goes on running, so then only the host and the caches are waited
    // for, which the flush does.
    if !win.session.frame_sink.is_exit_requested()
        && !win.session.wait_for_teardown(Duration::from_secs(5))
    {
        eprintln!("[nyxia-app] teardown: not finished after 5 s, going on");
    }
    flush_caches_before_exit(&win.session);

    let nonblack_outcome = if let Some(mut dumper) = cli_state.nonblack_dumper.take() {
        let mut res = dumper.finish();
        if res.error.is_none() {
            res.error = cli_state.nonblack_spawn_error.clone();
        }
        res
    } else {
        FirstNonBlackFrameDumpOutcome {
            frames_presented: win.session.frame_sink.frame_count(),
            error: cli_state.nonblack_spawn_error.clone(),
            ..FirstNonBlackFrameDumpOutcome::default()
        }
    };
    if let Some(err) = &nonblack_outcome.error {
        eprintln!("[nyxia-launch] warning: {err}");
    }

    let late_outcome = if let Some(mut dumper) = cli_state.late_dumper.take() {
        dumper.finish()
    } else {
        LateFrameDumpOutcome {
            frames_presented: win.session.frame_sink.frame_count(),
            last_frame_error: cli_state.late_spawn_error.clone(),
            ..LateFrameDumpOutcome::default()
        }
    };
    if let Some(err) = &late_outcome.last_frame_error {
        eprintln!("[nyxia-launch] warning: {err}");
    }
    for entry in &late_outcome.frame_at {
        if let Some(err) = &entry.error {
            eprintln!(
                "[nyxia-launch] warning: --dump-frame-at target={} failed: {err}",
                entry.target_frame
            );
        }
    }

    if let Some(pre) = pre_stop_snapshot {
        let post_rebar = win.session.rebar_allocator_summary();
        let final_rebar_allocator = if post_rebar.enabled {
            merge_rebar_allocator_summaries(pre.rebar_allocator, post_rebar)
        } else {
            pre.rebar_allocator
        };
        let rebar_telemetry = PreStopRebarTelemetry {
            rebar_allocator: Some(final_rebar_allocator),
            rebar_d3d12: Some(pre.rebar_d3d12),
            shadow_slabs_by_origin: Some(pre.shadow_slabs_by_origin),
            vram_residency: Some(crate::boot_summary::VramResidencySummary {
                inline_textures: pre.inline_textures,
                buffer_residency,
            }),
            shadow_ownership: Some(pre.shadow_ownership),
        };
        if let Some(summary_path) = cli_state.probe_summary_json.as_deref() {
            let summary = compose_launch_summary(
                &win.session,
                cli_state,
                &pre,
                LaunchEnd {
                    timed_out,
                    runtime_state: &runtime_state,
                    host_resources,
                    nonblack_outcome: &nonblack_outcome,
                    late_outcome: &late_outcome,
                    rebar_telemetry,
                    snapshot: SummarySnapshot::Final,
                },
            );
            if write_summary_json(summary_path, &summary).is_err() {
                eprintln!("[nyxia-launch] warning: failed to write --probe-summary-json");
            }
        }

        let stderr_telemetry = Wave67StderrTelemetry {
            upload_flush: pre.delta_upload_flush,
            resource_memory_profile: pre.delta_resource_memory_profile,
            execute_indirect: pre.delta_execute_indirect,
            xbox_ext_slots: pre.delta_xbox_ext_slots,
            dstorage: pre.delta_dstorage,
        };
        emit_xbox_pre_heaps_slot_calls(pre.milestones.xbox_pre_heaps_slot_calls);
        emit_wave67_telemetry_stderr(&stderr_telemetry, d3d12_trace_enabled, hle_trace_enabled);
        emit_rebar_telemetry_stderr(
            rebar_telemetry.rebar_allocator,
            rebar_telemetry.rebar_d3d12,
            rebar_telemetry.shadow_slabs_by_origin,
            d3d12_trace_enabled,
        );
        emit_xmem_flags_stderr(
            nyxia_hle::xmem_virtual_alloc_stats().saturating_sub(cli_state.baseline_xmem_flags),
            rebar_telemetry.rebar_allocator,
            rebar_telemetry.shadow_slabs_by_origin,
            d3d12_trace_enabled,
        );
    }

    if let Some(mut server) = cli_state.debug_server.take() {
        server.stop();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use gantry_host_api::HostGpu;
    use gantry_host_api::mock::MockHost;

    use super::*;

    static LAUNCH_PRE_STOP_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn pre_stop_snapshot_isolates_milestones_from_post_stop_mutations_while_keeping_post_flush_telemetry()
     {
        let _lock = LAUNCH_PRE_STOP_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let frame_sink = Arc::new(nyxia_d3d12::FrameSink::new());
        let req = LaunchRequest {
            path: PathBuf::from("dummy.xex"),
            entry: None,
            device: None,
            validation: false,
            fullscreen: false,
            timeout_ms: Some(1000),
            trace_hle: false,
            probe_summary_json: Some(PathBuf::from("summary.json")),
            dump_first_nonblack_frame: None,
            dump_last_frame: None,
            dump_frame_at: Vec::new(),
            debug_channel: None,
        };
        let cli_state = CliLaunchState::from_request(&req, Arc::clone(&frame_sink));
        let started_at = std::time::Instant::now() - Duration::from_millis(25);
        let pre_t3d = TimeToFirst3dSummary {
            first_presented_frame_ms: Some(12),
            ..TimeToFirst3dSummary::default()
        };
        let pre_phases = PhaseTimersSummary::default();

        nyxia_d3d12::trace::record_completed_gpu_submission();
        let pre = snapshot_pre_stop_launch_metrics_with(
            &cli_state,
            started_at,
            pre_t3d.clone(),
            pre_phases,
            RebarAllocatorSummary::disabled(),
        );
        let captured_completed = pre.milestones.completed_gpu_submissions;
        assert!(captured_completed >= 1);
        assert!(pre.elapsed_ms >= 20);
        assert_eq!(pre.time_to_first_3d.first_presented_frame_ms, Some(12));

        // Simulate post-stop / teardown activity occurring after snapshot capture.
        nyxia_d3d12::trace::record_completed_gpu_submission();
        let post_flush_telemetry = LaunchSessionTelemetry {
            shader_cache_summary: Some(crate::boot_summary::ShaderCacheSummary {
                load_outcome: "disabled".to_string(),
                loaded_compiled: 0,
                loaded_exceeded_budget: 0,
                loaded_failed: 0,
                loaded_by_bucket: [0; nyxia_d3d12::TRANSLATOR_BUCKET_COUNT],
                dropped_by_bucket: [0; nyxia_d3d12::TRANSLATOR_BUCKET_COUNT],
                hits: 0,
                misses: 0,
                negative_hits: 0,
                budget_hits: 0,
                saved: true,
                saved_entries: 7,
                saved_bytes: 128,
            }),
            ..LaunchSessionTelemetry::default()
        };
        let summary = build_launch_probe_summary(
            false,
            cli_state.timeout_ms,
            pre.elapsed_ms,
            &RuntimeState::Stopped,
            &post_flush_telemetry,
            cli_state.trace_hle,
            pre.recent_calls_retained,
            0,
            &FirstNonBlackFrameDumpOutcome::default(),
            &LateFrameDumpOutcome::default(),
            pre.milestones,
            None,
            pre.fssm,
            upload_flush_summary_from_snapshot(pre.delta_upload_flush),
            ResourceMemoryProfileSummary::from_snapshot(pre.delta_resource_memory_profile),
            ExecuteIndirectSummary::from_snapshot(pre.delta_execute_indirect),
            xbox_ext_slot_summaries_from_stats(&pre.delta_xbox_ext_slots),
            DStorageSummary::from_snapshot(&pre.delta_dstorage),
            Some(pre.time_to_first_3d),
            Some(pre.phase_timers),
            pre.frame_time_stats,
            pre.rt_diagnostics,
            PreStopRebarTelemetry {
                rebar_allocator: Some(pre.rebar_allocator),
                rebar_d3d12: Some(pre.rebar_d3d12),
                shadow_slabs_by_origin: Some(pre.shadow_slabs_by_origin),
                vram_residency: None,
                shadow_ownership: Some(pre.shadow_ownership),
            },
        );
        assert_eq!(
            summary.gpu_milestones.completed_gpu_submissions, captured_completed,
            "summary must retain pre-stop milestone snapshot"
        );
        assert_eq!(
            summary.shader_cache.as_ref().map(|s| s.saved_entries),
            Some(7),
            "summary must preserve post-flush telemetry cache outcome"
        );
    }

    #[test]
    fn pre_stop_snapshot_preserves_bvh_telemetry_rt_timestamps_and_bvh_validation_across_host_revocation()
     {
        let _lock = LAUNCH_PRE_STOP_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let frame_sink = Arc::new(nyxia_d3d12::FrameSink::new());
        let req = LaunchRequest {
            path: PathBuf::from("dummy.xex"),
            entry: None,
            device: None,
            validation: false,
            fullscreen: false,
            timeout_ms: Some(1000),
            trace_hle: false,
            probe_summary_json: Some(PathBuf::from("summary.json")),
            dump_first_nonblack_frame: None,
            dump_last_frame: None,
            dump_frame_at: Vec::new(),
            debug_channel: None,
        };
        let cli_state = CliLaunchState::from_request(&req, Arc::clone(&frame_sink));

        // Allocate a live device-scoped BvhTelemetryBuffer behind a revocable SessionHostGpu.
        let session_host = Arc::new(nyxia_d3d12::SessionHostGpu::new(Arc::new(MockHost::new())));
        let bvh_buf =
            nyxia_d3d12::BvhTelemetryBuffer::new(Arc::clone(&session_host) as Arc<dyn HostGpu>);
        assert!(
            bvh_buf.ensure_bda(true).is_some(),
            "MockHost must allocate BvhTelemetryBuffer pre-stop"
        );

        let pre = snapshot_pre_stop_launch_metrics_with(
            &cli_state,
            std::time::Instant::now(),
            TimeToFirst3dSummary::default(),
            PhaseTimersSummary::default(),
            RebarAllocatorSummary::disabled(),
        );
        assert!(
            pre.rt_diagnostics.bvh_telemetry.is_some(),
            "pre-stop snapshot must capture live bvh_telemetry before SessionHostGpu revocation"
        );

        // Revoke SessionHostGpu exactly like `win.session.stop()` does on `--launch` exit/timeout.
        session_host.shutdown_quiesce(false);
        assert!(
            nyxia_d3d12::snapshot_global_bvh_telemetry().is_none(),
            "post-stop readback fails once SessionHostGpu is revoked"
        );
        drop(bvh_buf);

        // Also verify explicit non-empty pre-stop RT diagnostics survive post-stop session resets.
        let expected_rt = PreStopRtDiagnostics {
            rt_timestamps: Some(crate::boot_summary::RtTimestampsSummary {
                builder_dispatches: 3,
                traversal_dispatches: 9,
                ..Default::default()
            }),
            bvh_telemetry: Some(crate::boot_summary::BvhTelemetrySummary {
                box16_tests: 42,
                box32_tests: 7,
                tri_tests: 128,
                tri_hits: 19,
                box_hits: 31,
                invalid_nodes: 2,
                tri_bad_or_degenerate: 5,
                translate_invalid_nodes: 1,
                ..Default::default()
            }),
            bvh_validation: Some(crate::boot_summary::BvhValidationSummary {
                subranges_checked: 4,
                mutated_bytes: 512,
                populated_granules: 8,
                valid_child_ptrs: 12,
                ..Default::default()
            }),
            bvh_traversal_validate: Some(crate::boot_summary::BvhTraversalValidateSummary {
                tlas_roots_inspected: 1,
                blas_reachable_tri_nodes: 3,
                ..Default::default()
            }),
            pso_lead_time: None,
        };
        nyxia_d3d12::begin_rt_timestamps_session();
        nyxia_d3d12::begin_bvh_validation_session();
        nyxia_d3d12::begin_bvh_telemetry_session();
        nyxia_d3d12::begin_pso_lead_time_session();

        let summary = build_launch_probe_summary(
            true,
            cli_state.timeout_ms,
            pre.elapsed_ms,
            &RuntimeState::Stopped,
            &LaunchSessionTelemetry::default(),
            false,
            0,
            0,
            &FirstNonBlackFrameDumpOutcome::default(),
            &LateFrameDumpOutcome::default(),
            pre.milestones,
            None,
            pre.fssm,
            upload_flush_summary_from_snapshot(pre.delta_upload_flush),
            ResourceMemoryProfileSummary::from_snapshot(pre.delta_resource_memory_profile),
            ExecuteIndirectSummary::from_snapshot(pre.delta_execute_indirect),
            xbox_ext_slot_summaries_from_stats(&pre.delta_xbox_ext_slots),
            DStorageSummary::from_snapshot(&pre.delta_dstorage),
            Some(pre.time_to_first_3d),
            Some(pre.phase_timers),
            pre.frame_time_stats,
            expected_rt.clone(),
            PreStopRebarTelemetry {
                rebar_allocator: Some(pre.rebar_allocator),
                rebar_d3d12: Some(pre.rebar_d3d12),
                shadow_slabs_by_origin: Some(pre.shadow_slabs_by_origin),
                vram_residency: None,
                shadow_ownership: Some(pre.shadow_ownership),
            },
        );
        assert_eq!(summary.rt_timestamps, expected_rt.rt_timestamps);
        assert_eq!(summary.bvh_telemetry, expected_rt.bvh_telemetry);
        assert_eq!(summary.bvh_validation, expected_rt.bvh_validation);
        assert_eq!(
            summary.bvh_traversal_validate,
            expected_rt.bvh_traversal_validate
        );
    }

    #[test]
    fn a_running_session_leaves_a_summary_at_once_on_device_loss_and_not_after_the_final_one() {
        let _lock = LAUNCH_PRE_STOP_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let dir =
            std::env::temp_dir().join(format!("nyxia-running-summary-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("summary.json");
        let session = crate::runtime::tests::empty_test_launch_session();
        let req = LaunchRequest {
            path: PathBuf::from("dummy.xex"),
            entry: None,
            device: None,
            validation: false,
            fullscreen: false,
            timeout_ms: None,
            trace_hle: false,
            probe_summary_json: Some(path.clone()),
            dump_first_nonblack_frame: None,
            dump_last_frame: None,
            dump_frame_at: Vec::new(),
            debug_channel: None,
        };
        let mut cli = CliLaunchState::from_request(&req, Arc::clone(&session.frame_sink));

        // A guest thread faulted and was recovered; the session goes on.
        *session.state.lock().expect("state") = RuntimeState::Running {
            adapter_name: String::new(),
        };
        session.telemetry.lock().expect("telemetry").faulted = true;

        write_running_summary(&session, &mut cli, false);
        assert!(!path.exists(), "not due yet");

        write_running_summary(&session, &mut cli, true);
        let text = std::fs::read_to_string(&path).expect("written at once");
        let value: serde_json::Value = serde_json::from_str(&text).expect("json");
        assert_eq!(value["status"], "RUNNING");
        assert!(value["gpu_milestones"].is_object(), "{value}");

        std::fs::remove_file(&path).expect("remove");
        write_running_summary(&session, &mut cli, true);
        assert!(!path.exists(), "one fault summary");

        // A session that did end keeps its own status until the final summary.
        *session.state.lock().expect("state") = RuntimeState::Failed("no device".to_owned());
        session.telemetry.lock().expect("telemetry").faulted = false;
        cli.running_summary_at = Instant::now() - RUNNING_SUMMARY_INTERVAL;
        write_running_summary(&session, &mut cli, false);
        let text = std::fs::read_to_string(&path).expect("periodic");
        let value: serde_json::Value = serde_json::from_str(&text).expect("json");
        assert_eq!(value["status"], "ERROR");
        std::fs::remove_file(&path).expect("remove");

        cli.finalized = true;
        cli.running_summary_at = Instant::now() - RUNNING_SUMMARY_INTERVAL;
        write_running_summary(&session, &mut cli, false);
        assert!(!path.exists(), "the final summary is not overwritten");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_running_summary_is_due_by_interval_and_once_on_device_loss() {
        let soon = Duration::from_secs(1);
        assert_eq!(running_summary_due(soon, false, false), None);
        assert_eq!(
            running_summary_due(RUNNING_SUMMARY_INTERVAL, false, false),
            Some(SummarySnapshot::Periodic)
        );
        assert_eq!(
            running_summary_due(soon, true, false),
            Some(SummarySnapshot::GpuFault)
        );
        assert_eq!(running_summary_due(soon, true, true), None);
        assert_eq!(
            running_summary_due(RUNNING_SUMMARY_INTERVAL, true, true),
            Some(SummarySnapshot::Periodic)
        );
    }

    #[test]
    fn timed_out_launch_summary_merges_live_veh_faults_with_zero_stored_faults() {
        let mut telemetry = LaunchSessionTelemetry {
            resolved_entry: Some("bin/app.exe".to_string()),
            exit_code: None,
            faulted: false,
            gpu_initialized: true,
            faults: crate::boot_summary::BootFaultSummary::default(),
            ..LaunchSessionTelemetry::default()
        };
        let pre_stop_live_faults = crate::boot_summary::BootFaultSummary {
            host_fault_logs: 1,
            guest_faults: 3,
            guest_breakpoints: 2,
        };
        telemetry.faults =
            crate::runtime::LaunchSession::merge_veh_faults(telemetry.faults, pre_stop_live_faults);
        let summary = build_launch_probe_summary(
            true,
            Some(5000),
            5005,
            &RuntimeState::Running {
                adapter_name: "MockGPU".to_string(),
            },
            &telemetry,
            false,
            0,
            0,
            &FirstNonBlackFrameDumpOutcome::default(),
            &LateFrameDumpOutcome::default(),
            BootGpuMilestonesSummary::default(),
            None,
            FssmShaderCompilationSummary::default(),
            UploadFlushSummary::default(),
            ResourceMemoryProfileSummary::default(),
            ExecuteIndirectSummary::default(),
            Vec::new(),
            DStorageSummary::default(),
            None,
            None,
            None,
            PreStopRtDiagnostics::default(),
            PreStopRebarTelemetry::default(),
        );
        assert_eq!(summary.status, BootProbeStatus::Timeout);
        assert_eq!(summary.exit_code, None);
        assert_eq!(summary.faults, pre_stop_live_faults);
    }

    #[test]
    fn launch_summary_populates_rebar_allocator_d3d12_and_shadow_slabs_by_origin_json() {
        let _lock = LAUNCH_PRE_STOP_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let frame_sink = Arc::new(nyxia_d3d12::FrameSink::new());
        let req = LaunchRequest {
            path: PathBuf::from("dummy.xex"),
            entry: None,
            device: None,
            validation: false,
            fullscreen: false,
            timeout_ms: Some(1000),
            trace_hle: false,
            probe_summary_json: Some(PathBuf::from("summary.json")),
            dump_first_nonblack_frame: None,
            dump_last_frame: None,
            dump_frame_at: Vec::new(),
            debug_channel: None,
        };
        let cli_state = CliLaunchState::from_request(&req, Arc::clone(&frame_sink));

        // Record D3D12 ReBAR and shadow-origin deltas after baseline capture.
        let rebar_counters = nyxia_d3d12::trace::RebarTelemetry::new();
        rebar_counters.record_uma_direct_hit();
        rebar_counters.record_placed_alias_hit();
        rebar_counters.record_shadow_bypass(3);
        rebar_counters.record_slab_registered(4 << 20);
        let origin_stats = nyxia_d3d12::trace::ShadowSlabOriginStats::new();
        origin_stats.record(
            nyxia_d3d12::exports::GuestAllocationOrigin::XMemVirtualAlloc,
            2 << 20,
        );

        let pre_alloc = RebarAllocatorSummary {
            enabled: true,
            mode: crate::boot_summary::RebarModeSummary::Graphics,
            budget_bytes: 4096 << 20,
            attempts: 5,
            allocs: 2,
            bytes_allocated: 4 << 20,
            live_bytes: 4 << 20,
            peak_bytes: 4 << 20,
            fallbacks_budget: 1,
            fallbacks_headroom: 0,
            fallbacks_va_ceiling: 0,
            fallbacks_small: 1,
            fallbacks_driver: 1,
            retires: 0,
            destroyed: 0,
        };
        let pre = snapshot_pre_stop_launch_metrics_with(
            &cli_state,
            std::time::Instant::now(),
            TimeToFirst3dSummary::default(),
            PhaseTimersSummary::default(),
            pre_alloc,
        );
        // Simulate teardown retiring and destroying one slab.
        let post_alloc = RebarAllocatorSummary {
            retires: 1,
            destroyed: 1,
            live_bytes: 2 << 20,
            ..pre_alloc
        };
        let merged_alloc = merge_rebar_allocator_summaries(pre.rebar_allocator, post_alloc);

        let summary = build_launch_probe_summary(
            true,
            cli_state.timeout_ms,
            pre.elapsed_ms,
            &RuntimeState::Stopped,
            &LaunchSessionTelemetry::default(),
            false,
            0,
            0,
            &FirstNonBlackFrameDumpOutcome::default(),
            &LateFrameDumpOutcome::default(),
            pre.milestones,
            None,
            pre.fssm,
            upload_flush_summary_from_snapshot(pre.delta_upload_flush),
            ResourceMemoryProfileSummary::from_snapshot(pre.delta_resource_memory_profile),
            ExecuteIndirectSummary::from_snapshot(pre.delta_execute_indirect),
            xbox_ext_slot_summaries_from_stats(&pre.delta_xbox_ext_slots),
            DStorageSummary::from_snapshot(&pre.delta_dstorage),
            Some(pre.time_to_first_3d),
            Some(pre.phase_timers),
            pre.frame_time_stats,
            pre.rt_diagnostics,
            PreStopRebarTelemetry {
                rebar_allocator: Some(merged_alloc),
                rebar_d3d12: Some(pre.rebar_d3d12),
                shadow_slabs_by_origin: Some(pre.shadow_slabs_by_origin),
                vram_residency: None,
                shadow_ownership: Some(pre.shadow_ownership),
            },
        );

        let alloc = summary
            .rebar_allocator
            .expect("rebar_allocator must be populated");
        assert!(alloc.enabled);
        assert_eq!(alloc.attempts, 5);
        assert_eq!(alloc.allocs, 2);
        assert_eq!(alloc.live_bytes, 2 << 20);
        assert_eq!(alloc.peak_bytes, 4 << 20);
        assert_eq!(alloc.retires, 1);
        assert_eq!(alloc.destroyed, 1);

        let d3d12 = summary.rebar_d3d12.expect("rebar_d3d12 must be populated");
        assert!(d3d12.uma_direct_hits >= 1);
        assert!(d3d12.placed_alias_hits >= 1);
        assert!(d3d12.shadow_bypasses >= 3);
        assert!(d3d12.slabs_registered >= 1);
        assert!(d3d12.bytes_registered >= 4 << 20);

        let origins = summary
            .shadow_slabs_by_origin
            .expect("shadow_slabs_by_origin must be populated");
        assert!(origins.xmem_virtual_alloc.count >= 1);
        assert!(origins.xmem_virtual_alloc.bytes >= 2 << 20);

        let json: serde_json::Value =
            serde_json::to_value(&summary).expect("serialize launch summary");
        let mut alloc_keys: Vec<&str> = json["rebar_allocator"]
            .as_object()
            .expect("rebar_allocator object")
            .keys()
            .map(String::as_str)
            .collect();
        alloc_keys.sort_unstable();
        assert_eq!(
            alloc_keys,
            vec![
                "allocs",
                "attempts",
                "budget_bytes",
                "bytes_allocated",
                "destroyed",
                "enabled",
                "fallbacks_budget",
                "fallbacks_driver",
                "fallbacks_headroom",
                "fallbacks_small",
                "fallbacks_va_ceiling",
                "live_bytes",
                "mode",
                "peak_bytes",
                "retires",
            ]
        );
        assert!(json["rebar_d3d12"].is_object());
        assert!(json["shadow_slabs_by_origin"].is_object());
    }
}
