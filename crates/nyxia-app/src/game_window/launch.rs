use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use nyxia_d3d12::trace::{GpuExecutionMilestonesSnapshot, snapshot_gpu_execution_milestones};
use nyxia_d3d12::{FssmEmitCounters, fssm_emit_counters};

use crate::boot_cli::{
    BootStage, FirstNonBlackFrameDumpOutcome, FirstNonBlackFrameDumper, LateFrameDumpOutcome,
    LateFrameDumper, fssm_summary_delta, host_resources_summary_from_stats,
    milestones_summary_from_snapshot, upload_flush_summary_from_snapshot,
};
use crate::boot_summary::{
    BOOT_SUMMARY_SCHEMA_VERSION, BootD3d12Summary, BootGpuMilestonesSummary, BootHleSummary,
    BootProbeStatus, BootProbeSummary, DStorageSummary, ExecuteIndirectSummary,
    FssmShaderCompilationSummary, GpuRuntimeKind, HostResourcesSummary, PhaseTimersSummary,
    ResourceMemoryProfileSummary, TimeToFirst3dSummary, UploadFlushSummary, Wave67StderrTelemetry,
    XboxExtSlotSummary, dstorage_telemetry_delta, emit_wave67_telemetry_stderr, write_summary_json,
    xbox_ext_slot_stats_delta, xbox_ext_slot_summaries_from_stats,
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
    frame_time_tracker: Option<Arc<crate::boot_summary::FrameTimeStatsTracker>>,
    finalized: bool,
}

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
            frame_time_tracker,
            finalized: false,
        }
    }
}

/// Pre-stop RT diagnostic summaries captured while [`nyxia_d3d12::SessionHostGpu`] is still live.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct PreStopRtDiagnostics {
    pub(crate) rt_timestamps: Option<crate::boot_summary::RtTimestampsSummary>,
    pub(crate) bvh_telemetry: Option<crate::boot_summary::BvhTelemetrySummary>,
    pub(crate) bvh_validation: Option<crate::boot_summary::BvhValidationSummary>,
}

fn snapshot_pre_stop_rt_diagnostics() -> PreStopRtDiagnostics {
    let rt_snap = nyxia_d3d12::snapshot_global_rt_timestamps();
    let rt_timestamps = (!rt_snap.is_empty() || nyxia_d3d12::rt_timestamps_env_enabled())
        .then(|| crate::boot_summary::RtTimestampsSummary::from_snapshot(&rt_snap));
    let bvh_telemetry = nyxia_d3d12::snapshot_global_bvh_telemetry()
        .map(crate::boot_summary::BvhTelemetrySummary::from_snapshot);
    let bvh_val_snap = nyxia_d3d12::snapshot_global_bvh_validation();
    let bvh_validation = (!bvh_val_snap.is_empty() || nyxia_d3d12::rt_diag_validate_env_enabled())
        .then(|| crate::boot_summary::BvhValidationSummary::from_snapshot(&bvh_val_snap));
    PreStopRtDiagnostics {
        rt_timestamps,
        bvh_telemetry,
        bvh_validation,
    }
}

/// Build a privacy-safe [`BootProbeSummary`] from a completed `--launch` GUI session.
#[cfg_attr(not(test), allow(dead_code))]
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
) -> BootProbeSummary {
    build_launch_probe_summary_with_rt(
        timed_out,
        timeout_ms,
        elapsed_ms,
        runtime_state,
        telemetry,
        trace_hle,
        recent_calls_retained,
        frames_presented,
        nonblack_outcome,
        late_outcome,
        gpu_milestones,
        host_resources,
        fssm_shader_compilation,
        upload_flush,
        resource_memory_profile,
        execute_indirect,
        xbox_cmdlist_ext_slots,
        dstorage,
        time_to_first_3d,
        phase_timers,
        frame_time_stats,
        PreStopRtDiagnostics::default(),
    )
}

/// Build a privacy-safe [`BootProbeSummary`] from a completed `--launch` GUI session using
/// pre-stop RT diagnostic snapshots (`rt_timestamps`, `bvh_telemetry`, `bvh_validation`) captured
/// strictly before `SessionHostGpu` revocation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_launch_probe_summary_with_rt(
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
        frame_time_stats,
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
    veh_faults: crate::boot_summary::BootFaultSummary,
    frame_time_stats: Option<crate::boot_summary::FrameTimeStatsSummary>,
    recent_calls_retained: usize,
}

fn snapshot_pre_stop_launch_metrics_with(
    cli_state: &CliLaunchState,
    started_at: std::time::Instant,
    time_to_first_3d: TimeToFirst3dSummary,
    phase_timers: PhaseTimersSummary,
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
    let elapsed_ms = u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
    let milestones = milestones_summary_from_snapshot(
        snapshot_gpu_execution_milestones().saturating_sub(cli_state.baseline_milestones),
    );
    let fssm = fssm_summary_delta(fssm_emit_counters(), cli_state.baseline_fssm);
    let rt_diagnostics = if cli_state.probe_summary_json.is_some() {
        snapshot_pre_stop_rt_diagnostics()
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
    )
}

/// Idempotently stop a `--launch` session, flush caches and readbacks, finalize requested PNG
/// dumps, and write `--probe-summary-json` when configured.
///
/// Safe to invoke from window close, `Shift+Tab -> Return to library`, `--timeout-ms` expiry,
/// or `NyxiaApp::drop`; subsequent calls on an already-finalized session are no-ops.
pub(crate) fn finalize_cli_launch_on_close(win: &mut TitleWindowSession, timed_out: bool) {
    let Some(cli_state) = win.launch_cli.as_mut() else {
        win.session.stop();
        return;
    };
    if cli_state.finalized {
        return;
    }
    cli_state.finalized = true;

    let runtime_state = win
        .session
        .state
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    let host_resources = win
        .session
        .resource_stats()
        .map(host_resources_summary_from_stats);

    // Stop new presents and drain completed async readbacks before revoking the host GPU.
    win.session.frame_sink.request_stop();
    win.session.frame_sink.flush_pending_readbacks();

    // Snapshot GPU milestones, Wave67 deltas, and timing metrics strictly BEFORE
    // `win.session.stop()` revokes `SessionHostGpu`.
    let d3d12_trace_enabled = nyxia_d3d12::trace::d3d12_trace_enabled();
    let hle_trace_enabled = cli_state.trace_hle || nyxia_hle::hle_trace_stderr_enabled();
    let pre_stop_snapshot =
        (cli_state.probe_summary_json.is_some() || d3d12_trace_enabled || hle_trace_enabled)
            .then(|| snapshot_pre_stop_launch_metrics(&win.session, cli_state));

    win.session.stop();
    let _ = win.session.wait_for_teardown(Duration::from_secs(5));
    let _ = win.session.flush_caches(CLI_LAUNCH_CACHE_FLUSH_TIMEOUT);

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
        if let Some(summary_path) = cli_state.probe_summary_json.as_deref() {
            // Read post-flush telemetry and merge both pre-stop and post-teardown live VEH
            // fault counts element-wise via `.max(...)` so cache summaries capture post-flush
            // saves while timed-out/stalled sessions never lose live `[nyxia-veh]` fault counts.
            let mut telemetry = win.session.telemetry_snapshot_with_live_faults();
            telemetry.faults =
                crate::runtime::LaunchSession::merge_veh_faults(telemetry.faults, pre.veh_faults);
            let upload_flush = upload_flush_summary_from_snapshot(pre.delta_upload_flush);
            let resource_memory_profile =
                ResourceMemoryProfileSummary::from_snapshot(pre.delta_resource_memory_profile);
            let execute_indirect =
                ExecuteIndirectSummary::from_snapshot(pre.delta_execute_indirect);
            let xbox_cmdlist_ext_slots =
                xbox_ext_slot_summaries_from_stats(&pre.delta_xbox_ext_slots);
            let dstorage = DStorageSummary::from_snapshot(&pre.delta_dstorage);
            let summary = build_launch_probe_summary_with_rt(
                timed_out,
                cli_state.timeout_ms,
                pre.elapsed_ms,
                &runtime_state,
                &telemetry,
                cli_state.trace_hle,
                pre.recent_calls_retained,
                win.session.frame_sink.frame_count(),
                &nonblack_outcome,
                &late_outcome,
                pre.milestones,
                host_resources,
                pre.fssm,
                upload_flush,
                resource_memory_profile,
                execute_indirect,
                xbox_cmdlist_ext_slots,
                dstorage,
                Some(pre.time_to_first_3d),
                Some(pre.phase_timers),
                pre.frame_time_stats,
                pre.rt_diagnostics,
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
        emit_wave67_telemetry_stderr(&stderr_telemetry, d3d12_trace_enabled, hle_trace_enabled);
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
        let summary = build_launch_probe_summary_with_rt(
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
            }),
            bvh_validation: Some(crate::boot_summary::BvhValidationSummary {
                subranges_checked: 4,
                mutated_bytes: 512,
                populated_granules: 8,
                valid_child_ptrs: 12,
                ..Default::default()
            }),
        };
        nyxia_d3d12::begin_rt_timestamps_session();
        nyxia_d3d12::begin_bvh_validation_session();
        nyxia_d3d12::begin_bvh_telemetry_session();

        let summary = build_launch_probe_summary_with_rt(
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
        );
        assert_eq!(summary.rt_timestamps, expected_rt.rt_timestamps);
        assert_eq!(summary.bvh_telemetry, expected_rt.bvh_telemetry);
        assert_eq!(summary.bvh_validation, expected_rt.bvh_validation);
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
        let summary = build_launch_probe_summary_with_rt(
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
        );
        assert_eq!(summary.status, BootProbeStatus::Timeout);
        assert_eq!(summary.exit_code, None);
        assert_eq!(summary.faults, pre_stop_live_faults);
    }
}
