//! Live entry-stage boot-probe execution, CLI orchestration, D3D12 runtime setup, and summary JSON.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::boot_summary::{
    BOOT_SUMMARY_SCHEMA_VERSION, BootD3d12Summary, BootFaultSummary, BootGpuMilestonesSummary,
    BootHleSummary, BootProbeStatus, BootProbeSummary, BootVerbosity, FssmShaderCompilationSummary,
    GpuRuntimeKind, HostResourcesSummary, PhaseTimersSummary, PipelineCacheSummary,
    ShaderCacheSummary, TimeToFirst3dSummary, TimeToFirst3dTracker, VkPipelineFeedbackSummary,
    emit_rebar_telemetry_stderr, emit_wave67_telemetry_stderr, emit_xbox_pre_heaps_slot_calls,
    render_boot_probe_stdout, write_summary_json,
};
#[cfg(windows)]
use crate::pipeline_cache::current_exe_amd_pipeline_cache_warning;
use crate::pipeline_cache::{
    PipelineCacheInitInfo, PipelineCacheLoadOutcome, PipelineCacheSaver, ShaderCacheSaver,
    UsageJournalSaver, format_pipeline_cache_init_diagnostic,
    format_pipeline_cache_zero_hit_warning, format_shader_cache_load_diagnostic,
    format_usage_journal_load_diagnostic, load_pipeline_cache_bytes_with_outcome,
    load_usage_journal, resolve_shader_cache_path, resolve_usage_journal_path,
};
use crate::save_slots::{
    SaveSlotPaths, resolve_active_slot_paths, resolve_effective_save_root_for_process,
};
use anyhow::{Result, bail};
use gantry_host::context::Context as GantryContext;
use gantry_host::vkhost::VkHost;
use gantry_host_api::HostGpu;
use nyxia_d3d12::{D3D12RuntimeContext, FrameSink, SessionHostGpu, d3d12_export_table};
#[cfg(target_arch = "x86_64")]
use nyxia_hle::GuestEntryOutcome;
#[cfg(all(windows, target_arch = "x86_64"))]
use nyxia_hle::HostExceptionDispatchGuard;
use nyxia_hle::{
    BootOptions, KernelContext, LoadOptions, ModuleManager, lookup_module_base_for_pc,
};
use nyxia_os::{HostClock, HostMemory, default_clock, default_memory};
use nyxia_vfs::{SzvdReader, TitleVfs};

use super::frames::{
    DumpFinalizeGuard, FirstFrameDumpOutcome, FirstFrameDumper, FirstNonBlackFrameDumpOutcome,
    FirstNonBlackFrameDumper, FrameAtDumpOutcome, LateFrameDumpOutcome, LateFrameDumper,
    format_first_frame_dump_line, format_first_nonblack_frame_dump_line,
    format_frame_at_dump_lines, format_last_frame_dump_line, sanitize_dump_error,
    sanitize_dump_error_for,
};
use super::summary::{
    BootProbeFacts, DStorageDeltaGuard, ExecuteIndirectDeltaGuard, FssmEmitDeltaGuard,
    HleTraceStderrGuard, HostResourcesSnapshotGuard, MilestoneDeltaGuard, PhaseTimersDeltaGuard,
    ResourceMemoryProfileDeltaGuard, SessionHostShutdownGuard, TimeToFirst3dGuard,
    UploadFlushDeltaGuard, VkPipelineFeedbackSnapshotGuard, Wave67ProbeOutcomes,
    XboxExtSlotDeltaGuard, append_recent_hle_calls, append_thread_summary, fault_exception_name,
    format_worker_fault_line, thread_summary_has_live_threads,
};
#[cfg(all(windows, target_arch = "x86_64"))]
use super::veh::{DiagnosticVehGuard, veh};
use super::vfs::{collect_vfs_files_sorted, parent_dir, resolve_entry_executable};
use super::{BootStage, build_full_hle_registry};

/// Elapsed milliseconds of the last `BootStage::Entry` timeout phase: measured from
/// immediately before `recv_timeout` through the report append and non-blocking teardown.
#[cfg(test)]
pub(super) static LAST_TIMEOUT_PHASE_MS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);

/// CLI options for [`run_boot_probe_cli`].
pub(crate) struct BootProbeCliOptions<'a> {
    pub(crate) path: &'a Path,
    pub(crate) entry: Option<&'a str>,
    pub(crate) stage: BootStage,
    pub(crate) timeout_ms: u64,
    pub(crate) device: Option<usize>,
    pub(crate) validation: bool,
    pub(crate) trace_hle: bool,
    pub(crate) verbosity: BootVerbosity,
    pub(crate) summary_json: Option<&'a Path>,
    pub(crate) d3d12_trace_enabled: bool,
    pub(crate) dump_first_frame: Option<&'a Path>,
    pub(crate) dump_first_nonblack_frame: Option<&'a Path>,
    pub(crate) dump_last_frame: Option<&'a Path>,
    pub(crate) dump_frame_at: &'a [(u64, PathBuf)],
    pub(crate) pipeline_cache: Option<&'a Path>,
    pub(crate) shader_cache: Option<&'a Path>,
    pub(crate) save_dir: Option<&'a Path>,
    pub(crate) debug_channel: Option<&'a str>,
}

/// Run a staged live multi-module Win64 boot probe on a `.szvd` virtual disk.
///
/// Compatibility wrapper preserving the legacy report-only signature for existing callers/tests;
/// the CLI path uses [`run_boot_probe_cli`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn run_boot_probe(
    path: &Path,
    entry_override: Option<&str>,
    stage: BootStage,
    timeout_ms: u64,
    device: Option<usize>,
    validation: bool,
    trace_hle: bool,
) -> Result<String> {
    run_boot_probe_with_facts(
        path,
        entry_override,
        stage,
        timeout_ms,
        device,
        validation,
        trace_hle,
    )
    .map(|(report, _facts)| report)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn run_boot_probe_with_facts(
    path: &Path,
    entry_override: Option<&str>,
    stage: BootStage,
    timeout_ms: u64,
    device: Option<usize>,
    validation: bool,
    trace_hle: bool,
) -> Result<(String, BootProbeFacts)> {
    let mut dump_outcome = FirstFrameDumpOutcome::default();
    let mut nonblack_dump_outcome = FirstNonBlackFrameDumpOutcome::default();
    let mut milestones_outcome = BootGpuMilestonesSummary::default();
    let mut host_resources_outcome = None;
    let mut fssm_outcome = FssmShaderCompilationSummary::default();
    let mut wave67_outcomes = Wave67ProbeOutcomes::default();
    run_boot_probe_with_facts_and_dump(
        path,
        entry_override,
        stage,
        timeout_ms,
        device,
        validation,
        trace_hle,
        None,
        None,
        &mut dump_outcome,
        &mut nonblack_dump_outcome,
        &mut milestones_outcome,
        &mut host_resources_outcome,
        &mut fssm_outcome,
        &mut wave67_outcomes,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_boot_probe_with_facts_and_dump(
    path: &Path,
    entry_override: Option<&str>,
    stage: BootStage,
    timeout_ms: u64,
    device: Option<usize>,
    validation: bool,
    trace_hle: bool,
    dump_first_frame: Option<&Path>,
    dump_first_nonblack_frame: Option<&Path>,
    dump_outcome: &mut FirstFrameDumpOutcome,
    nonblack_dump_outcome: &mut FirstNonBlackFrameDumpOutcome,
    milestones_outcome: &mut BootGpuMilestonesSummary,
    host_resources_outcome: &mut Option<HostResourcesSummary>,
    fssm_outcome: &mut FssmShaderCompilationSummary,
    wave67_outcomes: &mut Wave67ProbeOutcomes,
) -> Result<(String, BootProbeFacts)> {
    let mut pipeline_cache_outcome = None;
    let mut shader_cache_outcome = None;
    let mut vk_pipeline_feedback_outcome = None;
    let mut time_to_first_3d_outcome = None;
    let mut phase_timers_outcome = None;
    let mut rt_timestamps_outcome = None;
    let mut bvh_telemetry_outcome = None;
    let mut bvh_validation_outcome = None;
    let mut bvh_traversal_validate_outcome = None;
    let mut frame_time_stats_outcome = None;
    let mut late_dump_outcome = LateFrameDumpOutcome::default();
    run_boot_probe_with_facts_and_dump_inner(
        path,
        entry_override,
        stage,
        timeout_ms,
        device,
        validation,
        trace_hle,
        dump_first_frame,
        dump_first_nonblack_frame,
        None,
        &[],
        None,
        None,
        None,
        false,
        std::time::Instant::now(),
        None,
        dump_outcome,
        nonblack_dump_outcome,
        &mut late_dump_outcome,
        milestones_outcome,
        host_resources_outcome,
        fssm_outcome,
        wave67_outcomes,
        &mut pipeline_cache_outcome,
        &mut shader_cache_outcome,
        &mut vk_pipeline_feedback_outcome,
        &mut time_to_first_3d_outcome,
        &mut phase_timers_outcome,
        &mut rt_timestamps_outcome,
        &mut bvh_telemetry_outcome,
        &mut bvh_validation_outcome,
        &mut bvh_traversal_validate_outcome,
        &mut frame_time_stats_outcome,
        #[cfg(test)]
        None,
        #[cfg(test)]
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_boot_probe_with_facts_and_dump_inner(
    path: &Path,
    entry_override: Option<&str>,
    stage: BootStage,
    timeout_ms: u64,
    device: Option<usize>,
    validation: bool,
    trace_hle: bool,
    dump_first_frame: Option<&Path>,
    dump_first_nonblack_frame: Option<&Path>,
    dump_last_frame: Option<&Path>,
    dump_frame_at: &[(u64, PathBuf)],
    pipeline_cache: Option<&Path>,
    shader_cache: Option<&Path>,
    save_slot_paths: Option<&SaveSlotPaths>,
    enable_frame_time_stats: bool,
    session_started_at: std::time::Instant,
    debug_state: Option<Arc<crate::debug_channel::BootProbeDebugState>>,
    dump_outcome: &mut FirstFrameDumpOutcome,
    nonblack_dump_outcome: &mut FirstNonBlackFrameDumpOutcome,
    late_dump_outcome: &mut LateFrameDumpOutcome,
    milestones_outcome: &mut BootGpuMilestonesSummary,
    host_resources_outcome: &mut Option<HostResourcesSummary>,
    fssm_outcome: &mut FssmShaderCompilationSummary,
    wave67_outcomes: &mut Wave67ProbeOutcomes,
    pipeline_cache_outcome: &mut Option<PipelineCacheSummary>,
    shader_cache_outcome: &mut Option<ShaderCacheSummary>,
    vk_pipeline_feedback_outcome: &mut Option<VkPipelineFeedbackSummary>,
    time_to_first_3d_outcome: &mut Option<TimeToFirst3dSummary>,
    phase_timers_outcome: &mut Option<PhaseTimersSummary>,
    rt_timestamps_outcome: &mut Option<crate::boot_summary::RtTimestampsSummary>,
    bvh_telemetry_outcome: &mut Option<crate::boot_summary::BvhTelemetrySummary>,
    bvh_validation_outcome: &mut Option<crate::boot_summary::BvhValidationSummary>,
    bvh_traversal_validate_outcome: &mut Option<crate::boot_summary::BvhTraversalValidateSummary>,
    frame_time_stats_outcome: &mut Option<crate::boot_summary::FrameTimeStatsSummary>,
    #[cfg(test)] injected_host: Option<Arc<dyn HostGpu>>,
    #[cfg(test)] injected_frame_sink: Option<Arc<FrameSink>>,
) -> Result<(String, BootProbeFacts)> {
    if timeout_ms == 0 {
        bail!("--timeout-ms must be greater than 0");
    }
    // Refuse before opening the archive, starting GPU, or mapping guest images.
    #[cfg(not(target_arch = "x86_64"))]
    match stage {
        BootStage::Init => {
            bail!("native x86-64 guest execution (--stage init) requires an x86-64 host");
        }
        BootStage::Entry => {
            bail!("native x86-64 guest execution (--stage entry) requires an x86-64 host");
        }
        BootStage::Map => {}
    }
    if trace_hle {
        nyxia_hle::clear_hle_trace();
    }
    let _trace_guard = HleTraceStderrGuard::new(trace_hle);
    let mem_ledger = crate::mem_ledger::MemLedger::from_env(session_started_at);
    wave67_outcomes.mem_ledger = Arc::clone(&mem_ledger);
    let status: BootProbeStatus;
    let mut exit_code: Option<i32> = None;
    let mut fault_exception_code: Option<u32> = None;
    let mut gpu_runtime = if matches!(stage, BootStage::Map) {
        GpuRuntimeKind::SkippedMapStage
    } else {
        GpuRuntimeKind::Unknown
    };

    let vfs: Arc<dyn TitleVfs> = Arc::new(
        SzvdReader::open(path)
            .map_err(|e| anyhow::anyhow!("open .szvd '{}': {e}", path.display()))?,
    );
    let all_files = collect_vfs_files_sorted(&*vfs)?;
    let entry_path = resolve_entry_executable(&*vfs, &all_files, entry_override)?;
    let entry_dir = parent_dir(&entry_path);

    let memory: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn HostClock> = Arc::from(default_clock());
    let ctx = match save_slot_paths {
        Some(paths) => KernelContext::with_storage_roots(
            Arc::clone(&vfs),
            Arc::clone(&memory),
            clock,
            paths.console_dir.clone(),
            Some(paths.gamesave_dir.clone()),
        ),
        None => KernelContext::new(Arc::clone(&vfs), Arc::clone(&memory), clock),
    };
    let probe_console_report =
        nyxia_hle::console_model::resolve_report(nyxia_hle::console_model::ConsoleModel::SeriesX);
    ctx.set_console_model(probe_console_report.model);
    mem_ledger.attach_guest(&ctx);
    if let Some(dbg) = debug_state.as_ref() {
        dbg.attach_kernel(&ctx);
    }
    let manager = ctx.modules();
    for &(module, symbol, addr) in d3d12_export_table() {
        manager.register_export(module, symbol, addr);
    }
    if !entry_dir.is_empty() {
        manager
            .add_search_dir(entry_dir)
            .map_err(|e| anyhow::anyhow!("add search dir '{entry_dir}': {e}"))?;
    }
    let _kernel_guard = KernelContext::enter(&ctx);
    let capture_telemetry = matches!(stage, BootStage::Init | BootStage::Entry);
    // Snapshot phase-timer baselines BEFORE `init_d3d12_runtime` so `.spvcache` load and
    // `VkPipelineCache` init durations are attributed to this probe window, clearing session
    // high-water marks so repeat probes in the same process report their own peaks.
    let mut phase_timers_guard = PhaseTimersDeltaGuard {
        before: capture_telemetry.then(|| {
            (
                nyxia_hle::dstorage::begin_dstorage_phase_timers_session(),
                nyxia_d3d12::trace::begin_d3d12_phase_timers_session(),
            )
        }),
        out: phase_timers_outcome,
        finalized: false,
    };
    if capture_telemetry {
        nyxia_d3d12::begin_rt_timestamps_session();
        nyxia_d3d12::begin_bvh_telemetry_session();
        nyxia_d3d12::begin_bvh_validation_session();
        nyxia_d3d12::begin_pso_lead_time_session();
    }
    let mut rt_timestamps_guard = super::summary::RtTimestampsGuard {
        enabled: capture_telemetry,
        out: rt_timestamps_outcome,
        finalized: false,
    };
    let mut bvh_telemetry_guard = super::summary::BvhTelemetryGuard {
        enabled: capture_telemetry,
        out: bvh_telemetry_outcome,
        finalized: false,
    };
    let mut bvh_validation_guard = super::summary::BvhValidationGuard {
        enabled: capture_telemetry,
        out: bvh_validation_outcome,
        finalized: false,
    };
    let mut bvh_traversal_validate_guard = super::summary::BvhTraversalValidateGuard {
        enabled: capture_telemetry,
        out: bvh_traversal_validate_outcome,
        finalized: false,
    };
    let mut timeline_guard = TimeToFirst3dGuard {
        tracker: capture_telemetry.then(|| {
            Arc::new(TimeToFirst3dTracker::new(
                session_started_at,
                crate::perf_hud::query_host_commit_bytes(),
            ))
        }),
        out: time_to_first_3d_outcome,
        finalized: false,
    };
    let mut frame_time_guard = super::summary::FrameTimeStatsGuard {
        tracker: (capture_telemetry && enable_frame_time_stats)
            .then(|| Arc::new(crate::boot_summary::FrameTimeStatsTracker::new())),
        out: frame_time_stats_outcome,
        finalized: false,
    };

    let mut rebar_telemetry_guard = super::summary::RebarTelemetryDeltaGuard {
        before: capture_telemetry.then(nyxia_d3d12::trace::snapshot_global_d3d12_telemetry_summary),
        allocator: None,
        out_alloc: &mut wave67_outcomes.rebar_allocator,
        out_d3d12: &mut wave67_outcomes.rebar_d3d12,
        out_origins: &mut wave67_outcomes.shadow_slabs_by_origin,
        out_inline_textures: &mut wave67_outcomes.inline_textures,
        finalized: false,
    };

    let mut gpu_note = String::new();
    let (
        d3d_ctx,
        session_host,
        vk_host_for_metrics,
        pipeline_cache_saver,
        shader_cache_saver,
        usage_saver,
        renderdoc_target_guard,
        _dstorage_notify_guard,
        rebar_allocator,
    ): (
        Option<Arc<D3D12RuntimeContext>>,
        Option<Arc<SessionHostGpu>>,
        Option<Arc<VkHost>>,
        Option<PipelineCacheSaver>,
        Option<ShaderCacheSaver>,
        Option<UsageJournalSaver>,
        Option<nyxia_d3d12::RenderDocVulkanTargetGuard>,
        Option<crate::runtime::DStorageWriteNotifierGuard>,
        Option<Arc<crate::runtime::RebarGpuHeapAllocator>>,
    ) = if matches!(stage, BootStage::Init | BootStage::Entry) {
        nyxia_d3d12::init_renderdoc_capture_hook();
        nyxia_d3d12::set_com_vtable_slot_wrapper(nyxia_hle::tls_bridge::wrap_host_thunk_slice);
        #[cfg(test)]
        if let Some(mock_host) = injected_host {
            let frame_sink = injected_frame_sink.unwrap_or_else(|| Arc::new(FrameSink::new()));
            let (runtime_ctx, session_host, adapter_name, rebar_alloc) =
                build_runtime_with_session_host(&ctx, mock_host, frame_sink);
            if let Some(alloc) = rebar_alloc.as_ref() {
                crate::runtime::install_rebar_context_wiring(&runtime_ctx, alloc);
            }
            let dstorage_notify_guard = Some(crate::runtime::install_dstorage_write_notifier(
                &runtime_ctx,
            ));
            gpu_note = format!("GPU Runtime: Vulkan 1.3 ({adapter_name})\n");
            gpu_runtime = GpuRuntimeKind::Vulkan13;
            (
                Some(runtime_ctx),
                Some(session_host),
                None,
                None,
                None,
                None,
                None,
                dstorage_notify_guard,
                rebar_alloc,
            )
        } else {
            let explicit_gpu = device.is_some() || validation;
            match init_d3d12_runtime(&ctx, device, validation, pipeline_cache, shader_cache) {
                Ok(init) => {
                    gpu_note = format!("GPU Runtime: Vulkan 1.3 ({})\n", init.adapter_name);
                    gpu_runtime = GpuRuntimeKind::Vulkan13;
                    *pipeline_cache_outcome = init.pipeline_cache;
                    (
                        Some(init.context),
                        Some(init.session_host),
                        Some(init.vk_host),
                        init.pipeline_cache_saver,
                        init.shader_cache_saver,
                        init.usage_saver,
                        init.renderdoc_target_guard,
                        init.dstorage_notify_guard,
                        init.rebar_allocator,
                    )
                }
                Err(err) if explicit_gpu => return Err(err),
                Err(err) => {
                    gpu_note =
                        format!("GPU Runtime: CPU-only HLE mode (Vulkan unavailable: {err})\n");
                    gpu_runtime = GpuRuntimeKind::CpuOnlyHle;
                    (None, None, None, None, None, None, None, None, None)
                }
            }
        }
        #[cfg(not(test))]
        {
            let explicit_gpu = device.is_some() || validation;
            match init_d3d12_runtime(&ctx, device, validation, pipeline_cache, shader_cache) {
                Ok(init) => {
                    gpu_note = format!("GPU Runtime: Vulkan 1.3 ({})\n", init.adapter_name);
                    gpu_runtime = GpuRuntimeKind::Vulkan13;
                    *pipeline_cache_outcome = init.pipeline_cache;
                    (
                        Some(init.context),
                        Some(init.session_host),
                        Some(init.vk_host),
                        init.pipeline_cache_saver,
                        init.shader_cache_saver,
                        init.usage_saver,
                        init.renderdoc_target_guard,
                        init.dstorage_notify_guard,
                        init.rebar_allocator,
                    )
                }
                Err(err) if explicit_gpu => return Err(err),
                Err(err) => {
                    gpu_note =
                        format!("GPU Runtime: CPU-only HLE mode (Vulkan unavailable: {err})\n");
                    gpu_runtime = GpuRuntimeKind::CpuOnlyHle;
                    (None, None, None, None, None, None, None, None, None)
                }
            }
        }
    } else {
        (None, None, None, None, None, None, None, None, None)
    };
    rebar_telemetry_guard.allocator = rebar_allocator;
    let shader_cache_slot: Arc<std::sync::Mutex<Option<ShaderCacheSummary>>> =
        Arc::new(std::sync::Mutex::new(None));
    let session_host_for_stats = session_host.clone();
    if let Some(host) = &session_host {
        mem_ledger.attach_host(host);
    }
    if let Some(dbg) = debug_state.as_ref() {
        if let Some(host) = &session_host {
            dbg.attach_host(host);
        }
        if let Some(cache) = d3d_ctx.as_ref().and_then(|c| c.shader_cache.as_ref()) {
            dbg.attach_shader_cache(cache);
        }
    }
    let checkpoint_stats = pipeline_cache_saver
        .as_ref()
        .and_then(PipelineCacheSaver::checkpoint_stats);
    let mut session_host_guard = SessionHostShutdownGuard {
        host: session_host,
        renderdoc_target_guard,
        pipeline_cache_saver,
        shader_cache_saver,
        usage_saver,
        shader_cache_out: Some(Arc::clone(&shader_cache_slot)),
        debug_state: debug_state.clone(),
        quiesce: true,
    };
    // Declared after the host guard so that error returns sample before the host shuts down.
    let _mem_ledger_stop = mem_ledger.stop_on_drop();
    struct BootProbeDebugShutdownGuard(Option<Arc<crate::debug_channel::BootProbeDebugState>>);
    impl Drop for BootProbeDebugShutdownGuard {
        fn drop(&mut self) {
            if let Some(dbg) = self.0.as_ref() {
                dbg.note_shutting_down();
            }
        }
    }
    // Declared after `_mem_ledger_stop` so `run_state` transitions to `"shutting_down"` before
    // host teardown and cache flushing begin.
    let _debug_shutdown_guard = BootProbeDebugShutdownGuard(debug_state.clone());
    let mut host_resources_guard = HostResourcesSnapshotGuard {
        host: session_host_for_stats,
        out: host_resources_outcome,
        out_buffer_residency: &mut wave67_outcomes.buffer_residency,
        finalized: false,
    };
    let mut vk_pipeline_feedback_guard = VkPipelineFeedbackSnapshotGuard {
        vk_host: vk_host_for_metrics,
        out: vk_pipeline_feedback_outcome,
        finalized: false,
    };
    let frame_sink = d3d_ctx.as_ref().map(|c| Arc::clone(&c.frame_sink));
    if let Some(tl) = timeline_guard.tracker() {
        tl.record_startup_barrier_end(
            std::time::Instant::now(),
            crate::perf_hud::query_host_commit_bytes(),
        );
        if let Some(sink) = frame_sink.as_ref() {
            tl.attach_to_frame_sink(sink);
        }
    }
    if let (Some(tracker), Some(sink)) = (frame_time_guard.tracker(), frame_sink.as_ref()) {
        tracker.attach_to_frame_sink(sink);
    }
    let first_frame_dumper = match (frame_sink.as_ref(), dump_first_frame) {
        (Some(sink), Some(out_path)) => {
            match FirstFrameDumper::spawn(Arc::clone(sink), out_path.to_path_buf()) {
                Ok(dumper) => Some(dumper),
                Err(err) => {
                    dump_outcome.error = Some(sanitize_dump_error(&err));
                    None
                }
            }
        }
        _ => None,
    };
    let first_nonblack_dumper = match (frame_sink.as_ref(), dump_first_nonblack_frame) {
        (Some(sink), Some(out_path)) => {
            match FirstNonBlackFrameDumper::spawn(Arc::clone(sink), out_path.to_path_buf()) {
                Ok(dumper) => Some(dumper),
                Err(err) => {
                    nonblack_dump_outcome.error =
                        Some(sanitize_dump_error_for(&err, "--dump-first-nonblack-frame"));
                    None
                }
            }
        }
        _ => None,
    };
    let late_dumper = match frame_sink.as_ref() {
        Some(sink) if dump_last_frame.is_some() || !dump_frame_at.is_empty() => {
            match LateFrameDumper::spawn(
                Arc::clone(sink),
                dump_last_frame.map(Path::to_path_buf),
                dump_frame_at.to_vec(),
            ) {
                Ok(dumper) => Some(dumper),
                Err(err) => {
                    if dump_last_frame.is_some() {
                        late_dump_outcome.last_frame_error =
                            Some(sanitize_dump_error_for(&err, "--dump-last-frame"));
                    }
                    let frame_at_err = sanitize_dump_error_for(&err, "--dump-frame-at");
                    late_dump_outcome.frame_at = dump_frame_at
                        .iter()
                        .map(|(target_frame, _)| FrameAtDumpOutcome {
                            target_frame: *target_frame,
                            error: Some(frame_at_err.clone()),
                            ..FrameAtDumpOutcome::default()
                        })
                        .collect();
                    None
                }
            }
        }
        _ => None,
    };
    let mut dump_guard = DumpFinalizeGuard {
        dumper: first_frame_dumper,
        nonblack_dumper: first_nonblack_dumper,
        late_dumper,
        frame_sink: frame_sink.clone(),
        outcome: dump_outcome,
        nonblack_outcome: nonblack_dump_outcome,
        late_outcome: late_dump_outcome,
        finalized: false,
    };
    let _d3d_guard = d3d_ctx.as_ref().map(|c| c.enter());
    let mut milestones_guard = MilestoneDeltaGuard {
        before: capture_telemetry.then(nyxia_d3d12::trace::snapshot_gpu_execution_milestones),
        out: milestones_outcome,
        finalized: false,
    };
    let mut fssm_guard = FssmEmitDeltaGuard {
        before: capture_telemetry.then(nyxia_d3d12::fssm_emit_counters),
        out: fssm_outcome,
        finalized: false,
    };
    let mut upload_flush_guard = UploadFlushDeltaGuard {
        before: capture_telemetry.then(nyxia_d3d12::trace::snapshot_upload_flush_stats),
        out: &mut wave67_outcomes.upload_flush,
        snapshot_out: Some(&mut wave67_outcomes.stderr.upload_flush),
        finalized: false,
    };
    let mut resource_memory_profile_guard = ResourceMemoryProfileDeltaGuard {
        before: capture_telemetry.then(nyxia_d3d12::trace::resource_memory_profile_snapshot),
        out: &mut wave67_outcomes.resource_memory_profile,
        snapshot_out: Some(&mut wave67_outcomes.stderr.resource_memory_profile),
        finalized: false,
    };
    let mut execute_indirect_guard = ExecuteIndirectDeltaGuard {
        before: capture_telemetry.then(nyxia_d3d12::trace::snapshot_execute_indirect_telemetry),
        out: &mut wave67_outcomes.execute_indirect,
        snapshot_out: Some(&mut wave67_outcomes.stderr.execute_indirect),
        finalized: false,
    };
    let mut xbox_ext_slots_guard = XboxExtSlotDeltaGuard {
        before: capture_telemetry.then(nyxia_d3d12::cmdlist::snapshot_xbox_cmdlist_ext_slot_stats),
        out: &mut wave67_outcomes.xbox_cmdlist_ext_slots,
        raw_out: Some(&mut wave67_outcomes.stderr.xbox_ext_slots),
        finalized: false,
    };
    let mut dstorage_guard = DStorageDeltaGuard {
        before: capture_telemetry.then(nyxia_hle::dstorage::dstorage_telemetry_snapshot),
        out: &mut wave67_outcomes.dstorage,
        snapshot_out: Some(&mut wave67_outcomes.stderr.dstorage),
        finalized: false,
    };

    let mut out = String::new();
    let mut recent_calls_appended = false;
    if let Some(dbg) = debug_state.as_ref() {
        dbg.set_phase(crate::debug_channel::BootProbePhase::Running);
    }
    match stage {
        BootStage::Map => {
            // `BootStage::Map` never executes guest code (`invoke_tls_callbacks = false`,
            // `invoke_dll_main = false`), and `boot_from_vfs` requires `&Arc<ModuleManager>`.
            let map_manager = Arc::new(ModuleManager::new(
                build_full_hle_registry(),
                LoadOptions::default(),
            ));
            if !entry_dir.is_empty() {
                map_manager
                    .add_search_dir(entry_dir)
                    .map_err(|e| anyhow::anyhow!("add search dir '{entry_dir}': {e}"))?;
            }
            let boot_opts = BootOptions {
                resolve_delay_imports: true,
                invoke_tls_callbacks: false,
                invoke_dll_main: false,
                load_options: LoadOptions::default(),
            };
            // SAFETY: `invoke_tls_callbacks` and `invoke_dll_main` are false; no guest code runs in Map stage.
            let mut session =
                unsafe { map_manager.boot_from_vfs(&*vfs, &memory, &entry_path, boot_opts) }
                    .map_err(|e| {
                        anyhow::anyhow!(
                            "boot-probe map '{}' (entry '{entry_path}'): {e}",
                            path.display()
                        )
                    })?;

            let _ = writeln!(out, "Boot Probe (Stage: map):");
            if device.is_some() || validation {
                out.push_str("GPU Runtime: skipped in map stage (--device/--validation ignored)\n");
            }
            let _ = writeln!(out, "Entry Executable: {entry_path}");
            match session.entry_point_va() {
                Some(va) => {
                    let _ = writeln!(out, "Entry Point VA: 0x{va:016X}");
                }
                None => {
                    let _ = writeln!(out, "Entry Point VA: (none)");
                }
            }
            let _ = writeln!(
                out,
                "Entry Module Base: 0x{:016X}",
                session.entry_module_base()
            );

            let mut total_footprint = 0usize;
            out.push_str("Mapped Modules:\n");
            for name in session.loaded_module_names() {
                if let Some(meta) = map_manager.module_metadata(name) {
                    total_footprint = total_footprint.saturating_add(meta.image_size);
                    let img = map_manager.get_image(name);
                    let probe_pc = img
                        .as_ref()
                        .filter(|img| img.entry_point_rva() != 0)
                        .map_or(meta.base, |img| img.entry_point_ptr());
                    let self_check = if lookup_module_base_for_pc(probe_pc) == Some(meta.base) {
                        "PASS"
                    } else {
                        "FAIL"
                    };
                    let kind = if meta.is_dll { "dll" } else { "exe" };
                    let _ = write!(
                        out,
                        "  {} [{kind}] base=0x{:016X} size={} B pdata={} RtlPcToFileHeader={self_check}",
                        meta.canonical_name,
                        meta.base,
                        meta.image_size,
                        meta.runtime_function_count
                    );
                    if let Some(tpl) = img.as_ref().and_then(|img| img.static_tls_template()) {
                        let _ = write!(
                            out,
                            " tls_raw={}B tls_zero={}B",
                            tpl.raw_data.len(),
                            tpl.size_of_zero_fill
                        );
                    }
                    let _ = writeln!(out);
                }
            }
            let footprint_mib = total_footprint as f64 / (1024.0 * 1024.0);
            let _ = writeln!(
                out,
                "Total Mapped Footprint: {total_footprint} bytes ({footprint_mib:.2} MiB)"
            );
            session.shutdown();
            status = BootProbeStatus::MapOk;
        }
        BootStage::Init => {
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = (timeout_ms, path, &entry_path, &gpu_note);
                bail!("native x86-64 guest execution (--stage init) requires an x86-64 host");
            }

            #[cfg(target_arch = "x86_64")]
            {
                #[cfg(all(windows, target_arch = "x86_64"))]
                let _veh = DiagnosticVehGuard::install();
                // Tail VEH registration after the diagnostic First VEH; drops before `_veh`.
                #[cfg(all(windows, target_arch = "x86_64"))]
                let _guest_exception_dispatch = HostExceptionDispatchGuard::install();
                #[cfg(all(windows, target_arch = "x86_64"))]
                ctx.set_worker_fault_recovery(true);

                let load_opts = LoadOptions {
                    resolve_delay_imports: true,
                    ..LoadOptions::default()
                };
                // SAFETY: Guest PE32+ modules in Init stage are invoked under the active KernelContext and diagnostic VEH.
                let entry_image = unsafe { ctx.load_module(&entry_path, Some(load_opts)) }
                    .map_err(|e| {
                        anyhow::anyhow!(
                            "boot-probe init '{}' (entry '{entry_path}'): {e}",
                            path.display()
                        )
                    })?;

                let _ = writeln!(out, "Boot Probe (Stage: init):");
                out.push_str(&gpu_note);
                let _ = writeln!(out, "Entry Executable: {entry_path}");
                if entry_image.entry_point_rva() != 0 {
                    let _ = writeln!(
                        out,
                        "Entry Point VA: 0x{:016X}",
                        entry_image.entry_point_ptr()
                    );
                } else {
                    let _ = writeln!(out, "Entry Point VA: (none)");
                }
                let _ = writeln!(
                    out,
                    "Registered .pdata Entries: {}",
                    manager.total_runtime_functions()
                );
                out.push_str("Attached Modules:\n");
                for name in manager.load_order() {
                    if let Some(meta) = manager.module_metadata(&name) {
                        let kind = if meta.is_dll { "dll" } else { "exe" };
                        let _ = writeln!(
                            out,
                            "  {} [{kind}] base=0x{:016X} attached={} pdata={}",
                            meta.canonical_name,
                            meta.base,
                            meta.attached,
                            meta.runtime_function_count
                        );
                    }
                }
                // Final memory sample before any module or host teardown.
                mem_ledger.stop();
                let worker_fault_count = ctx.worker_fault_count();
                if worker_fault_count > 0 {
                    if let Some(wf) = ctx.first_worker_fault() {
                        let _ =
                            writeln!(out, "{}", format_worker_fault_line(worker_fault_count, wf));
                    }
                    let thread_summary = ctx.handles().try_thread_summary();
                    append_thread_summary(&mut out, &thread_summary);
                    append_recent_hle_calls(&mut out);
                    recent_calls_appended = true;
                    let _ = writeln!(out, "Status: INIT_OK (worker fault recovered)");
                    status = BootProbeStatus::InitOk;
                    if thread_summary_has_live_threads(&thread_summary) {
                        if let Some(sink) = frame_sink.as_ref() {
                            sink.flush_pending_readbacks();
                        }
                        session_host_guard.shutdown_now(false);
                        std::mem::forget(_d3d_guard);
                        drop(_kernel_guard);
                        std::mem::forget(ctx);
                        dump_guard.finalize();
                    } else {
                        // Never invoke `DllMain(DLL_PROCESS_DETACH)` after a recovered worker fault.
                        ctx.unload_without_detach();
                    }
                } else {
                    // SAFETY: Guest modules were loaded on `ctx` above and no guest entry thread is running.
                    unsafe { ctx.unload_modules() };
                    let _ = writeln!(out, "Status: INIT_OK (clean detach)");
                    status = BootProbeStatus::InitOk;
                }
            }
        }
        BootStage::Entry => {
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = (timeout_ms, path, &entry_path, &gpu_note);
                bail!("native x86-64 guest execution (--stage entry) requires an x86-64 host");
            }

            #[cfg(target_arch = "x86_64")]
            {
                #[cfg(all(windows, target_arch = "x86_64"))]
                let _veh = DiagnosticVehGuard::install();
                // Tail VEH registration after the diagnostic First VEH; drops before `_veh`.
                #[cfg(all(windows, target_arch = "x86_64"))]
                let _guest_exception_dispatch = HostExceptionDispatchGuard::install();
                #[cfg(all(windows, target_arch = "x86_64"))]
                ctx.set_worker_fault_recovery(true);

                let _ = writeln!(out, "Boot Probe (Stage: entry):");
                out.push_str(&gpu_note);
                let _ = writeln!(out, "Entry Executable: {entry_path}");

                enum EntryWorkerOutcome {
                    Exited {
                        entry_va: usize,
                        pdata_count: usize,
                        exit_code: i32,
                        thread_summary: Option<nyxia_hle::handles::ThreadSummary>,
                    },
                    Faulted {
                        entry_va: usize,
                        pdata_count: usize,
                        exception_code: u32,
                        fault_rva: Option<usize>,
                        thread_summary: nyxia_hle::handles::ThreadSummary,
                    },
                }

                let (meta_tx, meta_rx) = std::sync::mpsc::channel::<(usize, usize)>();
                let (tx, rx) =
                    std::sync::mpsc::channel::<Result<EntryWorkerOutcome, anyhow::Error>>();
                let worker_ctx = Arc::clone(&ctx);
                let worker_d3d = d3d_ctx.clone();
                let worker_entry_path = entry_path.clone();
                let worker_mem_ledger = Arc::clone(&mem_ledger);
                let worker_debug_state = debug_state.clone();
                let worker_szvd_display = path.display().to_string();
                let handle = match std::thread::Builder::new()
                    .name("nyxia-guest-entry".to_string())
                    .stack_size(8 * 1024 * 1024)
                    .spawn(move || {
                        #[cfg(all(windows, target_arch = "x86_64"))]
                        {
                            let mut guarantee: u32 = 20_480;
                            // SAFETY: `guarantee` is a valid mutable `u32` (`PULONG`) out-parameter
                            // for `SetThreadStackGuarantee`, reserving 20 KiB for `DiagnosticVehGuard`.
                            unsafe {
                                let _ = veh::SetThreadStackGuarantee(&mut guarantee);
                            }
                        }

                        let _kg = KernelContext::enter(&worker_ctx);
                        let _dg = worker_d3d.as_ref().map(|c| c.enter());
                        let _tls_guard = match worker_ctx.modules().enter_guest_static_tls() {
                            Ok(guard) => guard,
                            Err(e) => {
                                let _ = tx.send(Err(anyhow::anyhow!(
                                    "enter guest static TLS for '{worker_entry_path}': {e}"
                                )));
                                return;
                            }
                        };

                        let load_opts = LoadOptions {
                            resolve_delay_imports: true,
                            ..LoadOptions::default()
                        };
                        // SAFETY: Guest PE32+ modules in Entry stage are loaded, invoked, and
                        // detached continuously on this single thread under active `KernelContext`,
                        // `GuestStaticTlsGuard`, and diagnostic VEH.
                        let entry_image = match unsafe {
                            worker_ctx.load_module(&worker_entry_path, Some(load_opts))
                        } {
                            Ok(img) => img,
                            Err(e) => {
                                // SAFETY: Worker thread owns module lifecycle; clean up any loaded modules.
                                unsafe { worker_ctx.unload_modules() };
                                let _ = tx.send(Err(anyhow::anyhow!(
                                    "boot-probe entry '{worker_szvd_display}' (entry '{worker_entry_path}'): {e}"
                                )));
                                return;
                            }
                        };

                        if entry_image.entry_point_rva() == 0 {
                            // SAFETY: Worker thread owns module lifecycle; no guest entry point will run.
                            unsafe { worker_ctx.unload_modules() };
                            let _ = tx.send(Err(anyhow::anyhow!(
                                "entry executable '{worker_entry_path}' has no entry point (AddressOfEntryPoint == 0)"
                            )));
                            return;
                        }

                        let entry_va = entry_image.entry_point_ptr();
                        let pdata_count = worker_ctx.modules().total_runtime_functions();
                        let _ = meta_tx.send((entry_va, pdata_count));

                        #[cfg(all(windows, target_arch = "x86_64"))]
                        DiagnosticVehGuard::snapshot_thread_tls(&entry_image);

                        let entry_base = entry_image.base() as u64;
                        // SAFETY: `entry_image` is mapped and its `AddressOfEntryPoint` is valid Win64 code.
                        // `call_entry_u64_catching_faults` installs the `run_guest_entry_catching_faults`
                        // landing pad for `ExitProcess` and opt-in unhandled guest-fault recovery, and
                        // passes `entry_base` in RCX per Win64 entry convention.
                        let entry_outcome =
                            unsafe { entry_image.call_entry_u64_catching_faults(entry_base) };
                        // Final memory sample before any module or host teardown.
                        worker_mem_ledger.stop();
                        let res = match entry_outcome {
                            Ok(GuestEntryOutcome::Exited(code)) => {
                                let thread_summary = if worker_ctx.worker_fault_count() > 0 {
                                    let summary = worker_ctx.handles().try_thread_summary();
                                    if !thread_summary_has_live_threads(&summary) {
                                        // Never invoke `DllMain(DLL_PROCESS_DETACH)` or TLS detach callbacks
                                        // after a recovered worker fault; unregister `.pdata` and unmap safely.
                                        worker_ctx.unload_without_detach();
                                    }
                                    Some(summary)
                                } else {
                                    // SAFETY: `call_entry_u64_catching_faults` returned cleanly on this thread
                                    // with zero worker faults; detach and unload all modules before `_tls_guard` drops.
                                    unsafe { worker_ctx.unload_modules() };
                                    None
                                };
                                Ok(EntryWorkerOutcome::Exited {
                                    entry_va,
                                    pdata_count,
                                    exit_code: code as i32,
                                    thread_summary,
                                })
                            }
                            Ok(GuestEntryOutcome::Faulted {
                                exception_code,
                                rip,
                            }) => {
                                if let Some(dbg) = worker_debug_state.as_ref() {
                                    dbg.note_fault(
                                        exception_code,
                                        Some(worker_ctx.worker_fault_count()),
                                    );
                                }
                                let fault_rva = lookup_module_base_for_pc(rip)
                                    .map(|base| rip.saturating_sub(base));
                                let thread_summary = worker_ctx.handles().try_thread_summary();
                                if !thread_summary_has_live_threads(&thread_summary) {
                                    // Never invoke `DllMain(DLL_PROCESS_DETACH)` or TLS detach callbacks
                                    // after an unhandled guest fault; unregister `.pdata` and unmap safely.
                                    worker_ctx.unload_without_detach();
                                }
                                Ok(EntryWorkerOutcome::Faulted {
                                    entry_va,
                                    pdata_count,
                                    exception_code,
                                    fault_rva,
                                    thread_summary,
                                })
                            }
                            Err(e) => {
                                // SAFETY: Worker thread owns module lifecycle; clean up after invocation failure.
                                unsafe { worker_ctx.unload_modules() };
                                Err(anyhow::anyhow!("guest entry invocation failed: {e}"))
                            }
                        };
                        let _ = tx.send(res);
                    }) {
                    Ok(handle) => handle,
                    Err(e) => {
                        return Err(anyhow::anyhow!("spawn guest entry worker thread: {e}"));
                    }
                };

                #[cfg(test)]
                let timeout_started = std::time::Instant::now();
                let received = rx.recv_timeout(Duration::from_millis(timeout_ms));
                // A timed-out guest is still running; sample before the host shuts down.
                mem_ledger.stop();
                match received {
                    Ok(Ok(EntryWorkerOutcome::Exited {
                        entry_va,
                        pdata_count,
                        exit_code: code,
                        thread_summary,
                    })) => {
                        let _ = handle.join();
                        let _ = writeln!(out, "Entry Point VA: 0x{entry_va:016X}");
                        let _ = writeln!(out, "Registered .pdata Entries: {pdata_count}");
                        let _ = writeln!(out, "Entry Exit Code: {code}");
                        let _ = writeln!(out, "Status: EXITED");
                        status = BootProbeStatus::Exited;
                        exit_code = Some(code);
                        if let Some(dbg) = debug_state.as_ref() {
                            dbg.note_exited(code, Some(ctx.worker_fault_count()));
                        }
                        if let Some(summary) = thread_summary {
                            let worker_fault_count = ctx.worker_fault_count();
                            if worker_fault_count > 0
                                && let Some(wf) = ctx.first_worker_fault()
                            {
                                let _ = writeln!(
                                    out,
                                    "{}",
                                    format_worker_fault_line(worker_fault_count, wf)
                                );
                            }
                            append_thread_summary(&mut out, &summary);
                            append_recent_hle_calls(&mut out);
                            recent_calls_appended = true;
                            if thread_summary_has_live_threads(&summary) {
                                if let Some(sink) = frame_sink.as_ref() {
                                    sink.request_stop();
                                    sink.flush_pending_readbacks();
                                }
                                session_host_guard.shutdown_now(false);
                                std::mem::forget(_d3d_guard);
                                drop(_kernel_guard);
                                std::mem::forget(ctx);
                                dump_guard.finalize();
                            } else {
                                dump_guard.finalize();
                                session_host_guard.shutdown_now(true);
                            }
                        }
                    }
                    Ok(Ok(EntryWorkerOutcome::Faulted {
                        entry_va,
                        pdata_count,
                        exception_code,
                        fault_rva,
                        thread_summary,
                    })) => {
                        let _ = handle.join();
                        let _ = writeln!(out, "Entry Point VA: 0x{entry_va:016X}");
                        let _ = writeln!(out, "Registered .pdata Entries: {pdata_count}");
                        let name = fault_exception_name(exception_code);
                        match fault_rva {
                            Some(rva) => {
                                let _ = writeln!(
                                    out,
                                    "Status: FAULTED (exception=0x{exception_code:08X} [{name}], rva=0x{rva:X})"
                                );
                            }
                            None => {
                                let _ = writeln!(
                                    out,
                                    "Status: FAULTED (exception=0x{exception_code:08X} [{name}])"
                                );
                            }
                        }
                        let worker_fault_count = ctx.worker_fault_count();
                        if worker_fault_count > 0
                            && let Some(wf) = ctx.first_worker_fault()
                        {
                            let _ = writeln!(
                                out,
                                "{}",
                                format_worker_fault_line(worker_fault_count, wf)
                            );
                        }
                        append_thread_summary(&mut out, &thread_summary);
                        append_recent_hle_calls(&mut out);
                        recent_calls_appended = true;
                        status = BootProbeStatus::Faulted;
                        exit_code = None;
                        fault_exception_code = Some(exception_code);
                        if let Some(dbg) = debug_state.as_ref() {
                            dbg.note_fault(exception_code, Some(worker_fault_count));
                        }
                        if thread_summary_has_live_threads(&thread_summary) {
                            if let Some(sink) = frame_sink.as_ref() {
                                sink.request_stop();
                                sink.flush_pending_readbacks();
                            }
                            session_host_guard.shutdown_now(false);
                            std::mem::forget(_d3d_guard);
                            drop(_kernel_guard);
                            std::mem::forget(ctx);
                            dump_guard.finalize();
                        } else {
                            dump_guard.finalize();
                            session_host_guard.shutdown_now(true);
                        }
                    }
                    Ok(Err(err)) => {
                        let _ = handle.join();
                        return Err(err);
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        if let Ok((entry_va, pdata_count)) = meta_rx.try_recv() {
                            let _ = writeln!(out, "Entry Point VA: 0x{entry_va:016X}");
                            let _ = writeln!(out, "Registered .pdata Entries: {pdata_count}");
                        }
                        let _ = writeln!(out, "Status: TIMEOUT after {timeout_ms} ms");
                        let worker_fault_count = ctx.worker_fault_count();
                        if worker_fault_count > 0
                            && let Some(wf) = ctx.first_worker_fault()
                        {
                            let _ = writeln!(
                                out,
                                "{}",
                                format_worker_fault_line(worker_fault_count, wf)
                            );
                        }
                        append_thread_summary(&mut out, &ctx.handles().try_thread_summary());
                        append_recent_hle_calls(&mut out);
                        recent_calls_appended = true;
                        status = BootProbeStatus::Timeout;
                        if let Some(dbg) = debug_state.as_ref() {
                            dbg.set_phase(crate::debug_channel::BootProbePhase::Timeout);
                        }
                        // Intentionally detach the runaway worker thread, leak `ctx`, and
                        // forget the D3D12 runtime guard so mapped guest code and .pdata spans
                        // are not unmapped under the worker and teardown never blocks on
                        // process-global runtime locks.
                        // Do NOT call `ctx.unload_modules()` here: the live worker thread owns it.
                        if let Some(sink) = frame_sink.as_ref() {
                            sink.request_stop();
                            sink.flush_pending_readbacks();
                        }
                        session_host_guard.shutdown_now(false);
                        std::mem::forget(_d3d_guard);
                        drop(_kernel_guard);
                        std::mem::forget(ctx);
                        dump_guard.finalize();
                        #[cfg(test)]
                        LAST_TIMEOUT_PHASE_MS.store(
                            u64::try_from(timeout_started.elapsed().as_millis())
                                .unwrap_or(u64::MAX),
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                        if let Ok((entry_va, pdata_count)) = meta_rx.try_recv() {
                            let _ = writeln!(out, "Entry Point VA: 0x{entry_va:016X}");
                            let _ = writeln!(out, "Registered .pdata Entries: {pdata_count}");
                        }
                        let worker_fault_count = ctx.worker_fault_count();
                        if worker_fault_count > 0
                            && let Some(wf) = ctx.first_worker_fault()
                        {
                            bail!(
                                "guest entry worker thread terminated unexpectedly without returning an exit code ({})",
                                format_worker_fault_line(worker_fault_count, wf)
                            );
                        }
                        bail!(
                            "guest entry worker thread terminated unexpectedly without returning an exit code"
                        );
                    }
                }
            }
        }
    }

    drop(dump_guard);
    if dump_first_frame.is_some() && matches!(stage, BootStage::Init | BootStage::Entry) {
        out.push_str(&format_first_frame_dump_line(dump_outcome));
    }
    if dump_first_nonblack_frame.is_some() && matches!(stage, BootStage::Init | BootStage::Entry) {
        out.push_str(&format_first_nonblack_frame_dump_line(
            nonblack_dump_outcome,
        ));
    }
    if dump_last_frame.is_some() && matches!(stage, BootStage::Init | BootStage::Entry) {
        out.push_str(&format_last_frame_dump_line(late_dump_outcome));
    }
    if !dump_frame_at.is_empty() && matches!(stage, BootStage::Init | BootStage::Entry) {
        out.push_str(&format_frame_at_dump_lines(late_dump_outcome));
    }

    if trace_hle && !recent_calls_appended && matches!(stage, BootStage::Init | BootStage::Entry) {
        append_recent_hle_calls(&mut out);
    }

    let faults = if matches!(stage, BootStage::Map) {
        BootFaultSummary::default()
    } else {
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            let (host_fault_logs, guest_faults, guest_breakpoints) = veh::snapshot_fault_counts();
            BootFaultSummary {
                host_fault_logs,
                guest_faults,
                guest_breakpoints,
            }
        }
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        {
            BootFaultSummary::default()
        }
    };
    mem_ledger.stop();
    let gpu_milestones = milestones_guard.finalize();
    let host_resources = host_resources_guard.finalize();
    let vk_pipeline_feedback = vk_pipeline_feedback_guard.finalize();
    let fssm_shader_compilation = fssm_guard.finalize();
    let upload_flush = upload_flush_guard.finalize();
    let resource_memory_profile = resource_memory_profile_guard.finalize();
    let execute_indirect = execute_indirect_guard.finalize();
    let xbox_cmdlist_ext_slots = xbox_ext_slots_guard.finalize();
    let dstorage = dstorage_guard.finalize();
    let phase_timers = phase_timers_guard.finalize();
    let rt_timestamps = rt_timestamps_guard.finalize();
    let bvh_telemetry = bvh_telemetry_guard.finalize();
    let bvh_validation = bvh_validation_guard.finalize();
    let bvh_traversal_validate = bvh_traversal_validate_guard.finalize();
    let time_to_first_3d = timeline_guard.finalize();
    let frame_time_stats = frame_time_guard.finalize();
    rebar_telemetry_guard.finalize();
    if let Some(summary) = shader_cache_slot
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone()
    {
        *shader_cache_outcome = Some(summary);
    }
    if let (Some(stats), Some(summary)) = (checkpoint_stats, pipeline_cache_outcome.as_mut()) {
        summary.checkpoints = Some(*stats.lock().unwrap_or_else(|p| p.into_inner()));
    }
    let facts = BootProbeFacts {
        status,
        exit_code,
        fault_exception_code,
        entry: entry_path,
        gpu_runtime,
        faults,
        hle_recent_calls_retained: nyxia_hle::recent_hle_calls(usize::MAX).len(),
        gpu_milestones,
        host_resources,
        fssm_shader_compilation,
        upload_flush,
        resource_memory_profile,
        execute_indirect,
        xbox_cmdlist_ext_slots,
        dstorage,
        pipeline_cache: pipeline_cache_outcome.clone(),
        shader_cache: shader_cache_outcome.clone(),
        vk_pipeline_feedback,
        time_to_first_3d,
        phase_timers,
        rt_timestamps,
        bvh_telemetry,
        bvh_validation,
        bvh_traversal_validate,
        frame_time_stats,
    };
    Ok((out, facts))
}

/// Run `--boot-probe` with verbosity rendering, optional atomic summary JSON, and error-path output.
pub(crate) fn run_boot_probe_cli<W: std::io::Write>(
    opts: &BootProbeCliOptions<'_>,
    out: &mut W,
) -> Result<()> {
    run_boot_probe_cli_inner(
        opts,
        out,
        #[cfg(test)]
        None,
        #[cfg(test)]
        None,
    )
}

pub(super) fn run_boot_probe_cli_inner<W: std::io::Write>(
    opts: &BootProbeCliOptions<'_>,
    out: &mut W,
    #[cfg(test)] injected_host: Option<Arc<dyn HostGpu>>,
    #[cfg(test)] injected_frame_sink: Option<Arc<FrameSink>>,
) -> Result<()> {
    let started = std::time::Instant::now();
    let mut dump_outcome = FirstFrameDumpOutcome::default();
    let mut nonblack_dump_outcome = FirstNonBlackFrameDumpOutcome::default();
    let mut late_dump_outcome = LateFrameDumpOutcome::default();
    let mut milestones_outcome = BootGpuMilestonesSummary::default();
    let mut host_resources_outcome = None;
    let mut fssm_outcome = FssmShaderCompilationSummary::default();
    let mut wave67_outcomes = Wave67ProbeOutcomes::default();
    let mut pipeline_cache_outcome = None;
    let mut shader_cache_outcome = None;
    let mut vk_pipeline_feedback_outcome = None;
    let mut time_to_first_3d_outcome = None;
    let mut phase_timers_outcome = None;
    let mut rt_timestamps_outcome = None;
    let mut bvh_telemetry_outcome = None;
    let mut bvh_validation_outcome = None;
    let mut bvh_traversal_validate_outcome = None;
    let mut frame_time_stats_outcome = None;
    // Headless `--boot-probe` stays ephemeral unless `--save-dir` or `NYXIA_SAVE_DIR`
    // is explicitly provided, and always maps onto the deterministic flat default slot
    // (`<root>/{gamesave,console}`) rather than inheriting a GUI user's active slot from
    // portable `nyxia-config.json`.
    let probe_save_cfg = crate::config::GameSaveConfig::default();
    let effective_save_location =
        resolve_effective_save_root_for_process(opts.save_dir, &probe_save_cfg, false);
    let resolved_save_slot_paths =
        resolve_active_slot_paths(&effective_save_location, &probe_save_cfg)
            .map_err(|e| anyhow::anyhow!("resolve active save slot: {e}"))?;
    let (debug_state, _debug_server) = match opts.debug_channel {
        Some(channel_name) => {
            let state = crate::debug_channel::BootProbeDebugState::new(started);
            let view = crate::debug_channel::DebugSessionView::from_boot_probe(Arc::clone(&state));
            let server = crate::debug_channel::DebugChannelServer::start(
                channel_name,
                view as Arc<dyn crate::debug_channel::DebugDataProvider>,
            )
            .map_err(|err| anyhow::anyhow!("start --debug-channel '{channel_name}': {err}"))?;
            (Some(state), Some(server))
        }
        None => (None, None),
    };
    match run_boot_probe_with_facts_and_dump_inner(
        opts.path,
        opts.entry,
        opts.stage,
        opts.timeout_ms,
        opts.device,
        opts.validation,
        opts.trace_hle,
        opts.dump_first_frame,
        opts.dump_first_nonblack_frame,
        opts.dump_last_frame,
        opts.dump_frame_at,
        opts.pipeline_cache,
        opts.shader_cache,
        resolved_save_slot_paths.as_ref(),
        opts.summary_json.is_some(),
        started,
        debug_state,
        &mut dump_outcome,
        &mut nonblack_dump_outcome,
        &mut late_dump_outcome,
        &mut milestones_outcome,
        &mut host_resources_outcome,
        &mut fssm_outcome,
        &mut wave67_outcomes,
        &mut pipeline_cache_outcome,
        &mut shader_cache_outcome,
        &mut vk_pipeline_feedback_outcome,
        &mut time_to_first_3d_outcome,
        &mut phase_timers_outcome,
        &mut rt_timestamps_outcome,
        &mut bvh_telemetry_outcome,
        &mut bvh_validation_outcome,
        &mut bvh_traversal_validate_outcome,
        &mut frame_time_stats_outcome,
        #[cfg(test)]
        injected_host,
        #[cfg(test)]
        injected_frame_sink,
    ) {
        Ok((report, facts)) => {
            let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            let summary = BootProbeSummary {
                schema_version: BOOT_SUMMARY_SCHEMA_VERSION,
                stage: opts.stage,
                status: facts.status,
                exit_code: facts.exit_code,
                timeout_ms: opts.timeout_ms,
                elapsed_ms,
                entry: Some(facts.entry),
                gpu_runtime: facts.gpu_runtime,
                faults: facts.faults,
                hle: BootHleSummary {
                    trace_requested: opts.trace_hle,
                    recent_calls_retained: facts.hle_recent_calls_retained,
                },
                d3d12: BootD3d12Summary {
                    trace_enabled: opts.d3d12_trace_enabled,
                },
                frames_presented: dump_outcome
                    .frames_presented
                    .max(nonblack_dump_outcome.frames_presented)
                    .max(late_dump_outcome.frames_presented),
                first_frame_dumped: dump_outcome.first_frame_dumped,
                first_frame_dimensions: dump_outcome.first_frame_dimensions,
                first_nonblack_frame_dumped: nonblack_dump_outcome.first_nonblack_frame_dumped,
                first_nonblack_frame_dimensions: nonblack_dump_outcome
                    .first_nonblack_frame_dimensions,
                first_nonblack_frame_index: nonblack_dump_outcome.first_nonblack_frame_index,
                last_frame_dumped: late_dump_outcome.last_frame_dumped,
                last_frame_dimensions: late_dump_outcome.last_frame_dimensions,
                last_frame_index: late_dump_outcome.last_frame_index,
                frame_at_dumps: late_dump_outcome.summary_entries(),
                gpu_milestones: facts.gpu_milestones,
                host_resources: facts.host_resources,
                fssm_shader_compilation: facts.fssm_shader_compilation,
                upload_flush: facts.upload_flush,
                resource_memory_profile: facts.resource_memory_profile,
                execute_indirect: facts.execute_indirect,
                same_root_signature_sets: Some(
                    crate::boot_summary::SameRootSignatureSetsSummary::capture(),
                ),
                xbox_cmdlist_ext_slots: facts.xbox_cmdlist_ext_slots,
                direct_mesh_dispatch: Some(
                    crate::boot_summary::DirectMeshDispatchSummary::capture(),
                ),
                guest_cpu: Some(crate::boot_summary::GuestCpuSummary::capture()),
                console_model: Some(crate::boot_summary::ConsoleModelSummary::from_report(
                    nyxia_hle::console_model::resolve_report(
                        nyxia_hle::console_model::ConsoleModel::SeriesX,
                    ),
                )),
                dstorage: facts.dstorage,
                pipeline_cache: facts.pipeline_cache,
                shader_cache: facts.shader_cache,
                vk_pipeline_feedback: facts.vk_pipeline_feedback,
                time_to_first_3d: facts.time_to_first_3d,
                phase_timers: facts.phase_timers,
                rt_timestamps: facts.rt_timestamps,
                bvh_telemetry: facts.bvh_telemetry,
                bvh_validation: facts.bvh_validation,
                bvh_traversal_validate: facts.bvh_traversal_validate,
                frame_time_stats: facts.frame_time_stats,
                rebar_allocator: wave67_outcomes.rebar_allocator,
                rebar_d3d12: wave67_outcomes.rebar_d3d12,
                shadow_slabs_by_origin: wave67_outcomes.shadow_slabs_by_origin,
                vram_residency: wave67_outcomes.inline_textures.map(|inline_textures| {
                    crate::boot_summary::VramResidencySummary {
                        inline_textures,
                        buffer_residency: wave67_outcomes.buffer_residency.unwrap_or_default(),
                    }
                }),
                shadow_ownership: None,
                pso_lead_time: nyxia_d3d12::snapshot_global_pso_lead_time()
                    .map(|s| crate::boot_summary::PsoLeadTimeSummary::from_snapshot(&s)),
                memory_ledger: wave67_outcomes.mem_ledger.summary(),
                frame_cost: crate::boot_summary::FrameCostSummary::capture(
                    crate::boot_summary::SummarySnapshot::Final,
                ),
            };
            if let Some(path) = opts.summary_json {
                write_summary_json(path, &summary)?;
            }
            emit_xbox_pre_heaps_slot_calls(summary.gpu_milestones.xbox_pre_heaps_slot_calls);
            emit_wave67_telemetry_stderr(
                &wave67_outcomes.stderr,
                opts.d3d12_trace_enabled,
                opts.trace_hle,
            );
            emit_rebar_telemetry_stderr(
                summary.rebar_allocator,
                summary.rebar_d3d12,
                summary.shadow_slabs_by_origin,
                opts.d3d12_trace_enabled,
            );
            emit_pipeline_cache_zero_hit_warning(
                summary.pipeline_cache.as_ref(),
                summary.vk_pipeline_feedback.as_ref(),
            );
            if matches!(opts.verbosity, BootVerbosity::Quiet)
                && let Some(dump_err) = &dump_outcome.error
            {
                eprintln!("[nyxia-boot] warning: --dump-first-frame failed: {dump_err}");
            }
            if matches!(opts.verbosity, BootVerbosity::Quiet)
                && let Some(dump_err) = &nonblack_dump_outcome.error
            {
                eprintln!("[nyxia-boot] warning: --dump-first-nonblack-frame failed: {dump_err}");
            }
            if matches!(opts.verbosity, BootVerbosity::Quiet)
                && let Some(dump_err) = &late_dump_outcome.last_frame_error
            {
                eprintln!("[nyxia-boot] warning: --dump-last-frame failed: {dump_err}");
            }
            if matches!(opts.verbosity, BootVerbosity::Quiet) {
                for entry in &late_dump_outcome.frame_at {
                    if let Some(dump_err) = &entry.error {
                        eprintln!(
                            "[nyxia-boot] warning: --dump-frame-at target={} failed: {dump_err}",
                            entry.target_frame
                        );
                    }
                }
            }
            let rendered = render_boot_probe_stdout(&report, &summary, opts.verbosity);
            crate::write_report_and_flush(&mut *out, &rendered)?;
            if facts.status == BootProbeStatus::Faulted {
                let code = facts.fault_exception_code.unwrap_or(0);
                bail!("guest faulted during boot-probe entry (exception=0x{code:08X})");
            }
            Ok(())
        }
        Err(err) => {
            let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            let mut summary = BootProbeSummary::error(
                opts.stage,
                opts.timeout_ms,
                elapsed_ms,
                opts.trace_hle,
                opts.d3d12_trace_enabled,
            );
            summary.frames_presented = dump_outcome
                .frames_presented
                .max(nonblack_dump_outcome.frames_presented)
                .max(late_dump_outcome.frames_presented);
            summary.first_frame_dumped = dump_outcome.first_frame_dumped;
            summary.first_frame_dimensions = dump_outcome.first_frame_dimensions;
            summary.first_nonblack_frame_dumped = nonblack_dump_outcome.first_nonblack_frame_dumped;
            summary.first_nonblack_frame_dimensions =
                nonblack_dump_outcome.first_nonblack_frame_dimensions;
            summary.first_nonblack_frame_index = nonblack_dump_outcome.first_nonblack_frame_index;
            summary.last_frame_dumped = late_dump_outcome.last_frame_dumped;
            summary.last_frame_dimensions = late_dump_outcome.last_frame_dimensions;
            summary.last_frame_index = late_dump_outcome.last_frame_index;
            summary.frame_at_dumps = late_dump_outcome.summary_entries();
            summary.gpu_milestones = milestones_outcome;
            summary.host_resources = host_resources_outcome;
            summary.fssm_shader_compilation = fssm_outcome;
            summary.upload_flush = wave67_outcomes.upload_flush;
            summary.resource_memory_profile = wave67_outcomes.resource_memory_profile;
            summary.execute_indirect = wave67_outcomes.execute_indirect;
            summary.same_root_signature_sets =
                Some(crate::boot_summary::SameRootSignatureSetsSummary::capture());
            summary.xbox_cmdlist_ext_slots = wave67_outcomes.xbox_cmdlist_ext_slots;
            summary.direct_mesh_dispatch =
                Some(crate::boot_summary::DirectMeshDispatchSummary::capture());
            summary.guest_cpu = Some(crate::boot_summary::GuestCpuSummary::capture());
            summary.console_model = Some(crate::boot_summary::ConsoleModelSummary::from_report(
                nyxia_hle::console_model::resolve_report(
                    nyxia_hle::console_model::ConsoleModel::SeriesX,
                ),
            ));
            summary.dstorage = wave67_outcomes.dstorage;
            summary.pipeline_cache = pipeline_cache_outcome;
            summary.shader_cache = shader_cache_outcome;
            summary.vk_pipeline_feedback = vk_pipeline_feedback_outcome;
            summary.time_to_first_3d = time_to_first_3d_outcome;
            summary.phase_timers = phase_timers_outcome;
            summary.rt_timestamps = rt_timestamps_outcome;
            summary.bvh_telemetry = bvh_telemetry_outcome;
            summary.bvh_validation = bvh_validation_outcome;
            summary.bvh_traversal_validate = bvh_traversal_validate_outcome;
            summary.frame_time_stats = frame_time_stats_outcome;
            summary.rebar_allocator = wave67_outcomes.rebar_allocator;
            summary.rebar_d3d12 = wave67_outcomes.rebar_d3d12;
            summary.shadow_slabs_by_origin = wave67_outcomes.shadow_slabs_by_origin;
            summary.vram_residency = wave67_outcomes.inline_textures.map(|inline_textures| {
                crate::boot_summary::VramResidencySummary {
                    inline_textures,
                    buffer_residency: wave67_outcomes.buffer_residency.unwrap_or_default(),
                }
            });
            summary.memory_ledger = wave67_outcomes.mem_ledger.summary();
            let mut err = err;
            if let Some(dump_err) = &dump_outcome.error {
                err = err.context(format!("non-fatal --dump-first-frame error: {dump_err}"));
            }
            if let Some(dump_err) = &nonblack_dump_outcome.error {
                err = err.context(format!(
                    "non-fatal --dump-first-nonblack-frame error: {dump_err}"
                ));
            }
            if let Some(dump_err) = &late_dump_outcome.last_frame_error {
                err = err.context(format!("non-fatal --dump-last-frame error: {dump_err}"));
            }
            for entry in &late_dump_outcome.frame_at {
                if let Some(dump_err) = &entry.error {
                    err = err.context(format!(
                        "non-fatal --dump-frame-at target={} error: {dump_err}",
                        entry.target_frame
                    ));
                }
            }
            if let Some(path) = opts.summary_json
                && let Err(write_err) = write_summary_json(path, &summary)
            {
                err = err.context(format!(
                    "also failed to write --probe-summary-json '{}': {write_err:#}",
                    path.display()
                ));
            }
            emit_xbox_pre_heaps_slot_calls(summary.gpu_milestones.xbox_pre_heaps_slot_calls);
            emit_wave67_telemetry_stderr(
                &wave67_outcomes.stderr,
                opts.d3d12_trace_enabled,
                opts.trace_hle,
            );
            emit_rebar_telemetry_stderr(
                summary.rebar_allocator,
                summary.rebar_d3d12,
                summary.shadow_slabs_by_origin,
                opts.d3d12_trace_enabled,
            );
            emit_pipeline_cache_zero_hit_warning(
                summary.pipeline_cache.as_ref(),
                summary.vk_pipeline_feedback.as_ref(),
            );
            if matches!(opts.verbosity, BootVerbosity::Quiet) {
                let rendered = render_boot_probe_stdout("", &summary, opts.verbosity);
                if let Err(out_err) = crate::write_report_and_flush(&mut *out, &rendered) {
                    err = err.context(format!(
                        "also failed to write quiet --boot-probe summary line to stdout: {out_err}"
                    ));
                }
            }
            Err(err)
        }
    }
}

fn emit_pipeline_cache_zero_hit_warning(
    pipeline_cache: Option<&PipelineCacheSummary>,
    feedback: Option<&VkPipelineFeedbackSummary>,
) {
    if let (Some(pc), Some(fb)) = (pipeline_cache, feedback)
        && let Some(warn) = format_pipeline_cache_zero_hit_warning(pc.driver_retained_data, fb)
    {
        eprintln!("{warn}");
    }
}

struct OsWatchedBufferMemory {
    memory: Arc<dyn nyxia_os::HostMemory>,
    page_watch: Arc<dyn nyxia_os::PageWatch>,
    region: Option<nyxia_os::VirtualRegion>,
    handle: Option<nyxia_os::WatchHandle>,
}

impl nyxia_d3d12::exports::WatchedBufferMemory for OsWatchedBufferMemory {
    fn base_addr(&self) -> usize {
        self.region
            .as_ref()
            .map_or(0, nyxia_os::VirtualRegion::base)
    }

    fn capacity(&self) -> usize {
        self.region
            .as_ref()
            .map_or(0, nyxia_os::VirtualRegion::size)
    }

    fn page_size(&self) -> usize {
        self.memory.page_size()
    }

    fn poll_dirty_pages(&self, reset: bool) -> nyxia_d3d12::exports::DirtyPagePoll {
        let Some(handle) = self.handle.as_ref() else {
            return nyxia_d3d12::exports::DirtyPagePoll::Overflow;
        };
        match self.page_watch.poll_dirty_pages(handle, reset) {
            Ok(pages) => nyxia_d3d12::exports::DirtyPagePoll::Pages(pages),
            Err(_) => nyxia_d3d12::exports::DirtyPagePoll::Overflow,
        }
    }

    fn reset_dirty_pages(&self) {
        if let Some(handle) = self.handle.as_ref() {
            let _ = self.page_watch.reset_dirty_pages(handle);
        }
    }
}

impl Drop for OsWatchedBufferMemory {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = self.page_watch.unregister_watch(handle);
        }
        if let Some(region) = self.region.take() {
            let _ = self.memory.free(region);
        }
    }
}

pub(super) struct OsDirtyPageTracker {
    memory: Arc<dyn nyxia_os::HostMemory>,
    page_watch: Arc<dyn nyxia_os::PageWatch>,
}

impl OsDirtyPageTracker {
    pub(super) fn default_platform() -> Arc<Self> {
        Arc::new(Self {
            memory: Arc::from(nyxia_os::default_memory()),
            page_watch: Arc::from(nyxia_os::default_page_watch()),
        })
    }
}

impl nyxia_d3d12::exports::DirtyPageTracker for OsDirtyPageTracker {
    fn allocate_watched(
        &self,
        min_size: usize,
    ) -> Option<Box<dyn nyxia_d3d12::exports::WatchedBufferMemory>> {
        if min_size == 0 {
            return None;
        }
        let gran = self
            .memory
            .allocation_granularity()
            .max(nyxia_os::ALLOCATION_GRANULARITY);
        let rem = min_size % gran;
        let alloc_size = if rem == 0 {
            min_size
        } else {
            min_size.checked_add(gran - rem)?
        };
        let region = self.memory.reserve_watched(alloc_size, 0).ok()?;
        if self
            .memory
            .commit(
                &region,
                0,
                alloc_size,
                nyxia_os::MemoryProtection::ReadWrite,
            )
            .is_err()
        {
            let _ = self.memory.free(region);
            return None;
        }
        let Ok(handle) = self.page_watch.register_watch(&region, None) else {
            let _ = self.memory.free(region);
            return None;
        };
        if self.page_watch.reset_dirty_pages(&handle).is_err() {
            let _ = self.page_watch.unregister_watch(handle);
            let _ = self.memory.free(region);
            return None;
        }
        Some(Box::new(OsWatchedBufferMemory {
            memory: Arc::clone(&self.memory),
            page_watch: Arc::clone(&self.page_watch),
            region: Some(region),
            handle: Some(handle),
        }))
    }
}

pub(super) fn build_boot_d3d12_context(
    host: Arc<dyn HostGpu>,
    frame_sink: Arc<FrameSink>,
    event_signaler: Option<nyxia_d3d12::EventSignalerCallback>,
    kernel: &Arc<KernelContext>,
) -> Arc<D3D12RuntimeContext> {
    crate::runtime::build_d3d12_runtime_context(host, frame_sink, event_signaler, kernel)
        .with_dirty_page_tracker(OsDirtyPageTracker::default_platform())
}

fn build_runtime_with_session_host(
    kernel: &Arc<KernelContext>,
    raw_host: Arc<dyn HostGpu>,
    frame_sink: Arc<FrameSink>,
) -> (
    Arc<D3D12RuntimeContext>,
    Arc<SessionHostGpu>,
    String,
    Option<Arc<crate::runtime::RebarGpuHeapAllocator>>,
) {
    let session_host = Arc::new(SessionHostGpu::new(raw_host));
    let session_host_for_rebar: Arc<dyn HostGpu> = Arc::clone(&session_host) as Arc<dyn HostGpu>;
    let rebar_allocator =
        crate::runtime::maybe_install_rebar_allocator(&session_host_for_rebar, kernel);
    let adapter_name = session_host.adapter_info().name.clone();
    let kernel_for_events = Arc::clone(kernel);
    let event_signaler = Arc::new(move |handle_val: u64| {
        let _ = kernel_for_events.set_event(handle_val);
    });
    let d3d_ctx = build_boot_d3d12_context(
        Arc::clone(&session_host) as Arc<dyn HostGpu>,
        frame_sink,
        Some(event_signaler),
        kernel,
    );
    (d3d_ctx, session_host, adapter_name, rebar_allocator)
}

struct InitializedD3d12Runtime {
    context: Arc<D3D12RuntimeContext>,
    session_host: Arc<SessionHostGpu>,
    vk_host: Arc<VkHost>,
    adapter_name: String,
    pipeline_cache_saver: Option<PipelineCacheSaver>,
    pipeline_cache: Option<PipelineCacheSummary>,
    shader_cache_saver: Option<ShaderCacheSaver>,
    usage_saver: Option<UsageJournalSaver>,
    renderdoc_target_guard: Option<nyxia_d3d12::RenderDocVulkanTargetGuard>,
    dstorage_notify_guard: Option<crate::runtime::DStorageWriteNotifierGuard>,
    rebar_allocator: Option<Arc<crate::runtime::RebarGpuHeapAllocator>>,
}

fn init_d3d12_runtime(
    kernel: &Arc<KernelContext>,
    device: Option<usize>,
    validation: bool,
    pipeline_cache: Option<&Path>,
    shader_cache: Option<&Path>,
) -> Result<InitializedD3d12Runtime> {
    let shader_cache_path = resolve_shader_cache_path(shader_cache, pipeline_cache);
    let usage_path = resolve_usage_journal_path(pipeline_cache);
    let (host_res, shader_loaded, usage_loaded) = std::thread::scope(|s| {
        let sc_handle = shader_cache_path
            .as_deref()
            .map(|sp| s.spawn(move || nyxia_d3d12::ShaderCache::load_from_path(sp)));
        // Loaded beside the spvcache so the tiny journal never extends the critical path.
        let uj_handle = usage_path
            .as_deref()
            .map(|up| s.spawn(move || load_usage_journal(up)));
        let host_res = (|| -> Result<(
            Arc<dyn HostGpu>,
            Arc<VkHost>,
            Option<PipelineCacheSaver>,
            Option<PipelineCacheSummary>,
            Option<nyxia_d3d12::RenderDocVulkanTargetGuard>,
        )> {
            let vk_ctx = GantryContext::new(validation, device, None)
                .map_err(|e| anyhow::anyhow!("Vulkan 1.3 initialization failed: {e}"))?;
            if let Some(cache_path) = pipeline_cache {
                let pc_started = std::time::Instant::now();
                let (initial_bytes, load_outcome, load_warn) =
                    load_pipeline_cache_bytes_with_outcome(cache_path);
                if let Some(warn) = load_warn {
                    eprintln!("[nyxia-pipeline-cache] warning: {warn}");
                }
                let vk_host = Arc::new(
                    VkHost::with_pipeline_cache(vk_ctx, &initial_bytes)
                        .map_err(|e| anyhow::anyhow!("Gantry VkHost creation failed: {e}"))?,
                );
                nyxia_d3d12::trace::record_vk_pipeline_cache_init_duration(pc_started.elapsed());
                let rdoc_guard = nyxia_d3d12::register_renderdoc_vulkan_target(
                    crate::runtime::extract_raw_vk_instance(&vk_host),
                    0,
                );
                let cache_init_status = vk_host.pipeline_cache_init_status();
                let cache_summary =
                    PipelineCacheSummary::from_init_status(cache_init_status, load_outcome);
                let cache_init_info = PipelineCacheInitInfo::from_summary(&cache_summary);
                eprintln!("{}", format_pipeline_cache_init_diagnostic(&cache_summary));
                #[cfg(windows)]
                if let Some(warn) = current_exe_amd_pipeline_cache_warning(
                    vk_host.adapter_info().vendor_id,
                    initial_bytes.len(),
                ) {
                    eprintln!("{warn}");
                }
                let mut saver =
                    PipelineCacheSaver::for_vk_host(cache_path.to_path_buf(), Arc::clone(&vk_host));
                saver.set_init_info(cache_init_info);
                saver.start_checkpoints(Arc::clone(&vk_host));
                Ok((
                    Arc::clone(&vk_host) as Arc<dyn HostGpu>,
                    vk_host,
                    Some(saver),
                    Some(cache_summary),
                    Some(rdoc_guard),
                ))
            } else {
                let pc_started = std::time::Instant::now();
                let vk_host = Arc::new(
                    VkHost::new(vk_ctx)
                        .map_err(|e| anyhow::anyhow!("Gantry VkHost creation failed: {e}"))?,
                );
                nyxia_d3d12::trace::record_vk_pipeline_cache_init_duration(pc_started.elapsed());
                let rdoc_guard = nyxia_d3d12::register_renderdoc_vulkan_target(
                    crate::runtime::extract_raw_vk_instance(&vk_host),
                    0,
                );
                let cache_init_status = vk_host.pipeline_cache_init_status();
                if cache_init_status.was_replaced_with_empty() {
                    let cache_summary = PipelineCacheSummary::from_init_status(
                        cache_init_status,
                        PipelineCacheLoadOutcome::Missing,
                    );
                    eprintln!("{}", format_pipeline_cache_init_diagnostic(&cache_summary));
                }
                Ok((
                    Arc::clone(&vk_host) as Arc<dyn HostGpu>,
                    vk_host,
                    None,
                    None,
                    Some(rdoc_guard),
                ))
            }
        })();
        let shader_loaded = sc_handle.map(|h| {
            h.join().unwrap_or_else(|_| {
                (
                    nyxia_d3d12::ShaderCache::new(),
                    nyxia_d3d12::ShaderDiskCacheLoadOutcome {
                        status: nyxia_d3d12::ShaderDiskCacheLoadStatus::ReadFailed,
                        loaded_compiled: 0,
                        loaded_exceeded_budget: 0,
                        loaded_failed: 0,
                        loaded_by_bucket: [0; nyxia_d3d12::TRANSLATOR_BUCKET_COUNT],
                        dropped_by_bucket: [0; nyxia_d3d12::TRANSLATOR_BUCKET_COUNT],
                        file_bytes: 0,
                    },
                )
            })
        });
        // A panicked load thread just means no journal this session (hint only).
        let usage_loaded = uj_handle.and_then(|h| h.join().ok());
        (host_res, shader_loaded, usage_loaded)
    });
    let (host, vk_host, mut pipeline_cache_saver, pipeline_cache_summary, renderdoc_target_guard) =
        host_res?;
    let (mut context, session_host, adapter_name, rebar_allocator) =
        build_runtime_with_session_host(kernel, host, Arc::new(FrameSink::new()));
    if let Some(saver) = pipeline_cache_saver.as_mut() {
        saver.set_pipeline_creations(session_host.pipeline_creations_counter());
    }
    let shader_cache_saver = match (shader_cache_path, shader_loaded) {
        (Some(sp), Some((loaded, load_outcome))) => {
            eprintln!("{}", format_shader_cache_load_diagnostic(load_outcome));
            let shared = Arc::new(loaded);
            context = context.with_shader_cache(Arc::clone(&shared));
            Some(ShaderCacheSaver::new(sp, shared, load_outcome))
        }
        _ => None,
    };
    let usage_saver = match (usage_path, usage_loaded) {
        (Some(up), Some((journal, outcome))) => {
            eprintln!("{}", format_usage_journal_load_diagnostic(outcome));
            context = context.with_usage_journal(Arc::clone(&journal));
            Some(UsageJournalSaver::new(up, journal))
        }
        _ => None,
    };
    if let Some(alloc) = rebar_allocator.as_ref() {
        crate::runtime::install_rebar_context_wiring(&context, alloc);
    }
    let dstorage_notify_guard = Some(crate::runtime::install_dstorage_write_notifier(&context));
    Ok(InitializedD3d12Runtime {
        context,
        session_host,
        vk_host,
        adapter_name,
        pipeline_cache_saver,
        pipeline_cache: pipeline_cache_summary,
        shader_cache_saver,
        usage_saver,
        renderdoc_target_guard,
        dstorage_notify_guard,
        rebar_allocator,
    })
}
