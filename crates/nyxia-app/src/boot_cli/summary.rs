//! Boot-probe facts, telemetry delta guards, fault classification, and thread summaries.

use std::fmt::Write as _;
use std::sync::Arc;

use crate::boot_summary::{
    BootFaultSummary, BootGpuMilestonesSummary, BootProbeStatus, BvhTelemetrySummary,
    BvhTraversalValidateSummary, BvhValidationSummary, DStorageSummary, ExecuteIndirectSummary,
    FssmShaderCompilationSummary, GpuRuntimeKind, HostResourcesSummary, PhaseTimersSummary,
    PipelineCacheSummary, RebarAllocatorSummary, RebarD3d12Summary, ResourceCounterSummary,
    ResourceMemoryProfileSummary, RtTimestampsSummary, ShaderCacheSummary,
    ShadowSlabsByOriginSummary, TimeToFirst3dSummary, TimeToFirst3dTracker, UploadFlushSummary,
    VkPipelineFeedbackSummary, Wave67StderrTelemetry, XboxExtSlotSummary, dstorage_telemetry_delta,
    xbox_ext_slot_stats_delta, xbox_ext_slot_summaries_from_stats,
};
use crate::pipeline_cache::{PipelineCacheSaver, ShaderCacheSaver, UsageJournalSaver};
use nyxia_d3d12::SessionHostGpu;
use nyxia_hle::lookup_module_base_for_pc;

/// RAII guard that configures `nyxia_hle` stderr tracing for the scope of a boot probe
/// and restores the prior setting on drop.
pub(super) struct HleTraceStderrGuard {
    prev: bool,
}

impl HleTraceStderrGuard {
    pub(super) fn new(enabled: bool) -> Self {
        let prev = nyxia_hle::hle_trace_stderr_enabled();
        nyxia_hle::set_hle_trace_stderr(enabled);
        Self { prev }
    }
}

impl Drop for HleTraceStderrGuard {
    fn drop(&mut self) {
        nyxia_hle::set_hle_trace_stderr(self.prev);
    }
}

pub(super) fn append_recent_hle_calls(out: &mut String) {
    let calls = nyxia_hle::recent_hle_calls(32);
    out.push_str("Recent HLE Calls:\n");
    if calls.is_empty() {
        out.push_str("  (none)\n");
    } else {
        for call in calls {
            let _ = writeln!(out, "  {call}");
        }
    }
}

pub(super) fn append_thread_summary(out: &mut String, summary: &nyxia_hle::handles::ThreadSummary) {
    let _ = writeln!(
        out,
        "Thread Summary: created={} running={} suspended={} exited={} open_thread_handles={} unknown={} table_contended={}",
        summary.created,
        summary.running,
        summary.suspended,
        summary.exited,
        summary.open_thread_handles,
        summary.unknown,
        summary.table_contended
    );
    if summary.table_contended {
        out.push_str("Pending Thread Handles: (unavailable)\n");
        return;
    }
    if summary.open_thread_handles == 0 {
        out.push_str("Pending Thread Handles: (none)\n");
        return;
    }
    let shown = summary
        .pending_handles
        .iter()
        .map(|handle| format!("{handle:#x}"))
        .collect::<Vec<_>>()
        .join(", ");
    let extra = summary
        .open_thread_handles
        .saturating_sub(summary.pending_handles.len());
    if extra > 0 {
        let _ = writeln!(out, "Pending Thread Handles: {shown} (+{extra} more)");
    } else {
        let _ = writeln!(out, "Pending Thread Handles: {shown}");
    }
}

pub(super) struct SessionHostShutdownGuard {
    pub(super) host: Option<Arc<SessionHostGpu>>,
    pub(super) renderdoc_target_guard: Option<nyxia_d3d12::RenderDocVulkanTargetGuard>,
    pub(super) pipeline_cache_saver: Option<PipelineCacheSaver>,
    pub(super) shader_cache_saver: Option<ShaderCacheSaver>,
    pub(super) usage_saver: Option<UsageJournalSaver>,
    pub(super) shader_cache_out: Option<Arc<std::sync::Mutex<Option<ShaderCacheSummary>>>>,
    pub(super) debug_state: Option<Arc<crate::debug_channel::BootProbeDebugState>>,
    pub(super) quiesce: bool,
}

impl SessionHostShutdownGuard {
    pub(super) fn shutdown_now(&mut self, quiesce: bool) {
        // Transition the debug channel to `"shutting_down"` before `wait_idle()`, resource
        // release, or cache saving begins, even when `shutdown_now` is invoked explicitly before
        // `_debug_shutdown_guard` drops.
        if let Some(dbg) = self.debug_state.as_ref() {
            dbg.note_shutting_down();
        }
        // Clear any registered RenderDoc Vulkan target strictly BEFORE shutting down or dropping
        // `VkHost` so no capture call can dereference a destroyed `VkInstance`.
        drop(self.renderdoc_target_guard.take());
        if let Some(host) = self.host.take() {
            if self.pipeline_cache_saver.is_some() {
                host.shutdown_and_release_resources(quiesce);
            } else {
                host.shutdown_quiesce(quiesce);
            }
        }
        if let Some(mut saver) = self.usage_saver.take() {
            // Tiny and GPU-independent: persist the bind history before the larger caches.
            saver.save_once();
        }
        if let Some(mut saver) = self.shader_cache_saver.take() {
            saver.save_once();
            if let Some(slot) = &self.shader_cache_out {
                *slot.lock().unwrap_or_else(|p| p.into_inner()) = Some(saver.summary());
            }
            drop(saver);
        }
        if let Some(mut saver) = self.pipeline_cache_saver.take() {
            saver.save_once();
        }
    }
}

impl Drop for SessionHostShutdownGuard {
    fn drop(&mut self) {
        self.shutdown_now(self.quiesce);
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn fault_exception_name(code: u32) -> &'static str {
    match code {
        nyxia_hle::EXCEPTION_ACCESS_VIOLATION => "EXCEPTION_ACCESS_VIOLATION",
        nyxia_hle::EXCEPTION_ILLEGAL_INSTRUCTION => "EXCEPTION_ILLEGAL_INSTRUCTION",
        nyxia_hle::EXCEPTION_INT_DIVIDE_BY_ZERO => "EXCEPTION_INT_DIVIDE_BY_ZERO",
        nyxia_hle::EXCEPTION_PRIV_INSTRUCTION => "EXCEPTION_PRIV_INSTRUCTION",
        nyxia_hle::EXCEPTION_STACK_OVERFLOW => "EXCEPTION_STACK_OVERFLOW",
        nyxia_hle::EXCEPTION_BREAKPOINT => "EXCEPTION_BREAKPOINT",
        nyxia_hle::EXCEPTION_SINGLE_STEP => "EXCEPTION_SINGLE_STEP",
        _ => "UNKNOWN_EXCEPTION",
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn fault_exception_name(_code: u32) -> &'static str {
    "UNKNOWN_EXCEPTION"
}

pub(crate) fn format_worker_fault_line(
    count: u64,
    fault: nyxia_hle::kernel::GuestFaultInfo,
) -> String {
    let name = fault_exception_name(fault.exception_code);
    match lookup_module_base_for_pc(fault.rip).map(|base| fault.rip.saturating_sub(base)) {
        Some(rva) => format!(
            "Worker Faults Recovered: count={count} first_tid={} exception=0x{:08X} [{name}] rva=0x{rva:X}",
            fault.thread_id, fault.exception_code
        ),
        None => format!(
            "Worker Faults Recovered: count={count} first_tid={} exception=0x{:08X} [{name}]",
            fault.thread_id, fault.exception_code
        ),
    }
}

pub(crate) fn thread_summary_has_live_threads(summary: &nyxia_hle::handles::ThreadSummary) -> bool {
    summary.table_contended
        || summary.running > 0
        || summary.suspended > 0
        || summary.unknown > 0
        || summary.created > summary.exited as u64
}

/// Structured facts collected alongside the human-readable boot-probe report.
pub(crate) struct BootProbeFacts {
    pub(super) status: BootProbeStatus,
    pub(super) exit_code: Option<i32>,
    pub(super) fault_exception_code: Option<u32>,
    pub(super) entry: String,
    pub(super) gpu_runtime: GpuRuntimeKind,
    pub(super) faults: BootFaultSummary,
    pub(super) hle_recent_calls_retained: usize,
    pub(super) gpu_milestones: BootGpuMilestonesSummary,
    pub(super) host_resources: Option<HostResourcesSummary>,
    pub(super) fssm_shader_compilation: FssmShaderCompilationSummary,
    pub(super) upload_flush: UploadFlushSummary,
    pub(super) resource_memory_profile: ResourceMemoryProfileSummary,
    pub(super) execute_indirect: ExecuteIndirectSummary,
    pub(super) xbox_cmdlist_ext_slots: Vec<XboxExtSlotSummary>,
    pub(super) dstorage: DStorageSummary,
    pub(super) pipeline_cache: Option<PipelineCacheSummary>,
    pub(super) shader_cache: Option<ShaderCacheSummary>,
    pub(super) vk_pipeline_feedback: Option<VkPipelineFeedbackSummary>,
    pub(super) time_to_first_3d: Option<TimeToFirst3dSummary>,
    pub(super) phase_timers: Option<PhaseTimersSummary>,
    pub(super) rt_timestamps: Option<RtTimestampsSummary>,
    pub(super) bvh_telemetry: Option<BvhTelemetrySummary>,
    pub(super) bvh_validation: Option<BvhValidationSummary>,
    pub(super) bvh_traversal_validate: Option<BvhTraversalValidateSummary>,
    pub(super) frame_time_stats: Option<crate::boot_summary::FrameTimeStatsSummary>,
}

/// Aggregated Wave 67 telemetry outcomes populated by RAII delta guards during a boot probe.
///
/// Retains both the privacy-safe JSON summaries and the underlying delta/raw snapshots needed by
/// the shutdown `stderr` formatters so they render the exact delta window without reconstruction.
#[derive(Debug, Default)]
pub(super) struct Wave67ProbeOutcomes {
    /// The probe's memory ledger; disabled unless `NYXIA_MEM_LEDGER=1`.
    pub(super) mem_ledger: std::sync::Arc<crate::mem_ledger::MemLedger>,
    pub(super) upload_flush: UploadFlushSummary,
    pub(super) resource_memory_profile: ResourceMemoryProfileSummary,
    pub(super) execute_indirect: ExecuteIndirectSummary,
    pub(super) xbox_cmdlist_ext_slots: Vec<XboxExtSlotSummary>,
    pub(super) dstorage: DStorageSummary,
    pub(super) rebar_allocator: Option<RebarAllocatorSummary>,
    pub(super) rebar_d3d12: Option<RebarD3d12Summary>,
    pub(super) shadow_slabs_by_origin: Option<ShadowSlabsByOriginSummary>,
    pub(super) inline_textures: Option<crate::boot_summary::InlineTextureResidencySummary>,
    pub(super) buffer_residency: Option<crate::boot_summary::BufferResidencySummary>,
    pub(super) stderr: Wave67StderrTelemetry,
}

fn counter_summary_from_snapshot(
    snapshot: nyxia_d3d12::ResourceCounterSnapshot,
) -> ResourceCounterSummary {
    ResourceCounterSummary {
        live: snapshot.live,
        peak: snapshot.peak,
        created: snapshot.created,
        destroyed: snapshot.destroyed,
    }
}

pub(crate) fn host_resources_summary_from_stats(
    stats: nyxia_d3d12::SessionHostResourceStats,
) -> HostResourcesSummary {
    HostResourcesSummary {
        command_lists: counter_summary_from_snapshot(stats.command_lists),
        buffers: counter_summary_from_snapshot(stats.buffers),
        textures: counter_summary_from_snapshot(stats.textures),
        texture_views: counter_summary_from_snapshot(stats.texture_views),
        graphics_pipelines: counter_summary_from_snapshot(stats.graphics_pipelines),
        compute_pipelines: counter_summary_from_snapshot(stats.compute_pipelines),
        heaps: counter_summary_from_snapshot(stats.heaps),
        descriptor_heaps: counter_summary_from_snapshot(stats.descriptor_heaps),
        fences: counter_summary_from_snapshot(stats.fences),
        root_signatures: counter_summary_from_snapshot(stats.root_signatures),
        live_buffer_bytes: stats.live_buffer_bytes,
        peak_buffer_bytes: stats.peak_buffer_bytes,
        live_texture_estimated_bytes: stats.live_texture_estimated_bytes,
        peak_texture_estimated_bytes: stats.peak_texture_estimated_bytes,
        live_heap_bytes: stats.live_heap_bytes,
        peak_heap_bytes: stats.peak_heap_bytes,
    }
}

pub(crate) fn fssm_summary_delta(
    after: nyxia_d3d12::FssmEmitCounters,
    before: nyxia_d3d12::FssmEmitCounters,
) -> FssmShaderCompilationSummary {
    FssmShaderCompilationSummary {
        strict_ok: after.strict_ok.saturating_sub(before.strict_ok),
        approx_fallback_ok: after
            .approx_fallback_ok
            .saturating_sub(before.approx_fallback_ok),
        bvh_software_ok: after.bvh_software_ok.saturating_sub(before.bvh_software_ok),
        approx_and_bvh_software_ok: after
            .approx_and_bvh_software_ok
            .saturating_sub(before.approx_and_bvh_software_ok),
        bvh_stub_fallback_ok: after
            .bvh_stub_fallback_ok
            .saturating_sub(before.bvh_stub_fallback_ok),
        approx_and_bvh_stub_ok: after
            .approx_and_bvh_stub_ok
            .saturating_sub(before.approx_and_bvh_stub_ok),
    }
}

pub(super) struct HostResourcesSnapshotGuard<'a> {
    pub(super) host: Option<Arc<SessionHostGpu>>,
    pub(super) out: &'a mut Option<HostResourcesSummary>,
    pub(super) out_buffer_residency: &'a mut Option<crate::boot_summary::BufferResidencySummary>,
    pub(super) finalized: bool,
}

impl HostResourcesSnapshotGuard<'_> {
    pub(super) fn finalize(&mut self) -> Option<HostResourcesSummary> {
        if !self.finalized {
            self.finalized = true;
            if let Some(host) = self.host.as_ref() {
                let stats = host.resource_stats();
                *self.out = Some(host_resources_summary_from_stats(stats));
                *self.out_buffer_residency =
                    Some(crate::boot_summary::BufferResidencySummary::from_host_stats(stats));
            } else {
                *self.out = None;
                *self.out_buffer_residency = None;
            }
        }
        *self.out
    }
}

impl Drop for HostResourcesSnapshotGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

pub(super) struct VkPipelineFeedbackSnapshotGuard<'a> {
    pub(super) vk_host: Option<Arc<gantry_host::vkhost::VkHost>>,
    pub(super) out: &'a mut Option<VkPipelineFeedbackSummary>,
    pub(super) finalized: bool,
}

impl VkPipelineFeedbackSnapshotGuard<'_> {
    pub(super) fn finalize(&mut self) -> Option<VkPipelineFeedbackSummary> {
        if !self.finalized {
            self.finalized = true;
            *self.out = self
                .vk_host
                .take()
                .map(|vk| VkPipelineFeedbackSummary::from_metrics(vk.pipeline_metrics()));
        }
        *self.out
    }
}

impl Drop for VkPipelineFeedbackSnapshotGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

pub(super) struct FssmEmitDeltaGuard<'a> {
    pub(super) before: Option<nyxia_d3d12::FssmEmitCounters>,
    pub(super) out: &'a mut FssmShaderCompilationSummary,
    pub(super) finalized: bool,
}

impl FssmEmitDeltaGuard<'_> {
    pub(super) fn finalize(&mut self) -> FssmShaderCompilationSummary {
        if !self.finalized {
            self.finalized = true;
            if let Some(before) = self.before {
                *self.out = fssm_summary_delta(nyxia_d3d12::fssm_emit_counters(), before);
            }
        }
        *self.out
    }
}

impl Drop for FssmEmitDeltaGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

pub(crate) fn milestones_summary_from_snapshot(
    snapshot: nyxia_d3d12::trace::GpuExecutionMilestonesSnapshot,
) -> BootGpuMilestonesSummary {
    BootGpuMilestonesSummary {
        successful_compute_psos: snapshot.successful_compute_psos,
        successful_graphics_psos: snapshot.successful_graphics_psos,
        successful_mesh_psos: snapshot.successful_mesh_psos,
        compute_dispatches: snapshot.compute_dispatches,
        draw_calls: snapshot.draw_calls,
        command_list_submissions: snapshot.command_list_submissions,
        completed_gpu_submissions: snapshot.completed_gpu_submissions,
        presented_frames: snapshot.presented_frames,
        draw_calls_attempted: snapshot.draw_calls_attempted,
        draw_calls_rejected: snapshot.draw_calls_rejected,
        compute_dispatches_attempted: snapshot.compute_dispatches_attempted,
        compute_dispatches_rejected: snapshot.compute_dispatches_rejected,
        execute_indirect_calls: snapshot.execute_indirect_calls,
        render_target_clears: snapshot.render_target_clears,
        cmdlist_close_errors: snapshot.cmdlist_close_errors,
        cmdlist_reset_errors: snapshot.cmdlist_reset_errors,
        unavailable_psos_created: snapshot.unavailable_psos_created,
        unavailable_pso_draws_skipped: snapshot.unavailable_pso_draws_skipped,
        unavailable_pso_dispatches_skipped: snapshot.unavailable_pso_dispatches_skipped,
        inline_va_dispatches_skipped: snapshot.inline_va_dispatches_skipped,
        inline_va_draws_skipped: snapshot.inline_va_draws_skipped,
        unbounded_psb_bitcast_dispatches_skipped: snapshot.unbounded_psb_bitcast_dispatches_skipped,
        unbounded_psb_bitcast_draws_skipped: snapshot.unbounded_psb_bitcast_draws_skipped,
        null_root_views_bound: snapshot.null_root_views_bound,
        null_root_views_dropped: snapshot.null_root_views_dropped,
        diag_psb_uma_admitted: snapshot.diag_psb_uma_admitted,
        diag_psb_uma_rejected_unknown: snapshot.diag_psb_uma_rejected_unknown,
        diag_psb_uma_gpu_faults: snapshot.diag_psb_uma_gpu_faults,
        diag_shadow_admitted: snapshot.diag_shadow_admitted,
        diag_shadow_slabs_created: snapshot.diag_shadow_slabs_created,
        diag_shadow_bytes_allocated: snapshot.diag_shadow_bytes_allocated,
        diag_shadow_refreshes: snapshot.diag_shadow_refreshes,
        diag_shadow_overshoot_writes: snapshot.diag_shadow_overshoot_writes,
        diag_shadow_initial_fill_submits: snapshot.diag_shadow_initial_fill_submits,
        diag_shadow_initial_fill_us_total: snapshot.diag_shadow_initial_fill_us_total,
        diag_shadow_initial_fill_us_max: snapshot.diag_shadow_initial_fill_us_max,
        diag_shadow_copy_src_shadow_hits: snapshot.diag_shadow_copy_src_shadow_hits,
        diag_shadow_copy_src_guest_fallbacks: snapshot.diag_shadow_copy_src_guest_fallbacks,
        diag_shadow_copy_hybrid_splits: snapshot.diag_shadow_copy_hybrid_splits,
        diag_shadow_submit_scan_scans: snapshot.diag_shadow_submit_scan_scans,
        diag_shadow_submit_scan_addresses_found: snapshot.diag_shadow_submit_scan_addresses_found,
        diag_shadow_submit_scan_ranges_promoted: snapshot.diag_shadow_submit_scan_ranges_promoted,
        diag_shadow_submit_scan_lists_replayed: snapshot.diag_shadow_submit_scan_lists_replayed,
        diag_shadow_submit_scan_still_zero: snapshot.diag_shadow_submit_scan_still_zero,
        diag_shadow_submit_scan_refusals: snapshot.diag_shadow_submit_scan_refusals,
        diag_shadow_submit_scan_memory_refusals: snapshot.diag_shadow_submit_scan_memory_refusals,
        diag_shadow_submit_scan_stale_lists: snapshot.diag_shadow_submit_scan_stale_lists,
        diag_shadow_submit_scan_records_dropped: snapshot.diag_shadow_submit_scan_records_dropped,
        diag_shadow_submit_scan_failures: snapshot.diag_shadow_submit_scan_failures,
        diag_shadow_submit_scan_bytes_allocated: snapshot.diag_shadow_submit_scan_bytes_allocated,
        diag_shadow_submit_scan_cpu_us: snapshot.diag_shadow_submit_scan_cpu_us,
        rt_stage_gated_dispatches_skipped: snapshot.rt_stage_gated_dispatches_skipped,
        xbox_pre_heaps_slot_calls: snapshot.xbox_pre_heaps_slot_calls,
        root_constants_truncated: snapshot.root_constants_truncated,
        root_constants_no_root_signature: snapshot.root_constants_no_root_signature,
        root_constants_no_parameter: snapshot.root_constants_no_parameter,
        root_constants_parameter_size: snapshot.root_constants_parameter_size,
        root_constants_empty: snapshot.root_constants_empty,
        root_constants_offset_past_end: snapshot.root_constants_offset_past_end,
        root_constants_null_source: snapshot.root_constants_null_source,
        windows_execute_bundle_calls: snapshot.windows_execute_bundle_calls,
        ia_vertex_buffer_unbind_unsupported: snapshot.ia_vertex_buffer_unbind_unsupported,
        sparse_render_target_unsupported: snapshot.sparse_render_target_unsupported,
        copy_tiles_unsupported: snapshot.copy_tiles_unsupported,
        discard_resource_unsupported: snapshot.discard_resource_unsupported,
        pso_stream_rejects: snapshot.pso_stream_rejects,
        pso_stream_rejects_mesh_stage: snapshot.pso_stream_rejects_mesh_stage,
        pso_stream_rejects_mesh_only: snapshot.pso_stream_rejects_mesh_only,
        pso_stream_rejects_amp_mesh: snapshot.pso_stream_rejects_amp_mesh,
        pso_stream_rejects_depth_bounds: snapshot.pso_stream_rejects_depth_bounds,
        pso_stream_rejects_missing_ps: snapshot.pso_stream_rejects_missing_ps,
        pso_calls_graphics_desc: snapshot.pso_calls_graphics_desc,
        pso_calls_compute_desc: snapshot.pso_calls_compute_desc,
        pso_calls_stream: snapshot.pso_calls_stream,
        pso_calls_compute_x: snapshot.pso_calls_compute_x,
        pso_calls_stream_x: snapshot.pso_calls_stream_x,
        mesh_pso_unique_ms_hashes: snapshot.mesh_pso_unique_ms_hashes,
        mesh_pso_unique_as_hashes: snapshot.mesh_pso_unique_as_hashes,
        mesh_pso_binds: snapshot.mesh_pso_binds,
        mesh_draws_recorded: snapshot.mesh_draws_recorded,
        mesh_draws_skipped: snapshot.mesh_draws_skipped,
        shader_translate_us_graphics: snapshot.pso.shader_translate_us[0],
        shader_translate_us_mesh: snapshot.pso.shader_translate_us[1],
        shader_translate_us_compute: snapshot.pso.shader_translate_us[2],
        host_pipeline_create_us_graphics: snapshot.pso.host_pipeline_create_us[0],
        host_pipeline_create_us_mesh: snapshot.pso.host_pipeline_create_us[1],
        host_pipeline_create_us_compute: snapshot.pso.host_pipeline_create_us[2],
        pso_created_total_graphics: snapshot.pso.created_total[0],
        pso_created_total_mesh: snapshot.pso.created_total[1],
        pso_created_total_compute: snapshot.pso.created_total[2],
        pso_unique_canonical_graphics: snapshot.pso.unique_canonical[0],
        pso_unique_canonical_mesh: snapshot.pso.unique_canonical[1],
        pso_unique_canonical_compute: snapshot.pso.unique_canonical[2],
        pso_materialized_graphics: snapshot.pso.materialized[0],
        pso_materialized_mesh: snapshot.pso.materialized[1],
        pso_materialized_compute: snapshot.pso.materialized[2],
        pso_materialized_demand_graphics: snapshot.pso.materialized_by_kind[0][0],
        pso_materialized_demand_mesh: snapshot.pso.materialized_by_kind[0][1],
        pso_materialized_demand_compute: snapshot.pso.materialized_by_kind[0][2],
        pso_materialized_prewarm_graphics: snapshot.pso.materialized_by_kind[1][0],
        pso_materialized_prewarm_mesh: snapshot.pso.materialized_by_kind[1][1],
        pso_materialized_prewarm_compute: snapshot.pso.materialized_by_kind[1][2],
        pso_materialized_eager_graphics: snapshot.pso.materialized_by_kind[2][0],
        pso_materialized_eager_mesh: snapshot.pso.materialized_by_kind[2][1],
        pso_materialized_eager_compute: snapshot.pso.materialized_by_kind[2][2],
        host_create_us_demand_graphics: snapshot.pso.host_create_us_by_kind[0][0],
        host_create_us_demand_mesh: snapshot.pso.host_create_us_by_kind[0][1],
        host_create_us_demand_compute: snapshot.pso.host_create_us_by_kind[0][2],
        host_create_us_prewarm_graphics: snapshot.pso.host_create_us_by_kind[1][0],
        host_create_us_prewarm_mesh: snapshot.pso.host_create_us_by_kind[1][1],
        host_create_us_prewarm_compute: snapshot.pso.host_create_us_by_kind[1][2],
        host_create_us_eager_graphics: snapshot.pso.host_create_us_by_kind[2][0],
        host_create_us_eager_mesh: snapshot.pso.host_create_us_by_kind[2][1],
        host_create_us_eager_compute: snapshot.pso.host_create_us_by_kind[2][2],
        host_create_inflight_peak_total: snapshot.pso.host_create_inflight_peak_total,
        host_create_inflight_peak_graphics: snapshot.pso.host_create_inflight_peak[0],
        host_create_inflight_peak_mesh: snapshot.pso.host_create_inflight_peak[1],
        host_create_inflight_peak_compute: snapshot.pso.host_create_inflight_peak[2],
        host_create_overlapping_calls_graphics: snapshot.pso.host_create_overlapping_calls[0],
        host_create_overlapping_calls_mesh: snapshot.pso.host_create_overlapping_calls[1],
        host_create_overlapping_calls_compute: snapshot.pso.host_create_overlapping_calls[2],
        host_create_duration_us_max_graphics: snapshot.pso.host_create_duration_us_max[0],
        host_create_duration_us_max_mesh: snapshot.pso.host_create_duration_us_max[1],
        host_create_duration_us_max_compute: snapshot.pso.host_create_duration_us_max[2],
        host_create_duration_hist_buckets: snapshot.pso.host_create_duration_hist,
        pso_bound_unique_graphics: snapshot.pso.bound_unique[0],
        pso_bound_unique_mesh: snapshot.pso.bound_unique[1],
        pso_bound_unique_compute: snapshot.pso.bound_unique[2],
        pso_demand_compile_count: snapshot.pso.demand_compile_count,
        pso_demand_compile_us_total: snapshot.pso.demand_compile_us_total,
        pso_demand_compile_us_max: snapshot.pso.demand_compile_us_max,
        pso_demand_compile_hist_buckets: snapshot.pso.demand_compile_hist,
        pso_deferred_create_errors: snapshot.pso.deferred_create_errors,
        pso_prewarm_enqueued: snapshot.pso.prewarm_enqueued,
        pso_prewarm_completed: snapshot.pso.prewarm_completed,
        pso_prewarm_deduped_or_already_ready: snapshot.pso.prewarm_deduped_or_already_ready,
        pso_prewarm_dropped: snapshot.pso.prewarm_dropped,
        pso_prewarm_failed: snapshot.pso.prewarm_failed,
        pso_prewarm_worker_count: snapshot.pso.prewarm_worker_count,
        pso_prewarm_active_workers_peak: snapshot.pso.prewarm_active_workers_peak,
        pso_prewarm_worker_busy_us_total: snapshot.pso.prewarm_worker_busy_us_total,
        pso_prewarm_queue_depth_peak: snapshot.pso.prewarm_queue_depth_peak,
        pso_prewarm_throttled_waits: snapshot.pso.prewarm_throttled_waits,
        pso_prewarm_effective_limit: snapshot.pso.prewarm_effective_limit,
        pso_prewarm_cold_compute_mode: snapshot.pso.prewarm_cold_compute_mode,
        usage_journal_loaded: snapshot.pso.usage_journal_loaded,
        usage_journal_matched_on_create: snapshot.pso.usage_journal_matched_on_create,
        usage_journal_prewarm_enqueued: snapshot.pso.usage_journal_prewarm_enqueued,
        usage_journal_prewarmed_before_bind: snapshot.pso.usage_journal_prewarmed_before_bind,
        usage_journal_prewarmed_unused: snapshot.pso.usage_journal_prewarmed_unused,
        usage_journal_unexpected_demand_compiles: snapshot
            .pso
            .usage_journal_unexpected_demand_compiles,
    }
}

pub(super) struct MilestoneDeltaGuard<'a> {
    pub(super) before: Option<nyxia_d3d12::trace::GpuExecutionMilestonesSnapshot>,
    pub(super) out: &'a mut BootGpuMilestonesSummary,
    pub(super) finalized: bool,
}

impl MilestoneDeltaGuard<'_> {
    pub(super) fn finalize(&mut self) -> BootGpuMilestonesSummary {
        if !self.finalized {
            self.finalized = true;
            if let Some(before) = self.before {
                let delta =
                    nyxia_d3d12::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
                *self.out = milestones_summary_from_snapshot(delta);
            }
        }
        *self.out
    }
}

impl Drop for MilestoneDeltaGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

pub(crate) fn upload_flush_summary_from_snapshot(
    snapshot: nyxia_d3d12::trace::UploadFlushSnapshot,
) -> UploadFlushSummary {
    UploadFlushSummary {
        upload_flush_calls: snapshot.upload_flush_calls,
        submit_flush_calls: snapshot.submit_flush_calls,
        unmap_flush_calls: snapshot.unmap_flush_calls,
        upload_flush_buffers: snapshot.upload_flush_buffers,
        upload_flush_bytes: snapshot.upload_flush_bytes,
        shadow_bytes: snapshot.shadow_bytes,
        guest_va_sync_bytes: snapshot.guest_va_sync_bytes,
        upload_flush_us: snapshot.upload_flush_us,
        max_submission_flush_bytes: snapshot.max_submission_flush_bytes,
        max_submission_flush_buffers: snapshot.max_submission_flush_buffers,
        max_submission_flush_us: snapshot.max_submission_flush_us,
        upload_flush_skipped_clean: snapshot.upload_flush_skipped_clean,
        submit_flush_us: snapshot.submit_flush_us,
        unmap_flush_us: snapshot.unmap_flush_us,
        latency_buckets: snapshot.latency_buckets,
        worst_flush_us: snapshot.worst_flush_us,
        worst_flush_bytes: snapshot.worst_flush_bytes,
        worst_flush_buffers: snapshot.worst_flush_buffers,
        worst_single_buffer_bytes: snapshot.worst_single_buffer_bytes,
        clean_scan_us: snapshot.clean_scan_us,
        texture_prepare_us: snapshot.texture_prepare_us,
        texture_staging_submit_us: snapshot.texture_staging_submit_us,
        buffer_sync_us: snapshot.buffer_sync_us,
    }
}

pub(super) struct UploadFlushDeltaGuard<'a> {
    pub(super) before: Option<nyxia_d3d12::trace::UploadFlushSnapshot>,
    pub(super) out: &'a mut UploadFlushSummary,
    pub(super) snapshot_out: Option<&'a mut nyxia_d3d12::trace::UploadFlushSnapshot>,
    pub(super) finalized: bool,
}

impl UploadFlushDeltaGuard<'_> {
    pub(super) fn finalize(&mut self) -> UploadFlushSummary {
        if !self.finalized {
            self.finalized = true;
            if let Some(before) = self.before {
                let delta =
                    nyxia_d3d12::trace::snapshot_upload_flush_stats().saturating_sub(before);
                *self.out = upload_flush_summary_from_snapshot(delta);
                if let Some(snap_out) = self.snapshot_out.as_deref_mut() {
                    *snap_out = delta;
                }
            }
        }
        *self.out
    }
}

impl Drop for UploadFlushDeltaGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

pub(crate) fn resource_memory_profile_summary_from_snapshot(
    snapshot: nyxia_d3d12::trace::ResourceMemoryProfileSnapshot,
) -> ResourceMemoryProfileSummary {
    ResourceMemoryProfileSummary::from_snapshot(snapshot)
}

pub(super) struct ResourceMemoryProfileDeltaGuard<'a> {
    pub(super) before: Option<nyxia_d3d12::trace::ResourceMemoryProfileSnapshot>,
    pub(super) out: &'a mut ResourceMemoryProfileSummary,
    pub(super) snapshot_out: Option<&'a mut nyxia_d3d12::trace::ResourceMemoryProfileSnapshot>,
    pub(super) finalized: bool,
}

impl ResourceMemoryProfileDeltaGuard<'_> {
    pub(super) fn finalize(&mut self) -> ResourceMemoryProfileSummary {
        if !self.finalized {
            self.finalized = true;
            if let Some(before) = self.before {
                let delta =
                    nyxia_d3d12::trace::resource_memory_profile_snapshot().saturating_sub(before);
                *self.out = resource_memory_profile_summary_from_snapshot(delta);
                if let Some(snap_out) = self.snapshot_out.as_deref_mut() {
                    *snap_out = delta;
                }
            }
        }
        *self.out
    }
}

impl Drop for ResourceMemoryProfileDeltaGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

pub(crate) fn execute_indirect_summary_from_snapshot(
    snapshot: nyxia_d3d12::trace::ExecuteIndirectTelemetrySnapshot,
) -> ExecuteIndirectSummary {
    ExecuteIndirectSummary::from_snapshot(snapshot)
}

pub(super) struct ExecuteIndirectDeltaGuard<'a> {
    pub(super) before: Option<nyxia_d3d12::trace::ExecuteIndirectTelemetrySnapshot>,
    pub(super) out: &'a mut ExecuteIndirectSummary,
    pub(super) snapshot_out: Option<&'a mut nyxia_d3d12::trace::ExecuteIndirectTelemetrySnapshot>,
    pub(super) finalized: bool,
}

impl ExecuteIndirectDeltaGuard<'_> {
    pub(super) fn finalize(&mut self) -> ExecuteIndirectSummary {
        if !self.finalized {
            self.finalized = true;
            if let Some(before) = self.before {
                let delta = nyxia_d3d12::trace::snapshot_execute_indirect_telemetry()
                    .saturating_sub(before);
                *self.out = execute_indirect_summary_from_snapshot(delta);
                if let Some(snap_out) = self.snapshot_out.as_deref_mut() {
                    *snap_out = delta;
                }
            }
        }
        *self.out
    }
}

impl Drop for ExecuteIndirectDeltaGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

pub(super) struct XboxExtSlotDeltaGuard<'a> {
    pub(super) before: Option<Vec<nyxia_d3d12::cmdlist::XboxExtSlotStat>>,
    pub(super) out: &'a mut Vec<XboxExtSlotSummary>,
    pub(super) raw_out: Option<&'a mut Vec<nyxia_d3d12::cmdlist::XboxExtSlotStat>>,
    pub(super) finalized: bool,
}

impl XboxExtSlotDeltaGuard<'_> {
    pub(super) fn finalize(&mut self) -> Vec<XboxExtSlotSummary> {
        if !self.finalized {
            self.finalized = true;
            if let Some(before) = self.before.as_deref() {
                let after = nyxia_d3d12::cmdlist::snapshot_xbox_cmdlist_ext_slot_stats();
                let delta_raw = xbox_ext_slot_stats_delta(&after, before);
                *self.out = xbox_ext_slot_summaries_from_stats(&delta_raw);
                if let Some(raw_out) = self.raw_out.as_deref_mut() {
                    *raw_out = delta_raw;
                }
            }
        }
        self.out.clone()
    }
}

impl Drop for XboxExtSlotDeltaGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

pub(crate) fn dstorage_summary_from_snapshot(
    snapshot: &nyxia_hle::dstorage::DStorageTelemetrySnapshot,
) -> DStorageSummary {
    DStorageSummary::from_snapshot(snapshot)
}

pub(super) struct DStorageDeltaGuard<'a> {
    pub(super) before: Option<nyxia_hle::dstorage::DStorageTelemetrySnapshot>,
    pub(super) out: &'a mut DStorageSummary,
    pub(super) snapshot_out: Option<&'a mut nyxia_hle::dstorage::DStorageTelemetrySnapshot>,
    pub(super) finalized: bool,
}

impl DStorageDeltaGuard<'_> {
    pub(super) fn finalize(&mut self) -> DStorageSummary {
        if !self.finalized {
            self.finalized = true;
            if let Some(before) = self.before.as_ref() {
                let after = nyxia_hle::dstorage::dstorage_telemetry_snapshot();
                let delta = dstorage_telemetry_delta(&after, before);
                *self.out = dstorage_summary_from_snapshot(&delta);
                if let Some(snap_out) = self.snapshot_out.as_deref_mut() {
                    *snap_out = delta;
                }
            }
        }
        self.out.clone()
    }
}

impl Drop for DStorageDeltaGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

pub(super) struct PhaseTimersDeltaGuard<'a> {
    pub(super) before: Option<(
        nyxia_hle::dstorage::DStoragePhaseTimersSnapshot,
        nyxia_d3d12::trace::D3d12PhaseTimersSnapshot,
    )>,
    pub(super) out: &'a mut Option<PhaseTimersSummary>,
    pub(super) finalized: bool,
}

impl PhaseTimersDeltaGuard<'_> {
    pub(super) fn finalize(&mut self) -> Option<PhaseTimersSummary> {
        if !self.finalized {
            self.finalized = true;
            if let Some((before_ds, before_d3d)) = self.before {
                let delta_ds =
                    nyxia_hle::dstorage::dstorage_phase_timers_snapshot().saturating_sub(before_ds);
                let delta_d3d =
                    nyxia_d3d12::trace::snapshot_d3d12_phase_timers().saturating_sub(before_d3d);
                *self.out = Some(PhaseTimersSummary::from_snapshots(delta_ds, delta_d3d));
            }
        }
        *self.out
    }
}

impl Drop for PhaseTimersDeltaGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

pub(super) struct RtTimestampsGuard<'a> {
    pub(super) enabled: bool,
    pub(super) out: &'a mut Option<RtTimestampsSummary>,
    pub(super) finalized: bool,
}

impl RtTimestampsGuard<'_> {
    pub(super) fn finalize(&mut self) -> Option<RtTimestampsSummary> {
        if !self.finalized {
            self.finalized = true;
            if self.enabled {
                let snap = nyxia_d3d12::snapshot_global_rt_timestamps();
                if !snap.is_empty() || nyxia_d3d12::rt_timestamps_env_enabled() {
                    *self.out = Some(RtTimestampsSummary::from_snapshot(&snap));
                }
            }
        }
        self.out.clone()
    }
}

impl Drop for RtTimestampsGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

pub(super) struct BvhTelemetryGuard<'a> {
    pub(super) enabled: bool,
    pub(super) out: &'a mut Option<BvhTelemetrySummary>,
    pub(super) finalized: bool,
}

impl BvhTelemetryGuard<'_> {
    pub(super) fn finalize(&mut self) -> Option<BvhTelemetrySummary> {
        if !self.finalized {
            self.finalized = true;
            if self.enabled {
                *self.out = nyxia_d3d12::snapshot_global_bvh_telemetry()
                    .map(BvhTelemetrySummary::from_snapshot);
            }
        }
        self.out.clone()
    }
}

impl Drop for BvhTelemetryGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

pub(super) struct BvhValidationGuard<'a> {
    pub(super) enabled: bool,
    pub(super) out: &'a mut Option<BvhValidationSummary>,
    pub(super) finalized: bool,
}

impl BvhValidationGuard<'_> {
    pub(super) fn finalize(&mut self) -> Option<BvhValidationSummary> {
        if !self.finalized {
            self.finalized = true;
            if self.enabled {
                let snap = nyxia_d3d12::snapshot_global_bvh_validation();
                if !snap.is_empty() || nyxia_d3d12::rt_diag_validate_env_enabled() {
                    *self.out = Some(BvhValidationSummary::from_snapshot(&snap));
                }
            }
        }
        self.out.clone()
    }
}

impl Drop for BvhValidationGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

pub(super) struct BvhTraversalValidateGuard<'a> {
    pub(super) enabled: bool,
    pub(super) out: &'a mut Option<BvhTraversalValidateSummary>,
    pub(super) finalized: bool,
}

impl BvhTraversalValidateGuard<'_> {
    pub(super) fn finalize(&mut self) -> Option<BvhTraversalValidateSummary> {
        if !self.finalized {
            self.finalized = true;
            if self.enabled {
                let snap = nyxia_d3d12::snapshot_global_bvh_traversal_validation();
                if !snap.is_empty() || nyxia_d3d12::rt_diag_validate_env_enabled() {
                    *self.out = Some(BvhTraversalValidateSummary::from_snapshot(&snap));
                }
            }
        }
        self.out.clone()
    }
}

impl Drop for BvhTraversalValidateGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

pub(super) struct TimeToFirst3dGuard<'a> {
    pub(super) tracker: Option<Arc<TimeToFirst3dTracker>>,
    pub(super) out: &'a mut Option<TimeToFirst3dSummary>,
    pub(super) finalized: bool,
}

impl TimeToFirst3dGuard<'_> {
    pub(super) fn tracker(&self) -> Option<&Arc<TimeToFirst3dTracker>> {
        self.tracker.as_ref()
    }

    pub(super) fn finalize(&mut self) -> Option<TimeToFirst3dSummary> {
        if !self.finalized {
            self.finalized = true;
            if let Some(tracker) = self.tracker.as_ref() {
                *self.out = Some(tracker.snapshot());
            }
        }
        self.out.clone()
    }
}

impl Drop for TimeToFirst3dGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

pub(super) struct FrameTimeStatsGuard<'a> {
    pub(super) tracker: Option<Arc<crate::boot_summary::FrameTimeStatsTracker>>,
    pub(super) out: &'a mut Option<crate::boot_summary::FrameTimeStatsSummary>,
    pub(super) finalized: bool,
}

impl FrameTimeStatsGuard<'_> {
    pub(super) fn tracker(&self) -> Option<&Arc<crate::boot_summary::FrameTimeStatsTracker>> {
        self.tracker.as_ref()
    }

    pub(super) fn finalize(&mut self) -> Option<crate::boot_summary::FrameTimeStatsSummary> {
        if !self.finalized {
            self.finalized = true;
            if let Some(tracker) = self.tracker.as_ref() {
                *self.out = Some(tracker.snapshot());
            }
        }
        *self.out
    }
}

impl Drop for FrameTimeStatsGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

pub(super) struct RebarTelemetryDeltaGuard<'a> {
    pub(super) before: Option<nyxia_d3d12::trace::D3D12TelemetrySummary>,
    pub(super) allocator: Option<Arc<crate::runtime::RebarGpuHeapAllocator>>,
    pub(super) out_alloc: &'a mut Option<RebarAllocatorSummary>,
    pub(super) out_d3d12: &'a mut Option<RebarD3d12Summary>,
    pub(super) out_origins: &'a mut Option<ShadowSlabsByOriginSummary>,
    pub(super) out_inline_textures:
        &'a mut Option<crate::boot_summary::InlineTextureResidencySummary>,
    pub(super) finalized: bool,
}

impl RebarTelemetryDeltaGuard<'_> {
    pub(super) fn finalize(&mut self) {
        if !self.finalized {
            self.finalized = true;
            if let Some(before) = self.before {
                let after = nyxia_d3d12::trace::snapshot_global_d3d12_telemetry_summary();
                let alloc_summary = match self.allocator.as_ref() {
                    Some(alloc) => RebarAllocatorSummary::from_allocator(alloc),
                    None => RebarAllocatorSummary::disabled(),
                };
                let d3d12_summary = RebarD3d12Summary::delta(after.rebar, before.rebar);
                let origin_summary = ShadowSlabsByOriginSummary::from_snapshot(
                    after
                        .shadow_slabs_by_origin
                        .saturating_sub(before.shadow_slabs_by_origin),
                );
                let inline_summary =
                    crate::boot_summary::InlineTextureResidencySummary::from_snapshot(
                        after.inline_textures.delta_since(before.inline_textures),
                    );
                *self.out_alloc = Some(alloc_summary);
                *self.out_d3d12 = Some(d3d12_summary);
                *self.out_origins = Some(origin_summary);
                *self.out_inline_textures = Some(inline_summary);
            }
        }
    }
}

impl Drop for RebarTelemetryDeltaGuard<'_> {
    fn drop(&mut self) {
        self.finalize();
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    use gantry_host_api::HostGpu;
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::ShaderStage;
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, TextureDesc, TextureDimension,
        TextureUsage,
    };

    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-boot-summary-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn boot_cli_shutdown_guard_releases_textures_and_saves_shader_before_pipeline() {
        let dir = unique_temp_dir("shutdown-order");
        let pipeline_path = dir.join("vk_pipeline_cache.bin");
        let shader_path = dir.join("vk_pipeline_cache.spvcache");

        let raw = Arc::new(MockHost::new());
        let host = Arc::new(SessionHostGpu::new(Arc::clone(&raw) as Arc<dyn HostGpu>));
        let tex = host
            .create_texture(&TextureDesc {
                dimension: TextureDimension::D2,
                format: Format::R8G8B8A8Unorm,
                width: 4,
                height: 4,
                depth: 1,
                mip_levels: 1,
                array_layers: 1,
                sample_count: 1,
                usage: TextureUsage {
                    sampled: true,
                    ..TextureUsage::default()
                },
                memory: MemoryClass::Device,
                initial_state: ResourceState::Common,
            })
            .unwrap();
        let buf = host
            .create_buffer(&BufferDesc {
                size: 64,
                usage: BufferUsage {
                    copy_dest: true,
                    ..BufferUsage::default()
                },
                memory: MemoryClass::Upload,
                initial_state: ResourceState::Common,
            })
            .unwrap();
        let pre_stats = host.resource_stats();

        let (loaded, load_outcome) = nyxia_d3d12::ShaderCache::load_from_path(&shader_path);
        let shader_cache = Arc::new(loaded);
        let words: [u32; 5] = [nyxia_d3d12::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
        let mut blob = Vec::with_capacity(words.len() * 4);
        for w in words {
            blob.extend_from_slice(&w.to_le_bytes());
        }
        shader_cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("compile synthetic spirv");
        let shader_saver = ShaderCacheSaver::with_checkpoint_interval(
            shader_path.clone(),
            shader_cache,
            load_outcome,
            Duration::from_secs(3600),
            |_| {},
        );

        let shader_out = Arc::new(std::sync::Mutex::new(None));
        let shader_saved_before_pipeline = Arc::new(AtomicBool::new(false));
        let texture_released_before_pipeline = Arc::new(AtomicBool::new(false));
        let shader_out_check = Arc::clone(&shader_out);
        let shader_flag = Arc::clone(&shader_saved_before_pipeline);
        let texture_flag = Arc::clone(&texture_released_before_pipeline);
        let raw_check = Arc::clone(&raw);
        let shader_path_check = shader_path.clone();

        let pipeline_saver = PipelineCacheSaver::with_fetcher(
            pipeline_path.clone(),
            move || {
                shader_flag.store(
                    shader_path_check.exists() && shader_out_check.lock().unwrap().is_some(),
                    Ordering::Release,
                );
                texture_flag.store(raw_check.texture_desc(tex).is_err(), Ordering::Release);
                Ok(b"BOOT_CLI_PIPELINE".to_vec())
            },
            |_| {},
        );

        let mut guard = SessionHostShutdownGuard {
            host: Some(Arc::clone(&host)),
            renderdoc_target_guard: None,
            pipeline_cache_saver: Some(pipeline_saver),
            shader_cache_saver: Some(shader_saver),
            usage_saver: None,
            shader_cache_out: Some(Arc::clone(&shader_out)),
            debug_state: None,
            quiesce: true,
        };
        guard.shutdown_now(true);

        assert!(shader_saved_before_pipeline.load(Ordering::Acquire));
        assert!(texture_released_before_pipeline.load(Ordering::Acquire));
        assert!(raw.buffer_desc(buf).is_ok());
        assert_eq!(host.resource_stats(), pre_stats);
        assert_eq!(fs::read(&pipeline_path).unwrap(), b"BOOT_CLI_PIPELINE");
        assert!(shader_out.lock().unwrap().is_some());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn time_to_first_3d_guard_populates_outcome_on_early_drop() {
        let t0 = std::time::Instant::now();
        let mut timeline_out = None;
        let mut timers_out = None;
        {
            let _timers_guard = PhaseTimersDeltaGuard {
                before: Some((
                    nyxia_hle::dstorage::begin_dstorage_phase_timers_session(),
                    nyxia_d3d12::trace::begin_d3d12_phase_timers_session(),
                )),
                out: &mut timers_out,
                finalized: false,
            };
            let timeline_guard = TimeToFirst3dGuard {
                tracker: Some(Arc::new(TimeToFirst3dTracker::new(t0, Some(64_000)))),
                out: &mut timeline_out,
                finalized: false,
            };
            if let Some(tl) = timeline_guard.tracker() {
                tl.record_startup_barrier_end(t0 + Duration::from_millis(25), Some(80_000));
            }
            // Drop both guards without calling `.finalize()` (simulating early setup-failure Err).
        }
        assert!(timers_out.is_some());
        let tl = timeline_out.expect("time_to_first_3d must populate on early drop");
        assert_eq!(tl.startup_barrier_end_ms, Some(25));
        assert_eq!(tl.session_start_host_commit_bytes, Some(64_000));
        assert_eq!(tl.startup_barrier_end_host_commit_bytes, Some(80_000));
        assert_eq!(tl.host_commit_delta_startup_bytes, Some(16_000));
    }

    #[test]
    fn session_host_shutdown_guard_marks_debug_run_state_shutting_down_before_wait_idle_and_save() {
        use std::fs;
        use std::sync::Mutex;

        use gantry_host_api::command::{
            Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
            DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants,
            RootDescriptor, ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
        };
        use gantry_host_api::descriptor::{
            Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
        };
        use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
        use gantry_host_api::mock::MockHost;
        use gantry_host_api::pipeline::{
            ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc,
        };
        use gantry_host_api::resource::{BufferDesc, GpuAddress, TextureDesc, TextureViewDesc};
        use gantry_host_api::swapchain::{
            AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo,
        };
        use gantry_host_api::{
            BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuResult,
            GraphicsPipelineId, HostGpu, MappedRange, RootSignatureId, SwapchainId, TextureId,
            TextureViewId,
        };

        use crate::debug_channel::{BootProbeDebugState, DebugDataProvider, DebugSessionView};

        struct ObservingWaitIdleHost {
            inner: MockHost,
            on_wait_idle: Box<dyn Fn() + Send + Sync>,
        }

        impl HostGpu for ObservingWaitIdleHost {
            fn adapter_info(&self) -> &AdapterInfo {
                self.inner.adapter_info()
            }
            fn device_info(&self) -> DeviceInfo {
                self.inner.device_info()
            }
            fn features(&self) -> &Features {
                self.inner.features()
            }
            fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
                self.inner.create_buffer(desc)
            }
            fn destroy_buffer(&self, buffer: BufferId) {
                self.inner.destroy_buffer(buffer);
            }
            fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
                self.inner.buffer_desc(buffer)
            }
            fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
                self.inner.buffer_address(buffer)
            }
            fn map_buffer(
                &self,
                buffer: BufferId,
                offset: u64,
                size: u64,
            ) -> GpuResult<MappedRange<'_>> {
                self.inner.map_buffer(buffer, offset, size)
            }
            fn unmap_buffer(&self, range: MappedRange<'_>) {
                self.inner.unmap_buffer(range);
            }
            fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
                self.inner.create_texture(desc)
            }
            fn destroy_texture(&self, texture: TextureId) {
                self.inner.destroy_texture(texture);
            }
            fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
                self.inner.texture_desc(texture)
            }
            fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
                self.inner.create_texture_view(desc)
            }
            fn destroy_texture_view(&self, view: TextureViewId) {
                self.inner.destroy_texture_view(view);
            }
            fn create_descriptor_heap(
                &self,
                desc: &DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
                self.inner.create_descriptor_heap(desc)
            }
            fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
                self.inner.destroy_descriptor_heap(heap);
            }
            fn write_descriptors(
                &self,
                heap: DescriptorHeapId,
                first: u32,
                descriptors: &[Descriptor],
            ) -> GpuResult<()> {
                self.inner.write_descriptors(heap, first, descriptors)
            }
            fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
                self.inner.copy_descriptors(copies)
            }
            fn descriptors_written(&self, range: DescriptorRange) {
                self.inner.descriptors_written(range);
            }
            fn create_root_signature(
                &self,
                desc: &RootSignatureDesc<'_>,
            ) -> GpuResult<RootSignatureId> {
                self.inner.create_root_signature(desc)
            }
            fn destroy_root_signature(&self, signature: RootSignatureId) {
                self.inner.destroy_root_signature(signature);
            }
            fn create_graphics_pipeline(
                &self,
                desc: &GraphicsPipelineDesc<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                self.inner.create_graphics_pipeline(desc)
            }
            fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
                self.inner.destroy_graphics_pipeline(pipeline);
            }
            fn create_compute_pipeline(
                &self,
                desc: &ComputePipelineDesc<'_>,
            ) -> GpuResult<ComputePipelineId> {
                self.inner.create_compute_pipeline(desc)
            }
            fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
                self.inner.destroy_compute_pipeline(pipeline);
            }
            fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
                self.inner.create_command_list(kind)
            }
            fn destroy_command_list(&self, list: CommandListId) {
                self.inner.destroy_command_list(list);
            }
            fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
                self.inner.begin_command_list(list)
            }
            fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
                self.inner.end_command_list(list)
            }
            fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
                self.inner.reset_command_list(list)
            }
            fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
                self.inner.barriers(list, barriers)
            }
            fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
                self.inner.copy_buffer(list, copy)
            }
            fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
                self.inner.copy_texture(list, copy)
            }
            fn copy_buffer_to_texture(
                &self,
                list: CommandListId,
                copy: &BufferTextureCopy,
            ) -> GpuResult<()> {
                self.inner.copy_buffer_to_texture(list, copy)
            }
            fn copy_texture_to_buffer(
                &self,
                list: CommandListId,
                copy: &BufferTextureCopy,
            ) -> GpuResult<()> {
                self.inner.copy_texture_to_buffer(list, copy)
            }
            fn clear_render_target(
                &self,
                list: CommandListId,
                view: TextureViewId,
                color: [f32; 4],
            ) -> GpuResult<()> {
                self.inner.clear_render_target(list, view, color)
            }
            fn clear_depth_stencil(
                &self,
                list: CommandListId,
                view: TextureViewId,
                depth: f32,
                stencil: u8,
            ) -> GpuResult<()> {
                self.inner.clear_depth_stencil(list, view, depth, stencil)
            }
            fn begin_render_pass(
                &self,
                list: CommandListId,
                desc: &RenderPassDesc<'_>,
            ) -> GpuResult<()> {
                self.inner.begin_render_pass(list, desc)
            }
            fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
                self.inner.end_render_pass(list)
            }
            fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
                self.inner.set_viewports(list, viewports)
            }
            fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
                self.inner.set_scissors(list, scissors)
            }
            fn bind_graphics_pipeline(
                &self,
                list: CommandListId,
                pipeline: GraphicsPipelineId,
            ) -> GpuResult<()> {
                self.inner.bind_graphics_pipeline(list, pipeline)
            }
            fn bind_compute_pipeline(
                &self,
                list: CommandListId,
                pipeline: ComputePipelineId,
            ) -> GpuResult<()> {
                self.inner.bind_compute_pipeline(list, pipeline)
            }
            fn set_root_constants(
                &self,
                list: CommandListId,
                constants: RootConstants<'_>,
            ) -> GpuResult<()> {
                self.inner.set_root_constants(list, constants)
            }
            fn set_root_descriptor(
                &self,
                list: CommandListId,
                descriptor: RootDescriptor,
            ) -> GpuResult<()> {
                self.inner.set_root_descriptor(list, descriptor)
            }
            fn set_descriptor_table(
                &self,
                list: CommandListId,
                table: DescriptorTable<'_>,
            ) -> GpuResult<()> {
                self.inner.set_descriptor_table(list, table)
            }
            fn set_vertex_buffers(
                &self,
                list: CommandListId,
                first_slot: u32,
                views: &[VertexBufferView],
            ) -> GpuResult<()> {
                self.inner.set_vertex_buffers(list, first_slot, views)
            }
            fn set_index_buffer(
                &self,
                list: CommandListId,
                view: IndexBufferView,
            ) -> GpuResult<()> {
                self.inner.set_index_buffer(list, view)
            }
            fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
                self.inner.draw(list, args)
            }
            fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
                self.inner.draw_indexed(list, args)
            }
            fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
                self.inner.dispatch(list, args)
            }
            fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
                self.inner.create_fence(initial_value)
            }
            fn destroy_fence(&self, fence: FenceId) {
                self.inner.destroy_fence(fence);
            }
            fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
                self.inner.fence_value(fence)
            }
            fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
                self.inner.submit(desc)
            }
            fn wait_fence(
                &self,
                fence: FenceId,
                value: u64,
                timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
                self.inner.wait_fence(fence, value, timeout_ns)
            }
            fn wait_idle(&self) -> GpuResult<()> {
                (self.on_wait_idle)();
                self.inner.wait_idle()
            }
            fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
                self.inner.create_swapchain(desc)
            }
            fn destroy_swapchain(&self, swapchain: SwapchainId) {
                self.inner.destroy_swapchain(swapchain);
            }
            fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
                self.inner.swapchain_info(swapchain)
            }
            fn acquire_next_image(
                &self,
                swapchain: SwapchainId,
                timeout_ns: Option<u64>,
            ) -> GpuResult<AcquiredImage> {
                self.inner.acquire_next_image(swapchain, timeout_ns)
            }
            fn present(
                &self,
                swapchain: SwapchainId,
                image: AcquiredImage,
            ) -> GpuResult<PresentResult> {
                self.inner.present(swapchain, image)
            }
            fn resize_swapchain(
                &self,
                swapchain: SwapchainId,
                width: u32,
                height: u32,
            ) -> GpuResult<SwapchainInfo> {
                self.inner.resize_swapchain(swapchain, width, height)
            }
        }

        let dir =
            std::env::temp_dir().join(format!("nyxia-boot-shutdown-dbg-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        for case in ["exited", "faulted"] {
            let bp = BootProbeDebugState::new(std::time::Instant::now());
            let view = DebugSessionView::from_boot_probe(Arc::clone(&bp));
            if case == "exited" {
                bp.note_exited(7, Some(1));
                assert_eq!(view.run_state().state, "exited");
            } else {
                bp.note_fault(0xC000_0005, Some(2));
                assert_eq!(view.run_state().state, "faulted");
            }

            let wait_idle_observed = Arc::new(Mutex::new(None));
            let save_observed = Arc::new(Mutex::new(None));
            let view_wait = Arc::clone(&view);
            let slot_wait = Arc::clone(&wait_idle_observed);
            let raw: Arc<dyn HostGpu> = Arc::new(ObservingWaitIdleHost {
                inner: MockHost::new(),
                on_wait_idle: Box::new(move || {
                    *slot_wait.lock().unwrap() = Some(view_wait.run_state());
                }),
            });
            let session_host = Arc::new(SessionHostGpu::new(raw));

            let view_save = Arc::clone(&view);
            let slot_save = Arc::clone(&save_observed);
            let pipeline_saver = PipelineCacheSaver::with_fetcher(
                dir.join(format!("{case}_pipeline.bin")),
                move || {
                    *slot_save.lock().unwrap() = Some(view_save.run_state());
                    Ok(b"PIPE".to_vec())
                },
                |_| {},
            );

            let mut guard = SessionHostShutdownGuard {
                host: Some(session_host),
                renderdoc_target_guard: None,
                pipeline_cache_saver: Some(pipeline_saver),
                shader_cache_saver: None,
                usage_saver: None,
                shader_cache_out: None,
                debug_state: Some(Arc::clone(&bp)),
                quiesce: true,
            };
            // Explicit `shutdown_now(true)` before the guard drops (matching `BootStage::Entry`
            // `Exited`/`Faulted`/`Timeout` arms).
            guard.shutdown_now(true);

            let during_wait = wait_idle_observed
                .lock()
                .unwrap()
                .clone()
                .expect("wait_idle should have run");
            let during_save = save_observed
                .lock()
                .unwrap()
                .clone()
                .expect("pipeline cache save should have run");
            for (phase, rs) in [("wait_idle", during_wait), ("cache_save", during_save)] {
                assert_eq!(
                    rs.state, "shutting_down",
                    "{case} case must report shutting_down during {phase}"
                );
                if case == "exited" {
                    assert_eq!(rs.exit_code, Some(7));
                    assert_eq!(rs.worker_fault_count, Some(1));
                } else {
                    assert!(rs.faulted);
                    assert_eq!(rs.fault_exception_code, Some(0xC000_0005));
                    assert_eq!(rs.worker_fault_count, Some(2));
                }
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
