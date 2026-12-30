//! Always-on GPU execution milestone counters, guest resource memory profile, and upload-flush
//! profiling statistics.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use super::pso_lifecycle::{PsoLifecycleCounters, PsoLifecycleSnapshot};
use super::{d3d12_trace_enabled, take_saturating_trace_budget};
use crate::cmdlist::XBOX_CMDLIST_PRE_HEAPS_SLOT_COUNT;

/// Hard upper bound on in-memory distinct shader digest sets tracked for mesh/amplification PSOs.
pub const MAX_MESH_PSO_HASH_SET_LEN: usize = 65_536;

/// Totals of the `ShadowArena` submit-time Loop 3 scan (`#1157`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowSubmitScanCounts {
    /// Task-buffer records read again.
    pub scans: u64,
    /// Candidate guest VAs those reads held.
    pub addresses_found: u64,
    /// Destination ranges moved from guest to shadow ownership.
    pub ranges_promoted: u64,
    /// Command lists replayed because of a submit-time scan.
    pub lists_replayed: u64,
    /// Records that still held no address, for example because GPU work in flight had not
    /// written the buffer.
    pub still_zero: u64,
    /// Destinations refused by a memory, slab or range bound.
    pub refusals: u64,
    /// The part of `refusals` caused by the shadow memory bound.
    pub memory_refusals: u64,
    /// Command lists replayed because their VA table predated a submit-time promotion.
    pub stale_lists: u64,
    /// Scan records dropped by the per-list bound.
    pub records_dropped: u64,
    /// Unreadable buffers and failed shadow allocations, promotions, copies or replays.
    pub failures: u64,
    /// Shadow bytes newly allocated.
    pub bytes_allocated: u64,
    /// CPU microseconds spent, including the promotion copy wait.
    pub cpu_us: u64,
}

/// Thread-safe atomic counters for GPU execution milestones.
///
/// Always active (independent of `NYXIA_TRACE_D3D12`) so `--probe-summary-json` reports accurate
/// counts without requiring trace stderr output.
#[derive(Debug, Default)]
pub struct GpuExecutionMilestones {
    pub successful_compute_psos: AtomicU64,
    pub successful_graphics_psos: AtomicU64,
    pub successful_mesh_psos: AtomicU64,
    pub compute_dispatches: AtomicU64,
    pub draw_calls: AtomicU64,
    pub command_list_submissions: AtomicU64,
    /// Host-accepted `ExecuteCommandLists` submissions (`HostGpu::submit` returning `Ok(())`).
    ///
    /// Note: `HostGpu::submit` is asynchronous, so this counts submissions accepted by the host
    /// queue rather than fence-retired GPU executions (`wait_fence` lives in `fence.rs` and
    /// `dxgi.rs` `StagingReadback`). Fence signal/wait submits and staging-readback submits are
    /// deliberately excluded so `completed_gpu_submissions <= command_list_submissions` holds.
    pub completed_gpu_submissions: AtomicU64,
    pub presented_frames: AtomicU64,
    pub draw_calls_attempted: AtomicU64,
    pub draw_calls_rejected: AtomicU64,
    pub compute_dispatches_attempted: AtomicU64,
    pub compute_dispatches_rejected: AtomicU64,
    pub execute_indirect_calls: AtomicU64,
    pub render_target_clears: AtomicU64,
    pub cmdlist_close_errors: AtomicU64,
    pub cmdlist_reset_errors: AtomicU64,
    pub unavailable_psos_created: AtomicU64,
    pub unavailable_pso_draws_skipped: AtomicU64,
    pub unavailable_pso_dispatches_skipped: AtomicU64,
    pub inline_va_dispatches_skipped: AtomicU64,
    pub inline_va_draws_skipped: AtomicU64,
    pub unbounded_psb_bitcast_dispatches_skipped: AtomicU64,
    pub unbounded_psb_bitcast_draws_skipped: AtomicU64,
    /// Root views set to address 0.
    pub null_root_views_bound: AtomicU64,
    /// Null root views an Xbox list did not record, for want of a page.
    pub null_root_views_dropped: AtomicU64,
    /// Guarded mutating PSB draws/dispatches admitted by `NYXIA_DIAG_PSB_UMA_MODE=verified_extent`.
    pub diag_psb_uma_admitted: AtomicU64,
    /// Guarded mutating PSB draws/dispatches rejected as unknown/coarse/unbound under
    /// `NYXIA_DIAG_PSB_UMA_MODE=verified_extent`.
    pub diag_psb_uma_rejected_unknown: AtomicU64,
    /// `DeviceLost` GPU faults observed on queues carrying a `verified_extent`-admitted command list.
    pub diag_psb_uma_gpu_faults: AtomicU64,
    /// Guarded mutating compute dispatches admitted via isolated GPU shadow arena (`#1015`).
    pub diag_shadow_admitted: AtomicU64,
    /// Total GPU-only shadow slab entries created across the process (`#1015`).
    pub diag_shadow_slabs_created: AtomicU64,
    /// Cumulative GPU-only shadow buffer bytes allocated across created/refreshed slabs (`#1015`).
    pub diag_shadow_bytes_allocated: AtomicU64,
    /// Number of in-place shadow slab refreshes replacing an existing shadow entry (`#1015`, `#1046`).
    pub diag_shadow_refreshes: AtomicU64,
    /// Out-of-span writes detected strictly in synthetic bounded canary verification (`#1015`).
    pub diag_shadow_overshoot_writes: AtomicU64,
    /// Number of immediate shadow initial-fill copy submissions executed (`#1046`).
    pub diag_shadow_initial_fill_submits: AtomicU64,
    /// Cumulative wall-clock microseconds spent submitting and waiting on immediate shadow initial-fill copies (`#1046`).
    pub diag_shadow_initial_fill_us_total: AtomicU64,
    /// Largest single immediate shadow initial-fill submit+wait duration in microseconds (`#1046`).
    pub diag_shadow_initial_fill_us_max: AtomicU64,
    /// Shadow-aware buffer copies whose `src` read at least one sub-span from `S_shadow` (`#1062`).
    pub diag_shadow_copy_src_shadow_hits: AtomicU64,
    /// Shadow-aware buffer copies from a shadowed `src` slab that read at least one sub-span from
    /// live guest memory (`#1062`).
    pub diag_shadow_copy_src_guest_fallbacks: AtomicU64,
    /// Shadow-aware buffer copies whose `src` split across BOTH `S_shadow` and live guest memory
    /// (`plan.src_shadowed && plan.src_guest_fallback && len > 0`, `#1064`).
    pub diag_shadow_copy_hybrid_splits: AtomicU64,
    /// Task-buffer records read again. (`#1157`)
    pub diag_shadow_submit_scan_scans: AtomicU64,
    /// Candidate guest VAs those reads held. (`#1157`)
    pub diag_shadow_submit_scan_addresses_found: AtomicU64,
    /// Destination ranges moved from guest to shadow ownership. (`#1157`)
    pub diag_shadow_submit_scan_ranges_promoted: AtomicU64,
    /// Command lists replayed because of a submit-time scan. (`#1157`)
    pub diag_shadow_submit_scan_lists_replayed: AtomicU64,
    /// Records that still held no address, for example because GPU work in flight had not
    /// written the buffer. (`#1157`)
    pub diag_shadow_submit_scan_still_zero: AtomicU64,
    /// Destinations refused by a memory, slab or range bound. (`#1157`)
    pub diag_shadow_submit_scan_refusals: AtomicU64,
    /// The part of `refusals` caused by the shadow memory bound. (`#1157`)
    pub diag_shadow_submit_scan_memory_refusals: AtomicU64,
    /// Command lists replayed because their VA table predated a submit-time promotion. (`#1157`)
    pub diag_shadow_submit_scan_stale_lists: AtomicU64,
    /// Scan records dropped by the per-list bound. (`#1157`)
    pub diag_shadow_submit_scan_records_dropped: AtomicU64,
    /// Unreadable buffers and failed shadow allocations, promotions, copies or replays. (`#1157`)
    pub diag_shadow_submit_scan_failures: AtomicU64,
    /// Shadow bytes newly allocated. (`#1157`)
    pub diag_shadow_submit_scan_bytes_allocated: AtomicU64,
    /// CPU microseconds spent, including the promotion copy wait. (`#1157`)
    pub diag_shadow_submit_scan_cpu_us: AtomicU64,
    pub rt_stage_gated_dispatches_skipped: AtomicU64,
    /// Calls to each Xbox-origin command-list slot `27..=31`, in slot order. What these
    /// slots do is not identified, so a call records nothing.
    pub xbox_pre_heaps_slot_calls: [AtomicU64; XBOX_CMDLIST_PRE_HEAPS_SLOT_COUNT],
    /// Root constant calls that carried more words than their parameter holds.
    pub root_constants_truncated: AtomicU64,
    /// Root constant calls made before a root signature was set for that bind point.
    pub root_constants_no_root_signature: AtomicU64,
    /// Root constant calls whose index names no root constants parameter.
    pub root_constants_no_parameter: AtomicU64,
    /// Root constant calls to a parameter of zero or too many dwords.
    pub root_constants_parameter_size: AtomicU64,
    /// Root constant calls that carried no words.
    pub root_constants_empty: AtomicU64,
    /// Root constant calls whose offset is at or past the end of the parameter.
    pub root_constants_offset_past_end: AtomicU64,
    /// Root constant calls with a null source pointer.
    pub root_constants_null_source: AtomicU64,
    /// `ExecuteBundle` calls on Windows-origin lists, which are not executed. Xbox-origin
    /// lists are not covered: which of their slots takes the call is not identified.
    pub windows_execute_bundle_calls: AtomicU64,
    /// `IASetVertexBuffers` calls that unbound a bound slot, which keeps its binding: the host
    /// has no unbind operation.
    pub ia_vertex_buffer_unbind_unsupported: AtomicU64,
    /// `OMSetRenderTargets` calls with a null slot before a bound one, ignored because a pipeline
    /// with such a hole cannot be created yet.
    pub sparse_render_target_unsupported: AtomicU64,
    /// `CopyTiles` calls kept as no-ops because `HostGpu` has no tile-copy operation.
    pub copy_tiles_unsupported: AtomicU64,
    /// `DiscardResource` calls kept as no-ops because `HostGpu` has no standalone discard op.
    pub discard_resource_unsupported: AtomicU64,
    pub pso_stream_rejects: AtomicU64,
    pub pso_stream_rejects_mesh_stage: AtomicU64,
    pub pso_stream_rejects_mesh_only: AtomicU64,
    pub pso_stream_rejects_amp_mesh: AtomicU64,
    pub pso_stream_rejects_depth_bounds: AtomicU64,
    pub pso_stream_rejects_missing_ps: AtomicU64,
    /// Calls of CreateGraphicsPipelineState (slot 10), whatever their result.
    pub pso_calls_graphics_desc: AtomicU64,
    /// Calls of CreateComputePipelineState (slot 11), whatever their result.
    pub pso_calls_compute_desc: AtomicU64,
    /// Calls of CreatePipelineState (slot 47), whatever their result.
    pub pso_calls_stream: AtomicU64,
    /// Calls of CreateComputePipelineStateX (slot 62), whatever their result.
    pub pso_calls_compute_x: AtomicU64,
    /// Calls of the console stream entry (slot 86), whatever their result.
    pub pso_calls_stream_x: AtomicU64,
    /// Distinct MS bytecode digests seen at `CreatePipelineState` (capped at `MAX_MESH_PSO_HASH_SET_LEN`; count only).
    pub mesh_pso_unique_ms_hashes: AtomicU64,
    /// Distinct AS bytecode digests seen at `CreatePipelineState` (capped at `MAX_MESH_PSO_HASH_SET_LEN`; count only).
    pub mesh_pso_unique_as_hashes: AtomicU64,
    pub mesh_pso_binds: AtomicU64,
    pub mesh_draws_recorded: AtomicU64,
    pub mesh_draws_skipped: AtomicU64,
    /// PSO lifecycle telemetry: translation vs. host creation timers, created / unique /
    /// materialized / bound counters, and the demand-compile stall histogram.
    ///
    /// `successful_graphics_psos` / `successful_mesh_psos` / `successful_compute_psos` count
    /// successful guest `Create*PipelineState` calls and are independent of when (or whether)
    /// the backing host pipeline is materialized.
    pub pso: PsoLifecycleCounters,
}

/// Plain-data snapshot of [`GpuExecutionMilestones`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuExecutionMilestonesSnapshot {
    pub successful_compute_psos: u64,
    pub successful_graphics_psos: u64,
    pub successful_mesh_psos: u64,
    pub compute_dispatches: u64,
    pub draw_calls: u64,
    pub command_list_submissions: u64,
    /// Host-accepted `ExecuteCommandLists` submissions (`HostGpu::submit` returned `Ok(())`),
    /// not fence-retired GPU executions; excludes fence signal/wait and staging-readback submits
    /// so `completed_gpu_submissions <= command_list_submissions` holds.
    pub completed_gpu_submissions: u64,
    pub presented_frames: u64,
    pub draw_calls_attempted: u64,
    pub draw_calls_rejected: u64,
    pub compute_dispatches_attempted: u64,
    pub compute_dispatches_rejected: u64,
    pub execute_indirect_calls: u64,
    pub render_target_clears: u64,
    pub cmdlist_close_errors: u64,
    pub cmdlist_reset_errors: u64,
    pub unavailable_psos_created: u64,
    pub unavailable_pso_draws_skipped: u64,
    pub unavailable_pso_dispatches_skipped: u64,
    pub inline_va_dispatches_skipped: u64,
    pub inline_va_draws_skipped: u64,
    pub unbounded_psb_bitcast_dispatches_skipped: u64,
    pub unbounded_psb_bitcast_draws_skipped: u64,
    pub null_root_views_bound: u64,
    pub null_root_views_dropped: u64,
    pub diag_psb_uma_admitted: u64,
    pub diag_psb_uma_rejected_unknown: u64,
    pub diag_psb_uma_gpu_faults: u64,
    pub diag_shadow_admitted: u64,
    pub diag_shadow_slabs_created: u64,
    pub diag_shadow_bytes_allocated: u64,
    pub diag_shadow_refreshes: u64,
    pub diag_shadow_overshoot_writes: u64,
    pub diag_shadow_initial_fill_submits: u64,
    pub diag_shadow_initial_fill_us_total: u64,
    pub diag_shadow_initial_fill_us_max: u64,
    pub diag_shadow_copy_src_shadow_hits: u64,
    pub diag_shadow_copy_src_guest_fallbacks: u64,
    pub diag_shadow_copy_hybrid_splits: u64,
    /// Task-buffer records read again. (`#1157`)
    pub diag_shadow_submit_scan_scans: u64,
    /// Candidate guest VAs those reads held. (`#1157`)
    pub diag_shadow_submit_scan_addresses_found: u64,
    /// Destination ranges moved from guest to shadow ownership. (`#1157`)
    pub diag_shadow_submit_scan_ranges_promoted: u64,
    /// Command lists replayed because of a submit-time scan. (`#1157`)
    pub diag_shadow_submit_scan_lists_replayed: u64,
    /// Records that still held no address, for example because GPU work in flight had not
    /// written the buffer. (`#1157`)
    pub diag_shadow_submit_scan_still_zero: u64,
    /// Destinations refused by a memory, slab or range bound. (`#1157`)
    pub diag_shadow_submit_scan_refusals: u64,
    /// The part of `refusals` caused by the shadow memory bound. (`#1157`)
    pub diag_shadow_submit_scan_memory_refusals: u64,
    /// Command lists replayed because their VA table predated a submit-time promotion. (`#1157`)
    pub diag_shadow_submit_scan_stale_lists: u64,
    /// Scan records dropped by the per-list bound. (`#1157`)
    pub diag_shadow_submit_scan_records_dropped: u64,
    /// Unreadable buffers and failed shadow allocations, promotions, copies or replays. (`#1157`)
    pub diag_shadow_submit_scan_failures: u64,
    /// Shadow bytes newly allocated. (`#1157`)
    pub diag_shadow_submit_scan_bytes_allocated: u64,
    /// CPU microseconds spent, including the promotion copy wait. (`#1157`)
    pub diag_shadow_submit_scan_cpu_us: u64,
    pub rt_stage_gated_dispatches_skipped: u64,
    pub xbox_pre_heaps_slot_calls: [u64; XBOX_CMDLIST_PRE_HEAPS_SLOT_COUNT],
    pub root_constants_truncated: u64,
    pub root_constants_no_root_signature: u64,
    pub root_constants_no_parameter: u64,
    pub root_constants_parameter_size: u64,
    pub root_constants_empty: u64,
    pub root_constants_offset_past_end: u64,
    pub root_constants_null_source: u64,
    pub windows_execute_bundle_calls: u64,
    pub ia_vertex_buffer_unbind_unsupported: u64,
    pub sparse_render_target_unsupported: u64,
    pub copy_tiles_unsupported: u64,
    pub discard_resource_unsupported: u64,
    pub pso_stream_rejects: u64,
    pub pso_stream_rejects_mesh_stage: u64,
    pub pso_stream_rejects_mesh_only: u64,
    pub pso_stream_rejects_amp_mesh: u64,
    pub pso_stream_rejects_depth_bounds: u64,
    pub pso_stream_rejects_missing_ps: u64,
    /// Calls of CreateGraphicsPipelineState (slot 10), whatever their result.
    pub pso_calls_graphics_desc: u64,
    /// Calls of CreateComputePipelineState (slot 11), whatever their result.
    pub pso_calls_compute_desc: u64,
    /// Calls of CreatePipelineState (slot 47), whatever their result.
    pub pso_calls_stream: u64,
    /// Calls of CreateComputePipelineStateX (slot 62), whatever their result.
    pub pso_calls_compute_x: u64,
    /// Calls of the console stream entry (slot 86), whatever their result.
    pub pso_calls_stream_x: u64,
    pub mesh_pso_unique_ms_hashes: u64,
    pub mesh_pso_unique_as_hashes: u64,
    pub mesh_pso_binds: u64,
    pub mesh_draws_recorded: u64,
    pub mesh_draws_skipped: u64,
    /// Snapshot of the PSO lifecycle telemetry counters.
    pub pso: PsoLifecycleSnapshot,
}

impl GpuExecutionMilestonesSnapshot {
    /// Total successful PSOs across compute and graphics stages.
    #[must_use]
    pub const fn total_successful_psos(self) -> u64 {
        self.successful_compute_psos
            .saturating_add(self.successful_graphics_psos)
    }

    /// Component-wise saturating difference (`self - baseline`).
    ///
    /// Enables concurrent tests and probes to measure deltas without mutating global state.
    #[must_use]
    pub const fn saturating_sub(self, baseline: Self) -> Self {
        Self {
            successful_compute_psos: self
                .successful_compute_psos
                .saturating_sub(baseline.successful_compute_psos),
            successful_graphics_psos: self
                .successful_graphics_psos
                .saturating_sub(baseline.successful_graphics_psos),
            successful_mesh_psos: self
                .successful_mesh_psos
                .saturating_sub(baseline.successful_mesh_psos),
            compute_dispatches: self
                .compute_dispatches
                .saturating_sub(baseline.compute_dispatches),
            draw_calls: self.draw_calls.saturating_sub(baseline.draw_calls),
            command_list_submissions: self
                .command_list_submissions
                .saturating_sub(baseline.command_list_submissions),
            completed_gpu_submissions: self
                .completed_gpu_submissions
                .saturating_sub(baseline.completed_gpu_submissions),
            presented_frames: self
                .presented_frames
                .saturating_sub(baseline.presented_frames),
            draw_calls_attempted: self
                .draw_calls_attempted
                .saturating_sub(baseline.draw_calls_attempted),
            draw_calls_rejected: self
                .draw_calls_rejected
                .saturating_sub(baseline.draw_calls_rejected),
            compute_dispatches_attempted: self
                .compute_dispatches_attempted
                .saturating_sub(baseline.compute_dispatches_attempted),
            compute_dispatches_rejected: self
                .compute_dispatches_rejected
                .saturating_sub(baseline.compute_dispatches_rejected),
            execute_indirect_calls: self
                .execute_indirect_calls
                .saturating_sub(baseline.execute_indirect_calls),
            render_target_clears: self
                .render_target_clears
                .saturating_sub(baseline.render_target_clears),
            cmdlist_close_errors: self
                .cmdlist_close_errors
                .saturating_sub(baseline.cmdlist_close_errors),
            cmdlist_reset_errors: self
                .cmdlist_reset_errors
                .saturating_sub(baseline.cmdlist_reset_errors),
            unavailable_psos_created: self
                .unavailable_psos_created
                .saturating_sub(baseline.unavailable_psos_created),
            unavailable_pso_draws_skipped: self
                .unavailable_pso_draws_skipped
                .saturating_sub(baseline.unavailable_pso_draws_skipped),
            unavailable_pso_dispatches_skipped: self
                .unavailable_pso_dispatches_skipped
                .saturating_sub(baseline.unavailable_pso_dispatches_skipped),
            inline_va_dispatches_skipped: self
                .inline_va_dispatches_skipped
                .saturating_sub(baseline.inline_va_dispatches_skipped),
            inline_va_draws_skipped: self
                .inline_va_draws_skipped
                .saturating_sub(baseline.inline_va_draws_skipped),
            unbounded_psb_bitcast_dispatches_skipped: self
                .unbounded_psb_bitcast_dispatches_skipped
                .saturating_sub(baseline.unbounded_psb_bitcast_dispatches_skipped),
            unbounded_psb_bitcast_draws_skipped: self
                .unbounded_psb_bitcast_draws_skipped
                .saturating_sub(baseline.unbounded_psb_bitcast_draws_skipped),
            null_root_views_bound: self
                .null_root_views_bound
                .saturating_sub(baseline.null_root_views_bound),
            null_root_views_dropped: self
                .null_root_views_dropped
                .saturating_sub(baseline.null_root_views_dropped),
            diag_psb_uma_admitted: self
                .diag_psb_uma_admitted
                .saturating_sub(baseline.diag_psb_uma_admitted),
            diag_psb_uma_rejected_unknown: self
                .diag_psb_uma_rejected_unknown
                .saturating_sub(baseline.diag_psb_uma_rejected_unknown),
            diag_psb_uma_gpu_faults: self
                .diag_psb_uma_gpu_faults
                .saturating_sub(baseline.diag_psb_uma_gpu_faults),
            diag_shadow_admitted: self
                .diag_shadow_admitted
                .saturating_sub(baseline.diag_shadow_admitted),
            diag_shadow_slabs_created: self
                .diag_shadow_slabs_created
                .saturating_sub(baseline.diag_shadow_slabs_created),
            diag_shadow_bytes_allocated: self
                .diag_shadow_bytes_allocated
                .saturating_sub(baseline.diag_shadow_bytes_allocated),
            diag_shadow_refreshes: self
                .diag_shadow_refreshes
                .saturating_sub(baseline.diag_shadow_refreshes),
            diag_shadow_overshoot_writes: self
                .diag_shadow_overshoot_writes
                .saturating_sub(baseline.diag_shadow_overshoot_writes),
            diag_shadow_initial_fill_submits: self
                .diag_shadow_initial_fill_submits
                .saturating_sub(baseline.diag_shadow_initial_fill_submits),
            diag_shadow_initial_fill_us_total: self
                .diag_shadow_initial_fill_us_total
                .saturating_sub(baseline.diag_shadow_initial_fill_us_total),
            diag_shadow_initial_fill_us_max: if self.diag_shadow_initial_fill_submits
                > baseline.diag_shadow_initial_fill_submits
            {
                self.diag_shadow_initial_fill_us_max
            } else {
                0
            },
            diag_shadow_copy_src_shadow_hits: self
                .diag_shadow_copy_src_shadow_hits
                .saturating_sub(baseline.diag_shadow_copy_src_shadow_hits),
            diag_shadow_copy_src_guest_fallbacks: self
                .diag_shadow_copy_src_guest_fallbacks
                .saturating_sub(baseline.diag_shadow_copy_src_guest_fallbacks),
            diag_shadow_copy_hybrid_splits: self
                .diag_shadow_copy_hybrid_splits
                .saturating_sub(baseline.diag_shadow_copy_hybrid_splits),
            diag_shadow_submit_scan_scans: self
                .diag_shadow_submit_scan_scans
                .saturating_sub(baseline.diag_shadow_submit_scan_scans),
            diag_shadow_submit_scan_addresses_found: self
                .diag_shadow_submit_scan_addresses_found
                .saturating_sub(baseline.diag_shadow_submit_scan_addresses_found),
            diag_shadow_submit_scan_ranges_promoted: self
                .diag_shadow_submit_scan_ranges_promoted
                .saturating_sub(baseline.diag_shadow_submit_scan_ranges_promoted),
            diag_shadow_submit_scan_lists_replayed: self
                .diag_shadow_submit_scan_lists_replayed
                .saturating_sub(baseline.diag_shadow_submit_scan_lists_replayed),
            diag_shadow_submit_scan_still_zero: self
                .diag_shadow_submit_scan_still_zero
                .saturating_sub(baseline.diag_shadow_submit_scan_still_zero),
            diag_shadow_submit_scan_refusals: self
                .diag_shadow_submit_scan_refusals
                .saturating_sub(baseline.diag_shadow_submit_scan_refusals),
            diag_shadow_submit_scan_memory_refusals: self
                .diag_shadow_submit_scan_memory_refusals
                .saturating_sub(baseline.diag_shadow_submit_scan_memory_refusals),
            diag_shadow_submit_scan_stale_lists: self
                .diag_shadow_submit_scan_stale_lists
                .saturating_sub(baseline.diag_shadow_submit_scan_stale_lists),
            diag_shadow_submit_scan_records_dropped: self
                .diag_shadow_submit_scan_records_dropped
                .saturating_sub(baseline.diag_shadow_submit_scan_records_dropped),
            diag_shadow_submit_scan_failures: self
                .diag_shadow_submit_scan_failures
                .saturating_sub(baseline.diag_shadow_submit_scan_failures),
            diag_shadow_submit_scan_bytes_allocated: self
                .diag_shadow_submit_scan_bytes_allocated
                .saturating_sub(baseline.diag_shadow_submit_scan_bytes_allocated),
            diag_shadow_submit_scan_cpu_us: self
                .diag_shadow_submit_scan_cpu_us
                .saturating_sub(baseline.diag_shadow_submit_scan_cpu_us),
            rt_stage_gated_dispatches_skipped: self
                .rt_stage_gated_dispatches_skipped
                .saturating_sub(baseline.rt_stage_gated_dispatches_skipped),
            // One term per slot: `array::from_fn` cannot run in a constant function.
            xbox_pre_heaps_slot_calls: [
                self.xbox_pre_heaps_slot_calls[0]
                    .saturating_sub(baseline.xbox_pre_heaps_slot_calls[0]),
                self.xbox_pre_heaps_slot_calls[1]
                    .saturating_sub(baseline.xbox_pre_heaps_slot_calls[1]),
                self.xbox_pre_heaps_slot_calls[2]
                    .saturating_sub(baseline.xbox_pre_heaps_slot_calls[2]),
                self.xbox_pre_heaps_slot_calls[3]
                    .saturating_sub(baseline.xbox_pre_heaps_slot_calls[3]),
                self.xbox_pre_heaps_slot_calls[4]
                    .saturating_sub(baseline.xbox_pre_heaps_slot_calls[4]),
            ],
            root_constants_truncated: self
                .root_constants_truncated
                .saturating_sub(baseline.root_constants_truncated),
            root_constants_no_root_signature: self
                .root_constants_no_root_signature
                .saturating_sub(baseline.root_constants_no_root_signature),
            root_constants_no_parameter: self
                .root_constants_no_parameter
                .saturating_sub(baseline.root_constants_no_parameter),
            root_constants_parameter_size: self
                .root_constants_parameter_size
                .saturating_sub(baseline.root_constants_parameter_size),
            root_constants_empty: self
                .root_constants_empty
                .saturating_sub(baseline.root_constants_empty),
            root_constants_offset_past_end: self
                .root_constants_offset_past_end
                .saturating_sub(baseline.root_constants_offset_past_end),
            root_constants_null_source: self
                .root_constants_null_source
                .saturating_sub(baseline.root_constants_null_source),
            windows_execute_bundle_calls: self
                .windows_execute_bundle_calls
                .saturating_sub(baseline.windows_execute_bundle_calls),
            ia_vertex_buffer_unbind_unsupported: self
                .ia_vertex_buffer_unbind_unsupported
                .saturating_sub(baseline.ia_vertex_buffer_unbind_unsupported),
            sparse_render_target_unsupported: self
                .sparse_render_target_unsupported
                .saturating_sub(baseline.sparse_render_target_unsupported),
            copy_tiles_unsupported: self
                .copy_tiles_unsupported
                .saturating_sub(baseline.copy_tiles_unsupported),
            discard_resource_unsupported: self
                .discard_resource_unsupported
                .saturating_sub(baseline.discard_resource_unsupported),
            pso_stream_rejects: self
                .pso_stream_rejects
                .saturating_sub(baseline.pso_stream_rejects),
            pso_stream_rejects_mesh_stage: self
                .pso_stream_rejects_mesh_stage
                .saturating_sub(baseline.pso_stream_rejects_mesh_stage),
            pso_stream_rejects_mesh_only: self
                .pso_stream_rejects_mesh_only
                .saturating_sub(baseline.pso_stream_rejects_mesh_only),
            pso_stream_rejects_amp_mesh: self
                .pso_stream_rejects_amp_mesh
                .saturating_sub(baseline.pso_stream_rejects_amp_mesh),
            pso_stream_rejects_depth_bounds: self
                .pso_stream_rejects_depth_bounds
                .saturating_sub(baseline.pso_stream_rejects_depth_bounds),
            pso_stream_rejects_missing_ps: self
                .pso_stream_rejects_missing_ps
                .saturating_sub(baseline.pso_stream_rejects_missing_ps),
            pso_calls_graphics_desc: self
                .pso_calls_graphics_desc
                .saturating_sub(baseline.pso_calls_graphics_desc),
            pso_calls_compute_desc: self
                .pso_calls_compute_desc
                .saturating_sub(baseline.pso_calls_compute_desc),
            pso_calls_stream: self
                .pso_calls_stream
                .saturating_sub(baseline.pso_calls_stream),
            pso_calls_compute_x: self
                .pso_calls_compute_x
                .saturating_sub(baseline.pso_calls_compute_x),
            pso_calls_stream_x: self
                .pso_calls_stream_x
                .saturating_sub(baseline.pso_calls_stream_x),
            mesh_pso_unique_ms_hashes: self
                .mesh_pso_unique_ms_hashes
                .saturating_sub(baseline.mesh_pso_unique_ms_hashes),
            mesh_pso_unique_as_hashes: self
                .mesh_pso_unique_as_hashes
                .saturating_sub(baseline.mesh_pso_unique_as_hashes),
            mesh_pso_binds: self.mesh_pso_binds.saturating_sub(baseline.mesh_pso_binds),
            mesh_draws_recorded: self
                .mesh_draws_recorded
                .saturating_sub(baseline.mesh_draws_recorded),
            mesh_draws_skipped: self
                .mesh_draws_skipped
                .saturating_sub(baseline.mesh_draws_skipped),
            pso: self.pso.saturating_sub(baseline.pso),
        }
    }
}

impl GpuExecutionMilestones {
    /// Construct a zero-initialized milestone counter set.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            successful_compute_psos: AtomicU64::new(0),
            successful_graphics_psos: AtomicU64::new(0),
            successful_mesh_psos: AtomicU64::new(0),
            compute_dispatches: AtomicU64::new(0),
            draw_calls: AtomicU64::new(0),
            command_list_submissions: AtomicU64::new(0),
            completed_gpu_submissions: AtomicU64::new(0),
            presented_frames: AtomicU64::new(0),
            draw_calls_attempted: AtomicU64::new(0),
            draw_calls_rejected: AtomicU64::new(0),
            compute_dispatches_attempted: AtomicU64::new(0),
            compute_dispatches_rejected: AtomicU64::new(0),
            execute_indirect_calls: AtomicU64::new(0),
            render_target_clears: AtomicU64::new(0),
            cmdlist_close_errors: AtomicU64::new(0),
            cmdlist_reset_errors: AtomicU64::new(0),
            unavailable_psos_created: AtomicU64::new(0),
            unavailable_pso_draws_skipped: AtomicU64::new(0),
            unavailable_pso_dispatches_skipped: AtomicU64::new(0),
            inline_va_dispatches_skipped: AtomicU64::new(0),
            inline_va_draws_skipped: AtomicU64::new(0),
            unbounded_psb_bitcast_dispatches_skipped: AtomicU64::new(0),
            unbounded_psb_bitcast_draws_skipped: AtomicU64::new(0),
            null_root_views_bound: AtomicU64::new(0),
            null_root_views_dropped: AtomicU64::new(0),
            diag_psb_uma_admitted: AtomicU64::new(0),
            diag_psb_uma_rejected_unknown: AtomicU64::new(0),
            diag_psb_uma_gpu_faults: AtomicU64::new(0),
            diag_shadow_admitted: AtomicU64::new(0),
            diag_shadow_slabs_created: AtomicU64::new(0),
            diag_shadow_bytes_allocated: AtomicU64::new(0),
            diag_shadow_refreshes: AtomicU64::new(0),
            diag_shadow_overshoot_writes: AtomicU64::new(0),
            diag_shadow_initial_fill_submits: AtomicU64::new(0),
            diag_shadow_initial_fill_us_total: AtomicU64::new(0),
            diag_shadow_initial_fill_us_max: AtomicU64::new(0),
            diag_shadow_copy_src_shadow_hits: AtomicU64::new(0),
            diag_shadow_copy_src_guest_fallbacks: AtomicU64::new(0),
            diag_shadow_copy_hybrid_splits: AtomicU64::new(0),
            diag_shadow_submit_scan_scans: AtomicU64::new(0),
            diag_shadow_submit_scan_addresses_found: AtomicU64::new(0),
            diag_shadow_submit_scan_ranges_promoted: AtomicU64::new(0),
            diag_shadow_submit_scan_lists_replayed: AtomicU64::new(0),
            diag_shadow_submit_scan_still_zero: AtomicU64::new(0),
            diag_shadow_submit_scan_refusals: AtomicU64::new(0),
            diag_shadow_submit_scan_memory_refusals: AtomicU64::new(0),
            diag_shadow_submit_scan_stale_lists: AtomicU64::new(0),
            diag_shadow_submit_scan_records_dropped: AtomicU64::new(0),
            diag_shadow_submit_scan_failures: AtomicU64::new(0),
            diag_shadow_submit_scan_bytes_allocated: AtomicU64::new(0),
            diag_shadow_submit_scan_cpu_us: AtomicU64::new(0),
            rt_stage_gated_dispatches_skipped: AtomicU64::new(0),
            xbox_pre_heaps_slot_calls: [const { AtomicU64::new(0) };
                XBOX_CMDLIST_PRE_HEAPS_SLOT_COUNT],
            root_constants_truncated: AtomicU64::new(0),
            root_constants_no_root_signature: AtomicU64::new(0),
            root_constants_no_parameter: AtomicU64::new(0),
            root_constants_parameter_size: AtomicU64::new(0),
            root_constants_empty: AtomicU64::new(0),
            root_constants_offset_past_end: AtomicU64::new(0),
            root_constants_null_source: AtomicU64::new(0),
            windows_execute_bundle_calls: AtomicU64::new(0),
            ia_vertex_buffer_unbind_unsupported: AtomicU64::new(0),
            sparse_render_target_unsupported: AtomicU64::new(0),
            copy_tiles_unsupported: AtomicU64::new(0),
            discard_resource_unsupported: AtomicU64::new(0),
            pso_stream_rejects: AtomicU64::new(0),
            pso_stream_rejects_mesh_stage: AtomicU64::new(0),
            pso_stream_rejects_mesh_only: AtomicU64::new(0),
            pso_stream_rejects_amp_mesh: AtomicU64::new(0),
            pso_stream_rejects_depth_bounds: AtomicU64::new(0),
            pso_stream_rejects_missing_ps: AtomicU64::new(0),
            pso_calls_graphics_desc: AtomicU64::new(0),
            pso_calls_compute_desc: AtomicU64::new(0),
            pso_calls_stream: AtomicU64::new(0),
            pso_calls_compute_x: AtomicU64::new(0),
            pso_calls_stream_x: AtomicU64::new(0),
            mesh_pso_unique_ms_hashes: AtomicU64::new(0),
            mesh_pso_unique_as_hashes: AtomicU64::new(0),
            mesh_pso_binds: AtomicU64::new(0),
            mesh_draws_recorded: AtomicU64::new(0),
            mesh_draws_skipped: AtomicU64::new(0),
            pso: PsoLifecycleCounters::new(),
        }
    }

    /// Capture a plain-data snapshot of all milestone counters.
    #[must_use]
    pub fn snapshot(&self) -> GpuExecutionMilestonesSnapshot {
        GpuExecutionMilestonesSnapshot {
            successful_compute_psos: self.successful_compute_psos.load(Ordering::Acquire),
            successful_graphics_psos: self.successful_graphics_psos.load(Ordering::Acquire),
            successful_mesh_psos: self.successful_mesh_psos.load(Ordering::Acquire),
            compute_dispatches: self.compute_dispatches.load(Ordering::Acquire),
            draw_calls: self.draw_calls.load(Ordering::Acquire),
            command_list_submissions: self.command_list_submissions.load(Ordering::Acquire),
            completed_gpu_submissions: self.completed_gpu_submissions.load(Ordering::Acquire),
            presented_frames: self.presented_frames.load(Ordering::Acquire),
            draw_calls_attempted: self.draw_calls_attempted.load(Ordering::Acquire),
            draw_calls_rejected: self.draw_calls_rejected.load(Ordering::Acquire),
            compute_dispatches_attempted: self.compute_dispatches_attempted.load(Ordering::Acquire),
            compute_dispatches_rejected: self.compute_dispatches_rejected.load(Ordering::Acquire),
            execute_indirect_calls: self.execute_indirect_calls.load(Ordering::Acquire),
            render_target_clears: self.render_target_clears.load(Ordering::Acquire),
            cmdlist_close_errors: self.cmdlist_close_errors.load(Ordering::Acquire),
            cmdlist_reset_errors: self.cmdlist_reset_errors.load(Ordering::Acquire),
            unavailable_psos_created: self.unavailable_psos_created.load(Ordering::Acquire),
            unavailable_pso_draws_skipped: self
                .unavailable_pso_draws_skipped
                .load(Ordering::Acquire),
            unavailable_pso_dispatches_skipped: self
                .unavailable_pso_dispatches_skipped
                .load(Ordering::Acquire),
            inline_va_dispatches_skipped: self.inline_va_dispatches_skipped.load(Ordering::Acquire),
            inline_va_draws_skipped: self.inline_va_draws_skipped.load(Ordering::Acquire),
            unbounded_psb_bitcast_dispatches_skipped: self
                .unbounded_psb_bitcast_dispatches_skipped
                .load(Ordering::Acquire),
            unbounded_psb_bitcast_draws_skipped: self
                .unbounded_psb_bitcast_draws_skipped
                .load(Ordering::Acquire),
            null_root_views_bound: self.null_root_views_bound.load(Ordering::Acquire),
            null_root_views_dropped: self.null_root_views_dropped.load(Ordering::Acquire),
            diag_psb_uma_admitted: self.diag_psb_uma_admitted.load(Ordering::Acquire),
            diag_psb_uma_rejected_unknown: self
                .diag_psb_uma_rejected_unknown
                .load(Ordering::Acquire),
            diag_psb_uma_gpu_faults: self.diag_psb_uma_gpu_faults.load(Ordering::Acquire),
            diag_shadow_admitted: self.diag_shadow_admitted.load(Ordering::Acquire),
            diag_shadow_slabs_created: self.diag_shadow_slabs_created.load(Ordering::Acquire),
            diag_shadow_bytes_allocated: self.diag_shadow_bytes_allocated.load(Ordering::Acquire),
            diag_shadow_refreshes: self.diag_shadow_refreshes.load(Ordering::Acquire),
            diag_shadow_overshoot_writes: self.diag_shadow_overshoot_writes.load(Ordering::Acquire),
            diag_shadow_initial_fill_submits: self
                .diag_shadow_initial_fill_submits
                .load(Ordering::Acquire),
            diag_shadow_initial_fill_us_total: self
                .diag_shadow_initial_fill_us_total
                .load(Ordering::Acquire),
            diag_shadow_initial_fill_us_max: self
                .diag_shadow_initial_fill_us_max
                .load(Ordering::Acquire),
            diag_shadow_copy_src_shadow_hits: self
                .diag_shadow_copy_src_shadow_hits
                .load(Ordering::Acquire),
            diag_shadow_copy_src_guest_fallbacks: self
                .diag_shadow_copy_src_guest_fallbacks
                .load(Ordering::Acquire),
            diag_shadow_copy_hybrid_splits: self
                .diag_shadow_copy_hybrid_splits
                .load(Ordering::Acquire),
            diag_shadow_submit_scan_scans: self
                .diag_shadow_submit_scan_scans
                .load(Ordering::Acquire),
            diag_shadow_submit_scan_addresses_found: self
                .diag_shadow_submit_scan_addresses_found
                .load(Ordering::Acquire),
            diag_shadow_submit_scan_ranges_promoted: self
                .diag_shadow_submit_scan_ranges_promoted
                .load(Ordering::Acquire),
            diag_shadow_submit_scan_lists_replayed: self
                .diag_shadow_submit_scan_lists_replayed
                .load(Ordering::Acquire),
            diag_shadow_submit_scan_still_zero: self
                .diag_shadow_submit_scan_still_zero
                .load(Ordering::Acquire),
            diag_shadow_submit_scan_refusals: self
                .diag_shadow_submit_scan_refusals
                .load(Ordering::Acquire),
            diag_shadow_submit_scan_memory_refusals: self
                .diag_shadow_submit_scan_memory_refusals
                .load(Ordering::Acquire),
            diag_shadow_submit_scan_stale_lists: self
                .diag_shadow_submit_scan_stale_lists
                .load(Ordering::Acquire),
            diag_shadow_submit_scan_records_dropped: self
                .diag_shadow_submit_scan_records_dropped
                .load(Ordering::Acquire),
            diag_shadow_submit_scan_failures: self
                .diag_shadow_submit_scan_failures
                .load(Ordering::Acquire),
            diag_shadow_submit_scan_bytes_allocated: self
                .diag_shadow_submit_scan_bytes_allocated
                .load(Ordering::Acquire),
            diag_shadow_submit_scan_cpu_us: self
                .diag_shadow_submit_scan_cpu_us
                .load(Ordering::Acquire),
            rt_stage_gated_dispatches_skipped: self
                .rt_stage_gated_dispatches_skipped
                .load(Ordering::Acquire),
            root_constants_truncated: self.root_constants_truncated.load(Ordering::Acquire),
            root_constants_no_root_signature: self
                .root_constants_no_root_signature
                .load(Ordering::Acquire),
            root_constants_no_parameter: self.root_constants_no_parameter.load(Ordering::Acquire),
            root_constants_parameter_size: self
                .root_constants_parameter_size
                .load(Ordering::Acquire),
            root_constants_empty: self.root_constants_empty.load(Ordering::Acquire),
            root_constants_offset_past_end: self
                .root_constants_offset_past_end
                .load(Ordering::Acquire),
            root_constants_null_source: self.root_constants_null_source.load(Ordering::Acquire),
            windows_execute_bundle_calls: self.windows_execute_bundle_calls.load(Ordering::Acquire),
            ia_vertex_buffer_unbind_unsupported: self
                .ia_vertex_buffer_unbind_unsupported
                .load(Ordering::Acquire),
            sparse_render_target_unsupported: self
                .sparse_render_target_unsupported
                .load(Ordering::Acquire),
            copy_tiles_unsupported: self.copy_tiles_unsupported.load(Ordering::Acquire),
            discard_resource_unsupported: self.discard_resource_unsupported.load(Ordering::Acquire),
            xbox_pre_heaps_slot_calls: std::array::from_fn(|i| {
                self.xbox_pre_heaps_slot_calls[i].load(Ordering::Acquire)
            }),
            pso_stream_rejects: self.pso_stream_rejects.load(Ordering::Acquire),
            pso_stream_rejects_mesh_stage: self
                .pso_stream_rejects_mesh_stage
                .load(Ordering::Acquire),
            pso_stream_rejects_mesh_only: self.pso_stream_rejects_mesh_only.load(Ordering::Acquire),
            pso_stream_rejects_amp_mesh: self.pso_stream_rejects_amp_mesh.load(Ordering::Acquire),
            pso_stream_rejects_depth_bounds: self
                .pso_stream_rejects_depth_bounds
                .load(Ordering::Acquire),
            pso_stream_rejects_missing_ps: self
                .pso_stream_rejects_missing_ps
                .load(Ordering::Acquire),
            pso_calls_graphics_desc: self.pso_calls_graphics_desc.load(Ordering::Acquire),
            pso_calls_compute_desc: self.pso_calls_compute_desc.load(Ordering::Acquire),
            pso_calls_stream: self.pso_calls_stream.load(Ordering::Acquire),
            pso_calls_compute_x: self.pso_calls_compute_x.load(Ordering::Acquire),
            pso_calls_stream_x: self.pso_calls_stream_x.load(Ordering::Acquire),
            mesh_pso_unique_ms_hashes: self.mesh_pso_unique_ms_hashes.load(Ordering::Acquire),
            mesh_pso_unique_as_hashes: self.mesh_pso_unique_as_hashes.load(Ordering::Acquire),
            mesh_pso_binds: self.mesh_pso_binds.load(Ordering::Acquire),
            mesh_draws_recorded: self.mesh_draws_recorded.load(Ordering::Acquire),
            mesh_draws_skipped: self.mesh_draws_skipped.load(Ordering::Acquire),
            pso: self.pso.snapshot(),
        }
    }

    /// Reset all milestone counters to zero.
    pub fn reset(&self) {
        self.successful_compute_psos.store(0, Ordering::Release);
        self.successful_graphics_psos.store(0, Ordering::Release);
        self.successful_mesh_psos.store(0, Ordering::Release);
        self.compute_dispatches.store(0, Ordering::Release);
        self.draw_calls.store(0, Ordering::Release);
        self.command_list_submissions.store(0, Ordering::Release);
        self.completed_gpu_submissions.store(0, Ordering::Release);
        self.presented_frames.store(0, Ordering::Release);
        self.draw_calls_attempted.store(0, Ordering::Release);
        self.draw_calls_rejected.store(0, Ordering::Release);
        self.compute_dispatches_attempted
            .store(0, Ordering::Release);
        self.compute_dispatches_rejected.store(0, Ordering::Release);
        self.execute_indirect_calls.store(0, Ordering::Release);
        self.render_target_clears.store(0, Ordering::Release);
        self.cmdlist_close_errors.store(0, Ordering::Release);
        self.cmdlist_reset_errors.store(0, Ordering::Release);
        self.unavailable_psos_created.store(0, Ordering::Release);
        self.unavailable_pso_draws_skipped
            .store(0, Ordering::Release);
        self.unavailable_pso_dispatches_skipped
            .store(0, Ordering::Release);
        self.inline_va_dispatches_skipped
            .store(0, Ordering::Release);
        self.inline_va_draws_skipped.store(0, Ordering::Release);
        self.unbounded_psb_bitcast_dispatches_skipped
            .store(0, Ordering::Release);
        self.unbounded_psb_bitcast_draws_skipped
            .store(0, Ordering::Release);
        self.null_root_views_bound.store(0, Ordering::Release);
        self.null_root_views_dropped.store(0, Ordering::Release);
        self.diag_psb_uma_admitted.store(0, Ordering::Release);
        self.diag_psb_uma_rejected_unknown
            .store(0, Ordering::Release);
        self.diag_psb_uma_gpu_faults.store(0, Ordering::Release);
        self.diag_shadow_admitted.store(0, Ordering::Release);
        self.diag_shadow_slabs_created.store(0, Ordering::Release);
        self.diag_shadow_bytes_allocated.store(0, Ordering::Release);
        self.diag_shadow_refreshes.store(0, Ordering::Release);
        self.diag_shadow_overshoot_writes
            .store(0, Ordering::Release);
        self.diag_shadow_initial_fill_submits
            .store(0, Ordering::Release);
        self.diag_shadow_initial_fill_us_total
            .store(0, Ordering::Release);
        self.diag_shadow_initial_fill_us_max
            .store(0, Ordering::Release);
        self.diag_shadow_copy_src_shadow_hits
            .store(0, Ordering::Release);
        self.diag_shadow_copy_src_guest_fallbacks
            .store(0, Ordering::Release);
        self.diag_shadow_copy_hybrid_splits
            .store(0, Ordering::Release);
        self.diag_shadow_submit_scan_scans
            .store(0, Ordering::Release);
        self.diag_shadow_submit_scan_addresses_found
            .store(0, Ordering::Release);
        self.diag_shadow_submit_scan_ranges_promoted
            .store(0, Ordering::Release);
        self.diag_shadow_submit_scan_lists_replayed
            .store(0, Ordering::Release);
        self.diag_shadow_submit_scan_still_zero
            .store(0, Ordering::Release);
        self.diag_shadow_submit_scan_refusals
            .store(0, Ordering::Release);
        self.diag_shadow_submit_scan_memory_refusals
            .store(0, Ordering::Release);
        self.diag_shadow_submit_scan_stale_lists
            .store(0, Ordering::Release);
        self.diag_shadow_submit_scan_records_dropped
            .store(0, Ordering::Release);
        self.diag_shadow_submit_scan_failures
            .store(0, Ordering::Release);
        self.diag_shadow_submit_scan_bytes_allocated
            .store(0, Ordering::Release);
        self.diag_shadow_submit_scan_cpu_us
            .store(0, Ordering::Release);
        self.rt_stage_gated_dispatches_skipped
            .store(0, Ordering::Release);
        self.root_constants_truncated.store(0, Ordering::Release);
        self.root_constants_no_root_signature
            .store(0, Ordering::Release);
        self.root_constants_no_parameter.store(0, Ordering::Release);
        self.root_constants_parameter_size
            .store(0, Ordering::Release);
        self.root_constants_empty.store(0, Ordering::Release);
        self.root_constants_offset_past_end
            .store(0, Ordering::Release);
        self.root_constants_null_source.store(0, Ordering::Release);
        self.windows_execute_bundle_calls
            .store(0, Ordering::Release);
        self.ia_vertex_buffer_unbind_unsupported
            .store(0, Ordering::Release);
        self.sparse_render_target_unsupported
            .store(0, Ordering::Release);
        self.copy_tiles_unsupported.store(0, Ordering::Release);
        self.discard_resource_unsupported
            .store(0, Ordering::Release);
        for calls in &self.xbox_pre_heaps_slot_calls {
            calls.store(0, Ordering::Release);
        }
        self.pso_stream_rejects.store(0, Ordering::Release);
        self.pso_stream_rejects_mesh_stage
            .store(0, Ordering::Release);
        self.pso_stream_rejects_mesh_only
            .store(0, Ordering::Release);
        self.pso_stream_rejects_amp_mesh.store(0, Ordering::Release);
        self.pso_stream_rejects_depth_bounds
            .store(0, Ordering::Release);
        self.pso_stream_rejects_missing_ps
            .store(0, Ordering::Release);
        self.pso_calls_graphics_desc.store(0, Ordering::Release);
        self.pso_calls_compute_desc.store(0, Ordering::Release);
        self.pso_calls_stream.store(0, Ordering::Release);
        self.pso_calls_compute_x.store(0, Ordering::Release);
        self.pso_calls_stream_x.store(0, Ordering::Release);
        self.mesh_pso_unique_ms_hashes.store(0, Ordering::Release);
        self.mesh_pso_unique_as_hashes.store(0, Ordering::Release);
        self.mesh_pso_binds.store(0, Ordering::Release);
        self.mesh_draws_recorded.store(0, Ordering::Release);
        self.mesh_draws_skipped.store(0, Ordering::Release);
        self.pso.reset();
    }
}

static GPU_MILESTONES: GpuExecutionMilestones = GpuExecutionMilestones::new();

#[cfg(test)]
thread_local! {
    static THREAD_MILESTONES: GpuExecutionMilestones = const { GpuExecutionMilestones::new() };
}

/// Add `n` to a process-wide counter and, in tests, to the calling thread's own count of it, which
/// tests running at the same time cannot change. Returns the process-wide count before.
fn count(pick: fn(&GpuExecutionMilestones) -> &AtomicU64, n: u64) -> u64 {
    let before = pick(&GPU_MILESTONES).fetch_add(n, Ordering::AcqRel);
    #[cfg(test)]
    THREAD_MILESTONES.with(|own| pick(own).fetch_add(n, Ordering::Relaxed));
    before
}

/// What the calling thread has added through [`count`]. Every other field is zero, so a test may
/// read only counters recorded that way.
#[cfg(test)]
pub(crate) fn snapshot_thread_milestones() -> GpuExecutionMilestonesSnapshot {
    THREAD_MILESTONES.with(GpuExecutionMilestones::snapshot)
}

static MESH_MS_HASHES: OnceLock<Mutex<HashSet<[u8; 32]>>> = OnceLock::new();
static MESH_AS_HASHES: OnceLock<Mutex<HashSet<[u8; 32]>>> = OnceLock::new();

fn record_capped_shader_hash(
    set_cell: &OnceLock<Mutex<HashSet<[u8; 32]>>>,
    counter: &AtomicU64,
    bytes: &[u8],
) {
    let digest: [u8; 32] = *blake3::hash(bytes).as_bytes();
    let set = set_cell.get_or_init(|| Mutex::new(HashSet::new()));
    let mut guard = set.lock().unwrap_or_else(|p| p.into_inner());
    if guard.len() >= MAX_MESH_PSO_HASH_SET_LEN || guard.contains(&digest) {
        return;
    }
    guard.insert(digest);
    let len = guard.len() as u64;
    drop(guard);
    counter.store(len, Ordering::Release);
}

/// Record a non-empty MS shader bytecode digest in the bounded distinct-hash set (count only).
pub fn record_mesh_ms_hash(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    record_capped_shader_hash(
        &MESH_MS_HASHES,
        &GPU_MILESTONES.mesh_pso_unique_ms_hashes,
        bytes,
    );
}

/// Record a non-empty AS shader bytecode digest in the bounded distinct-hash set (count only).
pub fn record_mesh_as_hash(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    record_capped_shader_hash(
        &MESH_AS_HASHES,
        &GPU_MILESTONES.mesh_pso_unique_as_hashes,
        bytes,
    );
}

/// Access the process-global [`GpuExecutionMilestones`] counters.
#[must_use]
pub fn gpu_execution_milestones() -> &'static GpuExecutionMilestones {
    &GPU_MILESTONES
}

/// Snapshot the process-global [`GpuExecutionMilestones`] counters.
#[must_use]
pub fn snapshot_gpu_execution_milestones() -> GpuExecutionMilestonesSnapshot {
    GPU_MILESTONES.snapshot()
}

/// Total observed GPU draw, mesh-draw, compute-dispatch, and recorded indirect draw/dispatch count
/// across the process-global counters (lock-free atomic loads).
#[must_use]
pub fn observed_gpu_draw_and_dispatch_count() -> u64 {
    let ei = super::cmdlist::snapshot_execute_indirect_telemetry();
    GPU_MILESTONES
        .draw_calls
        .load(Ordering::Relaxed)
        .saturating_add(GPU_MILESTONES.compute_dispatches.load(Ordering::Relaxed))
        .saturating_add(GPU_MILESTONES.mesh_draws_recorded.load(Ordering::Relaxed))
        .saturating_add(ei.draw.recorded)
        .saturating_add(ei.draw_indexed.recorded)
        .saturating_add(ei.dispatch.recorded)
        .saturating_add(ei.dispatch_mesh.recorded)
}

/// Reset the process-global [`GpuExecutionMilestones`] counters to zero.
pub fn reset_gpu_execution_milestones() {
    GPU_MILESTONES.reset();
    if let Some(set) = MESH_MS_HASHES.get() {
        set.lock().unwrap_or_else(|p| p.into_inner()).clear();
    }
    if let Some(set) = MESH_AS_HASHES.get() {
        set.lock().unwrap_or_else(|p| p.into_inner()).clear();
    }
}

/// Increment `successful_compute_psos` and return the combined cumulative successful PSO count.
pub fn record_successful_compute_pso() -> u64 {
    let prev = count(|m| &m.successful_compute_psos, 1);
    let gfx = GPU_MILESTONES
        .successful_graphics_psos
        .load(Ordering::Acquire);
    prev.saturating_add(1).saturating_add(gfx)
}

/// Increment `successful_graphics_psos` and return the combined cumulative successful PSO count.
pub fn record_successful_graphics_pso() -> u64 {
    let prev = count(|m| &m.successful_graphics_psos, 1);
    let comp = GPU_MILESTONES
        .successful_compute_psos
        .load(Ordering::Acquire);
    prev.saturating_add(1).saturating_add(comp)
}

/// Increment `successful_mesh_psos` AND `successful_graphics_psos`, returning the combined
/// cumulative successful PSO count.
pub fn record_successful_mesh_pso() -> u64 {
    GPU_MILESTONES
        .successful_mesh_psos
        .fetch_add(1, Ordering::Relaxed);
    record_successful_graphics_pso()
}

/// Increment `mesh_pso_binds`.
pub fn record_mesh_pso_bind() {
    GPU_MILESTONES
        .mesh_pso_binds
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `mesh_draws_recorded`.
pub fn record_mesh_draw_recorded() {
    GPU_MILESTONES
        .mesh_draws_recorded
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `mesh_draws_skipped`.
pub fn record_mesh_draw_skipped() {
    GPU_MILESTONES
        .mesh_draws_skipped
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `compute_dispatches`.
pub fn record_compute_dispatch() {
    count(|m| &m.compute_dispatches, 1);
}

/// Increment `compute_dispatches` and return the 1-based ordinal for this accepted dispatch.
pub(crate) fn record_compute_dispatch_with_ordinal() -> u64 {
    count(|m| &m.compute_dispatches, 1) + 1
}

/// Increment `draw_calls`.
pub fn record_draw_call() {
    count(|m| &m.draw_calls, 1);
}

/// Increment `draw_calls` and return the 1-based ordinal for this accepted draw.
pub(crate) fn record_draw_call_with_ordinal() -> u64 {
    count(|m| &m.draw_calls, 1) + 1
}

/// Increment `command_list_submissions`.
pub fn record_command_list_submission() {
    count(|m| &m.command_list_submissions, 1);
}

/// Increment `completed_gpu_submissions`.
///
/// Tracks host-accepted `ExecuteCommandLists` submissions (`HostGpu::submit` returning `Ok(())`),
/// not fence-retired GPU executions. Fence signal/wait submits and staging-readback submits are
/// deliberately excluded so `completed_gpu_submissions <= command_list_submissions` holds.
pub fn record_completed_gpu_submission() {
    count(|m| &m.completed_gpu_submissions, 1);
}

/// Increment `presented_frames`.
pub fn record_presented_frame() {
    let now = PRESENT_CLOCK
        .get_or_init(Instant::now)
        .elapsed()
        .as_millis() as u64;
    // Stored plus one so that zero means "nothing presented". Store with `Release` BEFORE
    // incrementing `presented_frames` (`AcqRel`) so `present_interval_ms()` (`Acquire` on
    // `presented_frames`, then `Acquire` on `LAST_PRESENT_MS`, then `Acquire` on
    // `presented_frames`) never pairs a newer present count with the previous interval's age.
    LAST_PRESENT_MS.store(now.saturating_add(1), Ordering::Release);
    count(|m| &m.presented_frames, 1);
    crate::frame_cost::on_present();
    crate::resource::on_frame_presented();
    crate::rt_control::shadow_late_pages::on_present();
}

static PRESENT_CLOCK: OnceLock<Instant> = OnceLock::new();
static LAST_PRESENT_MS: AtomicU64 = AtomicU64::new(0);

/// Bounded retries when reading `(presented_frames, ms_since_last_present)` across a concurrent
/// present.
const PRESENT_READ_MAX_RETRIES: usize = 4;

/// Forget the last presented frame, so a new session reports none until its own first one.
/// `PRESENT_CLOCK` is only the origin of the stored time and stays.
pub(crate) fn clear_last_present() {
    LAST_PRESENT_MS.store(0, Ordering::Release);
}

/// Milliseconds since the last presented frame, or `None` if none was presented.
///
/// Takes no lock and does not allocate, so an exception handler may call it.
#[must_use]
pub fn ms_since_last_present() -> Option<u64> {
    let last = LAST_PRESENT_MS.load(Ordering::Acquire).checked_sub(1)?;
    let clock = PRESENT_CLOCK.get()?;
    Some((clock.elapsed().as_millis() as u64).saturating_sub(last))
}

/// Read `(presented_frames, ms_since_last_present)` so that the count and age belong together,
/// loading only `presented_frames` and `LAST_PRESENT_MS` rather than the full milestone snapshot.
pub(crate) fn present_interval_ms() -> Option<(u64, u64)> {
    read_present_interval_ms(
        || GPU_MILESTONES.presented_frames.load(Ordering::Acquire),
        ms_since_last_present,
    )
}

/// Read `(count, age_ms)` by reading `count`, `age_ms`, and `count` again with bounded retries so
/// a present in between cannot pair the newer present count with the older interval's age.
pub(crate) fn read_present_interval_ms(
    mut read_presents: impl FnMut() -> u64,
    mut read_age_ms: impl FnMut() -> Option<u64>,
) -> Option<(u64, u64)> {
    let mut last_count = 0u64;
    for _ in 0..PRESENT_READ_MAX_RETRIES {
        let before = read_presents();
        if before == 0 {
            return None;
        }
        let age_ms = read_age_ms()?;
        let after = read_presents();
        if before == after {
            return Some((before, age_ms));
        }
        last_count = after;
    }
    // Every retry observed a fresh present, so the newest present happened just now.
    (last_count > 0).then_some((last_count, 0))
}

/// Increment `draw_calls_attempted`.
pub fn record_draw_call_attempted() {
    GPU_MILESTONES
        .draw_calls_attempted
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `draw_calls_rejected`.
pub fn record_draw_call_rejected() {
    GPU_MILESTONES
        .draw_calls_rejected
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `compute_dispatches_attempted`.
pub fn record_compute_dispatch_attempted() {
    GPU_MILESTONES
        .compute_dispatches_attempted
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `compute_dispatches_rejected`.
pub fn record_compute_dispatch_rejected() {
    GPU_MILESTONES
        .compute_dispatches_rejected
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `execute_indirect_calls`.
pub fn record_execute_indirect_call() {
    GPU_MILESTONES
        .execute_indirect_calls
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `render_target_clears`.
pub fn record_render_target_clear() {
    GPU_MILESTONES
        .render_target_clears
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `cmdlist_close_errors`.
pub fn record_cmdlist_close_error() {
    GPU_MILESTONES
        .cmdlist_close_errors
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `cmdlist_reset_errors`.
pub fn record_cmdlist_reset_error() {
    GPU_MILESTONES
        .cmdlist_reset_errors
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `unavailable_psos_created`.
pub fn record_unavailable_pso_created() {
    GPU_MILESTONES
        .unavailable_psos_created
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `unavailable_pso_draws_skipped`.
pub fn record_unavailable_pso_draw_skipped() {
    GPU_MILESTONES
        .unavailable_pso_draws_skipped
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `unavailable_pso_dispatches_skipped`.
pub fn record_unavailable_pso_dispatch_skipped() {
    GPU_MILESTONES
        .unavailable_pso_dispatches_skipped
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `inline_va_dispatches_skipped`.
pub fn record_inline_va_dispatch_skipped() {
    GPU_MILESTONES
        .inline_va_dispatches_skipped
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `inline_va_draws_skipped`.
pub fn record_inline_va_draw_skipped() {
    GPU_MILESTONES
        .inline_va_draws_skipped
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `unbounded_psb_bitcast_dispatches_skipped`.
pub fn record_unbounded_psb_bitcast_dispatch_skipped() {
    count(|m| &m.unbounded_psb_bitcast_dispatches_skipped, 1);
}

/// Increment `null_root_views_bound`.
pub fn record_null_root_view_bound() {
    count(|m| &m.null_root_views_bound, 1);
}

/// Increment `null_root_views_dropped`.
pub fn record_null_root_view_dropped() {
    count(|m| &m.null_root_views_dropped, 1);
}

/// Increment `unbounded_psb_bitcast_draws_skipped`.
pub fn record_unbounded_psb_bitcast_draw_skipped() {
    GPU_MILESTONES
        .unbounded_psb_bitcast_draws_skipped
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `diag_psb_uma_admitted` (`#1009`).
pub fn record_diag_psb_uma_admitted() {
    count(|m| &m.diag_psb_uma_admitted, 1);
}

/// Increment `diag_psb_uma_rejected_unknown` (`#1009`).
pub fn record_diag_psb_uma_rejected_unknown() {
    count(|m| &m.diag_psb_uma_rejected_unknown, 1);
}

/// Increment `diag_psb_uma_gpu_faults` (`#1009`).
pub fn record_diag_psb_uma_gpu_fault() {
    GPU_MILESTONES
        .diag_psb_uma_gpu_faults
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `diag_shadow_admitted` (`#1015`).
pub fn record_diag_shadow_admitted() {
    count(|m| &m.diag_shadow_admitted, 1);
}

/// Increment `diag_shadow_slabs_created` and add `bytes` to `diag_shadow_bytes_allocated` (`#1015`).
pub fn record_diag_shadow_slab_created(bytes: u64) {
    count(|m| &m.diag_shadow_slabs_created, 1);
    count(|m| &m.diag_shadow_bytes_allocated, bytes);
}

/// Increment `diag_shadow_refreshes` (`#1015`).
pub fn record_diag_shadow_refresh() {
    count(|m| &m.diag_shadow_refreshes, 1);
}

/// Add one submit-time Loop 3 scan's totals (`#1157`).
pub fn record_diag_shadow_submit_scan(counts: &ShadowSubmitScanCounts) {
    let totals: [(fn(&GpuExecutionMilestones) -> &AtomicU64, u64); 12] = [
        (|m| &m.diag_shadow_submit_scan_scans, counts.scans),
        (
            |m| &m.diag_shadow_submit_scan_addresses_found,
            counts.addresses_found,
        ),
        (
            |m| &m.diag_shadow_submit_scan_ranges_promoted,
            counts.ranges_promoted,
        ),
        (
            |m| &m.diag_shadow_submit_scan_lists_replayed,
            counts.lists_replayed,
        ),
        (|m| &m.diag_shadow_submit_scan_still_zero, counts.still_zero),
        (|m| &m.diag_shadow_submit_scan_refusals, counts.refusals),
        (
            |m| &m.diag_shadow_submit_scan_memory_refusals,
            counts.memory_refusals,
        ),
        (
            |m| &m.diag_shadow_submit_scan_stale_lists,
            counts.stale_lists,
        ),
        (
            |m| &m.diag_shadow_submit_scan_records_dropped,
            counts.records_dropped,
        ),
        (|m| &m.diag_shadow_submit_scan_failures, counts.failures),
        (
            |m| &m.diag_shadow_submit_scan_bytes_allocated,
            counts.bytes_allocated,
        ),
        (|m| &m.diag_shadow_submit_scan_cpu_us, counts.cpu_us),
    ];
    for (counter, value) in totals {
        count(counter, value);
    }
}

/// Count one scan record dropped by the per-list bound (`#1157`).
pub fn record_diag_shadow_submit_scan_dropped() {
    record_diag_shadow_submit_scan(&ShadowSubmitScanCounts {
        records_dropped: 1,
        ..ShadowSubmitScanCounts::default()
    });
}

/// Increment `diag_shadow_overshoot_writes` (`#1015`, synthetic bounded verification only).
pub fn record_diag_shadow_overshoot_write() {
    count(|m| &m.diag_shadow_overshoot_writes, 1);
}

/// Record one immediate shadow initial-fill GPU submission and its wall-clock duration in
/// microseconds (`#1046`).
pub fn record_diag_shadow_initial_fill(elapsed_us: u64) {
    count(|m| &m.diag_shadow_initial_fill_submits, 1);
    GPU_MILESTONES
        .diag_shadow_initial_fill_us_total
        .fetch_add(elapsed_us, Ordering::Relaxed);
    GPU_MILESTONES
        .diag_shadow_initial_fill_us_max
        .fetch_max(elapsed_us, Ordering::Relaxed);
}

/// Increment `diag_shadow_copy_src_shadow_hits` (`#1062`).
pub fn record_diag_shadow_copy_src_shadow_hit() {
    count(|m| &m.diag_shadow_copy_src_shadow_hits, 1);
}

/// Increment `diag_shadow_copy_src_guest_fallbacks` (`#1062`).
pub fn record_diag_shadow_copy_src_guest_fallback() {
    count(|m| &m.diag_shadow_copy_src_guest_fallbacks, 1);
}

/// Increment `diag_shadow_copy_hybrid_splits` (`#1064`).
pub fn record_diag_shadow_copy_hybrid_split() {
    count(|m| &m.diag_shadow_copy_hybrid_splits, 1);
}

/// Why a `Set*Root32BitConstant(s)` call did not write all of its words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootConstantShortfall {
    /// More words than the parameter holds: the words that fit were written.
    Truncated,
    /// No root signature was set for that bind point.
    NoRootSignature,
    /// The index names no root constants parameter of the signature.
    NoParameter,
    /// The parameter's dword count is zero or over the host limit.
    ParameterSize,
    /// The call carried no words.
    Empty,
    /// The destination offset is at or past the end of the parameter.
    OffsetPastEnd,
    /// The source pointer is null.
    NullSource,
}

/// Count one root constant call that wrote fewer words than it carried.
pub fn record_root_constant_shortfall(why: RootConstantShortfall) {
    let counters = &GPU_MILESTONES;
    let counter = match why {
        RootConstantShortfall::Truncated => &counters.root_constants_truncated,
        RootConstantShortfall::NoRootSignature => &counters.root_constants_no_root_signature,
        RootConstantShortfall::NoParameter => &counters.root_constants_no_parameter,
        RootConstantShortfall::ParameterSize => &counters.root_constants_parameter_size,
        RootConstantShortfall::Empty => &counters.root_constants_empty,
        RootConstantShortfall::OffsetPastEnd => &counters.root_constants_offset_past_end,
        RootConstantShortfall::NullSource => &counters.root_constants_null_source,
    };
    counter.fetch_add(1, Ordering::Relaxed);
}

impl GpuExecutionMilestones {
    /// Count one call of the Xbox slot `index` places after slot 27. True for the first one.
    pub fn record_xbox_pre_heaps_slot_call(&self, index: usize) -> bool {
        self.xbox_pre_heaps_slot_calls
            .get(index)
            .is_some_and(|calls| calls.fetch_add(1, Ordering::Relaxed) == 0)
    }
}

/// Count one call of an Xbox pre-`SetDescriptorHeaps` slot. True for the first one.
pub fn record_xbox_pre_heaps_slot_call(index: usize) -> bool {
    GPU_MILESTONES.record_xbox_pre_heaps_slot_call(index)
}

/// The shutdown line for the calls of Xbox slots `27..=31`, zeros included.
#[must_use]
pub fn format_xbox_pre_heaps_slot_calls(calls: [u64; XBOX_CMDLIST_PRE_HEAPS_SLOT_COUNT]) -> String {
    let [a, b, c, d, e] = calls;
    format!(
        "[nyxia-d3d12] xbox_pre_heaps_slot_calls slot27={a} slot28={b} slot29={c} slot30={d} \
         slot31={e}"
    )
}

/// Count one `ExecuteBundle` call on a Windows-origin list.
pub fn record_windows_execute_bundle_call() {
    GPU_MILESTONES
        .windows_execute_bundle_calls
        .fetch_add(1, Ordering::Relaxed);
}

/// Count one `IASetVertexBuffers` call that unbound a bound slot.
pub fn record_ia_vertex_buffer_unbind_unsupported() {
    count(|m| &m.ia_vertex_buffer_unbind_unsupported, 1);
}

/// Count one `OMSetRenderTargets` call ignored because a null slot comes before a bound one.
pub fn record_sparse_render_target_unsupported() {
    count(|m| &m.sparse_render_target_unsupported, 1);
}

/// Count one `CopyTiles` call kept as a no-op because `HostGpu` has no tile-copy operation.
pub fn record_copy_tiles_unsupported() {
    count(|m| &m.copy_tiles_unsupported, 1);
}

/// Count one `DiscardResource` call kept as a no-op because `HostGpu` has no standalone discard op.
pub fn record_discard_resource_unsupported() {
    count(|m| &m.discard_resource_unsupported, 1);
}

/// Increment `rt_stage_gated_dispatches_skipped`.
pub fn record_rt_stage_gated_dispatch_skipped() {
    GPU_MILESTONES
        .rt_stage_gated_dispatches_skipped
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `pso_stream_reject` counters on a specific [`GpuExecutionMilestones`] instance.
pub(crate) fn record_pso_stream_reject_into(
    milestones: &GpuExecutionMilestones,
    reason: &str,
    subobject_type: Option<u32>,
) {
    use crate::types::{
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
    };

    milestones
        .pso_stream_rejects
        .fetch_add(1, Ordering::Relaxed);
    match reason {
        "unsupported_mesh_shaders" => {
            milestones
                .pso_stream_rejects_mesh_stage
                .fetch_add(1, Ordering::Relaxed);
            milestones
                .pso_stream_rejects_mesh_only
                .fetch_add(1, Ordering::Relaxed);
        }
        "unsupported_amp_shader" => {
            milestones
                .pso_stream_rejects_mesh_stage
                .fetch_add(1, Ordering::Relaxed);
            milestones
                .pso_stream_rejects_amp_mesh
                .fetch_add(1, Ordering::Relaxed);
        }
        "unsupported_shader_stage" => match subobject_type {
            Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS) => {
                milestones
                    .pso_stream_rejects_mesh_stage
                    .fetch_add(1, Ordering::Relaxed);
                milestones
                    .pso_stream_rejects_mesh_only
                    .fetch_add(1, Ordering::Relaxed);
            }
            Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS) => {
                milestones
                    .pso_stream_rejects_mesh_stage
                    .fetch_add(1, Ordering::Relaxed);
                milestones
                    .pso_stream_rejects_amp_mesh
                    .fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        },
        "unsupported_depth_bounds" => {
            milestones
                .pso_stream_rejects_depth_bounds
                .fetch_add(1, Ordering::Relaxed);
        }
        "missing_ps" => {
            milestones
                .pso_stream_rejects_missing_ps
                .fetch_add(1, Ordering::Relaxed);
        }
        _ => {}
    }
}

/// Count a call of a pipeline creation method by its device slot, so that a run says which
/// ways of making a pipeline the program used.
pub(crate) fn record_pso_create_call(slot: u32) {
    let counter = match slot {
        10 => &GPU_MILESTONES.pso_calls_graphics_desc,
        11 => &GPU_MILESTONES.pso_calls_compute_desc,
        47 => &GPU_MILESTONES.pso_calls_stream,
        62 => &GPU_MILESTONES.pso_calls_compute_x,
        86 => &GPU_MILESTONES.pso_calls_stream_x,
        _ => return,
    };
    counter.fetch_add(1, Ordering::Relaxed);
}

/// Increment always-on `CreatePipelineState` stream rejection counters.
///
/// Keys mesh-stage rejections on `AS`/`MS` subobject discriminants (`24`/`25`) paired with
/// `unsupported_shader_stage` rather than the reason token alone, because
/// `unsupported_shader_stage` also covers non-empty `DS`/`HS`/`GS` subobjects.
pub fn record_pso_stream_reject(reason: &str, subobject_type: Option<u32>) {
    record_pso_stream_reject_into(&GPU_MILESTONES, reason, subobject_type);
}

fn add_live_and_peak(live: &AtomicU64, peak: &AtomicU64, bytes: u64) {
    if bytes == 0 {
        return;
    }
    let post = live
        .fetch_add(bytes, Ordering::Relaxed)
        .saturating_add(bytes);
    peak.fetch_max(post, Ordering::Relaxed);
}

fn sub_live_saturating(live: &AtomicU64, bytes: u64) {
    if bytes == 0 {
        return;
    }
    let mut cur = live.load(Ordering::Relaxed);
    loop {
        if cur == 0 {
            return;
        }
        let next = cur.saturating_sub(bytes);
        match live.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return,
            Err(observed) => cur = observed,
        }
    }
}

/// Process-global always-on relaxed-atomic telemetry for guest-layer `ID3D12Resource` lifecycle
/// churn, live/peak logical residency estimates, and host-side CPU shadow duplication.
///
/// Scope and relationship to [`crate::SessionHostResourceStats`]:
/// - `ResourceMemoryProfile` tracks guest-layer D3D12 resource objects (`ResourceInner`) created
///   and destroyed (`created - destroyed == live`), logical byte estimates (excluding aliased
///   subrange views where `owns_host_buffer == false` so shared slabs are never double-counted),
///   reserved resource counts, and host-side CPU shadow allocations (`ResourceInner::shadow`
///   allocated lazily on first `Map` and `GuestVaSync::last_flushed` diff snapshots;
///   `texture_cpu_shadow_*` covers the retained CPU baselines of `XboxTextureGuestBacking`).
/// - [`crate::SessionHostResourceStats`] tracks host-layer `HostGpu` handle/heap residency.
///   The two layers measure overlapping memory from different angles and **must not be summed**.
/// - Placed vs committed resource counts are intentionally deferred to a follow-up slice to avoid
///   threading resource-kind enums through device creation call sites in this slice.
#[derive(Debug, Default)]
pub struct ResourceMemoryProfile {
    /// Cumulative guest buffer resources created.
    pub buffers_created: AtomicU64,
    /// Cumulative guest buffer resources destroyed.
    pub buffers_destroyed: AtomicU64,
    /// Current live logical buffer bytes (aliased views contribute `0`).
    pub buffers_live_bytes: AtomicU64,
    /// Peak observed live logical buffer bytes.
    pub buffers_peak_bytes: AtomicU64,
    /// Current live host-side CPU shadow/snapshot bytes allocated for buffers.
    pub buffer_cpu_shadow_bytes: AtomicU64,
    /// Peak observed host-side CPU shadow/snapshot bytes allocated for buffers.
    pub buffer_cpu_shadow_peak_bytes: AtomicU64,
    /// Cumulative guest texture resources created.
    pub textures_created: AtomicU64,
    /// Cumulative guest texture resources destroyed.
    pub textures_destroyed: AtomicU64,
    /// Current live estimated mip-chain bytes across guest textures.
    pub textures_live_bytes: AtomicU64,
    /// Peak observed live estimated mip-chain bytes across guest textures.
    pub textures_peak_bytes: AtomicU64,
    /// Current live host-side CPU shadow/snapshot bytes allocated for textures.
    pub texture_cpu_shadow_bytes: AtomicU64,
    /// Peak observed host-side CPU shadow/snapshot bytes allocated for textures.
    pub texture_cpu_shadow_peak_bytes: AtomicU64,
    /// Cumulative reserved (`CreateReservedResource*`) guest resources created.
    pub reserved_created: AtomicU64,
    /// Cumulative reserved guest resources destroyed.
    pub reserved_destroyed: AtomicU64,
}

/// Plain-data snapshot of [`ResourceMemoryProfile`].
///
/// Distinct from [`crate::SessionHostResourceStats`]: this snapshot measures guest-layer
/// lifecycle churn (`created - destroyed == live`) and CPU shadow duplication, whereas
/// `SessionHostResourceStats` measures host `HostGpu` handle/heap residency. Never sum byte
/// totals across the two snapshots.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResourceMemoryProfileSnapshot {
    pub buffers_created: u64,
    pub buffers_destroyed: u64,
    pub buffers_live_bytes: u64,
    pub buffers_peak_bytes: u64,
    pub buffer_cpu_shadow_bytes: u64,
    pub buffer_cpu_shadow_peak_bytes: u64,
    pub textures_created: u64,
    pub textures_destroyed: u64,
    pub textures_live_bytes: u64,
    pub textures_peak_bytes: u64,
    pub texture_cpu_shadow_bytes: u64,
    pub texture_cpu_shadow_peak_bytes: u64,
    pub reserved_created: u64,
    pub reserved_destroyed: u64,
}

impl ResourceMemoryProfileSnapshot {
    /// Currently live guest buffer resources (`buffers_created - buffers_destroyed`, saturating).
    #[must_use]
    pub const fn live_buffers(self) -> u64 {
        self.buffers_created.saturating_sub(self.buffers_destroyed)
    }

    /// Currently live guest texture resources (`textures_created - textures_destroyed`, saturating).
    #[must_use]
    pub const fn live_textures(self) -> u64 {
        self.textures_created
            .saturating_sub(self.textures_destroyed)
    }

    /// Currently live reserved guest resources (`reserved_created - reserved_destroyed`, saturating).
    #[must_use]
    pub const fn live_reserved(self) -> u64 {
        self.reserved_created
            .saturating_sub(self.reserved_destroyed)
    }

    /// Component-wise delta against `baseline`.
    ///
    /// Cumulative and live-gauge fields use saturating subtraction (clamping at `0` if pre-baseline
    /// resources were dropped). Peak fields report the observed peak when it strictly exceeded
    /// `baseline`, or `0` otherwise.
    #[must_use]
    pub const fn saturating_sub(self, baseline: Self) -> Self {
        Self {
            buffers_created: self
                .buffers_created
                .saturating_sub(baseline.buffers_created),
            buffers_destroyed: self
                .buffers_destroyed
                .saturating_sub(baseline.buffers_destroyed),
            buffers_live_bytes: self
                .buffers_live_bytes
                .saturating_sub(baseline.buffers_live_bytes),
            buffers_peak_bytes: if self.buffers_peak_bytes > baseline.buffers_peak_bytes {
                self.buffers_peak_bytes
            } else {
                0
            },
            buffer_cpu_shadow_bytes: self
                .buffer_cpu_shadow_bytes
                .saturating_sub(baseline.buffer_cpu_shadow_bytes),
            buffer_cpu_shadow_peak_bytes: if self.buffer_cpu_shadow_peak_bytes
                > baseline.buffer_cpu_shadow_peak_bytes
            {
                self.buffer_cpu_shadow_peak_bytes
            } else {
                0
            },
            textures_created: self
                .textures_created
                .saturating_sub(baseline.textures_created),
            textures_destroyed: self
                .textures_destroyed
                .saturating_sub(baseline.textures_destroyed),
            textures_live_bytes: self
                .textures_live_bytes
                .saturating_sub(baseline.textures_live_bytes),
            textures_peak_bytes: if self.textures_peak_bytes > baseline.textures_peak_bytes {
                self.textures_peak_bytes
            } else {
                0
            },
            texture_cpu_shadow_bytes: self
                .texture_cpu_shadow_bytes
                .saturating_sub(baseline.texture_cpu_shadow_bytes),
            texture_cpu_shadow_peak_bytes: if self.texture_cpu_shadow_peak_bytes
                > baseline.texture_cpu_shadow_peak_bytes
            {
                self.texture_cpu_shadow_peak_bytes
            } else {
                0
            },
            reserved_created: self
                .reserved_created
                .saturating_sub(baseline.reserved_created),
            reserved_destroyed: self
                .reserved_destroyed
                .saturating_sub(baseline.reserved_destroyed),
        }
    }
}

impl ResourceMemoryProfile {
    /// Construct a zero-initialized guest resource memory profile counter set.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buffers_created: AtomicU64::new(0),
            buffers_destroyed: AtomicU64::new(0),
            buffers_live_bytes: AtomicU64::new(0),
            buffers_peak_bytes: AtomicU64::new(0),
            buffer_cpu_shadow_bytes: AtomicU64::new(0),
            buffer_cpu_shadow_peak_bytes: AtomicU64::new(0),
            textures_created: AtomicU64::new(0),
            textures_destroyed: AtomicU64::new(0),
            textures_live_bytes: AtomicU64::new(0),
            textures_peak_bytes: AtomicU64::new(0),
            texture_cpu_shadow_bytes: AtomicU64::new(0),
            texture_cpu_shadow_peak_bytes: AtomicU64::new(0),
            reserved_created: AtomicU64::new(0),
            reserved_destroyed: AtomicU64::new(0),
        }
    }

    /// Capture a plain-data snapshot of all resource memory profile counters.
    #[must_use]
    pub fn snapshot(&self) -> ResourceMemoryProfileSnapshot {
        ResourceMemoryProfileSnapshot {
            buffers_created: self.buffers_created.load(Ordering::Relaxed),
            buffers_destroyed: self.buffers_destroyed.load(Ordering::Relaxed),
            buffers_live_bytes: self.buffers_live_bytes.load(Ordering::Relaxed),
            buffers_peak_bytes: self.buffers_peak_bytes.load(Ordering::Relaxed),
            buffer_cpu_shadow_bytes: self.buffer_cpu_shadow_bytes.load(Ordering::Relaxed),
            buffer_cpu_shadow_peak_bytes: self.buffer_cpu_shadow_peak_bytes.load(Ordering::Relaxed),
            textures_created: self.textures_created.load(Ordering::Relaxed),
            textures_destroyed: self.textures_destroyed.load(Ordering::Relaxed),
            textures_live_bytes: self.textures_live_bytes.load(Ordering::Relaxed),
            textures_peak_bytes: self.textures_peak_bytes.load(Ordering::Relaxed),
            texture_cpu_shadow_bytes: self.texture_cpu_shadow_bytes.load(Ordering::Relaxed),
            texture_cpu_shadow_peak_bytes: self
                .texture_cpu_shadow_peak_bytes
                .load(Ordering::Relaxed),
            reserved_created: self.reserved_created.load(Ordering::Relaxed),
            reserved_destroyed: self.reserved_destroyed.load(Ordering::Relaxed),
        }
    }

    /// Reset all resource memory profile counters to zero.
    pub fn reset(&self) {
        self.buffers_created.store(0, Ordering::Relaxed);
        self.buffers_destroyed.store(0, Ordering::Relaxed);
        self.buffers_live_bytes.store(0, Ordering::Relaxed);
        self.buffers_peak_bytes.store(0, Ordering::Relaxed);
        self.buffer_cpu_shadow_bytes.store(0, Ordering::Relaxed);
        self.buffer_cpu_shadow_peak_bytes
            .store(0, Ordering::Relaxed);
        self.textures_created.store(0, Ordering::Relaxed);
        self.textures_destroyed.store(0, Ordering::Relaxed);
        self.textures_live_bytes.store(0, Ordering::Relaxed);
        self.textures_peak_bytes.store(0, Ordering::Relaxed);
        self.texture_cpu_shadow_bytes.store(0, Ordering::Relaxed);
        self.texture_cpu_shadow_peak_bytes
            .store(0, Ordering::Relaxed);
        self.reserved_created.store(0, Ordering::Relaxed);
        self.reserved_destroyed.store(0, Ordering::Relaxed);
    }

    /// Record creation of one guest buffer resource (`bytes == 0` for aliased subrange views).
    pub fn record_buffer_created(&self, bytes: u64, reserved: bool) {
        self.buffers_created.fetch_add(1, Ordering::Relaxed);
        if reserved {
            self.reserved_created.fetch_add(1, Ordering::Relaxed);
        }
        add_live_and_peak(&self.buffers_live_bytes, &self.buffers_peak_bytes, bytes);
    }

    /// Record destruction of one guest buffer resource using saturating byte subtraction.
    pub fn record_buffer_destroyed(&self, bytes: u64, reserved: bool) {
        self.buffers_destroyed.fetch_add(1, Ordering::Relaxed);
        if reserved {
            self.reserved_destroyed.fetch_add(1, Ordering::Relaxed);
        }
        sub_live_saturating(&self.buffers_live_bytes, bytes);
    }

    /// Record creation of one guest texture resource.
    pub fn record_texture_created(&self, bytes: u64, reserved: bool) {
        self.textures_created.fetch_add(1, Ordering::Relaxed);
        if reserved {
            self.reserved_created.fetch_add(1, Ordering::Relaxed);
        }
        add_live_and_peak(&self.textures_live_bytes, &self.textures_peak_bytes, bytes);
    }

    /// Record destruction of one guest texture resource using saturating byte subtraction.
    pub fn record_texture_destroyed(&self, bytes: u64, reserved: bool) {
        self.textures_destroyed.fetch_add(1, Ordering::Relaxed);
        if reserved {
            self.reserved_destroyed.fetch_add(1, Ordering::Relaxed);
        }
        sub_live_saturating(&self.textures_live_bytes, bytes);
    }

    /// Record allocation of `bytes` of host-side CPU shadow/snapshot backing for a buffer.
    pub fn record_buffer_cpu_shadow_alloc(&self, bytes: u64) {
        add_live_and_peak(
            &self.buffer_cpu_shadow_bytes,
            &self.buffer_cpu_shadow_peak_bytes,
            bytes,
        );
    }

    /// Record release of `bytes` of host-side CPU shadow/snapshot backing for a buffer.
    pub fn record_buffer_cpu_shadow_free(&self, bytes: u64) {
        sub_live_saturating(&self.buffer_cpu_shadow_bytes, bytes);
    }

    /// Record allocation of `bytes` of host-side CPU shadow/snapshot backing for a texture.
    pub fn record_texture_cpu_shadow_alloc(&self, bytes: u64) {
        add_live_and_peak(
            &self.texture_cpu_shadow_bytes,
            &self.texture_cpu_shadow_peak_bytes,
            bytes,
        );
    }

    /// Record release of `bytes` of host-side CPU shadow/snapshot backing for a texture.
    pub fn record_texture_cpu_shadow_free(&self, bytes: u64) {
        sub_live_saturating(&self.texture_cpu_shadow_bytes, bytes);
    }
}

static RESOURCE_MEMORY_PROFILE: ResourceMemoryProfile = ResourceMemoryProfile::new();

/// Access the process-global [`ResourceMemoryProfile`] counters.
#[must_use]
pub fn resource_memory_profile() -> &'static ResourceMemoryProfile {
    &RESOURCE_MEMORY_PROFILE
}

/// Snapshot the process-global [`ResourceMemoryProfile`] counters.
#[must_use]
pub fn resource_memory_profile_snapshot() -> ResourceMemoryProfileSnapshot {
    RESOURCE_MEMORY_PROFILE.snapshot()
}

/// Reset the process-global [`ResourceMemoryProfile`] counters to zero.
pub fn reset_resource_memory_profile() {
    RESOURCE_MEMORY_PROFILE.reset();
}

/// Format a concise, pointer-free, privacy-safe summary of guest resource lifecycle churn,
/// live/peak byte estimates, and CPU shadow duplication.
#[must_use]
pub fn format_resource_memory_profile_summary(snap: &ResourceMemoryProfileSnapshot) -> String {
    format!(
        "buffers(created={}, destroyed={}, live={}, live_bytes={}, peak_bytes={}, cpu_shadow_bytes={}, cpu_shadow_peak_bytes={}) textures(created={}, destroyed={}, live={}, live_bytes={}, peak_bytes={}, cpu_shadow_bytes={}, cpu_shadow_peak_bytes={}) reserved(created={}, destroyed={}, live={})",
        snap.buffers_created,
        snap.buffers_destroyed,
        snap.live_buffers(),
        snap.buffers_live_bytes,
        snap.buffers_peak_bytes,
        snap.buffer_cpu_shadow_bytes,
        snap.buffer_cpu_shadow_peak_bytes,
        snap.textures_created,
        snap.textures_destroyed,
        snap.live_textures(),
        snap.textures_live_bytes,
        snap.textures_peak_bytes,
        snap.texture_cpu_shadow_bytes,
        snap.texture_cpu_shadow_peak_bytes,
        snap.reserved_created,
        snap.reserved_destroyed,
        snap.live_reserved(),
    )
}

/// Number of latency histogram buckets in [`UploadFlushStats`] and [`UploadFlushSnapshot`].
pub const UPLOAD_FLUSH_LATENCY_BUCKET_COUNT: usize = 6;

/// Human-readable interval labels matching [`UploadFlushStats::latency_buckets`] indices `0..6`.
pub const UPLOAD_FLUSH_LATENCY_BUCKET_LABELS: [&str; UPLOAD_FLUSH_LATENCY_BUCKET_COUNT] = [
    "<100us",
    "100us..1ms",
    "1ms..10ms",
    "10ms..100ms",
    "100ms..500ms",
    ">=500ms",
];

/// Map a flush wall-clock duration in microseconds to its latency histogram bucket index (`0..6`).
///
/// - `0`: `< 100 us`
/// - `1`: `100 us .. 1_000 us`
/// - `2`: `1 ms .. 10 ms`
/// - `3`: `10 ms .. 100 ms`
/// - `4`: `100 ms .. 500 ms`
/// - `5`: `>= 500 ms`
#[must_use]
pub const fn upload_flush_latency_bucket(elapsed_us: u64) -> usize {
    match elapsed_us {
        0..100 => 0,
        100..1_000 => 1,
        1_000..10_000 => 2,
        10_000..100_000 => 3,
        100_000..500_000 => 4,
        _ => 5,
    }
}

/// Process-global always-on relaxed-atomic telemetry for mapped `Upload` buffer flushes.
#[derive(Debug, Default)]
pub struct UploadFlushStats {
    /// Total upload flush calls (`submit_flush_calls + unmap_flush_calls`).
    pub upload_flush_calls: AtomicU64,
    /// Upload flush batch calls triggered by `ExecuteCommandLists`.
    pub submit_flush_calls: AtomicU64,
    /// Upload flush calls triggered by `ID3D12Resource::Unmap`.
    pub unmap_flush_calls: AtomicU64,
    /// Total individual buffer host writes performed.
    pub upload_flush_buffers: AtomicU64,
    /// Total bytes written to host upload buffers (`shadow_bytes + guest_va_sync_bytes`).
    pub upload_flush_bytes: AtomicU64,
    /// Bytes flushed from shadow-buffered `Upload` resources.
    pub shadow_bytes: AtomicU64,
    /// Bytes flushed from `GuestVaSync` UMA upload resources.
    pub guest_va_sync_bytes: AtomicU64,
    /// Cumulative wall microseconds spent flushing upload buffers
    /// (`submit_flush_us + unmap_flush_us`).
    pub upload_flush_us: AtomicU64,
    /// Cumulative wall microseconds spent in `ExecuteCommandLists` submit-batch upload flushes.
    pub submit_flush_us: AtomicU64,
    /// Cumulative wall microseconds spent in `ID3D12Resource::Unmap` upload flushes.
    pub unmap_flush_us: AtomicU64,
    /// Peak bytes flushed in a single `ExecuteCommandLists` submission.
    pub max_submission_flush_bytes: AtomicU64,
    /// Peak buffers flushed in a single `ExecuteCommandLists` submission.
    pub max_submission_flush_buffers: AtomicU64,
    /// Peak wall microseconds spent flushing in a single `ExecuteCommandLists` submission.
    pub max_submission_flush_us: AtomicU64,
    /// Upload buffers skipped because zero dirty bytes were pending.
    pub upload_flush_skipped_clean: AtomicU64,
    /// Flush call counts bucketed by [`upload_flush_latency_bucket`].
    pub latency_buckets: [AtomicU64; UPLOAD_FLUSH_LATENCY_BUCKET_COUNT],
    /// Longest single flush duration observed (microseconds); CAS gate for the companion
    /// `worst_flush_*` / `worst_single_buffer_bytes` fields.
    ///
    /// Under simultaneous writers reaching new records at the same instant, companion fields are
    /// stored with relaxed atomics after winning the CAS on `worst_flush_us`, so a concurrent
    /// snapshot may briefly observe approximate companion values.
    pub worst_flush_us: AtomicU64,
    /// Total bytes flushed during the worst-duration flush event.
    pub worst_flush_bytes: AtomicU64,
    /// Number of buffers flushed during the worst-duration flush event.
    pub worst_flush_buffers: AtomicU64,
    /// Largest single buffer flushed during the worst-duration flush event.
    pub worst_single_buffer_bytes: AtomicU64,
    /// Cumulative wall microseconds spent on clean-only upload-flush scans.
    pub clean_scan_us: AtomicU64,
    /// Cumulative wall microseconds spent preparing/detiling dirty Xbox UMA textures (measured
    /// once around the prepare phase, never summed across parallel workers).
    pub texture_prepare_us: AtomicU64,
    /// Cumulative wall microseconds spent mapping staging buffers and submitting texture upload
    /// batches.
    pub texture_staging_submit_us: AtomicU64,
    /// Cumulative wall microseconds spent synchronizing shadow and `GuestVaSync` upload buffers.
    pub buffer_sync_us: AtomicU64,
}

/// Plain-data snapshot of [`UploadFlushStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadFlushSnapshot {
    pub upload_flush_calls: u64,
    pub submit_flush_calls: u64,
    pub unmap_flush_calls: u64,
    pub upload_flush_buffers: u64,
    pub upload_flush_bytes: u64,
    pub shadow_bytes: u64,
    pub guest_va_sync_bytes: u64,
    pub upload_flush_us: u64,
    pub submit_flush_us: u64,
    pub unmap_flush_us: u64,
    pub max_submission_flush_bytes: u64,
    pub max_submission_flush_buffers: u64,
    pub max_submission_flush_us: u64,
    pub upload_flush_skipped_clean: u64,
    pub latency_buckets: [u64; UPLOAD_FLUSH_LATENCY_BUCKET_COUNT],
    pub worst_flush_us: u64,
    pub worst_flush_bytes: u64,
    pub worst_flush_buffers: u64,
    pub worst_single_buffer_bytes: u64,
    pub clean_scan_us: u64,
    pub texture_prepare_us: u64,
    pub texture_staging_submit_us: u64,
    pub buffer_sync_us: u64,
}

impl UploadFlushSnapshot {
    /// Component-wise delta against `baseline`.
    ///
    /// Cumulative counters and latency histogram buckets use saturating subtraction. Independent
    /// peak (`max_submission_*`) fields report the observed peak when it strictly exceeded
    /// `baseline`, or `0` otherwise. The correlated worst-offender tuple (`worst_flush_us`,
    /// `worst_flush_bytes`, `worst_flush_buffers`, `worst_single_buffer_bytes`) is preserved
    /// intact whenever `self.worst_flush_us > baseline.worst_flush_us`, or zeroed together
    /// otherwise.
    #[must_use]
    pub const fn saturating_sub(self, baseline: Self) -> Self {
        let new_worst = self.worst_flush_us > baseline.worst_flush_us;
        Self {
            upload_flush_calls: self
                .upload_flush_calls
                .saturating_sub(baseline.upload_flush_calls),
            submit_flush_calls: self
                .submit_flush_calls
                .saturating_sub(baseline.submit_flush_calls),
            unmap_flush_calls: self
                .unmap_flush_calls
                .saturating_sub(baseline.unmap_flush_calls),
            upload_flush_buffers: self
                .upload_flush_buffers
                .saturating_sub(baseline.upload_flush_buffers),
            upload_flush_bytes: self
                .upload_flush_bytes
                .saturating_sub(baseline.upload_flush_bytes),
            shadow_bytes: self.shadow_bytes.saturating_sub(baseline.shadow_bytes),
            guest_va_sync_bytes: self
                .guest_va_sync_bytes
                .saturating_sub(baseline.guest_va_sync_bytes),
            upload_flush_us: self
                .upload_flush_us
                .saturating_sub(baseline.upload_flush_us),
            submit_flush_us: self
                .submit_flush_us
                .saturating_sub(baseline.submit_flush_us),
            unmap_flush_us: self.unmap_flush_us.saturating_sub(baseline.unmap_flush_us),
            max_submission_flush_bytes: if self.max_submission_flush_bytes
                > baseline.max_submission_flush_bytes
            {
                self.max_submission_flush_bytes
            } else {
                0
            },
            max_submission_flush_buffers: if self.max_submission_flush_buffers
                > baseline.max_submission_flush_buffers
            {
                self.max_submission_flush_buffers
            } else {
                0
            },
            max_submission_flush_us: if self.max_submission_flush_us
                > baseline.max_submission_flush_us
            {
                self.max_submission_flush_us
            } else {
                0
            },
            upload_flush_skipped_clean: self
                .upload_flush_skipped_clean
                .saturating_sub(baseline.upload_flush_skipped_clean),
            latency_buckets: [
                self.latency_buckets[0].saturating_sub(baseline.latency_buckets[0]),
                self.latency_buckets[1].saturating_sub(baseline.latency_buckets[1]),
                self.latency_buckets[2].saturating_sub(baseline.latency_buckets[2]),
                self.latency_buckets[3].saturating_sub(baseline.latency_buckets[3]),
                self.latency_buckets[4].saturating_sub(baseline.latency_buckets[4]),
                self.latency_buckets[5].saturating_sub(baseline.latency_buckets[5]),
            ],
            worst_flush_us: if new_worst { self.worst_flush_us } else { 0 },
            worst_flush_bytes: if new_worst { self.worst_flush_bytes } else { 0 },
            worst_flush_buffers: if new_worst {
                self.worst_flush_buffers
            } else {
                0
            },
            worst_single_buffer_bytes: if new_worst {
                self.worst_single_buffer_bytes
            } else {
                0
            },
            clean_scan_us: self.clean_scan_us.saturating_sub(baseline.clean_scan_us),
            texture_prepare_us: self
                .texture_prepare_us
                .saturating_sub(baseline.texture_prepare_us),
            texture_staging_submit_us: self
                .texture_staging_submit_us
                .saturating_sub(baseline.texture_staging_submit_us),
            buffer_sync_us: self.buffer_sync_us.saturating_sub(baseline.buffer_sync_us),
        }
    }
}

impl UploadFlushStats {
    /// Construct a zero-initialized upload flush counter set.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            upload_flush_calls: AtomicU64::new(0),
            submit_flush_calls: AtomicU64::new(0),
            unmap_flush_calls: AtomicU64::new(0),
            upload_flush_buffers: AtomicU64::new(0),
            upload_flush_bytes: AtomicU64::new(0),
            shadow_bytes: AtomicU64::new(0),
            guest_va_sync_bytes: AtomicU64::new(0),
            upload_flush_us: AtomicU64::new(0),
            submit_flush_us: AtomicU64::new(0),
            unmap_flush_us: AtomicU64::new(0),
            max_submission_flush_bytes: AtomicU64::new(0),
            max_submission_flush_buffers: AtomicU64::new(0),
            max_submission_flush_us: AtomicU64::new(0),
            upload_flush_skipped_clean: AtomicU64::new(0),
            latency_buckets: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            worst_flush_us: AtomicU64::new(0),
            worst_flush_bytes: AtomicU64::new(0),
            worst_flush_buffers: AtomicU64::new(0),
            worst_single_buffer_bytes: AtomicU64::new(0),
            clean_scan_us: AtomicU64::new(0),
            texture_prepare_us: AtomicU64::new(0),
            texture_staging_submit_us: AtomicU64::new(0),
            buffer_sync_us: AtomicU64::new(0),
        }
    }

    /// Capture a plain-data snapshot of all upload flush counters.
    #[must_use]
    pub fn snapshot(&self) -> UploadFlushSnapshot {
        UploadFlushSnapshot {
            upload_flush_calls: self.upload_flush_calls.load(Ordering::Relaxed),
            submit_flush_calls: self.submit_flush_calls.load(Ordering::Relaxed),
            unmap_flush_calls: self.unmap_flush_calls.load(Ordering::Relaxed),
            upload_flush_buffers: self.upload_flush_buffers.load(Ordering::Relaxed),
            upload_flush_bytes: self.upload_flush_bytes.load(Ordering::Relaxed),
            shadow_bytes: self.shadow_bytes.load(Ordering::Relaxed),
            guest_va_sync_bytes: self.guest_va_sync_bytes.load(Ordering::Relaxed),
            upload_flush_us: self.upload_flush_us.load(Ordering::Relaxed),
            submit_flush_us: self.submit_flush_us.load(Ordering::Relaxed),
            unmap_flush_us: self.unmap_flush_us.load(Ordering::Relaxed),
            max_submission_flush_bytes: self.max_submission_flush_bytes.load(Ordering::Relaxed),
            max_submission_flush_buffers: self.max_submission_flush_buffers.load(Ordering::Relaxed),
            max_submission_flush_us: self.max_submission_flush_us.load(Ordering::Relaxed),
            upload_flush_skipped_clean: self.upload_flush_skipped_clean.load(Ordering::Relaxed),
            latency_buckets: [
                self.latency_buckets[0].load(Ordering::Relaxed),
                self.latency_buckets[1].load(Ordering::Relaxed),
                self.latency_buckets[2].load(Ordering::Relaxed),
                self.latency_buckets[3].load(Ordering::Relaxed),
                self.latency_buckets[4].load(Ordering::Relaxed),
                self.latency_buckets[5].load(Ordering::Relaxed),
            ],
            worst_flush_us: self.worst_flush_us.load(Ordering::Relaxed),
            worst_flush_bytes: self.worst_flush_bytes.load(Ordering::Relaxed),
            worst_flush_buffers: self.worst_flush_buffers.load(Ordering::Relaxed),
            worst_single_buffer_bytes: self.worst_single_buffer_bytes.load(Ordering::Relaxed),
            clean_scan_us: self.clean_scan_us.load(Ordering::Relaxed),
            texture_prepare_us: self.texture_prepare_us.load(Ordering::Relaxed),
            texture_staging_submit_us: self.texture_staging_submit_us.load(Ordering::Relaxed),
            buffer_sync_us: self.buffer_sync_us.load(Ordering::Relaxed),
        }
    }

    /// Reset all upload flush counters to zero.
    pub fn reset(&self) {
        self.upload_flush_calls.store(0, Ordering::Relaxed);
        self.submit_flush_calls.store(0, Ordering::Relaxed);
        self.unmap_flush_calls.store(0, Ordering::Relaxed);
        self.upload_flush_buffers.store(0, Ordering::Relaxed);
        self.upload_flush_bytes.store(0, Ordering::Relaxed);
        self.shadow_bytes.store(0, Ordering::Relaxed);
        self.guest_va_sync_bytes.store(0, Ordering::Relaxed);
        self.upload_flush_us.store(0, Ordering::Relaxed);
        self.submit_flush_us.store(0, Ordering::Relaxed);
        self.unmap_flush_us.store(0, Ordering::Relaxed);
        self.max_submission_flush_bytes.store(0, Ordering::Relaxed);
        self.max_submission_flush_buffers
            .store(0, Ordering::Relaxed);
        self.max_submission_flush_us.store(0, Ordering::Relaxed);
        self.upload_flush_skipped_clean.store(0, Ordering::Relaxed);
        for bucket in &self.latency_buckets {
            bucket.store(0, Ordering::Relaxed);
        }
        self.worst_flush_us.store(0, Ordering::Relaxed);
        self.worst_flush_bytes.store(0, Ordering::Relaxed);
        self.worst_flush_buffers.store(0, Ordering::Relaxed);
        self.worst_single_buffer_bytes.store(0, Ordering::Relaxed);
        self.clean_scan_us.store(0, Ordering::Relaxed);
        self.texture_prepare_us.store(0, Ordering::Relaxed);
        self.texture_staging_submit_us.store(0, Ordering::Relaxed);
        self.buffer_sync_us.store(0, Ordering::Relaxed);
    }

    fn update_worst_offender(
        &self,
        elapsed_us: u64,
        total_bytes: u64,
        buffers: u64,
        largest_single_buffer_bytes: u64,
    ) {
        let mut current = self.worst_flush_us.load(Ordering::Relaxed);
        loop {
            if elapsed_us <= current {
                return;
            }
            match self.worst_flush_us.compare_exchange_weak(
                current,
                elapsed_us,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.worst_flush_bytes.store(total_bytes, Ordering::Relaxed);
                    self.worst_flush_buffers.store(buffers, Ordering::Relaxed);
                    self.worst_single_buffer_bytes
                        .store(largest_single_buffer_bytes, Ordering::Relaxed);
                    return;
                }
                Err(observed) => current = observed,
            }
        }
    }

    /// Record one `ExecuteCommandLists` upload flush batch.
    pub fn record_submit_batch(
        &self,
        buffers: u64,
        shadow_bytes: u64,
        guest_va_sync_bytes: u64,
        elapsed_us: u64,
        skipped_clean: u64,
        largest_single_buffer_bytes: u64,
    ) {
        let total_bytes = shadow_bytes.saturating_add(guest_va_sync_bytes);
        self.upload_flush_calls.fetch_add(1, Ordering::Relaxed);
        self.submit_flush_calls.fetch_add(1, Ordering::Relaxed);
        self.upload_flush_buffers
            .fetch_add(buffers, Ordering::Relaxed);
        self.upload_flush_bytes
            .fetch_add(total_bytes, Ordering::Relaxed);
        self.shadow_bytes.fetch_add(shadow_bytes, Ordering::Relaxed);
        self.guest_va_sync_bytes
            .fetch_add(guest_va_sync_bytes, Ordering::Relaxed);
        self.upload_flush_us
            .fetch_add(elapsed_us, Ordering::Relaxed);
        self.submit_flush_us
            .fetch_add(elapsed_us, Ordering::Relaxed);
        self.max_submission_flush_bytes
            .fetch_max(total_bytes, Ordering::Relaxed);
        self.max_submission_flush_buffers
            .fetch_max(buffers, Ordering::Relaxed);
        self.max_submission_flush_us
            .fetch_max(elapsed_us, Ordering::Relaxed);
        if skipped_clean > 0 {
            self.upload_flush_skipped_clean
                .fetch_add(skipped_clean, Ordering::Relaxed);
        }
        self.latency_buckets[upload_flush_latency_bucket(elapsed_us)]
            .fetch_add(1, Ordering::Relaxed);
        self.update_worst_offender(
            elapsed_us,
            total_bytes,
            buffers,
            largest_single_buffer_bytes,
        );
    }

    /// Record one `ID3D12Resource::Unmap` upload flush operation.
    pub fn record_unmap_flush(
        &self,
        buffers: u64,
        shadow_bytes: u64,
        guest_va_sync_bytes: u64,
        elapsed_us: u64,
        skipped_clean: u64,
        largest_single_buffer_bytes: u64,
    ) {
        let total_bytes = shadow_bytes.saturating_add(guest_va_sync_bytes);
        self.upload_flush_calls.fetch_add(1, Ordering::Relaxed);
        self.unmap_flush_calls.fetch_add(1, Ordering::Relaxed);
        self.upload_flush_buffers
            .fetch_add(buffers, Ordering::Relaxed);
        self.upload_flush_bytes
            .fetch_add(total_bytes, Ordering::Relaxed);
        self.shadow_bytes.fetch_add(shadow_bytes, Ordering::Relaxed);
        self.guest_va_sync_bytes
            .fetch_add(guest_va_sync_bytes, Ordering::Relaxed);
        self.upload_flush_us
            .fetch_add(elapsed_us, Ordering::Relaxed);
        self.unmap_flush_us.fetch_add(elapsed_us, Ordering::Relaxed);
        if skipped_clean > 0 {
            self.upload_flush_skipped_clean
                .fetch_add(skipped_clean, Ordering::Relaxed);
        }
        self.latency_buckets[upload_flush_latency_bucket(elapsed_us)]
            .fetch_add(1, Ordering::Relaxed);
        self.update_worst_offender(
            elapsed_us,
            total_bytes,
            buffers,
            largest_single_buffer_bytes,
        );
    }

    /// Accumulate wall-clock sub-phase durations (microseconds) for an upload-flush operation.
    pub fn record_subphase_us(
        &self,
        clean_scan_us: u64,
        texture_prepare_us: u64,
        texture_staging_submit_us: u64,
        buffer_sync_us: u64,
    ) {
        if clean_scan_us > 0 {
            self.clean_scan_us
                .fetch_add(clean_scan_us, Ordering::Relaxed);
        }
        if texture_prepare_us > 0 {
            self.texture_prepare_us
                .fetch_add(texture_prepare_us, Ordering::Relaxed);
        }
        if texture_staging_submit_us > 0 {
            self.texture_staging_submit_us
                .fetch_add(texture_staging_submit_us, Ordering::Relaxed);
        }
        if buffer_sync_us > 0 {
            self.buffer_sync_us
                .fetch_add(buffer_sync_us, Ordering::Relaxed);
        }
    }
}

static UPLOAD_FLUSH_STATS: UploadFlushStats = UploadFlushStats::new();

/// Access the process-global [`UploadFlushStats`] counters.
#[must_use]
pub fn upload_flush_stats() -> &'static UploadFlushStats {
    &UPLOAD_FLUSH_STATS
}

/// Snapshot the process-global [`UploadFlushStats`] counters.
#[must_use]
pub fn snapshot_upload_flush_stats() -> UploadFlushSnapshot {
    UPLOAD_FLUSH_STATS.snapshot()
}

/// Reset the process-global [`UploadFlushStats`] counters to zero.
pub fn reset_upload_flush_stats() {
    UPLOAD_FLUSH_STATS.reset();
}

/// Format a concise, pointer-free, privacy-safe summary of upload-flush split totals, latency
/// histogram buckets, and correlated worst-offender batch metrics.
#[must_use]
pub fn format_upload_flush_summary(snap: &UploadFlushSnapshot) -> String {
    format!(
        "calls(total={}, submit={}, unmap={}) us(total={}, submit={}, unmap={}) phases_us(clean_scan={}, tex_prepare={}, tex_submit={}, buffer_sync={}) buffers={} bytes(total={}, shadow={}, guest_va_sync={}) skipped_clean={} buckets(<100us={}, 100us..1ms={}, 1ms..10ms={}, 10ms..100ms={}, 100ms..500ms={}, >=500ms={}) worst(us={}, bytes={}, buffers={}, largest_buf_bytes={})",
        snap.upload_flush_calls,
        snap.submit_flush_calls,
        snap.unmap_flush_calls,
        snap.upload_flush_us,
        snap.submit_flush_us,
        snap.unmap_flush_us,
        snap.clean_scan_us,
        snap.texture_prepare_us,
        snap.texture_staging_submit_us,
        snap.buffer_sync_us,
        snap.upload_flush_buffers,
        snap.upload_flush_bytes,
        snap.shadow_bytes,
        snap.guest_va_sync_bytes,
        snap.upload_flush_skipped_clean,
        snap.latency_buckets[0],
        snap.latency_buckets[1],
        snap.latency_buckets[2],
        snap.latency_buckets[3],
        snap.latency_buckets[4],
        snap.latency_buckets[5],
        snap.worst_flush_us,
        snap.worst_flush_bytes,
        snap.worst_flush_buffers,
        snap.worst_single_buffer_bytes,
    )
}

/// Format a pointer-free, privacy-safe upload flush diagnostic line.
#[must_use]
pub fn format_upload_flush_trace(
    kind: &str,
    buffers: u64,
    bytes: u64,
    shadow_bytes: u64,
    guest_va_sync_bytes: u64,
    skipped_clean: u64,
    elapsed_us: u64,
) -> String {
    format!(
        "[nyxia-d3d12] upload_flush(kind={kind}, buffers={buffers}, bytes={bytes}, shadow_bytes={shadow_bytes}, guest_va_sync_bytes={guest_va_sync_bytes}, skipped_clean={skipped_clean}, us={elapsed_us})"
    )
}

/// Emit one capped, pointer-free upload flush diagnostic line when `NYXIA_TRACE_D3D12` is set.
pub fn trace_upload_flush(
    kind: &str,
    buffers: u64,
    bytes: u64,
    shadow_bytes: u64,
    guest_va_sync_bytes: u64,
    skipped_clean: u64,
    elapsed_us: u64,
) {
    if !d3d12_trace_enabled() {
        return;
    }
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    if EMITTED.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    eprintln!(
        "{}",
        format_upload_flush_trace(
            kind,
            buffers,
            bytes,
            shadow_bytes,
            guest_va_sync_bytes,
            skipped_clean,
            elapsed_us,
        )
    );
}

/// Duration threshold in microseconds (`50 ms`) above which a submit upload flush emits a
/// dedicated slow-flush diagnostic line under [`SLOW_UPLOAD_FLUSH_TRACE_CAP`].
pub const SLOW_UPLOAD_FLUSH_THRESHOLD_US: u64 = 50_000;

/// Maximum number of slow upload-flush diagnostic lines emitted per process, independent of the
/// routine 64-line [`trace_upload_flush`] cap.
pub const SLOW_UPLOAD_FLUSH_TRACE_CAP: u32 = 8;

/// Format a pointer-free, privacy-safe slow upload-flush diagnostic line.
#[must_use]
pub fn format_slow_upload_flush_trace(
    buffers: u64,
    bytes: u64,
    largest_buf_bytes: u64,
    elapsed_us: u64,
) -> String {
    format!(
        "[nyxia-d3d12] upload_flush_slow(buffers={buffers}, bytes={bytes}, largest_buf_bytes={largest_buf_bytes}, elapsed_us={elapsed_us})"
    )
}

/// Emit one bounded slow upload-flush diagnostic line via `emit` when
/// `elapsed_us >= SLOW_UPLOAD_FLUSH_THRESHOLD_US` and `budget` has slots remaining below `cap`.
///
/// Returns `true` when a line was emitted.
pub(crate) fn emit_slow_upload_flush_with(
    budget: &AtomicU32,
    cap: u32,
    buffers: u64,
    bytes: u64,
    largest_buf_bytes: u64,
    elapsed_us: u64,
    mut emit: impl FnMut(String),
) -> bool {
    if elapsed_us < SLOW_UPLOAD_FLUSH_THRESHOLD_US {
        return false;
    }
    if !take_saturating_trace_budget(budget, cap) {
        return false;
    }
    emit(format_slow_upload_flush_trace(
        buffers,
        bytes,
        largest_buf_bytes,
        elapsed_us,
    ));
    true
}

/// Emit one capped, pointer-free slow upload-flush diagnostic line when `NYXIA_TRACE_D3D12` is
/// set and a submit flush exceeds `50 ms` (`elapsed_us >= SLOW_UPLOAD_FLUSH_THRESHOLD_US`).
///
/// Uses its own [`SLOW_UPLOAD_FLUSH_TRACE_CAP`]-line saturating atomic budget independent of the
/// routine 64-line [`trace_upload_flush`] cap so slow flushes remain visible after startup traffic.
pub fn trace_slow_upload_flush(buffers: u64, bytes: u64, largest_buf_bytes: u64, elapsed_us: u64) {
    if elapsed_us < SLOW_UPLOAD_FLUSH_THRESHOLD_US || !d3d12_trace_enabled() {
        return;
    }
    static SLOW_EMITTED: AtomicU32 = AtomicU32::new(0);
    let _ = emit_slow_upload_flush_with(
        &SLOW_EMITTED,
        SLOW_UPLOAD_FLUSH_TRACE_CAP,
        buffers,
        bytes,
        largest_buf_bytes,
        elapsed_us,
        |line| eprintln!("{line}"),
    );
}
