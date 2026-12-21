//! Always-on GPU execution milestone counters and upload-flush statistics.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use super::d3d12_trace_enabled;

/// Thread-safe atomic counters for the 15 GPU execution milestones.
///
/// Always active (independent of `NYXIA_TRACE_D3D12`) so `--probe-summary-json` reports accurate
/// counts without requiring trace stderr output.
#[derive(Debug, Default)]
pub struct GpuExecutionMilestones {
    pub successful_compute_psos: AtomicU64,
    pub successful_graphics_psos: AtomicU64,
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
}

/// Plain-data snapshot of [`GpuExecutionMilestones`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuExecutionMilestonesSnapshot {
    pub successful_compute_psos: u64,
    pub successful_graphics_psos: u64,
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
        }
    }

    /// Capture a plain-data snapshot of all 15 counters.
    #[must_use]
    pub fn snapshot(&self) -> GpuExecutionMilestonesSnapshot {
        GpuExecutionMilestonesSnapshot {
            successful_compute_psos: self.successful_compute_psos.load(Ordering::Acquire),
            successful_graphics_psos: self.successful_graphics_psos.load(Ordering::Acquire),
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
        }
    }

    /// Reset all 15 counters to zero.
    pub fn reset(&self) {
        self.successful_compute_psos.store(0, Ordering::Release);
        self.successful_graphics_psos.store(0, Ordering::Release);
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
    }
}

static GPU_MILESTONES: GpuExecutionMilestones = GpuExecutionMilestones::new();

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

/// Reset the process-global [`GpuExecutionMilestones`] counters to zero.
pub fn reset_gpu_execution_milestones() {
    GPU_MILESTONES.reset();
}

/// Increment `successful_compute_psos` and return the combined cumulative successful PSO count.
pub fn record_successful_compute_pso() -> u64 {
    let prev = GPU_MILESTONES
        .successful_compute_psos
        .fetch_add(1, Ordering::AcqRel);
    let gfx = GPU_MILESTONES
        .successful_graphics_psos
        .load(Ordering::Acquire);
    prev.saturating_add(1).saturating_add(gfx)
}

/// Increment `successful_graphics_psos` and return the combined cumulative successful PSO count.
pub fn record_successful_graphics_pso() -> u64 {
    let prev = GPU_MILESTONES
        .successful_graphics_psos
        .fetch_add(1, Ordering::AcqRel);
    let comp = GPU_MILESTONES
        .successful_compute_psos
        .load(Ordering::Acquire);
    prev.saturating_add(1).saturating_add(comp)
}

/// Increment `compute_dispatches`.
pub fn record_compute_dispatch() {
    GPU_MILESTONES
        .compute_dispatches
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `compute_dispatches` and return the 1-based ordinal for this accepted dispatch.
pub(crate) fn record_compute_dispatch_with_ordinal() -> u64 {
    GPU_MILESTONES
        .compute_dispatches
        .fetch_add(1, Ordering::Relaxed)
        + 1
}

/// Increment `draw_calls`.
pub fn record_draw_call() {
    GPU_MILESTONES.draw_calls.fetch_add(1, Ordering::Relaxed);
}

/// Increment `draw_calls` and return the 1-based ordinal for this accepted draw.
pub(crate) fn record_draw_call_with_ordinal() -> u64 {
    GPU_MILESTONES.draw_calls.fetch_add(1, Ordering::Relaxed) + 1
}

/// Increment `command_list_submissions`.
pub fn record_command_list_submission() {
    GPU_MILESTONES
        .command_list_submissions
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `completed_gpu_submissions`.
///
/// Tracks host-accepted `ExecuteCommandLists` submissions (`HostGpu::submit` returning `Ok(())`),
/// not fence-retired GPU executions. Fence signal/wait submits and staging-readback submits are
/// deliberately excluded so `completed_gpu_submissions <= command_list_submissions` holds.
pub fn record_completed_gpu_submission() {
    GPU_MILESTONES
        .completed_gpu_submissions
        .fetch_add(1, Ordering::Relaxed);
}

/// Increment `presented_frames`.
pub fn record_presented_frame() {
    GPU_MILESTONES
        .presented_frames
        .fetch_add(1, Ordering::Relaxed);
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
    /// Cumulative wall microseconds spent flushing upload buffers.
    pub upload_flush_us: AtomicU64,
    /// Peak bytes flushed in a single `ExecuteCommandLists` submission.
    pub max_submission_flush_bytes: AtomicU64,
    /// Peak buffers flushed in a single `ExecuteCommandLists` submission.
    pub max_submission_flush_buffers: AtomicU64,
    /// Peak wall microseconds spent flushing in a single `ExecuteCommandLists` submission.
    pub max_submission_flush_us: AtomicU64,
    /// Upload buffers skipped because zero dirty bytes were pending.
    pub upload_flush_skipped_clean: AtomicU64,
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
    pub max_submission_flush_bytes: u64,
    pub max_submission_flush_buffers: u64,
    pub max_submission_flush_us: u64,
    pub upload_flush_skipped_clean: u64,
}

impl UploadFlushSnapshot {
    /// Component-wise delta against `baseline`.
    ///
    /// Cumulative counters use saturating subtraction. Peak (`max_submission_*`) fields report
    /// the observed peak when it strictly exceeded `baseline`, or `0` otherwise.
    #[must_use]
    pub const fn saturating_sub(self, baseline: Self) -> Self {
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
            max_submission_flush_bytes: AtomicU64::new(0),
            max_submission_flush_buffers: AtomicU64::new(0),
            max_submission_flush_us: AtomicU64::new(0),
            upload_flush_skipped_clean: AtomicU64::new(0),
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
            max_submission_flush_bytes: self.max_submission_flush_bytes.load(Ordering::Relaxed),
            max_submission_flush_buffers: self.max_submission_flush_buffers.load(Ordering::Relaxed),
            max_submission_flush_us: self.max_submission_flush_us.load(Ordering::Relaxed),
            upload_flush_skipped_clean: self.upload_flush_skipped_clean.load(Ordering::Relaxed),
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
        self.max_submission_flush_bytes.store(0, Ordering::Relaxed);
        self.max_submission_flush_buffers
            .store(0, Ordering::Relaxed);
        self.max_submission_flush_us.store(0, Ordering::Relaxed);
        self.upload_flush_skipped_clean.store(0, Ordering::Relaxed);
    }

    /// Record one `ExecuteCommandLists` upload flush batch.
    pub fn record_submit_batch(
        &self,
        buffers: u64,
        shadow_bytes: u64,
        guest_va_sync_bytes: u64,
        elapsed_us: u64,
        skipped_clean: u64,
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
    }

    /// Record one `ID3D12Resource::Unmap` upload flush operation.
    pub fn record_unmap_flush(
        &self,
        buffers: u64,
        shadow_bytes: u64,
        guest_va_sync_bytes: u64,
        elapsed_us: u64,
        skipped_clean: u64,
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
        if skipped_clean > 0 {
            self.upload_flush_skipped_clean
                .fetch_add(skipped_clean, Ordering::Relaxed);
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
