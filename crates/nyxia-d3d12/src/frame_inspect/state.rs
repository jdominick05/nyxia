//! Single-frame inspector phase/state machine, global lifecycle, and present-boundary hook.

use std::io::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use gantry_host_api::HostGpu;

use crate::dxgi::FrameSink;
use crate::resource::{ResourceHandle, ResourceInner};
use crate::trace::GpuExecutionMilestonesSnapshot;

use super::config::{FrameInspectConfig, parse_frame_inspect_config};
use super::finalize::finalize_capture;
use super::graph::SkipCounterDeltas;
use super::harvest::ActiveCapture;
use super::registry::insert_texture_entry;

const PHASE_OFF: u8 = 0;
const PHASE_ARMED: u8 = 1;
const PHASE_CAPTURING: u8 = 2;
const PHASE_DONE: u8 = 3;
const PHASE_UNINIT: u8 = 4;

static PHASE: AtomicU8 = AtomicU8::new(PHASE_UNINIT);
static CONFIG: OnceLock<Option<FrameInspectConfig>> = OnceLock::new();
static INSPECT_OP_LOCK: Mutex<()> = Mutex::new(());
static STATE: Mutex<InspectStateMachine> = Mutex::new(InspectStateMachine::new());
pub(super) static ACTIVE_CAPTURE: Mutex<Option<ActiveCapture>> = Mutex::new(None);

/// Pure single-frame inspector state machine (`Armed -> Capturing -> Done`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MachinePhase {
    Armed,
    Capturing { start_frame: u64 },
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MachineAction {
    None,
    Start { frame_index: u64 },
    Finish { start_frame: u64, end_frame: u64 },
}

/// Observed rendering-milestone flags sampled at a present boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct FrameMilestoneState {
    /// `true` once any 3D/compute workload (`draw_calls`, `mesh_draws_recorded`,
    /// `compute_dispatches`, or recorded `ExecuteIndirect` draw/dispatch) has been observed,
    /// matching [`FrameSink`] / `TimeToFirst3dTracker` semantics.
    pub(super) has_3d: bool,
    /// `true` once any RT activity (RT builder/traversal timestamps, admitted traversal
    /// dispatches, `diag_psb_uma_admitted`, `diag_shadow_admitted`, or
    /// `bvh_validation.subranges_checked`) has been observed.
    pub(super) has_rt: bool,
    /// `true` once any admitted `rt_bvh_traversal` dispatch has been observed
    /// (`observed_rt_bvh_traversal_dispatches() > 0 || rt_timestamps.traversal_dispatches > 0`).
    pub(super) has_rt_traversal: bool,
}

impl FrameMilestoneState {
    /// Pure milestone classifier from plain-data snapshots (used directly by both live
    /// sampling and unit tests so production and test classification cannot diverge).
    #[must_use]
    pub(super) fn from_snapshots(
        milestones: &GpuExecutionMilestonesSnapshot,
        execute_indirect: &crate::trace::ExecuteIndirectTelemetrySnapshot,
        rt_timestamps: Option<&crate::rt_control::RtTimestampsSnapshot>,
        bvh_validation: Option<&crate::rt_control::BvhValidationSnapshot>,
        observed_rt_bvh_traversal_dispatches: u64,
    ) -> Self {
        let has_3d = milestones.draw_calls > 0
            || milestones.mesh_draws_recorded > 0
            || milestones.compute_dispatches > 0
            || execute_indirect.draw.recorded > 0
            || execute_indirect.draw_indexed.recorded > 0
            || execute_indirect.dispatch.recorded > 0
            || execute_indirect.dispatch_mesh.recorded > 0;
        let has_rt_traversal = observed_rt_bvh_traversal_dispatches > 0
            || rt_timestamps.is_some_and(|rt| rt.traversal_dispatches > 0);
        let has_rt = has_rt_traversal
            || milestones.diag_psb_uma_admitted > 0
            || milestones.diag_shadow_admitted > 0
            || rt_timestamps.is_some_and(|rt| rt.builder_dispatches > 0)
            || bvh_validation.is_some_and(|bv| bv.subranges_checked > 0);
        Self {
            has_3d,
            has_rt,
            has_rt_traversal,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct InspectStateMachine {
    phase: MachinePhase,
    frames_since_3d: Option<u64>,
    frames_since_rt: Option<u64>,
    frames_since_rt_traversal: Option<u64>,
}

impl InspectStateMachine {
    pub(super) const fn new() -> Self {
        Self {
            phase: MachinePhase::Armed,
            frames_since_3d: None,
            frames_since_rt: None,
            frames_since_rt_traversal: None,
        }
    }

    pub(super) const fn needs_3d_poll(&self) -> bool {
        matches!(self.phase, MachinePhase::Armed) && self.frames_since_3d.is_none()
    }

    pub(super) const fn needs_rt_poll(&self) -> bool {
        matches!(self.phase, MachinePhase::Armed) && self.frames_since_rt.is_none()
    }

    pub(super) const fn needs_rt_traversal_poll(&self) -> bool {
        matches!(self.phase, MachinePhase::Armed) && self.frames_since_rt_traversal.is_none()
    }

    pub(super) fn step(
        &mut self,
        frame_index: u64,
        config: &FrameInspectConfig,
        milestones: FrameMilestoneState,
        poll_trigger_file: impl FnOnce() -> bool,
    ) -> MachineAction {
        match self.phase {
            MachinePhase::Armed => {
                if let Some(count) = self.frames_since_3d.as_mut() {
                    *count = count.saturating_add(1);
                } else if milestones.has_3d {
                    self.frames_since_3d = Some(0);
                }
                if let Some(count) = self.frames_since_rt.as_mut() {
                    *count = count.saturating_add(1);
                } else if milestones.has_rt {
                    self.frames_since_rt = Some(0);
                }
                if let Some(count) = self.frames_since_rt_traversal.as_mut() {
                    *count = count.saturating_add(1);
                } else if milestones.has_rt_traversal {
                    self.frames_since_rt_traversal = Some(0);
                }

                let frame_ready = config
                    .trigger_frame
                    .is_some_and(|target| frame_index >= target);
                let after_3d_ready = config
                    .trigger_after_3d_frames
                    .is_some_and(|target| self.frames_since_3d.is_some_and(|n| n >= target));
                let after_rt_ready = config
                    .trigger_after_rt_frames
                    .is_some_and(|target| self.frames_since_rt.is_some_and(|n| n >= target));
                let after_rt_traversal_ready = config
                    .trigger_after_rt_traversal_frames
                    .is_some_and(|target| {
                        self.frames_since_rt_traversal.is_some_and(|n| n >= target)
                    });
                let non_file_ready =
                    frame_ready || after_3d_ready || after_rt_ready || after_rt_traversal_ready;
                let file_ready =
                    !non_file_ready && config.trigger_file.is_some() && poll_trigger_file();
                if non_file_ready || file_ready {
                    let start_frame = frame_index.saturating_add(1);
                    self.phase = MachinePhase::Capturing { start_frame };
                    MachineAction::Start { frame_index }
                } else {
                    MachineAction::None
                }
            }
            MachinePhase::Capturing { start_frame } => {
                self.phase = MachinePhase::Done;
                MachineAction::Finish {
                    start_frame,
                    end_frame: frame_index,
                }
            }
            MachinePhase::Done => MachineAction::None,
        }
    }
}

/// Poll a sentinel trigger file safely: require a regular non-symlink file via
/// `symlink_metadata`, and gate activation strictly on `remove_file` succeeding.
pub(crate) fn consume_trigger_file(path: &str) -> bool {
    let p = Path::new(path);
    let Ok(meta) = std::fs::symlink_metadata(p) else {
        return false;
    };
    if !meta.file_type().is_file() {
        return false;
    }
    std::fs::remove_file(p).is_ok()
}

pub(super) fn inspect_config() -> Option<&'static FrameInspectConfig> {
    CONFIG
        .get_or_init(|| {
            let cfg = parse_frame_inspect_config(|key| std::env::var(key).ok());
            let initial_phase = if cfg.is_some() {
                PHASE_ARMED
            } else {
                PHASE_OFF
            };
            PHASE.store(initial_phase, Ordering::Release);
            if let Some(ref c) = cfg {
                emit_inspect_line(&format!(
                    "[nyxia-d3d12] frame_inspect action=init trigger_frame={:?} trigger_file={} trigger_after_3d_frames={:?} trigger_after_rt_frames={:?} trigger_after_rt_traversal_frames={:?} max_bytes={} png_targets={} exit_after_capture={} watch_tex_ids={} watch_desc_slots={} watch_psos={}",
                    c.trigger_frame,
                    c.trigger_file.is_some(),
                    c.trigger_after_3d_frames,
                    c.trigger_after_rt_frames,
                    c.trigger_after_rt_traversal_frames,
                    c.max_bytes,
                    c.png_targets,
                    c.exit_after_capture,
                    c.watch_tex_ids.len(),
                    c.watch_desc_slots.len(),
                    c.watch_psos.len()
                ));
            }
            cfg
        })
        .as_ref()
}

/// Return `true` if frame inspection is currently `Armed` or `Capturing`.
///
/// Hot-path cost once initialized to `Off` or `Done` is a single relaxed atomic load.
#[inline]
#[must_use]
pub fn is_enabled() -> bool {
    let p = PHASE.load(Ordering::Relaxed);
    if p == PHASE_UNINIT {
        return inspect_config().is_some();
    }
    p == PHASE_ARMED || p == PHASE_CAPTURING
}

/// Return `true` strictly while the single-frame capture window (`Present N-1` -> `Present N`)
/// is active. Always a single relaxed atomic load with zero locking or env parsing.
#[inline]
#[must_use]
pub fn is_capturing() -> bool {
    PHASE.load(Ordering::Relaxed) == PHASE_CAPTURING
}

/// Return `true` when capturing AND at least one PSO or texture watch is active (or in unit tests
/// that enter `PHASE_CAPTURING` via `with_capturing_phase_for_test` without process env config).
///
/// Fast path when `Off` or `Done` is a single relaxed atomic load.
#[inline]
#[must_use]
pub(crate) fn should_record_indirect_capture() -> bool {
    if !is_capturing() {
        return false;
    }
    match CONFIG.get().and_then(Option::as_ref) {
        Some(cfg) => !cfg.watch_psos.is_empty() || !cfg.watch_tex_ids.is_empty(),
        None => cfg!(test),
    }
}

#[cfg(test)]
static CAPTURING_PHASE_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
struct RestorePhase(u8);

#[cfg(test)]
impl Drop for RestorePhase {
    fn drop(&mut self) {
        PHASE.store(self.0, Ordering::Release);
    }
}

/// Test helper temporarily entering `PHASE_CAPTURING` under a process-wide mutex and restoring
/// the previous phase on drop (including across panics).
#[cfg(test)]
pub(crate) fn with_capturing_phase_for_test<R>(f: impl FnOnce() -> R) -> R {
    let _lock = CAPTURING_PHASE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let prev = PHASE.swap(PHASE_CAPTURING, Ordering::AcqRel);
    let _restore = RestorePhase(prev);
    f()
}

/// Test helper temporarily forcing `PHASE_OFF` under the same process-wide mutex as
/// `with_capturing_phase_for_test`, preventing parallel tests from flipping `PHASE` to
/// `PHASE_CAPTURING` mid-assertion.
#[cfg(test)]
pub(crate) fn with_non_capturing_phase_for_test<R>(f: impl FnOnce() -> R) -> R {
    let _lock = CAPTURING_PHASE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let prev = PHASE.swap(PHASE_OFF, Ordering::AcqRel);
    let _restore = RestorePhase(prev);
    f()
}

/// Eagerly initialize frame-inspector env configuration (optional; lazy init runs automatically).
pub fn init_frame_inspector() {
    let _ = inspect_config();
}

/// Return the 6 global skip counter deltas (`end - start`, saturating).
#[must_use]
pub(crate) const fn compute_skip_counter_deltas(
    start: GpuExecutionMilestonesSnapshot,
    end: GpuExecutionMilestonesSnapshot,
) -> SkipCounterDeltas {
    let diff = end.saturating_sub(start);
    SkipCounterDeltas {
        unavailable_pso_draws: diff.unavailable_pso_draws_skipped,
        unavailable_pso_dispatches: diff.unavailable_pso_dispatches_skipped,
        inline_va_draws: diff.inline_va_draws_skipped,
        inline_va_dispatches: diff.inline_va_dispatches_skipped,
        unbounded_psb_bitcast_draws: diff.unbounded_psb_bitcast_draws_skipped,
        unbounded_psb_bitcast_dispatches: diff.unbounded_psb_bitcast_dispatches_skipped,
        rt_stage_gated_dispatches: diff.rt_stage_gated_dispatches_skipped,
    }
}

fn emit_inspect_line(line: &str) {
    let _ = writeln!(std::io::stderr().lock(), "{line}");
}

/// Shared present-boundary hook invoked alongside `renderdoc::notify_frame_presented` in both
/// `CommandQueueState::present_resource` and DXGI `swap_chain_present`.
///
/// Fast path when `Off` or `Done` is a single relaxed atomic load.
#[inline]
pub(crate) fn notify_frame_presented(
    host: &Arc<dyn HostGpu>,
    frame_index: u64,
    presented_tex: Option<&Arc<ResourceInner>>,
    sink: Option<&FrameSink>,
) {
    let p = PHASE.load(Ordering::Relaxed);
    if p == PHASE_OFF || p == PHASE_DONE {
        return;
    }
    let Some(config) = inspect_config() else {
        return;
    };
    let _cost = crate::frame_cost::scope(crate::frame_cost::Category::DiagCapture);
    on_frame_presented(host, config, frame_index, presented_tex, sink);
}

fn sample_live_frame_milestones(
    config: &FrameInspectConfig,
    needs_3d: bool,
    needs_rt: bool,
    needs_rt_traversal: bool,
) -> FrameMilestoneState {
    let poll_3d = needs_3d && config.trigger_after_3d_frames.is_some();
    let poll_rt = needs_rt && config.trigger_after_rt_frames.is_some();
    let poll_rt_traversal =
        needs_rt_traversal && config.trigger_after_rt_traversal_frames.is_some();
    if !poll_3d && !poll_rt && !poll_rt_traversal {
        return FrameMilestoneState::default();
    }

    let milestones = if poll_3d || poll_rt {
        crate::trace::snapshot_gpu_execution_milestones()
    } else {
        GpuExecutionMilestonesSnapshot::default()
    };
    let execute_indirect = if poll_3d {
        crate::trace::snapshot_execute_indirect_telemetry()
    } else {
        crate::trace::ExecuteIndirectTelemetrySnapshot::default()
    };
    let observed_traversal = if poll_rt || poll_rt_traversal {
        crate::rt_control::observed_rt_bvh_traversal_dispatches()
    } else {
        0
    };
    // Avoid harvesting global RT timestamp collectors or locking BVH validation when
    // lock-free atomic counters already satisfy the active milestone trigger(s).
    let rt_ts_needed = (poll_rt_traversal && observed_traversal == 0)
        || (poll_rt
            && observed_traversal == 0
            && milestones.diag_psb_uma_admitted == 0
            && milestones.diag_shadow_admitted == 0);
    let rt_timestamps = rt_ts_needed.then(crate::rt_control::snapshot_global_rt_timestamps);
    let bvh_val_needed = poll_rt
        && observed_traversal == 0
        && milestones.diag_psb_uma_admitted == 0
        && milestones.diag_shadow_admitted == 0
        && rt_timestamps
            .as_ref()
            .is_none_or(|rt| rt.builder_dispatches == 0 && rt.traversal_dispatches == 0);
    let bvh_validation = bvh_val_needed.then(crate::rt_control::snapshot_global_bvh_validation);

    FrameMilestoneState::from_snapshots(
        &milestones,
        &execute_indirect,
        rt_timestamps.as_ref(),
        bvh_validation.as_ref(),
        observed_traversal,
    )
}

fn on_frame_presented(
    host: &Arc<dyn HostGpu>,
    config: &FrameInspectConfig,
    frame_index: u64,
    presented_tex: Option<&Arc<ResourceInner>>,
    sink: Option<&FrameSink>,
) {
    let op_guard = INSPECT_OP_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (needs_3d, needs_rt, needs_rt_traversal) = {
        let st = STATE.lock().unwrap_or_else(|p| p.into_inner());
        (
            st.needs_3d_poll(),
            st.needs_rt_poll(),
            st.needs_rt_traversal_poll(),
        )
    };
    let milestones = sample_live_frame_milestones(config, needs_3d, needs_rt, needs_rt_traversal);
    let action = {
        let mut st = STATE.lock().unwrap_or_else(|p| p.into_inner());
        st.step(frame_index, config, milestones, || {
            config
                .trigger_file
                .as_deref()
                .is_some_and(consume_trigger_file)
        })
    };
    match action {
        MachineAction::None => {
            if let Some(inner) = presented_tex
                && let ResourceHandle::Texture { id, .. } = inner.handle
            {
                insert_texture_entry(host, id, inner, true);
            }
        }
        MachineAction::Start { frame_index } => {
            if let Some(inner) = presented_tex
                && let ResourceHandle::Texture { id, .. } = inner.handle
            {
                insert_texture_entry(host, id, inner, true);
            }
            let baseline = crate::trace::snapshot_gpu_execution_milestones();
            let mut active = ActiveCapture::new(frame_index.saturating_add(1), baseline);
            active.set_watches(config);
            active.begin_rt_timestamps_capture();
            active.begin_bvh_validation_capture();
            *ACTIVE_CAPTURE.lock().unwrap_or_else(|p| p.into_inner()) = Some(active);
            PHASE.store(PHASE_CAPTURING, Ordering::Release);
            // The window reads the rays sampled so far; the dump asked for after it lists the
            // structures they walked.
            crate::rt_control::begin_bvh_counter_capture_window();
            crate::rt_control::arm_capture_root_dump();
            drop(op_guard);
            emit_inspect_line(&format!(
                "[nyxia-d3d12] frame_inspect action=start frame_index={frame_index}"
            ));
        }
        MachineAction::Finish {
            start_frame: _,
            end_frame,
        } => {
            PHASE.store(PHASE_DONE, Ordering::Release);
            let cap = ACTIVE_CAPTURE
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .take();
            // Release INSPECT_OP_LOCK before GPU readback wait_fence and PNG/JSON file I/O
            // so concurrent present threads never stall behind capture finalization.
            drop(op_guard);
            if crate::rt_control::take_capture_root_dump_request()
                && crate::rt_control::rt_diag_validate_env_enabled()
            {
                emit_inspect_line(
                    "[nyxia-rt-validate] tlas_root_dump phase=capture not_taken (no submit with traversal roots during the capture)",
                );
            }
            if let Some(cap) = cap {
                let report = finalize_capture(host, config, cap, end_frame, presented_tex);
                emit_inspect_line(&format!(
                    "[nyxia-d3d12] frame_inspect action=done start_frame={} end_frame={} passes={} targets={} pngs={} bytes_used={} max_bytes={} truncated={}",
                    report.start_frame,
                    report.end_frame,
                    report.passes.len(),
                    report.targets.len(),
                    report.png_exports_written,
                    report.bytes_used,
                    report.max_bytes,
                    report.truncated,
                ));
            }
            if config.exit_after_capture
                && let Some(s) = sink
            {
                s.request_exit();
            }
        }
    }
}
