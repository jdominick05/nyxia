//! Additive `time_to_first_3d` milestone timeline, host-commit boundary snapshots, and bounded
//! phase-timer summary types for `--probe-summary-json`.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use nyxia_d3d12::{FrameSink, FrameSinkMilestone};
use serde::{Deserialize, Serialize};

fn segment_delta_ms(end: Option<u64>, start: Option<u64>) -> Option<u64> {
    Some(end?.saturating_sub(start?))
}

fn signed_byte_delta(end: Option<u64>, start: Option<u64>) -> Option<i64> {
    let end = end?;
    let start = start?;
    let diff = i128::from(end) - i128::from(start);
    Some(diff.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64)
}

#[inline]
fn elapsed_ms_since(started: Instant, at: Instant) -> u64 {
    let dur = at.saturating_duration_since(started);
    u64::try_from(dur.as_millis()).unwrap_or(u64::MAX)
}

/// Additive `time_to_first_3d` timeline emitted in `--probe-summary-json`.
///
/// Records elapsed milliseconds from session start and process host commit charge snapshots at
/// each recorded boundary, plus derived segment deltas. All fields are privacy-safe scalars.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct TimeToFirst3dSummary {
    /// Elapsed ms from session start until the startup barrier ended (disk cache + GPU init in
    /// headless probes; startup screen dismissal in GUI launches).
    pub(crate) startup_barrier_end_ms: Option<u64>,
    /// Elapsed ms from session start until the first frame was presented.
    pub(crate) first_presented_frame_ms: Option<u64>,
    /// Elapsed ms from session start until the first presented frame where observed GPU draws or
    /// dispatches exceeded zero.
    pub(crate) first_frame_with_draws_or_dispatches_ms: Option<u64>,
    /// Elapsed ms from session start until the first non-black frame was observed (populated ONLY
    /// when readback/screenshot capture is already active — zero new steady-state readback).
    pub(crate) first_nonblack_frame_ms: Option<u64>,
    /// Derived segment delta: `first_presented_frame_ms - startup_barrier_end_ms` (saturating).
    pub(crate) startup_to_first_present_ms: Option<u64>,
    /// Derived segment delta: `first_frame_with_draws_or_dispatches_ms - startup_barrier_end_ms` (saturating).
    pub(crate) startup_to_first_3d_ms: Option<u64>,
    /// Derived segment delta: `first_frame_with_draws_or_dispatches_ms - first_presented_frame_ms` (saturating).
    pub(crate) first_present_to_first_3d_ms: Option<u64>,
    /// Derived segment delta: `first_nonblack_frame_ms - startup_barrier_end_ms` (saturating).
    pub(crate) startup_to_first_nonblack_ms: Option<u64>,
    /// Process host commit charge in bytes sampled at session start.
    #[serde(default)]
    pub(crate) session_start_host_commit_bytes: Option<u64>,
    /// Process host commit charge in bytes sampled when `startup_barrier_end_ms` was recorded.
    #[serde(default)]
    pub(crate) startup_barrier_end_host_commit_bytes: Option<u64>,
    /// Process host commit charge in bytes sampled when `first_presented_frame_ms` was recorded.
    #[serde(default)]
    pub(crate) first_presented_frame_host_commit_bytes: Option<u64>,
    /// Process host commit charge in bytes sampled when `first_frame_with_draws_or_dispatches_ms` was recorded.
    #[serde(default)]
    pub(crate) first_frame_with_draws_or_dispatches_host_commit_bytes: Option<u64>,
    /// Process host commit charge in bytes sampled when `first_nonblack_frame_ms` was recorded.
    #[serde(default)]
    pub(crate) first_nonblack_frame_host_commit_bytes: Option<u64>,
    /// Signed host commit delta (`startup_barrier_end - session_start`) in bytes.
    #[serde(default)]
    pub(crate) host_commit_delta_startup_bytes: Option<i64>,
    /// Signed host commit delta (`first_presented_frame - session_start`) in bytes.
    #[serde(default)]
    pub(crate) host_commit_delta_first_present_bytes: Option<i64>,
    /// Signed host commit delta (`first_frame_with_draws_or_dispatches - session_start`) in bytes.
    #[serde(default)]
    pub(crate) host_commit_delta_first_3d_bytes: Option<i64>,
    /// Signed host commit delta (`first_nonblack_frame - session_start`) in bytes.
    #[serde(default)]
    pub(crate) host_commit_delta_first_nonblack_bytes: Option<i64>,
}

#[derive(Debug, Default)]
struct TimeToFirst3dState {
    startup_barrier_end: Option<(u64, Option<u64>)>,
    first_presented_frame: Option<(u64, Option<u64>)>,
    first_frame_with_draws_or_dispatches: Option<(u64, Option<u64>)>,
    first_nonblack_frame: Option<(u64, Option<u64>)>,
}

/// Thread-safe one-shot recorder for [`TimeToFirst3dSummary`] milestones and host-commit snapshots.
#[derive(Debug)]
pub(crate) struct TimeToFirst3dTracker {
    session_started_at: Instant,
    session_start_host_commit_bytes: Option<u64>,
    state: Mutex<TimeToFirst3dState>,
}

impl TimeToFirst3dTracker {
    /// Start a new session timeline anchored at `session_started_at`.
    #[must_use]
    pub(crate) fn new(
        session_started_at: Instant,
        session_start_host_commit_bytes: Option<u64>,
    ) -> Self {
        Self {
            session_started_at,
            session_start_host_commit_bytes,
            state: Mutex::new(TimeToFirst3dState::default()),
        }
    }

    /// Record `startup_barrier_end` (first-write-wins).
    pub(crate) fn record_startup_barrier_end(&self, at: Instant, host_commit_bytes: Option<u64>) {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if guard.startup_barrier_end.is_none() {
            guard.startup_barrier_end = Some((
                elapsed_ms_since(self.session_started_at, at),
                host_commit_bytes,
            ));
        }
    }

    /// Record `first_presented_frame` (first-write-wins).
    pub(crate) fn record_first_presented_frame(&self, at: Instant, host_commit_bytes: Option<u64>) {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if guard.first_presented_frame.is_none() {
            guard.first_presented_frame = Some((
                elapsed_ms_since(self.session_started_at, at),
                host_commit_bytes,
            ));
        }
    }

    /// Record `first_frame_with_draws_or_dispatches` (first-write-wins).
    pub(crate) fn record_first_frame_with_draws_or_dispatches(
        &self,
        at: Instant,
        host_commit_bytes: Option<u64>,
    ) {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if guard.first_frame_with_draws_or_dispatches.is_none() {
            guard.first_frame_with_draws_or_dispatches = Some((
                elapsed_ms_since(self.session_started_at, at),
                host_commit_bytes,
            ));
        }
    }

    /// Record `first_nonblack_frame` (first-write-wins; caller must only invoke when readback
    /// capture is already active).
    pub(crate) fn record_first_nonblack_frame(&self, at: Instant, host_commit_bytes: Option<u64>) {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if guard.first_nonblack_frame.is_none() {
            guard.first_nonblack_frame = Some((
                elapsed_ms_since(self.session_started_at, at),
                host_commit_bytes,
            ));
        }
    }

    /// Attach a zero-readback milestone observer to `frame_sink` that forwards one-shot present,
    /// first-3D, and already-active-readback nonblack transitions into this tracker.
    pub(crate) fn attach_to_frame_sink(self: &Arc<Self>, frame_sink: &FrameSink) {
        let tracker = Arc::clone(self);
        frame_sink.set_milestone_observer(Some(Arc::new(move |milestone, at| {
            let commit = crate::perf_hud::query_host_commit_bytes();
            match milestone {
                FrameSinkMilestone::FirstPresented => {
                    tracker.record_first_presented_frame(at, commit);
                }
                FrameSinkMilestone::FirstFrameWithDrawsOrDispatches => {
                    tracker.record_first_frame_with_draws_or_dispatches(at, commit);
                }
                FrameSinkMilestone::FirstNonBlack => {
                    tracker.record_first_nonblack_frame(at, commit);
                }
            }
        })));
    }

    /// Build a deterministic [`TimeToFirst3dSummary`] including all derived segment and commit
    /// deltas.
    #[must_use]
    pub(crate) fn snapshot(&self) -> TimeToFirst3dSummary {
        let guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let startup_barrier_end_ms = guard.startup_barrier_end.map(|(ms, _)| ms);
        let startup_barrier_end_host_commit_bytes = guard.startup_barrier_end.and_then(|(_, b)| b);
        let first_presented_frame_ms = guard.first_presented_frame.map(|(ms, _)| ms);
        let first_presented_frame_host_commit_bytes =
            guard.first_presented_frame.and_then(|(_, b)| b);
        let first_frame_with_draws_or_dispatches_ms =
            guard.first_frame_with_draws_or_dispatches.map(|(ms, _)| ms);
        let first_frame_with_draws_or_dispatches_host_commit_bytes = guard
            .first_frame_with_draws_or_dispatches
            .and_then(|(_, b)| b);
        let first_nonblack_frame_ms = guard.first_nonblack_frame.map(|(ms, _)| ms);
        let first_nonblack_frame_host_commit_bytes =
            guard.first_nonblack_frame.and_then(|(_, b)| b);
        let start_commit = self.session_start_host_commit_bytes;

        TimeToFirst3dSummary {
            startup_barrier_end_ms,
            first_presented_frame_ms,
            first_frame_with_draws_or_dispatches_ms,
            first_nonblack_frame_ms,
            startup_to_first_present_ms: segment_delta_ms(
                first_presented_frame_ms,
                startup_barrier_end_ms,
            ),
            startup_to_first_3d_ms: segment_delta_ms(
                first_frame_with_draws_or_dispatches_ms,
                startup_barrier_end_ms,
            ),
            first_present_to_first_3d_ms: segment_delta_ms(
                first_frame_with_draws_or_dispatches_ms,
                first_presented_frame_ms,
            ),
            startup_to_first_nonblack_ms: segment_delta_ms(
                first_nonblack_frame_ms,
                startup_barrier_end_ms,
            ),
            session_start_host_commit_bytes: start_commit,
            startup_barrier_end_host_commit_bytes,
            first_presented_frame_host_commit_bytes,
            first_frame_with_draws_or_dispatches_host_commit_bytes,
            first_nonblack_frame_host_commit_bytes,
            host_commit_delta_startup_bytes: signed_byte_delta(
                startup_barrier_end_host_commit_bytes,
                start_commit,
            ),
            host_commit_delta_first_present_bytes: signed_byte_delta(
                first_presented_frame_host_commit_bytes,
                start_commit,
            ),
            host_commit_delta_first_3d_bytes: signed_byte_delta(
                first_frame_with_draws_or_dispatches_host_commit_bytes,
                start_commit,
            ),
            host_commit_delta_first_nonblack_bytes: signed_byte_delta(
                first_nonblack_frame_host_commit_bytes,
                start_commit,
            ),
        }
    }
}

/// Privacy-safe JSON summary for one bounded phase timer (`count`, cumulative and max us).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PhaseTimerSummary {
    /// Number of recorded samples.
    pub(crate) count: u64,
    /// Cumulative elapsed duration in microseconds.
    pub(crate) total_us: u64,
    /// Maximum (worst) single-sample duration in microseconds.
    pub(crate) max_us: u64,
}

impl PhaseTimerSummary {
    pub(crate) const fn from_dstorage(
        snap: nyxia_hle::dstorage::DStoragePhaseTimerSnapshot,
    ) -> Self {
        Self {
            count: snap.count,
            total_us: snap.total_us,
            max_us: snap.max_us,
        }
    }

    pub(crate) const fn from_d3d12(snap: nyxia_d3d12::trace::D3d12PhaseTimerSnapshot) -> Self {
        Self {
            count: snap.count,
            total_us: snap.total_us,
            max_us: snap.max_us,
        }
    }
}

/// DirectStorage decompression phase timers broken down by decompression kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DStorageDecompressTimersSummary {
    /// Zlib decompression duration.
    pub(crate) zlib: PhaseTimerSummary,
    /// BCPack decompression duration.
    pub(crate) bcpack: PhaseTimerSummary,
}

/// Privacy-safe summary of bounded DirectStorage phase timers (`nyxia-hle`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DStoragePhaseTimersSummary {
    /// Contiguous `Submit` request-segment execution duration.
    pub(crate) submit_segment: PhaseTimerSummary,
    /// Decompression duration broken down by decompression kind.
    pub(crate) decompress: DStorageDecompressTimersSummary,
    /// Peak pending queue depth observed across DirectStorage queues.
    pub(crate) peak_queue_depth: u64,
    /// Submit-to-completion latency (`Submit()` start to barrier/batch completion).
    pub(crate) submit_to_completion: PhaseTimerSummary,
}

impl DStoragePhaseTimersSummary {
    pub(crate) const fn from_snapshot(
        snap: nyxia_hle::dstorage::DStoragePhaseTimersSnapshot,
    ) -> Self {
        Self {
            submit_segment: PhaseTimerSummary::from_dstorage(snap.submit_segment),
            decompress: DStorageDecompressTimersSummary {
                zlib: PhaseTimerSummary::from_dstorage(snap.decompress_zlib),
                bcpack: PhaseTimerSummary::from_dstorage(snap.decompress_bcpack),
            },
            peak_queue_depth: snap.peak_queue_depth,
            submit_to_completion: PhaseTimerSummary::from_dstorage(snap.submit_to_completion),
        }
    }
}

/// Per-stage breakdown of guest `Create*PipelineState` durations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct D3d12GuestPsoCreateByStageSummary {
    /// Vertex + pixel graphics PSO creations.
    pub(crate) graphics: PhaseTimerSummary,
    /// Mesh (`MS` + optional `PS`) PSO creations.
    pub(crate) mesh: PhaseTimerSummary,
    /// Compute PSO creations.
    pub(crate) compute: PhaseTimerSummary,
}

/// Privacy-safe summary of bounded D3D12 startup cache, PSO creation, and queue submit CPU timers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct D3d12PhaseTimersSummary {
    /// Persistent `.spvcache` disk load duration.
    pub(crate) spvcache_load: PhaseTimerSummary,
    /// Vulkan `VkPipelineCache` load and initialization duration.
    pub(crate) vk_pipeline_cache_init: PhaseTimerSummary,
    /// Overall guest `Create*PipelineState` duration (`count`, cumulative and max us).
    pub(crate) guest_pso_create: PhaseTimerSummary,
    /// Per-stage guest `Create*PipelineState` duration breakdown.
    pub(crate) guest_pso_create_by_stage: D3d12GuestPsoCreateByStageSummary,
    /// Host `CommandQueue` `ExecuteCommandLists` submission CPU duration (`count`, cumulative and
    /// worst/max us), including any driver-side `vkQueueSubmit` backpressure.
    pub(crate) queue_submit: PhaseTimerSummary,
}

impl D3d12PhaseTimersSummary {
    pub(crate) const fn from_snapshot(snap: nyxia_d3d12::trace::D3d12PhaseTimersSnapshot) -> Self {
        Self {
            spvcache_load: PhaseTimerSummary::from_d3d12(snap.spvcache_load),
            vk_pipeline_cache_init: PhaseTimerSummary::from_d3d12(snap.vk_pipeline_cache_init),
            guest_pso_create: PhaseTimerSummary::from_d3d12(snap.guest_pso_create),
            guest_pso_create_by_stage: D3d12GuestPsoCreateByStageSummary {
                graphics: PhaseTimerSummary::from_d3d12(snap.guest_pso_create_by_stage[0]),
                mesh: PhaseTimerSummary::from_d3d12(snap.guest_pso_create_by_stage[1]),
                compute: PhaseTimerSummary::from_d3d12(snap.guest_pso_create_by_stage[2]),
            },
            queue_submit: PhaseTimerSummary::from_d3d12(snap.queue_submit),
        }
    }
}

/// Combined additive phase-timers section emitted in `--probe-summary-json`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PhaseTimersSummary {
    /// Bounded DirectStorage phase timers (`nyxia-hle`).
    pub(crate) dstorage: DStoragePhaseTimersSummary,
    /// Bounded D3D12 startup cache, PSO creation, and queue submission CPU timers (`nyxia-d3d12`).
    pub(crate) d3d12: D3d12PhaseTimersSummary,
}

impl PhaseTimersSummary {
    pub(crate) const fn from_snapshots(
        dstorage: nyxia_hle::dstorage::DStoragePhaseTimersSnapshot,
        d3d12: nyxia_d3d12::trace::D3d12PhaseTimersSnapshot,
    ) -> Self {
        Self {
            dstorage: DStoragePhaseTimersSummary::from_snapshot(dstorage),
            d3d12: D3d12PhaseTimersSummary::from_snapshot(d3d12),
        }
    }
}
