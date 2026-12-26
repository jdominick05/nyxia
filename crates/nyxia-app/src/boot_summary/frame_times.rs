//! Opt-in per-present frame-time statistics (streaming/warmup vs steady-state P50/P95/P99) for
//! `--probe-summary-json` runs (`#1014`).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nyxia_d3d12::FrameSink;
use serde::{Deserialize, Serialize};

/// Number of initial consecutive present intervals classified as `streaming` (warmup).
pub(crate) const FRAME_TIME_WARMUP_INTERVALS: u64 = 60;

/// Cadence (in presented frames) at which process host commit charge is sampled.
pub(crate) const FRAME_TIME_COMMIT_SAMPLE_STRIDE: u64 = 60;

/// Bounded steady-state ring capacity (most recent intervals retained in microseconds).
///
/// Full `count` and `max_ms` are tracked across the entire steady-state window; percentiles are
/// computed from the bounded ring so long sessions consume constant memory (`<= 32 KiB`).
pub(crate) const FRAME_TIME_STEADY_SAMPLE_CAP: usize = 4096;

#[inline]
fn us_to_ms(us: u64) -> f64 {
    us as f64 / 1000.0
}

/// Nearest-rank percentile over a sorted slice of microsecond durations.
fn percentile_nearest_rank_ms(sorted_us: &[u64], pct: u64) -> f64 {
    if sorted_us.is_empty() {
        return 0.0;
    }
    let n = sorted_us.len() as u64;
    let rank = pct.saturating_mul(n).div_ceil(100).clamp(1, n) as usize;
    us_to_ms(sorted_us[rank - 1])
}

/// Privacy-safe summary of one frame-time bucket (`streaming` or `steady_state`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct FrameTimeBucketSummary {
    /// Total present intervals assigned to this bucket.
    pub(crate) count: u64,
    /// 50th percentile (median) frame-time interval in milliseconds.
    pub(crate) p50_ms: f64,
    /// 95th percentile frame-time interval in milliseconds.
    pub(crate) p95_ms: f64,
    /// 99th percentile frame-time interval in milliseconds.
    pub(crate) p99_ms: f64,
    /// Worst (maximum) frame-time interval observed in this bucket in milliseconds.
    pub(crate) max_ms: f64,
}

/// Additive `frame_time_stats` section emitted in `--probe-summary-json` (schema v1 unchanged).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct FrameTimeStatsSummary {
    /// Number of initial present intervals assigned to `streaming` before switching to
    /// `steady_state`.
    pub(crate) warmup_frames: u64,
    /// Frame-time distribution over the first `warmup_frames` present intervals.
    pub(crate) streaming: FrameTimeBucketSummary,
    /// Frame-time distribution over all subsequent present intervals.
    pub(crate) steady_state: FrameTimeBucketSummary,
    /// Peak process host commit charge in bytes sampled at most every 60 presents.
    pub(crate) peak_host_commit_bytes: Option<u64>,
}

#[derive(Debug)]
struct IntervalRing {
    samples_us: VecDeque<u64>,
    cap: usize,
    total_count: u64,
    max_us: u64,
}

impl IntervalRing {
    fn new(cap: usize) -> Self {
        Self {
            samples_us: VecDeque::with_capacity(cap.min(64)),
            cap,
            total_count: 0,
            max_us: 0,
        }
    }

    fn push(&mut self, duration_us: u64) {
        self.total_count = self.total_count.saturating_add(1);
        if duration_us > self.max_us {
            self.max_us = duration_us;
        }
        if self.cap == 0 {
            return;
        }
        if self.samples_us.len() == self.cap {
            self.samples_us.pop_front();
        }
        self.samples_us.push_back(duration_us);
    }

    fn summarize(&self) -> FrameTimeBucketSummary {
        if self.samples_us.is_empty() {
            return FrameTimeBucketSummary {
                count: self.total_count,
                p50_ms: 0.0,
                p95_ms: 0.0,
                p99_ms: 0.0,
                max_ms: us_to_ms(self.max_us),
            };
        }
        let mut sorted: Vec<u64> = self.samples_us.iter().copied().collect();
        sorted.sort_unstable();
        FrameTimeBucketSummary {
            count: self.total_count,
            p50_ms: percentile_nearest_rank_ms(&sorted, 50),
            p95_ms: percentile_nearest_rank_ms(&sorted, 95),
            p99_ms: percentile_nearest_rank_ms(&sorted, 99),
            max_ms: us_to_ms(self.max_us),
        }
    }
}

#[derive(Debug)]
struct FrameTimeStatsState {
    last_present: Option<Instant>,
    presents_seen: u64,
    streaming: IntervalRing,
    steady_state: IntervalRing,
    peak_host_commit_bytes: Option<u64>,
}

/// Thread-safe, bounded per-present frame-time collector enabled only for
/// `--probe-summary-json` runs.
#[derive(Debug)]
pub(crate) struct FrameTimeStatsTracker {
    warmup_frames: u64,
    state: Mutex<FrameTimeStatsState>,
}

impl FrameTimeStatsTracker {
    /// Create a new tracker using the default [`FRAME_TIME_WARMUP_INTERVALS`] (`60`) split and
    /// bounded [`FRAME_TIME_STEADY_SAMPLE_CAP`] ring.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::with_params(FRAME_TIME_WARMUP_INTERVALS, FRAME_TIME_STEADY_SAMPLE_CAP)
    }

    #[must_use]
    pub(crate) fn with_params(warmup_frames: u64, steady_cap: usize) -> Self {
        let streaming_cap = usize::try_from(warmup_frames)
            .unwrap_or(usize::MAX)
            .min(steady_cap);
        Self {
            warmup_frames,
            state: Mutex::new(FrameTimeStatsState {
                last_present: None,
                presents_seen: 0,
                streaming: IntervalRing::new(streaming_cap),
                steady_state: IntervalRing::new(steady_cap),
                peak_host_commit_bytes: None,
            }),
        }
    }

    /// Record one present timestamp, returning `true` when the caller should sample host commit
    /// charge (frame 0 and every [`FRAME_TIME_COMMIT_SAMPLE_STRIDE`] presents thereafter).
    pub(crate) fn record_present(&self, at: Instant) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let present_idx = guard.presents_seen;
        guard.presents_seen = present_idx.saturating_add(1);
        if let Some(prev) = guard.last_present {
            if at >= prev {
                let us = u64::try_from(at.saturating_duration_since(prev).as_micros())
                    .unwrap_or(u64::MAX);
                let interval_idx = guard
                    .streaming
                    .total_count
                    .saturating_add(guard.steady_state.total_count);
                if interval_idx < self.warmup_frames {
                    guard.streaming.push(us);
                } else {
                    guard.steady_state.push(us);
                }
                guard.last_present = Some(at);
            }
        } else {
            guard.last_present = Some(at);
        }
        present_idx.is_multiple_of(FRAME_TIME_COMMIT_SAMPLE_STRIDE)
    }

    /// Update `peak_host_commit_bytes` with a newly sampled value.
    pub(crate) fn record_host_commit_sample(&self, bytes: Option<u64>) {
        let Some(sample) = bytes else {
            return;
        };
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        guard.peak_host_commit_bytes = Some(
            guard
                .peak_host_commit_bytes
                .map_or(sample, |prev| prev.max(sample)),
        );
    }

    /// Attach this tracker to `frame_sink`'s opt-in per-present observer.
    pub(crate) fn attach_to_frame_sink(self: &Arc<Self>, frame_sink: &FrameSink) {
        let tracker = Arc::clone(self);
        frame_sink.set_present_observer(Some(Arc::new(move |_frame_index, at| {
            if tracker.record_present(at) {
                tracker.record_host_commit_sample(crate::perf_hud::query_host_commit_bytes());
            }
        })));
    }

    /// Compute the deterministic [`FrameTimeStatsSummary`] snapshot.
    #[must_use]
    pub(crate) fn snapshot(&self) -> FrameTimeStatsSummary {
        let guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        FrameTimeStatsSummary {
            warmup_frames: self.warmup_frames,
            streaming: guard.streaming.summarize(),
            steady_state: guard.steady_state.summarize(),
            peak_host_commit_bytes: guard.peak_host_commit_bytes,
        }
    }
}

impl Default for FrameTimeStatsTracker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn splits_streaming_and_steady_state_and_computes_percentiles() {
        let tracker = FrameTimeStatsTracker::with_params(FRAME_TIME_WARMUP_INTERVALS, 4096);
        let t0 = Instant::now();
        let mut cur = t0;
        let mut commit_samples = 0usize;

        // Present 0 (anchor), then 60 streaming intervals (1..=60 ms), then 100 steady-state
        // intervals (1..=100 ms).
        if tracker.record_present(cur) {
            commit_samples += 1;
            tracker.record_host_commit_sample(Some(100_000));
        }
        for ms in 1..=60u64 {
            cur += Duration::from_millis(ms);
            if tracker.record_present(cur) {
                commit_samples += 1;
                tracker.record_host_commit_sample(Some(250_000));
            }
        }
        for ms in 1..=100u64 {
            cur += Duration::from_millis(ms);
            if tracker.record_present(cur) {
                commit_samples += 1;
                tracker.record_host_commit_sample(Some(180_000));
            }
        }

        // 161 total presents (indices 0..=160) -> sampled at 0, 60, 120.
        assert_eq!(commit_samples, 3);

        let snap = tracker.snapshot();
        assert_eq!(snap.warmup_frames, 60);
        assert_eq!(snap.streaming.count, 60);
        assert!((snap.streaming.p50_ms - 30.0).abs() < 1e-6);
        assert!((snap.streaming.p95_ms - 57.0).abs() < 1e-6);
        assert!((snap.streaming.p99_ms - 60.0).abs() < 1e-6);
        assert!((snap.streaming.max_ms - 60.0).abs() < 1e-6);

        assert_eq!(snap.steady_state.count, 100);
        assert!((snap.steady_state.p50_ms - 50.0).abs() < 1e-6);
        assert!((snap.steady_state.p95_ms - 95.0).abs() < 1e-6);
        assert!((snap.steady_state.p99_ms - 99.0).abs() < 1e-6);
        assert!((snap.steady_state.max_ms - 100.0).abs() < 1e-6);

        assert_eq!(snap.peak_host_commit_bytes, Some(250_000));
    }

    #[test]
    fn bounded_steady_ring_preserves_total_count_and_max() {
        let tracker = FrameTimeStatsTracker::with_params(2, 4);
        let mut cur = Instant::now();
        tracker.record_present(cur);
        // 2 streaming intervals: 10 ms, 20 ms
        for ms in [10u64, 20] {
            cur += Duration::from_millis(ms);
            tracker.record_present(cur);
        }
        // 6 steady-state intervals; ring retains last 4: [5, 10, 15, 20], while max is 99 ms.
        for ms in [99u64, 1, 5, 10, 15, 20] {
            cur += Duration::from_millis(ms);
            tracker.record_present(cur);
        }
        let snap = tracker.snapshot();
        assert_eq!(snap.warmup_frames, 2);
        assert_eq!(snap.streaming.count, 2);
        assert!((snap.streaming.max_ms - 20.0).abs() < 1e-6);
        assert_eq!(snap.steady_state.count, 6);
        assert!((snap.steady_state.max_ms - 99.0).abs() < 1e-6);
        assert!((snap.steady_state.p50_ms - 10.0).abs() < 1e-6);
        assert!((snap.steady_state.p95_ms - 20.0).abs() < 1e-6);
    }

    #[test]
    fn empty_tracker_returns_zeroed_buckets() {
        let snap = FrameTimeStatsTracker::new().snapshot();
        assert_eq!(snap.warmup_frames, FRAME_TIME_WARMUP_INTERVALS);
        assert_eq!(snap.streaming.count, 0);
        assert_eq!(snap.steady_state.count, 0);
        assert_eq!(snap.peak_host_commit_bytes, None);
    }
}
