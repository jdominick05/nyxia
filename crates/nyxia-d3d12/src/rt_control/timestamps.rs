//! Opt-in bounded internal per-pass RT GPU timestamp ring (`NYXIA_RT_TIMESTAMPS=1`).
//!
//! Zero host query heaps or readback buffers are allocated when disabled or when
//! `!host.features().timestamps`. When enabled, every executed `uses_va_translated_bda`
//! compute dispatch (direct or indirect) is bracketed by begin/end `HostGpu::write_timestamp`
//! calls and resolved into a disjoint 16-byte slot of a bounded `MemoryClass::Readback` ring.
//! Completed slots are harvested strictly after their submitting queue's timeline fence retires
//! (zero extra `wait_idle` stalls), and full rings gracefully drop further samples without
//! stalling or faulting.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use gantry_host_api::query::{QueryHeapDesc, QueryKind, QueryRange};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
use gantry_host_api::{BufferId, GpuAddress, HostGpu, QueryHeapId};

use crate::queue::ScratchBufferReaper;

use super::config::RtPassKind;

/// Default number of begin/end timestamp sample slots per device ring (`8192` dispatches in flight
/// = `16384` timestamp queries and ~128 KiB readback buffer). One ray tracing frame records well
/// over a thousand dispatches, and slots stay claimed until their submission is harvested.
pub const DEFAULT_RT_TIMESTAMP_RING_SLOTS: u32 = 8192;

/// Maximum per-PSO entries emitted in [`RtTimestampsSnapshot::top_psos`].
pub const RT_TIMESTAMP_TOP_PSOS_LIMIT: usize = 32;

const QUERIES_PER_SLOT: u32 = 2;
const SLOT_BYTES: u64 = (QUERIES_PER_SLOT as u64) * QueryRange::RESULT_BYTES;

/// Convert a `(start_ticks, end_ticks)` GPU timestamp pair and `timestamp_frequency` (ticks/sec)
/// into non-negative finite elapsed milliseconds (`f64`).
#[must_use]
pub fn timestamp_delta_to_ms_f64(
    start_ticks: u64,
    end_ticks: u64,
    timestamp_frequency: u64,
) -> Option<f64> {
    if timestamp_frequency == 0 || end_ticks < start_ticks {
        return None;
    }
    let delta = end_ticks - start_ticks;
    let ms = (delta as f64) / (timestamp_frequency as f64) * 1000.0;
    (ms.is_finite() && ms >= 0.0).then_some(ms)
}

/// Metadata tagging one bracketed RT compute dispatch sample.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RtTimestampDispatchTag {
    /// 16-char lowercase hex prefix of the compute PSO's BLAKE3 shader digest.
    pub pso_hash: String,
    /// Structural RT pass classification (`VaBuilder` vs `BvhTraversal`).
    pub kind: RtPassKind,
    /// Direct threadgroup dimensions `[gx, gy, gz]`, or `None` for indirect dispatches.
    pub dispatch_dims: Option<[u32; 3]>,
}

/// One recorded timestamp sample slot held by a command list until queue submission, `Reset`,
/// or `Drop`.
#[derive(Clone, Debug)]
pub(crate) struct RecordedRtTimestamp {
    pub(crate) slot_index: u32,
    /// `None` if `write_timestamp(begin)` was recorded on the command list but the subsequent
    /// dispatch failed; the slot still awaits fence retirement before reuse without contributing
    /// a timing sample.
    pub(crate) tag: Option<RtTimestampDispatchTag>,
}

/// Host handles returned to command-list recording for one claimed timestamp slot.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AcquiredRtTimestampSlot {
    pub(crate) slot_index: u32,
    pub(crate) heap: QueryHeapId,
    pub(crate) begin_query: u32,
    pub(crate) end_query: u32,
    pub(crate) resolve_dst_addr: GpuAddress,
}

/// Per-PSO aggregated GPU timing breakdown entry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RtTimestampPsoStats {
    pub pso_hash: String,
    pub kind: &'static str,
    pub dispatches: u64,
    pub gpu_ms_total: f64,
    pub gpu_ms_max: f64,
}

/// Number of fixed log-linear microsecond buckets per RT phase histogram (`#1009`).
///
/// Exact 1 us resolution across `0..32 us`, 16 sub-buckets per power-of-two octave up to
/// `2^27 us` (~134 s; overflow clamps into the top bucket). Max midpoint error <= 3.125%.
const RT_HIST_LINEAR_BUCKETS: usize = 16;
const RT_HIST_SUB_BITS: u32 = 4;
const RT_HIST_SUB_COUNT: usize = 1 << RT_HIST_SUB_BITS;
const RT_HIST_MIN_EXP: u32 = 4;
const RT_HIST_MAX_EXP: u32 = 26;
const RT_HIST_BUCKETS: usize =
    RT_HIST_LINEAR_BUCKETS + ((RT_HIST_MAX_EXP - RT_HIST_MIN_EXP + 1) as usize) * RT_HIST_SUB_COUNT;

/// Fixed-size, allocation-free log-linear microsecond latency histogram (`#1009`).
#[derive(Clone, Debug)]
struct RtLatencyHistogram {
    count: u64,
    buckets: [u64; RT_HIST_BUCKETS],
}

impl Default for RtLatencyHistogram {
    fn default() -> Self {
        Self {
            count: 0,
            buckets: [0u64; RT_HIST_BUCKETS],
        }
    }
}

impl RtLatencyHistogram {
    fn bucket_index(us: u64) -> usize {
        if us < RT_HIST_LINEAR_BUCKETS as u64 {
            return us as usize;
        }
        let exp = 63 - us.leading_zeros();
        if exp > RT_HIST_MAX_EXP {
            return RT_HIST_BUCKETS - 1;
        }
        let shift = exp - RT_HIST_SUB_BITS;
        let sub = ((us >> shift) as usize) & (RT_HIST_SUB_COUNT - 1);
        let idx =
            RT_HIST_LINEAR_BUCKETS + ((exp - RT_HIST_MIN_EXP) as usize) * RT_HIST_SUB_COUNT + sub;
        idx.min(RT_HIST_BUCKETS - 1)
    }

    fn bucket_value_us(idx: usize) -> f64 {
        if idx < RT_HIST_LINEAR_BUCKETS {
            return idx as f64;
        }
        if idx >= RT_HIST_BUCKETS - 1 {
            return (1u64 << (RT_HIST_MAX_EXP + 1)) as f64;
        }
        let offset = idx - RT_HIST_LINEAR_BUCKETS;
        let exp = RT_HIST_MIN_EXP + (offset / RT_HIST_SUB_COUNT) as u32;
        let sub = (offset % RT_HIST_SUB_COUNT) as u64;
        let width = 1u64 << (exp - RT_HIST_SUB_BITS);
        let lo = (1u64 << exp) + sub * width;
        if width == 1 {
            lo as f64
        } else {
            (lo as f64) + 0.5 * (width as f64)
        }
    }

    fn record_ms(&mut self, ms: f64) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        let us_f = (ms * 1000.0).round();
        let us = if us_f >= u64::MAX as f64 {
            u64::MAX
        } else {
            us_f as u64
        };
        let idx = Self::bucket_index(us);
        self.buckets[idx] = self.buckets[idx].saturating_add(1);
        self.count = self.count.saturating_add(1);
    }

    fn percentile_us(&self, p: f64) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        let rank = ((self.count as f64) * p.clamp(0.0, 1.0)).ceil().max(1.0) as u64;
        let mut cum = 0u64;
        for (idx, &n) in self.buckets.iter().enumerate() {
            if n == 0 {
                continue;
            }
            cum = cum.saturating_add(n);
            if cum >= rank {
                return Self::bucket_value_us(idx);
            }
        }
        Self::bucket_value_us(RT_HIST_BUCKETS - 1)
    }

    fn summary_us(&self) -> (f64, f64, f64) {
        if self.count == 0 {
            return (0.0, 0.0, 0.0);
        }
        let p50 = self.percentile_us(0.50);
        let p95 = self.percentile_us(0.95).max(p50);
        let p99 = self.percentile_us(0.99).max(p95);
        (p50, p95, p99)
    }
}

/// Thread-safe plain-data snapshot of accumulated RT GPU timestamp timings.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RtTimestampsSnapshot {
    pub builder_dispatches: u64,
    pub builder_gpu_ms_total: f64,
    pub builder_gpu_ms_max: f64,
    pub builder_p50_us: f64,
    pub builder_p95_us: f64,
    pub builder_p99_us: f64,
    pub traversal_dispatches: u64,
    pub traversal_gpu_ms_total: f64,
    pub traversal_gpu_ms_max: f64,
    pub traversal_p50_us: f64,
    pub traversal_p95_us: f64,
    pub traversal_p99_us: f64,
    pub dropped_samples: u64,
    pub top_psos: Vec<RtTimestampPsoStats>,
}

impl RtTimestampsSnapshot {
    /// Returns `true` when neither completed samples nor dropped samples have been observed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.builder_dispatches == 0 && self.traversal_dispatches == 0 && self.dropped_samples == 0
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct PerPsoAccum {
    dispatches: u64,
    gpu_ms_total: f64,
    gpu_ms_max: f64,
}

#[derive(Default)]
struct RtTimestampAccumulator {
    builder_dispatches: u64,
    builder_gpu_ms_total: f64,
    builder_gpu_ms_max: f64,
    builder_hist: RtLatencyHistogram,
    traversal_dispatches: u64,
    traversal_gpu_ms_total: f64,
    traversal_gpu_ms_max: f64,
    traversal_hist: RtLatencyHistogram,
    dropped_samples: u64,
    per_pso: HashMap<(String, RtPassKind), PerPsoAccum>,
}

impl RtTimestampAccumulator {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn record_sample(&mut self, tag: &RtTimestampDispatchTag, ms: f64) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        match tag.kind {
            RtPassKind::VaBuilder => {
                self.builder_dispatches = self.builder_dispatches.saturating_add(1);
                self.builder_gpu_ms_total += ms;
                if ms > self.builder_gpu_ms_max {
                    self.builder_gpu_ms_max = ms;
                }
                self.builder_hist.record_ms(ms);
            }
            RtPassKind::BvhTraversal => {
                self.traversal_dispatches = self.traversal_dispatches.saturating_add(1);
                self.traversal_gpu_ms_total += ms;
                if ms > self.traversal_gpu_ms_max {
                    self.traversal_gpu_ms_max = ms;
                }
                self.traversal_hist.record_ms(ms);
            }
        }
        let key = (tag.pso_hash.clone(), tag.kind);
        // Bound distinct PSO map defensively in extreme pathological workloads.
        if self.per_pso.len() < 4096 || self.per_pso.contains_key(&key) {
            let entry = self.per_pso.entry(key).or_default();
            entry.dispatches = entry.dispatches.saturating_add(1);
            entry.gpu_ms_total += ms;
            if ms > entry.gpu_ms_max {
                entry.gpu_ms_max = ms;
            }
        }
    }

    fn record_dropped(&mut self, count: u64) {
        self.dropped_samples = self.dropped_samples.saturating_add(count);
    }

    fn snapshot(&self) -> RtTimestampsSnapshot {
        let mut top_psos: Vec<RtTimestampPsoStats> = self
            .per_pso
            .iter()
            .map(|((pso_hash, kind), stats)| RtTimestampPsoStats {
                pso_hash: pso_hash.clone(),
                kind: kind.as_str(),
                dispatches: stats.dispatches,
                gpu_ms_total: stats.gpu_ms_total,
                gpu_ms_max: stats.gpu_ms_max,
            })
            .collect();
        top_psos.sort_by(|a, b| {
            b.gpu_ms_total
                .total_cmp(&a.gpu_ms_total)
                .then_with(|| b.dispatches.cmp(&a.dispatches))
                .then_with(|| a.pso_hash.cmp(&b.pso_hash))
                .then_with(|| a.kind.cmp(b.kind))
        });
        top_psos.truncate(RT_TIMESTAMP_TOP_PSOS_LIMIT);
        let (builder_p50_us, builder_p95_us, builder_p99_us) = self.builder_hist.summary_us();
        let (traversal_p50_us, traversal_p95_us, traversal_p99_us) =
            self.traversal_hist.summary_us();
        RtTimestampsSnapshot {
            builder_dispatches: self.builder_dispatches,
            builder_gpu_ms_total: self.builder_gpu_ms_total,
            builder_gpu_ms_max: self.builder_gpu_ms_max,
            builder_p50_us,
            builder_p95_us,
            builder_p99_us,
            traversal_dispatches: self.traversal_dispatches,
            traversal_gpu_ms_total: self.traversal_gpu_ms_total,
            traversal_gpu_ms_max: self.traversal_gpu_ms_max,
            traversal_p50_us,
            traversal_p95_us,
            traversal_p99_us,
            dropped_samples: self.dropped_samples,
            top_psos,
        }
    }
}

struct GlobalRtTimestampsState {
    epoch: u64,
    accum: RtTimestampAccumulator,
    capture_window: Option<(u64, RtTimestampAccumulator)>,
}

impl Default for GlobalRtTimestampsState {
    fn default() -> Self {
        Self {
            epoch: 1,
            accum: RtTimestampAccumulator::default(),
            capture_window: None,
        }
    }
}

static RT_TIMESTAMP_SESSION_EPOCH: AtomicU64 = AtomicU64::new(1);
static RT_TIMESTAMP_CAPTURE_WINDOW_ID: AtomicU64 = AtomicU64::new(0);
static NEXT_CAPTURE_WINDOW_ID: AtomicU64 = AtomicU64::new(1);
static GLOBAL_RT_TIMESTAMPS: OnceLock<Mutex<GlobalRtTimestampsState>> = OnceLock::new();
static LIVE_RT_COLLECTORS: OnceLock<Mutex<Vec<Weak<RtTimestampCollector>>>> = OnceLock::new();

/// Process-wide test lock serializing unit tests that mutate the global RT timestamp session
/// accumulator or global capture window under default parallel `cargo test --workspace`.
#[cfg(test)]
pub(crate) static GLOBAL_RT_TIMESTAMPS_TEST_LOCK: Mutex<()> = Mutex::new(());

fn global_rt_timestamps() -> &'static Mutex<GlobalRtTimestampsState> {
    GLOBAL_RT_TIMESTAMPS.get_or_init(|| Mutex::new(GlobalRtTimestampsState::default()))
}

fn live_rt_collectors() -> &'static Mutex<Vec<Weak<RtTimestampCollector>>> {
    LIVE_RT_COLLECTORS.get_or_init(|| Mutex::new(Vec::new()))
}

#[inline]
fn current_session_epoch() -> u64 {
    RT_TIMESTAMP_SESSION_EPOCH.load(Ordering::Acquire)
}

#[inline]
fn active_capture_window_id() -> u64 {
    RT_TIMESTAMP_CAPTURE_WINDOW_ID.load(Ordering::Acquire)
}

fn register_live_collector(collector: &Arc<RtTimestampCollector>) {
    let mut reg = live_rt_collectors()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    reg.retain(|w| w.strong_count() > 0);
    reg.push(Arc::downgrade(collector));
}

/// Harvest all live registered collectors strictly without holding `LIVE_RT_COLLECTORS` across
/// `collector.harvest_completed()` (preserving lock order `LIVE_RT_COLLECTORS` -> drop ->
/// `collector.inner` -> `GLOBAL_RT_TIMESTAMPS`).
fn harvest_all_live_collectors() {
    let live: Vec<Arc<RtTimestampCollector>> = {
        let mut reg = live_rt_collectors()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut out = Vec::with_capacity(reg.len());
        reg.retain(|w| match w.upgrade() {
            Some(arc) => {
                out.push(arc);
                true
            }
            None => false,
        });
        out
    };
    for collector in live {
        collector.harvest_completed();
    }
}

/// Reset the process-global RT timestamp accumulator and advance the session epoch at the start
/// of a boot-probe or `--launch` session so late harvests from prior sessions cannot leak across
/// session boundaries.
pub fn begin_rt_timestamps_session() {
    let mut global = global_rt_timestamps()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    global.epoch = global.epoch.wrapping_add(1).max(1);
    RT_TIMESTAMP_SESSION_EPOCH.store(global.epoch, Ordering::Release);
    global.accum.reset();
    global.capture_window = None;
    RT_TIMESTAMP_CAPTURE_WINDOW_ID.store(0, Ordering::Release);
    super::config::reset_observed_rt_bvh_traversal_dispatches();
}

/// Harvest all live registered collectors and return the process-global RT timestamp accumulator
/// snapshot (used by `--probe-summary-json`).
#[must_use]
pub fn snapshot_global_rt_timestamps() -> RtTimestampsSnapshot {
    harvest_all_live_collectors();
    global_rt_timestamps()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .accum
        .snapshot()
}

/// Harvest any already-retired batches from prior frames, then open a `frame_inspect` per-capture
/// RT timestamp window returning its unique window id.
#[must_use]
pub(crate) fn begin_rt_timestamps_capture_window() -> u64 {
    harvest_all_live_collectors();
    let mut id = NEXT_CAPTURE_WINDOW_ID.fetch_add(1, Ordering::Relaxed);
    if id == 0 {
        id = NEXT_CAPTURE_WINDOW_ID.fetch_add(1, Ordering::Relaxed);
    }
    let mut global = global_rt_timestamps()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    global.capture_window = Some((id, RtTimestampAccumulator::default()));
    RT_TIMESTAMP_CAPTURE_WINDOW_ID.store(id, Ordering::Release);
    id
}

/// Harvest all live collectors and close the `frame_inspect` capture window `window_id`,
/// returning the exact per-capture RT timestamp delta.
#[must_use]
pub(crate) fn finish_rt_timestamps_capture_window(window_id: u64) -> RtTimestampsSnapshot {
    harvest_all_live_collectors();
    let mut global = global_rt_timestamps()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if global
        .capture_window
        .as_ref()
        .is_some_and(|(id, _)| *id == window_id)
    {
        let _ = RT_TIMESTAMP_CAPTURE_WINDOW_ID.compare_exchange(
            window_id,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        global
            .capture_window
            .take()
            .map(|(_, accum)| accum.snapshot())
            .unwrap_or_default()
    } else {
        RtTimestampsSnapshot::default()
    }
}

/// Cancel an active `frame_inspect` capture window if dropped before finalization.
pub(crate) fn cancel_rt_timestamps_capture_window(window_id: u64) {
    let mut global = global_rt_timestamps()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if global
        .capture_window
        .as_ref()
        .is_some_and(|(id, _)| *id == window_id)
    {
        let _ = RT_TIMESTAMP_CAPTURE_WINDOW_ID.compare_exchange(
            window_id,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        global.capture_window = None;
    }
}

/// RAII guard for a `frame_inspect` per-capture RT GPU timestamp window (`#937`).
///
/// Opens a capture window on creation (harvesting any prior completed batches first), returns
/// the exact capture delta on [`finish`](Self::finish) (harvesting all live collectors first),
/// and cancels the window on [`Drop`] if the capture is abandoned before finalization.
pub(crate) struct RtTimestampCaptureGuard {
    window_id: Option<u64>,
}

impl RtTimestampCaptureGuard {
    #[must_use]
    pub(crate) fn begin() -> Self {
        Self {
            window_id: Some(begin_rt_timestamps_capture_window()),
        }
    }

    #[must_use]
    pub(crate) fn finish(mut self) -> RtTimestampsSnapshot {
        self.window_id
            .take()
            .map(finish_rt_timestamps_capture_window)
            .unwrap_or_default()
    }
}

impl Drop for RtTimestampCaptureGuard {
    fn drop(&mut self) {
        if let Some(id) = self.window_id.take() {
            cancel_rt_timestamps_capture_window(id);
        }
    }
}

enum SlotState {
    Free,
    Recording {
        session_epoch: u64,
    },
    InFlight {
        reaper: Arc<ScratchBufferReaper>,
        ticket: u64,
        tag: Option<RtTimestampDispatchTag>,
        session_epoch: u64,
        capture_window_id: u64,
    },
    /// Fence failed (e.g. `DeviceLost`): never reuse this slot to avoid GPU hazards.
    Poisoned,
}

struct TimestampRingPool {
    heap: QueryHeapId,
    readback_buf: BufferId,
    base_offset: u64,
    readback_addr: GpuAddress,
    frequency: u64,
    slots: Vec<SlotState>,
    next_cursor: usize,
}

impl TimestampRingPool {
    fn try_new(host: &dyn HostGpu, capacity: u32) -> Option<Self> {
        let features = *host.features();
        if !features.timestamps || features.timestamp_frequency == 0 || capacity == 0 {
            return None;
        }
        let query_count = capacity.checked_mul(QUERIES_PER_SLOT)?;
        let heap = host
            .create_query_heap(&QueryHeapDesc::new(QueryKind::Timestamp, query_count))
            .ok()?;

        let buf_size = u64::from(capacity)
            .checked_mul(SLOT_BYTES)?
            .checked_add(QueryRange::RESULT_BYTES)?;
        let buf_desc = BufferDesc::new(
            buf_size,
            BufferUsage {
                copy_dest: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Readback);
        let readback_buf = match host.create_buffer(&buf_desc) {
            Ok(buf) => buf,
            Err(_) => {
                host.destroy_query_heap(heap);
                return None;
            }
        };
        let raw_addr = match host.buffer_address(readback_buf) {
            Ok(addr) => addr,
            Err(_) => {
                host.destroy_buffer(readback_buf);
                host.destroy_query_heap(heap);
                return None;
            }
        };
        let rem = raw_addr % QueryRange::RESULT_BYTES;
        let base_offset = if rem == 0 {
            0
        } else {
            QueryRange::RESULT_BYTES - rem
        };
        let Some(readback_addr) = raw_addr.checked_add(base_offset) else {
            host.destroy_buffer(readback_buf);
            host.destroy_query_heap(heap);
            return None;
        };

        let mut slots = Vec::with_capacity(capacity as usize);
        slots.resize_with(capacity as usize, || SlotState::Free);

        Some(Self {
            heap,
            readback_buf,
            base_offset,
            readback_addr,
            frequency: features.timestamp_frequency,
            slots,
            next_cursor: 0,
        })
    }

    fn slot_acquired(&self, slot_index: u32) -> AcquiredRtTimestampSlot {
        let begin_query = slot_index * QUERIES_PER_SLOT;
        let resolve_dst_addr = self.readback_addr + u64::from(slot_index) * SLOT_BYTES;
        AcquiredRtTimestampSlot {
            slot_index,
            heap: self.heap,
            begin_query,
            end_query: begin_query + 1,
            resolve_dst_addr,
        }
    }

    fn read_slot_ms(&self, host: &dyn HostGpu, slot_index: u32) -> Option<f64> {
        let byte_offset = self.base_offset + u64::from(slot_index) * SLOT_BYTES;
        let mut mapped = host
            .map_buffer(self.readback_buf, byte_offset, SLOT_BYTES)
            .ok()?;
        let mut raw = [0u8; SLOT_BYTES as usize];
        let read_res = mapped.read(0, &mut raw);
        host.unmap_buffer(mapped);
        read_res.ok()?;
        let t_start = u64::from_le_bytes(raw[0..8].try_into().ok()?);
        let t_end = u64::from_le_bytes(raw[8..16].try_into().ok()?);
        timestamp_delta_to_ms_f64(t_start, t_end, self.frequency)
    }

    fn destroy(self, host: &dyn HostGpu) {
        host.destroy_query_heap(self.heap);
        host.destroy_buffer(self.readback_buf);
    }
}

struct CollectorInner {
    pool: Option<TimestampRingPool>,
    pool_init_failed: bool,
    capacity: u32,
    accum: RtTimestampAccumulator,
    forward_to_global: bool,
}

/// Device-scoped opt-in internal RT GPU timestamp collector (`#937`).
///
/// Lazily allocates its bounded query heap + readback buffer only on the first VA-translated
/// compute dispatch recorded while `NYXIA_RT_TIMESTAMPS=1` and `host.features().timestamps`.
pub struct RtTimestampCollector {
    host: Arc<dyn HostGpu>,
    has_pool: AtomicBool,
    inner: Mutex<CollectorInner>,
}

impl RtTimestampCollector {
    /// Construct a new lazily-allocated collector with the default ring capacity
    /// ([`DEFAULT_RT_TIMESTAMP_RING_SLOTS`]), registered for live harvesting in
    /// [`snapshot_global_rt_timestamps`].
    #[must_use]
    pub fn new(host: Arc<dyn HostGpu>) -> Arc<Self> {
        Self::with_capacity(host, DEFAULT_RT_TIMESTAMP_RING_SLOTS, true)
    }

    /// Construct a collector with a custom slot capacity (useful for unit tests verifying
    /// ring rollover and graceful drop-without-stall). Collectors with `forward_to_global == true`
    /// are registered in the live collector registry so [`snapshot_global_rt_timestamps`] harvests
    /// them before returning.
    #[must_use]
    pub fn with_capacity(
        host: Arc<dyn HostGpu>,
        capacity: u32,
        forward_to_global: bool,
    ) -> Arc<Self> {
        let arc = Arc::new(Self {
            host,
            has_pool: AtomicBool::new(false),
            inner: Mutex::new(CollectorInner {
                pool: None,
                pool_init_failed: false,
                capacity,
                accum: RtTimestampAccumulator::default(),
                forward_to_global,
            }),
        });
        if forward_to_global {
            register_live_collector(&arc);
        }
        arc
    }

    fn forward_dropped_to_global(count: u64, session_epoch: u64, capture_window_id: u64) {
        let mut global = global_rt_timestamps()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if global.epoch == session_epoch {
            global.accum.record_dropped(count);
            if capture_window_id != 0
                && let Some((win_id, cap)) = global.capture_window.as_mut()
                && *win_id == capture_window_id
            {
                cap.record_dropped(count);
            }
        }
    }

    /// Return `true` if a host query heap + readback buffer have been allocated.
    #[inline]
    #[must_use]
    pub fn has_allocated_host_resources(&self) -> bool {
        self.has_pool.load(Ordering::Acquire)
    }

    /// Non-blockingly harvest any `InFlight` slots whose queue timeline fence has completed,
    /// then try to claim one `Free` slot for command-list recording.
    ///
    /// Returns `None` (incrementing `dropped_samples` when timestamps are supported) if the ring
    /// is full or pool creation failed — NEVER stalls or returns an error.
    pub(crate) fn try_acquire_slot(&self) -> Option<AcquiredRtTimestampSlot> {
        let features = *self.host.features();
        if !features.timestamps || features.timestamp_frequency == 0 {
            return None;
        }
        let session_epoch = current_session_epoch();
        let capture_window_id = active_capture_window_id();
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.pool.is_none() {
            if inner.pool_init_failed {
                inner.accum.record_dropped(1);
                if inner.forward_to_global {
                    Self::forward_dropped_to_global(1, session_epoch, capture_window_id);
                }
                return None;
            }
            match TimestampRingPool::try_new(&*self.host, inner.capacity) {
                Some(pool) => {
                    inner.pool = Some(pool);
                    self.has_pool.store(true, Ordering::Release);
                }
                None => {
                    inner.pool_init_failed = true;
                    inner.accum.record_dropped(1);
                    if inner.forward_to_global {
                        Self::forward_dropped_to_global(1, session_epoch, capture_window_id);
                    }
                    return None;
                }
            }
        }

        // Harvest retired slots non-blockingly once the cursor reaches claimed ones; queues also
        // harvest after every submission, so this stays off the per-dispatch path.
        let cursor_busy = inner
            .pool
            .as_ref()
            .is_some_and(|p| !matches!(p.slots.get(p.next_cursor), Some(SlotState::Free)));
        if cursor_busy {
            Self::harvest_locked(&*self.host, &mut inner, false);
        }

        let pool = inner.pool.as_mut()?;
        let len = pool.slots.len();
        for offset in 0..len {
            let idx = (pool.next_cursor + offset) % len;
            if matches!(pool.slots[idx], SlotState::Free) {
                pool.slots[idx] = SlotState::Recording { session_epoch };
                pool.next_cursor = (idx + 1) % len;
                return Some(pool.slot_acquired(idx as u32));
            }
        }

        // Ring is full: gracefully drop this sample without stalling or faulting.
        inner.accum.record_dropped(1);
        if inner.forward_to_global {
            Self::forward_dropped_to_global(1, session_epoch, capture_window_id);
        }
        None
    }

    /// Return a `Recording` slot immediately to `Free` when recording aborted before writing any
    /// GPU timestamp queries (or when an unsubmitted command list resets/drops).
    pub(crate) fn release_unsubmitted_slot(&self, slot_index: u32) {
        if !self.has_allocated_host_resources() {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(pool) = inner.pool.as_mut()
            && let Some(slot) = pool.slots.get_mut(slot_index as usize)
            && matches!(slot, SlotState::Recording { .. })
        {
            *slot = SlotState::Free;
        }
    }

    /// Release all `Recording` slots belonging to an unsubmitted command list on `Reset`/`Drop`.
    pub(crate) fn release_unsubmitted_slots(&self, recorded: &[RecordedRtTimestamp]) {
        if recorded.is_empty() || !self.has_allocated_host_resources() {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let Some(pool) = inner.pool.as_mut() else {
            return;
        };
        for item in recorded {
            if let Some(slot) = pool.slots.get_mut(item.slot_index as usize)
                && matches!(slot, SlotState::Recording { .. })
            {
                *slot = SlotState::Free;
            }
        }
    }

    /// Poison `Recording` slots when a submitted-without-tickets command list drops after
    /// `wait_idle()` failed, mirroring fence-failure poisoning so potentially still-executing
    /// GPU query indices are never reused by subsequent submits.
    pub(crate) fn poison_unsubmitted_slots(&self, recorded: &[RecordedRtTimestamp]) {
        if recorded.is_empty() || !self.has_allocated_host_resources() {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let Some(pool) = inner.pool.as_mut() else {
            return;
        };
        for item in recorded {
            if let Some(slot) = pool.slots.get_mut(item.slot_index as usize)
                && matches!(slot, SlotState::Recording { .. })
            {
                *slot = SlotState::Poisoned;
            }
        }
    }

    /// Record that `dropped_count` samples could not be captured (e.g. host error during
    /// `reset_queries`/`write_timestamp`).
    pub(crate) fn record_dropped(&self, count: u64) {
        if count == 0 {
            return;
        }
        let session_epoch = current_session_epoch();
        let capture_window_id = active_capture_window_id();
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.accum.record_dropped(count);
        if inner.forward_to_global {
            Self::forward_dropped_to_global(count, session_epoch, capture_window_id);
        }
    }

    /// Transition command-list `Recording` slots into `InFlight` tied to `(reaper, ticket)`
    /// strictly AFTER `HostGpu::submit` succeeds.
    pub(crate) fn commit_submitted_slots(
        &self,
        recorded: Vec<RecordedRtTimestamp>,
        reaper: &Arc<ScratchBufferReaper>,
        ticket: u64,
    ) {
        if recorded.is_empty() || !self.has_allocated_host_resources() {
            return;
        }
        let fallback_epoch = current_session_epoch();
        let capture_window_id = active_capture_window_id();
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let Some(pool) = inner.pool.as_mut() else {
            return;
        };
        for item in recorded {
            if let Some(slot) = pool.slots.get_mut(item.slot_index as usize) {
                let session_epoch = match *slot {
                    SlotState::Recording { session_epoch } => session_epoch,
                    _ => fallback_epoch,
                };
                *slot = SlotState::InFlight {
                    reaper: Arc::clone(reaper),
                    ticket,
                    tag: item.tag,
                    session_epoch,
                    capture_window_id,
                };
            }
        }
    }

    /// Non-blockingly poll all `InFlight` slots and harvest every slot whose fence has retired.
    pub fn harvest_completed(&self) {
        if !self.has_allocated_host_resources() {
            return;
        }
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::DiagGpuTiming);
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        Self::harvest_locked(&*self.host, &mut inner, false);
    }

    /// Non-blockingly harvest completed slots and return the device-local [`RtTimestampsSnapshot`].
    #[must_use]
    pub fn snapshot(&self) -> RtTimestampsSnapshot {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.pool.is_some() {
            Self::harvest_locked(&*self.host, &mut inner, false);
        }
        inner.accum.snapshot()
    }

    #[cfg(test)]
    pub(crate) fn record_samples_for_test(
        &self,
        samples: impl IntoIterator<Item = (RtTimestampDispatchTag, f64)>,
    ) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        for (tag, ms) in samples {
            inner.accum.record_sample(&tag, ms);
        }
    }

    /// Harvest remaining samples and destroy host query/readback handles after GPU quiescence
    /// (`DeviceState::drop` after `host.wait_idle()` succeeded).
    pub(crate) fn destroy_after_quiesce(&self) {
        if !self.has_allocated_host_resources() {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        // GPU is idle: harvest every InFlight slot unconditionally before destroying buffers.
        Self::harvest_locked(&*self.host, &mut inner, true);
        if let Some(pool) = inner.pool.take() {
            pool.destroy(&*self.host);
        }
        self.has_pool.store(false, Ordering::Release);
    }

    /// Fail closed when `DeviceState::drop` could not confirm GPU quiescence (e.g. `DeviceLost`):
    /// leave host handles undestroyed so potentially in-flight GPU memory is never freed early.
    pub(crate) fn fail_closed_on_quiesce_failure(&self) {
        if !self.has_allocated_host_resources() {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(pool) = inner.pool.take() {
            std::mem::forget(pool);
        }
        self.has_pool.store(false, Ordering::Release);
    }

    fn harvest_locked(host: &dyn HostGpu, inner: &mut CollectorInner, gpu_is_idle: bool) {
        let Some(pool) = inner.pool.as_mut() else {
            return;
        };
        let mut harvested: Vec<(RtTimestampDispatchTag, f64, u64, u64)> = Vec::new();
        // Neighbouring slots usually belong to one submission: ask its fence once.
        let mut polled: Option<(*const ScratchBufferReaper, u64, Result<bool, ()>)> = None;
        for idx in 0..pool.slots.len() {
            let status = match &pool.slots[idx] {
                SlotState::InFlight { reaper, ticket, .. } => {
                    if reaper.is_failed() {
                        Err(())
                    } else if gpu_is_idle {
                        Ok(true)
                    } else {
                        match polled {
                            Some((r, t, status)) if r == Arc::as_ptr(reaper) && t == *ticket => {
                                status
                            }
                            _ => {
                                let status = reaper.is_ticket_completed(*ticket);
                                polled = Some((Arc::as_ptr(reaper), *ticket, status));
                                status
                            }
                        }
                    }
                }
                _ => continue,
            };
            match status {
                Ok(true) => {
                    let prev = std::mem::replace(&mut pool.slots[idx], SlotState::Free);
                    if let SlotState::InFlight {
                        tag: Some(tag),
                        session_epoch,
                        capture_window_id,
                        ..
                    } = prev
                        && let Some(ms) = pool.read_slot_ms(host, idx as u32)
                    {
                        harvested.push((tag, ms, session_epoch, capture_window_id));
                    }
                }
                Ok(false) => {}
                Err(()) => {
                    pool.slots[idx] = SlotState::Poisoned;
                }
            }
        }
        if harvested.is_empty() {
            return;
        }
        for (tag, ms, _, _) in &harvested {
            inner.accum.record_sample(tag, *ms);
        }
        if inner.forward_to_global {
            let mut global = global_rt_timestamps()
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let current_epoch = global.epoch;
            for (tag, ms, slot_epoch, slot_window_id) in &harvested {
                if *slot_epoch != current_epoch {
                    continue;
                }
                global.accum.record_sample(tag, *ms);
                if *slot_window_id != 0
                    && let Some((win_id, cap)) = global.capture_window.as_mut()
                    && *win_id == *slot_window_id
                {
                    cap.record_sample(tag, *ms);
                }
            }
        }
    }
}
