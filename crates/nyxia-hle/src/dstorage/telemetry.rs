//! Process-wide DirectStorage completion and BCPack telemetry counters.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use crate::gdk::S_OK;
use crate::kernel::KernelContext;

use super::abi::DStorageRequestXbox;
use super::execute::range_touches_tracked_virtual_allocation;
use super::queue::DStorageRequestResult;

/// Number of 4-bit Xbox DirectStorage `BcpackMode` slots (`0..=15`, with `0` = none).
pub const DSTORAGE_BCPACK_MODE_COUNT: usize = 16;

/// Maximum number of distinct BCPack destination pages tracked before saturating.
pub const DSTORAGE_BCPACK_DISTINCT_DST_CAP: usize = 65_536;

/// High-bit tag distinguishing physical-page BCPack destination keys from virtual pages.
const BCPACK_DST_KEY_PHYS_BIT: u64 = 1u64 << 63;

/// Process-wide snapshot of DirectStorage completion-mechanism and BCPack telemetry.
///
/// Exposes aggregate counts only; raw guest addresses and physical page numbers (PFNs)
/// are never returned or formatted.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DStorageTelemetrySnapshot {
    /// Total `EnqueueStatus` operations accepted into queues.
    pub status_enqueued: u64,
    /// Total status array completions recorded with a success `HRESULT` (`>= 0`).
    pub status_completed_ok: u64,
    /// Total status array completions recorded with a failure `HRESULT` (`< 0`) or invalid slot.
    pub status_completed_err: u64,
    /// The failed requests by kind.
    pub failed_requests: super::failures::DStorageFailedRequests,
    /// Physical-page lists that changed after `EnqueueRequest`.
    pub page_lists: super::page_lists::DStoragePageListCounts,
    /// Total `EnqueueSetEvent` operations accepted into queues.
    pub event_enqueued: u64,
    /// Total queued event notifications successfully signaled during `Submit`.
    pub event_signaled: u64,
    /// Total queued event notifications that failed during `Submit`
    /// (missing `KernelContext` or invalid/closed event handle).
    pub event_failed: u64,
    /// Total `EnqueueSignal` operations accepted into queues.
    pub signal_enqueued: u64,
    /// Total queued `ID3D12Fence::Signal` invocations that returned a success `HRESULT` (`>= 0`).
    pub signal_signaled: u64,
    /// Total queued `ID3D12Fence::Signal` invocations that failed
    /// (null vtable/slot, uncallable slot, or `HRESULT < 0`).
    pub signal_failed: u64,
    /// Number of Xbox requests enqueued per 4-bit `BcpackMode` (`1..=15`; index `0` is unused).
    pub bcpack_requests: [u64; DSTORAGE_BCPACK_MODE_COUNT],
    /// Total destination bytes (`destination_size`) requested per 4-bit `BcpackMode`.
    pub bcpack_dst_bytes: [u64; DSTORAGE_BCPACK_MODE_COUNT],
    /// Number of physical-page-destination Xbox requests per 4-bit `BcpackMode`.
    pub bcpack_dst_phys_requests: [u64; DSTORAGE_BCPACK_MODE_COUNT],
    /// Number of Xbox BCPack requests that decompressed and wrote output with `S_OK` per mode.
    pub bcpack_completed: [u64; DSTORAGE_BCPACK_MODE_COUNT],
    /// Number of Xbox BCPack requests that failed validation, decompression, or write-back per
    /// mode (excluding `bcpack_missing_tables`).
    pub bcpack_failed: [u64; DSTORAGE_BCPACK_MODE_COUNT],
    /// Number of Xbox BCPack requests rejected with `E_NOTIMPL` due to missing runtime tables
    /// per mode.
    pub bcpack_missing_tables: [u64; DSTORAGE_BCPACK_MODE_COUNT],
    /// Count of distinct BCPack destination virtual pages / first PFNs observed across all
    /// non-zero BCPack modes (bounded by [`DSTORAGE_BCPACK_DISTINCT_DST_CAP`]).
    pub bcpack_distinct_dst_count: u64,
    /// `true` once distinct BCPack destination tracking exceeded
    /// [`DSTORAGE_BCPACK_DISTINCT_DST_CAP`] and stopped recording new keys.
    pub distinct_dst_saturated: bool,
}

pub(super) static TELEMETRY_STATUS_ENQUEUED: AtomicU64 = AtomicU64::new(0);
pub(super) static TELEMETRY_STATUS_COMPLETED_OK: AtomicU64 = AtomicU64::new(0);
pub(super) static TELEMETRY_STATUS_COMPLETED_ERR: AtomicU64 = AtomicU64::new(0);
pub(super) static TELEMETRY_EVENT_ENQUEUED: AtomicU64 = AtomicU64::new(0);
pub(super) static TELEMETRY_EVENT_SIGNALED: AtomicU64 = AtomicU64::new(0);
pub(super) static TELEMETRY_EVENT_FAILED: AtomicU64 = AtomicU64::new(0);
pub(super) static TELEMETRY_SIGNAL_ENQUEUED: AtomicU64 = AtomicU64::new(0);
pub(super) static TELEMETRY_SIGNAL_SIGNALED: AtomicU64 = AtomicU64::new(0);
pub(super) static TELEMETRY_SIGNAL_FAILED: AtomicU64 = AtomicU64::new(0);
pub(super) static TELEMETRY_BCPACK_REQUESTS: [AtomicU64; DSTORAGE_BCPACK_MODE_COUNT] =
    [const { AtomicU64::new(0) }; DSTORAGE_BCPACK_MODE_COUNT];
pub(super) static TELEMETRY_BCPACK_DST_BYTES: [AtomicU64; DSTORAGE_BCPACK_MODE_COUNT] =
    [const { AtomicU64::new(0) }; DSTORAGE_BCPACK_MODE_COUNT];
pub(super) static TELEMETRY_BCPACK_DST_PHYS_REQUESTS: [AtomicU64; DSTORAGE_BCPACK_MODE_COUNT] =
    [const { AtomicU64::new(0) }; DSTORAGE_BCPACK_MODE_COUNT];
pub(super) static TELEMETRY_BCPACK_COMPLETED: [AtomicU64; DSTORAGE_BCPACK_MODE_COUNT] =
    [const { AtomicU64::new(0) }; DSTORAGE_BCPACK_MODE_COUNT];
pub(super) static TELEMETRY_BCPACK_FAILED: [AtomicU64; DSTORAGE_BCPACK_MODE_COUNT] =
    [const { AtomicU64::new(0) }; DSTORAGE_BCPACK_MODE_COUNT];
pub(super) static TELEMETRY_BCPACK_MISSING_TABLES: [AtomicU64; DSTORAGE_BCPACK_MODE_COUNT] =
    [const { AtomicU64::new(0) }; DSTORAGE_BCPACK_MODE_COUNT];
pub(super) static TELEMETRY_BCPACK_DST_SATURATED: AtomicBool = AtomicBool::new(false);
pub(super) static TELEMETRY_BCPACK_DISTINCT_DST: OnceLock<Mutex<DistinctDstTracker>> =
    OnceLock::new();

pub(super) struct DistinctDstTracker {
    seen: HashSet<u64>,
    cap: usize,
    saturated: bool,
}

impl DistinctDstTracker {
    pub(super) fn with_cap(cap: usize) -> Self {
        Self {
            seen: HashSet::new(),
            cap,
            saturated: false,
        }
    }

    /// Record a destination key; returns `true` when the tracker is saturated.
    pub(super) fn record(&mut self, key: u64) -> bool {
        if self.saturated {
            return true;
        }
        if self.seen.contains(&key) {
            return false;
        }
        if self.seen.len() >= self.cap {
            self.saturated = true;
            return true;
        }
        self.seen.insert(key);
        false
    }

    pub(super) fn count_and_saturated(&self) -> (u64, bool) {
        (self.seen.len() as u64, self.saturated)
    }

    #[cfg(test)]
    pub(super) fn clear(&mut self) {
        self.seen.clear();
        self.saturated = false;
    }
}

fn record_bcpack_distinct_dst(key: u64) {
    if TELEMETRY_BCPACK_DST_SATURATED.load(Ordering::Relaxed) {
        return;
    }
    let tracker = TELEMETRY_BCPACK_DISTINCT_DST.get_or_init(|| {
        Mutex::new(DistinctDstTracker::with_cap(
            DSTORAGE_BCPACK_DISTINCT_DST_CAP,
        ))
    });
    let mut guard = tracker.lock().unwrap_or_else(|e| e.into_inner());
    if guard.record(key) {
        TELEMETRY_BCPACK_DST_SATURATED.store(true, Ordering::Relaxed);
    }
}

fn capture_bcpack_dst_key(req: &DStorageRequestXbox) -> Option<u64> {
    if req.options.destination_is_physical_pages() {
        // SAFETY: `destination.pages` is active when `destination_is_physical_pages()` is set.
        let pages = unsafe { req.destination.pages };
        if pages.destination_page_array.is_null() || req.destination_size == 0 {
            return None;
        }
        let arr_addr = pages.destination_page_array as usize;
        let entry_bytes = std::mem::size_of::<usize>();
        let _pin = if let Some(ctx) = KernelContext::current() {
            if let Some(pin) = ctx.pin_virtual_range(arr_addr, entry_bytes) {
                Some(pin)
            } else if range_touches_tracked_virtual_allocation(&ctx, arr_addr, entry_bytes) {
                // Tracked guest memory that is uncommitted or inaccessible: fail closed.
                return None;
            } else {
                // Untracked host/test slice (same trust model as `queue_enqueue_request_xbox`).
                None
            }
        } else {
            None
        };
        // SAFETY: `destination_page_array` is non-null, `destination_size > 0`, and either
        // pinned in tracked guest memory or an untracked host slice.
        let first_pfn = unsafe { std::ptr::read_unaligned(pages.destination_page_array) as u64 };
        Some(BCPACK_DST_KEY_PHYS_BIT | (first_pfn & !BCPACK_DST_KEY_PHYS_BIT))
    } else {
        // SAFETY: `destination.destination` is active when `!destination_is_physical_pages()`.
        let dst_ptr = unsafe { req.destination.destination };
        if dst_ptr.is_null() {
            return None;
        }
        let page = (dst_ptr as u64) >> 12;
        Some(page & !BCPACK_DST_KEY_PHYS_BIT)
    }
}

pub(super) fn record_bcpack_enqueue(req: &DStorageRequestXbox) {
    let mode = req.options.bcpack_mode() as usize;
    if mode == 0 || mode >= DSTORAGE_BCPACK_MODE_COUNT {
        return;
    }
    TELEMETRY_BCPACK_REQUESTS[mode].fetch_add(1, Ordering::Relaxed);
    TELEMETRY_BCPACK_DST_BYTES[mode].fetch_add(u64::from(req.destination_size), Ordering::Relaxed);
    if req.options.destination_is_physical_pages() {
        TELEMETRY_BCPACK_DST_PHYS_REQUESTS[mode].fetch_add(1, Ordering::Relaxed);
    }
    if let Some(key) = capture_bcpack_dst_key(req) {
        record_bcpack_distinct_dst(key);
    }
}

pub(super) fn record_bcpack_outcome(mode_raw: u8, res: &DStorageRequestResult) {
    let mode = mode_raw as usize;
    if mode == 0 || mode >= DSTORAGE_BCPACK_MODE_COUNT {
        return;
    }
    if res.hr == S_OK {
        TELEMETRY_BCPACK_COMPLETED[mode].fetch_add(1, Ordering::Relaxed);
    } else if res.reason == "bcpack_missing_tables" {
        TELEMETRY_BCPACK_MISSING_TABLES[mode].fetch_add(1, Ordering::Relaxed);
    } else {
        TELEMETRY_BCPACK_FAILED[mode].fetch_add(1, Ordering::Relaxed);
    }
}

fn build_dstorage_telemetry_snapshot(
    failed_requests: super::failures::DStorageFailedRequests,
    bcpack_distinct_dst_count: u64,
    distinct_dst_saturated: bool,
) -> DStorageTelemetrySnapshot {
    let mut bcpack_requests = [0u64; DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_dst_bytes = [0u64; DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_dst_phys_requests = [0u64; DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_completed = [0u64; DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_failed = [0u64; DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_missing_tables = [0u64; DSTORAGE_BCPACK_MODE_COUNT];
    for mode in 0..DSTORAGE_BCPACK_MODE_COUNT {
        bcpack_requests[mode] = TELEMETRY_BCPACK_REQUESTS[mode].load(Ordering::Relaxed);
        bcpack_dst_bytes[mode] = TELEMETRY_BCPACK_DST_BYTES[mode].load(Ordering::Relaxed);
        bcpack_dst_phys_requests[mode] =
            TELEMETRY_BCPACK_DST_PHYS_REQUESTS[mode].load(Ordering::Relaxed);
        bcpack_completed[mode] = TELEMETRY_BCPACK_COMPLETED[mode].load(Ordering::Relaxed);
        bcpack_failed[mode] = TELEMETRY_BCPACK_FAILED[mode].load(Ordering::Relaxed);
        bcpack_missing_tables[mode] = TELEMETRY_BCPACK_MISSING_TABLES[mode].load(Ordering::Relaxed);
    }
    DStorageTelemetrySnapshot {
        status_enqueued: TELEMETRY_STATUS_ENQUEUED.load(Ordering::Relaxed),
        status_completed_ok: TELEMETRY_STATUS_COMPLETED_OK.load(Ordering::Relaxed),
        status_completed_err: TELEMETRY_STATUS_COMPLETED_ERR.load(Ordering::Relaxed),
        failed_requests,
        page_lists: super::page_lists::counts(),
        event_enqueued: TELEMETRY_EVENT_ENQUEUED.load(Ordering::Relaxed),
        event_signaled: TELEMETRY_EVENT_SIGNALED.load(Ordering::Relaxed),
        event_failed: TELEMETRY_EVENT_FAILED.load(Ordering::Relaxed),
        signal_enqueued: TELEMETRY_SIGNAL_ENQUEUED.load(Ordering::Relaxed),
        signal_signaled: TELEMETRY_SIGNAL_SIGNALED.load(Ordering::Relaxed),
        signal_failed: TELEMETRY_SIGNAL_FAILED.load(Ordering::Relaxed),
        bcpack_requests,
        bcpack_dst_bytes,
        bcpack_dst_phys_requests,
        bcpack_completed,
        bcpack_failed,
        bcpack_missing_tables,
        bcpack_distinct_dst_count,
        distinct_dst_saturated,
    }
}

/// Capture a process-wide snapshot of DirectStorage completion and BCPack telemetry counters.
#[must_use]
pub fn dstorage_telemetry_snapshot() -> DStorageTelemetrySnapshot {
    let (bcpack_distinct_dst_count, distinct_dst_saturated) =
        if let Some(tracker) = TELEMETRY_BCPACK_DISTINCT_DST.get() {
            let guard = tracker.lock().unwrap_or_else(|e| e.into_inner());
            guard.count_and_saturated()
        } else {
            (0, false)
        };
    build_dstorage_telemetry_snapshot(
        super::failures::failed_requests(),
        bcpack_distinct_dst_count,
        distinct_dst_saturated,
    )
}

/// Non-blocking variant of [`dstorage_telemetry_snapshot`].
///
/// Returns `None` immediately when either the BCPack distinct-destination tracker mutex or the
/// failure-counts mutex is currently held.
#[must_use]
pub fn try_dstorage_telemetry_snapshot() -> Option<DStorageTelemetrySnapshot> {
    let (bcpack_distinct_dst_count, distinct_dst_saturated) =
        if let Some(tracker) = TELEMETRY_BCPACK_DISTINCT_DST.get() {
            let guard = match tracker.try_lock() {
                Ok(guard) => guard,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => return None,
            };
            guard.count_and_saturated()
        } else {
            (0, false)
        };
    let failed_requests = super::failures::try_failed_requests()?;
    Some(build_dstorage_telemetry_snapshot(
        failed_requests,
        bcpack_distinct_dst_count,
        distinct_dst_saturated,
    ))
}

/// Format a sanitized, single-line diagnostic summary of a [`DStorageTelemetrySnapshot`].
///
/// Only aggregate counters are included; no addresses, PFNs, or paths are ever emitted.
#[must_use]
pub fn format_dstorage_telemetry_summary(snap: &DStorageTelemetrySnapshot) -> String {
    use std::fmt::Write;

    let mut total_bcpack_reqs = 0u64;
    let mut total_bcpack_bytes = 0u64;
    let mut total_bcpack_phys = 0u64;
    for mode in 1..DSTORAGE_BCPACK_MODE_COUNT {
        total_bcpack_reqs = total_bcpack_reqs.saturating_add(snap.bcpack_requests[mode]);
        total_bcpack_bytes = total_bcpack_bytes.saturating_add(snap.bcpack_dst_bytes[mode]);
        total_bcpack_phys = total_bcpack_phys.saturating_add(snap.bcpack_dst_phys_requests[mode]);
    }

    let mut out = format!(
        "dstorage: status(enq={}, ok={}, err={}){} event(enq={}, ok={}, fail={}) signal(enq={}, ok={}, fail={}) bcpack(reqs={total_bcpack_reqs}, bytes={total_bcpack_bytes}, phys={total_bcpack_phys}, distinct_dst={}, saturated={}, modes=[",
        snap.status_enqueued,
        snap.status_completed_ok,
        snap.status_completed_err,
        snap.failed_requests.status_text(),
        snap.event_enqueued,
        snap.event_signaled,
        snap.event_failed,
        snap.signal_enqueued,
        snap.signal_signaled,
        snap.signal_failed,
        snap.bcpack_distinct_dst_count,
        snap.distinct_dst_saturated,
    );
    let mut first = true;
    for mode in 1..DSTORAGE_BCPACK_MODE_COUNT {
        let reqs = snap.bcpack_requests[mode];
        let ok = snap.bcpack_completed[mode];
        let fail = snap.bcpack_failed[mode];
        let missing = snap.bcpack_missing_tables[mode];
        if reqs == 0 && ok == 0 && fail == 0 && missing == 0 {
            continue;
        }
        if !first {
            out.push_str(", ");
        }
        first = false;
        let _ = write!(
            out,
            "m{mode}:{reqs}/{}B/phys={}/ok={ok}/fail={fail}/no_tbl={missing}",
            snap.bcpack_dst_bytes[mode], snap.bcpack_dst_phys_requests[mode]
        );
    }
    out.push_str("])");
    out.push_str(&snap.page_lists.status_text());
    out
}

/// Decompression kind attributed by [`DStoragePhaseTimers`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DStorageDecompressKind {
    /// Xbox DirectStorage zlib (`flate2`) decompression.
    Zlib,
    /// Xbox DirectStorage BCPack texture decompression.
    BcPack,
}

/// Read-only snapshot of one bounded DirectStorage phase timer (`count`, cumulative and max us).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DStoragePhaseTimerSnapshot {
    /// Number of recorded samples.
    pub count: u64,
    /// Cumulative elapsed duration in microseconds (converted from nanosecond accumulators).
    pub total_us: u64,
    /// Maximum single-sample duration in microseconds.
    pub max_us: u64,
}

impl DStoragePhaseTimerSnapshot {
    /// Component-wise delta against `baseline`.
    ///
    /// `count` and `total_us` use saturating subtraction; `max_us` is reported when it strictly
    /// exceeded `baseline.max_us`, or `0` otherwise.
    #[must_use]
    pub const fn saturating_sub(self, baseline: Self) -> Self {
        Self {
            count: self.count.saturating_sub(baseline.count),
            total_us: self.total_us.saturating_sub(baseline.total_us),
            max_us: if self.max_us > baseline.max_us {
                self.max_us
            } else {
                0
            },
        }
    }
}

/// Read-only snapshot of bounded DirectStorage phase timers and peak queue depth.
///
/// Contains aggregate timings and queue depth only; never exposes addresses, PFNs, or paths.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DStoragePhaseTimersSnapshot {
    /// `Submit` contiguous request-segment execution duration.
    pub submit_segment: DStoragePhaseTimerSnapshot,
    /// Zlib decompression duration (`count`, cumulative and max microseconds).
    pub decompress_zlib: DStoragePhaseTimerSnapshot,
    /// BCPack decompression duration (`count`, cumulative and max microseconds).
    pub decompress_bcpack: DStoragePhaseTimerSnapshot,
    /// Peak pending queue depth observed across DirectStorage queues.
    pub peak_queue_depth: u64,
    /// Submit-to-completion latency from `Submit()` entry until barrier/batch completion.
    pub submit_to_completion: DStoragePhaseTimerSnapshot,
}

impl DStoragePhaseTimersSnapshot {
    /// Component-wise delta against `baseline`.
    #[must_use]
    pub const fn saturating_sub(self, baseline: Self) -> Self {
        Self {
            submit_segment: self.submit_segment.saturating_sub(baseline.submit_segment),
            decompress_zlib: self
                .decompress_zlib
                .saturating_sub(baseline.decompress_zlib),
            decompress_bcpack: self
                .decompress_bcpack
                .saturating_sub(baseline.decompress_bcpack),
            peak_queue_depth: if self.peak_queue_depth > baseline.peak_queue_depth {
                self.peak_queue_depth
            } else {
                0
            },
            submit_to_completion: self
                .submit_to_completion
                .saturating_sub(baseline.submit_to_completion),
        }
    }
}

#[derive(Debug, Default)]
struct AtomicPhaseTimerNs {
    count: AtomicU64,
    total_ns: AtomicU64,
    max_ns: AtomicU64,
}

impl AtomicPhaseTimerNs {
    const fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            total_ns: AtomicU64::new(0),
            max_ns: AtomicU64::new(0),
        }
    }

    #[inline]
    fn record_ns(&self, ns: u64) {
        self.count.fetch_add(1, Ordering::Relaxed);
        self.total_ns.fetch_add(ns, Ordering::Relaxed);
        self.max_ns.fetch_max(ns, Ordering::Relaxed);
    }

    #[inline]
    fn snapshot(&self) -> DStoragePhaseTimerSnapshot {
        DStoragePhaseTimerSnapshot {
            count: self.count.load(Ordering::Acquire),
            total_us: self.total_ns.load(Ordering::Acquire) / 1_000,
            max_us: self.max_ns.load(Ordering::Acquire) / 1_000,
        }
    }

    #[inline]
    fn reset_max(&self) {
        self.max_ns.store(0, Ordering::Release);
    }

    #[inline]
    fn reset(&self) {
        self.count.store(0, Ordering::Release);
        self.total_ns.store(0, Ordering::Release);
        self.max_ns.store(0, Ordering::Release);
    }
}

/// Lock-free, O(1) bounded DirectStorage phase timers backed by atomic `u64` nanosecond
/// accumulators and `fetch_max` high-water marks.
#[derive(Debug, Default)]
pub struct DStoragePhaseTimers {
    submit_segment: AtomicPhaseTimerNs,
    decompress_zlib: AtomicPhaseTimerNs,
    decompress_bcpack: AtomicPhaseTimerNs,
    peak_queue_depth: AtomicU64,
    submit_to_completion: AtomicPhaseTimerNs,
}

impl DStoragePhaseTimers {
    /// Construct a zero-initialized DirectStorage phase timer set.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            submit_segment: AtomicPhaseTimerNs::new(),
            decompress_zlib: AtomicPhaseTimerNs::new(),
            decompress_bcpack: AtomicPhaseTimerNs::new(),
            peak_queue_depth: AtomicU64::new(0),
            submit_to_completion: AtomicPhaseTimerNs::new(),
        }
    }

    /// Record one `Submit` request-segment execution duration in nanoseconds.
    #[inline]
    pub fn record_submit_segment_ns(&self, ns: u64) {
        self.submit_segment.record_ns(ns);
    }

    /// Record one decompression duration in nanoseconds for `kind`.
    #[inline]
    pub fn record_decompress_ns(&self, kind: DStorageDecompressKind, ns: u64) {
        match kind {
            DStorageDecompressKind::Zlib => self.decompress_zlib.record_ns(ns),
            DStorageDecompressKind::BcPack => self.decompress_bcpack.record_ns(ns),
        }
    }

    /// Update peak observed pending queue depth via lock-free `fetch_max`.
    #[inline]
    pub fn record_queue_depth(&self, depth: u64) {
        self.peak_queue_depth.fetch_max(depth, Ordering::Relaxed);
    }

    /// Record one submit-to-completion latency sample in nanoseconds.
    #[inline]
    pub fn record_submit_to_completion_ns(&self, ns: u64) {
        self.submit_to_completion.record_ns(ns);
    }

    /// Capture a read-only snapshot of all DirectStorage phase timers.
    #[must_use]
    pub fn snapshot(&self) -> DStoragePhaseTimersSnapshot {
        DStoragePhaseTimersSnapshot {
            submit_segment: self.submit_segment.snapshot(),
            decompress_zlib: self.decompress_zlib.snapshot(),
            decompress_bcpack: self.decompress_bcpack.snapshot(),
            peak_queue_depth: self.peak_queue_depth.load(Ordering::Acquire),
            submit_to_completion: self.submit_to_completion.snapshot(),
        }
    }

    /// Begin a new measurement session by clearing high-water marks (`max_us` and
    /// `peak_queue_depth`) while keeping cumulative `count`/`total_ns` monotonic, and return the
    /// session baseline snapshot (whose high-water fields are `0`).
    ///
    /// Repeat sessions in the same process therefore report their own session high-water marks via
    /// `after.saturating_sub(baseline)` even when below a prior session's peak.
    #[must_use]
    pub fn begin_session(&self) -> DStoragePhaseTimersSnapshot {
        self.submit_segment.reset_max();
        self.decompress_zlib.reset_max();
        self.decompress_bcpack.reset_max();
        self.peak_queue_depth.store(0, Ordering::Release);
        self.submit_to_completion.reset_max();
        let mut baseline = self.snapshot();
        baseline.submit_segment.max_us = 0;
        baseline.decompress_zlib.max_us = 0;
        baseline.decompress_bcpack.max_us = 0;
        baseline.peak_queue_depth = 0;
        baseline.submit_to_completion.max_us = 0;
        baseline
    }

    /// Reset all phase timers and peak queue depth to zero.
    pub fn reset(&self) {
        self.submit_segment.reset();
        self.decompress_zlib.reset();
        self.decompress_bcpack.reset();
        self.peak_queue_depth.store(0, Ordering::Release);
        self.submit_to_completion.reset();
    }
}

static DSTORAGE_PHASE_TIMERS: DStoragePhaseTimers = DStoragePhaseTimers::new();

/// Access the process-global [`DStoragePhaseTimers`] accumulators.
#[must_use]
pub fn dstorage_phase_timers() -> &'static DStoragePhaseTimers {
    &DSTORAGE_PHASE_TIMERS
}

/// Capture a read-only snapshot of the process-global DirectStorage phase timers.
#[must_use]
pub fn dstorage_phase_timers_snapshot() -> DStoragePhaseTimersSnapshot {
    DSTORAGE_PHASE_TIMERS.snapshot()
}

/// Begin a new measurement session on the process-global DirectStorage phase timers by clearing
/// high-water marks (`max_us` and `peak_queue_depth`) and returning the session baseline.
#[must_use]
pub fn begin_dstorage_phase_timers_session() -> DStoragePhaseTimersSnapshot {
    DSTORAGE_PHASE_TIMERS.begin_session()
}

/// Reset the process-global DirectStorage phase timers to zero.
pub fn reset_dstorage_phase_timers() {
    DSTORAGE_PHASE_TIMERS.reset();
}

#[inline]
fn duration_to_ns(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

#[inline]
pub(super) fn record_submit_segment_duration(d: Duration) {
    DSTORAGE_PHASE_TIMERS.record_submit_segment_ns(duration_to_ns(d));
}

#[inline]
pub(super) fn record_decompress_duration(kind: DStorageDecompressKind, d: Duration) {
    DSTORAGE_PHASE_TIMERS.record_decompress_ns(kind, duration_to_ns(d));
}

#[inline]
pub(super) fn record_queue_depth(depth: u64) {
    DSTORAGE_PHASE_TIMERS.record_queue_depth(depth);
}

#[inline]
pub(super) fn record_submit_to_completion_duration(d: Duration) {
    DSTORAGE_PHASE_TIMERS.record_submit_to_completion_ns(duration_to_ns(d));
}
