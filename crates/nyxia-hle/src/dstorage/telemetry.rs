//! Process-wide DirectStorage completion and BCPack telemetry counters.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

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

/// Capture a process-wide snapshot of DirectStorage completion and BCPack telemetry counters.
#[must_use]
pub fn dstorage_telemetry_snapshot() -> DStorageTelemetrySnapshot {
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
    let (bcpack_distinct_dst_count, distinct_dst_saturated) =
        if let Some(tracker) = TELEMETRY_BCPACK_DISTINCT_DST.get() {
            let guard = tracker.lock().unwrap_or_else(|e| e.into_inner());
            guard.count_and_saturated()
        } else {
            (0, false)
        };
    DStorageTelemetrySnapshot {
        status_enqueued: TELEMETRY_STATUS_ENQUEUED.load(Ordering::Relaxed),
        status_completed_ok: TELEMETRY_STATUS_COMPLETED_OK.load(Ordering::Relaxed),
        status_completed_err: TELEMETRY_STATUS_COMPLETED_ERR.load(Ordering::Relaxed),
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
        "dstorage: status(enq={}, ok={}, err={}) event(enq={}, ok={}, fail={}) signal(enq={}, ok={}, fail={}) bcpack(reqs={total_bcpack_reqs}, bytes={total_bcpack_bytes}, phys={total_bcpack_phys}, distinct_dst={}, saturated={}, modes=[",
        snap.status_enqueued,
        snap.status_completed_ok,
        snap.status_completed_err,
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
    out
}
