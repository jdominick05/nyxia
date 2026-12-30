use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// Privacy-safe summary of one invoked Xbox command-list discovery slot (`60..=255`).
///
/// Intentionally contains ONLY `slot` and `calls` — never raw `first_caller` or `first_args`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct XboxExtSlotSummary {
    /// Vtable slot index in `60..=255`.
    pub(crate) slot: u32,
    /// Number of discovery stub invocations recorded for this slot during the probe.
    pub(crate) calls: u64,
}

/// Per-mode DirectStorage BCPack telemetry counters for one non-zero `BcpackMode` (`1..=15`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DStorageBcPackModeSummary {
    /// 4-bit Xbox DirectStorage `BcpackMode` (`1..=15`; mode `0` is never emitted).
    pub(crate) mode: u8,
    /// Number of Xbox requests enqueued with this BCPack mode.
    pub(crate) requests: u64,
    /// Total destination bytes requested with this BCPack mode.
    pub(crate) dst_bytes: u64,
    /// Number of physical-page-destination Xbox requests with this BCPack mode.
    pub(crate) dst_phys_requests: u64,
}

/// Privacy-safe summary of DirectStorage completion-mechanism and BCPack telemetry.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DStorageSummary {
    /// Total `EnqueueStatus` operations accepted into queues.
    pub(crate) status_enqueued: u64,
    /// Total status array completions recorded with a success `HRESULT` (`>= 0`).
    pub(crate) status_completed_ok: u64,
    /// Total status array completions recorded with a failure `HRESULT` (`< 0`) or invalid slot.
    pub(crate) status_completed_err: u64,
    /// Total `EnqueueSetEvent` operations accepted into queues.
    pub(crate) event_enqueued: u64,
    /// Total queued event notifications successfully signaled during `Submit`.
    pub(crate) event_signaled: u64,
    /// Total queued event notifications that failed during `Submit`.
    pub(crate) event_failed: u64,
    /// Total `EnqueueSignal` operations accepted into queues.
    pub(crate) signal_enqueued: u64,
    /// Total queued `ID3D12Fence::Signal` invocations that returned a success `HRESULT` (`>= 0`).
    pub(crate) signal_signaled: u64,
    /// Total queued `ID3D12Fence::Signal` invocations that failed.
    pub(crate) signal_failed: u64,
    /// Count of distinct BCPack destination pages observed across all non-zero BCPack modes.
    pub(crate) bcpack_distinct_destinations: u64,
    /// Whether distinct BCPack destination tracking reached saturation.
    pub(crate) bcpack_distinct_destinations_saturated: bool,
    /// Non-zero per-mode BCPack counters (`mode >= 1` only, sorted ascending by `mode`).
    #[serde(default)]
    pub(crate) bcpack_modes: Vec<DStorageBcPackModeSummary>,
}

impl DStorageSummary {
    /// Construct a privacy-safe DirectStorage summary from a snapshot (or delta snapshot).
    ///
    /// Omits mode `0` (no BCPack) and any mode with zero requests.
    pub(crate) fn from_snapshot(snap: &nyxia_hle::dstorage::DStorageTelemetrySnapshot) -> Self {
        let mut bcpack_modes = Vec::new();
        for mode in 1..nyxia_hle::dstorage::DSTORAGE_BCPACK_MODE_COUNT {
            let requests = snap.bcpack_requests[mode];
            if requests == 0 {
                continue;
            }
            bcpack_modes.push(DStorageBcPackModeSummary {
                mode: mode as u8,
                requests,
                dst_bytes: snap.bcpack_dst_bytes[mode],
                dst_phys_requests: snap.bcpack_dst_phys_requests[mode],
            });
        }
        Self {
            status_enqueued: snap.status_enqueued,
            status_completed_ok: snap.status_completed_ok,
            status_completed_err: snap.status_completed_err,
            event_enqueued: snap.event_enqueued,
            event_signaled: snap.event_signaled,
            event_failed: snap.event_failed,
            signal_enqueued: snap.signal_enqueued,
            signal_signaled: snap.signal_signaled,
            signal_failed: snap.signal_failed,
            bcpack_distinct_destinations: snap.bcpack_distinct_dst_count,
            bcpack_distinct_destinations_saturated: snap.distinct_dst_saturated,
            bcpack_modes,
        }
    }
}

/// Compute component-wise saturating delta between two `DStorageTelemetrySnapshot` values.
///
/// Mode `0` is always zeroed. `distinct_dst_saturated` is preserved when `after` is saturated
/// and either `before` was not saturated or this delta observed at least one BCPack request.
pub(crate) fn dstorage_telemetry_delta(
    after: &nyxia_hle::dstorage::DStorageTelemetrySnapshot,
    before: &nyxia_hle::dstorage::DStorageTelemetrySnapshot,
) -> nyxia_hle::dstorage::DStorageTelemetrySnapshot {
    let mut bcpack_requests = [0u64; nyxia_hle::dstorage::DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_dst_bytes = [0u64; nyxia_hle::dstorage::DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_dst_phys_requests = [0u64; nyxia_hle::dstorage::DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_completed = [0u64; nyxia_hle::dstorage::DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_failed = [0u64; nyxia_hle::dstorage::DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_missing_tables = [0u64; nyxia_hle::dstorage::DSTORAGE_BCPACK_MODE_COUNT];
    let mut any_delta_bcpack = false;
    for mode in 1..nyxia_hle::dstorage::DSTORAGE_BCPACK_MODE_COUNT {
        bcpack_requests[mode] =
            after.bcpack_requests[mode].saturating_sub(before.bcpack_requests[mode]);
        bcpack_dst_bytes[mode] =
            after.bcpack_dst_bytes[mode].saturating_sub(before.bcpack_dst_bytes[mode]);
        bcpack_dst_phys_requests[mode] = after.bcpack_dst_phys_requests[mode]
            .saturating_sub(before.bcpack_dst_phys_requests[mode]);
        bcpack_completed[mode] =
            after.bcpack_completed[mode].saturating_sub(before.bcpack_completed[mode]);
        bcpack_failed[mode] = after.bcpack_failed[mode].saturating_sub(before.bcpack_failed[mode]);
        bcpack_missing_tables[mode] =
            after.bcpack_missing_tables[mode].saturating_sub(before.bcpack_missing_tables[mode]);
        if bcpack_requests[mode] > 0
            || bcpack_dst_bytes[mode] > 0
            || bcpack_dst_phys_requests[mode] > 0
            || bcpack_completed[mode] > 0
            || bcpack_failed[mode] > 0
            || bcpack_missing_tables[mode] > 0
        {
            any_delta_bcpack = true;
        }
    }
    nyxia_hle::dstorage::DStorageTelemetrySnapshot {
        status_enqueued: after.status_enqueued.saturating_sub(before.status_enqueued),
        status_completed_ok: after
            .status_completed_ok
            .saturating_sub(before.status_completed_ok),
        status_completed_err: after
            .status_completed_err
            .saturating_sub(before.status_completed_err),
        failed_requests: after.failed_requests.since(&before.failed_requests),
        page_lists: after.page_lists.since(&before.page_lists),
        event_enqueued: after.event_enqueued.saturating_sub(before.event_enqueued),
        event_signaled: after.event_signaled.saturating_sub(before.event_signaled),
        event_failed: after.event_failed.saturating_sub(before.event_failed),
        signal_enqueued: after.signal_enqueued.saturating_sub(before.signal_enqueued),
        signal_signaled: after.signal_signaled.saturating_sub(before.signal_signaled),
        signal_failed: after.signal_failed.saturating_sub(before.signal_failed),
        bcpack_requests,
        bcpack_dst_bytes,
        bcpack_dst_phys_requests,
        bcpack_completed,
        bcpack_failed,
        bcpack_missing_tables,
        bcpack_distinct_dst_count: after
            .bcpack_distinct_dst_count
            .saturating_sub(before.bcpack_distinct_dst_count),
        distinct_dst_saturated: after.distinct_dst_saturated
            && (!before.distinct_dst_saturated || any_delta_bcpack),
    }
}

/// Compute per-slot saturating call-count delta against `before`, keeping only slots with
/// `calls > 0` sorted descending by `calls` then ascending by `slot`.
///
/// Retains raw `first_caller` and `first_args` from `after` strictly for local `stderr`
/// diagnostics; callers persisting JSON must pass the result through
/// [`xbox_ext_slot_summaries_from_stats`].
pub(crate) fn xbox_ext_slot_stats_delta(
    after: &[nyxia_d3d12::cmdlist::XboxExtSlotStat],
    before: &[nyxia_d3d12::cmdlist::XboxExtSlotStat],
) -> Vec<nyxia_d3d12::cmdlist::XboxExtSlotStat> {
    let before_counts: HashMap<u32, u64> = before.iter().map(|s| (s.slot, s.calls)).collect();
    let mut delta = Vec::new();
    for stat in after {
        let base = before_counts.get(&stat.slot).copied().unwrap_or(0);
        let calls = stat.calls.saturating_sub(base);
        if calls == 0 {
            continue;
        }
        delta.push(nyxia_d3d12::cmdlist::XboxExtSlotStat {
            slot: stat.slot,
            calls,
            first_caller: stat.first_caller,
            first_args: stat.first_args,
        });
    }
    delta.sort_unstable_by(|a, b| b.calls.cmp(&a.calls).then_with(|| a.slot.cmp(&b.slot)));
    delta
}

/// Sanitize raw `XboxExtSlotStat` entries into privacy-safe [`XboxExtSlotSummary`] records
/// (`slot` + `calls` only, omitting zero-call entries, sorted descending by `calls` then
/// ascending by `slot`).
pub(crate) fn xbox_ext_slot_summaries_from_stats(
    stats: &[nyxia_d3d12::cmdlist::XboxExtSlotStat],
) -> Vec<XboxExtSlotSummary> {
    let mut out: Vec<XboxExtSlotSummary> = stats
        .iter()
        .filter(|s| s.calls > 0)
        .map(|s| XboxExtSlotSummary {
            slot: s.slot,
            calls: s.calls,
        })
        .collect();
    out.sort_unstable_by(|a, b| b.calls.cmp(&a.calls).then_with(|| a.slot.cmp(&b.slot)));
    out
}
