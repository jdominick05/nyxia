//! Bounded privacy-safe `DeviceLost` diagnostic ring and ownership telemetry for `ShadowArena`
//! (`#1064`, `#1066`, `#1072`, `#1075`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// Hard cap on recent RT compute dispatches and shadow-redirected copy plans retained for
/// one-shot `DeviceLost` diagnostics (`#1064`).
pub(crate) const SHADOW_DIAG_RING_CAP: usize = 8;

/// Snapshot of internal `#1066` range-ownership telemetry counters on `ShadowArenaOwner`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowOwnershipTelemetry {
    /// Total range promotions (`Guest -> Shadow`) that changed ownership.
    pub promotions: u64,
    /// Total in-band `ReadModifyWrite` gap copy spans emitted (`guest slab -> shadow chunks`).
    pub gap_copies: u64,
    /// Total explicit API CPU-write invalidations (`Shadow -> Guest`) that changed ownership.
    pub cpu_invalidations: u64,
    /// Total 4 KiB pages invalidated via coherent zero-copy guest-RAM hash reconciliation.
    pub coherent_page_invalidations: u64,
}

/// Privacy-safe POD summary of one recent RT/shadow compute dispatch retained in the bounded
/// `DeviceLost` diagnostic ring (`#1064`). Only populated when `ShadowArena` mode is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShadowRtDispatchDiagEntry {
    /// Leading 8 bytes of the compute PSO BLAKE3 digest (formatted as 16 lowercase hex chars).
    pub(crate) pso_hash_prefix: [u8; 8],
    /// Static pass classification (`"rt_va_builder"`, `"rt_bvh_traversal"`, or `"shadow_psb"`).
    pub(crate) kind: &'static str,
    /// Recorded dispatch grid `[gx, gy, gz]`.
    pub(crate) grid: [u32; 3],
    /// Count of live shadowed slabs in `ShadowArenaOwner` at dispatch time.
    pub(crate) shadow_slabs: u32,
}

/// Privacy-safe POD summary of one recent shadow-redirected `CopyBuffer` plan retained in the
/// bounded `DeviceLost` diagnostic ring (`#1064`). Only populated when `ShadowArena` mode is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShadowCopyPlanDiagEntry {
    pub(crate) src_off: u64,
    pub(crate) dst_off: u64,
    pub(crate) len: u64,
    pub(crate) src_shadowed: bool,
    pub(crate) src_guest_fallback: bool,
    pub(crate) dst_shadowed: bool,
    pub(crate) sub_copies: u32,
}

/// Plain-data snapshot of the bounded `DeviceLost` shadow diagnostic ring (`#1064`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ShadowDiagRingSnapshot {
    pub(crate) rt_dispatches: Vec<ShadowRtDispatchDiagEntry>,
    pub(crate) shadow_copies: Vec<ShadowCopyPlanDiagEntry>,
}

#[derive(Default)]
struct ShadowDiagRing {
    rt_dispatches: VecDeque<ShadowRtDispatchDiagEntry>,
    shadow_copies: VecDeque<ShadowCopyPlanDiagEntry>,
}

static SHADOW_DIAG_RING: OnceLock<Mutex<ShadowDiagRing>> = OnceLock::new();
static SHADOW_DIAG_RING_TOUCHED: AtomicBool = AtomicBool::new(false);

/// Lock-free check returning `true` when at least one RT dispatch or shadow copy plan has been
/// recorded in the `ShadowArena` `DeviceLost` diagnostic ring (`#1064`).
#[inline]
pub(crate) fn has_shadow_diag_ring_entries() -> bool {
    SHADOW_DIAG_RING_TOUCHED.load(Ordering::Acquire)
}

fn shadow_diag_ring() -> &'static Mutex<ShadowDiagRing> {
    SHADOW_DIAG_RING.get_or_init(|| {
        Mutex::new(ShadowDiagRing {
            rt_dispatches: VecDeque::with_capacity(SHADOW_DIAG_RING_CAP),
            shadow_copies: VecDeque::with_capacity(SHADOW_DIAG_RING_CAP),
        })
    })
}

/// Record one recent RT/shadow compute dispatch in the bounded `DeviceLost` diagnostic ring
/// (`#1064`). Callers must invoke this strictly when `ShadowArena` mode is active.
pub(crate) fn record_shadow_rt_dispatch_diag(
    shader_digest: Option<[u8; 32]>,
    kind: &'static str,
    grid: [u32; 3],
    shadow_slabs: usize,
) {
    let mut pso_hash_prefix = [0u8; 8];
    if let Some(digest) = shader_digest {
        pso_hash_prefix.copy_from_slice(&digest[..8]);
    }
    let entry = ShadowRtDispatchDiagEntry {
        pso_hash_prefix,
        kind,
        grid,
        shadow_slabs: u32::try_from(shadow_slabs).unwrap_or(u32::MAX),
    };
    let mut ring = shadow_diag_ring().lock().unwrap_or_else(|p| p.into_inner());
    if ring.rt_dispatches.len() >= SHADOW_DIAG_RING_CAP {
        ring.rt_dispatches.pop_front();
    }
    ring.rt_dispatches.push_back(entry);
    SHADOW_DIAG_RING_TOUCHED.store(true, Ordering::Release);
}

/// Record one shadow-redirected `CopyBuffer` plan in the bounded `DeviceLost` diagnostic ring
/// (`#1064`). Invoked strictly from `emit_shadow_aware_buffer_copy` when `ShadowArena` mode is
/// active and the copy redirected `src` and/or `dst`.
pub(crate) fn record_shadow_copy_plan_diag(entry: ShadowCopyPlanDiagEntry) {
    let mut ring = shadow_diag_ring().lock().unwrap_or_else(|p| p.into_inner());
    if ring.shadow_copies.len() >= SHADOW_DIAG_RING_CAP {
        ring.shadow_copies.pop_front();
    }
    ring.shadow_copies.push_back(entry);
    SHADOW_DIAG_RING_TOUCHED.store(true, Ordering::Release);
}

/// Snapshot the bounded `DeviceLost` shadow diagnostic ring without allocating if never touched.
#[must_use]
pub(crate) fn snapshot_shadow_diag_ring() -> ShadowDiagRingSnapshot {
    let Some(cell) = SHADOW_DIAG_RING.get() else {
        return ShadowDiagRingSnapshot::default();
    };
    let ring = cell.lock().unwrap_or_else(|p| p.into_inner());
    ShadowDiagRingSnapshot {
        rt_dispatches: ring.rt_dispatches.iter().copied().collect(),
        shadow_copies: ring.shadow_copies.iter().copied().collect(),
    }
}

#[cfg(test)]
pub(crate) fn clear_shadow_diag_ring_for_test() {
    SHADOW_DIAG_RING_TOUCHED.store(false, Ordering::Release);
    if let Some(cell) = SHADOW_DIAG_RING.get() {
        let mut ring = cell.lock().unwrap_or_else(|p| p.into_inner());
        ring.rt_dispatches.clear();
        ring.shadow_copies.clear();
    }
}
