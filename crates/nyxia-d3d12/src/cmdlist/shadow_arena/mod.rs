//! Device-scoped retained GPU-only shadow arena cache for diagnostic execution of
//! `#715`-guarded mutating compute dispatches targeting coarse host-imported UMA slabs (`#1015`,
//! `#1046`, `#1066`, `#1072`).
//!
//! # Range-Level CPU/GPU Ownership Contract (`#1066`, `#1072`)
//!
//! - Shadow chunk buffers (`MemoryClass::Device`) are allocated lazily on first promotion with an
//!   empty [`SlabOwnershipMap`] (`100%` [`RangeOwner::Guest`]) — no synchronous full-slab initial
//!   copy submission and no blocking fence wait.
//! - GPU writes promote only their target `[start, end)` range to [`RangeOwner::Shadow`] via
//!   [`ShadowArenaOwner::promote_range_to_shadow`]:
//!   - [`PromoteMode::ReadModifyWrite`] copies only unpromoted `Guest` gaps in-band (`guest slab ->
//!     shadow chunks`) with pre-copy and post-copy visibility barriers before promoting.
//!   - [`PromoteMode::FullOverwrite`] skips pre-copy (`CopyBuffer` dst, full `ClearUAV`) while
//!     still copying any `max_ranges` cap-merge gaps.
//! - Destinations named by a task buffer only after `Dispatch()` are promoted at
//!   `ExecuteCommandLists` by the submit-time scan (`#1157`), which replays the affected lists and
//!   bounds the shadow memory it allocates ([`MAX_SUBMIT_SCAN_SHADOW_BYTES`]).
//! - **Shadow writes are NEVER copied back to live guest CPU memory.**
//! - Explicit API CPU writes (`Unmap`, `GuestVaSync` / `ShadowBacking` upload flushes,
//!   `write_readback_bytes`, deferred `PendingGuestUmaCopy`) call
//!   [`ShadowArenaOwner::invalidate_cpu_range`] / [`ShadowArenaOwner::invalidate_cpu_va_range`],
//!   transitioning `[start, end)` back to [`RangeOwner::Guest`] and bumping `generation`.
//! - Coherent zero-copy UMA CPU writes are detected at submit / pre-dispatch VA-table sync via
//!   4 KiB guest-RAM page hashing over active `shadow_ranges` only
//!   ([`ShadowArenaOwner::reconcile_coherent_cpu_writes`]), splitting only modified 4 KiB pages
//!   back to [`RangeOwner::Guest`].
//! - Live GPU-visible descriptor heaps are **never** mutated in place via unsynchronized CPU
//!   `memcpy` (`host.write_descriptors`) during command-list recording (`#1072`).
//! - Eviction (automatically triggered on `BufferAddressRegistry::remove_by_id`), replacement,
//!   and device drop retire shadow chunk buffers strictly through the shared
//!   `DeferredBufferReaper` timeline (never destroying live GPU buffers synchronously).

mod copy_plan;
pub(in crate::cmdlist) mod deferred_scan;
mod diag;
mod late_write;
mod ledger;
mod owner;
mod ownership;
mod reconcile;
mod submit_scan;
mod walk;
#[cfg(test)]
mod walk_tests;
#[cfg(test)]
pub(crate) use walk_tests::large_slab_walk;

use std::time::Duration;

/// Hard cap on distinct admitted mutating shadow subranges retained for follow-up validation
/// (`#1016`).
pub const MAX_RECORDED_MUTATING_SHADOW_SUBRANGES: usize = 16;

/// Generous hard cap on coalesced `rt_va_builder` UAV subranges retained per device/session for
/// `tlas_builder_overlap` diagnostics (`#1118`).
pub const MAX_RECORDED_RT_BUILDER_SUBRANGES: usize = 4096;

/// Maximum byte length recorded per admitted mutating shadow subrange (`#1016`).
pub const MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES: u64 = 65_536;

/// Retained constant for API compatibility (`#1046`, `#1066`). Lazy shadow allocation performs no
/// synchronous initial-fill fence wait.
pub const DEFAULT_SHADOW_INITIAL_FILL_TIMEOUT: Duration = Duration::from_secs(5);

/// Page granularity (4 KiB) used for coherent zero-copy UMA CPU-write hash tracking (`#1066`).
pub const OWNERSHIP_HASH_PAGE_BYTES: u64 = 4096;

/// Defensive cap on coalesced [`ShadowRange`] entries retained per [`SlabOwnershipMap`] (`#1066`).
///
/// If ever exceeded, the two adjacent ranges with the smallest gap are merged so tracking memory
/// stays O(1) bounded.
pub const MAX_OWNERSHIP_RANGES: usize = 4096;

/// Defensive cap on tracked 4 KiB guest-RAM page hashes stored per single [`ShadowRange`]
/// (256 MiB per range) so unclamped giant promotions stay bounded in CPU time and memory.
pub const MAX_HASHED_PAGES_PER_RANGE: usize = 65_536;

/// Compatibility alias for [`MAX_OWNERSHIP_RANGES`].
pub const MAX_WRITTEN_INTERVALS: usize = MAX_OWNERSHIP_RANGES;

/// Retained compatibility constant (`#1062`, `#1064`; superseded by [`SlabOwnershipMap`] in `#1066`).
pub const MAX_WRITTEN_ANCHORS: usize = 4096;

/// Sentinel hash stored when a 4 KiB guest page was unreadable, uncommitted, or had no guest
/// virtual-allocation query wired at promotion time (`0` is never produced by `hash_page_bytes`).
pub(crate) const PAGE_HASH_UNTRACKED: u64 = 0;

pub(crate) use copy_plan::emit_shadow_aware_buffer_copy;
pub use copy_plan::{ResolvedShadowBuffer, ShadowAwareBufferCopyPlan};
#[cfg(test)]
pub(crate) use diag::{
    ShadowCopyPlanDiagEntry, ShadowRtDispatchDiagEntry, clear_shadow_diag_ring_for_test,
};
pub(crate) use diag::{
    ShadowDiagRingSnapshot, has_shadow_diag_ring_entries, record_shadow_rt_dispatch_diag,
    snapshot_shadow_diag_ring,
};
pub use diag::{ShadowOwnershipTelemetry, snapshot_global_shadow_ownership_telemetry};
#[cfg(test)]
pub(crate) use late_write::{LATE_WRITE_SUBMIT_LIMIT, MAX_LATE_WRITE_PROBES};
pub(crate) use late_write::{
    LateWriteProbe, LateWriteSource, head16_hex, late_write_probes_pending, nonzero_bytes,
};
pub(crate) use ledger::walk_shadow_arenas;
pub use ledger::{ShadowArenaWalk, ShadowOriginWalk};
pub use owner::MAX_SUBMIT_SCAN_SHADOW_BYTES;
pub use owner::{
    MutatingShadowSubrange, ShadowArenaEnsureOutcome, ShadowArenaEntry, ShadowArenaOwner,
    ShadowChunk, ShadowResolveError, ShadowVaOverride, SyntheticCanaryCheck,
    try_query_shadowed_guest_va, verify_synthetic_canary_span,
};
pub(crate) use owner::{
    RtBuilderSubrange, push_or_merge_mutating_subrange, try_query_shadow_owned_va,
};
#[cfg(test)]
pub(crate) use ownership::hash_page_bytes;
pub use ownership::{
    PromoteMode, PromotePlan, RangeClassification, RangeOwner, ShadowRange, SlabOwnershipMap,
};
#[cfg(test)]
pub(crate) use reconcile::reconcile_heap_buffer_views_for_shadow;
pub(crate) use reconcile::{
    SubmitHeapReconcileOutcome, reconcile_heaps_for_shadow, reconcile_heaps_for_submit,
    record_heap_submit_ticket,
};
pub(crate) use submit_scan::run_submit_scans;
