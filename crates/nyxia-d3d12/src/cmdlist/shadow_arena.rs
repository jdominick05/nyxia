//! Device-scoped retained GPU-only shadow arena cache for diagnostic execution of
//! `#715`-guarded mutating compute dispatches targeting coarse host-imported UMA slabs (`#1015`,
//! `#1046`).
//!
//! # Coherence Contract (Creation-Only, One-Way, Immediately Synchronized)
//!
//! - When a shadow entry is first allocated for a slab `BufferId` (or refreshed because the slab's
//!   `(guest_base, slab_size, slab_generation)` changed), each GPU-only (`MemoryClass::Device`)
//!   shadow chunk is initialized once via an immediate `CommandListKind::Copy` `copy_buffer`
//!   submission (`guest slab -> shadow chunks`) with a bounded fence wait **before** the entry is
//!   published into [`ShadowArenaOwner`].
//! - Publication revalidates `(guest_base, slab_size, slab_generation)` against
//!   [`BufferAddressRegistry`] under lock so slabs evicted or replaced mid-copy are never
//!   published; superseded or rejected chunks retire strictly through [`DeferredBufferReaper`].
//! - **Shadow writes are NEVER copied back to live guest CPU memory.**
//! - Subsequent dispatches targeting an already-shadowed slab reuse the retained shadow chunks
//!   without re-copying, preserving GPU writes across builder -> traversal sequences and
//!   `ExecuteCommandLists([CL, CL])` / watched-frame replays.
//! - Guest CPU writes to a zero-copy imported slab after shadow creation are not cheaply
//!   detectable; this creation-only one-way coherence is an intentional diagnostic limitation.
//! - Eviction (automatically triggered on [`BufferAddressRegistry::remove_by_id`]), replacement,
//!   and device drop retire shadow chunk buffers strictly through the shared
//!   [`DeferredBufferReaper`] timeline (never destroying live GPU buffers synchronously).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock, Weak};
use std::time::{Duration, Instant};

use gantry_host_api::command::{Barrier, BufferCopy, BufferRange, CommandListKind, SubmitDesc};
use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use gantry_host_api::{BufferId, CommandListId, GpuError, GpuResult, HostGpu};

use super::uma::{BufferAddressRegistry, ShadowEvictTarget};
use crate::resource::{DeferredBufferReaper, DeviceTimeline};

/// Hard cap on distinct admitted mutating shadow subranges retained for follow-up validation
/// (`#1016`).
pub const MAX_RECORDED_MUTATING_SHADOW_SUBRANGES: usize = 16;

/// Maximum byte length recorded per admitted mutating shadow subrange (`#1016`).
pub const MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES: u64 = 65_536;

/// Default bounded fence wait timeout for immediate one-way shadow initial-fill copy submissions
/// (`#1046`).
pub const DEFAULT_SHADOW_INITIAL_FILL_TIMEOUT: Duration = Duration::from_secs(5);

/// Defensive cap on coalesced GPU-written intervals retained per [`ShadowArenaEntry`] (`#1060`).
///
/// If ever exceeded, the two adjacent intervals with the smallest gap are merged so tracking
/// memory stays O(1) bounded.
pub const MAX_WRITTEN_INTERVALS: usize = 4096;

/// Defensive cap on GPU-written base anchors retained per [`ShadowArenaEntry`] (`#1062`, `#1064`).
///
/// Anchors record exact slab offsets where an unclamped GPU write started. When a copy starts at
/// an exact recorded anchor (`has_written_anchor(src_off)`), the full `[src_off, src_end)` copy
/// redirects to `S_shadow` while disjoint or enclosing CPU-written suballocations keep reading
/// live guest memory without interior hybrid stitching. If the cap is reached, new distinct
/// anchors beyond `MAX_WRITTEN_ANCHORS` are dropped so tracking memory stays O(1) bounded without
/// widening intervals over unrelated CPU suballocations. Anchors live on [`ShadowArenaEntry`] and
/// reset automatically on shadow refresh or eviction.
pub const MAX_WRITTEN_ANCHORS: usize = 4096;

/// Hard cap on recent RT compute dispatches and shadow-redirected copy plans retained for
/// one-shot `DeviceLost` diagnostics (`#1064`).
pub(crate) const SHADOW_DIAG_RING_CAP: usize = 8;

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

/// One GPU-only (`MemoryClass::Device`) chunk backing part or all of a shadowed UMA slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadowChunk {
    /// Byte offset of this chunk relative to the start of the guest slab.
    pub offset: u64,
    /// Byte length of this chunk (`1..=host.features().max_buffer_bytes`).
    pub size: u64,
    /// GPU-only host buffer backing this chunk.
    pub buffer_id: BufferId,
    /// Verified non-zero host `VkDeviceAddress` for `buffer_id`.
    pub shadow_bda: u64,
}

/// Retained device-scoped shadow entry for one host-imported UMA slab `BufferId`.
#[derive(Debug)]
pub struct ShadowArenaEntry {
    /// Monotonic identifier unique to this created/refreshed shadow generation.
    pub entry_id: u64,
    /// Backing guest slab host `BufferId`.
    pub slab_id: BufferId,
    /// Guest virtual base address of the slab at creation time.
    pub guest_base: u64,
    /// Registered slab byte size at creation time.
    pub slab_size: u64,
    /// `BufferAddressRegistry` entry sequence number (`RawBackingEntry::seq`) at creation time.
    pub slab_generation: u64,
    /// Verified non-zero host `VkDeviceAddress` of `slab_id` at creation time.
    pub slab_host_bda: u64,
    /// Contiguous GPU-only shadow chunks covering `[0 .. total_bytes)` of the slab.
    pub chunks: Vec<ShadowChunk>,
    /// Total shadowed byte length (`sum(chunk.size)`).
    pub total_bytes: u64,
    /// Sorted, disjoint, non-adjacent half-open slab-offset byte intervals `[start, end)` known to
    /// have been written on the GPU shadow (`#1060`). Automatically starts empty on creation or
    /// refresh so copy `src` redirection never reads stale creation-time zeros for CPU-written
    /// suballocations sharing a coarse shadowed UMA slab.
    written_intervals: Mutex<Vec<(u64, u64)>>,
    /// Sorted, deduplicated slab-offset base anchors where unclamped GPU writes started (`#1062`).
    /// Capped at [`MAX_WRITTEN_ANCHORS`]; cleared automatically when this entry is refreshed or
    /// evicted.
    written_anchors: Mutex<Vec<u64>>,
}

/// Error returned when resolving a root descriptor against [`ShadowArenaOwner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowResolveError {
    /// No active shadow exists for the referenced `BufferId`.
    NotShadowed,
    /// The descriptor address lies outside the shadowed slab's host BDA range.
    InvalidOffset,
    /// The descriptor's `(offset, size)` crosses a shadow chunk boundary and cannot be expressed
    /// as a single rooted `BufferView`.
    CrossesChunkBoundary,
}

impl ShadowArenaEntry {
    /// Resolve a slab-relative `(offset, size)` range to `(shadow_bda, size, chunk_buffer_id)`.
    ///
    /// Fails closed with [`ShadowResolveError::CrossesChunkBoundary`] when `[offset, offset + size)`
    /// spans more than one shadow chunk.
    pub fn resolve_range(
        &self,
        offset: u64,
        size: u64,
    ) -> Result<(u64, u64, BufferId), ShadowResolveError> {
        let Some(chunk) = self.chunks.iter().find(|c| {
            offset >= c.offset && c.offset.checked_add(c.size).is_some_and(|end| offset < end)
        }) else {
            return Err(ShadowResolveError::InvalidOffset);
        };
        let off_in_chunk = offset - chunk.offset;
        let chunk_rem = chunk.size - off_in_chunk;
        if size > chunk_rem {
            return Err(ShadowResolveError::CrossesChunkBoundary);
        }
        let Some(bda) = chunk.shadow_bda.checked_add(off_in_chunk) else {
            return Err(ShadowResolveError::InvalidOffset);
        };
        Ok((bda, size, chunk.buffer_id))
    }

    /// Resolve a slab host BDA `(orig_host_addr, size)` to `(shadow_bda, size, chunk_buffer_id)`.
    pub fn resolve_host_addr(
        &self,
        orig_host_addr: u64,
        size: u64,
    ) -> Result<(u64, u64, BufferId), ShadowResolveError> {
        let Some(offset) = orig_host_addr.checked_sub(self.slab_host_bda) else {
            return Err(ShadowResolveError::InvalidOffset);
        };
        self.resolve_range(offset, size)
    }

    /// Export a VA-table override descriptor for this shadowed slab.
    #[must_use]
    pub fn to_va_override(&self) -> ShadowVaOverride {
        ShadowVaOverride {
            guest_base: self.guest_base,
            slab_size: self.slab_size,
            slab_generation: self.slab_generation,
            chunks: self
                .chunks
                .iter()
                .map(|c| (c.offset, c.size, c.shadow_bda))
                .collect(),
        }
    }

    /// Record `[slab_offset, slab_offset + len)` (clamped to `[0, self.total_bytes]`) as
    /// GPU-written in sorted, coalesced half-open interval form (`#1060`).
    pub fn record_written_range(&self, slab_offset: u64, len: u64) {
        if len == 0 || self.total_bytes == 0 {
            return;
        }
        let start = slab_offset.min(self.total_bytes);
        let end = slab_offset.saturating_add(len).min(self.total_bytes);
        if start >= end {
            return;
        }
        let mut intervals = self
            .written_intervals
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        // First interval whose `e >= start` (adjacent intervals `e == start` coalesce).
        let idx = intervals.partition_point(|&(_, e)| e < start);
        let mut merged_start = start;
        let mut merged_end = end;
        let mut merge_end = idx;
        while merge_end < intervals.len() && intervals[merge_end].0 <= merged_end {
            merged_start = merged_start.min(intervals[merge_end].0);
            merged_end = merged_end.max(intervals[merge_end].1);
            merge_end += 1;
        }
        intervals.splice(idx..merge_end, std::iter::once((merged_start, merged_end)));
        while intervals.len() > MAX_WRITTEN_INTERVALS {
            let mut best_i = 0usize;
            let mut best_gap = u64::MAX;
            for i in 0..(intervals.len() - 1) {
                let gap = intervals[i + 1].0.saturating_sub(intervals[i].1);
                if gap < best_gap {
                    best_gap = gap;
                    best_i = i;
                }
            }
            intervals[best_i].1 = intervals[best_i + 1].1;
            intervals.remove(best_i + 1);
        }
    }

    /// Return the sorted, disjoint sub-intervals of `[start, end)` that overlap recorded
    /// GPU-written intervals on this shadow entry (`#1060`).
    #[must_use]
    pub fn overlapping_written_intervals(&self, start: u64, end: u64) -> Vec<(u64, u64)> {
        if start >= end {
            return Vec::new();
        }
        let intervals = self
            .written_intervals
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if intervals.is_empty() {
            return Vec::new();
        }
        let idx = intervals.partition_point(|&(_, e)| e <= start);
        let mut out = Vec::new();
        for &(s, e) in &intervals[idx..] {
            if s >= end {
                break;
            }
            let ov_start = s.max(start);
            let ov_end = e.min(end);
            if ov_start < ov_end {
                out.push((ov_start, ov_end));
            }
        }
        out
    }

    /// Record `slab_offset` as a GPU-written base anchor on this shadow entry (`#1062`).
    ///
    /// Ignores offsets `>= self.total_bytes`. Keeps the list sorted, deduplicated, and bounded by
    /// [`MAX_WRITTEN_ANCHORS`] (dropping new distinct anchors once full).
    pub fn record_written_anchor(&self, slab_offset: u64) {
        if slab_offset >= self.total_bytes {
            return;
        }
        let mut anchors = self
            .written_anchors
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Err(pos) = anchors.binary_search(&slab_offset)
            && anchors.len() < MAX_WRITTEN_ANCHORS
        {
            anchors.insert(pos, slab_offset);
        }
    }

    /// Return `true` iff `slab_offset` is recorded as an exact GPU-written base anchor (`#1064`).
    #[must_use]
    pub fn has_written_anchor(&self, slab_offset: u64) -> bool {
        let anchors = self
            .written_anchors
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        anchors.binary_search(&slab_offset).is_ok()
    }

    /// Snapshot all currently recorded GPU-written intervals on this shadow entry.
    #[cfg(test)]
    #[must_use]
    pub fn written_intervals_snapshot(&self) -> Vec<(u64, u64)> {
        self.written_intervals
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Snapshot all currently recorded GPU-written base anchors on this shadow entry.
    #[cfg(test)]
    #[must_use]
    pub fn written_anchors_snapshot(&self) -> Vec<u64> {
        self.written_anchors
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }
}

/// Immutable per-slab override passed into `build_va_table_snapshot_with_overrides` so every
/// VA-translated reader (including software BVH traversal) resolves guest VAs inside a shadowed
/// slab to its GPU-only shadow BDA(s).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShadowVaOverride {
    /// Expected `RawBackingEntry::base`.
    pub guest_base: u64,
    /// Expected `RawBackingEntry::size`.
    pub slab_size: u64,
    /// Expected `RawBackingEntry::seq`.
    pub slab_generation: u64,
    /// Ordered shadow chunk tuples `(slab_offset, chunk_size, shadow_bda)`.
    pub chunks: Vec<(u64, u64, u64)>,
}

/// Bounded record of an admitted mutating shadow root-descriptor subrange exposed for `#1016`'s
/// BVH validator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MutatingShadowSubrange {
    /// Backing guest slab `BufferId`.
    pub slab_id: BufferId,
    /// Monotonic [`ShadowArenaEntry::entry_id`] identifying the exact live shadow generation from
    /// which `chunk_buffer_id` was resolved (`#1046`).
    pub entry_id: u64,
    /// GPU-only shadow chunk `BufferId` holding `slab_offset`.
    pub chunk_buffer_id: BufferId,
    /// Exact byte offset of the bound UAV/root descriptor inside the slab.
    pub slab_offset: u64,
    /// Exact byte offset inside `chunk_buffer_id`.
    pub chunk_offset: u64,
    /// Bounded span starting at `slab_offset` (`<= MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES`).
    pub len: u64,
    /// Bound descriptor's clamped extent inside the shadowed slab starting at `slab_offset`
    /// (`bound_size.min(entry.slab_size.min(entry.total_bytes).saturating_sub(slab_offset))`,
    /// always `>= len`), allowing `#1043`/`#1044`'s BVH validator to distinguish sampled-window
    /// truncation from pointers extending past the bound descriptor's clamped extent.
    pub allocation_len: u64,
}

/// Insert `sub` into a bounded [`MutatingShadowSubrange`] list deduplicated by canonical identity
/// `(slab_id, entry_id, slab_offset, len)`.
///
/// When an entry with the same canonical key already exists, updates its `allocation_len` in place
/// to the maximum observed clamped bound extent so multiple dispatches or command lists in one
/// batch never double-count the same byte slice (`#1046`).
pub(crate) fn push_or_merge_mutating_subrange(
    list: &mut Vec<MutatingShadowSubrange>,
    sub: MutatingShadowSubrange,
) {
    if let Some(existing) = list.iter_mut().find(|r| {
        r.slab_id == sub.slab_id
            && r.entry_id == sub.entry_id
            && r.slab_offset == sub.slab_offset
            && r.len == sub.len
    }) {
        existing.allocation_len = existing.allocation_len.max(sub.allocation_len);
        return;
    }
    if list.len() < MAX_RECORDED_MUTATING_SHADOW_SUBRANGES {
        list.push(sub);
    }
}

/// Outcome returned by [`ShadowArenaOwner::ensure_shadow`].
#[derive(Clone, Debug)]
pub struct ShadowArenaEnsureOutcome {
    /// `true` when new shadow chunk buffer(s) were allocated, filled, and published.
    pub created_new: bool,
    /// `true` when an existing shadow entry for the same `BufferId` was replaced in place because
    /// its `(guest_base, slab_size, slab_generation)` changed.
    pub refreshed: bool,
    /// Live retained shadow entry.
    pub entry: Arc<ShadowArenaEntry>,
}

/// Result of comparing pre- and post-dispatch bytes across a synthetic bounded buffer with
/// test-defined guard/canary margins outside `[intended_start .. intended_end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyntheticCanaryCheck {
    /// Number of bytes mutated strictly outside `[intended_start .. intended_end)`.
    pub overshoot_bytes: usize,
    /// Byte offset of the first detected out-of-span mutation, if any.
    pub first_overshoot_offset: Option<usize>,
}

/// Verify a synthetic bounded buffer where `[intended_start .. intended_end)` is the known
/// intended write span and every byte outside that range acts as a canary/guard margin.
///
/// Increments `diag_shadow_overshoot_writes` strictly when out-of-span mutations are detected.
/// Never invoke this on live multi-suballocation UMA arenas (where a bound descriptor's size is
/// the slab remainder and writes outside a single suballocation are legitimate).
#[must_use]
pub fn verify_synthetic_canary_span(
    pre: &[u8],
    post: &[u8],
    intended_start: usize,
    intended_end: usize,
) -> SyntheticCanaryCheck {
    let min_len = pre.len().min(post.len());
    let s = intended_start.min(min_len);
    let e = intended_end.min(min_len).max(s);
    let mut overshoot_bytes = 0usize;
    let mut first_overshoot_offset: Option<usize> = None;
    for i in (0..s).chain(e..min_len) {
        if pre[i] != post[i] {
            if first_overshoot_offset.is_none() {
                first_overshoot_offset = Some(i);
            }
            overshoot_bytes += 1;
        }
    }
    if pre.len() != post.len() {
        let extra = pre.len().abs_diff(post.len());
        if first_overshoot_offset.is_none() {
            first_overshoot_offset = Some(min_len);
        }
        overshoot_bytes = overshoot_bytes.saturating_add(extra);
    }
    if overshoot_bytes > 0 {
        crate::trace::record_diag_shadow_overshoot_write();
    }
    SyntheticCanaryCheck {
        overshoot_bytes,
        first_overshoot_offset,
    }
}

#[derive(Default)]
struct ShadowArenaState {
    entries: HashMap<BufferId, Arc<ShadowArenaEntry>>,
    mutating_subranges: Vec<MutatingShadowSubrange>,
    retired_for_drop: bool,
}

/// Lightweight POD query slice registered weakly in [`ACTIVE_SHADOW_ARENAS`] so Windows VEH
/// handlers can inspect shadowed guest VA membership strictly via `try_lock` / `try_read` without
/// ever blocking or retaining strong handles to `HostGpu`, `BufferAddressRegistry`, or
/// `DeferredBufferReaper` (`#1046`, `#1050`).
struct ShadowArenaQueryState {
    /// Lock-free fast-path indicator (`false` while no shadow entries exist).
    has_shadows: AtomicBool,
    /// Lock-free count of live shadowed slab entries (for lightweight diagnostics, `#1064`).
    live_slab_count: AtomicUsize,
    state: Mutex<ShadowArenaState>,
    /// Weak handle to the device's [`BufferAddressRegistry`] for non-blocking `sparse_aliases`
    /// resolution in [`try_query_shadowed_guest_va`]. Guaranteed strongly held by
    /// `ShadowArenaCore` while registered in [`ACTIVE_SHADOW_ARENAS`] because
    /// [`ShadowArenaOwner::drop`] unregisters under the write lock before dropping `core`.
    buffer_addrs: Weak<BufferAddressRegistry>,
}

impl ShadowArenaQueryState {
    fn new(buffer_addrs: Weak<BufferAddressRegistry>) -> Self {
        Self {
            has_shadows: AtomicBool::new(false),
            live_slab_count: AtomicUsize::new(0),
            state: Mutex::new(ShadowArenaState::default()),
            buffer_addrs,
        }
    }
}

#[inline]
fn entry_contains_va(entry: &ShadowArenaEntry, va: u64) -> bool {
    entry.guest_base != 0
        && va >= entry.guest_base
        && entry
            .guest_base
            .checked_add(entry.slab_size)
            .is_some_and(|end| va < end)
}

static ACTIVE_SHADOW_ARENAS: OnceLock<RwLock<Vec<Weak<ShadowArenaQueryState>>>> = OnceLock::new();

fn active_shadow_arenas() -> &'static RwLock<Vec<Weak<ShadowArenaQueryState>>> {
    ACTIVE_SHADOW_ARENAS.get_or_init(|| RwLock::new(Vec::new()))
}

fn register_active_shadow_arena(query: &Arc<ShadowArenaQueryState>) {
    let mut guard = active_shadow_arenas()
        .write()
        .unwrap_or_else(|p| p.into_inner());
    guard.retain(|w| w.strong_count() > 0);
    let weak = Arc::downgrade(query);
    if !guard.iter().any(|w| Weak::ptr_eq(w, &weak)) {
        guard.push(weak);
    }
}

fn unregister_active_shadow_arena(query: &Arc<ShadowArenaQueryState>) {
    let Some(registry) = ACTIVE_SHADOW_ARENAS.get() else {
        return;
    };
    let mut guard = registry.write().unwrap_or_else(|p| p.into_inner());
    let weak = Arc::downgrade(query);
    guard.retain(|w| w.strong_count() > 0 && !Weak::ptr_eq(w, &weak));
}

/// Non-blocking query returning whether `va` (either directly or via an active
/// `UpdatePageMappingsX` sparse alias resolved through [`BufferAddressRegistry::try_translate_lookup_va`])
/// falls within `[entry.guest_base, entry.guest_base + entry.slab_size)` of any currently live
/// shadow arena entry across active devices (`#1046`, `#1050`).
///
/// Safe to invoke from a Windows VEH handler: uses strictly `try_read()` / `try_lock()` and
/// returns `None` if any lock is contended rather than blocking.
#[must_use]
pub fn try_query_shadowed_guest_va(va: u64) -> Option<bool> {
    if va == 0 {
        return Some(false);
    }
    let Some(registry) = ACTIVE_SHADOW_ARENAS.get() else {
        return Some(false);
    };
    let Ok(guard) = registry.try_read() else {
        return None;
    };
    let mut saw_contended = false;
    for weak in guard.iter() {
        let Some(query) = weak.upgrade() else {
            continue;
        };
        if !query.has_shadows.load(Ordering::Acquire) {
            continue;
        }
        let Ok(state) = query.state.try_lock() else {
            saw_contended = true;
            continue;
        };
        if state
            .entries
            .values()
            .any(|entry| entry_contains_va(entry, va))
        {
            return Some(true);
        }
        if let Some(buffer_addrs) = query.buffer_addrs.upgrade() {
            match buffer_addrs.try_translate_lookup_va(va) {
                Some(Some(backing_va)) => {
                    if state
                        .entries
                        .values()
                        .any(|entry| entry_contains_va(entry, backing_va))
                    {
                        return Some(true);
                    }
                }
                Some(None) => {}
                None => {
                    saw_contended = true;
                }
            }
        }
    }
    if saw_contended { None } else { Some(false) }
}

struct SlabInFlightState {
    done: bool,
    result: Option<Result<(), GpuError>>,
}

struct SlabInFlight {
    state: Mutex<SlabInFlightState>,
    cv: Condvar,
}

struct ShadowArenaCore {
    host: Arc<dyn HostGpu>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    deferred_buffer_reaper: Arc<DeferredBufferReaper>,
    device_timeline: OnceLock<Arc<DeviceTimeline>>,
    /// Monotonic generation bumped on every shadow creation, replacement, eviction, or teardown.
    generation: AtomicU64,
    /// Monotonic unique ID assigned to each newly created/refreshed [`ShadowArenaEntry`].
    next_entry_id: AtomicU64,
    /// Bounded wait timeout (in nanoseconds) for immediate one-way shadow initial-fill copies.
    initial_fill_timeout_ns: AtomicU64,
    query: Arc<ShadowArenaQueryState>,
    /// Per-slab single-flight map coordinating concurrent creations of the same `slab_id` without
    /// serializing distinct slabs or holding locks across GPU allocations / fence waits.
    in_flight: Mutex<HashMap<BufferId, Arc<SlabInFlight>>>,
}

struct SingleFlightGuard<'a> {
    core: &'a ShadowArenaCore,
    slab_id: BufferId,
    slot: Arc<SlabInFlight>,
    completed: bool,
}

impl SingleFlightGuard<'_> {
    fn finish(mut self, res: Result<(), GpuError>) {
        self.completed = true;
        {
            let mut map = self
                .core
                .in_flight
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if map
                .get(&self.slab_id)
                .is_some_and(|cur| Arc::ptr_eq(cur, &self.slot))
            {
                map.remove(&self.slab_id);
            }
        }
        let mut st = self.slot.state.lock().unwrap_or_else(|p| p.into_inner());
        st.done = true;
        st.result = Some(res);
        self.slot.cv.notify_all();
    }
}

impl Drop for SingleFlightGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            {
                let mut map = self
                    .core
                    .in_flight
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                if map
                    .get(&self.slab_id)
                    .is_some_and(|cur| Arc::ptr_eq(cur, &self.slot))
                {
                    map.remove(&self.slab_id);
                }
            }
            let mut st = self.slot.state.lock().unwrap_or_else(|p| p.into_inner());
            st.done = true;
            st.result = Some(Err(GpuError::InvalidHandle));
            self.slot.cv.notify_all();
        }
    }
}

struct CopyEpochPinGuard<'a> {
    timeline: Option<&'a DeviceTimeline>,
    epoch: u64,
}

impl<'a> CopyEpochPinGuard<'a> {
    fn pin(timeline: Option<&'a DeviceTimeline>) -> Self {
        let epoch = timeline.map_or(0, DeviceTimeline::pin_recording_epoch);
        Self { timeline, epoch }
    }
}

impl Drop for CopyEpochPinGuard<'_> {
    fn drop(&mut self) {
        if let Some(tl) = self.timeline
            && self.epoch != 0
        {
            tl.release_recording_epoch(self.epoch);
        }
    }
}

impl ShadowArenaCore {
    fn evict_shadow(&self, slab_id: BufferId) -> bool {
        let removed = {
            let mut state = self.query.state.lock().unwrap_or_else(|p| p.into_inner());
            let old = state.entries.remove(&slab_id);
            if old.is_some() {
                self.query
                    .live_slab_count
                    .store(state.entries.len(), Ordering::Release);
                self.query
                    .has_shadows
                    .store(!state.entries.is_empty(), Ordering::Release);
                self.generation.fetch_add(1, Ordering::AcqRel);
            }
            old
        };
        if let Some(entry) = removed {
            for c in &entry.chunks {
                self.deferred_buffer_reaper
                    .retire_buffer(&*self.host, c.buffer_id, c.size);
            }
            true
        } else {
            false
        }
    }

    fn retire_all_for_device_drop(&self) {
        let mut to_retire = Vec::new();
        {
            let mut state = self.query.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.retired_for_drop {
                return;
            }
            state.retired_for_drop = true;
            for (_, entry) in state.entries.drain() {
                for c in &entry.chunks {
                    to_retire.push((c.buffer_id, c.size));
                }
            }
            state.mutating_subranges.clear();
            self.query.live_slab_count.store(0, Ordering::Release);
            self.query.has_shadows.store(false, Ordering::Release);
            self.generation.fetch_add(1, Ordering::AcqRel);
        }
        for (buf_id, size) in to_retire {
            self.deferred_buffer_reaper
                .retire_buffer(&*self.host, buf_id, size);
        }
    }

    fn build_and_publish_shadow(
        &self,
        slab_id: BufferId,
        timeout: Duration,
    ) -> GpuResult<ShadowArenaEnsureOutcome> {
        // Re-check fast path under `state -> buffer_addrs` before allocating GPU buffers.
        let raw = {
            let state = self.query.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.retired_for_drop {
                return Err(GpuError::DeviceLost);
            }
            let Some(raw) = self.buffer_addrs.lookup_backing_by_id(slab_id) else {
                return Err(GpuError::InvalidHandle);
            };
            if raw.size == 0 {
                return Err(GpuError::InvalidArgument("shadow slab has zero size"));
            }
            if let Some(existing) = state.entries.get(&slab_id)
                && existing.guest_base == raw.base
                && existing.slab_size == raw.size
                && existing.slab_generation == raw.seq
            {
                return Ok(ShadowArenaEnsureOutcome {
                    created_new: false,
                    refreshed: false,
                    entry: Arc::clone(existing),
                });
            }
            raw
        };

        // Pin a recording epoch (when wired) across GPU queries, copy submission, and fence wait
        // so concurrent `UmaAutoImporter::evict_overlapping_slabs` cannot synchronously destroy
        // `slab_id` while the immediate copy is reading from it.
        let epoch_pin = CopyEpochPinGuard::pin(self.device_timeline.get().map(Arc::as_ref));

        // Allocate and execute the immediate one-way initial fill strictly outside ALL locks.
        let slab_host_bda = self.host.buffer_address(slab_id)?;
        if slab_host_bda == 0 {
            return Err(GpuError::Unsupported("shadow slab missing BDA"));
        }
        let host_slab_size = self.host.buffer_desc(slab_id)?.size;
        let eff_size = raw.size.min(host_slab_size);
        if eff_size == 0 {
            return Err(GpuError::InvalidArgument("shadow slab has zero host size"));
        }
        let chunk_cap = self.host.features().max_buffer_bytes;
        if chunk_cap == 0 {
            return Err(GpuError::OutOfRange);
        }

        let shadow_usage = BufferUsage {
            shader_read: true,
            unordered_access: true,
            constant: true,
            copy_source: true,
            copy_dest: true,
            ..BufferUsage::NONE
        };

        let mut chunks: Vec<ShadowChunk> = Vec::new();
        let mut offset = 0u64;
        while offset < eff_size {
            let chunk_len = (eff_size - offset).min(chunk_cap);
            let desc = BufferDesc::new(chunk_len, shadow_usage).in_memory(MemoryClass::Device);
            let buf_id = match self.host.create_buffer(&desc) {
                Ok(id) => id,
                Err(err) => {
                    for c in chunks {
                        self.host.destroy_buffer(c.buffer_id);
                    }
                    return Err(err);
                }
            };
            let shadow_bda = match self.host.buffer_address(buf_id) {
                Ok(bda) if bda != 0 => bda,
                Ok(_) => {
                    self.host.destroy_buffer(buf_id);
                    for c in chunks {
                        self.host.destroy_buffer(c.buffer_id);
                    }
                    return Err(GpuError::Unsupported("shadow chunk missing BDA"));
                }
                Err(err) => {
                    self.host.destroy_buffer(buf_id);
                    for c in chunks {
                        self.host.destroy_buffer(c.buffer_id);
                    }
                    return Err(err);
                }
            };
            chunks.push(ShadowChunk {
                offset,
                size: chunk_len,
                buffer_id: buf_id,
                shadow_bda,
            });
            offset += chunk_len;
        }

        // Record and immediately submit the one-way initial fill (`guest slab -> shadow chunks`)
        // on a dedicated `CommandListKind::Copy` command list with a bounded fence wait BEFORE
        // publishing `new_entry` into `state.entries`.
        let cmd = match self.host.create_command_list(CommandListKind::Copy) {
            Ok(c) => c,
            Err(err) => {
                for c in chunks {
                    self.host.destroy_buffer(c.buffer_id);
                }
                return Err(err);
            }
        };
        let fence = match self.host.create_fence(0) {
            Ok(f) => f,
            Err(err) => {
                self.host.destroy_command_list(cmd);
                for c in chunks {
                    self.host.destroy_buffer(c.buffer_id);
                }
                return Err(err);
            }
        };

        let record_res = (|| -> GpuResult<()> {
            self.host.begin_command_list(cmd)?;
            for chunk in &chunks {
                let copy = BufferCopy::new(
                    BufferRange::new(slab_id, chunk.offset, chunk.size),
                    chunk.buffer_id,
                    0,
                );
                self.host.copy_buffer(cmd, &copy)?;
            }
            self.host.end_command_list(cmd)?;
            Ok(())
        })();
        if let Err(err) = record_res {
            self.host.destroy_fence(fence);
            self.host.destroy_command_list(cmd);
            drop(epoch_pin);
            for c in chunks {
                self.deferred_buffer_reaper
                    .retire_buffer(&*self.host, c.buffer_id, c.size);
            }
            return Err(err);
        }

        let fill_start = Instant::now();
        let cmds = [cmd];
        let submit_desc = SubmitDesc::new(&cmds).signalling(fence, 1);
        if let Err(err) = self.host.submit(&submit_desc) {
            let quiesced = self.host.wait_idle().is_ok();
            if quiesced {
                self.host.destroy_fence(fence);
                self.host.destroy_command_list(cmd);
            } else {
                self.deferred_buffer_reaper.mark_quiesce_failed();
            }
            drop(epoch_pin);
            for c in chunks {
                self.deferred_buffer_reaper
                    .retire_buffer(&*self.host, c.buffer_id, c.size);
            }
            return Err(err);
        }

        let timeout_ns = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
        if let Err(err) = self.host.wait_fence(fence, 1, Some(timeout_ns)) {
            let quiesced = self.host.wait_idle().is_ok();
            if quiesced {
                self.host.destroy_fence(fence);
                self.host.destroy_command_list(cmd);
            } else {
                self.deferred_buffer_reaper.mark_quiesce_failed();
            }
            drop(epoch_pin);
            for c in chunks {
                self.deferred_buffer_reaper
                    .retire_buffer(&*self.host, c.buffer_id, c.size);
            }
            return Err(err);
        }

        let elapsed_us = u64::try_from(fill_start.elapsed().as_micros()).unwrap_or(u64::MAX);
        crate::trace::record_diag_shadow_initial_fill(elapsed_us);
        self.host.destroy_fence(fence);
        self.host.destroy_command_list(cmd);
        drop(epoch_pin);

        let entry_id = self.next_entry_id.fetch_add(1, Ordering::Relaxed);
        let new_entry = Arc::new(ShadowArenaEntry {
            entry_id,
            slab_id,
            guest_base: raw.base,
            slab_size: raw.size,
            slab_generation: raw.seq,
            slab_host_bda,
            chunks,
            total_bytes: eff_size,
            written_intervals: Mutex::new(Vec::new()),
            written_anchors: Mutex::new(Vec::new()),
        });

        let mut to_retire: Vec<(BufferId, u64)> = Vec::new();
        let pub_outcome: Result<(bool, bool, bool, Arc<ShadowArenaEntry>), GpuError> = {
            let mut state = self.query.state.lock().unwrap_or_else(|p| p.into_inner());
            // Revalidate `BufferAddressRegistry` strictly under `state` lock (`state ->
            // buffer_addrs.entries.read()`, linearizable with `remove_by_id` which drops
            // `entries.write()` before calling `evict_shadow`) so evicted or generation-changed
            // slabs can never be published as zombie entries (`#1046`).
            let still_valid = self
                .buffer_addrs
                .lookup_backing_by_id(slab_id)
                .is_some_and(|cur| {
                    cur.base == raw.base && cur.size == raw.size && cur.seq == raw.seq
                });
            if state.retired_for_drop {
                for c in &new_entry.chunks {
                    to_retire.push((c.buffer_id, c.size));
                }
                Err(GpuError::DeviceLost)
            } else if !still_valid {
                for c in &new_entry.chunks {
                    to_retire.push((c.buffer_id, c.size));
                }
                Err(GpuError::InvalidHandle)
            } else if let Some(existing) = state.entries.get(&slab_id)
                && existing.guest_base == raw.base
                && existing.slab_size == raw.size
                && existing.slab_generation == raw.seq
            {
                for c in &new_entry.chunks {
                    to_retire.push((c.buffer_id, c.size));
                }
                Ok((false, false, false, Arc::clone(existing)))
            } else {
                let replaced = state.entries.insert(slab_id, Arc::clone(&new_entry));
                let was_refresh = replaced.is_some();
                if let Some(old) = replaced {
                    for c in &old.chunks {
                        to_retire.push((c.buffer_id, c.size));
                    }
                }
                self.query
                    .live_slab_count
                    .store(state.entries.len(), Ordering::Release);
                self.query.has_shadows.store(true, Ordering::Release);
                self.generation.fetch_add(1, Ordering::AcqRel);
                Ok((true, true, was_refresh, new_entry))
            }
        };

        for (buf_id, size) in to_retire {
            self.deferred_buffer_reaper
                .retire_buffer(&*self.host, buf_id, size);
        }

        let (installed, outcome_created, outcome_refreshed, entry) = pub_outcome?;
        if installed {
            crate::trace::record_diag_shadow_slab_created(entry.total_bytes);
            if outcome_refreshed {
                crate::trace::record_diag_shadow_refresh();
            }
        }
        Ok(ShadowArenaEnsureOutcome {
            created_new: outcome_created,
            refreshed: outcome_refreshed,
            entry,
        })
    }
}

impl ShadowEvictTarget for ShadowArenaCore {
    fn evict_slab(&self, slab_id: BufferId) {
        let _ = self.evict_shadow(slab_id);
    }
}

/// Planned host buffer-copy sequence produced by
/// [`ShadowArenaOwner::plan_shadow_aware_buffer_copies`] (`#1054`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShadowAwareBufferCopyPlan {
    /// Contiguous host [`BufferCopy`] sub-spans covering `[0 .. len)` in order.
    pub copies: Vec<BufferCopy>,
    /// `true` when at least one sub-span redirected `src` to a shadow chunk buffer.
    pub src_shadowed: bool,
    /// `true` when `src_id` is a shadowed slab and at least one sub-span read from live guest
    /// `src_id` (no overlapping `written_intervals` or `written_anchors`) (`#1062`).
    pub src_guest_fallback: bool,
    /// `true` when `dst_id` resolved to a live shadow entry.
    pub dst_shadowed: bool,
}

#[inline]
fn resolve_shadow_chunk_span(
    entry: &ShadowArenaEntry,
    offset: u64,
) -> Option<(BufferId, u64, u64)> {
    let chunk = entry.chunks.iter().find(|c| {
        offset >= c.offset && c.offset.checked_add(c.size).is_some_and(|end| offset < end)
    })?;
    let off_in_chunk = offset - chunk.offset;
    let avail = chunk.size - off_in_chunk;
    Some((chunk.buffer_id, off_in_chunk, avail))
}

/// Execute `copy` on `cmd`, redirecting shadowed source and/or destination UMA slab buffers to
/// their retained GPU-only shadow chunk buffer(s) with transfer visibility barriers (`#1054`).
///
/// When `shadow_arena` is `None`, has no active shadows, or neither endpoint is shadowed, emits
/// the single original `host.copy_buffer(cmd, &copy)` directly with zero barriers and zero heap
/// allocation.
pub(crate) fn emit_shadow_aware_buffer_copy(
    host: &dyn HostGpu,
    cmd: CommandListId,
    cmd_kind: CommandListKind,
    copy: BufferCopy,
    shadow_arena: Option<&ShadowArenaOwner>,
    anchors_enabled: bool,
) -> GpuResult<()> {
    let Some(sa) = shadow_arena.filter(|sa| sa.has_any()) else {
        return host.copy_buffer(cmd, &copy);
    };
    let plan = sa.plan_shadow_aware_buffer_copies_with_anchors(
        copy.src.buffer,
        copy.src.offset,
        copy.dst_buffer,
        copy.dst_offset,
        copy.src.size,
        anchors_enabled,
    )?;
    if !plan.src_shadowed && !plan.dst_shadowed {
        let res = host.copy_buffer(cmd, &copy);
        if res.is_ok() && plan.src_guest_fallback && copy.src.size > 0 {
            crate::trace::record_diag_shadow_copy_src_guest_fallback();
        }
        return res;
    }
    if plan.src_shadowed && copy.src.size > 0 {
        if host.features().global_barriers {
            let gb = crate::enhanced_barriers::adapt_global_barrier_for_kind(
                GlobalBarrier::new(
                    SyncStages::ALL,
                    MemoryAccess::ANY_WRITE,
                    SyncStages::COPY,
                    MemoryAccess::COPY_READ,
                ),
                cmd_kind,
            );
            host.global_barriers(cmd, &[gb])?;
        } else {
            let pre_state = if cmd_kind == CommandListKind::Copy {
                ResourceState::Common
            } else {
                ResourceState::UnorderedAccess
            };
            let mut seen_bufs: Vec<BufferId> = Vec::new();
            let mut barriers = Vec::new();
            for sub in &plan.copies {
                if sub.src.buffer != copy.src.buffer && !seen_bufs.contains(&sub.src.buffer) {
                    seen_bufs.push(sub.src.buffer);
                    barriers.push(Barrier::buffer(
                        sub.src.buffer,
                        pre_state,
                        ResourceState::CopySource,
                    ));
                }
            }
            if !barriers.is_empty() {
                host.barriers(cmd, &barriers)?;
            }
        }
    }
    for sub in &plan.copies {
        host.copy_buffer(cmd, sub)?;
    }
    if copy.src.size > 0 {
        if plan.src_shadowed {
            crate::trace::record_diag_shadow_copy_src_shadow_hit();
        }
        if plan.src_guest_fallback {
            crate::trace::record_diag_shadow_copy_src_guest_fallback();
        }
        if plan.src_shadowed && plan.src_guest_fallback {
            crate::trace::record_diag_shadow_copy_hybrid_split();
        }
        record_shadow_copy_plan_diag(ShadowCopyPlanDiagEntry {
            src_off: copy.src.offset,
            dst_off: copy.dst_offset,
            len: copy.src.size,
            src_shadowed: plan.src_shadowed,
            src_guest_fallback: plan.src_guest_fallback,
            dst_shadowed: plan.dst_shadowed,
            sub_copies: u32::try_from(plan.copies.len()).unwrap_or(u32::MAX),
        });
    }
    if plan.dst_shadowed && copy.src.size > 0 {
        sa.record_gpu_written_range(copy.dst_buffer, copy.dst_offset, copy.src.size);
        if host.features().global_barriers {
            let gb = crate::enhanced_barriers::adapt_global_barrier_for_kind(
                GlobalBarrier::new(
                    SyncStages::COPY,
                    MemoryAccess::COPY_WRITE,
                    SyncStages::ALL,
                    MemoryAccess::ANY_READ.union(MemoryAccess::ANY_WRITE),
                ),
                cmd_kind,
            );
            host.global_barriers(cmd, &[gb])?;
        } else {
            let post_state = if cmd_kind == CommandListKind::Copy {
                ResourceState::Common
            } else {
                ResourceState::UnorderedAccess
            };
            let mut seen_bufs: Vec<BufferId> = Vec::new();
            let mut barriers = Vec::new();
            for sub in &plan.copies {
                if !seen_bufs.contains(&sub.dst_buffer) {
                    seen_bufs.push(sub.dst_buffer);
                    barriers.push(Barrier::buffer(
                        sub.dst_buffer,
                        ResourceState::CopyDest,
                        post_state,
                    ));
                }
            }
            if !barriers.is_empty() {
                host.barriers(cmd, &barriers)?;
            }
        }
    }
    Ok(())
}

/// Device-scoped owner for retained GPU-only shadow arenas (`#1015`, `#1046`).
pub struct ShadowArenaOwner {
    core: Arc<ShadowArenaCore>,
}

impl ShadowArenaOwner {
    /// Construct a new lazily-initialized [`ShadowArenaOwner`] sharing the device's
    /// [`BufferAddressRegistry`] and [`DeferredBufferReaper`].
    ///
    /// Automatically wires a weak eviction hook into `buffer_addrs` (so every `remove_by_id`
    /// evicts the matching shadow entry) and registers a lightweight VEH query slice in the
    /// process-global shadow VA registry.
    #[must_use]
    pub fn new(
        host: Arc<dyn HostGpu>,
        buffer_addrs: Arc<BufferAddressRegistry>,
        deferred_buffer_reaper: Arc<DeferredBufferReaper>,
    ) -> Self {
        let query = Arc::new(ShadowArenaQueryState::new(Arc::downgrade(&buffer_addrs)));
        register_active_shadow_arena(&query);
        let core = Arc::new(ShadowArenaCore {
            host,
            buffer_addrs: Arc::clone(&buffer_addrs),
            deferred_buffer_reaper,
            device_timeline: OnceLock::new(),
            generation: AtomicU64::new(0),
            next_entry_id: AtomicU64::new(1),
            initial_fill_timeout_ns: AtomicU64::new(
                u64::try_from(DEFAULT_SHADOW_INITIAL_FILL_TIMEOUT.as_nanos()).unwrap_or(u64::MAX),
            ),
            query,
            in_flight: Mutex::new(HashMap::new()),
        });
        let weak_evict: Weak<dyn ShadowEvictTarget> =
            Arc::downgrade(&core) as Weak<dyn ShadowEvictTarget>;
        buffer_addrs.attach_shadow_evict_hook(weak_evict);
        Self { core }
    }

    /// Attach the owning device's [`DeviceTimeline`] so immediate initial-fill copies pin an
    /// active recording epoch while reading from the source guest slab and BVH readbacks can pin
    /// chunks against concurrent eviction.
    #[must_use]
    pub fn with_device_timeline(self, timeline: Arc<DeviceTimeline>) -> Self {
        let _ = self.core.device_timeline.set(timeline);
        self
    }

    /// Access the device's [`BufferAddressRegistry`] paired with this shadow arena (`#1054`).
    #[inline]
    pub(crate) fn buffer_addrs(&self) -> &BufferAddressRegistry {
        &self.core.buffer_addrs
    }

    /// Query the verified non-zero host BDA of a live buffer on the paired host GPU (`#1060`).
    #[inline]
    pub(crate) fn host_buffer_address(&self, id: BufferId) -> Option<u64> {
        self.core
            .host
            .buffer_address(id)
            .ok()
            .filter(|&bda| bda != 0)
    }

    /// Record `[slab_offset, slab_offset + len)` as GPU-written on the live shadow entry for
    /// `slab_id` (`#1060`). No-op if `slab_id` is not currently shadowed or `len == 0`.
    pub fn record_gpu_written_range(&self, slab_id: BufferId, slab_offset: u64, len: u64) {
        if !self.has_any() || len == 0 {
            return;
        }
        let Some(entry) = self.get(slab_id) else {
            return;
        };
        entry.record_written_range(slab_offset, len);
    }

    /// Record `[orig_host_addr - entry.slab_host_bda, ... + len)` as GPU-written on the live
    /// shadow entry for `slab_id` (`#1060`).
    pub fn record_gpu_written_host_addr(&self, slab_id: BufferId, orig_host_addr: u64, len: u64) {
        if !self.has_any() || len == 0 {
            return;
        }
        let Some(entry) = self.get(slab_id) else {
            return;
        };
        let Some(slab_offset) = orig_host_addr.checked_sub(entry.slab_host_bda) else {
            return;
        };
        entry.record_written_range(slab_offset, len);
    }

    /// Record `slab_offset` as a GPU-written base anchor on the live shadow entry for `slab_id`
    /// (`#1062`). No-op if `slab_id` is not currently shadowed or `slab_offset >= entry.total_bytes`.
    pub fn record_gpu_written_anchor(&self, slab_id: BufferId, slab_offset: u64) {
        if !self.has_any() {
            return;
        }
        let Some(entry) = self.get(slab_id) else {
            return;
        };
        entry.record_written_anchor(slab_offset);
    }

    /// Record `orig_host_addr - entry.slab_host_bda` as a GPU-written base anchor on the live
    /// shadow entry for `slab_id` (`#1062`).
    pub fn record_gpu_written_host_addr_anchor(&self, slab_id: BufferId, orig_host_addr: u64) {
        if !self.has_any() {
            return;
        }
        let Some(entry) = self.get(slab_id) else {
            return;
        };
        let Some(slab_offset) = orig_host_addr.checked_sub(entry.slab_host_bda) else {
            return;
        };
        entry.record_written_anchor(slab_offset);
    }

    /// Plan one or more host [`BufferCopy`] operations for copying `len` bytes from
    /// `(src_id, src_off)` to `(dst_id, dst_off)`, splitting cleanly at source GPU-written
    /// interval boundaries and shadow chunk boundaries (`#1054`, `#1060`).
    ///
    /// - Always redirects `dst` when `dst_id` is shadowed (preserving `#923` write isolation).
    /// - When `src_id` is shadowed, intersects `[src_off, src_off + len)` against `src_id`'s
    ///   recorded GPU-written intervals: overlapping sub-spans read from `src_id`'s shadow chunks
    ///   (`src_shadowed = true`), while non-overlapping sub-spans read directly from live guest
    ///   `src_id` so CPU-written per-frame suballocations sharing a coarse shadowed UMA slab never
    ///   copy stale creation-time zeros (`#1060`).
    /// - When `!self.has_any()`, `len == 0`, or `dst_id` is unshadowed and `src` has zero overlap
    ///   with recorded GPU-written intervals, fast-path returns the single original `BufferCopy`
    ///   with `src_shadowed == false && dst_shadowed == false`.
    /// - Fails closed with [`GpuError::OutOfRange`] if `offset + len` overflows or extends past a
    ///   shadowed slab's live shadow chunks.
    pub fn plan_shadow_aware_buffer_copies(
        &self,
        src_id: BufferId,
        src_off: u64,
        dst_id: BufferId,
        dst_off: u64,
        len: u64,
    ) -> GpuResult<ShadowAwareBufferCopyPlan> {
        self.plan_shadow_aware_buffer_copies_with_anchors(
            src_id,
            src_off,
            dst_id,
            dst_off,
            len,
            crate::rt_control::env_diag_shadow_anchors_enabled(),
        )
    }

    /// Same as [`Self::plan_shadow_aware_buffer_copies`] with an explicit `anchors_enabled`
    /// override (`#1064`, `NYXIA_DIAG_SHADOW_ANCHORS`).
    pub fn plan_shadow_aware_buffer_copies_with_anchors(
        &self,
        src_id: BufferId,
        src_off: u64,
        dst_id: BufferId,
        dst_off: u64,
        len: u64,
        anchors_enabled: bool,
    ) -> GpuResult<ShadowAwareBufferCopyPlan> {
        let orig = BufferCopy::new(BufferRange::new(src_id, src_off, len), dst_id, dst_off);
        if !self.has_any() || len == 0 {
            return Ok(ShadowAwareBufferCopyPlan {
                copies: vec![orig],
                src_shadowed: false,
                src_guest_fallback: false,
                dst_shadowed: false,
            });
        }
        let (src_shadow, dst_shadow) = {
            let state = self
                .core
                .query
                .state
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            (
                state.entries.get(&src_id).cloned(),
                state.entries.get(&dst_id).cloned(),
            )
        };
        if src_shadow.is_none() && dst_shadow.is_none() {
            return Ok(ShadowAwareBufferCopyPlan {
                copies: vec![orig],
                src_shadowed: false,
                src_guest_fallback: false,
                dst_shadowed: false,
            });
        }
        let src_end = src_off.checked_add(len).ok_or(GpuError::OutOfRange)?;
        let dst_end = dst_off.checked_add(len).ok_or(GpuError::OutOfRange)?;
        if let Some(entry) = src_shadow.as_deref()
            && src_end > entry.total_bytes
        {
            return Err(GpuError::OutOfRange);
        }
        if let Some(entry) = dst_shadow.as_deref()
            && dst_end > entry.total_bytes
        {
            return Err(GpuError::OutOfRange);
        }
        let mut src_written_overlaps = match src_shadow.as_deref() {
            Some(entry) => entry.overlapping_written_intervals(src_off, src_end),
            None => Vec::new(),
        };
        // Exact-base anchor match ONLY (`#1064`): when `anchors_enabled` and an unclamped GPU
        // write started at the exact copy base `src_off`, redirect the full `[src_off, src_end)`
        // copy to `S_shadow`. Never match an interior anchor strictly inside `(src_off, src_end)`
        // because stitching `[live guest prefix | S_shadow tail]` corrupts unrelated CPU uploads
        // that start before an older anchor.
        if anchors_enabled
            && let Some(entry) = src_shadow.as_deref()
            && entry.has_written_anchor(src_off)
        {
            src_written_overlaps = vec![(src_off, src_end)];
        }
        if dst_shadow.is_none() && src_written_overlaps.is_empty() {
            return Ok(ShadowAwareBufferCopyPlan {
                copies: vec![orig],
                src_shadowed: false,
                src_guest_fallback: src_shadow.is_some(),
                dst_shadowed: false,
            });
        }
        let mut copies = Vec::new();
        let mut copied = 0u64;
        let mut overlap_idx = 0usize;
        let mut any_src_shadowed = false;
        let mut any_src_guest_fallback = false;
        while copied < len {
            let rem = len - copied;
            let cur_src_off = src_off + copied;
            let cur_dst_off = dst_off + copied;
            while overlap_idx < src_written_overlaps.len()
                && src_written_overlaps[overlap_idx].1 <= cur_src_off
            {
                overlap_idx += 1;
            }
            let (eff_src_id, eff_src_off, src_avail, this_src_shadowed) =
                if let Some(&(ov_start, ov_end)) = src_written_overlaps.get(overlap_idx) {
                    if cur_src_off < ov_start {
                        (src_id, cur_src_off, rem.min(ov_start - cur_src_off), false)
                    } else {
                        let entry = src_shadow
                            .as_deref()
                            .expect("src_written_overlaps requires src_shadow");
                        let (chunk_buf, off_in_chunk, chunk_avail) =
                            resolve_shadow_chunk_span(entry, cur_src_off)
                                .ok_or(GpuError::OutOfRange)?;
                        let ov_rem = ov_end - cur_src_off;
                        (
                            chunk_buf,
                            off_in_chunk,
                            rem.min(ov_rem).min(chunk_avail),
                            true,
                        )
                    }
                } else {
                    (src_id, cur_src_off, rem, false)
                };
            let (eff_dst_id, eff_dst_off, dst_avail) = match dst_shadow.as_deref() {
                Some(entry) => {
                    resolve_shadow_chunk_span(entry, cur_dst_off).ok_or(GpuError::OutOfRange)?
                }
                None => (dst_id, cur_dst_off, rem),
            };
            let span = rem.min(src_avail).min(dst_avail);
            if span == 0 {
                return Err(GpuError::OutOfRange);
            }
            if this_src_shadowed {
                any_src_shadowed = true;
            } else if src_shadow.is_some() {
                any_src_guest_fallback = true;
            }
            copies.push(BufferCopy::new(
                BufferRange::new(eff_src_id, eff_src_off, span),
                eff_dst_id,
                eff_dst_off,
            ));
            copied += span;
        }
        Ok(ShadowAwareBufferCopyPlan {
            copies,
            src_shadowed: any_src_shadowed,
            src_guest_fallback: any_src_guest_fallback,
            dst_shadowed: dst_shadow.is_some(),
        })
    }

    /// Access the attached [`DeviceTimeline`], if wired.
    #[inline]
    pub(crate) fn device_timeline(&self) -> Option<&Arc<DeviceTimeline>> {
        self.core.device_timeline.get()
    }

    /// Override the bounded fence wait timeout used by [`Self::ensure_shadow`] (for tests and
    /// diagnostics).
    pub fn set_initial_fill_timeout(&self, timeout: Duration) {
        let ns = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
        self.core
            .initial_fill_timeout_ns
            .store(ns, Ordering::Release);
    }

    fn configured_initial_fill_timeout(&self) -> Duration {
        Duration::from_nanos(self.core.initial_fill_timeout_ns.load(Ordering::Acquire))
    }

    /// Monotonic generation counter bumped whenever a shadow entry is created, replaced, or
    /// evicted. Used to invalidate root-flush caches and GPU VA->BDA table snapshots.
    #[inline]
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.core.generation.load(Ordering::Acquire)
    }

    /// Lock-free fast check returning `true` when at least one shadow entry is live.
    #[inline]
    #[must_use]
    pub fn has_any(&self) -> bool {
        self.core.query.has_shadows.load(Ordering::Acquire)
    }

    /// Lock-free count of currently live shadowed slab entries (`#1064`).
    #[inline]
    #[must_use]
    pub fn live_slab_count(&self) -> usize {
        self.core.query.live_slab_count.load(Ordering::Acquire)
    }

    /// Look up the live shadow entry for `slab_id`, if any.
    #[must_use]
    pub fn get(&self, slab_id: BufferId) -> Option<Arc<ShadowArenaEntry>> {
        if !self.has_any() {
            return None;
        }
        let state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        state.entries.get(&slab_id).cloned()
    }

    /// Return `true` when a live shadow entry already exists for `slab_id` and matches its
    /// current `(guest_base, slab_size, slab_generation)` metadata in [`BufferAddressRegistry`].
    #[must_use]
    pub fn has_current_shadow(&self, slab_id: BufferId) -> bool {
        if !self.has_any() {
            return false;
        }
        let state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let Some(existing) = state.entries.get(&slab_id) else {
            return false;
        };
        let Some(raw) = self.core.buffer_addrs.lookup_backing_by_id(slab_id) else {
            return false;
        };
        existing.guest_base == raw.base
            && existing.slab_size == raw.size
            && existing.slab_generation == raw.seq
    }

    /// Return `true` when `subrange` still references the currently live shadow entry for
    /// `subrange.slab_id` with matching `entry_id` and a live chunk `subrange.chunk_buffer_id`
    /// covering `[subrange.chunk_offset .. subrange.chunk_offset + subrange.len)` (`#1046`).
    #[must_use]
    pub fn is_subrange_live(&self, subrange: &MutatingShadowSubrange) -> bool {
        if !self.has_any() {
            return false;
        }
        let state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let Some(entry) = state.entries.get(&subrange.slab_id) else {
            return false;
        };
        if entry.entry_id != subrange.entry_id {
            return false;
        }
        entry.chunks.iter().any(|c| {
            c.buffer_id == subrange.chunk_buffer_id
                && subrange
                    .chunk_offset
                    .checked_add(subrange.len)
                    .is_some_and(|end| end <= c.size)
        })
    }

    /// Snapshot all live shadow entries as a VA-table override map keyed by slab `BufferId`.
    ///
    /// Lock-free and allocation-free when no shadow entries exist.
    #[must_use]
    pub fn snapshot_va_overrides(&self) -> HashMap<BufferId, ShadowVaOverride> {
        if !self.has_any() {
            return HashMap::new();
        }
        let state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        state
            .entries
            .iter()
            .map(|(&id, entry)| (id, entry.to_va_override()))
            .collect()
    }

    /// Resolve a bound root descriptor referencing `slab_id` to its shadow `(bda, size, chunk_id)`.
    ///
    /// Fails closed with [`ShadowResolveError::CrossesChunkBoundary`] when `[offset, offset + size)`
    /// crosses a chunk boundary.
    pub fn resolve_root_descriptor(
        &self,
        slab_id: BufferId,
        orig_host_addr: u64,
        size: u64,
    ) -> Result<(u64, u64, BufferId), ShadowResolveError> {
        if !self.has_any() {
            return Err(ShadowResolveError::NotShadowed);
        }
        let state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let Some(entry) = state.entries.get(&slab_id) else {
            return Err(ShadowResolveError::NotShadowed);
        };
        entry.resolve_host_addr(orig_host_addr, size)
    }

    /// Resolve a raw host BDA during command-list replay when only `(address, size)` is retained.
    ///
    /// Returns `Ok(Some((shadow_bda, shadow_size)))` if `orig_host_addr` falls inside a live
    /// shadowed slab's original host BDA range, `Ok(None)` if it does not match any live shadowed
    /// slab (idempotent for already-redirected shadow BDAs), or `Err(CrossesChunkBoundary)` if a
    /// matching descriptor crosses a chunk boundary.
    pub fn resolve_by_slab_bda(
        &self,
        orig_host_addr: u64,
        size: u64,
    ) -> Result<Option<(u64, u64)>, ShadowResolveError> {
        if !self.has_any() {
            return Ok(None);
        }
        let state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        for entry in state.entries.values() {
            if let Some(end) = entry.slab_host_bda.checked_add(entry.total_bytes)
                && orig_host_addr >= entry.slab_host_bda
                && orig_host_addr < end
            {
                let (bda, sz, _) = entry.resolve_host_addr(orig_host_addr, size)?;
                return Ok(Some((bda, sz)));
            }
        }
        Ok(None)
    }

    /// Ensure a retained GPU-only shadow arena exists for `slab_id`, allocating chunked
    /// `MemoryClass::Device` buffers at `host.features().max_buffer_bytes`, immediately submitting
    /// a one-way `CommandListKind::Copy` fill (`guest slab -> shadow chunks`) with a bounded fence
    /// wait, and revalidating `(guest_base, slab_size, slab_generation)` before publication.
    ///
    /// Must be called **outside** the command-list `recording` mutex. Never holds
    /// [`ShadowArenaOwner`] or [`BufferAddressRegistry`] locks across GPU buffer allocation or
    /// fence waits, and coordinates concurrent creation per `slab_id` without serializing distinct
    /// slabs.
    pub fn ensure_shadow(&self, slab_id: BufferId) -> GpuResult<ShadowArenaEnsureOutcome> {
        self.ensure_shadow_with_timeout(slab_id, self.configured_initial_fill_timeout())
    }

    /// Same as [`Self::ensure_shadow`] with an explicit bounded fence wait `timeout`.
    pub fn ensure_shadow_with_timeout(
        &self,
        slab_id: BufferId,
        timeout: Duration,
    ) -> GpuResult<ShadowArenaEnsureOutcome> {
        for _attempt in 0..3 {
            // Fast path: already shadowed at the current `(guest_base, slab_size, seq)`.
            {
                let state = self
                    .core
                    .query
                    .state
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                if state.retired_for_drop {
                    return Err(GpuError::DeviceLost);
                }
                let Some(raw) = self.core.buffer_addrs.lookup_backing_by_id(slab_id) else {
                    return Err(GpuError::InvalidHandle);
                };
                if raw.size == 0 {
                    return Err(GpuError::InvalidArgument("shadow slab has zero size"));
                }
                if let Some(existing) = state.entries.get(&slab_id)
                    && existing.guest_base == raw.base
                    && existing.slab_size == raw.size
                    && existing.slab_generation == raw.seq
                {
                    return Ok(ShadowArenaEnsureOutcome {
                        created_new: false,
                        refreshed: false,
                        entry: Arc::clone(existing),
                    });
                }
            }

            enum FlightRole {
                Leader(Arc<SlabInFlight>),
                Waiter(Arc<SlabInFlight>),
            }

            let role = {
                let mut map = self
                    .core
                    .in_flight
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                if let Some(existing) = map.get(&slab_id) {
                    FlightRole::Waiter(Arc::clone(existing))
                } else {
                    let slot = Arc::new(SlabInFlight {
                        state: Mutex::new(SlabInFlightState {
                            done: false,
                            result: None,
                        }),
                        cv: Condvar::new(),
                    });
                    map.insert(slab_id, Arc::clone(&slot));
                    FlightRole::Leader(slot)
                }
            };

            match role {
                FlightRole::Waiter(slot) => {
                    let res = {
                        let mut st = slot.state.lock().unwrap_or_else(|p| p.into_inner());
                        while !st.done {
                            st = slot.cv.wait(st).unwrap_or_else(|p| p.into_inner());
                        }
                        st.result.unwrap_or(Err(GpuError::InvalidHandle))
                    };
                    match res {
                        Ok(()) => continue,
                        Err(err) => return Err(err),
                    }
                }
                FlightRole::Leader(slot) => {
                    let guard = SingleFlightGuard {
                        core: &self.core,
                        slab_id,
                        slot,
                        completed: false,
                    };
                    let outcome = self.core.build_and_publish_shadow(slab_id, timeout);
                    guard.finish(outcome.as_ref().map(|_| ()).map_err(|&e| e));
                    return outcome;
                }
            }
        }
        Err(GpuError::InvalidHandle)
    }

    /// Evict the shadow entry for `slab_id` (if present), bump the generation counter so VA tables
    /// and root flushes observe the eviction, and retire all chunk buffers via
    /// [`DeferredBufferReaper`].
    pub fn evict_shadow(&self, slab_id: BufferId) -> bool {
        self.core.evict_shadow(slab_id)
    }

    /// Record an admitted mutating shadow root-descriptor subrange (bounded to
    /// [`MAX_RECORDED_MUTATING_SHADOW_SUBRANGES`] distinct `(slab_id, entry_id, slab_offset, len)`
    /// entries with `len <= MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES`) for `#1016`'s BVH
    /// validator.
    pub fn record_mutating_subrange(
        &self,
        slab_id: BufferId,
        orig_host_addr: u64,
        bound_size: u64,
    ) {
        let _ = self.record_and_resolve_mutating_subrange(slab_id, orig_host_addr, bound_size);
    }

    /// Resolve a mutating shadow root-descriptor subrange and record it in the arena-wide bounded
    /// list (deduplicated by `(slab_id, entry_id, slab_offset, len)` keeping the maximum clamped
    /// `allocation_len`).
    ///
    /// Always returns the resolved [`MutatingShadowSubrange`] when the slab/offset is valid — even
    /// after the arena-wide lifetime list reaches its cap — so per-command-list tracking in
    /// `#1016` remains exact for each submitted batch.
    pub(crate) fn record_and_resolve_mutating_subrange(
        &self,
        slab_id: BufferId,
        orig_host_addr: u64,
        bound_size: u64,
    ) -> Option<MutatingShadowSubrange> {
        if !self.has_any() {
            return None;
        }
        let mut state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let entry = state.entries.get(&slab_id)?;
        let entry_id = entry.entry_id;
        let slab_offset = orig_host_addr.checked_sub(entry.slab_host_bda)?;
        let chunk = entry.chunks.iter().find(|c| {
            slab_offset >= c.offset
                && c.offset
                    .checked_add(c.size)
                    .is_some_and(|end| slab_offset < end)
        })?;
        let chunk_buffer_id = chunk.buffer_id;
        let chunk_offset = slab_offset - chunk.offset;
        let max_len = (chunk.size - chunk_offset).min(MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES);
        let len = bound_size.min(max_len);
        if len == 0 {
            return None;
        }
        let remaining_allocation = entry
            .slab_size
            .min(entry.total_bytes)
            .saturating_sub(slab_offset);
        let allocation_len = bound_size.min(remaining_allocation).max(len);
        let subrange = MutatingShadowSubrange {
            slab_id,
            entry_id,
            chunk_buffer_id,
            slab_offset,
            chunk_offset,
            len,
            allocation_len,
        };
        push_or_merge_mutating_subrange(&mut state.mutating_subranges, subrange);
        Some(subrange)
    }

    /// Snapshot the bounded list of admitted mutating shadow subranges (`#1016`).
    #[must_use]
    pub fn recorded_mutating_subranges(&self) -> Vec<MutatingShadowSubrange> {
        let state = self
            .core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        state.mutating_subranges.clone()
    }

    /// Retire every retained shadow chunk buffer into [`DeferredBufferReaper`] so
    /// `DeviceState::drop` destroys them under its single `wait_idle()` quiesce pass.
    pub(crate) fn retire_all_for_device_drop(&self) {
        self.core.retire_all_for_device_drop();
    }

    /// Test helper holding the query state mutex to deterministically exercise VEH-safe
    /// lock-contention paths (`#1050`).
    #[cfg(test)]
    pub(crate) fn lock_query_state_for_test(&self) -> impl Drop + '_ {
        self.core
            .query
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    }
}

impl Drop for ShadowArenaOwner {
    fn drop(&mut self) {
        self.core.retire_all_for_device_drop();
        unregister_active_shadow_arena(&self.core.query);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::mock::MockHost;

    #[test]
    fn record_mutating_subrange_captures_remaining_allocation_len() {
        let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let reaper = Arc::new(DeferredBufferReaper::new_detached());
        let owner = ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        );

        let slab_size: u64 = 256 * 1024; // 256 KiB (> 64 KiB readback cap)
        let slab_buf = host
            .create_buffer(
                &BufferDesc::new(
                    slab_size,
                    BufferUsage {
                        shader_read: true,
                        unordered_access: true,
                        copy_source: true,
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("create slab");
        let slab_bda = host.buffer_address(slab_buf).expect("slab bda");
        buffer_addrs.insert_uma_slab(0x4000_0000, slab_size, slab_buf);

        let outcome = owner.ensure_shadow(slab_buf).expect("ensure shadow");

        // 1. Bound span larger than the 64 KiB readback window but within the slab:
        //    `len` caps at 64 KiB, `allocation_len` preserves the full bound span (160 KiB).
        let sub_large = owner
            .record_and_resolve_mutating_subrange(slab_buf, slab_bda + 4096, 160 * 1024)
            .expect("large subrange");
        assert_eq!(sub_large.entry_id, outcome.entry.entry_id);
        assert_eq!(sub_large.slab_offset, 4096);
        assert_eq!(sub_large.len, MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES);
        assert_eq!(sub_large.allocation_len, 160 * 1024);
        assert!(sub_large.allocation_len >= sub_large.len);

        // 2. Bound span larger than remaining slab bytes clamps `allocation_len` to remaining slab.
        let sub_clamped = owner
            .record_and_resolve_mutating_subrange(slab_buf, slab_bda + 128 * 1024, 512 * 1024)
            .expect("clamped subrange");
        assert_eq!(sub_clamped.slab_offset, 128 * 1024);
        assert_eq!(sub_clamped.len, MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES);
        assert_eq!(sub_clamped.allocation_len, slab_size - 128 * 1024);

        // 3. Bound span smaller than 64 KiB: both `len` and `allocation_len` equal bound span.
        let sub_small = owner
            .record_and_resolve_mutating_subrange(slab_buf, slab_bda + 8192, 2048)
            .expect("small subrange");
        assert_eq!(sub_small.len, 2048);
        assert_eq!(sub_small.allocation_len, 2048);

        // 4. Same canonical `(slab_id, entry_id, slab_offset, len)` with a larger `allocation_len`
        //    merges in place keeping max `allocation_len` (no double-counting).
        let sub_diff_alloc = owner
            .record_and_resolve_mutating_subrange(slab_buf, slab_bda + 4096, 200 * 1024)
            .expect("merged allocation_len subrange");
        assert_eq!(
            sub_diff_alloc.len,
            MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES
        );
        assert_eq!(sub_diff_alloc.allocation_len, 200 * 1024);

        let recorded = owner.recorded_mutating_subranges();
        assert_eq!(recorded.len(), 3);
        assert_eq!(recorded[0], sub_diff_alloc);
        assert_eq!(recorded[1], sub_clamped);
        assert_eq!(recorded[2], sub_small);

        host.destroy_buffer(slab_buf);
    }
}
