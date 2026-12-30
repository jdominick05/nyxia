//! Device-scoped `ShadowArenaOwner`, lazy chunk allocation, range promotion, explicit CPU
//! invalidation, eviction, and non-blocking VEH VA membership queries (`#1015`, `#1046`, `#1066`,
//! `#1070`, `#1072`).

mod allocation;
mod pre_submit;
mod promotion;
mod records;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock, Weak};
use std::time::{Duration, Instant};

use gantry_host_api::command::CommandListKind;
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
use gantry_host_api::{BufferId, CommandListId, GpuError, GpuResult, HostGpu};

use super::diag::{
    ShadowOwnershipTelemetry, record_global_shadow_coherent_page_invalidations,
    record_global_shadow_cpu_invalidation, record_global_shadow_pre_submit_flush,
    record_global_shadow_promotion,
};
use super::extent_diag::{ExtentDiag, ExtentSource};
use super::late_write::{LateWriteProbe, LateWriteQueue, LateWriteSource};
use super::ledger::ShadowTileHistory;
use super::ownership::{
    PromoteMode, RangeClassification, RangeOwner, SlabOwnershipMap, hash_page_bytes,
    merge_into_sorted_spans, normalize_spans, subtract_sorted_spans,
};
use super::walk::hashed_subpages;
use super::written::{STAGING_UNWAITED_BYTES, WrittenCopies};
use super::{
    DEFAULT_SHADOW_INITIAL_FILL_TIMEOUT, MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES,
    MAX_RECORDED_MUTATING_SHADOW_SUBRANGES, MAX_RECORDED_RT_BUILDER_SUBRANGES, PAGE_HASH_UNTRACKED,
};
use crate::cmdlist::uma::{BufferAddressRegistry, ShadowEvictTarget};
use crate::exports::{
    GuestAllocationOrigin, GuestAllocationOriginQueryCallback, GuestMemoryPinner,
    VirtualAllocationQueryCallback,
};
use crate::mem_ledger::{TileBitmap, TileRecord};
use crate::queue::ScratchBufferReaper;
use crate::resource::{
    CpuShadowIndex, DeferredBufferReaper, DeviceTimeline, InflightSample,
    is_committed_readable_guest_range,
};
use crate::trace::{RebarTelemetry, ShadowSlabOriginSnapshot, ShadowSlabOriginStats};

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
    /// Authoritative range-level CPU/GPU ownership map over `[0, total_bytes)` (`#1066`).
    /// Starts 100% [`RangeOwner::Guest`] (empty `shadow_ranges`) on lazy creation or refresh.
    pub(super) ownership: Mutex<SlabOwnershipMap>,
    /// Guest allocation origin, classified once after the entry is published.
    pub(super) origin: OnceLock<GuestAllocationOrigin>,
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

    /// Resolve a slab-relative `(offset, size)` range to `(chunk_buffer_id, offset_in_chunk, shadow_bda)`.
    ///
    /// Fails closed with [`ShadowResolveError::CrossesChunkBoundary`] when `[offset, offset + size)`
    /// spans more than one shadow chunk.
    pub fn resolve_chunk_range(
        &self,
        offset: u64,
        size: u64,
    ) -> Result<(BufferId, u64, u64), ShadowResolveError> {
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
        Ok((chunk.buffer_id, off_in_chunk, bda))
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

    /// Compute the remaining bytes inside the shadow chunk containing `offset`, or `0` if out of
    /// range.
    #[must_use]
    pub fn chunk_remaining(&self, offset: u64) -> u64 {
        let Some(chunk) = self.chunks.iter().find(|c| {
            offset >= c.offset && c.offset.checked_add(c.size).is_some_and(|end| offset < end)
        }) else {
            return 0;
        };
        chunk.size.saturating_sub(offset - chunk.offset)
    }

    /// Export a range-partitioned VA-table override descriptor for this shadowed slab (`#1066`).
    #[must_use]
    pub fn to_va_override(&self) -> ShadowVaOverride {
        let shadow_ranges = {
            let map = self.ownership.lock().unwrap_or_else(|p| p.into_inner());
            map.ranges().iter().map(|r| (r.start, r.end)).collect()
        };
        ShadowVaOverride {
            guest_base: self.guest_base,
            slab_size: self.slab_size,
            slab_generation: self.slab_generation,
            slab_host_bda: self.slab_host_bda,
            chunks: self
                .chunks
                .iter()
                .map(|c| (c.offset, c.size, c.shadow_bda))
                .collect(),
            shadow_ranges,
        }
    }

    /// Classify `[start, end)` against this slab's [`SlabOwnershipMap`].
    #[must_use]
    pub fn classify_range(&self, start: u64, end: u64) -> RangeClassification {
        self.ownership
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .classify(start, end)
    }

    /// Return the sorted, disjoint `Guest`-owned gaps in `[start, end)`.
    #[must_use]
    pub fn guest_gaps(&self, start: u64, end: u64) -> Vec<(u64, u64)> {
        self.ownership
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .guest_gaps(start, end)
    }

    /// Return the sorted, disjoint sub-intervals of `[start, end)` owned by `Shadow`.
    #[must_use]
    pub fn overlapping_shadow_ranges(&self, start: u64, end: u64) -> Vec<(u64, u64)> {
        self.ownership
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .overlapping_shadow_ranges(start, end)
    }

    /// Partition `[start, end)` (clamped to `[0, total_bytes]`) into contiguous ascending
    /// `(sub_start, sub_end, owner)` spans according to this slab's [`SlabOwnershipMap`].
    #[must_use]
    pub fn partition_range(&self, start: u64, end: u64) -> Vec<(u64, u64, RangeOwner)> {
        self.ownership
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .partition_range(start, end)
    }

    /// Compatibility helper returning [`Self::overlapping_shadow_ranges`].
    #[must_use]
    pub fn overlapping_written_intervals(&self, start: u64, end: u64) -> Vec<(u64, u64)> {
        self.overlapping_shadow_ranges(start, end)
    }

    /// Record `[slab_offset, slab_offset + len)` as `Shadow`-owned without emitting a GPU copy
    /// (test-only metadata helper; runtime paths MUST use
    /// [`ShadowArenaOwner::promote_range_to_shadow`] so any unpromoted or cap-merged gaps are
    /// copied `guest -> shadow` in-band before transitioning ownership).
    #[cfg(test)]
    pub fn record_written_range(&self, slab_offset: u64, len: u64) -> bool {
        if len == 0 || self.total_bytes == 0 {
            return false;
        }
        let end = slab_offset.saturating_add(len);
        self.ownership
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .promote(slab_offset, end, &mut |_, _| PAGE_HASH_UNTRACKED)
    }

    /// Override this entry's [`SlabOwnershipMap`] cap in unit tests so cap-merge gap-promotion
    /// paths can be exercised deterministically at small range counts (`#1070`).
    #[cfg(test)]
    pub(crate) fn set_max_ownership_ranges_for_test(&self, max_ranges: usize) {
        self.ownership
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .set_max_ranges_for_test(max_ranges);
    }

    /// Snapshot all currently `Shadow`-owned intervals `(start, end)` on this shadow entry.
    #[must_use]
    pub fn shadow_ranges_snapshot(&self) -> Vec<(u64, u64)> {
        self.ownership
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .ranges()
            .iter()
            .map(|r| (r.start, r.end))
            .collect()
    }

    /// Compatibility test snapshot returning [`Self::shadow_ranges_snapshot`].
    #[cfg(test)]
    #[must_use]
    pub fn written_intervals_snapshot(&self) -> Vec<(u64, u64)> {
        self.shadow_ranges_snapshot()
    }
}

/// Immutable per-slab override passed into `build_va_table_snapshot_with_overrides` so every
/// VA-translated reader/writer (including software BVH traversal) resolves `Owner::Guest` ranges
/// to live guest slab BDA (`VA_ENTRY_FLAG_WRITE_PROTECTED`) and `Owner::Shadow` ranges to writable
/// GPU-only shadow chunk BDA(s) (`#1066`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShadowVaOverride {
    /// Expected `RawBackingEntry::base`.
    pub guest_base: u64,
    /// Expected `RawBackingEntry::size`.
    pub slab_size: u64,
    /// Expected `RawBackingEntry::seq`.
    pub slab_generation: u64,
    /// Verified non-zero host BDA of the underlying live guest slab buffer.
    pub slab_host_bda: u64,
    /// Ordered shadow chunk tuples `(slab_offset, chunk_size, shadow_bda)`.
    pub chunks: Vec<(u64, u64, u64)>,
    /// Sorted, disjoint, coalesced slab-relative half-open `Shadow`-owned byte intervals
    /// `(start, end)`. Every byte outside `shadow_ranges` is `Owner::Guest`.
    pub shadow_ranges: Vec<(u64, u64)>,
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

/// Lightweight coalesced `(slab_id, entry_id, slab_offset, len)` span recorded for
/// `rt_va_builder` dispatches when `NYXIA_RT_DIAG_VALIDATE=1` so `tlas_builder_overlap` never
/// silently truncates at [`MAX_RECORDED_MUTATING_SHADOW_SUBRANGES`] (`#1118`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RtBuilderSubrange {
    pub(crate) slab_id: BufferId,
    pub(crate) entry_id: u64,
    pub(crate) slab_offset: u64,
    pub(crate) len: u64,
}

/// Insert `sub` into a coalesced [`RtBuilderSubrange`] list capped at
/// [`MAX_RECORDED_RT_BUILDER_SUBRANGES`].
///
/// Overlapping or directly adjacent spans sharing `(slab_id, entry_id)` are merged transitively.
/// When a new disjoint span would exceed the cap, `*dropped` is incremented so truncation is never
/// silent (`#1118`).
pub(crate) fn push_or_merge_rt_builder_subrange(
    list: &mut Vec<RtBuilderSubrange>,
    dropped: &mut u64,
    sub: RtBuilderSubrange,
) {
    if sub.len == 0 {
        return;
    }
    let mut new_start = sub.slab_offset;
    let mut new_end = sub.slab_offset.saturating_add(sub.len);
    if new_end <= new_start {
        return;
    }
    let mut merged_idx: Option<usize> = None;
    let mut i = 0;
    while i < list.len() {
        let ex = list[i];
        if ex.slab_id == sub.slab_id && ex.entry_id == sub.entry_id {
            let ex_start = ex.slab_offset;
            let ex_end = ex.slab_offset.saturating_add(ex.len);
            if ex_end >= new_start && new_end >= ex_start {
                new_start = new_start.min(ex_start);
                new_end = new_end.max(ex_end);
                if merged_idx.is_none() {
                    merged_idx = Some(i);
                    i += 1;
                } else {
                    list.swap_remove(i);
                }
                continue;
            }
        }
        i += 1;
    }
    if let Some(idx) = merged_idx {
        list[idx] = RtBuilderSubrange {
            slab_id: sub.slab_id,
            entry_id: sub.entry_id,
            slab_offset: new_start,
            len: new_end - new_start,
        };
        return;
    }
    if list.len() < MAX_RECORDED_RT_BUILDER_SUBRANGES {
        list.push(RtBuilderSubrange {
            slab_id: sub.slab_id,
            entry_id: sub.entry_id,
            slab_offset: new_start,
            len: new_end - new_start,
        });
    } else {
        *dropped = dropped.saturating_add(1);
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
pub(super) struct ShadowArenaState {
    pub(super) entries: HashMap<BufferId, Arc<ShadowArenaEntry>>,
    mutating_subranges: Vec<MutatingShadowSubrange>,
    rt_builder_subranges: Vec<RtBuilderSubrange>,
    rt_builder_subranges_dropped: u64,
    retired_for_drop: bool,
}

/// Lightweight POD query slice registered weakly in [`ACTIVE_SHADOW_ARENAS`] so Windows VEH
/// handlers can inspect shadowed guest VA membership strictly via `try_lock` / `try_read` without
/// ever blocking or retaining strong handles to `HostGpu`, `BufferAddressRegistry`, or
/// `DeferredBufferReaper` (`#1046`, `#1050`).
pub(super) struct ShadowArenaQueryState {
    /// Lock-free fast-path indicator (`false` while no shadow entries exist).
    pub(super) has_shadows: AtomicBool,
    /// Lock-free count of live shadowed slab entries (for lightweight diagnostics, `#1064`).
    live_slab_count: AtomicUsize,
    pub(super) state: Mutex<ShadowArenaState>,
    /// Weak handle to the device's [`BufferAddressRegistry`] for non-blocking `sparse_aliases`
    /// resolution in [`try_query_shadowed_guest_va`]. Guaranteed strongly held by
    /// `ShadowArenaCore` while registered in [`ACTIVE_SHADOW_ARENAS`] because
    /// [`ShadowArenaOwner::drop`] unregisters under the write lock before dropping `core`.
    buffer_addrs: Weak<BufferAddressRegistry>,
    /// Ever-promoted tiles of published slabs, kept after an entry is retired. A leaf lock:
    /// never held with `state` or an entry's `ownership`.
    pub(super) tile_history: Mutex<ShadowTileHistory>,
}

impl ShadowArenaQueryState {
    fn new(buffer_addrs: Weak<BufferAddressRegistry>) -> Self {
        Self {
            has_shadows: AtomicBool::new(false),
            live_slab_count: AtomicUsize::new(0),
            state: Mutex::new(ShadowArenaState::default()),
            buffer_addrs,
            tile_history: Mutex::default(),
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

/// Every live device's query state, for the memory ledger walk.
pub(super) fn live_shadow_arena_queries() -> Vec<Arc<ShadowArenaQueryState>> {
    let Some(registry) = ACTIVE_SHADOW_ARENAS.get() else {
        return Vec::new();
    };
    let guard = registry.read().unwrap_or_else(|p| p.into_inner());
    guard.iter().filter_map(Weak::upgrade).collect()
}

/// Non-blocking variant of [`live_shadow_arena_queries`]. Returns `None` if a writer holds the
/// active-arena registry lock.
pub(super) fn try_live_shadow_arena_queries() -> Option<Vec<Arc<ShadowArenaQueryState>>> {
    let Some(registry) = ACTIVE_SHADOW_ARENAS.get() else {
        return Some(Vec::new());
    };
    let guard = match registry.try_read() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    Some(guard.iter().filter_map(Weak::upgrade).collect())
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
/// `UpdatePageMappingsX` sparse alias resolved through `BufferAddressRegistry::try_translate_lookup_va`)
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

/// Deferred `S_guest -> S_shadow` promotion gap copy queued at record time and flushed strictly
/// before `reconcile_heaps_for_submit` and `CL[0]` in `ExecuteCommandLists` (`#1095`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingShadowCopy {
    slab_id: BufferId,
    entry_id: u64,
    start: u64,
    end: u64,
}

/// The guest to shadow copies the next pre-submit flush makes.
#[derive(Default)]
pub(super) struct PendingCopies {
    /// Promotion gaps, copied from guest memory as it is when the list runs.
    live: Vec<PendingShadowCopy>,
    /// What the CPU wrote into `Shadow` parts, copied aside. They go after `live`.
    pub(super) written: WrittenCopies,
    /// Entries of `written` that a flush has taken and not finished.
    written_in_flight: usize,
}

pub(super) struct ShadowArenaCore {
    host: Arc<dyn HostGpu>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    deferred_buffer_reaper: Arc<DeferredBufferReaper>,
    device_timeline: OnceLock<Arc<DeviceTimeline>>,
    virtual_allocation_query: OnceLock<VirtualAllocationQueryCallback>,
    allocation_origin_query: OnceLock<GuestAllocationOriginQueryCallback>,
    memory_pinner: OnceLock<Arc<dyn GuestMemoryPinner>>,
    origin_stats: Arc<ShadowSlabOriginStats>,
    rebar_telemetry: OnceLock<Arc<RebarTelemetry>>,
    fallback_rebar_telemetry: Arc<RebarTelemetry>,
    /// Monotonic generation bumped on every shadow creation, replacement, eviction, promotion,
    /// invalidation, or teardown.
    pub(super) generation: AtomicU64,
    /// Monotonic unique ID assigned to each newly created/refreshed [`ShadowArenaEntry`].
    next_entry_id: AtomicU64,
    /// Retained timeout setting (kept for API compatibility; lazy allocation does not wait).
    initial_fill_timeout_ns: AtomicU64,
    /// Monotonic epoch bumped on submission, fence completion, or explicit unmap so
    /// `ShadowArenaOwner::reconcile_coherent_cpu_writes` deduplicates redundant back-to-back
    /// dispatch polls within the same CPU epoch.
    pub(super) reconcile_epoch: AtomicU64,
    /// Last `reconcile_epoch` reconciled by `ShadowArenaOwner::reconcile_coherent_cpu_writes`.
    pub(super) last_reconciled_epoch: AtomicU64,
    /// Held over a reconcile walk, so that threads that ask at once share one. Taken before the
    /// walk's own locks and by nothing else.
    pub(super) reconcile_walk: Mutex<()>,
    /// Diagnostic telemetry counters (exposed via `summary.json` and `device_lost_shadow_diag`).
    promotions: AtomicU64,
    pub(super) gap_copies: AtomicU64,
    cpu_invalidations: AtomicU64,
    pub(super) coherent_page_invalidations: AtomicU64,
    pre_submit_flushes: AtomicU64,
    pre_submit_copy_bytes: AtomicU64,
    /// Leaf queue of deferred `S_guest -> S_shadow` gap copies awaiting pre-submit flush (`#1095`).
    ///
    /// Lock order: strict leaf mutex (may be acquired inside `entry.ownership.lock()` or
    /// `pre_submit_flush_gate`, NEVER acquires any other lock, NEVER held across host calls).
    pub(super) pending_pre_submit_copies: Mutex<PendingCopies>,
    /// Written copies queued or in flight, kept with the queue; see [`Self::note_written_pending`].
    written_pending: AtomicUsize,
    /// Staged bytes submitted since the last copy list that was waited for. Only the holder of
    /// `pre_submit_flush_gate` changes it.
    staged_unwaited: AtomicU64,
    /// Count of queued plus taken but not yet submitted pre-submit shadow copies (`#1095`).
    /// Incremented on enqueue while holding `entry.ownership` and decremented only once the copy
    /// list is on the host queue (or retired entries are dropped) inside `pre_submit_flush_gate`,
    /// so a concurrent queue cannot put its batch in front of the copy through an unlocked
    /// fast-path check.
    pending_or_in_flight_pre_submit_copies: AtomicUsize,
    /// Serializes pre-submit copy flushes across concurrent queues (`#1095`).
    ///
    /// Lock order: only the submit gate ([`ShadowArenaOwner::lock_submit_gate`]) is outside it.
    /// NEVER acquired while holding `ShadowArena` state, `entry.ownership`,
    /// `heap_reconcile_gate`, `queue.timeline`, or command-list `rec` locks.
    pre_submit_flush_gate: Mutex<()>,
    pub(super) query: Arc<ShadowArenaQueryState>,
    /// Per-slab single-flight map coordinating concurrent creations of the same `slab_id` without
    /// serializing distinct slabs or holding locks across GPU allocations.
    in_flight: Mutex<HashMap<BufferId, Arc<SlabInFlight>>>,
    /// Coordinates submit-time in-place descriptor heap patching (exclusive `write()` guard across
    /// Phase D's final ticket snapshot, drain, and `host.write_descriptors`) with concurrent queue
    /// submissions referencing shadow-tracked heaps (shared `read()` guard strictly around
    /// `{ host.submit(...); record_heap_submit_ticket(...); }`) (`#1084`).
    ///
    /// Lock order: `heap_reconcile_gate` -> `queue.timeline` (on normal submit) /
    /// `HEAP_SHADOW_TICKETS` (dropped immediately) -> `heap.slots` -> `heap.buffer_view_meta`.
    /// Never acquired while holding `queue.timeline`, `heap.slots`, or `heap.buffer_view_meta`.
    heap_reconcile_gate: RwLock<()>,
    /// CPU `Map` shadows of committed `Upload` buffers, read by Loop 3 (`#1147`).
    cpu_shadows: Arc<CpuShadowIndex>,
    /// Diagnostic submit-time recheck queue for Loop 3 (`#1147`).
    late_writes: LateWriteQueue,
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

    fn transition_to_submitted(mut self, reaper: &Arc<ScratchBufferReaper>, ticket: u64) {
        if let Some(tl) = self.timeline.take()
            && self.epoch != 0
        {
            tl.transition_epoch_to_submitted(self.epoch, reaper, ticket);
            self.epoch = 0;
        }
    }
}

impl Drop for CopyEpochPinGuard<'_> {
    fn drop(&mut self) {
        if let Some(tl) = self.timeline.take()
            && self.epoch != 0
        {
            tl.release_recording_epoch(self.epoch);
            self.epoch = 0;
        }
    }
}

impl ShadowArenaCore {
    /// Count pages found written by the CPU while `Shadow`.
    pub(super) fn note_written_pages(&self, pages: u64) {
        if pages > 0 {
            self.coherent_page_invalidations
                .fetch_add(pages, Ordering::Relaxed);
            record_global_shadow_coherent_page_invalidations(pages);
        }
    }

    #[inline]
    fn rebar_telemetry_arc(&self) -> &Arc<RebarTelemetry> {
        self.rebar_telemetry
            .get()
            .unwrap_or(&self.fallback_rebar_telemetry)
    }

    fn evict_shadow(&self, slab_id: BufferId) -> bool {
        let removed = {
            let mut state = self.query.state.lock().unwrap_or_else(|p| p.into_inner());
            let old = state.entries.remove(&slab_id);
            if old.is_some() {
                state.rt_builder_subranges.retain(|r| r.slab_id != slab_id);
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
            state.rt_builder_subranges.clear();
            state.rt_builder_subranges_dropped = 0;
            self.query.live_slab_count.store(0, Ordering::Release);
            self.query.has_shadows.store(false, Ordering::Release);
            self.generation.fetch_add(1, Ordering::AcqRel);
        }
        for (buf_id, size) in to_retire {
            self.deferred_buffer_reaper
                .retire_buffer(&*self.host, buf_id, size);
        }
    }

    /// Return `true` iff both `virtual_allocation_query` and `memory_pinner` are wired so guest
    /// RAM sub-pages can be safely pinned and hashed (`#1070`).
    #[inline]
    pub(super) fn can_hash_guest_memory(&self) -> bool {
        self.virtual_allocation_query.get().is_some() && self.memory_pinner.get().is_some()
    }

    /// Safely hash the exact clamped guest-RAM sub-range `[guest_base + sub_start .. guest_base + sub_end)`
    /// strictly outside all arena locks (`#1070`).
    ///
    /// Fails closed to [`PAGE_HASH_UNTRACKED`] (`0`) whenever `virtual_allocation_query` OR
    /// `memory_pinner` is absent, or when the sub-range is uncommitted, unreadable, or unpinnable
    /// (never dereferencing guest memory without an active `GuestMemoryPin`).
    pub(super) fn hash_guest_subrange(&self, guest_base: u64, sub_start: u64, sub_end: u64) -> u64 {
        self.with_guest_range(guest_base, sub_start, sub_end, hash_page_bytes)
            .unwrap_or(PAGE_HASH_UNTRACKED)
    }

    /// Run `read` over `[guest_base + start .. guest_base + end)` while the whole range is pinned
    /// and known readable, strictly outside all arena locks (`#1070`).
    ///
    /// `None`, without dereferencing guest memory, when a hook is absent or any byte of the range
    /// is uncommitted, unreadable or unpinnable.
    pub(super) fn with_guest_range<R>(
        &self,
        guest_base: u64,
        start: u64,
        end: u64,
        read: impl FnOnce(&[u8]) -> R,
    ) -> Option<R> {
        if start >= end {
            return None;
        }
        let query = self.virtual_allocation_query.get()?;
        let pinner = self.memory_pinner.get()?;
        let len = end - start;
        let len_usize = usize::try_from(len).ok()?;
        if len_usize == 0 || len_usize > isize::MAX as usize {
            return None;
        }
        let va = guest_base.checked_add(start)?;
        let ptr = usize::try_from(va).ok()?;
        if ptr == 0 || !is_committed_readable_guest_range(query, va, len) {
            return None;
        }
        let _pin = pinner.pin_readable(ptr, len_usize)?;
        // Re-verify readability strictly under `_pin` to eliminate any TOCTOU window.
        if !is_committed_readable_guest_range(query, va, len) {
            return None;
        }
        // SAFETY: `is_committed_readable_guest_range` confirmed `[va .. va + len)` is committed
        // and CPU-readable while `_pin` is held, and `len_usize <= isize::MAX`.
        Some(read(unsafe {
            std::slice::from_raw_parts(ptr as *const u8, len_usize)
        }))
    }
}

impl ShadowArenaCore {
    /// Guest allocator that owns `guest_base`, `Unknown` without a query callback.
    fn classify_guest_origin(&self, guest_base: u64) -> GuestAllocationOrigin {
        self.allocation_origin_query
            .get()
            .and_then(|q| usize::try_from(guest_base).ok().and_then(|va| q(va)))
            .or_else(|| {
                self.virtual_allocation_query.get().and_then(|q| {
                    let va = usize::try_from(guest_base).ok()?;
                    q(va)
                        .filter(|info| info.is_physical)
                        .map(|_| GuestAllocationOrigin::MemPhysical)
                })
            })
            .unwrap_or(GuestAllocationOrigin::Unknown)
    }
}

impl ShadowEvictTarget for ShadowArenaCore {
    fn evict_slab(&self, slab_id: BufferId) {
        let _ = self.evict_shadow(slab_id);
    }
}

/// Device-scoped owner for retained GPU-only shadow arenas (`#1015`, `#1046`, `#1066`).
pub struct ShadowArenaOwner {
    pub(super) core: Arc<ShadowArenaCore>,
    submit_scan: SubmitScanState,
    extent_diag: ExtentDiag,
}

/// Bound on live shadow bytes that submit-time Loop 3 scans may allocate per device (`#1157`).
/// A larger slab, or one that would push the total past this, is refused and its list keeps the
/// recorded segments.
pub const MAX_SUBMIT_SCAN_SHADOW_BYTES: u64 = 1 << 30;

/// Most slabs per device whose memory refusal is printed (`NYXIA_RT_DIAG_VALIDATE=1`).
const MAX_MEMORY_REFUSAL_LINES: usize = 16;

struct SubmitScanState {
    /// Held by one `ExecuteCommandLists` at a time, see [`ShadowArenaOwner::lock_submit_gate`].
    gate: Mutex<()>,
    /// Submissions that found the gate held, so a test can tell that one is blocked on it.
    #[cfg(test)]
    gate_waiters: AtomicUsize,
    /// Command lists currently holding scan records.
    lists: Arc<AtomicUsize>,
    /// Generation reached by the latest submit-time promotion.
    promotion_generation: AtomicU64,
    /// `(slab, entry_id, bytes)` of the shadows submit-time scans created.
    shadows: Mutex<Vec<(BufferId, u64, u64)>>,
    byte_bound: AtomicU64,
    /// Origin of the `uptime_ms` field of memory refusal lines.
    created: Instant,
    log_refusals: AtomicBool,
    /// Slabs whose refusal has been printed, one line each.
    refusals_logged: Mutex<Vec<BufferId>>,
}

impl ShadowArenaOwner {
    /// Construct a new lazily-initialized [`ShadowArenaOwner`] sharing the device's
    /// [`BufferAddressRegistry`] and [`DeferredBufferReaper`].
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
            virtual_allocation_query: OnceLock::new(),
            allocation_origin_query: OnceLock::new(),
            memory_pinner: OnceLock::new(),
            origin_stats: Arc::new(ShadowSlabOriginStats::new()),
            rebar_telemetry: OnceLock::new(),
            fallback_rebar_telemetry: Arc::new(RebarTelemetry::new()),
            generation: AtomicU64::new(0),
            next_entry_id: AtomicU64::new(1),
            initial_fill_timeout_ns: AtomicU64::new(
                u64::try_from(DEFAULT_SHADOW_INITIAL_FILL_TIMEOUT.as_nanos()).unwrap_or(u64::MAX),
            ),
            reconcile_epoch: AtomicU64::new(1),
            last_reconciled_epoch: AtomicU64::new(0),
            reconcile_walk: Mutex::new(()),
            promotions: AtomicU64::new(0),
            gap_copies: AtomicU64::new(0),
            cpu_invalidations: AtomicU64::new(0),
            coherent_page_invalidations: AtomicU64::new(0),
            pre_submit_flushes: AtomicU64::new(0),
            pre_submit_copy_bytes: AtomicU64::new(0),
            pending_pre_submit_copies: Mutex::new(PendingCopies::default()),
            written_pending: AtomicUsize::new(0),
            staged_unwaited: AtomicU64::new(0),
            pending_or_in_flight_pre_submit_copies: AtomicUsize::new(0),
            pre_submit_flush_gate: Mutex::new(()),
            query,
            in_flight: Mutex::new(HashMap::new()),
            heap_reconcile_gate: RwLock::new(()),
            cpu_shadows: Arc::default(),
            late_writes: LateWriteQueue::default(),
        });
        let weak_evict: Weak<dyn ShadowEvictTarget> =
            Arc::downgrade(&core) as Weak<dyn ShadowEvictTarget>;
        buffer_addrs.attach_shadow_evict_hook(weak_evict);
        let submit_scan = SubmitScanState {
            gate: Mutex::new(()),
            #[cfg(test)]
            gate_waiters: AtomicUsize::new(0),
            lists: Arc::default(),
            promotion_generation: AtomicU64::new(0),
            shadows: Mutex::new(Vec::new()),
            byte_bound: AtomicU64::new(MAX_SUBMIT_SCAN_SHADOW_BYTES),
            created: Instant::now(),
            log_refusals: AtomicBool::new(crate::rt_control::rt_diag_validate_env_enabled()),
            refusals_logged: Mutex::new(Vec::new()),
        };
        Self {
            core,
            submit_scan,
            extent_diag: ExtentDiag::default(),
        }
    }

    /// Acquire a shared read guard preventing Phase D in-place descriptor heap patches while a
    /// queue submission calls `host.submit` and records its heap fence tickets (`#1084`).
    #[inline]
    pub(crate) fn read_reconcile_gate(&self) -> std::sync::RwLockReadGuard<'_, ()> {
        self.core
            .heap_reconcile_gate
            .read()
            .unwrap_or_else(|p| p.into_inner())
    }

    /// Acquire an exclusive write guard blocking new queue submissions referencing shadow-tracked
    /// heaps across Phase D's final ticket snapshot, drain, and `host.write_descriptors` (`#1084`).
    #[inline]
    pub(crate) fn write_reconcile_gate(&self) -> std::sync::RwLockWriteGuard<'_, ()> {
        self.core
            .heap_reconcile_gate
            .write()
            .unwrap_or_else(|p| p.into_inner())
    }

    /// Attach the owning device's [`DeviceTimeline`] so shadow queries and BVH readbacks can pin
    /// epochs against concurrent eviction.
    #[must_use]
    pub fn with_device_timeline(self, timeline: Arc<DeviceTimeline>) -> Self {
        let _ = self.core.device_timeline.set(timeline);
        self
    }

    /// Attach guest virtual-memory query and readable page-pinning callbacks so range promotion
    /// and coherent reconciliation can safely hash 4 KiB guest-RAM pages without ever
    /// dereferencing unmapped or `MEM_RESERVE` memory (`#1066`).
    #[must_use]
    pub fn with_guest_memory_hooks(
        self,
        virtual_allocation_query: Option<VirtualAllocationQueryCallback>,
        memory_pinner: Option<Arc<dyn GuestMemoryPinner>>,
    ) -> Self {
        if let Some(q) = virtual_allocation_query {
            let _ = self.core.virtual_allocation_query.set(q);
        }
        if let Some(p) = memory_pinner {
            let _ = self.core.memory_pinner.set(p);
        }
        self
    }

    /// Attach the optional [`GuestAllocationOriginQueryCallback`] used to break down created
    /// `ShadowArena` slabs by allocator origin (`#1075`).
    #[must_use]
    pub fn with_allocation_origin_query(
        self,
        allocation_origin_query: Option<GuestAllocationOriginQueryCallback>,
    ) -> Self {
        if let Some(q) = allocation_origin_query {
            let _ = self.core.allocation_origin_query.set(q);
        }
        self
    }

    /// Attach the device's shared [`RebarTelemetry`] counter block (`#1075`).
    #[must_use]
    pub fn with_rebar_telemetry(self, rebar_telemetry: Arc<RebarTelemetry>) -> Self {
        let _ = self.core.rebar_telemetry.set(rebar_telemetry);
        self
    }

    /// Access the shared [`RebarTelemetry`] counter block (`#1075`).
    #[inline]
    #[must_use]
    pub fn rebar_telemetry(&self) -> &Arc<RebarTelemetry> {
        self.core.rebar_telemetry_arc()
    }

    /// Snapshot `ShadowArena` slab counts and bytes grouped by [`GuestAllocationOrigin`]
    /// (`#1075`).
    #[must_use]
    pub fn origin_stats_snapshot(&self) -> ShadowSlabOriginSnapshot {
        self.core.origin_stats.snapshot()
    }

    /// Snapshot internal range-ownership telemetry counters (`#1066`, `#1095`).
    #[must_use]
    pub fn ownership_telemetry(&self) -> ShadowOwnershipTelemetry {
        ShadowOwnershipTelemetry {
            promotions: self.core.promotions.load(Ordering::Relaxed),
            gap_copies: self.core.gap_copies.load(Ordering::Relaxed),
            cpu_invalidations: self.core.cpu_invalidations.load(Ordering::Relaxed),
            coherent_page_invalidations: self
                .core
                .coherent_page_invalidations
                .load(Ordering::Relaxed),
            pre_submit_flushes: self.core.pre_submit_flushes.load(Ordering::Relaxed),
            pre_submit_copy_bytes: self.core.pre_submit_copy_bytes.load(Ordering::Relaxed),
        }
    }

    /// Return `true` iff both guest virtual-allocation query and memory pinner hooks are wired so
    /// 4 KiB coherent page hashing can safely detect modified sub-pages (`#1095`).
    #[inline]
    pub(crate) fn can_hash_guest_memory(&self) -> bool {
        self.core.can_hash_guest_memory()
    }

    /// Index of the CPU `Map` shadows registered by committed `Upload` buffers (`#1147`).
    #[inline]
    pub(crate) fn cpu_shadows(&self) -> &Arc<CpuShadowIndex> {
        &self.core.cpu_shadows
    }

    /// Byte length of the CPU shadow of `id` while it is mapped (`#1147`).
    #[inline]
    pub(crate) fn cpu_shadow_len(&self, id: BufferId) -> Option<u64> {
        self.core.cpu_shadows.mapped_len(id)
    }

    /// Snapshot `[offset, offset + len)` of the mapped CPU shadow of `id` without holding any
    /// `ShadowArena` lock, failing closed like [`Self::read_host_visible_buffer_bytes`]
    /// (`#1147`).
    #[inline]
    pub(crate) fn read_cpu_shadow_bytes(
        &self,
        id: BufferId,
        offset: u64,
        len: u64,
    ) -> Option<Vec<u8>> {
        self.core.cpu_shadows.read(id, offset, len)
    }

    /// Access the device's [`BufferAddressRegistry`] paired with this shadow arena (`#1054`).
    #[inline]
    pub(crate) fn buffer_addrs(&self) -> &BufferAddressRegistry {
        &self.core.buffer_addrs
    }

    /// Access the owning `Arc<BufferAddressRegistry>` paired with this shadow arena (`#1091`).
    #[inline]
    pub(crate) fn buffer_addrs_arc(&self) -> &Arc<BufferAddressRegistry> {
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

    /// Query the byte size of a live buffer on the paired host GPU (`#1145`).
    #[inline]
    pub(crate) fn host_buffer_size(&self, id: BufferId) -> Option<u64> {
        self.core.host.buffer_desc(id).ok().map(|desc| desc.size)
    }

    /// Safely read `[offset, offset + len)` bytes from a live host-visible buffer without holding
    /// any `ShadowArena` lock (`#1145`).
    ///
    /// Prefers [`HostGpu::buffer_host_ptr`] so persistently-mapped `Upload` ring buffers remain
    /// readable without colliding with the exclusive [`HostGpu::map_buffer`] slot, and falls back
    /// to `map_buffer` / `read` / `unmap_buffer` only when `buffer_host_ptr` returns
    /// [`GpuError::Unsupported`]. Fails closed to `None` for non-host-visible (`Device`) buffers,
    /// empty/oversized/out-of-bounds reads, null pointers, or host errors.
    pub(crate) fn read_host_visible_buffer_bytes(
        &self,
        id: BufferId,
        offset: u64,
        len: u64,
    ) -> Option<Vec<u8>> {
        /// Defensive upper bound matching `MAX_INDIRECT_VA_TASKS * MAX_INDIRECT_VA_STRIDE_BYTES`.
        const MAX_HOST_TASK_READ_BYTES: u64 = 16 * 1024 * 1024;
        if len == 0 || len > MAX_HOST_TASK_READ_BYTES {
            return None;
        }
        let _epoch_pin = CopyEpochPinGuard::pin(self.core.device_timeline.get().map(Arc::as_ref));
        let desc = self.core.host.buffer_desc(id).ok()?;
        if !desc.memory.is_host_visible() {
            return None;
        }
        let end = offset.checked_add(len)?;
        if end > desc.size {
            return None;
        }
        let (Ok(offset_usize), Ok(len_usize)) = (usize::try_from(offset), usize::try_from(len))
        else {
            return None;
        };
        if len_usize > isize::MAX as usize
            || offset_usize
                .checked_add(len_usize)
                .is_none_or(|e| e > isize::MAX as usize)
        {
            return None;
        }
        match self.core.host.buffer_host_ptr(id) {
            Ok(base_ptr) => {
                if base_ptr.is_null() {
                    return None;
                }
                let mut out = vec![0u8; len_usize];
                // SAFETY: `buffer_desc` confirmed `id` is live, host-visible, and
                // `offset + len <= desc.size`; `buffer_host_ptr` guarantees the returned pointer
                // remains valid until `destroy_buffer` (guarded against `DeferredBufferReaper` by
                // `_epoch_pin`); and `len_usize` matches `out`'s allocation with non-overlapping
                // destination.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        base_ptr.add(offset_usize),
                        out.as_mut_ptr(),
                        len_usize,
                    );
                }
                Some(out)
            }
            Err(GpuError::Unsupported(_)) => {
                let mut mapped = self.core.host.map_buffer(id, offset, len).ok()?;
                let mut out = vec![0u8; len_usize];
                let read_ok = mapped.read(0, &mut out).is_ok();
                self.core.host.unmap_buffer(mapped);
                read_ok.then_some(out)
            }
            Err(_) => None,
        }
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
    /// evicted.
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

    /// Locate a live shadowed slab whose original host BDA range contains `orig_host_addr`,
    /// returning `(slab_id, slab_offset, entry)` (`#1066`).
    #[must_use]
    pub fn find_by_slab_bda(
        &self,
        orig_host_addr: u64,
    ) -> Option<(BufferId, u64, Arc<ShadowArenaEntry>)> {
        if !self.has_any() {
            return None;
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
                return Some((
                    entry.slab_id,
                    orig_host_addr - entry.slab_host_bda,
                    Arc::clone(entry),
                ));
            }
        }
        None
    }

    /// Resolve a raw host BDA during command-list replay when only `(address, size)` is retained.
    ///
    /// Classifies `[slab_offset, slab_offset + size)` against `SlabOwnershipMap`:
    /// - `AllGuest` -> `Ok(None)` (keep live guest BDA).
    /// - `AllShadow` -> `Ok(Some((shadow_bda, shadow_size)))`.
    /// - `Mixed` -> `Ok(None)` (never return unpromoted `S_shadow` VRAM from a read-only lookup;
    ///   callers that can promote outside a render pass must do so explicitly first, `#1072`).
    pub fn resolve_by_slab_bda(
        &self,
        orig_host_addr: u64,
        size: u64,
    ) -> Result<Option<(u64, u64)>, ShadowResolveError> {
        let Some((_, slab_offset, entry)) = self.find_by_slab_bda(orig_host_addr) else {
            return Ok(None);
        };
        let end = slab_offset.saturating_add(size);
        if entry.classify_range(slab_offset, end) != RangeClassification::AllShadow {
            return Ok(None);
        }
        let (bda, sz, _) = entry.resolve_range(slab_offset, size)?;
        Ok(Some((bda, sz)))
    }

    /// Record a GPU write destination at `offset` of shadowed slab `slab_id` for the diagnostic,
    /// `known` bytes long when that can be told.
    pub(in crate::cmdlist) fn note_write_extent(
        &self,
        source: ExtentSource,
        slab_id: BufferId,
        offset: u64,
        known: Option<u64>,
    ) {
        if !self.extent_diag_on() {
            return;
        }
        if let Some(entry) = self.get(slab_id) {
            self.extent_diag
                .note(source, slab_id, entry.total_bytes, offset, known);
        }
    }

    /// Serialize one `ExecuteCommandLists` against the others of this arena, from before its
    /// upload flush and coherent reconcile until its lists are on the host queue and their VA
    /// tables are committed (`#1167`). Without it a second queue can promote a range, or give one
    /// back to the guest, between another call's staleness check and its `host.submit`.
    ///
    /// It covers submissions only. These still change ownership while it is held: record-time
    /// promotions, guest `Unmap` and other CPU-write notifications, the completion worker's
    /// copy-back to guest memory, and the upload flush of a batch outside shadow mode.
    ///
    /// Lock order: outermost, before `pre_submit_flush_gate`, `heap_reconcile_gate`,
    /// `queue.timeline` and any recording lock. Under it the caller may wait only for GPU work
    /// that is already submitted, never for anything another submission has to provide: that
    /// submission is blocked here. Guest fence operations and `Present` do not take it.
    pub(crate) fn lock_submit_gate(&self) -> std::sync::MutexGuard<'_, ()> {
        #[cfg(test)]
        {
            if let Ok(guard) = self.submit_scan.gate.try_lock() {
                return guard;
            }
            self.submit_scan.gate_waiters.fetch_add(1, Ordering::AcqRel);
        }
        let guard = self
            .submit_scan
            .gate
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        #[cfg(test)]
        self.submit_scan.gate_waiters.fetch_sub(1, Ordering::AcqRel);
        guard
    }

    /// [`Self::lock_submit_gate`] when no submission holds it, `None` otherwise.
    pub(crate) fn try_lock_submit_gate(&self) -> Option<std::sync::MutexGuard<'_, ()>> {
        match self.submit_scan.gate.try_lock() {
            Ok(guard) => Some(guard),
            Err(std::sync::TryLockError::Poisoned(p)) => Some(p.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn set_guest_memory_hooks_for_test(
        &self,
        query: VirtualAllocationQueryCallback,
        pinner: Arc<dyn GuestMemoryPinner>,
    ) {
        assert!(self.core.virtual_allocation_query.set(query).is_ok());
        assert!(self.core.memory_pinner.set(pinner).is_ok());
    }

    #[cfg(test)]
    pub(crate) fn submit_gate_waiters(&self) -> usize {
        self.submit_scan.gate_waiters.load(Ordering::Acquire)
    }

    /// Command lists that currently hold submit-time scan records.
    #[inline]
    pub(crate) fn lists_with_submit_scans(&self) -> usize {
        self.submit_scan.lists.load(Ordering::Acquire)
    }

    pub(in crate::cmdlist) fn submit_scan_list_counter(&self) -> &Arc<AtomicUsize> {
        &self.submit_scan.lists
    }

    /// Remember the generation reached by a submit-time promotion, so lists recorded before it
    /// (whose VA tables predate it) are replayed when they arrive.
    pub(super) fn note_submit_scan_promotion(&self) {
        self.submit_scan
            .promotion_generation
            .fetch_max(self.generation(), Ordering::AcqRel);
    }

    pub(super) fn submit_scan_promotion_generation(&self) -> u64 {
        self.submit_scan
            .promotion_generation
            .load(Ordering::Acquire)
    }

    pub(super) fn host(&self) -> &dyn HostGpu {
        &*self.core.host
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
    fn submit_scan_memory_refusal_line_reports_each_slab_once_without_addresses() {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let owner = ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::new(DeferredBufferReaper::new_detached()),
        )
        .with_allocation_origin_query(Some(Arc::new(|_| {
            Some(GuestAllocationOrigin::XMemGraphics)
        })));
        let slab_size: u64 = 256 * 1024;
        let slab_va = 0x6_1234_0000_u64;
        let slab_buf = host
            .create_buffer(
                &BufferDesc::new(
                    slab_size,
                    BufferUsage {
                        copy_source: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("create slab");
        buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
        owner.set_submit_scan_shadow_byte_bound_for_test(slab_size - 1);

        owner
            .submit_scan
            .log_refusals
            .store(false, Ordering::Relaxed);
        assert!(
            owner
                .memory_refusal_line(slab_buf, slab_va, slab_size, 0, 1)
                .is_none()
        );
        owner
            .submit_scan
            .log_refusals
            .store(true, Ordering::Relaxed);
        let line = owner
            .memory_refusal_line(slab_buf, slab_va, slab_size, 4096, slab_size - 1)
            .expect("first refusal of a slab");
        assert!(line.starts_with(
            "[nyxia-rt-validate] submit_scan_memory_refusal idx=0 slab_bytes=262144 origin=xmem_graphics had_stale_shadow=false live_scan_shadow_bytes=4096 bound_bytes=262143 traversal_dispatches="
        ));
        assert!(line.contains(" uptime_ms="));
        assert!(!line.contains("612340000") && !line.contains("0x"));
        // The refusal itself is unchanged and the slab is reported once.
        assert_eq!(owner.ensure_shadow_for_submit_scan(slab_buf), Ok(None));
        assert!(
            owner
                .memory_refusal_line(slab_buf, slab_va, slab_size, 0, 1)
                .is_none()
        );

        for index in 1..MAX_MEMORY_REFUSAL_LINES as u32 {
            assert!(
                owner
                    .memory_refusal_line(BufferId::new(1000 + index, 0), slab_va, 1, 0, 0)
                    .is_some()
            );
        }
        assert!(
            owner
                .memory_refusal_line(BufferId::new(5000, 0), slab_va, 1, 0, 0)
                .is_none(),
            "line budget"
        );
        host.destroy_buffer(slab_buf);
    }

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

        let slab_size: u64 = 256 * 1024;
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

        let sub_large = owner
            .record_and_resolve_mutating_subrange(slab_buf, slab_bda + 4096, 160 * 1024)
            .expect("large subrange");
        assert_eq!(sub_large.entry_id, outcome.entry.entry_id);
        assert_eq!(sub_large.slab_offset, 4096);
        assert_eq!(sub_large.len, MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES);
        assert_eq!(sub_large.allocation_len, 160 * 1024);
        assert!(sub_large.allocation_len >= sub_large.len);

        let sub_clamped = owner
            .record_and_resolve_mutating_subrange(slab_buf, slab_bda + 128 * 1024, 512 * 1024)
            .expect("clamped subrange");
        assert_eq!(sub_clamped.slab_offset, 128 * 1024);
        assert_eq!(sub_clamped.len, MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES);
        assert_eq!(sub_clamped.allocation_len, slab_size - 128 * 1024);

        let sub_small = owner
            .record_and_resolve_mutating_subrange(slab_buf, slab_bda + 8192, 2048)
            .expect("small subrange");
        assert_eq!(sub_small.len, 2048);
        assert_eq!(sub_small.allocation_len, 2048);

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

    #[test]
    fn rt_builder_subranges_exceed_16_coalesce_and_report_drops() {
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

        let slab_size: u64 = 1024 * 1024;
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
        buffer_addrs.insert_uma_slab(0x5000_0000, slab_size, slab_buf);
        owner.ensure_shadow(slab_buf).expect("ensure shadow");

        // Record 40 disjoint `rt_va_builder` subranges (stride 8192, len 1024) — must NOT truncate
        // at MAX_RECORDED_MUTATING_SHADOW_SUBRANGES (16).
        for i in 0..40u64 {
            owner.record_rt_builder_host_range(slab_buf, slab_bda + i * 8192, 1024);
        }
        // Adjacent + bridging ranges coalesce transitively into one span for i=0 and i=1.
        owner.record_rt_builder_slab_range(slab_buf, 1024, 7168);

        let (subs, dropped) = owner.snapshot_rt_builder_subranges();
        assert_eq!(dropped, 0);
        assert_eq!(subs.len(), 39);
        assert_eq!(subs[0].slab_offset, 0);
        assert_eq!(subs[0].len, 9216);

        // Exceeding MAX_RECORDED_RT_BUILDER_SUBRANGES increments `dropped` explicitly.
        let mut capped_list = Vec::new();
        let mut cap_dropped = 0u64;
        for i in 0..(MAX_RECORDED_RT_BUILDER_SUBRANGES as u64 + 5) {
            push_or_merge_rt_builder_subrange(
                &mut capped_list,
                &mut cap_dropped,
                RtBuilderSubrange {
                    slab_id: slab_buf,
                    entry_id: 1,
                    slab_offset: i * 16,
                    len: 4,
                },
            );
        }
        assert_eq!(capped_list.len(), MAX_RECORDED_RT_BUILDER_SUBRANGES);
        assert_eq!(cap_dropped, 5);

        host.destroy_buffer(slab_buf);
    }
}
