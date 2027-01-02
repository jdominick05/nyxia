//! Device descriptor registry, Xbox CPU descriptor token table, and deferred texture-view reaper.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::mem::align_of;
use std::ops::Range;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::{Duration, Instant};

use gantry_host_api::descriptor::{
    AddressMode, BorderColor, BufferView, CompareOp, Descriptor, DescriptorRange, Filter,
    SamplerBorder, SamplerDesc, SamplerReduction,
};
use gantry_host_api::resource::Format;
use gantry_host_api::{DescriptorHeapId, HostGpu, TextureViewId};
use rustc_hash::FxBuildHasher;

use crate::exports::{GuestMemoryPinner, VirtualAllocationQueryCallback};
use crate::resource::{
    UploadPreparePool, is_committed_writable_guest_range, is_readable_page_protection,
};
use crate::trace::trace_xbox_desc_mirror;
#[cfg(test)]
use crate::types::D3D12_DESCRIPTOR_HEAP_DESC;
use crate::types::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
};

use super::RecentSet;
use super::address_index::HeapTable;
use super::commit::Target;
use super::encoding::{
    DESCRIPTOR_HANDLE_INCREMENT, MAX_XBOX_DESC_TOKENS, decode_xbox_desc_token,
    encode_xbox_desc_token,
};
use super::scan::{Found, new_scan_pool, scan_slots};
use super::storage::{
    BufferViewMeta, CpuDescriptorSlot, HeapCpuBacking, HeapEntry, UavTextureSubresource,
    apply_texture_view_slot_change, slot_buffer_bda, slot_texture_view_id,
};
#[cfg(test)]
use super::storage::{OwnedHeapBacking, try_alloc_descriptor_heap_storage};
use super::token_room;
use super::view_token::{self, is_token_word};

/// Maximum region-walk iterations when scanning a placed guest descriptor heap range.
const MAX_PLACED_SCAN_STEPS: usize = 1 << 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DescriptorKey {
    Buffer(BufferView),
    Texture(TextureViewId),
    StorageTexture(TextureViewId),
    Sampler {
        filter: Filter,
        mip_filter: Filter,
        address_u: AddressMode,
        address_v: AddressMode,
        address_w: AddressMode,
        mip_lod_bias_bits: u32,
        max_anisotropy: u32,
        compare: Option<CompareOp>,
        min_lod_bits: u32,
        max_lod_bits: u32,
        border_color: BorderColor,
    },
    SamplerEx {
        min_filter: Filter,
        mag_filter: Filter,
        mip_filter: Filter,
        reduction: SamplerReduction,
        address_u: AddressMode,
        address_v: AddressMode,
        address_w: AddressMode,
        mip_lod_bias_bits: u32,
        max_anisotropy: u32,
        compare: Option<CompareOp>,
        min_lod_bits: u32,
        max_lod_bits: u32,
        border: SamplerBorder,
    },
}

impl DescriptorKey {
    fn from_descriptor(desc: Descriptor) -> Option<Self> {
        match desc {
            Descriptor::Buffer(bv) => Some(Self::Buffer(bv)),
            Descriptor::Texture(id) => Some(Self::Texture(id)),
            Descriptor::StorageTexture(id) => Some(Self::StorageTexture(id)),
            Descriptor::Sampler(s) => Some(Self::Sampler {
                filter: s.filter,
                mip_filter: s.mip_filter,
                address_u: s.address_u,
                address_v: s.address_v,
                address_w: s.address_w,
                mip_lod_bias_bits: s.mip_lod_bias.to_bits(),
                max_anisotropy: s.max_anisotropy,
                compare: s.compare,
                min_lod_bits: s.min_lod.to_bits(),
                max_lod_bits: s.max_lod.to_bits(),
                border_color: s.border_color,
            }),
            Descriptor::SamplerEx(s) => Some(Self::SamplerEx {
                min_filter: s.min_filter,
                mag_filter: s.mag_filter,
                mip_filter: s.mip_filter,
                reduction: s.reduction,
                address_u: s.address_u,
                address_v: s.address_v,
                address_w: s.address_w,
                mip_lod_bias_bits: s.mip_lod_bias.to_bits(),
                max_anisotropy: s.max_anisotropy,
                compare: s.compare,
                min_lod_bits: s.min_lod.to_bits(),
                max_lod_bits: s.max_lod.to_bits(),
                border: s.border,
            }),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct DescriptorTokenKey {
    heap_type: u32,
    desc: DescriptorKey,
    uav_subresource: Option<UavTextureSubresource>,
    buffer_view_meta: Option<BufferViewMeta>,
}

impl DescriptorTokenKey {
    pub(super) fn from_parts(
        heap_type: u32,
        desc: Descriptor,
        uav_subresource: Option<UavTextureSubresource>,
        buffer_view_meta: Option<BufferViewMeta>,
    ) -> Option<Self> {
        Some(Self {
            heap_type,
            desc: DescriptorKey::from_descriptor(desc)?,
            uav_subresource,
            buffer_view_meta: buffer_view_meta.map(BufferViewMeta::normalized_for_token),
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct DescriptorTokenRecord {
    generation: u32,
    heap_type: u32,
    pub(super) desc: Descriptor,
    uav_subresource: Option<UavTextureSubresource>,
    buffer_view_meta: Option<BufferViewMeta>,
}

/// Process-wide monotonic generator producing unique non-zero per-registry token generations so
/// tokens copied across separate devices never alias.
static NEXT_TOKEN_REGISTRY_GEN: AtomicU32 = AtomicU32::new(1);

fn allocate_registry_generation() -> u32 {
    loop {
        let cur = NEXT_TOKEN_REGISTRY_GEN.load(Ordering::Relaxed);
        let next = if cur == u32::MAX { 1 } else { cur + 1 };
        if NEXT_TOKEN_REGISTRY_GEN
            .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return cur;
        }
    }
}

/// Immutable append-only device-scoped token table with value deduplication.
///
/// Entries for destroyed texture views may be cleared to `None` so raw-copied guest tokens can
/// never re-materialize a destroyed [`TextureViewId`] into a live host descriptor heap.
pub(super) struct DescriptorTokenTable {
    generation: u32,
    records: Vec<Option<DescriptorTokenRecord>>,
    /// Keys are host-assigned view IDs and bounded local descriptor structs (never remote
    /// untrusted input), so `FxBuildHasher` avoids SipHash overhead on every lookup/insert.
    dedup: HashMap<DescriptorTokenKey, u32, FxBuildHasher>,
    /// Sparse reverse index mapping each live texture view ID to its interned token IDs,
    /// eliminating full-table scans during eviction/reap invalidation (`#1087`).
    view_to_tokens: HashMap<TextureViewId, Vec<u32>, FxBuildHasher>,
    /// Sparse reverse index mapping each live buffer view host BDA to its interned token IDs,
    /// enabling O(log N + K) range invalidation without full-table scans.
    buffer_bda_to_tokens: BTreeMap<u64, Vec<u32>>,
    /// Entries the table may hold, and the views it had no room for.
    limit: usize,
    refused: u64,
    /// Rows that hold a buffer view: one its own token could not.
    buffer_rows: u64,
}

/// Sentinel stored in `HeapEntry::last_synced` for a slot whose texture view was retired at
/// eviction time so post-eviction `sync_heap_range` cannot take either the `w1 == prev` fast path
/// (when the old invalidated token remains in guest memory) or the `w0 != MAGIC && prev == 0` skip
/// path (when guest memory is zeroed before reap).
///
/// Valid Xbox tokens encode `token_id in 1..=MAX_XBOX_DESC_TOKENS` and `generation in 1..u32::MAX`,
/// so `packed_w1` can never equal `u64::MAX`.
pub(super) const RETIRED_LAST_SYNCED_SENTINEL: u64 = u64::MAX;

pub(crate) fn descriptor_texture_view_id(desc: Descriptor) -> Option<TextureViewId> {
    match desc {
        Descriptor::Texture(view) | Descriptor::StorageTexture(view) => Some(view),
        _ => None,
    }
}

pub(crate) fn descriptor_buffer_bda(desc: Descriptor) -> Option<u64> {
    match desc {
        // Exclude size-0 views (used by RTAS SRVs, which store a guest VA rather than a host BDA).
        Descriptor::Buffer(view) if view.address != 0 && view.size != 0 => Some(view.address),
        _ => None,
    }
}

/// Disjoint, merged half-open dead host buffer device-address intervals `[start, end)` keyed by
/// `start` with value `end`.
///
/// Tracks invalidated buffer ranges between Phase 1 (drop/evict) and future address reuse so
/// neither `sync_heap_range`, `CopyDescriptors`, nor late descriptor writes can resurrect a freed
/// buffer device address.
#[derive(Default)]
pub(super) struct DeadBufferRanges {
    intervals: BTreeMap<u64, u64>,
}

impl DeadBufferRanges {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.intervals.is_empty()
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.intervals.len()
    }

    /// Overall `[min_start, max_end)` bounding span across all active disjoint dead intervals, or
    /// `None` when empty. Hoisted outside batch resolution loops to skip `BTreeMap` lookups for
    /// live addresses outside the dead span.
    #[inline]
    pub(super) fn bounding_span(&self) -> Option<(u64, u64)> {
        let (&min_start, _) = self.intervals.first_key_value()?;
        let (_, &max_end) = self.intervals.last_key_value()?;
        Some((min_start, max_end))
    }

    #[inline]
    pub(super) fn contains_address(&self, addr: u64) -> bool {
        if addr == 0 {
            return false;
        }
        self.intervals
            .range(..=addr)
            .next_back()
            .is_some_and(|(_, &end)| addr < end)
    }

    /// Check whether `addr` lies in a dead interval and return `(lo, hi, is_dead)` such that the
    /// answer is constant over `[lo, hi)`, allowing batch loops to cache both dead intervals and
    /// live gaps between disjoint dead intervals instead of repeating `BTreeMap` descents per
    /// address.
    #[inline]
    pub(super) fn lookup_address_interval(&self, addr: u64) -> (u64, u64, bool) {
        if addr == 0 {
            return (0, 1, false);
        }
        if let Some((&start, &end)) = self.intervals.range(..=addr).next_back() {
            if addr < end {
                return (start, end, true);
            }
            let next_start = addr
                .checked_add(1)
                .and_then(|after| self.intervals.range(after..).next().map(|(&s, _)| s))
                .unwrap_or(u64::MAX);
            (end, next_start, false)
        } else {
            let next_start = self
                .intervals
                .first_key_value()
                .map_or(u64::MAX, |(&s, _)| s);
            (0, next_start, false)
        }
    }

    /// Insert `[base, base + size)`, merging any overlapping or adjacent intervals.
    pub(super) fn insert_range(&mut self, base: u64, size: u64) -> bool {
        if base == 0 || size == 0 {
            return false;
        }
        let end = base.saturating_add(size);
        if end <= base {
            return false;
        }
        let mut merged_start = base;
        let mut merged_end = end;
        if let Some((&prev_start, &prev_end)) = self.intervals.range(..=base).next_back()
            && prev_end >= merged_start
        {
            merged_start = prev_start;
            merged_end = merged_end.max(prev_end);
            self.intervals.remove(&prev_start);
        }
        let to_remove: Vec<u64> = self
            .intervals
            .range(merged_start..=merged_end)
            .map(|(&s, _)| s)
            .collect();
        for s in to_remove {
            if let Some(e) = self.intervals.remove(&s) {
                merged_end = merged_end.max(e);
            }
        }
        self.intervals.insert(merged_start, merged_end);
        true
    }

    /// Remove or split any dead interval overlapping `[base, base + size)` when a new live host
    /// buffer is allocated at that recycled address.
    pub(super) fn clear_live_range(&mut self, base: u64, size: u64) -> bool {
        if base == 0 || size == 0 || self.intervals.is_empty() {
            return false;
        }
        let end = base.saturating_add(size);
        if end <= base {
            return false;
        }
        let mut affected: Vec<(u64, u64)> = Vec::new();
        if let Some((&prev_start, &prev_end)) = self.intervals.range(..base).next_back()
            && prev_end > base
        {
            affected.push((prev_start, prev_end));
        }
        for (&s, &e) in self.intervals.range(base..end) {
            affected.push((s, e));
        }
        if affected.is_empty() {
            return false;
        }
        for (s, e) in affected {
            self.intervals.remove(&s);
            if s < base {
                self.intervals.insert(s, base);
            }
            if e > end {
                self.intervals.insert(end, e);
            }
        }
        true
    }
}

fn normalize_valid_buffer_ranges(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out = Vec::with_capacity(ranges.len());
    for &(base, size) in ranges {
        if base == 0 || size == 0 {
            continue;
        }
        let end = base.saturating_add(size);
        if end > base {
            out.push((base, end));
        }
    }
    out
}

#[inline]
fn addr_in_any_range(addr: u64, ranges: &[(u64, u64)]) -> bool {
    ranges.iter().any(|&(base, end)| addr >= base && addr < end)
}

impl DescriptorTokenTable {
    fn new() -> Self {
        Self {
            generation: allocate_registry_generation(),
            records: Vec::new(),
            dedup: HashMap::with_hasher(FxBuildHasher),
            view_to_tokens: HashMap::with_hasher(FxBuildHasher),
            buffer_bda_to_tokens: BTreeMap::new(),
            limit: MAX_XBOX_DESC_TOKENS,
            refused: 0,
            buffer_rows: 0,
        }
    }

    /// Look up an already-interned token under the shared read lock.
    ///
    /// `dedup` holds only live records (invalidated records are removed from `dedup` under the
    /// same `tokens.write()` lock that clears `records[id - 1]` to `None`), and `generation` is
    /// immutable for the lifetime of the table.
    pub(super) fn lookup(&self, key: &DescriptorTokenKey) -> Option<(u32, u32)> {
        self.dedup
            .get(key)
            .map(|&token_id| (token_id, self.generation))
    }

    pub(super) fn intern_key(
        &mut self,
        key: DescriptorTokenKey,
        desc: Descriptor,
    ) -> Option<(u32, u32)> {
        if let Some(&token_id) = self.dedup.get(&key) {
            return Some((token_id, self.generation));
        }
        if self.records.len() >= self.limit {
            token_room::note_refused(&mut self.refused, self.limit);
            return None;
        }
        let token_id = u32::try_from(self.records.len() + 1).ok()?;
        self.records.push(Some(DescriptorTokenRecord {
            generation: self.generation,
            heap_type: key.heap_type,
            desc,
            uav_subresource: key.uav_subresource,
            buffer_view_meta: key.buffer_view_meta,
        }));
        self.dedup.insert(key, token_id);
        self.buffer_rows += u64::from(matches!(desc, Descriptor::Buffer(_)));
        token_room::note_grown(self.records.len(), self.limit);
        if let Some(view) = descriptor_texture_view_id(desc) {
            self.view_to_tokens.entry(view).or_default().push(token_id);
        } else if let Some(bda) = descriptor_buffer_bda(desc) {
            self.buffer_bda_to_tokens
                .entry(bda)
                .or_default()
                .push(token_id);
        }
        Some((token_id, self.generation))
    }

    /// Hint the CPU cache for an upcoming token record lookup during batch resolution.
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[inline(always)]
    fn prefetch_record(&self, token_id: u32, generation: u32) {
        if generation != self.generation || token_id == 0 {
            return;
        }
        let index = (token_id - 1) as usize;
        if index < self.records.len() {
            // SAFETY: `index < self.records.len()`, so the element lies inside `self.records`;
            // `_mm_prefetch` is a cache hint only and does not dereference memory.
            unsafe {
                use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                let base: *const i8 = self.records.as_ptr().add(index).cast();
                _mm_prefetch::<_MM_HINT_T0>(base);
                if size_of::<Option<DescriptorTokenRecord>>() > 64 {
                    _mm_prefetch::<_MM_HINT_T0>(base.add(64));
                }
            }
        }
    }

    #[inline]
    pub(super) fn resolve_ref(
        &self,
        token_id: u32,
        generation: u32,
        expected_heap_type: u32,
    ) -> Option<&DescriptorTokenRecord> {
        if generation != self.generation || token_id == 0 {
            return None;
        }
        let rec = self.records.get((token_id - 1) as usize)?.as_ref()?;
        if rec.generation != generation || rec.heap_type != expected_heap_type {
            return None;
        }
        Some(rec)
    }

    pub(super) fn resolve(
        &self,
        token_id: u32,
        generation: u32,
        expected_heap_type: u32,
    ) -> Option<DescriptorTokenRecord> {
        self.resolve_ref(token_id, generation, expected_heap_type)
            .copied()
    }

    fn rebind_texture_view(&mut self, old_view: TextureViewId, new_view: TextureViewId) -> usize {
        if old_view == new_view || self.view_to_tokens.is_empty() {
            return 0;
        }
        let Some(token_ids) = self.view_to_tokens.remove(&old_view) else {
            return 0;
        };
        let mut kept_old: Vec<u32> = Vec::new();
        let mut moved: Vec<u32> = Vec::new();
        for token_id in token_ids {
            let Some(Some(rec)) = self.records.get_mut((token_id - 1) as usize) else {
                continue;
            };
            // Strictly retarget non-storage texture SRV tokens; never touch UAV/storage views.
            if !matches!(rec.desc, Descriptor::Texture(v) if v == old_view) {
                kept_old.push(token_id);
                continue;
            }
            if let Some(old_key) = DescriptorTokenKey::from_parts(
                rec.heap_type,
                rec.desc,
                rec.uav_subresource,
                rec.buffer_view_meta,
            ) && self.dedup.get(&old_key) == Some(&token_id)
            {
                self.dedup.remove(&old_key);
            }
            rec.desc = Descriptor::Texture(new_view);
            if let Some(new_key) = DescriptorTokenKey::from_parts(
                rec.heap_type,
                rec.desc,
                rec.uav_subresource,
                rec.buffer_view_meta,
            ) {
                self.dedup.entry(new_key).or_insert(token_id);
            }
            moved.push(token_id);
        }
        if !kept_old.is_empty() {
            self.view_to_tokens.insert(old_view, kept_old);
        }
        let moved_count = moved.len();
        if moved_count > 0 {
            let dest = self.view_to_tokens.entry(new_view).or_default();
            for token_id in moved {
                if !dest.contains(&token_id) {
                    dest.push(token_id);
                }
            }
        }
        moved_count
    }

    fn invalidate_texture_views(&mut self, dead_views: &HashSet<TextureViewId>) -> usize {
        if dead_views.is_empty() || self.view_to_tokens.is_empty() {
            return 0;
        }
        let mut invalidated = 0usize;
        for view in dead_views {
            let Some(token_ids) = self.view_to_tokens.remove(view) else {
                continue;
            };
            for token_id in token_ids {
                let Some(slot) = self.records.get_mut((token_id - 1) as usize) else {
                    continue;
                };
                let Some(rec) = slot.take() else {
                    continue;
                };
                if let Some(desc_key) = DescriptorKey::from_descriptor(rec.desc) {
                    self.dedup.remove(&DescriptorTokenKey {
                        heap_type: rec.heap_type,
                        desc: desc_key,
                        uav_subresource: rec.uav_subresource,
                        buffer_view_meta: rec.buffer_view_meta,
                    });
                }
                invalidated += 1;
            }
        }
        invalidated
    }

    fn invalidate_buffer_ranges(&mut self, ranges: &[(u64, u64)]) -> usize {
        if ranges.is_empty() || self.buffer_bda_to_tokens.is_empty() {
            return 0;
        }
        let mut keys: Vec<u64> = Vec::new();
        for &(base, end) in ranges {
            keys.extend(self.buffer_bda_to_tokens.range(base..end).map(|(&k, _)| k));
        }
        if keys.is_empty() {
            return 0;
        }
        keys.sort_unstable();
        keys.dedup();
        let mut invalidated = 0usize;
        for bda in keys {
            let Some(token_ids) = self.buffer_bda_to_tokens.remove(&bda) else {
                continue;
            };
            for token_id in token_ids {
                let Some(slot) = self.records.get_mut((token_id - 1) as usize) else {
                    continue;
                };
                let Some(rec) = slot.take() else {
                    continue;
                };
                if let Some(desc_key) = DescriptorKey::from_descriptor(rec.desc) {
                    self.dedup.remove(&DescriptorTokenKey {
                        heap_type: rec.heap_type,
                        desc: desc_key,
                        uav_subresource: rec.uav_subresource,
                        buffer_view_meta: rec.buffer_view_meta,
                    });
                }
                invalidated += 1;
            }
        }
        invalidated
    }
}

/// Outcome of [`DescriptorRegistry::rebind_texture_view_and_retire`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RebindOutcome {
    /// Refused before mutating any token or slot (`old_view == new_view` or `new_view` retired).
    Refused,
    /// Every live slot referencing `old_view` was rebound to `new_view` or scrubbed to null, and
    /// `old_view` has been marked retired so it is safe to enqueue for deferred destruction.
    ReboundAndRetired(usize),
    /// At least one slot failed both the `new_view` write and the null-scrub fallback, so
    /// `old_view` was left unretired (must not be destroyed prematurely) while `new_view` may
    /// already be referenced by tokens or other live slots.
    PartialUnscrubbed(usize),
}

/// Authoritative insertion failure for [`DescriptorRegistry::try_insert`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RegistryInsertError {
    /// Candidate CPU range is invalid or overlaps/duplicates a live heap range.
    RangeConflict,
    /// Numeric heap ID space is exhausted (`0` or `u32::MAX`).
    IdExhausted,
}

#[cfg(test)]
#[derive(Default)]
struct DescriptorWriteTestCounters {
    token_exclusive_locks: AtomicU64,
    token_shared_hits: AtomicU64,
    copied_slots: AtomicU64,
    copied_runs: AtomicU64,
}

/// A resolved CPU descriptor handle pointing at a live heap slot.
#[derive(Clone)]
pub struct ResolvedCpuDescriptor {
    /// Numeric heap ID in the registry.
    pub heap_id: u32,
    /// Zero-based slot index in the heap.
    pub slot: u32,
    /// Live heap entry kept alive by this resolved handle.
    pub entry: Arc<HeapEntry>,
}

/// Device-owned registry mapping numeric heap IDs to [`HeapEntry`] records and owning the
/// Xbox-origin immutable CPU descriptor token table.
///
/// Lock ordering: `scrub_gate` -> `heaps` -> `all_cbv_srv_uav_heaps` (leaf) /
/// `retired_texture_views` -> `dead_buffer_ranges` -> `tokens` -> per-heap `slots` ->
/// `texture_view_slots` -> `buffer_bda_slots` / `uav_subresources` / `buffer_view_meta` /
/// `last_synced`.
pub struct DescriptorRegistry {
    pub(super) next_id: AtomicU32,
    scrub_gate: RwLock<()>,
    pub(super) heaps: RwLock<HeapTable>,
    pub(super) all_cbv_srv_uav_heaps: Mutex<Vec<Weak<HeapEntry>>>,
    /// Texture views evicted/retired and awaiting reap-time host destruction (`#1089`).
    /// Prevents post-eviction `CopyDescriptors`, `sync_heap_range`, token interning, and late
    /// descriptor writes from resurrecting retired views before `destroy_texture_view` completes.
    pub(super) retired_texture_views: RwLock<HashSet<TextureViewId, FxBuildHasher>>,
    /// Lock-free fast-path flag mirroring `!retired_texture_views.is_empty()`.
    has_retired_texture_views: AtomicBool,
    /// Dead host buffer device-address ranges awaiting address reuse after drop/eviction.
    pub(super) dead_buffer_ranges: RwLock<DeadBufferRanges>,
    /// Lock-free fast-path flag mirroring `!dead_buffer_ranges.is_empty()`.
    has_dead_buffer_ranges: AtomicBool,
    /// Lock-free latch set once any non-zero sized buffer descriptor has been encoded, interned,
    /// or written into a descriptor heap, avoiding unnecessary `host.buffer_address` calls on
    /// buffer drops when no buffer descriptor exists.
    has_any_buffer_descriptors: AtomicBool,
    /// Token IDs that idle eviction invalidated lately, to count the ones the guest uses again.
    idle_retired: Mutex<RecentSet<u32>>,
    idle_token_reuses: AtomicU64,
    pub(super) tokens: RwLock<DescriptorTokenTable>,
    /// The table's generation, and the formats view tokens number.
    pub(super) view_generation: u32,
    view_formats: RwLock<Vec<Format>>,
    pub(super) placed_range_query: RwLock<Option<VirtualAllocationQueryCallback>>,
    pub(super) memory_pinner: RwLock<Option<Arc<dyn GuestMemoryPinner>>>,
    /// What the command lists of this device bind for a null root view.
    pub(crate) null_root_pages: crate::cmdlist::null_view::NullRootPages,
    /// Threads that large slot scans are split over.
    scan_pool: UploadPreparePool,
    pub(super) write_tracking: std::sync::OnceLock<super::tracked::Tracking>,
    /// No-import exclusion guards keeping live placed shader-visible descriptor heaps off active
    /// external host imports while write tracking is enabled.
    no_import_guards: Mutex<HashMap<u32, Vec<crate::resource::NoImportRangeGuard>>>,
    #[cfg(test)]
    test_counters: DescriptorWriteTestCounters,
}

/// Outcome of visiting one shader-visible heap during a submission sync.
pub(super) struct HeapVisit {
    pub(super) covered: bool,
    #[allow(dead_code)]
    pub(super) left: Vec<(u32, u32)>,
}

impl Default for DescriptorRegistry {
    fn default() -> Self {
        Self::new()
    }
}

pub(super) struct ChangedTokenCandidate {
    pub(super) slot: u32,
    pub(super) prev_w1: u64,
    pub(super) token_id: u32,
    pub(super) generation: u32,
    pub(super) packed_w1: u64,
    /// The whole token, when it carries a view itself and names no table entry.
    pub(super) view: Option<[u64; 4]>,
}

#[derive(Clone, Copy)]
struct ResolvedPayload {
    desc: Descriptor,
    uav_subresource: Option<UavTextureSubresource>,
    buffer_view_meta: Option<BufferViewMeta>,
}

const CACHE_CLEARED: usize = usize::MAX;

#[inline]
pub(super) fn is_dead_buffer_cached(
    dead_ctx: Option<(&DeadBufferRanges, u64, u64)>,
    last_interval: &mut Option<(u64, u64, bool)>,
    bda: u64,
) -> bool {
    let Some((dead, min_addr, max_end)) = dead_ctx else {
        return false;
    };
    if bda < min_addr || bda >= max_end {
        return false;
    }
    if let Some((lo, hi, is_dead)) = *last_interval
        && bda >= lo
        && bda < hi
    {
        return is_dead;
    }
    let interval = dead.lookup_address_interval(bda);
    *last_interval = Some(interval);
    interval.2
}

#[inline]
fn is_retired_texture_cached(
    retired_set: Option<&HashSet<TextureViewId, FxBuildHasher>>,
    last_view: &mut Option<(TextureViewId, bool)>,
    view: TextureViewId,
) -> bool {
    let Some(retired) = retired_set else {
        return false;
    };
    if let Some((prev_view, prev_retired)) = *last_view
        && prev_view == view
    {
        return prev_retired;
    }
    let is_retired = retired.contains(&view);
    *last_view = Some((view, is_retired));
    is_retired
}

#[inline]
fn classify_token_words(
    slot: u32,
    prev_w1: u64,
    words: [u64; 4],
) -> (Option<ChangedTokenCandidate>, Option<ClearedTokenCandidate>) {
    let [_, w1, _, _] = words;
    match decode_xbox_desc_token(words) {
        Some((token_id, generation, packed_w1)) => (
            Some(ChangedTokenCandidate {
                slot,
                prev_w1,
                token_id,
                generation,
                packed_w1,
                view: None,
            }),
            None,
        ),
        None if view_token::is_view_token(words) => (
            Some(ChangedTokenCandidate {
                slot,
                prev_w1,
                token_id: 0,
                generation: 0,
                packed_w1: w1,
                view: Some(words),
            }),
            None,
        ),
        None => (
            None,
            Some(ClearedTokenCandidate {
                slot,
                prev_w1,
                judged_w1: 0,
            }),
        ),
    }
}

/// Address, first slot, slot count and pin of one readable run of a placed heap.
type ReadableSlotRun = (
    usize,
    u32,
    u32,
    Option<Box<dyn crate::exports::GuestMemoryPin>>,
);

/// Inline-first container for readable runs of a placed heap.
///
/// The common single-contiguous-range case stores its run inline without allocating or freeing a
/// `Vec` on every `sync_heap_runs`.
#[derive(Default)]
pub(super) enum ReadableSlotRuns {
    #[default]
    Empty,
    One(ReadableSlotRun),
    Many(Vec<ReadableSlotRun>),
}

impl ReadableSlotRuns {
    #[inline]
    pub(super) fn push(&mut self, run: ReadableSlotRun) {
        match self {
            Self::Empty => *self = Self::One(run),
            Self::One(_) => {
                let Self::One(first) = std::mem::replace(self, Self::Empty) else {
                    unreachable!()
                };
                *self = Self::Many(vec![first, run]);
            }
            Self::Many(runs) => runs.push(run),
        }
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[ReadableSlotRun] {
        match self {
            Self::Empty => &[],
            Self::One(run) => std::slice::from_ref(run),
            Self::Many(runs) => runs.as_slice(),
        }
    }
}

impl std::ops::Deref for ReadableSlotRuns {
    type Target = [ReadableSlotRun];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

pub(super) enum ReadableSlotRunsIter {
    Empty,
    One(Option<ReadableSlotRun>),
    Many(std::vec::IntoIter<ReadableSlotRun>),
}

impl Iterator for ReadableSlotRunsIter {
    type Item = ReadableSlotRun;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Empty => None,
            Self::One(slot) => slot.take(),
            Self::Many(iter) => iter.next(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Empty => (0, Some(0)),
            Self::One(slot) => {
                let n = usize::from(slot.is_some());
                (n, Some(n))
            }
            Self::Many(iter) => iter.size_hint(),
        }
    }
}

impl IntoIterator for ReadableSlotRuns {
    type Item = ReadableSlotRun;
    type IntoIter = ReadableSlotRunsIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        match self {
            Self::Empty => ReadableSlotRunsIter::Empty,
            Self::One(run) => ReadableSlotRunsIter::One(Some(run)),
            Self::Many(runs) => ReadableSlotRunsIter::Many(runs.into_iter()),
        }
    }
}

/// Reusable scratch buffers carried across [`DescriptorRegistry::sync_heap_runs`] calls.
#[derive(Default)]
pub(super) struct SyncRunsScratch {
    pub(super) found: Found,
    pub(super) resolved: Vec<ResolvedMirrorEntry>,
}

impl SyncRunsScratch {
    #[inline]
    fn clear(&mut self) {
        self.found.changed.clear();
        self.found.cleared.clear();
        self.found.changed_blocks = 0;
        self.resolved.clear();
    }

    fn trim_to_cap(&mut self, cap: usize) {
        fn trim<T>(v: &mut Vec<T>, cap: usize) {
            v.clear();
            if v.capacity() > cap {
                v.shrink_to(cap);
            }
        }
        trim(&mut self.found.changed, cap);
        trim(&mut self.found.cleared, cap);
        self.found.changed_blocks = 0;
        trim(&mut self.resolved, cap);
    }
}

/// Maximum per-vector capacity retained in the thread-local [`SyncRunsScratch`] between
/// `sync_heap_runs` calls so bursty heaps never leak unbounded per-thread memory while
/// steady-state per-submit syncs avoid reallocations and `NtFreeVirtualMemory` churn.
pub(super) const MAX_RETAINED_SYNC_SCRATCH: usize = 32_768;

thread_local! {
    static SYNC_RUNS_SCRATCH: std::cell::RefCell<Option<SyncRunsScratch>> =
        const { std::cell::RefCell::new(None) };
}

/// Panic-safe and re-entrancy-safe borrow guard over the thread-local [`SyncRunsScratch`].
pub(super) struct SyncRunsScratchGuard(Option<SyncRunsScratch>);

impl SyncRunsScratchGuard {
    #[inline]
    pub(super) fn acquire() -> Self {
        let mut scratch = SYNC_RUNS_SCRATCH
            .with(|slot| slot.try_borrow_mut().ok().and_then(|mut s| s.take()))
            .unwrap_or_default();
        scratch.clear();
        Self(Some(scratch))
    }

    #[inline]
    pub(super) fn get_mut(&mut self) -> &mut SyncRunsScratch {
        self.0.as_mut().expect("sync runs scratch live until drop")
    }
}

impl Drop for SyncRunsScratchGuard {
    fn drop(&mut self) {
        let Some(mut scratch) = self.0.take() else {
            return;
        };
        scratch.trim_to_cap(MAX_RETAINED_SYNC_SCRATCH);
        let _ = SYNC_RUNS_SCRATCH.with(|slot| {
            if let Ok(mut cached) = slot.try_borrow_mut() {
                *cached = Some(scratch);
            }
        });
    }
}

#[derive(Clone, Copy)]
pub(super) struct ResolvedMirrorEntry {
    pub(super) slot: u32,
    pub(super) prev_w1: u64,
    pub(super) packed_w1: u64,
    pub(super) desc: Descriptor,
    pub(super) uav_subresource: Option<UavTextureSubresource>,
    pub(super) buffer_view_meta: Option<BufferViewMeta>,
}

#[derive(Clone, Copy)]
pub(super) struct ClearedTokenCandidate {
    pub(super) slot: u32,
    pub(super) prev_w1: u64,
    /// The word of the retired token this judgement is about, or 0 where the slot holds none.
    /// Recorded in `last_synced`, so that the same token is not judged again.
    pub(super) judged_w1: u64,
}

pub(crate) fn null_descriptor_for_heap(heap_type: u32) -> Option<Descriptor> {
    match heap_type {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => Some(Descriptor::Buffer(BufferView::raw(0, 0))),
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => Some(Descriptor::Sampler(SamplerDesc::default())),
        _ => None,
    }
}

/// Sort `(first slot, count)` ranges and join those that touch, so that what a sync keeps for the
/// next one does not grow while the host goes on refusing a slot.
fn merge_slot_ranges(ranges: &mut Vec<(u32, u32)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, into| {
        let end = into.0.saturating_add(into.1);
        let joins = next.0 <= end;
        if joins {
            into.1 = end.max(next.0.saturating_add(next.1)) - into.0;
        }
        joins
    });
}

/// The token table's numbers for the memory ledger, read under one lock.
pub(crate) struct TokenCounts {
    pub(crate) live: u64,
    pub(crate) texture_view: u64,
    pub(crate) slots: u64,
    pub(crate) refused: u64,
    pub(crate) buffer_rows: u64,
}

impl DescriptorRegistry {
    /// Every texture view currently referenced by a CBV/SRV/UAV descriptor slot, for the memory
    /// ledger. Read-only: unlike [`Self::snapshot_cbv_srv_uav_heaps`] it prunes nothing, and it
    /// takes one lock at a time.
    pub(crate) fn texture_views_in_slots(&self) -> HashSet<TextureViewId> {
        let heaps = self.all_heap_entries();
        let mut views = HashSet::new();
        for heap in &heaps {
            let len = heap
                .texture_view_slots
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .len();
            views.reserve(len);
            views.extend(
                heap.texture_view_slots
                    .read()
                    .unwrap_or_else(|p| p.into_inner())
                    .iter()
                    .filter(|(_, slots)| !slots.is_empty())
                    .map(|(view, _)| view),
            );
        }
        views
    }

    /// Every registered or detached heap, once.
    pub(super) fn all_heap_entries(&self) -> Vec<Arc<HeapEntry>> {
        let mut heaps: Vec<Arc<HeapEntry>> = self
            .heaps
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .cloned()
            .collect();
        heaps.extend(
            self.all_cbv_srv_uav_heaps
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .iter()
                .filter_map(Weak::upgrade),
        );
        heaps.sort_unstable_by_key(Arc::as_ptr);
        heaps.dedup_by(|a, b| Arc::ptr_eq(a, b));
        heaps
    }

    /// Non-blocking variant of [`Self::texture_views_in_slots`]. Returns `Err(reason)` immediately
    /// if any heap registry or slot-map lock is contended.
    pub(crate) fn try_texture_views_in_slots(
        &self,
    ) -> Result<HashSet<TextureViewId>, &'static str> {
        let heaps = self.try_all_heap_entries()?;
        let mut views = HashSet::new();
        for heap in &heaps {
            let slots = match heap.texture_view_slots.try_read() {
                Ok(guard) => guard,
                Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    return Err("descriptor_heap texture_view_slots lock held");
                }
            };
            views.reserve(slots.len());
            views.extend(
                slots
                    .iter()
                    .filter(|(_, slots)| !slots.is_empty())
                    .map(|(view, _)| view),
            );
        }
        Ok(views)
    }

    fn try_all_heap_entries(&self) -> Result<Vec<Arc<HeapEntry>>, &'static str> {
        let mut heaps: Vec<Arc<HeapEntry>> = match self.heaps.try_read() {
            Ok(guard) => guard.values().cloned().collect(),
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner().values().cloned().collect(),
            Err(std::sync::TryLockError::WouldBlock) => {
                return Err("descriptor_registry heaps lock held");
            }
        };
        let all_cbv = match self.all_cbv_srv_uav_heaps.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                return Err("descriptor_registry cbv_srv_uav heaps lock held");
            }
        };
        heaps.extend(all_cbv.iter().filter_map(Weak::upgrade));
        drop(all_cbv);
        heaps.sort_unstable_by_key(Arc::as_ptr);
        heaps.dedup_by(|a, b| Arc::ptr_eq(a, b));
        Ok(heaps)
    }

    /// `(live tokens, live tokens referring to a texture view, token table length)` for the
    /// memory ledger.
    pub(crate) fn token_counts(&self) -> (u64, u64, u64) {
        let table = self.tokens.read().unwrap_or_else(|p| p.into_inner());
        (
            // `dedup` holds exactly the records that have not been invalidated.
            table.dedup.len() as u64,
            table.view_to_tokens.values().map(|t| t.len() as u64).sum(),
            table.records.len() as u64,
        )
    }

    /// What [`Self::token_counts`], [`Self::token_refusals`] and [`Self::token_buffer_rows`] say,
    /// without waiting. `None` if a writer holds `tokens`.
    pub(crate) fn try_token_counts(&self) -> Option<TokenCounts> {
        let table = match self.tokens.try_read() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        Some(TokenCounts {
            live: table.dedup.len() as u64,
            texture_view: table.view_to_tokens.values().map(|t| t.len() as u64).sum(),
            slots: table.records.len() as u64,
            refused: table.refused,
            buffer_rows: table.buffer_rows,
        })
    }

    /// The number a token carries for `format`, 0 for none. `None` once the numbers run out.
    fn view_format_number(&self, format: Option<Format>) -> Option<u8> {
        let Some(format) = format else {
            return Some(0);
        };
        let at = |formats: &[Format]| formats.iter().position(|&known| known == format);
        let known = at(&self.view_formats.read().unwrap_or_else(|p| p.into_inner()));
        let index = known.unwrap_or_else(|| {
            let mut formats = self.view_formats.write().unwrap_or_else(|p| p.into_inner());
            at(&formats).unwrap_or_else(|| {
                formats.push(format);
                formats.len() - 1
            })
        });
        u8::try_from(index + 1).ok()
    }

    /// Decode an inline buffer view token, acquiring `formats_guard` lazily at most once across a
    /// batch when any formatted view token is encountered, and recording whether a non-zero buffer
    /// descriptor was seen into `saw_buffer_desc` for batched latch updates.
    #[inline]
    fn decode_view_token_with_formats<'a>(
        &'a self,
        words: [u64; 4],
        is_cbv_srv_uav: bool,
        formats_guard: &mut Option<std::sync::RwLockReadGuard<'a, Vec<Format>>>,
        saw_buffer_desc: &mut bool,
    ) -> Option<(BufferView, Option<BufferViewMeta>)> {
        if !is_cbv_srv_uav {
            return None;
        }
        // Most views have no format: they take no lock here. When a formatted view token appears,
        // acquire `view_formats.read()` once for the rest of the batch (leaf lock after `tokens`).
        let formats = if view_token::has_format(words) {
            formats_guard
                .get_or_insert_with(|| self.view_formats.read().unwrap_or_else(|p| p.into_inner()))
                .as_slice()
        } else {
            &[]
        };
        let (view, buffer_view_meta) = view_token::decode(self.view_generation, words, formats)?;
        if view.address != 0 && view.size != 0 {
            *saw_buffer_desc = true;
        }
        Some((view, buffer_view_meta))
    }

    /// Table rows that hold a buffer view. A view its token can hold has none.
    pub(crate) fn token_buffer_rows(&self) -> u64 {
        self.tokens
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .buffer_rows
    }

    /// Views that got no token because the table was full.
    pub(crate) fn token_refusals(&self) -> u64 {
        self.tokens
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .refused
    }

    #[cfg(test)]
    pub(super) fn set_token_limit(&self, limit: usize) {
        self.tokens.write().unwrap_or_else(|p| p.into_inner()).limit = limit;
    }

    /// Create an empty descriptor registry (heap IDs start at `1`).
    pub fn new() -> Self {
        let table = DescriptorTokenTable::new();
        let view_generation = table.generation;
        Self {
            next_id: AtomicU32::new(1),
            scrub_gate: RwLock::new(()),
            heaps: RwLock::new(HeapTable::new()),
            all_cbv_srv_uav_heaps: Mutex::new(Vec::new()),
            retired_texture_views: RwLock::new(HashSet::with_hasher(FxBuildHasher)),
            has_retired_texture_views: AtomicBool::new(false),
            dead_buffer_ranges: RwLock::new(DeadBufferRanges::default()),
            has_dead_buffer_ranges: AtomicBool::new(false),
            has_any_buffer_descriptors: AtomicBool::new(false),
            idle_retired: Mutex::new(RecentSet::default()),
            idle_token_reuses: AtomicU64::new(0),
            tokens: RwLock::new(table),
            view_generation,
            view_formats: Default::default(),
            placed_range_query: RwLock::new(None),
            memory_pinner: RwLock::new(None),
            null_root_pages: Default::default(),
            scan_pool: new_scan_pool(),
            write_tracking: Default::default(),
            no_import_guards: Mutex::new(HashMap::new()),
            #[cfg(test)]
            test_counters: DescriptorWriteTestCounters::default(),
        }
    }

    /// Acquire the exclusive `tokens` write lock and count it in per-frame telemetry.
    pub(super) fn lock_tokens_write(
        &self,
    ) -> std::sync::RwLockWriteGuard<'_, DescriptorTokenTable> {
        crate::frame_cost::add_descriptor_token_exclusive_lock();
        #[cfg(test)]
        self.test_counters
            .token_exclusive_locks
            .fetch_add(1, Ordering::Relaxed);
        self.tokens.write().unwrap_or_else(|p| p.into_inner())
    }

    /// Count descriptor token lookups satisfied under the shared read lock.
    pub(super) fn record_token_shared_hits(&self, hits: u64) {
        crate::frame_cost::add_descriptor_token_shared_hits(hits);
        #[cfg(test)]
        if hits > 0 {
            self.test_counters
                .token_shared_hits
                .fetch_add(hits, Ordering::Relaxed);
        }
    }

    /// Count host-backed `CopyDescriptors*` copied slots and contiguous destination runs.
    pub(crate) fn record_copied_run_stats(&self, slots: u64, runs: u64) {
        crate::frame_cost::add_descriptor_copy(slots, runs);
        #[cfg(test)]
        {
            if slots > 0 {
                self.test_counters
                    .copied_slots
                    .fetch_add(slots, Ordering::Relaxed);
            }
            if runs > 0 {
                self.test_counters
                    .copied_runs
                    .fetch_add(runs, Ordering::Relaxed);
            }
        }
    }

    /// Per-registry `(token_exclusive_locks, token_shared_hits, copied_slots, copied_runs)` for
    /// tests that must not depend on process-global `frame_cost` counters.
    #[cfg(test)]
    pub(crate) fn write_test_counters(&self) -> (u64, u64, u64, u64) {
        (
            self.test_counters
                .token_exclusive_locks
                .load(Ordering::Relaxed),
            self.test_counters.token_shared_hits.load(Ordering::Relaxed),
            self.test_counters.copied_slots.load(Ordering::Relaxed),
            self.test_counters.copied_runs.load(Ordering::Relaxed),
        )
    }

    /// Encode a `CBV_SRV_UAV` buffer view directly into a 32-byte inline view token when it fits,
    /// avoiding any `tokens` table lock or row allocation.
    pub(super) fn try_encode_buffer_view_token(
        &self,
        heap_type: u32,
        desc: Descriptor,
        uav_subresource: Option<UavTextureSubresource>,
        buffer_view_meta: Option<BufferViewMeta>,
    ) -> Option<[u64; 4]> {
        let Descriptor::Buffer(view) = desc else {
            return None;
        };
        if heap_type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || uav_subresource.is_some() {
            return None;
        }
        let format = self.view_format_number(view.format)?;
        let meta = buffer_view_meta.map(BufferViewMeta::normalized_for_token);
        let words = view_token::encode(self.view_generation, format, &view, meta.as_ref())?;
        if view.address != 0 && view.size != 0 {
            self.note_buffer_descriptor_present();
        }
        Some(words)
    }

    /// Lock-free check whether any texture view is currently retired pending destruction.
    #[inline]
    pub(crate) fn has_retired_texture_views(&self) -> bool {
        self.has_retired_texture_views.load(Ordering::Acquire)
    }

    /// Return `true` if `view` has been retired pending deferred destruction (`#1089`).
    #[inline]
    pub(crate) fn is_texture_view_retired(&self, view: TextureViewId) -> bool {
        if !self.has_retired_texture_views.load(Ordering::Acquire) {
            return false;
        }
        self.retired_texture_views
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .contains(&view)
    }

    /// Lock-free check whether any dead host buffer BDA range is currently tracked.
    #[inline]
    pub(crate) fn has_dead_buffer_ranges(&self) -> bool {
        self.has_dead_buffer_ranges.load(Ordering::Acquire)
    }

    /// Lock-free check whether any non-zero sized buffer descriptor has been created/written on
    /// this registry.
    #[inline]
    pub(crate) fn has_any_buffer_descriptors(&self) -> bool {
        self.has_any_buffer_descriptors.load(Ordering::Acquire)
    }

    /// Record that a non-zero sized buffer descriptor has been encoded, interned, or written.
    #[inline]
    pub(crate) fn note_buffer_descriptor_present(&self) {
        if !self.has_any_buffer_descriptors.load(Ordering::Relaxed) {
            self.has_any_buffer_descriptors
                .store(true, Ordering::Release);
        }
    }

    /// Return `true` if `addr` falls inside a dead host buffer device-address range.
    #[inline]
    pub(crate) fn is_buffer_bda_dead(&self, addr: u64) -> bool {
        if addr == 0 || !self.has_dead_buffer_ranges.load(Ordering::Acquire) {
            return false;
        }
        self.dead_buffer_ranges
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .contains_address(addr)
    }

    /// Clear `[base, base + size)` from `dead_buffer_ranges` when a new live host buffer is
    /// created or imported at a recycled host device address.
    pub(crate) fn note_live_buffer_range(&self, base: u64, size: u64) {
        if base == 0 || size == 0 || !self.has_dead_buffer_ranges.load(Ordering::Acquire) {
            return;
        }
        let mut dead = self
            .dead_buffer_ranges
            .write()
            .unwrap_or_else(|p| p.into_inner());
        if dead.clear_live_range(base, size) && dead.is_empty() {
            self.has_dead_buffer_ranges.store(false, Ordering::Release);
        }
    }

    /// Remove destroyed [`TextureViewId`] handles from `retired_texture_views` after
    /// [`HostGpu::destroy_texture_view`] completes so the set stays bounded (`#1089`).
    pub(crate) fn clear_retired_texture_views(
        &self,
        views: impl IntoIterator<Item = TextureViewId>,
    ) {
        let mut iter = views.into_iter().peekable();
        if iter.peek().is_none() || !self.has_retired_texture_views.load(Ordering::Acquire) {
            return;
        }
        let mut retired = self
            .retired_texture_views
            .write()
            .unwrap_or_else(|p| p.into_inner());
        for view in iter {
            retired.remove(&view);
        }
        if retired.is_empty() {
            self.has_retired_texture_views
                .store(false, Ordering::Release);
        }
    }

    /// Inspect a `CopyDescriptors` source snapshot once under `retired_texture_views.read()` and
    /// (when non-empty) `dead_buffer_ranges.read()`.
    ///
    /// Returns `None` on the common fast path when no snapshot slot references a retired view or
    /// dead buffer device address; otherwise returns a per-slot mask marking retired entries so
    /// callers write `null_desc` without calling `host.copy_descriptors` or re-interning a token.
    pub(crate) fn filter_retired_slots(&self, snapshot: &[CpuDescriptorSlot]) -> Option<Vec<bool>> {
        let retired = self
            .has_retired_texture_views
            .load(Ordering::Acquire)
            .then(|| {
                self.retired_texture_views
                    .read()
                    .unwrap_or_else(|p| p.into_inner())
            });
        let retired_set = retired.as_deref().filter(|r| !r.is_empty());
        let dead_bufs = self
            .has_dead_buffer_ranges
            .load(Ordering::Acquire)
            .then(|| {
                self.dead_buffer_ranges
                    .read()
                    .unwrap_or_else(|p| p.into_inner())
            });
        let dead_ctx = dead_bufs
            .as_deref()
            .filter(|d| !d.is_empty())
            .and_then(|d| d.bounding_span().map(|(min, max)| (d, min, max)));
        if retired_set.is_none() && dead_ctx.is_none() {
            return None;
        }
        let mut last_tex_view: Option<(TextureViewId, bool)> = None;
        let mut last_dead_interval: Option<(u64, u64, bool)> = None;
        let mut mask: Option<Vec<bool>> = None;
        for (i, &slot) in snapshot.iter().enumerate() {
            let is_retired_tex = slot_texture_view_id(slot).is_some_and(|view| {
                is_retired_texture_cached(retired_set, &mut last_tex_view, view)
            });
            let is_dead_buf = slot_buffer_bda(slot)
                .is_some_and(|bda| is_dead_buffer_cached(dead_ctx, &mut last_dead_interval, bda));
            if is_retired_tex || is_dead_buf {
                let vec = mask.get_or_insert_with(|| vec![false; snapshot.len()]);
                vec[i] = true;
            }
        }
        mask
    }

    #[cfg(test)]
    pub(crate) fn retired_texture_view_count(&self) -> usize {
        self.retired_texture_views
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .len()
    }

    /// Acquire the shared read side of the outermost descriptor scrub gate so descriptor writes,
    /// syncs, and copies cannot race with [`Self::scrub_texture_views`].
    ///
    /// Callers must never nest two `scrub_gate` read guards on the same thread (to avoid
    /// write-preferring RWLock starvation on Windows SRWLock).
    pub(crate) fn lock_scrub_read(&self) -> std::sync::RwLockReadGuard<'_, ()> {
        self.scrub_gate.read().unwrap_or_else(|p| p.into_inner())
    }

    /// Install guest virtual-memory query/pin callbacks used to validate `Placed` descriptor
    /// heap backing reads and writes before dereferencing guest addresses.
    pub(crate) fn set_memory_hooks(
        &self,
        placed_range_query: Option<VirtualAllocationQueryCallback>,
        memory_pinner: Option<Arc<dyn GuestMemoryPinner>>,
    ) {
        *self
            .placed_range_query
            .write()
            .unwrap_or_else(|p| p.into_inner()) = placed_range_query;
        *self
            .memory_pinner
            .write()
            .unwrap_or_else(|p| p.into_inner()) = memory_pinner;
    }

    /// Intern an immutable Xbox CPU descriptor token for `(heap_type, desc, uav_subresource)`
    /// and return its encoded 32-byte `[u64; 4]` words.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn intern_xbox_token(
        &self,
        heap_type: u32,
        desc: Descriptor,
        uav_subresource: Option<UavTextureSubresource>,
    ) -> Option<[u64; 4]> {
        self.intern_xbox_token_with_meta(heap_type, desc, uav_subresource, None)
    }

    /// Intern an immutable Xbox CPU descriptor token carrying optional sparse [`BufferViewMeta`].
    ///
    /// Refuses to intern tokens for any [`TextureViewId`] currently marked retired (`#1089`).
    /// Looks up existing table tokens under the shared `tokens.read()` lock first and upgrades
    /// to `tokens.write()` only on a miss (rechecking `dedup` under the write lock).
    pub(crate) fn intern_xbox_token_with_meta(
        &self,
        heap_type: u32,
        desc: Descriptor,
        uav_subresource: Option<UavTextureSubresource>,
        buffer_view_meta: Option<BufferViewMeta>,
    ) -> Option<[u64; 4]> {
        if let Some(bda) = descriptor_buffer_bda(desc)
            && self.is_buffer_bda_dead(bda)
        {
            return None;
        }
        if let Some(words) =
            self.try_encode_buffer_view_token(heap_type, desc, uav_subresource, buffer_view_meta)
        {
            return Some(words);
        }
        let key =
            DescriptorTokenKey::from_parts(heap_type, desc, uav_subresource, buffer_view_meta)?;
        // Preserve strict lock order: `retired_texture_views` -> `tokens`.
        let retired_guard = descriptor_texture_view_id(desc)
            .filter(|_| self.has_retired_texture_views.load(Ordering::Acquire))
            .map(|view| {
                let guard = self
                    .retired_texture_views
                    .read()
                    .unwrap_or_else(|p| p.into_inner());
                (view, guard)
            });
        if let Some((view, ref retired)) = retired_guard
            && retired.contains(&view)
        {
            return None;
        }
        {
            let table = self.tokens.read().unwrap_or_else(|p| p.into_inner());
            if let Some((token_id, generation)) = table.lookup(&key) {
                self.record_token_shared_hits(1);
                return Some(encode_xbox_desc_token(token_id, generation));
            }
        }
        let mut table = self.lock_tokens_write();
        let (token_id, generation) = table.intern_key(key, desc)?;
        if descriptor_buffer_bda(desc).is_some() {
            self.note_buffer_descriptor_present();
        }
        Some(encode_xbox_desc_token(token_id, generation))
    }

    /// Return `true` when `words` is a valid, live Xbox CPU descriptor token in this registry
    /// whose decoded descriptor, heap type, UAV subresource metadata, and buffer-view metadata
    /// match `(heap_type, desc, uav_subresource, buffer_view_meta)`.
    ///
    /// - Table tokens (`XBOX_DESC_TOKEN_MAGIC`) are verified via `decode_xbox_desc_token`,
    ///   `view_generation`, and a direct O(1) `records[token_id - 1]` check under `tokens.read()`
    ///   (no `DescriptorTokenKey` construction, hashing, or `dedup` probe).
    /// - Inline buffer `view_token`s are validated without acquiring `tokens` (`view_formats.read()`
    ///   is taken only for formatted typed views).
    pub(crate) fn validate_xbox_token_matches(
        &self,
        words: [u64; 4],
        heap_type: u32,
        desc: Descriptor,
        uav_subresource: Option<UavTextureSubresource>,
        buffer_view_meta: Option<BufferViewMeta>,
    ) -> bool {
        let [w0, _, _, _] = words;
        if w0 == super::encoding::XBOX_DESC_TOKEN_MAGIC {
            let Some((token_id, generation, _)) = decode_xbox_desc_token(words) else {
                return false;
            };
            if generation != self.view_generation || token_id == 0 {
                return false;
            }
            let Some(expected_key) = DescriptorKey::from_descriptor(desc) else {
                return false;
            };
            let norm_buf_meta = buffer_view_meta.map(BufferViewMeta::normalized_for_token);
            let table = self.tokens.read().unwrap_or_else(|p| p.into_inner());
            let Some(rec) = table.resolve_ref(token_id, generation, heap_type) else {
                return false;
            };
            return DescriptorKey::from_descriptor(rec.desc) == Some(expected_key)
                && rec.uav_subresource == uav_subresource
                && rec.buffer_view_meta == norm_buf_meta;
        }
        if (w0 & 0xFFFF) == view_token::TAG {
            if heap_type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || uav_subresource.is_some() {
                return false;
            }
            let Descriptor::Buffer(expected_view) = desc else {
                return false;
            };
            if buffer_view_meta.is_some_and(|m| m.slab_id.is_some() && m.guest_va == 0) {
                return false;
            }
            let formats_guard = view_token::has_format(words)
                .then(|| self.view_formats.read().unwrap_or_else(|p| p.into_inner()));
            let formats = formats_guard.as_deref().map_or(&[][..], Vec::as_slice);
            let Some((decoded_view, decoded_meta)) =
                view_token::decode(self.view_generation, words, formats)
            else {
                return false;
            };
            return decoded_view == expected_view
                && super::commit::buffer_view_meta_matches_token(buffer_view_meta, decoded_meta);
        }
        false
    }

    /// Write an encoded 32-byte Xbox CPU descriptor token into `entry`'s CPU backing at `slot`
    /// and update `entry.last_synced[slot]` when tracked.
    ///
    /// For `Placed` heaps, verifies committed CPU writability (preferring
    /// `GuestMemoryPinner::pin_writable`, falling back to `is_committed_writable_guest_range`)
    /// before touching guest memory; returns `false` without faulting if unmapped, unwritable,
    /// or when no validation hook is installed.
    pub(crate) fn write_xbox_slot_token(
        &self,
        entry: &HeapEntry,
        slot: u32,
        words: [u64; 4],
    ) -> bool {
        if slot >= entry.desc.num_descriptors {
            return false;
        }
        let wrote = match &entry.cpu_backing {
            HeapCpuBacking::Owned(storage) => {
                let Some(cell) = storage.get(slot as usize) else {
                    return false;
                };
                cell.write_words(words);
                true
            }
            HeapCpuBacking::Placed(backing) => {
                let Some(slot_offset) = (slot as usize).checked_mul(DESCRIPTOR_HANDLE_INCREMENT)
                else {
                    return false;
                };
                let Some(slot_end) = slot_offset.checked_add(DESCRIPTOR_HANDLE_INCREMENT) else {
                    return false;
                };
                if slot_end > backing.byte_len {
                    return false;
                }
                let Some(addr) = backing.address.checked_add(slot_offset) else {
                    return false;
                };
                if addr == 0 || !addr.is_multiple_of(align_of::<AtomicU64>()) {
                    return false;
                }
                let _pin = {
                    let pinner_guard = self.memory_pinner.read().unwrap_or_else(|p| p.into_inner());
                    if let Some(pinner) = pinner_guard.as_ref() {
                        let Some(pin) = pinner.pin_writable(addr, DESCRIPTOR_HANDLE_INCREMENT)
                        else {
                            return false;
                        };
                        Some(pin)
                    } else {
                        drop(pinner_guard);
                        let query_guard = self
                            .placed_range_query
                            .read()
                            .unwrap_or_else(|p| p.into_inner());
                        let Some(query) = query_guard.as_ref() else {
                            return false;
                        };
                        if !is_committed_writable_guest_range(
                            query,
                            addr as u64,
                            DESCRIPTOR_HANDLE_INCREMENT as u64,
                        ) {
                            return false;
                        }
                        None
                    }
                };
                // SAFETY: `addr` is non-null, 8-byte aligned, inside `backing`, and either held
                // under a live writable `_pin` or verified committed+writable via `query`.
                let atomics = unsafe { &*(addr as *const [AtomicU64; 4]) };
                // Skip stores when the slot already holds the exact same 32-byte token: avoids
                // faulting on read-only write-tracked pages (and dirtying cache lines elsewhere).
                if atomics[1].load(Ordering::Relaxed) != words[1]
                    || atomics[0].load(Ordering::Acquire) != words[0]
                    || atomics[2].load(Ordering::Relaxed) != words[2]
                    || atomics[3].load(Ordering::Relaxed) != words[3]
                {
                    atomics[3].store(words[3], Ordering::Relaxed);
                    atomics[2].store(words[2], Ordering::Relaxed);
                    atomics[1].store(words[1], Ordering::Relaxed);
                    atomics[0].store(words[0], Ordering::Release);
                }
                true
            }
        };
        if wrote {
            entry.set_last_synced_word(slot, words[1]);
        }
        wrote
    }

    /// Return the numeric heap ID of `entry` if registered (pointer-identity check).
    fn find_heap_id(&self, entry: &HeapEntry) -> u32 {
        self.heaps
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .find_heap_id(entry)
    }

    /// Maximum eager reservation per growth step inside [`Self::collect_slot_changes`], matching
    /// the descriptor scan block size so hot blocks skip repeated `RawVec::grow_one` reallocations
    /// without over-allocating for sparse or large untracked scans.
    const SLOT_SCAN_RESERVE_CAP: usize = 64;

    /// Scan a slice of readable, 32-byte-aligned `[AtomicU64; 4]` slots in `[start_slot..end_slot)`
    /// against `last_synced` (or unconditionally check magic tokens when `last_synced` is empty,
    /// e.g. non-shader-visible staging heaps during `CopyDescriptors*`).
    pub(super) fn collect_slot_changes(
        slots_ptr: *const [AtomicU64; 4],
        slots_base: u32,
        count: u32,
        last_synced: &[AtomicU64],
        clear_untracked_owned: bool,
        changed: &mut Vec<ChangedTokenCandidate>,
        cleared: &mut Vec<ClearedTokenCandidate>,
    ) {
        let use_last_synced = !last_synced.is_empty();
        let effective_count = if use_last_synced {
            count.min(
                u32::try_from(last_synced.len().saturating_sub(slots_base as usize))
                    .unwrap_or(u32::MAX),
            )
        } else {
            count
        };
        for i in 0..effective_count {
            let slot = slots_base + i;
            let prev = if use_last_synced {
                // Before the slot, see `SyncedWords`.
                let Some(word) = last_synced.get(slot as usize) else {
                    break;
                };
                super::synced_words::load(word)
            } else {
                0
            };
            let remaining = (effective_count - i) as usize;
            // SAFETY: Caller guarantees `slots_ptr` covers `count` valid, 8-byte-aligned,
            // committed-readable `[AtomicU64; 4]` elements for the duration of this call.
            let cell = unsafe { &*slots_ptr.add(i as usize) };
            let mut clear = || {
                if (use_last_synced && prev != 0) || (!use_last_synced && clear_untracked_owned) {
                    if cleared.len() == cleared.capacity() {
                        cleared.reserve(remaining.min(Self::SLOT_SCAN_RESERVE_CAP));
                    }
                    cleared.push(ClearedTokenCandidate {
                        slot,
                        prev_w1: prev,
                        judged_w1: 0,
                    });
                }
            };
            let w0 = cell[0].load(Ordering::Acquire);
            if !is_token_word(w0) {
                clear();
                continue;
            }
            let w1 = cell[1].load(Ordering::Relaxed);
            if use_last_synced && w1 == prev {
                continue;
            }
            let w2 = cell[2].load(Ordering::Relaxed);
            let w3 = cell[3].load(Ordering::Relaxed);
            let words = [w0, w1, w2, w3];
            let (token_id, generation, packed_w1, view) = match decode_xbox_desc_token(words) {
                Some((token_id, generation, packed_w1)) => (token_id, generation, packed_w1, None),
                None if view_token::is_view_token(words) => (0, 0, w1, Some(words)),
                None => {
                    // The words do not belong together. A title may keep a list of its free
                    // descriptors in their first bytes and still copy one of them into a table,
                    // or it is writing this slot right now. What the slot held is replaced
                    // either way. Nothing is judged, so a token completed later is taken.
                    clear();
                    continue;
                }
            };
            if changed.len() == changed.capacity() {
                changed.reserve(remaining.min(Self::SLOT_SCAN_RESERVE_CAP));
            }
            changed.push(ChangedTokenCandidate {
                slot,
                prev_w1: prev,
                token_id,
                generation,
                packed_w1,
                view,
            });
        }
    }

    /// Readable, 32-byte-slot-aligned runs of a placed heap inside `[range_start, range_end)`,
    /// each with the pin that keeps it readable. `start_slot` is the slot at `range_start`.
    pub(super) fn readable_placed_runs(
        &self,
        base: usize,
        range_start: usize,
        range_end: usize,
        start_slot: u32,
    ) -> ReadableSlotRuns {
        let query = self
            .placed_range_query
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        let pinner = self
            .memory_pinner
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        let range_len = range_end - range_start;
        let mut readable_runs = ReadableSlotRuns::Empty;
        if let Some(ref query) = query {
            if let Some(ref pinner) = pinner
                && let Some(batched) = pinner.query_and_pin_readable_runs(
                    range_start,
                    range_end,
                    base,
                    DESCRIPTOR_HANDLE_INCREMENT,
                    MAX_PLACED_SCAN_STEPS,
                )
            {
                for (sub_addr, sub_bytes, pin) in batched {
                    if sub_addr < base || sub_bytes == 0 {
                        continue;
                    }
                    let sub_slot = ((sub_addr - base) / DESCRIPTOR_HANDLE_INCREMENT) as u32;
                    let sub_count = (sub_bytes / DESCRIPTOR_HANDLE_INCREMENT) as u32;
                    if sub_count > 0 {
                        readable_runs.push((sub_addr, sub_slot, sub_count, Some(pin)));
                    }
                }
                return readable_runs;
            }
            let mut cursor = range_start;
            let mut steps = 0usize;
            while cursor < range_end && steps < MAX_PLACED_SCAN_STEPS {
                steps += 1;
                let Some(info) = query(cursor) else {
                    break;
                };
                if info.region_size == 0 {
                    break;
                }
                let Some(region_end) = info.region_base.checked_add(info.region_size) else {
                    break;
                };
                if cursor < info.region_base || region_end <= cursor {
                    break;
                }
                let sub_end = region_end.min(range_end);
                if info.committed && is_readable_page_protection(info.protection) {
                    // Align inward to 32-byte slot boundaries relative to `base`.
                    let rel_start = cursor - base;
                    let rel_end = sub_end - base;
                    let aligned_rel_start = rel_start.div_ceil(DESCRIPTOR_HANDLE_INCREMENT)
                        * DESCRIPTOR_HANDLE_INCREMENT;
                    let aligned_rel_end =
                        (rel_end / DESCRIPTOR_HANDLE_INCREMENT) * DESCRIPTOR_HANDLE_INCREMENT;
                    if aligned_rel_start < aligned_rel_end {
                        let sub_addr = base + aligned_rel_start;
                        let sub_bytes = aligned_rel_end - aligned_rel_start;
                        let sub_slot = (aligned_rel_start / DESCRIPTOR_HANDLE_INCREMENT) as u32;
                        let sub_count = (sub_bytes / DESCRIPTOR_HANDLE_INCREMENT) as u32;
                        let pin = if let Some(ref pinner) = pinner {
                            let Some(pin) = pinner.pin_readable(sub_addr, sub_bytes) else {
                                cursor = sub_end;
                                continue;
                            };
                            Some(pin)
                        } else {
                            None
                        };
                        readable_runs.push((sub_addr, sub_slot, sub_count, pin));
                    }
                }
                cursor = sub_end;
            }
        } else if let Some(ref pinner) = pinner
            && let Some(pin) = pinner.pin_readable(range_start, range_len)
        {
            let count = (range_len / DESCRIPTOR_HANDLE_INCREMENT) as u32;
            readable_runs.push((range_start, start_slot, count, Some(pin)));
        }
        readable_runs
    }

    /// Retire the views of every `candidates` entry that no descriptor slot holds, and return for
    /// each entry whether it was retired. The slot check and the retirement happen under one
    /// `scrub_gate` write hold, so no descriptor write can land between them; a later write of a
    /// retired view publishes a null descriptor. Makes no host calls.
    pub(crate) fn retire_unbound_texture_views(
        &self,
        candidates: &[Vec<TextureViewId>],
    ) -> Vec<bool> {
        let _scrub_guard = self.scrub_gate.write().unwrap_or_else(|p| p.into_inner());
        let in_slots = self.texture_views_in_slots();
        let unbound: Vec<bool> = candidates
            .iter()
            .map(|views| !views.iter().any(|view| in_slots.contains(view)))
            .collect();
        let dead: HashSet<TextureViewId> = candidates
            .iter()
            .zip(&unbound)
            .filter(|&(_, &unbound)| unbound)
            .flat_map(|(views, _)| views.iter().copied())
            .collect();
        if dead.is_empty() {
            return unbound;
        }
        {
            let mut retired = self
                .retired_texture_views
                .write()
                .unwrap_or_else(|p| p.into_inner());
            retired.extend(dead.iter().copied());
            self.has_retired_texture_views
                .store(true, Ordering::Release);
        }
        let mut table = self.lock_tokens_write();
        let ids: Vec<u32> = dead
            .iter()
            .filter_map(|view| table.view_to_tokens.get(view))
            .flatten()
            .copied()
            .collect();
        let mut idle_retired = self.idle_retired.lock().unwrap_or_else(|p| p.into_inner());
        let now = Instant::now();
        for &id in &ids {
            idle_retired.insert(now, id);
        }
        table.invalidate_texture_views(&dead);
        unbound
    }

    /// Distinct tokens of idle-evicted textures that the guest later tried to use: each is a
    /// descriptor that now reads as null. A token is remembered for 10 to 20 minutes after the
    /// eviction, so a later use is not counted.
    pub(crate) fn idle_retired_token_reuses(&self) -> u64 {
        self.idle_token_reuses.load(Ordering::Relaxed)
    }

    /// Scan `[start_slot .. start_slot + count)` of `entry`'s CPU backing for raw-copied Xbox
    /// descriptor tokens and mirror any changed or cleared slots into `host`.
    ///
    /// Lock ordering: `placed_range_query`/`memory_pinner` (discover and pin all readable
    /// subranges) -> scan, with no lock -> drop pins -> `scrub_gate` (read) -> `tokens` (resolve)
    /// -> `order` -> `slots` -> `uav_subresources` (commit).
    /// No `heaps` lock is held across scanning or host calls, and no guest callback runs under
    /// `scrub_gate`.
    ///
    /// Returns `false` when another sync changed `last_synced` between this one's read and its
    /// write, when any slot of the range was not read, or when the host refused a descriptor: the
    /// caller must then not treat the range as up to date.
    pub(crate) fn sync_heap_range(
        &self,
        host: &dyn HostGpu,
        entry: &HeapEntry,
        start_slot: u32,
        count: u32,
        source: &'static str,
    ) -> bool {
        self.sync_heap_range_observed(
            host,
            entry,
            start_slot,
            count,
            source,
            &mut Vec::new(),
            None,
            None,
        )
    }

    /// [`Self::sync_heap_range`], adding to `left` the slots it left out because another sync
    /// changed them meanwhile (the host may hold something older than the guest wrote there),
    /// telling `differing_slots` the slots that the scan found to differ from the last sync, and
    /// optionally recording the scan-only duration (excluding resolve, commit, and host writes).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sync_heap_range_observed(
        &self,
        host: &dyn HostGpu,
        entry: &HeapEntry,
        start_slot: u32,
        count: u32,
        source: &'static str,
        left: &mut Vec<u32>,
        differing_slots: Option<&mut Vec<u32>>,
        scan_elapsed: Option<&mut Duration>,
    ) -> bool {
        if count == 0 {
            return true;
        }
        if entry.host_heap_id().is_none() || null_descriptor_for_heap(entry.desc.ty).is_none() {
            return false;
        }
        let Some(end_slot) = start_slot.checked_add(count) else {
            return false;
        };
        if end_slot > entry.desc.num_descriptors {
            return false;
        }
        let run = start_slot..end_slot;
        self.sync_heap_runs(
            host,
            entry,
            &[run],
            source,
            left,
            differing_slots,
            scan_elapsed,
        )
    }

    /// [`Self::sync_heap_range_observed`] for several runs of slots, sorted and without overlap:
    /// one query and pin of the memory from the first to the last, and one commit of what all of
    /// them found.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sync_heap_runs(
        &self,
        host: &dyn HostGpu,
        entry: &HeapEntry,
        runs: &[Range<u32>],
        source: &'static str,
        _left: &mut Vec<u32>,
        differing_slots: Option<&mut Vec<u32>>,
        scan_elapsed: Option<&mut Duration>,
    ) -> bool {
        let (Some(first), Some(last)) = (runs.first(), runs.last()) else {
            return true;
        };
        let (start_slot, end_slot) = (first.start, last.end);
        let Some(host_heap) = entry.host_heap_id() else {
            return false;
        };
        let Some(null_desc) = null_descriptor_for_heap(entry.desc.ty) else {
            return false;
        };
        if start_slot >= end_slot || end_slot > entry.desc.num_descriptors {
            return false;
        }
        let count: u64 = runs.iter().map(|run| u64::from(run.end - run.start)).sum();
        let is_owned = matches!(entry.cpu_backing, HeapCpuBacking::Owned(_));
        let mut scratch_guard = SyncRunsScratchGuard::acquire();
        let scratch = scratch_guard.get_mut();
        let scan_began = scan_elapsed.is_some().then(Instant::now);
        let (uses_last_synced, read_all) = match &entry.cpu_backing {
            HeapCpuBacking::Owned(storage) => {
                let last_synced = entry.last_synced.as_slice();
                let mut read_all = true;
                for run in runs {
                    let Some(slice) = storage.get_range(run.start as usize..run.end as usize)
                    else {
                        read_all = false;
                        continue;
                    };
                    // SAFETY: `CpuDescriptorSlotStorage` is `#[repr(C, align(32))]` wrapping
                    // `[AtomicU64; 4]` with identical size and alignment.
                    let ptr = slice.as_ptr().cast::<[AtomicU64; 4]>();
                    scan_slots(
                        &self.scan_pool,
                        ptr,
                        run.start,
                        run.end - run.start,
                        last_synced,
                        is_owned,
                        &mut scratch.found,
                    );
                }
                (!last_synced.is_empty(), read_all)
            }
            HeapCpuBacking::Placed(backing) => {
                let Some(range_off) =
                    (start_slot as usize).checked_mul(DESCRIPTOR_HANDLE_INCREMENT)
                else {
                    return false;
                };
                let Some(range_len) =
                    ((end_slot - start_slot) as usize).checked_mul(DESCRIPTOR_HANDLE_INCREMENT)
                else {
                    return false;
                };
                let Some(range_end_off) = range_off.checked_add(range_len) else {
                    return false;
                };
                if range_end_off > backing.byte_len {
                    return false;
                }
                let Some(range_start) = backing.address.checked_add(range_off) else {
                    return false;
                };
                let Some(range_end) = range_start.checked_add(range_len) else {
                    return false;
                };
                if range_start == 0
                    || !range_start.is_multiple_of(align_of::<AtomicU64>())
                    || !backing.address.is_multiple_of(DESCRIPTOR_HANDLE_INCREMENT)
                {
                    return false;
                }
                let readable_runs =
                    self.readable_placed_runs(backing.address, range_start, range_end, start_slot);
                let mut slots_read = 0u64;
                let last_synced = entry.last_synced.as_slice();
                for &(sub_addr, sub_slot, sub_count, _) in readable_runs.as_slice() {
                    let sub_end = sub_slot + sub_count;
                    let from = runs.partition_point(|run| run.end <= sub_slot);
                    for run in runs[from..].iter().take_while(|run| run.start < sub_end) {
                        let first = run.start.max(sub_slot);
                        let read = run.end.min(sub_end) - first;
                        let skipped = (first - sub_slot) as usize * DESCRIPTOR_HANDLE_INCREMENT;
                        scan_slots(
                            &self.scan_pool,
                            (sub_addr + skipped) as *const [AtomicU64; 4],
                            first,
                            read,
                            last_synced,
                            false,
                            &mut scratch.found,
                        );
                        slots_read += u64::from(read);
                    }
                }
                drop(readable_runs);
                (!last_synced.is_empty(), slots_read == count)
            }
        };
        if let (Some(out), Some(began)) = (scan_elapsed, scan_began) {
            *out = began.elapsed();
        }
        let changed = &scratch.found.changed;
        let cleared = &mut scratch.found.cleared;
        if let Some(found) = differing_slots {
            found.extend(changed.iter().map(|c| c.slot));
            found.extend(cleared.iter().map(|c| c.slot));
        }
        // Table, copy and clear syncs read small ranges again and again; what changes is said by
        // the syncs of whole heaps.
        if !(changed.is_empty() && cleared.is_empty())
            && matches!(source, "heap_scan" | "dirty_page")
            && let HeapCpuBacking::Placed(backing) = &entry.cpu_backing
            && (self.tracks_writes() || crate::frame_cost::enabled())
        {
            let (pages, first_in_frame) = super::tracked::changed_pages_pair(
                entry,
                backing.address,
                changed.iter().map(|c| c.slot),
                cleared.iter().map(|c| c.slot),
                crate::frame_cost::current_frame(),
            );
            self.note_changed_pages(pages);
            crate::frame_cost::add_descriptor_changed_pages(pages, first_in_frame);
        }
        if changed.is_empty() && cleared.is_empty() {
            return read_all;
        }
        let differing = (changed.len() + cleared.len()) as u64;
        let timing = crate::frame_cost::enabled();
        let clock = || timing.then(Instant::now);
        let spent = |start: Option<Instant>| start.map_or(Duration::ZERO, |at| at.elapsed());
        let mut cost = crate::frame_cost::DescriptorMirrorCost::default();
        let mut undisturbed = true;
        let mirrored_count;
        let cleared_count;
        {
            let locking = clock();
            let _scrub_guard = self.lock_scrub_read();
            cost.lock = spent(locking);
            let resolving = clock();
            let resolved = &mut scratch.resolved;
            resolved.clear();
            if !changed.is_empty() {
                // Preserve strict lock order: `retired_texture_views` -> `dead_buffer_ranges` ->
                // `tokens`. Skip acquiring all three locks on clear-only syncs.
                let retired = self
                    .has_retired_texture_views
                    .load(Ordering::Acquire)
                    .then(|| {
                        self.retired_texture_views
                            .read()
                            .unwrap_or_else(|p| p.into_inner())
                    });
                let dead_bufs = self
                    .has_dead_buffer_ranges
                    .load(Ordering::Acquire)
                    .then(|| {
                        self.dead_buffer_ranges
                            .read()
                            .unwrap_or_else(|p| p.into_inner())
                    });
                let table = self.tokens.read().unwrap_or_else(|p| p.into_inner());
                let retired_set = retired.as_deref().filter(|r| !r.is_empty());
                let dead_ctx = dead_bufs
                    .as_deref()
                    .filter(|d| !d.is_empty())
                    .and_then(|d| d.bounding_span().map(|(min, max)| (d, min, max)));
                let heap_type = entry.desc.ty;
                let is_cbv_srv_uav = heap_type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
                let table_gen = table.generation;
                let records = table.records.as_slice();
                let mut view_formats = None;
                let mut saw_buffer_desc = false;
                let mut last_tex_view: Option<(TextureViewId, bool)> = None;
                let mut last_dead_interval: Option<(u64, u64, bool)> = None;
                // Store only `(key, out_idx)` (`CACHE_CLEARED` for cleared outcomes) so cache
                // misses never copy ~140-byte `DescriptorTokenRecord` payloads on the stack.
                let mut last_table: Option<(u32, u32, usize)> = None;
                let mut last_view: Option<([u64; 4], usize)> = None;
                resolved.reserve(changed.len());
                for (idx, c) in changed.iter().enumerate() {
                    #[cfg(all(target_arch = "x86_64", not(miri)))]
                    {
                        const PREFETCH_AHEAD: usize = 8;
                        if let Some(next) = changed.get(idx + PREFETCH_AHEAD)
                            && next.view.is_none()
                            && next.token_id > 0
                        {
                            table.prefetch_record(next.token_id, next.generation);
                        }
                    }
                    let _ = idx;
                    if let Some(words) = c.view {
                        if let Some((ref prev_words, cached_idx)) = last_view
                            && prev_words[1] == words[1]
                            && *prev_words == words
                        {
                            if cached_idx == CACHE_CLEARED {
                                cleared.push(ClearedTokenCandidate {
                                    slot: c.slot,
                                    prev_w1: c.prev_w1,
                                    judged_w1: c.packed_w1,
                                });
                            } else {
                                let prev = resolved[cached_idx];
                                resolved.push(ResolvedMirrorEntry {
                                    slot: c.slot,
                                    prev_w1: c.prev_w1,
                                    packed_w1: c.packed_w1,
                                    desc: prev.desc,
                                    uav_subresource: prev.uav_subresource,
                                    buffer_view_meta: prev.buffer_view_meta,
                                });
                            }
                            continue;
                        }
                        if let Some((view, buffer_view_meta)) = self.decode_view_token_with_formats(
                            words,
                            is_cbv_srv_uav,
                            &mut view_formats,
                            &mut saw_buffer_desc,
                        ) && !(view.address != 0
                            && view.size != 0
                            && is_dead_buffer_cached(
                                dead_ctx,
                                &mut last_dead_interval,
                                view.address,
                            ))
                        {
                            let out_idx = resolved.len();
                            resolved.push(ResolvedMirrorEntry {
                                slot: c.slot,
                                prev_w1: c.prev_w1,
                                packed_w1: c.packed_w1,
                                desc: Descriptor::Buffer(view),
                                uav_subresource: None,
                                buffer_view_meta,
                            });
                            last_view = Some((words, out_idx));
                        } else {
                            cleared.push(ClearedTokenCandidate {
                                slot: c.slot,
                                prev_w1: c.prev_w1,
                                judged_w1: c.packed_w1,
                            });
                            last_view = Some((words, CACHE_CLEARED));
                        }
                        continue;
                    }
                    if let Some((lt_id, lt_gen, cached_idx)) = last_table
                        && lt_id == c.token_id
                        && lt_gen == c.generation
                    {
                        if cached_idx == CACHE_CLEARED {
                            cleared.push(ClearedTokenCandidate {
                                slot: c.slot,
                                prev_w1: c.prev_w1,
                                judged_w1: c.packed_w1,
                            });
                        } else {
                            let prev = resolved[cached_idx];
                            resolved.push(ResolvedMirrorEntry {
                                slot: c.slot,
                                prev_w1: c.prev_w1,
                                packed_w1: c.packed_w1,
                                desc: prev.desc,
                                uav_subresource: prev.uav_subresource,
                                buffer_view_meta: prev.buffer_view_meta,
                            });
                        }
                        continue;
                    }
                    if c.generation == table_gen && c.token_id != 0 {
                        match records.get((c.token_id - 1) as usize) {
                            Some(Some(rec))
                                if rec.generation == c.generation && rec.heap_type == heap_type =>
                            {
                                let is_retired_tex = descriptor_texture_view_id(rec.desc)
                                    .is_some_and(|v| {
                                        is_retired_texture_cached(
                                            retired_set,
                                            &mut last_tex_view,
                                            v,
                                        )
                                    });
                                let is_dead_buf = !is_retired_tex
                                    && descriptor_buffer_bda(rec.desc).is_some_and(|bda| {
                                        is_dead_buffer_cached(
                                            dead_ctx,
                                            &mut last_dead_interval,
                                            bda,
                                        )
                                    });
                                if is_retired_tex || is_dead_buf {
                                    cleared.push(ClearedTokenCandidate {
                                        slot: c.slot,
                                        prev_w1: c.prev_w1,
                                        judged_w1: c.packed_w1,
                                    });
                                    last_table = Some((c.token_id, c.generation, CACHE_CLEARED));
                                } else {
                                    let out_idx = resolved.len();
                                    resolved.push(ResolvedMirrorEntry {
                                        slot: c.slot,
                                        prev_w1: c.prev_w1,
                                        packed_w1: c.packed_w1,
                                        desc: rec.desc,
                                        uav_subresource: rec.uav_subresource,
                                        buffer_view_meta: rec.buffer_view_meta,
                                    });
                                    last_table = Some((c.token_id, c.generation, out_idx));
                                }
                            }
                            Some(None) => {
                                self.note_idle_token_reuse(c.token_id);
                                cleared.push(ClearedTokenCandidate {
                                    slot: c.slot,
                                    prev_w1: c.prev_w1,
                                    judged_w1: c.packed_w1,
                                });
                                last_table = Some((c.token_id, c.generation, CACHE_CLEARED));
                            }
                            _ => {
                                cleared.push(ClearedTokenCandidate {
                                    slot: c.slot,
                                    prev_w1: c.prev_w1,
                                    judged_w1: c.packed_w1,
                                });
                                last_table = Some((c.token_id, c.generation, CACHE_CLEARED));
                            }
                        }
                    } else {
                        cleared.push(ClearedTokenCandidate {
                            slot: c.slot,
                            prev_w1: c.prev_w1,
                            judged_w1: c.packed_w1,
                        });
                        last_table = Some((c.token_id, c.generation, CACHE_CLEARED));
                    }
                }
                drop(view_formats);
                drop(table);
                drop(dead_bufs);
                drop(retired);
                if saw_buffer_desc {
                    self.note_buffer_descriptor_present();
                }
            }
            cost.resolve = spent(resolving);
            if !uses_last_synced {
                let slots = entry.slots.read().unwrap_or_else(|p| p.into_inner());
                let uavs = entry.has_uav_subresources().then(|| {
                    entry
                        .uav_subresources
                        .read()
                        .unwrap_or_else(|p| p.into_inner())
                });
                let buffers = entry.has_buffer_view_meta().then(|| {
                    entry
                        .buffer_view_meta
                        .read()
                        .unwrap_or_else(|p| p.into_inner())
                });
                super::commit::retain_untracked_changes(
                    &slots,
                    uavs.as_deref(),
                    buffers.as_deref(),
                    null_desc,
                    resolved,
                    cleared,
                );
            }
            if resolved.is_empty() && cleared.is_empty() {
                crate::frame_cost::add_descriptor_slot_results(0, 0, differing);
                crate::frame_cost::add_descriptor_mirror_cost(&cost);
                return read_all;
            }
            let target = Target {
                host,
                host_heap,
                entry,
                null: null_desc,
                uses_last_synced,
                timing,
            };
            let committed = target.commit_all(resolved, cleared, &mut cost);
            mirrored_count = committed.mirrored;
            cleared_count = committed.cleared;
            undisturbed &= committed.undisturbed;
        }
        crate::frame_cost::add_descriptor_mirror_cost(&cost);
        crate::frame_cost::add_descriptor_slot_results(
            mirrored_count,
            cleared_count,
            differing.saturating_sub(mirrored_count + cleared_count),
        );
        if mirrored_count > 0 || cleared_count > 0 {
            trace_xbox_desc_mirror(
                self.find_heap_id(entry),
                entry.trace_kind(),
                mirrored_count,
                cleared_count,
                source,
            );
        }
        undisturbed && read_all
    }

    /// Count the first use of a token that idle eviction invalidated, while it is remembered.
    fn note_idle_token_reuse(&self, token_id: u32) {
        let forgotten = self
            .idle_retired
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&token_id);
        if !forgotten {
            return;
        }
        let reuses = self.idle_token_reuses.fetch_add(1, Ordering::Relaxed) + 1;
        if reuses.is_power_of_two() {
            eprintln!(
                "[nyxia-d3d12] Descriptor of an idle-evicted texture used again, now null \
                 (distinct={reuses})"
            );
        }
    }

    /// Bring the host heap of a write-watched heap up to date: what the guest wrote since the
    /// last poll, and what an earlier sync could not get there. `false` when a range is still
    /// not there, so that the caller does not count the heap as covered.
    fn sync_watched_heap(
        &self,
        host: &dyn HostGpu,
        entry: &HeapEntry,
        backing: &super::storage::OwnedHeapBacking,
    ) -> bool {
        let Some(heap) = entry.host_heap.as_ref() else {
            return false;
        };
        // A second submission waits here, not counting the heap as covered,
        // until the slots this poll found are in the host heap. The owed ranges
        // are changed where they are, so that an unwind loses none.
        let mut owed = heap.lock_dirty_poll();
        let total = entry.desc.num_descriptors;
        let source = match backing.poll_dirty_slot_ranges(total) {
            Some(ranges) => {
                owed.extend(ranges);
                merge_slot_ranges(&mut owed);
                "dirty_page"
            }
            None => {
                owed.clear();
                owed.push((0, total));
                "heap_scan"
            }
        };
        owed.retain(|&(start, count)| !self.sync_heap_range(host, entry, start, count, source));
        owed.is_empty()
    }

    /// Maximum slot count handled by the inline `CopyDescriptors*` source-sync fast path.
    const COPY_SRC_FAST_PATH_MAX_SLOTS: u32 = 64;

    /// Resolve and commit a single changed or cleared slot read directly from `sync_copy_source_range`
    /// without re-pinning guest memory, re-scanning, or allocating `Vec`s.
    #[allow(clippy::too_many_arguments)]
    fn commit_single_slot_sync(
        &self,
        host: &dyn HostGpu,
        host_heap: DescriptorHeapId,
        entry: &HeapEntry,
        null_desc: Descriptor,
        changed: Option<ChangedTokenCandidate>,
        cleared: Option<ClearedTokenCandidate>,
        source: &'static str,
    ) -> bool {
        let timing = crate::frame_cost::enabled();
        let clock = || timing.then(Instant::now);
        let spent = |start: Option<Instant>| start.map_or(Duration::ZERO, |at| at.elapsed());
        let mut cost = crate::frame_cost::DescriptorMirrorCost::default();
        let (mirrored_count, cleared_count, undisturbed);
        {
            let locking = clock();
            let _scrub_guard = self.lock_scrub_read();
            cost.lock = spent(locking);
            let mut resolved_arr = [ResolvedMirrorEntry {
                slot: 0,
                prev_w1: 0,
                packed_w1: 0,
                desc: null_desc,
                uav_subresource: None,
                buffer_view_meta: None,
            }];
            let mut cleared_arr = [ClearedTokenCandidate {
                slot: 0,
                prev_w1: 0,
                judged_w1: 0,
            }];
            let mut resolved_len = 0usize;
            let mut cleared_len = 0usize;
            if let Some(item) = cleared {
                cleared_arr[0] = item;
                cleared_len = 1;
            }
            if let Some(c) = changed {
                let resolving = clock();
                let mut saw_buffer_desc = false;
                let retired = self
                    .has_retired_texture_views
                    .load(Ordering::Acquire)
                    .then(|| {
                        self.retired_texture_views
                            .read()
                            .unwrap_or_else(|p| p.into_inner())
                    });
                let dead_bufs = self
                    .has_dead_buffer_ranges
                    .load(Ordering::Acquire)
                    .then(|| {
                        self.dead_buffer_ranges
                            .read()
                            .unwrap_or_else(|p| p.into_inner())
                    });
                let table = self.tokens.read().unwrap_or_else(|p| p.into_inner());
                let payload = if let Some(words) = c.view {
                    let mut view_formats = None;
                    let is_cbv_srv_uav = entry.desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
                    let decoded = self.decode_view_token_with_formats(
                        words,
                        is_cbv_srv_uav,
                        &mut view_formats,
                        &mut saw_buffer_desc,
                    );
                    drop(view_formats);
                    decoded
                        .filter(|(view, _)| {
                            !(view.address != 0
                                && view.size != 0
                                && dead_bufs
                                    .as_deref()
                                    .is_some_and(|dead| dead.contains_address(view.address)))
                        })
                        .map(|(view, buffer_view_meta)| ResolvedPayload {
                            desc: Descriptor::Buffer(view),
                            uav_subresource: None,
                            buffer_view_meta,
                        })
                } else if c.generation == table.generation && c.token_id != 0 {
                    match table.records.get((c.token_id - 1) as usize) {
                        Some(Some(rec))
                            if rec.generation == c.generation && rec.heap_type == entry.desc.ty =>
                        {
                            let is_retired_tex = retired
                                .as_deref()
                                .zip(descriptor_texture_view_id(rec.desc))
                                .is_some_and(|(r, v)| r.contains(&v));
                            let is_dead_buf = !is_retired_tex
                                && dead_bufs
                                    .as_deref()
                                    .zip(descriptor_buffer_bda(rec.desc))
                                    .is_some_and(|(dead, bda)| dead.contains_address(bda));
                            if is_retired_tex || is_dead_buf {
                                None
                            } else {
                                Some(ResolvedPayload {
                                    desc: rec.desc,
                                    uav_subresource: rec.uav_subresource,
                                    buffer_view_meta: rec.buffer_view_meta,
                                })
                            }
                        }
                        Some(None) => {
                            self.note_idle_token_reuse(c.token_id);
                            None
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                drop(table);
                drop(dead_bufs);
                drop(retired);
                if saw_buffer_desc {
                    self.note_buffer_descriptor_present();
                }
                if let Some(p) = payload {
                    resolved_arr[0] = ResolvedMirrorEntry {
                        slot: c.slot,
                        prev_w1: c.prev_w1,
                        packed_w1: c.packed_w1,
                        desc: p.desc,
                        uav_subresource: p.uav_subresource,
                        buffer_view_meta: p.buffer_view_meta,
                    };
                    resolved_len = 1;
                } else {
                    cleared_arr[0] = ClearedTokenCandidate {
                        slot: c.slot,
                        prev_w1: c.prev_w1,
                        judged_w1: c.packed_w1,
                    };
                    cleared_len = 1;
                }
                cost.resolve = spent(resolving);
            }
            let target = Target {
                host,
                host_heap,
                entry,
                null: null_desc,
                uses_last_synced: true,
                timing,
            };
            let committed = target.commit_slices(
                &mut resolved_arr[..resolved_len],
                &mut cleared_arr[..cleared_len],
                &mut cost,
            );
            mirrored_count = committed.mirrored;
            cleared_count = committed.cleared;
            undisturbed = committed.undisturbed;
        }
        crate::frame_cost::add_descriptor_mirror_cost(&cost);
        crate::frame_cost::add_descriptor_slot_results(
            mirrored_count,
            cleared_count,
            1u64.saturating_sub(mirrored_count + cleared_count),
        );
        if mirrored_count > 0 || cleared_count > 0 {
            trace_xbox_desc_mirror(
                self.find_heap_id(entry),
                entry.trace_kind(),
                mirrored_count,
                cleared_count,
                source,
            );
        }
        undisturbed
    }

    /// Synchronize a single `CopyDescriptorsSimple` source slot and return
    /// `(undisturbed, unchanged_token_words)`.
    ///
    /// When the slot is unchanged (or clean under `On`-mode write tracking), skips
    /// `frame_cost::off_submit_sync()` completely and returns any token words captured coherently
    /// during the check so the caller can propagate them after validating against the slot mirror.
    pub(crate) fn sync_copy_source_single(
        &self,
        host: &dyn HostGpu,
        entry: &HeapEntry,
        slot: u32,
    ) -> (bool, Option<[u64; 4]>) {
        self.sync_copy_source_single_inner(host, entry, slot, true)
    }

    fn sync_copy_source_single_inner(
        &self,
        host: &dyn HostGpu,
        entry: &HeapEntry,
        slot: u32,
        time_changes: bool,
    ) -> (bool, Option<[u64; 4]>) {
        if let Some(host_heap) = entry.host_heap_id()
            && let Some(null_desc) = null_descriptor_for_heap(entry.desc.ty)
            && let Some(end_slot) = slot.checked_add(1)
            && end_slot <= entry.desc.num_descriptors
        {
            let last_synced = entry.last_synced.as_slice();
            match &entry.cpu_backing {
                HeapCpuBacking::Owned(storage) => {
                    if !last_synced.is_empty()
                        && let Some(prev_word) = last_synced.get(slot as usize)
                        && let Some(slot_cell) = storage.get(slot as usize)
                    {
                        let prev = super::synced_words::load(prev_word);
                        // SAFETY: `CpuDescriptorSlotStorage` is `#[repr(C, align(32))]`
                        // wrapping `[AtomicU64; 4]` with identical size and alignment.
                        let cell = unsafe {
                            &*(slot_cell as *const super::storage::CpuDescriptorSlotStorage)
                                .cast::<[AtomicU64; 4]>()
                        };
                        let w0 = cell[0].load(Ordering::Acquire);
                        let w1 = cell[1].load(Ordering::Relaxed);
                        let is_tok = is_token_word(w0);
                        let mask = 0u64.wrapping_sub(u64::from(is_tok));
                        if ((w1 & mask) ^ prev) == 0 {
                            let words = (is_tok && w1 != 0).then(|| {
                                let w2 = cell[2].load(Ordering::Relaxed);
                                let w3 = cell[3].load(Ordering::Relaxed);
                                [w0, w1, w2, w3]
                            });
                            return (true, words);
                        }
                        let _apart = time_changes.then(crate::frame_cost::off_submit_sync);
                        let (changed, cleared) = if !is_tok {
                            (
                                None,
                                Some(ClearedTokenCandidate {
                                    slot,
                                    prev_w1: prev,
                                    judged_w1: 0,
                                }),
                            )
                        } else {
                            let w2 = cell[2].load(Ordering::Relaxed);
                            let w3 = cell[3].load(Ordering::Relaxed);
                            classify_token_words(slot, prev, [w0, w1, w2, w3])
                        };
                        return (
                            self.commit_single_slot_sync(
                                host, host_heap, entry, null_desc, changed, cleared, "copy_src",
                            ),
                            None,
                        );
                    }
                }
                HeapCpuBacking::Placed(backing) => {
                    if self.is_range_clean_tracked(entry, slot, 1) {
                        return (true, None);
                    }
                    if !last_synced.is_empty()
                        && let Some(prev_word) = last_synced.get(slot as usize)
                        && let Some(off) = (slot as usize).checked_mul(DESCRIPTOR_HANDLE_INCREMENT)
                        && let Some(end_off) = off.checked_add(DESCRIPTOR_HANDLE_INCREMENT)
                        && end_off <= backing.byte_len
                        && let Some(slot_addr) = backing.address.checked_add(off)
                        && slot_addr != 0
                        && slot_addr.is_multiple_of(align_of::<AtomicU64>())
                        && backing.address.is_multiple_of(DESCRIPTOR_HANDLE_INCREMENT)
                    {
                        let (check_pin, readable) = {
                            let pinner_guard =
                                self.memory_pinner.read().unwrap_or_else(|p| p.into_inner());
                            if let Some(pinner) = pinner_guard.as_ref() {
                                let pin =
                                    pinner.pin_readable(slot_addr, DESCRIPTOR_HANDLE_INCREMENT);
                                let ok = pin.is_some();
                                (pin, ok)
                            } else {
                                drop(pinner_guard);
                                let query_guard = self
                                    .placed_range_query
                                    .read()
                                    .unwrap_or_else(|p| p.into_inner());
                                let ok = query_guard.as_ref().is_some_and(|q| {
                                    q(slot_addr).is_some_and(|info| {
                                        info.committed
                                            && is_readable_page_protection(info.protection)
                                            && info.region_base <= slot_addr
                                            && info.region_base.saturating_add(info.region_size)
                                                >= slot_addr
                                                    .saturating_add(DESCRIPTOR_HANDLE_INCREMENT)
                                    })
                                });
                                (None, ok)
                            }
                        };
                        if readable {
                            // SAFETY: `slot_addr` is non-null, 8-byte aligned, inside `backing`,
                            // and verified committed/readable (pinned when a pinner is present).
                            let cell = unsafe { &*(slot_addr as *const [AtomicU64; 4]) };
                            let prev = super::synced_words::load(prev_word);
                            let w0 = cell[0].load(Ordering::Acquire);
                            let w1 = cell[1].load(Ordering::Relaxed);
                            let is_tok = is_token_word(w0);
                            let mask = 0u64.wrapping_sub(u64::from(is_tok));
                            if ((w1 & mask) ^ prev) == 0 {
                                let words = (is_tok && w1 != 0).then(|| {
                                    let w2 = cell[2].load(Ordering::Relaxed);
                                    let w3 = cell[3].load(Ordering::Relaxed);
                                    [w0, w1, w2, w3]
                                });
                                drop(check_pin);
                                return (true, words);
                            }
                            let (changed, cleared) = if !is_tok {
                                drop(check_pin);
                                (
                                    None,
                                    Some(ClearedTokenCandidate {
                                        slot,
                                        prev_w1: prev,
                                        judged_w1: 0,
                                    }),
                                )
                            } else {
                                let w2 = cell[2].load(Ordering::Relaxed);
                                let w3 = cell[3].load(Ordering::Relaxed);
                                drop(check_pin);
                                classify_token_words(slot, prev, [w0, w1, w2, w3])
                            };
                            let _apart = time_changes.then(crate::frame_cost::off_submit_sync);
                            return (
                                self.commit_single_slot_sync(
                                    host, host_heap, entry, null_desc, changed, cleared, "copy_src",
                                ),
                                None,
                            );
                        } else {
                            return (false, None);
                        }
                    }
                }
            }
        }
        let _apart = time_changes.then(crate::frame_cost::off_submit_sync);
        (self.sync_heap_range(host, entry, slot, 1, "copy_src"), None)
    }

    /// Mirror raw-copied Xbox descriptor tokens for a `CopyDescriptors*` source range, avoiding
    /// unnecessary allocations and kernel pins when slots are unchanged or write-tracked clean.
    pub(crate) fn sync_copy_source_range(
        &self,
        host: &dyn HostGpu,
        entry: &HeapEntry,
        start_slot: u32,
        count: u32,
    ) -> bool {
        if count == 0 {
            return true;
        }
        if count == 1 {
            return self
                .sync_copy_source_single_inner(host, entry, start_slot, false)
                .0;
        }
        if count <= Self::COPY_SRC_FAST_PATH_MAX_SLOTS
            && entry.host_heap_id().is_some()
            && null_descriptor_for_heap(entry.desc.ty).is_some()
            && let Some(end_slot) = start_slot.checked_add(count)
            && end_slot <= entry.desc.num_descriptors
        {
            let last_synced = entry.last_synced.as_slice();
            match &entry.cpu_backing {
                HeapCpuBacking::Owned(storage) => {
                    if !last_synced.is_empty()
                        && let Some(words_slice) =
                            last_synced.get(start_slot as usize..end_slot as usize)
                        && let Some(slot_slice) =
                            storage.get_range(start_slot as usize..end_slot as usize)
                    {
                        let mut diff = 0u64;
                        for (cell, prev) in slot_slice.iter().zip(words_slice) {
                            // SAFETY: `CpuDescriptorSlotStorage` is `#[repr(C, align(32))]`
                            // wrapping `[AtomicU64; 4]` with identical size and alignment.
                            let words = unsafe {
                                &*(cell as *const super::storage::CpuDescriptorSlotStorage)
                                    .cast::<[AtomicU64; 4]>()
                            };
                            diff |= super::scan::slot_diff(words, prev);
                        }
                        if diff == 0 {
                            return true;
                        }
                    }
                }
                HeapCpuBacking::Placed(_) => {
                    if self.is_range_clean_tracked(entry, start_slot, count) {
                        return true;
                    }
                }
            }
        }
        self.sync_heap_range(host, entry, start_slot, count, "copy_src")
    }

    /// Scan all live shader-visible `CBV_SRV_UAV` and `SAMPLER` heaps for raw-copied Xbox CPU
    /// descriptor tokens and mirror changed/cleared slots into `host`.
    ///
    /// For write-watched `Owned` heaps, polls OS dirty pages (reset-before-read) and scans only
    /// modified slot ranges (falling back to a full scan on overflow). `Placed` and unwatched
    /// heaps always perform a full scan.
    ///
    /// Returns the `HeapEntry` pointers this call brought up to date, so callers can skip the
    /// bound-table sync of those heaps: every watched heap with no range still owed to the host,
    /// and every other heap whose full scan ran undisturbed. A descriptor written before the
    /// submission is seen by that scan.
    ///
    /// Snapshots heap entries and drops the `heaps` lock before scanning or invoking `host`.
    #[cfg(test)]
    pub(crate) fn sync_all_shader_visible_heaps(&self, host: &dyn HostGpu) -> HashSet<usize> {
        self.sync_shader_visible_heaps_filtered(host, None)
    }

    /// Scan live shader-visible `CBV_SRV_UAV` and `SAMPLER` heaps, filtering to `only_ids` when
    /// `Some`.
    pub(crate) fn sync_shader_visible_heaps_filtered(
        &self,
        host: &dyn HostGpu,
        only_ids: Option<&HashSet<DescriptorHeapId>>,
    ) -> HashSet<usize> {
        let snapshot: Vec<Arc<HeapEntry>> = {
            let heaps = self.heaps.read().unwrap_or_else(|p| p.into_inner());
            heaps
                .values()
                .filter(|entry| {
                    let shader_visible =
                        entry.desc.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE != 0;
                    let shader_type = entry.desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
                        || entry.desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
                    shader_visible
                        && shader_type
                        && entry.host_heap.is_some()
                        && only_ids.is_none_or(|ids| {
                            entry.host_heap_id().is_some_and(|id| ids.contains(&id))
                        })
                })
                .cloned()
                .collect()
        };
        let mut covered = HashSet::new();
        for entry in snapshot {
            if let Some(visit) = self.sync_written(host, &entry, true) {
                if visit.covered {
                    covered.insert(Arc::as_ptr(&entry) as usize);
                }
            } else if let HeapCpuBacking::Owned(ref backing) = entry.cpu_backing
                && backing.is_watched()
            {
                if self.sync_watched_heap(host, &entry, backing) {
                    covered.insert(Arc::as_ptr(&entry) as usize);
                }
            } else if self.sync_heap_range(host, &entry, 0, entry.desc.num_descriptors, "heap_scan")
            {
                covered.insert(Arc::as_ptr(&entry) as usize);
            }
        }
        covered
    }

    #[cfg(test)]
    pub(crate) fn is_token_live(
        &self,
        token_id: u32,
        generation: u32,
        expected_heap_type: u32,
    ) -> bool {
        self.tokens
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .resolve(token_id, generation, expected_heap_type)
            .is_some()
    }

    /// Snapshot all live and detached `CBV_SRV_UAV` heaps while pruning expired weak references.
    ///
    /// Caller holds `scrub_gate` write lock; preserves lock order `heaps` (read+drop) ->
    /// `all_cbv_srv_uav_heaps` (lock+drop).
    fn snapshot_cbv_srv_uav_heaps(&self) -> Vec<Arc<HeapEntry>> {
        let mut seen_ptrs = HashSet::new();
        let mut snapshot: Vec<Arc<HeapEntry>> = {
            let heaps = self.heaps.read().unwrap_or_else(|p| p.into_inner());
            heaps
                .values()
                .filter(|entry| entry.desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                .map(|entry| {
                    seen_ptrs.insert(Arc::as_ptr(entry) as usize);
                    Arc::clone(entry)
                })
                .collect()
        };
        let mut all_heaps = self
            .all_cbv_srv_uav_heaps
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        all_heaps.retain(|weak| {
            let Some(entry) = weak.upgrade() else {
                return false;
            };
            if seen_ptrs.insert(Arc::as_ptr(&entry) as usize) {
                snapshot.push(entry);
            }
            true
        });
        snapshot
    }

    /// Retarget every live non-storage texture SRV token and `CBV_SRV_UAV` heap slot referencing
    /// `old_view` in place to `new_view` while leaving guest-visible 32-byte token bytes and
    /// `last_synced` words unchanged so future `sync_heap_range` calls resolve copied tokens to
    /// `new_view`.
    ///
    /// Strictly skips `Descriptor::StorageTexture` (UAV/storage) views and refuses to rebind onto
    /// a `new_view` already marked retired. Returns the number of live heap slots updated.
    ///
    /// Preserves strict lock ordering (`scrub_gate` write -> `heaps` snapshot+drop ->
    /// `all_cbv_srv_uav_heaps` upgrade+prune+drop -> `retired_texture_views` -> `tokens` write+drop
    /// -> per-heap `slots` write -> `texture_view_slots`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn rebind_texture_view(
        &self,
        host: &dyn HostGpu,
        old_view: TextureViewId,
        new_view: TextureViewId,
    ) -> usize {
        match self.rebind_texture_view_inner(host, old_view, new_view, false) {
            RebindOutcome::Refused => 0,
            RebindOutcome::ReboundAndRetired(n) | RebindOutcome::PartialUnscrubbed(n) => n,
        }
    }

    /// Atomically retarget every live non-storage texture SRV token and `CBV_SRV_UAV` heap slot
    /// from `old_view` to `new_view` and mark `old_view` retired under the same `scrub_gate`
    /// write hold so no concurrent `CopyDescriptors`, `sync_heap_range`, or late write can
    /// resurrect `old_view` before timeline-gated destruction.
    ///
    /// Precondition: `old_view` is an exclusively-SRV view being replaced for deferred
    /// destruction (never shared with a `StorageTexture` descriptor).
    ///
    /// If any host slot fails the `new_view` write, it is fail-closed scrubbed to the null
    /// descriptor (with `last_synced` poisoned so the next sync re-resolves the unchanged token
    /// to `new_view`). If even the null scrub fails, `old_view` is NOT marked retired and
    /// [`RebindOutcome::PartialUnscrubbed`] is returned so callers never destroy a view that is
    /// still live in a host heap slot.
    pub(crate) fn rebind_texture_view_and_retire(
        &self,
        host: &dyn HostGpu,
        old_view: TextureViewId,
        new_view: TextureViewId,
    ) -> RebindOutcome {
        self.rebind_texture_view_inner(host, old_view, new_view, true)
    }

    fn rebind_texture_view_inner(
        &self,
        host: &dyn HostGpu,
        old_view: TextureViewId,
        new_view: TextureViewId,
        retire_old: bool,
    ) -> RebindOutcome {
        if old_view == new_view {
            return RebindOutcome::Refused;
        }
        let _scrub_guard = self.scrub_gate.write().unwrap_or_else(|p| p.into_inner());
        let snapshot = self.snapshot_cbv_srv_uav_heaps();
        if self.has_retired_texture_views.load(Ordering::Acquire) {
            let retired = self
                .retired_texture_views
                .read()
                .unwrap_or_else(|p| p.into_inner());
            if retired.contains(&new_view) {
                return RebindOutcome::Refused;
            }
        }
        {
            let mut table = self.lock_tokens_write();
            table.rebind_texture_view(old_view, new_view);
        }
        let new_desc = Descriptor::Texture(new_view);
        let null_desc = null_descriptor_for_heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        let mut rebound_total = 0usize;
        let mut has_unscrubbed_old = false;
        for entry in snapshot {
            let _ordered = entry.order.all();
            let mut slots = entry.slots.write().unwrap_or_else(|p| p.into_inner());
            let mut matching: Vec<u32> = {
                let index = entry
                    .texture_view_slots
                    .read()
                    .unwrap_or_else(|p| p.into_inner());
                let Some(slot_set) = index.get(&old_view) else {
                    continue;
                };
                slot_set.iter().collect()
            };
            // Strictly match non-storage texture SRVs; leave UAV/storage views untouched.
            matching.retain(|&s| {
                slots.get(s as usize).is_some_and(
                    |slot| matches!(*slot, CpuDescriptorSlot::Shader(Descriptor::Texture(v)) if v == old_view),
                )
            });
            if matching.is_empty() {
                continue;
            }
            matching.sort_unstable();
            matching.dedup();
            let host_heap = entry.host_heap_id();
            let (accepted, failed): (Vec<u32>, Vec<u32>) = if let Some(host_heap) = host_heap {
                let mut accepted = Vec::with_capacity(matching.len());
                let mut failed = Vec::new();
                let mut i = 0usize;
                while i < matching.len() {
                    let run_start = matching[i];
                    let mut run_len = 1u32;
                    while i + (run_len as usize) < matching.len()
                        && matching[i + (run_len as usize)] == run_start + run_len
                    {
                        run_len += 1;
                    }
                    let descs = vec![new_desc; run_len as usize];
                    if host.write_descriptors(host_heap, run_start, &descs).is_ok() {
                        host.descriptors_written(DescriptorRange::new(
                            host_heap, run_start, run_len,
                        ));
                        for offset in 0..run_len {
                            accepted.push(run_start + offset);
                        }
                    } else {
                        for offset in 0..run_len {
                            let s = run_start + offset;
                            if host.write_descriptors(host_heap, s, &[new_desc]).is_ok() {
                                host.descriptors_written(DescriptorRange::new(host_heap, s, 1));
                                accepted.push(s);
                            } else {
                                failed.push(s);
                            }
                        }
                    }
                    i += run_len as usize;
                }
                (accepted, failed)
            } else {
                (matching, Vec::new())
            };
            let mut scrubbed_null: Vec<u32> = Vec::new();
            if !failed.is_empty() {
                if let (Some(host_heap), Some(null_desc)) = (host_heap, null_desc) {
                    for s in failed {
                        if host.write_descriptors(host_heap, s, &[null_desc]).is_ok() {
                            host.descriptors_written(DescriptorRange::new(host_heap, s, 1));
                            scrubbed_null.push(s);
                        } else {
                            has_unscrubbed_old = true;
                        }
                    }
                } else {
                    has_unscrubbed_old = true;
                }
            }
            if accepted.is_empty() && scrubbed_null.is_empty() {
                continue;
            }
            for &s in &accepted {
                if let Some(target) = slots.get_mut(s as usize) {
                    *target = CpuDescriptorSlot::Shader(new_desc);
                    if host_heap.is_some() {
                        entry.mark_slot_written(s);
                    }
                }
            }
            if let Some(null_desc) = null_desc {
                for &s in &scrubbed_null {
                    if let Some(target) = slots.get_mut(s as usize) {
                        *target = CpuDescriptorSlot::Shader(null_desc);
                        if host_heap.is_some() {
                            entry.mark_slot_written(s);
                        }
                    }
                    // Force the next sync to re-resolve the unchanged guest token to `new_view`.
                    entry.tracking.note_stale(s..s.saturating_add(1));
                    entry.set_last_synced_word(s, RETIRED_LAST_SYNCED_SENTINEL);
                }
            }
            {
                let mut index = entry
                    .texture_view_slots
                    .write()
                    .unwrap_or_else(|p| p.into_inner());
                for &s in &accepted {
                    apply_texture_view_slot_change(&mut index, s, Some(old_view), Some(new_view));
                }
                for &s in &scrubbed_null {
                    apply_texture_view_slot_change(&mut index, s, Some(old_view), None);
                }
            }
            rebound_total += accepted.len();
        }
        if has_unscrubbed_old {
            return RebindOutcome::PartialUnscrubbed(rebound_total);
        }
        if retire_old {
            let mut retired = self
                .retired_texture_views
                .write()
                .unwrap_or_else(|p| p.into_inner());
            retired.insert(old_view);
            self.has_retired_texture_views
                .store(true, Ordering::Release);
        }
        RebindOutcome::ReboundAndRetired(rebound_total)
    }

    /// Mark every [`TextureViewId`] in `dead_views` retired, invalidate their Xbox CPU descriptor
    /// tokens, and poison affected `last_synced` entries without mutating live shader-visible host
    /// descriptor heaps (`#1087`, `#1089`).
    ///
    /// Preserves strict lock ordering (`scrub_gate` write -> `heaps` snapshot+drop ->
    /// `all_cbv_srv_uav_heaps` upgrade+prune+drop -> `retired_texture_views` write+drop ->
    /// `tokens` write+drop -> per-heap `slots` read -> `texture_view_slots` read -> `last_synced`)
    /// with zero `host.write_descriptors` calls. `slots` and `texture_view_slots` stay intact so
    /// [`Self::scrub_texture_views`] still scrubs every host slot at reap time.
    pub(crate) fn invalidate_texture_view_tokens(
        &self,
        dead_views: &HashSet<TextureViewId>,
    ) -> usize {
        if dead_views.is_empty() {
            return 0;
        }
        let _scrub_guard = self.scrub_gate.write().unwrap_or_else(|p| p.into_inner());
        let snapshot = self.snapshot_cbv_srv_uav_heaps();
        {
            let mut retired = self
                .retired_texture_views
                .write()
                .unwrap_or_else(|p| p.into_inner());
            retired.extend(dead_views.iter().copied());
            self.has_retired_texture_views
                .store(true, Ordering::Release);
        }
        let invalidated = {
            let mut table = self.lock_tokens_write();
            table.invalidate_texture_views(dead_views)
        };
        for entry in snapshot {
            let slots = entry.slots.read().unwrap_or_else(|p| p.into_inner());
            let mut matching: Vec<u32> = Vec::new();
            {
                let index = entry
                    .texture_view_slots
                    .read()
                    .unwrap_or_else(|p| p.into_inner());
                if index.is_empty() {
                    continue;
                }
                for view in dead_views {
                    if let Some(slot_set) = index.get(view) {
                        matching.extend(slot_set);
                    }
                }
            }
            if matching.is_empty() {
                continue;
            }
            matching.retain(|&s| {
                slots
                    .get(s as usize)
                    .and_then(|slot| slot_texture_view_id(*slot))
                    .is_some_and(|view| dead_views.contains(&view))
            });
            if matching.is_empty() {
                continue;
            }
            for s in matching {
                entry.tracking.note_stale(s..s.saturating_add(1));
                entry.set_last_synced_word(s, RETIRED_LAST_SYNCED_SENTINEL);
            }
        }
        invalidated
    }

    /// Scrub every live `CBV_SRV_UAV` descriptor slot (including heaps detached from `heaps`
    /// while still referenced by a command list's `BoundTable`) and Xbox descriptor token
    /// referencing any [`TextureViewId`] in `dead_views`, replacing host heap entries with the
    /// null resource descriptor before their parent texture is destroyed during reclamation.
    ///
    /// Uses each heap's sparse `texture_view_slots` reverse index and the token table's
    /// `view_to_tokens` reverse index for O(dead_views) work without scanning full heaps (`#1087`).
    ///
    /// Preserves strict lock ordering (`scrub_gate` write -> `heaps` snapshot+drop ->
    /// `all_cbv_srv_uav_heaps` upgrade+prune+drop -> `tokens` write+drop -> per-heap `slots` ->
    /// `texture_view_slots` / `uav_subresources` / `last_synced`). Owned CPU backing cells are
    /// zeroed under `slots` atomically; guest-owned `Placed` RAM is never mutated, while
    /// `last_synced` is cleared for both `Owned` and `Placed` heaps and token invalidation
    /// prevents [`Self::sync_heap_range`] from ever re-materializing a dead view.
    pub(crate) fn scrub_texture_views(
        &self,
        host: &dyn HostGpu,
        dead_views: &HashSet<TextureViewId>,
    ) -> usize {
        if dead_views.is_empty() {
            return 0;
        }
        let _scrub_guard = self.scrub_gate.write().unwrap_or_else(|p| p.into_inner());
        let snapshot = self.snapshot_cbv_srv_uav_heaps();
        {
            let mut table = self.lock_tokens_write();
            table.invalidate_texture_views(dead_views);
        }
        let Some(null_desc) = null_descriptor_for_heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        else {
            return 0;
        };
        let mut scrubbed_total = 0usize;
        for entry in snapshot {
            let _ordered = entry.order.all();
            let mut slots = entry.slots.write().unwrap_or_else(|p| p.into_inner());
            let mut matching: Vec<u32> = Vec::new();
            {
                let mut index = entry
                    .texture_view_slots
                    .write()
                    .unwrap_or_else(|p| p.into_inner());
                if index.is_empty() {
                    continue;
                }
                for view in dead_views {
                    if let Some(slot_set) = index.remove(view) {
                        matching.extend(slot_set);
                    }
                }
            }
            if matching.is_empty() {
                continue;
            }
            // Confirm each candidate slot still holds a dead view (guards against stale entries).
            matching.retain(|&s| {
                slots
                    .get(s as usize)
                    .and_then(|slot| slot_texture_view_id(*slot))
                    .is_some_and(|view| dead_views.contains(&view))
            });
            if matching.is_empty() {
                continue;
            }
            matching.sort_unstable();
            matching.dedup();
            let owned_storage = match &entry.cpu_backing {
                HeapCpuBacking::Owned(storage) => Some(storage),
                HeapCpuBacking::Placed(_) => None,
            };
            if let Some(host_heap) = entry.host_heap_id() {
                let mut i = 0usize;
                while i < matching.len() {
                    let run_start = matching[i];
                    let mut run_len = 1u32;
                    while i + (run_len as usize) < matching.len()
                        && matching[i + (run_len as usize)] == run_start + run_len
                    {
                        run_len += 1;
                    }
                    let nulls = vec![null_desc; run_len as usize];
                    if host.write_descriptors(host_heap, run_start, &nulls).is_ok() {
                        host.descriptors_written(DescriptorRange::new(
                            host_heap, run_start, run_len,
                        ));
                    } else {
                        for offset in 0..run_len {
                            let s = run_start + offset;
                            if host.write_descriptors(host_heap, s, &[null_desc]).is_ok() {
                                host.descriptors_written(DescriptorRange::new(host_heap, s, 1));
                            }
                        }
                    }
                    for offset in 0..run_len {
                        let s = run_start + offset;
                        if let Some(target) = slots.get_mut(s as usize) {
                            *target = CpuDescriptorSlot::Shader(null_desc);
                            entry.mark_slot_written(s);
                        }
                        entry.set_uav_subresource(s, None);
                        if let Some(storage) = owned_storage
                            && let Some(cell) = storage.get(s as usize)
                        {
                            cell.write_words([0; 4]);
                        }
                        entry.tracking.note_stale(s..s.saturating_add(1));
                        entry.set_last_synced_word(s, 0);
                        scrubbed_total += 1;
                    }
                    i += run_len as usize;
                }
            } else {
                for s in matching {
                    if let Some(target) = slots.get_mut(s as usize) {
                        *target = CpuDescriptorSlot::Empty;
                    }
                    entry.set_uav_subresource(s, None);
                    if let Some(storage) = owned_storage
                        && let Some(cell) = storage.get(s as usize)
                    {
                        cell.write_words([0; 4]);
                    }
                    entry.tracking.note_stale(s..s.saturating_add(1));
                    entry.set_last_synced_word(s, 0);
                    scrubbed_total += 1;
                }
            }
        }
        scrubbed_total
    }

    /// Phase 1 immediate invalidation on buffer drop/eviction: record `[base, base + size)` in
    /// `dead_buffer_ranges`, invalidate matching non-inline buffer-view tokens in the token table,
    /// and poison affected `last_synced` entries without mutating live shader-visible host
    /// descriptor heaps.
    ///
    /// Preserves strict lock ordering (`scrub_gate` write -> `heaps` snapshot+drop ->
    /// `all_cbv_srv_uav_heaps` upgrade+prune+drop -> `dead_buffer_ranges` write+drop ->
    /// `tokens` write+drop -> per-heap `slots` read -> `buffer_bda_slots` read -> `last_synced`)
    /// with zero `host.write_descriptors` calls. `slots` and `buffer_bda_slots` remain intact so
    /// [`Self::scrub_buffer_views`] scrubs every live host slot at reap time.
    pub(crate) fn invalidate_buffer_views(&self, ranges: &[(u64, u64)]) -> usize {
        let valid = normalize_valid_buffer_ranges(ranges);
        if valid.is_empty() {
            return 0;
        }
        let _scrub_guard = self.scrub_gate.write().unwrap_or_else(|p| p.into_inner());
        let snapshot = self.snapshot_cbv_srv_uav_heaps();
        {
            let mut dead = self
                .dead_buffer_ranges
                .write()
                .unwrap_or_else(|p| p.into_inner());
            let mut inserted = false;
            for &(base, end) in &valid {
                inserted |= dead.insert_range(base, end - base);
            }
            if inserted {
                self.has_dead_buffer_ranges.store(true, Ordering::Release);
            }
        }
        let invalidated = {
            let mut table = self.lock_tokens_write();
            table.invalidate_buffer_ranges(&valid)
        };
        for entry in snapshot {
            let slots = entry.slots.read().unwrap_or_else(|p| p.into_inner());
            let mut matching: Vec<u32> = Vec::new();
            {
                let index = entry
                    .buffer_bda_slots
                    .read()
                    .unwrap_or_else(|p| p.into_inner());
                if index.is_empty() {
                    continue;
                }
                for &(base, end) in &valid {
                    index.for_each_in_range(base, end, |slot| {
                        matching.push(slot);
                    });
                }
            }
            if matching.is_empty() {
                continue;
            }
            matching.retain(|&s| {
                slots
                    .get(s as usize)
                    .and_then(|slot| slot_buffer_bda(*slot))
                    .is_some_and(|bda| addr_in_any_range(bda, &valid))
            });
            if matching.is_empty() {
                continue;
            }
            matching.sort_unstable();
            matching.dedup();
            for s in matching {
                entry.tracking.note_stale(s..s.saturating_add(1));
                entry.set_last_synced_word(s, RETIRED_LAST_SYNCED_SENTINEL);
            }
        }
        invalidated
    }

    /// Phase 2 reap-time host descriptor scrubbing: replace every live `CBV_SRV_UAV` descriptor
    /// slot (including heaps detached from `heaps`) whose buffer view address lies inside any
    /// `(base, size)` interval in `ranges` with the null descriptor strictly before the caller
    /// destroys the underlying host buffer.
    ///
    /// Uses each heap's sparse region-bucketed `buffer_bda_slots` reverse index for
    /// O(log B + K) work without scanning full heaps. Owned CPU backing cells are zeroed under
    /// `slots`; guest-owned `Placed` RAM is never mutated, while `last_synced` is cleared so a
    /// subsequent sync sees `already_clear` (for dead tokens) or picks up new live descriptors
    /// written to that slot.
    pub(crate) fn scrub_buffer_views(&self, host: &dyn HostGpu, ranges: &[(u64, u64)]) -> usize {
        let valid = normalize_valid_buffer_ranges(ranges);
        if valid.is_empty() {
            return 0;
        }
        let _scrub_guard = self.scrub_gate.write().unwrap_or_else(|p| p.into_inner());
        let snapshot = self.snapshot_cbv_srv_uav_heaps();
        {
            let mut dead = self
                .dead_buffer_ranges
                .write()
                .unwrap_or_else(|p| p.into_inner());
            let mut inserted = false;
            for &(base, end) in &valid {
                inserted |= dead.insert_range(base, end - base);
            }
            if inserted {
                self.has_dead_buffer_ranges.store(true, Ordering::Release);
            }
        }
        {
            let mut table = self.lock_tokens_write();
            table.invalidate_buffer_ranges(&valid);
        }
        let Some(null_desc) = null_descriptor_for_heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        else {
            return 0;
        };
        let mut scrubbed_total = 0usize;
        for entry in snapshot {
            let _ordered = entry.order.all();
            let mut slots = entry.slots.write().unwrap_or_else(|p| p.into_inner());
            let mut matching: Vec<u32> = Vec::new();
            {
                let mut index = entry
                    .buffer_bda_slots
                    .write()
                    .unwrap_or_else(|p| p.into_inner());
                if index.is_empty() {
                    continue;
                }
                for &(base, end) in &valid {
                    index.remove_range(
                        base,
                        end,
                        |s| {
                            slots
                                .get(s as usize)
                                .and_then(|slot| slot_buffer_bda(*slot))
                                .is_some_and(|bda| base <= bda && bda < end)
                        },
                        &mut matching,
                    );
                }
            }
            if matching.is_empty() {
                continue;
            }
            matching.retain(|&s| {
                slots
                    .get(s as usize)
                    .and_then(|slot| slot_buffer_bda(*slot))
                    .is_some_and(|bda| addr_in_any_range(bda, &valid))
            });
            if matching.is_empty() {
                continue;
            }
            matching.sort_unstable();
            matching.dedup();
            let owned_storage = match &entry.cpu_backing {
                HeapCpuBacking::Owned(storage) => Some(storage),
                HeapCpuBacking::Placed(_) => None,
            };
            if let Some(host_heap) = entry.host_heap_id() {
                let mut i = 0usize;
                while i < matching.len() {
                    let run_start = matching[i];
                    let mut run_len = 1u32;
                    while i + (run_len as usize) < matching.len()
                        && matching[i + (run_len as usize)] == run_start + run_len
                    {
                        run_len += 1;
                    }
                    let nulls = vec![null_desc; run_len as usize];
                    if host.write_descriptors(host_heap, run_start, &nulls).is_ok() {
                        host.descriptors_written(DescriptorRange::new(
                            host_heap, run_start, run_len,
                        ));
                    } else {
                        for offset in 0..run_len {
                            let s = run_start + offset;
                            if host.write_descriptors(host_heap, s, &[null_desc]).is_ok() {
                                host.descriptors_written(DescriptorRange::new(host_heap, s, 1));
                            }
                        }
                    }
                    for offset in 0..run_len {
                        let s = run_start + offset;
                        if let Some(target) = slots.get_mut(s as usize) {
                            *target = CpuDescriptorSlot::Shader(null_desc);
                            entry.mark_slot_written(s);
                        }
                        entry.set_uav_subresource(s, None);
                        entry.set_buffer_view_meta(s, None);
                        if let Some(storage) = owned_storage
                            && let Some(cell) = storage.get(s as usize)
                        {
                            cell.write_words([0; 4]);
                        }
                        entry.tracking.note_stale(s..s.saturating_add(1));
                        entry.set_last_synced_word(s, 0);
                        scrubbed_total += 1;
                    }
                    i += run_len as usize;
                }
            } else {
                for s in matching {
                    if let Some(target) = slots.get_mut(s as usize) {
                        *target = CpuDescriptorSlot::Empty;
                    }
                    entry.set_uav_subresource(s, None);
                    entry.set_buffer_view_meta(s, None);
                    if let Some(storage) = owned_storage
                        && let Some(cell) = storage.get(s as usize)
                    {
                        cell.write_words([0; 4]);
                    }
                    entry.tracking.note_stale(s..s.saturating_add(1));
                    entry.set_last_synced_word(s, 0);
                    scrubbed_total += 1;
                }
            }
        }
        scrubbed_total
    }

    /// Return whether `[base, base + byte_len)` is non-empty and disjoint from every live
    /// heap's CPU range (owned or placed).
    ///
    /// This is an advisory preflight for creation; [`Self::try_insert`] rechecks under the
    /// registry write lock so concurrent duplicate/overlapping placements cannot both succeed.
    #[must_use]
    pub(crate) fn cpu_range_available(&self, base: usize, byte_len: usize) -> bool {
        if base == 0 || byte_len == 0 {
            return false;
        }
        if base.checked_add(byte_len).is_none() {
            return false;
        }
        let heaps = self.heaps.read().unwrap_or_else(|p| p.into_inner());
        !heaps.overlaps(base, byte_len)
    }

    /// Authoritatively register a new heap and return its numeric ID.
    ///
    /// Validates the candidate CPU range and rejects any overlap/duplicate against live
    /// entries while holding the registry write lock, then allocates a wrap-safe non-zero ID
    /// (`0`/`u32::MAX` exhaustion returns `IdExhausted`). No host call runs under the lock.
    pub(crate) fn try_insert(&self, entry: Arc<HeapEntry>) -> Result<u32, RegistryInsertError> {
        let Some((base, byte_len)) = entry.cpu_range() else {
            return Err(RegistryInsertError::RangeConflict);
        };
        if base.checked_add(byte_len).is_none() {
            return Err(RegistryInsertError::RangeConflict);
        }
        let mut heaps = self.heaps.write().unwrap_or_else(|p| p.into_inner());
        if heaps.overlaps(base, byte_len) {
            return Err(RegistryInsertError::RangeConflict);
        }
        let mut cur = self.next_id.load(Ordering::Relaxed);
        let id = loop {
            if cur == 0 || cur == u32::MAX {
                return Err(RegistryInsertError::IdExhausted);
            }
            match self.next_id.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break cur,
                Err(next) => cur = next,
            }
        };
        if entry.desc.ty == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV {
            let mut all_heaps = self
                .all_cbv_srv_uav_heaps
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            all_heaps.retain(|weak| weak.strong_count() > 0);
            all_heaps.push(Arc::downgrade(&entry));
        }
        heaps.insert(id, base, byte_len, entry);
        Ok(id)
    }

    /// Register a new heap and return its numeric ID.
    ///
    /// IDs are allocated without wraparound; a zero id is never issued and exhaustion or a
    /// CPU-range conflict returns `None`. Existing callers keep this compatibility surface;
    /// heap creation uses the internal range-aware insert path to distinguish those errors.
    pub fn insert(&self, entry: Arc<HeapEntry>) -> Option<u32> {
        self.try_insert(entry).ok()
    }

    #[cfg(test)]
    pub(crate) fn set_next_id_for_test(&self, next: u32) {
        self.next_id.store(next, Ordering::Relaxed);
    }

    /// Look up heaps by host descriptor heap ID (frame inspector only; scans the registry).
    pub(crate) fn heaps_by_host_ids(
        &self,
        wanted: &std::collections::HashSet<DescriptorHeapId>,
    ) -> HashMap<DescriptorHeapId, Arc<HeapEntry>> {
        if wanted.is_empty() {
            return HashMap::new();
        }
        self.heaps
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .filter_map(|entry| {
                let id = entry.host_heap_id()?;
                wanted.contains(&id).then(|| (id, Arc::clone(entry)))
            })
            .collect()
    }

    /// Look up a heap by numeric ID.
    pub fn get(&self, id: u32) -> Option<Arc<HeapEntry>> {
        self.heaps
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(id)
            .cloned()
    }

    /// Resolve a `D3D12_CPU_DESCRIPTOR_HANDLE` to a live heap slot.
    ///
    /// Resolution is pointer-value arithmetic only and never dereferences `handle.ptr`.
    /// A null, misaligned, out-of-range, foreign, or destroyed-heap handle resolves to `None`.
    ///
    /// Lifetime limitation: CPU handles are raw addresses of descriptor backing and are not
    /// generational. Public D3D12 docs forbid using a handle after its heap is destroyed. If the
    /// allocator later reuses a freed backing address for a new live heap, an old handle value can
    /// alias that new heap (ABA); this is inherent to address-valued handles and is recorded as a
    /// documented limitation with a synthetic reuse test.
    pub fn resolve_cpu_handle(
        &self,
        handle: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> Option<ResolvedCpuDescriptor> {
        let ptr = handle.ptr;
        if ptr == 0 {
            return None;
        }
        self.heaps
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .resolve_cpu_handle(ptr)
    }

    /// Resolve a live `ID3D12DescriptorHeap` COM pointer to its heap entry.
    ///
    /// The pointer is compared against live registry records as an integer value and is
    /// never dereferenced.
    pub fn resolve_heap_object(&self, this: *const c_void) -> Option<Arc<HeapEntry>> {
        let ptr = this as usize;
        if ptr == 0 {
            return None;
        }
        let heaps = self.heaps.read().unwrap_or_else(|p| p.into_inner());
        heaps
            .values()
            .find(|entry| entry.com_ptr.load(Ordering::Acquire) == ptr)
            .cloned()
    }

    /// Attach [`crate::resource::NoImportRangeGuard`]s to live heap `id` so they are released
    /// when the heap is removed from the registry.
    pub(crate) fn set_no_import_guards(
        &self,
        id: u32,
        guards: Vec<crate::resource::NoImportRangeGuard>,
    ) {
        if guards.is_empty() {
            return;
        }
        self.no_import_guards
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(id, guards);
    }

    /// Remove a heap on drop.
    pub fn remove(&self, id: u32) {
        self.heaps
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .remove(id);
        let guards = self
            .no_import_guards
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&id);
        drop(guards);
    }
}

#[cfg(test)]
/// Build a shader-visible CBV/SRV/UAV [`HeapEntry`] backed by a detached mock host heap.
pub(crate) fn new_test_heap_entry(host: &Arc<dyn HostGpu>, count: u32) -> Arc<HeapEntry> {
    let (storage, slots) = try_alloc_descriptor_heap_storage(count).expect("storage");
    let host_heap = host
        .create_descriptor_heap(&gantry_host_api::descriptor::DescriptorHeapDesc {
            kind: gantry_host_api::descriptor::DescriptorKind::ShaderResourceView,
            count,
            shader_visible: true,
        })
        .expect("host heap");
    Arc::new(HeapEntry {
        order: crate::heap::SlotOrder::default(),
        desc: D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: count,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        host_heap: Some(Arc::new(
            crate::host_handle::OwnedDescriptorHeap::new_detached(Arc::clone(host), host_heap),
        )),
        slots: RwLock::new(slots),
        texture_view_slots: Default::default(),
        buffer_bda_slots: Default::default(),
        uav_subresources: Default::default(),
        buffer_view_meta: Default::default(),
        last_reconciled_shadow_gen: AtomicU64::new(0),
        last_synced: Default::default(),
        cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
        com_ptr: AtomicUsize::new(0),
        tracking: Default::default(),
    })
}

#[derive(Debug)]
struct DeferredTextureViewReaperInner {
    retired: Vec<TextureViewId>,
    seen: HashSet<TextureViewId>,
    closed: bool,
    quiesce_failed: bool,
}

/// Device-owned deferral queue for previously-exposed host [`TextureViewId`] handles.
///
/// In D3D12, CPU RTV/DSV descriptor handles passed to `OMSetRenderTargets`,
/// `ClearRenderTargetView`, `ClearDepthStencilView`, and descriptor copies are consumed
/// synchronously at recording time; titles legally overwrite or release CPU descriptor
/// slots while open, closed-unsubmitted, or in-flight command lists still reference the
/// prior host view. Destroying the view immediately on overwrite or heap drop would
/// poison open Gantry command lists with `GpuError::InvalidHandle`.
///
/// Views retired here remain live until `DeviceState::drop` quiesces the host via
/// [`HostGpu::wait_idle`] and destroys every retired handle once (or abandons them
/// fail-closed if `wait_idle` fails). If an `ID3D12DescriptorHeap` outlives its device,
/// its drop path observes the closed reaper and quiesces before destroying its remaining
/// live views once (still failing closed if `wait_idle` fails or previously failed).
#[derive(Debug)]
pub struct DeferredTextureViewReaper {
    inner: Mutex<DeferredTextureViewReaperInner>,
}

impl Default for DeferredTextureViewReaper {
    fn default() -> Self {
        Self::new()
    }
}

impl DeferredTextureViewReaper {
    /// Create a new device-scoped deferred texture-view reaper.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(DeferredTextureViewReaperInner {
                retired: Vec::new(),
                seen: HashSet::new(),
                closed: false,
                quiesce_failed: false,
            }),
        }
    }

    /// Create an already-closed reaper for standalone test descriptor heaps constructed
    /// without a parent `DeviceState`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn new_detached() -> Self {
        Self {
            inner: Mutex::new(DeferredTextureViewReaperInner {
                retired: Vec::new(),
                seen: HashSet::new(),
                closed: true,
                quiesce_failed: false,
            }),
        }
    }

    /// Number of retired texture views currently awaiting quiescent destruction.
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retired
            .len()
    }

    /// Non-blocking variant of [`Self::pending_count`]. Returns `None` when `inner` is held.
    pub(crate) fn try_pending_count(&self) -> Option<usize> {
        let inner = match self.inner.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        Some(inner.retired.len())
    }

    /// Record a previously-exposed [`TextureViewId`] for deferred destruction without
    /// invoking [`HostGpu::destroy_texture_view`] immediately.
    ///
    /// Deduplicates by handle so duplicate retirement never double-destroys a view.
    pub fn retire(&self, view: TextureViewId) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.seen.insert(view) {
            inner.retired.push(view);
        }
    }

    /// Record a batch of previously-exposed [`TextureViewId`] handles under one lock
    /// acquisition without invoking [`HostGpu::destroy_texture_view`] immediately.
    pub fn retire_batch(&self, views: &[TextureViewId]) {
        if views.is_empty() {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        for &view in views {
            if inner.seen.insert(view) {
                inner.retired.push(view);
            }
        }
    }

    /// Take all pending retired views for device teardown and mark this reaper closed.
    ///
    /// The caller must quiesce the host via [`HostGpu::wait_idle`] before destroying the
    /// returned views, and call [`Self::mark_quiesce_failed`] if `wait_idle` fails.
    pub(crate) fn take_for_device_drop(&self) -> Vec<TextureViewId> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.closed = true;
        if inner.quiesce_failed {
            inner.retired.clear();
            return Vec::new();
        }
        std::mem::take(&mut inner.retired)
    }

    /// Record that [`HostGpu::wait_idle`] failed during teardown so any surviving heaps
    /// fail closed rather than destroying potentially in-flight views.
    pub(crate) fn mark_quiesce_failed(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.quiesce_failed = true;
        inner.retired.clear();
    }

    /// Quiesce `host` via [`HostGpu::wait_idle`] and destroy all pending retired views,
    /// marking this reaper closed. Fails closed without destroying views if `wait_idle`
    /// returns an error.
    pub fn drain_after_quiesce(&self, host: &dyn HostGpu) {
        let views = self.take_for_device_drop();
        if views.is_empty() {
            return;
        }
        if host.wait_idle().is_ok() {
            for view in views {
                host.destroy_texture_view(view);
            }
        } else {
            self.mark_quiesce_failed();
        }
    }

    /// Retire live RTV/DSV views from a dropping descriptor heap while its parent device
    /// is still live, or quiesce-and-destroy them if the device has already dropped.
    pub(crate) fn retire_or_drain_on_heap_drop(&self, host: &dyn HostGpu, views: &[TextureViewId]) {
        if views.is_empty() {
            return;
        }
        let to_destroy = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.quiesce_failed {
                inner.retired.clear();
                return;
            }
            if !inner.closed {
                for &view in views {
                    if inner.seen.insert(view) {
                        inner.retired.push(view);
                    }
                }
                return;
            }
            let mut out = std::mem::take(&mut inner.retired);
            for &view in views {
                if inner.seen.insert(view) {
                    out.push(view);
                }
            }
            out
        };
        if to_destroy.is_empty() {
            return;
        }
        if host.wait_idle().is_ok() {
            for view in to_destroy {
                host.destroy_texture_view(view);
            }
        } else {
            self.mark_quiesce_failed();
        }
    }
}

#[cfg(test)]
mod readable_placed_runs_tests {
    use super::*;
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use std::sync::atomic::AtomicUsize;

    struct DummyPin(Arc<AtomicUsize>);

    impl GuestMemoryPin for DummyPin {}

    impl Drop for DummyPin {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    struct FallbackPinner {
        pin_calls: Arc<AtomicUsize>,
        dropped: Arc<AtomicUsize>,
    }

    impl GuestMemoryPinner for FallbackPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.pin_calls.fetch_add(1, Ordering::Relaxed);
            Some(Box::new(DummyPin(Arc::clone(&self.dropped))))
        }
    }

    struct BatchedPinner {
        batched_calls: Arc<AtomicUsize>,
        pin_calls: Arc<AtomicUsize>,
        dropped: Arc<AtomicUsize>,
        runs: Vec<(usize, usize)>,
    }

    impl GuestMemoryPinner for BatchedPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.pin_calls.fetch_add(1, Ordering::Relaxed);
            None
        }

        fn query_and_pin_readable_runs(
            &self,
            _range_start: usize,
            _range_end: usize,
            _align_base: usize,
            _align_step: usize,
            _max_steps: usize,
        ) -> Option<Vec<crate::exports::PinnedReadableRun>> {
            self.batched_calls.fetch_add(1, Ordering::Relaxed);
            Some(
                self.runs
                    .iter()
                    .map(|&(addr, len)| {
                        (
                            addr,
                            len,
                            Box::new(DummyPin(Arc::clone(&self.dropped)))
                                as Box<dyn GuestMemoryPin>,
                        )
                    })
                    .collect(),
            )
        }
    }

    #[test]
    fn readable_placed_runs_uses_single_lock_fast_path_and_keeps_fallback() {
        let base = 0x1_0000usize;
        let query_calls = Arc::new(AtomicUsize::new(0));
        let query_calls_cb = Arc::clone(&query_calls);
        let reg = DescriptorRegistry::new();
        *reg.placed_range_query.write().unwrap() = Some(Arc::new(move |addr| {
            query_calls_cb.fetch_add(1, Ordering::Relaxed);
            (addr == base).then_some(GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: 8192,
                region_base: base,
                region_size: 8192,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
        }));

        // Batched fast path: skips per-region `query` and `pin_readable`, drops pins cleanly.
        let batched_calls = Arc::new(AtomicUsize::new(0));
        let pin_calls = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicUsize::new(0));
        *reg.memory_pinner.write().unwrap() = Some(Arc::new(BatchedPinner {
            batched_calls: Arc::clone(&batched_calls),
            pin_calls: Arc::clone(&pin_calls),
            dropped: Arc::clone(&dropped),
            runs: vec![(base + 64, 128), (base + 4096, 64)],
        }));
        let runs = reg.readable_placed_runs(base, base, base + 8192, 0);
        assert!(matches!(runs, ReadableSlotRuns::Many(_)));
        assert_eq!(batched_calls.load(Ordering::Relaxed), 1);
        assert_eq!(query_calls.load(Ordering::Relaxed), 0);
        assert_eq!(pin_calls.load(Ordering::Relaxed), 0);
        assert_eq!(runs.len(), 2);
        assert_eq!((runs[0].0, runs[0].1, runs[0].2), (base + 64, 2, 4));
        assert_eq!((runs[1].0, runs[1].1, runs[1].2), (base + 4096, 128, 2));
        drop(runs);
        assert_eq!(dropped.load(Ordering::Relaxed), 2);

        // Fallback path when pinner returns `None`.
        let fb_pins = Arc::new(AtomicUsize::new(0));
        let fb_dropped = Arc::new(AtomicUsize::new(0));
        *reg.memory_pinner.write().unwrap() = Some(Arc::new(FallbackPinner {
            pin_calls: Arc::clone(&fb_pins),
            dropped: Arc::clone(&fb_dropped),
        }));
        let runs = reg.readable_placed_runs(base, base, base + 8192, 0);
        assert!(matches!(runs, ReadableSlotRuns::One(_)));
        assert_eq!(query_calls.load(Ordering::Relaxed), 1);
        assert_eq!(fb_pins.load(Ordering::Relaxed), 1);
        assert_eq!(runs.len(), 1);
        assert_eq!((runs[0].0, runs[0].1, runs[0].2), (base, 0, 256));
        drop(runs);
        assert_eq!(fb_dropped.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn sync_copy_source_range_skips_placed_query_when_pinner_installed() {
        use crate::host_handle::{DeferredHostHandleReaper, OwnedDescriptorHeap};
        use crate::placement::PlacementBacking;
        use gantry_host_api::HostGpu;
        use gantry_host_api::descriptor::{DescriptorHeapDesc, DescriptorKind};
        use gantry_host_api::mock::MockHost;

        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let host_heap = host
            .create_descriptor_heap(&DescriptorHeapDesc {
                kind: DescriptorKind::ShaderResourceView,
                count: 4,
                shader_visible: true,
            })
            .expect("host heap");
        #[repr(C, align(32))]
        struct AlignedSlot([u64; 4]);
        let backing_buf = [
            AlignedSlot([0; 4]),
            AlignedSlot([0; 4]),
            AlignedSlot([0; 4]),
            AlignedSlot([0; 4]),
        ];
        let base = backing_buf.as_ptr() as usize;
        assert_eq!(base % DESCRIPTOR_HANDLE_INCREMENT, 0);
        let entry = Arc::new(HeapEntry {
            order: crate::heap::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 4,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: Some(Arc::new(OwnedDescriptorHeap::new(
                Arc::clone(&host),
                host_heap,
                Arc::new(DeferredHostHandleReaper::new_detached()),
            ))),
            slots: RwLock::new(vec![CpuDescriptorSlot::Empty; 4]),
            texture_view_slots: RwLock::default(),
            buffer_bda_slots: RwLock::default(),
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: vec![0u64; 4].into(),
            cpu_backing: HeapCpuBacking::Placed(PlacementBacking {
                address: base,
                byte_len: 4 * DESCRIPTOR_HANDLE_INCREMENT,
            }),
            com_ptr: AtomicUsize::new(0),
            tracking: Default::default(),
        });

        let query_calls = Arc::new(AtomicUsize::new(0));
        let query_calls_cb = Arc::clone(&query_calls);
        let reg = DescriptorRegistry::new();
        *reg.placed_range_query.write().unwrap() = Some(Arc::new(move |addr| {
            query_calls_cb.fetch_add(1, Ordering::Relaxed);
            (addr == base).then_some(GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: 4096,
                region_base: base,
                region_size: 4096,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
        }));

        // With `memory_pinner` installed, the 1-slot fast path must never lock or invoke
        // `placed_range_query`.
        let pin_calls = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicUsize::new(0));
        *reg.memory_pinner.write().unwrap() = Some(Arc::new(FallbackPinner {
            pin_calls: Arc::clone(&pin_calls),
            dropped: Arc::clone(&dropped),
        }));
        assert!(reg.sync_copy_source_range(&*host, &entry, 0, 1));
        assert_eq!(pin_calls.load(Ordering::Relaxed), 1);
        assert_eq!(dropped.load(Ordering::Relaxed), 1);
        assert_eq!(query_calls.load(Ordering::Relaxed), 0);

        // Without `memory_pinner`, it must fall back to `placed_range_query`.
        *reg.memory_pinner.write().unwrap() = None;
        assert!(reg.sync_copy_source_range(&*host, &entry, 0, 1));
        assert_eq!(query_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn sync_heap_runs_decodes_multiple_formatted_inline_view_tokens() {
        use crate::host_handle::{DeferredHostHandleReaper, OwnedDescriptorHeap};
        use gantry_host_api::HostGpu;
        use gantry_host_api::descriptor::{BufferView, DescriptorHeapDesc, DescriptorKind};
        use gantry_host_api::mock::MockHost;

        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let host_heap = host
            .create_descriptor_heap(&DescriptorHeapDesc {
                kind: DescriptorKind::ShaderResourceView,
                count: 4,
                shader_visible: true,
            })
            .expect("host heap");
        let (storage, slots) = try_alloc_descriptor_heap_storage(4).expect("storage");
        let entry = Arc::new(HeapEntry {
            order: crate::heap::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 4,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: Some(Arc::new(OwnedDescriptorHeap::new(
                Arc::clone(&host),
                host_heap,
                Arc::new(DeferredHostHandleReaper::new_detached()),
            ))),
            slots: RwLock::new(slots),
            texture_view_slots: RwLock::default(),
            buffer_bda_slots: RwLock::default(),
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: vec![0u64; 4].into(),
            cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
            com_ptr: AtomicUsize::new(0),
            tracking: Default::default(),
        });

        let reg = DescriptorRegistry::new();
        let views = [
            BufferView {
                address: 0x1000,
                size: 64,
                stride: 0,
                format: Some(Format::R32Float),
            },
            BufferView {
                address: 0x2000,
                size: 128,
                stride: 0,
                format: Some(Format::R16G16Float),
            },
            BufferView {
                address: 0x3000,
                size: 256,
                stride: 0,
                format: Some(Format::R32Float),
            },
        ];
        let HeapCpuBacking::Owned(ref backing) = entry.cpu_backing else {
            unreachable!();
        };
        for (i, view) in views.iter().enumerate() {
            let tok = reg
                .intern_xbox_token_with_meta(
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    Descriptor::Buffer(*view),
                    None,
                    None,
                )
                .expect("inline view token");
            backing.get(i).expect("slot").write_words(tok);
        }
        assert!(reg.sync_heap_range(&*host, &entry, 0, 3, "test"));
        let mirrored = entry.slots.read().unwrap();
        for (i, expected) in views.iter().enumerate() {
            assert_eq!(
                mirrored[i],
                CpuDescriptorSlot::Shader(Descriptor::Buffer(*expected)),
                "slot {i}"
            );
        }
    }

    #[test]
    fn dead_buffer_ranges_bounding_span_matches_intervals() {
        let mut dead = DeadBufferRanges::default();
        assert_eq!(dead.bounding_span(), None);

        dead.insert_range(0x2000, 0x1000);
        assert_eq!(dead.bounding_span(), Some((0x2000, 0x3000)));
        assert!(!dead.contains_address(0x1FFF));
        assert!(dead.contains_address(0x2000));
        assert!(dead.contains_address(0x2FFF));
        assert!(!dead.contains_address(0x3000));

        dead.insert_range(0x8000, 0x400);
        assert_eq!(dead.bounding_span(), Some((0x2000, 0x8400)));
        // Gap between disjoint intervals stays live.
        assert!(!dead.contains_address(0x4000));
        assert!(dead.contains_address(0x8200));
        assert!(!dead.contains_address(0x8400));

        dead.clear_live_range(0x2000, 0x1000);
        assert_eq!(dead.bounding_span(), Some((0x8000, 0x8400)));
        dead.clear_live_range(0x8000, 0x400);
        assert_eq!(dead.bounding_span(), None);
    }

    #[test]
    fn sync_heap_runs_mru_caches_repeated_table_and_inline_view_tokens() {
        use crate::host_handle::{DeferredHostHandleReaper, OwnedDescriptorHeap};
        use gantry_host_api::HostGpu;
        use gantry_host_api::descriptor::{BufferView, DescriptorHeapDesc, DescriptorKind};
        use gantry_host_api::mock::MockHost;
        use gantry_host_api::resource::{TextureDesc, TextureUsage, TextureViewDesc};

        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let host_heap = host
            .create_descriptor_heap(&DescriptorHeapDesc {
                kind: DescriptorKind::ShaderResourceView,
                count: 16,
                shader_visible: true,
            })
            .expect("host heap");
        let (storage, slots) = try_alloc_descriptor_heap_storage(16).expect("storage");
        let entry = Arc::new(HeapEntry {
            order: crate::heap::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 16,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: Some(Arc::new(OwnedDescriptorHeap::new(
                Arc::clone(&host),
                host_heap,
                Arc::new(DeferredHostHandleReaper::new_detached()),
            ))),
            slots: RwLock::new(slots),
            texture_view_slots: RwLock::default(),
            buffer_bda_slots: RwLock::default(),
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: vec![0u64; 16].into(),
            cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
            com_ptr: AtomicUsize::new(0),
            tracking: Default::default(),
        });

        let reg = DescriptorRegistry::new();
        let usage = TextureUsage {
            sampled: true,
            ..TextureUsage::NONE
        };
        let tex = host
            .create_texture(&TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, usage))
            .expect("texture");
        let live_view = host
            .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
            .expect("live view");
        let retired_view = host
            .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
            .expect("retired view");

        let live_tex_tok = reg
            .intern_xbox_token(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                Descriptor::Texture(live_view),
                None,
            )
            .expect("live tex tok");
        let retired_tex_tok = reg
            .intern_xbox_token(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                Descriptor::Texture(retired_view),
                None,
            )
            .expect("retired tex tok");
        let live_buf = BufferView::raw(0x1000, 64);
        let dead_buf = BufferView::raw(0x5000, 64);
        let live_buf_tok = reg
            .intern_xbox_token(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                Descriptor::Buffer(live_buf),
                None,
            )
            .expect("live buf tok");
        let dead_buf_tok = reg
            .intern_xbox_token(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                Descriptor::Buffer(dead_buf),
                None,
            )
            .expect("dead buf tok");

        // Mark `retired_view` as retired via `retire_unbound_texture_views` so
        // `idle_retired_token_reuses` tracks it, and mark `[0x5000, 0x5100)` dead.
        assert_eq!(
            reg.retire_unbound_texture_views(&[vec![retired_view]]),
            vec![true]
        );
        {
            let mut dead = reg.dead_buffer_ranges.write().unwrap();
            dead.insert_range(0x5000, 0x100);
        }
        reg.has_dead_buffer_ranges.store(true, Ordering::Release);

        let HeapCpuBacking::Owned(ref backing) = entry.cpu_backing else {
            unreachable!();
        };
        // Pre-populate slots 3..6 and 9..12 with a live descriptor so retired/dead tokens actually
        // replace live entries with `null` rather than short-circuiting on `Empty`.
        for s in (3..6).chain(9..12) {
            backing.get(s).unwrap().write_words(live_tex_tok);
        }
        assert!(reg.sync_heap_range(&*host, &entry, 0, 12, "test"));

        // Consecutive duplicates across all four categories.
        for s in 0..3 {
            backing.get(s).unwrap().write_words(live_tex_tok);
        }
        for s in 3..6 {
            backing.get(s).unwrap().write_words(retired_tex_tok);
        }
        for s in 6..9 {
            backing.get(s).unwrap().write_words(live_buf_tok);
        }
        for s in 9..12 {
            backing.get(s).unwrap().write_words(dead_buf_tok);
        }

        assert!(reg.sync_heap_range(&*host, &entry, 0, 12, "test"));
        assert_eq!(reg.idle_retired_token_reuses(), 1);
        let null = null_descriptor_for_heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV).unwrap();
        let mirrored = entry.slots.read().unwrap();
        for s in 0..3 {
            assert_eq!(
                mirrored[s],
                CpuDescriptorSlot::Shader(Descriptor::Texture(live_view)),
                "live tex slot {s}"
            );
        }
        for s in 3..6 {
            assert_eq!(
                mirrored[s],
                CpuDescriptorSlot::Shader(null),
                "retired tex slot {s}"
            );
        }
        for s in 6..9 {
            assert_eq!(
                mirrored[s],
                CpuDescriptorSlot::Shader(Descriptor::Buffer(live_buf)),
                "live buf slot {s}"
            );
        }
        for s in 9..12 {
            assert_eq!(
                mirrored[s],
                CpuDescriptorSlot::Shader(null),
                "dead buf slot {s}"
            );
        }
        assert!(reg.has_any_buffer_descriptors());
    }

    #[test]
    fn sync_copy_source_range_single_slot_changed_pins_once_and_mirrors_or_clears() {
        use crate::host_handle::{DeferredHostHandleReaper, OwnedDescriptorHeap};
        use crate::placement::PlacementBacking;
        use gantry_host_api::HostGpu;
        use gantry_host_api::descriptor::{BufferView, DescriptorHeapDesc, DescriptorKind};
        use gantry_host_api::mock::MockHost;
        use gantry_host_api::resource::{TextureDesc, TextureUsage, TextureViewDesc};

        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let host_heap = host
            .create_descriptor_heap(&DescriptorHeapDesc {
                kind: DescriptorKind::ShaderResourceView,
                count: 4,
                shader_visible: true,
            })
            .expect("host heap");
        #[repr(C, align(32))]
        struct AlignedSlot([AtomicU64; 4]);
        let backing_buf = [
            AlignedSlot([
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ]),
            AlignedSlot([
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ]),
        ];
        let base = backing_buf.as_ptr() as usize;
        assert_eq!(base % DESCRIPTOR_HANDLE_INCREMENT, 0);
        let entry = Arc::new(HeapEntry {
            order: crate::heap::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 2,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: Some(Arc::new(OwnedDescriptorHeap::new(
                Arc::clone(&host),
                host_heap,
                Arc::new(DeferredHostHandleReaper::new_detached()),
            ))),
            slots: RwLock::new(vec![CpuDescriptorSlot::Empty; 2]),
            texture_view_slots: RwLock::default(),
            buffer_bda_slots: RwLock::default(),
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: vec![0u64; 2].into(),
            cpu_backing: HeapCpuBacking::Placed(PlacementBacking {
                address: base,
                byte_len: 2 * DESCRIPTOR_HANDLE_INCREMENT,
            }),
            com_ptr: AtomicUsize::new(0),
            tracking: Default::default(),
        });

        let reg = DescriptorRegistry::new();
        let pin_calls = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicUsize::new(0));
        *reg.memory_pinner.write().unwrap() = Some(Arc::new(FallbackPinner {
            pin_calls: Arc::clone(&pin_calls),
            dropped: Arc::clone(&dropped),
        }));
        let query_calls = Arc::new(AtomicUsize::new(0));
        let query_calls_cb = Arc::clone(&query_calls);
        *reg.placed_range_query.write().unwrap() = Some(Arc::new(move |_| {
            query_calls_cb.fetch_add(1, Ordering::Relaxed);
            None
        }));

        let store_slot = |slot: usize, words: [u64; 4]| {
            backing_buf[slot].0[3].store(words[3], Ordering::Relaxed);
            backing_buf[slot].0[2].store(words[2], Ordering::Relaxed);
            backing_buf[slot].0[1].store(words[1], Ordering::Relaxed);
            backing_buf[slot].0[0].store(words[0], Ordering::Release);
        };

        // 1. Live table token (texture view) -> pins exactly once, never queries.
        let usage = TextureUsage {
            sampled: true,
            ..TextureUsage::NONE
        };
        let tex = host
            .create_texture(&TextureDesc::texture_2d(4, 4, Format::R8G8B8A8Unorm, usage))
            .expect("texture");
        let view = host
            .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
            .expect("view");
        let tex_tok = reg
            .intern_xbox_token(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                Descriptor::Texture(view),
                None,
            )
            .expect("tex tok");
        store_slot(0, tex_tok);
        assert!(reg.sync_copy_source_range(&*host, &entry, 0, 1));
        assert_eq!(pin_calls.load(Ordering::Relaxed), 1);
        assert_eq!(dropped.load(Ordering::Relaxed), 1);
        assert_eq!(query_calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            entry.slots.read().unwrap()[0],
            CpuDescriptorSlot::Shader(Descriptor::Texture(view))
        );

        // 2. Live inline buffer view token -> pins once more (total 2), mirrors buffer view.
        let bv = BufferView::raw(0x2000, 128);
        let buf_tok = reg
            .intern_xbox_token(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                Descriptor::Buffer(bv),
                None,
            )
            .expect("buf tok");
        store_slot(0, buf_tok);
        assert!(reg.sync_copy_source_range(&*host, &entry, 0, 1));
        assert_eq!(pin_calls.load(Ordering::Relaxed), 2);
        assert_eq!(dropped.load(Ordering::Relaxed), 2);
        assert_eq!(query_calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            entry.slots.read().unwrap()[0],
            CpuDescriptorSlot::Shader(Descriptor::Buffer(bv))
        );

        // 3. Clearing the slot to zero -> pins once more (total 3), clears to null descriptor.
        let null = null_descriptor_for_heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV).unwrap();
        store_slot(0, [0; 4]);
        assert!(reg.sync_copy_source_range(&*host, &entry, 0, 1));
        assert_eq!(pin_calls.load(Ordering::Relaxed), 3);
        assert_eq!(dropped.load(Ordering::Relaxed), 3);
        assert_eq!(query_calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            entry.slots.read().unwrap()[0],
            CpuDescriptorSlot::Shader(null)
        );
    }

    #[test]
    fn sync_copy_source_range_single_slot_owned_changed_mirrors_and_clears() {
        use crate::host_handle::{DeferredHostHandleReaper, OwnedDescriptorHeap};
        use gantry_host_api::HostGpu;
        use gantry_host_api::descriptor::{BufferView, DescriptorHeapDesc, DescriptorKind};
        use gantry_host_api::mock::MockHost;

        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let host_heap = host
            .create_descriptor_heap(&DescriptorHeapDesc {
                kind: DescriptorKind::ShaderResourceView,
                count: 2,
                shader_visible: true,
            })
            .expect("host heap");
        let (storage, slots) = try_alloc_descriptor_heap_storage(2).expect("storage");
        let entry = Arc::new(HeapEntry {
            order: crate::heap::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 2,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: Some(Arc::new(OwnedDescriptorHeap::new(
                Arc::clone(&host),
                host_heap,
                Arc::new(DeferredHostHandleReaper::new_detached()),
            ))),
            slots: RwLock::new(slots),
            texture_view_slots: RwLock::default(),
            buffer_bda_slots: RwLock::default(),
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: vec![0u64; 2].into(),
            cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
            com_ptr: AtomicUsize::new(0),
            tracking: Default::default(),
        });

        let reg = DescriptorRegistry::new();
        let bv = BufferView::raw(0x3000, 64);
        let tok = reg
            .intern_xbox_token(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                Descriptor::Buffer(bv),
                None,
            )
            .expect("tok");
        let HeapCpuBacking::Owned(ref backing) = entry.cpu_backing else {
            unreachable!();
        };
        backing.get(1).unwrap().write_words(tok);
        assert!(reg.sync_copy_source_range(&*host, &entry, 1, 1));
        assert_eq!(
            entry.slots.read().unwrap()[1],
            CpuDescriptorSlot::Shader(Descriptor::Buffer(bv))
        );
        // Repeat unchanged hits fast path cleanly.
        assert!(reg.sync_copy_source_range(&*host, &entry, 1, 1));
        // Clear to null.
        let null = null_descriptor_for_heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV).unwrap();
        backing.get(1).unwrap().write_words([0; 4]);
        assert!(reg.sync_copy_source_range(&*host, &entry, 1, 1));
        assert_eq!(
            entry.slots.read().unwrap()[1],
            CpuDescriptorSlot::Shader(null)
        );
    }

    #[test]
    fn collect_slot_changes_presizes_lazily_and_caps_reservation() {
        let make_slots = |n: usize| -> Vec<[AtomicU64; 4]> {
            (0..n)
                .map(|_| std::array::from_fn(|_| AtomicU64::new(0)))
                .collect()
        };
        let make_synced = |n: usize, val: u64| -> Vec<AtomicU64> {
            (0..n).map(|_| AtomicU64::new(val)).collect()
        };

        // Zero changes allocate neither vector.
        let slots = make_slots(64);
        let synced = make_synced(64, 0);
        let mut changed = Vec::new();
        let mut cleared = Vec::new();
        DescriptorRegistry::collect_slot_changes(
            slots.as_ptr(),
            0,
            64,
            &synced,
            false,
            &mut changed,
            &mut cleared,
        );
        assert!(changed.is_empty() && changed.capacity() == 0);
        assert!(cleared.is_empty() && cleared.capacity() == 0);

        // Full 64-slot block of changed tokens reserves 64 upfront; cleared stays unallocated.
        for (i, slot) in slots.iter().enumerate() {
            let tok = encode_xbox_desc_token((i + 1) as u32, 1);
            for w in 0..4 {
                slot[w].store(tok[w], Ordering::Relaxed);
            }
        }
        DescriptorRegistry::collect_slot_changes(
            slots.as_ptr(),
            0,
            64,
            &synced,
            false,
            &mut changed,
            &mut cleared,
        );
        assert_eq!(changed.len(), 64);
        assert_eq!(changed.capacity(), 64);
        assert!(cleared.is_empty() && cleared.capacity() == 0);

        // Small tail call reserves only the remaining slot count, not the full cap.
        let small_slots = make_slots(4);
        let small_synced = make_synced(4, 1);
        let mut small_changed = Vec::new();
        let mut small_cleared = Vec::new();
        DescriptorRegistry::collect_slot_changes(
            small_slots.as_ptr(),
            0,
            4,
            &small_synced,
            false,
            &mut small_changed,
            &mut small_cleared,
        );
        assert!(small_changed.is_empty() && small_changed.capacity() == 0);
        assert_eq!(small_cleared.len(), 4);
        assert_eq!(small_cleared.capacity(), 4);
    }

    #[test]
    fn write_xbox_slot_token_placed_skips_query_when_pinned_and_syncs_identical_words() {
        struct CountingWritablePinner {
            pin_calls: Arc<AtomicUsize>,
            dropped: Arc<AtomicUsize>,
            allow: bool,
        }
        impl crate::exports::GuestMemoryPinner for CountingWritablePinner {
            fn pin_readable(
                &self,
                _addr: usize,
                _size: usize,
            ) -> Option<Box<dyn crate::exports::GuestMemoryPin>> {
                None
            }
            fn pin_writable(
                &self,
                _addr: usize,
                _size: usize,
            ) -> Option<Box<dyn crate::exports::GuestMemoryPin>> {
                self.pin_calls.fetch_add(1, Ordering::Relaxed);
                self.allow.then(|| {
                    Box::new(DropCounterPin(Arc::clone(&self.dropped)))
                        as Box<dyn crate::exports::GuestMemoryPin>
                })
            }
        }
        struct DropCounterPin(Arc<AtomicUsize>);
        impl crate::exports::GuestMemoryPin for DropCounterPin {}
        impl Drop for DropCounterPin {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        #[repr(C, align(32))]
        struct AlignedSlot([AtomicU64; 4]);

        let backing_buf = vec![AlignedSlot(std::array::from_fn(|_| AtomicU64::new(0)))];
        let base = backing_buf.as_ptr() as usize;
        let entry = Arc::new(HeapEntry {
            order: crate::heap::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 1,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: None,
            slots: RwLock::new(vec![CpuDescriptorSlot::Empty]),
            texture_view_slots: RwLock::default(),
            buffer_bda_slots: RwLock::default(),
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: vec![0u64; 1].into(),
            cpu_backing: HeapCpuBacking::Placed(crate::placement::PlacementBacking {
                address: base,
                byte_len: DESCRIPTOR_HANDLE_INCREMENT,
            }),
            com_ptr: AtomicUsize::new(0),
            tracking: Default::default(),
        });

        let query_calls = Arc::new(AtomicUsize::new(0));
        let query_calls_cb = Arc::clone(&query_calls);
        let reg = DescriptorRegistry::new();
        *reg.placed_range_query.write().unwrap() = Some(Arc::new(move |addr| {
            query_calls_cb.fetch_add(1, Ordering::Relaxed);
            (addr == base).then_some(GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: 4096,
                region_base: base,
                region_size: 4096,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
        }));

        // 1. With `memory_pinner` installed, `placed_range_query` is never locked or invoked.
        let pin_calls = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicUsize::new(0));
        *reg.memory_pinner.write().unwrap() = Some(Arc::new(CountingWritablePinner {
            pin_calls: Arc::clone(&pin_calls),
            dropped: Arc::clone(&dropped),
            allow: true,
        }));
        let words = encode_xbox_desc_token(42, 1);
        assert!(reg.write_xbox_slot_token(&entry, 0, words));
        assert_eq!(pin_calls.load(Ordering::Relaxed), 1);
        assert_eq!(dropped.load(Ordering::Relaxed), 1);
        assert_eq!(query_calls.load(Ordering::Relaxed), 0);
        assert_eq!(entry.last_synced.get(0), Some(words[1]));
        for i in 0..4 {
            assert_eq!(backing_buf[0].0[i].load(Ordering::Relaxed), words[i]);
        }

        // 2. Rewriting identical words still succeeds and restores `last_synced` if cleared.
        entry.last_synced.set(0, 0);
        assert!(reg.write_xbox_slot_token(&entry, 0, words));
        assert_eq!(entry.last_synced.get(0), Some(words[1]));
        assert_eq!(query_calls.load(Ordering::Relaxed), 0);

        // 3. When `memory_pinner` denies writability, return `false` without falling back.
        *reg.memory_pinner.write().unwrap() = Some(Arc::new(CountingWritablePinner {
            pin_calls: Arc::clone(&pin_calls),
            dropped: Arc::clone(&dropped),
            allow: false,
        }));
        assert!(!reg.write_xbox_slot_token(&entry, 0, encode_xbox_desc_token(99, 1)));
        assert_eq!(query_calls.load(Ordering::Relaxed), 0);

        // 4. Without `memory_pinner`, fall back to `placed_range_query`.
        *reg.memory_pinner.write().unwrap() = None;
        let words2 = encode_xbox_desc_token(77, 1);
        assert!(reg.write_xbox_slot_token(&entry, 0, words2));
        assert_eq!(query_calls.load(Ordering::Relaxed), 1);
        assert_eq!(entry.last_synced.get(0), Some(words2[1]));
        for i in 0..4 {
            assert_eq!(backing_buf[0].0[i].load(Ordering::Relaxed), words2[i]);
        }
    }
}
