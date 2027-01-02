//! `BufferAddressRegistry`, `UmaAutoImporter`, `GuestVaSync` fallback, and UMA slab aliasing.

use crate::exports::{
    BackingAlias, BackingAliasResolver, GuestAllocationOriginQueryCallback, RebarBackingResolver,
    RebarSlabBacking, XboxPageMappingOp,
};
use crate::resource::{
    ExternalHostImportBacking, ResourceInner, is_committed_readable_guest_range,
    is_readable_page_protection, range_touches_physical_allocation,
};
use crate::trace::RebarTelemetry;
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
use gantry_host_api::{BufferId, GpuError, HostGpu};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};

use super::copy::align_up_u64;
use super::cover_list::{CoverList, Covered};
use super::placed_extents::PlacedBufferExtentInner;

mod lease;
mod reach;
mod release;
pub(crate) use reach::{committed_slice, past_window};
pub(crate) use release::EvictSlabScope;

/// Entries with `size > BUFFER_ADDR_LARGE_THRESHOLD` are stored in a side list so giant UMA slabs
/// (e.g. 4 GiB) never widen the `BTreeMap` predecessor search window for small buffers.
const BUFFER_ADDR_LARGE_THRESHOLD: u64 = 16 * 1024 * 1024;

/// Internal provenance metadata stored alongside each [`BufferAddressRegistry`] backing entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct BackingProvenance {
    is_uma_slab: bool,
    is_rebar_coherent: bool,
    rebar_gpu_bda: u64,
}

impl BackingProvenance {
    const BOUNDED: Self = Self {
        is_uma_slab: false,
        is_rebar_coherent: false,
        rebar_gpu_bda: 0,
    };

    const UMA_SLAB: Self = Self {
        is_uma_slab: true,
        is_rebar_coherent: false,
        rebar_gpu_bda: 0,
    };

    const fn rebar(gpu_bda: u64) -> Self {
        Self {
            is_uma_slab: false,
            is_rebar_coherent: true,
            rebar_gpu_bda: gpu_bda,
        }
    }
}

/// Validate that `slab` is non-empty, carries a non-zero `gpu_bda`, does not overflow address
/// arithmetic, and completely covers `[va .. va + size)`.
///
/// Returns `Some(va - slab.base_va)` when valid, or `None` otherwise so callers fail closed to
/// the non-ReBAR path.
#[inline]
pub fn validate_rebar_slab_covers(slab: RebarSlabBacking, va: u64, size: u64) -> Option<u64> {
    if slab.base_va == 0 || slab.size == 0 || slab.gpu_bda == 0 || va == 0 || size == 0 {
        return None;
    }
    let slab_base = slab.base_va as u64;
    let slab_end = slab_base.checked_add(slab.size as u64)?;
    let req_end = va.checked_add(size)?;
    if va < slab_base || req_end > slab_end {
        return None;
    }
    slab.gpu_bda.checked_add(slab.size as u64)?;
    Some(va - slab_base)
}

/// `(seq, base, size, id, prov)` of a large entry.
impl Covered for (u64, u64, u64, BufferId, BackingProvenance) {
    fn span(&self) -> (u64, u64) {
        (self.1, self.2)
    }
}

#[derive(Default)]
struct BufferAddressRegistryInner {
    /// Small/normal ranges (`size <= BUFFER_ADDR_LARGE_THRESHOLD`) keyed by base VA.
    /// Each bucket stores `(seq, size, id, prov)` in ascending insertion order.
    by_base: BTreeMap<u64, Vec<(u64, u64, BufferId, BackingProvenance)>>,
    /// Global maximum size of any entry currently in `by_base` (monotonically bounded by
    /// `BUFFER_ADDR_LARGE_THRESHOLD` unless empty).
    small_max_size: u64,
    /// Large ranges (`size > BUFFER_ADDR_LARGE_THRESHOLD`): `(seq, base, size, id, prov)`.
    large: CoverList<(u64, u64, u64, BufferId, BackingProvenance)>,
    /// Reverse index from `BufferId` to `(base, is_large)` for O(log N) drop removal.
    by_id: HashMap<BufferId, Vec<(u64, bool)>>,
    /// Monotonic sequence counter preserving LIFO newest-covering-entry resolution.
    next_seq: u64,
}

impl BufferAddressRegistryInner {
    fn for_each_covering<F>(&self, address: u64, mut f: F)
    where
        F: FnMut(u64, u64, u64, BufferId, BackingProvenance),
    {
        if self.small_max_size > 0 {
            let min_base = address.saturating_sub(self.small_max_size.saturating_sub(1));
            for (&base, bucket) in self.by_base.range(min_base..=address).rev() {
                for &(seq, size, id, prov) in bucket.iter().rev() {
                    if address >= base && address < base.saturating_add(size) {
                        f(seq, base, size, id, prov);
                    }
                }
            }
        }
        self.large
            .covering(address, |&(seq, base, size, id, prov)| {
                if address < base.saturating_add(size) {
                    f(seq, base, size, id, prov);
                }
            });
    }
}

/// Single active contiguous `UpdatePageMappingsX` sparse destination -> backing pool alias run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SparseAliasRun {
    /// Non-zero mapped byte length (typically a multiple of 64 KiB).
    pub(crate) byte_len: u64,
    /// Stable physical backing pool guest VA mapped at `dest_va`.
    pub(crate) backing_va: u64,
}

/// Raw entry captured from [`BufferAddressRegistry`] for immutable GPU snapshot construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RawBackingEntry {
    pub(crate) seq: u64,
    pub(crate) base: u64,
    pub(crate) size: u64,
    pub(crate) id: BufferId,
    pub(crate) is_uma_slab: bool,
    pub(crate) is_rebar_coherent: bool,
    pub(crate) rebar_gpu_bda: u64,
}

/// Raw placed-buffer logical extent captured from [`BufferAddressRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RawPlacedExtent {
    pub(crate) token: u64,
    pub(crate) base: u64,
    pub(crate) logical_size: u64,
}

/// Raw tracked `UpdatePageMappingsX` sparse alias run captured from [`BufferAddressRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RawSparseAlias {
    pub(crate) dest_va: u64,
    pub(crate) byte_len: u64,
    pub(crate) backing_va: u64,
}

/// Point-in-time raw snapshot of [`BufferAddressRegistry`] state for GPU VA table building.
pub(crate) struct RawVaRegistrySnapshot {
    pub(crate) mutation_gen: u64,
    pub(crate) entries: Vec<RawBackingEntry>,
    pub(crate) placed_extents: Vec<RawPlacedExtent>,
    pub(crate) sparse_aliases: Vec<RawSparseAlias>,
    pub(crate) backing_alias_resolver: Option<BackingAliasResolver>,
    pub(crate) telemetry: BufferAddressRegistryTelemetry,
}

/// Always-on fragmentation, churn, and residency telemetry for [`BufferAddressRegistry`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferAddressRegistryTelemetry {
    /// Distinct live [`BufferId`] handles currently tracked.
    pub live_id_count: usize,
    /// Total live backing VA range entries (`by_base` buckets + `large` list).
    pub live_entry_count: usize,
    /// Live entries exceeding `BUFFER_ADDR_LARGE_THRESHOLD` (16 MiB).
    pub large_entry_count: usize,
    /// Live placed-buffer logical extents currently tracked.
    pub live_placed_extent_count: usize,
    /// Live coalesced `UpdatePageMappingsX` sparse destination alias runs.
    pub active_sparse_alias_runs: usize,
    /// Cumulative backing-entry insertions (`insert` + `insert_uma_slab`).
    pub insert_count: u64,
    /// Cumulative backing-entry removals (`remove_by_id` removing at least one entry).
    pub remove_count: u64,
    /// Cumulative placed-extent insertions.
    pub placed_insert_count: u64,
    /// Cumulative placed-extent removals.
    pub placed_remove_count: u64,
    /// Cumulative `UpdatePageMappingsX` batches applied.
    pub page_mapping_batches: u64,
    /// Cumulative `UpdatePageMappingsX` map operations applied.
    pub page_mapping_map_ops: u64,
    /// Cumulative `UpdatePageMappingsX` unmap operations applied.
    pub page_mapping_unmap_ops: u64,
    /// Cumulative 64 KiB pages mapped or unmapped via `UpdatePageMappingsX`.
    pub page_mapping_remapped_pages: u64,
    /// Monotonic mutation generation incremented on every registry state change.
    pub mutation_generation: u64,
}

#[derive(Default)]
struct RegistryTelemetryCounters {
    insert_count: AtomicU64,
    remove_count: AtomicU64,
    placed_insert_count: AtomicU64,
    placed_remove_count: AtomicU64,
    page_mapping_batches: AtomicU64,
    page_mapping_map_ops: AtomicU64,
    page_mapping_unmap_ops: AtomicU64,
    page_mapping_remapped_pages: AtomicU64,
    mutation_gen: AtomicU64,
}

/// Punch out `[cut_start .. cut_end)` from a sorted, strictly non-overlapping `BTreeMap` of
/// `dest_va -> SparseAliasRun`, trimming or splitting overlapping runs as needed.
///
/// Returns the number of overlapping alias runs removed or split.
fn erase_sparse_alias_range(
    map: &mut BTreeMap<u64, SparseAliasRun>,
    cut_start: u64,
    cut_end: u64,
) -> usize {
    if cut_start >= cut_end || map.is_empty() {
        return 0;
    }
    let mut overlapping = Vec::new();
    // Include at most one predecessor whose interval may straddle `cut_start`.
    if let Some((&prev_start, &prev_run)) = map.range(..cut_start).next_back()
        && prev_start.saturating_add(prev_run.byte_len) > cut_start
    {
        overlapping.push((prev_start, prev_run));
    }
    for (&start, &run) in map.range(cut_start..cut_end) {
        overlapping.push((start, run));
    }
    let modified = overlapping.len();
    for (start, run) in overlapping {
        map.remove(&start);
        let end = start.saturating_add(run.byte_len);
        if start < cut_start {
            map.insert(
                start,
                SparseAliasRun {
                    byte_len: cut_start - start,
                    backing_va: run.backing_va,
                },
            );
        }
        if end > cut_end {
            let right_off = cut_end - start;
            if let Some(right_backing) = run.backing_va.checked_add(right_off) {
                map.insert(
                    cut_end,
                    SparseAliasRun {
                        byte_len: end - cut_end,
                        backing_va: right_backing,
                    },
                );
            }
        }
    }
    modified
}

/// Remove or split any alias runs whose backing interval `[backing_va .. backing_va + byte_len)`
/// overlaps `[cut_start .. cut_end)`, matching `BackingAliasTable::remove_backing_range` in
/// `nyxia-hle`.
///
/// Returns the number of overlapping alias runs removed or split.
fn erase_sparse_alias_backing_range(
    map: &mut BTreeMap<u64, SparseAliasRun>,
    cut_start: u64,
    cut_end: u64,
) -> usize {
    if cut_start >= cut_end || map.is_empty() {
        return 0;
    }
    let affected: Vec<(u64, SparseAliasRun)> = map
        .iter()
        .filter_map(|(&dest_start, &run)| {
            let b_start = run.backing_va;
            let b_end = b_start.saturating_add(run.byte_len);
            (b_start < cut_end && b_end > cut_start).then_some((dest_start, run))
        })
        .collect();
    let modified = affected.len();
    for (dest_start, run) in affected {
        map.remove(&dest_start);
        let b_start = run.backing_va;
        let b_end = b_start.saturating_add(run.byte_len);
        let ov_start = b_start.max(cut_start);
        let ov_end = b_end.min(cut_end);
        if ov_start > b_start {
            map.insert(
                dest_start,
                SparseAliasRun {
                    byte_len: ov_start - b_start,
                    backing_va: b_start,
                },
            );
        }
        if ov_end < b_end {
            let right_off = ov_end - b_start;
            if let Some(right_dest) = dest_start.checked_add(right_off) {
                map.insert(
                    right_dest,
                    SparseAliasRun {
                        byte_len: b_end - ov_end,
                        backing_va: ov_end,
                    },
                );
            }
        }
    }
    modified
}

/// Insert `[dest_va .. dest_va + byte_len) -> backing_va` into `map`, overwriting any overlapping
/// sparse aliases and coalescing with immediately adjacent contiguous backing runs.
fn insert_sparse_alias_run(
    map: &mut BTreeMap<u64, SparseAliasRun>,
    mut dest_va: u64,
    mut byte_len: u64,
    mut backing_va: u64,
) {
    if dest_va == 0 || backing_va == 0 || byte_len == 0 {
        return;
    }
    let Some(dest_end) = dest_va.checked_add(byte_len) else {
        return;
    };
    if backing_va.checked_add(byte_len).is_none() {
        return;
    }
    erase_sparse_alias_range(map, dest_va, dest_end);
    // Coalesce with immediate predecessor if both guest VA and backing VA are contiguous.
    if let Some((&prev_start, &prev_run)) = map.range(..dest_va).next_back()
        && prev_start.checked_add(prev_run.byte_len) == Some(dest_va)
        && prev_run.backing_va.checked_add(prev_run.byte_len) == Some(backing_va)
        && let Some(merged_len) = prev_run.byte_len.checked_add(byte_len)
    {
        map.remove(&prev_start);
        dest_va = prev_start;
        backing_va = prev_run.backing_va;
        byte_len = merged_len;
    }
    // Coalesce with immediate successor if both guest VA and backing VA are contiguous.
    if let Some(cur_end) = dest_va.checked_add(byte_len)
        && let Some(&next_run) = map.get(&cur_end)
        && backing_va.checked_add(byte_len) == Some(next_run.backing_va)
        && let Some(merged_len) = byte_len.checked_add(next_run.byte_len)
    {
        map.remove(&cur_end);
        byte_len = merged_len;
    }
    map.insert(
        dest_va,
        SparseAliasRun {
            byte_len,
            backing_va,
        },
    );
}

/// Weakly-registered eviction target notified whenever a `BufferId` is removed from
/// [`BufferAddressRegistry`] (`#1046`).
pub(crate) trait ShadowEvictTarget: Send + Sync {
    /// Evict any live shadow arena entry associated with `slab_id`.
    fn evict_slab(&self, slab_id: BufferId);
}

/// Resolved host-address and metadata tuple returned by
/// [`BufferAddressRegistry::resolve_xbox_buffer_view_fast`].
pub(crate) struct ResolvedXboxBufferView {
    pub(crate) slab_id: BufferId,
    pub(crate) slab_offset: u64,
    pub(crate) host_addr: u64,
    pub(crate) rem: u64,
    pub(crate) placed_rem: Option<u64>,
}

/// Registry of live buffer GPU virtual address ranges for `IASetVertexBuffers`,
/// `IASetIndexBuffer`, `Set*Root*View`, and GPU-readable VA->BDA table snapshots.
#[derive(Default)]
pub struct BufferAddressRegistry {
    entries: RwLock<BufferAddressRegistryInner>,
    placed_extents: RwLock<PlacedBufferExtentInner>,
    /// Lock-free emptiness hint for `placed_extents` (true whenever `by_token` is non-empty).
    has_placed_extents: AtomicBool,
    sparse_aliases: RwLock<BTreeMap<u64, SparseAliasRun>>,
    /// Lock-free emptiness hint for `sparse_aliases` (true whenever the map is non-empty).
    has_sparse_aliases: AtomicBool,
    backing_alias_resolver: Option<BackingAliasResolver>,
    telemetry: RegistryTelemetryCounters,
    shadow_evict_hooks: RwLock<Vec<Weak<dyn ShadowEvictTarget>>>,
}

impl BufferAddressRegistry {
    /// Construct a new [`BufferAddressRegistry`] with an optional live `UpdatePageMappingsX`
    /// backing-VA alias resolver.
    pub fn with_backing_alias_resolver(
        backing_alias_resolver: Option<BackingAliasResolver>,
    ) -> Self {
        Self {
            entries: RwLock::new(BufferAddressRegistryInner::default()),
            placed_extents: RwLock::new(PlacedBufferExtentInner::default()),
            has_placed_extents: AtomicBool::new(false),
            sparse_aliases: RwLock::new(BTreeMap::new()),
            has_sparse_aliases: AtomicBool::new(false),
            backing_alias_resolver,
            telemetry: RegistryTelemetryCounters::default(),
            shadow_evict_hooks: RwLock::new(Vec::new()),
        }
    }

    /// Attach a weak shadow-arena eviction hook notified on every [`Self::remove_by_id`] call
    /// (strictly after `self.entries` write lock is released).
    pub(crate) fn attach_shadow_evict_hook(&self, target: Weak<dyn ShadowEvictTarget>) {
        let mut hooks = self
            .shadow_evict_hooks
            .write()
            .unwrap_or_else(|p| p.into_inner());
        hooks.retain(|w| w.strong_count() > 0);
        if !hooks.iter().any(|w| Weak::ptr_eq(w, &target)) {
            hooks.push(target);
        }
    }

    pub(crate) fn notify_shadow_evict(&self, id: BufferId) {
        let live: Vec<Arc<dyn ShadowEvictTarget>> = {
            let hooks = self
                .shadow_evict_hooks
                .read()
                .unwrap_or_else(|p| p.into_inner());
            if hooks.is_empty() {
                return;
            }
            hooks.iter().filter_map(Weak::upgrade).collect()
        };
        for target in live {
            target.evict_slab(id);
        }
    }

    /// Translate `[address .. address + min_span)` through the live `UpdatePageMappingsX`
    /// backing-alias resolver before consulting `self.entries`:
    /// - `ContiguousBacking { backing_va }`: resolve against `backing_va` in the stable backing
    ///   pool so remapping `dest_va` from `backing_A` to `backing_B` immediately resolves to
    ///   `backing_B` with zero stale cache hits.
    /// - `NotAliased` / `NonContiguousOrUnmapped`: resolve against `address` directly (matching
    ///   static entries or transient-pinned `GuestVaSync` fallback buffers).
    #[inline]
    pub(crate) fn translate_lookup_va(&self, address: u64, min_span: u64) -> u64 {
        if address == 0 {
            return 0;
        }
        let Some(resolver) = self.backing_alias_resolver.as_ref() else {
            return address;
        };
        match resolver(address, min_span.max(1)) {
            BackingAlias::ContiguousBacking { backing_va } => backing_va,
            BackingAlias::NotAliased | BackingAlias::NonContiguousOrUnmapped => address,
        }
    }

    /// Register a logically bounded buffer's `(gpu_address, size, id)` (`is_uma_slab = false`).
    pub fn insert(&self, address: u64, size: u64, id: BufferId) {
        self.insert_with_provenance(address, size, id, BackingProvenance::BOUNDED);
    }

    /// Register an auto-imported UMA slab or `GuestVaSync` fallback buffer (`is_uma_slab = true`).
    ///
    /// Used exclusively by [`UmaAutoImporter`] so root-descriptor provenance can distinguish
    /// unclamped UMA slab remainders from logically bounded committed/placed/inline buffers.
    pub fn insert_uma_slab(&self, address: u64, size: u64, id: BufferId) {
        self.insert_with_provenance(address, size, id, BackingProvenance::UMA_SLAB);
    }

    /// Register a pre-allocated ReBAR-coherent slab `(base_va, size, id, gpu_bda)`
    /// (`is_uma_slab = false, is_rebar_coherent = true`).
    ///
    /// Returns `true` when a new registration (or replacement of a mismatched entry for `id`) was
    /// recorded, or `false` when an identical live ReBAR entry already existed or the arguments
    /// were invalid. Never marks the entry as owned by `UmaAutoImporter` or `ShadowArena`.
    pub fn insert_rebar_slab(&self, base_va: u64, size: u64, id: BufferId, gpu_bda: u64) -> bool {
        if base_va == 0 || size == 0 || gpu_bda == 0 {
            return false;
        }
        if base_va.checked_add(size).is_none() || gpu_bda.checked_add(size).is_none() {
            return false;
        }
        let mut inner = self.entries.write().unwrap_or_else(|p| p.into_inner());
        if let Some(locations) = inner.by_id.get(&id).cloned() {
            let mut exact_match = false;
            for (loc_base, is_large) in &locations {
                if *is_large {
                    for &(_, lbase, lsize, entry_id, prov) in &inner.large {
                        if entry_id == id
                            && lbase == *loc_base
                            && lbase == base_va
                            && lsize == size
                            && prov.is_rebar_coherent
                            && !prov.is_uma_slab
                            && prov.rebar_gpu_bda == gpu_bda
                        {
                            exact_match = true;
                        }
                    }
                } else if let Some(bucket) = inner.by_base.get(loc_base) {
                    for &(_, bsize, entry_id, prov) in bucket {
                        if entry_id == id
                            && *loc_base == base_va
                            && bsize == size
                            && prov.is_rebar_coherent
                            && !prov.is_uma_slab
                            && prov.rebar_gpu_bda == gpu_bda
                        {
                            exact_match = true;
                        }
                    }
                }
            }
            if exact_match && locations.len() == 1 {
                return false;
            }
            // Replace stale entry for the same recycled/updated `BufferId`.
            inner.by_id.remove(&id);
            let mut had_large = false;
            for (old_base, is_large) in locations {
                if is_large {
                    had_large = true;
                } else if let Some(bucket) = inner.by_base.get_mut(&old_base) {
                    bucket.retain(|&(_, _, entry_id, _)| entry_id != id);
                    if bucket.is_empty() {
                        inner.by_base.remove(&old_base);
                    }
                }
            }
            if had_large {
                inner.large.retain(|&(_, _, _, entry_id, _)| entry_id != id);
            }
            if inner.by_base.is_empty() {
                inner.small_max_size = 0;
            }
        }
        inner.next_seq = inner.next_seq.wrapping_add(1);
        let seq = inner.next_seq;
        let prov = BackingProvenance::rebar(gpu_bda);
        let is_large = size > BUFFER_ADDR_LARGE_THRESHOLD;
        if is_large {
            inner.large.push((seq, base_va, size, id, prov));
        } else {
            if size > inner.small_max_size {
                inner.small_max_size = size;
            }
            inner
                .by_base
                .entry(base_va)
                .or_default()
                .push((seq, size, id, prov));
        }
        inner.by_id.entry(id).or_default().push((base_va, is_large));
        self.telemetry.insert_count.fetch_add(1, Ordering::Relaxed);
        self.telemetry.mutation_gen.fetch_add(1, Ordering::Release);
        true
    }

    fn insert_with_provenance(
        &self,
        address: u64,
        size: u64,
        id: BufferId,
        prov: BackingProvenance,
    ) {
        if address == 0 || size == 0 {
            return;
        }
        let mut inner = self.entries.write().unwrap_or_else(|p| p.into_inner());
        inner.next_seq = inner.next_seq.wrapping_add(1);
        let seq = inner.next_seq;
        let is_large = size > BUFFER_ADDR_LARGE_THRESHOLD;
        if is_large {
            inner.large.push((seq, address, size, id, prov));
        } else {
            if size > inner.small_max_size {
                inner.small_max_size = size;
            }
            inner
                .by_base
                .entry(address)
                .or_default()
                .push((seq, size, id, prov));
        }
        inner.by_id.entry(id).or_default().push((address, is_large));
        self.telemetry.insert_count.fetch_add(1, Ordering::Relaxed);
        self.telemetry.mutation_gen.fetch_add(1, Ordering::Release);
    }

    /// Remove all registered VA entries referencing `id` without invoking shadow-eviction hooks.
    ///
    /// Callers holding an outer lock (such as `UmaAutoImporter::imported_regions`) call this under
    /// the lock and invoke [`Self::notify_shadow_evict`] strictly after dropping it.
    pub(crate) fn remove_entries_by_id(&self, id: BufferId) -> bool {
        let mut inner = self.entries.write().unwrap_or_else(|p| p.into_inner());
        if let Some(locations) = inner.by_id.remove(&id) {
            let removed_count = locations.len() as u64;
            let mut had_large = false;
            for (base, is_large) in locations {
                if is_large {
                    had_large = true;
                } else if let Some(bucket) = inner.by_base.get_mut(&base) {
                    bucket.retain(|&(_, _, entry_id, _)| entry_id != id);
                    if bucket.is_empty() {
                        inner.by_base.remove(&base);
                    }
                }
            }
            if had_large {
                inner.large.retain(|&(_, _, _, entry_id, _)| entry_id != id);
            }
            if inner.by_base.is_empty() {
                inner.small_max_size = 0;
            }
            self.telemetry
                .remove_count
                .fetch_add(removed_count.max(1), Ordering::Relaxed);
            self.telemetry.mutation_gen.fetch_add(1, Ordering::Release);
            true
        } else {
            false
        }
    }

    /// Remove all registered VA entries referencing `id`.
    ///
    /// Called on `ID3D12Resource::Release` and when evicting an auto-imported UMA slab so no
    /// stale `BufferId` remains resolvable after `destroy_buffer(id)`. Also notifies any attached
    /// `ShadowEvictTarget` strictly after releasing `self.entries` so shadow entries are evicted
    /// without lock-order inversion.
    pub fn remove_by_id(&self, id: BufferId) {
        if self.remove_entries_by_id(id) {
            self.notify_shadow_evict(id);
        }
    }

    /// Record a validated batch of applied `UpdatePageMappingsX` map/unmap operations so GPU
    /// VA->BDA table snapshots split non-contiguous sparse remaps cleanly at their backing runs
    /// and expose fragmentation telemetry.
    pub fn apply_page_mapping_ops(&self, ops: &[XboxPageMappingOp]) {
        if ops.is_empty() {
            return;
        }
        const PAGE_SIZE: u64 = 64 * 1024;
        let mut map_ops = 0u64;
        let mut unmap_ops = 0u64;
        let mut remapped_pages = 0u64;
        let mut aliases = self
            .sparse_aliases
            .write()
            .unwrap_or_else(|p| p.into_inner());
        for &op in ops {
            match op {
                XboxPageMappingOp::Map {
                    dest_va,
                    backing_va,
                    byte_len,
                } => {
                    if byte_len == 0 {
                        continue;
                    }
                    // Clear any existing alias whose backing range overlaps the newly mapped
                    // destination range, matching `BackingAliasTable::remove_backing_range` in
                    // `nyxia-hle` so remapping over a former backing range cannot leave stale
                    // aliases pointing at it.
                    if dest_va != 0
                        && backing_va != 0
                        && backing_va.checked_add(byte_len).is_some()
                        && let Some(end) = dest_va.checked_add(byte_len)
                    {
                        erase_sparse_alias_backing_range(&mut aliases, dest_va, end);
                        insert_sparse_alias_run(&mut aliases, dest_va, byte_len, backing_va);
                    }
                    map_ops = map_ops.saturating_add(1);
                    remapped_pages = remapped_pages.saturating_add(byte_len.div_ceil(PAGE_SIZE));
                }
                XboxPageMappingOp::Unmap { dest_va, byte_len } => {
                    if byte_len == 0 {
                        continue;
                    }
                    if let Some(end) = dest_va.checked_add(byte_len) {
                        erase_sparse_alias_range(&mut aliases, dest_va, end);
                        erase_sparse_alias_backing_range(&mut aliases, dest_va, end);
                    }
                    unmap_ops = unmap_ops.saturating_add(1);
                    remapped_pages = remapped_pages.saturating_add(byte_len.div_ceil(PAGE_SIZE));
                }
            }
        }
        if map_ops > 0 || unmap_ops > 0 {
            self.has_sparse_aliases
                .store(!aliases.is_empty(), Ordering::Release);
            self.telemetry
                .page_mapping_batches
                .fetch_add(1, Ordering::Relaxed);
            self.telemetry
                .page_mapping_map_ops
                .fetch_add(map_ops, Ordering::Relaxed);
            self.telemetry
                .page_mapping_unmap_ops
                .fetch_add(unmap_ops, Ordering::Relaxed);
            self.telemetry
                .page_mapping_remapped_pages
                .fetch_add(remapped_pages, Ordering::Relaxed);
            // Bump `mutation_gen` while still holding `sparse_aliases` write lock so
            // `snapshot_raw_state` (which acquires all three read locks in canonical order)
            // always observes an exact linearizable generation.
            self.telemetry.mutation_gen.fetch_add(1, Ordering::Release);
        }
    }

    /// Clear or split any tracked `UpdatePageMappingsX` sparse alias runs whose destination
    /// interval `[dest_va .. dest_va + byte_len)` OR backing interval
    /// `[backing_va .. backing_va + byte_len)` overlaps any half-open `[start .. end)` range in
    /// `ranges`, matching `BackingAliasTable::clear_range` in `nyxia-hle`.
    ///
    /// Increments `mutation_gen` while still holding the `sparse_aliases` write lock whenever at
    /// least one alias run is removed or split. Returns the number of modified alias runs.
    pub(crate) fn clear_sparse_aliases_for_ranges(&self, ranges: &[(u64, u64)]) -> usize {
        if !self.has_sparse_aliases.load(Ordering::Acquire)
            || !ranges.iter().any(|&(start, end)| start < end)
        {
            return 0;
        }
        let mut aliases = self
            .sparse_aliases
            .write()
            .unwrap_or_else(|p| p.into_inner());
        if aliases.is_empty() {
            self.has_sparse_aliases.store(false, Ordering::Release);
            return 0;
        }
        let mut modified = 0usize;
        for &(start, end) in ranges {
            if start >= end {
                continue;
            }
            modified = modified.saturating_add(erase_sparse_alias_range(&mut aliases, start, end));
            modified =
                modified.saturating_add(erase_sparse_alias_backing_range(&mut aliases, start, end));
        }
        if modified > 0 {
            self.has_sparse_aliases
                .store(!aliases.is_empty(), Ordering::Release);
            // Bump `mutation_gen` while still holding `sparse_aliases` write lock so
            // `snapshot_raw_state` (which acquires all three read locks in canonical order)
            // always observes an exact linearizable generation.
            self.telemetry.mutation_gen.fetch_add(1, Ordering::Release);
        }
        modified
    }

    /// Monotonic mutation generation incremented on every backing entry, placed extent, or
    /// `UpdatePageMappingsX` sparse alias change.
    #[must_use]
    pub fn mutation_generation(&self) -> u64 {
        self.telemetry.mutation_gen.load(Ordering::Acquire)
    }

    /// Number of distinct live `BufferId`s currently tracked.
    #[must_use]
    pub fn live_id_count(&self) -> usize {
        self.entries
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .by_id
            .len()
    }

    /// Number of live backing VA entries (`by_base` buckets + `large` entries) currently tracked.
    #[must_use]
    pub fn live_entry_count(&self) -> usize {
        let inner = self.entries.read().unwrap_or_else(|p| p.into_inner());
        inner.by_base.values().map(Vec::len).sum::<usize>() + inner.large.len()
    }

    /// Number of live backing VA entries exceeding `BUFFER_ADDR_LARGE_THRESHOLD` (16 MiB).
    #[must_use]
    pub fn large_entry_count(&self) -> usize {
        self.entries
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .large
            .len()
    }

    /// Number of active coalesced `UpdatePageMappingsX` sparse destination alias runs.
    #[must_use]
    pub fn active_sparse_alias_count(&self) -> usize {
        if !self.has_sparse_aliases.load(Ordering::Acquire) {
            return 0;
        }
        self.sparse_aliases
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .len()
    }

    /// Point-in-time snapshot of live counts, churn, and `UpdatePageMappingsX` telemetry.
    #[must_use]
    pub fn telemetry_snapshot(&self) -> BufferAddressRegistryTelemetry {
        let (live_id_count, live_entry_count, large_entry_count) = {
            let inner = self.entries.read().unwrap_or_else(|p| p.into_inner());
            let entries = inner.by_base.values().map(Vec::len).sum::<usize>() + inner.large.len();
            (inner.by_id.len(), entries, inner.large.len())
        };
        let live_placed_extent_count = self
            .placed_extents
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .by_token
            .len();
        let active_sparse_alias_runs = self
            .sparse_aliases
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .len();
        BufferAddressRegistryTelemetry {
            live_id_count,
            live_entry_count,
            large_entry_count,
            live_placed_extent_count,
            active_sparse_alias_runs,
            insert_count: self.telemetry.insert_count.load(Ordering::Relaxed),
            remove_count: self.telemetry.remove_count.load(Ordering::Relaxed),
            placed_insert_count: self.telemetry.placed_insert_count.load(Ordering::Relaxed),
            placed_remove_count: self.telemetry.placed_remove_count.load(Ordering::Relaxed),
            page_mapping_batches: self.telemetry.page_mapping_batches.load(Ordering::Relaxed),
            page_mapping_map_ops: self.telemetry.page_mapping_map_ops.load(Ordering::Relaxed),
            page_mapping_unmap_ops: self
                .telemetry
                .page_mapping_unmap_ops
                .load(Ordering::Relaxed),
            page_mapping_remapped_pages: self
                .telemetry
                .page_mapping_remapped_pages
                .load(Ordering::Relaxed),
            mutation_generation: self.telemetry.mutation_gen.load(Ordering::Acquire),
        }
    }

    /// Capture an atomic, linearizable point-in-time raw copy of backing entries, placed extents,
    /// and tracked sparse aliases by acquiring all three read locks in canonical order
    /// (`entries` -> `placed_extents` -> `sparse_aliases`). All mutators bump `mutation_gen`
    /// while holding their write lock, so concurrent updates can never produce a torn
    /// mixed-generation snapshot. All locks are released before calling `HostGpu`.
    pub(crate) fn snapshot_raw_state(&self) -> RawVaRegistrySnapshot {
        let entries_guard = self.entries.read().unwrap_or_else(|p| p.into_inner());
        let placed_guard = self
            .placed_extents
            .read()
            .unwrap_or_else(|p| p.into_inner());
        let aliases_guard = self
            .sparse_aliases
            .read()
            .unwrap_or_else(|p| p.into_inner());
        let mutation_gen = self.telemetry.mutation_gen.load(Ordering::Acquire);

        let total_entries =
            entries_guard.by_base.values().map(Vec::len).sum::<usize>() + entries_guard.large.len();
        let mut entries = Vec::with_capacity(total_entries);
        for (&base, bucket) in &entries_guard.by_base {
            for &(seq, size, id, prov) in bucket {
                entries.push(RawBackingEntry {
                    seq,
                    base,
                    size,
                    id,
                    is_uma_slab: prov.is_uma_slab,
                    is_rebar_coherent: prov.is_rebar_coherent,
                    rebar_gpu_bda: prov.rebar_gpu_bda,
                });
            }
        }
        for &(seq, base, size, id, prov) in &entries_guard.large {
            entries.push(RawBackingEntry {
                seq,
                base,
                size,
                id,
                is_uma_slab: prov.is_uma_slab,
                is_rebar_coherent: prov.is_rebar_coherent,
                rebar_gpu_bda: prov.rebar_gpu_bda,
            });
        }
        let live_id_count = entries_guard.by_id.len();
        let large_entry_count = entries_guard.large.len();

        let total_placed =
            placed_guard.by_base.values().map(Vec::len).sum::<usize>() + placed_guard.large.len();
        let mut placed_extents = Vec::with_capacity(total_placed);
        for (&base, bucket) in &placed_guard.by_base {
            for &(token, logical_size) in bucket {
                placed_extents.push(RawPlacedExtent {
                    token,
                    base,
                    logical_size,
                });
            }
        }
        for &(token, base, logical_size) in &placed_guard.large {
            placed_extents.push(RawPlacedExtent {
                token,
                base,
                logical_size,
            });
        }

        let sparse_aliases = aliases_guard
            .iter()
            .map(|(&dest_va, run)| RawSparseAlias {
                dest_va,
                byte_len: run.byte_len,
                backing_va: run.backing_va,
            })
            .collect::<Vec<_>>();

        let telemetry = BufferAddressRegistryTelemetry {
            live_id_count,
            live_entry_count: entries.len(),
            large_entry_count,
            live_placed_extent_count: placed_extents.len(),
            active_sparse_alias_runs: sparse_aliases.len(),
            insert_count: self.telemetry.insert_count.load(Ordering::Relaxed),
            remove_count: self.telemetry.remove_count.load(Ordering::Relaxed),
            placed_insert_count: self.telemetry.placed_insert_count.load(Ordering::Relaxed),
            placed_remove_count: self.telemetry.placed_remove_count.load(Ordering::Relaxed),
            page_mapping_batches: self.telemetry.page_mapping_batches.load(Ordering::Relaxed),
            page_mapping_map_ops: self.telemetry.page_mapping_map_ops.load(Ordering::Relaxed),
            page_mapping_unmap_ops: self
                .telemetry
                .page_mapping_unmap_ops
                .load(Ordering::Relaxed),
            page_mapping_remapped_pages: self
                .telemetry
                .page_mapping_remapped_pages
                .load(Ordering::Relaxed),
            mutation_generation: mutation_gen,
        };
        drop(aliases_guard);
        drop(placed_guard);
        drop(entries_guard);

        RawVaRegistrySnapshot {
            mutation_gen,
            entries,
            placed_extents,
            sparse_aliases,
            backing_alias_resolver: self.backing_alias_resolver.clone(),
            telemetry,
        }
    }

    pub(super) fn resolve_raw_with_full_provenance(
        &self,
        address: u64,
    ) -> Option<(BufferId, u64, u64, BackingProvenance)> {
        let inner = self.entries.read().unwrap_or_else(|p| p.into_inner());
        let mut best: Option<(u64, BufferId, u64, u64, BackingProvenance)> = None;
        inner.for_each_covering(address, |seq, base, size, id, prov| {
            if best.is_none_or(|(best_seq, _, _, _, _)| seq > best_seq) {
                let offset = address - base;
                best = Some((seq, id, offset, size - offset, prov));
            }
        });
        best.map(|(_, id, offset, rem, prov)| (id, offset, rem, prov))
    }

    pub(super) fn resolve_raw_with_provenance(
        &self,
        address: u64,
    ) -> Option<(BufferId, u64, u64, bool)> {
        self.resolve_raw_with_full_provenance(address)
            .map(|(id, offset, rem, prov)| (id, offset, rem, prov.is_uma_slab))
    }

    /// Look up the newest live backing entry registered for `id` (O(1) in the common case).
    pub(crate) fn lookup_backing_by_id(&self, id: BufferId) -> Option<RawBackingEntry> {
        let inner = self.entries.read().unwrap_or_else(|p| p.into_inner());
        let locations = inner.by_id.get(&id)?;
        let mut best: Option<RawBackingEntry> = None;
        for &(base, is_large) in locations {
            if is_large {
                for &(seq, lbase, size, entry_id, prov) in &inner.large {
                    if entry_id == id && lbase == base && best.is_none_or(|prev| seq > prev.seq) {
                        best = Some(RawBackingEntry {
                            seq,
                            base: lbase,
                            size,
                            id: entry_id,
                            is_uma_slab: prov.is_uma_slab,
                            is_rebar_coherent: prov.is_rebar_coherent,
                            rebar_gpu_bda: prov.rebar_gpu_bda,
                        });
                    }
                }
            } else if let Some(bucket) = inner.by_base.get(&base) {
                for &(seq, size, entry_id, prov) in bucket {
                    if entry_id == id && best.is_none_or(|prev| seq > prev.seq) {
                        best = Some(RawBackingEntry {
                            seq,
                            base,
                            size,
                            id: entry_id,
                            is_uma_slab: prov.is_uma_slab,
                            is_rebar_coherent: prov.is_rebar_coherent,
                            rebar_gpu_bda: prov.rebar_gpu_bda,
                        });
                    }
                }
            }
        }
        best
    }

    /// Return `true` when the newest live backing entry covering `va` is a ReBAR-coherent slab.
    #[must_use]
    pub fn is_rebar_va(&self, va: u64) -> bool {
        if va == 0 {
            return false;
        }
        let effective = self.translate_lookup_va(va, 1);
        self.resolve_raw_with_full_provenance(effective)
            .is_some_and(|(_, _, _, prov)| prov.is_rebar_coherent)
    }

    /// Return `true` when `id` currently maps to a ReBAR-coherent slab entry.
    #[must_use]
    pub fn is_rebar_buffer(&self, id: BufferId) -> bool {
        self.lookup_backing_by_id(id)
            .is_some_and(|entry| entry.is_rebar_coherent)
    }

    /// Return all live ReBAR-coherent backing entries covering `va` (used for stale eviction
    /// checks when `rebar_resolver` stops reporting a slab).
    pub(super) fn rebar_entries_covering(&self, va: u64) -> Vec<RawBackingEntry> {
        let inner = self.entries.read().unwrap_or_else(|p| p.into_inner());
        let mut out = Vec::new();
        inner.for_each_covering(va, |seq, base, size, id, prov| {
            if prov.is_rebar_coherent {
                out.push(RawBackingEntry {
                    seq,
                    base,
                    size,
                    id,
                    is_uma_slab: prov.is_uma_slab,
                    is_rebar_coherent: true,
                    rebar_gpu_bda: prov.rebar_gpu_bda,
                });
            }
        });
        out
    }

    pub(super) fn resolve_raw(&self, address: u64) -> Option<(BufferId, u64, u64)> {
        self.resolve_raw_with_provenance(address)
            .map(|(id, offset, rem, _)| (id, offset, rem))
    }

    pub(super) fn resolve_covering_raw(
        &self,
        address: u64,
        min_span: u64,
    ) -> Option<(BufferId, u64, u64)> {
        let inner = self.entries.read().unwrap_or_else(|p| p.into_inner());
        let mut best: Option<(u64, BufferId, u64, u64)> = None;
        inner.for_each_covering(address, |seq, base, size, id, _| {
            let offset = address - base;
            let rem = size - offset;
            if rem >= min_span && best.is_none_or(|(best_seq, _, _, _)| seq > best_seq) {
                best = Some((seq, id, offset, rem));
            }
        });
        best.map(|(_, id, offset, rem)| (id, offset, rem))
    }

    pub(super) fn resolve_host_address_raw_with_full_provenance(
        &self,
        host: &dyn HostGpu,
        gpu_va: u64,
    ) -> Option<(BufferId, u64, u64, BackingProvenance)> {
        let (buf_id, offset, rem, prov) = self.resolve_raw_with_full_provenance(gpu_va)?;
        let base = if prov.is_rebar_coherent && prov.rebar_gpu_bda != 0 {
            prov.rebar_gpu_bda
        } else {
            host.buffer_address(buf_id).ok().filter(|&b| b != 0)?
        };
        base.checked_add(offset)
            .map(|addr| (buf_id, addr, rem, prov))
    }

    pub(super) fn resolve_host_address_covering_raw_with_full_provenance(
        &self,
        host: &dyn HostGpu,
        gpu_va: u64,
        min_span: u64,
    ) -> Option<(BufferId, u64, u64, BackingProvenance)> {
        let inner = self.entries.read().unwrap_or_else(|p| p.into_inner());
        let mut best: Option<(u64, BufferId, u64, u64, BackingProvenance)> = None;
        inner.for_each_covering(gpu_va, |seq, base, size, id, prov| {
            if best.is_some_and(|(best_seq, _, _, _, _)| seq <= best_seq) {
                return;
            }
            let offset = gpu_va - base;
            let rem = size - offset;
            if rem >= min_span {
                let host_base = if prov.is_rebar_coherent && prov.rebar_gpu_bda != 0 {
                    Some(prov.rebar_gpu_bda)
                } else {
                    host.buffer_address(id).ok().filter(|&b| b != 0)
                };
                if let Some(host_base) = host_base
                    && let Some(addr) = host_base.checked_add(offset)
                {
                    best = Some((seq, id, addr, rem, prov));
                }
            }
        });
        best.map(|(_, id, addr, rem, prov)| (id, addr, rem, prov))
    }

    pub(super) fn resolve_host_address_raw_with_provenance(
        &self,
        host: &dyn HostGpu,
        gpu_va: u64,
    ) -> Option<(BufferId, u64, u64, bool)> {
        self.resolve_host_address_raw_with_full_provenance(host, gpu_va)
            .map(|(id, addr, rem, prov)| (id, addr, rem, prov.is_uma_slab))
    }

    pub(super) fn resolve_host_address_covering_raw_with_provenance(
        &self,
        host: &dyn HostGpu,
        gpu_va: u64,
        min_span: u64,
    ) -> Option<(BufferId, u64, u64, bool)> {
        self.resolve_host_address_covering_raw_with_full_provenance(host, gpu_va, min_span)
            .map(|(id, addr, rem, prov)| (id, addr, rem, prov.is_uma_slab))
    }

    /// Resolve a GPU virtual address to `(BufferId, offset, remaining_size)`.
    pub fn resolve(&self, address: u64) -> Option<(BufferId, u64, u64)> {
        let effective = self.translate_lookup_va(address, 1);
        self.resolve_raw(effective)
    }

    /// Resolve a GPU virtual address to `(BufferId, offset, remaining_size)`, preferring the
    /// newest entry whose `remaining_size >= min_span`.
    pub fn resolve_covering(&self, address: u64, min_span: u64) -> Option<(BufferId, u64, u64)> {
        let effective = self.translate_lookup_va(address, min_span);
        self.resolve_covering_raw(effective, min_span)
    }

    /// Resolve a guest GPU virtual address to `(BufferId, host_addr, remaining_size, is_uma_slab)`.
    pub fn resolve_host_address_with_provenance(
        &self,
        host: &dyn HostGpu,
        gpu_va: u64,
    ) -> Option<(BufferId, u64, u64, bool)> {
        let effective = self.translate_lookup_va(gpu_va, 1);
        self.resolve_host_address_raw_with_provenance(host, effective)
    }

    /// Resolve a guest GPU virtual address to
    /// `(BufferId, host_addr, remaining_size, is_uma_slab, is_rebar_coherent)`.
    pub fn resolve_host_address_with_rebar_provenance(
        &self,
        host: &dyn HostGpu,
        gpu_va: u64,
    ) -> Option<(BufferId, u64, u64, bool, bool)> {
        let effective = self.translate_lookup_va(gpu_va, 1);
        self.resolve_host_address_raw_with_full_provenance(host, effective)
            .map(|(id, addr, rem, prov)| (id, addr, rem, prov.is_uma_slab, prov.is_rebar_coherent))
    }

    /// Resolve a guest GPU virtual address to its live host buffer device address and remaining
    /// byte count.
    ///
    /// Returns `None` if `gpu_va` is unregistered, the host reports an error or zero device
    /// address for the backing buffer, or `base + offset` overflows.
    pub fn resolve_host_address(&self, host: &dyn HostGpu, gpu_va: u64) -> Option<(u64, u64)> {
        self.resolve_host_address_with_provenance(host, gpu_va)
            .map(|(_, addr, rem, _)| (addr, rem))
    }

    /// Resolve a guest GPU virtual address to `(BufferId, host_addr, remaining_size, is_uma_slab)`,
    /// preferring the newest host-valid entry whose `remaining_size >= min_span`.
    pub fn resolve_host_address_covering_with_provenance(
        &self,
        host: &dyn HostGpu,
        gpu_va: u64,
        min_span: u64,
    ) -> Option<(BufferId, u64, u64, bool)> {
        let effective = self.translate_lookup_va(gpu_va, min_span);
        self.resolve_host_address_covering_raw_with_provenance(host, effective, min_span)
    }

    /// Resolve a guest GPU virtual address to
    /// `(BufferId, host_addr, remaining_size, is_uma_slab, is_rebar_coherent)`,
    /// preferring the newest host-valid entry whose `remaining_size >= min_span`.
    pub fn resolve_host_address_covering_with_rebar_provenance(
        &self,
        host: &dyn HostGpu,
        gpu_va: u64,
        min_span: u64,
    ) -> Option<(BufferId, u64, u64, bool, bool)> {
        let effective = self.translate_lookup_va(gpu_va, min_span);
        self.resolve_host_address_covering_raw_with_full_provenance(host, effective, min_span)
            .map(|(id, addr, rem, prov)| (id, addr, rem, prov.is_uma_slab, prov.is_rebar_coherent))
    }

    /// Resolve a guest GPU virtual address to its live host buffer device address and remaining
    /// byte count, preferring the newest entry whose `remaining_size >= min_span`.
    pub fn resolve_host_address_covering(
        &self,
        host: &dyn HostGpu,
        gpu_va: u64,
        min_span: u64,
    ) -> Option<(u64, u64)> {
        self.resolve_host_address_covering_with_provenance(host, gpu_va, min_span)
            .map(|(_, addr, rem, _)| (addr, rem))
    }

    /// Whether the newest live backing entry covering `gpu_va` (using the same LIFO and
    /// `UpdatePageMappingsX` backing-alias lookup rules as [`Self::resolve_placed_remaining`])
    /// is an unclamped UMA slab (`is_uma_slab && placed_rem.is_none()`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn resolve_is_unclamped_uma_slab(&self, gpu_va: u64) -> bool {
        if gpu_va == 0 || self.resolve_placed_remaining(gpu_va).is_some() {
            return false;
        }
        let effective = self.translate_lookup_va(gpu_va, 1);
        self.resolve_raw_with_provenance(effective)
            .is_some_and(|(_, _, _, is_uma_slab)| is_uma_slab)
    }

    /// Register a live placed buffer's logical `(base_va, logical_size)` span and return a unique
    /// token for exact removal on `ID3D12Resource::Release`.
    ///
    /// Returns `None` without inserting when `base == 0` or `logical_size == 0`.
    pub fn insert_placed_extent(&self, base: u64, logical_size: u64) -> Option<u64> {
        if base == 0 || logical_size == 0 {
            return None;
        }
        let mut inner = self
            .placed_extents
            .write()
            .unwrap_or_else(|p| p.into_inner());
        inner.next_token = inner.next_token.wrapping_add(1);
        if inner.next_token == 0 {
            inner.next_token = 1;
        }
        let token = inner.next_token;
        let is_large = logical_size > BUFFER_ADDR_LARGE_THRESHOLD;
        if is_large {
            inner.large.push((token, base, logical_size));
        } else {
            if logical_size > inner.small_max_size {
                inner.small_max_size = logical_size;
            }
            inner
                .by_base
                .entry(base)
                .or_default()
                .push((token, logical_size));
        }
        inner.by_token.insert(token, (base, is_large));
        self.has_placed_extents.store(true, Ordering::Release);
        self.telemetry
            .placed_insert_count
            .fetch_add(1, Ordering::Relaxed);
        self.telemetry.mutation_gen.fetch_add(1, Ordering::Release);
        Some(token)
    }

    /// Remove a previously registered placed-buffer logical extent by its registration `token`.
    pub fn remove_placed_extent(&self, token: u64) {
        let mut inner = self
            .placed_extents
            .write()
            .unwrap_or_else(|p| p.into_inner());
        let Some((base, is_large)) = inner.by_token.remove(&token) else {
            return;
        };
        if is_large {
            inner.large.retain(|&(entry_tok, _, _)| entry_tok != token);
        } else if let Some(bucket) = inner.by_base.get_mut(&base) {
            bucket.retain(|&(entry_tok, _)| entry_tok != token);
            if bucket.is_empty() {
                inner.by_base.remove(&base);
            }
            if inner.by_base.is_empty() {
                inner.small_max_size = 0;
            }
        }
        if inner.by_token.is_empty() {
            self.has_placed_extents.store(false, Ordering::Release);
        }
        self.telemetry
            .placed_remove_count
            .fetch_add(1, Ordering::Relaxed);
        self.telemetry.mutation_gen.fetch_add(1, Ordering::Release);
    }

    /// Return the remaining logical byte span (`logical_size - offset`) of the newest live placed
    /// buffer covering `gpu_va`, along with whether it matched via the `UpdatePageMappingsX`
    /// backing-alias leg (`true`) rather than directly on `gpu_va` (`false`).
    pub(crate) fn resolve_placed_remaining_with_source(&self, gpu_va: u64) -> Option<(u64, bool)> {
        self.placed_remaining(gpu_va).0
    }

    /// Return the remaining logical byte span (`logical_size - offset`) of the newest live placed
    /// buffer covering `gpu_va`, if any.
    ///
    /// Checks `gpu_va` directly first so sparse destination VAs match their own placed-buffer
    /// registration without aliasing; if no direct match exists and `backing_alias_resolver`
    /// translates `gpu_va` to a distinct backing VA, checks the translated VA as well.
    pub fn resolve_placed_remaining(&self, gpu_va: u64) -> Option<u64> {
        self.resolve_placed_remaining_with_source(gpu_va)
            .map(|(rem, _)| rem)
    }

    /// Fused steady-state lookup for Xbox buffer SRV/UAV creation: resolves placed remaining
    /// span, effective alias-translated VA, host device address, and backing `(slab_id, slab_offset)`
    /// in a single `entries` read lock (skipping `placed_extents` entirely when empty and avoiding
    /// duplicate `backing_alias_resolver` calls for non-aliased VAs).
    ///
    /// Returns `None` on a miss so callers fall back cleanly to
    /// `resolve_or_auto_import_host_address`.
    pub(crate) fn resolve_xbox_buffer_view_fast(
        &self,
        host: &dyn HostGpu,
        guest_va: u64,
        requested_size: u64,
    ) -> Option<ResolvedXboxBufferView> {
        if guest_va == 0 {
            return None;
        }
        let mut placed_rem: Option<u64> = None;
        let mut eff1_cached: Option<u64> = None;
        if self.has_placed_extents.load(Ordering::Acquire) {
            let direct = self
                .placed_extents
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .newest_and_longest(guest_va);
            if let Some((newest, _)) = direct {
                placed_rem = Some(newest);
            } else {
                let eff1 = self.translate_lookup_va(guest_va, 1);
                eff1_cached = Some(eff1);
                if eff1 != guest_va {
                    placed_rem = self
                        .placed_extents
                        .read()
                        .unwrap_or_else(|p| p.into_inner())
                        .newest_and_longest(eff1)
                        .map(|(newest, _)| newest);
                }
            }
        }
        let lookup_span = placed_rem
            .map_or(requested_size, |r| requested_size.min(r))
            .max(1);
        // A non-aliased size-1 lookup proves no larger span can be `ContiguousBacking`.
        let effective = match eff1_cached {
            Some(eff1) if eff1 == guest_va => guest_va,
            _ => self.translate_lookup_va(guest_va, lookup_span),
        };
        let inner = self.entries.read().unwrap_or_else(|p| p.into_inner());
        let mut best: Option<(u64, BufferId, u64, u64, u64)> = None;
        inner.for_each_covering(effective, |seq, base, size, id, prov| {
            if best.is_some_and(|(best_seq, ..)| seq <= best_seq) {
                return;
            }
            let offset = effective - base;
            let rem = size - offset;
            if rem >= lookup_span {
                let host_base = if prov.is_rebar_coherent && prov.rebar_gpu_bda != 0 {
                    Some(prov.rebar_gpu_bda)
                } else {
                    host.buffer_address(id).ok().filter(|&b| b != 0)
                };
                if let Some(host_base) = host_base
                    && let Some(host_addr) = host_base.checked_add(offset)
                {
                    best = Some((seq, id, offset, host_addr, rem));
                }
            }
        });
        drop(inner);
        let (_, slab_id, slab_offset, host_addr, rem) = best?;
        Some(ResolvedXboxBufferView {
            slab_id,
            slab_offset,
            host_addr,
            rem,
            placed_rem,
        })
    }

    /// Fused lookup for `Set*Root*View`: combines `placed_remaining` and
    /// `resolve_host_address_covering_with_rebar_provenance`, skipping `placed_extents` when empty
    /// and avoiding a second `backing_alias_resolver` round-trip for non-aliased VAs.
    pub(crate) fn resolve_root_descriptor_fast(
        &self,
        host: &dyn HostGpu,
        gpu_va: u64,
        default_min_span: u64,
    ) -> (
        Option<(u64, bool)>,
        Option<u64>,
        Option<(BufferId, u64, u64, bool, bool)>,
    ) {
        if gpu_va == 0 {
            return (None, None, None);
        }
        let mut placed_rem_src: Option<(u64, bool)> = None;
        let mut whole_placed: Option<u64> = None;
        let mut eff1_cached: Option<u64> = None;
        if self.has_placed_extents.load(Ordering::Acquire) {
            let direct = self
                .placed_extents
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .newest_and_longest(gpu_va);
            if let Some((newest, longest)) = direct {
                placed_rem_src = Some((newest, false));
                whole_placed = Some(longest);
            } else {
                let eff1 = self.translate_lookup_va(gpu_va, 1);
                eff1_cached = Some(eff1);
                if eff1 != gpu_va
                    && let Some((newest, longest)) = self
                        .placed_extents
                        .read()
                        .unwrap_or_else(|p| p.into_inner())
                        .newest_and_longest(eff1)
                {
                    placed_rem_src = Some((newest, true));
                    whole_placed = Some(longest);
                }
            }
        }
        let min_span = whole_placed.map_or(default_min_span, |r| r.max(1));
        // A non-aliased size-1 lookup proves no larger span can be `ContiguousBacking`.
        let effective = match eff1_cached {
            Some(eff1) if eff1 == gpu_va => gpu_va,
            _ => self.translate_lookup_va(gpu_va, min_span),
        };
        let covering = self
            .resolve_host_address_covering_raw_with_full_provenance(host, effective, min_span)
            .map(|(id, addr, rem, prov)| (id, addr, rem, prov.is_uma_slab, prov.is_rebar_coherent));
        (placed_rem_src, whole_placed, covering)
    }

    /// Return the remaining byte span (`dest_va + byte_len - gpu_va`) of the active coalesced
    /// `UpdatePageMappingsX` sparse destination alias run covering `gpu_va`, if any.
    pub fn resolve_sparse_alias_remaining(&self, gpu_va: u64) -> Option<u64> {
        if gpu_va == 0 || !self.has_sparse_aliases.load(Ordering::Acquire) {
            return None;
        }
        let map = self
            .sparse_aliases
            .read()
            .unwrap_or_else(|p| p.into_inner());
        let (&start, &run) = map.range(..=gpu_va).next_back()?;
        let end = start.checked_add(run.byte_len)?;
        (gpu_va < end).then(|| end - gpu_va)
    }

    /// Strictly non-blocking sparse-alias translation for Windows VEH shadow queries (`#1050`).
    ///
    /// Uses `sparse_aliases.try_read()` ONLY (never blocks and never invokes HLE callbacks):
    /// - `None` when the `sparse_aliases` lock is currently contended (or poisoned).
    /// - `Some(Some(backing_va))` when `va` falls inside an active `UpdatePageMappingsX` sparse
    ///   alias run, mapped to `run.backing_va + (va - run_start)`.
    /// - `Some(None)` when `va` is zero or not covered by any active sparse alias run.
    #[must_use]
    pub fn try_translate_lookup_va(&self, va: u64) -> Option<Option<u64>> {
        if va == 0 || !self.has_sparse_aliases.load(Ordering::Acquire) {
            return Some(None);
        }
        let Ok(map) = self.sparse_aliases.try_read() else {
            return None;
        };
        let Some((&start, &run)) = map.range(..=va).next_back() else {
            return Some(None);
        };
        let Some(end) = start.checked_add(run.byte_len) else {
            return Some(None);
        };
        if va < end {
            Some(run.backing_va.checked_add(va - start))
        } else {
            Some(None)
        }
    }

    /// Resolve a candidate 64-bit guest VA (either directly or through an active
    /// `UpdatePageMappingsX` sparse alias / `backing_alias_resolver`) to its covering backing
    /// `(BufferId, slab_offset)` strictly when the newest covering entry is a host-imported UMA
    /// slab (`is_uma_slab == true`) (`#1054`, `#1060`).
    ///
    /// Returns `None` for zero VAs, unmapped addresses, and non-UMA device-local buffers so
    /// VA-target scanning never allocates shadows for non-UMA or non-VA scalars.
    #[must_use]
    pub(crate) fn resolve_uma_slab_for_va(&self, va: u64) -> Option<(BufferId, u64)> {
        if va == 0 {
            return None;
        }
        let sparse_backing_va = if self.has_sparse_aliases.load(Ordering::Acquire) {
            let map = self
                .sparse_aliases
                .read()
                .unwrap_or_else(|p| p.into_inner());
            map.range(..=va).next_back().and_then(|(&start, &run)| {
                let end = start.checked_add(run.byte_len)?;
                (va < end)
                    .then(|| run.backing_va.checked_add(va - start))
                    .flatten()
            })
        } else {
            None
        };
        let effective = match sparse_backing_va {
            Some(backing_va) => backing_va,
            None => self.translate_lookup_va(va, 1),
        };
        let (buf_id, offset, _, is_uma_slab) = self.resolve_raw_with_provenance(effective)?;
        is_uma_slab.then_some((buf_id, offset))
    }

    /// Test helper holding the write lock on `sparse_aliases` to deterministically exercise
    /// VEH-safe lock-contention paths (`#1050`).
    #[cfg(test)]
    pub(crate) fn lock_sparse_aliases_write_for_test(&self) -> impl Drop + '_ {
        self.has_sparse_aliases.store(true, Ordering::Release);
        self.sparse_aliases
            .write()
            .unwrap_or_else(|p| p.into_inner())
    }

    /// Number of live placed-buffer logical extents currently tracked.
    #[must_use]
    pub fn live_placed_extent_count(&self) -> usize {
        if !self.has_placed_extents.load(Ordering::Acquire) {
            return 0;
        }
        self.placed_extents
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .by_token
            .len()
    }
}

/// Maximum default byte span of an Xbox UMA auto-import slab window (4 GiB).
///
/// Clamped at runtime in [`UmaAutoImporter::new`] by `host.features().max_buffer_bytes` (aligned
/// down to granularity when non-zero) so contiguous committed Xbox UMA arenas import as a single
/// slab instead of fragmenting.
pub(crate) const MAX_UMA_AUTO_IMPORT_WINDOW: u64 = 4 * 1024 * 1024 * 1024;
/// Maximum default byte span of a `MEM_PHYSICAL` UMA auto-import slab window (16 MiB).
///
/// Large enough for thousands of neighboring CBVs/VBs/IBs/placed buffers sharing pages in a
/// multi-GiB `MEM_PHYSICAL` backing pool or static reservation to coalesce into clean zero-copy
/// slabs (avoiding `import_overlap` and `GuestVaSync` fallback storms), while bounded so any
/// rare first-time `UpdatePageMappingsX` targeting a previously static `MEM_PHYSICAL` range only
/// evicts the targeted subrange. Clamped by `self.max_window` and `allocation_base` boundaries.
pub(crate) const MAX_PHYSICAL_UMA_IMPORT_WINDOW: u64 = 16 * 1024 * 1024;
/// Default alignment granularity for bounded Xbox UMA auto-import subrange windows (64 KiB).
const UMA_AUTO_IMPORT_GRANULARITY: u64 = 64 * 1024;
/// Maximum number of contiguous committed+readable runs coalesced in each direction.
const MAX_UMA_COALESCE_RUNS: usize = 4096;
/// Maximum single buffer size for an `import_overlap` UMA `GuestVaSync` fallback buffer (64 MiB).
pub(super) const MAX_UMA_OVERLAP_FALLBACK_SINGLE_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum total bytes across all `import_overlap` UMA `GuestVaSync` fallback buffers per device
/// (256 MiB).
pub(super) const MAX_UMA_OVERLAP_FALLBACK_TOTAL_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum count of `import_overlap` `GuestVaSync` fallback buffers per device.
pub(super) const MAX_UMA_OVERLAP_FALLBACK_COUNT: usize = 64;
/// Upper bound of `usize` as `u64` for clamping fallback byte caps on 32-bit targets.
const MAX_USIZE_AS_U64: u64 = usize::MAX as u64;
/// Maximum single buffer size for a `GuestVaSync` fallback buffer when host memory import is
/// unavailable (`no_import_align` / `import_unsupported`) (256 MiB, clamped on 32-bit targets and
/// by `host.features().max_buffer_bytes`).
pub(super) const MAX_UMA_NO_IMPORT_FALLBACK_SINGLE_BYTES: u64 = {
    let cap = 256u64 * 1024 * 1024;
    if cap < MAX_USIZE_AS_U64 {
        cap
    } else {
        MAX_USIZE_AS_U64
    }
};
/// Maximum total bytes across all `GuestVaSync` fallback buffers per device when host memory
/// import is unavailable (`no_import_align` / `import_unsupported`) (2 GiB, clamped on 32-bit
/// targets).
pub(super) const MAX_UMA_NO_IMPORT_FALLBACK_TOTAL_BYTES: u64 = {
    let cap = 2u64 * 1024 * 1024 * 1024;
    if cap < MAX_USIZE_AS_U64 {
        cap
    } else {
        MAX_USIZE_AS_U64
    }
};
/// Maximum count of `GuestVaSync` fallback buffers per device when host memory import is
/// unavailable (`no_import_align` / `import_unsupported`).
///
/// Still bounded by [`MAX_UMA_NO_IMPORT_FALLBACK_TOTAL_BYTES`] and well below Vulkan's minimum
/// `maxMemoryAllocationCount` (4096).
pub(super) const MAX_UMA_NO_IMPORT_FALLBACK_COUNT: usize = 1024;
/// Page alignment attempted for UMA `GuestVaSync` fallback buffers (4 KiB).
const UMA_OVERLAP_FALLBACK_PAGE_ALIGN: u64 = 4096;

/// Return `(single_cap, total_cap, max_count)` for a UMA `GuestVaSync` fallback pool.
///
/// `is_overlap` selects the tight `import_overlap` bounds; otherwise the higher no-import
/// (`no_import_align` / `import_unsupported`) bounds apply. Both single-buffer caps are clamped
/// by `host_max_buffer_bytes` when non-zero.
pub(super) fn uma_fallback_caps(is_overlap: bool, host_max_buffer_bytes: u64) -> (u64, u64, usize) {
    let (default_single, total_cap, max_count) = if is_overlap {
        (
            MAX_UMA_OVERLAP_FALLBACK_SINGLE_BYTES,
            MAX_UMA_OVERLAP_FALLBACK_TOTAL_BYTES,
            MAX_UMA_OVERLAP_FALLBACK_COUNT,
        )
    } else {
        (
            MAX_UMA_NO_IMPORT_FALLBACK_SINGLE_BYTES,
            MAX_UMA_NO_IMPORT_FALLBACK_TOTAL_BYTES,
            MAX_UMA_NO_IMPORT_FALLBACK_COUNT,
        )
    };
    let single_cap = if host_max_buffer_bytes != 0 {
        default_single.min(host_max_buffer_bytes)
    } else {
        default_single
    };
    (single_cap, total_cap, max_count)
}

#[inline]
fn align_down_u64(val: u64, align: u64) -> u64 {
    (val / align) * align
}

/// Coalesce contiguous committed+readable `VirtualAllocationQueryCallback` runs forward and
/// backward around `guest_va`.
///
/// Walks forward from `query(guest_va)` across contiguous committed+readable `query(cur_end)`
/// runs (stopping when `cur_end - cur_start` would exceed `max_window.max(min_span)` once
/// `[guest_va .. guest_va + min_span)` is covered, or after [`MAX_UMA_COALESCE_RUNS`] runs), then
/// walks backward from `cur_start.saturating_sub(1)` while total span stays
/// `<= max_window.max(min_span)`.
pub(crate) fn contiguous_committed_readable_span(
    query: &crate::exports::VirtualAllocationQueryCallback,
    guest_va: u64,
    min_span: u64,
    max_window: u64,
) -> Result<(u64, u64), &'static str> {
    if guest_va == 0 {
        return Err("zero_va");
    }
    let guest_va_usize = usize::try_from(guest_va).map_err(|_| "unmapped_va")?;
    let info = query(guest_va_usize).ok_or("unmapped_va")?;
    if !info.committed {
        return Err("uncommitted");
    }
    if !is_readable_page_protection(info.protection) {
        return Err("unreadable");
    }
    if info.region_base == 0 || info.region_size == 0 {
        return Err("unmapped_va");
    }
    let mut span_start = info.region_base as u64;
    let mut span_end = span_start
        .checked_add(info.region_size as u64)
        .ok_or("unmapped_va")?;
    if guest_va < span_start || guest_va >= span_end {
        return Err("unmapped_va");
    }

    let req_span = min_span.max(1);
    let req_end = guest_va.saturating_add(req_span);
    let limit = max_window.max(req_span);

    let mut fwd_iters = 0usize;
    while fwd_iters < MAX_UMA_COALESCE_RUNS
        && (span_end < req_end || span_end.saturating_sub(span_start) < limit)
    {
        let Ok(next_usize) = usize::try_from(span_end) else {
            break;
        };
        let Some(next) = query(next_usize) else {
            break;
        };
        if !next.committed
            || !is_readable_page_protection(next.protection)
            || next.region_base == 0
            || next.region_size == 0
        {
            break;
        }
        let next_start = next.region_base as u64;
        let Some(next_end) = next_start.checked_add(next.region_size as u64) else {
            break;
        };
        if next_start != span_end || next_end <= span_end {
            break;
        }
        if span_end >= req_end
            && (next.is_physical != info.is_physical
                || (info.is_physical && next.allocation_base != info.allocation_base)
                || next_end.saturating_sub(span_start) > limit)
        {
            break;
        }
        span_end = next_end;
        fwd_iters += 1;
    }

    let mut back_iters = 0usize;
    while back_iters < MAX_UMA_COALESCE_RUNS && span_end.saturating_sub(span_start) < limit {
        let probe = span_start.saturating_sub(1);
        if probe == 0 {
            break;
        }
        let Ok(probe_usize) = usize::try_from(probe) else {
            break;
        };
        let Some(prev) = query(probe_usize) else {
            break;
        };
        if !prev.committed
            || !is_readable_page_protection(prev.protection)
            || prev.region_base == 0
            || prev.region_size == 0
            || prev.is_physical != info.is_physical
            || (info.is_physical && prev.allocation_base != info.allocation_base)
        {
            break;
        }
        let prev_start = prev.region_base as u64;
        let Some(prev_end) = prev_start.checked_add(prev.region_size as u64) else {
            break;
        };
        if prev_end != span_start || prev_start >= span_start {
            break;
        }
        if span_end.saturating_sub(prev_start) > limit {
            break;
        }
        span_start = prev_start;
        back_iters += 1;
    }

    Ok((span_start, span_end - span_start))
}

/// Compute the runtime UMA auto-import window cap clamped by `host_max_buffer_bytes`.
pub(super) fn effective_uma_max_window(
    default_cap: u64,
    host_max_buffer_bytes: u64,
    align: u64,
) -> u64 {
    if align == 0 || default_cap == 0 {
        return default_cap;
    }
    if host_max_buffer_bytes == 0 {
        return default_cap;
    }
    let gran = align_up_u64(UMA_AUTO_IMPORT_GRANULARITY.min(default_cap), align).unwrap_or(align);
    let clamped = host_max_buffer_bytes.min(default_cap);
    let aligned_gran = align_down_u64(clamped, gran);
    if aligned_gran >= gran {
        aligned_gran
    } else if clamped >= align {
        align_down_u64(clamped, align)
    } else {
        0
    }
}

/// Compute a bounded, host-import-aligned `(win_start, win_size)` subrange window inside
/// `[region_base .. region_base + region_size)` covering `guest_va` (and up to `min_span` bytes).
///
/// For normal regions `<= MAX_UMA_AUTO_IMPORT_WINDOW` whose base and size are already multiples of
/// `align`, the full region is returned directly. For larger coalesced arenas or unaligned region
/// bounds, a bounded window aligned to at least `max(align, 64 KiB)` (and always an exact multiple
/// of `align`) is returned, expanded up to [`MAX_UMA_AUTO_IMPORT_WINDOW`] within the region so
/// neighboring views reuse the cached import.
#[cfg(test)]
pub(crate) fn compute_uma_auto_import_window(
    guest_va: u64,
    min_span: u64,
    region_base: u64,
    region_size: u64,
    align: u64,
) -> Option<(u64, u64)> {
    compute_uma_auto_import_window_with_cap(
        guest_va,
        min_span,
        region_base,
        region_size,
        align,
        MAX_UMA_AUTO_IMPORT_WINDOW,
    )
}

pub(super) fn compute_uma_auto_import_window_with_cap(
    guest_va: u64,
    min_span: u64,
    region_base: u64,
    region_size: u64,
    align: u64,
    max_window: u64,
) -> Option<(u64, u64)> {
    if guest_va == 0 || region_base == 0 || region_size == 0 || align == 0 || max_window == 0 {
        return None;
    }
    let region_end = region_base.checked_add(region_size)?;
    if guest_va < region_base || guest_va >= region_end {
        return None;
    }
    if region_size <= max_window && region_base % align == 0 && region_size % align == 0 {
        return Some((region_base, region_size));
    }

    let region_base_up = align_up_u64(region_base, align)?;
    let region_end_down = align_down_u64(region_end, align);
    if region_base_up >= region_end_down || guest_va < region_base_up || guest_va >= region_end_down
    {
        return None;
    }

    // Ensure `gran` is at least 64 KiB (when representable) and always an exact multiple of `align`.
    let gran = align_up_u64(UMA_AUTO_IMPORT_GRANULARITY.min(max_window), align).unwrap_or(align);
    let default_cap = align_down_u64(max_window, align).max(gran);
    let req_span = min_span.max(1);
    let req_end = guest_va.saturating_add(req_span).min(region_end_down);
    let win_start = if region_size > max_window {
        let rel = guest_va - region_base_up;
        let grid_start = region_base_up.saturating_add((rel / default_cap) * default_cap);
        let grid_end = grid_start.saturating_add(default_cap).min(region_end_down);
        if grid_start <= guest_va && req_end <= grid_end && grid_start % align == 0 {
            grid_start
        } else {
            align_down_u64(guest_va, gran).max(region_base_up)
        }
    } else {
        align_down_u64(guest_va, gran).max(region_base_up)
    };
    if win_start > guest_va || win_start % align != 0 {
        return None;
    }

    let req_span_aligned = align_up_u64(req_end.saturating_sub(win_start), align)
        .unwrap_or(region_end_down - win_start);
    let max_span = default_cap.max(req_span_aligned);
    let win_end = align_down_u64(
        win_start.saturating_add(max_span).min(region_end_down),
        align,
    );
    let win_size = win_end.checked_sub(win_start)?;
    if win_size == 0 || win_size % align != 0 || guest_va >= win_end {
        return None;
    }
    Some((win_start, win_size))
}

pub(super) struct ImportedUmaSlab {
    pub(super) base: u64,
    pub(super) size: u64,
    pub(super) buf_id: BufferId,
    pub(super) pin: Box<dyn crate::exports::GuestMemoryPin>,
    pub(super) range_guard: crate::resource::HostImportRangeGuard,
    /// `true` when this slab overlaps any `MEM_PHYSICAL` reservation.
    pub(super) touches_physical: bool,
    /// Monotonic eviction flag flipped before quiesce/destroy in `release.rs`.
    pub(super) evicted: Arc<AtomicBool>,
}

pub(super) struct OverlapFallbackBuffer {
    #[allow(dead_code)]
    pub(super) base: u64,
    #[allow(dead_code)]
    pub(super) size: u64,
    #[allow(dead_code)]
    pub(super) buf_id: BufferId,
    pub(super) resource_inner: Arc<ResourceInner>,
}

#[derive(Default)]
pub(super) struct UmaImporterState {
    pub(super) slabs: Vec<ImportedUmaSlab>,
    /// Weak handles to live static `MEM_PHYSICAL` `CreatePlacedResourceX` direct `buffer-imported`
    /// backings so `evict_overlapping_slabs` can quiesce, destroy, and unpin them on demand if
    /// `UpdatePageMappingsX` later remaps their reservation while the `ID3D12Resource` is live.
    pub(super) evictable_placed_imports: Vec<Weak<Mutex<Option<ExternalHostImportBacking>>>>,
    pub(super) pin_releaser: Option<crate::exports::PinReleaser>,
    pub(super) sparse_alias_clearer: Option<crate::exports::SparseAliasClearer>,
    pub(super) fallback_buffers: Vec<OverlapFallbackBuffer>,
    pub(super) overlap_fallback_bytes: u64,
    pub(super) overlap_fallback_count: usize,
    pub(super) no_import_fallback_bytes: u64,
    pub(super) no_import_fallback_count: usize,
}

/// Shared Xbox UMA guest-VA auto-importer owning the lifetime pins of imported host buffers.
///
/// Shared via `Arc` between `DeviceState` and Xbox-origin `CommandListState` instances so every
/// imported `(BufferId, Box<dyn GuestMemoryPin>)` stays pinned until after `wait_idle()` and
/// `destroy_buffer()` complete when the last owner drops (or is leaked via `std::mem::forget` if
/// `wait_idle()` fails).
pub struct UmaAutoImporter {
    pub(super) host: Arc<dyn HostGpu>,
    pub(super) buffer_addrs: Arc<BufferAddressRegistry>,
    pub(super) virtual_allocation_query: Option<crate::exports::VirtualAllocationQueryCallback>,
    pub(super) guest_logical_extent_query: Option<crate::exports::GuestLogicalExtentQueryCallback>,
    pub(super) memory_pinner: Option<Arc<dyn crate::exports::GuestMemoryPinner>>,
    pub(super) is_xbox: bool,
    pub(super) max_window: u64,
    pub(super) active_host_imports: Arc<crate::resource::ActiveHostImportRegistry>,
    pub(super) upload_tracker: Option<Arc<crate::resource::UploadTracker>>,
    pub(super) device_timeline: Option<Arc<crate::resource::DeviceTimeline>>,
    pub(super) deferred_buffer_reaper: Option<Arc<crate::resource::DeferredBufferReaper>>,
    pub(super) backing_alias_resolver: Option<BackingAliasResolver>,
    /// Optional direct ReBAR slab resolver checked before `contiguous_committed_readable_span` /
    /// `import_host_buffer` (`#1075`). ReBAR slabs are owned by the allocator, never added to
    /// `imported_regions.slabs`.
    pub(super) rebar_resolver: Option<RebarBackingResolver>,
    /// Optional guest allocation-origin query retained for diagnostics (`#1075`).
    pub(super) allocation_origin_query: Option<GuestAllocationOriginQueryCallback>,
    /// Shared per-device ReBAR telemetry counter block (`#1075`).
    pub(super) rebar_telemetry: Arc<RebarTelemetry>,
    /// Host buffers auto-imported from committed guest UMA regions on Xbox VA miss, paired
    /// with their base/size, lifetime pins, and non-overlap range reservations, plus bounded
    /// `GuestVaSync` fallback buffers for `import_overlap`, `no_import_align`,
    /// `import_unsupported`, and `NonContiguousOrUnmapped` spans. Also serializes concurrent
    /// auto-imports.
    pub(super) imported_regions: Mutex<UmaImporterState>,
}

impl UmaAutoImporter {
    /// Construct a new shared UMA auto-importer.
    pub fn new(
        host: Arc<dyn HostGpu>,
        buffer_addrs: Arc<BufferAddressRegistry>,
        virtual_allocation_query: Option<crate::exports::VirtualAllocationQueryCallback>,
        memory_pinner: Option<Arc<dyn crate::exports::GuestMemoryPinner>>,
        is_xbox: bool,
    ) -> Self {
        let align = host
            .host_memory_import_alignment()
            .filter(|&a| a != 0 && a.is_power_of_two())
            .unwrap_or(UMA_AUTO_IMPORT_GRANULARITY);
        let max_window = effective_uma_max_window(
            MAX_UMA_AUTO_IMPORT_WINDOW,
            host.features().max_buffer_bytes,
            align,
        );
        Self {
            host,
            buffer_addrs,
            virtual_allocation_query,
            guest_logical_extent_query: None,
            memory_pinner,
            is_xbox,
            max_window,
            active_host_imports: Arc::new(crate::resource::ActiveHostImportRegistry::default()),
            upload_tracker: None,
            device_timeline: None,
            deferred_buffer_reaper: None,
            backing_alias_resolver: None,
            rebar_resolver: None,
            allocation_origin_query: None,
            rebar_telemetry: Arc::new(RebarTelemetry::new()),
            imported_regions: Mutex::new(UmaImporterState::default()),
        }
    }

    /// Wire the owning device's [`crate::resource::DeviceTimeline`] so `UpdatePageMappingsX`
    /// slab eviction uses bounded `wait_fence` instead of `host.wait_idle()`.
    pub(crate) fn with_device_timeline(
        mut self,
        device_timeline: Arc<crate::resource::DeviceTimeline>,
    ) -> Self {
        self.device_timeline = Some(device_timeline);
        self
    }

    /// Wire the owning device's [`crate::resource::DeferredBufferReaper`] so slabs evicted while
    /// an active recording epoch pins open command lists retire cleanly without synchronous
    /// `destroy_buffer` or premature pin release (`#1046`).
    pub(crate) fn with_deferred_buffer_reaper(
        mut self,
        deferred_buffer_reaper: Arc<crate::resource::DeferredBufferReaper>,
    ) -> Self {
        self.deferred_buffer_reaper = Some(deferred_buffer_reaper);
        self
    }

    #[inline]
    pub(crate) fn deferred_buffer_reaper(
        &self,
    ) -> Option<Arc<crate::resource::DeferredBufferReaper>> {
        self.deferred_buffer_reaper.clone().or_else(|| {
            self.upload_tracker
                .as_ref()
                .map(|u| u.deferred_buffer_reaper())
        })
    }

    #[inline]
    pub(crate) fn deferred_buffer_reaper_ref(
        &self,
    ) -> Option<&crate::resource::DeferredBufferReaper> {
        self.deferred_buffer_reaper.as_deref().or_else(|| {
            self.upload_tracker
                .as_ref()
                .map(|u| u.deferred_buffer_reaper_ref())
        })
    }

    /// Share a device-level [`crate::resource::ActiveHostImportRegistry`] so auto-imported
    /// windows never overlap committed or placed host buffer imports.
    pub(crate) fn with_active_host_imports(
        mut self,
        active_host_imports: Arc<crate::resource::ActiveHostImportRegistry>,
    ) -> Self {
        self.active_host_imports = active_host_imports;
        self
    }

    /// Share the device-level [`crate::resource::UploadTracker`] so `import_overlap`,
    /// `no_import_align`, `import_unsupported`, and `NonContiguousOrUnmapped` spans can fall back
    /// to bounded, coherent `GuestVaSync` upload buffers.
    pub(crate) fn with_upload_tracker(
        mut self,
        upload_tracker: Arc<crate::resource::UploadTracker>,
    ) -> Self {
        self.upload_tracker = Some(upload_tracker);
        self
    }

    /// Install the read-only XMem logical-extent query so worker threads recording Xbox command
    /// lists resolve `xmem_alloc`/`xmem_mapping` without relying on thread-local context.
    pub(crate) fn with_guest_logical_extent_query(
        mut self,
        guest_logical_extent_query: Option<crate::exports::GuestLogicalExtentQueryCallback>,
    ) -> Self {
        self.guest_logical_extent_query = guest_logical_extent_query;
        self
    }

    /// Install the live `UpdatePageMappingsX` backing-VA alias resolver so contiguous sparse
    /// ranges pin/import their stable backing pool VA instead of pinning sparse destinations.
    pub(crate) fn with_backing_alias_resolver(
        mut self,
        backing_alias_resolver: Option<BackingAliasResolver>,
    ) -> Self {
        self.backing_alias_resolver = backing_alias_resolver;
        self
    }

    /// Install the optional direct [`RebarBackingResolver`] checked before
    /// `contiguous_committed_readable_span` / `import_host_buffer` (`#1075`).
    pub fn with_rebar_resolver(mut self, rebar_resolver: Option<RebarBackingResolver>) -> Self {
        self.rebar_resolver = rebar_resolver;
        self
    }

    /// Whether a ReBAR-coherent slab resolver is attached to this importer.
    #[inline]
    pub(crate) fn has_rebar_resolver(&self) -> bool {
        self.rebar_resolver.is_some()
    }

    /// Install the optional [`GuestAllocationOriginQueryCallback`] (`#1075`).
    pub fn with_allocation_origin_query(
        mut self,
        allocation_origin_query: Option<GuestAllocationOriginQueryCallback>,
    ) -> Self {
        self.allocation_origin_query = allocation_origin_query;
        self
    }

    /// Share the device's [`RebarTelemetry`] counter block (`#1075`).
    pub fn with_rebar_telemetry(mut self, rebar_telemetry: Arc<RebarTelemetry>) -> Self {
        self.rebar_telemetry = rebar_telemetry;
        self
    }

    /// Resolve `[va .. va + size)` directly through `rebar_resolver`, validating full containment
    /// and registering the slab in `buffer_addrs` as ReBAR-coherent (`is_uma_slab = false,
    /// is_rebar_coherent = true`) without inserting into `imported_regions.slabs`.
    ///
    /// Evicts any stale ReBAR entry covering `va` whose backing no longer matches `rebar_resolver`.
    /// Partial-outside-bounds queries never evict a still-live slab and never blindly alias as
    /// ReBAR.
    fn try_resolve_and_register_rebar(&self, va: u64, size: u64) -> Option<RebarSlabBacking> {
        let resolver = self.rebar_resolver.as_ref()?;
        let va_usize = usize::try_from(va).ok()?;
        let size_usize = usize::try_from(size.max(1)).ok()?;
        if let Some(slab) = resolver(va_usize, size_usize)
            && validate_rebar_slab_covers(slab, va, size.max(1)).is_some()
        {
            // Evict any stale ReBAR entries covering `va` that no longer match this slab.
            for existing in self.buffer_addrs.rebar_entries_covering(va) {
                if existing.id != slab.buffer_id
                    || existing.base != slab.base_va as u64
                    || existing.size != slab.size as u64
                    || existing.rebar_gpu_bda != slab.gpu_bda
                {
                    self.buffer_addrs.remove_by_id(existing.id);
                }
            }
            if self.buffer_addrs.insert_rebar_slab(
                slab.base_va as u64,
                slab.size as u64,
                slab.buffer_id,
                slab.gpu_bda,
            ) {
                self.rebar_telemetry
                    .record_slab_registered(slab.size as u64);
            }
            return Some(slab);
        }
        // `rebar_resolver` returned `None` (or failed full containment). Evict only entries that
        // `rebar_resolver` confirms are no longer live, leaving still-live slabs intact when the
        // request merely extends past `[slab.base_va .. slab.base_va + slab.size)`.
        self.evict_stale_rebar_covering(va);
        None
    }

    fn evict_stale_rebar_covering(&self, va: u64) {
        let Some(resolver) = self.rebar_resolver.as_ref() else {
            return;
        };
        for existing in self.buffer_addrs.rebar_entries_covering(va) {
            let (Ok(old_base), Ok(old_size)) = (
                usize::try_from(existing.base),
                usize::try_from(existing.size),
            ) else {
                self.buffer_addrs.remove_by_id(existing.id);
                continue;
            };
            let still_live = resolver(old_base, old_size).is_some_and(|s| {
                s.buffer_id == existing.id
                    && s.base_va == old_base
                    && s.size == old_size
                    && s.gpu_bda == existing.rebar_gpu_bda
            });
            if !still_live {
                self.buffer_addrs.remove_by_id(existing.id);
            }
        }
    }

    /// Resolve `[va .. va + size)` through the installed backing-VA alias resolver, returning
    /// [`BackingAlias::NotAliased`] when no resolver is installed.
    #[inline]
    pub(crate) fn resolve_backing_alias(&self, va: u64, size: u64) -> BackingAlias {
        if va == 0 {
            return BackingAlias::NotAliased;
        }
        let Some(resolver) = self.backing_alias_resolver.as_ref() else {
            return BackingAlias::NotAliased;
        };
        resolver(va, size.max(1))
    }

    pub(crate) fn virtual_allocation_query(
        &self,
    ) -> Option<&crate::exports::VirtualAllocationQueryCallback> {
        self.virtual_allocation_query.as_ref()
    }

    pub(crate) fn guest_logical_extent_query(
        &self,
    ) -> Option<&crate::exports::GuestLogicalExtentQueryCallback> {
        self.guest_logical_extent_query.as_ref()
    }

    /// Access the shared [`BufferAddressRegistry`] updated by this importer.
    pub(crate) fn buffer_addrs(&self) -> &Arc<BufferAddressRegistry> {
        &self.buffer_addrs
    }

    /// Register a live static `MEM_PHYSICAL` placed-buffer external host import so
    /// [`Self::evict_overlapping_slabs`] can quiesce, destroy, and unpin it if
    /// `UpdatePageMappingsX` later targets its previously non-aliased range while the
    /// `ID3D12Resource` is still live.
    pub(crate) fn register_evictable_placed_import(
        &self,
        import: Weak<Mutex<Option<ExternalHostImportBacking>>>,
    ) {
        let mut state = self
            .imported_regions
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if state.evictable_placed_imports.len() >= 64 {
            state
                .evictable_placed_imports
                .retain(|w| w.strong_count() > 0);
        }
        state.evictable_placed_imports.push(import);
    }

    #[cfg(test)]
    pub(super) fn with_max_window_for_test(mut self, max_window: u64) -> Self {
        self.max_window = max_window;
        self
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn find_covering_slab(
        slabs: &[ImportedUmaSlab],
        va: u64,
        size: u64,
    ) -> Option<(BufferId, u64)> {
        let req_end = va.checked_add(size)?;
        for slab in slabs.iter().rev() {
            let slab_end = slab.base.saturating_add(slab.size);
            if va >= slab.base && req_end <= slab_end {
                return Some((slab.buf_id, va - slab.base));
            }
        }
        None
    }

    pub(super) fn try_import_clamped_slab_locked(
        &self,
        imported: &mut Vec<ImportedUmaSlab>,
        target_va_usize: usize,
        clamp_min_len: u64,
        win_start: u64,
        win_end: u64,
        align: u64,
    ) -> Result<(u64, u64, BufferId), &'static str> {
        let (Ok(_win_start_usize), Ok(_win_end_usize), Ok(align_usize), Ok(clamp_min_usize)) = (
            usize::try_from(win_start),
            usize::try_from(win_end),
            usize::try_from(align),
            usize::try_from(clamp_min_len.max(1)),
        ) else {
            return Err("unaligned");
        };
        let Some(pinner) = self.memory_pinner.as_ref() else {
            return Err("no_pinner");
        };
        let target_va = target_va_usize as u64;
        let required_start = align_down_u64(target_va, align);
        let Some(required_end) = target_va
            .checked_add(clamp_min_len.max(1))
            .and_then(|e| align_up_u64(e, align))
        else {
            return Err("unaligned");
        };
        let min_req_len = required_end.saturating_sub(required_start).max(align);
        let desc_usage = BufferUsage {
            copy_source: true,
            copy_dest: true,
            vertex: true,
            index: true,
            constant: true,
            shader_read: true,
            unordered_access: true,
            indirect: true,
        };
        let mut cur_start = win_start;
        let mut cur_end = win_end;
        loop {
            let (Ok(cur_start_usize), Ok(cur_end_usize)) =
                (usize::try_from(cur_start), usize::try_from(cur_end))
            else {
                return Err("unaligned");
            };
            let Some((clamped_start_usize, clamped_end_usize, range_guard)) =
                self.active_host_imports.try_reserve_clamped(
                    target_va_usize,
                    clamp_min_usize,
                    cur_start_usize,
                    cur_end_usize,
                    align_usize,
                )
            else {
                return Err("import_overlap");
            };
            let Some(clamped_size_usize) = clamped_end_usize.checked_sub(clamped_start_usize)
            else {
                drop(range_guard);
                return Err("unaligned");
            };
            let clamped_start = clamped_start_usize as u64;
            let clamped_end = clamped_end_usize as u64;
            let clamped_size = clamped_size_usize as u64;
            // Never permanently pin or call `import_host_buffer` on any clamped slab that overlaps
            // an active `UpdatePageMappingsX` alias destination: trim speculative prefix/suffix
            // wings back to `[required_start .. required_end)` before rejecting.
            if self.resolve_backing_alias(clamped_start, clamped_size) != BackingAlias::NotAliased {
                drop(range_guard);
                if clamped_start < required_start
                    && self.resolve_backing_alias(clamped_start, required_start - clamped_start)
                        != BackingAlias::NotAliased
                {
                    cur_start = required_start;
                    continue;
                }
                if clamped_end > required_end
                    && self.resolve_backing_alias(required_end, clamped_end - required_end)
                        != BackingAlias::NotAliased
                {
                    cur_end = required_end;
                    continue;
                }
                return Err("physical_range");
            }
            let touches_physical = self.virtual_allocation_query.as_ref().is_some_and(|query| {
                range_touches_physical_allocation(query, clamped_start, clamped_size)
            });
            let Some(pin) = pinner.pin_import_readable(clamped_start_usize, clamped_size_usize)
            else {
                drop(range_guard);
                return Err("pin_failed");
            };
            // Post-pin ABA guard: while `pin` is held, no concurrent `apply_xbox_page_mappings`
            // can modify `[clamped_start .. clamped_end)`. If an alias raced into place just
            // before `pin` was acquired, release immediately and retry from the top.
            if self.resolve_backing_alias(clamped_start, clamped_size) != BackingAlias::NotAliased {
                drop(pin);
                drop(range_guard);
                return Err("alias_changed");
            }
            let desc = BufferDesc::new(clamped_size, desc_usage).in_memory(MemoryClass::Upload);
            // SAFETY: `is_committed_readable_guest_range` verified coverage for
            // `[win_start .. win_end)` which contains `[clamped_start .. clamped_end)`,
            // `range_guard` atomically reserved the clamped interval via `try_reserve_clamped`
            // against overlapping live host imports across the device, `pin` guarantees that the
            // clamped range stays committed and CPU-readable until after `wait_idle()` and
            // `destroy_buffer()` in `UmaAutoImporter::drop` or `evict_overlapping_slabs` (both are
            // leaked via `mem::forget` if `wait_idle()` fails), and both clamped base and size are
            // multiples of `host_memory_import_alignment()`.
            match unsafe { self.host.import_host_buffer(&desc, clamped_start_usize) } {
                Ok(buf_id) => {
                    if let Some(reaper) = self.deferred_buffer_reaper_ref() {
                        reaper.note_live_buffer(&*self.host, buf_id, clamped_size);
                    }
                    let mut range_guard = range_guard;
                    range_guard.mark_guest_import();
                    range_guard.used_as(nyxia_os::write_track::DeviceUse::ClampedSlab);
                    imported.push(ImportedUmaSlab {
                        base: clamped_start,
                        size: clamped_size,
                        buf_id,
                        pin,
                        range_guard,
                        touches_physical,
                        evicted: Arc::new(AtomicBool::new(false)),
                    });
                    self.buffer_addrs
                        .insert_uma_slab(clamped_start, clamped_size, buf_id);
                    self.note_reach(buf_id, clamped_end);
                    crate::frame_inspect::register_buffer_if_enabled(&self.host, buf_id);
                    return Ok((clamped_start, clamped_size, buf_id));
                }
                Err(GpuError::Unsupported(_)) => {
                    drop(pin);
                    drop(range_guard);
                    return Err("import_unsupported");
                }
                Err(_) => {
                    drop(pin);
                    drop(range_guard);
                    if clamped_size <= min_req_len
                        || clamped_start > required_start
                        || clamped_end < required_end
                    {
                        return Err("import_failed");
                    }
                    let next_len = align_down_u64(clamped_size / 2, align).max(min_req_len);
                    if next_len >= clamped_size {
                        return Err("import_failed");
                    }
                    let max_start = required_start.min(clamped_end.saturating_sub(next_len));
                    let min_start = clamped_start.max(required_end.saturating_sub(next_len));
                    let slack_half =
                        align_down_u64(next_len.saturating_sub(min_req_len) / 2, align);
                    let centered = required_start.saturating_sub(slack_half);
                    let next_start =
                        align_down_u64(centered.clamp(min_start, max_start), align).max(min_start);
                    let Some(next_end) = next_start.checked_add(next_len) else {
                        return Err("import_failed");
                    };
                    if next_start > required_start
                        || next_end < required_end
                        || next_end > clamped_end
                    {
                        return Err("import_failed");
                    }
                    cur_start = next_start;
                    cur_end = next_end;
                }
            }
        }
    }

    fn try_create_guest_va_sync_fallback_locked(
        &self,
        state: &mut UmaImporterState,
        guest_va: u64,
        min_span: u64,
        query: &crate::exports::VirtualAllocationQueryCallback,
        reason: &'static str,
        force_transient_pin: bool,
    ) -> Result<(u64, u64, BufferId), &'static str> {
        let Some(upload_tracker) = self.upload_tracker.as_ref() else {
            return Err(reason);
        };
        let Some(pinner) = self.memory_pinner.as_ref() else {
            return Err("no_pinner");
        };
        if !is_committed_readable_guest_range(query, guest_va, min_span) {
            return Err("unreadable");
        }
        let is_overlap = reason == "import_overlap";
        let (single_cap, total_cap, max_count) =
            uma_fallback_caps(is_overlap, self.host.features().max_buffer_bytes);
        if min_span == 0 || min_span > single_cap {
            return Err(reason);
        }
        let aligned_start = align_down_u64(guest_va, UMA_OVERLAP_FALLBACK_PAGE_ALIGN);
        let aligned_range = guest_va
            .checked_add(min_span)
            .and_then(|end| align_up_u64(end, UMA_OVERLAP_FALLBACK_PAGE_ALIGN))
            .and_then(|aligned_end| {
                aligned_end
                    .checked_sub(aligned_start)
                    .map(|sz| (aligned_start, sz))
            })
            .filter(|&(start, sz)| {
                sz > 0 && sz <= single_cap && is_committed_readable_guest_range(query, start, sz)
            });
        let (fb_start, fb_size) = if let Some(pair) = aligned_range {
            pair
        } else {
            let rounded_4 = align_up_u64(min_span, 4).filter(|&sz| {
                sz <= single_cap && is_committed_readable_guest_range(query, guest_va, sz)
            });
            (guest_va, rounded_4.unwrap_or(min_span))
        };
        let (Ok(fb_start_usize), Ok(fb_size_usize)) =
            (usize::try_from(fb_start), usize::try_from(fb_size))
        else {
            return Err("unaligned");
        };
        let Some(fb_end) = fb_start.checked_add(fb_size) else {
            return Err("unaligned");
        };
        if usize::try_from(fb_end).is_err() {
            return Err("unaligned");
        }
        let (cur_count, cur_bytes) = if is_overlap {
            (state.overlap_fallback_count, state.overlap_fallback_bytes)
        } else {
            (
                state.no_import_fallback_count,
                state.no_import_fallback_bytes,
            )
        };
        if cur_count >= max_count {
            return Err(reason);
        }
        let Some(new_total) = cur_bytes.checked_add(fb_size) else {
            return Err(reason);
        };
        if new_total > total_cap {
            return Err(reason);
        }
        let use_transient_pin =
            force_transient_pin || range_touches_physical_allocation(query, fb_start, fb_size);
        // Pin readable BEFORE reading guest RAM or constructing `GuestVaSync`.
        let pinned = if use_transient_pin {
            pinner.pin_readable(fb_start_usize, fb_size_usize)
        } else {
            pinner.pin_import_readable(fb_start_usize, fb_size_usize)
        };
        let Some(pin) = pinned else {
            return Err("pin_failed");
        };
        if !is_committed_readable_guest_range(query, fb_start, fb_size) {
            drop(pin);
            return Err("unreadable");
        }
        // SAFETY: `pin` keeps `[fb_start_usize .. fb_start_usize + fb_size_usize)` committed and
        // CPU-readable, and `is_committed_readable_guest_range` verified the entire span.
        let initial =
            unsafe { std::slice::from_raw_parts(fb_start_usize as *const u8, fb_size_usize) }
                .to_vec();
        let retained_pin = if use_transient_pin {
            // Release the transient pin immediately after snapshotting guest RAM (before host
            // buffer creation, mapping, or upload) so `MEM_PHYSICAL` / sparse-aliased ranges stay
            // remappable.
            drop(pin);
            None
        } else {
            Some(pin)
        };
        let desc_usage = BufferUsage {
            copy_source: true,
            copy_dest: true,
            vertex: true,
            index: true,
            constant: true,
            shader_read: true,
            unordered_access: true,
            indirect: true,
        };
        let desc = BufferDesc::new(fb_size, desc_usage).in_memory(MemoryClass::Upload);
        let Ok(buf_id) = self.host.create_buffer(&desc) else {
            drop(retained_pin);
            return Err("import_failed");
        };
        if let Some(ref reaper) = self.deferred_buffer_reaper {
            reaper.note_live_buffer(&*self.host, buf_id, fb_size);
        } else {
            upload_tracker
                .deferred_buffer_reaper()
                .note_live_buffer(&*self.host, buf_id, fb_size);
        }
        let Ok(mut mapped) = self.host.map_buffer(buf_id, 0, fb_size) else {
            self.host.destroy_buffer(buf_id);
            drop(retained_pin);
            return Err("import_failed");
        };
        let write_res = mapped.write(0, &initial);
        self.host.unmap_buffer(mapped);
        if write_res.is_err() {
            self.host.destroy_buffer(buf_id);
            drop(retained_pin);
            return Err("import_failed");
        }
        let guest_va_sync = match retained_pin {
            Some(pin) => crate::resource::GuestVaSync::with_initial_and_pin(
                fb_start_usize,
                fb_size_usize,
                Arc::clone(query),
                initial,
                pin,
            ),
            None => crate::resource::GuestVaSync::with_initial_and_transient_pinner(
                fb_start_usize,
                fb_size_usize,
                Arc::clone(query),
                initial,
                Some(Arc::clone(pinner)),
            ),
        };
        let buffer_addrs = Arc::clone(&self.buffer_addrs);
        let on_drop: Box<dyn FnOnce() + Send + Sync> = Box::new(move || {
            buffer_addrs.remove_by_id(buf_id);
        });
        let resource_inner = crate::resource::new_guest_va_sync_buffer_inner_with_drop_hook(
            Arc::clone(&self.host),
            buf_id,
            fb_size,
            fb_start,
            upload_tracker,
            guest_va_sync,
            Some(on_drop),
        );
        state.fallback_buffers.push(OverlapFallbackBuffer {
            base: fb_start,
            size: fb_size,
            buf_id,
            resource_inner,
        });
        if is_overlap {
            state.overlap_fallback_bytes = new_total;
            state.overlap_fallback_count = cur_count.saturating_add(1);
        } else {
            state.no_import_fallback_bytes = new_total;
            state.no_import_fallback_count = cur_count.saturating_add(1);
        }
        self.buffer_addrs.insert_uma_slab(fb_start, fb_size, buf_id);
        self.note_reach(buf_id, fb_start.saturating_add(fb_size));
        crate::trace::trace_uma_overlap_fallback(fb_size);
        Ok((fb_start, fb_size, buf_id))
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_guest_va_sync_fallback<T: Copy>(
        &self,
        guest_va: u64,
        min_span: u64,
        require_full_span: bool,
        span_base: u64,
        span_size: u64,
        existing: Option<(T, u64)>,
        query: &crate::exports::VirtualAllocationQueryCallback,
        reason: &'static str,
        force_transient_pin: bool,
        resolve_covering: impl Fn(&BufferAddressRegistry, &dyn HostGpu, u64, u64) -> Option<(T, u64)>,
        resolve_any: impl Fn(&BufferAddressRegistry, &dyn HostGpu, u64) -> Option<(T, u64)>,
    ) -> Result<(T, u64), &'static str> {
        let fallback_existing = |err: &'static str| {
            if require_full_span {
                if existing.is_some() {
                    Err("span_exceeds_buffer")
                } else {
                    Err(err)
                }
            } else if let Some(ex) = existing {
                Ok(ex)
            } else {
                Err(err)
            }
        };
        if self.upload_tracker.is_none() {
            return fallback_existing(reason);
        }
        let span_end = span_base.saturating_add(span_size);
        let span_rem = span_end.saturating_sub(guest_va);
        if require_full_span && span_rem < min_span {
            return Err("span_exceeds_buffer");
        }
        if let Some((_, existing_rem)) = existing
            && span_rem <= existing_rem
        {
            return if require_full_span {
                Err("span_exceeds_buffer")
            } else {
                Ok(existing.expect("checked Some"))
            };
        }
        let clamp_min_len = if require_full_span {
            min_span
        } else {
            min_span.min(span_rem).max(1)
        };
        let mut state = self
            .imported_regions
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(res) =
            resolve_covering(&self.buffer_addrs, &*self.host, guest_va, clamp_min_len)
        {
            return Ok(res);
        }
        if self
            .try_create_guest_va_sync_fallback_locked(
                &mut state,
                guest_va,
                clamp_min_len,
                query,
                reason,
                force_transient_pin,
            )
            .is_err()
        {
            return fallback_existing(reason);
        }
        drop(state);
        if require_full_span {
            resolve_covering(&self.buffer_addrs, &*self.host, guest_va, min_span)
                .ok_or("span_exceeds_buffer")
        } else {
            resolve_covering(&self.buffer_addrs, &*self.host, guest_va, min_span)
                .or_else(|| resolve_any(&self.buffer_addrs, &*self.host, guest_va))
                .ok_or("import_failed")
        }
    }

    pub(super) fn ensure_imported<T: Copy>(
        &self,
        guest_va: u64,
        min_span_bytes: u64,
        require_full_span: bool,
        resolve_covering_raw: impl Fn(
            &BufferAddressRegistry,
            &dyn HostGpu,
            u64,
            u64,
        ) -> Option<(T, u64)>,
        resolve_any_raw: impl Fn(&BufferAddressRegistry, &dyn HostGpu, u64) -> Option<(T, u64)>,
    ) -> Result<(T, u64), &'static str> {
        let min_span = min_span_bytes.max(1);
        if guest_va == 0 {
            return Err("zero_va");
        }
        for attempt in 0..3usize {
            // Translate `guest_va` through the live `UpdatePageMappingsX` backing-alias resolver
            // FIRST before consulting `BufferAddressRegistry` or attempting any import:
            // - `ContiguousBacking { backing_va }`: resolve/import/register strictly at
            //   `backing_va` inside the stable backing pool (never pinning `dest_va`).
            // - `NonContiguousOrUnmapped`: fall back cleanly to transient-pinned `GuestVaSync`
            //   at `dest_va` without permanent pins or `import_host_buffer`.
            // - `NotAliased`: resolve/import at `guest_va` directly (including static
            //   `MEM_PHYSICAL` reservations).
            let alias = if self.is_xbox {
                self.resolve_backing_alias(guest_va, min_span)
            } else {
                BackingAlias::NotAliased
            };
            let (target_va, is_non_contiguous_alias) = match alias {
                BackingAlias::ContiguousBacking { backing_va } => {
                    if backing_va == 0 || backing_va.checked_add(min_span).is_none() {
                        return Err("unmapped_va");
                    }
                    (backing_va, false)
                }
                BackingAlias::NotAliased => (guest_va, false),
                BackingAlias::NonContiguousOrUnmapped => (guest_va, true),
            };
            if self.is_xbox
                && self.rebar_resolver.is_some()
                && self
                    .try_resolve_and_register_rebar(target_va, min_span)
                    .is_some()
            {
                self.rebar_telemetry.record_uma_direct_hit();
                if let Some(res) =
                    resolve_covering_raw(&self.buffer_addrs, &*self.host, target_va, min_span)
                {
                    return Ok(res);
                }
            }
            if let Some(res) =
                resolve_covering_raw(&self.buffer_addrs, &*self.host, target_va, min_span)
            {
                return Ok(res);
            }
            let existing = resolve_any_raw(&self.buffer_addrs, &*self.host, target_va);
            let fallback_existing = |err: &'static str| {
                if require_full_span {
                    if existing.is_some() {
                        Err("span_exceeds_buffer")
                    } else {
                        Err(err)
                    }
                } else if let Some(ex) = existing {
                    Ok(ex)
                } else {
                    Err(err)
                }
            };
            if !self.is_xbox {
                return fallback_existing("unmapped_va");
            }
            let Some(query) = self.virtual_allocation_query.as_ref() else {
                return fallback_existing("no_query");
            };
            let Ok(target_va_usize) = usize::try_from(target_va) else {
                return fallback_existing("unmapped_va");
            };
            let initial_is_physical = query(target_va_usize).is_some_and(|info| info.is_physical);
            let span_cap = if initial_is_physical {
                self.max_window.min(MAX_PHYSICAL_UMA_IMPORT_WINDOW)
            } else {
                self.max_window
            };
            let (span_base, span_size) =
                match contiguous_committed_readable_span(query, target_va, min_span, span_cap) {
                    Ok(span) => span,
                    Err(err) => return fallback_existing(err),
                };
            if self.memory_pinner.is_none() {
                return fallback_existing("no_pinner");
            }
            if is_non_contiguous_alias {
                return self.ensure_guest_va_sync_fallback(
                    target_va,
                    min_span,
                    require_full_span,
                    span_base,
                    span_size,
                    existing,
                    query,
                    "physical_range",
                    true,
                    resolve_covering_raw,
                    resolve_any_raw,
                );
            }
            let Some(align) = self
                .host
                .host_memory_import_alignment()
                .filter(|&a| a != 0 && a.is_power_of_two())
            else {
                return self.ensure_guest_va_sync_fallback(
                    target_va,
                    min_span,
                    require_full_span,
                    span_base,
                    span_size,
                    existing,
                    query,
                    "no_import_align",
                    false,
                    resolve_covering_raw,
                    resolve_any_raw,
                );
            };
            let touches_physical = range_touches_physical_allocation(query, target_va, min_span);
            let window_cap = if touches_physical {
                if self.max_window == 0 {
                    0
                } else {
                    effective_uma_max_window(MAX_PHYSICAL_UMA_IMPORT_WINDOW, self.max_window, align)
                }
            } else {
                self.max_window
            };
            let maybe_window = compute_uma_auto_import_window_with_cap(
                target_va, min_span, span_base, span_size, align, window_cap,
            );
            let maybe_window = maybe_window.map(|window| {
                if !touches_physical {
                    return window;
                }
                self.raw_reach(
                    query, target_va, min_span, span_base, align, window_cap, window,
                )
            });
            let Some((win_start, win_size)) = maybe_window else {
                if touches_physical {
                    return self.ensure_guest_va_sync_fallback(
                        target_va,
                        min_span,
                        require_full_span,
                        span_base,
                        span_size,
                        existing,
                        query,
                        "physical_range",
                        true,
                        resolve_covering_raw,
                        resolve_any_raw,
                    );
                }
                return fallback_existing("unaligned");
            };
            let Some(win_end) = win_start.checked_add(win_size) else {
                return fallback_existing("unaligned");
            };
            let win_rem = win_end.saturating_sub(target_va);
            if require_full_span && win_rem < min_span {
                return Err("span_exceeds_buffer");
            }
            if let Some((_, existing_rem)) = existing
                && win_rem <= existing_rem
            {
                // No wider committed window extends past the existing buffer; keep the existing
                // entry (for best-effort callers) or fail closed (for exact-span callers).
                return if require_full_span {
                    Err("span_exceeds_buffer")
                } else {
                    Ok(existing.expect("checked Some"))
                };
            }
            if !is_committed_readable_guest_range(query, win_start, win_size) {
                return fallback_existing("unreadable");
            }
            let clamp_min_len = if require_full_span {
                min_span
            } else {
                min_span.min(win_rem).max(1)
            };
            let mut state = self
                .imported_regions
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            // Double-checked locking prevents duplicate concurrent imports of the same region.
            if self.is_xbox
                && self.rebar_resolver.is_some()
                && self
                    .try_resolve_and_register_rebar(target_va, min_span)
                    .is_some()
            {
                self.rebar_telemetry.record_uma_direct_hit();
                if let Some(res) =
                    resolve_covering_raw(&self.buffer_addrs, &*self.host, target_va, min_span)
                {
                    return Ok(res);
                }
            }
            if let Some(res) =
                resolve_covering_raw(&self.buffer_addrs, &*self.host, target_va, min_span)
            {
                return Ok(res);
            }
            let import_res = self.try_import_clamped_slab_locked(
                &mut state.slabs,
                target_va_usize,
                clamp_min_len,
                win_start,
                win_end,
                align,
            );
            if import_res == Err("alias_changed") && attempt + 1 < 3 {
                drop(state);
                continue;
            }
            let normalized_res = import_res.map_err(|err| {
                if err == "alias_changed" {
                    "physical_range"
                } else {
                    err
                }
            });
            if let Err(err) = normalized_res
                && (!matches!(
                    err,
                    "import_overlap" | "import_unsupported" | "physical_range"
                ) || self
                    .try_create_guest_va_sync_fallback_locked(
                        &mut state,
                        target_va,
                        clamp_min_len,
                        query,
                        err,
                        err == "physical_range",
                    )
                    .is_err())
            {
                return fallback_existing(err);
            }
            drop(state);
            return if require_full_span {
                resolve_covering_raw(&self.buffer_addrs, &*self.host, target_va, min_span)
                    .ok_or("span_exceeds_buffer")
            } else {
                resolve_covering_raw(&self.buffer_addrs, &*self.host, target_va, min_span)
                    .or_else(|| resolve_any_raw(&self.buffer_addrs, &*self.host, target_va))
                    .ok_or("import_failed")
            };
        }
        Err("physical_range")
    }

    /// Same as [`Self::resolve_or_import_slab`], also returning the exact resolved `effective_va`
    /// (`backing_va` for `ContiguousBacking`, or `va` for `NotAliased`) so callers pairing the
    /// slab offset with a CPU-mapped address stay consistent even across concurrent remaps.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn resolve_or_import_slab_with_va(
        &self,
        va: u64,
        size: u64,
    ) -> Option<(BufferId, u64, u64)> {
        if !self.is_xbox || va == 0 || size == 0 || size > self.max_window {
            return None;
        }
        let _ = va.checked_add(size)?;
        let query = self.virtual_allocation_query.as_ref();
        let align = self
            .host
            .host_memory_import_alignment()
            .filter(|&a| a != 0 && a.is_power_of_two());
        for attempt in 0..3usize {
            let target_va = match self.resolve_backing_alias(va, size) {
                BackingAlias::ContiguousBacking { backing_va } => {
                    if backing_va == 0 {
                        return None;
                    }
                    let _ = backing_va.checked_add(size)?;
                    backing_va
                }
                BackingAlias::NonContiguousOrUnmapped => return None,
                BackingAlias::NotAliased => va,
            };
            if let Some(slab) = self.try_resolve_and_register_rebar(target_va, size) {
                self.rebar_telemetry.record_uma_direct_hit();
                return Some((slab.buffer_id, target_va - slab.base_va as u64, target_va));
            }
            let align = align?;
            let query = query?;
            self.memory_pinner.as_ref()?;
            {
                let state = self
                    .imported_regions
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                if let Some((buf_id, offset)) =
                    Self::find_covering_slab(&state.slabs, target_va, size)
                {
                    return Some((buf_id, offset, target_va));
                }
            }
            let target_va_usize = usize::try_from(target_va).ok()?;
            let initial_is_physical = query(target_va_usize).is_some_and(|info| info.is_physical);
            let span_cap = if initial_is_physical {
                self.max_window.min(MAX_PHYSICAL_UMA_IMPORT_WINDOW)
            } else {
                self.max_window
            };
            let (span_base, span_size) =
                contiguous_committed_readable_span(query, target_va, size, span_cap).ok()?;
            let touches_physical = range_touches_physical_allocation(query, target_va, size);
            let window_cap = if touches_physical {
                if self.max_window == 0 {
                    0
                } else {
                    effective_uma_max_window(MAX_PHYSICAL_UMA_IMPORT_WINDOW, self.max_window, align)
                }
            } else {
                self.max_window
            };
            let (win_start, win_size) = compute_uma_auto_import_window_with_cap(
                target_va, size, span_base, span_size, align, window_cap,
            )?;
            let win_end = win_start.checked_add(win_size)?;
            if win_end.saturating_sub(target_va) < size {
                return None;
            }
            if !is_committed_readable_guest_range(query, win_start, win_size) {
                return None;
            }
            let mut state = self
                .imported_regions
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Some((buf_id, offset)) = Self::find_covering_slab(&state.slabs, target_va, size)
            {
                return Some((buf_id, offset, target_va));
            }
            match self.try_import_clamped_slab_locked(
                &mut state.slabs,
                target_va_usize,
                size,
                win_start,
                win_end,
                align,
            ) {
                Ok((slab_base, _slab_size, buf_id)) => {
                    return Some((buf_id, target_va - slab_base, target_va));
                }
                Err("alias_changed") if attempt + 1 < 3 => continue,
                Err(_) => return None,
            }
        }
        None
    }

    /// Resolve a covering host slab strictly owned by `self` for `[va .. va + size)`, or
    /// auto-import a gap-clamped committed readable Xbox UMA slab covering it.
    ///
    /// Translates `va` through `backing_alias_resolver` first:
    /// - `ContiguousBacking { backing_va }`: resolves or imports a slab covering `backing_va` in
    ///   the stable backing pool (never pinning or importing `dest_va`).
    /// - `NonContiguousOrUnmapped`: returns `None` so callers fall back to transient-pinned
    ///   `GuestVaSync`.
    /// - `NotAliased`: resolves or imports a slab covering `va` directly (including static
    ///   `MEM_PHYSICAL` allocations).
    ///
    /// Returns `Some((slab_buf_id, effective_va - slab_base))` only when `slab_buf_id` is owned
    /// by `self`, guaranteeing that any resource retaining `Arc<UmaAutoImporter>` strictly
    /// outlives the underlying host buffer. Never aliases unrelated entries in
    /// `BufferAddressRegistry`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn resolve_or_import_slab(&self, va: u64, size: u64) -> Option<(BufferId, u64)> {
        self.resolve_or_import_slab_with_va(va, size)
            .map(|(buf_id, offset, _)| (buf_id, offset))
    }

    /// Resolve a guest VA to `(BufferId, offset, remaining_size)` covering at least
    /// `min_span_bytes`, auto-importing a covering committed readable Xbox UMA window on miss.
    pub fn resolve_or_auto_import_buffer(
        &self,
        guest_va: u64,
        min_span_bytes: u64,
    ) -> Result<(BufferId, u64, u64), &'static str> {
        self.ensure_imported(
            guest_va,
            min_span_bytes,
            true,
            |reg, _host, va, span| {
                reg.resolve_covering_raw(va, span)
                    .map(|(id, off, rem)| ((id, off), rem))
            },
            |reg, _host, va| reg.resolve_raw(va).map(|(id, off, rem)| ((id, off), rem)),
        )
        .map(|((id, off), rem)| (id, off, rem))
    }

    /// Resolve a guest VA to
    /// `(BufferId, host_device_address, remaining_size, is_uma_slab, is_rebar_coherent)`,
    /// auto-importing a committed readable Xbox UMA window on miss (or resolving directly through
    /// `rebar_resolver` without host import).
    pub fn resolve_or_auto_import_host_address_with_rebar_provenance(
        &self,
        guest_va: u64,
        min_span_bytes: u64,
    ) -> Result<(BufferId, u64, u64, bool, bool), &'static str> {
        self.ensure_imported(
            guest_va,
            min_span_bytes,
            false,
            |reg, host, va, span| {
                reg.resolve_host_address_covering_raw_with_full_provenance(host, va, span)
                    .map(|(id, addr, rem, prov)| {
                        ((id, addr, prov.is_uma_slab, prov.is_rebar_coherent), rem)
                    })
            },
            |reg, host, va| {
                reg.resolve_host_address_raw_with_full_provenance(host, va)
                    .map(|(id, addr, rem, prov)| {
                        ((id, addr, prov.is_uma_slab, prov.is_rebar_coherent), rem)
                    })
            },
        )
        .map(|((id, addr, is_uma, is_rebar), rem)| (id, addr, rem, is_uma, is_rebar))
    }

    /// Resolve a guest VA to `(BufferId, host_device_address, remaining_size, is_uma_slab)`,
    /// auto-importing a committed readable Xbox UMA window on miss or when a prior capped window
    /// ends before `min_span_bytes` inside a larger committed guest region.
    pub fn resolve_or_auto_import_host_address_with_provenance(
        &self,
        guest_va: u64,
        min_span_bytes: u64,
    ) -> Result<(BufferId, u64, u64, bool), &'static str> {
        self.resolve_or_auto_import_host_address_with_rebar_provenance(guest_va, min_span_bytes)
            .map(|(id, addr, rem, is_uma, _)| (id, addr, rem, is_uma))
    }

    /// Resolve a guest VA to `(host_device_address, remaining_size)`, auto-importing a committed
    /// readable Xbox UMA window on miss or when a prior capped window ends before `min_span_bytes`
    /// inside a larger committed guest region.
    pub fn resolve_or_auto_import_host_address(
        &self,
        guest_va: u64,
        min_span_bytes: u64,
    ) -> Result<(u64, u64), &'static str> {
        self.resolve_or_auto_import_host_address_with_provenance(guest_va, min_span_bytes)
            .map(|(_, addr, rem, _)| (addr, rem))
    }
}

impl UmaAutoImporter {
    /// Returns `true` when this importer holds pending slabs or fallback buffers
    /// that must be drained after host quiescence.
    pub(crate) fn has_pending_imports(&self) -> bool {
        let state = self
            .imported_regions
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        !state.slabs.is_empty() || !state.fallback_buffers.is_empty()
    }

    /// Destroy all pending slabs and fallback buffers after the caller has
    /// already confirmed host quiescence via `host.wait_idle()`.
    pub(crate) fn drain_after_quiesce(&self) {
        let (fallback_buffers, slabs) = {
            let mut state = self
                .imported_regions
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            (
                std::mem::take(&mut state.fallback_buffers),
                std::mem::take(&mut state.slabs),
            )
        };
        for fb in fallback_buffers {
            drop(fb.resource_inner);
        }
        for slab in slabs {
            self.buffer_addrs.remove_by_id(slab.buf_id);
            self.host.destroy_buffer(slab.buf_id);
            drop(slab.pin);
            drop(slab.range_guard);
        }
    }

    /// Fail closed when `host.wait_idle()` fails during device teardown,
    /// leaking pins, range guards, and fallback `Arc<ResourceInner>` rather
    /// than tearing down potentially live GPU memory.
    pub(crate) fn fail_closed_on_quiesce_failure(&self) {
        let (fallback_buffers, slabs) = {
            let mut state = self
                .imported_regions
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            (
                std::mem::take(&mut state.fallback_buffers),
                std::mem::take(&mut state.slabs),
            )
        };
        for fb in fallback_buffers {
            std::mem::forget(fb);
        }
        for slab in slabs {
            std::mem::forget(slab.pin);
            std::mem::forget(slab.range_guard);
        }
    }
}

impl Drop for UmaAutoImporter {
    fn drop(&mut self) {
        let state = self
            .imported_regions
            .get_mut()
            .unwrap_or_else(|p| p.into_inner());
        if !state.slabs.is_empty() || !state.fallback_buffers.is_empty() {
            if self.host.wait_idle().is_ok() {
                // Dropping `OverlapFallbackBuffer` drops `Arc<ResourceInner>`, which destroys the
                // host Upload buffer before dropping `GuestVaSync`'s pin (or defers both until any
                // in-flight `UploadTracker::flush_all_mapped` releases its temporary `Arc`).
                for fb in state.fallback_buffers.drain(..) {
                    drop(fb.resource_inner);
                }
                for slab in state.slabs.drain(..) {
                    self.buffer_addrs.remove_by_id(slab.buf_id);
                    self.host.destroy_buffer(slab.buf_id);
                    drop(slab.pin);
                    drop(slab.range_guard);
                }
            } else {
                // Wait failed: leak both fallback `Arc<ResourceInner>` (which owns both the host
                // buffer handle and the `GuestVaSync` pin) and slab pins/guards so no live GPU
                // buffer or pinned guest range is torn down prematurely.
                for fb in state.fallback_buffers.drain(..) {
                    std::mem::forget(fb);
                }
                for slab in state.slabs.drain(..) {
                    std::mem::forget(slab.pin);
                    std::mem::forget(slab.range_guard);
                }
            }
        }
    }
}
