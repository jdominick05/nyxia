//! Device-owned GPU VA->BDA table ring owner, dedicated separate zero/sink sentinel buffers,
//! transfer -> shader-read visibility barrier, and timeline-deferred buffer retirement via
//! [`DeferredBufferReaper`] (`#932`).

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use gantry_host_api::command::{Barrier, BufferCopy, BufferRange, CommandListKind};
use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use gantry_host_api::{BufferId, CommandListId, GpuError, GpuResult, HostGpu};

use super::snapshot::{
    VaLookupResult, VaTableBuildStats, VaTableSnapshot, build_va_table_snapshot_with_overrides,
};
use super::{VA_SENTINEL_ALLOC_BYTES, VaTableBinding, VaTableHeader};
use crate::cmdlist::shadow_arena::{ShadowArenaOwner, ShadowVaOverride};
use crate::cmdlist::uma::{BufferAddressRegistry, RawBackingEntry, UmaAutoImporter};
use crate::enhanced_barriers::adapt_global_barrier_for_kind;
use crate::exports::BackingAlias;
use crate::resource::DeferredBufferReaper;
use crate::rt_control::{
    DiagPsbUmaMode, FVA_MISS_KIND_NONZERO_READ_MISS, FvaMissSample, RtControlState,
};

/// Granularity used when demand-importing readable `F_va` miss pages (64 KiB).
const FVA_DEMAND_IMPORT_PAGE_BYTES: u64 = 64 * 1024;
/// Maximum distinct 64 KiB pages demand-imported during one miss-sample readback.
const MAX_FVA_DEMAND_IMPORTS_PER_READBACK: usize = 8;
/// Maximum entries kept in the negative cache for unimportable missed pages.
const MAX_FVA_MISS_BACKOFF_ENTRIES: usize = 256;
/// Initial retry cooldown (ms) after a failed demand-import attempt.
const FVA_MISS_BACKOFF_BASE_MS: u64 = 100;
/// Maximum retry cooldown (ms) for repeated failed demand-import attempts.
const FVA_MISS_BACKOFF_MAX_MS: u64 = 5_000;

#[derive(Default)]
struct FvaMissImportBackoff {
    entries: HashMap<u64, (u32, Instant)>,
}

impl FvaMissImportBackoff {
    fn should_try(&mut self, page_va: u64, now: Instant) -> bool {
        match self.entries.get(&page_va) {
            Some(&(_, next_retry)) => now >= next_retry,
            None => true,
        }
    }

    fn record_success(&mut self, page_va: u64) {
        self.entries.remove(&page_va);
    }

    fn record_failure(&mut self, page_va: u64, now: Instant) {
        let failures = self
            .entries
            .get(&page_va)
            .map_or(1, |&(prev, _)| prev.saturating_add(1));
        if !self.entries.contains_key(&page_va)
            && self.entries.len() >= MAX_FVA_MISS_BACKOFF_ENTRIES
        {
            self.entries
                .retain(|_, &mut (_, next_retry)| now < next_retry);
            if self.entries.len() >= MAX_FVA_MISS_BACKOFF_ENTRIES
                && let Some((&oldest_page, _)) = self
                    .entries
                    .iter()
                    .min_by_key(|&(_, &(_, next_retry))| next_retry)
            {
                self.entries.remove(&oldest_page);
            }
        }
        let exp = failures.saturating_sub(1).min(6);
        let delay_ms =
            (FVA_MISS_BACKOFF_BASE_MS.saturating_mul(1u64 << exp)).min(FVA_MISS_BACKOFF_MAX_MS);
        self.entries
            .insert(page_va, (failures, now + Duration::from_millis(delay_ms)));
    }
}

fn raw_entries_cover(entries: &[RawBackingEntry], va: u64) -> bool {
    va != 0
        && entries.iter().any(|e| {
            e.base != 0 && e.size != 0 && va >= e.base && va < e.base.saturating_add(e.size)
        })
}

/// Canonical transfer -> shader-read [`GlobalBarrier`] making newly uploaded GPU VA->BDA table
/// bytes visible to all shader stages (including compute, vertex, pixel, and task/mesh stages,
/// which [`SyncStages`] covers through [`SyncStages::ALL`]) before dependent dispatches or draws
/// read the table via `PhysicalStorageBuffer` (`#931`).
#[must_use]
pub const fn va_table_upload_visibility_barrier() -> GlobalBarrier {
    GlobalBarrier {
        before: SyncStages::COPY,
        before_access: MemoryAccess::COPY_WRITE,
        after: SyncStages::ALL,
        after_access: MemoryAccess::SHADER_READ,
    }
}

/// Queue-kind-adapted variant of [`va_table_upload_visibility_barrier`], preserving
/// `COPY / COPY_WRITE -> ALL / SHADER_READ` across `Graphics`, `Compute`, and `Copy` command
/// lists via [`adapt_global_barrier_for_kind`].
#[must_use]
pub const fn va_table_upload_visibility_barrier_for_kind(
    cmd_kind: CommandListKind,
) -> GlobalBarrier {
    adapt_global_barrier_for_kind(va_table_upload_visibility_barrier(), cmd_kind)
}

#[derive(Clone, Copy, Debug)]
struct SentinelBuffers {
    zero_buf: BufferId,
    zero_bda: u64,
    sink_buf: BufferId,
    sink_bda: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TableStorageKind {
    HostUpload,
    DeviceLocal,
}

/// Read-only build counters for [`GpuVaTableOwner`], tracking every actual CPU snapshot build
/// (excluding fast-path cache hits) and how many rebuilt a `(mutation_generation,
/// shadow_generation)` pair already built recently for the same table slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VaTableBuildCounts {
    /// Total CPU VA-table snapshot builds performed across upload and device-local copy paths.
    pub total: u64,
    /// Subset of [`Self::total`] whose `(mutation_generation, shadow_generation)` pair was
    /// already present in that slot's bounded recent-build history.
    pub repeat_generation: u64,
}

#[cfg(test)]
pub(super) const RECENT_BUILD_HISTORY_CAPACITY: usize = 64;
#[cfg(not(test))]
const RECENT_BUILD_HISTORY_CAPACITY: usize = 64;

/// Bounded per-slot history of recently built `(mutation_generation, shadow_generation)` pairs.
///
/// With monotonic generations, a 64-entry window covers the latest pair plus in-flight
/// out-of-order completions. A repeat can false-negative only if more than 64 distinct
/// generations interleave between two builds of the same pair.
#[derive(Default)]
struct RecentBuildGenerations {
    entries: VecDeque<(u64, u64)>,
}

impl RecentBuildGenerations {
    /// Return `true` if `(mutation_generation, shadow_generation)` is already in the recent
    /// window; otherwise record it (evicting the oldest entry when full) and return `false`.
    fn record(&mut self, mutation_generation: u64, shadow_generation: u64) -> bool {
        let pair = (mutation_generation, shadow_generation);
        if self.entries.contains(&pair) {
            return true;
        }
        if self.entries.len() >= RECENT_BUILD_HISTORY_CAPACITY {
            self.entries.pop_front();
        }
        self.entries.push_back(pair);
        false
    }
}

#[derive(Default)]
struct GpuVaTableOwnerState {
    sentinels: Option<SentinelBuffers>,
    active_binding: Option<VaTableBinding>,
    active_storage: Option<TableStorageKind>,
    latest_snapshot: Option<Arc<VaTableSnapshot>>,
    shadow_safe_active_binding: Option<VaTableBinding>,
    shadow_safe_active_storage: Option<TableStorageKind>,
    shadow_safe_latest_snapshot: Option<Arc<VaTableSnapshot>>,
    builds_total: u64,
    repeat_gen_builds_total: u64,
    normal_recent_builds: RecentBuildGenerations,
    shadow_safe_recent_builds: RecentBuildGenerations,
    /// Versions published by `VaTableUpload::commit_after_submit`.
    #[cfg(test)]
    published_versions: Vec<u64>,
    next_version: u64,
    retired_for_drop: bool,
}

impl GpuVaTableOwnerState {
    fn record_build(
        &mut self,
        shadow_safe: bool,
        mutation_generation: u64,
        shadow_generation: u64,
    ) -> bool {
        let history = if shadow_safe {
            &mut self.shadow_safe_recent_builds
        } else {
            &mut self.normal_recent_builds
        };
        let repeat = history.record(mutation_generation, shadow_generation);
        self.builds_total = self.builds_total.saturating_add(1);
        if repeat {
            self.repeat_gen_builds_total = self.repeat_gen_builds_total.saturating_add(1);
        }
        repeat
    }
}

struct PendingDeviceLocalTable {
    binding: VaTableBinding,
    snapshot: Arc<VaTableSnapshot>,
    staging: (BufferId, u64),
    owner_state: Arc<Mutex<GpuVaTableOwnerState>>,
    shadow_safe: bool,
}

/// Submission-gated RAII upload handle returned by [`GpuVaTableOwner::sync_snapshot_with_copy`].
///
/// # Submission-Publication Contract (`#934` / `#935`)
///
/// Recording `copy_buffer` + visibility barrier into a command list does **not** publish the new
/// device-local table into [`GpuVaTableOwner::current_va_table_binding`] yet:
///
/// 1. The command list that recorded the copy binds [`Self::binding`] directly for its own
///    subsequent dispatches/draws (which are ordered after the copy via the recorded barrier).
/// 2. Other queues calling [`GpuVaTableOwner::current_va_table_binding`] continue observing only
///    previously *committed* (submitted or host-written) tables, never an uncopied buffer.
/// 3. Once `HostGpu::submit` accepts the command list containing the copy, the caller invokes
///    [`Self::commit_after_submit`], which publishes [`Self::binding`] as the active device-local
///    binding (retiring any superseded table buffer and the transient staging buffer through
///    [`DeferredBufferReaper`]).
/// 4. If the command list is reset, dropped, or fails to submit without calling
///    [`Self::commit_after_submit`], dropping [`VaTableUpload`] (or calling [`Self::discard`])
///    leaves `active_binding` untouched so subsequent syncs self-heal cleanly and retires both the
///    unsubmitted table buffer and staging buffer through [`DeferredBufferReaper`].
pub struct VaTableUpload {
    /// Immutable GPU VA->BDA table binding valid within the recording command list after its
    /// recorded copy + visibility barrier.
    pub binding: VaTableBinding,
    /// `true` when this call recorded a fresh GPU copy + visibility barrier; `false` when the
    /// already-committed device-local snapshot matched the current registry generation.
    pub uploaded_new_version: bool,
    host: Arc<dyn HostGpu>,
    reaper: Arc<DeferredBufferReaper>,
    pending: Option<PendingDeviceLocalTable>,
}

impl VaTableUpload {
    /// Publish this submitted device-local table into [`GpuVaTableOwner::current_va_table_binding`]
    /// and retire any superseded previous table buffer plus the transient staging buffer through
    /// [`DeferredBufferReaper`].
    ///
    /// Call **only after** `HostGpu::submit` succeeds for the command list carrying the copy.
    pub fn commit_after_submit(mut self) {
        let Some(pending) = self.pending.take() else {
            return;
        };
        let mut to_retire: Vec<(BufferId, u64)> = Vec::with_capacity(2);
        {
            let mut state = pending
                .owner_state
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let state = &mut *state;
            let (slot_binding, slot_storage, slot_snapshot) = if pending.shadow_safe {
                (
                    &mut state.shadow_safe_active_binding,
                    &mut state.shadow_safe_active_storage,
                    &mut state.shadow_safe_latest_snapshot,
                )
            } else {
                (
                    &mut state.active_binding,
                    &mut state.active_storage,
                    &mut state.latest_snapshot,
                )
            };
            let should_publish = !state.retired_for_drop
                && slot_binding
                    .is_none_or(|cur| pending.binding.header.version > cur.header.version);
            if should_publish {
                #[cfg(test)]
                state
                    .published_versions
                    .push(pending.binding.header.version);
                if let Some(prev) = slot_binding.replace(pending.binding) {
                    to_retire.push((prev.table_buffer, prev.table_byte_size));
                }
                *slot_storage = Some(TableStorageKind::DeviceLocal);
                *slot_snapshot = Some(pending.snapshot);
            } else {
                to_retire.push((
                    pending.binding.table_buffer,
                    pending.binding.table_byte_size,
                ));
            }
        }
        to_retire.push(pending.staging);
        for (buf_id, size) in to_retire {
            self.reaper.retire_buffer(&*self.host, buf_id, size);
        }
    }

    /// Discard an unsubmitted or failed copy upload without touching the owner's active binding,
    /// retiring both the unsubmitted table buffer and staging buffer through
    /// [`DeferredBufferReaper`].
    pub fn discard(mut self) {
        if let Some(pending) = self.pending.take() {
            self.reaper.retire_buffer(
                &*self.host,
                pending.binding.table_buffer,
                pending.binding.table_byte_size,
            );
            self.reaper
                .retire_buffer(&*self.host, pending.staging.0, pending.staging.1);
        }
    }
}

impl Drop for VaTableUpload {
    fn drop(&mut self) {
        if let Some(pending) = self.pending.take() {
            self.reaper.retire_buffer(
                &*self.host,
                pending.binding.table_buffer,
                pending.binding.table_byte_size,
            );
            self.reaper
                .retire_buffer(&*self.host, pending.staging.0, pending.staging.1);
        }
    }
}

#[derive(Clone)]
struct CachedVaTableSnapshot {
    mutation_generation: u64,
    shadow_generation: u64,
    snapshot: Arc<VaTableSnapshot>,
    payload: Arc<[u8]>,
}

#[derive(Default)]
struct SnapshotCacheState {
    latest: Option<CachedVaTableSnapshot>,
    in_flight: bool,
}

#[derive(Default)]
struct SnapshotCacheSlot {
    state: Mutex<SnapshotCacheState>,
    ready: Condvar,
}

/// Panic-safe single-flight guard ensuring `in_flight` is cleared and waiters wake even if
/// snapshot building unwinds.
struct InFlightGuard<'a> {
    slot: &'a SnapshotCacheSlot,
    built: Option<CachedVaTableSnapshot>,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        let mut state = self.slot.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = self.built.take() {
            state.latest = Some(entry);
        }
        state.in_flight = false;
        drop(state);
        self.slot.ready.notify_all();
    }
}

/// Device-scoped GPU owner for versioned immutable Guest-VA -> Host-BDA translation tables and
/// dedicated read-only zero / writable scratch-sink OOB sentinel buffers.
///
/// - **Dedicated separate sentinels:** `zero_sentinel` (`68 KiB`, read-only zero-filled) and
///   `sink_sentinel` (`68 KiB`, separate writable device-local scratch sink) are allocated lazily
///   on first sync so unused devices incur zero overhead, and are never aliased.
/// - **Cached & single-flight CPU snapshots:** Each slot (`normal` and `shadow_safe`) caches the
///   latest immutable `(Arc<VaTableSnapshot>, Arc<[u8]>)` keyed by the snapshot's actual
///   `(mutation_generation, shadow_generation)` behind a per-slot single-flight gate strictly
///   outside `self.state` so concurrent recordings deduplicate to one CPU build and
///   `current_va_table_binding()` never stalls behind snapshot building.
/// - **Immutable per-submission table versions:** Each dirty sync allocates a fresh immutable GPU
///   table buffer (carrying its monotonic `version` in [`VaTableHeader::version`]), and retires
///   superseded buffers via [`DeferredBufferReaper`] (backed by `DeviceTimeline` epochs and
///   submission tickets — never mutating or freeing a buffer still referenced by an open or
///   in-flight submission).
pub struct GpuVaTableOwner {
    host: Arc<dyn HostGpu>,
    buffer_addrs: Arc<BufferAddressRegistry>,
    deferred_buffer_reaper: Arc<DeferredBufferReaper>,
    shadow_arena: OnceLock<(Arc<ShadowArenaOwner>, Arc<RtControlState>)>,
    uma_importer: OnceLock<Weak<UmaAutoImporter>>,
    miss_import_backoff: Mutex<FvaMissImportBackoff>,
    normal_snapshot_cache: SnapshotCacheSlot,
    shadow_safe_snapshot_cache: SnapshotCacheSlot,
    #[cfg(test)]
    build_hook: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    state: Arc<Mutex<GpuVaTableOwnerState>>,
}

impl GpuVaTableOwner {
    /// Construct a new lazily-initialized [`GpuVaTableOwner`] wired to the device's
    /// [`BufferAddressRegistry`] and [`DeferredBufferReaper`].
    #[must_use]
    pub fn new(
        host: Arc<dyn HostGpu>,
        buffer_addrs: Arc<BufferAddressRegistry>,
        deferred_buffer_reaper: Arc<DeferredBufferReaper>,
    ) -> Self {
        Self {
            host,
            buffer_addrs,
            deferred_buffer_reaper,
            shadow_arena: OnceLock::new(),
            uma_importer: OnceLock::new(),
            miss_import_backoff: Mutex::new(FvaMissImportBackoff::default()),
            normal_snapshot_cache: SnapshotCacheSlot::default(),
            shadow_safe_snapshot_cache: SnapshotCacheSlot::default(),
            #[cfg(test)]
            build_hook: Mutex::new(None),
            state: Arc::new(Mutex::new(GpuVaTableOwnerState::default())),
        }
    }

    /// Attach a weak reference to the device's [`UmaAutoImporter`] so readable `F_va` miss
    /// samples can demand-import committed guest 64 KiB pages outside `self.state`.
    pub fn attach_uma_importer(&self, importer: Weak<UmaAutoImporter>) {
        let _ = self.uma_importer.set(importer);
    }

    /// Demand-import a bounded batch of committed readable 64 KiB pages referenced by non-zero
    /// `F_va` read-miss samples (including `sparse_aliases` / `backing_alias_resolver` backing
    /// VAs missing from `base_map`).
    ///
    /// Executes strictly outside `self.state` and `self.miss_import_backoff` locks, returns `0`
    /// immediately when no readable read-miss samples are present, and applies a bounded
    /// exponential-backoff negative cache to unimportable pages.
    ///
    /// Returns the number of pages that resolved or imported successfully.
    pub fn demand_import_miss_samples(&self, samples: &[FvaMissSample]) -> usize {
        if samples.is_empty()
            || !samples
                .iter()
                .any(|s| s.kind == FVA_MISS_KIND_NONZERO_READ_MISS && s.guest_va != 0)
        {
            return 0;
        }
        let Some(importer) = self.uma_importer.get().and_then(Weak::upgrade) else {
            return 0;
        };
        let vt = self
            .latest_shadow_safe_snapshot()
            .or_else(|| self.latest_snapshot());
        let raw = self.buffer_addrs.snapshot_raw_state();
        let page_mask = !(FVA_DEMAND_IMPORT_PAGE_BYTES - 1);
        let now = Instant::now();
        let mut to_import: Vec<u64> = Vec::with_capacity(MAX_FVA_DEMAND_IMPORTS_PER_READBACK);
        let mut backoff = self
            .miss_import_backoff
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let push_candidate = |out: &mut Vec<u64>, backoff: &mut FvaMissImportBackoff, page: u64| {
            if page != 0
                && out.len() < MAX_FVA_DEMAND_IMPORTS_PER_READBACK
                && !out.contains(&page)
                && backoff.should_try(page, now)
            {
                out.push(page);
            }
        };

        for sample in samples {
            if to_import.len() >= MAX_FVA_DEMAND_IMPORTS_PER_READBACK {
                break;
            }
            if sample.kind != FVA_MISS_KIND_NONZERO_READ_MISS || sample.guest_va == 0 {
                continue;
            }
            let access = u64::from(sample.access_bytes.max(1));
            let in_vt = vt.as_ref().is_some_and(|table| {
                matches!(
                    table.lookup_guest_va(sample.guest_va, access),
                    VaLookupResult::Hit { .. }
                )
            });
            if in_vt {
                continue;
            }
            if let Some(alias) = raw.sparse_aliases.iter().find(|a| {
                a.byte_len != 0
                    && sample.guest_va >= a.dest_va
                    && sample.guest_va < a.dest_va.saturating_add(a.byte_len)
            }) {
                let backing_va = alias
                    .backing_va
                    .saturating_add(sample.guest_va - alias.dest_va);
                if backing_va != 0 && !raw_entries_cover(&raw.entries, backing_va) {
                    push_candidate(&mut to_import, &mut backoff, backing_va & page_mask);
                }
            } else if let Some(resolver) = raw.backing_alias_resolver.as_ref()
                && let BackingAlias::ContiguousBacking { backing_va } =
                    resolver(sample.guest_va, access)
            {
                if backing_va != 0 && !raw_entries_cover(&raw.entries, backing_va) {
                    push_candidate(&mut to_import, &mut backoff, backing_va & page_mask);
                }
            } else if !raw_entries_cover(&raw.entries, sample.guest_va) {
                push_candidate(&mut to_import, &mut backoff, sample.guest_va & page_mask);
            }
        }
        drop(backoff);
        drop(raw);
        drop(vt);

        if to_import.is_empty() {
            return 0;
        }

        let mut imported = 0usize;
        for page in to_import {
            let ok = importer
                .resolve_or_auto_import_host_address(page, FVA_DEMAND_IMPORT_PAGE_BYTES)
                .is_ok();
            let mut backoff = self
                .miss_import_backoff
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if ok {
                backoff.record_success(page);
                imported += 1;
            } else {
                backoff.record_failure(page, Instant::now());
            }
        }
        imported
    }

    /// Attach the device-scoped [`ShadowArenaOwner`] and [`RtControlState`] so `ShadowArena`
    /// mode overrides shadowed slab entries in the GPU VA->BDA table and bumps the cache key on
    /// shadow creation/eviction (`#1015`).
    pub fn attach_shadow_arena(
        &self,
        shadow_arena: Arc<ShadowArenaOwner>,
        rt_control: Arc<RtControlState>,
    ) {
        let _ = self.shadow_arena.set((shadow_arena, rt_control));
    }

    /// Active shadow-arena generation governing VA-table snapshot caching (`0` when `Off`,
    /// unattached, or before any shadow has been created).
    #[inline]
    #[must_use]
    pub fn active_shadow_generation(&self) -> u64 {
        let Some((sa, rt)) = self.shadow_arena.get() else {
            return 0;
        };
        if rt.diag_psb_uma_mode() == DiagPsbUmaMode::ShadowArena {
            sa.generation()
        } else {
            0
        }
    }

    fn snapshot_active_shadow_overrides(
        &self,
    ) -> (
        u64,
        Option<std::collections::HashMap<BufferId, ShadowVaOverride>>,
    ) {
        let Some((sa, rt)) = self.shadow_arena.get() else {
            return (0, None);
        };
        if rt.diag_psb_uma_mode() != DiagPsbUmaMode::ShadowArena {
            return (0, None);
        }
        let shadow_gen = sa.generation();
        if !sa.has_any() {
            return (shadow_gen, None);
        }
        (shadow_gen, Some(sa.snapshot_va_overrides()))
    }

    /// Return the latest committed, read-only [`VaTableBinding`] for `#934`/`#935` private root
    /// constant binding without mutating GPU state, or `None` if no snapshot has been committed.
    #[must_use]
    pub fn current_va_table_binding(&self) -> Option<VaTableBinding> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .active_binding
    }

    /// Return the latest committed shadow-safe [`VaTableBinding`] (excluding unshadowed UMA
    /// slabs, `#1036`), if any.
    #[must_use]
    pub fn current_shadow_safe_va_table_binding(&self) -> Option<VaTableBinding> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .shadow_safe_active_binding
    }

    #[cfg(test)]
    pub(crate) fn published_versions_for_test(&self) -> Vec<u64> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .published_versions
            .clone()
    }

    /// Return owner-level CPU VA-table snapshot build counts (excluding fast-path cache hits).
    #[must_use]
    pub fn build_counts(&self) -> VaTableBuildCounts {
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        VaTableBuildCounts {
            total: state.builds_total,
            repeat_generation: state.repeat_gen_builds_total,
        }
    }

    #[cfg(test)]
    pub(super) fn record_build_for_test(
        &self,
        shadow_safe: bool,
        mutation_generation: u64,
        shadow_generation: u64,
    ) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.record_build(shadow_safe, mutation_generation, shadow_generation)
    }

    #[cfg(test)]
    pub(super) fn set_build_hook_for_test(&self, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.build_hook.lock().unwrap_or_else(|p| p.into_inner()) = hook;
    }

    /// Return a cached `(Arc<VaTableSnapshot>, Arc<[u8]>)` for the current
    /// `(mutation_generation, shadow_generation)` of the selected slot, or single-flight build
    /// and cache a fresh immutable versionless snapshot outside `self.state` (`version` is
    /// carried per upload in [`VaTableHeader::version`]).
    ///
    /// When `force` is `true`, waits for any in-flight build on this slot to finish and then
    /// always performs a fresh build, replacing the cached entry.
    ///
    /// Lock discipline: never acquires `self.state` while holding `slot.state`, so
    /// [`Self::current_va_table_binding`] never stalls behind snapshot building or waiting callers.
    fn get_or_build_snapshot(&self, shadow_safe: bool, force: bool) -> CachedVaTableSnapshot {
        let slot = if shadow_safe {
            &self.shadow_safe_snapshot_cache
        } else {
            &self.normal_snapshot_cache
        };
        let mut guard = {
            let mut state = slot.state.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if !force {
                    let current_gen = self.buffer_addrs.mutation_generation();
                    let current_shadow_gen = self.active_shadow_generation();
                    if let Some(ref cached) = state.latest
                        && cached.mutation_generation == current_gen
                        && cached.shadow_generation == current_shadow_gen
                    {
                        return cached.clone();
                    }
                }
                if state.in_flight {
                    state = slot.ready.wait(state).unwrap_or_else(|p| p.into_inner());
                    continue;
                }
                state.in_flight = true;
                break InFlightGuard { slot, built: None };
            }
        };

        // Build CPU snapshot strictly outside both `slot.state` and `self.state`.
        #[cfg(test)]
        if let Some(hook) = self
            .build_hook
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
        {
            hook();
        }
        let (shadow_gen, shadow_overrides) = self.snapshot_active_shadow_overrides();
        let snapshot = build_va_table_snapshot_with_overrides(
            &self.buffer_addrs,
            &*self.host,
            0,
            self.host.features().max_buffer_bytes,
            shadow_overrides.as_ref(),
            shadow_safe,
        );
        let payload: Arc<[u8]> = Arc::from(snapshot.to_gpu_bytes());
        let entry = CachedVaTableSnapshot {
            mutation_generation: snapshot.mutation_generation,
            shadow_generation: shadow_gen,
            snapshot: Arc::new(snapshot),
            payload,
        };
        // Record every actual CPU snapshot build before publishing to the cache so waiters waking
        // on `guard` drop immediately observe the updated counters. Report to `frame_cost` outside
        // `self.state` to avoid any lock-order coupling.
        let repeat_generation = {
            let mut owner_state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            owner_state.record_build(shadow_safe, entry.mutation_generation, shadow_gen)
        };
        crate::frame_cost::add_va_table_build(repeat_generation);

        guard.built = Some(entry.clone());
        drop(guard);
        entry
    }

    /// Return the latest committed snapshot build and fragmentation telemetry, if any.
    #[must_use]
    pub fn latest_stats(&self) -> Option<VaTableBuildStats> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .latest_snapshot
            .as_ref()
            .map(|s| s.stats)
    }

    /// Return the latest committed immutable CPU [`VaTableSnapshot`], if any.
    #[must_use]
    pub fn latest_snapshot(&self) -> Option<Arc<VaTableSnapshot>> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .latest_snapshot
            .clone()
    }

    /// Return the latest committed immutable shadow-safe CPU [`VaTableSnapshot`], if any.
    #[must_use]
    pub fn latest_shadow_safe_snapshot(&self) -> Option<Arc<VaTableSnapshot>> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .shadow_safe_latest_snapshot
            .clone()
    }

    /// Ensure both dedicated separate sentinel buffers exist (allocating them lazily on first use).
    fn ensure_sentinels_locked(
        &self,
        state: &mut GpuVaTableOwnerState,
    ) -> GpuResult<SentinelBuffers> {
        if let Some(sentinels) = state.sentinels {
            return Ok(sentinels);
        }
        // 1. Dedicated read-only 68 KiB (64 KiB + 4 KiB tail slack) zero-filled OOB load sentinel.
        //    `unordered_access` and `copy_dest` are deliberately omitted.
        let zero_desc = BufferDesc::new(
            VA_SENTINEL_ALLOC_BYTES,
            BufferUsage {
                shader_read: true,
                copy_source: true,
                ..BufferUsage::default()
            },
        )
        .in_memory(MemoryClass::Upload);
        let zero_buf = self.host.create_buffer(&zero_desc)?;
        let zero_fill_res = self
            .host
            .map_buffer(zero_buf, 0, VA_SENTINEL_ALLOC_BYTES)
            .and_then(|mut mapped| {
                let zeros = vec![0u8; VA_SENTINEL_ALLOC_BYTES as usize];
                let r = mapped.write(0, &zeros);
                self.host.unmap_buffer(mapped);
                r
            });
        if let Err(err) = zero_fill_res {
            self.host.destroy_buffer(zero_buf);
            return Err(err);
        }
        let zero_bda = match self.host.buffer_address(zero_buf) {
            Ok(bda) if bda != 0 => bda,
            Ok(_) => {
                self.host.destroy_buffer(zero_buf);
                return Err(GpuError::Unsupported("zero sentinel missing BDA"));
            }
            Err(err) => {
                self.host.destroy_buffer(zero_buf);
                return Err(err);
            }
        };

        // 2. Dedicated separate 68 KiB (64 KiB + 4 KiB tail slack) writable scratch-sink buffer
        //    for discarded OOB stores and atomics (device-local VRAM; never aliased with zero).
        let sink_desc = BufferDesc::new(
            VA_SENTINEL_ALLOC_BYTES,
            BufferUsage {
                unordered_access: true,
                copy_source: true,
                copy_dest: true,
                ..BufferUsage::default()
            },
        )
        .in_memory(MemoryClass::Device);
        let sink_buf = match self.host.create_buffer(&sink_desc) {
            Ok(id) => id,
            Err(err) => {
                self.host.destroy_buffer(zero_buf);
                return Err(err);
            }
        };
        let sink_bda = match self.host.buffer_address(sink_buf) {
            Ok(bda) if bda != 0 => bda,
            Ok(_) => {
                self.host.destroy_buffer(sink_buf);
                self.host.destroy_buffer(zero_buf);
                return Err(GpuError::Unsupported("sink sentinel missing BDA"));
            }
            Err(err) => {
                self.host.destroy_buffer(sink_buf);
                self.host.destroy_buffer(zero_buf);
                return Err(err);
            }
        };

        debug_assert_ne!(zero_buf, sink_buf);
        debug_assert_ne!(zero_bda, sink_bda);
        let sentinels = SentinelBuffers {
            zero_buf,
            zero_bda,
            sink_buf,
            sink_bda,
        };
        state.sentinels = Some(sentinels);
        Ok(sentinels)
    }

    /// Synchronize the GPU VA->BDA table from [`BufferAddressRegistry`] using a fresh immutable
    /// host-visible `MemoryClass::Upload` buffer whenever the registry mutation generation has
    /// advanced (or no snapshot has been published yet).
    ///
    /// Because host-visible upload bytes are written synchronously on the CPU before return, this
    /// path publishes immediately into [`Self::current_va_table_binding`] and retires superseded
    /// table buffers non-blockingly through [`DeferredBufferReaper`].
    pub fn sync_snapshot(&self) -> GpuResult<VaTableBinding> {
        self.sync_upload_impl(false, false)
    }

    /// Synchronize the shadow-safe GPU VA->BDA table (retaining non-UMA device-local buffers and
    /// shadowed UMA slabs while omitting unshadowed host-imported UMA slabs, `#1036`).
    pub fn sync_shadow_safe_snapshot(&self) -> GpuResult<VaTableBinding> {
        self.sync_upload_impl(false, true)
    }

    /// Force-build and upload a fresh immutable versioned table buffer even if the registry
    /// mutation generation has not changed.
    pub fn force_rebuild_snapshot(&self) -> GpuResult<VaTableBinding> {
        self.sync_upload_impl(true, false)
    }

    fn sync_upload_impl(&self, force: bool, shadow_safe: bool) -> GpuResult<VaTableBinding> {
        let current_gen = self.buffer_addrs.mutation_generation();
        let current_shadow_gen = self.active_shadow_generation();
        {
            let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let slot_binding = if shadow_safe {
                state.shadow_safe_active_binding
            } else {
                state.active_binding
            };
            if !force
                && let Some(binding) = slot_binding
                && binding.mutation_generation == current_gen
                && binding.shadow_generation == current_shadow_gen
            {
                return Ok(binding);
            }
        }

        // Reuse cached immutable snapshot or single-flight build OUTSIDE `self.state` so
        // concurrent readers (`current_va_table_binding()`) never stall behind snapshot builds.
        let cached = self.get_or_build_snapshot(shadow_safe, force);
        if !force {
            let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let slot_binding = if shadow_safe {
                state.shadow_safe_active_binding
            } else {
                state.active_binding
            };
            if let Some(existing) = slot_binding
                && existing.mutation_generation >= cached.mutation_generation
                && existing.shadow_generation == cached.shadow_generation
            {
                return Ok(existing);
            }
        }
        let byte_size = cached.payload.len() as u64;

        let desc = BufferDesc::new(
            byte_size,
            BufferUsage {
                shader_read: true,
                copy_source: true,
                copy_dest: true,
                ..BufferUsage::default()
            },
        )
        .in_memory(MemoryClass::Upload);
        let table_buf = self.host.create_buffer(&desc)?;
        let write_res = self
            .host
            .map_buffer(table_buf, 0, byte_size)
            .and_then(|mut mapped| {
                let r = mapped.write(0, &cached.payload);
                self.host.unmap_buffer(mapped);
                r
            });
        if let Err(err) = write_res {
            self.host.destroy_buffer(table_buf);
            return Err(err);
        }
        let table_bda = match self.host.buffer_address(table_buf) {
            Ok(bda) if bda != 0 => bda,
            Ok(_) => {
                self.host.destroy_buffer(table_buf);
                return Err(GpuError::Unsupported("va table buffer missing BDA"));
            }
            Err(err) => {
                self.host.destroy_buffer(table_buf);
                return Err(err);
            }
        };

        let mut retired_buf: Option<(BufferId, u64)> = None;
        let binding = {
            let mut state_guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let sentinels = match self.ensure_sentinels_locked(&mut state_guard) {
                Ok(s) => s,
                Err(err) => {
                    drop(state_guard);
                    self.host.destroy_buffer(table_buf);
                    return Err(err);
                }
            };
            let state = &mut *state_guard;
            let (slot_binding, slot_storage, slot_snapshot) = if shadow_safe {
                (
                    &mut state.shadow_safe_active_binding,
                    &mut state.shadow_safe_active_storage,
                    &mut state.shadow_safe_latest_snapshot,
                )
            } else {
                (
                    &mut state.active_binding,
                    &mut state.active_storage,
                    &mut state.latest_snapshot,
                )
            };
            if !force
                && let Some(existing) = *slot_binding
                && existing.mutation_generation >= cached.mutation_generation
                && existing.shadow_generation == cached.shadow_generation
            {
                // A concurrent sync already published an equal-or-newer generation; destroy our
                // never-published buffer cleanly outside the lock.
                drop(state_guard);
                self.host.destroy_buffer(table_buf);
                return Ok(existing);
            }
            let version = state.next_version.saturating_add(1);
            let entry_count = u32::try_from(cached.snapshot.entries.len()).unwrap_or(u32::MAX);
            if shadow_safe && let Some((sa, _)) = self.shadow_arena.get() {
                sa.note_va_table_rows(cached.snapshot.entries.len());
            }
            let binding = VaTableBinding {
                header: VaTableHeader {
                    table_bda,
                    entry_count,
                    flags: 0,
                    zero_sentinel_bda: sentinels.zero_bda,
                    sink_sentinel_bda: sentinels.sink_bda,
                    version,
                },
                table_buffer: table_buf,
                table_byte_size: byte_size,
                zero_sentinel_buffer: sentinels.zero_buf,
                sink_sentinel_buffer: sentinels.sink_buf,
                mutation_generation: cached.mutation_generation,
                shadow_generation: cached.shadow_generation,
            };
            if let Some(prev) = slot_binding.replace(binding) {
                retired_buf = Some((prev.table_buffer, prev.table_byte_size));
            }
            *slot_storage = Some(TableStorageKind::HostUpload);
            *slot_snapshot = Some(Arc::clone(&cached.snapshot));
            state.next_version = version;
            binding
        };

        if let Some((prev_id, prev_bytes)) = retired_buf {
            self.deferred_buffer_reaper
                .retire_buffer(&*self.host, prev_id, prev_bytes);
        }
        Ok(binding)
    }

    /// Prepare a fresh immutable `MemoryClass::Device` VA->BDA table by recording a staging
    /// `copy_buffer` + transfer-to-shader-read visibility barrier onto `cmd`.
    ///
    /// - Builds the CPU snapshot **outside** `self.state` so `current_va_table_binding()` never
    ///   convoys behind snapshot flattening.
    /// - Does **not** publish to `active_binding` until the caller invokes
    ///   [`VaTableUpload::commit_after_submit`] after `HostGpu::submit` succeeds. If `cmd` is
    ///   discarded without submitting, dropping [`VaTableUpload`] retires both buffers cleanly
    ///   without poisoning `active_binding`.
    /// - Emits a [`GlobalBarrier`] (`COPY / COPY_WRITE -> ALL / SHADER_READ`) when
    ///   `host.features().global_barriers` is available (`#931`), falling back to
    ///   `Barrier::buffer(table_buf, CopyDest, ShaderResource)` on minimal hosts.
    /// - If the post-copy barrier fails after `copy_buffer` has already been recorded into `cmd`,
    ///   retires both `table_buf` and `staging_buf` through [`DeferredBufferReaper`] instead of
    ///   destroying them synchronously.
    pub fn sync_snapshot_with_copy(
        &self,
        cmd: CommandListId,
        cmd_kind: CommandListKind,
    ) -> GpuResult<VaTableUpload> {
        self.sync_snapshot_with_copy_impl(cmd, cmd_kind, false)
    }

    /// Device-local copy variant of [`Self::sync_shadow_safe_snapshot`], cached separately from
    /// the normal VA table so read-only VA dispatches continue observing all live mappings
    /// (`#1036`).
    pub fn sync_shadow_safe_snapshot_with_copy(
        &self,
        cmd: CommandListId,
        cmd_kind: CommandListKind,
    ) -> GpuResult<VaTableUpload> {
        self.sync_snapshot_with_copy_impl(cmd, cmd_kind, true)
    }

    fn sync_snapshot_with_copy_impl(
        &self,
        cmd: CommandListId,
        cmd_kind: CommandListKind,
        shadow_safe: bool,
    ) -> GpuResult<VaTableUpload> {
        let current_gen = self.buffer_addrs.mutation_generation();
        let current_shadow_gen = self.active_shadow_generation();
        {
            let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let (slot_storage, slot_binding) = if shadow_safe {
                (
                    state.shadow_safe_active_storage,
                    state.shadow_safe_active_binding,
                )
            } else {
                (state.active_storage, state.active_binding)
            };
            if slot_storage == Some(TableStorageKind::DeviceLocal)
                && let Some(binding) = slot_binding
                && binding.mutation_generation == current_gen
                && binding.shadow_generation == current_shadow_gen
            {
                return Ok(VaTableUpload {
                    binding,
                    uploaded_new_version: false,
                    host: Arc::clone(&self.host),
                    reaper: Arc::clone(&self.deferred_buffer_reaper),
                    pending: None,
                });
            }
        }

        // Reuse cached immutable snapshot or single-flight build outside `self.state`.
        let cached = self.get_or_build_snapshot(shadow_safe, false);
        let byte_size = cached.payload.len() as u64;

        enum CopyBuildPrep {
            AlreadyCommitted(VaTableBinding),
            Upload {
                sentinels: SentinelBuffers,
                version: u64,
            },
        }

        // Ensure sentinels and re-check whether a committed device-local table already matches.
        let prep_res = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            self.ensure_sentinels_locked(&mut state).map(|sentinels| {
                let (slot_storage, slot_binding) = if shadow_safe {
                    (
                        state.shadow_safe_active_storage,
                        state.shadow_safe_active_binding,
                    )
                } else {
                    (state.active_storage, state.active_binding)
                };
                if slot_storage == Some(TableStorageKind::DeviceLocal)
                    && let Some(existing) = slot_binding
                    && existing.mutation_generation >= cached.mutation_generation
                    && existing.shadow_generation == cached.shadow_generation
                {
                    return CopyBuildPrep::AlreadyCommitted(existing);
                }
                let version = state.next_version.saturating_add(1);
                state.next_version = version;
                CopyBuildPrep::Upload { sentinels, version }
            })
        };
        let (sentinels, version) = match prep_res? {
            CopyBuildPrep::AlreadyCommitted(existing) => {
                return Ok(VaTableUpload {
                    binding: existing,
                    uploaded_new_version: false,
                    host: Arc::clone(&self.host),
                    reaper: Arc::clone(&self.deferred_buffer_reaper),
                    pending: None,
                });
            }
            CopyBuildPrep::Upload { sentinels, version } => (sentinels, version),
        };

        let staging_desc = BufferDesc::new(
            byte_size,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::default()
            },
        )
        .in_memory(MemoryClass::Upload);
        let staging_buf = self.host.create_buffer(&staging_desc)?;
        let write_res = self
            .host
            .map_buffer(staging_buf, 0, byte_size)
            .and_then(|mut mapped| {
                let r = mapped.write(0, &cached.payload);
                self.host.unmap_buffer(mapped);
                r
            });
        if let Err(err) = write_res {
            self.host.destroy_buffer(staging_buf);
            return Err(err);
        }

        let device_desc = BufferDesc::new(
            byte_size,
            BufferUsage {
                shader_read: true,
                copy_dest: true,
                copy_source: true,
                ..BufferUsage::default()
            },
        )
        .in_memory(MemoryClass::Device);
        let table_buf = match self.host.create_buffer(&device_desc) {
            Ok(id) => id,
            Err(err) => {
                self.host.destroy_buffer(staging_buf);
                return Err(err);
            }
        };
        let table_bda = match self.host.buffer_address(table_buf) {
            Ok(bda) if bda != 0 => bda,
            Ok(_) => {
                self.host.destroy_buffer(table_buf);
                self.host.destroy_buffer(staging_buf);
                return Err(GpuError::Unsupported("va table buffer missing BDA"));
            }
            Err(err) => {
                self.host.destroy_buffer(table_buf);
                self.host.destroy_buffer(staging_buf);
                return Err(err);
            }
        };

        let copy_res = self.host.copy_buffer(
            cmd,
            &BufferCopy::new(BufferRange::new(staging_buf, 0, byte_size), table_buf, 0),
        );
        if let Err(err) = copy_res {
            self.host.destroy_buffer(table_buf);
            self.host.destroy_buffer(staging_buf);
            return Err(err);
        }

        let barrier_res = if self.host.features().global_barriers {
            let gb = va_table_upload_visibility_barrier_for_kind(cmd_kind);
            self.host.global_barriers(cmd, &[gb])
        } else {
            self.host.barriers(
                cmd,
                &[Barrier::buffer(
                    table_buf,
                    ResourceState::CopyDest,
                    ResourceState::ShaderResource,
                )],
            )
        };
        if let Err(err) = barrier_res {
            // `copy_buffer` was already recorded into `cmd`: retire both buffers through
            // `DeferredBufferReaper` rather than destroying them synchronously.
            self.deferred_buffer_reaper
                .retire_buffer(&*self.host, table_buf, byte_size);
            self.deferred_buffer_reaper
                .retire_buffer(&*self.host, staging_buf, byte_size);
            return Err(err);
        }

        let entry_count = u32::try_from(cached.snapshot.entries.len()).unwrap_or(u32::MAX);
        if shadow_safe && let Some((sa, _)) = self.shadow_arena.get() {
            sa.note_va_table_rows(cached.snapshot.entries.len());
        }
        let binding = VaTableBinding {
            header: VaTableHeader {
                table_bda,
                entry_count,
                flags: 0,
                zero_sentinel_bda: sentinels.zero_bda,
                sink_sentinel_bda: sentinels.sink_bda,
                version,
            },
            table_buffer: table_buf,
            table_byte_size: byte_size,
            zero_sentinel_buffer: sentinels.zero_buf,
            sink_sentinel_buffer: sentinels.sink_buf,
            mutation_generation: cached.mutation_generation,
            shadow_generation: cached.shadow_generation,
        };

        Ok(VaTableUpload {
            binding,
            uploaded_new_version: true,
            host: Arc::clone(&self.host),
            reaper: Arc::clone(&self.deferred_buffer_reaper),
            pending: Some(PendingDeviceLocalTable {
                binding,
                snapshot: Arc::clone(&cached.snapshot),
                staging: (staging_buf, byte_size),
                owner_state: Arc::clone(&self.state),
                shadow_safe,
            }),
        })
    }

    /// Retire all currently owned GPU buffers (active table + both sentinels) into
    /// [`DeferredBufferReaper`] so `DeviceState::drop` drains them under its single quiesce pass.
    pub(crate) fn retire_all_for_device_drop(&self) {
        let mut to_retire = Vec::new();
        {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.retired_for_drop {
                return;
            }
            state.retired_for_drop = true;
            if let Some(binding) = state.active_binding.take() {
                to_retire.push((binding.table_buffer, binding.table_byte_size));
            }
            if let Some(binding) = state.shadow_safe_active_binding.take() {
                to_retire.push((binding.table_buffer, binding.table_byte_size));
            }
            if let Some(sentinels) = state.sentinels.take() {
                to_retire.push((sentinels.zero_buf, VA_SENTINEL_ALLOC_BYTES));
                to_retire.push((sentinels.sink_buf, VA_SENTINEL_ALLOC_BYTES));
            }
            state.active_storage = None;
            state.shadow_safe_active_storage = None;
        }
        for (buf_id, bytes) in to_retire {
            self.deferred_buffer_reaper
                .retire_buffer(&*self.host, buf_id, bytes);
        }
    }
}

impl Drop for GpuVaTableOwner {
    fn drop(&mut self) {
        self.retire_all_for_device_drop();
    }
}
