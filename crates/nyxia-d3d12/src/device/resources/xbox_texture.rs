//! Xbox inline texture resolution, guest-memory backing, bounded LRU cache, and
//! timeline-gated deferred retirement (`#1083`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, TryLockError, Weak};
use std::time::{Duration, Instant};

use gantry_host_api::resource::{MemoryClass, TextureViewDesc};
use gantry_host_api::{GpuError, HostGpu, TextureId, TextureViewId};

use crate::heap::{DescriptorRegistry, RebindOutcome};
use crate::mem_ledger::{InlineCacheLedger, InlineKeyFields, InlineLedgerEntry};
use crate::resource::{
    DeferredInlineTextureReaper, DeviceTimeline, TextureViewCacheKey, TimelineTicketSnapshot,
    UploadTracker, XboxTextureGuestBacking, compute_xbox_texture_layout,
};
use crate::session_host::estimate_texture_bytes;
use crate::trace::{InlineTextureResidencySnapshot, InlineTextureResidencyTelemetry};
use crate::types::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    DXGI_FORMAT, DXGI_FORMAT_UNKNOWN, dxgi_to_format, is_linear_texture_layout,
};

use super::super::{DeviceState, InlineTextureKey, TextureVaEntry};
use super::{GantryResourceDesc, d3d12_resource_desc_to_gantry};

mod idle_sweep;
#[cfg(test)]
pub(in crate::device) use idle_sweep::{IDLE_AGE, IDLE_AGE_UNDER_PRESSURE, idle_age};

/// Default byte budget for cached inline Xbox textures (`0` = unbounded / opt-in).
/// Set `NYXIA_INLINE_TEXTURE_BUDGET_MB=<N>` to enable byte-budget LRU eviction.
pub const DEFAULT_INLINE_TEXTURE_BUDGET_BYTES: u64 = 0;

/// Default maximum number of live cached inline Xbox textures (`0` = unbounded / opt-in).
/// Set `NYXIA_INLINE_TEXTURE_MAX_ENTRIES=<N>` to enable entry-count LRU eviction.
pub const DEFAULT_INLINE_TEXTURE_MAX_ENTRIES: usize = 0;

/// The host could not allocate a new inline texture.
const HOST_CREATE_FAILED: &str = "host-create-failed";
/// The host had no memory for it. [`resolve_xbox_texture_for_view`] tries only this once more,
/// and its callers see [`HOST_CREATE_FAILED`].
const HOST_OUT_OF_MEMORY: &str = "host-create-out-of-memory";

/// Upper bound on view invalidation / scrub retry passes so sustained concurrent view
/// creation cannot spin indefinitely (`#1087`).
const MAX_SCRUB_PASSES: usize = 4;
/// Merge `extra` into `existing` by taking the per-queue maximum ticket value.
fn merge_tickets(existing: &mut TimelineTicketSnapshot, extra: &TimelineTicketSnapshot) {
    for (queue, val) in extra {
        if let Some((_, cur)) = existing.iter_mut().find(|(q, _)| q.ptr_eq(queue)) {
            *cur = (*cur).max(*val);
        } else {
            existing.push((queue.clone(), *val));
        }
    }
}

/// Clears `inner.refreshing_texture` on drop so an active SRV refresh always releases its pin
/// against concurrent LRU eviction and pending-entry extraction.
struct RefreshingTextureGuard<'a> {
    cache: &'a InlineTextureCache,
}

impl Drop for RefreshingTextureGuard<'_> {
    fn drop(&mut self) {
        let mut inner = self.cache.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.refreshing_texture = None;
    }
}

/// Whether two snapshots wait for the same tickets of the same queues.
fn same_tickets(a: &TimelineTicketSnapshot, b: &TimelineTicketSnapshot) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|((queue_a, a), (queue_b, b))| a == b && queue_a.ptr_eq(queue_b))
}

/// Textures one routine submit-path reap destroys at most; the next call goes on.
const MAX_REAPED_PER_CALL: usize = 32;

/// Soft wall-clock budget for routine submit-path reaping so cleanup never stalls the presenting
/// thread. Pressure (`reclaim`), idle sweep, and shutdown paths pass `deadline = None` for full
/// unbounded drain.
const ROUTINE_REAP_TIME_BUDGET: Duration = Duration::from_micros(1500);

/// Parse `NYXIA_INLINE_TEXTURE_BUDGET_MB` into bytes (`0` = unbounded).
#[must_use]
pub fn parse_inline_texture_budget_bytes(raw: Option<&str>) -> u64 {
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_INLINE_TEXTURE_BUDGET_BYTES;
    };
    val.parse::<u64>()
        .map_or(DEFAULT_INLINE_TEXTURE_BUDGET_BYTES, |mb| {
            mb.saturating_mul(1024 * 1024)
        })
}

/// Parse `NYXIA_INLINE_TEXTURE_MAX_ENTRIES` into an entry cap (`0` = unbounded).
#[must_use]
pub fn parse_inline_texture_max_entries(raw: Option<&str>) -> usize {
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_INLINE_TEXTURE_MAX_ENTRIES;
    };
    val.parse::<usize>()
        .unwrap_or(DEFAULT_INLINE_TEXTURE_MAX_ENTRIES)
}

#[must_use]
pub(crate) fn inline_texture_budget_bytes_from_env() -> u64 {
    parse_inline_texture_budget_bytes(
        std::env::var("NYXIA_INLINE_TEXTURE_BUDGET_MB")
            .ok()
            .as_deref(),
    )
}

#[must_use]
pub(crate) fn inline_texture_max_entries_from_env() -> usize {
    parse_inline_texture_max_entries(
        std::env::var("NYXIA_INLINE_TEXTURE_MAX_ENTRIES")
            .ok()
            .as_deref(),
    )
}

/// Result of attempting to register a newly created inline texture view under a canonical key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InlineViewRegistration {
    /// Stored on the live entry (or attached to a concurrently retired pending entry /
    /// `unindexed_views`). Caller MUST NOT destroy it on descriptor-write failure.
    Registered(TextureViewId),
    /// Another thread won the race for `(texture_id, key)`. The caller's newly created view was
    /// NEVER stored or published and MUST be destroyed immediately outside locks.
    Existing(TextureViewId),
}

struct InlineTextureCacheEntry {
    entry: TextureVaEntry,
    backing: Option<Arc<XboxTextureGuestBacking>>,
    estimated_bytes: u64,
    last_used_tick: u64,
    cached_views: Vec<TextureViewId>,
    /// Keyed lookup table for deduplicating identical view creations on this live inline texture.
    ///
    /// For SRV-tracked textures, non-storage SRVs are keyed by their *requested*
    /// [`TextureViewCacheKey`] and kept updated in place by `finish_refreshed_view` when
    /// `refresh_srv_views_for_texture` swaps `old_view -> new_view`.
    cached_views_by_key: HashMap<TextureViewCacheKey, TextureViewId>,
    /// The guest memory holds everything the texture holds, so it can be dropped and uploaded
    /// again: the GPU never writes it and there is a backing to read from.
    reloadable: bool,
    /// When an idle pass first found no descriptor referring to the texture; cleared by every
    /// use.
    unbound_since: Option<Instant>,
    /// A read of descriptor memory found a token naming a view of it, and no slot or lookup
    /// has been seen since: it is no reason to read that memory again.
    token_held: bool,
}

/// Compute the effective resident `(base_mip, mip_count)` subrange for a requested
/// `[requested_base, requested_base + requested_count)` mip span.
///
/// Prefers the smallest mip `m` in the requested range whose entire suffix `m..end` is
/// resident (avoiding unmapped holes at lower mips while keeping the full mip tail). If the
/// tail is not yet resident, falls back to the smallest resident mip in the range. Returns
/// `None` when `requested_count == 0` or no mip in the range is resident.
#[cfg_attr(not(test), allow(dead_code))]
#[must_use]
pub(crate) fn effective_resident_mip_range(
    requested_base: u32,
    requested_count: u32,
    mut is_resident: impl FnMut(u32) -> bool,
) -> Option<(u32, u32)> {
    if requested_count == 0 {
        return None;
    }
    let end = requested_base.saturating_add(requested_count);
    if end <= requested_base {
        return None;
    }
    let mut first_resident: Option<u32> = None;
    let mut suffix_start: Option<u32> = None;
    for mip in requested_base..end {
        if is_resident(mip) {
            if first_resident.is_none() {
                first_resident = Some(mip);
            }
            if suffix_start.is_none() {
                suffix_start = Some(mip);
            }
        } else {
            suffix_start = None;
        }
    }
    let effective_base = suffix_start.or(first_resident)?;
    let effective_count = (end - effective_base).max(1);
    Some((effective_base, effective_count))
}

/// Requested SRV metadata retained for inline textures opted into dynamic mip-floor refresh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TrackedSrvView {
    pub(crate) view_id: TextureViewId,
    pub(crate) requested_desc: TextureViewDesc,
    pub(crate) applied_base_mip: u32,
}

struct PendingRetiredInlineView {
    retire_id: u64,
    view_id: TextureViewId,
    retire_epoch: u64,
    tickets: TimelineTicketSnapshot,
    reaping: bool,
}

struct PendingRetiredInlineTexture {
    retire_id: u64,
    texture_id: TextureId,
    backing: Option<Arc<XboxTextureGuestBacking>>,
    view_ids: Vec<TextureViewId>,
    estimated_bytes: u64,
    retire_epoch: u64,
    tickets: TimelineTicketSnapshot,
    armed: bool,
    reaping: bool,
}

pub(crate) struct EvictedInlineVictim {
    retire_id: u64,
    backing: Option<Arc<XboxTextureGuestBacking>>,
}

pub(crate) struct InlineTextureDropBatch {
    pub(crate) live_views: Vec<TextureViewId>,
    pub(crate) live_textures: Vec<(TextureVaEntry, Option<Arc<XboxTextureGuestBacking>>)>,
    pub(crate) pending_retired: Vec<(
        TextureId,
        Option<Arc<XboxTextureGuestBacking>>,
        Vec<TextureViewId>,
        u64,
    )>,
    pub(crate) pending_retired_views: Vec<TextureViewId>,
}

impl InlineTextureDropBatch {
    pub(crate) fn is_empty(&self) -> bool {
        self.live_views.is_empty()
            && self.live_textures.is_empty()
            && self.pending_retired.is_empty()
            && self.pending_retired_views.is_empty()
    }
}

struct InlineTextureCacheInner {
    next_tick: u64,
    next_retire_id: u64,
    entries: HashMap<InlineTextureKey, InlineTextureCacheEntry>,
    lru: BTreeMap<u64, InlineTextureKey>,
    by_texture_id: HashMap<TextureId, InlineTextureKey>,
    /// Optional side table mapping opted-in inline textures (e.g. sparse/reserved textures) to
    /// their requested non-storage texture SRVs for dynamic mip-floor refresh. Empty for
    /// non-opted-in inline textures (zero overhead).
    tracked_srv_views: HashMap<TextureId, Vec<TrackedSrvView>>,
    /// Texture whose SRVs are currently being rebound outside `inner`; skipped by LRU eviction
    /// and pending-entry extraction until the refresh finishes committing.
    refreshing_texture: Option<TextureId>,
    live_bytes: u64,
    pending_retired: Vec<PendingRetiredInlineTexture>,
    pending_retired_views: Vec<PendingRetiredInlineView>,
    unindexed_views: Vec<TextureViewId>,
    closed: bool,
    quiesce_failed: bool,
    idle: idle_sweep::IdleTotals,
}

impl InlineTextureCacheInner {
    fn touch(
        &mut self,
        key: InlineTextureKey,
    ) -> Option<(TextureVaEntry, Option<Arc<XboxTextureGuestBacking>>)> {
        let new_tick = self.next_tick;
        self.next_tick = self.next_tick.saturating_add(1);
        let item = self.entries.get_mut(&key)?;
        let old_tick = item.last_used_tick;
        item.last_used_tick = new_tick;
        item.unbound_since = None;
        item.token_held = false;
        // A descriptor is being made for it: it is compared and sent again from here on.
        if let Some(backing) = &item.backing {
            backing.set_referred(true);
        }
        let out = (item.entry, item.backing.clone());
        self.lru.remove(&old_tick);
        self.lru.insert(new_tick, key);
        Some(out)
    }
}

/// Bounded LRU cache and timeline-gated deferred retirement queue for device-owned inline Xbox
/// textures and their cached inline texture views (`#1083`).
///
/// Lock-ordering invariant:
/// - `inner` NEVER calls into `HostGpu`, `DescriptorRegistry`, `UploadTracker`,
///   `DeviceTimeline`, or `XboxTextureGuestBacking::upload_state`. Saying whether a backing is
///   referred to takes the watch list's lock and the upload events', under which nothing is
///   locked in turn.
/// - `drain_lock` is acquired strictly with `try_lock()` during non-blocking `reap_completed`
///   and NEVER held when inserting into or looking up from `inner`.
pub struct InlineTextureCache {
    drain_lock: Mutex<()>,
    refresh_lock: Mutex<()>,
    /// While the thread of an idle pass destroys what the pass retired.
    pub(crate) draining: AtomicBool,
    /// Lock-free hint mirroring `!pending_retired.is_empty() || !pending_retired_views.is_empty()`.
    /// Always set `true` under `inner` on push/requeue and refreshed under `inner` on empty/drain
    /// so routine empty `reap_completed` calls skip `drain_lock` and `inner` completely.
    has_pending_retired: AtomicBool,
    /// Monotonic anchor for lock-free `next_evict_poll_ns` gating in `evict_idle`.
    evict_epoch: Instant,
    /// Nanoseconds since `evict_epoch` before `evict_idle` needs to lock `next_idle_pass` or
    /// `pressure` again (`0` forces an immediate check).
    next_evict_poll_ns: AtomicU64,
    timeline: Arc<DeviceTimeline>,
    descriptors: Weak<DescriptorRegistry>,
    telemetry: Arc<InlineTextureResidencyTelemetry>,
    budget_bytes: AtomicU64,
    max_entries: AtomicU64,
    /// Held shared from the lookup of a texture until its new view is in a descriptor slot, and
    /// exclusively while an idle pass retires textures.
    use_gate: RwLock<()>,
    /// Earliest time of the next idle pass.
    next_idle_pass: Mutex<Instant>,
    /// Held for the length of an idle pass.
    pass_lock: Mutex<()>,
    /// When the video memory budget asks for passes, and what refused allocations did.
    pressure: Mutex<super::reclaim::Pressure>,
    /// The free commit and installed RAM that a test pretends.
    #[cfg(test)]
    pub(crate) test_commit: Mutex<Option<(u64, u64)>>,
    /// Textures the host would not create; for memory, also not after evicting idle ones.
    create_failures: AtomicU64,
    inner: Mutex<InlineTextureCacheInner>,
}

impl InlineTextureCache {
    /// Construct a new bounded [`InlineTextureCache`] linked to `timeline` and weakly to
    /// `descriptors` for bindless descriptor-heap view scrubbing prior to destruction.
    #[must_use]
    pub(crate) fn new(
        timeline: Arc<DeviceTimeline>,
        descriptors: Weak<DescriptorRegistry>,
        budget_bytes: u64,
        max_entries: usize,
    ) -> Self {
        let telemetry = Arc::new(InlineTextureResidencyTelemetry::new());
        telemetry.set_limits(budget_bytes, max_entries as u64);
        Self {
            drain_lock: Mutex::new(()),
            refresh_lock: Mutex::new(()),
            draining: AtomicBool::new(false),
            has_pending_retired: AtomicBool::new(false),
            evict_epoch: Instant::now(),
            next_evict_poll_ns: AtomicU64::new(0),
            timeline,
            descriptors,
            telemetry,
            budget_bytes: AtomicU64::new(budget_bytes),
            max_entries: AtomicU64::new(max_entries as u64),
            use_gate: RwLock::new(()),
            next_idle_pass: Mutex::new(Instant::now() + idle_sweep::PASS_INTERVAL),
            pass_lock: Mutex::new(()),
            pressure: Mutex::default(),
            #[cfg(test)]
            test_commit: Mutex::default(),
            create_failures: AtomicU64::new(0),
            inner: Mutex::new(InlineTextureCacheInner {
                next_tick: 1,
                next_retire_id: 1,
                entries: HashMap::new(),
                lru: BTreeMap::new(),
                by_texture_id: HashMap::new(),
                tracked_srv_views: HashMap::new(),
                refreshing_texture: None,
                live_bytes: 0,
                pending_retired: Vec::new(),
                pending_retired_views: Vec::new(),
                unindexed_views: Vec::new(),
                closed: false,
                quiesce_failed: false,
                idle: idle_sweep::IdleTotals::default(),
            }),
        }
    }

    /// Construct a new [`InlineTextureCache`] configured from process environment variables.
    #[must_use]
    pub(crate) fn from_env(
        timeline: Arc<DeviceTimeline>,
        descriptors: Weak<DescriptorRegistry>,
    ) -> Self {
        Self::new(
            timeline,
            descriptors,
            inline_texture_budget_bytes_from_env(),
            inline_texture_max_entries_from_env(),
        )
    }

    #[cfg(test)]
    pub(crate) fn create_failure_count(&self) -> u64 {
        self.create_failures.load(Ordering::Relaxed)
    }

    /// Count a texture that stays missing; log the 1st, 2nd, 4th, 8th and so on.
    fn note_create_failure(&self, res_desc: &D3D12_RESOURCE_DESC) {
        let count = self.create_failures.fetch_add(1, Ordering::Relaxed) + 1;
        if count.is_power_of_two() {
            eprintln!(
                "[nyxia-d3d12] Inline texture not created, view skipped: \
                 width={} height={} mips={} format={} (failures={count})",
                res_desc.width, res_desc.height, res_desc.mip_levels, res_desc.format,
            );
        }
    }

    /// Override byte budget and entry count caps at runtime (`0` disables that axis).
    pub(crate) fn set_limits(&self, budget_bytes: u64, max_entries: usize) {
        self.budget_bytes.store(budget_bytes, Ordering::Relaxed);
        self.max_entries
            .store(max_entries as u64, Ordering::Relaxed);
        self.telemetry.set_limits(budget_bytes, max_entries as u64);
    }

    /// Snapshot per-device inline texture residency telemetry.
    #[must_use]
    pub(crate) fn telemetry_snapshot(&self) -> InlineTextureResidencySnapshot {
        self.telemetry.snapshot()
    }

    /// Access the underlying telemetry counter block.
    #[must_use]
    pub(crate) fn telemetry(&self) -> &InlineTextureResidencyTelemetry {
        &self.telemetry
    }

    /// The counter block, for the backings of the cached textures.
    pub(crate) fn shared_telemetry(&self) -> Arc<InlineTextureResidencyTelemetry> {
        Arc::clone(&self.telemetry)
    }

    #[cfg(test)]
    pub(crate) fn live_entry_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entries
            .len()
    }

    #[cfg(test)]
    pub(crate) fn pending_retire_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pending_retired
            .len()
    }

    #[cfg(test)]
    pub(crate) fn pending_retired_view_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pending_retired_views
            .len()
    }

    #[cfg(test)]
    pub(crate) fn tracked_srv_views_for_texture(
        &self,
        texture_id: TextureId,
    ) -> Vec<TrackedSrvView> {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .tracked_srv_views
            .get(&texture_id)
            .cloned()
            .unwrap_or_default()
    }

    #[cfg(test)]
    pub(crate) fn live_view_count_for_texture(&self, texture_id: TextureId) -> usize {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let Some(key) = inner.by_texture_id.get(&texture_id) else {
            return 0;
        };
        inner
            .entries
            .get(key)
            .map_or(0, |entry| entry.cached_views.len())
    }

    #[cfg(test)]
    pub(crate) fn unindexed_view_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .unindexed_views
            .len()
    }

    /// Append every live cached entry to `out` for the memory ledger, and return the counts of
    /// its views and of the retired textures, which are not listed.
    /// `views_in_slots` must have been gathered before the call, so only the cache lock is held
    /// here; `out` is reserved outside it.
    /// The backing of the one texture of the cache.
    #[cfg(test)]
    pub(crate) fn only_backing(&self) -> Arc<XboxTextureGuestBacking> {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(inner.entries.len(), 1);
        let backing = inner
            .entries
            .values()
            .find_map(|cached| cached.backing.clone());
        backing.expect("backed")
    }

    fn collect_ledger_entries_locked(
        inner: &InlineTextureCacheInner,
        views_in_slots: &HashSet<TextureViewId>,
        out: &mut Vec<InlineLedgerEntry>,
    ) -> InlineCacheLedger {
        let mut ledger = InlineCacheLedger {
            unindexed_views: inner.unindexed_views.len() as u64,
            retired_textures: inner.pending_retired.len() as u64,
            ..InlineCacheLedger::default()
        };
        for pending in &inner.pending_retired {
            ledger.retired_views += pending.view_ids.len() as u64;
            ledger.retired_estimated_bytes += pending.estimated_bytes;
        }
        ledger.retired_views += inner.pending_retired_views.len() as u64;
        out.extend(inner.entries.iter().map(|(key, cached)| {
            ledger.live_views += cached.cached_views.len() as u64;
            if ledger.query.is_none() {
                ledger.query = cached.backing.as_ref().map(|b| b.query.clone());
            }
            InlineLedgerEntry {
                key: InlineKeyFields {
                    dimension: key.dimension,
                    width: key.width,
                    height: key.height,
                    depth_or_array: key.depth_or_array,
                    mip_levels: key.mip_levels,
                    format: key.format,
                    layout: key.layout,
                },
                unreadable: false,
                guest_va: key.guest_va,
                guest_len: cached
                    .backing
                    .as_ref()
                    .map(|backing| backing.layout.total_size as u64),
                estimated_bytes: cached.estimated_bytes,
                linear: is_linear_texture_layout(key.layout),
                unordered_access: key.unordered_access,
                in_descriptor: cached
                    .cached_views
                    .iter()
                    .any(|view| views_in_slots.contains(view)),
            }
        }));
        ledger
    }

    pub(crate) fn collect_ledger_entries(
        &self,
        views_in_slots: &HashSet<TextureViewId>,
        out: &mut Vec<InlineLedgerEntry>,
    ) -> InlineCacheLedger {
        let len = self
            .inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entries
            .len();
        out.reserve(len);
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        Self::collect_ledger_entries_locked(&inner, views_in_slots, out)
    }

    /// Non-blocking variant of [`Self::collect_ledger_entries`]. Returns `None` immediately when
    /// another thread holds the inline texture cache lock.
    pub(crate) fn try_collect_ledger_entries(
        &self,
        views_in_slots: &HashSet<TextureViewId>,
        out: &mut Vec<InlineLedgerEntry>,
    ) -> Option<InlineCacheLedger> {
        let inner = match self.inner.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        out.reserve(inner.entries.len());
        Some(Self::collect_ledger_entries_locked(
            &inner,
            views_in_slots,
            out,
        ))
    }

    /// Look up `key` by exact match (keeping `unordered_access` distinct so SRV upload-tracking
    /// and GPU-writable UAV semantics never conflate). Promotes the hit in LRU order.
    fn lookup_and_touch(
        &self,
        key: &InlineTextureKey,
    ) -> Option<(TextureVaEntry, Option<Arc<XboxTextureGuestBacking>>)> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.entries.contains_key(key) {
            return inner.touch(*key);
        }
        None
    }

    #[cfg(test)]
    pub(crate) fn push_armed_retired_for_test(&self, texture_id: TextureId) {
        let retire_epoch = self.timeline.current_epoch();
        let tickets = self.timeline.snapshot_tickets();
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let retire_id = inner.next_retire_id;
        inner.next_retire_id = inner.next_retire_id.saturating_add(1);
        inner.pending_retired.push(PendingRetiredInlineTexture {
            retire_id,
            texture_id,
            backing: None,
            view_ids: Vec::new(),
            estimated_bytes: 0,
            retire_epoch,
            tickets,
            armed: true,
            reaping: false,
        });
        self.has_pending_retired.store(true, Ordering::Release);
    }

    /// Remove `key` from the live cache and queue it, unarmed, for destruction. Returns it with
    /// its estimated size.
    fn retire_entry(
        &self,
        inner: &mut InlineTextureCacheInner,
        key: InlineTextureKey,
    ) -> Option<(EvictedInlineVictim, u64)> {
        let victim = inner.entries.remove(&key)?;
        inner.lru.remove(&victim.last_used_tick);
        inner.by_texture_id.remove(&victim.entry.texture_id);
        inner.tracked_srv_views.remove(&victim.entry.texture_id);
        inner.live_bytes = inner.live_bytes.saturating_sub(victim.estimated_bytes);
        let purged_views = victim.cached_views.len() as u64;
        let retire_id = inner.next_retire_id;
        inner.next_retire_id = inner.next_retire_id.saturating_add(1);
        let backing = victim.backing.clone();
        inner.pending_retired.push(PendingRetiredInlineTexture {
            retire_id,
            texture_id: victim.entry.texture_id,
            backing: victim.backing,
            view_ids: victim.cached_views,
            estimated_bytes: victim.estimated_bytes,
            retire_epoch: u64::MAX,
            tickets: Vec::new(),
            armed: false,
            reaping: false,
        });
        self.has_pending_retired.store(true, Ordering::Release);
        self.telemetry
            .record_evicted(victim.estimated_bytes, purged_views);
        Some((
            EvictedInlineVictim { retire_id, backing },
            victim.estimated_bytes,
        ))
    }

    /// Insert a newly created inline texture into the cache (or return the winning entry if a
    /// concurrent thread inserted the exact same key first) and move any LRU victims beyond
    /// configured caps into `pending_retired` (unarmed until the caller unregisters upload
    /// tracking, scrubs views from `DescriptorRegistry`, and snapshots the device timeline
    /// outside `inner`).
    fn insert_and_evict(
        &self,
        key: InlineTextureKey,
        entry: TextureVaEntry,
        backing: Option<Arc<XboxTextureGuestBacking>>,
        estimated_bytes: u64,
        gpu_writable: bool,
    ) -> (
        Option<(TextureVaEntry, Option<Arc<XboxTextureGuestBacking>>)>,
        Vec<EvictedInlineVictim>,
    ) {
        let budget_bytes = self.budget_bytes.load(Ordering::Relaxed);
        let max_entries = self.max_entries.load(Ordering::Relaxed);
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.entries.contains_key(&key) {
            let existing = inner.touch(key);
            return (existing, Vec::new());
        }
        let tick = inner.next_tick;
        inner.next_tick = inner.next_tick.saturating_add(1);
        inner.by_texture_id.insert(entry.texture_id, key);
        inner.lru.insert(tick, key);
        inner.live_bytes = inner.live_bytes.saturating_add(estimated_bytes);
        inner.idle.note_created(&key, estimated_bytes);
        let reloadable = !gpu_writable && backing.is_some();
        inner.entries.insert(
            key,
            InlineTextureCacheEntry {
                entry,
                backing,
                estimated_bytes,
                last_used_tick: tick,
                cached_views: Vec::new(),
                cached_views_by_key: HashMap::new(),
                reloadable,
                unbound_since: None,
                token_held: false,
            },
        );
        self.telemetry.record_created(estimated_bytes);

        let mut victims = Vec::new();
        while inner.entries.len() > 1
            && ((max_entries > 0 && inner.entries.len() as u64 > max_entries)
                || (budget_bytes > 0 && inner.live_bytes > budget_bytes))
        {
            let Some((&oldest_tick, &oldest_key)) = inner.lru.first_key_value() else {
                break;
            };
            if oldest_key == key {
                break;
            }
            if inner.refreshing_texture.is_some_and(|tex_id| {
                inner
                    .entries
                    .get(&oldest_key)
                    .is_some_and(|e| e.entry.texture_id == tex_id)
            }) {
                break;
            }
            let Some((victim, _)) = self.retire_entry(&mut inner, oldest_key) else {
                inner.lru.remove(&oldest_tick);
                continue;
            };
            victims.push(victim);
        }
        (None, victims)
    }

    /// Invalidate CPU descriptor tokens for every view attached to the given pending `retire_ids`
    /// strictly outside `inner` without calling `host.write_descriptors` on live shader-visible
    /// heaps (`#1087`).
    ///
    /// Bounded to [`MAX_SCRUB_PASSES`] passes so sustained concurrent view creation cannot spin
    /// indefinitely. Any view registered after this step stays attached to `pending_retired` and
    /// will be scrubbed and destroyed during [`Self::reap_completed`] once the timeline completes.
    fn invalidate_retired_view_tokens_bounded(&self, retire_ids: &[u64]) {
        if retire_ids.is_empty() {
            return;
        }
        let Some(descriptors) = self.descriptors.upgrade() else {
            return;
        };
        let mut invalidated_views = HashSet::new();
        for _ in 0..MAX_SCRUB_PASSES {
            let to_invalidate: HashSet<TextureViewId> = {
                let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                if inner.closed || inner.quiesce_failed {
                    return;
                }
                let mut unscrubbed = HashSet::new();
                for pending in &inner.pending_retired {
                    if retire_ids.contains(&pending.retire_id) {
                        for &view_id in &pending.view_ids {
                            if !invalidated_views.contains(&view_id) {
                                unscrubbed.insert(view_id);
                            }
                        }
                    }
                }
                unscrubbed
            };
            if to_invalidate.is_empty() {
                return;
            }
            let _ = descriptors.invalidate_texture_view_tokens(&to_invalidate);
            invalidated_views.extend(to_invalidate);
        }
    }

    fn arm_retired(&self, retire_ids: &[u64], retire_epoch: u64, tickets: &TimelineTicketSnapshot) {
        if retire_ids.is_empty() {
            return;
        }
        let retire_ids: HashSet<u64> = retire_ids.iter().copied().collect();
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        for pending in &mut inner.pending_retired {
            if !pending.armed && retire_ids.contains(&pending.retire_id) {
                pending.retire_epoch = retire_epoch;
                pending.tickets = tickets.clone();
                pending.armed = true;
            }
        }
    }

    /// Opt a live inline texture into dynamic SRV mip-floor tracking.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn enable_srv_view_tracking(&self, texture_id: TextureId) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.closed || inner.quiesce_failed || !inner.by_texture_id.contains_key(&texture_id) {
            return;
        }
        inner.tracked_srv_views.entry(texture_id).or_default();
    }

    /// Look up the current live cached [`TextureViewId`] for `(texture_id, key)`.
    ///
    /// For SRV-tracked textures, non-storage SRVs are keyed by their requested
    /// [`TextureViewCacheKey`] and resolve to the current live view even after
    /// `refresh_srv_views_for_texture` swaps `old_view -> new_view`.
    ///
    /// If `refresh_srv_views_for_texture` is actively rebinding `texture_id`, waits for
    /// `refresh_lock` outside `inner` before reading so callers never observe a view that was
    /// just retired by `rebind_texture_view_and_retire` before `finish_refreshed_view` commits
    /// the replacement.
    pub(crate) fn find_cached_view(
        &self,
        texture_id: TextureId,
        key: &TextureViewCacheKey,
    ) -> Option<TextureViewId> {
        loop {
            let needs_wait = {
                let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                if inner.closed || inner.quiesce_failed {
                    return None;
                }
                if !key.is_uav && inner.refreshing_texture == Some(texture_id) {
                    true
                } else {
                    let entry_key = inner.by_texture_id.get(&texture_id).copied()?;
                    let entry = inner.entries.get_mut(&entry_key)?;
                    let view_id = entry.cached_views_by_key.get(key).copied()?;
                    entry.unbound_since = None;
                    entry.token_held = false;
                    if let Some(backing) = &entry.backing {
                        backing.set_referred(true);
                    }
                    return Some(view_id);
                }
            };
            if needs_wait {
                // Lock order: `use_gate` (held by caller) -> `refresh_lock` -> `inner`.
                let _wait = self.refresh_lock.lock().unwrap_or_else(|p| p.into_inner());
            }
        }
    }

    /// Insert `view_id` as the cached view for `(texture_id, key)` on a live inline texture.
    ///
    /// Returns [`InlineViewRegistration::Existing`] with the winning live [`TextureViewId`] if
    /// another thread registered the same `(texture_id, key)` while `inner` was unlocked; the
    /// caller MUST immediately call `host.destroy_texture_view(view_id)` outside locks and use
    /// the winner.
    ///
    /// If `refresh_srv_views_for_texture` is actively rebinding `texture_id` for a non-UAV view,
    /// waits on `refresh_lock` outside `inner` and retries so a pre-refresh caller never
    /// inserts a duplicate entry over the slot being refreshed.
    pub(crate) fn register_or_get_view(
        &self,
        texture_id: TextureId,
        key: TextureViewCacheKey,
        view_id: TextureViewId,
        srv_meta: Option<(TextureViewDesc, u32)>,
    ) -> InlineViewRegistration {
        loop {
            let needs_wait = {
                let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                if inner.closed || inner.quiesce_failed {
                    inner.unindexed_views.push(view_id);
                    return InlineViewRegistration::Registered(view_id);
                }
                if !key.is_uav && inner.refreshing_texture == Some(texture_id) {
                    true
                } else if let Some(entry_key) = inner.by_texture_id.get(&texture_id).copied()
                    && let Some(entry) = inner.entries.get_mut(&entry_key)
                {
                    if let Some(&winner) = entry.cached_views_by_key.get(&key) {
                        entry.unbound_since = None;
                        entry.token_held = false;
                        if let Some(backing) = &entry.backing {
                            backing.set_referred(true);
                        }
                        return InlineViewRegistration::Existing(winner);
                    }
                    entry.cached_views.push(view_id);
                    entry.cached_views_by_key.insert(key, view_id);
                    entry.unbound_since = None;
                    entry.token_held = false;
                    if let Some(backing) = &entry.backing {
                        backing.set_referred(true);
                    }
                    if let Some((requested_desc, applied_base_mip)) = srv_meta
                        && let Some(list) = inner.tracked_srv_views.get_mut(&texture_id)
                    {
                        list.push(TrackedSrvView {
                            view_id,
                            requested_desc,
                            applied_base_mip,
                        });
                    }
                    self.telemetry.record_view_registered_live();
                    return InlineViewRegistration::Registered(view_id);
                } else if let Some(pending) = inner
                    .pending_retired
                    .iter_mut()
                    .rev()
                    .find(|p| p.texture_id == texture_id)
                {
                    pending.view_ids.push(view_id);
                    self.telemetry.record_view_attached_to_retired();
                    return InlineViewRegistration::Registered(view_id);
                } else {
                    inner.unindexed_views.push(view_id);
                    self.telemetry.record_view_registered_live();
                    return InlineViewRegistration::Registered(view_id);
                }
            };
            if needs_wait {
                // Lock order: `use_gate` (held by caller) -> `refresh_lock` -> `inner`.
                let _wait = self.refresh_lock.lock().unwrap_or_else(|p| p.into_inner());
            }
        }
    }

    /// Associate a newly created inline [`TextureViewId`] with its owning inline [`TextureId`].
    ///
    /// If the owning texture was concurrently evicted into `pending_retired` (whether armed,
    /// unarmed, or actively reaping during view scrubbing), the view attaches directly to that
    /// pending entry so it is scrubbed and destroyed with the texture only after the timeline
    /// completes.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn register_view(&self, texture_id: TextureId, view_id: TextureViewId) {
        self.register_view_inner(texture_id, view_id, None);
    }

    /// Like [`Self::register_view`], and records `requested_desc` / `applied_base_mip` in the
    /// `tracked_srv_views` side table only when `texture_id` has opted into SRV refresh tracking
    /// (zero allocation/overhead for normal non-reserved inline textures).
    ///
    /// Strictly for non-storage texture SRVs (`Descriptor::Texture`); never call for UAV/storage
    /// or dual-depth storage views.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn register_srv_view_if_tracked(
        &self,
        texture_id: TextureId,
        view_id: TextureViewId,
        requested_desc: TextureViewDesc,
        applied_base_mip: u32,
    ) {
        self.register_view_inner(
            texture_id,
            view_id,
            Some((requested_desc, applied_base_mip, false)),
        );
    }

    /// Like [`Self::register_view`], enabling SRV refresh tracking for `texture_id` if absent
    /// and recording `requested_desc` / `applied_base_mip`.
    ///
    /// Strictly for non-storage texture SRVs (`Descriptor::Texture`); never call for UAV/storage
    /// or dual-depth storage views.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn register_srv_view(
        &self,
        texture_id: TextureId,
        view_id: TextureViewId,
        requested_desc: TextureViewDesc,
        applied_base_mip: u32,
    ) {
        self.register_view_inner(
            texture_id,
            view_id,
            Some((requested_desc, applied_base_mip, true)),
        );
    }

    fn register_view_inner(
        &self,
        texture_id: TextureId,
        view_id: TextureViewId,
        srv_meta: Option<(TextureViewDesc, u32, bool)>,
    ) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let inner = &mut *inner;
        if inner.closed || inner.quiesce_failed {
            inner.unindexed_views.push(view_id);
            return;
        }
        if let Some(key) = inner.by_texture_id.get(&texture_id).copied()
            && let Some(entry) = inner.entries.get_mut(&key)
        {
            entry.cached_views.push(view_id);
            entry.unbound_since = None;
            entry.token_held = false;
            if let Some(backing) = &entry.backing {
                backing.set_referred(true);
            }
            if let Some((requested_desc, applied_base_mip, create_if_absent)) = srv_meta {
                let req_key = TextureViewCacheKey::from_desc(&requested_desc, false);
                if create_if_absent {
                    entry.cached_views_by_key.entry(req_key).or_insert(view_id);
                    inner
                        .tracked_srv_views
                        .entry(texture_id)
                        .or_default()
                        .push(TrackedSrvView {
                            view_id,
                            requested_desc,
                            applied_base_mip,
                        });
                } else if let Some(list) = inner.tracked_srv_views.get_mut(&texture_id) {
                    entry.cached_views_by_key.entry(req_key).or_insert(view_id);
                    list.push(TrackedSrvView {
                        view_id,
                        requested_desc,
                        applied_base_mip,
                    });
                }
            }
            self.telemetry.record_view_registered_live();
            return;
        }
        if let Some(pending) = inner
            .pending_retired
            .iter_mut()
            .rev()
            .find(|p| p.texture_id == texture_id)
        {
            pending.view_ids.push(view_id);
            self.telemetry.record_view_attached_to_retired();
            return;
        }
        inner.unindexed_views.push(view_id);
        self.telemetry.record_view_registered_live();
    }

    /// Refresh all tracked non-storage texture SRVs of `texture_id` whose effective resident mip
    /// range changed.
    ///
    /// Runs `HostGpu::create_texture_view`, `DescriptorRegistry::rebind_texture_view_and_retire`,
    /// and timeline snapshots strictly outside `inner`. Replaced views move into
    /// `pending_retired_views` and are destroyed only by [`Self::reap_completed`] after both the
    /// active recording epoch and submitted queue tickets complete.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn refresh_srv_views_for_texture(
        &self,
        host: &dyn HostGpu,
        descriptors: &DescriptorRegistry,
        texture_id: TextureId,
        mut effective_mip_range: impl FnMut(u32, u32) -> Option<(u32, u32)>,
    ) -> usize {
        let _in_use = self.use_guard();
        let _refresh_guard = self.refresh_lock.lock().unwrap_or_else(|p| p.into_inner());
        let snapshot: Vec<TrackedSrvView> = {
            let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.closed
                || inner.quiesce_failed
                || !inner.by_texture_id.contains_key(&texture_id)
            {
                return 0;
            }
            let Some(list) = inner.tracked_srv_views.get(&texture_id) else {
                return 0;
            };
            if list.is_empty() {
                return 0;
            }
            list.clone()
        };
        let mut refreshed = 0usize;
        for tracked in snapshot {
            let req_base = tracked.requested_desc.base_mip;
            let req_count = tracked.requested_desc.mip_count;
            let req_end = req_base.saturating_add(req_count);
            if req_end <= req_base {
                continue;
            }
            let (new_base_mip, _) =
                effective_mip_range(req_base, req_count).unwrap_or((req_base, req_count));
            let new_base_mip = new_base_mip.clamp(req_base, req_end - 1);
            if new_base_mip == tracked.applied_base_mip {
                continue;
            }
            let new_mip_count = (req_end - new_base_mip).max(1);
            let new_desc = TextureViewDesc {
                base_mip: new_base_mip,
                mip_count: new_mip_count,
                ..tracked.requested_desc
            };
            let Ok(new_view) = host.create_texture_view(&new_desc) else {
                continue;
            };
            let still_live = {
                let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                let live = !inner.closed
                    && !inner.quiesce_failed
                    && inner.by_texture_id.contains_key(&texture_id)
                    && inner
                        .tracked_srv_views
                        .get(&texture_id)
                        .is_some_and(|list| {
                            list.iter().any(|item| {
                                item.view_id == tracked.view_id
                                    && item.applied_base_mip == tracked.applied_base_mip
                            })
                        });
                if live {
                    inner.refreshing_texture = Some(texture_id);
                }
                live
            };
            if !still_live {
                host.destroy_texture_view(new_view);
                continue;
            }
            let _refreshing_guard = RefreshingTextureGuard { cache: self };
            let outcome =
                descriptors.rebind_texture_view_and_retire(host, tracked.view_id, new_view);
            let retire_old_view = match outcome {
                RebindOutcome::Refused => {
                    host.destroy_texture_view(new_view);
                    continue;
                }
                RebindOutcome::ReboundAndRetired(_) => true,
                RebindOutcome::PartialUnscrubbed(_) => false,
            };
            // Strict `DeviceTimeline` invariant: read `current_epoch()` BEFORE `snapshot_tickets()`.
            let retire_epoch = self.timeline.current_epoch();
            let tickets = self.timeline.snapshot_tickets();
            if self.finish_refreshed_view(
                host,
                descriptors,
                texture_id,
                tracked.view_id,
                new_view,
                new_base_mip,
                retire_old_view,
                retire_epoch,
                tickets,
            ) {
                refreshed += 1;
            }
        }
        refreshed
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_refreshed_view(
        &self,
        host: &dyn HostGpu,
        descriptors: &DescriptorRegistry,
        texture_id: TextureId,
        old_view: TextureViewId,
        new_view: TextureViewId,
        new_base_mip: u32,
        retire_old_view: bool,
        retire_epoch: u64,
        tickets: TimelineTicketSnapshot,
    ) -> bool {
        let mut moved_to_retired = false;
        let mut orphaned_after_evict = false;
        let mut committed_live = false;
        {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.closed || inner.quiesce_failed {
                orphaned_after_evict = true;
            } else if let Some(key) = inner.by_texture_id.get(&texture_id).copied()
                && let Some(entry) = inner.entries.get_mut(&key)
            {
                if retire_old_view {
                    if let Some(pos) = entry.cached_views.iter().position(|&v| v == old_view) {
                        entry.cached_views[pos] = new_view;
                    } else {
                        entry.cached_views.push(new_view);
                    }
                } else {
                    // Partial host-write failure: keep both `old_view` and `new_view` live on the
                    // entry so neither can be destroyed while still referenced by a host heap slot.
                    if !entry.cached_views.contains(&old_view) {
                        entry.cached_views.push(old_view);
                    }
                    if !entry.cached_views.contains(&new_view) {
                        entry.cached_views.push(new_view);
                    }
                }
                for val in entry.cached_views_by_key.values_mut() {
                    if *val == old_view {
                        *val = new_view;
                    }
                }
                if retire_old_view {
                    let retire_id = inner.next_retire_id;
                    inner.next_retire_id = inner.next_retire_id.saturating_add(1);
                    inner.pending_retired_views.push(PendingRetiredInlineView {
                        retire_id,
                        view_id: old_view,
                        retire_epoch,
                        tickets,
                        reaping: false,
                    });
                    self.has_pending_retired.store(true, Ordering::Release);
                }
                let updated_req_key = if let Some(list) =
                    inner.tracked_srv_views.get_mut(&texture_id)
                    && let Some(item) = list.iter_mut().find(|item| item.view_id == old_view)
                {
                    let req_key = TextureViewCacheKey::from_desc(&item.requested_desc, false);
                    item.view_id = new_view;
                    item.applied_base_mip = new_base_mip;
                    Some(req_key)
                } else {
                    None
                };
                if let Some(req_key) = updated_req_key
                    && let Some(entry) = inner.entries.get_mut(&key)
                {
                    entry.cached_views_by_key.insert(req_key, new_view);
                }
                committed_live = true;
            } else if let Some(pending) = inner
                .pending_retired
                .iter_mut()
                .rev()
                .find(|p| p.texture_id == texture_id)
            {
                // Texture was concurrently evicted while rebinding; keep `old_view` in
                // `pending.view_ids` (no double-destroy), attach `new_view`, and advance the
                // pending entry's timeline snapshot so it cannot destroy either view or the
                // texture before post-rebind work referencing `new_view` finishes.
                if !pending.view_ids.contains(&new_view) {
                    pending.view_ids.push(new_view);
                }
                if pending.armed {
                    pending.retire_epoch = pending.retire_epoch.max(retire_epoch);
                    merge_tickets(&mut pending.tickets, &tickets);
                    pending.reaping = false;
                }
                moved_to_retired = true;
            } else {
                // Pending entry was already extracted/destroyed (or cache closed): scrub
                // `new_view` from all live heaps/tokens outside `inner` and retire it behind a
                // fresh post-scrub timeline snapshot.
                orphaned_after_evict = true;
            }
        }
        if moved_to_retired {
            let single = HashSet::from([new_view]);
            let _ = descriptors.invalidate_texture_view_tokens(&single);
        } else if orphaned_after_evict {
            let single = HashSet::from([new_view]);
            let _ = descriptors.scrub_texture_views(host, &single);
            let post_epoch = self.timeline.current_epoch();
            let post_tickets = self.timeline.snapshot_tickets();
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.closed || inner.quiesce_failed {
                inner.unindexed_views.push(new_view);
            } else {
                let retire_id = inner.next_retire_id;
                inner.next_retire_id = inner.next_retire_id.saturating_add(1);
                inner.pending_retired_views.push(PendingRetiredInlineView {
                    retire_id,
                    view_id: new_view,
                    retire_epoch: post_epoch,
                    tickets: post_tickets,
                    reaping: false,
                });
                self.has_pending_retired.store(true, Ordering::Release);
            }
        }
        committed_live
    }

    /// Non-blockingly scrub and destroy any armed retired inline textures whose recording epoch
    /// and submission tickets have completed. Never calls `wait_idle()` or `wait_fence()`.
    ///
    /// Preserves `inner`'s lock-ordering invariant: `DeviceTimeline` polling,
    /// `DescriptorRegistry::scrub_texture_views`, and `HostGpu` destruction all run strictly
    /// outside `inner`. Entries stay in `pending_retired` marked `reaping = true` until view
    /// scrubbing finishes and no unscrubbed late views remain, preventing concurrent
    /// `register_view` calls from escaping into `unindexed_views`.
    ///
    /// Destroys at most [`MAX_REAPED_PER_CALL`] textures within [`ROUTINE_REAP_TIME_BUDGET`];
    /// the next call goes on. Destroys none while the thread of an idle pass does (see
    /// `idle_sweep`).
    pub(crate) fn reap_completed(&self, host: &dyn HostGpu) -> usize {
        self.reap_up_to_inner(
            host,
            MAX_REAPED_PER_CALL,
            true,
            Some(Instant::now() + ROUTINE_REAP_TIME_BUDGET),
        )
    }

    /// The right to destroy retired textures. Who needs all of them gone gives another thread's
    /// batch the time to end, but does not wait for ever: it may hold what that thread waits for.
    pub(crate) fn drain_guard(&self, patient: bool) -> Option<MutexGuard<'_, ()>> {
        const PATIENCE: Duration = Duration::from_millis(100);
        let started = Instant::now();
        loop {
            match self.drain_lock.try_lock() {
                Ok(guard) => return Some(guard),
                Err(TryLockError::Poisoned(guard)) => return Some(guard.into_inner()),
                Err(TryLockError::WouldBlock) if patient && started.elapsed() < PATIENCE => {
                    std::thread::sleep(Duration::from_micros(200));
                }
                Err(TryLockError::WouldBlock) => return None,
            }
        }
    }

    /// [`Self::reap_completed`] for at most `max` textures with no wall-clock time budget. Every
    /// armed entry is looked at, so entries that an open command list still pins hide none behind
    /// them.
    pub(crate) fn reap_up_to(&self, host: &dyn HostGpu, max: usize) -> usize {
        self.reap_up_to_inner(host, max, false, None)
    }

    #[cfg(test)]
    pub(crate) fn reap_with_deadline_for_test(
        &self,
        host: &dyn HostGpu,
        max: usize,
        deadline: Instant,
    ) -> usize {
        self.reap_up_to_inner(host, max, false, Some(deadline))
    }

    #[cfg(test)]
    pub(crate) const fn max_routine_reaped_per_call() -> usize {
        MAX_REAPED_PER_CALL
    }

    fn reap_up_to_inner(
        &self,
        host: &dyn HostGpu,
        max: usize,
        defer_while_draining: bool,
        deadline: Option<Instant>,
    ) -> usize {
        if !self.has_pending_retired.load(Ordering::Acquire) {
            return 0;
        }
        if defer_while_draining && self.draining.load(Ordering::Acquire) {
            return 0;
        }
        let Some(_drain_guard) = self.drain_guard(max == usize::MAX) else {
            return 0;
        };
        if defer_while_draining && self.draining.load(Ordering::Acquire) {
            return 0;
        }
        // Neighbours mostly share their epoch and tickets; each such group is polled once.
        let mut groups: Vec<(u64, TimelineTicketSnapshot)> = Vec::new();
        let (candidates, has_pending_views): (Vec<(u64, usize)>, bool) = {
            let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.quiesce_failed || inner.closed {
                return 0;
            }
            if inner.pending_retired.is_empty() && inner.pending_retired_views.is_empty() {
                self.has_pending_retired.store(false, Ordering::Release);
                return 0;
            }
            let candidates = inner
                .pending_retired
                .iter()
                .filter(|p| p.armed && !p.reaping && inner.refreshing_texture != Some(p.texture_id))
                .map(|p| {
                    let same_group = groups.last().is_some_and(|(epoch, tickets)| {
                        *epoch == p.retire_epoch && same_tickets(tickets, &p.tickets)
                    });
                    if !same_group {
                        groups.push((p.retire_epoch, p.tickets.clone()));
                    }
                    (p.retire_id, groups.len() - 1)
                })
                .collect();
            (candidates, !inner.pending_retired_views.is_empty())
        };
        if candidates.is_empty() && !has_pending_views {
            return 0;
        }
        let destroyed_textures = if !candidates.is_empty() {
            self.reap_pending_textures(host, max, groups, candidates, deadline)
        } else {
            0
        };
        if has_pending_views && deadline.is_none_or(|d| Instant::now() < d) {
            self.reap_pending_views(host, max, deadline);
        }
        destroyed_textures
    }

    fn reap_pending_views(&self, host: &dyn HostGpu, max: usize, deadline: Option<Instant>) {
        let mut groups: Vec<(u64, TimelineTicketSnapshot)> = Vec::new();
        let candidates: Vec<(u64, usize)> = {
            let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.quiesce_failed || inner.closed || inner.pending_retired_views.is_empty() {
                return;
            }
            inner
                .pending_retired_views
                .iter()
                .filter(|p| !p.reaping)
                .map(|p| {
                    let same_group = groups.last().is_some_and(|(epoch, tickets)| {
                        *epoch == p.retire_epoch && same_tickets(tickets, &p.tickets)
                    });
                    if !same_group {
                        groups.push((p.retire_epoch, p.tickets.clone()));
                    }
                    (p.retire_id, groups.len() - 1)
                })
                .collect()
        };
        if candidates.is_empty() {
            return;
        }
        let mut completed: Vec<Option<bool>> = vec![None; groups.len()];
        let mut polled_groups = 0usize;
        let mut ready_ids = HashSet::new();
        let mut timeline_failed = false;
        for (retire_id, group) in candidates {
            if ready_ids.len() >= max {
                break;
            }
            if polled_groups > 0 && deadline.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            let ready = match completed[group] {
                Some(ready) => ready,
                None => {
                    let (retire_epoch, tickets) = &groups[group];
                    let result = match self.timeline.tickets_completed(tickets) {
                        Ok(true) => self.timeline.epoch_completed(*retire_epoch),
                        other => other,
                    };
                    let Ok(ready) = result else {
                        timeline_failed = true;
                        break;
                    };
                    polled_groups = polled_groups.saturating_add(1);
                    completed[group] = Some(ready);
                    ready
                }
            };
            if ready {
                ready_ids.insert(retire_id);
            }
        }
        let (ready_views, failed_entries) = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.quiesce_failed || inner.closed {
                return;
            }
            if timeline_failed {
                inner.quiesce_failed = true;
                inner.pending_retired_views.clear();
                let failed = std::mem::take(&mut inner.pending_retired);
                self.has_pending_retired.store(false, Ordering::Release);
                (Vec::new(), failed)
            } else if ready_ids.is_empty() {
                return;
            } else {
                let mut extracted = Vec::new();
                let mut i = 0;
                while i < inner.pending_retired_views.len() {
                    if !inner.pending_retired_views[i].reaping
                        && ready_ids.contains(&inner.pending_retired_views[i].retire_id)
                    {
                        inner.pending_retired_views[i].reaping = true;
                        extracted.push(inner.pending_retired_views.swap_remove(i));
                    } else {
                        i += 1;
                    }
                }
                if inner.pending_retired.is_empty() && inner.pending_retired_views.is_empty() {
                    self.has_pending_retired.store(false, Ordering::Release);
                }
                (extracted, Vec::new())
            }
        };
        if !failed_entries.is_empty() {
            let mut failed_count = 0u64;
            let mut failed_bytes = 0u64;
            for entry in failed_entries {
                failed_count = failed_count.saturating_add(1);
                failed_bytes = failed_bytes.saturating_add(entry.estimated_bytes);
                if let Some(backing) = entry.backing.as_ref() {
                    backing.mark_destroyed();
                }
            }
            self.telemetry
                .record_retired_failed_closed(failed_count, failed_bytes);
            return;
        }
        if ready_views.is_empty() {
            return;
        }
        let mut destroyed_views = Vec::with_capacity(ready_views.len());
        let mut iter = ready_views.into_iter();
        while let Some(view) = iter.next() {
            if !destroyed_views.is_empty() && deadline.is_some_and(|d| Instant::now() >= d) {
                let mut deferred: Vec<PendingRetiredInlineView> =
                    std::iter::once(view).chain(iter).collect();
                enum ViewDeferOutcome {
                    Requeued,
                    FailedClosed,
                    Closed(Vec<PendingRetiredInlineView>),
                }
                let outcome = {
                    let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                    if inner.quiesce_failed {
                        ViewDeferOutcome::FailedClosed
                    } else if inner.closed {
                        ViewDeferOutcome::Closed(deferred)
                    } else {
                        for item in &mut deferred {
                            item.reaping = false;
                        }
                        inner.pending_retired_views.extend(deferred);
                        self.has_pending_retired.store(true, Ordering::Release);
                        ViewDeferOutcome::Requeued
                    }
                };
                if let ViewDeferOutcome::Closed(remaining) = outcome {
                    for item in remaining {
                        host.destroy_texture_view(item.view_id);
                        destroyed_views.push(item.view_id);
                    }
                }
                break;
            }
            host.destroy_texture_view(view.view_id);
            destroyed_views.push(view.view_id);
        }
        let destroyed_count = destroyed_views.len() as u64;
        if let Some(registry) = self.descriptors.upgrade()
            && !destroyed_views.is_empty()
        {
            registry.clear_retired_texture_views(destroyed_views);
        }
        if destroyed_count > 0 {
            self.telemetry
                .record_view_retired_destroyed(destroyed_count);
        }
    }

    fn reap_pending_textures(
        &self,
        host: &dyn HostGpu,
        max: usize,
        groups: Vec<(u64, TimelineTicketSnapshot)>,
        candidates: Vec<(u64, usize)>,
        deadline: Option<Instant>,
    ) -> usize {
        let mut completed: Vec<Option<bool>> = vec![None; groups.len()];
        let mut polled_groups = 0usize;
        let mut ready_ids = HashSet::new();
        let mut timeline_failed = false;
        for (retire_id, group) in candidates {
            if ready_ids.len() >= max {
                break;
            }
            if polled_groups > 0 && deadline.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            let ready = match completed[group] {
                Some(ready) => ready,
                None => {
                    let (retire_epoch, tickets) = &groups[group];
                    let result = match self.timeline.tickets_completed(tickets) {
                        Ok(true) => self.timeline.epoch_completed(*retire_epoch),
                        other => other,
                    };
                    let Ok(ready) = result else {
                        timeline_failed = true;
                        break;
                    };
                    polled_groups = polled_groups.saturating_add(1);
                    completed[group] = Some(ready);
                    ready
                }
            };
            if ready {
                ready_ids.insert(retire_id);
            }
        }
        let (reaping_ids, failed_entries) = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.quiesce_failed || inner.closed {
                return 0;
            }
            if timeline_failed {
                inner.quiesce_failed = true;
                inner.pending_retired_views.clear();
                let failed = std::mem::take(&mut inner.pending_retired);
                self.has_pending_retired.store(false, Ordering::Release);
                (HashSet::new(), failed)
            } else if ready_ids.is_empty() {
                return 0;
            } else {
                let refreshing = inner.refreshing_texture;
                let mut reaping_ids = HashSet::new();
                for pending in &mut inner.pending_retired {
                    if pending.armed
                        && !pending.reaping
                        && refreshing != Some(pending.texture_id)
                        && ready_ids.contains(&pending.retire_id)
                    {
                        pending.reaping = true;
                        reaping_ids.insert(pending.retire_id);
                    }
                }
                (reaping_ids, Vec::new())
            }
        };
        if !failed_entries.is_empty() {
            let mut failed_count = 0u64;
            let mut failed_bytes = 0u64;
            for entry in failed_entries {
                failed_count = failed_count.saturating_add(1);
                failed_bytes = failed_bytes.saturating_add(entry.estimated_bytes);
                if let Some(backing) = entry.backing.as_ref() {
                    backing.mark_destroyed();
                }
            }
            self.telemetry
                .record_retired_failed_closed(failed_count, failed_bytes);
            return 0;
        }
        if reaping_ids.is_empty() {
            return 0;
        }
        let mut scrubbed_views = HashSet::new();
        let descriptors = self.descriptors.upgrade();
        let mut ready: Vec<PendingRetiredInlineTexture> = Vec::new();
        for pass in 0..=MAX_SCRUB_PASSES {
            let (to_scrub, extracted) = {
                let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                if inner.quiesce_failed || inner.closed {
                    return 0;
                }
                let mut unscrubbed = HashSet::new();
                if descriptors.is_some() {
                    for pending in &inner.pending_retired {
                        if pending.reaping && reaping_ids.contains(&pending.retire_id) {
                            for &view_id in &pending.view_ids {
                                if !scrubbed_views.contains(&view_id) {
                                    unscrubbed.insert(view_id);
                                }
                            }
                        }
                    }
                }
                if unscrubbed.is_empty() || pass == MAX_SCRUB_PASSES {
                    // Extract every reaping entry whose views have all been scrubbed; leave any
                    // entry that still gained an unscrubbed late view at the pass cap armed for
                    // the next `reap_completed` call so no view is ever destroyed unscrubbed.
                    let mut extracted = Vec::new();
                    let mut i = 0;
                    while i < inner.pending_retired.len() {
                        let is_target = inner.pending_retired[i].reaping
                            && reaping_ids.contains(&inner.pending_retired[i].retire_id);
                        if !is_target {
                            i += 1;
                            continue;
                        }
                        let all_scrubbed = descriptors.is_none()
                            || inner.pending_retired[i]
                                .view_ids
                                .iter()
                                .all(|v| scrubbed_views.contains(v));
                        if all_scrubbed {
                            extracted.push(inner.pending_retired.swap_remove(i));
                        } else {
                            inner.pending_retired[i].reaping = false;
                            i += 1;
                        }
                    }
                    if inner.pending_retired.is_empty() && inner.pending_retired_views.is_empty() {
                        self.has_pending_retired.store(false, Ordering::Release);
                    }
                    (HashSet::new(), Some(extracted))
                } else {
                    (unscrubbed, None)
                }
            };
            if let Some(extracted) = extracted {
                ready = extracted;
                break;
            }
            if let Some(ref registry) = descriptors {
                let _ = registry.scrub_texture_views(host, &to_scrub);
            }
            scrubbed_views.extend(to_scrub);
        }
        if ready.is_empty() {
            return 0;
        }
        let mut destroyed_count = 0u64;
        let mut destroyed_bytes = 0u64;
        let mut failed_count = 0u64;
        let mut failed_bytes = 0u64;
        let mut destroyed_views = Vec::new();
        let mut iter = ready.into_iter();
        while let Some(entry) = iter.next() {
            if (destroyed_count > 0 || failed_count > 0)
                && deadline.is_some_and(|d| Instant::now() >= d)
            {
                let mut deferred: Vec<PendingRetiredInlineTexture> =
                    std::iter::once(entry).chain(iter).collect();
                enum DeferOutcome {
                    Requeued,
                    FailedClosed(Vec<PendingRetiredInlineTexture>),
                    Closed(Vec<PendingRetiredInlineTexture>),
                }
                let outcome = {
                    let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                    if inner.quiesce_failed {
                        DeferOutcome::FailedClosed(deferred)
                    } else if inner.closed {
                        DeferOutcome::Closed(deferred)
                    } else {
                        for item in &mut deferred {
                            item.reaping = false;
                        }
                        inner.pending_retired.extend(deferred);
                        self.has_pending_retired.store(true, Ordering::Release);
                        DeferOutcome::Requeued
                    }
                };
                match outcome {
                    DeferOutcome::Requeued => {}
                    DeferOutcome::FailedClosed(entries) => {
                        for item in entries {
                            failed_count = failed_count.saturating_add(1);
                            failed_bytes = failed_bytes.saturating_add(item.estimated_bytes);
                            if let Some(backing) = item.backing.as_ref() {
                                backing.mark_destroyed();
                            }
                        }
                    }
                    DeferOutcome::Closed(entries) => {
                        for item in entries {
                            for view_id in item.view_ids {
                                host.destroy_texture_view(view_id);
                                destroyed_views.push(view_id);
                            }
                            let can_destroy = item
                                .backing
                                .as_ref()
                                .is_none_or(|b| b.destroy_host_resources(host));
                            if can_destroy {
                                host.destroy_texture(item.texture_id);
                                destroyed_count = destroyed_count.saturating_add(1);
                                destroyed_bytes =
                                    destroyed_bytes.saturating_add(item.estimated_bytes);
                            } else {
                                failed_count = failed_count.saturating_add(1);
                                failed_bytes = failed_bytes.saturating_add(item.estimated_bytes);
                            }
                        }
                    }
                }
                break;
            }
            for view_id in entry.view_ids {
                host.destroy_texture_view(view_id);
                destroyed_views.push(view_id);
            }
            let can_destroy = entry
                .backing
                .as_ref()
                .is_none_or(|b| b.destroy_host_resources(host));
            if can_destroy {
                host.destroy_texture(entry.texture_id);
                destroyed_count = destroyed_count.saturating_add(1);
                destroyed_bytes = destroyed_bytes.saturating_add(entry.estimated_bytes);
            } else {
                failed_count = failed_count.saturating_add(1);
                failed_bytes = failed_bytes.saturating_add(entry.estimated_bytes);
            }
        }
        if let Some(ref registry) = descriptors
            && !destroyed_views.is_empty()
        {
            registry.clear_retired_texture_views(destroyed_views);
        }
        if destroyed_count > 0 {
            self.telemetry
                .record_retired_destroyed(destroyed_count, destroyed_bytes);
        }
        if failed_count > 0 {
            self.telemetry
                .record_retired_failed_closed(failed_count, failed_bytes);
        }
        destroyed_count as usize
    }

    /// Drain all live views, live textures, and pending retired entries for `DeviceState::drop`.
    pub(crate) fn take_for_device_drop(&self) -> InlineTextureDropBatch {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.closed = true;
        let mut live_views = std::mem::take(&mut inner.unindexed_views);
        let live_entries = std::mem::take(&mut inner.entries);
        inner.lru.clear();
        inner.by_texture_id.clear();
        inner.tracked_srv_views.clear();
        let live_bytes = std::mem::take(&mut inner.live_bytes);
        let live_count = live_entries.len() as u64;
        let mut live_textures = Vec::with_capacity(live_entries.len());
        let mut live_views_count = live_views.len() as u64;
        for (_, item) in live_entries {
            live_views_count = live_views_count.saturating_add(item.cached_views.len() as u64);
            live_views.extend(item.cached_views);
            live_textures.push((item.entry, item.backing));
        }
        if live_count > 0 || live_bytes > 0 || live_views_count > 0 {
            self.telemetry.record_live_dropped_on_shutdown(
                live_count,
                live_bytes,
                live_views_count,
            );
        }
        let pending = std::mem::take(&mut inner.pending_retired);
        let pending_views = std::mem::take(&mut inner.pending_retired_views);
        self.has_pending_retired.store(false, Ordering::Release);
        let (pending_retired, pending_retired_views) = if inner.quiesce_failed {
            let mut failed_count = 0u64;
            let mut failed_bytes = 0u64;
            for entry in pending {
                failed_count = failed_count.saturating_add(1);
                failed_bytes = failed_bytes.saturating_add(entry.estimated_bytes);
                if let Some(b) = entry.backing.as_ref() {
                    b.mark_destroyed();
                }
            }
            if failed_count > 0 {
                self.telemetry
                    .record_retired_failed_closed(failed_count, failed_bytes);
            }
            (Vec::new(), Vec::new())
        } else {
            (
                pending
                    .into_iter()
                    .map(|p| (p.texture_id, p.backing, p.view_ids, p.estimated_bytes))
                    .collect(),
                pending_views.into_iter().map(|p| p.view_id).collect(),
            )
        };
        InlineTextureDropBatch {
            live_views,
            live_textures,
            pending_retired,
            pending_retired_views,
        }
    }

    pub(crate) fn record_drop_retired_destroyed(&self, count: u64, bytes: u64) {
        if count > 0 {
            self.telemetry.record_retired_destroyed(count, bytes);
        }
    }

    pub(crate) fn record_drop_retired_failed_closed(&self, count: u64, bytes: u64) {
        if count > 0 {
            self.telemetry.record_retired_failed_closed(count, bytes);
        }
    }
}

impl DeferredInlineTextureReaper for InlineTextureCache {
    fn reap_completed(&self, host: &dyn HostGpu) -> usize {
        InlineTextureCache::reap_completed(self, host)
    }

    fn evict_idle(self: Arc<Self>, host: &Arc<dyn HostGpu>, upload_tracker: &Arc<UploadTracker>) {
        // The pass runs detached; it holds its own references.
        drop(InlineTextureCache::evict_idle(&self, host, upload_tracker));
    }
}

fn texture_va_entry_matches(entry: &TextureVaEntry, res_desc: &D3D12_RESOURCE_DESC) -> bool {
    let expected_depth_or_array = res_desc.depth_or_array_size.max(1);
    let expected_height = if res_desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        1
    } else {
        res_desc.height
    };
    let expected_mips = if res_desc.mip_levels == 0 {
        entry.mip_levels
    } else {
        res_desc.mip_levels
    };
    entry.dimension == res_desc.dimension
        && entry.width == res_desc.width
        && entry.height == expected_height
        && entry.depth_or_array == expected_depth_or_array
        && entry.mip_levels >= expected_mips
}

fn expanded_texture_mip_levels(res_desc: &D3D12_RESOURCE_DESC) -> Option<u16> {
    if res_desc.width == 0 || res_desc.width > u64::from(u32::MAX) {
        return None;
    }
    if res_desc.dimension != D3D12_RESOURCE_DIMENSION_TEXTURE1D && res_desc.height == 0 {
        return None;
    }
    Some(res_desc.resolved_mip_levels())
}

pub(in crate::device) fn resolve_or_create_xbox_texture(
    state: &DeviceState,
    res_desc: &D3D12_RESOURCE_DESC,
    guest_va: u64,
    desc_format: DXGI_FORMAT,
    require_uav: bool,
) -> Result<(TextureVaEntry, bool, u64), &'static str> {
    let _cost = crate::frame_cost::scope(crate::frame_cost::Category::TextureUpload);
    let telemetry = state.xbox_inline_textures.telemetry();
    if let Some(entry) = state.texture_addrs.resolve(guest_va) {
        if texture_va_entry_matches(&entry, res_desc) {
            let is_dual = state
                .dual_depth_uav_textures
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .contains_key(&entry.texture_id);
            if require_uav && !is_dual {
                if entry.format.is_block_compressed() {
                    telemetry.record_texture_addr_miss_uav_unsupported();
                    return Err("unsupported_format");
                }
                if !state
                    .host
                    .texture_desc(entry.texture_id)
                    .is_ok_and(|d| d.usage.unordered_access)
                {
                    telemetry.record_texture_addr_miss_uav_unsupported();
                    return Err("unsupported_usage");
                }
            }
            telemetry.record_texture_addr_hit();
            return Ok((entry, false, 0));
        }
        telemetry.record_texture_addr_miss_desc_mismatch();
    } else {
        telemetry.record_texture_addr_miss_untracked();
    }
    let Some(expanded_mips) = expanded_texture_mip_levels(res_desc) else {
        return Err("invalid-subresource");
    };
    let mut gantry_rd = *res_desc;
    gantry_rd.mip_levels = expanded_mips;
    if dxgi_to_format(res_desc.format).is_none()
        && desc_format != DXGI_FORMAT_UNKNOWN
        && dxgi_to_format(desc_format).is_some()
    {
        gantry_rd.format = desc_format;
    }
    let Ok(GantryResourceDesc::Texture(mut tex_desc, format)) =
        d3d12_resource_desc_to_gantry(&gantry_rd, MemoryClass::Device, 0)
    else {
        return Err("unsupported_format");
    };
    if require_uav {
        if tex_desc.format.is_block_compressed() {
            return Err("unsupported_format");
        }
        tex_desc.usage.unordered_access = true;
    } else {
        tex_desc.usage.sampled = true;
    }
    if !tex_desc.format.is_depth() {
        tex_desc.usage.depth_stencil = false;
    }
    if tex_desc.format.is_block_compressed() {
        tex_desc.usage.render_target = false;
        tex_desc.usage.depth_stencil = false;
        tex_desc.usage.unordered_access = false;
    }
    let key = InlineTextureKey {
        guest_va,
        dimension: res_desc.dimension,
        width: res_desc.width,
        height: tex_desc.height,
        depth_or_array: if res_desc.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            tex_desc.depth as u16
        } else {
            tex_desc.array_layers as u16
        },
        mip_levels: tex_desc.mip_levels as u16,
        format,
        layout: res_desc.layout,
        unordered_access: tex_desc.usage.unordered_access,
    };
    if let Some((cached, backing)) = state.xbox_inline_textures.lookup_and_touch(&key) {
        telemetry.record_cache_hit();
        let uploaded = backing
            .as_ref()
            .map(|b| state.upload_tracker.upload_on_reference(&state.host, b))
            .unwrap_or(0);
        return Ok((cached, true, uploaded));
    }
    telemetry.record_cache_miss();
    let backing_spec = state.virtual_allocation_query.as_ref().and_then(|query| {
        let base_addr = usize::try_from(guest_va).ok().filter(|&a| a != 0)?;
        let layout = compute_xbox_texture_layout(&gantry_rd)?;
        Some((base_addr, layout, query.clone()))
    });
    if backing_spec.is_some() {
        tex_desc.usage.copy_dest = true;
    }
    let estimated_bytes = estimate_texture_bytes(&tex_desc);
    let image_cost = crate::frame_cost::scope(crate::frame_cost::Category::TextureImageView);
    let tex_id = match state.host.create_texture(&tex_desc) {
        Ok(tex_id) => tex_id,
        Err(GpuError::OutOfMemory) => return Err(HOST_OUT_OF_MEMORY),
        Err(_) => return Err(HOST_CREATE_FAILED),
    };
    drop(image_cost);
    let entry = TextureVaEntry {
        texture_id: tex_id,
        format,
        dimension: res_desc.dimension,
        width: u64::from(tex_desc.width),
        height: tex_desc.height,
        depth_or_array: key.depth_or_array,
        mip_levels: key.mip_levels,
    };
    let is_non_writable = !tex_desc.usage.render_target
        && !tex_desc.usage.depth_stencil
        && !tex_desc.usage.unordered_access;
    let is_linear_layout = is_linear_texture_layout(gantry_rd.layout);
    let backing = backing_spec.map(|(base_addr, layout, query)| {
        Arc::new(
            XboxTextureGuestBacking::new_with_reaper(
                base_addr,
                layout,
                query,
                gantry_rd.format,
                format,
                tex_id,
                tex_desc.initial_state,
                Arc::clone(state.upload_tracker.staging_reaper()),
            )
            .with_memory_pinner(state.memory_pinner.clone())
            .with_telemetry(state.xbox_inline_textures.shared_telemetry()),
        )
    });
    let (existing, victims) = state.xbox_inline_textures.insert_and_evict(
        key,
        entry,
        backing.clone(),
        estimated_bytes,
        !is_non_writable,
    );
    if let Some((winner, winner_backing)) = existing {
        // Unexposed losing handle: destroy immediately outside all locks.
        state.host.destroy_texture(tex_id);
        let uploaded = winner_backing
            .as_ref()
            .map(|b| state.upload_tracker.upload_on_reference(&state.host, b))
            .unwrap_or(0);
        return Ok((winner, true, uploaded));
    }
    if !victims.is_empty() {
        let mut retire_ids = Vec::with_capacity(victims.len());
        for victim in &victims {
            retire_ids.push(victim.retire_id);
            if let Some(b) = victim.backing.as_ref() {
                b.mark_destroyed();
                state.upload_tracker.unregister_inline_xbox_texture(b);
            }
        }
        // Invalidate evicted views' CPU tokens strictly BEFORE snapshotting
        // `(retire_epoch, tickets)` without mutating live shader-visible GPU descriptor heaps.
        // Host descriptor scrubbing runs later during `reap_completed` after the timeline completes.
        state
            .xbox_inline_textures
            .invalidate_retired_view_tokens_bounded(&retire_ids);
        // Strict `DeviceTimeline` invariant: read `current_epoch()` BEFORE `snapshot_tickets()`
        // so any active recording command list is tracked in either `active` or `in_flight`.
        let retire_epoch = state.device_timeline.current_epoch();
        let tickets = state.device_timeline.snapshot_tickets();
        state
            .xbox_inline_textures
            .arm_retired(&retire_ids, retire_epoch, &tickets);
        let _ = state.xbox_inline_textures.reap_completed(&*state.host);
    }
    if let Some(ref b) = backing {
        state
            .upload_tracker
            .queue_first_upload(&state.host, b, is_non_writable, is_linear_layout);
    }
    Ok((entry, true, 0))
}

/// [`resolve_or_create_xbox_texture`] for a new shader view. The guard keeps idle eviction off
/// the texture: hold it until the view is in its slot and registered. An allocation refused for
/// memory is retried once after a reclaim (`reclaim.rs`); what an open command list pins stays.
pub(in crate::device) fn resolve_xbox_texture_for_view<'a>(
    state: &'a DeviceState,
    res_desc: &D3D12_RESOURCE_DESC,
    guest_va: u64,
    desc_format: DXGI_FORMAT,
    require_uav: bool,
) -> (
    RwLockReadGuard<'a, ()>,
    Result<(TextureVaEntry, bool, u64), &'static str>,
) {
    let cache = &state.xbox_inline_textures;
    let resolve =
        || resolve_or_create_xbox_texture(state, res_desc, guest_va, desc_format, require_uav);
    cache.evict_for_budget(&state.host, &state.upload_tracker);
    let in_use = cache.use_guard();
    let first = resolve();
    if first.as_ref().err() != Some(&HOST_OUT_OF_MEMORY) {
        if first.as_ref().err() == Some(&HOST_CREATE_FAILED) {
            cache.note_create_failure(res_desc);
        }
        return (in_use, first);
    }
    drop(in_use);
    super::reclaim::reclaim(state);
    let in_use = cache.use_guard();
    let mut second = resolve();
    if second.as_ref().err() == Some(&HOST_OUT_OF_MEMORY) {
        super::reclaim::note_refused_again(state);
        second = Err(HOST_CREATE_FAILED);
    }
    if second.as_ref().err() == Some(&HOST_CREATE_FAILED) {
        cache.note_create_failure(res_desc);
    }
    (in_use, second)
}
