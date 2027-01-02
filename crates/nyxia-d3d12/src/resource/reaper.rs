//! Device-owned deferred destruction queue for host textures and associated companion/guest
//! resources, with bounded live reclamation and descriptor-heap scrubbing.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use gantry_host_api::resource::{Format, TextureAspect, TextureViewDesc, TextureViewDimension};
use gantry_host_api::{BufferId, HostGpu, TextureId, TextureViewId};

use super::{
    DEFAULT_TIMELINE_RECLAIM_TIMEOUT, DeviceTimeline, GuestAllocation, TimelineTicketSnapshot,
    XboxTextureGuestBacking,
};
use crate::heap::DescriptorRegistry;

/// Default retired-texture byte watermark triggering automatic live quiesce-and-reclaim
/// (`256 MiB`). Keeps ordinary low-churn frames free of mid-frame `wait_idle()` stalls while
/// bounding GPU VRAM and guest VA retention under sustained texture churn.
pub const DEFAULT_LIVE_RECLAIM_BYTES_WATERMARK: u64 = 256 * 1024 * 1024;

/// Default retired-texture count watermark triggering automatic live quiesce-and-reclaim.
pub const DEFAULT_LIVE_RECLAIM_COUNT_WATERMARK: usize = 512;

/// Host texture handles and backing allocations retired for quiescent teardown.
pub(crate) struct RetiredTexture {
    pub(crate) id: TextureId,
    pub(crate) estimated_bytes: u64,
    pub(crate) companion_textures: [Option<TextureId>; 2],
    pub(crate) staging_buffer: Option<BufferId>,
    pub(crate) xbox_texture_backing: Option<Arc<XboxTextureGuestBacking>>,
    pub(crate) guest_allocation: Option<GuestAllocation>,
    pub(crate) tickets: TimelineTicketSnapshot,
    pub(crate) retire_epoch: u64,
}

/// Destroy the host GPU handles of a single retired texture and return any owned
/// [`GuestAllocation`] that is safe to free once caller locks are dropped.
///
/// Must be called only after the host GPU is quiescent (or for an unexposed/detached texture
/// that was never shared with device descriptor heaps or command lists). Companion textures and
/// dual-depth staging buffers are always destroyed unconditionally; if an attached
/// [`XboxTextureGuestBacking`] fails its upload-fence wait, fails closed by skipping primary
/// `destroy_texture(entry.id)` and intentionally leaking any associated [`GuestAllocation`]
/// (returning `None`).
fn destroy_retired_texture_host_resources(
    host: &dyn HostGpu,
    mut entry: RetiredTexture,
) -> Option<GuestAllocation> {
    let can_destroy_texture = entry
        .xbox_texture_backing
        .take()
        .is_none_or(|backing| backing.destroy_host_resources(host));
    for companion_id in entry.companion_textures.into_iter().flatten() {
        host.destroy_texture(companion_id);
    }
    if let Some(staging_id) = entry.staging_buffer.take() {
        host.destroy_buffer(staging_id);
    }
    if can_destroy_texture {
        host.destroy_texture(entry.id);
        entry.guest_allocation.take()
    } else {
        if let Some(allocation) = entry.guest_allocation.take() {
            std::mem::forget(allocation);
        }
        None
    }
}

/// Destroy a single retired texture and its associated companion/staging/guest resources.
///
/// Must be called only after the host GPU is quiescent (or for an unexposed/detached texture
/// that was never shared with device descriptor heaps or command lists). Companion textures and
/// dual-depth staging buffers are always destroyed unconditionally; if an attached
/// [`XboxTextureGuestBacking`] fails its upload-fence wait, fails closed by skipping primary
/// `destroy_texture(entry.id)` and intentionally leaking any associated [`GuestAllocation`].
pub(crate) fn destroy_retired_texture(host: &dyn HostGpu, entry: RetiredTexture) {
    if let Some(allocation) = destroy_retired_texture_host_resources(host, entry) {
        allocation.free();
    }
}

/// Fail closed on a retired texture when host quiescence (`wait_idle`) failed.
///
/// Marks any [`XboxTextureGuestBacking`] destroyed so upload tracking stops touching it,
/// intentionally leaks any [`GuestAllocation`] via [`std::mem::forget`] rather than freeing
/// potentially live GPU memory, and skips all host `destroy_texture` / `destroy_buffer` calls.
pub(crate) fn fail_closed_retired_texture(mut entry: RetiredTexture) {
    if let Some(backing) = entry.xbox_texture_backing.take() {
        backing.mark_destroyed();
    }
    if let Some(allocation) = entry.guest_allocation.take() {
        std::mem::forget(allocation);
    }
}

/// Canonical per-texture key for deduplicating identical host `TextureViewId` creations.
///
/// Captures every field of [`TextureViewDesc`] except `texture` (which is the outer map key),
/// plus `is_uav` so SRV (`Descriptor::Texture`) and UAV/storage (`Descriptor::StorageTexture`)
/// views never alias. Keeping SRV and UAV views separate guarantees `#1371`
/// `rebind_texture_view_and_retire` never retires a view still held by a storage descriptor slot
/// and preserves exact `frame_inspect` view kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TextureViewCacheKey {
    pub(crate) dimension: TextureViewDimension,
    pub(crate) format: Format,
    pub(crate) aspect: TextureAspect,
    pub(crate) base_mip: u32,
    pub(crate) mip_count: u32,
    pub(crate) base_layer: u32,
    pub(crate) layer_count: u32,
    pub(crate) is_uav: bool,
}

impl TextureViewCacheKey {
    /// Build a canonical view cache key from the resolved host [`TextureViewDesc`].
    #[must_use]
    pub(crate) const fn from_desc(desc: &TextureViewDesc, is_uav: bool) -> Self {
        Self {
            dimension: desc.dimension,
            format: desc.format,
            aspect: desc.aspect,
            base_mip: desc.base_mip,
            mip_count: desc.mip_count,
            base_layer: desc.base_layer,
            layer_count: desc.layer_count,
            is_uav,
        }
    }
}

/// Result of attempting to register a newly created resource child view under a canonical key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChildViewRegistration {
    /// Stored in the reaper (either under `key` for live textures or in `views` only if already
    /// retired awaiting scrub/destruction). Caller MUST NOT destroy it on descriptor-write failure.
    Inserted(TextureViewId),
    /// Another thread won the race for `(texture_id, key)`. The caller's newly created view was
    /// NEVER stored or published and MUST be destroyed immediately outside locks.
    Existing(TextureViewId),
    /// Reaper is closed, detached, or quiesce-failed; the view was NOT stored. Caller should
    /// destroy it if descriptor publication fails.
    Untracked(TextureViewId),
}

#[derive(Default)]
struct TextureChildViews {
    views: Vec<TextureViewId>,
    by_key: HashMap<TextureViewCacheKey, TextureViewId>,
}

struct DeferredTextureReaperInner {
    retired: Vec<RetiredTexture>,
    retired_bytes: u64,
    seen: HashSet<TextureId>,
    child_views: HashMap<TextureId, TextureChildViews>,
    max_retired_bytes: u64,
    max_retired_count: usize,
    closed: bool,
    detached: bool,
    quiesce_failed: bool,
}

impl DeferredTextureReaperInner {
    fn exceeds_live_watermark(&self) -> bool {
        !self.retired.is_empty()
            && ((self.max_retired_bytes > 0 && self.retired_bytes >= self.max_retired_bytes)
                || (self.max_retired_count > 0 && self.retired.len() >= self.max_retired_count))
    }

    fn take_dead_views_for_entries(
        &mut self,
        entries: &[RetiredTexture],
    ) -> HashSet<TextureViewId> {
        let mut dead_views = HashSet::new();
        for entry in entries {
            if let Some(child) = self.child_views.remove(&entry.id) {
                dead_views.extend(child.views);
            }
            for companion_id in entry.companion_textures.into_iter().flatten() {
                if let Some(child) = self.child_views.remove(&companion_id) {
                    dead_views.extend(child.views);
                }
            }
        }
        dead_views
    }
}

/// Device-owned deferral queue for host [`TextureId`] handles released while shader-visible
/// bindless descriptor heaps or open command lists may still reference child views.
///
/// In D3D12, titles using bindless descriptor tables are not required to zero out freed slots
/// in shader-visible descriptor heaps before releasing an `ID3D12Resource`. Because Gantry's
/// `VkHost::destroy_texture` synchronously removes all child `TextureViewId`s and increments
/// `destroy_epoch`, destroying a texture mid-frame on `ResourceInner::drop` poisons open and
/// subsequent command lists whose bound descriptor table ranges cover a stale view with
/// `GpuError::InvalidHandle`.
///
/// Textures retired here remain live without mid-frame stalls during normal play, while
/// bounded live reclamation ([`Self::drain_live`]) triggers automatically past configurable
/// retired byte/count watermarks or on `GuestResourceAllocator` / host OOM retry:
/// 1. Quiesce via [`HostGpu::wait_idle`] (failing closed if `wait_idle` returns an error),
/// 2. Scrub all tracked child `TextureViewId`s out of live `CBV_SRV_UAV` descriptor heaps and
///    invalidate matching Xbox descriptor tokens via `DescriptorRegistry::scrub_texture_views`
///    so neither open nor future bindless command lists can observe a destroyed child view,
/// 3. Destroy retired textures/companions/staging buffers and free owned `GuestAllocation`s.
///
/// On `DeviceState::drop`, any remaining retired textures drain under the same single
/// [`HostGpu::wait_idle`] shared with [`crate::heap::DeferredTextureViewReaper`] (destroying
/// views first, then inline resources, then retired textures and guest allocations). Surviving
/// device-owned `ID3D12Resource`s dropped after `DeviceState::drop` quiesce once and destroy
/// once (or fail closed if quiesce failed).
pub struct DeferredTextureReaper {
    drain_lock: Mutex<()>,
    reclaim_epoch: AtomicU64,
    /// Mirror of `inner.retired.len()` updated under `inner` so empty-queue `reap_completed`
    /// calls short-circuit lock-free with zero mutex or fence-poll overhead.
    pending_count: AtomicUsize,
    descriptors: Option<Weak<DescriptorRegistry>>,
    timeline: Option<Arc<DeviceTimeline>>,
    inner: Mutex<DeferredTextureReaperInner>,
}

impl fmt::Debug for DeferredTextureReaper {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        f.debug_struct("DeferredTextureReaper")
            .field("pending_count", &inner.retired.len())
            .field("pending_bytes", &inner.retired_bytes)
            .field("max_retired_bytes", &inner.max_retired_bytes)
            .field("max_retired_count", &inner.max_retired_count)
            .field("closed", &inner.closed)
            .field("detached", &inner.detached)
            .field("quiesce_failed", &inner.quiesce_failed)
            .finish()
    }
}

impl Default for DeferredTextureReaper {
    fn default() -> Self {
        Self::new()
    }
}

impl DeferredTextureReaper {
    /// Create a new device-scoped deferred texture reaper without a descriptor registry hook.
    #[must_use]
    pub fn new() -> Self {
        Self::new_with_descriptors(None, None)
    }

    /// Create a new device-scoped deferred texture reaper linked weakly to `descriptors` so
    /// live reclamation scrubs child views and invalidates Xbox descriptor tokens before
    /// destroying retired host textures.
    #[allow(dead_code)]
    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_descriptors(descriptors: Weak<DescriptorRegistry>) -> Self {
        Self::new_with_descriptors(Some(descriptors), None)
    }

    /// Create a new device-scoped deferred texture reaper linked weakly to `descriptors` and
    /// gated on `timeline` so live reclamation uses non-blocking timeline polling / bounded
    /// `wait_fence` instead of mid-frame `host.wait_idle()`.
    #[must_use]
    pub(crate) fn with_descriptors_and_timeline(
        descriptors: Weak<DescriptorRegistry>,
        timeline: Arc<DeviceTimeline>,
    ) -> Self {
        Self::new_with_descriptors(Some(descriptors), Some(timeline))
    }

    fn new_with_descriptors(
        descriptors: Option<Weak<DescriptorRegistry>>,
        timeline: Option<Arc<DeviceTimeline>>,
    ) -> Self {
        Self {
            drain_lock: Mutex::new(()),
            reclaim_epoch: AtomicU64::new(0),
            pending_count: AtomicUsize::new(0),
            descriptors,
            timeline,
            inner: Mutex::new(DeferredTextureReaperInner {
                retired: Vec::new(),
                retired_bytes: 0,
                seen: HashSet::new(),
                child_views: HashMap::new(),
                max_retired_bytes: DEFAULT_LIVE_RECLAIM_BYTES_WATERMARK,
                max_retired_count: DEFAULT_LIVE_RECLAIM_COUNT_WATERMARK,
                closed: false,
                detached: false,
                quiesce_failed: false,
            }),
        }
    }

    /// Create an already-closed detached reaper for standalone resources constructed without a
    /// parent `DeviceState` (such as swapchain backbuffers or isolated unit-test resources).
    #[must_use]
    pub(crate) fn new_detached() -> Self {
        Self {
            drain_lock: Mutex::new(()),
            reclaim_epoch: AtomicU64::new(0),
            pending_count: AtomicUsize::new(0),
            descriptors: None,
            timeline: None,
            inner: Mutex::new(DeferredTextureReaperInner {
                retired: Vec::new(),
                retired_bytes: 0,
                seen: HashSet::new(),
                child_views: HashMap::new(),
                max_retired_bytes: 0,
                max_retired_count: 0,
                closed: true,
                detached: true,
                quiesce_failed: false,
            }),
        }
    }

    /// Number of retired textures currently awaiting quiescent destruction.
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.pending_count.load(Ordering::Acquire)
    }

    /// Estimated total bytes of retired textures currently awaiting quiescent destruction.
    #[must_use]
    pub fn pending_bytes(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retired_bytes
    }

    /// Configure the live-reclamation byte and count watermarks (`0` disables that axis).
    pub fn set_live_reclaim_watermarks(&self, max_bytes: u64, max_count: usize) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.max_retired_bytes = max_bytes;
        inner.max_retired_count = max_count;
    }

    /// Live shader views registered over this device's resource textures (memory ledger).
    pub(crate) fn child_view_count(&self) -> u64 {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner
            .child_views
            .values()
            .map(|c| c.views.len() as u64)
            .sum()
    }

    /// Non-blocking `(pending_count, pending_bytes, child_view_count)` snapshot for live
    /// inspection. Returns `None` immediately when another thread holds `inner` (for example
    /// while `reap_completed` polls timeline fences).
    pub(crate) fn try_ledger_counts(&self) -> Option<(u64, u64, u64)> {
        let inner = match self.inner.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        let child_views = inner
            .child_views
            .values()
            .map(|c| c.views.len() as u64)
            .sum();
        Some((inner.retired.len() as u64, inner.retired_bytes, child_views))
    }

    /// Look up an existing live child [`TextureViewId`] registered for `(texture_id, key)`.
    ///
    /// Returns `None` when the reaper is inactive/detached or when `texture_id` has already been
    /// retired into the pending destruction queue.
    pub(crate) fn find_child_view(
        &self,
        texture_id: TextureId,
        key: &TextureViewCacheKey,
    ) -> Option<TextureViewId> {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.closed
            || inner.detached
            || inner.quiesce_failed
            || inner.seen.contains(&texture_id)
        {
            return None;
        }
        inner
            .child_views
            .get(&texture_id)
            .and_then(|child| child.by_key.get(key).copied())
    }

    /// Record a shader-visible SRV/UAV child [`TextureViewId`] created over `texture_id` so
    /// live reclamation can scrub it from live descriptor heaps before destroying `texture_id`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn register_child_view(&self, texture_id: TextureId, view_id: TextureViewId) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.closed || inner.detached || inner.quiesce_failed {
            return;
        }
        inner
            .child_views
            .entry(texture_id)
            .or_default()
            .views
            .push(view_id);
    }

    /// Register `view_id` as the canonical child view for `(texture_id, key)` on a live texture.
    ///
    /// If a concurrent thread already inserted a view for `(texture_id, key)`, returns
    /// [`ChildViewRegistration::Existing`] with the winning view so the caller can immediately
    /// destroy its never-published loser outside locks.
    pub(crate) fn register_or_get_child_view(
        &self,
        texture_id: TextureId,
        key: TextureViewCacheKey,
        view_id: TextureViewId,
    ) -> ChildViewRegistration {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.closed || inner.detached || inner.quiesce_failed {
            return ChildViewRegistration::Untracked(view_id);
        }
        let is_retired = inner.seen.contains(&texture_id);
        let child = inner.child_views.entry(texture_id).or_default();
        if is_retired {
            // Texture is already queued for destruction: track the view for scrubbing without
            // caching it for future reuse.
            child.views.push(view_id);
            return ChildViewRegistration::Inserted(view_id);
        }
        if let Some(&winner) = child.by_key.get(&key) {
            return ChildViewRegistration::Existing(winner);
        }
        child.views.push(view_id);
        child.by_key.insert(key, view_id);
        ChildViewRegistration::Inserted(view_id)
    }

    /// The texture a tracked child view was created over. A linear search, for diagnostics.
    pub(crate) fn texture_of_view(&self, view_id: TextureViewId) -> Option<TextureId> {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner
            .child_views
            .iter()
            .find(|(_, child)| child.views.contains(&view_id))
            .map(|(&texture_id, _)| texture_id)
    }

    /// Quiesce `host`, scrub all tracked child views of currently retired textures out of live
    /// descriptor heaps and Xbox descriptor tokens, and destroy those retired textures + free
    /// their guest allocations while keeping this reaper **open** for future retirements.
    ///
    /// Owned guest allocations are freed **after** dropping `drain_lock` so a title `XMemFree`
    /// hook that re-enters D3D12 resource creation or release on the calling thread cannot
    /// deadlock on `drain_lock`.
    ///
    /// Returns the number of retired textures reclaimed by this call. Fails closed (marking
    /// quiescence failed, leaking guest allocations, and skipping destroys/scrubs) if
    /// [`HostGpu::wait_idle`] returns an error.
    pub fn drain_live(&self, host: &dyn HostGpu) -> usize {
        let (reclaimed, to_free) = {
            let _drain_guard = self.drain_lock.lock().unwrap_or_else(|p| p.into_inner());
            self.drain_live_locked(host)
        };
        for allocation in to_free {
            allocation.free();
        }
        reclaimed
    }

    /// Attempt to reclaim retired textures and guest allocations during an OOM retry path.
    ///
    /// Returns `true` if this call (or a concurrent in-flight `drain_live` that finished while
    /// this caller waited on `drain_lock`) successfully reclaimed at least one retired texture.
    /// Owned guest allocations reclaimed by this call are freed after dropping `drain_lock` and
    /// before returning so the caller's retry observes the released guest VAs without risking
    /// re-entrant deadlock on `drain_lock`.
    pub(crate) fn drain_live_for_oom(&self, host: &dyn HostGpu) -> bool {
        let epoch_before = self.reclaim_epoch.load(Ordering::Acquire);
        let (reclaimed, to_free, epoch_after) = {
            let _drain_guard = self.drain_lock.lock().unwrap_or_else(|p| p.into_inner());
            let (reclaimed, to_free) = self.drain_live_locked(host);
            let epoch_after = self.reclaim_epoch.load(Ordering::Acquire);
            (reclaimed, to_free, epoch_after)
        };
        for allocation in to_free {
            allocation.free();
        }
        reclaimed > 0 || epoch_after > epoch_before
    }

    /// Non-blockingly scrub and destroy all retired textures whose timeline submission tickets
    /// have completed. Never calls `host.wait_idle()` or `host.wait_fence()`.
    pub fn reap_completed(&self, host: &dyn HostGpu) -> usize {
        if self.pending_count.load(Ordering::Acquire) == 0 {
            return 0;
        }
        let (reclaimed, to_free) = {
            let Ok(_drain_guard) = self.drain_lock.try_lock() else {
                return 0;
            };
            let Some(ref timeline) = self.timeline else {
                return 0;
            };
            let (ready, dead_views, failed_entries) = {
                let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                if inner.quiesce_failed
                    || inner.closed
                    || inner.detached
                    || inner.retired.is_empty()
                {
                    return 0;
                }
                let mut ready = Vec::new();
                let mut failed = Vec::new();
                let mut i = 0;
                while i < inner.retired.len() {
                    let tickets_res = timeline.tickets_completed(&inner.retired[i].tickets);
                    let completed_res = match tickets_res {
                        Ok(true) => timeline.epoch_completed(inner.retired[i].retire_epoch),
                        other => other,
                    };
                    match completed_res {
                        Ok(true) => {
                            let entry = inner.retired.swap_remove(i);
                            inner.retired_bytes =
                                inner.retired_bytes.saturating_sub(entry.estimated_bytes);
                            inner.seen.remove(&entry.id);
                            ready.push(entry);
                        }
                        Ok(false) => {
                            i += 1;
                        }
                        Err(()) => {
                            inner.quiesce_failed = true;
                            inner.retired_bytes = 0;
                            inner.child_views.clear();
                            failed = std::mem::take(&mut inner.retired);
                            break;
                        }
                    }
                }
                let dead_views = if ready.is_empty() {
                    HashSet::new()
                } else {
                    inner.take_dead_views_for_entries(&ready)
                };
                self.pending_count
                    .store(inner.retired.len(), Ordering::Release);
                (ready, dead_views, failed)
            };
            if !failed_entries.is_empty() {
                for entry in ready.into_iter().chain(failed_entries) {
                    fail_closed_retired_texture(entry);
                }
                return 0;
            }
            if ready.is_empty() {
                return 0;
            }
            if !dead_views.is_empty()
                && let Some(descriptors) = self.descriptors.as_ref().and_then(Weak::upgrade)
            {
                let _ = descriptors.scrub_texture_views(host, &dead_views);
            }
            let count = ready.len();
            let mut to_free = Vec::new();
            for entry in ready {
                if let Some(allocation) = destroy_retired_texture_host_resources(host, entry) {
                    to_free.push(allocation);
                }
            }
            self.reclaim_epoch.fetch_add(1, Ordering::AcqRel);
            (count, to_free)
        };
        for allocation in to_free {
            allocation.free();
        }
        reclaimed
    }

    fn drain_live_locked(&self, host: &dyn HostGpu) -> (usize, Vec<GuestAllocation>) {
        let (entries, dead_views) = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.quiesce_failed || inner.closed || inner.detached || inner.retired.is_empty() {
                return (0, Vec::new());
            }
            let entries = if let Some(ref timeline) = self.timeline {
                let mut unpinned = Vec::new();
                let mut i = 0;
                while i < inner.retired.len() {
                    if timeline.is_epoch_active_pinned(inner.retired[i].retire_epoch) {
                        i += 1;
                    } else {
                        let entry = inner.retired.swap_remove(i);
                        inner.retired_bytes =
                            inner.retired_bytes.saturating_sub(entry.estimated_bytes);
                        inner.seen.remove(&entry.id);
                        unpinned.push(entry);
                    }
                }
                if unpinned.is_empty() {
                    return (0, Vec::new());
                }
                unpinned
            } else {
                let entries = std::mem::take(&mut inner.retired);
                inner.retired_bytes = 0;
                for entry in &entries {
                    inner.seen.remove(&entry.id);
                }
                entries
            };
            self.pending_count
                .store(inner.retired.len(), Ordering::Release);
            let dead_views = inner.take_dead_views_for_entries(&entries);
            (entries, dead_views)
        };
        let count = entries.len();
        let quiesced = if let Some(ref timeline) = self.timeline {
            entries.iter().all(|entry| {
                timeline
                    .wait_tickets_bounded(&entry.tickets, DEFAULT_TIMELINE_RECLAIM_TIMEOUT)
                    .is_ok()
                    && timeline
                        .wait_epoch_submitted_bounded(
                            entry.retire_epoch,
                            DEFAULT_TIMELINE_RECLAIM_TIMEOUT,
                        )
                        .is_ok()
            })
        } else {
            host.wait_idle().is_ok()
        };
        if !quiesced {
            self.mark_quiesce_failed();
            for entry in entries {
                fail_closed_retired_texture(entry);
            }
            return (0, Vec::new());
        }
        if !dead_views.is_empty()
            && let Some(descriptors) = self.descriptors.as_ref().and_then(Weak::upgrade)
        {
            let _ = descriptors.scrub_texture_views(host, &dead_views);
        }
        let mut to_free = Vec::new();
        for entry in entries {
            if let Some(allocation) = destroy_retired_texture_host_resources(host, entry) {
                to_free.push(allocation);
            }
        }
        self.reclaim_epoch.fetch_add(1, Ordering::AcqRel);
        (count, to_free)
    }

    /// Take all pending retired textures for device teardown and mark this reaper closed.
    ///
    /// The caller must quiesce the host via [`HostGpu::wait_idle`] before destroying the
    /// returned entries via [`destroy_retired_texture`], and call [`Self::mark_quiesce_failed`]
    /// plus [`fail_closed_retired_texture`] for each returned entry if `wait_idle` fails.
    pub(crate) fn take_for_device_drop(&self) -> Vec<RetiredTexture> {
        let (abandoned, entries) = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            inner.closed = true;
            inner.retired_bytes = 0;
            inner.child_views.clear();
            self.pending_count.store(0, Ordering::Release);
            if inner.quiesce_failed {
                (std::mem::take(&mut inner.retired), Vec::new())
            } else {
                (Vec::new(), std::mem::take(&mut inner.retired))
            }
        };
        for entry in abandoned {
            fail_closed_retired_texture(entry);
        }
        entries
    }

    /// Record that [`HostGpu::wait_idle`] failed during teardown so any surviving resources
    /// fail closed rather than destroying potentially in-flight textures or freeing guest memory.
    pub(crate) fn mark_quiesce_failed(&self) {
        let abandoned = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            inner.quiesce_failed = true;
            inner.retired_bytes = 0;
            inner.child_views.clear();
            let abandoned = std::mem::take(&mut inner.retired);
            self.pending_count.store(0, Ordering::Release);
            abandoned
        };
        for entry in abandoned {
            fail_closed_retired_texture(entry);
        }
    }

    /// Quiesce `host` via [`HostGpu::wait_idle`] and destroy all pending retired textures,
    /// marking this reaper closed. Fails closed without destroying textures or freeing guest
    /// allocations if `wait_idle` returns an error.
    pub fn drain_after_quiesce(&self, host: &dyn HostGpu) {
        let entries = self.take_for_device_drop();
        if entries.is_empty() {
            return;
        }
        if host.wait_idle().is_ok() {
            for entry in entries {
                destroy_retired_texture(host, entry);
            }
        } else {
            self.mark_quiesce_failed();
            for entry in entries {
                fail_closed_retired_texture(entry);
            }
        }
    }

    /// Retire a dropping texture while its parent device is live (triggering bounded live
    /// reclamation if the byte or count watermark is reached), destroy it immediately for a
    /// detached standalone resource, or quiesce-and-destroy it if the parent device has already
    /// dropped.
    pub(crate) fn retire_or_drain_on_resource_drop(
        &self,
        host: &dyn HostGpu,
        mut entry: RetiredTexture,
    ) {
        enum Action {
            Retired {
                try_reap: bool,
            },
            DrainLive,
            DestroyImmediate(RetiredTexture),
            QuiesceAndDestroy(Vec<RetiredTexture>),
            FailClosed {
                abandoned: Vec<RetiredTexture>,
                entry: RetiredTexture,
            },
        }
        if let Some(ref timeline) = self.timeline {
            // Read `current_epoch()` BEFORE `snapshot_tickets()` so any command list active during
            // retirement is either still in `active` or already transitioned to `in_flight`.
            entry.retire_epoch = timeline.current_epoch();
            entry.tickets = timeline.snapshot_tickets();
        }
        let action = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.quiesce_failed {
                inner.retired_bytes = 0;
                inner.child_views.clear();
                let abandoned = std::mem::take(&mut inner.retired);
                self.pending_count.store(0, Ordering::Release);
                Action::FailClosed { abandoned, entry }
            } else if inner.detached {
                inner.child_views.remove(&entry.id);
                for companion_id in entry.companion_textures.into_iter().flatten() {
                    inner.child_views.remove(&companion_id);
                }
                if inner.seen.insert(entry.id) {
                    Action::DestroyImmediate(entry)
                } else {
                    Action::Retired { try_reap: false }
                }
            } else if !inner.closed {
                if inner.seen.insert(entry.id) {
                    inner.retired_bytes = inner.retired_bytes.saturating_add(entry.estimated_bytes);
                    inner.retired.push(entry);
                    self.pending_count
                        .store(inner.retired.len(), Ordering::Release);
                }
                if inner.exceeds_live_watermark() {
                    Action::DrainLive
                } else {
                    Action::Retired { try_reap: false }
                }
            } else {
                let mut out = std::mem::take(&mut inner.retired);
                inner.retired_bytes = 0;
                self.pending_count.store(0, Ordering::Release);
                inner.child_views.remove(&entry.id);
                for companion_id in entry.companion_textures.into_iter().flatten() {
                    inner.child_views.remove(&companion_id);
                }
                if inner.seen.insert(entry.id) {
                    out.push(entry);
                }
                Action::QuiesceAndDestroy(out)
            }
        };
        match action {
            Action::Retired { try_reap } => {
                if try_reap {
                    let _ = self.reap_completed(host);
                }
            }
            Action::DrainLive => {
                if self.timeline.is_some() {
                    let _ = self.reap_completed(host);
                    let still_over = self
                        .inner
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .exceeds_live_watermark();
                    if still_over {
                        let _ = self.drain_live(host);
                    }
                } else {
                    let _ = self.drain_live(host);
                }
            }
            Action::DestroyImmediate(item) => destroy_retired_texture(host, item),
            Action::FailClosed { abandoned, entry } => {
                for item in abandoned {
                    fail_closed_retired_texture(item);
                }
                fail_closed_retired_texture(entry);
            }
            Action::QuiesceAndDestroy(entries) => {
                if entries.is_empty() {
                    return;
                }
                if host.wait_idle().is_ok() {
                    for item in entries {
                        destroy_retired_texture(host, item);
                    }
                } else {
                    self.mark_quiesce_failed();
                    for item in entries {
                        fail_closed_retired_texture(item);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
        DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
        ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
    };
    use gantry_host_api::descriptor::{
        Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
    };
    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, Format, GpuAddress, MappedRange, MemoryClass, MemoryHeapDesc,
        ResourceState, TextureDesc, TextureUsage, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use gantry_host_api::{
        BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
        GraphicsPipelineId, HeapId, HostGpu, RootSignatureId, SwapchainId, TextureId,
        TextureViewId,
    };

    use super::*;
    use crate::exports::{GuestAllocationOutcome, GuestResourceAllocator, GuestVirtualAllocation};
    use crate::resource::{XboxTextureGuestBacking, compute_xbox_texture_layout};
    use crate::types::{
        D3D12_RESOURCE_DESC, D3D12_RESOURCE_FLAG_NONE, D3D12_TEXTURE_LAYOUT_UNKNOWN,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    struct FailWaitFenceHost {
        inner: MockHost,
        destroyed_textures: Mutex<Vec<TextureId>>,
        destroyed_buffers: Mutex<Vec<BufferId>>,
    }

    impl FailWaitFenceHost {
        fn new() -> Self {
            Self {
                inner: MockHost::new(),
                destroyed_textures: Mutex::new(Vec::new()),
                destroyed_buffers: Mutex::new(Vec::new()),
            }
        }
    }

    impl HostGpu for FailWaitFenceHost {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &Features {
            self.inner.features()
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.destroyed_buffers.lock().unwrap().push(buffer);
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.destroyed_textures.lock().unwrap().push(texture);
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.inner.destroy_texture_view(view);
        }
        fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(heap);
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first_slot: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, first_slot, descriptors)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: CommandListId) {
            self.inner.destroy_command_list(list);
        }
        fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(list)
        }
        fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(list)
        }
        fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer_to_texture(list, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)
        }
        fn clear_render_target(
            &self,
            list: CommandListId,
            view: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(list, view, color)
        }
        fn clear_depth_stencil(
            &self,
            list: CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(list, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(list)
        }
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissors)
        }
        fn bind_graphics_pipeline(
            &self,
            list: CommandListId,
            pipeline: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, pipeline)
        }
        fn bind_compute_pipeline(
            &self,
            list: CommandListId,
            pipeline: ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(list, pipeline)
        }
        fn set_root_constants(
            &self,
            list: CommandListId,
            constants: RootConstants<'_>,
        ) -> GpuResult<()> {
            self.inner.set_root_constants(list, constants)
        }
        fn set_root_descriptor(
            &self,
            list: CommandListId,
            descriptor: RootDescriptor,
        ) -> GpuResult<()> {
            self.inner.set_root_descriptor(list, descriptor)
        }
        fn set_descriptor_table(
            &self,
            list: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(list, table)
        }
        fn set_vertex_buffers(
            &self,
            list: CommandListId,
            first_slot: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(list, first_slot, views)
        }
        fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
            self.inner.set_index_buffer(list, view)
        }
        fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
            self.inner.draw(list, args)
        }
        fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
            self.inner.draw_indexed(list, args)
        }
        fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
            self.inner.dispatch(list, args)
        }
        fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: FenceId) {
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, _fence: FenceId) -> GpuResult<u64> {
            // Keep ticket incomplete so `destroy_host_resources` enters `wait_fence`.
            Ok(0)
        }
        fn wait_fence(
            &self,
            _fence: FenceId,
            _value: u64,
            _timeout_ns: Option<u64>,
        ) -> GpuResult<()> {
            Err(GpuError::DeviceLost)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.inner.wait_idle()
        }
        fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
        fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
            self.inner.create_heap(desc)
        }
        fn destroy_heap(&self, heap: HeapId) {
            self.inner.destroy_heap(heap);
        }
        fn create_placed_buffer(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &BufferDesc,
        ) -> GpuResult<BufferId> {
            self.inner.create_placed_buffer(heap, offset, desc)
        }
    }

    struct TrackedAllocator {
        frees: Mutex<Vec<usize>>,
    }

    impl GuestResourceAllocator for TrackedAllocator {
        fn allocate(&self, _size: usize, _attributes: u64) -> GuestAllocationOutcome {
            GuestAllocationOutcome::Skipped
        }
        fn free(&self, address: usize, _attributes: u64) {
            self.frees.lock().unwrap().push(address);
        }
    }

    #[test]
    fn destroy_retired_texture_destroys_companions_and_staging_even_if_backing_wait_fails() {
        let host = Arc::new(FailWaitFenceHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let tex_desc = TextureDesc::texture_2d(
            2,
            2,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        );
        let primary_id = host.create_texture(&tex_desc).unwrap();
        let comp0 = host.create_texture(&tex_desc).unwrap();
        let comp1 = host.create_texture(&tex_desc).unwrap();
        let staging_id = host
            .create_buffer(
                &BufferDesc::new(64, BufferUsage::STAGING).in_memory(MemoryClass::Device),
            )
            .unwrap();

        let mut rd = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            2,
            2,
            D3D12_RESOURCE_FLAG_NONE,
        );
        rd.layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        let layout = compute_xbox_texture_layout(&rd).unwrap();
        let guest = vec![0x5Au8; layout.total_size];
        let base = guest.as_ptr() as usize;
        let len = guest.len();
        let query = Arc::new(move |addr: usize| {
            (addr >= base && addr < base + len).then_some(GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: len,
                region_base: base,
                region_size: len,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        });
        let backing = Arc::new(XboxTextureGuestBacking::new(
            base,
            layout,
            query,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            Format::R8G8B8A8Unorm,
            primary_id,
            ResourceState::Common,
        ));
        // Submit an upload so `destroy_host_resources` attempts `wait_fence` and returns `false`.
        backing.upload_subresources(&host_dyn, &[0]).unwrap();

        let allocator = Arc::new(TrackedAllocator {
            frees: Mutex::new(Vec::new()),
        });
        let allocation = GuestAllocation::new(
            Arc::clone(&allocator) as Arc<dyn GuestResourceAllocator>,
            base,
            0,
            false,
        );

        let entry = RetiredTexture {
            id: primary_id,
            estimated_bytes: len as u64,
            companion_textures: [Some(comp0), Some(comp1)],
            staging_buffer: Some(staging_id),
            xbox_texture_backing: Some(backing),
            guest_allocation: Some(allocation),
            tickets: Vec::new(),
            retire_epoch: 0,
        };
        destroy_retired_texture(&*host_dyn, entry);

        // Companions and staging buffer MUST still be destroyed (no leak), while primary_id
        // stays alive and guest_allocation is intentionally leaked fail-closed.
        let destroyed_tex = host.destroyed_textures.lock().unwrap().clone();
        assert!(destroyed_tex.contains(&comp0));
        assert!(destroyed_tex.contains(&comp1));
        assert!(!destroyed_tex.contains(&primary_id));
        assert!(host.destroyed_buffers.lock().unwrap().contains(&staging_id));
        assert!(allocator.frees.lock().unwrap().is_empty());
        drop(guest);
    }

    #[test]
    fn drain_live_and_oom_drop_drain_lock_before_guest_allocator_free() {
        use std::sync::atomic::AtomicBool;

        struct ReentrantAllocator {
            host: Arc<dyn HostGpu>,
            reaper: Arc<DeferredTextureReaper>,
            nested_tex: Mutex<Option<TextureId>>,
            reentered_empty_oom: AtomicBool,
            reentered_live_reclaimed: AtomicU64,
            frees: Mutex<Vec<usize>>,
        }

        impl GuestResourceAllocator for ReentrantAllocator {
            fn allocate(&self, _size: usize, _attributes: u64) -> GuestAllocationOutcome {
                GuestAllocationOutcome::Skipped
            }

            fn free(&self, address: usize, _attributes: u64) {
                self.frees.lock().unwrap().push(address);
                if let Some(nested_id) = self.nested_tex.lock().unwrap().take() {
                    // Re-entering `drain_live_for_oom` on an empty queue must neither deadlock
                    // on `drain_lock` nor report a spurious reclamation from the outer epoch.
                    let empty_oom = self.reaper.drain_live_for_oom(&*self.host);
                    self.reentered_empty_oom.store(empty_oom, Ordering::SeqCst);

                    // Retiring and draining another texture from inside the `free()` hook must
                    // also succeed without deadlocking on `drain_lock`.
                    self.reaper.retire_or_drain_on_resource_drop(
                        &*self.host,
                        RetiredTexture {
                            id: nested_id,
                            estimated_bytes: 16,
                            companion_textures: [None, None],
                            staging_buffer: None,
                            xbox_texture_backing: None,
                            guest_allocation: None,
                            tickets: Vec::new(),
                            retire_epoch: 0,
                        },
                    );
                    let reclaimed = self.reaper.drain_live(&*self.host);
                    self.reentered_live_reclaimed
                        .store(reclaimed as u64, Ordering::SeqCst);
                }
            }
        }

        let host = Arc::new(MockHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let tex_desc = TextureDesc::texture_2d(
            2,
            2,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                ..TextureUsage::NONE
            },
        );
        let tex_a = host.create_texture(&tex_desc).unwrap();
        let tex_b = host.create_texture(&tex_desc).unwrap();
        let tex_c = host.create_texture(&tex_desc).unwrap();
        let tex_d = host.create_texture(&tex_desc).unwrap();

        let reaper = Arc::new(DeferredTextureReaper::new());
        reaper.set_live_reclaim_watermarks(0, 0);

        // 1. Re-entrancy during `drain_live`.
        let alloc_live = Arc::new(ReentrantAllocator {
            host: Arc::clone(&host_dyn),
            reaper: Arc::clone(&reaper),
            nested_tex: Mutex::new(Some(tex_b)),
            reentered_empty_oom: AtomicBool::new(true),
            reentered_live_reclaimed: AtomicU64::new(0),
            frees: Mutex::new(Vec::new()),
        });
        reaper.retire_or_drain_on_resource_drop(
            &*host_dyn,
            RetiredTexture {
                id: tex_a,
                estimated_bytes: 16,
                companion_textures: [None, None],
                staging_buffer: None,
                xbox_texture_backing: None,
                guest_allocation: Some(GuestAllocation::new(
                    Arc::clone(&alloc_live) as Arc<dyn GuestResourceAllocator>,
                    0x1000,
                    0,
                    false,
                )),
                tickets: Vec::new(),
                retire_epoch: 0,
            },
        );
        assert_eq!(reaper.drain_live(&*host_dyn), 1);
        assert_eq!(*alloc_live.frees.lock().unwrap(), vec![0x1000]);
        assert!(!alloc_live.reentered_empty_oom.load(Ordering::SeqCst));
        assert_eq!(
            alloc_live.reentered_live_reclaimed.load(Ordering::SeqCst),
            1
        );
        assert!(host.texture_desc(tex_a).is_err());
        assert!(host.texture_desc(tex_b).is_err());

        // 2. Re-entrancy during `drain_live_for_oom`.
        let alloc_oom = Arc::new(ReentrantAllocator {
            host: Arc::clone(&host_dyn),
            reaper: Arc::clone(&reaper),
            nested_tex: Mutex::new(Some(tex_d)),
            reentered_empty_oom: AtomicBool::new(true),
            reentered_live_reclaimed: AtomicU64::new(0),
            frees: Mutex::new(Vec::new()),
        });
        reaper.retire_or_drain_on_resource_drop(
            &*host_dyn,
            RetiredTexture {
                id: tex_c,
                estimated_bytes: 16,
                companion_textures: [None, None],
                staging_buffer: None,
                xbox_texture_backing: None,
                guest_allocation: Some(GuestAllocation::new(
                    Arc::clone(&alloc_oom) as Arc<dyn GuestResourceAllocator>,
                    0x2000,
                    0,
                    false,
                )),
                tickets: Vec::new(),
                retire_epoch: 0,
            },
        );
        assert!(reaper.drain_live_for_oom(&*host_dyn));
        assert_eq!(*alloc_oom.frees.lock().unwrap(), vec![0x2000]);
        assert!(!alloc_oom.reentered_empty_oom.load(Ordering::SeqCst));
        assert_eq!(alloc_oom.reentered_live_reclaimed.load(Ordering::SeqCst), 1);
        assert!(host.texture_desc(tex_c).is_err());
        assert!(host.texture_desc(tex_d).is_err());
    }

    #[test]
    fn try_ledger_counts_returns_none_when_reaper_inner_is_held() {
        let reaper = DeferredTextureReaper::new_detached();
        assert_eq!(reaper.try_ledger_counts(), Some((0, 0, 0)));
        let _held = reaper.inner.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(reaper.try_ledger_counts(), None);
    }

    #[test]
    fn find_and_register_or_get_child_view_dedups_distinguishes_keys_and_clears_on_retire() {
        use gantry_host_api::resource::{TextureAspect, TextureViewDimension};

        let host = Arc::new(MockHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let tex_desc = TextureDesc::texture_2d(
            8,
            8,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                unordered_access: true,
                ..TextureUsage::NONE
            },
        )
        .with_mips(3)
        .with_layers(2);
        let tex = host.create_texture(&tex_desc).unwrap();
        let companion = host.create_texture(&tex_desc).unwrap();

        let base_desc = TextureViewDesc {
            texture: tex,
            dimension: TextureViewDimension::D2,
            format: Format::R8G8B8A8Unorm,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        };
        let key_srv = TextureViewCacheKey::from_desc(&base_desc, false);
        let key_uav = TextureViewCacheKey::from_desc(&base_desc, true);
        let key_mip1 = TextureViewCacheKey::from_desc(
            &TextureViewDesc {
                base_mip: 1,
                ..base_desc
            },
            false,
        );
        let key_mip_count2 = TextureViewCacheKey::from_desc(
            &TextureViewDesc {
                mip_count: 2,
                ..base_desc
            },
            false,
        );
        let key_layer1 = TextureViewCacheKey::from_desc(
            &TextureViewDesc {
                base_layer: 1,
                ..base_desc
            },
            false,
        );
        let key_layer_array = TextureViewCacheKey::from_desc(
            &TextureViewDesc {
                dimension: TextureViewDimension::D2Array,
                layer_count: 2,
                ..base_desc
            },
            false,
        );
        let key_fmt = TextureViewCacheKey::from_desc(
            &TextureViewDesc {
                format: Format::B8G8R8A8Unorm,
                ..base_desc
            },
            false,
        );
        let key_aspect = TextureViewCacheKey::from_desc(
            &TextureViewDesc {
                aspect: TextureAspect::Depth,
                ..base_desc
            },
            false,
        );

        let v1 = host.create_texture_view(&base_desc).unwrap();
        let v_dup = host.create_texture_view(&base_desc).unwrap();
        let v_uav = host.create_texture_view(&base_desc).unwrap();
        let v_mip1 = host.create_texture_view(&base_desc).unwrap();
        let v_companion = host
            .create_texture_view(&TextureViewDesc {
                texture: companion,
                ..base_desc
            })
            .unwrap();

        let reaper = DeferredTextureReaper::new();
        reaper.set_live_reclaim_watermarks(0, 0);
        assert_eq!(reaper.find_child_view(tex, &key_srv), None);
        assert_eq!(
            reaper.register_or_get_child_view(tex, key_srv, v1),
            ChildViewRegistration::Inserted(v1)
        );
        assert_eq!(reaper.find_child_view(tex, &key_srv), Some(v1));
        assert_eq!(
            reaper.register_or_get_child_view(tex, key_srv, v_dup),
            ChildViewRegistration::Existing(v1)
        );
        assert_eq!(reaper.child_view_count(), 1);

        // Distinct key fields must never alias `key_srv`.
        for other_key in [
            key_uav,
            key_mip1,
            key_mip_count2,
            key_layer1,
            key_layer_array,
            key_fmt,
            key_aspect,
        ] {
            assert_eq!(reaper.find_child_view(tex, &other_key), None);
        }
        assert_eq!(
            reaper.register_or_get_child_view(tex, key_uav, v_uav),
            ChildViewRegistration::Inserted(v_uav)
        );
        assert_eq!(
            reaper.register_or_get_child_view(tex, key_mip1, v_mip1),
            ChildViewRegistration::Inserted(v_mip1)
        );
        assert_eq!(
            reaper.register_or_get_child_view(companion, key_srv, v_companion),
            ChildViewRegistration::Inserted(v_companion)
        );
        assert_eq!(reaper.child_view_count(), 4);

        // Retire `tex` (keeping it queued while open): lookup must immediately return None and
        // late registration must track in `views` only (never repopulate `by_key`).
        reaper.retire_or_drain_on_resource_drop(
            &*host_dyn,
            RetiredTexture {
                id: tex,
                estimated_bytes: 64,
                companion_textures: [Some(companion), None],
                staging_buffer: None,
                xbox_texture_backing: None,
                guest_allocation: None,
                tickets: Vec::new(),
                retire_epoch: 0,
            },
        );
        assert_eq!(reaper.find_child_view(tex, &key_srv), None);
        let v_late = host.create_texture_view(&base_desc).unwrap();
        assert_eq!(
            reaper.register_or_get_child_view(tex, key_srv, v_late),
            ChildViewRegistration::Inserted(v_late)
        );
        assert_eq!(reaper.find_child_view(tex, &key_srv), None);
        assert_eq!(reaper.child_view_count(), 5);

        // Draining removes primary + companion entries and keys completely.
        assert_eq!(reaper.drain_live(&*host_dyn), 1);
        assert_eq!(reaper.child_view_count(), 0);
        assert_eq!(reaper.find_child_view(tex, &key_srv), None);
        assert_eq!(reaper.find_child_view(companion, &key_srv), None);

        // Detached reaper never caches or reports tracked views.
        let detached = DeferredTextureReaper::new_detached();
        assert_eq!(detached.find_child_view(tex, &key_srv), None);
        assert_eq!(
            detached.register_or_get_child_view(tex, key_srv, v1),
            ChildViewRegistration::Untracked(v1)
        );
        assert_eq!(detached.child_view_count(), 0);
    }

    #[test]
    fn empty_texture_reaper_short_circuits_reap_completed_lock_free() {
        let host = MockHost::new();
        let timeline = Arc::new(DeviceTimeline::new());
        let reaper = DeferredTextureReaper::with_descriptors_and_timeline(Weak::new(), timeline);
        assert_eq!(reaper.pending_count(), 0);
        let _drain = reaper.drain_lock.lock().unwrap();
        let _inner = reaper.inner.lock().unwrap();
        assert_eq!(reaper.reap_completed(&host), 0);
    }
}
