//! Persistent bucket storage, O(1) intrusive-list transitions, and race-free wake-up inbox for
//! [`super::UploadTracker`].

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use gantry_host_api::HostGpu;
use gantry_host_api::resource::MemoryClass;

use super::upload::{
    DeferredXboxEntry, GUEST_VA_SYNC_COLD_MIN_BYTES, GUEST_VA_SYNC_COLD_STREAK_THRESHOLD,
    LINEAR_COLD_STREAK_THRESHOLD,
};
use super::xbox_texture::XboxTextureGuestBacking;
use super::{ResourceHandle, ResourceInner};
use crate::types::is_linear_texture_layout;

const NONE_SLOT: u32 = u32::MAX;
const BUCKET_COUNT: usize = 7;

/// Persistent bucket classification for tracked upload resources and inline Xbox textures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum Bucket {
    /// Actively scanned every submission: mapped shadow Upload buffers and hot `GuestVaSync`
    /// buffers.
    HotBuffers = 0,
    /// Bounded round-robin cold scan (`MAX_COLD_GUEST_VA_SYNC_SCANS_PER_SUBMIT`): unmapped large
    /// `GuestVaSync` buffers past [`GUEST_VA_SYNC_COLD_STREAK_THRESHOLD`].
    ColdBuffers = 1,
    /// Actively scanned every submission: mapped placed textures, hot unmapped linear textures,
    /// and hot unmapped `ever_mapped` non-writable textures.
    HotTextures = 2,
    /// Bounded round-robin cold scan (`MAX_COLD_LINEAR_SCANS_PER_SUBMIT`): unmapped non-writable
    /// linear or `ever_mapped` textures past their `cold_streak_threshold()`.
    ColdTextures = 3,
    /// Unmapped static tiled non-writable textures with pending unpopulated subresources and
    /// `clean_submit_streak < LINEAR_COLD_STREAK_THRESHOLD`.
    PendingHot = 4,
    /// Unmapped static tiled non-writable textures with pending unpopulated subresources and
    /// `clean_submit_streak >= LINEAR_COLD_STREAK_THRESHOLD`.
    PendingCold = 5,
    /// Not visited on submission until woken by an external event (map, new pending content, or
    /// destroy): unmapped shadow Upload buffers, static non-pending tiled placed textures,
    /// unmapped GPU-writable placed textures, and unmapped never-mapped `UNKNOWN`-layout placed
    /// textures.
    Dormant = 6,
}

/// Per-submission walk counters recorded by [`super::UploadTracker::flush_all_mapped`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadWalkStats {
    /// External wake or remove events drained from the event inbox during this submission.
    pub events_drained: usize,
    /// Live entries visited in the hot buffer bucket.
    pub hot_buffers_visited: usize,
    /// Live entries visited in the cold `GuestVaSync` buffer bucket.
    pub cold_buffers_visited: usize,
    /// Live entries visited in the hot texture bucket.
    pub hot_textures_visited: usize,
    /// Live entries visited in the cold texture bucket.
    pub cold_textures_visited: usize,
    /// Live entries visited in the hot pending tiled texture bucket.
    pub pending_hot_visited: usize,
    /// Live entries visited in the cold pending tiled texture bucket.
    pub pending_cold_visited: usize,
    /// Dead or destroyed entries pruned during this submission (via events or inline while
    /// visiting).
    pub dead_pruned: usize,
}

impl UploadWalkStats {
    /// Total live entries visited across all non-dormant buckets during this submission.
    #[must_use]
    pub const fn total_visited(&self) -> usize {
        self.hot_buffers_visited
            + self.cold_buffers_visited
            + self.hot_textures_visited
            + self.cold_textures_visited
            + self.pending_hot_visited
            + self.pending_cold_visited
    }

    pub(super) fn accumulate(&mut self, other: Self) {
        self.events_drained = self.events_drained.saturating_add(other.events_drained);
        self.hot_buffers_visited = self
            .hot_buffers_visited
            .saturating_add(other.hot_buffers_visited);
        self.cold_buffers_visited = self
            .cold_buffers_visited
            .saturating_add(other.cold_buffers_visited);
        self.hot_textures_visited = self
            .hot_textures_visited
            .saturating_add(other.hot_textures_visited);
        self.cold_textures_visited = self
            .cold_textures_visited
            .saturating_add(other.cold_textures_visited);
        self.pending_hot_visited = self
            .pending_hot_visited
            .saturating_add(other.pending_hot_visited);
        self.pending_cold_visited = self
            .pending_cold_visited
            .saturating_add(other.pending_cold_visited);
        self.dead_pruned = self.dead_pruned.saturating_add(other.dead_pruned);
    }
}

/// Snapshot of live entry counts across [`super::UploadTracker`]'s persistent buckets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadBucketCounts {
    /// Hot buffers (mapped shadow Upload buffers and hot `GuestVaSync` buffers).
    pub hot_buffers: usize,
    /// Cold large `GuestVaSync` buffers.
    pub cold_buffers: usize,
    /// Hot textures (mapped, linear, or `ever_mapped` below cold streak threshold).
    pub hot_textures: usize,
    /// Cold unmapped linear or `ever_mapped` textures.
    pub cold_textures: usize,
    /// Hot pending unpopulated static tiled textures.
    pub pending_hot: usize,
    /// Cold pending unpopulated static tiled textures.
    pub pending_cold: usize,
    /// Dormant placed resources (unmapped shadow buffers, static non-pending tiled textures,
    /// unmapped GPU-writable textures, and unmapped never-mapped `UNKNOWN`-layout textures).
    pub dormant: usize,
}

impl UploadBucketCounts {
    /// Total live tracked entries across all buckets.
    #[must_use]
    pub const fn total(&self) -> usize {
        self.hot_buffers
            + self.cold_buffers
            + self.hot_textures
            + self.cold_textures
            + self.pending_hot
            + self.pending_cold
            + self.dormant
    }
}

/// Generation-checked slot identifier inside [`UploadBuckets`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotHandle {
    pub(super) index: u32,
    pub(super) generation: u32,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum SlotEvent {
    Reclassify(SlotHandle),
    Remove(SlotHandle),
}

/// Lock-free fast-path + leaf-mutex event inbox for bucket transitions triggered outside
/// [`super::UploadTracker::flush_all_mapped`].
///
/// Lock order is strictly `UploadTracker::buckets` -> `TrackerWakeState::events` (leaf).
/// Collecting the waiting textures also takes a backing's `upload_state` under `buckets`, so
/// whoever holds an `upload_state` must release it before notifying the tracker.
#[derive(Default)]
pub(crate) struct TrackerWakeState {
    dirty: AtomicBool,
    events: Mutex<Vec<SlotEvent>>,
}

impl TrackerWakeState {
    #[inline]
    pub(super) fn is_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    /// Drain all queued events while clearing `dirty` under the `events` lock.
    ///
    /// Callers MUST hold `UploadTracker::buckets` across `take_events` and applying the drained
    /// events so concurrent submissions cannot steal events from one another.
    pub(super) fn take_events(&self) -> Vec<SlotEvent> {
        let mut guard = self.events.lock().unwrap_or_else(|p| p.into_inner());
        self.dirty.store(false, Ordering::Release);
        std::mem::take(&mut *guard)
    }
}

/// Shared handle linking a [`ResourceInner`] or [`XboxTextureGuestBacking`] to its persistent
/// slot in [`UploadBuckets`].
pub(crate) struct TrackerBinding {
    wake: Arc<TrackerWakeState>,
    slot: SlotHandle,
    reclassify_queued: AtomicBool,
    remove_queued: AtomicBool,
}

impl TrackerBinding {
    pub(super) fn new(wake: Arc<TrackerWakeState>, slot: SlotHandle) -> Self {
        Self {
            wake,
            slot,
            reclassify_queued: AtomicBool::new(false),
            remove_queued: AtomicBool::new(false),
        }
    }

    #[inline]
    pub(super) fn slot(&self) -> SlotHandle {
        self.slot
    }

    #[inline]
    pub(super) fn belongs_to(&self, wake: &Arc<TrackerWakeState>) -> bool {
        Arc::ptr_eq(&self.wake, wake)
    }

    /// Queue a bucket re-evaluation for this slot.
    ///
    /// Callers MUST publish the mutated authoritative state BEFORE calling this. Locking
    /// `wake.events` before updating `reclassify_queued` ensures no concurrent waker can observe
    /// `reclassify_queued == true` and return to its caller before the event and
    /// `wake.dirty == true` are visible to the next submission.
    pub(crate) fn notify_reclassify(&self) {
        if self.remove_queued.load(Ordering::Acquire) {
            return;
        }
        let mut events = self.wake.events.lock().unwrap_or_else(|p| p.into_inner());
        if !self.reclassify_queued.swap(true, Ordering::SeqCst) {
            events.push(SlotEvent::Reclassify(self.slot));
            self.wake.dirty.store(true, Ordering::Release);
        }
    }

    /// Clear `reclassify_queued` strictly BEFORE reading authoritative state during event drain
    /// so any concurrent state write either precedes this `SeqCst` store (and is seen by the
    /// subsequent read) or follows it (and enqueues a fresh `Reclassify` event).
    #[inline]
    pub(super) fn clear_reclassify_queued(&self) {
        self.reclassify_queued.store(false, Ordering::SeqCst);
    }

    /// Queue an O(1) removal for this slot (at most once).
    pub(crate) fn notify_remove(&self) {
        if !self.remove_queued.swap(true, Ordering::AcqRel) {
            let mut events = self.wake.events.lock().unwrap_or_else(|p| p.into_inner());
            events.push(SlotEvent::Remove(self.slot));
            self.wake.dirty.store(true, Ordering::Release);
        }
    }

    /// Mark this slot already removed directly (e.g. via `unregister_inline_xbox_texture`).
    #[inline]
    pub(super) fn mark_removed(&self) {
        self.remove_queued.store(true, Ordering::Release);
    }
}

/// Strong references upgraded while holding `UploadTracker::buckets` that MUST be dropped only
/// after the buckets mutex is released so `ResourceInner::drop` / `HostGpu::drop` never execute
/// under the tracker lock.
#[allow(dead_code)]
pub(super) enum DeferredDrop {
    Resource(Arc<ResourceInner>),
    Backing(Arc<XboxTextureGuestBacking>),
    Host(Arc<dyn HostGpu>),
}

#[derive(Clone, Copy, Debug)]
struct BucketList {
    head: u32,
    tail: u32,
    len: usize,
}

impl Default for BucketList {
    fn default() -> Self {
        Self {
            head: NONE_SLOT,
            tail: NONE_SLOT,
            len: 0,
        }
    }
}

enum EntryPayload {
    Placed(Weak<ResourceInner>),
    /// Inline Xbox UMA texture backing. Uses `UploadTracker::host` by default; an entry is stored
    /// in `UploadBuckets::inline_host_overrides` only when the tracker has no bound host or the
    /// caller registered the backing against a different `HostGpu`.
    Inline(Weak<XboxTextureGuestBacking>),
}

struct LiveSlot {
    payload: EntryPayload,
    bucket: Bucket,
    prev: u32,
    next: u32,
}

struct Slot {
    generation: u32,
    state: Option<LiveSlot>,
}

/// Compute the authoritative persistent bucket for a placed [`ResourceInner`].
///
/// Returns `None` when the resource should not be tracked at all (non-Upload buffers, coherent
/// imported Upload buffers, textures without guest backing, or destroyed textures).
pub(super) fn classify_placed(res: &ResourceInner) -> Option<Bucket> {
    match res.handle {
        ResourceHandle::Buffer(_) => {
            if res.memory_class != MemoryClass::Upload || res.is_imported() {
                return None;
            }
            if let Some(sync) = res.guest_va_sync.as_ref() {
                if res.imported_map_count.load(Ordering::Acquire) == 0
                    && sync.size >= GUEST_VA_SYNC_COLD_MIN_BYTES
                    && sync.clean_submit_streak() >= GUEST_VA_SYNC_COLD_STREAK_THRESHOLD
                {
                    Some(Bucket::ColdBuffers)
                } else {
                    Some(Bucket::HotBuffers)
                }
            } else if res.shadow_map_count.load(Ordering::Acquire) > 0 {
                Some(Bucket::HotBuffers)
            } else {
                Some(Bucket::Dormant)
            }
        }
        ResourceHandle::Texture { .. } => {
            let backing = res.xbox_texture_backing.as_ref()?;
            if backing.is_destroyed() {
                return None;
            }
            if backing.map_count.load(Ordering::Acquire) > 0 {
                return Some(Bucket::HotTextures);
            }
            if !res.is_non_writable_xbox_texture() {
                return Some(Bucket::Dormant);
            }
            let ever_mapped = backing.ever_mapped.load(Ordering::Acquire);
            if backing.layout.is_tiled() && !ever_mapped {
                if !backing.has_pending_unpopulated() {
                    return Some(Bucket::Dormant);
                }
                return if backing.clean_submit_streak() >= LINEAR_COLD_STREAK_THRESHOLD {
                    Some(Bucket::PendingCold)
                } else {
                    Some(Bucket::PendingHot)
                };
            }
            if !ever_mapped && !is_linear_texture_layout(res.desc.layout) {
                return Some(Bucket::Dormant);
            }
            if backing.clean_submit_streak() >= backing.cold_streak_threshold() {
                Some(Bucket::ColdTextures)
            } else {
                Some(Bucket::HotTextures)
            }
        }
    }
}

/// Compute the authoritative persistent bucket for an inline [`XboxTextureGuestBacking`].
///
/// Returns `None` when the backing is destroyed or is a static unmapped tiled texture whose
/// pending subresources have all been populated (inline textures cannot be `Map()`ped).
pub(super) fn classify_inline(backing: &XboxTextureGuestBacking) -> Option<Bucket> {
    if backing.is_destroyed() {
        return None;
    }
    let mapped = backing.map_count.load(Ordering::Acquire) > 0;
    let ever_mapped = backing.ever_mapped.load(Ordering::Acquire);
    if backing.layout.is_tiled() && !ever_mapped && !mapped {
        if !backing.has_pending_unpopulated() {
            return None;
        }
        return if backing.clean_submit_streak() >= LINEAR_COLD_STREAK_THRESHOLD {
            Some(Bucket::PendingCold)
        } else {
            Some(Bucket::PendingHot)
        };
    }
    if !mapped && backing.clean_submit_streak() >= backing.cold_streak_threshold() {
        Some(Bucket::ColdTextures)
    } else {
        Some(Bucket::HotTextures)
    }
}

/// Slot-indexed intrusive-list container holding [`super::UploadTracker`]'s persistent buckets.
#[derive(Default)]
pub(super) struct UploadBuckets {
    slots: Vec<Slot>,
    free_slots: Vec<u32>,
    lists: [BucketList; BUCKET_COUNT],
    /// Per-slot `Weak<dyn HostGpu>` overrides for inline textures whose host is absent from or
    /// differs from `UploadTracker::host` (empty in steady-state device operation).
    inline_host_overrides: HashMap<u32, Weak<dyn HostGpu>>,
    #[cfg(test)]
    placed_count: usize,
    #[cfg(test)]
    inline_count: usize,
    last_walk_stats: UploadWalkStats,
    total_walk_stats: UploadWalkStats,
}

impl UploadBuckets {
    pub(super) fn counts(&self) -> UploadBucketCounts {
        UploadBucketCounts {
            hot_buffers: self.lists[Bucket::HotBuffers as usize].len,
            cold_buffers: self.lists[Bucket::ColdBuffers as usize].len,
            hot_textures: self.lists[Bucket::HotTextures as usize].len,
            cold_textures: self.lists[Bucket::ColdTextures as usize].len,
            pending_hot: self.lists[Bucket::PendingHot as usize].len,
            pending_cold: self.lists[Bucket::PendingCold as usize].len,
            dormant: self.lists[Bucket::Dormant as usize].len,
        }
    }

    #[cfg(test)]
    pub(super) fn placed_count(&self) -> usize {
        self.placed_count
    }

    #[cfg(test)]
    pub(super) fn placed_active_count(&self) -> usize {
        self.placed_count
            .saturating_sub(self.lists[Bucket::Dormant as usize].len)
    }

    #[cfg(test)]
    pub(super) fn dormant_count(&self) -> usize {
        self.lists[Bucket::Dormant as usize].len
    }

    #[cfg(test)]
    pub(super) fn inline_count(&self) -> usize {
        self.inline_count
    }

    #[cfg(test)]
    pub(super) fn inline_host_override_count(&self) -> usize {
        self.inline_host_overrides.len()
    }

    pub(super) fn last_walk_stats(&self) -> UploadWalkStats {
        self.last_walk_stats
    }

    pub(super) fn total_walk_stats(&self) -> UploadWalkStats {
        self.total_walk_stats
    }

    pub(super) fn record_walk_stats(&mut self, stats: UploadWalkStats) {
        self.last_walk_stats = stats;
        self.total_walk_stats.accumulate(stats);
    }

    fn alloc_slot(&mut self, payload: EntryPayload, bucket: Bucket) -> SlotHandle {
        #[cfg(test)]
        let is_placed = matches!(payload, EntryPayload::Placed(_));
        let (idx, generation) = if let Some(idx) = self.free_slots.pop() {
            let slot = &mut self.slots[idx as usize];
            debug_assert!(slot.state.is_none());
            slot.state = Some(LiveSlot {
                payload,
                bucket,
                prev: NONE_SLOT,
                next: NONE_SLOT,
            });
            (idx, slot.generation)
        } else {
            let idx = u32::try_from(self.slots.len())
                .expect("UploadBuckets slot count exceeded u32::MAX - 1");
            assert!(
                idx < NONE_SLOT,
                "UploadBuckets slot count exceeded u32::MAX - 1"
            );
            let generation = 1u32;
            self.slots.push(Slot {
                generation,
                state: Some(LiveSlot {
                    payload,
                    bucket,
                    prev: NONE_SLOT,
                    next: NONE_SLOT,
                }),
            });
            (idx, generation)
        };
        #[cfg(test)]
        if is_placed {
            self.placed_count += 1;
        } else {
            self.inline_count += 1;
        }
        self.link_back(bucket, idx);
        SlotHandle {
            index: idx,
            generation,
        }
    }

    pub(super) fn insert_placed(&mut self, res: &Arc<ResourceInner>, bucket: Bucket) -> SlotHandle {
        self.alloc_slot(EntryPayload::Placed(Arc::downgrade(res)), bucket)
    }

    pub(super) fn insert_inline(
        &mut self,
        backing: &Arc<XboxTextureGuestBacking>,
        host_override: Option<Weak<dyn HostGpu>>,
        bucket: Bucket,
    ) -> SlotHandle {
        let handle = self.alloc_slot(EntryPayload::Inline(Arc::downgrade(backing)), bucket);
        if let Some(weak_host) = host_override {
            self.inline_host_overrides.insert(handle.index, weak_host);
        }
        handle
    }

    fn link_back(&mut self, bucket: Bucket, idx: u32) {
        let old_tail = self.lists[bucket as usize].tail;
        {
            let live = self.slots[idx as usize]
                .state
                .as_mut()
                .expect("link_back requires live slot");
            live.bucket = bucket;
            live.prev = old_tail;
            live.next = NONE_SLOT;
        }
        if old_tail != NONE_SLOT {
            self.slots[old_tail as usize]
                .state
                .as_mut()
                .expect("tail slot must be live")
                .next = idx;
        } else {
            self.lists[bucket as usize].head = idx;
        }
        self.lists[bucket as usize].tail = idx;
        self.lists[bucket as usize].len += 1;
    }

    fn unlink(&mut self, idx: u32) {
        let (bucket, prev, next) = {
            let live = self.slots[idx as usize]
                .state
                .as_mut()
                .expect("unlink requires live slot");
            let out = (live.bucket, live.prev, live.next);
            live.prev = NONE_SLOT;
            live.next = NONE_SLOT;
            out
        };
        if prev != NONE_SLOT {
            self.slots[prev as usize]
                .state
                .as_mut()
                .expect("prev slot must be live")
                .next = next;
        } else {
            self.lists[bucket as usize].head = next;
        }
        if next != NONE_SLOT {
            self.slots[next as usize]
                .state
                .as_mut()
                .expect("next slot must be live")
                .prev = prev;
        } else {
            self.lists[bucket as usize].tail = prev;
        }
        self.lists[bucket as usize].len -= 1;
    }

    fn rotate_head_to_tail(&mut self, bucket: Bucket) {
        let list = self.lists[bucket as usize];
        if list.len <= 1 || list.head == NONE_SLOT {
            return;
        }
        let idx = list.head;
        self.unlink(idx);
        self.link_back(bucket, idx);
    }

    fn move_slot(&mut self, idx: u32, target: Bucket) {
        let Some(live) = self.slots.get(idx as usize).and_then(|s| s.state.as_ref()) else {
            return;
        };
        if live.bucket == target {
            return;
        }
        self.unlink(idx);
        self.link_back(target, idx);
    }

    pub(super) fn remove_slot_by_index(&mut self, idx: u32) -> bool {
        if self
            .slots
            .get(idx as usize)
            .and_then(|s| s.state.as_ref())
            .is_none()
        {
            return false;
        }
        self.unlink(idx);
        let slot = &mut self.slots[idx as usize];
        let removed = slot.state.take().expect("checked live above");
        slot.generation = slot.generation.wrapping_add(1);
        match removed.payload {
            EntryPayload::Placed(_) => {
                #[cfg(test)]
                {
                    self.placed_count = self.placed_count.saturating_sub(1);
                }
            }
            EntryPayload::Inline(_) => {
                #[cfg(test)]
                {
                    self.inline_count = self.inline_count.saturating_sub(1);
                }
                if !self.inline_host_overrides.is_empty() {
                    self.inline_host_overrides.remove(&idx);
                }
            }
        }
        self.free_slots.push(idx);
        true
    }

    pub(super) fn remove_slot(&mut self, handle: SlotHandle) -> bool {
        let matches = self
            .slots
            .get(handle.index as usize)
            .is_some_and(|s| s.generation == handle.generation && s.state.is_some());
        if !matches {
            return false;
        }
        self.remove_slot_by_index(handle.index)
    }

    /// Re-evaluate one slot from live authoritative state and move or remove it as needed.
    pub(super) fn reclassify_slot(
        &mut self,
        handle: SlotHandle,
        tracker_host: Option<&Arc<dyn HostGpu>>,
        clear_queued: bool,
        deferred_drops: &mut Vec<DeferredDrop>,
        dead_pruned: &mut usize,
    ) {
        let idx = handle.index;
        let Some(slot) = self.slots.get(idx as usize) else {
            return;
        };
        if slot.generation != handle.generation {
            return;
        }
        let Some(live) = slot.state.as_ref() else {
            return;
        };
        let current_bucket = live.bucket;
        match &live.payload {
            EntryPayload::Placed(weak_res) => {
                let Some(res) = weak_res.upgrade() else {
                    self.remove_slot_by_index(idx);
                    *dead_pruned += 1;
                    return;
                };
                if clear_queued && let Some(binding) = res.tracker_binding() {
                    binding.clear_reclassify_queued();
                }
                let next_bucket = classify_placed(&res);
                deferred_drops.push(DeferredDrop::Resource(res));
                match next_bucket {
                    Some(target) if target != current_bucket => self.move_slot(idx, target),
                    Some(_) => {}
                    None => {
                        self.remove_slot_by_index(idx);
                        *dead_pruned += 1;
                    }
                }
            }
            EntryPayload::Inline(weak_backing) => {
                let host_alive = if !self.inline_host_overrides.is_empty()
                    && let Some(weak_host) = self.inline_host_overrides.get(&idx)
                {
                    weak_host.strong_count() > 0
                } else {
                    tracker_host.is_some()
                };
                if !host_alive {
                    self.remove_slot_by_index(idx);
                    *dead_pruned += 1;
                    return;
                }
                let Some(backing) = weak_backing.upgrade() else {
                    self.remove_slot_by_index(idx);
                    *dead_pruned += 1;
                    return;
                };
                if clear_queued && let Some(binding) = backing.tracker_binding() {
                    binding.clear_reclassify_queued();
                }
                let destroyed = backing.is_destroyed();
                let next_bucket = classify_inline(&backing);
                deferred_drops.push(DeferredDrop::Backing(backing));
                match next_bucket {
                    Some(target) if target != current_bucket => self.move_slot(idx, target),
                    Some(_) => {}
                    None => {
                        self.remove_slot_by_index(idx);
                        if destroyed {
                            *dead_pruned += 1;
                        }
                    }
                }
            }
        }
    }

    /// Re-evaluate a scanned buffer whose `Arc<ResourceInner>` is already held by the caller.
    pub(super) fn reclassify_scanned_buffer(
        &mut self,
        handle: SlotHandle,
        res: &ResourceInner,
        dead_pruned: &mut usize,
    ) {
        let idx = handle.index;
        let Some(slot) = self.slots.get(idx as usize) else {
            return;
        };
        if slot.generation != handle.generation {
            return;
        }
        let Some(live) = slot.state.as_ref() else {
            return;
        };
        let current_bucket = live.bucket;
        match classify_placed(res) {
            Some(target) if target != current_bucket => self.move_slot(idx, target),
            Some(_) => {}
            None => {
                self.remove_slot_by_index(idx);
                *dead_pruned += 1;
            }
        }
    }

    /// Drain all pending external wake/remove events from `wake` and apply them in O(events).
    ///
    /// Returns `(events_drained, dead_pruned)`.
    pub(super) fn drain_events(
        &mut self,
        wake: &TrackerWakeState,
        tracker_host: Option<&Arc<dyn HostGpu>>,
        deferred_drops: &mut Vec<DeferredDrop>,
    ) -> (usize, usize) {
        if !wake.is_dirty() {
            return (0, 0);
        }
        let events = wake.take_events();
        let count = events.len();
        let mut dead_pruned = 0usize;
        for event in events {
            match event {
                SlotEvent::Reclassify(handle) => {
                    self.reclassify_slot(
                        handle,
                        tracker_host,
                        true,
                        deferred_drops,
                        &mut dead_pruned,
                    );
                }
                SlotEvent::Remove(handle) => {
                    if self.remove_slot(handle) {
                        dead_pruned += 1;
                    }
                }
            }
        }
        (count, dead_pruned)
    }

    /// Remove a single inline backing immediately. Uses the backing's O(1) slot binding when it
    /// belongs to `wake`, falling back to a scan only if the backing's binding belongs to a
    /// different tracker.
    pub(super) fn inline_host_for(
        &self,
        backing: &Arc<XboxTextureGuestBacking>,
    ) -> Option<Arc<dyn HostGpu>> {
        let binding = backing.tracker_binding()?;
        let slot = self.slots.get(binding.slot().index as usize)?;
        if slot.generation != binding.slot().generation || slot.state.is_none() {
            return None;
        }
        self.inline_host_overrides
            .get(&binding.slot().index)
            .and_then(Weak::upgrade)
    }

    pub(super) fn unregister_inline(
        &mut self,
        wake: &Arc<TrackerWakeState>,
        backing: &Arc<XboxTextureGuestBacking>,
        deferred_drops: &mut Vec<DeferredDrop>,
    ) -> usize {
        if let Some(binding) = backing.tracker_binding() {
            if binding.belongs_to(wake) {
                binding.mark_removed();
                return usize::from(self.remove_slot(binding.slot()));
            }
        } else {
            // Never registered in any tracker.
            return 0;
        }
        // Fallback only when a single backing was registered in multiple trackers.
        let target = Arc::as_ptr(backing);
        self.remove_inline_by_ptrs(&HashSet::from([target]), deferred_drops)
    }

    /// Remove many inline backings immediately in O(backings) for the common single-tracker case.
    pub(super) fn unregister_inline_batch(
        &mut self,
        wake: &Arc<TrackerWakeState>,
        backings: &[&Arc<XboxTextureGuestBacking>],
        deferred_drops: &mut Vec<DeferredDrop>,
    ) {
        let mut fallback_targets: HashSet<*const XboxTextureGuestBacking> = HashSet::new();
        for backing in backings {
            if let Some(binding) = backing.tracker_binding() {
                if binding.belongs_to(wake) {
                    binding.mark_removed();
                    let _ = self.remove_slot(binding.slot());
                } else {
                    fallback_targets.insert(Arc::as_ptr(backing));
                }
            }
        }
        if !fallback_targets.is_empty() {
            let _ = self.remove_inline_by_ptrs(&fallback_targets, deferred_drops);
        }
    }

    fn remove_inline_by_ptrs(
        &mut self,
        targets: &HashSet<*const XboxTextureGuestBacking>,
        deferred_drops: &mut Vec<DeferredDrop>,
    ) -> usize {
        let mut removed = 0usize;
        for bucket in [
            Bucket::HotTextures,
            Bucket::ColdTextures,
            Bucket::PendingHot,
            Bucket::PendingCold,
        ] {
            let mut cur = self.lists[bucket as usize].head;
            while cur != NONE_SLOT {
                let next = self.slots[cur as usize]
                    .state
                    .as_ref()
                    .map_or(NONE_SLOT, |s| s.next);
                let remove_this = match self.slots[cur as usize].state.as_ref().map(|s| &s.payload)
                {
                    Some(EntryPayload::Inline(weak_b)) => match weak_b.upgrade() {
                        Some(alive) => {
                            let hit = targets.contains(&Arc::as_ptr(&alive));
                            deferred_drops.push(DeferredDrop::Backing(alive));
                            hit
                        }
                        None => true,
                    },
                    _ => false,
                };
                if remove_this && self.remove_slot_by_index(cur) {
                    removed += 1;
                }
                cur = next;
            }
        }
        removed
    }

    fn try_upgrade_buffer_slot(&self, idx: u32) -> Option<(SlotHandle, Arc<ResourceInner>)> {
        let slot = self.slots.get(idx as usize)?;
        let live = slot.state.as_ref()?;
        let EntryPayload::Placed(weak_res) = &live.payload else {
            return None;
        };
        let res = weak_res.upgrade()?;
        Some((
            SlotHandle {
                index: idx,
                generation: slot.generation,
            },
            res,
        ))
    }

    fn try_upgrade_texture_slot(
        &self,
        idx: u32,
        tracker_host: Option<&Arc<dyn HostGpu>>,
        deferred_drops: &mut Vec<DeferredDrop>,
    ) -> Option<(SlotHandle, DeferredXboxEntry)> {
        let slot = self.slots.get(idx as usize)?;
        let live = slot.state.as_ref()?;
        let handle = SlotHandle {
            index: idx,
            generation: slot.generation,
        };
        match &live.payload {
            EntryPayload::Placed(weak_res) => {
                let res = weak_res.upgrade()?;
                if res
                    .xbox_texture_backing
                    .as_ref()
                    .is_none_or(|b| b.is_destroyed())
                {
                    deferred_drops.push(DeferredDrop::Resource(res));
                    return None;
                }
                Some((handle, DeferredXboxEntry::Placed(res)))
            }
            EntryPayload::Inline(weak_backing) => {
                let host = if !self.inline_host_overrides.is_empty()
                    && let Some(weak_host) = self.inline_host_overrides.get(&idx)
                {
                    weak_host.upgrade()?
                } else {
                    Arc::clone(tracker_host?)
                };
                let Some(backing) = weak_backing.upgrade() else {
                    deferred_drops.push(DeferredDrop::Host(host));
                    return None;
                };
                if backing.is_destroyed() {
                    deferred_drops.push(DeferredDrop::Backing(backing));
                    deferred_drops.push(DeferredDrop::Host(host));
                    return None;
                }
                Some((handle, DeferredXboxEntry::Inline(backing, host)))
            }
        }
    }

    /// Collect all live buffers from `bucket` in FIFO order, pruning dead entries in O(1).
    pub(super) fn collect_all_buffers(
        &mut self,
        bucket: Bucket,
        out: &mut Vec<(SlotHandle, Arc<ResourceInner>)>,
        dead_pruned: &mut usize,
    ) -> usize {
        let mut visited = 0usize;
        let mut cur = self.lists[bucket as usize].head;
        while cur != NONE_SLOT {
            let next = self.slots[cur as usize]
                .state
                .as_ref()
                .map_or(NONE_SLOT, |s| s.next);
            if let Some(pair) = self.try_upgrade_buffer_slot(cur) {
                out.push(pair);
                visited += 1;
            } else {
                self.remove_slot_by_index(cur);
                *dead_pruned += 1;
            }
            cur = next;
        }
        visited
    }

    /// Collect up to `budget` live buffers from the head of `bucket` (rotating each admitted entry
    /// to the tail), pruning dead entries without consuming budget.
    pub(super) fn collect_cold_buffers(
        &mut self,
        bucket: Bucket,
        budget: usize,
        out: &mut Vec<(SlotHandle, Arc<ResourceInner>)>,
        dead_pruned: &mut usize,
    ) -> usize {
        let mut admitted = 0usize;
        let max_inspect = self.lists[bucket as usize].len;
        let mut inspected = 0usize;
        while admitted < budget && inspected < max_inspect {
            let idx = self.lists[bucket as usize].head;
            if idx == NONE_SLOT {
                break;
            }
            inspected += 1;
            if let Some(pair) = self.try_upgrade_buffer_slot(idx) {
                self.rotate_head_to_tail(bucket);
                out.push(pair);
                admitted += 1;
            } else {
                self.remove_slot_by_index(idx);
                *dead_pruned += 1;
            }
        }
        admitted
    }

    /// Collect all live textures from `bucket` in FIFO order, pruning dead/destroyed entries.
    pub(super) fn collect_all_textures(
        &mut self,
        bucket: Bucket,
        tracker_host: Option<&Arc<dyn HostGpu>>,
        out_entries: &mut Vec<DeferredXboxEntry>,
        out_handles: &mut Vec<SlotHandle>,
        deferred_drops: &mut Vec<DeferredDrop>,
        dead_pruned: &mut usize,
    ) -> usize {
        let mut visited = 0usize;
        let mut cur = self.lists[bucket as usize].head;
        while cur != NONE_SLOT {
            let next = self.slots[cur as usize]
                .state
                .as_ref()
                .map_or(NONE_SLOT, |s| s.next);
            if let Some((handle, entry)) =
                self.try_upgrade_texture_slot(cur, tracker_host, deferred_drops)
            {
                out_handles.push(handle);
                out_entries.push(entry);
                visited += 1;
            } else {
                self.remove_slot_by_index(cur);
                *dead_pruned += 1;
            }
            cur = next;
        }
        visited
    }

    /// Collect up to `budget` live cold textures from the head of `bucket` (rotating admitted
    /// entries to the tail), pruning dead/destroyed entries without consuming budget.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn collect_cold_textures(
        &mut self,
        bucket: Bucket,
        budget: usize,
        tracker_host: Option<&Arc<dyn HostGpu>>,
        out_entries: &mut Vec<DeferredXboxEntry>,
        out_handles: &mut Vec<SlotHandle>,
        deferred_drops: &mut Vec<DeferredDrop>,
        dead_pruned: &mut usize,
    ) -> usize {
        let mut admitted = 0usize;
        let max_inspect = self.lists[bucket as usize].len;
        let mut inspected = 0usize;
        while admitted < budget && inspected < max_inspect {
            let idx = self.lists[bucket as usize].head;
            if idx == NONE_SLOT {
                break;
            }
            inspected += 1;
            if let Some((handle, entry)) =
                self.try_upgrade_texture_slot(idx, tracker_host, deferred_drops)
            {
                self.rotate_head_to_tail(bucket);
                out_handles.push(handle);
                out_entries.push(entry);
                admitted += 1;
            } else {
                self.remove_slot_by_index(idx);
                *dead_pruned += 1;
            }
        }
        admitted
    }

    /// Collect pending tiled textures from the head of `bucket` subject to both `count_cap` and
    /// the shared per-submit `pending_budget` byte limit (admitting at most one oversized entry
    /// across `PendingHot` + `PendingCold` combined).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn collect_pending_textures(
        &mut self,
        bucket: Bucket,
        count_cap: usize,
        pending_budget: u64,
        remaining_budget: &mut u64,
        oversized_admitted: &mut bool,
        tracker_host: Option<&Arc<dyn HostGpu>>,
        out_entries: &mut Vec<DeferredXboxEntry>,
        out_handles: &mut Vec<SlotHandle>,
        deferred_drops: &mut Vec<DeferredDrop>,
        dead_pruned: &mut usize,
    ) -> usize {
        let mut admitted = 0usize;
        let max_inspect = self.lists[bucket as usize].len;
        let mut inspected = 0usize;
        while admitted < count_cap && inspected < max_inspect {
            let idx = self.lists[bucket as usize].head;
            if idx == NONE_SLOT {
                break;
            }
            inspected += 1;
            let Some((handle, entry)) =
                self.try_upgrade_texture_slot(idx, tracker_host, deferred_drops)
            else {
                self.remove_slot_by_index(idx);
                *dead_pruned += 1;
                continue;
            };
            // Nothing is sent to a texture no descriptor refers to. It passes its turn, and counts
            // as one so that a submission does not walk the whole list.
            let entry = match entry {
                DeferredXboxEntry::Inline(backing, host) if !backing.is_referred() => {
                    // It ages as after a clean compare, and so moves to the cold list.
                    if backing.record_clean_scan() == LINEAR_COLD_STREAK_THRESHOLD {
                        backing.notify_tracker_reclassify();
                    }
                    deferred_drops.push(DeferredDrop::Backing(backing));
                    deferred_drops.push(DeferredDrop::Host(host));
                    self.rotate_head_to_tail(bucket);
                    admitted += 1;
                    continue;
                }
                entry => entry,
            };
            let entry_bytes = entry.pending_scan_bytes();
            if entry_bytes > *remaining_budget {
                if *oversized_admitted || *remaining_budget < pending_budget {
                    // Defer dropping the upgraded `Arc`(s) until after `buckets` unlocks and leave
                    // this entry at the head for the next submission.
                    match entry {
                        DeferredXboxEntry::Placed(res) => {
                            deferred_drops.push(DeferredDrop::Resource(res));
                        }
                        DeferredXboxEntry::Inline(backing, host) => {
                            deferred_drops.push(DeferredDrop::Backing(backing));
                            deferred_drops.push(DeferredDrop::Host(host));
                        }
                    }
                    break;
                }
                *oversized_admitted = true;
            }
            *remaining_budget = remaining_budget.saturating_sub(entry_bytes);
            self.rotate_head_to_tail(bucket);
            out_handles.push(handle);
            out_entries.push(entry);
            admitted += 1;
        }
        admitted
    }
}
