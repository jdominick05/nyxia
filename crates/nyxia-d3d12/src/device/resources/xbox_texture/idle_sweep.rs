//! Eviction of inline textures that no descriptor refers to (`#1158`).
//!
//! A pass evicts a texture only when its contents can be read from guest memory again, no
//! descriptor slot holds one of its views, no descriptor token in the CPU memory of a heap names
//! one, and it has been that way since an earlier pass without being looked up. The host objects
//! are destroyed by [`InlineTextureCache::reap_completed`] once the GPU is done with them; a later
//! request creates a new texture and uploads the current guest data.
//!
//! A token the guest keeps outside every descriptor heap is invisible to a pass. Using it after
//! the eviction yields a null descriptor, which `DescriptorRegistry` counts.

use std::collections::HashSet;
use std::sync::{PoisonError, RwLockReadGuard};
use std::time::{Duration, Instant};

use gantry_host_api::device::MemoryBudgetUsage;
use gantry_host_api::{HostGpu, TextureViewId};

use super::super::super::InlineTextureKey;
use super::{EvictedInlineVictim, InlineTextureCache};
use crate::resource::UploadTracker;

/// Time between two passes.
pub(super) const PASS_INTERVAL: Duration = Duration::from_secs(5);
/// Retry delay when a pass found a view being created.
const BUSY_RETRY: Duration = Duration::from_millis(250);
/// How long a texture stays unreferenced before it is evicted.
pub(crate) const IDLE_AGE: Duration = Duration::from_secs(60);
/// The same while video memory is above [`PRESSURE_PERCENT`] of its budget.
pub(crate) const IDLE_AGE_UNDER_PRESSURE: Duration = Duration::from_secs(10);
const PRESSURE_PERCENT: u64 = 80;
/// Bounds the destroy calls that one reap makes.
const MAX_IDLE_VICTIMS_PER_PASS: usize = 1024;

/// What idle eviction has done, and what of it had to be done again.
#[derive(Default)]
pub(super) struct IdleTotals {
    evicted_keys: HashSet<InlineTextureKey>,
    pub(super) evicted: u64,
    pub(super) evicted_bytes: u64,
    pub(super) recreated: u64,
    pub(super) recreated_bytes: u64,
}

impl IdleTotals {
    pub(super) fn note_created(&mut self, key: &InlineTextureKey, estimated_bytes: u64) {
        if self.evicted_keys.remove(key) {
            self.recreated += 1;
            self.recreated_bytes = self.recreated_bytes.saturating_add(estimated_bytes);
        }
    }
}

/// The age at which an unreferenced texture goes, given the video memory use.
pub(crate) fn idle_age(usage: Option<MemoryBudgetUsage>) -> Duration {
    match usage {
        Some(usage)
            if usage.device_local_usage > usage.device_local_budget / 100 * PRESSURE_PERCENT
                && usage.device_local_budget > 0 =>
        {
            IDLE_AGE_UNDER_PRESSURE
        }
        _ => IDLE_AGE,
    }
}

struct Due {
    key: InlineTextureKey,
    since: Instant,
    views: Vec<TextureViewId>,
}

impl InlineTextureCache {
    /// Keep the textures looked up from evictions by an idle pass until the guard is dropped.
    /// Hold it from the lookup until the new view is in a descriptor slot and registered.
    pub(crate) fn use_guard(&self) -> RwLockReadGuard<'_, ()> {
        self.use_gate.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// Run an idle pass if one is due. Must not be called while holding [`Self::use_guard`].
    pub(crate) fn evict_idle(&self, host: &dyn HostGpu, upload_tracker: &UploadTracker) {
        let Ok(mut next_pass) = self.next_idle_pass.try_lock() else {
            return;
        };
        let started = Instant::now();
        if started < *next_pass {
            return;
        }
        *next_pass = started + PASS_INTERVAL;
        let age = idle_age(host.memory_budget_usage());
        match self.evict_idle_pass(host, upload_tracker, started, age) {
            None => *next_pass = started + BUSY_RETRY,
            Some(0) => {}
            Some(count) => {
                let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
                let totals = &inner.idle;
                let (evicted, evicted_bytes) = (totals.evicted, totals.evicted_bytes);
                let (recreated, recreated_bytes) = (totals.recreated, totals.recreated_bytes);
                drop(inner);
                let reused = self
                    .descriptors
                    .upgrade()
                    .map_or(0, |d| d.idle_retired_token_reuses());
                eprintln!(
                    "[nyxia-d3d12] Idle inline textures evicted: count={count} total={evicted} \
                     total_bytes={evicted_bytes} recreated={recreated} \
                     recreated_bytes={recreated_bytes} null_reuses={reused} age_s={} pass_ms={}",
                    age.as_secs(),
                    started.elapsed().as_millis(),
                );
            }
        }
    }

    /// Free what can be freed at once, for an allocation that just failed: the textures already
    /// retired, and those an earlier pass found unreferenced, whatever their age. Must not be
    /// called while holding [`Self::use_guard`].
    pub(crate) fn evict_idle_now(&self, host: &dyn HostGpu, upload_tracker: &UploadTracker) {
        let _pass = self
            .next_idle_pass
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let _ = self.evict_idle_pass(host, upload_tracker, Instant::now(), Duration::ZERO);
        let _ = self.reap_completed(host);
    }

    /// One pass at time `now`. Returns the number of textures retired, or `None` if a view was
    /// being created and nothing was done.
    pub(crate) fn evict_idle_pass(
        &self,
        host: &dyn HostGpu,
        upload_tracker: &UploadTracker,
        now: Instant,
        min_age: Duration,
    ) -> Option<usize> {
        let Some(descriptors) = self.descriptors.upgrade() else {
            return Some(0);
        };
        let in_slots = descriptors.texture_views_in_slots();
        let mut due = self.note_unbound(&in_slots, now, min_age);
        if due.is_empty() {
            return Some(0);
        }
        // Reads all descriptor memory, so it runs outside the gate; a raw copy made during it
        // can only come from a descriptor that was unbound for `min_age`.
        let parked = descriptors.texture_views_held_by_tokens();
        self.keep_referenced(&mut due, &parked);
        due.sort_unstable_by_key(|d| d.since);
        due.truncate(MAX_IDLE_VICTIMS_PER_PASS);

        let gate = self.use_gate.try_write().ok()?;
        // No lookup or view registration runs now; drop what was used since the scan.
        self.refresh_due(&mut due);
        let views: Vec<Vec<TextureViewId>> = due.iter().map(|d| d.views.clone()).collect();
        let retired = descriptors.retire_unbound_texture_views(&views);
        let victims = self.retire_idle(
            due.iter()
                .zip(retired)
                .filter_map(|(d, retired)| retired.then_some(d.key)),
        );
        drop(gate);

        if victims.is_empty() {
            return Some(0);
        }
        let mut retire_ids = Vec::with_capacity(victims.len());
        for victim in &victims {
            retire_ids.push(victim.retire_id);
            if let Some(backing) = victim.backing.as_ref() {
                backing.mark_destroyed();
                upload_tracker.unregister_inline_xbox_texture(backing);
            }
        }
        // As for the LRU: `current_epoch()` BEFORE `snapshot_tickets()`.
        let retire_epoch = self.timeline.current_epoch();
        let tickets = self.timeline.snapshot_tickets();
        self.arm_retired(&retire_ids, retire_epoch, &tickets);
        let count = victims.len();
        let _ = self.reap_completed(host);
        Some(count)
    }

    /// Start or continue the age of every unreferenced entry and list the ones old enough.
    fn note_unbound(
        &self,
        in_slots: &HashSet<TextureViewId>,
        now: Instant,
        min_age: Duration,
    ) -> Vec<Due> {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if inner.closed || inner.quiesce_failed {
            return Vec::new();
        }
        let mut due = Vec::new();
        for (key, entry) in &mut inner.entries {
            if !entry.reloadable || entry.cached_views.iter().any(|v| in_slots.contains(v)) {
                entry.unbound_since = None;
                continue;
            }
            match entry.unbound_since {
                None => entry.unbound_since = Some(now),
                Some(since) if now.saturating_duration_since(since) >= min_age => due.push(Due {
                    key: *key,
                    since,
                    views: entry.cached_views.clone(),
                }),
                Some(_) => {}
            }
        }
        due
    }

    fn keep_referenced(&self, due: &mut Vec<Due>, referenced: &HashSet<TextureViewId>) {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        due.retain(|d| {
            let held = d.views.iter().any(|v| referenced.contains(v));
            if held && let Some(entry) = inner.entries.get_mut(&d.key) {
                entry.unbound_since = None;
            }
            !held
        });
    }

    fn refresh_due(&self, due: &mut Vec<Due>) {
        let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        due.retain_mut(|d| {
            let Some(entry) = inner.entries.get(&d.key) else {
                return false;
            };
            d.views.clone_from(&entry.cached_views);
            entry.unbound_since == Some(d.since)
        });
    }

    /// Move `keys` from the live cache to the pending-retired list, unarmed.
    fn retire_idle(
        &self,
        keys: impl Iterator<Item = InlineTextureKey>,
    ) -> Vec<EvictedInlineVictim> {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let mut victims = Vec::new();
        for key in keys {
            let Some((victim, estimated_bytes)) = self.retire_entry(&mut inner, key) else {
                continue;
            };
            inner.idle.evicted += 1;
            inner.idle.evicted_bytes = inner.idle.evicted_bytes.saturating_add(estimated_bytes);
            inner.idle.evicted_keys.insert(key);
            victims.push(victim);
        }
        victims
    }
}
