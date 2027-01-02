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
//!
//! Long before it is old enough to go, a texture that two passes found without a slot, and no
//! token names, is told so: nothing more is sent to it (see `upload_watch`). A lookup, or a pass
//! that finds it referred to, takes that back.
//!
//! A pass reads all descriptor memory, which takes milliseconds, so it runs on its own thread.
//!
//! Destroying a texture can take a driver a tenth of a millisecond, and after a change of scene a
//! pass retires tens of thousands. So that thread also destroys them, a few at a time, and the
//! threads that submit leave it to it meanwhile.

use std::cmp::Reverse;
use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::sync::{Arc, MutexGuard, PoisonError, RwLockReadGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use gantry_host_api::device::MemoryBudgetUsage;
use gantry_host_api::{HostGpu, TextureViewId};

use super::super::super::InlineTextureKey;
use super::super::reclaim::{self, Pressure};
use super::{EvictedInlineVictim, InlineTextureCache};
use crate::heap::RecentSet;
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
/// Estimated bytes that end one pass. The largest textures go first; how many are destroyed at
/// once is bounded by the reap, not here.
const MAX_IDLE_BYTES_PER_PASS: u64 = 512 * 1024 * 1024;
/// Retired textures that the submissions after a pass may destroy.
const LEFT_TO_SUBMISSIONS: usize = 32;
/// Textures that the thread of a pass destroys before it lets other threads at the host.
const DRAIN_BATCH: usize = 64;
/// How long that thread waits for the GPU to be done with any texture. The submissions go on then.
const DRAIN_PATIENCE: Duration = Duration::from_millis(if cfg!(test) { 50 } else { 2000 });
/// A failed allocation reads descriptor memory on its own thread at most this often.
const FORCED_SCAN_INTERVAL: Duration = Duration::from_secs(1);

/// What idle eviction has done, and what of it had to be done again. An evicted texture is
/// remembered for 10 to 20 minutes, so one that comes back later is not counted as recreated.
#[derive(Default)]
pub(super) struct IdleTotals {
    evicted_keys: RecentSet<InlineTextureKey>,
    /// Reads of all descriptor memory, and what the last and the longest one took.
    scans: u64,
    /// The last read made for a failed allocation. Those of the timed passes do not count: they
    /// pass over what a failed allocation needs.
    last_forced_scan_at: Option<Instant>,
    last_scan: Duration,
    max_scan: Duration,
    pub(super) evicted: u64,
    pub(super) evicted_bytes: u64,
    pub(super) evicted_views: u64,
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
    bytes: u64,
    views: Vec<TextureViewId>,
}

/// The one pass that runs or waits on its own thread. Cleared when it ends, or never starts.
struct SpawnedPass(Arc<InlineTextureCache>);

impl Drop for SpawnedPass {
    fn drop(&mut self) {
        self.0.pressure().pass_spawned = false;
    }
}

/// The thread of a pass destroys what is retired. Cleared when it ends.
struct Draining<'a>(&'a InlineTextureCache);

impl Drop for Draining<'_> {
    fn drop(&mut self) {
        self.0.draining.store(false, Ordering::Release);
    }
}

struct PassOutcome {
    retired_textures: usize,
    reclaimable_views: bool,
}

/// Keep entries from `due` until both `max_bytes` and `max_views` are satisfied.
///
/// - When `max_bytes > 0`, selects the largest entries first (oldest `since` on ties) until
///   `taken_bytes >= max_bytes`, crediting their views toward `taken_views`.
/// - When `max_views > 0` and `taken_views < max_views`, continues selecting remaining entries with
///   at least one view, ordered by view count descending (oldest `since` on ties), until
///   `taken_views >= max_views`. Zero-view entries are skipped during view-only selection.
fn keep_for_limits(due: &mut Vec<Due>, max_bytes: u64, max_views: u64) {
    if max_bytes == 0 && max_views == 0 {
        due.clear();
        return;
    }
    if max_views == 0 {
        due.sort_unstable_by_key(|d| (Reverse(d.bytes), d.since));
        let mut taken_bytes = 0u64;
        due.retain(|d| {
            let take = taken_bytes < max_bytes;
            taken_bytes = taken_bytes.saturating_add(d.bytes);
            take
        });
        return;
    }
    let mut chosen = Vec::new();
    let mut rest = Vec::new();
    let mut taken_bytes = 0u64;
    let mut taken_views = 0u64;
    if max_bytes > 0 {
        due.sort_unstable_by_key(|d| (Reverse(d.bytes), d.since));
        for d in due.drain(..) {
            if taken_bytes < max_bytes {
                taken_bytes = taken_bytes.saturating_add(d.bytes);
                taken_views = taken_views.saturating_add(d.views.len() as u64);
                chosen.push(d);
            } else {
                rest.push(d);
            }
        }
    } else {
        rest = std::mem::take(due);
    }
    if taken_views < max_views {
        rest.retain(|d| !d.views.is_empty());
        rest.sort_unstable_by_key(|d| (Reverse(d.views.len()), d.since));
        for d in rest {
            if taken_views >= max_views {
                break;
            }
            taken_views = taken_views.saturating_add(d.views.len() as u64);
            chosen.push(d);
        }
    }
    *due = chosen;
}

impl InlineTextureCache {
    /// Keep the textures looked up from evictions by an idle pass until the guard is dropped.
    /// Hold it from the lookup until the new view is in a descriptor slot and registered.
    pub(crate) fn use_guard(&self) -> RwLockReadGuard<'_, ()> {
        self.use_gate.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn evict_ns(&self, at: Instant) -> u64 {
        at.saturating_duration_since(self.evict_epoch)
            .as_nanos()
            .min(u64::MAX as u128) as u64
    }

    fn update_next_evict_poll(&self, next_pass: Instant, pressure_at: Option<Instant>) {
        let earliest = match pressure_at {
            Some(at) => next_pass.min(at),
            None => next_pass,
        };
        self.next_evict_poll_ns
            .store(self.evict_ns(earliest), Ordering::Release);
    }

    /// Start an idle pass on its own thread if one is due. Must not be called while holding
    /// [`Self::use_guard`].
    pub(crate) fn evict_idle(
        self: &Arc<Self>,
        host: &Arc<dyn HostGpu>,
        upload_tracker: &Arc<UploadTracker>,
    ) -> Option<JoinHandle<()>> {
        let now = Instant::now();
        if self.evict_ns(now) < self.next_evict_poll_ns.load(Ordering::Acquire) {
            return None;
        }
        let mut next_pass = self.next_idle_pass.try_lock().ok()?;
        if now < *next_pass {
            let (asks, next_check) = {
                let mut pressure = self.pressure();
                let check = pressure.take_check(now);
                (check, pressure.next_check_at())
            };
            if !(asks && self.overshoot(&**host).any()) {
                self.update_next_evict_poll(*next_pass, next_check);
                return None;
            }
            let handle = self.start_pass(&mut next_pass, now, host, upload_tracker);
            self.update_next_evict_poll(*next_pass, next_check);
            return handle;
        }
        let handle = self.start_pass(&mut next_pass, now, host, upload_tracker);
        let pressure_next = self.pressure().next_check_at();
        self.update_next_evict_poll(*next_pass, pressure_next);
        handle
    }

    /// Start a pass if the budget asks for one now; nothing where the host reports none. For
    /// creations, which come without submissions while a title loads.
    pub(in crate::device::resources) fn evict_for_budget(
        self: &Arc<Self>,
        host: &Arc<dyn HostGpu>,
        upload_tracker: &Arc<UploadTracker>,
    ) {
        let Ok(mut next_pass) = self.next_idle_pass.try_lock() else {
            return;
        };
        let now = Instant::now();
        if self.budget_asks(&**host, now) {
            drop(self.start_pass(&mut next_pass, now, host, upload_tracker));
        }
    }

    pub(in crate::device::resources) fn pressure(&self) -> MutexGuard<'_, Pressure> {
        self.pressure.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether the budget asks for a pass at `now`; the host is asked at most so often.
    fn budget_asks(&self, host: &dyn HostGpu, now: Instant) -> bool {
        let check = self.pressure().take_check(now);
        check && self.overshoot(host).any()
    }

    fn overshoot(&self, host: &dyn HostGpu) -> reclaim::Overshoot {
        #[cfg(not(test))]
        let commit = reclaim::system_commit();
        // Tests do not depend on how full the machine is.
        #[cfg(test)]
        let commit = *self
            .test_commit
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        reclaim::overshoot(host, commit)
    }

    fn start_pass(
        self: &Arc<Self>,
        next_pass: &mut Instant,
        now: Instant,
        host: &Arc<dyn HostGpu>,
        upload_tracker: &Arc<UploadTracker>,
    ) -> Option<JoinHandle<()>> {
        // Do not read descriptor memory for a pass that could not retire anything.
        if self.use_gate.try_write().is_err() {
            *next_pass = now + BUSY_RETRY;
            return None;
        }
        // Another one would only queue behind it and run right after it.
        if std::mem::replace(&mut self.pressure().pass_spawned, true) {
            return None;
        }
        *next_pass = now + PASS_INTERVAL;
        let (pass, host, upload_tracker) = (
            SpawnedPass(Arc::clone(self)),
            Arc::clone(host),
            Arc::clone(upload_tracker),
        );
        std::thread::Builder::new()
            .name("nyxia-tex-evict".into())
            .spawn(move || {
                let pass = pass;
                pass.0.timed_pass(&*host, &upload_tracker);
                pass.0.drain_retired(&*host, LEFT_TO_SUBMISSIONS);
            })
            .inspect_err(|error| eprintln!("[nyxia-d3d12] Idle eviction thread: {error}"))
            .ok()
    }

    /// Destroy retired textures in batches of `DRAIN_BATCH`, at most half of the time, until the
    /// initial excess count (`initial - leave`) has been destroyed, no more than `leave` remain,
    /// or no progress is made for `DRAIN_PATIENCE`. A batch is not cut short, and any remaining
    /// retired textures are left for submissions or a later pass.
    pub(crate) fn drain_retired(&self, host: &dyn HostGpu, leave: usize) {
        let initial = self.retired_count();
        if initial <= leave {
            return;
        }
        let mut budget = initial - leave;
        self.draining.store(true, Ordering::Release);
        let _draining = Draining(self);
        let mut progress = Instant::now();
        while budget > 0 && self.retired_count() > leave && progress.elapsed() < DRAIN_PATIENCE {
            let started = Instant::now();
            let destroyed = self.reap_up_to(host, DRAIN_BATCH);
            if destroyed > 0 {
                budget = budget.saturating_sub(destroyed);
                progress = Instant::now();
            }
            std::thread::sleep(started.elapsed().max(Duration::from_millis(1)));
        }
    }

    /// Textures still to be destroyed; none once the device is going.
    fn retired_count(&self) -> usize {
        let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if inner.closed || inner.quiesce_failed {
            return 0;
        }
        inner.pending_retired.len()
    }

    pub(crate) fn timed_pass(&self, host: &dyn HostGpu, upload_tracker: &UploadTracker) {
        let _running = self
            .pass_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let started = Instant::now();
        let scans_before = self.inner_scans();
        let mut over = self.overshoot(host);
        if over.views > 0 {
            // Reap without the per-call cap under view pressure so completed retired views
            // immediately drop `live_image_views`.
            let _ = self.reap_up_to(host, usize::MAX);
            over = self.overshoot(host);
        } else if over.bytes > 0 {
            // What the GPU has let go of since the last pass no longer counts.
            let _ = self.reap_completed(host);
            over = self.overshoot(host);
        }
        let (leaving_bytes, leaving_views, evicted_bytes_before, evicted_views_before) =
            self.retired_and_evicted();
        let unified = over.bytes > 0 && host.device_info().unified_memory;
        let asked = self
            .pressure()
            .plan(over, leaving_bytes, leaving_views, unified, started);
        let (age, max_bytes, max_views) = asked.map_or_else(
            || {
                (
                    idle_age(host.memory_budget_usage()),
                    MAX_IDLE_BYTES_PER_PASS,
                    0,
                )
            },
            |asked| (asked.min_age, asked.max_bytes, asked.max_views),
        );
        // `None`: a view was being created; the next regular pass tries again.
        let Some(outcome) =
            self.evict_idle_pass_up_to(host, upload_tracker, started, age, max_bytes, max_views)
        else {
            return;
        };
        let count = outcome.retired_textures;
        if let Some(asked) = asked {
            let (_, _, evicted_bytes_after, evicted_views_after) = self.retired_and_evicted();
            let retired_bytes = evicted_bytes_after.saturating_sub(evicted_bytes_before);
            let retired_views = evicted_views_after.saturating_sub(evicted_views_before);
            self.pressure().note_retired(
                asked,
                retired_bytes,
                retired_views,
                outcome.reclaimable_views,
                started,
                PASS_INTERVAL,
            );
        }
        let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let totals = &inner.idle;
        // Also without evictions now and then, so that the log shows what a scan costs.
        if count == 0 && (totals.scans == scans_before || !totals.scans.is_power_of_two()) {
            return;
        }
        let (evicted, evicted_bytes) = (totals.evicted, totals.evicted_bytes);
        let (recreated, recreated_bytes) = (totals.recreated, totals.recreated_bytes);
        let (scans, scan, max_scan) = (totals.scans, totals.last_scan, totals.max_scan);
        drop(inner);
        let reused = self
            .descriptors
            .upgrade()
            .map_or(0, |d| d.idle_retired_token_reuses());
        eprintln!(
            "[nyxia-d3d12] Idle inline textures evicted: count={count} total={evicted} \
             total_bytes={evicted_bytes} recreated={recreated} \
             recreated_bytes={recreated_bytes} null_reuses={reused} age_s={} scans={scans} \
             scan_us={} scan_max_us={} pass_ms={}",
            age.as_secs(),
            scan.as_micros(),
            max_scan.as_micros(),
            started.elapsed().as_millis(),
        );
    }

    pub(crate) fn inner_scans(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .idle
            .scans
    }

    /// Whether any retired texture is still to be destroyed.
    pub(in crate::device::resources) fn has_retired(&self) -> bool {
        let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        !inner.pending_retired.is_empty()
    }

    /// Bytes and image views retired and not destroyed yet, and totals evicted by idle passes so
    /// far.
    fn retired_and_evicted(&self) -> (u64, u64, u64, u64) {
        let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let (retired_bytes, retired_views) = inner.pending_retired.iter().fold(
            (0u64, inner.pending_retired_views.len() as u64),
            |(bytes, views), p| {
                (
                    bytes.saturating_add(p.estimated_bytes),
                    views.saturating_add(p.view_ids.len() as u64),
                )
            },
        );
        (
            retired_bytes,
            retired_views,
            inner.idle.evicted_bytes,
            inner.idle.evicted_views,
        )
    }

    fn note_scan(&self, took: Duration) {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        inner.idle.scans += 1;
        inner.idle.last_scan = took;
        inner.idle.max_scan = inner.idle.max_scan.max(took);
    }

    /// What removals from the retired list can do to its order.
    #[cfg(test)]
    pub(crate) fn reverse_retired_order(&self) {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pending_retired
            .reverse();
    }

    #[cfg(test)]
    pub(crate) fn make_idle_pass_due(&self) {
        *self
            .next_idle_pass
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Instant::now();
        self.next_evict_poll_ns.store(0, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn has_pending_retired_hint(&self) -> bool {
        self.has_pending_retired.load(Ordering::Acquire)
    }

    /// Keep every pass from running until the guard is dropped.
    #[cfg(test)]
    pub(crate) fn hold_passes(&self) -> MutexGuard<'_, ()> {
        self.pass_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Free what can be freed at once, for an allocation that just failed: the textures already
    /// retired, and those an earlier pass found unreferenced, whatever their age. Must not be
    /// called while holding [`Self::use_guard`].
    pub(crate) fn evict_idle_now(&self, host: &dyn HostGpu, upload_tracker: &UploadTracker) {
        let _running = self
            .pass_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let scanned_lately = self
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .idle
            .last_forced_scan_at
            .is_some_and(|at| at.elapsed() < FORCED_SCAN_INTERVAL);
        if !scanned_lately {
            let scans = self.inner_scans();
            let _ = self.evict_idle_pass(host, upload_tracker, Instant::now(), Duration::ZERO);
            if self.inner_scans() > scans {
                let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
                inner.idle.last_forced_scan_at = Some(Instant::now());
            }
        }
        // Here the memory matters more than the time of the caller.
        let _ = self.reap_up_to(host, usize::MAX);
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
        self.evict_idle_pass_up_to(
            host,
            upload_tracker,
            now,
            min_age,
            MAX_IDLE_BYTES_PER_PASS,
            0,
        )
        .map(|outcome| outcome.retired_textures)
    }

    /// [`Self::evict_idle_pass`] that stops once it has satisfied both `max_bytes` and `max_views`.
    fn evict_idle_pass_up_to(
        &self,
        host: &dyn HostGpu,
        upload_tracker: &UploadTracker,
        now: Instant,
        min_age: Duration,
        max_bytes: u64,
        max_views: u64,
    ) -> Option<PassOutcome> {
        let Some(descriptors) = self.descriptors.upgrade() else {
            return Some(PassOutcome {
                retired_textures: 0,
                reclaimable_views: false,
            });
        };
        let in_slots = descriptors.texture_views_in_slots();
        let (mut due, quiet, reclaimable_views) = self.note_unbound(&in_slots, now, min_age);
        let want_bytes = max_bytes > 0;
        let has_candidate = due.iter().any(|d| want_bytes || !d.views.is_empty());
        // Nothing is asked for while what is already retired covers both overshoots.
        if (!has_candidate && !quiet) || (max_bytes == 0 && max_views == 0) {
            return Some(PassOutcome {
                retired_textures: 0,
                reclaimable_views,
            });
        }
        // Reads all descriptor memory, so it runs outside the gate; a raw copy made during it
        // can only come from a descriptor that was unbound for `min_age`.
        let scan_started = Instant::now();
        let parked = descriptors.texture_views_held_by_tokens();
        self.note_scan(scan_started.elapsed());
        self.note_referred(&parked, now);
        self.keep_referenced(&mut due, &parked);
        if due.is_empty() {
            return Some(PassOutcome {
                retired_textures: 0,
                reclaimable_views,
            });
        }
        keep_for_limits(&mut due, max_bytes, max_views);
        if due.is_empty() {
            return Some(PassOutcome {
                retired_textures: 0,
                reclaimable_views,
            });
        }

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
            return Some(PassOutcome {
                retired_textures: 0,
                reclaimable_views,
            });
        }
        let mut retire_ids = Vec::with_capacity(victims.len());
        let mut backings = Vec::with_capacity(victims.len());
        for victim in &victims {
            retire_ids.push(victim.retire_id);
            if let Some(backing) = victim.backing.as_ref() {
                backing.mark_destroyed();
                backings.push(backing);
            }
        }
        upload_tracker.unregister_inline_xbox_textures(&backings);
        // As for the LRU: `current_epoch()` BEFORE `snapshot_tickets()`.
        let retire_epoch = self.timeline.current_epoch();
        let tickets = self.timeline.snapshot_tickets();
        self.arm_retired(&retire_ids, retire_epoch, &tickets);
        let count = victims.len();
        if max_views > 0 {
            let _ = self.reap_up_to(host, usize::MAX);
        } else {
            let _ = self.reap_completed(host);
        }
        Some(PassOutcome {
            retired_textures: count,
            reclaimable_views,
        })
    }

    /// Start or continue the age of every unreferenced entry and list the ones old enough. Also
    /// reports whether any has been without a slot since an earlier pass and is not yet told so,
    /// and whether any unbound non-token-held entry currently holds cached image views.
    fn note_unbound(
        &self,
        in_slots: &HashSet<TextureViewId>,
        now: Instant,
        min_age: Duration,
    ) -> (Vec<Due>, bool, bool) {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if inner.closed || inner.quiesce_failed {
            return (Vec::new(), false, false);
        }
        let mut due = Vec::new();
        let mut quiet = false;
        let mut reclaimable_views = false;
        for (key, entry) in &mut inner.entries {
            if !entry.reloadable || entry.cached_views.iter().any(|v| in_slots.contains(v)) {
                entry.unbound_since = None;
                entry.token_held = false;
                if let Some(backing) = &entry.backing {
                    backing.found_referred();
                }
                continue;
            }
            quiet |= entry.unbound_since.is_some_and(|since| since < now)
                && !entry.token_held
                && entry.backing.as_ref().is_some_and(|b| b.is_referred());
            match entry.unbound_since {
                None => entry.unbound_since = Some(now),
                Some(since) if now.saturating_duration_since(since) >= min_age => due.push(Due {
                    key: *key,
                    since,
                    bytes: entry.estimated_bytes,
                    views: entry.cached_views.clone(),
                }),
                Some(_) => {}
            }
            reclaimable_views |= entry.unbound_since.is_some()
                && !entry.token_held
                && !entry.cached_views.is_empty();
        }
        (due, quiet, reclaimable_views)
    }

    /// After a read of all descriptor memory: what a token names is referred to, and what has
    /// been without a slot since before this pass, and has no token, is not.
    fn note_referred(&self, parked: &HashSet<TextureViewId>, now: Instant) {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        for entry in inner.entries.values_mut() {
            let Some(backing) = &entry.backing else {
                continue;
            };
            if entry.cached_views.iter().any(|view| parked.contains(view)) {
                // One in a slot needs no note: the next pass sees the slot, and a note would
                // outlast it.
                if entry.unbound_since.is_some() {
                    entry.token_held = true;
                }
                backing.found_referred();
            } else if entry.unbound_since.is_some_and(|since| since < now) {
                backing.set_referred(false);
            }
        }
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
        let now = Instant::now();
        for key in keys {
            let Some((victim, estimated_bytes)) = self.retire_entry(&mut inner, key) else {
                continue;
            };
            let view_count = inner
                .pending_retired
                .last()
                .filter(|p| p.retire_id == victim.retire_id)
                .map_or(0, |p| p.view_ids.len() as u64);
            inner.idle.evicted += 1;
            inner.idle.evicted_bytes = inner.idle.evicted_bytes.saturating_add(estimated_bytes);
            inner.idle.evicted_views = inner.idle.evicted_views.saturating_add(view_count);
            inner.idle.evicted_keys.insert(now, key);
            victims.push(victim);
        }
        victims
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::resource::Format;

    fn make_due(start: Instant, bytes: u64, age_s: u64, view_count: usize, tag: u64) -> Due {
        Due {
            key: InlineTextureKey {
                guest_va: tag,
                dimension: 0,
                width: 1,
                height: 1,
                depth_or_array: 1,
                mip_levels: 1,
                format: Format::R8Unorm,
                layout: 0,
                unordered_access: false,
            },
            since: start - Duration::from_secs(age_s),
            bytes,
            views: (0..view_count as u32)
                .map(|i| TextureViewId::new(tag as u32 * 16 + i + 1, 1))
                .collect(),
        }
    }

    #[test]
    fn a_pass_takes_the_largest_textures_until_its_byte_limit() {
        let start = Instant::now();
        let mut list = vec![
            make_due(start, 1, 900, 0, 1),
            make_due(start, 100, 1, 0, 2),
            make_due(start, 40, 1, 0, 3),
            make_due(start, 100, 5, 0, 4),
            make_due(start, 40, 9, 0, 5),
        ];
        keep_for_limits(&mut list, 220, 0);
        let taken: Vec<_> = list
            .iter()
            .map(|d| (d.bytes, (start - d.since).as_secs()))
            .collect();
        assert_eq!(taken, [(100, 5), (100, 1), (40, 9)]);
    }

    #[test]
    fn pure_view_pressure_picks_highest_view_count_oldest_first_and_skips_zero_view_entries() {
        let start = Instant::now();
        let mut list = vec![
            make_due(start, 10_000, 900, 0, 1), // huge bytes, 0 views -> skipped
            make_due(start, 64, 2, 1, 2),       // 1 view, newer
            make_due(start, 64, 1, 2, 3),       // 2 views
            make_due(start, 64, 5, 1, 4),       // 1 view, older
        ];
        keep_for_limits(&mut list, 0, 3);
        let taken: Vec<_> = list.iter().map(|d| d.key.guest_va).collect();
        assert_eq!(taken, [3, 4]);
    }

    #[test]
    fn combined_pressure_satisfies_both_byte_and_view_limits() {
        let start = Instant::now();
        let mut list = vec![
            make_due(start, 80, 10, 1, 1),  // byte pick 1 -> bytes=80, views=1
            make_due(start, 30, 10, 1, 2),  // byte pick 2 -> bytes=110 (>=100), views=2
            make_due(start, 10, 100, 0, 3), // 0 views -> skipped in view top-up
            make_due(start, 1, 5, 3, 4),    // view top-up -> views=5 (>=5)
            make_due(start, 1, 8, 2, 5),    // not needed
        ];
        keep_for_limits(&mut list, 100, 5);
        let taken: Vec<_> = list.iter().map(|d| d.key.guest_va).collect();
        assert_eq!(taken, [1, 2, 4]);
    }
}
