//! Device-owned timeline tracker and deferred reclamation queue for owned host buffers.
//!
//! Pinned `VkHost` does not timeline-retire buffers: `destroy_buffer` frees immediately. Rather
//! than stalling mid-frame with `HostGpu::wait_idle()` or destroying buffers still referenced by
//! open/in-flight command lists on drop, watermark drain, or `UpdatePageMappingsX` slab eviction,
//! [`DeviceTimeline`] records live queue timeline tickets and active recording epochs, and
//! [`DeferredBufferReaper`] reclaims handles, pins, range guards, and guest allocations
//! non-blockingly once all recorded epochs and tickets complete (using bounded `wait_fence` under
//! watermark/OOM pressure, reserving `wait_idle()` strictly for device teardown or detached
//! standalone resources).

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use gantry_host_api::{BufferId, HostGpu};

use super::{GuestAllocation, HostImportRangeGuard};
use crate::exports::GuestMemoryPin;
use crate::queue::ScratchBufferReaper;

/// Default retired-buffer byte watermark triggering bounded `wait_fence` live reclamation
/// (`256 MiB`).
pub const DEFAULT_LIVE_BUFFER_RECLAIM_BYTES_WATERMARK: u64 = 256 * 1024 * 1024;

/// Default retired-buffer count watermark triggering bounded `wait_fence` live reclamation.
pub const DEFAULT_LIVE_BUFFER_RECLAIM_COUNT_WATERMARK: usize = 512;

/// Default bounded timeout when waiting on a queue timeline fence during watermark/OOM pressure
/// or `UpdatePageMappingsX` slab eviction.
pub(crate) const DEFAULT_TIMELINE_RECLAIM_TIMEOUT: Duration = Duration::from_secs(5);

/// Snapshot of monotonic submission tickets across all active device queues at retirement time.
pub(crate) type TimelineTicketSnapshot = Vec<(Weak<ScratchBufferReaper>, u64)>;

#[derive(Default)]
struct RecordingEpochs {
    current: u64,
    active: BTreeMap<u64, usize>,
    in_flight: Vec<(u64, Weak<ScratchBufferReaper>, u64)>,
}

/// A non-blocking read of the device's queues, for the late-write diagnostic (`#1157`).
/// `None` means a value could not be read without waiting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct InflightSample {
    /// Submitted but incomplete timeline tickets, summed over all queues.
    pub(crate) tickets: Option<u64>,
    /// Completion-worker items with guest or mapped memory still to write, over all queues.
    pub(crate) cpu_pending: Option<u64>,
}

/// Tracks monotonic submission tickets and active recording/unsubmitted command-list epochs
/// across all live command queues belonging to one device.
#[derive(Default)]
pub struct DeviceTimeline {
    queues: Mutex<Vec<Weak<ScratchBufferReaper>>>,
    epochs: Mutex<RecordingEpochs>,
    any_queue_failed: AtomicBool,
}

impl fmt::Debug for DeviceTimeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let len = self.queues.lock().unwrap_or_else(|p| p.into_inner()).len();
        f.debug_struct("DeviceTimeline")
            .field("queue_count", &len)
            .field(
                "any_queue_failed",
                &self.any_queue_failed.load(Ordering::Acquire),
            )
            .finish()
    }
}

impl DeviceTimeline {
    /// Create an empty device-scoped timeline tracker.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a queue's [`ScratchBufferReaper`] weakly so future retirements snapshot its
    /// latest submission ticket.
    pub(crate) fn register_queue(&self, reaper: &Arc<ScratchBufferReaper>) {
        let mut queues = self.queues.lock().unwrap_or_else(|p| p.into_inner());
        queues.retain(|w| w.strong_count() > 0);
        let ptr = Arc::as_ptr(reaper);
        if !queues.iter().any(|w| {
            w.upgrade()
                .is_some_and(|existing| Arc::ptr_eq(&existing, reaper))
        }) {
            let _ = ptr;
            queues.push(Arc::downgrade(reaper));
        }
    }

    /// Read how far behind the queues are. Never waits on a lock or fence and changes no state.
    /// The queues are read one after another, so the sample is not atomic across them.
    pub(crate) fn inflight_sample(&self) -> InflightSample {
        if self.any_queue_failed() {
            return InflightSample::default();
        }
        let queues: Vec<Arc<ScratchBufferReaper>> = match self.queues.try_lock() {
            Ok(queues) => queues.iter().filter_map(Weak::upgrade).collect(),
            Err(std::sync::TryLockError::Poisoned(p)) => {
                p.into_inner().iter().filter_map(Weak::upgrade).collect()
            }
            Err(std::sync::TryLockError::WouldBlock) => return InflightSample::default(),
        };
        let mut tickets = Some(0u64);
        let mut cpu_pending = Some(0u64);
        for queue in &queues {
            // Tickets first: a worker item is queued after its ticket is submitted.
            tickets = tickets.zip(queue.inflight_tickets()).map(|(a, b)| a + b);
            cpu_pending = cpu_pending
                .zip(queue.pending_cpu_work())
                .map(|(a, b)| a + b);
        }
        InflightSample {
            tickets,
            cpu_pending,
        }
    }

    /// Record that a queue's timeline fence failed so dropped queues are never assumed complete.
    pub fn mark_queue_failed(&self) {
        self.any_queue_failed.store(true, Ordering::Release);
    }

    /// Return `true` if any queue on this device reported a timeline fence failure.
    #[inline]
    pub(crate) fn any_queue_failed(&self) -> bool {
        self.any_queue_failed.load(Ordering::Acquire)
    }

    /// Pin a new monotonic recording epoch for a command list starting host recording.
    ///
    /// The returned epoch must be released on `Reset`/`Drop` via [`Self::release_recording_epoch`]
    /// or transitioned to its submitted queue ticket via [`Self::transition_epoch_to_submitted`].
    pub(crate) fn pin_recording_epoch(&self) -> u64 {
        let mut epochs = self.epochs.lock().unwrap_or_else(|p| p.into_inner());
        epochs.current = epochs.current.saturating_add(1);
        let epoch = epochs.current;
        *epochs.active.entry(epoch).or_insert(0) += 1;
        epoch
    }

    /// Release an active recording epoch without submitting (e.g. `Reset` or `Drop`).
    pub(crate) fn release_recording_epoch(&self, epoch: u64) {
        let mut epochs = self.epochs.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(count) = epochs.active.get_mut(&epoch) {
            if *count <= 1 {
                epochs.active.remove(&epoch);
            } else {
                *count -= 1;
            }
        }
    }

    /// Atomically release an active recording `epoch` and associate it with `(reaper, ticket)` so
    /// any resource retired while the command list was open/unsubmitted remains protected until
    /// `ticket` completes on the GPU.
    ///
    /// Callers must call `reaper.record_submitted(ticket)` before this method.
    pub(crate) fn transition_epoch_to_submitted(
        &self,
        epoch: u64,
        reaper: &Arc<ScratchBufferReaper>,
        ticket: u64,
    ) {
        let to_prune: Vec<(u64, Weak<ScratchBufferReaper>, u64)> = {
            let mut epochs = self.epochs.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(count) = epochs.active.get_mut(&epoch) {
                if *count <= 1 {
                    epochs.active.remove(&epoch);
                } else {
                    *count -= 1;
                }
            }
            epochs
                .in_flight
                .retain(|(_, weak, _)| weak.strong_count() > 0);
            let snapshot = epochs.in_flight.clone();
            if ticket > 0 {
                epochs
                    .in_flight
                    .push((epoch, Arc::downgrade(reaper), ticket));
            }
            snapshot
        };
        if to_prune.is_empty() {
            return;
        }
        let mut completed: Vec<(u64, u64)> = Vec::new();
        for (e, weak, t) in to_prune {
            let Some(r) = weak.upgrade() else {
                continue;
            };
            if matches!(r.is_ticket_completed(t), Ok(true)) {
                completed.push((e, t));
            }
        }
        if !completed.is_empty() {
            let mut epochs = self.epochs.lock().unwrap_or_else(|p| p.into_inner());
            epochs.in_flight.retain(|(e, weak, t)| {
                weak.strong_count() > 0 && !completed.iter().any(|(ce, ct)| *ce == *e && *ct == *t)
            });
        }
    }

    /// Return the current monotonic recording epoch counter.
    ///
    /// When retiring a resource, callers must read `current_epoch()` **before**
    /// [`Self::snapshot_tickets`] so any command list that was active during retirement is either
    /// still in `active` or already recorded in `in_flight` with its queue ticket.
    pub(crate) fn current_epoch(&self) -> u64 {
        self.epochs
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .current
    }

    /// Return `true` if any open or closed-unsubmitted command list still holds an active pin
    /// at or before `retire_epoch`.
    pub(crate) fn is_epoch_active_pinned(&self, retire_epoch: u64) -> bool {
        if retire_epoch == 0 {
            return false;
        }
        let epochs = self.epochs.lock().unwrap_or_else(|p| p.into_inner());
        epochs
            .active
            .first_key_value()
            .is_some_and(|(&min_active, _)| min_active <= retire_epoch)
    }

    /// Non-blockingly check whether every command list active at or before `retire_epoch` has
    /// been reset/dropped or submitted with a completed GPU ticket.
    pub(crate) fn epoch_completed(&self, retire_epoch: u64) -> Result<bool, ()> {
        if self.any_queue_failed() {
            return Err(());
        }
        if retire_epoch == 0 {
            return Ok(true);
        }
        let to_check: Vec<(u64, Weak<ScratchBufferReaper>, u64)> = {
            let mut epochs = self.epochs.lock().unwrap_or_else(|p| p.into_inner());
            if epochs
                .active
                .first_key_value()
                .is_some_and(|(&min_active, _)| min_active <= retire_epoch)
            {
                return Ok(false);
            }
            epochs
                .in_flight
                .retain(|(_, weak, _)| weak.strong_count() > 0);
            epochs
                .in_flight
                .iter()
                .filter(|(epoch, _, _)| *epoch <= retire_epoch)
                .cloned()
                .collect()
        };
        let mut completed: Vec<(u64, u64)> = Vec::new();
        for (epoch, weak, ticket) in to_check {
            let Some(reaper) = weak.upgrade() else {
                if self.any_queue_failed() {
                    return Err(());
                }
                continue;
            };
            if !reaper.is_ticket_completed(ticket)? {
                return Ok(false);
            }
            completed.push((epoch, ticket));
        }
        if !completed.is_empty() {
            let mut epochs = self.epochs.lock().unwrap_or_else(|p| p.into_inner());
            epochs.in_flight.retain(|(e, weak, t)| {
                weak.strong_count() > 0 && !completed.iter().any(|(ce, ct)| *ce == *e && *ct == *t)
            });
        }
        Ok(true)
    }

    /// Wait with a bounded timeout for any already-submitted epochs at or before `retire_epoch`
    /// to complete.
    ///
    /// Callers must skip entries where [`Self::is_epoch_active_pinned`] is `true` before calling
    /// this method.
    pub(crate) fn wait_epoch_submitted_bounded(
        &self,
        retire_epoch: u64,
        timeout: Duration,
    ) -> Result<(), ()> {
        if self.any_queue_failed() {
            return Err(());
        }
        if retire_epoch == 0 {
            return Ok(());
        }
        let to_wait: Vec<(u64, Weak<ScratchBufferReaper>, u64)> = {
            let mut epochs = self.epochs.lock().unwrap_or_else(|p| p.into_inner());
            epochs
                .in_flight
                .retain(|(_, weak, _)| weak.strong_count() > 0);
            epochs
                .in_flight
                .iter()
                .filter(|(epoch, _, _)| *epoch <= retire_epoch)
                .cloned()
                .collect()
        };
        let deadline = Instant::now() + timeout;
        let mut completed: Vec<(u64, u64)> = Vec::new();
        for (epoch, weak, ticket) in to_wait {
            let Some(reaper) = weak.upgrade() else {
                if self.any_queue_failed() {
                    return Err(());
                }
                continue;
            };
            let remaining = deadline.saturating_duration_since(Instant::now());
            reaper.wait_for_ticket_bounded(ticket, remaining)?;
            completed.push((epoch, ticket));
        }
        if !completed.is_empty() {
            let mut epochs = self.epochs.lock().unwrap_or_else(|p| p.into_inner());
            epochs.in_flight.retain(|(e, weak, t)| {
                weak.strong_count() > 0 && !completed.iter().any(|(ce, ct)| *ce == *e && *ct == *t)
            });
        }
        Ok(())
    }

    /// Snapshot `(queue_reaper, last_submitted_ticket)` across all live queues with at least one
    /// submitted command list.
    pub(crate) fn snapshot_tickets(&self) -> TimelineTicketSnapshot {
        let mut queues = self.queues.lock().unwrap_or_else(|p| p.into_inner());
        let mut out = Vec::new();
        queues.retain(|weak| {
            let Some(reaper) = weak.upgrade() else {
                return false;
            };
            let ticket = reaper.last_submitted_ticket();
            if ticket > 0 {
                out.push((weak.clone(), ticket));
            }
            true
        });
        out
    }

    /// Non-blockingly check whether every ticket in `tickets` has completed.
    ///
    /// Returns `Ok(true)` if all completed, `Ok(false)` if at least one is still in flight, or
    /// `Err(())` if any queue timeline failed.
    pub(crate) fn tickets_completed(&self, tickets: &TimelineTicketSnapshot) -> Result<bool, ()> {
        if self.any_queue_failed() {
            return Err(());
        }
        for (weak, ticket) in tickets {
            if *ticket == 0 {
                continue;
            }
            let Some(reaper) = weak.upgrade() else {
                // Queue already drained cleanly in `CommandQueueState::drop` (if it had failed,
                // `any_queue_failed` above would be `true`).
                if self.any_queue_failed() {
                    return Err(());
                }
                continue;
            };
            if !reaper.is_ticket_completed(*ticket)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Wait with a bounded timeout for every ticket in `tickets` to complete using `wait_fence`
    /// (never calling `host.wait_idle()`).
    pub(crate) fn wait_tickets_bounded(
        &self,
        tickets: &TimelineTicketSnapshot,
        timeout: Duration,
    ) -> Result<(), ()> {
        if self.any_queue_failed() {
            return Err(());
        }
        let deadline = Instant::now() + timeout;
        for (weak, ticket) in tickets {
            if *ticket == 0 {
                continue;
            }
            let Some(reaper) = weak.upgrade() else {
                if self.any_queue_failed() {
                    return Err(());
                }
                continue;
            };
            let remaining = deadline.saturating_duration_since(Instant::now());
            reaper.wait_for_ticket_bounded(*ticket, remaining)?;
        }
        Ok(())
    }
}

/// Owned host buffer handle plus optional lifetime pins/guards awaiting timeline completion.
pub(crate) struct RetiredBuffer {
    pub(crate) buf_id: BufferId,
    pub(crate) estimated_bytes: u64,
    pub(crate) pin: Option<Box<dyn GuestMemoryPin>>,
    pub(crate) range_guard: Option<HostImportRangeGuard>,
    pub(crate) guest_allocation: Option<GuestAllocation>,
    pub(crate) tickets: TimelineTicketSnapshot,
    pub(crate) retire_epoch: u64,
}

/// Destroy a single retired buffer and return any owned [`GuestAllocation`] safe to free outside
/// caller locks.
fn destroy_retired_buffer_host_resources(
    host: &dyn HostGpu,
    mut entry: RetiredBuffer,
) -> Option<GuestAllocation> {
    host.destroy_buffer(entry.buf_id);
    drop(entry.pin.take());
    drop(entry.range_guard.take());
    entry.guest_allocation.take()
}

pub(crate) fn destroy_retired_buffer(host: &dyn HostGpu, entry: RetiredBuffer) {
    if let Some(allocation) = destroy_retired_buffer_host_resources(host, entry) {
        allocation.free();
    }
}

/// Fail closed when completion of a retired buffer cannot be confirmed: leak pins, range guards,
/// and guest allocations rather than releasing potentially live GPU memory.
pub(crate) fn fail_closed_retired_buffer(mut entry: RetiredBuffer) {
    if let Some(pin) = entry.pin.take() {
        std::mem::forget(pin);
    }
    if let Some(range) = entry.range_guard.take() {
        std::mem::forget(range);
    }
    if let Some(allocation) = entry.guest_allocation.take() {
        std::mem::forget(allocation);
    }
}

struct DeferredBufferReaperInner {
    retired: Vec<RetiredBuffer>,
    retired_bytes: u64,
    max_retired_bytes: u64,
    max_retired_count: usize,
    closed: bool,
    detached: bool,
    quiesce_failed: bool,
}

impl DeferredBufferReaperInner {
    fn exceeds_live_watermark(&self) -> bool {
        !self.retired.is_empty()
            && ((self.max_retired_bytes > 0 && self.retired_bytes >= self.max_retired_bytes)
                || (self.max_retired_count > 0 && self.retired.len() >= self.max_retired_count))
    }
}

/// Device-owned timeline-deferred reclamation queue for owned host buffers (committed, placed,
/// shadow/`GuestVaSync` upload, and host-imported).
///
/// Replaces synchronous `destroy_buffer` / mid-frame `host.wait_idle()` calls on buffer `Drop`
/// with non-blocking timeline/epoch polling and bounded `wait_fence` pressure relief, reserving
/// `host.wait_idle()` strictly for device teardown or detached standalone resources.
pub struct DeferredBufferReaper {
    drain_lock: Mutex<()>,
    reclaim_epoch: AtomicU64,
    timeline: Option<Arc<DeviceTimeline>>,
    inner: Mutex<DeferredBufferReaperInner>,
}

impl fmt::Debug for DeferredBufferReaper {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        f.debug_struct("DeferredBufferReaper")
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

impl DeferredBufferReaper {
    /// Create a device-scoped deferred buffer reaper bound to `timeline`.
    #[must_use]
    pub fn with_timeline(timeline: Arc<DeviceTimeline>) -> Self {
        Self {
            drain_lock: Mutex::new(()),
            reclaim_epoch: AtomicU64::new(0),
            timeline: Some(timeline),
            inner: Mutex::new(DeferredBufferReaperInner {
                retired: Vec::new(),
                retired_bytes: 0,
                max_retired_bytes: DEFAULT_LIVE_BUFFER_RECLAIM_BYTES_WATERMARK,
                max_retired_count: DEFAULT_LIVE_BUFFER_RECLAIM_COUNT_WATERMARK,
                closed: false,
                detached: false,
                quiesce_failed: false,
            }),
        }
    }

    /// Create an already-closed detached reaper for standalone resources constructed without a
    /// parent `DeviceState`.
    ///
    /// Detached reapers have no [`DeviceTimeline`] and route every owned buffer drop (imported and
    /// non-imported alike) through `QuiesceAndDestroy` (`host.wait_idle()`), failing closed
    /// (skipping `destroy_buffer` and leaking pins, range guards, and guest allocations) if
    /// quiescence fails.
    #[must_use]
    pub(crate) fn new_detached() -> Self {
        Self {
            drain_lock: Mutex::new(()),
            reclaim_epoch: AtomicU64::new(0),
            timeline: None,
            inner: Mutex::new(DeferredBufferReaperInner {
                retired: Vec::new(),
                retired_bytes: 0,
                max_retired_bytes: 0,
                max_retired_count: 0,
                closed: true,
                detached: true,
                quiesce_failed: false,
            }),
        }
    }

    /// Number of retired buffers awaiting completion.
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retired
            .len()
    }

    /// Estimated total bytes of retired buffers awaiting completion.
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

    /// Non-blockingly destroy all retired buffers whose submission tickets have completed.
    ///
    /// Never calls `host.wait_idle()` or `host.wait_fence()`. Frees owned `GuestAllocation`s
    /// after releasing `drain_lock`.
    pub fn reap_completed(&self, host: &dyn HostGpu) -> usize {
        let (reclaimed, to_free) = {
            let Ok(_drain_guard) = self.drain_lock.try_lock() else {
                return 0;
            };
            let Some(ref timeline) = self.timeline else {
                return 0;
            };
            let mut ready = Vec::new();
            let mut failed_entries = Vec::new();
            {
                let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                if inner.quiesce_failed
                    || inner.closed
                    || inner.detached
                    || inner.retired.is_empty()
                {
                    return 0;
                }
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
                            ready.push(entry);
                        }
                        Ok(false) => {
                            i += 1;
                        }
                        Err(()) => {
                            inner.quiesce_failed = true;
                            inner.retired_bytes = 0;
                            failed_entries = std::mem::take(&mut inner.retired);
                            break;
                        }
                    }
                }
            }
            if !failed_entries.is_empty() {
                for entry in ready.into_iter().chain(failed_entries) {
                    fail_closed_retired_buffer(entry);
                }
                return 0;
            }
            let count = ready.len();
            let mut to_free = Vec::new();
            for entry in ready {
                if let Some(alloc) = destroy_retired_buffer_host_resources(host, entry) {
                    to_free.push(alloc);
                }
            }
            (count, to_free)
        };
        for alloc in to_free {
            alloc.free();
        }
        if reclaimed > 0 {
            // Bump `reclaim_epoch` strictly after freeing guest allocations so a concurrent OOM
            // retry waiter observing `epoch_after > epoch_before` always sees the released VAs.
            self.reclaim_epoch.fetch_add(1, Ordering::AcqRel);
        }
        reclaimed
    }

    /// Reclaim retired buffers under watermark or OOM pressure using bounded `wait_fence` on the
    /// oldest pending submission ticket (never calling `host.wait_idle()` when a device timeline
    /// is attached).
    pub fn drain_live(&self, host: &dyn HostGpu) -> usize {
        let (reclaimed, to_free) = {
            let _drain_guard = self.drain_lock.lock().unwrap_or_else(|p| p.into_inner());
            self.drain_live_locked(host)
        };
        for alloc in to_free {
            alloc.free();
        }
        if reclaimed > 0 {
            self.reclaim_epoch.fetch_add(1, Ordering::AcqRel);
        }
        reclaimed
    }

    /// Attempt to reclaim retired buffers and guest allocations during an OOM retry path.
    ///
    /// Returns `true` if this call (or a concurrent in-flight `drain_live` / `reap_completed`
    /// that finished while this caller waited on `drain_lock`) successfully reclaimed at least one
    /// retired buffer. Owned guest allocations reclaimed by this call are freed after dropping
    /// `drain_lock` and before bumping `reclaim_epoch` / returning so callers observing
    /// reclamation always see the released guest VAs without risking re-entrant deadlock on
    /// `drain_lock`.
    pub(crate) fn drain_live_for_oom(&self, host: &dyn HostGpu) -> bool {
        let epoch_before = self.reclaim_epoch.load(Ordering::Acquire);
        let (reclaimed, to_free, epoch_after) = {
            let _drain_guard = self.drain_lock.lock().unwrap_or_else(|p| p.into_inner());
            let (reclaimed, to_free) = self.drain_live_locked(host);
            let epoch_after = self.reclaim_epoch.load(Ordering::Acquire);
            (reclaimed, to_free, epoch_after)
        };
        for alloc in to_free {
            alloc.free();
        }
        if reclaimed > 0 {
            self.reclaim_epoch.fetch_add(1, Ordering::AcqRel);
        }
        reclaimed > 0 || epoch_after > epoch_before
    }

    fn drain_live_locked(&self, host: &dyn HostGpu) -> (usize, Vec<GuestAllocation>) {
        let entries = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.quiesce_failed || inner.closed || inner.detached || inner.retired.is_empty() {
                return (0, Vec::new());
            }
            if let Some(ref timeline) = self.timeline {
                let mut unpinned = Vec::new();
                let mut i = 0;
                while i < inner.retired.len() {
                    if timeline.is_epoch_active_pinned(inner.retired[i].retire_epoch) {
                        i += 1;
                    } else {
                        let entry = inner.retired.swap_remove(i);
                        inner.retired_bytes =
                            inner.retired_bytes.saturating_sub(entry.estimated_bytes);
                        unpinned.push(entry);
                    }
                }
                if unpinned.is_empty() {
                    return (0, Vec::new());
                }
                unpinned
            } else {
                inner.retired_bytes = 0;
                std::mem::take(&mut inner.retired)
            }
        };
        let ok = if let Some(ref timeline) = self.timeline {
            let mut all_ok = true;
            for entry in &entries {
                if timeline
                    .wait_tickets_bounded(&entry.tickets, DEFAULT_TIMELINE_RECLAIM_TIMEOUT)
                    .is_err()
                    || timeline
                        .wait_epoch_submitted_bounded(
                            entry.retire_epoch,
                            DEFAULT_TIMELINE_RECLAIM_TIMEOUT,
                        )
                        .is_err()
                {
                    all_ok = false;
                    break;
                }
            }
            all_ok
        } else {
            host.wait_idle().is_ok()
        };
        if !ok {
            self.mark_quiesce_failed();
            for entry in entries {
                fail_closed_retired_buffer(entry);
            }
            return (0, Vec::new());
        }
        let count = entries.len();
        let mut to_free = Vec::new();
        for entry in entries {
            if let Some(alloc) = destroy_retired_buffer_host_resources(host, entry) {
                to_free.push(alloc);
            }
        }
        (count, to_free)
    }

    /// Retire an owned host buffer on `ResourceInner::drop`.
    ///
    /// - Live device-owned reaper: snapshots the active recording epoch and queue timeline
    ///   tickets, queues the buffer, reaps any already-completed entries non-blockingly, and uses
    ///   bounded `wait_fence` only if the watermark is reached (zero `host.wait_idle()` calls).
    /// - Detached / post-teardown reaper: quiesces (`wait_tickets_bounded` when timeline-bound or
    ///   `host.wait_idle()` when detached) and destroys (or fails closed on quiesce failure).
    pub(crate) fn retire_or_drain_on_resource_drop(
        &self,
        host: &dyn HostGpu,
        mut entry: RetiredBuffer,
    ) {
        enum Action {
            Retired {
                try_reap: bool,
            },
            DrainLive,
            QuiesceAndDestroy(Vec<RetiredBuffer>),
            FailClosed {
                abandoned: Vec<RetiredBuffer>,
                entry: RetiredBuffer,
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
                Action::FailClosed {
                    abandoned: std::mem::take(&mut inner.retired),
                    entry,
                }
            } else if !inner.closed && !inner.detached {
                inner.retired_bytes = inner.retired_bytes.saturating_add(entry.estimated_bytes);
                inner.retired.push(entry);
                if inner.exceeds_live_watermark() {
                    Action::DrainLive
                } else {
                    Action::Retired { try_reap: true }
                }
            } else {
                let mut out = std::mem::take(&mut inner.retired);
                inner.retired_bytes = 0;
                out.push(entry);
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
                // Prefer non-blocking reap first before waiting on any remaining in-flight tickets.
                let _ = self.reap_completed(host);
                let still_over = self
                    .inner
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .exceeds_live_watermark();
                if still_over {
                    let _ = self.drain_live(host);
                }
            }
            Action::FailClosed { abandoned, entry } => {
                for item in abandoned {
                    fail_closed_retired_buffer(item);
                }
                fail_closed_retired_buffer(entry);
            }
            Action::QuiesceAndDestroy(entries) => {
                let ok = if let Some(ref timeline) = self.timeline {
                    entries.iter().all(|e| {
                        !timeline.is_epoch_active_pinned(e.retire_epoch)
                            && timeline
                                .wait_tickets_bounded(&e.tickets, DEFAULT_TIMELINE_RECLAIM_TIMEOUT)
                                .is_ok()
                            && timeline
                                .wait_epoch_submitted_bounded(
                                    e.retire_epoch,
                                    DEFAULT_TIMELINE_RECLAIM_TIMEOUT,
                                )
                                .is_ok()
                    })
                } else {
                    host.wait_idle().is_ok()
                };
                if ok {
                    for item in entries {
                        destroy_retired_buffer(host, item);
                    }
                } else {
                    self.mark_quiesce_failed();
                    for item in entries {
                        fail_closed_retired_buffer(item);
                    }
                }
            }
        }
    }

    /// Retire a standalone owned host buffer (no pin, range guard, or guest allocation) through
    /// the device timeline.
    ///
    /// Used by device-owned GPU infrastructure such as `GpuVaTableOwner` so superseded immutable
    /// GPU table buffers and transient upload staging buffers retire cleanly through the shared
    /// `#932` timeline mechanism without mutating or destroying in-flight buffers.
    pub fn retire_buffer(&self, host: &dyn HostGpu, buf_id: BufferId, estimated_bytes: u64) {
        self.retire_or_drain_on_resource_drop(
            host,
            RetiredBuffer {
                buf_id,
                estimated_bytes,
                pin: None,
                range_guard: None,
                guest_allocation: None,
                tickets: Vec::new(),
                retire_epoch: 0,
            },
        );
    }

    /// Take all pending retired buffers for device teardown and mark this reaper closed.
    pub(crate) fn take_for_device_drop(&self) -> Vec<RetiredBuffer> {
        let (abandoned, entries) = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            inner.closed = true;
            inner.retired_bytes = 0;
            if inner.quiesce_failed {
                (std::mem::take(&mut inner.retired), Vec::new())
            } else {
                (Vec::new(), std::mem::take(&mut inner.retired))
            }
        };
        for entry in abandoned {
            fail_closed_retired_buffer(entry);
        }
        entries
    }

    /// Record that quiescence failed so surviving buffers fail closed instead of freeing live
    /// GPU memory.
    pub(crate) fn mark_quiesce_failed(&self) {
        let abandoned = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            inner.quiesce_failed = true;
            inner.retired_bytes = 0;
            std::mem::take(&mut inner.retired)
        };
        for entry in abandoned {
            fail_closed_retired_buffer(entry);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use crate::cmdlist::BufferAddressRegistry;
    use crate::device::{TextureAddressRegistry, TextureVaEntry};
    use crate::exports::{
        DirtyPagePoll, GuestAllocationOutcome, GuestResourceAllocator, GuestVirtualAllocation,
        VirtualAllocationQueryCallback, WatchedBufferMemory,
    };
    use crate::heap::{
        CpuDescriptorSlot, DESCRIPTOR_HANDLE_INCREMENT, DescriptorRegistry, HeapCpuBacking,
        HeapEntry, OwnedHeapBacking,
    };
    use crate::resource::gfx10_swizzle::{
        DetileParams2d, DetileParams3d, detile_subresource_2d, detile_subresource_3d,
    };
    use crate::resource::{
        ActiveHostImportRegistry, DEFAULT_PENDING_TILED_BUDGET_BYTES, DeferredTextureReaper,
        GuestVaSync, LINEAR_COLD_STREAK_THRESHOLD, PARALLEL_TEXTURE_PREPARE_MAX_WORKERS,
        PARALLEL_TEXTURE_PREPARE_MIN_BYTES, PARALLEL_TEXTURE_PREPARE_MIN_COUNT, ResourceHandle,
        RetiredTexture, UploadTracker, XboxTextureGuestBacking, compute_xbox_texture_layout,
        new_resource_with_guest_va_sync, new_resource_with_xbox_texture_backing,
        parallel_texture_prepare_workers, parse_upload_pending_budget_bytes,
    };
    use crate::types::{
        D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
        D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_NONE,
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN,
        DXGI_SAMPLE_DESC,
    };
    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
        DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
        ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
    };
    use gantry_host_api::descriptor::{
        Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
    };
    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, Format, GpuAddress, MappedRange, MemoryClass,
        ResourceState as GpuResourceState, TextureDesc, TextureUsage, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use gantry_host_api::{
        CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
        GraphicsPipelineId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
    };
    use std::collections::HashMap;
    use std::sync::RwLock;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct RecordedTexCopy {
        texture: TextureId,
        mip: u32,
        layer: u32,
        row_pitch: u32,
        slice_pitch: u32,
        bytes: Vec<u8>,
    }

    struct CountingHost {
        inner: MockHost,
        submits: AtomicUsize,
        wait_idles: AtomicUsize,
        wait_fences: AtomicUsize,
        fail_next_submit: AtomicBool,
        fail_wait_idle: AtomicBool,
        destroyed_buffers: Mutex<Vec<BufferId>>,
        destroyed_textures: Mutex<Vec<TextureId>>,
        fence_overrides: Mutex<HashMap<FenceId, u64>>,
        hold_fence_at_override: AtomicBool,
        record_tex_copies: AtomicBool,
        recorded_tex_copies: Mutex<Vec<RecordedTexCopy>>,
    }

    impl CountingHost {
        fn new() -> Self {
            Self {
                inner: MockHost::new(),
                submits: AtomicUsize::new(0),
                wait_idles: AtomicUsize::new(0),
                wait_fences: AtomicUsize::new(0),
                fail_next_submit: AtomicBool::new(false),
                fail_wait_idle: AtomicBool::new(false),
                destroyed_buffers: Mutex::new(Vec::new()),
                destroyed_textures: Mutex::new(Vec::new()),
                fence_overrides: Mutex::new(HashMap::new()),
                hold_fence_at_override: AtomicBool::new(false),
                record_tex_copies: AtomicBool::new(false),
                recorded_tex_copies: Mutex::new(Vec::new()),
            }
        }

        fn take_recorded_tex_copies(&self) -> Vec<RecordedTexCopy> {
            std::mem::take(&mut *self.recorded_tex_copies.lock().unwrap())
        }

        fn advance_fence(&self, fence: FenceId, value: u64) {
            self.fence_overrides.lock().unwrap().insert(fence, value);
        }
    }

    impl HostGpu for CountingHost {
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
        fn destroy_buffer(&self, id: BufferId) {
            self.destroyed_buffers.lock().unwrap().push(id);
            self.inner.destroy_buffer(id);
        }
        fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(id)
        }
        fn buffer_address(&self, id: BufferId) -> GpuResult<GpuAddress> {
            self.inner.buffer_address(id)
        }
        fn map_buffer(&self, id: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(id, offset, size)
        }
        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, id: TextureId) {
            self.destroyed_textures.lock().unwrap().push(id);
            self.inner.destroy_texture(id);
        }
        fn texture_desc(&self, id: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(id)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, id: TextureViewId) {
            self.inner.destroy_texture_view(id);
        }
        fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, id: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(id);
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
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
        fn destroy_root_signature(&self, id: RootSignatureId) {
            self.inner.destroy_root_signature(id);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(id);
        }
        fn create_compute_pipeline(
            &self,
            desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, id: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(id);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, id: CommandListId) {
            self.inner.destroy_command_list(id);
        }
        fn begin_command_list(&self, cmd: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(cmd)
        }
        fn end_command_list(&self, cmd: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(cmd)
        }
        fn reset_command_list(&self, cmd: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(cmd)
        }
        fn barriers(&self, cmd: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(cmd, barriers)
        }
        fn copy_buffer(&self, cmd: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(cmd, copy)
        }
        fn copy_texture(&self, cmd: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(cmd, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            cmd: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            if self.record_tex_copies.load(Ordering::Acquire) {
                let copy_len = u64::from(copy.slice_pitch) * u64::from(copy.extent.depth);
                let mut bytes = vec![0u8; copy_len as usize];
                if copy_len > 0 {
                    let mut mapped =
                        self.inner
                            .map_buffer(copy.buffer, copy.buffer_offset, copy_len)?;
                    let read_res = mapped.read(0, &mut bytes);
                    self.inner.unmap_buffer(mapped);
                    read_res?;
                }
                self.recorded_tex_copies
                    .lock()
                    .unwrap()
                    .push(RecordedTexCopy {
                        texture: copy.texture.texture,
                        mip: copy.texture.subresource.base_mip,
                        layer: copy.texture.subresource.base_layer,
                        row_pitch: copy.row_pitch,
                        slice_pitch: copy.slice_pitch,
                        bytes,
                    });
            }
            self.inner.copy_buffer_to_texture(cmd, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            cmd: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(cmd, copy)
        }
        fn clear_render_target(
            &self,
            cmd: CommandListId,
            view: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(cmd, view, color)
        }
        fn clear_depth_stencil(
            &self,
            cmd: CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(cmd, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            cmd: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(cmd, desc)
        }
        fn end_render_pass(&self, cmd: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(cmd)
        }
        fn set_viewports(&self, cmd: CommandListId, vps: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(cmd, vps)
        }
        fn set_scissors(&self, cmd: CommandListId, scs: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(cmd, scs)
        }
        fn bind_graphics_pipeline(
            &self,
            cmd: CommandListId,
            pso: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(cmd, pso)
        }
        fn bind_compute_pipeline(
            &self,
            cmd: CommandListId,
            pso: ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(cmd, pso)
        }
        fn set_root_constants(&self, cmd: CommandListId, rc: RootConstants<'_>) -> GpuResult<()> {
            self.inner.set_root_constants(cmd, rc)
        }
        fn set_root_descriptor(&self, cmd: CommandListId, rd: RootDescriptor) -> GpuResult<()> {
            self.inner.set_root_descriptor(cmd, rd)
        }
        fn set_descriptor_table(
            &self,
            cmd: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(cmd, table)
        }
        fn set_vertex_buffers(
            &self,
            cmd: CommandListId,
            first: u32,
            vbs: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(cmd, first, vbs)
        }
        fn set_index_buffer(&self, cmd: CommandListId, ib: IndexBufferView) -> GpuResult<()> {
            self.inner.set_index_buffer(cmd, ib)
        }
        fn draw(&self, cmd: CommandListId, args: DrawArgs) -> GpuResult<()> {
            self.inner.draw(cmd, args)
        }
        fn draw_indexed(&self, cmd: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
            self.inner.draw_indexed(cmd, args)
        }
        fn dispatch(&self, cmd: CommandListId, args: DispatchArgs) -> GpuResult<()> {
            self.inner.dispatch(cmd, args)
        }
        fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial)
        }
        fn destroy_fence(&self, id: FenceId) {
            self.inner.destroy_fence(id);
        }
        fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
            if self.hold_fence_at_override.load(Ordering::Acquire) {
                return Ok(*self.fence_overrides.lock().unwrap().get(&id).unwrap_or(&0));
            }
            self.inner.fence_value(id)
        }
        fn wait_fence(&self, id: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.wait_fences.fetch_add(1, Ordering::AcqRel);
            if self.hold_fence_at_override.load(Ordering::Acquire) {
                let cur = *self.fence_overrides.lock().unwrap().get(&id).unwrap_or(&0);
                return if cur >= value {
                    Ok(())
                } else {
                    Err(GpuError::Timeout)
                };
            }
            self.inner.wait_fence(id, value, timeout_ns)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            self.submits.fetch_add(1, Ordering::AcqRel);
            if self.fail_next_submit.swap(false, Ordering::AcqRel) {
                return Err(GpuError::DeviceLost);
            }
            self.inner.submit(desc)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.wait_idles.fetch_add(1, Ordering::AcqRel);
            if self.fail_wait_idle.load(Ordering::Acquire) {
                return Err(GpuError::DeviceLost);
            }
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
    }

    struct TrackingPin(Arc<AtomicUsize>);
    impl GuestMemoryPin for TrackingPin {}
    impl Drop for TrackingPin {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::AcqRel);
        }
    }

    struct TrackingAllocator(Arc<AtomicUsize>);
    impl GuestResourceAllocator for TrackingAllocator {
        fn allocate(&self, _size: usize, _attributes: u64) -> GuestAllocationOutcome {
            GuestAllocationOutcome::Skipped
        }
        fn free(&self, _address: usize, _attributes: u64) {
            self.0.fetch_add(1, Ordering::AcqRel);
        }
    }

    const TEST_XBOX_TILED_LAYOUT: u32 = 0x105;

    fn make_query_for_box(base: usize, len: usize) -> VirtualAllocationQueryCallback {
        Arc::new(move |addr| {
            if addr >= base && addr < base + len {
                Some(GuestVirtualAllocation {
                    allocation_base: base,
                    allocation_size: len,
                    region_base: base,
                    region_size: len,
                    committed: true,
                    protection: 0x04, // PAGE_READWRITE
                    is_physical: false,
                })
            } else {
                None
            }
        })
    }

    #[test]
    fn buffer_registry_overlapping_lifo_and_10k_zero_leak() {
        let host = MockHost::new();
        let reg = BufferAddressRegistry::default();
        let buf_desc = BufferDesc::new(
            64,
            BufferUsage {
                vertex: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Device);
        let a = host.create_buffer(&buf_desc).unwrap();
        let b = host.create_buffer(&buf_desc).unwrap();
        let c = host.create_buffer(&buf_desc).unwrap();
        let giant = host.create_buffer(&buf_desc).unwrap();

        // Smaller base `c` inserted AFTER `b` must win LIFO resolution over `b` at 0x2500.
        reg.insert(0x1000, 0x1000, a);
        reg.insert(0x2000, 0x1000, b);
        reg.insert(0x1000, 0x4000, c);
        assert_eq!(reg.resolve(0x2500), Some((c, 0x1500, 0x2B00)));
        // `resolve_covering` skips a newer entry that is too short.
        let d = host.create_buffer(&buf_desc).unwrap();
        reg.insert(0x2400, 0x200, d);
        assert_eq!(reg.resolve(0x2500), Some((d, 0x100, 0x100)));
        assert_eq!(
            reg.resolve_covering(0x2500, 0x400),
            Some((c, 0x1500, 0x2B00))
        );

        // Large slab (> 16 MiB) overlaps small entries and respects LIFO ordering.
        reg.insert(0x1000, 64 * 1024 * 1024, giant);
        assert_eq!(reg.resolve(0x2500).map(|x| x.0), Some(giant));
        reg.remove_by_id(giant);
        assert_eq!(reg.resolve(0x2500), Some((d, 0x100, 0x100)));

        reg.remove_by_id(a);
        reg.remove_by_id(b);
        reg.remove_by_id(c);
        reg.remove_by_id(d);
        assert_eq!(reg.live_id_count(), 0);
        assert_eq!(reg.live_entry_count(), 0);

        // 10,000 create/insert/drop cycles leave zero leaked IDs or buckets.
        for i in 0..10_000u64 {
            let id = host.create_buffer(&buf_desc).unwrap();
            let va = 0x1000_0000 + i * 0x1000;
            reg.insert(va, 0x1000, id);
            assert_eq!(reg.resolve(va).map(|x| x.0), Some(id));
            reg.remove_by_id(id);
            host.destroy_buffer(id);
        }
        assert_eq!(reg.live_id_count(), 0);
        assert_eq!(reg.live_entry_count(), 0);
    }

    #[test]
    fn texture_registry_exact_va_lifo_and_bucket_cleanup() {
        let host = MockHost::new();
        let tex_desc = TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                ..TextureUsage::NONE
            },
        );
        let t1 = host.create_texture(&tex_desc).unwrap();
        let t2 = host.create_texture(&tex_desc).unwrap();
        let reg = TextureAddressRegistry::default();
        let entry = |texture_id| TextureVaEntry {
            texture_id,
            format: Format::R8G8B8A8Unorm,
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            width: 4,
            height: 4,
            depth_or_array: 1,
            mip_levels: 1,
        };
        reg.insert(0x4000, entry(t1));
        reg.insert(0x4000, entry(t2));
        assert_eq!(reg.resolve(0x4000).unwrap().texture_id, t2);
        reg.remove(0x4000, t2);
        assert_eq!(reg.resolve(0x4000).unwrap().texture_id, t1);
        reg.remove(0x4000, t1);
        assert_eq!(reg.resolve(0x4000), None);
        assert_eq!(reg.bucket_count(), 0);
    }

    #[test]
    fn upload_pending_budget_parser_matches_contract() {
        assert_eq!(
            parse_upload_pending_budget_bytes(None),
            DEFAULT_PENDING_TILED_BUDGET_BYTES
        );
        assert_eq!(
            parse_upload_pending_budget_bytes(Some(OsStr::new(""))),
            DEFAULT_PENDING_TILED_BUDGET_BYTES
        );
        assert_eq!(
            parse_upload_pending_budget_bytes(Some(OsStr::new("0"))),
            DEFAULT_PENDING_TILED_BUDGET_BYTES
        );
        assert_eq!(
            parse_upload_pending_budget_bytes(Some(OsStr::new("invalid"))),
            DEFAULT_PENDING_TILED_BUDGET_BYTES
        );
        assert_eq!(
            parse_upload_pending_budget_bytes(Some(OsStr::new(" 4096 "))),
            4096
        );
    }

    #[test]
    fn dormant_placed_tiled_texture_drops_from_active_and_wakes_on_map() {
        let host = Arc::new(CountingHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);

        let rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: TEST_XBOX_TILED_LAYOUT,
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let layout = compute_xbox_texture_layout(&rd).expect("tiled layout");
        let mut guest = vec![0u8; layout.total_size];
        let base = guest.as_mut_ptr() as usize;
        let query = make_query_for_box(base, guest.len());
        let tex_id = host
            .create_texture(&TextureDesc::texture_2d(
                64,
                64,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    copy_dest: true,
                    sampled: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
            base,
            layout,
            query,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            Format::R8G8B8A8Unorm,
            tex_id,
            GpuResourceState::Common,
            Arc::clone(tracker.staging_reaper()),
        ));
        let res = new_resource_with_xbox_texture_backing(
            Arc::clone(&host_dyn),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::R8G8B8A8Unorm,
            },
            rd,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            base as u64,
            &tracker,
            Arc::clone(&backing),
            Box::new(|| {}),
        );
        // No pending unpopulated subresources -> starts directly in dormant and stays unvisited.
        assert_eq!(tracker.tracked_active_upload_count(), 0);
        assert_eq!(tracker.tracked_dormant_upload_count(), 1);
        tracker.flush_all_mapped().unwrap();
        assert_eq!(tracker.tracked_active_upload_count(), 0);
        assert_eq!(tracker.tracked_dormant_upload_count(), 1);
        assert_eq!(tracker.last_walk_stats().total_visited(), 0);

        // Call Map() via vtable to wake the dormant placed texture and write non-zero bytes.
        let mut mapped_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let hr =
            unsafe { ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut mapped_ptr) };
        assert_eq!(hr, crate::com::S_OK);
        guest[0] = 0xAA;
        tracker.flush_all_mapped().unwrap();
        assert_eq!(tracker.tracked_active_upload_count(), 1);
        assert_eq!(tracker.tracked_dormant_upload_count(), 0);
        assert_eq!(host.submits.load(Ordering::Acquire), 1);

        // Zero double detiling: updating a dirty tiled texture detiles each subresource ONCE.
        let before = backing.detile_count();
        guest[16] = 0x55;
        let uploaded = backing.upload_dirty_subresources(&host_dyn).unwrap();
        assert!(uploaded > 0);
        assert_eq!(backing.detile_count() - before, 1);
    }

    #[test]
    fn linear_uploads_stage_every_change_from_one_reused_copy() {
        use super::super::xbox_texture::{POOL_IDLE, SPARE_IDLE};

        let host = Arc::new(CountingHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);
        let rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 16,
            height: 16,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let layout = compute_xbox_texture_layout(&rd).expect("linear layout");
        let len = layout.total_size;
        let (row, pitch) = (16 * 4usize, layout.subresources[0].row_pitch as usize);
        let mut guest = vec![1u8; len];
        let base = guest.as_mut_ptr() as usize;
        let tex_id = host
            .create_texture(&TextureDesc::texture_2d(
                16,
                16,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    copy_dest: true,
                    sampled: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
            base,
            layout,
            make_query_for_box(base, len),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            Format::R8G8B8A8Unorm,
            tex_id,
            GpuResourceState::Common,
            Arc::clone(tracker.staging_reaper()),
        ));
        let _res = new_resource_with_xbox_texture_backing(
            Arc::clone(&host_dyn),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::R8G8B8A8Unorm,
            },
            rd,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            base as u64,
            &tracker,
            Arc::clone(&backing),
            Box::new(|| {}),
        );
        host.record_tex_copies.store(true, Ordering::Release);
        // Flush and compare what reached the staging buffer with the guest's texels.
        let uploaded = |guest: &[u8]| {
            tracker.flush_all_mapped().unwrap();
            let copies = host.take_recorded_tex_copies();
            for copy in &copies {
                for y in 0..16 {
                    let at = y * copy.row_pitch as usize;
                    assert_eq!(
                        copy.bytes[at..at + row],
                        guest[y * pitch..y * pitch + row],
                        "row {y}"
                    );
                }
            }
            copies.len()
        };
        let baseline = || {
            let state = backing.upload_state.lock().unwrap();
            let bytes = state.last_flushed.as_ref().expect("baseline");
            (bytes.as_ptr() as usize, bytes.to_vec())
        };

        assert_eq!(uploaded(&guest), 1);
        for at in [0, len / 2, len - 1, 0] {
            // A change, and the same byte changed back.
            for _ in 0..2 {
                guest[at] ^= 0x5a;
                assert_eq!(uploaded(&guest), 1, "change at {at}");
                assert_eq!(baseline().1, guest);
                assert_eq!(uploaded(&guest), 0, "unchanged after {at}");
            }
        }

        // The two buffers change places: no allocation and no second copy.
        let (old_baseline, old_spare) = (baseline().0, backing.spare_address().expect("spare"));
        guest[1] ^= 1;
        assert_eq!(uploaded(&guest), 1);
        assert_eq!(baseline().0, old_spare);
        assert_eq!(backing.spare_address(), Some(old_baseline));
        let baselines = Arc::clone(tracker.staging_reaper().baselines());
        assert_eq!(baselines.spare_bytes(), len as u64);

        // A failed submission keeps the change pending.
        guest[2] ^= 1;
        host.fail_next_submit.store(true, Ordering::Release);
        assert!(tracker.flush_all_mapped().is_err());
        host.take_recorded_tex_copies();
        assert_eq!(uploaded(&guest), 1);

        // Many clean scans in a row do not drop it: a frame can hold hundreds of submissions.
        for _ in 0..200 {
            assert_eq!(uploaded(&guest), 0);
        }
        assert!(backing.spare_address().is_some());
        // Unused for a while: the spare goes, and the next change is still found.
        backing.age_spare(SPARE_IDLE);
        assert_eq!(uploaded(&guest), 0);
        assert_eq!(backing.spare_address(), None);
        assert_eq!(baselines.spare_bytes(), 0);
        guest[3] ^= 1;
        assert_eq!(uploaded(&guest), 1);

        // So do the pooled staging buffers, later.
        let reaper = tracker.staging_reaper();
        for _ in 0..1000 {
            tracker.flush_all_mapped().unwrap();
        }
        assert!(reaper.pooled_staging_count() > 0);
        reaper.age_pool(POOL_IDLE);
        tracker.flush_all_mapped().unwrap();
        assert_eq!(reaper.pooled_staging_count(), 0);
        assert!(!host.destroyed_buffers.lock().unwrap().is_empty());
        guest[4] ^= 1;
        assert_eq!(uploaded(&guest), 1);
    }

    #[test]
    fn linear_uploads_of_several_subresources_copy_into_the_baseline() {
        let host = Arc::new(CountingHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);
        let rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 16,
            height: 16,
            depth_or_array_size: 1,
            mip_levels: 2,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let layout = compute_xbox_texture_layout(&rd).expect("linear layout");
        let len = layout.total_size;
        let subs: Vec<(usize, usize)> = layout
            .subresources
            .iter()
            .map(|sub| (sub.offset, sub.size))
            .collect();
        assert_eq!(subs.len(), 2);
        let mut guest = vec![1u8; len];
        let base = guest.as_mut_ptr() as usize;
        let mut texture = TextureDesc::texture_2d(
            16,
            16,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                copy_dest: true,
                sampled: true,
                ..TextureUsage::NONE
            },
        );
        texture.mip_levels = 2;
        let tex_id = host.create_texture(&texture).unwrap();
        let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
            base,
            layout,
            make_query_for_box(base, len),
            DXGI_FORMAT_R8G8B8A8_UNORM,
            Format::R8G8B8A8Unorm,
            tex_id,
            GpuResourceState::Common,
            Arc::clone(tracker.staging_reaper()),
        ));
        let _res = new_resource_with_xbox_texture_backing(
            Arc::clone(&host_dyn),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::R8G8B8A8Unorm,
            },
            rd,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            base as u64,
            &tracker,
            Arc::clone(&backing),
            Box::new(|| {}),
        );
        host.record_tex_copies.store(true, Ordering::Release);
        let flush = |guest: &[u8]| {
            tracker.flush_all_mapped().unwrap();
            let copies = host.take_recorded_tex_copies();
            if !copies.is_empty() {
                let state = backing.upload_state.lock().unwrap();
                let baseline = state.last_flushed.as_ref().expect("baseline");
                for &(offset, size) in &subs {
                    assert_eq!(
                        baseline[offset..offset + size],
                        guest[offset..offset + size]
                    );
                }
            }
            copies
        };

        assert!(!flush(&guest).is_empty());
        for (mip, &(offset, size)) in subs.iter().enumerate() {
            for at in [offset, offset + size - 1] {
                guest[at] ^= 0x5a;
                let copies = flush(&guest);
                let copy = copies
                    .iter()
                    .find(|copy| copy.mip == mip as u32)
                    .unwrap_or_else(|| panic!("mip {mip} not uploaded for byte {at}"));
                assert!(copy.bytes.contains(&(1 ^ 0x5a)));
                assert!(flush(&guest).is_empty(), "unchanged after byte {at}");
            }
        }
        let baselines = tracker.staging_reaper().baselines();
        assert!(baselines.spare_bytes() > 0 && baselines.spare_bytes() <= len as u64);
    }

    #[test]
    fn batched_upload_emits_one_submit_invalidates_on_error_and_budgets_pending() {
        let host = Arc::new(CountingHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);

        let make_linear_tex = |fill: u8| {
            let rd = D3D12_RESOURCE_DESC {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                alignment: 0,
                width: 16,
                height: 16,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: DXGI_SAMPLE_DESC {
                    count: 1,
                    quality: 0,
                },
                layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                flags: D3D12_RESOURCE_FLAG_NONE,
            };
            let layout = compute_xbox_texture_layout(&rd).expect("linear layout");
            let mut guest = vec![fill; layout.total_size];
            let base = guest.as_mut_ptr() as usize;
            let query = make_query_for_box(base, guest.len());
            let tex_id = host
                .create_texture(&TextureDesc::texture_2d(
                    16,
                    16,
                    Format::R8G8B8A8Unorm,
                    TextureUsage {
                        copy_dest: true,
                        sampled: true,
                        ..TextureUsage::NONE
                    },
                ))
                .unwrap();
            let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
                base,
                layout,
                query,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                Format::R8G8B8A8Unorm,
                tex_id,
                GpuResourceState::Common,
                Arc::clone(tracker.staging_reaper()),
            ));
            let res = new_resource_with_xbox_texture_backing(
                Arc::clone(&host_dyn),
                ResourceHandle::Texture {
                    id: tex_id,
                    format: Format::R8G8B8A8Unorm,
                },
                rd,
                D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                D3D12_HEAP_FLAG_NONE,
                MemoryClass::Device,
                base as u64,
                &tracker,
                Arc::clone(&backing),
                Box::new(|| {}),
            );
            (res, backing, guest)
        };

        let (r1, b1, mut g1) = make_linear_tex(1);
        let (r2, b2, mut g2) = make_linear_tex(2);
        let (r3, b3, mut g3) = make_linear_tex(3);
        // 3 dirty textures -> EXACTLY 1 HostGpu::submit!
        tracker.flush_all_mapped().unwrap();
        assert_eq!(host.submits.load(Ordering::Acquire), 1);
        assert!(b1.has_last_flushed() && b2.has_last_flushed() && b3.has_last_flushed());

        // Fail batched submit -> commit-nothing: prior `last_flushed` snapshots stay intact (so
        // zeroed subresources remain dirty) and the next flush retries all 3 in one submit!
        g1[0] = 10;
        g2[0] = 20;
        g3[0] = 30;
        host.fail_next_submit.store(true, Ordering::Release);
        assert!(tracker.flush_all_mapped().is_err());
        assert!(b1.has_last_flushed() && b2.has_last_flushed() && b3.has_last_flushed());
        let submits_after_fail = host.submits.load(Ordering::Acquire);
        tracker.flush_all_mapped().unwrap();
        assert_eq!(host.submits.load(Ordering::Acquire), submits_after_fail + 1);
        // Memory ledger: linear baselines survive the failed submit and die with their backings.
        let baselines = Arc::clone(tracker.staging_reaper().baselines());
        let linear = 3 * b1.layout.total_size as u64;
        assert_eq!(baselines.bytes(), (linear, 0));
        drop((r1, r2, r3));
        drop((b1, b2, b3));
        assert_eq!(baselines.bytes(), (0, 0));

        // Byte budget defers excess background pending_tiled discovery without deferring mapped.
        let tiled_rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: TEST_XBOX_TILED_LAYOUT,
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let make_pending_tiled = |fill: u8, mapped: bool| {
            let layout = compute_xbox_texture_layout(&tiled_rd).unwrap();
            let mut guest = vec![fill; layout.total_size];
            let base = guest.as_mut_ptr() as usize;
            let query = make_query_for_box(base, guest.len());
            let tex_id = host
                .create_texture(&TextureDesc::texture_2d(
                    64,
                    64,
                    Format::R8G8B8A8Unorm,
                    TextureUsage {
                        copy_dest: true,
                        sampled: true,
                        ..TextureUsage::NONE
                    },
                ))
                .unwrap();
            let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
                base,
                layout,
                query,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                Format::R8G8B8A8Unorm,
                tex_id,
                GpuResourceState::Common,
                Arc::clone(tracker.staging_reaper()),
            ));
            backing.mark_pending_for_test(vec![0]);
            if mapped {
                backing.ever_mapped.store(true, Ordering::Release);
            }
            let res = new_resource_with_xbox_texture_backing(
                Arc::clone(&host_dyn),
                ResourceHandle::Texture {
                    id: tex_id,
                    format: Format::R8G8B8A8Unorm,
                },
                tiled_rd,
                D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                D3D12_HEAP_FLAG_NONE,
                MemoryClass::Device,
                base as u64,
                &tracker,
                Arc::clone(&backing),
                Box::new(|| {}),
            );
            (res, backing, guest)
        };
        let tracker2 = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);
        // Replace with fresh tracker so earlier textures aren't mixed in.
        let _ = tracker2;
        tracker.set_pending_budget_bytes(1024); // smaller than 1 tiled texture -> max 1 bg scan
        let (p1, pb1, _pg1) = make_pending_tiled(7, false);
        let (p2, pb2, _pg2) = make_pending_tiled(8, false);
        let (pm, pbm, _pgm) = make_pending_tiled(9, true); // explicitly mapped bypasses cap!
        tracker.flush_all_mapped().unwrap();
        // Mapped texture MUST have flushed, and only 1 of the 2 background pending textures.
        assert!(!pbm.has_pending_unpopulated());
        assert_eq!(
            usize::from(pb1.has_pending_unpopulated()) + usize::from(pb2.has_pending_unpopulated()),
            1
        );
        // Next submit picks up the remaining background texture.
        tracker.flush_all_mapped().unwrap();
        assert!(!pb1.has_pending_unpopulated() && !pb2.has_pending_unpopulated());
        drop((p1, p2, pm));

        // Combined hot + cold pending budget on a fresh tracker:
        // hot gets priority, cold receives only the remainder, at most ONE oversized entry is
        // admitted across hot+cold combined per submit, cold oversized runs when hot is empty,
        // and cursors advance strictly by admitted count with zero starvation.
        let tiled_layout = compute_xbox_texture_layout(&tiled_rd).unwrap();
        let tiled_size = tiled_layout.total_size as u64;
        let make_pending_on = |trk: &UploadTracker, fill: u8| {
            let mut guest = vec![fill; tiled_layout.total_size];
            let base = guest.as_mut_ptr() as usize;
            let query = make_query_for_box(base, guest.len());
            let tex_id = host
                .create_texture(&TextureDesc::texture_2d(
                    64,
                    64,
                    Format::R8G8B8A8Unorm,
                    TextureUsage {
                        copy_dest: true,
                        sampled: true,
                        ..TextureUsage::NONE
                    },
                ))
                .unwrap();
            let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
                base,
                tiled_layout.clone(),
                query,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                Format::R8G8B8A8Unorm,
                tex_id,
                GpuResourceState::Common,
                Arc::clone(trk.staging_reaper()),
            ));
            backing.mark_pending_for_test(vec![0]);
            let res = new_resource_with_xbox_texture_backing(
                Arc::clone(&host_dyn),
                ResourceHandle::Texture {
                    id: tex_id,
                    format: Format::R8G8B8A8Unorm,
                },
                tiled_rd,
                D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                D3D12_HEAP_FLAG_NONE,
                MemoryClass::Device,
                base as u64,
                trk,
                Arc::clone(&backing),
                Box::new(|| {}),
            );
            (res, backing, guest)
        };

        // 1) Hot priority with cold receiving only the remainder.
        let budget_trk = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);
        budget_trk.set_pending_budget_bytes(tiled_size * 4);
        let (cr1, cb1, mut cg1) = make_pending_on(&budget_trk, 0);
        let (cr2, cb2, mut cg2) = make_pending_on(&budget_trk, 0);
        for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
            budget_trk.flush_all_mapped().unwrap();
        }
        assert!(cb1.has_pending_unpopulated() && cb2.has_pending_unpopulated());
        cg1[0] = 0x11;
        cg2[0] = 0x22;
        let (hr1, hb1, _hg1) = make_pending_on(&budget_trk, 0x33);
        budget_trk.set_pending_budget_bytes(tiled_size * 2);
        budget_trk.flush_all_mapped().unwrap();
        assert!(
            !hb1.has_pending_unpopulated(),
            "hot pending texture must be admitted first"
        );
        assert_eq!(
            usize::from(cb1.has_pending_unpopulated()) + usize::from(cb2.has_pending_unpopulated()),
            1,
            "cold queue receives only the remaining budget (1 of 2 textures)"
        );
        // Next submit picks up the remaining cold texture.
        budget_trk.flush_all_mapped().unwrap();
        assert!(!cb1.has_pending_unpopulated() && !cb2.has_pending_unpopulated());
        drop((cr1, cr2, hr1));

        // 2) Full hot budget leaves cold waiting until next submit.
        let (cr3, cb3, mut cg3) = make_pending_on(&budget_trk, 0);
        budget_trk.set_pending_budget_bytes(tiled_size * 4);
        for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
            budget_trk.flush_all_mapped().unwrap();
        }
        cg3[0] = 0x44;
        let (hr2, hb2, _hg2) = make_pending_on(&budget_trk, 0x55);
        let (hr3, hb3, _hg3) = make_pending_on(&budget_trk, 0x66);
        budget_trk.set_pending_budget_bytes(tiled_size * 2);
        budget_trk.flush_all_mapped().unwrap();
        assert!(!hb2.has_pending_unpopulated() && !hb3.has_pending_unpopulated());
        assert!(
            cb3.has_pending_unpopulated(),
            "cold must not spend beyond the shared budget when hot fills it"
        );
        budget_trk.flush_all_mapped().unwrap();
        assert!(!cb3.has_pending_unpopulated());
        drop((cr3, hr2, hr3));

        // 3) Single oversized admission across hot + cold combined, and cold oversized when hot
        // is empty.
        let (oc1, ocb1, mut ocg1) = make_pending_on(&budget_trk, 0);
        budget_trk.set_pending_budget_bytes(tiled_size * 4);
        for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
            budget_trk.flush_all_mapped().unwrap();
        }
        ocg1[0] = 0x77;
        let (oh1, ohb1, _ohg1) = make_pending_on(&budget_trk, 0x88);
        budget_trk.set_pending_budget_bytes(1024); // smaller than 1 tiled texture
        budget_trk.flush_all_mapped().unwrap();
        assert!(
            !ohb1.has_pending_unpopulated(),
            "hot oversized entry admitted first"
        );
        assert!(
            ocb1.has_pending_unpopulated(),
            "at most one oversized entry may be admitted across hot+cold combined"
        );
        // Hot is now empty: cold oversized entry must be admitted for guaranteed forward progress.
        budget_trk.flush_all_mapped().unwrap();
        assert!(
            !ocb1.has_pending_unpopulated(),
            "cold oversized entry must be admitted when hot is empty"
        );
        drop((oc1, oh1));

        // 4) Cursor no-starvation across successive submits with a hot blocker and a persistent
        // zero cold entry.
        let rr_trk = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);
        rr_trk.set_pending_budget_bytes(tiled_size * 4);
        let (sc0, scb0, _scg0) = make_pending_on(&rr_trk, 0);
        let (sc1, scb1, mut scg1) = make_pending_on(&rr_trk, 0);
        let (sc2, scb2, mut scg2) = make_pending_on(&rr_trk, 0);
        for _ in 0..LINEAR_COLD_STREAK_THRESHOLD {
            rr_trk.flush_all_mapped().unwrap();
        }
        scg1[0] = 0x99;
        scg2[0] = 0xAA;
        let (sh0, shb0, _shg0) = make_pending_on(&rr_trk, 0xBB);
        rr_trk.set_pending_budget_bytes(tiled_size);
        // Submit 1: hot takes the full budget; cold cursor must NOT advance.
        rr_trk.flush_all_mapped().unwrap();
        assert!(!shb0.has_pending_unpopulated());
        assert!(scb1.has_pending_unpopulated() && scb2.has_pending_unpopulated());
        // Submit 2..=5: cold round-robin reaches every entry despite sc0 remaining unpopulated
        // and the queue shrinking from 3 to 2 after sc1 flushes.
        for _ in 0..4 {
            rr_trk.flush_all_mapped().unwrap();
        }
        assert!(scb0.has_pending_unpopulated());
        assert!(
            !scb1.has_pending_unpopulated() && !scb2.has_pending_unpopulated(),
            "cold round-robin cursor must advance strictly by admitted count without starvation"
        );
        drop((sc0, sc1, sc2, sh0));
        assert_eq!(
            budget_trk.prepare_pool_worker_count(),
            0,
            "pending budget flushes below parallel threshold must not spawn prepare workers"
        );
    }

    #[repr(C, align(4096))]
    struct PageAlignedBlock([u8; 4096]);

    struct MockWatchedHeapMem {
        buf: Box<[PageAlignedBlock]>,
        dirty: Arc<Mutex<Vec<usize>>>,
        overflow: Arc<AtomicBool>,
    }

    impl WatchedBufferMemory for MockWatchedHeapMem {
        fn base_addr(&self) -> usize {
            self.buf.as_ptr() as usize
        }
        fn capacity(&self) -> usize {
            self.buf.len() * 4096
        }
        fn page_size(&self) -> usize {
            4096
        }
        fn poll_dirty_pages(&self, reset: bool) -> DirtyPagePoll {
            if self.overflow.load(Ordering::Acquire) {
                if reset {
                    self.overflow.store(false, Ordering::Release);
                    self.dirty.lock().unwrap().clear();
                }
                return DirtyPagePoll::Overflow;
            }
            let mut d = self.dirty.lock().unwrap();
            let out = if reset {
                std::mem::take(&mut *d)
            } else {
                d.clone()
            };
            DirtyPagePoll::Pages(out)
        }
        fn reset_dirty_pages(&self) {
            self.dirty.lock().unwrap().clear();
        }
    }

    #[test]
    fn owned_descriptor_heap_dirty_page_sync_and_overflow_fallback() {
        let host = Arc::new(CountingHost::new());
        let reg = DescriptorRegistry::new();
        let num_slots = 256u32; // 2 * 4 KiB pages (128 slots per page)
        let host_heap = host
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                num_slots,
            ))
            .unwrap();
        let byte_len = num_slots as usize * DESCRIPTOR_HANDLE_INCREMENT;
        let pages = byte_len.div_ceil(4096);
        let dirty = Arc::new(Mutex::new(Vec::new()));
        let overflow = Arc::new(AtomicBool::new(false));
        let mem = MockWatchedHeapMem {
            buf: (0..pages)
                .map(|_| PageAlignedBlock([0u8; 4096]))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            dirty: Arc::clone(&dirty),
            overflow: Arc::clone(&overflow),
        };
        let base_addr = mem.base_addr();
        let entry = Arc::new(HeapEntry {
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: num_slots,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: Some(Arc::new(crate::host_handle::OwnedDescriptorHeap::new(
                Arc::clone(&host) as Arc<dyn HostGpu>,
                host_heap,
                Arc::new(crate::host_handle::DeferredHostHandleReaper::new()),
            ))),
            slots: RwLock::new(vec![CpuDescriptorSlot::Empty; num_slots as usize]),
            texture_view_slots: RwLock::new(HashMap::new()),
            uav_subresources: RwLock::new(HashMap::new()),
            buffer_view_meta: RwLock::new(HashMap::new()),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: Mutex::new(vec![0u64; num_slots as usize]),
            cpu_backing: HeapCpuBacking::Owned(OwnedHeapBacking::Watched {
                memory: Box::new(mem),
                num_descriptors: num_slots as usize,
            }),
            com_ptr: AtomicUsize::new(0),
        });
        reg.insert(Arc::clone(&entry)).unwrap();
        let _ = base_addr;

        // Intern a token and write it ONLY to slot 200 (page 1), marking only page 1 dirty.
        let desc = Descriptor::Buffer(gantry_host_api::descriptor::BufferView::raw(0x1000, 64));
        let token = reg
            .intern_xbox_token(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, desc, None)
            .expect("token");
        let HeapCpuBacking::Owned(OwnedHeapBacking::Watched { ref memory, .. }) = entry.cpu_backing
        else {
            unreachable!();
        };
        let watched_base = memory.base_addr();
        let slot200_ptr = (watched_base + 200 * DESCRIPTOR_HANDLE_INCREMENT) as *mut u64;
        unsafe {
            slot200_ptr.add(0).write(token[0]);
            slot200_ptr.add(1).write(token[1]);
            slot200_ptr.add(2).write(token[2]);
            slot200_ptr.add(3).write(token[3]);
        }
        // Write another token to slot 5 (page 0) WITHOUT marking page 0 dirty!
        let slot5_ptr = (watched_base + 5 * DESCRIPTOR_HANDLE_INCREMENT) as *mut u64;
        unsafe {
            slot5_ptr.add(0).write(token[0]);
            slot5_ptr.add(1).write(token[1]);
            slot5_ptr.add(2).write(token[2]);
            slot5_ptr.add(3).write(token[3]);
        }
        dirty.lock().unwrap().push(watched_base + 4096);

        let covered = reg.sync_all_shader_visible_heaps(&*host);
        assert!(covered.contains(&(Arc::as_ptr(&entry) as usize)));
        {
            let slots = entry.slots.read().unwrap();
            assert!(matches!(slots[200], CpuDescriptorSlot::Shader(_)));
            // Page 0 was NOT dirty, so slot 5 was NOT scanned!
            assert!(matches!(slots[5], CpuDescriptorSlot::Empty));
        }

        // Overflow forces a full scan fallback, picking up slot 5!
        overflow.store(true, Ordering::Release);
        let covered2 = reg.sync_all_shader_visible_heaps(&*host);
        assert!(covered2.contains(&(Arc::as_ptr(&entry) as usize)));
        let slots = entry.slots.read().unwrap();
        assert!(matches!(slots[5], CpuDescriptorSlot::Shader(_)));
    }

    #[test]
    fn timeline_deferred_1000_buffers_and_textures_zero_wait_idle() {
        let host = Arc::new(CountingHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let fence = host.create_fence(0).unwrap();
        host.hold_fence_at_override.store(true, Ordering::Release);
        host.advance_fence(fence, 0);

        let queue_reaper = Arc::new(ScratchBufferReaper::new(Arc::clone(&host_dyn), fence));
        queue_reaper.record_submitted(1);
        let timeline = Arc::new(DeviceTimeline::new());
        timeline.register_queue(&queue_reaper);

        let buf_reaper = DeferredBufferReaper::with_timeline(Arc::clone(&timeline));
        buf_reaper.set_live_reclaim_watermarks(0, 128);
        let tex_reaper = DeferredTextureReaper::with_descriptors_and_timeline(
            Weak::new(),
            Arc::clone(&timeline),
        );
        tex_reaper.set_live_reclaim_watermarks(0, 128);

        let pins_dropped = Arc::new(AtomicUsize::new(0));
        let allocs_freed = Arc::new(AtomicUsize::new(0));
        let active_imports = ActiveHostImportRegistry::default();
        let allocator: Arc<dyn GuestResourceAllocator> =
            Arc::new(TrackingAllocator(Arc::clone(&allocs_freed)));
        let buf_desc = BufferDesc::new(
            64,
            BufferUsage {
                vertex: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Device);
        let tex_desc = TextureDesc::texture_2d(
            4,
            4,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                ..TextureUsage::NONE
            },
        );

        // Retire 1,000 imported buffers and 1,000 textures past watermark (128).
        // Advance the timeline right before hitting the watermark so bounded wait_fence succeeds
        // instantly while asserting 0 host.wait_idle() calls!
        let mut expected_bufs = 0usize;
        for i in 0..1000usize {
            let buf_id = host.create_buffer(&buf_desc).unwrap();
            let guard = active_imports.try_reserve(0x1000_0000 + i * 0x1000, 0x1000);
            if i == 127 {
                // While fence is at 0, non-blocking reap must retain all pending entries.
                buf_reaper.retire_or_drain_on_resource_drop(
                    &*host_dyn,
                    RetiredBuffer {
                        buf_id,
                        estimated_bytes: 64,
                        pin: Some(Box::new(TrackingPin(Arc::clone(&pins_dropped)))),
                        range_guard: guard,
                        guest_allocation: Some(GuestAllocation::new(
                            Arc::clone(&allocator),
                            0x2000_0000 + i * 0x1000,
                            0,
                            false,
                        )),
                        tickets: Vec::new(),
                        retire_epoch: 0,
                    },
                );
                assert_eq!(buf_reaper.pending_count(), 0);
                // Wait: i==127 is the 128th item (count watermark = 128), so let's advance
                // fence first? No, test held case explicitly below!
            } else {
                buf_reaper.retire_or_drain_on_resource_drop(
                    &*host_dyn,
                    RetiredBuffer {
                        buf_id,
                        estimated_bytes: 64,
                        pin: Some(Box::new(TrackingPin(Arc::clone(&pins_dropped)))),
                        range_guard: guard,
                        guest_allocation: Some(GuestAllocation::new(
                            Arc::clone(&allocator),
                            0x2000_0000 + i * 0x1000,
                            0,
                            false,
                        )),
                        tickets: Vec::new(),
                        retire_epoch: 0,
                    },
                );
            }
            if i == 50 {
                assert_eq!(buf_reaper.pending_count(), 51);
                assert_eq!(buf_reaper.reap_completed(&*host_dyn), 0);
                host.advance_fence(fence, 1);
            }
            let tex_id = host.create_texture(&tex_desc).unwrap();
            tex_reaper.retire_or_drain_on_resource_drop(
                &*host_dyn,
                RetiredTexture {
                    id: tex_id,
                    estimated_bytes: 64,
                    companion_textures: [None, None],
                    staging_buffer: None,
                    xbox_texture_backing: None,
                    guest_allocation: Some(GuestAllocation::new(
                        Arc::clone(&allocator),
                        0x3000_0000 + i * 0x1000,
                        0,
                        false,
                    )),
                    tickets: Vec::new(),
                    retire_epoch: 0,
                },
            );
            expected_bufs += 1;
        }
        buf_reaper.reap_completed(&*host_dyn);
        tex_reaper.reap_completed(&*host_dyn);
        assert_eq!(buf_reaper.pending_count(), 0);
        assert_eq!(tex_reaper.pending_count(), 0);
        assert_eq!(pins_dropped.load(Ordering::Acquire), expected_bufs);
        assert_eq!(allocs_freed.load(Ordering::Acquire), expected_bufs * 2);
        assert_eq!(host.wait_idles.load(Ordering::Acquire), 0);
    }

    #[test]
    fn transition_epoch_to_submitted_prunes_completed_entries_without_retirements() {
        let host = Arc::new(CountingHost::new());
        host.hold_fence_at_override.store(true, Ordering::Release);
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let fence = host.create_fence(0).unwrap();
        let timeline = Arc::new(DeviceTimeline::new());
        let reaper = Arc::new(ScratchBufferReaper::new(Arc::clone(&host_dyn), fence));
        timeline.register_queue(&reaper);

        // First two submissions remain in flight while fence is at 0.
        let e1 = timeline.pin_recording_epoch();
        reaper.record_submitted(1);
        timeline.transition_epoch_to_submitted(e1, &reaper, 1);

        let e2 = timeline.pin_recording_epoch();
        reaper.record_submitted(2);
        timeline.transition_epoch_to_submitted(e2, &reaper, 2);
        assert_eq!(timeline.epochs.lock().unwrap().in_flight.len(), 2);

        // Advance fence past ticket 1; transitioning e3 must opportunistically prune e1 while
        // keeping uncompleted e2 and newly submitted e3.
        host.advance_fence(fence, 1);
        let e3 = timeline.pin_recording_epoch();
        reaper.record_submitted(3);
        timeline.transition_epoch_to_submitted(e3, &reaper, 3);
        let remaining: Vec<u64> = timeline
            .epochs
            .lock()
            .unwrap()
            .in_flight
            .iter()
            .map(|(e, _, _)| *e)
            .collect();
        assert_eq!(remaining, vec![e2, e3]);

        // Advance fence past tickets 2 and 3; transitioning e4 prunes both e2 and e3.
        host.advance_fence(fence, 3);
        let e4 = timeline.pin_recording_epoch();
        reaper.record_submitted(4);
        timeline.transition_epoch_to_submitted(e4, &reaper, 4);
        let remaining: Vec<u64> = timeline
            .epochs
            .lock()
            .unwrap()
            .in_flight
            .iter()
            .map(|(e, _, _)| *e)
            .collect();
        assert_eq!(remaining, vec![e4]);
    }

    #[test]
    fn detached_buffer_reaper_quiesces_and_fails_closed_on_wait_idle_error() {
        let buf_desc = BufferDesc::new(
            64,
            BufferUsage {
                vertex: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Device);

        // 1. Standalone detached reaper with succeeding `wait_idle()` quiesces, destroys the
        //    non-imported buffer, and frees its owned `GuestAllocation`.
        let host_ok = Arc::new(CountingHost::new());
        let host_ok_dyn: Arc<dyn HostGpu> = Arc::clone(&host_ok) as Arc<dyn HostGpu>;
        let frees_ok = Arc::new(AtomicUsize::new(0));
        let alloc_ok: Arc<dyn GuestResourceAllocator> =
            Arc::new(TrackingAllocator(Arc::clone(&frees_ok)));
        let detached_ok = DeferredBufferReaper::new_detached();
        let buf_ok = host_ok.create_buffer(&buf_desc).unwrap();
        detached_ok.retire_or_drain_on_resource_drop(
            &*host_ok_dyn,
            RetiredBuffer {
                buf_id: buf_ok,
                estimated_bytes: 64,
                pin: None,
                range_guard: None,
                guest_allocation: Some(GuestAllocation::new(alloc_ok, 0x1000, 0, false)),
                tickets: Vec::new(),
                retire_epoch: 0,
            },
        );
        assert_eq!(host_ok.wait_idles.load(Ordering::Acquire), 1);
        assert_eq!(*host_ok.destroyed_buffers.lock().unwrap(), vec![buf_ok]);
        assert_eq!(frees_ok.load(Ordering::Acquire), 1);
        assert_eq!(detached_ok.pending_count(), 0);

        // 2. Standalone detached reaper with failing `wait_idle()` fails closed: skips
        //    `destroy_buffer`, intentionally leaks `GuestAllocation`, and short-circuits
        //    subsequent drops without calling `wait_idle()` again.
        let host_fail = Arc::new(CountingHost::new());
        host_fail.fail_wait_idle.store(true, Ordering::Release);
        let host_fail_dyn: Arc<dyn HostGpu> = Arc::clone(&host_fail) as Arc<dyn HostGpu>;
        let frees_fail = Arc::new(AtomicUsize::new(0));
        let alloc_fail: Arc<dyn GuestResourceAllocator> =
            Arc::new(TrackingAllocator(Arc::clone(&frees_fail)));
        let detached_fail = DeferredBufferReaper::new_detached();
        let buf_fail1 = host_fail.create_buffer(&buf_desc).unwrap();
        let buf_fail2 = host_fail.create_buffer(&buf_desc).unwrap();
        detached_fail.retire_or_drain_on_resource_drop(
            &*host_fail_dyn,
            RetiredBuffer {
                buf_id: buf_fail1,
                estimated_bytes: 64,
                pin: None,
                range_guard: None,
                guest_allocation: Some(GuestAllocation::new(
                    Arc::clone(&alloc_fail),
                    0x2000,
                    0,
                    false,
                )),
                tickets: Vec::new(),
                retire_epoch: 0,
            },
        );
        assert_eq!(host_fail.wait_idles.load(Ordering::Acquire), 1);
        assert!(host_fail.destroyed_buffers.lock().unwrap().is_empty());
        assert_eq!(frees_fail.load(Ordering::Acquire), 0);

        detached_fail.retire_or_drain_on_resource_drop(
            &*host_fail_dyn,
            RetiredBuffer {
                buf_id: buf_fail2,
                estimated_bytes: 64,
                pin: None,
                range_guard: None,
                guest_allocation: Some(GuestAllocation::new(alloc_fail, 0x3000, 0, false)),
                tickets: Vec::new(),
                retire_epoch: 0,
            },
        );
        assert_eq!(host_fail.wait_idles.load(Ordering::Acquire), 1);
        assert!(host_fail.destroyed_buffers.lock().unwrap().is_empty());
        assert_eq!(frees_fail.load(Ordering::Acquire), 0);
        assert_eq!(detached_fail.pending_count(), 0);
    }

    #[test]
    fn buffer_reaper_drain_live_for_oom_reclaims_and_drops_lock_before_free() {
        struct ReentrantBufferAllocator {
            host: Arc<dyn HostGpu>,
            reaper: Arc<DeferredBufferReaper>,
            nested_buf: Mutex<Option<BufferId>>,
            reentered_empty_oom: AtomicBool,
            reentered_live_reclaimed: AtomicUsize,
            frees: Mutex<Vec<usize>>,
        }

        impl GuestResourceAllocator for ReentrantBufferAllocator {
            fn allocate(&self, _size: usize, _attributes: u64) -> GuestAllocationOutcome {
                GuestAllocationOutcome::Skipped
            }

            fn free(&self, address: usize, _attributes: u64) {
                self.frees.lock().unwrap().push(address);
                if let Some(nested_id) = self.nested_buf.lock().unwrap().take() {
                    let empty_oom = self.reaper.drain_live_for_oom(&*self.host);
                    self.reentered_empty_oom.store(empty_oom, Ordering::SeqCst);
                    self.reaper.retire_or_drain_on_resource_drop(
                        &*self.host,
                        RetiredBuffer {
                            buf_id: nested_id,
                            estimated_bytes: 64,
                            pin: None,
                            range_guard: None,
                            guest_allocation: None,
                            tickets: Vec::new(),
                            retire_epoch: 0,
                        },
                    );
                    let reclaimed = self.reaper.drain_live(&*self.host);
                    self.reentered_live_reclaimed
                        .store(reclaimed, Ordering::SeqCst);
                }
            }
        }

        let host = Arc::new(CountingHost::new());
        host.hold_fence_at_override.store(true, Ordering::Release);
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let fence = host.create_fence(0).unwrap();
        host.advance_fence(fence, 0);
        let queue_reaper = Arc::new(ScratchBufferReaper::new(Arc::clone(&host_dyn), fence));
        queue_reaper.record_submitted(1);
        let timeline = Arc::new(DeviceTimeline::new());
        timeline.register_queue(&queue_reaper);

        let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
        reaper.set_live_reclaim_watermarks(0, 0);
        assert!(!reaper.drain_live_for_oom(&*host_dyn));

        let buf_desc = BufferDesc::new(
            64,
            BufferUsage {
                vertex: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Device);
        let buf_a = host.create_buffer(&buf_desc).unwrap();
        let buf_b = host.create_buffer(&buf_desc).unwrap();

        // Pin an active recording epoch so `drain_live_for_oom` must leave `buf_a` intact.
        let epoch = timeline.pin_recording_epoch();
        let alloc = Arc::new(ReentrantBufferAllocator {
            host: Arc::clone(&host_dyn),
            reaper: Arc::clone(&reaper),
            nested_buf: Mutex::new(Some(buf_b)),
            reentered_empty_oom: AtomicBool::new(true),
            reentered_live_reclaimed: AtomicUsize::new(99),
            frees: Mutex::new(Vec::new()),
        });
        reaper.retire_or_drain_on_resource_drop(
            &*host_dyn,
            RetiredBuffer {
                buf_id: buf_a,
                estimated_bytes: 64,
                pin: None,
                range_guard: None,
                guest_allocation: Some(GuestAllocation::new(
                    Arc::clone(&alloc) as Arc<dyn GuestResourceAllocator>,
                    0x4000,
                    0,
                    false,
                )),
                tickets: Vec::new(),
                retire_epoch: 0,
            },
        );
        assert_eq!(reaper.pending_count(), 1);
        assert!(!reaper.drain_live_for_oom(&*host_dyn));
        assert_eq!(reaper.pending_count(), 1);

        // Release the active epoch and complete ticket 1; `drain_live_for_oom` must reclaim `buf_a`,
        // release `drain_lock` before invoking `GuestResourceAllocator::free`, and allow re-entrant
        // buffer retirement/reap without deadlocking.
        timeline.release_recording_epoch(epoch);
        host.advance_fence(fence, 1);
        assert!(reaper.drain_live_for_oom(&*host_dyn));
        assert_eq!(*alloc.frees.lock().unwrap(), vec![0x4000]);
        assert!(!alloc.reentered_empty_oom.load(Ordering::SeqCst));
        // `buf_b` reaped immediately on retire because ticket 1 is already complete.
        assert_eq!(alloc.reentered_live_reclaimed.load(Ordering::SeqCst), 0);
        assert!(host.buffer_desc(buf_a).is_err());
        assert!(host.buffer_desc(buf_b).is_err());
        assert_eq!(host.wait_idles.load(Ordering::Acquire), 0);
    }

    fn extract_tight_rows_from_staging(
        staging: &[u8],
        row_bytes: usize,
        row_pitch: usize,
        rows: usize,
        depth: usize,
        slice_pitch: usize,
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(row_bytes * rows * depth);
        for z in 0..depth {
            for y in 0..rows {
                let off = z * slice_pitch + y * row_pitch;
                out.extend_from_slice(&staging[off..off + row_bytes]);
            }
        }
        out
    }

    fn make_dynamic_len_query(
        base: usize,
        readable_len: Arc<AtomicUsize>,
    ) -> VirtualAllocationQueryCallback {
        Arc::new(move |addr| {
            let len = readable_len.load(Ordering::Acquire);
            if len > 0 && addr >= base && addr < base + len {
                Some(GuestVirtualAllocation {
                    allocation_base: base,
                    allocation_size: len,
                    region_base: base,
                    region_size: len,
                    committed: true,
                    protection: 0x04, // PAGE_READWRITE
                    is_physical: false,
                })
            } else {
                None
            }
        })
    }

    #[test]
    fn tiled_mapped_clean_scan_performs_zero_detiles_and_detects_partial_end_mutation() {
        let host = Arc::new(CountingHost::new());
        host.record_tex_copies.store(true, Ordering::Release);
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);

        let rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: 0x109, // SW_64KB_S (64 KiB tile)
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let layout = compute_xbox_texture_layout(&rd).expect("tiled layout");
        assert!(layout.total_size >= 65_536);
        let partial_len = 40_960usize;
        let readable_len = Arc::new(AtomicUsize::new(partial_len));
        let mut guest = vec![0u8; layout.total_size];
        for (i, b) in guest[..partial_len].iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37).wrapping_add(13)) & 0xFF) as u8;
        }
        let base = guest.as_mut_ptr() as usize;
        let query = make_dynamic_len_query(base, Arc::clone(&readable_len));
        let tex_id = host
            .create_texture(&TextureDesc::texture_2d(
                64,
                64,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    copy_dest: true,
                    sampled: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
            base,
            layout.clone(),
            query,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            Format::R8G8B8A8Unorm,
            tex_id,
            GpuResourceState::Common,
            Arc::clone(tracker.staging_reaper()),
        ));
        backing.ever_mapped.store(true, Ordering::Release);
        let res = new_resource_with_xbox_texture_backing(
            Arc::clone(&host_dyn),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::R8G8B8A8Unorm,
            },
            rd,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            base as u64,
            &tracker,
            Arc::clone(&backing),
            Box::new(|| {}),
        );

        // Initial flush seeds the raw tiled baseline without allocating a detiled copy.
        let skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
        assert_eq!(skipped, 0);
        assert_eq!(host.submits.load(Ordering::Acquire), 1);
        assert_eq!(backing.detile_count(), 1);
        assert!(backing.has_raw_tiled_baseline());
        assert!(!backing.has_detiled_last_flushed());
        let _ = host.take_recorded_tex_copies();

        // Clean scan on BOTH `prepare_dirty_upload` (via tracker) AND `upload_dirty_subresources`
        // performs ZERO CPU detiles and preserves clean-scan counts.
        let detiles_before = backing.detile_count();
        let submits_before = host.submits.load(Ordering::Acquire);
        assert_eq!(tracker.flush_all_mapped_skipped_clean().unwrap(), 1);
        assert_eq!(backing.detile_count(), detiles_before);
        assert_eq!(host.submits.load(Ordering::Acquire), submits_before);
        assert_eq!(backing.clean_submit_streak(), 1);

        assert_eq!(backing.upload_dirty_subresources(&host_dyn).unwrap(), 0);
        assert_eq!(backing.detile_count(), detiles_before);
        assert_eq!(host.submits.load(Ordering::Acquire), submits_before);
        assert_eq!(backing.clean_submit_streak(), 2);

        // Single-byte mutation right at the partial readable boundary (`partial_len - 1`) MUST be
        // detected, detiled ONCE, and produce bit-exact detiled output matching reference.
        guest[partial_len - 1] ^= 0xA5;
        assert_eq!(tracker.flush_all_mapped_skipped_clean().unwrap(), 0);
        assert_eq!(backing.detile_count(), detiles_before + 1);
        let copies = host.take_recorded_tex_copies();
        assert_eq!(copies.len(), 1);
        let sub0 = &layout.subresources[0];
        let actual_linear = extract_tight_rows_from_staging(
            &copies[0].bytes,
            sub0.row_bytes as usize,
            copies[0].row_pitch as usize,
            sub0.rows as usize,
            sub0.depth as usize,
            copies[0].slice_pitch as usize,
        );
        let mut expected_linear = vec![0u8; sub0.logical_size];
        detile_subresource_2d(
            DetileParams2d {
                mode: layout.swizzle_mode.unwrap(),
                elem_bytes: layout.block_bytes,
                width_el: sub0.row_bytes / layout.block_bytes,
                height_el: sub0.rows,
                padded_width_el: sub0.padded_width,
                base_offset: sub0.offset,
                tail_coord_x: sub0.mip_tail_coord_x,
                tail_coord_y: sub0.mip_tail_coord_y,
            },
            &guest[..partial_len],
            &mut expected_linear,
        );
        assert_eq!(actual_linear, expected_linear);

        // Shrinking the readable prefix without modifying `[0..smaller_len)` is a clamped-length
        // mismatch and MUST count as dirty on `upload_dirty_subresources` as well.
        let smaller_len = 24_576usize;
        readable_len.store(smaller_len, Ordering::Release);
        let detiles_before_shrink = backing.detile_count();
        let uploaded = backing.upload_dirty_subresources(&host_dyn).unwrap();
        assert!(uploaded > 0);
        assert_eq!(backing.detile_count(), detiles_before_shrink + 1);
        let copies = host.take_recorded_tex_copies();
        assert_eq!(copies.len(), 1);
        let actual_shrunk = extract_tight_rows_from_staging(
            &copies[0].bytes,
            sub0.row_bytes as usize,
            copies[0].row_pitch as usize,
            sub0.rows as usize,
            sub0.depth as usize,
            copies[0].slice_pitch as usize,
        );
        let mut expected_shrunk = vec![0u8; sub0.logical_size];
        detile_subresource_2d(
            DetileParams2d {
                mode: layout.swizzle_mode.unwrap(),
                elem_bytes: layout.block_bytes,
                width_el: sub0.row_bytes / layout.block_bytes,
                height_el: sub0.rows,
                padded_width_el: sub0.padded_width,
                base_offset: sub0.offset,
                tail_coord_x: sub0.mip_tail_coord_x,
                tail_coord_y: sub0.mip_tail_coord_y,
            },
            &guest[..smaller_len],
            &mut expected_shrunk,
        );
        assert_eq!(actual_shrunk, expected_shrunk);

        // Next scan at the same clamped length is clean with ZERO detiles.
        let detiles_after_shrink = backing.detile_count();
        assert_eq!(backing.upload_dirty_subresources(&host_dyn).unwrap(), 0);
        assert_eq!(backing.detile_count(), detiles_after_shrink);

        // Memory ledger: the raw tiled baseline is counted until the backing drops.
        let baselines = Arc::clone(tracker.staging_reaper().baselines());
        assert_eq!(baselines.bytes(), (0, layout.total_size as u64));
        drop(res);
        drop(backing);
        assert_eq!(baselines.bytes(), (0, 0));
    }

    #[test]
    fn tiled_mip_tail_overlap_and_covering_range_overflow_fallback_are_sound() {
        // Part A: shared mip-tail overlap invalidation (no missed updates, no ping-pong).
        let host = Arc::new(CountingHost::new());
        host.record_tex_copies.store(true, Ordering::Release);
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 128,
            height: 128,
            depth_or_array_size: 1,
            mip_levels: 5,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: 0x109, // SW_64KB_S (64 KiB packed mip tail)
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let layout = compute_xbox_texture_layout(&rd).expect("multi-mip tiled layout");
        let tail_start = layout.first_mip_in_tail as usize;
        assert!(
            tail_start + 1 < layout.subresources.len(),
            "expected at least 2 mips in packed mip tail"
        );
        let mip_a = tail_start;
        let mip_b = tail_start + 1;
        let mut guest = vec![0u8; layout.total_size];
        for (i, b) in guest.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(17).wrapping_add(1)) & 0xFF) as u8;
        }
        let base = guest.as_mut_ptr() as usize;
        let query = make_query_for_box(base, guest.len());
        let tex_id = host
            .create_texture(&TextureDesc {
                mip_levels: 5,
                ..TextureDesc::texture_2d(
                    128,
                    128,
                    Format::R8G8B8A8Unorm,
                    TextureUsage {
                        copy_dest: true,
                        sampled: true,
                        ..TextureUsage::NONE
                    },
                )
            })
            .unwrap();
        let backing = Arc::new(XboxTextureGuestBacking::new(
            base,
            layout.clone(),
            query,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            Format::R8G8B8A8Unorm,
            tex_id,
            GpuResourceState::Common,
        ));
        backing.ever_mapped.store(true, Ordering::Release);

        // Initial upload captures all 5 mips into raw_tiled_baseline.
        assert!(backing.upload_dirty_subresources(&host_dyn).unwrap() > 0);
        assert!(backing.has_raw_tiled_baseline());
        assert!(!backing.has_detiled_last_flushed());
        let _ = host.take_recorded_tex_copies();

        let detiles_clean = backing.detile_count();
        assert_eq!(backing.upload_dirty_subresources(&host_dyn).unwrap(), 0);
        assert_eq!(backing.detile_count(), detiles_clean);

        // Mutate the shared mip-tail block (affecting both mip_a and mip_b) and upload ONLY mip_a.
        for b in &mut guest[0..65_536] {
            *b ^= 0x5A;
        }
        assert!(backing.upload_subresources(&host_dyn, &[mip_a]).unwrap() > 0);
        let _ = host.take_recorded_tex_copies();

        // Next dirty scan MUST still upload mip_b (invalidated by overlap), NOT silently absorb it.
        assert!(backing.upload_dirty_subresources(&host_dyn).unwrap() > 0);
        let copies = host.take_recorded_tex_copies();
        assert!(
            copies.iter().any(|c| c.mip == mip_b as u32),
            "mip_b must still upload after partial mip_a commit in shared tail"
        );
        // After mip_b commits, both converge with ZERO detiles on the following scan (no ping-pong).
        let detiles_converged = backing.detile_count();
        assert_eq!(backing.upload_dirty_subresources(&host_dyn).unwrap(), 0);
        assert_eq!(backing.detile_count(), detiles_converged);

        // Part B: covering_byte_range_3d overflow (`None`) falls back cleanly to detiled baseline.
        let rd3d = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            alignment: 0,
            width: 16,
            height: 16,
            depth_or_array_size: 16,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: 0x109, // SW_64KB_S (3D thick S3)
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let mut layout3d = compute_xbox_texture_layout(&rd3d).expect("3D tiled layout");
        // Force `covering_byte_range_3d` arithmetic overflow (`None`) while slice 0 (`slice_id == 0`)
        // still detiles cleanly from `[0..total_size)`.
        layout3d.subresources[0].depth = layout3d.block_slices + 1;
        layout3d.subresources[0].logical_size = (layout3d.subresources[0].row_bytes as usize)
            * (layout3d.subresources[0].rows as usize)
            * (layout3d.subresources[0].depth as usize);
        layout3d.logical_total_size = layout3d.subresources[0].logical_size;
        layout3d.subresources[0].slice_stride = usize::MAX - 1024;

        let mut guest3d = vec![0u8; layout3d.total_size];
        guest3d[0] = 0x33;
        guest3d[64] = 0x77;
        let base3d = guest3d.as_mut_ptr() as usize;
        let query3d = make_query_for_box(base3d, guest3d.len());
        let tex3d = host
            .create_texture(&TextureDesc {
                dimension: gantry_host_api::resource::TextureDimension::D3,
                format: Format::R8G8B8A8Unorm,
                width: 16,
                height: 16,
                depth: layout3d.subresources[0].depth,
                mip_levels: 1,
                array_layers: 1,
                sample_count: 1,
                usage: TextureUsage {
                    copy_dest: true,
                    sampled: true,
                    ..TextureUsage::NONE
                },
                memory: MemoryClass::Device,
                initial_state: GpuResourceState::Common,
            })
            .unwrap();
        let backing3d = Arc::new(XboxTextureGuestBacking::new(
            base3d,
            layout3d.clone(),
            query3d,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            Format::R8G8B8A8Unorm,
            tex3d,
            GpuResourceState::Common,
        ));
        backing3d.ever_mapped.store(true, Ordering::Release);

        assert!(backing3d.upload_dirty_subresources(&host_dyn).unwrap() > 0);
        assert!(backing3d.has_detiled_last_flushed());
        let _ = host.take_recorded_tex_copies();

        // Clean scan uses the detiled fallback and skips re-upload cleanly.
        assert_eq!(backing3d.upload_dirty_subresources(&host_dyn).unwrap(), 0);
        assert_eq!(backing3d.clean_submit_streak(), 1);
        assert!(
            backing3d
                .prepare_dirty_upload(&host_dyn, false, None)
                .unwrap()
                .is_none()
        );
        assert_eq!(backing3d.clean_submit_streak(), 2);

        // Single-byte mutation is detected via detiled fallback and matches reference.
        guest3d[0] = 0x99;
        assert!(backing3d.upload_dirty_subresources(&host_dyn).unwrap() > 0);
        let copies3d = host.take_recorded_tex_copies();
        assert_eq!(copies3d.len(), 1);
        let sub3d = &layout3d.subresources[0];
        let actual_3d = extract_tight_rows_from_staging(
            &copies3d[0].bytes,
            sub3d.row_bytes as usize,
            copies3d[0].row_pitch as usize,
            sub3d.rows as usize,
            sub3d.depth as usize,
            copies3d[0].slice_pitch as usize,
        );
        let mut expected_3d = vec![0u8; sub3d.logical_size];
        detile_subresource_3d(
            DetileParams3d {
                mode: layout3d.swizzle_mode.unwrap(),
                elem_bytes: layout3d.block_bytes,
                width_el: sub3d.row_bytes / layout3d.block_bytes,
                height_el: sub3d.rows,
                depth: sub3d.depth,
                padded_width_el: sub3d.padded_width,
                slice_stride: sub3d.slice_stride,
                macro_block_offset: sub3d.macro_block_offset,
                tail_coord_x: sub3d.mip_tail_coord_x,
                tail_coord_y: sub3d.mip_tail_coord_y,
                tail_coord_z: sub3d.mip_tail_coord_z,
            },
            &guest3d,
            &mut expected_3d,
        );
        assert_eq!(actual_3d, expected_3d);
    }

    #[test]
    fn tiled_pending_to_ever_mapped_transition_seeds_raw_baseline() {
        let host = Arc::new(CountingHost::new());
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);

        let rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: 2,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: TEST_XBOX_TILED_LAYOUT,
            flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let layout = compute_xbox_texture_layout(&rd).expect("2-slice tiled layout");
        let mut guest = vec![0u8; layout.total_size];
        let base = guest.as_mut_ptr() as usize;
        let query = make_query_for_box(base, guest.len());
        let tex_id = host
            .create_texture(&TextureDesc {
                array_layers: 2,
                ..TextureDesc::texture_2d(
                    64,
                    64,
                    Format::R8G8B8A8Unorm,
                    TextureUsage {
                        copy_dest: true,
                        sampled: true,
                        ..TextureUsage::NONE
                    },
                )
            })
            .unwrap();
        let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
            base,
            layout.clone(),
            query,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            Format::R8G8B8A8Unorm,
            tex_id,
            GpuResourceState::Common,
            Arc::clone(tracker.staging_reaper()),
        ));
        backing.mark_pending_for_test(vec![0, 1]);
        let res = new_resource_with_xbox_texture_backing(
            Arc::clone(&host_dyn),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::R8G8B8A8Unorm,
            },
            rd,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            base as u64,
            &tracker,
            Arc::clone(&backing),
            Box::new(|| {}),
        );

        // Populate slice 0 while unmapped: uploads via pending path without retaining baseline.
        guest[layout.subresources[0].offset] = 0x42;
        tracker.flush_all_mapped().unwrap();
        assert_eq!(host.submits.load(Ordering::Acquire), 1);
        assert!(backing.has_pending_unpopulated());
        assert!(!backing.has_raw_tiled_baseline());
        assert!(!backing.has_detiled_last_flushed());

        // Transition to mapped (`Map()`) -> next flush seeds `raw_tiled_baseline`.
        let mut mapped_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let hr =
            unsafe { ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut mapped_ptr) };
        assert_eq!(hr, crate::com::S_OK);
        tracker.flush_all_mapped().unwrap();
        assert!(backing.has_raw_tiled_baseline());
        assert!(!backing.has_detiled_last_flushed());

        // Clean mapped scan performs ZERO detiles across both slices.
        let detiles_before = backing.detile_count();
        assert_eq!(tracker.flush_all_mapped_skipped_clean().unwrap(), 1);
        assert_eq!(backing.detile_count(), detiles_before);

        // Populating slice 1 detiles ONLY slice 1 (slice 0 stays clean with 0 detiles) and clears
        // `pending_unpopulated`.
        guest[layout.subresources[1].offset] = 0x7E;
        tracker.flush_all_mapped().unwrap();
        assert_eq!(backing.detile_count(), detiles_before + 1);
        assert!(!backing.has_pending_unpopulated());

        // Subsequent clean scan performs ZERO detiles across both slices.
        let detiles_final = backing.detile_count();
        assert_eq!(tracker.flush_all_mapped_skipped_clean().unwrap(), 1);
        assert_eq!(backing.detile_count(), detiles_final);
    }

    #[test]
    fn parallel_texture_prepare_matches_sequential_bit_exact_and_retries_on_error() {
        // Threshold and worker-cap boundary checks.
        assert_eq!(parallel_texture_prepare_workers(0, 1024 * 1024, 16), 1);
        assert_eq!(
            parallel_texture_prepare_workers(
                PARALLEL_TEXTURE_PREPARE_MIN_COUNT - 1,
                PARALLEL_TEXTURE_PREPARE_MIN_BYTES,
                16
            ),
            1
        );
        assert_eq!(
            parallel_texture_prepare_workers(
                PARALLEL_TEXTURE_PREPARE_MIN_COUNT,
                PARALLEL_TEXTURE_PREPARE_MIN_BYTES - 1,
                16
            ),
            1
        );
        assert_eq!(
            parallel_texture_prepare_workers(
                PARALLEL_TEXTURE_PREPARE_MIN_COUNT,
                PARALLEL_TEXTURE_PREPARE_MIN_BYTES,
                16
            ),
            PARALLEL_TEXTURE_PREPARE_MIN_COUNT
        );
        assert_eq!(
            parallel_texture_prepare_workers(32, 8 * 1024 * 1024, 64),
            PARALLEL_TEXTURE_PREPARE_MAX_WORKERS
        );

        #[derive(Debug, PartialEq, Eq)]
        struct NormalizedCopy {
            tex_index: usize,
            mip: u32,
            layer: u32,
            row_pitch: u32,
            slice_pitch: u32,
            bytes: Vec<u8>,
        }

        #[derive(Debug, PartialEq, Eq)]
        struct ScenarioReport {
            pass1_skipped: u64,
            pass1_submits: usize,
            pass1_copies: Vec<NormalizedCopy>,
            fail_err: bool,
            fail_still_pending: bool,
            retry_skipped: u64,
            retry_copies: Vec<NormalizedCopy>,
            clean_skipped: u64,
            clean_detile_delta: usize,
            final_states: Vec<(bool, bool, bool, u32)>,
        }

        let run_scenario = |worker_override: usize| -> ScenarioReport {
            let host = Arc::new(CountingHost::new());
            host.record_tex_copies.store(true, Ordering::Release);
            let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
            let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host_dyn, None);
            tracker.set_parallel_prepare_worker_override(worker_override);

            let rd = D3D12_RESOURCE_DESC {
                dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                alignment: 0,
                width: 128,
                height: 128,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: DXGI_SAMPLE_DESC {
                    count: 1,
                    quality: 0,
                },
                layout: TEST_XBOX_TILED_LAYOUT,
                flags: D3D12_RESOURCE_FLAG_NONE,
            };
            let layout = compute_xbox_texture_layout(&rd).expect("128x128 tiled layout");
            assert!(
                layout.total_size >= 65_536,
                "6 textures must exceed PARALLEL_TEXTURE_PREPARE_MIN_BYTES (256 KiB)"
            );

            let mut tex_index_by_id: HashMap<TextureId, usize> = HashMap::new();
            let mut placed_resources = Vec::new();
            let mut backings = Vec::new();
            let mut guests: Vec<Box<[u8]>> = Vec::new();

            // 6 textures (384 KiB total):
            // 0: mapped dirty placed
            // 1: mapped dirty placed
            // 2: mapped clean placed (seeded before pass 1)
            // 3: pending newly-populated placed
            // 4: pending still-zero placed
            // 5: inline pending newly-populated
            for idx in 0..6usize {
                let mut guest = vec![0u8; layout.total_size].into_boxed_slice();
                if matches!(idx, 0 | 1 | 2 | 3 | 5) {
                    for (i, b) in guest.iter_mut().enumerate() {
                        *b = ((i.wrapping_mul(idx + 3).wrapping_add(idx * 19 + 7)) & 0xFF) as u8;
                    }
                }
                let base = guest.as_mut_ptr() as usize;
                let query = make_query_for_box(base, guest.len());
                let tex_id = host
                    .create_texture(&TextureDesc::texture_2d(
                        128,
                        128,
                        Format::R8G8B8A8Unorm,
                        TextureUsage {
                            copy_dest: true,
                            sampled: true,
                            ..TextureUsage::NONE
                        },
                    ))
                    .unwrap();
                tex_index_by_id.insert(tex_id, idx);
                let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
                    base,
                    layout.clone(),
                    query,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    Format::R8G8B8A8Unorm,
                    tex_id,
                    GpuResourceState::Common,
                    Arc::clone(tracker.staging_reaper()),
                ));
                if matches!(idx, 0 | 1 | 2) {
                    backing.ever_mapped.store(true, Ordering::Release);
                } else {
                    backing.mark_pending_for_test(vec![0]);
                }
                if idx == 2 {
                    // Pre-seed texture 2 so it is clean during pass 1.
                    assert!(backing.upload_dirty_subresources(&host_dyn).unwrap() > 0);
                    let _ = host.take_recorded_tex_copies();
                    host.submits.store(0, Ordering::Release);
                }
                if idx < 5 {
                    let res = new_resource_with_xbox_texture_backing(
                        Arc::clone(&host_dyn),
                        ResourceHandle::Texture {
                            id: tex_id,
                            format: Format::R8G8B8A8Unorm,
                        },
                        rd,
                        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                        D3D12_HEAP_FLAG_NONE,
                        MemoryClass::Device,
                        base as u64,
                        &tracker,
                        Arc::clone(&backing),
                        Box::new(|| {}),
                    );
                    placed_resources.push(res);
                } else {
                    tracker.register_inline_xbox_texture(&host_dyn, &backing);
                }
                backings.push(backing);
                guests.push(guest);
            }

            // Also include a non-texture GuestVaSync buffer to confirm sequential buffer sync stays
            // intact alongside parallel texture preparation.
            let mut buf_mem = vec![0x5Au8; 4096].into_boxed_slice();
            let buf_base = buf_mem.as_mut_ptr() as usize;
            let buf_id = host
                .create_buffer(
                    &BufferDesc::new(
                        4096,
                        BufferUsage {
                            copy_dest: true,
                            ..BufferUsage::NONE
                        },
                    )
                    .in_memory(MemoryClass::Upload),
                )
                .unwrap();
            let buf_rd = D3D12_RESOURCE_DESC {
                dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                alignment: 0,
                width: 4096,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DXGI_FORMAT_UNKNOWN,
                sample_desc: DXGI_SAMPLE_DESC {
                    count: 1,
                    quality: 0,
                },
                layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                flags: D3D12_RESOURCE_FLAG_NONE,
            };
            let _buf_res = new_resource_with_guest_va_sync(
                Arc::clone(&host_dyn),
                ResourceHandle::Buffer(buf_id),
                buf_rd,
                D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
                D3D12_HEAP_FLAG_NONE,
                MemoryClass::Upload,
                buf_base as u64,
                &tracker,
                GuestVaSync::new(buf_base, 4096, make_query_for_box(buf_base, 4096)),
            );

            let normalize = |copies: Vec<RecordedTexCopy>| -> Vec<NormalizedCopy> {
                copies
                    .into_iter()
                    .map(|c| NormalizedCopy {
                        tex_index: tex_index_by_id[&c.texture],
                        mip: c.mip,
                        layer: c.layer,
                        row_pitch: c.row_pitch,
                        slice_pitch: c.slice_pitch,
                        bytes: c.bytes,
                    })
                    .collect()
            };

            assert_eq!(tracker.prepare_pool_worker_count(), 0);
            let pass1_skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
            let expected_bg = if worker_override > 1 {
                worker_override - 1
            } else {
                0
            };
            assert_eq!(tracker.prepare_pool_worker_count(), expected_bg);
            let pass1_submits = host.submits.load(Ordering::Acquire);
            let pass1_copies = normalize(host.take_recorded_tex_copies());

            // Mutate mapped textures 0, 1, 2 and populate pending texture 4, then fail submit.
            guests[0][12] ^= 0xFF;
            guests[1][2048] ^= 0x3C;
            guests[2][65_535] ^= 0x81;
            guests[4][0] = 0xEE;
            host.fail_next_submit.store(true, Ordering::Release);
            let fail_err = tracker.flush_all_mapped().is_err();
            let _ = host.take_recorded_tex_copies();
            let fail_still_pending = backings[4].has_pending_unpopulated();

            // Retry must upload all 4 mutated/newly-populated textures cleanly in deterministic order.
            let retry_skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
            let retry_copies = normalize(host.take_recorded_tex_copies());
            assert_eq!(
                tracker.prepare_pool_worker_count(),
                expected_bg,
                "repeated flushes reuse the persistent prepare pool without spawning extra threads"
            );

            // Follow-up clean pass performs ZERO detiles across all mapped textures.
            let detiles_before_clean: usize = backings.iter().map(|b| b.detile_count()).sum();
            let clean_skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
            let detiles_after_clean: usize = backings.iter().map(|b| b.detile_count()).sum();

            let final_states = backings
                .iter()
                .map(|b| {
                    (
                        b.has_raw_tiled_baseline(),
                        b.has_detiled_last_flushed(),
                        b.has_pending_unpopulated(),
                        b.clean_submit_streak(),
                    )
                })
                .collect();

            drop((placed_resources, _buf_res, guests, buf_mem));
            ScenarioReport {
                pass1_skipped,
                pass1_submits,
                pass1_copies,
                fail_err,
                fail_still_pending,
                retry_skipped,
                retry_copies,
                clean_skipped,
                clean_detile_delta: detiles_after_clean - detiles_before_clean,
                final_states,
            }
        };

        let seq = run_scenario(1);
        let par = run_scenario(4);
        assert_eq!(par, seq);
        assert_eq!(par.pass1_submits, 1);
        assert_eq!(
            par.pass1_copies
                .iter()
                .map(|c| c.tex_index)
                .collect::<Vec<_>>(),
            vec![0, 1, 3, 5]
        );
        assert!(par.fail_err);
        assert!(par.fail_still_pending);
        assert_eq!(
            par.retry_copies
                .iter()
                .map(|c| c.tex_index)
                .collect::<Vec<_>>(),
            vec![0, 1, 2, 4]
        );
        assert_eq!(par.clean_detile_delta, 0);
    }
}

#[cfg(test)]
mod unchanged_reupload_tests {
    use std::sync::Arc;

    use gantry_host_api::HostGpu;
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::resource::Format;
    use gantry_host_api::resource::{ResourceState, TextureDesc, TextureUsage};

    use crate::exports::{GuestVirtualAllocation, VirtualAllocationQueryCallback};
    use crate::resource::{
        FIRST_UPLOAD_BATCH_TEXTURES, UploadTracker, XboxTextureGuestBacking,
        XboxTextureStagingReaper, compute_xbox_texture_layout,
    };
    use crate::trace::InlineTextureResidencyTelemetry;
    use crate::types::{
        D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE,
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
    };

    struct Fixture {
        mock: Arc<MockHost>,
        host: Arc<dyn HostGpu>,
        guest: Vec<u8>,
        backing: Arc<XboxTextureGuestBacking>,
        telemetry: Arc<InlineTextureResidencyTelemetry>,
        /// Whether the guest range answers as committed and readable.
        readable: Arc<std::sync::atomic::AtomicBool>,
    }

    /// A tiled texture that the GPU may write and that the title never maps.
    fn tiled_uav_texture() -> Fixture {
        texture_on(&Arc::new(MockHost::new()), None)
    }

    /// The same on `mock`, with `reaper` when it has to share one.
    fn texture_on(mock: &Arc<MockHost>, reaper: Option<&Arc<XboxTextureStagingReaper>>) -> Fixture {
        let mock = Arc::clone(mock);
        let host: Arc<dyn HostGpu> = mock.clone();
        let layout = compute_xbox_texture_layout(&D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 128,
            height: 128,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: 0x109,
            flags: D3D12_RESOURCE_FLAG_NONE,
        })
        .expect("tiled layout");
        let guest = vec![1u8; layout.total_size];
        let (base, len) = (guest.as_ptr() as usize, guest.len());
        let readable = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let committed = Arc::clone(&readable);
        let query: VirtualAllocationQueryCallback = Arc::new(move |addr| {
            (addr >= base && addr < base + len).then(|| GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: len,
                region_base: base,
                region_size: len,
                committed: committed.load(std::sync::atomic::Ordering::SeqCst),
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
        });
        let tex_id = host
            .create_texture(&TextureDesc::texture_2d(
                128,
                128,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    copy_dest: true,
                    sampled: true,
                    unordered_access: true,
                    ..TextureUsage::NONE
                },
            ))
            .unwrap();
        let telemetry = Arc::new(InlineTextureResidencyTelemetry::new());
        let backing = XboxTextureGuestBacking::new_with_reaper(
            base,
            layout,
            query,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            Format::R8G8B8A8Unorm,
            tex_id,
            ResourceState::Common,
            reaper.map_or_else(
                || Arc::new(XboxTextureStagingReaper::new_standalone()),
                Arc::clone,
            ),
        )
        .with_telemetry(Arc::clone(&telemetry));
        let backing = Arc::new(backing);
        Fixture {
            mock,
            host,
            guest,
            backing,
            telemetry,
            readable,
        }
    }

    #[test]
    fn unchanged_guest_bytes_are_not_uploaded_over_what_the_gpu_rendered() {
        let mut f = tiled_uav_texture();
        assert!(f.backing.upload_dirty_subresources(&f.host).unwrap() > 0);
        let (submits, detiles) = (f.mock.submissions(), f.backing.detile_count());

        // Whatever the GPU wrote into the texture since then stays: nothing is copied over it.
        assert_eq!(f.backing.upload_dirty_subresources(&f.host).unwrap(), 0);
        assert_eq!(f.mock.submissions(), submits);
        assert_eq!(f.backing.detile_count(), detiles);
        let counted = f.telemetry.snapshot();
        assert_eq!(counted.reupload_skipped, 1);
        assert!(counted.reupload_skipped_bytes > 0);
        assert!(counted.reupload_hashed_bytes >= counted.reupload_skipped_bytes);

        // New guest bytes win over the GPU's content, as they did before.
        f.guest[0] = 2;
        assert!(f.backing.upload_dirty_subresources(&f.host).unwrap() > 0);
        assert_eq!(f.mock.submissions(), submits + 1);
        assert_eq!(f.backing.upload_dirty_subresources(&f.host).unwrap(), 0);
        assert_eq!(f.mock.submissions(), submits + 1);
    }

    #[test]
    fn a_second_reference_before_a_submission_is_compared_at_that_submission() {
        let mut f = tiled_uav_texture();
        let tracker = UploadTracker::with_host_and_dirty_page_tracker(&f.host, None);
        assert!(f.backing.upload_dirty_subresources(&f.host).unwrap() > 0);
        assert_eq!(tracker.upload_on_reference(&f.host, &f.backing), 0);
        tracker.flush_all_mapped().unwrap();
        f.guest[0] = 4;
        assert!(tracker.upload_on_reference(&f.host, &f.backing) > 0);
        let submits = f.mock.submissions();

        // The title writes between two descriptors of one submission.
        f.guest[0] = 2;
        assert_eq!(tracker.upload_on_reference(&f.host, &f.backing), 0);
        assert_eq!(tracker.upload_on_reference(&f.host, &f.backing), 0);
        assert_eq!(f.mock.submissions(), submits);
        assert_eq!(f.telemetry.snapshot().reupload_deferred, 1);

        tracker.flush_all_mapped().unwrap();
        assert_eq!(f.mock.submissions(), submits + 1);

        // Nothing is left over, and the next window compares at once again.
        tracker.flush_all_mapped().unwrap();
        assert_eq!(f.mock.submissions(), submits + 1);
        f.guest[0] = 3;
        assert!(tracker.upload_on_reference(&f.host, &f.backing) > 0);
    }

    /// A tracker and `count` new textures on its reaper, none of them queued yet.
    fn new_textures(
        count: usize,
    ) -> (Arc<MockHost>, Arc<dyn HostGpu>, UploadTracker, Vec<Fixture>) {
        let mock = Arc::new(MockHost::new());
        let host: Arc<dyn HostGpu> = mock.clone();
        let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);
        let textures = (0..count)
            .map(|_| texture_on(&mock, Some(tracker.staging_reaper())))
            .collect();
        (mock, host, tracker, textures)
    }

    fn queue(tracker: &UploadTracker, f: &Fixture) {
        tracker.queue_first_upload(&f.host, &f.backing, false, false);
    }

    #[test]
    fn new_textures_go_up_in_one_submission_at_the_next_submission_of_the_title() {
        let (mock, host, tracker, textures) = new_textures(3);
        textures.iter().for_each(|f| queue(&tracker, f));
        assert_eq!(mock.submissions(), 0);
        assert!(textures.iter().all(|f| f.backing.detile_count() == 0));

        tracker.flush_all_mapped().unwrap();
        assert_eq!(mock.submissions(), 1);
        for f in &textures {
            assert_eq!(f.backing.upload_dirty_subresources(&host).unwrap(), 0);
        }
        tracker.flush_all_mapped().unwrap();
        assert_eq!(mock.submissions(), 1);
    }

    #[test]
    fn a_full_list_goes_up_without_waiting_for_the_title() {
        let (mock, _host, tracker, textures) = new_textures(FIRST_UPLOAD_BATCH_TEXTURES + 1);
        for f in &textures[..FIRST_UPLOAD_BATCH_TEXTURES - 1] {
            queue(&tracker, f);
        }
        assert_eq!(mock.submissions(), 0);
        queue(&tracker, &textures[FIRST_UPLOAD_BATCH_TEXTURES - 1]);
        assert_eq!(mock.submissions(), 1);
        queue(&tracker, &textures[FIRST_UPLOAD_BATCH_TEXTURES]);
        assert_eq!(mock.submissions(), 1);
    }

    #[test]
    fn a_reference_to_a_queued_texture_uploads_nothing_and_the_batch_reads_the_newest_bytes() {
        let (mock, host, tracker, mut textures) = new_textures(1);
        queue(&tracker, &textures[0]);
        textures[0].guest[0] = 2;
        assert_eq!(tracker.upload_on_reference(&host, &textures[0].backing), 0);
        assert_eq!(mock.submissions(), 0);

        tracker.flush_all_mapped().unwrap();
        assert_eq!(mock.submissions(), 1);
        // Unchanged against what the batch uploaded, so it read the write above.
        assert_eq!(
            textures[0]
                .backing
                .upload_dirty_subresources(&host)
                .unwrap(),
            0
        );
    }

    #[test]
    fn a_texture_destroyed_or_retired_before_the_batch_is_left_out() {
        let (mock, host, tracker, textures) = new_textures(2);
        textures.iter().for_each(|f| queue(&tracker, f));
        textures[0].backing.mark_destroyed();
        assert!(textures[1].backing.destroy_host_resources(host.as_ref()));

        tracker.flush_all_mapped().unwrap();
        assert_eq!(mock.submissions(), 0);
    }

    #[test]
    fn a_submission_waits_for_a_batch_that_another_thread_has_taken() {
        let (_mock, host, tracker, textures) = new_textures(1);
        queue(&tracker, &textures[0]);
        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let taken = tracker.staging_reaper().first_upload_order();
            let other = scope.spawn(|| {
                tracker.flush_first_uploads(&host);
                done.store(true, std::sync::atomic::Ordering::SeqCst);
            });
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert!(!done.load(std::sync::atomic::Ordering::SeqCst));
            drop(taken);
            other.join().unwrap();
        });
        assert!(done.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn a_submission_that_sees_a_queued_texture_sends_it_even_while_it_is_being_queued() {
        let (mock, host, tracker, textures) = new_textures(1);
        let gap = Arc::new(std::sync::Barrier::new(2));
        *tracker.first_upload_gap.lock().unwrap() = Some(Arc::clone(&gap));
        std::thread::scope(|scope| {
            scope.spawn(|| queue(&tracker, &textures[0]));
            // The other thread has marked the texture and not listed it yet.
            gap.wait();
            let submitter = scope.spawn(|| {
                assert_eq!(tracker.upload_on_reference(&host, &textures[0].backing), 0);
                tracker.flush_first_uploads(&host);
            });
            std::thread::sleep(std::time::Duration::from_millis(50));
            gap.wait();
            submitter.join().unwrap();
            assert_eq!(mock.submissions(), 1);
        });
    }

    #[test]
    fn textures_that_become_readable_after_their_descriptor_go_up_in_one_submission() {
        use std::sync::atomic::Ordering::SeqCst;

        let (mock, host, tracker, textures) = new_textures(3);
        for (index, f) in textures.iter().enumerate() {
            f.readable.store(false, SeqCst);
            // One of them is a texture the title can no longer write through the GPU.
            tracker.queue_first_upload(&f.host, &f.backing, index == 0, false);
        }
        tracker.flush_all_mapped().unwrap();
        assert_eq!(mock.submissions(), 0);

        // Referenced again while unreadable, and then readable: the further references are put
        // off to the submission, which sends all three together.
        for f in &textures {
            assert_eq!(tracker.upload_on_reference(&host, &f.backing), 0);
        }
        tracker.flush_first_uploads(&host);
        for f in &textures {
            f.readable.store(true, SeqCst);
            assert_eq!(tracker.upload_on_reference(&host, &f.backing), 0);
        }
        assert_eq!(mock.submissions(), 0);

        tracker.flush_all_mapped().unwrap();
        assert_eq!(mock.submissions(), 1);
        for f in &textures {
            assert_eq!(f.backing.upload_dirty_subresources(&host).unwrap(), 0);
        }
        assert_eq!(mock.submissions(), 1);
    }

    #[test]
    fn a_reference_to_a_texture_never_uploaded_waits_for_the_batch() {
        let (mock, host, tracker, textures) = new_textures(3);
        for f in &textures {
            assert_eq!(tracker.upload_on_reference(&host, &f.backing), 0);
        }
        assert_eq!(mock.submissions(), 0);
        tracker.flush_first_uploads(&host);
        assert_eq!(mock.submissions(), 1);
    }

    #[test]
    fn a_reference_that_overtakes_the_queueing_of_a_texture_reads_it_once() {
        let (mock, host, tracker, textures) = new_textures(1);
        let f = &textures[0];
        assert_eq!(tracker.upload_on_reference(&host, &f.backing), 0);
        queue(&tracker, f);

        tracker.flush_all_mapped().unwrap();
        assert_eq!(mock.submissions(), 1);
        assert_eq!(f.backing.detile_count(), 1);
    }

    #[test]
    fn a_texture_unreadable_at_its_descriptor_is_counted_and_counted_again_when_read() {
        let (mock, _host, tracker, textures) = new_textures(1);
        let f = &textures[0];
        f.readable.store(false, std::sync::atomic::Ordering::SeqCst);
        queue(&tracker, f);
        let counted = f.telemetry.snapshot();
        assert_eq!((counted.unreadable_created, counted.readable_later), (1, 0));
        assert!(counted.unreadable_created_bytes > 0);

        // Readable by the time the batch reads it.
        f.readable.store(true, std::sync::atomic::Ordering::SeqCst);
        tracker.flush_all_mapped().unwrap();
        assert_eq!(mock.submissions(), 1);
        let counted = f.telemetry.snapshot();
        assert_eq!(counted.readable_later, 1);
        assert_eq!(
            counted.readable_later_bytes,
            counted.unreadable_created_bytes
        );
    }

    #[test]
    fn an_upload_that_fails_is_counted_and_fails_no_submission() {
        let mut f = tiled_uav_texture();
        let tracker = UploadTracker::with_host_and_dirty_page_tracker(&f.host, None);
        // Its first content is there, so that a reference compares at once and not in a batch.
        assert!(f.backing.upload_dirty_subresources(&f.host).unwrap() > 0);
        f.guest[0] = 2;
        // The host refuses a copy into a texture it no longer has.
        f.host.destroy_texture(f.backing.tex_id);
        let submits = f.mock.submissions();

        assert_eq!(tracker.upload_on_reference(&f.host, &f.backing), 0);
        assert_eq!(f.telemetry.snapshot().reupload_failed, 1);

        // The comparison put off to the submission fails too, and the submission goes on.
        assert_eq!(tracker.upload_on_reference(&f.host, &f.backing), 0);
        tracker.flush_all_mapped().unwrap();
        assert_eq!(f.telemetry.snapshot().reupload_failed, 2);
        assert_eq!(f.mock.submissions(), submits);
    }
}
