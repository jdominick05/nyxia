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
mod tests;

#[cfg(test)]
mod unchanged_reupload_tests;
