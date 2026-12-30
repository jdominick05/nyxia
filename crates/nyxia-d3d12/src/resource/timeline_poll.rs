//! Single-query-per-queue polling and single-pass pruning for [`DeviceTimeline`] epochs.
//!
//! # Memory Ordering
//!
//! - `DeviceTimeline::any_queue_failed` is written with `Ordering::Release` in
//!   `DeviceTimeline::mark_queue_failed` and read with `Ordering::Acquire` in
//!   `DeviceTimeline::any_queue_failed`.
//! - When `CommandQueueState::drop` fails to drain a queue, it calls
//!   `DeviceTimeline::mark_queue_failed` (`Release`) before dropping its `Arc<ScratchBufferReaper>`
//!   (whose strong-count decrement uses `Ordering::Release`).
//! - Because `Weak::strong_count` uses `Ordering::Relaxed`, whenever a pruning pass removes a dead
//!   `Weak` (`strong_count() == 0` or `upgrade().is_none()`), it issues
//!   `std::sync::atomic::fence(Ordering::Acquire)` before releasing `epochs`. On both x86-64 and
//!   ARM64, the `Release` strong-count decrement synchronizes-with that `Acquire` fence, ensuring
//!   a subsequent `any_queue_failed()` (`Acquire`) observes `true` if the dropped queue had failed.
//! - Each [`ScratchBufferReaper::completed_ticket`] call synchronizes with queue failure and clean
//!   teardown via `ScratchBufferReaper::failed` (`Acquire`/`Release`) and
//!   `ScratchBufferReaper::drained_clean` (`RwLock`).

use std::sync::atomic::{Ordering, fence};
use std::sync::{Arc, Weak};

use super::buffer_reaper::{DeviceTimeline, RecordingEpochs};
use crate::queue::ScratchBufferReaper;

struct QueuePollTarget {
    reaper: Arc<ScratchBufferReaper>,
    /// Minimum non-zero ticket seen for this queue in the scanned subset.
    min_ticket: u64,
    /// Maximum non-zero ticket seen for this queue in the scanned subset.
    required_ticket: u64,
}

fn release_active_epoch(epochs: &mut RecordingEpochs, epoch: u64) {
    if let Some(count) = epochs.active.get_mut(&epoch) {
        if *count <= 1 {
            epochs.active.remove(&epoch);
        } else {
            *count -= 1;
        }
    }
}

/// Scan `in_flight` in a single pass, pruning dead `Weak` entries and `ticket == 0` entries, and
/// return one [`QueuePollTarget`] per distinct live queue whose entries satisfy `max_epoch`.
///
/// Retaining the upgraded `Arc<ScratchBufferReaper>` in the returned vector prevents its address
/// from being reused while the follow-up prune pass matches by `Weak::as_ptr`. Callers must drop
/// the returned vector outside the `epochs` mutex so the last strong reference to a queue reaper
/// is never dropped under `epochs`.
fn collect_poll_targets(
    in_flight: &mut Vec<(u64, Weak<ScratchBufferReaper>, u64)>,
    max_epoch: Option<u64>,
) -> Vec<QueuePollTarget> {
    let mut targets: Vec<QueuePollTarget> = Vec::new();
    let mut pruned_dead = false;
    in_flight.retain(|(entry_epoch, weak, ticket)| {
        if weak.strong_count() == 0 {
            pruned_dead = true;
            return false;
        }
        if *ticket == 0 {
            return false;
        }
        if max_epoch.is_some_and(|limit| *entry_epoch > limit) {
            return true;
        }
        let ptr = weak.as_ptr();
        if let Some(existing) = targets
            .iter_mut()
            .find(|t| std::ptr::eq(Arc::as_ptr(&t.reaper), ptr))
        {
            existing.min_ticket = existing.min_ticket.min(*ticket);
            existing.required_ticket = existing.required_ticket.max(*ticket);
            return true;
        }
        let Some(reaper) = weak.upgrade() else {
            pruned_dead = true;
            return false;
        };
        targets.push(QueuePollTarget {
            reaper,
            min_ticket: *ticket,
            required_ticket: *ticket,
        });
        true
    });
    if pruned_dead {
        fence(Ordering::Acquire);
    }
    targets
}

/// Prune dead `Weak` entries, `ticket == 0` entries, and entries with `ticket <= completed` for
/// any polled queue in a single pass.
fn prune_in_flight_by_watermarks(
    in_flight: &mut Vec<(u64, Weak<ScratchBufferReaper>, u64)>,
    watermarks: &[(Arc<ScratchBufferReaper>, u64)],
) {
    let mut pruned_dead = false;
    in_flight.retain(|(_, weak, ticket)| {
        if weak.strong_count() == 0 {
            pruned_dead = true;
            return false;
        }
        if *ticket == 0 {
            return false;
        }
        let ptr = weak.as_ptr();
        !watermarks.iter().any(|(reaper, completed)| {
            std::ptr::eq(Arc::as_ptr(reaper), ptr) && *ticket <= *completed
        })
    });
    if pruned_dead {
        fence(Ordering::Acquire);
    }
}

/// Release `epoch` from `active`, push `(epoch, reaper, ticket)` when `ticket > 0`, query each
/// distinct previously in-flight queue at most once outside `epochs`, and prune completed entries
/// in one pass.
pub(super) fn transition_epoch_to_submitted(
    timeline: &DeviceTimeline,
    epoch: u64,
    reaper: &Arc<ScratchBufferReaper>,
    ticket: u64,
) {
    let targets = {
        let mut epochs = timeline.epochs.lock().unwrap_or_else(|p| p.into_inner());
        release_active_epoch(&mut epochs, epoch);
        let targets = collect_poll_targets(&mut epochs.in_flight, None);
        if ticket > 0 {
            epochs
                .in_flight
                .push((epoch, Arc::downgrade(reaper), ticket));
        }
        targets
    };
    if targets.is_empty() {
        return;
    }
    let mut watermarks: Vec<(Arc<ScratchBufferReaper>, u64)> = Vec::new();
    for target in targets {
        if let Ok(completed) = target.reaper.completed_ticket()
            && completed >= target.min_ticket
        {
            watermarks.push((target.reaper, completed));
        }
    }
    if !watermarks.is_empty() {
        let mut epochs = timeline.epochs.lock().unwrap_or_else(|p| p.into_inner());
        prune_in_flight_by_watermarks(&mut epochs.in_flight, &watermarks);
    }
    drop(watermarks);
}

/// Non-blockingly check whether every command list active at or before `retire_epoch` has been
/// reset/dropped or submitted with a completed GPU ticket, querying each distinct live queue at
/// most once outside `epochs` and pruning completed entries in one pass.
pub(super) fn epoch_completed(timeline: &DeviceTimeline, retire_epoch: u64) -> Result<bool, ()> {
    if timeline.any_queue_failed() {
        return Err(());
    }
    if retire_epoch == 0 {
        return Ok(true);
    }
    let targets = {
        let mut epochs = timeline.epochs.lock().unwrap_or_else(|p| p.into_inner());
        if epochs
            .active
            .first_key_value()
            .is_some_and(|(&min_active, _)| min_active <= retire_epoch)
        {
            return Ok(false);
        }
        collect_poll_targets(&mut epochs.in_flight, Some(retire_epoch))
    };
    if targets.is_empty() {
        return if timeline.any_queue_failed() {
            Err(())
        } else {
            Ok(true)
        };
    }
    let mut watermarks: Vec<(Arc<ScratchBufferReaper>, u64)> = Vec::new();
    let mut all_completed = true;
    for target in targets {
        let completed = target.reaper.completed_ticket()?;
        if completed >= target.min_ticket {
            watermarks.push((target.reaper, completed));
        }
        if completed < target.required_ticket {
            all_completed = false;
            break;
        }
    }
    if !watermarks.is_empty() {
        let mut epochs = timeline.epochs.lock().unwrap_or_else(|p| p.into_inner());
        prune_in_flight_by_watermarks(&mut epochs.in_flight, &watermarks);
    }
    drop(watermarks);
    if timeline.any_queue_failed() {
        return Err(());
    }
    Ok(all_completed)
}
