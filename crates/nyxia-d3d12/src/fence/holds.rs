//! Fence values that a queue signalled and the guest must not see yet.
//!
//! The GPU reaches a signalled value when its own work is done, but the CPU writes of that work
//! come later. Until they are done, every way of reading the fence shows at most the values
//! signalled before. The host fence itself is not held back, so `Queue::Wait` is as before.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::queue::WritesAhead;

struct Hold {
    value: u64,
    writes: Vec<WritesAhead>,
}

#[derive(Default)]
struct Held {
    /// What the guest may see while `pending` is not empty.
    released: u64,
    /// Signals in the order they were made.
    pending: VecDeque<Hold>,
}

impl Held {
    fn release_done(&mut self) {
        while self
            .pending
            .front()
            .is_some_and(|hold| hold.writes.iter().all(WritesAhead::is_done))
        {
            if let Some(hold) = self.pending.pop_front() {
                self.released = self.released.max(hold.value);
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Holds {
    /// Spares every read of a fence without holds the lock.
    any: AtomicBool,
    held: Mutex<Held>,
}

impl Holds {
    fn held(&self) -> std::sync::MutexGuard<'_, Held> {
        self.held.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// A signal of `value` is about to be made and has to wait for `writes`. `signalled` is the
    /// highest value signalled before it. A signal with no writes of its own still queues behind
    /// an earlier held one.
    pub(super) fn add(&self, value: u64, writes: Vec<WritesAhead>, signalled: u64) {
        if writes.is_empty() && !self.any.load(Ordering::Acquire) {
            return;
        }
        let mut held = self.held();
        held.release_done();
        if held.pending.is_empty() {
            if writes.is_empty() || value <= signalled {
                return;
            }
            held.released = signalled;
        }
        held.pending.push_back(Hold { value, writes });
        self.any.store(true, Ordering::Release);
    }

    /// What the guest may see of a fence whose host value is `reached`. Read the host value first.
    pub(super) fn visible(&self, reached: u64) -> u64 {
        if !self.any.load(Ordering::Acquire) {
            return reached;
        }
        let mut held = self.held();
        held.release_done();
        if held.pending.is_empty() {
            self.any.store(false, Ordering::Release);
            reached
        } else {
            reached.min(held.released)
        }
    }

    /// The writes that stand between the guest and `value`: a queue that waits for `value`
    /// inherits them.
    pub(super) fn writes_before(&self, value: u64) -> Vec<WritesAhead> {
        if !self.any.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut held = self.held();
        held.release_done();
        if value <= held.released {
            return Vec::new();
        }
        let mut writes = Vec::new();
        for hold in &held.pending {
            writes.extend(hold.writes.iter().filter(|w| !w.is_done()).cloned());
            if hold.value >= value {
                break;
            }
        }
        writes
    }
}
