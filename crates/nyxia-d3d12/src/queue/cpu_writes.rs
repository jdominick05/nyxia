//! How far one queue's CPU writes are: memory copies, query results, end-of-pipe values and
//! readbacks, which the completion worker does after the GPU work.
//!
//! A fence that the queue signals must not read as completed while such writes of earlier work
//! are still to be done, so a signal takes a [`WritesAhead`] with it.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Run once when the writes it was asked about are done.
type Watcher = (u64, Box<dyn FnOnce() + Send>);

/// Progress of one completion worker, counted in the queue's submission tickets.
#[derive(Default)]
pub(crate) struct CpuWrites {
    /// Last submission whose writes were handed to the worker.
    queued: AtomicU64,
    /// Writes of submissions up to here are done, or will never be done.
    done: AtomicU64,
    watchers: Mutex<Vec<Watcher>>,
    changed: Condvar,
}

impl CpuWrites {
    pub(super) fn queue(&self, ticket: u64) {
        self.queued.fetch_max(ticket, Ordering::AcqRel);
    }

    pub(super) fn finish(&self, ticket: u64) {
        let due = {
            let mut watchers = self.watchers.lock().unwrap_or_else(|p| p.into_inner());
            self.done.fetch_max(ticket, Ordering::AcqRel);
            let (due, later): (Vec<Watcher>, Vec<Watcher>) =
                watchers.drain(..).partition(|(at, _)| *at <= ticket);
            *watchers = later;
            self.changed.notify_all();
            due
        };
        for (_, watcher) in due {
            watcher();
        }
    }

    /// The writes handed to the worker and not done yet, if there are any.
    pub(super) fn outstanding(self: &Arc<Self>) -> Option<WritesAhead> {
        let ticket = self.queued.load(Ordering::Acquire);
        (self.done.load(Ordering::Acquire) < ticket).then(|| WritesAhead {
            writes: Arc::clone(self),
            ticket,
        })
    }
}

/// Ends every wait on a worker that stops for any reason, so that nothing waits forever.
pub(super) struct ReleaseOnExit(pub(super) Arc<CpuWrites>);

impl Drop for ReleaseOnExit {
    fn drop(&mut self) {
        self.0.finish(u64::MAX);
    }
}

/// The writes of one queue up to one submission.
#[derive(Clone)]
pub(crate) struct WritesAhead {
    writes: Arc<CpuWrites>,
    ticket: u64,
}

impl WritesAhead {
    pub(crate) fn is_done(&self) -> bool {
        self.writes.done.load(Ordering::Acquire) >= self.ticket
    }

    /// Run `watcher` when the writes are done: at once if they already are.
    pub(crate) fn when_done(&self, watcher: impl FnOnce() + Send + 'static) {
        let mut watchers = self
            .writes
            .watchers
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if self.is_done() {
            drop(watchers);
            watcher();
        } else {
            watchers.push((self.ticket, Box::new(watcher)));
        }
    }

    /// Block until the writes are done. `give_up` is asked between waits; `false` if it said yes.
    pub(crate) fn wait(&self, mut give_up: impl FnMut() -> bool) -> bool {
        let mut watchers = self
            .writes
            .watchers
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        while !self.is_done() {
            if give_up() {
                return false;
            }
            watchers = self
                .writes
                .changed
                .wait_timeout(watchers, Duration::from_millis(5))
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
        true
    }
}

/// What a queue knows about CPU writes that are not done: its own and those it waited for.
#[derive(Default)]
pub(super) struct QueueWrites {
    pub(super) own: Arc<CpuWrites>,
    waited: Mutex<Vec<WritesAhead>>,
}

impl QueueWrites {
    /// Writes of other queues that this queue has waited for. Its own come after them.
    pub(super) fn waited(&self) -> Vec<WritesAhead> {
        let mut waited = self.waited.lock().unwrap_or_else(|p| p.into_inner());
        waited.retain(|writes| !writes.is_done());
        waited.clone()
    }

    pub(super) fn inherit(&self, writes: Vec<WritesAhead>) {
        if !writes.is_empty() {
            let mut waited = self.waited.lock().unwrap_or_else(|p| p.into_inner());
            waited.retain(|writes| !writes.is_done());
            waited.extend(writes);
        }
    }

    /// Everything a signal made now has to wait for.
    pub(super) fn ahead(&self) -> Vec<WritesAhead> {
        let mut writes = self.waited();
        writes.extend(self.own.outstanding());
        writes
    }
}
