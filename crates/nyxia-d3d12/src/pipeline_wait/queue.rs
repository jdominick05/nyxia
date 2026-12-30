//! The compiles that wait for a thread. No more than so many threads exist
//! ([`admission::compile_threads`]); they end when there is nothing left to take.
//!
//! Small and large compiles have threads of their own, so that large ones waiting for their turn
//! hold up no small one. A thread that is free takes the first compile that a thread waits for,
//! and only if there is none the oldest.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};

use gantry_host_api::{GpuError, GpuResult};

use super::jobs::{Job, Key};
use super::{COMPILE_STACK_BYTES, admission};

/// Whether the host of a compile has been closed.
pub(super) type HostRevoked = Arc<dyn Fn() -> bool + Send + Sync>;

/// A compile that has no thread yet.
pub(super) struct Queued {
    pub(super) key: Key,
    pub(super) job: Arc<Job>,
    pub(super) compile: Box<dyn FnOnce() -> GpuResult<()> + Send>,
    pub(super) host_revoked: Option<HostRevoked>,
}

impl Queued {
    /// End it without a compile. What it holds goes first: `drain` may then take the device down.
    pub(super) fn refuse(self, error: GpuError) {
        let Self {
            key,
            job,
            compile,
            host_revoked,
        } = self;
        drop((compile, host_revoked));
        job.finish(key, Err(error), None);
    }
}

#[derive(Default)]
struct Lane {
    waiting: VecDeque<Queued>,
    threads: usize,
}

impl Lane {
    fn take_next(&mut self) -> Option<Queued> {
        let wanted = self
            .waiting
            .iter()
            .position(|queued| queued.job.is_wanted());
        self.waiting.remove(wanted.unwrap_or(0))
    }
}

#[derive(Default)]
struct Queue {
    small: Lane,
    large: Lane,
}

impl Queue {
    fn lanes(&mut self) -> [&mut Lane; 2] {
        [&mut self.small, &mut self.large]
    }
}

/// Taken after `JOBS` and after the admission gate, and before neither.
static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);

fn queue() -> MutexGuard<'static, Option<Queue>> {
    QUEUE.lock().unwrap_or_else(|p| p.into_inner())
}

fn with<R>(f: impl FnOnce(&mut Queue) -> R) -> R {
    f(queue().get_or_insert_with(Queue::default))
}

/// Queue a compile, and start a thread for it if there may be one more. `false` if no thread of
/// its kind exists and none could be started: the caller then compiles itself.
pub(super) fn push(large: bool, queued: Queued) -> bool {
    let (small_limit, large_limit) = admission::compile_threads();
    with(|queue| {
        let (lane, limit) = if large {
            (&mut queue.large, large_limit)
        } else {
            (&mut queue.small, small_limit)
        };
        lane.waiting.push_back(queued);
        if lane.threads >= limit {
            return true;
        }
        let worker = if large { work_large } else { work_small };
        // The thread takes nothing before this lock is released.
        if std::thread::Builder::new()
            .name("nyxia-pso-compile".into())
            .stack_size(COMPILE_STACK_BYTES)
            .spawn(worker)
            .is_ok()
        {
            lane.threads += 1;
        } else if lane.threads == 0 {
            lane.waiting.pop_back();
            return false;
        }
        true
    })
}

fn work_small() {
    loop {
        let next = with(|queue| {
            let next = queue.small.take_next();
            if next.is_none() {
                queue.small.threads -= 1;
            }
            next
        });
        match next {
            Some(queued) => Job::run(queued, None),
            None => return,
        }
    }
}

fn work_large() {
    loop {
        let done = with(|queue| {
            let empty = queue.large.waiting.is_empty();
            if empty {
                queue.large.threads -= 1;
            }
            empty
        });
        if done {
            return;
        }
        // The turn first, then the compile: what is waited for by then goes first.
        let Some(slot) = admission::enter(|| with(|queue| queue.large.waiting.is_empty())) else {
            continue;
        };
        if let Some(queued) = with(|queue| queue.large.take_next()) {
            Job::run(queued, Some(slot));
        }
    }
}

/// Take the queued compiles that `remove` picks. The caller ends them.
pub(super) fn take(remove: impl Fn(&Queued) -> bool) -> Vec<Queued> {
    with(|queue| {
        let mut taken = Vec::new();
        for lane in queue.lanes() {
            let (out, kept): (VecDeque<_>, VecDeque<_>) = std::mem::take(&mut lane.waiting)
                .into_iter()
                .partition(&remove);
            lane.waiting = kept;
            taken.extend(out);
        }
        taken
    })
}

/// The queued compiles that a closed host would end, to be asked outside the lock.
pub(super) fn revocable() -> Vec<(Arc<Job>, HostRevoked)> {
    with(|queue| {
        queue
            .lanes()
            .into_iter()
            .flat_map(|lane| lane.waiting.iter())
            .filter_map(|queued| {
                let check = queued.host_revoked.as_ref()?;
                Some((Arc::clone(&queued.job), Arc::clone(check)))
            })
            .collect()
    })
}
