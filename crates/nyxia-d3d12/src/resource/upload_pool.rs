//! Std-only persistent bounded worker pool for pure-CPU Xbox texture upload preparation.
//!
//! Workers execute only CPU-side guest memory diffing and detiling jobs and never hold an
//! `Arc<UploadTracker>` or perform host calls. Staging, submission, and commit stay strictly on
//! the submit thread in original snapshot order.
//!
//! * **Lazy spawn.** No worker thread is spawned until a batch requests `worker_count > 1`.
//! * **Bounded.** Background workers grow lazily up to `worker_count - 1` (capped at
//!   `max_workers - 1` so background workers plus the submit thread never exceed `max_workers`).
//! * **Concurrent-caller safe.** Each [`UploadPreparePool::execute_batch`] call owns a per-batch
//!   completion state so concurrent callers share workers without a global batch lock.
//! * **Panic-isolated.** Jobs run inside `std::panic::catch_unwind`; panics populate only their
//!   own result slot via `on_panic` and never poison or deadlock the pool.
//! * **Inline fallback.** When `worker_count <= 1`, the pool is shutting down, or thread
//!   spawning fails, the submit thread executes remaining jobs inline.
//! * **Clean shutdown.** [`Drop`] signals shutdown, wakes workers, discards unstarted queued
//!   tasks, and joins every worker handle with a self-join guard.

use std::collections::VecDeque;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

type QueuedTask = Box<dyn FnOnce() + Send>;

struct PoolQueue {
    tasks: VecDeque<QueuedTask>,
    shutdown: bool,
}

struct Shared {
    queue: Mutex<PoolQueue>,
    work: Condvar,
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, PoolQueue> {
        self.queue.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn next_task(&self) -> Option<QueuedTask> {
        let mut q = self.lock();
        loop {
            if q.shutdown {
                return None;
            }
            if let Some(task) = q.tasks.pop_front() {
                return Some(task);
            }
            q = self.work.wait(q).unwrap_or_else(|p| p.into_inner());
        }
    }

    fn worker_loop(&self) {
        while let Some(task) = self.next_task() {
            task();
        }
    }
}

struct SlotState<J, O> {
    job: Option<J>,
    outcome: Option<O>,
}

struct BatchState<J, O, F, P> {
    /// Fixed-length per-index slots indexed via the atomic work-stealing cursor `next_idx`.
    /// Each slot is uniquely claimed by one worker, eliminating shared batch-mutex contention
    /// while requiring only `J: Send` and keeping every `J` dropped strictly on the submit thread.
    slots: Vec<Mutex<SlotState<J, O>>>,
    next_idx: AtomicUsize,
    remaining: AtomicUsize,
    done_lock: Mutex<()>,
    done: Condvar,
    run: F,
    on_panic: P,
}

struct SlotGuard<'a, J, O, F, P>
where
    F: Fn(&J) -> O,
    P: Fn(String) -> O,
{
    batch: &'a BatchState<J, O, F, P>,
    idx: usize,
    job: Option<J>,
    outcome: Option<O>,
}

impl<J, O, F, P> Drop for SlotGuard<'_, J, O, F, P>
where
    F: Fn(&J) -> O,
    P: Fn(String) -> O,
{
    fn drop(&mut self) {
        {
            let mut slot = self.batch.slots[self.idx]
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            slot.job = self.job.take();
            slot.outcome = self.outcome.take();
        }
        let prev = self.batch.remaining.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            // Brief lock prevents lost wakeups between submit thread's `remaining` check and
            // `Condvar::wait`.
            let _g = self
                .batch
                .done_lock
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            self.batch.done.notify_all();
        }
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_owned()
    }
}

impl<J, O, F, P> BatchState<J, O, F, P>
where
    F: Fn(&J) -> O,
    P: Fn(String) -> O,
{
    fn drain_pending(&self) {
        let job_count = self.slots.len();
        loop {
            let idx = self.next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= job_count {
                break;
            }
            let job = self.slots[idx]
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .job
                .take();
            let Some(job) = job else {
                continue;
            };
            let mut guard = SlotGuard {
                batch: self,
                idx,
                job: Some(job),
                outcome: None,
            };
            let run_result = {
                let job_ref = guard.job.as_ref().expect("job present while running");
                std::panic::catch_unwind(AssertUnwindSafe(|| (self.run)(job_ref)))
            };
            guard.outcome = match run_result {
                Ok(out) => Some(out),
                Err(payload) => {
                    let msg = panic_message(payload.as_ref());
                    std::panic::catch_unwind(AssertUnwindSafe(|| (self.on_panic)(msg))).ok()
                }
            };
            // Stores `job` and `outcome` back into `slots[idx]` and decrements `remaining`
            // (notifying on the final slot), ensuring workers never drop `J` even across panics.
            drop(guard);
        }
    }

    fn wait_and_take_results(&self) -> Vec<O> {
        if self.remaining.load(Ordering::Acquire) > 0 {
            let mut g = self.done_lock.lock().unwrap_or_else(|p| p.into_inner());
            while self.remaining.load(Ordering::Acquire) > 0 {
                g = self.done.wait(g).unwrap_or_else(|p| p.into_inner());
            }
        }
        let mut returned_jobs = Vec::with_capacity(self.slots.len());
        let mut raw_outcomes = Vec::with_capacity(self.slots.len());
        for cell in &self.slots {
            let mut slot = cell.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(job) = slot.job.take() {
                returned_jobs.push(job);
            }
            raw_outcomes.push(slot.outcome.take());
        }
        // Drop every owned job strictly on the submit thread outside any lock and in original
        // snapshot order.
        drop(returned_jobs);
        raw_outcomes
            .into_iter()
            .map(|outcome| {
                outcome
                    .unwrap_or_else(|| (self.on_panic)("upload prepare slot left empty".to_owned()))
            })
            .collect()
    }
}

/// One piece of work that a worker does beside its caller.
struct Beside<T> {
    /// Taken by whoever starts it.
    task: Mutex<Option<Box<dyn FnOnce() -> T + Send>>>,
    result: Mutex<Option<std::thread::Result<T>>>,
    done: Condvar,
}

impl<T> Beside<T> {
    /// Run the work unless somebody else has started it.
    fn run(&self) {
        let task = self.task.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(task) = task {
            // What the work owns is dropped before the caller can see the result.
            let result = std::panic::catch_unwind(AssertUnwindSafe(task));
            *self.result.lock().unwrap_or_else(|p| p.into_inner()) = Some(result);
            self.done.notify_all();
        }
    }

    fn wait(&self) -> std::thread::Result<T> {
        let mut result = self.result.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            match result.take() {
                Some(result) => return result,
                None => result = self.done.wait(result).unwrap_or_else(|p| p.into_inner()),
            }
        }
    }
}

/// Persistent bounded worker pool owned by `UploadTracker` for pure-CPU upload preparation.
pub(crate) struct UploadPreparePool {
    shared: Arc<Shared>,
    max_workers: usize,
    max_background_workers: usize,
    spawned_count: AtomicUsize,
    shutdown: AtomicBool,
    workers: Mutex<Vec<JoinHandle<()>>>,
    #[cfg(test)]
    force_spawn_failure: AtomicBool,
}

impl UploadPreparePool {
    /// Create a pool capped at `max_workers` total executing threads (submit thread + background
    /// workers). No worker thread is spawned until a qualifying batch arrives.
    pub(crate) fn new(max_workers: usize) -> Self {
        let capped = max_workers.max(1);
        Self {
            shared: Arc::new(Shared {
                queue: Mutex::new(PoolQueue {
                    tasks: VecDeque::new(),
                    shutdown: false,
                }),
                work: Condvar::new(),
            }),
            max_workers: capped,
            max_background_workers: capped.saturating_sub(1),
            spawned_count: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            workers: Mutex::new(Vec::new()),
            #[cfg(test)]
            force_spawn_failure: AtomicBool::new(false),
        }
    }

    /// Most threads one batch runs on, the submit thread included.
    pub(crate) fn max_workers(&self) -> usize {
        self.max_workers
    }

    /// Execute `jobs` synchronously across up to `worker_count` threads (including the submit
    /// thread) and return outcomes in the exact input order, charging the calling thread's
    /// uncategorized batch time (including waiting on workers) to `category`.
    pub(crate) fn execute_batch<J, O, F, P>(
        &self,
        jobs: Vec<J>,
        worker_count: usize,
        category: crate::frame_cost::Category,
        run: F,
        on_panic: P,
    ) -> Vec<O>
    where
        J: Send + 'static,
        O: Send + 'static,
        F: Fn(&J) -> O + Send + Sync + 'static,
        P: Fn(String) -> O + Send + Sync + 'static,
    {
        let job_count = jobs.len();
        if job_count == 0 {
            return Vec::new();
        }
        // Jobs run on this thread keep their own categories; the rest, waiting included, is this.
        let _cost = crate::frame_cost::scope(category);
        let effective_workers = worker_count.min(self.max_workers).min(job_count).max(1);
        if effective_workers <= 1 || self.shutdown.load(Ordering::Acquire) {
            return jobs
                .into_iter()
                .map(|job| {
                    let out = match std::panic::catch_unwind(AssertUnwindSafe(|| run(&job))) {
                        Ok(out) => out,
                        Err(payload) => on_panic(panic_message(payload.as_ref())),
                    };
                    drop(job);
                    out
                })
                .collect();
        }

        let desired_bg = effective_workers.saturating_sub(1);
        self.ensure_workers(desired_bg);
        let bg_workers = self.spawned_count.load(Ordering::Acquire).min(desired_bg);

        let slots: Vec<Mutex<SlotState<J, O>>> = jobs
            .into_iter()
            .map(|job| {
                Mutex::new(SlotState {
                    job: Some(job),
                    outcome: None,
                })
            })
            .collect();
        let batch = Arc::new(BatchState {
            slots,
            next_idx: AtomicUsize::new(0),
            remaining: AtomicUsize::new(job_count),
            done_lock: Mutex::new(()),
            done: Condvar::new(),
            run,
            on_panic,
        });

        if bg_workers > 0 {
            let enqueued = {
                let mut q = self.shared.lock();
                if q.shutdown {
                    false
                } else {
                    for _ in 0..bg_workers {
                        let task_batch = Arc::clone(&batch);
                        q.tasks.push_back(Box::new(move || {
                            task_batch.drain_pending();
                        }));
                    }
                    true
                }
            };
            if enqueued {
                if bg_workers == 1 {
                    self.shared.work.notify_one();
                } else {
                    self.shared.work.notify_all();
                }
            }
        }

        // Submit thread participates in draining the batch, guaranteeing forward progress even if
        // background worker spawning fails or shutdown races with enqueue.
        batch.drain_pending();
        batch.wait_and_take_results()
    }

    /// Run `there` on a worker while this thread runs `here`; returns when both are done. Work
    /// that no worker has started by then runs on this thread, so this never waits for a busy
    /// pool. A panic of either goes on here, after both have ended. The wait is charged to
    /// `category`.
    pub(crate) fn beside<T, H>(
        &self,
        category: crate::frame_cost::Category,
        there: impl FnOnce() -> T + Send + 'static,
        here: impl FnOnce() -> H,
    ) -> (T, H)
    where
        T: Send + 'static,
    {
        let work = Arc::new(Beside {
            task: Mutex::new(Some(Box::new(there))),
            result: Mutex::new(None),
            done: Condvar::new(),
        });
        self.ensure_workers(1);
        if self.spawned_count.load(Ordering::Acquire) > 0 {
            let queued = Arc::clone(&work);
            let mut queue = self.shared.lock();
            if !queue.shutdown {
                queue.tasks.push_back(Box::new(move || queued.run()));
                drop(queue);
                self.shared.work.notify_one();
            }
        }
        let here = std::panic::catch_unwind(AssertUnwindSafe(here));
        let _cost = crate::frame_cost::scope(category);
        work.run();
        let there = work.wait();
        match (there, here) {
            (Ok(there), Ok(here)) => (there, here),
            (Err(payload), _) | (_, Err(payload)) => std::panic::resume_unwind(payload),
        }
    }

    fn ensure_workers(&self, desired_bg: usize) {
        let capped = desired_bg.min(self.max_background_workers);
        if capped == 0 || self.shutdown.load(Ordering::Acquire) {
            return;
        }
        if self.spawned_count.load(Ordering::Acquire) >= capped {
            return;
        }
        let mut workers = self.workers.lock().unwrap_or_else(|p| p.into_inner());
        if self.shared.lock().shutdown {
            return;
        }
        #[cfg(test)]
        if self.force_spawn_failure.load(Ordering::Acquire) {
            return;
        }
        while workers.len() < capped {
            let idx = workers.len();
            let shared = Arc::clone(&self.shared);
            match std::thread::Builder::new()
                .name(format!("nyxia-upload-prep-{idx}"))
                .spawn(move || shared.worker_loop())
            {
                Ok(handle) => workers.push(handle),
                Err(_) => break,
            }
        }
        self.spawned_count.store(workers.len(), Ordering::Release);
    }

    /// Signal shutdown, discard unstarted queued tasks, and join every worker handle. Idempotent
    /// and safe to call from a worker thread (self-join guard).
    pub(crate) fn shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
        let discarded = {
            let mut q = self.shared.lock();
            q.shutdown = true;
            std::mem::take(&mut q.tasks)
        };
        self.shared.work.notify_all();
        drop(discarded);

        let handles = std::mem::take(&mut *self.workers.lock().unwrap_or_else(|p| p.into_inner()));
        self.spawned_count.store(0, Ordering::Release);
        let current = std::thread::current().id();
        for handle in handles {
            if handle.thread().id() != current {
                let _ = handle.join();
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn spawned_workers(&self) -> usize {
        self.workers.lock().unwrap_or_else(|p| p.into_inner()).len()
    }

    #[cfg(test)]
    pub(crate) fn queue_len(&self) -> usize {
        self.shared.lock().tasks.len()
    }
}

impl Drop for UploadPreparePool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame_cost::Category;
    use std::collections::HashSet;
    use std::sync::Barrier;
    use std::thread::ThreadId;
    use std::time::Duration;

    #[test]
    fn work_beside_the_caller_runs_at_the_same_time() {
        let pool = UploadPreparePool::new(2);
        // Each side waits for the other, so neither can run after the other.
        let both = Arc::new(Barrier::new(2));
        let there = Arc::clone(&both);
        for _ in 0..3 {
            let there = Arc::clone(&there);
            let (thread, here) = pool.beside(
                Category::Upload,
                move || {
                    there.wait();
                    std::thread::current().id()
                },
                || both.wait().is_leader(),
            );
            assert_ne!(thread, std::thread::current().id());
            let _ = here;
        }
        assert_eq!(pool.spawned_workers(), 1);
    }

    #[test]
    fn work_that_no_worker_takes_runs_on_the_caller() {
        let me = std::thread::current().id();
        let run = |pool: &UploadPreparePool| {
            pool.beside(Category::Upload, || std::thread::current().id(), || 7)
        };
        let alone = UploadPreparePool::new(1);
        assert_eq!(run(&alone), (me, 7));
        let closed = UploadPreparePool::new(2);
        closed.shutdown();
        assert_eq!(run(&closed), (me, 7));

        // The only worker is held until the caller is done.
        let busy = UploadPreparePool::new(2);
        let (release, held) = std::sync::mpsc::channel::<()>();
        let (started, running) = std::sync::mpsc::channel::<()>();
        busy.ensure_workers(1);
        busy.shared.lock().tasks.push_back(Box::new(move || {
            started.send(()).expect("test waits");
            let _ = held.recv();
        }));
        busy.shared.work.notify_one();
        running.recv().expect("worker runs");
        assert_eq!(run(&busy), (me, 7));
        drop(release);
    }

    #[test]
    fn a_panic_on_either_side_goes_on_after_both_have_ended() {
        let pool = UploadPreparePool::new(2);
        let ended = Arc::new(AtomicBool::new(false));
        let there = Arc::clone(&ended);
        let panicked = std::panic::catch_unwind(AssertUnwindSafe(|| {
            pool.beside(
                Category::Upload,
                move || {
                    std::thread::sleep(Duration::from_millis(20));
                    there.store(true, Ordering::SeqCst);
                },
                || panic!("here"),
            )
        }));
        assert!(panicked.is_err() && ended.load(Ordering::SeqCst));
        let panicked = std::panic::catch_unwind(AssertUnwindSafe(|| {
            pool.beside(Category::Upload, || panic!("there"), || ())
        }));
        assert!(panicked.is_err());
        // The worker goes on.
        assert_eq!(pool.beside(Category::Upload, || 1, || 2), (1, 2));
    }

    #[test]
    fn no_spawn_when_empty_or_single_worker_then_lazy_bounded_reuse() {
        let pool = UploadPreparePool::new(4);
        assert_eq!(pool.spawned_workers(), 0);

        let empty: Vec<u32> =
            pool.execute_batch(Vec::new(), 4, Category::TexturePrepare, |x: &u32| *x, |_| 0);
        assert!(empty.is_empty());
        assert_eq!(pool.spawned_workers(), 0);

        let inline = pool.execute_batch(
            vec![10u32, 20, 30],
            1,
            Category::TexturePrepare,
            |x| x * 2,
            |_| 0,
        );
        assert_eq!(inline, vec![20, 40, 60]);
        assert_eq!(pool.spawned_workers(), 0, "worker_count <= 1 stays inline");

        // Request 2 workers -> 1 background worker + submit thread.
        let batch1 = pool.execute_batch(
            (0..8u32).collect(),
            2,
            Category::TexturePrepare,
            |x| x + 1,
            |_| 0,
        );
        assert_eq!(batch1, (1..=8u32).collect::<Vec<_>>());
        assert_eq!(pool.spawned_workers(), 1);

        // Request 16 workers -> capped at max_workers - 1 = 3 background workers.
        let batch2 = pool.execute_batch(
            (0..16u32).collect(),
            16,
            Category::TexturePrepare,
            |x| x * 3,
            |_| 0,
        );
        assert_eq!(batch2, (0..16u32).map(|x| x * 3).collect::<Vec<_>>());
        assert_eq!(pool.spawned_workers(), 3);

        // Reusing the pool must not spawn extra threads.
        let seen_threads = Arc::new(Mutex::new(HashSet::<ThreadId>::new()));
        let seen_ref = Arc::clone(&seen_threads);
        let batch3 = pool.execute_batch(
            (0..32u32).collect(),
            4,
            Category::TexturePrepare,
            move |x| {
                seen_ref.lock().unwrap().insert(std::thread::current().id());
                x + 100
            },
            |_| 0,
        );
        assert_eq!(batch3, (100..132u32).collect::<Vec<_>>());
        assert_eq!(pool.spawned_workers(), 3);
        assert!(seen_threads.lock().unwrap().len() <= 4);
    }

    #[test]
    fn deterministic_ordering_across_repeated_batches_with_variable_work() {
        let pool = UploadPreparePool::new(4);
        for round in 0..5u32 {
            let jobs: Vec<u32> = (0..12u32).map(|i| round * 100 + i).collect();
            let expected: Vec<u32> = jobs.iter().map(|v| v * 7 + 3).collect();
            let actual = pool.execute_batch(
                jobs,
                4,
                Category::TexturePrepare,
                |v| {
                    // Invert completion timing so early indices finish after late indices.
                    let delay_ms = u64::from(11 - (*v % 12)) * 2;
                    std::thread::sleep(Duration::from_millis(delay_ms));
                    v * 7 + 3
                },
                |_| u32::MAX,
            );
            assert_eq!(actual, expected, "round {round} must preserve input order");
        }
        assert_eq!(pool.spawned_workers(), 3);
    }

    #[test]
    fn panic_is_isolated_to_its_slot_and_pool_stays_usable() {
        let pool = UploadPreparePool::new(4);
        let out = pool.execute_batch(
            vec![1u32, 2, 3, 4, 5, 6],
            4,
            Category::TexturePrepare,
            |v| {
                assert!(*v != 3, "boom-3");
                if *v == 5 {
                    panic!("{}", "boom-5");
                }
                Ok(*v * 10)
            },
            Err,
        );
        assert_eq!(
            out,
            vec![
                Ok(10),
                Ok(20),
                Err("boom-3".to_owned()),
                Ok(40),
                Err("boom-5".to_owned()),
                Ok(60),
            ]
        );

        // Pool must still accept and complete subsequent batches cleanly.
        let follow_up = pool.execute_batch(
            vec![7u32, 8, 9, 10],
            4,
            Category::TexturePrepare,
            |v| Ok(*v + 1),
            Err,
        );
        assert_eq!(follow_up, vec![Ok(8), Ok(9), Ok(10), Ok(11)]);

        // Inline path also isolates panics identically.
        let inline_out = pool.execute_batch(
            vec![1u32, 2],
            1,
            Category::TexturePrepare,
            |v| {
                assert!(*v != 2, "inline-boom");
                Ok(*v)
            },
            Err,
        );
        assert_eq!(inline_out, vec![Ok(1), Err("inline-boom".to_owned())]);
    }

    #[test]
    fn concurrent_callers_share_pool_without_deadlock_or_crosstalk() {
        let pool = Arc::new(UploadPreparePool::new(4));
        let start = Arc::new(Barrier::new(3));
        let handles: Vec<_> = (0..3u32)
            .map(|caller| {
                let pool = Arc::clone(&pool);
                let start = Arc::clone(&start);
                std::thread::spawn(move || {
                    start.wait();
                    for iter in 0..4u32 {
                        let base = caller * 1000 + iter * 100;
                        let jobs: Vec<u32> = (0..8u32).map(|i| base + i).collect();
                        let expected: Vec<u32> = jobs.iter().map(|v| v + 5).collect();
                        let out = pool.execute_batch(
                            jobs,
                            4,
                            Category::TexturePrepare,
                            |v| {
                                std::thread::sleep(Duration::from_millis(1));
                                v + 5
                            },
                            |_| u32::MAX,
                        );
                        assert_eq!(out, expected);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("caller thread completed");
        }
        assert_eq!(pool.queue_len(), 0);
        assert!(pool.spawned_workers() <= 3);
    }

    #[test]
    fn spawn_failure_falls_back_inline_without_deadlock_or_stale_tasks() {
        let pool = UploadPreparePool::new(4);
        pool.force_spawn_failure.store(true, Ordering::Release);
        let out = pool.execute_batch(
            vec![1u32, 2, 3, 4],
            4,
            Category::TexturePrepare,
            |v| v * v,
            |_| 0,
        );
        assert_eq!(out, vec![1, 4, 9, 16]);
        assert_eq!(pool.spawned_workers(), 0);
        assert_eq!(pool.queue_len(), 0);
    }

    #[test]
    fn shutdown_joins_all_workers_is_idempotent_and_falls_back_inline() {
        let pool = UploadPreparePool::new(4);
        let out = pool.execute_batch(
            vec![1u32, 2, 3, 4],
            4,
            Category::TexturePrepare,
            |v| v + 1,
            |_| 0,
        );
        assert_eq!(out, vec![2, 3, 4, 5]);
        assert_eq!(pool.spawned_workers(), 3);

        // Grab weak reference to verify `Shared` is released once workers exit and pool drops.
        let weak_shared = Arc::downgrade(&pool.shared);
        pool.shutdown();
        assert_eq!(pool.spawned_workers(), 0);
        assert_eq!(pool.queue_len(), 0);
        pool.shutdown(); // idempotent

        // Batches after shutdown still succeed inline without spawning.
        let after = pool.execute_batch(
            vec![5u32, 6, 7],
            4,
            Category::TexturePrepare,
            |v| v * 2,
            |_| 0,
        );
        assert_eq!(after, vec![10, 12, 14]);
        assert_eq!(pool.spawned_workers(), 0);

        drop(pool);
        assert!(
            weak_shared.upgrade().is_none(),
            "all workers exited and released shared pool state"
        );
    }

    #[test]
    fn jobs_always_drop_on_submit_thread_even_when_run_or_on_panic_panics() {
        struct DropTrackedJob {
            id: u32,
            drops: Arc<Mutex<Vec<(u32, ThreadId)>>>,
        }
        impl Drop for DropTrackedJob {
            fn drop(&mut self) {
                self.drops
                    .lock()
                    .unwrap()
                    .push((self.id, std::thread::current().id()));
            }
        }

        let submit_tid = std::thread::current().id();
        let pool = UploadPreparePool::new(4);

        // 1) Normal jobs + panicking job: workers run jobs, but ALL drops happen on submit thread
        // in original snapshot order.
        let drops = Arc::new(Mutex::new(Vec::new()));
        let run_threads = Arc::new(Mutex::new(HashSet::new()));
        let run_threads_ref = Arc::clone(&run_threads);
        let jobs: Vec<DropTrackedJob> = (0..12u32)
            .map(|id| DropTrackedJob {
                id,
                drops: Arc::clone(&drops),
            })
            .collect();
        let out = pool.execute_batch(
            jobs,
            4,
            Category::TexturePrepare,
            move |job| {
                run_threads_ref
                    .lock()
                    .unwrap()
                    .insert(std::thread::current().id());
                std::thread::sleep(Duration::from_millis(2));
                assert!(job.id != 4, "job-4-panic");
                Ok(job.id * 2)
            },
            Err,
        );
        assert!(
            run_threads.lock().unwrap().iter().any(|&t| t != submit_tid),
            "at least one job must execute on a background worker thread"
        );
        assert_eq!(out[4], Err("job-4-panic".to_owned()));
        let recorded = drops.lock().unwrap().clone();
        assert_eq!(recorded.len(), 12);
        assert_eq!(
            recorded.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            (0..12u32).collect::<Vec<_>>(),
            "jobs drop in deterministic snapshot order"
        );
        assert!(
            recorded.iter().all(|(_, tid)| *tid == submit_tid),
            "worker threads must never drop jobs"
        );

        // 2) Even if `on_panic` panics on a worker, completion still notifies without hanging and
        // every job still drops strictly on the submit thread.
        let drops2 = Arc::new(Mutex::new(Vec::new()));
        let jobs2: Vec<DropTrackedJob> = (0..8u32)
            .map(|id| DropTrackedJob {
                id,
                drops: Arc::clone(&drops2),
            })
            .collect();
        let panicked = std::panic::catch_unwind(AssertUnwindSafe(|| {
            pool.execute_batch(
                jobs2,
                4,
                Category::TexturePrepare,
                |job| {
                    std::thread::sleep(Duration::from_millis(2));
                    assert!(job.id != 2, "job-2-panic");
                    job.id
                },
                |msg| panic!("on_panic failed for {msg}"),
            )
        }));
        assert!(panicked.is_err());
        let recorded2 = drops2.lock().unwrap().clone();
        assert_eq!(recorded2.len(), 8);
        assert!(
            recorded2.iter().all(|(_, tid)| *tid == submit_tid),
            "jobs must still drop on submit thread when on_panic panics"
        );

        // Pool remains healthy for subsequent batches.
        let follow = pool.execute_batch(
            vec![1u32, 2, 3, 4],
            4,
            Category::TexturePrepare,
            |v| v + 10,
            |_| 0,
        );
        assert_eq!(follow, vec![11, 12, 13, 14]);
    }
}
