//! Compiles that run on their own threads, so that the thread that needs one can stop waiting.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, Weak};
use std::time::{Duration, Instant};

use gantry_host_api::pipeline::PrimitiveTopology;
use gantry_host_api::{GpuError, GpuResult, HostGpu};

use super::budget::BUDGET;
use super::queue::{self, HostRevoked, Queued};
use super::{COMPILING, COUNTERS, Interval, REPORTED_SLOW_COMPILE, admission, stale};

/// A template's monotonic identity, and the variant of it where it has several.
pub(crate) type Key = (u64, Option<PrimitiveTopology>);

/// How a wait ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Waited {
    /// The compile finished, well or not.
    Ready(GpuResult<()>),
    /// Still compiling. `first` the one time that says so.
    Left { first: bool },
}

#[derive(Default)]
struct State {
    result: Option<GpuResult<()>>,
    given_up: bool,
}

/// One compile under way.
pub(crate) struct Job {
    state: Mutex<State>,
    done: Condvar,
    /// When the compile began; unset while it waits for a thread.
    began: OnceLock<Instant>,
    /// Threads waiting for it now.
    waiters: AtomicUsize,
    stage: &'static str,
    digest: [u8; 32],
    device: u64,
    cancelled: AtomicBool,
}

/// What a compile is for.
pub(crate) struct Request {
    pub(crate) key: Key,
    /// The device it compiles on, for [`drain`].
    pub(crate) device: u64,
    pub(crate) stage: &'static str,
    pub(crate) digest: [u8; 32],
    /// A large one takes its turn; a small one starts at once.
    pub(crate) heavy: bool,
}

static ANY_JOB: AtomicBool = AtomicBool::new(false);

/// Whether any background compile has been asked for in this process (`Acquire` paired with
/// `Release` in [`start_with_revoke_check`]). Lets `Dispatch` skip locking when none ever was.
pub(crate) fn any_background_compile() -> bool {
    ANY_JOB.load(Ordering::Acquire)
}

impl Job {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub(crate) fn stage(&self) -> &'static str {
        self.stage
    }

    pub(crate) fn shader(&self) -> String {
        crate::pipeline_lead_time::format_digest_prefix_16(&self.digest)
    }

    /// How the compile ended, if it has.
    pub(crate) fn result(&self) -> Option<GpuResult<()>> {
        self.lock().result
    }

    /// Wait up to `timeout` for the job to publish its result (bounded wakeup for tests).
    #[cfg(test)]
    pub(crate) fn wait_done_timeout(&self, timeout: Duration) -> Option<GpuResult<()>> {
        self.wait_until(self.lock(), Instant::now() + timeout)
            .result
    }

    /// How long the compile has run; nothing while it waits for a thread.
    pub(crate) fn age(&self) -> Duration {
        self.began.get().map_or(Duration::ZERO, Instant::elapsed)
    }

    fn wait_until<'a>(
        &self,
        mut state: MutexGuard<'a, State>,
        until: Instant,
    ) -> MutexGuard<'a, State> {
        while state.result.is_none() {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            state = self
                .done
                .wait_timeout(state, left)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
        state
    }

    /// Wait within the present interval's limit, without giving up on it.
    pub(crate) fn wait_quietly(&self, interval: &Interval) -> Option<GpuResult<()>> {
        let state = self.lock();
        if state.result.is_some() || state.given_up {
            return state.result;
        }
        drop(state);
        let _wanted = self.wanted();
        let from = Instant::now();
        let until = BUDGET
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .until(interval, from);
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::PipelineWait);
        let result = self.wait_until(self.lock(), until).result;
        BUDGET
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .charge(interval, from, Instant::now());
        result
    }

    /// Wait within the present interval's limit, and past it give up.
    pub(crate) fn wait(&self, interval: &Interval) -> Waited {
        {
            let state = self.lock();
            if let Some(result) = state.result {
                return Waited::Ready(result);
            }
            if state.given_up {
                return Waited::Left { first: false };
            }
        }
        match self.wait_quietly(interval) {
            Some(result) => Waited::Ready(result),
            None => {
                let mut state = self.lock();
                if let Some(result) = state.result {
                    Waited::Ready(result)
                } else {
                    Waited::Left {
                        first: !std::mem::replace(&mut state.given_up, true),
                    }
                }
            }
        }
    }

    /// Wait until the title has gone `ceiling` without a present, however long that takes: while
    /// other threads present, a longer wait harms nothing. The budget is not charged.
    pub(crate) fn wait_unless_stalled(
        &self,
        ceiling: Duration,
        since_present: impl Fn() -> Duration,
    ) -> Waited {
        let mut state = self.lock();
        if let Some(result) = state.result {
            return Waited::Ready(result);
        }
        if state.given_up {
            return Waited::Left { first: false };
        }
        let _wanted = self.wanted();
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::PipelineWait);
        while state.result.is_none() {
            let left = ceiling.saturating_sub(since_present());
            if left.is_zero() {
                break;
            }
            state = self.wait_until(state, Instant::now() + left);
        }
        match state.result {
            Some(result) => Waited::Ready(result),
            None => Waited::Left {
                first: !std::mem::replace(&mut state.given_up, true),
            },
        }
    }

    /// Record that a thread is waiting for `pipeline` only while this job has not yet finished,
    /// serialized with [`Self::finish`] under `self.state`.
    pub(crate) fn begin_wait_stale(
        &self,
        pipeline: u64,
        device: u64,
        host: Option<Weak<dyn HostGpu>>,
        writes: &stale::Writes,
    ) -> Option<stale::WaitGuard> {
        let state = self.lock();
        if state.result.is_some() {
            return None;
        }
        stale::begin_wait_for_host(pipeline, device, host, writes)
    }

    /// Record a left-out dispatch's writes, serialized with [`Self::finish`] under `self.state`.
    ///
    /// Both `finish` and `mark_left_out_stale` hold `self.state` across reading/writing
    /// `state.result` and updating `STALE` (lock order: `Recording` -> `Job::state` -> `STALE`,
    /// where `STALE` is a strict leaf). This eliminates cross-lock Store-Load reordering on
    /// x86-64 and ARM64:
    /// - If `mark_left_out_stale` acquires `self.state` first (`state.result == None`), it writes
    ///   `Phase::Compiling` to `STALE`/`ENTRIES` before releasing `self.state`, which
    ///   synchronizes-with `finish`'s acquisition of `self.state` so `stale::compiled` observes
    ///   the entry and transitions or drops it.
    /// - If `finish` acquires `self.state` first, `state.result` is `Some(result)` before unlock,
    ///   so `mark_left_out_stale` observes `Some(result)` and either marks directly in
    ///   `Phase::Compiled` (`Ok`) or leaves the map alone (`Err`) instead of stranding
    ///   `Phase::Compiling`.
    pub(crate) fn mark_left_out_stale(
        &self,
        pipeline: u64,
        device: u64,
        host: Option<Weak<dyn HostGpu>>,
        writes: &stale::Writes,
    ) {
        let state = self.lock();
        match state.result {
            None => stale::mark_for_host(pipeline, device, host, writes),
            Some(Ok(())) => stale::mark_compiled_for_host(pipeline, device, host, writes),
            // `finish` has dropped this job's entry. One that is there now belongs to a retry.
            Some(Err(_)) => {}
        }
    }

    #[cfg(test)]
    pub(super) fn new_for_test(device: u64) -> Self {
        Self::new("compute", [0; 32], device)
    }

    #[cfg(test)]
    pub(super) fn finish_for_test(&self, pipeline: u64, result: GpuResult<()>) {
        self.finish((pipeline, None), result, None);
    }

    #[cfg(test)]
    pub(super) fn is_state_locked_for_test(&self) -> bool {
        self.state.try_lock().is_err()
    }

    pub(super) fn finish(&self, key: Key, result: GpuResult<()>, free_drop_mib: Option<u64>) {
        // Publish `state.result` and transition `STALE` under the same `self.state` mutex as
        // `begin_wait_stale` and `mark_left_out_stale` (see `mark_left_out_stale` for the proof).
        let given_up = {
            let mut state = self.lock();
            state.result = Some(result);
            stale::compiled(key.0, result.is_ok());
            state.given_up
        };
        // Only now may `start` see another compile of the same pipeline: `STALE` knows the
        // pipeline, not the compile, so this one must have said its last there before. `JOBS` is
        // not taken under `self.state`, which `start` takes under `JOBS`.
        if let Some(all) = jobs().as_mut()
            && all
                .get(&key)
                .is_some_and(|job| std::ptr::eq(Arc::as_ptr(job), self))
        {
            all.remove(&key);
        }
        self.done.notify_all();
        let slow = free_drop_mib.is_some() && self.age() >= REPORTED_SLOW_COMPILE;
        if given_up || slow {
            eprintln!(
                "[nyxia-d3d12] pipeline_wait ready stage={} shader={} ok={} after_ms={}{}",
                self.stage,
                self.shader(),
                result.is_ok(),
                self.age().as_millis(),
                free_drop_mib.map_or_else(String::new, |mib| format!(" free_ram_drop_mib={mib}"))
            );
        }
    }

    /// Compile `queued` on this thread, unless its device or its host has gone meanwhile.
    pub(super) fn run(queued: Queued, slot: Option<admission::Slot>) {
        let job = Arc::clone(&queued.job);
        if queued.host_revoked.as_ref().is_some_and(|check| check()) {
            drop(slot);
            return queued.refuse(GpuError::DeviceLost);
        }
        if job.cancelled.load(Ordering::Acquire) {
            drop(slot);
            return queued.refuse(COMPILING);
        }
        let Queued {
            key,
            compile,
            host_revoked,
            ..
        } = queued;
        drop(host_revoked);
        // Set once: a job leaves the queue once.
        let _ = job.began.set(Instant::now());
        COUNTERS.background_compiles.fetch_add(1, Ordering::Relaxed);
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(compile)).unwrap_or(Err(
                GpuError::InvalidArgument("pipeline materialization panicked"),
            ));
        let drop_mib = slot.as_ref().map(admission::Slot::free_drop_mib);
        drop(slot);
        job.finish(key, result, drop_mib);
    }

    fn new(stage: &'static str, digest: [u8; 32], device: u64) -> Self {
        Self {
            state: Mutex::new(State::default()),
            done: Condvar::new(),
            began: OnceLock::new(),
            waiters: AtomicUsize::new(0),
            stage,
            digest,
            device,
            cancelled: AtomicBool::new(false),
        }
    }

    /// Whether a thread waits for this compile now.
    pub(super) fn is_wanted(&self) -> bool {
        self.waiters.load(Ordering::Acquire) != 0
    }

    fn wanted(&self) -> Wanted<'_> {
        self.waiters.fetch_add(1, Ordering::Release);
        Wanted(&self.waiters)
    }
}

/// A thread waits for the job until this is dropped.
struct Wanted<'a>(&'a AtomicUsize);

impl Drop for Wanted<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

static JOBS: Mutex<Option<HashMap<Key, Arc<Job>>>> = Mutex::new(None);

fn jobs() -> MutexGuard<'static, Option<HashMap<Key, Arc<Job>>>> {
    JOBS.lock().unwrap_or_else(|p| p.into_inner())
}

/// The compile under the request's key, queued now if none is under way. `None` when no thread
/// could be started: the caller then compiles itself.
#[cfg(test)]
pub(crate) fn start(
    request: Request,
    compile: impl FnOnce() -> GpuResult<()> + Send + 'static,
) -> Option<Arc<Job>> {
    start_with_revoke_check(request, compile, None)
}

/// Queue (or join) a compile under the request's key, with an optional host-revocation
/// predicate: a compile whose host has been closed does not run.
pub(super) fn start_with_revoke_check(
    request: Request,
    compile: impl FnOnce() -> GpuResult<()> + Send + 'static,
    host_revoked: Option<HostRevoked>,
) -> Option<Arc<Job>> {
    let Request {
        key,
        device,
        stage,
        digest,
        heavy,
    } = request;
    let job = {
        let mut all = jobs();
        let all = all.get_or_insert_with(HashMap::new);
        // One that has failed is on its way out: the pipeline may be tried again.
        if let Some(job) = all.get(&key)
            && job.result().is_none_or(|result| result.is_ok())
        {
            return Some(Arc::clone(job));
        }
        let job = Arc::new(Job::new(stage, digest, device));
        // A thread ends the job after this insertion: `jobs` is still locked.
        let queued = Queued {
            key,
            job: Arc::clone(&job),
            compile: Box::new(compile),
            host_revoked: host_revoked.clone(),
        };
        if !queue::push(heavy, queued) {
            return None;
        }
        ANY_JOB.store(true, Ordering::Release);
        all.insert(key, Arc::clone(&job));
        job
    };
    // A host closed before the push is seen here; one closed after it, by `cancel_revoked`,
    // which takes the queue's lock that the push released.
    if host_revoked.is_some_and(|check| check()) {
        for queued in queue::take(|queued| Arc::ptr_eq(&queued.job, &job)) {
            queued.refuse(GpuError::DeviceLost);
        }
    }
    Some(job)
}

/// A host was closed: the queued compiles that are for it end without waiting for a thread.
pub(super) fn cancel_revoked() {
    for (job, check) in queue::revocable() {
        if check() {
            drop(check);
            for queued in queue::take(|queued| Arc::ptr_eq(&queued.job, &job)) {
                queued.refuse(GpuError::DeviceLost);
            }
        }
    }
    admission::wake();
}

/// The device is going away: compiles that have not started are dropped, and those that run are
/// waited for, so that their pipelines are stored and nothing uses the device afterwards.
pub(super) fn drain(device: u64) {
    let own: Vec<Arc<Job>> = jobs()
        .iter()
        .flat_map(HashMap::values)
        .filter(|job| job.device == device)
        .cloned()
        .collect();
    for job in &own {
        job.cancelled.store(true, Ordering::Release);
    }
    for queued in queue::take(|queued| queued.job.device == device) {
        queued.refuse(COMPILING);
    }
    admission::wake();
    for job in own {
        let mut state = job.lock();
        while state.result.is_none() {
            state = job.done.wait(state).unwrap_or_else(|p| p.into_inner());
        }
    }
}

/// Put a job under `key` as `start` would, without a compile.
#[cfg(test)]
pub(super) fn list_for_test(key: Key, job: &Arc<Job>) {
    jobs()
        .get_or_insert_with(HashMap::new)
        .insert(key, Arc::clone(job));
}
