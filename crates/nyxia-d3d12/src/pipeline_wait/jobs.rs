//! Compiles that run on their own threads, so that the thread that needs one can stop waiting.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use gantry_host_api::pipeline::PrimitiveTopology;
use gantry_host_api::{GpuError, GpuResult};

use super::budget::BUDGET;
use super::{
    COMPILE_STACK_BYTES, COMPILING, COUNTERS, Interval, REPORTED_SLOW_COMPILE, admission,
    session_revokes, stale,
};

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
    started: Instant,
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

/// Whether any background compile has been started in this process (`Acquire` paired with
/// `Release` in [`start_with_revoke_check`]). Lets `Dispatch` skip locking when none ever ran.
pub(crate) fn any_background_compile() -> bool {
    COUNTERS.background_compiles.load(Ordering::Acquire) != 0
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

    pub(crate) fn age(&self) -> Duration {
        self.started.elapsed()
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

    fn finish(&self, key: Key, result: GpuResult<()>, free_drop_mib: Option<u64>) {
        // Remove from `JOBS` before publishing `state.result`, keeping `JOBS`, `self.state`,
        // and `STALE` strictly unnested.
        if let Some(all) = jobs().as_mut() {
            all.remove(&key);
        }
        // Publish `state.result` BEFORE calling `stale::compiled` so `wait_for_compute` (which
        // calls `stale::mark` BEFORE reading `job.result()`) forms a Release/Acquire Dekker pair
        // across `self.state` and `STALE`: at least one side sees the other, so a `Compiling`
        // entry can never be stranded after its job ends.
        let given_up = {
            let mut state = self.lock();
            state.result = Some(result);
            state.given_up
        };
        stale::compiled(key.0, result.is_ok());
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

    fn run(
        &self,
        key: Key,
        heavy: bool,
        compile: impl FnOnce() -> GpuResult<()>,
        host_revoked: Option<Box<dyn Fn() -> bool + Send>>,
    ) {
        let admitted = {
            // Start with `None` so the first check always snapshots `session_revokes()` and
            // consults `host_revoked`, catching revocations that happened before this worker
            // thread started executing `run`.
            let last_revoke = Cell::new(None::<u64>);
            let revoked = Cell::new(false);
            let cancelled = || {
                if self.cancelled.load(Ordering::Acquire) || revoked.get() {
                    return true;
                }
                let Some(check) = host_revoked.as_deref() else {
                    return false;
                };
                let current = session_revokes();
                if last_revoke.get() != Some(current) {
                    last_revoke.set(Some(current));
                    if check() {
                        revoked.set(true);
                        return true;
                    }
                }
                false
            };
            if heavy {
                match admission::enter(cancelled) {
                    Some(slot) => Ok(Some(slot)),
                    None => Err(if revoked.get() {
                        GpuError::DeviceLost
                    } else {
                        COMPILING
                    }),
                }
            } else if cancelled() {
                Err(if revoked.get() {
                    GpuError::DeviceLost
                } else {
                    COMPILING
                })
            } else {
                Ok(None)
            }
        };
        drop(host_revoked);
        let slot = match admitted {
            Ok(slot) => slot,
            Err(err) => {
                // Drop template/host/reaper captures before waking `drain`.
                drop(compile);
                return self.finish(key, Err(err), None);
            }
        };
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(compile)).unwrap_or(Err(
                GpuError::InvalidArgument("pipeline materialization panicked"),
            ));
        let drop_mib = slot.as_ref().map(admission::Slot::free_drop_mib);
        drop(slot);
        self.finish(key, result, drop_mib);
    }
}

static JOBS: Mutex<Option<HashMap<Key, Arc<Job>>>> = Mutex::new(None);

fn jobs() -> MutexGuard<'static, Option<HashMap<Key, Arc<Job>>>> {
    JOBS.lock().unwrap_or_else(|p| p.into_inner())
}

/// The compile under the request's key, started now if none is under way. `None` when no thread
/// could be started: the caller then compiles itself.
#[cfg(test)]
pub(crate) fn start(
    request: Request,
    compile: impl FnOnce() -> GpuResult<()> + Send + 'static,
) -> Option<Arc<Job>> {
    start_with_revoke_check(request, compile, None)
}

/// Start (or join) a compile under the request's key, with an optional host-revocation
/// predicate consulted only after a session revoke bumps `SESSION_REVOKES`.
pub(super) fn start_with_revoke_check(
    request: Request,
    compile: impl FnOnce() -> GpuResult<()> + Send + 'static,
    host_revoked: Option<Box<dyn Fn() -> bool + Send>>,
) -> Option<Arc<Job>> {
    let Request {
        key,
        device,
        stage,
        digest,
        heavy,
    } = request;
    let mut all = jobs();
    let all = all.get_or_insert_with(HashMap::new);
    if let Some(job) = all.get(&key) {
        return Some(Arc::clone(job));
    }
    let job = Arc::new(Job {
        state: Mutex::new(State::default()),
        done: Condvar::new(),
        started: Instant::now(),
        stage,
        digest,
        device,
        cancelled: AtomicBool::new(false),
    });
    let running = Arc::clone(&job);
    // The thread removes the job when it ends, after this insertion: `jobs` is still locked.
    std::thread::Builder::new()
        .name("nyxia-pso-compile".into())
        .stack_size(COMPILE_STACK_BYTES)
        .spawn(move || running.run(key, heavy, compile, host_revoked))
        .ok()?;
    COUNTERS.background_compiles.fetch_add(1, Ordering::Release);
    all.insert(key, Arc::clone(&job));
    Some(job)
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
    admission::wake();
    for job in own {
        let mut state = job.lock();
        while state.result.is_none() {
            state = job.done.wait(state).unwrap_or_else(|p| p.into_inner());
        }
    }
}
