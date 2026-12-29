//! Saves the `VkPipelineCache` during a run.
//!
//! The save at the end of a session is lost when the process is killed, and with it every driver
//! compile since the last clean exit. A background thread therefore writes the cache once enough
//! new compile time has gathered, with the same checks and the same atomic write as that save.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime};

use gantry_host_api::GpuResult;
use serde::{Deserialize, Serialize};

/// Least time between two saves, and between session start and the first one.
const MIN_INTERVAL: Duration = Duration::from_secs(120);
/// Least new driver compile time that is worth a save.
const MIN_COMPILE: Duration = Duration::from_secs(10);
/// How often the thread looks at the compile counters.
const POLL: Duration = Duration::from_secs(2);
/// RAM and commit that must stay free beside the copy of the cache.
const HEADROOM_BYTES: u64 = 3 << 29;
/// A temporary file this old belongs to a write that will not finish.
const STALE_TEMP_AGE: Duration = Duration::from_secs(600);

/// The driver's compile counters since the host was created.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CompileSample {
    /// Pipelines the driver did not find in its cache.
    pub(crate) misses: u64,
    /// Time of all pipeline creations, cache hits included.
    pub(crate) duration_ns: u64,
}

/// What the background saves of a session did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct CheckpointSummary {
    /// Saves written.
    pub(crate) saves: u64,
    /// Size of the last save.
    pub(crate) last_bytes: u64,
    /// Time spent reading and writing the cache, all saves together.
    pub(crate) total_ms: u64,
    /// Driver compile time that the saves hold. An upper bound: it counts the cache hits made
    /// within the same two seconds as a miss.
    pub(crate) protected_compile_ms: u64,
    /// Times a due save was put off because memory was short.
    pub(crate) put_off_low_memory: u64,
}

/// Handle to the counts of one session's saves.
pub(crate) type CheckpointStats = Arc<Mutex<CheckpointSummary>>;

/// What the thread asks the host and the OS.
pub(crate) struct CheckpointSources {
    pub(crate) sample: Box<dyn Fn() -> CompileSample + Send>,
    /// Whether the cache holds something that is not saved yet.
    pub(crate) dirty: Box<dyn Fn() -> bool + Send>,
    pub(crate) fetch: Box<dyn Fn() -> GpuResult<Vec<u8>> + Send>,
    /// Whether the guest waits for a compile now.
    pub(crate) demand_busy: Box<dyn Fn() -> bool + Send>,
    pub(crate) device_lost: Box<dyn Fn() -> bool + Send>,
    /// Available RAM and, where the OS gives it, free commit.
    pub(crate) headroom: Box<dyn Fn() -> Option<(u64, Option<u64>)> + Send>,
}

/// Writes the fetched bytes with the checks of the save at the end; `true` once the file holds
/// them.
pub(crate) type CheckpointPersist = Box<dyn FnMut(&[u8]) -> bool + Send>;

type Log = Box<dyn Fn(&str) + Send>;

/// The decision whether to save, one [`Checkpointer::poll`] at a time.
pub(crate) struct Checkpointer {
    sources: CheckpointSources,
    persist: CheckpointPersist,
    log: Log,
    /// Size of the cache file, the estimate for the size of the copy.
    size_hint: u64,
    /// Set when the cache was read but not written, so the save at the end must not skip it as
    /// unchanged.
    unwritten: Arc<AtomicBool>,
    stats: CheckpointStats,
    last_sample: CompileSample,
    gathered_ns: u64,
    last_save: Instant,
    low_memory: bool,
    low_memory_logged: bool,
    /// Why the last due time passed without a save, as last printed.
    waiting: Option<&'static str>,
}

/// Outcome of one poll.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Poll {
    NotDue,
    GuestWaits,
    LowMemory,
    DeviceLost,
    Saved,
    NotWritten,
}

impl Checkpointer {
    pub(crate) fn new(
        sources: CheckpointSources,
        persist: CheckpointPersist,
        size_hint: u64,
        log: impl Fn(&str) + Send + 'static,
        now: Instant,
    ) -> Self {
        let last_sample = (sources.sample)();
        Self {
            sources,
            persist,
            log: Box::new(log),
            size_hint,
            unwritten: Arc::default(),
            stats: CheckpointStats::default(),
            last_sample,
            gathered_ns: 0,
            last_save: now,
            low_memory: false,
            low_memory_logged: false,
            waiting: None,
        }
    }

    pub(crate) fn stats(&self) -> CheckpointStats {
        Arc::clone(&self.stats)
    }

    pub(crate) fn unwritten(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.unwritten)
    }

    pub(crate) fn poll(&mut self, now: Instant) -> Poll {
        let sample = (self.sources.sample)();
        if sample.misses > self.last_sample.misses {
            self.gathered_ns = self.gathered_ns.saturating_add(
                sample
                    .duration_ns
                    .saturating_sub(self.last_sample.duration_ns),
            );
        }
        self.last_sample = sample;
        if (self.sources.device_lost)() {
            self.say_waiting("device_lost");
            return Poll::DeviceLost;
        }
        if now.saturating_duration_since(self.last_save) < MIN_INTERVAL {
            return Poll::NotDue;
        }
        if Duration::from_nanos(self.gathered_ns) < MIN_COMPILE {
            self.say_waiting("too_little_new_compile_time");
            return Poll::NotDue;
        }
        if !((self.sources.dirty)() || self.unwritten.load(Ordering::Acquire)) {
            self.say_waiting("nothing_unsaved");
            return Poll::NotDue;
        }
        if (self.sources.demand_busy)() {
            self.say_waiting("guest_compile");
            return Poll::GuestWaits;
        }
        if self.memory_is_short() {
            return Poll::LowMemory;
        }

        let started = Instant::now();
        // The fetch marks the cache clean, so it counts as unwritten until the write is done.
        self.unwritten.store(true, Ordering::Release);
        let bytes = match (self.sources.fetch)() {
            Ok(bytes) if !bytes.is_empty() => bytes,
            _ => return self.not_written(now),
        };
        if (self.sources.device_lost)() {
            return Poll::DeviceLost;
        }
        let fetch_ms = millis(started.elapsed());
        let writing = Instant::now();
        if !(self.persist)(&bytes) {
            return self.not_written(now);
        }
        let write_ms = millis(writing.elapsed());
        self.unwritten.store(false, Ordering::Release);
        self.size_hint = bytes.len() as u64;
        let ms = millis(started.elapsed());
        let protected_ms = self.gathered_ns / 1_000_000;
        {
            let mut stats = self.stats.lock().unwrap_or_else(|p| p.into_inner());
            stats.saves += 1;
            stats.last_bytes = self.size_hint;
            stats.total_ms = stats.total_ms.saturating_add(ms);
            stats.protected_compile_ms = stats.protected_compile_ms.saturating_add(protected_ms);
        }
        (self.log)(&format!(
            "[nyxia-app] pipeline_cache checkpoint bytes={} fetch_ms={fetch_ms} \
             write_ms={write_ms} compile_ms={protected_ms}",
            self.size_hint
        ));
        self.gathered_ns = 0;
        self.last_save = now;
        self.waiting = None;
        Poll::Saved
    }

    /// Say once per reason why a due save did not happen, so that a run that is killed shows it.
    fn say_waiting(&mut self, why: &'static str) {
        if self.waiting.replace(why) != Some(why) {
            (self.log)(&format!(
                "[nyxia-app] pipeline_cache checkpoint waiting={why} new_compile_ms={}",
                self.gathered_ns / 1_000_000
            ));
        }
    }

    /// Try again after the full interval, keeping the compile time.
    fn not_written(&mut self, now: Instant) -> Poll {
        self.last_save = now;
        (self.log)("[nyxia-app] pipeline_cache checkpoint not written");
        Poll::NotWritten
    }

    fn memory_is_short(&mut self) -> bool {
        let need = HEADROOM_BYTES.saturating_add(self.size_hint);
        let short = (self.sources.headroom)()
            .is_some_and(|(ram, commit)| ram < need || commit.is_some_and(|commit| commit < need));
        if short && !self.low_memory {
            self.stats
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .put_off_low_memory += 1;
            if !std::mem::replace(&mut self.low_memory_logged, true) {
                (self.log)(&format!(
                    "[nyxia-app] pipeline_cache checkpoint put off: less than {} MB of RAM or \
                     commit free",
                    need >> 20
                ));
            }
        }
        self.low_memory = short;
        short
    }
}

fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

/// The thread that polls a [`Checkpointer`] until it is dropped or the device is lost.
pub(crate) struct CheckpointThread {
    stop: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl CheckpointThread {
    pub(crate) fn spawn(mut checkpointer: Checkpointer) -> Self {
        let stop: Arc<(Mutex<bool>, Condvar)> = Arc::default();
        let signal = Arc::clone(&stop);
        let handle = std::thread::Builder::new()
            .name("nyxia-pipeline-cache-checkpoint".to_string())
            .spawn(move || {
                let (lock, cvar) = &*signal;
                let mut stopped = lock.lock().unwrap_or_else(|p| p.into_inner());
                while !*stopped {
                    let (guard, wait) = cvar
                        .wait_timeout(stopped, POLL)
                        .unwrap_or_else(|p| p.into_inner());
                    stopped = guard;
                    if *stopped || !wait.timed_out() {
                        continue;
                    }
                    drop(stopped);
                    if checkpointer.poll(Instant::now()) == Poll::DeviceLost {
                        return;
                    }
                    stopped = lock.lock().unwrap_or_else(|p| p.into_inner());
                }
            })
            .ok();
        Self { stop, handle }
    }
}

impl Drop for CheckpointThread {
    /// Stop the thread and wait for a save that is running; this also drops its host handle.
    fn drop(&mut self) {
        let (lock, cvar) = &*self.stop;
        *lock.lock().unwrap_or_else(|p| p.into_inner()) = true;
        cvar.notify_all();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Remove temporary files that a killed write of `path` left behind; each is as large as the
/// cache.
pub(crate) fn remove_stale_temps(path: &Path, now: SystemTime) {
    let Some(name) = path.file_name() else {
        return;
    };
    let prefix = format!(".{}.tmp-", name.to_string_lossy());
    let dir = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if !entry.file_name().to_string_lossy().starts_with(&prefix) {
            continue;
        }
        let stale = entry
            .metadata()
            .and_then(|meta| meta.modified())
            .is_ok_and(|at| {
                now.duration_since(at)
                    .is_ok_and(|age| age >= STALE_TEMP_AGE)
            });
        if stale {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

#[cfg(test)]
#[path = "checkpoint_tests.rs"]
mod tests;
