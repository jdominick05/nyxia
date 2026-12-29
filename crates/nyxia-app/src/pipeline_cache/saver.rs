use std::ffi::OsStr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime};

use gantry_host::vkhost::VkHost;
use gantry_host_api::GpuResult;

use crate::boot_summary::PipelineCacheSummary;

use super::checkpoint::{
    CheckpointSources, CheckpointStats, CheckpointThread, Checkpointer, CompileSample,
    remove_stale_temps,
};
use super::load::{
    MAX_PIPELINE_CACHE_BYTES, oversize_save_warning, save_pipeline_cache_atomic,
    save_pipeline_cache_atomic_with_cap,
};

/// Safe default save threshold protecting existing `<= 4 GiB` caches on drivers with a 32-bit
/// `VkPipelineCache` initial-data size limit (`u32::MAX` bytes).
pub(crate) const MAX_PORTABLE_PIPELINE_CACHE_SAVE_BYTES: usize = u32::MAX as usize;

/// Environment variable opting in to overwriting a working `<= 4 GiB` cache with a `> 4 GiB` blob.
pub(crate) const PIPELINE_CACHE_ALLOW_OVER_4GIB_ENV: &str = "NYXIA_PIPELINE_CACHE_ALLOW_OVER_4GIB";

/// Parse an override value for [`PIPELINE_CACHE_ALLOW_OVER_4GIB_ENV`].
///
/// Accepts `"1"`, `"true"`, or `"yes"` (ASCII case-insensitive, whitespace trimmed).
pub(crate) fn parse_allow_over_4gib_override(raw: Option<&OsStr>) -> bool {
    let Some(text) = raw.and_then(OsStr::to_str) else {
        return false;
    };
    matches!(
        text.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes"
    )
}

/// Subset of [`PipelineCacheSummary`] threaded into [`PipelineCacheSaver`] for safe teardown saves.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PipelineCacheInitInfo {
    pub(crate) supplied_bytes: u64,
    pub(crate) post_init_bytes: Option<u64>,
    pub(crate) driver_retained_data: Option<bool>,
    pub(crate) replaced_with_empty: bool,
}

impl PipelineCacheInitInfo {
    /// Extract teardown guard metadata from a [`PipelineCacheSummary`].
    pub(crate) const fn from_summary(summary: &PipelineCacheSummary) -> Self {
        Self {
            supplied_bytes: summary.supplied_bytes,
            post_init_bytes: summary.post_init_bytes,
            driver_retained_data: summary.driver_retained_data,
            replaced_with_empty: summary.replaced_with_empty,
        }
    }
}

type PipelineCacheFetchFn = Box<dyn FnOnce() -> GpuResult<Vec<u8>> + Send>;
type PipelineCacheDirtyFn = Box<dyn Fn() -> bool + Send>;
pub(super) type PipelineCacheWarnFn = Box<dyn FnMut(&str) + Send>;
type PipelineCacheDiagFn = Box<dyn FnMut(&str) + Send>;
/// A log function that the saver and its checkpoint thread both call.
type SharedLineFn = Arc<Mutex<Box<dyn FnMut(&str) + Send>>>;

fn say(out: &SharedLineFn, line: &str) {
    (out.lock().unwrap_or_else(|p| p.into_inner()))(line);
}

/// Share `slot` with another thread; `slot` keeps calling the same function.
fn share(slot: &mut Box<dyn FnMut(&str) + Send>) -> SharedLineFn {
    let shared = Arc::new(Mutex::new(std::mem::replace(slot, Box::new(|_| {}))));
    let forward = Arc::clone(&shared);
    *slot = Box::new(move |line| say(&forward, line));
    shared
}

/// The checks and the atomic write that a save during the run and the save at the end share.
#[derive(Clone)]
struct PersistRules {
    path: PathBuf,
    max_bytes: usize,
    safe_save_limit_bytes: usize,
    allow_over_safe_limit: bool,
    init_info: PipelineCacheInitInfo,
}

impl PersistRules {
    /// Write `bytes` over the cache file unless a check refuses; `true` once the file holds them.
    fn persist(
        &self,
        bytes: &[u8],
        diag: &mut dyn FnMut(&str),
        warn: &mut dyn FnMut(&str),
    ) -> bool {
        if bytes.len() > self.max_bytes {
            warn(&oversize_save_warning(self.max_bytes));
            return false;
        }
        let existing_len = std::fs::metadata(&self.path)
            .ok()
            .filter(|m| m.is_file())
            .map(|m| m.len());
        let safe_limit_u64 = self.safe_save_limit_bytes as u64;
        if bytes.len() > self.safe_save_limit_bytes && !self.allow_over_safe_limit {
            let has_working_file_under_limit =
                existing_len.is_some_and(|len| len > 0 && len <= safe_limit_u64);
            let warm_retained_under_limit = self.init_info.supplied_bytes > 0
                && self.init_info.supplied_bytes <= safe_limit_u64
                && self.init_info.driver_retained_data == Some(true);
            if has_working_file_under_limit || warm_retained_under_limit {
                let line = format!(
                    "[nyxia-app] pipeline_cache save skipped=exceeds_safe_limit bytes={} existing_bytes={}",
                    bytes.len(),
                    existing_len.unwrap_or(0)
                );
                // One line only: both functions reach the GUI log.
                diag(&line);
                return false;
            }
        }
        if self.init_info.driver_retained_data == Some(true) && self.init_info.supplied_bytes > 0 {
            let baseline_bytes = self
                .init_info
                .post_init_bytes
                .unwrap_or(self.init_info.supplied_bytes);
            let new_bytes = bytes.len() as u64;
            if new_bytes == baseline_bytes && existing_len == Some(new_bytes) {
                diag(&format!(
                    "[nyxia-app] pipeline_cache save skipped=unchanged_size bytes={new_bytes}"
                ));
                return true;
            }
        }
        let save_res = if self.max_bytes == MAX_PIPELINE_CACHE_BYTES {
            save_pipeline_cache_atomic(&self.path, bytes)
        } else {
            save_pipeline_cache_atomic_with_cap(&self.path, bytes, self.max_bytes)
        };
        if save_res.is_err() {
            warn("failed to save pipeline cache");
            return false;
        }
        true
    }
}

/// One-shot, idempotent `VkPipelineCache` persister invoked during session teardown, with the
/// background saves of the session before it.
///
/// Holds an `Arc<VkHost>` (via the capture closure) so `vkGetPipelineCacheData` can run safely
/// after `SessionHostGpu` is revoked and before `vkDestroyPipelineCache` runs on final drop.
pub(crate) struct PipelineCacheSaver {
    path: PathBuf,
    max_bytes: usize,
    safe_save_limit_bytes: usize,
    allow_over_safe_limit: bool,
    init_info: PipelineCacheInitInfo,
    pipeline_creations: Option<Arc<AtomicU64>>,
    dirty_fn: Option<PipelineCacheDirtyFn>,
    fetch_fn: Option<PipelineCacheFetchFn>,
    warn_fn: PipelineCacheWarnFn,
    diag_fn: PipelineCacheDiagFn,
    checkpoint: Option<CheckpointThread>,
    /// Set when a background save read the cache but did not write it.
    unwritten: Arc<AtomicBool>,
    checkpoint_stats: Option<CheckpointStats>,
}

impl PipelineCacheSaver {
    /// Construct a saver that queries `vk_host.pipeline_cache_data()` and logs privacy-safe
    /// warnings to stderr on failure.
    pub(crate) fn for_vk_host(path: PathBuf, vk_host: Arc<VkHost>) -> Self {
        Self::for_vk_host_with_warn(path, vk_host, |msg| {
            eprintln!("[nyxia-pipeline-cache] warning: {msg}");
        })
    }

    /// Construct a saver that queries `vk_host.pipeline_cache_data()` and routes privacy-safe
    /// warnings to `warn`.
    pub(crate) fn for_vk_host_with_warn<W>(path: PathBuf, vk_host: Arc<VkHost>, warn: W) -> Self
    where
        W: FnMut(&str) + Send + 'static,
    {
        let allow_over_safe_limit = parse_allow_over_4gib_override(
            std::env::var_os(PIPELINE_CACHE_ALLOW_OVER_4GIB_ENV).as_deref(),
        );
        let vk_host_dirty = Arc::clone(&vk_host);
        Self {
            path,
            max_bytes: MAX_PIPELINE_CACHE_BYTES,
            safe_save_limit_bytes: MAX_PORTABLE_PIPELINE_CACHE_SAVE_BYTES,
            allow_over_safe_limit,
            init_info: PipelineCacheInitInfo::default(),
            pipeline_creations: None,
            dirty_fn: Some(Box::new(move || vk_host_dirty.pipeline_cache_dirty())),
            fetch_fn: Some(Box::new(move || vk_host.pipeline_cache_data())),
            warn_fn: Box::new(warn),
            diag_fn: Box::new(|msg| eprintln!("{msg}")),
            checkpoint: None,
            unwritten: Arc::default(),
            checkpoint_stats: None,
        }
    }

    fn rules(&self) -> PersistRules {
        PersistRules {
            path: self.path.clone(),
            max_bytes: self.max_bytes,
            safe_save_limit_bytes: self.safe_save_limit_bytes,
            allow_over_safe_limit: self.allow_over_safe_limit,
            init_info: self.init_info,
        }
    }

    /// Save the cache during the session too. Call after [`Self::set_init_info`].
    pub(crate) fn start_checkpoints(&mut self, vk_host: Arc<VkHost>) {
        remove_stale_temps(&self.path, SystemTime::now());
        let size_hint = std::fs::metadata(&self.path)
            .map_or(0, |meta| meta.len())
            .max(self.init_info.supplied_bytes);
        let (metrics, dirty) = (Arc::clone(&vk_host), Arc::clone(&vk_host));
        let sources = CheckpointSources {
            sample: Box::new(move || {
                let m = metrics.pipeline_metrics();
                CompileSample {
                    misses: m.feedback_cache_miss_graphics
                        + m.feedback_cache_miss_mesh
                        + m.feedback_cache_miss_compute,
                    duration_ns: m.feedback_duration_ns_graphics
                        + m.feedback_duration_ns_mesh
                        + m.feedback_duration_ns_compute,
                }
            }),
            dirty: Box::new(move || dirty.pipeline_cache_dirty()),
            fetch: Box::new(move || vk_host.pipeline_cache_data()),
            demand_busy: Box::new(nyxia_d3d12::demand_compile_in_flight),
            device_lost: Box::new(nyxia_d3d12::frame_cost::device_lost),
            headroom: Box::new(nyxia_d3d12::host_memory_headroom),
        };
        let rules = self.rules();
        let (diag, warn) = (share(&mut self.diag_fn), share(&mut self.warn_fn));
        let persist_diag = Arc::clone(&diag);
        let persist = Box::new(move |bytes: &[u8]| {
            rules.persist(bytes, &mut |line| say(&persist_diag, line), &mut |msg| {
                say(&warn, msg)
            })
        });
        let checkpointer = Checkpointer::new(
            sources,
            persist,
            size_hint,
            move |line| say(&diag, line),
            Instant::now(),
        );
        (self.diag_fn)("[nyxia-app] pipeline_cache checkpoint on");
        self.unwritten = checkpointer.unwritten();
        self.checkpoint_stats = Some(checkpointer.stats());
        self.checkpoint = Some(CheckpointThread::spawn(checkpointer));
    }

    /// Counts of the background saves; `None` when none were started.
    pub(crate) fn checkpoint_stats(&self) -> Option<CheckpointStats> {
        self.checkpoint_stats.clone()
    }

    /// Attach a shared pipeline-creation counter so clean exits with `0` new pipelines
    /// skip `vkGetPipelineCacheData` and disk rewrite entirely.
    pub(crate) fn set_pipeline_creations(&mut self, counter: Arc<AtomicU64>) {
        self.pipeline_creations = Some(counter);
    }

    /// Record cache initialization metadata used to guard against overwriting working `<= 4 GiB`
    /// caches and to skip rewriting an unchanged warm cache file.
    pub(crate) fn set_init_info(&mut self, info: PipelineCacheInitInfo) {
        self.init_info = info;
    }

    #[cfg(test)]
    pub(crate) fn with_fetcher<F, W>(path: PathBuf, fetch: F, warn: W) -> Self
    where
        F: FnOnce() -> GpuResult<Vec<u8>> + Send + 'static,
        W: FnMut(&str) + Send + 'static,
    {
        Self::with_fetcher_and_cap(path, MAX_PIPELINE_CACHE_BYTES, fetch, warn)
    }

    #[cfg(test)]
    fn with_fetcher_and_cap<F, W>(path: PathBuf, max_bytes: usize, fetch: F, warn: W) -> Self
    where
        F: FnOnce() -> GpuResult<Vec<u8>> + Send + 'static,
        W: FnMut(&str) + Send + 'static,
    {
        Self {
            path,
            max_bytes,
            safe_save_limit_bytes: MAX_PORTABLE_PIPELINE_CACHE_SAVE_BYTES,
            allow_over_safe_limit: false,
            init_info: PipelineCacheInitInfo::default(),
            pipeline_creations: None,
            dirty_fn: None,
            fetch_fn: Some(Box::new(fetch)),
            warn_fn: Box::new(warn),
            diag_fn: Box::new(|msg| eprintln!("{msg}")),
            checkpoint: None,
            unwritten: Arc::default(),
            checkpoint_stats: None,
        }
    }

    #[cfg(test)]
    fn set_dirty_fn<D>(&mut self, dirty: D)
    where
        D: Fn() -> bool + Send + 'static,
    {
        self.dirty_fn = Some(Box::new(dirty));
    }

    #[cfg(test)]
    fn set_safe_save_limit(&mut self, limit_bytes: usize, allow_over_safe_limit: bool) {
        self.safe_save_limit_bytes = limit_bytes;
        self.allow_over_safe_limit = allow_over_safe_limit;
    }

    /// Route the save and skip lines to `diag` instead of stderr. Call before
    /// [`Self::start_checkpoints`].
    pub(crate) fn set_diag_fn<D>(&mut self, diag: D)
    where
        D: FnMut(&str) + Send + 'static,
    {
        self.diag_fn = Box::new(diag);
    }

    /// Persist the cache at most once, releasing the captured `Arc<VkHost>` immediately after.
    ///
    /// Stops the background saves first. If one of them read the cache without writing it, the
    /// cache counts as dirty here.
    ///
    /// When a pipeline-creation counter is attached and still `0`, skips fetching and writing
    /// (the existing on-disk seed remains a valid superset for the next run).
    /// When a dirty callback is attached (`VkHost::pipeline_cache_dirty`), checks it *before*
    /// calling `vkGetPipelineCacheData` (a completed fetch clears the dirty epoch) and logs
    /// `skipped=not_dirty` when `!dirty`, init was accepted (`!replaced_with_empty`), and a
    /// non-empty cache file already exists on disk.
    /// Also skips overwriting a working `<= 4 GiB` cache with a `> 4 GiB` blob unless
    /// `NYXIA_PIPELINE_CACHE_ALLOW_OVER_4GIB=1` is set, and skips rewriting an identical-size
    /// warm cache when `driver_retained_data == Some(true)`.
    /// Never panics or propagates errors; failures emit a privacy-safe warning via the configured
    /// callback.
    pub(crate) fn save_once(&mut self) {
        // Waits for a background save that is running.
        drop(self.checkpoint.take());
        let unwritten = self.unwritten.load(Ordering::Acquire);
        let Some(fetch) = self.fetch_fn.take() else {
            return;
        };
        let dirty_fn = self.dirty_fn.take();
        if let Some(counter) = self.pipeline_creations.take()
            && counter.load(Ordering::Acquire) == 0
        {
            drop(dirty_fn);
            drop(fetch);
            return;
        }
        if let Some(dirty) = dirty_fn.as_ref()
            && !dirty()
            && !unwritten
            && !self.init_info.replaced_with_empty
        {
            let existing_len = std::fs::metadata(&self.path)
                .ok()
                .filter(|m| m.is_file())
                .map(|m| m.len());
            if let Some(bytes) = existing_len.filter(|&len| len > 0) {
                let diag =
                    format!("[nyxia-app] pipeline_cache save skipped=not_dirty bytes={bytes}");
                (self.diag_fn)(&diag);
                drop(dirty_fn);
                drop(fetch);
                return;
            }
        }
        drop(dirty_fn);
        let bytes = match fetch() {
            Ok(bytes) => bytes,
            Err(_) => {
                (self.warn_fn)("failed to serialize VkPipelineCache");
                return;
            }
        };
        if bytes.is_empty() {
            return;
        }
        let rules = self.rules();
        rules.persist(&bytes, &mut *self.diag_fn, &mut *self.warn_fn);
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use gantry_host_api::GpuError;

    use super::super::load::{
        load_pipeline_cache_bytes, load_pipeline_cache_bytes_with_cap,
        save_pipeline_cache_atomic_with_cap,
    };
    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-pipeline-cache-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn saver_save_once_skips_oversize_with_privacy_safe_warning() {
        let dir = unique_temp_dir("saver-oversize");
        let path = dir.join("vk_cache.bin");
        save_pipeline_cache_atomic_with_cap(&path, b"keep-me", 64).unwrap();

        let calls = Arc::new(AtomicUsize::new(0));
        let warnings = Arc::new(Mutex::new(Vec::<String>::new()));
        let calls_bg = Arc::clone(&calls);
        let warnings_bg = Arc::clone(&warnings);
        let mut saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            64,
            move || {
                calls_bg.fetch_add(1, Ordering::Relaxed);
                Ok(vec![0xAAu8; 65])
            },
            move |msg| warnings_bg.lock().unwrap().push(msg.to_string()),
        );
        saver.save_once();
        saver.save_once();

        assert_eq!(calls.load(Ordering::Relaxed), 1);
        let recorded = warnings.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert!(recorded[0].contains("exceeds"), "{}", recorded[0]);
        assert!(recorded[0].contains("skipping save"), "{}", recorded[0]);
        assert!(
            !recorded[0].contains(&dir.to_string_lossy().to_string()),
            "{}",
            recorded[0]
        );
        assert_eq!(
            load_pipeline_cache_bytes_with_cap(&path, 64),
            Ok(b"keep-me".to_vec())
        );
        let entries: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["vk_cache.bin"]);

        // Exact cap succeeds silently via PipelineCacheSaver.
        let ok_warnings = Arc::new(Mutex::new(Vec::<String>::new()));
        let ok_warnings_bg = Arc::clone(&ok_warnings);
        let mut ok_saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            64,
            || Ok(vec![0x42u8; 64]),
            move |msg| ok_warnings_bg.lock().unwrap().push(msg.to_string()),
        );
        ok_saver.save_once();
        assert!(ok_warnings.lock().unwrap().is_empty());
        assert_eq!(
            load_pipeline_cache_bytes_with_cap(&path, 64),
            Ok(vec![0x42u8; 64])
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn saver_save_once_is_idempotent_and_logs_privacy_safe_warnings() {
        let dir = unique_temp_dir("saver");
        let path = dir.join("vk_cache.bin");
        let calls = Arc::new(AtomicUsize::new(0));
        let warnings = Arc::new(Mutex::new(Vec::<String>::new()));

        let calls_bg = Arc::clone(&calls);
        let warnings_bg = Arc::clone(&warnings);
        let mut saver = PipelineCacheSaver::with_fetcher(
            path.clone(),
            move || {
                calls_bg.fetch_add(1, Ordering::Relaxed);
                Ok(b"saved-bytes".to_vec())
            },
            move |msg| warnings_bg.lock().unwrap().push(msg.to_string()),
        );
        saver.save_once();
        saver.save_once();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            load_pipeline_cache_bytes(&path),
            Ok(b"saved-bytes".to_vec())
        );
        assert!(warnings.lock().unwrap().is_empty());

        // Fetch error produces a privacy-safe warning and preserves the existing cache.
        let warnings_err = Arc::new(Mutex::new(Vec::<String>::new()));
        let warnings_err_bg = Arc::clone(&warnings_err);
        let mut err_saver = PipelineCacheSaver::with_fetcher(
            path.clone(),
            || Err(GpuError::InvalidArgument("secret-host-path")),
            move |msg| warnings_err_bg.lock().unwrap().push(msg.to_string()),
        );
        err_saver.save_once();
        err_saver.save_once();
        let recorded = warnings_err.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert!(!recorded[0].contains("secret-host-path"));
        assert!(!recorded[0].contains(&dir.to_string_lossy().to_string()));
        assert_eq!(
            load_pipeline_cache_bytes(&path),
            Ok(b"saved-bytes".to_vec())
        );

        // Empty bytes do not overwrite existing valid cache and emit no warning.
        let warnings_empty = Arc::new(Mutex::new(Vec::<String>::new()));
        let warnings_empty_bg = Arc::clone(&warnings_empty);
        let mut empty_saver = PipelineCacheSaver::with_fetcher(
            path.clone(),
            || Ok(Vec::new()),
            move |msg| warnings_empty_bg.lock().unwrap().push(msg.to_string()),
        );
        empty_saver.save_once();
        assert!(warnings_empty.lock().unwrap().is_empty());
        assert_eq!(
            load_pipeline_cache_bytes(&path),
            Ok(b"saved-bytes".to_vec())
        );

        // Save error (target is a directory) emits a privacy-safe warning without host path.
        let warnings_io = Arc::new(Mutex::new(Vec::<String>::new()));
        let warnings_io_bg = Arc::clone(&warnings_io);
        let mut io_saver = PipelineCacheSaver::with_fetcher(
            dir.clone(),
            || Ok(b"data".to_vec()),
            move |msg| warnings_io_bg.lock().unwrap().push(msg.to_string()),
        );
        io_saver.save_once();
        let io_recorded = warnings_io.lock().unwrap();
        assert_eq!(io_recorded.len(), 1);
        assert!(!io_recorded[0].contains(&dir.to_string_lossy().to_string()));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn saver_save_once_skips_when_zero_pipelines_created_and_saves_when_nonzero() {
        let dir = unique_temp_dir("clean-exit-skip");
        let path = dir.join("vk_cache.bin");
        save_pipeline_cache_atomic_with_cap(&path, b"seed-bytes", 64).unwrap();

        let zero_counter = Arc::new(AtomicU64::new(0));
        let zero_calls = Arc::new(AtomicUsize::new(0));
        let zero_calls_bg = Arc::clone(&zero_calls);
        let mut skip_saver = PipelineCacheSaver::with_fetcher(
            path.clone(),
            move || {
                zero_calls_bg.fetch_add(1, Ordering::Relaxed);
                Ok(b"new-bytes".to_vec())
            },
            |_| {},
        );
        skip_saver.set_pipeline_creations(zero_counter);
        skip_saver.save_once();
        assert_eq!(zero_calls.load(Ordering::Relaxed), 0);
        assert_eq!(fs::read(&path).unwrap(), b"seed-bytes");

        let nonzero_counter = Arc::new(AtomicU64::new(1));
        let nonzero_calls = Arc::new(AtomicUsize::new(0));
        let nonzero_calls_bg = Arc::clone(&nonzero_calls);
        let mut save_saver = PipelineCacheSaver::with_fetcher(
            path.clone(),
            move || {
                nonzero_calls_bg.fetch_add(1, Ordering::Relaxed);
                Ok(b"updated-bytes".to_vec())
            },
            |_| {},
        );
        save_saver.set_pipeline_creations(nonzero_counter);
        save_saver.save_once();
        assert_eq!(nonzero_calls.load(Ordering::Relaxed), 1);
        assert_eq!(fs::read(&path).unwrap(), b"updated-bytes");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_allow_over_4gib_override_accepts_truthy_values_only() {
        assert_eq!(MAX_PORTABLE_PIPELINE_CACHE_SAVE_BYTES, u32::MAX as usize);
        assert!(!parse_allow_over_4gib_override(None));
        for falsy in ["", "   ", "0", "false", "no", "off", "maybe"] {
            assert!(
                !parse_allow_over_4gib_override(Some(OsStr::new(falsy))),
                "falsy={falsy:?}"
            );
        }
        for truthy in ["1", " 1 ", "true", "TRUE", "yes", "Yes"] {
            assert!(
                parse_allow_over_4gib_override(Some(OsStr::new(truthy))),
                "truthy={truthy:?}"
            );
        }
    }

    #[test]
    fn saver_refuses_overwrite_over_safe_limit_unless_overridden_or_no_working_file() {
        let dir = unique_temp_dir("safe-limit-guard");
        let path = dir.join("vk_cache.bin");
        save_pipeline_cache_atomic_with_cap(&path, &[0x11u8; 32], 128).unwrap();

        // Refuses to overwrite existing <= limit file when new blob exceeds safe limit.
        let diags = Arc::new(Mutex::new(Vec::<String>::new()));
        let warns = Arc::new(Mutex::new(Vec::<String>::new()));
        let diags_bg = Arc::clone(&diags);
        let warns_bg = Arc::clone(&warns);
        let mut saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            128,
            || Ok(vec![0x22u8; 80]),
            move |msg| {
                warns_bg.lock().unwrap().push(msg.to_string());
            },
        );
        saver.set_safe_save_limit(64, false);
        saver.set_diag_fn(move |msg| diags_bg.lock().unwrap().push(msg.to_string()));
        saver.save_once();
        assert_eq!(fs::read(&path).unwrap(), vec![0x11u8; 32]);
        assert_eq!(
            diags.lock().unwrap().as_slice(),
            &[
                "[nyxia-app] pipeline_cache save skipped=exceeds_safe_limit bytes=80 existing_bytes=32"
            ]
        );
        assert!(warns.lock().unwrap().is_empty());
        assert!(!diags.lock().unwrap()[0].contains(&dir.to_string_lossy().to_string()));

        // Refuses even if on-disk file disappeared when warm data <= limit was supplied & retained.
        let missing_after_load = dir.join("removed_cache.bin");
        let diags_warm = Arc::new(Mutex::new(Vec::<String>::new()));
        let diags_warm_bg = Arc::clone(&diags_warm);
        let mut warm_guard = PipelineCacheSaver::with_fetcher_and_cap(
            missing_after_load.clone(),
            128,
            || Ok(vec![0x33u8; 80]),
            |_| {},
        );
        warm_guard.set_safe_save_limit(64, false);
        warm_guard.set_init_info(PipelineCacheInitInfo {
            supplied_bytes: 48,
            post_init_bytes: Some(48),
            driver_retained_data: Some(true),
            replaced_with_empty: false,
        });
        warm_guard.set_diag_fn(move |msg| diags_warm_bg.lock().unwrap().push(msg.to_string()));
        warm_guard.save_once();
        assert!(!missing_after_load.exists());
        assert_eq!(
            diags_warm.lock().unwrap().as_slice(),
            &[
                "[nyxia-app] pipeline_cache save skipped=exceeds_safe_limit bytes=80 existing_bytes=0"
            ]
        );

        // Opt-in override allows overwriting the existing <= limit file (still capped by max_bytes).
        let mut override_saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            128,
            || Ok(vec![0x44u8; 80]),
            |_| {},
        );
        override_saver.set_safe_save_limit(64, true);
        override_saver.save_once();
        assert_eq!(fs::read(&path).unwrap(), vec![0x44u8; 80]);

        // No existing working <= limit file and no retained warm data -> saving > safe limit allowed.
        let fresh_path = dir.join("fresh_large.bin");
        let mut fresh_saver = PipelineCacheSaver::with_fetcher_and_cap(
            fresh_path.clone(),
            128,
            || Ok(vec![0x55u8; 80]),
            |_| {},
        );
        fresh_saver.set_safe_save_limit(64, false);
        fresh_saver.save_once();
        assert_eq!(fs::read(&fresh_path).unwrap(), vec![0x55u8; 80]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn saver_skips_rewrite_when_warm_cache_size_unchanged() {
        let dir = unique_temp_dir("unchanged-warm-skip");
        let path = dir.join("vk_cache.bin");
        save_pipeline_cache_atomic_with_cap(&path, &[0xAAu8; 40], 128).unwrap();

        let diags = Arc::new(Mutex::new(Vec::<String>::new()));
        let warns = Arc::new(Mutex::new(Vec::<String>::new()));
        let diags_bg = Arc::clone(&diags);
        let warns_bg = Arc::clone(&warns);
        let mut skip_saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            128,
            || Ok(vec![0xBBu8; 40]),
            move |msg| {
                warns_bg.lock().unwrap().push(msg.to_string());
            },
        );
        skip_saver.set_pipeline_creations(Arc::new(AtomicU64::new(500)));
        skip_saver.set_init_info(PipelineCacheInitInfo {
            supplied_bytes: 40,
            post_init_bytes: Some(40),
            driver_retained_data: Some(true),
            replaced_with_empty: false,
        });
        skip_saver.set_diag_fn(move |msg| diags_bg.lock().unwrap().push(msg.to_string()));
        skip_saver.save_once();
        // Existing bytes remain untouched (rewrite skipped).
        assert_eq!(fs::read(&path).unwrap(), vec![0xAAu8; 40]);
        assert!(warns.lock().unwrap().is_empty());
        assert_eq!(
            diags.lock().unwrap().as_slice(),
            &["[nyxia-app] pipeline_cache save skipped=unchanged_size bytes=40"]
        );

        // Falls back to supplied_bytes when post_init_bytes is None.
        let diags_fb = Arc::new(Mutex::new(Vec::<String>::new()));
        let diags_fb_bg = Arc::clone(&diags_fb);
        let mut fallback_skip = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            128,
            || Ok(vec![0xCCu8; 40]),
            |_| {},
        );
        fallback_skip.set_init_info(PipelineCacheInitInfo {
            supplied_bytes: 40,
            post_init_bytes: None,
            driver_retained_data: Some(true),
            replaced_with_empty: false,
        });
        fallback_skip.set_diag_fn(move |msg| diags_fb_bg.lock().unwrap().push(msg.to_string()));
        fallback_skip.save_once();
        assert_eq!(fs::read(&path).unwrap(), vec![0xAAu8; 40]);
        assert_eq!(
            diags_fb.lock().unwrap().as_slice(),
            &["[nyxia-app] pipeline_cache save skipped=unchanged_size bytes=40"]
        );

        // Growing cache size DOES write to disk.
        let mut grow_saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            128,
            || Ok(vec![0xDDu8; 48]),
            |_| {},
        );
        grow_saver.set_init_info(PipelineCacheInitInfo {
            supplied_bytes: 40,
            post_init_bytes: Some(40),
            driver_retained_data: Some(true),
            replaced_with_empty: false,
        });
        grow_saver.save_once();
        assert_eq!(fs::read(&path).unwrap(), vec![0xDDu8; 48]);

        // Unretained warm cache DOES write even at matching size.
        let mut unretained_saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            128,
            || Ok(vec![0xEEu8; 48]),
            |_| {},
        );
        unretained_saver.set_init_info(PipelineCacheInitInfo {
            supplied_bytes: 48,
            post_init_bytes: Some(48),
            driver_retained_data: Some(false),
            replaced_with_empty: false,
        });
        unretained_saver.save_once();
        assert_eq!(fs::read(&path).unwrap(), vec![0xEEu8; 48]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn saver_dirty_skip_checks_dirty_before_fetch_and_requires_valid_existing_file() {
        let dir = unique_temp_dir("dirty-skip");
        let path = dir.join("vk_cache.bin");
        save_pipeline_cache_atomic_with_cap(&path, &[0x11u8; 32], 128).unwrap();

        // dirty=false + valid existing file + accepted init -> skips without calling fetcher.
        let calls_skip = Arc::new(AtomicUsize::new(0));
        let calls_skip_bg = Arc::clone(&calls_skip);
        let diags_skip = Arc::new(Mutex::new(Vec::<String>::new()));
        let diags_skip_bg = Arc::clone(&diags_skip);
        let mut skip_saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            128,
            move || {
                calls_skip_bg.fetch_add(1, Ordering::Relaxed);
                Ok(vec![0x22u8; 32])
            },
            |_| {},
        );
        skip_saver.set_pipeline_creations(Arc::new(AtomicU64::new(42)));
        skip_saver.set_dirty_fn(|| false);
        skip_saver.set_init_info(PipelineCacheInitInfo {
            supplied_bytes: 32,
            post_init_bytes: Some(32),
            driver_retained_data: Some(true),
            replaced_with_empty: false,
        });
        skip_saver.set_diag_fn(move |msg| diags_skip_bg.lock().unwrap().push(msg.to_string()));
        skip_saver.save_once();
        assert_eq!(calls_skip.load(Ordering::Relaxed), 0);
        assert_eq!(fs::read(&path).unwrap(), vec![0x11u8; 32]);
        assert_eq!(
            diags_skip.lock().unwrap().as_slice(),
            &["[nyxia-app] pipeline_cache save skipped=not_dirty bytes=32"]
        );

        // dirty=true -> fetches and saves even with valid existing file.
        let calls_dirty = Arc::new(AtomicUsize::new(0));
        let calls_dirty_bg = Arc::clone(&calls_dirty);
        let mut dirty_saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            128,
            move || {
                calls_dirty_bg.fetch_add(1, Ordering::Relaxed);
                Ok(vec![0x33u8; 40])
            },
            |_| {},
        );
        dirty_saver.set_pipeline_creations(Arc::new(AtomicU64::new(42)));
        dirty_saver.set_dirty_fn(|| true);
        dirty_saver.set_init_info(PipelineCacheInitInfo {
            supplied_bytes: 32,
            post_init_bytes: Some(32),
            driver_retained_data: Some(true),
            replaced_with_empty: false,
        });
        dirty_saver.save_once();
        assert_eq!(calls_dirty.load(Ordering::Relaxed), 1);
        assert_eq!(fs::read(&path).unwrap(), vec![0x33u8; 40]);

        // dirty=false + missing file -> fetches and saves.
        let missing_path = dir.join("missing.bin");
        let calls_missing = Arc::new(AtomicUsize::new(0));
        let calls_missing_bg = Arc::clone(&calls_missing);
        let mut missing_saver = PipelineCacheSaver::with_fetcher_and_cap(
            missing_path.clone(),
            128,
            move || {
                calls_missing_bg.fetch_add(1, Ordering::Relaxed);
                Ok(vec![0x44u8; 24])
            },
            |_| {},
        );
        missing_saver.set_pipeline_creations(Arc::new(AtomicU64::new(5)));
        missing_saver.set_dirty_fn(|| false);
        missing_saver.save_once();
        assert_eq!(calls_missing.load(Ordering::Relaxed), 1);
        assert_eq!(fs::read(&missing_path).unwrap(), vec![0x44u8; 24]);

        // dirty=false + empty existing file -> fetches and saves.
        let empty_path = dir.join("empty.bin");
        fs::write(&empty_path, b"").unwrap();
        let calls_empty = Arc::new(AtomicUsize::new(0));
        let calls_empty_bg = Arc::clone(&calls_empty);
        let mut empty_saver = PipelineCacheSaver::with_fetcher_and_cap(
            empty_path.clone(),
            128,
            move || {
                calls_empty_bg.fetch_add(1, Ordering::Relaxed);
                Ok(vec![0x55u8; 20])
            },
            |_| {},
        );
        empty_saver.set_pipeline_creations(Arc::new(AtomicU64::new(5)));
        empty_saver.set_dirty_fn(|| false);
        empty_saver.save_once();
        assert_eq!(calls_empty.load(Ordering::Relaxed), 1);
        assert_eq!(fs::read(&empty_path).unwrap(), vec![0x55u8; 20]);

        // dirty=false + replaced_with_empty=true -> fetches and saves over existing file.
        let calls_replaced = Arc::new(AtomicUsize::new(0));
        let calls_replaced_bg = Arc::clone(&calls_replaced);
        let mut replaced_saver = PipelineCacheSaver::with_fetcher_and_cap(
            path.clone(),
            128,
            move || {
                calls_replaced_bg.fetch_add(1, Ordering::Relaxed);
                Ok(vec![0x66u8; 44])
            },
            |_| {},
        );
        replaced_saver.set_pipeline_creations(Arc::new(AtomicU64::new(5)));
        replaced_saver.set_dirty_fn(|| false);
        replaced_saver.set_init_info(PipelineCacheInitInfo {
            supplied_bytes: 40,
            post_init_bytes: Some(16),
            driver_retained_data: None,
            replaced_with_empty: true,
        });
        replaced_saver.save_once();
        assert_eq!(calls_replaced.load(Ordering::Relaxed), 1);
        assert_eq!(fs::read(&path).unwrap(), vec![0x66u8; 44]);

        let _ = fs::remove_dir_all(&dir);
    }
}
