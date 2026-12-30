use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use super::load::default_gui_pipeline_cache_path;
use super::saver::PipelineCacheWarnFn;

/// Resolve the persistent SPIR-V shader cache path from explicit `--shader-cache` or sibling
/// `<pipeline-cache>.spvcache` when `--pipeline-cache` is supplied.
pub(crate) fn resolve_shader_cache_path(
    shader_cache_override: Option<&Path>,
    pipeline_cache_path: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(explicit) = shader_cache_override {
        return Some(explicit.to_path_buf());
    }
    pipeline_cache_path.map(nyxia_d3d12::sibling_shader_cache_path)
}

/// Resolve effective `(pipeline_cache_path, shader_cache_path)` for GUI launches.
///
/// Honors explicit CLI overrides even if the config toggle is off; otherwise uses
/// `default_gui_pipeline_cache_path()` and its sibling `.spvcache` when `shader_cache_enabled` is
/// `true`.
pub(crate) fn resolve_gui_cache_paths(
    shader_cache_enabled: bool,
    pipeline_cache_override: Option<PathBuf>,
    shader_cache_override: Option<PathBuf>,
) -> (Option<PathBuf>, Option<PathBuf>) {
    let pipeline_path = pipeline_cache_override.or_else(|| {
        if shader_cache_enabled {
            default_gui_pipeline_cache_path()
        } else {
            None
        }
    });
    let shader_path = shader_cache_override.or_else(|| {
        pipeline_path
            .as_deref()
            .map(nyxia_d3d12::sibling_shader_cache_path)
    });
    (pipeline_path, shader_path)
}

/// Format a concise, privacy-safe stderr diagnostic for loading a persistent `ShaderCache`.
pub(crate) fn format_shader_cache_load_diagnostic(
    outcome: nyxia_d3d12::ShaderDiskCacheLoadOutcome,
) -> String {
    let dropped_total: u64 = outcome.dropped_by_bucket.iter().copied().sum();
    if dropped_total == 0 {
        format!(
            "[nyxia-app] shader_cache load status={} file_bytes={} compiled={} exceeded_budget={} failed={}",
            outcome.status.as_str(),
            outcome.file_bytes,
            outcome.loaded_compiled,
            outcome.loaded_exceeded_budget,
            outcome.loaded_failed,
        )
    } else {
        format!(
            "[nyxia-app] shader_cache load status={} file_bytes={} compiled={} exceeded_budget={} failed={} dropped={} dropped_by_bucket=[raw={},nyxs={},dxbc={},dxil={},nobc_fssm={}]",
            outcome.status.as_str(),
            outcome.file_bytes,
            outcome.loaded_compiled,
            outcome.loaded_exceeded_budget,
            outcome.loaded_failed,
            dropped_total,
            outcome.dropped_by_bucket[0],
            outcome.dropped_by_bucket[1],
            outcome.dropped_by_bucket[2],
            outcome.dropped_by_bucket[3],
            outcome.dropped_by_bucket[4],
        )
    }
}

/// Format a concise, privacy-safe stderr diagnostic for saving a persistent `ShaderCache`.
pub(crate) fn format_shader_cache_save_diagnostic(
    outcome: nyxia_d3d12::ShaderDiskCacheSaveOutcome,
    stats: nyxia_d3d12::ShaderCacheStats,
) -> String {
    format!(
        "[nyxia-app] shader_cache save saved={} entries={} bytes={} truncated={} hits={} misses={} negative_hits={} budget_hits={}",
        outcome.saved,
        outcome.saved_entries,
        outcome.saved_bytes,
        outcome.truncated_at_cap,
        stats.hits,
        stats.misses,
        stats.negative_hits,
        stats.budget_hits,
    )
}

/// Default interval between background persistent `ShaderCache` checkpoint writes.
pub(crate) const SHADER_CACHE_CHECKPOINT_INTERVAL: Duration = Duration::from_secs(30);

/// Format a concise, privacy-safe stderr diagnostic for a background `ShaderCache` checkpoint save.
pub(crate) fn format_shader_cache_checkpoint_diagnostic(
    outcome: nyxia_d3d12::ShaderDiskCacheSaveOutcome,
    stats: nyxia_d3d12::ShaderCacheStats,
) -> String {
    format!(
        "[nyxia-app] shader_cache checkpoint saved={} entries={} bytes={} truncated={} hits={} misses={} negative_hits={} budget_hits={}",
        outcome.saved,
        outcome.saved_entries,
        outcome.saved_bytes,
        outcome.truncated_at_cap,
        stats.hits,
        stats.misses,
        stats.negative_hits,
        stats.budget_hits,
    )
}

/// Free memory below which saved modules leave private memory for a scratch file.
const LOW_MEMORY_BYTES: u64 = 8 << 30;

/// When less than `low` bytes of the host's memory are free, move what the saved cache holds
/// out of this process.
fn release_saved_modules(cache: &nyxia_d3d12::ShaderCache, path: &std::path::Path, low: u64) {
    let available = crate::perf_hud::query_process_memory_detail().system_available_bytes;
    if available.is_none_or(|available| available >= low) {
        return;
    }
    let staged = match cache.stage_saved_modules_out(path) {
        Ok(staged) => staged,
        Err(error) => {
            eprintln!("[nyxia-shader-cache] warning: modules stay in memory: {error}");
            return;
        }
    };
    if let Some(error) = staged.stopped() {
        eprintln!("[nyxia-shader-cache] warning: no more modules are moved out: {error}");
    }
    if staged.is_empty() {
        return;
    }
    // Only the freeing lies between the two readings.
    let private = || crate::perf_hud::query_process_memory_detail().private_bytes;
    let before = private();
    let moved = staged.release();
    // A wrong read in between brings everything back and leaves nothing to tell.
    if moved.moved_modules == 0 {
        return;
    }
    let after = private();
    let mib = |bytes: Option<u64>| bytes.unwrap_or(0) >> 20;
    eprintln!(
        "[nyxia-shader-cache] moved_out modules={} mib={} file_mib={} reads={} \
         private_mib_before={} private_mib_after={}",
        moved.moved_modules,
        moved.moved_bytes >> 20,
        moved.file_bytes >> 20,
        moved.reads,
        mib(before),
        mib(after),
    );
}

/// One-shot, idempotent persistent `ShaderCache` saver with periodic background checkpoints.
pub(crate) struct ShaderCacheSaver {
    path: PathBuf,
    cache: Arc<nyxia_d3d12::ShaderCache>,
    load_outcome: nyxia_d3d12::ShaderDiskCacheLoadOutcome,
    last_saved_outcome: Arc<Mutex<Option<nyxia_d3d12::ShaderDiskCacheSaveOutcome>>>,
    stop_signal: Arc<(Mutex<bool>, Condvar)>,
    checkpoint_thread: Option<std::thread::JoinHandle<()>>,
    did_save: bool,
    warn_fn: PipelineCacheWarnFn,
}

impl ShaderCacheSaver {
    /// Construct a saver that writes `cache` atomically to `path` on a periodic checkpoint
    /// interval and once on teardown, logging privacy-safe diagnostics to stderr.
    pub(crate) fn new(
        path: PathBuf,
        cache: Arc<nyxia_d3d12::ShaderCache>,
        load_outcome: nyxia_d3d12::ShaderDiskCacheLoadOutcome,
    ) -> Self {
        Self::with_warn(path, cache, load_outcome, |msg| {
            eprintln!("[nyxia-shader-cache] warning: {msg}");
        })
    }

    /// Construct a saver routing privacy-safe warnings to `warn` with the default checkpoint
    /// interval ([`SHADER_CACHE_CHECKPOINT_INTERVAL`]).
    pub(crate) fn with_warn<W>(
        path: PathBuf,
        cache: Arc<nyxia_d3d12::ShaderCache>,
        load_outcome: nyxia_d3d12::ShaderDiskCacheLoadOutcome,
        warn: W,
    ) -> Self
    where
        W: FnMut(&str) + Send + 'static,
    {
        Self::with_checkpoint_interval(
            path,
            cache,
            load_outcome,
            SHADER_CACHE_CHECKPOINT_INTERVAL,
            warn,
        )
    }

    /// Construct a saver with an explicit checkpoint interval (also used by unit tests).
    pub(crate) fn with_checkpoint_interval<W>(
        path: PathBuf,
        cache: Arc<nyxia_d3d12::ShaderCache>,
        load_outcome: nyxia_d3d12::ShaderDiskCacheLoadOutcome,
        interval: Duration,
        warn: W,
    ) -> Self
    where
        W: FnMut(&str) + Send + 'static,
    {
        let low = LOW_MEMORY_BYTES;
        Self::with_release_below(path, cache, load_outcome, interval, low, warn)
    }

    /// [`Self::with_checkpoint_interval`], moving saved modules out once less than `low` bytes
    /// of the host's memory are free.
    fn with_release_below<W>(
        path: PathBuf,
        cache: Arc<nyxia_d3d12::ShaderCache>,
        load_outcome: nyxia_d3d12::ShaderDiskCacheLoadOutcome,
        interval: Duration,
        low: u64,
        warn: W,
    ) -> Self
    where
        W: FnMut(&str) + Send + 'static,
    {
        let last_saved_outcome = Arc::new(Mutex::new(None));
        let stop_signal = Arc::new((Mutex::new(false), Condvar::new()));

        let bg_path = path.clone();
        let bg_cache = Arc::clone(&cache);
        let bg_last = Arc::clone(&last_saved_outcome);
        let bg_stop = Arc::clone(&stop_signal);
        let checkpoint_thread = std::thread::Builder::new()
            .name("nyxia-shader-cache-checkpoint".to_string())
            .spawn(move || {
                nyxia_d3d12::remove_shader_scratch_leftovers(&bg_path);
                let (lock, cvar) = &*bg_stop;
                let mut stopped = lock.lock().unwrap_or_else(|p| p.into_inner());
                loop {
                    if *stopped {
                        break;
                    }
                    let (guard, wait_res) = cvar
                        .wait_timeout(stopped, interval)
                        .unwrap_or_else(|p| p.into_inner());
                    stopped = guard;
                    if *stopped {
                        break;
                    }
                    if !wait_res.timed_out() {
                        continue;
                    }
                    drop(stopped);
                    if !bg_cache.is_dirty() {
                        release_saved_modules(&bg_cache, &bg_path, low);
                        stopped = lock.lock().unwrap_or_else(|p| p.into_inner());
                        continue;
                    }
                    let started = std::time::Instant::now();
                    match bg_cache.checkpoint_to_path(&bg_path) {
                        Ok(outcome) => {
                            if outcome.saved {
                                *bg_last.lock().unwrap_or_else(|p| p.into_inner()) = Some(outcome);
                                let diag = format_shader_cache_checkpoint_diagnostic(
                                    outcome,
                                    bg_cache.stats(),
                                );
                                if std::env::var_os("NYXIA_TRACE").is_none() {
                                    // A rewrite of the whole cache blocks later
                                    // checkpoints, so say how long this one took.
                                    eprintln!("{diag} took_ms={}", started.elapsed().as_millis());
                                }
                            }
                        }
                        Err(_) => {
                            eprintln!("[nyxia-shader-cache] warning: checkpoint save failed");
                        }
                    }
                    release_saved_modules(&bg_cache, &bg_path, low);
                    stopped = lock.lock().unwrap_or_else(|p| p.into_inner());
                }
            })
            .ok();

        Self {
            path,
            cache,
            load_outcome,
            last_saved_outcome,
            stop_signal,
            checkpoint_thread,
            did_save: false,
            warn_fn: Box::new(warn),
        }
    }

    fn stop_checkpoint_thread(&mut self) {
        let (lock, cvar) = &*self.stop_signal;
        *lock.lock().unwrap_or_else(|p| p.into_inner()) = true;
        cvar.notify_all();
        if let Some(handle) = self.checkpoint_thread.take() {
            let _ = handle.join();
        }
    }

    /// Stop the background checkpoint thread and persist the shader cache at most once if dirty.
    pub(crate) fn save_once(&mut self) {
        if self.did_save {
            return;
        }
        self.did_save = true;
        self.stop_checkpoint_thread();
        match self.cache.checkpoint_to_path(&self.path) {
            Ok(outcome) => {
                if outcome.saved {
                    *self
                        .last_saved_outcome
                        .lock()
                        .unwrap_or_else(|p| p.into_inner()) = Some(outcome);
                }
                let diag_outcome = if outcome.saved {
                    outcome
                } else {
                    self.last_saved_outcome
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .unwrap_or(outcome)
                };
                let diag = format_shader_cache_save_diagnostic(diag_outcome, self.cache.stats());
                if std::env::var_os("NYXIA_TRACE").is_none() {
                    eprintln!("{diag}");
                }
            }
            Err(_) => {
                (self.warn_fn)("failed to save shader cache");
            }
        }
    }

    /// Clone the shared handle updated whenever a background checkpoint or teardown save completes.
    pub(crate) fn last_saved_outcome_handle(
        &self,
    ) -> Arc<Mutex<Option<nyxia_d3d12::ShaderDiskCacheSaveOutcome>>> {
        Arc::clone(&self.last_saved_outcome)
    }

    /// Build a privacy-safe [`crate::boot_summary::ShaderCacheSummary`] reflecting current stats
    /// and the latest successful checkpoint or teardown save outcome.
    pub(crate) fn summary(&self) -> crate::boot_summary::ShaderCacheSummary {
        let saved_outcome = *self
            .last_saved_outcome
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        crate::boot_summary::ShaderCacheSummary::from_outcomes(
            self.load_outcome,
            self.cache.stats(),
            saved_outcome,
        )
    }
}

impl Drop for ShaderCacheSaver {
    fn drop(&mut self) {
        self.save_once();
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use gantry_host_api::pipeline::ShaderStage;

    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-shader-cache-helpers-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn resolve_paths_and_gui_toggle_behavior() {
        let pc = PathBuf::from("cache/vk_pipeline_cache.bin");
        let sc = PathBuf::from("custom/shaders.spvcache");

        assert_eq!(
            resolve_shader_cache_path(Some(&sc), Some(&pc)),
            Some(sc.clone())
        );
        assert_eq!(
            resolve_shader_cache_path(None, Some(&pc)),
            Some(PathBuf::from("cache/vk_pipeline_cache.bin.spvcache"))
        );
        assert_eq!(resolve_shader_cache_path(None, None), None);

        // Disabled with no explicit overrides skips both disk caches.
        let (eff_pc, eff_sc) = resolve_gui_cache_paths(false, None, None);
        assert_eq!(eff_pc, None);
        assert_eq!(eff_sc, None);

        // Disabled with explicit overrides still honors CLI overrides.
        let (eff_pc, eff_sc) = resolve_gui_cache_paths(false, Some(pc.clone()), None);
        assert_eq!(eff_pc, Some(pc.clone()));
        assert_eq!(
            eff_sc,
            Some(PathBuf::from("cache/vk_pipeline_cache.bin.spvcache"))
        );

        let (eff_pc, eff_sc) = resolve_gui_cache_paths(false, None, Some(sc.clone()));
        assert_eq!(eff_pc, None);
        assert_eq!(eff_sc, Some(sc));
    }

    #[test]
    fn shader_cache_saver_persists_periodic_checkpoints_and_final_state() {
        let dir = unique_temp_dir("checkpoint");
        let sc_path = dir.join("periodic.spvcache");

        let make_blob = |extra: u32| -> Vec<u8> {
            let words: [u32; 6] = [nyxia_d3d12::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0, extra];
            let mut out = Vec::with_capacity(words.len() * 4);
            for w in words {
                out.extend_from_slice(&w.to_le_bytes());
            }
            out
        };

        let (loaded, load_outcome) = nyxia_d3d12::ShaderCache::load_from_path(&sc_path);
        let cache = Arc::new(loaded);
        let mut saver = ShaderCacheSaver::with_checkpoint_interval(
            sc_path.clone(),
            Arc::clone(&cache),
            load_outcome,
            Duration::from_millis(25),
            |_| {},
        );

        // Insert first entry while saver is alive; checkpoint thread must flush it BEFORE Drop.
        cache
            .get_or_compile_with_root_info(&make_blob(1), ShaderStage::Compute, None)
            .expect("compile blob 1");

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !sc_path.exists() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            sc_path.exists(),
            "periodic checkpoint must write before Drop"
        );
        let (mid_loaded, mid_outcome) = nyxia_d3d12::ShaderCache::load_from_path(&sc_path);
        assert_eq!(
            mid_outcome.status,
            nyxia_d3d12::ShaderDiskCacheLoadStatus::Loaded
        );
        assert_eq!(mid_loaded.len(), 1);

        // Summary must retain checkpoint saved state even if final save sees clean cache.
        let deadline_clean = std::time::Instant::now() + Duration::from_secs(2);
        while cache.is_dirty() && std::time::Instant::now() < deadline_clean {
            std::thread::sleep(Duration::from_millis(10));
        }
        saver.save_once();
        let mid_summary = saver.summary();
        assert!(mid_summary.saved);
        assert_eq!(mid_summary.saved_entries, 1);
        drop(saver);

        // Insert second entry into a fresh saver and verify Drop joins thread and writes both.
        let (loaded2, load_outcome2) = nyxia_d3d12::ShaderCache::load_from_path(&sc_path);
        let cache2 = Arc::new(loaded2);
        {
            let _saver2 = ShaderCacheSaver::with_checkpoint_interval(
                sc_path.clone(),
                Arc::clone(&cache2),
                load_outcome2,
                Duration::from_secs(60),
                |_| {},
            );
            cache2
                .get_or_compile_with_root_info(&make_blob(2), ShaderStage::Vertex, None)
                .expect("compile blob 2");
        }
        let (final_loaded, final_outcome) = nyxia_d3d12::ShaderCache::load_from_path(&sc_path);
        assert_eq!(
            final_outcome.status,
            nyxia_d3d12::ShaderDiskCacheLoadStatus::Loaded
        );
        assert_eq!(final_loaded.len(), 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_tick_moves_saved_modules_out_and_the_last_save_still_succeeds() {
        // The saver asks the host for its free memory; a host that cannot say keeps everything.
        if crate::perf_hud::query_process_memory_detail()
            .system_available_bytes
            .is_none()
        {
            return;
        }
        let dir = unique_temp_dir("cold");
        let sc_path = dir.join("cold.spvcache");
        // SPIR-V passes through, so these are the module's words: noise, to stay large.
        let blob = |tag: u32| -> Vec<u8> {
            let mut words = vec![nyxia_d3d12::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0, tag];
            let mut state = tag.wrapping_add(0x9E37_79B9);
            while words.len() < 16 * 1024 {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                words.push(state & 0x00FF_00FF);
            }
            words.iter().flat_map(|w| w.to_le_bytes()).collect()
        };
        let (cache, outcome) = nyxia_d3d12::ShaderCache::load_from_path(&sc_path);
        let cache = Arc::new(cache);
        for tag in 0..3 {
            cache
                .get_or_compile_with_root_info(&blob(tag), ShaderStage::Compute, None)
                .expect("a module");
        }
        let mut saver = ShaderCacheSaver::with_release_below(
            sc_path.clone(),
            Arc::clone(&cache),
            outcome,
            Duration::from_millis(25),
            u64::MAX,
            |_| {},
        );
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while cache.modules_in_scratch() < 3 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            cache.modules_in_scratch(),
            3,
            "a tick must move the saved modules out of memory"
        );

        // A fourth module makes the last save rewrite or append with the others out.
        cache
            .get_or_compile_with_root_info(&blob(3), ShaderStage::Compute, None)
            .expect("a module");
        saver.save_once();
        for tag in 0..4 {
            let again = cache
                .get_or_compile_with_root_info(&blob(tag), ShaderStage::Compute, None)
                .expect("a module");
            let bytes: Vec<u8> = again.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            assert!(again.cache_hit && bytes == blob(tag), "module {tag}");
        }
        let (loaded, _) = nyxia_d3d12::ShaderCache::load_from_path(&sc_path);
        assert_eq!(loaded.len(), 4);
        drop(saver);
        let _ = fs::remove_dir_all(&dir);
    }
}
