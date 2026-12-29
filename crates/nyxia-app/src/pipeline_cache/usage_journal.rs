use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use anyhow::Result;

use crate::boot_summary::write_bytes_atomic;

use super::saver::PipelineCacheWarnFn;
use super::shader_cache::SHADER_CACHE_CHECKPOINT_INTERVAL;
#[cfg(doc)]
use super::shader_cache::ShaderCacheSaver;

/// Resolve the persistent pipeline usage journal path: the sibling
/// `<pipeline-cache>.pipeline_usage.bin` of the pipeline cache, or `None` when no pipeline cache
/// is configured or `NYXIA_PIPELINE_USAGE_DISABLE` turns the journal off (A/B diagnostic toggle).
///
/// The journal is deliberately global (not per title): it is only a prewarm hint keyed by
/// content digests, so cross-title collisions are negligible and concurrent sessions sharing one
/// file degrade to last-writer-wins.
pub(crate) fn resolve_usage_journal_path(pipeline_cache_path: Option<&Path>) -> Option<PathBuf> {
    resolve_usage_journal_path_with(pipeline_cache_path, nyxia_d3d12::usage_journal_disabled())
}

pub(crate) fn resolve_usage_journal_path_with(
    pipeline_cache_path: Option<&Path>,
    disabled: bool,
) -> Option<PathBuf> {
    if disabled {
        return None;
    }
    pipeline_cache_path.map(nyxia_d3d12::sibling_pipeline_usage_path)
}

/// Load the usage journal at `path`, failing closed to an empty journal on any defect.
pub(crate) fn load_usage_journal(
    path: &Path,
) -> (
    Arc<nyxia_d3d12::PipelineUsageJournal>,
    nyxia_d3d12::UsageLoadOutcome,
) {
    let (journal, outcome) = nyxia_d3d12::PipelineUsageJournal::load_from_path(
        path,
        nyxia_d3d12::prewarm_usage_cap_from_env(),
    );
    (Arc::new(journal), outcome)
}

/// Format a concise, privacy-safe stderr diagnostic for loading the pipeline usage journal.
pub(crate) fn format_usage_journal_load_diagnostic(
    outcome: nyxia_d3d12::UsageLoadOutcome,
) -> String {
    format!(
        "[nyxia-app] pipeline_usage load status={} file_bytes={} entries={}",
        outcome.status.as_str(),
        outcome.file_bytes,
        outcome.entries,
    )
}

/// Default interval between background usage journal checkpoint writes.
pub(crate) const USAGE_JOURNAL_CHECKPOINT_INTERVAL: Duration = SHADER_CACHE_CHECKPOINT_INTERVAL;

/// Short coalesce debounce applied after a slow (`>=1s`) demand compile requests an urgent flush.
pub(crate) const USAGE_JOURNAL_URGENT_DEBOUNCE: Duration = Duration::from_millis(250);

/// Atomically persist the journal when something changed since the last checkpoint.
///
/// Returns `Ok(true)` when a file was written. A failed write re-marks the journal dirty so the
/// next checkpoint retries.
pub(crate) fn checkpoint_usage_journal(
    path: &Path,
    journal: &nyxia_d3d12::PipelineUsageJournal,
) -> Result<bool> {
    let Some(bytes) = journal.take_save_bytes() else {
        return Ok(false);
    };
    match write_bytes_atomic(path, &bytes, "--pipeline-cache", true) {
        Ok(()) => Ok(true),
        Err(err) => {
            journal.mark_dirty();
            Err(err)
        }
    }
}

/// One-shot, idempotent usage journal saver with periodic dirty-only background checkpoints,
/// mirroring [`ShaderCacheSaver`].
pub(crate) struct UsageJournalSaver {
    path: PathBuf,
    journal: Arc<nyxia_d3d12::PipelineUsageJournal>,
    stop_signal: Arc<(Mutex<bool>, Condvar)>,
    checkpoint_thread: Option<std::thread::JoinHandle<()>>,
    did_save: bool,
    warn_fn: PipelineCacheWarnFn,
}

impl UsageJournalSaver {
    /// Construct a saver routing privacy-safe warnings to stderr with the default interval.
    pub(crate) fn new(path: PathBuf, journal: Arc<nyxia_d3d12::PipelineUsageJournal>) -> Self {
        Self::with_warn(path, journal, |msg| {
            eprintln!("[nyxia-pipeline-usage] warning: {msg}");
        })
    }

    /// Construct a saver routing warnings to `warn` with the default checkpoint interval.
    pub(crate) fn with_warn<W>(
        path: PathBuf,
        journal: Arc<nyxia_d3d12::PipelineUsageJournal>,
        warn: W,
    ) -> Self
    where
        W: FnMut(&str) + Send + 'static,
    {
        Self::with_checkpoint_interval(path, journal, USAGE_JOURNAL_CHECKPOINT_INTERVAL, warn)
    }

    /// Construct a saver with an explicit checkpoint interval (also used by unit tests).
    pub(crate) fn with_checkpoint_interval<W>(
        path: PathBuf,
        journal: Arc<nyxia_d3d12::PipelineUsageJournal>,
        interval: Duration,
        warn: W,
    ) -> Self
    where
        W: FnMut(&str) + Send + 'static,
    {
        Self::with_intervals(path, journal, interval, USAGE_JOURNAL_URGENT_DEBOUNCE, warn)
    }

    /// Construct a saver with explicit periodic checkpoint and urgent slow-demand debounce
    /// intervals (also used by unit tests).
    pub(crate) fn with_intervals<W>(
        path: PathBuf,
        journal: Arc<nyxia_d3d12::PipelineUsageJournal>,
        interval: Duration,
        urgent_debounce: Duration,
        warn: W,
    ) -> Self
    where
        W: FnMut(&str) + Send + 'static,
    {
        let stop_signal = Arc::new((Mutex::new(false), Condvar::new()));
        journal.register_urgent_flush_signal(Arc::clone(&stop_signal));
        let bg_path = path.clone();
        let bg_journal = Arc::clone(&journal);
        let bg_stop = Arc::clone(&stop_signal);
        let checkpoint_thread = std::thread::Builder::new()
            .name("nyxia-pipeline-usage-checkpoint".to_string())
            .spawn(move || {
                let (lock, cvar) = &*bg_stop;
                let mut stopped = lock.lock().unwrap_or_else(|p| p.into_inner());
                loop {
                    if *stopped {
                        break;
                    }
                    if bg_journal.has_urgent_flush() {
                        let (guard, _) = cvar
                            .wait_timeout(stopped, urgent_debounce)
                            .unwrap_or_else(|p| p.into_inner());
                        stopped = guard;
                        if *stopped {
                            break;
                        }
                        bg_journal.clear_urgent_flush();
                        drop(stopped);
                        match checkpoint_usage_journal(&bg_path, &bg_journal) {
                            Ok(true) => bg_journal.record_slow_demand_flush(),
                            Ok(false) => {}
                            Err(_) => {
                                eprintln!(
                                    "[nyxia-pipeline-usage] warning: urgent checkpoint save failed"
                                );
                            }
                        }
                        stopped = lock.lock().unwrap_or_else(|p| p.into_inner());
                        continue;
                    }
                    let (guard, wait_res) = cvar
                        .wait_timeout(stopped, interval)
                        .unwrap_or_else(|p| p.into_inner());
                    stopped = guard;
                    if *stopped {
                        break;
                    }
                    if bg_journal.has_urgent_flush() {
                        continue;
                    }
                    if !wait_res.timed_out() || !bg_journal.is_dirty() {
                        continue;
                    }
                    drop(stopped);
                    if checkpoint_usage_journal(&bg_path, &bg_journal).is_err() {
                        eprintln!("[nyxia-pipeline-usage] warning: checkpoint save failed");
                    }
                    stopped = lock.lock().unwrap_or_else(|p| p.into_inner());
                }
            })
            .ok();
        Self {
            path,
            journal,
            stop_signal,
            checkpoint_thread,
            did_save: false,
            warn_fn: Box::new(warn),
        }
    }

    fn stop_checkpoint_thread(&mut self) {
        self.journal.clear_urgent_flush_signal();
        let (lock, cvar) = &*self.stop_signal;
        *lock.lock().unwrap_or_else(|p| p.into_inner()) = true;
        cvar.notify_all();
        if let Some(handle) = self.checkpoint_thread.take() {
            let _ = handle.join();
        }
    }

    /// Stop the background checkpoint thread and persist the journal at most once if dirty.
    pub(crate) fn save_once(&mut self) {
        if self.did_save {
            return;
        }
        self.did_save = true;
        self.stop_checkpoint_thread();
        if checkpoint_usage_journal(&self.path, &self.journal).is_err() {
            (self.warn_fn)("failed to save pipeline usage journal");
        }
    }
}

impl Drop for UsageJournalSaver {
    fn drop(&mut self) {
        self.save_once();
    }
}

#[cfg(test)]
mod usage_journal_tests {
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use nyxia_d3d12::{PipelineUsageKey, UsageLoadStatus, UsageStage};

    use super::super::shader_cache::{resolve_gui_cache_paths, resolve_shader_cache_path};
    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-usage-journal-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn key(byte: u8) -> PipelineUsageKey {
        PipelineUsageKey {
            digest: [byte; 32],
            variant: 0,
        }
    }

    fn journal_with_binds(binds: &[(u8, usize)]) -> Arc<nyxia_d3d12::PipelineUsageJournal> {
        let journal = Arc::new(nyxia_d3d12::PipelineUsageJournal::empty(16));
        for &(byte, count) in binds {
            for _ in 0..count {
                assert!(journal.record_bind(key(byte), UsageStage::Compute));
            }
        }
        journal
    }

    #[test]
    fn usage_path_is_a_sibling_of_the_pipeline_cache_like_the_spvcache() {
        let pc = PathBuf::from("cache/vk_pipeline_cache.bin");
        let usage = resolve_usage_journal_path_with(Some(&pc), false).expect("sibling path");
        assert_eq!(
            usage,
            PathBuf::from("cache/vk_pipeline_cache.bin.pipeline_usage.bin")
        );
        let spv = resolve_shader_cache_path(None, Some(&pc)).expect("spvcache sibling");
        assert_eq!(
            spv.parent(),
            usage.parent(),
            "both live next to the pipeline cache"
        );
        assert_ne!(spv, usage);
        // Independent of an explicit shader-cache override: still the pipeline cache sibling.
        let explicit = PathBuf::from("elsewhere/shaders.spvcache");
        assert_eq!(
            resolve_usage_journal_path_with(Some(&pc), false),
            Some(usage.clone())
        );
        assert_eq!(
            resolve_shader_cache_path(Some(&explicit), Some(&pc)),
            Some(explicit)
        );
        // The GUI path resolver feeds the same sibling for its default pipeline cache path.
        let (gui_pc, _) = resolve_gui_cache_paths(false, Some(pc.clone()), None);
        assert_eq!(
            resolve_usage_journal_path_with(gui_pc.as_deref(), false),
            Some(usage)
        );
    }

    #[test]
    fn usage_path_is_absent_without_a_pipeline_cache_or_when_disabled() {
        let pc = PathBuf::from("cache/vk_pipeline_cache.bin");
        assert_eq!(resolve_usage_journal_path_with(None, false), None);
        assert_eq!(resolve_usage_journal_path_with(Some(&pc), true), None);
    }

    #[test]
    fn load_fails_closed_to_an_empty_journal() {
        let dir = unique_temp_dir("load");
        let missing = dir.join("missing.pipeline_usage.bin");
        let (journal, outcome) = load_usage_journal(&missing);
        assert_eq!(outcome.status, UsageLoadStatus::Missing);
        assert_eq!(journal.loaded_entries(), 0);
        assert!(format_usage_journal_load_diagnostic(outcome).contains("status=missing"));

        let corrupt = dir.join("corrupt.pipeline_usage.bin");
        fs::write(&corrupt, vec![0xAB; 4096]).unwrap();
        let (journal, outcome) = load_usage_journal(&corrupt);
        assert_eq!(outcome.status, UsageLoadStatus::Corrupt);
        assert_eq!(journal.loaded_entries(), 0);
        let diag = format_usage_journal_load_diagnostic(outcome);
        assert!(diag.contains("status=corrupt") && diag.contains("entries=0"));
        assert!(
            !diag.contains(dir.to_str().unwrap()),
            "diagnostics carry no paths"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn checkpoint_writes_atomically_only_when_dirty_and_round_trips() {
        let dir = unique_temp_dir("checkpoint");
        let path = dir.join("vk.bin.pipeline_usage.bin");
        let journal = journal_with_binds(&[(1, 3), (2, 1)]);

        assert!(
            checkpoint_usage_journal(&path, &journal).unwrap(),
            "dirty: written"
        );
        assert!(
            !checkpoint_usage_journal(&path, &journal).unwrap(),
            "clean: skipped"
        );
        assert!(
            fs::read_dir(&dir).unwrap().all(|e| !e
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains(".tmp-")),
            "no temp file left behind"
        );

        let (loaded, outcome) = load_usage_journal(&path);
        assert_eq!(outcome.status, UsageLoadStatus::Loaded);
        assert_eq!(outcome.entries, 2);
        assert_eq!(loaded.session(), journal.session() + 1);
        let file = nyxia_d3d12::decode_usage_file(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(file.session, journal.session());
        let counts: Vec<(u8, u64)> = file
            .entries
            .iter()
            .map(|e| (e.key.digest[0], e.bind_count))
            .collect();
        assert_eq!(
            counts,
            vec![(1, 3), (2, 1)],
            "earliest first bind ranks first"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn failed_checkpoint_keeps_the_journal_dirty_for_retry() {
        let dir = unique_temp_dir("failed");
        // A directory squatting on the target makes the atomic rename fail.
        let blocked = dir.join("blocked.pipeline_usage.bin");
        fs::create_dir_all(&blocked).unwrap();
        let journal = journal_with_binds(&[(1, 1)]);
        assert!(checkpoint_usage_journal(&blocked, &journal).is_err());
        assert!(journal.is_dirty(), "a failed save must be retried");
        let ok = dir.join("ok.pipeline_usage.bin");
        assert!(checkpoint_usage_journal(&ok, &journal).unwrap());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn saver_persists_once_on_teardown_and_on_drop() {
        let dir = unique_temp_dir("saver");
        let path = dir.join("a.pipeline_usage.bin");
        let journal = journal_with_binds(&[(7, 2)]);
        let mut saver = UsageJournalSaver::with_checkpoint_interval(
            path.clone(),
            Arc::clone(&journal),
            Duration::from_secs(3600),
            |_| {},
        );
        saver.save_once();
        assert!(path.is_file());
        let first = fs::read(&path).unwrap();
        // Idempotent: a second teardown neither rewrites nor panics.
        journal.record_bind(key(7), UsageStage::Compute);
        saver.save_once();
        assert_eq!(fs::read(&path).unwrap(), first);
        drop(saver);

        // Dropping a saver with unsaved binds persists them.
        let path2 = dir.join("b.pipeline_usage.bin");
        let journal2 = journal_with_binds(&[(9, 1)]);
        drop(UsageJournalSaver::with_checkpoint_interval(
            path2.clone(),
            journal2,
            Duration::from_secs(3600),
            |_| {},
        ));
        assert!(path2.is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn saver_warns_without_failing_when_the_save_fails() {
        let dir = unique_temp_dir("warn");
        let blocked = dir.join("blocked.pipeline_usage.bin");
        fs::create_dir_all(&blocked).unwrap();
        let journal = journal_with_binds(&[(1, 1)]);
        let warnings = Arc::new(Mutex::new(Vec::<String>::new()));
        let sink = Arc::clone(&warnings);
        let mut saver = UsageJournalSaver::with_checkpoint_interval(
            blocked,
            journal,
            Duration::from_secs(3600),
            move |msg| sink.lock().unwrap().push(msg.to_string()),
        );
        saver.save_once();
        assert_eq!(warnings.lock().unwrap().len(), 1);
        assert!(!warnings.lock().unwrap()[0].contains(dir.to_str().unwrap()));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn periodic_checkpoint_writes_only_when_dirty() {
        let dir = unique_temp_dir("periodic");
        let path = dir.join("p.pipeline_usage.bin");
        let journal = journal_with_binds(&[(3, 1)]);
        let saver = UsageJournalSaver::with_checkpoint_interval(
            path.clone(),
            Arc::clone(&journal),
            Duration::from_millis(20),
            |_| {},
        );
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while !path.is_file() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            path.is_file(),
            "background checkpoint wrote the dirty journal"
        );
        let written = fs::metadata(&path).unwrap().modified().unwrap();
        // Clean journal: later ticks leave the file untouched.
        std::thread::sleep(Duration::from_millis(150));
        assert_eq!(fs::metadata(&path).unwrap().modified().unwrap(), written);
        assert!(!journal.is_dirty());
        drop(saver);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_saver_slots_flush_persists_the_usage_journal() {
        let dir = unique_temp_dir("slots");
        let path = dir.join("s.pipeline_usage.bin");
        let journal = journal_with_binds(&[(5, 4)]);
        let slots = crate::runtime::CacheSaverSlots::new();
        slots.set_usage(UsageJournalSaver::with_checkpoint_interval(
            path.clone(),
            journal,
            Duration::from_secs(3600),
            |_| {},
        ));
        assert!(
            slots.is_empty(),
            "the usage saver needs no GPU resource release"
        );
        assert!(slots.flush_and_wait(None, Duration::from_secs(20)));
        assert!(path.is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn urgent_slow_demand_flush_persists_quickly_in_v2_format() {
        let dir = unique_temp_dir("urgent");
        let path = dir.join("u.pipeline_usage.bin");
        let journal = Arc::new(nyxia_d3d12::PipelineUsageJournal::empty(16));
        let saver = UsageJournalSaver::with_intervals(
            path.clone(),
            Arc::clone(&journal),
            Duration::from_secs(3600),
            Duration::from_millis(50),
            |_| {},
        );
        let started = std::time::Instant::now();
        assert!(journal.record_bind(key(42), UsageStage::Compute));
        journal.notify_urgent_flush();

        // Far above what a write takes even on a busy machine, far below the interval.
        let limit = Duration::from_secs(20);
        let deadline = started + limit;
        while journal.slow_demand_flushes() == 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(journal.slow_demand_flushes(), 1);
        assert!(
            started.elapsed() < limit,
            "urgent slow-demand flush must complete well before the periodic interval"
        );
        let decoded = nyxia_d3d12::decode_usage_file(&fs::read(&path).unwrap())
            .expect("saved file must stay valid pipeline_usage.bin v2 format");
        assert_eq!(decoded.entries.len(), 1);
        assert_eq!(decoded.entries[0].key.digest, [42; 32]);
        assert!(!journal.is_dirty());
        drop(saver);
        let _ = fs::remove_dir_all(&dir);
    }
}
