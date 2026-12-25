//! Background worker manager for `.szvd` pack/delta/verify, library
//! scanning, cover art resolution/fetching, and Gantry Vulkan tasks.

use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::Instant;

use nyxia_vfs::{
    CancelToken, ProgressPhase, ProgressSnapshot, SzvdOptions, SzvdReader, SzvdWriter, VfsError,
};

use crate::artwork::{self, DecodedArt};
use crate::library::{
    LibraryEntry, LibraryScanProgress, ScanResult, encode_hex, format_count, format_iec_bytes,
    scan_library_sources_with_progress,
};
use crate::smoke::{self, SmokeReport, VulkanDeviceSummary};
use crate::updater::{
    ReleaseInfo, UpdateCheckOutcome, UpdateInstallProgress, UpdateInstallStage,
    apply_update_in_place, check_for_updates_blocking,
};

/// Kind of background `.szvd` job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobKind {
    Pack,
    Delta,
    Verify,
}

impl JobKind {
    /// Human-readable label for UI status banners.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Pack => "Pack folder -> .szvd",
            Self::Delta => "Create delta overlay",
            Self::Verify => "Verify .szvd integrity",
        }
    }
}

/// Terminal outcome of a background job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobCompletion {
    Success(String),
    Cancelled,
    Error(String),
}

enum JobEvent {
    Progress(ProgressSnapshot),
    Finished(JobCompletion),
}

/// Live UI-facing state for the currently active or most recently finished job.
#[derive(Debug, Clone)]
pub struct ActiveJobState {
    pub kind: JobKind,
    pub target_label: String,
    pub library_entry_path: Option<PathBuf>,
    pub transfer_started_at: Option<Instant>,
    pub snapshot: ProgressSnapshot,
    pub mb_per_sec: f64,
    pub space_saved_pct: f64,
    pub eta_text: String,
    pub status_message: String,
    pub cancel_token: CancelToken,
    pub finished: Option<JobCompletion>,
}

impl ActiveJobState {
    /// Completion fraction in `0.0..=1.0`.
    #[must_use]
    pub fn progress_fraction(&self) -> f32 {
        if self.finished.is_some() && matches!(self.finished, Some(JobCompletion::Success(_))) {
            return 1.0;
        }
        if self.snapshot.bytes_total > 0 {
            (self.snapshot.bytes_done as f64 / self.snapshot.bytes_total as f64).clamp(0.0, 1.0)
                as f32
        } else if matches!(
            self.snapshot.phase,
            ProgressPhase::Finalizing | ProgressPhase::Verifying
        ) {
            1.0
        } else {
            0.0
        }
    }
}

/// Live progress for background library scanning.
#[derive(Debug, Clone, Default)]
pub struct ActiveScanState {
    pub progress: LibraryScanProgress,
}

impl ActiveScanState {
    /// Completion fraction in `0.0..=1.0`.
    #[must_use]
    pub fn fraction(&self) -> f32 {
        if self.progress.dirs_total == 0 {
            0.0
        } else {
            (self.progress.dirs_done as f32 / self.progress.dirs_total as f32).clamp(0.0, 1.0)
        }
    }
}

/// Live progress for user-triggered online cover art fetching.
#[derive(Debug, Clone)]
pub struct ActiveArtFetchState {
    pub done: usize,
    pub total: usize,
    pub current_title: String,
    pub cancel_token: CancelToken,
}

impl ActiveArtFetchState {
    /// Completion fraction in `0.0..=1.0`.
    #[must_use]
    pub fn fraction(&self) -> f32 {
        if self.total == 0 {
            0.0
        } else {
            (self.done as f32 / self.total as f32).clamp(0.0, 1.0)
        }
    }
}

/// Live progress for in-place update download, verification, and installation.
#[derive(Debug, Clone)]
pub struct ActiveUpdateInstallState {
    pub progress: UpdateInstallProgress,
}

enum AuxEvent {
    DevicesProbed(Vec<VulkanDeviceSummary>),
    SmokeFinished {
        result: Result<SmokeReport, String>,
    },
    ScanProgress(LibraryScanProgress),
    LibraryScanned(ScanResult),
    ArtReady {
        path: PathBuf,
        art: DecodedArt,
    },
    ArtProgress {
        done: usize,
        total: usize,
        title: String,
    },
    ArtBatchFinished {
        summary: String,
    },
    UpdateChecked(Result<UpdateCheckOutcome, String>),
    UpdateInstallProgress(UpdateInstallProgress),
    UpdateInstalled(Result<PathBuf, String>),
}

/// Returned updates from polling background workers.
#[derive(Default)]
pub struct PollResults {
    pub probed_devices: Option<Vec<VulkanDeviceSummary>>,
    pub smoke_result: Option<Result<SmokeReport, String>>,
    pub verify_done: Option<(Option<PathBuf>, JobCompletion)>,
    pub library_scanned: Option<ScanResult>,
    pub art_ready: Vec<(PathBuf, DecodedArt)>,
    pub art_batch_done: Option<String>,
    pub update_checked: Option<Result<UpdateCheckOutcome, String>>,
    pub update_installed: Option<Result<PathBuf, String>>,
}

/// Owns background `.szvd` jobs and non-blocking GPU/library/artwork workers.
pub struct JobManager {
    pub active_job: Option<ActiveJobState>,
    pub active_scan: Option<ActiveScanState>,
    pub active_art_fetch: Option<ActiveArtFetchState>,
    pub active_update_install: Option<ActiveUpdateInstallState>,
    job_rx: Option<Receiver<JobEvent>>,
    aux_rx: Vec<Receiver<AuxEvent>>,
}

impl Default for JobManager {
    fn default() -> Self {
        Self::new()
    }
}

impl JobManager {
    /// Create an idle job manager.
    #[must_use]
    pub fn new() -> Self {
        Self {
            active_job: None,
            active_scan: None,
            active_art_fetch: None,
            active_update_install: None,
            job_rx: None,
            aux_rx: Vec::new(),
        }
    }

    /// Return `true` if a `.szvd` pack/delta/verify job is currently running.
    #[must_use]
    pub fn is_job_running(&self) -> bool {
        self.active_job
            .as_ref()
            .is_some_and(|j| j.finished.is_none())
    }

    /// Return `true` if an online cover art fetch batch is currently running.
    #[must_use]
    pub fn is_art_fetching(&self) -> bool {
        self.active_art_fetch.is_some()
    }

    /// Return `true` if an in-place update install is currently running.
    #[must_use]
    pub fn is_update_installing(&self) -> bool {
        self.active_update_install.is_some()
    }

    /// Spawn a background thread to check GitHub Releases for a newer version.
    pub fn check_updates_async(&mut self, include_prereleases: bool) {
        let (tx, rx) = mpsc::channel();
        self.aux_rx.push(rx);
        thread::spawn(move || {
            let result = check_for_updates_blocking(include_prereleases);
            let _ = tx.send(AuxEvent::UpdateChecked(result));
        });
    }

    /// Spawn a background thread to download, SHA-256 verify, and install `info` in-place.
    pub fn install_update_async(&mut self, info: ReleaseInfo) {
        if self.active_update_install.is_some() {
            return;
        }
        self.active_update_install = Some(ActiveUpdateInstallState {
            progress: UpdateInstallProgress {
                stage: UpdateInstallStage::Preparing,
                bytes_downloaded: 0,
                bytes_total: None,
                status_text: "Preparing update...".to_string(),
            },
        });
        let (tx, rx) = mpsc::channel();
        self.aux_rx.push(rx);
        thread::spawn(move || {
            let result = apply_update_in_place(&info, |prog| {
                let _ = tx.send(AuxEvent::UpdateInstallProgress(prog));
            });
            let _ = tx.send(AuxEvent::UpdateInstalled(result));
        });
    }

    /// Request cancellation of the active `.szvd` job, if any.
    pub fn cancel_active(&mut self) {
        if let Some(job) = &mut self.active_job
            && job.finished.is_none()
        {
            job.cancel_token.cancel();
            job.status_message = "Canceling after current chunk...".to_string();
        }
    }

    /// Request cancellation of an active online cover art fetch batch.
    pub fn cancel_art_fetch(&mut self) {
        if let Some(art) = &self.active_art_fetch {
            art.cancel_token.cancel();
        }
    }

    /// Start packing `input_dir` into `output`.
    pub fn start_pack(&mut self, input_dir: PathBuf, output: PathBuf, options: SzvdOptions) {
        let label = format!("{} -> {}", input_dir.display(), output.display());
        self.spawn_job(JobKind::Pack, label, None, move |cancel, tx| {
            let info = SzvdWriter::pack_dir_with_progress(
                &input_dir,
                &output,
                options,
                Some(&cancel),
                |snap| {
                    let _ = tx.send(JobEvent::Progress(*snap));
                },
            )?;
            let saved =
                if info.uncompressed_bytes > 0 && info.container_bytes < info.uncompressed_bytes {
                    ((info.uncompressed_bytes - info.container_bytes) as f64
                        / info.uncompressed_bytes as f64)
                        * 100.0
                } else {
                    0.0
                };
            Ok(format!(
                "Packed {} ({} -> {}, {:.1}% saved, root {}...)",
                format_count(info.file_count, "file", "files"),
                format_iec_bytes(info.uncompressed_bytes),
                format_iec_bytes(info.container_bytes),
                saved,
                &encode_hex(&info.root_hash)[..12],
            ))
        });
    }

    /// Start creating a delta overlay from `base` + `updated_dir` into `output`.
    pub fn start_delta(
        &mut self,
        base: PathBuf,
        updated_dir: PathBuf,
        output: PathBuf,
        options: SzvdOptions,
    ) {
        let label = format!("{} (delta) -> {}", updated_dir.display(), output.display());
        self.spawn_job(JobKind::Delta, label, None, move |cancel, tx| {
            let base_reader = SzvdReader::open(&base)?;
            let base_info = base_reader.info();
            let aligned_opts = options.with_chunk_kib(base_info.chunk_size / 1024)?;
            let info = SzvdWriter::pack_delta_with_progress(
                &base_reader,
                &updated_dir,
                &output,
                aligned_opts,
                Some(&cancel),
                |snap| {
                    let _ = tx.send(JobEvent::Progress(*snap));
                },
            )?;
            Ok(format!(
                "Delta overlay created: {}, {}, {} ({})",
                format_count(info.file_count, "file", "files"),
                format_count(info.whiteout_count, "whiteout", "whiteouts"),
                format_count(info.parent_ref_chunks, "parent ref", "parent refs"),
                format_iec_bytes(info.container_bytes),
            ))
        });
    }

    /// Start verifying `file` (and optional `base` for delta overlays).
    pub fn start_verify(
        &mut self,
        file: PathBuf,
        base: Option<PathBuf>,
        threads: Option<usize>,
        library_entry_path: Option<PathBuf>,
    ) {
        let label = file.display().to_string();
        self.spawn_job(
            JobKind::Verify,
            label,
            library_entry_path,
            move |cancel, tx| {
                let reader = SzvdReader::open(&file)?;
                let report = if let Some(base_path) = base {
                    let base_reader = SzvdReader::open(&base_path)?;
                    reader.verify_with_base_progress(
                        &base_reader,
                        threads,
                        Some(&cancel),
                        |snap| {
                            let _ = tx.send(JobEvent::Progress(*snap));
                        },
                    )?
                } else {
                    reader.verify_with_progress(threads, Some(&cancel), |snap| {
                        let _ = tx.send(JobEvent::Progress(*snap));
                    })?
                };
                Ok(format!(
                    "Verified {}, {} ({}), root {}",
                    format_count(report.files_verified, "file", "files"),
                    format_count(report.chunks_verified, "chunk", "chunks"),
                    format_iec_bytes(report.bytes_verified),
                    &encode_hex(&report.root_hash)[..12],
                ))
            },
        );
    }

    /// Probe Vulkan 1.3 devices on a background thread.
    pub fn probe_devices_async(&mut self) {
        let (tx, rx) = mpsc::channel();
        self.aux_rx.push(rx);
        thread::spawn(move || {
            let devices = smoke::probe_vulkan_devices();
            let _ = tx.send(AuxEvent::DevicesProbed(devices));
        });
    }

    /// Run Gantry Vulkan validation smoke test on a background thread.
    pub fn start_smoke_async(&mut self, device: Option<usize>, validation: bool) {
        let (tx, rx) = mpsc::channel();
        self.aux_rx.push(rx);
        thread::spawn(move || {
            let result = smoke::run_smoke_report(device, validation).map_err(|e| e.to_string());
            let _ = tx.send(AuxEvent::SmokeFinished { result });
        });
    }

    /// Scan configured library directories and standalone files on a background thread.
    pub fn scan_library_async(&mut self, dirs: Vec<PathBuf>, files: Vec<PathBuf>) {
        let (tx, rx) = mpsc::channel();
        self.aux_rx.push(rx);
        self.active_scan = Some(ActiveScanState {
            progress: LibraryScanProgress {
                dirs_done: 0,
                dirs_total: dirs.len() + usize::from(!files.is_empty()),
                entries_found: 0,
                current_label: "Starting library scan...".to_string(),
            },
        });
        thread::spawn(move || {
            let scan = scan_library_sources_with_progress(&dirs, &files, |prog| {
                let _ = tx.send(AuxEvent::ScanProgress(prog));
            });
            let _ = tx.send(AuxEvent::LibraryScanned(scan));
        });
    }

    /// Resolve local cached or embedded `.szvd`/loose art offline on a background thread.
    pub fn resolve_local_art_async(&mut self, entries: Vec<LibraryEntry>, cache_dir: PathBuf) {
        if entries.is_empty() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.aux_rx.push(rx);
        thread::spawn(move || {
            for entry in entries {
                if let Some(art) = artwork::resolve_local_or_embedded_art(&cache_dir, &entry) {
                    let _ = tx.send(AuxEvent::ArtReady {
                        path: entry.path,
                        art,
                    });
                }
            }
        });
    }

    /// User-triggered online cover art fetch for one or more entries.
    pub fn fetch_online_art_async(
        &mut self,
        entries: Vec<LibraryEntry>,
        cache_dir: PathBuf,
        steamgriddb_api_key: String,
    ) {
        if entries.is_empty() || self.is_art_fetching() {
            return;
        }
        let total = entries.len();
        let cancel_token = CancelToken::new();
        let first_title = entries[0].display_name.clone();
        self.active_art_fetch = Some(ActiveArtFetchState {
            done: 0,
            total,
            current_title: first_title,
            cancel_token: cancel_token.clone(),
        });

        let (tx, rx) = mpsc::channel();
        self.aux_rx.push(rx);
        thread::spawn(move || {
            let mut fetched = 0usize;
            let mut missed = 0usize;
            for (idx, entry) in entries.into_iter().enumerate() {
                if cancel_token.is_cancelled() {
                    let _ = tx.send(AuxEvent::ArtBatchFinished {
                        summary: format!(
                            "Cover art fetch canceled ({fetched} updated, {} remaining).",
                            total.saturating_sub(idx)
                        ),
                    });
                    return;
                }
                let _ = tx.send(AuxEvent::ArtProgress {
                    done: idx,
                    total,
                    title: entry.display_name.clone(),
                });
                match artwork::fetch_online_art(&cache_dir, &entry, &steamgriddb_api_key) {
                    Ok(art) => {
                        fetched += 1;
                        let _ = tx.send(AuxEvent::ArtReady {
                            path: entry.path,
                            art,
                        });
                    }
                    Err(_) => {
                        missed += 1;
                    }
                }
            }
            let _ = tx.send(AuxEvent::ArtBatchFinished {
                summary: format!(
                    "Cover art fetch complete: {fetched} downloaded, {missed} unavailable."
                ),
            });
        });
    }

    fn spawn_job<F>(
        &mut self,
        kind: JobKind,
        target_label: String,
        library_entry_path: Option<PathBuf>,
        work: F,
    ) where
        F: FnOnce(CancelToken, mpsc::Sender<JobEvent>) -> Result<String, VfsError> + Send + 'static,
    {
        if self.is_job_running() {
            return;
        }
        let cancel_token = CancelToken::new();
        let (tx, rx) = mpsc::channel();
        self.job_rx = Some(rx);
        self.active_job = Some(ActiveJobState {
            kind,
            target_label,
            library_entry_path,
            transfer_started_at: None,
            snapshot: ProgressSnapshot::default(),
            mb_per_sec: 0.0,
            space_saved_pct: 0.0,
            eta_text: "--:--".to_string(),
            status_message: "Starting...".to_string(),
            cancel_token: cancel_token.clone(),
            finished: None,
        });

        thread::spawn(move || {
            let completion = match work(cancel_token, tx.clone()) {
                Ok(msg) => JobCompletion::Success(msg),
                Err(VfsError::Cancelled) => JobCompletion::Cancelled,
                Err(err) => JobCompletion::Error(err.to_string()),
            };
            let _ = tx.send(JobEvent::Finished(completion));
        });
    }

    /// Poll worker channels and return any newly completed device probe,
    /// library scan, artwork, smoke test, or verification results.
    pub fn poll(&mut self) -> PollResults {
        let mut results = PollResults::default();

        if let Some(rx) = &self.job_rx {
            while let Ok(evt) = rx.try_recv() {
                if let Some(job) = &mut self.active_job {
                    match evt {
                        JobEvent::Progress(snap) => {
                            if matches!(
                                snap.phase,
                                ProgressPhase::Packing | ProgressPhase::Verifying
                            ) && job.transfer_started_at.is_none()
                            {
                                job.transfer_started_at = Some(Instant::now());
                            }
                            job.snapshot = snap;
                            update_metrics(job);
                        }
                        JobEvent::Finished(completion) => {
                            job.status_message = match &completion {
                                JobCompletion::Success(msg) => msg.clone(),
                                JobCompletion::Cancelled => {
                                    "Operation canceled by user.".to_string()
                                }
                                JobCompletion::Error(err) => format!("Failed: {err}"),
                            };
                            job.finished = Some(completion.clone());
                            if job.kind == JobKind::Verify {
                                results.verify_done =
                                    Some((job.library_entry_path.clone(), completion));
                            }
                        }
                    }
                }
            }
        }
        if self
            .active_job
            .as_ref()
            .is_some_and(|j| j.finished.is_some())
        {
            self.job_rx = None;
        }

        let mut scan_progress_update = None;
        let mut art_progress_update = None;
        let mut update_install_progress_update = None;
        self.aux_rx.retain(|rx| {
            let mut keep = true;
            while let Ok(evt) = rx.try_recv() {
                match evt {
                    AuxEvent::DevicesProbed(devs) => {
                        results.probed_devices = Some(devs);
                        keep = false;
                    }
                    AuxEvent::SmokeFinished { result } => {
                        results.smoke_result = Some(result);
                        keep = false;
                    }
                    AuxEvent::ScanProgress(prog) => {
                        scan_progress_update = Some(prog);
                    }
                    AuxEvent::LibraryScanned(scan) => {
                        results.library_scanned = Some(scan);
                        self.active_scan = None;
                        keep = false;
                    }
                    AuxEvent::ArtReady { path, art } => {
                        results.art_ready.push((path, art));
                    }
                    AuxEvent::ArtProgress { done, total, title } => {
                        art_progress_update = Some((done, total, title));
                    }
                    AuxEvent::ArtBatchFinished { summary } => {
                        results.art_batch_done = Some(summary);
                        self.active_art_fetch = None;
                        keep = false;
                    }
                    AuxEvent::UpdateChecked(result) => {
                        results.update_checked = Some(result);
                        keep = false;
                    }
                    AuxEvent::UpdateInstallProgress(prog) => {
                        update_install_progress_update = Some(prog);
                    }
                    AuxEvent::UpdateInstalled(result) => {
                        results.update_installed = Some(result);
                        self.active_update_install = None;
                        keep = false;
                    }
                }
            }
            keep
        });

        if let Some(prog) = scan_progress_update
            && let Some(scan) = &mut self.active_scan
        {
            scan.progress = prog;
        }
        if let Some((done, total, title)) = art_progress_update
            && let Some(art) = &mut self.active_art_fetch
        {
            art.done = done;
            art.total = total;
            art.current_title = title;
        }
        if let Some(prog) = update_install_progress_update
            && let Some(install) = &mut self.active_update_install
        {
            install.progress = prog;
        }

        results
    }
}

fn update_metrics(job: &mut ActiveJobState) {
    let snap = &job.snapshot;
    let elapsed_secs = job
        .transfer_started_at
        .map_or(0.0, |t| t.elapsed().as_secs_f64());

    job.mb_per_sec = if elapsed_secs > 0.001 && snap.bytes_done > 0 {
        (snap.bytes_done as f64) / (1_000_000.0 * elapsed_secs)
    } else {
        0.0
    };

    job.space_saved_pct = if snap.bytes_done > 0 && snap.written_bytes <= snap.bytes_done {
        ((snap.bytes_done - snap.written_bytes) as f64 / snap.bytes_done as f64) * 100.0
    } else {
        0.0
    };

    job.eta_text = if snap.bytes_total > 0 && snap.bytes_done >= snap.bytes_total {
        "00:00".to_string()
    } else if snap.bytes_done > 0 && elapsed_secs > 0.05 && snap.bytes_total > snap.bytes_done {
        let rate = (snap.bytes_done as f64) / elapsed_secs;
        let rem = ((snap.bytes_total - snap.bytes_done) as f64) / rate;
        format_eta(rem)
    } else {
        "--:--".to_string()
    };

    job.status_message = match snap.phase {
        ProgressPhase::Scanning => {
            format!(
                "Scanning {}...",
                format_count(snap.files_total, "file", "files")
            )
        }
        ProgressPhase::Packing => format!(
            "Compressing chunk {} / {} ({} deduped, {} zero-skip)...",
            snap.chunks_done, snap.chunks_total, snap.dedup_chunks, snap.zero_chunks
        ),
        ProgressPhase::Finalizing => {
            "Writing chunk table, manifest, and BLAKE3 Merkle tree...".to_string()
        }
        ProgressPhase::Verifying => format!(
            "Verifying chunk {} / {}...",
            snap.chunks_done, snap.chunks_total
        ),
    };
}

/// Format an ETA duration in seconds as `MM:SS` or `HH:MM:SS`.
#[must_use]
pub fn format_eta(seconds: f64) -> String {
    let total = seconds.round().max(0.0) as u64;
    let hours = total / 3600;
    let mins = (total % 3600) / 60;
    let secs = total % 60;
    if hours > 0 {
        format!("{hours:02}:{mins:02}:{secs:02}")
    } else {
        format!("{mins:02}:{secs:02}")
    }
}

/// Deterministic showcase pack job state for `--dump-ui-png` (`ui_packer.png`).
#[must_use]
pub fn synthetic_showcase_job() -> ActiveJobState {
    const GIB: u64 = 1024 * 1024 * 1024;
    let total = (42.8 * GIB as f64) as u64;
    let done = (29.3 * GIB as f64) as u64;
    let written = (16.6 * GIB as f64) as u64;
    ActiveJobState {
        kind: JobKind::Pack,
        target_label: "./samples/homebrew_demo -> ./library/homebrew_demo.szvd".to_string(),
        library_entry_path: None,
        transfer_started_at: Some(Instant::now()),
        snapshot: ProgressSnapshot {
            phase: ProgressPhase::Packing,
            files_done: 974,
            files_total: 1420,
            bytes_done: done,
            bytes_total: total,
            chunks_done: 240_024,
            chunks_total: 350_617,
            written_bytes: written,
            zero_chunks: 12_890,
            dedup_chunks: 4_215,
            parent_ref_chunks: 0,
        },
        mb_per_sec: 642.5,
        space_saved_pct: 43.3,
        eta_text: "00:21".to_string(),
        status_message: "Compressing chunk 240024 / 350617 (4215 deduped, 12890 zero-skip)..."
            .to_string(),
        cancel_token: CancelToken::new(),
        finished: None,
    }
}

/// Deterministic showcase verify job state for `--dump-ui-png` (`ui_library.png` & `ui_library_light.png`).
#[must_use]
pub fn synthetic_showcase_verify_job() -> ActiveJobState {
    const GIB: u64 = 1024 * 1024 * 1024;
    let total = (18.4 * GIB as f64) as u64;
    let done = (11.8 * GIB as f64) as u64;
    ActiveJobState {
        kind: JobKind::Verify,
        target_label: "./library/vulkan_compute_demo.szvd".to_string(),
        library_entry_path: Some(PathBuf::from("./library/vulkan_compute_demo.szvd")),
        transfer_started_at: Some(Instant::now()),
        snapshot: ProgressSnapshot {
            phase: ProgressPhase::Verifying,
            files_done: 264,
            files_total: 412,
            bytes_done: done,
            bytes_total: total,
            chunks_done: 96_769,
            chunks_total: 150_732,
            written_bytes: 0,
            zero_chunks: 7_110,
            dedup_chunks: 0,
            parent_ref_chunks: 0,
        },
        mb_per_sec: 1420.0,
        space_saved_pct: 0.0,
        eta_text: "00:05".to_string(),
        status_message: "Verifying chunk 96769 / 150732...".to_string(),
        cancel_token: CancelToken::new(),
        finished: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eta_formats_minutes_and_hours() {
        assert_eq!(format_eta(21.0), "00:21");
        assert_eq!(format_eta(125.0), "02:05");
        assert_eq!(format_eta(3661.0), "01:01:01");
    }

    #[test]
    fn showcase_job_progress_is_around_68_percent() {
        let job = synthetic_showcase_job();
        let frac = job.progress_fraction();
        assert!((0.67..=0.70).contains(&frac), "unexpected fraction: {frac}");
    }

    #[test]
    fn showcase_verify_job_progress_is_around_64_percent() {
        let job = synthetic_showcase_verify_job();
        let frac = job.progress_fraction();
        assert!((0.63..=0.66).contains(&frac), "unexpected fraction: {frac}");
    }
}
