//! Headless PE32+ import audit, dry-run `LaunchPlan`, and staged live `--boot-probe` CLI helpers.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::boot_summary::{
    BOOT_SUMMARY_SCHEMA_VERSION, BootD3d12Summary, BootFaultSummary, BootGpuMilestonesSummary,
    BootHleSummary, BootProbeStatus, BootProbeSummary, BootVerbosity, FrameAtDumpSummary,
    FssmShaderCompilationSummary, GpuRuntimeKind, HostResourcesSummary, PipelineCacheSummary,
    ResourceCounterSummary, ShaderCacheSummary, UploadFlushSummary, render_boot_probe_stdout,
    write_bytes_atomic, write_summary_json,
};
use crate::pipeline_cache::{
    PipelineCacheLoadOutcome, PipelineCacheSaver, ShaderCacheSaver,
    format_pipeline_cache_init_diagnostic, format_shader_cache_load_diagnostic,
    load_pipeline_cache_bytes_with_outcome, resolve_shader_cache_path,
};
use anyhow::{Result, bail};
use gantry_host::context::Context as GantryContext;
use gantry_host::vkhost::VkHost;
use gantry_host_api::HostGpu;
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, PresentedFrame, SessionHostGpu, d3d12_export_table,
};
#[cfg(target_arch = "x86_64")]
use nyxia_hle::GuestEntryOutcome;
use nyxia_hle::{
    BootOptions, ExportRegistry, KernelContext, LaunchPlan, LoadOptions, ModuleManager,
    lookup_module_base_for_pc,
};
use nyxia_os::{HostClock, HostMemory, default_clock, default_memory};
use nyxia_vfs::{SzvdReader, TitleVfs, VfsNodeKind, normalize_path};

/// Maximum size in bytes for `MicrosoftGame.config` reads to prevent OOM on malformed archives.
const MAX_CONFIG_BYTES: usize = 512 * 1024;
/// Poll slice for the `--dump-first-frame` watcher loop (paired with instant condvar wake).
const FIRST_FRAME_POLL_SLICE: Duration = Duration::from_millis(25);

/// Result of optional `--dump-first-frame` capture for a boot probe.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct FirstFrameDumpOutcome {
    pub(crate) frames_presented: u64,
    pub(crate) first_frame_dumped: bool,
    pub(crate) first_frame_dimensions: Option<[u32; 2]>,
    /// Sanitized non-fatal dump error category (never contains host paths or serialized into JSON).
    pub(crate) error: Option<String>,
}

/// Result of optional `--dump-first-nonblack-frame` capture for a boot probe.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct FirstNonBlackFrameDumpOutcome {
    pub(crate) frames_presented: u64,
    pub(crate) first_nonblack_frame_dumped: bool,
    pub(crate) first_nonblack_frame_dimensions: Option<[u32; 2]>,
    pub(crate) first_nonblack_frame_index: Option<u64>,
    /// Sanitized non-fatal dump error category (never contains host paths or serialized into JSON).
    pub(crate) error: Option<String>,
}

/// Result of a single `--dump-frame-at <FRAME=PATH>` target.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct FrameAtDumpOutcome {
    pub(crate) target_frame: u64,
    pub(crate) dumped: bool,
    pub(crate) captured_frame_index: Option<u64>,
    pub(crate) dimensions: Option<[u32; 2]>,
    /// Sanitized non-fatal dump error category (never contains host paths or serialized into JSON).
    pub(crate) error: Option<String>,
}

/// Combined result of optional `--dump-last-frame` and `--dump-frame-at` captures for a boot probe.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct LateFrameDumpOutcome {
    pub(crate) frames_presented: u64,
    pub(crate) last_frame_dumped: bool,
    pub(crate) last_frame_dimensions: Option<[u32; 2]>,
    pub(crate) last_frame_index: Option<u64>,
    /// Sanitized non-fatal `--dump-last-frame` error category (never contains host paths).
    pub(crate) last_frame_error: Option<String>,
    pub(crate) frame_at: Vec<FrameAtDumpOutcome>,
}

impl LateFrameDumpOutcome {
    pub(crate) fn summary_entries(&self) -> Vec<FrameAtDumpSummary> {
        self.frame_at
            .iter()
            .map(|entry| FrameAtDumpSummary {
                target_frame: entry.target_frame,
                dumped: entry.dumped,
                captured_frame_index: entry.captured_frame_index,
                dimensions: entry.dimensions,
            })
            .collect()
    }
}

/// Map a dump error to a privacy-safe category string that never includes host or temp paths.
fn sanitize_dump_error_for(err: &anyhow::Error, flag: &str) -> String {
    for cause in err.chain() {
        if let Some(io_err) = cause.downcast_ref::<std::io::Error>() {
            return format!("{flag} I/O error ({:?})", io_err.kind());
        }
    }
    let msg = format!("{err:#}");
    if msg.contains("temp file") && msg.contains("attempts") {
        format!("{flag} temp file collision limit exceeded")
    } else if msg.contains("path must name a file") {
        format!("{flag} path must name a file")
    } else if msg.contains("zero dimension") {
        "presented frame has zero dimension".to_string()
    } else if msg.contains("dimensions overflow") {
        "presented frame dimensions overflow".to_string()
    } else if msg.contains("RGBA8 length mismatch") || msg.contains("RGBA length mismatch") {
        "presented frame RGBA8 length mismatch".to_string()
    } else if msg.contains("dump watcher thread") {
        format!("{flag} watcher spawn failed")
    } else {
        format!("{flag} failed")
    }
}

/// Map a `--dump-first-frame` error to a privacy-safe category string.
fn sanitize_dump_error(err: &anyhow::Error) -> String {
    sanitize_dump_error_for(err, "--dump-first-frame")
}

fn format_first_frame_dump_line(outcome: &FirstFrameDumpOutcome) -> String {
    if let Some([w, h]) = outcome.first_frame_dimensions
        && outcome.first_frame_dumped
    {
        format!(
            "First Frame Dump: SAVED ({w}x{h}, frames_presented={})\n",
            outcome.frames_presented
        )
    } else if let Some(err) = &outcome.error {
        format!("First Frame Dump: ERROR ({err})\n")
    } else {
        format!(
            "First Frame Dump: NONE ({} frames presented)\n",
            outcome.frames_presented
        )
    }
}

fn format_first_nonblack_frame_dump_line(outcome: &FirstNonBlackFrameDumpOutcome) -> String {
    if let Some([w, h]) = outcome.first_nonblack_frame_dimensions
        && let Some(idx) = outcome.first_nonblack_frame_index
        && outcome.first_nonblack_frame_dumped
    {
        format!(
            "First Non-Black Frame Dump: SAVED ({w}x{h}, frame_index={idx}, frames_presented={})\n",
            outcome.frames_presented
        )
    } else if let Some(err) = &outcome.error {
        format!("First Non-Black Frame Dump: ERROR ({err})\n")
    } else {
        format!(
            "First Non-Black Frame Dump: NONE ({} frames presented)\n",
            outcome.frames_presented
        )
    }
}

fn format_last_frame_dump_line(outcome: &LateFrameDumpOutcome) -> String {
    if let Some([w, h]) = outcome.last_frame_dimensions
        && let Some(idx) = outcome.last_frame_index
        && outcome.last_frame_dumped
    {
        format!(
            "Last Frame Dump: SAVED ({w}x{h}, frame_index={idx}, frames_presented={})\n",
            outcome.frames_presented
        )
    } else if let Some(err) = &outcome.last_frame_error {
        format!("Last Frame Dump: ERROR ({err})\n")
    } else {
        format!(
            "Last Frame Dump: NONE ({} frames presented)\n",
            outcome.frames_presented
        )
    }
}

fn format_frame_at_dump_lines(outcome: &LateFrameDumpOutcome) -> String {
    let mut out = String::new();
    for entry in &outcome.frame_at {
        if let Some([w, h]) = entry.dimensions
            && let Some(idx) = entry.captured_frame_index
            && entry.dumped
        {
            let _ = writeln!(
                out,
                "Frame-At Dump (target={}): SAVED ({w}x{h}, frame_index={idx}, frames_presented={})",
                entry.target_frame, outcome.frames_presented
            );
        } else if let Some(err) = &entry.error {
            let _ = writeln!(
                out,
                "Frame-At Dump (target={}): ERROR ({err})",
                entry.target_frame
            );
        } else {
            let _ = writeln!(
                out,
                "Frame-At Dump (target={}): NONE ({} frames presented)",
                entry.target_frame, outcome.frames_presented
            );
        }
    }
    out
}

/// Validate and encode a single `PresentedFrame` as an 8-bit RGBA PNG.
fn encode_frame_png(frame: &PresentedFrame) -> Result<([u32; 2], Vec<u8>)> {
    anyhow::ensure!(
        frame.width > 0 && frame.height > 0,
        "presented frame has zero dimension ({}x{})",
        frame.width,
        frame.height
    );
    let expected = (frame.width as usize)
        .checked_mul(frame.height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "presented frame dimensions overflow ({}x{})",
                frame.width,
                frame.height
            )
        })?;
    anyhow::ensure!(
        frame.rgba8.len() == expected,
        "presented frame RGBA8 length mismatch: got {}, expected {expected}",
        frame.rgba8.len()
    );
    let png = crate::headless_png::encode_rgba_png(
        frame.width as usize,
        frame.height as usize,
        &frame.rgba8,
    )?;
    Ok(([frame.width, frame.height], png))
}

/// Validate, encode, and atomically persist a single `PresentedFrame` as an 8-bit RGBA PNG.
fn write_frame_png_atomic_for(path: &Path, frame: &PresentedFrame, flag: &str) -> Result<[u32; 2]> {
    let (dims, png) = encode_frame_png(frame)?;
    write_bytes_atomic(path, &png, flag, true)?;
    Ok(dims)
}

fn record_first_frame_attempt(
    path: &Path,
    sink: &FrameSink,
    frame: &PresentedFrame,
    state: &Mutex<FirstFrameDumpOutcome>,
) {
    let result = write_frame_png_atomic_for(path, frame, "--dump-first-frame");
    let frames_presented = sink.frame_count();
    let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
    guard.frames_presented = frames_presented;
    match result {
        Ok(dims) => {
            guard.first_frame_dumped = true;
            guard.first_frame_dimensions = Some(dims);
            guard.error = None;
        }
        Err(err) => {
            guard.first_frame_dumped = false;
            guard.first_frame_dimensions = None;
            guard.error = Some(sanitize_dump_error(&err));
        }
    }
}

fn record_first_nonblack_frame_attempt(
    path: &Path,
    sink: &FrameSink,
    frame_index: u64,
    frame: &PresentedFrame,
    state: &Mutex<FirstNonBlackFrameDumpOutcome>,
) {
    let result = write_frame_png_atomic_for(path, frame, "--dump-first-nonblack-frame");
    let frames_presented = sink.frame_count();
    let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
    guard.frames_presented = frames_presented;
    match result {
        Ok(dims) => {
            guard.first_nonblack_frame_dumped = true;
            guard.first_nonblack_frame_dimensions = Some(dims);
            guard.first_nonblack_frame_index = Some(frame_index);
            guard.error = None;
        }
        Err(err) => {
            guard.first_nonblack_frame_dumped = false;
            guard.first_nonblack_frame_dimensions = None;
            guard.first_nonblack_frame_index = None;
            guard.error = Some(sanitize_dump_error_for(&err, "--dump-first-nonblack-frame"));
        }
    }
}

/// RAII background watcher that persists the first presented frame immediately on publish.
///
/// Uses a private stop flag with short `wait_for_frame` slices rather than
/// `frame_sink.request_stop()` so swapchain `Present` is never disturbed.
pub(crate) struct FirstFrameDumper {
    frame_sink: Arc<FrameSink>,
    output_path: PathBuf,
    stop: Arc<AtomicBool>,
    state: Arc<Mutex<FirstFrameDumpOutcome>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl FirstFrameDumper {
    pub(crate) fn spawn(frame_sink: Arc<FrameSink>, output_path: PathBuf) -> Result<Self> {
        frame_sink.enable_first_frame_capture();
        let stop = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(FirstFrameDumpOutcome::default()));
        let worker_sink = Arc::clone(&frame_sink);
        let worker_path = output_path.clone();
        let worker_stop = Arc::clone(&stop);
        let worker_state = Arc::clone(&state);
        let worker = std::thread::Builder::new()
            .name("nyxia-first-frame-dump".to_string())
            .spawn(move || {
                loop {
                    if worker_sink
                        .wait_for_frame(1, FIRST_FRAME_POLL_SLICE)
                        .is_some()
                    {
                        if let Some(frame) = worker_sink.first_frame() {
                            record_first_frame_attempt(
                                &worker_path,
                                &worker_sink,
                                &frame,
                                &worker_state,
                            );
                        }
                        return;
                    }
                    if worker_stop.load(Ordering::Acquire) {
                        return;
                    }
                }
            })
            .map_err(|e| anyhow::Error::new(e).context("spawn first-frame dump watcher thread"))?;
        Ok(Self {
            frame_sink,
            output_path,
            stop,
            state,
            worker: Some(worker),
        })
    }

    pub(crate) fn finish(&mut self) -> FirstFrameDumpOutcome {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        let needs_final_attempt = {
            let guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            !guard.first_frame_dumped && guard.error.is_none()
        };
        if needs_final_attempt && let Some(frame) = self.frame_sink.first_frame() {
            record_first_frame_attempt(&self.output_path, &self.frame_sink, &frame, &self.state);
        }
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        guard.frames_presented = self.frame_sink.frame_count();
        guard.clone()
    }
}

impl Drop for FirstFrameDumper {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// RAII background watcher that persists the first non-black presented frame immediately on publish.
///
/// Uses a private stop flag with short `wait_for_first_nonblack_frame` slices rather than
/// `frame_sink.request_stop()` so swapchain `Present` is never disturbed.
pub(crate) struct FirstNonBlackFrameDumper {
    frame_sink: Arc<FrameSink>,
    output_path: PathBuf,
    stop: Arc<AtomicBool>,
    state: Arc<Mutex<FirstNonBlackFrameDumpOutcome>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl FirstNonBlackFrameDumper {
    pub(crate) fn spawn(frame_sink: Arc<FrameSink>, output_path: PathBuf) -> Result<Self> {
        frame_sink.enable_first_nonblack_frame_capture();
        let stop = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(FirstNonBlackFrameDumpOutcome::default()));
        let worker_sink = Arc::clone(&frame_sink);
        let worker_path = output_path.clone();
        let worker_stop = Arc::clone(&stop);
        let worker_state = Arc::clone(&state);
        let worker = std::thread::Builder::new()
            .name("nyxia-first-nonblack-frame-dump".to_string())
            .spawn(move || {
                loop {
                    if let Some((index, frame)) =
                        worker_sink.wait_for_first_nonblack_frame(FIRST_FRAME_POLL_SLICE)
                    {
                        record_first_nonblack_frame_attempt(
                            &worker_path,
                            &worker_sink,
                            index,
                            &frame,
                            &worker_state,
                        );
                        return;
                    }
                    if worker_stop.load(Ordering::Acquire) {
                        return;
                    }
                }
            })
            .map_err(|e| {
                anyhow::Error::new(e).context("spawn first-nonblack-frame dump watcher thread")
            })?;
        Ok(Self {
            frame_sink,
            output_path,
            stop,
            state,
            worker: Some(worker),
        })
    }

    pub(crate) fn finish(&mut self) -> FirstNonBlackFrameDumpOutcome {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        let needs_final_attempt = {
            let guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            !guard.first_nonblack_frame_dumped && guard.error.is_none()
        };
        if needs_final_attempt {
            self.frame_sink.flush_pending_readbacks();
        }
        if needs_final_attempt && let Some((index, frame)) = self.frame_sink.first_nonblack_frame()
        {
            record_first_nonblack_frame_attempt(
                &self.output_path,
                &self.frame_sink,
                index,
                &frame,
                &self.state,
            );
        }
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        guard.frames_presented = self.frame_sink.frame_count();
        guard.clone()
    }
}

impl Drop for FirstNonBlackFrameDumper {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn persist_frame_at_batch_with_encoded(
    sink: &FrameSink,
    frame_index: u64,
    encoded: &Result<([u32; 2], Vec<u8>)>,
    targets: &[(u64, PathBuf)],
    start_idx: usize,
    state: &Mutex<LateFrameDumpOutcome>,
) {
    let frames_presented = sink.frame_count();
    let results: Vec<Result<[u32; 2]>> = match encoded {
        Ok((dims, png)) => targets
            .iter()
            .map(|(_, path)| write_bytes_atomic(path, png, "--dump-frame-at", true).map(|()| *dims))
            .collect(),
        Err(err) => {
            let msg = sanitize_dump_error_for(err, "--dump-frame-at");
            (0..targets.len())
                .map(|_| Err(anyhow::anyhow!("{msg}")))
                .collect()
        }
    };
    let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
    guard.frames_presented = frames_presented;
    for (offset, res) in results.into_iter().enumerate() {
        let Some(slot) = guard.frame_at.get_mut(start_idx + offset) else {
            continue;
        };
        match res {
            Ok(dims) => {
                slot.dumped = true;
                slot.captured_frame_index = Some(frame_index);
                slot.dimensions = Some(dims);
                slot.error = None;
            }
            Err(err) => {
                slot.dumped = false;
                slot.captured_frame_index = None;
                slot.dimensions = None;
                slot.error = Some(match encoded {
                    Ok(_) => sanitize_dump_error_for(&err, "--dump-frame-at"),
                    Err(_) => err.to_string(),
                });
            }
        }
    }
}

fn persist_last_frame_with_encoded(
    path: &Path,
    sink: &FrameSink,
    frame_index: u64,
    encoded: &Result<([u32; 2], Vec<u8>)>,
    state: &Mutex<LateFrameDumpOutcome>,
) {
    let result = match encoded {
        Ok((dims, png)) => write_bytes_atomic(path, png, "--dump-last-frame", true).map(|()| *dims),
        Err(err) => Err(anyhow::anyhow!(
            "{}",
            sanitize_dump_error_for(err, "--dump-last-frame")
        )),
    };
    let frames_presented = sink.frame_count();
    let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
    guard.frames_presented = frames_presented;
    match result {
        Ok(dims) => {
            guard.last_frame_dumped = true;
            guard.last_frame_dimensions = Some(dims);
            guard.last_frame_index = Some(frame_index);
            guard.last_frame_error = None;
        }
        Err(err) => {
            guard.last_frame_dumped = false;
            guard.last_frame_dimensions = None;
            guard.last_frame_index = None;
            guard.last_frame_error = Some(match encoded {
                Ok(_) => sanitize_dump_error_for(&err, "--dump-last-frame"),
                Err(_) => err.to_string(),
            });
        }
    }
}

/// Unified RAII watcher for `--dump-last-frame` and repeatable `--dump-frame-at <FRAME=PATH>`.
///
/// Acquires continuous readback demand on the [`FrameSink`] only while active. When only
/// `--dump-frame-at` targets are configured, the readback guard moves into the watcher thread so
/// demand is released immediately after the last target is written (returning presentation to the
/// zero-readback fast path). When `--dump-last-frame` is set, no per-frame PNG encoding occurs:
/// only the final published frame is encoded and persisted once at shutdown after
/// [`FrameSink::flush_pending_readbacks`].
pub(crate) struct LateFrameDumper {
    frame_sink: Arc<FrameSink>,
    last_frame_path: Option<PathBuf>,
    frame_at_targets: Vec<(u64, PathBuf)>,
    readback_guard: Option<nyxia_d3d12::dxgi::FrameSinkReadbackGuard>,
    stop: Arc<AtomicBool>,
    state: Arc<Mutex<LateFrameDumpOutcome>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl LateFrameDumper {
    /// Spawn a watcher for sorted `(target_frame, path)` entries and/or an optional final frame.
    ///
    /// Callers must pass `frame_at_targets` sorted by ascending `target_frame` without duplicates
    /// and should only call this when `last_frame_path.is_some() || !frame_at_targets.is_empty()`.
    pub(crate) fn spawn(
        frame_sink: Arc<FrameSink>,
        last_frame_path: Option<PathBuf>,
        frame_at_targets: Vec<(u64, PathBuf)>,
    ) -> Result<Self> {
        debug_assert!(
            last_frame_path.is_some() || !frame_at_targets.is_empty(),
            "LateFrameDumper::spawn requires at least one requested output"
        );
        let initial_outcome = LateFrameDumpOutcome {
            frame_at: frame_at_targets
                .iter()
                .map(|(target_frame, _)| FrameAtDumpOutcome {
                    target_frame: *target_frame,
                    ..FrameAtDumpOutcome::default()
                })
                .collect(),
            ..LateFrameDumpOutcome::default()
        };
        let guard = frame_sink.acquire_continuous_readback();
        let stop = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(initial_outcome));

        let (readback_guard, worker) = if frame_at_targets.is_empty() {
            // `--dump-last-frame` alone needs no watcher thread and zero per-frame PNG encoding.
            (Some(guard), None)
        } else {
            let (owner_guard, worker_guard) = if last_frame_path.is_some() {
                (Some(guard), None)
            } else {
                (None, Some(guard))
            };
            let worker_sink = Arc::clone(&frame_sink);
            let worker_targets = frame_at_targets.clone();
            let worker_stop = Arc::clone(&stop);
            let worker_state = Arc::clone(&state);
            let handle = std::thread::Builder::new()
                .name("nyxia-late-frame-dump".to_string())
                .spawn(move || {
                    let _worker_guard = worker_guard;
                    let mut next_idx = 0usize;
                    let mut last_seen_count = 0u64;
                    while next_idx < worker_targets.len() {
                        let before = worker_sink.frame_count();
                        if let Some(frame) = worker_sink.wait_for_frame(
                            last_seen_count.saturating_add(1),
                            FIRST_FRAME_POLL_SLICE,
                        ) {
                            last_seen_count = before.max(last_seen_count.saturating_add(1));
                            if frame.frame_index >= worker_targets[next_idx].0 {
                                let end_idx = next_idx
                                    + worker_targets[next_idx..]
                                        .iter()
                                        .take_while(|(t, _)| frame.frame_index >= *t)
                                        .count();
                                let encoded = encode_frame_png(&frame);
                                persist_frame_at_batch_with_encoded(
                                    &worker_sink,
                                    frame.frame_index,
                                    &encoded,
                                    &worker_targets[next_idx..end_idx],
                                    next_idx,
                                    &worker_state,
                                );
                                next_idx = end_idx;
                            }
                            continue;
                        }
                        if worker_stop.load(Ordering::Acquire) || worker_sink.is_stop_requested() {
                            return;
                        }
                    }
                    // `_worker_guard` drops here, releasing continuous readback demand immediately
                    // once all `--dump-frame-at` targets are settled without `--dump-last-frame`.
                })
                .map_err(|e| {
                    anyhow::Error::new(e).context("spawn late-frame dump watcher thread")
                })?;
            (owner_guard, Some(handle))
        };

        Ok(Self {
            frame_sink,
            last_frame_path,
            frame_at_targets,
            readback_guard,
            stop,
            state,
            worker,
        })
    }

    pub(crate) fn finish(&mut self) -> LateFrameDumpOutcome {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        let (pending_indices, needs_last_frame) = {
            let guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let pending: Vec<usize> = guard
                .frame_at
                .iter()
                .enumerate()
                .filter_map(|(idx, entry)| (!entry.dumped && entry.error.is_none()).then_some(idx))
                .collect();
            let needs_last = self.last_frame_path.is_some()
                && !guard.last_frame_dumped
                && guard.last_frame_error.is_none();
            (pending, needs_last)
        };
        if !pending_indices.is_empty() || needs_last_frame {
            self.frame_sink.flush_pending_readbacks();
        }
        // Release continuous readback demand once pending readbacks have drained.
        drop(self.readback_guard.take());

        if (!pending_indices.is_empty() || needs_last_frame)
            && let Some(frame) = self.frame_sink.latest_frame()
        {
            let matched_targets: Vec<(usize, (u64, PathBuf))> = pending_indices
                .into_iter()
                .filter_map(|idx| {
                    let target = self.frame_at_targets.get(idx)?;
                    (frame.frame_index >= target.0).then(|| (idx, target.clone()))
                })
                .collect();
            if !matched_targets.is_empty() || needs_last_frame {
                let encoded = encode_frame_png(&frame);
                for (idx, target) in matched_targets {
                    persist_frame_at_batch_with_encoded(
                        &self.frame_sink,
                        frame.frame_index,
                        &encoded,
                        std::slice::from_ref(&target),
                        idx,
                        &self.state,
                    );
                }
                if needs_last_frame && let Some(last_path) = self.last_frame_path.as_deref() {
                    persist_last_frame_with_encoded(
                        last_path,
                        &self.frame_sink,
                        frame.frame_index,
                        &encoded,
                        &self.state,
                    );
                }
            }
        }
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        guard.frames_presented = self.frame_sink.frame_count();
        guard.clone()
    }
}

impl Drop for LateFrameDumper {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        drop(self.readback_guard.take());
    }
}

struct DumpFinalizeGuard<'a> {
    dumper: Option<FirstFrameDumper>,
    nonblack_dumper: Option<FirstNonBlackFrameDumper>,
    late_dumper: Option<LateFrameDumper>,
    frame_sink: Option<Arc<FrameSink>>,
    outcome: &'a mut FirstFrameDumpOutcome,
    nonblack_outcome: &'a mut FirstNonBlackFrameDumpOutcome,
    late_outcome: &'a mut LateFrameDumpOutcome,
    finalized: bool,
}

impl DumpFinalizeGuard<'_> {
    fn finalize(&mut self) {
        if self.finalized {
            return;
        }
        self.finalized = true;
        if let Some(sink) = self.frame_sink.as_ref() {
            sink.flush_pending_readbacks();
        }
        if let Some(mut dumper) = self.dumper.take() {
            let spawn_error = self.outcome.error.clone();
            let mut result = dumper.finish();
            if result.error.is_none() {
                result.error = spawn_error;
            }
            *self.outcome = result;
        } else if let Some(sink) = self.frame_sink.as_ref() {
            self.outcome.frames_presented = sink.frame_count();
        }
        if let Some(mut dumper) = self.nonblack_dumper.take() {
            let spawn_error = self.nonblack_outcome.error.clone();
            let mut result = dumper.finish();
            if result.error.is_none() {
                result.error = spawn_error;
            }
            *self.nonblack_outcome = result;
        } else if let Some(sink) = self.frame_sink.as_ref() {
            self.nonblack_outcome.frames_presented = sink.frame_count();
        }
        if let Some(mut dumper) = self.late_dumper.take() {
            *self.late_outcome = dumper.finish();
        } else if let Some(sink) = self.frame_sink.as_ref() {
            self.late_outcome.frames_presented = sink.frame_count();
        }
    }
}

impl Drop for DumpFinalizeGuard<'_> {
    fn drop(&mut self) {
        self.finalize();
    }
}

/// Elapsed milliseconds of the last `BootStage::Entry` timeout phase: measured from
/// immediately before `recv_timeout` through the report append and non-blocking teardown.
#[cfg(test)]
static LAST_TIMEOUT_PHASE_MS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);

/// Execution stage for `--boot-probe`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub(crate) enum BootStage {
    /// Map all modules, apply relocations and eager/delay IATs, and verify `.pdata` spans without running guest code.
    Map,
    /// Map modules and execute static TLS callbacks and `DllMain(DLL_PROCESS_ATTACH)` / `DLL_PROCESS_DETACH`.
    Init,
    /// Run `Init` and invoke the guest entry point on a timeout-bounded worker thread.
    Entry,
}

impl BootStage {
    /// Return the exact lowercase stage token used in JSON and `[nyxia-boot]` stdout lines.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            BootStage::Map => "map",
            BootStage::Init => "init",
            BootStage::Entry => "entry",
        }
    }
}

/// Build the full HLE [`ExportRegistry`] covering kernel/CRT and D3D12 exports.
pub(crate) fn build_full_hle_registry() -> ExportRegistry {
    let mut registry = ExportRegistry::new();
    nyxia_hle::register_kernel_exports(&mut registry);
    for &(module, symbol, addr) in nyxia_d3d12::d3d12_export_table() {
        registry.register_fn(module, symbol, addr);
    }
    registry
}

/// Audit PE32+ imports for a raw `.exe`/`.dll` file or a `.szvd` virtual disk.
pub(crate) fn run_audit_imports(path: &Path) -> Result<String> {
    let registry = build_full_hle_registry();
    let is_szvd = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("szvd"));
    if is_szvd {
        let vfs = SzvdReader::open(path)
            .map_err(|e| anyhow::anyhow!("open .szvd '{}': {e}", path.display()))?;
        let audit = nyxia_hle::audit_vfs_imports(&vfs, &registry)
            .map_err(|e| anyhow::anyhow!("audit .szvd '{}': {e}", path.display()))?;
        let mut out = String::new();
        let _ = writeln!(out, "SZVD Import Audit: {}", path.display());
        out.push_str(&audit.format_report());
        let missing = audit.deduplicated_missing_symbols();
        out.push_str("\nDeduplicated Missing Symbols:\n");
        if missing.is_empty() {
            out.push_str("  None (0 missing)\n");
        } else {
            for ((dll, symbol), count) in missing {
                let _ = writeln!(out, "  {dll}!{symbol} (x{count})");
            }
        }
        Ok(out)
    } else {
        let bytes = std::fs::read(path)
            .map_err(|e| anyhow::anyhow!("read PE '{}': {e}", path.display()))?;
        let label = path.display().to_string();
        let audit = nyxia_hle::audit_pe_imports_with_registry(&bytes, &registry, Some(&label))
            .map_err(|e| anyhow::anyhow!("audit PE '{}': {e}", path.display()))?;
        Ok(audit.format_report())
    }
}

/// Run a dry-run PE32+ loader readiness plan (`LaunchPlan`) on a `.szvd` archive.
pub(crate) fn run_dry_run_boot(path: &Path, entry_override: Option<&str>) -> Result<String> {
    let vfs = SzvdReader::open(path)
        .map_err(|e| anyhow::anyhow!("open .szvd '{}': {e}", path.display()))?;
    let all_files = collect_vfs_files_sorted(&vfs)?;
    let entry_path = resolve_entry_executable(&vfs, &all_files, entry_override)?;
    let search_dirs = collect_search_dirs(&entry_path);
    let registry = build_full_hle_registry();
    let plan = nyxia_hle::dry_run_load_plan_from_vfs(&vfs, &entry_path, &registry, &search_dirs)
        .map_err(|e| {
            anyhow::anyhow!(
                "dry-run boot '{}' (entry '{entry_path}'): {e}",
                path.display()
            )
        })?;
    Ok(format_launch_plan(&plan))
}

/// RAII guard that configures `nyxia_hle` stderr tracing for the scope of a boot probe
/// and restores the prior setting on drop.
struct HleTraceStderrGuard {
    prev: bool,
}

impl HleTraceStderrGuard {
    fn new(enabled: bool) -> Self {
        let prev = nyxia_hle::hle_trace_stderr_enabled();
        nyxia_hle::set_hle_trace_stderr(enabled);
        Self { prev }
    }
}

impl Drop for HleTraceStderrGuard {
    fn drop(&mut self) {
        nyxia_hle::set_hle_trace_stderr(self.prev);
    }
}

fn append_recent_hle_calls(out: &mut String) {
    let calls = nyxia_hle::recent_hle_calls(32);
    out.push_str("Recent HLE Calls:\n");
    if calls.is_empty() {
        out.push_str("  (none)\n");
    } else {
        for call in calls {
            let _ = writeln!(out, "  {call}");
        }
    }
}

fn append_thread_summary(out: &mut String, summary: &nyxia_hle::handles::ThreadSummary) {
    let _ = writeln!(
        out,
        "Thread Summary: created={} running={} suspended={} exited={} open_thread_handles={} unknown={} table_contended={}",
        summary.created,
        summary.running,
        summary.suspended,
        summary.exited,
        summary.open_thread_handles,
        summary.unknown,
        summary.table_contended
    );
    if summary.table_contended {
        out.push_str("Pending Thread Handles: (unavailable)\n");
        return;
    }
    if summary.open_thread_handles == 0 {
        out.push_str("Pending Thread Handles: (none)\n");
        return;
    }
    let shown = summary
        .pending_handles
        .iter()
        .map(|handle| format!("{handle:#x}"))
        .collect::<Vec<_>>()
        .join(", ");
    let extra = summary
        .open_thread_handles
        .saturating_sub(summary.pending_handles.len());
    if extra > 0 {
        let _ = writeln!(out, "Pending Thread Handles: {shown} (+{extra} more)");
    } else {
        let _ = writeln!(out, "Pending Thread Handles: {shown}");
    }
}

struct SessionHostShutdownGuard {
    host: Option<Arc<SessionHostGpu>>,
    pipeline_cache_saver: Option<PipelineCacheSaver>,
    shader_cache_saver: Option<ShaderCacheSaver>,
    shader_cache_out: Option<Arc<std::sync::Mutex<Option<ShaderCacheSummary>>>>,
    quiesce: bool,
}

impl SessionHostShutdownGuard {
    fn shutdown_now(&mut self, quiesce: bool) {
        if let Some(host) = self.host.take() {
            host.shutdown_quiesce(quiesce);
        }
        if let Some(mut saver) = self.pipeline_cache_saver.take() {
            saver.save_once();
        }
        if let Some(mut saver) = self.shader_cache_saver.take() {
            saver.save_once();
            if let Some(slot) = &self.shader_cache_out {
                *slot.lock().unwrap_or_else(|p| p.into_inner()) = Some(saver.summary());
            }
        }
    }
}

impl Drop for SessionHostShutdownGuard {
    fn drop(&mut self) {
        self.shutdown_now(self.quiesce);
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn fault_exception_name(code: u32) -> &'static str {
    match code {
        nyxia_hle::EXCEPTION_ACCESS_VIOLATION => "EXCEPTION_ACCESS_VIOLATION",
        nyxia_hle::EXCEPTION_ILLEGAL_INSTRUCTION => "EXCEPTION_ILLEGAL_INSTRUCTION",
        nyxia_hle::EXCEPTION_INT_DIVIDE_BY_ZERO => "EXCEPTION_INT_DIVIDE_BY_ZERO",
        nyxia_hle::EXCEPTION_PRIV_INSTRUCTION => "EXCEPTION_PRIV_INSTRUCTION",
        nyxia_hle::EXCEPTION_STACK_OVERFLOW => "EXCEPTION_STACK_OVERFLOW",
        nyxia_hle::EXCEPTION_BREAKPOINT => "EXCEPTION_BREAKPOINT",
        nyxia_hle::EXCEPTION_SINGLE_STEP => "EXCEPTION_SINGLE_STEP",
        _ => "UNKNOWN_EXCEPTION",
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) fn fault_exception_name(_code: u32) -> &'static str {
    "UNKNOWN_EXCEPTION"
}

pub(crate) fn format_worker_fault_line(
    count: u64,
    fault: nyxia_hle::kernel::GuestFaultInfo,
) -> String {
    let name = fault_exception_name(fault.exception_code);
    match lookup_module_base_for_pc(fault.rip).map(|base| fault.rip.saturating_sub(base)) {
        Some(rva) => format!(
            "Worker Faults Recovered: count={count} first_tid={} exception=0x{:08X} [{name}] rva=0x{rva:X}",
            fault.thread_id, fault.exception_code
        ),
        None => format!(
            "Worker Faults Recovered: count={count} first_tid={} exception=0x{:08X} [{name}]",
            fault.thread_id, fault.exception_code
        ),
    }
}

pub(crate) fn thread_summary_has_live_threads(summary: &nyxia_hle::handles::ThreadSummary) -> bool {
    summary.table_contended
        || summary.running > 0
        || summary.suspended > 0
        || summary.unknown > 0
        || summary.created > summary.exited as u64
}

/// Structured facts collected alongside the human-readable boot-probe report.
pub(crate) struct BootProbeFacts {
    status: BootProbeStatus,
    exit_code: Option<i32>,
    fault_exception_code: Option<u32>,
    entry: String,
    gpu_runtime: GpuRuntimeKind,
    faults: BootFaultSummary,
    hle_recent_calls_retained: usize,
    gpu_milestones: BootGpuMilestonesSummary,
    host_resources: Option<HostResourcesSummary>,
    fssm_shader_compilation: FssmShaderCompilationSummary,
    upload_flush: UploadFlushSummary,
    pipeline_cache: Option<PipelineCacheSummary>,
    shader_cache: Option<ShaderCacheSummary>,
}

fn counter_summary_from_snapshot(
    snapshot: nyxia_d3d12::ResourceCounterSnapshot,
) -> ResourceCounterSummary {
    ResourceCounterSummary {
        live: snapshot.live,
        peak: snapshot.peak,
        created: snapshot.created,
        destroyed: snapshot.destroyed,
    }
}

pub(crate) fn host_resources_summary_from_stats(
    stats: nyxia_d3d12::SessionHostResourceStats,
) -> HostResourcesSummary {
    HostResourcesSummary {
        command_lists: counter_summary_from_snapshot(stats.command_lists),
        buffers: counter_summary_from_snapshot(stats.buffers),
        textures: counter_summary_from_snapshot(stats.textures),
        texture_views: counter_summary_from_snapshot(stats.texture_views),
        graphics_pipelines: counter_summary_from_snapshot(stats.graphics_pipelines),
        compute_pipelines: counter_summary_from_snapshot(stats.compute_pipelines),
        heaps: counter_summary_from_snapshot(stats.heaps),
        descriptor_heaps: counter_summary_from_snapshot(stats.descriptor_heaps),
        fences: counter_summary_from_snapshot(stats.fences),
        root_signatures: counter_summary_from_snapshot(stats.root_signatures),
        live_buffer_bytes: stats.live_buffer_bytes,
        peak_buffer_bytes: stats.peak_buffer_bytes,
        live_texture_estimated_bytes: stats.live_texture_estimated_bytes,
        peak_texture_estimated_bytes: stats.peak_texture_estimated_bytes,
        live_heap_bytes: stats.live_heap_bytes,
        peak_heap_bytes: stats.peak_heap_bytes,
    }
}

pub(crate) fn fssm_summary_delta(
    after: nyxia_d3d12::FssmEmitCounters,
    before: nyxia_d3d12::FssmEmitCounters,
) -> FssmShaderCompilationSummary {
    FssmShaderCompilationSummary {
        strict_ok: after.strict_ok.saturating_sub(before.strict_ok),
        approx_fallback_ok: after
            .approx_fallback_ok
            .saturating_sub(before.approx_fallback_ok),
        bvh_stub_fallback_ok: after
            .bvh_stub_fallback_ok
            .saturating_sub(before.bvh_stub_fallback_ok),
        approx_and_bvh_stub_ok: after
            .approx_and_bvh_stub_ok
            .saturating_sub(before.approx_and_bvh_stub_ok),
    }
}

struct HostResourcesSnapshotGuard<'a> {
    host: Option<Arc<SessionHostGpu>>,
    out: &'a mut Option<HostResourcesSummary>,
    finalized: bool,
}

impl HostResourcesSnapshotGuard<'_> {
    fn finalize(&mut self) -> Option<HostResourcesSummary> {
        if !self.finalized {
            self.finalized = true;
            *self.out = self
                .host
                .as_ref()
                .map(|host| host_resources_summary_from_stats(host.resource_stats()));
        }
        *self.out
    }
}

impl Drop for HostResourcesSnapshotGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

struct FssmEmitDeltaGuard<'a> {
    before: Option<nyxia_d3d12::FssmEmitCounters>,
    out: &'a mut FssmShaderCompilationSummary,
    finalized: bool,
}

impl FssmEmitDeltaGuard<'_> {
    fn finalize(&mut self) -> FssmShaderCompilationSummary {
        if !self.finalized {
            self.finalized = true;
            if let Some(before) = self.before {
                *self.out = fssm_summary_delta(nyxia_d3d12::fssm_emit_counters(), before);
            }
        }
        *self.out
    }
}

impl Drop for FssmEmitDeltaGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

pub(crate) fn milestones_summary_from_snapshot(
    snapshot: nyxia_d3d12::trace::GpuExecutionMilestonesSnapshot,
) -> BootGpuMilestonesSummary {
    BootGpuMilestonesSummary {
        successful_compute_psos: snapshot.successful_compute_psos,
        successful_graphics_psos: snapshot.successful_graphics_psos,
        compute_dispatches: snapshot.compute_dispatches,
        draw_calls: snapshot.draw_calls,
        command_list_submissions: snapshot.command_list_submissions,
        completed_gpu_submissions: snapshot.completed_gpu_submissions,
        presented_frames: snapshot.presented_frames,
        draw_calls_attempted: snapshot.draw_calls_attempted,
        draw_calls_rejected: snapshot.draw_calls_rejected,
        compute_dispatches_attempted: snapshot.compute_dispatches_attempted,
        compute_dispatches_rejected: snapshot.compute_dispatches_rejected,
        execute_indirect_calls: snapshot.execute_indirect_calls,
        render_target_clears: snapshot.render_target_clears,
        cmdlist_close_errors: snapshot.cmdlist_close_errors,
        cmdlist_reset_errors: snapshot.cmdlist_reset_errors,
    }
}

struct MilestoneDeltaGuard<'a> {
    before: Option<nyxia_d3d12::trace::GpuExecutionMilestonesSnapshot>,
    out: &'a mut BootGpuMilestonesSummary,
    finalized: bool,
}

impl MilestoneDeltaGuard<'_> {
    fn finalize(&mut self) -> BootGpuMilestonesSummary {
        if !self.finalized {
            self.finalized = true;
            if let Some(before) = self.before {
                let delta =
                    nyxia_d3d12::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
                *self.out = milestones_summary_from_snapshot(delta);
            }
        }
        *self.out
    }
}

impl Drop for MilestoneDeltaGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

pub(crate) fn upload_flush_summary_from_snapshot(
    snapshot: nyxia_d3d12::trace::UploadFlushSnapshot,
) -> UploadFlushSummary {
    UploadFlushSummary {
        upload_flush_calls: snapshot.upload_flush_calls,
        submit_flush_calls: snapshot.submit_flush_calls,
        unmap_flush_calls: snapshot.unmap_flush_calls,
        upload_flush_buffers: snapshot.upload_flush_buffers,
        upload_flush_bytes: snapshot.upload_flush_bytes,
        shadow_bytes: snapshot.shadow_bytes,
        guest_va_sync_bytes: snapshot.guest_va_sync_bytes,
        upload_flush_us: snapshot.upload_flush_us,
        max_submission_flush_bytes: snapshot.max_submission_flush_bytes,
        max_submission_flush_buffers: snapshot.max_submission_flush_buffers,
        max_submission_flush_us: snapshot.max_submission_flush_us,
        upload_flush_skipped_clean: snapshot.upload_flush_skipped_clean,
    }
}

struct UploadFlushDeltaGuard<'a> {
    before: Option<nyxia_d3d12::trace::UploadFlushSnapshot>,
    out: &'a mut UploadFlushSummary,
    finalized: bool,
}

impl UploadFlushDeltaGuard<'_> {
    fn finalize(&mut self) -> UploadFlushSummary {
        if !self.finalized {
            self.finalized = true;
            if let Some(before) = self.before {
                let delta =
                    nyxia_d3d12::trace::snapshot_upload_flush_stats().saturating_sub(before);
                *self.out = upload_flush_summary_from_snapshot(delta);
            }
        }
        *self.out
    }
}

impl Drop for UploadFlushDeltaGuard<'_> {
    fn drop(&mut self) {
        let _ = self.finalize();
    }
}

/// CLI options for [`run_boot_probe_cli`].
pub(crate) struct BootProbeCliOptions<'a> {
    pub(crate) path: &'a Path,
    pub(crate) entry: Option<&'a str>,
    pub(crate) stage: BootStage,
    pub(crate) timeout_ms: u64,
    pub(crate) device: Option<usize>,
    pub(crate) validation: bool,
    pub(crate) trace_hle: bool,
    pub(crate) verbosity: BootVerbosity,
    pub(crate) summary_json: Option<&'a Path>,
    pub(crate) d3d12_trace_enabled: bool,
    pub(crate) dump_first_frame: Option<&'a Path>,
    pub(crate) dump_first_nonblack_frame: Option<&'a Path>,
    pub(crate) dump_last_frame: Option<&'a Path>,
    pub(crate) dump_frame_at: &'a [(u64, PathBuf)],
    pub(crate) pipeline_cache: Option<&'a Path>,
    pub(crate) shader_cache: Option<&'a Path>,
}

/// Run a staged live multi-module Win64 boot probe on a `.szvd` virtual disk.
///
/// Compatibility wrapper preserving the legacy report-only signature for existing callers/tests;
/// the CLI path uses [`run_boot_probe_cli`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn run_boot_probe(
    path: &Path,
    entry_override: Option<&str>,
    stage: BootStage,
    timeout_ms: u64,
    device: Option<usize>,
    validation: bool,
    trace_hle: bool,
) -> Result<String> {
    run_boot_probe_with_facts(
        path,
        entry_override,
        stage,
        timeout_ms,
        device,
        validation,
        trace_hle,
    )
    .map(|(report, _facts)| report)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn run_boot_probe_with_facts(
    path: &Path,
    entry_override: Option<&str>,
    stage: BootStage,
    timeout_ms: u64,
    device: Option<usize>,
    validation: bool,
    trace_hle: bool,
) -> Result<(String, BootProbeFacts)> {
    let mut dump_outcome = FirstFrameDumpOutcome::default();
    let mut nonblack_dump_outcome = FirstNonBlackFrameDumpOutcome::default();
    let mut milestones_outcome = BootGpuMilestonesSummary::default();
    let mut host_resources_outcome = None;
    let mut fssm_outcome = FssmShaderCompilationSummary::default();
    let mut upload_flush_outcome = UploadFlushSummary::default();
    run_boot_probe_with_facts_and_dump(
        path,
        entry_override,
        stage,
        timeout_ms,
        device,
        validation,
        trace_hle,
        None,
        None,
        &mut dump_outcome,
        &mut nonblack_dump_outcome,
        &mut milestones_outcome,
        &mut host_resources_outcome,
        &mut fssm_outcome,
        &mut upload_flush_outcome,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_boot_probe_with_facts_and_dump(
    path: &Path,
    entry_override: Option<&str>,
    stage: BootStage,
    timeout_ms: u64,
    device: Option<usize>,
    validation: bool,
    trace_hle: bool,
    dump_first_frame: Option<&Path>,
    dump_first_nonblack_frame: Option<&Path>,
    dump_outcome: &mut FirstFrameDumpOutcome,
    nonblack_dump_outcome: &mut FirstNonBlackFrameDumpOutcome,
    milestones_outcome: &mut BootGpuMilestonesSummary,
    host_resources_outcome: &mut Option<HostResourcesSummary>,
    fssm_outcome: &mut FssmShaderCompilationSummary,
    upload_flush_outcome: &mut UploadFlushSummary,
) -> Result<(String, BootProbeFacts)> {
    let mut pipeline_cache_outcome = None;
    let mut shader_cache_outcome = None;
    let mut late_dump_outcome = LateFrameDumpOutcome::default();
    run_boot_probe_with_facts_and_dump_inner(
        path,
        entry_override,
        stage,
        timeout_ms,
        device,
        validation,
        trace_hle,
        dump_first_frame,
        dump_first_nonblack_frame,
        None,
        &[],
        None,
        None,
        dump_outcome,
        nonblack_dump_outcome,
        &mut late_dump_outcome,
        milestones_outcome,
        host_resources_outcome,
        fssm_outcome,
        upload_flush_outcome,
        &mut pipeline_cache_outcome,
        &mut shader_cache_outcome,
        #[cfg(test)]
        None,
        #[cfg(test)]
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_boot_probe_with_facts_and_dump_inner(
    path: &Path,
    entry_override: Option<&str>,
    stage: BootStage,
    timeout_ms: u64,
    device: Option<usize>,
    validation: bool,
    trace_hle: bool,
    dump_first_frame: Option<&Path>,
    dump_first_nonblack_frame: Option<&Path>,
    dump_last_frame: Option<&Path>,
    dump_frame_at: &[(u64, PathBuf)],
    pipeline_cache: Option<&Path>,
    shader_cache: Option<&Path>,
    dump_outcome: &mut FirstFrameDumpOutcome,
    nonblack_dump_outcome: &mut FirstNonBlackFrameDumpOutcome,
    late_dump_outcome: &mut LateFrameDumpOutcome,
    milestones_outcome: &mut BootGpuMilestonesSummary,
    host_resources_outcome: &mut Option<HostResourcesSummary>,
    fssm_outcome: &mut FssmShaderCompilationSummary,
    upload_flush_outcome: &mut UploadFlushSummary,
    pipeline_cache_outcome: &mut Option<PipelineCacheSummary>,
    shader_cache_outcome: &mut Option<ShaderCacheSummary>,
    #[cfg(test)] injected_host: Option<Arc<dyn HostGpu>>,
    #[cfg(test)] injected_frame_sink: Option<Arc<FrameSink>>,
) -> Result<(String, BootProbeFacts)> {
    if timeout_ms == 0 {
        bail!("--timeout-ms must be greater than 0");
    }
    // Refuse before opening the archive, starting GPU, or mapping guest images.
    #[cfg(not(target_arch = "x86_64"))]
    match stage {
        BootStage::Init => {
            bail!("native x86-64 guest execution (--stage init) requires an x86-64 host");
        }
        BootStage::Entry => {
            bail!("native x86-64 guest execution (--stage entry) requires an x86-64 host");
        }
        BootStage::Map => {}
    }
    if trace_hle {
        nyxia_hle::clear_hle_trace();
    }
    let _trace_guard = HleTraceStderrGuard::new(trace_hle);
    let status: BootProbeStatus;
    let mut exit_code: Option<i32> = None;
    let mut fault_exception_code: Option<u32> = None;
    let mut gpu_runtime = if matches!(stage, BootStage::Map) {
        GpuRuntimeKind::SkippedMapStage
    } else {
        GpuRuntimeKind::Unknown
    };

    let vfs: Arc<dyn TitleVfs> = Arc::new(
        SzvdReader::open(path)
            .map_err(|e| anyhow::anyhow!("open .szvd '{}': {e}", path.display()))?,
    );
    let all_files = collect_vfs_files_sorted(&*vfs)?;
    let entry_path = resolve_entry_executable(&*vfs, &all_files, entry_override)?;
    let entry_dir = parent_dir(&entry_path);

    let memory: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn HostClock> = Arc::from(default_clock());
    let ctx = KernelContext::new(Arc::clone(&vfs), Arc::clone(&memory), clock);
    let manager = ctx.modules();
    for &(module, symbol, addr) in d3d12_export_table() {
        manager.register_export(module, symbol, addr);
    }
    if !entry_dir.is_empty() {
        manager
            .add_search_dir(entry_dir)
            .map_err(|e| anyhow::anyhow!("add search dir '{entry_dir}': {e}"))?;
    }
    let _kernel_guard = KernelContext::enter(&ctx);

    let mut gpu_note = String::new();
    let (d3d_ctx, session_host, pipeline_cache_saver, shader_cache_saver): (
        Option<Arc<D3D12RuntimeContext>>,
        Option<Arc<SessionHostGpu>>,
        Option<PipelineCacheSaver>,
        Option<ShaderCacheSaver>,
    ) = if matches!(stage, BootStage::Init | BootStage::Entry) {
        nyxia_d3d12::init_renderdoc_capture_hook();
        nyxia_d3d12::set_com_vtable_slot_wrapper(nyxia_hle::tls_bridge::wrap_host_thunk);
        #[cfg(test)]
        if let Some(mock_host) = injected_host {
            let frame_sink = injected_frame_sink.unwrap_or_else(|| Arc::new(FrameSink::new()));
            let (runtime_ctx, session_host, adapter_name) =
                build_runtime_with_session_host(&ctx, mock_host, frame_sink);
            gpu_note = format!("GPU Runtime: Vulkan 1.3 ({adapter_name})\n");
            gpu_runtime = GpuRuntimeKind::Vulkan13;
            (Some(runtime_ctx), Some(session_host), None, None)
        } else {
            let explicit_gpu = device.is_some() || validation;
            match init_d3d12_runtime(&ctx, device, validation, pipeline_cache, shader_cache) {
                Ok(init) => {
                    gpu_note = format!("GPU Runtime: Vulkan 1.3 ({})\n", init.adapter_name);
                    gpu_runtime = GpuRuntimeKind::Vulkan13;
                    *pipeline_cache_outcome = init.pipeline_cache;
                    (
                        Some(init.context),
                        Some(init.session_host),
                        init.pipeline_cache_saver,
                        init.shader_cache_saver,
                    )
                }
                Err(err) if explicit_gpu => return Err(err),
                Err(err) => {
                    gpu_note =
                        format!("GPU Runtime: CPU-only HLE mode (Vulkan unavailable: {err})\n");
                    gpu_runtime = GpuRuntimeKind::CpuOnlyHle;
                    (None, None, None, None)
                }
            }
        }
        #[cfg(not(test))]
        {
            let explicit_gpu = device.is_some() || validation;
            match init_d3d12_runtime(&ctx, device, validation, pipeline_cache, shader_cache) {
                Ok(init) => {
                    gpu_note = format!("GPU Runtime: Vulkan 1.3 ({})\n", init.adapter_name);
                    gpu_runtime = GpuRuntimeKind::Vulkan13;
                    *pipeline_cache_outcome = init.pipeline_cache;
                    (
                        Some(init.context),
                        Some(init.session_host),
                        init.pipeline_cache_saver,
                        init.shader_cache_saver,
                    )
                }
                Err(err) if explicit_gpu => return Err(err),
                Err(err) => {
                    gpu_note =
                        format!("GPU Runtime: CPU-only HLE mode (Vulkan unavailable: {err})\n");
                    gpu_runtime = GpuRuntimeKind::CpuOnlyHle;
                    (None, None, None, None)
                }
            }
        }
    } else {
        (None, None, None, None)
    };
    let shader_cache_slot: Arc<std::sync::Mutex<Option<ShaderCacheSummary>>> =
        Arc::new(std::sync::Mutex::new(None));
    let session_host_for_stats = session_host.clone();
    let mut session_host_guard = SessionHostShutdownGuard {
        host: session_host,
        pipeline_cache_saver,
        shader_cache_saver,
        shader_cache_out: Some(Arc::clone(&shader_cache_slot)),
        quiesce: true,
    };
    let mut host_resources_guard = HostResourcesSnapshotGuard {
        host: session_host_for_stats,
        out: host_resources_outcome,
        finalized: false,
    };
    let frame_sink = d3d_ctx.as_ref().map(|c| Arc::clone(&c.frame_sink));
    let first_frame_dumper = match (frame_sink.as_ref(), dump_first_frame) {
        (Some(sink), Some(out_path)) => {
            match FirstFrameDumper::spawn(Arc::clone(sink), out_path.to_path_buf()) {
                Ok(dumper) => Some(dumper),
                Err(err) => {
                    dump_outcome.error = Some(sanitize_dump_error(&err));
                    None
                }
            }
        }
        _ => None,
    };
    let first_nonblack_dumper = match (frame_sink.as_ref(), dump_first_nonblack_frame) {
        (Some(sink), Some(out_path)) => {
            match FirstNonBlackFrameDumper::spawn(Arc::clone(sink), out_path.to_path_buf()) {
                Ok(dumper) => Some(dumper),
                Err(err) => {
                    nonblack_dump_outcome.error =
                        Some(sanitize_dump_error_for(&err, "--dump-first-nonblack-frame"));
                    None
                }
            }
        }
        _ => None,
    };
    let late_dumper = match frame_sink.as_ref() {
        Some(sink) if dump_last_frame.is_some() || !dump_frame_at.is_empty() => {
            match LateFrameDumper::spawn(
                Arc::clone(sink),
                dump_last_frame.map(Path::to_path_buf),
                dump_frame_at.to_vec(),
            ) {
                Ok(dumper) => Some(dumper),
                Err(err) => {
                    if dump_last_frame.is_some() {
                        late_dump_outcome.last_frame_error =
                            Some(sanitize_dump_error_for(&err, "--dump-last-frame"));
                    }
                    let frame_at_err = sanitize_dump_error_for(&err, "--dump-frame-at");
                    late_dump_outcome.frame_at = dump_frame_at
                        .iter()
                        .map(|(target_frame, _)| FrameAtDumpOutcome {
                            target_frame: *target_frame,
                            error: Some(frame_at_err.clone()),
                            ..FrameAtDumpOutcome::default()
                        })
                        .collect();
                    None
                }
            }
        }
        _ => None,
    };
    let mut dump_guard = DumpFinalizeGuard {
        dumper: first_frame_dumper,
        nonblack_dumper: first_nonblack_dumper,
        late_dumper,
        frame_sink: frame_sink.clone(),
        outcome: dump_outcome,
        nonblack_outcome: nonblack_dump_outcome,
        late_outcome: late_dump_outcome,
        finalized: false,
    };
    let _d3d_guard = d3d_ctx.as_ref().map(|c| c.enter());
    let mut milestones_guard = MilestoneDeltaGuard {
        before: matches!(stage, BootStage::Init | BootStage::Entry)
            .then(nyxia_d3d12::trace::snapshot_gpu_execution_milestones),
        out: milestones_outcome,
        finalized: false,
    };
    let mut fssm_guard = FssmEmitDeltaGuard {
        before: matches!(stage, BootStage::Init | BootStage::Entry)
            .then(nyxia_d3d12::fssm_emit_counters),
        out: fssm_outcome,
        finalized: false,
    };
    let mut upload_flush_guard = UploadFlushDeltaGuard {
        before: matches!(stage, BootStage::Init | BootStage::Entry)
            .then(nyxia_d3d12::trace::snapshot_upload_flush_stats),
        out: upload_flush_outcome,
        finalized: false,
    };

    let mut out = String::new();
    let mut recent_calls_appended = false;
    match stage {
        BootStage::Map => {
            // `BootStage::Map` never executes guest code (`invoke_tls_callbacks = false`,
            // `invoke_dll_main = false`), and `boot_from_vfs` requires `&Arc<ModuleManager>`.
            let map_manager = Arc::new(ModuleManager::new(
                build_full_hle_registry(),
                LoadOptions::default(),
            ));
            if !entry_dir.is_empty() {
                map_manager
                    .add_search_dir(entry_dir)
                    .map_err(|e| anyhow::anyhow!("add search dir '{entry_dir}': {e}"))?;
            }
            let boot_opts = BootOptions {
                resolve_delay_imports: true,
                invoke_tls_callbacks: false,
                invoke_dll_main: false,
                load_options: LoadOptions::default(),
            };
            // SAFETY: `invoke_tls_callbacks` and `invoke_dll_main` are false; no guest code runs in Map stage.
            let mut session =
                unsafe { map_manager.boot_from_vfs(&*vfs, &memory, &entry_path, boot_opts) }
                    .map_err(|e| {
                        anyhow::anyhow!(
                            "boot-probe map '{}' (entry '{entry_path}'): {e}",
                            path.display()
                        )
                    })?;

            let _ = writeln!(out, "Boot Probe (Stage: map):");
            if device.is_some() || validation {
                out.push_str("GPU Runtime: skipped in map stage (--device/--validation ignored)\n");
            }
            let _ = writeln!(out, "Entry Executable: {entry_path}");
            match session.entry_point_va() {
                Some(va) => {
                    let _ = writeln!(out, "Entry Point VA: 0x{va:016X}");
                }
                None => {
                    let _ = writeln!(out, "Entry Point VA: (none)");
                }
            }
            let _ = writeln!(
                out,
                "Entry Module Base: 0x{:016X}",
                session.entry_module_base()
            );

            let mut total_footprint = 0usize;
            out.push_str("Mapped Modules:\n");
            for name in session.loaded_module_names() {
                if let Some(meta) = map_manager.module_metadata(name) {
                    total_footprint = total_footprint.saturating_add(meta.image_size);
                    let img = map_manager.get_image(name);
                    let probe_pc = img
                        .as_ref()
                        .filter(|img| img.entry_point_rva() != 0)
                        .map_or(meta.base, |img| img.entry_point_ptr());
                    let self_check = if lookup_module_base_for_pc(probe_pc) == Some(meta.base) {
                        "PASS"
                    } else {
                        "FAIL"
                    };
                    let kind = if meta.is_dll { "dll" } else { "exe" };
                    let _ = write!(
                        out,
                        "  {} [{kind}] base=0x{:016X} size={} B pdata={} RtlPcToFileHeader={self_check}",
                        meta.canonical_name,
                        meta.base,
                        meta.image_size,
                        meta.runtime_function_count
                    );
                    if let Some(tpl) = img.as_ref().and_then(|img| img.static_tls_template()) {
                        let _ = write!(
                            out,
                            " tls_raw={}B tls_zero={}B",
                            tpl.raw_data.len(),
                            tpl.size_of_zero_fill
                        );
                    }
                    let _ = writeln!(out);
                }
            }
            let footprint_mib = total_footprint as f64 / (1024.0 * 1024.0);
            let _ = writeln!(
                out,
                "Total Mapped Footprint: {total_footprint} bytes ({footprint_mib:.2} MiB)"
            );
            session.shutdown();
            status = BootProbeStatus::MapOk;
        }
        BootStage::Init => {
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = (timeout_ms, path, &entry_path, &gpu_note);
                bail!("native x86-64 guest execution (--stage init) requires an x86-64 host");
            }

            #[cfg(target_arch = "x86_64")]
            {
                #[cfg(all(windows, target_arch = "x86_64"))]
                let _veh = DiagnosticVehGuard::install();
                // Tail VEH registration after the diagnostic First VEH; drops before `_veh`.
                #[cfg(all(windows, target_arch = "x86_64"))]
                let _guest_exception_dispatch = HostExceptionDispatchGuard::install();
                #[cfg(all(windows, target_arch = "x86_64"))]
                ctx.set_worker_fault_recovery(true);

                let load_opts = LoadOptions {
                    resolve_delay_imports: true,
                    ..LoadOptions::default()
                };
                // SAFETY: Guest PE32+ modules in Init stage are invoked under the active KernelContext and diagnostic VEH.
                let entry_image = unsafe { ctx.load_module(&entry_path, Some(load_opts)) }
                    .map_err(|e| {
                        anyhow::anyhow!(
                            "boot-probe init '{}' (entry '{entry_path}'): {e}",
                            path.display()
                        )
                    })?;

                let _ = writeln!(out, "Boot Probe (Stage: init):");
                out.push_str(&gpu_note);
                let _ = writeln!(out, "Entry Executable: {entry_path}");
                if entry_image.entry_point_rva() != 0 {
                    let _ = writeln!(
                        out,
                        "Entry Point VA: 0x{:016X}",
                        entry_image.entry_point_ptr()
                    );
                } else {
                    let _ = writeln!(out, "Entry Point VA: (none)");
                }
                let _ = writeln!(
                    out,
                    "Registered .pdata Entries: {}",
                    manager.total_runtime_functions()
                );
                out.push_str("Attached Modules:\n");
                for name in manager.load_order() {
                    if let Some(meta) = manager.module_metadata(&name) {
                        let kind = if meta.is_dll { "dll" } else { "exe" };
                        let _ = writeln!(
                            out,
                            "  {} [{kind}] base=0x{:016X} attached={} pdata={}",
                            meta.canonical_name,
                            meta.base,
                            meta.attached,
                            meta.runtime_function_count
                        );
                    }
                }
                let worker_fault_count = ctx.worker_fault_count();
                if worker_fault_count > 0 {
                    if let Some(wf) = ctx.first_worker_fault() {
                        let _ =
                            writeln!(out, "{}", format_worker_fault_line(worker_fault_count, wf));
                    }
                    let thread_summary = ctx.handles().try_thread_summary();
                    append_thread_summary(&mut out, &thread_summary);
                    append_recent_hle_calls(&mut out);
                    recent_calls_appended = true;
                    let _ = writeln!(out, "Status: INIT_OK (worker fault recovered)");
                    status = BootProbeStatus::InitOk;
                    if thread_summary_has_live_threads(&thread_summary) {
                        if let Some(sink) = frame_sink.as_ref() {
                            sink.flush_pending_readbacks();
                        }
                        session_host_guard.shutdown_now(false);
                        std::mem::forget(_d3d_guard);
                        drop(_kernel_guard);
                        std::mem::forget(ctx);
                        dump_guard.finalize();
                    } else {
                        // Never invoke `DllMain(DLL_PROCESS_DETACH)` after a recovered worker fault.
                        ctx.unload_without_detach();
                    }
                } else {
                    // SAFETY: Guest modules were loaded on `ctx` above and no guest entry thread is running.
                    unsafe { ctx.unload_modules() };
                    let _ = writeln!(out, "Status: INIT_OK (clean detach)");
                    status = BootProbeStatus::InitOk;
                }
            }
        }
        BootStage::Entry => {
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = (timeout_ms, path, &entry_path, &gpu_note);
                bail!("native x86-64 guest execution (--stage entry) requires an x86-64 host");
            }

            #[cfg(target_arch = "x86_64")]
            {
                #[cfg(all(windows, target_arch = "x86_64"))]
                let _veh = DiagnosticVehGuard::install();
                // Tail VEH registration after the diagnostic First VEH; drops before `_veh`.
                #[cfg(all(windows, target_arch = "x86_64"))]
                let _guest_exception_dispatch = HostExceptionDispatchGuard::install();
                #[cfg(all(windows, target_arch = "x86_64"))]
                ctx.set_worker_fault_recovery(true);

                let _ = writeln!(out, "Boot Probe (Stage: entry):");
                out.push_str(&gpu_note);
                let _ = writeln!(out, "Entry Executable: {entry_path}");

                enum EntryWorkerOutcome {
                    Exited {
                        entry_va: usize,
                        pdata_count: usize,
                        exit_code: i32,
                        thread_summary: Option<nyxia_hle::handles::ThreadSummary>,
                    },
                    Faulted {
                        entry_va: usize,
                        pdata_count: usize,
                        exception_code: u32,
                        fault_rva: Option<usize>,
                        thread_summary: nyxia_hle::handles::ThreadSummary,
                    },
                }

                let (meta_tx, meta_rx) = std::sync::mpsc::channel::<(usize, usize)>();
                let (tx, rx) =
                    std::sync::mpsc::channel::<Result<EntryWorkerOutcome, anyhow::Error>>();
                let worker_ctx = Arc::clone(&ctx);
                let worker_d3d = d3d_ctx.clone();
                let worker_entry_path = entry_path.clone();
                let worker_szvd_display = path.display().to_string();
                let handle = match std::thread::Builder::new()
                    .name("nyxia-guest-entry".to_string())
                    .stack_size(8 * 1024 * 1024)
                    .spawn(move || {
                        #[cfg(all(windows, target_arch = "x86_64"))]
                        {
                            let mut guarantee: u32 = 20_480;
                            // SAFETY: `guarantee` is a valid mutable `u32` (`PULONG`) out-parameter
                            // for `SetThreadStackGuarantee`, reserving 20 KiB for `DiagnosticVehGuard`.
                            unsafe {
                                let _ = veh::SetThreadStackGuarantee(&mut guarantee);
                            }
                        }

                        let _kg = KernelContext::enter(&worker_ctx);
                        let _dg = worker_d3d.as_ref().map(|c| c.enter());
                        let _tls_guard = match worker_ctx.modules().enter_guest_static_tls() {
                            Ok(guard) => guard,
                            Err(e) => {
                                let _ = tx.send(Err(anyhow::anyhow!(
                                    "enter guest static TLS for '{worker_entry_path}': {e}"
                                )));
                                return;
                            }
                        };

                        let load_opts = LoadOptions {
                            resolve_delay_imports: true,
                            ..LoadOptions::default()
                        };
                        // SAFETY: Guest PE32+ modules in Entry stage are loaded, invoked, and
                        // detached continuously on this single thread under active `KernelContext`,
                        // `GuestStaticTlsGuard`, and diagnostic VEH.
                        let entry_image = match unsafe {
                            worker_ctx.load_module(&worker_entry_path, Some(load_opts))
                        } {
                            Ok(img) => img,
                            Err(e) => {
                                // SAFETY: Worker thread owns module lifecycle; clean up any loaded modules.
                                unsafe { worker_ctx.unload_modules() };
                                let _ = tx.send(Err(anyhow::anyhow!(
                                    "boot-probe entry '{worker_szvd_display}' (entry '{worker_entry_path}'): {e}"
                                )));
                                return;
                            }
                        };

                        if entry_image.entry_point_rva() == 0 {
                            // SAFETY: Worker thread owns module lifecycle; no guest entry point will run.
                            unsafe { worker_ctx.unload_modules() };
                            let _ = tx.send(Err(anyhow::anyhow!(
                                "entry executable '{worker_entry_path}' has no entry point (AddressOfEntryPoint == 0)"
                            )));
                            return;
                        }

                        let entry_va = entry_image.entry_point_ptr();
                        let pdata_count = worker_ctx.modules().total_runtime_functions();
                        let _ = meta_tx.send((entry_va, pdata_count));

                        #[cfg(all(windows, target_arch = "x86_64"))]
                        DiagnosticVehGuard::snapshot_thread_tls(&entry_image);

                        let entry_base = entry_image.base() as u64;
                        // SAFETY: `entry_image` is mapped and its `AddressOfEntryPoint` is valid Win64 code.
                        // `call_entry_u64_catching_faults` installs the `run_guest_entry_catching_faults`
                        // landing pad for `ExitProcess` and opt-in unhandled guest-fault recovery, and
                        // passes `entry_base` in RCX per Win64 entry convention.
                        let res = match unsafe { entry_image.call_entry_u64_catching_faults(entry_base) } {
                            Ok(GuestEntryOutcome::Exited(code)) => {
                                let thread_summary = if worker_ctx.worker_fault_count() > 0 {
                                    let summary = worker_ctx.handles().try_thread_summary();
                                    if !thread_summary_has_live_threads(&summary) {
                                        // Never invoke `DllMain(DLL_PROCESS_DETACH)` or TLS detach callbacks
                                        // after a recovered worker fault; unregister `.pdata` and unmap safely.
                                        worker_ctx.unload_without_detach();
                                    }
                                    Some(summary)
                                } else {
                                    // SAFETY: `call_entry_u64_catching_faults` returned cleanly on this thread
                                    // with zero worker faults; detach and unload all modules before `_tls_guard` drops.
                                    unsafe { worker_ctx.unload_modules() };
                                    None
                                };
                                Ok(EntryWorkerOutcome::Exited {
                                    entry_va,
                                    pdata_count,
                                    exit_code: code as i32,
                                    thread_summary,
                                })
                            }
                            Ok(GuestEntryOutcome::Faulted {
                                exception_code,
                                rip,
                            }) => {
                                let fault_rva = lookup_module_base_for_pc(rip)
                                    .map(|base| rip.saturating_sub(base));
                                let thread_summary = worker_ctx.handles().try_thread_summary();
                                if !thread_summary_has_live_threads(&thread_summary) {
                                    // Never invoke `DllMain(DLL_PROCESS_DETACH)` or TLS detach callbacks
                                    // after an unhandled guest fault; unregister `.pdata` and unmap safely.
                                    worker_ctx.unload_without_detach();
                                }
                                Ok(EntryWorkerOutcome::Faulted {
                                    entry_va,
                                    pdata_count,
                                    exception_code,
                                    fault_rva,
                                    thread_summary,
                                })
                            }
                            Err(e) => {
                                // SAFETY: Worker thread owns module lifecycle; clean up after invocation failure.
                                unsafe { worker_ctx.unload_modules() };
                                Err(anyhow::anyhow!("guest entry invocation failed: {e}"))
                            }
                        };
                        let _ = tx.send(res);
                    }) {
                    Ok(handle) => handle,
                    Err(e) => {
                        return Err(anyhow::anyhow!("spawn guest entry worker thread: {e}"));
                    }
                };

                #[cfg(test)]
                let timeout_started = std::time::Instant::now();
                match rx.recv_timeout(Duration::from_millis(timeout_ms)) {
                    Ok(Ok(EntryWorkerOutcome::Exited {
                        entry_va,
                        pdata_count,
                        exit_code: code,
                        thread_summary,
                    })) => {
                        let _ = handle.join();
                        let _ = writeln!(out, "Entry Point VA: 0x{entry_va:016X}");
                        let _ = writeln!(out, "Registered .pdata Entries: {pdata_count}");
                        let _ = writeln!(out, "Entry Exit Code: {code}");
                        let _ = writeln!(out, "Status: EXITED");
                        status = BootProbeStatus::Exited;
                        exit_code = Some(code);
                        if let Some(summary) = thread_summary {
                            let worker_fault_count = ctx.worker_fault_count();
                            if worker_fault_count > 0
                                && let Some(wf) = ctx.first_worker_fault()
                            {
                                let _ = writeln!(
                                    out,
                                    "{}",
                                    format_worker_fault_line(worker_fault_count, wf)
                                );
                            }
                            append_thread_summary(&mut out, &summary);
                            append_recent_hle_calls(&mut out);
                            recent_calls_appended = true;
                            if thread_summary_has_live_threads(&summary) {
                                if let Some(sink) = frame_sink.as_ref() {
                                    sink.flush_pending_readbacks();
                                }
                                session_host_guard.shutdown_now(false);
                                std::mem::forget(_d3d_guard);
                                drop(_kernel_guard);
                                std::mem::forget(ctx);
                                dump_guard.finalize();
                            } else {
                                dump_guard.finalize();
                                session_host_guard.shutdown_now(true);
                            }
                        }
                    }
                    Ok(Ok(EntryWorkerOutcome::Faulted {
                        entry_va,
                        pdata_count,
                        exception_code,
                        fault_rva,
                        thread_summary,
                    })) => {
                        let _ = handle.join();
                        let _ = writeln!(out, "Entry Point VA: 0x{entry_va:016X}");
                        let _ = writeln!(out, "Registered .pdata Entries: {pdata_count}");
                        let name = fault_exception_name(exception_code);
                        match fault_rva {
                            Some(rva) => {
                                let _ = writeln!(
                                    out,
                                    "Status: FAULTED (exception=0x{exception_code:08X} [{name}], rva=0x{rva:X})"
                                );
                            }
                            None => {
                                let _ = writeln!(
                                    out,
                                    "Status: FAULTED (exception=0x{exception_code:08X} [{name}])"
                                );
                            }
                        }
                        let worker_fault_count = ctx.worker_fault_count();
                        if worker_fault_count > 0
                            && let Some(wf) = ctx.first_worker_fault()
                        {
                            let _ = writeln!(
                                out,
                                "{}",
                                format_worker_fault_line(worker_fault_count, wf)
                            );
                        }
                        append_thread_summary(&mut out, &thread_summary);
                        append_recent_hle_calls(&mut out);
                        recent_calls_appended = true;
                        status = BootProbeStatus::Faulted;
                        exit_code = None;
                        fault_exception_code = Some(exception_code);
                        if thread_summary_has_live_threads(&thread_summary) {
                            if let Some(sink) = frame_sink.as_ref() {
                                sink.flush_pending_readbacks();
                            }
                            session_host_guard.shutdown_now(false);
                            std::mem::forget(_d3d_guard);
                            drop(_kernel_guard);
                            std::mem::forget(ctx);
                            dump_guard.finalize();
                        } else {
                            dump_guard.finalize();
                            session_host_guard.shutdown_now(true);
                        }
                    }
                    Ok(Err(err)) => {
                        let _ = handle.join();
                        return Err(err);
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        if let Ok((entry_va, pdata_count)) = meta_rx.try_recv() {
                            let _ = writeln!(out, "Entry Point VA: 0x{entry_va:016X}");
                            let _ = writeln!(out, "Registered .pdata Entries: {pdata_count}");
                        }
                        let _ = writeln!(out, "Status: TIMEOUT after {timeout_ms} ms");
                        let worker_fault_count = ctx.worker_fault_count();
                        if worker_fault_count > 0
                            && let Some(wf) = ctx.first_worker_fault()
                        {
                            let _ = writeln!(
                                out,
                                "{}",
                                format_worker_fault_line(worker_fault_count, wf)
                            );
                        }
                        append_thread_summary(&mut out, &ctx.handles().try_thread_summary());
                        append_recent_hle_calls(&mut out);
                        recent_calls_appended = true;
                        status = BootProbeStatus::Timeout;
                        // Intentionally detach the runaway worker thread, leak `ctx`, and
                        // forget the D3D12 runtime guard so mapped guest code and .pdata spans
                        // are not unmapped under the worker and teardown never blocks on
                        // process-global runtime locks.
                        // Do NOT call `ctx.unload_modules()` here: the live worker thread owns it.
                        if let Some(sink) = frame_sink.as_ref() {
                            sink.flush_pending_readbacks();
                        }
                        session_host_guard.shutdown_now(false);
                        std::mem::forget(_d3d_guard);
                        drop(_kernel_guard);
                        std::mem::forget(ctx);
                        dump_guard.finalize();
                        #[cfg(test)]
                        LAST_TIMEOUT_PHASE_MS.store(
                            u64::try_from(timeout_started.elapsed().as_millis())
                                .unwrap_or(u64::MAX),
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                        if let Ok((entry_va, pdata_count)) = meta_rx.try_recv() {
                            let _ = writeln!(out, "Entry Point VA: 0x{entry_va:016X}");
                            let _ = writeln!(out, "Registered .pdata Entries: {pdata_count}");
                        }
                        let worker_fault_count = ctx.worker_fault_count();
                        if worker_fault_count > 0
                            && let Some(wf) = ctx.first_worker_fault()
                        {
                            bail!(
                                "guest entry worker thread terminated unexpectedly without returning an exit code ({})",
                                format_worker_fault_line(worker_fault_count, wf)
                            );
                        }
                        bail!(
                            "guest entry worker thread terminated unexpectedly without returning an exit code"
                        );
                    }
                }
            }
        }
    }

    drop(dump_guard);
    if dump_first_frame.is_some() && matches!(stage, BootStage::Init | BootStage::Entry) {
        out.push_str(&format_first_frame_dump_line(dump_outcome));
    }
    if dump_first_nonblack_frame.is_some() && matches!(stage, BootStage::Init | BootStage::Entry) {
        out.push_str(&format_first_nonblack_frame_dump_line(
            nonblack_dump_outcome,
        ));
    }
    if dump_last_frame.is_some() && matches!(stage, BootStage::Init | BootStage::Entry) {
        out.push_str(&format_last_frame_dump_line(late_dump_outcome));
    }
    if !dump_frame_at.is_empty() && matches!(stage, BootStage::Init | BootStage::Entry) {
        out.push_str(&format_frame_at_dump_lines(late_dump_outcome));
    }

    if trace_hle && !recent_calls_appended && matches!(stage, BootStage::Init | BootStage::Entry) {
        append_recent_hle_calls(&mut out);
    }

    let faults = if matches!(stage, BootStage::Map) {
        BootFaultSummary::default()
    } else {
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            let (host_fault_logs, guest_faults, guest_breakpoints) = veh::snapshot_fault_counts();
            BootFaultSummary {
                host_fault_logs,
                guest_faults,
                guest_breakpoints,
            }
        }
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        {
            BootFaultSummary::default()
        }
    };
    let gpu_milestones = milestones_guard.finalize();
    let host_resources = host_resources_guard.finalize();
    let fssm_shader_compilation = fssm_guard.finalize();
    let upload_flush = upload_flush_guard.finalize();
    if let Some(summary) = shader_cache_slot
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone()
    {
        *shader_cache_outcome = Some(summary);
    }
    let facts = BootProbeFacts {
        status,
        exit_code,
        fault_exception_code,
        entry: entry_path,
        gpu_runtime,
        faults,
        hle_recent_calls_retained: nyxia_hle::recent_hle_calls(usize::MAX).len(),
        gpu_milestones,
        host_resources,
        fssm_shader_compilation,
        upload_flush,
        pipeline_cache: pipeline_cache_outcome.clone(),
        shader_cache: shader_cache_outcome.clone(),
    };
    Ok((out, facts))
}

/// Run `--boot-probe` with verbosity rendering, optional atomic summary JSON, and error-path output.
pub(crate) fn run_boot_probe_cli<W: std::io::Write>(
    opts: &BootProbeCliOptions<'_>,
    out: &mut W,
) -> Result<()> {
    run_boot_probe_cli_inner(
        opts,
        out,
        #[cfg(test)]
        None,
        #[cfg(test)]
        None,
    )
}

fn run_boot_probe_cli_inner<W: std::io::Write>(
    opts: &BootProbeCliOptions<'_>,
    out: &mut W,
    #[cfg(test)] injected_host: Option<Arc<dyn HostGpu>>,
    #[cfg(test)] injected_frame_sink: Option<Arc<FrameSink>>,
) -> Result<()> {
    let started = std::time::Instant::now();
    let mut dump_outcome = FirstFrameDumpOutcome::default();
    let mut nonblack_dump_outcome = FirstNonBlackFrameDumpOutcome::default();
    let mut late_dump_outcome = LateFrameDumpOutcome::default();
    let mut milestones_outcome = BootGpuMilestonesSummary::default();
    let mut host_resources_outcome = None;
    let mut fssm_outcome = FssmShaderCompilationSummary::default();
    let mut upload_flush_outcome = UploadFlushSummary::default();
    let mut pipeline_cache_outcome = None;
    let mut shader_cache_outcome = None;
    match run_boot_probe_with_facts_and_dump_inner(
        opts.path,
        opts.entry,
        opts.stage,
        opts.timeout_ms,
        opts.device,
        opts.validation,
        opts.trace_hle,
        opts.dump_first_frame,
        opts.dump_first_nonblack_frame,
        opts.dump_last_frame,
        opts.dump_frame_at,
        opts.pipeline_cache,
        opts.shader_cache,
        &mut dump_outcome,
        &mut nonblack_dump_outcome,
        &mut late_dump_outcome,
        &mut milestones_outcome,
        &mut host_resources_outcome,
        &mut fssm_outcome,
        &mut upload_flush_outcome,
        &mut pipeline_cache_outcome,
        &mut shader_cache_outcome,
        #[cfg(test)]
        injected_host,
        #[cfg(test)]
        injected_frame_sink,
    ) {
        Ok((report, facts)) => {
            let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            let summary = BootProbeSummary {
                schema_version: BOOT_SUMMARY_SCHEMA_VERSION,
                stage: opts.stage,
                status: facts.status,
                exit_code: facts.exit_code,
                timeout_ms: opts.timeout_ms,
                elapsed_ms,
                entry: Some(facts.entry),
                gpu_runtime: facts.gpu_runtime,
                faults: facts.faults,
                hle: BootHleSummary {
                    trace_requested: opts.trace_hle,
                    recent_calls_retained: facts.hle_recent_calls_retained,
                },
                d3d12: BootD3d12Summary {
                    trace_enabled: opts.d3d12_trace_enabled,
                },
                frames_presented: dump_outcome
                    .frames_presented
                    .max(nonblack_dump_outcome.frames_presented)
                    .max(late_dump_outcome.frames_presented),
                first_frame_dumped: dump_outcome.first_frame_dumped,
                first_frame_dimensions: dump_outcome.first_frame_dimensions,
                first_nonblack_frame_dumped: nonblack_dump_outcome.first_nonblack_frame_dumped,
                first_nonblack_frame_dimensions: nonblack_dump_outcome
                    .first_nonblack_frame_dimensions,
                first_nonblack_frame_index: nonblack_dump_outcome.first_nonblack_frame_index,
                last_frame_dumped: late_dump_outcome.last_frame_dumped,
                last_frame_dimensions: late_dump_outcome.last_frame_dimensions,
                last_frame_index: late_dump_outcome.last_frame_index,
                frame_at_dumps: late_dump_outcome.summary_entries(),
                gpu_milestones: facts.gpu_milestones,
                host_resources: facts.host_resources,
                fssm_shader_compilation: facts.fssm_shader_compilation,
                upload_flush: facts.upload_flush,
                pipeline_cache: facts.pipeline_cache,
                shader_cache: facts.shader_cache,
            };
            if let Some(path) = opts.summary_json {
                write_summary_json(path, &summary)?;
            }
            if matches!(opts.verbosity, BootVerbosity::Quiet)
                && let Some(dump_err) = &dump_outcome.error
            {
                eprintln!("[nyxia-boot] warning: --dump-first-frame failed: {dump_err}");
            }
            if matches!(opts.verbosity, BootVerbosity::Quiet)
                && let Some(dump_err) = &nonblack_dump_outcome.error
            {
                eprintln!("[nyxia-boot] warning: --dump-first-nonblack-frame failed: {dump_err}");
            }
            if matches!(opts.verbosity, BootVerbosity::Quiet)
                && let Some(dump_err) = &late_dump_outcome.last_frame_error
            {
                eprintln!("[nyxia-boot] warning: --dump-last-frame failed: {dump_err}");
            }
            if matches!(opts.verbosity, BootVerbosity::Quiet) {
                for entry in &late_dump_outcome.frame_at {
                    if let Some(dump_err) = &entry.error {
                        eprintln!(
                            "[nyxia-boot] warning: --dump-frame-at target={} failed: {dump_err}",
                            entry.target_frame
                        );
                    }
                }
            }
            let rendered = render_boot_probe_stdout(&report, &summary, opts.verbosity);
            crate::write_report_and_flush(&mut *out, &rendered)?;
            if facts.status == BootProbeStatus::Faulted {
                let code = facts.fault_exception_code.unwrap_or(0);
                bail!("guest faulted during boot-probe entry (exception=0x{code:08X})");
            }
            Ok(())
        }
        Err(err) => {
            let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            let mut summary = BootProbeSummary::error(
                opts.stage,
                opts.timeout_ms,
                elapsed_ms,
                opts.trace_hle,
                opts.d3d12_trace_enabled,
            );
            summary.frames_presented = dump_outcome
                .frames_presented
                .max(nonblack_dump_outcome.frames_presented)
                .max(late_dump_outcome.frames_presented);
            summary.first_frame_dumped = dump_outcome.first_frame_dumped;
            summary.first_frame_dimensions = dump_outcome.first_frame_dimensions;
            summary.first_nonblack_frame_dumped = nonblack_dump_outcome.first_nonblack_frame_dumped;
            summary.first_nonblack_frame_dimensions =
                nonblack_dump_outcome.first_nonblack_frame_dimensions;
            summary.first_nonblack_frame_index = nonblack_dump_outcome.first_nonblack_frame_index;
            summary.last_frame_dumped = late_dump_outcome.last_frame_dumped;
            summary.last_frame_dimensions = late_dump_outcome.last_frame_dimensions;
            summary.last_frame_index = late_dump_outcome.last_frame_index;
            summary.frame_at_dumps = late_dump_outcome.summary_entries();
            summary.gpu_milestones = milestones_outcome;
            summary.host_resources = host_resources_outcome;
            summary.fssm_shader_compilation = fssm_outcome;
            summary.upload_flush = upload_flush_outcome;
            summary.pipeline_cache = pipeline_cache_outcome;
            summary.shader_cache = shader_cache_outcome;
            let mut err = err;
            if let Some(dump_err) = &dump_outcome.error {
                err = err.context(format!("non-fatal --dump-first-frame error: {dump_err}"));
            }
            if let Some(dump_err) = &nonblack_dump_outcome.error {
                err = err.context(format!(
                    "non-fatal --dump-first-nonblack-frame error: {dump_err}"
                ));
            }
            if let Some(dump_err) = &late_dump_outcome.last_frame_error {
                err = err.context(format!("non-fatal --dump-last-frame error: {dump_err}"));
            }
            for entry in &late_dump_outcome.frame_at {
                if let Some(dump_err) = &entry.error {
                    err = err.context(format!(
                        "non-fatal --dump-frame-at target={} error: {dump_err}",
                        entry.target_frame
                    ));
                }
            }
            if let Some(path) = opts.summary_json
                && let Err(write_err) = write_summary_json(path, &summary)
            {
                err = err.context(format!(
                    "also failed to write --probe-summary-json '{}': {write_err:#}",
                    path.display()
                ));
            }
            if matches!(opts.verbosity, BootVerbosity::Quiet) {
                let rendered = render_boot_probe_stdout("", &summary, opts.verbosity);
                if let Err(out_err) = crate::write_report_and_flush(&mut *out, &rendered) {
                    err = err.context(format!(
                        "also failed to write quiet --boot-probe summary line to stdout: {out_err}"
                    ));
                }
            }
            Err(err)
        }
    }
}

struct OsWatchedBufferMemory {
    memory: Arc<dyn nyxia_os::HostMemory>,
    page_watch: Arc<dyn nyxia_os::PageWatch>,
    region: Option<nyxia_os::VirtualRegion>,
    handle: Option<nyxia_os::WatchHandle>,
}

impl nyxia_d3d12::exports::WatchedBufferMemory for OsWatchedBufferMemory {
    fn base_addr(&self) -> usize {
        self.region
            .as_ref()
            .map_or(0, nyxia_os::VirtualRegion::base)
    }

    fn capacity(&self) -> usize {
        self.region
            .as_ref()
            .map_or(0, nyxia_os::VirtualRegion::size)
    }

    fn page_size(&self) -> usize {
        self.memory.page_size()
    }

    fn poll_dirty_pages(&self, reset: bool) -> nyxia_d3d12::exports::DirtyPagePoll {
        let Some(handle) = self.handle.as_ref() else {
            return nyxia_d3d12::exports::DirtyPagePoll::Overflow;
        };
        match self.page_watch.poll_dirty_pages(handle, reset) {
            Ok(pages) => nyxia_d3d12::exports::DirtyPagePoll::Pages(pages),
            Err(_) => nyxia_d3d12::exports::DirtyPagePoll::Overflow,
        }
    }

    fn reset_dirty_pages(&self) {
        if let Some(handle) = self.handle.as_ref() {
            let _ = self.page_watch.reset_dirty_pages(handle);
        }
    }
}

impl Drop for OsWatchedBufferMemory {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = self.page_watch.unregister_watch(handle);
        }
        if let Some(region) = self.region.take() {
            let _ = self.memory.free(region);
        }
    }
}

struct OsDirtyPageTracker {
    memory: Arc<dyn nyxia_os::HostMemory>,
    page_watch: Arc<dyn nyxia_os::PageWatch>,
}

impl OsDirtyPageTracker {
    fn default_platform() -> Arc<Self> {
        Arc::new(Self {
            memory: Arc::from(nyxia_os::default_memory()),
            page_watch: Arc::from(nyxia_os::default_page_watch()),
        })
    }
}

impl nyxia_d3d12::exports::DirtyPageTracker for OsDirtyPageTracker {
    fn allocate_watched(
        &self,
        min_size: usize,
    ) -> Option<Box<dyn nyxia_d3d12::exports::WatchedBufferMemory>> {
        if min_size == 0 {
            return None;
        }
        let gran = self
            .memory
            .allocation_granularity()
            .max(nyxia_os::ALLOCATION_GRANULARITY);
        let rem = min_size % gran;
        let alloc_size = if rem == 0 {
            min_size
        } else {
            min_size.checked_add(gran - rem)?
        };
        let region = self.memory.reserve_watched(alloc_size, 0).ok()?;
        if self
            .memory
            .commit(
                &region,
                0,
                alloc_size,
                nyxia_os::MemoryProtection::ReadWrite,
            )
            .is_err()
        {
            let _ = self.memory.free(region);
            return None;
        }
        let Ok(handle) = self.page_watch.register_watch(&region, None) else {
            let _ = self.memory.free(region);
            return None;
        };
        let _ = self.page_watch.reset_dirty_pages(&handle);
        Some(Box::new(OsWatchedBufferMemory {
            memory: Arc::clone(&self.memory),
            page_watch: Arc::clone(&self.page_watch),
            region: Some(region),
            handle: Some(handle),
        }))
    }
}

fn build_boot_d3d12_context(
    host: Arc<dyn HostGpu>,
    frame_sink: Arc<FrameSink>,
    event_signaler: Option<nyxia_d3d12::EventSignalerCallback>,
    kernel: &Arc<KernelContext>,
) -> Arc<D3D12RuntimeContext> {
    crate::runtime::build_d3d12_runtime_context(host, frame_sink, event_signaler, kernel)
        .with_dirty_page_tracker(OsDirtyPageTracker::default_platform())
}

fn build_runtime_with_session_host(
    kernel: &Arc<KernelContext>,
    raw_host: Arc<dyn HostGpu>,
    frame_sink: Arc<FrameSink>,
) -> (Arc<D3D12RuntimeContext>, Arc<SessionHostGpu>, String) {
    let session_host = Arc::new(SessionHostGpu::new(raw_host));
    let adapter_name = session_host.adapter_info().name.clone();
    let kernel_for_events = Arc::clone(kernel);
    let event_signaler = Arc::new(move |handle_val: u64| {
        let _ = kernel_for_events.set_event(handle_val);
    });
    let d3d_ctx = build_boot_d3d12_context(
        Arc::clone(&session_host) as Arc<dyn HostGpu>,
        frame_sink,
        Some(event_signaler),
        kernel,
    );
    (d3d_ctx, session_host, adapter_name)
}

struct InitializedD3d12Runtime {
    context: Arc<D3D12RuntimeContext>,
    session_host: Arc<SessionHostGpu>,
    adapter_name: String,
    pipeline_cache_saver: Option<PipelineCacheSaver>,
    pipeline_cache: Option<PipelineCacheSummary>,
    shader_cache_saver: Option<ShaderCacheSaver>,
}

fn init_d3d12_runtime(
    kernel: &Arc<KernelContext>,
    device: Option<usize>,
    validation: bool,
    pipeline_cache: Option<&Path>,
    shader_cache: Option<&Path>,
) -> Result<InitializedD3d12Runtime> {
    let vk_ctx = GantryContext::new(validation, device, None)
        .map_err(|e| anyhow::anyhow!("Vulkan 1.3 initialization failed: {e}"))?;
    let (host, pipeline_cache_saver, pipeline_cache_summary): (
        Arc<dyn HostGpu>,
        Option<PipelineCacheSaver>,
        Option<PipelineCacheSummary>,
    ) = if let Some(cache_path) = pipeline_cache {
        let (initial_bytes, load_outcome, load_warn) =
            load_pipeline_cache_bytes_with_outcome(cache_path);
        if let Some(warn) = load_warn {
            eprintln!("[nyxia-pipeline-cache] warning: {warn}");
        }
        let vk_host = Arc::new(
            VkHost::with_pipeline_cache(vk_ctx, &initial_bytes)
                .map_err(|e| anyhow::anyhow!("Gantry VkHost creation failed: {e}"))?,
        );
        let cache_init_status = vk_host.pipeline_cache_init_status();
        let cache_summary = PipelineCacheSummary::from_init_status(cache_init_status, load_outcome);
        eprintln!("{}", format_pipeline_cache_init_diagnostic(&cache_summary));
        let saver = PipelineCacheSaver::for_vk_host(cache_path.to_path_buf(), Arc::clone(&vk_host));
        (
            vk_host as Arc<dyn HostGpu>,
            Some(saver),
            Some(cache_summary),
        )
    } else {
        let vk_host = Arc::new(
            VkHost::new(vk_ctx)
                .map_err(|e| anyhow::anyhow!("Gantry VkHost creation failed: {e}"))?,
        );
        let cache_init_status = vk_host.pipeline_cache_init_status();
        if cache_init_status.was_replaced_with_empty() {
            let cache_summary = PipelineCacheSummary::from_init_status(
                cache_init_status,
                PipelineCacheLoadOutcome::Missing,
            );
            eprintln!("{}", format_pipeline_cache_init_diagnostic(&cache_summary));
        }
        (vk_host as Arc<dyn HostGpu>, None, None)
    };
    let (mut context, session_host, adapter_name) =
        build_runtime_with_session_host(kernel, host, Arc::new(FrameSink::new()));
    let shader_cache_saver =
        if let Some(sp) = resolve_shader_cache_path(shader_cache, pipeline_cache) {
            let (loaded, load_outcome) = nyxia_d3d12::ShaderCache::load_from_path(&sp);
            eprintln!("{}", format_shader_cache_load_diagnostic(load_outcome));
            let shared = Arc::new(loaded);
            context = context.with_shader_cache(Arc::clone(&shared));
            Some(ShaderCacheSaver::new(sp, shared, load_outcome))
        } else {
            None
        };
    Ok(InitializedD3d12Runtime {
        context,
        session_host,
        adapter_name,
        pipeline_cache_saver,
        pipeline_cache: pipeline_cache_summary,
        shader_cache_saver,
    })
}

/// Format a [`LaunchPlan`] into a structured human-readable report.
pub(crate) fn format_launch_plan(plan: &LaunchPlan) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Dry-Run LaunchPlan:");
    let _ = writeln!(
        out,
        "Entry Executable: {} ({})",
        plan.entry_executable, plan.entry_module_name
    );

    let eager_status = if plan.is_ready() {
        "READY (all eager imports resolved)".to_string()
    } else {
        format!(
            "BLOCKED ({} missing eager import(s))",
            plan.eager_missing_count
        )
    };
    let delay_status = if plan.delay_missing_count == 0 {
        "fully resolved".to_string()
    } else {
        format!("{} missing delay-load import(s)", plan.delay_missing_count)
    };
    let _ = writeln!(out, "Status: {eager_status}; delay-load: {delay_status}");

    let footprint_mib = plan.total_image_footprint as f64 / (1024.0 * 1024.0);
    let _ = writeln!(
        out,
        "Eager Closure Totals: {} module(s) ({} total planned), {} bytes ({footprint_mib:.2} MiB) image footprint, {} reloc(s), {} TLS callback(s), {} .pdata entry(s)",
        plan.module_load_order.len(),
        plan.modules.len(),
        plan.total_image_footprint,
        plan.total_relocation_count,
        plan.total_tls_callback_count,
        plan.total_runtime_function_count,
    );
    let _ = writeln!(
        out,
        "Import Totals: eager {}/{} resolved ({} missing), delay-load {}/{} resolved ({} missing)",
        plan.eager_resolved_count,
        plan.eager_resolved_count + plan.eager_missing_count,
        plan.eager_missing_count,
        plan.delay_resolved_count,
        plan.delay_resolved_count + plan.delay_missing_count,
        plan.delay_missing_count,
    );

    if plan.dll_main_init_order.is_empty() {
        out.push_str("DllMain Init Order: (none)\n");
    } else {
        let _ = writeln!(
            out,
            "DllMain Init Order: {}",
            plan.dll_main_init_order.join(" -> ")
        );
    }

    if !plan.broken_cycles.is_empty() {
        out.push_str("Broken Dependency Cycles:\n");
        for (dep, target) in &plan.broken_cycles {
            let _ = writeln!(out, "  {dep} -> {target}");
        }
    }

    let eager_set: BTreeSet<&str> = plan.module_load_order.iter().map(String::as_str).collect();
    out.push_str("Modules:\n");
    for m in &plan.modules {
        let kind = if !m.is_dll {
            "exe"
        } else if eager_set.contains(m.canonical_name.as_str()) {
            "dll"
        } else {
            "dll [delay-only]"
        };
        let _ = writeln!(
            out,
            "  {} [{kind}] ({}) - size={} B, relocs={}, tls={}, pdata={}, eager={}/{} ({} missing), delay={}/{} ({} missing)",
            m.canonical_name,
            m.vfs_path,
            m.image_size,
            m.relocation_count,
            m.tls_callback_count,
            m.runtime_function_count,
            m.eager_resolved,
            m.eager_resolved + m.eager_missing,
            m.eager_missing,
            m.delay_resolved,
            m.delay_resolved + m.delay_missing,
            m.delay_missing,
        );
    }

    if !plan.missing_eager_imports.is_empty() {
        out.push_str("Missing Eager Imports:\n");
        for (importer, dll, symbol) in &plan.missing_eager_imports {
            let _ = writeln!(out, "  {importer}: {dll}!{symbol}");
        }
    }

    if !plan.missing_delay_imports.is_empty() {
        out.push_str("Missing Delay-Load Imports:\n");
        for (importer, dll, symbol) in &plan.missing_delay_imports {
            let _ = writeln!(out, "  {importer}: {dll}!{symbol}");
        }
    }

    out
}

pub(crate) fn collect_vfs_files_sorted(vfs: &dyn TitleVfs) -> Result<Vec<String>> {
    let mut files = Vec::new();
    let mut stack = vec![String::new()];
    while let Some(dir) = stack.pop() {
        let mut entries = vfs
            .read_dir(&dir)
            .map_err(|e| anyhow::anyhow!("read VFS directory '{dir}': {e}"))?;
        entries.sort_by(|a, b| a.path.cmp(&b.path));
        for entry in entries {
            match entry.kind {
                VfsNodeKind::Directory => stack.push(entry.path),
                VfsNodeKind::File => files.push(entry.path),
            }
        }
    }
    files.sort();
    files.dedup();
    Ok(files)
}

fn read_vfs_text(vfs: &dyn TitleVfs, path: &str) -> Result<String> {
    let handle = vfs
        .open(path)
        .map_err(|e| anyhow::anyhow!("open VFS file '{path}': {e}"))?;
    if handle.size() > MAX_CONFIG_BYTES as u64 {
        bail!(
            "VFS text file '{path}' exceeds maximum size of {MAX_CONFIG_BYTES} bytes ({} bytes)",
            handle.size()
        );
    }
    let total = handle.size() as usize;
    let mut buf = vec![0u8; total];
    let mut offset = 0usize;
    while offset < total {
        let n = vfs
            .read_at(&handle, offset as u64, &mut buf[offset..])
            .map_err(|e| anyhow::anyhow!("read VFS file '{path}': {e}"))?;
        if n == 0 {
            break;
        }
        offset += n;
    }
    buf.truncate(offset);
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

pub(crate) fn resolve_entry_executable(
    vfs: &dyn TitleVfs,
    all_files: &[String],
    entry_override: Option<&str>,
) -> Result<String> {
    if let Some(raw) = entry_override {
        let trimmed = raw.trim().trim_start_matches(['/', '\\']);
        if trimmed.is_empty() {
            bail!("--entry path must not be empty");
        }
        return normalize_path(trimmed)
            .map_err(|e| anyhow::anyhow!("invalid --entry path '{raw}': {e}"));
    }

    // Search for MicrosoftGame.config (prefer shallowest path, then lexicographical).
    let mut config_paths: Vec<&String> = all_files
        .iter()
        .filter(|p| {
            let file_name = p.rsplit('/').next().unwrap_or(p);
            file_name.eq_ignore_ascii_case("MicrosoftGame.config")
        })
        .collect();
    config_paths.sort_by_key(|p| (p.matches('/').count(), p.as_str()));

    for cfg_path in config_paths {
        let xml = read_vfs_text(vfs, cfg_path)?;
        for exe_rel in parse_microsoft_game_config_executables(&xml) {
            let candidate = join_relative_vfs_path(parent_dir(cfg_path), &exe_rel);
            if let Ok(norm) = normalize_path(&candidate)
                && vfs.stat(&norm).is_ok()
            {
                return Ok(norm);
            }
        }
    }

    // Fallback: first .exe discovered in deterministic sorted order.
    if let Some(first_exe) = all_files
        .iter()
        .find(|p| p.to_ascii_lowercase().ends_with(".exe"))
    {
        return Ok(first_exe.clone());
    }

    bail!("no .exe executable found in .szvd archive (pass --entry <VFS_PATH> explicitly)")
}

fn strip_xml_comments(xml: &str) -> String {
    let mut out = String::with_capacity(xml.len());
    let mut rest = xml;
    while let Some(start) = rest.find("<!--") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 4..];
        if let Some(end) = after_open.find("-->") {
            rest = &after_open[end + 3..];
        } else {
            // Unclosed XML comment: ignore trailing content.
            return out;
        }
    }
    out.push_str(rest);
    out
}

/// Parse all `<Executable ... Name="..."/>` entries from `MicrosoftGame.config` without external XML crates.
fn parse_microsoft_game_config_executables(xml: &str) -> Vec<String> {
    let stripped = strip_xml_comments(xml);
    let lower = stripped.to_ascii_lowercase();
    let mut results = Vec::new();
    let mut search_from = 0usize;
    while let Some(rel_idx) = lower[search_from..].find("<executable") {
        let tag_start = search_from + rel_idx;
        let after_tag = tag_start + "<executable".len();
        let next_ch = stripped.as_bytes().get(after_tag).copied();
        if !matches!(next_ch, Some(b' ' | b'\t' | b'\r' | b'\n' | b'/' | b'>')) {
            search_from = after_tag;
            continue;
        }
        let Some(rel_end) = stripped[after_tag..].find('>') else {
            break;
        };
        let tag_end = after_tag + rel_end;
        let tag_body = &stripped[after_tag..tag_end];
        if let Some(name_val) = extract_xml_attr(tag_body, "Name") {
            let cleaned = name_val.trim();
            if !cleaned.is_empty() {
                results.push(cleaned.to_string());
            }
        }
        search_from = tag_end + 1;
    }
    results
}

#[cfg(test)]
fn parse_microsoft_game_config_executable(xml: &str) -> Option<String> {
    parse_microsoft_game_config_executables(xml)
        .into_iter()
        .next()
}

fn extract_xml_attr(attrs: &str, target_name: &str) -> Option<String> {
    let bytes = attrs.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b'/') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let name_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' {
            i += 1;
        }
        let name = &attrs[name_start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1; // skip '='
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let quote = bytes[i];
        if quote == b'"' || quote == b'\'' {
            i += 1;
            let val_start = i;
            while i < bytes.len() && bytes[i] != quote {
                i += 1;
            }
            let val = &attrs[val_start..i];
            if i < bytes.len() {
                i += 1;
            }
            if name.eq_ignore_ascii_case(target_name) {
                return Some(val.to_string());
            }
        } else {
            let val_start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            let val = &attrs[val_start..i];
            if name.eq_ignore_ascii_case(target_name) {
                return Some(val.to_string());
            }
        }
    }
    None
}

pub(crate) fn parent_dir(path: &str) -> &str {
    path.rsplit_once('/').map(|(dir, _)| dir).unwrap_or("")
}

fn join_relative_vfs_path(base_dir: &str, rel: &str) -> String {
    let cleaned = rel
        .trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .trim_start_matches('/')
        .to_string();
    if base_dir.is_empty() {
        cleaned
    } else {
        format!("{base_dir}/{cleaned}")
    }
}

pub(crate) fn collect_search_dirs(entry_path: &str) -> Vec<String> {
    let entry_dir = parent_dir(entry_path);
    if entry_dir.is_empty() {
        Vec::new()
    } else {
        vec![entry_dir.to_string()]
    }
}

/// Compute the relative virtual address (`rip - base`) when `rip` falls inside `[base, base + size)`.
fn compute_host_rva(rip: usize, base: usize, size: usize) -> Option<usize> {
    if base != 0 && size != 0 && rip >= base && rip < base.saturating_add(size) {
        Some(rip - base)
    } else {
        None
    }
}

#[cfg(any(all(windows, target_arch = "x86_64"), test))]
mod veh_sibling {
    use std::io::{Cursor, Write as _};
    use std::sync::atomic::{AtomicU32, Ordering};

    pub(super) const MAX_SIBLING_DUMPS: u32 = 4;
    pub(super) const SIBLING_STACK_SCAN_QWORDS: usize = 128;
    pub(super) const MAX_SIBLING_FRAMES: usize = 6;
    pub(super) const MAX_SIBLING_THREADS: usize = 64;
    pub(super) const SIBLING_LINE_BUF_LEN: usize = 256;
    pub(super) const STACK_SCAN_QWORDS: usize = 128;
    pub(super) const MAX_STACK_SCAN_MATCHES: usize = 24;
    pub(super) const STACK_SCAN_BUF_LEN: usize = 3072;

    static VEH_SIBLING_DUMP_COUNT: AtomicU32 = AtomicU32::new(0);

    /// Claim one bounded sibling thread dump slot for the current boot-probe session.
    pub(super) fn try_claim_dump() -> bool {
        VEH_SIBLING_DUMP_COUNT
            .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                (count < MAX_SIBLING_DUMPS).then_some(count + 1)
            })
            .is_ok()
    }

    /// Reset the bounded sibling thread dump counter (called on VEH install and drop).
    pub(super) fn reset_dump_guard() {
        VEH_SIBLING_DUMP_COUNT.store(0, Ordering::Release);
    }

    /// Collect and format up to [`MAX_STACK_SCAN_MATCHES`] stack slots whose values
    /// fall inside a registered guest module span, scanning at most
    /// [`STACK_SCAN_QWORDS`] qwords starting at `rsp`.
    ///
    /// Stops early if `read_qword` returns `None` (unreadable or overflowing address)
    /// or once [`MAX_STACK_SCAN_MATCHES`] matching entries have been written.
    pub(super) fn format_stack_scan<R, L>(
        rsp: usize,
        buf: &mut [u8],
        mut read_qword: R,
        mut lookup_base: L,
    ) -> usize
    where
        R: FnMut(usize) -> Option<u64>,
        L: FnMut(usize) -> Option<usize>,
    {
        let mut cursor = Cursor::new(buf);
        let mut matches = 0usize;
        for i in 0..STACK_SCAN_QWORDS {
            if matches >= MAX_STACK_SCAN_MATCHES {
                break;
            }
            let Some(off) = i.checked_mul(std::mem::size_of::<u64>()) else {
                break;
            };
            let Some(slot_addr) = rsp.checked_add(off) else {
                break;
            };
            let Some(val) = read_qword(slot_addr) else {
                break;
            };
            if let Some(mod_base) = lookup_base(val as usize) {
                let mod_rva = (val as usize).saturating_sub(mod_base);
                let _ = writeln!(
                    cursor,
                    "  stack[+0x{off:02X}]=0x{val:016X} (base=0x{mod_base:016X} rva=0x{mod_rva:X})"
                );
                matches += 1;
            }
        }
        cursor.position() as usize
    }

    /// Compact, allocation-free snapshot of a sibling thread that references guest code.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct SiblingThreadSnapshot {
        pub(super) tid: u32,
        pub(super) rip_host: u64,
        pub(super) rip_rva: Option<u64>,
        pub(super) frames: [u64; MAX_SIBLING_FRAMES],
        pub(super) frame_count: usize,
    }

    /// Build a [`SiblingThreadSnapshot`] from a captured RIP and scanned stack qwords.
    ///
    /// Returns `None` when neither `rip` nor any scanned stack qword (within
    /// [`SIBLING_STACK_SCAN_QWORDS`]) falls inside a registered guest module span.
    pub(super) fn build_snapshot<F>(
        tid: u32,
        rip: u64,
        stack_qwords: &[u64],
        mut lookup_base: F,
    ) -> Option<SiblingThreadSnapshot>
    where
        F: FnMut(usize) -> Option<usize>,
    {
        let rip_rva =
            lookup_base(rip as usize).map(|base| (rip as usize).saturating_sub(base) as u64);
        let mut frames = [0u64; MAX_SIBLING_FRAMES];
        let mut frame_count = 0usize;
        for &val in stack_qwords.iter().take(SIBLING_STACK_SCAN_QWORDS) {
            if frame_count == MAX_SIBLING_FRAMES {
                break;
            }
            if let Some(base) = lookup_base(val as usize) {
                frames[frame_count] = (val as usize).saturating_sub(base) as u64;
                frame_count += 1;
            }
        }
        if rip_rva.is_none() && frame_count == 0 {
            return None;
        }
        Some(SiblingThreadSnapshot {
            tid,
            rip_host: rip,
            rip_rva,
            frames,
            frame_count,
        })
    }

    /// Format a [`SiblingThreadSnapshot`] into a caller-provided buffer without heap allocation.
    pub(super) fn format_snapshot(snapshot: &SiblingThreadSnapshot, buf: &mut [u8]) -> usize {
        let mut cursor = Cursor::new(buf);
        let _ = write!(cursor, "[nyxia-veh]   sibling tid={} ", snapshot.tid);
        if let Some(rva) = snapshot.rip_rva {
            let _ = write!(cursor, "rip=rva=0x{rva:08X}");
        } else {
            let _ = write!(cursor, "rip=host=0x{:X}", snapshot.rip_host);
        }
        let _ = write!(cursor, " frames=[");
        let count = snapshot.frame_count.min(MAX_SIBLING_FRAMES);
        for (i, &frame_rva) in snapshot.frames[..count].iter().enumerate() {
            if i > 0 {
                let _ = write!(cursor, ", ");
            }
            let _ = write!(cursor, "0x{frame_rva:08X}");
        }
        let _ = writeln!(cursor, "]");
        cursor.position() as usize
    }

    /// Tracks the bounded number of emitted sibling thread snapshots.
    pub(super) struct BoundedSnapshotCounter {
        count: usize,
        limit: usize,
    }

    impl BoundedSnapshotCounter {
        pub(super) const fn new(limit: usize) -> Self {
            Self { count: 0, limit }
        }

        pub(super) fn can_accept(&self) -> bool {
            self.count < self.limit
        }

        pub(super) fn record(&mut self) -> bool {
            if self.count < self.limit {
                self.count += 1;
                true
            } else {
                false
            }
        }

        #[cfg(test)]
        pub(super) fn count(&self) -> usize {
            self.count
        }
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod veh {
    use std::ffi::c_void;
    use std::io::{Cursor, Write as _};
    use std::mem::{offset_of, size_of};
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

    use nyxia_hle::{LoadedImage, lookup_module_base_for_pc};

    static VEH_HOST_TLS_SLOT0: AtomicUsize = AtomicUsize::new(0);
    static VEH_GUEST_TLS_BLOCK: AtomicUsize = AtomicUsize::new(0);
    static VEH_GUEST_TLS_INDEX: AtomicU32 = AtomicU32::new(0);
    static VEH_HOST_IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
    static VEH_HOST_IMAGE_SIZE: AtomicUsize = AtomicUsize::new(0);
    static HOST_FAULT_LOG_COUNT: AtomicU32 = AtomicU32::new(0);
    static GUEST_FAULT_COUNT: AtomicU32 = AtomicU32::new(0);
    static GUEST_BREAKPOINT_COUNT: AtomicU32 = AtomicU32::new(0);

    const MAX_HOST_FAULT_LOGS: u32 = 4;

    const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
    const STD_ERROR_HANDLE: u32 = 0xFFFF_FFF4; // (DWORD)-12

    const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
    const EXCEPTION_ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
    const EXCEPTION_INT_DIVIDE_BY_ZERO: u32 = 0xC000_0094;
    const EXCEPTION_PRIV_INSTRUCTION: u32 = 0xC000_0096;
    const EXCEPTION_STACK_OVERFLOW: u32 = 0xC000_00FD;
    const EXCEPTION_BREAKPOINT: u32 = 0x8000_0003;

    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_READONLY: u32 = 0x02;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const PAGE_GUARD: u32 = 0x100;
    const READABLE_PROTECT_MASK: u32 =
        PAGE_READONLY | PAGE_READWRITE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE;

    const INVALID_HANDLE_VALUE: *mut c_void = -1isize as *mut c_void;
    const TH32CS_SNAPTHREAD: u32 = 0x0000_0004;
    const THREAD_SUSPEND_RESUME: u32 = 0x0002;
    const THREAD_GET_CONTEXT: u32 = 0x0008;
    const CONTEXT_AMD64: u32 = 0x0010_0000;
    const CONTEXT_CONTROL: u32 = CONTEXT_AMD64 | 0x0000_0001;

    #[repr(C)]
    struct ExceptionRecord {
        exception_code: u32,
        exception_flags: u32,
        exception_record: *const ExceptionRecord,
        exception_address: *const c_void,
        number_parameters: u32,
        _pad: u32,
        exception_information: [usize; 15],
    }

    #[repr(C, align(16))]
    struct Win64Context {
        _pad0: [u8; 0x78],
        rax: u64,
        rcx: u64,
        rdx: u64,
        rbx: u64,
        rsp: u64,
        rbp: u64,
        rsi: u64,
        rdi: u64,
        r8: u64,
        r9: u64,
        r10: u64,
        r11: u64,
        r12: u64,
        r13: u64,
        r14: u64,
        r15: u64,
        rip: u64,
    }

    const _: () = {
        assert!(offset_of!(Win64Context, rax) == 0x78);
        assert!(offset_of!(Win64Context, rcx) == 0x80);
        assert!(offset_of!(Win64Context, rdx) == 0x88);
        assert!(offset_of!(Win64Context, rbx) == 0x90);
        assert!(offset_of!(Win64Context, rsp) == 0x98);
        assert!(offset_of!(Win64Context, rbp) == 0xA0);
        assert!(offset_of!(Win64Context, rsi) == 0xA8);
        assert!(offset_of!(Win64Context, rdi) == 0xB0);
        assert!(offset_of!(Win64Context, r8) == 0xB8);
        assert!(offset_of!(Win64Context, r9) == 0xC0);
        assert!(offset_of!(Win64Context, r10) == 0xC8);
        assert!(offset_of!(Win64Context, r11) == 0xD0);
        assert!(offset_of!(Win64Context, r12) == 0xD8);
        assert!(offset_of!(Win64Context, r13) == 0xE0);
        assert!(offset_of!(Win64Context, r14) == 0xE8);
        assert!(offset_of!(Win64Context, r15) == 0xF0);
        assert!(offset_of!(Win64Context, rip) == 0xF8);
    };

    #[repr(C)]
    #[derive(Default)]
    struct MemoryBasicInformation {
        base_address: usize,
        allocation_base: usize,
        allocation_protect: u32,
        partition_id: u16,
        _pad0: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        mem_type: u32,
        _pad1: u32,
    }

    const _: () = {
        assert!(size_of::<MemoryBasicInformation>() == 48);
    };

    #[repr(C)]
    struct ExceptionPointers {
        exception_record: *mut ExceptionRecord,
        context_record: *mut Win64Context,
    }

    /// Full 16-byte-aligned Win64 `CONTEXT` storage (1232 bytes) for `GetThreadContext`.
    #[repr(C, align(16))]
    struct FullWin64Context {
        _pad0: [u8; 0x30],
        context_flags: u32,
        _pad1: [u8; 0x64],
        rsp: u64,
        _pad2: [u8; 0x58],
        rip: u64,
        _pad3: [u8; 0x3D0],
    }

    impl FullWin64Context {
        const fn zeroed() -> Self {
            Self {
                _pad0: [0; 0x30],
                context_flags: 0,
                _pad1: [0; 0x64],
                rsp: 0,
                _pad2: [0; 0x58],
                rip: 0,
                _pad3: [0; 0x3D0],
            }
        }
    }

    const _: () = {
        assert!(size_of::<FullWin64Context>() == 0x4D0);
        assert!(std::mem::align_of::<FullWin64Context>() == 16);
        assert!(offset_of!(FullWin64Context, context_flags) == 0x30);
        assert!(offset_of!(FullWin64Context, rsp) == 0x98);
        assert!(offset_of!(FullWin64Context, rip) == 0xF8);
    };

    /// Win32 `THREADENTRY32` layout for `Thread32First` / `Thread32Next`.
    #[repr(C)]
    struct ThreadEntry32 {
        dw_size: u32,
        cnt_usage: u32,
        th32_thread_id: u32,
        th32_owner_process_id: u32,
        tp_base_pri: i32,
        tp_delta_pri: i32,
        dw_flags: u32,
    }

    const _: () = {
        assert!(size_of::<ThreadEntry32>() == 28);
        assert!(offset_of!(ThreadEntry32, th32_thread_id) == 8);
        assert!(offset_of!(ThreadEntry32, th32_owner_process_id) == 12);
    };

    struct HandleGuard(*mut c_void);

    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
                // SAFETY: `self.0` is an owned Win32 handle.
                unsafe {
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }

    struct SuspendedThreadGuard {
        handle: *mut c_void,
    }

    impl SuspendedThreadGuard {
        unsafe fn suspend(tid: u32) -> Option<Self> {
            // SAFETY: `OpenThread` returns null on failure or an owned handle with the requested rights.
            let handle = unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, 0, tid) };
            if handle.is_null() {
                return None;
            }
            // SAFETY: `handle` is valid and grants `THREAD_SUSPEND_RESUME`.
            let prev_count = unsafe { SuspendThread(handle) };
            if prev_count == u32::MAX {
                // SAFETY: `handle` is valid and owned by this function on failure.
                unsafe {
                    let _ = CloseHandle(handle);
                }
                return None;
            }
            Some(Self { handle })
        }
    }

    impl Drop for SuspendedThreadGuard {
        fn drop(&mut self) {
            // SAFETY: `self.handle` is a valid suspended thread handle owned by this guard.
            unsafe {
                let _ = ResumeThread(self.handle);
                let _ = CloseHandle(self.handle);
            }
        }
    }

    type VectoredExceptionHandler =
        unsafe extern "system" fn(exception_info: *mut ExceptionPointers) -> i32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AddVectoredExceptionHandler(
            first: u32,
            handler: VectoredExceptionHandler,
        ) -> *mut c_void;
        fn RemoveVectoredExceptionHandler(handle: *mut c_void) -> u32;
        fn GetStdHandle(n_std_handle: u32) -> *mut c_void;
        fn GetModuleHandleW(lp_module_name: *const u16) -> *mut c_void;
        fn GetCurrentProcess() -> *mut c_void;
        fn GetCurrentProcessId() -> u32;
        fn GetCurrentThreadId() -> u32;
        fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> *mut c_void;
        fn Thread32First(h_snapshot: *mut c_void, lpte: *mut ThreadEntry32) -> i32;
        fn Thread32Next(h_snapshot: *mut c_void, lpte: *mut ThreadEntry32) -> i32;
        fn OpenThread(
            dw_desired_access: u32,
            b_inherit_handle: i32,
            dw_thread_id: u32,
        ) -> *mut c_void;
        fn SuspendThread(h_thread: *mut c_void) -> u32;
        fn ResumeThread(h_thread: *mut c_void) -> u32;
        fn GetThreadContext(h_thread: *mut c_void, lp_context: *mut FullWin64Context) -> i32;
        fn ReadProcessMemory(
            h_process: *mut c_void,
            lp_base_address: *const c_void,
            lp_buffer: *mut c_void,
            n_size: usize,
            lp_number_of_bytes_read: *mut usize,
        ) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn VirtualQuery(
            lp_address: *const c_void,
            lp_buffer: *mut MemoryBasicInformation,
            dw_length: usize,
        ) -> usize;
        fn WriteFile(
            h_file: *mut c_void,
            lp_buffer: *const u8,
            n_number_of_bytes_to_write: u32,
            lp_number_of_bytes_written: *mut u32,
            lp_overlapped: *mut c_void,
        ) -> i32;
        pub(super) fn SetThreadStackGuarantee(stack_size_in_bytes: *mut u32) -> i32;
    }

    pub(super) fn is_fatal_host_fault(code: u32) -> bool {
        matches!(
            code,
            EXCEPTION_ACCESS_VIOLATION
                | EXCEPTION_ILLEGAL_INSTRUCTION
                | EXCEPTION_INT_DIVIDE_BY_ZERO
                | EXCEPTION_PRIV_INSTRUCTION
                | EXCEPTION_STACK_OVERFLOW
        )
    }

    pub(super) fn reset_host_fault_log_count() {
        HOST_FAULT_LOG_COUNT.store(0, Ordering::Release);
        GUEST_FAULT_COUNT.store(0, Ordering::Release);
        GUEST_BREAKPOINT_COUNT.store(0, Ordering::Release);
        super::veh_sibling::reset_dump_guard();
    }

    pub(super) fn try_claim_host_fault_log_slot() -> bool {
        HOST_FAULT_LOG_COUNT
            .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                (count < MAX_HOST_FAULT_LOGS).then_some(count + 1)
            })
            .is_ok()
    }

    pub(super) fn snapshot_fault_counts() -> (u32, u32, u32) {
        (
            HOST_FAULT_LOG_COUNT.load(Ordering::Acquire),
            GUEST_FAULT_COUNT.load(Ordering::Acquire),
            GUEST_BREAKPOINT_COUNT.load(Ordering::Acquire),
        )
    }

    /// Lock-free saturating increment for handler-time counters (no allocation, no panics).
    fn bump_guest_counter(counter: &AtomicU32) {
        let _ = counter.try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
            Some(count.saturating_add(1))
        });
    }

    fn fault_name(code: u32) -> Option<&'static str> {
        match code {
            EXCEPTION_ACCESS_VIOLATION => Some("ACCESS_VIOLATION"),
            EXCEPTION_ILLEGAL_INSTRUCTION => Some("ILLEGAL_INSTRUCTION"),
            EXCEPTION_INT_DIVIDE_BY_ZERO => Some("INT_DIVIDE_BY_ZERO"),
            EXCEPTION_PRIV_INSTRUCTION => Some("PRIV_INSTRUCTION"),
            EXCEPTION_STACK_OVERFLOW => Some("STACK_OVERFLOW"),
            EXCEPTION_BREAKPOINT => Some("BREAKPOINT"),
            _ => None,
        }
    }

    /// Verify via `VirtualQuery` that `[addr, addr + len)` lies in committed, readable, non-guard memory.
    fn is_readable_range(addr: usize, len: usize) -> bool {
        let Some(end) = addr.checked_add(len) else {
            return false;
        };
        let mut mbi = MemoryBasicInformation::default();
        // SAFETY: `mbi` is valid writable stack storage of `size_of::<MemoryBasicInformation>()` bytes.
        let queried = unsafe {
            VirtualQuery(
                addr as *const c_void,
                &mut mbi,
                size_of::<MemoryBasicInformation>(),
            )
        };
        if queried < size_of::<MemoryBasicInformation>() {
            return false;
        }
        if mbi.state != MEM_COMMIT
            || (mbi.protect & PAGE_GUARD) != 0
            || (mbi.protect & READABLE_PROTECT_MASK) == 0
        {
            return false;
        }
        let region_end = mbi.base_address.saturating_add(mbi.region_size);
        addr >= mbi.base_address && end <= region_end
    }

    /// Safely read a `u64` from `addr` after verifying via `VirtualQuery` that the
    /// entire 8-byte span lies in committed, readable, non-guard memory.
    unsafe fn try_read_u64_safe(addr: usize) -> Option<u64> {
        if !is_readable_range(addr, size_of::<u64>()) {
            return None;
        }
        // SAFETY: `is_readable_range` confirmed `[addr, addr + 8)` is committed and readable.
        Some(unsafe { std::ptr::read_unaligned(addr as *const u64) })
    }

    unsafe fn write_stderr(bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        // SAFETY: `GetStdHandle` and `WriteFile` write a caller-provided buffer to stderr without heap allocation.
        unsafe {
            let stderr_handle = GetStdHandle(STD_ERROR_HANDLE);
            if !stderr_handle.is_null() && stderr_handle != (-1isize as *mut c_void) {
                let mut written = 0u32;
                let _ = WriteFile(
                    stderr_handle,
                    bytes.as_ptr(),
                    bytes.len() as u32,
                    &mut written,
                    std::ptr::null_mut(),
                );
            }
        }
    }

    #[inline(never)]
    unsafe fn emit_stack_scan(rsp: usize) {
        let mut scan_buf = [0u8; super::veh_sibling::STACK_SCAN_BUF_LEN];
        let len = super::veh_sibling::format_stack_scan(
            rsp,
            &mut scan_buf,
            // SAFETY: `try_read_u64_safe` validates each 8-byte read with `VirtualQuery`.
            |slot_addr| unsafe { try_read_u64_safe(slot_addr) },
            lookup_module_base_for_pc,
        );
        // SAFETY: `scan_buf[..len]` is valid formatted output on the stack.
        unsafe { write_stderr(&scan_buf[..len]) };
    }

    #[inline(never)]
    unsafe fn emit_sibling_thread_snapshots() {
        use super::veh_sibling::{
            BoundedSnapshotCounter, MAX_SIBLING_THREADS, SIBLING_LINE_BUF_LEN,
            SIBLING_STACK_SCAN_QWORDS, build_snapshot, format_snapshot,
        };

        // SAFETY: `GetCurrentProcess`, `GetCurrentProcessId`, and `GetCurrentThreadId` are always safe.
        let (process, current_pid, current_tid) = unsafe {
            (
                GetCurrentProcess(),
                GetCurrentProcessId(),
                GetCurrentThreadId(),
            )
        };
        // SAFETY: `TH32CS_SNAPTHREAD` uses a kernel snapshot and does not acquire the loader lock.
        let snap_handle = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
        if snap_handle.is_null() || snap_handle == INVALID_HANDLE_VALUE {
            return;
        }
        let _snap_guard = HandleGuard(snap_handle);

        let mut entry = ThreadEntry32 {
            dw_size: size_of::<ThreadEntry32>() as u32,
            cnt_usage: 0,
            th32_thread_id: 0,
            th32_owner_process_id: 0,
            tp_base_pri: 0,
            tp_delta_pri: 0,
            dw_flags: 0,
        };
        // SAFETY: `snap_handle` is valid and `entry.dw_size` is initialized to `size_of::<ThreadEntry32>()`.
        let mut has_entry = unsafe { Thread32First(snap_handle, &mut entry) } != 0;
        let mut counter = BoundedSnapshotCounter::new(MAX_SIBLING_THREADS);
        let mut raw_stack = [0u64; SIBLING_STACK_SCAN_QWORDS];
        let mut line_buf = [0u8; SIBLING_LINE_BUF_LEN];

        while has_entry && counter.can_accept() {
            let tid = if entry.dw_size >= 16 && entry.th32_owner_process_id == current_pid {
                entry.th32_thread_id
            } else {
                0
            };
            if tid != 0 && tid != current_tid {
                let mut ctx = FullWin64Context::zeroed();
                ctx.context_flags = CONTEXT_CONTROL;
                let mut bytes_read = 0usize;
                let captured = {
                    // SAFETY: `tid` is a sibling thread in the current process (`tid != current_tid`).
                    let Some(guard) = (unsafe { SuspendedThreadGuard::suspend(tid) }) else {
                        has_entry = unsafe { Thread32Next(snap_handle, &mut entry) } != 0;
                        continue;
                    };
                    // SAFETY: `guard.handle` is suspended and `ctx` is 16-byte aligned and 1232 bytes long.
                    let ok = unsafe { GetThreadContext(guard.handle, &mut ctx) } != 0;
                    if ok && ctx.rsp != 0 {
                        // SAFETY: `ReadProcessMemory` safely copies readable bytes without faulting on guard pages.
                        let _ = unsafe {
                            ReadProcessMemory(
                                process,
                                ctx.rsp as *const c_void,
                                raw_stack.as_mut_ptr().cast::<c_void>(),
                                size_of_val(&raw_stack),
                                &mut bytes_read,
                            )
                        };
                    }
                    ok.then_some((
                        ctx.rip,
                        (bytes_read.min(size_of_val(&raw_stack))) / size_of::<u64>(),
                    ))
                };
                // `SuspendedThreadGuard` is already dropped here so the sibling thread has resumed
                // before module-span resolution or stderr output.
                if let Some((rip, qwords_read)) = captured
                    && let Some(snapshot) = build_snapshot(
                        tid,
                        rip,
                        &raw_stack[..qwords_read],
                        lookup_module_base_for_pc,
                    )
                {
                    let len = format_snapshot(&snapshot, &mut line_buf);
                    // SAFETY: `line_buf[..len]` is valid formatted output on the stack.
                    unsafe { write_stderr(&line_buf[..len]) };
                    let _ = counter.record();
                }
            }
            // SAFETY: `snap_handle` is valid and `entry` was initialized for `Thread32First`.
            has_entry = unsafe { Thread32Next(snap_handle, &mut entry) } != 0;
        }
    }

    unsafe extern "system" fn diagnostic_veh_handler(
        exception_info: *mut ExceptionPointers,
    ) -> i32 {
        if exception_info.is_null() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // SAFETY: Windows passes a valid `EXCEPTION_POINTERS` pointer to VEH callbacks.
        let (record_ptr, ctx_ptr) = unsafe {
            (
                (*exception_info).exception_record,
                (*exception_info).context_record,
            )
        };
        if record_ptr.is_null() || ctx_ptr.is_null() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // SAFETY: Both pointers were verified non-null above.
        let (record, ctx) = unsafe { (&*record_ptr, &*ctx_ptr) };
        let code = record.exception_code;
        let Some(name) = fault_name(code) else {
            return EXCEPTION_CONTINUE_SEARCH;
        };
        let rip = ctx.rip as usize;
        let module_base = lookup_module_base_for_pc(rip);
        if module_base.is_none() && (!is_fatal_host_fault(code) || !try_claim_host_fault_log_slot())
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        if module_base.is_some() {
            bump_guest_counter(&GUEST_FAULT_COUNT);
            if code == EXCEPTION_BREAKPOINT {
                bump_guest_counter(&GUEST_BREAKPOINT_COUNT);
            }
        }
        let num_params =
            (record.number_parameters as usize).min(record.exception_information.len());
        // SAFETY: `GetCurrentThreadId` is always safe and lock-free.
        let tid = unsafe { GetCurrentThreadId() };

        let mut header_buf = [0u8; 1024];
        let header_len = {
            let mut cursor = Cursor::new(&mut header_buf[..]);
            if let Some(base) = module_base {
                let rva = rip.saturating_sub(base);
                let _ = write!(
                    cursor,
                    "[nyxia-veh] guest fault {name} (0x{code:08X}) rip=0x{:016X} base=0x{base:016X} rva=0x{rva:X}",
                    ctx.rip
                );
            } else {
                let host_base = VEH_HOST_IMAGE_BASE.load(Ordering::Acquire);
                let host_size = VEH_HOST_IMAGE_SIZE.load(Ordering::Acquire);
                if let Some(host_rva) = super::compute_host_rva(rip, host_base, host_size) {
                    let _ = write!(
                        cursor,
                        "[nyxia-veh] host/external fault {name} (0x{code:08X}) rip=0x{:016X} host_base=0x{host_base:016X} host_rva=0x{host_rva:X}",
                        ctx.rip
                    );
                } else {
                    let _ = write!(
                        cursor,
                        "[nyxia-veh] host/external fault {name} (0x{code:08X}) rip=0x{:016X}",
                        ctx.rip
                    );
                }
            }
            let _ = write!(cursor, " tid={tid}");
            if code == EXCEPTION_ACCESS_VIOLATION && num_params >= 2 {
                let op = match record.exception_information[0] {
                    0 => "read",
                    1 => "write",
                    8 => "exec",
                    _ => "unknown",
                };
                let fault_addr = record.exception_information[1];
                let _ = write!(cursor, " av={op} fault_addr=0x{fault_addr:016X}");
            } else if num_params >= 1 {
                let _ = write!(cursor, " info0=0x{:X}", record.exception_information[0]);
            }
            let _ = writeln!(cursor);
            let _ = writeln!(
                cursor,
                "  rax=0x{:016X} rbx=0x{:016X} rcx=0x{:016X} rdx=0x{:016X} rsi=0x{:016X} rdi=0x{:016X}",
                ctx.rax, ctx.rbx, ctx.rcx, ctx.rdx, ctx.rsi, ctx.rdi
            );
            let _ = writeln!(
                cursor,
                "  rbp=0x{:016X} rsp=0x{:016X} r8=0x{:016X} r9=0x{:016X} r10=0x{:016X} r11=0x{:016X}",
                ctx.rbp, ctx.rsp, ctx.r8, ctx.r9, ctx.r10, ctx.r11
            );
            let _ = writeln!(
                cursor,
                "  r12=0x{:016X} r13=0x{:016X} r14=0x{:016X} r15=0x{:016X}",
                ctx.r12, ctx.r13, ctx.r14, ctx.r15
            );
            let host_slot0 = VEH_HOST_TLS_SLOT0.load(Ordering::Acquire);
            let guest_block = VEH_GUEST_TLS_BLOCK.load(Ordering::Acquire);
            if host_slot0 != 0 || guest_block != 0 {
                let guest_idx = VEH_GUEST_TLS_INDEX.load(Ordering::Acquire);
                let _ = writeln!(
                    cursor,
                    "  tls host_slot0=0x{host_slot0:016X} guest_idx={guest_idx} guest_block=0x{guest_block:016X}"
                );
            }
            cursor.position() as usize
        };

        // Flush header + GPRs immediately before scanning the stack so telemetry is preserved
        // even if stack inspection faults. Skip stack scan on stack overflow to avoid a secondary guard hit.
        // SAFETY: `header_buf[..header_len]` is valid formatted output on the stack.
        unsafe { write_stderr(&header_buf[..header_len]) };
        if code == EXCEPTION_STACK_OVERFLOW {
            return EXCEPTION_CONTINUE_SEARCH;
        }

        // SAFETY: Stack scan validates every qword address via `VirtualQuery` before reading.
        unsafe { emit_stack_scan(ctx.rsp as usize) };
        if module_base.is_some() && super::veh_sibling::try_claim_dump() {
            // SAFETY: Bounded to `MAX_SIBLING_DUMPS` dumps per session, skips the faulting thread,
            // resumes each sibling before resolving spans or writing stderr, and uses stack buffers only.
            unsafe { emit_sibling_thread_snapshots() };
        }

        EXCEPTION_CONTINUE_SEARCH
    }

    pub(super) fn snapshot_host_image_bounds() -> (usize, usize) {
        // SAFETY: `GetModuleHandleW(null)` returns the current executable's HMODULE (image base).
        let base = unsafe { GetModuleHandleW(std::ptr::null()) as usize };
        let size_of_image = (|| -> Option<usize> {
            if base == 0 || !is_readable_range(base, 0x40) {
                return None;
            }
            // SAFETY: `is_readable_range` confirmed `[base, base + 0x40)` is readable.
            let mz = unsafe { std::ptr::read_unaligned(base as *const u16) };
            if mz != 0x5A4D {
                return None;
            }
            // SAFETY: `e_lfanew` is at offset `0x3C` within the validated 0x40-byte DOS header.
            let e_lfanew =
                unsafe { std::ptr::read_unaligned((base + 0x3C) as *const u32) } as usize;
            let pe_header = base.checked_add(e_lfanew)?;
            if !is_readable_range(pe_header, 0x58) {
                return None;
            }
            // SAFETY: `is_readable_range` confirmed `[pe_header, pe_header + 0x58)` is readable.
            let pe_sig = unsafe { std::ptr::read_unaligned(pe_header as *const u32) };
            if pe_sig != 0x0000_4550 {
                return None;
            }
            // SAFETY: Optional header magic is at `pe_header + 0x18`, within the 0x58-byte range.
            let opt_magic = unsafe { std::ptr::read_unaligned((pe_header + 0x18) as *const u16) };
            if opt_magic != 0x020B {
                return None;
            }
            // SAFETY: `SizeOfImage` is at `pe_header + 0x50`, within the 0x58-byte range.
            let size =
                unsafe { std::ptr::read_unaligned((pe_header + 0x50) as *const u32) } as usize;
            (size != 0).then_some(size)
        })()
        .unwrap_or(0);

        let stored_base = if size_of_image != 0 { base } else { 0 };
        VEH_HOST_IMAGE_BASE.store(stored_base, Ordering::Release);
        VEH_HOST_IMAGE_SIZE.store(size_of_image, Ordering::Release);
        (stored_base, size_of_image)
    }

    pub(super) struct DiagnosticVehGuard {
        handle: *mut c_void,
    }

    impl DiagnosticVehGuard {
        pub(super) fn install() -> Self {
            reset_host_fault_log_count();
            let _ = snapshot_host_image_bounds();
            // SAFETY: `diagnostic_veh_handler` has `extern "system"` ABI and never unwinds.
            let handle = unsafe { AddVectoredExceptionHandler(1, diagnostic_veh_handler) };
            Self { handle }
        }

        /// Snapshot the active guest entry thread's host TLS slot 0 and guest static TLS block
        /// into lock-free atomics for zero-allocation VEH fault reporting.
        pub(super) fn snapshot_thread_tls(entry_image: &LoadedImage) {
            let tls_table_raw: usize;
            // SAFETY: Reading the Win64 TEB `ThreadLocalStoragePointer` (`gs:[0x58]`) is valid on x86_64 Windows.
            unsafe {
                std::arch::asm!(
                    "mov {}, gs:[0x58]",
                    out(reg) tls_table_raw,
                    options(nostack, readonly, preserves_flags)
                );
            }
            let tls_table_ptr = tls_table_raw as *const usize;
            let host_slot0 = if !tls_table_ptr.is_null()
                && is_readable_range(tls_table_ptr as usize, size_of::<usize>())
            {
                // SAFETY: `is_readable_range` confirmed `[tls_table_ptr, tls_table_ptr + 8)` is readable.
                unsafe { std::ptr::read_unaligned(tls_table_ptr) }
            } else {
                0
            };
            VEH_HOST_TLS_SLOT0.store(host_slot0, Ordering::Release);

            if let Some(tpl) = entry_image.static_tls_template() {
                let idx_addr = entry_image.base().saturating_add(tpl.address_of_index_rva);
                if is_readable_range(idx_addr, size_of::<u32>()) {
                    // SAFETY: `is_readable_range` confirmed `[idx_addr, idx_addr + 4)` is readable.
                    let idx = unsafe { std::ptr::read_unaligned(idx_addr as *const u32) };
                    VEH_GUEST_TLS_INDEX.store(idx, Ordering::Release);
                    let guest_block = if !tls_table_ptr.is_null() {
                        (idx as usize)
                            .checked_mul(size_of::<usize>())
                            .and_then(|off| (tls_table_ptr as usize).checked_add(off))
                            .filter(|&slot_addr| is_readable_range(slot_addr, size_of::<usize>()))
                            .map_or(0, |slot_addr| {
                                // SAFETY: `is_readable_range` confirmed `[slot_addr, slot_addr + 8)` is readable.
                                unsafe { std::ptr::read_unaligned(slot_addr as *const usize) }
                            })
                    } else {
                        0
                    };
                    VEH_GUEST_TLS_BLOCK.store(guest_block, Ordering::Release);
                } else {
                    VEH_GUEST_TLS_INDEX.store(0, Ordering::Release);
                    VEH_GUEST_TLS_BLOCK.store(0, Ordering::Release);
                }
            } else {
                VEH_GUEST_TLS_INDEX.store(0, Ordering::Release);
                VEH_GUEST_TLS_BLOCK.store(0, Ordering::Release);
            }
        }
    }

    impl Drop for DiagnosticVehGuard {
        fn drop(&mut self) {
            VEH_HOST_TLS_SLOT0.store(0, Ordering::Release);
            VEH_GUEST_TLS_BLOCK.store(0, Ordering::Release);
            VEH_GUEST_TLS_INDEX.store(0, Ordering::Release);
            super::veh_sibling::reset_dump_guard();
            if !self.handle.is_null() {
                // SAFETY: `self.handle` was returned by `AddVectoredExceptionHandler`.
                unsafe {
                    let _ = RemoveVectoredExceptionHandler(self.handle);
                }
            }
        }
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
use nyxia_hle::HostExceptionDispatchGuard;
#[cfg(all(windows, target_arch = "x86_64"))]
use veh::DiagnosticVehGuard;

#[cfg(test)]
mod tests {
    use super::*;
    use nyxia_hle::pe::{
        IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT,
        IMAGE_DIRECTORY_ENTRY_EXCEPTION, IMAGE_DIRECTORY_ENTRY_EXPORT,
        IMAGE_DIRECTORY_ENTRY_IMPORT, IMAGE_DIRECTORY_ENTRY_TLS, IMAGE_FILE_DLL,
        IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_SCN_MEM_EXECUTE,
        IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE,
    };
    use nyxia_vfs::{SzvdOptions, SzvdWriter};

    #[cfg(target_arch = "x86_64")]
    static TRACE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Build a clean-room synthetic PE32+ image with optional exports, eager imports,
    /// delay-load imports, and `.pdata` `RUNTIME_FUNCTION` entries.
    fn build_synthetic_pe(
        is_dll: bool,
        exports: &[&str],
        eager_imports: &[(&str, &[&str])],
        delay_imports: &[(&str, &[&str])],
        pdata_count: usize,
    ) -> Vec<u8> {
        // Layout:
        // 0x0000..0x0200: DOS + NT headers + 2 section headers (.text @ RVA 0x1000, .rdata @ RVA 0x2000)
        // 0x0200..0x0400: .text (file 0x200, RVA 0x1000)
        // 0x0400..0x1400: .rdata (file 0x400, RVA 0x2000)
        let mut pe = vec![0u8; 0x1400];
        pe[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes()); // MZ
        pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        pe[0x80..0x84].copy_from_slice(b"PE\0\0");

        let coff = 0x84;
        pe[coff..coff + 2].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
        pe[coff + 2..coff + 4].copy_from_slice(&2u16.to_le_bytes()); // 2 sections
        pe[coff + 16..coff + 18].copy_from_slice(&240u16.to_le_bytes());
        let chars = if is_dll {
            0x0022u16 | IMAGE_FILE_DLL
        } else {
            0x0022u16
        };
        pe[coff + 18..coff + 20].copy_from_slice(&chars.to_le_bytes());

        let opt = 0x98;
        pe[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
        pe[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // AddressOfEntryPoint
        pe[opt + 24..opt + 32].copy_from_slice(&0x0000_0001_4000_0000u64.to_le_bytes()); // ImageBase
        pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
        pe[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes()); // FileAlignment
        pe[opt + 56..opt + 60].copy_from_slice(&0x4000u32.to_le_bytes()); // SizeOfImage
        pe[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes()); // SizeOfHeaders
        pe[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // Subsystem
        pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes

        let sec0 = opt + 240;
        pe[sec0..sec0 + 5].copy_from_slice(b".text");
        pe[sec0 + 8..sec0 + 12].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sec0 + 12..sec0 + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[sec0 + 16..sec0 + 20].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sec0 + 20..sec0 + 24].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sec0 + 36..sec0 + 40].copy_from_slice(
            &(0x0000_0020u32 | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ).to_le_bytes(),
        );

        let sec1 = sec0 + 40;
        pe[sec1..sec1 + 6].copy_from_slice(b".rdata");
        pe[sec1 + 8..sec1 + 12].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[sec1 + 12..sec1 + 16].copy_from_slice(&0x2000u32.to_le_bytes());
        pe[sec1 + 16..sec1 + 20].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[sec1 + 20..sec1 + 24].copy_from_slice(&0x400u32.to_le_bytes());
        pe[sec1 + 36..sec1 + 40]
            .copy_from_slice(&(IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE).to_le_bytes());

        // Helper to map RVA in .rdata (0x2000..0x3000) -> file offset (0x400..0x1400)
        let mut cursor = 0x400usize;
        let alloc = |cursor: &mut usize, size: usize| -> (usize, u32) {
            let align = (*cursor + 7) & !7;
            let file_off = align;
            let rva = 0x2000u32 + (file_off - 0x400) as u32;
            *cursor = file_off + size;
            (file_off, rva)
        };
        let dd_base = opt + 112;
        let set_dd = |pe: &mut [u8], idx: usize, rva: u32, size: u32| {
            let off = dd_base + idx * 8;
            pe[off..off + 4].copy_from_slice(&rva.to_le_bytes());
            pe[off + 4..off + 8].copy_from_slice(&size.to_le_bytes());
        };

        // 1. Exports
        if !exports.is_empty() {
            let (dir_off, dir_rva) = alloc(&mut cursor, 40);
            let (eat_off, eat_rva) = alloc(&mut cursor, exports.len() * 4);
            let (npt_off, npt_rva) = alloc(&mut cursor, exports.len() * 4);
            let (ord_off, ord_rva) = alloc(&mut cursor, exports.len() * 2);
            let dll_name = b"sib.dll\0";
            let (name_off, name_rva) = alloc(&mut cursor, dll_name.len());
            pe[name_off..name_off + dll_name.len()].copy_from_slice(dll_name);

            pe[dir_off + 12..dir_off + 16].copy_from_slice(&name_rva.to_le_bytes());
            pe[dir_off + 16..dir_off + 20].copy_from_slice(&1u32.to_le_bytes()); // Base = 1
            pe[dir_off + 20..dir_off + 24].copy_from_slice(&(exports.len() as u32).to_le_bytes());
            pe[dir_off + 24..dir_off + 28].copy_from_slice(&(exports.len() as u32).to_le_bytes());
            pe[dir_off + 28..dir_off + 32].copy_from_slice(&eat_rva.to_le_bytes());
            pe[dir_off + 32..dir_off + 36].copy_from_slice(&npt_rva.to_le_bytes());
            pe[dir_off + 36..dir_off + 40].copy_from_slice(&ord_rva.to_le_bytes());

            for (i, sym) in exports.iter().enumerate() {
                let func_rva = 0x1000u32 + (i as u32) * 16;
                pe[eat_off + i * 4..eat_off + i * 4 + 4].copy_from_slice(&func_rva.to_le_bytes());
                let (s_off, s_rva) = alloc(&mut cursor, sym.len() + 1);
                pe[s_off..s_off + sym.len()].copy_from_slice(sym.as_bytes());
                pe[npt_off + i * 4..npt_off + i * 4 + 4].copy_from_slice(&s_rva.to_le_bytes());
                pe[ord_off + i * 2..ord_off + i * 2 + 2].copy_from_slice(&(i as u16).to_le_bytes());
            }
            set_dd(&mut pe, IMAGE_DIRECTORY_ENTRY_EXPORT, dir_rva, 40);
        }

        // 2. Eager imports
        if !eager_imports.is_empty() {
            let desc_bytes = (eager_imports.len() + 1) * 20;
            let (desc_off, desc_rva) = alloc(&mut cursor, desc_bytes);
            for (i, (dll, syms)) in eager_imports.iter().enumerate() {
                let (d_off, d_rva) = alloc(&mut cursor, dll.len() + 1);
                pe[d_off..d_off + dll.len()].copy_from_slice(dll.as_bytes());

                let (ilt_off, ilt_rva) = alloc(&mut cursor, (syms.len() + 1) * 8);
                let (iat_off, iat_rva) = alloc(&mut cursor, (syms.len() + 1) * 8);
                for (j, sym) in syms.iter().enumerate() {
                    let (hn_off, hn_rva) = alloc(&mut cursor, 2 + sym.len() + 1);
                    pe[hn_off + 2..hn_off + 2 + sym.len()].copy_from_slice(sym.as_bytes());
                    let entry = u64::from(hn_rva);
                    pe[ilt_off + j * 8..ilt_off + j * 8 + 8].copy_from_slice(&entry.to_le_bytes());
                    pe[iat_off + j * 8..iat_off + j * 8 + 8].copy_from_slice(&entry.to_le_bytes());
                }

                let ent = desc_off + i * 20;
                pe[ent..ent + 4].copy_from_slice(&ilt_rva.to_le_bytes());
                pe[ent + 12..ent + 16].copy_from_slice(&d_rva.to_le_bytes());
                pe[ent + 16..ent + 20].copy_from_slice(&iat_rva.to_le_bytes());
            }
            set_dd(
                &mut pe,
                IMAGE_DIRECTORY_ENTRY_IMPORT,
                desc_rva,
                desc_bytes as u32,
            );
        }

        // 3. Delay-load imports (IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT = 13, 32-byte descriptors)
        if !delay_imports.is_empty() {
            let desc_bytes = (delay_imports.len() + 1) * 32;
            let (desc_off, desc_rva) = alloc(&mut cursor, desc_bytes);
            for (i, (dll, syms)) in delay_imports.iter().enumerate() {
                let (d_off, d_rva) = alloc(&mut cursor, dll.len() + 1);
                pe[d_off..d_off + dll.len()].copy_from_slice(dll.as_bytes());

                let (int_off, int_rva) = alloc(&mut cursor, (syms.len() + 1) * 8);
                let (_iat_off, iat_rva) = alloc(&mut cursor, (syms.len() + 1) * 8);
                for (j, sym) in syms.iter().enumerate() {
                    let (hn_off, hn_rva) = alloc(&mut cursor, 2 + sym.len() + 1);
                    pe[hn_off + 2..hn_off + 2 + sym.len()].copy_from_slice(sym.as_bytes());
                    let entry = u64::from(hn_rva);
                    pe[int_off + j * 8..int_off + j * 8 + 8].copy_from_slice(&entry.to_le_bytes());
                }

                let ent = desc_off + i * 32;
                pe[ent..ent + 4].copy_from_slice(&1u32.to_le_bytes()); // grAttrs = 1 (RVA-based)
                pe[ent + 4..ent + 8].copy_from_slice(&d_rva.to_le_bytes());
                pe[ent + 12..ent + 16].copy_from_slice(&iat_rva.to_le_bytes());
                pe[ent + 16..ent + 20].copy_from_slice(&int_rva.to_le_bytes());
            }
            set_dd(
                &mut pe,
                IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT,
                desc_rva,
                desc_bytes as u32,
            );
        }

        // 4. .pdata RUNTIME_FUNCTION entries (12 bytes each: BeginAddress, EndAddress, UnwindInfo)
        if pdata_count > 0 {
            let pdata_bytes = pdata_count * 12;
            let (p_off, p_rva) = alloc(&mut cursor, pdata_bytes);
            for i in 0..pdata_count {
                let off = p_off + i * 12;
                let begin = 0x1000u32 + (i as u32) * 16;
                let end = begin + 12;
                pe[off..off + 4].copy_from_slice(&begin.to_le_bytes());
                pe[off + 4..off + 8].copy_from_slice(&end.to_le_bytes());
                pe[off + 8..off + 12].copy_from_slice(&0x2000u32.to_le_bytes());
            }
            set_dd(
                &mut pe,
                IMAGE_DIRECTORY_ENTRY_EXCEPTION,
                p_rva,
                pdata_bytes as u32,
            );
        }

        // 5. Minimal .reloc block (0 entries) so PeLoader allows relocation away from ImageBase.
        let (reloc_off, reloc_rva) = alloc(&mut cursor, 8);
        pe[reloc_off..reloc_off + 4].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[reloc_off + 4..reloc_off + 8].copy_from_slice(&8u32.to_le_bytes());
        set_dd(&mut pe, IMAGE_DIRECTORY_ENTRY_BASERELOC, reloc_rva, 8);

        pe
    }

    #[test]
    fn parse_microsoft_game_config_handles_quotes_and_case() {
        let xml_double = r#"<Game><ExecutableList><Executable Name="bin\GameMain.exe" TargetDeviceFamily="Xbox"/></ExecutableList></Game>"#;
        assert_eq!(
            parse_microsoft_game_config_executable(xml_double).as_deref(),
            Some(r"bin\GameMain.exe")
        );

        let xml_single = r#"<Game><executable id='main' name='sub/app.exe' /></Game>"#;
        assert_eq!(
            parse_microsoft_game_config_executable(xml_single).as_deref(),
            Some("sub/app.exe")
        );
    }

    #[test]
    fn audit_and_dry_run_boot_cover_siblings_delay_pdata_and_blocked_vs_ready() {
        let tmp = std::env::temp_dir().join(format!("nyxia-boot-cli-test-{}", std::process::id()));
        let src_dir = tmp.join("src");
        let bin_dir = src_dir.join("bin");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&bin_dir).unwrap();

        // Sibling DLL: exports SibInit, imports kernel32!GetCurrentThreadId (resolved) + missing!SibMissing
        let sib_dll = build_synthetic_pe(
            true,
            &["SibInit"],
            &[
                ("kernel32.dll", &["GetCurrentThreadId"]),
                ("missing_dep.dll", &["SibMissing"]),
            ],
            &[],
            1,
        );
        std::fs::write(bin_dir.join("sib.dll"), &sib_dll).unwrap();

        // Ready EXE (no missing eager imports): imports sib!SibInit + kernel32!ExitProcess, delay-loads d3d12!D3D12CreateDevice, 2 .pdata entries
        let ready_exe = build_synthetic_pe(
            false,
            &[],
            &[
                ("sib.dll", &["SibInit"]),
                ("kernel32.dll", &["ExitProcess"]),
            ],
            &[("d3d12.dll", &["D3D12CreateDevice"])],
            2,
        );
        std::fs::write(bin_dir.join("ready.exe"), &ready_exe).unwrap();

        // Blocked EXE: imports kernel32!MissingKernelSym
        let blocked_exe = build_synthetic_pe(
            false,
            &[],
            &[("kernel32.dll", &["MissingKernelSym"])],
            &[],
            1,
        );
        std::fs::write(bin_dir.join("blocked.exe"), &blocked_exe).unwrap();

        // MicrosoftGame.config pointing to bin\ready.exe
        std::fs::write(
            src_dir.join("MicrosoftGame.config"),
            r#"<?xml version="1.0" encoding="utf-8"?><Game><ExecutableList><Executable Name="bin\ready.exe"/></ExecutableList></Game>"#,
        )
        .unwrap();

        let szvd_path = tmp.join("title.szvd");
        SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

        // 1. Audit report includes executables, sibling DLLs, delay-load, and deduplicated missing symbols.
        let audit_report = run_audit_imports(&szvd_path).unwrap();
        assert!(audit_report.contains("SZVD Import Audit:"));
        assert!(audit_report.contains("2 executable(s), 1 bundled sibling DLL(s)"));
        assert!(audit_report.contains("bin/sib.dll"));
        assert!(audit_report.contains("[delay-load]"));
        assert!(audit_report.contains("Deduplicated Missing Symbols:"));
        assert!(audit_report.contains("missing_dep!SibMissing (x1)"));
        assert!(audit_report.contains("kernel32!MissingKernelSym (x1)"));

        // 2. Dry-run boot auto-detects bin/ready.exe via MicrosoftGame.config, but sib.dll has missing eager import -> BLOCKED.
        let plan_auto = run_dry_run_boot(&szvd_path, None).unwrap();
        assert!(plan_auto.contains("Entry Executable: bin/ready.exe (ready.exe)"));
        assert!(plan_auto.contains("DllMain Init Order: sib"));
        assert!(plan_auto.contains("pdata=2"));
        assert!(plan_auto.contains("BLOCKED (1 missing eager import(s))"));
        assert!(plan_auto.contains("delay-load: fully resolved"));

        // 3. Dry-run boot with --entry override to a standalone ready executable.
        let ready_only_dir = tmp.join("ready_only");
        std::fs::create_dir_all(&ready_only_dir).unwrap();
        let sib_clean = build_synthetic_pe(
            true,
            &["SibInit"],
            &[("kernel32.dll", &["GetCurrentThreadId"])],
            &[],
            1,
        );
        std::fs::write(ready_only_dir.join("sib.dll"), &sib_clean).unwrap();
        std::fs::write(ready_only_dir.join("app.exe"), &ready_exe).unwrap();
        std::fs::write(ready_only_dir.join("other.exe"), &blocked_exe).unwrap();
        let ready_szvd = tmp.join("ready.szvd");
        SzvdWriter::pack_dir(&ready_only_dir, &ready_szvd, SzvdOptions::default()).unwrap();

        let plan_override = run_dry_run_boot(&ready_szvd, Some("app.exe")).unwrap();
        assert!(plan_override.contains("Entry Executable: app.exe (app.exe)"));
        assert!(plan_override.contains("Status: READY (all eager imports resolved)"));
        assert!(plan_override.contains("DllMain Init Order: sib"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn pr73_fixes_cap_config_skip_comments_try_all_exes_and_scope_search_dirs() {
        let tmp = std::env::temp_dir().join(format!("nyxia-pr73-fix-test-{}", std::process::id()));
        let src_dir = tmp.join("src");
        let bin_dir = src_dir.join("bin");
        let nested_dir = src_dir.join("nested").join("shadow");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::create_dir_all(&nested_dir).unwrap();

        let exe_bytes = build_synthetic_pe(false, &[], &[], &[], 1);
        std::fs::write(bin_dir.join("second.exe"), &exe_bytes).unwrap();
        std::fs::write(src_dir.join("root_app.exe"), &exe_bytes).unwrap();

        // 1. XML comments are skipped and missing first <Executable> falls back to second <Executable>.
        let config_xml = r#"<?xml version="1.0" encoding="utf-8"?>
<Game>
  <!-- <Executable Name="bin\commented_out.exe"/> -->
  <ExecutableList>
    <Executable Name="bin\missing_first.exe"/>
    <Executable Name="bin\second.exe"/>
  </ExecutableList>
</Game>"#;
        std::fs::write(src_dir.join("MicrosoftGame.config"), config_xml).unwrap();

        let szvd_path = tmp.join("pr73.szvd");
        SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();
        let vfs = SzvdReader::open(&szvd_path).unwrap();
        let all_files = collect_vfs_files_sorted(&vfs).unwrap();
        let resolved = resolve_entry_executable(&vfs, &all_files, None).unwrap();
        assert_eq!(resolved, "bin/second.exe");

        // 2. collect_search_dirs only includes entry_dir (empty for root, "bin" for bin/second.exe).
        assert!(collect_search_dirs("root_app.exe").is_empty());
        assert_eq!(
            collect_search_dirs("bin/second.exe"),
            vec!["bin".to_string()]
        );

        // 3. Oversized MicrosoftGame.config (> 512 KiB) is rejected cleanly without OOM.
        let big_dir = tmp.join("big");
        std::fs::create_dir_all(&big_dir).unwrap();
        std::fs::write(
            big_dir.join("MicrosoftGame.config"),
            vec![b' '; MAX_CONFIG_BYTES + 1],
        )
        .unwrap();
        std::fs::write(big_dir.join("fallback.exe"), &exe_bytes).unwrap();
        let big_szvd = tmp.join("big.szvd");
        SzvdWriter::pack_dir(&big_dir, &big_szvd, SzvdOptions::default()).unwrap();
        let big_vfs = SzvdReader::open(&big_szvd).unwrap();
        assert!(read_vfs_text(&big_vfs, "MicrosoftGame.config").is_err());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn boot_probe_map_init_and_entry_stages_work_on_synthetic_szvd() {
        let tmp =
            std::env::temp_dir().join(format!("nyxia-boot-probe-test-{}", std::process::id()));
        let src_dir = tmp.join("src");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&src_dir).unwrap();

        // Build sib.dll:
        // - DllMain at RVA 0x1000 (file 0x200): `mov eax, 1; ret` (returns TRUE)
        // - Export 1 (`SibGetCode`) at RVA 0x1010 (file 0x210): `mov eax, 42; ret`
        let mut sib_dll = build_synthetic_pe(
            true,
            &["SibStub", "SibGetCode"],
            &[("kernel32.dll", &["GetCurrentThreadId"])],
            &[],
            1,
        );
        sib_dll[0x200..0x206].copy_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);
        sib_dll[0x210..0x216].copy_from_slice(&[0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3]);
        std::fs::write(src_dir.join("sib.dll"), &sib_dll).unwrap();

        // Build app.exe importing `sib.dll!SibGetCode`, with entry at RVA 0x1000 (file 0x200)
        // executing `jmp qword ptr [rip + disp32]` -> IAT slot for `SibGetCode`.
        let mut app_exe = build_synthetic_pe(false, &[], &[("sib.dll", &["SibGetCode"])], &[], 2);
        let imp_dd_off = 0x98 + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
        let desc_rva = u32::from_le_bytes(app_exe[imp_dd_off..imp_dd_off + 4].try_into().unwrap());
        let desc_off = 0x400 + (desc_rva - 0x2000) as usize;
        let iat_rva = u32::from_le_bytes(app_exe[desc_off + 16..desc_off + 20].try_into().unwrap());
        let disp32 = (iat_rva as i32) - 0x1006;
        app_exe[0x200..0x202].copy_from_slice(&[0xFF, 0x25]);
        app_exe[0x202..0x206].copy_from_slice(&disp32.to_le_bytes());
        std::fs::write(src_dir.join("app.exe"), &app_exe).unwrap();

        let szvd_path = tmp.join("probe.szvd");
        SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

        // Stage Map: maps modules, registers .pdata, passes RtlPcToFileHeader self-check.
        let map_report =
            run_boot_probe(&szvd_path, None, BootStage::Map, 5000, None, false, false).unwrap();
        assert!(
            map_report.contains("Boot Probe (Stage: map):"),
            "{map_report}"
        );
        assert!(
            map_report.contains("Entry Executable: app.exe"),
            "{map_report}"
        );
        assert!(
            map_report.contains("RtlPcToFileHeader=PASS"),
            "{map_report}"
        );
        assert!(map_report.contains("pdata=2"), "{map_report}");
        assert!(
            map_report.contains("Total Mapped Footprint:"),
            "{map_report}"
        );

        // Stage Init: executes real Win64 DllMain(DLL_PROCESS_ATTACH) & clean detach.
        #[cfg(target_arch = "x86_64")]
        {
            let init_report =
                run_boot_probe(&szvd_path, None, BootStage::Init, 5000, None, false, false)
                    .unwrap();
            assert!(
                init_report.contains("Boot Probe (Stage: init):"),
                "{init_report}"
            );
            assert!(init_report.contains("attached=true"), "{init_report}");
            assert!(
                init_report.contains("Status: INIT_OK (clean detach)"),
                "{init_report}"
            );

            // Stage Entry: invokes app.exe entry -> sib.dll!SibGetCode -> exit code 42.
            let entry_report =
                run_boot_probe(&szvd_path, None, BootStage::Entry, 5000, None, false, false)
                    .unwrap();
            assert!(
                entry_report.contains("Boot Probe (Stage: entry):"),
                "{entry_report}"
            );
            assert!(
                entry_report.contains("Entry Exit Code: 42"),
                "{entry_report}"
            );
            assert!(entry_report.contains("Status: EXITED"), "{entry_report}");

            // Stage Entry with ExitProcess landing pad: `mov ecx, 77; jmp qword ptr [rip + disp32]` -> ExitProcess(77).
            let mut exit_exe =
                build_synthetic_pe(false, &[], &[("kernel32.dll", &["ExitProcess"])], &[], 1);
            let imp_dd_off = 0x98 + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
            let desc_rva =
                u32::from_le_bytes(exit_exe[imp_dd_off..imp_dd_off + 4].try_into().unwrap());
            let desc_off = 0x400 + (desc_rva - 0x2000) as usize;
            let iat_rva =
                u32::from_le_bytes(exit_exe[desc_off + 16..desc_off + 20].try_into().unwrap());
            // mov ecx, 77 (5 bytes: B9 4D 00 00 00) + jmp [rip + disp32] (6 bytes: FF 25 disp32)
            let disp32 = (iat_rva as i32) - 0x100B;
            exit_exe[0x200..0x207].copy_from_slice(&[0xB9, 0x4D, 0x00, 0x00, 0x00, 0xFF, 0x25]);
            exit_exe[0x207..0x20B].copy_from_slice(&disp32.to_le_bytes());

            let exit_dir = tmp.join("exit_proc");
            std::fs::create_dir_all(&exit_dir).unwrap();
            std::fs::write(exit_dir.join("exit_app.exe"), &exit_exe).unwrap();
            let exit_szvd = tmp.join("exit_proc.szvd");
            SzvdWriter::pack_dir(&exit_dir, &exit_szvd, SzvdOptions::default()).unwrap();

            let exit_report =
                run_boot_probe(&exit_szvd, None, BootStage::Entry, 5000, None, false, false)
                    .unwrap();
            assert!(exit_report.contains("Entry Exit Code: 77"), "{exit_report}");
            assert!(exit_report.contains("Status: EXITED"), "{exit_report}");
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn boot_probe_entry_get_module_handle_null_returns_pe_lfanew() {
        let tmp =
            std::env::temp_dir().join(format!("nyxia-boot-probe-gmh-test-{}", std::process::id()));
        let src_dir = tmp.join("src");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&src_dir).unwrap();

        let mut exe = build_synthetic_pe(
            false,
            &[],
            &[("KERNEL32.dll", &["GetModuleHandleW"])],
            &[],
            1,
        );
        let imp_dd_off = 0x98 + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
        let desc_rva = u32::from_le_bytes(exe[imp_dd_off..imp_dd_off + 4].try_into().unwrap());
        let desc_off = 0x400 + (desc_rva - 0x2000) as usize;
        let iat_rva = u32::from_le_bytes(exe[desc_off + 16..desc_off + 20].try_into().unwrap());

        // Entry at RVA 0x1000 (file 0x200):
        //   48 83 EC 28        sub rsp, 0x28
        //   31 C9              xor ecx, ecx
        //   FF 15 <disp32>     call qword ptr [rip + disp32]  ; GetModuleHandleW(NULL)
        //   8B 40 3C           mov eax, dword ptr [rax + 0x3C] ; IMAGE_DOS_HEADER.e_lfanew (0x80)
        //   48 83 C4 28        add rsp, 0x28
        //   C3                 ret
        let disp32 = (iat_rva as i32) - 0x100C;
        exe[0x200..0x208].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28, 0x31, 0xC9, 0xFF, 0x15]);
        exe[0x208..0x20C].copy_from_slice(&disp32.to_le_bytes());
        exe[0x20C..0x214].copy_from_slice(&[0x8B, 0x40, 0x3C, 0x48, 0x83, 0xC4, 0x28, 0xC3]);

        std::fs::write(src_dir.join("gmh_app.exe"), &exe).unwrap();
        let szvd_path = tmp.join("gmh_probe.szvd");
        SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

        let report =
            run_boot_probe(&szvd_path, None, BootStage::Entry, 5000, None, false, false).unwrap();
        assert!(
            report.contains("Entry Exit Code: 128"),
            "expected e_lfanew=0x80 (128), got:\n{report}"
        );
        assert!(report.contains("Status: EXITED"), "{report}");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn boot_probe_entry_trace_hle_captures_recent_calls() {
        let _trace_lock = TRACE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-boot-probe-trace-hle-test-{}",
            std::process::id()
        ));
        let src_dir = tmp.join("src");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&src_dir).unwrap();

        let mut exe = build_synthetic_pe(
            false,
            &[],
            &[("KERNEL32.dll", &["GetModuleHandleW"])],
            &[],
            1,
        );
        let imp_dd_off = 0x98 + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
        let desc_rva = u32::from_le_bytes(exe[imp_dd_off..imp_dd_off + 4].try_into().unwrap());
        let desc_off = 0x400 + (desc_rva - 0x2000) as usize;
        let iat_rva = u32::from_le_bytes(exe[desc_off + 16..desc_off + 20].try_into().unwrap());

        let disp32 = (iat_rva as i32) - 0x100C;
        exe[0x200..0x208].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28, 0x31, 0xC9, 0xFF, 0x15]);
        exe[0x208..0x20C].copy_from_slice(&disp32.to_le_bytes());
        exe[0x20C..0x214].copy_from_slice(&[0x8B, 0x40, 0x3C, 0x48, 0x83, 0xC4, 0x28, 0xC3]);

        std::fs::write(src_dir.join("gmh_trace_app.exe"), &exe).unwrap();
        let szvd_path = tmp.join("gmh_trace_probe.szvd");
        SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

        let report =
            run_boot_probe(&szvd_path, None, BootStage::Entry, 5000, None, false, true).unwrap();
        assert!(
            report.contains("Entry Exit Code: 128"),
            "expected e_lfanew=0x80 (128), got:\n{report}"
        );
        assert!(report.contains("Status: EXITED"), "{report}");
        assert!(report.contains("Recent HLE Calls:"), "{report}");
        assert!(report.contains("GetModuleHandleW"), "{report}");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    fn map_probe_cli_options<'a>(
        archive: &'a Path,
        verbosity: BootVerbosity,
        trace_hle: bool,
        summary_json: Option<&'a Path>,
        d3d12_trace_enabled: bool,
    ) -> BootProbeCliOptions<'a> {
        BootProbeCliOptions {
            path: archive,
            entry: None,
            stage: BootStage::Map,
            timeout_ms: 5000,
            device: None,
            validation: false,
            trace_hle,
            verbosity,
            summary_json,
            d3d12_trace_enabled,
            dump_first_frame: None,
            dump_first_nonblack_frame: None,
            dump_last_frame: None,
            dump_frame_at: &[],
            pipeline_cache: None,
            shader_cache: None,
        }
    }

    #[test]
    fn boot_probe_cli_map_summary_and_verbosity() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-boot-probe-cli-map-test-{}",
            std::process::id()
        ));
        let src_dir = tmp.join("src");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&src_dir).unwrap();

        let mut pe = build_synthetic_pe(false, &[], &[], &[], 2);
        // Use a unique 64 KiB-aligned high ImageBase so concurrent synthetic-entry tests
        // mapping images at the default 0x0000_0001_4000_0000 base cannot force relocation and
        // make the two map reports differ only in mapped base addresses.
        pe[0x98 + 24..0x98 + 32].copy_from_slice(&0x0000_0003_0000_0000u64.to_le_bytes());
        std::fs::write(src_dir.join("app.exe"), &pe).unwrap();
        let szvd_path = tmp.join("map_cli.szvd");
        SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

        // 1. Normal + summary path: stdout equals the legacy run_boot_probe report byte-for-byte.
        let normal_json_path = tmp.join("out").join("normal.json");
        let normal_opts = map_probe_cli_options(
            &szvd_path,
            BootVerbosity::Normal,
            false,
            Some(&normal_json_path),
            false,
        );
        let mut normal_out = Vec::<u8>::new();
        run_boot_probe_cli(&normal_opts, &mut normal_out).unwrap();
        let normal_text = String::from_utf8(normal_out).unwrap();
        let legacy =
            run_boot_probe(&szvd_path, None, BootStage::Map, 5000, None, false, false).unwrap();
        assert_eq!(normal_text, legacy);
        assert!(normal_text.contains("Boot Probe (Stage: map):"));

        let raw_json = std::fs::read_to_string(&normal_json_path).unwrap();
        assert!(raw_json.ends_with('\n'));
        let value: serde_json::Value = serde_json::from_str(&raw_json).unwrap();
        assert_eq!(value["schema_version"], 1);
        assert_eq!(value["stage"], "map");
        assert_eq!(value["status"], "MAP_OK");
        assert!(value["exit_code"].is_null());
        assert_eq!(value["timeout_ms"], 5000);
        assert!(value["elapsed_ms"].is_u64());
        assert_eq!(value["entry"], "app.exe");
        assert_eq!(value["gpu_runtime"], "skipped_map_stage");
        assert_eq!(value["faults"]["host_fault_logs"], 0);
        assert_eq!(value["faults"]["guest_faults"], 0);
        assert_eq!(value["faults"]["guest_breakpoints"], 0);
        assert_eq!(value["hle"]["trace_requested"], false);
        assert!(value["hle"]["recent_calls_retained"].is_u64());
        assert!(value["hle"]["recent_calls_retained"].as_u64().unwrap() <= 256);
        assert_eq!(value["d3d12"]["trace_enabled"], false);
        assert_eq!(value["frames_presented"], 0);
        assert_eq!(value["first_frame_dumped"], false);
        assert!(value["first_frame_dimensions"].is_null());
        assert_eq!(value["gpu_milestones"]["successful_compute_psos"], 0);
        assert_eq!(value["gpu_milestones"]["successful_graphics_psos"], 0);
        assert_eq!(value["gpu_milestones"]["compute_dispatches"], 0);
        assert_eq!(value["gpu_milestones"]["draw_calls"], 0);
        assert_eq!(value["gpu_milestones"]["command_list_submissions"], 0);
        assert_eq!(value["gpu_milestones"]["completed_gpu_submissions"], 0);
        assert_eq!(value["gpu_milestones"]["presented_frames"], 0);
        assert_eq!(value["gpu_milestones"]["draw_calls_attempted"], 0);
        assert_eq!(value["gpu_milestones"]["draw_calls_rejected"], 0);
        assert_eq!(value["gpu_milestones"]["compute_dispatches_attempted"], 0);
        assert_eq!(value["gpu_milestones"]["compute_dispatches_rejected"], 0);
        assert_eq!(value["gpu_milestones"]["execute_indirect_calls"], 0);
        assert_eq!(value["gpu_milestones"]["render_target_clears"], 0);
        assert_eq!(value["gpu_milestones"]["cmdlist_close_errors"], 0);
        assert_eq!(value["gpu_milestones"]["cmdlist_reset_errors"], 0);
        let tmp_str = tmp.to_string_lossy();
        assert!(!raw_json.contains(tmp_str.as_ref()));
        assert!(!raw_json.contains("map_cli.szvd"));
        assert!(!raw_json.contains(".szvd"));

        // 2. Quiet: exactly one [nyxia-boot] line with no report body.
        let quiet_opts =
            map_probe_cli_options(&szvd_path, BootVerbosity::Quiet, false, None, false);
        let mut quiet_out = Vec::<u8>::new();
        run_boot_probe_cli(&quiet_opts, &mut quiet_out).unwrap();
        let quiet_text = String::from_utf8(quiet_out).unwrap();
        let quiet_prefix = "[nyxia-boot] stage=map status=MAP_OK timeout_ms=5000 elapsed_ms=";
        assert!(quiet_text.starts_with(quiet_prefix), "{quiet_text}");
        assert!(quiet_text.ends_with('\n'), "{quiet_text}");
        assert_eq!(quiet_text.lines().count(), 1);
        assert!(!quiet_text.contains("Boot Probe"), "{quiet_text}");
        let elapsed_token = quiet_text
            .trim_end_matches('\n')
            .rsplit(' ')
            .next()
            .unwrap();
        let elapsed_value = elapsed_token.strip_prefix("elapsed_ms=").unwrap();
        assert!(elapsed_value.parse::<u64>().is_ok(), "{quiet_text}");

        // 3. Verbose: full report verbatim plus one appended diagnostic footer line.
        let verbose_opts =
            map_probe_cli_options(&szvd_path, BootVerbosity::Verbose, false, None, false);
        let mut verbose_out = Vec::<u8>::new();
        run_boot_probe_cli(&verbose_opts, &mut verbose_out).unwrap();
        let verbose_text = String::from_utf8(verbose_out).unwrap();
        assert!(verbose_text.starts_with(&legacy), "{verbose_text}");
        assert!(verbose_text.ends_with('\n'), "{verbose_text}");
        assert_eq!(verbose_text.matches("[nyxia-boot] diagnostic").count(), 1);
        let diagnostic_line = verbose_text.lines().last().unwrap();
        assert!(
            diagnostic_line.starts_with(
                "[nyxia-boot] diagnostic stage=map status=MAP_OK timeout_ms=5000 elapsed_ms="
            ),
            "{diagnostic_line}"
        );
        assert!(
            diagnostic_line.contains(
                "gpu_runtime=skipped_map_stage host_fault_logs=0 guest_faults=0 guest_breakpoints=0 d3d12_trace_enabled=false hle_trace_requested=false hle_recent_calls_retained="
            ),
            "{diagnostic_line}"
        );
        assert!(
            diagnostic_line.contains("frames_presented=0 first_frame_dumped=false"),
            "{diagnostic_line}"
        );
        assert!(
            !verbose_text.contains("Recent HLE Calls:"),
            "{verbose_text}"
        );

        // 4. Pure bools flow into JSON without mutating process env.
        let flags_json_path = tmp.join("flags.json");
        let flags_opts = map_probe_cli_options(
            &szvd_path,
            BootVerbosity::Normal,
            true,
            Some(&flags_json_path),
            true,
        );
        let mut flags_out = Vec::<u8>::new();
        run_boot_probe_cli(&flags_opts, &mut flags_out).unwrap();
        let flags_raw = std::fs::read_to_string(&flags_json_path).unwrap();
        let flags_value: serde_json::Value = serde_json::from_str(&flags_raw).unwrap();
        assert_eq!(flags_value["d3d12"]["trace_enabled"], true);
        assert_eq!(flags_value["hle"]["trace_requested"], true);
        let retained = flags_value["hle"]["recent_calls_retained"]
            .as_u64()
            .unwrap();
        assert!(retained <= 256, "retained out of range: {retained}");

        // 5. Bad summary path (parent is a regular file): error, no stdout, no target file.
        let blocker = tmp.join("blocker");
        std::fs::write(&blocker, b"not a directory").unwrap();
        let bad_summary_path = blocker.join("out.json");
        let bad_opts = map_probe_cli_options(
            &szvd_path,
            BootVerbosity::Normal,
            false,
            Some(&bad_summary_path),
            false,
        );
        let mut bad_out = Vec::<u8>::new();
        let err = run_boot_probe_cli(&bad_opts, &mut bad_out).unwrap_err();
        assert!(bad_out.is_empty());
        assert!(!bad_summary_path.exists());
        assert!(!err.to_string().is_empty());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[test]
    fn boot_probe_init_and_entry_require_x86_64_host() {
        let missing = Path::new("missing-arm-guest-refuse.szvd");
        for stage in [BootStage::Init, BootStage::Entry] {
            let err = run_boot_probe(missing, None, stage, 5000, None, false, false).unwrap_err();
            let text = format!("{err:#}");
            assert!(
                text.contains("requires an x86-64 host"),
                "stage {stage:?} refused with unexpected error: {text}"
            );
            assert!(
                !text.contains("open .szvd"),
                "architecture refusal must happen before archive open: {text}"
            );
        }
    }

    #[test]
    fn boot_probe_cli_error_path_quiet_emits_line_even_when_json_write_fails() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-boot-probe-cli-error-json-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let missing_archive = tmp.join("missing.szvd");
        let blocker = tmp.join("blocker");
        std::fs::write(&blocker, b"not a directory").unwrap();
        let bad_json_path = blocker.join("summary.json");
        let opts = BootProbeCliOptions {
            path: &missing_archive,
            entry: None,
            stage: BootStage::Map,
            timeout_ms: 5000,
            device: None,
            validation: false,
            trace_hle: false,
            verbosity: BootVerbosity::Quiet,
            summary_json: Some(&bad_json_path),
            d3d12_trace_enabled: false,
            dump_first_frame: None,
            dump_first_nonblack_frame: None,
            dump_last_frame: None,
            dump_frame_at: &[],
            pipeline_cache: None,
            shader_cache: None,
        };
        let mut out = Vec::<u8>::new();
        let err = run_boot_probe_cli(&opts, &mut out).unwrap_err();
        let stdout = String::from_utf8(out).unwrap();
        assert!(
            stdout.starts_with("[nyxia-boot] stage=map status=ERROR timeout_ms=5000 elapsed_ms="),
            "{stdout}"
        );
        assert!(stdout.ends_with('\n'), "{stdout}");
        assert_eq!(stdout.lines().count(), 1, "{stdout}");
        let elapsed = stdout
            .trim_end_matches('\n')
            .rsplit(' ')
            .next()
            .unwrap()
            .strip_prefix("elapsed_ms=")
            .unwrap();
        assert!(elapsed.parse::<u64>().is_ok(), "{stdout}");
        assert!(!bad_json_path.exists());
        let debug = format!("{err:?}");
        assert!(debug.contains("open .szvd"), "probe cause lost: {debug}");
        assert!(
            debug.contains("also failed to write --probe-summary-json"),
            "json write failure context missing: {debug}"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn boot_probe_cli_error_path_preserves_probe_cause_when_quiet_stdout_write_fails() {
        struct FailingWriter;
        impl std::io::Write for FailingWriter {
            fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("simulated stdout write failure"))
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let tmp = std::env::temp_dir().join(format!(
            "nyxia-boot-probe-cli-error-stdout-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let missing_archive = tmp.join("missing.szvd");
        let opts = BootProbeCliOptions {
            path: &missing_archive,
            entry: None,
            stage: BootStage::Map,
            timeout_ms: 5000,
            device: None,
            validation: false,
            trace_hle: false,
            verbosity: BootVerbosity::Quiet,
            summary_json: None,
            d3d12_trace_enabled: false,
            dump_first_frame: None,
            dump_first_nonblack_frame: None,
            dump_last_frame: None,
            dump_frame_at: &[],
            pipeline_cache: None,
            shader_cache: None,
        };
        let mut writer = FailingWriter;
        let err = run_boot_probe_cli(&opts, &mut writer).unwrap_err();
        let debug = format!("{err:?}");
        assert!(debug.contains("open .szvd"), "probe cause lost: {debug}");
        assert!(
            debug.contains("quiet --boot-probe summary line"),
            "stdout write failure context missing: {debug}"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn boot_probe_cli_entry_exited_summary_json() {
        let _trace_lock = TRACE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-boot-probe-cli-entry-test-{}",
            std::process::id()
        ));
        let src_dir = tmp.join("src");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&src_dir).unwrap();

        // Synthetic app.exe imports kernel32!GetModuleHandleW, calls it, then returns exit code 42.
        // Entry at RVA 0x1000 (file 0x200):
        //   48 83 EC 28        sub rsp, 0x28
        //   31 C9              xor ecx, ecx
        //   FF 15 <disp32>     call qword ptr [rip + disp32] ; GetModuleHandleW(NULL)
        //   48 83 C4 28        add rsp, 0x28
        //   B8 2A 00 00 00     mov eax, 42
        //   C3                 ret
        let mut exe = build_synthetic_pe(
            false,
            &[],
            &[("KERNEL32.dll", &["GetModuleHandleW"])],
            &[],
            1,
        );
        let imp_dd_off = 0x98 + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
        let desc_rva = u32::from_le_bytes(exe[imp_dd_off..imp_dd_off + 4].try_into().unwrap());
        let desc_off = 0x400 + (desc_rva - 0x2000) as usize;
        let iat_rva = u32::from_le_bytes(exe[desc_off + 16..desc_off + 20].try_into().unwrap());
        let disp32 = (iat_rva as i32) - 0x100C;
        exe[0x200..0x208].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28, 0x31, 0xC9, 0xFF, 0x15]);
        exe[0x208..0x20C].copy_from_slice(&disp32.to_le_bytes());
        exe[0x20C..0x215].copy_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xB8, 0x2A, 0x00, 0x00, 0x00]);
        exe[0x215] = 0xC3;

        std::fs::write(src_dir.join("app.exe"), &exe).unwrap();
        let szvd_path = tmp.join("entry_cli.szvd");
        SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

        let summary_path = tmp.join("entry_summary.json");
        let opts = BootProbeCliOptions {
            path: &szvd_path,
            entry: None,
            stage: BootStage::Entry,
            timeout_ms: 5000,
            device: None,
            validation: false,
            trace_hle: true,
            verbosity: BootVerbosity::Quiet,
            summary_json: Some(&summary_path),
            d3d12_trace_enabled: false,
            dump_first_frame: None,
            dump_first_nonblack_frame: None,
            dump_last_frame: None,
            dump_frame_at: &[],
            pipeline_cache: None,
            shader_cache: None,
        };
        let mut out = Vec::<u8>::new();
        run_boot_probe_cli(&opts, &mut out).unwrap();
        let quiet_text = String::from_utf8(out).unwrap();
        assert!(
            quiet_text.starts_with(
                "[nyxia-boot] stage=entry status=EXITED exit_code=42 timeout_ms=5000 elapsed_ms="
            ),
            "{quiet_text}"
        );
        assert!(quiet_text.ends_with('\n'), "{quiet_text}");
        assert_eq!(quiet_text.lines().count(), 1);
        let elapsed_token = quiet_text
            .trim_end_matches('\n')
            .rsplit(' ')
            .next()
            .unwrap();
        assert!(
            elapsed_token
                .strip_prefix("elapsed_ms=")
                .unwrap()
                .parse::<u64>()
                .is_ok(),
            "{quiet_text}"
        );

        let raw_json = std::fs::read_to_string(&summary_path).unwrap();
        assert!(raw_json.ends_with('\n'));
        let value: serde_json::Value = serde_json::from_str(&raw_json).unwrap();
        assert_eq!(value["schema_version"], 1);
        assert_eq!(value["stage"], "entry");
        assert_eq!(value["status"], "EXITED");
        assert_eq!(value["exit_code"], 42);
        assert_eq!(value["timeout_ms"], 5000);
        assert_eq!(value["entry"], "app.exe");
        let gpu = value["gpu_runtime"].as_str().unwrap();
        assert!(gpu == "vulkan_1_3" || gpu == "cpu_only_hle", "{gpu}");
        assert_eq!(value["hle"]["trace_requested"], true);
        assert!(value["hle"]["recent_calls_retained"].as_u64().unwrap() >= 1);
        assert_eq!(value["faults"]["host_fault_logs"], 0);
        assert_eq!(value["faults"]["guest_faults"], 0);
        assert_eq!(value["faults"]["guest_breakpoints"], 0);
        assert_eq!(value["d3d12"]["trace_enabled"], false);
        assert_eq!(value["frames_presented"], 0);
        assert_eq!(value["first_frame_dumped"], false);
        assert!(value["first_frame_dimensions"].is_null());
        for key in [
            "successful_compute_psos",
            "successful_graphics_psos",
            "compute_dispatches",
            "draw_calls",
            "command_list_submissions",
            "completed_gpu_submissions",
            "presented_frames",
            "draw_calls_attempted",
            "draw_calls_rejected",
            "compute_dispatches_attempted",
            "compute_dispatches_rejected",
            "execute_indirect_calls",
            "render_target_clears",
            "cmdlist_close_errors",
            "cmdlist_reset_errors",
        ] {
            assert!(value["gpu_milestones"][key].is_u64(), "missing {key}");
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn boot_probe_summary_status_mapping_renders_all_terminal_states() {
        // Cross-platform status/stage/serde checks (no GPU).
        for (stage, stage_str) in [
            (BootStage::Map, "map"),
            (BootStage::Init, "init"),
            (BootStage::Entry, "entry"),
        ] {
            assert_eq!(stage.as_str(), stage_str);
            assert_eq!(serde_json::to_value(stage).unwrap(), stage_str);
        }

        let build = |stage, status, exit_code, gpu_runtime| BootProbeSummary {
            schema_version: BOOT_SUMMARY_SCHEMA_VERSION,
            stage,
            status,
            exit_code,
            timeout_ms: 5000,
            elapsed_ms: 17,
            entry: Some("app.exe".to_string()),
            gpu_runtime,
            faults: BootFaultSummary::default(),
            hle: BootHleSummary {
                trace_requested: false,
                recent_calls_retained: 0,
            },
            d3d12: BootD3d12Summary {
                trace_enabled: false,
            },
            frames_presented: 0,
            first_frame_dumped: false,
            first_frame_dimensions: None,
            first_nonblack_frame_dumped: false,
            first_nonblack_frame_dimensions: None,
            first_nonblack_frame_index: None,
            last_frame_dumped: false,
            last_frame_dimensions: None,
            last_frame_index: None,
            frame_at_dumps: Vec::new(),
            gpu_milestones: BootGpuMilestonesSummary::default(),
            host_resources: None,
            fssm_shader_compilation: FssmShaderCompilationSummary::default(),
            upload_flush: UploadFlushSummary::default(),
            pipeline_cache: None,
            shader_cache: None,
        };

        let init = build(
            BootStage::Init,
            BootProbeStatus::InitOk,
            None,
            GpuRuntimeKind::Vulkan13,
        );
        assert_eq!(
            render_boot_probe_stdout("report", &init, BootVerbosity::Quiet),
            "[nyxia-boot] stage=init status=INIT_OK timeout_ms=5000 elapsed_ms=17\n"
        );
        assert_eq!(serde_json::to_value(&init).unwrap()["status"], "INIT_OK");

        let exited = build(
            BootStage::Entry,
            BootProbeStatus::Exited,
            Some(7),
            GpuRuntimeKind::CpuOnlyHle,
        );
        assert_eq!(
            render_boot_probe_stdout("report", &exited, BootVerbosity::Quiet),
            "[nyxia-boot] stage=entry status=EXITED exit_code=7 timeout_ms=5000 elapsed_ms=17\n"
        );
        let exited_json = serde_json::to_value(&exited).unwrap();
        assert_eq!(exited_json["status"], "EXITED");
        assert_eq!(exited_json["exit_code"], 7);

        let timeout = build(
            BootStage::Entry,
            BootProbeStatus::Timeout,
            None,
            GpuRuntimeKind::CpuOnlyHle,
        );
        assert!(serde_json::to_value(&timeout).unwrap()["exit_code"].is_null());
        assert_eq!(
            render_boot_probe_stdout("report", &timeout, BootVerbosity::Verbose),
            "report\n[nyxia-boot] diagnostic stage=entry status=TIMEOUT timeout_ms=5000 elapsed_ms=17 gpu_runtime=cpu_only_hle host_fault_logs=0 guest_faults=0 guest_breakpoints=0 d3d12_trace_enabled=false hle_trace_requested=false hle_recent_calls_retained=0 frames_presented=0 first_frame_dumped=false\n"
        );

        let error = BootProbeSummary::error(BootStage::Entry, 5000, 17, false, true);
        let error_json = serde_json::to_value(&error).unwrap();
        assert_eq!(error_json["status"], "ERROR");
        assert_eq!(error_json["gpu_runtime"], "unknown");
        assert!(error_json["exit_code"].is_null());
        assert!(error_json["entry"].is_null());
        assert_eq!(error_json["d3d12"]["trace_enabled"], true);
        assert_eq!(
            render_boot_probe_stdout("report", &error, BootVerbosity::Quiet),
            "[nyxia-boot] stage=entry status=ERROR timeout_ms=5000 elapsed_ms=17\n"
        );
    }

    fn build_synthetic_tls_pe(size_of_zero_fill: u32) -> Vec<u8> {
        // Build a synthetic PE32+ .exe with:
        // - .text @ RVA 0x1000 (file 0x200..0x400)
        // - .rdata @ RVA 0x2000 (file 0x400..0x600) holding .reloc
        // - .tls @ RVA 0x3000 (file 0x600..0x800) holding AddressOfIndex, template, callbacks, IMAGE_TLS_DIRECTORY64
        let image_base: u64 = 0x0000_0001_4000_0000;
        let mut pe = vec![0u8; 0x800];
        pe[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes()); // MZ
        pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        pe[0x80..0x84].copy_from_slice(b"PE\0\0");

        let coff = 0x84;
        pe[coff..coff + 2].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
        pe[coff + 2..coff + 4].copy_from_slice(&3u16.to_le_bytes()); // 3 sections
        pe[coff + 16..coff + 18].copy_from_slice(&240u16.to_le_bytes());
        pe[coff + 18..coff + 20].copy_from_slice(&0x0022u16.to_le_bytes());

        let opt = 0x98;
        pe[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
        pe[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // AddressOfEntryPoint
        pe[opt + 24..opt + 32].copy_from_slice(&image_base.to_le_bytes());
        pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
        pe[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes()); // FileAlignment
        pe[opt + 56..opt + 60].copy_from_slice(&0x4000u32.to_le_bytes()); // SizeOfImage
        pe[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes()); // SizeOfHeaders
        pe[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // Subsystem
        pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes

        let dd_base = opt + 112;
        let set_dd = |buf: &mut [u8], idx: usize, rva: u32, size: u32| {
            let off = dd_base + idx * 8;
            buf[off..off + 4].copy_from_slice(&rva.to_le_bytes());
            buf[off + 4..off + 8].copy_from_slice(&size.to_le_bytes());
        };

        // Section 0: .text
        let sec0 = opt + 240;
        pe[sec0..sec0 + 5].copy_from_slice(b".text");
        pe[sec0 + 8..sec0 + 12].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sec0 + 12..sec0 + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[sec0 + 16..sec0 + 20].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sec0 + 20..sec0 + 24].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sec0 + 36..sec0 + 40].copy_from_slice(
            &(0x0000_0020u32 | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ).to_le_bytes(),
        );

        // Section 1: .rdata
        let sec1 = sec0 + 40;
        pe[sec1..sec1 + 6].copy_from_slice(b".rdata");
        pe[sec1 + 8..sec1 + 12].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sec1 + 12..sec1 + 16].copy_from_slice(&0x2000u32.to_le_bytes());
        pe[sec1 + 16..sec1 + 20].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sec1 + 20..sec1 + 24].copy_from_slice(&0x400u32.to_le_bytes());
        pe[sec1 + 36..sec1 + 40].copy_from_slice(&IMAGE_SCN_MEM_READ.to_le_bytes());

        // Section 2: .tls
        let sec2 = sec1 + 40;
        pe[sec2..sec2 + 4].copy_from_slice(b".tls");
        pe[sec2 + 8..sec2 + 12].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sec2 + 12..sec2 + 16].copy_from_slice(&0x3000u32.to_le_bytes());
        pe[sec2 + 16..sec2 + 20].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sec2 + 20..sec2 + 24].copy_from_slice(&0x600u32.to_le_bytes());
        pe[sec2 + 36..sec2 + 40]
            .copy_from_slice(&(IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE).to_le_bytes());

        // .tls layout (RVA 0x3000, file offset 0x600):
        // +0x00 (RVA 0x3000): AddressOfIndex target (u32)
        // +0x08 (RVA 0x3008): 4-byte raw TLS template (zeros)
        // +0x10 (RVA 0x3010): Callbacks array [image_base + 0x1020, 0]
        // +0x20 (RVA 0x3020): IMAGE_TLS_DIRECTORY64 (40 bytes)
        let tls_index_rva: i32 = 0x3000;
        pe[0x610..0x618].copy_from_slice(&(image_base + 0x1020).to_le_bytes());
        pe[0x620..0x628].copy_from_slice(&(image_base + 0x3008).to_le_bytes()); // StartAddressOfRawData
        pe[0x628..0x630].copy_from_slice(&(image_base + 0x300C).to_le_bytes()); // EndAddressOfRawData
        pe[0x630..0x638].copy_from_slice(&(image_base + 0x3000).to_le_bytes()); // AddressOfIndex
        pe[0x638..0x640].copy_from_slice(&(image_base + 0x3010).to_le_bytes()); // AddressOfCallBacks
        pe[0x640..0x644].copy_from_slice(&size_of_zero_fill.to_le_bytes()); // SizeOfZeroFill
        set_dd(&mut pe, IMAGE_DIRECTORY_ENTRY_TLS, 0x3020, 40);

        // .reloc in .rdata (RVA 0x2000, file offset 0x400): DIR64 relocs for page 0x3000
        pe[0x400..0x404].copy_from_slice(&0x3000u32.to_le_bytes()); // VirtualAddress
        pe[0x404..0x408].copy_from_slice(&20u32.to_le_bytes()); // SizeOfBlock (8 + 6*2)
        let reloc_entries: [u16; 6] = [
            0xA010, // callbacks[0]
            0xA020, // StartAddressOfRawData
            0xA028, // EndAddressOfRawData
            0xA030, // AddressOfIndex
            0xA038, // AddressOfCallBacks
            0x0000, // padding
        ];
        for (i, entry) in reloc_entries.iter().enumerate() {
            pe[0x408 + i * 2..0x40A + i * 2].copy_from_slice(&entry.to_le_bytes());
        }
        set_dd(&mut pe, IMAGE_DIRECTORY_ENTRY_BASERELOC, 0x2000, 20);

        // Entry point @ RVA 0x1000 (file 0x200):
        //   8B 05 <disp32>              mov eax, dword ptr [rip + disp32]  ; *AddressOfIndex
        //   65 48 8B 0C 25 58 00 00 00  mov rcx, qword ptr gs:[0x58]
        //   48 8B 0C C1                 mov rcx, qword ptr [rcx + rax*8]
        //   8B 01                       mov eax, dword ptr [rcx]
        //   C3                          ret
        let entry_disp = tls_index_rva - 0x1006;
        pe[0x200..0x202].copy_from_slice(&[0x8B, 0x05]);
        pe[0x202..0x206].copy_from_slice(&entry_disp.to_le_bytes());
        pe[0x206..0x216].copy_from_slice(&[
            0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rcx, gs:[0x58]
            0x48, 0x8B, 0x0C, 0xC1, // mov rcx, [rcx + rax*8]
            0x8B, 0x01, // mov eax, [rcx]
            0xC3, // ret
        ]);

        // TLS callback @ RVA 0x1020 (file 0x220):
        //   83 FA 01                    cmp edx, 1                         ; DLL_PROCESS_ATTACH
        //   75 19                       jne +0x19
        //   8B 05 <disp32>              mov eax, dword ptr [rip + disp32]  ; *AddressOfIndex
        //   65 48 8B 0C 25 58 00 00 00  mov rcx, qword ptr gs:[0x58]
        //   48 8B 0C C1                 mov rcx, qword ptr [rcx + rax*8]
        //   C7 01 BE BA FE CA           mov dword ptr [rcx], 0xCAFEBABE
        //   C3                          ret
        let cb_disp = tls_index_rva - 0x102B;
        pe[0x220..0x227].copy_from_slice(&[0x83, 0xFA, 0x01, 0x75, 0x19, 0x8B, 0x05]);
        pe[0x227..0x22B].copy_from_slice(&cb_disp.to_le_bytes());
        pe[0x22B..0x23F].copy_from_slice(&[
            0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rcx, gs:[0x58]
            0x48, 0x8B, 0x0C, 0xC1, // mov rcx, [rcx + rax*8]
            0xC7, 0x01, 0xBE, 0xBA, 0xFE, 0xCA, // mov dword ptr [rcx], 0xCAFEBABE
            0xC3, // ret
        ]);

        pe
    }

    #[test]
    fn boot_probe_map_reports_static_tls_metadata() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-boot-probe-map-tls-test-{}",
            std::process::id()
        ));
        let src_dir = tmp.join("src");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&src_dir).unwrap();

        let pe = build_synthetic_tls_pe(16);
        std::fs::write(src_dir.join("tls_map_app.exe"), &pe).unwrap();
        let szvd_path = tmp.join("tls_map_probe.szvd");
        SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

        let report =
            run_boot_probe(&szvd_path, None, BootStage::Map, 5000, None, false, false).unwrap();
        assert!(
            report.contains("tls_raw=4B tls_zero=16B"),
            "expected static TLS metadata in Map report, got:\n{report}"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn boot_probe_entry_preserves_static_tls_callback_slot_on_same_thread() {
        let _trace_lock = TRACE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-boot-probe-static-tls-test-{}",
            std::process::id()
        ));
        let src_dir = tmp.join("src");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&src_dir).unwrap();

        let pe = build_synthetic_tls_pe(0);
        std::fs::write(src_dir.join("tls_app.exe"), &pe).unwrap();
        let szvd_path = tmp.join("tls_probe.szvd");
        SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

        let report =
            run_boot_probe(&szvd_path, None, BootStage::Entry, 5000, None, false, false).unwrap();
        let expected_exit = format!("Entry Exit Code: {}", 0xCAFE_BABEu32 as i32);
        assert!(
            report.contains(&expected_exit),
            "expected static TLS callback value ({expected_exit}), got:\n{report}"
        );
        assert!(report.contains("Status: EXITED"), "{report}");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn veh_is_fatal_host_fault_filters_expected_codes() {
        assert!(veh::is_fatal_host_fault(0xC000_0005)); // EXCEPTION_ACCESS_VIOLATION
        assert!(veh::is_fatal_host_fault(0xC000_001D)); // EXCEPTION_ILLEGAL_INSTRUCTION
        assert!(veh::is_fatal_host_fault(0xC000_0094)); // EXCEPTION_INT_DIVIDE_BY_ZERO
        assert!(veh::is_fatal_host_fault(0xC000_0096)); // EXCEPTION_PRIV_INSTRUCTION
        assert!(veh::is_fatal_host_fault(0xC000_00FD)); // EXCEPTION_STACK_OVERFLOW

        assert!(!veh::is_fatal_host_fault(0x8000_0003)); // EXCEPTION_BREAKPOINT
        assert!(!veh::is_fatal_host_fault(0xE06D_7363)); // MSVC C++ EH exception
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn veh_host_fault_log_slot_caps_at_four_and_resets() {
        let _trace_lock = TRACE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        veh::reset_host_fault_log_count();
        for i in 0..4 {
            assert!(
                veh::try_claim_host_fault_log_slot(),
                "slot {i} should succeed"
            );
        }
        assert!(
            !veh::try_claim_host_fault_log_slot(),
            "5th slot should be rejected"
        );
        assert!(
            !veh::try_claim_host_fault_log_slot(),
            "6th slot should remain rejected"
        );

        let _veh = DiagnosticVehGuard::install();
        for i in 0..4 {
            assert!(
                veh::try_claim_host_fault_log_slot(),
                "slot {i} should succeed after DiagnosticVehGuard::install() reset"
            );
        }
        assert!(
            !veh::try_claim_host_fault_log_slot(),
            "5th slot after reset should be rejected"
        );
    }

    #[test]
    fn boot_probe_d3d12_context_wiring_installs_allocator_and_query() {
        use gantry_host_api::mock::MockHost;
        use nyxia_vfs::LooseDirVfs;

        let tmp = std::env::temp_dir().join(format!(
            "nyxia-app-boot-wiring-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(&tmp).unwrap());
        let kernel =
            KernelContext::new(vfs, Arc::from(default_memory()), Arc::from(default_clock()));
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let ctx = build_boot_d3d12_context(
            host,
            Arc::new(FrameSink::new()),
            Some(Arc::new(|_| {})),
            &kernel,
        );
        assert!(ctx.virtual_allocation_query.is_some());
        assert!(ctx.event_signaler.is_some());
        let allocator = ctx
            .resource_allocator
            .as_ref()
            .expect("boot-probe D3D12 context must install the guest resource allocator");
        // No guest hooks in this synthetic context -> Adapter maps Absent to Skipped.
        assert_eq!(
            allocator.allocate(4096, 0x4000),
            nyxia_d3d12::GuestAllocationOutcome::Skipped
        );
        allocator.free(0x1234, 0x4000);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn compute_host_rva_checks_bounds() {
        assert_eq!(
            compute_host_rva(0x1400_0123, 0x1400_0000, 0x1_0000),
            Some(0x123)
        );
        assert_eq!(
            compute_host_rva(0x1400_0000, 0x1400_0000, 0x1_0000),
            Some(0)
        );
        assert_eq!(compute_host_rva(0x1401_0000, 0x1400_0000, 0x1_0000), None);
        assert_eq!(compute_host_rva(0x13FF_FFFF, 0x1400_0000, 0x1_0000), None);
        assert_eq!(compute_host_rva(0x1400_0100, 0, 0x1_0000), None);
        assert_eq!(compute_host_rva(0x1400_0100, 0x1400_0000, 0), None);
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn veh_snapshot_host_image_bounds_is_non_zero() {
        let (base, size) = veh::snapshot_host_image_bounds();
        assert_ne!(base, 0, "host image base must be non-zero");
        assert_ne!(size, 0, "host image size must be non-zero");
        let fn_addr = veh_snapshot_host_image_bounds_is_non_zero as *const () as usize;
        assert!(
            compute_host_rva(fn_addr, base, size).is_some(),
            "test function address 0x{fn_addr:X} should fall inside host image [0x{base:X}, 0x{:X})",
            base.saturating_add(size)
        );
    }

    #[test]
    fn veh_sibling_build_snapshot_filters_host_only_and_caps_frames() {
        let mod_a: (usize, usize) = (0x0001_0000_0000, 0x0002_0000);
        let mod_b: (usize, usize) = (0x0002_0000_0000, 0x0001_0000);
        let lookup = |addr: usize| -> Option<usize> {
            for (base, size) in [mod_a, mod_b] {
                if addr >= base && addr < base.saturating_add(size) {
                    return Some(base);
                }
            }
            None
        };

        // Host-only RIP and host-only stack must be skipped.
        let host_stack = [0x7FF8_0000_1111u64, 0x7FF8_0000_2222, 0x0];
        assert!(veh_sibling::build_snapshot(10, 0x7FF8_0000_9999, &host_stack, lookup).is_none());

        // Guest RIP with empty/host-only stack is still retained.
        let guest_only =
            veh_sibling::build_snapshot(11, (mod_a.0 + 0x1234) as u64, &host_stack, lookup)
                .expect("guest RIP must be retained");
        assert_eq!(guest_only.tid, 11);
        assert_eq!(guest_only.rip_rva, Some(0x1234));
        assert_eq!(guest_only.frame_count, 0);

        // Host RIP with > MAX_SIBLING_FRAMES guest qwords keeps the first 6 hits across modules.
        let mixed_stack = [
            0x7FF8_1000_0000u64,
            (mod_a.0 + 0x0100) as u64,
            (mod_b.0 + 0x0200) as u64,
            0xDEAD_BEEF,
            (mod_a.0 + 0x0300) as u64,
            (mod_b.0 + 0x0400) as u64,
            (mod_a.0 + 0x0500) as u64,
            (mod_b.0 + 0x0600) as u64,
            (mod_a.0 + 0x0700) as u64,
        ];
        let capped = veh_sibling::build_snapshot(12, 0x7FF8_1234_5678, &mixed_stack, lookup)
            .expect("host RIP with guest frames must be retained");
        assert_eq!(capped.rip_rva, None);
        assert_eq!(capped.rip_host, 0x7FF8_1234_5678);
        assert_eq!(capped.frame_count, veh_sibling::MAX_SIBLING_FRAMES);
        assert_eq!(
            capped.frames,
            [0x0100, 0x0200, 0x0300, 0x0400, 0x0500, 0x0600]
        );

        // Guest qwords beyond SIBLING_STACK_SCAN_QWORDS (128) must not be scanned.
        let mut long_stack = vec![0x7FF8_0000_0001u64; veh_sibling::SIBLING_STACK_SCAN_QWORDS + 4];
        long_stack[veh_sibling::SIBLING_STACK_SCAN_QWORDS] = (mod_a.0 + 0x0800) as u64;
        assert!(veh_sibling::build_snapshot(13, 0x7FF8_0000_0002, &long_stack, lookup).is_none());
    }

    #[test]
    fn veh_sibling_format_snapshot_matches_compact_format() {
        let mut buf = [0u8; veh_sibling::SIBLING_LINE_BUF_LEN];

        let guest = veh_sibling::SiblingThreadSnapshot {
            tid: 42,
            rip_host: 0x0001_0000_1234,
            rip_rva: Some(0x1234),
            frames: [0x2000, 0x3ABC, 0, 0, 0, 0],
            frame_count: 2,
        };
        let len = veh_sibling::format_snapshot(&guest, &mut buf);
        assert_eq!(
            std::str::from_utf8(&buf[..len]).unwrap(),
            "[nyxia-veh]   sibling tid=42 rip=rva=0x00001234 frames=[0x00002000, 0x00003ABC]\n"
        );

        let host = veh_sibling::SiblingThreadSnapshot {
            tid: 99,
            rip_host: 0x7FF8_0011_2233,
            rip_rva: None,
            frames: [0x0400, 0, 0, 0, 0, 0],
            frame_count: 1,
        };
        let len = veh_sibling::format_snapshot(&host, &mut buf);
        assert_eq!(
            std::str::from_utf8(&buf[..len]).unwrap(),
            "[nyxia-veh]   sibling tid=99 rip=host=0x7FF800112233 frames=[0x00000400]\n"
        );

        let no_frames = veh_sibling::SiblingThreadSnapshot {
            tid: 7,
            rip_host: 0x0001_0000_0010,
            rip_rva: Some(0x10),
            frames: [0; veh_sibling::MAX_SIBLING_FRAMES],
            frame_count: 0,
        };
        let len = veh_sibling::format_snapshot(&no_frames, &mut buf);
        assert_eq!(
            std::str::from_utf8(&buf[..len]).unwrap(),
            "[nyxia-veh]   sibling tid=7 rip=rva=0x00000010 frames=[]\n"
        );

        let worst_case = veh_sibling::SiblingThreadSnapshot {
            tid: u32::MAX,
            rip_host: u64::MAX,
            rip_rva: None,
            frames: [u32::MAX as u64; veh_sibling::MAX_SIBLING_FRAMES],
            frame_count: veh_sibling::MAX_SIBLING_FRAMES,
        };
        let len = veh_sibling::format_snapshot(&worst_case, &mut buf);
        assert!(
            len < buf.len(),
            "worst-case line must fit without truncation"
        );
        assert!(
            std::str::from_utf8(&buf[..len]).unwrap().ends_with("]\n"),
            "worst-case formatted line must not truncate"
        );
    }

    #[test]
    fn veh_sibling_bounded_snapshot_counter_caps_at_limit() {
        let mut counter =
            veh_sibling::BoundedSnapshotCounter::new(veh_sibling::MAX_SIBLING_THREADS);
        for i in 0..veh_sibling::MAX_SIBLING_THREADS {
            assert!(counter.can_accept(), "slot {i} should be accepted");
            assert!(counter.record(), "record {i} should succeed");
        }
        assert!(!counter.can_accept(), "65th slot must be rejected");
        assert!(!counter.record(), "65th record must fail");
        assert_eq!(counter.count(), veh_sibling::MAX_SIBLING_THREADS);
    }

    #[test]
    fn veh_sibling_dump_bounded_guard_and_reset() {
        #[cfg(target_arch = "x86_64")]
        let _trace_lock = TRACE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        veh_sibling::reset_dump_guard();
        for i in 0..veh_sibling::MAX_SIBLING_DUMPS {
            assert!(
                veh_sibling::try_claim_dump(),
                "claim {i} within MAX_SIBLING_DUMPS must succeed"
            );
        }
        assert!(
            !veh_sibling::try_claim_dump(),
            "claim past MAX_SIBLING_DUMPS must fail"
        );
        assert!(
            !veh_sibling::try_claim_dump(),
            "subsequent claim past MAX_SIBLING_DUMPS must keep failing"
        );

        veh_sibling::reset_dump_guard();
        for i in 0..veh_sibling::MAX_SIBLING_DUMPS {
            assert!(
                veh_sibling::try_claim_dump(),
                "claim {i} must succeed after reset"
            );
        }
        assert!(
            !veh_sibling::try_claim_dump(),
            "claim past MAX_SIBLING_DUMPS after reset must fail"
        );

        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            let guard = DiagnosticVehGuard::install();
            for i in 0..veh_sibling::MAX_SIBLING_DUMPS {
                assert!(
                    veh_sibling::try_claim_dump(),
                    "DiagnosticVehGuard::install() must reset sibling dump counter (claim {i})"
                );
            }
            assert!(!veh_sibling::try_claim_dump());
            drop(guard);
            for i in 0..veh_sibling::MAX_SIBLING_DUMPS {
                assert!(
                    veh_sibling::try_claim_dump(),
                    "dropping DiagnosticVehGuard must reset sibling dump counter (claim {i})"
                );
            }
            assert!(!veh_sibling::try_claim_dump());
        }

        veh_sibling::reset_dump_guard();
    }

    #[test]
    fn veh_stack_scan_depth_match_cap_and_unreadable_stop() {
        let mod_base: usize = 0x0001_0000_0000;
        let mod_size: usize = 0x0002_0000;
        let rsp: usize = 0x0000_0050_0000;
        let lookup = |addr: usize| -> Option<usize> {
            (addr >= mod_base && addr < mod_base.saturating_add(mod_size)).then_some(mod_base)
        };

        assert_eq!(veh_sibling::STACK_SCAN_QWORDS, 128);
        assert_eq!(veh_sibling::MAX_STACK_SCAN_MATCHES, 24);

        // A match at qword index 127 (offset 0x3F8) is included; index 128 (0x400) is excluded.
        let mut deep_stack = vec![0x7FF8_0000_0001u64; veh_sibling::STACK_SCAN_QWORDS + 2];
        deep_stack[127] = (mod_base + 0x1234) as u64;
        deep_stack[128] = (mod_base + 0x5678) as u64;
        let mut buf = [0u8; veh_sibling::STACK_SCAN_BUF_LEN];
        let len = veh_sibling::format_stack_scan(
            rsp,
            &mut buf,
            |addr| {
                let idx = addr.checked_sub(rsp)? / std::mem::size_of::<u64>();
                deep_stack.get(idx).copied()
            },
            lookup,
        );
        let text = std::str::from_utf8(&buf[..len]).unwrap();
        assert_eq!(
            text,
            "  stack[+0x3F8]=0x0000000100001234 (base=0x0000000100000000 rva=0x1234)\n"
        );

        // More than MAX_STACK_SCAN_MATCHES matching slots must cap output at 24 lines.
        let many_matches =
            vec![(mod_base + 0x0400) as u64; veh_sibling::MAX_STACK_SCAN_MATCHES + 8];
        let len = veh_sibling::format_stack_scan(
            rsp,
            &mut buf,
            |addr| {
                let idx = addr.checked_sub(rsp)? / std::mem::size_of::<u64>();
                many_matches.get(idx).copied()
            },
            lookup,
        );
        let text = std::str::from_utf8(&buf[..len]).unwrap();
        assert_eq!(text.lines().count(), veh_sibling::MAX_STACK_SCAN_MATCHES);
        assert!(text.contains("stack[+0x00]="));
        assert!(text.contains("stack[+0xB8]="));
        assert!(!text.contains("stack[+0xC0]="));

        // Worst-case 64-bit formatting for MAX_STACK_SCAN_MATCHES must fit without truncation.
        let max_base = usize::MAX - 0x100;
        let len = veh_sibling::format_stack_scan(
            rsp,
            &mut buf,
            |addr| {
                let idx = addr.checked_sub(rsp)? / std::mem::size_of::<u64>();
                (idx < veh_sibling::MAX_STACK_SCAN_MATCHES + 2).then_some(u64::MAX)
            },
            |_| Some(max_base),
        );
        assert!(
            len < buf.len(),
            "worst-case stack scan must fit in STACK_SCAN_BUF_LEN"
        );
        let text = std::str::from_utf8(&buf[..len]).unwrap();
        assert_eq!(text.lines().count(), veh_sibling::MAX_STACK_SCAN_MATCHES);
        assert!(text.ends_with(")\n"));

        // Stop early when read_qword returns None.
        let mut read_calls = 0usize;
        let len = veh_sibling::format_stack_scan(
            rsp,
            &mut buf,
            |addr| {
                read_calls += 1;
                let idx = addr.checked_sub(rsp)? / std::mem::size_of::<u64>();
                if idx == 2 {
                    None
                } else {
                    Some((mod_base + 0x0100 + idx * 4) as u64)
                }
            },
            lookup,
        );
        let text = std::str::from_utf8(&buf[..len]).unwrap();
        assert_eq!(read_calls, 3);
        assert_eq!(text.lines().count(), 2);
    }

    #[test]
    fn append_thread_summary_formats_contended_and_capped_handles() {
        let summary = nyxia_hle::handles::ThreadSummary {
            created: 3,
            open_thread_handles: 2,
            running: 1,
            suspended: 1,
            exited: 0,
            unknown: 0,
            table_contended: false,
            pending_handles: vec![0x100, 0x104],
        };
        let mut out = String::new();
        append_thread_summary(&mut out, &summary);
        assert_eq!(
            out,
            "Thread Summary: created=3 running=1 suspended=1 exited=0 open_thread_handles=2 unknown=0 table_contended=false\nPending Thread Handles: 0x100, 0x104\n"
        );

        let capped = nyxia_hle::handles::ThreadSummary {
            created: 20,
            open_thread_handles: 20,
            running: 20,
            suspended: 0,
            exited: 0,
            unknown: 0,
            table_contended: false,
            pending_handles: (0..16u64).map(|i| 0x200 + i * 4).collect(),
        };
        let mut out = String::new();
        append_thread_summary(&mut out, &capped);
        assert!(out.contains("open_thread_handles=20"), "{out}");
        assert!(
            out.contains("Pending Thread Handles: 0x200, 0x204, 0x208,"),
            "{out}"
        );
        assert!(out.ends_with(" (+4 more)\n"), "{out}");
        assert_eq!(capped.pending_handles.len(), 16);

        let contended = nyxia_hle::handles::ThreadSummary {
            created: 7,
            table_contended: true,
            ..Default::default()
        };
        let mut out = String::new();
        append_thread_summary(&mut out, &contended);
        assert_eq!(
            out,
            "Thread Summary: created=7 running=0 suspended=0 exited=0 open_thread_handles=0 unknown=0 table_contended=true\nPending Thread Handles: (unavailable)\n"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn boot_probe_entry_timeout_reports_bounded_status_thread_summary_and_recent_calls() {
        let _trace_lock = TRACE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-boot-probe-timeout-test-{}",
            std::process::id()
        ));
        let src_dir = tmp.join("src");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&src_dir).unwrap();

        let mut exe = build_synthetic_pe(
            false,
            &[],
            &[("KERNEL32.dll", &["GetModuleHandleW", "Sleep"])],
            &[],
            1,
        );
        // The timeout path intentionally leaks this guest image mapped while the
        // detached worker blocks forever. Give the blocking PE a unique 64 KiB-aligned
        // high ImageBase (OptionalHeader offset 24) instead of the default
        // 0x0000_0001_4000_0000 so the leaked mapping never occupies the default base
        // used by unrelated tests in this binary (for example the mock-host homebrew
        // PE test, which would then have to relocate away from its ImageBase).
        exe[0x98 + 24..0x98 + 32].copy_from_slice(&0x0000_0002_0000_0000u64.to_le_bytes());
        let imp_dd_off = 0x98 + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
        let desc_rva = u32::from_le_bytes(exe[imp_dd_off..imp_dd_off + 4].try_into().unwrap());
        let desc_off = 0x400 + (desc_rva - 0x2000) as usize;
        let iat_rva = u32::from_le_bytes(exe[desc_off + 16..desc_off + 20].try_into().unwrap());

        // Entry at RVA 0x1000 (file 0x200):
        //   48 83 EC 28          sub rsp, 0x28
        //   31 C9                xor ecx, ecx
        //   FF 15 <disp1>        call qword ptr [rip + disp1] ; GetModuleHandleW(NULL)
        //   B9 FF FF FF FF       mov ecx, 0xFFFFFFFF          ; INFINITE
        //   FF 15 <disp2>        call qword ptr [rip + disp2] ; Sleep(INFINITE) blocks host thread
        let disp1 = (iat_rva as i32) - 0x100C;
        let disp2 = ((iat_rva + 8) as i32) - 0x1017;
        exe[0x200..0x208].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28, 0x31, 0xC9, 0xFF, 0x15]);
        exe[0x208..0x20C].copy_from_slice(&disp1.to_le_bytes());
        exe[0x20C..0x211].copy_from_slice(&[0xB9, 0xFF, 0xFF, 0xFF, 0xFF]);
        exe[0x211..0x213].copy_from_slice(&[0xFF, 0x15]);
        exe[0x213..0x217].copy_from_slice(&disp2.to_le_bytes());

        std::fs::write(src_dir.join("block_app.exe"), &exe).unwrap();
        let szvd_path = tmp.join("block_probe.szvd");
        SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

        let summary_path = tmp.join("timeout_summary.json");
        let opts = BootProbeCliOptions {
            path: &szvd_path,
            entry: None,
            stage: BootStage::Entry,
            timeout_ms: 300,
            device: None,
            validation: false,
            trace_hle: true,
            verbosity: BootVerbosity::Normal,
            summary_json: Some(&summary_path),
            d3d12_trace_enabled: false,
            dump_first_frame: None,
            dump_first_nonblack_frame: None,
            dump_last_frame: None,
            dump_frame_at: &[],
            pipeline_cache: None,
            shader_cache: None,
        };
        LAST_TIMEOUT_PHASE_MS.store(u64::MAX, std::sync::atomic::Ordering::Relaxed);
        let started = std::time::Instant::now();
        let mut captured = Vec::<u8>::new();
        run_boot_probe_cli(&opts, &mut captured).unwrap();
        let elapsed = started.elapsed();
        let report = String::from_utf8(captured).unwrap();
        let timeout_phase_ms = LAST_TIMEOUT_PHASE_MS.load(std::sync::atomic::Ordering::Relaxed);
        // The outer bound is dominated by software Vulkan (lavapipe) initialization inside
        // run_boot_probe, which can take several seconds on CI. The separate timeout-phase
        // measurement below tightly guards the 300 ms timeout plus report append and
        // non-blocking teardown.
        assert!(
            elapsed < Duration::from_secs(20),
            "boot probe timeout must return promptly, took {elapsed:?}"
        );
        assert!(
            timeout_phase_ms >= 200 && timeout_phase_ms < 2000,
            "boot probe timeout phase (300 ms timeout + report append + teardown) must be tightly bounded, took {timeout_phase_ms} ms"
        );
        assert!(report.contains("Boot Probe (Stage: entry):"), "{report}");
        assert!(
            report.contains("Entry Point VA: 0x0000000200001000"),
            "blocking test PE must map at its unique ImageBase:\n{report}"
        );
        assert!(
            report.contains("Status: TIMEOUT after 300 ms"),
            "missing TIMEOUT status:\n{report}"
        );
        assert!(
            report.contains(
                "Thread Summary: created=0 running=0 suspended=0 exited=0 open_thread_handles=0 unknown=0 table_contended=false"
            ),
            "missing deterministic thread summary:\n{report}"
        );
        assert!(
            report.contains("Pending Thread Handles: (none)"),
            "missing pending handles line:\n{report}"
        );
        let recent_pos = report
            .find("Recent HLE Calls:")
            .unwrap_or_else(|| panic!("missing Recent HLE Calls section:\n{report}"));
        let recent_section = &report[recent_pos..];
        assert!(
            recent_section.contains("GetModuleHandleW("),
            "recent calls missing GetModuleHandleW:\n{report}"
        );
        assert_eq!(
            report.matches("Recent HLE Calls:").count(),
            1,
            "duplicate Recent HLE Calls section:\n{report}"
        );

        let raw_json = std::fs::read_to_string(&summary_path).unwrap();
        assert!(raw_json.ends_with('\n'));
        let summary: serde_json::Value = serde_json::from_str(&raw_json).unwrap();
        assert_eq!(summary["schema_version"], 1);
        assert_eq!(summary["stage"], "entry");
        assert_eq!(summary["status"], "TIMEOUT");
        assert!(summary["exit_code"].is_null());
        assert_eq!(summary["timeout_ms"], 300);
        assert_eq!(summary["entry"], "block_app.exe");
        assert_eq!(summary["hle"]["trace_requested"], true);
        assert!(summary["hle"]["recent_calls_retained"].as_u64().unwrap() >= 1);
        let gpu = summary["gpu_runtime"].as_str().unwrap();
        assert!(gpu == "vulkan_1_3" || gpu == "cpu_only_hle", "{gpu}");
        assert_eq!(summary["d3d12"]["trace_enabled"], false);
        assert_eq!(summary["frames_presented"], 0);
        assert_eq!(summary["first_frame_dumped"], false);
        assert!(summary["first_frame_dimensions"].is_null());
        for key in [
            "successful_compute_psos",
            "successful_graphics_psos",
            "compute_dispatches",
            "draw_calls",
            "command_list_submissions",
            "completed_gpu_submissions",
            "presented_frames",
            "draw_calls_attempted",
            "draw_calls_rejected",
            "compute_dispatches_attempted",
            "compute_dispatches_rejected",
            "execute_indirect_calls",
            "render_target_clears",
            "cmdlist_close_errors",
            "cmdlist_reset_errors",
        ] {
            assert!(summary["gpu_milestones"][key].is_u64(), "missing {key}");
        }
        assert!(summary.get("host_resources").is_some());
        if gpu == "vulkan_1_3" {
            assert!(summary["host_resources"].is_object());
            for key in [
                "command_lists",
                "buffers",
                "textures",
                "texture_views",
                "graphics_pipelines",
                "compute_pipelines",
                "heaps",
                "descriptor_heaps",
                "fences",
                "root_signatures",
            ] {
                for field in ["live", "peak", "created", "destroyed"] {
                    assert!(
                        summary["host_resources"][key][field].is_u64(),
                        "missing host_resources.{key}.{field}"
                    );
                }
            }
            for byte_key in [
                "live_buffer_bytes",
                "peak_buffer_bytes",
                "live_texture_estimated_bytes",
                "peak_texture_estimated_bytes",
                "live_heap_bytes",
                "peak_heap_bytes",
            ] {
                assert!(
                    summary["host_resources"][byte_key].is_u64(),
                    "missing host_resources.{byte_key}"
                );
            }
        } else {
            assert!(summary["host_resources"].is_null());
        }
        for key in [
            "strict_ok",
            "approx_fallback_ok",
            "bvh_stub_fallback_ok",
            "approx_and_bvh_stub_ok",
        ] {
            assert!(
                summary["fssm_shader_compilation"][key].is_u64(),
                "missing fssm_shader_compilation.{key}"
            );
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn first_frame_dumper_captures_exact_rgba_png_even_if_guest_fails_after_present() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-first-frame-dumper-capture-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let out_path = tmp.join("frames").join("frame0.png");

        let sink = Arc::new(FrameSink::new());
        let mut dumper = FirstFrameDumper::spawn(Arc::clone(&sink), out_path.clone()).unwrap();

        let width = 4u32;
        let height = 3u32;
        let mut rgba0 = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                rgba0.extend_from_slice(&[
                    (x * 60 + 10) as u8,
                    (y * 80 + 20) as u8,
                    ((x + y) * 35 + 15) as u8,
                    (128 + x * 30 + y * 5) as u8,
                ]);
            }
        }
        sink.publish(PresentedFrame {
            width,
            height,
            rgba8: rgba0.clone(),
            frame_index: 0,
            elapsed_ms: 1.0,
        });

        // Verify the PNG is flushed to disk immediately while the simulated guest is still running,
        // before calling finish() or publishing frame #1.
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !out_path.exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "first frame PNG was not persisted promptly before finish()"
            );
            std::thread::sleep(Duration::from_millis(5));
        }

        let rgba1 = vec![0xAAu8; (width * height * 4) as usize];
        sink.publish(PresentedFrame {
            width,
            height,
            rgba8: rgba1,
            frame_index: 1,
            elapsed_ms: 16.7,
        });

        let outcome = dumper.finish();
        assert_eq!(outcome.frames_presented, 2);
        assert!(outcome.first_frame_dumped);
        assert_eq!(outcome.first_frame_dimensions, Some([width, height]));
        assert!(outcome.error.is_none(), "{:?}", outcome.error);

        let png_bytes = std::fs::read(&out_path).unwrap();
        let decoded = image::load_from_memory_with_format(&png_bytes, image::ImageFormat::Png)
            .expect("decode dumped PNG")
            .to_rgba8();
        assert_eq!(decoded.dimensions(), (width, height));
        assert_eq!(decoded.as_raw(), &rgba0);

        let parent = out_path.parent().unwrap();
        assert!(std::fs::read_dir(parent).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains(".tmp-")
        }));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn first_frame_dumper_zero_frames_creates_no_file_and_joins_cleanly() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-first-frame-dumper-zero-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let nested_dir = tmp.join("never_created");
        let out_path = nested_dir.join("frame0.png");

        let sink = Arc::new(FrameSink::new());
        let mut dumper = FirstFrameDumper::spawn(Arc::clone(&sink), out_path.clone()).unwrap();
        let started = std::time::Instant::now();
        let outcome = dumper.finish();
        let elapsed = started.elapsed();

        assert!(elapsed < Duration::from_secs(1), "slow finish: {elapsed:?}");
        assert_eq!(outcome.frames_presented, 0);
        assert!(!outcome.first_frame_dumped);
        assert_eq!(outcome.first_frame_dimensions, None);
        assert!(outcome.error.is_none());
        assert!(!out_path.exists());
        assert!(!nested_dir.exists());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn first_frame_dumper_rejects_malformed_frame_and_handles_atomic_write_error() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-first-frame-dumper-err-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // 1. Malformed zero-dimension frame.
        let zero_path = tmp.join("zero.png");
        let sink = Arc::new(FrameSink::new());
        let mut dumper = FirstFrameDumper::spawn(Arc::clone(&sink), zero_path.clone()).unwrap();
        sink.publish(PresentedFrame {
            width: 0,
            height: 4,
            rgba8: Vec::new(),
            frame_index: 0,
            elapsed_ms: 0.0,
        });
        let outcome = dumper.finish();
        assert_eq!(outcome.frames_presented, 1);
        assert!(!outcome.first_frame_dumped);
        assert_eq!(outcome.first_frame_dimensions, None);
        assert!(outcome.error.is_some());
        assert!(!zero_path.exists());

        // 2. Malformed RGBA8 byte length.
        let bad_len_path = tmp.join("bad_len.png");
        let sink = Arc::new(FrameSink::new());
        let mut dumper = FirstFrameDumper::spawn(Arc::clone(&sink), bad_len_path.clone()).unwrap();
        sink.publish(PresentedFrame {
            width: 2,
            height: 2,
            rgba8: vec![0u8; 12],
            frame_index: 0,
            elapsed_ms: 0.0,
        });
        let outcome = dumper.finish();
        assert_eq!(outcome.frames_presented, 1);
        assert!(!outcome.first_frame_dumped);
        assert!(outcome.error.is_some());
        assert!(!bad_len_path.exists());

        // 3. Parent component is a regular file.
        let blocker = tmp.join("blocker");
        std::fs::write(&blocker, b"not a dir").unwrap();
        let blocked_path = blocker.join("frame0.png");
        let sink = Arc::new(FrameSink::new());
        let mut dumper = FirstFrameDumper::spawn(Arc::clone(&sink), blocked_path.clone()).unwrap();
        sink.publish(PresentedFrame {
            width: 1,
            height: 1,
            rgba8: vec![1, 2, 3, 255],
            frame_index: 0,
            elapsed_ms: 0.0,
        });
        let outcome = dumper.finish();
        assert_eq!(outcome.frames_presented, 1);
        assert!(!outcome.first_frame_dumped);
        assert!(outcome.error.is_some());
        assert!(!blocked_path.exists());

        // 4. Target path is an existing directory.
        let dir_target = tmp.join("dir_target");
        std::fs::create_dir_all(&dir_target).unwrap();
        let sink = Arc::new(FrameSink::new());
        let mut dumper = FirstFrameDumper::spawn(Arc::clone(&sink), dir_target.clone()).unwrap();
        sink.publish(PresentedFrame {
            width: 1,
            height: 1,
            rgba8: vec![1, 2, 3, 255],
            frame_index: 0,
            elapsed_ms: 0.0,
        });
        let outcome = dumper.finish();
        assert_eq!(outcome.frames_presented, 1);
        assert!(!outcome.first_frame_dumped);
        assert!(outcome.error.is_some());
        assert!(dir_target.is_dir());
        assert!(std::fs::read_dir(&tmp).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".dir_target.tmp-")
        }));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn first_frame_dumper_retains_frame_zero_on_back_to_back_publish() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-first-frame-dumper-race-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let out_path = tmp.join("frame0.png");

        let sink = Arc::new(FrameSink::new());
        let mut dumper = FirstFrameDumper::spawn(Arc::clone(&sink), out_path.clone()).unwrap();

        let width = 3u32;
        let height = 2u32;
        let rgba0: Vec<u8> = (0..(width * height * 4) as usize)
            .map(|i| ((i * 19 + 7) & 0xFF) as u8)
            .collect();
        let rgba1 = vec![0xEEu8; (width * height * 4) as usize];

        // Publish frame #0 and frame #1 back-to-back with zero wait in between.
        sink.publish(PresentedFrame {
            width,
            height,
            rgba8: rgba0.clone(),
            frame_index: 0,
            elapsed_ms: 0.5,
        });
        sink.publish(PresentedFrame {
            width,
            height,
            rgba8: rgba1,
            frame_index: 1,
            elapsed_ms: 0.6,
        });

        let outcome = dumper.finish();
        assert_eq!(outcome.frames_presented, 2);
        assert!(outcome.first_frame_dumped);
        assert_eq!(outcome.first_frame_dimensions, Some([width, height]));
        assert!(outcome.error.is_none(), "{:?}", outcome.error);

        let png_bytes = std::fs::read(&out_path).unwrap();
        let decoded = image::load_from_memory_with_format(&png_bytes, image::ImageFormat::Png)
            .expect("decode dumped PNG")
            .to_rgba8();
        assert_eq!(decoded.dimensions(), (width, height));
        assert_eq!(decoded.as_raw(), &rgba0);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn first_frame_dump_error_and_report_line_sanitize_host_paths() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-first-frame-sanitize-secret-dir-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let tmp_str = tmp.to_string_lossy().into_owned();

        let dir_target = tmp.join("secret_target_dir");
        std::fs::create_dir_all(&dir_target).unwrap();
        let sink = Arc::new(FrameSink::new());
        let mut dumper = FirstFrameDumper::spawn(Arc::clone(&sink), dir_target.clone()).unwrap();
        sink.publish(PresentedFrame {
            width: 1,
            height: 1,
            rgba8: vec![1, 2, 3, 255],
            frame_index: 0,
            elapsed_ms: 0.0,
        });
        let outcome = dumper.finish();
        assert!(!outcome.first_frame_dumped);
        let err_msg = outcome.error.as_deref().expect("expected sanitized error");
        assert!(
            err_msg.contains("--dump-first-frame I/O error"),
            "{err_msg}"
        );
        assert!(!err_msg.contains(&tmp_str), "host path leaked: {err_msg}");
        assert!(
            !err_msg.contains("secret_target_dir"),
            "target name leaked: {err_msg}"
        );
        assert!(!err_msg.contains(".tmp-"), "temp name leaked: {err_msg}");

        let err_line = format_first_frame_dump_line(&outcome);
        assert!(
            err_line.starts_with("First Frame Dump: ERROR ("),
            "{err_line}"
        );
        assert!(!err_line.contains(&tmp_str), "{err_line}");
        assert!(!err_line.contains("secret_target_dir"), "{err_line}");

        let none_outcome = FirstFrameDumpOutcome {
            frames_presented: 3,
            first_frame_dumped: false,
            first_frame_dimensions: None,
            error: None,
        };
        assert_eq!(
            format_first_frame_dump_line(&none_outcome),
            "First Frame Dump: NONE (3 frames presented)\n"
        );

        let raw_path_err = anyhow::anyhow!("unexpected failure touching {tmp_str}/secret.png");
        let sanitized = sanitize_dump_error(&raw_path_err);
        assert_eq!(sanitized, "--dump-first-frame failed");
        assert!(!sanitized.contains(&tmp_str));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn first_frame_dumper_drop_stops_and_joins_without_finish() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-first-frame-dumper-drop-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let out_path = tmp.join("frame0.png");

        let sink = Arc::new(FrameSink::new());
        let dumper = FirstFrameDumper::spawn(Arc::clone(&sink), out_path.clone()).unwrap();
        let started = std::time::Instant::now();
        drop(dumper);
        let elapsed = started.elapsed();

        assert!(elapsed < Duration::from_secs(1), "slow drop: {elapsed:?}");
        assert!(!out_path.exists());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn first_nonblack_frame_dumper_skips_black_and_persists_exact_rgba_png_with_index() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-first-nonblack-dumper-capture-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let frame0_path = tmp.join("frames").join("frame0.png");
        let nonblack_path = tmp.join("frames").join("nonblack.png");

        let sink = Arc::new(FrameSink::new());
        let mut first_dumper =
            FirstFrameDumper::spawn(Arc::clone(&sink), frame0_path.clone()).unwrap();
        let mut nb_dumper =
            FirstNonBlackFrameDumper::spawn(Arc::clone(&sink), nonblack_path.clone()).unwrap();

        let width = 3u32;
        let height = 2u32;
        let transparent_black = vec![0u8; (width * height * 4) as usize];
        let mut opaque_black = vec![0u8; (width * height * 4) as usize];
        for px in opaque_black.chunks_exact_mut(4) {
            px[3] = 255;
        }
        let mut nonblack = opaque_black.clone();
        // Set a single pixel's blue channel to 1 near the end.
        let last = nonblack.len() - 4;
        nonblack[last + 2] = 1;
        nonblack[last + 3] = 200;
        let later = vec![0x77u8; (width * height * 4) as usize];

        // Publish transparent black (0) and opaque black (1); non-black output must not exist yet.
        sink.publish(PresentedFrame {
            width,
            height,
            rgba8: transparent_black.clone(),
            frame_index: 0,
            elapsed_ms: 1.0,
        });
        sink.publish(PresentedFrame {
            width,
            height,
            rgba8: opaque_black,
            frame_index: 1,
            elapsed_ms: 16.0,
        });
        std::thread::sleep(Duration::from_millis(40));
        assert!(!nonblack_path.exists());

        // Publish non-black frame (2); verify it flushes promptly before finish() or frame 3.
        sink.publish(PresentedFrame {
            width,
            height,
            rgba8: nonblack.clone(),
            frame_index: 2,
            elapsed_ms: 32.0,
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !nonblack_path.exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "first non-black PNG was not persisted promptly before finish()"
            );
            std::thread::sleep(Duration::from_millis(5));
        }

        sink.publish(PresentedFrame {
            width,
            height,
            rgba8: later,
            frame_index: 3,
            elapsed_ms: 48.0,
        });

        let first_outcome = first_dumper.finish();
        let nb_outcome = nb_dumper.finish();

        assert_eq!(first_outcome.frames_presented, 4);
        assert!(first_outcome.first_frame_dumped);
        assert_eq!(first_outcome.first_frame_dimensions, Some([width, height]));
        assert!(first_outcome.error.is_none(), "{:?}", first_outcome.error);

        assert_eq!(nb_outcome.frames_presented, 4);
        assert!(nb_outcome.first_nonblack_frame_dumped);
        assert_eq!(
            nb_outcome.first_nonblack_frame_dimensions,
            Some([width, height])
        );
        assert_eq!(nb_outcome.first_nonblack_frame_index, Some(2));
        assert!(nb_outcome.error.is_none(), "{:?}", nb_outcome.error);

        let f0_bytes = std::fs::read(&frame0_path).unwrap();
        let f0_img = image::load_from_memory_with_format(&f0_bytes, image::ImageFormat::Png)
            .unwrap()
            .to_rgba8();
        assert_eq!(f0_img.dimensions(), (width, height));
        assert_eq!(f0_img.as_raw(), &transparent_black);

        let nb_bytes = std::fs::read(&nonblack_path).unwrap();
        let nb_img = image::load_from_memory_with_format(&nb_bytes, image::ImageFormat::Png)
            .unwrap()
            .to_rgba8();
        assert_eq!(nb_img.dimensions(), (width, height));
        assert_eq!(nb_img.as_raw(), &nonblack);

        assert_eq!(
            format_first_nonblack_frame_dump_line(&nb_outcome),
            "First Non-Black Frame Dump: SAVED (3x2, frame_index=2, frames_presented=4)\n"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn first_nonblack_frame_dumper_all_black_and_zero_frames_create_no_file() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-first-nonblack-dumper-none-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // Zero frames.
        let zero_dir = tmp.join("never_zero");
        let zero_path = zero_dir.join("nb.png");
        let sink = Arc::new(FrameSink::new());
        let mut dumper =
            FirstNonBlackFrameDumper::spawn(Arc::clone(&sink), zero_path.clone()).unwrap();
        let zero_outcome = dumper.finish();
        assert_eq!(zero_outcome.frames_presented, 0);
        assert!(!zero_outcome.first_nonblack_frame_dumped);
        assert_eq!(zero_outcome.first_nonblack_frame_dimensions, None);
        assert_eq!(zero_outcome.first_nonblack_frame_index, None);
        assert!(zero_outcome.error.is_none());
        assert!(!zero_path.exists());
        assert!(!zero_dir.exists());

        // Only transparent black and opaque black frames.
        let black_dir = tmp.join("never_black");
        let black_path = black_dir.join("nb.png");
        let sink = Arc::new(FrameSink::new());
        let mut dumper =
            FirstNonBlackFrameDumper::spawn(Arc::clone(&sink), black_path.clone()).unwrap();
        sink.publish(PresentedFrame {
            width: 2,
            height: 2,
            rgba8: vec![0u8; 16],
            frame_index: 0,
            elapsed_ms: 0.0,
        });
        sink.publish(PresentedFrame {
            width: 2,
            height: 2,
            rgba8: [0, 0, 0, 255].repeat(4),
            frame_index: 1,
            elapsed_ms: 16.0,
        });
        let black_outcome = dumper.finish();
        assert_eq!(black_outcome.frames_presented, 2);
        assert!(!black_outcome.first_nonblack_frame_dumped);
        assert_eq!(black_outcome.first_nonblack_frame_dimensions, None);
        assert_eq!(black_outcome.first_nonblack_frame_index, None);
        assert!(black_outcome.error.is_none());
        assert!(!black_path.exists());
        assert!(!black_dir.exists());
        assert_eq!(
            format_first_nonblack_frame_dump_line(&black_outcome),
            "First Non-Black Frame Dump: NONE (2 frames presented)\n"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn first_nonblack_frame_dump_error_and_drop_sanitize_host_paths() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-first-nonblack-sanitize-secret-dir-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let tmp_str = tmp.to_string_lossy().into_owned();

        let dir_target = tmp.join("secret_nb_dir");
        std::fs::create_dir_all(&dir_target).unwrap();
        let sink = Arc::new(FrameSink::new());
        let mut dumper =
            FirstNonBlackFrameDumper::spawn(Arc::clone(&sink), dir_target.clone()).unwrap();
        sink.publish(PresentedFrame {
            width: 1,
            height: 1,
            rgba8: vec![1, 2, 3, 255],
            frame_index: 0,
            elapsed_ms: 0.0,
        });
        let outcome = dumper.finish();
        assert!(!outcome.first_nonblack_frame_dumped);
        assert_eq!(outcome.first_nonblack_frame_index, None);
        let err_msg = outcome.error.as_deref().expect("expected sanitized error");
        assert!(
            err_msg.contains("--dump-first-nonblack-frame I/O error"),
            "{err_msg}"
        );
        assert!(!err_msg.contains(&tmp_str), "host path leaked: {err_msg}");
        assert!(!err_msg.contains("secret_nb_dir"), "{err_msg}");
        let err_line = format_first_nonblack_frame_dump_line(&outcome);
        assert!(
            err_line.starts_with("First Non-Black Frame Dump: ERROR ("),
            "{err_line}"
        );
        assert!(!err_line.contains(&tmp_str), "{err_line}");

        // Drop without finish() joins promptly and writes nothing.
        let drop_path = tmp.join("drop_nb.png");
        let sink = Arc::new(FrameSink::new());
        let dumper = FirstNonBlackFrameDumper::spawn(Arc::clone(&sink), drop_path.clone()).unwrap();
        let started = std::time::Instant::now();
        drop(dumper);
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(!drop_path.exists());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    fn make_solid_frame(
        width: u32,
        height: u32,
        rgba: [u8; 4],
        frame_index: u64,
    ) -> PresentedFrame {
        PresentedFrame {
            width,
            height,
            rgba8: rgba.repeat((width * height) as usize),
            frame_index,
            elapsed_ms: frame_index as f64 * 16.0,
        }
    }

    #[test]
    fn late_frame_dumper_captures_multiple_targets_with_overshoot_and_releases_demand() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-late-frame-dumper-targets-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let p2 = tmp.join("frames").join("at_2.png");
        let p5 = tmp.join("frames").join("at_5.png");
        let p6 = tmp.join("frames").join("at_6.png");
        let sink = Arc::new(FrameSink::new());
        assert!(!sink.needs_readback());

        let mut dumper = LateFrameDumper::spawn(
            Arc::clone(&sink),
            None,
            vec![(2, p2.clone()), (5, p5.clone()), (6, p6.clone())],
        )
        .unwrap();
        assert!(sink.is_continuous_readback());
        assert!(sink.needs_readback());

        // Frames 0 and 1 must not trigger any target.
        sink.publish(make_solid_frame(2, 2, [10, 0, 0, 255], 0));
        sink.publish(make_solid_frame(2, 2, [20, 0, 0, 255], 1));
        std::thread::sleep(Duration::from_millis(40));
        assert!(!p2.exists());
        assert!(sink.is_continuous_readback());

        // Frame 3 overshoots target 2 and must write promptly before finish().
        let frame3_rgba = [30, 60, 90, 255];
        sink.publish(make_solid_frame(2, 2, frame3_rgba, 3));
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !p2.exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "target 2 PNG was not persisted promptly"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(!p5.exists());
        assert!(!p6.exists());
        assert!(sink.is_continuous_readback());

        // Frame 7 overshoots both targets 5 and 6; worker must write both and release demand.
        let frame7_rgba = [120, 150, 180, 255];
        sink.publish(make_solid_frame(2, 2, frame7_rgba, 7));
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !p5.exists() || !p6.exists() || sink.is_continuous_readback() {
            assert!(
                std::time::Instant::now() < deadline,
                "targets 5/6 did not complete and release readback demand promptly"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(!sink.needs_readback());

        // Further frames after demand release leave captured targets intact.
        sink.publish(make_solid_frame(2, 2, [255, 255, 255, 255], 8));
        let outcome = dumper.finish();
        assert_eq!(outcome.frames_presented, 5);
        assert!(!outcome.last_frame_dumped);
        assert_eq!(outcome.frame_at.len(), 3);
        assert_eq!(outcome.frame_at[0].target_frame, 2);
        assert!(outcome.frame_at[0].dumped);
        assert_eq!(outcome.frame_at[0].captured_frame_index, Some(3));
        assert_eq!(outcome.frame_at[0].dimensions, Some([2, 2]));
        assert_eq!(outcome.frame_at[1].target_frame, 5);
        assert!(outcome.frame_at[1].dumped);
        assert_eq!(outcome.frame_at[1].captured_frame_index, Some(7));
        assert_eq!(outcome.frame_at[2].target_frame, 6);
        assert!(outcome.frame_at[2].dumped);
        assert_eq!(outcome.frame_at[2].captured_frame_index, Some(7));

        for (path, rgba) in [(&p2, frame3_rgba), (&p5, frame7_rgba), (&p6, frame7_rgba)] {
            let img = image::load_from_memory_with_format(
                &std::fs::read(path).unwrap(),
                image::ImageFormat::Png,
            )
            .unwrap()
            .to_rgba8();
            assert_eq!(img.dimensions(), (2, 2));
            assert_eq!(img.as_raw(), &rgba.repeat(4));
        }

        let lines = format_frame_at_dump_lines(&outcome);
        assert!(
            lines.contains(
                "Frame-At Dump (target=2): SAVED (2x2, frame_index=3, frames_presented=5)"
            )
        );
        assert!(
            lines.contains(
                "Frame-At Dump (target=5): SAVED (2x2, frame_index=7, frames_presented=5)"
            )
        );
        assert!(
            lines.contains(
                "Frame-At Dump (target=6): SAVED (2x2, frame_index=7, frames_presented=5)"
            )
        );
        assert!(!lines.contains(&tmp.to_string_lossy().to_string()));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn late_frame_dumper_last_frame_retains_demand_flushes_pending_and_writes_once_on_finish() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-late-frame-dumper-last-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let at1_path = tmp.join("at_1.png");
        let last_path = tmp.join("last.png");
        let sink = Arc::new(FrameSink::new());

        let flusher_sink = Arc::clone(&sink);
        let flushed_rgba = [12, 34, 56, 255];
        let flusher: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            flusher_sink.publish(make_solid_frame(3, 2, flushed_rgba, 5));
        });
        sink.register_readback_flusher(Arc::downgrade(&flusher));

        let mut dumper = LateFrameDumper::spawn(
            Arc::clone(&sink),
            Some(last_path.clone()),
            vec![(1, at1_path.clone())],
        )
        .unwrap();
        assert!(sink.is_continuous_readback());

        // Publish frame 1: target 1 writes promptly, last frame must NOT exist yet,
        // and continuous readback demand must remain held for --dump-last-frame.
        let frame1_rgba = [99, 88, 77, 255];
        sink.publish(make_solid_frame(3, 2, frame1_rgba, 1));
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !at1_path.exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "target 1 PNG was not persisted promptly"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(sink.is_continuous_readback());
        assert!(!last_path.exists());

        // Publish frame 2: still must NOT write last_path before finish().
        sink.publish(make_solid_frame(3, 2, [1, 2, 3, 255], 2));
        std::thread::sleep(Duration::from_millis(40));
        assert!(!last_path.exists());

        // finish() must invoke flush_pending_readbacks() (publishing frame 5), write last.png once,
        // and release continuous readback demand.
        let outcome = dumper.finish();
        assert!(!sink.is_continuous_readback());
        assert!(!sink.needs_readback());
        assert!(outcome.last_frame_dumped);
        assert_eq!(outcome.last_frame_dimensions, Some([3, 2]));
        assert_eq!(outcome.last_frame_index, Some(5));
        assert!(outcome.last_frame_error.is_none());

        let last_img = image::load_from_memory_with_format(
            &std::fs::read(&last_path).unwrap(),
            image::ImageFormat::Png,
        )
        .unwrap()
        .to_rgba8();
        assert_eq!(last_img.dimensions(), (3, 2));
        assert_eq!(last_img.as_raw(), &flushed_rgba.repeat(6));
        assert_eq!(
            format_last_frame_dump_line(&outcome),
            "Last Frame Dump: SAVED (3x2, frame_index=5, frames_presented=3)\n"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn late_frame_dumper_last_frame_only_spawns_no_worker_and_handles_zero_frames_and_drop() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-late-frame-dumper-last-only-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // Last-frame-only avoids spawning a background watcher thread.
        let last_path = tmp.join("only_last.png");
        let sink = Arc::new(FrameSink::new());
        let mut dumper =
            LateFrameDumper::spawn(Arc::clone(&sink), Some(last_path.clone()), Vec::new()).unwrap();
        assert!(dumper.worker.is_none());
        assert!(sink.is_continuous_readback());
        sink.publish(make_solid_frame(1, 1, [1, 1, 1, 255], 0));
        sink.publish(make_solid_frame(1, 1, [42, 43, 44, 255], 4));
        assert!(!last_path.exists());
        let outcome = dumper.finish();
        assert!(!sink.needs_readback());
        assert!(outcome.last_frame_dumped);
        assert_eq!(outcome.last_frame_index, Some(4));
        assert!(last_path.exists());

        // Zero frames create no files and release demand cleanly.
        let zero_last = tmp.join("never").join("last.png");
        let zero_at = tmp.join("never").join("at10.png");
        let sink = Arc::new(FrameSink::new());
        let mut dumper = LateFrameDumper::spawn(
            Arc::clone(&sink),
            Some(zero_last.clone()),
            vec![(10, zero_at.clone())],
        )
        .unwrap();
        let zero_outcome = dumper.finish();
        assert!(!sink.needs_readback());
        assert_eq!(zero_outcome.frames_presented, 0);
        assert!(!zero_outcome.last_frame_dumped);
        assert!(!zero_outcome.frame_at[0].dumped);
        assert!(!zero_last.exists());
        assert!(!zero_at.exists());
        assert_eq!(
            format_last_frame_dump_line(&zero_outcome),
            "Last Frame Dump: NONE (0 frames presented)\n"
        );
        assert_eq!(
            format_frame_at_dump_lines(&zero_outcome),
            "Frame-At Dump (target=10): NONE (0 frames presented)\n"
        );

        // Drop without finish() releases demand and writes nothing.
        let drop_last = tmp.join("drop_last.png");
        let sink = Arc::new(FrameSink::new());
        let dumper = LateFrameDumper::spawn(
            Arc::clone(&sink),
            Some(drop_last.clone()),
            vec![(99, tmp.join("drop_at.png"))],
        )
        .unwrap();
        sink.publish(make_solid_frame(1, 1, [5, 6, 7, 255], 0));
        let started = std::time::Instant::now();
        drop(dumper);
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(!sink.needs_readback());
        assert!(!drop_last.exists());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn late_frame_dumper_errors_sanitize_paths_and_do_not_block_sibling_targets() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-late-frame-sanitize-secret-dir-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let tmp_str = tmp.to_string_lossy().into_owned();
        let bad_at = tmp.join("secret_at_dir");
        let bad_last = tmp.join("secret_last_dir");
        let good_at = tmp.join("good_at.png");
        std::fs::create_dir_all(&bad_at).unwrap();
        std::fs::create_dir_all(&bad_last).unwrap();

        let sink = Arc::new(FrameSink::new());
        let mut dumper = LateFrameDumper::spawn(
            Arc::clone(&sink),
            Some(bad_last),
            vec![(1, bad_at), (2, good_at.clone())],
        )
        .unwrap();
        sink.publish(make_solid_frame(2, 1, [77, 88, 99, 255], 3));
        let outcome = dumper.finish();
        assert!(!sink.needs_readback());

        assert!(!outcome.frame_at[0].dumped);
        let at_err = outcome.frame_at[0].error.as_deref().unwrap();
        assert!(at_err.contains("--dump-frame-at I/O error"), "{at_err}");
        assert!(!at_err.contains(&tmp_str), "{at_err}");
        assert!(!at_err.contains("secret_at_dir"), "{at_err}");

        assert!(outcome.frame_at[1].dumped);
        assert_eq!(outcome.frame_at[1].captured_frame_index, Some(3));
        assert!(good_at.exists());

        assert!(!outcome.last_frame_dumped);
        let last_err = outcome.last_frame_error.as_deref().unwrap();
        assert!(
            last_err.contains("--dump-last-frame I/O error"),
            "{last_err}"
        );
        assert!(!last_err.contains(&tmp_str), "{last_err}");
        assert!(!last_err.contains("secret_last_dir"), "{last_err}");

        let rendered_last = format_last_frame_dump_line(&outcome);
        let rendered_at = format_frame_at_dump_lines(&outcome);
        assert!(!rendered_last.contains(&tmp_str), "{rendered_last}");
        assert!(!rendered_at.contains(&tmp_str), "{rendered_at}");

        let summary_json = serde_json::to_string(&outcome.summary_entries()).unwrap();
        assert!(!summary_json.contains(&tmp_str), "{summary_json}");
        assert!(!summary_json.contains("good_at"), "{summary_json}");
        assert!(!summary_json.contains("secret_"), "{summary_json}");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn boot_probe_entry_guest_int3_recovers_tears_down_host_writes_summary_and_dumps_first_frame() {
        use gantry_host_api::command::{
            Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
            DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants,
            RootDescriptor, ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
        };
        use gantry_host_api::descriptor::{
            Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
        };
        use gantry_host_api::device::{AdapterInfo, Api, DeviceInfo, Features};
        use gantry_host_api::pipeline::{
            ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc,
        };
        use gantry_host_api::resource::{
            BufferDesc, GpuAddress, MappedRange, TextureDesc, TextureViewDesc,
        };
        use gantry_host_api::swapchain::{
            AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo,
        };
        use gantry_host_api::{
            BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError,
            GpuResult, GraphicsPipelineId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
        };

        struct MockBootHost {
            adapter: AdapterInfo,
            features: Features,
            device_info: DeviceInfo,
            wait_idle_calls: Arc<std::sync::atomic::AtomicUsize>,
            dropped: Arc<AtomicBool>,
        }

        impl Drop for MockBootHost {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::Release);
            }
        }

        impl HostGpu for MockBootHost {
            fn adapter_info(&self) -> &AdapterInfo {
                &self.adapter
            }
            fn device_info(&self) -> DeviceInfo {
                self.device_info
            }
            fn features(&self) -> &Features {
                &self.features
            }
            fn create_buffer(&self, _desc: &BufferDesc) -> GpuResult<BufferId> {
                Ok(BufferId::new(1, 0))
            }
            fn destroy_buffer(&self, _buffer: BufferId) {}
            fn buffer_desc(&self, _buffer: BufferId) -> GpuResult<BufferDesc> {
                Err(GpuError::InvalidHandle)
            }
            fn buffer_address(&self, _buffer: BufferId) -> GpuResult<GpuAddress> {
                Ok(0x1000)
            }
            fn map_buffer(
                &self,
                _buffer: BufferId,
                _offset: u64,
                _size: u64,
            ) -> GpuResult<MappedRange<'_>> {
                Err(GpuError::Unsupported("mock"))
            }
            fn unmap_buffer(&self, _range: MappedRange<'_>) {}
            fn create_texture(&self, _desc: &TextureDesc) -> GpuResult<TextureId> {
                Ok(TextureId::new(1, 0))
            }
            fn destroy_texture(&self, _texture: TextureId) {}
            fn texture_desc(&self, _texture: TextureId) -> GpuResult<TextureDesc> {
                Err(GpuError::InvalidHandle)
            }
            fn create_texture_view(&self, _desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
                Ok(TextureViewId::new(1, 0))
            }
            fn destroy_texture_view(&self, _view: TextureViewId) {}
            fn create_descriptor_heap(
                &self,
                _desc: &DescriptorHeapDesc,
            ) -> GpuResult<DescriptorHeapId> {
                Ok(DescriptorHeapId::new(1, 0))
            }
            fn destroy_descriptor_heap(&self, _heap: DescriptorHeapId) {}
            fn write_descriptors(
                &self,
                _heap: DescriptorHeapId,
                _first: u32,
                _descriptors: &[Descriptor],
            ) -> GpuResult<()> {
                Ok(())
            }
            fn copy_descriptors(&self, _copies: &[DescriptorCopy]) -> GpuResult<()> {
                Ok(())
            }
            fn descriptors_written(&self, _range: DescriptorRange) {}
            fn create_root_signature(
                &self,
                _desc: &RootSignatureDesc<'_>,
            ) -> GpuResult<RootSignatureId> {
                Ok(RootSignatureId::new(1, 0))
            }
            fn destroy_root_signature(&self, _signature: RootSignatureId) {}
            fn create_graphics_pipeline(
                &self,
                _desc: &GraphicsPipelineDesc<'_>,
            ) -> GpuResult<GraphicsPipelineId> {
                Ok(GraphicsPipelineId::new(1, 0))
            }
            fn destroy_graphics_pipeline(&self, _pipeline: GraphicsPipelineId) {}
            fn create_compute_pipeline(
                &self,
                _desc: &ComputePipelineDesc<'_>,
            ) -> GpuResult<ComputePipelineId> {
                Ok(ComputePipelineId::new(1, 0))
            }
            fn destroy_compute_pipeline(&self, _pipeline: ComputePipelineId) {}
            fn create_command_list(&self, _kind: CommandListKind) -> GpuResult<CommandListId> {
                Ok(CommandListId::new(1, 0))
            }
            fn destroy_command_list(&self, _list: CommandListId) {}
            fn begin_command_list(&self, _list: CommandListId) -> GpuResult<()> {
                Ok(())
            }
            fn end_command_list(&self, _list: CommandListId) -> GpuResult<()> {
                Ok(())
            }
            fn reset_command_list(&self, _list: CommandListId) -> GpuResult<()> {
                Ok(())
            }
            fn barriers(&self, _list: CommandListId, _barriers: &[Barrier]) -> GpuResult<()> {
                Ok(())
            }
            fn copy_buffer(&self, _list: CommandListId, _copy: &BufferCopy) -> GpuResult<()> {
                Ok(())
            }
            fn copy_texture(&self, _list: CommandListId, _copy: &TextureCopy) -> GpuResult<()> {
                Ok(())
            }
            fn copy_buffer_to_texture(
                &self,
                _list: CommandListId,
                _copy: &BufferTextureCopy,
            ) -> GpuResult<()> {
                Ok(())
            }
            fn copy_texture_to_buffer(
                &self,
                _list: CommandListId,
                _copy: &BufferTextureCopy,
            ) -> GpuResult<()> {
                Ok(())
            }
            fn clear_render_target(
                &self,
                _list: CommandListId,
                _view: TextureViewId,
                _color: [f32; 4],
            ) -> GpuResult<()> {
                Ok(())
            }
            fn clear_depth_stencil(
                &self,
                _list: CommandListId,
                _view: TextureViewId,
                _depth: f32,
                _stencil: u8,
            ) -> GpuResult<()> {
                Ok(())
            }
            fn begin_render_pass(
                &self,
                _list: CommandListId,
                _desc: &RenderPassDesc<'_>,
            ) -> GpuResult<()> {
                Ok(())
            }
            fn end_render_pass(&self, _list: CommandListId) -> GpuResult<()> {
                Ok(())
            }
            fn set_viewports(
                &self,
                _list: CommandListId,
                _viewports: &[Viewport],
            ) -> GpuResult<()> {
                Ok(())
            }
            fn set_scissors(
                &self,
                _list: CommandListId,
                _scissors: &[ScissorRect],
            ) -> GpuResult<()> {
                Ok(())
            }
            fn bind_graphics_pipeline(
                &self,
                _list: CommandListId,
                _pipeline: GraphicsPipelineId,
            ) -> GpuResult<()> {
                Ok(())
            }
            fn bind_compute_pipeline(
                &self,
                _list: CommandListId,
                _pipeline: ComputePipelineId,
            ) -> GpuResult<()> {
                Ok(())
            }
            fn set_root_constants(
                &self,
                _list: CommandListId,
                _constants: RootConstants<'_>,
            ) -> GpuResult<()> {
                Ok(())
            }
            fn set_root_descriptor(
                &self,
                _list: CommandListId,
                _descriptor: RootDescriptor,
            ) -> GpuResult<()> {
                Ok(())
            }
            fn set_descriptor_table(
                &self,
                _list: CommandListId,
                _table: DescriptorTable<'_>,
            ) -> GpuResult<()> {
                Ok(())
            }
            fn set_vertex_buffers(
                &self,
                _list: CommandListId,
                _first_slot: u32,
                _views: &[VertexBufferView],
            ) -> GpuResult<()> {
                Ok(())
            }
            fn set_index_buffer(
                &self,
                _list: CommandListId,
                _view: IndexBufferView,
            ) -> GpuResult<()> {
                Ok(())
            }
            fn draw(&self, _list: CommandListId, _args: DrawArgs) -> GpuResult<()> {
                Ok(())
            }
            fn draw_indexed(&self, _list: CommandListId, _args: DrawIndexedArgs) -> GpuResult<()> {
                Ok(())
            }
            fn dispatch(&self, _list: CommandListId, _args: DispatchArgs) -> GpuResult<()> {
                Ok(())
            }
            fn create_fence(&self, _initial_value: u64) -> GpuResult<FenceId> {
                Ok(FenceId::new(1, 0))
            }
            fn destroy_fence(&self, _fence: FenceId) {}
            fn fence_value(&self, _fence: FenceId) -> GpuResult<u64> {
                Ok(0)
            }
            fn submit(&self, _desc: &SubmitDesc<'_>) -> GpuResult<()> {
                Ok(())
            }
            fn wait_fence(
                &self,
                _fence: FenceId,
                _value: u64,
                _timeout_ns: Option<u64>,
            ) -> GpuResult<()> {
                Ok(())
            }
            fn wait_idle(&self) -> GpuResult<()> {
                self.wait_idle_calls.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            fn create_swapchain(&self, _desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
                Ok(SwapchainId::new(1, 0))
            }
            fn destroy_swapchain(&self, _swapchain: SwapchainId) {}
            fn swapchain_info(&self, _swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
                Err(GpuError::InvalidHandle)
            }
            fn acquire_next_image(
                &self,
                _swapchain: SwapchainId,
                _timeout_ns: Option<u64>,
            ) -> GpuResult<AcquiredImage> {
                Err(GpuError::InvalidHandle)
            }
            fn present(
                &self,
                _swapchain: SwapchainId,
                _image: AcquiredImage,
            ) -> GpuResult<PresentResult> {
                Ok(PresentResult {
                    out_of_date: false,
                    suboptimal: false,
                })
            }
            fn resize_swapchain(
                &self,
                _swapchain: SwapchainId,
                _width: u32,
                _height: u32,
            ) -> GpuResult<SwapchainInfo> {
                Err(GpuError::InvalidHandle)
            }
        }

        let _trace_lock = TRACE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        static DETACH_CALLED: AtomicBool = AtomicBool::new(false);
        DETACH_CALLED.store(false, Ordering::SeqCst);

        let tmp = std::env::temp_dir().join(format!(
            "nyxia-boot-probe-fault-test-{}",
            std::process::id()
        ));
        let src_dir = tmp.join("src");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&src_dir).unwrap();

        // Companion DLL whose DllMain(DLL_PROCESS_DETACH) sets DETACH_CALLED.
        let mut dll = build_synthetic_pe(true, &["probe_noop"], &[], &[], 0);
        dll[0x98 + 24..0x98 + 32].copy_from_slice(&0x0000_0002_2010_0000u64.to_le_bytes());
        let detach_ptr = (&raw const DETACH_CALLED) as u64;
        let mut dll_code = Vec::new();
        dll_code.extend_from_slice(&[0x85, 0xD2, 0x75, 0x0D, 0x48, 0xB8]);
        dll_code.extend_from_slice(&detach_ptr.to_le_bytes());
        dll_code.extend_from_slice(&[0xC6, 0x00, 0x01, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);
        dll[0x200..0x200 + dll_code.len()].copy_from_slice(&dll_code);

        // EXE that imports probe_dep.dll!probe_noop and KERNEL32.dll!GetModuleHandleW,
        // calls GetModuleHandleW(NULL), and then executes INT 3 (0xCC).
        let mut exe = build_synthetic_pe(
            false,
            &[],
            &[
                ("probe_dep.dll", &["probe_noop"]),
                ("KERNEL32.dll", &["GetModuleHandleW"]),
            ],
            &[],
            1,
        );
        exe[0x98 + 24..0x98 + 32].copy_from_slice(&0x0000_0002_2000_0000u64.to_le_bytes());
        let imp_dd_off = 0x98 + 112 + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
        let desc_rva = u32::from_le_bytes(exe[imp_dd_off..imp_dd_off + 4].try_into().unwrap());
        // Descriptor 1 (KERNEL32.dll) sits 20 bytes after descriptor 0 (probe_dep.dll).
        let k32_desc_off = 0x400 + (desc_rva - 0x2000) as usize + 20;
        let k32_iat_rva = u32::from_le_bytes(
            exe[k32_desc_off + 16..k32_desc_off + 20]
                .try_into()
                .unwrap(),
        );
        let disp = (k32_iat_rva as i32) - 0x100C;
        exe[0x200..0x208].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28, 0x31, 0xC9, 0xFF, 0x15]);
        exe[0x208..0x20C].copy_from_slice(&disp.to_le_bytes());
        // Restore rsp before INT 3 so Win64 leaf-unwind reaches the Rust landing pad cleanly.
        exe[0x20C..0x210].copy_from_slice(&[0x48, 0x83, 0xC4, 0x28]);
        exe[0x210] = 0xCC; // int 3

        std::fs::write(src_dir.join("probe_dep.dll"), &dll).unwrap();
        std::fs::write(src_dir.join("fault_app.exe"), &exe).unwrap();
        let szvd_path = tmp.join("fault_probe.szvd");
        SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

        let summary_path = tmp.join("fault_summary.json");
        let dump_path = tmp.join("frame0.png");

        let wait_idle_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let mock_host: Arc<dyn HostGpu> = Arc::new(MockBootHost {
            adapter: AdapterInfo::new("Synthetic Fault Test Adapter", 0x1002, 0x73DF, Api::Vulkan),
            features: Features::default(),
            device_info: DeviceInfo {
                api_version: (1, 3),
                driver_version: (1, 0),
                unified_memory: false,
                memory_budget: 1024 * 1024,
            },
            wait_idle_calls: Arc::clone(&wait_idle_calls),
            dropped: Arc::clone(&dropped),
        });

        let frame_sink = Arc::new(FrameSink::new());
        frame_sink.enable_first_frame_capture();
        frame_sink.publish(PresentedFrame {
            width: 2,
            height: 2,
            rgba8: vec![
                255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255,
            ],
            frame_index: 0,
            elapsed_ms: 1.0,
        });

        let opts = BootProbeCliOptions {
            path: &szvd_path,
            entry: Some("fault_app.exe"),
            stage: BootStage::Entry,
            timeout_ms: 2000,
            device: None,
            validation: false,
            trace_hle: true,
            verbosity: BootVerbosity::Normal,
            summary_json: Some(&summary_path),
            d3d12_trace_enabled: false,
            dump_first_frame: Some(&dump_path),
            dump_first_nonblack_frame: None,
            dump_last_frame: None,
            dump_frame_at: &[],
            pipeline_cache: None,
            shader_cache: None,
        };
        let mut captured = Vec::<u8>::new();
        let err = run_boot_probe_cli_inner(
            &opts,
            &mut captured,
            Some(Arc::clone(&mock_host)),
            Some(frame_sink),
        )
        .expect_err("FAULTED boot probe must return non-zero CLI error");
        assert!(err.to_string().contains("0x80000003"), "{err:#}");

        let report = String::from_utf8(captured).unwrap();
        assert!(report.contains("Status: FAULTED"), "{report}");
        assert!(report.contains("EXCEPTION_BREAKPOINT"), "{report}");
        assert!(report.contains("0x80000003"), "{report}");
        assert!(report.contains("Recent HLE Calls:"), "{report}");
        assert!(report.contains("GetModuleHandleW("), "{report}");
        assert!(report.contains("Thread Summary:"), "{report}");
        assert!(report.contains("First Frame Dump: SAVED"), "{report}");

        let raw_json = std::fs::read_to_string(&summary_path).unwrap();
        let summary: serde_json::Value = serde_json::from_str(&raw_json).unwrap();
        assert_eq!(summary["schema_version"], 1);
        assert_eq!(summary["stage"], "entry");
        assert_eq!(summary["status"], "FAULTED");
        assert!(summary["exit_code"].is_null());
        assert_eq!(summary["entry"], "fault_app.exe");
        assert!(summary["faults"]["guest_faults"].as_u64().unwrap() >= 1);
        assert!(summary["faults"]["guest_breakpoints"].as_u64().unwrap() >= 1);
        assert!(summary["frames_presented"].as_u64().unwrap() >= 1);
        assert_eq!(summary["first_frame_dumped"], true);
        assert_eq!(summary["first_frame_dimensions"], serde_json::json!([2, 2]));
        assert_eq!(summary["first_nonblack_frame_dumped"], false);
        assert!(summary["first_nonblack_frame_dimensions"].is_null());
        assert!(summary["first_nonblack_frame_index"].is_null());
        for key in [
            "successful_compute_psos",
            "successful_graphics_psos",
            "compute_dispatches",
            "draw_calls",
            "command_list_submissions",
            "completed_gpu_submissions",
            "presented_frames",
            "draw_calls_attempted",
            "draw_calls_rejected",
            "compute_dispatches_attempted",
            "compute_dispatches_rejected",
            "execute_indirect_calls",
            "render_target_clears",
            "cmdlist_close_errors",
            "cmdlist_reset_errors",
        ] {
            assert!(summary["gpu_milestones"][key].is_u64(), "missing {key}");
        }
        assert!(summary["host_resources"].is_object());
        for key in [
            "command_lists",
            "buffers",
            "textures",
            "texture_views",
            "graphics_pipelines",
            "compute_pipelines",
            "heaps",
            "descriptor_heaps",
            "fences",
            "root_signatures",
        ] {
            for field in ["live", "peak", "created", "destroyed"] {
                assert!(
                    summary["host_resources"][key][field].is_u64(),
                    "missing host_resources.{key}.{field}"
                );
            }
        }
        for byte_key in [
            "live_buffer_bytes",
            "peak_buffer_bytes",
            "live_texture_estimated_bytes",
            "peak_texture_estimated_bytes",
            "live_heap_bytes",
            "peak_heap_bytes",
        ] {
            assert!(
                summary["host_resources"][byte_key].is_u64(),
                "missing host_resources.{byte_key}"
            );
        }
        for key in [
            "strict_ok",
            "approx_fallback_ok",
            "bvh_stub_fallback_ok",
            "approx_and_bvh_stub_ok",
        ] {
            assert!(
                summary["fssm_shader_compilation"][key].is_u64(),
                "missing fssm_shader_compilation.{key}"
            );
        }
        assert!(!raw_json.contains(&tmp.to_string_lossy().to_string()));
        assert!(!raw_json.contains("0x0000"));

        let png_bytes = std::fs::read(&dump_path).unwrap();
        let decoded = image::load_from_memory_with_format(&png_bytes, image::ImageFormat::Png)
            .expect("valid PNG")
            .to_rgba8();
        assert_eq!(decoded.dimensions(), (2, 2));

        assert!(!DETACH_CALLED.load(Ordering::SeqCst));
        assert_eq!(wait_idle_calls.load(Ordering::Relaxed), 1);

        // Combined test: pass both --dump-first-frame and --dump-first-nonblack-frame with
        // frame 0 (transparent black), frame 1 (opaque black), and frame 2 (non-black).
        let dump_f0_both = tmp.join("both_frame0.png");
        let dump_nb_both = tmp.join("both_nonblack.png");
        let summary_both_path = tmp.join("both_summary.json");
        let frame_sink_both = Arc::new(FrameSink::new());
        frame_sink_both.enable_first_frame_capture();
        frame_sink_both.enable_first_nonblack_frame_capture();
        let black_rgba = vec![0u8; 16];
        let opaque_black_rgba = [0, 0, 0, 255].repeat(4);
        let color_rgba = vec![0, 0, 0, 255, 0, 0, 0, 255, 12, 34, 56, 255, 0, 0, 0, 255];
        frame_sink_both.publish(PresentedFrame {
            width: 2,
            height: 2,
            rgba8: black_rgba.clone(),
            frame_index: 0,
            elapsed_ms: 1.0,
        });
        frame_sink_both.publish(PresentedFrame {
            width: 2,
            height: 2,
            rgba8: opaque_black_rgba,
            frame_index: 1,
            elapsed_ms: 16.0,
        });
        frame_sink_both.publish(PresentedFrame {
            width: 2,
            height: 2,
            rgba8: color_rgba.clone(),
            frame_index: 2,
            elapsed_ms: 32.0,
        });
        let opts_both = BootProbeCliOptions {
            path: &szvd_path,
            entry: Some("fault_app.exe"),
            stage: BootStage::Entry,
            timeout_ms: 2000,
            device: None,
            validation: false,
            trace_hle: true,
            verbosity: BootVerbosity::Verbose,
            summary_json: Some(&summary_both_path),
            d3d12_trace_enabled: false,
            dump_first_frame: Some(&dump_f0_both),
            dump_first_nonblack_frame: Some(&dump_nb_both),
            dump_last_frame: None,
            dump_frame_at: &[],
            pipeline_cache: Some(&tmp.join("probe_cache_path_must_not_leak.bin")),
            shader_cache: Some(&tmp.join("probe_shader_cache_path_must_not_leak.spvcache")),
        };
        let mut captured_both = Vec::<u8>::new();
        let err_both = run_boot_probe_cli_inner(
            &opts_both,
            &mut captured_both,
            Some(mock_host),
            Some(frame_sink_both),
        )
        .expect_err("FAULTED boot probe must return non-zero CLI error");
        assert!(err_both.to_string().contains("0x80000003"), "{err_both:#}");
        let report_both = String::from_utf8(captured_both).unwrap();
        assert!(
            report_both.contains("First Frame Dump: SAVED"),
            "{report_both}"
        );
        assert!(
            report_both.contains("First Non-Black Frame Dump: SAVED (2x2, frame_index=2,"),
            "{report_both}"
        );
        let summary_both: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&summary_both_path).unwrap()).unwrap();
        assert_eq!(summary_both["first_frame_dumped"], true);
        assert_eq!(
            summary_both["first_frame_dimensions"],
            serde_json::json!([2, 2])
        );
        assert_eq!(summary_both["first_nonblack_frame_dumped"], true);
        assert_eq!(
            summary_both["first_nonblack_frame_dimensions"],
            serde_json::json!([2, 2])
        );
        assert_eq!(summary_both["first_nonblack_frame_index"], 2);
        let f0_img = image::load_from_memory_with_format(
            &std::fs::read(&dump_f0_both).unwrap(),
            image::ImageFormat::Png,
        )
        .unwrap()
        .to_rgba8();
        assert_eq!(f0_img.as_raw(), &black_rgba);
        let nb_img = image::load_from_memory_with_format(
            &std::fs::read(&dump_nb_both).unwrap(),
            image::ImageFormat::Png,
        )
        .unwrap()
        .to_rgba8();
        assert_eq!(nb_img.as_raw(), &color_rgba);
        assert!(!DETACH_CALLED.load(Ordering::SeqCst));
        assert_eq!(wait_idle_calls.load(Ordering::Relaxed), 2);
        assert!(dropped.load(Ordering::Acquire));
        assert!(!report_both.contains("probe_cache_path_must_not_leak"));
        assert!(
            !std::fs::read_to_string(&summary_both_path)
                .unwrap()
                .contains("probe_cache_path_must_not_leak")
        );

        // Verify SessionHostShutdownGuard revokes/quiesces SessionHostGpu BEFORE saving the
        // pipeline cache, is idempotent, and also saves on Drop.
        {
            use std::sync::atomic::AtomicUsize;

            let guard_wait_idle = Arc::new(AtomicUsize::new(0));
            let guard_dropped = Arc::new(AtomicBool::new(false));
            let guard_host: Arc<dyn HostGpu> = Arc::new(MockBootHost {
                adapter: AdapterInfo::new("Guard Cache Adapter", 0x1002, 0x73DF, Api::Vulkan),
                features: Features::default(),
                device_info: DeviceInfo {
                    api_version: (1, 3),
                    driver_version: (1, 0),
                    unified_memory: false,
                    memory_budget: 1024 * 1024,
                },
                wait_idle_calls: Arc::clone(&guard_wait_idle),
                dropped: Arc::clone(&guard_dropped),
            });
            let save_calls = Arc::new(AtomicUsize::new(0));
            let cache_path = tmp.join("guard_shutdown_cache.bin");
            let wait_in_saver = Arc::clone(&guard_wait_idle);
            let save_calls_bg = Arc::clone(&save_calls);
            let saver = PipelineCacheSaver::with_fetcher(
                cache_path.clone(),
                move || {
                    assert_eq!(wait_in_saver.load(Ordering::SeqCst), 1);
                    save_calls_bg.fetch_add(1, Ordering::SeqCst);
                    Ok(b"guard-shutdown-bytes".to_vec())
                },
                |_| {},
            );
            let mut guard = SessionHostShutdownGuard {
                host: Some(Arc::new(SessionHostGpu::new(guard_host))),
                pipeline_cache_saver: Some(saver),
                shader_cache_saver: None,
                shader_cache_out: None,
                quiesce: true,
            };
            guard.shutdown_now(true);
            guard.shutdown_now(true);
            drop(guard);
            assert_eq!(guard_wait_idle.load(Ordering::SeqCst), 1);
            assert_eq!(save_calls.load(Ordering::SeqCst), 1);
            assert!(guard_dropped.load(Ordering::Acquire));
            assert_eq!(
                crate::pipeline_cache::load_pipeline_cache_bytes(&cache_path),
                Ok(b"guard-shutdown-bytes".to_vec())
            );

            let drop_wait_idle = Arc::new(AtomicUsize::new(0));
            let drop_dropped = Arc::new(AtomicBool::new(false));
            let drop_host: Arc<dyn HostGpu> = Arc::new(MockBootHost {
                adapter: AdapterInfo::new("Guard Drop Adapter", 0x1002, 0x73DF, Api::Vulkan),
                features: Features::default(),
                device_info: DeviceInfo {
                    api_version: (1, 3),
                    driver_version: (1, 0),
                    unified_memory: false,
                    memory_budget: 1024 * 1024,
                },
                wait_idle_calls: Arc::clone(&drop_wait_idle),
                dropped: Arc::clone(&drop_dropped),
            });
            let drop_save_calls = Arc::new(AtomicUsize::new(0));
            let drop_cache_path = tmp.join("guard_drop_cache.bin");
            let drop_wait_in_saver = Arc::clone(&drop_wait_idle);
            let drop_save_bg = Arc::clone(&drop_save_calls);
            let drop_saver = PipelineCacheSaver::with_fetcher(
                drop_cache_path.clone(),
                move || {
                    assert_eq!(drop_wait_in_saver.load(Ordering::SeqCst), 0);
                    drop_save_bg.fetch_add(1, Ordering::SeqCst);
                    Ok(b"guard-drop-bytes".to_vec())
                },
                |_| {},
            );
            {
                let _guard = SessionHostShutdownGuard {
                    host: Some(Arc::new(SessionHostGpu::new(drop_host))),
                    pipeline_cache_saver: Some(drop_saver),
                    shader_cache_saver: None,
                    shader_cache_out: None,
                    quiesce: false,
                };
            }
            assert_eq!(drop_save_calls.load(Ordering::SeqCst), 1);
            assert!(drop_dropped.load(Ordering::Acquire));
            assert_eq!(
                crate::pipeline_cache::load_pipeline_cache_bytes(&drop_cache_path),
                Ok(b"guard-drop-bytes".to_vec())
            );
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn host_resources_and_fssm_telemetry_guards_and_delta_conversion() {
        use gantry_host_api::command::CommandListKind;
        use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};

        // `fssm_summary_delta` computes exact deltas and saturates cleanly.
        let before = nyxia_d3d12::FssmEmitCounters {
            strict_ok: 10,
            approx_fallback_ok: 5,
            bvh_stub_fallback_ok: 2,
            approx_and_bvh_stub_ok: 1,
        };
        let after = nyxia_d3d12::FssmEmitCounters {
            strict_ok: 14,
            approx_fallback_ok: 7,
            bvh_stub_fallback_ok: 1,
            approx_and_bvh_stub_ok: 4,
        };
        assert_eq!(
            fssm_summary_delta(after, before),
            FssmShaderCompilationSummary {
                strict_ok: 4,
                approx_fallback_ok: 2,
                bvh_stub_fallback_ok: 0,
                approx_and_bvh_stub_ok: 3,
            }
        );

        // `HostResourcesSnapshotGuard` yields `None` in CPU-only mode.
        let mut cpu_out = None;
        {
            let mut guard = HostResourcesSnapshotGuard {
                host: None,
                out: &mut cpu_out,
                finalized: false,
            };
            assert_eq!(guard.finalize(), None);
        }
        assert_eq!(cpu_out, None);

        // Populated mode captures live/peak/bytes even after `shutdown()`.
        struct MiniHost {
            adapter: gantry_host_api::device::AdapterInfo,
            features: gantry_host_api::device::Features,
            device_info: gantry_host_api::device::DeviceInfo,
        }
        impl HostGpu for MiniHost {
            fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
                &self.adapter
            }
            fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
                self.device_info
            }
            fn features(&self) -> &gantry_host_api::device::Features {
                &self.features
            }
            fn create_buffer(
                &self,
                _desc: &BufferDesc,
            ) -> gantry_host_api::GpuResult<gantry_host_api::BufferId> {
                Ok(gantry_host_api::BufferId::new(1, 0))
            }
            fn destroy_buffer(&self, _buffer: gantry_host_api::BufferId) {}
            fn buffer_desc(
                &self,
                _buffer: gantry_host_api::BufferId,
            ) -> gantry_host_api::GpuResult<BufferDesc> {
                Err(gantry_host_api::GpuError::InvalidHandle)
            }
            fn buffer_address(
                &self,
                _buffer: gantry_host_api::BufferId,
            ) -> gantry_host_api::GpuResult<gantry_host_api::resource::GpuAddress> {
                Ok(0x1000)
            }
            fn map_buffer(
                &self,
                _buffer: gantry_host_api::BufferId,
                _offset: u64,
                _size: u64,
            ) -> gantry_host_api::GpuResult<gantry_host_api::MappedRange<'_>> {
                Err(gantry_host_api::GpuError::Unsupported("unused"))
            }
            fn unmap_buffer(&self, _range: gantry_host_api::MappedRange<'_>) {}
            fn create_texture(
                &self,
                _desc: &gantry_host_api::resource::TextureDesc,
            ) -> gantry_host_api::GpuResult<gantry_host_api::TextureId> {
                Err(gantry_host_api::GpuError::Unsupported("unused"))
            }
            fn destroy_texture(&self, _texture: gantry_host_api::TextureId) {}
            fn texture_desc(
                &self,
                _texture: gantry_host_api::TextureId,
            ) -> gantry_host_api::GpuResult<gantry_host_api::resource::TextureDesc> {
                Err(gantry_host_api::GpuError::InvalidHandle)
            }
            fn create_texture_view(
                &self,
                _desc: &gantry_host_api::resource::TextureViewDesc,
            ) -> gantry_host_api::GpuResult<gantry_host_api::TextureViewId> {
                Err(gantry_host_api::GpuError::Unsupported("unused"))
            }
            fn destroy_texture_view(&self, _view: gantry_host_api::TextureViewId) {}
            fn create_descriptor_heap(
                &self,
                _desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
            ) -> gantry_host_api::GpuResult<gantry_host_api::DescriptorHeapId> {
                Err(gantry_host_api::GpuError::Unsupported("unused"))
            }
            fn destroy_descriptor_heap(&self, _heap: gantry_host_api::DescriptorHeapId) {}
            fn write_descriptors(
                &self,
                _heap: gantry_host_api::DescriptorHeapId,
                _first: u32,
                _descriptors: &[gantry_host_api::descriptor::Descriptor],
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn copy_descriptors(
                &self,
                _copies: &[gantry_host_api::descriptor::DescriptorCopy],
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn descriptors_written(&self, _range: gantry_host_api::descriptor::DescriptorRange) {}
            fn create_root_signature(
                &self,
                _desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
            ) -> gantry_host_api::GpuResult<gantry_host_api::RootSignatureId> {
                Err(gantry_host_api::GpuError::Unsupported("unused"))
            }
            fn destroy_root_signature(&self, _signature: gantry_host_api::RootSignatureId) {}
            fn create_graphics_pipeline(
                &self,
                _desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
            ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
                Err(gantry_host_api::GpuError::Unsupported("unused"))
            }
            fn destroy_graphics_pipeline(&self, _pipeline: gantry_host_api::GraphicsPipelineId) {}
            fn create_compute_pipeline(
                &self,
                _desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
            ) -> gantry_host_api::GpuResult<gantry_host_api::ComputePipelineId> {
                Err(gantry_host_api::GpuError::Unsupported("unused"))
            }
            fn destroy_compute_pipeline(&self, _pipeline: gantry_host_api::ComputePipelineId) {}
            fn create_command_list(
                &self,
                _kind: CommandListKind,
            ) -> gantry_host_api::GpuResult<gantry_host_api::CommandListId> {
                Ok(gantry_host_api::CommandListId::new(1, 0))
            }
            fn destroy_command_list(&self, _list: gantry_host_api::CommandListId) {}
            fn begin_command_list(
                &self,
                _list: gantry_host_api::CommandListId,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn end_command_list(
                &self,
                _list: gantry_host_api::CommandListId,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn reset_command_list(
                &self,
                _list: gantry_host_api::CommandListId,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn barriers(
                &self,
                _list: gantry_host_api::CommandListId,
                _barriers: &[gantry_host_api::command::Barrier],
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn copy_buffer(
                &self,
                _list: gantry_host_api::CommandListId,
                _copy: &gantry_host_api::command::BufferCopy,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn copy_texture(
                &self,
                _list: gantry_host_api::CommandListId,
                _copy: &gantry_host_api::command::TextureCopy,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn copy_buffer_to_texture(
                &self,
                _list: gantry_host_api::CommandListId,
                _copy: &gantry_host_api::command::BufferTextureCopy,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn copy_texture_to_buffer(
                &self,
                _list: gantry_host_api::CommandListId,
                _copy: &gantry_host_api::command::BufferTextureCopy,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn clear_render_target(
                &self,
                _list: gantry_host_api::CommandListId,
                _view: gantry_host_api::TextureViewId,
                _color: [f32; 4],
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn clear_depth_stencil(
                &self,
                _list: gantry_host_api::CommandListId,
                _view: gantry_host_api::TextureViewId,
                _depth: f32,
                _stencil: u8,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn begin_render_pass(
                &self,
                _list: gantry_host_api::CommandListId,
                _desc: &gantry_host_api::command::RenderPassDesc<'_>,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn end_render_pass(
                &self,
                _list: gantry_host_api::CommandListId,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn set_viewports(
                &self,
                _list: gantry_host_api::CommandListId,
                _viewports: &[gantry_host_api::command::Viewport],
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn set_scissors(
                &self,
                _list: gantry_host_api::CommandListId,
                _scissors: &[gantry_host_api::command::ScissorRect],
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn bind_graphics_pipeline(
                &self,
                _list: gantry_host_api::CommandListId,
                _pipeline: gantry_host_api::GraphicsPipelineId,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn bind_compute_pipeline(
                &self,
                _list: gantry_host_api::CommandListId,
                _pipeline: gantry_host_api::ComputePipelineId,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn set_root_constants(
                &self,
                _list: gantry_host_api::CommandListId,
                _constants: gantry_host_api::command::RootConstants<'_>,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn set_root_descriptor(
                &self,
                _list: gantry_host_api::CommandListId,
                _descriptor: gantry_host_api::command::RootDescriptor,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn set_descriptor_table(
                &self,
                _list: gantry_host_api::CommandListId,
                _table: gantry_host_api::command::DescriptorTable<'_>,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn set_vertex_buffers(
                &self,
                _list: gantry_host_api::CommandListId,
                _first_slot: u32,
                _views: &[gantry_host_api::command::VertexBufferView],
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn set_index_buffer(
                &self,
                _list: gantry_host_api::CommandListId,
                _view: gantry_host_api::command::IndexBufferView,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn draw(
                &self,
                _list: gantry_host_api::CommandListId,
                _args: gantry_host_api::command::DrawArgs,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn draw_indexed(
                &self,
                _list: gantry_host_api::CommandListId,
                _args: gantry_host_api::command::DrawIndexedArgs,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn dispatch(
                &self,
                _list: gantry_host_api::CommandListId,
                _args: gantry_host_api::command::DispatchArgs,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn create_fence(
                &self,
                _initial_value: u64,
            ) -> gantry_host_api::GpuResult<gantry_host_api::FenceId> {
                Err(gantry_host_api::GpuError::Unsupported("unused"))
            }
            fn destroy_fence(&self, _fence: gantry_host_api::FenceId) {}
            fn fence_value(
                &self,
                _fence: gantry_host_api::FenceId,
            ) -> gantry_host_api::GpuResult<u64> {
                Ok(0)
            }
            fn submit(
                &self,
                _desc: &gantry_host_api::command::SubmitDesc<'_>,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn wait_fence(
                &self,
                _fence: gantry_host_api::FenceId,
                _value: u64,
                _timeout_ns: Option<u64>,
            ) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn wait_idle(&self) -> gantry_host_api::GpuResult<()> {
                Ok(())
            }
            fn create_swapchain(
                &self,
                _desc: &gantry_host_api::swapchain::SwapchainDesc,
            ) -> gantry_host_api::GpuResult<gantry_host_api::SwapchainId> {
                Err(gantry_host_api::GpuError::Unsupported("unused"))
            }
            fn destroy_swapchain(&self, _swapchain: gantry_host_api::SwapchainId) {}
            fn swapchain_info(
                &self,
                _swapchain: gantry_host_api::SwapchainId,
            ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
                Err(gantry_host_api::GpuError::InvalidHandle)
            }
            fn acquire_next_image(
                &self,
                _swapchain: gantry_host_api::SwapchainId,
                _timeout_ns: Option<u64>,
            ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::AcquiredImage> {
                Err(gantry_host_api::GpuError::InvalidHandle)
            }
            fn present(
                &self,
                _swapchain: gantry_host_api::SwapchainId,
                _image: gantry_host_api::swapchain::AcquiredImage,
            ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::PresentResult> {
                Ok(gantry_host_api::swapchain::PresentResult {
                    out_of_date: false,
                    suboptimal: false,
                })
            }
            fn resize_swapchain(
                &self,
                _swapchain: gantry_host_api::SwapchainId,
                _width: u32,
                _height: u32,
            ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
                Err(gantry_host_api::GpuError::InvalidHandle)
            }
        }
        let session = Arc::new(SessionHostGpu::new(Arc::new(MiniHost {
            adapter: gantry_host_api::device::AdapterInfo::new(
                "Telemetry Test Adapter",
                0x1002,
                0x73DF,
                gantry_host_api::device::Api::Vulkan,
            ),
            features: gantry_host_api::device::Features::default(),
            device_info: gantry_host_api::device::DeviceInfo {
                api_version: (1, 3),
                driver_version: (1, 0),
                unified_memory: false,
                memory_budget: 1024 * 1024,
            },
        })));
        let buf = session
            .create_buffer(&BufferDesc {
                size: 4096,
                usage: BufferUsage::default(),
                memory: MemoryClass::Device,
                initial_state: ResourceState::Common,
            })
            .unwrap();
        let cl = session
            .create_command_list(CommandListKind::Graphics)
            .unwrap();
        session.destroy_buffer(buf);
        session.shutdown();
        let _ = cl;

        let mut gpu_out = None;
        {
            let mut guard = HostResourcesSnapshotGuard {
                host: Some(session),
                out: &mut gpu_out,
                finalized: false,
            };
            let _ = guard.finalize();
        }
        let summary = gpu_out.expect("host_resources populated");
        assert_eq!(
            summary.buffers,
            ResourceCounterSummary {
                live: 0,
                peak: 1,
                created: 1,
                destroyed: 1,
            }
        );
        assert_eq!(summary.live_buffer_bytes, 0);
        assert_eq!(summary.peak_buffer_bytes, 4096);
        assert_eq!(
            summary.command_lists,
            ResourceCounterSummary {
                live: 1,
                peak: 1,
                created: 1,
                destroyed: 0,
            }
        );
    }

    #[test]
    fn os_dirty_page_tracker_tracks_and_resets_dirty_pages() {
        use nyxia_d3d12::exports::{DirtyPagePoll, DirtyPageTracker};

        let tracker = OsDirtyPageTracker::default_platform();
        let Some(mem) = tracker.allocate_watched(64 * 1024) else {
            // Non-Windows backends may return Unsupported; fallback path stays sound.
            return;
        };
        let base = mem.base_addr();
        let page = mem.page_size();
        assert!(mem.capacity() >= 64 * 1024);
        assert_eq!(mem.poll_dirty_pages(true), DirtyPagePoll::Pages(Vec::new()));

        unsafe {
            let slice = std::slice::from_raw_parts_mut(base as *mut u8, 64 * 1024);
            slice[2 * page] = 0xAA;
            slice[7 * page] = 0xBB;
        }
        match mem.poll_dirty_pages(true) {
            DirtyPagePoll::Pages(mut addrs) => {
                addrs.sort_unstable();
                assert_eq!(addrs, vec![base + 2 * page, base + 7 * page]);
            }
            DirtyPagePoll::Overflow => panic!("unexpected dirty page overflow"),
        }
        // Subsequent poll after reset=true must be clean.
        assert_eq!(mem.poll_dirty_pages(true), DirtyPagePoll::Pages(Vec::new()));
    }

    #[test]
    #[ignore = "synthetic 64 MiB upload flush benchmark; run in --release with --ignored --nocapture"]
    fn bench_upload_flush_dirty_range_64mib() {
        use gantry_host_api::mock::MockHost;
        use gantry_host_api::resource::{
            BufferDesc, BufferUsage, MemoryClass, ResourceState as GpuResourceState,
        };
        use nyxia_d3d12::resource::{ResourceHandle, UploadTracker, new_resource};
        use nyxia_d3d12::types::{
            D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
        };

        const BUF_SIZE: usize = 64 * 1024 * 1024;
        const SUBMITS: usize = 200;
        let workloads: &[(usize, &str)] = &[
            (0, "0B"),
            (4 * 1024, "4KiB"),
            (1024 * 1024, "1MiB"),
            (BUF_SIZE, "64MiB"),
        ];

        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let dirty_tracker = OsDirtyPageTracker::default_platform();
        let upload_tracker = UploadTracker::with_dirty_page_tracker(Some(dirty_tracker));

        let buf_id = host
            .create_buffer(
                &BufferDesc::new(
                    BUF_SIZE as u64,
                    BufferUsage {
                        constant: true,
                        ..BufferUsage::default()
                    },
                )
                .in_memory(MemoryClass::Upload)
                .starting_in(GpuResourceState::Common),
            )
            .expect("create 64 MiB upload buffer");
        let rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: BUF_SIZE as u64,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: 0,
        };
        let res = new_resource(
            Arc::clone(&host),
            ResourceHandle::Buffer(buf_id),
            rd,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Upload,
            0x1000,
            &upload_tracker,
        );
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut ptr) },
            nyxia_d3d12::com::S_OK
        );
        let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u8>(), BUF_SIZE) };
        // Pre-fault backing pages before timing.
        slice.fill(0);
        upload_tracker.flush_all_mapped().expect("warmup flush");

        println!(
            "workload,mode,submits,upload_flush_bytes,upload_flush_us,skipped_clean,wall_ms,submits_per_sec"
        );
        for &(dirty_bytes, label) in workloads {
            for &(force_full, mode) in &[(true, "before_full_flush"), (false, "after_dirty_range")]
            {
                upload_tracker.set_force_full_flush(force_full);
                // Clear dirty bits prior to timing window.
                upload_tracker.flush_all_mapped().expect("mode warmup");
                let before = nyxia_d3d12::trace::snapshot_upload_flush_stats();
                let t0 = std::time::Instant::now();
                for i in 0..SUBMITS {
                    if dirty_bytes > 0 {
                        let pat = ((i as u8).wrapping_mul(31)).wrapping_add(1);
                        if dirty_bytes == BUF_SIZE {
                            slice.fill(pat);
                        } else {
                            // Touch the first byte of each 4 KiB page in [0..dirty_bytes).
                            slice[..dirty_bytes].fill(pat);
                        }
                    }
                    upload_tracker.flush_all_mapped().expect("flush");
                }
                let wall = t0.elapsed();
                let delta =
                    nyxia_d3d12::trace::snapshot_upload_flush_stats().saturating_sub(before);
                let wall_ms = wall.as_secs_f64() * 1000.0;
                let sps = (SUBMITS as f64) / wall.as_secs_f64().max(1e-9);
                println!(
                    "{label},{mode},{SUBMITS},{},{},{},{wall_ms:.2},{sps:.1}",
                    delta.upload_flush_bytes,
                    delta.upload_flush_us,
                    delta.upload_flush_skipped_clean
                );
                if dirty_bytes > 0 {
                    let expected = (((SUBMITS - 1) as u8).wrapping_mul(31)).wrapping_add(1);
                    let mut mapped = host.map_buffer(buf_id, 0, dirty_bytes as u64).unwrap();
                    let mut verify = vec![0u8; dirty_bytes.min(4096)];
                    mapped.read(0, &mut verify).unwrap();
                    host.unmap_buffer(mapped);
                    assert!(verify.iter().all(|&b| b == expected));
                }
            }
        }
    }
}
