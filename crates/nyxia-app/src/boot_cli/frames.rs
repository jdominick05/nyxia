//! Frame-dump outcome types, PNG serialization helpers, and background dumpers.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::boot_summary::{FrameAtDumpSummary, write_bytes_atomic};
use anyhow::Result;
use nyxia_d3d12::{FrameSink, PresentedFrame};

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
pub(super) fn sanitize_dump_error_for(err: &anyhow::Error, flag: &str) -> String {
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
pub(super) fn sanitize_dump_error(err: &anyhow::Error) -> String {
    sanitize_dump_error_for(err, "--dump-first-frame")
}

pub(super) fn format_first_frame_dump_line(outcome: &FirstFrameDumpOutcome) -> String {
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

pub(super) fn format_first_nonblack_frame_dump_line(
    outcome: &FirstNonBlackFrameDumpOutcome,
) -> String {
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

pub(super) fn format_last_frame_dump_line(outcome: &LateFrameDumpOutcome) -> String {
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

pub(super) fn format_frame_at_dump_lines(outcome: &LateFrameDumpOutcome) -> String {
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
    pub(super) worker: Option<std::thread::JoinHandle<()>>,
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

pub(super) struct DumpFinalizeGuard<'a> {
    pub(super) dumper: Option<FirstFrameDumper>,
    pub(super) nonblack_dumper: Option<FirstNonBlackFrameDumper>,
    pub(super) late_dumper: Option<LateFrameDumper>,
    pub(super) frame_sink: Option<Arc<FrameSink>>,
    pub(super) outcome: &'a mut FirstFrameDumpOutcome,
    pub(super) nonblack_outcome: &'a mut FirstNonBlackFrameDumpOutcome,
    pub(super) late_outcome: &'a mut LateFrameDumpOutcome,
    pub(super) finalized: bool,
}

impl DumpFinalizeGuard<'_> {
    pub(super) fn finalize(&mut self) {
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
