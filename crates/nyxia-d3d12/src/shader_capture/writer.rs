//! The capture sink: a bounded queue into one background writer thread, with a second lane for
//! refused inputs that is written first and never dropped.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{RecvTimeoutError, SyncSender, sync_channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use gantry_host_api::pipeline::ShaderStage;

use super::record::{
    self, Capture, CapturePipelineKind, InputRecord, MAX_SHADER_BYTES, OPTIONS_LEN, PipelineRecord,
    RefusalRecord, StatsRecord,
};
use crate::root_sig::NyrsRootSignature;
use crate::shader::{ShaderCacheKey, ShaderCompileOptions, stage_key};

/// Default ceiling for the total size of a capture directory.
pub const SHADER_CAPTURE_MAX_DISK_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const MAX_QUEUED_BYTES: usize = 256 * 1024 * 1024;
/// Memory is bounded by the byte budget; this only bounds the bookkeeping of a burst.
const MAX_QUEUED_MESSAGES: usize = 64 * 1024;
/// Upper bound on the dropped keys listed in one statistics record.
pub(super) const MAX_LISTED_DROPS: usize = 16 * 1024;
const IDLE_STATS_INTERVAL: Duration = Duration::from_secs(1);
/// A final wait gives up after this long without the writer finishing anything.
const FLUSH_STALL_TIMEOUT: Duration = Duration::from_secs(60);
const FLUSH_PROGRESS_INTERVAL: Duration = Duration::from_secs(5);
/// Shortest time between two statistics records written before the end.
const STATS_INTERVAL: Duration = Duration::from_secs(5);

/// Bounds of one capture.
#[derive(Clone, Copy, Debug)]
pub struct ShaderCaptureLimits {
    /// Ceiling for the total size of the capture directory, earlier segments included.
    pub max_disk_bytes: u64,
    /// Shader bytes that may wait for the writer.
    pub max_queued_bytes: usize,
    /// How long [`ShaderCapture::flush`] waits while the writer makes no progress.
    pub flush_stall_timeout: Duration,
}

impl Default for ShaderCaptureLimits {
    fn default() -> Self {
        Self {
            max_disk_bytes: SHADER_CAPTURE_MAX_DISK_BYTES,
            max_queued_bytes: MAX_QUEUED_BYTES,
            flush_stall_timeout: FLUSH_STALL_TIMEOUT,
        }
    }
}

/// Why a capture directory was refused.
#[derive(Debug, thiserror::Error)]
pub enum ShaderCaptureError {
    /// Captured shaders are title data and must stay outside every repository.
    #[error("the capture directory is inside a git working tree")]
    InsideGitTree,
    /// The directory could not be created or resolved.
    #[error("the capture directory cannot be used: {0}")]
    Io(#[from] io::Error),
}

/// Why one translation request has no usable result.
#[derive(Clone, Debug)]
pub(crate) struct Refusal {
    pub(crate) over_budget: bool,
    pub(crate) words: u64,
    pub(crate) reason: String,
}

/// Point-in-time counters of a capture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderCaptureSummary {
    /// Translation requests seen by this process.
    pub requests: u64,
    /// Inputs written by this process.
    pub captured: u64,
    /// Requests for an input that was already captured.
    pub duplicates: u64,
    /// Pipelines written by this process.
    pub pipelines: u64,
    /// Requests dropped because the queue was full or the input was too large.
    pub dropped_queue: u64,
    /// Pipeline records dropped at the queue limit; their untranslated shaders may be missing.
    pub dropped_pipelines: u64,
    /// Records dropped at the disk limit.
    pub dropped_disk_limit: u64,
    /// Failed writes.
    pub write_errors: u64,
    /// Distinct inputs that were dropped and not captured by a later request.
    pub inputs_missing: u64,
    /// Refusals written: inputs without a usable translation.
    pub refused: u64,
    /// Distinct inputs in the directory, earlier launches included.
    pub unique_inputs: u64,
    /// Refused inputs in the directory whose shader bytes are there too.
    pub refused_with_bytes: u64,
    /// Pipelines dropped at the queue limit and not written by a later attempt.
    pub pipelines_missing: u64,
    /// Pipelines and refusals whose bytes are not on disk. After [`ShaderCapture::flush`] this
    /// is checked against the files themselves.
    pub records_without_bytes: u64,
    /// Size of the directory.
    pub bytes_on_disk: u64,
    /// Messages still waiting for the writer.
    pub queued_messages: u64,
    /// Shader bytes still waiting for the writer.
    pub queued_bytes: u64,
    /// The last [`ShaderCapture::flush`] gave up before the writer finished.
    pub flush_timed_out: bool,
}

impl ShaderCaptureSummary {
    /// Shaders that should be on disk and are not.
    #[must_use]
    pub fn missing_bytes(&self) -> u64 {
        self.inputs_missing + self.pipelines_missing + self.records_without_bytes
    }

    /// Everything dropped or failed, whether or not a later attempt made up for it.
    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.dropped_queue + self.dropped_pipelines + self.dropped_disk_limit + self.write_errors
    }

    /// Whether everything this process saw is on disk now, whatever was dropped on the way.
    /// Meaningful after a flush.
    #[must_use]
    pub fn complete(&self) -> bool {
        !self.flush_timed_out && self.missing_bytes() == 0
    }
}

impl std::fmt::Display for ShaderCaptureSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "requests={} unique_inputs={} refused_with_bytes={} missing_bytes={} dropped={} \
             bytes_on_disk={} (captured={} refused={} duplicates={} pipelines={} \
             dropped_queue={} dropped_pipelines={} dropped_disk_limit={} write_errors={} \
             inputs_missing={} pipelines_missing={} records_without_bytes={} queued_messages={} \
             queued_bytes={})",
            self.requests,
            self.unique_inputs,
            self.refused_with_bytes,
            self.missing_bytes(),
            self.dropped(),
            self.bytes_on_disk,
            self.captured,
            self.refused,
            self.duplicates,
            self.pipelines,
            self.dropped_queue,
            self.dropped_pipelines,
            self.dropped_disk_limit,
            self.write_errors,
            self.inputs_missing,
            self.pipelines_missing,
            self.records_without_bytes,
            self.queued_messages,
            self.queued_bytes,
        )
    }
}

/// In-process identity of a request, cheap to build on a guest or render thread.
type SeenKey = ([u8; 32], u8, u64, [u8; OPTIONS_LEN]);

#[derive(Default)]
struct Queue {
    /// Refused inputs: written before anything else, never dropped.
    priority: VecDeque<Message>,
    normal: VecDeque<Message>,
    closed: bool,
}

#[derive(Default)]
struct Shared {
    queue: Mutex<Queue>,
    ready: Condvar,
    seen: Mutex<HashSet<SeenKey>>,
    seen_refusals: Mutex<HashSet<SeenKey>>,
    seen_pipelines: Mutex<HashSet<[u8; 32]>>,
    seen_blobs: Mutex<HashSet<[u8; 32]>>,
    missing: Mutex<HashSet<([u8; 32], u8)>>,
    /// Pipeline records dropped before they reached the writer.
    missing_pipelines: Mutex<HashSet<[u8; 32]>>,
    queued_bytes: AtomicUsize,
    captured: AtomicU64,
    duplicates: AtomicU64,
    pipelines: AtomicU64,
    dropped_queue: AtomicU64,
    dropped_pipelines: AtomicU64,
    dropped_disk: AtomicU64,
    write_errors: AtomicU64,
    refused: AtomicU64,
    requests: AtomicU64,
    /// Gauges kept by the writer.
    unique_inputs: AtomicU64,
    refused_with_bytes: AtomicU64,
    records_without_bytes: AtomicU64,
    bytes_on_disk: AtomicU64,
    /// Messages the writer has finished, to tell a slow final wait from a stuck one.
    processed: AtomicU64,
    /// Holds the writer still, to test a stuck one.
    #[cfg(test)]
    paused: std::sync::atomic::AtomicBool,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

impl Shared {
    fn summary(&self) -> ShaderCaptureSummary {
        let queued_messages = {
            let queue = lock(&self.queue);
            (queue.priority.len() + queue.normal.len()) as u64
        };
        ShaderCaptureSummary {
            requests: self.requests.load(Ordering::Relaxed),
            unique_inputs: self.unique_inputs.load(Ordering::Relaxed),
            refused_with_bytes: self.refused_with_bytes.load(Ordering::Relaxed),
            records_without_bytes: self.records_without_bytes.load(Ordering::Relaxed),
            bytes_on_disk: self.bytes_on_disk.load(Ordering::Relaxed),
            queued_messages,
            queued_bytes: self.queued_bytes.load(Ordering::Relaxed) as u64,
            flush_timed_out: false,
            captured: self.captured.load(Ordering::Relaxed),
            duplicates: self.duplicates.load(Ordering::Relaxed),
            pipelines: self.pipelines.load(Ordering::Relaxed),
            dropped_queue: self.dropped_queue.load(Ordering::Relaxed),
            dropped_pipelines: self.dropped_pipelines.load(Ordering::Relaxed),
            dropped_disk_limit: self.dropped_disk.load(Ordering::Relaxed),
            write_errors: self.write_errors.load(Ordering::Relaxed),
            inputs_missing: lock(&self.missing).len() as u64,
            pipelines_missing: lock(&self.missing_pipelines).len() as u64,
            refused: self.refused.load(Ordering::Relaxed),
        }
    }

    /// Queue `message` behind the others; `false` when the queue is full.
    fn push(&self, message: Message) -> bool {
        let mut queue = lock(&self.queue);
        if queue.normal.len() >= MAX_QUEUED_MESSAGES {
            return false;
        }
        queue.normal.push_back(message);
        drop(queue);
        self.ready.notify_one();
        true
    }

    fn push_priority(&self, message: Message) {
        lock(&self.queue).priority.push_back(message);
        self.ready.notify_one();
    }

    /// The next message, refusals first. `None` after an idle interval or once closed and empty.
    fn pop(&self) -> Result<Option<Message>, Closed> {
        let mut queue = lock(&self.queue);
        loop {
            #[cfg(test)]
            if self.paused.load(Ordering::Acquire) && !queue.closed {
                queue = self
                    .ready
                    .wait_timeout(queue, Duration::from_millis(5))
                    .unwrap_or_else(|p| p.into_inner())
                    .0;
                continue;
            }
            if let Some(message) = queue.priority.pop_front() {
                return Ok(Some(message));
            }
            if let Some(message) = queue.normal.pop_front() {
                return Ok(Some(message));
            }
            if queue.closed {
                return Err(Closed);
            }
            let (next, timeout) = self
                .ready
                .wait_timeout(queue, IDLE_STATS_INTERVAL)
                .unwrap_or_else(|p| p.into_inner());
            queue = next;
            if timeout.timed_out() && queue.priority.is_empty() && queue.normal.is_empty() {
                return Ok(None);
            }
        }
    }

    /// Forget a request that was not stored, so a later one tries again.
    fn drop_input(&self, key: &SeenKey, counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
        lock(&self.seen).remove(key);
        lock(&self.missing).insert((key.0, key.1));
    }
}

struct Closed;

enum Message {
    Input {
        key: SeenKey,
        record: InputRecord,
        bytes: Vec<u8>,
    },
    Refusal {
        key: SeenKey,
        record: InputRecord,
        bytes: Vec<u8>,
        refusal: Refusal,
    },
    Pipeline {
        record: PipelineRecord,
        blobs: Vec<([u8; 32], Vec<u8>)>,
    },
    Flush(SyncSender<()>),
}

fn seen_key(
    cache_key: &ShaderCacheKey,
    options: &ShaderCompileOptions,
    max_words: usize,
) -> SeenKey {
    (
        cache_key.0,
        cache_key.1,
        max_words as u64,
        record::encode_options(options),
    )
}

fn input_record(
    cache_key: &ShaderCacheKey,
    stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
    options: &ShaderCompileOptions,
    max_words: usize,
) -> InputRecord {
    InputRecord {
        // The writer hashes the bytes, off the requesting thread.
        blob: [0; 32],
        cache_digest: cache_key.0,
        stage,
        env_force_bvh_stub: crate::nobc_fssm::fssm_force_bvh_stub_enabled(),
        max_words: max_words as u64,
        options: *options,
        root_sig: root_sig.map(NyrsRootSignature::encode),
    }
}

/// An open capture directory. Requests never block: they are queued for a writer thread and
/// counted as dropped when the queue is full. Refused inputs are the exception: they are written
/// first and ignore both the queue and the disk limit.
pub struct ShaderCapture {
    shared: Arc<Shared>,
    max_queued_bytes: usize,
    flush_stall_timeout: Duration,
}

impl Drop for ShaderCapture {
    fn drop(&mut self) {
        lock(&self.shared.queue).closed = true;
        self.shared.ready.notify_all();
    }
}

fn in_git_tree(path: &Path) -> bool {
    path.ancestors()
        .any(|a| a.join(".git").exists() || a.file_name().is_some_and(|name| name == ".git"))
}

/// Refuse a directory inside a git working tree: before anything is created, looking at the
/// nearest existing ancestor, and again on the canonical path of the created directory, which is
/// the one returned.
fn resolve_capture_dir(dir: &Path) -> Result<PathBuf, ShaderCaptureError> {
    let absolute = std::path::absolute(dir)?;
    let mut existing = absolute.as_path();
    while !existing.exists() {
        match existing.parent() {
            Some(parent) => existing = parent,
            None => break,
        }
    }
    // `..` after a missing component could step into a tree the first check never saw.
    let climbs = absolute
        .strip_prefix(existing)
        .is_ok_and(|rest| rest.components().any(|c| c.as_os_str() == ".."));
    if in_git_tree(&fs::canonicalize(existing)?) || climbs {
        return Err(ShaderCaptureError::InsideGitTree);
    }
    fs::create_dir_all(&absolute)?;
    let canonical = fs::canonicalize(&absolute)?;
    if in_git_tree(&canonical) {
        return Err(ShaderCaptureError::InsideGitTree);
    }
    Ok(canonical)
}

impl ShaderCapture {
    /// Open (creating if needed) the private capture directory `dir`.
    pub fn open(dir: &Path, limits: ShaderCaptureLimits) -> Result<Arc<Self>, ShaderCaptureError> {
        let dir = resolve_capture_dir(dir)?;
        let shared = Arc::new(Shared::default());
        let writer_shared = Arc::clone(&shared);
        std::thread::Builder::new()
            .name("nyxia-shader-capture".to_string())
            .spawn(move || Writer::new(dir, limits, writer_shared).run())?;
        Ok(Arc::new(Self {
            shared,
            max_queued_bytes: limits.max_queued_bytes,
            flush_stall_timeout: limits.flush_stall_timeout,
        }))
    }

    /// Record one translation request. Called for hits and misses alike, before translation.
    pub(crate) fn record_input(
        &self,
        cache_key: &ShaderCacheKey,
        bytes: &[u8],
        stage: ShaderStage,
        root_sig: Option<&NyrsRootSignature>,
        options: &ShaderCompileOptions,
        max_words: usize,
    ) {
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::DiagCapture);
        self.shared.requests.fetch_add(1, Ordering::Relaxed);
        let key = seen_key(cache_key, options, max_words);
        if !lock(&self.shared.seen).insert(key) {
            self.shared.duplicates.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let len = bytes.len();
        let queued = self.shared.queued_bytes.fetch_add(len, Ordering::AcqRel);
        // One input larger than the whole budget still passes through an empty queue.
        let fits =
            len <= MAX_SHADER_BYTES && (queued == 0 || queued + len <= self.max_queued_bytes);
        if !fits
            || !self.shared.push(Message::Input {
                key,
                record: input_record(cache_key, stage, root_sig, options, max_words),
                bytes: bytes.to_vec(),
            })
        {
            self.shared.queued_bytes.fetch_sub(len, Ordering::AcqRel);
            self.shared.drop_input(&key, &self.shared.dropped_queue);
        }
    }

    /// Whether [`record_refusal`](Self::record_refusal) already has this request.
    pub(crate) fn knows_refusal(
        &self,
        cache_key: &ShaderCacheKey,
        options: &ShaderCompileOptions,
        max_words: usize,
    ) -> bool {
        lock(&self.shared.seen_refusals).contains(&seen_key(cache_key, options, max_words))
    }

    /// Record that a request has no usable translation, with its input. Never dropped.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_refusal(
        &self,
        cache_key: &ShaderCacheKey,
        bytes: &[u8],
        stage: ShaderStage,
        root_sig: Option<&NyrsRootSignature>,
        options: &ShaderCompileOptions,
        max_words: usize,
        refusal: Refusal,
    ) {
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::DiagCapture);
        let key = seen_key(cache_key, options, max_words);
        if !lock(&self.shared.seen_refusals).insert(key) {
            return;
        }
        if bytes.len() > MAX_SHADER_BYTES {
            self.shared.drop_input(&key, &self.shared.dropped_queue);
            return;
        }
        self.shared.push_priority(Message::Refusal {
            key,
            record: input_record(cache_key, stage, root_sig, options, max_words),
            bytes: bytes.to_vec(),
            refusal,
        });
    }

    /// Record the shaders and root signature of one guest pipeline as it is created, so shaders
    /// that are never translated are captured too.
    pub(crate) fn record_pipeline(
        &self,
        kind: CapturePipelineKind,
        root_sig: &NyrsRootSignature,
        stages: &[(ShaderStage, &[u8])],
    ) {
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::DiagCapture);
        let digests: Vec<(ShaderStage, [u8; 32])> = stages
            .iter()
            .map(|&(stage, bytes)| (stage, *blake3::hash(bytes).as_bytes()))
            .collect();
        let record = PipelineRecord {
            kind,
            root_sig: root_sig.encode(),
            stages: digests,
        };
        let id = record.id();
        if !lock(&self.shared.seen_pipelines).insert(id) {
            return;
        }
        let mut blobs = Vec::new();
        let mut len = 0;
        for (&(_, bytes), &(_, digest)) in stages.iter().zip(&record.stages) {
            if bytes.len() <= MAX_SHADER_BYTES && lock(&self.shared.seen_blobs).insert(digest) {
                len += bytes.len();
                blobs.push((digest, bytes.to_vec()));
            }
        }
        let queued = self.shared.queued_bytes.fetch_add(len, Ordering::AcqRel);
        let fits = queued == 0 || queued + len <= self.max_queued_bytes;
        let digests: Vec<[u8; 32]> = blobs.iter().map(|(digest, _)| *digest).collect();
        if !fits || !self.shared.push(Message::Pipeline { record, blobs }) {
            self.shared.queued_bytes.fetch_sub(len, Ordering::AcqRel);
            self.shared
                .dropped_pipelines
                .fetch_add(1, Ordering::Relaxed);
            lock(&self.shared.missing_pipelines).insert(id);
            lock(&self.shared.seen_pipelines).remove(&id);
            let mut seen = lock(&self.shared.seen_blobs);
            for digest in digests {
                seen.remove(&digest);
            }
        }
    }

    /// Current counters.
    #[must_use]
    pub fn summary(&self) -> ShaderCaptureSummary {
        self.shared.summary()
    }

    /// Wait until everything queued so far is on disk, then check the files. Blocks for as long
    /// as the writer makes progress; for teardown only. A summary with `flush_timed_out` set
    /// says what was still queued.
    pub fn flush(&self) -> ShaderCaptureSummary {
        let (done, wait) = sync_channel(1);
        // Not subject to the queue limit, and behind everything queued so far.
        lock(&self.shared.queue)
            .normal
            .push_back(Message::Flush(done));
        self.shared.ready.notify_one();

        let step = FLUSH_PROGRESS_INTERVAL.min(self.flush_stall_timeout);
        let mut processed = self.shared.processed.load(Ordering::Relaxed);
        let mut stalled = Duration::ZERO;
        let mut reported = Instant::now();
        let timed_out = loop {
            match wait.recv_timeout(step) {
                Ok(()) => break false,
                Err(RecvTimeoutError::Disconnected) => break true,
                Err(RecvTimeoutError::Timeout) => {}
            }
            let now = self.shared.processed.load(Ordering::Relaxed);
            stalled = if now == processed {
                stalled + step
            } else {
                Duration::ZERO
            };
            processed = now;
            if stalled >= self.flush_stall_timeout {
                break true;
            }
            if reported.elapsed() >= FLUSH_PROGRESS_INTERVAL {
                reported = Instant::now();
                let summary = self.summary();
                eprintln!(
                    "[nyxia-shader-capture] still writing: {} messages, {} MiB queued",
                    summary.queued_messages,
                    summary.queued_bytes / (1024 * 1024)
                );
            }
        };
        ShaderCaptureSummary {
            flush_timed_out: timed_out,
            ..self.summary()
        }
    }

    /// Hold the writer still, or let it run again.
    #[cfg(test)]
    pub(super) fn pause(&self, paused: bool) {
        self.shared.paused.store(paused, Ordering::Release);
        self.shared.ready.notify_all();
    }
}

struct Segment {
    file: File,
    len: u64,
}

/// A refusal whose write failed, kept to be tried again.
struct FailedRefusal {
    key: SeenKey,
    record: InputRecord,
    bytes: Vec<u8>,
    refusal: Refusal,
}

struct Writer {
    dir: PathBuf,
    max_disk_bytes: u64,
    shared: Arc<Shared>,
    segment: Option<Segment>,
    disk_bytes: u64,
    disk_limit_reported: bool,
    blobs: HashSet<[u8; 32]>,
    inputs: HashSet<[u8; 32]>,
    refusals: HashSet<[u8; 32]>,
    /// Counters in the last progress line.
    reported: (u64, u64, u64, u64),
    pipelines: HashSet<[u8; 32]>,
    /// Pipelines not written because a shader of theirs is not on disk (yet).
    pending_pipelines: BTreeMap<[u8; 32], PipelineRecord>,
    failed_refusals: Vec<FailedRefusal>,
    /// Records in the files whose shader bytes are not there, at the last check.
    dangling: u64,
    written_stats: StatsRecord,
    stats_written_at: Option<Instant>,
}

impl Writer {
    fn new(dir: PathBuf, limits: ShaderCaptureLimits, shared: Arc<Shared>) -> Self {
        Self {
            dir,
            max_disk_bytes: limits.max_disk_bytes,
            shared,
            segment: None,
            disk_bytes: 0,
            disk_limit_reported: false,
            blobs: HashSet::new(),
            inputs: HashSet::new(),
            refusals: HashSet::new(),
            reported: (0, 0, 0, 0),
            pipelines: HashSet::new(),
            pending_pipelines: BTreeMap::new(),
            failed_refusals: Vec::new(),
            dangling: 0,
            written_stats: StatsRecord::default(),
            stats_written_at: None,
        }
    }

    /// Learn what earlier processes captured, so a warm launch writes nothing again.
    fn load_existing(&mut self) {
        let Ok(capture) = Capture::read(&self.dir) else {
            return;
        };
        self.disk_bytes = capture.total_bytes;
        self.dangling = records_without_bytes(&capture);
        self.blobs.extend(capture.blobs.keys().copied());
        lock(&self.shared.seen_blobs).extend(self.blobs.iter().copied());
        {
            // Only complete pipelines: the others are recorded again.
            let mut seen_pipelines = lock(&self.shared.seen_pipelines);
            for (id, record) in &capture.pipelines {
                if record.stages.iter().all(|(_, b)| self.blobs.contains(b)) {
                    self.pipelines.insert(*id);
                    seen_pipelines.insert(*id);
                    lock(&self.shared.missing_pipelines).remove(id);
                }
            }
        }
        let mut seen_refusals = lock(&self.shared.seen_refusals);
        let mut seen = lock(&self.shared.seen);
        for (id, input) in &capture.inputs {
            let record = &input.record;
            if !self.blobs.contains(&record.blob) {
                continue;
            }
            self.inputs.insert(*id);
            let key = (
                record.cache_digest,
                stage_key(record.stage),
                record.max_words,
                record::encode_options(&record.options),
            );
            seen.insert(key);
            if capture.refusals.contains_key(id) {
                self.refusals.insert(*id);
                seen_refusals.insert(key);
            }
        }
    }

    fn run(mut self) {
        self.load_existing();
        self.publish();
        loop {
            let message = self.shared.pop();
            match message {
                Ok(Some(Message::Input { key, record, bytes })) => {
                    let len = bytes.len();
                    self.write_input(key, record, &bytes, Limit::Disk);
                    self.shared.queued_bytes.fetch_sub(len, Ordering::AcqRel);
                }
                Ok(Some(Message::Refusal {
                    key,
                    record,
                    bytes,
                    refusal,
                })) => self.write_refusal(FailedRefusal {
                    key,
                    record,
                    bytes,
                    refusal,
                }),
                Ok(Some(Message::Pipeline { record, blobs })) => {
                    let len: usize = blobs.iter().map(|(_, bytes)| bytes.len()).sum();
                    self.write_pipeline(record, &blobs);
                    self.shared.queued_bytes.fetch_sub(len, Ordering::AcqRel);
                }
                Ok(Some(Message::Flush(done))) => {
                    self.finish();
                    let _ = done.send(());
                }
                // A launch that is killed never reaches the final summary.
                Ok(None) => {
                    self.retry_failed();
                    self.publish();
                    self.report_progress();
                }
                Err(Closed) => break,
            }
            self.write_stats(false);
            self.publish();
            self.shared.processed.fetch_add(1, Ordering::Relaxed);
        }
        self.finish();
    }

    /// Retry what failed, make the segment durable and check the directory itself: every
    /// pipeline and refusal on disk must have its shader bytes there.
    fn finish(&mut self) {
        self.retry_failed();
        self.write_stats(true);
        if let Some(segment) = &self.segment {
            let _ = segment.file.sync_data();
        }
        match Capture::read(&self.dir) {
            Ok(capture) => {
                self.disk_bytes = capture.total_bytes;
                self.dangling = records_without_bytes(&capture);
            }
            // Nothing can be vouched for.
            Err(_) => {
                self.dangling = (self.pipelines.len() + self.refusals.len()).max(1) as u64;
            }
        }
        self.publish();
    }

    /// Update the gauges the summary reads.
    fn publish(&self) {
        let shared = &self.shared;
        shared
            .unique_inputs
            .store(self.inputs.len() as u64, Ordering::Relaxed);
        shared
            .refused_with_bytes
            .store(self.refusals.len() as u64, Ordering::Relaxed);
        let unwritten = (self.pending_pipelines.len() + self.failed_refusals.len()) as u64;
        shared
            .records_without_bytes
            .store(unwritten + self.dangling, Ordering::Relaxed);
        shared
            .bytes_on_disk
            .store(self.disk_bytes, Ordering::Relaxed);
    }

    fn retry_failed(&mut self) {
        for failed in std::mem::take(&mut self.failed_refusals) {
            self.write_refusal(failed);
        }
        let pending: Vec<[u8; 32]> = self.pending_pipelines.keys().copied().collect();
        for id in pending {
            let _ = self.complete_pipeline(id);
        }
    }

    /// Print the counters once the queue has gone idle after they changed.
    fn report_progress(&mut self) {
        let summary = self.shared.summary();
        let changed = (
            summary.captured,
            summary.refused,
            summary.pipelines,
            summary.missing_bytes(),
        );
        if changed != self.reported {
            self.reported = changed;
            eprintln!("[nyxia-shader-capture] {summary}");
        }
    }

    fn open_segment(&mut self) -> io::Result<()> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let name = format!(
            "capture-{nanos:032x}-{}-{}.{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
            record::FILE_EXTENSION,
        );
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(self.dir.join(name))?;
        let header = record::encode_file_header(
            &crate::shader_disk_cache::SHADER_CACHE_TRANSLATOR_FINGERPRINT,
            gfx10_spv::SPIRV_COMPILER_EPOCH,
            gfx10_spv::SPIRV_BVH_EPOCH,
        );
        file.write_all(&header)?;
        self.disk_bytes += header.len() as u64;
        self.segment = Some(Segment {
            file,
            len: header.len() as u64,
        });
        Ok(())
    }

    fn append(&mut self, framed: &[u8]) -> io::Result<()> {
        if self.segment.is_none() {
            self.open_segment()?;
        }
        let Some(segment) = self.segment.as_mut() else {
            return Err(io::ErrorKind::NotFound.into());
        };
        if let Err(err) = segment.file.write_all(framed) {
            // Records after a torn one would be unreadable: cut it off, or leave this segment
            // to the reader and start another.
            let rolled_back = segment.file.set_len(segment.len).is_ok()
                && io::Seek::seek(&mut segment.file, io::SeekFrom::Start(segment.len)).is_ok();
            if !rolled_back {
                self.segment = None;
            }
            return Err(err);
        }
        segment.len += framed.len() as u64;
        self.disk_bytes += framed.len() as u64;
        Ok(())
    }

    /// Append `framed`, within the disk limit unless it belongs to a refusal.
    fn append_limited(&mut self, framed: &[u8], limit: Limit) -> Result<(), Loss> {
        if limit == Limit::Disk
            && self.disk_bytes.saturating_add(framed.len() as u64) > self.max_disk_bytes
        {
            if !self.disk_limit_reported {
                self.disk_limit_reported = true;
                eprintln!(
                    "[nyxia-shader-capture] disk limit of {} MiB reached; new inputs are dropped \
                     and counted",
                    self.max_disk_bytes / (1024 * 1024)
                );
            }
            return Err(Loss::DiskLimit);
        }
        self.append(framed).map_err(|_| {
            if self.shared.write_errors.load(Ordering::Relaxed) == 0 {
                eprintln!("[nyxia-shader-capture] warning: write failed; it is counted");
            }
            Loss::WriteError
        })
    }

    fn write_blob(&mut self, digest: [u8; 32], bytes: &[u8], limit: Limit) -> Result<(), Loss> {
        if !self.blobs.contains(&digest) {
            let payload = record::encode_blob(&digest, bytes).map_err(|_| Loss::WriteError)?;
            self.append_limited(&record::frame_record(record::KIND_BLOB, &payload), limit)?;
            self.blobs.insert(digest);
        }
        Ok(())
    }

    fn count_loss(&self, key: &SeenKey, loss: &Loss) {
        let counter = match loss {
            Loss::DiskLimit => &self.shared.dropped_disk,
            Loss::WriteError => &self.shared.write_errors,
        };
        self.shared.drop_input(key, counter);
    }

    /// Write the input and its shader bytes. Returns its identity when it is on disk.
    fn write_input(
        &mut self,
        key: SeenKey,
        mut record: InputRecord,
        bytes: &[u8],
        limit: Limit,
    ) -> Option<[u8; 32]> {
        record.blob = *blake3::hash(bytes).as_bytes();
        let id = record.id();
        if self.inputs.contains(&id) {
            if limit == Limit::Disk {
                self.shared.duplicates.fetch_add(1, Ordering::Relaxed);
            }
            lock(&self.shared.missing).remove(&(key.0, key.1));
            return Some(id);
        }
        let result = self.write_blob(record.blob, bytes, limit).and_then(|()| {
            self.append_limited(
                &record::frame_record(record::KIND_INPUT, &record.encode()),
                limit,
            )
        });
        match result {
            Ok(()) => {
                self.inputs.insert(id);
                self.shared.captured.fetch_add(1, Ordering::Relaxed);
                lock(&self.shared.missing).remove(&(key.0, key.1));
                Some(id)
            }
            Err(loss) => {
                self.count_loss(&key, &loss);
                None
            }
        }
    }

    /// Write a refusal with its input. A failure releases the shared mark and is retried here:
    /// the translator may never be asked about this shader again.
    fn write_refusal(&mut self, failed: FailedRefusal) {
        let FailedRefusal {
            key,
            record,
            bytes,
            refusal,
        } = &failed;
        let written = self
            .write_input(*key, record.clone(), bytes, Limit::None)
            .is_some_and(|input| {
                if self.refusals.contains(&input) {
                    return true;
                }
                let payload = RefusalRecord {
                    input,
                    over_budget: refusal.over_budget,
                    words: refusal.words,
                    reason: refusal.reason.clone(),
                }
                .encode();
                let framed = record::frame_record(record::KIND_REFUSAL, &payload);
                match self.append_limited(&framed, Limit::None) {
                    Ok(()) => {
                        self.refusals.insert(input);
                        self.shared.refused.fetch_add(1, Ordering::Relaxed);
                        true
                    }
                    Err(loss) => {
                        self.count_loss(key, &loss);
                        false
                    }
                }
            });
        if written {
            lock(&self.shared.seen_refusals).insert(*key);
        } else {
            lock(&self.shared.seen_refusals).remove(key);
            if !self.failed_refusals.iter().any(|f| f.key == *key) {
                self.failed_refusals.push(failed);
            }
        }
    }

    fn write_pipeline(&mut self, record: PipelineRecord, blobs: &[([u8; 32], Vec<u8>)]) {
        let id = record.id();
        let mut lost = None;
        for (digest, bytes) in blobs {
            if let Err(loss) = self.write_blob(*digest, bytes, Limit::Disk) {
                // Let a later pipeline or input carry these bytes again.
                lock(&self.shared.seen_blobs).remove(digest);
                lost = Some(loss);
            }
        }
        // From here the writer accounts for it, as pending or written.
        lock(&self.shared.missing_pipelines).remove(&id);
        if self.pipelines.contains(&id) {
            return;
        }
        self.pending_pipelines.insert(id, record);
        if let Err(loss) = self.complete_pipeline(id) {
            lost = Some(loss);
        }
        if self.pending_pipelines.contains_key(&id) {
            lock(&self.shared.seen_pipelines).remove(&id);
        }
        match lost {
            Some(Loss::DiskLimit) => {
                self.shared.dropped_disk.fetch_add(1, Ordering::Relaxed);
            }
            Some(Loss::WriteError) => {
                self.shared.write_errors.fetch_add(1, Ordering::Relaxed);
            }
            None => {}
        }
    }

    /// Write a pending pipeline once all of its shaders are on disk.
    fn complete_pipeline(&mut self, id: [u8; 32]) -> Result<(), Loss> {
        let Some(record) = self.pending_pipelines.get(&id) else {
            return Ok(());
        };
        if !record.stages.iter().all(|(_, b)| self.blobs.contains(b)) {
            return Ok(());
        }
        let framed = record::frame_record(record::KIND_PIPELINE, &record.encode());
        self.append_limited(&framed, Limit::Disk)?;
        self.pending_pipelines.remove(&id);
        self.pipelines.insert(id);
        lock(&self.shared.seen_pipelines).insert(id);
        self.shared.pipelines.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Persist the counters: at every flush in full, and before that at most once per
    /// [`STATS_INTERVAL`] and without the list of dropped keys, so statistics stay small whatever
    /// is lost. They may exceed the disk limit: they are how a loss stays visible.
    fn write_stats(&mut self, last: bool) {
        let summary = self.shared.summary();
        let mut stats = StatsRecord {
            captured: summary.captured,
            duplicates: summary.duplicates,
            dropped_queue: summary.dropped_queue,
            dropped_disk: summary.dropped_disk_limit,
            write_errors: summary.write_errors,
            dropped_pipelines: summary.dropped_pipelines,
            dropped_keys: Vec::new(),
        };
        let losses = |s: &StatsRecord| {
            (
                s.dropped_queue,
                s.dropped_disk,
                s.write_errors,
                s.dropped_pipelines,
            )
        };
        if last {
            stats.dropped_keys = lock(&self.shared.missing)
                .iter()
                .copied()
                .take(MAX_LISTED_DROPS)
                .collect();
            if stats == self.written_stats {
                return;
            }
        } else if losses(&stats) == losses(&self.written_stats)
            || self
                .stats_written_at
                .is_some_and(|at| at.elapsed() < STATS_INTERVAL)
        {
            return;
        }
        // A process that translated nothing leaves no segment behind.
        if self.segment.is_none() && losses(&stats) == (0, 0, 0, 0) {
            return;
        }
        let framed = record::frame_record(record::KIND_STATS, &stats.encode());
        if self.append(&framed).is_ok() {
            self.written_stats = stats;
            self.stats_written_at = Some(Instant::now());
        }
    }
}

/// Pipelines and refusals of an index whose shader bytes it does not hold.
pub(super) fn records_without_bytes(capture: &Capture) -> u64 {
    let pipelines = capture
        .pipelines
        .values()
        .filter(|p| !p.stages.iter().all(|(_, b)| capture.blobs.contains_key(b)))
        .count();
    let refusals = capture
        .refusals
        .keys()
        .filter(|input| {
            !capture
                .inputs
                .get(*input)
                .is_some_and(|i| capture.blobs.contains_key(&i.record.blob))
        })
        .count();
    (pipelines + refusals) as u64
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Limit {
    Disk,
    /// Refusals are written whatever the directory's size.
    None,
}

enum Loss {
    DiskLimit,
    WriteError,
}
