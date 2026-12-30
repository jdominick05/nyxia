//! Dependency-wave partitioning and persistent worker pool for DirectStorage `Submit`.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::gamecore::XMEM_PAGE_SIZE_DEFAULT;
use crate::gdk::S_OK;
use crate::kernel::KernelContext;

use super::abi::{
    DSTORAGE_REQUEST_DESTINATION_MEMORY, DSTORAGE_REQUEST_SOURCE_MEMORY, DStorageRequest,
};
use super::execute::{DStorageScratch, execute_request, execute_request_xbox, with_thread_scratch};
use super::queue::{
    DStorageRequestResult, FileRefGuard, QueueErrorState, QueuedRequestXbox, record_request_failure,
};
use super::telemetry::{record_bcpack_outcome, record_submit_segment_duration};

/// Maximum number of scoped worker threads spawned for a parallel `Submit` segment.
pub(super) const MAX_SUBMIT_WORKERS: usize = 12;

pub(super) enum SegmentRequest {
    Windows {
        req: DStorageRequest,
        _file_ref: Option<FileRefGuard>,
    },
    Xbox(QueuedRequestXbox),
}

// SAFETY: Every COM file object referenced by `SegmentRequest` holds an `AddRef`
// via `FileRefGuard` (released after execution completes), and `Queue::Close` /
// `Queue::Release` drain and join all in-flight batches before destroying queue
// state. Dependency-wave partitioning guarantees no two requests executing
// concurrently in the same wave write overlapping virtual/physical destinations
// or race read/write memory spans, and each worker pins tracked guest virtual
// ranges via `KernelContext::pin_virtual_range_writable` / `pin_virtual_range`
// across its slice accesses while entering the submitting `KernelContext`.
unsafe impl Send for SegmentRequest {}

pub(super) enum SegmentOutcome {
    Windows {
        hr: i32,
        cancellation_tag: u64,
    },
    Xbox {
        req: QueuedRequestXbox,
        res: DStorageRequestResult,
    },
}

// SAFETY: Moves the completed `QueuedRequestXbox` back to the submitting thread
// solely for ordered telemetry, tracing, and `record_request_failure` after all
// buffer accesses have completed and pins have been released.
unsafe impl Send for SegmentOutcome {}

pub(super) fn execute_segment_request(
    req: SegmentRequest,
    scratch: &mut DStorageScratch,
) -> SegmentOutcome {
    let _work = super::observe::observe_work();
    match req {
        SegmentRequest::Windows { req, _file_ref } => {
            let hr = execute_request(&req);
            if hr != S_OK {
                super::failures::windows(&req, hr);
            }
            drop(_file_ref);
            SegmentOutcome::Windows {
                hr,
                cancellation_tag: req.cancellation_tag,
            }
        }
        SegmentRequest::Xbox(mut req) => {
            let res = execute_request_xbox(&mut req, scratch);
            super::page_lists::note_after_write(&req);
            SegmentOutcome::Xbox { req, res }
        }
    }
}

pub(super) fn apply_segment_outcome(
    error_state: &Mutex<QueueErrorState>,
    this_addr: usize,
    ok_count: &mut usize,
    fail_count: &mut usize,
    first_hr: &mut i32,
    batch_hr: &mut i32,
    outcome: SegmentOutcome,
) {
    match outcome {
        SegmentOutcome::Windows {
            hr,
            cancellation_tag,
        } => {
            if hr == S_OK {
                *ok_count += 1;
            } else {
                *fail_count += 1;
                if *first_hr == S_OK {
                    *first_hr = hr;
                }
                if *batch_hr == S_OK {
                    *batch_hr = hr;
                }
                record_request_failure(error_state, hr, cancellation_tag);
            }
        }
        SegmentOutcome::Xbox { req, res } => {
            let bcpack_mode = req.req.options.bcpack_mode();
            if bcpack_mode != 0 {
                record_bcpack_outcome(bcpack_mode as u8, &res);
            }
            if res.hr == S_OK {
                *ok_count += 1;
            } else {
                *fail_count += 1;
                if *first_hr == S_OK {
                    *first_hr = res.hr;
                }
                if *batch_hr == S_OK {
                    *batch_hr = res.hr;
                }
                let trace_cat = if matches!(
                    res.reason,
                    "bcpack_missing_tables"
                        | "bcpack_decompress_failed"
                        | "bcpack_invalid_mode"
                        | "bcpack_combined_unsupported"
                ) {
                    crate::trace::HleTraceCategory::DStorageBcpackFailure
                } else {
                    crate::trace::HleTraceCategory::DStorageFailure
                };
                if crate::trace::should_trace_capped(trace_cat) {
                    use std::fmt::Write;
                    let opts = req.req.options;
                    let dst_phys = opts.destination_is_physical_pages();
                    let src_phys = opts.source_is_physical_pages();
                    let (dst_pfn_count, first_dst_pfn, last_dst_pfn) =
                        req.dst_pages.as_deref().map_or((0, 0, 0), |pfns| {
                            (
                                pfns.len(),
                                pfns.first().copied().unwrap_or(0),
                                pfns.last().copied().unwrap_or(0),
                            )
                        });
                    let mut msg = format!(
                        "IDStorageQueueX::RequestFailed(this={this_addr:#x}, hr={:#x}, reason={}, detail={:#x}, opts={:#x}, zlib={}, bcpack={}, dst_phys={dst_phys}, src_phys={src_phys}, dst_size={}, src_size={}, dst_page_off={:#x}, dst_pfn_count={dst_pfn_count}, first_dst_pfn={first_dst_pfn:#x}, last_dst_pfn={last_dst_pfn:#x}",
                        res.hr,
                        res.reason,
                        res.detail,
                        opts.as_u64,
                        opts.zlib_decompress(),
                        opts.bcpack_mode(),
                        req.req.destination_size,
                        req.req.source_size,
                        req.dst_page_offset,
                    );
                    if src_phys {
                        let (src_pfn_count, first_src_pfn, last_src_pfn) =
                            req.src_pages.as_deref().map_or((0, 0, 0), |pfns| {
                                (
                                    pfns.len(),
                                    pfns.first().copied().unwrap_or(0),
                                    pfns.last().copied().unwrap_or(0),
                                )
                            });
                        let _ = write!(
                            msg,
                            ", src_page_off={:#x}, src_pfn_count={src_pfn_count}, first_src_pfn={first_src_pfn:#x}, last_src_pfn={last_src_pfn:#x}",
                            req.src_page_offset,
                        );
                    }
                    let bad_pfn_idx = match res.reason {
                        "dst_invalid_pfn" => req.dst_pages.as_deref().and_then(|pfns| {
                            let start = req.dst_page_offset / XMEM_PAGE_SIZE_DEFAULT;
                            pfns.get(start..)
                                .and_then(|slice| slice.iter().position(|&p| p == res.detail))
                                .map(|i| start + i)
                        }),
                        "src_invalid_pfn" => req.src_pages.as_deref().and_then(|pfns| {
                            let start = req.src_page_offset / XMEM_PAGE_SIZE_DEFAULT;
                            pfns.get(start..)
                                .and_then(|slice| slice.iter().position(|&p| p == res.detail))
                                .map(|i| start + i)
                        }),
                        _ => None,
                    };
                    if let Some(idx) = bad_pfn_idx {
                        let _ = write!(msg, ", bad_pfn_idx={idx}");
                    }
                    msg.push(')');
                    crate::trace::record_hle_call(msg);
                }
                super::failures::xbox(&req, &res);
                record_request_failure(error_state, res.hr, req.req.cancellation_tag);
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum AccessSpan {
    /// No guest virtual/physical memory accessed by this side of the request.
    None,
    /// Virtual byte span `[start, end)` (`start < end`).
    Virtual(usize, usize),
    /// Sorted, deduplicated non-empty set of non-zero 64 KiB physical page numbers (PFNs).
    /// Disjoint PFN sets may execute concurrently with each other and with `None`, but conflict
    /// conservatively with any `Virtual` span (which may alias a PFN) and with `Conservative`.
    Physical(Vec<u64>),
    /// Conservatively conflicts with any conflicting access (zero/unvalidated physical pages
    /// or address overflow).
    Conservative,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RequestAccess {
    dst: AccessSpan,
    src: AccessSpan,
}

fn virtual_span(ptr: usize, len: usize) -> AccessSpan {
    if ptr == 0 || len == 0 {
        return AccessSpan::None;
    }
    match ptr.checked_add(len) {
        Some(end) => AccessSpan::Virtual(ptr, end),
        None => AccessSpan::Conservative,
    }
}

fn physical_span(pages: Option<&[u64]>, page_offset: usize, io_len: usize) -> AccessSpan {
    if io_len == 0 {
        return AccessSpan::None;
    }
    let Some(pfns) = pages else {
        return AccessSpan::Conservative;
    };
    let Some(end_off) = page_offset.checked_add(io_len) else {
        return AccessSpan::Conservative;
    };
    let start_page = page_offset / XMEM_PAGE_SIZE_DEFAULT;
    let end_page = end_off.div_ceil(XMEM_PAGE_SIZE_DEFAULT);
    if start_page >= end_page || end_page > pfns.len() {
        return AccessSpan::Conservative;
    }
    let touched = &pfns[start_page..end_page];
    if touched.iter().any(|&p| p == 0) {
        return AccessSpan::Conservative;
    }
    let mut sorted = touched.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    AccessSpan::Physical(sorted)
}

fn sorted_slices_intersect(a: &[u64], b: &[u64]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => return true,
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    false
}

fn spans_overlap(a: &AccessSpan, b: &AccessSpan) -> bool {
    match (a, b) {
        (AccessSpan::None, _) | (_, AccessSpan::None) => false,
        (AccessSpan::Conservative, _) | (_, AccessSpan::Conservative) => true,
        (AccessSpan::Virtual(a0, a1), AccessSpan::Virtual(b0, b1)) => a0 < b1 && b0 < a1,
        (AccessSpan::Physical(_), AccessSpan::Virtual(_, _))
        | (AccessSpan::Virtual(_, _), AccessSpan::Physical(_)) => true,
        (AccessSpan::Physical(pa), AccessSpan::Physical(pb)) => sorted_slices_intersect(pa, pb),
    }
}

fn request_access(req: &SegmentRequest) -> RequestAccess {
    match req {
        SegmentRequest::Windows { req: r, .. } => {
            if r.options.compression_format() != 0
                || r.options.destination_type() != DSTORAGE_REQUEST_DESTINATION_MEMORY
            {
                return RequestAccess {
                    dst: AccessSpan::None,
                    src: AccessSpan::None,
                };
            }
            // SAFETY: `destination.memory` is active when `destination_type == 0`.
            let dst = unsafe { r.destination.memory };
            let dst_len = dst.size as usize;
            let dst_span = virtual_span(dst.buffer as usize, dst_len);
            let src_span = if r.options.source_type() == DSTORAGE_REQUEST_SOURCE_MEMORY {
                // SAFETY: `source.memory` is active when `source_type == 1`.
                let src = unsafe { r.source.memory };
                virtual_span(src.source as usize, (src.size as usize).min(dst_len))
            } else {
                AccessSpan::None
            };
            RequestAccess {
                dst: dst_span,
                src: src_span,
            }
        }
        SegmentRequest::Xbox(queued) => {
            if queued.enqueue_error.is_some() {
                return RequestAccess {
                    dst: AccessSpan::None,
                    src: AccessSpan::None,
                };
            }
            let r = &queued.req;
            let opts = r.options;
            let dst_len = r.destination_size as usize;
            let src_len = r.source_size as usize;
            let dst_io_len = if opts.zlib_decompress() || opts.bcpack_mode() != 0 {
                dst_len
            } else {
                src_len.min(dst_len)
            };
            let dst_span = if opts.destination_is_physical_pages() {
                if !queued.pages_refreshed {
                    AccessSpan::Conservative
                } else {
                    physical_span(
                        queued.dst_pages.as_deref(),
                        queued.dst_page_offset,
                        dst_io_len,
                    )
                }
            } else {
                // SAFETY: `destination.destination` is active when `!destination_is_physical_pages()`.
                let dst_ptr = unsafe { r.destination.destination };
                virtual_span(dst_ptr as usize, dst_len)
            };
            let src_span = if opts.source_is_physical_pages() {
                if !queued.pages_refreshed {
                    AccessSpan::Conservative
                } else {
                    physical_span(queued.src_pages.as_deref(), queued.src_page_offset, src_len)
                }
            } else if opts.source_type() == 1 {
                // SAFETY: `source.source` is active when `source_type == 1 && !source_is_physical_pages()`.
                let src_ptr = unsafe { r.source.source };
                virtual_span(src_ptr as usize, src_len)
            } else {
                AccessSpan::None
            };
            RequestAccess {
                dst: dst_span,
                src: src_span,
            }
        }
    }
}

fn requests_conflict(prior: &RequestAccess, curr: &RequestAccess) -> bool {
    // Unvalidated physical-page destinations (and overflowing destinations) conflict
    // conservatively with every other request so they are serialized in submission order.
    if matches!(prior.dst, AccessSpan::Conservative) || matches!(curr.dst, AccessSpan::Conservative)
    {
        return true;
    }
    spans_overlap(&prior.dst, &curr.dst)
        || spans_overlap(&prior.dst, &curr.src)
        || spans_overlap(&prior.src, &curr.dst)
}

/// Partition a segment of requests into conflict-free dependency waves.
///
/// Each request is assigned `wave(i) = 1 + max(wave(j))` over all prior conflicting
/// requests `j < i`, or `0` when no prior request conflicts. Requests within a single
/// wave have pairwise disjoint write spans (and no RAW/WAR hazards) and may execute
/// concurrently, while waves execute strictly in order.
pub(super) fn partition_into_waves(
    segment: Vec<SegmentRequest>,
) -> Vec<Vec<(usize, SegmentRequest)>> {
    let n = segment.len();
    if n == 0 {
        return Vec::new();
    }
    let accesses: Vec<RequestAccess> = segment.iter().map(request_access).collect();
    let mut wave_of = vec![0usize; n];
    let mut max_wave = 0usize;
    for i in 0..n {
        let mut w = 0usize;
        for j in 0..i {
            if requests_conflict(&accesses[j], &accesses[i]) {
                w = w.max(wave_of[j] + 1);
            }
        }
        wave_of[i] = w;
        max_wave = max_wave.max(w);
    }
    let mut waves: Vec<Vec<(usize, SegmentRequest)>> = (0..=max_wave).map(|_| Vec::new()).collect();
    for (idx, req) in segment.into_iter().enumerate() {
        waves[wave_of[idx]].push((idx, req));
    }
    waves
}

thread_local! {
    /// Re-entrancy guard: set to `true` on DirectStorage worker-pool threads so nested
    /// `Submit` calls execute inline instead of deadlocking the bounded pool.
    pub(super) static IN_DSTORAGE_POOL_WORKER: Cell<bool> = const { Cell::new(false) };
}

struct WaveCompletionState {
    remaining: usize,
    outcomes: Vec<(usize, SegmentOutcome)>,
    panicked: bool,
}

struct WaveCompletion {
    state: Mutex<WaveCompletionState>,
    cv: Condvar,
}

impl WaveCompletion {
    fn new(count: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(WaveCompletionState {
                remaining: count,
                outcomes: Vec::with_capacity(count),
                panicked: false,
            }),
            cv: Condvar::new(),
        })
    }

    fn record_outcome(&self, idx: usize, outcome: SegmentOutcome) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.outcomes.push((idx, outcome));
        guard.remaining = guard.remaining.saturating_sub(1);
        if guard.remaining == 0 {
            self.cv.notify_all();
        }
    }

    fn record_panic(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.panicked = true;
        guard.remaining = guard.remaining.saturating_sub(1);
        if guard.remaining == 0 {
            self.cv.notify_all();
        }
    }

    fn wait_all(&self) -> Vec<(usize, SegmentOutcome)> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while guard.remaining > 0 {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        assert!(
            !guard.panicked,
            "DirectStorage worker thread panicked while executing a request"
        );
        std::mem::take(&mut guard.outcomes)
    }
}

struct PoolJob {
    idx: usize,
    req: SegmentRequest,
    parent_ctx: Option<Arc<KernelContext>>,
    completion: Arc<WaveCompletion>,
}

struct PoolState {
    jobs: VecDeque<PoolJob>,
    spawned_workers: usize,
    idle_workers: usize,
    next_worker_id: usize,
}

pub(super) struct DStorageWorkerPool {
    max_workers: usize,
    state: Mutex<PoolState>,
    cv: Condvar,
}

impl DStorageWorkerPool {
    fn new() -> Self {
        let max_workers = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(2)
            .clamp(2, MAX_SUBMIT_WORKERS);
        Self {
            max_workers,
            state: Mutex::new(PoolState {
                jobs: VecDeque::new(),
                spawned_workers: 0,
                idle_workers: 0,
                next_worker_id: 0,
            }),
            cv: Condvar::new(),
        }
    }

    fn worker_loop(&'static self) {
        struct WorkerExitGuard {
            pool: &'static DStorageWorkerPool,
        }
        impl Drop for WorkerExitGuard {
            fn drop(&mut self) {
                let mut guard = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.spawned_workers = guard.spawned_workers.saturating_sub(1);
            }
        }
        struct JobPanicGuard {
            completion: Option<Arc<WaveCompletion>>,
        }
        impl Drop for JobPanicGuard {
            fn drop(&mut self) {
                if let Some(completion) = self.completion.take() {
                    completion.record_panic();
                }
            }
        }

        IN_DSTORAGE_POOL_WORKER.with(|flag| flag.set(true));
        let _exit_guard = WorkerExitGuard { pool: self };

        loop {
            let job = {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.idle_workers = guard.idle_workers.saturating_add(1);
                while guard.jobs.is_empty() {
                    guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                guard.idle_workers = guard.idle_workers.saturating_sub(1);
                guard.jobs.pop_front().expect("checked non-empty")
            };

            let mut panic_guard = JobPanicGuard {
                completion: Some(Arc::clone(&job.completion)),
            };
            let PoolJob {
                idx,
                req,
                parent_ctx,
                completion: _,
            } = job;
            let outcome = {
                let _kernel_guard = parent_ctx.as_ref().map(KernelContext::enter);
                with_thread_scratch(|scratch| execute_segment_request(req, scratch))
            };
            // Drop `parent_ctx` before signaling completion so idle pool threads never keep a
            // submitting `KernelContext` alive after `queue_submit` returns.
            drop(parent_ctx);
            if let Some(completion) = panic_guard.completion.take() {
                completion.record_outcome(idx, outcome);
            }
        }
    }

    fn execute_wave(
        &'static self,
        wave: Vec<(usize, SegmentRequest)>,
        parent_ctx: Option<&Arc<KernelContext>>,
    ) -> Vec<(usize, SegmentOutcome)> {
        if wave.len() <= 1 || IN_DSTORAGE_POOL_WORKER.with(Cell::get) {
            return with_thread_scratch(|scratch| {
                wave.into_iter()
                    .map(|(idx, req)| (idx, execute_segment_request(req, scratch)))
                    .collect()
            });
        }

        let count = wave.len();
        let completion = WaveCompletion::new(count);

        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let busy = guard.spawned_workers.saturating_sub(guard.idle_workers);
            let desired = busy.saturating_add(count).min(self.max_workers);
            while guard.spawned_workers < desired {
                let id = guard.next_worker_id;
                let spawned = std::thread::Builder::new()
                    .name(format!("nyxia-dstorage-{id}"))
                    .spawn(move || self.worker_loop());
                if spawned.is_ok() {
                    guard.spawned_workers += 1;
                    guard.next_worker_id += 1;
                } else {
                    break;
                }
            }
            if guard.spawned_workers == 0 {
                drop(guard);
                return with_thread_scratch(|scratch| {
                    wave.into_iter()
                        .map(|(idx, req)| (idx, execute_segment_request(req, scratch)))
                        .collect()
                });
            }
            for (idx, req) in wave {
                guard.jobs.push_back(PoolJob {
                    idx,
                    req,
                    parent_ctx: parent_ctx.cloned(),
                    completion: Arc::clone(&completion),
                });
            }
            self.cv.notify_all();
        }

        completion.wait_all()
    }

    #[cfg(test)]
    pub(super) fn spawned_worker_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .spawned_workers
    }

    #[cfg(test)]
    pub(super) fn total_workers_spawned(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .next_worker_id
    }
}

static DSTORAGE_WORKER_POOL: OnceLock<DStorageWorkerPool> = OnceLock::new();

pub(super) fn dstorage_worker_pool() -> &'static DStorageWorkerPool {
    DSTORAGE_WORKER_POOL.get_or_init(DStorageWorkerPool::new)
}

pub(super) fn execute_request_segment(
    segment: Vec<SegmentRequest>,
    parent_ctx: Option<&Arc<KernelContext>>,
) -> Vec<SegmentOutcome> {
    if segment.is_empty() {
        return Vec::new();
    }
    struct SegmentTimerGuard(std::time::Instant);
    impl Drop for SegmentTimerGuard {
        fn drop(&mut self) {
            record_submit_segment_duration(self.0.elapsed());
        }
    }
    let _timer = SegmentTimerGuard(std::time::Instant::now());
    if segment.len() == 1 {
        return with_thread_scratch(|scratch| {
            segment
                .into_iter()
                .map(|req| execute_segment_request(req, scratch))
                .collect()
        });
    }

    let pool = dstorage_worker_pool();
    let total = segment.len();
    let waves = partition_into_waves(segment);
    let mut ordered = Vec::with_capacity(total);
    for wave in waves {
        ordered.extend(pool.execute_wave(wave, parent_ctx));
    }
    ordered.sort_unstable_by_key(|(idx, _)| *idx);
    ordered.into_iter().map(|(_, outcome)| outcome).collect()
}
