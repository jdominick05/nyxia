//! Per-queue timeline fence reaper and bottom-of-pipe completion worker.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use gantry_host_api::{BufferId, FenceId, GpuError, GpuResult, HostGpu};

use crate::cmdlist::{PendingBottomOfPipeWrite, PendingGuestUmaCopy, PendingQueryResolve};
use crate::exports::{GuestMemoryPinner, VirtualAllocationQueryCallback};
use crate::query_heap::{
    D3D12_QUERY_TYPE_BINARY_OCCLUSION, D3D12_QUERY_TYPE_OCCLUSION,
    D3D12_QUERY_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_PIPELINE_STATISTICS1,
    D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, D3D12_QUERY_TYPE_SO_STATISTICS_STREAM3,
    D3D12_QUERY_TYPE_TIMESTAMP,
};
use crate::resource::{
    BufferHandleResolution, is_committed_readable_guest_range, is_committed_writable_guest_range,
};
use crate::trace::trace_xbox_copymem_skipped;

use super::QUEUE_TIMESTAMP_FREQUENCY_HZ;
use super::cpu_writes::{CpuWrites, ReleaseOnExit, WritesAhead};
use super::submit::virtual_clock_tick_nanos;

/// Bounded poll interval for `wait_fence` on the completion worker and queue drop so shutdown
/// retries transient slowness without hanging indefinitely on a stuck fence.
const COMPLETION_WAIT_POLL_NS: u64 = 50_000_000;

/// Overall deadline during `CommandQueueState::drop` when waiting for an unconfirmed timeline
/// ticket before treating the fence as stuck and failing closed. Keeps slow frames (e.g.
/// llvmpipe or low-end GPUs exceeding a single 50 ms poll) from poisoning the reaper, leaking
/// pending scratch buffers, or discarding queued `B4G4R4A4` readbacks.
pub(super) const COMPLETION_DROP_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Clone)]
pub(super) struct QueuedBopWrite {
    pub(super) write: PendingBottomOfPipeWrite,
    pub(super) pinner: Option<Arc<dyn GuestMemoryPinner>>,
    /// Generation assigned when this write was recorded in `ValueSyncScheduler::scheduled_words`
    /// (`0` when untracked).
    pub(super) bop_gen: u64,
    /// Weak reference to the owning scheduler so verified guest-RAM materialization retires the
    /// matching `scheduled_words` entry without keeping the scheduler alive.
    pub(super) scheduler: Option<std::sync::Weak<super::value_sync::ValueSyncScheduler>>,
}

pub(crate) struct QueuedGuestUmaCopy {
    pub(crate) copy: PendingGuestUmaCopy,
    pub(crate) query: Option<VirtualAllocationQueryCallback>,
    pub(crate) pinner: Option<Arc<dyn GuestMemoryPinner>>,
    pub(crate) shadow_arena: Option<Arc<crate::cmdlist::ShadowArenaOwner>>,
}

pub(crate) struct QueuedQueryResolve {
    pub(crate) resolve: PendingQueryResolve,
    pub(crate) query: Option<VirtualAllocationQueryCallback>,
    pub(crate) pinner: Option<Arc<dyn GuestMemoryPinner>>,
    pub(crate) shadow_arena: Option<Arc<crate::cmdlist::ShadowArenaOwner>>,
}

/// Chunk size (64 KiB) used when materializing resolved query entries into destination buffers.
const QUERY_RESOLVE_CHUNK_BYTES: usize = 64 * 1024;

/// Default visible sample count written for `D3D12_QUERY_TYPE_OCCLUSION` queries.
const OCCLUSION_VISIBLE_SAMPLES: u64 = 1_000_000;

/// Monotonic timestamp generator scaled to [`QUEUE_TIMESTAMP_FREQUENCY_HZ`].
///
/// Reserves `count` strictly increasing ticks (`>= 1`) starting at the returned base tick so
/// consecutive `TIMESTAMP` resolves always advance even within a single coarse OS timer tick.
pub(super) fn reserve_monotonic_timestamp_ticks(count: u32) -> u64 {
    static LAST_TICK: AtomicU64 = AtomicU64::new(0);
    let nanos = u128::from(virtual_clock_tick_nanos());
    let scaled = nanos
        .saturating_mul(u128::from(QUEUE_TIMESTAMP_FREQUENCY_HZ))
        .checked_div(1_000_000_000u128)
        .unwrap_or(0)
        .min(u128::from(u64::MAX)) as u64;
    let span = u64::from(count.saturating_sub(1));
    let mut prev = LAST_TICK.load(Ordering::Relaxed);
    loop {
        let base = scaled.max(prev.saturating_add(1));
        let new_last = base.saturating_add(span);
        match LAST_TICK.compare_exchange_weak(prev, new_last, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return base,
            Err(actual) => prev = actual,
        }
    }
}

/// Execute deferred guest-UMA memory copies (`CopyMemoryToMemoryX`, slot 62) in submission order.
///
/// Fails closed without dereferencing any address unless both `[src .. src + size)` (committed
/// readable) and `[dst .. dst + size)` (committed writable) pass `virtual_allocation_query`
/// verification and hold live pins from `GuestMemoryPinner` (re-verified after pinning). Uses
/// overlap-safe `std::ptr::copy`.
pub(crate) fn execute_guest_uma_copies(copies: &[QueuedGuestUmaCopy]) {
    for item in copies {
        let c = item.copy;
        if c.size == 0 {
            continue;
        }
        let Some(query) = item.query.as_ref() else {
            trace_xbox_copymem_skipped("no_query", c.size);
            continue;
        };
        let Some(pinner) = item.pinner.as_ref() else {
            trace_xbox_copymem_skipped("no_pinner", c.size);
            continue;
        };
        if c.src_va == 0 || c.dst_va == 0 || c.size > (isize::MAX as u64) {
            trace_xbox_copymem_skipped("invalid_va", c.size);
            continue;
        }
        let (Some(src_end), Some(dst_end)) =
            (c.src_va.checked_add(c.size), c.dst_va.checked_add(c.size))
        else {
            trace_xbox_copymem_skipped("overflow", c.size);
            continue;
        };
        let (Ok(src_usize), Ok(dst_usize), Ok(size_usize), Ok(_), Ok(_)) = (
            usize::try_from(c.src_va),
            usize::try_from(c.dst_va),
            usize::try_from(c.size),
            usize::try_from(src_end),
            usize::try_from(dst_end),
        ) else {
            trace_xbox_copymem_skipped("invalid_va", c.size);
            continue;
        };
        if !is_committed_readable_guest_range(query, c.src_va, c.size) {
            trace_xbox_copymem_skipped("src_unreadable", c.size);
            continue;
        }
        if !is_committed_writable_guest_range(query, c.dst_va, c.size) {
            trace_xbox_copymem_skipped("dst_unwritable", c.size);
            continue;
        }
        let Some(_src_pin) = pinner.pin_readable(src_usize, size_usize) else {
            trace_xbox_copymem_skipped("src_pin_failed", c.size);
            continue;
        };
        let Some(_dst_pin) = pinner.pin_writable(dst_usize, size_usize) else {
            trace_xbox_copymem_skipped("dst_pin_failed", c.size);
            continue;
        };
        if !is_committed_readable_guest_range(query, c.src_va, c.size)
            || !is_committed_writable_guest_range(query, c.dst_va, c.size)
        {
            trace_xbox_copymem_skipped("recheck_failed", c.size);
            continue;
        }
        // SAFETY: Both `[src_usize .. src_usize + size_usize)` (readable) and
        // `[dst_usize .. dst_usize + size_usize)` (writable) are verified committed by
        // `virtual_allocation_query` and held under live pins `_src_pin` and `_dst_pin` for the
        // duration of this call; `size_usize <= isize::MAX`; `std::ptr::copy` is overlap-safe.
        unsafe {
            std::ptr::copy(src_usize as *const u8, dst_usize as *mut u8, size_usize);
        }
        if let Some(sa) = item.shadow_arena.as_deref() {
            let _ = sa.invalidate_cpu_va_range(c.dst_va, c.size);
        }
    }
}

fn mirror_query_bytes_to_guest_va(
    item: &QueuedQueryResolve,
    rel_offset: u64,
    bytes: &[u8],
) -> bool {
    let r = &item.resolve;
    if !r.is_xbox || r.dst_res.gpu_address == 0 || bytes.is_empty() {
        return false;
    }
    let (Some(query), Some(pinner)) = (item.query.as_ref(), item.pinner.as_ref()) else {
        return false;
    };
    let Some(dst_va) = r
        .dst_res
        .gpu_address
        .checked_add(r.dst_offset)
        .and_then(|v| v.checked_add(rel_offset))
    else {
        return false;
    };
    let size = bytes.len() as u64;
    if size > (isize::MAX as u64) {
        return false;
    }
    let (Ok(dst_usize), Some(dst_end)) = (usize::try_from(dst_va), dst_va.checked_add(size)) else {
        return false;
    };
    if usize::try_from(dst_end).is_err() {
        return false;
    }
    if !is_committed_writable_guest_range(query, dst_va, size) {
        return false;
    }
    let Some(_pin) = pinner.pin_writable(dst_usize, bytes.len()) else {
        return false;
    };
    if !is_committed_writable_guest_range(query, dst_va, size) {
        return false;
    }
    // SAFETY: `dst_usize` is non-null, verified committed and writable via
    // `virtual_allocation_query` both before and after acquiring `_pin`, and `_pin` stays live
    // across `copy_nonoverlapping`.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst_usize as *mut u8, bytes.len());
    }
    if let Some(sa) = item.shadow_arena.as_deref() {
        let _ = sa.invalidate_cpu_va_range(dst_va, size);
    }
    true
}

/// Materialize deferred `ResolveQueryData` results into their destination buffers (host buffer,
/// active shadow backing, and verified Xbox guest-VA backing when present).
pub(crate) fn execute_query_resolves(resolves: &[QueuedQueryResolve]) {
    let mut chunk = Vec::new();
    for item in resolves {
        let r = &item.resolve;
        let entry_size = r.entry_size as usize;
        if r.num_queries == 0 || entry_size == 0 {
            continue;
        }
        let entries_per_chunk = (QUERY_RESOLVE_CHUNK_BYTES / entry_size).max(1);
        let base_tick = if r.query_type == D3D12_QUERY_TYPE_TIMESTAMP {
            reserve_monotonic_timestamp_ticks(r.num_queries)
        } else {
            0
        };
        let _epoch = r.dst_res.pin_dynamic_timeline_epoch();
        let live_dst = match r.dst_res.resolve_buffer_handle("ResolveQueryData") {
            BufferHandleResolution::Ready(live) => Some(live),
            _ => None,
        };
        let mut resolved = 0u32;
        while resolved < r.num_queries {
            let batch = (r.num_queries - resolved).min(entries_per_chunk as u32);
            let batch_bytes = batch as usize * entry_size;
            chunk.clear();
            chunk.resize(batch_bytes, 0u8);
            match r.query_type {
                D3D12_QUERY_TYPE_OCCLUSION => {
                    for i in 0..batch as usize {
                        let off = i * 8;
                        chunk[off..off + 8]
                            .copy_from_slice(&OCCLUSION_VISIBLE_SAMPLES.to_le_bytes());
                    }
                }
                D3D12_QUERY_TYPE_BINARY_OCCLUSION => {
                    for i in 0..batch as usize {
                        let off = i * 8;
                        chunk[off..off + 8].copy_from_slice(&1u64.to_le_bytes());
                    }
                }
                D3D12_QUERY_TYPE_TIMESTAMP => {
                    for i in 0..batch {
                        let off = i as usize * 8;
                        let tick = base_tick.saturating_add(u64::from(resolved + i));
                        chunk[off..off + 8].copy_from_slice(&tick.to_le_bytes());
                    }
                }
                D3D12_QUERY_TYPE_PIPELINE_STATISTICS
                | D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0..=D3D12_QUERY_TYPE_SO_STATISTICS_STREAM3
                | D3D12_QUERY_TYPE_PIPELINE_STATISTICS1 => {
                    // Already zeroed by `chunk.resize(batch_bytes, 0u8)`.
                }
                _ => break,
            }
            let rel_offset = u64::from(resolved).saturating_mul(r.entry_size);
            let host_ok = if let Some(live) = live_dst {
                let base_off = if live.buf_id == r.dst_buf_id {
                    Some(r.host_offset)
                } else {
                    live.host_offset.checked_add(r.dst_offset)
                };
                let Some(host_off) = base_off.and_then(|b| b.checked_add(rel_offset)) else {
                    break;
                };
                r.dst_res
                    .write_readback_bytes(live.buf_id, host_off, &chunk)
                    .is_ok()
            } else {
                false
            };
            let mirrored = mirror_query_bytes_to_guest_va(item, rel_offset, &chunk);
            if !host_ok && !mirrored {
                break;
            }
            resolved += batch;
        }
    }
}

/// Buffers detached by `ID3D12GraphicsCommandList::Reset()` while a deferred submission was
/// queued; retired strictly after the covering queue timeline ticket(s) complete.
pub(crate) struct DeferredBufferRetire {
    pub(crate) buffer_addrs: Arc<crate::cmdlist::BufferAddressRegistry>,
    pub(crate) deferred_reaper: Option<Arc<crate::resource::DeferredBufferReaper>>,
    pub(crate) inline_blocks: Vec<crate::cmdlist::InlineUploadBlock>,
    pub(crate) scratch_buffers: Vec<BufferId>,
    /// Additional `(reaper, ticket)` pairs (beyond the worker's own `fence_value`) that must
    /// complete before `inline_blocks` / `scratch_buffers` may be destroyed.
    pub(crate) extra_tickets: Vec<(Arc<ScratchBufferReaper>, u64)>,
}

impl DeferredBufferRetire {
    pub(crate) fn leak_on_abort(self) {
        for block in &self.inline_blocks {
            self.buffer_addrs.remove_by_id(block.buf_id);
        }
        for block in self.inline_blocks {
            block.leak_on_quiesce_failure();
        }
    }

    pub(crate) fn wait_and_retire_sync(self, host: &Arc<dyn HostGpu>) {
        let has_timeline_reaper = self
            .deferred_reaper
            .as_ref()
            .is_some_and(|r| r.has_timeline());
        let need_wait = !self.extra_tickets.is_empty()
            && (!self.scratch_buffers.is_empty()
                || (!self.inline_blocks.is_empty() && !has_timeline_reaper));
        let mut all_ok = true;
        if need_wait {
            for (r, t) in &self.extra_tickets {
                if r.wait_and_reap_ticket(*t).is_err() {
                    all_ok = false;
                    break;
                }
            }
        }
        crate::cmdlist::retire_inline_upload_blocks(
            &**host,
            &self.buffer_addrs,
            self.deferred_reaper.as_deref(),
            self.inline_blocks,
            !all_ok,
        );
        if all_ok {
            for buf_id in self.scratch_buffers {
                host.destroy_buffer(buf_id);
            }
        }
    }
}

pub(super) struct CompletionWorkItem {
    pub(super) fence_value: u64,
    pub(super) uma_copies: Vec<QueuedGuestUmaCopy>,
    pub(super) query_resolves: Vec<QueuedQueryResolve>,
    pub(super) bop_writes: Vec<QueuedBopWrite>,
    pub(super) has_shared_readbacks: bool,
    /// Deferred `Reset()` buffers to retire after `fence_value` (and any `extra_tickets`)
    /// complete on the GPU.
    pub(super) deferred_retires: Vec<DeferredBufferRetire>,
    /// Writes of other queues that this work waited for; they go first.
    pub(super) after: Vec<WritesAhead>,
}

impl CompletionWorkItem {
    /// Whether the worker writes guest or mapped memory for this item.
    fn writes_cpu(&self) -> bool {
        self.has_shared_readbacks
            || !self.uma_copies.is_empty()
            || !self.query_resolves.is_empty()
            || !self.bop_writes.is_empty()
    }
}

struct QueueCompletionInner {
    queue: VecDeque<CompletionWorkItem>,
    shutdown: bool,
}

/// Non-blocking, per-queue timeline-fence reaper for retired command-list scratch buffers.
///
/// `VkHost::destroy_buffer` frees immediately without timeline deferral, so scratch buffers
/// referenced by queue-submitted recordings are held here until the queue's shared monotonic
/// timeline fence confirms completion at or past the recording's latest submission ticket.
pub(crate) struct ScratchBufferReaper {
    host: Arc<dyn HostGpu>,
    fence: FenceId,
    /// Retired `(submission_ticket, scratch_buffers)` awaiting completion (arbitrary reset order).
    pending: Mutex<Vec<(u64, Vec<BufferId>)>>,
    /// Lock-free count mirroring `pending.len()` so submits skip polling when nothing is queued.
    pending_count: AtomicUsize,
    /// Highest ticket confirmed accepted by `HostGpu::submit` on `fence`.
    last_submitted_ticket: AtomicU64,
    /// Completion-worker items that still have guest or mapped memory to write (diagnostics).
    cpu_work: AtomicUsize,
    /// Set once a `wait_fence` / `fence_value` failure or shutdown abort prevents confirming
    /// completion; blocks destroying `fence` and any potentially in-flight buffers.
    failed: AtomicBool,
    /// Set under `diag_psb_uma_tickets` when a GPU fault (`is_gpu_fault == true`) has been latched
    /// on this reaper so late `record_diag_psb_uma_ticket` calls count immediately instead of
    /// stranding.
    diag_psb_uma_failed_gpu_fault: AtomicBool,
    /// Ascending timeline tickets for submissions carrying a `verified_extent`-admitted command
    /// list (`#1009`). Retired as soon as fence completion confirms each ticket so later
    /// unrelated queue errors or shutdown aborts never inflate `diag_psb_uma_gpu_faults`.
    diag_psb_uma_tickets: Mutex<VecDeque<u64>>,
    /// Lock-free fast check mirroring `!diag_psb_uma_tickets.is_empty()`.
    diag_psb_uma_has_tickets: AtomicBool,
    /// Guards `fence` against destruction in `CommandQueueState::drop` while a `CommandListState`
    /// still holding `Arc<ScratchBufferReaper>` polls or waits on it. `true` means `fence` was
    /// confirmed complete up to `last_submitted_ticket` and destroyed.
    drained_clean: RwLock<bool>,
}

/// Outcome of polling a fence up to `target` with a bounded timeout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ShutdownWaitOutcome {
    /// Fence reached `target`.
    Completed,
    /// Deadline elapsed without a non-timeout error.
    TimedOut,
    /// Host returned a non-timeout error (e.g. `DeviceLost`).
    Error(GpuError),
}

/// Poll `fence` up to `target` in [`COMPLETION_WAIT_POLL_NS`] slices until success, a
/// non-`Timeout` error, or `total_timeout` elapses.
pub(super) fn wait_fence_for_shutdown_outcome(
    host: &dyn HostGpu,
    fence: FenceId,
    target: u64,
    total_timeout: Duration,
) -> ShutdownWaitOutcome {
    let deadline = Instant::now() + total_timeout;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return ShutdownWaitOutcome::TimedOut;
        }
        let slice_ns = remaining
            .as_nanos()
            .min(u128::from(COMPLETION_WAIT_POLL_NS)) as u64;
        let poll_start = Instant::now();
        match host.wait_fence(fence, target, Some(slice_ns)) {
            Ok(()) => return ShutdownWaitOutcome::Completed,
            Err(GpuError::Timeout) => {
                let now = Instant::now();
                if now >= deadline {
                    return ShutdownWaitOutcome::TimedOut;
                }
                // Avoid busy-spinning if a host returns `Timeout` earlier than `slice_ns`.
                if now.saturating_duration_since(poll_start) < Duration::from_millis(1) {
                    std::thread::sleep(
                        deadline
                            .saturating_duration_since(now)
                            .min(Duration::from_millis(5)),
                    );
                }
            }
            Err(err) => return ShutdownWaitOutcome::Error(err),
        }
    }
}

/// Poll `fence` up to `target` in [`COMPLETION_WAIT_POLL_NS`] slices until success, a
/// non-`Timeout` error, or `total_timeout` elapses.
pub(super) fn wait_fence_for_shutdown(
    host: &dyn HostGpu,
    fence: FenceId,
    target: u64,
    total_timeout: Duration,
) -> bool {
    matches!(
        wait_fence_for_shutdown_outcome(host, fence, target, total_timeout),
        ShutdownWaitOutcome::Completed
    )
}

impl ScratchBufferReaper {
    pub(crate) fn new(host: Arc<dyn HostGpu>, fence: FenceId) -> Self {
        Self {
            host,
            fence,
            pending: Mutex::new(Vec::new()),
            pending_count: AtomicUsize::new(0),
            last_submitted_ticket: AtomicU64::new(0),
            cpu_work: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            diag_psb_uma_failed_gpu_fault: AtomicBool::new(false),
            diag_psb_uma_tickets: Mutex::new(VecDeque::new()),
            diag_psb_uma_has_tickets: AtomicBool::new(false),
            drained_clean: RwLock::new(false),
        }
    }

    pub(super) fn fence(&self) -> FenceId {
        self.fence
    }

    pub(crate) fn is_failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    /// Record that timeline `ticket` is about to be submitted with a `verified_extent`-admitted
    /// command list.
    ///
    /// Serialized with removal and [`Self::mark_failed_with_reason`] on `diag_psb_uma_tickets`:
    /// if the reaper has already failed due to a GPU fault, the fault is counted immediately
    /// instead of stranding the ticket in the queue.
    pub(crate) fn record_diag_psb_uma_ticket(&self, ticket: u64) {
        if ticket == 0 {
            return;
        }
        let fault_now = {
            let mut guard = self
                .diag_psb_uma_tickets
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if self.failed.load(Ordering::Acquire)
                && self.diag_psb_uma_failed_gpu_fault.load(Ordering::Acquire)
            {
                // Reaper already latched a GPU fault: count immediately instead of stranding.
                true
            } else {
                // Keep queued on non-GPU failure so a racing submit returning `Err(DeviceLost)`
                // can still remove and count this ticket once.
                guard.push_back(ticket);
                self.diag_psb_uma_has_tickets.store(true, Ordering::Release);
                false
            }
        };
        if fault_now {
            crate::trace::record_diag_psb_uma_gpu_fault();
        }
    }

    /// Remove a previously recorded `ticket` after `HostGpu::submit` returns an error.
    ///
    /// Returns `true` only if `ticket` was still pending (neither retired by fence completion nor
    /// already consumed by [`Self::mark_failed_with_reason`]), preventing both under- and
    /// double-counting across submit/reaper races.
    pub(crate) fn remove_diag_psb_uma_ticket(&self, ticket: u64) -> bool {
        if ticket == 0 {
            return false;
        }
        let mut guard = self
            .diag_psb_uma_tickets
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let Some(pos) = guard.iter().position(|&t| t == ticket) else {
            return false;
        };
        guard.remove(pos);
        self.diag_psb_uma_has_tickets
            .store(!guard.is_empty(), Ordering::Release);
        true
    }

    fn retire_diag_psb_uma_tickets_up_to(&self, completed: u64) {
        if !self.diag_psb_uma_has_tickets.load(Ordering::Acquire) {
            return;
        }
        let mut guard = self
            .diag_psb_uma_tickets
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        while guard.front().is_some_and(|&t| t <= completed) {
            guard.pop_front();
        }
        self.diag_psb_uma_has_tickets
            .store(!guard.is_empty(), Ordering::Release);
    }

    /// Mark the reaper failed when the caller already holds `drained_clean.read()` (so `self.fence`
    /// is known live for re-querying `fence_value`).
    fn mark_failed_with_reason_while_fence_live(&self, is_gpu_fault: bool) {
        let count_fault = {
            let mut guard = self
                .diag_psb_uma_tickets
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            self.failed.store(true, Ordering::Release);
            if !is_gpu_fault {
                false
            } else {
                self.diag_psb_uma_failed_gpu_fault
                    .store(true, Ordering::Release);
                if guard.is_empty() {
                    self.diag_psb_uma_has_tickets
                        .store(false, Ordering::Release);
                    false
                } else {
                    // Re-query the fence while serialized on `diag_psb_uma_tickets` so tickets
                    // that actually completed before this failure never inflate gpu_faults.
                    if let Ok(completed) = self.host.fence_value(self.fence) {
                        while guard.front().is_some_and(|&t| t <= completed) {
                            guard.pop_front();
                        }
                    }
                    let has_uncompleted = !guard.is_empty();
                    guard.clear();
                    self.diag_psb_uma_has_tickets
                        .store(false, Ordering::Release);
                    has_uncompleted
                }
            }
        };
        if count_fault {
            crate::trace::record_diag_psb_uma_gpu_fault();
        }
    }

    pub(super) fn mark_failed_with_reason(&self, is_gpu_fault: bool) {
        let drained_clean = self.drained_clean.read().unwrap_or_else(|p| p.into_inner());
        if *drained_clean {
            let mut guard = self
                .diag_psb_uma_tickets
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            self.failed.store(true, Ordering::Release);
            if is_gpu_fault {
                self.diag_psb_uma_failed_gpu_fault
                    .store(true, Ordering::Release);
            }
            guard.clear();
            self.diag_psb_uma_has_tickets
                .store(false, Ordering::Release);
            return;
        }
        self.mark_failed_with_reason_while_fence_live(is_gpu_fault);
    }

    pub(crate) fn record_submitted(&self, ticket: u64) {
        self.last_submitted_ticket
            .fetch_max(ticket, Ordering::AcqRel);
    }

    pub(crate) fn last_submitted_ticket(&self) -> u64 {
        self.last_submitted_ticket.load(Ordering::Acquire)
    }

    /// Submitted tickets the fence has not reached. Unlike [`Self::is_ticket_completed`] this
    /// never blocks, retires nothing and latches no failure; `None` when it cannot tell.
    pub(crate) fn inflight_tickets(&self) -> Option<u64> {
        if self.is_failed() {
            return None;
        }
        let drained_clean = match self.drained_clean.try_read() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        if *drained_clean {
            return Some(0);
        }
        // Fence before counter, so a racing submit can only raise the result.
        let completed = self.host.fence_value(self.fence).ok()?;
        Some(self.last_submitted_ticket().saturating_sub(completed))
    }

    /// Completion-worker items with CPU-side writes outstanding; `None` once the queue failed.
    pub(crate) fn pending_cpu_work(&self) -> Option<u64> {
        (!self.is_failed()).then(|| self.cpu_work.load(Ordering::Acquire) as u64)
    }

    /// Non-blockingly query the highest timeline ticket confirmed complete on this queue.
    ///
    /// Holds `drained_clean.read()` so `CommandQueueState::drop` cannot destroy `self.fence`
    /// while polling. Returns `Ok(u64::MAX)` when the queue already drained cleanly (so every
    /// ticket compares complete), `Ok(completed)` from a single `HostGpu::fence_value` query,
    /// or `Err(())` if this queue's fence failed.
    pub(crate) fn completed_ticket(&self) -> Result<u64, ()> {
        if self.is_failed() {
            return Err(());
        }
        let drained_clean = self.drained_clean.read().unwrap_or_else(|p| p.into_inner());
        if self.is_failed() {
            return Err(());
        }
        if *drained_clean {
            return Ok(u64::MAX);
        }
        match self.host.fence_value(self.fence) {
            Ok(completed) => {
                self.retire_diag_psb_uma_tickets_up_to(completed);
                Ok(completed)
            }
            Err(err) => {
                self.mark_failed_with_reason_while_fence_live(matches!(err, GpuError::DeviceLost));
                Err(())
            }
        }
    }

    /// Non-blockingly test whether `ticket` has completed on this queue's timeline fence.
    ///
    /// Holds `drained_clean.read()` so `CommandQueueState::drop` cannot destroy `self.fence`
    /// while polling. Returns `Err(())` if this queue's fence failed.
    pub(crate) fn is_ticket_completed(&self, ticket: u64) -> Result<bool, ()> {
        if ticket == 0 {
            return Ok(true);
        }
        self.completed_ticket().map(|completed| completed >= ticket)
    }

    /// Wait with a bounded timeout for `ticket` to complete on this queue's timeline fence.
    ///
    /// Holds `drained_clean.read()` so `CommandQueueState::drop` cannot destroy `self.fence`
    /// while waiting. Returns `Err(())` on timeout or fence failure.
    pub(crate) fn wait_for_ticket_bounded(&self, ticket: u64, timeout: Duration) -> Result<(), ()> {
        if ticket == 0 {
            return Ok(());
        }
        if self.is_failed() {
            return Err(());
        }
        let drained_clean = self.drained_clean.read().unwrap_or_else(|p| p.into_inner());
        if self.is_failed() {
            return Err(());
        }
        if *drained_clean {
            return Ok(());
        }
        if let Ok(completed) = self.host.fence_value(self.fence)
            && completed >= ticket
        {
            self.retire_diag_psb_uma_tickets_up_to(completed);
            return Ok(());
        }
        match wait_fence_for_shutdown_outcome(&*self.host, self.fence, ticket, timeout) {
            ShutdownWaitOutcome::Completed => {
                self.retire_diag_psb_uma_tickets_up_to(ticket);
                Ok(())
            }
            ShutdownWaitOutcome::TimedOut => {
                self.mark_failed_with_reason_while_fence_live(false);
                Err(())
            }
            ShutdownWaitOutcome::Error(err) => {
                self.mark_failed_with_reason_while_fence_live(matches!(err, GpuError::DeviceLost));
                Err(())
            }
        }
    }

    /// Bounded wait for `ticket` returning the exact [`GpuError`] (`DeviceLost` vs `Timeout`) so
    /// submit-time shadow descriptor reconciliation can fail closed on device loss (`#1084`).
    pub(crate) fn wait_for_ticket_gpu(&self, ticket: u64, timeout: Duration) -> GpuResult<()> {
        if ticket == 0 {
            return Ok(());
        }
        if self.is_failed() {
            return Err(
                if self.diag_psb_uma_failed_gpu_fault.load(Ordering::Acquire) {
                    GpuError::DeviceLost
                } else {
                    GpuError::Timeout
                },
            );
        }
        let drained_clean = self.drained_clean.read().unwrap_or_else(|p| p.into_inner());
        if self.is_failed() {
            return Err(
                if self.diag_psb_uma_failed_gpu_fault.load(Ordering::Acquire) {
                    GpuError::DeviceLost
                } else {
                    GpuError::Timeout
                },
            );
        }
        if *drained_clean {
            return Ok(());
        }
        if let Ok(completed) = self.host.fence_value(self.fence)
            && completed >= ticket
        {
            self.retire_diag_psb_uma_tickets_up_to(completed);
            return Ok(());
        }
        match wait_fence_for_shutdown_outcome(&*self.host, self.fence, ticket, timeout) {
            ShutdownWaitOutcome::Completed => {
                self.retire_diag_psb_uma_tickets_up_to(ticket);
                Ok(())
            }
            ShutdownWaitOutcome::TimedOut => {
                self.mark_failed_with_reason_while_fence_live(false);
                Err(GpuError::Timeout)
            }
            ShutdownWaitOutcome::Error(err) => {
                self.mark_failed_with_reason_while_fence_live(matches!(err, GpuError::DeviceLost));
                Err(err)
            }
        }
    }

    pub(super) fn has_pending(&self) -> bool {
        self.pending_count.load(Ordering::Acquire) != 0
            || self.diag_psb_uma_has_tickets.load(Ordering::Acquire)
            || crate::cmdlist::has_pending_b4g4r4a4_readbacks()
    }

    fn reap_up_to_locked(&self, completed: u64) {
        if self.is_failed() {
            return;
        }
        self.retire_diag_psb_uma_tickets_up_to(completed);
        let ready: Vec<BufferId> = {
            let mut guard = self.pending.lock().unwrap_or_else(|p| p.into_inner());
            let mut i = 0;
            let mut out = Vec::new();
            while i < guard.len() {
                if guard[i].0 <= completed {
                    let (_, bufs) = guard.swap_remove(i);
                    out.extend(bufs);
                } else {
                    i += 1;
                }
            }
            self.pending_count.store(guard.len(), Ordering::Release);
            out
        };
        if ready.is_empty() {
            crate::cmdlist::flush_b4g4r4a4_readbacks_for_fence(&self.host, self.fence, completed);
        } else {
            crate::cmdlist::destroy_retired_buffers_after_b4g4r4a4(
                &self.host, self.fence, completed, &ready,
            );
        }
    }

    fn reap_up_to(&self, completed: u64) {
        if self.is_failed() {
            return;
        }
        let drained_clean = self.drained_clean.read().unwrap_or_else(|p| p.into_inner());
        if *drained_clean || self.is_failed() {
            return;
        }
        self.reap_up_to_locked(completed);
    }

    /// Non-blockingly poll the shared timeline fence and destroy all retired scratch buffers (and
    /// repack any ready `B4G4R4A4` readbacks) whose ticket has completed.
    pub(crate) fn reap_completed(&self) {
        if self.is_failed() || !self.has_pending() {
            return;
        }
        let drained_clean = self.drained_clean.read().unwrap_or_else(|p| p.into_inner());
        if *drained_clean || self.is_failed() {
            return;
        }
        match self.host.fence_value(self.fence) {
            Ok(completed) => self.reap_up_to_locked(completed),
            Err(err) => {
                self.mark_failed_with_reason_while_fence_live(matches!(err, GpuError::DeviceLost))
            }
        }
    }

    /// Retire `buffers` gated on `ticket` without calling `wait_idle()`.
    ///
    /// Destroys immediately if `ticket` has already completed (or if the owning queue already
    /// drained cleanly), queues for non-blocking reap if still in flight, and leaves handles
    /// undestroyed if fence completion cannot be confirmed.
    pub(crate) fn retire(&self, ticket: u64, buffers: Vec<BufferId>) {
        if buffers.is_empty() || self.is_failed() {
            return;
        }
        let drained_clean = self.drained_clean.read().unwrap_or_else(|p| p.into_inner());
        if self.is_failed() {
            return;
        }
        if *drained_clean {
            drop(drained_clean);
            for buf_id in buffers {
                self.host.destroy_buffer(buf_id);
            }
            return;
        }
        match self.host.fence_value(self.fence) {
            Ok(completed) if completed >= ticket => {
                crate::cmdlist::destroy_retired_buffers_after_b4g4r4a4(
                    &self.host, self.fence, completed, &buffers,
                );
                self.reap_up_to_locked(completed);
            }
            Ok(completed) => {
                {
                    let mut guard = self.pending.lock().unwrap_or_else(|p| p.into_inner());
                    guard.push((ticket, buffers));
                    self.pending_count.store(guard.len(), Ordering::Release);
                }
                self.reap_up_to_locked(completed);
            }
            Err(err) => {
                self.mark_failed_with_reason_while_fence_live(matches!(err, GpuError::DeviceLost))
            }
        }
    }

    /// Block until `ticket` completes on this queue's timeline fence and reap completed work.
    ///
    /// Used only when a closed command list with scratch buffers was submitted to multiple
    /// distinct queues before `Reset`/`Drop`.
    pub(crate) fn wait_and_reap_ticket(&self, ticket: u64) -> GpuResult<()> {
        if self.is_failed() {
            return Err(GpuError::DeviceLost);
        }
        let drained_clean = self.drained_clean.read().unwrap_or_else(|p| p.into_inner());
        if self.is_failed() {
            return Err(GpuError::DeviceLost);
        }
        if *drained_clean {
            return Ok(());
        }
        match self.host.wait_fence(self.fence, ticket, None) {
            Ok(()) => {
                self.reap_up_to_locked(ticket);
                Ok(())
            }
            Err(e) => {
                self.mark_failed_with_reason_while_fence_live(matches!(e, GpuError::DeviceLost));
                Err(e)
            }
        }
    }

    /// Poll `self.fence` up to `target` in [`COMPLETION_WAIT_POLL_NS`] slices until success, a
    /// non-`Timeout` error, or `total_timeout` elapses.
    pub(super) fn wait_for_shutdown_outcome(
        &self,
        target: u64,
        total_timeout: Duration,
    ) -> ShutdownWaitOutcome {
        wait_fence_for_shutdown_outcome(&*self.host, self.fence, target, total_timeout)
    }

    /// Called by `CommandQueueState::drop` only after completion up to `confirmed_ticket` has
    /// been confirmed. Flushes pending `B4G4R4A4` readbacks, destroys all remaining retired
    /// scratch buffers, marks the reaper `DrainedClean`, and destroys `self.fence`.
    pub(super) fn drain_clean_and_destroy_fence(&self, confirmed_ticket: u64) {
        if self.is_failed() {
            return;
        }
        let mut drained_clean = self
            .drained_clean
            .write()
            .unwrap_or_else(|p| p.into_inner());
        if *drained_clean || self.is_failed() {
            return;
        }
        *drained_clean = true;
        self.retire_diag_psb_uma_tickets_up_to(confirmed_ticket);
        let pending: Vec<BufferId> = {
            let mut guard = self.pending.lock().unwrap_or_else(|p| p.into_inner());
            let mut out = Vec::new();
            for (_, bufs) in guard.drain(..) {
                out.extend(bufs);
            }
            self.pending_count.store(0, Ordering::Release);
            out
        };
        if pending.is_empty() {
            crate::cmdlist::flush_b4g4r4a4_readbacks_for_fence(
                &self.host,
                self.fence,
                confirmed_ticket,
            );
        } else {
            crate::cmdlist::destroy_retired_buffers_after_b4g4r4a4(
                &self.host,
                self.fence,
                confirmed_ticket,
                &pending,
            );
        }
        self.host.destroy_fence(self.fence);
    }

    #[cfg(test)]
    pub(crate) fn mark_failed_for_test(&self) {
        self.mark_failed_with_reason(false);
    }

    #[cfg(test)]
    pub(crate) fn drain_clean_for_test(&self, confirmed_ticket: u64) {
        self.drain_clean_and_destroy_fence(confirmed_ticket);
    }
}

pub(super) struct QueueCompletionWorker {
    reaper: Arc<ScratchBufferReaper>,
    writes: Arc<CpuWrites>,
    shared: Arc<(Mutex<QueueCompletionInner>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

pub(super) struct QueueTimeline {
    pub(super) reaper: Arc<ScratchBufferReaper>,
    pub(super) next_ticket: u64,
    pub(super) last_worker_ticket: u64,
    pub(super) worker: Option<QueueCompletionWorker>,
}

pub(super) fn execute_bop_writes(writes: &[QueuedBopWrite]) {
    for item in writes {
        let Some(pinner) = item.pinner.as_ref() else {
            if crate::trace::d3d12_trace_enabled() {
                eprintln!("[nyxia-d3d12] Bottom-of-pipe write skipped (reason=no_memory_pinner)");
            }
            continue;
        };
        let materialized = match item.write {
            PendingBottomOfPipeWrite::U32 { address, value } => {
                let Ok(addr_usize) = usize::try_from(address) else {
                    continue;
                };
                if addr_usize == 0 || !addr_usize.is_multiple_of(4) {
                    continue;
                }
                let Some(_pin) = pinner.pin_writable(addr_usize, 4) else {
                    if crate::trace::d3d12_trace_enabled() {
                        eprintln!(
                            "[nyxia-d3d12] Bottom-of-pipe u32 write skipped (reason=not_pinned_writable)"
                        );
                    }
                    continue;
                };
                // SAFETY: `addr_usize` is non-null, 4-byte aligned, and held under a live
                // writable `_pin` acquired from `GuestMemoryPinner::pin_writable` that prevents
                // decommit, release, or writability revocation until after this store completes.
                unsafe {
                    let atom = AtomicU32::from_ptr(addr_usize as *mut u32);
                    atom.store(value, Ordering::Release);
                }
                true
            }
            PendingBottomOfPipeWrite::U64 { address, value } => {
                let Ok(addr_usize) = usize::try_from(address) else {
                    continue;
                };
                if addr_usize == 0 || !addr_usize.is_multiple_of(8) {
                    continue;
                }
                let Some(_pin) = pinner.pin_writable(addr_usize, 8) else {
                    if crate::trace::d3d12_trace_enabled() {
                        eprintln!(
                            "[nyxia-d3d12] Bottom-of-pipe u64 write skipped (reason=not_pinned_writable)"
                        );
                    }
                    continue;
                };
                // SAFETY: `addr_usize` is non-null, 8-byte aligned, and held under a live
                // writable `_pin` acquired from `GuestMemoryPinner::pin_writable` that prevents
                // decommit, release, or writability revocation until after this store completes.
                unsafe {
                    let atom = AtomicU64::from_ptr(addr_usize as *mut u64);
                    atom.store(value, Ordering::Release);
                }
                true
            }
        };
        if materialized
            && item.bop_gen != 0
            && let Some(scheduler) = item.scheduler.as_ref().and_then(|w| w.upgrade())
        {
            scheduler.note_bop_write_materialized(item.write, item.bop_gen);
        }
    }
}

impl QueueCompletionWorker {
    pub(super) fn new(
        reaper: &Arc<ScratchBufferReaper>,
        writes: &Arc<CpuWrites>,
    ) -> Result<Self, GpuError> {
        let host = Arc::clone(&reaper.host);
        let fence = reaper.fence();
        let shared = Arc::new((
            Mutex::new(QueueCompletionInner {
                queue: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let worker_host = host;
        let worker_reaper = Arc::clone(reaper);
        let worker_shared = Arc::clone(&shared);
        let worker_writes = Arc::clone(writes);
        let thread = std::thread::Builder::new()
            .name("nyxia-queue-completion".to_string())
            .spawn(move || {
                crate::frame_cost::mark_background_thread();
                let release = ReleaseOnExit(worker_writes);
                loop {
                    let item = {
                        let (lock, cvar) = &*worker_shared;
                        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
                        while guard.queue.is_empty() && !guard.shutdown {
                            guard = cvar.wait(guard).unwrap_or_else(|p| p.into_inner());
                        }
                        match guard.queue.pop_front() {
                            Some(item) => item,
                            None => break,
                        }
                    };
                    let mut aborted = false;
                    let mut aborted_gpu_fault = false;
                    loop {
                        match worker_host.wait_fence(
                            fence,
                            item.fence_value,
                            Some(COMPLETION_WAIT_POLL_NS),
                        ) {
                            Ok(()) => break,
                            Err(GpuError::Timeout) => {
                                let (lock, _) = &*worker_shared;
                                let shutting_down =
                                    lock.lock().unwrap_or_else(|p| p.into_inner()).shutdown;
                                if shutting_down {
                                    aborted = true;
                                    break;
                                }
                            }
                            Err(err) => {
                                aborted = true;
                                aborted_gpu_fault = matches!(err, GpuError::DeviceLost);
                                break;
                            }
                        }
                    }
                    // Bounded once the queue shuts down, as the wait for the fence above is.
                    let mut shut_down_at = None;
                    for writes in &item.after {
                        if aborted {
                            break;
                        }
                        aborted = !writes.wait(|| {
                            let (lock, _) = &*worker_shared;
                            lock.lock().unwrap_or_else(|p| p.into_inner()).shutdown
                                && shut_down_at.get_or_insert_with(Instant::now).elapsed()
                                    > COMPLETION_DROP_TIMEOUT
                        });
                    }
                    if aborted {
                        // Abort remaining queued work without writing guest memory or destroying
                        // buffers on an unconfirmed fence (e.g. DeviceLost or shutdown with a
                        // stuck fence).
                        for ret in item.deferred_retires {
                            ret.leak_on_abort();
                        }
                        worker_reaper.mark_failed_with_reason(aborted_gpu_fault);
                        let drained_items: Vec<CompletionWorkItem> = {
                            let (lock, _) = &*worker_shared;
                            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
                            guard.queue.drain(..).collect()
                        };
                        for queued in drained_items {
                            for ret in queued.deferred_retires {
                                ret.leak_on_abort();
                            }
                        }
                        crate::cmdlist::drop_b4g4r4a4_readbacks_for_fence(&worker_host, fence);
                        break;
                    }
                    let writes_cpu = item.writes_cpu();
                    if item.has_shared_readbacks {
                        crate::cmdlist::flush_b4g4r4a4_readbacks_for_fence(
                            &worker_host,
                            fence,
                            item.fence_value,
                        );
                    }
                    worker_reaper.reap_up_to(item.fence_value);
                    if !item.uma_copies.is_empty() {
                        execute_guest_uma_copies(&item.uma_copies);
                    }
                    if !item.query_resolves.is_empty() {
                        execute_query_resolves(&item.query_resolves);
                    }
                    if !item.bop_writes.is_empty() {
                        execute_bop_writes(&item.bop_writes);
                    }
                    for mut ret in item.deferred_retires {
                        let has_timeline_reaper = ret
                            .deferred_reaper
                            .as_ref()
                            .is_some_and(|r| r.has_timeline());
                        let need_wait = !ret.extra_tickets.is_empty()
                            && (!ret.scratch_buffers.is_empty()
                                || (!ret.inline_blocks.is_empty() && !has_timeline_reaper));
                        let mut all_ok = true;
                        if need_wait {
                            for (r, t) in &ret.extra_tickets {
                                if r.wait_and_reap_ticket(*t).is_err() {
                                    all_ok = false;
                                    break;
                                }
                            }
                        }
                        crate::cmdlist::retire_inline_upload_blocks(
                            &*worker_host,
                            &ret.buffer_addrs,
                            ret.deferred_reaper.as_deref(),
                            ret.inline_blocks,
                            !all_ok,
                        );
                        if all_ok && !ret.scratch_buffers.is_empty() {
                            worker_reaper
                                .retire(item.fence_value, std::mem::take(&mut ret.scratch_buffers));
                        }
                    }
                    if writes_cpu {
                        worker_reaper.cpu_work.fetch_sub(1, Ordering::AcqRel);
                    }
                    release.0.finish(item.fence_value);
                }
            })
            .map_err(|_| GpuError::InvalidArgument("failed to spawn queue completion thread"))?;
        Ok(Self {
            reaper: Arc::clone(reaper),
            writes: Arc::clone(writes),
            shared,
            thread: Some(thread),
        })
    }

    pub(super) fn enqueue(&self, item: CompletionWorkItem) {
        if item.writes_cpu() {
            self.reaper.cpu_work.fetch_add(1, Ordering::AcqRel);
            self.writes.queue(item.fence_value);
        }
        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        guard.queue.push_back(item);
        cvar.notify_one();
    }

    pub(super) fn shutdown_and_join(&mut self) {
        {
            let (lock, cvar) = &*self.shared;
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            guard.shutdown = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}
