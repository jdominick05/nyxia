//! Device-scoped cross-queue `Wait32/64BitValueX` and `WriteBottomOfPipeX` scheduler.
//!
//! Preserves per-queue FIFO ordering across deferred command-list segments, `Signal`, and `Wait`
//! operations while resolving cross-queue value dependencies on the single underlying host queue
//! with zero GPU-to-CPU stall bubbles:
//!
//! - Scheduled BOP values are recorded in word-granular `scheduled_words` immediately upon
//!   `HostGpu::submit` succeeding so dependent queues can drain immediately onto the FIFO host
//!   queue.
//! - Actual guest-RAM materialization of BOP writes remains strictly on GPU completion via the
//!   existing `QueueCompletionWorker`.
//! - Waits also consult safely verified/pinned guest RAM (`is_committed_readable_guest_range` +
//!   `pin_readable`) so CPU-written counters are observed.
//! - A `GlobalBarrier::FULL` is prepended before submitting any segment that carried value waits
//!   so prior cross-queue GPU writes are cache-visible on the host queue.
//!
//! Lock ordering:
//! - `drain_lock` -> `state` (always dropped before any host, queue, fence, or timeline lock)
//!   -> `submit_gate` -> `heap_reconcile_gate.read()` -> `queue.timeline` -> `HEAP_SHADOW_TICKETS`.
//! - Neither `drain_lock` nor `state` is ever held across `wait_fence` or re-entrant callbacks.
//! - `state` is a strict leaf lock (may also be acquired briefly after `queue.timeline` to
//!   assign BOP generations before enqueuing onto `QueueCompletionWorker`).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use gantry_host_api::command::{CommandListKind, SubmitDesc};
use gantry_host_api::execution::GlobalBarrier;
use gantry_host_api::resource::ResourceState;
use gantry_host_api::{CommandListId, FenceId, GpuError, HostGpu};

use crate::cmdlist::{
    ID3D12GraphicsCommandList, PendingB4g4r4a4Readback, PendingBottomOfPipeWrite, PendingValueWait,
    ReplayEpochPinGuard, RetainedCommandListHandles, ShadowArenaOwner, VaTableUpload,
};
use crate::com::ComPtr;
use crate::dxgi::FrameSink;
use crate::exports::{GuestMemoryPinner, VirtualAllocationQueryCallback};
use crate::fence::ID3D12Fence;
use crate::heap::HeapEntry;
use crate::resource::{
    ResourceInner, UploadTracker, XboxTextureGuestBacking, is_committed_readable_guest_range,
};
use crate::rt_control::RtTimestampCollector;
use crate::types::D3D12_COMMAND_QUEUE_DESC;

use super::MAX_POOLED_SYNC_CMDLISTS;
use super::completion::{
    CompletionWorkItem, DeferredBufferRetire, QueueCompletionWorker, QueueTimeline, QueuedBopWrite,
    QueuedGuestUmaCopy, QueuedQueryResolve, ScratchBufferReaper,
};
use super::cpu_writes::QueueWrites;
use super::diag::{
    QueueDiagOperation, QueueDiagStage, report_queue_diag_failure, trace_queue_submit_ok,
};

/// Default timeout with zero scheduler progress across all queues before the safety valve
/// force-releases the oldest blocked queue head.
pub(crate) const DEFAULT_SAFETY_VALVE_TIMEOUT: Duration = Duration::from_secs(5);

const MAX_SAFETY_VALVE_WARNINGS: u32 = 8;

static NEXT_QUEUE_ID: AtomicU64 = AtomicU64::new(1);

/// Allocate a process-unique queue identifier (never reuses freed COM pointers).
pub(crate) fn alloc_queue_id() -> u64 {
    NEXT_QUEUE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Evaluate a standard `D3D12_COMPARISON_FUNC` (`1..=8`).
///
/// Unrecognized opcodes fail open (`true`) so unknown values never deadlock.
#[must_use]
pub(crate) const fn eval_value_compare(observed: u64, compare_op: u32, expected: u64) -> bool {
    match compare_op {
        1 => false,                // NEVER
        2 => observed < expected,  // LESS
        3 => observed == expected, // EQUAL
        4 => observed <= expected, // LESS_EQUAL
        5 => observed > expected,  // GREATER
        6 => observed != expected, // NOT_EQUAL
        7 => observed >= expected, // GREATER_EQUAL
        8 => true,                 // ALWAYS
        _ => true,                 // fail-open on unknown op
    }
}

/// Update word-granular scheduled BOP values immediately after `HostGpu::submit` succeeds,
/// assigning a monotonic generation per write so completion-time guest-RAM materialization
/// retires only matching-generation entries.
pub(crate) fn record_scheduled_bop_writes(
    words: &mut HashMap<u64, (u32, u64)>,
    next_gen: &mut u64,
    writes: &[PendingBottomOfPipeWrite],
) -> (Vec<u64>, Vec<u64>) {
    let mut gens = Vec::with_capacity(writes.len());
    let mut touched = Vec::with_capacity(writes.len().saturating_mul(2));
    for &write in writes {
        let bop_gen = *next_gen;
        *next_gen = next_gen.saturating_add(1).max(1);
        match write {
            PendingBottomOfPipeWrite::U32 { address, value } => {
                if address != 0 && address.is_multiple_of(4) {
                    words.insert(address, (value, bop_gen));
                    touched.push(address);
                    gens.push(bop_gen);
                } else {
                    gens.push(0);
                }
            }
            PendingBottomOfPipeWrite::U64 { address, value } => {
                if address != 0 && address.is_multiple_of(8) {
                    let hi_addr = address.wrapping_add(4);
                    words.insert(address, (value as u32, bop_gen));
                    words.insert(hi_addr, ((value >> 32) as u32, bop_gen));
                    touched.push(address);
                    touched.push(hi_addr);
                    gens.push(bop_gen);
                } else {
                    gens.push(0);
                }
            }
        }
    }
    (gens, touched)
}

fn wait_watches_any_word(wait: PendingValueWait, touched: &[u64]) -> bool {
    touched.contains(&wait.address)
        || (wait.is_64 && touched.contains(&wait.address.wrapping_add(4)))
}

fn read_verified_guest_u32(
    address: u64,
    va_query: Option<&VirtualAllocationQueryCallback>,
    pinner: Option<&Arc<dyn GuestMemoryPinner>>,
) -> Option<u32> {
    let query = va_query?;
    let pinner = pinner?;
    let addr_usize = usize::try_from(address).ok()?;
    if addr_usize == 0 || !addr_usize.is_multiple_of(4) {
        return None;
    }
    if !is_committed_readable_guest_range(query, address, 4) {
        return None;
    }
    let _pin = pinner.pin_readable(addr_usize, 4)?;
    // SAFETY: `addr_usize` is non-null, 4-byte aligned, verified committed+readable, and pinned
    // readable for the duration of the atomic load.
    Some(unsafe { AtomicU32::from_ptr(addr_usize as *mut u32).load(Ordering::Acquire) })
}

fn read_verified_guest_u64(
    address: u64,
    va_query: Option<&VirtualAllocationQueryCallback>,
    pinner: Option<&Arc<dyn GuestMemoryPinner>>,
) -> Option<u64> {
    let query = va_query?;
    let pinner = pinner?;
    let addr_usize = usize::try_from(address).ok()?;
    if addr_usize == 0 || !addr_usize.is_multiple_of(8) {
        return None;
    }
    if !is_committed_readable_guest_range(query, address, 8) {
        return None;
    }
    let _pin = pinner.pin_readable(addr_usize, 8)?;
    // SAFETY: `addr_usize` is non-null, 8-byte aligned, verified committed+readable, and pinned
    // readable for the duration of the atomic load.
    Some(unsafe { AtomicU64::from_ptr(addr_usize as *mut u64).load(Ordering::Acquire) })
}

fn read_scheduled_value(
    words: &HashMap<u64, (u32, u64)>,
    wait: PendingValueWait,
    guest_ram: Option<u64>,
) -> Option<u64> {
    if !wait.is_64 {
        return words.get(&wait.address).map(|&(v, _)| u64::from(v));
    }
    let lo = words.get(&wait.address).map(|&(v, _)| v);
    let hi = words.get(&wait.address.wrapping_add(4)).map(|&(v, _)| v);
    match (lo, hi) {
        (Some(lo), Some(hi)) => Some(u64::from(lo) | (u64::from(hi) << 32)),
        (Some(lo), None) => {
            let hi = (guest_ram? >> 32) as u32;
            Some(u64::from(lo) | (u64::from(hi) << 32))
        }
        (None, Some(hi)) => {
            let lo = guest_ram? as u32;
            Some(u64::from(lo) | (u64::from(hi) << 32))
        }
        (None, None) => None,
    }
}

/// Evaluate whether `wait` is satisfied given tracked scheduled BOP words and optional verified
/// guest RAM reads.
pub(crate) fn is_value_wait_satisfied(
    words: &HashMap<u64, (u32, u64)>,
    wait: PendingValueWait,
    va_query: Option<&VirtualAllocationQueryCallback>,
    pinner: Option<&Arc<dyn GuestMemoryPinner>>,
) -> bool {
    if wait.compare_op == 8 || !(1..=8).contains(&wait.compare_op) {
        return true;
    }
    let expected = if wait.is_64 {
        wait.value
    } else {
        u64::from(wait.value as u32)
    };
    let guest_ram = if wait.is_64 {
        read_verified_guest_u64(wait.address, va_query, pinner)
    } else {
        read_verified_guest_u32(wait.address, va_query, pinner).map(u64::from)
    };
    let scheduled = read_scheduled_value(words, wait, guest_ram);
    match wait.compare_op {
        5 | 7 => {
            // Monotonic Greater / GreaterEqual: satisfied if EITHER scheduled BOP OR guest RAM
            // already meets the condition.
            scheduled.is_some_and(|v| eval_value_compare(v, wait.compare_op, expected))
                || guest_ram.is_some_and(|v| eval_value_compare(v, wait.compare_op, expected))
        }
        _ => {
            // Prefer tracked scheduled GPU BOP value when present; fall back to guest RAM when
            // no GPU BOP has written this address yet.
            if let Some(v) = scheduled {
                eval_value_compare(v, wait.compare_op, expected)
            } else if let Some(v) = guest_ram {
                eval_value_compare(v, wait.compare_op, expected)
            } else {
                false
            }
        }
    }
}

/// Lightweight cycle-free context capturing the `Arc` handles needed to execute deferred work on
/// behalf of an `ID3D12CommandQueue` without retaining a COM reference to the queue itself.
#[derive(Clone)]
pub(in crate::queue) struct QueueSubmitContext {
    pub(super) queue_id: u64,
    pub(super) host: Arc<dyn HostGpu>,
    pub(super) desc: D3D12_COMMAND_QUEUE_DESC,
    pub(super) timeline: Arc<Mutex<Option<QueueTimeline>>>,
    pub(super) has_timeline: Arc<AtomicBool>,
    pub(super) writes: Arc<QueueWrites>,
    pub(super) sync_cmd_pool: Arc<Mutex<Vec<CommandListId>>>,
    pub(super) upload_tracker: Arc<UploadTracker>,
    pub(super) rt_timestamps: Arc<Mutex<Option<Arc<RtTimestampCollector>>>>,
    pub(super) frame_sink: Arc<Mutex<Option<Arc<FrameSink>>>>,
    pub(super) virtual_allocation_query: Option<VirtualAllocationQueryCallback>,
    pub(super) memory_pinner: Option<Arc<dyn GuestMemoryPinner>>,
}

impl QueueSubmitContext {
    fn acquire_sync_cmdlist(&self) -> gantry_host_api::GpuResult<CommandListId> {
        let cached = self
            .sync_cmd_pool
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pop();
        if let Some(cmd) = cached {
            return Ok(cmd);
        }
        self.host.create_command_list(CommandListKind::Copy)
    }

    fn release_sync_cmdlist(&self, cmd: CommandListId, reusable: bool) {
        if reusable {
            let mut pool = self.sync_cmd_pool.lock().unwrap_or_else(|p| p.into_inner());
            if pool.len() < MAX_POOLED_SYNC_CMDLISTS {
                pool.push(cmd);
                return;
            }
        }
        self.host.destroy_command_list(cmd);
    }

    fn quiet_exit(&self) -> bool {
        let per_queue = self
            .frame_sink
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        if let Some(sink) = per_queue {
            return sink.is_quiet_exit();
        }
        crate::exports::D3D12RuntimeContext::current()
            .is_some_and(|ctx| ctx.frame_sink.is_quiet_exit())
    }

    fn refused_by_quiet_exit(&self, error: &GpuError) -> bool {
        self.quiet_exit() && crate::session_host::refused_by_closed_session(&*self.host, error)
    }

    fn harvest_rt_timestamps(&self) {
        let collector = self
            .rt_timestamps
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        if let Some(collector) = collector {
            collector.harvest_completed();
        }
    }
}

/// `Send + Sync` wrapper for a live COM pointer whose vtable pointer targets an immutable
/// `'static` table, whose refcount is atomic, and whose state is `Send + Sync`.
pub(super) struct SendComPtr<T>(pub(super) ComPtr<T>);

// SAFETY: `ComObject::vtbl` points to an immutable `'static` vtable, `ComObject::ref_count` is
// atomic, and we only construct `SendComPtr` for `ID3D12Fence` and `ID3D12GraphicsCommandList`,
// whose `state` types (`FenceState`, `CommandListState`) are `Send + Sync`.
unsafe impl<T> Send for SendComPtr<T> {}
// SAFETY: Same invariants as `Send` above.
unsafe impl<T> Sync for SendComPtr<T> {}

impl<T> std::ops::Deref for SendComPtr<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Optional frame-inspector snapshot captured when a list enters the deferred scheduler path.
pub(super) struct DeferredFrameInspect {
    pub(super) ops: crate::cmdlist::ReplaySnapshot,
    pub(super) skips: Vec<crate::frame_inspect::LocalSkipEvent>,
    pub(super) indirects: Vec<crate::frame_inspect::LocalIndirectCapture>,
    pub(super) heaps: crate::frame_inspect::HeapLookup,
    pub(super) boundary_group: Option<u64>,
}

/// Per-list metadata shared across all segments materialized from one command list.
pub(super) struct SharedListSubmissionMeta {
    pub(super) va_uploads: Mutex<Vec<VaTableUpload>>,
    pub(super) replay_epoch: Mutex<Option<ReplayEpochPinGuard>>,
    pub(super) recording_epoch: Mutex<Option<ReplayEpochPinGuard>>,
    pub(super) submit_sync_epoch: Mutex<Option<ReplayEpochPinGuard>>,
    pub(super) _retained_handles: RetainedCommandListHandles,
    pub(super) shadow_arena: Option<Arc<ShadowArenaOwner>>,
    pub(super) is_shadow_mode: bool,
    pub(super) referenced_shadow_heaps: Arc<Vec<Arc<HeapEntry>>>,
    pub(super) xbox_texture_transitions:
        Vec<(Arc<XboxTextureGuestBacking>, Option<u32>, ResourceState)>,
    pub(super) texture_state_transitions: Vec<(Weak<ResourceInner>, ResourceState)>,
    pub(super) pending_rbs: Mutex<Vec<PendingB4g4r4a4Readback>>,
    pub(super) pending_uma_copies: Mutex<Vec<QueuedGuestUmaCopy>>,
    pub(super) pending_query_resolves: Mutex<Vec<QueuedQueryResolve>>,
    pub(super) host: Arc<dyn HostGpu>,
    pub(super) cl_for_epoch_and_scratch: Option<SendComPtr<ID3D12GraphicsCommandList>>,
    pub(super) has_scratch: bool,
    pub(super) submitted_reset_gen: u64,
    pub(super) last_submitted_ticket: Mutex<Option<(Arc<ScratchBufferReaper>, u64)>>,
    pub(super) deferred_released: std::sync::atomic::AtomicBool,
    pub(super) frame_inspect: Mutex<Option<DeferredFrameInspect>>,
    pub(super) remaining_segments: AtomicUsize,
}

impl SharedListSubmissionMeta {
    fn commit_va_uploads_if_pending(&self) {
        let uploads: Vec<VaTableUpload> = {
            let mut guard = self.va_uploads.lock().unwrap_or_else(|p| p.into_inner());
            std::mem::take(&mut *guard)
        };
        for upload in uploads {
            upload.commit_after_submit();
        }
    }

    fn transition_epochs(&self, reaper: &Arc<ScratchBufferReaper>, ticket: u64) {
        if let Some(epoch) = self
            .recording_epoch
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
        {
            epoch.transition_to_submitted(reaper, ticket);
        }
        if let Some(epoch) = self
            .replay_epoch
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
        {
            epoch.transition_to_submitted(reaper, ticket);
        }
        if let Some(sync_epoch) = self
            .submit_sync_epoch
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
        {
            sync_epoch.transition_to_submitted(reaper, ticket);
        }
    }

    fn finish_segment_on_submit_ok(
        &self,
        host: &Arc<dyn HostGpu>,
        reaper: &Arc<ScratchBufferReaper>,
        ticket: u64,
    ) -> (
        Vec<PendingB4g4r4a4Readback>,
        Vec<QueuedGuestUmaCopy>,
        Vec<QueuedQueryResolve>,
        Option<DeferredBufferRetire>,
    ) {
        self.commit_va_uploads_if_pending();
        {
            let mut last = self
                .last_submitted_ticket
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            *last = Some((Arc::clone(reaper), ticket));
        }
        let prev = self.remaining_segments.fetch_sub(1, Ordering::AcqRel);
        if prev != 1 {
            return (Vec::new(), Vec::new(), Vec::new(), None);
        }
        self.transition_epochs(reaper, ticket);
        let deferred_retire = if let Some(cl) = self.cl_for_epoch_and_scratch.as_ref() {
            self.deferred_released.store(true, Ordering::Release);
            cl.state
                .finish_deferred_submission_submitted(
                    reaper,
                    ticket,
                    self.has_scratch,
                    self.submitted_reset_gen,
                )
                .map(|bufs| {
                    let extra_tickets = bufs
                        .tickets
                        .into_iter()
                        .filter(|(r, t)| !(Arc::ptr_eq(r, reaper) && *t <= ticket))
                        .collect();
                    DeferredBufferRetire {
                        buffer_addrs: cl.state.buffer_addrs(),
                        inline_blocks: bufs.inline_blocks,
                        scratch_buffers: bufs.scratch_buffers,
                        extra_tickets,
                    }
                })
        } else {
            None
        };
        for (backing, sub_opt, after) in &self.xbox_texture_transitions {
            backing.update_tracked_state_range(*sub_opt, *after);
        }
        for (inner_weak, after) in &self.texture_state_transitions {
            if let Some(inner) = inner_weak.upgrade() {
                inner.set_tracked_texture_state(*after);
            }
        }
        if let Some(inspect) = self
            .frame_inspect
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
        {
            crate::frame_inspect::harvest_submitted_command_list_with_boundary(
                host,
                &inspect.ops,
                &inspect.skips,
                &inspect.indirects,
                &inspect.heaps,
                inspect.boundary_group,
            );
        }
        let rbs = std::mem::take(&mut *self.pending_rbs.lock().unwrap_or_else(|p| p.into_inner()));
        let umas = std::mem::take(
            &mut *self
                .pending_uma_copies
                .lock()
                .unwrap_or_else(|p| p.into_inner()),
        );
        let qrs = std::mem::take(
            &mut *self
                .pending_query_resolves
                .lock()
                .unwrap_or_else(|p| p.into_inner()),
        );
        (rbs, umas, qrs, deferred_retire)
    }
    fn drop_unharvested_boundary(&self) {
        if let Some(inspect) = self
            .frame_inspect
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
            && let Some(group) = inspect.boundary_group
        {
            crate::frame_inspect::discard_boundary_groups(&self.host, &[group]);
        }
    }
}

impl Drop for SharedListSubmissionMeta {
    fn drop(&mut self) {
        if !self.deferred_released.swap(true, Ordering::AcqRel)
            && let Some(cl) = self.cl_for_epoch_and_scratch.as_ref()
        {
            let last_ticket = self
                .last_submitted_ticket
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .take();
            if let Some((reaper, ticket)) = last_ticket {
                self.transition_epochs(&reaper, ticket);
                if let Some(bufs) = cl.state.finish_deferred_submission_submitted(
                    &reaper,
                    ticket,
                    self.has_scratch,
                    self.submitted_reset_gen,
                ) {
                    let ret = DeferredBufferRetire {
                        buffer_addrs: cl.state.buffer_addrs(),
                        inline_blocks: bufs.inline_blocks,
                        scratch_buffers: bufs.scratch_buffers,
                        extra_tickets: bufs.tickets,
                    };
                    ret.wait_and_retire_sync(&self.host);
                }
            } else {
                cl.state.finish_deferred_submission_aborted();
            }
        }
        self.drop_unharvested_boundary();
    }
}

/// Owned deferred segment queued in a per-queue FIFO.
pub(super) struct DeferredSegment {
    pub(super) queue_ctx: QueueSubmitContext,
    pub(super) cmd_id: Option<CommandListId>,
    pub(super) value_waits: Vec<PendingValueWait>,
    pub(super) bop_writes: Vec<PendingBottomOfPipeWrite>,
    pub(super) pinner: Option<Arc<dyn GuestMemoryPinner>>,
    pub(super) va_query: Option<VirtualAllocationQueryCallback>,
    pub(super) scheduler_weak: Option<Weak<ValueSyncScheduler>>,
    pub(super) shared: Arc<SharedListSubmissionMeta>,
}

impl Drop for DeferredSegment {
    fn drop(&mut self) {
        if let Some(cmd_id) = self.cmd_id.take() {
            self.queue_ctx.host.destroy_command_list(cmd_id);
        }
    }
}

pub(super) enum QueuedWorkKind {
    Segment(DeferredSegment),
    Signal {
        queue_ctx: QueueSubmitContext,
        fence: SendComPtr<ID3D12Fence>,
        value: u64,
    },
    Wait {
        queue_ctx: QueueSubmitContext,
        fence: SendComPtr<ID3D12Fence>,
        value: u64,
    },
}

pub(super) struct QueuedWork {
    enqueue_seq: u64,
    blocked_since: Option<Instant>,
    kind: QueuedWorkKind,
}

impl QueuedWork {
    fn is_ready(
        &self,
        queue_id: u64,
        all_queues: &BTreeMap<u64, VecDeque<QueuedWork>>,
        scheduled_words: &HashMap<u64, (u32, u64)>,
    ) -> bool {
        match &self.kind {
            QueuedWorkKind::Segment(seg) => seg.value_waits.iter().all(|&wait| {
                is_value_wait_satisfied(
                    scheduled_words,
                    wait,
                    seg.va_query
                        .as_ref()
                        .or(seg.queue_ctx.virtual_allocation_query.as_ref()),
                    seg.pinner.as_ref().or(seg.queue_ctx.memory_pinner.as_ref()),
                )
            }),
            QueuedWorkKind::Signal { .. } => true,
            QueuedWorkKind::Wait { fence, value, .. } => {
                // If already reached on CPU/mirror, no need to wait on another queue's deferred
                // Signal.
                if fence.state.cpu_value.load(Ordering::Acquire) >= *value {
                    return true;
                }
                let fence_id = fence.state.id;
                !has_deferred_signal_locked(all_queues, Some(queue_id), fence_id, *value)
            }
        }
    }
}

fn has_deferred_signal_locked(
    all_queues: &BTreeMap<u64, VecDeque<QueuedWork>>,
    exclude_queue: Option<u64>,
    fence_id: FenceId,
    wait_value: u64,
) -> bool {
    for (&qid, fifo) in all_queues {
        if exclude_queue == Some(qid) {
            continue;
        }
        if fifo.iter().any(|item| {
            matches!(
                &item.kind,
                QueuedWorkKind::Signal { fence, value, .. }
                    if fence.state.id == fence_id && *value >= wait_value
            )
        }) {
            return true;
        }
    }
    false
}

struct SchedulerState {
    next_seq: u64,
    next_bop_gen: u64,
    queues: BTreeMap<u64, VecDeque<QueuedWork>>,
    scheduled_words: HashMap<u64, (u32, u64)>,
    force_release_warnings: u32,
}

/// Device-scoped cross-queue scheduler enforcing `Wait32/64BitValueX` and
/// `Write32/64BitValueBottomOfPipeX` ordering across queues on the single host queue.
pub(crate) struct ValueSyncScheduler {
    queued_count: AtomicUsize,
    drain_lock: Mutex<()>,
    state: Mutex<SchedulerState>,
    safety_valve_timeout: Duration,
}

impl Default for ValueSyncScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl ValueSyncScheduler {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::with_safety_valve_timeout(DEFAULT_SAFETY_VALVE_TIMEOUT)
    }

    #[must_use]
    pub(crate) fn with_safety_valve_timeout(safety_valve_timeout: Duration) -> Self {
        Self {
            queued_count: AtomicUsize::new(0),
            drain_lock: Mutex::new(()),
            state: Mutex::new(SchedulerState {
                next_seq: 1,
                next_bop_gen: 1,
                queues: BTreeMap::new(),
                scheduled_words: HashMap::new(),
                force_release_warnings: 0,
            }),
            safety_valve_timeout,
        }
    }

    /// Lock-free fast-path check: `true` if any queue on this device has deferred items.
    #[inline]
    #[must_use]
    pub(crate) fn has_queued_work(&self) -> bool {
        self.queued_count.load(Ordering::Acquire) != 0
    }

    /// Return `true` if `queue_id` currently has deferred items in its FIFO.
    #[inline]
    #[must_use]
    pub(crate) fn has_queued_for_queue(&self, queue_id: u64) -> bool {
        if !self.has_queued_work() {
            return false;
        }
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.queues
            .get(&queue_id)
            .is_some_and(|fifo| !fifo.is_empty())
    }

    /// Return `true` if any queue currently holds a deferred `Signal` on `fence_id` with
    /// value `>= wait_value`.
    #[inline]
    #[must_use]
    pub(crate) fn has_deferred_signal_for(&self, fence_id: FenceId, wait_value: u64) -> bool {
        if !self.has_queued_work() {
            return false;
        }
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        has_deferred_signal_locked(&st.queues, None, fence_id, wait_value)
    }

    /// Record scheduled BOP writes, refresh `blocked_since` for any blocked queue head waiting
    /// on an address written by this batch, and return the assigned per-write generations so
    /// completion-time guest-RAM materialization can retire matching entries.
    pub(crate) fn note_bop_writes_scheduled(
        &self,
        writes: &[PendingBottomOfPipeWrite],
    ) -> Vec<u64> {
        if writes.is_empty() {
            return Vec::new();
        }
        let now = Instant::now();
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let st = &mut *st;
        let (gens, touched) =
            record_scheduled_bop_writes(&mut st.scheduled_words, &mut st.next_bop_gen, writes);
        if !touched.is_empty() {
            for fifo in st.queues.values_mut() {
                if let Some(head) = fifo.front_mut()
                    && head.blocked_since.is_some()
                    && matches!(
                        &head.kind,
                        QueuedWorkKind::Segment(seg)
                            if seg.value_waits.iter().any(|&w| wait_watches_any_word(w, &touched))
                    )
                {
                    head.blocked_since = Some(now);
                }
            }
        }
        gens
    }

    /// Retire matching-generation words from `scheduled_words` once `QueueCompletionWorker` has
    /// actually materialized `write` into verified guest RAM.
    pub(crate) fn note_bop_write_materialized(
        &self,
        write: PendingBottomOfPipeWrite,
        bop_gen: u64,
    ) {
        if bop_gen == 0 {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        match write {
            PendingBottomOfPipeWrite::U32 { address, .. } => {
                if let std::collections::hash_map::Entry::Occupied(e) =
                    st.scheduled_words.entry(address)
                    && e.get().1 == bop_gen
                {
                    e.remove();
                }
            }
            PendingBottomOfPipeWrite::U64 { address, .. } => {
                for addr in [address, address.wrapping_add(4)] {
                    if let std::collections::hash_map::Entry::Occupied(e) =
                        st.scheduled_words.entry(addr)
                        && e.get().1 == bop_gen
                    {
                        e.remove();
                    }
                }
            }
        }
    }

    /// Atomically enqueue a sequence of deferred segments for `queue_id` (preserving intra-batch
    /// order against concurrent queue callers).
    pub(super) fn enqueue_segments(&self, queue_id: u64, segments: Vec<DeferredSegment>) {
        if segments.is_empty() {
            return;
        }
        let count = segments.len();
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let mut seq = st.next_seq;
        let fifo = st.queues.entry(queue_id).or_default();
        for seg in segments {
            fifo.push_back(QueuedWork {
                enqueue_seq: seq,
                blocked_since: None,
                kind: QueuedWorkKind::Segment(seg),
            });
            seq = seq.saturating_add(1);
        }
        st.next_seq = seq;
        self.queued_count.fetch_add(count, Ordering::AcqRel);
    }

    /// Enqueue a deferred `ID3D12CommandQueue::Signal` behind prior deferred work on `queue_id`.
    pub(super) fn enqueue_signal(
        &self,
        queue_ctx: QueueSubmitContext,
        fence: ComPtr<ID3D12Fence>,
        value: u64,
    ) {
        let queue_id = queue_ctx.queue_id;
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let seq = st.next_seq;
        st.next_seq = st.next_seq.saturating_add(1);
        st.queues
            .entry(queue_id)
            .or_default()
            .push_back(QueuedWork {
                enqueue_seq: seq,
                blocked_since: None,
                kind: QueuedWorkKind::Signal {
                    queue_ctx,
                    fence: SendComPtr(fence),
                    value,
                },
            });
        self.queued_count.fetch_add(1, Ordering::AcqRel);
    }

    /// Enqueue a deferred `ID3D12CommandQueue::Wait` behind prior deferred work on `queue_id`.
    pub(super) fn enqueue_wait(
        &self,
        queue_ctx: QueueSubmitContext,
        fence: ComPtr<ID3D12Fence>,
        value: u64,
    ) {
        let queue_id = queue_ctx.queue_id;
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let seq = st.next_seq;
        st.next_seq = st.next_seq.saturating_add(1);
        st.queues
            .entry(queue_id)
            .or_default()
            .push_back(QueuedWork {
                enqueue_seq: seq,
                blocked_since: None,
                kind: QueuedWorkKind::Wait {
                    queue_ctx,
                    fence: SendComPtr(fence),
                    value,
                },
            });
        self.queued_count.fetch_add(1, Ordering::AcqRel);
    }

    /// Non-blocking fixpoint drain attempt (for fence polling paths that must never block).
    pub(crate) fn try_drain_ready(&self) {
        if !self.has_queued_work() {
            return;
        }
        let Ok(_drain_guard) = self.drain_lock.try_lock() else {
            return;
        };
        self.drain_ready_locked();
    }

    /// Serialized fixpoint drain across all queues until no queue head is satisfied.
    pub(crate) fn drain_ready(&self) {
        if !self.has_queued_work() {
            return;
        }
        let _drain_guard = self.drain_lock.lock().unwrap_or_else(|p| p.into_inner());
        self.drain_ready_locked();
    }

    /// Abort and drop any still-deferred items belonging to `queue_id` (used on queue drop).
    pub(crate) fn abort_queue(&self, queue_id: u64) {
        if !self.has_queued_work() {
            return;
        }
        let removed: Option<VecDeque<QueuedWork>> = {
            let _drain_guard = self.drain_lock.lock().unwrap_or_else(|p| p.into_inner());
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let removed = st.queues.remove(&queue_id);
            if let Some(ref fifo) = removed {
                self.queued_count.fetch_sub(fifo.len(), Ordering::AcqRel);
            }
            removed
        };
        // Drop owned command lists and guards strictly outside both `state` and `drain_lock`.
        drop(removed);
        self.drain_ready();
    }

    /// Drain whatever is ready and then abort/drop any remaining blocked items (device shutdown).
    pub(crate) fn drain_and_abort_all(&self) {
        if !self.has_queued_work() {
            return;
        }
        let remaining: BTreeMap<u64, VecDeque<QueuedWork>> = {
            let _drain_guard = self.drain_lock.lock().unwrap_or_else(|p| p.into_inner());
            self.drain_ready_locked();
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let taken = std::mem::take(&mut st.queues);
            self.queued_count.store(0, Ordering::Release);
            taken
        };
        // Drop owned command lists and guards strictly outside both `state` and `drain_lock`.
        drop(remaining);
    }

    fn drain_ready_locked(&self) {
        loop {
            let now = Instant::now();
            let candidate = {
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                let mut ready_qid = None;
                for (&qid, fifo) in &st.queues {
                    if let Some(head) = fifo.front()
                        && head.is_ready(qid, &st.queues, &st.scheduled_words)
                    {
                        ready_qid = Some(qid);
                        break;
                    }
                }
                let mut found = if let Some(qid) = ready_qid {
                    st.queues.get_mut(&qid).and_then(VecDeque::pop_front)
                } else {
                    None
                };
                if found.is_none() && !st.queues.is_empty() {
                    // Stamp `blocked_since` only on heads that are currently blocked at the front.
                    for fifo in st.queues.values_mut() {
                        if let Some(head) = fifo.front_mut() {
                            head.blocked_since.get_or_insert(now);
                        }
                    }
                    let timed_out_qid =
                        st.queues
                            .iter()
                            .filter_map(|(&qid, fifo)| {
                                let head = fifo.front()?;
                                let since = head.blocked_since?;
                                (now.duration_since(since) >= self.safety_valve_timeout)
                                    .then_some((since, head.enqueue_seq, qid))
                            })
                            .min()
                            .map(|(_, _, qid)| qid);
                    if let Some(qid) = timed_out_qid
                        && let Some(fifo) = st.queues.get_mut(&qid)
                    {
                        found = fifo.pop_front();
                        if found.is_some() && st.force_release_warnings < MAX_SAFETY_VALVE_WARNINGS
                        {
                            st.force_release_warnings += 1;
                            eprintln!(
                                "[nyxia-d3d12] value_sync safety valve force-released blocked queue head (timeout_ms={})",
                                self.safety_valve_timeout.as_millis()
                            );
                        }
                    }
                }
                if found.is_some() {
                    self.queued_count.fetch_sub(1, Ordering::AcqRel);
                }
                st.queues.retain(|_, fifo| !fifo.is_empty());
                found
            };
            let Some(work) = candidate else {
                break;
            };
            execute_queued_work(work, self);
        }
    }

    #[cfg(test)]
    pub(crate) fn scheduled_word_for_test(&self, address: u64) -> Option<u32> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .scheduled_words
            .get(&address)
            .map(|&(v, _)| v)
    }

    #[cfg(test)]
    pub(crate) fn queued_len_for_test(&self) -> usize {
        self.queued_count.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn backdate_progress_for_test(&self, age: Duration) {
        let now = Instant::now();
        let backdated = now.checked_sub(age).unwrap_or(now);
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        for fifo in st.queues.values_mut() {
            if let Some(head) = fifo.front_mut() {
                head.blocked_since = Some(backdated);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn backdate_queue_head_for_test(&self, queue_id: u64, age: Duration) {
        let now = Instant::now();
        let backdated = now.checked_sub(age).unwrap_or(now);
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(head) = st.queues.get_mut(&queue_id).and_then(VecDeque::front_mut) {
            head.blocked_since = Some(backdated);
        }
    }

    #[cfg(test)]
    pub(crate) fn queue_head_blocked_since_for_test(&self, queue_id: u64) -> Option<Instant> {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.queues
            .get(&queue_id)
            .and_then(VecDeque::front)
            .and_then(|w| w.blocked_since)
    }
}

fn execute_queued_work(work: QueuedWork, scheduler: &ValueSyncScheduler) {
    match work.kind {
        QueuedWorkKind::Segment(seg) => execute_queued_segment(seg, scheduler),
        QueuedWorkKind::Signal {
            queue_ctx,
            fence,
            value,
        } => {
            execute_queued_signal(&queue_ctx, &fence, value);
        }
        QueuedWorkKind::Wait {
            queue_ctx,
            fence,
            value,
        } => {
            execute_queued_wait(&queue_ctx, &fence, value);
        }
    }
}

fn execute_queued_segment(mut seg: DeferredSegment, scheduler: &ValueSyncScheduler) {
    let Some(seg_cmd) = seg.cmd_id.take() else {
        return;
    };
    let ctx = &seg.queue_ctx;
    if ctx.quiet_exit() {
        ctx.host.destroy_command_list(seg_cmd);
        return;
    }

    // Acquire a tiny pooled barrier command list when this segment carried value waits so prior
    // GPU writes from the producing queue are guaranteed cache-visible on the host queue.
    let barrier_cmd = if !seg.value_waits.is_empty() {
        match ctx.acquire_sync_cmdlist() {
            Ok(cmd) => {
                let rec = (|| {
                    ctx.host.begin_command_list(cmd)?;
                    match ctx.host.global_barriers(cmd, &[GlobalBarrier::FULL]) {
                        Ok(()) => {}
                        Err(GpuError::Unsupported(_)) => {
                            let _ = ctx.host.end_command_list(cmd);
                            return Err(GpuError::Unsupported("global barriers"));
                        }
                        Err(e) => return Err(e),
                    }
                    ctx.host.end_command_list(cmd)
                })();
                match rec {
                    Ok(()) => Some(cmd),
                    Err(GpuError::Unsupported(_)) => {
                        ctx.release_sync_cmdlist(cmd, true);
                        None
                    }
                    Err(_) => {
                        ctx.release_sync_cmdlist(cmd, false);
                        None
                    }
                }
            }
            Err(_) => None,
        }
    } else {
        None
    };

    let _submit_gate = seg
        .shared
        .shadow_arena
        .as_deref()
        .filter(|sa| seg.shared.is_shadow_mode || sa.has_any())
        .map(|sa| sa.lock_submit_gate());

    let _reconcile_read_guard = if !seg.shared.referenced_shadow_heaps.is_empty() {
        seg.shared
            .shadow_arena
            .as_deref()
            .map(|sa| sa.read_reconcile_gate())
    } else {
        None
    };

    let mut tl_guard = ctx.timeline.lock().unwrap_or_else(|p| p.into_inner());
    if tl_guard.is_none() {
        match ctx.host.create_fence(0) {
            Ok(fence) => {
                let reaper = Arc::new(ScratchBufferReaper::new(Arc::clone(&ctx.host), fence));
                if let Some(device_timeline) = ctx.upload_tracker.device_timeline() {
                    device_timeline.register_queue(&reaper);
                }
                *tl_guard = Some(QueueTimeline {
                    reaper,
                    next_ticket: 1,
                    last_worker_ticket: 0,
                    worker: None,
                });
                ctx.has_timeline.store(true, Ordering::Release);
            }
            Err(error) => {
                drop(tl_guard);
                if let Some(bcmd) = barrier_cmd {
                    ctx.release_sync_cmdlist(bcmd, true);
                }
                ctx.host.destroy_command_list(seg_cmd);
                report_queue_diag_failure(
                    QueueDiagOperation::ExecuteCommandLists,
                    QueueDiagStage::Submit,
                    ctx.desc,
                    1,
                    1,
                    None,
                    Some(true),
                    &error,
                );
                return;
            }
        }
    }
    let Some(tl) = tl_guard.as_mut() else {
        drop(tl_guard);
        if let Some(bcmd) = barrier_cmd {
            ctx.release_sync_cmdlist(bcmd, true);
        }
        ctx.host.destroy_command_list(seg_cmd);
        return;
    };
    if tl.reaper.is_failed() {
        drop(tl_guard);
        if let Some(bcmd) = barrier_cmd {
            ctx.release_sync_cmdlist(bcmd, true);
        }
        ctx.host.destroy_command_list(seg_cmd);
        report_queue_diag_failure(
            QueueDiagOperation::ExecuteCommandLists,
            QueueDiagStage::ReaperFailed,
            ctx.desc,
            1,
            1,
            None,
            Some(true),
            &GpuError::DeviceLost,
        );
        return;
    }
    let is_last = seg.shared.remaining_segments.load(Ordering::Acquire) == 1;
    let may_need_deferred_retire = is_last
        && seg
            .shared
            .cl_for_epoch_and_scratch
            .as_ref()
            .is_some_and(|cl| cl.state.has_deferred_reset_buffers_for_worker());
    let may_need_worker = !seg.bop_writes.is_empty()
        || may_need_deferred_retire
        || (is_last
            && (!seg
                .shared
                .pending_rbs
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .is_empty()
                || !seg
                    .shared
                    .pending_uma_copies
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .is_empty()
                || !seg
                    .shared
                    .pending_query_resolves
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .is_empty()));
    if may_need_worker && tl.worker.is_none() {
        match QueueCompletionWorker::new(&tl.reaper, &ctx.writes.own) {
            Ok(w) => tl.worker = Some(w),
            Err(error) => {
                drop(tl_guard);
                if let Some(bcmd) = barrier_cmd {
                    ctx.release_sync_cmdlist(bcmd, true);
                }
                ctx.host.destroy_command_list(seg_cmd);
                report_queue_diag_failure(
                    QueueDiagOperation::ExecuteCommandLists,
                    QueueDiagStage::Submit,
                    ctx.desc,
                    1,
                    1,
                    None,
                    Some(true),
                    &error,
                );
                return;
            }
        }
    }

    let ticket = tl.next_ticket;
    let fence = tl.reaper.fence();
    let mut ids = [seg_cmd; 2];
    let id_count = if let Some(bcmd) = barrier_cmd {
        ids[0] = bcmd;
        ids[1] = seg_cmd;
        2
    } else {
        1
    };
    crate::trace::record_command_list_submission();
    let submit_res = ctx
        .host
        .submit(&SubmitDesc::new(&ids[..id_count]).signalling(fence, ticket));
    if let Some(bcmd) = barrier_cmd {
        ctx.release_sync_cmdlist(bcmd, submit_res.is_ok());
    }
    ctx.host.destroy_command_list(seg_cmd);
    match submit_res {
        Ok(()) => {
            tl.next_ticket = tl.next_ticket.saturating_add(1);
            tl.reaper.record_submitted(ticket);
            for heap in seg.shared.referenced_shadow_heaps.iter() {
                crate::cmdlist::shadow_arena::record_heap_submit_ticket(heap, &tl.reaper, ticket);
            }
            drop(_reconcile_read_guard);
            let (pending_rbs, pending_uma_copies, pending_query_resolves, deferred_retire) = seg
                .shared
                .finish_segment_on_submit_ok(&ctx.host, &tl.reaper, ticket);
            let has_shared_readbacks = !pending_rbs.is_empty();
            if has_shared_readbacks {
                crate::cmdlist::enqueue_b4g4r4a4_readbacks_shared(
                    Arc::clone(&ctx.host),
                    fence,
                    ticket,
                    pending_rbs,
                );
            }
            let scheduled = std::mem::take(&mut seg.bop_writes);
            let gens = scheduler.note_bop_writes_scheduled(&scheduled);
            let queued_bops: Vec<QueuedBopWrite> = scheduled
                .into_iter()
                .zip(gens)
                .map(|(write, bop_gen)| QueuedBopWrite {
                    write,
                    pinner: seg.pinner.clone(),
                    bop_gen,
                    scheduler: seg.scheduler_weak.clone(),
                })
                .collect();
            let needs_worker = !queued_bops.is_empty()
                || !pending_uma_copies.is_empty()
                || !pending_query_resolves.is_empty()
                || has_shared_readbacks
                || deferred_retire.is_some();
            let mut deferred_retire_fallback: Option<DeferredBufferRetire> = None;
            if needs_worker {
                if let Some(worker) = tl.worker.as_ref() {
                    worker.enqueue(CompletionWorkItem {
                        fence_value: ticket,
                        uma_copies: pending_uma_copies,
                        query_resolves: pending_query_resolves,
                        bop_writes: queued_bops,
                        has_shared_readbacks,
                        deferred_retire,
                        after: ctx.writes.waited(),
                    });
                    tl.last_worker_ticket = ticket;
                } else {
                    deferred_retire_fallback = deferred_retire;
                }
            }
            let reaper = Arc::clone(&tl.reaper);
            drop(tl_guard);
            drop(_submit_gate);
            if let Some(mut ret) = deferred_retire_fallback {
                ret.extra_tickets.push((Arc::clone(&reaper), ticket));
                ret.wait_and_retire_sync(&ctx.host);
            }
            reaper.reap_completed();
            ctx.harvest_rt_timestamps();
            ctx.upload_tracker.reap_deferred(&*ctx.host);
            ctx.upload_tracker.evict_idle_inline_textures(&ctx.host);
            crate::trace::record_completed_gpu_submission();
            trace_queue_submit_ok(
                QueueDiagOperation::ExecuteCommandLists,
                ctx.desc,
                1,
                id_count,
                None,
            );
        }
        Err(error) => {
            if matches!(error, GpuError::DeviceLost) {
                tl.reaper.mark_failed_with_reason(true);
                if let Some(device_timeline) = ctx.upload_tracker.device_timeline() {
                    device_timeline.mark_queue_failed();
                }
            }
            drop(tl_guard);
            drop(_submit_gate);
            report_queue_diag_failure(
                QueueDiagOperation::ExecuteCommandLists,
                QueueDiagStage::Submit,
                ctx.desc,
                1,
                id_count,
                None,
                Some(true),
                &error,
            );
        }
    }
}

fn execute_queued_signal(ctx: &QueueSubmitContext, fence: &ID3D12Fence, value: u64) {
    let cmd = match ctx.acquire_sync_cmdlist() {
        Ok(cmd) => cmd,
        Err(error) => {
            if ctx.refused_by_quiet_exit(&error) {
                return;
            }
            report_queue_diag_failure(
                QueueDiagOperation::Signal,
                QueueDiagStage::CreateCommandList,
                ctx.desc,
                0,
                0,
                Some(value),
                None,
                &error,
            );
            return;
        }
    };
    fence.state.hold_until(value, ctx.writes.ahead());
    let res = (|| {
        ctx.host
            .begin_command_list(cmd)
            .map_err(|error| (QueueDiagStage::BeginCommandList, error))?;
        ctx.host
            .end_command_list(cmd)
            .map_err(|error| (QueueDiagStage::EndCommandList, error))?;
        ctx.host
            .submit(&SubmitDesc::new(&[cmd]).signalling(fence.state.id, value))
            .map_err(|error| (QueueDiagStage::Submit, error))
    })();
    ctx.release_sync_cmdlist(cmd, res.is_ok());
    match res {
        Ok(()) => {
            fence.state.notify_gpu_signal(value);
            trace_queue_submit_ok(QueueDiagOperation::Signal, ctx.desc, 1, 1, Some(value));
        }
        Err((stage, error)) => {
            if ctx.refused_by_quiet_exit(&error) {
                return;
            }
            report_queue_diag_failure(
                QueueDiagOperation::Signal,
                stage,
                ctx.desc,
                1,
                1,
                Some(value),
                None,
                &error,
            );
            fence.state.record_cpu_signal(value);
        }
    }
}

fn execute_queued_wait(ctx: &QueueSubmitContext, fence: &ID3D12Fence, value: u64) {
    let cmd = match ctx.acquire_sync_cmdlist() {
        Ok(cmd) => cmd,
        Err(error) => {
            if ctx.refused_by_quiet_exit(&error) {
                return;
            }
            report_queue_diag_failure(
                QueueDiagOperation::Wait,
                QueueDiagStage::CreateCommandList,
                ctx.desc,
                0,
                0,
                Some(value),
                None,
                &error,
            );
            return;
        }
    };
    let res = (|| {
        ctx.host
            .begin_command_list(cmd)
            .map_err(|error| (QueueDiagStage::BeginCommandList, error))?;
        ctx.host
            .end_command_list(cmd)
            .map_err(|error| (QueueDiagStage::EndCommandList, error))?;
        ctx.host
            .submit(&SubmitDesc::new(&[cmd]).waiting_on(fence.state.id, value))
            .map_err(|error| (QueueDiagStage::Submit, error))
    })();
    ctx.release_sync_cmdlist(cmd, res.is_ok());
    match res {
        Ok(()) => {
            ctx.writes.inherit(fence.state.writes_before(value));
            trace_queue_submit_ok(QueueDiagOperation::Wait, ctx.desc, 1, 1, Some(value));
        }
        Err((stage, error)) => {
            if ctx.refused_by_quiet_exit(&error) {
                return;
            }
            report_queue_diag_failure(
                QueueDiagOperation::Wait,
                stage,
                ctx.desc,
                1,
                1,
                Some(value),
                None,
                &error,
            );
        }
    }
}
