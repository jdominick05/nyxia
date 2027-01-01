//! Command-list submission, fence sync (`Signal`/`Wait`), and queue metadata slot handlers.

use std::ffi::c_void;
use std::mem::align_of;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use gantry_host_api::command::SubmitDesc;
use gantry_host_api::{CommandListId, FenceId, GpuError};

use crate::cmdlist::COMPUTE_SEGMENT_MAX_DISPATCHES;
use crate::cmdlist::ID3D12GraphicsCommandList;
use crate::com::{E_FAIL, E_INVALIDARG, HRESULT, S_OK};
use crate::device::DeviceOrigin;
use crate::fence::ID3D12Fence;
use crate::types::D3D12_COMMAND_QUEUE_DESC;

use super::chunks::submission_ends;
use super::completion::{
    COMPLETION_DROP_TIMEOUT, CompletionWorkItem, QueueCompletionWorker, QueueTimeline,
    QueuedBopWrite, QueuedGuestUmaCopy, QueuedQueryResolve, ScratchBufferReaper,
    execute_guest_uma_copies, execute_query_resolves, wait_fence_for_shutdown,
};
use super::diag::{
    QueueDiagOperation, QueueDiagStage, report_queue_diag_failure, trace_execute_command_lists_x,
    trace_queue_submit_ok, trace_resume_x, trace_suspend_x,
};
use super::{
    ChunkChainFence, CommandQueueState, ID3D12CommandQueue, QUEUE_TIMESTAMP_FREQUENCY_HZ,
    active_queues, is_active_queue,
};
use crate::frame_cost::{self, Category};
use crate::types::{D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY};

/// Failure details returned by [`submit_ids_possibly_chunked`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ChunkSubmitError {
    error: GpuError,
    /// Number of leading chunks accepted by `HostGpu::submit` before failure.
    submitted_prefix_chunks: usize,
    /// When `submitted_prefix_chunks > 0`, the `(chain_fence, target_value)` covering all
    /// accepted prefix chunks on the GPU.
    chain_wait_target: Option<(FenceId, u64)>,
}

/// Wait bounded on any prefix chunks already submitted to the host before returning from a failed
/// chunked `ExecuteCommandLists` so callers never drop staging/table buffers while partial GPU
/// work may still be in flight. Returns `true` when no prefix chunks were submitted or when the
/// chain fence confirmed completion.
fn quiesce_submitted_prefix_chunks(
    host: &dyn gantry_host_api::HostGpu,
    err: &ChunkSubmitError,
) -> bool {
    if err.submitted_prefix_chunks == 0 {
        return true;
    }
    match err.chain_wait_target {
        Some((chain_fence, chain_target)) => {
            wait_fence_for_shutdown(host, chain_fence, chain_target, COMPLETION_DROP_TIMEOUT)
        }
        None => false,
    }
}

/// Submit `ids` either in a single `HostGpu::submit` call or in the bounded chunks of
/// [`submission_ends`], chained asynchronously via `state.chunk_chain_fence` with zero CPU
/// `wait_fence` stalls. `dispatches` holds how many each segment recorded.
///
/// When chunking:
/// - Each chunk with `chunk_idx > 0` waits on `(chain_fence, prev)` where `prev` is the timeline
///   value signalled by `chunk_idx - 1`.
/// - Each non-final chunk signals `(chain_fence, next)`.
/// - The final chunk attaches `final_signal` (`(reaper_fence, ticket)`) when present, or signals
///   `(chain_fence, next)` when `final_signal` is `None` so queue teardown always has a fence
///   covering the final chunk's wait reference to `chain_fence`.
/// - `chain.last_submitted` advances only after `host.submit` returns `Ok(())`; on the first chunk
///   error submission stops immediately without submitting subsequent chunks or signalling
///   `final_signal`, and returns the accepted prefix count plus its covering chain fence target.
fn submit_ids_possibly_chunked(
    state: &CommandQueueState,
    ids: &[CommandListId],
    dispatches: &[u32],
    any_split_compute: bool,
    final_signal: Option<(FenceId, u64)>,
) -> Result<(), ChunkSubmitError> {
    struct SubmitCpuTimerGuard(Instant);
    impl Drop for SubmitCpuTimerGuard {
        fn drop(&mut self) {
            let ns = u64::try_from(self.0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            crate::trace::record_queue_submit_ns(ns);
        }
    }
    let _submit_cpu_timer = SubmitCpuTimerGuard(Instant::now());

    debug_assert_eq!(ids.len(), dispatches.len());
    let ends = submission_ends(dispatches, any_split_compute);
    if ends.len() <= 1 {
        let mut submit_desc = SubmitDesc::new(ids);
        if let Some((fence, value)) = final_signal {
            submit_desc = submit_desc.signalling(fence, value);
        }
        return state
            .host
            .submit(&submit_desc)
            .map_err(|error| ChunkSubmitError {
                error,
                submitted_prefix_chunks: 0,
                chain_wait_target: None,
            });
    }

    let mut chain_guard = state
        .chunk_chain_fence
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if chain_guard.is_none() {
        let fence = state
            .host
            .create_fence(0)
            .map_err(|error| ChunkSubmitError {
                error,
                submitted_prefix_chunks: 0,
                chain_wait_target: None,
            })?;
        *chain_guard = Some(ChunkChainFence {
            fence,
            last_submitted: 0,
        });
    }
    let Some(chain) = chain_guard.as_mut() else {
        return Err(ChunkSubmitError {
            error: GpuError::InvalidHandle,
            submitted_prefix_chunks: 0,
            chain_wait_target: None,
        });
    };
    let chain_fence = chain.fence;
    let mut start = 0;
    for (chunk_idx, &end) in ends.iter().enumerate() {
        let chunk = &ids[start..end];
        start = end;
        let is_last = chunk_idx + 1 == ends.len();
        let chain_wait_target = (chunk_idx > 0).then_some((chain_fence, chain.last_submitted));
        let mut submit_desc = SubmitDesc::new(chunk);
        if chunk_idx > 0 {
            submit_desc = submit_desc.waiting_on(chain_fence, chain.last_submitted);
        }
        let next_chain_val = if is_last {
            if let Some((reaper_fence, ticket)) = final_signal {
                submit_desc = submit_desc.signalling(reaper_fence, ticket);
                None
            } else {
                let next = chain
                    .last_submitted
                    .checked_add(1)
                    .ok_or(ChunkSubmitError {
                        error: GpuError::OutOfRange,
                        submitted_prefix_chunks: chunk_idx,
                        chain_wait_target,
                    })?;
                submit_desc = submit_desc.signalling(chain_fence, next);
                Some(next)
            }
        } else {
            let next = chain
                .last_submitted
                .checked_add(1)
                .ok_or(ChunkSubmitError {
                    error: GpuError::OutOfRange,
                    submitted_prefix_chunks: chunk_idx,
                    chain_wait_target,
                })?;
            submit_desc = submit_desc.signalling(chain_fence, next);
            Some(next)
        };
        state
            .host
            .submit(&submit_desc)
            .map_err(|error| ChunkSubmitError {
                error,
                submitted_prefix_chunks: chunk_idx,
                chain_wait_target,
            })?;
        if let Some(next) = next_chain_val {
            chain.last_submitted = next;
        }
    }
    Ok(())
}

/// Submit one pre-submit copy command list on `obj`'s timeline fence and record its ticket.
///
/// On success `cmd` is still the caller's to destroy; on an error it has been destroyed.
fn submit_queue_copy_cmd(
    obj: &ID3D12CommandQueue,
    cmd: CommandListId,
) -> Result<(Arc<ScratchBufferReaper>, u64), GpuError> {
    let mut tl_guard = obj.state.timeline.lock().unwrap_or_else(|p| p.into_inner());
    if tl_guard.is_none() {
        let fence = match obj.state.host.create_fence(0) {
            Ok(f) => f,
            Err(error) => {
                drop(tl_guard);
                obj.state.host.destroy_command_list(cmd);
                return Err(error);
            }
        };
        let reaper = Arc::new(ScratchBufferReaper::new(Arc::clone(&obj.state.host), fence));
        if let Some(device_timeline) = obj.state.upload_tracker.device_timeline() {
            device_timeline.register_queue(&reaper);
        }
        *tl_guard = Some(QueueTimeline {
            reaper,
            next_ticket: 1,
            last_worker_ticket: 0,
            worker: None,
        });
        obj.state.has_timeline.store(true, Ordering::Release);
    }
    let Some(tl) = tl_guard.as_mut() else {
        drop(tl_guard);
        obj.state.host.destroy_command_list(cmd);
        return Err(GpuError::InvalidHandle);
    };
    if tl.reaper.is_failed() {
        drop(tl_guard);
        obj.state.host.destroy_command_list(cmd);
        return Err(GpuError::DeviceLost);
    }
    let ticket = tl.next_ticket;
    let fence = tl.reaper.fence();
    let submit_res = obj
        .state
        .host
        .submit(&SubmitDesc::new(&[cmd]).signalling(fence, ticket));
    if let Err(error) = submit_res {
        if matches!(error, GpuError::DeviceLost) {
            tl.reaper.mark_failed_with_reason(true);
            if let Some(device_timeline) = obj.state.upload_tracker.device_timeline() {
                device_timeline.mark_queue_failed();
            }
        }
        drop(tl_guard);
        obj.state.host.destroy_command_list(cmd);
        return Err(error);
    }
    tl.next_ticket = tl.next_ticket.saturating_add(1);
    tl.reaper.record_submitted(ticket);
    Ok((Arc::clone(&tl.reaper), ticket))
}

/// [`submit_queue_copy_cmd`] and a bounded wait for the GPU to finish it (`#1084`, `#1095`).
///
/// Takes ownership of `cmd` and destroys it on completion, pre-submit error, or `DeviceLost`
/// (leaving `cmd` alive on non-`DeviceLost` wait failure while the GPU may still execute it).
fn submit_and_wait_queue_copy_cmd(
    obj: &ID3D12CommandQueue,
    cmd: CommandListId,
    timeout: std::time::Duration,
) -> Result<(usize, u64), GpuError> {
    let (reaper, ticket) = submit_queue_copy_cmd(obj, cmd)?;
    let reaper_key = Arc::as_ptr(&reaper) as usize;
    match reaper.wait_for_ticket_gpu(ticket, timeout) {
        Ok(()) => {
            obj.state.host.destroy_command_list(cmd);
            Ok((reaper_key, ticket))
        }
        Err(error) => {
            if matches!(error, GpuError::DeviceLost) {
                reaper.mark_failed_with_reason(true);
                if let Some(device_timeline) = obj.state.upload_tracker.device_timeline() {
                    device_timeline.mark_queue_failed();
                }
                obj.state.host.destroy_command_list(cmd);
            }
            Err(error)
        }
    }
}

/// Whether `ptr` is a command list of a device in shadow-arena mode.
fn is_shadow_arena_list(ptr: *mut c_void) -> bool {
    // SAFETY: `ExecuteCommandLists` callers pass null or live `ID3D12GraphicsCommandList`
    // pointers. `from_raw` checks only for null, so any other pointer has to be such a list.
    unsafe { ID3D12GraphicsCommandList::from_raw(ptr) }.is_some_and(|cl| {
        cl.state.rt_control.diag_psb_uma_mode() == crate::rt_control::DiagPsbUmaMode::ShadowArena
    })
}

/// Whether one of `lists` can read arbitrary slots of a shader-visible descriptor heap
/// (directly-indexed root signature / PSO, or unknown root-signature metadata on a draw/dispatch).
fn needs_full_descriptor_heap_scan(obj: &ID3D12CommandQueue, lists: &[*mut c_void]) -> bool {
    obj.state.device_origin == DeviceOrigin::Xbox
        && lists.iter().any(|&ptr| {
            // SAFETY: As in `is_shadow_arena_list`.
            unsafe { ID3D12GraphicsCommandList::from_raw(ptr) }
                .is_some_and(|cl| cl.state.uses_directly_indexed_heap())
        })
}

/// Whether one of `lists` can read a descriptor heap that the title fills in memory (either via
/// direct heap indexing or via bound descriptor tables).
fn reads_descriptor_heaps(obj: &ID3D12CommandQueue, lists: &[*mut c_void]) -> bool {
    obj.state.device_origin == DeviceOrigin::Xbox
        && lists.iter().any(|&ptr| {
            // SAFETY: As in `is_shadow_arena_list`.
            unsafe { ID3D12GraphicsCommandList::from_raw(ptr) }.is_some_and(|cl| {
                cl.state.uses_directly_indexed_heap() || cl.state.has_bound_table_ranges()
            })
        })
}

/// Collect host descriptor heap IDs that need full submit-time scanning across `lists`.
///
/// Returns `None` when any directly-indexed list has unknown bound heaps so callers fall back
/// to scanning all shader-visible heaps on the device.
fn collect_full_scan_heap_ids(
    lists: &[&ID3D12GraphicsCommandList],
) -> Option<std::collections::HashSet<gantry_host_api::DescriptorHeapId>> {
    let mut ids = std::collections::HashSet::new();
    let mut saw_direct = false;
    for cl in lists {
        if !cl.state.uses_directly_indexed_heap() {
            continue;
        }
        saw_direct = true;
        ids.extend(cl.state.snapshot_bound_shader_visible_heap_ids()?);
    }
    (saw_direct && !ids.is_empty()).then_some(ids)
}

/// Raw-pointer counterpart to [`collect_full_scan_heap_ids`] for the upload-overlap path.
fn collect_full_scan_heap_ids_raw(
    lists: &[*mut c_void],
) -> Option<std::collections::HashSet<gantry_host_api::DescriptorHeapId>> {
    let mut ids = std::collections::HashSet::new();
    let mut saw_direct = false;
    for &ptr in lists {
        // SAFETY: As in `is_shadow_arena_list`.
        let Some(cl) = (unsafe { ID3D12GraphicsCommandList::from_raw(ptr) }) else {
            continue;
        };
        if !cl.state.uses_directly_indexed_heap() {
            continue;
        }
        saw_direct = true;
        ids.extend(cl.state.snapshot_bound_shader_visible_heap_ids()?);
    }
    (saw_direct && !ids.is_empty()).then_some(ids)
}

/// Mirror descriptor heaps needed by `lists`: run a full shader-visible heap scan only when at
/// least one list can directly index a heap (filtered to heaps actually bound by the submitted
/// lists when all such lists report known bindings); otherwise sync only the bound table ranges.
fn sync_submission_descriptor_heaps(
    obj: &ID3D12CommandQueue,
    lists: &[&ID3D12GraphicsCommandList],
    synced_heaps: &mut Option<std::collections::HashSet<usize>>,
) {
    frame_cost::add_descriptor_submission();
    let needs_full = lists.iter().any(|cl| cl.state.uses_directly_indexed_heap());
    let needs_tables = lists.iter().any(|cl| cl.state.has_bound_table_ranges());
    if needs_full || needs_tables {
        let covered = if needs_full {
            synced_heaps.take().unwrap_or_else(|| {
                let only_ids = collect_full_scan_heap_ids(lists);
                obj.state
                    .descriptors
                    .sync_shader_visible_heaps_filtered(&*obj.state.host, only_ids.as_ref())
            })
        } else {
            std::collections::HashSet::new()
        };
        for cl in lists {
            for (heap, start_slot, count) in cl.state.snapshot_bound_table_ranges() {
                if covered.contains(&(Arc::as_ptr(&heap) as usize)) {
                    continue;
                }
                obj.state.descriptors.sync_heap_range(
                    &*obj.state.host,
                    &heap,
                    start_slot,
                    count,
                    "table",
                );
            }
        }
    } else {
        frame_cost::add_descriptor_heapless_submission();
    }
}

/// Mark `obj`'s queue timeline reaper and shared device timeline as failed after `DeviceLost`.
fn mark_queue_device_lost(obj: &ID3D12CommandQueue) {
    let tl_guard = obj.state.timeline.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(tl) = tl_guard.as_ref() {
        tl.reaper.mark_failed_with_reason(true);
    }
    drop(tl_guard);
    if let Some(device_timeline) = obj.state.upload_tracker.device_timeline() {
        device_timeline.mark_queue_failed();
    }
}

nyxia_guest_fn! {
/// Xbox `ID3D12CommandQueue::SuspendX` handler (vtable slot `23`, discovery index `4`,
/// byte offset `0xB8`).
///
/// Validates `this` via [`is_active_queue`], emits a capped privacy-safe trace when
/// `NYXIA_TRACE_D3D12` is set, and returns `S_OK`.
pub(super) unsafe extern "win64" fn xbox_queue_suspend_x(
    this: *mut c_void,
    flags: usize,
    _arg2: usize,
    _arg3: usize,
) -> i32 {
    let flag_bits = flags as u32;
    if !is_active_queue(this) {
        trace_suspend_x(flag_bits, E_INVALIDARG);
        return E_INVALIDARG;
    }
    trace_suspend_x(flag_bits, S_OK);
    S_OK
}
}

nyxia_guest_fn! {
/// Xbox `ID3D12CommandQueue::ResumeX` handler (vtable slot `24`, discovery index `5`,
/// byte offset `0xC0`).
///
/// Validates `this` via [`is_active_queue`], emits a capped privacy-safe trace when
/// `NYXIA_TRACE_D3D12` is set, and returns `S_OK`.
pub(super) unsafe extern "win64" fn xbox_queue_resume_x(
    this: *mut c_void,
    _arg1: usize,
    _arg2: usize,
    _arg3: usize,
) -> i32 {
    if !is_active_queue(this) {
        trace_resume_x(E_INVALIDARG);
        return E_INVALIDARG;
    }
    trace_resume_x(S_OK);
    S_OK
}
}

nyxia_guest_fn! {
/// Xbox `ID3D12CommandQueue::ExecuteCommandListsX` handler (vtable slot `35`, discovery index
/// `16`, byte offset `0x118`).
///
/// Validates `this` via [`is_active_queue`], rejects `num_command_lists > 0` with a null
/// `command_lists` pointer, delegates non-empty submissions to `queue_execute_command_lists`,
/// emits a capped privacy-safe trace when `NYXIA_TRACE_D3D12` is set, and returns `S_OK`.
pub(super) unsafe extern "win64" fn xbox_queue_execute_command_lists_x(
    this: *mut c_void,
    num_command_lists: u32,
    command_lists: *const *mut c_void,
    frame_pipeline_token: u64,
    flags: u32,
) -> HRESULT {
    if !is_active_queue(this) {
        trace_execute_command_lists_x(num_command_lists, frame_pipeline_token, flags, E_INVALIDARG);
        return E_INVALIDARG;
    }
    if num_command_lists > 0 && command_lists.is_null() {
        trace_execute_command_lists_x(num_command_lists, frame_pipeline_token, flags, E_INVALIDARG);
        return E_INVALIDARG;
    }
    if num_command_lists > 0 {
        // SAFETY: Caller passes `num_command_lists` valid command-list pointers when non-zero;
        // `queue_execute_command_lists` validates each element pointer and closed state.
        unsafe { queue_execute_command_lists(this, num_command_lists, command_lists) };
    }
    trace_execute_command_lists_x(num_command_lists, frame_pipeline_token, flags, S_OK);
    S_OK
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_execute_command_lists(
    this: *mut c_void,
    num_command_lists: u32,
    command_lists: *const *mut c_void,
) {
    // SAFETY: Valid `ID3D12CommandQueue` pointer.
    let Some(obj) = (unsafe { ID3D12CommandQueue::from_raw(this) }) else {
        return;
    };
    if num_command_lists == 0 || command_lists.is_null() {
        return;
    }
    if obj.state.quiet_exit() {
        return;
    }
    let _cost = frame_cost::scope(Category::Submit);
    let _queue = frame_cost::queue_label(match obj.state.desc.ty {
        D3D12_COMMAND_LIST_TYPE_COMPUTE => "compute",
        D3D12_COMMAND_LIST_TYPE_COPY => "copy",
        _ => "direct",
    });
    // SAFETY: Caller passes `num_command_lists` valid `ID3D12GraphicsCommandList` pointers.
    let slice = unsafe { std::slice::from_raw_parts(command_lists, num_command_lists as usize) };
    let submit_arena = obj
        .state
        .upload_tracker
        .shadow_arena()
        .and_then(|w| w.upgrade());
    // One shadow-mode submission at a time per arena, from before its first change of shadow
    // ownership until `host.submit` (`#1167`). Other batches never wait for it.
    let submit_gate = submit_arena
        .as_deref()
        .filter(|_| slice.iter().any(|&ptr| is_shadow_arena_list(ptr)))
        .map(|sa| sa.lock_submit_gate());
    // Diagnostic-only Loop 3 late-write rescan, before the upload flush (`#1147`).
    if crate::cmdlist::shadow_arena::late_write_probes_pending()
        && let Some(sa) = obj
            .state
            .upload_tracker
            .shadow_arena()
            .and_then(|w| w.upgrade())
    {
        let _cost = frame_cost::scope(Category::DiagLateWrite);
        // SAFETY: Caller passes `num_command_lists` valid `ID3D12GraphicsCommandList` pointers,
        // and no recording lock is held here.
        unsafe {
            crate::cmdlist::recheck_loop3_late_writes(
                &sa,
                std::slice::from_raw_parts(command_lists, num_command_lists as usize),
            );
        }
    }
    // Flush any persistently-mapped Upload buffers before submitting GPU work, and send the new
    // textures still on the first-upload list. A texture queued after this point can be read by
    // this submission only if its descriptor is written after ExecuteCommandLists began. On
    // hardware that write races the GPU's read of the slot, unless the title holds the queue with
    // a Wait and releases it after the write; such a texture goes up at the next submission.
    //
    // Meanwhile this thread brings the descriptor heaps up to date. Neither needs the other, only
    // the submission needs both. With a shadow arena the steps in between change what the
    // descriptors say, so the heaps follow them.
    let shadows = submit_gate.is_some() || submit_arena.as_deref().is_some_and(|sa| sa.has_any());
    // Pin a device-timeline epoch strictly BEFORE any submit-time descriptor-heap sync so buffers
    // observed during `sync_all_shader_visible_heaps` / `sync_heap_range` cannot be destroyed until
    // this submission completes (even if a list did not pin during recording).
    let submit_sync_epoch = if obj.state.device_origin == DeviceOrigin::Xbox
        && reads_descriptor_heaps(obj, slice)
    {
        Some(crate::cmdlist::ReplayEpochPinGuard::pin(
            obj.state.upload_tracker.device_timeline().cloned(),
        ))
    } else {
        None
    };
    let (flushed, mut synced_heaps) = if !shadows && needs_full_descriptor_heap_scan(obj, slice) {
        let only_ids = collect_full_scan_heap_ids_raw(slice);
        let sync = || {
            let _cost = frame_cost::scope(Category::Descriptors);
            let descriptors = &obj.state.descriptors;
            Some(descriptors.sync_shader_visible_heaps_filtered(&*obj.state.host, only_ids.as_ref()))
        };
        obj.state.upload_tracker.flush_all_mapped_beside(sync)
    } else {
        let _cost = frame_cost::scope(Category::Upload);
        (obj.state.upload_tracker.flush_all_mapped(), None)
    };
    if let Err(error) = flushed {
        report_queue_diag_failure(
            QueueDiagOperation::ExecuteCommandLists,
            QueueDiagStage::FlushUploads,
            obj.state.desc,
            num_command_lists,
            0,
            None,
            None,
            &error,
        );
        return;
    }
    // Reconcile coherent zero-copy UMA CPU writes over active `Shadow` 4 KiB pages at submit
    // boundary (`#1066`, zero-cost atomic fast path when no shadows exist).
    if let Some(sa) = submit_arena.as_deref()
        && sa.has_any()
    {
        sa.advance_reconcile_epoch();
        crate::rt_control::shadow_late_pages::note_execute();
        // The walk changes ownership. A batch outside shadow mode, whose lists read guest
        // memory, leaves it to a later reconcile while a submission holds the gate.
        let free_gate = match submit_gate {
            Some(_) => None,
            None => sa.try_lock_submit_gate(),
        };
        if submit_gate.is_some() || free_gate.is_some() {
            let _ = sa.reconcile_coherent_cpu_writes();
        }
    }
    if let Some(sa) = submit_arena.as_deref() {
        sa.report_extent_diag_if_due();
    }
    // Submit-time Loop 3 scan (`#1157`), before any list is materialized. One atomic load when
    // no list holds a scan record.
    let mut submit_scan = None;
    if let Some(sa) = submit_arena.as_deref() {
        let _cost = frame_cost::scope(Category::DiagSubmitScan);
        // SAFETY: Caller passes valid command-list pointers, and no recording, timeline or
        // heap-gate lock is held here.
        let scanned = unsafe {
            crate::cmdlist::shadow_arena::run_submit_scans(sa, slice, |copy_cmd, timeout| {
                submit_and_wait_queue_copy_cmd(obj, copy_cmd, timeout).map(|_| ())
            })
        };
        match scanned {
            Ok(batch) => submit_scan = batch,
            Err(error) => {
                mark_queue_device_lost(obj);
                report_queue_diag_failure(
                    QueueDiagOperation::ExecuteCommandLists,
                    QueueDiagStage::ShadowPreSubmitFlush,
                    obj.state.desc,
                    num_command_lists,
                    0,
                    None,
                    None,
                    &error,
                );
                return;
            }
        }
    }
    let queue_has_deferred = obj
        .state
        .value_sync_scheduler
        .has_queued_for_queue(obj.state.queue_id);
    let any_value_waits = slice.iter().any(|&ptr| {
        // SAFETY: Valid `ID3D12GraphicsCommandList` pointers or null.
        unsafe { ID3D12GraphicsCommandList::from_raw(ptr) }
            .is_some_and(|cl| cl.state.has_value_waits())
    });
    if queue_has_deferred || any_value_waits {
        enum SyncListPlan {
            Direct,
            Replayed {
                segs: Vec<crate::cmdlist::MaterializedSyncSegment>,
                boundary_group: Option<u64>,
                va_uploads: Vec<crate::cmdlist::VaTableUpload>,
                replay_epoch: crate::cmdlist::ReplayEpochPinGuard,
            },
        }
        let destroy_replayed_plans = |plans: Vec<SyncListPlan>| {
            for plan in plans {
                if let SyncListPlan::Replayed { segs, .. } = plan {
                    for seg in segs {
                        obj.state.host.destroy_command_list(seg.id);
                    }
                }
            }
        };
        let mut validated_sync_lists: Vec<&ID3D12GraphicsCommandList> =
            Vec::with_capacity(slice.len());
        let mut list_plans: Vec<SyncListPlan> = Vec::with_capacity(slice.len());
        let mut boundary_guard;
        let mut scan_replays;
        // Phase 1: validate all lists and materialize ONLY lists that require replay. Recorded
        // segments, VA-table uploads, and RT timestamps of `Direct` lists stay untouched until
        // after all validation and pre-submit copy/reconcile steps succeed.
        'sync_mat: loop {
            validated_sync_lists.clear();
            list_plans.clear();
            boundary_guard =
                crate::frame_inspect::PendingBoundaryGuard::new(Arc::clone(&obj.state.host));
            scan_replays = 0u64;
            let watched_capture = crate::frame_inspect::is_capturing()
                && crate::frame_inspect::has_watched_textures();
            for (idx, &ptr) in slice.iter().enumerate() {
                // SAFETY: Valid `ID3D12GraphicsCommandList` pointer.
                let Some(cl) = (unsafe { ID3D12GraphicsCommandList::from_raw(ptr) }) else {
                    destroy_replayed_plans(list_plans);
                    crate::trace::trace_queue_cmdlist_skipped(
                        "null_or_invalid_cmdlist",
                        idx as u32,
                        num_command_lists,
                    );
                    return;
                };
                let Some((segs, resubmitted)) = cl.state.collect_closed_segments_for_submit()
                else {
                    destroy_replayed_plans(list_plans);
                    crate::trace::trace_queue_cmdlist_skipped(
                        "not_closed",
                        idx as u32,
                        num_command_lists,
                    );
                    return;
                };
                let dup_in_batch = validated_sync_lists
                    .iter()
                    .any(|prev| std::ptr::eq(*prev, cl));
                let needs_resubmit_replay = resubmitted || dup_in_batch;
                let scan_replay = submit_scan
                    .as_ref()
                    .is_some_and(|scan| scan.forces_replay(idx));
                if scan_replay {
                    scan_replays += 1;
                }
                let needs_replay =
                    needs_resubmit_replay || scan_replay || watched_capture || segs.is_empty();
                if needs_replay {
                    let _cost = frame_cost::scope(if crate::frame_inspect::is_capturing() {
                        Category::DiagCapture
                    } else if needs_resubmit_replay {
                        Category::Replay
                    } else {
                        Category::DiagSubmitScan
                    });
                    match cl.state.materialize_sync_segments_for_submit() {
                        Ok((segs, boundary_group, va_uploads, replay_epoch)) => {
                            if let Some(group) = boundary_group {
                                boundary_guard.push(group);
                            }
                            validated_sync_lists.push(cl);
                            list_plans.push(SyncListPlan::Replayed {
                                segs,
                                boundary_group,
                                va_uploads,
                                replay_epoch,
                            });
                        }
                        Err(error) => {
                            destroy_replayed_plans(std::mem::take(&mut list_plans));
                            if let Some(scan) = submit_scan.take()
                                && let Some(sa) = submit_arena.as_deref()
                            {
                                scan.revert(sa);
                                continue 'sync_mat;
                            }
                            report_queue_diag_failure(
                                QueueDiagOperation::ExecuteCommandLists,
                                QueueDiagStage::Replay,
                                obj.state.desc,
                                num_command_lists,
                                0,
                                None,
                                Some(true),
                                &error,
                            );
                            return;
                        }
                    }
                } else {
                    validated_sync_lists.push(cl);
                    list_plans.push(SyncListPlan::Direct);
                }
            }
            break;
        }
        if scan_replays > 0 {
            crate::trace::record_diag_shadow_submit_scan(&crate::trace::ShadowSubmitScanCounts {
                lists_replayed: scan_replays,
                ..crate::trace::ShadowSubmitScanCounts::default()
            });
        }
        // Phase 2: descriptor heap sync and shadow-arena pre-submit copies/reconciliation. Any
        // error here destroys only materialized replay handles; `Direct` lists remain unmutated.
        if obj.state.device_origin == DeviceOrigin::Xbox {
            let descriptor_cost = frame_cost::scope(Category::Descriptors);
            sync_submission_descriptor_heaps(obj, &validated_sync_lists, &mut synced_heaps);
            drop(descriptor_cost);
        }
        let batch_shadow_arena = obj
            .state
            .upload_tracker
            .shadow_arena()
            .and_then(|w| w.upgrade())
            .or_else(|| {
                validated_sync_lists
                    .iter()
                    .find_map(|cl| cl.state.shadow_arena().cloned())
            });
        let mut referenced_shadow_heaps: Vec<Arc<crate::heap::HeapEntry>> = Vec::new();
        if let Some(sa) = batch_shadow_arena.as_deref() {
            let copied = {
                let _cost = frame_cost::scope(Category::ShadowCopy);
                sa.flush_pre_submit_copies(&*obj.state.host, |copy_cmd, timeout, must_wait| {
                    if must_wait {
                        submit_and_wait_queue_copy_cmd(obj, copy_cmd, timeout)?;
                        return Ok(None);
                    }
                    let submitted = submit_queue_copy_cmd(obj, copy_cmd)?;
                    obj.state.host.destroy_command_list(copy_cmd);
                    Ok(Some(submitted))
                })
            };
            if let Err(error) = copied {
                if matches!(error, GpuError::DeviceLost) {
                    mark_queue_device_lost(obj);
                }
                destroy_replayed_plans(list_plans);
                report_queue_diag_failure(
                    QueueDiagOperation::ExecuteCommandLists,
                    QueueDiagStage::ShadowPreSubmitFlush,
                    obj.state.desc,
                    num_command_lists,
                    0,
                    None,
                    Some(true),
                    &error,
                );
                return;
            }
            let sa_has_any = sa.has_any();
            let mut collected: Vec<Arc<crate::heap::HeapEntry>> = Vec::new();
            let mut any_patched = false;
            for cl in &validated_sync_lists {
                for h in cl.state.snapshot_referenced_cbv_srv_uav_heaps() {
                    if h.has_shadow_patched_slots() {
                        any_patched = true;
                    }
                    if !collected.iter().any(|e| Arc::ptr_eq(e, &h)) {
                        collected.push(h);
                    }
                }
            }
            if !collected.is_empty() && (sa_has_any || any_patched) {
                let outcome = crate::cmdlist::shadow_arena::reconcile_heaps_for_submit(
                    &*obj.state.host,
                    &collected,
                    sa,
                    |gap_cmd, timeout| submit_and_wait_queue_copy_cmd(obj, gap_cmd, timeout),
                );
                if outcome == crate::cmdlist::shadow_arena::SubmitHeapReconcileOutcome::DeviceLost {
                    mark_queue_device_lost(obj);
                    destroy_replayed_plans(list_plans);
                    return;
                }
            }
            referenced_shadow_heaps = collected;
        }
        // Phase 3: point of no return — transfer direct segment handles (with their pending
        // VA-table uploads and RT timestamps) and enqueue all segments onto `ValueSyncScheduler`.
        let submission = crate::skip_ledger::next_submission();
        if crate::skip_ledger::any_skip() {
            let frame = obj.state.presented_frame_count();
            for cl in &validated_sync_lists {
                cl.state.stamp_skips(frame, submission);
            }
        }
        let queue_ctx = obj.state.queue_submit_ctx();
        let is_shadow_mode = submit_gate.is_some();
        let shared_shadow_heaps = Arc::new(referenced_shadow_heaps);
        let mut submit_sync_epoch = submit_sync_epoch;
        let last_list_idx = validated_sync_lists.len().saturating_sub(1);
        let mut deferred_all: Vec<super::value_sync::DeferredSegment> = Vec::new();
        for (list_idx, (cl, plan)) in validated_sync_lists.iter().zip(list_plans).enumerate() {
            let (segs, boundary_group, va_uploads, replay_epoch, recording_epoch) = match plan {
                SyncListPlan::Replayed {
                    segs,
                    boundary_group,
                    va_uploads,
                    replay_epoch,
                } => {
                    cl.state.mark_submitted();
                    cl.state.discard_recorded_uploads_after_replay();
                    let recording_epoch = cl.state.take_recording_epoch_guard();
                    (
                        segs,
                        boundary_group,
                        va_uploads,
                        Some(replay_epoch),
                        recording_epoch,
                    )
                }
                SyncListPlan::Direct => {
                    if let Some((segs, va_uploads, rt_timestamps)) =
                        cl.state.take_recorded_sync_segments_for_submit()
                    {
                        cl.state.mark_submitted();
                        let mut recording_epoch = cl.state.take_recording_epoch_guard();
                        if !rt_timestamps.is_empty() {
                            if let Some(guard) = recording_epoch.as_mut() {
                                guard.attach_rt_timestamps(
                                    cl.state.rt_timestamps.clone(),
                                    rt_timestamps,
                                );
                            } else {
                                recording_epoch =
                                    Some(crate::cmdlist::ReplayEpochPinGuard::with_rt_timestamps(
                                        cl.state.rt_timestamps.clone(),
                                        rt_timestamps,
                                    ));
                            }
                        }
                        (segs, None, va_uploads, None, recording_epoch)
                    } else {
                        // Fallback if a concurrent Reset took/changed segment ownership between
                        // Phase 1 and Phase 3.
                        let _cost = frame_cost::scope(Category::Replay);
                        match cl.state.materialize_sync_segments_for_submit() {
                            Ok((segs, boundary_group, va_uploads, replay_epoch)) => {
                                if let Some(group) = boundary_group {
                                    boundary_guard.push(group);
                                }
                                cl.state.mark_submitted();
                                cl.state.discard_recorded_uploads_after_replay();
                                let recording_epoch = cl.state.take_recording_epoch_guard();
                                (
                                    segs,
                                    boundary_group,
                                    va_uploads,
                                    Some(replay_epoch),
                                    recording_epoch,
                                )
                            }
                            Err(error) => {
                                report_queue_diag_failure(
                                    QueueDiagOperation::ExecuteCommandLists,
                                    QueueDiagStage::Replay,
                                    obj.state.desc,
                                    num_command_lists,
                                    0,
                                    None,
                                    Some(true),
                                    &error,
                                );
                                continue;
                            }
                        }
                    }
                }
            };
            let query = cl.state.virtual_allocation_query();
            let pinner = cl.state.memory_pinner();
            let cl_shadow_arena = cl.state.shadow_arena().cloned();
            let pending_rbs = cl.state.snapshot_pending_b4g4r4a4_readbacks();
            let pending_uma_copies: Vec<QueuedGuestUmaCopy> = cl
                .state
                .snapshot_pending_uma_copies()
                .into_iter()
                .map(|copy| QueuedGuestUmaCopy {
                    copy,
                    query: query.clone(),
                    pinner: pinner.clone(),
                    shadow_arena: cl_shadow_arena.clone(),
                })
                .collect();
            let pending_query_resolves: Vec<QueuedQueryResolve> = cl
                .state
                .snapshot_pending_query_resolves()
                .into_iter()
                .map(|resolve| QueuedQueryResolve {
                    resolve,
                    query: query.clone(),
                    pinner: pinner.clone(),
                    shadow_arena: cl_shadow_arena.clone(),
                })
                .collect();
            let xbox_texture_transitions = cl.state.snapshot_xbox_texture_transitions();
            let texture_state_transitions = cl.state.snapshot_texture_state_transitions();
            let has_scratch = cl.state.has_scratch_buffers();
            let split_compute = cl.state.has_split_compute_segments();
            let submitted_reset_gen = cl.state.begin_deferred_submission();
            let retained_handles = cl.state.snapshot_retained_handles();
            // SAFETY: `cl` is a live validated `ID3D12GraphicsCommandList` COM object.
            let cl_for_epoch_and_scratch = unsafe {
                crate::com::ComPtr::from_raw_addref(
                    (*cl as *const ID3D12GraphicsCommandList).cast_mut(),
                )
            }
            .map(super::value_sync::SendComPtr);
            let frame_inspect = if crate::frame_inspect::is_capturing() {
                let (ops, skips, heaps) = cl.state.snapshot_for_frame_inspect();
                let indirects = cl.state.snapshot_indirect_captures_for_frame_inspect();
                Some(super::value_sync::DeferredFrameInspect {
                    ops,
                    skips,
                    indirects,
                    heaps,
                    boundary_group,
                })
            } else {
                None
            };
            let list_sync_epoch = if list_idx == last_list_idx {
                submit_sync_epoch.take()
            } else {
                None
            };
            let seg_count = segs.len().max(1);
            let shared = Arc::new(super::value_sync::SharedListSubmissionMeta {
                host: Arc::clone(&obj.state.host),
                va_uploads: std::sync::Mutex::new(va_uploads),
                replay_epoch: std::sync::Mutex::new(replay_epoch),
                recording_epoch: std::sync::Mutex::new(recording_epoch),
                submit_sync_epoch: std::sync::Mutex::new(list_sync_epoch),
                _retained_handles: retained_handles,
                shadow_arena: batch_shadow_arena.clone(),
                is_shadow_mode,
                referenced_shadow_heaps: Arc::clone(&shared_shadow_heaps),
                xbox_texture_transitions,
                texture_state_transitions,
                pending_rbs: std::sync::Mutex::new(pending_rbs),
                pending_uma_copies: std::sync::Mutex::new(pending_uma_copies),
                pending_query_resolves: std::sync::Mutex::new(pending_query_resolves),
                cl_for_epoch_and_scratch,
                has_scratch,
                submitted_reset_gen,
                last_submitted_ticket: std::sync::Mutex::new(None),
                deferred_released: std::sync::atomic::AtomicBool::new(false),
                frame_inspect: std::sync::Mutex::new(frame_inspect),
                remaining_segments: std::sync::atomic::AtomicUsize::new(seg_count),
            });
            for seg in segs {
                deferred_all.push(super::value_sync::DeferredSegment {
                    queue_ctx: queue_ctx.clone(),
                    cmd_id: Some(seg.id),
                    value_waits: seg.value_waits,
                    bop_writes: seg.bop_writes,
                    dispatch_count: seg.dispatch_count,
                    split_compute,
                    pinner: pinner.clone(),
                    va_query: query.clone(),
                    scheduler_weak: Some(Arc::downgrade(&obj.state.value_sync_scheduler)),
                    shared: Arc::clone(&shared),
                });
            }
        }
        // Ownership of any frame-inspector boundary groups transferred into `deferred_all`.
        std::mem::forget(boundary_guard);
        obj.state
            .value_sync_scheduler
            .enqueue_segments(obj.state.queue_id, deferred_all);
        drop(submit_gate);
        obj.state.value_sync_scheduler.drain_ready();
        return;
    }
    let mut ids = Vec::new();
    // How many dispatches each of `ids` recorded.
    let mut dispatches: Vec<u32> = Vec::new();
    let mut validated_lists: Vec<&ID3D12GraphicsCommandList> = Vec::with_capacity(slice.len());
    // Whether each validated list runs replayed segments instead of its recorded ones.
    let mut replayed: Vec<bool> = Vec::with_capacity(slice.len());
    let mut pending_replays: Vec<(
        &ID3D12GraphicsCommandList,
        Vec<gantry_host_api::CommandListId>,
    )> = Vec::new();
    let mut pending_replay_va_uploads: Vec<crate::cmdlist::VaTableUpload> = Vec::new();
    let mut pending_replay_epochs: Vec<crate::cmdlist::ReplayEpochPinGuard> = Vec::new();
    let mut any_resubmitted;
    // Lists replayed only because of the submit-time Loop 3 scan.
    let mut scan_replays;
    // Frame-inspector pass-boundary sample groups per validated list (aligned with
    // `validated_lists`); any group still pending when this function returns without having been
    // harvested (failed materialize/submit) is discarded together with its staging buffers.
    let mut boundary_groups: Vec<Option<u64>> = Vec::with_capacity(slice.len());
    let mut boundary_guard;
    let destroy_pending_replays = |pending: Vec<(
        &ID3D12GraphicsCommandList,
        Vec<gantry_host_api::CommandListId>,
    )>| {
        for (cl, replay_ids) in pending {
            for id in replay_ids {
                cl.state.host.destroy_command_list(id);
            }
        }
    };
    // Runs a second time only after a replay failure undid this call's submit-time promotions.
    'materialize: loop {
        ids.clear();
        dispatches.clear();
        validated_lists.clear();
        replayed.clear();
        pending_replay_va_uploads.clear();
        pending_replay_epochs.clear();
        boundary_groups.clear();
        any_resubmitted = false;
        scan_replays = 0u64;
        boundary_guard =
            crate::frame_inspect::PendingBoundaryGuard::new(Arc::clone(&obj.state.host));
        for (idx, &ptr) in slice.iter().enumerate() {
            // SAFETY: Valid `ID3D12GraphicsCommandList` pointer.
            let Some(cl) = (unsafe { ID3D12GraphicsCommandList::from_raw(ptr) }) else {
                destroy_pending_replays(pending_replays);
                crate::trace::trace_queue_cmdlist_skipped(
                    "null_or_invalid_cmdlist",
                    idx as u32,
                    num_command_lists,
                );
                return;
            };
            let Some((segs, resubmitted)) = cl.state.collect_closed_segments_for_submit() else {
                destroy_pending_replays(pending_replays);
                crate::trace::trace_queue_cmdlist_skipped(
                    "not_closed",
                    idx as u32,
                    num_command_lists,
                );
                return;
            };
            let dup_in_batch = validated_lists.iter().any(|prev| std::ptr::eq(*prev, cl));
            let needs_resubmit_replay = resubmitted || dup_in_batch;
            // Watched frame captures replay every list so the inspector can inject pass-boundary
            // copies (`NYXIA_FRAME_INSPECT_WATCH_TEX_IDS`); a no-op when the watch list is empty.
            let scan_replay = submit_scan
                .as_ref()
                .is_some_and(|scan| scan.forces_replay(idx));
            scan_replays += u64::from(scan_replay && !needs_resubmit_replay);
            let needs_replay = needs_resubmit_replay
                || scan_replay
                || (crate::frame_inspect::is_capturing()
                    && crate::frame_inspect::has_watched_textures());
            any_resubmitted |= needs_resubmit_replay;
            validated_lists.push(cl);
            replayed.push(needs_replay);
            if needs_replay {
                // A replay forced by a diagnostic is that diagnostic's cost.
                let _cost = frame_cost::scope(if crate::frame_inspect::is_capturing() {
                    Category::DiagCapture
                } else if needs_resubmit_replay {
                    Category::Replay
                } else {
                    Category::DiagSubmitScan
                });
                match cl.state.materialize_replay_segments_for_submit_with_va() {
                    Ok((replay_ids, boundary_group, replay_va_uploads, replay_epoch_guard)) => {
                        pending_replay_va_uploads.extend(replay_va_uploads);
                        pending_replay_epochs.push(replay_epoch_guard);
                        boundary_groups.push(boundary_group);
                        if let Some(group) = boundary_group {
                            boundary_guard.push(group);
                        }
                        if !replay_ids.is_empty() {
                            ids.extend(replay_ids.iter().copied());
                            // Not counted again, and no segment holds more.
                            dispatches.resize(ids.len(), COMPUTE_SEGMENT_MAX_DISPATCHES);
                            pending_replays.push((cl, replay_ids));
                        }
                    }
                    Err(error) => {
                        let segments_so_far = ids.len();
                        destroy_pending_replays(std::mem::take(&mut pending_replays));
                        // Undo the submit-time step and submit what would have run without it.
                        if let Some(scan) = submit_scan.take()
                            && let Some(sa) = submit_arena.as_deref()
                        {
                            scan.revert(sa);
                            continue 'materialize;
                        }
                        report_queue_diag_failure(
                            QueueDiagOperation::ExecuteCommandLists,
                            QueueDiagStage::Replay,
                            obj.state.desc,
                            num_command_lists,
                            segments_so_far,
                            None,
                            Some(true),
                            &error,
                        );
                        return;
                    }
                }
            } else {
                boundary_groups.push(None);
                for (id, recorded) in segs {
                    ids.push(id);
                    dispatches.push(recorded);
                }
            }
        }
        break;
    }
    if let Some(sa) = submit_arena.as_deref()
        && sa.extent_diag_on()
        && sa.has_any()
    {
        sa.note_submit_reach(!validated_lists.iter().any(|cl| {
            cl.state.binds_va_table()
                || !cl.state.snapshot_referenced_cbv_srv_uav_heaps().is_empty()
        }));
    }
    if scan_replays > 0 {
        crate::trace::record_diag_shadow_submit_scan(&crate::trace::ShadowSubmitScanCounts {
            lists_replayed: scan_replays,
            ..crate::trace::ShadowSubmitScanCounts::default()
        });
    }
    if !ids.is_empty() {
        let descriptor_cost = frame_cost::scope(Category::Descriptors);
        if obj.state.device_origin == DeviceOrigin::Xbox {
            // A list with neither direct heap indexing nor bound tables cannot read a descriptor,
            // and the next submission that can still finds every slot written since the last scan.
            sync_submission_descriptor_heaps(obj, &validated_lists, &mut synced_heaps);
        }
        // Submit-safe descriptor-table and bindless `CBV_SRV_UAV` heap reconciliation (`#1084`):
        // - Zero-cost fast path when no `ShadowArena` is active and no referenced heap holds
        //   shadow-patched slots.
        // - When active, drains prior in-flight GPU work referencing any dirty heap and completes
        //   any required `guest -> shadow` gap copies strictly before calling
        //   `host.write_descriptors` and before submitting this batch.
        let batch_shadow_arena = obj
            .state
            .upload_tracker
            .shadow_arena()
            .and_then(|w| w.upgrade())
            .or_else(|| {
                validated_lists
                    .iter()
                    .find_map(|cl| cl.state.shadow_arena().cloned())
            });
        let mut referenced_shadow_heaps: Vec<Arc<crate::heap::HeapEntry>> = Vec::new();
        if let Some(sa) = batch_shadow_arena.as_deref() {
            if validated_lists.iter().any(|cl| cl.state.binds_va_pipeline()) {
                crate::rt_control::shadow_late_pages::note_va_execute();
            }
            // Put all deferred `S_guest -> S_shadow` copies on the queue strictly BEFORE
            // `reconcile_heaps_for_submit` and `host.submit(ids)` so neither descriptor patching
            // nor earlier command lists in a batch can ever observe uninitialized `S_shadow` VRAM
            // (`#1095`). Runs unconditionally even when `collected` is empty.
            let copied = {
                let _cost = frame_cost::scope(Category::ShadowCopy);
                sa.flush_pre_submit_copies(&*obj.state.host, |copy_cmd, timeout, must_wait| {
                    if must_wait {
                        // The guest may write a promotion's source again once this call returns,
                        // and unwaited staging is bounded.
                        submit_and_wait_queue_copy_cmd(obj, copy_cmd, timeout)?;
                        return Ok(None);
                    }
                    // Staged pages only: the queue order alone puts them before the batch.
                    let submitted = submit_queue_copy_cmd(obj, copy_cmd)?;
                    // The host keeps a submitted list until it has run.
                    obj.state.host.destroy_command_list(copy_cmd);
                    Ok(Some(submitted))
                })
            };
            if let Err(error) = copied {
                if matches!(error, GpuError::DeviceLost) {
                    mark_queue_device_lost(obj);
                }
                destroy_pending_replays(pending_replays);
                report_queue_diag_failure(
                    QueueDiagOperation::ExecuteCommandLists,
                    QueueDiagStage::ShadowPreSubmitFlush,
                    obj.state.desc,
                    num_command_lists,
                    ids.len(),
                    None,
                    Some(any_resubmitted),
                    &error,
                );
                return;
            }
            let sa_has_any = sa.has_any();
            let mut collected: Vec<Arc<crate::heap::HeapEntry>> = Vec::new();
            let mut any_patched = false;
            for cl in &validated_lists {
                for h in cl.state.snapshot_referenced_cbv_srv_uav_heaps() {
                    if h.has_shadow_patched_slots() {
                        any_patched = true;
                    }
                    if !collected.iter().any(|e| Arc::ptr_eq(e, &h)) {
                        collected.push(h);
                    }
                }
            }
            if !collected.is_empty() && (sa_has_any || any_patched) {
                let outcome = crate::cmdlist::shadow_arena::reconcile_heaps_for_submit(
                    &*obj.state.host,
                    &collected,
                    sa,
                    |gap_cmd, timeout| submit_and_wait_queue_copy_cmd(obj, gap_cmd, timeout),
                );
                if outcome == crate::cmdlist::shadow_arena::SubmitHeapReconcileOutcome::DeviceLost {
                    mark_queue_device_lost(obj);
                    destroy_pending_replays(pending_replays);
                    report_queue_diag_failure(
                        QueueDiagOperation::ExecuteCommandLists,
                        QueueDiagStage::ShadowDescReconcileWait,
                        obj.state.desc,
                        num_command_lists,
                        ids.len(),
                        None,
                        Some(any_resubmitted),
                        &GpuError::DeviceLost,
                    );
                    return;
                }
                referenced_shadow_heaps = collected;
            } else {
                // Always retain referenced shader-visible `CBV_SRV_UAV` heaps whenever
                // `ShadowArena` is configured on the device — even before `sa.has_any()` becomes
                // true — so pre-activation submissions record timeline tickets and are drained
                // before the first post-activation descriptor patch (`#1084`).
                referenced_shadow_heaps = collected;
            }
        }
        drop(descriptor_cost);
        let pending_rbs: Vec<_> = validated_lists
            .iter()
            .flat_map(|cl| cl.state.snapshot_pending_b4g4r4a4_readbacks())
            .collect();
        let pending_uma_copies: Vec<QueuedGuestUmaCopy> = validated_lists
            .iter()
            .flat_map(|cl| {
                let query = cl.state.virtual_allocation_query();
                let pinner = cl.state.memory_pinner();
                let shadow_arena = cl.state.shadow_arena().cloned();
                cl.state
                    .snapshot_pending_uma_copies()
                    .into_iter()
                    .map(move |copy| QueuedGuestUmaCopy {
                        copy,
                        query: query.clone(),
                        pinner: pinner.clone(),
                        shadow_arena: shadow_arena.clone(),
                    })
            })
            .collect();
        let pending_query_resolves: Vec<QueuedQueryResolve> = validated_lists
            .iter()
            .flat_map(|cl| {
                let query = cl.state.virtual_allocation_query();
                let pinner = cl.state.memory_pinner();
                let shadow_arena = cl.state.shadow_arena().cloned();
                cl.state
                    .snapshot_pending_query_resolves()
                    .into_iter()
                    .map(move |resolve| QueuedQueryResolve {
                        resolve,
                        query: query.clone(),
                        pinner: pinner.clone(),
                        shadow_arena: shadow_arena.clone(),
                    })
            })
            .collect();
        let pending_bop_writes: Vec<QueuedBopWrite> = validated_lists
            .iter()
            .flat_map(|cl| {
                let pinner = cl.state.memory_pinner();
                cl.state
                    .snapshot_pending_bop_writes()
                    .into_iter()
                    .map(move |write| QueuedBopWrite {
                        write,
                        pinner: pinner.clone(),
                        bop_gen: 0,
                        scheduler: None,
                    })
            })
            .collect();

        let submission = crate::skip_ledger::next_submission();
        if crate::skip_ledger::any_skip() {
            let frame = obj.state.presented_frame_count();
            for cl in &validated_lists {
                cl.state.stamp_skips(frame, submission);
            }
        }

        let any_split_compute = validated_lists
            .iter()
            .any(|cl| cl.state.has_split_compute_segments());
        let has_scratch_flags: Vec<bool> = validated_lists
            .iter()
            .map(|cl| cl.state.has_scratch_buffers())
            .collect();
        let any_scratch = has_scratch_flags.iter().copied().any(|b| b);
        let any_va_uploads = !pending_replay_va_uploads.is_empty()
            || validated_lists
                .iter()
                .any(|cl| cl.state.has_pending_va_table_uploads());
        let any_rt_timestamps = validated_lists
            .iter()
            .any(|cl| cl.state.has_recorded_rt_timestamps());
        let any_diag_psb_uma_admitted = validated_lists
            .iter()
            .any(|cl| cl.state.has_diag_psb_uma_admitted());
        let validate_cost = frame_cost::scope(Category::DiagValidate);
        // Opt-in BVH shadow-subrange validator (`#1016`): strictly zero staging allocations,
        // zero `copy_buffer` calls, and zero fence waits when `NYXIA_RT_DIAG_VALIDATE` is off.
        // Collects ONLY the mutating shadow subranges recorded on the command lists in THIS
        // submitted batch (never the arena-wide lifetime list or unsubmitted open lists).
        struct PendingBvhValidateTarget {
            rt_control: Arc<crate::rt_control::RtControlState>,
            shadow_arena: Arc<crate::cmdlist::ShadowArenaOwner>,
            subranges: Vec<crate::cmdlist::MutatingShadowSubrange>,
            before_reads: Vec<Option<Vec<u8>>>,
        }
        fn record_unchecked_bvh_validate_targets(targets: Vec<PendingBvhValidateTarget>) {
            for target in targets {
                let count = target.subranges.len() as u64;
                if count > 0 {
                    target.rt_control.record_bvh_validation(
                        &crate::rt_control::BvhValidationSnapshot {
                            subranges_unchecked: count,
                            ..crate::rt_control::BvhValidationSnapshot::default()
                        },
                    );
                }
            }
        }
        let mut bvh_validate_targets: Vec<PendingBvhValidateTarget> = Vec::new();
        if any_diag_psb_uma_admitted {
            let mut grouped: Vec<(
                (usize, usize),
                Arc<crate::rt_control::RtControlState>,
                Arc<crate::cmdlist::ShadowArenaOwner>,
                Vec<crate::cmdlist::MutatingShadowSubrange>,
            )> = Vec::new();
            for cl in &validated_lists {
                if !cl.state.has_diag_psb_uma_admitted()
                    || !cl.state.rt_control.diag_validate_enabled()
                {
                    continue;
                }
                let Some(sa) = cl.state.shadow_arena() else {
                    continue;
                };
                let list_subranges = cl.state.snapshot_recorded_mutating_shadow_subranges();
                if list_subranges.is_empty() {
                    continue;
                }
                let key = (
                    Arc::as_ptr(&cl.state.rt_control) as usize,
                    Arc::as_ptr(sa) as usize,
                );
                let entry = match grouped.iter_mut().find(|(k, _, _, _)| *k == key) {
                    Some(e) => e,
                    None => {
                        grouped.push((
                            key,
                            Arc::clone(&cl.state.rt_control),
                            Arc::clone(sa),
                            Vec::new(),
                        ));
                        grouped.last_mut().expect("just pushed")
                    }
                };
                for sub in list_subranges {
                    crate::cmdlist::shadow_arena::push_or_merge_mutating_subrange(
                        &mut entry.3,
                        sub,
                    );
                }
            }
            // Separate groups that have at least one currently live shadow subrange from groups
            // whose recorded subranges were all evicted/refreshed prior to submit (`#1046`).
            let mut live_grouped = Vec::with_capacity(grouped.len());
            for (key, rt_control, shadow_arena, subranges) in grouped {
                if subranges.is_empty() {
                    continue;
                }
                if subranges.iter().any(|s| shadow_arena.is_subrange_live(s)) {
                    live_grouped.push((key, rt_control, shadow_arena, subranges));
                } else {
                    rt_control.record_bvh_validation(&crate::rt_control::BvhValidationSnapshot {
                        subranges_unchecked: subranges.len() as u64,
                        ..crate::rt_control::BvhValidationSnapshot::default()
                    });
                }
            }
            if !live_grouped.is_empty() {
                if let Err(error) = obj.state.host.wait_idle() {
                    let is_device_lost = matches!(error, GpuError::DeviceLost);
                    if is_device_lost {
                        let tl_guard = obj
                            .state
                            .timeline
                            .lock()
                            .unwrap_or_else(|p| p.into_inner());
                        if let Some(tl) = tl_guard.as_ref() {
                            tl.reaper.mark_failed_with_reason(true);
                        }
                        drop(tl_guard);
                        if let Some(device_timeline) = obj.state.upload_tracker.device_timeline() {
                            device_timeline.mark_queue_failed();
                        }
                    }
                    for (_, rt_control, _, subranges) in live_grouped {
                        let count = subranges.len() as u64;
                        if count > 0 {
                            rt_control.record_bvh_validation(
                                &crate::rt_control::BvhValidationSnapshot {
                                    subranges_unchecked: count,
                                    ..crate::rt_control::BvhValidationSnapshot::default()
                                },
                            );
                        }
                    }
                    report_queue_diag_failure(
                        QueueDiagOperation::ExecuteCommandLists,
                        QueueDiagStage::BvhValidateWait,
                        obj.state.desc,
                        num_command_lists,
                        ids.len(),
                        None,
                        Some(any_resubmitted),
                        &error,
                    );
                    if is_device_lost {
                        destroy_pending_replays(pending_replays);
                        return;
                    }
                } else {
                    let device_timeline = obj.state.upload_tracker.device_timeline();
                    for (_, rt_control, shadow_arena, subranges) in live_grouped {
                        if subranges.is_empty() {
                            continue;
                        }
                        let before_reads = crate::rt_control::read_shadow_subranges(
                            &*obj.state.host,
                            &shadow_arena,
                            device_timeline.map(|v| &**v),
                            &subranges,
                        );
                        bvh_validate_targets.push(PendingBvhValidateTarget {
                            rt_control,
                            shadow_arena,
                            subranges,
                            before_reads,
                        });
                    }
                }
            }
        }
        // Opt-in 4-stage BVH traversal progression walker targets (`NYXIA_RT_DIAG_VALIDATE=1`,
        // `#1067`): strictly zero work and zero fence waits when `diag_validate_enabled` is false.
        struct PendingBvhTraversalValidateTarget {
            rt_control: Arc<crate::rt_control::RtControlState>,
            buffer_addrs: Arc<crate::cmdlist::BufferAddressRegistry>,
            shadow_arena: Option<Arc<crate::cmdlist::ShadowArenaOwner>>,
            va_query: Option<crate::exports::VirtualAllocationQueryCallback>,
            memory_pinner: Option<Arc<dyn crate::exports::GuestMemoryPinner>>,
            roots: Vec<u64>,
        }
        let mut bvh_traversal_validate_targets: Vec<PendingBvhTraversalValidateTarget> = Vec::new();
        for cl in &validated_lists {
            if !cl.state.rt_control.diag_validate_enabled() {
                continue;
            }
            let list_roots = cl.state.snapshot_recorded_traversal_roots();
            if list_roots.is_empty() {
                continue;
            }
            let key = (
                Arc::as_ptr(&cl.state.rt_control) as usize,
                Arc::as_ptr(&cl.state.buffer_addrs) as usize,
            );
            let target = match bvh_traversal_validate_targets.iter_mut().find(|t| {
                (
                    Arc::as_ptr(&t.rt_control) as usize,
                    Arc::as_ptr(&t.buffer_addrs) as usize,
                ) == key
            }) {
                Some(t) => t,
                None => {
                    bvh_traversal_validate_targets.push(PendingBvhTraversalValidateTarget {
                        rt_control: Arc::clone(&cl.state.rt_control),
                        buffer_addrs: Arc::clone(&cl.state.buffer_addrs),
                        shadow_arena: cl.state.shadow_arena().cloned(),
                        va_query: cl.state.virtual_allocation_query(),
                        memory_pinner: cl.state.memory_pinner(),
                        roots: Vec::new(),
                    });
                    bvh_traversal_validate_targets.last_mut().expect("just pushed")
                }
            };
            for root_va in list_roots {
                if target.roots.len() >= crate::rt_control::MAX_TRAVERSAL_ROOTS {
                    break;
                }
                if !target.roots.contains(&root_va) {
                    target.roots.push(root_va);
                }
            }
        }
        drop(validate_cost);
        let needs_worker = !pending_bop_writes.is_empty()
            || !pending_uma_copies.is_empty()
            || !pending_query_resolves.is_empty();
        // Instrumented shaders of this batch, for the counter deltas
        // (`NYXIA_RT_BVH_TELEMETRY=1`); nothing is read when telemetry is off.
        let mut telemetry_shaders = Vec::new();
        let mut telemetry_buffer = None;
        for cl in &validated_lists {
            if !cl.state.rt_control.bvh_telemetry_enabled() {
                continue;
            }
            let shaders = cl.state.telemetry_shaders();
            if shaders.is_empty() {
                continue;
            }
            telemetry_buffer = telemetry_buffer.or_else(|| cl.state.bvh_telemetry().cloned());
            for shader in shaders {
                crate::rt_control::add_telemetry_shader(&mut telemetry_shaders, shader);
            }
        }
        // Taken here so that only a batch that will be sampled changes how it is submitted.
        let traversal = telemetry_shaders.iter().any(|s| s.bvh);
        // Dropping the slot on any early return below counts the batch as unsampled.
        let sample_slot = telemetry_buffer
            .as_ref()
            .and_then(|buffer| buffer.take_sample_slot(traversal));
        let needs_timeline = any_scratch
            || any_va_uploads
            || any_rt_timestamps
            || any_diag_psb_uma_admitted
            || !bvh_traversal_validate_targets.is_empty()
            || sample_slot.is_some()
            || !referenced_shadow_heaps.is_empty()
            || needs_worker
            || !pending_rbs.is_empty()
            || obj.state.upload_tracker.has_device_timeline()
            || submit_sync_epoch.as_ref().is_some_and(|g| g.is_pinned())
            || pending_replay_epochs
                .iter()
                .any(|g| g.is_pinned() || g.has_rt_timestamps());

        if needs_timeline {
            // Hold a shared `heap_reconcile_gate` read guard across `{ host.submit;
            // record_heap_submit_ticket }` so concurrent Phase D reconciliation on another queue
            // cannot snapshot tickets and patch a live heap while this submission slips in.
            // Lock order: `heap_reconcile_gate.read()` -> `queue.timeline` -> `HEAP_SHADOW_TICKETS`.
            let _reconcile_read_guard = if !referenced_shadow_heaps.is_empty() {
                batch_shadow_arena
                    .as_deref()
                    .map(|sa| sa.read_reconcile_gate())
            } else {
                None
            };
            // Hold `timeline` across lazy-init, ticket allocation, submit, and FIFO enqueue so
            // monotonic timeline tickets always match host submission order. The completion worker
            // thread never locks `timeline`.
            let mut tl_guard = obj
                .state
                .timeline
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if tl_guard.is_none() {
                match obj.state.host.create_fence(0) {
                    Ok(fence) => {
                        let reaper =
                            Arc::new(ScratchBufferReaper::new(Arc::clone(&obj.state.host), fence));
                        if let Some(device_timeline) = obj.state.upload_tracker.device_timeline() {
                            device_timeline.register_queue(&reaper);
                        }
                        *tl_guard = Some(QueueTimeline {
                            reaper,
                            next_ticket: 1,
                            last_worker_ticket: 0,
                            worker: None,
                        });
                        obj.state.has_timeline.store(true, Ordering::Release);
                    }
                    Err(error) => {
                        drop(tl_guard);
                        destroy_pending_replays(pending_replays);
                        record_unchecked_bvh_validate_targets(bvh_validate_targets);
                        report_queue_diag_failure(
                            QueueDiagOperation::ExecuteCommandLists,
                            QueueDiagStage::Submit,
                            obj.state.desc,
                            num_command_lists,
                            ids.len(),
                            None,
                            Some(any_resubmitted),
                            &error,
                        );
                        return;
                    }
                }
            }
            let Some(tl) = tl_guard.as_mut() else {
                drop(tl_guard);
                destroy_pending_replays(pending_replays);
                record_unchecked_bvh_validate_targets(bvh_validate_targets);
                return;
            };
            if tl.reaper.is_failed() {
                drop(tl_guard);
                destroy_pending_replays(pending_replays);
                record_unchecked_bvh_validate_targets(bvh_validate_targets);
                report_queue_diag_failure(
                    QueueDiagOperation::ExecuteCommandLists,
                    QueueDiagStage::ReaperFailed,
                    obj.state.desc,
                    num_command_lists,
                    ids.len(),
                    None,
                    Some(any_resubmitted),
                    &GpuError::DeviceLost,
                );
                return;
            }
            // Readbacks are CPU writes too: a signal waits for what the worker has.
            if (needs_worker || !pending_rbs.is_empty()) && tl.worker.is_none() {
                match QueueCompletionWorker::new(&tl.reaper, &obj.state.writes.own) {
                    Ok(w) => tl.worker = Some(w),
                    Err(error) => {
                        drop(tl_guard);
                        destroy_pending_replays(pending_replays);
                        record_unchecked_bvh_validate_targets(bvh_validate_targets);
                        report_queue_diag_failure(
                            QueueDiagOperation::ExecuteCommandLists,
                            QueueDiagStage::Submit,
                            obj.state.desc,
                            num_command_lists,
                            ids.len(),
                            None,
                            Some(any_resubmitted),
                            &error,
                        );
                        return;
                    }
                }
            }
            let ticket = tl.next_ticket;
            let fence = tl.reaper.fence();
            // Record the `verified_extent`-admitted ticket BEFORE `submit` so concurrent
            // `reap_completed` / `is_ticket_completed` / `mark_failed_with_reason` calls cannot
            // miss it in the submit->record window (`#1014`).
            if any_diag_psb_uma_admitted {
                tl.reaper.record_diag_psb_uma_ticket(ticket);
            }
            for cl in &validated_lists {
                cl.state.mark_submitted();
            }
            crate::trace::record_command_list_submission();
            let submit_res = submit_ids_possibly_chunked(
                &obj.state,
                &ids,
                &dispatches,
                any_split_compute,
                Some((fence, ticket)),
            );
            // Destroy one-shot replay handles immediately after submission returns (Ok or Err);
            // `HostGpu::destroy_command_list` defers Vulkan pool destruction for already-submitted
            // chunks until GPU completion and immediately frees any unsubmitted chunks on error.
            destroy_pending_replays(pending_replays);
            match submit_res {
                Ok(()) => {
                    tl.next_ticket = tl.next_ticket.saturating_add(1);
                    tl.reaper.record_submitted(ticket);
                    for heap in &referenced_shadow_heaps {
                        crate::cmdlist::shadow_arena::record_heap_submit_ticket(
                            heap, &tl.reaper, ticket,
                        );
                    }
                    drop(_reconcile_read_guard);
                    for (cl, &was_replayed) in validated_lists.iter().zip(&replayed) {
                        cl.state
                            .transition_recording_epoch_to_submitted(&tl.reaper, ticket);
                        if was_replayed {
                            cl.state.release_unexecuted_rt_timestamps();
                        } else {
                            cl.state.commit_rt_timestamps_for_submit(&tl.reaper, ticket);
                        }
                    }
                    for replay_epoch in pending_replay_epochs.drain(..) {
                        replay_epoch.transition_to_submitted(&tl.reaper, ticket);
                    }
                    if let Some(sync_epoch) = submit_sync_epoch {
                        sync_epoch.transition_to_submitted(&tl.reaper, ticket);
                    }
                    // Publish any device-local VA->BDA table uploads strictly AFTER
                    // `HostGpu::submit` succeeds and the submission ticket is recorded (`#933`
                    // / `#934`).
                    for (cl, &was_replayed) in validated_lists.iter().zip(&replayed) {
                        if !was_replayed {
                            cl.state.commit_pending_va_table_uploads();
                        }
                    }
                    // Only after every submitted recorded segment has published: a list twice
                    // in one batch runs both its recorded segments and a replay.
                    for (cl, &was_replayed) in validated_lists.iter().zip(&replayed) {
                        if was_replayed {
                            cl.state.discard_recorded_uploads_after_replay();
                        }
                    }
                    for upload in pending_replay_va_uploads {
                        upload.commit_after_submit();
                    }
                    for (list_idx, (cl, has_scratch)) in validated_lists
                        .iter()
                        .zip(has_scratch_flags.iter().copied())
                        .enumerate()
                    {
                        cl.state.apply_xbox_texture_state_transitions();
                        cl.state.apply_texture_state_transitions();
                        if crate::frame_inspect::is_capturing() {
                            let _cost = frame_cost::scope(Category::DiagCapture);
                            let (ops, skips, heaps) = cl.state.snapshot_for_frame_inspect();
                            let indirects = cl.state.snapshot_indirect_captures_for_frame_inspect();
                            crate::frame_inspect::harvest_submitted_command_list_with_boundary(
                                &obj.state.host,
                                &ops,
                                &skips,
                                &indirects,
                                &heaps,
                                boundary_groups.get(list_idx).copied().flatten(),
                            );
                        }
                        if has_scratch {
                            cl.state
                                .record_scratch_retire(Arc::clone(&tl.reaper), ticket);
                        }
                        if crate::trace::d3d12_trace_enabled()
                            && let Some(weak) = cl.state.last_drawn_rtv0()
                        {
                            *obj.state
                                .last_drawn_rtv0
                                .lock()
                                .unwrap_or_else(|p| p.into_inner()) = Some(weak);
                        }
                    }
                    let has_shared_readbacks = !pending_rbs.is_empty();
                    if has_shared_readbacks {
                        crate::cmdlist::enqueue_b4g4r4a4_readbacks_shared(
                            Arc::clone(&obj.state.host),
                            fence,
                            ticket,
                            pending_rbs,
                        );
                    }
                    let mut pending_bop_writes = pending_bop_writes;
                    if !pending_bop_writes.is_empty() {
                        let raw_bops: Vec<_> =
                            pending_bop_writes.iter().map(|b| b.write).collect();
                        let gens = obj
                            .state
                            .value_sync_scheduler
                            .note_bop_writes_scheduled(&raw_bops);
                        let sched_weak = Arc::downgrade(&obj.state.value_sync_scheduler);
                        for (bop, bop_gen) in pending_bop_writes.iter_mut().zip(gens) {
                            bop.bop_gen = bop_gen;
                            bop.scheduler = Some(std::sync::Weak::clone(&sched_weak));
                        }
                    }
                    if (needs_worker || has_shared_readbacks)
                        && let Some(worker) = tl.worker.as_ref()
                    {
                        worker.enqueue(CompletionWorkItem {
                            fence_value: ticket,
                            uma_copies: pending_uma_copies,
                            query_resolves: pending_query_resolves,
                            bop_writes: pending_bop_writes,
                            has_shared_readbacks,
                            deferred_retires: Vec::new(),
                            after: obj.state.writes.waited(),
                        });
                        tl.last_worker_ticket = ticket;
                    }
                    let reaper = Arc::clone(&tl.reaper);
                    drop(tl_guard);
                    // The batch is on the host queue; the waits below are diagnostics.
                    drop(submit_gate);
                    if obj.state.value_sync_scheduler.has_queued_work() {
                        obj.state.value_sync_scheduler.drain_ready();
                    }
                    reaper.reap_completed();
                    obj.state.harvest_rt_timestamps();
                    obj.state.upload_tracker.reap_deferred(&*obj.state.host);
                    obj.state
                        .upload_tracker
                        .evict_idle_inline_textures(&obj.state.host);
                    if !bvh_validate_targets.is_empty() || !bvh_traversal_validate_targets.is_empty()
                    {
                        let _cost = frame_cost::scope(Category::DiagValidate);
                        match obj.state.host.wait_fence(reaper.fence(), ticket, None) {
                            Ok(()) => {
                                let device_timeline = obj.state.upload_tracker.device_timeline();
                                let builder_subs: Vec<crate::cmdlist::MutatingShadowSubrange> =
                                    if !bvh_traversal_validate_targets.is_empty() {
                                        bvh_validate_targets
                                            .iter()
                                            .flat_map(|bt| bt.subranges.iter().copied())
                                            .collect()
                                    } else {
                                        Vec::new()
                                    };
                                for target in bvh_validate_targets {
                                    crate::rt_control::record_recent_builder_subranges(
                                        target.shadow_arena.buffer_addrs_arc(),
                                        &target.subranges,
                                    );
                                    let (rt_subs, _rt_dropped) =
                                        target.shadow_arena.snapshot_rt_builder_subranges();
                                    if !rt_subs.is_empty() {
                                        crate::rt_control::record_recent_builder_subranges_from_rt_builder(
                                            target.shadow_arena.buffer_addrs_arc(),
                                            &rt_subs,
                                        );
                                    }
                                    let after_reads = crate::rt_control::read_shadow_subranges(
                                        &*obj.state.host,
                                        &target.shadow_arena,
                                        device_timeline.map(|v| &**v),
                                        &target.subranges,
                                    );
                                    let _ = crate::rt_control::validate_and_record_subranges(
                                        &target.rt_control,
                                        &target.subranges,
                                        &target.before_reads,
                                        &after_reads,
                                    );
                                }
                                for target in bvh_traversal_validate_targets {
                                    let (rt_subs, rt_dropped) = target
                                        .shadow_arena
                                        .as_deref()
                                        .map_or((Vec::new(), 0), |sa| {
                                            sa.snapshot_rt_builder_subranges()
                                        });
                                    if !rt_subs.is_empty() {
                                        crate::rt_control::record_recent_builder_subranges_from_rt_builder(
                                            &target.buffer_addrs,
                                            &rt_subs,
                                        );
                                    }
                                    let _ = crate::rt_control::record_tlas_builder_overlap_with_rt_builders(
                                        &target.buffer_addrs,
                                        &builder_subs,
                                        &rt_subs,
                                        rt_dropped,
                                        &target.roots,
                                    );
                                    let _ = crate::rt_control::validate_and_record_traversal_roots_with_overlap(
                                        &target.rt_control,
                                        &*obj.state.host,
                                        &target.buffer_addrs,
                                        target.shadow_arena.as_deref(),
                                        device_timeline.map(|v| &**v),
                                        target.va_query.as_ref(),
                                        target.memory_pinner.as_deref(),
                                        &builder_subs,
                                        &rt_subs,
                                        &target.roots,
                                    );
                                }
                            }
                            Err(error) => {
                                reaper.mark_failed_with_reason(matches!(
                                    error,
                                    GpuError::DeviceLost
                                ));
                                if let Some(device_timeline) =
                                    obj.state.upload_tracker.device_timeline()
                                {
                                    device_timeline.mark_queue_failed();
                                }
                                report_queue_diag_failure(
                                    QueueDiagOperation::ExecuteCommandLists,
                                    QueueDiagStage::BvhValidateWait,
                                    obj.state.desc,
                                    num_command_lists,
                                    ids.len(),
                                    Some(ticket),
                                    Some(any_resubmitted),
                                    &error,
                                );
                                record_unchecked_bvh_validate_targets(bvh_validate_targets);
                                return;
                            }
                        }
                    }
                    // A wait that times out loses this sample and changes nothing else.
                    if let Some(slot) = sample_slot {
                        let _cost = frame_cost::scope(Category::DiagTelemetry);
                        let line = match obj.state.host.wait_fence(
                            reaper.fence(),
                            ticket,
                            Some(crate::rt_control::DIAG_READBACK_TIMEOUT_NS),
                        ) {
                            Ok(()) => slot.sample(&telemetry_shaders),
                            Err(_) => slot.abandon(),
                        };
                        eprintln!("{line}");
                    }
                    crate::trace::record_completed_gpu_submission();
                    trace_queue_submit_ok(
                        QueueDiagOperation::ExecuteCommandLists,
                        obj.state.desc,
                        num_command_lists,
                        ids.len(),
                        None,
                    );
                }
                Err(chunk_err) => {
                    let is_device_lost = matches!(chunk_err.error, GpuError::DeviceLost);
                    let quiesce_ok = quiesce_submitted_prefix_chunks(&*obj.state.host, &chunk_err);
                    let count_diag_fault = any_diag_psb_uma_admitted
                        && tl.reaper.remove_diag_psb_uma_ticket(ticket)
                        && is_device_lost;
                    if is_device_lost || !quiesce_ok {
                        tl.reaper.mark_failed_with_reason(is_device_lost);
                        if let Some(device_timeline) = obj.state.upload_tracker.device_timeline() {
                            device_timeline.mark_queue_failed();
                        }
                        for replay_epoch in &pending_replay_epochs {
                            replay_epoch.mark_queue_failed();
                        }
                    }
                    drop(tl_guard);
                    record_unchecked_bvh_validate_targets(bvh_validate_targets);
                    if count_diag_fault {
                        crate::trace::record_diag_psb_uma_gpu_fault();
                    }
                    report_queue_diag_failure(
                        QueueDiagOperation::ExecuteCommandLists,
                        QueueDiagStage::Submit,
                        obj.state.desc,
                        num_command_lists,
                        ids.len(),
                        None,
                        Some(any_resubmitted),
                        &chunk_err.error,
                    );
                }
            }
            return;
        }

        for cl in &validated_lists {
            cl.state.mark_submitted();
        }
        crate::trace::record_command_list_submission();
        let submit_res = submit_ids_possibly_chunked(&obj.state, &ids, &dispatches, any_split_compute, None);
        // Destroy one-shot replay handles immediately after submission returns (Ok or Err);
        // `HostGpu::destroy_command_list` defers Vulkan pool destruction for already-submitted
        // chunks until GPU completion and immediately frees any unsubmitted chunks on error,
        // preventing unbounded command-pool retention when a closed command list is resubmitted
        // without `Reset`.
        destroy_pending_replays(pending_replays);
        match submit_res {
            Ok(()) => {
                // Advance Xbox placed texture tracked states only after the submission is
                // accepted by the host, in batch order, so unsubmitted/reset/failed command lists
                // never corrupt the state observed by `Unmap` or `flush_all_mapped`.
                for (list_idx, cl) in validated_lists.iter().enumerate() {
                    if replayed[list_idx] {
                        cl.state.discard_recorded_uploads_after_replay();
                    } else {
                        cl.state.commit_pending_va_table_uploads();
                    }
                    cl.state.apply_xbox_texture_state_transitions();
                    cl.state.apply_texture_state_transitions();
                    if crate::frame_inspect::is_capturing() {
                        let (ops, skips, heaps) = cl.state.snapshot_for_frame_inspect();
                        let indirects = cl.state.snapshot_indirect_captures_for_frame_inspect();
                        crate::frame_inspect::harvest_submitted_command_list_with_boundary(
                            &obj.state.host,
                            &ops,
                            &skips,
                            &indirects,
                            &heaps,
                            boundary_groups.get(list_idx).copied().flatten(),
                        );
                    }
                    if crate::trace::d3d12_trace_enabled()
                        && let Some(weak) = cl.state.last_drawn_rtv0()
                    {
                        *obj.state
                            .last_drawn_rtv0
                            .lock()
                            .unwrap_or_else(|p| p.into_inner()) = Some(weak);
                    }
                }
                // Reap any previously retired scratch buffers whose submission ticket has
                // already completed, even when this submission carries no scratch buffers itself.
                obj.state.maybe_reap_scratch();
                obj.state.harvest_rt_timestamps();
                // `HostGpu::submit` is asynchronous: this records a host-accepted submission,
                // not yet confirmed retired on the GPU via a timeline fence wait (`wait_fence`
                // lives in `fence.rs` and `dxgi.rs` `StagingReadback`).
                crate::trace::record_completed_gpu_submission();
                trace_queue_submit_ok(
                    QueueDiagOperation::ExecuteCommandLists,
                    obj.state.desc,
                    num_command_lists,
                    ids.len(),
                    None,
                );
            }
            Err(chunk_err) => {
                let is_device_lost = matches!(chunk_err.error, GpuError::DeviceLost);
                let quiesce_ok = quiesce_submitted_prefix_chunks(&*obj.state.host, &chunk_err);
                if (is_device_lost || !quiesce_ok)
                    && let Some(device_timeline) = obj.state.upload_tracker.device_timeline()
                {
                    device_timeline.mark_queue_failed();
                }
                report_queue_diag_failure(
                    QueueDiagOperation::ExecuteCommandLists,
                    QueueDiagStage::Submit,
                    obj.state.desc,
                    num_command_lists,
                    ids.len(),
                    None,
                    Some(any_resubmitted),
                    &chunk_err.error,
                );
            }
        }
    } else {
        destroy_pending_replays(pending_replays);
        let pending_uma_copies: Vec<QueuedGuestUmaCopy> = validated_lists
            .iter()
            .flat_map(|cl| {
                let query = cl.state.virtual_allocation_query();
                let pinner = cl.state.memory_pinner();
                let shadow_arena = cl.state.shadow_arena().cloned();
                cl.state
                    .snapshot_pending_uma_copies()
                    .into_iter()
                    .map(move |copy| QueuedGuestUmaCopy {
                        copy,
                        query: query.clone(),
                        pinner: pinner.clone(),
                        shadow_arena: shadow_arena.clone(),
                    })
            })
            .collect();
        let pending_query_resolves: Vec<QueuedQueryResolve> = validated_lists
            .iter()
            .flat_map(|cl| {
                let query = cl.state.virtual_allocation_query();
                let pinner = cl.state.memory_pinner();
                let shadow_arena = cl.state.shadow_arena().cloned();
                cl.state
                    .snapshot_pending_query_resolves()
                    .into_iter()
                    .map(move |resolve| QueuedQueryResolve {
                        resolve,
                        query: query.clone(),
                        pinner: pinner.clone(),
                        shadow_arena: shadow_arena.clone(),
                    })
            })
            .collect();
        if !pending_uma_copies.is_empty() {
            execute_guest_uma_copies(&pending_uma_copies);
        }
        if !pending_query_resolves.is_empty() {
            execute_query_resolves(&pending_query_resolves);
        }
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_signal(
    this: *mut c_void,
    fence_ptr: *mut c_void,
    value: u64,
) -> HRESULT {
    // SAFETY: Valid `ID3D12CommandQueue` pointer.
    let Some(obj) = (unsafe { ID3D12CommandQueue::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Valid `ID3D12Fence` pointer.
    let Some(fence) = (unsafe { ID3D12Fence::from_raw(fence_ptr) }) else {
        return E_INVALIDARG;
    };
    crate::fence::trace_fence_sentinel_signal(
        "ID3D12CommandQueue::Signal",
        fence.state.id,
        value,
        fence.state.is_mirror_exposed(),
    );
    if obj
        .state
        .value_sync_scheduler
        .has_queued_for_queue(obj.state.queue_id)
    {
        // Before enqueueing, ensure no reader sees `value` ahead of any earlier queued CPU writes.
        fence.state.hold_until(value, obj.state.writes.ahead());
        // SAFETY: `fence_ptr` was validated as a live `ID3D12Fence` COM object above.
        if let Some(fence_com) =
            unsafe { crate::com::ComPtr::from_raw_addref(fence_ptr.cast::<ID3D12Fence>()) }
        {
            obj.state.value_sync_scheduler.enqueue_signal(
                obj.state.queue_submit_ctx(),
                fence_com,
                value,
            );
            obj.state.value_sync_scheduler.drain_ready();
            return S_OK;
        }
        return E_INVALIDARG;
    }
    // Acquire a pooled copy command list to signal the timeline fence on the GPU queue,
    // ensuring all prior submissions have completed before the fence advances.
    let cmd = match obj.state.acquire_sync_cmdlist() {
        Ok(cmd) => cmd,
        Err(error) => {
            if obj.state.refused_by_quiet_exit(&error) {
                return S_OK;
            }
            report_queue_diag_failure(
                QueueDiagOperation::Signal,
                QueueDiagStage::CreateCommandList,
                obj.state.desc,
                0,
                0,
                Some(value),
                None,
                &error,
            );
            return E_FAIL;
        }
    };
    // Before the submit, so that no reader can see the value first.
    fence.state.hold_until(value, obj.state.writes.ahead());
    let res = (|| {
        obj.state
            .host
            .begin_command_list(cmd)
            .map_err(|error| (QueueDiagStage::BeginCommandList, error))?;
        obj.state
            .host
            .end_command_list(cmd)
            .map_err(|error| (QueueDiagStage::EndCommandList, error))?;
        obj.state
            .host
            .submit(&SubmitDesc::new(&[cmd]).signalling(fence.state.id, value))
            .map_err(|error| (QueueDiagStage::Submit, error))
    })();
    obj.state.release_sync_cmdlist(cmd, res.is_ok());
    match res {
        Ok(()) => {
            fence.state.notify_gpu_signal(value);
            trace_queue_submit_ok(
                QueueDiagOperation::Signal,
                obj.state.desc,
                1,
                1,
                Some(value),
            );
            S_OK
        }
        Err((stage, error)) => {
            if obj.state.refused_by_quiet_exit(&error) {
                return S_OK;
            }
            report_queue_diag_failure(
                QueueDiagOperation::Signal,
                stage,
                obj.state.desc,
                1,
                1,
                Some(value),
                None,
                &error,
            );
            // Fallback: if value <= already scheduled, advance CPU mark only if needed.
            fence.state.record_cpu_signal(value);
            E_FAIL
        }
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_wait(
    this: *mut c_void,
    fence_ptr: *mut c_void,
    value: u64,
) -> HRESULT {
    // SAFETY: Valid `ID3D12CommandQueue` pointer.
    let Some(obj) = (unsafe { ID3D12CommandQueue::from_raw(this) }) else {
        return E_INVALIDARG;
    };
    // SAFETY: Valid `ID3D12Fence` pointer.
    let Some(fence) = (unsafe { ID3D12Fence::from_raw(fence_ptr) }) else {
        return E_INVALIDARG;
    };
    if obj
        .state
        .value_sync_scheduler
        .has_queued_for_queue(obj.state.queue_id)
        || obj
            .state
            .value_sync_scheduler
            .has_deferred_signal_for(fence.state.id, value)
    {
        // SAFETY: `fence_ptr` was validated as a live `ID3D12Fence` COM object above.
        if let Some(fence_com) =
            unsafe { crate::com::ComPtr::from_raw_addref(fence_ptr.cast::<ID3D12Fence>()) }
        {
            obj.state.value_sync_scheduler.enqueue_wait(
                obj.state.queue_submit_ctx(),
                fence_com,
                value,
            );
            obj.state.value_sync_scheduler.drain_ready();
            return S_OK;
        }
        return E_INVALIDARG;
    }
    let cmd = match obj.state.acquire_sync_cmdlist() {
        Ok(cmd) => cmd,
        Err(error) => {
            if obj.state.refused_by_quiet_exit(&error) {
                return S_OK;
            }
            report_queue_diag_failure(
                QueueDiagOperation::Wait,
                QueueDiagStage::CreateCommandList,
                obj.state.desc,
                0,
                0,
                Some(value),
                None,
                &error,
            );
            return E_FAIL;
        }
    };
    let res = (|| {
        obj.state
            .host
            .begin_command_list(cmd)
            .map_err(|error| (QueueDiagStage::BeginCommandList, error))?;
        obj.state
            .host
            .end_command_list(cmd)
            .map_err(|error| (QueueDiagStage::EndCommandList, error))?;
        obj.state
            .host
            .submit(&SubmitDesc::new(&[cmd]).waiting_on(fence.state.id, value))
            .map_err(|error| (QueueDiagStage::Submit, error))
    })();
    obj.state.release_sync_cmdlist(cmd, res.is_ok());
    match res {
        Ok(()) => {
            // What this queue signals from here on also follows the writes behind `value`.
            obj.state.writes.inherit(fence.state.writes_before(value));
            trace_queue_submit_ok(QueueDiagOperation::Wait, obj.state.desc, 1, 1, Some(value));
            S_OK
        }
        Err((stage, error)) => {
            if obj.state.refused_by_quiet_exit(&error) {
                return S_OK;
            }
            report_queue_diag_failure(
                QueueDiagOperation::Wait,
                stage,
                obj.state.desc,
                1,
                1,
                Some(value),
                None,
                &error,
            );
            E_FAIL
        }
    }
}
}

#[derive(Clone, Copy, Debug)]
struct ResolvedQueueSret {
    this: *mut c_void,
    result: *mut c_void,
    this_is_queue: bool,
    result_refused_queue: bool,
}

fn resolve_queue_sret(arg1: *mut c_void, arg2: *mut c_void) -> ResolvedQueueSret {
    let a1 = arg1 as usize;
    let a2 = arg2 as usize;
    let (a1_is_queue, a2_is_queue) = {
        let guard = active_queues().read().unwrap_or_else(|p| p.into_inner());
        (
            a1 != 0 && guard.contains_key(&a1),
            a2 != 0 && guard.contains_key(&a2),
        )
    };
    if a1_is_queue {
        if a2_is_queue {
            ResolvedQueueSret {
                this: arg1,
                result: std::ptr::null_mut(),
                this_is_queue: true,
                result_refused_queue: true,
            }
        } else {
            ResolvedQueueSret {
                this: arg1,
                result: arg2,
                this_is_queue: true,
                result_refused_queue: false,
            }
        }
    } else if a2_is_queue {
        ResolvedQueueSret {
            this: arg2,
            result: arg1,
            this_is_queue: true,
            result_refused_queue: false,
        }
    } else {
        ResolvedQueueSret {
            this: arg2,
            result: arg1,
            this_is_queue: false,
            result_refused_queue: false,
        }
    }
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_get_desc(
    arg1: *mut c_void,
    arg2: *mut c_void,
) -> *mut D3D12_COMMAND_QUEUE_DESC {
    let call = resolve_queue_sret(arg1, arg2);
    if !call.this_is_queue
        || call.result_refused_queue
        || call.result.is_null()
        || (call.result as usize) % align_of::<D3D12_COMMAND_QUEUE_DESC>() != 0
    {
        return std::ptr::null_mut();
    }
    // SAFETY: `this_is_queue` was confirmed by live-queue registry membership above.
    let Some(obj) = (unsafe { ID3D12CommandQueue::from_raw(call.this) }) else {
        return std::ptr::null_mut();
    };
    let result = call.result.cast::<D3D12_COMMAND_QUEUE_DESC>();
    // SAFETY: `result` is a non-null, aligned out pointer that is not a registered live queue
    // pointer; the caller provides writable storage for one descriptor.
    unsafe { std::ptr::write(result, obj.state.desc) };
    result
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_get_timestamp_frequency(
    _this: *mut c_void,
    p_frequency: *mut u64,
) -> HRESULT {
    if !is_aligned_u64_out(p_frequency) {
        return E_INVALIDARG;
    }
    // SAFETY: `p_frequency` was checked non-null and 8-byte aligned.
    unsafe { *p_frequency = QUEUE_TIMESTAMP_FREQUENCY_HZ };
    S_OK
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn queue_get_clock_calibration(
    _this: *mut c_void,
    p_gpu_timestamp: *mut u64,
    p_cpu_timestamp: *mut u64,
) -> HRESULT {
    if !is_aligned_u64_out(p_gpu_timestamp) || !is_aligned_u64_out(p_cpu_timestamp) {
        return E_INVALIDARG;
    }
    let tick = virtual_clock_tick_nanos();
    // SAFETY: Both output pointers were checked non-null and 8-byte aligned.
    unsafe {
        *p_gpu_timestamp = tick;
        *p_cpu_timestamp = tick;
    }
    S_OK
}
}

fn is_aligned_u64_out(ptr: *mut u64) -> bool {
    !ptr.is_null() && (ptr as usize) % align_of::<u64>() == 0
}

pub(super) fn virtual_clock_tick_nanos() -> u64 {
    static ANCHOR: OnceLock<Instant> = OnceLock::new();
    let start = ANCHOR.get_or_init(Instant::now);
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}
