//! Command-list submission, fence sync (`Signal`/`Wait`), and queue metadata slot handlers.

use std::ffi::c_void;
use std::mem::align_of;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use gantry_host_api::GpuError;
use gantry_host_api::command::SubmitDesc;

use crate::cmdlist::ID3D12GraphicsCommandList;
use crate::com::{E_FAIL, E_INVALIDARG, HRESULT, S_OK};
use crate::device::DeviceOrigin;
use crate::fence::ID3D12Fence;
use crate::types::D3D12_COMMAND_QUEUE_DESC;

use super::completion::{
    CompletionWorkItem, QueueCompletionWorker, QueueTimeline, QueuedBopWrite, QueuedGuestUmaCopy,
    QueuedQueryResolve, ScratchBufferReaper, execute_guest_uma_copies, execute_query_resolves,
};
use super::diag::{
    QueueDiagOperation, QueueDiagStage, report_queue_diag_failure, trace_execute_command_lists_x,
    trace_queue_submit_ok, trace_resume_x, trace_suspend_x,
};
use super::{ID3D12CommandQueue, QUEUE_TIMESTAMP_FREQUENCY_HZ, active_queues, is_active_queue};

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
    // Flush any persistently-mapped Upload buffers before submitting GPU work.
    if let Err(error) = obj.state.upload_tracker.flush_all_mapped() {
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
    // SAFETY: Caller passes `num_command_lists` valid `ID3D12GraphicsCommandList` pointers.
    let slice = unsafe { std::slice::from_raw_parts(command_lists, num_command_lists as usize) };
    let mut ids = Vec::new();
    let mut validated_lists: Vec<&ID3D12GraphicsCommandList> = Vec::with_capacity(slice.len());
    let mut pending_replays: Vec<(
        &ID3D12GraphicsCommandList,
        Vec<gantry_host_api::CommandListId>,
    )> = Vec::new();
    let mut any_resubmitted = false;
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
        let Some((segs, resubmitted)) = cl.state.collect_closed_segments_with_resubmit() else {
            destroy_pending_replays(pending_replays);
            crate::trace::trace_queue_cmdlist_skipped("not_closed", idx as u32, num_command_lists);
            return;
        };
        let dup_in_batch = validated_lists.iter().any(|prev| std::ptr::eq(*prev, cl));
        let needs_replay = resubmitted || dup_in_batch;
        any_resubmitted |= needs_replay;
        validated_lists.push(cl);
        if needs_replay {
            match cl.state.materialize_replay_segments() {
                Ok(replay_ids) => {
                    if !replay_ids.is_empty() {
                        ids.extend(replay_ids.iter().copied());
                        pending_replays.push((cl, replay_ids));
                    }
                }
                Err(error) => {
                    let segments_so_far = ids.len();
                    destroy_pending_replays(pending_replays);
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
            ids.extend(segs);
        }
    }
    if !ids.is_empty() {
        if obj.state.device_origin == DeviceOrigin::Xbox {
            for cl in &validated_lists {
                for (heap, start_slot, count) in cl.state.snapshot_bound_table_ranges() {
                    obj.state.descriptors.sync_heap_range(
                        &*obj.state.host,
                        &heap,
                        start_slot,
                        count,
                        "table",
                    );
                }
            }
            obj.state
                .descriptors
                .sync_all_shader_visible_heaps(&*obj.state.host);
        }
        let pending_rbs: Vec<_> = validated_lists
            .iter()
            .flat_map(|cl| cl.state.snapshot_pending_b4g4r4a4_readbacks())
            .collect();
        let pending_uma_copies: Vec<QueuedGuestUmaCopy> = validated_lists
            .iter()
            .flat_map(|cl| {
                let query = cl.state.virtual_allocation_query();
                let pinner = cl.state.memory_pinner();
                cl.state
                    .snapshot_pending_uma_copies()
                    .into_iter()
                    .map(move |copy| QueuedGuestUmaCopy {
                        copy,
                        query: query.clone(),
                        pinner: pinner.clone(),
                    })
            })
            .collect();
        let pending_query_resolves: Vec<QueuedQueryResolve> = validated_lists
            .iter()
            .flat_map(|cl| {
                let query = cl.state.virtual_allocation_query();
                let pinner = cl.state.memory_pinner();
                cl.state
                    .snapshot_pending_query_resolves()
                    .into_iter()
                    .map(move |resolve| QueuedQueryResolve {
                        resolve,
                        query: query.clone(),
                        pinner: pinner.clone(),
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
                    })
            })
            .collect();

        let has_scratch_flags: Vec<bool> = validated_lists
            .iter()
            .map(|cl| cl.state.has_scratch_buffers())
            .collect();
        let any_scratch = has_scratch_flags.iter().copied().any(|b| b);
        let needs_worker = !pending_bop_writes.is_empty()
            || !pending_uma_copies.is_empty()
            || !pending_query_resolves.is_empty();
        let needs_timeline = any_scratch || needs_worker || !pending_rbs.is_empty();

        if needs_timeline {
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
                return;
            };
            if tl.reaper.is_failed() {
                drop(tl_guard);
                destroy_pending_replays(pending_replays);
                report_queue_diag_failure(
                    QueueDiagOperation::ExecuteCommandLists,
                    QueueDiagStage::Submit,
                    obj.state.desc,
                    num_command_lists,
                    ids.len(),
                    None,
                    Some(any_resubmitted),
                    &GpuError::DeviceLost,
                );
                return;
            }
            if needs_worker && tl.worker.is_none() {
                match QueueCompletionWorker::new(&tl.reaper) {
                    Ok(w) => tl.worker = Some(w),
                    Err(error) => {
                        drop(tl_guard);
                        destroy_pending_replays(pending_replays);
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
            tl.next_ticket = tl.next_ticket.saturating_add(1);
            let fence = tl.reaper.fence();
            for cl in &validated_lists {
                cl.state.mark_submitted();
            }
            crate::trace::record_command_list_submission();
            let submit_desc = SubmitDesc::new(&ids).signalling(fence, ticket);
            let submit_res = obj.state.host.submit(&submit_desc);
            // Destroy one-shot replay handles immediately after `submit` returns (Ok or Err);
            // `HostGpu::destroy_command_list` defers Vulkan pool destruction until the GPU
            // timeline passes the submission.
            destroy_pending_replays(pending_replays);
            match submit_res {
                Ok(()) => {
                    tl.reaper.record_submitted(ticket);
                    for (cl, has_scratch) in validated_lists
                        .iter()
                        .zip(has_scratch_flags.iter().copied())
                    {
                        cl.state.apply_xbox_texture_state_transitions();
                        cl.state.apply_texture_state_transitions();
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
                    if (needs_worker || has_shared_readbacks)
                        && let Some(worker) = tl.worker.as_ref()
                    {
                        worker.enqueue(CompletionWorkItem {
                            fence_value: ticket,
                            uma_copies: pending_uma_copies,
                            query_resolves: pending_query_resolves,
                            bop_writes: pending_bop_writes,
                            has_shared_readbacks,
                        });
                        tl.last_worker_ticket = ticket;
                    }
                    let reaper = Arc::clone(&tl.reaper);
                    drop(tl_guard);
                    reaper.reap_completed();
                    crate::trace::record_completed_gpu_submission();
                    trace_queue_submit_ok(
                        QueueDiagOperation::ExecuteCommandLists,
                        obj.state.desc,
                        num_command_lists,
                        ids.len(),
                        None,
                    );
                }
                Err(error) => {
                    drop(tl_guard);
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
                }
            }
            return;
        }

        for cl in &validated_lists {
            cl.state.mark_submitted();
        }
        crate::trace::record_command_list_submission();
        let submit_desc = SubmitDesc::new(&ids);
        let submit_res = obj.state.host.submit(&submit_desc);
        // Destroy one-shot replay handles immediately after `submit` returns (Ok or Err);
        // `HostGpu::destroy_command_list` defers Vulkan pool destruction until the GPU
        // timeline passes the submission, preventing unbounded command-pool retention when
        // a closed command list is resubmitted without `Reset`.
        destroy_pending_replays(pending_replays);
        match submit_res {
            Ok(()) => {
                // Advance Xbox placed texture tracked states only after the submission is
                // accepted by the host, in batch order, so unsubmitted/reset/failed command lists
                // never corrupt the state observed by `Unmap` or `flush_all_mapped`.
                for cl in &validated_lists {
                    cl.state.apply_xbox_texture_state_transitions();
                    cl.state.apply_texture_state_transitions();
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
            Err(error) => report_queue_diag_failure(
                QueueDiagOperation::ExecuteCommandLists,
                QueueDiagStage::Submit,
                obj.state.desc,
                num_command_lists,
                ids.len(),
                None,
                Some(any_resubmitted),
                &error,
            ),
        }
    } else {
        destroy_pending_replays(pending_replays);
        let pending_uma_copies: Vec<QueuedGuestUmaCopy> = validated_lists
            .iter()
            .flat_map(|cl| {
                let query = cl.state.virtual_allocation_query();
                let pinner = cl.state.memory_pinner();
                cl.state
                    .snapshot_pending_uma_copies()
                    .into_iter()
                    .map(move |copy| QueuedGuestUmaCopy {
                        copy,
                        query: query.clone(),
                        pinner: pinner.clone(),
                    })
            })
            .collect();
        let pending_query_resolves: Vec<QueuedQueryResolve> = validated_lists
            .iter()
            .flat_map(|cl| {
                let query = cl.state.virtual_allocation_query();
                let pinner = cl.state.memory_pinner();
                cl.state
                    .snapshot_pending_query_resolves()
                    .into_iter()
                    .map(move |resolve| QueuedQueryResolve {
                        resolve,
                        query: query.clone(),
                        pinner: pinner.clone(),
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
    // Acquire a pooled copy command list to signal the timeline fence on the GPU queue,
    // ensuring all prior submissions have completed before the fence advances.
    let cmd = match obj.state.acquire_sync_cmdlist() {
        Ok(cmd) => cmd,
        Err(error) => {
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
    let cmd = match obj.state.acquire_sync_cmdlist() {
        Ok(cmd) => cmd,
        Err(error) => {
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
            trace_queue_submit_ok(QueueDiagOperation::Wait, obj.state.desc, 1, 1, Some(value));
            S_OK
        }
        Err((stage, error)) => {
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
            a1 != 0 && guard.contains(&a1),
            a2 != 0 && guard.contains(&a2),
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
