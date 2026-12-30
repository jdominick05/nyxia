//! Unit tests for single-query-per-queue `DeviceTimeline` polling and single-pass `reap_deferred`
//! execution per submission.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
use gantry_host_api::{FenceId, HostGpu};

use super::{RecordingHost, RecordingState};
use crate::cmdlist::{BufferAddressRegistry, new_command_list_with_reaper_and_timeline};
use crate::com::S_OK;
use crate::heap::DescriptorRegistry;
use crate::host_handle::DeferredHostHandleReaper;
use crate::queue::{ScratchBufferReaper, new_command_queue};
use crate::resource::{
    DeferredBufferReaper, DeferredInlineTextureReaper, DeviceTimeline, UploadTracker,
};
use crate::rt_control::RtControlState;
use crate::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_VIEWPORT};

fn fence_calls(state: &Arc<Mutex<RecordingState>>) -> Vec<FenceId> {
    state.lock().unwrap().fence_value_calls.clone()
}

fn clear_fence_calls(state: &Arc<Mutex<RecordingState>>) {
    state.lock().unwrap().fence_value_calls.clear();
}

fn count_calls_for(calls: &[FenceId], fence: FenceId) -> usize {
    calls.iter().filter(|&&f| f == fence).count()
}

#[test]
fn transition_epoch_to_submitted_queries_each_queue_once_and_prunes_in_one_pass() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let fence_a = host.create_fence(0).unwrap();
    let fence_b = host.create_fence(0).unwrap();
    {
        let mut st = state.lock().unwrap();
        st.fence_overrides.insert(fence_a, 0);
        st.fence_overrides.insert(fence_b, 0);
    }

    let timeline = Arc::new(DeviceTimeline::new());
    let epochs_unlocked = Arc::new(AtomicBool::new(true));
    {
        let tl_check = Arc::clone(&timeline);
        let flag = Arc::clone(&epochs_unlocked);
        state.lock().unwrap().on_fence_value = Some(Arc::new(move |_| {
            if tl_check.epochs.try_lock().is_err() {
                flag.store(false, Ordering::Release);
            }
        }));
    }

    let reaper_a = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence_a));
    let reaper_b = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence_b));
    timeline.register_queue(&reaper_a);
    timeline.register_queue(&reaper_b);

    // First transition sees an empty `in_flight` list and makes zero host fence queries.
    let first_epoch = timeline.pin_recording_epoch();
    reaper_a.record_submitted(1);
    timeline.transition_epoch_to_submitted(first_epoch, &reaper_a, 1);
    assert!(fence_calls(&state).is_empty());

    // Populate 40 in-flight entries on queue A (tickets 1..=40) and 30 on queue B (1..=30).
    for ticket in 2..=40u64 {
        let ep = timeline.pin_recording_epoch();
        reaper_a.record_submitted(ticket);
        timeline.transition_epoch_to_submitted(ep, &reaper_a, ticket);
    }
    for ticket in 1..=30u64 {
        let ep = timeline.pin_recording_epoch();
        reaper_b.record_submitted(ticket);
        timeline.transition_epoch_to_submitted(ep, &reaper_b, ticket);
    }
    assert_eq!(timeline.epochs.lock().unwrap().in_flight.len(), 70);

    // With 70 entries in flight across 2 queues and neither advanced, transitioning one more
    // list must query each queue at most once (2 calls total, not 70).
    clear_fence_calls(&state);
    let ep_a41 = timeline.pin_recording_epoch();
    reaper_a.record_submitted(41);
    timeline.transition_epoch_to_submitted(ep_a41, &reaper_a, 41);
    let calls = fence_calls(&state);
    assert_eq!(calls.len(), 2);
    assert_eq!(count_calls_for(&calls, fence_a), 1);
    assert_eq!(count_calls_for(&calls, fence_b), 1);
    assert_eq!(timeline.epochs.lock().unwrap().in_flight.len(), 71);
    assert!(
        epochs_unlocked.load(Ordering::Acquire),
        "epochs mutex must not be held during HostGpu::fence_value"
    );

    // Advance queue A to 25 and queue B to 10; next transition queries each queue once and
    // prunes tickets 1..=25 on A and 1..=10 on B in one pass, keeping 16 + 21 = 37 entries.
    {
        let mut st = state.lock().unwrap();
        st.fence_overrides.insert(fence_a, 25);
        st.fence_overrides.insert(fence_b, 10);
    }
    clear_fence_calls(&state);
    let ep_b31 = timeline.pin_recording_epoch();
    reaper_b.record_submitted(31);
    timeline.transition_epoch_to_submitted(ep_b31, &reaper_b, 31);
    let calls = fence_calls(&state);
    assert_eq!(calls.len(), 2);
    assert_eq!(count_calls_for(&calls, fence_a), 1);
    assert_eq!(count_calls_for(&calls, fence_b), 1);

    let remaining_tickets: Vec<(usize, u64)> = timeline
        .epochs
        .lock()
        .unwrap()
        .in_flight
        .iter()
        .map(|(_, weak, ticket)| {
            let q = if std::ptr::eq(weak.as_ptr(), Arc::as_ptr(&reaper_a)) {
                0
            } else {
                1
            };
            (q, *ticket)
        })
        .collect();
    assert_eq!(remaining_tickets.len(), 37);
    assert!(
        remaining_tickets
            .iter()
            .all(|&(q, t)| (q == 0 && t > 25) || (q == 1 && t > 10))
    );
    assert!(epochs_unlocked.load(Ordering::Acquire));
}

#[test]
fn epoch_completed_queries_each_queue_once_prunes_and_releases_epochs_lock() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let fence_a = host.create_fence(0).unwrap();
    let fence_b = host.create_fence(0).unwrap();
    {
        let mut st = state.lock().unwrap();
        st.fence_overrides.insert(fence_a, 0);
        st.fence_overrides.insert(fence_b, 0);
    }

    let timeline = Arc::new(DeviceTimeline::new());
    let epochs_unlocked = Arc::new(AtomicBool::new(true));
    {
        let tl_check = Arc::clone(&timeline);
        let flag = Arc::clone(&epochs_unlocked);
        state.lock().unwrap().on_fence_value = Some(Arc::new(move |_| {
            if tl_check.epochs.try_lock().is_err() {
                flag.store(false, Ordering::Release);
            }
        }));
    }

    let reaper_a = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence_a));
    let reaper_b = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence_b));
    timeline.register_queue(&reaper_a);
    timeline.register_queue(&reaper_b);

    // Interleave 50 entries on queue A and 50 on queue B.
    for ticket in 1..=50u64 {
        let ea = timeline.pin_recording_epoch();
        reaper_a.record_submitted(ticket);
        timeline.transition_epoch_to_submitted(ea, &reaper_a, ticket);
        let eb = timeline.pin_recording_epoch();
        reaper_b.record_submitted(ticket);
        timeline.transition_epoch_to_submitted(eb, &reaper_b, ticket);
    }
    let retire_epoch = timeline.current_epoch();

    // Add 5 newer entries past `retire_epoch` on queue A.
    for ticket in 51..=55u64 {
        let ea = timeline.pin_recording_epoch();
        reaper_a.record_submitted(ticket);
        timeline.transition_epoch_to_submitted(ea, &reaper_a, ticket);
    }

    // Queue A is only at 20 (incomplete for ticket 50); queue B is already at 50.
    // `epoch_completed` queries queue A once, prunes A's 1..=20 in one pass, and short-circuits
    // without querying queue B at all.
    {
        let mut st = state.lock().unwrap();
        st.fence_overrides.insert(fence_a, 20);
        st.fence_overrides.insert(fence_b, 50);
    }
    clear_fence_calls(&state);
    assert_eq!(timeline.epoch_completed(retire_epoch), Ok(false));
    let calls = fence_calls(&state);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0], fence_a);
    assert_eq!(timeline.epochs.lock().unwrap().in_flight.len(), 85);
    assert!(epochs_unlocked.load(Ordering::Acquire));

    // Advance queue A to 50: `epoch_completed` queries each queue once (2 calls total, not 80)
    // and prunes all 80 completed entries, leaving only tickets 51..=55.
    state.lock().unwrap().fence_overrides.insert(fence_a, 50);
    clear_fence_calls(&state);
    assert_eq!(timeline.epoch_completed(retire_epoch), Ok(true));
    let calls = fence_calls(&state);
    assert_eq!(calls.len(), 2);
    assert_eq!(count_calls_for(&calls, fence_a), 1);
    assert_eq!(count_calls_for(&calls, fence_b), 1);
    let remaining: Vec<u64> = timeline
        .epochs
        .lock()
        .unwrap()
        .in_flight
        .iter()
        .map(|(_, _, t)| *t)
        .collect();
    assert_eq!(remaining, vec![51, 52, 53, 54, 55]);
    assert!(epochs_unlocked.load(Ordering::Acquire));
}

#[test]
fn timeline_poll_preserves_failed_drained_dropped_and_ticket_zero_semantics() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));

    // 1. Ticket 0: pruned with zero host queries even on a failed queue (when timeline itself
    //    has not latched `any_queue_failed`).
    {
        let fence = host.create_fence(0).unwrap();
        let timeline = DeviceTimeline::new();
        let failed_reaper = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence));
        failed_reaper.mark_failed_for_test();
        let ep = timeline.pin_recording_epoch();
        timeline.release_recording_epoch(ep);
        timeline
            .epochs
            .lock()
            .unwrap()
            .in_flight
            .push((ep, Arc::downgrade(&failed_reaper), 0));

        clear_fence_calls(&state);
        assert_eq!(timeline.epoch_completed(ep), Ok(true));
        assert!(fence_calls(&state).is_empty());
        assert!(timeline.epochs.lock().unwrap().in_flight.is_empty());

        // `transition_epoch_to_submitted(..., 0)` does not insert ticket 0 and prunes an
        // existing ticket-0 entry with zero host queries.
        let ep2 = timeline.pin_recording_epoch();
        timeline
            .epochs
            .lock()
            .unwrap()
            .in_flight
            .push((ep, Arc::downgrade(&failed_reaper), 0));
        timeline.transition_epoch_to_submitted(ep2, &failed_reaper, 0);
        assert!(fence_calls(&state).is_empty());
        assert!(timeline.epochs.lock().unwrap().in_flight.is_empty());
    }

    // 2. Failed queue: `fence_value` error is queried once (not per entry), latches failure,
    //    leaves the failed queue's entries unpruned while pruning healthy queues, and causes
    //    `epoch_completed` to return `Err(())` with zero further host queries.
    {
        let fence_fail = host.create_fence(0).unwrap();
        let fence_ok = host.create_fence(0).unwrap();
        {
            let mut st = state.lock().unwrap();
            st.fence_overrides.insert(fence_fail, 0);
            st.fence_overrides.insert(fence_ok, 0);
        }
        let timeline = DeviceTimeline::new();
        let reaper_fail = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence_fail));
        let reaper_ok = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence_ok));
        for ticket in 1..=5u64 {
            let e = timeline.pin_recording_epoch();
            reaper_fail.record_submitted(ticket);
            timeline.transition_epoch_to_submitted(e, &reaper_fail, ticket);
        }
        for ticket in 1..=2u64 {
            let e = timeline.pin_recording_epoch();
            reaper_ok.record_submitted(ticket);
            timeline.transition_epoch_to_submitted(e, &reaper_ok, ticket);
        }
        let retire_epoch = timeline.current_epoch();

        {
            let mut st = state.lock().unwrap();
            st.fail_fence_value.insert(fence_fail);
            st.fence_overrides.insert(fence_ok, 2);
        }
        clear_fence_calls(&state);
        let ep_next = timeline.pin_recording_epoch();
        reaper_ok.record_submitted(3);
        timeline.transition_epoch_to_submitted(ep_next, &reaper_ok, 3);
        let calls = fence_calls(&state);
        assert_eq!(count_calls_for(&calls, fence_fail), 1);
        assert_eq!(count_calls_for(&calls, fence_ok), 1);
        assert!(reaper_fail.is_failed());
        // All 5 failed-queue entries remain alongside newly submitted `ep_next` (ticket 3);
        // completed `reaper_ok` entries (tickets 1..=2) were pruned.
        let remaining_fail_count = timeline
            .epochs
            .lock()
            .unwrap()
            .in_flight
            .iter()
            .filter(|(_, w, _)| std::ptr::eq(w.as_ptr(), Arc::as_ptr(&reaper_fail)))
            .count();
        assert_eq!(remaining_fail_count, 5);
        assert_eq!(timeline.epochs.lock().unwrap().in_flight.len(), 6);

        clear_fence_calls(&state);
        assert_eq!(timeline.epoch_completed(retire_epoch), Err(()));
        assert_eq!(count_calls_for(&fence_calls(&state), fence_fail), 0);
    }

    // 3. Drained queue (`drained_clean == true`, `Arc` still alive): zero host fence queries
    //    (must not touch destroyed fence), all entries pruned in one pass.
    {
        let fence_drained = host.create_fence(0).unwrap();
        let fence_other = host.create_fence(0).unwrap();
        {
            let mut st = state.lock().unwrap();
            st.fence_overrides.insert(fence_drained, 0);
            st.fence_overrides.insert(fence_other, 0);
        }
        let timeline = DeviceTimeline::new();
        let reaper_drained = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence_drained));
        let reaper_other = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence_other));
        for ticket in 1..=10u64 {
            let e = timeline.pin_recording_epoch();
            reaper_drained.record_submitted(ticket);
            timeline.transition_epoch_to_submitted(e, &reaper_drained, ticket);
        }
        let retire_epoch = timeline.current_epoch();
        reaper_drained.drain_clean_for_test(10);

        clear_fence_calls(&state);
        assert_eq!(timeline.epoch_completed(retire_epoch), Ok(true));
        assert!(fence_calls(&state).is_empty());
        assert!(timeline.epochs.lock().unwrap().in_flight.is_empty());

        // Same for `transition_epoch_to_submitted`: drained queue prunes with zero fence queries.
        for ticket in 1..=5u64 {
            let e = timeline.pin_recording_epoch();
            timeline.release_recording_epoch(e);
            timeline.epochs.lock().unwrap().in_flight.push((
                e,
                Arc::downgrade(&reaper_drained),
                ticket,
            ));
        }
        clear_fence_calls(&state);
        let e_other = timeline.pin_recording_epoch();
        reaper_other.record_submitted(1);
        timeline.transition_epoch_to_submitted(e_other, &reaper_other, 1);
        assert!(fence_calls(&state).is_empty());
        assert_eq!(timeline.epochs.lock().unwrap().in_flight.len(), 1);
    }

    // 4. Dropped reaper: healthy dropped queue completes with zero host queries; failed
    //    dropped queue returns `Err(())`.
    {
        let fence = host.create_fence(0).unwrap();
        state.lock().unwrap().fence_overrides.insert(fence, 0);
        let timeline = DeviceTimeline::new();
        let reaper_drop = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence));
        for ticket in 1..=4u64 {
            let e = timeline.pin_recording_epoch();
            reaper_drop.record_submitted(ticket);
            timeline.transition_epoch_to_submitted(e, &reaper_drop, ticket);
        }
        let retire_epoch = timeline.current_epoch();
        drop(reaper_drop);

        clear_fence_calls(&state);
        assert_eq!(timeline.epoch_completed(retire_epoch), Ok(true));
        assert!(fence_calls(&state).is_empty());
        assert!(timeline.epochs.lock().unwrap().in_flight.is_empty());

        let fence2 = host.create_fence(0).unwrap();
        let reaper_drop_fail = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence2));
        let ep = timeline.pin_recording_epoch();
        reaper_drop_fail.record_submitted(1);
        timeline.transition_epoch_to_submitted(ep, &reaper_drop_fail, 1);
        timeline.mark_queue_failed();
        drop(reaper_drop_fail);

        clear_fence_calls(&state);
        assert_eq!(timeline.epoch_completed(ep), Err(()));
        assert!(fence_calls(&state).is_empty());
    }
}

struct CountingInlineReaper {
    reap_calls: AtomicUsize,
}

impl DeferredInlineTextureReaper for CountingInlineReaper {
    fn reap_completed(&self, _host: &dyn HostGpu) -> usize {
        self.reap_calls.fetch_add(1, Ordering::AcqRel);
        0
    }

    fn evict_idle(self: Arc<Self>, _host: &Arc<dyn HostGpu>, _upload_tracker: &Arc<UploadTracker>) {
    }
}

#[test]
fn execute_command_lists_runs_reap_deferred_once_and_reaps_newly_submitted_epoch() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let timeline = Arc::new(DeviceTimeline::new());
    let buffer_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let tracker = Arc::new(UploadTracker::with_device_reapers(
        &host,
        None,
        Arc::clone(&timeline),
        Arc::clone(&buffer_reaper),
    ));
    let inline_reaper = Arc::new(CountingInlineReaper {
        reap_calls: AtomicUsize::new(0),
    });
    let inline_reaper_dyn: Arc<dyn DeferredInlineTextureReaper> = Arc::clone(&inline_reaper);
    tracker.attach_inline_texture_reaper(&inline_reaper_dyn);

    // Register a separate queue fence held at 0 so our fence_value count for `buf1` is isolated
    // from `queue`'s own timeline fence (and immune to process-global readback state).
    let fence_other = host.create_fence(0).unwrap();
    state.lock().unwrap().fence_overrides.insert(fence_other, 0);
    let reaper_other = Arc::new(ScratchBufferReaper::new(Arc::clone(&host), fence_other));
    reaper_other.record_submitted(1);
    timeline.register_queue(&reaper_other);

    let queue = new_command_queue(
        Arc::clone(&host),
        Arc::clone(&tracker),
        D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        },
    );
    let make_open_list = || {
        new_command_list_with_reaper_and_timeline(
            Arc::clone(&host),
            Arc::new(DescriptorRegistry::new()),
            Arc::new(BufferAddressRegistry::default()),
            Arc::new(DeferredHostHandleReaper::new()),
            Some(Arc::clone(&timeline)),
            None,
            Arc::new(RtControlState::from_env()),
            None,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .expect("list")
    };

    let buf_desc = BufferDesc::new(
        64,
        BufferUsage {
            vertex: true,
            ..BufferUsage::NONE
        },
    )
    .in_memory(MemoryClass::Device);
    let buf1 = host.create_buffer(&buf_desc).unwrap();
    buffer_reaper.retire_buffer(&*host, buf1, 64);
    assert_eq!(buffer_reaper.pending_count(), 1);

    // Submit cl1 while `fence_other` is still at 0: `reap_deferred` must run ONCE per
    // submission (post-submit in `queue/submit.rs`), not twice (previously also inside
    // `UploadTracker::flush_all_mapped`), so both the inline reaper hook and the retired
    // buffer's fence query run once.
    inline_reaper.reap_calls.store(0, Ordering::Release);
    clear_fence_calls(&state);
    let cl1 = make_open_list();
    // SAFETY: `queue` and `cl1` are live; `cl1` is open then closed before submission.
    unsafe {
        assert_eq!(((*cl1.vtbl).close)(cl1.as_void_ptr()), S_OK);
        let lists = [cl1.as_void_ptr()];
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
    }
    assert_eq!(
        inline_reaper.reap_calls.load(Ordering::Acquire),
        1,
        "reap_deferred must run once per submission, not twice"
    );
    assert_eq!(
        count_calls_for(&fence_calls(&state), fence_other),
        1,
        "one incomplete retired buffer must trigger one fence_value query per submission"
    );
    assert_eq!(buffer_reaper.pending_count(), 1);

    // Post-submit reaping is still required when a submission completes synchronously (e.g.
    // MockHost) and releases the recording epoch that was pinning a retired buffer.
    state.lock().unwrap().fence_overrides.insert(fence_other, 1);
    let cl2 = make_open_list();
    let vp = D3D12_VIEWPORT {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 64.0,
        height: 64.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    // SAFETY: `cl2` is live and open; `vp` is valid for 1 element.
    unsafe {
        ((*cl2.vtbl).rs_set_viewports)(cl2.as_void_ptr(), 1, &vp);
    }
    let buf2 = host.create_buffer(&buf_desc).unwrap();
    buffer_reaper.retire_buffer(&*host, buf2, 64);
    // `buf1` reaped when `buf2` retired, while `buf2` stays pinned by `cl2`'s active epoch.
    assert_eq!(buffer_reaper.pending_count(), 1);

    inline_reaper.reap_calls.store(0, Ordering::Release);
    // SAFETY: `queue` and `cl2` are live; `cl2` is closed before submission.
    unsafe {
        assert_eq!(((*cl2.vtbl).close)(cl2.as_void_ptr()), S_OK);
        let lists = [cl2.as_void_ptr()];
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
    }
    assert_eq!(inline_reaper.reap_calls.load(Ordering::Acquire), 1);
    assert_eq!(
        buffer_reaper.pending_count(),
        0,
        "post-submit reap_deferred must reclaim buffers whose pinning epoch just completed"
    );

    drop(cl1);
    drop(cl2);
    drop(queue);
    drop(reaper_other);
}
