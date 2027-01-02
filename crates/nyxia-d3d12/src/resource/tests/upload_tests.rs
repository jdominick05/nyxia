use std::ffi::OsStr;

use super::super::vtable::resource_unmap;
use super::*;

#[test]
fn unmap_written_range_null_empty_subrange_and_clamp() {
    let (_h, state) = RecordingHost::new(Arc::new(Mutex::new(Vec::new())));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let (res, buf_id) = make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, 1024);

    let before = crate::trace::snapshot_upload_flush_stats();

    // 1. Unmap({0, 0}) skips flush and increments skipped_clean.
    let mut ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
    let zero = D3D12_RANGE { begin: 0, end: 0 };
    unsafe { resource_unmap(res.as_void_ptr(), 0, &zero) };
    assert!(state.lock().unwrap().map_calls.is_empty());

    // 2. Unmap(end <= begin) and Unmap(begin >= size) skip flush.
    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
    let inverted = D3D12_RANGE {
        begin: 200,
        end: 100,
    };
    unsafe { resource_unmap(res.as_void_ptr(), 0, &inverted) };
    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
    let past_end = D3D12_RANGE {
        begin: 2048,
        end: 4096,
    };
    unsafe { resource_unmap(res.as_void_ptr(), 0, &past_end) };
    assert!(state.lock().unwrap().map_calls.is_empty());

    // 3. Unmap({64, 192}) flushes exact subrange.
    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
    unsafe {
        let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 1024);
        slice[64..192].fill(0xAB);
    }
    let sub = D3D12_RANGE {
        begin: 64,
        end: 192,
    };
    unsafe { resource_unmap(res.as_void_ptr(), 0, &sub) };
    assert_eq!(state.lock().unwrap().map_calls, vec![(buf_id, 64, 128)]);
    assert_eq!(read_host_bytes(&host, buf_id, 64, 128), vec![0xAB; 128]);
    assert_eq!(read_host_bytes(&host, buf_id, 0, 64), vec![0u8; 64]);

    // 4. Unmap({900, 5000}) clamps end to size (1024).
    state.lock().unwrap().map_calls.clear();
    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
    unsafe {
        let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 1024);
        slice[900..1024].fill(0xCD);
    }
    let unclamped = D3D12_RANGE {
        begin: 900,
        end: 5000,
    };
    unsafe { resource_unmap(res.as_void_ptr(), 0, &unclamped) };
    assert_eq!(state.lock().unwrap().map_calls, vec![(buf_id, 900, 124)]);
    assert_eq!(read_host_bytes(&host, buf_id, 900, 124), vec![0xCD; 124]);

    // 5. Unmap(null) conservatively flushes full [0..size].
    state.lock().unwrap().map_calls.clear();
    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
    unsafe {
        let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 1024);
        slice[0..16].fill(0xEF);
    }
    unsafe { resource_unmap(res.as_void_ptr(), 0, std::ptr::null()) };
    assert_eq!(state.lock().unwrap().map_calls, vec![(buf_id, 0, 1024)]);
    assert_eq!(read_host_bytes(&host, buf_id, 0, 16), vec![0xEF; 16]);

    let delta = crate::trace::snapshot_upload_flush_stats().saturating_sub(before);
    assert!(delta.unmap_flush_calls >= 6);
    assert!(delta.upload_flush_skipped_clean >= 3);
    assert!(delta.shadow_bytes >= 128 + 124 + 1024);
}

#[test]
fn nested_map_unmap_preserves_pending_dirty_bytes() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let (res, buf_id) = make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, 1024);

    let mut ptr1: *mut c_void = std::ptr::null_mut();
    let mut ptr2: *mut c_void = std::ptr::null_mut();
    assert_eq!(res.state.inner.map(0, &mut ptr1), S_OK);
    assert_eq!(res.state.inner.map(0, &mut ptr2), S_OK);
    assert_eq!(ptr1, ptr2);

    unsafe {
        let slice = std::slice::from_raw_parts_mut(ptr2.cast::<u8>(), 1024);
        slice[128..256].fill(0x55);
    }
    // First unmap records [128..256] without flushing yet (map_count 2 -> 1).
    let sub = D3D12_RANGE {
        begin: 128,
        end: 256,
    };
    unsafe { resource_unmap(res.as_void_ptr(), 0, &sub) };
    assert!(state.lock().unwrap().map_calls.is_empty());

    // Second unmap passes {0, 0}, but must STILL flush preserved [128..256].
    let zero = D3D12_RANGE { begin: 0, end: 0 };
    unsafe { resource_unmap(res.as_void_ptr(), 0, &zero) };
    assert_eq!(state.lock().unwrap().map_calls, vec![(buf_id, 128, 128)]);
    assert_eq!(read_host_bytes(&host, buf_id, 128, 128), vec![0x55; 128]);
}

#[test]
fn persistent_watched_buffer_reset_before_read_coalesce_overflow_and_kill_switch() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let mock_state = Arc::new(Mutex::new(MockWatchedState {
        next_dirty_pages: Vec::new(),
        overflow: false,
        reset_calls: 0,
        poll_calls: Vec::new(),
    }));
    let dirty_tracker = Arc::new(MockDirtyTracker {
        page_size: 4096,
        allocations: Mutex::new(Vec::new()),
        mock_state: Arc::clone(&mock_state),
        host_state: Arc::clone(&state),
    });
    let tracker = UploadTracker::with_dirty_page_tracker(Some(dirty_tracker.clone()));

    // Buffers < 16 KiB must NOT request OS write watch tracking.
    let (small_res, _small_id) =
        make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, 4096);
    let mut small_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(small_res.state.inner.map(0, &mut small_ptr), S_OK);
    assert!(dirty_tracker.allocations.lock().unwrap().is_empty());
    drop(small_res);

    // 40 KiB persistent upload buffer (10 pages of 4 KiB).
    let size = 40 * 1024usize;
    let (res, buf_id) =
        make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, size as u64);
    let mut ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
    assert_eq!(*dirty_tracker.allocations.lock().unwrap(), vec![size]);

    // 1. Clean submit -> 0 host writes, skipped_clean incremented.
    let before_clean = crate::trace::snapshot_upload_flush_stats();
    tracker.flush_all_mapped().unwrap();
    assert!(state.lock().unwrap().map_calls.is_empty());
    let after_clean = crate::trace::snapshot_upload_flush_stats().saturating_sub(before_clean);
    assert!(after_clean.upload_flush_skipped_clean >= 1);

    // 2. Sparse + contiguous dirty pages [1, 2, 3, 7, 8] -> 2 coalesced spans [1..4], [7..9],
    // written in a single host map covering [1..9] with strict reset-before-read ordering and
    // untouched gap [4..7] preserved!
    {
        let mut mapped = host.inner.map_buffer(buf_id, 4 * 4096, 3 * 4096).unwrap();
        mapped.write(0, &vec![0x5Au8; 3 * 4096]).unwrap();
        host.inner.unmap_buffer(mapped);
    }
    unsafe {
        let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), size);
        slice[4096..4 * 4096].fill(0x11);
        slice[7 * 4096..9 * 4096].fill(0x22);
    }
    {
        let mut st = state.lock().unwrap();
        st.map_calls.clear();
        st.events.clear();
        mock_state.lock().unwrap().next_dirty_pages = vec![8, 3, 1, 7, 2];
        mock_state.lock().unwrap().poll_calls.clear();
    }
    tracker.flush_all_mapped().unwrap();
    assert_eq!(mock_state.lock().unwrap().poll_calls, vec![true]);
    {
        let st = state.lock().unwrap();
        assert_eq!(st.events, vec!["poll_reset", "host_map"]);
        assert_eq!(st.map_calls, vec![(buf_id, 4096, 8 * 4096)]);
    }
    assert_eq!(
        read_host_bytes(&host, buf_id, 4096, 12288),
        vec![0x11; 12288]
    );
    assert_eq!(
        read_host_bytes(&host, buf_id, 4 * 4096, 3 * 4096),
        vec![0x5A; 3 * 4096]
    );
    assert_eq!(
        read_host_bytes(&host, buf_id, 7 * 4096, 8192),
        vec![0x22; 8192]
    );

    // 3. Tracker overflow -> conservative full-range fallback.
    {
        let mut st = state.lock().unwrap();
        st.map_calls.clear();
        mock_state.lock().unwrap().overflow = true;
    }
    tracker.flush_all_mapped().unwrap();
    assert_eq!(
        state.lock().unwrap().map_calls,
        vec![(buf_id, 0, size as u64)]
    );
    mock_state.lock().unwrap().overflow = false;

    // 4. Nested map union with OS dirty pages on submit while map_count == 1.
    let mut ptr2: *mut c_void = std::ptr::null_mut();
    assert_eq!(res.state.inner.map(0, &mut ptr2), S_OK);
    unsafe {
        let slice = std::slice::from_raw_parts_mut(ptr2.cast::<u8>(), size);
        slice[16..64].fill(0x77);
        slice[5 * 4096..6 * 4096].fill(0x88);
    }
    let sub = D3D12_RANGE { begin: 16, end: 64 };
    unsafe { resource_unmap(res.as_void_ptr(), 0, &sub) };
    {
        state.lock().unwrap().map_calls.clear();
        mock_state.lock().unwrap().next_dirty_pages = vec![5];
    }
    tracker.flush_all_mapped().unwrap();
    assert_eq!(
        state.lock().unwrap().map_calls,
        vec![(buf_id, 16, 6 * 4096 - 16)]
    );
    assert_eq!(read_host_bytes(&host, buf_id, 16, 48), vec![0x77; 48]);
    assert_eq!(
        read_host_bytes(&host, buf_id, 5 * 4096, 4096),
        vec![0x88; 4096]
    );

    // 5. NYXIA_UPLOAD_FORCE_FULL_FLUSH=1 kill-switch bypasses poll_dirty_pages & flushes full.
    assert!(parse_force_full_flush_env(Some(OsStr::new("1"))));
    assert!(!parse_force_full_flush_env(Some(OsStr::new("0"))));
    assert!(!parse_force_full_flush_env(None));
    tracker.set_force_full_flush(true);
    {
        let mut st = state.lock().unwrap();
        st.map_calls.clear();
        st.events.clear();
        mock_state.lock().unwrap().poll_calls.clear();
    }
    tracker.flush_all_mapped().unwrap();
    assert!(mock_state.lock().unwrap().poll_calls.is_empty());
    assert_eq!(state.lock().unwrap().events, vec!["host_map"]);
    assert_eq!(
        state.lock().unwrap().map_calls,
        vec![(buf_id, 0, size as u64)]
    );
}

#[test]
fn flush_all_mapped_preserves_remaining_live_uploads_after_error() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();

    let (res1, id1) = make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, 512);
    let (res2, id2) = make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, 512);
    let mut p1: *mut c_void = std::ptr::null_mut();
    let mut p2: *mut c_void = std::ptr::null_mut();
    assert_eq!(res1.state.inner.map(0, &mut p1), S_OK);
    assert_eq!(res2.state.inner.map(0, &mut p2), S_OK);

    // Fail the first buffer; second must stay tracked and recover on next flush.
    state.lock().unwrap().fail_buffers.insert(id1);
    let err = tracker.flush_all_mapped().unwrap_err();
    assert!(matches!(err, GpuError::DeviceLost));
    assert_eq!(tracker.tracked_active_upload_count(), 2);

    state.lock().unwrap().fail_buffers.clear();
    state.lock().unwrap().map_calls.clear();
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.tracked_active_upload_count(), 2);
    // `id1` failed on the first flush so it must get its full copy now; `id2` already succeeded
    // and was not mutated, so it is skipped cleanly.
    assert_eq!(state.lock().unwrap().map_calls, vec![(id1, 0, 512)]);

    // Dropping res1 prunes only res1; mutating res2 flushes only res2 on the next flush.
    drop(res1);
    unsafe {
        std::slice::from_raw_parts_mut(p2.cast::<u8>(), 512)[0] = 0x42;
    }
    state.lock().unwrap().map_calls.clear();
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.tracked_active_upload_count(), 1);
    assert_eq!(state.lock().unwrap().map_calls, vec![(id2, 0, 512)]);
    assert_eq!(read_host_bytes(&host, id2, 0, 1), vec![0x42]);
}

#[test]
fn execute_command_lists_flushes_only_dirty_pages_from_watched_upload() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let mock_state = Arc::new(Mutex::new(MockWatchedState {
        next_dirty_pages: vec![2],
        overflow: false,
        reset_calls: 0,
        poll_calls: Vec::new(),
    }));
    let dirty_tracker = Arc::new(MockDirtyTracker {
        page_size: 4096,
        allocations: Mutex::new(Vec::new()),
        mock_state: Arc::clone(&mock_state),
        host_state: Arc::clone(&state),
    });
    let tracker = Arc::new(UploadTracker::with_dirty_page_tracker(Some(dirty_tracker)));
    let (res, buf_id) =
        make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, 32 * 1024);
    let mut ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
    unsafe {
        let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 32 * 1024);
        slice[2 * 4096..3 * 4096].fill(0x99);
    }

    let queue = crate::queue::new_command_queue(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&tracker),
        D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        },
    );
    let descriptors = Arc::new(crate::heap::DescriptorRegistry::new());
    let cl = crate::cmdlist::new_command_list(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        descriptors,
        Arc::new(crate::cmdlist::BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("create cl");
    unsafe {
        assert_eq!(((*cl.vtbl).close)(cl.as_void_ptr()), S_OK);
        let lists = [cl.as_void_ptr()];
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
    }
    assert_eq!(
        state.lock().unwrap().map_calls,
        vec![(buf_id, 2 * 4096, 4096)]
    );
    assert_eq!(
        read_host_bytes(&host, buf_id, 2 * 4096, 4096),
        vec![0x99; 4096]
    );
}

#[test]
fn guest_va_sync_seeded_clean_buffer_skips_map_buffer() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let mut guest_mem = vec![0xA5u8; 64 * 1024];
    let readable = Arc::new(AtomicBool::new(true));
    let query = make_guest_va_sync_query(guest_mem.as_ptr() as usize, guest_mem.len(), readable);
    let sync = GuestVaSync::with_initial(
        guest_mem.as_ptr() as usize,
        guest_mem.len(),
        query,
        guest_mem.clone(),
    );
    let (res, _buf_id) = make_guest_va_sync_buffer(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        &tracker,
        guest_mem.as_ptr() as u64,
        guest_mem.len(),
        sync,
    );

    let outcome = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(
        outcome,
        UploadFlushOutcome {
            buffers: 0,
            shadow_bytes: 0,
            guest_va_sync_bytes: 0,
            skipped_clean: 1,
        }
    );
    assert!(state.lock().unwrap().map_calls.is_empty());

    // Touch `guest_mem` so the allocation definitely stays live until here.
    assert_eq!(guest_mem[0], 0xA5);
    guest_mem[0] = 0xA5;
}

#[test]
fn guest_va_sync_single_dirty_chunk_flushes_only_4k_then_skips_clean() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let size = 64 * 1024usize;
    let mut guest_mem = vec![0x11u8; size];
    let readable = Arc::new(AtomicBool::new(true));
    let query = make_guest_va_sync_query(guest_mem.as_ptr() as usize, size, readable);
    let sync =
        GuestVaSync::with_initial(guest_mem.as_ptr() as usize, size, query, guest_mem.clone());
    let (res, buf_id) = make_guest_va_sync_buffer(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        &tracker,
        guest_mem.as_ptr() as u64,
        size,
        sync,
    );

    // Mutate a single byte inside chunk 5 ([20480..24576]).
    guest_mem[5 * 4096 + 137] = 0xFE;

    let outcome = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(
        outcome,
        UploadFlushOutcome {
            buffers: 1,
            shadow_bytes: 0,
            guest_va_sync_bytes: 4096,
            skipped_clean: 0,
        }
    );
    assert_eq!(
        state.lock().unwrap().map_calls,
        vec![(buf_id, 5 * 4096, 4096)]
    );
    let mut expected = vec![0x11u8; 4096];
    expected[137] = 0xFE;
    assert_eq!(read_host_bytes(&host, buf_id, 5 * 4096, 4096), expected);

    // Next flush without mutations skips cleanly without mapping host memory.
    state.lock().unwrap().map_calls.clear();
    let second = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(
        second,
        UploadFlushOutcome {
            buffers: 0,
            shadow_bytes: 0,
            guest_va_sync_bytes: 0,
            skipped_clean: 1,
        }
    );
    assert!(state.lock().unwrap().map_calls.is_empty());
}

#[test]
fn guest_va_sync_multiple_non_contiguous_dirty_chunks_and_coalescing() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let size = 64 * 1024usize;
    let mut guest_mem = vec![0x22u8; size];
    let readable = Arc::new(AtomicBool::new(true));
    let query = make_guest_va_sync_query(guest_mem.as_ptr() as usize, size, readable);
    let sync =
        GuestVaSync::with_initial(guest_mem.as_ptr() as usize, size, query, guest_mem.clone());
    let (res, buf_id) = make_guest_va_sync_buffer(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        &tracker,
        guest_mem.as_ptr() as u64,
        size,
        sync,
    );

    // Seed host middle bytes with a sentinel so we can verify untouched regions are never mapped.
    {
        let mut mapped = host.inner.map_buffer(buf_id, 0, size as u64).unwrap();
        mapped.write(0, &vec![0x77u8; size]).unwrap();
        host.inner.unmap_buffer(mapped);
    }

    // Mutate chunk 1 and chunk 10 (non-contiguous).
    guest_mem[4096 + 4] = 0xAA;
    guest_mem[10 * 4096 + 4095] = 0xBB;

    let outcome = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(
        outcome,
        UploadFlushOutcome {
            buffers: 1,
            shadow_bytes: 0,
            guest_va_sync_bytes: 8192,
            skipped_clean: 0,
        }
    );
    assert_eq!(
        state.lock().unwrap().map_calls,
        vec![(buf_id, 4096, 10 * 4096)]
    );
    assert_eq!(read_host_bytes(&host, buf_id, 4096 + 4, 1), vec![0xAA]);
    assert_eq!(
        read_host_bytes(&host, buf_id, 10 * 4096 + 4095, 1),
        vec![0xBB]
    );
    // Untouched middle chunk stays at the sentinel value.
    assert_eq!(read_host_bytes(&host, buf_id, 5 * 4096, 16), vec![0x77; 16]);

    // Mutate two contiguous chunks (2 and 3) -> single coalesced 8 KiB map call.
    state.lock().unwrap().map_calls.clear();
    guest_mem[2 * 4096] = 0xCC;
    guest_mem[3 * 4096 + 10] = 0xDD;
    let coalesced = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(coalesced.guest_va_sync_bytes, 8192);
    assert_eq!(
        state.lock().unwrap().map_calls,
        vec![(buf_id, 2 * 4096, 8192)]
    );
    assert_eq!(read_host_bytes(&host, buf_id, 2 * 4096, 1), vec![0xCC]);
    assert_eq!(read_host_bytes(&host, buf_id, 3 * 4096 + 10, 1), vec![0xDD]);
}

#[test]
fn guest_va_sync_failed_write_retains_dirty_state_for_retry() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let size = 16 * 1024usize;
    let mut guest_mem = vec![0x33u8; size];
    let readable = Arc::new(AtomicBool::new(true));
    let query = make_guest_va_sync_query(guest_mem.as_ptr() as usize, size, readable);
    let sync =
        GuestVaSync::with_initial(guest_mem.as_ptr() as usize, size, query, guest_mem.clone());
    let (res, buf_id) = make_guest_va_sync_buffer(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        &tracker,
        guest_mem.as_ptr() as u64,
        size,
        sync,
    );

    guest_mem[4096..4096 + 8].fill(0xEE);
    state.lock().unwrap().fail_buffers.insert(buf_id);
    let err = res.state.inner.flush_upload_detailed().unwrap_err();
    assert!(matches!(err, GpuError::DeviceLost));

    // Clear failure and retry: dirty chunk must still be detected and written.
    state.lock().unwrap().fail_buffers.clear();
    state.lock().unwrap().map_calls.clear();
    let outcome = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(outcome.buffers, 1);
    assert_eq!(outcome.guest_va_sync_bytes, 4096);
    assert_eq!(outcome.skipped_clean, 0);
    assert_eq!(state.lock().unwrap().map_calls, vec![(buf_id, 4096, 4096)]);
    assert_eq!(read_host_bytes(&host, buf_id, 4096, 8), vec![0xEE; 8]);
}

#[test]
fn guest_va_sync_force_full_flush_and_lazy_init() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let size = 16 * 1024usize;
    let guest_mem = vec![0x44u8; size];
    let readable = Arc::new(AtomicBool::new(true));
    let query = make_guest_va_sync_query(guest_mem.as_ptr() as usize, size, readable);
    // Mismatched initial snapshot falls back to unseeded (lazy full flush on first submit).
    let sync = GuestVaSync::with_initial(guest_mem.as_ptr() as usize, size, query, vec![0u8; 4]);
    let (res, buf_id) = make_guest_va_sync_buffer(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        &tracker,
        guest_mem.as_ptr() as u64,
        size,
        sync,
    );

    let first = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(first.guest_va_sync_bytes, size as u64);
    assert_eq!(
        state.lock().unwrap().map_calls,
        vec![(buf_id, 0, size as u64)]
    );

    // Now clean.
    state.lock().unwrap().map_calls.clear();
    assert_eq!(
        res.state.inner.flush_upload_detailed().unwrap(),
        UploadFlushOutcome::skipped_clean()
    );

    // Enable force_full_flush kill-switch -> flushes full buffer even when clean.
    tracker.set_force_full_flush(true);
    state.lock().unwrap().map_calls.clear();
    let forced = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(
        forced,
        UploadFlushOutcome {
            buffers: 1,
            shadow_bytes: 0,
            guest_va_sync_bytes: size as u64,
            skipped_clean: 0,
        }
    );
    assert_eq!(
        state.lock().unwrap().map_calls,
        vec![(buf_id, 0, size as u64)]
    );
}

#[test]
fn guest_va_sync_unmapped_range_skips_without_corrupting_snapshot() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let size = 16 * 1024usize;
    let guest_mem = vec![0x55u8; size];
    let readable = Arc::new(AtomicBool::new(true));
    let query = make_guest_va_sync_query(guest_mem.as_ptr() as usize, size, Arc::clone(&readable));
    let sync =
        GuestVaSync::with_initial(guest_mem.as_ptr() as usize, size, query, guest_mem.clone());
    let (res, _buf_id) = make_guest_va_sync_buffer(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        &tracker,
        guest_mem.as_ptr() as u64,
        size,
        sync,
    );

    // Mark guest range unmapped / unreadable.
    readable.store(false, Ordering::Release);
    let unmapped = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(unmapped, UploadFlushOutcome::default());
    assert!(state.lock().unwrap().map_calls.is_empty());

    // Restore readability with unchanged contents: snapshot must still be intact -> clean skip.
    readable.store(true, Ordering::Release);
    let restored = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(restored, UploadFlushOutcome::skipped_clean());
    assert!(state.lock().unwrap().map_calls.is_empty());
}

#[test]
fn guest_va_sync_clean_fast_path_detects_single_byte_mutations_at_bounds() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    // Include a non-4K tail so start, middle, and final-byte mutations cover full and partial
    // chunks.
    let size = 16 * 1024 + 137usize;
    let mut guest_mem = vec![0x6Au8; size];
    let readable = Arc::new(AtomicBool::new(true));
    let query = make_guest_va_sync_query(guest_mem.as_ptr() as usize, size, readable);
    let sync =
        GuestVaSync::with_initial(guest_mem.as_ptr() as usize, size, query, guest_mem.clone());
    let (res, buf_id) = make_guest_va_sync_buffer(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        &tracker,
        guest_mem.as_ptr() as u64,
        size,
        sync,
    );

    assert_eq!(
        res.state.inner.flush_upload_detailed().unwrap(),
        UploadFlushOutcome::skipped_clean()
    );
    assert!(state.lock().unwrap().map_calls.is_empty());

    let cases = [
        (0usize, 0x11u8, 0u64, 4096u64),
        (8 * 1024 + 73, 0x22u8, 8192u64, 4096u64),
        (size - 1, 0x33u8, 16 * 1024u64, 137u64),
    ];
    for (idx, value, expected_off, expected_len) in cases {
        state.lock().unwrap().map_calls.clear();
        guest_mem[idx] = value;

        let dirty = res.state.inner.flush_upload_detailed().unwrap();
        assert_eq!(
            dirty,
            UploadFlushOutcome {
                buffers: 1,
                shadow_bytes: 0,
                guest_va_sync_bytes: expected_len,
                skipped_clean: 0,
            }
        );
        assert_eq!(
            state.lock().unwrap().map_calls,
            vec![(buf_id, expected_off, expected_len)]
        );
        assert_eq!(read_host_bytes(&host, buf_id, idx as u64, 1), vec![value]);

        // Immediately clean again with zero host mappings.
        state.lock().unwrap().map_calls.clear();
        assert_eq!(
            res.state.inner.flush_upload_detailed().unwrap(),
            UploadFlushOutcome::skipped_clean()
        );
        assert!(state.lock().unwrap().map_calls.is_empty());
    }
}

#[test]
fn active_host_import_try_reserve_clamped_semantics() {
    const ALIGN: usize = 4096;
    let reg = ActiveHostImportRegistry::default();

    // Invalid arguments rejected.
    assert!(reg.try_reserve_clamped(0, 64, 0, ALIGN, ALIGN).is_none());
    assert!(
        reg.try_reserve_clamped(0x10_000, 0, 0x10_000, 0x11_000, ALIGN)
            .is_none()
    );
    assert!(
        reg.try_reserve_clamped(0x10_000, 64, 0x10_000, 0x12_000, 3000)
            .is_none()
    );
    assert!(
        reg.try_reserve_clamped(0x10_000, 64, 0x10_001, 0x12_000, ALIGN)
            .is_none()
    );
    assert!(
        reg.try_reserve_clamped(0x10_000, 64, 0x10_000, 0x12_001, ALIGN)
            .is_none()
    );

    // Hold lower [0x10_000, 0x11_000) and upper [0x14_000, 0x15_000) reservations.
    let lower = reg.try_reserve(0x10_000, ALIGN).expect("lower");
    let upper = reg.try_reserve(0x14_000, ALIGN).expect("upper");

    // True overlaps rejected.
    assert!(
        reg.try_reserve_clamped(0x10_F00, 0x200, 0x10_000, 0x18_000, ALIGN)
            .is_none()
    );
    assert!(
        reg.try_reserve_clamped(0x13_F00, 0x200, 0x10_000, 0x18_000, ALIGN)
            .is_none()
    );
    assert!(
        reg.try_reserve_clamped(0x10_000, 64, 0x10_000, 0x18_000, ALIGN)
            .is_none()
    );

    // Clamps strictly to [0x11_000, 0x14_000).
    let (start, end, mid) = reg
        .try_reserve_clamped(0x12_100, 256, 0x10_000, 0x18_000, ALIGN)
        .expect("clamped middle gap");
    assert_eq!((start, end), (0x11_000, 0x14_000));
    assert!(
        reg.try_reserve_clamped(0x11_000, 64, 0x11_000, 0x14_000, ALIGN)
            .is_none()
    );

    // Releasing guards restores the full range.
    drop(mid);
    drop(lower);
    drop(upper);
    let (full_s, full_e, _full) = reg
        .try_reserve_clamped(0x12_100, 256, 0x10_000, 0x18_000, ALIGN)
        .expect("full range after drop");
    assert_eq!((full_s, full_e), (0x10_000, 0x18_000));
}

#[test]
fn active_host_import_exclude_range_blocks_and_clamps_without_reporting_live_import() {
    const CHUNK: usize = nyxia_os::ALLOCATION_GRANULARITY;
    let reg = ActiveHostImportRegistry::default();
    let base = 0x100_0000usize;
    let g1 = reg.exclude_range(base + 2 * CHUNK + 16, 64).expect("g1");
    let g2 = reg.exclude_range(base + 2 * CHUNK + 128, 64).expect("g2");
    assert_eq!(g1.range(), (base + 2 * CHUNK, base + 3 * CHUNK));
    assert!(reg.overlaps_excluded(base + 2 * CHUNK, 32));
    assert!(!reg.overlaps_excluded(base + CHUNK, CHUNK));

    // Excluded range does not inflate live-import coverage queries.
    assert_eq!(reg.covered_bytes(base as u64, (base + 5 * CHUNK) as u64), 0);
    assert_eq!(reg.end_at_or_below((base + 2 * CHUNK) as u64), None);
    assert_eq!(reg.next_start_above(base as u64), None);

    // Direct reservation overlapping excluded chunk fails; disjoint reservation succeeds.
    assert!(reg.try_reserve(base + 2 * CHUNK, CHUNK).is_none());
    assert!(reg.try_reserve(base + CHUNK, 2 * CHUNK).is_none());

    // Clamped reservation clamps before/after excluded chunk; overlapping min span fails.
    assert!(
        reg.try_reserve_clamped(base + 2 * CHUNK + 64, 64, base, base + 5 * CHUNK, CHUNK)
            .is_none()
    );
    let (ls, le, left) = reg
        .try_reserve_clamped(base + 128, 256, base, base + 5 * CHUNK, CHUNK)
        .expect("left wing clamped");
    assert_eq!((ls, le), (base, base + 2 * CHUNK));
    let (rs, re, right) = reg
        .try_reserve_clamped(base + 3 * CHUNK + 128, 256, base, base + 5 * CHUNK, CHUNK)
        .expect("right wing clamped");
    assert_eq!((rs, re), (base + 3 * CHUNK, base + 5 * CHUNK));
    drop((left, right));

    // Dropping one overlapping guard preserves the exclusion until the second drops.
    drop(g1);
    assert!(reg.overlaps_excluded(base + 2 * CHUNK, 32));
    assert!(reg.try_reserve(base + 2 * CHUNK, CHUNK).is_none());
    drop(g2);
    assert!(!reg.overlaps_excluded(base + 2 * CHUNK, 32));
    assert!(reg.try_reserve(base + 2 * CHUNK, CHUNK).is_some());
}

#[test]
fn active_host_import_exclude_non_overlapping_ranges_splits_around_live_imports() {
    const CHUNK: usize = nyxia_os::ALLOCATION_GRANULARITY;
    let reg = ActiveHostImportRegistry::default();
    let base = 0x200_0000usize;

    // Invalid inputs return no guards.
    assert!(reg.exclude_non_overlapping_ranges(0, CHUNK).is_empty());
    assert!(reg.exclude_non_overlapping_ranges(base, 0).is_empty());
    assert!(
        reg.exclude_non_overlapping_ranges(usize::MAX - 8, 64)
            .is_empty()
    );

    // Empty registry excludes the full outward-aligned chunk range.
    let all = reg.exclude_non_overlapping_ranges(base + 16, 2 * CHUNK);
    let spans: Vec<_> = all.iter().map(NoImportRangeGuard::range).collect();
    assert_eq!(spans, vec![(base, base + 3 * CHUNK)]);
    drop(all);

    // Imports strictly outside `[req_start, req_end)` (including adjacent) leave full range.
    let _before = reg.try_reserve(base - CHUNK, CHUNK).expect("before");
    let _after = reg.try_reserve(base + 5 * CHUNK, CHUNK).expect("after");
    let full = reg.exclude_non_overlapping_ranges(base, 5 * CHUNK);
    assert_eq!(
        full.iter()
            .map(NoImportRangeGuard::range)
            .collect::<Vec<_>>(),
        vec![(base, base + 5 * CHUNK)]
    );
    drop(full);
    drop((_before, _after));

    // Leading mid-chunk import skips chunk 0; middle import spanning chunk 2-3 boundary skips
    // chunks 2 and 3; trailing mid-chunk import in chunk 4 skips chunk 4 -> only chunk 1 excluded.
    let lead = reg.try_reserve(base + 32, 64).expect("lead");
    let mid = reg.try_reserve(base + 2 * CHUNK + 16, CHUNK).expect("mid");
    let trail = reg.try_reserve(base + 4 * CHUNK + 128, 64).expect("trail");
    let guards = reg.exclude_non_overlapping_ranges(base, 5 * CHUNK);
    assert_eq!(
        guards
            .iter()
            .map(NoImportRangeGuard::range)
            .collect::<Vec<_>>(),
        vec![(base + CHUNK, base + 2 * CHUNK)]
    );
    assert!(reg.overlaps_excluded(base + CHUNK, CHUNK));
    assert!(!reg.overlaps_excluded(base, CHUNK));
    assert!(!reg.overlaps_excluded(base + 2 * CHUNK, 3 * CHUNK));
    drop((guards, lead, mid, trail));

    // Two imports inside the same chunk plus an adjacent-chunk import produce clean gaps only.
    let s1 = reg.try_reserve(base + 16, 32).expect("s1");
    let s2 = reg.try_reserve(base + 128, 64).expect("s2");
    let s3 = reg.try_reserve(base + CHUNK, CHUNK).expect("s3");
    let s4 = reg.try_reserve(base + 3 * CHUNK, CHUNK).expect("s4");
    let guards = reg.exclude_non_overlapping_ranges(base, 5 * CHUNK);
    assert_eq!(
        guards
            .iter()
            .map(NoImportRangeGuard::range)
            .collect::<Vec<_>>(),
        vec![
            (base + 2 * CHUNK, base + 3 * CHUNK),
            (base + 4 * CHUNK, base + 5 * CHUNK),
        ]
    );
    // Clamped reservation adjacent to excluded chunks succeeds cleanly without overlap.
    let (cs, ce, clamped) = reg
        .try_reserve_clamped(
            base + 5 * CHUNK + 16,
            64,
            base + 4 * CHUNK,
            base + 6 * CHUNK,
            CHUNK,
        )
        .expect("adjacent clamped");
    assert_eq!((cs, ce), (base + 5 * CHUNK, base + 6 * CHUNK));
    drop(clamped);
    // Direct reservation inside excluded gaps fails while dropping guards releases all of them.
    assert!(reg.try_reserve(base + 2 * CHUNK, CHUNK).is_none());
    assert!(reg.try_reserve(base + 4 * CHUNK, CHUNK).is_none());
    drop(guards);
    assert!(!reg.overlaps_excluded(base + 2 * CHUNK, CHUNK));
    assert!(!reg.overlaps_excluded(base + 4 * CHUNK, CHUNK));
    assert!(reg.try_reserve(base + 2 * CHUNK, CHUNK).is_some());
    assert!(reg.try_reserve(base + 4 * CHUNK, CHUNK).is_some());
    drop((s1, s2, s3, s4));

    // Full coverage starting before or at `req_start` yields no guards.
    let cover_from_before = reg
        .try_reserve(base - CHUNK, 6 * CHUNK)
        .expect("cover before");
    assert!(
        reg.exclude_non_overlapping_ranges(base, 4 * CHUNK)
            .is_empty()
    );
    drop(cover_from_before);
    let cover_exact = reg.try_reserve(base, 4 * CHUNK).expect("cover exact");
    assert!(
        reg.exclude_non_overlapping_ranges(base, 4 * CHUNK)
            .is_empty()
    );
    drop(cover_exact);
}

#[test]
fn aliased_host_import_resource_is_zero_copy_and_does_not_destroy_shared_buffer() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let slab_id = host
        .create_buffer(
            &BufferDesc::new(
                4096,
                BufferUsage {
                    copy_source: true,
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("slab");
    let tracker = UploadTracker::default();
    let owner_token = Arc::new(0x1234_u32);
    let owner_any: Arc<dyn std::any::Any + Send + Sync> = owner_token.clone();
    let mut backing = vec![0u8; 4096];
    let guest_va = backing.as_mut_ptr() as usize + 0x980;
    let desc = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: 208,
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
    let res = new_resource_with_aliased_host_import(
        Arc::clone(&host),
        ResourceHandle::Buffer(slab_id),
        0x980,
        desc,
        D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
        0,
        MemoryClass::Upload,
        guest_va as u64,
        &tracker,
        guest_va,
        owner_any,
    );
    assert_eq!(Arc::strong_count(&owner_token), 2);
    assert_eq!(res.state.inner.host_buffer_offset(), 0x980);
    assert_eq!(res.state.inner.desc.width, 208);
    assert_eq!(res.state.inner.gpu_address, guest_va as u64);
    assert_eq!(
        res.state.inner.flush_upload_detailed().unwrap(),
        UploadFlushOutcome::default()
    );
    assert!(tracker.flush_all_mapped().is_ok());

    let mut mapped: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { ((*res.vtbl).map)(res.as_void_ptr(), 0, std::ptr::null(), &mut mapped) },
        S_OK
    );
    assert_eq!(mapped as usize, guest_va);
    unsafe { ((*res.vtbl).unmap)(res.as_void_ptr(), 0, std::ptr::null()) };

    drop(res);
    assert_eq!(Arc::strong_count(&owner_token), 1);
    {
        let st = state.lock().unwrap();
        assert!(st.destroyed_buffers.is_empty());
        assert_eq!(st.wait_idle_calls, 0);
    }
    host.destroy_buffer(slab_id);
    assert_eq!(state.lock().unwrap().destroyed_buffers, vec![slab_id]);
}

#[test]
fn guest_va_sync_large_demotes_cold_while_small_stays_hot_and_force_full_bypasses() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();

    // Small (< 64 KiB) GuestVaSync buffer stays hot on every submit past threshold.
    let small_size = 4096usize;
    let mut small_mem = vec![0x11u8; small_size];
    let small_readable = Arc::new(AtomicBool::new(true));
    let small_query = make_guest_va_sync_query(
        small_mem.as_ptr() as usize,
        small_size,
        Arc::clone(&small_readable),
    );
    let small_sync = GuestVaSync::with_initial(
        small_mem.as_ptr() as usize,
        small_size,
        small_query,
        small_mem.clone(),
    );
    let (small_res, small_id) = make_guest_va_sync_buffer(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        &tracker,
        small_mem.as_ptr() as u64,
        small_size,
        small_sync,
    );

    // 24 large (>= 64 KiB) GuestVaSync buffers (> MAX_COLD_GUEST_VA_SYNC_SCANS_PER_SUBMIT = 16).
    let large_count = MAX_COLD_GUEST_VA_SYNC_SCANS_PER_SUBMIT + 8;
    let large_size = GUEST_VA_SYNC_COLD_MIN_BYTES;
    let mut large_mems: Vec<Vec<u8>> = (0..large_count).map(|_| vec![0x22u8; large_size]).collect();
    let large_readables: Vec<Arc<AtomicBool>> = (0..large_count)
        .map(|_| Arc::new(AtomicBool::new(true)))
        .collect();
    let mut large_res = Vec::with_capacity(large_count);
    let mut large_ids = Vec::with_capacity(large_count);
    for (mem, readable) in large_mems.iter().zip(large_readables.iter()) {
        let query =
            make_guest_va_sync_query(mem.as_ptr() as usize, large_size, Arc::clone(readable));
        let sync = GuestVaSync::with_initial(mem.as_ptr() as usize, large_size, query, mem.clone());
        let (res, id) = make_guest_va_sync_buffer(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            &tracker,
            mem.as_ptr() as u64,
            large_size,
            sync,
        );
        large_res.push(res);
        large_ids.push(id);
    }

    // Unreadable large buffer does not increment clean_submit_streak.
    large_readables[0].store(false, Ordering::Release);
    assert_eq!(
        large_res[0].state.inner.flush_upload_detailed().unwrap(),
        UploadFlushOutcome::default()
    );
    assert_eq!(
        large_res[0]
            .state
            .inner
            .guest_va_sync
            .as_ref()
            .unwrap()
            .clean_submit_streak(),
        0
    );
    large_readables[0].store(true, Ordering::Release);

    // Hot phase: all 1 small + 24 large scan on every submit until threshold (8).
    for expected in 1..=GUEST_VA_SYNC_COLD_STREAK_THRESHOLD {
        let skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
        assert_eq!(skipped, (1 + large_count) as u64);
        assert_eq!(
            small_res
                .state
                .inner
                .guest_va_sync
                .as_ref()
                .unwrap()
                .clean_submit_streak(),
            expected
        );
    }

    // Cold phase: small stays hot (1) + exactly 16 cold large scanned per submit.
    let cold_skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
    assert_eq!(
        cold_skipped,
        (1 + MAX_COLD_GUEST_VA_SYNC_SCANS_PER_SUBMIT) as u64
    );

    // Mutate small buffer: flushes immediately on the very next submit (advance frame so the
    // cold round-robin budget resets for this submit).
    tracker.advance_test_frame();
    state.lock().unwrap().map_calls.clear();
    small_mem[0] = 0x99;
    let skipped_with_small_dirty = tracker.flush_all_mapped_skipped_clean().unwrap();
    assert_eq!(
        skipped_with_small_dirty,
        MAX_COLD_GUEST_VA_SYNC_SCANS_PER_SUBMIT as u64
    );
    assert!(
        state
            .lock()
            .unwrap()
            .map_calls
            .iter()
            .any(|&(id, _, _)| id == small_id)
    );
    assert_eq!(
        small_res
            .state
            .inner
            .guest_va_sync
            .as_ref()
            .unwrap()
            .clean_submit_streak(),
        0
    );

    // Mutate the last large cold buffer: caught on its RR turn across frames, resetting streak to 0.
    large_mems[large_count - 1][0] = 0xAB;
    let mut saw_last = false;
    let max_turns = large_count.div_ceil(MAX_COLD_GUEST_VA_SYNC_SCANS_PER_SUBMIT) + 1;
    for _ in 0..max_turns {
        tracker.advance_test_frame();
        state.lock().unwrap().map_calls.clear();
        tracker.flush_all_mapped().unwrap();
        if state
            .lock()
            .unwrap()
            .map_calls
            .iter()
            .any(|&(id, _, _)| id == large_ids[large_count - 1])
        {
            saw_last = true;
            assert_eq!(
                large_res[large_count - 1]
                    .state
                    .inner
                    .guest_va_sync
                    .as_ref()
                    .unwrap()
                    .clean_submit_streak(),
                0
            );
            break;
        }
    }
    assert!(
        saw_last,
        "cold large GuestVaSync buffer must detect late writes on its RR turn"
    );

    // Map() resets streak and keeps large buffer hot while mapped; Unmap() leaves streak at 0.
    // Wait out any re-promotion of large_res[large_count - 1] first so exact cold count is stable.
    for _ in 0..GUEST_VA_SYNC_COLD_STREAK_THRESHOLD {
        tracker.flush_all_mapped().unwrap();
    }
    let mut ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(large_res[0].state.inner.map(0, &mut ptr), S_OK);
    assert_eq!(
        large_res[0]
            .state
            .inner
            .guest_va_sync
            .as_ref()
            .unwrap()
            .clean_submit_streak(),
        0
    );
    for _ in 0..(GUEST_VA_SYNC_COLD_STREAK_THRESHOLD + 2) {
        tracker.advance_test_frame();
        let skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
        assert_eq!(
            skipped,
            (2 + MAX_COLD_GUEST_VA_SYNC_SCANS_PER_SUBMIT) as u64
        );
    }
    large_res[0].state.inner.unmap(0, None);
    assert_eq!(
        large_res[0]
            .state
            .inner
            .guest_va_sync
            .as_ref()
            .unwrap()
            .clean_submit_streak(),
        0
    );

    // force_full bypasses all cold GuestVaSync deferral immediately.
    tracker.set_force_full_flush(true);
    state.lock().unwrap().map_calls.clear();
    tracker.flush_all_mapped().unwrap();
    let flushed_ids: HashSet<BufferId> = state
        .lock()
        .unwrap()
        .map_calls
        .iter()
        .map(|&(id, _, _)| id)
        .collect();
    assert!(flushed_ids.contains(&small_id));
    for id in &large_ids {
        assert!(flushed_ids.contains(id));
    }
    for res in &large_res {
        assert_eq!(
            res.state
                .inner
                .guest_va_sync
                .as_ref()
                .unwrap()
                .clean_submit_streak(),
            0
        );
    }
}

#[test]
fn resource_memory_profile_tracks_buffers_textures_reserved_aliased_and_lazy_shadow() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();

    let before = resource_memory_profile_snapshot();

    // 1. Regular upload buffer: tracked_live_bytes == size, shadow stays lazy (0 until Map).
    let buf_size = 8192u64;
    let (buf_res, _buf_id) = make_upload_buffer(Arc::clone(&host), &tracker, buf_size);
    assert_eq!(buf_res.state.inner.tracked_live_bytes, buf_size);
    assert!(buf_res.state.inner.shadow.lock().unwrap().is_none());
    let after_buf_create = resource_memory_profile_snapshot();
    assert!(
        after_buf_create
            .buffers_created
            .saturating_sub(before.buffers_created)
            >= 1
    );
    assert!(after_buf_create.buffers_peak_bytes >= buf_size);

    // First Map() allocates shadow backing once; nested second Map() does not double-count.
    let mut ptr1: *mut c_void = std::ptr::null_mut();
    let mut ptr2: *mut c_void = std::ptr::null_mut();
    assert_eq!(buf_res.state.inner.map(0, &mut ptr1), S_OK);
    assert_eq!(buf_res.state.inner.map(0, &mut ptr2), S_OK);
    assert_eq!(ptr1, ptr2);
    let after_map = resource_memory_profile_snapshot();
    assert!(after_map.buffer_cpu_shadow_peak_bytes >= buf_size);
    assert_eq!(
        buf_res
            .state
            .inner
            .shadow
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .backing
            .len(),
        buf_size as usize
    );

    // 2. Aliased host-import view (owns_host_buffer == false): tracked_live_bytes == 0.
    let slab_id = host
        .create_buffer(
            &BufferDesc::new(
                4096,
                BufferUsage {
                    copy_source: true,
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .unwrap();
    let owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(1u32);
    let mut backing = vec![0u8; 4096];
    let aliased_desc = D3D12_RESOURCE_DESC::buffer(1024, 0);
    let aliased_res = new_resource_with_aliased_host_import(
        Arc::clone(&host),
        ResourceHandle::Buffer(slab_id),
        0,
        aliased_desc,
        D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
        0,
        MemoryClass::Upload,
        backing.as_mut_ptr() as u64,
        &tracker,
        backing.as_mut_ptr() as usize,
        owner,
    );
    assert_eq!(aliased_res.state.inner.tracked_live_bytes, 0);
    assert!(!aliased_res.state.inner.owns_host_buffer);

    // 3. Reserved buffer + 2D BC7 mip-chain texture: reuses estimate_texture_bytes.
    let reserved_buf_id = host
        .create_buffer(&BufferDesc::new(
            4096,
            BufferUsage {
                copy_dest: true,
                ..BufferUsage::NONE
            },
        ))
        .unwrap();
    let reserved_res = new_reserved_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(reserved_buf_id),
        D3D12_RESOURCE_DESC::buffer(4096, 0),
        D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
        0,
        MemoryClass::Device,
        0,
        &tracker,
    );
    assert_eq!(reserved_res.state.inner.tracked_live_bytes, 4096);
    assert!(reserved_res.state.inner.reserved);

    let tex_desc_gantry = TextureDesc::texture_2d(
        128,
        128,
        Format::Bc7Unorm,
        TextureUsage {
            sampled: true,
            ..TextureUsage::NONE
        },
    )
    .with_mips(2);
    let expected_tex_bytes = crate::session_host::estimate_texture_bytes(&tex_desc_gantry);
    assert_eq!(expected_tex_bytes, 32 * 32 * 16 + 16 * 16 * 16);
    let tex_id = host.create_texture(&tex_desc_gantry).unwrap();
    let tex_rd = make_tex_desc(
        128,
        128,
        1,
        2,
        crate::types::DXGI_FORMAT_BC7_UNORM,
        crate::types::D3D12_TEXTURE_LAYOUT_UNKNOWN,
    );
    let tex_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::Bc7Unorm,
        },
        tex_rd,
        D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
        0,
        MemoryClass::Device,
        0,
        &tracker,
    );
    assert_eq!(tex_res.state.inner.tracked_live_bytes, expected_tex_bytes);
    let after_tex_create = resource_memory_profile_snapshot();
    assert!(
        after_tex_create
            .textures_created
            .saturating_sub(before.textures_created)
            >= 1
    );
    assert!(after_tex_create.textures_peak_bytes >= expected_tex_bytes);
    assert!(
        after_tex_create
            .reserved_created
            .saturating_sub(before.reserved_created)
            >= 1
    );

    // 4. Standalone GuestVaSync ResourceInner (new_guest_va_sync_buffer_inner) + shadow snapshot.
    let gvs_size = 4096usize;
    let gvs_mem = vec![0x7Au8; gvs_size];
    let gvs_readable = Arc::new(AtomicBool::new(true));
    let gvs_query = make_guest_va_sync_query(gvs_mem.as_ptr() as usize, gvs_size, gvs_readable);
    let gvs_sync = GuestVaSync::with_initial(
        gvs_mem.as_ptr() as usize,
        gvs_size,
        gvs_query,
        gvs_mem.clone(),
    );
    let gvs_buf_id = host
        .create_buffer(
            &BufferDesc::new(
                gvs_size as u64,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .unwrap();
    let gvs_inner = new_guest_va_sync_buffer_inner(
        Arc::clone(&host),
        gvs_buf_id,
        gvs_size as u64,
        gvs_mem.as_ptr() as u64,
        &tracker,
        gvs_sync,
    );
    assert_eq!(gvs_inner.tracked_live_bytes, gvs_size as u64);

    // 5. Lazy GuestVaSync::new -> flush populates last_flushed once; force_full re-flush does not
    //    double-count, and estimate_d3d12_texture_bytes handles mip_levels==0, 3D, MSAA, width==0.
    let lazy_size = 8192usize;
    let lazy_mem = vec![0x3Cu8; lazy_size];
    let lazy_readable = Arc::new(AtomicBool::new(true));
    let lazy_query = make_guest_va_sync_query(lazy_mem.as_ptr() as usize, lazy_size, lazy_readable);
    let lazy_sync = GuestVaSync::new(lazy_mem.as_ptr() as usize, lazy_size, lazy_query);
    let (lazy_res, _) = make_guest_va_sync_buffer(
        Arc::clone(&host),
        &tracker,
        lazy_mem.as_ptr() as u64,
        lazy_size,
        lazy_sync,
    );
    assert!(
        lazy_res
            .state
            .inner
            .guest_va_sync
            .as_ref()
            .unwrap()
            .last_flushed
            .lock()
            .unwrap()
            .is_none()
    );
    let lazy_first = lazy_res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(lazy_first.guest_va_sync_bytes, lazy_size as u64);
    assert_eq!(lazy_first.largest_single_buffer_bytes(), lazy_size as u64);
    tracker.set_force_full_flush(true);
    let lazy_second = lazy_res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(lazy_second.guest_va_sync_bytes, lazy_size as u64);
    tracker.set_force_full_flush(false);
    assert_eq!(
        lazy_res
            .state
            .inner
            .guest_va_sync
            .as_ref()
            .unwrap()
            .last_flushed
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .len(),
        lazy_size
    );

    assert_eq!(
        estimate_d3d12_texture_bytes(
            &make_tex_desc(
                0,
                4,
                1,
                1,
                crate::types::DXGI_FORMAT_R8G8B8A8_UNORM,
                crate::types::D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ),
            Format::R8G8B8A8Unorm,
        ),
        0
    );
    // 4x4 RGBA8 full mip chain (mip_levels==0 -> 4x4 + 2x2 + 1x1 = 21 texels * 4 = 84 bytes).
    assert_eq!(
        estimate_d3d12_texture_bytes(
            &make_tex_desc(
                4,
                4,
                1,
                0,
                crate::types::DXGI_FORMAT_R8G8B8A8_UNORM,
                crate::types::D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ),
            Format::R8G8B8A8Unorm,
        ),
        84
    );
    // 4x4x2 3D RGBA8 (1 mip) = 32 * 4 = 128 bytes.
    let mut rd_3d = make_tex_desc(
        4,
        4,
        2,
        1,
        crate::types::DXGI_FORMAT_R8G8B8A8_UNORM,
        crate::types::D3D12_TEXTURE_LAYOUT_UNKNOWN,
    );
    rd_3d.dimension = crate::types::D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    assert_eq!(
        estimate_d3d12_texture_bytes(&rd_3d, Format::R8G8B8A8Unorm),
        128
    );

    // Drop all resources and verify destroyed counters advance cleanly.
    drop(lazy_res);
    drop(gvs_inner);
    drop(tex_res);
    drop(reserved_res);
    drop(aliased_res);
    drop(buf_res);
    host.destroy_buffer(slab_id);

    let after_drop = resource_memory_profile_snapshot();
    assert!(
        after_drop
            .buffers_destroyed
            .saturating_sub(before.buffers_destroyed)
            >= 5
    );
    assert!(
        after_drop
            .textures_destroyed
            .saturating_sub(before.textures_destroyed)
            >= 1
    );
    assert!(
        after_drop
            .reserved_destroyed
            .saturating_sub(before.reserved_destroyed)
            >= 1
    );
    // Keep guest backing alive until after drop.
    assert_eq!(backing.len(), 4096);
    assert_eq!(gvs_mem.len(), gvs_size);
    assert_eq!(lazy_mem.len(), lazy_size);
}

#[test]
fn upload_flush_outcome_largest_single_buffer_and_submit_batch_stats() {
    assert_eq!(
        UploadFlushOutcome::default().largest_single_buffer_bytes(),
        0
    );
    assert_eq!(
        UploadFlushOutcome::skipped_clean().largest_single_buffer_bytes(),
        0
    );
    assert_eq!(
        UploadFlushOutcome {
            buffers: 1,
            shadow_bytes: 2048,
            guest_va_sync_bytes: 0,
            skipped_clean: 0,
        }
        .largest_single_buffer_bytes(),
        2048
    );
    assert_eq!(
        UploadFlushOutcome {
            buffers: 1,
            shadow_bytes: 0,
            guest_va_sync_bytes: 16_384,
            skipped_clean: 0,
        }
        .largest_single_buffer_bytes(),
        16_384
    );

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();

    let (small_res, _) = make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, 512);
    let (large_res, _) = make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, 4096);
    let mut p1: *mut c_void = std::ptr::null_mut();
    let mut p2: *mut c_void = std::ptr::null_mut();
    assert_eq!(small_res.state.inner.map(0, &mut p1), S_OK);
    assert_eq!(large_res.state.inner.map(0, &mut p2), S_OK);

    let before = crate::trace::snapshot_upload_flush_stats();
    tracker.flush_all_mapped().unwrap();
    let delta = crate::trace::snapshot_upload_flush_stats().saturating_sub(before);
    assert!(delta.submit_flush_calls >= 1);
    assert!(delta.upload_flush_buffers >= 2);
    assert!(delta.shadow_bytes >= 512 + 4096);
    assert!(delta.latency_buckets.iter().sum::<u64>() >= 1);
}

#[test]
fn range_touches_physical_allocation_walks_runs_and_handles_edge_cases() {
    use crate::exports::GuestVirtualAllocation;
    const BASE: usize = 0x1000_0000;
    const PAGE: usize = 65_536;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_NOACCESS: u32 = 0x01;

    // Layout:
    // [BASE .. BASE + PAGE)         : non-physical, committed RW
    // [BASE + PAGE .. BASE + 2*PAGE): MEM_PHYSICAL, committed RW
    // [BASE + 2*PAGE .. BASE + 3*PAGE): MEM_PHYSICAL, uncommitted NOACCESS
    let query: VirtualAllocationQueryCallback = Arc::new(|addr: usize| {
        if (BASE..BASE + PAGE).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: BASE,
                allocation_size: PAGE,
                region_base: BASE,
                region_size: PAGE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else if (BASE + PAGE..BASE + 2 * PAGE).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: BASE + PAGE,
                allocation_size: 2 * PAGE,
                region_base: BASE + PAGE,
                region_size: PAGE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: true,
            })
        } else if (BASE + 2 * PAGE..BASE + 3 * PAGE).contains(&addr) {
            Some(GuestVirtualAllocation {
                allocation_base: BASE + PAGE,
                allocation_size: 2 * PAGE,
                region_base: BASE + 2 * PAGE,
                region_size: PAGE,
                committed: false,
                protection: PAGE_NOACCESS,
                is_physical: true,
            })
        } else {
            None
        }
    });

    assert!(!range_touches_physical_allocation(&query, 0, 4096));
    assert!(!range_touches_physical_allocation(&query, BASE as u64, 0));
    assert!(!range_touches_physical_allocation(&query, u64::MAX - 8, 16));
    assert!(!range_touches_physical_allocation(
        &query,
        (BASE + 10 * PAGE) as u64,
        4096
    ));
    // Wholly inside non-physical run.
    assert!(!range_touches_physical_allocation(
        &query,
        BASE as u64,
        PAGE as u64
    ));
    // Wholly inside committed physical run.
    assert!(range_touches_physical_allocation(
        &query,
        (BASE + PAGE) as u64,
        4096
    ));
    // Wholly inside uncommitted physical run.
    assert!(range_touches_physical_allocation(
        &query,
        (BASE + 2 * PAGE) as u64,
        4096
    ));
    // Starts in non-physical run and crosses into physical run by 1 byte.
    assert!(range_touches_physical_allocation(
        &query,
        BASE as u64,
        (PAGE + 1) as u64
    ));
    // Starts in non-physical run and spans across both committed and uncommitted physical runs.
    assert!(range_touches_physical_allocation(
        &query,
        (BASE + PAGE - 16) as u64,
        (PAGE + 32) as u64
    ));
}

#[test]
fn guest_va_sync_transient_pinner_releases_pin_before_host_upload_and_skips_unmapped() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner};
    use std::sync::atomic::AtomicUsize;

    struct EventPin {
        state: Arc<Mutex<RecordingState>>,
        active: Arc<AtomicUsize>,
    }
    impl GuestMemoryPin for EventPin {}
    impl Drop for EventPin {
        fn drop(&mut self) {
            self.active.fetch_sub(1, Ordering::AcqRel);
            self.state.lock().unwrap().events.push("pin_drop");
        }
    }

    struct EventPinner {
        allow: Arc<AtomicBool>,
        state: Arc<Mutex<RecordingState>>,
        acquires: Arc<AtomicUsize>,
        active: Arc<AtomicUsize>,
    }
    impl GuestMemoryPinner for EventPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            if !self.allow.load(Ordering::Acquire) {
                return None;
            }
            self.acquires.fetch_add(1, Ordering::AcqRel);
            self.active.fetch_add(1, Ordering::AcqRel);
            self.state.lock().unwrap().events.push("pin_acquire");
            Some(Box::new(EventPin {
                state: Arc::clone(&self.state),
                active: Arc::clone(&self.active),
            }))
        }
    }

    let size = 8192usize;
    let mut guest_mem = vec![0x11u8; size];
    let readable = Arc::new(AtomicBool::new(true));
    let allow_pin = Arc::new(AtomicBool::new(true));
    let acquires = Arc::new(AtomicUsize::new(0));
    let active = Arc::new(AtomicUsize::new(0));
    let query = make_guest_va_sync_query(guest_mem.as_ptr() as usize, size, Arc::clone(&readable));

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(EventPinner {
        allow: Arc::clone(&allow_pin),
        state: Arc::clone(&state),
        acquires: Arc::clone(&acquires),
        active: Arc::clone(&active),
    });

    let tracker = UploadTracker::default();
    let sync =
        GuestVaSync::with_transient_pinner(guest_mem.as_ptr() as usize, size, query, Some(pinner));
    assert!(!sync.has_lifetime_pin());
    let (res, buf_id) = make_guest_va_sync_buffer(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        &tracker,
        guest_mem.as_ptr() as u64,
        size,
        sync,
    );
    assert_eq!(active.load(Ordering::Acquire), 0);

    // 1. Initial full flush acquires transient pin and drops it BEFORE `host_map`.
    state.lock().unwrap().events.clear();
    let first = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(first.buffers, 1);
    assert_eq!(first.guest_va_sync_bytes, size as u64);
    assert_eq!(active.load(Ordering::Acquire), 0);
    assert_eq!(
        state.lock().unwrap().events,
        vec!["pin_acquire", "pin_drop", "host_map"]
    );
    assert_eq!(read_host_bytes(&host, buf_id, 0, size), vec![0x11u8; size]);

    // 2. Clean flush acquires and releases transient pin without mapping host buffer.
    state.lock().unwrap().events.clear();
    let clean = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(clean, UploadFlushOutcome::skipped_clean());
    assert_eq!(active.load(Ordering::Acquire), 0);
    assert_eq!(
        state.lock().unwrap().events,
        vec!["pin_acquire", "pin_drop"]
    );

    // 3. Incremental dirty flush copies changed 4 KiB chunk and drops pin BEFORE `host_map`.
    guest_mem[4096..4128].fill(0x55);
    state.lock().unwrap().events.clear();
    let dirty = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(dirty.buffers, 1);
    assert_eq!(dirty.guest_va_sync_bytes, 4096);
    assert_eq!(active.load(Ordering::Acquire), 0);
    assert_eq!(
        state.lock().unwrap().events,
        vec!["pin_acquire", "pin_drop", "host_map"]
    );
    assert_eq!(read_host_bytes(&host, buf_id, 4096, 32), vec![0x55u8; 32]);

    // 4. When `pin_readable` returns `None` (concurrent unmap), flush skips cleanly.
    allow_pin.store(false, Ordering::Release);
    guest_mem[0..16].fill(0x99);
    state.lock().unwrap().events.clear();
    let skipped_pin = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(skipped_pin, UploadFlushOutcome::default());
    assert!(state.lock().unwrap().events.is_empty());
    assert_eq!(read_host_bytes(&host, buf_id, 0, 16), vec![0x11u8; 16]);

    // 5. When `query` reports uncommitted/unmapped, flush skips cleanly without faulting.
    allow_pin.store(true, Ordering::Release);
    readable.store(false, Ordering::Release);
    state.lock().unwrap().events.clear();
    let skipped_query = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(skipped_query, UploadFlushOutcome::default());
    assert!(state.lock().unwrap().events.is_empty());
    assert_eq!(read_host_bytes(&host, buf_id, 0, 16), vec![0x11u8; 16]);

    // 6. Remapping resumes syncing updated bytes and immediately releases the transient pin.
    readable.store(true, Ordering::Release);
    state.lock().unwrap().events.clear();
    let resumed = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(resumed.buffers, 1);
    assert_eq!(resumed.guest_va_sync_bytes, 4096);
    assert_eq!(active.load(Ordering::Acquire), 0);
    assert_eq!(
        state.lock().unwrap().events,
        vec!["pin_acquire", "pin_drop", "host_map"]
    );
    assert_eq!(read_host_bytes(&host, buf_id, 0, 16), vec![0x99u8; 16]);
    assert_eq!(acquires.load(Ordering::Acquire), 4);
    drop(res);
}

/// Deterministic splitmix64 PRNG for randomized reference-model tests (no external crates).
struct TestRng(u64);

impl TestRng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        if upper == 0 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }
}

/// Simple reference model for 4 KiB block-granularity dirty diffing.
fn reference_diff_4k(src: &[u8], prev: &[u8]) -> (Vec<Range<usize>>, Vec<u8>) {
    assert_eq!(src.len(), prev.len());
    const CHUNK: usize = 4096;
    let mut spans: Vec<Range<usize>> = Vec::new();
    let mut staging: Vec<u8> = Vec::new();
    let mut offset = 0usize;
    while offset < src.len() {
        let end = (offset + CHUNK).min(src.len());
        if src[offset..end] != prev[offset..end] {
            if let Some(last) = spans.last_mut()
                && last.end == offset
            {
                last.end = end;
            } else {
                spans.push(offset..end);
            }
            staging.extend_from_slice(&src[offset..end]);
        }
        offset = end;
    }
    (spans, staging)
}

#[test]
fn guest_va_sync_single_pass_diff_matches_reference_model_under_random_mutations() {
    let mut rng = TestRng::new(0x51A6_1E9A_5501_2026);

    // Direct helper checks: clean input allocates zero capacity; non-4K sizes match reference.
    for size in [0usize, 1, 137, 4095, 4096, 4097, 16 * 1024 + 137, 64 * 1024] {
        let prev: Vec<u8> = (0..size).map(|_| rng.next_u8()).collect();
        let (clean_spans, clean_staging) = unsafe { diff_blocks_single_pass(prev.as_ptr(), &prev) };
        assert!(clean_spans.is_empty());
        assert!(clean_staging.is_empty());
        assert_eq!(clean_spans.capacity(), 0);
        assert_eq!(clean_staging.capacity(), 0);

        let mut cur = prev.clone();
        if size > 0 {
            for _ in 0..8 {
                let idx = rng.next_usize(size);
                cur[idx] ^= rng.next_u8().max(1);
            }
        }
        let got = unsafe { diff_blocks_single_pass(cur.as_ptr(), &prev) };
        let expected = reference_diff_4k(&cur, &prev);
        assert_eq!(got, expected, "size={size}");
    }

    // End-to-end GuestVaSync randomized reference-model check across non-4K and multi-block sizes.
    for &size in &[4095usize, 4096, 4097, 16 * 1024 + 137, 64 * 1024 + 511] {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let mut guest_mem: Vec<u8> = (0..size).map(|_| rng.next_u8()).collect();
        let mut ref_host = guest_mem.clone();
        let readable = Arc::new(AtomicBool::new(true));
        let query = make_guest_va_sync_query(guest_mem.as_ptr() as usize, size, readable);
        let sync =
            GuestVaSync::with_initial(guest_mem.as_ptr() as usize, size, query, guest_mem.clone());
        let (res, buf_id) = make_guest_va_sync_buffer(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            &tracker,
            guest_mem.as_ptr() as u64,
            size,
            sync,
        );
        // Seed host buffer to match the initial snapshot.
        {
            let mut mapped = host.inner.map_buffer(buf_id, 0, size as u64).unwrap();
            mapped.write(0, &guest_mem).unwrap();
            host.inner.unmap_buffer(mapped);
        }

        for round in 0..40 {
            let mode = rng.next_usize(6);
            match mode {
                0 => {
                    // Clean round: zero changes.
                }
                1 => {
                    // Single random byte mutation.
                    let idx = rng.next_usize(size);
                    guest_mem[idx] = rng.next_u8();
                }
                2 => {
                    // Multiple disjoint single-byte mutations across blocks.
                    let count = 2 + rng.next_usize(5);
                    for _ in 0..count {
                        let idx = rng.next_usize(size);
                        guest_mem[idx] = rng.next_u8();
                    }
                }
                3 => {
                    // Random contiguous range crossing block boundaries.
                    let start = rng.next_usize(size);
                    let max_len = (size - start).min(12 * 1024);
                    let len = 1 + rng.next_usize(max_len);
                    let val = rng.next_u8();
                    guest_mem[start..start + len].fill(val);
                }
                4 => {
                    // Write identical bytes (no net change).
                    let idx = rng.next_usize(size);
                    let same = guest_mem[idx];
                    guest_mem[idx] = same;
                }
                _ => {
                    // Boundary bytes (first, middle, last).
                    guest_mem[0] ^= 0x55;
                    guest_mem[size / 2] ^= 0xAA;
                    guest_mem[size - 1] ^= 0x33;
                }
            }

            let (expected_spans, expected_staging) = reference_diff_4k(&guest_mem, &ref_host);
            let expected_dirty_bytes: u64 = expected_staging.len() as u64;
            state.lock().unwrap().map_calls.clear();
            let outcome = res.state.inner.flush_upload_detailed().unwrap();
            if expected_spans.is_empty() {
                assert_eq!(
                    outcome,
                    UploadFlushOutcome::skipped_clean(),
                    "size={size} round={round}"
                );
                assert!(
                    state.lock().unwrap().map_calls.is_empty(),
                    "size={size} round={round}"
                );
            } else {
                let first_start = expected_spans.first().unwrap().start as u64;
                let last_end = expected_spans.last().unwrap().end as u64;
                assert_eq!(
                    outcome,
                    UploadFlushOutcome {
                        buffers: 1,
                        shadow_bytes: 0,
                        guest_va_sync_bytes: expected_dirty_bytes,
                        skipped_clean: 0,
                    },
                    "size={size} round={round}"
                );
                // Must map the host buffer exactly once for all changed spans of the flush.
                assert_eq!(
                    state.lock().unwrap().map_calls,
                    vec![(buf_id, first_start, last_end - first_start)],
                    "size={size} round={round}"
                );
                ref_host.copy_from_slice(&guest_mem);
            }
            assert_eq!(
                read_host_bytes(&host, buf_id, 0, size),
                ref_host,
                "size={size} round={round}"
            );
        }
        drop(res);
    }
}

#[test]
fn guest_va_sync_torn_read_is_repaired_on_next_flush_and_never_lost() {
    use std::sync::atomic::AtomicU8;

    // 1. Deterministic half-block torn write: host and `last_flushed` receive the torn bytes, and
    //    the next flush after the write completes detects the remaining half and repairs the host.
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let size = 8192usize;
    let mut guest_mem = vec![0x11u8; size];
    let readable = Arc::new(AtomicBool::new(true));
    let query = make_guest_va_sync_query(guest_mem.as_ptr() as usize, size, readable);
    let sync = GuestVaSync::new(guest_mem.as_ptr() as usize, size, query);
    let (res, buf_id) = make_guest_va_sync_buffer(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        &tracker,
        guest_mem.as_ptr() as u64,
        size,
        sync,
    );
    let _ = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(read_host_bytes(&host, buf_id, 0, size), vec![0x11u8; size]);

    // First half of block 0 written (simulating a torn observation mid-store).
    guest_mem[0..2048].fill(0x22);
    let torn = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(torn.buffers, 1);
    assert_eq!(torn.guest_va_sync_bytes, 4096);
    assert_eq!(read_host_bytes(&host, buf_id, 0, 2048), vec![0x22u8; 2048]);
    assert_eq!(
        read_host_bytes(&host, buf_id, 2048, 2048),
        vec![0x11u8; 2048]
    );

    // Second half completes: next flush must detect the mismatch against the torn baseline.
    guest_mem[2048..4096].fill(0x22);
    let repaired = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(repaired.buffers, 1);
    assert_eq!(repaired.guest_va_sync_bytes, 4096);
    assert_eq!(read_host_bytes(&host, buf_id, 0, 4096), vec![0x22u8; 4096]);
    assert_eq!(
        res.state.inner.flush_upload_detailed().unwrap(),
        UploadFlushOutcome::skipped_clean()
    );
    drop(res);

    // 2. Real concurrent writer thread mutating guest bytes while flushes run repeatedly: after
    //    the writer finishes, one final flush must converge the host to the exact final guest
    //    bytes with zero lost updates.
    let conc_size = 64 * 1024usize;
    let guest_atomic: Vec<AtomicU8> = (0..conc_size).map(|_| AtomicU8::new(0x01)).collect();
    let base_addr = guest_atomic.as_ptr() as usize;
    let conc_readable = Arc::new(AtomicBool::new(true));
    let conc_query = make_guest_va_sync_query(base_addr, conc_size, conc_readable);
    let conc_host =
        RecordingHost::with_shared_state(Arc::new(Mutex::new(RecordingState::default())));
    let conc_tracker = UploadTracker::default();
    let conc_sync = GuestVaSync::new(base_addr, conc_size, conc_query);
    let (conc_res, conc_buf_id) = make_guest_va_sync_buffer(
        Arc::clone(&conc_host) as Arc<dyn HostGpu>,
        &conc_tracker,
        base_addr as u64,
        conc_size,
        conc_sync,
    );
    let _ = conc_res.state.inner.flush_upload_detailed().unwrap();

    let writer_done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let blocks = conc_size / 4096;
            for gen_idx in 1u8..=160u8 {
                let b0 = (gen_idx as usize * 3) % blocks;
                let b1 = (b0 + 5) % blocks;
                for block in [b0, b1] {
                    let start = block * 4096;
                    // Write across the whole 4 KiB block to maximize mid-block tear overlap.
                    for off in (0..4096).step_by(64) {
                        guest_atomic[start + off].store(gen_idx, Ordering::Relaxed);
                        guest_atomic[start + off + 63]
                            .store(gen_idx.wrapping_mul(7), Ordering::Relaxed);
                    }
                }
            }
            writer_done.store(true, Ordering::Release);
        });
        while !writer_done.load(Ordering::Acquire) {
            let _ = conc_res.state.inner.flush_upload_detailed().unwrap();
        }
    });

    // Final flush after writer stops must repair any earlier torn reads completely.
    let _ = conc_res.state.inner.flush_upload_detailed().unwrap();
    let expected_final: Vec<u8> = guest_atomic
        .iter()
        .map(|b| b.load(Ordering::Relaxed))
        .collect();
    assert_eq!(
        read_host_bytes(&conc_host, conc_buf_id, 0, conc_size),
        expected_final
    );
    assert_eq!(
        conc_res.state.inner.flush_upload_detailed().unwrap(),
        UploadFlushOutcome::skipped_clean()
    );
    drop(conc_res);
}

#[test]
fn multi_span_flush_maps_host_buffer_once_and_preserves_untouched_gaps() {
    // 1. GuestVaSync with 4 disjoint dirty blocks (1, 3, 7, 14 out of 16).
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let size = 16 * 4096usize;
    let mut guest_mem = vec![0x10u8; size];
    let readable = Arc::new(AtomicBool::new(true));
    let query = make_guest_va_sync_query(guest_mem.as_ptr() as usize, size, readable);
    let sync =
        GuestVaSync::with_initial(guest_mem.as_ptr() as usize, size, query, guest_mem.clone());
    let (gvs_res, gvs_id) = make_guest_va_sync_buffer(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        &tracker,
        guest_mem.as_ptr() as u64,
        size,
        sync,
    );
    {
        let mut mapped = host.inner.map_buffer(gvs_id, 0, size as u64).unwrap();
        mapped.write(0, &vec![0x5Au8; size]).unwrap();
        host.inner.unmap_buffer(mapped);
    }
    for (block, pat) in [(1usize, 0xA1u8), (3, 0xA3), (7, 0xA7), (14, 0xAE)] {
        guest_mem[block * 4096 + 17] = pat;
    }
    state.lock().unwrap().map_calls.clear();
    let outcome = gvs_res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(
        outcome,
        UploadFlushOutcome {
            buffers: 1,
            shadow_bytes: 0,
            guest_va_sync_bytes: 4 * 4096,
            skipped_clean: 0,
        }
    );
    assert_eq!(
        state.lock().unwrap().map_calls,
        vec![(gvs_id, 4096, 14 * 4096)]
    );
    for (block, pat) in [(1usize, 0xA1u8), (3, 0xA3), (7, 0xA7), (14, 0xAE)] {
        assert_eq!(
            read_host_bytes(&host, gvs_id, (block * 4096 + 17) as u64, 1),
            vec![pat]
        );
    }
    for gap_block in [0usize, 2, 4, 5, 6, 8, 9, 10, 11, 12, 13, 15] {
        assert_eq!(
            read_host_bytes(&host, gvs_id, (gap_block * 4096) as u64, 32),
            vec![0x5Au8; 32],
            "untouched gap block {gap_block} must not be overwritten"
        );
    }

    // 2. Map failure on multi-span GuestVaSync preserves dirty state for retry.
    guest_mem[2 * 4096] = 0xB2;
    guest_mem[12 * 4096] = 0xBC;
    state.lock().unwrap().fail_next_map = true;
    state.lock().unwrap().map_calls.clear();
    assert!(matches!(
        gvs_res.state.inner.flush_upload_detailed(),
        Err(GpuError::DeviceLost)
    ));
    state.lock().unwrap().map_calls.clear();
    let retry = gvs_res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(retry.guest_va_sync_bytes, 2 * 4096);
    assert_eq!(
        state.lock().unwrap().map_calls,
        vec![(gvs_id, 2 * 4096, 11 * 4096)]
    );
    assert_eq!(read_host_bytes(&host, gvs_id, 2 * 4096, 1), vec![0xB2]);
    assert_eq!(read_host_bytes(&host, gvs_id, 12 * 4096, 1), vec![0xBC]);
    drop(gvs_res);

    // 3. Watched shadow buffer with 3 disjoint dirty pages [0, 4, 9] out of 10.
    let mock_state = Arc::new(Mutex::new(MockWatchedState {
        next_dirty_pages: vec![9, 0, 4],
        overflow: false,
        reset_calls: 0,
        poll_calls: Vec::new(),
    }));
    let dirty_tracker = Arc::new(MockDirtyTracker {
        page_size: 4096,
        allocations: Mutex::new(Vec::new()),
        mock_state: Arc::clone(&mock_state),
        host_state: Arc::clone(&state),
    });
    let watched_tracker = UploadTracker::with_dirty_page_tracker(Some(dirty_tracker));
    let watched_size = 10 * 4096usize;
    let (w_res, w_id) = make_upload_buffer(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        &watched_tracker,
        watched_size as u64,
    );
    let mut w_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(w_res.state.inner.map(0, &mut w_ptr), S_OK);
    {
        let mut mapped = host.inner.map_buffer(w_id, 0, watched_size as u64).unwrap();
        mapped.write(0, &vec![0x6Bu8; watched_size]).unwrap();
        host.inner.unmap_buffer(mapped);
    }
    unsafe {
        let slice = std::slice::from_raw_parts_mut(w_ptr.cast::<u8>(), watched_size);
        slice[0..4096].fill(0xC0);
        slice[4 * 4096..5 * 4096].fill(0xC4);
        slice[9 * 4096..10 * 4096].fill(0xC9);
    }
    {
        let mut st = state.lock().unwrap();
        st.map_calls.clear();
        st.events.clear();
    }
    let w_out = w_res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(
        w_out,
        UploadFlushOutcome {
            buffers: 1,
            shadow_bytes: 3 * 4096,
            guest_va_sync_bytes: 0,
            skipped_clean: 0,
        }
    );
    {
        let st = state.lock().unwrap();
        assert_eq!(st.events, vec!["poll_reset", "host_map"]);
        assert_eq!(st.map_calls, vec![(w_id, 0, watched_size as u64)]);
    }
    assert_eq!(read_host_bytes(&host, w_id, 0, 16), vec![0xC0; 16]);
    assert_eq!(read_host_bytes(&host, w_id, 4 * 4096, 16), vec![0xC4; 16]);
    assert_eq!(read_host_bytes(&host, w_id, 9 * 4096, 16), vec![0xC9; 16]);
    for gap_page in [1usize, 2, 3, 5, 6, 7, 8] {
        assert_eq!(
            read_host_bytes(&host, w_id, (gap_page * 4096) as u64, 16),
            vec![0x6B; 16]
        );
    }
    drop(w_res);

    // 4. Small (< 16 KiB) mapped heap shadow buffer (12 KiB = 3 blocks), mutating blocks 0 & 2.
    let small_size = 12 * 1024usize;
    let (s_res, s_id) = make_upload_buffer(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        &tracker,
        small_size as u64,
    );
    let mut s_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(s_res.state.inner.map(0, &mut s_ptr), S_OK);
    // Initial full flush establishes the kept copy.
    assert_eq!(
        s_res
            .state
            .inner
            .flush_upload_detailed()
            .unwrap()
            .shadow_bytes,
        small_size as u64
    );
    // Seed middle host block with sentinel to confirm the single-map flush leaves gaps alone.
    {
        let mut mapped = host.inner.map_buffer(s_id, 4096, 4096).unwrap();
        mapped.write(0, &vec![0x7Cu8; 4096]).unwrap();
        host.inner.unmap_buffer(mapped);
    }
    unsafe {
        let slice = std::slice::from_raw_parts_mut(s_ptr.cast::<u8>(), small_size);
        slice[10] = 0xD0;
        slice[2 * 4096 + 20] = 0xD2;
    }
    state.lock().unwrap().map_calls.clear();
    let s_out = s_res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(
        s_out,
        UploadFlushOutcome {
            buffers: 1,
            shadow_bytes: 8192,
            guest_va_sync_bytes: 0,
            skipped_clean: 0,
        }
    );
    assert_eq!(
        state.lock().unwrap().map_calls,
        vec![(s_id, 0, small_size as u64)]
    );
    assert_eq!(read_host_bytes(&host, s_id, 10, 1), vec![0xD0]);
    assert_eq!(read_host_bytes(&host, s_id, 2 * 4096 + 20, 1), vec![0xD2]);
    assert_eq!(read_host_bytes(&host, s_id, 4096, 32), vec![0x7C; 32]);
}

#[test]
fn small_mapped_shadow_skips_clean_and_full_copies_new_or_recreated_host_buffer() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let size = 4096usize;

    // 1. Brand-new host buffer pre-filled with garbage (0xCC) + all-zero shadow MUST get a full
    //    copy on its first flush, then skip on clean repeat flushes.
    let (res, buf_id) =
        make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, size as u64);
    {
        let mut mapped = host.inner.map_buffer(buf_id, 0, size as u64).unwrap();
        mapped.write(0, &vec![0xCCu8; size]).unwrap();
        host.inner.unmap_buffer(mapped);
    }
    let mut ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
    state.lock().unwrap().map_calls.clear();
    let first = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(
        first,
        UploadFlushOutcome {
            buffers: 1,
            shadow_bytes: size as u64,
            guest_va_sync_bytes: 0,
            skipped_clean: 0,
        }
    );
    assert_eq!(
        state.lock().unwrap().map_calls,
        vec![(buf_id, 0, size as u64)]
    );
    assert_eq!(read_host_bytes(&host, buf_id, 0, size), vec![0u8; size]);

    // Clean repeat flush skips without touching host memory.
    state.lock().unwrap().map_calls.clear();
    assert_eq!(
        res.state.inner.flush_upload_detailed().unwrap(),
        UploadFlushOutcome::skipped_clean()
    );
    assert!(state.lock().unwrap().map_calls.is_empty());

    // 2. Partial Unmap(Some(range)) keeps the kept copy in sync so reverting bytes later is seen.
    unsafe {
        let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), size);
        slice[0..size].fill(0x11);
    }
    let _ = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(read_host_bytes(&host, buf_id, 0, size), vec![0x11u8; size]);
    unsafe {
        let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), size);
        slice[64..128].fill(0x22);
    }
    let sub = D3D12_RANGE {
        begin: 64,
        end: 128,
    };
    unsafe { resource_unmap(res.as_void_ptr(), 0, &sub) };
    assert_eq!(read_host_bytes(&host, buf_id, 64, 64), vec![0x22u8; 64]);

    // Re-map and revert [64..128] back to 0x11: must NOT be skipped as unchanged.
    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
    unsafe {
        let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), size);
        slice[64..128].fill(0x11);
    }
    state.lock().unwrap().map_calls.clear();
    let reverted = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(reverted.buffers, 1);
    assert_eq!(read_host_bytes(&host, buf_id, 64, 64), vec![0x11u8; 64]);

    // 3. Simulated recreated host BufferId for the same shadow slot forces a full copy.
    let other_buf_id = host
        .create_buffer(
            &BufferDesc::new(
                size as u64,
                BufferUsage {
                    constant: true,
                    ..BufferUsage::default()
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .unwrap();
    {
        let mut mapped = host.inner.map_buffer(buf_id, 0, size as u64).unwrap();
        mapped.write(0, &vec![0xEEu8; size]).unwrap();
        host.inner.unmap_buffer(mapped);
    }
    res.state
        .inner
        .store_small_shadow_last_flushed(other_buf_id, vec![0x11u8; size]);
    state.lock().unwrap().map_calls.clear();
    let recreated_id_flush = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(recreated_id_flush.buffers, 1);
    assert_eq!(recreated_id_flush.shadow_bytes, size as u64);
    assert_eq!(
        state.lock().unwrap().map_calls,
        vec![(buf_id, 0, size as u64)]
    );
    assert_eq!(read_host_bytes(&host, buf_id, 0, size), vec![0x11u8; size]);
    host.destroy_buffer(other_buf_id);

    // 4. force_full_flush bypasses clean skip and refreshes the kept copy.
    tracker.set_force_full_flush(true);
    state.lock().unwrap().map_calls.clear();
    let forced = res.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(forced.buffers, 1);
    assert_eq!(forced.shadow_bytes, size as u64);
    tracker.set_force_full_flush(false);
    state.lock().unwrap().map_calls.clear();
    assert_eq!(
        res.state.inner.flush_upload_detailed().unwrap(),
        UploadFlushOutcome::skipped_clean()
    );
    assert!(state.lock().unwrap().map_calls.is_empty());

    // 5. Dropping the resource removes its kept copy; a newly created buffer of the same size
    //    must get a full copy on its first flush.
    let old_key = res.state.inner.small_shadow_key();
    let old_host_key = host_arc_key(&res.state.inner.host);
    drop(res);
    assert!(
        !small_shadow_last_flushed()
            .lock()
            .unwrap()
            .get(&old_key)
            .is_some_and(|entry| entry.host_key == old_host_key && entry.buf_id == buf_id)
    );

    let (res2, buf_id2) =
        make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, size as u64);
    {
        let mut mapped = host.inner.map_buffer(buf_id2, 0, size as u64).unwrap();
        mapped.write(0, &vec![0xDDu8; size]).unwrap();
        host.inner.unmap_buffer(mapped);
    }
    let mut ptr2: *mut c_void = std::ptr::null_mut();
    assert_eq!(res2.state.inner.map(0, &mut ptr2), S_OK);
    // Failed first flush must still require a full copy on retry.
    state.lock().unwrap().fail_next_map = true;
    assert!(matches!(
        res2.state.inner.flush_upload_detailed(),
        Err(GpuError::DeviceLost)
    ));
    state.lock().unwrap().map_calls.clear();
    let second_first = res2.state.inner.flush_upload_detailed().unwrap();
    assert_eq!(second_first.buffers, 1);
    assert_eq!(second_first.shadow_bytes, size as u64);
    assert_eq!(
        state.lock().unwrap().map_calls,
        vec![(buf_id2, 0, size as u64)]
    );
    assert_eq!(read_host_bytes(&host, buf_id2, 0, size), vec![0u8; size]);
    state.lock().unwrap().map_calls.clear();
    assert_eq!(
        res2.state.inner.flush_upload_detailed().unwrap(),
        UploadFlushOutcome::skipped_clean()
    );
    assert!(state.lock().unwrap().map_calls.is_empty());
}

#[test]
fn small_mapped_shadow_random_mutations_match_reference_model() {
    let mut rng = TestRng::new(0x5AA1_15AD_0B0F_2026);
    for &size in &[
        64usize,
        512,
        4096,
        4097,
        12 * 1024,
        DIRTY_PAGE_WATCH_MIN_BYTES - 1,
    ] {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        let (res, buf_id) =
            make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, size as u64);
        // Pre-fill host with non-zero bytes so the initial flush must overwrite every byte.
        {
            let mut mapped = host.inner.map_buffer(buf_id, 0, size as u64).unwrap();
            mapped.write(0, &vec![0xA5u8; size]).unwrap();
            host.inner.unmap_buffer(mapped);
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
        let mut ref_shadow = vec![0u8; size];
        let mut ref_host = vec![0xA5u8; size];
        let mut has_full_baseline = false;

        for round in 0..50 {
            let op = rng.next_usize(7);
            match op {
                0 => {
                    // Clean flush (no write).
                }
                1 => {
                    // Random single-byte write.
                    let idx = rng.next_usize(size);
                    let val = rng.next_u8();
                    unsafe { *ptr.cast::<u8>().add(idx) = val };
                    ref_shadow[idx] = val;
                }
                2 => {
                    // Several disjoint writes across blocks.
                    let n = 2 + rng.next_usize(4);
                    for _ in 0..n {
                        let idx = rng.next_usize(size);
                        let val = rng.next_u8();
                        unsafe { *ptr.cast::<u8>().add(idx) = val };
                        ref_shadow[idx] = val;
                    }
                }
                3 => {
                    // Random subrange write + partial Unmap + immediate re-Map.
                    let start = rng.next_usize(size);
                    let len = 1 + rng.next_usize((size - start).min(256));
                    let val = rng.next_u8();
                    unsafe {
                        std::slice::from_raw_parts_mut(ptr.cast::<u8>().add(start), len).fill(val);
                    }
                    ref_shadow[start..start + len].fill(val);
                    let range = D3D12_RANGE {
                        begin: start,
                        end: start + len,
                    };
                    unsafe { resource_unmap(res.as_void_ptr(), 0, &range) };
                    ref_host[start..start + len].copy_from_slice(&ref_shadow[start..start + len]);
                    if start == 0 && len == size {
                        has_full_baseline = true;
                    }
                    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
                }
                4 => {
                    // Full Unmap(null) + immediate re-Map.
                    let idx = rng.next_usize(size);
                    let val = rng.next_u8();
                    unsafe { *ptr.cast::<u8>().add(idx) = val };
                    ref_shadow[idx] = val;
                    unsafe { resource_unmap(res.as_void_ptr(), 0, std::ptr::null()) };
                    ref_host.copy_from_slice(&ref_shadow);
                    has_full_baseline = true;
                    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
                }
                5 => {
                    // Unflushed byte write plus partial Unmap of a separate subrange, then re-Map.
                    let extra_idx = rng.next_usize(size);
                    let extra_val = rng.next_u8();
                    unsafe { *ptr.cast::<u8>().add(extra_idx) = extra_val };
                    ref_shadow[extra_idx] = extra_val;
                    let start = rng.next_usize(size);
                    let len = 1 + rng.next_usize((size - start).min(64));
                    let val = rng.next_u8();
                    unsafe {
                        std::slice::from_raw_parts_mut(ptr.cast::<u8>().add(start), len).fill(val);
                    }
                    ref_shadow[start..start + len].fill(val);
                    let range = D3D12_RANGE {
                        begin: start,
                        end: start + len,
                    };
                    unsafe { resource_unmap(res.as_void_ptr(), 0, &range) };
                    ref_host[start..start + len].copy_from_slice(&ref_shadow[start..start + len]);
                    if start == 0 && len == size {
                        has_full_baseline = true;
                    }
                    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
                }
                _ => {
                    // No-op write of the same byte value.
                    let idx = rng.next_usize(size);
                    let same = ref_shadow[idx];
                    unsafe { *ptr.cast::<u8>().add(idx) = same };
                }
            }

            state.lock().unwrap().map_calls.clear();
            let outcome = res.state.inner.flush_upload_detailed().unwrap();
            if !has_full_baseline {
                assert_eq!(
                    outcome,
                    UploadFlushOutcome {
                        buffers: 1,
                        shadow_bytes: size as u64,
                        guest_va_sync_bytes: 0,
                        skipped_clean: 0,
                    },
                    "size={size} round={round}"
                );
                assert_eq!(
                    state.lock().unwrap().map_calls,
                    vec![(buf_id, 0, size as u64)],
                    "size={size} round={round}"
                );
                ref_host.copy_from_slice(&ref_shadow);
                has_full_baseline = true;
            } else {
                let (expected_spans, expected_staging) = reference_diff_4k(&ref_shadow, &ref_host);
                if expected_spans.is_empty() {
                    assert_eq!(
                        outcome,
                        UploadFlushOutcome::skipped_clean(),
                        "size={size} round={round}"
                    );
                    assert!(
                        state.lock().unwrap().map_calls.is_empty(),
                        "size={size} round={round}"
                    );
                } else {
                    let first_start = expected_spans.first().unwrap().start as u64;
                    let last_end = expected_spans.last().unwrap().end as u64;
                    assert_eq!(
                        outcome,
                        UploadFlushOutcome {
                            buffers: 1,
                            shadow_bytes: expected_staging.len() as u64,
                            guest_va_sync_bytes: 0,
                            skipped_clean: 0,
                        },
                        "size={size} round={round}"
                    );
                    assert_eq!(
                        state.lock().unwrap().map_calls,
                        vec![(buf_id, first_start, last_end - first_start)],
                        "size={size} round={round}"
                    );
                    ref_host.copy_from_slice(&ref_shadow);
                }
            }
            assert_eq!(
                read_host_bytes(&host, buf_id, 0, size),
                ref_host,
                "size={size} round={round}"
            );
        }
        drop(res);
    }
}

#[test]
fn unmap_takes_times_only_when_timing_consumer_is_enabled() {
    use std::sync::atomic::AtomicUsize;

    assert_eq!(unmap_timing_enabled(), crate::trace::d3d12_trace_enabled());

    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();
    let (res, buf_id) = make_upload_buffer(Arc::clone(&host) as Arc<dyn HostGpu>, &tracker, 1024);

    let clock_calls = AtomicUsize::new(0);
    let mut ptr: *mut c_void = std::ptr::null_mut();

    // 1. Shadow Upload buffer with timing disabled -> 0 clock calls across full, partial, clean,
    //    and force_full unmaps, while flush stats counters and host bytes still update.
    let before = crate::trace::snapshot_upload_flush_stats();
    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
    unsafe {
        std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 1024)[0..64].fill(0x31);
    }
    res.state
        .inner
        .unmap_with_clock(0, Some(D3D12_RANGE { begin: 0, end: 64 }), false, || {
            clock_calls.fetch_add(1, Ordering::Relaxed);
            std::time::Instant::now()
        });
    assert_eq!(clock_calls.load(Ordering::Relaxed), 0);
    assert_eq!(read_host_bytes(&host, buf_id, 0, 64), vec![0x31; 64]);

    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
    res.state
        .inner
        .unmap_with_clock(0, Some(D3D12_RANGE { begin: 0, end: 0 }), false, || {
            clock_calls.fetch_add(1, Ordering::Relaxed);
            std::time::Instant::now()
        });
    assert_eq!(clock_calls.load(Ordering::Relaxed), 0);

    tracker.set_force_full_flush(true);
    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
    res.state.inner.unmap_with_clock(0, None, false, || {
        clock_calls.fetch_add(1, Ordering::Relaxed);
        std::time::Instant::now()
    });
    assert_eq!(clock_calls.load(Ordering::Relaxed), 0);
    tracker.set_force_full_flush(false);

    let delta = crate::trace::snapshot_upload_flush_stats().saturating_sub(before);
    assert!(delta.unmap_flush_calls >= 3);
    assert!(delta.upload_flush_skipped_clean >= 1);
    assert!(delta.shadow_bytes >= 64 + 1024);

    // 2. Shadow Upload buffer with timing enabled -> 2 clock calls on real flush, 0 on nested
    //    unmap and 0 on empty {0, 0} clean unmap.
    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
    res.state
        .inner
        .unmap_with_clock(0, Some(D3D12_RANGE { begin: 0, end: 32 }), true, || {
            clock_calls.fetch_add(1, Ordering::Relaxed);
            std::time::Instant::now()
        });
    assert_eq!(
        clock_calls.load(Ordering::Relaxed),
        0,
        "nested unmap with remaining live mapping must not sample clock"
    );
    res.state
        .inner
        .unmap_with_clock(0, Some(D3D12_RANGE { begin: 0, end: 0 }), true, || {
            clock_calls.fetch_add(1, Ordering::Relaxed);
            std::time::Instant::now()
        });
    assert_eq!(clock_calls.load(Ordering::Relaxed), 2);

    // Pure clean {0, 0} unmap does zero host work and needs no clock sample even when enabled.
    clock_calls.store(0, Ordering::Relaxed);
    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
    res.state
        .inner
        .unmap_with_clock(0, Some(D3D12_RANGE { begin: 0, end: 0 }), true, || {
            clock_calls.fetch_add(1, Ordering::Relaxed);
            std::time::Instant::now()
        });
    assert_eq!(clock_calls.load(Ordering::Relaxed), 0);

    // 3. Readback buffer unmap never samples the clock even when timing is enabled.
    let rb_id = host
        .create_buffer(
            &BufferDesc::new(
                256,
                BufferUsage {
                    copy_dest: true,
                    ..BufferUsage::default()
                },
            )
            .in_memory(MemoryClass::Readback),
        )
        .unwrap();
    let rb_res = new_resource(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        ResourceHandle::Buffer(rb_id),
        D3D12_RESOURCE_DESC::buffer(256, 0),
        D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_READBACK),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Readback,
        0,
        &tracker,
    );
    assert_eq!(rb_res.state.inner.map(0, &mut ptr), S_OK);
    rb_res.state.inner.unmap_with_clock(0, None, true, || {
        clock_calls.fetch_add(1, Ordering::Relaxed);
        std::time::Instant::now()
    });
    assert_eq!(clock_calls.load(Ordering::Relaxed), 0);

    // 4. GuestVaSync unmap: 0 clock calls when disabled, 2 when enabled (both clean and dirty).
    let gvs_size = 8192usize;
    let mut gvs_mem = vec![0x44u8; gvs_size];
    let gvs_readable = Arc::new(AtomicBool::new(true));
    let gvs_query = make_guest_va_sync_query(gvs_mem.as_ptr() as usize, gvs_size, gvs_readable);
    let gvs_sync = GuestVaSync::with_initial(
        gvs_mem.as_ptr() as usize,
        gvs_size,
        gvs_query,
        gvs_mem.clone(),
    );
    let (gvs_res, gvs_id) = make_guest_va_sync_buffer(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        &tracker,
        gvs_mem.as_ptr() as u64,
        gvs_size,
        gvs_sync,
    );
    assert_eq!(gvs_res.state.inner.map(0, &mut ptr), S_OK);
    gvs_mem[4096] = 0x55;
    gvs_res.state.inner.unmap_with_clock(0, None, false, || {
        clock_calls.fetch_add(1, Ordering::Relaxed);
        std::time::Instant::now()
    });
    assert_eq!(clock_calls.load(Ordering::Relaxed), 0);
    assert_eq!(read_host_bytes(&host, gvs_id, 4096, 1), vec![0x55]);

    assert_eq!(gvs_res.state.inner.map(0, &mut ptr), S_OK);
    gvs_res.state.inner.unmap_with_clock(0, None, true, || {
        clock_calls.fetch_add(1, Ordering::Relaxed);
        std::time::Instant::now()
    });
    assert_eq!(clock_calls.load(Ordering::Relaxed), 2);

    clock_calls.store(0, Ordering::Relaxed);
    assert_eq!(gvs_res.state.inner.map(0, &mut ptr), S_OK);
    gvs_mem[0] = 0x66;
    gvs_res.state.inner.unmap_with_clock(0, None, true, || {
        clock_calls.fetch_add(1, Ordering::Relaxed);
        std::time::Instant::now()
    });
    assert_eq!(clock_calls.load(Ordering::Relaxed), 2);
    assert_eq!(read_host_bytes(&host, gvs_id, 0, 1), vec![0x66]);
    drop(gvs_res);
}

/// Faithful pre-optimization buffer flush shape kept for side-by-side benchmarking:
/// whole-slice compare + 4 KiB rescan from 0 + 3rd-pass staging copy, per-span host map/unmap,
/// unconditional small shadow copy, and per-buffer `Instant::now()` + `elapsed()`.
fn legacy_flush_buffer_before_shape(res: &ResourceInner) -> GpuResult<UploadFlushOutcome> {
    let buf_started = std::time::Instant::now();
    let buf_id = match res.handle {
        ResourceHandle::Buffer(buf_id) => buf_id,
        ResourceHandle::Texture { .. } => return Ok(UploadFlushOutcome::default()),
    };
    if res.memory_class != MemoryClass::Upload || res.is_imported() {
        return Ok(UploadFlushOutcome::default());
    }
    let outcome = if let Some(sync) = res.guest_va_sync.as_ref() {
        if sync.size == 0
            || !is_committed_readable_guest_range(&sync.query, sync.addr as u64, sync.size as u64)
        {
            Ok(UploadFlushOutcome::default())
        } else {
            let mut guard = sync.last_flushed.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(prev) = guard.as_mut()
                && prev.len() == sync.size
            {
                let (spans, staging) = {
                    // SAFETY: Benchmark-owned `Vec<u8>` remains live and readable for `sync.size`.
                    let src =
                        unsafe { std::slice::from_raw_parts(sync.addr as *const u8, sync.size) };
                    if src == prev.as_slice() {
                        (Vec::new(), Vec::new())
                    } else {
                        const CHUNK: usize = 4096;
                        let mut spans: Vec<Range<usize>> = Vec::new();
                        let mut offset = 0usize;
                        let mut dirty_bytes = 0usize;
                        while offset < sync.size {
                            let end = offset.saturating_add(CHUNK).min(sync.size);
                            if src[offset..end] != prev[offset..end] {
                                dirty_bytes = dirty_bytes.saturating_add(end - offset);
                                if let Some(last) = spans.last_mut()
                                    && last.end == offset
                                {
                                    last.end = end;
                                } else {
                                    spans.push(offset..end);
                                }
                            }
                            offset = end;
                        }
                        let mut staging = Vec::with_capacity(dirty_bytes);
                        for span in &spans {
                            staging.extend_from_slice(&src[span.clone()]);
                        }
                        (spans, staging)
                    }
                };
                if spans.is_empty() {
                    Ok(UploadFlushOutcome::skipped_clean())
                } else {
                    let mut total_written = 0u64;
                    let mut staging_off = 0usize;
                    let mut err = None;
                    for span in spans {
                        let span_len = span.end - span.start;
                        let chunk = &staging[staging_off..staging_off + span_len];
                        match res.flush_slice(buf_id, span.start, chunk) {
                            Ok(bytes) => {
                                prev[span].copy_from_slice(chunk);
                                total_written = total_written.saturating_add(bytes);
                            }
                            Err(e) => {
                                err = Some(e);
                                break;
                            }
                        }
                        staging_off += span_len;
                    }
                    match err {
                        Some(e) => Err(e),
                        None => Ok(UploadFlushOutcome {
                            buffers: 1,
                            shadow_bytes: 0,
                            guest_va_sync_bytes: total_written,
                            skipped_clean: 0,
                        }),
                    }
                }
            } else {
                // SAFETY: Benchmark-owned `Vec<u8>` remains live and readable for `sync.size`.
                let staging =
                    unsafe { std::slice::from_raw_parts(sync.addr as *const u8, sync.size) }
                        .to_vec();
                res.flush_slice(buf_id, 0, &staging).map(|bytes| {
                    guard.replace(staging);
                    UploadFlushOutcome {
                        buffers: 1,
                        shadow_bytes: 0,
                        guest_va_sync_bytes: bytes,
                        skipped_clean: 0,
                    }
                })
            }
        }
    } else {
        let guard = res.shadow.lock().unwrap_or_else(|p| p.into_inner());
        match guard.as_ref() {
            Some(shadow) if shadow.map_count > 0 && shadow.backing.len() != 0 => {
                let size = shadow.backing.len();
                res.flush_span(buf_id, shadow.backing.as_slice(), 0..size)
                    .map(|bytes| UploadFlushOutcome {
                        buffers: 1,
                        shadow_bytes: bytes,
                        guest_va_sync_bytes: 0,
                        skipped_clean: 0,
                    })
            }
            _ => Ok(UploadFlushOutcome::default()),
        }
    };
    let _buf_us = std::hint::black_box(buf_started.elapsed().as_micros());
    outcome
}

#[test]
#[ignore = "manual benchmark: run with cargo test --release -p nyxia-d3d12 bench_buffer_flush_before_vs_after -- --ignored --nocapture"]
fn bench_buffer_flush_before_vs_after() {
    const SMALL_COUNT: usize = 400;
    const GVS_COUNT: usize = 200;
    const FLUSHES: usize = 320;
    const SMALL_SIZES: [usize; 7] = [256, 512, 1024, 2048, 4096, 8192, 12_288];
    const GVS_SIZES: [usize; 8] = [
        64 * 1024,
        64 * 1024,
        128 * 1024,
        256 * 1024,
        512 * 1024,
        1024 * 1024,
        2 * 1024 * 1024,
        4 * 1024 * 1024,
    ];

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let tracker = UploadTracker::default();

    let mut small_res = Vec::with_capacity(SMALL_COUNT);
    let mut small_ptrs = Vec::with_capacity(SMALL_COUNT);
    let mut small_sizes = Vec::with_capacity(SMALL_COUNT);
    for i in 0..SMALL_COUNT {
        let size = SMALL_SIZES[i % SMALL_SIZES.len()];
        let (res, _id) = make_upload_buffer(Arc::clone(&host), &tracker, size as u64);
        let mut ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
        unsafe {
            std::slice::from_raw_parts_mut(ptr.cast::<u8>(), size)
                .fill((i as u8).wrapping_mul(17).wrapping_add(1));
        }
        small_res.push(res);
        small_ptrs.push(ptr.cast::<u8>());
        small_sizes.push(size);
    }

    let mut gvs_mems: Vec<Vec<u8>> = Vec::with_capacity(GVS_COUNT);
    let mut gvs_res = Vec::with_capacity(GVS_COUNT);
    let readable = Arc::new(AtomicBool::new(true));
    for i in 0..GVS_COUNT {
        let size = GVS_SIZES[i % GVS_SIZES.len()];
        let mem = vec![(i as u8).wrapping_mul(29).wrapping_add(3); size];
        gvs_mems.push(mem);
    }
    for mem in &gvs_mems {
        let query =
            make_guest_va_sync_query(mem.as_ptr() as usize, mem.len(), Arc::clone(&readable));
        let sync = GuestVaSync::with_initial(mem.as_ptr() as usize, mem.len(), query, mem.clone());
        let (res, _id) = make_guest_va_sync_buffer(
            Arc::clone(&host),
            &tracker,
            mem.as_ptr() as u64,
            mem.len(),
            sync,
        );
        gvs_res.push(res);
    }

    // Seed small shadow kept copies and host contents before timing.
    for res in &small_res {
        let _ = res.state.inner.flush_upload_detailed().unwrap();
    }
    for res in &gvs_res {
        let _ = res.state.inner.flush_upload_detailed().unwrap();
    }

    println!(
        "scenario,shape,flushes,small_bufs,gvs_bufs,total_ms,ms_per_flush,written_bytes,skipped_clean"
    );
    for &(scenario, mutate_one_block) in &[("clean", false), ("one_changed_block", true)] {
        let mut before_ms = 0.0f64;
        let mut after_ms = 0.0f64;
        for &(shape, use_after) in &[("before", false), ("after", true)] {
            // Ensure baselines match current contents before each timed window.
            for res in &small_res {
                let _ = res.state.inner.flush_upload_detailed().unwrap();
            }
            for res in &gvs_res {
                let _ = res.state.inner.flush_upload_detailed().unwrap();
            }

            let started = std::time::Instant::now();
            let mut total_bytes = 0u64;
            let mut total_skipped = 0u64;
            for flush in 0..FLUSHES {
                if mutate_one_block {
                    let small_idx = flush % SMALL_COUNT;
                    let off = (flush * 19) % small_sizes[small_idx];
                    unsafe {
                        let p = small_ptrs[small_idx].add(off);
                        *p = (*p).wrapping_add(1);
                    }
                    for (i, mem) in gvs_mems.iter_mut().enumerate() {
                        let blocks = mem.len() / 4096;
                        let block = (flush * 13 + i * 7) % blocks;
                        let byte_off = block * 4096 + ((flush + i) % 4096);
                        mem[byte_off] = mem[byte_off].wrapping_add(1);
                    }
                }
                for res in &small_res {
                    let out = if use_after {
                        res.state.inner.flush_upload_detailed().unwrap()
                    } else {
                        legacy_flush_buffer_before_shape(&res.state.inner).unwrap()
                    };
                    total_bytes = total_bytes
                        .saturating_add(out.shadow_bytes)
                        .saturating_add(out.guest_va_sync_bytes);
                    total_skipped = total_skipped.saturating_add(out.skipped_clean);
                }
                for res in &gvs_res {
                    let out = if use_after {
                        res.state.inner.flush_upload_detailed().unwrap()
                    } else {
                        legacy_flush_buffer_before_shape(&res.state.inner).unwrap()
                    };
                    total_bytes = total_bytes
                        .saturating_add(out.shadow_bytes)
                        .saturating_add(out.guest_va_sync_bytes);
                    total_skipped = total_skipped.saturating_add(out.skipped_clean);
                }
            }
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            let ms_per_flush = elapsed_ms / (FLUSHES as f64);
            println!(
                "{scenario},{shape},{FLUSHES},{SMALL_COUNT},{GVS_COUNT},{elapsed_ms:.2},{ms_per_flush:.3},{total_bytes},{total_skipped}"
            );
            if use_after {
                after_ms = elapsed_ms;
            } else {
                before_ms = elapsed_ms;
            }
            std::hint::black_box((total_bytes, total_skipped));
        }
        println!(
            "{scenario},speedup,{:.2}x (before={before_ms:.2}ms after={after_ms:.2}ms)",
            before_ms / after_ms.max(1e-9)
        );
    }

    // Keep guest buffers live until all GuestVaSync resources are dropped.
    drop(gvs_res);
    drop(small_res);
    assert_eq!(gvs_mems.len(), GVS_COUNT);
}

#[test]
fn diff_blocks_single_pass_boundary_offsets_and_prev_update_from_staged_bytes() {
    // All-clean multi-block input with partial tail returns empty spans/staging with zero cap.
    let size = UPLOAD_DIFF_CHUNK_BYTES * 2 + 137;
    let mut prev: Vec<u8> = (0..size)
        .map(|i| (i.wrapping_mul(31) ^ 0x5A) as u8)
        .collect();
    let (clean_spans, clean_staging) = unsafe { diff_blocks_single_pass(prev.as_ptr(), &prev) };
    assert!(clean_spans.is_empty());
    assert!(clean_staging.is_empty());
    assert_eq!(clean_spans.capacity(), 0);
    assert_eq!(clean_staging.capacity(), 0);

    // Single-byte mutations at exact block boundaries and partial tail byte.
    for (mut_off, expected_span) in [
        (0usize, 0..4096),
        (4095usize, 0..4096),
        (4096usize, 4096..8192),
        (size - 1, 8192..size),
    ] {
        let mut cur = prev.clone();
        cur[mut_off] ^= 0xFF;
        let (spans, staging) = unsafe { diff_blocks_single_pass(cur.as_ptr(), &prev) };
        assert_eq!(spans, vec![expected_span.clone()], "offset={mut_off}");
        assert_eq!(
            staging.as_slice(),
            &cur[expected_span.clone()],
            "offset={mut_off}"
        );
        // Updating prev strictly from staged bytes makes a subsequent compare clean.
        let mut updated = prev.clone();
        apply_packed_spans(&mut updated, &spans, &staging);
        assert_eq!(updated, cur, "offset={mut_off}");
        let (recheck_spans, recheck_staging) =
            unsafe { diff_blocks_single_pass(cur.as_ptr(), &updated) };
        assert!(recheck_spans.is_empty(), "offset={mut_off}");
        assert!(recheck_staging.is_empty(), "offset={mut_off}");
    }
    prev[0] ^= 0x01;
    let (spans, staging) = unsafe { diff_blocks_single_pass(prev.as_ptr(), &prev) };
    assert!(spans.is_empty() && staging.is_empty());
}

#[test]
fn hot_buffers_parallel_prepare_matches_sequential_parity() {
    const BUF_COUNT: usize = 6;
    const BUF_SIZE: usize = 64 * 1024;
    assert!(BUF_COUNT >= super::upload::PARALLEL_BUFFER_PREPARE_MIN_COUNT);
    assert!((BUF_COUNT * BUF_SIZE) as u64 >= super::upload::PARALLEL_BUFFER_PREPARE_MIN_BYTES);

    let run_scenario = |worker_override: usize| {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host = RecordingHost::with_shared_state(Arc::clone(&state));
        let tracker = UploadTracker::default();
        tracker.set_parallel_prepare_worker_override(worker_override);

        let mut mems: Vec<Vec<u8>> = (0..BUF_COUNT)
            .map(|b| {
                (0..BUF_SIZE)
                    .map(|i| ((b * 17 + i * 3) & 0xFF) as u8)
                    .collect()
            })
            .collect();
        let mut resources = Vec::with_capacity(BUF_COUNT);
        let mut ids = Vec::with_capacity(BUF_COUNT);
        for mem in &mems {
            let readable = Arc::new(AtomicBool::new(true));
            let query = make_guest_va_sync_query(mem.as_ptr() as usize, BUF_SIZE, readable);
            let sync =
                GuestVaSync::with_initial(mem.as_ptr() as usize, BUF_SIZE, query, mem.clone());
            let (res, buf_id) = make_guest_va_sync_buffer(
                Arc::clone(&host) as Arc<dyn HostGpu>,
                &tracker,
                mem.as_ptr() as u64,
                BUF_SIZE,
                sync,
            );
            {
                let mut mapped = host.inner.map_buffer(buf_id, 0, BUF_SIZE as u64).unwrap();
                mapped.write(0, mem).unwrap();
                host.inner.unmap_buffer(mapped);
            }
            resources.push(res);
            ids.push(buf_id);
        }

        // Round 1: all clean.
        let clean_skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
        assert_eq!(clean_skipped, BUF_COUNT as u64);

        // Round 2: mix of clean + single-span dirty + multi-span dirty buffers.
        mems[1][4095] ^= 0x5A;
        mems[3][0] ^= 0xA5;
        mems[3][16 * 1024 + 7] ^= 0x33;
        mems[5][BUF_SIZE - 1] ^= 0x77;
        let mixed_skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
        assert_eq!(mixed_skipped, (BUF_COUNT - 3) as u64);

        let host_bytes: Vec<Vec<u8>> = ids
            .iter()
            .map(|&id| read_host_bytes(&host, id, 0, BUF_SIZE))
            .collect();
        let spawned = tracker.prepare_pool_worker_count();
        let total_hot_visited = tracker.total_walk_stats().hot_buffers_visited;
        drop(resources);
        (host_bytes, mixed_skipped, total_hot_visited, spawned)
    };

    let (seq_bytes, seq_skipped, seq_visited, seq_spawned) = run_scenario(1);
    let (par_bytes, par_skipped, par_visited, par_spawned) = run_scenario(4);
    assert_eq!(seq_spawned, 0, "worker_override=1 must remain sequential");
    assert!(par_spawned >= 1, "worker_override=4 must spawn workers");
    assert_eq!(par_skipped, seq_skipped);
    assert_eq!(par_visited, seq_visited);
    assert_eq!(par_bytes, seq_bytes);
}

#[test]
fn clean_texture_prepare_is_not_folded_into_upload_scan_ms() {
    use super::xbox_texture::compute_xbox_texture_layout;
    use crate::types::{
        D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        D3D12_TEXTURE_LAYOUT_XBOX_LINEAR, DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);
    let rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 256,
        height: 256,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_XBOX_LINEAR,
        flags: 0,
    };
    let layout = compute_xbox_texture_layout(&rd).expect("linear layout");
    let guest = vec![0x42u8; layout.total_size];
    let tex_id = host
        .create_texture(
            &TextureDesc::texture_2d(
                256,
                256,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            )
            .starting_in(GpuResourceState::ShaderResource),
        )
        .unwrap();
    let query = make_guest_va_sync_query(
        guest.as_ptr() as usize,
        guest.len(),
        Arc::new(AtomicBool::new(true)),
    );
    let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
        guest.as_ptr() as usize,
        layout,
        query,
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        GpuResourceState::ShaderResource,
        Arc::clone(tracker.staging_reaper()),
    ));
    let _ = backing.upload_initial_or_mark_pending(&host, false, true);
    let res = new_resource_with_xbox_texture_backing(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        guest.as_ptr() as u64,
        &tracker,
        backing,
        Box::new(|| {}),
    );
    let mut ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(res.state.inner.map(0, &mut ptr), S_OK);
    // First flush seeds baseline; second flush runs texture prepare with zero dirty outputs.
    tracker.flush_all_mapped().unwrap();
    let skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
    assert_eq!(skipped, 1);
    let (clean_scan_us, _texture_prepare_us, _stage_us, _buf_sync_us) = tracker.last_subphase_us();
    assert_eq!(
        clean_scan_us, 0,
        "clean texture-prepare wall time must not be folded into clean_scan_us / upload_scan_ms"
    );
    drop(res);
}

#[test]
fn guest_va_sync_batch_pin_drops_before_host_upload_and_handles_mixed_validity() {
    use crate::exports::{GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation};
    use std::sync::atomic::AtomicUsize;

    struct BatchPinGuard {
        state: Arc<Mutex<RecordingState>>,
        active: Arc<AtomicUsize>,
    }
    impl GuestMemoryPin for BatchPinGuard {}
    impl Drop for BatchPinGuard {
        fn drop(&mut self) {
            self.active.fetch_sub(1, Ordering::AcqRel);
            self.state.lock().unwrap().events.push("batch_pin_drop");
        }
    }

    struct BatchPinner {
        valid_flags: Arc<Mutex<Vec<bool>>>,
        state: Arc<Mutex<RecordingState>>,
        batch_calls: Arc<AtomicUsize>,
        single_calls: Arc<AtomicUsize>,
        active: Arc<AtomicUsize>,
    }
    impl GuestMemoryPinner for BatchPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.single_calls.fetch_add(1, Ordering::AcqRel);
            None
        }

        fn pin_readable_batch(
            &self,
            ranges: &[(usize, usize)],
        ) -> Option<(Box<dyn GuestMemoryPin>, Vec<bool>)> {
            self.batch_calls.fetch_add(1, Ordering::AcqRel);
            self.active.fetch_add(1, Ordering::AcqRel);
            self.state.lock().unwrap().events.push("batch_pin_acquire");
            let flags = self.valid_flags.lock().unwrap();
            let valid = (0..ranges.len())
                .map(|i| flags.get(i).copied().unwrap_or(true))
                .collect();
            Some((
                Box::new(BatchPinGuard {
                    state: Arc::clone(&self.state),
                    active: Arc::clone(&self.active),
                }),
                valid,
            ))
        }
    }

    // 4 buffers of 64 KiB each = 256 KiB total, crossing the parallel prepare threshold when
    // `parallel_prepare_worker_override` > 1 and staying sequential when override == 1.
    let size = 64 * 1024usize;
    let mut mems: Vec<Vec<u8>> = (0..4).map(|i| vec![0x10u8 + i as u8; size]).collect();
    let query_calls = Arc::new(AtomicUsize::new(0));
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let valid_flags = Arc::new(Mutex::new(vec![true, true, false, true]));
    let batch_calls = Arc::new(AtomicUsize::new(0));
    let single_calls = Arc::new(AtomicUsize::new(0));
    let active = Arc::new(AtomicUsize::new(0));
    let pinner: Arc<dyn GuestMemoryPinner> = Arc::new(BatchPinner {
        valid_flags: Arc::clone(&valid_flags),
        state: Arc::clone(&state),
        batch_calls: Arc::clone(&batch_calls),
        single_calls: Arc::clone(&single_calls),
        active: Arc::clone(&active),
    });
    let host = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::default();

    let mut resources = Vec::new();
    let mut buf_ids = Vec::new();
    for (i, mem) in mems.iter().enumerate() {
        let base = mem.as_ptr() as usize;
        let qc = Arc::clone(&query_calls);
        let query: VirtualAllocationQueryCallback = Arc::new(move |addr| {
            qc.fetch_add(1, Ordering::AcqRel);
            (addr >= base && addr < base + size).then_some(GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: size,
                region_base: base,
                region_size: size,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        });
        // Buffer 2 is flagged invalid by `pin_readable_batch`; point it at a readable buffer to
        // verify it is still skipped without invoking `query` or writing host bytes.
        let sync = if i == 1 {
            GuestVaSync::with_initial_and_transient_pinner(
                base,
                size,
                query,
                mem.clone(),
                Some(Arc::clone(&pinner)),
            )
        } else {
            GuestVaSync::with_transient_pinner(base, size, query, Some(Arc::clone(&pinner)))
        };
        let (res, buf_id) = make_guest_va_sync_buffer(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            &tracker,
            base as u64,
            size,
            sync,
        );
        resources.push(res);
        buf_ids.push(buf_id);
    }

    // 1. Sequential hot path (`workers == 1`): single batch pin dropped BEFORE first `host_map`.
    tracker.set_parallel_prepare_worker_override(1);
    query_calls.store(0, Ordering::Release);
    state.lock().unwrap().events.clear();
    let skipped = tracker.flush_all_mapped_skipped_clean().unwrap();
    assert_eq!(skipped, 1, "buffer 1 starts clean");
    assert_eq!(batch_calls.load(Ordering::Acquire), 1);
    assert_eq!(single_calls.load(Ordering::Acquire), 0);
    assert_eq!(query_calls.load(Ordering::Acquire), 0);
    assert_eq!(active.load(Ordering::Acquire), 0);
    {
        let events = &state.lock().unwrap().events;
        assert_eq!(events[0], "batch_pin_acquire");
        assert_eq!(events[1], "batch_pin_drop");
        assert!(events[2..].iter().all(|e| *e == "host_map"));
        assert_eq!(events.len(), 4, "only buffers 0 and 3 should upload");
    }
    assert_eq!(read_host_bytes(&host, buf_ids[0], 0, 16), vec![0x10u8; 16]);
    assert_eq!(read_host_bytes(&host, buf_ids[2], 0, 16), vec![0x00u8; 16]);
    assert_eq!(read_host_bytes(&host, buf_ids[3], 0, 16), vec![0x13u8; 16]);

    // 2. Parallel hot path (`workers == 4`): single batch pin dropped BEFORE first `host_map`.
    tracker.set_parallel_prepare_worker_override(4);
    mems[0][0..64].fill(0xAA);
    mems[3][4096..4160].fill(0xBB);
    query_calls.store(0, Ordering::Release);
    batch_calls.store(0, Ordering::Release);
    state.lock().unwrap().events.clear();
    let skipped2 = tracker.flush_all_mapped_skipped_clean().unwrap();
    assert_eq!(skipped2, 1, "buffer 1 remains clean");
    assert_eq!(batch_calls.load(Ordering::Acquire), 1);
    assert_eq!(single_calls.load(Ordering::Acquire), 0);
    assert_eq!(query_calls.load(Ordering::Acquire), 0);
    assert_eq!(active.load(Ordering::Acquire), 0);
    {
        let events = &state.lock().unwrap().events;
        assert_eq!(events[0], "batch_pin_acquire");
        assert_eq!(events[1], "batch_pin_drop");
        assert!(events[2..].iter().all(|e| *e == "host_map"));
        assert_eq!(events.len(), 4, "only dirty buffers 0 and 3 should upload");
    }
    assert_eq!(read_host_bytes(&host, buf_ids[0], 0, 16), vec![0xAAu8; 16]);
    assert_eq!(read_host_bytes(&host, buf_ids[2], 0, 16), vec![0x00u8; 16]);
    assert_eq!(
        read_host_bytes(&host, buf_ids[3], 4096, 16),
        vec![0xBBu8; 16]
    );

    // 3. Cold buffer path: demote buffer 1 to cold and verify batch pin drops before host upload.
    *valid_flags.lock().unwrap() = vec![true];
    for _ in 0..GUEST_VA_SYNC_COLD_STREAK_THRESHOLD {
        tracker.flush_all_mapped().unwrap();
    }
    mems[1][0..32].fill(0xCC);
    // Keep all buffers valid for cold check.
    *valid_flags.lock().unwrap() = vec![true; 4];
    query_calls.store(0, Ordering::Release);
    batch_calls.store(0, Ordering::Release);
    state.lock().unwrap().events.clear();
    tracker.flush_all_mapped().unwrap();
    assert!(batch_calls.load(Ordering::Acquire) >= 1);
    assert_eq!(single_calls.load(Ordering::Acquire), 0);
    assert_eq!(query_calls.load(Ordering::Acquire), 0);
    assert_eq!(active.load(Ordering::Acquire), 0);
    {
        let events = &state.lock().unwrap().events;
        let first_map = events.iter().position(|e| *e == "host_map").unwrap();
        let last_drop = events.iter().rposition(|e| *e == "batch_pin_drop").unwrap();
        let last_acquire = events
            .iter()
            .rposition(|e| *e == "batch_pin_acquire")
            .unwrap();
        assert!(last_acquire < last_drop && last_drop < first_map);
    }
    assert_eq!(read_host_bytes(&host, buf_ids[1], 0, 32), vec![0xCCu8; 32]);

    drop(resources);
}

#[test]
fn block_differs_raw_scalar_and_avx2_match_across_lengths_and_alignments() {
    use super::super::{block_differs_raw, block_differs_raw_scalar};

    let lengths = [
        0usize, 1, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 127, 128, 129, 255, 256, 257, 4096,
    ];
    let offsets = [0usize, 1, 3, 7, 15, 31];
    let buf_cap = 4096 + 64;

    let mut src_buf = vec![0u8; buf_cap];
    let mut prev_buf = vec![0u8; buf_cap];
    for i in 0..buf_cap {
        let v = ((i * 37 + 11) & 0xFF) as u8;
        src_buf[i] = v;
        prev_buf[i] = v;
    }

    let check = |src_ptr: *const u8, prev: &[u8], expected: bool, ctx: &str| {
        let got_dispatch = unsafe { block_differs_raw(src_ptr, prev) };
        let got_scalar = unsafe { block_differs_raw_scalar(src_ptr, prev) };
        assert_eq!(got_dispatch, expected, "dispatch mismatch: {ctx}");
        assert_eq!(got_scalar, expected, "scalar mismatch: {ctx}");
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2") {
            let got_avx2 = unsafe { super::super::block_differs_raw_avx2(src_ptr, prev) };
            assert_eq!(got_avx2, expected, "avx2 mismatch: {ctx}");
        }
    };

    for &len in &lengths {
        for &src_off in &offsets {
            for &prev_off in &offsets {
                let src_ptr = unsafe { src_buf.as_ptr().add(src_off) };
                let prev = &prev_buf[prev_off..prev_off + len];
                // Make equal for baseline check.
                for j in 0..len {
                    src_buf[src_off + j] = prev[j];
                }
                check(
                    src_ptr,
                    prev,
                    false,
                    &format!("equal len={len} src_off={src_off} prev_off={prev_off}"),
                );
                if len == 0 {
                    continue;
                }
                // Flip bytes at start, middle, end, and 32/128-byte boundaries.
                let mut flip_positions = vec![0, len / 2, len - 1];
                for boundary in [31, 32, 64, 96, 127, 128, 129, 255, 256] {
                    if boundary < len {
                        flip_positions.push(boundary);
                    }
                }
                flip_positions.sort_unstable();
                flip_positions.dedup();
                for pos in flip_positions {
                    src_buf[src_off + pos] ^= 0x80;
                    check(
                        src_ptr,
                        prev,
                        true,
                        &format!("flip pos={pos} len={len} src_off={src_off} prev_off={prev_off}"),
                    );
                    src_buf[src_off + pos] ^= 0x80;
                }
            }
        }
    }
}
