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

    // 2. Sparse + contiguous dirty pages [1, 2, 3, 7, 8] -> 2 coalesced spans [1..4], [7..9]
    // and strict reset-before-read ordering!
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
        assert_eq!(st.events, vec!["poll_reset", "host_map", "host_map"]);
        assert_eq!(
            st.map_calls,
            vec![(buf_id, 4096, 12288), (buf_id, 7 * 4096, 8192)]
        );
    }
    assert_eq!(
        read_host_bytes(&host, buf_id, 4096, 12288),
        vec![0x11; 12288]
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
        vec![(buf_id, 16, 48), (buf_id, 5 * 4096, 4096)]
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
    assert_eq!(tracker.uploads.lock().unwrap().len(), 2);

    state.lock().unwrap().fail_buffers.clear();
    state.lock().unwrap().map_calls.clear();
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.uploads.lock().unwrap().len(), 2);
    assert_eq!(
        state.lock().unwrap().map_calls,
        vec![(id1, 0, 512), (id2, 0, 512)]
    );

    // Dropping res1 prunes only res1 on the next flush.
    drop(res1);
    state.lock().unwrap().map_calls.clear();
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.uploads.lock().unwrap().len(), 1);
    assert_eq!(state.lock().unwrap().map_calls, vec![(id2, 0, 512)]);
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
        vec![(buf_id, 4096, 4096), (buf_id, 10 * 4096, 4096)]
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

    // Mutate small buffer: flushes immediately on the very next submit.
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

    // Mutate the last large cold buffer: caught on its RR turn, resetting streak to 0.
    large_mems[large_count - 1][0] = 0xAB;
    let mut saw_last = false;
    let max_turns = large_count.div_ceil(MAX_COLD_GUEST_VA_SYNC_SCANS_PER_SUBMIT) + 1;
    for _ in 0..max_turns {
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
