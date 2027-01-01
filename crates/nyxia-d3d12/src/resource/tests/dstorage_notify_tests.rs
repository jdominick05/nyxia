//! Unit tests for DirectStorage guest-write notifications into `UploadTracker`.

use std::sync::{Arc, Mutex};

use gantry_host_api::mock::MockHost;
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, TextureDesc, TextureUsage,
};
use gantry_host_api::{HostGpu, TextureId};

use super::super::va_index::coalesce_write_ranges;
use super::{RecordingHost, RecordingState};
use crate::exports::{GuestVirtualAllocation, VirtualAllocationQueryCallback};
use crate::resource::{
    GUEST_VA_SYNC_COLD_MIN_BYTES, GUEST_VA_SYNC_COLD_STREAK_THRESHOLD, GuestVaSync,
    LINEAR_COLD_STREAK_THRESHOLD, ResourceHandle, UploadTracker, XboxTextureGuestBacking,
    compute_xbox_texture_layout, new_resource_with_guest_va_sync,
};
use crate::types::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};

fn tiled_desc(width: u32, height: u32) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: u64::from(width),
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_XBOX_SW_4KB_S,
        flags: D3D12_RESOURCE_FLAG_NONE,
    }
}

fn committed_query(base: usize, size: usize) -> VirtualAllocationQueryCallback {
    Arc::new(move |addr| {
        (addr >= base && addr < base.saturating_add(size)).then_some(GuestVirtualAllocation {
            allocation_base: base,
            allocation_size: size,
            region_base: base,
            region_size: size,
            committed: true,
            protection: 0x04, // PAGE_READWRITE
            is_physical: false,
        })
    })
}

fn make_inline_tiled(
    host: &Arc<dyn HostGpu>,
    tracker: &UploadTracker,
    guest_base: usize,
    width: u32,
    height: u32,
    query: VirtualAllocationQueryCallback,
) -> (Arc<XboxTextureGuestBacking>, TextureId, usize) {
    let rd = tiled_desc(width, height);
    let layout = compute_xbox_texture_layout(&rd).expect("valid tiled layout");
    let total_size = layout.total_size;
    let tex_id = host
        .create_texture(
            &TextureDesc::texture_2d(
                width,
                height,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            )
            .with_mips(layout.mip_levels)
            .starting_in(ResourceState::ShaderResource),
        )
        .unwrap();
    let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
        guest_base,
        layout,
        query,
        rd.format,
        Format::R8G8B8A8Unorm,
        tex_id,
        ResourceState::ShaderResource,
        Arc::clone(tracker.staging_reaper()),
    ));
    (backing, tex_id, total_size)
}

fn copy_count_for(state: &Arc<Mutex<RecordingState>>, tex_id: TextureId) -> usize {
    state
        .lock()
        .unwrap()
        .captured_copies
        .iter()
        .filter(|(copy, _)| copy.texture.texture == tex_id)
        .count()
}

#[test]
fn coalesce_write_ranges_merges_overlapping_and_adjacent_and_drops_invalid() {
    let mut ranges = vec![
        (0u64, 16usize),
        (0x1000, 0),
        (u64::MAX - 4, 16),
        (0x2000, 0x100),
        (0x2100, 0x100),
        (0x2080, 0x200),
        (0x4000, 0x80),
    ];
    coalesce_write_ranges(&mut ranges);
    assert_eq!(ranges, vec![(0x2000, 0x280), (0x4000, 0x80)]);
}

#[test]
fn same_length_dstorage_write_into_partial_inline_texture_uploads_immediately() {
    let rec_state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = Arc::new(RecordingHost {
        inner: MockHost::new(),
        state: Arc::clone(&rec_state),
    });
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);

    let full_rd = tiled_desc(256, 256);
    let full_layout = compute_xbox_texture_layout(&full_rd).unwrap();
    let total = full_layout.total_size;
    assert!(total > 64 * 1024);

    // Only the first 64 KiB are committed, leaving the texture partially populated (`pending`).
    let partial_len = 64 * 1024;
    let mut guest = vec![0x11u8; total];
    let query = committed_query(guest.as_ptr() as usize, partial_len);
    let (backing, tex_id, _) =
        make_inline_tiled(&host, &tracker, guest.as_ptr() as usize, 256, 256, query);

    let mut unrelated = vec![0x22u8; total];
    let unrelated_query = committed_query(unrelated.as_ptr() as usize, partial_len);
    let (unrelated_backing, unrelated_tex, _) = make_inline_tiled(
        &host,
        &tracker,
        unrelated.as_ptr() as usize,
        256,
        256,
        unrelated_query,
    );

    tracker.queue_first_upload(&host, &backing, true, false);
    tracker.queue_first_upload(&host, &unrelated_backing, true, false);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(copy_count_for(&rec_state, tex_id), 1);
    assert_eq!(copy_count_for(&rec_state, unrelated_tex), 1);
    assert!(backing.has_pending_unpopulated());

    // Push both textures into `PendingCold` and take them out of `upload_watch`'s turn queue
    // (simulating a saturated `64 MiB/s` / `4 MiB/frame` watch queue behind thousands of textures).
    for _ in 0..LINEAR_COLD_STREAK_THRESHOLD + 2 {
        backing.record_clean_scan();
        unrelated_backing.record_clean_scan();
    }
    backing.notify_tracker_reclassify();
    unrelated_backing.notify_tracker_reclassify();
    backing.leave_watch();
    unrelated_backing.leave_watch();
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.bucket_counts().pending_cold, 2);

    // Overwrite already-committed pages with SAME readable length (`partial_len` unchanged!).
    guest[..partial_len].fill(0x5A);
    unrelated[..partial_len].fill(0x5A);

    // Without notification, `waits_for_bytes` sees `range.len() == len` and skips the upload.
    tracker.flush_all_mapped().unwrap();
    assert_eq!(copy_count_for(&rec_state, tex_id), 1);
    assert_eq!(copy_count_for(&rec_state, unrelated_tex), 1);

    // Notify DirectStorage completion for ONLY `backing`'s VA range.
    tracker.notify_guest_write(guest.as_ptr() as u64, partial_len);
    tracker.flush_all_mapped().unwrap();

    // `backing` re-uploads IMMEDIATELY on the very next submit; `unrelated` stays untouched.
    assert_eq!(copy_count_for(&rec_state, tex_id), 2);
    assert_eq!(copy_count_for(&rec_state, unrelated_tex), 1);
    assert_eq!(backing.clean_submit_streak(), 0);
}

#[test]
fn dstorage_notify_refreshes_fully_uploaded_inline_texture_bypassing_watch_queue() {
    let rec_state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = Arc::new(RecordingHost {
        inner: MockHost::new(),
        state: Arc::clone(&rec_state),
    });
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);

    let full_rd = tiled_desc(64, 64);
    let full_layout = compute_xbox_texture_layout(&full_rd).unwrap();
    let total = full_layout.total_size;
    let mut guest = vec![0x33u8; total];
    let query = committed_query(guest.as_ptr() as usize, total);
    let (backing, tex_id, _) =
        make_inline_tiled(&host, &tracker, guest.as_ptr() as usize, 64, 64, query);

    tracker.queue_first_upload(&host, &backing, true, false);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(copy_count_for(&rec_state, tex_id), 1);
    // Fully populated tiled inline texture is NOT in `UploadBuckets`, only in `upload_watch`.
    assert!(!backing.has_pending_unpopulated());
    assert_eq!(tracker.bucket_counts().total(), 0);

    // Leave watch queue to prove DirectStorage notification does not depend on `upload_watch` turns.
    tracker.expire_turns();
    assert_eq!(tracker.turn_queues(), (0, 1));
    backing.leave_watch();
    assert_eq!(tracker.turn_queues(), (0, 0));

    // Overwrite guest memory and verify no upload occurs without notification.
    guest.fill(0x99);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(copy_count_for(&rec_state, tex_id), 1);

    // Notify DirectStorage completion -> must upload immediately on the very next submission.
    tracker.notify_guest_write(guest.as_ptr() as u64, total);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(copy_count_for(&rec_state, tex_id), 2);
}

#[test]
fn dstorage_notify_flags_unreferred_texture_for_immediate_reference_refresh() {
    let rec_state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = Arc::new(RecordingHost {
        inner: MockHost::new(),
        state: Arc::clone(&rec_state),
    });
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);

    let full_rd = tiled_desc(64, 64);
    let full_layout = compute_xbox_texture_layout(&full_rd).unwrap();
    let total = full_layout.total_size;
    let mut guest = vec![0x12u8; total];
    let query = committed_query(guest.as_ptr() as usize, total);
    let (backing, tex_id, _) =
        make_inline_tiled(&host, &tracker, guest.as_ptr() as usize, 64, 64, query);

    tracker.queue_first_upload(&host, &backing, true, false);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(copy_count_for(&rec_state, tex_id), 1);

    backing.set_referred(false);
    guest.fill(0x7E);
    tracker.notify_guest_write(guest.as_ptr() as u64, total);
    tracker.flush_all_mapped().unwrap();
    // Unreferred texture is flagged dirty but not uploaded while unreferred.
    assert_eq!(copy_count_for(&rec_state, tex_id), 1);
    assert!(backing.is_dstorage_dirty());

    // Once referred again, `upload_on_reference` refreshes immediately.
    backing.set_referred(true);
    let _ = tracker.upload_on_reference(&host, &backing);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(copy_count_for(&rec_state, tex_id), 2);
    assert!(!backing.is_dstorage_dirty());
}

#[test]
fn dstorage_notify_promotes_cold_guest_va_sync_buffer_to_hot_immediately() {
    let rec_state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = Arc::new(RecordingHost {
        inner: MockHost::new(),
        state: Arc::clone(&rec_state),
    });
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);

    let size = GUEST_VA_SYNC_COLD_MIN_BYTES;
    let mut target_guest = vec![0x10u8; size];
    let other_guest = vec![0x20u8; size];
    let target_buf_id = host
        .create_buffer(
            &BufferDesc::new(
                size as u64,
                BufferUsage {
                    copy_source: true,
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .unwrap();
    let other_buf_id = host
        .create_buffer(
            &BufferDesc::new(
                size as u64,
                BufferUsage {
                    copy_source: true,
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .unwrap();

    let buf_desc = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: size as u64,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_UNKNOWN,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let heap_props = D3D12_HEAP_PROPERTIES {
        ty: D3D12_HEAP_TYPE_UPLOAD,
        ..D3D12_HEAP_PROPERTIES::default()
    };
    let target_sync = GuestVaSync::with_initial(
        target_guest.as_ptr() as usize,
        size,
        committed_query(target_guest.as_ptr() as usize, size),
        target_guest.clone(),
    );
    let other_sync = GuestVaSync::with_initial(
        other_guest.as_ptr() as usize,
        size,
        committed_query(other_guest.as_ptr() as usize, size),
        other_guest.clone(),
    );
    let target_res = new_resource_with_guest_va_sync(
        Arc::clone(&host),
        ResourceHandle::Buffer(target_buf_id),
        buf_desc,
        heap_props,
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        target_guest.as_ptr() as u64,
        &tracker,
        target_sync,
    );
    let other_res = new_resource_with_guest_va_sync(
        Arc::clone(&host),
        ResourceHandle::Buffer(other_buf_id),
        buf_desc,
        heap_props,
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        other_guest.as_ptr() as u64,
        &tracker,
        other_sync,
    );

    // Demote both buffers into `ColdBuffers`.
    for _ in 0..GUEST_VA_SYNC_COLD_STREAK_THRESHOLD {
        tracker.flush_all_mapped().unwrap();
    }
    assert_eq!(tracker.bucket_counts().cold_buffers, 2);
    assert_eq!(tracker.bucket_counts().hot_buffers, 0);

    // Write new bytes to `target_guest` and notify overlapping sub-range.
    target_guest[1024..2048].fill(0xFE);
    let map_before = rec_state
        .lock()
        .unwrap()
        .map_calls
        .iter()
        .filter(|&&(id, _, _)| id == target_buf_id)
        .count();

    tracker.notify_guest_write(target_guest.as_ptr() as u64 + 1024, 1024);
    tracker.flush_all_mapped().unwrap();

    // Target promoted back to `HotBuffers` with reset streak and uploaded immediately;
    // non-overlapping buffer remains in `ColdBuffers`.
    let counts = tracker.bucket_counts();
    assert_eq!(counts.hot_buffers, 1);
    assert_eq!(counts.cold_buffers, 1);
    let map_after = rec_state
        .lock()
        .unwrap()
        .map_calls
        .iter()
        .filter(|&&(id, _, _)| id == target_buf_id)
        .count();
    assert!(map_after > map_before);
    assert_eq!(
        target_res
            .state
            .inner
            .guest_va_sync
            .as_ref()
            .unwrap()
            .clean_submit_streak(),
        0
    );
    assert!(
        other_res
            .state
            .inner
            .guest_va_sync
            .as_ref()
            .unwrap()
            .clean_submit_streak()
            >= GUEST_VA_SYNC_COLD_STREAK_THRESHOLD
    );
}

#[test]
fn placed_and_inline_same_backing_prioritized_once() {
    let rec_state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = Arc::new(RecordingHost {
        inner: MockHost::new(),
        state: Arc::clone(&rec_state),
    });
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);

    let rd = tiled_desc(64, 64);
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let total = layout.total_size;
    let mut guest = vec![0x11u8; total];
    let query = committed_query(guest.as_ptr() as usize, total);
    let (backing, tex_id, _) =
        make_inline_tiled(&host, &tracker, guest.as_ptr() as usize, 64, 64, query);
    let placed = crate::resource::new_resource_with_xbox_texture_backing(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES {
            ty: crate::types::D3D12_HEAP_TYPE_DEFAULT,
            ..D3D12_HEAP_PROPERTIES::default()
        },
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        guest.as_ptr() as u64,
        &tracker,
        Arc::clone(&backing),
        Box::new(|| {}),
    );
    tracker.register(&placed.state.inner);
    tracker.queue_first_upload(&host, &backing, true, false);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(tracker.va_index_len(), 1);
    let copies_before = copy_count_for(&rec_state, tex_id);

    guest.fill(0xAB);
    tracker.notify_guest_write(guest.as_ptr() as u64, total);
    tracker.flush_all_mapped().unwrap();

    assert_eq!(copy_count_for(&rec_state, tex_id), copies_before + 1);
    let stats = tracker.dstorage_notify_stats();
    assert_eq!(stats.ranges, 1);
    assert_eq!(stats.placed_hits, 1);
    assert_eq!(stats.inline_hits, 0);
    assert_eq!(stats.buffer_hits, 0);
    assert_eq!(stats.skipped_writable, 0);
}

#[test]
fn gpu_writable_inline_texture_is_not_indexed_or_overwritten() {
    let rec_state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = Arc::new(RecordingHost {
        inner: MockHost::new(),
        state: Arc::clone(&rec_state),
    });
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);

    let rd = tiled_desc(64, 64);
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let total = layout.total_size;
    let mut guest = vec![0x33u8; total];
    let query = committed_query(guest.as_ptr() as usize, total);
    let (backing, tex_id, _) =
        make_inline_tiled(&host, &tracker, guest.as_ptr() as usize, 64, 64, query);

    // `non_writable = false` marks the backing `gpu_writable()`.
    tracker.queue_first_upload(&host, &backing, false, false);
    tracker.flush_all_mapped().unwrap();
    assert!(backing.gpu_writable());
    assert_eq!(tracker.va_index_len(), 0);
    assert_eq!(copy_count_for(&rec_state, tex_id), 1);

    guest.fill(0xEE);
    tracker.notify_guest_write(guest.as_ptr() as u64, total);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(copy_count_for(&rec_state, tex_id), 1);
    assert!(!backing.is_dstorage_dirty());

    // Even direct registration must keep it out of `va_index`.
    tracker.register_inline_xbox_texture(&host, &backing);
    assert_eq!(tracker.va_index_len(), 0);
}

#[test]
fn gpu_writable_unmapped_placed_texture_not_overwritten() {
    let rec_state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = Arc::new(RecordingHost {
        inner: MockHost::new(),
        state: Arc::clone(&rec_state),
    });
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);

    let mut rd = tiled_desc(64, 64);
    rd.flags = crate::types::D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let total = layout.total_size;
    let mut guest = vec![0x44u8; total];
    let query = committed_query(guest.as_ptr() as usize, total);
    let (backing, tex_id, _) =
        make_inline_tiled(&host, &tracker, guest.as_ptr() as usize, 64, 64, query);
    let placed = crate::resource::new_resource_with_xbox_texture_backing(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        rd,
        D3D12_HEAP_PROPERTIES {
            ty: crate::types::D3D12_HEAP_TYPE_DEFAULT,
            ..D3D12_HEAP_PROPERTIES::default()
        },
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        guest.as_ptr() as u64,
        &tracker,
        Arc::clone(&backing),
        Box::new(|| {}),
    );
    tracker.register(&placed.state.inner);
    assert_eq!(tracker.va_index_len(), 0);

    guest.fill(0x99);
    tracker.notify_guest_write(guest.as_ptr() as u64, total);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(copy_count_for(&rec_state, tex_id), 0);
    assert!(!backing.is_dstorage_dirty());
}

#[test]
fn first_upload_running_defers_dstorage_notify_without_clobbering_state() {
    let rec_state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = Arc::new(RecordingHost {
        inner: MockHost::new(),
        state: Arc::clone(&rec_state),
    });
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);

    let rd = tiled_desc(64, 64);
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let total = layout.total_size;
    let mut guest = vec![0x21u8; total];
    let query = committed_query(guest.as_ptr() as usize, total);
    let (backing, tex_id, _) =
        make_inline_tiled(&host, &tracker, guest.as_ptr() as usize, 64, 64, query);

    tracker.queue_first_upload(&host, &backing, true, false);
    tracker.flush_all_mapped().unwrap();
    assert_eq!(copy_count_for(&rec_state, tex_id), 1);

    // Simulate an in-flight first/late upload actively running when DS completes.
    backing.set_first_upload_running_for_test();
    guest.fill(0x7F);
    tracker.notify_guest_write(guest.as_ptr() as u64, total);
    tracker.flush_all_mapped().unwrap();

    // State must remain RUNNING (not clobbered to QUEUED or NONE), and no extra copy fired yet.
    assert!(backing.first_upload_running());
    assert!(!backing.first_upload_queued());
    assert!(backing.is_dstorage_dirty());
    assert_eq!(copy_count_for(&rec_state, tex_id), 1);

    // Once the running upload finishes, the queued retry picks up the DS write on next submit.
    backing.first_upload_done();
    tracker.flush_all_mapped().unwrap();
    assert_eq!(copy_count_for(&rec_state, tex_id), 2);
    assert!(!backing.is_dstorage_dirty());
}

#[test]
fn unreadable_and_destroyed_clear_dstorage_dirty_on_early_return() {
    let rec_state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = Arc::new(RecordingHost {
        inner: MockHost::new(),
        state: Arc::clone(&rec_state),
    });
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);

    let rd = tiled_desc(64, 64);
    let layout = compute_xbox_texture_layout(&rd).unwrap();
    let total = layout.total_size;
    let guest = vec![0x55u8; total];
    let unreadable_query: VirtualAllocationQueryCallback = Arc::new(|_| None);
    let (unreadable, _, _) = make_inline_tiled(
        &host,
        &tracker,
        guest.as_ptr() as usize,
        64,
        64,
        unreadable_query,
    );

    unreadable.mark_dstorage_dirty();
    assert!(
        unreadable
            .prepare_pending_upload(&host, false, None)
            .unwrap()
            .is_none()
    );
    assert!(!unreadable.is_dstorage_dirty());

    unreadable.mark_dstorage_dirty();
    assert!(
        unreadable
            .prepare_dirty_upload(&host, false, None)
            .unwrap()
            .is_none()
    );
    assert!(!unreadable.is_dstorage_dirty());

    unreadable.mark_dstorage_dirty();
    assert_eq!(unreadable.upload_dirty_subresources(&host).unwrap(), 0);
    assert!(!unreadable.is_dstorage_dirty());

    let valid_query = committed_query(guest.as_ptr() as usize, total);
    let (destroyed, _, _) = make_inline_tiled(
        &host,
        &tracker,
        guest.as_ptr() as usize,
        64,
        64,
        valid_query,
    );
    destroyed.mark_destroyed();

    destroyed.mark_dstorage_dirty();
    assert!(
        destroyed
            .prepare_pending_upload(&host, false, None)
            .unwrap()
            .is_none()
    );
    assert!(!destroyed.is_dstorage_dirty());

    destroyed.mark_dstorage_dirty();
    assert!(
        destroyed
            .prepare_dirty_upload(&host, false, None)
            .unwrap()
            .is_none()
    );
    assert!(!destroyed.is_dstorage_dirty());

    destroyed.mark_dstorage_dirty();
    assert_eq!(destroyed.upload_dirty_subresources(&host).unwrap(), 0);
    assert!(!destroyed.is_dstorage_dirty());
}
