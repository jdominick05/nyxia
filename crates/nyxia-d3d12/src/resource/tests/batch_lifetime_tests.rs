//! Lifetime exclusion and partial-failure retry tests for [`TextureUploadBatch`].

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier as SyncBarrier, Mutex};
use std::time::{Duration, Instant};

use gantry_host_api::command::{
    Barrier, BufferTextureCopy, CommandListKind, Extent3, Offset3, SubmitDesc, TextureSubresource,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage,
};
use gantry_host_api::{GpuError, HostGpu, TextureId};

use super::{RecordingHost, RecordingState, make_tex_desc, readable_query_for};
use crate::resource::{
    BATCH_STAGING_CHUNK_BYTES, TextureUploadBatch, UploadTracker, XboxTextureGuestBacking,
    XboxTextureStagingReaper, compute_xbox_texture_layout,
};
use crate::types::{D3D12_TEXTURE_LAYOUT_ROW_MAJOR, DXGI_FORMAT_R8G8B8A8_UNORM};

struct LinearFixture {
    _guest: Vec<u8>,
    backing: Arc<XboxTextureGuestBacking>,
    id: TextureId,
}

fn make_linear_texture(
    host: &Arc<dyn HostGpu>,
    reaper: &Arc<XboxTextureStagingReaper>,
    fill: u8,
) -> LinearFixture {
    let rd = make_tex_desc(
        64,
        64,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    );
    let layout = compute_xbox_texture_layout(&rd).expect("linear layout");
    let guest = vec![fill; layout.total_size];
    let query = readable_query_for(guest.as_ptr() as usize, guest.len());
    let id = host
        .create_texture(&TextureDesc::texture_2d(
            64,
            64,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                copy_dest: true,
                sampled: true,
                ..TextureUsage::NONE
            },
        ))
        .expect("texture");
    let backing = Arc::new(XboxTextureGuestBacking::new_with_reaper(
        guest.as_ptr() as usize,
        layout,
        query,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        Format::R8G8B8A8Unorm,
        id,
        ResourceState::Common,
        Arc::clone(reaper),
    ));
    LinearFixture {
        _guest: guest,
        backing,
        id,
    }
}

fn wait_until(done: impl Fn() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < Duration::from_secs(5), "timed out");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn mock_host_refuses_submit_referencing_destroyed_texture() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let reaper = Arc::new(XboxTextureStagingReaper::new_shared(Some(Arc::downgrade(
        &host,
    ))));
    let t1 = make_linear_texture(&host, &reaper, 0x11);
    let t2 = make_linear_texture(&host, &reaper, 0x22);
    let staging = host
        .create_buffer(
            &BufferDesc::new(
                64 * 64 * 4,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("staging");
    let cmd = host
        .create_command_list(CommandListKind::Graphics)
        .expect("cmd");
    host.begin_command_list(cmd).expect("begin");
    let range = SubresourceRange {
        aspect: TextureAspect::Color,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
    };
    host.barriers(
        cmd,
        &[
            Barrier::texture(t1.id, range, ResourceState::Common, ResourceState::CopyDest),
            Barrier::texture(t2.id, range, ResourceState::Common, ResourceState::CopyDest),
        ],
    )
    .expect("barriers");
    for tex in [t1.id, t2.id] {
        host.copy_buffer_to_texture(
            cmd,
            &BufferTextureCopy {
                buffer: staging,
                buffer_offset: 0,
                row_pitch: 64 * 4,
                slice_pitch: 64 * 64 * 4,
                texture: TextureSubresource {
                    texture: tex,
                    subresource: range,
                    offset: Offset3::ZERO,
                },
                extent: Extent3::new(64, 64, 1),
            },
        )
        .expect("copy");
    }
    host.end_command_list(cmd).expect("end");

    host.destroy_texture(t1.id);
    assert!(matches!(
        host.submit(&SubmitDesc::new(&[cmd])),
        Err(GpuError::InvalidHandle)
    ));
    host.destroy_command_list(cmd);
    host.destroy_buffer(staging);
    host.destroy_texture(t2.id);
}

#[test]
fn batch_and_texture_destruction_exclude_each_other_across_recording_and_submit() {
    let state = Arc::new(Mutex::new(RecordingState {
        override_fence_value: Some(0),
        ..Default::default()
    }));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let reaper = Arc::new(XboxTextureStagingReaper::new_shared(Some(Arc::downgrade(
        &host,
    ))));
    let t1 = make_linear_texture(&host, &reaper, 0x31);
    let t2 = make_linear_texture(&host, &reaper, 0x42);

    let p1 = t1
        .backing
        .prepare_dirty_upload(&host, true, None)
        .expect("prepare t1")
        .expect("t1 dirty");
    let p2 = t2
        .backing
        .prepare_dirty_upload(&host, true, None)
        .expect("prepare t2")
        .expect("t2 dirty");

    let at_record = Arc::new(SyncBarrier::new(2));
    let destroyer_started = Arc::new(AtomicBool::new(false));
    let destroy_done = Arc::new(AtomicBool::new(false));

    let at_record_hook = Arc::clone(&at_record);
    let destroyer_started_hook = Arc::clone(&destroyer_started);
    let destroy_done_hook = Arc::clone(&destroy_done);
    state.lock().unwrap().on_next_copy_buffer_to_texture = Some(Arc::new(move |_, _| {
        at_record_hook.wait();
        wait_until(|| destroyer_started_hook.load(Ordering::SeqCst));
        // Give the destroying thread time to race ahead if batch exclusion is missing.
        std::thread::sleep(Duration::from_millis(50));
        assert!(
            !destroy_done_hook.load(Ordering::SeqCst),
            "destroy_host_resources must wait until the active batch submits and commits its ticket"
        );
    }));

    let mut chunk_results = Vec::new();
    std::thread::scope(|scope| {
        let host_b = Arc::clone(&host);
        let t1_backing = Arc::clone(&t1.backing);
        let t1_id = t1.id;
        let at_record_b = Arc::clone(&at_record);
        let destroyer_started_b = Arc::clone(&destroyer_started);
        let destroy_done_b = Arc::clone(&destroy_done);
        let destroyer = scope.spawn(move || {
            at_record_b.wait();
            destroyer_started_b.store(true, Ordering::SeqCst);
            let can_destroy = t1_backing.destroy_host_resources(host_b.as_ref());
            destroy_done_b.store(true, Ordering::SeqCst);
            if can_destroy {
                host_b.destroy_texture(t1_id);
            }
            can_destroy
        });

        let mut batch = TextureUploadBatch::new(BATCH_STAGING_CHUNK_BYTES);
        batch.push(p1, |r| chunk_results.push(r));
        batch.push(p2, |r| chunk_results.push(r));
        batch.flush(|r| chunk_results.push(r));

        assert!(destroyer.join().unwrap());
    });

    assert_eq!(chunk_results.len(), 1);
    let (uploaded, _, _) = chunk_results[0].expect("batch must succeed despite racing destroy");
    assert_eq!(uploaded, 2);
    assert_eq!(
        t2.backing.upload_dirty_subresources(&host).unwrap(),
        0,
        "sibling texture in the batch must commit its upload"
    );
    let st = state.lock().unwrap();
    assert_eq!(st.submit_count, 1);
    assert!(st.destroyed_textures.contains(&t1.id));
    assert!(
        st.wait_fence_calls.iter().any(|&(_, val)| val == 1),
        "destroy_host_resources must wait on the batch's committed ticket"
    );
}

#[test]
fn destroy_during_staging_memcpy_does_not_wait_and_leaves_texture_out_before_recording() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let reaper = Arc::new(XboxTextureStagingReaper::new_shared(Some(Arc::downgrade(
        &host,
    ))));
    let t1 = make_linear_texture(&host, &reaper, 0x51);
    let t2 = make_linear_texture(&host, &reaper, 0x62);

    let p1 = t1
        .backing
        .prepare_dirty_upload(&host, true, None)
        .expect("prepare t1")
        .expect("t1 dirty");
    let p2 = t2
        .backing
        .prepare_dirty_upload(&host, true, None)
        .expect("prepare t2")
        .expect("t2 dirty");

    let at_memcpy = Arc::new(SyncBarrier::new(2));
    let memcpy_resume = Arc::new(SyncBarrier::new(2));
    let at_memcpy_hook = Arc::clone(&at_memcpy);
    let memcpy_resume_hook = Arc::clone(&memcpy_resume);
    // Pause inside Phase 1 (staging map/memcpy): the batch does not resume until Thread B has
    // completely finished `destroy_host_resources` + `destroy_texture`, proving destruction never
    // waits on the staging memcpy.
    state.lock().unwrap().on_next_map = Some(Arc::new(move |_| {
        at_memcpy_hook.wait();
        memcpy_resume_hook.wait();
    }));

    let mut chunk_results = Vec::new();
    std::thread::scope(|scope| {
        let host_b = Arc::clone(&host);
        let t1_backing = Arc::clone(&t1.backing);
        let t1_id = t1.id;
        let at_memcpy_b = Arc::clone(&at_memcpy);
        let memcpy_resume_b = Arc::clone(&memcpy_resume);
        let destroyer = scope.spawn(move || {
            at_memcpy_b.wait();
            assert!(t1_backing.destroy_host_resources(host_b.as_ref()));
            host_b.destroy_texture(t1_id);
            memcpy_resume_b.wait();
        });

        let mut batch = TextureUploadBatch::new(BATCH_STAGING_CHUNK_BYTES);
        batch.push(p1, |r| chunk_results.push(r));
        batch.push(p2, |r| chunk_results.push(r));
        batch.flush(|r| chunk_results.push(r));

        destroyer.join().unwrap();
    });

    assert_eq!(chunk_results.len(), 1);
    let (uploaded, _, _) = chunk_results[0].expect("batch must upload surviving texture");
    assert_eq!(uploaded, 1);
    assert_eq!(
        t2.backing.upload_dirty_subresources(&host).unwrap(),
        0,
        "surviving texture must be uploaded and committed"
    );
    let st = state.lock().unwrap();
    assert_eq!(st.submit_count, 1);
    assert!(
        st.texture_copies.iter().all(|&(_, tex)| tex != t1.id),
        "destroyed texture must be omitted before command recording"
    );
    assert!(st.texture_copies.iter().any(|&(_, tex)| tex == t2.id));
}

#[test]
fn flush_first_uploads_destruction_during_memcpy_does_not_wait_on_first_upload_order() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let tracker = UploadTracker::with_host_and_dirty_page_tracker(&host, None);
    let t1 = make_linear_texture(&host, tracker.staging_reaper(), 0x71);
    let t2 = make_linear_texture(&host, tracker.staging_reaper(), 0x82);

    tracker.queue_first_upload(&host, &t1.backing, true, true);
    tracker.queue_first_upload(&host, &t2.backing, true, true);

    let at_memcpy = Arc::new(SyncBarrier::new(2));
    let memcpy_resume = Arc::new(SyncBarrier::new(2));
    let at_memcpy_hook = Arc::clone(&at_memcpy);
    let memcpy_resume_hook = Arc::clone(&memcpy_resume);
    state.lock().unwrap().on_next_map = Some(Arc::new(move |_| {
        at_memcpy_hook.wait();
        memcpy_resume_hook.wait();
    }));

    std::thread::scope(|scope| {
        let host_b = Arc::clone(&host);
        let t1_backing = Arc::clone(&t1.backing);
        let t1_id = t1.id;
        let at_memcpy_b = Arc::clone(&at_memcpy);
        let memcpy_resume_b = Arc::clone(&memcpy_resume);
        let destroyer = scope.spawn(move || {
            at_memcpy_b.wait();
            assert!(t1_backing.destroy_host_resources(host_b.as_ref()));
            host_b.destroy_texture(t1_id);
            memcpy_resume_b.wait();
        });

        tracker.flush_first_uploads(&host);
        destroyer.join().unwrap();
    });

    assert_eq!(t2.backing.upload_dirty_subresources(&host).unwrap(), 0);
    let st = state.lock().unwrap();
    assert_eq!(st.submit_count, 1);
    assert!(st.texture_copies.iter().all(|&(_, tex)| tex != t1.id));
    assert!(st.texture_copies.iter().any(|&(_, tex)| tex == t2.id));
}

#[test]
fn submit_refused_for_one_gone_texture_retries_surviving_members_once() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let reaper = Arc::new(XboxTextureStagingReaper::new_shared(Some(Arc::downgrade(
        &host,
    ))));
    let t1 = make_linear_texture(&host, &reaper, 0x91);
    let t2 = make_linear_texture(&host, &reaper, 0xA2);

    let p1 = t1
        .backing
        .prepare_dirty_upload(&host, true, None)
        .expect("prepare t1")
        .expect("t1 dirty");
    let p2 = t2
        .backing
        .prepare_dirty_upload(&host, true, None)
        .expect("prepare t2")
        .expect("t2 dirty");

    // Simulate an external destruction of `t1` right before the first `submit`, causing the mock
    // host to refuse the first submission with `InvalidHandle` after both textures were recorded.
    let host_hook = Arc::clone(&host);
    let t1_id = t1.id;
    state.lock().unwrap().on_next_submit = Some(Arc::new(move |_| {
        host_hook.destroy_texture(t1_id);
    }));

    let mut chunk_results = Vec::new();
    let mut batch = TextureUploadBatch::new(BATCH_STAGING_CHUNK_BYTES);
    batch.push(p1, |r| chunk_results.push(r));
    batch.push(p2, |r| chunk_results.push(r));
    batch.flush(|r| chunk_results.push(r));

    assert_eq!(chunk_results.len(), 1);
    let (uploaded, _, _) = chunk_results[0].expect("retry must upload surviving texture");
    assert_eq!(uploaded, 1);
    assert_eq!(
        t2.backing.upload_dirty_subresources(&host).unwrap(),
        0,
        "surviving texture must have committed after single retry"
    );
    let st = state.lock().unwrap();
    assert_eq!(
        st.submit_count, 2,
        "first submit refused, single retry succeeds"
    );
    assert_eq!(
        st.created_buffers.len(),
        1,
        "retry must reuse the already-populated staging buffer"
    );
    let retry_cmd = st.submit_log[1].0[0];
    let retry_textures: Vec<TextureId> = st
        .texture_copies
        .iter()
        .filter(|&&(cl, _)| cl == retry_cmd)
        .map(|&(_, tex)| tex)
        .collect();
    assert_eq!(retry_textures, vec![t2.id]);
}

#[test]
fn a_member_found_gone_is_counted_once_and_not_retried() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let reaper = Arc::new(XboxTextureStagingReaper::new_shared(Some(Arc::downgrade(
        &host,
    ))));
    let telemetry = Arc::new(crate::trace::InlineTextureResidencyTelemetry::new());
    let mut gone = make_linear_texture(&host, &reaper, 0x11);
    let mut kept = make_linear_texture(&host, &reaper, 0x22);
    for fixture in [&mut gone, &mut kept] {
        let backing = Arc::into_inner(std::mem::replace(
            &mut fixture.backing,
            make_linear_texture(&host, &reaper, 0).backing,
        ))
        .expect("sole owner");
        fixture.backing = Arc::new(backing.with_telemetry(Arc::clone(&telemetry)));
    }
    let uploads = [&gone, &kept].map(|fixture| {
        fixture
            .backing
            .prepare_dirty_upload(&host, true, None)
            .unwrap()
            .unwrap()
    });

    host.destroy_texture(gone.id);
    state.lock().unwrap().list_error = Some(GpuError::OutOfMemory);
    let mut batch = TextureUploadBatch::new(BATCH_STAGING_CHUNK_BYTES);
    for upload in uploads {
        batch.push(upload, |_| {});
    }
    batch.flush(|r| assert_eq!(r, Ok((0, 0, 0))));

    assert_eq!(telemetry.snapshot().reupload_failed, 2);
    let refused = batch.take_refused();
    assert_eq!(refused.len(), 1);
    assert!(Arc::ptr_eq(&refused[0], &kept.backing));
}

#[test]
fn submit_refused_retries_at_most_once_and_destroys_staging_buffer() {
    let state = Arc::new(Mutex::new(RecordingState::default()));
    let host: Arc<dyn HostGpu> = RecordingHost::with_shared_state(Arc::clone(&state));
    let reaper = Arc::new(XboxTextureStagingReaper::new_shared(Some(Arc::downgrade(
        &host,
    ))));
    let t1 = make_linear_texture(&host, &reaper, 0xB1);
    let t2 = make_linear_texture(&host, &reaper, 0xC2);
    let t3 = make_linear_texture(&host, &reaper, 0xD3);

    let p1 = t1
        .backing
        .prepare_dirty_upload(&host, true, None)
        .unwrap()
        .unwrap();
    let p2 = t2
        .backing
        .prepare_dirty_upload(&host, true, None)
        .unwrap()
        .unwrap();
    let p3 = t3
        .backing
        .prepare_dirty_upload(&host, true, None)
        .unwrap()
        .unwrap();

    // First submit loses `t1`, retry submit loses `t2`: batch must stop after the single retry
    // and destroy the staging buffer cleanly.
    let state_hook = Arc::clone(&state);
    let host_hook1 = Arc::clone(&host);
    let host_hook2 = Arc::clone(&host);
    let t1_id = t1.id;
    let t2_id = t2.id;
    state.lock().unwrap().on_next_submit = Some(Arc::new(move |_| {
        host_hook1.destroy_texture(t1_id);
        let host_inner = Arc::clone(&host_hook2);
        state_hook.lock().unwrap().on_next_submit = Some(Arc::new(move |_| {
            host_inner.destroy_texture(t2_id);
        }));
    }));

    let mut chunk_results = Vec::new();
    let mut batch = TextureUploadBatch::new(BATCH_STAGING_CHUNK_BYTES);
    batch.push(p1, |r| chunk_results.push(r));
    batch.push(p2, |r| chunk_results.push(r));
    batch.push(p3, |r| chunk_results.push(r));
    batch.flush(|r| chunk_results.push(r));

    // The chunk is given up, which is no error of the caller's submission.
    assert!(matches!(chunk_results[..], [Ok((0, 0, 0))]));
    assert!(
        batch.take_refused().is_empty(),
        "a lost handle is no shortage"
    );
    let st = state.lock().unwrap();
    assert_eq!(st.submit_count, 2, "must retry at most once");
    assert_eq!(st.created_buffers.len(), 1);
    assert_eq!(
        st.destroyed_buffers, st.created_buffers,
        "staging buffer must be destroyed when the single retry fails"
    );
}
