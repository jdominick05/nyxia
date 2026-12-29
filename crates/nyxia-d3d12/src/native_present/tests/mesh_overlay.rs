use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use gantry_host_api::HostGpu;
use gantry_host_api::command::{LoadOp, Offset3, ScissorRect};
use gantry_host_api::resource::{Format, ResourceState};
use gantry_host_api::swapchain::{PresentMode, SurfaceTarget};

use super::super::mesh_overlay::premultiplied_blend_state;
use super::super::{
    NativeSwapchainPresenter, OverlayAtlasUpdate, OverlayMeshDraw, OverlayMeshFrame,
    OverlayTextureId, OverlayVertex,
};
use super::harness::{RecordedCmdEvent, StubSwapchainHost, make_src_tex};

fn make_quad_frame(
    generation: u64,
    tex_id: OverlayTextureId,
    scissor: ScissorRect,
    color: [u8; 4],
) -> OverlayMeshFrame {
    let vertices = vec![
        OverlayVertex {
            pos: [10.0, 10.0],
            uv: [0.0, 0.0],
            color,
        },
        OverlayVertex {
            pos: [110.0, 10.0],
            uv: [1.0, 0.0],
            color,
        },
        OverlayVertex {
            pos: [110.0, 60.0],
            uv: [1.0, 1.0],
            color,
        },
        OverlayVertex {
            pos: [10.0, 60.0],
            uv: [0.0, 1.0],
            color,
        },
    ];
    let indices = vec![0u32, 1, 2, 0, 2, 3];
    let draws = vec![OverlayMeshDraw {
        texture_id: tex_id,
        scissor,
        first_index: 0,
        index_count: 6,
        base_vertex: 0,
    }];
    OverlayMeshFrame {
        generation,
        screen_size_points: [1280.0, 720.0],
        vertices: Arc::from(vertices),
        indices: Arc::from(indices),
        draws: Arc::from(draws),
    }
}

fn solid_rgba(w: u32, h: u32, rgba: [u8; 4]) -> Arc<[u8]> {
    let mut px = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        px.extend_from_slice(&rgba);
    }
    Arc::from(px)
}

#[test]
fn timestamps_end_before_overlay_uploads_retained_copy_and_draws_on_direct_copy_and_blit() {
    let host = StubSwapchainHost::with_timestamps(true, true, 1_000_000_000);
    let presenter = NativeSwapchainPresenter::new(
        host.clone(),
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Fifo,
    )
    .expect("create presenter");

    let tex_id = OverlayTextureId(0);
    presenter.enqueue_overlay_atlas_updates(vec![OverlayAtlasUpdate::SetFull {
        id: tex_id,
        width: 16,
        height: 16,
        rgba8: solid_rgba(16, 16, [255, 255, 255, 255]),
    }]);
    presenter.set_overlay_mesh_frame(Some(make_quad_frame(
        1,
        tex_id,
        ScissorRect {
            x: 0,
            y: 0,
            width: 200,
            height: 100,
        },
        [200, 200, 200, 200],
    )));

    // 1. Direct copy path: WriteTimestamp(0) -> guest CopyTexture -> WriteTimestamp(1) ->
    //    ResolveQueries -> retained CopyTexture -> overlay CopyBufferToTexture ->
    //    BeginRenderPass(Load) -> DrawIndexed -> EndRenderPass.
    let src_direct = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);
    host.recorded_cmd_events.lock().unwrap().clear();
    presenter
        .present_texture(
            src_direct,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
        )
        .expect("direct copy with mesh overlay");
    {
        let events = host.recorded_cmd_events.lock().unwrap();
        let ts0 = events
            .iter()
            .position(|e| matches!(e, RecordedCmdEvent::WriteTimestamp(i) if i % 2 == 0))
            .expect("start timestamp");
        let guest_copy = events
            .iter()
            .position(
                |e| matches!(e, RecordedCmdEvent::CopyTexture { src, .. } if *src == src_direct),
            )
            .expect("guest copy");
        let ts1 = events
            .iter()
            .position(|e| matches!(e, RecordedCmdEvent::WriteTimestamp(i) if i % 2 == 1))
            .expect("end timestamp");
        let resolve = events
            .iter()
            .position(|e| matches!(e, RecordedCmdEvent::ResolveQueries))
            .expect("resolve queries");
        let retained_copy = events
            .iter()
            .rposition(
                |e| matches!(e, RecordedCmdEvent::CopyTexture { src, .. } if *src != src_direct),
            )
            .expect("retained copy");
        let atlas_upload = events
            .iter()
            .position(|e| matches!(e, RecordedCmdEvent::CopyBufferToTexture))
            .expect("atlas upload");
        let ov_pass = events
            .iter()
            .position(|e| matches!(e, RecordedCmdEvent::BeginRenderPass(LoadOp::Load)))
            .expect("overlay load pass");
        let ov_draw = events
            .iter()
            .position(|e| matches!(e, RecordedCmdEvent::DrawIndexed(6)))
            .expect("overlay indexed draw");

        assert!(ts0 < guest_copy, "ts0 must precede guest copy: {events:?}");
        assert!(guest_copy < ts1, "guest copy must precede ts1: {events:?}");
        assert!(ts1 < resolve, "ts1 must precede resolve: {events:?}");
        assert!(
            resolve < retained_copy,
            "resolve must precede retained copy: {events:?}"
        );
        assert!(
            resolve < atlas_upload,
            "resolve must precede overlay atlas upload: {events:?}"
        );
        assert!(
            resolve < ov_pass && ov_pass < ov_draw,
            "resolve must precede overlay pass & draw: {events:?}"
        );
    }

    // 2. Blit path (mismatched extent): WriteTimestamp(0) -> BeginRenderPass(Clear) -> Draw ->
    //    EndRenderPass -> WriteTimestamp(1) -> ResolveQueries -> overlay CopyBufferToTexture ->
    //    BeginRenderPass(Load) -> DrawIndexed -> EndRenderPass.
    presenter.enqueue_overlay_atlas_updates(vec![OverlayAtlasUpdate::SetSubRect {
        id: tex_id,
        x: 2,
        y: 3,
        width: 4,
        height: 4,
        rgba8: solid_rgba(4, 4, [128, 128, 128, 128]),
    }]);
    let src_blit = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8Unorm, true);
    host.recorded_cmd_events.lock().unwrap().clear();
    presenter
        .present_texture(
            src_blit,
            1920,
            1080,
            Format::R8G8B8A8Unorm,
            ResourceState::Common,
        )
        .expect("blit with mesh overlay");
    {
        let events = host.recorded_cmd_events.lock().unwrap();
        let ts0 = events
            .iter()
            .position(|e| matches!(e, RecordedCmdEvent::WriteTimestamp(i) if i % 2 == 0))
            .expect("blit ts0");
        let guest_pass = events
            .iter()
            .position(|e| matches!(e, RecordedCmdEvent::BeginRenderPass(LoadOp::Clear)))
            .expect("guest clear pass");
        let guest_draw = events
            .iter()
            .position(|e| matches!(e, RecordedCmdEvent::Draw))
            .expect("guest blit draw");
        let guest_end = events
            .iter()
            .position(|e| matches!(e, RecordedCmdEvent::EndRenderPass))
            .expect("guest pass end");
        let ts1 = events
            .iter()
            .position(|e| matches!(e, RecordedCmdEvent::WriteTimestamp(i) if i % 2 == 1))
            .expect("blit ts1");
        let resolve = events
            .iter()
            .position(|e| matches!(e, RecordedCmdEvent::ResolveQueries))
            .expect("blit resolve");
        let atlas_upload = events
            .iter()
            .position(|e| matches!(e, RecordedCmdEvent::CopyBufferToTexture))
            .expect("subrect atlas upload");
        let ov_pass = events
            .iter()
            .position(|e| matches!(e, RecordedCmdEvent::BeginRenderPass(LoadOp::Load)))
            .expect("overlay load pass");
        let ov_draw = events
            .iter()
            .position(|e| matches!(e, RecordedCmdEvent::DrawIndexed(6)))
            .expect("overlay draw_indexed");

        assert!(
            ts0 < guest_pass && guest_pass < guest_draw && guest_draw < guest_end,
            "guest blit pass must lie inside ts0..ts1: {events:?}"
        );
        assert!(
            guest_end < ts1 && ts1 < resolve,
            "ts1 and resolve must follow guest pass end: {events:?}"
        );
        assert!(
            resolve < atlas_upload && atlas_upload < ov_pass && ov_pass < ov_draw,
            "overlay upload/pass/draw must follow guest resolve: {events:?}"
        );
    }

    host.destroy_texture(src_direct);
    host.destroy_texture(src_blit);
    drop(presenter);
    assert_eq!(host.live_textures.load(Ordering::Acquire), 0);
    assert_eq!(host.live_views.load(Ordering::Acquire), 0);
    assert_eq!(host.live_buffers.load(Ordering::Acquire), 0);
    assert_eq!(host.live_pipelines.load(Ordering::Acquire), 0);
    assert_eq!(host.live_root_sigs.load(Ordering::Acquire), 0);
    assert_eq!(host.live_heaps.load(Ordering::Acquire), 0);
}

#[test]
fn mesh_overlay_steady_state_performs_zero_uploads_and_subrect_patches_in_place() {
    let host = StubSwapchainHost::new(true);
    *host.manual_fences.lock().unwrap() = Some(HashMap::new());
    let presenter = NativeSwapchainPresenter::new(
        host.clone(),
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Fifo,
    )
    .expect("create presenter");
    assert!(presenter.overlay_mesh_compositor_ready());

    let src = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);
    let tex_id = OverlayTextureId(7);

    // Frame 1: SetFull + generation 1 -> uploads atlas + geometry once and uses premultiplied blend.
    presenter.enqueue_overlay_atlas_updates(vec![OverlayAtlasUpdate::SetFull {
        id: tex_id,
        width: 32,
        height: 32,
        rgba8: solid_rgba(32, 32, [255, 255, 255, 255]),
    }]);
    presenter.set_overlay_mesh_frame(Some(make_quad_frame(
        1,
        tex_id,
        ScissorRect {
            x: -10,
            y: 20,
            width: 110,
            height: 80,
        },
        [255, 255, 255, 255],
    )));
    presenter
        .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
        .expect("frame 1");

    assert!(
        host.recorded_blend_states
            .lock()
            .unwrap()
            .contains(&premultiplied_blend_state()),
        "mesh overlay pipeline must use premultiplied blend state"
    );
    assert_eq!(host.copy_buffer_to_texture_calls.load(Ordering::Acquire), 1);
    assert_eq!(host.draw_indexed_calls.load(Ordering::Acquire), 1);
    assert_eq!(
        host.recorded_scissors.lock().unwrap().last().copied(),
        Some(ScissorRect {
            x: 0,
            y: 20,
            width: 100,
            height: 80,
        }),
        "negative scissor x must clamp cleanly to swapchain bounds"
    );

    // Signal submitted fences so ring slots recycle cleanly.
    let signal_all = |host: &Arc<StubSwapchainHost>| {
        let signals: Vec<_> = host
            .state
            .lock()
            .unwrap()
            .submitted_signals
            .drain(..)
            .collect();
        let mut fences = host.manual_fences.lock().unwrap();
        let map = fences.as_mut().unwrap();
        for (f, v) in signals {
            let entry = map.entry(f).or_insert(0);
            *entry = (*entry).max(v);
        }
    };
    signal_all(&host);

    // Frame 2: unchanged generation, no atlas delta -> ZERO map_buffer, ZERO copy_buffer_to_texture,
    // ZERO create_buffer, ZERO wait_idle, still issues 1 draw_indexed.
    let maps_before = host.map_calls.load(Ordering::Acquire);
    let uploads_before = host.copy_buffer_to_texture_calls.load(Ordering::Acquire);
    let bufs_before = host.create_buffer_calls.load(Ordering::Acquire);
    presenter
        .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
        .expect("frame 2 steady state");
    assert_eq!(host.map_calls.load(Ordering::Acquire), maps_before);
    assert_eq!(
        host.copy_buffer_to_texture_calls.load(Ordering::Acquire),
        uploads_before
    );
    assert_eq!(
        host.create_buffer_calls.load(Ordering::Acquire),
        bufs_before
    );
    assert_eq!(host.draw_indexed_calls.load(Ordering::Acquire), 2);
    signal_all(&host);

    // Frame 3: SetSubRect patches in place (no texture recreation) with exact Offset3(4, 6, 0).
    let live_tex_before = host.live_textures.load(Ordering::Acquire);
    host.recorded_buffer_to_texture_copies
        .lock()
        .unwrap()
        .clear();
    presenter.enqueue_overlay_atlas_updates(vec![OverlayAtlasUpdate::SetSubRect {
        id: tex_id,
        x: 4,
        y: 6,
        width: 8,
        height: 4,
        rgba8: solid_rgba(8, 4, [100, 150, 200, 255]),
    }]);
    presenter
        .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
        .expect("frame 3 subrect");
    assert_eq!(
        host.live_textures.load(Ordering::Acquire),
        live_tex_before,
        "SetSubRect must patch existing atlas without creating a new texture"
    );
    {
        let copies = host.recorded_buffer_to_texture_copies.lock().unwrap();
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0].texture.offset, Offset3::new(4, 6, 0));
        assert_eq!(copies[0].extent.width, 8);
        assert_eq!(copies[0].extent.height, 4);
    }

    // Frame 4: bump geometry generation while Frame 3's fence is STILL in flight -> allocates a
    // second geom buffer and retires the old one without calling wait_idle().
    presenter.set_overlay_mesh_frame(Some(make_quad_frame(
        2,
        tex_id,
        ScissorRect {
            x: 0,
            y: 0,
            width: 120,
            height: 70,
        },
        [255, 128, 64, 255],
    )));
    presenter
        .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
        .expect("frame 4 dirty geometry while in flight");
    assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);

    // Frame 5: Free atlas while in flight -> deferred until fences signal, zero wait_idle().
    presenter.enqueue_overlay_atlas_updates(vec![OverlayAtlasUpdate::Free { id: tex_id }]);
    presenter.set_overlay_mesh_frame(None);
    presenter
        .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
        .expect("frame 5 free atlas");
    assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);
    signal_all(&host);

    // Frame 6: reap retired atlas texture after fences complete.
    presenter
        .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
        .expect("frame 6 reap");
    assert!(host.live_textures.load(Ordering::Acquire) < live_tex_before);
    assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);

    host.destroy_texture(src);
    drop(presenter);
    assert_eq!(host.live_textures.load(Ordering::Acquire), 0);
    assert_eq!(host.live_views.load(Ordering::Acquire), 0);
    assert_eq!(host.live_buffers.load(Ordering::Acquire), 0);
    assert_eq!(host.live_pipelines.load(Ordering::Acquire), 0);
    assert_eq!(host.live_root_sigs.load(Ordering::Acquire), 0);
    assert_eq!(host.live_heaps.load(Ordering::Acquire), 0);
}

#[test]
fn mesh_overlay_represent_last_frame_and_error_recovery_preserve_guest_presentation() {
    let host = StubSwapchainHost::with_timestamps(true, true, 1_000_000_000);
    let presenter = NativeSwapchainPresenter::new(
        host.clone(),
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Fifo,
    )
    .expect("create presenter");
    let src = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);
    let tex_id = OverlayTextureId(0);

    presenter.enqueue_overlay_atlas_updates(vec![OverlayAtlasUpdate::SetFull {
        id: tex_id,
        width: 8,
        height: 8,
        rgba8: solid_rgba(8, 8, [255, 255, 255, 255]),
    }]);
    presenter.set_overlay_mesh_frame(Some(make_quad_frame(
        1,
        tex_id,
        ScissorRect {
            x: 0,
            y: 0,
            width: 200,
            height: 100,
        },
        [255, 255, 255, 255],
    )));
    presenter
        .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
        .expect("initial present");

    // Stalled-present repaint via represent_last_frame() draws updated mesh overlay without
    // writing timestamps or reading guest `src`.
    let ts_before = host.write_timestamp_calls.load(Ordering::Acquire);
    host.recorded_texture_copies.lock().unwrap().clear();
    presenter.set_overlay_mesh_frame(Some(make_quad_frame(
        2,
        tex_id,
        ScissorRect {
            x: 0,
            y: 0,
            width: 220,
            height: 120,
        },
        [180, 180, 180, 220],
    )));
    presenter
        .represent_last_frame()
        .expect("represent_last_frame with mesh overlay");
    assert_eq!(
        host.write_timestamp_calls.load(Ordering::Acquire),
        ts_before
    );
    assert!(
        host.recorded_texture_copies
            .lock()
            .unwrap()
            .iter()
            .all(|&(s, _)| s != src),
        "represent_last_frame must copy retained backdrop, never guest src"
    );
    assert_eq!(host.draw_indexed_calls.load(Ordering::Acquire), 2);

    // Inject an overlay upload failure: presenter clears `overlay_mesh_compositor_ready`, retries
    // guest-only present, and succeeds without error.
    host.fail_copy_buffer_to_texture
        .store(true, Ordering::Release);
    presenter.enqueue_overlay_atlas_updates(vec![OverlayAtlasUpdate::SetSubRect {
        id: tex_id,
        x: 0,
        y: 0,
        width: 4,
        height: 4,
        rgba8: solid_rgba(4, 4, [255, 0, 0, 255]),
    }]);
    presenter
        .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
        .expect("guest present must recover cleanly from overlay upload error");
    assert!(!presenter.overlay_mesh_compositor_ready());

    host.destroy_texture(src);
    drop(presenter);
    assert_eq!(host.live_textures.load(Ordering::Acquire), 0);
    assert_eq!(host.live_views.load(Ordering::Acquire), 0);
    assert_eq!(host.live_buffers.load(Ordering::Acquire), 0);
    assert_eq!(host.live_pipelines.load(Ordering::Acquire), 0);
    assert_eq!(host.live_root_sigs.load(Ordering::Acquire), 0);
    assert_eq!(host.live_heaps.load(Ordering::Acquire), 0);
}

#[test]
fn mesh_overlay_discard_rolls_back_staged_atlas_and_srgb_target_fails_closed() {
    use super::super::mesh_overlay::OverlayMeshCompositorState;

    let host = StubSwapchainHost::new(true);
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    assert!(
        matches!(
            OverlayMeshCompositorState::try_new(&host_dyn, Format::B8G8R8A8UnormSrgb),
            Err(gantry_host_api::GpuError::Unsupported(
                "srgb overlay target"
            ))
        ),
        "sRGB overlay destination must fail closed"
    );

    let presenter = NativeSwapchainPresenter::new(
        host.clone(),
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Fifo,
    )
    .expect("create presenter");

    let tex_id = OverlayTextureId(42);
    presenter.enqueue_overlay_atlas_updates(vec![OverlayAtlasUpdate::SetFull {
        id: tex_id,
        width: 16,
        height: 16,
        rgba8: solid_rgba(16, 16, [255, 255, 255, 255]),
    }]);
    presenter.set_overlay_mesh_frame(Some(make_quad_frame(
        1,
        tex_id,
        ScissorRect {
            x: 0,
            y: 0,
            width: 120,
            height: 70,
        },
        [255, 255, 255, 255],
    )));

    let src_direct = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);
    let src_blit = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8Unorm, true);
    presenter
        .present_texture(
            src_direct,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
        )
        .expect("prime mesh compositor");

    // Enqueue a SetSubRect delta on `tex_id` (zero view creations inside `prepare_mesh_overlays`),
    // then fail `prepare_blit`'s source view creation so `discard_prepared_mesh_overlays` runs and
    // re-queues the unsubmitted delta without mutating live atlas state.
    let uploads_before = host.copy_buffer_to_texture_calls.load(Ordering::Acquire);
    presenter.enqueue_overlay_atlas_updates(vec![OverlayAtlasUpdate::SetSubRect {
        id: tex_id,
        x: 0,
        y: 0,
        width: 4,
        height: 4,
        rgba8: solid_rgba(4, 4, [10, 20, 30, 255]),
    }]);
    host.fail_next_view_create.store(true, Ordering::Release);
    assert!(
        presenter
            .present_texture(
                src_blit,
                1920,
                1080,
                Format::R8G8B8A8Unorm,
                ResourceState::Common,
            )
            .is_err(),
        "prepare_blit must fail when src view creation fails"
    );
    assert!(
        presenter.overlay_mesh_compositor_ready(),
        "guest prepare_blit failure must not disable mesh overlay compositor"
    );
    assert_eq!(
        host.copy_buffer_to_texture_calls.load(Ordering::Acquire),
        uploads_before,
        "failed frame must not have submitted the atlas upload"
    );

    // Next successful present must replay the restored SetSubRect delta!
    presenter
        .present_texture(
            src_direct,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
        )
        .expect("subsequent present succeeds");
    assert_eq!(
        host.copy_buffer_to_texture_calls.load(Ordering::Acquire),
        uploads_before + 1,
        "restored atlas delta must be uploaded on the next successful present"
    );

    host.destroy_texture(src_direct);
    host.destroy_texture(src_blit);
    drop(presenter);
    assert_eq!(host.live_textures.load(Ordering::Acquire), 0);
    assert_eq!(host.live_views.load(Ordering::Acquire), 0);
    assert_eq!(host.live_buffers.load(Ordering::Acquire), 0);
    assert_eq!(host.live_pipelines.load(Ordering::Acquire), 0);
    assert_eq!(host.live_root_sigs.load(Ordering::Acquire), 0);
    assert_eq!(host.live_heaps.load(Ordering::Acquire), 0);
}
