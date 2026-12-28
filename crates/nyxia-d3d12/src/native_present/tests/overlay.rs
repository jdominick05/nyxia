use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use gantry_host_api::HostGpu;
use gantry_host_api::command::{
    Barrier, BufferTextureCopy, ColorAttachment, CommandListKind, DescriptorTable, DrawArgs,
    Extent3, LoadOp, RenderPassDesc, ScissorRect, SubmitDesc, TextureSubresource,
};
use gantry_host_api::descriptor::{Descriptor, DescriptorRange};
use gantry_host_api::pipeline::BlendState;
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::swapchain::{PresentMode, SurfaceTarget};

use super::super::overlay::{OverlayCompositorState, compute_overlay_draw_rects};
use super::super::{NativeOverlayLayer, NativeSwapchainPresenter};
use super::harness::{StubSwapchainHost, make_src_tex};

fn make_overlay_layer(
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    rgba: [u8; 4],
    generation: u64,
) -> NativeOverlayLayer {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for _ in 0..(width * height) {
        pixels.extend_from_slice(&rgba);
    }
    NativeOverlayLayer {
        x,
        y,
        width,
        height,
        rgba8: Arc::from(pixels),
        generation,
    }
}

#[test]
fn overlay_uploads_only_on_generation_change_and_direct_copy_uses_load_pass() {
    let host = StubSwapchainHost::new(true);
    let presenter = NativeSwapchainPresenter::new(
        host.clone(),
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Fifo,
    )
    .expect("create presenter");
    assert!(presenter.overlay_compositor_ready());
    assert_eq!(
        host.recorded_blend_states.lock().unwrap().as_slice(),
        &[BlendState::alpha()]
    );

    let src_copy = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);

    // Frame 0: no overlays -> pure direct-copy fast path (zero render pass, zero uploads).
    presenter
        .present_texture(
            src_copy,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
        )
        .expect("frame 0 no overlays");
    assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 1);
    assert_eq!(host.copy_buffer_to_texture_calls.load(Ordering::Acquire), 0);
    assert_eq!(host.draw_calls.load(Ordering::Acquire), 0);
    assert!(host.recorded_render_pass_loads.lock().unwrap().is_empty());

    // Frame 1: set 2 overlay layers (HUD + pill) -> uploads both, direct-copy transitions
    // CopyDest -> RenderTarget -> LoadOp::Load -> Present with 2 draws.
    host.recorded_barriers.lock().unwrap().clear();
    host.recorded_render_pass_loads.lock().unwrap().clear();
    host.recorded_viewports.lock().unwrap().clear();
    host.recorded_scissors.lock().unwrap().clear();

    let hud = make_overlay_layer(12, 12, 160, 40, [16, 185, 129, 200], 1);
    let pill = make_overlay_layer(16, 640, 240, 64, [12, 16, 22, 208], 10);
    presenter.set_overlay_layers(vec![hud.clone(), pill.clone()]);

    presenter
        .present_texture(
            src_copy,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
        )
        .expect("frame 1 direct copy + 2 overlays");
    // Frame 1 with staged overlays also captures the initial presenter-owned retained frame
    // from the acquired swapchain image before overlay draws (+2 copy_texture calls total).
    assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 3);
    assert_eq!(host.copy_buffer_to_texture_calls.load(Ordering::Acquire), 2);
    assert_eq!(host.draw_calls.load(Ordering::Acquire), 2);
    assert_eq!(host.map_calls.load(Ordering::Acquire), 1);
    assert_eq!(
        host.recorded_render_pass_loads.lock().unwrap().as_slice(),
        &[LoadOp::Load]
    );
    {
        let barriers = host.recorded_barriers.lock().unwrap();
        assert!(
            barriers
                .iter()
                .any(|&(_, b, a)| b == ResourceState::CopyDest && a == ResourceState::CopySource),
            "direct copy refreshing retained frame must transition swapchain CopyDest -> CopySource"
        );
        assert!(
            barriers.iter().any(
                |&(_, b, a)| b == ResourceState::CopySource && a == ResourceState::RenderTarget
            ),
            "direct copy refreshing retained frame must transition swapchain CopySource -> RenderTarget"
        );
        assert!(
            barriers
                .iter()
                .any(|&(_, b, a)| b == ResourceState::RenderTarget && a == ResourceState::Present),
            "direct copy with overlays must transition swapchain RenderTarget -> Present"
        );
    }
    {
        let scissors = host.recorded_scissors.lock().unwrap();
        assert_eq!(
            scissors.as_slice(),
            &[
                ScissorRect {
                    x: 12,
                    y: 12,
                    width: 160,
                    height: 40
                },
                ScissorRect {
                    x: 16,
                    y: 640,
                    width: 240,
                    height: 64
                },
            ]
        );
    }

    // Frame 2: unchanged generations within 250 ms -> ZERO new map/copy_buffer_to_texture,
    // retained refresh is throttled (direct CopyDest -> RenderTarget), still draws both.
    host.recorded_barriers.lock().unwrap().clear();
    presenter
        .present_texture(
            src_copy,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
        )
        .expect("frame 2 unchanged generations");
    assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 4);
    assert_eq!(host.copy_buffer_to_texture_calls.load(Ordering::Acquire), 2);
    assert_eq!(host.map_calls.load(Ordering::Acquire), 1);
    assert_eq!(host.draw_calls.load(Ordering::Acquire), 4);
    {
        let barriers = host.recorded_barriers.lock().unwrap();
        assert!(
            barriers
                .iter()
                .any(|&(_, b, a)| b == ResourceState::CopyDest && a == ResourceState::RenderTarget),
            "throttled direct copy with overlays must transition swapchain CopyDest -> RenderTarget"
        );
    }

    // Frame 3: bump only slot 1's generation -> only 1 buffer-to-texture upload.
    let pill_gen11 = make_overlay_layer(16, 640, 240, 64, [12, 16, 22, 150], 11);
    presenter.set_overlay_layers(vec![hud.clone(), pill_gen11]);
    presenter
        .present_texture(
            src_copy,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
        )
        .expect("frame 3 single dirty layer");
    assert_eq!(host.copy_buffer_to_texture_calls.load(Ordering::Acquire), 3);
    assert_eq!(host.draw_calls.load(Ordering::Acquire), 6);

    // Frame 4: blit path (mismatched size) with 1 overlay -> guest Clear pass finishes before
    // overlay Load pass so GPU present timestamps never include overlay work.
    host.recorded_render_pass_loads.lock().unwrap().clear();
    presenter.set_overlay_layers(vec![hud]);
    let src_blit = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8Unorm, true);
    presenter
        .present_texture(
            src_blit,
            1920,
            1080,
            Format::R8G8B8A8Unorm,
            ResourceState::Common,
        )
        .expect("frame 4 blit + overlay");
    // Slot 0 generation stayed 1 -> zero new uploads; 1 guest draw + 1 overlay draw = +2 draws.
    assert_eq!(host.copy_buffer_to_texture_calls.load(Ordering::Acquire), 3);
    assert_eq!(host.draw_calls.load(Ordering::Acquire), 8);
    assert_eq!(
        host.recorded_render_pass_loads.lock().unwrap().as_slice(),
        &[LoadOp::Clear, LoadOp::Load]
    );

    // Frame 5: clear overlays -> direct copy returns to zero-renderpass fast path.
    host.recorded_render_pass_loads.lock().unwrap().clear();
    presenter.set_overlay_layers(Vec::new());
    presenter
        .present_texture(
            src_copy,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
        )
        .expect("frame 5 overlays cleared");
    assert!(host.recorded_render_pass_loads.lock().unwrap().is_empty());
    assert_eq!(host.draw_calls.load(Ordering::Acquire), 8);

    assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);
    host.destroy_texture(src_copy);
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
fn overlay_texture_growth_retires_via_fence_without_wait_idle_and_cleans_up_on_drop() {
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
    let src = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);

    // Frame 0: small HUD (160x40), fence kept unretired.
    presenter.set_overlay_layers(vec![make_overlay_layer(
        12,
        12,
        160,
        40,
        [255, 255, 255, 220],
        1,
    )]);
    presenter
        .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
        .expect("frame 0 small hud");
    let tex_after_small = host.live_textures.load(Ordering::Acquire);

    // Frame 1: grow HUD to Developer tier (360x320) while Frame 0 is still in flight ->
    // retires old texture without calling wait_idle()!
    presenter.set_overlay_layers(vec![make_overlay_layer(
        12,
        12,
        360,
        320,
        [255, 255, 255, 220],
        2,
    )]);
    presenter
        .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
        .expect("frame 1 grown hud");
    assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);
    assert_eq!(
        host.live_textures.load(Ordering::Acquire),
        tex_after_small + 1,
        "old overlay texture must remain live while frame 0 fence is in flight"
    );

    // Frame 2: shrink back to Minimal (160x40) -> grow-only reuses 360x320 texture, zero new tex!
    presenter.set_overlay_layers(vec![make_overlay_layer(
        12,
        12,
        160,
        40,
        [255, 255, 255, 220],
        3,
    )]);
    presenter
        .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
        .expect("frame 2 shrunk hud reuses grow-only texture");
    assert_eq!(
        host.live_textures.load(Ordering::Acquire),
        tex_after_small + 1
    );

    // Complete frame 0's fence -> next present reaps retired old overlay texture with zero wait_idle.
    let sig0 = host.state.lock().unwrap().submitted_signals[0];
    host.manual_fences
        .lock()
        .unwrap()
        .as_mut()
        .unwrap()
        .insert(sig0.0, sig0.1);
    presenter
        .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
        .expect("frame 3 reaps retired overlay texture");
    assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);
    assert_eq!(host.live_textures.load(Ordering::Acquire), tex_after_small);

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
fn overlay_fails_closed_on_pipeline_or_upload_error_without_failing_present() {
    // 1) Pipeline creation failure at presenter init -> presenter succeeds, ready == false,
    //    present succeeds cleanly with zero overlay draws and zero leaks.
    let host = StubSwapchainHost::new(true);
    host.fail_create_graphics_pipeline
        .store(true, Ordering::Release);
    let presenter = NativeSwapchainPresenter::new(
        host.clone(),
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Fifo,
    )
    .expect("presenter succeeds even when overlay pipeline fails");
    assert!(!presenter.overlay_compositor_ready());
    assert_eq!(host.live_pipelines.load(Ordering::Acquire), 0);
    assert_eq!(host.live_root_sigs.load(Ordering::Acquire), 0);
    assert_eq!(host.live_heaps.load(Ordering::Acquire), 0);

    let src = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);
    presenter.set_overlay_layers(vec![make_overlay_layer(
        12,
        12,
        120,
        32,
        [255, 0, 0, 255],
        1,
    )]);
    presenter
        .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
        .expect("guest present succeeds with overlay skipped");
    assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 1);
    assert_eq!(host.draw_calls.load(Ordering::Acquire), 0);
    host.destroy_texture(src);
    drop(presenter);

    // 2) Upload buffer creation failure -> clears overlay_compositor_ready, skips overlay,
    //    guest present still succeeds.
    let host2 = StubSwapchainHost::new(true);
    let presenter2 = NativeSwapchainPresenter::new(
        host2.clone(),
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Fifo,
    )
    .expect("create presenter2");
    assert!(presenter2.overlay_compositor_ready());
    host2.fail_create_buffer.store(true, Ordering::Release);
    let src2 = make_src_tex(&host2, 1280, 720, Format::B8G8R8A8Unorm, true);
    presenter2.set_overlay_layers(vec![make_overlay_layer(
        12,
        12,
        120,
        32,
        [255, 0, 0, 255],
        1,
    )]);
    presenter2
        .present_texture(
            src2,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
        )
        .expect("guest present succeeds despite overlay buffer allocation error");
    assert!(!presenter2.overlay_compositor_ready());
    assert_eq!(host2.copy_texture_calls.load(Ordering::Acquire), 1);
    assert_eq!(host2.draw_calls.load(Ordering::Acquire), 0);
    host2.destroy_texture(src2);
    drop(presenter2);
    assert_eq!(host2.live_textures.load(Ordering::Acquire), 0);
    assert_eq!(host2.live_views.load(Ordering::Acquire), 0);
    assert_eq!(host2.live_buffers.load(Ordering::Acquire), 0);

    // 3) copy_buffer_to_texture recording error -> resets cmd list, clears ready flag, retries
    //    guest direct copy cleanly without failing present_texture.
    let host3 = StubSwapchainHost::new(true);
    let presenter3 = NativeSwapchainPresenter::new(
        host3.clone(),
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Fifo,
    )
    .expect("create presenter3");
    assert!(presenter3.overlay_compositor_ready());
    host3
        .fail_copy_buffer_to_texture
        .store(true, Ordering::Release);
    let src3 = make_src_tex(&host3, 1280, 720, Format::B8G8R8A8Unorm, true);
    presenter3.set_overlay_layers(vec![make_overlay_layer(
        12,
        12,
        120,
        32,
        [0, 255, 0, 255],
        1,
    )]);
    presenter3
        .present_texture(
            src3,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
        )
        .expect("guest present retries cleanly without overlays on copy error");
    assert!(!presenter3.overlay_compositor_ready());
    assert_eq!(host3.draw_calls.load(Ordering::Acquire), 0);
    host3.destroy_texture(src3);
    drop(presenter3);
    assert_eq!(host3.live_textures.load(Ordering::Acquire), 0);
    assert_eq!(host3.live_views.load(Ordering::Acquire), 0);
    assert_eq!(host3.live_buffers.load(Ordering::Acquire), 0);
}

#[test]
fn vk_overlay_compositor_blends_straight_alpha_with_zero_validation_errors() {
    use gantry_host::context::{Context, validation_errors};
    use gantry_host::vkhost::VkHost;

    let Ok(ctx) = Context::new(true, None, None) else {
        return;
    };
    let Ok(vk_host) = VkHost::new(ctx) else {
        return;
    };
    let host: Arc<dyn HostGpu> = Arc::new(vk_host);
    let val_before = validation_errors();

    let dst_w = 64u32;
    let dst_h = 64u32;
    let mut overlay = OverlayCompositorState::try_new(&host, Format::B8G8R8A8Unorm)
        .expect("create live Vulkan overlay compositor");

    // Destination BGRA8 target cleared to opaque blue (B=200, G=100, R=40, A=255).
    let dst_tex = host
        .create_texture(
            &TextureDesc::texture_2d(
                dst_w,
                dst_h,
                Format::B8G8R8A8Unorm,
                TextureUsage {
                    render_target: true,
                    copy_source: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            )
            .in_memory(MemoryClass::Device)
            .starting_in(ResourceState::Undefined),
        )
        .expect("create dst tex");
    let dst_view = host
        .create_texture_view(&TextureViewDesc::level_zero(dst_tex, Format::B8G8R8A8Unorm))
        .expect("create dst view");

    // Grow-only RGBA8 overlay texture (32x32) with a 16x16 active subrect uploaded at (0,0).
    let ov_tex = host
        .create_texture(
            &TextureDesc::texture_2d(
                32,
                32,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            )
            .in_memory(MemoryClass::Device)
            .starting_in(ResourceState::Undefined),
        )
        .expect("create ov tex");
    let ov_view = host
        .create_texture_view(&TextureViewDesc::level_zero(ov_tex, Format::R8G8B8A8Unorm))
        .expect("create ov view");
    let heap_slot = overlay.alloc_srv_slot(&host).expect("alloc srv slot");
    host.write_descriptors(overlay.srv_heap, heap_slot, &[Descriptor::Texture(ov_view)])
        .expect("write ov srv");
    host.descriptors_written(DescriptorRange {
        heap: overlay.srv_heap,
        first: heap_slot,
        count: 1,
    });

    // Straight-alpha RGBA8 overlay: R=240, G=20, B=0, A=128 (~50% red).
    let layer_w = 16u32;
    let layer_h = 16u32;
    let layer_bytes = (layer_w * layer_h * 4) as u64;
    let upload_buf = host
        .create_buffer(
            &BufferDesc::new(
                layer_bytes,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("create upload buf");
    {
        let mut pixels = Vec::with_capacity(layer_bytes as usize);
        for _ in 0..(layer_w * layer_h) {
            pixels.extend_from_slice(&[240, 20, 0, 128]);
        }
        let mut mapped = host
            .map_buffer(upload_buf, 0, layer_bytes)
            .expect("map upload");
        mapped.write(0, &pixels).expect("write upload");
        host.unmap_buffer(mapped);
    }

    let rb_bytes = (dst_w * dst_h * 4) as u64;
    let rb_buf = host
        .create_buffer(
            &BufferDesc::new(
                rb_bytes,
                BufferUsage {
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Readback),
        )
        .expect("create readback buf");

    let cmd = host
        .create_command_list(CommandListKind::Graphics)
        .expect("create cmd");
    let fence = host.create_fence(0).expect("create fence");
    let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);
    let (vp, sc) = compute_overlay_draw_rects(8, 8, layer_w, layer_h, 32, 32, dst_w, dst_h)
        .expect("overlay rects");

    host.begin_command_list(cmd).expect("begin");
    host.barriers(
        cmd,
        &[
            Barrier::texture(
                dst_tex,
                whole,
                ResourceState::Undefined,
                ResourceState::RenderTarget,
            ),
            Barrier::texture(
                ov_tex,
                whole,
                ResourceState::Undefined,
                ResourceState::CopyDest,
            ),
        ],
    )
    .expect("pre barriers");
    host.copy_buffer_to_texture(
        cmd,
        &BufferTextureCopy {
            buffer: upload_buf,
            buffer_offset: 0,
            row_pitch: layer_w * 4,
            slice_pitch: layer_w * layer_h * 4,
            texture: TextureSubresource::whole(ov_tex, TextureAspect::Color),
            extent: Extent3::texture_2d(layer_w, layer_h),
        },
    )
    .expect("upload ov");
    host.barriers(
        cmd,
        &[Barrier::texture(
            ov_tex,
            whole,
            ResourceState::CopyDest,
            ResourceState::ShaderResource,
        )],
    )
    .expect("ov shader barrier");

    // Pass 1: clear dst to opaque (R=40/255, G=100/255, B=200/255, A=1).
    let clear_colors = [ColorAttachment::clear(
        dst_view,
        [40.0 / 255.0, 100.0 / 255.0, 200.0 / 255.0, 1.0],
    )];
    host.begin_render_pass(
        cmd,
        &RenderPassDesc {
            colors: &clear_colors,
            depth: None,
            area: None,
        },
    )
    .expect("begin clear");
    host.end_render_pass(cmd).expect("end clear");

    // Pass 2: LoadOp::Load + straight-alpha overlay draw at (8..24, 8..24).
    let load_colors = [ColorAttachment::load(dst_view)];
    host.begin_render_pass(
        cmd,
        &RenderPassDesc {
            colors: &load_colors,
            depth: None,
            area: None,
        },
    )
    .expect("begin overlay load pass");
    host.bind_graphics_pipeline(cmd, overlay.pipeline)
        .expect("bind ov");
    let srv_ranges = [DescriptorRange {
        heap: overlay.srv_heap,
        first: heap_slot,
        count: 1,
    }];
    host.set_descriptor_table(cmd, DescriptorTable::new(0, &srv_ranges))
        .expect("set ov table");
    host.set_viewports(cmd, &[vp]).expect("set vp");
    host.set_scissors(cmd, &[sc]).expect("set sc");
    host.draw(cmd, DrawArgs::new(3)).expect("draw ov");
    host.end_render_pass(cmd).expect("end ov pass");

    host.barriers(
        cmd,
        &[Barrier::texture(
            dst_tex,
            whole,
            ResourceState::RenderTarget,
            ResourceState::CopySource,
        )],
    )
    .expect("to copy src");
    host.copy_texture_to_buffer(
        cmd,
        &BufferTextureCopy {
            buffer: rb_buf,
            buffer_offset: 0,
            row_pitch: dst_w * 4,
            slice_pitch: dst_w * dst_h * 4,
            texture: TextureSubresource::whole(dst_tex, TextureAspect::Color),
            extent: Extent3::texture_2d(dst_w, dst_h),
        },
    )
    .expect("readback copy");
    host.end_command_list(cmd).expect("end");
    host.submit(&SubmitDesc::new(&[cmd]).signalling(fence, 1))
        .expect("submit");
    host.wait_fence(fence, 1, Some(5_000_000_000))
        .expect("wait fence");

    let mut out = vec![0u8; rb_bytes as usize];
    {
        let mut mapped = host.map_buffer(rb_buf, 0, rb_bytes).expect("map rb");
        mapped.read(0, &mut out).expect("read rb");
        host.unmap_buffer(mapped);
    }

    // BGRA8 pixel outside overlay (2, 2): untouched clear color [B=200, G=100, R=40].
    let off_idx = ((2 * dst_w + 2) * 4) as usize;
    assert!((out[off_idx] as i32 - 200).abs() <= 1);
    assert!((out[off_idx + 1] as i32 - 100).abs() <= 1);
    assert!((out[off_idx + 2] as i32 - 40).abs() <= 1);

    // BGRA8 pixel inside overlay (12, 12): straight-alpha blend with a = 128/255:
    // R ≈ 240*(128/255) + 40*(127/255) ≈ 140
    // G ≈  20*(128/255) + 100*(127/255) ≈ 60
    // B ≈   0*(128/255) + 200*(127/255) ≈ 100
    let in_idx = ((12 * dst_w + 12) * 4) as usize;
    assert!(
        (out[in_idx] as i32 - 100).abs() <= 2,
        "blended B expected ~100, got {}",
        out[in_idx]
    );
    assert!(
        (out[in_idx + 1] as i32 - 60).abs() <= 2,
        "blended G expected ~60, got {}",
        out[in_idx + 1]
    );
    assert!(
        (out[in_idx + 2] as i32 - 140).abs() <= 2,
        "blended R expected ~140, got {}",
        out[in_idx + 2]
    );

    let _ = host.wait_idle();
    host.destroy_fence(fence);
    host.destroy_command_list(cmd);
    host.destroy_buffer(rb_buf);
    host.destroy_buffer(upload_buf);
    host.destroy_texture_view(ov_view);
    host.destroy_texture(ov_tex);
    host.destroy_texture_view(dst_view);
    host.destroy_texture(dst_tex);
    overlay.destroy(&host);

    assert_eq!(
        validation_errors(),
        val_before,
        "live Vulkan overlay compositor produced validation errors"
    );
}

#[test]
fn represent_last_frame_emits_bumped_overlay_without_touching_guest_source_and_throttles_refresh() {
    let host = StubSwapchainHost::new(true);
    let presenter = NativeSwapchainPresenter::new(
        host.clone(),
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Fifo,
    )
    .expect("create presenter");
    let src = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);
    let t0 = Instant::now();
    let ms = Duration::from_millis;

    // 1) Normal gameplay with NO staged overlays -> zero retained copy texture allocated.
    let live_before = host.live_textures.load(Ordering::Acquire);
    presenter
        .present_texture_with_barrier_flag_at(
            src,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
            t0,
        )
        .expect("present without overlays");
    assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 1);
    assert_eq!(host.live_textures.load(Ordering::Acquire), live_before);

    // 2) Stage compilation pill gen 1 -> first present refreshes retained copy from the acquired
    //    swapchain image (before overlay draws).
    host.recorded_texture_copies.lock().unwrap().clear();
    let pill_gen1 = make_overlay_layer(16, 640, 240, 64, [12, 16, 22, 208], 1);
    presenter.set_overlay_layers(vec![pill_gen1]);
    presenter
        .present_texture_with_barrier_flag_at(
            src,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
            t0 + ms(16),
        )
        .expect("present with overlay gen 1");
    let copies = host.recorded_texture_copies.lock().unwrap().clone();
    assert_eq!(
        copies.len(),
        2,
        "expected guest->swapchain and swapchain->retained"
    );
    assert_eq!(copies[0].0, src);
    let swapchain_img = copies[0].1;
    assert_eq!(copies[1].0, swapchain_img);
    let retained_tex = copies[1].1;
    assert_ne!(retained_tex, src);
    assert_ne!(retained_tex, swapchain_img);
    assert_eq!(host.copy_buffer_to_texture_calls.load(Ordering::Acquire), 1);

    // 3) Within 250 ms -> retained refresh is throttled (only 1 copy: guest->swapchain).
    host.recorded_texture_copies.lock().unwrap().clear();
    presenter
        .present_texture_with_barrier_flag_at(
            src,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
            t0 + ms(200),
        )
        .expect("throttled present");
    assert_eq!(host.recorded_texture_copies.lock().unwrap().len(), 1);

    // 4) At >= 250 ms -> retained refresh fires again (reusing the same retained texture).
    host.recorded_texture_copies.lock().unwrap().clear();
    presenter
        .present_texture_with_barrier_flag_at(
            src,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
            t0 + ms(266),
        )
        .expect("refreshed present at >= 250ms");
    let refreshed = host.recorded_texture_copies.lock().unwrap().clone();
    assert_eq!(refreshed.len(), 2);
    assert_eq!(
        refreshed[1].1, retained_tex,
        "retained texture should be reused"
    );

    // 5) Destroy the guest source texture completely to prove represent_last_frame() never touches
    //    or depends on guest-owned resources during a Present stall.
    host.destroy_texture(src);
    let presents_before = host.present_calls.load(Ordering::Acquire);
    let uploads_before = host.copy_buffer_to_texture_calls.load(Ordering::Acquire);
    let draws_before = host.draw_calls.load(Ordering::Acquire);
    host.recorded_texture_copies.lock().unwrap().clear();
    host.recorded_render_pass_loads.lock().unwrap().clear();

    let pill_gen2 = make_overlay_layer(16, 640, 240, 64, [16, 185, 129, 224], 2);
    presenter.set_overlay_layers(vec![pill_gen2]);
    let res = presenter
        .represent_last_frame()
        .expect("represent_last_frame with bumped pill generation");
    assert!(!res.out_of_date);
    assert_eq!(
        host.present_calls.load(Ordering::Acquire),
        presents_before + 1
    );
    assert_eq!(
        host.copy_buffer_to_texture_calls.load(Ordering::Acquire),
        uploads_before + 1,
        "bumped overlay generation must upload on represent_last_frame"
    );
    assert_eq!(
        host.draw_calls.load(Ordering::Acquire),
        draws_before + 1,
        "represent_last_frame must draw staged overlay layer"
    );
    assert_eq!(
        host.recorded_render_pass_loads.lock().unwrap().as_slice(),
        &[LoadOp::Load]
    );
    let rep_copies = host.recorded_texture_copies.lock().unwrap().clone();
    assert_eq!(rep_copies.len(), 1);
    assert_eq!(
        rep_copies[0].0, retained_tex,
        "represent_last_frame must copy from presenter-owned retained texture"
    );
    assert_ne!(rep_copies[0].0, src);

    // 6) Blit path refresh (>= 250 ms later) splits into Clear (guest blit) -> copy to retained ->
    //    Load (overlay draw) so the retained frame never bakes in the pill.
    let src_blit = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8Unorm, true);
    host.recorded_texture_copies.lock().unwrap().clear();
    host.recorded_render_pass_loads.lock().unwrap().clear();
    presenter
        .present_texture_with_barrier_flag_at(
            src_blit,
            1920,
            1080,
            Format::R8G8B8A8Unorm,
            ResourceState::Common,
            t0 + ms(600),
        )
        .expect("blit path retained refresh");
    assert_eq!(
        host.recorded_render_pass_loads.lock().unwrap().as_slice(),
        &[LoadOp::Clear, LoadOp::Load],
        "blit refresh must separate guest Clear pass from overlay Load pass around retained copy"
    );
    let blit_copies = host.recorded_texture_copies.lock().unwrap().clone();
    assert_eq!(blit_copies.len(), 1);
    assert_eq!(blit_copies[0].1, retained_tex);
    assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);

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
fn represent_last_frame_pre_first_frame_clears_black_and_resize_invalidates_retained_copy() {
    let host = StubSwapchainHost::new(true);
    let presenter = NativeSwapchainPresenter::new(
        host.clone(),
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Fifo,
    )
    .expect("create presenter");

    // 1) Pre-first-frame compilation backdrop: no retained frame yet -> clears swapchain image to
    //    black, uploads + draws staged overlay, and presents with zero texture copies.
    let pill_gen1 = make_overlay_layer(16, 640, 240, 64, [12, 16, 22, 208], 1);
    presenter.set_overlay_layers(vec![pill_gen1]);
    let res = presenter
        .represent_last_frame()
        .expect("pre-first-frame represent");
    assert!(!res.out_of_date);
    assert_eq!(host.present_calls.load(Ordering::Acquire), 1);
    assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 0);
    assert_eq!(host.copy_buffer_to_texture_calls.load(Ordering::Acquire), 1);
    assert_eq!(host.draw_calls.load(Ordering::Acquire), 1);
    assert_eq!(
        host.recorded_render_pass_loads.lock().unwrap().as_slice(),
        &[LoadOp::Clear]
    );

    // 2) Normal guest present captures a retained copy (allocates 1 retained texture).
    let src = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);
    let live_before_retain = host.live_textures.load(Ordering::Acquire);
    presenter
        .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
        .expect("guest present captures retained copy");
    assert_eq!(
        host.live_textures.load(Ordering::Acquire),
        live_before_retain + 1
    );

    // 3) Swapchain resize invalidates and destroys the retained copy; subsequent
    //    represent_last_frame() falls back cleanly to black clear + updated overlay draw.
    host.recorded_render_pass_loads.lock().unwrap().clear();
    let copies_before_resize = host.copy_texture_calls.load(Ordering::Acquire);
    presenter.request_resize(1920, 1080);
    let pill_gen2 = make_overlay_layer(16, 1000, 240, 64, [16, 185, 129, 224], 2);
    presenter.set_overlay_layers(vec![pill_gen2]);
    let res = presenter
        .represent_last_frame()
        .expect("represent after resize");
    assert!(!res.out_of_date);
    assert_eq!(presenter.info().width, 1920);
    assert_eq!(presenter.info().height, 1080);
    assert_eq!(
        host.live_textures.load(Ordering::Acquire),
        live_before_retain,
        "resize must destroy invalidated retained frame texture"
    );
    assert_eq!(
        host.copy_texture_calls.load(Ordering::Acquire),
        copies_before_resize,
        "post-resize represent without a new guest Present must clear instead of copying stale frame"
    );
    assert_eq!(
        host.recorded_render_pass_loads.lock().unwrap().as_slice(),
        &[LoadOp::Clear]
    );
    assert_eq!(host.copy_buffer_to_texture_calls.load(Ordering::Acquire), 2);

    // 4) OutOfDate on acquire recovers safely without poisoning subsequent presents, and
    //    minimized (0x0) returns out_of_date cleanly without wedging.
    host.next_acquire_out_of_date.store(true, Ordering::Release);
    let res = presenter
        .represent_last_frame()
        .expect("represent recovers from OutOfDate");
    assert!(!res.out_of_date);

    presenter.request_resize(0, 0);
    let min_res = presenter
        .represent_last_frame()
        .expect("represent while minimized");
    assert!(min_res.out_of_date);

    presenter.request_resize(1280, 720);
    let restored = presenter
        .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
        .expect("normal guest present succeeds after represent + minimize");
    assert!(!restored.out_of_date);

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
fn vk_mesh_overlay_compositor_blends_premultiplied_alpha_with_zero_validation_errors() {
    use gantry_host::context::{Context, validation_errors};
    use gantry_host::vkhost::VkHost;
    use gantry_host_api::command::{
        DrawIndexedArgs, IndexBufferView, IndexFormat, Offset3, RootConstants, VertexBufferView,
        Viewport,
    };

    use super::super::OverlayVertex;
    use super::super::mesh_overlay::OverlayMeshCompositorState;

    let Ok(ctx) = Context::new(true, None, None) else {
        return;
    };
    let Ok(vk_host) = VkHost::new(ctx) else {
        return;
    };
    let host: Arc<dyn HostGpu> = Arc::new(vk_host);
    let val_before = validation_errors();

    let dst_w = 64u32;
    let dst_h = 64u32;
    let mut mesh = OverlayMeshCompositorState::try_new(&host, Format::B8G8R8A8Unorm)
        .expect("create live Vulkan mesh overlay compositor");

    // Destination BGRA8 target cleared to opaque (R=40, G=100, B=200, A=255).
    let dst_tex = host
        .create_texture(
            &TextureDesc::texture_2d(
                dst_w,
                dst_h,
                Format::B8G8R8A8Unorm,
                TextureUsage {
                    render_target: true,
                    copy_source: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            )
            .in_memory(MemoryClass::Device)
            .starting_in(ResourceState::Undefined),
        )
        .expect("create dst tex");
    let dst_view = host
        .create_texture_view(&TextureViewDesc::level_zero(dst_tex, Format::B8G8R8A8Unorm))
        .expect("create dst view");

    // 16x16 RGBA8 atlas: initialized transparent (0,0,0,0), then patched at (4..12, 4..12)
    // with opaque white (255,255,255,255) to test sub-rect uploads + premultiplied blending.
    let atlas_tex = host
        .create_texture(
            &TextureDesc::texture_2d(
                16,
                16,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    sampled: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            )
            .in_memory(MemoryClass::Device)
            .starting_in(ResourceState::Undefined),
        )
        .expect("create atlas tex");
    let atlas_view = host
        .create_texture_view(&TextureViewDesc::level_zero(
            atlas_tex,
            Format::R8G8B8A8Unorm,
        ))
        .expect("create atlas view");
    let heap_slot = mesh.alloc_srv_slot(&host).expect("alloc srv slot");
    host.write_descriptors(mesh.srv_heap, heap_slot, &[Descriptor::Texture(atlas_view)])
        .expect("write atlas srv");
    host.descriptors_written(DescriptorRange {
        heap: mesh.srv_heap,
        first: heap_slot,
        count: 1,
    });

    let full_bytes = (16 * 16 * 4) as u64;
    let sub_offset = 1024u64;
    let sub_bytes = (8 * 8 * 4) as u64;
    let upload_buf = host
        .create_buffer(
            &BufferDesc::new(
                sub_offset + sub_bytes,
                BufferUsage {
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("create atlas upload buf");
    {
        let zeros = vec![0u8; full_bytes as usize];
        let whites = vec![255u8; sub_bytes as usize];
        let mut mapped = host
            .map_buffer(upload_buf, 0, sub_offset + sub_bytes)
            .expect("map upload");
        mapped.write(0, &zeros).expect("write full atlas");
        mapped.write(sub_offset, &whites).expect("write subrect");
        host.unmap_buffer(mapped);
    }

    // Quad covering (8..24, 8..24) with premultiplied sRGBA8 vertex color [120, 10, 0, 128].
    // Inside the patched white center (12..20, 12..20), premultiplied blend yields:
    //   R ≈ 120 + 40*(127/255) ≈ 140
    //   G ≈  10 + 100*(127/255) ≈ 60
    //   B ≈   0 + 200*(127/255) ≈ 100
    let col = [120u8, 10, 0, 128];
    let verts = [
        OverlayVertex {
            pos: [8.0, 8.0],
            uv: [0.0, 0.0],
            color: col,
        },
        OverlayVertex {
            pos: [24.0, 8.0],
            uv: [1.0, 0.0],
            color: col,
        },
        OverlayVertex {
            pos: [24.0, 24.0],
            uv: [1.0, 1.0],
            color: col,
        },
        OverlayVertex {
            pos: [8.0, 24.0],
            uv: [0.0, 1.0],
            color: col,
        },
    ];
    let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let v_bytes = std::mem::size_of_val(&verts) as u64;
    let i_bytes = std::mem::size_of_val(&indices) as u64;
    let geom_buf = host
        .create_buffer(
            &BufferDesc::new(
                v_bytes + i_bytes,
                BufferUsage {
                    vertex: true,
                    index: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("create geom buf");
    {
        let mut mapped = host
            .map_buffer(geom_buf, 0, v_bytes + i_bytes)
            .expect("map geom");
        // SAFETY: `OverlayVertex` and `u32` are plain POD with no uninitialized padding.
        let vb_slice =
            unsafe { std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), v_bytes as usize) };
        let ib_slice =
            unsafe { std::slice::from_raw_parts(indices.as_ptr().cast::<u8>(), i_bytes as usize) };
        mapped.write(0, vb_slice).expect("write vb");
        mapped.write(v_bytes, ib_slice).expect("write ib");
        host.unmap_buffer(mapped);
    }

    let rb_bytes = (dst_w * dst_h * 4) as u64;
    let rb_buf = host
        .create_buffer(
            &BufferDesc::new(
                rb_bytes,
                BufferUsage {
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Readback),
        )
        .expect("create readback buf");

    let cmd = host
        .create_command_list(CommandListKind::Graphics)
        .expect("create cmd");
    let fence = host.create_fence(0).expect("create fence");
    let whole = SubresourceRange::whole(TextureAspect::Color, 1, 1);

    host.begin_command_list(cmd).expect("begin");
    host.barriers(
        cmd,
        &[
            Barrier::texture(
                dst_tex,
                whole,
                ResourceState::Undefined,
                ResourceState::RenderTarget,
            ),
            Barrier::texture(
                atlas_tex,
                whole,
                ResourceState::Undefined,
                ResourceState::CopyDest,
            ),
        ],
    )
    .expect("pre barriers");
    host.copy_buffer_to_texture(
        cmd,
        &BufferTextureCopy {
            buffer: upload_buf,
            buffer_offset: 0,
            row_pitch: 16 * 4,
            slice_pitch: 16 * 16 * 4,
            texture: TextureSubresource::whole(atlas_tex, TextureAspect::Color),
            extent: Extent3::texture_2d(16, 16),
        },
    )
    .expect("upload full atlas");
    if host.features().global_barriers {
        use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
        host.global_barriers(
            cmd,
            &[GlobalBarrier::new(
                SyncStages::COPY,
                MemoryAccess::COPY_WRITE,
                SyncStages::COPY,
                MemoryAccess::COPY_WRITE,
            )],
        )
        .expect("copy waw barrier");
    } else {
        host.barriers(
            cmd,
            &[Barrier::texture(
                atlas_tex,
                whole,
                ResourceState::CopyDest,
                ResourceState::CopyDest,
            )],
        )
        .expect("copy waw texture barrier");
    }
    host.copy_buffer_to_texture(
        cmd,
        &BufferTextureCopy {
            buffer: upload_buf,
            buffer_offset: sub_offset,
            row_pitch: 8 * 4,
            slice_pitch: 8 * 8 * 4,
            texture: TextureSubresource::whole(atlas_tex, TextureAspect::Color)
                .at(Offset3::new(4, 4, 0)),
            extent: Extent3::texture_2d(8, 8),
        },
    )
    .expect("upload subrect");
    host.barriers(
        cmd,
        &[Barrier::texture(
            atlas_tex,
            whole,
            ResourceState::CopyDest,
            ResourceState::ShaderResource,
        )],
    )
    .expect("atlas shader barrier");

    // Pass 1: clear dst to opaque (R=40/255, G=100/255, B=200/255, A=1).
    let clear_colors = [ColorAttachment::clear(
        dst_view,
        [40.0 / 255.0, 100.0 / 255.0, 200.0 / 255.0, 1.0],
    )];
    host.begin_render_pass(
        cmd,
        &RenderPassDesc {
            colors: &clear_colors,
            depth: None,
            area: None,
        },
    )
    .expect("begin clear");
    host.end_render_pass(cmd).expect("end clear");

    if host.features().global_barriers {
        use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
        host.global_barriers(
            cmd,
            &[GlobalBarrier::new(
                SyncStages::RENDER_TARGET,
                MemoryAccess::RENDER_TARGET_WRITE,
                SyncStages::RENDER_TARGET,
                MemoryAccess::RENDER_TARGET_READ | MemoryAccess::RENDER_TARGET_WRITE,
            )],
        )
        .expect("rt global barrier");
    }

    // Pass 2: LoadOp::Load + indexed-mesh premultiplied overlay draw.
    let load_colors = [ColorAttachment::load(dst_view)];
    host.begin_render_pass(
        cmd,
        &RenderPassDesc {
            colors: &load_colors,
            depth: None,
            area: None,
        },
    )
    .expect("begin overlay load pass");
    host.bind_graphics_pipeline(cmd, mesh.pipeline)
        .expect("bind mesh ov");
    host.set_viewports(
        cmd,
        &[Viewport {
            x: 0.0,
            y: 0.0,
            width: dst_w as f32,
            height: dst_h as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }],
    )
    .expect("set vp");
    let pc = [
        (2.0f32 / dst_w as f32).to_bits(),
        (2.0f32 / dst_h as f32).to_bits(),
        0,
        0,
    ];
    host.set_root_constants(cmd, RootConstants::new(0, &pc))
        .expect("set root constants");
    host.set_vertex_buffers(
        cmd,
        0,
        &[VertexBufferView {
            buffer: geom_buf,
            offset: 0,
            stride: std::mem::size_of::<OverlayVertex>() as u32,
            size: v_bytes,
        }],
    )
    .expect("set vb");
    host.set_index_buffer(
        cmd,
        IndexBufferView {
            buffer: geom_buf,
            offset: v_bytes,
            size: i_bytes,
            format: IndexFormat::Uint32,
        },
    )
    .expect("set ib");
    let srv_ranges = [DescriptorRange {
        heap: mesh.srv_heap,
        first: heap_slot,
        count: 1,
    }];
    host.set_descriptor_table(cmd, DescriptorTable::new(1, &srv_ranges))
        .expect("set srv table");
    host.set_scissors(
        cmd,
        &[ScissorRect {
            x: 0,
            y: 0,
            width: dst_w,
            height: dst_h,
        }],
    )
    .expect("set scissor");
    host.draw_indexed(
        cmd,
        DrawIndexedArgs {
            index_count: 6,
            instance_count: 1,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        },
    )
    .expect("draw indexed mesh ov");
    host.end_render_pass(cmd).expect("end overlay pass");

    host.barriers(
        cmd,
        &[Barrier::texture(
            dst_tex,
            whole,
            ResourceState::RenderTarget,
            ResourceState::CopySource,
        )],
    )
    .expect("to copy src");
    host.copy_texture_to_buffer(
        cmd,
        &BufferTextureCopy {
            buffer: rb_buf,
            buffer_offset: 0,
            row_pitch: dst_w * 4,
            slice_pitch: dst_w * dst_h * 4,
            texture: TextureSubresource::whole(dst_tex, TextureAspect::Color),
            extent: Extent3::texture_2d(dst_w, dst_h),
        },
    )
    .expect("readback");
    host.end_command_list(cmd).expect("end");
    host.submit(&SubmitDesc::new(&[cmd]).signalling(fence, 1))
        .expect("submit");
    host.wait_fence(fence, 1, Some(5_000_000_000))
        .expect("wait fence");

    let mut out = vec![0u8; rb_bytes as usize];
    {
        let mut mapped = host.map_buffer(rb_buf, 0, rb_bytes).expect("map rb");
        mapped.read(0, &mut out).expect("read rb");
        host.unmap_buffer(mapped);
    }

    // Outside quad (2, 2): untouched clear color [B=200, G=100, R=40].
    let off_idx = ((2 * dst_w + 2) * 4) as usize;
    assert!((out[off_idx] as i32 - 200).abs() <= 1);
    assert!((out[off_idx + 1] as i32 - 100).abs() <= 1);
    assert!((out[off_idx + 2] as i32 - 40).abs() <= 1);

    // Inside quad but outside white subrect (9, 9): transparent atlas texel -> untouched clear.
    let trans_idx = ((9 * dst_w + 9) * 4) as usize;
    assert!((out[trans_idx] as i32 - 200).abs() <= 1);
    assert!((out[trans_idx + 1] as i32 - 100).abs() <= 1);
    assert!((out[trans_idx + 2] as i32 - 40).abs() <= 1);

    // Inside patched white center (16, 16): premultiplied over -> [B≈100, G≈60, R≈140].
    let in_idx = ((16 * dst_w + 16) * 4) as usize;
    assert!(
        (out[in_idx] as i32 - 100).abs() <= 2,
        "premultiplied B expected ~100, got {}",
        out[in_idx]
    );
    assert!(
        (out[in_idx + 1] as i32 - 60).abs() <= 2,
        "premultiplied G expected ~60, got {}",
        out[in_idx + 1]
    );
    assert!(
        (out[in_idx + 2] as i32 - 140).abs() <= 2,
        "premultiplied R expected ~140, got {}",
        out[in_idx + 2]
    );

    let _ = host.wait_idle();
    host.destroy_fence(fence);
    host.destroy_command_list(cmd);
    host.destroy_buffer(rb_buf);
    host.destroy_buffer(geom_buf);
    host.destroy_buffer(upload_buf);
    host.destroy_texture_view(atlas_view);
    host.destroy_texture(atlas_tex);
    host.destroy_texture_view(dst_view);
    host.destroy_texture(dst_tex);
    mesh.destroy(&host);

    assert_eq!(
        validation_errors(),
        val_before,
        "live Vulkan mesh overlay compositor produced validation errors"
    );
}
