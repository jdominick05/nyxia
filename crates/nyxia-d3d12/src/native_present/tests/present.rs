use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use gantry_host_api::resource::{Format, MemoryClass, ResourceState};
use gantry_host_api::swapchain::{PresentMode, SurfaceTarget};
use gantry_host_api::{GpuError, HostGpu};

use super::super::swapchain::{AcquiredCmdSlot, PresenterCmdRing};
use super::super::{
    MAX_CACHED_SRC_VIEWS, NativeSwapchainPresenter, compute_letterbox_viewport,
    timestamp_delta_to_ms,
};
use super::harness::{RecordedQueryOp, StubSwapchainHost, make_src_tex};

#[test]
fn letterbox_viewport_aspect_ratios_and_zero_dims() {
    assert_eq!(compute_letterbox_viewport(0, 1080, 1920, 1080), None);
    assert_eq!(compute_letterbox_viewport(1920, 0, 1920, 1080), None);
    assert_eq!(compute_letterbox_viewport(1920, 1080, 0, 1080), None);
    assert_eq!(compute_letterbox_viewport(1920, 1080, 1920, 0), None);

    // 4K -> 1440p exact 16:9 fit.
    let vp = compute_letterbox_viewport(3840, 2160, 2560, 1440).unwrap();
    assert!((vp.x - 0.0).abs() < 1e-3);
    assert!((vp.y - 0.0).abs() < 1e-3);
    assert!((vp.width - 2560.0).abs() < 1e-3);
    assert!((vp.height - 1440.0).abs() < 1e-3);

    // 4K (16:9) -> ultrawide 3440x1440 (pillarbox left & right).
    let vp = compute_letterbox_viewport(3840, 2160, 3440, 1440).unwrap();
    assert!((vp.y - 0.0).abs() < 1e-3);
    assert!((vp.height - 1440.0).abs() < 1e-3);
    assert!((vp.width - 2560.0).abs() < 1.0);
    assert!((vp.x - 440.0).abs() < 1.0);

    // 4K (16:9) -> 4:3 1024x768 (letterbox top & bottom).
    let vp = compute_letterbox_viewport(3840, 2160, 1024, 768).unwrap();
    assert!((vp.x - 0.0).abs() < 1e-3);
    assert!((vp.width - 1024.0).abs() < 1e-3);
    assert!((vp.height - 576.0).abs() < 1e-2);
    assert!((vp.y - 96.0).abs() < 1e-2);

    // 16:9 -> tall 900x1600 (letterbox top & bottom).
    let vp = compute_letterbox_viewport(1920, 1080, 900, 1600).unwrap();
    assert!((vp.x - 0.0).abs() < 1e-3);
    assert!((vp.width - 900.0).abs() < 1e-3);
    assert!((vp.height - 506.25).abs() < 1e-2);
    assert!((vp.y - 546.875).abs() < 1e-2);
}

#[test]
fn fails_closed_without_single_plane_swapchain_feature() {
    let host = StubSwapchainHost::new(false);
    let res = NativeSwapchainPresenter::new(
        host,
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Fifo,
    );
    assert!(matches!(
        res,
        Err(GpuError::Unsupported("single_plane_swapchain"))
    ));
}

#[test]
fn zero_readback_direct_copy_and_blit_and_clean_drop() {
    let host = StubSwapchainHost::new(true);
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let presenter = NativeSwapchainPresenter::new(
        host_dyn,
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Mailbox,
    )
    .expect("create presenter");

    // 1:1 matching extent + format -> direct copy fast path.
    let src_exact = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);
    let res = presenter
        .present_texture(
            src_exact,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
        )
        .expect("direct copy present");
    assert!(!res.out_of_date);
    assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 1);
    assert_eq!(host.draw_calls.load(Ordering::Acquire), 0);
    assert_eq!(host.map_calls.load(Ordering::Acquire), 0);
    assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), 0);
    assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);

    // Scaled / format-converted 4K RGBA8 -> 720p BGRA8 -> fullscreen blit shader path.
    let src_4k = make_src_tex(&host, 3840, 2160, Format::R8G8B8A8Unorm, true);
    for _ in 0..3 {
        let res = presenter
            .present_texture(
                src_4k,
                3840,
                2160,
                Format::R8G8B8A8Unorm,
                ResourceState::Common,
            )
            .expect("blit present");
        assert!(!res.out_of_date);
    }
    assert_eq!(host.draw_calls.load(Ordering::Acquire), 3);
    assert_eq!(host.map_calls.load(Ordering::Acquire), 0);
    assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), 0);
    assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);

    // Non-sampled RT-only texture at different resolution -> GPU staging copy + blit draw.
    let src_rt_only = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8Unorm, false);
    let res = presenter
        .present_texture(
            src_rt_only,
            1920,
            1080,
            Format::R8G8B8A8Unorm,
            ResourceState::RenderTarget,
        )
        .expect("staging blit present");
    assert!(!res.out_of_date);
    assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 2);
    assert_eq!(host.draw_calls.load(Ordering::Acquire), 4);
    assert_eq!(host.map_calls.load(Ordering::Acquire), 0);
    assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), 0);

    host.destroy_texture(src_exact);
    host.destroy_texture(src_4k);
    host.destroy_texture(src_rt_only);
    drop(presenter);

    // Zero leaked host handles after Drop.
    assert_eq!(host.live_swapchains.load(Ordering::Acquire), 0);
    assert_eq!(host.live_cmd_lists.load(Ordering::Acquire), 0);
    assert_eq!(host.live_pipelines.load(Ordering::Acquire), 0);
    assert_eq!(host.live_root_sigs.load(Ordering::Acquire), 0);
    assert_eq!(host.live_heaps.load(Ordering::Acquire), 0);
    assert_eq!(host.live_views.load(Ordering::Acquire), 0);
    assert_eq!(host.live_textures.load(Ordering::Acquire), 0);
    assert_eq!(host.destroy_swapchain_calls.load(Ordering::Acquire), 1);
}

#[test]
fn resize_and_out_of_date_recovery_and_minimize() {
    let host = StubSwapchainHost::new(true);
    let presenter = NativeSwapchainPresenter::new(
        host.clone(),
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Fifo,
    )
    .expect("create presenter");
    let src = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8Unorm, true);

    // Explicit resize before next present.
    presenter.request_resize(2560, 1440);
    let res = presenter
        .present_texture(
            src,
            1920,
            1080,
            Format::R8G8B8A8Unorm,
            ResourceState::Common,
        )
        .expect("present after resize");
    assert!(!res.out_of_date);
    assert_eq!(presenter.info().width, 2560);
    assert_eq!(presenter.info().height, 1440);
    assert_eq!(presenter.info().generation, 1);

    // Minimize (0x0) returns out_of_date without acquiring or stalling.
    let acq_before = host.acquire_calls.load(Ordering::Acquire);
    presenter.request_resize(0, 0);
    let res = presenter
        .present_texture(
            src,
            1920,
            1080,
            Format::R8G8B8A8Unorm,
            ResourceState::Common,
        )
        .expect("present while minimized");
    assert!(res.out_of_date);
    assert_eq!(host.acquire_calls.load(Ordering::Acquire), acq_before);

    // Restore from minimize.
    presenter.request_resize(1920, 1080);
    let res = presenter
        .present_texture(
            src,
            1920,
            1080,
            Format::R8G8B8A8Unorm,
            ResourceState::Common,
        )
        .expect("present after restore");
    assert!(!res.out_of_date);
    assert_eq!(presenter.info().width, 1920);
    assert_eq!(presenter.info().height, 1080);

    // OutOfDate on acquire recovers transparently in one retry.
    host.next_acquire_out_of_date.store(true, Ordering::Release);
    let res = presenter
        .present_texture(
            src,
            1920,
            1080,
            Format::R8G8B8A8Unorm,
            ResourceState::Common,
        )
        .expect("out_of_date recovery");
    assert!(!res.out_of_date);
    assert_eq!(host.map_calls.load(Ordering::Acquire), 0);

    // Suboptimal on present schedules resize on the next frame.
    let resizes_before = host.resize_calls.load(Ordering::Acquire);
    host.next_present_suboptimal.store(true, Ordering::Release);
    let res = presenter
        .present_texture(
            src,
            1920,
            1080,
            Format::R8G8B8A8Unorm,
            ResourceState::Common,
        )
        .expect("suboptimal present");
    assert!(res.suboptimal);
    presenter
        .present_texture(
            src,
            1920,
            1080,
            Format::R8G8B8A8Unorm,
            ResourceState::Common,
        )
        .expect("present after suboptimal");
    assert!(host.resize_calls.load(Ordering::Acquire) > resizes_before);

    host.destroy_texture(src);
    drop(presenter);
    assert_eq!(host.live_textures.load(Ordering::Acquire), 0);
    assert_eq!(host.live_views.load(Ordering::Acquire), 0);
}

#[test]
fn frame_sink_and_queue_present_with_native_presenter_zero_readback_and_opt_in_dump() {
    use crate::com::ComImpl;
    use crate::device::{DeviceOrigin, create_device_with_callbacks_and_origin};
    use crate::dxgi::{DXGI_SWAP_CHAIN_DESC1, FrameSink, create_dxgi_factory4};
    use crate::queue::CommandQueueState;
    use crate::resource::{ResourceHandle, UploadTracker, new_resource};
    use crate::types::{
        D3D12_COMMAND_QUEUE_DESC, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
        D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    };

    let host = StubSwapchainHost::new(true);
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let presenter = Arc::new(
        NativeSwapchainPresenter::new(
            Arc::clone(&host_dyn),
            SurfaceTarget::win32(0x1000, 0x2000),
            1280,
            720,
            PresentMode::Fifo,
        )
        .expect("create presenter"),
    );

    let sink = Arc::new(FrameSink::new());
    sink.set_native_presenter(Some(Arc::clone(&presenter)));

    // 1) CommandQueueState::present_resource with needs_readback() == false -> 0 map_buffer/wait_fence.
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host_dyn),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Windows,
    );
    let mut q_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    let q_desc = D3D12_COMMAND_QUEUE_DESC::default();
    let hr = unsafe {
        ((*dev.vtbl).create_command_queue)(
            dev.as_void_ptr(),
            &q_desc,
            &crate::com::IID_ID3D12COMMAND_QUEUE,
            &mut q_ptr,
        )
    };
    assert_eq!(hr, crate::com::S_OK);
    let queue = unsafe {
        crate::com::ComPtr::<crate::queue::ID3D12CommandQueue>::from_raw_owned(
            q_ptr.cast::<crate::queue::ID3D12CommandQueue>(),
        )
    };
    let queue_state: &CommandQueueState = &queue.state;
    queue_state.set_frame_sink(Some(Arc::clone(&sink)));

    let tex_id = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8Unorm, true);
    let tracker = Arc::new(UploadTracker::default());
    let res = new_resource(
        Arc::clone(&host_dyn),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            1920,
            1080,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        &tracker,
    );

    assert_eq!(queue_state.present_resource(&res), crate::com::S_OK);
    assert_eq!(host.present_calls.load(Ordering::Acquire), 1);
    assert_eq!(host.draw_calls.load(Ordering::Acquire), 1);
    assert_eq!(host.map_calls.load(Ordering::Acquire), 0);
    assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), 0);
    assert_eq!(sink.frame_count(), 1);
    assert!(sink.latest_frame().is_none());

    // 2) One-shot readback demand (FIRST_FRAME) runs alongside native present.
    let sink_dump = Arc::new(FrameSink::new());
    sink_dump.set_native_presenter(Some(Arc::clone(&presenter)));
    sink_dump.enable_first_frame_capture();
    queue_state.set_frame_sink(Some(Arc::clone(&sink_dump)));
    assert_eq!(queue_state.present_resource(&res), crate::com::S_OK);
    assert_eq!(host.present_calls.load(Ordering::Acquire), 2);
    assert_eq!(host.map_calls.load(Ordering::Acquire), 1);
    assert!(sink_dump.first_frame().is_some());

    // 3) IDXGISwapChain3::Present with needs_readback() == false -> native present, 0 readback.
    let factory = create_dxgi_factory4(Arc::clone(&host_dyn), Arc::clone(&sink), 0);
    let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
        width: 1280,
        height: 720,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        buffer_count: 2,
        ..Default::default()
    };
    let mut sc_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*factory.vtbl).create_swap_chain_for_hwnd)(
            factory.as_void_ptr(),
            queue.as_void_ptr(),
            std::ptr::null_mut(),
            &sc_desc,
            std::ptr::null(),
            std::ptr::null_mut(),
            &mut sc_ptr,
        )
    };
    assert_eq!(hr, crate::com::S_OK);
    let sc = unsafe {
        crate::com::ComPtr::<crate::dxgi::IDXGISwapChain3>::from_raw_owned(
            sc_ptr.cast::<crate::dxgi::IDXGISwapChain3>(),
        )
    };
    let maps_before = host.map_calls.load(Ordering::Acquire);
    let waits_before = host.wait_fence_calls.load(Ordering::Acquire);
    let presents_before = host.present_calls.load(Ordering::Acquire);
    let hr = unsafe { ((*sc.vtbl).present)(sc.as_void_ptr(), 0, 0) };
    assert_eq!(hr, crate::com::S_OK);
    assert_eq!(
        host.present_calls.load(Ordering::Acquire),
        presents_before + 1
    );
    assert_eq!(host.map_calls.load(Ordering::Acquire), maps_before);
    assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), waits_before);

    // 4) IDXGISwapChain3::Present with opt-in FIRST_FRAME capture runs native present + readback.
    let sink_dump2 = Arc::new(FrameSink::new());
    sink_dump2.set_native_presenter(Some(Arc::clone(&presenter)));
    sink_dump2.enable_first_frame_capture();
    let factory_dump = create_dxgi_factory4(Arc::clone(&host_dyn), Arc::clone(&sink_dump2), 0);
    let mut sc_dump_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*factory_dump.vtbl).create_swap_chain_for_hwnd)(
            factory_dump.as_void_ptr(),
            queue.as_void_ptr(),
            std::ptr::null_mut(),
            &sc_desc,
            std::ptr::null(),
            std::ptr::null_mut(),
            &mut sc_dump_ptr,
        )
    };
    assert_eq!(hr, crate::com::S_OK);
    let sc_dump = unsafe {
        crate::com::ComPtr::<crate::dxgi::IDXGISwapChain3>::from_raw_owned(
            sc_dump_ptr.cast::<crate::dxgi::IDXGISwapChain3>(),
        )
    };
    let presents_before = host.present_calls.load(Ordering::Acquire);
    let hr = unsafe { ((*sc_dump.vtbl).present)(sc_dump.as_void_ptr(), 0, 0) };
    assert_eq!(hr, crate::com::S_OK);
    assert_eq!(
        host.present_calls.load(Ordering::Acquire),
        presents_before + 1
    );
    assert_eq!(host.map_calls.load(Ordering::Acquire), maps_before + 1);
    assert!(sink_dump2.first_frame().is_some());

    let _ = <crate::queue::CommandQueueState as ComImpl>::IIDS;
    drop(sc_dump);
    drop(factory_dump);
    drop(sc);
    drop(factory);
    drop(res);
    drop(queue);
    drop(dev);
    drop(sink_dump2);
    drop(sink_dump);
    drop(sink);
    drop(presenter);
    assert_eq!(host.live_swapchains.load(Ordering::Acquire), 0);
}

#[test]
fn srgb_sources_use_linear_unorm_partner_on_blit_and_staging_paths() {
    let host = StubSwapchainHost::new(true);
    let presenter = NativeSwapchainPresenter::new(
        host.clone(),
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Fifo,
    )
    .expect("create presenter");

    // 1) 1:1 B8G8R8A8UnormSrgb -> B8G8R8A8Unorm uses byte-preserving direct copy.
    let src_bgra_srgb_1to1 = make_src_tex(&host, 1280, 720, Format::B8G8R8A8UnormSrgb, true);
    let res = presenter
        .present_texture(
            src_bgra_srgb_1to1,
            1280,
            720,
            Format::B8G8R8A8UnormSrgb,
            ResourceState::Common,
        )
        .expect("1:1 bgra srgb present");
    assert!(!res.out_of_date);
    assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 1);
    assert_eq!(host.draw_calls.load(Ordering::Acquire), 0);

    // 2) Scaled sampled R8G8B8A8UnormSrgb creates a linear R8G8B8A8Unorm view.
    host.created_view_formats
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clear();
    let src_rgba_srgb = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8UnormSrgb, true);
    presenter
        .present_texture(
            src_rgba_srgb,
            1920,
            1080,
            Format::R8G8B8A8UnormSrgb,
            ResourceState::Common,
        )
        .expect("sampled rgba srgb blit");
    let view_fmts = host
        .created_view_formats
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    assert!(view_fmts.contains(&Format::R8G8B8A8Unorm));
    assert!(!view_fmts.contains(&Format::R8G8B8A8UnormSrgb));

    // 3) Sampled sRGB when host forbids sRGB->linear view reinterpretation falls back to a
    // linear UNORM staging texture copy.
    host.reject_srgb_reinterpret_view
        .store(true, Ordering::Release);
    let src_bgra_srgb_scaled = make_src_tex(&host, 2560, 1440, Format::B8G8R8A8UnormSrgb, true);
    host.created_texture_formats
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clear();
    presenter
        .present_texture(
            src_bgra_srgb_scaled,
            2560,
            1440,
            Format::B8G8R8A8UnormSrgb,
            ResourceState::Common,
        )
        .expect("fallback staging bgra srgb blit");
    let tex_fmts = host
        .created_texture_formats
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    assert_eq!(tex_fmts, vec![Format::B8G8R8A8Unorm]);
    assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 2);

    // 4) Non-sampled RT-only R8G8B8A8UnormSrgb stages into R8G8B8A8Unorm.
    let src_rt_srgb = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8UnormSrgb, false);
    host.created_texture_formats
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clear();
    presenter
        .present_texture(
            src_rt_srgb,
            1920,
            1080,
            Format::R8G8B8A8UnormSrgb,
            ResourceState::RenderTarget,
        )
        .expect("non-sampled srgb staging blit");
    let tex_fmts = host
        .created_texture_formats
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    assert_eq!(tex_fmts, vec![Format::R8G8B8A8Unorm]);

    host.destroy_texture(src_bgra_srgb_1to1);
    host.destroy_texture(src_rgba_srgb);
    host.destroy_texture(src_bgra_srgb_scaled);
    host.destroy_texture(src_rt_srgb);
    drop(presenter);
    assert_eq!(host.live_textures.load(Ordering::Acquire), 0);
    assert_eq!(host.live_views.load(Ordering::Acquire), 0);
}

#[test]
fn failed_present_and_failed_eviction_recover_without_wedge_or_slot_collision() {
    let host = StubSwapchainHost::new(true);
    let presenter = NativeSwapchainPresenter::new(
        host.clone(),
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Fifo,
    )
    .expect("create presenter");

    // Fill all MAX_CACHED_SRC_VIEWS slots with distinct textures.
    let mut sources = Vec::new();
    for _ in 0..(MAX_CACHED_SRC_VIEWS + 2) {
        sources.push(make_src_tex(&host, 1920, 1080, Format::R8G8B8A8Unorm, true));
    }
    for &src in &sources[..MAX_CACHED_SRC_VIEWS] {
        presenter
            .present_texture(
                src,
                1920,
                1080,
                Format::R8G8B8A8Unorm,
                ResourceState::Common,
            )
            .expect("fill cache slot");
    }

    // Inject a failed create_texture_view during eviction; cache must stay intact with unique slots.
    host.fail_next_view_create.store(true, Ordering::Release);
    let err = presenter.present_texture(
        sources[MAX_CACHED_SRC_VIEWS],
        1920,
        1080,
        Format::R8G8B8A8Unorm,
        ResourceState::Common,
    );
    assert!(err.is_err());

    // Subsequent eviction + insert must succeed with all heap_slot values strictly unique.
    presenter
        .present_texture(
            sources[MAX_CACHED_SRC_VIEWS],
            1920,
            1080,
            Format::R8G8B8A8Unorm,
            ResourceState::Common,
        )
        .expect("eviction retry succeeds");
    presenter
        .present_texture(
            sources[MAX_CACHED_SRC_VIEWS + 1],
            1920,
            1080,
            Format::R8G8B8A8Unorm,
            ResourceState::Common,
        )
        .expect("second eviction succeeds");
    {
        let inner = presenter.inner.lock().unwrap_or_else(|p| p.into_inner());
        let blit = inner.blit.as_ref().expect("blit initialized");
        assert_eq!(blit.src_views.len(), MAX_CACHED_SRC_VIEWS);
        let mut slots: Vec<u32> = blit.src_views.iter().map(|e| e.heap_slot).collect();
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots.len(), MAX_CACHED_SRC_VIEWS);
    }

    // Inject a failed host.present leaving the image acquired; next call must resize & recover.
    let resizes_before = host.resize_calls.load(Ordering::Acquire);
    host.next_present_error.store(true, Ordering::Release);
    let err = presenter.present_texture(
        sources[0],
        1920,
        1080,
        Format::R8G8B8A8Unorm,
        ResourceState::Common,
    );
    assert!(err.is_err());
    let res = presenter
        .present_texture(
            sources[0],
            1920,
            1080,
            Format::R8G8B8A8Unorm,
            ResourceState::Common,
        )
        .expect("recover after failed present");
    assert!(!res.out_of_date);
    assert!(host.resize_calls.load(Ordering::Acquire) > resizes_before);

    for src in sources {
        host.destroy_texture(src);
    }
    drop(presenter);
    assert_eq!(host.live_textures.load(Ordering::Acquire), 0);
    assert_eq!(host.live_views.load(Ordering::Acquire), 0);
}

#[test]
fn presenter_cmd_ring_is_retirement_gated_with_overflow_fallback() {
    let manual = StubSwapchainHost::new(true);
    *manual.manual_fences.lock().unwrap() = Some(HashMap::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&manual) as Arc<dyn HostGpu>;
    let mut ring = PresenterCmdRing::new(&host).expect("create 3-slot presenter ring");
    assert_eq!(manual.live_cmd_lists.load(Ordering::Acquire), 3);
    assert_eq!(manual.live_fences.load(Ordering::Acquire), 3);

    // Acquire and submit all 3 ring slots without completing their fences.
    let mut submitted_cmds = Vec::new();
    let mut submitted_fences = Vec::new();
    for i in 0..3 {
        let slot = ring.acquire(&host).expect("acquire ring slot");
        assert!(matches!(slot, AcquiredCmdSlot::Ring { index, .. } if index == i));
        submitted_cmds.push(slot.cmd_list());
        submitted_fences.push((slot.fence(), slot.signal_value()));
        ring.commit(slot);
    }

    // 4th acquire while all 3 fences are incomplete falls back to a fresh overflow slot.
    let overflow = ring.acquire(&host).expect("acquire overflow slot");
    assert!(matches!(overflow, AcquiredCmdSlot::Overflow { .. }));
    assert!(!submitted_cmds.contains(&overflow.cmd_list()));
    let ov_fence = (overflow.fence(), overflow.signal_value());
    ring.commit(overflow);
    assert_eq!(manual.live_cmd_lists.load(Ordering::Acquire), 4);
    assert_eq!(ring.overflow.len(), 1);

    // Retiring slot 1 + overflow reuses slot 1 and reaps the overflow slot.
    {
        let mut mf = manual.manual_fences.lock().unwrap();
        let map = mf.as_mut().unwrap();
        map.insert(submitted_fences[1].0, submitted_fences[1].1);
        map.insert(ov_fence.0, ov_fence.1);
    }
    let reused = ring.acquire(&host).expect("reuse retired ring slot");
    assert!(matches!(reused, AcquiredCmdSlot::Ring { index: 1, .. }));
    assert_eq!(reused.cmd_list(), submitted_cmds[1]);
    assert_eq!(ring.overflow.len(), 0);
    assert_eq!(manual.live_cmd_lists.load(Ordering::Acquire), 3);
    ring.commit(reused);

    ring.destroy_all(&host);
    assert_eq!(manual.live_cmd_lists.load(Ordering::Acquire), 0);
    assert_eq!(manual.live_fences.load(Ordering::Acquire), 0);
}

#[test]
fn timestamp_delta_to_ms_handles_normal_and_edge_cases() {
    // 1 GHz clock: 1_500_000 ticks = 1.5 ms.
    let ms = timestamp_delta_to_ms(1_000, 1_501_000, 1_000_000_000).unwrap();
    assert!((ms - 1.5).abs() < 1e-6);

    // Sub-millisecond delta at 1 GHz: 250_000 ticks = 0.25 ms.
    let ms = timestamp_delta_to_ms(0, 250_000, 1_000_000_000).unwrap();
    assert!((ms - 0.25).abs() < 1e-6);

    // 25 MHz GPU clock: 250_000 ticks = 10.0 ms.
    let ms = timestamp_delta_to_ms(500_000, 750_000, 25_000_000).unwrap();
    assert!((ms - 10.0).abs() < 1e-5);

    // Zero delta (instantaneous / coarse clock): valid 0.0 ms.
    assert_eq!(timestamp_delta_to_ms(42, 42, 1_000_000_000), Some(0.0));

    // Zero frequency -> None.
    assert_eq!(timestamp_delta_to_ms(100, 200, 0), None);

    // Reversed / wrapped ticks (t_end < t_start) -> None.
    assert_eq!(timestamp_delta_to_ms(200, 100, 1_000_000_000), None);
    assert_eq!(
        timestamp_delta_to_ms(u64::MAX - 10, 50, 1_000_000_000),
        None
    );

    // Large non-wrapped delta stays finite.
    let huge = timestamp_delta_to_ms(0, u64::MAX, 1_000_000_000).unwrap();
    assert!(huge.is_finite() && huge > 0.0);
}

#[test]
fn timestamps_disabled_or_zero_frequency_makes_zero_query_calls() {
    for (ts_flag, freq) in [(false, 0), (false, 1_000_000_000), (true, 0)] {
        let host = StubSwapchainHost::with_timestamps(true, ts_flag, freq);
        let presenter = NativeSwapchainPresenter::new(
            host.clone(),
            SurfaceTarget::win32(0x1000, 0x2000),
            1280,
            720,
            PresentMode::Fifo,
        )
        .expect("create presenter");

        assert_eq!(presenter.last_gpu_frame_ms(), None);
        assert_eq!(host.create_query_heap_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.live_buffers.load(Ordering::Acquire), 0);

        // Direct copy path.
        let src_copy = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);
        presenter
            .present_texture(
                src_copy,
                1280,
                720,
                Format::B8G8R8A8Unorm,
                ResourceState::Common,
            )
            .expect("direct copy present");

        // Fullscreen blit path.
        let src_blit = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8Unorm, true);
        presenter
            .present_texture(
                src_blit,
                1920,
                1080,
                Format::R8G8B8A8Unorm,
                ResourceState::Common,
            )
            .expect("blit present");

        assert_eq!(presenter.last_gpu_frame_ms(), None);
        assert_eq!(host.create_query_heap_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.reset_queries_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.write_timestamp_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.resolve_queries_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.map_calls.load(Ordering::Acquire), 0);
        assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), 0);

        host.destroy_texture(src_copy);
        host.destroy_texture(src_blit);
        drop(presenter);
        assert_eq!(host.live_query_heaps.load(Ordering::Acquire), 0);
        assert_eq!(host.live_buffers.load(Ordering::Acquire), 0);
    }
}

#[test]
fn timestamp_allocation_failure_degrades_cleanly_without_leaks() {
    // 1) Query heap creation fails -> zero errors, zero buffer allocations, None.
    let host = StubSwapchainHost::with_timestamps(true, true, 1_000_000_000);
    host.fail_create_query_heap.store(true, Ordering::Release);
    let presenter = NativeSwapchainPresenter::new(
        host.clone(),
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Fifo,
    )
    .expect("presenter degrades cleanly on query heap failure");
    assert_eq!(host.live_query_heaps.load(Ordering::Acquire), 0);
    assert_eq!(host.live_buffers.load(Ordering::Acquire), 0);
    let src = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);
    presenter
        .present_texture(src, 1280, 720, Format::B8G8R8A8Unorm, ResourceState::Common)
        .expect("present succeeds");
    assert_eq!(presenter.last_gpu_frame_ms(), None);
    assert_eq!(host.reset_queries_calls.load(Ordering::Acquire), 0);
    host.destroy_texture(src);
    drop(presenter);

    // 2) Readback buffer creation fails -> query heap is destroyed immediately, None.
    let host2 = StubSwapchainHost::with_timestamps(true, true, 1_000_000_000);
    host2.fail_create_buffer.store(true, Ordering::Release);
    let presenter2 = NativeSwapchainPresenter::new(
        host2.clone(),
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Fifo,
    )
    .expect("presenter degrades cleanly on readback buffer failure");
    assert_eq!(host2.create_query_heap_calls.load(Ordering::Acquire), 1);
    assert_eq!(host2.live_query_heaps.load(Ordering::Acquire), 0);
    assert_eq!(host2.live_buffers.load(Ordering::Acquire), 0);
    assert_eq!(presenter2.last_gpu_frame_ms(), None);
    drop(presenter2);
}

#[test]
fn timestamps_enabled_records_both_paths_and_harvests_asynchronously_without_waits() {
    let host = StubSwapchainHost::with_timestamps(true, true, 1_000_000_000);
    *host.manual_fences.lock().unwrap() = Some(HashMap::new());
    {
        let mut st = host.state.lock().unwrap();
        // Frame 0 (slot 0, direct copy): 2.5 ms.
        st.pending_timestamp_pairs
            .push_back((10_000_000, 12_500_000));
        // Frame 1 (slot 1, blit): reversed/wrapped -> must be ignored without corrupting sample.
        st.pending_timestamp_pairs.push_back((50_000, 10_000));
        // Frame 2 (slot 2, direct copy): 4.25 ms.
        st.pending_timestamp_pairs
            .push_back((20_000_000, 24_250_000));
    }

    let presenter = NativeSwapchainPresenter::new(
        host.clone(),
        SurfaceTarget::win32(0x1000, 0x2000),
        1280,
        720,
        PresentMode::Mailbox,
    )
    .expect("create presenter with timestamps");
    assert_eq!(host.create_query_heap_calls.load(Ordering::Acquire), 1);
    assert_eq!(host.live_query_heaps.load(Ordering::Acquire), 1);
    assert_eq!(host.live_buffers.load(Ordering::Acquire), 1);
    assert_eq!(presenter.last_gpu_frame_ms(), None);

    let src_copy = make_src_tex(&host, 1280, 720, Format::B8G8R8A8Unorm, true);
    let src_blit = make_src_tex(&host, 1920, 1080, Format::R8G8B8A8Unorm, true);

    // Frame 0 (slot 0, direct copy fast path): fence NOT signaled -> no map, still None.
    presenter
        .present_texture(
            src_copy,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
        )
        .expect("frame 0 direct copy");
    assert_eq!(host.copy_texture_calls.load(Ordering::Acquire), 1);
    assert_eq!(host.draw_calls.load(Ordering::Acquire), 0);
    assert_eq!(host.reset_queries_calls.load(Ordering::Acquire), 1);
    assert_eq!(host.write_timestamp_calls.load(Ordering::Acquire), 2);
    assert_eq!(host.resolve_queries_calls.load(Ordering::Acquire), 1);
    assert_eq!(host.map_calls.load(Ordering::Acquire), 0);
    assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), 0);
    assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);
    assert_eq!(presenter.last_gpu_frame_ms(), None);

    // Frame 1 (slot 1, fullscreen textured blit path): slot 0 still in flight -> no map yet.
    presenter
        .present_texture(
            src_blit,
            1920,
            1080,
            Format::R8G8B8A8Unorm,
            ResourceState::Common,
        )
        .expect("frame 1 blit");
    assert_eq!(host.draw_calls.load(Ordering::Acquire), 1);
    assert_eq!(host.reset_queries_calls.load(Ordering::Acquire), 2);
    assert_eq!(host.write_timestamp_calls.load(Ordering::Acquire), 4);
    assert_eq!(host.resolve_queries_calls.load(Ordering::Acquire), 2);
    assert_eq!(host.map_calls.load(Ordering::Acquire), 0);
    assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), 0);
    assert_eq!(presenter.last_gpu_frame_ms(), None);

    // Verify exact recorded query sequence and slot offsets for slots 0 & 1.
    {
        let st = host.state.lock().unwrap();
        assert_eq!(st.recorded_query_ops.len(), 8);
        match (
            st.recorded_query_ops[0],
            st.recorded_query_ops[1],
            st.recorded_query_ops[2],
            st.recorded_query_ops[3],
        ) {
            (
                RecordedQueryOp::Reset {
                    heap: h0,
                    first: 0,
                    count: 2,
                },
                RecordedQueryOp::WriteTimestamp { heap: h1, index: 0 },
                RecordedQueryOp::WriteTimestamp { heap: h2, index: 1 },
                RecordedQueryOp::Resolve {
                    heap: h3,
                    first: 0,
                    count: 2,
                    destination: addr0,
                },
            ) => {
                assert_eq!(h0, h1);
                assert_eq!(h0, h2);
                assert_eq!(h0, h3);
                assert_eq!(addr0 % 8, 0);
                match (
                    st.recorded_query_ops[4],
                    st.recorded_query_ops[5],
                    st.recorded_query_ops[6],
                    st.recorded_query_ops[7],
                ) {
                    (
                        RecordedQueryOp::Reset {
                            first: 2, count: 2, ..
                        },
                        RecordedQueryOp::WriteTimestamp { index: 2, .. },
                        RecordedQueryOp::WriteTimestamp { index: 3, .. },
                        RecordedQueryOp::Resolve {
                            first: 2,
                            count: 2,
                            destination: addr1,
                            ..
                        },
                    ) => {
                        assert_eq!(addr1, addr0 + 16);
                    }
                    other => panic!("unexpected slot 1 query ops: {other:?}"),
                }
            }
            other => panic!("unexpected slot 0 query ops: {other:?}"),
        }
    }

    // Complete frame 0's fence (slot 0), leaving slot 1 in flight.
    let sig0 = host.state.lock().unwrap().submitted_signals[0];
    host.manual_fences
        .lock()
        .unwrap()
        .as_mut()
        .unwrap()
        .insert(sig0.0, sig0.1);

    // Frame 2 (slot 2): harvests retired slot 0 -> 2.5 ms, with zero synchronous waits.
    presenter
        .present_texture(
            src_copy,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
        )
        .expect("frame 2 direct copy");
    assert_eq!(host.map_calls.load(Ordering::Acquire), 1);
    assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), 0);
    assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);
    let ms = presenter.last_gpu_frame_ms().expect("slot 0 harvested");
    assert!((ms - 2.5).abs() < 1e-5, "expected 2.5 ms, got {ms}");

    // Frame 3 (overflow): re-submit slot 0 first so all 3 ring slots are in flight, then present
    // a 4th frame which must take overflow with zero query calls.
    presenter
        .present_texture(
            src_copy,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
        )
        .expect("frame 3 reuses slot 0");
    let resets_before_overflow = host.reset_queries_calls.load(Ordering::Acquire);
    presenter
        .present_texture(
            src_copy,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
        )
        .expect("frame 4 uses overflow slot");
    assert_eq!(
        host.reset_queries_calls.load(Ordering::Acquire),
        resets_before_overflow,
        "overflow slot must not emit timestamp queries"
    );

    // Complete slot 1 (which wrote reversed ticks) and slot 2 (4.25 ms):
    // harvesting oldest-to-newest ignores slot 1's invalid delta and publishes slot 2's 4.25 ms.
    let (sig1, sig2) = {
        let st = host.state.lock().unwrap();
        (st.submitted_signals[1], st.submitted_signals[2])
    };
    {
        let mut mf = host.manual_fences.lock().unwrap();
        let map = mf.as_mut().unwrap();
        map.insert(sig1.0, sig1.1);
    }
    presenter
        .present_texture(
            src_blit,
            1920,
            1080,
            Format::R8G8B8A8Unorm,
            ResourceState::Common,
        )
        .expect("frame 5 harvests invalid slot 1");
    let preserved = presenter
        .last_gpu_frame_ms()
        .expect("invalid reversed delta must preserve prior valid sample");
    assert!(
        (preserved - 2.5).abs() < 1e-5,
        "expected preserved 2.5 ms, got {preserved}"
    );

    {
        let mut mf = host.manual_fences.lock().unwrap();
        let map = mf.as_mut().unwrap();
        map.insert(sig2.0, sig2.1);
    }
    presenter
        .present_texture(
            src_copy,
            1280,
            720,
            Format::B8G8R8A8Unorm,
            ResourceState::Common,
        )
        .expect("frame 6 harvests slot 2");
    let updated = presenter.last_gpu_frame_ms().expect("slot 2 harvested");
    assert!(
        (updated - 4.25).abs() < 1e-5,
        "expected 4.25 ms, got {updated}"
    );
    assert_eq!(host.wait_fence_calls.load(Ordering::Acquire), 0);
    assert_eq!(host.wait_idle_calls.load(Ordering::Acquire), 0);

    host.destroy_texture(src_copy);
    host.destroy_texture(src_blit);
    drop(presenter);

    // Zero leaked host handles after Drop.
    assert_eq!(host.live_query_heaps.load(Ordering::Acquire), 0);
    assert_eq!(host.live_buffers.load(Ordering::Acquire), 0);
    assert_eq!(host.live_cmd_lists.load(Ordering::Acquire), 0);
    assert_eq!(host.live_fences.load(Ordering::Acquire), 0);
    assert_eq!(host.live_swapchains.load(Ordering::Acquire), 0);
}
