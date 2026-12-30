use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gantry_host_api::command::{Barrier, BufferTextureCopy, CommandListKind, SubmitDesc};
use gantry_host_api::resource::{BufferDesc, Format, ResourceState, TextureDesc, TextureUsage};
use gantry_host_api::{BufferId, CommandListId, FenceId, GpuResult, HostGpu, TextureId};

use super::frame_sink::{FrameSink, PresentedFrame, frame_has_nonblack_rgb};
use super::present_ring::{
    PRESENT_INTERVAL_RING_CAPACITY, PresentIntervalCursor, PresentIntervalDrain,
};
use super::readback::{
    AsyncReadbackRing, StagingReadback, readback_bytes_per_pixel, unpack_rows_to_rgba8,
};

fn sample_frame(frame_index: u64, pixel: [u8; 4]) -> PresentedFrame {
    PresentedFrame {
        width: 2,
        height: 1,
        rgba8: [pixel, pixel].concat(),
        frame_index,
        elapsed_ms: frame_index as f64,
    }
}

#[test]
fn frame_sink_first_frame_capture_is_opt_in_and_immutable() {
    // Default disabled: zero extra frame retention.
    let disabled = FrameSink::new();
    disabled.publish(sample_frame(0, [1, 2, 3, 255]));
    assert!(disabled.first_frame().is_none());
    assert_eq!(disabled.frame_count(), 1);

    // Opt-in enabled: retains frame #0 immutably across back-to-back publishes.
    let enabled = FrameSink::new();
    enabled.enable_first_frame_capture();
    let frame0 = sample_frame(0, [10, 20, 30, 128]);
    let frame1 = sample_frame(1, [40, 50, 60, 255]);
    let frame2 = sample_frame(2, [70, 80, 90, 200]);
    enabled.publish(frame0.clone());
    enabled.publish(frame1);
    enabled.publish(frame2.clone());

    assert_eq!(enabled.frame_count(), 3);
    let captured = enabled.first_frame().expect("frame #0 retained");
    assert_eq!(*captured, frame0);
    assert_eq!(enabled.latest_frame().unwrap(), frame2);
}

#[test]
fn a_polled_frame_is_copied_only_when_it_is_new() {
    let sink = Arc::new(FrameSink::new());
    assert_eq!(sink.latest_frame_index(), None);
    assert!(sink.latest_frame_if_newer(None).is_none());

    sink.publish(sample_frame(3, [1, 2, 3, 255]));
    assert_eq!(sink.latest_frame_index(), Some(3));
    assert!(sink.latest_frame_if_newer(None).is_some());
    assert!(sink.latest_frame_if_newer(Some(2)).is_some());
    assert!(sink.latest_frame_if_newer(Some(3)).is_none());

    let guard = sink.acquire_continuous_readback();
    guard.set_reason("screenshot");
    assert_eq!(sink.readback_reason(), "screenshot");
    drop(guard);
    assert_eq!(sink.readback_reason(), "first_frame_capture");
}

#[test]
fn frame_has_nonblack_rgb_ignores_alpha_and_handles_odd_pixel_counts() {
    assert!(!frame_has_nonblack_rgb(&[]));
    assert!(!frame_has_nonblack_rgb(&[0, 0, 0, 0]));
    assert!(!frame_has_nonblack_rgb(&[0, 0, 0, 255]));
    assert!(!frame_has_nonblack_rgb(&[0, 0, 0, 0, 0, 0, 0, 255]));
    assert!(!frame_has_nonblack_rgb(&[
        0, 0, 0, 128, 0, 0, 0, 255, 0, 0, 0, 64
    ]));
    // Trailing incomplete bytes are ignored.
    assert!(!frame_has_nonblack_rgb(&[0, 0, 0, 255, 1, 2, 3]));
    // Any non-zero RGB channel in even or odd pixel positions triggers true.
    assert!(frame_has_nonblack_rgb(&[1, 0, 0, 0]));
    assert!(frame_has_nonblack_rgb(&[0, 1, 0, 0]));
    assert!(frame_has_nonblack_rgb(&[0, 0, 1, 0]));
    assert!(frame_has_nonblack_rgb(&[0, 0, 0, 255, 0, 0, 1, 0]));
    assert!(frame_has_nonblack_rgb(&[
        0, 0, 0, 0, 0, 0, 0, 255, 0, 2, 0, 0
    ]));
}

#[test]
fn frame_sink_first_nonblack_frame_capture_skips_black_and_latches_index() {
    // Disabled by default: never retains non-black frames.
    let disabled = FrameSink::new();
    disabled.publish(sample_frame(0, [10, 20, 30, 255]));
    assert!(disabled.first_nonblack_frame().is_none());

    // Enabled: skips transparent black (0) and opaque black (1), latches frame 2.
    let enabled = FrameSink::new();
    enabled.enable_first_frame_capture();
    enabled.enable_first_nonblack_frame_capture();
    let f0 = sample_frame(0, [0, 0, 0, 0]);
    let f1 = sample_frame(1, [0, 0, 0, 255]);
    let f2 = sample_frame(2, [0, 1, 0, 255]);
    let f3 = sample_frame(3, [200, 100, 50, 255]);
    enabled.publish(f0.clone());
    assert!(enabled.first_nonblack_frame().is_none());
    assert_eq!(*enabled.first_frame().unwrap(), f0);

    enabled.publish(f1);
    assert!(enabled.first_nonblack_frame().is_none());

    enabled.publish(f2.clone());
    enabled.publish(f3.clone());
    let (idx, nb) = enabled
        .first_nonblack_frame()
        .expect("frame #2 latched as first non-black");
    assert_eq!(idx, 2);
    assert_eq!(*nb, f2);
    assert_eq!(*enabled.first_frame().unwrap(), f0);
    assert_eq!(enabled.latest_frame().unwrap(), f3);
    assert_eq!(enabled.frame_count(), 4);

    // When frame 0 is already non-black, both latches point to frame 0 with index 0.
    let both_zero = FrameSink::new();
    both_zero.enable_first_frame_capture();
    both_zero.enable_first_nonblack_frame_capture();
    let z0 = sample_frame(0, [5, 0, 0, 0]);
    both_zero.publish(z0.clone());
    let (z_idx, z_nb) = both_zero.first_nonblack_frame().unwrap();
    assert_eq!(z_idx, 0);
    assert_eq!(*z_nb, z0);
    assert_eq!(*both_zero.first_frame().unwrap(), z0);

    // wait_for_first_nonblack_frame returns immediately when already latched and times out when absent.
    let (w_idx, w_nb) = both_zero
        .wait_for_first_nonblack_frame(Duration::from_millis(50))
        .unwrap();
    assert_eq!(w_idx, 0);
    assert_eq!(*w_nb, z0);
    assert!(
        disabled
            .wait_for_first_nonblack_frame(Duration::from_millis(10))
            .is_none()
    );
}

#[test]
fn frame_sink_readback_demand_sync_mask_covers_first_frame_only() {
    let sink = FrameSink::new();
    assert!(!sink.needs_readback());
    assert!(!sink.needs_sync_readback());

    // FIRST_NONBLACK alone uses the async ring (needs_readback == true, needs_sync_readback == false).
    sink.enable_first_nonblack_frame_capture();
    assert!(!sink.has_first_nonblack_frame());
    assert!(sink.needs_readback());
    assert!(!sink.needs_sync_readback());

    // Adding FIRST_FRAME forces synchronous frame-0 capture.
    sink.enable_first_frame_capture();
    assert!(sink.needs_readback());
    assert!(sink.needs_sync_readback());

    // Black frame 0 latches first_frame and clears FIRST_FRAME, transitioning to async ring.
    sink.publish(sample_frame(0, [0, 0, 0, 255]));
    assert!(sink.first_frame().is_some());
    assert!(sink.first_nonblack_frame().is_none());
    assert!(!sink.has_first_nonblack_frame());
    assert!(sink.needs_readback());
    assert!(!sink.needs_sync_readback());

    // Non-black frame 1 latches first_nonblack_frame and clears remaining demand.
    sink.publish(sample_frame(1, [4, 0, 0, 255]));
    assert!(sink.has_first_nonblack_frame());
    assert_eq!(sink.first_nonblack_frame().expect("non-black latched").0, 1);
    assert!(!sink.needs_readback());
    assert!(!sink.needs_sync_readback());
    assert_eq!(sink.readback_demand_bits(), 0);
}

#[test]
fn frame_sink_flush_pending_readbacks_invokes_live_and_prunes_dead_flushers() {
    let sink = Arc::new(FrameSink::new());
    let called = Arc::new(AtomicU32::new(0));
    let called_live = Arc::clone(&called);
    let sink_live = Arc::clone(&sink);
    let live: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
        called_live.fetch_add(1, Ordering::SeqCst);
        // Re-acquiring FrameSink inside the flusher (publish) must never deadlock.
        sink_live.publish(sample_frame(0, [3, 4, 5, 255]));
    });
    let dead: Arc<dyn Fn() + Send + Sync> = Arc::new(|| {});

    sink.register_readback_flusher(Arc::downgrade(&live));
    sink.register_readback_flusher(Arc::downgrade(&dead));
    // Duplicate registration is ignored.
    sink.register_readback_flusher(Arc::downgrade(&live));
    assert_eq!(sink.inner.lock().unwrap().readback_flushers.len(), 2);

    drop(dead);
    sink.flush_pending_readbacks();
    assert_eq!(called.load(Ordering::SeqCst), 1);
    assert_eq!(sink.frame_count(), 1);
    // Dead weak entry was pruned during flush.
    assert_eq!(sink.inner.lock().unwrap().readback_flushers.len(), 1);

    drop(live);
    sink.flush_pending_readbacks();
    assert_eq!(called.load(Ordering::SeqCst), 1);
    assert_eq!(sink.inner.lock().unwrap().readback_flushers.len(), 0);
}

#[test]
fn readback_unpack_packed16_formats() {
    assert_eq!(readback_bytes_per_pixel(Format::B5G6R5Unorm), 2);
    assert_eq!(readback_bytes_per_pixel(Format::B5G5R5A1Unorm), 2);

    // B5G6R5: pixel 0 = max R (0xF800), pixel 1 = max G (0x07E0), pixel 2 = max B (0x001F).
    let b5g6r5_raw: [u8; 6] = [0x00, 0xF8, 0xE0, 0x07, 0x1F, 0x00];
    let b5g6r5_rgba = unpack_rows_to_rgba8(&b5g6r5_raw, 3, 1, Format::B5G6R5Unorm, 2, 6, 6);
    assert_eq!(
        b5g6r5_rgba,
        vec![255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255]
    );

    // B5G5R5A1: pixel 0 = R=31,A=1 (0xFC00), pixel 1 = G=31,A=0 (0x03E0), pixel 2 = B=31,A=1 (0x801F).
    let b5g5r5a1_raw: [u8; 6] = [0x00, 0xFC, 0xE0, 0x03, 0x1F, 0x80];
    let b5g5r5a1_rgba = unpack_rows_to_rgba8(&b5g5r5a1_raw, 3, 1, Format::B5G5R5A1Unorm, 2, 6, 6);
    assert_eq!(
        b5g5r5a1_rgba,
        vec![255, 0, 0, 255, 0, 255, 0, 0, 0, 0, 255, 255]
    );
}

#[test]
fn readback_slot_transitions_match_tracked_texture_state() {
    struct RecordingBarrierHost {
        inner: gantry_host_api::mock::MockHost,
        barriers: Mutex<Vec<(ResourceState, ResourceState)>>,
    }
    impl HostGpu for RecordingBarrierHost {
        fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &gantry_host_api::device::Features {
            self.inner.features()
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, id: BufferId) {
            self.inner.destroy_buffer(id);
        }
        fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(id)
        }
        fn buffer_address(&self, id: BufferId) -> GpuResult<gantry_host_api::resource::GpuAddress> {
            self.inner.buffer_address(id)
        }
        fn map_buffer(
            &self,
            id: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
            self.inner.map_buffer(id, offset, size)
        }
        fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, id: TextureId) {
            self.inner.destroy_texture(id);
        }
        fn texture_desc(&self, id: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(id)
        }
        fn create_texture_view(
            &self,
            desc: &gantry_host_api::resource::TextureViewDesc,
        ) -> GpuResult<gantry_host_api::TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, id: gantry_host_api::TextureViewId) {
            self.inner.destroy_texture_view(id);
        }
        fn create_descriptor_heap(
            &self,
            desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
        ) -> GpuResult<gantry_host_api::DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, id: gantry_host_api::DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(id);
        }
        fn write_descriptors(
            &self,
            heap: gantry_host_api::DescriptorHeapId,
            first: u32,
            descriptors: &[gantry_host_api::descriptor::Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(
            &self,
            copies: &[gantry_host_api::descriptor::DescriptorCopy],
        ) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
        ) -> GpuResult<gantry_host_api::RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
            self.inner.destroy_root_signature(id);
        }
        fn create_compute_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
        ) -> GpuResult<gantry_host_api::ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, id: gantry_host_api::ComputePipelineId) {
            self.inner.destroy_compute_pipeline(id);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
        ) -> GpuResult<gantry_host_api::GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, id: gantry_host_api::GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(id);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, id: CommandListId) {
            self.inner.destroy_command_list(id);
        }
        fn begin_command_list(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(id)
        }
        fn end_command_list(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(id)
        }
        fn reset_command_list(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(id)
        }
        fn barriers(&self, id: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            let mut log = self.barriers.lock().unwrap();
            for b in barriers {
                if matches!(
                    b.target,
                    gantry_host_api::command::BarrierTarget::Texture { .. }
                ) {
                    log.push((b.before, b.after));
                }
            }
            self.inner.barriers(id, barriers)
        }
        fn copy_buffer(
            &self,
            id: CommandListId,
            copy: &gantry_host_api::command::BufferCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer(id, copy)
        }
        fn copy_texture(
            &self,
            id: CommandListId,
            copy: &gantry_host_api::command::TextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture(id, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            id: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer_to_texture(id, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            id: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(id, copy)
        }
        fn clear_render_target(
            &self,
            id: CommandListId,
            view: gantry_host_api::TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(id, view, color)
        }
        fn clear_depth_stencil(
            &self,
            id: CommandListId,
            view: gantry_host_api::TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(id, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            id: CommandListId,
            desc: &gantry_host_api::command::RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(id, desc)
        }
        fn end_render_pass(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(id)
        }
        fn set_viewports(
            &self,
            id: CommandListId,
            vps: &[gantry_host_api::command::Viewport],
        ) -> GpuResult<()> {
            self.inner.set_viewports(id, vps)
        }
        fn set_scissors(
            &self,
            id: CommandListId,
            scs: &[gantry_host_api::command::ScissorRect],
        ) -> GpuResult<()> {
            self.inner.set_scissors(id, scs)
        }
        fn bind_graphics_pipeline(
            &self,
            id: CommandListId,
            pipe: gantry_host_api::GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(id, pipe)
        }
        fn bind_compute_pipeline(
            &self,
            id: CommandListId,
            pipe: gantry_host_api::ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(id, pipe)
        }
        fn set_root_constants(
            &self,
            id: CommandListId,
            constants: gantry_host_api::command::RootConstants<'_>,
        ) -> GpuResult<()> {
            self.inner.set_root_constants(id, constants)
        }
        fn set_root_descriptor(
            &self,
            id: CommandListId,
            descriptor: gantry_host_api::command::RootDescriptor,
        ) -> GpuResult<()> {
            self.inner.set_root_descriptor(id, descriptor)
        }
        fn set_descriptor_table(
            &self,
            id: CommandListId,
            table: gantry_host_api::command::DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(id, table)
        }
        fn set_vertex_buffers(
            &self,
            id: CommandListId,
            slot: u32,
            views: &[gantry_host_api::command::VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(id, slot, views)
        }
        fn set_index_buffer(
            &self,
            id: CommandListId,
            view: gantry_host_api::command::IndexBufferView,
        ) -> GpuResult<()> {
            self.inner.set_index_buffer(id, view)
        }
        fn draw(
            &self,
            id: CommandListId,
            args: gantry_host_api::command::DrawArgs,
        ) -> GpuResult<()> {
            self.inner.draw(id, args)
        }
        fn draw_indexed(
            &self,
            id: CommandListId,
            args: gantry_host_api::command::DrawIndexedArgs,
        ) -> GpuResult<()> {
            self.inner.draw_indexed(id, args)
        }
        fn dispatch(
            &self,
            id: CommandListId,
            args: gantry_host_api::command::DispatchArgs,
        ) -> GpuResult<()> {
            self.inner.dispatch(id, args)
        }
        fn create_fence(&self, value: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(value)
        }
        fn destroy_fence(&self, id: FenceId) {
            self.inner.destroy_fence(id);
        }
        fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(id)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_fence(&self, id: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(id, value, timeout_ns)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.inner.wait_idle()
        }
        fn create_swapchain(
            &self,
            desc: &gantry_host_api::swapchain::SwapchainDesc,
        ) -> GpuResult<gantry_host_api::SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(
            &self,
            swapchain: gantry_host_api::SwapchainId,
        ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            image: gantry_host_api::swapchain::AcquiredImage,
        ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
    }

    let host = Arc::new(RecordingBarrierHost {
        inner: gantry_host_api::mock::MockHost::new(),
        barriers: Mutex::new(Vec::new()),
    });
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let make_tex = |initial_state: ResourceState| {
        host_dyn
            .create_texture(
                &TextureDesc::texture_2d(
                    4,
                    4,
                    Format::R8G8B8A8Unorm,
                    TextureUsage {
                        render_target: true,
                        copy_source: true,
                        ..Default::default()
                    },
                )
                .starting_in(initial_state),
            )
            .expect("texture")
    };

    let rt_tex = make_tex(ResourceState::RenderTarget);
    let cs_tex = make_tex(ResourceState::CopySource);
    let undef_tex = make_tex(ResourceState::Undefined);

    let mut rb = StagingReadback::new(Arc::clone(&host_dyn)).expect("readback");

    // 1. RenderTarget -> CopySource -> RenderTarget.
    let _ = rb
        .readback_texture_rgba8(
            rt_tex,
            4,
            4,
            Format::R8G8B8A8Unorm,
            ResourceState::RenderTarget,
        )
        .expect("rt readback");
    assert_eq!(
        std::mem::take(&mut *host.barriers.lock().unwrap()),
        vec![
            (ResourceState::RenderTarget, ResourceState::CopySource),
            (ResourceState::CopySource, ResourceState::RenderTarget),
        ]
    );

    // 2. CopySource omits redundant barriers.
    let _ = rb
        .readback_texture_rgba8(
            cs_tex,
            4,
            4,
            Format::R8G8B8A8Unorm,
            ResourceState::CopySource,
        )
        .expect("cs readback");
    assert!(host.barriers.lock().unwrap().is_empty());

    // 3. Undefined transitions Undefined -> CopySource -> Common (never back to Undefined).
    let _ = rb
        .readback_texture_rgba8(
            undef_tex,
            4,
            4,
            Format::R8G8B8A8Unorm,
            ResourceState::Undefined,
        )
        .expect("undef readback");
    assert_eq!(
        std::mem::take(&mut *host.barriers.lock().unwrap()),
        vec![
            (ResourceState::Undefined, ResourceState::CopySource),
            (ResourceState::CopySource, ResourceState::Common),
        ]
    );

    // 4. AsyncReadbackRing also threads RenderTarget state and preserves metadata.
    let mut ring = AsyncReadbackRing::new(Arc::clone(&host_dyn)).expect("ring");
    let _ = ring
        .submit_and_harvest(
            rt_tex,
            4,
            4,
            Format::R8G8B8A8Unorm,
            ResourceState::RenderTarget,
            100,
            1.0,
        )
        .expect("ring submit");
    assert_eq!(
        std::mem::take(&mut *host.barriers.lock().unwrap()),
        vec![
            (ResourceState::RenderTarget, ResourceState::CopySource),
            (ResourceState::CopySource, ResourceState::RenderTarget),
        ]
    );
    let drained = ring.drain().expect("drain");
    let h = drained.into_iter().flatten().next().expect("frame");
    assert_eq!(h.tex_id, rt_tex);
    assert_eq!(h.tex_state, ResourceState::RenderTarget);
}

#[test]
fn frame_sink_present_observer_covers_both_paths_and_is_opt_in() {
    let sink = Arc::new(FrameSink::new());
    let seen = Arc::new(Mutex::new(Vec::<(u64, std::time::Instant)>::new()));

    // Disabled by default: both paths succeed and emit zero observer events.
    sink.advance_without_readback();
    sink.publish_with_meta(sample_frame(1, [10, 20, 30, 255]), None, None);
    assert_eq!(sink.frame_count(), 2);
    assert!(seen.lock().unwrap().is_empty());

    // Opt in: both `advance_without_readback` and `publish_with_meta` invoke the observer with
    // advancing 0-based frame indices and non-decreasing timestamps, with the sink lock released.
    let sink_cb = Arc::clone(&sink);
    let seen_cb = Arc::clone(&seen);
    sink.set_present_observer(Some(Arc::new(move |frame_index, ts| {
        let _ = sink_cb.frame_count();
        seen_cb.lock().unwrap().push((frame_index, ts));
    })));
    sink.advance_without_readback();
    sink.publish_with_meta(sample_frame(3, [10, 20, 30, 255]), None, None);
    sink.advance_without_readback();

    let events = std::mem::take(&mut *seen.lock().unwrap());
    assert_eq!(events.len(), 3);
    assert_eq!(
        events.iter().map(|(idx, _)| *idx).collect::<Vec<_>>(),
        vec![2, 3, 4]
    );
    assert!(events[1].1 >= events[0].1);
    assert!(events[2].1 >= events[1].1);

    // Clearing observer restores zero-invocation behavior.
    sink.set_present_observer(None);
    sink.advance_without_readback();
    sink.publish_with_meta(sample_frame(6, [10, 20, 30, 255]), None, None);
    assert!(seen.lock().unwrap().is_empty());
    assert_eq!(sink.frame_count(), 7);
}

#[test]
fn frame_sink_request_exit_sets_stop_and_exit_but_request_stop_only_stops() {
    let stopped = FrameSink::new();
    assert!(!stopped.is_exit_requested());
    stopped.request_stop();
    assert!(stopped.is_stop_requested());
    assert!(!stopped.is_exit_requested());

    let exiting = FrameSink::new();
    exiting.request_exit();
    assert!(exiting.is_stop_requested());
    assert!(exiting.is_exit_requested());
}

#[test]
fn frame_sink_present_interval_ring_shares_source_and_handles_pause_and_overflow() {
    let sink = Arc::new(FrameSink::new());
    let observed = Arc::new(Mutex::new(Vec::<(u64, Instant)>::new()));
    let observed_cb = Arc::clone(&observed);
    sink.set_present_observer(Some(Arc::new(move |frame_index, ts| {
        observed_cb.lock().unwrap().push((frame_index, ts));
    })));

    let t0 = Instant::now();
    let t1 = t0 + Duration::from_micros(16_667);
    let t2 = t0 + Duration::from_micros(50_000);
    sink.advance_without_readback_at(t0);
    sink.publish_at(sample_frame(1, [10, 20, 30, 255]), t1);
    sink.advance_without_readback_at(t2);

    let mut cursor = PresentIntervalCursor::new();
    let mut intervals = Vec::new();
    let drain = sink.drain_present_intervals(&mut cursor, |d| intervals.push(d));
    assert_eq!(
        drain,
        PresentIntervalDrain {
            drained: 2,
            dropped: 0,
        }
    );
    assert_eq!(
        intervals,
        vec![Duration::from_micros(16_667), Duration::from_micros(33_333)]
    );
    assert_eq!(*observed.lock().unwrap(), vec![(0, t0), (1, t1), (2, t2)]);

    // Explicit pause clears the anchor so resuming never emits the pause duration as a frame.
    sink.note_present_pause();
    let t_resume = t2 + Duration::from_secs(10);
    let t_after = t_resume + Duration::from_millis(20);
    sink.advance_without_readback_at(t_resume);
    sink.publish_at(sample_frame(4, [40, 50, 60, 255]), t_after);

    intervals.clear();
    let drain_after_pause = sink.drain_present_intervals(&mut cursor, |d| intervals.push(d));
    assert_eq!(
        drain_after_pause,
        PresentIntervalDrain {
            drained: 1,
            dropped: 0,
        }
    );
    assert_eq!(intervals, vec![Duration::from_millis(20)]);

    // Overflowing the fixed ring without draining reports the exact number of dropped intervals.
    const EXTRA: usize = 12;
    let mut cur = t_after;
    for _ in 0..(PRESENT_INTERVAL_RING_CAPACITY + EXTRA) {
        cur += Duration::from_millis(1);
        sink.advance_without_readback_at(cur);
    }
    intervals.clear();
    let overflow = sink.drain_present_intervals(&mut cursor, |d| intervals.push(d));
    assert_eq!(
        overflow,
        PresentIntervalDrain {
            drained: PRESENT_INTERVAL_RING_CAPACITY,
            dropped: EXTRA as u64,
        }
    );
    assert_eq!(intervals.len(), PRESENT_INTERVAL_RING_CAPACITY);
}

#[test]
fn async_readback_ring_records_submit_time_on_harvested_frames() {
    let host: Arc<dyn HostGpu> = Arc::new(gantry_host_api::mock::MockHost::new());
    let tex = host
        .create_texture(
            &TextureDesc::texture_2d(
                4,
                4,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    render_target: true,
                    copy_source: true,
                    ..Default::default()
                },
            )
            .starting_in(ResourceState::RenderTarget),
        )
        .expect("texture");

    let mut ring = AsyncReadbackRing::new(Arc::clone(&host)).expect("ring");
    let before = Instant::now();
    let first = ring
        .submit_and_harvest(
            tex,
            4,
            4,
            Format::R8G8B8A8Unorm,
            ResourceState::RenderTarget,
            0,
            0.0,
        )
        .expect("submit 0");
    let second = ring
        .submit_and_harvest(
            tex,
            4,
            4,
            Format::R8G8B8A8Unorm,
            ResourceState::RenderTarget,
            1,
            16.0,
        )
        .expect("submit 1");
    let drained = ring.drain().expect("drain");
    let after = Instant::now();

    let harvested: Vec<_> = first
        .into_iter()
        .chain(second)
        .chain(drained)
        .flatten()
        .collect();
    assert_eq!(harvested.len(), 2);
    assert!(harvested[0].presented_at >= before);
    assert!(harvested[1].presented_at >= harvested[0].presented_at);
    assert!(harvested[1].presented_at <= after);
}

#[test]
fn frame_count_is_lock_free_while_sink_inner_is_held() {
    let sink = FrameSink::new();
    sink.publish(sample_frame(0, [1, 2, 3, 255]));
    sink.advance_without_readback();

    // Holding `sink.inner` simulates a long publish pixel-scan or frame clone on the present
    // thread. `frame_count()` must return immediately without re-acquiring `sink.inner`.
    let _held = sink.inner.lock().unwrap_or_else(|p| p.into_inner());
    assert_eq!(sink.frame_count(), 2);
}
