use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak, mpsc};
use std::thread::ThreadId;

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features, MemoryBudgetUsage};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState,
    RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, GpuAddress, MemoryClass, MemoryHeapDesc, ResourceState,
    TextureDesc, TextureDimension, TextureUsage, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
    GraphicsPipelineId, HostGpu, MappedRange, RootSignatureId, SwapchainId, TextureId,
    TextureViewId,
};
use nyxia_os::test_wait::{BoundedBarrier, BoundedGate, DEFAULT_TIMEOUT, recv_timeout};

use super::mocks::{TrackingHostEvent, TrackingMockHost};
use crate::session_host::revocable::{RevocableHost, SLOT_COUNT, assign_slot, current_slot_index};
use crate::session_host::{MAX_CLOSED_CALL_LINES, SessionHostGpu};

const LIVE_MAGIC: u64 = 0x5E55_1040_A11E_0001;
const PRE_REVOKE_TAG: u32 = 1;
const POST_REVOKE_TAG: u32 = 2;

struct InFlightGuard<'a>(&'a RaceProbeHost);

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::Release);
    }
}

struct RaceProbeHost {
    inner: MockHost,
    magic: Box<u64>,
    alive: AtomicBool,
    in_flight: AtomicUsize,
    dropped: Arc<AtomicBool>,
    drop_thread: Arc<Mutex<Option<ThreadId>>>,
    self_weak: OnceLock<Weak<Self>>,
    expected_strong_count: Arc<AtomicUsize>,
    strong_count_mismatches: Arc<AtomicUsize>,
    calls_seen: Arc<AtomicUsize>,
    post_revoke_calls: Arc<AtomicUsize>,
    wait_fence_entered: Option<mpsc::Sender<()>>,
    wait_fence_gate: Option<Arc<BoundedGate>>,
}

impl RaceProbeHost {
    fn new(dropped: Arc<AtomicBool>, drop_thread: Arc<Mutex<Option<ThreadId>>>) -> Self {
        Self {
            inner: MockHost::new(),
            magic: Box::new(LIVE_MAGIC),
            alive: AtomicBool::new(true),
            in_flight: AtomicUsize::new(0),
            dropped,
            drop_thread,
            self_weak: OnceLock::new(),
            expected_strong_count: Arc::new(AtomicUsize::new(0)),
            strong_count_mismatches: Arc::new(AtomicUsize::new(0)),
            calls_seen: Arc::new(AtomicUsize::new(0)),
            post_revoke_calls: Arc::new(AtomicUsize::new(0)),
            wait_fence_entered: None,
            wait_fence_gate: None,
        }
    }

    fn enter_call(&self) -> InFlightGuard<'_> {
        assert!(
            self.alive.load(Ordering::Acquire),
            "HostGpu method entered after Drop"
        );
        assert_eq!(
            *self.magic, LIVE_MAGIC,
            "HostGpu state read after Drop or corruption"
        );
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        self.calls_seen.fetch_add(1, Ordering::Relaxed);
        let expected = self.expected_strong_count.load(Ordering::Acquire);
        if expected != 0
            && let Some(weak) = self.self_weak.get()
            && weak.strong_count() != expected
        {
            self.strong_count_mismatches.fetch_add(1, Ordering::Relaxed);
        }
        InFlightGuard(self)
    }
}

impl Drop for RaceProbeHost {
    fn drop(&mut self) {
        let still_in_flight = self.in_flight.load(Ordering::Acquire);
        assert_eq!(
            still_in_flight, 0,
            "inner HostGpu dropped while {still_in_flight} call(s) still in flight"
        );
        self.alive.store(false, Ordering::Release);
        *self.magic = 0;
        *self.drop_thread.lock().unwrap_or_else(|p| p.into_inner()) =
            Some(std::thread::current().id());
        self.dropped.store(true, Ordering::Release);
    }
}

impl HostGpu for RaceProbeHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> DeviceInfo {
        let _guard = self.enter_call();
        self.inner.device_info()
    }
    fn features(&self) -> &Features {
        self.inner.features()
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        let _guard = self.enter_call();
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, buffer: BufferId) {
        let _guard = self.enter_call();
        if buffer.index() == POST_REVOKE_TAG {
            self.post_revoke_calls.fetch_add(1, Ordering::Relaxed);
        }
    }
    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        let _guard = self.enter_call();
        self.inner.buffer_desc(buffer)
    }
    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        let _guard = self.enter_call();
        self.inner.buffer_address(buffer)
    }
    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        let _guard = self.enter_call();
        self.inner.map_buffer(buffer, offset, size)
    }
    fn unmap_buffer(&self, range: MappedRange<'_>) {
        let _guard = self.enter_call();
        self.inner.unmap_buffer(range);
    }
    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        let _guard = self.enter_call();
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, texture: TextureId) {
        let _guard = self.enter_call();
        self.inner.destroy_texture(texture);
    }
    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        let _guard = self.enter_call();
        self.inner.texture_desc(texture)
    }
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        let _guard = self.enter_call();
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, view: TextureViewId) {
        let _guard = self.enter_call();
        self.inner.destroy_texture_view(view);
    }
    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        let _guard = self.enter_call();
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        let _guard = self.enter_call();
        self.inner.destroy_descriptor_heap(heap);
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        let _guard = self.enter_call();
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        let _guard = self.enter_call();
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, root_signature: RootSignatureId) {
        let _guard = self.enter_call();
        self.inner.destroy_root_signature(root_signature);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        let _guard = self.enter_call();
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        let _guard = self.enter_call();
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        let _guard = self.enter_call();
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        let _guard = self.enter_call();
        self.inner.destroy_compute_pipeline(pipeline);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        let _guard = self.enter_call();
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, list: CommandListId) {
        let _guard = self.enter_call();
        self.inner.destroy_command_list(list);
    }
    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.reset_command_list(list)
    }
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.begin_command_list(list)
    }
    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.end_command_list(list)
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.barriers(list, barriers)
    }
    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.copy_buffer(list, copy)
    }
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.copy_texture_to_buffer(list, copy)
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.clear_render_target(list, view, color)
    }
    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.end_render_pass(list)
    }
    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.bind_graphics_pipeline(list, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.bind_compute_pipeline(list, pipeline)
    }
    fn set_root_constants(
        &self,
        _list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        let _guard = self.enter_call();
        if constants.parameter == POST_REVOKE_TAG {
            self.post_revoke_calls.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.set_descriptor_table(list, table)
    }
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.set_scissors(list, scissors)
    }
    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.set_vertex_buffers(list, first_slot, views)
    }
    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.set_index_buffer(list, view)
    }
    fn draw(&self, _list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        let _guard = self.enter_call();
        if args.vertex_count == POST_REVOKE_TAG {
            self.post_revoke_calls.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(&self, _list: CommandListId, _args: DispatchArgs) -> GpuResult<()> {
        let _guard = self.enter_call();
        Ok(())
    }
    fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
        let _guard = self.enter_call();
        self.inner.create_fence(initial)
    }
    fn destroy_fence(&self, fence: FenceId) {
        let _guard = self.enter_call();
        self.inner.destroy_fence(fence);
    }
    fn fence_value(&self, _fence: FenceId) -> GpuResult<u64> {
        let _guard = self.enter_call();
        Ok(7)
    }
    fn wait_fence(&self, _fence: FenceId, _value: u64, _timeout_ns: Option<u64>) -> GpuResult<()> {
        let _guard = self.enter_call();
        if let Some(entered) = &self.wait_fence_entered {
            let _ = entered.send(());
        }
        if let Some(gate) = &self.wait_fence_gate {
            gate.wait("RaceProbeHost::wait_fence release");
        }
        Ok(())
    }
    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        let _guard = self.enter_call();
        self.inner.submit(desc)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        let _guard = self.enter_call();
        Ok(())
    }
    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        let _guard = self.enter_call();
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, swapchain: SwapchainId) {
        let _guard = self.enter_call();
        self.inner.destroy_swapchain(swapchain);
    }
    fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
        let _guard = self.enter_call();
        self.inner.swapchain_info(swapchain)
    }
    fn acquire_next_image(
        &self,
        swapchain: SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        let _guard = self.enter_call();
        self.inner.acquire_next_image(swapchain, timeout_ns)
    }
    fn present(&self, swapchain: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
        let _guard = self.enter_call();
        self.inner.present(swapchain, image)
    }
    fn resize_swapchain(
        &self,
        swapchain: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        let _guard = self.enter_call();
        self.inner.resize_swapchain(swapchain, width, height)
    }
    fn memory_budget_usage(&self) -> Option<MemoryBudgetUsage> {
        let _guard = self.enter_call();
        Some(MemoryBudgetUsage {
            device_local_usage: 64 * 1024,
            device_local_budget: 1024 * 1024,
        })
    }
}

/// Fails on the prior single-mutex `Arc::clone` implementation because every
/// forwarded call incremented the shared inner `Arc` strong count.
#[test]
fn hot_calls_do_not_touch_inner_arc_strong_count() {
    let dropped = Arc::new(AtomicBool::new(false));
    let drop_thread = Arc::new(Mutex::new(None));
    let host = Arc::new(RaceProbeHost::new(
        Arc::clone(&dropped),
        Arc::clone(&drop_thread),
    ));
    let weak = Arc::downgrade(&host);
    assert!(host.self_weak.set(weak.clone()).is_ok());
    let expected_strong = Arc::clone(&host.expected_strong_count);
    let mismatches = Arc::clone(&host.strong_count_mismatches);
    let calls_seen = Arc::clone(&host.calls_seen);

    let session = Arc::new(SessionHostGpu::new(host));
    // `SessionHostGpu::new` calls `device_info()` once to cache fallback metadata.
    calls_seen.store(0, Ordering::Release);
    let baseline = weak.strong_count();
    assert_eq!(baseline, SLOT_COUNT + 1);
    expected_strong.store(baseline, Ordering::Release);

    let list = CommandListId::new(1, 0);
    let fence = FenceId::new(1, 0);
    let barrier = BoundedBarrier::new(8);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let s = Arc::clone(&session);
            let b = Arc::clone(&barrier);
            scope.spawn(move || {
                let _abort = b.abort_guard();
                b.wait("strong-count probe start");
                for _ in 0..250 {
                    s.draw(
                        list,
                        DrawArgs {
                            vertex_count: PRE_REVOKE_TAG,
                            instance_count: 1,
                            first_vertex: 0,
                            first_instance: 0,
                        },
                    )
                    .unwrap();
                    s.set_root_constants(
                        list,
                        RootConstants {
                            parameter: PRE_REVOKE_TAG,
                            data: &[1],
                        },
                    )
                    .unwrap();
                    assert_eq!(s.fence_value(fence).unwrap(), 7);
                    s.destroy_buffer(BufferId::new(PRE_REVOKE_TAG, 0));
                }
            });
        }
    });

    assert_eq!(calls_seen.load(Ordering::Acquire), 8 * 250 * 4);
    assert_eq!(
        mismatches.load(Ordering::Acquire),
        0,
        "forwarded calls must not clone or drop the shared inner Arc"
    );
    assert!(session.shutdown_quiesce(false));
    assert!(dropped.load(Ordering::Acquire));
    assert_eq!(weak.strong_count(), 0);
}

#[test]
fn multi_thread_calls_during_revocation_never_enter_after_revoke_or_use_after_drop() {
    const CALLERS: usize = 8;
    const ROUNDS: usize = 16;

    for round in 0..ROUNDS {
        let quiesce = round % 2 == 1;
        let two_revokers = round % 3 == 0;
        let revoker_count = if two_revokers { 2 } else { 1 };

        let dropped = Arc::new(AtomicBool::new(false));
        let drop_thread = Arc::new(Mutex::new(None));
        let host = Arc::new(RaceProbeHost::new(
            Arc::clone(&dropped),
            Arc::clone(&drop_thread),
        ));
        let post_revoke_calls = Arc::clone(&host.post_revoke_calls);
        let session = Arc::new(SessionHostGpu::new(host));

        let start = BoundedBarrier::new(CALLERS + revoker_count);
        let revoke_returned = Arc::new(AtomicBool::new(false));
        let abort_callers = Arc::new(AtomicBool::new(false));
        let revoker_wins = Arc::new(AtomicUsize::new(0));
        let list = CommandListId::new(1, 0);

        struct AbortOnPanic {
            flag: Arc<AtomicBool>,
            armed: bool,
        }
        impl Drop for AbortOnPanic {
            fn drop(&mut self) {
                if self.armed {
                    self.flag.store(true, Ordering::Release);
                }
            }
        }

        std::thread::scope(|scope| {
            for _ in 0..CALLERS {
                let s = Arc::clone(&session);
                let b = Arc::clone(&start);
                let rr = Arc::clone(&revoke_returned);
                let ab = Arc::clone(&abort_callers);
                scope.spawn(move || {
                    let _abort = b.abort_guard();
                    b.wait("revoke-race caller start");
                    let mut post_iters = 0usize;
                    loop {
                        if ab.load(Ordering::Acquire) {
                            break;
                        }
                        if !rr.load(Ordering::Acquire) {
                            let _ = s.draw(
                                list,
                                DrawArgs {
                                    vertex_count: PRE_REVOKE_TAG,
                                    instance_count: 1,
                                    first_vertex: 0,
                                    first_instance: 0,
                                },
                            );
                            let _ = s.set_root_constants(
                                list,
                                RootConstants {
                                    parameter: PRE_REVOKE_TAG,
                                    data: &[1],
                                },
                            );
                            s.destroy_buffer(BufferId::new(PRE_REVOKE_TAG, 0));
                        } else {
                            assert!(matches!(
                                s.draw(
                                    list,
                                    DrawArgs {
                                        vertex_count: POST_REVOKE_TAG,
                                        instance_count: 1,
                                        first_vertex: 0,
                                        first_instance: 0,
                                    },
                                ),
                                Err(GpuError::DeviceLost)
                            ));
                            assert!(matches!(
                                s.set_root_constants(
                                    list,
                                    RootConstants {
                                        parameter: POST_REVOKE_TAG,
                                        data: &[2],
                                    },
                                ),
                                Err(GpuError::DeviceLost)
                            ));
                            s.destroy_buffer(BufferId::new(POST_REVOKE_TAG, 0));
                            assert_eq!(s.memory_budget_usage(), None);
                            post_iters += 1;
                            if post_iters >= 200 {
                                break;
                            }
                        }
                    }
                });
            }

            for revoker_idx in 0..revoker_count {
                let s = Arc::clone(&session);
                let b = Arc::clone(&start);
                let rr = Arc::clone(&revoke_returned);
                let ab = Arc::clone(&abort_callers);
                let wins = Arc::clone(&revoker_wins);
                scope.spawn(move || {
                    let _abort = b.abort_guard();
                    let mut panic_guard = AbortOnPanic {
                        flag: ab,
                        armed: true,
                    };
                    b.wait("revoke-race revoker start");
                    for _ in 0..(round % 4 + revoker_idx) {
                        std::thread::yield_now();
                    }
                    if s.shutdown_quiesce(quiesce) {
                        wins.fetch_add(1, Ordering::AcqRel);
                    }
                    // Both the winning and losing concurrent shutdown callers must observe
                    // full revocation on return.
                    assert!(s.is_revoked());
                    assert!(matches!(
                        s.draw(
                            list,
                            DrawArgs {
                                vertex_count: POST_REVOKE_TAG,
                                instance_count: 1,
                                first_vertex: 0,
                                first_instance: 0,
                            },
                        ),
                        Err(GpuError::DeviceLost)
                    ));
                    rr.store(true, Ordering::Release);
                    panic_guard.armed = false;
                });
            }
        });

        assert_eq!(revoker_wins.load(Ordering::Acquire), 1);
        assert_eq!(
            post_revoke_calls.load(Ordering::Acquire),
            0,
            "round {round}: no call started after revocation may reach the inner host"
        );
        assert!(session.is_revoked());
        // Inner host must already be dropped even while `session` remains alive.
        assert!(
            dropped.load(Ordering::Acquire),
            "round {round}: inner host must drop once all in-flight calls return"
        );
    }
}

#[test]
fn host_drop_timing_and_thread_match_existing_contract() {
    // Case A: idle shutdown drops inner immediately on the closing thread.
    let dropped_a = Arc::new(AtomicBool::new(false));
    let drop_thread_a = Arc::new(Mutex::new(None));
    let host_a = Arc::new(RaceProbeHost::new(
        Arc::clone(&dropped_a),
        Arc::clone(&drop_thread_a),
    ));
    let session_a = Arc::new(SessionHostGpu::new(host_a));
    let main_tid = std::thread::current().id();
    assert!(session_a.shutdown_quiesce(false));
    assert!(dropped_a.load(Ordering::Acquire));
    assert_eq!(
        *drop_thread_a.lock().unwrap_or_else(|p| p.into_inner()),
        Some(main_tid)
    );
    drop(session_a);

    // Case B: blocked wait_fence keeps inner alive across non-quiescing shutdown,
    // does not block shutdown, and drops inner on the worker thread when wait_fence returns.
    let dropped_b = Arc::new(AtomicBool::new(false));
    let drop_thread_b = Arc::new(Mutex::new(None));
    let (entered_tx, entered_rx) = mpsc::channel();
    let gate = BoundedGate::new();
    let _release_guard = gate.release_guard();
    let mut host_b = RaceProbeHost::new(Arc::clone(&dropped_b), Arc::clone(&drop_thread_b));
    host_b.wait_fence_entered = Some(entered_tx);
    host_b.wait_fence_gate = Some(Arc::clone(&gate));
    let session_b = Arc::new(SessionHostGpu::new(Arc::new(host_b)));

    let worker_session = Arc::clone(&session_b);
    let worker = std::thread::spawn(move || {
        let tid = std::thread::current().id();
        worker_session
            .wait_fence(FenceId::new(1, 0), 1, None)
            .unwrap();
        tid
    });
    recv_timeout(&entered_rx, DEFAULT_TIMEOUT, "worker entered wait_fence");

    assert!(session_b.shutdown_quiesce(false));
    assert!(!dropped_b.load(Ordering::Acquire));

    gate.release();
    let worker_tid = worker.join().unwrap();
    assert!(dropped_b.load(Ordering::Acquire));
    assert_eq!(
        *drop_thread_b.lock().unwrap_or_else(|p| p.into_inner()),
        Some(worker_tid)
    );
    drop(session_b);

    // Case C: dropping SessionHostGpu without shutdown drops inner on that thread.
    let dropped_c = Arc::new(AtomicBool::new(false));
    let drop_thread_c = Arc::new(Mutex::new(None));
    let host_c = Arc::new(RaceProbeHost::new(
        Arc::clone(&dropped_c),
        Arc::clone(&drop_thread_c),
    ));
    let session_c = SessionHostGpu::new(host_c);
    let dropper_tid = std::thread::spawn(move || {
        let tid = std::thread::current().id();
        drop(session_c);
        tid
    })
    .join()
    .unwrap();
    assert!(dropped_c.load(Ordering::Acquire));
    assert_eq!(
        *drop_thread_c.lock().unwrap_or_else(|p| p.into_inner()),
        Some(dropper_tid)
    );
}

#[test]
fn same_slot_collision_and_reentrant_leases_drop_cleanly_across_revoke() {
    let dropped = Arc::new(AtomicBool::new(false));
    let drop_thread = Arc::new(Mutex::new(None));
    let host = Arc::new(RaceProbeHost::new(
        Arc::clone(&dropped),
        Arc::clone(&drop_thread),
    ));
    let revocable = Arc::new(RevocableHost::new(host));

    // Two active leases on the exact same slot (re-entrancy or thread-slot sharing).
    let lease_a = revocable.acquire_in_slot(0).expect("open lease A");
    let lease_b = revocable.acquire_in_slot(0).expect("open lease B");
    assert_eq!(lease_a.fence_value(FenceId::new(1, 0)).unwrap(), 7);
    assert_eq!(lease_b.fence_value(FenceId::new(1, 0)).unwrap(), 7);

    // Revocation from another thread does not wait on the leases and drops the owner ref.
    let revoker = Arc::clone(&revocable);
    let owner_revoked = std::thread::spawn(move || {
        let owner = revoker.revoke().expect("first revoke wins");
        assert!(revoker.revoke().is_none());
        drop(owner);
    });
    owner_revoked.join().unwrap();

    assert!(revocable.is_revoked());
    assert!(revocable.acquire_in_slot(0).is_none());
    assert!(!dropped.load(Ordering::Acquire));

    // First lease drop keeps inner alive while second lease remains active.
    drop(lease_a);
    assert!(!dropped.load(Ordering::Acquire));
    assert_eq!(lease_b.fence_value(FenceId::new(1, 0)).unwrap(), 7);

    // Final lease drop releases slot 0's Arc and drops inner on this thread.
    let this_tid = std::thread::current().id();
    drop(lease_b);
    assert!(dropped.load(Ordering::Acquire));
    assert_eq!(
        *drop_thread.lock().unwrap_or_else(|p| p.into_inner()),
        Some(this_tid)
    );
}

#[test]
fn threads_sharing_a_slot_keep_the_host_until_the_last_of_them_returns() {
    const CALLERS: usize = 4;
    for round in 0..32usize {
        let dropped = Arc::new(AtomicBool::new(false));
        let drop_thread = Arc::new(Mutex::new(None));
        let host = Arc::new(RaceProbeHost::new(
            Arc::clone(&dropped),
            Arc::clone(&drop_thread),
        ));
        let weak = Arc::downgrade(&host);
        let revocable = RevocableHost::new(host);
        let start = BoundedBarrier::new(CALLERS + 1);

        std::thread::scope(|scope| {
            for _ in 0..CALLERS {
                scope.spawn(|| {
                    start.wait("one slot, caller");
                    // Every caller counts itself in and out of the same slot.
                    while let Some(lease) = revocable.acquire_in_slot(0) {
                        assert_eq!(lease.fence_value(FenceId::new(1, 0)).unwrap(), 7);
                    }
                });
            }
            scope.spawn(|| {
                start.wait("one slot, closer");
                for _ in 0..round {
                    std::thread::yield_now();
                }
                drop(revocable.revoke().expect("the only close"));
            });
        });

        assert!(dropped.load(Ordering::Acquire), "round {round}");
        assert_eq!(weak.strong_count(), 0, "round {round}");
    }
}

/// Fails on the prior `closed_call_line` implementation, which kept executing
/// `fetch_add(1)` on every refused call even after the log budget was exhausted.
#[test]
fn closed_call_log_stops_incrementing_counter_after_budget() {
    let session = SessionHostGpu::new(Arc::new(MockHost::new()) as Arc<dyn HostGpu>);
    assert!(session.shutdown());

    for _ in 0..(MAX_CLOSED_CALL_LINES + 128) {
        assert!(matches!(session.wait_idle(), Err(GpuError::DeviceLost)));
    }
    assert_eq!(
        session.refused_after_close.load(Ordering::Relaxed),
        MAX_CLOSED_CALL_LINES
    );
}

#[test]
fn distinct_threads_keep_stable_distinct_slots() {
    // Verify round-robin assignment gives zero collisions up to `SLOT_COUNT` threads
    // and wraps cleanly afterward, isolated from other parallel tests.
    let counter = AtomicUsize::new(0);
    let mut assigned = HashSet::new();
    for _ in 0..SLOT_COUNT {
        let slot = assign_slot(&counter);
        assert!(slot < SLOT_COUNT);
        assert!(assigned.insert(slot));
    }
    assert_eq!(assigned.len(), SLOT_COUNT);
    assert_eq!(assign_slot(&counter), 0);

    // Verify per-thread TLS caching stays stable across repeated calls on real threads.
    const THREADS: usize = 8;
    std::thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                let first = current_slot_index();
                let second = current_slot_index();
                assert_eq!(first, second);
                assert!(first < SLOT_COUNT);
            });
        }
    });
}

#[test]
fn split_resource_tracker_tracks_concurrent_families_and_release_order() {
    const PER_THREAD: usize = 64;
    let mock = Arc::new(TrackingMockHost::new());
    let session = Arc::new(SessionHostGpu::new(Arc::clone(&mock) as Arc<dyn HostGpu>));
    let rs = session
        .create_root_signature(&RootSignatureDesc {
            parameters: &[],
            static_samplers: &[],
        })
        .unwrap();

    let buf_desc = BufferDesc {
        size: 256,
        usage: BufferUsage::default(),
        memory: MemoryClass::Device,
        initial_state: ResourceState::Common,
    };
    let tex_desc = TextureDesc {
        dimension: TextureDimension::D2,
        format: Format::R8G8B8A8Unorm,
        width: 4,
        height: 4,
        depth: 1,
        mip_levels: 1,
        array_layers: 1,
        sample_count: 1,
        usage: TextureUsage::default(),
        memory: MemoryClass::Device,
        initial_state: ResourceState::Common,
    };

    let barrier = BoundedBarrier::new(4);
    std::thread::scope(|scope| {
        // Thread 1: buffers (leave half live).
        let s1 = Arc::clone(&session);
        let b1 = Arc::clone(&barrier);
        scope.spawn(move || {
            let _abort = b1.abort_guard();
            b1.wait("tracker buffers");
            for i in 0..PER_THREAD {
                let id = s1.create_buffer(&buf_desc).unwrap();
                if i % 2 == 0 {
                    s1.destroy_buffer(id);
                }
            }
        });

        // Thread 2: textures + views (leave 1 texture + 1 view live for release check).
        let s2 = Arc::clone(&session);
        let b2 = Arc::clone(&barrier);
        scope.spawn(move || {
            let _abort = b2.abort_guard();
            b2.wait("tracker textures");
            for i in 0..PER_THREAD {
                let t = s2.create_texture(&tex_desc).unwrap();
                let v = s2
                    .create_texture_view(&TextureViewDesc::level_zero(t, Format::R8G8B8A8Unorm))
                    .unwrap();
                if i + 1 < PER_THREAD {
                    s2.destroy_texture_view(v);
                    s2.destroy_texture(t);
                }
            }
        });

        // Thread 3: graphics + compute pipelines (leave 1 of each live).
        let s3 = Arc::clone(&session);
        let b3 = Arc::clone(&barrier);
        scope.spawn(move || {
            let _abort = b3.abort_guard();
            b3.wait("tracker pipelines");
            let vs = ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&[]), "main");
            let ps = ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&[]), "main");
            let cs = ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&[]), "main");
            let gfx = GraphicsPipelineDesc {
                root_signature: rs,
                vertex: vs,
                fragment: ps,
                vertices: &[],
                topology: PrimitiveTopology::TriangleList,
                render_targets: &[],
                depth_format: None,
                depth: DepthState::default(),
                raster: RasterState::default(),
                sample_count: 1,
            };
            let comp = ComputePipelineDesc {
                root_signature: rs,
                shader: cs,
                subgroup_size: None,
            };
            for i in 0..PER_THREAD {
                let gp = s3.create_graphics_pipeline(&gfx).unwrap();
                let cp = s3.create_compute_pipeline(&comp).unwrap();
                if i + 1 < PER_THREAD {
                    s3.destroy_graphics_pipeline(gp);
                    s3.destroy_compute_pipeline(cp);
                }
            }
        });

        // Thread 4: command lists + fences + heaps.
        let s4 = Arc::clone(&session);
        let b4 = Arc::clone(&barrier);
        scope.spawn(move || {
            let _abort = b4.abort_guard();
            b4.wait("tracker other");
            for _ in 0..PER_THREAD {
                let cl = s4.create_command_list(CommandListKind::Graphics).unwrap();
                let fence = s4.create_fence(0).unwrap();
                let heap = s4
                    .create_heap(&MemoryHeapDesc {
                        size: 4096,
                        memory: MemoryClass::Device,
                        alignment: 4096,
                    })
                    .unwrap();
                s4.destroy_command_list(cl);
                s4.destroy_fence(fence);
                s4.destroy_heap(heap);
            }
        });
    });

    let stats = session.resource_stats();
    assert_eq!(stats.buffers.created, PER_THREAD as u64);
    assert_eq!(stats.buffers.destroyed, (PER_THREAD / 2) as u64);
    assert_eq!(stats.buffers.live, (PER_THREAD / 2) as u64);
    assert_eq!(stats.live_buffer_bytes, (PER_THREAD / 2) as u64 * 256);
    assert_eq!(stats.textures.created, PER_THREAD as u64);
    assert_eq!(stats.textures.live, 1);
    assert_eq!(stats.texture_views.live, 1);
    assert_eq!(stats.live_image_views, 1);
    assert_eq!(stats.graphics_pipelines.live, 1);
    assert_eq!(stats.compute_pipelines.live, 1);
    assert_eq!(stats.command_lists.live, 0);
    assert_eq!(stats.fences.live, 0);
    assert_eq!(stats.heaps.live, 0);
    assert_eq!(stats.root_signatures.live, 1);

    mock.clear_events();
    assert!(session.shutdown_and_release_resources(false));
    let events = mock.snapshot_events();
    assert_eq!(events.len(), 4);
    assert!(matches!(
        events[0],
        TrackingHostEvent::DestroyGraphicsPipeline(_)
    ));
    assert!(matches!(
        events[1],
        TrackingHostEvent::DestroyComputePipeline(_)
    ));
    assert!(matches!(
        events[2],
        TrackingHostEvent::DestroyTextureView(_)
    ));
    assert!(matches!(events[3], TrackingHostEvent::DestroyTexture(_)));
    assert_eq!(session.resource_stats(), stats);
}

#[test]
fn submitted_list_count_tracks_submit_and_removal_without_stale_entries() {
    let session = SessionHostGpu::new(Arc::new(MockHost::new()) as Arc<dyn HostGpu>);
    let cl1 = CommandListId::new(1, 0);
    let cl2 = CommandListId::new(2, 0);

    assert_eq!(session.submitted_list_count.load(Ordering::Acquire), 0);
    assert!(!session.remove_submitted_list(cl1));

    session.note_submitted_lists(&[]);
    assert_eq!(session.submitted_list_count.load(Ordering::Acquire), 0);

    session.note_submitted_lists(&[cl1, cl2, cl1]);
    assert_eq!(session.submitted_list_count.load(Ordering::Acquire), 2);
    assert!(!session.remove_submitted_list(CommandListId::new(99, 0)));
    assert_eq!(session.submitted_list_count.load(Ordering::Acquire), 2);

    assert!(session.remove_submitted_list(cl1));
    assert_eq!(session.submitted_list_count.load(Ordering::Acquire), 1);
    assert!(!session.remove_submitted_list(cl1));
    assert_eq!(session.submitted_list_count.load(Ordering::Acquire), 1);

    assert!(session.remove_submitted_list(cl2));
    assert_eq!(session.submitted_list_count.load(Ordering::Acquire), 0);
    assert!(!session.remove_submitted_list(cl2));
}
