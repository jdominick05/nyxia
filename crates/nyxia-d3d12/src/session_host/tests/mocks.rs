use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferTextureCopy, CommandListKind, DescriptorTable,
    DispatchArgs, DrawArgs, DrawIndexedArgs, IndexBufferView, IndirectArgs, RenderPassDesc,
    RootConstants, RootDescriptor, ScissorRect, SubmitDesc, TextureCopy, VertexBufferView,
    Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, Api, DeviceInfo, Features, MemoryBudgetUsage};
use gantry_host_api::execution::GlobalBarrier;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPipelineDescEx, MeshPipelineDesc,
    MeshPipelineDescEx, RootSignatureDesc, RootSignatureDescEx,
};
use gantry_host_api::query::QueryHeapDesc;
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MemoryHeapDesc, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
    GraphicsPipelineId, HeapId, HostGpu, HostToken, MappedRange, QueryHeapId, RootSignatureId,
    SwapchainId, TextureId, TextureViewId,
};

pub(super) struct CountingMockHost {
    adapter: AdapterInfo,
    features: Features,
    device_info: DeviceInfo,
    token: HostToken,
    wait_idle_calls: Arc<AtomicUsize>,
    dropped: Arc<AtomicBool>,
    import_alignment: Option<u64>,
    pub(super) memory_budget_usage: Option<MemoryBudgetUsage>,
    mapping_buf: Mutex<Vec<u8>>,
    pub(super) wait_fence_entered: Option<mpsc::Sender<()>>,
    pub(super) wait_fence_release: Option<Mutex<mpsc::Receiver<()>>>,
    pub(super) destroy_calls: Arc<AtomicUsize>,
    pub(super) unmap_calls: Arc<AtomicUsize>,
    pub(super) signal_fence_calls: Arc<Mutex<Vec<(FenceId, u64)>>>,
    pub(super) write_descriptor_runs_calls: Arc<Mutex<Vec<(DescriptorHeapId, Vec<(u32, usize)>)>>>,
}

impl CountingMockHost {
    pub(super) fn new(
        token: HostToken,
        wait_idle_calls: Arc<AtomicUsize>,
        dropped: Arc<AtomicBool>,
    ) -> Self {
        Self {
            adapter: AdapterInfo::new("Synthetic Test Adapter", 0x1002, 0x73DF, Api::Vulkan),
            features: Features {
                indirect_draws: true,
                queries: true,
                ..Features::default()
            },
            device_info: DeviceInfo {
                api_version: (1, 3),
                driver_version: (1, 0),
                unified_memory: false,
                memory_budget: 1024 * 1024,
            },
            token,
            wait_idle_calls,
            dropped,
            import_alignment: Some(4096),
            memory_budget_usage: Some(MemoryBudgetUsage {
                device_local_usage: 256 * 1024,
                device_local_budget: 1024 * 1024,
            }),
            mapping_buf: Mutex::new(vec![0u8; 64]),
            wait_fence_entered: None,
            wait_fence_release: None,
            destroy_calls: Arc::new(AtomicUsize::new(0)),
            unmap_calls: Arc::new(AtomicUsize::new(0)),
            signal_fence_calls: Arc::new(Mutex::new(Vec::new())),
            write_descriptor_runs_calls: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

impl Drop for CountingMockHost {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Release);
    }
}

impl HostGpu for CountingMockHost {
    fn adapter_info(&self) -> &AdapterInfo {
        &self.adapter
    }

    fn device_info(&self) -> DeviceInfo {
        self.device_info
    }

    fn features(&self) -> &Features {
        &self.features
    }

    fn create_buffer(&self, _desc: &BufferDesc) -> GpuResult<BufferId> {
        Ok(BufferId::new(1, 0))
    }

    fn destroy_buffer(&self, _buffer: BufferId) {
        self.destroy_calls.fetch_add(1, Ordering::Relaxed);
    }

    fn buffer_desc(&self, _buffer: BufferId) -> GpuResult<BufferDesc> {
        Err(GpuError::InvalidHandle)
    }

    fn buffer_address(&self, _buffer: BufferId) -> GpuResult<GpuAddress> {
        Ok(0x1000)
    }

    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        let mut buf = self.mapping_buf.lock().unwrap();
        let end = (offset + size) as usize;
        if end > buf.len() {
            buf.resize(end, 0);
        }
        let addr = buf.as_mut_ptr() as usize + offset as usize;
        Ok(unsafe { MappedRange::new(buffer, offset, size, addr, self.token) })
    }

    fn unmap_buffer(&self, range: MappedRange<'_>) {
        if range.host() == self.token {
            self.unmap_calls.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn create_texture(&self, _desc: &TextureDesc) -> GpuResult<TextureId> {
        Ok(TextureId::new(1, 0))
    }

    fn destroy_texture(&self, _texture: TextureId) {
        self.destroy_calls.fetch_add(1, Ordering::Relaxed);
    }

    fn texture_desc(&self, _texture: TextureId) -> GpuResult<TextureDesc> {
        Err(GpuError::InvalidHandle)
    }

    fn create_texture_view(&self, _desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        Ok(TextureViewId::new(1, 0))
    }

    fn destroy_texture_view(&self, _view: TextureViewId) {
        self.destroy_calls.fetch_add(1, Ordering::Relaxed);
    }

    fn create_descriptor_heap(&self, _desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        Ok(DescriptorHeapId::new(1, 0))
    }

    fn destroy_descriptor_heap(&self, _heap: DescriptorHeapId) {
        self.destroy_calls.fetch_add(1, Ordering::Relaxed);
    }

    fn write_descriptors(
        &self,
        _heap: DescriptorHeapId,
        _first: u32,
        _descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        Ok(())
    }

    fn write_descriptor_runs(
        &self,
        heap: DescriptorHeapId,
        runs: &[(u32, &[Descriptor])],
    ) -> GpuResult<()> {
        self.write_descriptor_runs_calls.lock().unwrap().push((
            heap,
            runs.iter().map(|&(first, d)| (first, d.len())).collect(),
        ));
        Ok(())
    }

    fn copy_descriptors(&self, _copies: &[DescriptorCopy]) -> GpuResult<()> {
        Ok(())
    }

    fn descriptors_written(&self, _range: DescriptorRange) {}

    fn create_root_signature(&self, _desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        Ok(RootSignatureId::new(1, 0))
    }

    fn destroy_root_signature(&self, _signature: RootSignatureId) {
        self.destroy_calls.fetch_add(1, Ordering::Relaxed);
    }

    fn create_graphics_pipeline(
        &self,
        _desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        Ok(GraphicsPipelineId::new(1, 0))
    }

    fn destroy_graphics_pipeline(&self, _pipeline: GraphicsPipelineId) {
        self.destroy_calls.fetch_add(1, Ordering::Relaxed);
    }

    fn create_compute_pipeline(
        &self,
        _desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        Ok(ComputePipelineId::new(1, 0))
    }

    fn destroy_compute_pipeline(&self, _pipeline: ComputePipelineId) {
        self.destroy_calls.fetch_add(1, Ordering::Relaxed);
    }

    fn create_command_list(&self, _kind: CommandListKind) -> GpuResult<CommandListId> {
        Ok(CommandListId::new(1, 0))
    }

    fn destroy_command_list(&self, _list: CommandListId) {
        self.destroy_calls.fetch_add(1, Ordering::Relaxed);
    }

    fn begin_command_list(&self, _list: CommandListId) -> GpuResult<()> {
        Ok(())
    }

    fn end_command_list(&self, _list: CommandListId) -> GpuResult<()> {
        Ok(())
    }

    fn reset_command_list(&self, _list: CommandListId) -> GpuResult<()> {
        Ok(())
    }

    fn barriers(&self, _list: CommandListId, _barriers: &[Barrier]) -> GpuResult<()> {
        Ok(())
    }

    fn copy_buffer(&self, _list: CommandListId, _copy: &BufferCopy) -> GpuResult<()> {
        Ok(())
    }

    fn copy_texture(&self, _list: CommandListId, _copy: &TextureCopy) -> GpuResult<()> {
        Ok(())
    }

    fn copy_buffer_to_texture(
        &self,
        _list: CommandListId,
        _copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        Ok(())
    }

    fn copy_texture_to_buffer(
        &self,
        _list: CommandListId,
        _copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        Ok(())
    }

    fn clear_render_target(
        &self,
        _list: CommandListId,
        _view: TextureViewId,
        _color: [f32; 4],
    ) -> GpuResult<()> {
        Ok(())
    }

    fn clear_depth_stencil(
        &self,
        _list: CommandListId,
        _view: TextureViewId,
        _depth: f32,
        _stencil: u8,
    ) -> GpuResult<()> {
        Ok(())
    }

    fn begin_render_pass(&self, _list: CommandListId, _desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        Ok(())
    }

    fn end_render_pass(&self, _list: CommandListId) -> GpuResult<()> {
        Ok(())
    }

    fn set_viewports(&self, _list: CommandListId, _viewports: &[Viewport]) -> GpuResult<()> {
        Ok(())
    }

    fn set_scissors(&self, _list: CommandListId, _scissors: &[ScissorRect]) -> GpuResult<()> {
        Ok(())
    }

    fn bind_graphics_pipeline(
        &self,
        _list: CommandListId,
        _pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        Ok(())
    }

    fn bind_compute_pipeline(
        &self,
        _list: CommandListId,
        _pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        Ok(())
    }

    fn set_root_constants(
        &self,
        _list: CommandListId,
        _constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        Ok(())
    }

    fn set_root_descriptor(
        &self,
        _list: CommandListId,
        _descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        Ok(())
    }

    fn set_descriptor_table(
        &self,
        _list: CommandListId,
        _table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        Ok(())
    }

    fn set_vertex_buffers(
        &self,
        _list: CommandListId,
        _first_slot: u32,
        _views: &[VertexBufferView],
    ) -> GpuResult<()> {
        Ok(())
    }

    fn set_index_buffer(&self, _list: CommandListId, _view: IndexBufferView) -> GpuResult<()> {
        Ok(())
    }

    fn draw(&self, _list: CommandListId, _args: DrawArgs) -> GpuResult<()> {
        Ok(())
    }

    fn draw_indexed(&self, _list: CommandListId, _args: DrawIndexedArgs) -> GpuResult<()> {
        Ok(())
    }

    fn dispatch(&self, _list: CommandListId, _args: DispatchArgs) -> GpuResult<()> {
        Ok(())
    }

    fn create_fence(&self, _initial_value: u64) -> GpuResult<FenceId> {
        Ok(FenceId::new(1, 0))
    }

    fn destroy_fence(&self, _fence: FenceId) {
        self.destroy_calls.fetch_add(1, Ordering::Relaxed);
    }

    fn fence_value(&self, _fence: FenceId) -> GpuResult<u64> {
        Ok(7)
    }

    fn submit(&self, _desc: &SubmitDesc<'_>) -> GpuResult<()> {
        Ok(())
    }

    fn wait_fence(&self, _fence: FenceId, _value: u64, _timeout_ns: Option<u64>) -> GpuResult<()> {
        if let Some(entered) = &self.wait_fence_entered {
            let _ = entered.send(());
        }
        if let Some(release) = &self.wait_fence_release {
            let _ = release
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .recv_timeout(nyxia_os::test_wait::DEFAULT_TIMEOUT);
        }
        Ok(())
    }

    fn signal_fence(&self, fence: FenceId, value: u64) -> GpuResult<()> {
        self.signal_fence_calls.lock().unwrap().push((fence, value));
        Ok(())
    }

    fn wait_idle(&self) -> GpuResult<()> {
        self.wait_idle_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn create_swapchain(&self, _desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        Ok(SwapchainId::new(1, 0))
    }

    fn destroy_swapchain(&self, _swapchain: SwapchainId) {
        self.destroy_calls.fetch_add(1, Ordering::Relaxed);
    }

    fn swapchain_info(&self, _swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
        Err(GpuError::InvalidHandle)
    }

    fn acquire_next_image(
        &self,
        _swapchain: SwapchainId,
        _timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        Err(GpuError::InvalidHandle)
    }

    fn present(&self, _swapchain: SwapchainId, _image: AcquiredImage) -> GpuResult<PresentResult> {
        Ok(PresentResult {
            out_of_date: false,
            suboptimal: false,
        })
    }

    fn resize_swapchain(
        &self,
        _swapchain: SwapchainId,
        _width: u32,
        _height: u32,
    ) -> GpuResult<SwapchainInfo> {
        Err(GpuError::InvalidHandle)
    }

    fn draw_indirect(&self, _list: CommandListId, _args: IndirectArgs) -> GpuResult<()> {
        Ok(())
    }

    fn create_query_heap(&self, _desc: &QueryHeapDesc) -> GpuResult<QueryHeapId> {
        Ok(QueryHeapId::new(1, 0))
    }

    fn global_barriers(&self, _list: CommandListId, _barriers: &[GlobalBarrier]) -> GpuResult<()> {
        Ok(())
    }

    fn clear_depth_stencil_planes(
        &self,
        _list: CommandListId,
        _view: TextureViewId,
        _depth: Option<f32>,
        _stencil: Option<u8>,
    ) -> GpuResult<()> {
        Ok(())
    }

    fn host_memory_import_alignment(&self) -> Option<u64> {
        self.import_alignment
    }

    fn memory_budget_usage(&self) -> Option<MemoryBudgetUsage> {
        self.memory_budget_usage
    }

    fn memory_stats(&self) -> Option<gantry_host_api::HostMemoryStats> {
        Some(gantry_host_api::HostMemoryStats {
            live_image_count: 7,
            ..Default::default()
        })
    }

    fn fill_buffer(&self, _list: CommandListId, _fill: &BufferFill) -> GpuResult<()> {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TrackingHostEvent {
    WaitIdle,
    DestroyBuffer(BufferId),
    DestroyTexture(TextureId),
    DestroyTextureView(TextureViewId),
    DestroyDescriptorHeap(DescriptorHeapId),
    DestroyRootSignature(RootSignatureId),
    DestroyGraphicsPipeline(GraphicsPipelineId),
    DestroyComputePipeline(ComputePipelineId),
    DestroyCommandList(CommandListId),
    DestroyFence(FenceId),
    DestroyHeap(HeapId),
}

pub(super) struct TrackingMockHost {
    adapter: AdapterInfo,
    features: Features,
    device_info: DeviceInfo,
    next_id: std::sync::atomic::AtomicU32,
    pub(super) fail_creates: AtomicBool,
    pub(super) reuse_id: std::sync::atomic::AtomicU32,
    events: Mutex<Vec<TrackingHostEvent>>,
    dropped: Arc<AtomicBool>,
}

impl TrackingMockHost {
    pub(super) fn new() -> Self {
        Self::with_dropped(Arc::new(AtomicBool::new(false)))
    }

    pub(super) fn with_dropped(dropped: Arc<AtomicBool>) -> Self {
        Self {
            adapter: AdapterInfo::new("Tracking Test Adapter", 0x1002, 0x73DF, Api::Vulkan),
            features: Features::default(),
            device_info: DeviceInfo {
                api_version: (1, 3),
                driver_version: (1, 0),
                unified_memory: false,
                memory_budget: 64 * 1024 * 1024,
            },
            next_id: std::sync::atomic::AtomicU32::new(1),
            fail_creates: AtomicBool::new(false),
            reuse_id: std::sync::atomic::AtomicU32::new(0),
            events: Mutex::new(Vec::new()),
            dropped,
        }
    }

    fn record(&self, event: TrackingHostEvent) {
        self.events.lock().unwrap().push(event);
    }

    pub(super) fn clear_events(&self) {
        self.events.lock().unwrap().clear();
    }

    pub(super) fn snapshot_events(&self) -> Vec<TrackingHostEvent> {
        self.events.lock().unwrap().clone()
    }

    fn alloc_id(&self) -> GpuResult<u32> {
        if self.fail_creates.load(Ordering::Relaxed) {
            return Err(GpuError::OutOfMemory);
        }
        let reused = self.reuse_id.load(Ordering::Relaxed);
        if reused != 0 {
            return Ok(reused);
        }
        Ok(self.next_id.fetch_add(1, Ordering::Relaxed))
    }
}

impl Drop for TrackingMockHost {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Release);
    }
}

impl HostGpu for TrackingMockHost {
    fn adapter_info(&self) -> &AdapterInfo {
        &self.adapter
    }

    fn device_info(&self) -> DeviceInfo {
        self.device_info
    }

    fn features(&self) -> &Features {
        &self.features
    }

    fn create_buffer(&self, _desc: &BufferDesc) -> GpuResult<BufferId> {
        Ok(BufferId::new(self.alloc_id()?, 0))
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        self.record(TrackingHostEvent::DestroyBuffer(buffer));
    }

    fn buffer_desc(&self, _buffer: BufferId) -> GpuResult<BufferDesc> {
        Err(GpuError::InvalidHandle)
    }

    fn buffer_address(&self, _buffer: BufferId) -> GpuResult<GpuAddress> {
        Ok(0x1000)
    }

    fn map_buffer(
        &self,
        _buffer: BufferId,
        _offset: u64,
        _size: u64,
    ) -> GpuResult<MappedRange<'_>> {
        Err(GpuError::Unsupported("not used"))
    }

    fn unmap_buffer(&self, _range: MappedRange<'_>) {}

    fn create_texture(&self, _desc: &TextureDesc) -> GpuResult<TextureId> {
        Ok(TextureId::new(self.alloc_id()?, 0))
    }

    fn destroy_texture(&self, texture: TextureId) {
        self.record(TrackingHostEvent::DestroyTexture(texture));
    }

    fn texture_desc(&self, _texture: TextureId) -> GpuResult<TextureDesc> {
        Err(GpuError::InvalidHandle)
    }

    fn create_texture_view(&self, _desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        Ok(TextureViewId::new(self.alloc_id()?, 0))
    }

    fn destroy_texture_view(&self, view: TextureViewId) {
        self.record(TrackingHostEvent::DestroyTextureView(view));
    }

    fn create_descriptor_heap(&self, _desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        Ok(DescriptorHeapId::new(self.alloc_id()?, 0))
    }

    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.record(TrackingHostEvent::DestroyDescriptorHeap(heap));
    }

    fn write_descriptors(
        &self,
        _heap: DescriptorHeapId,
        _first: u32,
        _descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        Ok(())
    }

    fn copy_descriptors(&self, _copies: &[DescriptorCopy]) -> GpuResult<()> {
        Ok(())
    }

    fn descriptors_written(&self, _range: DescriptorRange) {}

    fn create_root_signature(&self, _desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        Ok(RootSignatureId::new(self.alloc_id()?, 0))
    }

    fn create_root_signature_ex(
        &self,
        _desc: &RootSignatureDescEx<'_>,
    ) -> GpuResult<RootSignatureId> {
        Ok(RootSignatureId::new(self.alloc_id()?, 0))
    }

    fn destroy_root_signature(&self, signature: RootSignatureId) {
        self.record(TrackingHostEvent::DestroyRootSignature(signature));
    }

    fn create_graphics_pipeline(
        &self,
        _desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        Ok(GraphicsPipelineId::new(self.alloc_id()?, 0))
    }

    fn create_graphics_pipeline_ex(
        &self,
        _desc: &GraphicsPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        Ok(GraphicsPipelineId::new(self.alloc_id()?, 0))
    }

    fn create_mesh_pipeline(&self, _desc: &MeshPipelineDesc<'_>) -> GpuResult<GraphicsPipelineId> {
        Ok(GraphicsPipelineId::new(self.alloc_id()?, 0))
    }

    fn create_mesh_pipeline_ex(
        &self,
        _desc: &MeshPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        Ok(GraphicsPipelineId::new(self.alloc_id()?, 0))
    }

    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.record(TrackingHostEvent::DestroyGraphicsPipeline(pipeline));
    }

    fn create_compute_pipeline(
        &self,
        _desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        Ok(ComputePipelineId::new(self.alloc_id()?, 0))
    }

    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        self.record(TrackingHostEvent::DestroyComputePipeline(pipeline));
    }

    fn create_command_list(&self, _kind: CommandListKind) -> GpuResult<CommandListId> {
        Ok(CommandListId::new(self.alloc_id()?, 0))
    }

    fn destroy_command_list(&self, list: CommandListId) {
        self.record(TrackingHostEvent::DestroyCommandList(list));
    }

    fn begin_command_list(&self, _list: CommandListId) -> GpuResult<()> {
        Ok(())
    }

    fn end_command_list(&self, _list: CommandListId) -> GpuResult<()> {
        Ok(())
    }

    fn reset_command_list(&self, _list: CommandListId) -> GpuResult<()> {
        Ok(())
    }

    fn barriers(&self, _list: CommandListId, _barriers: &[Barrier]) -> GpuResult<()> {
        Ok(())
    }

    fn copy_buffer(&self, _list: CommandListId, _copy: &BufferCopy) -> GpuResult<()> {
        Ok(())
    }

    fn copy_texture(&self, _list: CommandListId, _copy: &TextureCopy) -> GpuResult<()> {
        Ok(())
    }

    fn copy_buffer_to_texture(
        &self,
        _list: CommandListId,
        _copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        Ok(())
    }

    fn copy_texture_to_buffer(
        &self,
        _list: CommandListId,
        _copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        Ok(())
    }

    fn clear_render_target(
        &self,
        _list: CommandListId,
        _view: TextureViewId,
        _color: [f32; 4],
    ) -> GpuResult<()> {
        Ok(())
    }

    fn clear_depth_stencil(
        &self,
        _list: CommandListId,
        _view: TextureViewId,
        _depth: f32,
        _stencil: u8,
    ) -> GpuResult<()> {
        Ok(())
    }

    fn begin_render_pass(&self, _list: CommandListId, _desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        Ok(())
    }

    fn end_render_pass(&self, _list: CommandListId) -> GpuResult<()> {
        Ok(())
    }

    fn set_viewports(&self, _list: CommandListId, _viewports: &[Viewport]) -> GpuResult<()> {
        Ok(())
    }

    fn set_scissors(&self, _list: CommandListId, _scissors: &[ScissorRect]) -> GpuResult<()> {
        Ok(())
    }

    fn bind_graphics_pipeline(
        &self,
        _list: CommandListId,
        _pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        Ok(())
    }

    fn bind_compute_pipeline(
        &self,
        _list: CommandListId,
        _pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        Ok(())
    }

    fn set_root_constants(
        &self,
        _list: CommandListId,
        _constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        Ok(())
    }

    fn set_root_descriptor(
        &self,
        _list: CommandListId,
        _descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        Ok(())
    }

    fn set_descriptor_table(
        &self,
        _list: CommandListId,
        _table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        Ok(())
    }

    fn set_vertex_buffers(
        &self,
        _list: CommandListId,
        _first_slot: u32,
        _views: &[VertexBufferView],
    ) -> GpuResult<()> {
        Ok(())
    }

    fn set_index_buffer(&self, _list: CommandListId, _view: IndexBufferView) -> GpuResult<()> {
        Ok(())
    }

    fn draw(&self, _list: CommandListId, _args: DrawArgs) -> GpuResult<()> {
        Ok(())
    }

    fn draw_indexed(&self, _list: CommandListId, _args: DrawIndexedArgs) -> GpuResult<()> {
        Ok(())
    }

    fn dispatch(&self, _list: CommandListId, _args: DispatchArgs) -> GpuResult<()> {
        Ok(())
    }

    fn create_fence(&self, _initial_value: u64) -> GpuResult<FenceId> {
        Ok(FenceId::new(self.alloc_id()?, 0))
    }

    fn destroy_fence(&self, fence: FenceId) {
        self.record(TrackingHostEvent::DestroyFence(fence));
    }

    fn fence_value(&self, _fence: FenceId) -> GpuResult<u64> {
        Ok(0)
    }

    fn submit(&self, _desc: &SubmitDesc<'_>) -> GpuResult<()> {
        Ok(())
    }

    fn wait_fence(&self, _fence: FenceId, _value: u64, _timeout_ns: Option<u64>) -> GpuResult<()> {
        Ok(())
    }

    fn wait_idle(&self) -> GpuResult<()> {
        self.record(TrackingHostEvent::WaitIdle);
        Ok(())
    }

    fn create_swapchain(&self, _desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        Ok(SwapchainId::new(self.alloc_id()?, 0))
    }

    fn destroy_swapchain(&self, _swapchain: SwapchainId) {}

    fn swapchain_info(&self, _swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
        Err(GpuError::InvalidHandle)
    }

    fn acquire_next_image(
        &self,
        _swapchain: SwapchainId,
        _timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        Err(GpuError::InvalidHandle)
    }

    fn present(&self, _swapchain: SwapchainId, _image: AcquiredImage) -> GpuResult<PresentResult> {
        Ok(PresentResult {
            out_of_date: false,
            suboptimal: false,
        })
    }

    fn resize_swapchain(
        &self,
        _swapchain: SwapchainId,
        _width: u32,
        _height: u32,
    ) -> GpuResult<SwapchainInfo> {
        Err(GpuError::InvalidHandle)
    }

    fn create_reserved_buffer(&self, _desc: &BufferDesc) -> GpuResult<BufferId> {
        Ok(BufferId::new(self.alloc_id()?, 0))
    }

    fn create_reserved_texture(&self, _desc: &TextureDesc) -> GpuResult<TextureId> {
        Ok(TextureId::new(self.alloc_id()?, 0))
    }

    fn create_heap(&self, _desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
        Ok(HeapId::new(self.alloc_id()?, 0))
    }

    fn destroy_heap(&self, heap: HeapId) {
        self.record(TrackingHostEvent::DestroyHeap(heap));
    }

    fn create_placed_buffer(
        &self,
        _heap: HeapId,
        _offset: u64,
        _desc: &BufferDesc,
    ) -> GpuResult<BufferId> {
        Ok(BufferId::new(self.alloc_id()?, 0))
    }

    fn create_placed_texture(
        &self,
        _heap: HeapId,
        _offset: u64,
        _desc: &TextureDesc,
    ) -> GpuResult<TextureId> {
        Ok(TextureId::new(self.alloc_id()?, 0))
    }

    unsafe fn import_host_buffer(
        &self,
        _desc: &BufferDesc,
        _host_ptr: usize,
    ) -> GpuResult<BufferId> {
        Ok(BufferId::new(self.alloc_id()?, 0))
    }
}
