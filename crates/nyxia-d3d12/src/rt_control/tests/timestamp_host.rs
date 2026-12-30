//! A host with timestamp queries whose ticks a test chooses.

use super::*;

/// Custom `HostGpu` wrapper around `MockHost` enabling timestamp queries with deterministic
/// synthetic `(start_ticks, end_ticks)` injection and manual fence control.
pub(crate) struct TimestampTestHost {
    pub(super) inner: MockHost,
    pub(super) features: Features,
    pub(super) query_heaps_created: AtomicUsize,
    pub(super) query_heaps_destroyed: AtomicUsize,
    pub(super) write_timestamp_calls: AtomicUsize,
    pub(super) resolve_queries_calls: AtomicUsize,
    pub(super) dispatches_recorded: AtomicUsize,
    /// Fail the next submissions, one per count.
    pub(crate) fail_submits: AtomicUsize,
    /// Fail the next result copy.
    pub(crate) fail_next_resolve: AtomicBool,
    /// Submissions that carried no command list.
    pub(crate) signal_only_submits: AtomicUsize,
    pub(super) fence_values: Mutex<HashMap<FenceId, u64>>,
    pub(super) readback_addrs: Mutex<HashMap<u64, (BufferId, u64)>>,
    pub(super) next_delta_ticks: AtomicU64,
    /// When not zero, each timestamp written advances it by one delta and records it.
    pub(super) clock: AtomicU64,
    pub(super) written: Mutex<HashMap<u32, u64>>,
    pub(super) fail_fence_poll: AtomicBool,
    pub(super) fail_wait_idle: AtomicBool,
}

impl TimestampTestHost {
    /// From now on timestamps come from a clock that each write advances by one delta.
    pub(crate) fn use_clock(&self) {
        self.clock.store(1_000_000, Ordering::Release);
    }

    /// Let time pass between two timestamps.
    pub(crate) fn advance_clock(&self, ticks: u64) {
        self.clock.fetch_add(ticks, Ordering::AcqRel);
    }

    pub(crate) fn resolve_count(&self) -> usize {
        self.resolve_queries_calls.load(Ordering::Relaxed)
    }

    pub(crate) fn submissions(&self) -> u64 {
        self.inner.submissions()
    }

    /// Report every fence as passed.
    pub(crate) fn complete_all_fences(&self) {
        for value in self.fence_values.lock().unwrap().values_mut() {
            *value = u64::MAX;
        }
    }

    pub(crate) fn new(timestamps: bool, frequency: u64) -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.timestamps = timestamps;
        features.timestamp_frequency = frequency;
        Self {
            inner,
            features,
            query_heaps_created: AtomicUsize::new(0),
            query_heaps_destroyed: AtomicUsize::new(0),
            write_timestamp_calls: AtomicUsize::new(0),
            resolve_queries_calls: AtomicUsize::new(0),
            dispatches_recorded: AtomicUsize::new(0),
            fail_submits: AtomicUsize::new(0),
            fail_next_resolve: AtomicBool::new(false),
            signal_only_submits: AtomicUsize::new(0),
            fence_values: Mutex::new(HashMap::new()),
            readback_addrs: Mutex::new(HashMap::new()),
            next_delta_ticks: AtomicU64::new(1_000_000), // 1.0 ms at 1 GHz
            clock: AtomicU64::new(0),
            written: Mutex::new(HashMap::new()),
            fail_fence_poll: AtomicBool::new(false),
            fail_wait_idle: AtomicBool::new(false),
        }
    }

    pub(super) fn set_fence_value(&self, fence: FenceId, val: u64) {
        self.fence_values.lock().unwrap().insert(fence, val);
    }

    pub(super) fn set_next_delta_ticks(&self, ticks: u64) {
        self.next_delta_ticks.store(ticks, Ordering::Release);
    }
}

impl HostGpu for TimestampTestHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &Features {
        &self.features
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        let id = self.inner.create_buffer(desc)?;
        if desc.memory == MemoryClass::Readback
            && let Ok(addr) = self.inner.buffer_address(id)
        {
            self.readback_addrs
                .lock()
                .unwrap()
                .insert(addr, (id, desc.size));
        }
        Ok(id)
    }
    fn destroy_buffer(&self, id: BufferId) {
        self.inner.destroy_buffer(id);
    }
    fn buffer_desc(&self, id: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(id)
    }
    fn buffer_address(&self, id: BufferId) -> GpuResult<GpuAddress> {
        self.inner.buffer_address(id)
    }
    fn map_buffer(&self, id: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        self.inner.map_buffer(id, offset, size)
    }
    fn unmap_buffer(&self, range: MappedRange<'_>) {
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
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, id: TextureViewId) {
        self.inner.destroy_texture_view(id);
    }
    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, id: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(id);
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first_slot: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first_slot, descriptors)
    }
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, id: RootSignatureId) {
        self.inner.destroy_root_signature(id);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, id: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(id);
    }
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, id: ComputePipelineId) {
        self.inner.destroy_compute_pipeline(id);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, id: CommandListId) {
        self.inner.destroy_command_list(id);
    }
    fn reset_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(id)
    }
    fn begin_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(id)
    }
    fn end_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(id)
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.inner.barriers(list, barriers)
    }
    fn global_barriers(&self, list: CommandListId, barriers: &[GlobalBarrier]) -> GpuResult<()> {
        self.inner.global_barriers(list, barriers)
    }
    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.inner.copy_buffer(list, copy)
    }
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)
    }
    fn fill_buffer(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()> {
        self.inner.fill_buffer(list, fill)
    }
    fn clear_color_texture(
        &self,
        list: CommandListId,
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    ) -> GpuResult<()> {
        self.inner
            .clear_color_texture(list, texture, subresource, color)
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(list, view, color)
    }
    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }
    fn resolve_texture(&self, list: CommandListId, resolve: &TextureResolve) -> GpuResult<()> {
        self.inner.resolve_texture(list, resolve)
    }
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(list)
    }
    fn set_descriptor_heaps(
        &self,
        list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        self.inner.set_descriptor_heaps(list, heaps)
    }
    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(list, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(list, pipeline)
    }
    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.inner.set_root_constants(list, constants)
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.inner.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(list, table)
    }
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(list, scissors)
    }
    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(list, first_slot, views)
    }
    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.inner.set_index_buffer(list, view)
    }
    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.inner.draw(list, args)
    }
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.dispatches_recorded.fetch_add(1, Ordering::Relaxed);
        self.inner.dispatch(list, args)
    }
    fn draw_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.inner.draw_indirect(list, args)
    }
    fn draw_indexed_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.inner.draw_indexed_indirect(list, args)
    }
    fn dispatch_indirect(&self, list: CommandListId, address: GpuAddress) -> GpuResult<()> {
        self.dispatches_recorded.fetch_add(1, Ordering::Relaxed);
        self.inner.dispatch_indirect(list, address)
    }
    fn create_query_heap(&self, _desc: &QueryHeapDesc) -> GpuResult<QueryHeapId> {
        if !self.features.timestamps {
            return Err(GpuError::Unsupported("timestamps"));
        }
        let idx = self.query_heaps_created.fetch_add(1, Ordering::Relaxed) as u32 + 1;
        Ok(QueryHeapId::new(idx, 1))
    }
    fn destroy_query_heap(&self, _heap: QueryHeapId) {
        self.query_heaps_destroyed.fetch_add(1, Ordering::Relaxed);
    }
    fn reset_queries(&self, _list: CommandListId, _range: QueryRange) -> GpuResult<()> {
        Ok(())
    }
    fn write_timestamp(
        &self,
        _list: CommandListId,
        _heap: QueryHeapId,
        index: u32,
    ) -> GpuResult<()> {
        self.write_timestamp_calls.fetch_add(1, Ordering::Relaxed);
        if self.clock.load(Ordering::Acquire) != 0 {
            let step = self.next_delta_ticks.load(Ordering::Acquire);
            let now = self.clock.fetch_add(step, Ordering::AcqRel) + step;
            self.written.lock().unwrap().insert(index, now);
        }
        Ok(())
    }
    fn resolve_queries(
        &self,
        _list: CommandListId,
        range: QueryRange,
        destination: GpuAddress,
    ) -> GpuResult<()> {
        self.resolve_queries_calls.fetch_add(1, Ordering::Relaxed);
        if self.fail_next_resolve.swap(false, Ordering::AcqRel) {
            return Err(GpuError::OutOfRange);
        }
        for pair in 0..range.count / 2 {
            let destination = destination + u64::from(pair) * 16;
            let target = {
                let map = self.readback_addrs.lock().unwrap();
                map.iter().find_map(|(&base, &(buf_id, size))| {
                    if destination >= base && destination + 16 <= base + size {
                        Some((buf_id, destination - base))
                    } else {
                        None
                    }
                })
            };
            if let Some((buf_id, offset)) = target {
                let first = range.first + pair * 2;
                let (start, end) = if self.clock.load(Ordering::Acquire) != 0 {
                    let written = self.written.lock().unwrap();
                    (written[&first], written[&(first + 1)])
                } else {
                    let start: u64 = 10_000_000;
                    (start, start + self.next_delta_ticks.load(Ordering::Acquire))
                };
                let mut raw = [0u8; 16];
                raw[0..8].copy_from_slice(&start.to_le_bytes());
                raw[8..16].copy_from_slice(&end.to_le_bytes());
                let mut mapped = self.inner.map_buffer(buf_id, offset, 16)?;
                mapped.write(0, &raw)?;
                self.inner.unmap_buffer(mapped);
            }
        }
        Ok(())
    }
    fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
        let f = self.inner.create_fence(initial)?;
        self.fence_values.lock().unwrap().insert(f, initial);
        Ok(f)
    }
    fn destroy_fence(&self, id: FenceId) {
        self.fence_values.lock().unwrap().remove(&id);
        self.inner.destroy_fence(id);
    }
    fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
        if self.fail_fence_poll.load(Ordering::Acquire) {
            return Err(GpuError::DeviceLost);
        }
        Ok(self
            .fence_values
            .lock()
            .unwrap()
            .get(&id)
            .copied()
            .unwrap_or(0))
    }
    fn wait_fence(&self, id: FenceId, value: u64, _timeout_ns: Option<u64>) -> GpuResult<()> {
        if self.fence_value(id)? >= value {
            Ok(())
        } else {
            Err(GpuError::Timeout)
        }
    }
    fn submit(&self, submit: &SubmitDesc<'_>) -> GpuResult<()> {
        let failing = self
            .fail_submits
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1));
        if failing.is_ok() {
            return Err(GpuError::OutOfMemory);
        }
        if submit.command_lists.is_empty() {
            self.signal_only_submits.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.submit(submit)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        if self.fail_wait_idle.load(Ordering::Acquire) {
            return Err(GpuError::DeviceLost);
        }
        self.inner.wait_idle()
    }
    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, id: SwapchainId) {
        self.inner.destroy_swapchain(id);
    }
    fn swapchain_info(&self, id: SwapchainId) -> GpuResult<SwapchainInfo> {
        self.inner.swapchain_info(id)
    }
    fn resize_swapchain(
        &self,
        id: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<SwapchainInfo> {
        self.inner.resize_swapchain(id, width, height)
    }
    fn acquire_next_image(
        &self,
        id: SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<AcquiredImage> {
        self.inner.acquire_next_image(id, timeout_ns)
    }
    fn present(&self, id: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
        self.inner.present(id, image)
    }
}
