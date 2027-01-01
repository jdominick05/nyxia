//! A submission whose lists set no descriptor heap is not synced, and the guest's plain stores
//! made meanwhile reach the host with the next submission that sets one.

use super::*;

#[test]
fn a_slot_overwritten_before_a_list_that_sets_a_heap_reaches_the_host() {
    let host = Arc::new(MirrorTestHost::new());
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let staging = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, 0);
    let visible = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    let heap = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, visible);
    let samplers = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 4, visible);
    let host_heap = heap.state.entry.host_heap_id().unwrap();

    let buffer = host
        .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT))
        .unwrap();
    let address = host.buffer_address(buffer).unwrap();
    dev.state.buffer_addrs.insert(address, 512, buffer);
    for (index, size) in [256u32, 128].into_iter().enumerate() {
        let slot = staging.state.entry.cpu_base() + index * DESCRIPTOR_HANDLE_INCREMENT;
        write_test_cbv(&dev, address, size, slot);
    }
    // The guest stores a token into the shader-visible heap with no call the runtime sees.
    let store = |token: usize| unsafe {
        std::ptr::copy_nonoverlapping(
            (staging.state.entry.cpu_base() + token * DESCRIPTOR_HANDLE_INCREMENT) as *const u8,
            heap.state.entry.cpu_base() as *mut u8,
            DESCRIPTOR_HANDLE_INCREMENT,
        );
    };

    let queue = crate::queue::new_command_queue_for_origin_with_descriptors(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&dev.state.upload_tracker),
        Arc::clone(&dev.state.descriptors),
        D3D12_COMMAND_QUEUE_DESC::default(),
        DeviceOrigin::Xbox,
    );
    let execute = |heaps: &[*mut c_void], directly_indexed: bool| {
        let list = crate::cmdlist::new_xbox_command_list(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            Arc::clone(&dev.state.descriptors),
            Arc::clone(&dev.state.buffer_addrs),
            Arc::clone(&dev.state.dual_depth_uav_textures),
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .unwrap();
        if directly_indexed {
            list.state.set_uses_directly_indexed_heap_for_test(true);
        }
        // SAFETY: the list and queue are live, and `heaps` holds live heap objects.
        unsafe {
            if !heaps.is_empty() {
                let count = heaps.len() as u32;
                // An Xbox list has its own slot layout.
                let vtbl = &*(list.vtbl as *const crate::cmdlist::ID3D12GraphicsCommandListVtbl
                    as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
                (vtbl.set_descriptor_heaps)(list.as_void_ptr(), count, heaps.as_ptr());
            }
            assert_eq!(((*list.vtbl).close)(list.as_void_ptr()), S_OK);
            let lists = [list.as_void_ptr()];
            ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
        }
    };
    let written = |size| Descriptor::Buffer(BufferView::structured(address, size, 16));

    store(0);
    execute(&[], false);
    assert_eq!(host.write_count(host_heap, 0), 0);
    store(1);
    execute(&[], false);
    assert_eq!(host.write_count(host_heap, 0), 0);
    // Bare `SetDescriptorHeaps` with no bound tables and no directly-indexed draw/dispatch skips
    // full heap scans as well.
    execute(&[samplers.as_void_ptr()], false);
    assert_eq!(host.write_count(host_heap, 0), 0);
    execute(&[heap.as_void_ptr()], false);
    assert_eq!(host.write_count(host_heap, 0), 0);
    // Once a directly-indexed submission runs (without `descriptor_heap_roots`), the fail-safe
    // full scan mirrors the overwritten slot.
    execute(&[samplers.as_void_ptr()], true);
    assert_eq!(host.last_write(host_heap, 0), Some(written(128)));
    assert_eq!(host.write_count(host_heap, 0), 1);
    store(0);
    execute(&[heap.as_void_ptr()], true);
    assert_eq!(host.last_write(host_heap, 0), Some(written(256)));
    host.destroy_buffer(buffer);
}

#[test]
fn filtered_submit_sync_scans_only_bound_heaps_when_descriptor_heap_roots_enabled() {
    struct HeapRootsHost {
        inner: MirrorTestHost,
        features: Features,
    }
    impl HostGpu for HeapRootsHost {
        fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &Features {
            &self.features
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, id: RootSignatureId) {
            self.inner.destroy_root_signature(id);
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
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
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
        fn begin_command_list(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(id)
        }
        fn end_command_list(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(id)
        }
        fn reset_command_list(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(id)
        }
        fn set_descriptor_heaps(
            &self,
            id: CommandListId,
            heaps: &[DescriptorHeapId],
        ) -> GpuResult<()> {
            self.inner.set_descriptor_heaps(id, heaps)
        }
        fn barriers(&self, id: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(id, barriers)
        }
        fn copy_buffer(&self, id: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(id, copy)
        }
        fn copy_texture(&self, id: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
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
            view: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(id, view, color)
        }
        fn clear_depth_stencil(
            &self,
            id: CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(id, view, depth, stencil)
        }
        fn begin_render_pass(&self, id: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
            self.inner.begin_render_pass(id, desc)
        }
        fn end_render_pass(&self, id: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(id)
        }
        fn set_viewports(&self, id: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(id, viewports)
        }
        fn set_scissors(&self, id: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(id, scissors)
        }
        fn bind_graphics_pipeline(
            &self,
            id: CommandListId,
            pipe: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(id, pipe)
        }
        fn bind_compute_pipeline(
            &self,
            id: CommandListId,
            pipe: ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(id, pipe)
        }
        fn set_root_constants(
            &self,
            id: CommandListId,
            constants: RootConstants<'_>,
        ) -> GpuResult<()> {
            self.inner.set_root_constants(id, constants)
        }
        fn set_root_descriptor(
            &self,
            id: CommandListId,
            descriptor: RootDescriptor,
        ) -> GpuResult<()> {
            self.inner.set_root_descriptor(id, descriptor)
        }
        fn set_descriptor_table(
            &self,
            id: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(id, table)
        }
        fn set_vertex_buffers(
            &self,
            id: CommandListId,
            first_slot: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(id, first_slot, views)
        }
        fn set_index_buffer(&self, id: CommandListId, view: IndexBufferView) -> GpuResult<()> {
            self.inner.set_index_buffer(id, view)
        }
        fn draw(&self, id: CommandListId, args: DrawArgs) -> GpuResult<()> {
            self.inner.draw(id, args)
        }
        fn draw_indexed(&self, id: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
            self.inner.draw_indexed(id, args)
        }
        fn dispatch(&self, id: CommandListId, args: DispatchArgs) -> GpuResult<()> {
            self.inner.dispatch(id, args)
        }
        fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial)
        }
        fn destroy_fence(&self, id: FenceId) {
            self.inner.destroy_fence(id);
        }
        fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(id)
        }
        fn wait_fence(&self, id: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(id, value, timeout_ns)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_idle(&self) -> GpuResult<()> {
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
        fn resize_swapchain(
            &self,
            id: SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<SwapchainInfo> {
            self.inner.resize_swapchain(id, width, height)
        }
    }

    let inner = MirrorTestHost::new();
    let mut features = inner.features().clone();
    features.descriptor_heap_roots = true;
    let host = Arc::new(HeapRootsHost { inner, features });
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let staging = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, 0);
    let visible = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    let heap = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, visible);
    let samplers = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 4, visible);
    let host_heap = heap.state.entry.host_heap_id().unwrap();

    let buffer = host
        .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT))
        .unwrap();
    let address = host.buffer_address(buffer).unwrap();
    dev.state.buffer_addrs.insert(address, 512, buffer);
    for (index, size) in [256u32, 128].into_iter().enumerate() {
        let slot = staging.state.entry.cpu_base() + index * DESCRIPTOR_HANDLE_INCREMENT;
        write_test_cbv(&dev, address, size, slot);
    }
    let store = |token: usize| unsafe {
        std::ptr::copy_nonoverlapping(
            (staging.state.entry.cpu_base() + token * DESCRIPTOR_HANDLE_INCREMENT) as *const u8,
            heap.state.entry.cpu_base() as *mut u8,
            DESCRIPTOR_HANDLE_INCREMENT,
        );
    };
    let queue = crate::queue::new_command_queue_for_origin_with_descriptors(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&dev.state.upload_tracker),
        Arc::clone(&dev.state.descriptors),
        D3D12_COMMAND_QUEUE_DESC::default(),
        DeviceOrigin::Xbox,
    );
    let execute = |heaps: &[*mut c_void], directly_indexed: bool| {
        let list = crate::cmdlist::new_xbox_command_list(
            Arc::clone(&host) as Arc<dyn HostGpu>,
            Arc::clone(&dev.state.descriptors),
            Arc::clone(&dev.state.buffer_addrs),
            Arc::clone(&dev.state.dual_depth_uav_textures),
            crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .unwrap();
        if directly_indexed {
            list.state.set_uses_directly_indexed_heap_for_test(true);
        }
        unsafe {
            if !heaps.is_empty() {
                let vtbl = &*(list.vtbl as *const crate::cmdlist::ID3D12GraphicsCommandListVtbl
                    as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
                (vtbl.set_descriptor_heaps)(list.as_void_ptr(), heaps.len() as u32, heaps.as_ptr());
            }
            assert_eq!(((*list.vtbl).close)(list.as_void_ptr()), S_OK);
            let lists = [list.as_void_ptr()];
            ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
        }
    };
    let written = |size| Descriptor::Buffer(BufferView::structured(address, size, 16));

    store(1);
    // Binding only `samplers` skips unbound `heap`.
    execute(&[samplers.as_void_ptr()], true);
    assert_eq!(host.inner.write_count(host_heap, 0), 0);
    // Binding `heap` syncs it.
    execute(&[heap.as_void_ptr()], true);
    assert_eq!(host.inner.last_write(host_heap, 0), Some(written(128)));
    assert_eq!(host.inner.write_count(host_heap, 0), 1);
    // Unknown bound heaps (none recorded) fail safe and scan all shader-visible heaps.
    store(0);
    execute(&[], true);
    assert_eq!(host.inner.last_write(host_heap, 0), Some(written(256)));
    host.destroy_buffer(buffer);
}

#[test]
fn zero_draw_copy_list_with_no_pso_metadata_never_latches_direct_index() {
    let host = Arc::new(MirrorTestHost::new());
    let dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let visible = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    let heap = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, visible);
    let host_heap = heap.state.entry.host_heap_id().unwrap();
    let staging = make_owned_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, 0);
    let buf = host
        .create_buffer(&BufferDesc::new(
            256,
            BufferUsage {
                constant: true,
                copy_source: true,
                copy_dest: true,
                ..BufferUsage::default()
            },
        ))
        .unwrap();
    let address = host.buffer_address(buf).unwrap();
    dev.state.buffer_addrs.insert(address, 256, buf);
    write_test_cbv(&dev, address, 256, staging.state.entry.cpu_base());
    unsafe {
        std::ptr::copy_nonoverlapping(
            staging.state.entry.cpu_base() as *const u8,
            heap.state.entry.cpu_base() as *mut u8,
            DESCRIPTOR_HANDLE_INCREMENT,
        );
    }

    let queue = crate::queue::new_command_queue_for_origin_with_descriptors(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&dev.state.upload_tracker),
        Arc::clone(&dev.state.descriptors),
        D3D12_COMMAND_QUEUE_DESC::default(),
        DeviceOrigin::Xbox,
    );
    let list = crate::cmdlist::new_xbox_command_list(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::clone(&dev.state.descriptors),
        Arc::clone(&dev.state.buffer_addrs),
        Arc::clone(&dev.state.dual_depth_uav_textures),
        crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .unwrap();
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .unwrap();
    let rs = crate::root_sig::new_root_signature(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        rs_id,
        Vec::new(),
        Vec::new(),
    );
    let src_res = crate::resource::new_resource(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        crate::resource::ResourceHandle::Buffer(buf),
        D3D12_RESOURCE_DESC::buffer(256, crate::types::D3D12_RESOURCE_FLAG_NONE),
        crate::types::D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
        crate::types::D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        address,
        &dev.state.upload_tracker,
    );
    let heaps = [heap.as_void_ptr()];
    unsafe {
        let vtbl = &*(list.vtbl as *const crate::cmdlist::ID3D12GraphicsCommandListVtbl
            as *const crate::cmdlist::ID3D12XboxGraphicsCommandListVtbl);
        (vtbl.set_descriptor_heaps)(list.as_void_ptr(), 1, heaps.as_ptr());
        (vtbl.set_graphics_root_signature)(list.as_void_ptr(), rs.as_void_ptr());
        (vtbl.copy_buffer_region)(
            list.as_void_ptr(),
            src_res.as_void_ptr(),
            128,
            src_res.as_void_ptr(),
            0,
            64,
        );
        assert_eq!(((*list.vtbl).close)(list.as_void_ptr()), S_OK);
        assert!(!list.state.uses_directly_indexed_heap());
        let lists = [list.as_void_ptr()];
        ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
    }
    assert_eq!(host.write_count(host_heap, 0), 0);
}
