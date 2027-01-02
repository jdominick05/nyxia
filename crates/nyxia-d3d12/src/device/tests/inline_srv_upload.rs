//! An inline texture through its descriptors, from the first upload to the device's end.

use super::*;

#[test]
fn xbox_inline_srv_x_uploads_dirty_refreshes_and_cleans_up_on_drop() {
    use std::sync::{Arc, Mutex};

    use crate::com::IID_ID3D12DESCRIPTOR_HEAP;
    use gantry_host_api::command::{
        Barrier as GBarrier, BufferCopy, BufferFill, BufferTextureCopy, CommandListKind,
        DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc,
        RootConstants, RootDescriptor, ScissorRect, SubmitDesc, TextureCopy, VertexBufferView,
        Viewport,
    };
    use gantry_host_api::descriptor::{
        Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
    };
    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
    use gantry_host_api::resource::{
        BufferDesc, MemoryHeapDesc, TextureDesc as GTextureDesc, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use gantry_host_api::{
        BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuAddress,
        GpuResult, GraphicsPipelineId, HeapId, HostGpu, MappedRange, RootSignatureId, SwapchainId,
        TextureId, TextureViewId,
    };

    #[derive(Default)]
    struct InlineTexOps {
        created_textures: Vec<GTextureDesc>,
        destroyed_textures: Vec<TextureId>,
        created_views: Vec<TextureViewId>,
        destroyed_views: Vec<TextureViewId>,
        created_buffers: Vec<BufferId>,
        destroyed_buffers: Vec<BufferId>,
        created_fences: Vec<FenceId>,
        destroyed_fences: Vec<FenceId>,
        b2t_copies: Vec<(u32, Vec<u8>)>, // (base_mip, first row bytes)
        wait_idle_calls: u32,
    }

    struct InlineTexHost {
        inner: MockHost,
        ops: Arc<Mutex<InlineTexOps>>,
    }

    impl InlineTexHost {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: MockHost::new(),
                ops: Arc::new(Mutex::new(InlineTexOps::default())),
            })
        }
    }

    impl HostGpu for InlineTexHost {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &Features {
            self.inner.features()
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            let id = self.inner.create_buffer(desc)?;
            self.ops.lock().unwrap().created_buffers.push(id);
            Ok(id)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.ops.lock().unwrap().destroyed_buffers.push(buffer);
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(&self, desc: &GTextureDesc) -> GpuResult<TextureId> {
            self.ops.lock().unwrap().created_textures.push(desc.clone());
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.ops.lock().unwrap().destroyed_textures.push(texture);
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<GTextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            let id = self.inner.create_texture_view(desc)?;
            self.ops.lock().unwrap().created_views.push(id);
            Ok(id)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.ops.lock().unwrap().destroyed_views.push(view);
            self.inner.destroy_texture_view(view);
        }
        fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(heap);
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            start: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, start, descriptors)
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, sig: RootSignatureId) {
            self.inner.destroy_root_signature(sig);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: CommandListId) {
            self.inner.destroy_command_list(list);
        }
        fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(list)
        }
        fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(list)
        }
        fn barriers(&self, list: CommandListId, barriers: &[GBarrier]) -> GpuResult<()> {
            self.inner.barriers(list, barriers)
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
            let row_bytes = (copy.extent.width * 4) as usize;
            let mut bytes = vec![0u8; row_bytes];
            if let Ok(mut mapped) =
                self.inner
                    .map_buffer(copy.buffer, copy.buffer_offset, row_bytes as u64)
            {
                let _ = mapped.read(0, &mut bytes);
                self.inner.unmap_buffer(mapped);
            }
            self.ops
                .lock()
                .unwrap()
                .b2t_copies
                .push((copy.texture.subresource.base_mip, bytes));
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
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(list)
        }
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissors)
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
            self.inner.dispatch(list, args)
        }
        fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
            let id = self.inner.create_fence(initial_value)?;
            self.ops.lock().unwrap().created_fences.push(id);
            Ok(id)
        }
        fn destroy_fence(&self, fence: FenceId) {
            self.ops.lock().unwrap().destroyed_fences.push(fence);
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(fence)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.ops.lock().unwrap().wait_idle_calls += 1;
            self.inner.wait_idle()
        }
        fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
        fn create_reserved_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_reserved_buffer(desc)
        }
        fn create_reserved_texture(&self, desc: &GTextureDesc) -> GpuResult<TextureId> {
            self.inner.create_reserved_texture(desc)
        }
        fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
            self.inner.create_heap(desc)
        }
        fn destroy_heap(&self, heap: HeapId) {
            self.inner.destroy_heap(heap);
        }
        fn create_placed_buffer(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &BufferDesc,
        ) -> GpuResult<BufferId> {
            self.inner.create_placed_buffer(heap, offset, desc)
        }
        fn create_placed_texture(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &GTextureDesc,
        ) -> GpuResult<TextureId> {
            self.inner.create_placed_texture(heap, offset, desc)
        }
    }

    // 2x1 RGBA8 with 2 mips (mip 0 = 8 bytes at offset 0, mip 1 = 4 bytes at offset 8).
    let mut guest_nonzero = vec![0u8; 4096];
    guest_nonzero[0..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    guest_nonzero[8..12].copy_from_slice(&[9, 10, 11, 12]);
    let mut guest_zero = vec![0u8; 4096];
    let ranges = vec![
        (guest_nonzero.as_ptr() as usize, guest_nonzero.len()),
        (guest_zero.as_ptr() as usize, guest_zero.len()),
    ];
    let query: crate::exports::VirtualAllocationQueryCallback = Arc::new(move |addr| {
        ranges.iter().find_map(|&(base, len)| {
            (addr >= base && addr < base + len).then_some(crate::exports::GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: len,
                region_base: base,
                region_size: len,
                committed: true,
                protection: 0x04,
                is_physical: false,
            })
        })
    });

    let host = InlineTexHost::new();
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let dev = create_device_with_callbacks_and_origin(
        host_dyn,
        None,
        Some(query),
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 4,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    let mut heap_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            dev_create_descriptor_heap(
                dev.as_void_ptr(),
                &heap_desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut heap_ptr,
            )
        },
        S_OK
    );
    let dest = unsafe {
        let heap = crate::heap::ID3D12DescriptorHeap::from_raw(heap_ptr).unwrap();
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: heap.state.entry.cpu_base(),
        }
    };

    let rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 2,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 2,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let srv_nonzero = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        first_element_or_mip: 0,
        num_elements_or_mips: 2,
        gpu_virtual_address: guest_nonzero.as_ptr() as u64,
        ..Default::default()
    };

    // 1. Creation queues the texture; the batch uploads both mips with exact guest bytes.
    let mut trace = XboxCreateSrvXTrace {
        desc: None,
        status: "",
        inline_meta: None,
    };
    let hr = unsafe {
        xbox_create_shader_resource_view_x_inner(
            dev.as_void_ptr(),
            &rd,
            &srv_nonzero,
            dest,
            &mut trace,
        )
    };
    assert_eq!(hr, S_OK);
    assert_eq!(trace.status, "written");
    assert_eq!(
        trace.inline_meta,
        Some(XboxCreateSrvXInlineMeta {
            inline: true,
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            uploaded: 0,
        })
    );
    assert!(host.ops.lock().unwrap().b2t_copies.is_empty());
    dev.state
        .upload_tracker
        .flush_first_uploads(&dev.state.host);
    {
        let ops = host.ops.lock().unwrap();
        assert_eq!(ops.created_textures.len(), 1);
        assert!(ops.created_textures[0].usage.copy_dest);
        assert_eq!(
            ops.b2t_copies,
            vec![(0, vec![1, 2, 3, 4, 5, 6, 7, 8]), (1, vec![9, 10, 11, 12]),]
        );
    }

    // 2. Clean cache hit skips GPU upload entirely.
    host.ops.lock().unwrap().b2t_copies.clear();
    let mut trace = XboxCreateSrvXTrace {
        desc: None,
        status: "",
        inline_meta: None,
    };
    assert_eq!(
        unsafe {
            xbox_create_shader_resource_view_x_inner(
                dev.as_void_ptr(),
                &rd,
                &srv_nonzero,
                dest,
                &mut trace,
            )
        },
        S_OK
    );
    assert_eq!(trace.inline_meta.unwrap().uploaded, 0);
    assert!(host.ops.lock().unwrap().b2t_copies.is_empty());

    // Advance to the next submission window so the subsequent reference scans immediately rather
    // than deferring to submission-time rechecks.
    dev.state.upload_tracker.flush_all_mapped().unwrap();
    assert!(host.ops.lock().unwrap().b2t_copies.is_empty());

    // 3. Mutating only mip 1 re-uploads only mip 1 with updated bytes.
    guest_nonzero[8..12].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);
    let mut trace = XboxCreateSrvXTrace {
        desc: None,
        status: "",
        inline_meta: None,
    };
    assert_eq!(
        unsafe {
            xbox_create_shader_resource_view_x_inner(
                dev.as_void_ptr(),
                &rd,
                &srv_nonzero,
                dest,
                &mut trace,
            )
        },
        S_OK
    );
    // Listed, and sent before the title's next submission.
    assert!(trace.inline_meta.unwrap().uploaded > 0);
    assert!(host.ops.lock().unwrap().b2t_copies.is_empty());
    dev.state
        .upload_tracker
        .flush_first_uploads(&dev.state.host);
    assert_eq!(
        host.ops.lock().unwrap().b2t_copies,
        vec![(1, vec![0xAA, 0xBB, 0xCC, 0xDD])]
    );

    // 4. All-zero initial inline texture skips initial upload and uploads once mutated.
    host.ops.lock().unwrap().b2t_copies.clear();
    let srv_zero = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        gpu_virtual_address: guest_zero.as_ptr() as u64,
        ..srv_nonzero
    };
    let mut trace = XboxCreateSrvXTrace {
        desc: None,
        status: "",
        inline_meta: None,
    };
    assert_eq!(
        unsafe {
            xbox_create_shader_resource_view_x_inner(
                dev.as_void_ptr(),
                &rd,
                &srv_zero,
                dest,
                &mut trace,
            )
        },
        S_OK
    );
    assert_eq!(trace.inline_meta.unwrap().uploaded, 0);
    dev.state
        .upload_tracker
        .flush_first_uploads(&dev.state.host);
    assert!(host.ops.lock().unwrap().b2t_copies.is_empty());

    guest_zero[0..4].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
    let mut trace = XboxCreateSrvXTrace {
        desc: None,
        status: "",
        inline_meta: None,
    };
    assert_eq!(
        unsafe {
            xbox_create_shader_resource_view_x_inner(
                dev.as_void_ptr(),
                &rd,
                &srv_zero,
                dest,
                &mut trace,
            )
        },
        S_OK
    );
    // Its first content goes up with the batch.
    assert_eq!(trace.inline_meta.unwrap().uploaded, 0);
    dev.state
        .upload_tracker
        .flush_first_uploads(&dev.state.host);
    assert_eq!(
        host.ops.lock().unwrap().b2t_copies,
        vec![(0, vec![0x11, 0x22, 0x33, 0x44, 0, 0, 0, 0])]
    );

    // 5. DeviceState::drop waits idle and cleans up views, staging buffers, fences, and textures.
    unsafe {
        let vtbl = *(heap_ptr as *const *const IUnknownVtbl);
        ((*vtbl).release)(heap_ptr);
    }
    drop(dev);
    let ops = host.ops.lock().unwrap();
    assert!(ops.wait_idle_calls >= 1);
    assert_eq!(ops.destroyed_textures.len(), ops.created_textures.len());
    assert_eq!(ops.destroyed_views.len(), ops.created_views.len());
    assert_eq!(ops.destroyed_buffers.len(), ops.created_buffers.len());
    assert_eq!(ops.destroyed_fences.len(), ops.created_fences.len());
    assert!(!ops.created_fences.is_empty());
    assert!(!ops.created_buffers.is_empty());
}
