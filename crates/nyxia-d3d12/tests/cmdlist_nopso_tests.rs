//! Clean-room synthetic tests verifying that draws and dispatches without a bound PSO
//! do not switch segments, do not invoke host root-binding APIs, and do not poison `Close()`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::HostGpu;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::error::{GpuError, GpuResult};
use gantry_host_api::handle::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
    RootSignatureId, SwapchainId, TextureId, TextureViewId,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState,
    RootSignatureDesc, TableRange,
};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MappedRange, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

use nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList;
use nyxia_d3d12::com::{
    ComPtr, IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12DESCRIPTOR_HEAP,
    IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12RESOURCE, IID_ID3D12ROOT_SIGNATURE, S_OK,
};
use nyxia_d3d12::device::{ID3D12Device, create_device};
use nyxia_d3d12::heap::ID3D12DescriptorHeap;
use nyxia_d3d12::pipeline::{
    GraphicsPipelineTemplate, ID3D12PipelineState, new_compute_pipeline, new_graphics_pipeline,
};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::trace::snapshot_gpu_execution_milestones;
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_COMMON,
    D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
};

/// Serializes milestone counter reads within this test binary.
static TELEMETRY_LOCK: Mutex<()> = Mutex::new(());

#[derive(Clone, Debug, PartialEq, Eq)]
enum HostEvent {
    CreateCmdList(CommandListKind),
    BeginRenderPass,
    EndRenderPass,
    BindGfx(GraphicsPipelineId),
    BindCs(ComputePipelineId),
    SetRootConstants {
        has_pipeline: bool,
        param: u32,
        words: Vec<u32>,
    },
    SetRootDescriptor {
        has_pipeline: bool,
        param: u32,
        address: u64,
    },
    SetDescriptorTable {
        has_pipeline: bool,
        param: u32,
        first_slot: u32,
    },
    ClearRt,
    Draw,
    DrawIndexed,
    Dispatch,
}

#[derive(Default)]
struct StrictState {
    bound_gfx: HashMap<CommandListId, GraphicsPipelineId>,
    bound_cs: HashMap<CommandListId, ComputePipelineId>,
    events: Vec<HostEvent>,
    root_binding_without_pipeline_errors: u64,
}

struct StrictPipelineHost {
    inner: MockHost,
    features: Features,
    next_id: AtomicU32,
    state: Mutex<StrictState>,
}

impl StrictPipelineHost {
    fn new() -> Self {
        let inner = MockHost::new();
        let features = Features {
            descriptor_heap_roots: true,
            ..*inner.features()
        };
        Self {
            inner,
            features,
            next_id: AtomicU32::new(1),
            state: Mutex::new(StrictState::default()),
        }
    }

    fn alloc_gfx_id(&self) -> GraphicsPipelineId {
        GraphicsPipelineId::new(self.next_id.fetch_add(1, Ordering::Relaxed), 1)
    }

    fn alloc_cs_id(&self) -> ComputePipelineId {
        ComputePipelineId::new(self.next_id.fetch_add(1, Ordering::Relaxed), 1)
    }

    fn take_events(&self) -> Vec<HostEvent> {
        std::mem::take(&mut self.state.lock().unwrap().events)
    }

    fn root_without_pipeline_errors(&self) -> u64 {
        self.state
            .lock()
            .unwrap()
            .root_binding_without_pipeline_errors
    }

    fn has_bound_pipeline(st: &StrictState, list: CommandListId) -> bool {
        st.bound_gfx.contains_key(&list) || st.bound_cs.contains_key(&list)
    }
}

impl HostGpu for StrictPipelineHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn features(&self) -> &Features {
        &self.features
    }
    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
    }
    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, buffer: BufferId) {
        self.inner.destroy_buffer(buffer);
    }
    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(buffer)
    }
    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        self.inner.buffer_address(buffer)
    }
    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        self.inner.map_buffer(buffer, offset, size)
    }
    fn unmap_buffer(&self, range: MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, texture: TextureId) {
        self.inner.destroy_texture(texture);
    }
    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.inner.texture_desc(texture)
    }
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, view: TextureViewId) {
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
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, signature: RootSignatureId) {
        self.inner.destroy_root_signature(signature);
    }
    fn create_graphics_pipeline(
        &self,
        _desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        Ok(self.alloc_gfx_id())
    }
    fn destroy_graphics_pipeline(&self, _pipeline: GraphicsPipelineId) {}
    fn create_compute_pipeline(
        &self,
        _desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        Ok(self.alloc_cs_id())
    }
    fn destroy_compute_pipeline(&self, _pipeline: ComputePipelineId) {}
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        let id = self.inner.create_command_list(kind)?;
        self.state
            .lock()
            .unwrap()
            .events
            .push(HostEvent::CreateCmdList(kind));
        Ok(id)
    }
    fn destroy_command_list(&self, list: CommandListId) {
        self.inner.destroy_command_list(list);
    }
    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(list)
    }
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(list)
    }
    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(list)
    }
    fn set_descriptor_heaps(
        &self,
        _list: CommandListId,
        _heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        Ok(())
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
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
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.state.lock().unwrap().events.push(HostEvent::ClearRt);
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
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.state
            .lock()
            .unwrap()
            .events
            .push(HostEvent::BeginRenderPass);
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.state
            .lock()
            .unwrap()
            .events
            .push(HostEvent::EndRenderPass);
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
        let mut st = self.state.lock().unwrap();
        st.bound_gfx.insert(list, pipeline);
        st.events.push(HostEvent::BindGfx(pipeline));
        Ok(())
    }
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        let mut st = self.state.lock().unwrap();
        st.bound_cs.insert(list, pipeline);
        st.events.push(HostEvent::BindCs(pipeline));
        Ok(())
    }
    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        let mut st = self.state.lock().unwrap();
        let has_pipeline = Self::has_bound_pipeline(&st, list);
        st.events.push(HostEvent::SetRootConstants {
            has_pipeline,
            param: constants.parameter,
            words: constants.data.to_vec(),
        });
        if !has_pipeline {
            st.root_binding_without_pipeline_errors += 1;
            return Err(GpuError::InvalidArgument("root binding without a pipeline"));
        }
        Ok(())
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        let mut st = self.state.lock().unwrap();
        let has_pipeline = Self::has_bound_pipeline(&st, list);
        st.events.push(HostEvent::SetRootDescriptor {
            has_pipeline,
            param: descriptor.parameter,
            address: descriptor.address,
        });
        if !has_pipeline {
            st.root_binding_without_pipeline_errors += 1;
            return Err(GpuError::InvalidArgument("root binding without a pipeline"));
        }
        Ok(())
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        let mut st = self.state.lock().unwrap();
        let has_pipeline = Self::has_bound_pipeline(&st, list);
        let first_slot = table.ranges.first().map(|r| r.first).unwrap_or(0);
        st.events.push(HostEvent::SetDescriptorTable {
            has_pipeline,
            param: table.parameter,
            first_slot,
        });
        if !has_pipeline {
            st.root_binding_without_pipeline_errors += 1;
            return Err(GpuError::InvalidArgument("root binding without a pipeline"));
        }
        Ok(())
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
    fn draw(&self, list: CommandListId, _args: DrawArgs) -> GpuResult<()> {
        let mut st = self.state.lock().unwrap();
        if !st.bound_gfx.contains_key(&list) {
            return Err(GpuError::InvalidArgument("draw without a pipeline"));
        }
        st.events.push(HostEvent::Draw);
        Ok(())
    }
    fn draw_indexed(&self, list: CommandListId, _args: DrawIndexedArgs) -> GpuResult<()> {
        let mut st = self.state.lock().unwrap();
        if !st.bound_gfx.contains_key(&list) {
            return Err(GpuError::InvalidArgument("draw without a pipeline"));
        }
        st.events.push(HostEvent::DrawIndexed);
        Ok(())
    }
    fn dispatch(&self, list: CommandListId, _args: DispatchArgs) -> GpuResult<()> {
        let mut st = self.state.lock().unwrap();
        if !st.bound_cs.contains_key(&list) {
            return Err(GpuError::InvalidArgument("dispatch without a pipeline"));
        }
        st.events.push(HostEvent::Dispatch);
        Ok(())
    }
    fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
        self.inner.create_fence(initial_value)
    }
    fn destroy_fence(&self, fence: FenceId) {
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
    fn present(&self, swapchain: SwapchainId, image: AcquiredImage) -> GpuResult<PresentResult> {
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
}

fn make_gfx_pso(
    host: &Arc<StrictPipelineHost>,
    rs_id: RootSignatureId,
) -> (ComPtr<ID3D12PipelineState>, GraphicsPipelineId) {
    let pipe_id = host.alloc_gfx_id();
    let mut variants = HashMap::new();
    variants.insert(
        PrimitiveTopology::TriangleList,
        Arc::new(
            nyxia_d3d12::host_handle::OwnedGraphicsPipeline::new_detached(
                Arc::clone(host) as Arc<dyn HostGpu>,
                pipe_id,
            ),
        ),
    );
    let tmpl = GraphicsPipelineTemplate::new(
        rs_id,
        Arc::new(Vec::new()),
        Arc::new(Vec::new()),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        None,
        DepthState::default(),
        RasterState::default(),
        1,
        PrimitiveTopology::TriangleList,
        None,
        None,
        nyxia_d3d12::pipeline::GraphicsVariantCache::from_variants(variants),
        None,
    );
    (
        new_graphics_pipeline(Arc::clone(host) as Arc<dyn HostGpu>, tmpl),
        pipe_id,
    )
}

fn make_cs_pso(host: &Arc<StrictPipelineHost>) -> (ComPtr<ID3D12PipelineState>, ComputePipelineId) {
    let pipe_id = host.alloc_cs_id();
    (
        new_compute_pipeline(Arc::clone(host) as Arc<dyn HostGpu>, pipe_id),
        pipe_id,
    )
}

fn create_table_rs(dev: &ComPtr<ID3D12Device>) -> *mut c_void {
    let nyrs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 2)],
        }],
        static_samplers: Vec::new(),
    }
    .encode();
    let mut rs: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_root_signature)(
            dev.as_void_ptr(),
            0,
            nyrs.as_ptr().cast(),
            nyrs.len(),
            &IID_ID3D12ROOT_SIGNATURE,
            &mut rs,
        )
    };
    assert_eq!(hr, S_OK);
    rs
}

unsafe fn com_release(ptr: *mut c_void) {
    let vtbl = unsafe { &*(*ptr.cast::<ID3D12GraphicsCommandList>()).vtbl };
    unsafe { (vtbl.unknown.release)(ptr) };
}

#[test]
fn dispatch_without_compute_pso_preserves_graphics_pass_and_close_ok() {
    let _guard = TELEMETRY_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(StrictPipelineHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let dev = create_device(Arc::clone(&host_dyn));
    let dvt = unsafe { &*dev.vtbl };

    let rs = create_table_rs(&dev);
    let (gfx_pso, gfx_id) = make_gfx_pso(&host, RootSignatureId::new(1, 1));

    // Create shader-visible CBV/SRV/UAV heap and RTV heap + render target texture.
    let srv_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 4,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    let mut srv_heap: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_descriptor_heap)(
                dev.as_void_ptr(),
                &srv_desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut srv_heap,
            )
        },
        S_OK
    );
    let srv_gpu = unsafe {
        let h = srv_heap.cast::<ID3D12DescriptorHeap>();
        ((*(*h).vtbl).get_gpu_handle)(srv_heap)
    };

    let rtv_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        num_descriptors: 1,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        node_mask: 0,
    };
    let mut rtv_heap: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_descriptor_heap)(
                dev.as_void_ptr(),
                &rtv_desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut rtv_heap,
            )
        },
        S_OK
    );
    let rtv_cpu = unsafe {
        let h = rtv_heap.cast::<ID3D12DescriptorHeap>();
        ((*(*h).vtbl).get_cpu_handle)(rtv_heap)
    };

    let heap_props = D3D12_HEAP_PROPERTIES {
        ty: D3D12_HEAP_TYPE_DEFAULT,
        cpu_page_property: 0,
        memory_pool_preference: 0,
        creation_node_mask: 1,
        visible_node_mask: 1,
    };
    let tex_desc = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 4,
        height: 4,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    };
    let mut rt_tex: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource)(
                dev.as_void_ptr(),
                &heap_props,
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut rt_tex,
            )
        },
        S_OK
    );
    unsafe {
        (dvt.create_render_target_view)(dev.as_void_ptr(), rt_tex, std::ptr::null(), rtv_cpu);
    }

    let mut alloc: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_allocator)(
                dev.as_void_ptr(),
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc,
            )
        },
        S_OK
    );
    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_list)(
                dev.as_void_ptr(),
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc,
                gfx_pso.as_void_ptr(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let cv = unsafe { &*(*cl_ptr.cast::<ID3D12GraphicsCommandList>()).vtbl };
    let color = [0.1f32, 0.2, 0.3, 1.0];

    let before = snapshot_gpu_execution_milestones();
    let heaps = [srv_heap];
    unsafe {
        (cv.set_descriptor_heaps)(cl_ptr, 1, heaps.as_ptr());
        (cv.om_set_render_targets)(cl_ptr, 1, &rtv_cpu, 0, std::ptr::null());
        (cv.clear_render_target_view)(cl_ptr, rtv_cpu, &color, 0, std::ptr::null());
        (cv.draw_instanced)(cl_ptr, 3, 1, 0, 0);

        // Stage compute root bindings with NO compute pipeline bound, then dispatch.
        (cv.set_compute_root_signature)(cl_ptr, rs);
        (cv.set_compute_root_descriptor_table)(cl_ptr, 0, srv_gpu);
        (cv.dispatch)(cl_ptr, 2, 1, 1);

        // Subsequent graphics draw & clear remain in the same graphics segment/pass.
        (cv.draw_instanced)(cl_ptr, 6, 1, 0, 0);
        (cv.clear_render_target_view)(cl_ptr, rtv_cpu, &color, 0, std::ptr::null());
        assert_eq!((cv.close)(cl_ptr), S_OK);
    }

    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(delta.compute_dispatches_attempted, 1);
    assert_eq!(delta.compute_dispatches_rejected, 1);
    assert_eq!(delta.compute_dispatches, 0);
    assert_eq!(delta.draw_calls_attempted, 2);
    assert_eq!(delta.draw_calls_rejected, 0);
    assert_eq!(delta.draw_calls, 2);
    assert_eq!(delta.render_target_clears, 2);
    assert_eq!(delta.cmdlist_close_errors, 0);
    assert_eq!(host.root_without_pipeline_errors(), 0);

    let events = host.take_events();
    assert_eq!(
        events,
        vec![
            HostEvent::CreateCmdList(CommandListKind::Graphics),
            HostEvent::BindGfx(gfx_id),
            HostEvent::ClearRt,
            HostEvent::BeginRenderPass,
            HostEvent::Draw,
            HostEvent::Draw,
            HostEvent::EndRenderPass,
            HostEvent::ClearRt,
        ]
    );

    unsafe {
        com_release(cl_ptr);
        com_release(alloc);
        com_release(rt_tex);
        com_release(rtv_heap);
        com_release(srv_heap);
        com_release(rs);
    }
}

#[test]
fn dispatch_with_valid_compute_pso_flushes_staged_root_table_and_succeeds() {
    let _guard = TELEMETRY_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(StrictPipelineHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let dev = create_device(Arc::clone(&host_dyn));
    let dvt = unsafe { &*dev.vtbl };

    let rs = create_table_rs(&dev);
    let (cs_pso, cs_id) = make_cs_pso(&host);

    let srv_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 4,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    let mut srv_heap: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_descriptor_heap)(
                dev.as_void_ptr(),
                &srv_desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut srv_heap,
            )
        },
        S_OK
    );
    let srv_gpu = unsafe {
        let h = srv_heap.cast::<ID3D12DescriptorHeap>();
        ((*(*h).vtbl).get_gpu_handle)(srv_heap)
    };

    let mut alloc: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_allocator)(
                dev.as_void_ptr(),
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc,
            )
        },
        S_OK
    );
    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_list)(
                dev.as_void_ptr(),
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let cv = unsafe { &*(*cl_ptr.cast::<ID3D12GraphicsCommandList>()).vtbl };

    let before = snapshot_gpu_execution_milestones();
    let heaps = [srv_heap];
    unsafe {
        (cv.set_descriptor_heaps)(cl_ptr, 1, heaps.as_ptr());
        (cv.set_compute_root_signature)(cl_ptr, rs);
        (cv.set_compute_root_descriptor_table)(cl_ptr, 0, srv_gpu);

        // First dispatch has no compute PSO: skipped cleanly without poisoning Close() or clearing dirty.
        (cv.dispatch)(cl_ptr, 1, 1, 1);
        assert!(host.take_events().iter().all(|e| !matches!(
            e,
            HostEvent::CreateCmdList(CommandListKind::Compute)
                | HostEvent::SetDescriptorTable { .. }
                | HostEvent::Dispatch
        )));

        // Binding a valid compute PSO lets the staged root table flush and dispatch succeed.
        (cv.set_pipeline_state)(cl_ptr, cs_pso.as_void_ptr());
        (cv.dispatch)(cl_ptr, 4, 2, 1);
        assert_eq!((cv.close)(cl_ptr), S_OK);
    }

    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(delta.compute_dispatches_attempted, 2);
    assert_eq!(delta.compute_dispatches_rejected, 1);
    assert_eq!(delta.compute_dispatches, 1);
    assert_eq!(delta.cmdlist_close_errors, 0);
    assert_eq!(host.root_without_pipeline_errors(), 0);

    assert_eq!(
        host.take_events(),
        vec![
            HostEvent::CreateCmdList(CommandListKind::Compute),
            HostEvent::BindCs(cs_id),
            HostEvent::SetDescriptorTable {
                has_pipeline: true,
                param: 0,
                first_slot: 0,
            },
            HostEvent::Dispatch,
        ]
    );

    unsafe {
        com_release(cl_ptr);
        com_release(alloc);
        com_release(srv_heap);
        com_release(rs);
    }
}

#[test]
fn draws_without_graphics_pso_do_not_flush_root_or_poison_close() {
    let _guard = TELEMETRY_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(StrictPipelineHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let dev = create_device(Arc::clone(&host_dyn));
    let dvt = unsafe { &*dev.vtbl };

    let rs = create_table_rs(&dev);
    let (gfx_pso, gfx_id) = make_gfx_pso(&host, RootSignatureId::new(1, 1));

    let srv_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 4,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    let mut srv_heap: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_descriptor_heap)(
                dev.as_void_ptr(),
                &srv_desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut srv_heap,
            )
        },
        S_OK
    );
    let srv_gpu = unsafe {
        let h = srv_heap.cast::<ID3D12DescriptorHeap>();
        ((*(*h).vtbl).get_gpu_handle)(srv_heap)
    };

    let mut alloc: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_allocator)(
                dev.as_void_ptr(),
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc,
            )
        },
        S_OK
    );
    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_list)(
                dev.as_void_ptr(),
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let cv = unsafe { &*(*cl_ptr.cast::<ID3D12GraphicsCommandList>()).vtbl };

    let before = snapshot_gpu_execution_milestones();
    let heaps = [srv_heap];
    unsafe {
        (cv.set_descriptor_heaps)(cl_ptr, 1, heaps.as_ptr());
        (cv.set_graphics_root_signature)(cl_ptr, rs);
        (cv.set_graphics_root_descriptor_table)(cl_ptr, 0, srv_gpu);

        // Both draw variants without a graphics PSO are rejected cleanly without touching Close().
        (cv.draw_instanced)(cl_ptr, 3, 1, 0, 0);
        (cv.draw_indexed_instanced)(cl_ptr, 3, 1, 0, 0, 0);
        assert!(host.take_events().iter().all(|e| !matches!(
            e,
            HostEvent::SetDescriptorTable { .. } | HostEvent::Draw | HostEvent::DrawIndexed
        )));

        // Binding a valid graphics PSO (and a non-empty viewport for the attachment-less pass)
        // lets the retained root table flush and draw succeed.
        let vp = nyxia_d3d12::types::D3D12_VIEWPORT {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        (cv.rs_set_viewports)(cl_ptr, 1, &vp);
        (cv.set_pipeline_state)(cl_ptr, gfx_pso.as_void_ptr());
        (cv.draw_instanced)(cl_ptr, 3, 1, 0, 0);
        assert_eq!((cv.close)(cl_ptr), S_OK);
    }

    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(delta.draw_calls_attempted, 3);
    assert_eq!(delta.draw_calls_rejected, 2);
    assert_eq!(delta.draw_calls, 1);
    assert_eq!(delta.cmdlist_close_errors, 0);
    assert_eq!(host.root_without_pipeline_errors(), 0);

    assert_eq!(
        host.take_events(),
        vec![
            // The first draw that records anything takes the host list.
            HostEvent::CreateCmdList(CommandListKind::Graphics),
            HostEvent::BindGfx(gfx_id),
            HostEvent::BeginRenderPass,
            HostEvent::SetDescriptorTable {
                has_pipeline: true,
                param: 0,
                first_slot: 0,
            },
            HostEvent::Draw,
            HostEvent::EndRenderPass,
        ]
    );

    unsafe {
        com_release(cl_ptr);
        com_release(alloc);
        com_release(srv_heap);
        com_release(rs);
    }
}
