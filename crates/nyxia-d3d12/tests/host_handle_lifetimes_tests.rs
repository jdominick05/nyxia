//! Integration tests for deferred host handle lifetimes (`jdominick05/nyxia#721`):
//! root signatures, compute/graphics pipelines, shader-visible descriptor heaps,
//! fail-closed `DeviceState::drop` when `wait_idle` fails, and `SetPipelineState`
//! rollback on host bind failure.

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MappedRange, MemoryHeapDesc, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
    GraphicsPipelineId, HeapId, HostGpu, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};

use nyxia_d3d12::ID3D12Device;
use nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList;
use nyxia_d3d12::com::{
    ComPtr, IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12COMMAND_QUEUE, IID_ID3D12DESCRIPTOR_HEAP,
    IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12PIPELINE_STATE, IID_ID3D12ROOT_SIGNATURE,
    IUnknownVtbl, S_OK,
};
use nyxia_d3d12::device::create_device;
use nyxia_d3d12::heap::ID3D12DescriptorHeap;
use nyxia_d3d12::pipeline::ID3D12PipelineState;
use nyxia_d3d12::queue::ID3D12CommandQueue;
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_GPU_DESCRIPTOR_HANDLE,
    D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
    D3D12_SHADER_BYTECODE, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};

#[derive(Clone, Debug, PartialEq, Eq)]
enum DestroyEvent {
    RootSig(RootSignatureId),
    ComputePso(ComputePipelineId),
    GraphicsPso(GraphicsPipelineId),
    DescriptorHeap(DescriptorHeapId),
}

/// Tracking `HostGpu` wrapper over `MockHost` that records live handles,
/// destruction order, `wait_idle` calls, and supports fault injection.
struct LifetimeTrackingHost {
    inner: MockHost,
    features: Features,
    live_root_sigs: Mutex<HashSet<RootSignatureId>>,
    live_compute_psos: Mutex<HashSet<ComputePipelineId>>,
    live_graphics_psos: Mutex<HashSet<GraphicsPipelineId>>,
    live_heaps: Mutex<HashSet<DescriptorHeapId>>,
    destroy_events: Mutex<Vec<DestroyEvent>>,
    invalid_handle_errors: AtomicUsize,
    wait_idle_calls: AtomicUsize,
    fail_wait_idle: AtomicBool,
    fail_bind_compute_pso: Mutex<Option<ComputePipelineId>>,
    bound_compute_psos: Mutex<Vec<ComputePipelineId>>,
    bound_graphics_psos: Mutex<Vec<GraphicsPipelineId>>,
    bound_heaps: Mutex<Vec<Vec<DescriptorHeapId>>>,
    root_constants_recorded: Mutex<Vec<(u32, Vec<u32>)>>,
    descriptor_tables_recorded: Mutex<Vec<(u32, Vec<DescriptorRange>)>>,
}

impl LifetimeTrackingHost {
    fn new() -> Self {
        let mut features = MockHost::new().features().clone();
        features.descriptor_heap_roots = true;
        Self {
            inner: MockHost::new(),
            features,
            live_root_sigs: Mutex::new(HashSet::new()),
            live_compute_psos: Mutex::new(HashSet::new()),
            live_graphics_psos: Mutex::new(HashSet::new()),
            live_heaps: Mutex::new(HashSet::new()),
            destroy_events: Mutex::new(Vec::new()),
            invalid_handle_errors: AtomicUsize::new(0),
            wait_idle_calls: AtomicUsize::new(0),
            fail_wait_idle: AtomicBool::new(false),
            fail_bind_compute_pso: Mutex::new(None),
            bound_compute_psos: Mutex::new(Vec::new()),
            bound_graphics_psos: Mutex::new(Vec::new()),
            bound_heaps: Mutex::new(Vec::new()),
            root_constants_recorded: Mutex::new(Vec::new()),
            descriptor_tables_recorded: Mutex::new(Vec::new()),
        }
    }

    fn note_err<T>(&self, res: GpuResult<T>) -> GpuResult<T> {
        if matches!(res, Err(GpuError::InvalidHandle)) {
            self.invalid_handle_errors.fetch_add(1, Ordering::Relaxed);
        }
        res
    }

    fn destroy_events(&self) -> Vec<DestroyEvent> {
        self.destroy_events.lock().unwrap().clone()
    }

    fn invalid_handles(&self) -> usize {
        self.invalid_handle_errors.load(Ordering::Relaxed)
    }

    fn wait_idle_calls(&self) -> usize {
        self.wait_idle_calls.load(Ordering::Relaxed)
    }
}

impl HostGpu for LifetimeTrackingHost {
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
        let id = self.inner.create_descriptor_heap(desc)?;
        self.live_heaps.lock().unwrap().insert(id);
        Ok(id)
    }
    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.live_heaps.lock().unwrap().remove(&heap);
        self.destroy_events
            .lock()
            .unwrap()
            .push(DestroyEvent::DescriptorHeap(heap));
        self.inner.destroy_descriptor_heap(heap);
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        if !self.live_heaps.lock().unwrap().contains(&heap) {
            return self.note_err(Err(GpuError::InvalidHandle));
        }
        self.note_err(self.inner.write_descriptors(heap, first, descriptors))
    }
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.note_err(self.inner.copy_descriptors(copies))
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        let id = self.inner.create_root_signature(desc)?;
        self.live_root_sigs.lock().unwrap().insert(id);
        Ok(id)
    }
    fn destroy_root_signature(&self, signature: RootSignatureId) {
        self.live_root_sigs.lock().unwrap().remove(&signature);
        self.destroy_events
            .lock()
            .unwrap()
            .push(DestroyEvent::RootSig(signature));
        self.inner.destroy_root_signature(signature);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        if !self
            .live_root_sigs
            .lock()
            .unwrap()
            .contains(&desc.root_signature)
        {
            return self.note_err(Err(GpuError::InvalidHandle));
        }
        let id = self.note_err(self.inner.create_graphics_pipeline(desc))?;
        self.live_graphics_psos.lock().unwrap().insert(id);
        Ok(id)
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.live_graphics_psos.lock().unwrap().remove(&pipeline);
        self.destroy_events
            .lock()
            .unwrap()
            .push(DestroyEvent::GraphicsPso(pipeline));
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        if !self
            .live_root_sigs
            .lock()
            .unwrap()
            .contains(&desc.root_signature)
        {
            return self.note_err(Err(GpuError::InvalidHandle));
        }
        let id = self.note_err(self.inner.create_compute_pipeline(desc))?;
        self.live_compute_psos.lock().unwrap().insert(id);
        Ok(id)
    }
    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        self.live_compute_psos.lock().unwrap().remove(&pipeline);
        self.destroy_events
            .lock()
            .unwrap()
            .push(DestroyEvent::ComputePso(pipeline));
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
    fn set_descriptor_heaps(
        &self,
        list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        let live = self.live_heaps.lock().unwrap();
        if heaps.iter().any(|h| !live.contains(h)) {
            return self.note_err(Err(GpuError::InvalidHandle));
        }
        drop(live);
        self.bound_heaps.lock().unwrap().push(heaps.to_vec());
        let _ = list;
        Ok(())
    }
    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        if !self.live_graphics_psos.lock().unwrap().contains(&pipeline) {
            return self.note_err(Err(GpuError::InvalidHandle));
        }
        let res = self.note_err(self.inner.bind_graphics_pipeline(list, pipeline));
        if res.is_ok() {
            self.bound_graphics_psos.lock().unwrap().push(pipeline);
        }
        res
    }
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        if *self.fail_bind_compute_pso.lock().unwrap() == Some(pipeline) {
            return Err(GpuError::DeviceLost);
        }
        if !self.live_compute_psos.lock().unwrap().contains(&pipeline) {
            return self.note_err(Err(GpuError::InvalidHandle));
        }
        let res = self.note_err(self.inner.bind_compute_pipeline(list, pipeline));
        if res.is_ok() {
            self.bound_compute_psos.lock().unwrap().push(pipeline);
        }
        res
    }
    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        let res = self.note_err(self.inner.set_root_constants(list, constants));
        if res.is_ok() {
            self.root_constants_recorded
                .lock()
                .unwrap()
                .push((constants.parameter, constants.data.to_vec()));
        }
        res
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.note_err(self.inner.set_root_descriptor(list, descriptor))
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        {
            let live = self.live_heaps.lock().unwrap();
            if table.ranges.iter().any(|r| !live.contains(&r.heap)) {
                return self.note_err(Err(GpuError::InvalidHandle));
            }
        }
        let res = self.note_err(self.inner.set_descriptor_table(list, table));
        if res.is_ok() {
            self.descriptor_tables_recorded
                .lock()
                .unwrap()
                .push((table.parameter, table.ranges.to_vec()));
        }
        res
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
        self.inner.create_fence(initial_value)
    }
    fn destroy_fence(&self, fence: FenceId) {
        self.inner.destroy_fence(fence);
    }
    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        self.inner.fence_value(fence)
    }
    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        self.note_err(self.inner.submit(desc))
    }
    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.inner.wait_fence(fence, value, timeout_ns)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.wait_idle_calls.fetch_add(1, Ordering::Relaxed);
        if self.fail_wait_idle.load(Ordering::Acquire) {
            return Err(GpuError::DeviceLost);
        }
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
        desc: &TextureDesc,
    ) -> GpuResult<TextureId> {
        self.inner.create_placed_texture(heap, offset, desc)
    }
}

unsafe fn com_release(ptr: *mut c_void) -> u32 {
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) }
}

fn minimal_spirv_bytes() -> Vec<u8> {
    [0x0723_0203u32, 0x0001_0600, 0, 1, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
}

fn create_root_sig_com(dev: &ComPtr<ID3D12Device>, parameters: Vec<RootParamMeta>) -> *mut c_void {
    let blob = NyrsRootSignature {
        parameters,
        static_samplers: Vec::new(),
    }
    .encode();
    let mut out = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_root_signature)(
            dev.as_void_ptr(),
            0,
            blob.as_ptr() as *const c_void,
            blob.len(),
            &IID_ID3D12ROOT_SIGNATURE,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK);
    out
}

fn create_compute_pso_com(
    dev: &ComPtr<ID3D12Device>,
    rs: *mut c_void,
    spirv: &[u8],
) -> *mut c_void {
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        root_signature: rs,
        cs: D3D12_SHADER_BYTECODE {
            shader_bytecode: spirv.as_ptr() as *const c_void,
            byte_length: spirv.len(),
        },
        node_mask: 0,
        cached_pso: std::ptr::null(),
        cached_pso_size: 0,
        flags: 0,
    };
    let mut out = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_compute_pipeline_state)(
            dev.as_void_ptr(),
            &desc,
            &IID_ID3D12PIPELINE_STATE,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK);
    out
}

fn create_graphics_pso_com(
    dev: &ComPtr<ID3D12Device>,
    rs: *mut c_void,
    spirv: &[u8],
) -> *mut c_void {
    let mut desc: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
    desc.root_signature = rs;
    desc.vs = D3D12_SHADER_BYTECODE {
        shader_bytecode: spirv.as_ptr() as *const c_void,
        byte_length: spirv.len(),
    };
    desc.ps = D3D12_SHADER_BYTECODE {
        shader_bytecode: spirv.as_ptr() as *const c_void,
        byte_length: spirv.len(),
    };
    desc.num_render_targets = 1;
    desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.dsv_format = DXGI_FORMAT_UNKNOWN;
    desc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    desc.sample_desc = DXGI_SAMPLE_DESC {
        count: 1,
        quality: 0,
    };
    let mut out = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_graphics_pipeline_state)(
            dev.as_void_ptr(),
            &desc,
            &IID_ID3D12PIPELINE_STATE,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK);
    out
}

fn create_sv_srv_heap(dev: &ComPtr<ID3D12Device>, count: u32) -> *mut c_void {
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: count,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    let mut out = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_descriptor_heap)(
            dev.as_void_ptr(),
            &desc,
            &IID_ID3D12DESCRIPTOR_HEAP,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK);
    out
}

fn create_queue_alloc_list(dev: &ComPtr<ID3D12Device>) -> (*mut c_void, *mut c_void, *mut c_void) {
    let qdesc = D3D12_COMMAND_QUEUE_DESC::default();
    let mut queue = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_command_queue)(
                dev.as_void_ptr(),
                &qdesc,
                &IID_ID3D12COMMAND_QUEUE,
                &mut queue,
            )
        },
        S_OK
    );
    let mut alloc = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_command_allocator)(
                dev.as_void_ptr(),
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc,
            )
        },
        S_OK
    );
    let mut cl = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_command_list)(
                dev.as_void_ptr(),
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl,
            )
        },
        S_OK
    );
    (queue, alloc, cl)
}

fn heap_gpu_handle(heap: *mut c_void) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    let vtbl = unsafe { &*(*(heap as *const ID3D12DescriptorHeap)).vtbl };
    unsafe { (vtbl.get_gpu_handle)(heap) }
}

fn cmdlist_vtbl(cl: *mut c_void) -> &'static nyxia_d3d12::cmdlist::ID3D12GraphicsCommandListVtbl {
    unsafe { &*(*(cl as *const ID3D12GraphicsCommandList)).vtbl }
}

fn queue_vtbl(queue: *mut c_void) -> &'static nyxia_d3d12::queue::ID3D12CommandQueueVtbl {
    unsafe { &*(*(queue as *const ID3D12CommandQueue)).vtbl }
}

fn sample_root_params() -> Vec<RootParamMeta> {
    vec![
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        },
        RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![gantry_host_api::pipeline::TableRange::new(
                gantry_host_api::descriptor::DescriptorKind::ShaderResourceView,
                4,
            )],
        },
    ]
}

#[test]
fn test1_root_sig_released_before_pso_bind_and_execute_succeeds() {
    let host = Arc::new(LifetimeTrackingHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let spirv = minimal_spirv_bytes();

    let rs = create_root_sig_com(&dev, sample_root_params());
    let rs_id = unsafe { &*(rs as *const nyxia_d3d12::root_sig::ID3D12RootSignature) }
        .state
        .id;
    let cs_pso = create_compute_pso_com(&dev, rs, &spirv);
    let gfx_pso = create_graphics_pso_com(&dev, rs, &spirv);
    let sv_heap = create_sv_srv_heap(&dev, 8);

    // Release ID3D12RootSignature to refcount 0 while PSOs are still live.
    assert_eq!(unsafe { com_release(rs) }, 0);
    assert!(host.destroy_events().is_empty());
    assert!(host.live_root_sigs.lock().unwrap().contains(&rs_id));

    let (queue, alloc, cl) = create_queue_alloc_list(&dev);
    let cv = cmdlist_vtbl(cl);
    let qv = queue_vtbl(queue);
    let heaps = [sv_heap];
    let gpu0 = heap_gpu_handle(sv_heap);
    unsafe {
        (cv.set_descriptor_heaps)(cl, 1, heaps.as_ptr());
        (cv.set_pipeline_state)(cl, cs_pso);
        (cv.set_compute_root_32bit_constants)(
            cl,
            0,
            2,
            [0x11u32, 0x22].as_ptr() as *const c_void,
            0,
        );
        (cv.set_compute_root_descriptor_table)(cl, 1, gpu0);
        (cv.dispatch)(cl, 1, 1, 1);

        (cv.set_pipeline_state)(cl, gfx_pso);
        (cv.set_graphics_root_32bit_constants)(
            cl,
            0,
            2,
            [0x33u32, 0x44].as_ptr() as *const c_void,
            0,
        );
        (cv.set_graphics_root_descriptor_table)(cl, 1, gpu0);
        assert_eq!((cv.close)(cl), S_OK);
        let lists = [cl];
        (qv.execute_command_lists)(queue, 1, lists.as_ptr());
    }
    assert_eq!(host.invalid_handles(), 0);
    assert!(host.destroy_events().is_empty());

    unsafe {
        assert_eq!(com_release(cl), 0);
        assert_eq!(com_release(alloc), 0);
        assert_eq!(com_release(queue), 0);
        assert_eq!(com_release(cs_pso), 0);
        assert_eq!(com_release(gfx_pso), 0);
        assert_eq!(com_release(sv_heap), 0);
    }
    assert!(host.destroy_events().is_empty());

    drop(dev);
    let events = host.destroy_events();
    let rs_destroys: Vec<usize> = events
        .iter()
        .enumerate()
        .filter_map(|(i, e)| (*e == DestroyEvent::RootSig(rs_id)).then_some(i))
        .collect();
    assert_eq!(rs_destroys.len(), 1, "RootSignatureId destroyed once");
    let rs_idx = rs_destroys[0];
    for (i, e) in events.iter().enumerate() {
        if matches!(
            e,
            DestroyEvent::ComputePso(_) | DestroyEvent::GraphicsPso(_)
        ) {
            assert!(
                i < rs_idx,
                "pipelines must be destroyed before root signature: {events:?}"
            );
        }
    }
}

#[test]
fn test2_psos_released_after_bind_before_root_calls_and_execute_succeeds() {
    let host = Arc::new(LifetimeTrackingHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    dev.state.set_eager_pipelines(true);
    let spirv = minimal_spirv_bytes();

    let rs = create_root_sig_com(&dev, sample_root_params());
    let cs_a = create_compute_pso_com(&dev, rs, &spirv);
    let cs_b = create_compute_pso_com(&dev, rs, &spirv);
    let gfx_a = create_graphics_pso_com(&dev, rs, &spirv);
    let gfx_b = create_graphics_pso_com(&dev, rs, &spirv);
    let sv_heap = create_sv_srv_heap(&dev, 8);

    let (queue, alloc, cl) = create_queue_alloc_list(&dev);
    let cv = cmdlist_vtbl(cl);
    let qv = queue_vtbl(queue);
    let heaps = [sv_heap];
    let gpu0 = heap_gpu_handle(sv_heap);

    let cs_a_id = match &unsafe { &*(cs_a as *const ID3D12PipelineState) }.state.kind {
        nyxia_d3d12::pipeline::PipelineKind::Compute(t) => t
            .materialized_id()
            .expect("eager compute pso is materialized at create time"),
        _ => panic!("expected compute pso"),
    };
    let cs_b_id = match &unsafe { &*(cs_b as *const ID3D12PipelineState) }.state.kind {
        nyxia_d3d12::pipeline::PipelineKind::Compute(t) => t
            .materialized_id()
            .expect("eager compute pso is materialized at create time"),
        _ => panic!("expected compute pso"),
    };

    unsafe {
        (cv.set_descriptor_heaps)(cl, 1, heaps.as_ptr());
        (cv.set_pipeline_state)(cl, cs_a);
        (cv.dispatch)(cl, 1, 1, 1);
        (cv.set_pipeline_state)(cl, cs_b);
        assert_eq!(com_release(cs_a), 0);
        assert_eq!(com_release(cs_b), 0);
        (cv.set_compute_root_32bit_constants)(cl, 0, 2, [1u32, 2].as_ptr() as *const c_void, 0);
        (cv.set_compute_root_descriptor_table)(cl, 1, gpu0);
        (cv.dispatch)(cl, 1, 1, 1);

        (cv.set_pipeline_state)(cl, gfx_a);
        (cv.set_pipeline_state)(cl, gfx_b);
        assert_eq!(com_release(gfx_a), 0);
        assert_eq!(com_release(gfx_b), 0);
        (cv.set_graphics_root_32bit_constants)(cl, 0, 2, [3u32, 4].as_ptr() as *const c_void, 0);
        (cv.set_graphics_root_descriptor_table)(cl, 1, gpu0);

        assert_eq!((cv.close)(cl), S_OK);
        let lists = [cl];
        (qv.execute_command_lists)(queue, 1, lists.as_ptr());
    }
    assert_eq!(host.invalid_handles(), 0);
    assert!(
        host.destroy_events().is_empty(),
        "no handle destroyed while device and command list are alive"
    );

    unsafe {
        assert_eq!(com_release(cl), 0);
        assert_eq!(com_release(alloc), 0);
        assert_eq!(com_release(queue), 0);
        assert_eq!(com_release(rs), 0);
        assert_eq!(com_release(sv_heap), 0);
    }
    assert!(host.destroy_events().is_empty());

    drop(dev);
    let events = host.destroy_events();
    let cs_a_count = events
        .iter()
        .filter(|e| **e == DestroyEvent::ComputePso(cs_a_id))
        .count();
    let cs_b_count = events
        .iter()
        .filter(|e| **e == DestroyEvent::ComputePso(cs_b_id))
        .count();
    let gfx_count = events
        .iter()
        .filter(|e| matches!(e, DestroyEvent::GraphicsPso(_)))
        .count();
    assert_eq!(cs_a_count, 1);
    assert_eq!(cs_b_count, 1);
    // gfx_a and gfx_b are identical translated PSOs: the canonical registry shares one
    // template, so a single host pipeline is materialized (at first bind) and retired once.
    assert_eq!(gfx_count, 1);
}

#[test]
fn test3_descriptor_heap_released_before_close_and_execute_succeeds() {
    let host = Arc::new(LifetimeTrackingHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let spirv = minimal_spirv_bytes();

    let rs = create_root_sig_com(&dev, sample_root_params());
    let cs_pso = create_compute_pso_com(&dev, rs, &spirv);
    let gfx_pso = create_graphics_pso_com(&dev, rs, &spirv);
    let sv_heap = create_sv_srv_heap(&dev, 8);
    let heap_id = unsafe { &*(sv_heap as *const ID3D12DescriptorHeap) }
        .state
        .entry
        .host_heap_id()
        .expect("host heap id");
    let gpu0 = heap_gpu_handle(sv_heap);

    let (queue, alloc, cl) = create_queue_alloc_list(&dev);
    let cv = cmdlist_vtbl(cl);
    let qv = queue_vtbl(queue);
    let heaps = [sv_heap];
    unsafe {
        (cv.set_descriptor_heaps)(cl, 1, heaps.as_ptr());
        (cv.set_compute_root_signature)(cl, rs);
        (cv.set_graphics_root_signature)(cl, rs);
        (cv.set_compute_root_descriptor_table)(cl, 1, gpu0);
        (cv.set_graphics_root_descriptor_table)(cl, 1, gpu0);
        (cv.set_pipeline_state)(cl, cs_pso);
        (cv.dispatch)(cl, 1, 1, 1);
        (cv.set_pipeline_state)(cl, gfx_pso);

        // Release descriptor heap to refcount 0 BEFORE Close and ExecuteCommandLists.
        assert_eq!(com_release(sv_heap), 0);
        assert!(host.destroy_events().is_empty());
        assert!(host.live_heaps.lock().unwrap().contains(&heap_id));

        assert_eq!((cv.close)(cl), S_OK);
        let lists = [cl];
        (qv.execute_command_lists)(queue, 1, lists.as_ptr());
    }
    assert_eq!(host.invalid_handles(), 0);
    assert!(host.destroy_events().is_empty());

    unsafe {
        assert_eq!(com_release(cl), 0);
        assert_eq!(com_release(alloc), 0);
        assert_eq!(com_release(queue), 0);
        assert_eq!(com_release(cs_pso), 0);
        assert_eq!(com_release(gfx_pso), 0);
        assert_eq!(com_release(rs), 0);
    }
    assert!(host.destroy_events().is_empty());

    drop(dev);
    let heap_destroys = host
        .destroy_events()
        .into_iter()
        .filter(|e| *e == DestroyEvent::DescriptorHeap(heap_id))
        .count();
    assert_eq!(heap_destroys, 1);
}

#[test]
fn test4_device_drop_with_failing_wait_idle_destroys_zero_handles() {
    let host = Arc::new(LifetimeTrackingHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let spirv = minimal_spirv_bytes();

    let rs = create_root_sig_com(&dev, sample_root_params());
    let cs_pso = create_compute_pso_com(&dev, rs, &spirv);
    let gfx_pso = create_graphics_pso_com(&dev, rs, &spirv);
    let sv_heap = create_sv_srv_heap(&dev, 8);

    unsafe {
        assert_eq!(com_release(cs_pso), 0);
        assert_eq!(com_release(gfx_pso), 0);
        assert_eq!(com_release(sv_heap), 0);
        assert_eq!(com_release(rs), 0);
    }
    assert!(host.destroy_events().is_empty());

    host.fail_wait_idle.store(true, Ordering::Release);
    drop(dev);
    assert_eq!(host.wait_idle_calls(), 1);
    assert!(
        host.destroy_events().is_empty(),
        "failing wait_idle must fail closed and destroy zero retired handles"
    );
}

#[test]
fn test5_set_pipeline_state_rollback_preserves_prior_compute_binding_on_error() {
    let host = Arc::new(LifetimeTrackingHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    dev.state.set_eager_pipelines(true);
    let spirv = minimal_spirv_bytes();

    let rs_a = create_root_sig_com(
        &dev,
        vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        }],
    );
    let rs_b = create_root_sig_com(
        &dev,
        vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        }],
    );
    let cs_a = create_compute_pso_com(&dev, rs_a, &spirv);
    let cs_b = create_compute_pso_com(&dev, rs_b, &spirv);
    let cs_a_id = match &unsafe { &*(cs_a as *const ID3D12PipelineState) }.state.kind {
        nyxia_d3d12::pipeline::PipelineKind::Compute(t) => t
            .materialized_id()
            .expect("eager compute pso is materialized at create time"),
        _ => panic!("expected compute pso"),
    };
    let cs_b_id = match &unsafe { &*(cs_b as *const ID3D12PipelineState) }.state.kind {
        nyxia_d3d12::pipeline::PipelineKind::Compute(t) => t
            .materialized_id()
            .expect("eager compute pso is materialized at create time"),
        _ => panic!("expected compute pso"),
    };

    let (queue, alloc, cl) = create_queue_alloc_list(&dev);
    let cv = cmdlist_vtbl(cl);

    unsafe {
        (cv.set_pipeline_state)(cl, cs_a);
        (cv.set_compute_root_signature)(cl, rs_a);
        (cv.set_compute_root_32bit_constants)(
            cl,
            0,
            4,
            [10u32, 20, 30, 40].as_ptr() as *const c_void,
            0,
        );
    }

    // Inject host error when binding cs_b; prior cs_a and its 4-dword pso_params must remain intact.
    *host.fail_bind_compute_pso.lock().unwrap() = Some(cs_b_id);
    unsafe {
        (cv.set_pipeline_state)(cl, cs_b);
    }
    *host.fail_bind_compute_pso.lock().unwrap() = None;

    let cl_obj = unsafe { &*(cl as *const ID3D12GraphicsCommandList) };
    assert_eq!(
        cl_obj.state.last_recorded_error_op(),
        Some("SetPipelineState")
    );

    // Dispatching still sees cs_a's 4-dword root constants (no mismatch/truncation from cs_b).
    unsafe {
        (cv.dispatch)(cl, 1, 1, 1);
    }
    assert_eq!(*host.bound_compute_psos.lock().unwrap(), vec![cs_a_id]);
    assert_eq!(
        *host.root_constants_recorded.lock().unwrap(),
        vec![(0, vec![10, 20, 30, 40])]
    );

    unsafe {
        assert_eq!(com_release(cl), 0);
        assert_eq!(com_release(alloc), 0);
        assert_eq!(com_release(queue), 0);
        assert_eq!(com_release(cs_a), 0);
        assert_eq!(com_release(cs_b), 0);
        assert_eq!(com_release(rs_a), 0);
        assert_eq!(com_release(rs_b), 0);
    }
    drop(dev);
    assert_eq!(host.invalid_handles(), 0);
}
