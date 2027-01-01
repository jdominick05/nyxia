//! Focused unit tests for null CBV/SRV/UAV descriptors, Xbox `CreateUnorderedAccessViewX`
//! (slot 71) texture dimensions, and sparse/partially-populated root descriptor tables.
//!
//! All descriptors, addresses, handles, and host resources are synthetic.

use nyxia_d3d12::nyxia_guest_fn_ptr;
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::transmute;
use std::sync::{Arc, Mutex};

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
    Filter, SamplerDesc,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState,
    RenderTargetState, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage, TableRange,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, MemoryHeapDesc, TextureDesc, TextureViewDesc,
    TextureViewDimension,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuAddress, GpuError,
    GpuResult, GraphicsPipelineId, HeapId, HostGpu, MappedRange, RootSignatureId, SwapchainId,
    TextureId, TextureViewId,
};

use nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList;
use nyxia_d3d12::com::{
    ComPtr, IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12COMMAND_QUEUE, IID_ID3D12DESCRIPTOR_HEAP,
    IID_ID3D12DEVICE11, IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12RESOURCE,
    IID_ID3D12ROOT_SIGNATURE, IUnknownVtbl, S_OK,
};
use nyxia_d3d12::device::ID3D12Device;
use nyxia_d3d12::heap::{CpuDescriptorSlot, ID3D12DescriptorHeap, UavTextureSubresource};
use nyxia_d3d12::pipeline::{
    GraphicsPipelineTemplate, ID3D12PipelineState, new_compute_pipeline, new_graphics_pipeline,
};
use nyxia_d3d12::queue::ID3D12CommandQueue;
use nyxia_d3d12::root_sig::{ID3D12RootSignature, NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::trace::guid_to_bytes;
use nyxia_d3d12::types::{
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_COMMAND_LIST_TYPE_COMPUTE,
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_CONSTANT_BUFFER_VIEW_DESC,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_NONE, D3D12_SAMPLER_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC,
    D3D12_SHADER_RESOURCE_VIEW_DESC_X, D3D12_SRV_DIMENSION_BUFFER, D3D12_SRV_DIMENSION_TEXTURE2D,
    D3D12_UAV_DIMENSION_BUFFER, D3D12_UNORDERED_ACCESS_VIEW_DESC,
    D3D12_UNORDERED_ACCESS_VIEW_DESC_X, DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R9G9B9E5_SHAREDEXP, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_UNKNOWN,
};
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, win64_d3d12_create_device, win64_d3d12_xbox_create_device,
};

const D3D12_UAV_DIMENSION_TEXTURE1D: u32 = 2;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2DARRAY: u32 = 5;
const D3D12_UAV_DIMENSION_TEXTURE3D: u32 = 8;

type Slot70Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *const c_void,
        u64,
        *const c_void,
        u32,
        *const c_void,
        *const c_void,
        *mut c_void,
    ) -> i32
);

type Slot71Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *const c_void,
        *const c_void,
        D3D12_CPU_DESCRIPTOR_HANDLE,
    )
);

type Slot133Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ) -> i32
);

struct TrackingHost {
    inner: MockHost,
    tex_creates: Mutex<Vec<(TextureId, TextureDesc)>>,
    view_creates: Mutex<Vec<(TextureViewId, TextureViewDesc)>>,
    destroyed_views: Mutex<Vec<TextureViewId>>,
    writes: Mutex<Vec<(DescriptorHeapId, u32, Vec<Descriptor>)>>,
    written_ranges: Mutex<Vec<DescriptorRange>>,
    fail_next_write: Mutex<Option<GpuError>>,
}

impl TrackingHost {
    fn new() -> Self {
        Self {
            inner: MockHost::new(),
            tex_creates: Mutex::new(Vec::new()),
            view_creates: Mutex::new(Vec::new()),
            destroyed_views: Mutex::new(Vec::new()),
            writes: Mutex::new(Vec::new()),
            written_ranges: Mutex::new(Vec::new()),
            fail_next_write: Mutex::new(None),
        }
    }

    fn take_writes(&self) -> Vec<(DescriptorHeapId, u32, Vec<Descriptor>)> {
        std::mem::take(&mut *self.writes.lock().unwrap())
    }
}

impl HostGpu for TrackingHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn features(&self) -> &Features {
        self.inner.features()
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
        let id = self.inner.create_texture(desc)?;
        self.tex_creates.lock().unwrap().push((id, *desc));
        Ok(id)
    }
    fn destroy_texture(&self, texture: TextureId) {
        self.inner.destroy_texture(texture);
    }
    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.inner.texture_desc(texture)
    }
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        let id = self.inner.create_texture_view(desc)?;
        self.view_creates.lock().unwrap().push((id, *desc));
        Ok(id)
    }
    fn destroy_texture_view(&self, view: TextureViewId) {
        self.destroyed_views.lock().unwrap().push(view);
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
        first_slot: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        if let Some(err) = self.fail_next_write.lock().unwrap().take() {
            return Err(err);
        }
        self.inner
            .write_descriptors(heap, first_slot, descriptors)?;
        self.writes
            .lock()
            .unwrap()
            .push((heap, first_slot, descriptors.to_vec()));
        Ok(())
    }
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.written_ranges.lock().unwrap().push(range);
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, signature: RootSignatureId) {
        self.inner.destroy_root_signature(signature);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> GpuResult<ComputePipelineId> {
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
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.inner.barriers(list, barriers)
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        target: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(list, target, color)
    }
    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        target: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(list, target, depth, stencil)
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
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc) -> GpuResult<()> {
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
    fn set_root_constants(&self, list: CommandListId, c: RootConstants<'_>) -> GpuResult<()> {
        self.inner.set_root_constants(list, c)
    }
    fn set_root_descriptor(&self, list: CommandListId, d: RootDescriptor) -> GpuResult<()> {
        self.inner.set_root_descriptor(list, d)
    }
    fn set_descriptor_table(&self, list: CommandListId, t: DescriptorTable<'_>) -> GpuResult<()> {
        self.inner.set_descriptor_table(list, t)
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
        first: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(list, first, views)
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
}

unsafe fn com_release(ptr: *mut c_void) -> u32 {
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) }
}

fn create_windows_device(host: Arc<dyn HostGpu>) -> (Arc<D3D12RuntimeContext>, *mut c_void) {
    let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    let _g = ctx.enter();
    let mut dp: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_create_device(std::ptr::null_mut(), 0xB000, &IID_ID3D12DEVICE11, &mut dp)
        },
        S_OK
    );
    (ctx, dp)
}

fn create_xbox_device(host: Arc<dyn HostGpu>) -> (Arc<D3D12RuntimeContext>, *mut c_void) {
    let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    let _g = ctx.enter();
    let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dp: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(std::ptr::null_mut(), std::ptr::null(), &riid, &mut dp)
        },
        S_OK
    );
    (ctx, dp)
}

fn create_heap(
    dp: *mut c_void,
    ty: u32,
    count: u32,
    shader_visible: bool,
) -> (
    *mut c_void,
    D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_GPU_DESCRIPTOR_HANDLE,
) {
    let dev = unsafe { &*(dp as *const ID3D12Device) };
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty,
        num_descriptors: count,
        flags: if shader_visible {
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
        } else {
            0
        },
        node_mask: 0,
    };
    let mut hp: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_descriptor_heap)(dp, &desc, &IID_ID3D12DESCRIPTOR_HEAP, &mut hp)
        },
        S_OK
    );
    let heap = unsafe { &*(hp as *const ID3D12DescriptorHeap) };
    let cpu = unsafe { ((*heap.vtbl).get_cpu_handle)(hp) };
    let gpu = unsafe { ((*heap.vtbl).get_gpu_handle)(hp) };
    (hp, cpu, gpu)
}

fn cpu_at(base: D3D12_CPU_DESCRIPTOR_HANDLE, slot: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: base.ptr + slot * 32,
    }
}

fn read_slot(hp: *mut c_void, slot: usize) -> CpuDescriptorSlot {
    let heap = unsafe { &*(hp as *const ID3D12DescriptorHeap) };
    heap.state.entry.slots.read().unwrap()[slot]
}

fn read_uav_sub(hp: *mut c_void, slot: u32) -> Option<UavTextureSubresource> {
    let heap = unsafe { &*(hp as *const ID3D12DescriptorHeap) };
    heap.state.entry.get_uav_subresource(slot)
}

#[test]
fn null_cbv_srv_uav_write_zero_raw_buffer_descriptor() {
    let host = Arc::new(TrackingHost::new());
    let (ctx, dp) = create_windows_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let _g = ctx.enter();
    let dvt = unsafe { &*(*(dp as *const ID3D12Device)).vtbl };
    let (hp, cpu, _) = create_heap(dp, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8, false);
    let expected = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)));

    let cbv_zero_va = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: 0,
        size_in_bytes: 256,
    };
    let cbv_zero_size = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: 0x1000,
        size_in_bytes: 0,
    };
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };

    unsafe {
        (dvt.create_constant_buffer_view)(dp, std::ptr::null(), cpu_at(cpu, 0));
        (dvt.create_constant_buffer_view)(dp, &cbv_zero_va, cpu_at(cpu, 1));
        (dvt.create_constant_buffer_view)(dp, &cbv_zero_size, cpu_at(cpu, 2));
        (dvt.create_shader_resource_view)(dp, std::ptr::null_mut(), &srv_desc, cpu_at(cpu, 3));
        (dvt.create_shader_resource_view)(
            dp,
            std::ptr::null_mut(),
            std::ptr::null(),
            cpu_at(cpu, 4),
        );
        (dvt.create_unordered_access_view)(
            dp,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &uav_desc,
            cpu_at(cpu, 5),
        );
        (dvt.create_unordered_access_view)(
            dp,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null(),
            cpu_at(cpu, 6),
        );
    }

    for slot in 0..7 {
        assert_eq!(read_slot(hp, slot), expected, "slot {slot}");
    }
    assert_eq!(read_slot(hp, 7), CpuDescriptorSlot::Empty);
    assert_eq!(host.take_writes().len(), 7);
    assert_eq!(host.written_ranges.lock().unwrap().len(), 7);

    unsafe {
        assert_eq!(com_release(hp), 0);
        assert_eq!(com_release(dp), 0);
    }
}

#[test]
fn xbox_srv_x_and_uav_x_zero_va_write_null_descriptor() {
    let host = Arc::new(TrackingHost::new());
    let (ctx, dp) = create_xbox_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let _g = ctx.enter();
    let (hp, cpu, _) = create_heap(dp, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8, false);
    let expected = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)));

    let vtbl_raw = unsafe { *(dp as *const *const usize) };
    let slot70: Slot70Fn = unsafe { transmute::<usize, Slot70Fn>(*vtbl_raw.add(70)) };
    let slot71: Slot71Fn = unsafe { transmute::<usize, Slot71Fn>(*vtbl_raw.add(71)) };

    let rd_buf = D3D12_RESOURCE_DESC::buffer(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let mut rd_1d = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        16,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    rd_1d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    let rd_2d = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        16,
        16,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    let mut rd_3d = rd_2d;
    rd_3d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    rd_3d.depth_or_array_size = 4;

    let srv_buf_null = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        ..Default::default()
    };
    let srv_tex_null = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };

    unsafe {
        assert_eq!(
            slot70(
                dp,
                std::ptr::from_ref(&rd_buf).cast(),
                std::ptr::from_ref(&srv_buf_null) as u64,
                cpu_at(cpu, 0).ptr as *const c_void,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            ),
            S_OK
        );
        assert_eq!(
            slot70(
                dp,
                std::ptr::from_ref(&rd_2d).cast(),
                std::ptr::from_ref(&srv_tex_null) as u64,
                cpu_at(cpu, 1).ptr as *const c_void,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            ),
            S_OK
        );
    }

    for (slot_idx, rd, dim) in [
        (2, &rd_buf, D3D12_UAV_DIMENSION_BUFFER),
        (3, &rd_1d, D3D12_UAV_DIMENSION_TEXTURE1D),
        (4, &rd_2d, D3D12_UAV_DIMENSION_TEXTURE2D),
        (5, &rd_2d, D3D12_UAV_DIMENSION_TEXTURE2DARRAY),
        (6, &rd_3d, D3D12_UAV_DIMENSION_TEXTURE3D),
    ] {
        let uav_null = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: dim,
            ..Default::default()
        };
        unsafe {
            slot71(
                dp,
                std::ptr::from_ref(rd).cast(),
                std::ptr::from_ref(&uav_null).cast(),
                cpu_at(cpu, slot_idx),
            );
        }
    }

    let uav_bad = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        view_dimension: 99,
        ..Default::default()
    };
    unsafe {
        slot71(
            dp,
            std::ptr::from_ref(&rd_2d).cast(),
            std::ptr::from_ref(&uav_bad).cast(),
            cpu_at(cpu, 7),
        );
    }

    for slot in 0..7 {
        assert_eq!(read_slot(hp, slot), expected, "slot {slot}");
    }
    assert_eq!(read_slot(hp, 7), CpuDescriptorSlot::Empty);
    assert!(host.tex_creates.lock().unwrap().is_empty());

    unsafe {
        assert_eq!(com_release(hp), 0);
        assert_eq!(com_release(dp), 0);
    }
}

#[test]
fn xbox_uav_x_texture_dimensions_subresources_and_failure_cleanup() {
    let host = Arc::new(TrackingHost::new());
    let (ctx, dp) = create_xbox_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let _g = ctx.enter();
    let (hp, cpu, _) = create_heap(dp, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 13, false);

    let vtbl_raw = unsafe { *(dp as *const *const usize) };
    let slot70: Slot70Fn = unsafe { transmute::<usize, Slot70Fn>(*vtbl_raw.add(70)) };
    let slot71: Slot71Fn = unsafe { transmute::<usize, Slot71Fn>(*vtbl_raw.add(71)) };
    let slot133: Slot133Fn = unsafe { transmute::<usize, Slot133Fn>(*vtbl_raw.add(133)) };

    const PLACED_VA: u64 = 0x0000_0500_0000_0000;
    let mut rd_placed = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        32,
        32,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    rd_placed.depth_or_array_size = 4;
    rd_placed.mip_levels = 4;

    let mut placed_res: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            slot133(
                dp,
                PLACED_VA as usize,
                std::ptr::from_ref(&rd_placed) as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                std::ptr::from_ref(&IID_ID3D12RESOURCE) as usize,
                std::ptr::from_mut(&mut placed_res) as usize,
                0,
                0,
                0,
                0,
            )
        },
        S_OK
    );
    assert_eq!(host.tex_creates.lock().unwrap().len(), 1);
    let placed_tex_id = host.tex_creates.lock().unwrap()[0].0;

    // Slot 0: TEXTURE2D UAV on placed texture, mip 2.
    let uav_2d = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        first_element_or_mip: 2,
        gpu_virtual_address: PLACED_VA,
        ..Default::default()
    };
    unsafe {
        slot71(
            dp,
            std::ptr::from_ref(&rd_placed).cast(),
            std::ptr::from_ref(&uav_2d).cast(),
            cpu_at(cpu, 0),
        );
    }
    assert_eq!(
        host.tex_creates.lock().unwrap().len(),
        1,
        "reuses placed texture"
    );
    assert_eq!(
        read_uav_sub(hp, 0),
        Some(UavTextureSubresource {
            base_mip: 2,
            base_layer: 0,
            layer_count: 1,
        })
    );
    let (v0, d0) = host.view_creates.lock().unwrap()[0];
    assert_eq!(
        read_slot(hp, 0),
        CpuDescriptorSlot::Shader(Descriptor::StorageTexture(v0))
    );
    assert_eq!(d0.texture, placed_tex_id);
    assert_eq!(d0.dimension, TextureViewDimension::D2);
    assert_eq!(d0.base_mip, 2);
    assert_eq!(d0.mip_count, 1);

    // Slot 1: TEXTURE2DARRAY UAV on placed texture, mip 1, first layer 1, count 2.
    let uav_2d_arr = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        first_element_or_mip: 1 | (1u64 << 32),
        num_elements_or_plane: 2,
        gpu_virtual_address: PLACED_VA,
        ..Default::default()
    };
    unsafe {
        slot71(
            dp,
            std::ptr::from_ref(&rd_placed).cast(),
            std::ptr::from_ref(&uav_2d_arr).cast(),
            cpu_at(cpu, 1),
        );
    }
    assert_eq!(host.tex_creates.lock().unwrap().len(), 1);
    assert_eq!(
        read_uav_sub(hp, 1),
        Some(UavTextureSubresource {
            base_mip: 1,
            base_layer: 1,
            layer_count: 2,
        })
    );
    let (v1, d1) = host.view_creates.lock().unwrap()[1];
    assert_eq!(
        read_slot(hp, 1),
        CpuDescriptorSlot::Shader(Descriptor::StorageTexture(v1))
    );
    assert_eq!(d1.dimension, TextureViewDimension::D2Array);
    assert_eq!((d1.base_mip, d1.base_layer, d1.layer_count), (1, 1, 2));

    // Slot 2: TEXTURE2DARRAY with num_elements_or_plane = u32::MAX expands to remaining layers.
    let uav_2d_arr_all = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        num_elements_or_plane: u32::MAX,
        ..uav_2d_arr
    };
    unsafe {
        slot71(
            dp,
            std::ptr::from_ref(&rd_placed).cast(),
            std::ptr::from_ref(&uav_2d_arr_all).cast(),
            cpu_at(cpu, 2),
        );
    }
    assert_eq!(
        read_uav_sub(hp, 2),
        Some(UavTextureSubresource {
            base_mip: 1,
            base_layer: 1,
            layer_count: 3,
        })
    );

    // Slot 3: Inline TEXTURE1D UAV gets STORAGE usage.
    const TEX1D_VA: u64 = 0x0000_0500_0001_0000;
    let mut rd_1d = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        32,
        1,
        D3D12_RESOURCE_FLAG_NONE,
    );
    rd_1d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    let uav_1d = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE1D,
        gpu_virtual_address: TEX1D_VA,
        ..Default::default()
    };
    unsafe {
        slot71(
            dp,
            std::ptr::from_ref(&rd_1d).cast(),
            std::ptr::from_ref(&uav_1d).cast(),
            cpu_at(cpu, 3),
        );
    }
    assert!(matches!(
        read_slot(hp, 3),
        CpuDescriptorSlot::Shader(Descriptor::StorageTexture(_))
    ));
    assert_eq!(
        read_uav_sub(hp, 3),
        Some(UavTextureSubresource {
            base_mip: 0,
            base_layer: 0,
            layer_count: 1,
        })
    );
    let inline_1d_desc = host.tex_creates.lock().unwrap()[1].1;
    assert!(inline_1d_desc.usage.unordered_access);

    // Slot 4: Inline TEXTURE3D UAV gets STORAGE usage.
    const TEX3D_VA: u64 = 0x0000_0500_0002_0000;
    let mut rd_3d =
        D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_R8G8B8A8_UNORM, 8, 8, D3D12_RESOURCE_FLAG_NONE);
    rd_3d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    rd_3d.depth_or_array_size = 4;
    let uav_3d = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
        gpu_virtual_address: TEX3D_VA,
        ..Default::default()
    };
    unsafe {
        slot71(
            dp,
            std::ptr::from_ref(&rd_3d).cast(),
            std::ptr::from_ref(&uav_3d).cast(),
            cpu_at(cpu, 4),
        );
    }
    assert!(matches!(
        read_slot(hp, 4),
        CpuDescriptorSlot::Shader(Descriptor::StorageTexture(_))
    ));
    assert_eq!(
        read_uav_sub(hp, 4),
        Some(UavTextureSubresource {
            base_mip: 0,
            base_layer: 0,
            layer_count: 1,
        })
    );
    let inline_3d_desc = host.tex_creates.lock().unwrap()[2].1;
    assert!(inline_3d_desc.usage.unordered_access);

    // Slots 5 & 6: SRV-X inline texture without ALLOW_UNORDERED_ACCESS must NOT be reused by UAV-X.
    const SHARED_VA: u64 = 0x0000_0500_0003_0000;
    let rd_srv_only = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        16,
        16,
        D3D12_RESOURCE_FLAG_NONE,
    );
    let srv_shared = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        gpu_virtual_address: SHARED_VA,
        ..Default::default()
    };
    let uav_shared = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        gpu_virtual_address: SHARED_VA,
        ..Default::default()
    };
    unsafe {
        assert_eq!(
            slot70(
                dp,
                std::ptr::from_ref(&rd_srv_only).cast(),
                std::ptr::from_ref(&srv_shared) as u64,
                cpu_at(cpu, 5).ptr as *const c_void,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            ),
            S_OK
        );
        let tex_count_after_srv = host.tex_creates.lock().unwrap().len();
        slot71(
            dp,
            std::ptr::from_ref(&rd_srv_only).cast(),
            std::ptr::from_ref(&uav_shared).cast(),
            cpu_at(cpu, 6),
        );
        let creates = host.tex_creates.lock().unwrap();
        assert_eq!(creates.len(), tex_count_after_srv + 1);
        assert!(!creates[tex_count_after_srv - 1].1.usage.unordered_access);
        assert!(creates[tex_count_after_srv].1.usage.unordered_access);
    }

    // Slot 7: BC format rejected.
    let rd_bc =
        D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_BC1_UNORM, 16, 16, D3D12_RESOURCE_FLAG_NONE);
    let uav_bc = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        format: DXGI_FORMAT_BC1_UNORM,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        gpu_virtual_address: 0x0000_0500_0004_0000,
        ..Default::default()
    };
    unsafe {
        slot71(
            dp,
            std::ptr::from_ref(&rd_bc).cast(),
            std::ptr::from_ref(&uav_bc).cast(),
            cpu_at(cpu, 7),
        );
    }
    assert_eq!(read_slot(hp, 7), CpuDescriptorSlot::Empty);

    // Slot 8: Out-of-range mip rejected.
    let uav_oob_mip = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        first_element_or_mip: 4,
        ..uav_2d
    };
    unsafe {
        slot71(
            dp,
            std::ptr::from_ref(&rd_placed).cast(),
            std::ptr::from_ref(&uav_oob_mip).cast(),
            cpu_at(cpu, 8),
        );
    }
    assert_eq!(read_slot(hp, 8), CpuDescriptorSlot::Empty);

    // Slot 9: Out-of-range array slice rejected.
    let uav_oob_layer = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        first_element_or_mip: 4u64 << 32,
        ..uav_2d_arr
    };
    unsafe {
        slot71(
            dp,
            std::ptr::from_ref(&rd_placed).cast(),
            std::ptr::from_ref(&uav_oob_layer).cast(),
            cpu_at(cpu, 9),
        );
    }
    assert_eq!(read_slot(hp, 9), CpuDescriptorSlot::Empty);

    // Slot 10: Write failure against the already-cached `uav_2d` view reuses the cached view
    // without allocating a duplicate and leaves the shared view alive.
    *host.fail_next_write.lock().unwrap() = Some(GpuError::OutOfMemory);
    let views_before = host.view_creates.lock().unwrap().len();
    let destroys_before = host.destroyed_views.lock().unwrap().len();
    unsafe {
        slot71(
            dp,
            std::ptr::from_ref(&rd_placed).cast(),
            std::ptr::from_ref(&uav_2d).cast(),
            cpu_at(cpu, 10),
        );
    }
    assert_eq!(read_slot(hp, 10), CpuDescriptorSlot::Empty);
    assert_eq!(read_uav_sub(hp, 10), None);
    assert_eq!(host.view_creates.lock().unwrap().len(), views_before);
    assert_eq!(host.destroyed_views.lock().unwrap().len(), destroys_before);

    // Slot 11: Placed texture created without ALLOW_UNORDERED_ACCESS is rejected by UAV-X.
    const NON_UAV_PLACED_VA: u64 = 0x0000_0500_0005_0000;
    let rd_non_uav_placed = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        16,
        16,
        D3D12_RESOURCE_FLAG_NONE,
    );
    let mut non_uav_placed_res: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            slot133(
                dp,
                NON_UAV_PLACED_VA as usize,
                std::ptr::from_ref(&rd_non_uav_placed) as usize,
                D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                0,
                std::ptr::from_ref(&IID_ID3D12RESOURCE) as usize,
                std::ptr::from_mut(&mut non_uav_placed_res) as usize,
                0,
                0,
                0,
                0,
            )
        },
        S_OK
    );
    let uav_on_non_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        gpu_virtual_address: NON_UAV_PLACED_VA,
        ..Default::default()
    };
    let views_before_non_uav = host.view_creates.lock().unwrap().len();
    unsafe {
        slot71(
            dp,
            std::ptr::from_ref(&rd_non_uav_placed).cast(),
            std::ptr::from_ref(&uav_on_non_uav).cast(),
            cpu_at(cpu, 11),
        );
    }
    assert_eq!(read_slot(hp, 11), CpuDescriptorSlot::Empty);
    assert_eq!(
        host.view_creates.lock().unwrap().len(),
        views_before_non_uav
    );

    unsafe {
        assert_eq!(com_release(non_uav_placed_res), 0);
        assert_eq!(com_release(placed_res), 0);
        assert_eq!(com_release(hp), 0);
        assert_eq!(com_release(dp), 0);
    }
}

fn constant_upload_usage() -> BufferUsage {
    BufferUsage {
        constant: true,
        shader_read: true,
        ..BufferUsage::NONE
    }
}

fn create_compute_rs_and_pso(
    host: Arc<dyn HostGpu>,
    dp: *mut c_void,
    table_count: u32,
) -> (*mut c_void, ComPtr<ID3D12PipelineState>) {
    let rs_bytes = NyrsRootSignature {
        parameters: vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange::new(
                DescriptorKind::ShaderResourceView,
                table_count,
            )],
        }],
        static_samplers: Vec::new(),
    }
    .encode();
    let dvt = unsafe { &*(*(dp as *const ID3D12Device)).vtbl };
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_root_signature)(
                dp,
                0,
                rs_bytes.as_ptr().cast(),
                rs_bytes.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            )
        },
        S_OK
    );
    let rs = unsafe { &*(rs_ptr as *const ID3D12RootSignature) };
    let cs = ShaderDesc::new(
        ShaderStage::Compute,
        ShaderCode::Spirv(&[0x0723_0203, 0x0001_0000, 0, 1, 0]),
        "main",
    );
    let pipe = host
        .create_compute_pipeline(&ComputePipelineDesc {
            root_signature: rs.state.id,
            shader: cs,
            subgroup_size: None,
        })
        .unwrap();
    let pso = new_compute_pipeline(host, pipe);
    (rs_ptr, pso)
}

#[test]
fn sparse_compute_table_fills_only_empty_slots_and_is_order_independent() {
    let host = Arc::new(TrackingHost::new());
    let (ctx, dp) = create_windows_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let _g = ctx.enter();
    let dvt = unsafe { &*(*(dp as *const ID3D12Device)).vtbl };

    let buf_id = host
        .create_buffer(
            &BufferDesc::new(256, constant_upload_usage()).in_memory(MemoryClass::Upload),
        )
        .unwrap();
    let buf_addr = host.buffer_address(buf_id).unwrap();

    let (hp, cpu, gpu) = create_heap(dp, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 6, true);
    let (rs, pso) = create_compute_rs_and_pso(Arc::clone(&host) as Arc<dyn HostGpu>, dp, 6);

    let mut alloc: *mut c_void = std::ptr::null_mut();
    let mut list: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc,
            )
        },
        S_OK
    );
    assert_eq!(
        unsafe {
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc,
                pso.as_void_ptr(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut list,
            )
        },
        S_OK
    );

    let cbv_real = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: buf_addr,
        size_in_bytes: 64,
    };
    let cbv_late = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: buf_addr + 64,
        size_in_bytes: 128,
    };
    // Pre-populate slots 0 and 3 before binding the table.
    unsafe {
        (dvt.create_constant_buffer_view)(dp, &cbv_real, cpu_at(cpu, 0));
        (dvt.create_shader_resource_view)(
            dp,
            std::ptr::null_mut(),
            std::ptr::null(),
            cpu_at(cpu, 3),
        );
    }

    let cl_vt = unsafe { &*(*(list as *const ID3D12GraphicsCommandList)).vtbl };
    let heaps = [hp];
    unsafe {
        (cl_vt.set_descriptor_heaps)(list, 1, heaps.as_ptr());
        (cl_vt.set_compute_root_signature)(list, rs);
        (cl_vt.set_compute_root_descriptor_table)(list, 0, gpu);
        // Populate slot 4 AFTER SetComputeRootDescriptorTable but BEFORE Dispatch!
        (dvt.create_constant_buffer_view)(dp, &cbv_late, cpu_at(cpu, 4));
    }
    host.take_writes();

    unsafe {
        (cl_vt.dispatch)(list, 1, 1, 1);
    }

    // Only the still-empty runs [1..3) and [5..6) should have been lazily filled.
    let fill_writes = host.take_writes();
    assert_eq!(fill_writes.len(), 2);
    assert_eq!(fill_writes[0].1, 1);
    assert_eq!(
        fill_writes[0].2,
        vec![
            Descriptor::Buffer(BufferView::raw(0, 0)),
            Descriptor::Buffer(BufferView::raw(0, 0)),
        ]
    );
    assert_eq!(fill_writes[1].1, 5);
    assert_eq!(
        fill_writes[1].2,
        vec![Descriptor::Buffer(BufferView::raw(0, 0))]
    );

    // Second dispatch hits the read-locked fast path with zero additional host writes.
    unsafe {
        (cl_vt.set_compute_root_descriptor_table)(list, 0, gpu);
        (cl_vt.dispatch)(list, 1, 1, 1);
        assert_eq!((cl_vt.close)(list), S_OK);
    }
    assert!(host.take_writes().is_empty());

    // Verify every slot's final contents.
    assert_eq!(
        read_slot(hp, 0),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(buf_addr, 64)))
    );
    assert_eq!(
        read_slot(hp, 1),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)))
    );
    assert_eq!(
        read_slot(hp, 2),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)))
    );
    assert_eq!(
        read_slot(hp, 3),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)))
    );
    assert_eq!(
        read_slot(hp, 4),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(buf_addr + 64, 128)))
    );
    assert_eq!(
        read_slot(hp, 5),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)))
    );

    unsafe {
        assert_eq!(com_release(list), 0);
        assert_eq!(com_release(alloc), 0);
        assert_eq!(com_release(rs), 0);
        assert_eq!(com_release(hp), 0);
        assert_eq!(com_release(dp), 0);
    }
    host.destroy_buffer(buf_id);
}

#[test]
fn sparse_graphics_cbv_and_sampler_tables_copy_and_replay() {
    let host = Arc::new(TrackingHost::new());
    let (ctx, dp) = create_windows_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let _g = ctx.enter();
    let dvt = unsafe { &*(*(dp as *const ID3D12Device)).vtbl };

    let buf_id = host
        .create_buffer(
            &BufferDesc::new(256, constant_upload_usage()).in_memory(MemoryClass::Upload),
        )
        .unwrap();
    let buf_addr = host.buffer_address(buf_id).unwrap();

    let (srv_hp, srv_cpu, srv_gpu) =
        create_heap(dp, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, true);
    let (srv_stg_hp, srv_stg_cpu, _) =
        create_heap(dp, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, false);
    let (smp_hp, smp_cpu, smp_gpu) = create_heap(dp, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 3, true);

    let rs_bytes = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::Sampler, 3)],
            },
        ],
        static_samplers: Vec::new(),
    }
    .encode();
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_root_signature)(
                dp,
                0,
                rs_bytes.as_ptr().cast(),
                rs_bytes.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            )
        },
        S_OK
    );
    let rs = unsafe { &*(rs_ptr as *const ID3D12RootSignature) };
    let rts = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let pipe = host
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: rs.state.id,
            vertex: ShaderDesc::new(
                ShaderStage::Vertex,
                ShaderCode::Spirv(&[0x0723_0203, 0x0001_0000, 0, 1, 0]),
                "vs",
            ),
            fragment: ShaderDesc::new(
                ShaderStage::Fragment,
                ShaderCode::Spirv(&[0x0723_0203, 0x0001_0000, 0, 1, 0]),
                "ps",
            ),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &rts,
            depth_format: None,
            depth: DepthState::default(),
            raster: RasterState::default(),
            sample_count: 1,
        })
        .unwrap();
    let mut variants = HashMap::new();
    variants.insert(
        PrimitiveTopology::TriangleList,
        Arc::new(
            nyxia_d3d12::host_handle::OwnedGraphicsPipeline::new_detached(
                Arc::clone(&host) as Arc<dyn HostGpu>,
                pipe,
            ),
        ),
    );
    let pso = new_graphics_pipeline(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        GraphicsPipelineTemplate::new(
            rs.state.id,
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
            Vec::new(),
            Vec::new(),
            rts.to_vec(),
            None,
            DepthState::default(),
            RasterState::default(),
            1,
            PrimitiveTopology::TriangleList,
            None,
            None,
            nyxia_d3d12::pipeline::GraphicsVariantCache::from_variants(variants),
            None,
        ),
    );

    let (rtv_hp, rtv_cpu, _) = create_heap(dp, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, false);
    let rt_rd = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        4,
        4,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    );
    let mut rt_res: *mut c_void = std::ptr::null_mut();
    let heap_props =
        nyxia_d3d12::types::D3D12_HEAP_PROPERTIES::new(nyxia_d3d12::types::D3D12_HEAP_TYPE_DEFAULT);
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource)(
                dp,
                &heap_props,
                0,
                &rt_rd,
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut rt_res,
            )
        },
        S_OK
    );
    unsafe {
        (dvt.create_render_target_view)(dp, rt_res, std::ptr::null(), rtv_cpu);
    }

    // Populate staging heap slot 0 (real CBV) and slot 1 (null SRV), then copy to srv_hp[2..4).
    // Leave srv_hp[0..2) and smp_hp[0], smp_hp[2] Empty!
    let cbv_real = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: buf_addr,
        size_in_bytes: 64,
    };
    let custom_sampler = D3D12_SAMPLER_DESC {
        filter: 0,
        address_u: 3,
        address_v: 3,
        address_w: 3,
        max_anisotropy: 1,
        max_lod: 8.0,
        ..Default::default()
    };
    unsafe {
        (dvt.create_constant_buffer_view)(dp, &cbv_real, cpu_at(srv_stg_cpu, 0));
        (dvt.create_shader_resource_view)(
            dp,
            std::ptr::null_mut(),
            std::ptr::null(),
            cpu_at(srv_stg_cpu, 1),
        );
        (dvt.copy_descriptors_simple)(
            dp,
            2,
            cpu_at(srv_cpu, 2),
            srv_stg_cpu,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
        (dvt.create_sampler)(dp, &custom_sampler, cpu_at(smp_cpu, 1));
    }
    let expected_custom_sampler = read_slot(smp_hp, 1);
    assert!(matches!(
        expected_custom_sampler,
        CpuDescriptorSlot::Shader(Descriptor::Sampler(s)) if s.filter == Filter::Nearest
    ));

    let q_desc = D3D12_COMMAND_QUEUE_DESC {
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        ..Default::default()
    };
    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_queue)(dp, &q_desc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr)
        },
        S_OK
    );

    let mut alloc: *mut c_void = std::ptr::null_mut();
    let mut list: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc,
            )
        },
        S_OK
    );
    assert_eq!(
        unsafe {
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc,
                pso.as_void_ptr(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut list,
            )
        },
        S_OK
    );

    let cl_vt = unsafe { &*(*(list as *const ID3D12GraphicsCommandList)).vtbl };
    let heaps = [srv_hp, smp_hp];
    let rtvs = [rtv_cpu];
    unsafe {
        (cl_vt.set_descriptor_heaps)(list, 2, heaps.as_ptr());
        (cl_vt.om_set_render_targets)(list, 1, rtvs.as_ptr(), 0, std::ptr::null());
        (cl_vt.set_graphics_root_signature)(list, rs_ptr);
        (cl_vt.set_graphics_root_descriptor_table)(list, 0, srv_gpu);
        (cl_vt.set_graphics_root_descriptor_table)(list, 1, smp_gpu);
        (cl_vt.ia_set_primitive_topology)(list, 4);
        (cl_vt.draw_instanced)(list, 3, 1, 0, 0);
        assert_eq!((cl_vt.close)(list), S_OK);
    }

    let null_buf = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)));
    let null_smp = CpuDescriptorSlot::Shader(Descriptor::Sampler(SamplerDesc::default()));
    assert_eq!(read_slot(srv_hp, 0), null_buf);
    assert_eq!(read_slot(srv_hp, 1), null_buf);
    assert_eq!(
        read_slot(srv_hp, 2),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(buf_addr, 64)))
    );
    assert_eq!(read_slot(srv_hp, 3), null_buf);
    assert_eq!(read_slot(smp_hp, 0), null_smp);
    assert_eq!(read_slot(smp_hp, 1), expected_custom_sampler);
    assert_eq!(read_slot(smp_hp, 2), null_smp);

    // Submit twice to verify resubmission/replay succeeds with sparse tables.
    let q_vt = unsafe { &*(*(queue_ptr as *const ID3D12CommandQueue)).vtbl };
    let lists = [list];
    unsafe {
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!(host.wait_idle(), Ok(()));
    }

    unsafe {
        assert_eq!(com_release(list), 0);
        assert_eq!(com_release(alloc), 0);
        assert_eq!(com_release(queue_ptr), 0);
        assert_eq!(com_release(rs_ptr), 0);
        assert_eq!(com_release(rt_res), 0);
        assert_eq!(com_release(rtv_hp), 0);
        assert_eq!(com_release(smp_hp), 0);
        assert_eq!(com_release(srv_stg_hp), 0);
        assert_eq!(com_release(srv_hp), 0);
        assert_eq!(com_release(dp), 0);
    }
    host.destroy_buffer(buf_id);
}

#[test]
fn rgb9e5_and_r32_uint_mutable_srv_forwarding() {
    // Slot 18 (Windows CreateShaderResourceView) in both directions.
    {
        let host = Arc::new(TrackingHost::new());
        let (ctx, dp) = create_windows_device(Arc::clone(&host) as Arc<dyn HostGpu>);
        let _g = ctx.enter();
        let dvt = unsafe { &*(*(dp as *const ID3D12Device)).vtbl };
        let (hp, cpu, _) = create_heap(dp, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, false);
        let heap_props = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);

        let rd_r32u = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R32_UINT,
            16,
            16,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let rd_rgb9e5 = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            16,
            16,
            D3D12_RESOURCE_FLAG_NONE,
        );
        let mut res_r32u: *mut c_void = std::ptr::null_mut();
        let mut res_rgb9e5: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                (dvt.create_committed_resource)(
                    dp,
                    &heap_props,
                    0,
                    &rd_r32u,
                    0,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut res_r32u,
                ),
                S_OK
            );
            assert_eq!(
                (dvt.create_committed_resource)(
                    dp,
                    &heap_props,
                    0,
                    &rd_rgb9e5,
                    0,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut res_rgb9e5,
                ),
                S_OK
            );
        }

        let srv_rgb9e5 = D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: 0,
            num_elements_or_mips: 1,
            structure_byte_stride: 0,
        };
        let srv_r32u = D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_R32_UINT,
            ..srv_rgb9e5
        };
        unsafe {
            (dvt.create_shader_resource_view)(dp, res_r32u, &srv_rgb9e5, cpu_at(cpu, 0));
            (dvt.create_shader_resource_view)(dp, res_rgb9e5, &srv_r32u, cpu_at(cpu, 1));
        }

        let views = host.view_creates.lock().unwrap();
        assert_eq!(views.len(), 2);
        assert_eq!(views[0].1.format, Format::R9G9B9E5Ufloat);
        assert_eq!(
            read_slot(hp, 0),
            CpuDescriptorSlot::Shader(Descriptor::Texture(views[0].0))
        );
        assert_eq!(views[1].1.format, Format::R32Uint);
        assert_eq!(
            read_slot(hp, 1),
            CpuDescriptorSlot::Shader(Descriptor::Texture(views[1].0))
        );
        drop(views);

        unsafe {
            assert_eq!(com_release(res_rgb9e5), 0);
            assert_eq!(com_release(res_r32u), 0);
            assert_eq!(com_release(hp), 0);
            assert_eq!(com_release(dp), 0);
        }
    }

    // Slot 70 (Xbox CreateShaderResourceViewX) in both directions.
    {
        let host = Arc::new(TrackingHost::new());
        let (ctx, dp) = create_xbox_device(Arc::clone(&host) as Arc<dyn HostGpu>);
        let _g = ctx.enter();
        let (hp, cpu, _) = create_heap(dp, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, false);
        let vtbl_raw = unsafe { *(dp as *const *const usize) };
        let slot70: Slot70Fn = unsafe { transmute::<usize, Slot70Fn>(*vtbl_raw.add(70)) };
        let slot133: Slot133Fn = unsafe { transmute::<usize, Slot133Fn>(*vtbl_raw.add(133)) };

        const R32U_VA: u64 = 0x0000_0600_0000_0000;
        const RGB9E5_VA: u64 = 0x0000_0600_0001_0000;
        let rd_r32u = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R32_UINT,
            16,
            16,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let rd_rgb9e5 = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            16,
            16,
            D3D12_RESOURCE_FLAG_NONE,
        );
        let mut res_r32u: *mut c_void = std::ptr::null_mut();
        let mut res_rgb9e5: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                slot133(
                    dp,
                    R32U_VA as usize,
                    std::ptr::from_ref(&rd_r32u) as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    std::ptr::from_ref(&IID_ID3D12RESOURCE) as usize,
                    std::ptr::from_mut(&mut res_r32u) as usize,
                    0,
                    0,
                    0,
                    0,
                ),
                S_OK
            );
            assert_eq!(
                slot133(
                    dp,
                    RGB9E5_VA as usize,
                    std::ptr::from_ref(&rd_rgb9e5) as usize,
                    D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
                    0,
                    std::ptr::from_ref(&IID_ID3D12RESOURCE) as usize,
                    std::ptr::from_mut(&mut res_rgb9e5) as usize,
                    0,
                    0,
                    0,
                    0,
                ),
                S_OK
            );
        }

        let srv_rgb9e5 = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: 0x1688,
            num_elements_or_mips: 1,
            gpu_virtual_address: R32U_VA,
            ..Default::default()
        };
        let srv_r32u = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R32_UINT,
            gpu_virtual_address: RGB9E5_VA,
            ..srv_rgb9e5
        };
        unsafe {
            assert_eq!(
                slot70(
                    dp,
                    std::ptr::from_ref(&rd_r32u).cast(),
                    std::ptr::from_ref(&srv_rgb9e5) as u64,
                    cpu_at(cpu, 0).ptr as *const c_void,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                ),
                S_OK
            );
            assert_eq!(
                slot70(
                    dp,
                    std::ptr::from_ref(&rd_rgb9e5).cast(),
                    std::ptr::from_ref(&srv_r32u) as u64,
                    cpu_at(cpu, 1).ptr as *const c_void,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                ),
                S_OK
            );
        }

        let views = host.view_creates.lock().unwrap();
        assert_eq!(views.len(), 2);
        assert_eq!(views[0].1.format, Format::R9G9B9E5Ufloat);
        assert_eq!(
            read_slot(hp, 0),
            CpuDescriptorSlot::Shader(Descriptor::Texture(views[0].0))
        );
        assert_eq!(views[1].1.format, Format::R32Uint);
        assert_eq!(
            read_slot(hp, 1),
            CpuDescriptorSlot::Shader(Descriptor::Texture(views[1].0))
        );
        drop(views);

        unsafe {
            assert_eq!(com_release(res_rgb9e5), 0);
            assert_eq!(com_release(res_r32u), 0);
            assert_eq!(com_release(hp), 0);
            assert_eq!(com_release(dp), 0);
        }
    }
}

#[test]
fn vk_rgb9e5_and_r32_uint_mutable_srv_pass_validation() {
    use gantry_host::context::{Context, validation_errors};
    use gantry_host::vkhost::VkHost;

    let Ok(ctx) = Context::new(true, None, None) else {
        return;
    };
    let Ok(vk_host) = VkHost::new(ctx) else {
        return;
    };
    let host: Arc<dyn HostGpu> = Arc::new(vk_host);
    let baseline_errors = validation_errors();

    let (runtime, dp) = create_windows_device(host);
    let _g = runtime.enter();
    let dvt = unsafe { &*(*(dp as *const ID3D12Device)).vtbl };
    let (hp, cpu, _) = create_heap(dp, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, false);
    let heap_props = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);

    let rd_r32u = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R32_UINT,
        16,
        16,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    let rd_rgb9e5 = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        16,
        16,
        D3D12_RESOURCE_FLAG_NONE,
    );
    let mut res_r32u: *mut c_void = std::ptr::null_mut();
    let mut res_rgb9e5: *mut c_void = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &heap_props,
                0,
                &rd_r32u,
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut res_r32u,
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &heap_props,
                0,
                &rd_rgb9e5,
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut res_rgb9e5,
            ),
            S_OK
        );
    }

    let srv_rgb9e5 = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 0,
        num_elements_or_mips: 1,
        structure_byte_stride: 0,
    };
    let srv_r32u = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_R32_UINT,
        ..srv_rgb9e5
    };
    unsafe {
        (dvt.create_shader_resource_view)(dp, res_r32u, &srv_rgb9e5, cpu_at(cpu, 0));
        (dvt.create_shader_resource_view)(dp, res_rgb9e5, &srv_r32u, cpu_at(cpu, 1));
    }

    assert!(
        matches!(
            read_slot(hp, 0),
            CpuDescriptorSlot::Shader(Descriptor::Texture(_))
        ),
        "R9G9B9E5 SRV over R32_UINT UAV texture failed on VkHost"
    );
    assert!(
        matches!(
            read_slot(hp, 1),
            CpuDescriptorSlot::Shader(Descriptor::Texture(_))
        ),
        "R32_UINT SRV over R9G9B9E5 texture failed on VkHost"
    );

    unsafe {
        assert_eq!(com_release(res_rgb9e5), 0);
        assert_eq!(com_release(res_r32u), 0);
        assert_eq!(com_release(hp), 0);
        assert_eq!(com_release(dp), 0);
    }
    assert_eq!(validation_errors(), baseline_errors);
}
