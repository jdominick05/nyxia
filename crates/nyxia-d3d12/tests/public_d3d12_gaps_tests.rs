//! Clean-room synthetic tests for public D3D12 residency, `D3D12_RESOURCE_DESC1` creation,
//! `ClearUnorderedAccessViewUint/Float`, and `ResolveSubresource` (#192).

use nyxia_d3d12::nyxia_guest_fn_ptr;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferTextureCopy, ClearColor, CommandListKind,
    DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs, Extent3, IndexBufferView, Offset3,
    RenderPassDesc, RootConstants, RootDescriptor, ScissorRect, SubmitDesc, TextureCopy,
    TextureResolve, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MappedRange, MemoryHeapDesc, MemoryRequirements, ResourceState,
    SubresourceRange, TextureAspect, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
    GraphicsPipelineId, HeapId, HostGpu, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};

use nyxia_d3d12::com::{
    E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, GUID, HRESULT, IID_ID3D12GRAPHICS_COMMAND_LIST,
    IID_ID3D12HEAP, IID_ID3D12RESOURCE, S_FALSE, S_OK,
};
use nyxia_d3d12::device::{ID3D12Device, create_device};
use nyxia_d3d12::heap::ID3D12Heap;
use nyxia_d3d12::resource::ID3D12Resource;
use nyxia_d3d12::types::{
    D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_RENDER_TARGET,
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_HEAP_DESC,
    D3D12_HEAP_FLAG_DENY_BUFFERS, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_MIP_REGION, D3D12_RECT, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D12_RESOURCE_STATE_RESOLVE_DEST, D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_UNORDERED_ACCESS_VIEW_DESC, DXGI_FORMAT_BC1_UNORM,
    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
    DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_SINT, DXGI_FORMAT_R32_UINT,
    DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32G32B32A32_UINT, DXGI_FORMAT_UNKNOWN,
    DXGI_SAMPLE_DESC, XBOX_CONSOLE_RESOURCE_FLAGS_MASK, d3d12_state_to_gantry,
};

const D3D12_UAV_DIMENSION_BUFFER: u32 = 1;
const D3D12_UAV_DIMENSION_TEXTURE2D: u32 = 4;
const D3D12_UAV_DIMENSION_TEXTURE2DARRAY: u32 = 5;

macro_rules! slot_fn {
    ($vtbl:expr, $slot:expr, $ty:ty) => {
        // SAFETY: Caller selects a known public vtable slot and its exact Win64 signature.
        unsafe { std::mem::transmute::<usize, $ty>(*$vtbl.add($slot)) }
    };
}

struct RecordingHost {
    inner: MockHost,
    features: Features,
    next_heap: AtomicU32,
    next_placed_buf: AtomicU32,
    next_placed_tex: AtomicU32,
    placed_buf_addrs: Mutex<HashMap<BufferId, GpuAddress>>,
    created_heaps: Mutex<Vec<MemoryHeapDesc>>,
    created_placed_buffers: Mutex<Vec<(HeapId, u64, BufferDesc)>>,
    created_placed_textures: Mutex<Vec<(HeapId, u64, TextureDesc)>>,
    created_buffers: Mutex<Vec<(BufferId, BufferDesc)>>,
    destroyed_buffers: Mutex<Vec<BufferId>>,
    barriers: Mutex<Vec<Barrier>>,
    buffer_copies: Mutex<Vec<BufferCopy>>,
    buffer_to_texture_copies: Mutex<Vec<BufferTextureCopy>>,
    texture_copies: Mutex<Vec<TextureCopy>>,
    rt_clears: Mutex<Vec<(TextureViewId, [f32; 4])>>,
    resolves: Mutex<Vec<TextureResolve>>,
    resolve_cmd_kinds: Mutex<Vec<CommandListKind>>,
    buffer_fills: Mutex<Vec<BufferFill>>,
    color_texture_clears: Mutex<Vec<(TextureId, SubresourceRange, ClearColor)>>,
    command_list_kinds: Mutex<HashMap<CommandListId, CommandListKind>>,
    cmd_order: Mutex<Vec<&'static str>>,
    wait_idle_calls: AtomicU32,
    fail_wait_idle: Mutex<Option<GpuError>>,
    lifecycle_events: Mutex<Vec<String>>,
}

impl RecordingHost {
    fn new(placed_resources: bool) -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.placed_resources = placed_resources;
        Self {
            inner,
            features,
            next_heap: AtomicU32::new(100),
            next_placed_buf: AtomicU32::new(50_000),
            next_placed_tex: AtomicU32::new(60_000),
            placed_buf_addrs: Mutex::new(HashMap::new()),
            created_heaps: Mutex::new(Vec::new()),
            created_placed_buffers: Mutex::new(Vec::new()),
            created_placed_textures: Mutex::new(Vec::new()),
            created_buffers: Mutex::new(Vec::new()),
            destroyed_buffers: Mutex::new(Vec::new()),
            barriers: Mutex::new(Vec::new()),
            buffer_copies: Mutex::new(Vec::new()),
            buffer_to_texture_copies: Mutex::new(Vec::new()),
            texture_copies: Mutex::new(Vec::new()),
            rt_clears: Mutex::new(Vec::new()),
            resolves: Mutex::new(Vec::new()),
            resolve_cmd_kinds: Mutex::new(Vec::new()),
            buffer_fills: Mutex::new(Vec::new()),
            color_texture_clears: Mutex::new(Vec::new()),
            command_list_kinds: Mutex::new(HashMap::new()),
            cmd_order: Mutex::new(Vec::new()),
            wait_idle_calls: AtomicU32::new(0),
            fail_wait_idle: Mutex::new(None),
            lifecycle_events: Mutex::new(Vec::new()),
        }
    }

    fn with_transfer_clears_and_resolve(mut self, enabled: bool) -> Self {
        self.features.transfer_clears_and_resolve = enabled;
        self
    }

    fn clear_logs(&self) {
        self.barriers.lock().unwrap().clear();
        self.buffer_copies.lock().unwrap().clear();
        self.buffer_to_texture_copies.lock().unwrap().clear();
        self.texture_copies.lock().unwrap().clear();
        self.rt_clears.lock().unwrap().clear();
        self.resolves.lock().unwrap().clear();
        self.resolve_cmd_kinds.lock().unwrap().clear();
        self.buffer_fills.lock().unwrap().clear();
        self.color_texture_clears.lock().unwrap().clear();
        self.cmd_order.lock().unwrap().clear();
        self.lifecycle_events.lock().unwrap().clear();
    }

    fn read_staging_bytes(&self, id: BufferId, size: u64) -> Vec<u8> {
        let mut mapped = self.inner.map_buffer(id, 0, size).expect("map staging");
        let mut out = vec![0u8; size as usize];
        mapped.read(0, &mut out).expect("read staging");
        self.inner.unmap_buffer(mapped);
        out
    }
}

impl HostGpu for RecordingHost {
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
        let id = self.inner.create_buffer(desc)?;
        self.created_buffers.lock().unwrap().push((id, *desc));
        Ok(id)
    }
    fn destroy_buffer(&self, buffer: BufferId) {
        self.lifecycle_events
            .lock()
            .unwrap()
            .push(format!("destroy:{:?}", buffer));
        self.destroyed_buffers.lock().unwrap().push(buffer);
        if self
            .placed_buf_addrs
            .lock()
            .unwrap()
            .remove(&buffer)
            .is_none()
        {
            self.inner.destroy_buffer(buffer);
        }
    }
    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(buffer)
    }
    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        if let Some(&addr) = self.placed_buf_addrs.lock().unwrap().get(&buffer) {
            return Ok(addr);
        }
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
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, signature: RootSignatureId) {
        self.inner.destroy_root_signature(signature);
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
        let id = self.inner.create_command_list(kind)?;
        self.command_list_kinds.lock().unwrap().insert(id, kind);
        Ok(id)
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
        self.cmd_order.lock().unwrap().push("barriers");
        self.barriers.lock().unwrap().extend_from_slice(barriers);
        self.inner.barriers(list, barriers)
    }
    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.buffer_copies.lock().unwrap().push(*copy);
        self.inner.copy_buffer(list, copy)
    }
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.texture_copies.lock().unwrap().push(*copy);
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.buffer_to_texture_copies.lock().unwrap().push(*copy);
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
        self.rt_clears.lock().unwrap().push((view, color));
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
        self.wait_idle_calls.fetch_add(1, Ordering::Relaxed);
        self.lifecycle_events
            .lock()
            .unwrap()
            .push("wait_idle".to_string());
        if let Some(err) = *self.fail_wait_idle.lock().unwrap() {
            return Err(err);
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
        if !self.features.placed_resources {
            return Err(GpuError::Unsupported("placed_resources disabled"));
        }
        self.created_heaps.lock().unwrap().push(*desc);
        Ok(HeapId::new(
            self.next_heap.fetch_add(1, Ordering::Relaxed),
            1,
        ))
    }
    fn destroy_heap(&self, _heap: HeapId) {}
    fn buffer_memory_requirements(&self, desc: &BufferDesc) -> GpuResult<MemoryRequirements> {
        if !self.features.placed_resources {
            return Err(GpuError::Unsupported("placed_resources disabled"));
        }
        Ok(MemoryRequirements {
            size: desc.size.max(256),
            alignment: 65536,
        })
    }
    fn texture_memory_requirements(&self, desc: &TextureDesc) -> GpuResult<MemoryRequirements> {
        if !self.features.placed_resources {
            return Err(GpuError::Unsupported("placed_resources disabled"));
        }
        let bpp = u64::from(desc.format.bytes_per_pixel().unwrap_or(4));
        Ok(MemoryRequirements {
            size: (u64::from(desc.width) * u64::from(desc.height) * bpp).max(65536),
            alignment: 65536,
        })
    }
    fn create_placed_buffer(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &BufferDesc,
    ) -> GpuResult<BufferId> {
        if !self.features.placed_resources {
            return Err(GpuError::Unsupported("placed_resources disabled"));
        }
        self.created_placed_buffers
            .lock()
            .unwrap()
            .push((heap, offset, *desc));
        let idx = self.next_placed_buf.fetch_add(1, Ordering::Relaxed);
        let id = BufferId::new(idx, 1);
        let addr = 0x7000_0000u64 + u64::from(idx) * 0x10000;
        self.placed_buf_addrs.lock().unwrap().insert(id, addr);
        Ok(id)
    }
    fn create_placed_texture(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &TextureDesc,
    ) -> GpuResult<TextureId> {
        if !self.features.placed_resources {
            return Err(GpuError::Unsupported("placed_resources disabled"));
        }
        self.created_placed_textures
            .lock()
            .unwrap()
            .push((heap, offset, *desc));
        let idx = self.next_placed_tex.fetch_add(1, Ordering::Relaxed);
        Ok(TextureId::new(idx, 1))
    }
    fn resolve_texture(&self, list: CommandListId, resolve: &TextureResolve) -> GpuResult<()> {
        if !self.features.transfer_clears_and_resolve {
            return Err(GpuError::Unsupported("transfer clears and resolve"));
        }
        let kind = *self
            .command_list_kinds
            .lock()
            .unwrap()
            .get(&list)
            .expect("resolve_texture command list kind");
        self.cmd_order.lock().unwrap().push("resolve_texture");
        self.resolve_cmd_kinds.lock().unwrap().push(kind);
        self.resolves.lock().unwrap().push(*resolve);
        Ok(())
    }
    fn fill_buffer(&self, _list: CommandListId, fill: &BufferFill) -> GpuResult<()> {
        if !self.features.transfer_clears_and_resolve {
            return Err(GpuError::Unsupported("transfer clears and resolve"));
        }
        self.buffer_fills.lock().unwrap().push(*fill);
        Ok(())
    }
    fn clear_color_texture(
        &self,
        _list: CommandListId,
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    ) -> GpuResult<()> {
        if !self.features.transfer_clears_and_resolve {
            return Err(GpuError::Unsupported("transfer clears and resolve"));
        }
        self.color_texture_clears
            .lock()
            .unwrap()
            .push((texture, subresource, color));
        Ok(())
    }
}

fn buffer_desc1(width: u64, flags: u32) -> D3D12_RESOURCE_DESC1 {
    D3D12_RESOURCE_DESC1 {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_UNKNOWN,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags,
        sampler_feedback_mip_region: D3D12_MIP_REGION::default(),
    }
}

fn tex2d_desc1(
    width: u64,
    height: u32,
    depth_or_array: u16,
    mips: u16,
    format: u32,
    samples: u32,
    flags: u32,
) -> D3D12_RESOURCE_DESC1 {
    D3D12_RESOURCE_DESC1 {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width,
        height,
        depth_or_array_size: depth_or_array,
        mip_levels: mips,
        format,
        sample_desc: DXGI_SAMPLE_DESC {
            count: samples,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags,
        sampler_feedback_mip_region: D3D12_MIP_REGION::default(),
    }
}

fn bogus_guid() -> GUID {
    GUID::new(0x1122_3344, 0x5566, 0x7788, [9, 10, 11, 12, 13, 14, 15, 16])
}

fn release_com(ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }
    type ReleaseFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32);
    let vtbl = unsafe { *(ptr as *const *const usize) };
    let release = slot_fn!(vtbl, 2usize, ReleaseFn);
    unsafe {
        release(ptr);
    }
}

fn create_committed_res(dev: &ID3D12Device, desc: &D3D12_RESOURCE_DESC, state: u32) -> *mut c_void {
    let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_committed_resource)(
            dev as *const _ as *mut c_void,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            desc,
            state,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!out.is_null());
    out
}

fn create_desc_heap(dev: &ID3D12Device, ty: u32, count: u32, flags: u32) -> *mut c_void {
    let hd = D3D12_DESCRIPTOR_HEAP_DESC {
        ty,
        num_descriptors: count,
        flags,
        node_mask: 0,
    };
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_descriptor_heap)(
            dev as *const _ as *mut c_void,
            &hd,
            std::ptr::null(),
            &mut out,
        )
    };
    assert_eq!(hr, S_OK);
    out
}

fn heap_cpu_start(heap_ptr: *mut c_void) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    type Fn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> D3D12_CPU_DESCRIPTOR_HANDLE);
    let vtbl = unsafe { *(heap_ptr as *const *const usize) };
    let f = slot_fn!(vtbl, 9usize, Fn);
    unsafe { f(heap_ptr) }
}

fn heap_gpu_start(heap_ptr: *mut c_void) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    type Fn =
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> D3D12_GPU_DESCRIPTOR_HANDLE);
    let vtbl = unsafe { *(heap_ptr as *const *const usize) };
    let f = slot_fn!(vtbl, 10usize, Fn);
    unsafe { f(heap_ptr) }
}

fn create_cmd_list(dev: &ID3D12Device, list_type: u32) -> *mut c_void {
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_command_list)(
            dev as *const _ as *mut c_void,
            0,
            list_type,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &IID_ID3D12GRAPHICS_COMMAND_LIST,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK);
    out
}

fn resource_desc_of(res_ptr: *mut c_void) -> D3D12_RESOURCE_DESC {
    let res = unsafe { &*(res_ptr as *const ID3D12Resource) };
    let mut desc = D3D12_RESOURCE_DESC::buffer(0, 0);
    let ret = unsafe { ((*res.vtbl).get_desc)(res_ptr, std::ptr::from_mut(&mut desc).cast()) };
    assert_eq!(ret, std::ptr::from_mut(&mut desc));
    desc
}

fn resource_heap_props_of(res_ptr: *mut c_void) -> (D3D12_HEAP_PROPERTIES, u32) {
    let res = unsafe { &*(res_ptr as *const ID3D12Resource) };
    let mut hp = D3D12_HEAP_PROPERTIES::default();
    let mut flags = 0u32;
    let hr = unsafe { ((*res.vtbl).get_heap_properties)(res_ptr, &mut hp, &mut flags) };
    assert_eq!(hr, S_OK);
    (hp, flags)
}

#[test]
fn make_resident_and_evict_validate_batches_without_dereferencing() {
    let host: Arc<dyn HostGpu> = Arc::new(RecordingHost::new(true));
    let dev = create_device(host);
    let dp = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };
    let vtbl = unsafe { *(dp as *const *const usize) };

    type ResidencyFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, u32, *const *mut c_void) -> HRESULT
    );
    let raw_make = slot_fn!(vtbl, 34usize, ResidencyFn);
    let raw_evict = slot_fn!(vtbl, 35usize, ResidencyFn);

    let sentinels: [*mut c_void; 2] = [0x1000usize as *mut c_void, 0x2000usize as *mut c_void];
    let with_null: [*mut c_void; 2] = [0x1000usize as *mut c_void, std::ptr::null_mut()];
    let misaligned = 0x1001usize as *const *mut c_void;

    for (typed, raw) in [(dvt.make_resident, raw_make), (dvt.evict, raw_evict)] {
        for f in [typed, raw] {
            unsafe {
                // Unregistered/null this.
                assert_eq!(f(std::ptr::null_mut(), 0, std::ptr::null()), E_INVALIDARG);
                assert_eq!(
                    f(0xDEAD_BEEFusize as *mut c_void, 1, sentinels.as_ptr()),
                    E_INVALIDARG
                );
                // Zero count ignores pp_objects (null or sentinel).
                assert_eq!(f(dp, 0, std::ptr::null()), S_OK);
                assert_eq!(f(dp, 0, 0xDEAD_BEEFusize as *const *mut c_void), S_OK);
                // Null / misaligned / over-cap counts (never read pp_objects on oversized counts).
                assert_eq!(f(dp, 1, std::ptr::null()), E_INVALIDARG);
                assert_eq!(f(dp, 1, misaligned), E_INVALIDARG);
                assert_eq!(
                    f(dp, 65_537, 0x1000usize as *const *mut c_void),
                    E_INVALIDARG
                );
                assert_eq!(
                    f(dp, u32::MAX, 0x1000usize as *const *mut c_void),
                    E_INVALIDARG
                );
                // Array containing a null entry fails.
                assert_eq!(f(dp, 2, with_null.as_ptr()), E_INVALIDARG);
                // Non-null entries are never dereferenced.
                assert_eq!(f(dp, 2, sentinels.as_ptr()), S_OK);
            }
        }
    }
}

#[test]
fn create_heap1_validates_protected_session_probe_and_delegates() {
    // Enabled host.
    let host = Arc::new(RecordingHost::new(true));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dp = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };
    let hd = D3D12_HEAP_DESC {
        size_in_bytes: 64 * 1024,
        properties: D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        alignment: 0,
        flags: D3D12_HEAP_FLAG_NONE,
    };

    let mut out: *mut c_void = 0x1234usize as *mut c_void;
    assert_eq!(
        unsafe {
            (dvt.create_heap1)(
                std::ptr::null_mut(),
                &hd,
                std::ptr::null_mut(),
                &IID_ID3D12HEAP,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());

    // Misaligned out pointer returns E_INVALIDARG without writing.
    let mut backing = [0u8; 32];
    let mis = unsafe { backing.as_mut_ptr().add(1) as *mut *mut c_void };
    assert_eq!(
        unsafe { (dvt.create_heap1)(dp, &hd, std::ptr::null_mut(), &IID_ID3D12HEAP, mis) },
        E_INVALIDARG
    );

    // Null desc -> E_INVALIDARG.
    out = 0x1234usize as *mut c_void;
    assert_eq!(
        unsafe {
            (dvt.create_heap1)(
                dp,
                std::ptr::null(),
                std::ptr::null_mut(),
                &IID_ID3D12HEAP,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert!(out.is_null());

    // Non-null protected session -> E_NOTIMPL and zeros out pointer.
    out = 0x1234usize as *mut c_void;
    assert_eq!(
        unsafe { (dvt.create_heap1)(dp, &hd, 0x8usize as *mut c_void, &IID_ID3D12HEAP, &mut out,) },
        E_NOTIMPL
    );
    assert!(out.is_null());

    // Capability probe returns S_FALSE when placed_resources is true.
    assert_eq!(
        unsafe {
            (dvt.create_heap1)(
                dp,
                &hd,
                std::ptr::null_mut(),
                &IID_ID3D12HEAP,
                std::ptr::null_mut(),
            )
        },
        S_FALSE
    );
    assert!(host.created_heaps.lock().unwrap().is_empty());

    // Invalid heap type on probe -> E_INVALIDARG.
    let bad_hd = D3D12_HEAP_DESC {
        size_in_bytes: 64 * 1024,
        properties: D3D12_HEAP_PROPERTIES::new(99),
        alignment: 0,
        flags: D3D12_HEAP_FLAG_NONE,
    };
    assert_eq!(
        unsafe {
            (dvt.create_heap1)(
                dp,
                &bad_hd,
                std::ptr::null_mut(),
                &IID_ID3D12HEAP,
                std::ptr::null_mut(),
            )
        },
        E_INVALIDARG
    );

    // Valid creation delegates to CreateHeap.
    let hr =
        unsafe { (dvt.create_heap1)(dp, &hd, std::ptr::null_mut(), &IID_ID3D12HEAP, &mut out) };
    assert_eq!(hr, S_OK);
    assert!(!out.is_null());
    assert_eq!(host.created_heaps.lock().unwrap().len(), 1);
    let heap = unsafe { &*(out as *const ID3D12Heap) };
    assert_eq!(heap.state.desc.size_in_bytes, 64 * 1024);
    release_com(out);

    // Disabled host checks placed_resources before validating heap properties.
    let host_off = Arc::new(RecordingHost::new(false));
    let dev_off = create_device(host_off);
    assert_eq!(
        unsafe {
            ((*dev_off.vtbl).create_heap1)(
                dev_off.as_void_ptr(),
                &bad_hd,
                std::ptr::null_mut(),
                &IID_ID3D12HEAP,
                std::ptr::null_mut(),
            )
        },
        E_NOTIMPL
    );
}

#[test]
fn create_committed_resource2_and_3_validate_and_create() {
    let host = Arc::new(RecordingHost::new(true));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dp = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };
    let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);

    let buf_d1 = buffer_desc1(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let tex_d1 = tex2d_desc1(
        16,
        16,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );

    // Non-null protected session -> E_NOTIMPL.
    let mut out: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource2)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &buf_d1,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                0x8usize as *mut c_void,
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        },
        E_NOTIMPL
    );

    // Non-zero sampler feedback mip region -> E_NOTIMPL.
    let mut fb_d1 = tex_d1;
    fb_d1.sampler_feedback_mip_region = D3D12_MIP_REGION {
        width: 4,
        height: 4,
        depth: 1,
    };
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource2)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &fb_d1,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                std::ptr::null_mut(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        },
        E_NOTIMPL
    );
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource3)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &fb_d1,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        },
        E_NOTIMPL
    );

    // Console-only flags rejected on public slots 69 and 76.
    let console_bit =
        XBOX_CONSOLE_RESOURCE_FLAGS_MASK & XBOX_CONSOLE_RESOURCE_FLAGS_MASK.wrapping_neg();
    let console_d1 = tex2d_desc1(16, 16, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 1, console_bit);
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource2)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &console_d1,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                std::ptr::null_mut(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource3)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &console_d1,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        },
        E_INVALIDARG
    );

    // Castable formats validation on slot 76.
    let fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource3)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &tex_d1,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                std::ptr::null_mut(),
                1,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource3)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &tex_d1,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                std::ptr::null_mut(),
                1,
                &fmt,
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        },
        E_NOTIMPL
    );

    // Barrier layout matrix on slot 76.
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource3)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &buf_d1,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource3)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &tex_d1,
                11,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        },
        E_NOTIMPL
    );
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource3)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &tex_d1,
                31,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        },
        E_INVALIDARG
    );

    // Buffer with non-null optimized clear value -> E_INVALIDARG.
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource2)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &buf_d1,
                D3D12_RESOURCE_STATE_COMMON,
                0x8usize as *const c_void,
                std::ptr::null_mut(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        },
        E_INVALIDARG
    );

    // Capability probe returns S_FALSE without creating a host buffer.
    let before = host.created_buffers.lock().unwrap().len();
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource3)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &buf_d1,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                std::ptr::null_mut(),
            )
        },
        S_FALSE
    );
    assert_eq!(host.created_buffers.lock().unwrap().len(), before);

    // Valid buffer (slot 69) and texture (slot 76) creation preserve desc and heap_flags.
    let mut buf_out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        (dvt.create_committed_resource2)(
            dp,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &buf_d1,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            std::ptr::null(),
            std::ptr::null_mut(),
            &IID_ID3D12RESOURCE,
            &mut buf_out,
        )
    };
    assert_eq!(hr, S_OK);
    assert_eq!(resource_desc_of(buf_out).width, 256);
    assert_eq!(resource_heap_props_of(buf_out).1, D3D12_HEAP_FLAG_NONE);
    release_com(buf_out);

    for layout in [
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        D3D12_BARRIER_LAYOUT_COMMON,
        D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
    ] {
        let mut tex_out: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            (dvt.create_committed_resource3)(
                dp,
                &hp,
                D3D12_HEAP_FLAG_DENY_BUFFERS,
                &tex_d1,
                layout,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut tex_out,
            )
        };
        assert_eq!(hr, S_OK);
        assert_eq!(resource_desc_of(tex_out), tex_d1.prefix());
        assert_eq!(
            resource_heap_props_of(tex_out).1,
            D3D12_HEAP_FLAG_DENY_BUFFERS
        );
        release_com(tex_out);
    }
}

#[test]
fn create_placed_resource1_and_2_validate_and_track_buffer_addrs_on_s_ok_only() {
    let host = Arc::new(RecordingHost::new(true));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dp = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };

    let hd = D3D12_HEAP_DESC {
        size_in_bytes: 1024 * 1024,
        properties: D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        alignment: 0,
        flags: D3D12_HEAP_FLAG_NONE,
    };
    let mut heap_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { (dvt.create_heap)(dp, &hd, &IID_ID3D12HEAP, &mut heap_ptr) },
        S_OK
    );

    let buf_d1 = buffer_desc1(512, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let tex_d1 = tex2d_desc1(
        32,
        32,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    );

    // Null/misaligned p_heap -> E_INVALIDARG.
    let mut out: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_placed_resource1)(
                dp,
                std::ptr::null_mut(),
                0,
                &buf_d1,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    let mis_heap = ((heap_ptr as usize) | 1) as *mut c_void;
    assert_eq!(
        unsafe {
            (dvt.create_placed_resource2)(
                dp,
                mis_heap,
                0,
                &tex_d1,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        },
        E_INVALIDARG
    );

    // Non-zero sampler feedback region -> E_NOTIMPL.
    let mut fb_d1 = tex_d1;
    fb_d1.sampler_feedback_mip_region = D3D12_MIP_REGION {
        width: 1,
        height: 0,
        depth: 0,
    };
    assert_eq!(
        unsafe {
            (dvt.create_placed_resource1)(
                dp,
                heap_ptr,
                0,
                &fb_d1,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        },
        E_NOTIMPL
    );

    // Castable formats validation on slot 77.
    let fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
    assert_eq!(
        unsafe {
            (dvt.create_placed_resource2)(
                dp,
                heap_ptr,
                0,
                &tex_d1,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                1,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe {
            (dvt.create_placed_resource2)(
                dp,
                heap_ptr,
                0,
                &tex_d1,
                D3D12_BARRIER_LAYOUT_COMMON,
                std::ptr::null(),
                1,
                &fmt,
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        },
        E_NOTIMPL
    );

    // Capability probe validates heap_offset alignment and bounds before returning S_FALSE.
    assert_eq!(
        unsafe {
            (dvt.create_placed_resource1)(
                dp,
                heap_ptr,
                1,
                &buf_d1,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                std::ptr::null_mut(),
            )
        },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe {
            (dvt.create_placed_resource1)(
                dp,
                heap_ptr,
                1024 * 1024,
                &buf_d1,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                std::ptr::null_mut(),
            )
        },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe {
            (dvt.create_placed_resource1)(
                dp,
                heap_ptr,
                u64::MAX,
                &buf_d1,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                std::ptr::null_mut(),
            )
        },
        E_INVALIDARG
    );
    assert_eq!(
        unsafe {
            (dvt.create_placed_resource1)(
                dp,
                heap_ptr,
                65536,
                &buf_d1,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                std::ptr::null_mut(),
            )
        },
        S_FALSE
    );
    assert!(host.created_placed_buffers.lock().unwrap().is_empty());

    // Failed QI returns E_NOINTERFACE and must NOT insert into buffer_addrs.
    let bad = bogus_guid();
    assert_eq!(
        unsafe {
            (dvt.create_placed_resource1)(
                dp,
                heap_ptr,
                0,
                &buf_d1,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &bad,
                &mut out,
            )
        },
        E_NOINTERFACE
    );
    let last_idx = host.next_placed_buf.load(Ordering::Relaxed) - 1;
    let last_buf_id = BufferId::new(last_idx, 1);
    let last_addr = 0x7000_0000u64 + u64::from(last_idx) * 0x10000;
    // Failed QI destroyed the placed buffer and must NOT have inserted its VA into buffer_addrs.
    assert!(
        host.destroyed_buffers
            .lock()
            .unwrap()
            .contains(&last_buf_id)
    );
    assert!(dev.state.buffer_addrs.resolve(last_addr).is_none());

    // Valid placed buffer (slot 70) inserts VA on S_OK.
    assert_eq!(
        unsafe {
            (dvt.create_placed_resource1)(
                dp,
                heap_ptr,
                65536,
                &buf_d1,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        },
        S_OK
    );
    assert_eq!(resource_desc_of(out).width, 512);
    let ok_buf_id = BufferId::new(host.next_placed_buf.load(Ordering::Relaxed) - 1, 1);
    let ok_addr = *host
        .placed_buf_addrs
        .lock()
        .unwrap()
        .get(&ok_buf_id)
        .unwrap();
    assert!(dev.state.buffer_addrs.resolve(ok_addr).is_some());
    release_com(out);

    // Valid placed texture (slot 77).
    assert_eq!(
        unsafe {
            (dvt.create_placed_resource2)(
                dp,
                heap_ptr,
                131072,
                &tex_d1,
                D3D12_BARRIER_LAYOUT_RENDER_TARGET,
                std::ptr::null(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut out,
            )
        },
        S_OK
    );
    assert_eq!(resource_desc_of(out), tex_d1.prefix());
    assert_eq!(host.created_placed_textures.lock().unwrap().len(), 1);
    release_com(out);

    // Host without placed_resources checks the feature gate before desc/layout validation.
    let host_off = Arc::new(RecordingHost::new(false));
    let dev_off = create_device(Arc::clone(&host_off) as Arc<dyn HostGpu>);
    let mut bad_desc1 = buf_d1;
    bad_desc1.sampler_feedback_mip_region = D3D12_MIP_REGION {
        width: 4,
        height: 4,
        depth: 1,
    };
    assert_eq!(
        unsafe {
            ((*dev_off.vtbl).create_placed_resource2)(
                dev_off.as_void_ptr(),
                heap_ptr,
                0,
                &bad_desc1,
                31,
                std::ptr::null(),
                0,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                std::ptr::null_mut(),
            )
        },
        E_NOTIMPL
    );
    release_com(heap_ptr);
}

#[test]
fn clear_uav_buffer_writes_exact_pattern_chunks_and_defers_staging_destroy() {
    let host = Arc::new(RecordingHost::new(true));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dp = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };

    let desc_heap = create_desc_heap(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let cpu = heap_cpu_start(desc_heap);
    let gpu = heap_gpu_start(desc_heap);

    // Small buffer UAV clear with rect subrange.
    let buf_desc = buffer_desc1(64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS).prefix();
    let buf = create_committed_res(&dev, &buf_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32_UINT,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 0,
        num_elements_or_plane: 16,
        structure_byte_stride: 0,
    };
    unsafe { (dvt.create_unordered_access_view)(dp, buf, std::ptr::null_mut(), &uav_desc, cpu) };

    let cl = create_cmd_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let cvt = unsafe { &*(*(cl as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl };

    // Copy list must be a no-op.
    let copy_cl = create_cmd_list(&dev, D3D12_COMMAND_LIST_TYPE_COPY);
    let copy_cvt =
        unsafe { &*(*(copy_cl as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl };
    let val_u32 = [0xDEAD_BEEFu32, 1, 2, 3];
    host.clear_logs();
    let created_before = host.created_buffers.lock().unwrap().len();
    unsafe {
        (copy_cvt.clear_unordered_access_view_uint)(
            copy_cl,
            gpu,
            cpu,
            buf,
            &val_u32,
            0,
            std::ptr::null(),
        );
    }
    assert_eq!(host.created_buffers.lock().unwrap().len(), created_before);
    assert!(host.buffer_copies.lock().unwrap().is_empty());
    release_com(copy_cl);

    // Invalid handles, misaligned resource, null values, misaligned rects -> whole-call no-op.
    unsafe {
        (cvt.clear_unordered_access_view_uint)(
            cl,
            D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0 },
            cpu,
            buf,
            &val_u32,
            0,
            std::ptr::null(),
        );
        (cvt.clear_unordered_access_view_uint)(
            cl,
            gpu,
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 },
            buf,
            &val_u32,
            0,
            std::ptr::null(),
        );
        (cvt.clear_unordered_access_view_uint)(
            cl,
            gpu,
            cpu,
            ((buf as usize) | 1) as *mut c_void,
            &val_u32,
            0,
            std::ptr::null(),
        );
        (cvt.clear_unordered_access_view_uint)(
            cl,
            gpu,
            cpu,
            buf,
            std::ptr::null(),
            0,
            std::ptr::null(),
        );
        (cvt.clear_unordered_access_view_uint)(
            cl,
            gpu,
            cpu,
            buf,
            &val_u32,
            1,
            (0x1001usize) as *const D3D12_RECT,
        );
    }
    assert_eq!(host.created_buffers.lock().unwrap().len(), created_before);

    // Rect clear [2, 6) elements => offset 8, len 16.
    let rect = D3D12_RECT {
        left: 2,
        top: 0,
        right: 6,
        bottom: 1,
    };
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_uint)(cl, gpu, cpu, buf, &val_u32, 1, &rect);
    }
    let copies = host.buffer_copies.lock().unwrap().clone();
    assert_eq!(copies.len(), 1);
    assert_eq!(copies[0].dst_offset, 8);
    assert_eq!(copies[0].src.size, 16);
    let staging_id = copies[0].src.buffer;
    let bytes = host.read_staging_bytes(staging_id, 16);
    let expected = 0xDEAD_BEEFu32.to_le_bytes().repeat(4);
    assert_eq!(bytes, expected);

    let barriers = host.barriers.lock().unwrap().clone();
    assert_eq!(barriers.len(), 2);
    assert_eq!(barriers[0].before, ResourceState::UnorderedAccess);
    assert_eq!(barriers[0].after, ResourceState::CopyDest);
    assert_eq!(barriers[1].before, ResourceState::CopyDest);
    assert_eq!(barriers[1].after, ResourceState::UnorderedAccess);

    // Staging buffer must remain alive across Close. Because this command list was never
    // submitted, Reset destroys it immediately with zero wait_idle() calls.
    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);
    assert!(!host.destroyed_buffers.lock().unwrap().contains(&staging_id));
    host.clear_logs();
    let waits_before = host.wait_idle_calls.load(Ordering::Relaxed);
    assert_eq!(
        unsafe { (cvt.reset)(cl, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), waits_before);
    assert!(host.destroyed_buffers.lock().unwrap().contains(&staging_id));

    // Chunked clear (> 256 KiB) reuses a single staging buffer.
    let big_size = 600 * 1024u64;
    let big_desc = buffer_desc1(big_size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS).prefix();
    let big_buf = create_committed_res(&dev, &big_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let big_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        // Raw buffer view (DXGI_FORMAT_UNKNOWN) cleared via ClearUnorderedAccessViewFloat.
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 0,
        num_elements_or_plane: (big_size / 4) as u32,
        structure_byte_stride: 0,
    };
    let cpu2 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + 32 };
    unsafe {
        (dvt.create_unordered_access_view)(dp, big_buf, std::ptr::null_mut(), &big_uav, cpu2)
    };
    let val_f32 = [1.5f32, 0.0, 0.0, 0.0];
    host.clear_logs();
    let bufs_before = host.created_buffers.lock().unwrap().len();
    unsafe {
        (cvt.clear_unordered_access_view_float)(
            cl,
            gpu,
            cpu2,
            big_buf,
            &val_f32,
            0,
            std::ptr::null(),
        );
    }
    assert_eq!(host.created_buffers.lock().unwrap().len(), bufs_before + 1);
    let chunk_copies = host.buffer_copies.lock().unwrap().clone();
    assert_eq!(chunk_copies.len(), 3);
    assert_eq!(chunk_copies[0].src.size, 256 * 1024);
    assert_eq!(chunk_copies[1].src.size, 256 * 1024);
    assert_eq!(chunk_copies[2].src.size, 88 * 1024);
    let chunk_staging = chunk_copies[0].src.buffer;
    assert_eq!(chunk_copies[1].src.buffer, chunk_staging);
    assert_eq!(chunk_copies[2].src.buffer, chunk_staging);

    // Dropping a command list submitted directly outside CommandQueue (no queue retire ticket)
    // falls back to wait_idle before destroying its scratch buffer.
    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);
    unsafe {
        (*(cl as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList))
            .state
            .mark_submitted();
    }
    host.clear_logs();
    let waits_before_drop = host.wait_idle_calls.load(Ordering::Relaxed);
    release_com(cl);
    assert_eq!(
        host.wait_idle_calls.load(Ordering::Relaxed),
        waits_before_drop + 1
    );
    let drop_events = host.lifecycle_events.lock().unwrap().clone();
    let drop_wait_pos = drop_events.iter().position(|e| e == "wait_idle").unwrap();
    let drop_destroy_tag = format!("destroy:{:?}", chunk_staging);
    let drop_destroy_pos = drop_events
        .iter()
        .position(|e| e == &drop_destroy_tag)
        .unwrap();
    assert!(drop_wait_pos < drop_destroy_pos);
    assert!(
        host.destroyed_buffers
            .lock()
            .unwrap()
            .contains(&chunk_staging)
    );

    release_com(big_buf);
    release_com(buf);
    release_com(desc_heap);
}

#[test]
fn clear_uav_texture_paths_cover_rt_fast_path_staging_rects_and_unsupported_formats() {
    let host = Arc::new(RecordingHost::new(true));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dp = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };

    let desc_heap = create_desc_heap(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let cpu0 = heap_cpu_start(desc_heap);
    let cpu1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + 32 };
    let cpu2 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + 64 };
    let cpu3 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + 96 };
    let gpu = heap_gpu_start(desc_heap);

    let rt_tex_desc = tex2d_desc1(
        8,
        8,
        1,
        1,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    )
    .prefix();
    let rt_tex = create_committed_res(&dev, &rt_tex_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let uav_rt = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        first_element_or_mip: 0,
        num_elements_or_plane: 0,
        structure_byte_stride: 0,
    };
    unsafe { (dvt.create_unordered_access_view)(dp, rt_tex, std::ptr::null_mut(), &uav_rt, cpu0) };

    let uint_tex_desc = tex2d_desc1(
        4,
        4,
        1,
        1,
        DXGI_FORMAT_R32G32B32A32_UINT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    )
    .prefix();
    let uint_tex =
        create_committed_res(&dev, &uint_tex_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let uav_uint = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32G32B32A32_UINT,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        first_element_or_mip: 0,
        num_elements_or_plane: 0,
        structure_byte_stride: 0,
    };
    unsafe {
        (dvt.create_unordered_access_view)(dp, uint_tex, std::ptr::null_mut(), &uav_uint, cpu1)
    };

    let f16_tex_desc = tex2d_desc1(
        4,
        4,
        1,
        1,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    )
    .prefix();
    let f16_tex = create_committed_res(&dev, &f16_tex_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let uav_f16 = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        first_element_or_mip: 0,
        num_elements_or_plane: 0,
        structure_byte_stride: 0,
    };
    unsafe {
        (dvt.create_unordered_access_view)(dp, f16_tex, std::ptr::null_mut(), &uav_f16, cpu2)
    };

    let bc1_desc = tex2d_desc1(
        4,
        4,
        1,
        1,
        DXGI_FORMAT_BC1_UNORM,
        1,
        D3D12_RESOURCE_FLAG_NONE,
    )
    .prefix();
    let bc1_tex = create_committed_res(&dev, &bc1_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    unsafe {
        (dvt.create_unordered_access_view)(
            dp,
            bc1_tex,
            std::ptr::null_mut(),
            std::ptr::null(),
            cpu3,
        )
    };

    let cl = create_cmd_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let cvt = unsafe { &*(*(cl as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl };

    // Fast path: full-view float clear on RT-capable texture uses clear_render_target.
    let color = [0.25f32, 0.5, 0.75, 1.0];
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_float)(cl, gpu, cpu0, rt_tex, &color, 0, std::ptr::null());
    }
    assert_eq!(host.rt_clears.lock().unwrap().len(), 1);
    assert_eq!(host.rt_clears.lock().unwrap()[0].1, color);
    assert!(host.buffer_to_texture_copies.lock().unwrap().is_empty());

    // Uint clear (> 2^24) with clipped rect uses exact staging path.
    let rect = D3D12_RECT {
        left: -2,
        top: 1,
        right: 2,
        bottom: 3,
    };
    let big_uint = [0x0102_0304, 0x0506_0708, 0x090A_0B0C, 0x0D0E_0F10];
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_uint)(cl, gpu, cpu1, uint_tex, &big_uint, 1, &rect);
    }
    let tex_copies = host.buffer_to_texture_copies.lock().unwrap().clone();
    assert_eq!(tex_copies.len(), 1);
    assert_eq!(tex_copies[0].texture.offset, Offset3::new(0, 1, 0));
    assert_eq!(tex_copies[0].extent, Extent3::texture_2d(2, 2));
    assert_eq!(tex_copies[0].row_pitch, 256);
    let staging_bytes = host.read_staging_bytes(tex_copies[0].buffer, 512);
    assert_eq!(
        u32::from_le_bytes(staging_bytes[0..4].try_into().unwrap()),
        big_uint[0]
    );
    assert_eq!(
        u32::from_le_bytes(staging_bytes[16..20].try_into().unwrap()),
        big_uint[0]
    );
    assert_eq!(
        u32::from_le_bytes(staging_bytes[256..260].try_into().unwrap()),
        big_uint[0]
    );

    // Float clear on non-RT R16G16B16A16Float texture uses exact f16 staging path.
    let f16_color = [1.0f32, 0.5, -2.0, 0.0];
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_float)(
            cl,
            gpu,
            cpu2,
            f16_tex,
            &f16_color,
            0,
            std::ptr::null(),
        );
    }
    let tex_copies = host.buffer_to_texture_copies.lock().unwrap().clone();
    assert_eq!(tex_copies.len(), 1);
    let f16_bytes = host.read_staging_bytes(tex_copies[0].buffer, 256);
    assert_eq!(u16::from_le_bytes([f16_bytes[0], f16_bytes[1]]), 0x3C00);
    assert_eq!(u16::from_le_bytes([f16_bytes[2], f16_bytes[3]]), 0x3800);
    assert_eq!(u16::from_le_bytes([f16_bytes[4], f16_bytes[5]]), 0xC000);
    assert_eq!(u16::from_le_bytes([f16_bytes[6], f16_bytes[7]]), 0x0000);

    // Empty/out-of-bounds rect and BCn format are safe no-ops.
    let empty_rect = D3D12_RECT {
        left: 10,
        top: 10,
        right: 12,
        bottom: 12,
    };
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_uint)(cl, gpu, cpu1, uint_tex, &big_uint, 1, &empty_rect);
        (cvt.clear_unordered_access_view_float)(
            cl,
            gpu,
            cpu3,
            bc1_tex,
            &color,
            0,
            std::ptr::null(),
        );
    }
    assert!(host.buffer_to_texture_copies.lock().unwrap().is_empty());
    assert!(host.barriers.lock().unwrap().is_empty());
    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);

    // RTV descriptor handle passed to ClearUAV must fail closed.
    let rtv_heap = create_desc_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, 0);
    let rtv_cpu = heap_cpu_start(rtv_heap);
    unsafe {
        (dvt.create_render_target_view)(dp, rt_tex, std::ptr::null(), rtv_cpu);
    }
    let cl2 = create_cmd_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let cvt2 = unsafe { &*(*(cl2 as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl };
    host.clear_logs();
    unsafe {
        (cvt2.clear_unordered_access_view_float)(
            cl2,
            gpu,
            rtv_cpu,
            rt_tex,
            &color,
            0,
            std::ptr::null(),
        );
    }
    assert!(host.rt_clears.lock().unwrap().is_empty());
    assert!(host.buffer_to_texture_copies.lock().unwrap().is_empty());

    release_com(cl2);
    release_com(rtv_heap);
    release_com(cl);
    release_com(bc1_tex);
    release_com(f16_tex);
    release_com(uint_tex);
    release_com(rt_tex);
    release_com(desc_heap);
}

#[test]
fn clear_uav_typed_and_structured_buffers_and_subresource_targeting() {
    let host = Arc::new(RecordingHost::new(true));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dp = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };

    let desc_heap = create_desc_heap(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        6,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let cpu = |idx: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: heap_cpu_start(desc_heap).ptr + idx * 32,
    };
    let gpu = heap_gpu_start(desc_heap);

    // 1. Typed R32G32B32A32_UINT buffer UAV: rect [2, 6) scales by 16 bytes -> offset 32, len 64.
    let typed_desc = buffer_desc1(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS).prefix();
    let typed_buf = create_committed_res(&dev, &typed_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let typed_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32G32B32A32_UINT,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 0,
        num_elements_or_plane: 16,
        structure_byte_stride: 0,
    };
    unsafe {
        (dvt.create_unordered_access_view)(dp, typed_buf, std::ptr::null_mut(), &typed_uav, cpu(0));
    }

    // 2. Structured buffer UAV (stride 16): full-view repeats v[0]; rects fail closed.
    let struct_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 0,
        num_elements_or_plane: 16,
        structure_byte_stride: 16,
    };
    unsafe {
        (dvt.create_unordered_access_view)(
            dp,
            typed_buf,
            std::ptr::null_mut(),
            &struct_uav,
            cpu(1),
        );
    }

    // 3. Mipmapped 2D array texture UAV targeting mip 1 / array slice 1.
    let arr_desc = tex2d_desc1(
        16,
        16,
        2,
        2,
        DXGI_FORMAT_R32G32B32A32_UINT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    )
    .prefix();
    let arr_tex = create_committed_res(&dev, &arr_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let arr_single_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32G32B32A32_UINT,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        // Low 32 = MipSlice (1), High 32 = FirstArraySlice (1).
        first_element_or_mip: 1u64 | (1u64 << 32),
        num_elements_or_plane: 1,
        structure_byte_stride: 0,
    };
    let arr_multi_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32G32B32A32_UINT,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        first_element_or_mip: 0,
        num_elements_or_plane: 2,
        structure_byte_stride: 0,
    };
    unsafe {
        (dvt.create_unordered_access_view)(
            dp,
            arr_tex,
            std::ptr::null_mut(),
            &arr_single_uav,
            cpu(2),
        );
        (dvt.create_unordered_access_view)(
            dp,
            arr_tex,
            std::ptr::null_mut(),
            &arr_multi_uav,
            cpu(3),
        );
    }

    let cl = create_cmd_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let cvt = unsafe { &*(*(cl as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl };
    let val = [0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888];

    // Typed buffer rect [2, 6).
    let rect = D3D12_RECT {
        left: 2,
        top: 0,
        right: 6,
        bottom: 1,
    };
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_uint)(cl, gpu, cpu(0), typed_buf, &val, 1, &rect);
    }
    let copies = host.buffer_copies.lock().unwrap().clone();
    assert_eq!(copies.len(), 1);
    assert_eq!(copies[0].dst_offset, 32);
    assert_eq!(copies[0].src.size, 64);
    let bytes = host.read_staging_bytes(copies[0].src.buffer, 64);
    let mut expected_texel = Vec::with_capacity(16);
    for w in val {
        expected_texel.extend_from_slice(&w.to_le_bytes());
    }
    assert_eq!(bytes, expected_texel.repeat(4));

    // Structured buffer with rect fails closed.
    host.clear_logs();
    let created_before = host.created_buffers.lock().unwrap().len();
    unsafe {
        (cvt.clear_unordered_access_view_uint)(cl, gpu, cpu(1), typed_buf, &val, 1, &rect);
    }
    assert_eq!(host.created_buffers.lock().unwrap().len(), created_before);
    assert!(host.buffer_copies.lock().unwrap().is_empty());

    // Structured buffer full-view repeats v[0].
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_uint)(
            cl,
            gpu,
            cpu(1),
            typed_buf,
            &val,
            0,
            std::ptr::null(),
        );
    }
    let copies = host.buffer_copies.lock().unwrap().clone();
    assert_eq!(copies.len(), 1);
    assert_eq!(copies[0].dst_offset, 0);
    assert_eq!(copies[0].src.size, 256);
    let sbytes = host.read_staging_bytes(copies[0].src.buffer, 16);
    assert_eq!(sbytes, val[0].to_le_bytes().repeat(4));

    // Texture array single-layer view targets exact mip 1 / layer 1 and mip-scaled 8x8 extent.
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_uint)(cl, gpu, cpu(2), arr_tex, &val, 0, std::ptr::null());
    }
    let tcopies = host.buffer_to_texture_copies.lock().unwrap().clone();
    assert_eq!(tcopies.len(), 1);
    assert_eq!(tcopies[0].texture.subresource.base_mip, 1);
    assert_eq!(tcopies[0].texture.subresource.base_layer, 1);
    assert_eq!(tcopies[0].texture.subresource.layer_count, 1);
    assert_eq!(tcopies[0].extent, Extent3::texture_2d(8, 8));
    let barriers = host.barriers.lock().unwrap().clone();
    assert_eq!(barriers.len(), 2);
    for b in barriers {
        match b.target {
            gantry_host_api::command::BarrierTarget::Texture { subresource, .. } => {
                assert_eq!(subresource.base_mip, 1);
                assert_eq!(subresource.base_layer, 1);
                assert_eq!(subresource.layer_count, 1);
            }
            _ => panic!("expected texture barrier"),
        }
    }

    // Multi-layer texture array view clears every layer via one shared staging buffer.
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_uint)(cl, gpu, cpu(3), arr_tex, &val, 0, std::ptr::null());
    }
    let multi_copies = host.buffer_to_texture_copies.lock().unwrap().clone();
    assert_eq!(multi_copies.len(), 2);
    assert_eq!(multi_copies[0].buffer, multi_copies[1].buffer);
    assert_eq!(multi_copies[0].texture.subresource.base_mip, 0);
    assert_eq!(multi_copies[0].texture.subresource.base_layer, 0);
    assert_eq!(multi_copies[0].texture.subresource.layer_count, 1);
    assert_eq!(multi_copies[0].extent, Extent3::texture_2d(16, 16));
    assert_eq!(multi_copies[1].texture.subresource.base_mip, 0);
    assert_eq!(multi_copies[1].texture.subresource.base_layer, 1);
    assert_eq!(multi_copies[1].texture.subresource.layer_count, 1);
    assert_eq!(multi_copies[1].extent, Extent3::texture_2d(16, 16));
    assert_eq!(host.barriers.lock().unwrap().len(), 2);

    // CopyDescriptorsSimple from a CPU-only heap preserves UAV subresource metadata.
    let cpu_heap = create_desc_heap(&dev, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, 0);
    let src_cpu = heap_cpu_start(cpu_heap);
    unsafe {
        (dvt.create_unordered_access_view)(
            dp,
            arr_tex,
            std::ptr::null_mut(),
            &arr_single_uav,
            src_cpu,
        );
        (dvt.copy_descriptors_simple)(
            dp,
            1,
            cpu(4),
            src_cpu,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_uint)(cl, gpu, cpu(4), arr_tex, &val, 0, std::ptr::null());
    }
    let copied_tcopies = host.buffer_to_texture_copies.lock().unwrap().clone();
    assert_eq!(copied_tcopies.len(), 1);
    assert_eq!(copied_tcopies[0].texture.subresource.base_mip, 1);
    assert_eq!(copied_tcopies[0].texture.subresource.base_layer, 1);
    assert_eq!(copied_tcopies[0].extent, Extent3::texture_2d(8, 8));

    release_com(cl);
    release_com(cpu_heap);
    release_com(arr_tex);
    release_com(typed_buf);
    release_com(desc_heap);
}

#[test]
fn resolve_subresource_handles_single_sample_msaa_and_invalid_cases() {
    let host = Arc::new(RecordingHost::new(true));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);

    let tex1_desc = tex2d_desc1(16, 16, 2, 2, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 0).prefix();
    let src1 = create_committed_res(&dev, &tex1_desc, D3D12_RESOURCE_STATE_COMMON);
    let dst1 = create_committed_res(&dev, &tex1_desc, D3D12_RESOURCE_STATE_COMMON);

    let msaa_desc = tex2d_desc1(16, 16, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 4, 0).prefix();
    let src_msaa = create_committed_res(&dev, &msaa_desc, D3D12_RESOURCE_STATE_COMMON);
    let dst_1x_desc = tex2d_desc1(16, 16, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 0).prefix();
    let dst_1x = create_committed_res(&dev, &dst_1x_desc, D3D12_RESOURCE_STATE_COMMON);

    let buf_desc = buffer_desc1(64, 0).prefix();
    let buf = create_committed_res(&dev, &buf_desc, D3D12_RESOURCE_STATE_COMMON);

    let cl = create_cmd_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let cvt = unsafe { &*(*(cl as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl };

    // Invalid cases produce zero copy_texture calls.
    host.clear_logs();
    unsafe {
        // Buffers, self-resolve, out-of-range subresource, unknown format, mismatched mip extent.
        (cvt.resolve_subresource)(cl, buf, 0, buf, 0, DXGI_FORMAT_UNKNOWN);
        (cvt.resolve_subresource)(cl, src1, 1, src1, 1, DXGI_FORMAT_R8G8B8A8_UNORM);
        (cvt.resolve_subresource)(cl, dst1, 9, src1, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
        (cvt.resolve_subresource)(cl, dst1, 0, src1, 0, DXGI_FORMAT_D32_FLOAT);
        (cvt.resolve_subresource)(cl, dst1, 0, src1, 1, DXGI_FORMAT_R8G8B8A8_UNORM);
        // Misaligned pointer.
        (cvt.resolve_subresource)(
            cl,
            ((dst1 as usize) | 1) as *mut c_void,
            0,
            src1,
            0,
            DXGI_FORMAT_UNKNOWN,
        );
    }
    assert!(host.texture_copies.lock().unwrap().is_empty());

    // Valid single-sample (1 -> 1) resolve on mip 1, layer 1 (subresource 3).
    unsafe {
        (cvt.resolve_subresource)(cl, dst1, 3, src1, 3, DXGI_FORMAT_R8G8B8A8_UNORM);
    }
    let copies = host.texture_copies.lock().unwrap().clone();
    assert_eq!(copies.len(), 1);
    assert_eq!(copies[0].src.subresource.aspect, TextureAspect::Color);
    assert_eq!(copies[0].src.subresource.base_mip, 1);
    assert_eq!(copies[0].src.subresource.base_layer, 1);
    assert_eq!(copies[0].dst.subresource.base_mip, 1);
    assert_eq!(copies[0].dst.subresource.base_layer, 1);
    assert_eq!(copies[0].extent, Extent3::new(8, 8, 1));

    // MSAA (4 -> 1) resolve skips copy_texture and does not poison Close().
    host.clear_logs();
    unsafe {
        (cvt.resolve_subresource)(cl, dst_1x, 0, src_msaa, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
    }
    assert!(host.texture_copies.lock().unwrap().is_empty());
    assert!(host.barriers.lock().unwrap().is_empty());
    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);

    // Closed list is a no-op.
    unsafe {
        (cvt.resolve_subresource)(cl, dst1, 0, src1, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
    }
    assert!(host.texture_copies.lock().unwrap().is_empty());

    release_com(cl);
    release_com(buf);
    release_com(dst_1x);
    release_com(src_msaa);
    release_com(dst1);
    release_com(src1);
}

#[test]
fn clear_uav_wait_idle_failure_preserves_scratch_buffers_on_reset_and_drop() {
    let host = Arc::new(RecordingHost::new(true));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dp = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };

    let desc_heap = create_desc_heap(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let cpu = heap_cpu_start(desc_heap);
    let gpu = heap_gpu_start(desc_heap);

    let buf_desc = buffer_desc1(64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS).prefix();
    let buf = create_committed_res(&dev, &buf_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 0,
        num_elements_or_plane: 16,
        structure_byte_stride: 0,
    };
    unsafe { (dvt.create_unordered_access_view)(dp, buf, std::ptr::null_mut(), &uav_desc, cpu) };

    let cl = create_cmd_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let cvt = unsafe { &*(*(cl as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl };
    let val = [0xCAFE_BABEu32, 0, 0, 0];
    unsafe {
        (cvt.clear_unordered_access_view_uint)(cl, gpu, cpu, buf, &val, 0, std::ptr::null());
    }
    let staging_id = host.buffer_copies.lock().unwrap()[0].src.buffer;
    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);
    // Mark submitted directly outside CommandQueue (no queue retire ticket) so Reset/Drop must
    // fall back to wait_idle().
    unsafe {
        (*(cl as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList))
            .state
            .mark_submitted();
    }

    // Inject wait_idle() failure: Reset must return E_FAIL without destroying staging_id.
    *host.fail_wait_idle.lock().unwrap() = Some(GpuError::DeviceLost);
    host.clear_logs();
    let waits_before = host.wait_idle_calls.load(Ordering::Relaxed);
    assert_eq!(
        unsafe { (cvt.reset)(cl, std::ptr::null_mut(), std::ptr::null_mut()) },
        E_FAIL
    );
    assert_eq!(
        host.wait_idle_calls.load(Ordering::Relaxed),
        waits_before + 1
    );
    assert!(!host.destroyed_buffers.lock().unwrap().contains(&staging_id));

    // Dropping the closed list while wait_idle() fails must also skip destroy_buffer(staging_id).
    let waits_before_drop = host.wait_idle_calls.load(Ordering::Relaxed);
    release_com(cl);
    assert_eq!(
        host.wait_idle_calls.load(Ordering::Relaxed),
        waits_before_drop + 1
    );
    assert!(!host.destroyed_buffers.lock().unwrap().contains(&staging_id));

    *host.fail_wait_idle.lock().unwrap() = None;
    release_com(buf);
    release_com(desc_heap);
}

#[test]
fn resolve_subresource_uses_hardware_resolve_when_enabled() {
    // Enabled host exercises RFC 0025 resolve_texture path.
    let host = Arc::new(RecordingHost::new(true).with_transfer_clears_and_resolve(true));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);

    let tex1_desc = tex2d_desc1(16, 16, 2, 2, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 0).prefix();
    let src1 = create_committed_res(&dev, &tex1_desc, D3D12_RESOURCE_STATE_COMMON);
    let dst1 = create_committed_res(&dev, &tex1_desc, D3D12_RESOURCE_STATE_COMMON);

    let msaa_desc = tex2d_desc1(16, 16, 2, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 4, 0).prefix();
    let src_msaa = create_committed_res(&dev, &msaa_desc, D3D12_RESOURCE_STATE_COMMON);
    // Single-sample dst has 32x32 with 2 mips so mip 1 matches src_msaa's 16x16 mip 0.
    let dst_1x_desc = tex2d_desc1(32, 32, 2, 2, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 0).prefix();
    let dst_1x = create_committed_res(&dev, &dst_1x_desc, D3D12_RESOURCE_STATE_COMMON);

    let srgb_1x_desc = tex2d_desc1(16, 16, 2, 1, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, 1, 0).prefix();
    let dst_srgb = create_committed_res(&dev, &srgb_1x_desc, D3D12_RESOURCE_STATE_COMMON);

    let cl = create_cmd_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let cvt = unsafe { &*(*(cl as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl };

    // 4 -> 1 MSAA resolve from mip 0, layer 1 (subresource 1) to mip 1, layer 1 (subresource 3)
    // emits resolve_texture (not copy_texture).
    host.clear_logs();
    unsafe {
        (cvt.resolve_subresource)(cl, dst_1x, 3, src_msaa, 1, DXGI_FORMAT_R8G8B8A8_UNORM);
    }
    let resolves = host.resolves.lock().unwrap().clone();
    assert_eq!(resolves.len(), 1);
    assert!(host.texture_copies.lock().unwrap().is_empty());
    assert!(host.barriers.lock().unwrap().is_empty());
    assert_eq!(
        *host.resolve_cmd_kinds.lock().unwrap(),
        vec![CommandListKind::Direct]
    );
    assert_eq!(resolves[0].src.subresource.aspect, TextureAspect::Color);
    assert_eq!(resolves[0].src.subresource.base_mip, 0);
    assert_eq!(resolves[0].src.subresource.mip_count, 1);
    assert_eq!(resolves[0].src.subresource.base_layer, 1);
    assert_eq!(resolves[0].src.subresource.layer_count, 1);
    assert_eq!(resolves[0].src.offset, Offset3::ZERO);
    assert_eq!(resolves[0].dst.subresource.aspect, TextureAspect::Color);
    assert_eq!(resolves[0].dst.subresource.base_mip, 1);
    assert_eq!(resolves[0].dst.subresource.mip_count, 1);
    assert_eq!(resolves[0].dst.subresource.base_layer, 1);
    assert_eq!(resolves[0].dst.subresource.layer_count, 1);
    assert_eq!(resolves[0].dst.offset, Offset3::ZERO);
    assert_eq!(resolves[0].extent, Extent3::new(16, 16, 1));

    // Format mismatch (UNORM vs UNORM_SRGB) and explicit mismatched format skip cleanly.
    host.clear_logs();
    unsafe {
        (cvt.resolve_subresource)(cl, dst_srgb, 0, src_msaa, 0, DXGI_FORMAT_UNKNOWN);
        (cvt.resolve_subresource)(cl, dst_1x, 1, src_msaa, 0, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
    }
    assert!(host.resolves.lock().unwrap().is_empty());
    assert!(host.texture_copies.lock().unwrap().is_empty());

    // Single-sample (1 -> 1) still lowers to copy_texture.
    host.clear_logs();
    unsafe {
        (cvt.resolve_subresource)(cl, dst1, 3, src1, 3, DXGI_FORMAT_R8G8B8A8_UNORM);
    }
    assert!(host.resolves.lock().unwrap().is_empty());
    assert_eq!(host.texture_copies.lock().unwrap().len(), 1);

    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);
    release_com(cl);

    // DIRECT command list after a Dispatch switches back to a Graphics segment for resolve_texture.
    let cs_pso = nyxia_d3d12::pipeline::new_compute_pipeline(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        ComputePipelineId::new(9001, 1),
    );
    let kinds_before = host.command_list_kinds.lock().unwrap().len();
    let cl_switch = create_cmd_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let cvt_switch =
        unsafe { &*(*(cl_switch as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl };
    host.clear_logs();
    unsafe {
        (cvt_switch.set_pipeline_state)(cl_switch, cs_pso.as_void_ptr());
        (cvt_switch.dispatch)(cl_switch, 1, 1, 1);
        let kinds = host.command_list_kinds.lock().unwrap();
        assert_eq!(kinds.len(), kinds_before + 1);
        assert!(kinds.values().all(|&k| k == CommandListKind::Direct));
        drop(kinds);
        (cvt_switch.resolve_subresource)(cl_switch, dst_1x, 1, src_msaa, 0, DXGI_FORMAT_UNKNOWN);
    }
    assert_eq!(host.resolves.lock().unwrap().len(), 1);
    assert_eq!(
        *host.resolve_cmd_kinds.lock().unwrap(),
        vec![CommandListKind::Direct]
    );
    release_com(cl_switch);

    // Compute command list skips MSAA resolve_texture.
    let compute_cl = create_cmd_list(&dev, D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let compute_cvt =
        unsafe { &*(*(compute_cl as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl };
    host.clear_logs();
    unsafe {
        (compute_cvt.resolve_subresource)(
            compute_cl,
            dst_1x,
            1,
            src_msaa,
            0,
            DXGI_FORMAT_R8G8B8A8_UNORM,
        );
    }
    assert!(host.resolves.lock().unwrap().is_empty());
    assert!(host.texture_copies.lock().unwrap().is_empty());
    assert_eq!(unsafe { (compute_cvt.close)(compute_cl) }, S_OK);
    release_com(compute_cl);

    release_com(dst_srgb);
    release_com(dst_1x);
    release_com(src_msaa);
    release_com(dst1);
    release_com(src1);

    // Disabled host skips MSAA resolve without poisoning Close().
    let host_off = Arc::new(RecordingHost::new(true));
    let dev_off = create_device(Arc::clone(&host_off) as Arc<dyn HostGpu>);
    let src_off = create_committed_res(&dev_off, &msaa_desc, D3D12_RESOURCE_STATE_COMMON);
    let dst_off = create_committed_res(&dev_off, &dst_1x_desc, D3D12_RESOURCE_STATE_COMMON);
    let cl_off = create_cmd_list(&dev_off, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let cvt_off =
        unsafe { &*(*(cl_off as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl };
    host_off.clear_logs();
    unsafe {
        (cvt_off.resolve_subresource)(cl_off, dst_off, 1, src_off, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
    }
    assert!(host_off.resolves.lock().unwrap().is_empty());
    assert!(host_off.texture_copies.lock().unwrap().is_empty());
    assert_eq!(unsafe { (cvt_off.close)(cl_off) }, S_OK);
    release_com(cl_off);
    release_com(dst_off);
    release_com(src_off);
}

#[test]
fn clear_uav_buffer_uses_zero_staging_fill_buffer_when_enabled() {
    let host = Arc::new(RecordingHost::new(true).with_transfer_clears_and_resolve(true));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dp = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };

    let desc_heap = create_desc_heap(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let cpu = |idx: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: heap_cpu_start(desc_heap).ptr + idx * 32,
    };
    let gpu = heap_gpu_start(desc_heap);

    let big_size = 600 * 1024u64;
    let big_desc = buffer_desc1(big_size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS).prefix();
    let big_buf = create_committed_res(&dev, &big_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let raw_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 0,
        num_elements_or_plane: (big_size / 4) as u32,
        structure_byte_stride: 0,
    };
    unsafe {
        (dvt.create_unordered_access_view)(dp, big_buf, std::ptr::null_mut(), &raw_uav, cpu(0));
    }

    let small_desc = buffer_desc1(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS).prefix();
    let small_buf = create_committed_res(&dev, &small_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let r32_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32_UINT,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 0,
        num_elements_or_plane: 64,
        structure_byte_stride: 0,
    };
    let struct_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 0,
        num_elements_or_plane: 16,
        structure_byte_stride: 16,
    };
    let typed16_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32G32B32A32_UINT,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 0,
        num_elements_or_plane: 16,
        structure_byte_stride: 0,
    };
    unsafe {
        (dvt.create_unordered_access_view)(dp, small_buf, std::ptr::null_mut(), &r32_uav, cpu(1));
        (dvt.create_unordered_access_view)(
            dp,
            small_buf,
            std::ptr::null_mut(),
            &struct_uav,
            cpu(2),
        );
        (dvt.create_unordered_access_view)(
            dp,
            small_buf,
            std::ptr::null_mut(),
            &typed16_uav,
            cpu(3),
        );
    }

    let cl = create_cmd_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let cvt = unsafe { &*(*(cl as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl };

    // Copy list remains a no-op.
    let copy_cl = create_cmd_list(&dev, D3D12_COMMAND_LIST_TYPE_COPY);
    let copy_cvt =
        unsafe { &*(*(copy_cl as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl };
    let val = [0xDEAD_BEEFu32, 1, 2, 3];
    host.clear_logs();
    let created_before = host.created_buffers.lock().unwrap().len();
    unsafe {
        (copy_cvt.clear_unordered_access_view_uint)(
            copy_cl,
            gpu,
            cpu(0),
            big_buf,
            &val,
            0,
            std::ptr::null(),
        );
    }
    assert!(host.buffer_fills.lock().unwrap().is_empty());
    assert_eq!(host.created_buffers.lock().unwrap().len(), created_before);
    release_com(copy_cl);

    // Large raw buffer (> 256 KiB) clears in a single fill_buffer with zero staging buffers.
    host.clear_logs();
    let val_f = [1.5f32, 0.0, 0.0, 0.0];
    unsafe {
        (cvt.clear_unordered_access_view_float)(
            cl,
            gpu,
            cpu(0),
            big_buf,
            &val_f,
            0,
            std::ptr::null(),
        );
    }
    let fills = host.buffer_fills.lock().unwrap().clone();
    assert_eq!(fills.len(), 1);
    assert_eq!(fills[0].offset, 0);
    assert_eq!(fills[0].size, big_size);
    assert_eq!(fills[0].data, 1.5f32.to_bits());
    assert_eq!(host.created_buffers.lock().unwrap().len(), created_before);
    assert!(host.buffer_copies.lock().unwrap().is_empty());
    let barriers = host.barriers.lock().unwrap().clone();
    assert_eq!(barriers.len(), 2);
    assert_eq!(barriers[0].before, ResourceState::UnorderedAccess);
    assert_eq!(barriers[0].after, ResourceState::CopyDest);
    assert_eq!(barriers[1].before, ResourceState::CopyDest);
    assert_eq!(barriers[1].after, ResourceState::UnorderedAccess);

    // R32_UINT rect subrange [2, 6) -> offset 8, size 16, zero staging.
    let rect = D3D12_RECT {
        left: 2,
        top: 0,
        right: 6,
        bottom: 1,
    };
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_uint)(cl, gpu, cpu(1), small_buf, &val, 1, &rect);
    }
    let fills = host.buffer_fills.lock().unwrap().clone();
    assert_eq!(fills.len(), 1);
    assert_eq!(fills[0].offset, 8);
    assert_eq!(fills[0].size, 16);
    assert_eq!(fills[0].data, val[0]);
    assert_eq!(host.created_buffers.lock().unwrap().len(), created_before);

    // Full-view structured buffer uses fill_buffer; structured buffer with rects fails closed.
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_uint)(cl, gpu, cpu(2), small_buf, &val, 1, &rect);
    }
    assert!(host.buffer_fills.lock().unwrap().is_empty());
    assert_eq!(host.created_buffers.lock().unwrap().len(), created_before);
    unsafe {
        (cvt.clear_unordered_access_view_uint)(
            cl,
            gpu,
            cpu(2),
            small_buf,
            &val,
            0,
            std::ptr::null(),
        );
    }
    let fills = host.buffer_fills.lock().unwrap().clone();
    assert_eq!(fills.len(), 1);
    assert_eq!(fills[0].offset, 0);
    assert_eq!(fills[0].size, 256);
    assert_eq!(fills[0].data, val[0]);
    assert_eq!(host.created_buffers.lock().unwrap().len(), created_before);

    // Zero-staging clears must not call wait_idle on Reset or Drop.
    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);
    let waits_before = host.wait_idle_calls.load(Ordering::Relaxed);
    assert_eq!(
        unsafe { (cvt.reset)(cl, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), waits_before);

    // Typed 16-byte format (R32G32B32A32_UINT) falls back to staging copy_buffer.
    host.clear_logs();
    let created_before_fb = host.created_buffers.lock().unwrap().len();
    unsafe {
        (cvt.clear_unordered_access_view_uint)(
            cl,
            gpu,
            cpu(3),
            small_buf,
            &val,
            0,
            std::ptr::null(),
        );
    }
    assert!(host.buffer_fills.lock().unwrap().is_empty());
    assert_eq!(host.buffer_copies.lock().unwrap().len(), 1);
    assert_eq!(
        host.created_buffers.lock().unwrap().len(),
        created_before_fb + 1
    );

    // Reset/Drop after zero-staging list also skips wait_idle.
    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);
    release_com(cl);
    let cl2 = create_cmd_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let cvt2 = unsafe { &*(*(cl2 as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl };
    unsafe {
        (cvt2.clear_unordered_access_view_uint)(
            cl2,
            gpu,
            cpu(1),
            small_buf,
            &val,
            0,
            std::ptr::null(),
        );
        assert_eq!((cvt2.close)(cl2), S_OK);
    }
    let waits_before_drop = host.wait_idle_calls.load(Ordering::Relaxed);
    release_com(cl2);
    assert_eq!(
        host.wait_idle_calls.load(Ordering::Relaxed),
        waits_before_drop
    );

    release_com(small_buf);
    release_com(big_buf);
    release_com(desc_heap);

    // Disabled host falls back to staging copy_buffer (0 fill_buffer).
    let host_off = Arc::new(RecordingHost::new(true));
    let dev_off = create_device(Arc::clone(&host_off) as Arc<dyn HostGpu>);
    let dp_off = dev_off.as_void_ptr();
    let dvt_off = unsafe { &*dev_off.vtbl };
    let heap_off = create_desc_heap(
        &dev_off,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let buf_off =
        create_committed_res(&dev_off, &small_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    unsafe {
        (dvt_off.create_unordered_access_view)(
            dp_off,
            buf_off,
            std::ptr::null_mut(),
            &r32_uav,
            heap_cpu_start(heap_off),
        );
    }
    let cl_off = create_cmd_list(&dev_off, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let cvt_off =
        unsafe { &*(*(cl_off as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl };
    host_off.clear_logs();
    unsafe {
        (cvt_off.clear_unordered_access_view_uint)(
            cl_off,
            heap_gpu_start(heap_off),
            heap_cpu_start(heap_off),
            buf_off,
            &val,
            0,
            std::ptr::null(),
        );
    }
    assert!(host_off.buffer_fills.lock().unwrap().is_empty());
    assert_eq!(host_off.buffer_copies.lock().unwrap().len(), 1);
    release_com(cl_off);
    release_com(buf_off);
    release_com(heap_off);
}

#[test]
fn clear_uav_texture_uses_zero_staging_clear_color_texture_when_enabled() {
    let host = Arc::new(RecordingHost::new(true).with_transfer_clears_and_resolve(true));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dp = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };

    let desc_heap = create_desc_heap(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        7,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let cpu = |idx: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: heap_cpu_start(desc_heap).ptr + idx * 32,
    };
    let gpu = heap_gpu_start(desc_heap);

    let f16_desc = tex2d_desc1(
        4,
        4,
        1,
        1,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    )
    .prefix();
    let f16_tex = create_committed_res(&dev, &f16_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let uav_f16 = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        first_element_or_mip: 0,
        num_elements_or_plane: 0,
        structure_byte_stride: 0,
    };

    let rt_desc = tex2d_desc1(
        4,
        4,
        1,
        1,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    )
    .prefix();
    let rt_tex = create_committed_res(&dev, &rt_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let uav_rt = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        first_element_or_mip: 0,
        num_elements_or_plane: 0,
        structure_byte_stride: 0,
    };

    let r32u_desc = tex2d_desc1(
        4,
        4,
        1,
        1,
        DXGI_FORMAT_R32_UINT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    )
    .prefix();
    let r32u_tex = create_committed_res(&dev, &r32u_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let uav_r32u = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32_UINT,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        first_element_or_mip: 0,
        num_elements_or_plane: 0,
        structure_byte_stride: 0,
    };

    let r32s_desc = tex2d_desc1(
        4,
        4,
        1,
        1,
        DXGI_FORMAT_R32_SINT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    )
    .prefix();
    let r32s_tex = create_committed_res(&dev, &r32s_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let uav_r32s = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32_SINT,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        first_element_or_mip: 0,
        num_elements_or_plane: 0,
        structure_byte_stride: 0,
    };

    let arr_desc = tex2d_desc1(
        16,
        16,
        2,
        2,
        DXGI_FORMAT_R32G32B32A32_UINT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    )
    .prefix();
    let arr_tex = create_committed_res(&dev, &arr_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let uav_arr = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32G32B32A32_UINT,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        first_element_or_mip: 1u64 | (1u64 << 32),
        num_elements_or_plane: 1,
        structure_byte_stride: 0,
    };

    let rgba_unorm_desc = tex2d_desc1(
        4,
        4,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    )
    .prefix();
    let rgba_unorm_tex = create_committed_res(
        &dev,
        &rgba_unorm_desc,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    let uav_rgba_unorm = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        first_element_or_mip: 0,
        num_elements_or_plane: 0,
        structure_byte_stride: 0,
    };

    unsafe {
        (dvt.create_unordered_access_view)(dp, f16_tex, std::ptr::null_mut(), &uav_f16, cpu(0));
        (dvt.create_unordered_access_view)(dp, rt_tex, std::ptr::null_mut(), &uav_rt, cpu(1));
        (dvt.create_unordered_access_view)(dp, r32u_tex, std::ptr::null_mut(), &uav_r32u, cpu(2));
        (dvt.create_unordered_access_view)(dp, r32s_tex, std::ptr::null_mut(), &uav_r32s, cpu(3));
        (dvt.create_unordered_access_view)(dp, arr_tex, std::ptr::null_mut(), &uav_arr, cpu(4));
        (dvt.create_unordered_access_view)(
            dp,
            rgba_unorm_tex,
            std::ptr::null_mut(),
            &uav_rgba_unorm,
            cpu(5),
        );
    }

    let cl = create_cmd_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let cvt = unsafe { &*(*(cl as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl };
    let created_before = host.created_buffers.lock().unwrap().len();

    // Non-RT float texture uses clear_color_texture (0 staging, 0 rt_clears).
    let fcolor = [0.25f32, 0.5, 0.75, 1.0];
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_float)(
            cl,
            gpu,
            cpu(0),
            f16_tex,
            &fcolor,
            0,
            std::ptr::null(),
        );
    }
    let clears = host.color_texture_clears.lock().unwrap().clone();
    assert_eq!(clears.len(), 1);
    assert_eq!(clears[0].2, ClearColor::Float(fcolor));
    assert_eq!(host.created_buffers.lock().unwrap().len(), created_before);
    assert!(host.buffer_to_texture_copies.lock().unwrap().is_empty());
    assert!(host.rt_clears.lock().unwrap().is_empty());
    let barriers = host.barriers.lock().unwrap().clone();
    assert_eq!(barriers.len(), 2);
    assert_eq!(barriers[0].before, ResourceState::UnorderedAccess);
    assert_eq!(barriers[0].after, ResourceState::CopyDest);
    assert_eq!(barriers[1].before, ResourceState::CopyDest);
    assert_eq!(barriers[1].after, ResourceState::UnorderedAccess);

    // RT-capable float texture prefers clear_color_texture over clear_render_target.
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_float)(
            cl,
            gpu,
            cpu(1),
            rt_tex,
            &fcolor,
            0,
            std::ptr::null(),
        );
    }
    let clears = host.color_texture_clears.lock().unwrap().clone();
    assert_eq!(clears.len(), 1);
    assert_eq!(clears[0].2, ClearColor::Float(fcolor));
    assert!(host.rt_clears.lock().unwrap().is_empty());
    assert_eq!(host.created_buffers.lock().unwrap().len(), created_before);

    // R32_UINT clear > 2^24 preserves all bits via ClearColor::Uint.
    let big_u = [0x0102_0304u32, 0x0506_0708, 0x090A_0B0C, 0x0D0E_0F10];
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_uint)(
            cl,
            gpu,
            cpu(2),
            r32u_tex,
            &big_u,
            0,
            std::ptr::null(),
        );
    }
    let clears = host.color_texture_clears.lock().unwrap().clone();
    assert_eq!(clears.len(), 1);
    assert_eq!(clears[0].2, ClearColor::Uint(big_u));
    assert_eq!(host.created_buffers.lock().unwrap().len(), created_before);

    // R32_SINT clear via ClearUnorderedAccessViewUint preserves sign/high bits via ClearColor::Int.
    let sint_bits = [0x8123_4567u32, 0xFFFF_FFFF, 0x7FFF_FFFF, 0x0000_0000];
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_uint)(
            cl,
            gpu,
            cpu(3),
            r32s_tex,
            &sint_bits,
            0,
            std::ptr::null(),
        );
    }
    let clears = host.color_texture_clears.lock().unwrap().clone();
    assert_eq!(clears.len(), 1);
    assert_eq!(
        clears[0].2,
        ClearColor::Int([
            sint_bits[0] as i32,
            sint_bits[1] as i32,
            sint_bits[2] as i32,
            sint_bits[3] as i32,
        ])
    );
    assert_eq!(host.created_buffers.lock().unwrap().len(), created_before);

    // Mip 1 / layer 1 2D array UAV targets exact SubresourceRange on clear and barriers.
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_uint)(
            cl,
            gpu,
            cpu(4),
            arr_tex,
            &big_u,
            0,
            std::ptr::null(),
        );
    }
    let clears = host.color_texture_clears.lock().unwrap().clone();
    assert_eq!(clears.len(), 1);
    assert_eq!(
        clears[0].1,
        SubresourceRange {
            aspect: TextureAspect::Color,
            base_mip: 1,
            mip_count: 1,
            base_layer: 1,
            layer_count: 1,
        }
    );
    assert_eq!(clears[0].2, ClearColor::Uint(big_u));
    let barriers = host.barriers.lock().unwrap().clone();
    assert_eq!(barriers.len(), 2);
    for b in barriers {
        match b.target {
            gantry_host_api::command::BarrierTarget::Texture { subresource, .. } => {
                assert_eq!(subresource.base_mip, 1);
                assert_eq!(subresource.mip_count, 1);
                assert_eq!(subresource.base_layer, 1);
                assert_eq!(subresource.layer_count, 1);
            }
            _ => panic!("expected texture barrier"),
        }
    }

    // Partial clear (num_rects > 0) falls back to staging copy_buffer_to_texture.
    let rect = D3D12_RECT {
        left: 0,
        top: 0,
        right: 2,
        bottom: 2,
    };
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_uint)(cl, gpu, cpu(4), arr_tex, &big_u, 1, &rect);
    }
    assert!(host.color_texture_clears.lock().unwrap().is_empty());
    assert_eq!(host.buffer_to_texture_copies.lock().unwrap().len(), 1);

    // Uint clear on non-integer R8G8B8A8_UNORM falls back to byte-packing staging path.
    let unorm_u = [128u32, 64, 32, 255];
    host.clear_logs();
    unsafe {
        (cvt.clear_unordered_access_view_uint)(
            cl,
            gpu,
            cpu(5),
            rgba_unorm_tex,
            &unorm_u,
            0,
            std::ptr::null(),
        );
    }
    assert!(host.color_texture_clears.lock().unwrap().is_empty());
    assert_eq!(host.buffer_to_texture_copies.lock().unwrap().len(), 1);

    // Float clear on integer R32_UINT emits neither clear_color_texture nor staging.
    host.clear_logs();
    let created_before_noop = host.created_buffers.lock().unwrap().len();
    unsafe {
        (cvt.clear_unordered_access_view_float)(
            cl,
            gpu,
            cpu(2),
            r32u_tex,
            &fcolor,
            0,
            std::ptr::null(),
        );
    }
    assert!(host.color_texture_clears.lock().unwrap().is_empty());
    assert!(host.buffer_to_texture_copies.lock().unwrap().is_empty());
    assert_eq!(
        host.created_buffers.lock().unwrap().len(),
        created_before_noop
    );

    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);
    release_com(cl);
    release_com(rgba_unorm_tex);
    release_com(arr_tex);
    release_com(r32s_tex);
    release_com(r32u_tex);
    release_com(rt_tex);
    release_com(f16_tex);
    release_com(desc_heap);

    // Disabled host keeps RT clear for RT-capable float and staging for non-RT float / uint.
    let host_off = Arc::new(RecordingHost::new(true));
    let dev_off = create_device(Arc::clone(&host_off) as Arc<dyn HostGpu>);
    let dp_off = dev_off.as_void_ptr();
    let dvt_off = unsafe { &*dev_off.vtbl };
    let heap_off = create_desc_heap(
        &dev_off,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        3,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let cpu_off = |idx: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: heap_cpu_start(heap_off).ptr + idx * 32,
    };
    let rt_off = create_committed_res(&dev_off, &rt_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let f16_off = create_committed_res(&dev_off, &f16_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let r32u_off =
        create_committed_res(&dev_off, &r32u_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    unsafe {
        (dvt_off.create_unordered_access_view)(
            dp_off,
            rt_off,
            std::ptr::null_mut(),
            &uav_rt,
            cpu_off(0),
        );
        (dvt_off.create_unordered_access_view)(
            dp_off,
            f16_off,
            std::ptr::null_mut(),
            &uav_f16,
            cpu_off(1),
        );
        (dvt_off.create_unordered_access_view)(
            dp_off,
            r32u_off,
            std::ptr::null_mut(),
            &uav_r32u,
            cpu_off(2),
        );
    }
    let cl_off = create_cmd_list(&dev_off, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let cvt_off =
        unsafe { &*(*(cl_off as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl };
    host_off.clear_logs();
    unsafe {
        (cvt_off.clear_unordered_access_view_float)(
            cl_off,
            heap_gpu_start(heap_off),
            cpu_off(0),
            rt_off,
            &fcolor,
            0,
            std::ptr::null(),
        );
        (cvt_off.clear_unordered_access_view_float)(
            cl_off,
            heap_gpu_start(heap_off),
            cpu_off(1),
            f16_off,
            &fcolor,
            0,
            std::ptr::null(),
        );
        (cvt_off.clear_unordered_access_view_uint)(
            cl_off,
            heap_gpu_start(heap_off),
            cpu_off(2),
            r32u_off,
            &big_u,
            0,
            std::ptr::null(),
        );
    }
    assert!(host_off.color_texture_clears.lock().unwrap().is_empty());
    assert_eq!(host_off.rt_clears.lock().unwrap().len(), 1);
    assert_eq!(host_off.buffer_to_texture_copies.lock().unwrap().len(), 2);
    release_com(cl_off);
    release_com(r32u_off);
    release_com(f16_off);
    release_com(rt_off);
    release_com(heap_off);
}

#[test]
fn resolve_subresource_maps_resolve_states_and_emits_barriers_before_resolve() {
    assert_eq!(
        d3d12_state_to_gantry(D3D12_RESOURCE_STATE_RESOLVE_SOURCE),
        ResourceState::CopySource
    );
    assert_eq!(
        d3d12_state_to_gantry(D3D12_RESOURCE_STATE_RESOLVE_DEST),
        ResourceState::CopyDest
    );

    let host = Arc::new(RecordingHost::new(true).with_transfer_clears_and_resolve(true));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);

    let msaa_desc = tex2d_desc1(16, 16, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 4, 0).prefix();
    let dst_desc = tex2d_desc1(16, 16, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 0).prefix();
    let src_msaa = create_committed_res(&dev, &msaa_desc, D3D12_RESOURCE_STATE_RENDER_TARGET);
    let dst_1x = create_committed_res(&dev, &dst_desc, D3D12_RESOURCE_STATE_COMMON);

    let cl = create_cmd_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let cvt = unsafe { &*(*(cl as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl };

    let transitions = [
        D3D12_RESOURCE_BARRIER::transition(
            src_msaa,
            0,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
        ),
        D3D12_RESOURCE_BARRIER::transition(
            dst_1x,
            0,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RESOLVE_DEST,
        ),
    ];

    host.clear_logs();
    unsafe {
        (cvt.resource_barrier)(cl, transitions.len() as u32, transitions.as_ptr());
        (cvt.resolve_subresource)(cl, dst_1x, 0, src_msaa, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
    }

    assert_eq!(
        *host.cmd_order.lock().unwrap(),
        vec!["barriers", "resolve_texture"]
    );
    let barriers = host.barriers.lock().unwrap().clone();
    assert_eq!(barriers.len(), 2);
    assert_eq!(barriers[0].before, ResourceState::RenderTarget);
    assert_eq!(barriers[0].after, ResourceState::CopySource);
    assert_eq!(barriers[1].before, ResourceState::Common);
    assert_eq!(barriers[1].after, ResourceState::CopyDest);
    assert_eq!(host.resolves.lock().unwrap().len(), 1);
    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);

    release_com(cl);
    release_com(dst_1x);
    release_com(src_msaa);
}
