//! MockHost unit tests for multi-subresource copies, footprint copy offsets/BC blocks, and
//! resolves.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferTextureCopy, ClearColor, ColorAttachment,
    CommandListKind, DepthAttachment, DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs,
    Extent3, IndexBufferView, LoadOp, Offset3, Rect, RenderPassDesc, RenderPassDescEx,
    RootConstants, RootDescriptor, ScissorRect, StoreOp, SubmitDesc, TextureCopy, TextureResolve,
    VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, GpuAddress, MappedRange, MemoryClass, ResourceState,
    SubresourceRange, TextureAspect, TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuResult,
    GraphicsPipelineId, HostGpu, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};

use super::super::copy::{
    cmd_clear_depth_stencil_view, cmd_clear_render_target_view, cmd_copy_resource,
    cmd_copy_texture_region, cmd_resolve_subresource,
};
use super::super::draws::{cmd_ia_set_vertex_buffers, cmd_om_set_render_targets};
use super::super::{
    BufferAddressRegistry, DescriptorRegistry, ID3D12GraphicsCommandList, ReplayOpRef, cmd_close,
    new_command_list, new_xbox_command_list,
};
use crate::com::{
    ComPtr, IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12DESCRIPTOR_HEAP,
    IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12RESOURCE, IUnknownVtbl, S_OK,
};
use crate::device::{ID3D12Device, create_device};
use crate::heap::ID3D12DescriptorHeap;
use crate::resource::{
    DirtyState, DualDepthUavRegistry, DualDepthUavState, ID3D12Resource, ResourceHandle,
    UploadTracker, new_resource_with_dual_depth_uav,
};
use crate::trace::{CopyPath, copy_path_counts, snapshot_thread_milestones};
use crate::types::{
    D3D12_BOX, D3D12_CLEAR_FLAG_DEPTH, D3D12_CLEAR_FLAG_STENCIL, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_NONE, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DSV_DIMENSION_TEXTURE2D, D3D12_GPU_DESCRIPTOR_HANDLE,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RECT,
    D3D12_RENDER_TARGET_VIEW_DESC, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE,
    D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TEXTURE_LAYOUT_UNKNOWN,
    D3D12_UAV_DIMENSION_TEXTURE1DARRAY, D3D12_UAV_DIMENSION_TEXTURE2D,
    D3D12_UAV_DIMENSION_TEXTURE2DARRAY, D3D12_UAV_DIMENSION_TEXTURE3D,
    D3D12_UNORDERED_ACCESS_VIEW_DESC, D3D12_VERTEX_BUFFER_VIEW, DXGI_FORMAT, DXGI_FORMAT_BC1_UNORM,
    DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT,
    DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT,
    DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_UNKNOWN,
    DXGI_SAMPLE_DESC,
};

type CapturedPass = (Vec<ColorAttachment>, Option<DepthAttachment>, Option<Rect>);
type CapturedPassEx = (
    Vec<Option<ColorAttachment>>,
    Option<DepthAttachment>,
    Option<Rect>,
);

struct MockCaptureHost {
    inner: MockHost,
    features: Features,
    texture_copies: Mutex<Vec<TextureCopy>>,
    tex_to_buf: Mutex<Vec<BufferTextureCopy>>,
    buf_to_tex: Mutex<Vec<BufferTextureCopy>>,
    rt_clears: Mutex<Vec<(TextureViewId, [f32; 4])>>,
    ds_clears: Mutex<Vec<(TextureViewId, f32, u8)>>,
    ds_plane_clears: Mutex<Vec<(TextureViewId, Option<f32>, Option<u8>)>>,
    color_tex_clears: Mutex<Vec<(TextureId, SubresourceRange, ClearColor)>>,
    render_passes: Mutex<Vec<CapturedPass>>,
    render_passes_ex: Mutex<Vec<CapturedPassEx>>,
    end_passes: AtomicUsize,
    vb_calls: Mutex<Vec<(CommandListId, u32, Vec<VertexBufferView>)>>,
    resolves: Mutex<Vec<TextureResolve>>,
    /// Destination subresources `(mip, slice)` whose texture copies are refused.
    refused: Mutex<Vec<(u32, u32)>>,
    /// `texture_desc` answers with an error.
    no_texture_desc: std::sync::atomic::AtomicBool,
    /// The error those copies fail with, where it is not a refusal.
    failure: Mutex<Option<gantry_host_api::GpuError>>,
}

impl MockCaptureHost {
    fn new() -> Self {
        let inner = MockHost::new();
        let features = *inner.features();
        Self {
            inner,
            features,
            texture_copies: Mutex::new(Vec::new()),
            tex_to_buf: Mutex::new(Vec::new()),
            buf_to_tex: Mutex::new(Vec::new()),
            rt_clears: Mutex::new(Vec::new()),
            ds_clears: Mutex::new(Vec::new()),
            ds_plane_clears: Mutex::new(Vec::new()),
            color_tex_clears: Mutex::new(Vec::new()),
            render_passes: Mutex::new(Vec::new()),
            render_passes_ex: Mutex::new(Vec::new()),
            end_passes: AtomicUsize::new(0),
            vb_calls: Mutex::new(Vec::new()),
            resolves: Mutex::new(Vec::new()),
            refused: Mutex::new(Vec::new()),
            no_texture_desc: std::sync::atomic::AtomicBool::new(false),
            failure: Mutex::new(None),
        }
    }

    fn with_selective_depth_stencil_clears(mut self) -> Self {
        self.features.selective_depth_stencil_clears = true;
        self
    }

    fn with_transfer_clears_and_resolve(mut self) -> Self {
        self.features.transfer_clears_and_resolve = true;
        self
    }

    fn clear_logs(&self) {
        self.texture_copies.lock().unwrap().clear();
        self.tex_to_buf.lock().unwrap().clear();
        self.buf_to_tex.lock().unwrap().clear();
        self.rt_clears.lock().unwrap().clear();
        self.ds_clears.lock().unwrap().clear();
        self.ds_plane_clears.lock().unwrap().clear();
        self.color_tex_clears.lock().unwrap().clear();
        self.render_passes.lock().unwrap().clear();
        self.render_passes_ex.lock().unwrap().clear();
        self.end_passes.store(0, Ordering::Relaxed);
        self.vb_calls.lock().unwrap().clear();
        self.resolves.lock().unwrap().clear();
    }
}

impl HostGpu for MockCaptureHost {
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
        if self.no_texture_desc.load(Ordering::Relaxed) {
            return Err(gantry_host_api::GpuError::InvalidHandle);
        }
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
    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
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
        let range = copy.dst.subresource;
        if self.refused.lock().unwrap().iter().any(|&(mip, slice)| {
            mip == range.base_mip
                && (range.base_layer..range.base_layer + range.layer_count).contains(&slice)
        }) {
            let refusal = gantry_host_api::GpuError::Unsupported("refused by the test");
            return Err(self.failure.lock().unwrap().unwrap_or(refusal));
        }
        self.inner.copy_texture(list, copy)?;
        self.texture_copies.lock().unwrap().push(*copy);
        Ok(())
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer_to_texture(list, copy)?;
        self.buf_to_tex.lock().unwrap().push(*copy);
        Ok(())
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)?;
        self.tex_to_buf.lock().unwrap().push(*copy);
        Ok(())
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(list, view, color)?;
        self.rt_clears.lock().unwrap().push((view, color));
        Ok(())
    }
    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(list, view, depth, stencil)?;
        self.ds_clears.lock().unwrap().push((view, depth, stencil));
        Ok(())
    }
    fn clear_depth_stencil_planes(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) -> GpuResult<()> {
        if !self.features.selective_depth_stencil_clears {
            return self
                .inner
                .clear_depth_stencil_planes(list, view, depth, stencil);
        }
        self.ds_plane_clears
            .lock()
            .unwrap()
            .push((view, depth, stencil));
        Ok(())
    }
    fn fill_buffer(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()> {
        if !self.features.transfer_clears_and_resolve {
            return self.inner.fill_buffer(list, fill);
        }
        Ok(())
    }
    fn clear_color_texture(
        &self,
        list: CommandListId,
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    ) -> GpuResult<()> {
        if !self.features.transfer_clears_and_resolve {
            return self
                .inner
                .clear_color_texture(list, texture, subresource, color);
        }
        self.color_tex_clears
            .lock()
            .unwrap()
            .push((texture, subresource, color));
        Ok(())
    }
    fn resolve_texture(&self, list: CommandListId, resolve: &TextureResolve) -> GpuResult<()> {
        if !self.features.transfer_clears_and_resolve {
            return self.inner.resolve_texture(list, resolve);
        }
        self.resolves.lock().unwrap().push(*resolve);
        Ok(())
    }
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(list, desc)?;
        self.render_passes
            .lock()
            .unwrap()
            .push((desc.colors.to_vec(), desc.depth, desc.area));
        Ok(())
    }
    fn begin_render_pass_ex(
        &self,
        list: CommandListId,
        desc: &RenderPassDescEx<'_>,
    ) -> GpuResult<()> {
        if !self.features.sparse_render_targets {
            return self.inner.begin_render_pass_ex(list, desc);
        }
        // Validate all present attachments and open MockHost's active pass state so
        // `end_render_pass` and subsequent pass checks succeed cleanly.
        let dense: Vec<ColorAttachment> = desc.colors.iter().flatten().copied().collect();
        let mut inner_desc = RenderPassDesc::color(&dense);
        if let Some(d) = desc.depth {
            inner_desc = inner_desc.with_depth(d);
        }
        if let Some(area) = desc.area {
            inner_desc = inner_desc.in_area(area);
        }
        self.inner.begin_render_pass(list, &inner_desc)?;
        self.render_passes_ex
            .lock()
            .unwrap()
            .push((desc.colors.to_vec(), desc.depth, desc.area));
        Ok(())
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(list)?;
        self.end_passes.fetch_add(1, Ordering::Relaxed);
        Ok(())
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
        self.inner.set_vertex_buffers(list, first_slot, views)?;
        self.vb_calls
            .lock()
            .unwrap()
            .push((list, first_slot, views.to_vec()));
        Ok(())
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
}

unsafe fn com_release(ptr: *mut c_void) {
    if !ptr.is_null() {
        let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
        unsafe { ((*vtbl).release)(ptr) };
    }
}

fn create_committed_texture(
    dev: &ComPtr<ID3D12Device>,
    dimension: u32,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: DXGI_FORMAT,
    sample_count: u32,
    flags: u32,
    initial_state: u32,
) -> *mut c_void {
    let props = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
    let desc = D3D12_RESOURCE_DESC {
        dimension,
        alignment: 0,
        width,
        height,
        depth_or_array_size,
        mip_levels,
        format,
        sample_desc: DXGI_SAMPLE_DESC {
            count: sample_count,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags,
    };
    let mut out = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_committed_resource)(
            dev.as_void_ptr(),
            &props,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            initial_state,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK, "create_committed_resource(texture) failed");
    out
}

fn create_committed_buffer(
    dev: &ComPtr<ID3D12Device>,
    size: u64,
    heap_type: u32,
    flags: u32,
    initial_state: u32,
) -> *mut c_void {
    let props = D3D12_HEAP_PROPERTIES::new(heap_type);
    let desc = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: size,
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
    };
    let mut out = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_committed_resource)(
            dev.as_void_ptr(),
            &props,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            initial_state,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK, "create_committed_resource(buffer) failed");
    out
}

fn create_heap_com(
    dev: &ComPtr<ID3D12Device>,
    ty: u32,
    num_descriptors: u32,
    flags: u32,
) -> *mut c_void {
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty,
        num_descriptors,
        flags,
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
    assert_eq!(hr, S_OK, "create_descriptor_heap failed");
    out
}

fn heap_cpu_at(heap_ptr: *mut c_void, slot: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    let heap = unsafe { ID3D12DescriptorHeap::from_raw(heap_ptr) }.expect("valid heap");
    D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: heap.state.entry.cpu_base() + slot * crate::heap::DESCRIPTOR_HANDLE_INCREMENT,
    }
}

fn heap_gpu_at(heap_ptr: *mut c_void, slot: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    let heap = unsafe { ID3D12DescriptorHeap::from_raw(heap_ptr) }.expect("valid heap");
    crate::heap::encode_gpu_handle(heap.state.heap_id, slot)
}

fn create_direct_cmdlist(dev: &ComPtr<ID3D12Device>) -> (*mut c_void, *mut c_void) {
    let mut alloc = std::ptr::null_mut();
    let hr_a = unsafe {
        ((*dev.vtbl).create_command_allocator)(
            dev.as_void_ptr(),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            &IID_ID3D12COMMAND_ALLOCATOR,
            &mut alloc,
        )
    };
    assert_eq!(hr_a, S_OK);
    let mut cl = std::ptr::null_mut();
    let hr_l = unsafe {
        ((*dev.vtbl).create_command_list)(
            dev.as_void_ptr(),
            0,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            alloc,
            std::ptr::null_mut(),
            &IID_ID3D12GRAPHICS_COMMAND_LIST,
            &mut cl,
        )
    };
    assert_eq!(hr_l, S_OK);
    (alloc, cl)
}

fn texture_id_of(res_ptr: *mut c_void) -> TextureId {
    let res = unsafe { ID3D12Resource::from_raw(res_ptr) }.expect("valid resource");
    match res.state.inner.handle {
        ResourceHandle::Texture { id, .. } => id,
        _ => panic!("expected texture resource"),
    }
}

fn buffer_id_of(res_ptr: *mut c_void) -> BufferId {
    let res = unsafe { ID3D12Resource::from_raw(res_ptr) }.expect("valid resource");
    match res.state.inner.handle {
        ResourceHandle::Buffer(id) => id,
        _ => panic!("expected buffer resource"),
    }
}

// -------------------------------------------------------------------------
// (a) CopyResource on textures
// -------------------------------------------------------------------------

#[test]
fn copy_resource_leaves_out_a_later_subresource_that_the_host_refuses() {
    let host = Arc::new(MockCaptureHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let texture = |state| {
        create_committed_texture(
            &dev,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            16,
            8,
            2,
            3,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            1,
            D3D12_RESOURCE_FLAG_NONE,
            state,
        )
    };
    let src = texture(D3D12_RESOURCE_STATE_COPY_SOURCE);
    let dst = texture(D3D12_RESOURCE_STATE_COPY_DEST);
    let copied = |host: &MockCaptureHost| -> Vec<(u32, u32, u32)> {
        host.texture_copies
            .lock()
            .unwrap()
            .iter()
            .map(|c| {
                let range = c.dst.subresource;
                (range.base_mip, range.base_layer, range.layer_count)
            })
            .collect()
    };

    // Slice 1 of mip 1, and all of mip 2: everything else is copied and the list closes.
    *host.refused.lock().unwrap() = vec![(1, 1), (2, 0), (2, 1)];
    let (alloc, cl) = create_direct_cmdlist(&dev);
    host.clear_logs();
    let left_out = copy_path_counts()[CopyPath::SubresourceLeftOut as usize];
    unsafe { cmd_copy_resource(cl, dst, src) };
    assert_eq!(copied(&host), [(0, 0, 2), (1, 0, 1)]);
    assert_eq!(
        copy_path_counts()[CopyPath::SubresourceLeftOut as usize],
        left_out + 3
    );
    assert_eq!(unsafe { cmd_close(cl) }, S_OK);

    // The first subresource: the list fails.
    *host.refused.lock().unwrap() = vec![(0, 0)];
    let (alloc_2, cl_2) = create_direct_cmdlist(&dev);
    host.clear_logs();
    unsafe { cmd_copy_resource(cl_2, dst, src) };
    assert!(copied(&host).is_empty());
    assert_ne!(unsafe { cmd_close(cl_2) }, S_OK);

    // A lost device is not a refusal: the list fails at a later subresource too.
    *host.refused.lock().unwrap() = vec![(1, 0)];
    *host.failure.lock().unwrap() = Some(gantry_host_api::GpuError::DeviceLost);
    let (alloc_3, cl_3) = create_direct_cmdlist(&dev);
    host.clear_logs();
    unsafe { cmd_copy_resource(cl_3, dst, src) };
    assert_eq!(copied(&host), [(0, 0, 2)]);
    assert_ne!(unsafe { cmd_close(cl_3) }, S_OK);

    unsafe {
        for p in [cl, alloc, cl_2, alloc_2, cl_3, alloc_3, dst, src] {
            com_release(p);
        }
    }
}

#[test]
fn copy_resource_single_mip_single_slice_is_identical_one_copy() {
    let host = Arc::new(MockCaptureHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let (alloc, cl) = create_direct_cmdlist(&dev);

    let src = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        16,
        8,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    let dst = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        16,
        8,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );

    unsafe { cmd_copy_resource(cl, dst, src) };
    assert_eq!(unsafe { cmd_close(cl) }, S_OK);

    let copies = host.texture_copies.lock().unwrap().clone();
    assert_eq!(copies.len(), 1);
    assert_eq!(
        copies[0],
        TextureCopy {
            src: gantry_host_api::command::TextureSubresource::whole(
                texture_id_of(src),
                TextureAspect::Color,
            ),
            dst: gantry_host_api::command::TextureSubresource::whole(
                texture_id_of(dst),
                TextureAspect::Color,
            ),
            extent: Extent3::new(16, 8, 1),
        }
    );

    // Replay produces the exact same single TextureCopy.
    host.clear_logs();
    let cl_obj = unsafe { ID3D12GraphicsCommandList::from_raw(cl) }.unwrap();
    let replayed = cl_obj.state.materialize_replay_segments().expect("replay");
    for id in replayed {
        host.destroy_command_list(id);
    }
    assert_eq!(*host.texture_copies.lock().unwrap(), copies);

    unsafe {
        com_release(cl);
        com_release(alloc);
        com_release(dst);
        com_release(src);
    }
}

#[test]
fn copy_resource_copies_every_mip_array_slice_3d_depth_bc_non_multiple_of_4_and_depth_stencil() {
    let host = Arc::new(MockCaptureHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let (alloc, cl) = create_direct_cmdlist(&dev);

    // 1. 2D array with 3 mips and 6 array slices (cubemap-shaped): 3 calls, each layer_count=6, depth=1.
    let src_arr = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        16,
        8,
        6,
        3,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    let dst_arr = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        16,
        8,
        6,
        3,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    host.clear_logs();
    unsafe { cmd_copy_resource(cl, dst_arr, src_arr) };
    let arr_copies = host.texture_copies.lock().unwrap().clone();
    assert_eq!(arr_copies.len(), 3);
    let expected_arr_extents = [
        Extent3::new(16, 8, 1),
        Extent3::new(8, 4, 1),
        Extent3::new(4, 2, 1),
    ];
    for (mip, (copy, exp_ext)) in arr_copies.iter().zip(expected_arr_extents).enumerate() {
        assert_eq!(copy.src.subresource.base_mip, mip as u32);
        assert_eq!(copy.src.subresource.mip_count, 1);
        assert_eq!(copy.src.subresource.base_layer, 0);
        assert_eq!(copy.src.subresource.layer_count, 6);
        assert_eq!(copy.dst.subresource, copy.src.subresource);
        assert_eq!(copy.src.offset, Offset3::ZERO);
        assert_eq!(copy.dst.offset, Offset3::ZERO);
        assert_eq!(copy.extent, exp_ext);
    }

    // 2. 3D texture with 4 mips (8x4x4): depth halves per mip, layer_count=1.
    let src_3d = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        8,
        4,
        4,
        4,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    let dst_3d = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        8,
        4,
        4,
        4,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    host.clear_logs();
    unsafe { cmd_copy_resource(cl, dst_3d, src_3d) };
    let copies_3d = host.texture_copies.lock().unwrap().clone();
    assert_eq!(copies_3d.len(), 4);
    let expected_3d = [
        Extent3::new(8, 4, 4),
        Extent3::new(4, 2, 2),
        Extent3::new(2, 1, 1),
        Extent3::new(1, 1, 1),
    ];
    for (mip, (copy, exp_ext)) in copies_3d.iter().zip(expected_3d).enumerate() {
        assert_eq!(copy.src.subresource.base_mip, mip as u32);
        assert_eq!(copy.src.subresource.layer_count, 1);
        assert_eq!(copy.extent, exp_ext);
    }

    // 3. 1D array with 3 mips and 4 layers.
    let src_1d = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        16,
        1,
        4,
        3,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    let dst_1d = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        16,
        1,
        4,
        3,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    host.clear_logs();
    unsafe { cmd_copy_resource(cl, dst_1d, src_1d) };
    let copies_1d = host.texture_copies.lock().unwrap().clone();
    assert_eq!(copies_1d.len(), 3);
    for (mip, exp_w) in [16u32, 8, 4].into_iter().enumerate() {
        assert_eq!(copies_1d[mip].src.subresource.base_mip, mip as u32);
        assert_eq!(copies_1d[mip].src.subresource.layer_count, 4);
        assert_eq!(copies_1d[mip].extent, Extent3::new(exp_w, 1, 1));
    }

    // 4. Block-compressed non-multiple-of-4 2D array (BC7 7x5, 3 mips, 2 layers: 7x5, 3x2, 1x1).
    let src_bc = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        7,
        5,
        2,
        3,
        DXGI_FORMAT_BC7_UNORM,
        1,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    let dst_bc = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        7,
        5,
        2,
        3,
        DXGI_FORMAT_BC7_UNORM,
        1,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    host.clear_logs();
    unsafe { cmd_copy_resource(cl, dst_bc, src_bc) };
    let copies_bc = host.texture_copies.lock().unwrap().clone();
    assert_eq!(copies_bc.len(), 3);
    assert_eq!(copies_bc[0].extent, Extent3::new(7, 5, 1));
    assert_eq!(copies_bc[1].extent, Extent3::new(3, 2, 1));
    assert_eq!(copies_bc[2].extent, Extent3::new(1, 1, 1));
    assert!(
        copies_bc
            .iter()
            .all(|c| c.src.subresource.layer_count == 2 && c.dst.subresource.layer_count == 2)
    );

    // 5. Combined depth+stencil array (D24UnormS8Uint 16x16, 2 mips, 2 slices).
    let src_ds = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        16,
        16,
        2,
        2,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    let dst_ds = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        16,
        16,
        2,
        2,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    host.clear_logs();
    unsafe { cmd_copy_resource(cl, dst_ds, src_ds) };
    let copies_ds = host.texture_copies.lock().unwrap().clone();
    assert_eq!(copies_ds.len(), 2);
    assert_eq!(
        copies_ds[0].src.subresource.aspect,
        TextureAspect::DepthStencil
    );
    assert_eq!(
        copies_ds[0].dst.subresource.aspect,
        TextureAspect::DepthStencil
    );
    assert_eq!(copies_ds[0].src.subresource.layer_count, 2);
    assert_eq!(copies_ds[0].extent, Extent3::new(16, 16, 1));
    assert_eq!(copies_ds[1].src.subresource.base_mip, 1);
    assert_eq!(
        copies_ds[1].src.subresource.aspect,
        TextureAspect::DepthStencil
    );
    assert_eq!(copies_ds[1].extent, Extent3::new(8, 8, 1));

    assert_eq!(unsafe { cmd_close(cl) }, S_OK);

    // Replay all recorded texture copies onto a fresh host command list and verify parity.
    host.clear_logs();
    let cl_obj = unsafe { ID3D12GraphicsCommandList::from_raw(cl) }.unwrap();
    let replayed = cl_obj.state.materialize_replay_segments().expect("replay");
    for id in replayed {
        host.destroy_command_list(id);
    }
    assert_eq!(
        host.texture_copies.lock().unwrap().len(),
        arr_copies.len() + copies_3d.len() + copies_1d.len() + copies_bc.len() + copies_ds.len()
    );

    unsafe {
        for p in [
            cl, alloc, dst_ds, src_ds, dst_bc, src_bc, dst_1d, src_1d, dst_3d, src_3d, dst_arr,
            src_arr,
        ] {
            com_release(p);
        }
    }
}

#[test]
fn copy_resource_dual_depth_uav_syncs_all_mips_and_slices_and_marks_dst_dirty() {
    let host = Arc::new(MockCaptureHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let tracker = UploadTracker::default();
    let dual_reg: Arc<DualDepthUavRegistry> = Arc::new(RwLock::new(HashMap::new()));

    let make_dual_depth = |state: ResourceState| {
        let tex_id = host_dyn
            .create_texture(
                &TextureDesc::texture_2d(
                    8,
                    8,
                    Format::D32FloatS8Uint,
                    TextureUsage {
                        depth_stencil: true,
                        copy_source: true,
                        copy_dest: true,
                        ..TextureUsage::NONE
                    },
                )
                .with_mips(2)
                .with_layers(2)
                .starting_in(state),
            )
            .expect("depth tex");
        let dual = Arc::new(DualDepthUavState::new(
            tex_id,
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            Format::D32FloatS8Uint,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            8,
            8,
            2,
            2,
            state,
        ));
        let rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 8,
            height: 8,
            depth_or_array_size: 2,
            mip_levels: 2,
            format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        };
        let res = new_resource_with_dual_depth_uav(
            Arc::clone(&host_dyn),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::D32FloatS8Uint,
            },
            rd,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            0,
            &tracker,
            Arc::clone(&dual),
            Box::new(|| {}),
        );
        dual_reg.write().unwrap().insert(tex_id, Arc::clone(&dual));
        (res, dual)
    };

    let (src_res, src_dual) = make_dual_depth(ResourceState::CopySource);
    let (dst_res, dst_dual) = make_dual_depth(ResourceState::CopyDest);
    src_dual
        .ensure_storage(&*host_dyn, Format::R32Uint)
        .expect("src depth companion");
    {
        let mut coh = src_dual.coherence.lock().unwrap();
        for entry in coh.iter_mut() {
            entry.depth_plane.dirty = DirtyState::StorageDirty;
        }
    }

    let cl = new_xbox_command_list(
        Arc::clone(&host_dyn),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::clone(&dual_reg),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");

    unsafe {
        cmd_copy_resource(
            cl.as_void_ptr(),
            dst_res.as_void_ptr(),
            src_res.as_void_ptr(),
        )
    };
    assert_eq!(unsafe { cmd_close(cl.as_void_ptr()) }, S_OK);

    // Every subresource (2 mips x 2 layers = 4) of `src_dual` was synced storage -> depth before copy.
    assert_eq!(host.tex_to_buf.lock().unwrap().len(), 4);
    assert_eq!(host.buf_to_tex.lock().unwrap().len(), 4);
    assert!(
        src_dual
            .coherence
            .lock()
            .unwrap()
            .iter()
            .all(|e| e.depth_plane.dirty == DirtyState::Clean)
    );
    // Primary depth+stencil copy covered both mips and both layers.
    let copies = host.texture_copies.lock().unwrap().clone();
    assert_eq!(copies.len(), 2);
    assert_eq!(copies[0].extent, Extent3::new(8, 8, 1));
    assert_eq!(copies[1].extent, Extent3::new(4, 4, 1));
    assert!(
        copies
            .iter()
            .all(|c| c.src.subresource.aspect == TextureAspect::DepthStencil
                && c.src.subresource.layer_count == 2)
    );
    // Every subresource of `dst_dual` is marked DepthDirty on both depth and stencil planes.
    assert!(dst_dual.coherence.lock().unwrap().iter().all(|e| {
        e.depth_plane.dirty == DirtyState::DepthDirty
            && e.stencil_plane.dirty == DirtyState::DepthDirty
    }));
}

// -------------------------------------------------------------------------
// (c) CopyTextureRegion tex <-> buf with DstX/Y/Z, src_box, BC pitches & partial blocks
// -------------------------------------------------------------------------

#[test]
fn copy_texture_region_tex_to_buf_and_buf_to_tex_offsets_bc_pitches_partial_blocks_and_empty_box() {
    let host = Arc::new(MockCaptureHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let (alloc, cl) = create_direct_cmdlist(&dev);

    // 1. 3D RGBA8 texture (8x8x4) -> buffer with non-zero DstX/DstY/DstZ and sub-box.
    let tex3d = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        8,
        8,
        4,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    // Footprint: 8x8x4, row_pitch=256 -> slice_pitch = 256 * 8 = 2048, total 8192 bytes.
    let rb_buf = create_committed_buffer(
        &dev,
        16_384,
        D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let dst_fp = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(
        rb_buf,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            offset: 512,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            width: 8,
            height: 8,
            depth: 4,
            row_pitch: 256,
        },
    );
    let src_3d = D3D12_TEXTURE_COPY_LOCATION::subresource(tex3d, 0);
    let sub_box = D3D12_BOX {
        left: 1,
        top: 2,
        front: 1,
        right: 5,
        bottom: 6,
        back: 3,
    };
    host.clear_logs();
    // DstX=2, DstY=3, DstZ=1 -> offset = 512 + 1*2048 + 3*256 + 2*4 = 3336.
    unsafe { cmd_copy_texture_region(cl, &dst_fp, 2, 3, 1, &src_3d, &sub_box) };
    let t2b = host.tex_to_buf.lock().unwrap().clone();
    assert_eq!(t2b.len(), 1);
    assert_eq!(t2b[0].buffer, buffer_id_of(rb_buf));
    assert_eq!(t2b[0].buffer_offset, 512 + 2048 + 3 * 256 + 2 * 4);
    assert_eq!(t2b[0].row_pitch, 256);
    assert_eq!(t2b[0].slice_pitch, 2048);
    assert_eq!(t2b[0].texture.offset, Offset3::new(1, 2, 1));
    assert_eq!(t2b[0].extent, Extent3::new(4, 4, 2));

    // 2. 3D BC1 texture (8x8x3) -> buffer: slice_pitch MUST be 2 block rows (512), NOT 8 rows (2048).
    let bc1_3d = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        8,
        8,
        3,
        1,
        DXGI_FORMAT_BC1_UNORM,
        1,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    // Tight buffer sized for 3 slices * 512 = 1536 bytes (would fail MockHost if slice_pitch were 2048!).
    let tight_bc_buf = create_committed_buffer(
        &dev,
        1536,
        D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let dst_bc3d_fp = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(
        tight_bc_buf,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            offset: 0,
            format: DXGI_FORMAT_BC1_UNORM,
            width: 8,
            height: 8,
            depth: 3,
            row_pitch: 256,
        },
    );
    let src_bc3d = D3D12_TEXTURE_COPY_LOCATION::subresource(bc1_3d, 0);
    host.clear_logs();
    unsafe { cmd_copy_texture_region(cl, &dst_bc3d_fp, 0, 0, 0, &src_bc3d, std::ptr::null()) };
    let bc3d_copies = host.tex_to_buf.lock().unwrap().clone();
    assert_eq!(bc3d_copies.len(), 1);
    assert_eq!(bc3d_copies[0].slice_pitch, 512);
    assert_eq!(bc3d_copies[0].extent, Extent3::new(8, 8, 3));

    // Non-zero block-aligned DstX=4, DstY=4, DstZ=1 with 4x4x1 sub-box on BC1 (8 bytes/block):
    // offset = 0 + 1*512 + (4/4)*256 + (4/4)*8 = 776.
    let bc_box = D3D12_BOX {
        left: 0,
        top: 0,
        front: 0,
        right: 4,
        bottom: 4,
        back: 1,
    };
    host.clear_logs();
    unsafe { cmd_copy_texture_region(cl, &dst_bc3d_fp, 4, 4, 1, &src_bc3d, &bc_box) };
    let bc_off_copies = host.tex_to_buf.lock().unwrap().clone();
    assert_eq!(bc_off_copies.len(), 1);
    assert_eq!(bc_off_copies[0].buffer_offset, 512 + 256 + 8);
    assert_eq!(bc_off_copies[0].slice_pitch, 512);

    // 3. Partial blocks at small mips / non-multiple-of-4 BC1 texture (6x6, 3 mips: 6x6, 3x3, 1x1).
    let bc1_6x6 = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        6,
        6,
        1,
        3,
        DXGI_FORMAT_BC1_UNORM,
        1,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    let up_bc_buf = create_committed_buffer(
        &dev,
        2048,
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    // D3D12 GetCopyableFootprints rounds 3x3 mip 1 to width=4, height=4; block-aligned src_box
    // on mip 0 edge is (4,4,0)..(8,8,1) which must clamp to extent (2,2,1).
    let src_bc_m0 = D3D12_TEXTURE_COPY_LOCATION::subresource(bc1_6x6, 0);
    let src_bc_m1 = D3D12_TEXTURE_COPY_LOCATION::subresource(bc1_6x6, 1);
    let edge_box = D3D12_BOX {
        left: 4,
        top: 4,
        front: 0,
        right: 8,
        bottom: 8,
        back: 1,
    };
    let dst_m0_fp = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(
        rb_buf,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            offset: 0,
            format: DXGI_FORMAT_BC1_UNORM,
            width: 8,
            height: 8,
            depth: 1,
            row_pitch: 256,
        },
    );
    let dst_m1_fp = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(
        rb_buf,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            offset: 0,
            format: DXGI_FORMAT_BC1_UNORM,
            width: 4,
            height: 4,
            depth: 1,
            row_pitch: 256,
        },
    );
    host.clear_logs();
    unsafe {
        cmd_copy_texture_region(cl, &dst_m0_fp, 4, 4, 0, &src_bc_m0, &edge_box);
        cmd_copy_texture_region(cl, &dst_m1_fp, 0, 0, 0, &src_bc_m1, std::ptr::null());
    }
    let partial_copies = host.tex_to_buf.lock().unwrap().clone();
    assert_eq!(partial_copies.len(), 2);
    assert_eq!(partial_copies[0].texture.offset, Offset3::new(4, 4, 0));
    assert_eq!(partial_copies[0].extent, Extent3::new(2, 2, 1));
    assert_eq!(partial_copies[0].buffer_offset, 256 + 8);
    assert_eq!(partial_copies[1].texture.subresource.base_mip, 1);
    assert_eq!(partial_copies[1].extent, Extent3::new(3, 3, 1));
    assert_eq!(partial_copies[1].slice_pitch, 256);

    // 4. Buf -> Tex with non-zero src_box origin on BC1 and clamped edge block on 6x6 mip 0.
    let src_up_fp = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(
        up_bc_buf,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            offset: 64,
            format: DXGI_FORMAT_BC1_UNORM,
            width: 8,
            height: 8,
            depth: 1,
            row_pitch: 256,
        },
    );
    let dst_bc_m0 = D3D12_TEXTURE_COPY_LOCATION::subresource(bc1_6x6, 0);
    host.clear_logs();
    unsafe { cmd_copy_texture_region(cl, &dst_bc_m0, 4, 4, 0, &src_up_fp, &edge_box) };
    let b2t = host.buf_to_tex.lock().unwrap().clone();
    assert_eq!(b2t.len(), 1);
    assert_eq!(b2t[0].buffer_offset, 64 + 256 + 8);
    assert_eq!(b2t[0].texture.offset, Offset3::new(4, 4, 0));
    assert_eq!(b2t[0].extent, Extent3::new(2, 2, 1));

    // 5. Empty src_box (front >= back or left >= right) is a clean no-op.
    let empty_z = D3D12_BOX {
        left: 0,
        top: 0,
        front: 1,
        right: 4,
        bottom: 4,
        back: 1,
    };
    host.clear_logs();
    unsafe { cmd_copy_texture_region(cl, &dst_fp, 0, 0, 0, &src_3d, &empty_z) };
    assert!(host.tex_to_buf.lock().unwrap().is_empty());

    assert_eq!(unsafe { cmd_close(cl) }, S_OK);
    unsafe {
        for p in [
            cl,
            alloc,
            up_bc_buf,
            bc1_6x6,
            tight_bc_buf,
            bc1_3d,
            rb_buf,
            tex3d,
        ] {
            com_release(p);
        }
    }
}

#[test]
fn copy_texture_region_of_one_slice_records_the_same_copy_as_a_plain_one() {
    let host = Arc::new(MockCaptureHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let (alloc, cl) = create_direct_cmdlist(&dev);
    let tex = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        16,
        16,
        1,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    let buf = create_committed_buffer(
        &dev,
        16_384,
        D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // A footprint larger than the subresource in both directions.
    let fp = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(
        buf,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            offset: 512,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            width: 32,
            height: 32,
            depth: 1,
            row_pitch: 256,
        },
    );
    let src = D3D12_TEXTURE_COPY_LOCATION::subresource(tex, 0);
    let part = D3D12_BOX {
        left: 0,
        top: 0,
        front: 0,
        right: 4,
        bottom: 4,
        back: 1,
    };
    host.clear_logs();
    unsafe {
        cmd_copy_texture_region(cl, &fp, 0, 0, 0, &src, &part);
        cmd_copy_texture_region(cl, &fp, 0, 0, 0, &src, std::ptr::null());
    }
    let copies = host.tex_to_buf.lock().unwrap().clone();
    assert_eq!(copies.len(), 2);
    for (copy, side) in copies.iter().zip([4u32, 16]) {
        assert_eq!(copy.buffer_offset, 512);
        assert_eq!(copy.row_pitch, 256);
        // One slice: the pitch is that of the rows copied, not of the footprint.
        assert_eq!(copy.slice_pitch, 256 * side);
        assert_eq!(copy.extent, Extent3::new(side, side, 1));
    }

    assert_eq!(unsafe { cmd_close(cl) }, S_OK);
    unsafe {
        for p in [cl, alloc, buf, tex] {
            com_release(p);
        }
    }
}

#[test]
fn copy_texture_region_depth_stencil_planes_to_buffer_with_nonzero_dst_offsets() {
    let host = Arc::new(MockCaptureHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let (alloc, cl) = create_direct_cmdlist(&dev);

    // 2 mips * 1 layer: plane 0 (depth) = subresources 0..2, plane 1 (stencil) = subresources 2..4.
    let ds_tex = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        8,
        8,
        1,
        2,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    let rb_buf = create_committed_buffer(
        &dev,
        4096,
        D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );

    // Depth plane (subresource 1 = mip 1, 4x4) copied into 8x8 footprint at DstX=2, DstY=1:
    // unit = 4 bytes -> offset = 256 + 1*256 + 2*4 = 520.
    let depth_fp = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(
        rb_buf,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            offset: 256,
            format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            width: 8,
            height: 8,
            depth: 1,
            row_pitch: 256,
        },
    );
    let src_depth_m1 = D3D12_TEXTURE_COPY_LOCATION::subresource(ds_tex, 1);

    // Stencil plane (subresource 3 = plane 1, mip 1, 4x4) copied into 8x8 footprint at DstX=4, DstY=2:
    // unit = 1 byte (4-byte aligned buffer offset per Gantry depth/stencil rule) -> offset = 1024 + 2*256 + 4 = 1540.
    let stencil_fp = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(
        rb_buf,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            offset: 1024,
            format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            width: 8,
            height: 8,
            depth: 1,
            row_pitch: 256,
        },
    );
    let src_stencil_m1 = D3D12_TEXTURE_COPY_LOCATION::subresource(ds_tex, 3);

    host.clear_logs();
    unsafe {
        cmd_copy_texture_region(cl, &depth_fp, 2, 1, 0, &src_depth_m1, std::ptr::null());
        cmd_copy_texture_region(cl, &stencil_fp, 4, 2, 0, &src_stencil_m1, std::ptr::null());
    }
    assert_eq!(unsafe { cmd_close(cl) }, S_OK);

    let copies = host.tex_to_buf.lock().unwrap().clone();
    assert_eq!(copies.len(), 2);
    assert_eq!(copies[0].texture.subresource.aspect, TextureAspect::Depth);
    assert_eq!(copies[0].texture.subresource.base_mip, 1);
    assert_eq!(copies[0].buffer_offset, 256 + 256 + 8);
    assert_eq!(copies[0].extent, Extent3::new(4, 4, 1));
    assert_eq!(copies[1].texture.subresource.aspect, TextureAspect::Stencil);
    assert_eq!(copies[1].texture.subresource.base_mip, 1);
    assert_eq!(copies[1].buffer_offset, 1024 + 512 + 4);
    assert_eq!(copies[1].extent, Extent3::new(4, 4, 1));

    unsafe {
        for p in [cl, alloc, rb_buf, ds_tex] {
            com_release(p);
        }
    }
}

#[test]
fn resolve_subresource_nonzero_mip_slice_and_dual_depth_uav_coherence() {
    // 1. Hardware MSAA resolve (4 -> 1) on non-zero src slice and non-zero dst mip/slice.
    let host = Arc::new(MockCaptureHost::new().with_transfer_clears_and_resolve());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let (alloc, cl) = create_direct_cmdlist(&dev);

    let msaa_src = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        8,
        8,
        2,
        1,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        4,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let dst_mip = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        16,
        16,
        2,
        2,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COMMON,
    );

    host.clear_logs();
    // src subresource 1 = (mip 0, layer 1); dst subresource 3 = (mip 1, layer 1), both 8x8.
    unsafe { cmd_resolve_subresource(cl, dst_mip, 3, msaa_src, 1, DXGI_FORMAT_R8G8B8A8_UNORM) };
    assert_eq!(unsafe { cmd_close(cl) }, S_OK);
    let resolves = host.resolves.lock().unwrap().clone();
    assert_eq!(resolves.len(), 1);
    assert_eq!(resolves[0].src.subresource.base_mip, 0);
    assert_eq!(resolves[0].src.subresource.base_layer, 1);
    assert_eq!(resolves[0].dst.subresource.base_mip, 1);
    assert_eq!(resolves[0].dst.subresource.base_layer, 1);
    assert_eq!(resolves[0].extent, Extent3::new(8, 8, 1));

    unsafe {
        for p in [cl, alloc, dst_mip, msaa_src] {
            com_release(p);
        }
    }

    // 2. Single-sample 1 -> 1 ResolveSubresource on a DualDepthUav texture syncs src and marks dst dirty.
    //    Uses D32FloatS8Uint so `sync_dual_range_storage_to_depth` exercises the staged copy path
    //    (`copy_texture_to_buffer` + `copy_buffer_to_texture`), which `MockHost` accepts across
    //    color/depth aspects.
    let host2 = Arc::new(MockCaptureHost::new());
    let host2_dyn: Arc<dyn HostGpu> = host2.clone();
    let tracker = UploadTracker::default();
    let dual_reg: Arc<DualDepthUavRegistry> = Arc::new(RwLock::new(HashMap::new()));

    let make_dual = |state: ResourceState| {
        let tex_id = host2_dyn
            .create_texture(
                &TextureDesc::texture_2d(
                    16,
                    16,
                    Format::D32FloatS8Uint,
                    TextureUsage {
                        depth_stencil: true,
                        copy_source: true,
                        copy_dest: true,
                        ..TextureUsage::NONE
                    },
                )
                .with_mips(2)
                .with_layers(2)
                .starting_in(state),
            )
            .expect("depth tex");
        let dual = Arc::new(DualDepthUavState::new(
            tex_id,
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            Format::D32FloatS8Uint,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            16,
            16,
            2,
            2,
            state,
        ));
        let rd = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 16,
            height: 16,
            depth_or_array_size: 2,
            mip_levels: 2,
            format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        };
        let res = new_resource_with_dual_depth_uav(
            Arc::clone(&host2_dyn),
            ResourceHandle::Texture {
                id: tex_id,
                format: Format::D32FloatS8Uint,
            },
            rd,
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            0,
            &tracker,
            Arc::clone(&dual),
            Box::new(|| {}),
        );
        dual_reg.write().unwrap().insert(tex_id, Arc::clone(&dual));
        (res, dual)
    };

    let (src_d, src_dual) = make_dual(ResourceState::CopySource);
    let (dst_d, dst_dual) = make_dual(ResourceState::CopyDest);
    src_dual
        .ensure_storage(&*host2_dyn, Format::R32Float)
        .expect("storage");
    // Mark mip 1, layer 1 (index 3) StorageDirty on src_dual.
    src_dual.coherence.lock().unwrap()[3].depth_plane.dirty = DirtyState::StorageDirty;

    let cl2 = new_xbox_command_list(
        Arc::clone(&host2_dyn),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::clone(&dual_reg),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    unsafe {
        cmd_resolve_subresource(
            cl2.as_void_ptr(),
            dst_d.as_void_ptr(),
            3,
            src_d.as_void_ptr(),
            3,
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        );
    }
    assert_eq!(unsafe { cmd_close(cl2.as_void_ptr()) }, S_OK);
    assert_eq!(
        src_dual.coherence.lock().unwrap()[3].depth_plane.dirty,
        DirtyState::Clean
    );
    assert_eq!(
        dst_dual.coherence.lock().unwrap()[3].depth_plane.dirty,
        DirtyState::DepthDirty
    );
    assert_eq!(
        dst_dual.coherence.lock().unwrap()[3].stencil_plane.dirty,
        DirtyState::DepthDirty
    );
    // 1 staged sync copy (storage -> staging -> depth for mip 1, layer 1) + 1 resolve texture copy.
    assert_eq!(host2.tex_to_buf.lock().unwrap().len(), 1);
    assert_eq!(host2.buf_to_tex.lock().unwrap().len(), 1);
    let copies = host2.texture_copies.lock().unwrap().clone();
    assert_eq!(copies.len(), 1);
    assert_eq!(
        copies[0].src.subresource.aspect,
        TextureAspect::DepthStencil
    );
    assert_eq!(copies[0].src.subresource.base_mip, 1);
    assert_eq!(copies[0].src.subresource.base_layer, 1);
    assert_eq!(copies[0].extent, Extent3::new(8, 8, 1));
}

#[test]
fn clear_rtv_handles_partial_clipped_outside_empty_full_covering_and_mip_rects() {
    let partial_clears = copy_path_counts()[CopyPath::ClearPartialRects as usize];
    let host = Arc::new(MockCaptureHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let (alloc, cl) = create_direct_cmdlist(&dev);

    // 16x16 with 3 mips -> mip 0 is 16x16, mip 2 is 4x4.
    let rt_tex = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        16,
        16,
        1,
        3,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
    );
    let rtv_heap = create_heap_com(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    );
    let rtv_mip0 = heap_cpu_at(rtv_heap, 0);
    let rtv_mip2 = heap_cpu_at(rtv_heap, 1);
    let desc_mip0 = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    let desc_mip2 = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: 4,
        mip_slice: 2,
        plane_slice: 0,
    };
    unsafe {
        ((*dev.vtbl).create_render_target_view)(dev.as_void_ptr(), rt_tex, &desc_mip0, rtv_mip0);
        ((*dev.vtbl).create_render_target_view)(dev.as_void_ptr(), rt_tex, &desc_mip2, rtv_mip2);
    }

    let color = [0.1f32, 0.2, 0.3, 1.0];

    // 1. Rectangles completely outside view and empty/inverted rectangles -> complete no-op.
    let empty_and_outside = [
        D3D12_RECT {
            left: 16,
            top: 0,
            right: 24,
            bottom: 8,
        },
        D3D12_RECT {
            left: -8,
            top: -4,
            right: 0,
            bottom: 4,
        },
        D3D12_RECT {
            left: 4,
            top: 4,
            right: 4,
            bottom: 8,
        },
        D3D12_RECT {
            left: 6,
            top: 2,
            right: 2,
            bottom: 8,
        },
    ];
    host.clear_logs();
    unsafe {
        cmd_clear_render_target_view(
            cl,
            rtv_mip0,
            &color,
            empty_and_outside.len() as u32,
            empty_and_outside.as_ptr(),
        );
    }
    assert!(host.rt_clears.lock().unwrap().is_empty());
    assert!(host.render_passes.lock().unwrap().is_empty());

    // 2. Partial rects (one extending outside left/top, one inside) -> clipped render passes.
    let partial = [
        D3D12_RECT {
            left: -4,
            top: -2,
            right: 6,
            bottom: 5,
        },
        D3D12_RECT {
            left: 10,
            top: 10,
            right: 20,
            bottom: 18,
        },
    ];
    host.clear_logs();
    unsafe {
        cmd_clear_render_target_view(cl, rtv_mip0, &color, partial.len() as u32, partial.as_ptr());
    }
    assert!(host.rt_clears.lock().unwrap().is_empty());
    let passes = host.render_passes.lock().unwrap().clone();
    assert_eq!(passes.len(), 2);
    assert_eq!(passes[0].2, Some(Rect::new(0, 0, 6, 5)));
    assert_eq!(passes[0].0[0].load, LoadOp::Clear);
    assert_eq!(passes[0].0[0].store, StoreOp::Store);
    assert_eq!(passes[0].0[0].clear, color);
    assert_eq!(passes[1].2, Some(Rect::new(10, 10, 6, 6)));
    assert_eq!(host.end_passes.load(Ordering::Relaxed), 2);

    // 3. Multi-rect tiling covering the full 16x16 view collapses to 1 full clear_render_target.
    let full_tiling = [
        D3D12_RECT {
            left: 0,
            top: 0,
            right: 8,
            bottom: 16,
        },
        D3D12_RECT {
            left: 8,
            top: 0,
            right: 16,
            bottom: 8,
        },
        D3D12_RECT {
            left: 8,
            top: 8,
            right: 16,
            bottom: 16,
        },
    ];
    host.clear_logs();
    unsafe {
        cmd_clear_render_target_view(
            cl,
            rtv_mip0,
            &color,
            full_tiling.len() as u32,
            full_tiling.as_ptr(),
        );
    }
    assert_eq!(host.rt_clears.lock().unwrap().len(), 1);
    assert!(host.render_passes.lock().unwrap().is_empty());

    // 4. Mip 2 (4x4): rect (2, 2, 12, 12) clips to (2, 2, 2, 2), and (0, 0, 4, 4) covers mip 2.
    let mip2_partial = D3D12_RECT {
        left: 2,
        top: 2,
        right: 12,
        bottom: 12,
    };
    host.clear_logs();
    unsafe { cmd_clear_render_target_view(cl, rtv_mip2, &color, 1, &mip2_partial) };
    assert!(host.rt_clears.lock().unwrap().is_empty());
    let mip2_passes = host.render_passes.lock().unwrap().clone();
    assert_eq!(mip2_passes.len(), 1);
    assert_eq!(mip2_passes[0].2, Some(Rect::new(2, 2, 2, 2)));

    let mip2_full = D3D12_RECT {
        left: 0,
        top: 0,
        right: 4,
        bottom: 4,
    };
    host.clear_logs();
    unsafe { cmd_clear_render_target_view(cl, rtv_mip2, &color, 1, &mip2_full) };
    assert_eq!(host.rt_clears.lock().unwrap().len(), 1);
    assert!(host.render_passes.lock().unwrap().is_empty());

    assert_eq!(unsafe { cmd_close(cl) }, S_OK);
    unsafe {
        com_release(cl);
        com_release(alloc);
        com_release(rtv_heap);
        com_release(rt_tex);
    }
    // Other tests clear too, so the count is at least what this one added.
    assert!(copy_path_counts()[CopyPath::ClearPartialRects as usize] > partial_clears);
}

#[test]
fn clear_dsv_handles_depth_stencil_planes_rects_empty_and_full_coverage() {
    let host = Arc::new(MockCaptureHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let (alloc, cl) = create_direct_cmdlist(&dev);

    let ds_tex = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        8,
        8,
        1,
        1,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    );
    let d32_tex = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        8,
        8,
        1,
        1,
        DXGI_FORMAT_D32_FLOAT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    );
    let dsv_heap = create_heap_com(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    );
    let dsv_ds = heap_cpu_at(dsv_heap, 0);
    let dsv_d32 = heap_cpu_at(dsv_heap, 1);
    let ds_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        format: DXGI_FORMAT_D24_UNORM_S8_UINT,
        view_dimension: D3D12_DSV_DIMENSION_TEXTURE2D,
        flags: 0,
        mip_slice: 0,
        ..Default::default()
    };
    let d32_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        format: DXGI_FORMAT_D32_FLOAT,
        view_dimension: D3D12_DSV_DIMENSION_TEXTURE2D,
        flags: 0,
        mip_slice: 0,
        ..Default::default()
    };
    unsafe {
        ((*dev.vtbl).create_depth_stencil_view)(dev.as_void_ptr(), ds_tex, &ds_desc, dsv_ds);
        ((*dev.vtbl).create_depth_stencil_view)(dev.as_void_ptr(), d32_tex, &d32_desc, dsv_d32);
    }

    // 1. Neither plane requested (flags == 0), or STENCIL only on D32_FLOAT -> no-op.
    host.clear_logs();
    unsafe {
        cmd_clear_depth_stencil_view(cl, dsv_ds, 0, 1.0, 0, 0, std::ptr::null());
        cmd_clear_depth_stencil_view(
            cl,
            dsv_d32,
            D3D12_CLEAR_FLAG_STENCIL,
            1.0,
            7,
            0,
            std::ptr::null(),
        );
    }
    assert!(host.ds_clears.lock().unwrap().is_empty());
    assert!(host.render_passes.lock().unwrap().is_empty());

    // 2. Partial rect with STENCIL only on D24S8 -> depth_load=Load, stencil_load=Clear.
    let rect = D3D12_RECT {
        left: 1,
        top: 2,
        right: 5,
        bottom: 6,
    };
    host.clear_logs();
    unsafe {
        cmd_clear_depth_stencil_view(cl, dsv_ds, D3D12_CLEAR_FLAG_STENCIL, 0.5, 0xAB, 1, &rect);
    }
    let passes = host.render_passes.lock().unwrap().clone();
    assert_eq!(passes.len(), 1);
    assert_eq!(passes[0].2, Some(Rect::new(1, 2, 4, 4)));
    let d_att = passes[0].1.expect("depth attachment");
    assert_eq!(d_att.depth_load, LoadOp::Load);
    assert_eq!(d_att.stencil_load, LoadOp::Clear);
    assert_eq!(d_att.clear_stencil, 0xAB);

    // 3. Full-view selective DEPTH-only clear on D24S8 when !selective_depth_stencil_clears ->
    //    uses render pass with depth_load=Clear, stencil_load=Load, area=None.
    host.clear_logs();
    unsafe {
        cmd_clear_depth_stencil_view(
            cl,
            dsv_ds,
            D3D12_CLEAR_FLAG_DEPTH,
            0.75,
            0,
            0,
            std::ptr::null(),
        );
    }
    assert!(host.ds_clears.lock().unwrap().is_empty());
    let sel_passes = host.render_passes.lock().unwrap().clone();
    assert_eq!(sel_passes.len(), 1);
    assert_eq!(sel_passes[0].2, None);
    let sel_att = sel_passes[0].1.expect("depth attachment");
    assert_eq!(sel_att.depth_load, LoadOp::Clear);
    assert_eq!(sel_att.stencil_load, LoadOp::Load);
    assert_eq!(sel_att.clear_depth, 0.75);

    // 4. Oversized full-covering rect with DEPTH|STENCIL -> collapses to clear_depth_stencil.
    let oversized = D3D12_RECT {
        left: -2,
        top: -2,
        right: 16,
        bottom: 16,
    };
    host.clear_logs();
    unsafe {
        cmd_clear_depth_stencil_view(
            cl,
            dsv_ds,
            D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
            1.0,
            3,
            1,
            &oversized,
        );
    }
    assert_eq!(host.ds_clears.lock().unwrap().len(), 1);
    assert!(host.render_passes.lock().unwrap().is_empty());

    assert_eq!(unsafe { cmd_close(cl) }, S_OK);
    unsafe {
        com_release(cl);
        com_release(alloc);
        com_release(dsv_heap);
        com_release(d32_tex);
        com_release(ds_tex);
    }
}

#[test]
fn clear_dsv_selective_feature_uses_clear_depth_stencil_planes_for_full_cover() {
    let host = Arc::new(MockCaptureHost::new().with_selective_depth_stencil_clears());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let (alloc, cl) = create_direct_cmdlist(&dev);
    let ds_tex = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        8,
        8,
        1,
        1,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    );
    let dsv_heap = create_heap_com(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    );
    let dsv_cpu = heap_cpu_at(dsv_heap, 0);
    let ds_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        format: DXGI_FORMAT_D24_UNORM_S8_UINT,
        view_dimension: D3D12_DSV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    unsafe {
        ((*dev.vtbl).create_depth_stencil_view)(dev.as_void_ptr(), ds_tex, &ds_desc, dsv_cpu);
    }

    let full = D3D12_RECT {
        left: 0,
        top: 0,
        right: 8,
        bottom: 8,
    };
    unsafe {
        cmd_clear_depth_stencil_view(cl, dsv_cpu, D3D12_CLEAR_FLAG_STENCIL, 1.0, 9, 1, &full);
    }
    assert_eq!(host.ds_plane_clears.lock().unwrap().len(), 1);
    assert_eq!(host.ds_plane_clears.lock().unwrap()[0].1, None);
    assert_eq!(host.ds_plane_clears.lock().unwrap()[0].2, Some(9));
    assert!(host.render_passes.lock().unwrap().is_empty());

    assert_eq!(unsafe { cmd_close(cl) }, S_OK);
    unsafe {
        com_release(cl);
        com_release(alloc);
        com_release(dsv_heap);
        com_release(ds_tex);
    }
}

#[test]
fn clear_uav_textures_support_mips_rects_arrays_3d_and_12b_texel_pitch() {
    let host = Arc::new(MockCaptureHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dp = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };
    let (alloc, cl) = create_direct_cmdlist(&dev);
    let cl_vt = unsafe { &*(*(cl as *const ID3D12GraphicsCommandList)).vtbl };

    let heap = create_heap_com(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let gpu = heap_gpu_at(heap, 0);

    // 0: 2D array 16x16, 2 mips, 3 layers -> UAV at mip 1 (8x8), layers 1..3 (count=2).
    let tex2d_arr = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        16,
        16,
        3,
        2,
        DXGI_FORMAT_R32_UINT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    let uav_2d_arr = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32_UINT,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        first_element_or_mip: 1u64 | (1u64 << 32),
        num_elements_or_plane: 2,
        structure_byte_stride: 0,
    };

    // 1: 1D array 16, 2 mips, 2 layers -> UAV at mip 1 (8x1), layers 0..2.
    let tex1d_arr = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        16,
        1,
        2,
        2,
        DXGI_FORMAT_R32_UINT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    let uav_1d_arr = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32_UINT,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
        first_element_or_mip: 1u64,
        num_elements_or_plane: 2,
        structure_byte_stride: 0,
    };

    // 2: 3D texture 8x8x4, 2 mips -> UAV at mip 1 (4x4x2), full W.
    let tex3d = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        8,
        8,
        4,
        2,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    let uav_3d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
        first_element_or_mip: 1u64,
        num_elements_or_plane: u32::MAX,
        structure_byte_stride: 0,
    };

    // 3: 2D R32G32B32_FLOAT (12 bytes/pixel -> row_pitch must be multiple of lcm(256, 12) = 768).
    let tex_rgb32f = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        4,
        4,
        1,
        1,
        DXGI_FORMAT_R32G32B32_FLOAT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    let uav_rgb32f = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32G32B32_FLOAT,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        first_element_or_mip: 0,
        num_elements_or_plane: 0,
        structure_byte_stride: 0,
    };

    unsafe {
        (dvt.create_unordered_access_view)(
            dp,
            tex2d_arr,
            std::ptr::null_mut(),
            &uav_2d_arr,
            heap_cpu_at(heap, 0),
        );
        (dvt.create_unordered_access_view)(
            dp,
            tex1d_arr,
            std::ptr::null_mut(),
            &uav_1d_arr,
            heap_cpu_at(heap, 1),
        );
        (dvt.create_unordered_access_view)(
            dp,
            tex3d,
            std::ptr::null_mut(),
            &uav_3d,
            heap_cpu_at(heap, 2),
        );
        (dvt.create_unordered_access_view)(
            dp,
            tex_rgb32f,
            std::ptr::null_mut(),
            &uav_rgb32f,
            heap_cpu_at(heap, 3),
        );
    }

    let uval = [42u32, 0, 0, 0];
    let fval = [1.0f32, 2.0, 3.0, 4.0];

    // 2D array mip 1 with rect (2, 1, 6, 5) -> 2 copies (layers 1 and 2), shared staging buffer.
    let rect = D3D12_RECT {
        left: 2,
        top: 1,
        right: 6,
        bottom: 5,
    };
    host.clear_logs();
    unsafe {
        (cl_vt.clear_unordered_access_view_uint)(
            cl,
            gpu,
            heap_cpu_at(heap, 0),
            tex2d_arr,
            &uval,
            1,
            &rect,
        );
    }
    let arr_copies = host.buf_to_tex.lock().unwrap().clone();
    assert_eq!(arr_copies.len(), 2);
    assert_eq!(arr_copies[0].buffer, arr_copies[1].buffer);
    assert_eq!(arr_copies[0].texture.subresource.base_mip, 1);
    assert_eq!(arr_copies[0].texture.subresource.base_layer, 1);
    assert_eq!(arr_copies[1].texture.subresource.base_layer, 2);
    assert_eq!(arr_copies[0].texture.offset, Offset3::new(2, 1, 0));
    assert_eq!(arr_copies[0].extent, Extent3::new(4, 4, 1));

    // 1D array mip 1 with rect (1, 0, 5, 1) -> 2 copies (layers 0 and 1), extent (4, 1, 1).
    let rect_1d = D3D12_RECT {
        left: 1,
        top: 0,
        right: 5,
        bottom: 1,
    };
    host.clear_logs();
    unsafe {
        (cl_vt.clear_unordered_access_view_uint)(
            cl,
            gpu,
            heap_cpu_at(heap, 1),
            tex1d_arr,
            &uval,
            1,
            &rect_1d,
        );
    }
    let copies_1d = host.buf_to_tex.lock().unwrap().clone();
    assert_eq!(copies_1d.len(), 2);
    assert_eq!(copies_1d[0].texture.subresource.base_mip, 1);
    assert_eq!(copies_1d[0].texture.subresource.base_layer, 0);
    assert_eq!(copies_1d[1].texture.subresource.base_layer, 1);
    assert_eq!(copies_1d[0].texture.offset, Offset3::new(1, 0, 0));
    assert_eq!(copies_1d[0].extent, Extent3::new(4, 1, 1));

    // 3D mip 1 (4x4x2) with rect (1, 1, 3, 4) -> 2 copies (z=0 and z=1), shared staging buffer.
    let rect_3d = D3D12_RECT {
        left: 1,
        top: 1,
        right: 3,
        bottom: 4,
    };
    host.clear_logs();
    unsafe {
        (cl_vt.clear_unordered_access_view_float)(
            cl,
            gpu,
            heap_cpu_at(heap, 2),
            tex3d,
            &fval,
            1,
            &rect_3d,
        );
    }
    let copies_3d = host.buf_to_tex.lock().unwrap().clone();
    assert_eq!(copies_3d.len(), 2);
    assert_eq!(copies_3d[0].buffer, copies_3d[1].buffer);
    assert_eq!(copies_3d[0].texture.subresource.base_mip, 1);
    assert_eq!(copies_3d[0].texture.offset, Offset3::new(1, 1, 0));
    assert_eq!(copies_3d[1].texture.offset, Offset3::new(1, 1, 1));
    assert_eq!(copies_3d[0].extent, Extent3::new(2, 3, 1));

    // R32G32B32_FLOAT (12B/texel) passes MockHost with row_pitch == 768 (multiple of 256 and 12).
    host.clear_logs();
    unsafe {
        (cl_vt.clear_unordered_access_view_float)(
            cl,
            gpu,
            heap_cpu_at(heap, 3),
            tex_rgb32f,
            &fval,
            0,
            std::ptr::null(),
        );
    }
    let rgb_copies = host.buf_to_tex.lock().unwrap().clone();
    assert_eq!(rgb_copies.len(), 1);
    assert_eq!(rgb_copies[0].row_pitch, 768);

    assert_eq!(unsafe { cmd_close(cl) }, S_OK);
    unsafe {
        for p in [cl, alloc, tex_rgb32f, tex3d, tex1d_arr, tex2d_arr, heap] {
            com_release(p);
        }
    }
}

#[test]
fn clear_uav_full_covering_rects_use_zero_staging_fast_path_when_enabled() {
    let host = Arc::new(MockCaptureHost::new().with_transfer_clears_and_resolve());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dp = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };
    let (alloc, cl) = create_direct_cmdlist(&dev);
    let cl_vt = unsafe { &*(*(cl as *const ID3D12GraphicsCommandList)).vtbl };

    let heap = create_heap_com(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let tex = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        8,
        8,
        1,
        2,
        DXGI_FORMAT_R32_UINT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32_UINT,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        first_element_or_mip: 1,
        num_elements_or_plane: 0,
        structure_byte_stride: 0,
    };
    unsafe {
        (dvt.create_unordered_access_view)(
            dp,
            tex,
            std::ptr::null_mut(),
            &uav,
            heap_cpu_at(heap, 0),
        );
    }

    // Mip 1 is 4x4; two halves cover everything -> zero-staging `clear_color_texture` fast path!
    let halves = [
        D3D12_RECT {
            left: 0,
            top: 0,
            right: 2,
            bottom: 4,
        },
        D3D12_RECT {
            left: 2,
            top: 0,
            right: 4,
            bottom: 4,
        },
    ];
    let val = [7u32, 0, 0, 0];
    host.clear_logs();
    unsafe {
        (cl_vt.clear_unordered_access_view_uint)(
            cl,
            heap_gpu_at(heap, 0),
            heap_cpu_at(heap, 0),
            tex,
            &val,
            halves.len() as u32,
            halves.as_ptr(),
        );
    }
    assert_eq!(host.color_tex_clears.lock().unwrap().len(), 1);
    assert_eq!(host.color_tex_clears.lock().unwrap()[0].1.base_mip, 1);
    assert!(host.buf_to_tex.lock().unwrap().is_empty());

    assert_eq!(unsafe { cmd_close(cl) }, S_OK);
    unsafe {
        for p in [cl, alloc, tex, heap] {
            com_release(p);
        }
    }
}

#[test]
fn om_set_render_targets_drops_trailing_null_slots_and_ignores_a_hole() {
    let host = Arc::new(MockCaptureHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let (alloc, cl) = create_direct_cmdlist(&dev);
    let target = || {
        create_committed_texture(
            &dev,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            8,
            8,
            1,
            1,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            1,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        )
    };
    let rt0 = target();
    let rt2 = target();
    let rtv_heap = create_heap_com(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        3,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    );
    let handles = [0, 1, 2].map(|slot| heap_cpu_at(rtv_heap, slot));
    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    for (resource, handle) in [rt0, std::ptr::null_mut(), rt2].into_iter().zip(handles) {
        unsafe {
            ((*dev.vtbl).create_render_target_view)(dev.as_void_ptr(), resource, &rtv_desc, handle);
        }
    }
    let cl_obj = unsafe { ID3D12GraphicsCommandList::from_raw(cl) }.unwrap();
    let bound = || cl_obj.state.recording.lock().unwrap().bound_rtvs.len();

    // [rt0, null]: the trailing null binds nothing.
    unsafe { cmd_om_set_render_targets(cl, 2, handles.as_ptr(), 0, std::ptr::null()) };
    assert_eq!(bound(), 1);

    // [rt0, null, rt2]: the call is ignored and counted, and the list stays usable.
    let before = snapshot_thread_milestones();
    unsafe { cmd_om_set_render_targets(cl, 3, handles.as_ptr(), 0, std::ptr::null()) };
    assert_eq!(bound(), 1);
    let delta = snapshot_thread_milestones().saturating_sub(before);
    assert_eq!(delta.sparse_render_target_unsupported, 1);
    assert_eq!(unsafe { cmd_close(cl) }, S_OK);

    unsafe {
        for p in [cl, alloc, rtv_heap, rt2, rt0] {
            com_release(p);
        }
    }
}

#[test]
fn ia_set_vertex_buffers_null_and_zero_size_leave_bound_slots_and_count_them() {
    let host = Arc::new(MockCaptureHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let vb_buf = host_dyn
        .create_buffer(&BufferDesc::new(
            256,
            BufferUsage {
                vertex: true,
                ..BufferUsage::NONE
            },
        ))
        .expect("vb buf");
    let va = 0x4000_0000u64;
    buffer_addrs.insert(va, 256, vb_buf);

    let cl = new_command_list(
        Arc::clone(&host_dyn),
        Arc::new(DescriptorRegistry::default()),
        Arc::clone(&buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("direct cmdlist");
    let cl_ptr = cl.as_void_ptr();

    let v0 = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: va,
        size_in_bytes: 64,
        stride_in_bytes: 16,
    };
    let v_zero = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: 0,
        size_in_bytes: 0,
        stride_in_bytes: 0,
    };
    let v2 = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: va + 128,
        size_in_bytes: 64,
        stride_in_bytes: 16,
    };

    // 1. Mixed [v0, zero, v2] binds slots 0 and 2. Slot 1 held nothing, so nothing is counted.
    let before = snapshot_thread_milestones();
    let mixed = [v0, v_zero, v2];
    unsafe { cmd_ia_set_vertex_buffers(cl_ptr, 0, 3, mixed.as_ptr()) };
    assert_eq!(
        snapshot_thread_milestones()
            .saturating_sub(before)
            .ia_vertex_buffer_unbind_unsupported,
        0
    );
    let vb_calls = host.vb_calls.lock().unwrap().clone();
    assert_eq!(vb_calls.len(), 2);
    assert_eq!(vb_calls[0].1, 0);
    assert_eq!(vb_calls[0].2.len(), 1);
    assert_eq!(vb_calls[1].1, 2);
    assert_eq!(vb_calls[1].2.len(), 1);
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.vertex_buffers.len(), 2);
        assert!(rec.guest_vertex_buffers.contains_key(&0));
        assert!(!rec.guest_vertex_buffers.contains_key(&1));
        assert!(rec.guest_vertex_buffers.contains_key(&2));
    }

    // 2. A NULL `pViews` over bound slot 0 is counted, calls no host and changes nothing.
    host.clear_logs();
    let before_unbind = snapshot_thread_milestones();
    unsafe { cmd_ia_set_vertex_buffers(cl_ptr, 0, 1, std::ptr::null()) };
    // 3. A zero-size view over bound slot 2 is the same, whatever its address.
    let zero_nonzero_addr = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: va,
        size_in_bytes: 0,
        stride_in_bytes: 16,
    };
    unsafe { cmd_ia_set_vertex_buffers(cl_ptr, 2, 1, &zero_nonzero_addr) };
    assert_eq!(
        snapshot_thread_milestones()
            .saturating_sub(before_unbind)
            .ia_vertex_buffer_unbind_unsupported,
        2
    );
    assert!(host.vb_calls.lock().unwrap().is_empty());
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.vertex_buffers.len(), 2);
        assert!(rec.guest_vertex_buffers.contains_key(&0));
        assert!(rec.guest_vertex_buffers.contains_key(&2));
    }

    // 4. All-valid call emits a single host `set_vertex_buffers` call; overlapping rebind at slot 1
    //    replaces slot 1 cleanly, and neither shorter call drops slot 2 from the replayed state.
    host.clear_logs();
    let pair = [v0, v2];
    unsafe { cmd_ia_set_vertex_buffers(cl_ptr, 0, 2, pair.as_ptr()) };
    assert_eq!(host.vb_calls.lock().unwrap().len(), 1);
    assert_eq!(host.vb_calls.lock().unwrap()[0].2.len(), 2);
    let v1_new = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: va + 64,
        size_in_bytes: 32,
        stride_in_bytes: 8,
    };
    unsafe { cmd_ia_set_vertex_buffers(cl_ptr, 1, 1, &v1_new) };
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.vertex_buffers.len(), 1);
        assert_eq!(rec.vertex_buffers[0].0, 0);
        assert_eq!(rec.vertex_buffers[0].1.len(), 3);
        assert_eq!(rec.vertex_buffers[0].1[1].offset, 64);
        assert_eq!(rec.vertex_buffers[0].1[1].stride, 8);
    }

    assert_eq!(unsafe { cmd_close(cl_ptr) }, S_OK);
}

#[test]
fn copy_tiles_and_discard_resource_record_unsupported_counters_and_remain_noops() {
    let host = Arc::new(MockCaptureHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let (alloc, cl) = create_direct_cmdlist(&dev);
    let cl_vt = unsafe { &*(*(cl as *const ID3D12GraphicsCommandList)).vtbl };

    let before = snapshot_thread_milestones();
    let dummy_region = 0u64;
    unsafe {
        (cl_vt.copy_tiles)(
            cl,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            1,
        );
        (cl_vt.discard_resource)(cl, std::ptr::null_mut(), std::ptr::null());
        (cl_vt.discard_resource)(
            cl,
            std::ptr::null_mut(),
            &dummy_region as *const u64 as *const c_void,
        );
    }
    let delta = snapshot_thread_milestones().saturating_sub(before);
    assert_eq!(delta.copy_tiles_unsupported, 1);
    assert_eq!(delta.discard_resource_unsupported, 2);
    assert!(host.texture_copies.lock().unwrap().is_empty());
    assert_eq!(unsafe { cmd_close(cl) }, S_OK);

    let cl_obj = unsafe { ID3D12GraphicsCommandList::from_raw(cl) }.unwrap();
    let (ops, _, _) = cl_obj.state.snapshot_for_frame_inspect();
    assert!(!ops.iter().any(|op| matches!(op, ReplayOpRef::Draw(_))));

    unsafe {
        com_release(cl);
        com_release(alloc);
    }
}

#[test]
fn clear_dsv_with_rects_of_a_view_of_unknown_size_clears_nothing() {
    let host = Arc::new(MockCaptureHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let (alloc, cl) = create_direct_cmdlist(&dev);
    let depth = create_committed_texture(
        &dev,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        16,
        16,
        1,
        1,
        DXGI_FORMAT_D32_FLOAT,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    );
    let heap = create_heap_com(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    );
    let dsv = heap_cpu_at(heap, 0);
    let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        format: DXGI_FORMAT_D32_FLOAT,
        view_dimension: D3D12_DSV_DIMENSION_TEXTURE2D,
        flags: 0,
        mip_slice: 0,
        ..Default::default()
    };
    unsafe {
        ((*dev.vtbl).create_depth_stencil_view)(dev.as_void_ptr(), depth, &dsv_desc, dsv);
    }
    let rect = D3D12_RECT {
        left: 0,
        top: 0,
        right: 4,
        bottom: 4,
    };
    let dropped = copy_path_counts()[CopyPath::ClearSizeUnknown as usize];
    host.clear_logs();
    host.no_texture_desc.store(true, Ordering::Relaxed);
    unsafe {
        cmd_clear_depth_stencil_view(cl, dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, 1, &rect);
    }
    host.no_texture_desc.store(false, Ordering::Relaxed);
    assert!(host.ds_clears.lock().unwrap().is_empty());
    assert!(host.ds_plane_clears.lock().unwrap().is_empty());
    assert!(host.render_passes.lock().unwrap().is_empty());
    assert!(copy_path_counts()[CopyPath::ClearSizeUnknown as usize] > dropped);
    assert_eq!(unsafe { cmd_close(cl) }, S_OK);

    unsafe {
        for p in [cl, alloc, heap, depth] {
            com_release(p);
        }
    }
}
