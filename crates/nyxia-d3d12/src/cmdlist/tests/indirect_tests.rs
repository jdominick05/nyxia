//! Unit tests (mock-host) and Vulkan/Lavapipe end-to-end tests for
//! `ID3D12GraphicsCommandList::ExecuteIndirect`.

use crate::cmdlist::recording::BoundGraphicsPso;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host::context::{Context, validation_errors};
use gantry_host::vkhost::VkHost;
use gantry_host_api::command::{
    CommandListKind, DispatchArgs, DrawArgs, DrawIndexedArgs, IndexBufferView, IndirectArgs,
    RootConstants, RootDescriptor, VertexBufferView,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, PrimitiveTopology, RootSignatureDesc, ShaderStage,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, GpuAddress, MappedRange, MemoryClass, TextureDesc, TextureViewDesc,
};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, GpuError, GpuResult, GraphicsPipelineId, HostGpu,
    RootSignatureId, TextureId, TextureViewId,
};

use crate::com::{
    ComPtr, IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12COMMAND_QUEUE, IID_ID3D12COMMAND_SIGNATURE,
    IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12FENCE, IID_ID3D12GRAPHICS_COMMAND_LIST,
    IID_ID3D12PIPELINE_STATE, IID_ID3D12RESOURCE, IID_ID3D12ROOT_SIGNATURE, IUnknownVtbl, S_OK,
};
use crate::command_signature::{
    IndirectArgumentDesc, ValidatedCommandSignature, new_command_signature,
};
use crate::device::{
    DeviceOrigin, ID3D12Device, create_device, create_device_with_callbacks_and_origin,
};
use crate::heap::DescriptorRegistry;
use crate::pipeline::{
    GraphicsPipelineTemplate, ID3D12PipelineState, new_compute_pipeline, new_graphics_pipeline,
};
use crate::resource::{
    ID3D12Resource, ResourceHandle, UploadTracker, new_resource,
    new_resource_with_aliased_host_import,
};
use crate::root_sig::{NyrsRootSignature, RootParamMeta};
use crate::shader::{NyxsInput, NyxsInputKind, NyxsRootShape, NyxsSgprBinding, NyxsShaderPackage};
use crate::trace::{
    ExecuteIndirectActionKind, format_cmdlist_execute_indirect_recorded_trace,
    format_cmdlist_execute_indirect_rejected_trace, format_cmdlist_execute_indirect_xbox_ext_trace,
    snapshot_execute_indirect_telemetry,
};
use crate::types::{
    D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_ROOT_SIGNATURE_VERSION_1_0,
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
    D3D12_COMMAND_SIGNATURE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_NONE, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_FENCE_FLAG_NONE,
    D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_INDEX_BUFFER_VIEW, D3D12_INDIRECT_ARGUMENT_CONSTANT, D3D12_INDIRECT_ARGUMENT_DESC,
    D3D12_INDIRECT_ARGUMENT_INCREMENTING_CONSTANT, D3D12_INDIRECT_ARGUMENT_ROOT_DESCRIPTOR,
    D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT, D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
    D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
    D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, D3D12_INDIRECT_ARGUMENT_TYPE_INCREMENTING_CONSTANT,
    D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
    D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW, D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105,
    D3D12_INDIRECT_ARGUMENT_UNION, D3D12_INDIRECT_ARGUMENT_VERTEX_BUFFER, D3D12_INPUT_ELEMENT_DESC,
    D3D12_INPUT_LAYOUT_DESC, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RECT, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_INDEX_BUFFER,
    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, D3D12_ROOT_SIGNATURE_DESC,
    D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, D3D12_SHADER_BYTECODE,
    D3D12_TEXTURE_COPY_LOCATION, D3D12_VERTEX_BUFFER_VIEW, D3D12_VIEWPORT,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32B32A32_FLOAT,
    DXGI_SAMPLE_DESC,
};
use crate::win64_d3d12_serialize_root_signature;

use super::super::{
    BufferAddressRegistry, ID3D12GraphicsCommandList, ID3D12XboxGraphicsCommandListVtbl,
    new_command_list, new_xbox_command_list,
};

pub(crate) static INDIRECT_TELEMETRY_TEST_LOCK: Mutex<()> = Mutex::new(());
static VK_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Safe COM `Release` that captures the function pointer before calling so freed memory is never
/// re-read after refcount drops to zero.
unsafe fn com_release(ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: Caller passes a valid COM object pointer.
    let release_fn = unsafe {
        let vtbl = *(ptr as *const *const IUnknownVtbl);
        (*vtbl).release
    };
    // SAFETY: Valid COM `IUnknown::Release` invocation.
    unsafe {
        release_fn(ptr);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum RecordedIndirectCall {
    DrawIndirect(CommandListId, IndirectArgs),
    DrawIndexedIndirect(CommandListId, IndirectArgs),
    DispatchIndirect(CommandListId, GpuAddress),
    DispatchIndirectEx(CommandListId, IndirectArgs),
    DrawMeshTasksIndirect(CommandListId, IndirectArgs),
    Draw(CommandListId, DrawArgs),
    DrawIndexed(CommandListId, DrawIndexedArgs),
    Dispatch(CommandListId, DispatchArgs),
    DrawMeshTasks(CommandListId, DispatchArgs),
    SetVertexBuffers(CommandListId, u32, Vec<VertexBufferView>),
    SetIndexBuffer(CommandListId, IndexBufferView),
    SetRootConstants(CommandListId, u32, Vec<u32>),
    SetRootDescriptor(CommandListId, RootDescriptor),
}

pub(super) struct IndirectRecordingHost {
    inner: MockHost,
    features: Features,
    pub(super) calls: Mutex<Vec<RecordedIndirectCall>>,
    created_topologies: Mutex<std::collections::HashMap<GraphicsPipelineId, PrimitiveTopology>>,
    bound_topologies: Mutex<Vec<PrimitiveTopology>>,
    dispatch_indirect_ex_unsupported: AtomicBool,
    mesh_indirect_unsupported: AtomicBool,
    enforce_indirect_usage: AtomicBool,
    buffer_ranges: Mutex<Vec<(GpuAddress, u64, BufferId)>>,
    snapshot_at_draw_indirect: Mutex<Option<(BufferId, Vec<u8>)>>,
    watch_buffer_on_draw_indirect: Mutex<Option<(BufferId, u64)>>,
    created_buffers: AtomicUsize,
}

impl IndirectRecordingHost {
    pub(super) fn new() -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.indirect_draws = true;
        features.indirect_dispatch_multi = true;
        features.indirect_dispatch_count = true;
        features.mesh_shaders = true;
        Self {
            inner,
            features,
            calls: Mutex::new(Vec::new()),
            created_topologies: Mutex::new(std::collections::HashMap::new()),
            bound_topologies: Mutex::new(Vec::new()),
            dispatch_indirect_ex_unsupported: AtomicBool::new(false),
            mesh_indirect_unsupported: AtomicBool::new(false),
            enforce_indirect_usage: AtomicBool::new(false),
            buffer_ranges: Mutex::new(Vec::new()),
            snapshot_at_draw_indirect: Mutex::new(None),
            watch_buffer_on_draw_indirect: Mutex::new(None),
            created_buffers: AtomicUsize::new(0),
        }
    }

    fn with_rect_list() -> Self {
        let mut host = Self::new();
        host.features.rect_list = true;
        host
    }

    fn take_calls(&self) -> Vec<RecordedIndirectCall> {
        std::mem::take(&mut *self.calls.lock().unwrap_or_else(|p| p.into_inner()))
    }

    fn check_indirect_usage(&self, address: GpuAddress) -> GpuResult<()> {
        if !self.enforce_indirect_usage.load(Ordering::Acquire) {
            return Ok(());
        }
        let ranges = self
            .buffer_ranges
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        if let Some(&(_, _, buf_id)) = ranges
            .iter()
            .rev()
            .find(|&&(base, size, _)| address >= base && address < base.saturating_add(size))
            && let Ok(desc) = self.inner.buffer_desc(buf_id)
            && !desc.usage.indirect
        {
            return Err(GpuError::InvalidArgument(
                "indirect draw buffer lacks INDIRECT usage",
            ));
        }
        Ok(())
    }
}

impl HostGpu for IndirectRecordingHost {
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
        self.created_buffers.fetch_add(1, Ordering::Relaxed);
        let id = self.inner.create_buffer(desc)?;
        if let Ok(addr) = self.inner.buffer_address(id) {
            self.buffer_ranges
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push((addr, desc.size, id));
        }
        Ok(id)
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
    fn create_descriptor_heap(
        &self,
        desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
    ) -> GpuResult<gantry_host_api::DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, heap: gantry_host_api::DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
    }
    fn write_descriptors(
        &self,
        heap: gantry_host_api::DescriptorHeapId,
        first: u32,
        descriptors: &[gantry_host_api::descriptor::Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn copy_descriptors(
        &self,
        copies: &[gantry_host_api::descriptor::DescriptorCopy],
    ) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, sig: RootSignatureId) {
        self.inner.destroy_root_signature(sig);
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
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        let mut forwarded = desc.clone();
        if desc.topology == PrimitiveTopology::RectList && self.features.rect_list {
            forwarded.topology = PrimitiveTopology::TriangleList;
        }
        let id = self.inner.create_graphics_pipeline(&forwarded)?;
        self.created_topologies
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(id, desc.topology);
        Ok(id)
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.inner.create_command_list(kind)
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
    fn barriers(
        &self,
        list: CommandListId,
        barriers: &[gantry_host_api::command::Barrier],
    ) -> GpuResult<()> {
        self.inner.barriers(list, barriers)
    }
    fn copy_buffer(
        &self,
        list: CommandListId,
        copy: &gantry_host_api::command::BufferCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer(list, copy)
    }
    fn copy_texture(
        &self,
        list: CommandListId,
        copy: &gantry_host_api::command::TextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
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
    fn begin_render_pass(
        &self,
        list: CommandListId,
        desc: &gantry_host_api::command::RenderPassDesc<'_>,
    ) -> GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(list)
    }
    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        if let Some(topo) = self
            .created_topologies
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&pipeline)
            .copied()
        {
            self.bound_topologies
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(topo);
        }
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
        self.calls.lock().unwrap_or_else(|p| p.into_inner()).push(
            RecordedIndirectCall::SetRootConstants(
                list,
                constants.parameter,
                constants.data.to_vec(),
            ),
        );
        self.inner.set_root_constants(list, constants)
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedIndirectCall::SetRootDescriptor(list, descriptor));
        self.inner.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: gantry_host_api::command::DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(list, table)
    }
    fn set_viewports(
        &self,
        list: CommandListId,
        viewports: &[gantry_host_api::command::Viewport],
    ) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(
        &self,
        list: CommandListId,
        scissors: &[gantry_host_api::command::ScissorRect],
    ) -> GpuResult<()> {
        self.inner.set_scissors(list, scissors)
    }
    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.calls.lock().unwrap_or_else(|p| p.into_inner()).push(
            RecordedIndirectCall::SetVertexBuffers(list, first_slot, views.to_vec()),
        );
        self.inner.set_vertex_buffers(list, first_slot, views)
    }
    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedIndirectCall::SetIndexBuffer(list, view));
        self.inner.set_index_buffer(list, view)
    }
    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedIndirectCall::Draw(list, args));
        self.inner.draw(list, args)
    }
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedIndirectCall::DrawIndexed(list, args));
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedIndirectCall::Dispatch(list, args));
        self.inner.dispatch(list, args)
    }
    fn draw_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        if let Some((watch_id, len)) = *self
            .watch_buffer_on_draw_indirect
            .lock()
            .unwrap_or_else(|p| p.into_inner())
        {
            let mut bytes = vec![0u8; len as usize];
            if let Ok(mut mapped) = self.inner.map_buffer(watch_id, 0, len) {
                let _ = mapped.read(0, &mut bytes);
                self.inner.unmap_buffer(mapped);
                *self
                    .snapshot_at_draw_indirect
                    .lock()
                    .unwrap_or_else(|p| p.into_inner()) = Some((watch_id, bytes));
            }
        }
        self.check_indirect_usage(args.address)?;
        if let Some(c_addr) = args.count_address {
            self.check_indirect_usage(c_addr)?;
        }
        self.calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedIndirectCall::DrawIndirect(list, args));
        Ok(())
    }
    fn draw_indexed_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.check_indirect_usage(args.address)?;
        if let Some(c_addr) = args.count_address {
            self.check_indirect_usage(c_addr)?;
        }
        self.calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedIndirectCall::DrawIndexedIndirect(list, args));
        Ok(())
    }
    fn dispatch_indirect(&self, list: CommandListId, address: GpuAddress) -> GpuResult<()> {
        self.check_indirect_usage(address)?;
        self.calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedIndirectCall::DispatchIndirect(list, address));
        Ok(())
    }
    fn dispatch_indirect_ex(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        if self
            .dispatch_indirect_ex_unsupported
            .load(Ordering::Acquire)
        {
            return Err(GpuError::Unsupported("indirect dispatch multi"));
        }
        self.check_indirect_usage(args.address)?;
        if let Some(c_addr) = args.count_address {
            self.check_indirect_usage(c_addr)?;
        }
        self.calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedIndirectCall::DispatchIndirectEx(list, args));
        Ok(())
    }
    fn draw_mesh_tasks(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        if self.mesh_indirect_unsupported.load(Ordering::Acquire) {
            return Err(GpuError::Unsupported("mesh shaders"));
        }
        self.calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedIndirectCall::DrawMeshTasks(list, args));
        Ok(())
    }
    fn draw_mesh_tasks_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        if self.mesh_indirect_unsupported.load(Ordering::Acquire) {
            return Err(GpuError::Unsupported("mesh shaders"));
        }
        self.check_indirect_usage(args.address)?;
        if let Some(c_addr) = args.count_address {
            self.check_indirect_usage(c_addr)?;
        }
        self.calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedIndirectCall::DrawMeshTasksIndirect(list, args));
        Ok(())
    }
    fn create_fence(&self, initial_value: u64) -> GpuResult<gantry_host_api::FenceId> {
        self.inner.create_fence(initial_value)
    }
    fn destroy_fence(&self, fence: gantry_host_api::FenceId) {
        self.inner.destroy_fence(fence);
    }
    fn fence_value(&self, fence: gantry_host_api::FenceId) -> GpuResult<u64> {
        self.inner.fence_value(fence)
    }
    fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
        self.inner.submit(desc)
    }
    fn wait_fence(
        &self,
        fence: gantry_host_api::FenceId,
        value: u64,
        timeout_ns: Option<u64>,
    ) -> GpuResult<()> {
        self.inner.wait_fence(fence, value, timeout_ns)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.inner.wait_idle()
    }
    fn create_swapchain(
        &self,
        desc: &gantry_host_api::swapchain::SwapchainDesc,
    ) -> GpuResult<gantry_host_api::SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
        self.inner.destroy_swapchain(swapchain);
    }
    fn swapchain_info(
        &self,
        swapchain: gantry_host_api::SwapchainId,
    ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.swapchain_info(swapchain)
    }
    fn acquire_next_image(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
        self.inner.acquire_next_image(swapchain, timeout_ns)
    }
    fn present(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        image: gantry_host_api::swapchain::AcquiredImage,
    ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
        self.inner.present(swapchain, image)
    }
    fn resize_swapchain(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.resize_swapchain(swapchain, width, height)
    }
}

fn make_mock_graphics_pso(
    host: &Arc<dyn HostGpu>,
    root_sig: RootSignatureId,
) -> ComPtr<ID3D12PipelineState> {
    let spv = [0x0723_0203u32, 0x0001_0300, 0, 1, 0];
    let tmpl = GraphicsPipelineTemplate::new(
        root_sig,
        Arc::new(spv.to_vec()),
        Arc::new(spv.to_vec()),
        Vec::new(),
        Vec::new(),
        vec![gantry_host_api::pipeline::RenderTargetState::new(
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
        )],
        None,
        Default::default(),
        Default::default(),
        1,
        PrimitiveTopology::TriangleList,
        None,
        None,
        crate::pipeline::GraphicsVariantCache::new(),
        None,
    );
    new_graphics_pipeline(Arc::clone(host), tmpl)
}

fn make_mock_compute_pso(
    host: &Arc<dyn HostGpu>,
    root_sig: RootSignatureId,
) -> ComPtr<ID3D12PipelineState> {
    let spv = [0x0723_0203u32, 0x0001_0300, 0, 1, 0];
    let id = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            root_sig,
            gantry_host_api::pipeline::ShaderDesc::new(
                ShaderStage::Compute,
                gantry_host_api::pipeline::ShaderCode::Spirv(&spv),
                "main",
            ),
        ))
        .expect("mock compute pipeline");
    new_compute_pipeline(Arc::clone(host), id)
}

pub(super) fn make_cmdsig(
    dev: &ComPtr<ID3D12Device>,
    byte_stride: u32,
    args: &[D3D12_INDIRECT_ARGUMENT_DESC],
    root_sig: *mut c_void,
) -> *mut c_void {
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        byte_stride,
        num_argument_descs: args.len() as u32,
        p_argument_descs: args.as_ptr(),
        node_mask: 0,
    };
    let mut out = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_command_signature)(
            dev.as_void_ptr(),
            &desc,
            root_sig,
            &IID_ID3D12COMMAND_SIGNATURE,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK, "CreateCommandSignature must succeed");
    assert!(!out.is_null());
    out
}

fn make_root_sig(dev: &ComPtr<ID3D12Device>, params: Vec<RootParamMeta>) -> *mut c_void {
    let blob = NyrsRootSignature {
        parameters: params,
        static_samplers: Vec::new(),
    }
    .encode();
    let mut out = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_root_signature)(
            dev.as_void_ptr(),
            0,
            blob.as_ptr().cast(),
            blob.len(),
            &IID_ID3D12ROOT_SIGNATURE,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK);
    out
}

pub(super) fn make_buffer_res(
    host: &Arc<dyn HostGpu>,
    size: u64,
    memory: MemoryClass,
    indirect: bool,
    gpu_addr: u64,
    tracker: &UploadTracker,
) -> (ComPtr<ID3D12Resource>, BufferId) {
    let usage = BufferUsage {
        copy_source: true,
        copy_dest: memory == MemoryClass::Device,
        vertex: true,
        index: true,
        constant: true,
        shader_read: true,
        unordered_access: memory == MemoryClass::Device,
        indirect,
    };
    let desc = BufferDesc::new(size, usage).in_memory(memory);
    let buf_id = host.create_buffer(&desc).expect("create_buffer");
    let heap_ty = match memory {
        MemoryClass::Upload => D3D12_HEAP_TYPE_UPLOAD,
        MemoryClass::Readback => D3D12_HEAP_TYPE_READBACK,
        MemoryClass::Device | MemoryClass::DeviceHostCoherent => D3D12_HEAP_TYPE_DEFAULT,
    };
    let res = new_resource(
        Arc::clone(host),
        ResourceHandle::Buffer(buf_id),
        D3D12_RESOURCE_DESC::buffer(size, 0),
        D3D12_HEAP_PROPERTIES::new(heap_ty),
        D3D12_HEAP_FLAG_NONE,
        memory,
        gpu_addr,
        tracker,
    );
    (res, buf_id)
}

pub(super) fn arg_simple(ty: u32) -> D3D12_INDIRECT_ARGUMENT_DESC {
    D3D12_INDIRECT_ARGUMENT_DESC {
        ty,
        data: D3D12_INDIRECT_ARGUMENT_UNION::default(),
    }
}

#[test]
fn execute_indirect_single_arg_draw_draw_indexed_mesh_and_replay() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&host_impl) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&host));
    let tracker = UploadTracker::default();
    let descs = Arc::new(DescriptorRegistry::new());
    let addrs = Arc::new(BufferAddressRegistry::default());

    let host_rs = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("root sig");
    let gfx_pso = make_mock_graphics_pso(&host, host_rs);

    let cl = new_command_list(
        Arc::clone(&host),
        descs,
        addrs,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        gfx_pso.as_void_ptr(),
    )
    .expect("cmdlist");

    let (arg_res, arg_id) = make_buffer_res(&host, 256, MemoryClass::Device, true, 0, &tracker);
    let (cnt_res, cnt_id) = make_buffer_res(&host, 64, MemoryClass::Device, true, 0, &tracker);
    let arg_base = host.buffer_address(arg_id).expect("arg addr");
    let cnt_base = host.buffer_address(cnt_id).expect("cnt addr");

    let draw_sig = make_cmdsig(
        &dev,
        24,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW)],
        std::ptr::null_mut(),
    );
    let indexed_sig = make_cmdsig(
        &dev,
        24,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED)],
        std::ptr::null_mut(),
    );
    let mesh_sig = make_cmdsig(
        &dev,
        16,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH)],
        std::ptr::null_mut(),
    );
    let mesh_pipe_id = {
        use gantry_host_api::pipeline::{
            DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState, ShaderCode,
            ShaderDesc, ShaderStage,
        };
        let pso_dummy = [crate::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
        let desc = GraphicsPipelineDesc {
            root_signature: host_rs,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&pso_dummy), "main"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&pso_dummy), "main"),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &[gantry_host_api::pipeline::RenderTargetState::new(
                gantry_host_api::resource::Format::R8G8B8A8Unorm,
            )],
            depth_format: None,
            depth: DepthState::default(),
            raster: RasterState::default(),
            sample_count: 1,
        };
        host.create_graphics_pipeline(&desc).expect("mesh pipe id")
    };
    let mesh_pso = crate::pipeline::new_mesh_pipeline_with_root_params(
        Arc::clone(&host),
        crate::pipeline::MeshPipelineTemplate::from_materialized(
            gantry_host_api::RootSignatureId::new(0, 0),
            Arc::new(crate::host_handle::OwnedGraphicsPipeline::new_detached(
                Arc::clone(&host),
                mesh_pipe_id,
            )),
            None,
        ),
        &[],
        &[],
        Vec::new(),
    );

    let rt_tex = host
        .create_texture(&TextureDesc::texture_2d(
            16,
            16,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
            gantry_host_api::resource::TextureUsage {
                render_target: true,
                ..Default::default()
            },
        ))
        .expect("rt tex");
    let rt_view = host
        .create_texture_view(&TextureViewDesc::level_zero(
            rt_tex,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
        ))
        .expect("rt view");
    cl.state.recording.lock().unwrap().bound_rtvs.push(rt_view);

    let before = snapshot_execute_indirect_telemetry();
    unsafe {
        let vt = &*cl.vtbl;
        let cp = cl.as_void_ptr();
        // 1. Uncounted Draw with custom stride (24) & offset (16).
        (vt.execute_indirect)(
            cp,
            draw_sig,
            3,
            arg_res.as_void_ptr(),
            16,
            std::ptr::null_mut(),
            0,
        );
        // 2. Counted DrawIndexed with offset 8 & count offset 12.
        (vt.execute_indirect)(
            cp,
            indexed_sig,
            2,
            arg_res.as_void_ptr(),
            8,
            cnt_res.as_void_ptr(),
            12,
        );
        // 3. Supported DispatchMesh with count buffer (bind Mesh PSO first).
        (vt.set_pipeline_state)(cp, mesh_pso.as_void_ptr());
        (vt.execute_indirect)(
            cp,
            mesh_sig,
            4,
            arg_res.as_void_ptr(),
            32,
            cnt_res.as_void_ptr(),
            4,
        );
        // 4. Unsupported DispatchMesh returns GpuError::Unsupported -> rejected telemetry, no panic.
        host_impl
            .mesh_indirect_unsupported
            .store(true, Ordering::Release);
        (vt.execute_indirect)(
            cp,
            mesh_sig,
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        host_impl
            .mesh_indirect_unsupported
            .store(false, Ordering::Release);
        assert_eq!((vt.close)(cp), S_OK);
    }

    let delta = snapshot_execute_indirect_telemetry().saturating_sub(before);
    assert_eq!(delta.draw.recorded, 1);
    assert_eq!(delta.draw.rejected, 0);
    assert_eq!(delta.draw_indexed.recorded, 1);
    assert_eq!(delta.draw_indexed.rejected, 0);
    assert_eq!(delta.dispatch_mesh.recorded, 1);
    assert_eq!(delta.dispatch_mesh.rejected, 1);

    let calls = host_impl.take_calls();
    assert_eq!(calls.len(), 3);
    assert!(matches!(
        calls[0],
        RecordedIndirectCall::DrawIndirect(_, args)
            if args == IndirectArgs::draws(arg_base + 16, 3).with_stride(24)
    ));
    assert!(matches!(
        calls[1],
        RecordedIndirectCall::DrawIndexedIndirect(_, args)
            if args == IndirectArgs::indexed_draws(arg_base + 8, 2).with_stride(24).counted_by(cnt_base + 12)
    ));
    assert!(matches!(
        calls[2],
        RecordedIndirectCall::DrawMeshTasksIndirect(_, args)
            if args == IndirectArgs::mesh_draws(arg_base + 32, 4).with_stride(16).counted_by(cnt_base + 4)
    ));

    // Closed-list resubmission replay must re-emit all 3 indirect operations.
    let replayed_ids = cl
        .state
        .materialize_replay_segments()
        .expect("materialize_replay_segments");
    assert_eq!(replayed_ids.len(), 1);
    let replay_calls = host_impl.take_calls();
    assert_eq!(replay_calls.len(), 3);
    assert_eq!(
        replay_calls[0],
        RecordedIndirectCall::DrawIndirect(
            replayed_ids[0],
            IndirectArgs::draws(arg_base + 16, 3).with_stride(24)
        )
    );
    assert_eq!(
        replay_calls[1],
        RecordedIndirectCall::DrawIndexedIndirect(
            replayed_ids[0],
            IndirectArgs::indexed_draws(arg_base + 8, 2)
                .with_stride(24)
                .counted_by(cnt_base + 12)
        )
    );
    assert_eq!(
        replay_calls[2],
        RecordedIndirectCall::DrawMeshTasksIndirect(
            replayed_ids[0],
            IndirectArgs::mesh_draws(arg_base + 32, 4)
                .with_stride(16)
                .counted_by(cnt_base + 4)
        )
    );
    for id in replayed_ids {
        host.destroy_command_list(id);
    }

    unsafe {
        com_release(mesh_sig);
        com_release(indexed_sig);
        com_release(draw_sig);
    }
    host.destroy_root_signature(host_rs);
}

#[test]
fn a_refused_indirect_dispatch_is_listed_with_its_arguments() {
    let _guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&host_impl) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&host));
    let host_rs = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("root sig");
    let cs_pso = make_mock_compute_pso(&host, host_rs);
    let cl = new_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::new()),
        Arc::new(BufferAddressRegistry::default()),
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        cs_pso.as_void_ptr(),
    )
    .expect("cmdlist");
    let tracker = UploadTracker::default();
    let (arg_res, _) = make_buffer_res(&host, 256, MemoryClass::Device, true, 0, &tracker);
    let sig = make_cmdsig(
        &dev,
        16,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH)],
        std::ptr::null_mut(),
    );
    // Ledger rows are process-wide, so the pipeline needs a hash no other test uses.
    let hash = *b"psb-skip-ledger-test-pipeline-02";
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.is_xbox = true;
        rec.compute_pso_uses_unguarded_psb_bitcast = true;
        rec.skips.compute = Some(Arc::new(crate::skip_ledger::PipelineIdentity {
            hash,
            stages: Vec::new(),
        }));
    }
    // SAFETY: the list, the signature and the buffer live until the end of the test.
    unsafe {
        ((*cl.vtbl).execute_indirect)(
            cl.as_void_ptr(),
            sig,
            4,
            arg_res.as_void_ptr(),
            0x20,
            std::ptr::null_mut(),
            0,
        );
    }

    assert!(host_impl.take_calls().is_empty());
    let rows = crate::skip_ledger::calls_for_test(hash);
    assert_eq!(rows.len(), 1);
    let (recorded, indirect, calls) = &rows[0];
    assert_eq!((*recorded, *indirect), (1, 1));
    assert_eq!(calls.len(), 1);
    assert!(
        calls[0].starts_with("indirect max_commands=4 args=buffer#") && calls[0].contains("+0x20"),
        "{}",
        calls[0]
    );
}

#[test]
fn execute_indirect_dispatch_routing_fallback_and_replay() {
    let _guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&host_impl) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&host));
    let tracker = UploadTracker::default();
    let descs = Arc::new(DescriptorRegistry::new());
    let addrs = Arc::new(BufferAddressRegistry::default());

    let host_rs = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("root sig");
    let cs_pso = make_mock_compute_pso(&host, host_rs);

    let cl = new_command_list(
        Arc::clone(&host),
        descs,
        addrs,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        cs_pso.as_void_ptr(),
    )
    .expect("cmdlist");

    let (arg_res, arg_id) = make_buffer_res(&host, 256, MemoryClass::Device, true, 0, &tracker);
    let (cnt_res, cnt_id) = make_buffer_res(&host, 64, MemoryClass::Device, true, 0, &tracker);
    let arg_base = host.buffer_address(arg_id).expect("arg addr");
    let cnt_base = host.buffer_address(cnt_id).expect("cnt addr");

    let disp_sig = make_cmdsig(
        &dev,
        16,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH)],
        std::ptr::null_mut(),
    );

    let before = snapshot_execute_indirect_telemetry();
    unsafe {
        let vt = &*cl.vtbl;
        let cp = cl.as_void_ptr();
        // 1. Single uncounted dispatch -> MUST use `dispatch_indirect`.
        (vt.execute_indirect)(
            cp,
            disp_sig,
            1,
            arg_res.as_void_ptr(),
            16,
            std::ptr::null_mut(),
            0,
        );
        // 2. Multi uncounted dispatch -> uses `dispatch_indirect_ex`.
        (vt.execute_indirect)(
            cp,
            disp_sig,
            3,
            arg_res.as_void_ptr(),
            32,
            std::ptr::null_mut(),
            0,
        );
        // 3. Single counted dispatch -> MUST use `dispatch_indirect_ex` (NOT `dispatch_indirect`).
        (vt.execute_indirect)(
            cp,
            disp_sig,
            1,
            arg_res.as_void_ptr(),
            0,
            cnt_res.as_void_ptr(),
            8,
        );

        // 4. `dispatch_indirect_ex` returning `Unsupported` WITHOUT count -> per-entry loop.
        host_impl
            .dispatch_indirect_ex_unsupported
            .store(true, Ordering::Release);
        (vt.execute_indirect)(
            cp,
            disp_sig,
            3,
            arg_res.as_void_ptr(),
            64,
            std::ptr::null_mut(),
            0,
        );
        // 5. `dispatch_indirect_ex` returning `Unsupported` WITH count -> rejected, NO loop!
        (vt.execute_indirect)(
            cp,
            disp_sig,
            2,
            arg_res.as_void_ptr(),
            0,
            cnt_res.as_void_ptr(),
            0,
        );
        host_impl
            .dispatch_indirect_ex_unsupported
            .store(false, Ordering::Release);

        assert_eq!((vt.close)(cp), S_OK);
    }

    let delta = snapshot_execute_indirect_telemetry().saturating_sub(before);
    assert_eq!(delta.dispatch.recorded, 4);
    assert_eq!(delta.dispatch.rejected, 1);

    let calls = host_impl.take_calls();
    assert_eq!(calls.len(), 6);
    assert!(matches!(
        calls[0],
        RecordedIndirectCall::DispatchIndirect(_, addr) if addr == arg_base + 16
    ));
    assert!(matches!(
        calls[1],
        RecordedIndirectCall::DispatchIndirectEx(_, args)
            if args == IndirectArgs::dispatches(arg_base + 32, 3, 16)
    ));
    assert!(matches!(
        calls[2],
        RecordedIndirectCall::DispatchIndirectEx(_, args)
            if args == IndirectArgs::dispatches(arg_base, 1, 16).counted_by(cnt_base + 8)
    ));
    // Fallback loop emitted 3 individual `dispatch_indirect` calls at 64, 80, 96.
    assert!(matches!(
        calls[3],
        RecordedIndirectCall::DispatchIndirect(_, addr) if addr == arg_base + 64
    ));
    assert!(matches!(
        calls[4],
        RecordedIndirectCall::DispatchIndirect(_, addr) if addr == arg_base + 80
    ));
    assert!(matches!(
        calls[5],
        RecordedIndirectCall::DispatchIndirect(_, addr) if addr == arg_base + 96
    ));

    // Replay closed list and confirm all 6 ops replay identically.
    let replayed = cl.state.materialize_replay_segments().expect("replay");
    assert_eq!(replayed.len(), 1);
    let replay_calls = host_impl.take_calls();
    assert_eq!(replay_calls.len(), 6);
    assert_eq!(
        replay_calls[0],
        RecordedIndirectCall::DispatchIndirect(replayed[0], arg_base + 16)
    );
    assert_eq!(
        replay_calls[1],
        RecordedIndirectCall::DispatchIndirectEx(
            replayed[0],
            IndirectArgs::dispatches(arg_base + 32, 3, 16)
        )
    );
    assert_eq!(
        replay_calls[2],
        RecordedIndirectCall::DispatchIndirectEx(
            replayed[0],
            IndirectArgs::dispatches(arg_base, 1, 16).counted_by(cnt_base + 8)
        )
    );
    assert_eq!(
        replay_calls[3],
        RecordedIndirectCall::DispatchIndirect(replayed[0], arg_base + 64)
    );
    assert_eq!(
        replay_calls[4],
        RecordedIndirectCall::DispatchIndirect(replayed[0], arg_base + 80)
    );
    assert_eq!(
        replay_calls[5],
        RecordedIndirectCall::DispatchIndirect(replayed[0], arg_base + 96)
    );
    for id in replayed {
        host.destroy_command_list(id);
    }

    unsafe { com_release(disp_sig) };
    host.destroy_root_signature(host_rs);
}

#[test]
fn execute_indirect_uses_host_buffer_address_with_offset_and_flushes_upload_before_record() {
    let _guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&host_impl) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&host));
    let tracker = UploadTracker::default();
    let descs = Arc::new(DescriptorRegistry::new());
    let addrs = Arc::new(BufferAddressRegistry::default());
    let host_rs = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("root sig");
    let gfx_pso = make_mock_graphics_pso(&host, host_rs);

    let cl = new_command_list(
        Arc::clone(&host),
        descs,
        addrs,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        gfx_pso.as_void_ptr(),
    )
    .expect("cmdlist");

    // 1. Aliased buffer with non-zero `host_buffer_offset` (64) and decoy guest VA (`0x7FFF_1234_0000`).
    let slab_id = host
        .create_buffer(
            &BufferDesc::new(
                512,
                BufferUsage {
                    indirect: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("slab");
    let slab_base = host.buffer_address(slab_id).expect("slab addr");
    let decoy_guest_va = 0x7FFF_1234_0000u64;
    let aliased_res = new_resource_with_aliased_host_import(
        Arc::clone(&host),
        ResourceHandle::Buffer(slab_id),
        64,
        D3D12_RESOURCE_DESC::buffer(128, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        decoy_guest_va,
        &tracker,
        0x1000,
        Arc::new(()) as Arc<dyn std::any::Any + Send + Sync>,
    );

    // 2. Persistently mapped Upload buffer (`Map` without `Unmap`): flush MUST push shadow bytes
    // into `upload_id` BEFORE `host.draw_indirect` runs.
    let (upload_res, upload_id) =
        make_buffer_res(&host, 64, MemoryClass::Upload, true, 0, &tracker);
    let upload_base = host.buffer_address(upload_id).expect("upload addr");
    let draw_words = [3u32, 1u32, 0u32, 0u32];
    unsafe {
        let rvt = &*upload_res.vtbl;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rvt.map)(upload_res.as_void_ptr(), 0, std::ptr::null(), &mut ptr),
            S_OK
        );
        std::ptr::copy_nonoverlapping(draw_words.as_ptr().cast::<u8>(), ptr.cast::<u8>(), 16);
        // Intentionally NOT unmapped yet: `ExecuteIndirect` must call `flush_upload_if_mapped`.
    }
    *host_impl
        .watch_buffer_on_draw_indirect
        .lock()
        .unwrap_or_else(|p| p.into_inner()) = Some((upload_id, 16));

    // 3. Upload buffer lacking `indirect: true` triggers scratch staging fallback when host enforces it.
    let (non_ind_res, _) = make_buffer_res(&host, 64, MemoryClass::Upload, false, 0, &tracker);
    unsafe {
        let rvt = &*non_ind_res.vtbl;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rvt.map)(non_ind_res.as_void_ptr(), 0, std::ptr::null(), &mut ptr),
            S_OK
        );
        std::ptr::copy_nonoverlapping(draw_words.as_ptr().cast::<u8>(), ptr.cast::<u8>(), 16);
        (rvt.unmap)(non_ind_res.as_void_ptr(), 0, std::ptr::null());
    }

    let rt_tex = host
        .create_texture(&TextureDesc::texture_2d(
            16,
            16,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
            gantry_host_api::resource::TextureUsage {
                render_target: true,
                ..Default::default()
            },
        ))
        .expect("rt tex");
    let rt_view = host
        .create_texture_view(&TextureViewDesc::level_zero(
            rt_tex,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
        ))
        .expect("rt view");
    cl.state.recording.lock().unwrap().bound_rtvs.push(rt_view);

    let draw_sig = make_cmdsig(
        &dev,
        16,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW)],
        std::ptr::null_mut(),
    );
    unsafe {
        let vt = &*cl.vtbl;
        let cp = cl.as_void_ptr();
        (vt.execute_indirect)(
            cp,
            draw_sig,
            1,
            aliased_res.as_void_ptr(),
            16,
            std::ptr::null_mut(),
            0,
        );
        (vt.execute_indirect)(
            cp,
            draw_sig,
            1,
            upload_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        host_impl
            .enforce_indirect_usage
            .store(true, Ordering::Release);
        (vt.execute_indirect)(
            cp,
            draw_sig,
            1,
            non_ind_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        host_impl
            .enforce_indirect_usage
            .store(false, Ordering::Release);
        assert_eq!((vt.close)(cp), S_OK);
    }

    let calls = host_impl.take_calls();
    assert_eq!(calls.len(), 3);
    // Call 0 used `slab_base + host_buffer_offset(64) + offset(16)`, NEVER `decoy_guest_va`!
    assert!(matches!(
        calls[0],
        RecordedIndirectCall::DrawIndirect(_, args)
            if args.address == slab_base + 64 + 16 && args.address != decoy_guest_va + 16
    ));
    // Call 1 used `upload_base` and saw the flushed shadow bytes at draw time.
    assert!(matches!(
        calls[1],
        RecordedIndirectCall::DrawIndirect(_, args) if args.address == upload_base
    ));
    let snap = host_impl
        .snapshot_at_draw_indirect
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone()
        .expect("watched upload snapshot");
    let expected_bytes: Vec<u8> = draw_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(snap.1, expected_bytes);
    // Call 2 staged into a scratch indirect buffer retained on the command list.
    assert!(cl.state.has_scratch_buffers());
    assert!(matches!(
        calls[2],
        RecordedIndirectCall::DrawIndirect(_, args) if args.count == 1 && args.stride == 16
    ));

    // Unmap upload_res cleanly before drop.
    unsafe {
        ((*upload_res.vtbl).unmap)(upload_res.as_void_ptr(), 0, std::ptr::null());
        com_release(draw_sig);
    }
    drop(aliased_res);
    host.destroy_buffer(slab_id);
    host.destroy_root_signature(host_rs);
}

#[test]
fn execute_indirect_xbox_ext_0x69_without_compute_pso_and_dispatch_rays_reject_cleanly() {
    let _guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&host_impl) as Arc<dyn HostGpu>;
    let xbox_dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let tracker = UploadTracker::default();
    let descs = Arc::new(DescriptorRegistry::new());
    let addrs = Arc::new(BufferAddressRegistry::default());
    let dual = Arc::new(std::sync::RwLock::new(std::collections::HashMap::new()));
    let host_rs = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("root sig");
    let gfx_pso = make_mock_graphics_pso(&host, host_rs);

    let cl = new_xbox_command_list(
        Arc::clone(&host),
        descs,
        addrs,
        dual,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    let (arg_res, _) = make_buffer_res(&host, 256, MemoryClass::Device, true, 0, &tracker);

    let ext_sig = make_cmdsig(
        &xbox_dev,
        12,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105)],
        std::ptr::null_mut(),
    );
    let rays_sig = make_cmdsig(
        &xbox_dev,
        104,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS)],
        std::ptr::null_mut(),
    );

    let before = snapshot_execute_indirect_telemetry();
    // Call through Xbox vtable slot 61 (`ID3D12XboxGraphicsCommandListVtbl::execute_indirect`).
    let xvt = unsafe { &*(cl.vtbl as *const _ as *const ID3D12XboxGraphicsCommandListVtbl) };
    unsafe {
        // 1. No compute pipeline bound -> `0x69` reaches compute dispatch and rejects with `no_compute_pipeline`.
        (xvt.execute_indirect)(
            cl.as_void_ptr(),
            ext_sig,
            2,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        // 2. Only a graphics pipeline bound -> `0x69` still rejects with `no_compute_pipeline` (never routed to graphics/mesh).
        (xvt.set_pipeline_state)(cl.as_void_ptr(), gfx_pso.as_void_ptr());
        (xvt.execute_indirect)(
            cl.as_void_ptr(),
            ext_sig,
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        // 3. `DispatchRays` remains fail-closed unsupported.
        (xvt.execute_indirect)(
            cl.as_void_ptr(),
            rays_sig,
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        assert_eq!((xvt.close)(cl.as_void_ptr()), S_OK);
    }

    let delta = snapshot_execute_indirect_telemetry().saturating_sub(before);
    assert_eq!(delta.xbox_ext.recorded, 0);
    assert_eq!(delta.xbox_ext.rejected, 2);
    assert_eq!(delta.dispatch.recorded, 0);
    assert_eq!(delta.dispatch.rejected, 0);
    assert_eq!(delta.dispatch_rays.recorded, 0);
    assert_eq!(delta.dispatch_rays.rejected, 1);
    assert!(host_impl.take_calls().is_empty());

    // Trace formatters stay privacy-safe (no pointers/paths/addresses).
    let no_cs_line = format_cmdlist_execute_indirect_rejected_trace(
        ExecuteIndirectActionKind::XboxExt,
        "no_compute_pipeline",
        2,
        false,
    );
    assert_eq!(
        no_cs_line,
        "[nyxia-d3d12] cmdlist_execute_indirect_rejected kind=xbox_ext reason=no_compute_pipeline max_command_count=2 has_count_buffer=false"
    );
    let ext_line = format_cmdlist_execute_indirect_xbox_ext_trace(0x6a, 2, false);
    assert_eq!(
        ext_line,
        "[nyxia-d3d12] cmdlist_execute_indirect_rejected kind=xbox_ext reason=unsupported_xbox_ext_action ty=0x6a max_command_count=2 has_count_buffer=false"
    );
    let rec_line = format_cmdlist_execute_indirect_recorded_trace(
        ExecuteIndirectActionKind::Draw,
        4,
        true,
        false,
    );
    assert_eq!(
        rec_line,
        "[nyxia-d3d12] cmdlist_execute_indirect_recorded kind=draw max_command_count=4 has_count_buffer=true multi_arg=false"
    );
    let rej_line = format_cmdlist_execute_indirect_rejected_trace(
        ExecuteIndirectActionKind::DispatchRays,
        "unsupported_dispatch_rays",
        1,
        false,
    );
    assert_eq!(
        rej_line,
        "[nyxia-d3d12] cmdlist_execute_indirect_rejected kind=dispatch_rays reason=unsupported_dispatch_rays max_command_count=1 has_count_buffer=false"
    );

    unsafe {
        com_release(rays_sig);
        com_release(ext_sig);
    }
    host.destroy_root_signature(host_rs);
}

#[test]
fn execute_indirect_xbox_ext_0x69_single_arg_dispatch_count_fallback_and_replay() {
    let _guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&host_impl) as Arc<dyn HostGpu>;
    let xbox_dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let tracker = UploadTracker::default();
    let descs = Arc::new(DescriptorRegistry::new());
    let addrs = Arc::new(BufferAddressRegistry::default());
    let dual = Arc::new(std::sync::RwLock::new(std::collections::HashMap::new()));

    let host_rs = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("root sig");
    let cs_pso = make_mock_compute_pso(&host, host_rs);

    let cl = new_xbox_command_list(
        Arc::clone(&host),
        descs,
        addrs,
        dual,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        cs_pso.as_void_ptr(),
    )
    .expect("xbox cmdlist");

    let (arg_res, arg_id) = make_buffer_res(&host, 256, MemoryClass::Device, true, 0, &tracker);
    let (cnt_res, cnt_id) = make_buffer_res(&host, 64, MemoryClass::Device, true, 0, &tracker);
    let (non_ind_upload, _) = make_buffer_res(&host, 64, MemoryClass::Upload, false, 0, &tracker);
    let arg_base = host.buffer_address(arg_id).expect("arg addr");
    let cnt_base = host.buffer_address(cnt_id).expect("cnt addr");

    let dispatch_words = [2u32, 1u32, 1u32];
    unsafe {
        let rvt = &*non_ind_upload.vtbl;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rvt.map)(non_ind_upload.as_void_ptr(), 0, std::ptr::null(), &mut ptr),
            S_OK
        );
        std::ptr::copy_nonoverlapping(dispatch_words.as_ptr().cast::<u8>(), ptr.cast::<u8>(), 12);
        (rvt.unmap)(non_ind_upload.as_void_ptr(), 0, std::ptr::null());
    }

    let ext_sig_12 = make_cmdsig(
        &xbox_dev,
        12,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105)],
        std::ptr::null_mut(),
    );
    let ext_sig_16 = make_cmdsig(
        &xbox_dev,
        16,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105)],
        std::ptr::null_mut(),
    );

    let before = snapshot_execute_indirect_telemetry();
    let xvt = unsafe { &*(cl.vtbl as *const _ as *const ID3D12XboxGraphicsCommandListVtbl) };
    unsafe {
        let cp = cl.as_void_ptr();
        // 1. Single uncounted `0x69` (stride=12) -> `HostGpu::dispatch_indirect`.
        (xvt.execute_indirect)(
            cp,
            ext_sig_12,
            1,
            arg_res.as_void_ptr(),
            16,
            std::ptr::null_mut(),
            0,
        );
        // 2. Multi uncounted `0x69` (stride=16) -> `HostGpu::dispatch_indirect_ex`.
        (xvt.execute_indirect)(
            cp,
            ext_sig_16,
            3,
            arg_res.as_void_ptr(),
            32,
            std::ptr::null_mut(),
            0,
        );
        // 3. Counted `0x69` -> `HostGpu::dispatch_indirect_ex` with count address.
        (xvt.execute_indirect)(
            cp,
            ext_sig_16,
            2,
            arg_res.as_void_ptr(),
            0,
            cnt_res.as_void_ptr(),
            8,
        );
        // 4. `dispatch_indirect_ex` returning `Unsupported` WITHOUT count -> per-entry loop.
        host_impl
            .dispatch_indirect_ex_unsupported
            .store(true, Ordering::Release);
        (xvt.execute_indirect)(
            cp,
            ext_sig_16,
            2,
            arg_res.as_void_ptr(),
            64,
            std::ptr::null_mut(),
            0,
        );
        // 5. `dispatch_indirect_ex` returning `Unsupported` WITH count -> rejected under `XboxExt`, no loop.
        (xvt.execute_indirect)(
            cp,
            ext_sig_16,
            2,
            arg_res.as_void_ptr(),
            0,
            cnt_res.as_void_ptr(),
            0,
        );
        host_impl
            .dispatch_indirect_ex_unsupported
            .store(false, Ordering::Release);
        // 6. Upload buffer lacking `INDIRECT` usage stages into scratch buffer and dispatches cleanly.
        host_impl
            .enforce_indirect_usage
            .store(true, Ordering::Release);
        (xvt.execute_indirect)(
            cp,
            ext_sig_12,
            1,
            non_ind_upload.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        host_impl
            .enforce_indirect_usage
            .store(false, Ordering::Release);
        assert_eq!((xvt.close)(cp), S_OK);
    }

    let delta = snapshot_execute_indirect_telemetry().saturating_sub(before);
    assert_eq!(delta.xbox_ext.recorded, 5);
    assert_eq!(delta.xbox_ext.rejected, 1);
    assert_eq!(delta.dispatch.recorded, 0);
    assert_eq!(delta.dispatch.rejected, 0);
    assert!(cl.state.has_scratch_buffers());

    let calls = host_impl.take_calls();
    assert_eq!(calls.len(), 6);
    assert!(matches!(
        calls[0],
        RecordedIndirectCall::DispatchIndirect(_, addr) if addr == arg_base + 16
    ));
    assert!(matches!(
        calls[1],
        RecordedIndirectCall::DispatchIndirectEx(_, args)
            if args == IndirectArgs::dispatches(arg_base + 32, 3, 16)
    ));
    assert!(matches!(
        calls[2],
        RecordedIndirectCall::DispatchIndirectEx(_, args)
            if args == IndirectArgs::dispatches(arg_base, 2, 16).counted_by(cnt_base + 8)
    ));
    assert!(matches!(
        calls[3],
        RecordedIndirectCall::DispatchIndirect(_, addr) if addr == arg_base + 64
    ));
    assert!(matches!(
        calls[4],
        RecordedIndirectCall::DispatchIndirect(_, addr) if addr == arg_base + 80
    ));
    let staged_addr = match calls[5] {
        RecordedIndirectCall::DispatchIndirect(_, addr) => addr,
        ref other => panic!("expected staged DispatchIndirect, got {other:?}"),
    };

    // Closed-list resubmission replay must re-emit all 6 compute indirect ops identically.
    let replayed = cl.state.materialize_replay_segments().expect("replay");
    assert_eq!(replayed.len(), 1);
    let replay_calls = host_impl.take_calls();
    assert_eq!(
        replay_calls,
        vec![
            RecordedIndirectCall::DispatchIndirect(replayed[0], arg_base + 16),
            RecordedIndirectCall::DispatchIndirectEx(
                replayed[0],
                IndirectArgs::dispatches(arg_base + 32, 3, 16),
            ),
            RecordedIndirectCall::DispatchIndirectEx(
                replayed[0],
                IndirectArgs::dispatches(arg_base, 2, 16).counted_by(cnt_base + 8),
            ),
            RecordedIndirectCall::DispatchIndirect(replayed[0], arg_base + 64),
            RecordedIndirectCall::DispatchIndirect(replayed[0], arg_base + 80),
            RecordedIndirectCall::DispatchIndirect(replayed[0], staged_addr),
        ]
    );
    for id in replayed {
        host.destroy_command_list(id);
    }

    unsafe {
        com_release(ext_sig_16);
        com_release(ext_sig_12);
    }
    host.destroy_root_signature(host_rs);
}

#[test]
fn execute_indirect_xbox_ext_0x69_multi_arg_cpu_expansion_and_replay() {
    let _guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&host_impl) as Arc<dyn HostGpu>;
    let xbox_dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let tracker = UploadTracker::default();
    let descs = Arc::new(DescriptorRegistry::new());
    let addrs = Arc::new(BufferAddressRegistry::default());
    let dual = Arc::new(std::sync::RwLock::new(std::collections::HashMap::new()));

    let rs_ptr = make_root_sig(
        &xbox_dev,
        vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
    );
    let rs_id = unsafe {
        (*(rs_ptr as *const crate::root_sig::ID3D12RootSignature))
            .state
            .id
    };
    let cs_pso = make_mock_compute_pso(&host, rs_id);

    let (_uav_res, uav_id) = make_buffer_res(&host, 512, MemoryClass::Device, false, 0, &tracker);
    let uav_addr = host.buffer_address(uav_id).expect("uav addr");
    addrs.insert(uav_addr, 512, uav_id);

    // Multi-arg signature: Constant(p0, off0, 1) + IncConstant(p0, off1) + UAV(p1) + XboxExt 0x69 (12 bytes).
    // Payload size = 4 + 0 + 8 + 12 = 24 bytes; stride = 24 bytes.
    let args = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            data: D3D12_INDIRECT_ARGUMENT_UNION {
                constant: D3D12_INDIRECT_ARGUMENT_CONSTANT {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 0,
                    num_32bit_values_to_set: 1,
                },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_INCREMENTING_CONSTANT,
            data: D3D12_INDIRECT_ARGUMENT_UNION {
                incrementing_constant: D3D12_INDIRECT_ARGUMENT_INCREMENTING_CONSTANT {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 1,
                },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
            data: D3D12_INDIRECT_ARGUMENT_UNION {
                unordered_access_view: D3D12_INDIRECT_ARGUMENT_ROOT_DESCRIPTOR {
                    root_parameter_index: 1,
                },
            },
        },
        arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105),
    ];
    let ext_multi_sig = make_cmdsig(&xbox_dev, 24, &args, rs_ptr);

    let (upload_arg, _) = make_buffer_res(&host, 128, MemoryClass::Upload, true, 0, &tracker);
    let (gpu_only_arg, _) = make_buffer_res(&host, 128, MemoryClass::Device, true, 0, &tracker);
    let (cnt_res, _) = make_buffer_res(&host, 64, MemoryClass::Device, true, 0, &tracker);

    let mut payload = Vec::with_capacity(24 * 3);
    // Entry 0: const=42, uav=uav_addr, dispatch=(2, 1, 1)
    payload.extend_from_slice(&42u32.to_le_bytes());
    payload.extend_from_slice(&uav_addr.to_le_bytes());
    for w in [2u32, 1, 1] {
        payload.extend_from_slice(&w.to_le_bytes());
    }
    // Entry 1: const=99, uav=uav_addr+64, dispatch=(0, 3, 1) -> zero-group skipped cleanly
    payload.extend_from_slice(&99u32.to_le_bytes());
    payload.extend_from_slice(&(uav_addr + 64).to_le_bytes());
    for w in [0u32, 3, 1] {
        payload.extend_from_slice(&w.to_le_bytes());
    }
    // Entry 2: const=77, uav=uav_addr+128, dispatch=(4, 2, 3)
    payload.extend_from_slice(&77u32.to_le_bytes());
    payload.extend_from_slice(&(uav_addr + 128).to_le_bytes());
    for w in [4u32, 2, 3] {
        payload.extend_from_slice(&w.to_le_bytes());
    }
    unsafe {
        let rvt = &*upload_arg.vtbl;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rvt.map)(upload_arg.as_void_ptr(), 0, std::ptr::null(), &mut ptr),
            S_OK
        );
        std::ptr::copy_nonoverlapping(payload.as_ptr(), ptr.cast::<u8>(), payload.len());
        (rvt.unmap)(upload_arg.as_void_ptr(), 0, std::ptr::null());
    }

    let cl = new_xbox_command_list(
        Arc::clone(&host),
        descs,
        addrs,
        dual,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        cs_pso.as_void_ptr(),
    )
    .expect("xbox cs cmdlist");

    let before = snapshot_execute_indirect_telemetry();
    let xvt = unsafe { &*(cl.vtbl as *const _ as *const ID3D12XboxGraphicsCommandListVtbl) };
    unsafe {
        let cp = cl.as_void_ptr();
        (xvt.set_compute_root_signature)(cp, rs_ptr);

        // Fail-closed 1: GPU-only buffer for multi-arg `0x69`.
        (xvt.execute_indirect)(
            cp,
            ext_multi_sig,
            3,
            gpu_only_arg.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        // Fail-closed 2: count buffer on multi-arg `0x69`.
        (xvt.execute_indirect)(
            cp,
            ext_multi_sig,
            3,
            upload_arg.as_void_ptr(),
            0,
            cnt_res.as_void_ptr(),
            0,
        );
        assert!(host_impl.take_calls().is_empty());

        // Accepted: host-visible uncounted multi-arg `0x69` expansion.
        (xvt.execute_indirect)(
            cp,
            ext_multi_sig,
            3,
            upload_arg.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        assert_eq!((xvt.close)(cp), S_OK);
    }

    let delta = snapshot_execute_indirect_telemetry().saturating_sub(before);
    assert_eq!(delta.xbox_ext.rejected, 2);
    assert_eq!(delta.xbox_ext.recorded, 1);
    assert_eq!(delta.dispatch.recorded, 0);
    assert_eq!(delta.dispatch.rejected, 0);

    let calls = host_impl.take_calls();
    let dispatches: Vec<DispatchArgs> = calls
        .iter()
        .filter_map(|c| match *c {
            RecordedIndirectCall::Dispatch(_, args) => Some(args),
            _ => None,
        })
        .collect();
    assert_eq!(
        dispatches,
        vec![DispatchArgs::new(2, 1, 1), DispatchArgs::new(4, 2, 3)]
    );
    let consts: Vec<Vec<u32>> = calls
        .iter()
        .filter_map(|c| match c {
            RecordedIndirectCall::SetRootConstants(_, 0, words) => Some(words.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(consts, vec![vec![42, 0, 0, 0], vec![77, 2, 0, 0]]);
    let descs_set: Vec<GpuAddress> = calls
        .iter()
        .filter_map(|c| match *c {
            RecordedIndirectCall::SetRootDescriptor(_, d) if d.parameter == 1 => Some(d.address),
            _ => None,
        })
        .collect();
    assert_eq!(descs_set, vec![uav_addr, uav_addr + 128]);

    let replayed = cl.state.materialize_replay_segments().expect("replay");
    let replayed_dispatches: Vec<DispatchArgs> = host_impl
        .take_calls()
        .into_iter()
        .filter_map(|c| match c {
            RecordedIndirectCall::Dispatch(_, args) => Some(args),
            _ => None,
        })
        .collect();
    assert_eq!(replayed_dispatches, dispatches);
    for id in replayed {
        host.destroy_command_list(id);
    }

    unsafe {
        com_release(ext_multi_sig);
        com_release(rs_ptr);
    }
}

#[test]
fn execute_indirect_xbox_ext_unknown_discriminant_and_wrong_size_fail_closed() {
    let _guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&host_impl) as Arc<dyn HostGpu>;
    let xbox_dev = create_device_with_callbacks_and_origin(
        Arc::clone(&host),
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Xbox,
    );
    let tracker = UploadTracker::default();
    let descs = Arc::new(DescriptorRegistry::new());
    let addrs = Arc::new(BufferAddressRegistry::default());
    let dual = Arc::new(std::sync::RwLock::new(std::collections::HashMap::new()));

    let rs_ptr = make_root_sig(
        &xbox_dev,
        vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        }],
    );
    let rs_id = unsafe {
        (*(rs_ptr as *const crate::root_sig::ID3D12RootSignature))
            .state
            .id
    };
    let cs_pso = make_mock_compute_pso(&host, rs_id);

    // Bind a live compute PSO so rejection proves fail-closed step-8 handling, not missing PSO.
    let cl = new_xbox_command_list(
        Arc::clone(&host),
        descs,
        addrs,
        dual,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        cs_pso.as_void_ptr(),
    )
    .expect("xbox cs cmdlist");

    let (upload_arg, _) = make_buffer_res(&host, 256, MemoryClass::Upload, true, 0, &tracker);

    // Construct non-0x69 and mismatched-size `XboxExtAction` signatures directly since the parser
    // only ever produces `(ty = 0x69, byte_size = 12)`.
    let unknown_ty_sig = new_command_signature(
        xbox_dev.clone(),
        ValidatedCommandSignature {
            byte_stride: 12,
            node_mask: 0,
            arguments: vec![IndirectArgumentDesc::XboxExtAction {
                ty: 0x6A,
                byte_size: 12,
            }],
            root_signature: None,
        },
    );
    let wrong_size_sig = new_command_signature(
        xbox_dev.clone(),
        ValidatedCommandSignature {
            byte_stride: 16,
            node_mask: 0,
            arguments: vec![IndirectArgumentDesc::XboxExtAction {
                ty: D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105,
                byte_size: 16,
            }],
            root_signature: None,
        },
    );
    let multi_unknown_ty_sig = new_command_signature(
        xbox_dev.clone(),
        ValidatedCommandSignature {
            byte_stride: 16,
            node_mask: 0,
            arguments: vec![
                IndirectArgumentDesc::Constant {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 0,
                    num_32bit_values_to_set: 1,
                },
                IndirectArgumentDesc::XboxExtAction {
                    ty: 0x6A,
                    byte_size: 12,
                },
            ],
            root_signature: None,
        },
    );
    let multi_wrong_size_sig = new_command_signature(
        xbox_dev.clone(),
        ValidatedCommandSignature {
            byte_stride: 20,
            node_mask: 0,
            arguments: vec![
                IndirectArgumentDesc::Constant {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 0,
                    num_32bit_values_to_set: 1,
                },
                IndirectArgumentDesc::XboxExtAction {
                    ty: D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105,
                    byte_size: 16,
                },
            ],
            root_signature: None,
        },
    );

    let before = snapshot_execute_indirect_telemetry();
    let xvt = unsafe { &*(cl.vtbl as *const _ as *const ID3D12XboxGraphicsCommandListVtbl) };
    unsafe {
        let cp = cl.as_void_ptr();
        (xvt.set_compute_root_signature)(cp, rs_ptr);
        for sig in [
            unknown_ty_sig.as_void_ptr(),
            wrong_size_sig.as_void_ptr(),
            multi_unknown_ty_sig.as_void_ptr(),
            multi_wrong_size_sig.as_void_ptr(),
        ] {
            (xvt.execute_indirect)(
                cp,
                sig,
                1,
                upload_arg.as_void_ptr(),
                0,
                std::ptr::null_mut(),
                0,
            );
        }
        assert_eq!((xvt.close)(cp), S_OK);
    }

    let delta = snapshot_execute_indirect_telemetry().saturating_sub(before);
    assert_eq!(delta.xbox_ext.recorded, 0);
    assert_eq!(delta.xbox_ext.rejected, 4);
    assert_eq!(delta.dispatch.recorded, 0);
    assert_eq!(delta.dispatch.rejected, 0);
    assert!(host_impl.take_calls().is_empty());

    unsafe { com_release(rs_ptr) };
}

#[test]
fn execute_indirect_multi_arg_cpu_expansion_and_fail_closed_cases() {
    let _guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&host_impl) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&host));
    let tracker = UploadTracker::default();
    let descs = Arc::new(DescriptorRegistry::new());
    let addrs = Arc::new(BufferAddressRegistry::default());

    // Graphics root signature: param 0 = 4 constants, param 1 = root CBV.
    let rs_ptr = make_root_sig(
        &dev,
        vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
            RootParamMeta::Cbv {
                shader_register: 1,
                register_space: 0,
            },
        ],
    );
    let rs_id = unsafe {
        (*(rs_ptr as *const crate::root_sig::ID3D12RootSignature))
            .state
            .id
    };
    let gfx_pso = make_mock_graphics_pso(&host, rs_id);
    let cs_pso = make_mock_compute_pso(&host, rs_id);

    // Backing buffers for VB, IB, CBV referenced inside the indirect argument entries.
    let (_vb_res, vb_id) = make_buffer_res(&host, 256, MemoryClass::Device, false, 0, &tracker);
    let vb_addr = host.buffer_address(vb_id).expect("vb addr");
    addrs.insert(vb_addr, 256, vb_id);

    let (_ib_res, ib_id) = make_buffer_res(&host, 128, MemoryClass::Device, false, 0, &tracker);
    let ib_addr = host.buffer_address(ib_id).expect("ib addr");
    addrs.insert(ib_addr, 128, ib_id);

    let (_cbv_res, cbv_id) = make_buffer_res(&host, 512, MemoryClass::Device, false, 0, &tracker);
    let cbv_addr = host.buffer_address(cbv_id).expect("cbv addr");
    addrs.insert(cbv_addr, 512, cbv_id);

    // Graphics multi-arg signature: VB(0) + IB + Constant(p0, off0, 2) + IncConstant(p0, off2) + CBV(p1) + DrawIndexed.
    // Payload size = 16 + 16 + 8 + 0 + 8 + 20 = 68 bytes; stride = 72 bytes.
    let gfx_args = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW,
            data: D3D12_INDIRECT_ARGUMENT_UNION {
                vertex_buffer: D3D12_INDIRECT_ARGUMENT_VERTEX_BUFFER { slot: 0 },
            },
        },
        arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW),
        D3D12_INDIRECT_ARGUMENT_DESC {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            data: D3D12_INDIRECT_ARGUMENT_UNION {
                constant: D3D12_INDIRECT_ARGUMENT_CONSTANT {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 0,
                    num_32bit_values_to_set: 2,
                },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_INCREMENTING_CONSTANT,
            data: D3D12_INDIRECT_ARGUMENT_UNION {
                incrementing_constant: D3D12_INDIRECT_ARGUMENT_INCREMENTING_CONSTANT {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 2,
                },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW,
            data: D3D12_INDIRECT_ARGUMENT_UNION {
                constant_buffer_view: D3D12_INDIRECT_ARGUMENT_ROOT_DESCRIPTOR {
                    root_parameter_index: 1,
                },
            },
        },
        arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED),
    ];
    let gfx_sig = make_cmdsig(&dev, 72, &gfx_args, rs_ptr);

    // Populate two entries into a host-visible Upload argument buffer (still mapped to test flush!).
    let (upload_arg, _) = make_buffer_res(&host, 256, MemoryClass::Upload, true, 0, &tracker);
    let (gpu_only_arg, _) = make_buffer_res(&host, 256, MemoryClass::Device, true, 0, &tracker);
    let (cnt_res, _) = make_buffer_res(&host, 64, MemoryClass::Device, true, 0, &tracker);

    let mut payload = [0u8; 72 * 2];
    for entry in 0..2u32 {
        let base = (entry as usize) * 72;
        let vb_loc = vb_addr + u64::from(entry) * 32;
        let ib_loc = ib_addr + u64::from(entry) * 16;
        let cbv_loc = cbv_addr + u64::from(entry) * 256;
        payload[base..base + 8].copy_from_slice(&vb_loc.to_le_bytes());
        payload[base + 8..base + 12].copy_from_slice(&64u32.to_le_bytes());
        payload[base + 12..base + 16].copy_from_slice(&16u32.to_le_bytes());
        payload[base + 16..base + 24].copy_from_slice(&ib_loc.to_le_bytes());
        payload[base + 24..base + 28].copy_from_slice(&24u32.to_le_bytes());
        payload[base + 28..base + 32].copy_from_slice(&DXGI_FORMAT_R32_UINT.to_le_bytes());
        payload[base + 32..base + 36].copy_from_slice(&(100 + entry).to_le_bytes());
        payload[base + 36..base + 40].copy_from_slice(&(200 + entry).to_le_bytes());
        payload[base + 40..base + 48].copy_from_slice(&cbv_loc.to_le_bytes());
        // DrawIndexedArgs: index_count, instance_count, first_index, base_vertex, first_instance
        payload[base + 48..base + 52].copy_from_slice(&(3 + entry * 3).to_le_bytes());
        payload[base + 52..base + 56].copy_from_slice(&1u32.to_le_bytes());
        payload[base + 56..base + 60].copy_from_slice(&0u32.to_le_bytes());
        payload[base + 60..base + 64].copy_from_slice(&(-1i32 + entry as i32).to_le_bytes());
        payload[base + 64..base + 68].copy_from_slice(&entry.to_le_bytes());
    }
    unsafe {
        let rvt = &*upload_arg.vtbl;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rvt.map)(upload_arg.as_void_ptr(), 0, std::ptr::null(), &mut ptr),
            S_OK
        );
        std::ptr::copy_nonoverlapping(payload.as_ptr(), ptr.cast::<u8>(), payload.len());
    }

    let cl = new_command_list(
        Arc::clone(&host),
        Arc::clone(&dev.state.descriptors),
        Arc::clone(&addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        gfx_pso.as_void_ptr(),
    )
    .expect("gfx cmdlist");

    // Bind a real RTV so `ensure_pass_open` opens a render pass for `MockHost::draw_indexed`.
    let (rtv_heap, rt_tex, rtv_handle) = unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();
        let mut rtv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    num_descriptors: 1,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut rtv_heap,
            ),
            S_OK
        );
        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let mut rt_tex: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::texture_2d(
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    16,
                    16,
                    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ),
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut rt_tex,
            ),
            S_OK
        );
        let rtv_vt = &*(*(rtv_heap as *const crate::heap::ID3D12DescriptorHeap)).vtbl;
        let rtv_handle = (rtv_vt.get_cpu_handle)(rtv_heap);
        (dvt.create_render_target_view)(dp, rt_tex, std::ptr::null(), rtv_handle);
        (rtv_heap, rt_tex, rtv_handle)
    };

    let before = snapshot_execute_indirect_telemetry();
    unsafe {
        let vt = &*cl.vtbl;
        let cp = cl.as_void_ptr();
        (vt.om_set_render_targets)(cp, 1, &rtv_handle, 1, std::ptr::null());
        (vt.set_graphics_root_signature)(cp, rs_ptr);

        // Fail-closed 1: GPU-only buffer for multi-arg signature -> rejected, zero host calls.
        (vt.execute_indirect)(
            cp,
            gfx_sig,
            2,
            gpu_only_arg.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        // Fail-closed 2: count buffer present on multi-arg signature -> rejected, zero host calls.
        (vt.execute_indirect)(
            cp,
            gfx_sig,
            2,
            upload_arg.as_void_ptr(),
            0,
            cnt_res.as_void_ptr(),
            0,
        );
        assert!(host_impl.take_calls().is_empty());

        // Accepted: host-visible uncounted multi-arg expansion!
        (vt.execute_indirect)(
            cp,
            gfx_sig,
            2,
            upload_arg.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        assert_eq!((vt.close)(cp), S_OK);
    }

    let delta = snapshot_execute_indirect_telemetry().saturating_sub(before);
    assert_eq!(delta.draw_indexed.rejected, 2);
    assert_eq!(delta.draw_indexed.recorded, 1);

    let calls = host_impl.take_calls();
    let draws: Vec<DrawIndexedArgs> = calls
        .iter()
        .filter_map(|c| match *c {
            RecordedIndirectCall::DrawIndexed(_, args) => Some(args),
            _ => None,
        })
        .collect();
    assert_eq!(
        draws,
        vec![
            DrawIndexedArgs {
                index_count: 3,
                instance_count: 1,
                first_index: 0,
                base_vertex: -1,
                first_instance: 0,
            },
            DrawIndexedArgs {
                index_count: 6,
                instance_count: 1,
                first_index: 0,
                base_vertex: 0,
                first_instance: 1,
            },
        ]
    );
    let root_consts: Vec<Vec<u32>> = calls
        .iter()
        .filter_map(|c| match c {
            RecordedIndirectCall::SetRootConstants(_, 0, words) => Some(words.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        root_consts,
        vec![vec![100, 200, 0, 0], vec![101, 201, 1, 0]]
    );
    let root_descs: Vec<GpuAddress> = calls
        .iter()
        .filter_map(|c| match *c {
            RecordedIndirectCall::SetRootDescriptor(_, d) if d.parameter == 1 => Some(d.address),
            _ => None,
        })
        .collect();
    assert_eq!(root_descs, vec![cbv_addr, cbv_addr + 256]);

    // Verify closed-list replay re-emits the expanded graphics draw sequence.
    let replayed_gfx = cl.state.materialize_replay_segments().expect("replay gfx");
    let replayed_draws: Vec<DrawIndexedArgs> = host_impl
        .take_calls()
        .into_iter()
        .filter_map(|c| match c {
            RecordedIndirectCall::DrawIndexed(_, args) => Some(args),
            _ => None,
        })
        .collect();
    assert_eq!(replayed_draws, draws);
    for id in replayed_gfx {
        host.destroy_command_list(id);
    }

    // Compute multi-arg CPU expansion (Constant + IncrementingConstant + Dispatch), including zero dispatch skip.
    let cs_args = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            data: D3D12_INDIRECT_ARGUMENT_UNION {
                constant: D3D12_INDIRECT_ARGUMENT_CONSTANT {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 0,
                    num_32bit_values_to_set: 1,
                },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_INCREMENTING_CONSTANT,
            data: D3D12_INDIRECT_ARGUMENT_UNION {
                incrementing_constant: D3D12_INDIRECT_ARGUMENT_INCREMENTING_CONSTANT {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 1,
                },
            },
        },
        arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH),
    ];
    let cs_sig = make_cmdsig(&dev, 16, &cs_args, rs_ptr);
    let (cs_arg_buf, _) = make_buffer_res(&host, 64, MemoryClass::Upload, true, 0, &tracker);
    let mut cs_bytes = Vec::new();
    // Entry 0: const=42, dispatch=(2,1,1)
    for w in [42u32, 2, 1, 1] {
        cs_bytes.extend_from_slice(&w.to_le_bytes());
    }
    // Entry 1: const=99, dispatch=(0,1,1) -> zero-group dispatch skipped cleanly
    for w in [99u32, 0, 1, 1] {
        cs_bytes.extend_from_slice(&w.to_le_bytes());
    }
    // Entry 2: const=77, dispatch=(4,2,1)
    for w in [77u32, 4, 2, 1] {
        cs_bytes.extend_from_slice(&w.to_le_bytes());
    }
    unsafe {
        let rvt = &*cs_arg_buf.vtbl;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rvt.map)(cs_arg_buf.as_void_ptr(), 0, std::ptr::null(), &mut ptr),
            S_OK
        );
        std::ptr::copy_nonoverlapping(cs_bytes.as_ptr(), ptr.cast::<u8>(), cs_bytes.len());
        (rvt.unmap)(cs_arg_buf.as_void_ptr(), 0, std::ptr::null());
    }
    let cs_cl = new_command_list(
        Arc::clone(&host),
        descs,
        addrs,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
        cs_pso.as_void_ptr(),
    )
    .expect("cs cmdlist");
    unsafe {
        let vt = &*cs_cl.vtbl;
        let cp = cs_cl.as_void_ptr();
        (vt.set_compute_root_signature)(cp, rs_ptr);
        (vt.execute_indirect)(
            cp,
            cs_sig,
            3,
            cs_arg_buf.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        assert_eq!((vt.close)(cp), S_OK);
    }
    let cs_calls = host_impl.take_calls();
    let dispatches: Vec<DispatchArgs> = cs_calls
        .iter()
        .filter_map(|c| match *c {
            RecordedIndirectCall::Dispatch(_, args) => Some(args),
            _ => None,
        })
        .collect();
    assert_eq!(
        dispatches,
        vec![DispatchArgs::new(2, 1, 1), DispatchArgs::new(4, 2, 1)]
    );
    let cs_consts: Vec<Vec<u32>> = cs_calls
        .iter()
        .filter_map(|c| match c {
            RecordedIndirectCall::SetRootConstants(_, 0, w) => Some(w.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(cs_consts, vec![vec![42, 0, 0, 0], vec![77, 2, 0, 0]]);

    unsafe {
        ((*upload_arg.vtbl).unmap)(upload_arg.as_void_ptr(), 0, std::ptr::null());
        com_release(rt_tex);
        com_release(rtv_heap);
        com_release(cs_sig);
        com_release(gfx_sig);
        com_release(rs_ptr);
    }
}

#[test]
fn execute_indirect_rejects_invalid_null_oob_unaligned_closed_and_handles_zero_count() {
    let _guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&host_impl) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&host));
    let tracker = UploadTracker::default();
    let descs = Arc::new(DescriptorRegistry::new());
    let addrs = Arc::new(BufferAddressRegistry::default());
    let host_rs = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("root sig");
    let gfx_pso = make_mock_graphics_pso(&host, host_rs);

    let cl_no_pso = new_command_list(
        Arc::clone(&host),
        Arc::clone(&descs),
        Arc::clone(&addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cmdlist no pso");
    let cl = new_command_list(
        Arc::clone(&host),
        descs,
        addrs,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        gfx_pso.as_void_ptr(),
    )
    .expect("cmdlist");

    let (arg_res, _) = make_buffer_res(&host, 32, MemoryClass::Device, true, 0, &tracker);
    let (cnt_res, _) = make_buffer_res(&host, 8, MemoryClass::Device, true, 0, &tracker);
    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
            gantry_host_api::resource::TextureUsage {
                sampled: true,
                ..gantry_host_api::resource::TextureUsage::NONE
            },
        ))
        .expect("tex");
    let tex_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: tex_id,
            format: gantry_host_api::resource::Format::R8G8B8A8Unorm,
        },
        D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_R8G8B8A8_UNORM, 4, 4, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        &tracker,
    );

    let draw_sig = make_cmdsig(
        &dev,
        20,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW)],
        std::ptr::null_mut(),
    );
    let bogus = 0xDEAD_BEEFusize as *mut c_void;

    let before = snapshot_execute_indirect_telemetry();
    unsafe {
        let vt = &*cl.vtbl;
        let cp = cl.as_void_ptr();

        // Null & bogus command list pointers (never dereferenced).
        (vt.execute_indirect)(
            std::ptr::null_mut(),
            draw_sig,
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        (vt.execute_indirect)(
            bogus,
            draw_sig,
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        // Null & bogus command signature pointers.
        (vt.execute_indirect)(
            cp,
            std::ptr::null_mut(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        (vt.execute_indirect)(
            cp,
            bogus,
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        // Null, bogus, and texture argument buffers.
        (vt.execute_indirect)(
            cp,
            draw_sig,
            1,
            std::ptr::null_mut(),
            0,
            std::ptr::null_mut(),
            0,
        );
        (vt.execute_indirect)(cp, draw_sig, 1, bogus, 0, std::ptr::null_mut(), 0);
        (vt.execute_indirect)(
            cp,
            draw_sig,
            1,
            tex_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        // Bogus, texture, unaligned, OOB, and overflowing count buffer.
        (vt.execute_indirect)(cp, draw_sig, 1, arg_res.as_void_ptr(), 0, bogus, 0);
        (vt.execute_indirect)(
            cp,
            draw_sig,
            1,
            arg_res.as_void_ptr(),
            0,
            tex_res.as_void_ptr(),
            0,
        );
        (vt.execute_indirect)(
            cp,
            draw_sig,
            1,
            arg_res.as_void_ptr(),
            0,
            cnt_res.as_void_ptr(),
            2,
        );
        (vt.execute_indirect)(
            cp,
            draw_sig,
            1,
            arg_res.as_void_ptr(),
            0,
            cnt_res.as_void_ptr(),
            6,
        );
        (vt.execute_indirect)(
            cp,
            draw_sig,
            1,
            arg_res.as_void_ptr(),
            0,
            cnt_res.as_void_ptr(),
            u64::MAX,
        );
        // OOB argument span: stride=20, count=2 -> needs 20*1 + 16 = 36 > 32!
        (vt.execute_indirect)(
            cp,
            draw_sig,
            2,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        // Overflowing argument offset & count.
        (vt.execute_indirect)(
            cp,
            draw_sig,
            1,
            arg_res.as_void_ptr(),
            u64::MAX,
            std::ptr::null_mut(),
            0,
        );
        (vt.execute_indirect)(
            cp,
            draw_sig,
            u32::MAX,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        // Unaligned argument offset (2).
        (vt.execute_indirect)(
            cp,
            draw_sig,
            1,
            arg_res.as_void_ptr(),
            2,
            std::ptr::null_mut(),
            0,
        );
        // Missing graphics PSO.
        (vt.execute_indirect)(
            cl_no_pso.as_void_ptr(),
            draw_sig,
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );

        // Clean no-op: max_command_count == 0 (valid inputs -> NOT rejected, NOT recorded).
        let before_zero = snapshot_execute_indirect_telemetry();
        (vt.execute_indirect)(
            cp,
            draw_sig,
            0,
            arg_res.as_void_ptr(),
            0,
            cnt_res.as_void_ptr(),
            0,
        );
        let zero_delta = snapshot_execute_indirect_telemetry().saturating_sub(before_zero);
        assert_eq!(zero_delta.draw.recorded, 0);
        assert_eq!(zero_delta.draw.rejected, 0);

        // Close still succeeds (invalid calls never poison `Close`).
        assert_eq!((vt.close)(cp), S_OK);
        // Closed command list rejects even valid arguments.
        (vt.execute_indirect)(
            cp,
            draw_sig,
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }

    let delta = snapshot_execute_indirect_telemetry().saturating_sub(before);
    assert_eq!(delta.unknown.rejected, 4);
    assert_eq!(delta.draw.rejected, 14);
    assert_eq!(delta.draw.recorded, 0);
    assert!(host_impl.take_calls().is_empty());

    unsafe { com_release(draw_sig) };
    host.destroy_root_signature(host_rs);
}

// ── Vulkan / Lavapipe end-to-end tests ───────────────────────────────────────

fn try_create_vk_host() -> Option<Arc<dyn HostGpu>> {
    let ctx = Context::new(true, None, None).ok()?;
    let vk_host = VkHost::new(ctx).ok()?;
    if !vk_host.features().indirect_draws {
        return None;
    }
    Some(Arc::new(vk_host) as Arc<dyn HostGpu>)
}

fn build_dxbc_sig(elements: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(elements.len() as u32).to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    let str_base = 8 + elements.len() * 24;
    let mut strings = Vec::new();
    for &(name, sem_idx, sys_val, comp_ty, reg, mask) in elements {
        let name_off = str_base + strings.len();
        strings.extend_from_slice(name.as_bytes());
        strings.push(0);
        out.extend_from_slice(&(name_off as u32).to_le_bytes());
        out.extend_from_slice(&sem_idx.to_le_bytes());
        out.extend_from_slice(&sys_val.to_le_bytes());
        out.extend_from_slice(&comp_ty.to_le_bytes());
        out.extend_from_slice(&reg.to_le_bytes());
        out.push(mask);
        out.push(mask);
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out.extend_from_slice(&strings);
    out
}

fn build_dxbc_blob(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header_size = 32 + chunks.len() * 4;
    let mut offsets = Vec::with_capacity(chunks.len());
    let mut cursor = header_size;
    for (_, payload) in chunks {
        offsets.push(cursor as u32);
        cursor += 8 + payload.len();
    }
    let mut out = Vec::with_capacity(cursor);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(cursor as u32).to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    for (fourcc, payload) in chunks {
        out.extend_from_slice(*fourcc);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
    }
    out
}

fn build_shex_stream(prog_type: u16, body_words: &[u32]) -> Vec<u8> {
    let ver = (u32::from(prog_type) << 16) | (5 << 4);
    let total_dwords = (2 + body_words.len()) as u32;
    let mut out = Vec::with_capacity(total_dwords as usize * 4);
    out.extend_from_slice(&ver.to_le_bytes());
    out.extend_from_slice(&total_dwords.to_le_bytes());
    for w in body_words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn sm_op_mask(reg_type: u32, mask: u8, reg: u32) -> [u32; 2] {
    [
        2 | (u32::from(mask) << 4) | (reg_type << 12) | (1 << 20),
        reg,
    ]
}

fn sm_op_swiz(reg_type: u32, reg: u32) -> [u32; 2] {
    [
        2 | (1 << 2) | (0xE4 << 4) | (reg_type << 12) | (1 << 20),
        reg,
    ]
}

fn sm_inst_words(opcode: u16, extra_bits: u32, ops: &[u32]) -> Vec<u32> {
    let len = (1 + ops.len()) as u32;
    let mut w = vec![u32::from(opcode) | extra_bits | (len << 24)];
    w.extend_from_slice(ops);
    w
}

fn build_pos_color_dxbc() -> (Vec<u8>, Vec<u8>) {
    let vs_isgn = build_dxbc_sig(&[("POSITION", 0, 0, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let vs_osgn = build_dxbc_sig(&[("SV_Position", 0, 1, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let mut vs_body = Vec::new();
    vs_body.extend(sm_inst_words(0x5F, 0, &sm_op_mask(1, 0xF, 0)));
    vs_body.extend(sm_inst_words(0x5F, 0, &sm_op_mask(1, 0xF, 1)));
    vs_body.extend(sm_inst_words(
        0x67,
        0,
        &[sm_op_mask(2, 0xF, 0)[0], sm_op_mask(2, 0xF, 0)[1], 1],
    ));
    vs_body.extend(sm_inst_words(0x65, 0, &sm_op_mask(2, 0xF, 1)));
    vs_body.extend(sm_inst_words(
        0x36,
        0,
        &[
            sm_op_mask(2, 0xF, 0)[0],
            sm_op_mask(2, 0xF, 0)[1],
            sm_op_swiz(1, 0)[0],
            sm_op_swiz(1, 0)[1],
        ],
    ));
    vs_body.extend(sm_inst_words(
        0x36,
        0,
        &[
            sm_op_mask(2, 0xF, 1)[0],
            sm_op_mask(2, 0xF, 1)[1],
            sm_op_swiz(1, 1)[0],
            sm_op_swiz(1, 1)[1],
        ],
    ));
    vs_body.extend(sm_inst_words(0x3E, 0, &[]));
    let vs_dxbc = build_dxbc_blob(&[
        (b"ISGN", &vs_isgn),
        (b"OSGN", &vs_osgn),
        (b"SHEX", &build_shex_stream(1, &vs_body)),
    ]);

    let ps_isgn = build_dxbc_sig(&[("SV_Position", 0, 1, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let ps_osgn = build_dxbc_sig(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let mut ps_body = Vec::new();
    ps_body.extend(sm_inst_words(0x62, 2 << 11, &sm_op_mask(1, 0xF, 1)));
    ps_body.extend(sm_inst_words(0x65, 0, &sm_op_mask(2, 0xF, 0)));
    ps_body.extend(sm_inst_words(
        0x36,
        0,
        &[
            sm_op_mask(2, 0xF, 0)[0],
            sm_op_mask(2, 0xF, 0)[1],
            sm_op_swiz(1, 1)[0],
            sm_op_swiz(1, 1)[1],
        ],
    ));
    ps_body.extend(sm_inst_words(0x3E, 0, &[]));
    let ps_dxbc = build_dxbc_blob(&[
        (b"ISGN", &ps_isgn),
        (b"OSGN", &ps_osgn),
        (b"SHEX", &build_shex_stream(0, &ps_body)),
    ]);
    (vs_dxbc, ps_dxbc)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkVertex {
    pos: [f32; 4],
    color: [f32; 4],
}

unsafe fn create_pos_color_pso(dev: &ComPtr<ID3D12Device>) -> (*mut c_void, *mut c_void) {
    let (vs_dxbc, ps_dxbc) = build_pos_color_dxbc();
    let dvt = unsafe { &*dev.vtbl };
    let dp = dev.as_void_ptr();

    let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
        num_parameters: 0,
        p_parameters: std::ptr::null(),
        num_static_samplers: 0,
        p_static_samplers: std::ptr::null(),
        flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
    };
    let mut rs_blob: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_serialize_root_signature(
                &rs_desc,
                D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut rs_blob,
                std::ptr::null_mut(),
            )
        },
        S_OK
    );
    let blob_vt = unsafe { &*(*(rs_blob as *const crate::blob::ID3DBlob)).vtbl };
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_root_signature)(
                dp,
                0,
                (blob_vt.get_buffer_pointer)(rs_blob),
                (blob_vt.get_buffer_size)(rs_blob),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            )
        },
        S_OK
    );
    unsafe { com_release(rs_blob) };

    let input_elems = [
        D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"POSITION".as_ptr().cast::<u8>(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
        D3D12_INPUT_ELEMENT_DESC {
            semantic_name: c"COLOR".as_ptr().cast::<u8>(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 16,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        },
    ];
    let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        ds: Default::default(),
        hs: Default::default(),
        gs: Default::default(),
        stream_output: Default::default(),
        ib_strip_cut_value: 0,
        cached_pso: Default::default(),
        root_signature: rs_ptr,
        vs: D3D12_SHADER_BYTECODE {
            shader_bytecode: vs_dxbc.as_ptr().cast(),
            byte_length: vs_dxbc.len(),
        },
        ps: D3D12_SHADER_BYTECODE {
            shader_bytecode: ps_dxbc.as_ptr().cast(),
            byte_length: ps_dxbc.len(),
        },
        blend_state: Default::default(),
        sample_mask: u32::MAX,
        rasterizer_state: Default::default(),
        depth_stencil_state: Default::default(),
        input_layout: D3D12_INPUT_LAYOUT_DESC {
            input_element_descs: input_elems.as_ptr(),
            num_elements: input_elems.len() as u32,
        },
        primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        num_render_targets: 1,
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: 0,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        node_mask: 0,
        flags: 0,
    };
    pso_desc.blend_state.render_target[0].render_target_write_mask = 0xF;
    pso_desc.rasterizer_state.cull_mode = 1; // D3D12_CULL_MODE_NONE

    let mut pso_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_graphics_pipeline_state)(
                dp,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr,
            )
        },
        S_OK
    );
    (rs_ptr, pso_ptr)
}

unsafe fn create_committed_buf(
    dev: &ComPtr<ID3D12Device>,
    heap_type: u32,
    bytes: u64,
    flags: u32,
    initial_state: u32,
) -> *mut c_void {
    let dvt = unsafe { &*dev.vtbl };
    let hp = D3D12_HEAP_PROPERTIES::new(heap_type);
    let mut ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource)(
                dev.as_void_ptr(),
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(bytes, flags),
                initial_state,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut ptr,
            )
        },
        S_OK
    );
    ptr
}

unsafe fn write_upload_bytes(res: *mut c_void, data: &[u8]) {
    let vt = unsafe { &*(*(res as *const ID3D12Resource)).vtbl };
    let mut mapped: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { (vt.map)(res, 0, std::ptr::null(), &mut mapped) },
        S_OK
    );
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), mapped.cast::<u8>(), data.len());
        (vt.unmap)(res, 0, std::ptr::null());
    }
}

unsafe fn read_readback_bytes(res: *mut c_void, len: usize) -> Vec<u8> {
    let vt = unsafe { &*(*(res as *const ID3D12Resource)).vtbl };
    let mut mapped: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { (vt.map)(res, 0, std::ptr::null(), &mut mapped) },
        S_OK
    );
    let mut out = vec![0u8; len];
    unsafe {
        std::ptr::copy_nonoverlapping(mapped.cast::<u8>(), out.as_mut_ptr(), len);
        (vt.unmap)(res, 0, std::ptr::null());
    }
    out
}

unsafe fn render_indirect_graphics_scene(
    host: Arc<dyn HostGpu>,
    indexed: bool,
    use_upload_arg_directly: bool,
    count_value: Option<u32>,
) -> Vec<u8> {
    const W: u32 = 64;
    const H: u32 = 64;
    const ROW_PITCH: u32 = W * 4;
    const RB_BYTES: u64 = (ROW_PITCH * H) as u64;

    let dev = create_device(Arc::clone(&host));
    let dvt = unsafe { &*dev.vtbl };
    let dp = dev.as_void_ptr();

    let (rs_ptr, pso_ptr) = unsafe { create_pos_color_pso(&dev) };

    let mut queue_ptr: *mut c_void = std::ptr::null_mut();
    let qdesc = D3D12_COMMAND_QUEUE_DESC {
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        ..Default::default()
    };
    assert_eq!(
        unsafe { (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr) },
        S_OK
    );
    let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            )
        },
        S_OK
    );
    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc_ptr,
                pso_ptr,
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let mut fence_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_fence)(
                dp,
                0,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr,
            )
        },
        S_OK
    );

    let mut rtv_heap: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_descriptor_heap)(
                dp,
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    num_descriptors: 1,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    node_mask: 0,
                },
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut rtv_heap,
            )
        },
        S_OK
    );

    let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
    let mut rt_tex: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::texture_2d(
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    u64::from(W),
                    H,
                    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ),
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut rt_tex,
            )
        },
        S_OK
    );
    let rtv_vt = unsafe { &*(*(rtv_heap as *const crate::heap::ID3D12DescriptorHeap)).vtbl };
    let rtv_handle = unsafe { (rtv_vt.get_cpu_handle)(rtv_heap) };
    unsafe { (dvt.create_render_target_view)(dp, rt_tex, std::ptr::null(), rtv_handle) };

    let color = if indexed {
        [0.0f32, 1.0, 1.0, 1.0] // cyan for indexed
    } else {
        [0.0f32, 1.0, 0.0, 1.0] // green for non-indexed
    };
    let vertices = [
        VkVertex {
            pos: [-0.8, -0.8, 0.5, 1.0],
            color,
        },
        VkVertex {
            pos: [0.8, -0.8, 0.5, 1.0],
            color,
        },
        VkVertex {
            pos: [0.8, 0.8, 0.5, 1.0],
            color,
        },
        VkVertex {
            pos: [-0.8, 0.8, 0.5, 1.0],
            color,
        },
    ];
    let vb_bytes = std::mem::size_of_val(&vertices) as u64;
    let vb_upload = unsafe {
        create_committed_buf(
            &dev,
            D3D12_HEAP_TYPE_UPLOAD,
            vb_bytes,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
    };
    let vb_default = unsafe {
        create_committed_buf(
            &dev,
            D3D12_HEAP_TYPE_DEFAULT,
            vb_bytes,
            0,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
    };
    unsafe {
        write_upload_bytes(
            vb_upload,
            std::slice::from_raw_parts(vertices.as_ptr().cast::<u8>(), vb_bytes as usize),
        );
    }

    let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let ib_bytes = std::mem::size_of_val(&indices) as u64;
    let ib_upload = unsafe {
        create_committed_buf(
            &dev,
            D3D12_HEAP_TYPE_UPLOAD,
            ib_bytes,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
    };
    let ib_default = unsafe {
        create_committed_buf(
            &dev,
            D3D12_HEAP_TYPE_DEFAULT,
            ib_bytes,
            0,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
    };
    unsafe {
        write_upload_bytes(
            ib_upload,
            std::slice::from_raw_parts(indices.as_ptr().cast::<u8>(), ib_bytes as usize),
        );
    }

    let (cmd_sig, arg_payload): (*mut c_void, Vec<u8>) = if indexed {
        let sig = make_cmdsig(
            &dev,
            20,
            &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED)],
            std::ptr::null_mut(),
        );
        let words = [6u32, 1u32, 0u32, 0u32, 0u32];
        (sig, words.iter().flat_map(|w| w.to_le_bytes()).collect())
    } else {
        let sig = make_cmdsig(
            &dev,
            16,
            &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW)],
            std::ptr::null_mut(),
        );
        let words = [3u32, 1u32, 0u32, 0u32];
        (sig, words.iter().flat_map(|w| w.to_le_bytes()).collect())
    };

    let arg_upload = unsafe {
        create_committed_buf(
            &dev,
            D3D12_HEAP_TYPE_UPLOAD,
            64,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
    };
    unsafe { write_upload_bytes(arg_upload, &arg_payload) };
    let arg_default = unsafe {
        create_committed_buf(
            &dev,
            D3D12_HEAP_TYPE_DEFAULT,
            64,
            0,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
    };

    let (cnt_upload, cnt_default) = if let Some(cnt) = count_value {
        let cu = unsafe {
            create_committed_buf(
                &dev,
                D3D12_HEAP_TYPE_UPLOAD,
                16,
                0,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )
        };
        unsafe { write_upload_bytes(cu, &cnt.to_le_bytes()) };
        let cd = unsafe {
            create_committed_buf(
                &dev,
                D3D12_HEAP_TYPE_DEFAULT,
                16,
                0,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )
        };
        (Some(cu), Some(cd))
    } else {
        (None, None)
    };

    let readback_buf = unsafe {
        create_committed_buf(
            &dev,
            D3D12_HEAP_TYPE_READBACK,
            RB_BYTES,
            0,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
    };

    let cl_vt = unsafe { &*(*(cl_ptr as *const ID3D12GraphicsCommandList)).vtbl };
    let vb_va = unsafe {
        let vt = &*(*(vb_default as *const ID3D12Resource)).vtbl;
        (vt.get_gpu_virtual_address)(vb_default)
    };
    let ib_va = unsafe {
        let vt = &*(*(ib_default as *const ID3D12Resource)).vtbl;
        (vt.get_gpu_virtual_address)(ib_default)
    };

    unsafe {
        (cl_vt.copy_buffer_region)(cl_ptr, vb_default, 0, vb_upload, 0, vb_bytes);
        (cl_vt.copy_buffer_region)(cl_ptr, ib_default, 0, ib_upload, 0, ib_bytes);
        if !use_upload_arg_directly {
            (cl_vt.copy_buffer_region)(
                cl_ptr,
                arg_default,
                0,
                arg_upload,
                0,
                arg_payload.len() as u64,
            );
        }
        if let (Some(cu), Some(cd)) = (cnt_upload, cnt_default) {
            (cl_vt.copy_buffer_region)(cl_ptr, cd, 0, cu, 0, 4);
        }

        let mut barriers = vec![
            D3D12_RESOURCE_BARRIER::transition(
                rt_tex,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                vb_default,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                ib_default,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_INDEX_BUFFER,
            ),
        ];
        if !use_upload_arg_directly {
            barriers.push(D3D12_RESOURCE_BARRIER::transition(
                arg_default,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            ));
        }
        if let Some(cd) = cnt_default {
            barriers.push(D3D12_RESOURCE_BARRIER::transition(
                cd,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            ));
        }
        (cl_vt.resource_barrier)(cl_ptr, barriers.len() as u32, barriers.as_ptr());

        let clear = [0.0f32, 0.0, 0.25, 1.0]; // dark blue [0, 0, 64, 255]
        (cl_vt.om_set_render_targets)(cl_ptr, 1, &rtv_handle, 1, std::ptr::null());
        (cl_vt.clear_render_target_view)(cl_ptr, rtv_handle, &clear, 0, std::ptr::null());
        let vp = D3D12_VIEWPORT {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let sc = D3D12_RECT {
            left: 0,
            top: 0,
            right: W as i32,
            bottom: H as i32,
        };
        (cl_vt.rs_set_viewports)(cl_ptr, 1, &vp);
        (cl_vt.rs_set_scissor_rects)(cl_ptr, 1, &sc);
        (cl_vt.set_graphics_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.ia_set_primitive_topology)(cl_ptr, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        let vbv = D3D12_VERTEX_BUFFER_VIEW {
            buffer_location: vb_va,
            size_in_bytes: vb_bytes as u32,
            stride_in_bytes: std::mem::size_of::<VkVertex>() as u32,
        };
        (cl_vt.ia_set_vertex_buffers)(cl_ptr, 0, 1, &vbv);
        if indexed {
            let ibv = D3D12_INDEX_BUFFER_VIEW {
                buffer_location: ib_va,
                size_in_bytes: ib_bytes as u32,
                format: DXGI_FORMAT_R32_UINT,
            };
            (cl_vt.ia_set_index_buffer)(cl_ptr, &ibv);
        }

        let arg_buf_ptr = if use_upload_arg_directly {
            arg_upload
        } else {
            arg_default
        };
        let cnt_buf_ptr = cnt_default.unwrap_or(std::ptr::null_mut());
        (cl_vt.execute_indirect)(cl_ptr, cmd_sig, 1, arg_buf_ptr, 0, cnt_buf_ptr, 0);

        let b_copy = [D3D12_RESOURCE_BARRIER::transition(
            rt_tex,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_copy.as_ptr());
        let src_loc = D3D12_TEXTURE_COPY_LOCATION::subresource(rt_tex, 0);
        let dst_loc = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(
            readback_buf,
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                offset: 0,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                width: W,
                height: H,
                depth: 1,
                row_pitch: ROW_PITCH,
            },
        );
        (cl_vt.copy_texture_region)(cl_ptr, &dst_loc, 0, 0, 0, &src_loc, std::ptr::null());
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const crate::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const crate::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );
    }

    let pixels = unsafe { read_readback_bytes(readback_buf, RB_BYTES as usize) };

    unsafe {
        com_release(readback_buf);
        if let Some(cd) = cnt_default {
            com_release(cd);
        }
        if let Some(cu) = cnt_upload {
            com_release(cu);
        }
        com_release(arg_default);
        com_release(arg_upload);
        com_release(cmd_sig);
        com_release(ib_default);
        com_release(ib_upload);
        com_release(vb_default);
        com_release(vb_upload);
        com_release(rt_tex);
        com_release(rtv_heap);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
        com_release(pso_ptr);
        com_release(rs_ptr);
    }
    drop(dev);
    pixels
}

fn pixel_at(pixels: &[u8], x: usize, y: usize, width: usize) -> [u8; 4] {
    let off = (y * width + x) * 4;
    [
        pixels[off],
        pixels[off + 1],
        pixels[off + 2],
        pixels[off + 3],
    ]
}

#[test]
fn vk_execute_indirect_draw_renders_expected_pixels() {
    let _guard = VK_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _telemetry_guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let Some(host) = try_create_vk_host() else {
        return;
    };
    let baseline = validation_errors();
    // 1. DEFAULT indirect buffer path.
    let pixels = unsafe { render_indirect_graphics_scene(Arc::clone(&host), false, false, None) };
    let center = pixel_at(&pixels, 32, 32, 64);
    let corner = pixel_at(&pixels, 0, 0, 64);
    assert!(
        center[1] >= 250 && center[0] <= 5 && center[2] <= 5,
        "expected green center pixel from indirect Draw, got {center:?}"
    );
    assert!(
        corner[2].abs_diff(64) <= 2 && corner[1] <= 5,
        "expected dark-blue clear corner pixel, got {corner:?}"
    );

    // 2. Direct UPLOAD indirect buffer path (verifies scratch indirect staging fallback).
    let pixels_up = unsafe { render_indirect_graphics_scene(Arc::clone(&host), false, true, None) };
    let center_up = pixel_at(&pixels_up, 32, 32, 64);
    assert!(
        center_up[1] >= 250 && center_up[0] <= 5 && center_up[2] <= 5,
        "expected green center pixel from UPLOAD-heap indirect Draw, got {center_up:?}"
    );

    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
fn vk_execute_indirect_draw_indexed_renders_expected_geometry() {
    let _guard = VK_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _telemetry_guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let Some(host) = try_create_vk_host() else {
        return;
    };
    let baseline = validation_errors();
    let pixels = unsafe { render_indirect_graphics_scene(Arc::clone(&host), true, false, None) };
    // Indexed quad covers both lower-right and upper-left interior pixels with cyan [0, 255, 255, 255].
    let upper_left = pixel_at(&pixels, 16, 16, 64);
    let lower_right = pixel_at(&pixels, 48, 48, 64);
    let corner = pixel_at(&pixels, 0, 0, 64);
    assert!(
        upper_left[0] <= 5 && upper_left[1] >= 250 && upper_left[2] >= 250,
        "expected cyan upper-left interior pixel from indirect DrawIndexed, got {upper_left:?}"
    );
    assert!(
        lower_right[0] <= 5 && lower_right[1] >= 250 && lower_right[2] >= 250,
        "expected cyan lower-right interior pixel from indirect DrawIndexed, got {lower_right:?}"
    );
    assert!(
        corner[2].abs_diff(64) <= 2 && corner[1] <= 5,
        "expected dark-blue clear corner pixel, got {corner:?}"
    );

    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
fn vk_execute_indirect_count_buffer_respects_zero_and_one() {
    let _guard = VK_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _telemetry_guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let Some(host) = try_create_vk_host() else {
        return;
    };
    let baseline = validation_errors();

    // Count = 0 -> draws nothing, center stays dark blue clear color [0, 0, 64, 255].
    let pixels_zero =
        unsafe { render_indirect_graphics_scene(Arc::clone(&host), false, false, Some(0)) };
    let center_zero = pixel_at(&pixels_zero, 32, 32, 64);
    assert!(
        center_zero[0] <= 5 && center_zero[1] <= 5 && center_zero[2].abs_diff(64) <= 2,
        "expected untouched clear color for count=0, got {center_zero:?}"
    );

    // Count = 1 -> draws green triangle at center.
    let pixels_one =
        unsafe { render_indirect_graphics_scene(Arc::clone(&host), false, false, Some(1)) };
    let center_one = pixel_at(&pixels_one, 32, 32, 64);
    assert!(
        center_one[1] >= 250 && center_one[0] <= 5 && center_one[2] <= 5,
        "expected green center pixel for count=1, got {center_one:?}"
    );

    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

fn encode_mubuf(
    opcode: u32,
    vdata: u32,
    vaddr: u32,
    srsrc_base: u32,
    offset: u16,
    offen: bool,
) -> [u32; 2] {
    let null_soffset = gfx10_spv::gfx10::NULL as u32;
    let w0 = 0xE000_0000 | (opcode << 18) | u32::from(offset) | if offen { 1 << 12 } else { 0 };
    let w1 = (null_soffset << 24) | ((srsrc_base / 4) << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

fn build_indirect_compute_nyxs() -> Vec<u8> {
    let mut words = Vec::new();
    words.push(0x3404_0082); // v_lshlrev_b32 v2, 2, v0
    words.extend(encode_mubuf(0x0C, 1, 2, 4, 0, true)); // buffer_load_dword v1, v2, s[4:7] offen
    words.push(0x4A02_0200); // v_add_nc_u32 v1, s0, v1
    words.push(0x4A02_0201); // v_add_nc_u32 v1, s1, v1
    words.push(0x4A02_0300); // v_add_nc_u32 v1, v0, v1
    words.extend(encode_mubuf(0x1C, 1, 2, 8, 0, true)); // buffer_store_dword v1, v2, s[8:11] offen
    words.push(0xBF81_0000); // s_endpgm
    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();

    NyxsShaderPackage {
        stage: ShaderStage::Compute,
        workgroup: [64, 1, 1],
        code,
        inputs: vec![NyxsInput {
            is_sgpr: false,
            reg: 0,
            kind: NyxsInputKind::ThreadIdInGroup(0),
        }],
        exports: Vec::new(),
        root_shapes: vec![
            NyxsRootShape::Constants(2),
            NyxsRootShape::Descriptor,
            NyxsRootShape::Descriptor,
        ],
        sgpr_bindings: vec![
            (0, NyxsSgprBinding::Constant { field: 0, dword: 0 }),
            (1, NyxsSgprBinding::Constant { field: 0, dword: 1 }),
            (4, NyxsSgprBinding::Descriptor { field: 1, dword: 0 }),
            (5, NyxsSgprBinding::Descriptor { field: 1, dword: 1 }),
            (6, NyxsSgprBinding::Descriptor { field: 1, dword: 2 }),
            (7, NyxsSgprBinding::Descriptor { field: 1, dword: 3 }),
            (8, NyxsSgprBinding::Descriptor { field: 2, dword: 0 }),
            (9, NyxsSgprBinding::Descriptor { field: 2, dword: 1 }),
            (10, NyxsSgprBinding::Descriptor { field: 2, dword: 2 }),
            (11, NyxsSgprBinding::Descriptor { field: 2, dword: 3 }),
        ],
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: false,
        has_static_samplers: false,
    }
    .encode()
}

unsafe fn run_vk_indirect_dispatch(
    host: Arc<dyn HostGpu>,
    count_value: Option<u32>,
    xbox_ext_0x69: bool,
) -> ([u32; 64], [u32; 64]) {
    let dev = if xbox_ext_0x69 {
        create_device_with_callbacks_and_origin(
            Arc::clone(&host),
            None,
            None,
            None,
            None,
            None,
            DeviceOrigin::Xbox,
        )
    } else {
        create_device(Arc::clone(&host))
    };

    const LANES: usize = 64;
    const BYTES: u64 = (LANES as u64) * 4;
    const C0: u32 = 0x2000;
    const C1: u32 = 13;

    let input_words: [u32; LANES] = std::array::from_fn(|i| (i as u32 * 5) + 17);
    let mut output_words = [0u32; LANES];

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr,
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            ),
            S_OK
        );
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_fence)(
                dp,
                0,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr
            ),
            S_OK
        );

        let input_upload = create_committed_buf(
            &dev,
            D3D12_HEAP_TYPE_UPLOAD,
            BYTES,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let zero_upload = create_committed_buf(
            &dev,
            D3D12_HEAP_TYPE_UPLOAD,
            BYTES,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let srv_buf = create_committed_buf(
            &dev,
            D3D12_HEAP_TYPE_DEFAULT,
            BYTES,
            0,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let uav_buf = create_committed_buf(
            &dev,
            D3D12_HEAP_TYPE_DEFAULT,
            BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let readback_buf = create_committed_buf(
            &dev,
            D3D12_HEAP_TYPE_READBACK,
            BYTES,
            0,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let arg_upload = create_committed_buf(
            &dev,
            D3D12_HEAP_TYPE_UPLOAD,
            64,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let arg_default = create_committed_buf(
            &dev,
            D3D12_HEAP_TYPE_DEFAULT,
            64,
            0,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let (cnt_upload, cnt_default) = if let Some(cnt) = count_value {
            let cu = create_committed_buf(
                &dev,
                D3D12_HEAP_TYPE_UPLOAD,
                16,
                0,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            write_upload_bytes(cu, &cnt.to_le_bytes());
            let cd = create_committed_buf(
                &dev,
                D3D12_HEAP_TYPE_DEFAULT,
                16,
                0,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            (Some(cu), Some(cd))
        } else {
            (None, None)
        };

        write_upload_bytes(
            input_upload,
            std::slice::from_raw_parts(input_words.as_ptr().cast::<u8>(), BYTES as usize),
        );
        let zeros = [0u8; BYTES as usize];
        write_upload_bytes(zero_upload, &zeros);
        let dispatch_words = [1u32, 1u32, 1u32];
        let dispatch_bytes: Vec<u8> = dispatch_words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        write_upload_bytes(arg_upload, &dispatch_bytes);

        let rs_ptr = make_root_sig(
            &dev,
            vec![
                RootParamMeta::Constants {
                    shader_register: 0,
                    register_space: 0,
                    dword_count: 2,
                },
                RootParamMeta::Srv {
                    shader_register: 0,
                    register_space: 0,
                },
                RootParamMeta::Uav {
                    shader_register: 0,
                    register_space: 0,
                },
            ],
        );

        let nyxs = build_indirect_compute_nyxs();
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: nyxs.as_ptr().cast(),
                byte_length: nyxs.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_compute_pipeline_state)(
                dp,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr,
            ),
            S_OK
        );

        let disp_sig = make_cmdsig(
            &dev,
            12,
            &[arg_simple(if xbox_ext_0x69 {
                D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105
            } else {
                D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH
            })],
            std::ptr::null_mut(),
        );

        let srv_va = {
            let vt = &*(*(srv_buf as *const ID3D12Resource)).vtbl;
            (vt.get_gpu_virtual_address)(srv_buf)
        };
        let uav_va = {
            let vt = &*(*(uav_buf as *const ID3D12Resource)).vtbl;
            (vt.get_gpu_virtual_address)(uav_buf)
        };

        let b_copy_in = [
            D3D12_RESOURCE_BARRIER::transition(
                srv_buf,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                uav_buf,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ),
        ];
        let mut b_prep = vec![
            D3D12_RESOURCE_BARRIER::transition(
                srv_buf,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                uav_buf,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            D3D12_RESOURCE_BARRIER::transition(
                arg_default,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            ),
        ];
        if let Some(cd) = cnt_default {
            b_prep.push(D3D12_RESOURCE_BARRIER::transition(
                cd,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            ));
        }
        let b_rb = [D3D12_RESOURCE_BARRIER::transition(
            uav_buf,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        let consts = [C0, C1];
        let cnt_ptr = cnt_default.unwrap_or(std::ptr::null_mut());

        if xbox_ext_0x69 {
            let xvt = &*(*(cl_ptr as *const ID3D12GraphicsCommandList)).vtbl as *const _
                as *const ID3D12XboxGraphicsCommandListVtbl;
            let xvt = &*xvt;
            (xvt.resource_barrier)(cl_ptr, b_copy_in.len() as u32, b_copy_in.as_ptr());
            (xvt.copy_buffer_region)(cl_ptr, srv_buf, 0, input_upload, 0, BYTES);
            (xvt.copy_buffer_region)(cl_ptr, uav_buf, 0, zero_upload, 0, BYTES);
            (xvt.copy_buffer_region)(cl_ptr, arg_default, 0, arg_upload, 0, 12);
            if let (Some(cu), Some(cd)) = (cnt_upload, cnt_default) {
                (xvt.copy_buffer_region)(cl_ptr, cd, 0, cu, 0, 4);
            }
            (xvt.resource_barrier)(cl_ptr, b_prep.len() as u32, b_prep.as_ptr());
            (xvt.set_pipeline_state)(cl_ptr, pso_ptr);
            (xvt.set_compute_root_signature)(cl_ptr, rs_ptr);
            (xvt.set_compute_root_32bit_constants)(cl_ptr, 0, 2, consts.as_ptr().cast(), 0);
            (xvt.set_compute_root_shader_resource_view)(cl_ptr, 1, srv_va);
            (xvt.set_compute_root_unordered_access_view)(cl_ptr, 2, uav_va);
            (xvt.execute_indirect)(cl_ptr, disp_sig, 1, arg_default, 0, cnt_ptr, 0);
            (xvt.resource_barrier)(cl_ptr, 1, b_rb.as_ptr());
            (xvt.copy_buffer_region)(cl_ptr, readback_buf, 0, uav_buf, 0, BYTES);
            assert_eq!((xvt.close)(cl_ptr), S_OK);
        } else {
            let cl_vt = &*(*(cl_ptr as *const ID3D12GraphicsCommandList)).vtbl;
            (cl_vt.resource_barrier)(cl_ptr, b_copy_in.len() as u32, b_copy_in.as_ptr());
            (cl_vt.copy_buffer_region)(cl_ptr, srv_buf, 0, input_upload, 0, BYTES);
            (cl_vt.copy_buffer_region)(cl_ptr, uav_buf, 0, zero_upload, 0, BYTES);
            (cl_vt.copy_buffer_region)(cl_ptr, arg_default, 0, arg_upload, 0, 12);
            if let (Some(cu), Some(cd)) = (cnt_upload, cnt_default) {
                (cl_vt.copy_buffer_region)(cl_ptr, cd, 0, cu, 0, 4);
            }
            (cl_vt.resource_barrier)(cl_ptr, b_prep.len() as u32, b_prep.as_ptr());
            (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
            (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
            (cl_vt.set_compute_root_32bit_constants)(cl_ptr, 0, 2, consts.as_ptr().cast(), 0);
            (cl_vt.set_compute_root_shader_resource_view)(cl_ptr, 1, srv_va);
            (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 2, uav_va);
            (cl_vt.execute_indirect)(cl_ptr, disp_sig, 1, arg_default, 0, cnt_ptr, 0);
            (cl_vt.resource_barrier)(cl_ptr, 1, b_rb.as_ptr());
            (cl_vt.copy_buffer_region)(cl_ptr, readback_buf, 0, uav_buf, 0, BYTES);
            assert_eq!((cl_vt.close)(cl_ptr), S_OK);
        }

        let q_vt = &*(*(queue_ptr as *const crate::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const crate::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let out_bytes = read_readback_bytes(readback_buf, BYTES as usize);
        for (lane, dst) in output_words.iter_mut().enumerate() {
            *dst = u32::from_le_bytes(out_bytes[lane * 4..lane * 4 + 4].try_into().unwrap());
        }

        com_release(disp_sig);
        com_release(pso_ptr);
        com_release(rs_ptr);
        if let Some(cd) = cnt_default {
            com_release(cd);
        }
        if let Some(cu) = cnt_upload {
            com_release(cu);
        }
        com_release(arg_default);
        com_release(arg_upload);
        com_release(readback_buf);
        com_release(uav_buf);
        com_release(srv_buf);
        com_release(zero_upload);
        com_release(input_upload);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
    }

    drop(dev);
    (input_words, output_words)
}

#[test]
fn vk_execute_indirect_dispatch_writes_expected_uav_output() {
    let _guard = VK_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _telemetry_guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let Some(host) = try_create_vk_host() else {
        return;
    };
    let baseline = validation_errors();
    const C0: u32 = 0x2000;
    const C1: u32 = 13;

    // 1. Uncounted single indirect Dispatch (`HostGpu::dispatch_indirect`).
    let (input_words, out_uncounted) =
        unsafe { run_vk_indirect_dispatch(Arc::clone(&host), None, false) };
    for lane in 0..64 {
        let expected = input_words[lane]
            .wrapping_add(C0)
            .wrapping_add(C1)
            .wrapping_add(lane as u32);
        assert_eq!(
            out_uncounted[lane], expected,
            "uncounted lane {lane} mismatch: got {:#x}, expected {expected:#x}",
            out_uncounted[lane]
        );
    }

    // 2. Counted indirect Dispatch (`HostGpu::dispatch_indirect_ex` with count 0 vs 1).
    if host.features().indirect_dispatch_count {
        let (_, out_zero) = unsafe { run_vk_indirect_dispatch(Arc::clone(&host), Some(0), false) };
        assert!(
            out_zero.iter().all(|&v| v == 0),
            "expected all-zero UAV output for counted dispatch count=0"
        );
        let (in_one, out_one) =
            unsafe { run_vk_indirect_dispatch(Arc::clone(&host), Some(1), false) };
        for lane in 0..64 {
            let expected = in_one[lane]
                .wrapping_add(C0)
                .wrapping_add(C1)
                .wrapping_add(lane as u32);
            assert_eq!(
                out_one[lane], expected,
                "counted(1) lane {lane} mismatch: got {:#x}, expected {expected:#x}",
                out_one[lane]
            );
        }
    }

    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
fn vk_execute_indirect_xbox_ext_0x69_writes_expected_uav_output() {
    let _vk_guard = VK_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let _telemetry_guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let Some(host) = try_create_vk_host() else {
        return;
    };
    let baseline = validation_errors();
    const C0: u32 = 0x2000;
    const C1: u32 = 13;

    // Compute-only pipeline (no graphics PSO, no render pass, no mesh shader) proves `0x69`
    // executes as a compute indirect dispatch rather than being misrouted to graphics/mesh.
    let before = snapshot_execute_indirect_telemetry();
    let (input_words, out_uncounted) =
        unsafe { run_vk_indirect_dispatch(Arc::clone(&host), None, true) };
    let delta_uncounted = snapshot_execute_indirect_telemetry().saturating_sub(before);
    assert_eq!(delta_uncounted.xbox_ext.recorded, 1);
    assert_eq!(delta_uncounted.xbox_ext.rejected, 0);
    assert_eq!(delta_uncounted.dispatch.recorded, 0);
    for lane in 0..64 {
        let expected = input_words[lane]
            .wrapping_add(C0)
            .wrapping_add(C1)
            .wrapping_add(lane as u32);
        assert_eq!(
            out_uncounted[lane], expected,
            "xbox_ext 0x69 uncounted lane {lane} mismatch: got {:#x}, expected {expected:#x}",
            out_uncounted[lane]
        );
    }

    if host.features().indirect_dispatch_count {
        let before_counted = snapshot_execute_indirect_telemetry();
        let (_, out_zero) = unsafe { run_vk_indirect_dispatch(Arc::clone(&host), Some(0), true) };
        assert!(
            out_zero.iter().all(|&v| v == 0),
            "expected all-zero UAV output for xbox_ext 0x69 counted dispatch count=0"
        );
        let (in_one, out_one) =
            unsafe { run_vk_indirect_dispatch(Arc::clone(&host), Some(1), true) };
        let delta_counted = snapshot_execute_indirect_telemetry().saturating_sub(before_counted);
        assert_eq!(delta_counted.xbox_ext.recorded, 2);
        assert_eq!(delta_counted.xbox_ext.rejected, 0);
        for lane in 0..64 {
            let expected = in_one[lane]
                .wrapping_add(C0)
                .wrapping_add(C1)
                .wrapping_add(lane as u32);
            assert_eq!(
                out_one[lane], expected,
                "xbox_ext 0x69 counted(1) lane {lane} mismatch: got {:#x}, expected {expected:#x}",
                out_one[lane]
            );
        }
    }

    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

#[test]
fn xbox_execute_indirect_unrooted_bda_guard_compute_graphics_and_desktop_unaffected() {
    use crate::cmdlist::draws::{cmd_ia_set_primitive_topology, cmd_set_pipeline_state};
    use crate::cmdlist::indirect::cmd_execute_indirect;
    use crate::cmdlist::roots::{cmd_set_compute_root_signature, cmd_set_graphics_root_signature};
    use crate::cmdlist::{cmd_close, cmd_reset_inner};
    use crate::pipeline::{ComputeSpirvMeta, new_compute_pipeline_with_meta};
    use crate::root_sig::new_root_signature;
    use crate::trace::snapshot_gpu_execution_milestones;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _telemetry_guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    fn spv_inst(opcode: u32, operands: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(operands.len() + 1);
        out.push((((operands.len() + 1) as u32) << 16) | (opcode & 0xFFFF));
        out.extend_from_slice(operands);
        out
    }

    fn make_stage_spv(model: u32, unrooted: bool) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, 32, 0];
        w.extend(spv_inst(15, &[model, 1, u32::from_le_bytes(*b"main"), 0]));
        w.extend(spv_inst(19, &[4]));
        w.extend(spv_inst(33, &[5, 4]));
        w.extend(spv_inst(21, &[2, 32, 0]));
        w.extend(spv_inst(21, &[6, 64, 0]));
        w.extend(spv_inst(32, &[3, 5349, 2]));
        w.extend(spv_inst(43, &[6, 7, 0x1000, 0]));
        w.extend(spv_inst(54, &[4, 1, 0, 5]));
        w.extend(spv_inst(248, &[8]));
        if unrooted {
            w.extend(spv_inst(120, &[3, 9, 7]));
            w.extend(spv_inst(61, &[2, 10, 9, 2, 4]));
        }
        w.extend(spv_inst(253, &[]));
        w.extend(spv_inst(56, &[]));
        w
    }

    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let descriptors = Arc::new(DescriptorRegistry::default());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let tracker = UploadTracker::default();

    let rs_meta = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        }],
        static_samplers: Vec::new(),
    };
    let rs_id = crate::root_sig_host::create_on_host(&rs_meta, &*host).expect("rs");
    let rs_com = new_root_signature(
        Arc::clone(&host),
        rs_id,
        rs_meta.parameters,
        rs_meta.static_samplers,
    );

    let unrooted_cs_id = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            gantry_host_api::pipeline::ShaderDesc::new(
                ShaderStage::Compute,
                gantry_host_api::pipeline::ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .expect("unrooted cs");
    let unrooted_cs_pso = new_compute_pipeline_with_meta(
        Arc::clone(&host),
        unrooted_cs_id,
        ComputeSpirvMeta {
            workgroup_size: [64, 1, 1],
            uses_unrooted_bda: true,
            ..ComputeSpirvMeta::default()
        },
    );
    let rooted_cs_pso = make_mock_compute_pso(&host, rs_id);

    let make_gfx_pso = |unrooted: bool| {
        new_graphics_pipeline(
            Arc::clone(&host),
            GraphicsPipelineTemplate::new(
                rs_id,
                Arc::new(make_stage_spv(0, unrooted)),
                Arc::new(make_stage_spv(4, false)),
                Vec::new(),
                Vec::new(),
                vec![gantry_host_api::pipeline::RenderTargetState::new(
                    gantry_host_api::resource::Format::R8G8B8A8Unorm,
                )],
                None,
                Default::default(),
                Default::default(),
                1,
                PrimitiveTopology::TriangleList,
                None,
                None,
                crate::pipeline::GraphicsVariantCache::new(),
                None,
            ),
        )
    };
    let unrooted_gfx_pso = make_gfx_pso(true);
    assert!(unrooted_gfx_pso.state.uses_unrooted_bda);
    let rooted_gfx_pso = make_gfx_pso(false);
    assert!(!rooted_gfx_pso.state.uses_unrooted_bda);

    let rtv_tex = host
        .create_texture(&TextureDesc::texture_2d(
            32,
            32,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
            gantry_host_api::resource::TextureUsage {
                render_target: true,
                ..gantry_host_api::resource::TextureUsage::NONE
            },
        ))
        .expect("rtv tex");
    let rtv_view = host
        .create_texture_view(&TextureViewDesc {
            texture: rtv_tex,
            format: gantry_host_api::resource::Format::R8G8B8A8Unorm,
            dimension: gantry_host_api::resource::TextureViewDimension::D2,
            aspect: gantry_host_api::resource::TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })
        .expect("rtv view");

    // Host-visible argument buffer carrying valid non-zero dispatch/draw/multi-arg payloads.
    let arg_buf_id = host
        .create_buffer(
            &BufferDesc::new(
                256,
                BufferUsage {
                    indirect: true,
                    shader_read: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("arg buf");
    {
        let mut mapped = host.map_buffer(arg_buf_id, 0, 256).expect("map arg");
        let words: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        mapped.write(0, &bytes).expect("write arg");
        host.unmap_buffer(mapped);
    }
    let arg_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(arg_buf_id),
        D3D12_RESOURCE_DESC {
            dimension: crate::types::D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: 256,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: crate::types::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: 0,
        },
        D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        },
        0,
        MemoryClass::Upload,
        0,
        &tracker,
    );

    let sig_dev = create_device(Arc::clone(&host));
    let sig_dispatch = new_command_signature(
        sig_dev.clone(),
        ValidatedCommandSignature {
            byte_stride: 12,
            node_mask: 0,
            arguments: vec![IndirectArgumentDesc::Dispatch],
            root_signature: None,
        },
    );
    let sig_xbox_ext = new_command_signature(
        sig_dev.clone(),
        ValidatedCommandSignature {
            byte_stride: 12,
            node_mask: 0,
            arguments: vec![IndirectArgumentDesc::XboxExtAction {
                ty: D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105,
                byte_size: 12,
            }],
            root_signature: None,
        },
    );
    let sig_draw = new_command_signature(
        sig_dev.clone(),
        ValidatedCommandSignature {
            byte_stride: 16,
            node_mask: 0,
            arguments: vec![IndirectArgumentDesc::Draw],
            root_signature: None,
        },
    );
    let sig_draw_indexed = new_command_signature(
        sig_dev.clone(),
        ValidatedCommandSignature {
            byte_stride: 20,
            node_mask: 0,
            arguments: vec![IndirectArgumentDesc::DrawIndexed],
            root_signature: None,
        },
    );
    let sig_multi_compute = new_command_signature(
        sig_dev.clone(),
        ValidatedCommandSignature {
            byte_stride: 16,
            node_mask: 0,
            arguments: vec![
                IndirectArgumentDesc::Constant {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 0,
                    num_32bit_values_to_set: 1,
                },
                IndirectArgumentDesc::Dispatch,
            ],
            root_signature: Some(rs_com.clone()),
        },
    );
    let sig_multi_mesh = new_command_signature(
        sig_dev,
        ValidatedCommandSignature {
            byte_stride: 16,
            node_mask: 0,
            arguments: vec![
                IndirectArgumentDesc::Constant {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 0,
                    num_32bit_values_to_set: 1,
                },
                IndirectArgumentDesc::DispatchMesh,
            ],
            root_signature: Some(rs_com.clone()),
        },
    );

    // 1. Xbox command list: single-arg Dispatch, XboxExt(0x69), multi-arg compute, single-arg
    //    Draw/DrawIndexed, and multi-arg DispatchMesh all skip cleanly when `uses_unrooted_bda`.
    let xbox_cl = new_xbox_command_list(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(std::sync::RwLock::new(std::collections::HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cl");
    let xbox_ptr = xbox_cl.as_void_ptr();
    xbox_cl
        .state
        .recording
        .lock()
        .unwrap()
        .bound_rtvs
        .push(rtv_view);

    let before = snapshot_gpu_execution_milestones();
    unsafe {
        cmd_set_compute_root_signature(xbox_ptr, rs_com.as_void_ptr());
        cmd_set_graphics_root_signature(xbox_ptr, rs_com.as_void_ptr());
        cmd_ia_set_primitive_topology(xbox_ptr, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        cmd_set_pipeline_state(xbox_ptr, unrooted_cs_pso.as_void_ptr());
        cmd_execute_indirect(
            xbox_ptr,
            sig_dispatch.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        cmd_execute_indirect(
            xbox_ptr,
            sig_xbox_ext.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        cmd_execute_indirect(
            xbox_ptr,
            sig_multi_compute.as_void_ptr(),
            2,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );

        cmd_set_pipeline_state(xbox_ptr, unrooted_gfx_pso.as_void_ptr());
        cmd_execute_indirect(
            xbox_ptr,
            sig_draw.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        cmd_execute_indirect(
            xbox_ptr,
            sig_draw_indexed.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        cmd_execute_indirect(
            xbox_ptr,
            sig_multi_mesh.as_void_ptr(),
            2,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }
    assert!(
        host_impl.take_calls().is_empty(),
        "guarded Xbox indirect dispatches/draws must not emit any host calls or root constant writes"
    );
    let delta_skip = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(delta_skip.inline_va_dispatches_skipped, 3);
    assert_eq!(delta_skip.inline_va_draws_skipped, 3);
    assert!(xbox_cl.state.last_recorded_error_op().is_none());

    // 2. Switching to rooted compute & graphics PSOs records all indirect calls normally on Xbox.
    unsafe {
        cmd_set_pipeline_state(xbox_ptr, rooted_cs_pso.as_void_ptr());
        cmd_execute_indirect(
            xbox_ptr,
            sig_dispatch.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        cmd_execute_indirect(
            xbox_ptr,
            sig_xbox_ext.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        cmd_set_pipeline_state(xbox_ptr, rooted_gfx_pso.as_void_ptr());
        cmd_execute_indirect(
            xbox_ptr,
            sig_draw.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        cmd_execute_indirect(
            xbox_ptr,
            sig_draw_indexed.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }
    let rooted_calls = host_impl.take_calls();
    assert_eq!(
        rooted_calls
            .iter()
            .filter(|c| matches!(c, RecordedIndirectCall::DispatchIndirect(..)))
            .count(),
        2
    );
    assert_eq!(
        rooted_calls
            .iter()
            .filter(|c| matches!(c, RecordedIndirectCall::DrawIndirect(..)))
            .count(),
        1
    );
    assert_eq!(
        rooted_calls
            .iter()
            .filter(|c| matches!(c, RecordedIndirectCall::DrawIndexedIndirect(..)))
            .count(),
        1
    );
    assert_eq!(unsafe { cmd_close(xbox_ptr) }, S_OK);
    assert_eq!(
        unsafe { cmd_reset_inner(xbox_ptr, std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );

    // 3. Non-Xbox desktop command list is completely unaffected even under unrooted PSOs.
    let desktop_cl = new_command_list(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("desktop cl");
    let desktop_ptr = desktop_cl.as_void_ptr();
    desktop_cl
        .state
        .recording
        .lock()
        .unwrap()
        .bound_rtvs
        .push(rtv_view);
    unsafe {
        cmd_set_compute_root_signature(desktop_ptr, rs_com.as_void_ptr());
        cmd_set_graphics_root_signature(desktop_ptr, rs_com.as_void_ptr());
        cmd_ia_set_primitive_topology(desktop_ptr, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        cmd_set_pipeline_state(desktop_ptr, unrooted_cs_pso.as_void_ptr());
        cmd_execute_indirect(
            desktop_ptr,
            sig_dispatch.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        cmd_set_pipeline_state(desktop_ptr, unrooted_gfx_pso.as_void_ptr());
        cmd_execute_indirect(
            desktop_ptr,
            sig_draw.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }
    let desktop_calls = host_impl.take_calls();
    assert_eq!(
        desktop_calls
            .iter()
            .filter(|c| matches!(c, RecordedIndirectCall::DispatchIndirect(..)))
            .count(),
        1
    );
    assert_eq!(
        desktop_calls
            .iter()
            .filter(|c| matches!(c, RecordedIndirectCall::DrawIndirect(..)))
            .count(),
        1
    );
    let delta_after_desktop = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(delta_after_desktop.inline_va_dispatches_skipped, 3);
    assert_eq!(delta_after_desktop.inline_va_draws_skipped, 3);
    assert_eq!(unsafe { cmd_close(desktop_ptr) }, S_OK);

    host.destroy_texture_view(rtv_view);
    host.destroy_texture(rtv_tex);
}

#[test]
fn xbox_indirect_skips_unbounded_psb_bitcast_with_distinct_counter_and_passes_desktop() {
    use crate::cmdlist::cmd_close;
    use crate::cmdlist::draws::{cmd_ia_set_primitive_topology, cmd_set_pipeline_state};
    use crate::cmdlist::indirect::cmd_execute_indirect;
    use crate::cmdlist::roots::{cmd_set_compute_root_signature, cmd_set_graphics_root_signature};
    use crate::pipeline::{ComputeSpirvMeta, new_compute_pipeline_with_meta};
    use crate::root_sig::new_root_signature;
    use crate::trace::snapshot_gpu_execution_milestones;
    use gantry_host_api::resource::{TextureAspect, TextureViewDimension};
    use std::sync::RwLock;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _telemetry_guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    fn spv_inst(opcode: u32, operands: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(operands.len() + 1);
        out.push((((operands.len() + 1) as u32) << 16) | (opcode & 0xFFFF));
        out.extend_from_slice(operands);
        out
    }

    fn make_rooted_bitcast_stage(model: u32) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, 48, 0];
        w.extend(spv_inst(
            15,
            &[model, 1, u32::from_le_bytes(*b"main"), 0, 20],
        ));
        w.extend(spv_inst(19, &[4]));
        w.extend(spv_inst(33, &[5, 4]));
        w.extend(spv_inst(21, &[2, 32, 0]));
        w.extend(spv_inst(23, &[3, 2, 2]));
        w.extend(spv_inst(30, &[6, 3]));
        w.extend(spv_inst(32, &[7, 9, 6]));
        w.extend(spv_inst(32, &[8, 9, 3]));
        w.extend(spv_inst(32, &[9, 5349, 2]));
        w.extend(spv_inst(43, &[2, 10, 0]));
        w.extend(spv_inst(59, &[7, 20, 9]));
        w.extend(spv_inst(54, &[4, 1, 0, 5]));
        w.extend(spv_inst(248, &[11]));
        w.extend(spv_inst(65, &[8, 30, 20, 10]));
        w.extend(spv_inst(61, &[3, 31, 30]));
        w.extend(spv_inst(124, &[9, 32, 31]));
        w.extend(spv_inst(61, &[2, 33, 32, 2, 4]));
        w.extend(spv_inst(253, &[]));
        w.extend(spv_inst(56, &[]));
        w
    }

    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let descriptors = Arc::new(DescriptorRegistry::default());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let tracker = UploadTracker::default();

    let rs_meta = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        }],
        static_samplers: Vec::new(),
    };
    let rs_id = crate::root_sig_host::create_on_host(&rs_meta, &*host).expect("rs");
    let rs_com = new_root_signature(
        Arc::clone(&host),
        rs_id,
        rs_meta.parameters,
        rs_meta.static_samplers,
    );

    let cs_id = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            gantry_host_api::pipeline::ShaderDesc::new(
                ShaderStage::Compute,
                gantry_host_api::pipeline::ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .expect("cs");
    let bitcast_cs_pso = new_compute_pipeline_with_meta(
        Arc::clone(&host),
        cs_id,
        ComputeSpirvMeta {
            workgroup_size: [64, 1, 1],
            uses_unrooted_bda: false,
            uses_unguarded_psb_bitcast: true,
            uses_guarded_mutating_psb_bitcast: false,
            uses_unbounded_psb_bitcast: true,
            ..ComputeSpirvMeta::default()
        },
    );
    let bitcast_gfx_pso = new_graphics_pipeline(
        Arc::clone(&host),
        GraphicsPipelineTemplate::new(
            rs_id,
            Arc::new(make_rooted_bitcast_stage(0)),
            Arc::new(vec![0x0723_0203, 0x0001_0600, 0, 1, 0]),
            Vec::new(),
            Vec::new(),
            vec![gantry_host_api::pipeline::RenderTargetState::new(
                gantry_host_api::resource::Format::R8G8B8A8Unorm,
            )],
            None,
            Default::default(),
            Default::default(),
            1,
            PrimitiveTopology::TriangleList,
            None,
            None,
            crate::pipeline::GraphicsVariantCache::new(),
            None,
        ),
    );
    assert!(!bitcast_gfx_pso.state.uses_unrooted_bda);
    assert!(bitcast_gfx_pso.state.uses_unbounded_psb_bitcast);

    let rtv_tex = host
        .create_texture(&TextureDesc::texture_2d(
            32,
            32,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
            gantry_host_api::resource::TextureUsage {
                render_target: true,
                ..gantry_host_api::resource::TextureUsage::NONE
            },
        ))
        .expect("rtv tex");
    let rtv_view = host
        .create_texture_view(&TextureViewDesc {
            texture: rtv_tex,
            format: gantry_host_api::resource::Format::R8G8B8A8Unorm,
            dimension: TextureViewDimension::D2,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })
        .expect("rtv view");

    let (arg_res, arg_id) = make_buffer_res(&host, 256, MemoryClass::Upload, true, 0, &tracker);
    {
        let mut mapped = host.map_buffer(arg_id, 0, 64).expect("map");
        let words: [u32; 8] = [42, 1, 1, 1, 42, 3, 1, 0];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        mapped.write(0, &bytes).expect("write");
        host.unmap_buffer(mapped);
    }

    let sig_dev = create_device(Arc::clone(&host));
    let make_sig = |byte_stride: u32, arguments: Vec<IndirectArgumentDesc>| {
        new_command_signature(
            sig_dev.clone(),
            ValidatedCommandSignature {
                byte_stride,
                node_mask: 0,
                arguments,
                root_signature: None,
            },
        )
    };
    let sig_dispatch = make_sig(12, vec![IndirectArgumentDesc::Dispatch]);
    let sig_multi_dispatch = make_sig(
        16,
        vec![
            IndirectArgumentDesc::Constant {
                root_parameter_index: 0,
                dest_offset_in_32bit_values: 0,
                num_32bit_values_to_set: 1,
            },
            IndirectArgumentDesc::Dispatch,
        ],
    );
    let sig_draw = make_sig(16, vec![IndirectArgumentDesc::Draw]);
    let sig_multi_draw = make_sig(
        20,
        vec![
            IndirectArgumentDesc::Constant {
                root_parameter_index: 0,
                dest_offset_in_32bit_values: 0,
                num_32bit_values_to_set: 1,
            },
            IndirectArgumentDesc::Draw,
        ],
    );

    let xbox_cl = new_xbox_command_list(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(std::collections::HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cl");
    let xbox_ptr = xbox_cl.as_void_ptr();
    xbox_cl
        .state
        .recording
        .lock()
        .unwrap()
        .bound_rtvs
        .push(rtv_view);

    let before = snapshot_gpu_execution_milestones();
    unsafe {
        cmd_set_compute_root_signature(xbox_ptr, rs_com.as_void_ptr());
        cmd_set_graphics_root_signature(xbox_ptr, rs_com.as_void_ptr());
        cmd_ia_set_primitive_topology(xbox_ptr, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

        cmd_set_pipeline_state(xbox_ptr, bitcast_cs_pso.as_void_ptr());
        cmd_execute_indirect(
            xbox_ptr,
            sig_dispatch.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        cmd_execute_indirect(
            xbox_ptr,
            sig_multi_dispatch.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );

        cmd_set_pipeline_state(xbox_ptr, bitcast_gfx_pso.as_void_ptr());
        cmd_execute_indirect(
            xbox_ptr,
            sig_draw.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        cmd_execute_indirect(
            xbox_ptr,
            sig_multi_draw.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }
    assert!(host_impl.take_calls().is_empty());
    let delta_skip = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(delta_skip.unbounded_psb_bitcast_dispatches_skipped, 2);
    assert_eq!(delta_skip.unbounded_psb_bitcast_draws_skipped, 2);
    assert_eq!(delta_skip.inline_va_dispatches_skipped, 0);
    assert_eq!(delta_skip.inline_va_draws_skipped, 0);
    assert_eq!(unsafe { cmd_close(xbox_ptr) }, S_OK);

    // Desktop command list passes through untouched.
    let desktop_cl = new_command_list(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("desktop cl");
    let desktop_ptr = desktop_cl.as_void_ptr();
    desktop_cl
        .state
        .recording
        .lock()
        .unwrap()
        .bound_rtvs
        .push(rtv_view);
    unsafe {
        cmd_set_compute_root_signature(desktop_ptr, rs_com.as_void_ptr());
        cmd_set_graphics_root_signature(desktop_ptr, rs_com.as_void_ptr());
        cmd_ia_set_primitive_topology(desktop_ptr, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        cmd_set_pipeline_state(desktop_ptr, bitcast_cs_pso.as_void_ptr());
        cmd_execute_indirect(
            desktop_ptr,
            sig_dispatch.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        cmd_set_pipeline_state(desktop_ptr, bitcast_gfx_pso.as_void_ptr());
        cmd_execute_indirect(
            desktop_ptr,
            sig_draw.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }
    let desktop_calls = host_impl.take_calls();
    assert_eq!(
        desktop_calls
            .iter()
            .filter(|c| matches!(c, RecordedIndirectCall::DispatchIndirect(..)))
            .count(),
        1
    );
    assert_eq!(
        desktop_calls
            .iter()
            .filter(|c| matches!(c, RecordedIndirectCall::DrawIndirect(..)))
            .count(),
        1
    );
    let delta_after = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert_eq!(delta_after.unbounded_psb_bitcast_dispatches_skipped, 2);
    assert_eq!(delta_after.unbounded_psb_bitcast_draws_skipped, 2);
    assert_eq!(unsafe { cmd_close(desktop_ptr) }, S_OK);

    host.destroy_texture_view(rtv_view);
    host.destroy_texture(rtv_tex);
}

#[test]
fn multi_arg_execute_indirect_records_local_skip_events() {
    use crate::cmdlist::indirect::cmd_execute_indirect;
    use crate::pipeline::{
        ComputeSpirvMeta, UnavailablePsoInfo, new_compute_pipeline_with_meta,
        new_unavailable_pipeline,
    };
    use crate::trace::PsoTraceStage;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _telemetry_guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let descriptors = Arc::new(DescriptorRegistry::default());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let tracker = UploadTracker::default();
    let sig_dev = create_device(Arc::clone(&host));

    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let cs_id = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            gantry_host_api::pipeline::ShaderDesc::new(
                ShaderStage::Compute,
                gantry_host_api::pipeline::ShaderCode::Spirv(&[0x0723_0203]),
                "main",
            ),
        ))
        .expect("cs pipe");
    let gfx_pso = make_mock_graphics_pso(&host, rs_id);
    let cs_pso = new_compute_pipeline_with_meta(
        Arc::clone(&host),
        cs_id,
        ComputeSpirvMeta {
            workgroup_size: [1, 1, 1],
            uses_unrooted_bda: true,
            ..ComputeSpirvMeta::default()
        },
    );
    let unavail_cs = new_unavailable_pipeline(
        Arc::clone(&host),
        UnavailablePsoInfo {
            stage: PsoTraceStage::Compute,
            ordinal: Some(41),
            reason: "unsupported_shader",
        },
    );
    let unavail_gfx = new_unavailable_pipeline(
        Arc::clone(&host),
        UnavailablePsoInfo {
            stage: PsoTraceStage::Vertex,
            ordinal: Some(42),
            reason: "unsupported_dxil",
        },
    );

    let arg_buf_id = host
        .create_buffer(
            &BufferDesc::new(
                128,
                BufferUsage {
                    indirect: true,
                    shader_read: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("arg buf");
    let arg_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(arg_buf_id),
        D3D12_RESOURCE_DESC {
            dimension: crate::types::D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: 128,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: crate::types::DXGI_FORMAT_UNKNOWN,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: crate::types::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: 0,
        },
        D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        },
        0,
        MemoryClass::Upload,
        0,
        &tracker,
    );

    let sig_multi_compute = new_command_signature(
        sig_dev.clone(),
        ValidatedCommandSignature {
            byte_stride: 16,
            node_mask: 0,
            arguments: vec![
                IndirectArgumentDesc::Constant {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 0,
                    num_32bit_values_to_set: 1,
                },
                IndirectArgumentDesc::Dispatch,
            ],
            root_signature: None,
        },
    );
    let sig_multi_draw = new_command_signature(
        sig_dev,
        ValidatedCommandSignature {
            byte_stride: 20,
            node_mask: 0,
            arguments: vec![
                IndirectArgumentDesc::Constant {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 0,
                    num_32bit_values_to_set: 1,
                },
                IndirectArgumentDesc::Draw,
            ],
            root_signature: None,
        },
    );

    let cl = new_xbox_command_list(
        Arc::clone(&host),
        descriptors,
        buffer_addrs,
        Arc::new(std::sync::RwLock::new(std::collections::HashMap::new())),
        0,
        std::ptr::null_mut(),
    )
    .expect("xbox cl");

    let (_, skips, _) = crate::frame_inspect::with_capturing_phase_for_test(|| {
        // 1. unavailable_pso_dispatches
        {
            let mut rec = cl.state.recording.lock().unwrap();
            rec.unavailable_compute_pso = match unavail_cs.state.kind {
                crate::pipeline::PipelineKind::Unavailable(info) => Some(info),
                _ => None,
            };
        }
        unsafe {
            cmd_execute_indirect(
                cl.as_void_ptr(),
                sig_multi_compute.as_void_ptr(),
                1,
                arg_res.as_void_ptr(),
                0,
                std::ptr::null_mut(),
                0,
            );
        }

        // 2. inline_va_dispatches
        {
            let mut rec = cl.state.recording.lock().unwrap();
            rec.unavailable_compute_pso = None;
            rec.compute_pso = match &cs_pso.state.kind {
                crate::pipeline::PipelineKind::Compute(t) => t.materialized(),
                _ => None,
            };
            rec.compute_pso_uses_unrooted_bda = true;
            rec.compute_pso_uses_unguarded_psb_bitcast = false;
            rec.compute_pso_uses_guarded_mutating_psb_bitcast = false;
            rec.compute_pso_uses_unbounded_psb_bitcast = false;
        }
        unsafe {
            cmd_execute_indirect(
                cl.as_void_ptr(),
                sig_multi_compute.as_void_ptr(),
                1,
                arg_res.as_void_ptr(),
                0,
                std::ptr::null_mut(),
                0,
            );
        }

        // 3. unbounded_psb_bitcast_dispatches
        {
            let mut rec = cl.state.recording.lock().unwrap();
            rec.compute_pso_uses_unrooted_bda = false;
            rec.compute_pso_uses_unguarded_psb_bitcast = true;
            rec.compute_pso_uses_guarded_mutating_psb_bitcast = false;
            rec.compute_pso_uses_unbounded_psb_bitcast = true;
        }
        unsafe {
            cmd_execute_indirect(
                cl.as_void_ptr(),
                sig_multi_compute.as_void_ptr(),
                1,
                arg_res.as_void_ptr(),
                0,
                std::ptr::null_mut(),
                0,
            );
        }

        // 4. unavailable_pso_draws
        {
            let mut rec = cl.state.recording.lock().unwrap();
            rec.unavailable_graphics_pso = match unavail_gfx.state.kind {
                crate::pipeline::PipelineKind::Unavailable(info) => Some(info),
                _ => None,
            };
        }
        unsafe {
            cmd_execute_indirect(
                cl.as_void_ptr(),
                sig_multi_draw.as_void_ptr(),
                1,
                arg_res.as_void_ptr(),
                0,
                std::ptr::null_mut(),
                0,
            );
        }

        // 5. inline_va_draws
        {
            let mut rec = cl.state.recording.lock().unwrap();
            rec.unavailable_graphics_pso = None;
            if let crate::pipeline::PipelineKind::Graphics(ref tmpl) = gfx_pso.state.kind {
                rec.graphics_pso = Some(BoundGraphicsPso::Vertex(Arc::clone(tmpl)));
            }
            rec.graphics_pso_uses_unrooted_bda = true;
            rec.graphics_pso_uses_unguarded_psb_bitcast = false;
            rec.graphics_pso_uses_guarded_mutating_psb_bitcast = false;
            rec.graphics_pso_uses_unbounded_psb_bitcast = false;
        }
        unsafe {
            cmd_execute_indirect(
                cl.as_void_ptr(),
                sig_multi_draw.as_void_ptr(),
                1,
                arg_res.as_void_ptr(),
                0,
                std::ptr::null_mut(),
                0,
            );
        }

        // 6. unbounded_psb_bitcast_draws
        {
            let mut rec = cl.state.recording.lock().unwrap();
            rec.graphics_pso_uses_unrooted_bda = false;
            rec.graphics_pso_uses_unguarded_psb_bitcast = true;
            rec.graphics_pso_uses_guarded_mutating_psb_bitcast = false;
            rec.graphics_pso_uses_unbounded_psb_bitcast = true;
        }
        unsafe {
            cmd_execute_indirect(
                cl.as_void_ptr(),
                sig_multi_draw.as_void_ptr(),
                1,
                arg_res.as_void_ptr(),
                0,
                std::ptr::null_mut(),
                0,
            );
        }

        cl.state.snapshot_for_frame_inspect()
    });

    assert_eq!(skips.len(), 6);
    assert_eq!(skips[0].class, "unavailable_pso_dispatches");
    assert_eq!(skips[0].pso_ordinal, Some(41));
    assert_eq!(skips[0].reason, "unsupported_shader");
    assert_eq!(skips[1].class, "inline_va_dispatches");
    assert_eq!(skips[1].reason, "unrooted_bda");
    assert_eq!(skips[2].class, "unbounded_psb_bitcast_dispatches");
    assert_eq!(skips[2].reason, "unbounded_psb_bitcast");
    assert_eq!(skips[3].class, "unavailable_pso_draws");
    assert_eq!(skips[3].pso_ordinal, Some(42));
    assert_eq!(skips[3].reason, "unsupported_dxil");
    assert_eq!(skips[4].class, "inline_va_draws");
    assert_eq!(skips[4].reason, "unrooted_bda");
    assert_eq!(skips[5].class, "unbounded_psb_bitcast_draws");
    assert_eq!(skips[5].reason, "unbounded_psb_bitcast");
}

#[test]
fn skipped_compute_dispatch_records_bound_uav_views_before_root_flush() {
    use crate::cmdlist::draws::cmd_dispatch;
    use crate::cmdlist::recording::BoundTable;
    use crate::heap::{CpuDescriptorSlot, new_test_heap_entry};
    use crate::pipeline::UnavailablePsoInfo;
    use crate::trace::PsoTraceStage;
    use gantry_host_api::descriptor::{Descriptor, DescriptorRange};

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _telemetry_guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let usage = gantry_host_api::resource::TextureUsage {
        sampled: true,
        unordered_access: true,
        ..gantry_host_api::resource::TextureUsage::NONE
    };
    let mk_view = || {
        let tex = host
            .create_texture(
                &TextureDesc::texture_2d(
                    4,
                    4,
                    gantry_host_api::resource::Format::R8G8B8A8Unorm,
                    usage,
                )
                .in_memory(MemoryClass::Device),
            )
            .expect("tex");
        host.create_texture_view(&TextureViewDesc::level_zero(
            tex,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
        ))
        .expect("view")
    };
    let srv_view = mk_view();
    let uav_view = mk_view();
    let entry = new_test_heap_entry(&host, 2);
    {
        let mut slots = entry.slots.write().unwrap();
        slots[0] = CpuDescriptorSlot::Shader(Descriptor::Texture(srv_view));
        slots[1] = CpuDescriptorSlot::Shader(Descriptor::StorageTexture(uav_view));
    }

    let cl = new_xbox_command_list(
        Arc::clone(&host),
        Arc::new(DescriptorRegistry::default()),
        Arc::new(BufferAddressRegistry::default()),
        Arc::new(std::sync::RwLock::new(std::collections::HashMap::new())),
        0,
        std::ptr::null_mut(),
    )
    .expect("xbox cl");
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.unavailable_compute_pso = Some(UnavailablePsoInfo {
            stage: PsoTraceStage::Compute,
            ordinal: Some(77),
            reason: "unsupported_shader",
        });
        // Bound but never flushed: the skip guard returns before `flush_compute_root`.
        rec.compute_root.tables.insert(
            0,
            BoundTable {
                heap: Arc::clone(&entry),
                ranges: vec![DescriptorRange::new(entry.host_heap_id().unwrap(), 0, 2)],
            },
        );
    }

    // Not capturing: the skip records nothing and scans nothing.
    unsafe { cmd_dispatch(cl.as_void_ptr(), 1, 1, 1) };
    assert!(
        cl.state
            .recording
            .lock()
            .unwrap()
            .local_skip_events
            .is_empty()
    );

    let (_, skips, heaps) = crate::frame_inspect::with_capturing_phase_for_test(|| {
        unsafe { cmd_dispatch(cl.as_void_ptr(), 1, 1, 1) };
        cl.state.snapshot_for_frame_inspect()
    });
    assert_eq!(skips.len(), 1);
    assert_eq!(skips[0].class, "unavailable_pso_dispatches");
    assert_eq!(skips[0].replay_op_index, 0);
    assert_eq!(skips[0].bound_uav_views, vec![uav_view]);
    assert!(heaps.is_empty(), "no SetDescriptorTable op was recorded");
}

#[test]
fn execute_indirect_records_frame_inspect_single_and_multi_arg_captures_only_while_capturing() {
    use crate::cmdlist::indirect::cmd_execute_indirect;
    use crate::frame_inspect::{IndirectCaptureSource, IndirectDrawKind};

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _telemetry_guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let descriptors = Arc::new(DescriptorRegistry::default());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let tracker = UploadTracker::default();
    let sig_dev = create_device(Arc::clone(&host));
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[
            gantry_host_api::pipeline::RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            },
        ]))
        .expect("rs");
    let gfx_pso = make_mock_graphics_pso(&host, rs_id);
    let rt_tex = host
        .create_texture(&TextureDesc::texture_2d(
            16,
            16,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
            gantry_host_api::resource::TextureUsage {
                render_target: true,
                ..Default::default()
            },
        ))
        .expect("rt tex");
    let rt_view = host
        .create_texture_view(&TextureViewDesc::level_zero(
            rt_tex,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
        ))
        .expect("rt view");

    // Upload buffer holding both single-arg Draw (offset 0) and multi-arg Constant+Draw (offset 32).
    let arg_buf_id = host
        .create_buffer(
            &BufferDesc::new(
                128,
                BufferUsage {
                    indirect: true,
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("arg buf");
    let arg_bda = host.buffer_address(arg_buf_id).expect("arg bda");
    {
        let mut mapped = host.map_buffer(arg_buf_id, 0, 128).expect("map");
        // Offset 0: single-arg Draw (3, 1, 0, 0)
        for (i, w) in [3u32, 1, 0, 0].iter().enumerate() {
            mapped.write((i * 4) as u64, &w.to_le_bytes()).unwrap();
        }
        // Offset 32: multi-arg Constant (0x1234) + Draw (6, 2, 1, 0)
        for (i, w) in [0x1234u32, 6, 2, 1, 0].iter().enumerate() {
            mapped.write(32 + (i * 4) as u64, &w.to_le_bytes()).unwrap();
        }
        host.unmap_buffer(mapped);
    }
    let arg_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(arg_buf_id),
        D3D12_RESOURCE_DESC::buffer(128, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        arg_bda,
        &tracker,
    );

    let single_sig = new_command_signature(
        sig_dev.clone(),
        ValidatedCommandSignature {
            byte_stride: 16,
            node_mask: 0,
            arguments: vec![IndirectArgumentDesc::Draw],
            root_signature: None,
        },
    );
    let multi_sig = new_command_signature(
        sig_dev.clone(),
        ValidatedCommandSignature {
            byte_stride: 20,
            node_mask: 0,
            arguments: vec![
                IndirectArgumentDesc::Constant {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 0,
                    num_32bit_values_to_set: 1,
                },
                IndirectArgumentDesc::Draw,
            ],
            root_signature: None,
        },
    );

    let cl = new_command_list(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        gfx_pso.as_void_ptr(),
    )
    .expect("cl");
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.bound_rtvs.push(rt_view);
        rec.graphics_root.bound = true;
        rec.graphics_root.params.push(RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        });
    }

    // When NOT capturing: ExecuteIndirect records zero indirect captures (zero overhead).
    crate::frame_inspect::with_non_capturing_phase_for_test(|| {
        unsafe {
            cmd_execute_indirect(
                cl.as_void_ptr(),
                single_sig.as_void_ptr(),
                1,
                arg_res.as_void_ptr(),
                0,
                std::ptr::null_mut(),
                0,
            );
            cmd_execute_indirect(
                cl.as_void_ptr(),
                multi_sig.as_void_ptr(),
                1,
                arg_res.as_void_ptr(),
                32,
                std::ptr::null_mut(),
                0,
            );
        }
        assert!(
            cl.state
                .snapshot_indirect_captures_for_frame_inspect()
                .is_empty(),
            "must not allocate or snapshot indirect captures when not capturing"
        );
    });

    // When capturing: single-arg captures GpuBuffer metadata and multi-arg snapshots CPU tuples.
    let captured = crate::frame_inspect::with_capturing_phase_for_test(|| {
        unsafe {
            cmd_execute_indirect(
                cl.as_void_ptr(),
                single_sig.as_void_ptr(),
                1,
                arg_res.as_void_ptr(),
                0,
                std::ptr::null_mut(),
                0,
            );
            cmd_execute_indirect(
                cl.as_void_ptr(),
                multi_sig.as_void_ptr(),
                1,
                arg_res.as_void_ptr(),
                32,
                std::ptr::null_mut(),
                0,
            );
        }
        cl.state.snapshot_indirect_captures_for_frame_inspect()
    });
    assert_eq!(captured.len(), 2);
    assert_eq!(captured[0].kind, IndirectDrawKind::Draw);
    assert_eq!(captured[0].local_pass_index, Some(0));
    assert!(matches!(
        captured[0].source,
        IndirectCaptureSource::GpuBuffer {
            arg_host_offset: 0,
            ..
        }
    ));
    assert_eq!(captured[1].kind, IndirectDrawKind::Draw);
    assert_eq!(captured[1].local_pass_index, Some(0));
    match &captured[1].source {
        IndirectCaptureSource::CpuSnapshot { tuples, .. } => {
            assert_eq!(tuples, &vec![vec![6, 2, 1, 0]]);
        }
        _ => panic!("expected CpuSnapshot for multi-arg CPU-expanded indirect draw"),
    }
}

#[test]
fn execute_indirect_compute_records_single_ex_fallback_and_multi_arg_zero_group_captures() {
    use crate::cmdlist::indirect::cmd_execute_indirect;
    use crate::frame_inspect::{IndirectCaptureSource, IndirectDrawKind};

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _telemetry_guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let descriptors = Arc::new(DescriptorRegistry::default());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let tracker = UploadTracker::default();
    let sig_dev = create_device(Arc::clone(&host));
    let rs_id = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[
            gantry_host_api::pipeline::RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            },
        ]))
        .expect("rs");
    let cs_pso = make_mock_compute_pso(&host, rs_id);

    // Upload buffer layout:
    // - offset 0: single-arg Dispatch (4, 2, 1)
    // - offset 16: 2x Dispatch entries stride 16: (3, 1, 1) and (5, 2, 1)
    // - offset 64: multi-arg Constant+Dispatch stride 16:
    //     entry 0: (0x11, 0, 1, 1)  <- zero group X!
    //     entry 1: (0x22, 4, 1, 1)
    let arg_buf_id = host
        .create_buffer(
            &BufferDesc::new(
                128,
                BufferUsage {
                    indirect: true,
                    copy_source: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("arg buf");
    let arg_bda = host.buffer_address(arg_buf_id).expect("arg bda");
    {
        let mut mapped = host.map_buffer(arg_buf_id, 0, 128).expect("map");
        for (i, w) in [4u32, 2, 1].iter().enumerate() {
            mapped.write((i * 4) as u64, &w.to_le_bytes()).unwrap();
        }
        for (i, w) in [3u32, 1, 1, 0, 5, 2, 1, 0].iter().enumerate() {
            mapped.write(16 + (i * 4) as u64, &w.to_le_bytes()).unwrap();
        }
        for (i, w) in [0x11u32, 0, 1, 1, 0x22, 4, 1, 1].iter().enumerate() {
            mapped.write(64 + (i * 4) as u64, &w.to_le_bytes()).unwrap();
        }
        host.unmap_buffer(mapped);
    }
    let arg_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(arg_buf_id),
        D3D12_RESOURCE_DESC::buffer(128, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        arg_bda,
        &tracker,
    );

    let single_sig = new_command_signature(
        sig_dev.clone(),
        ValidatedCommandSignature {
            byte_stride: 16,
            node_mask: 0,
            arguments: vec![IndirectArgumentDesc::Dispatch],
            root_signature: None,
        },
    );
    let multi_sig = new_command_signature(
        sig_dev.clone(),
        ValidatedCommandSignature {
            byte_stride: 16,
            node_mask: 0,
            arguments: vec![
                IndirectArgumentDesc::Constant {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 0,
                    num_32bit_values_to_set: 1,
                },
                IndirectArgumentDesc::Dispatch,
            ],
            root_signature: None,
        },
    );

    let cl = new_command_list(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        cs_pso.as_void_ptr(),
    )
    .expect("cl");
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.compute_root.bound = true;
        rec.compute_root.params.push(RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        });
    }

    // Must record nothing when not capturing.
    crate::frame_inspect::with_non_capturing_phase_for_test(|| {
        unsafe {
            cmd_execute_indirect(
                cl.as_void_ptr(),
                single_sig.as_void_ptr(),
                1,
                arg_res.as_void_ptr(),
                0,
                std::ptr::null_mut(),
                0,
            );
        }
        assert!(
            cl.state
                .snapshot_indirect_captures_for_frame_inspect()
                .is_empty()
        );
    });

    let captured = crate::frame_inspect::with_capturing_phase_for_test(|| {
        // 1. Single-arg DispatchIndirect.
        unsafe {
            cmd_execute_indirect(
                cl.as_void_ptr(),
                single_sig.as_void_ptr(),
                1,
                arg_res.as_void_ptr(),
                0,
                std::ptr::null_mut(),
                0,
            );
        }
        // 2. DispatchIndirectEx (max_command_count = 2).
        unsafe {
            cmd_execute_indirect(
                cl.as_void_ptr(),
                single_sig.as_void_ptr(),
                2,
                arg_res.as_void_ptr(),
                16,
                std::ptr::null_mut(),
                0,
            );
        }
        // 3. Unsupported fallback loop (one capture per entry, offset += i * stride, count = 1).
        host_impl
            .dispatch_indirect_ex_unsupported
            .store(true, Ordering::SeqCst);
        unsafe {
            cmd_execute_indirect(
                cl.as_void_ptr(),
                single_sig.as_void_ptr(),
                2,
                arg_res.as_void_ptr(),
                16,
                std::ptr::null_mut(),
                0,
            );
        }
        host_impl
            .dispatch_indirect_ex_unsupported
            .store(false, Ordering::SeqCst);
        // 4. Multi-arg CPU-expanded Constant+Dispatch with zero-group first entry.
        unsafe {
            cmd_execute_indirect(
                cl.as_void_ptr(),
                multi_sig.as_void_ptr(),
                2,
                arg_res.as_void_ptr(),
                64,
                std::ptr::null_mut(),
                0,
            );
        }
        cl.state.snapshot_indirect_captures_for_frame_inspect()
    });

    assert_eq!(captured.len(), 5);
    assert!(
        captured
            .iter()
            .all(|c| c.kind == IndirectDrawKind::Dispatch)
    );
    assert!(captured.iter().all(|c| c.local_pass_index.is_none()));
    assert!(captured.iter().all(|c| c.replay_op_index.is_some()));

    // Single-arg.
    assert_eq!(captured[0].max_command_count, 1);
    assert!(matches!(
        captured[0].source,
        IndirectCaptureSource::GpuBuffer {
            arg_host_offset: 0,
            ..
        }
    ));
    // DispatchIndirectEx.
    assert_eq!(captured[1].max_command_count, 2);
    assert!(matches!(
        captured[1].source,
        IndirectCaptureSource::GpuBuffer {
            arg_host_offset: 16,
            ..
        }
    ));
    // Fallback entries (offsets 16 and 32, max_command_count = 1 each).
    assert_eq!(captured[2].max_command_count, 1);
    assert!(matches!(
        captured[2].source,
        IndirectCaptureSource::GpuBuffer {
            arg_host_offset: 16,
            ..
        }
    ));
    assert_eq!(captured[3].max_command_count, 1);
    assert!(matches!(
        captured[3].source,
        IndirectCaptureSource::GpuBuffer {
            arg_host_offset: 32,
            ..
        }
    ));
    // Multi-arg CPU-expanded preserves zero-group tuple [0, 1, 1] before [4, 1, 1].
    match &captured[4].source {
        IndirectCaptureSource::CpuSnapshot { tuples, .. } => {
            assert_eq!(tuples, &vec![vec![0, 1, 1], vec![4, 1, 1]]);
        }
        _ => panic!("expected CpuSnapshot for multi-arg CPU-expanded indirect dispatch"),
    }
}

#[test]
fn execute_indirect_xbox_rectlist_binds_native_variant_for_draw_and_draw_indexed() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host_impl = Arc::new(IndirectRecordingHost::with_rect_list());
    let host: Arc<dyn HostGpu> = Arc::clone(&host_impl) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&host));
    let tracker = UploadTracker::default();
    let descs = Arc::new(DescriptorRegistry::new());
    let addrs = Arc::new(BufferAddressRegistry::default());

    let host_rs = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("root sig");
    let rs_owner = Arc::new(crate::host_handle::OwnedRootSignature::new_detached(
        Arc::clone(&host),
        host_rs,
    ));
    let spv = [0x0723_0203u32, 0x0001_0300, 0, 1, 0];
    let tmpl = GraphicsPipelineTemplate::new(
        host_rs,
        Arc::new(spv.to_vec()),
        Arc::new(spv.to_vec()),
        Vec::new(),
        Vec::new(),
        vec![gantry_host_api::pipeline::RenderTargetState::new(
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
        )],
        None,
        Default::default(),
        Default::default(),
        1,
        PrimitiveTopology::TriangleList,
        None,
        None,
        crate::pipeline::GraphicsVariantCache::new(),
        Some(rs_owner),
    );
    let gfx_pso = new_graphics_pipeline(Arc::clone(&host), tmpl);

    let cl = crate::cmdlist::new_command_list_with_vtbl(
        &crate::cmdlist::vtable::CMDLIST_VTBL,
        Arc::clone(&host),
        descs,
        addrs,
        Arc::new(crate::resource::DualDepthUavRegistry::default()),
        None,
        Arc::new(crate::host_handle::DeferredHostHandleReaper::new_detached()),
        None,
        None,
        Arc::new(crate::rt_control::RtControlState::from_env()),
        None,
        0,
        gfx_pso.as_void_ptr(),
        true,
    )
    .expect("xbox cmdlist");
    let rt_tex = host
        .create_texture(&gantry_host_api::resource::TextureDesc::texture_2d(
            4,
            4,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
            gantry_host_api::resource::TextureUsage {
                render_target: true,
                ..gantry_host_api::resource::TextureUsage::NONE
            },
        ))
        .expect("rt tex");
    let rt_view = host
        .create_texture_view(&gantry_host_api::resource::TextureViewDesc::level_zero(
            rt_tex,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
        ))
        .expect("rt view");
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.bound_rtvs.push(rt_view);
        rec.bound_rtv0_dims = Some((4, 4));
        rec.bound_rtv0_tex_id = Some(rt_tex);
    }

    let (arg_res, _arg_id) = make_buffer_res(&host, 256, MemoryClass::Device, true, 0, &tracker);
    let draw_sig = make_cmdsig(
        &dev,
        16,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW)],
        std::ptr::null_mut(),
    );
    let indexed_sig = make_cmdsig(
        &dev,
        20,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED)],
        std::ptr::null_mut(),
    );

    let vt = unsafe { &*cl.vtbl };
    let rect_pipe_id;
    unsafe {
        (vt.ia_set_primitive_topology)(
            cl.as_void_ptr(),
            crate::types::D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST,
        );
        (vt.execute_indirect)(
            cl.as_void_ptr(),
            draw_sig,
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }
    let bound_after_draw = std::mem::take(
        &mut *host_impl
            .bound_topologies
            .lock()
            .unwrap_or_else(|p| p.into_inner()),
    );
    assert_eq!(
        bound_after_draw,
        vec![PrimitiveTopology::TriangleList, PrimitiveTopology::RectList],
        "expected ExecuteIndirect(Draw) to bind RectList after initial TriangleList"
    );
    rect_pipe_id = cl
        .state
        .recording
        .lock()
        .unwrap()
        .bound_graphics_variant
        .expect("bound RectList variant after Draw");
    assert_eq!(
        host_impl
            .created_topologies
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&rect_pipe_id)
            .copied(),
        Some(PrimitiveTopology::RectList)
    );
    let draw_calls = host_impl.take_calls();
    assert!(
        draw_calls
            .iter()
            .any(|c| matches!(c, RecordedIndirectCall::DrawIndirect(..))),
        "expected DrawIndirect call, got {draw_calls:?}"
    );

    // Switch back to TriangleList via a draw, then clear recorded binds and verify
    // ExecuteIndirect(DrawIndexed) independently rebinds RectList before draw_indexed_indirect.
    unsafe {
        (vt.ia_set_primitive_topology)(
            cl.as_void_ptr(),
            crate::types::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        );
        (vt.execute_indirect)(
            cl.as_void_ptr(),
            draw_sig,
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }
    host_impl
        .bound_topologies
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clear();
    let _ = host_impl.take_calls();

    unsafe {
        (vt.ia_set_primitive_topology)(
            cl.as_void_ptr(),
            crate::types::D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST,
        );
        (vt.execute_indirect)(
            cl.as_void_ptr(),
            indexed_sig,
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }
    let bound_after_indexed = host_impl
        .bound_topologies
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    assert_eq!(
        bound_after_indexed,
        vec![PrimitiveTopology::RectList],
        "expected ExecuteIndirect(DrawIndexed) to rebind RectList"
    );
    assert_eq!(
        cl.state.recording.lock().unwrap().bound_graphics_variant,
        Some(rect_pipe_id)
    );
    let indexed_calls = host_impl.take_calls();
    assert!(
        indexed_calls
            .iter()
            .any(|c| matches!(c, RecordedIndirectCall::DrawIndexedIndirect(..))),
        "expected DrawIndexedIndirect call, got {indexed_calls:?}"
    );
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum IndirectShadowEvent {
    BeginPass,
    EndPass,
    Barrier {
        buf: BufferId,
        before: gantry_host_api::resource::ResourceState,
        after: gantry_host_api::resource::ResourceState,
        in_pass: bool,
    },
    CopyBuffer {
        dst: BufferId,
        in_pass: bool,
    },
    CopyBufferToTexture {
        buffer: BufferId,
        offset: u64,
        in_pass: bool,
    },
    Draw {
        in_pass: bool,
    },
    DrawIndirect {
        args: IndirectArgs,
        in_pass: bool,
    },
    DrawIndexedIndirect {
        args: IndirectArgs,
        in_pass: bool,
    },
    Dispatch {
        in_pass: bool,
    },
    DispatchIndirect {
        address: GpuAddress,
        in_pass: bool,
    },
    DispatchIndirectEx {
        args: IndirectArgs,
        in_pass: bool,
    },
    EndCommandList,
}

struct IndirectBarrierSpyHost {
    inner: MockHost,
    features: Features,
    in_pass: AtomicBool,
    events: Mutex<Vec<IndirectShadowEvent>>,
}

impl IndirectBarrierSpyHost {
    fn new() -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.indirect_draws = true;
        features.indirect_dispatch_multi = true;
        features.indirect_dispatch_count = true;
        Self {
            inner,
            features,
            in_pass: AtomicBool::new(false),
            events: Mutex::new(Vec::new()),
        }
    }

    fn take_events(&self) -> Vec<IndirectShadowEvent> {
        std::mem::take(&mut *self.events.lock().unwrap_or_else(|p| p.into_inner()))
    }

    fn push(&self, ev: IndirectShadowEvent) {
        self.events
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(ev);
    }
}

impl HostGpu for IndirectBarrierSpyHost {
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
    fn create_descriptor_heap(
        &self,
        desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
    ) -> GpuResult<gantry_host_api::DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, heap: gantry_host_api::DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
    }
    fn write_descriptors(
        &self,
        heap: gantry_host_api::DescriptorHeapId,
        first: u32,
        descriptors: &[gantry_host_api::descriptor::Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn copy_descriptors(
        &self,
        copies: &[gantry_host_api::descriptor::DescriptorCopy],
    ) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, sig: RootSignatureId) {
        self.inner.destroy_root_signature(sig);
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
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, list: CommandListId) {
        self.inner.destroy_command_list(list);
    }
    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(list)
    }
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.in_pass.store(false, Ordering::Release);
        self.inner.begin_command_list(list)
    }
    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.push(IndirectShadowEvent::EndCommandList);
        self.inner.end_command_list(list)
    }
    fn barriers(
        &self,
        list: CommandListId,
        barriers: &[gantry_host_api::command::Barrier],
    ) -> GpuResult<()> {
        let in_pass = self.in_pass.load(Ordering::Acquire);
        for b in barriers {
            if let gantry_host_api::command::BarrierTarget::Buffer(buf) = b.target {
                self.push(IndirectShadowEvent::Barrier {
                    buf,
                    before: b.before,
                    after: b.after,
                    in_pass,
                });
            }
        }
        self.inner.barriers(list, barriers)
    }
    fn copy_buffer(
        &self,
        list: CommandListId,
        copy: &gantry_host_api::command::BufferCopy,
    ) -> GpuResult<()> {
        self.push(IndirectShadowEvent::CopyBuffer {
            dst: copy.dst_buffer,
            in_pass: self.in_pass.load(Ordering::Acquire),
        });
        self.inner.copy_buffer(list, copy)
    }
    fn copy_texture(
        &self,
        list: CommandListId,
        copy: &gantry_host_api::command::TextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
    ) -> GpuResult<()> {
        self.push(IndirectShadowEvent::CopyBufferToTexture {
            buffer: copy.buffer,
            offset: copy.buffer_offset,
            in_pass: self.in_pass.load(Ordering::Acquire),
        });
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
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
    fn begin_render_pass(
        &self,
        list: CommandListId,
        desc: &gantry_host_api::command::RenderPassDesc<'_>,
    ) -> GpuResult<()> {
        self.in_pass.store(true, Ordering::Release);
        self.push(IndirectShadowEvent::BeginPass);
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.in_pass.store(false, Ordering::Release);
        self.push(IndirectShadowEvent::EndPass);
        self.inner.end_render_pass(list)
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
        table: gantry_host_api::command::DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(list, table)
    }
    fn set_viewports(
        &self,
        list: CommandListId,
        viewports: &[gantry_host_api::command::Viewport],
    ) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(
        &self,
        list: CommandListId,
        scissors: &[gantry_host_api::command::ScissorRect],
    ) -> GpuResult<()> {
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
        self.push(IndirectShadowEvent::Draw {
            in_pass: self.in_pass.load(Ordering::Acquire),
        });
        self.inner.draw(list, args)
    }
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.push(IndirectShadowEvent::Dispatch {
            in_pass: self.in_pass.load(Ordering::Acquire),
        });
        self.inner.dispatch(list, args)
    }
    fn draw_indirect(&self, _list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.push(IndirectShadowEvent::DrawIndirect {
            args,
            in_pass: self.in_pass.load(Ordering::Acquire),
        });
        Ok(())
    }
    fn draw_indexed_indirect(&self, _list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.push(IndirectShadowEvent::DrawIndexedIndirect {
            args,
            in_pass: self.in_pass.load(Ordering::Acquire),
        });
        Ok(())
    }
    fn dispatch_indirect(&self, _list: CommandListId, address: GpuAddress) -> GpuResult<()> {
        self.push(IndirectShadowEvent::DispatchIndirect {
            address,
            in_pass: self.in_pass.load(Ordering::Acquire),
        });
        Ok(())
    }
    fn dispatch_indirect_ex(&self, _list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.push(IndirectShadowEvent::DispatchIndirectEx {
            args,
            in_pass: self.in_pass.load(Ordering::Acquire),
        });
        Ok(())
    }
    fn create_fence(&self, initial_value: u64) -> GpuResult<gantry_host_api::FenceId> {
        self.inner.create_fence(initial_value)
    }
    fn destroy_fence(&self, fence: gantry_host_api::FenceId) {
        self.inner.destroy_fence(fence);
    }
    fn fence_value(&self, fence: gantry_host_api::FenceId) -> GpuResult<u64> {
        self.inner.fence_value(fence)
    }
    fn submit(&self, desc: &gantry_host_api::command::SubmitDesc<'_>) -> GpuResult<()> {
        self.inner.submit(desc)
    }
    fn wait_fence(
        &self,
        fence: gantry_host_api::FenceId,
        value: u64,
        timeout_ns: Option<u64>,
    ) -> GpuResult<()> {
        self.inner.wait_fence(fence, value, timeout_ns)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.inner.wait_idle()
    }
    fn create_swapchain(
        &self,
        desc: &gantry_host_api::swapchain::SwapchainDesc,
    ) -> GpuResult<gantry_host_api::SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
        self.inner.destroy_swapchain(swapchain);
    }
    fn swapchain_info(
        &self,
        swapchain: gantry_host_api::SwapchainId,
    ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.swapchain_info(swapchain)
    }
    fn acquire_next_image(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
        self.inner.acquire_next_image(swapchain, timeout_ns)
    }
    fn present(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        image: gantry_host_api::swapchain::AcquiredImage,
    ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
        self.inner.present(swapchain, image)
    }
    fn resize_swapchain(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.resize_swapchain(swapchain, width, height)
    }
}

fn setup_shadow_indirect_fixture(
    spy: &Arc<IndirectBarrierSpyHost>,
    root_params: &[gantry_host_api::pipeline::RootParameter],
    slab_va: u64,
    slab_size: u64,
) -> (
    ComPtr<ID3D12GraphicsCommandList>,
    Arc<crate::cmdlist::shadow_arena::ShadowArenaOwner>,
    BufferId,
    BufferId,
    GpuAddress,
    ComPtr<ID3D12Resource>,
    *mut c_void,
) {
    use crate::cmdlist::new_xbox_command_list_with_uma_allocator_reaper_and_timeline;
    use crate::cmdlist::shadow_arena::ShadowArenaOwner;
    use crate::host_handle::DeferredHostHandleReaper;
    use crate::resource::{DeferredBufferReaper, DeviceTimeline};
    use crate::rt_control::{DiagPsbUmaMode, RtControlConfig, RtControlState};
    use gantry_host_api::command::Viewport;
    use std::collections::HashMap;
    use std::sync::RwLock;

    let host: Arc<dyn HostGpu> = Arc::clone(spy) as Arc<dyn HostGpu>;
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let descriptors = Arc::new(DescriptorRegistry::new());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let handle_reaper = Arc::new(DeferredHostHandleReaper::new());
    let rt_control = Arc::new(RtControlState::with_config(RtControlConfig::default()));
    rt_control.set_diag_psb_uma_mode(DiagPsbUmaMode::ShadowArena);
    let sa = Arc::new(
        ShadowArenaOwner::new(
            Arc::clone(&host),
            Arc::clone(&buffer_addrs),
            Arc::clone(&reaper),
        )
        .with_device_timeline(Arc::clone(&timeline)),
    );
    let cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host),
        descriptors,
        Arc::clone(&buffer_addrs),
        Arc::new(RwLock::new(HashMap::new())),
        None,
        None,
        Arc::clone(&handle_reaper),
        Some(Arc::clone(&timeline)),
        None,
        Arc::clone(&rt_control),
        None,
        0,
        std::ptr::null_mut(),
    )
    .expect("xbox cmdlist");
    cl.state.set_shadow_arena(Arc::clone(&sa));

    let slab_buf = host
        .create_buffer(
            &BufferDesc::new(
                slab_size,
                BufferUsage {
                    copy_source: true,
                    copy_dest: true,
                    vertex: true,
                    index: true,
                    constant: true,
                    shader_read: true,
                    unordered_access: true,
                    indirect: true,
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("slab buf");
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let entry = sa.ensure_shadow(slab_buf).expect("shadow").entry;
    let shadow_buf = entry.chunks[0].buffer_id;
    let shadow_bda = entry.chunks[0].shadow_bda;
    sa.record_gpu_written_range(slab_buf, 0, 4096);

    let gfx_rs_id = host
        .create_root_signature(&RootSignatureDesc::new(root_params))
        .expect("gfx rs");
    let spirv: [u32; 5] = [0x0723_0203, 0x0001_0500, 0, 1, 0];
    let gfx_tmpl = Arc::new(GraphicsPipelineTemplate::new(
        gfx_rs_id,
        Arc::new(spirv.to_vec()),
        Arc::new(spirv.to_vec()),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        None,
        Default::default(),
        Default::default(),
        1,
        PrimitiveTopology::TriangleList,
        None,
        None,
        crate::pipeline::GraphicsVariantCache::new(),
        None,
    ));
    let _gfx_pso_id = gfx_tmpl
        .get_or_create_owned(&host, &handle_reaper, PrimitiveTopology::TriangleList)
        .expect("gfx pso")
        .id();
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.graphics_pso = Some(BoundGraphicsPso::Vertex(gfx_tmpl));
        rec.bound_graphics_variant = None;
        rec.viewports.push(Viewport {
            x: 0.0,
            y: 0.0,
            width: 64.0,
            height: 64.0,
            min_depth: 0.0,
            max_depth: 1.0,
        });
    }

    let tracker = UploadTracker::default();
    let slab_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(slab_buf),
        D3D12_RESOURCE_DESC::buffer(slab_size, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        slab_va,
        &tracker,
    );
    let sig_dev = create_device(Arc::clone(&host));
    let draw_sig = make_cmdsig(
        &sig_dev,
        16,
        &[arg_simple(D3D12_INDIRECT_ARGUMENT_TYPE_DRAW)],
        std::ptr::null_mut(),
    );
    (cl, sa, slab_buf, shadow_buf, shadow_bda, slab_res, draw_sig)
}

fn verify_shadow_chunk_state_machine(
    events: &[IndirectShadowEvent],
    shadow_buf: BufferId,
    shadow_bda: GpuAddress,
) {
    use gantry_host_api::resource::ResourceState;
    let mut state = ResourceState::UnorderedAccess;
    for ev in events {
        match ev {
            IndirectShadowEvent::Barrier {
                buf,
                before,
                after,
                in_pass,
            } if *buf == shadow_buf => {
                assert!(
                    !in_pass,
                    "shadow chunk barrier must never execute inside a render pass: {ev:?}"
                );
                assert_eq!(
                    *before, state,
                    "barrier before-state mismatch (expected {state:?}): {ev:?} in {events:#?}"
                );
                state = *after;
            }
            IndirectShadowEvent::CopyBuffer { dst, in_pass } if *dst == shadow_buf => {
                assert!(!in_pass, "copy into shadow chunk inside render pass");
                assert_eq!(
                    state,
                    ResourceState::CopyDest,
                    "shadow chunk must be CopyDest during gap copy, got {state:?}"
                );
            }
            IndirectShadowEvent::CopyBufferToTexture {
                buffer, in_pass, ..
            } if *buffer == shadow_buf => {
                assert!(!in_pass, "buf->tex copy inside render pass");
                assert_eq!(
                    state,
                    ResourceState::CopySource,
                    "shadow chunk must be CopySource during CopyBufferToTexture, got {state:?}"
                );
            }
            IndirectShadowEvent::DrawIndirect { args, .. }
            | IndirectShadowEvent::DrawIndexedIndirect { args, .. } => {
                if args.address >= shadow_bda {
                    assert_eq!(
                        state,
                        ResourceState::IndirectArgument,
                        "indirect draw must see IndirectArgument state, got {state:?}"
                    );
                }
            }
            IndirectShadowEvent::DispatchIndirect { address, .. } => {
                if *address >= shadow_bda {
                    assert_eq!(
                        state,
                        ResourceState::IndirectArgument,
                        "dispatch_indirect must see IndirectArgument state, got {state:?}"
                    );
                }
            }
            IndirectShadowEvent::DispatchIndirectEx { args, .. } => {
                if args.address >= shadow_bda || args.count_address.is_some_and(|c| c >= shadow_bda)
                {
                    assert_eq!(
                        state,
                        ResourceState::IndirectArgument,
                        "dispatch_indirect_ex must see IndirectArgument state, got {state:?}"
                    );
                }
            }
            IndirectShadowEvent::Dispatch { .. } => {
                assert_eq!(
                    state,
                    ResourceState::UnorderedAccess,
                    "dispatch must see UnorderedAccess state, got {state:?}"
                );
            }
            IndirectShadowEvent::EndCommandList => {
                assert_eq!(
                    state,
                    ResourceState::UnorderedAccess,
                    "shadow chunk must return to UnorderedAccess before end_command_list, got {state:?}"
                );
            }
            _ => {}
        }
    }
    assert_eq!(state, ResourceState::UnorderedAccess);
}

#[test]
fn shadow_arena_1096_copy_buffer_to_texture_restores_indirect_chunk_and_returns_to_uav() {
    use crate::cmdlist::cmd_close;
    use crate::cmdlist::copy::cmd_copy_texture_region;
    use crate::cmdlist::indirect::cmd_execute_indirect;
    use gantry_host_api::resource::{ResourceState, TextureUsage};

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _indirect_guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    let spy = Arc::new(IndirectBarrierSpyHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&spy) as Arc<dyn HostGpu>;
    let (cl, sa, _slab_buf, shadow_buf, shadow_bda, slab_res, draw_sig) =
        setup_shadow_indirect_fixture(&spy, &[], 0x7_8000_0000, 64 * 1024);

    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
            TextureUsage {
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .expect("dst tex");
    let tracker = UploadTracker::default();
    let tex_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: tex_id,
            format: gantry_host_api::resource::Format::R8G8B8A8Unorm,
        },
        D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_R8G8B8A8_UNORM, 4, 4, 1),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        &tracker,
    );

    let make_copy_locs = |src_off: u64| {
        let dst = D3D12_TEXTURE_COPY_LOCATION::subresource(tex_res.as_void_ptr(), 0);
        let src = D3D12_TEXTURE_COPY_LOCATION::placed_footprint(
            slab_res.as_void_ptr(),
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                offset: src_off,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                width: 4,
                height: 4,
                depth: 1,
                row_pitch: 256,
            },
        );
        (dst, src)
    };

    spy.take_events();
    // 1. AllShadow indirect draw transitions chunk -> IndirectArgument.
    unsafe {
        cmd_execute_indirect(
            cl.as_void_ptr(),
            draw_sig,
            1,
            slab_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }
    // 2. CopyTextureRegion (buf -> tex) from AllShadow range [0..1024).
    let (dst_loc, src_all_shadow) = make_copy_locs(0);
    unsafe {
        cmd_copy_texture_region(
            cl.as_void_ptr(),
            &dst_loc,
            0,
            0,
            0,
            &src_all_shadow,
            std::ptr::null(),
        );
    }
    assert!(
        cl.state
            .recording
            .lock()
            .unwrap()
            .shadow_chunks_in_indirect_state
            .is_empty(),
        "CopyBufferToTexture must restore shadow chunk out of IndirectArgument tracking"
    );
    // 3. Second AllShadow indirect draw must re-transition UA -> IndirectArgument.
    unsafe {
        cmd_execute_indirect(
            cl.as_void_ptr(),
            draw_sig,
            1,
            slab_res.as_void_ptr(),
            16,
            std::ptr::null_mut(),
            0,
        );
    }
    // 4. CopyTextureRegion (buf -> tex) from Mixed range [3584..4608) must restore
    //    IndirectArgument -> UA BEFORE the gap copy_buffer into shadow_buf!
    let (dst_loc2, src_mixed) = make_copy_locs(3584);
    unsafe {
        cmd_copy_texture_region(
            cl.as_void_ptr(),
            &dst_loc2,
            0,
            0,
            0,
            &src_mixed,
            std::ptr::null(),
        );
    }
    let hr = unsafe { cmd_close(cl.as_void_ptr()) };
    let last_err = cl.state.recording.lock().unwrap().last_error;
    assert_eq!(hr, S_OK, "cmd_close failed: last_error={last_err:?}");

    let events = spy.take_events();
    verify_shadow_chunk_state_machine(&events, shadow_buf, shadow_bda);
    let copy_sources: Vec<BufferId> = events
        .iter()
        .filter_map(|e| match e {
            IndirectShadowEvent::CopyBufferToTexture { buffer, .. } => Some(*buffer),
            _ => None,
        })
        .collect();
    assert_eq!(copy_sources, vec![shadow_buf, shadow_buf]);
    let ua_to_ind = events
        .iter()
        .filter(|e| {
            matches!(
                e,
                IndirectShadowEvent::Barrier {
                    buf,
                    before: ResourceState::UnorderedAccess,
                    after: ResourceState::IndirectArgument,
                    ..
                } if *buf == shadow_buf
            )
        })
        .count();
    assert_eq!(
        ua_to_ind, 2,
        "expected UA->IndirectArgument for both indirect draws separated by CopyBufferToTexture: {events:#?}"
    );
    // Under `#1095`/`#1098`, recording-time `promote_range_to_shadow` defers gap copies into
    // `pending_pre_submit_copies` instead of emitting them into the unsubmitted command list.
    assert!(
        sa.has_pending_pre_submit_copies(),
        "expected Mixed buf->tex copy to enqueue pending pre-submit gap copies"
    );
    let flushed = sa
        .flush_pending_pre_submit_copies(&*host, |cmd, _| {
            host.destroy_command_list(cmd);
            Ok(())
        })
        .expect("flush pending pre-submit copies");
    assert!(flushed >= 1, "expected flushed pre-submit gap copies");
    let flush_events = spy.take_events();
    let gap_copies = flush_events
        .iter()
        .filter(|e| {
            matches!(
                e,
                IndirectShadowEvent::CopyBuffer { dst, .. } if *dst == shadow_buf
            )
        })
        .count();
    assert!(
        gap_copies >= 1,
        "expected Mixed buf->tex copy to promote gaps into shadow_buf on pre-submit flush: {flush_events:#?}"
    );
    unsafe { com_release(draw_sig) };
}

#[test]
fn shadow_arena_1096_graphics_root_uav_without_promotion_restores_indirect_chunk() {
    use crate::cmdlist::cmd_close;
    use crate::cmdlist::draws::cmd_draw_instanced;
    use crate::cmdlist::indirect::cmd_execute_indirect;
    use gantry_host_api::resource::ResourceState;

    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _indirect_guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());

    let spy = Arc::new(IndirectBarrierSpyHost::new());
    let slab_va = 0x7_8100_0000u64;
    let (cl, sa, slab_buf, shadow_buf, shadow_bda, slab_res, draw_sig) =
        setup_shadow_indirect_fixture(
            &spy,
            &[gantry_host_api::pipeline::RootParameter::Uav {
                shader_register: 0,
                register_space: 0,
            }],
            slab_va,
            64 * 1024,
        );
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.graphics_root.bound = true;
        rec.graphics_root.params.push(RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        });
    }

    spy.take_events();
    // 1. Two consecutive AllShadow indirect draws with NO root UAV bound: 1 pass, 1 barrier.
    unsafe {
        cmd_execute_indirect(
            cl.as_void_ptr(),
            draw_sig,
            1,
            slab_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        cmd_execute_indirect(
            cl.as_void_ptr(),
            draw_sig,
            1,
            slab_res.as_void_ptr(),
            16,
            std::ptr::null_mut(),
            0,
        );
    }
    let steady_evs = spy.take_events();
    assert_eq!(
        steady_evs
            .iter()
            .filter(|e| matches!(e, IndirectShadowEvent::BeginPass))
            .count(),
        1,
        "steady-state AllShadow indirect draws must stay in 1 render pass"
    );
    assert_eq!(
        steady_evs
            .iter()
            .filter(|e| matches!(e, IndirectShadowEvent::EndPass))
            .count(),
        0,
        "steady-state AllShadow indirect draws must not split render pass"
    );

    // 2. Bind an ALREADY-AllShadow root UAV (zero promotions!) and draw:
    //    must end the pass, restore shadow_buf IndirectArgument -> UnorderedAccess, and clear tracking.
    let slab_host_bda = spy.buffer_address(slab_buf).expect("slab_host_bda");
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.graphics_root
            .descriptors
            .insert(0, (slab_host_bda, 256, Some(slab_buf), None));
        rec.graphics_root.mark_all_dirty();
    }
    unsafe {
        cmd_draw_instanced(cl.as_void_ptr(), 3, 1, 0, 0);
    }
    assert!(
        cl.state
            .recording
            .lock()
            .unwrap()
            .shadow_chunks_in_indirect_state
            .is_empty(),
        "graphics root UAV without promotion must clear indirect tracking"
    );
    let uav_evs = spy.take_events();
    assert!(
        uav_evs.iter().any(|e| matches!(
            e,
            IndirectShadowEvent::Barrier {
                buf,
                before: ResourceState::IndirectArgument,
                after: ResourceState::UnorderedAccess,
                in_pass: false,
            } if *buf == shadow_buf
        )),
        "expected IndirectArgument->UA restore before AllShadow graphics root UAV draw: {uav_evs:#?}"
    );
    assert!(
        uav_evs
            .iter()
            .any(|e| matches!(e, IndirectShadowEvent::Draw { in_pass: true }))
    );

    // 3. Clear root UAV and run another AllShadow indirect draw: must re-emit UA->IndirectArgument!
    {
        let mut rec = cl.state.recording.lock().unwrap();
        rec.graphics_root.descriptors.clear();
        rec.graphics_root.mark_all_dirty();
    }
    unsafe {
        cmd_execute_indirect(
            cl.as_void_ptr(),
            draw_sig,
            1,
            slab_res.as_void_ptr(),
            32,
            std::ptr::null_mut(),
            0,
        );
    }
    let after_evs = spy.take_events();
    assert!(
        after_evs.iter().any(|e| matches!(
            e,
            IndirectShadowEvent::Barrier {
                buf,
                before: ResourceState::UnorderedAccess,
                after: ResourceState::IndirectArgument,
                in_pass: false,
            } if *buf == shadow_buf
        )),
        "expected subsequent indirect draw to re-emit UA->IndirectArgument: {after_evs:#?}"
    );

    // 4. Outside a render pass (`!in_pass`), prepare_graphics_shadow_state with a bound
    //    bindless heap must also restore tracked indirect chunks without needing root_promotions.
    {
        use crate::heap::{OwnedHeapBacking, try_alloc_descriptor_heap_storage};
        use crate::types::{
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        };
        use gantry_host_api::descriptor::{DescriptorHeapDesc, DescriptorKind};
        use std::collections::HashMap;
        use std::sync::RwLock;
        use std::sync::atomic::AtomicU64;

        let host: Arc<dyn HostGpu> = Arc::clone(&spy) as Arc<dyn HostGpu>;
        let heap_id = host
            .create_descriptor_heap(&DescriptorHeapDesc::new(
                DescriptorKind::ShaderResourceView,
                8,
            ))
            .expect("heap");
        let (storage, slots) = try_alloc_descriptor_heap_storage(8).expect("storage");
        let handle_reaper = Arc::new(crate::host_handle::DeferredHostHandleReaper::new_detached());
        let heap_entry = Arc::new(crate::heap::HeapEntry {
            order: crate::heap::SlotOrder::default(),
            desc: D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 8,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            host_heap: Some(Arc::new(crate::host_handle::OwnedDescriptorHeap::new(
                Arc::clone(&host),
                heap_id,
                handle_reaper,
            ))),
            cpu_backing: crate::heap::HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
            slots: RwLock::new(slots),
            texture_view_slots: Default::default(),
            buffer_bda_slots: Default::default(),
            uav_subresources: Default::default(),
            buffer_view_meta: Default::default(),
            last_reconciled_shadow_gen: AtomicU64::new(0),
            last_synced: Default::default(),
            com_ptr: AtomicUsize::new(0),
            tracking: Default::default(),
        });
        let mut rec = cl.state.recording.lock().unwrap();
        rec.end_pass_if_active(&*host);
        rec.bound_cbv_srv_uav_heap = Some(heap_entry);
        rec.prepare_graphics_shadow_state(&*host, Some(&*sa), true)
            .expect("prepare_graphics_shadow_state outside pass");
        assert!(
            rec.shadow_chunks_in_indirect_state.is_empty(),
            "outside-pass graphics draw with bindless heap must restore indirect chunks"
        );
    }

    let hr = unsafe { cmd_close(cl.as_void_ptr()) };
    let last_err = cl.state.recording.lock().unwrap().last_error;
    assert_eq!(hr, S_OK, "cmd_close failed: last_error={last_err:?}");
    let mut all_evs = steady_evs;
    all_evs.extend(uav_evs);
    all_evs.extend(after_evs);
    all_evs.extend(spy.take_events());
    verify_shadow_chunk_state_machine(&all_evs, shadow_buf, shadow_bda);
    unsafe { com_release(draw_sig) };
}

#[test]
fn shadow_arena_1096_replay_indirect_barrier_symmetry_and_no_duplicates() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    use crate::cmdlist::recording::ReplayOp;
    use crate::cmdlist::replay_ops_with_boundary_and_va;
    use crate::cmdlist::shadow_arena::ShadowArenaOwner;
    use crate::resource::{DeferredBufferReaper, DeviceTimeline};
    use gantry_host_api::command::{BufferTextureCopy, Extent3, Rect, TextureSubresource};
    use gantry_host_api::resource::{ResourceState, TextureAspect, TextureUsage};

    let spy = Arc::new(IndirectBarrierSpyHost::new());
    let host: Arc<dyn HostGpu> = Arc::clone(&spy) as Arc<dyn HostGpu>;
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let sa = ShadowArenaOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&reaper),
    )
    .with_device_timeline(Arc::clone(&timeline));

    let slab_size = 64 * 1024u64;
    let slab_va = 0x7_8200_0000u64;
    let slab_buf = host
        .create_buffer(
            &BufferDesc::new(
                slab_size,
                BufferUsage {
                    copy_source: true,
                    copy_dest: true,
                    vertex: true,
                    index: true,
                    constant: true,
                    shader_read: true,
                    unordered_access: true,
                    indirect: true,
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("slab buf");
    let slab_bda = host.buffer_address(slab_buf).expect("slab bda");
    buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
    let entry = sa.ensure_shadow(slab_buf).expect("shadow").entry;
    let shadow_buf = entry.chunks[0].buffer_id;
    let shadow_bda = entry.chunks[0].shadow_bda;
    sa.record_gpu_written_range(slab_buf, 0, 4096);

    let tex_id = host
        .create_texture(&TextureDesc::texture_2d(
            4,
            4,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
            TextureUsage {
                copy_dest: true,
                ..TextureUsage::NONE
            },
        ))
        .expect("tex");

    let area = Some(Rect {
        x: 0,
        y: 0,
        width: 16,
        height: 16,
    });
    let gfx_ops = vec![
        ReplayOp::BeginRenderPass {
            colors: Vec::new(),
            depth: None,
            area,
        },
        ReplayOp::DrawIndirect(IndirectArgs::draws(slab_bda, 1)),
        ReplayOp::DrawIndexedIndirect(IndirectArgs::indexed_draws(slab_bda + 64, 1)),
        ReplayOp::EndRenderPass,
        ReplayOp::BeginRenderPass {
            colors: Vec::new(),
            depth: None,
            area,
        },
        ReplayOp::DrawIndirect(IndirectArgs::draws(slab_bda + 128, 1)),
        ReplayOp::EndRenderPass,
        ReplayOp::CopyBufferToTexture(BufferTextureCopy {
            buffer: slab_buf,
            buffer_offset: 0,
            row_pitch: 256,
            slice_pitch: 1024,
            texture: TextureSubresource::whole(tex_id, TextureAspect::Color),
            extent: Extent3::texture_2d(4, 4),
        }),
        ReplayOp::BeginRenderPass {
            colors: Vec::new(),
            depth: None,
            area,
        },
        ReplayOp::DrawIndirect(IndirectArgs::draws(slab_bda + 192, 1)),
        ReplayOp::EndRenderPass,
    ];

    let gfx_cmd = host
        .create_command_list(CommandListKind::Graphics)
        .expect("gfx cmd");
    spy.take_events();
    replay_ops_with_boundary_and_va(
        &*host,
        gfx_cmd,
        CommandListKind::Graphics,
        &gfx_ops,
        &mut None,
        None,
        None,
        Some(&sa),
        true,
        false,
    )
    .expect("gfx replay");
    let gfx_events = spy.take_events();
    verify_shadow_chunk_state_machine(&gfx_events, shadow_buf, shadow_bda);

    // Every indirect draw op must have redirected to shadow_bda.
    let draw_ind_addrs: Vec<u64> = gfx_events
        .iter()
        .filter_map(|e| match e {
            IndirectShadowEvent::DrawIndirect { args, .. } => Some(args.address),
            _ => None,
        })
        .collect();
    assert_eq!(
        draw_ind_addrs,
        vec![shadow_bda, shadow_bda + 128, shadow_bda + 192]
    );
    let draw_idx_addrs: Vec<u64> = gfx_events
        .iter()
        .filter_map(|e| match e {
            IndirectShadowEvent::DrawIndexedIndirect { args, .. } => Some(args.address),
            _ => None,
        })
        .collect();
    assert_eq!(draw_idx_addrs, vec![shadow_bda + 64]);

    // Across the two consecutive render passes with no intervening copy/dispatch,
    // only ONE UA->IndirectArgument barrier should be emitted (before pass 1).
    let copy_idx = gfx_events
        .iter()
        .position(|e| matches!(e, IndirectShadowEvent::CopyBufferToTexture { .. }))
        .expect("copy event");
    let ua_to_ind_before_copy = gfx_events[..copy_idx]
        .iter()
        .filter(|e| {
            matches!(
                e,
                IndirectShadowEvent::Barrier {
                    buf,
                    before: ResourceState::UnorderedAccess,
                    after: ResourceState::IndirectArgument,
                    ..
                } if *buf == shadow_buf
            )
        })
        .count();
    assert_eq!(
        ua_to_ind_before_copy, 1,
        "consecutive indirect render passes must share one UA->IndirectArgument transition: {gfx_events:#?}"
    );
    host.destroy_command_list(gfx_cmd);

    // Compute replay: DispatchIndirectEx (AllShadow arg + count on same chunk),
    // Dispatch (must restore to UA first), DispatchIndirect, then DispatchIndirectEx
    // with AllShadow arg [0..16) and Mixed count [4094..4098) on the same chunk.
    let cs_rs = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("cs rs");
    let cs_spirv = [0x0723_0203u32, 0x0001_0300, 0, 1, 0];
    let cs_pso = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            cs_rs,
            gantry_host_api::pipeline::ShaderDesc::new(
                ShaderStage::Compute,
                gantry_host_api::pipeline::ShaderCode::Spirv(&cs_spirv),
                "main",
            ),
        ))
        .expect("cs pso");
    let cmp_cmd = host
        .create_command_list(CommandListKind::Compute)
        .expect("cmp cmd");
    let cmp_ops = vec![
        ReplayOp::BindComputePipeline(cs_pso),
        ReplayOp::DispatchIndirectEx(
            IndirectArgs::dispatches(slab_bda + 256, 2, 16).counted_by(slab_bda + 512),
        ),
        ReplayOp::Dispatch(DispatchArgs::new(1, 1, 1)),
        ReplayOp::DispatchIndirect(slab_bda + 576),
        ReplayOp::DispatchIndirectEx(
            IndirectArgs::dispatches(slab_bda, 1, 16).counted_by(slab_bda + 4094),
        ),
    ];
    spy.take_events();
    replay_ops_with_boundary_and_va(
        &*host,
        cmp_cmd,
        CommandListKind::Compute,
        &cmp_ops,
        &mut None,
        None,
        None,
        Some(&sa),
        true,
        false,
    )
    .expect("compute replay");
    let cmp_events = spy.take_events();
    verify_shadow_chunk_state_machine(&cmp_events, shadow_buf, shadow_bda);
    let disp_ex_args: Vec<IndirectArgs> = cmp_events
        .iter()
        .filter_map(|e| match e {
            IndirectShadowEvent::DispatchIndirectEx { args, .. } => Some(*args),
            _ => None,
        })
        .collect();
    assert_eq!(disp_ex_args.len(), 2);
    assert_eq!(disp_ex_args[0].address, shadow_bda + 256);
    assert_eq!(disp_ex_args[0].count_address, Some(shadow_bda + 512));
    assert_eq!(disp_ex_args[1].address, shadow_bda);
    assert_eq!(disp_ex_args[1].count_address, Some(shadow_bda + 4094));
    // Under `#1095`/`#1098`, replay `promote_range_to_shadow` defers gap copies into
    // `pending_pre_submit_copies` flushed before submission.
    assert!(
        sa.has_pending_pre_submit_copies(),
        "expected Mixed count promotion to enqueue pending pre-submit gap copy"
    );
    let flushed = sa
        .flush_pending_pre_submit_copies(&*host, |cmd, _| {
            host.destroy_command_list(cmd);
            Ok(())
        })
        .expect("flush pending pre-submit copies");
    assert!(flushed >= 1, "expected flushed pre-submit gap copy");
    let flush_events = spy.take_events();
    assert!(
        flush_events.iter().any(|e| matches!(
            e,
            IndirectShadowEvent::CopyBuffer { dst, .. } if *dst == shadow_buf
        )),
        "expected Mixed count promotion gap copy into shadow_buf on pre-submit flush: {flush_events:#?}"
    );
    host.destroy_command_list(cmp_cmd);
}

fn build_test_mesh_ext_unrooted_psb_spirv() -> Vec<u32> {
    fn emit_inst(dst: &mut Vec<u32>, op: u32, ops: &[u32]) {
        dst.push((((ops.len() + 1) as u32) << 16) | (op & 0xFFFF));
        dst.extend_from_slice(ops);
    }
    fn emit_str_words(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
        let (chunks, remainder) = bytes.as_chunks::<4>();
        debug_assert!(remainder.is_empty());
        chunks.iter().map(|&c| u32::from_le_bytes(c)).collect()
    }

    let mut w = vec![0x0723_0203u32, 0x0001_0400, 0, 64, 0];
    emit_inst(&mut w, 17 /* OpCapability */, &[1 /* Shader */]);
    emit_inst(&mut w, 17 /* OpCapability */, &[11 /* Int64 */]);
    emit_inst(
        &mut w,
        17, /* OpCapability */
        &[5347 /* PhysicalStorageBufferAddresses */],
    );
    emit_inst(
        &mut w,
        17, /* OpCapability */
        &[5283 /* MeshShadingEXT */],
    );
    emit_inst(&mut w, 10, &emit_str_words("SPV_EXT_mesh_shader"));
    emit_inst(
        &mut w,
        10,
        &emit_str_words("SPV_KHR_physical_storage_buffer"),
    );
    emit_inst(&mut w, 14, &[5348, 1]);

    let main_fn = 1u32;
    let pc_var = 35u32;
    let mut ep = vec![5365 /* MeshEXT */, main_fn];
    ep.extend(emit_str_words("main"));
    ep.push(pc_var);
    emit_inst(&mut w, 15 /* OpEntryPoint */, &ep);
    emit_inst(&mut w, 16, &[main_fn, 17 /* LocalSize */, 1, 1, 1]);
    emit_inst(&mut w, 16, &[main_fn, 26 /* OutputVertices */, 3]);
    emit_inst(&mut w, 16, &[main_fn, 5270 /* OutputPrimitivesEXT */, 1]);
    emit_inst(&mut w, 16, &[main_fn, 5298 /* OutputTrianglesEXT */]);

    let ty_root = 6u32;
    emit_inst(&mut w, 71, &[ty_root, 2 /* Block */]);
    emit_inst(&mut w, 72, &[ty_root, 0, 35 /* Offset */, 0]);
    emit_inst(&mut w, 72, &[ty_root, 1, 35 /* Offset */, 16]);

    emit_inst(&mut w, 19, &[10]); // void
    emit_inst(&mut w, 21, &[13, 32, 0]); // u32
    emit_inst(&mut w, 21, &[14, 64, 0]); // u64
    emit_inst(&mut w, 23, &[15, 13, 2]); // uvec2
    emit_inst(&mut w, 23, &[16, 13, 4]); // uvec4
    emit_inst(&mut w, 30, &[ty_root, 15, 16]); // root struct
    emit_inst(&mut w, 32, &[7, 9, ty_root]); // ptr PushConstant root
    emit_inst(&mut w, 32, &[9, 9, 16]); // ptr PushConstant uvec4
    emit_inst(&mut w, 32, &[17, 5349, 13]); // ptr PSB u32
    emit_inst(&mut w, 33, &[12, 10]); // fn() -> void
    emit_inst(&mut w, 43, &[13, 20, 1]); // u32(1)
    emit_inst(&mut w, 43, &[14, 21, 32, 0]); // u64(32)
    emit_inst(&mut w, 59, &[7, pc_var, 9]); // PushConstant var

    emit_inst(&mut w, 54, &[10, main_fn, 0, 12]);
    emit_inst(&mut w, 248, &[40]);
    emit_inst(&mut w, 65, &[9, 41, pc_var, 20]); // &root.desc
    emit_inst(&mut w, 61, &[16, 42, 41]); // desc
    emit_inst(&mut w, 81, &[13, 43, 42, 0]); // lo
    emit_inst(&mut w, 81, &[13, 44, 42, 1]); // hi
    emit_inst(&mut w, 113, &[14, 45, 43]); // lo64
    emit_inst(&mut w, 113, &[14, 46, 44]); // hi64
    emit_inst(&mut w, 196, &[14, 47, 46, 21]); // hi64 << 32
    emit_inst(&mut w, 197, &[14, 48, 45, 47]); // root_addr
    emit_inst(&mut w, 120, &[17, 49, 48]); // root_ptr
    emit_inst(&mut w, 61, &[13, 50, 49, 2, 4]); // second-order va word
    emit_inst(&mut w, 113, &[14, 51, 50]); // unrooted u64
    emit_inst(&mut w, 120, &[17, 52, 51]); // unrooted ptr
    emit_inst(&mut w, 61, &[13, 53, 52, 2, 4]); // unrooted load
    emit_inst(&mut w, 253, &[]);
    emit_inst(&mut w, 56, &[]);
    w
}

#[test]
fn xbox_mesh_va_table_admits_single_and_multi_arg_indirect_and_fails_closed() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _guard = INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    use crate::cmdlist::BufferAddressRegistry;
    use crate::cmdlist::draws::cmd_set_pipeline_state;
    use crate::cmdlist::indirect::cmd_execute_indirect;
    use crate::cmdlist::roots::cmd_set_graphics_root_signature;
    use crate::cmdlist::va_table::{GpuVaTableOwner, VA_TABLE_SHADER_BINDING_DWORDS};
    use crate::cmdlist::{
        new_xbox_command_list, new_xbox_command_list_with_uma_allocator_reaper_and_timeline,
    };
    use crate::pipeline::{
        FssmVaRewriteOutcome, MeshPipelineTemplate, new_mesh_pipeline_with_root_params,
        rewrite_fssm_mesh_va_table,
    };
    use crate::resource::{DeferredBufferReaper, DeviceTimeline};
    use crate::root_sig::{NyrsRootSignature, RootParamMeta, new_root_signature};
    use crate::rt_control::{RtControlConfig, RtControlState};
    use crate::trace::snapshot_gpu_execution_milestones;
    use crate::types::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_DESC, DXGI_SAMPLE_DESC,
    };
    use gantry_host_api::descriptor::DescriptorKind;
    use gantry_host_api::pipeline::{DepthState, RasterState, RenderTargetState, TableRange};

    let host_impl = Arc::new(IndirectRecordingHost::new());
    let host: Arc<dyn HostGpu> = host_impl.clone();
    let descriptors = Arc::new(DescriptorRegistry::new());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let buf_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let tracker = UploadTracker::with_dirty_page_tracker(None);
    let va_owner = Arc::new(GpuVaTableOwner::new(
        Arc::clone(&host),
        Arc::clone(&buffer_addrs),
        Arc::clone(&buf_reaper),
    ));

    let root_params = vec![
        RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange::new(DescriptorKind::ConstantBufferView, 4)],
        },
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        },
    ];
    let rs_meta = NyrsRootSignature {
        parameters: root_params.clone(),
        static_samplers: Vec::new(),
    };
    let rs_id = crate::root_sig_host::create_on_host(&rs_meta, &*host).expect("rs");
    let rs_com = new_root_signature(
        Arc::clone(&host),
        rs_id,
        rs_meta.parameters.clone(),
        rs_meta.static_samplers.clone(),
    );
    let (va_rs_meta, va_param_idx) = rs_meta.with_appended_va_table_param();
    assert_eq!(va_param_idx, root_params.len() as u32);
    let va_rs_id =
        crate::root_sig_host::create_augmented_on_host(&va_rs_meta, &*host, &[]).expect("va rs");

    let unrewritten_ms = build_test_mesh_ext_unrooted_psb_spirv();
    let FssmVaRewriteOutcome::Rewritten {
        words: rewritten_ms,
        ..
    } = rewrite_fssm_mesh_va_table(&unrewritten_ms, &root_params)
    else {
        panic!("expected mesh SPIR-V to rewrite cleanly");
    };
    let empty_ps = vec![0x0723_0203u32, 0x0001_0300, 0, 1, 0];

    let make_mock_mesh_pso =
        |pso_rs_id: RootSignatureId, ms_words: &[u32], params: Vec<RootParamMeta>| {
            let pipe_id = host
                .create_graphics_pipeline(&GraphicsPipelineDesc {
                    root_signature: pso_rs_id,
                    vertex: gantry_host_api::pipeline::ShaderDesc::new(
                        ShaderStage::Vertex,
                        gantry_host_api::pipeline::ShaderCode::Spirv(&[0x0723_0203]),
                        "main",
                    ),
                    fragment: gantry_host_api::pipeline::ShaderDesc::new(
                        ShaderStage::Fragment,
                        gantry_host_api::pipeline::ShaderCode::Spirv(&empty_ps),
                        "main",
                    ),
                    vertices: &[],
                    topology: PrimitiveTopology::TriangleList,
                    render_targets: &[RenderTargetState::new(
                        gantry_host_api::resource::Format::R8G8B8A8Unorm,
                    )],
                    depth_format: None,
                    depth: DepthState::default(),
                    raster: RasterState::default(),
                    sample_count: 1,
                })
                .expect("mock mesh pipe");
            new_mesh_pipeline_with_root_params(
                Arc::clone(&host),
                MeshPipelineTemplate::from_materialized(
                    pso_rs_id,
                    Arc::new(crate::host_handle::OwnedGraphicsPipeline::new_detached(
                        Arc::clone(&host),
                        pipe_id,
                    )),
                    Some(Arc::new(
                        crate::host_handle::OwnedRootSignature::new_detached(
                            Arc::clone(&host),
                            pso_rs_id,
                        ),
                    )),
                ),
                ms_words,
                &empty_ps,
                params,
            )
        };
    let unrooted_mesh_pso = make_mock_mesh_pso(rs_id, &unrewritten_ms, root_params.clone());
    let va_mesh_pso = make_mock_mesh_pso(va_rs_id, &rewritten_ms, root_params.clone());
    assert!(
        va_mesh_pso
            .state
            .mesh_va_table_meta()
            .uses_va_translated_bda
    );
    assert_eq!(
        va_mesh_pso.state.mesh_va_table_meta().va_table_root_param,
        Some(va_param_idx)
    );
    assert!(!va_mesh_pso.state.graphics_guard_flags().uses_unrooted_bda);
    assert!(
        unrooted_mesh_pso
            .state
            .graphics_guard_flags()
            .uses_unrooted_bda
    );

    let rtv_tex = host
        .create_texture(&TextureDesc::texture_2d(
            8,
            8,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
            gantry_host_api::resource::TextureUsage {
                render_target: true,
                ..gantry_host_api::resource::TextureUsage::NONE
            },
        ))
        .expect("rtv tex");
    let rtv_view = host
        .create_texture_view(&TextureViewDesc {
            texture: rtv_tex,
            format: gantry_host_api::resource::Format::R8G8B8A8Unorm,
            dimension: gantry_host_api::resource::TextureViewDimension::D2,
            aspect: gantry_host_api::resource::TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })
        .expect("rtv view");

    let arg_buf_id = host
        .create_buffer(
            &BufferDesc::new(
                256,
                BufferUsage {
                    indirect: true,
                    shader_read: true,
                    ..BufferUsage::NONE
                },
            )
            .in_memory(MemoryClass::Upload),
        )
        .expect("arg buf");
    {
        let mut mapped = host.map_buffer(arg_buf_id, 0, 256).expect("map arg");
        let words: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        mapped.write(0, &bytes).expect("write arg");
        host.unmap_buffer(mapped);
    }
    let arg_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(arg_buf_id),
        D3D12_RESOURCE_DESC {
            dimension: crate::types::D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: 256,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: crate::types::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: 0,
        },
        D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        },
        0,
        MemoryClass::Upload,
        0,
        &tracker,
    );

    let sig_dev = create_device(Arc::clone(&host));
    let sig_single_mesh = new_command_signature(
        sig_dev.clone(),
        ValidatedCommandSignature {
            byte_stride: 12,
            node_mask: 0,
            arguments: vec![IndirectArgumentDesc::DispatchMesh],
            root_signature: None,
        },
    );
    let multi_rs_params = vec![
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        },
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        },
    ];
    let multi_rs_meta = NyrsRootSignature {
        parameters: multi_rs_params.clone(),
        static_samplers: Vec::new(),
    };
    let (multi_va_rs_meta, multi_va_param_idx) = multi_rs_meta.with_appended_va_table_param();
    let multi_va_rs_id =
        crate::root_sig_host::create_augmented_on_host(&multi_va_rs_meta, &*host, &[])
            .expect("multi va rs");
    let FssmVaRewriteOutcome::Rewritten {
        words: multi_rewritten_ms,
        ..
    } = rewrite_fssm_mesh_va_table(&unrewritten_ms, &multi_rs_params)
    else {
        panic!("expected multi mesh SPIR-V to rewrite cleanly");
    };
    let multi_va_mesh_pso =
        make_mock_mesh_pso(multi_va_rs_id, &multi_rewritten_ms, multi_rs_params);
    let sig_multi_mesh = new_command_signature(
        sig_dev,
        ValidatedCommandSignature {
            byte_stride: 16,
            node_mask: 0,
            arguments: vec![
                IndirectArgumentDesc::Constant {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 0,
                    num_32bit_values_to_set: 1,
                },
                IndirectArgumentDesc::DispatchMesh,
            ],
            root_signature: Some(new_root_signature(
                Arc::clone(&host),
                rs_id,
                multi_rs_meta.parameters,
                multi_rs_meta.static_samplers,
            )),
        },
    );

    // 1. Live GpuVaTableOwner on Xbox command list.
    let xbox_cl = new_xbox_command_list_with_uma_allocator_reaper_and_timeline(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(std::sync::RwLock::new(std::collections::HashMap::new())),
        None,
        None,
        Arc::new(crate::host_handle::DeferredHostHandleReaper::new_detached()),
        None,
        Some(Arc::clone(&va_owner)),
        Arc::new(RtControlState::with_config(RtControlConfig::default())),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("xbox cl with va");
    let xbox_ptr = xbox_cl.as_void_ptr();
    xbox_cl
        .state
        .recording
        .lock()
        .unwrap()
        .bound_rtvs
        .push(rtv_view);

    // 1a. Unrewritten mesh PSO still fail-closed skips both single-arg and multi-arg DispatchMesh.
    let before_skip = snapshot_gpu_execution_milestones();
    unsafe {
        cmd_set_graphics_root_signature(xbox_ptr, rs_com.as_void_ptr());
        cmd_set_pipeline_state(xbox_ptr, unrooted_mesh_pso.as_void_ptr());
        cmd_execute_indirect(
            xbox_ptr,
            sig_single_mesh.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        cmd_execute_indirect(
            xbox_ptr,
            sig_multi_mesh.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }
    let skip_calls = host_impl.take_calls();
    assert!(
        skip_calls.is_empty(),
        "unrewritten unrooted mesh PSO must emit zero host calls: {skip_calls:?}"
    );
    let skip_delta = snapshot_gpu_execution_milestones().saturating_sub(before_skip);
    assert_eq!(skip_delta.inline_va_draws_skipped, 2);
    assert_eq!(skip_delta.mesh_draws_skipped, 2);

    // 1b. Rewritten VA-table mesh PSO binds 8-dword VaTableHeader push constants and admits both
    //     single-arg and multi-arg ExecuteIndirect(DispatchMesh)!
    let before_ok = snapshot_gpu_execution_milestones();
    unsafe {
        cmd_set_pipeline_state(xbox_ptr, va_mesh_pso.as_void_ptr());
        cmd_execute_indirect(
            xbox_ptr,
            sig_single_mesh.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        cmd_set_pipeline_state(xbox_ptr, multi_va_mesh_pso.as_void_ptr());
        cmd_execute_indirect(
            xbox_ptr,
            sig_multi_mesh.as_void_ptr(),
            2,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }
    let ok_calls = host_impl.take_calls();
    let va_pushes: Vec<(u32, usize)> = ok_calls
        .iter()
        .filter_map(|c| match c {
            RecordedIndirectCall::SetRootConstants(_, param, data)
                if data.len() == VA_TABLE_SHADER_BINDING_DWORDS as usize =>
            {
                Some((*param, data.len()))
            }
            _ => None,
        })
        .collect();
    assert!(
        va_pushes
            .iter()
            .any(|&(p, len)| p == va_param_idx && len == VA_TABLE_SHADER_BINDING_DWORDS as usize),
        "expected single-arg mesh VA-table push at param {va_param_idx}: {ok_calls:?}"
    );
    assert!(
        va_pushes
            .iter()
            .any(|&(p, len)| p == multi_va_param_idx
                && len == VA_TABLE_SHADER_BINDING_DWORDS as usize),
        "expected multi-arg mesh VA-table push at param {multi_va_param_idx}: {ok_calls:?}"
    );
    assert_eq!(
        ok_calls
            .iter()
            .filter(|c| matches!(c, RecordedIndirectCall::DrawMeshTasksIndirect(..)))
            .count(),
        1,
        "expected single-arg indirect mesh draw to be admitted: {ok_calls:?}"
    );
    assert_eq!(
        ok_calls
            .iter()
            .filter(|c| matches!(c, RecordedIndirectCall::DrawMeshTasks(..)))
            .count(),
        2,
        "expected both multi-arg DispatchMesh draws to be admitted: {ok_calls:?}"
    );
    let ok_delta = snapshot_gpu_execution_milestones().saturating_sub(before_ok);
    assert_eq!(ok_delta.inline_va_draws_skipped, 0);
    assert_eq!(ok_delta.mesh_draws_skipped, 0);
    assert!(xbox_cl.state.last_recorded_error_op().is_none());

    // 2. Without a live GpuVaTableOwner, VA-table mesh PSO fails closed and skips both draws!
    let no_va_cl = new_xbox_command_list(
        Arc::clone(&host),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        Arc::new(std::sync::RwLock::new(std::collections::HashMap::new())),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("no va xbox cl");
    let no_va_ptr = no_va_cl.as_void_ptr();
    no_va_cl
        .state
        .recording
        .lock()
        .unwrap()
        .bound_rtvs
        .push(rtv_view);
    let before_nova = snapshot_gpu_execution_milestones();
    unsafe {
        cmd_set_graphics_root_signature(no_va_ptr, rs_com.as_void_ptr());
        cmd_set_pipeline_state(no_va_ptr, va_mesh_pso.as_void_ptr());
        cmd_execute_indirect(
            no_va_ptr,
            sig_single_mesh.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        cmd_set_pipeline_state(no_va_ptr, multi_va_mesh_pso.as_void_ptr());
        cmd_execute_indirect(
            no_va_ptr,
            sig_multi_mesh.as_void_ptr(),
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
    }
    let nova_calls = host_impl.take_calls();
    assert!(
        !nova_calls.iter().any(|c| matches!(
            c,
            RecordedIndirectCall::DrawMeshTasks(..)
                | RecordedIndirectCall::DrawMeshTasksIndirect(..)
        )),
        "missing VA table owner must fail closed without recording mesh draws: {nova_calls:?}"
    );
    let nova_delta = snapshot_gpu_execution_milestones().saturating_sub(before_nova);
    assert_eq!(nova_delta.mesh_draws_skipped, 2);
}
