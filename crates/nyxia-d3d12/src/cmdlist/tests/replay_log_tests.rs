//! Unit tests for the flat per-list [`ReplayLog`] / payload arena, `Reset` capacity retention
//! limits, three-submission host-call equivalence across every operation kind, and steady-state
//! zero-allocation draw recording.

use std::collections::{HashMap, HashSet};
use std::mem::size_of;
use std::sync::{Arc, Mutex};

use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferRange, BufferTextureCopy, ClearColor, ColorAttachment,
    CommandListKind, DepthAttachment, DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs,
    Extent3, IndexBufferView, IndexFormat, IndirectArgs, LoadOp, Offset3, Rect, RenderPassDesc,
    RootConstants, RootDescriptor, ScissorRect, StoreOp, SubmitDesc, TextureCopy, TextureResolve,
    TextureSubresource, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState,
    RenderTargetState, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
    TableRange,
};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, GpuAddress, MappedRange, MemoryClass, ResourceState,
    SubresourceRange, TextureAspect, TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuResult,
    GraphicsPipelineId, HostGpu, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};

use crate::cmdlist::lifecycle::new_command_list_with_reaper_and_timeline;
use crate::cmdlist::recording::{BoundTable, PhaseRootState, RootDirtySet};
use crate::cmdlist::replay_log::{
    REPLAY_LOG_MAX_RETAINED_BYTES, REPLAY_OPS_MAX_RETAINED_BYTES,
    REPLAY_PAYLOAD_MAX_RETAINED_BYTES, ReplayLog, ReplayOpRef,
};
use crate::cmdlist::uma::BufferAddressRegistry;
use crate::cmdlist::va_table::{GpuVaTableOwner, VA_TABLE_SHADER_BINDING_DWORDS};
use crate::cmdlist::{new_command_list, va_table_upload_visibility_barrier};
use crate::com::S_OK;
use crate::heap::{
    CpuDescriptorSlot, DescriptorRegistry, HeapCpuBacking, OwnedHeapBacking, encode_gpu_handle,
    new_descriptor_heap, try_alloc_descriptor_heap_storage,
};
use crate::host_handle::{DeferredHostHandleReaper, OwnedRootSignature};
use crate::pipeline::{
    GraphicsPipelineTemplate, GraphicsVariantCache, new_graphics_pipeline_with_root_params,
};
use crate::queue::new_command_queue;
use crate::resource::{DeferredBufferReaper, DeviceTimeline, UploadTracker};
use crate::root_sig::{RootParamMeta, new_root_signature};
use crate::rt_control::{RtControlState, RtPassKind, RtTimestampDispatchTag};
use crate::types::{
    D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_RECT, D3D12_VERTEX_BUFFER_VIEW, D3D12_VIEWPORT,
};

/// Recording host wrapping [`MockHost`] that captures every host command call with its formatted
/// arguments (omitting transient `CommandListId` handles so first submission and replayed
/// submissions can be compared byte-for-byte).
struct AllOpsRecordingHost {
    inner: MockHost,
    features: Features,
    per_list: Mutex<HashMap<CommandListId, Vec<String>>>,
    submitted_batches: Mutex<Vec<Vec<String>>>,
}

impl AllOpsRecordingHost {
    fn new() -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.global_barriers = true;
        features.descriptor_heap_roots = true;
        features.blend_factor = true;
        features.stencil_reference = true;
        features.depth_bounds = true;
        features.indirect_draws = true;
        features.indirect_dispatch_multi = true;
        features.indirect_dispatch_count = true;
        features.mesh_shaders = true;
        features.selective_depth_stencil_clears = true;
        features.transfer_clears_and_resolve = true;
        Self {
            inner,
            features,
            per_list: Mutex::new(HashMap::new()),
            submitted_batches: Mutex::new(Vec::new()),
        }
    }

    fn record(&self, list: CommandListId, entry: String) {
        self.per_list
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entry(list)
            .or_default()
            .push(entry);
    }

    fn batches(&self) -> Vec<Vec<String>> {
        self.submitted_batches
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }
}

impl HostGpu for AllOpsRecordingHost {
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
        self.per_list
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&list);
        self.inner.destroy_command_list(list);
    }
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(list)?;
        let mut map = self.per_list.lock().unwrap_or_else(|p| p.into_inner());
        map.insert(list, vec!["begin_command_list".to_string()]);
        Ok(())
    }
    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(list)?;
        self.record(list, "end_command_list".to_string());
        Ok(())
    }
    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.per_list
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&list);
        self.inner.reset_command_list(list)
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.inner.barriers(list, barriers)?;
        self.record(list, format!("barriers({barriers:?})"));
        Ok(())
    }
    fn global_barriers(&self, list: CommandListId, barriers: &[GlobalBarrier]) -> GpuResult<()> {
        self.record(list, format!("global_barriers({barriers:?})"));
        Ok(())
    }
    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.inner.copy_buffer(list, copy)?;
        self.record(list, format!("copy_buffer({copy:?})"));
        Ok(())
    }
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.inner.copy_texture(list, copy)?;
        self.record(list, format!("copy_texture({copy:?})"));
        Ok(())
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_buffer_to_texture(list, copy)?;
        self.record(list, format!("copy_buffer_to_texture({copy:?})"));
        Ok(())
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)?;
        self.record(list, format!("copy_texture_to_buffer({copy:?})"));
        Ok(())
    }
    fn fill_buffer(&self, list: CommandListId, fill: &BufferFill) -> GpuResult<()> {
        self.record(list, format!("fill_buffer({fill:?})"));
        Ok(())
    }
    fn clear_color_texture(
        &self,
        list: CommandListId,
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    ) -> GpuResult<()> {
        self.record(
            list,
            format!("clear_color_texture({texture:?},{subresource:?},{color:?})"),
        );
        Ok(())
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(list, view, color)?;
        self.record(list, format!("clear_render_target({view:?},{color:?})"));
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
        self.record(
            list,
            format!("clear_depth_stencil({view:?},{depth:?},{stencil})"),
        );
        Ok(())
    }
    fn clear_depth_stencil_planes(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: Option<f32>,
        stencil: Option<u8>,
    ) -> GpuResult<()> {
        self.record(
            list,
            format!("clear_depth_stencil_planes({view:?},{depth:?},{stencil:?})"),
        );
        Ok(())
    }
    fn resolve_texture(&self, list: CommandListId, resolve: &TextureResolve) -> GpuResult<()> {
        self.record(list, format!("resolve_texture({resolve:?})"));
        Ok(())
    }
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.inner.begin_render_pass(list, desc)?;
        self.record(
            list,
            format!(
                "begin_render_pass(colors={:?},depth={:?},area={:?})",
                desc.colors, desc.depth, desc.area
            ),
        );
        Ok(())
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_render_pass(list)?;
        self.record(list, "end_render_pass".to_string());
        Ok(())
    }
    fn set_descriptor_heaps(
        &self,
        list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        self.record(list, format!("set_descriptor_heaps({heaps:?})"));
        Ok(())
    }
    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(list, pipeline)?;
        self.record(list, format!("bind_graphics_pipeline({pipeline:?})"));
        Ok(())
    }
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(list, pipeline)?;
        self.record(list, format!("bind_compute_pipeline({pipeline:?})"));
        Ok(())
    }
    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.inner.set_root_constants(list, constants)?;
        self.record(
            list,
            format!(
                "set_root_constants({},{:?})",
                constants.parameter, constants.data
            ),
        );
        Ok(())
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.inner.set_root_descriptor(list, descriptor)?;
        self.record(list, format!("set_root_descriptor({descriptor:?})"));
        Ok(())
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(list, table)?;
        self.record(
            list,
            format!(
                "set_descriptor_table({},{:?})",
                table.parameter, table.ranges
            ),
        );
        Ok(())
    }
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)?;
        self.record(list, format!("set_viewports({viewports:?})"));
        Ok(())
    }
    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(list, scissors)?;
        self.record(list, format!("set_scissors({scissors:?})"));
        Ok(())
    }
    fn set_blend_factor(&self, list: CommandListId, factor: [f32; 4]) -> GpuResult<()> {
        self.record(list, format!("set_blend_factor({factor:?})"));
        Ok(())
    }
    fn set_stencil_reference(&self, list: CommandListId, reference: u32) -> GpuResult<()> {
        self.record(list, format!("set_stencil_reference({reference})"));
        Ok(())
    }
    fn set_depth_bounds(
        &self,
        list: CommandListId,
        min_depth: f32,
        max_depth: f32,
    ) -> GpuResult<()> {
        self.record(
            list,
            format!("set_depth_bounds({min_depth:?},{max_depth:?})"),
        );
        Ok(())
    }
    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(list, first_slot, views)?;
        self.record(list, format!("set_vertex_buffers({first_slot},{views:?})"));
        Ok(())
    }
    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.inner.set_index_buffer(list, view)?;
        self.record(list, format!("set_index_buffer({view:?})"));
        Ok(())
    }
    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.inner.draw(list, args)?;
        self.record(list, format!("draw({args:?})"));
        Ok(())
    }
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.inner.draw_indexed(list, args)?;
        self.record(list, format!("draw_indexed({args:?})"));
        Ok(())
    }
    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.inner.dispatch(list, args)?;
        self.record(list, format!("dispatch({args:?})"));
        Ok(())
    }
    fn draw_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.record(list, format!("draw_indirect({args:?})"));
        Ok(())
    }
    fn draw_indexed_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.record(list, format!("draw_indexed_indirect({args:?})"));
        Ok(())
    }
    fn dispatch_indirect(&self, list: CommandListId, address: GpuAddress) -> GpuResult<()> {
        self.record(list, format!("dispatch_indirect({address:?})"));
        Ok(())
    }
    fn dispatch_indirect_ex(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.record(list, format!("dispatch_indirect_ex({args:?})"));
        Ok(())
    }
    fn draw_mesh_tasks(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.record(list, format!("draw_mesh_tasks({args:?})"));
        Ok(())
    }
    fn draw_mesh_tasks_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.record(list, format!("draw_mesh_tasks_indirect({args:?})"));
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
        self.inner.submit(desc)?;
        let per_list = self.per_list.lock().unwrap_or_else(|p| p.into_inner());
        let mut batch = Vec::new();
        for &id in desc.command_lists {
            if let Some(entries) = per_list.get(&id) {
                batch.extend(entries.iter().cloned());
            }
        }
        drop(per_list);
        self.submitted_batches
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(batch);
        Ok(())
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

#[test]
fn stored_replay_op_has_no_drop_glue() {
    assert!(
        !ReplayLog::stored_op_needs_drop(),
        "StoredReplayOp must not own heap allocations or require per-element drop"
    );
}

#[test]
fn all_replay_op_variants_submitted_three_times_emit_identical_host_calls() {
    let host = Arc::new(AllOpsRecordingHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());
    let timeline = Arc::new(DeviceTimeline::new());
    let buf_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
    let va_owner = Arc::new(GpuVaTableOwner::new(
        Arc::clone(&host_dyn),
        Arc::clone(&buffer_addrs),
        Arc::clone(&buf_reaper),
    ));

    let buf_a = host_dyn
        .create_buffer(&BufferDesc::new(
            4096,
            BufferUsage {
                copy_source: true,
                copy_dest: true,
                vertex: true,
                index: true,
                constant: true,
                shader_read: true,
                unordered_access: true,
                indirect: true,
                ..BufferUsage::NONE
            },
        ))
        .expect("buf_a");
    let buf_b = host_dyn
        .create_buffer(&BufferDesc::new(
            4096,
            BufferUsage {
                copy_source: true,
                copy_dest: true,
                constant: true,
                shader_read: true,
                unordered_access: true,
                ..BufferUsage::NONE
            },
        ))
        .expect("buf_b");
    let buf_a_bda = host_dyn.buffer_address(buf_a).expect("buf_a bda");
    let buf_b_bda = host_dyn.buffer_address(buf_b).expect("buf_b bda");
    buffer_addrs.insert(0x2000_0000, 4096, buf_a);

    // Pre-commit one device-local VA table version so submissions 1, 2, and 3 all bind the same
    // cached snapshot without inserting an upload copy on submission 2.
    let va_dwords = {
        let init_cmd = host_dyn
            .create_command_list(CommandListKind::Compute)
            .expect("init_cmd");
        host_dyn.begin_command_list(init_cmd).expect("begin init");
        let upload = va_owner
            .sync_snapshot_with_copy(init_cmd, CommandListKind::Compute)
            .expect("sync va table");
        let dwords = upload.binding.header.to_shader_dwords();
        host_dyn.end_command_list(init_cmd).expect("end init");
        upload.commit_after_submit();
        host_dyn.destroy_command_list(init_cmd);
        dwords
    };

    let tex_a = host_dyn
        .create_texture(&TextureDesc::texture_2d(
            16,
            16,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                copy_source: true,
                copy_dest: true,
                render_target: true,
                ..TextureUsage::NONE
            },
        ))
        .expect("tex_a");
    let tex_b = host_dyn
        .create_texture(&TextureDesc::texture_2d(
            16,
            16,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                copy_source: true,
                copy_dest: true,
                render_target: true,
                ..TextureUsage::NONE
            },
        ))
        .expect("tex_b");
    let ds_tex = host_dyn
        .create_texture(&TextureDesc::texture_2d(
            16,
            16,
            Format::D32FloatS8Uint,
            TextureUsage {
                depth_stencil: true,
                ..TextureUsage::NONE
            },
        ))
        .expect("ds_tex");
    let rt_view = host_dyn
        .create_texture_view(&TextureViewDesc::level_zero(tex_a, Format::R8G8B8A8Unorm))
        .expect("rt_view");
    let ds_view = host_dyn
        .create_texture_view(&TextureViewDesc::level_zero(ds_tex, Format::D32FloatS8Uint))
        .expect("ds_view");

    let srv_heap = host_dyn
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .expect("srv_heap");
    host_dyn
        .write_descriptors(
            srv_heap,
            0,
            &[
                Descriptor::Buffer(BufferView::raw(buf_a_bda, 256)),
                Descriptor::Buffer(BufferView::raw(buf_b_bda, 256)),
            ],
        )
        .expect("write descriptors");

    let table_ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 2)];
    let rs_id = host_dyn
        .create_root_signature(&RootSignatureDesc::new(&[
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
            RootParameter::Cbv {
                shader_register: 1,
                register_space: 0,
            },
            RootParameter::Table {
                shader_register: 0,
                register_space: 0,
                ranges: &table_ranges,
            },
            RootParameter::Constants {
                shader_register: 2,
                register_space: 0,
                dword_count: VA_TABLE_SHADER_BINDING_DWORDS,
            },
        ]))
        .expect("root signature");

    let spirv = [crate::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
    let gfx_pipe = host_dyn
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            root_signature: rs_id,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&spirv), "main"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&spirv), "main"),
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: &[RenderTargetState::new(Format::R8G8B8A8Unorm)],
            depth_format: Some(Format::D32FloatS8Uint),
            depth: DepthState::default(),
            raster: RasterState::default(),
            sample_count: 1,
        })
        .expect("gfx_pipe");
    let cs_pipe = host_dyn
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&spirv), "main"),
        ))
        .expect("cs_pipe");

    let cl = new_command_list_with_reaper_and_timeline(
        Arc::clone(&host_dyn),
        Arc::new(DescriptorRegistry::new()),
        Arc::clone(&buffer_addrs),
        Arc::new(DeferredHostHandleReaper::new_detached()),
        Some(Arc::clone(&timeline)),
        Some(Arc::clone(&va_owner)),
        Arc::new(RtControlState::from_env()),
        None,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("command list");

    let rt_tag = RtTimestampDispatchTag {
        pso_hash: "0123456789abcdef".to_string(),
        kind: RtPassKind::BvhTraversal,
        dispatch_dims: Some([2, 1, 1]),
    };

    {
        let mut rec = cl.state.recording.lock().unwrap();
        let gfx_cmd = rec
            .active_segment_id_pinned(&*host_dyn)
            .expect("graphics segment");

        let emit = |rec: &mut crate::cmdlist::recording::Recording,
                    cmd: CommandListId,
                    op: ReplayOpRef<'_>| {
            op.replay(&*host_dyn, cmd)
                .unwrap_or_else(|e| panic!("host op {:?} failed: {e:?}", op.op_name()));
            rec.push_replay_op(op);
        };

        let heaps = [srv_heap];
        emit(&mut rec, gfx_cmd, ReplayOpRef::SetDescriptorHeaps(&heaps));

        let barriers = [Barrier::buffer(
            buf_a,
            ResourceState::CopyDest,
            ResourceState::CopySource,
        )];
        emit(&mut rec, gfx_cmd, ReplayOpRef::Barriers(&barriers));

        let globals = [va_table_upload_visibility_barrier()];
        emit(&mut rec, gfx_cmd, ReplayOpRef::GlobalBarriers(&globals));

        let buf_copy = BufferCopy::new(BufferRange::new(buf_a, 0, 256), buf_b, 256);
        emit(&mut rec, gfx_cmd, ReplayOpRef::CopyBuffer(&buf_copy));

        let color_sub = SubresourceRange {
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        };
        let tex_copy = TextureCopy {
            src: TextureSubresource {
                texture: tex_a,
                subresource: color_sub,
                offset: Offset3::ZERO,
            },
            dst: TextureSubresource {
                texture: tex_b,
                subresource: color_sub,
                offset: Offset3::ZERO,
            },
            extent: Extent3::texture_2d(16, 16),
        };
        emit(&mut rec, gfx_cmd, ReplayOpRef::CopyTexture(&tex_copy));

        let b2t = BufferTextureCopy {
            buffer: buf_a,
            buffer_offset: 0,
            row_pitch: 256,
            slice_pitch: 4096,
            texture: TextureSubresource {
                texture: tex_b,
                subresource: color_sub,
                offset: Offset3::ZERO,
            },
            extent: Extent3::texture_2d(16, 16),
        };
        emit(&mut rec, gfx_cmd, ReplayOpRef::CopyBufferToTexture(&b2t));

        let t2b = BufferTextureCopy {
            buffer: buf_b,
            buffer_offset: 0,
            row_pitch: 256,
            slice_pitch: 4096,
            texture: TextureSubresource {
                texture: tex_a,
                subresource: color_sub,
                offset: Offset3::ZERO,
            },
            extent: Extent3::texture_2d(16, 16),
        };
        emit(&mut rec, gfx_cmd, ReplayOpRef::CopyTextureToBuffer(&t2b));

        let fill = BufferFill::new(buf_b, 0, 128, 0xCAFE_BABE);
        emit(&mut rec, gfx_cmd, ReplayOpRef::FillBuffer(&fill));

        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::ClearColorTexture {
                texture: tex_b,
                subresource: color_sub,
                color: ClearColor::Float([0.25, 0.5, 0.75, 1.0]),
            },
        );
        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::ClearRenderTarget {
                view: rt_view,
                color: [0.1, 0.2, 0.3, 1.0],
            },
        );
        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::ClearDepthStencil {
                view: ds_view,
                depth: 1.0,
                stencil: 0x12,
            },
        );
        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::ClearDepthStencilPlanes {
                view: ds_view,
                depth: Some(0.5),
                stencil: None,
            },
        );

        let resolve = TextureResolve::new(
            TextureSubresource {
                texture: tex_a,
                subresource: color_sub,
                offset: Offset3::ZERO,
            },
            TextureSubresource {
                texture: tex_b,
                subresource: color_sub,
                offset: Offset3::ZERO,
            },
            Extent3::texture_2d(16, 16),
        );
        emit(&mut rec, gfx_cmd, ReplayOpRef::ResolveTexture(&resolve));

        let colors = [ColorAttachment::load(rt_view)];
        let depth = Some(DepthAttachment {
            view: ds_view,
            depth_load: LoadOp::Load,
            depth_store: StoreOp::Store,
            stencil_load: LoadOp::Load,
            stencil_store: StoreOp::Store,
            clear_depth: 1.0,
            clear_stencil: 0,
            read_only: false,
            stencil_read_only: None,
        });
        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::BeginRenderPass {
                colors: &colors,
                depth,
                area: Some(Rect::new(0, 0, 16, 16)),
            },
        );
        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::BindGraphicsPipeline(gfx_pipe),
        );
        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::SetRootConstants {
                parameter: 0,
                data: &[11, 22, 33, 44],
            },
        );
        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::SetRootDescriptor {
                desc: RootDescriptor {
                    parameter: 1,
                    address: buf_a_bda,
                    size: 256,
                },
                guest_va: 0,
            },
        );
        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::SetMutatingRootDescriptor {
                desc: RootDescriptor {
                    parameter: 1,
                    address: buf_b_bda,
                    size: 256,
                },
                guest_va: 0,
            },
        );
        let desc_ranges = [DescriptorRange::new(srv_heap, 0, 2)];
        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::SetDescriptorTable {
                parameter: 2,
                ranges: &desc_ranges,
            },
        );
        let vps = [Viewport {
            x: 0.0,
            y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        emit(&mut rec, gfx_cmd, ReplayOpRef::SetViewports(&vps));
        let scs = [ScissorRect {
            x: 0,
            y: 0,
            width: 16,
            height: 16,
        }];
        emit(&mut rec, gfx_cmd, ReplayOpRef::SetScissors(&scs));
        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::SetBlendFactor([0.2, 0.4, 0.6, 0.8]),
        );
        emit(&mut rec, gfx_cmd, ReplayOpRef::SetStencilReference(0x34));
        emit(&mut rec, gfx_cmd, ReplayOpRef::SetDepthBounds(0.1, 0.9));
        let vbs = [VertexBufferView {
            buffer: buf_a,
            offset: 0,
            stride: 16,
            size: 64,
        }];
        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::SetVertexBuffers {
                first_slot: 0,
                views: &vbs,
            },
        );
        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::SetIndexBuffer(IndexBufferView {
                buffer: buf_a,
                offset: 64,
                size: 12,
                format: IndexFormat::Uint16,
            }),
        );
        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::Draw(DrawArgs {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            }),
        );
        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::DrawIndexed(DrawIndexedArgs {
                index_count: 3,
                instance_count: 1,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
            }),
        );
        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::DrawIndirect(IndirectArgs::draws(buf_a_bda, 1)),
        );
        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::DrawIndexedIndirect(IndirectArgs::indexed_draws(buf_a_bda + 64, 1)),
        );
        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::DrawMeshTasks(DispatchArgs::new(1, 2, 1)),
        );
        emit(
            &mut rec,
            gfx_cmd,
            ReplayOpRef::DrawMeshTasksIndirect(IndirectArgs::mesh_draws(buf_a_bda + 128, 1)),
        );
        emit(&mut rec, gfx_cmd, ReplayOpRef::EndRenderPass);

        let cs_cmd = rec
            .ensure_segment_kind(&*host_dyn, CommandListKind::Compute)
            .expect("compute segment");
        emit(&mut rec, cs_cmd, ReplayOpRef::BindComputePipeline(cs_pipe));
        host_dyn
            .set_root_constants(cs_cmd, RootConstants::new(3, &va_dwords))
            .expect("initial va root constants");
        rec.push_replay_op(ReplayOpRef::SetVaTableRootConstants {
            parameter: 3,
            shadow_safe: false,
        });
        rec.push_rt_timestamp_op(rt_tag.clone());
        emit(
            &mut rec,
            cs_cmd,
            ReplayOpRef::Dispatch(DispatchArgs::new(2, 1, 1)),
        );
        emit(
            &mut rec,
            cs_cmd,
            ReplayOpRef::DispatchIndirect(buf_a_bda + 256),
        );
        emit(
            &mut rec,
            cs_cmd,
            ReplayOpRef::DispatchIndirectEx(IndirectArgs::dispatches(buf_a_bda + 320, 2, 12)),
        );
    }

    assert_eq!(
        unsafe { ((*cl.vtbl).close)(cl.as_void_ptr()) },
        S_OK,
        "Close must succeed"
    );

    let queue = new_command_queue(
        Arc::clone(&host_dyn),
        Arc::new(UploadTracker::default()),
        D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        },
    );
    let lists = [cl.as_void_ptr()];
    for _ in 0..3 {
        unsafe {
            ((*queue.vtbl).execute_command_lists)(queue.as_void_ptr(), 1, lists.as_ptr());
        }
    }

    let batches = host.batches();
    assert_eq!(batches.len(), 3, "command list must submit three times");
    assert_eq!(
        batches[0], batches[1],
        "submission 2 (first replay) must emit identical host calls to submission 1"
    );
    assert_eq!(
        batches[1], batches[2],
        "submission 3 (second replay) must emit identical host calls to submission 2"
    );

    // Confirm the unified Direct segment and every host-emitting operation kind ran.
    assert_eq!(
        batches[0]
            .iter()
            .filter(|s| s.as_str() == "begin_command_list")
            .count(),
        1
    );
    assert_eq!(
        batches[0]
            .iter()
            .filter(|s| s.as_str() == "end_command_list")
            .count(),
        1
    );
    for prefix in [
        "set_descriptor_heaps(",
        "barriers(",
        "global_barriers(",
        "copy_buffer(",
        "copy_texture(",
        "copy_buffer_to_texture(",
        "copy_texture_to_buffer(",
        "fill_buffer(",
        "clear_color_texture(",
        "clear_render_target(",
        "clear_depth_stencil(",
        "clear_depth_stencil_planes(",
        "resolve_texture(",
        "begin_render_pass(",
        "bind_graphics_pipeline(",
        "set_root_constants(0,",
        "set_root_constants(3,",
        "set_root_descriptor(",
        "set_descriptor_table(",
        "set_viewports(",
        "set_scissors(",
        "set_blend_factor(",
        "set_stencil_reference(",
        "set_depth_bounds(",
        "set_vertex_buffers(",
        "set_index_buffer(",
        "draw(",
        "draw_indexed(",
        "draw_indirect(",
        "draw_indexed_indirect(",
        "draw_mesh_tasks(",
        "draw_mesh_tasks_indirect(",
        "end_render_pass",
        "bind_compute_pipeline(",
        "dispatch(",
        "dispatch_indirect(",
        "dispatch_indirect_ex(",
    ] {
        assert!(
            batches[0].iter().any(|entry| entry.starts_with(prefix)),
            "missing expected host call prefix `{prefix}`"
        );
    }
    assert_eq!(
        batches[0]
            .iter()
            .filter(|entry| entry.starts_with("set_root_descriptor("))
            .count(),
        2,
        "both SetRootDescriptor and SetMutatingRootDescriptor must replay"
    );

    // Verify the 39th variant (`RtTimestamp`) stayed intact across all 3 submissions.
    let rec = cl.state.recording.lock().unwrap();
    assert_eq!(rec.replay_log.len(), 39);
    assert!(
        rec.replay_log
            .iter()
            .any(|op| matches!(op, ReplayOpRef::RtTimestamp(tag) if *tag == rt_tag)),
        "RtTimestamp marker must survive replay"
    );
}

#[test]
fn reset_keeps_capacity_within_limit_and_releases_beyond_limit() {
    let host = MockHost::new();
    let buf = host
        .create_buffer(&BufferDesc::new(256, BufferUsage::VERTEX))
        .expect("buf");
    let tex = host
        .create_texture(&TextureDesc::texture_2d(
            8,
            8,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                render_target: true,
                ..TextureUsage::NONE
            },
        ))
        .expect("tex");
    let view = host
        .create_texture_view(&TextureViewDesc::level_zero(tex, Format::R8G8B8A8Unorm))
        .expect("view");
    let heap = host
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .expect("heap");

    // 1. Moderate recording stays under every cap: Reset keeps every buffer's exact capacity.
    let mut log = ReplayLog::new();
    log.begin_segment(CommandListKind::Graphics);
    let barriers = [Barrier::buffer(
        buf,
        ResourceState::CopyDest,
        ResourceState::VertexBuffer,
    )];
    let globals = [GlobalBarrier {
        before: SyncStages::COPY,
        before_access: MemoryAccess::COPY_WRITE,
        after: SyncStages::ALL,
        after_access: MemoryAccess::SHADER_READ,
    }];
    let colors = [ColorAttachment::load(view)];
    let heaps = [heap];
    let constants = [1u32, 2, 3, 4];
    let ranges = [DescriptorRange::new(heap, 0, 2)];
    let viewports = [Viewport {
        x: 0.0,
        y: 0.0,
        width: 8.0,
        height: 8.0,
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let scissors = [ScissorRect {
        x: 0,
        y: 0,
        width: 8,
        height: 8,
    }];
    let vbs = [VertexBufferView {
        buffer: buf,
        offset: 0,
        stride: 16,
        size: 64,
    }];
    for _ in 0..8 {
        log.push(ReplayOpRef::Barriers(&barriers));
        log.push(ReplayOpRef::GlobalBarriers(&globals));
        log.push(ReplayOpRef::BeginRenderPass {
            colors: &colors,
            depth: None,
            area: None,
        });
        log.push(ReplayOpRef::SetDescriptorHeaps(&heaps));
        log.push(ReplayOpRef::SetRootConstants {
            parameter: 0,
            data: &constants,
        });
        log.push(ReplayOpRef::SetDescriptorTable {
            parameter: 1,
            ranges: &ranges,
        });
        log.push(ReplayOpRef::SetViewports(&viewports));
        log.push(ReplayOpRef::SetScissors(&scissors));
        log.push(ReplayOpRef::SetVertexBuffers {
            first_slot: 0,
            views: &vbs,
        });
        log.push_rt_timestamp(RtTimestampDispatchTag {
            pso_hash: "fedcba9876543210".to_string(),
            kind: RtPassKind::VaBuilder,
            dispatch_dims: None,
        });
        log.push(ReplayOpRef::EndRenderPass);
    }

    let before = log.capacity_breakdown();
    assert!(before.total_bytes > 0);
    assert!(before.total_bytes <= REPLAY_LOG_MAX_RETAINED_BYTES);
    log.reset();
    assert!(log.is_empty());
    assert_eq!(
        log.capacity_breakdown(),
        before,
        "Reset must retain capacities when all buffers are within the ceiling"
    );

    // 2. Oversized single payload buffer (> REPLAY_PAYLOAD_MAX_RETAINED_BYTES) is released while
    //    smaller sibling buffers keep their capacity.
    log.begin_segment(CommandListKind::Graphics);
    let huge_constants = vec![7u32; (REPLAY_PAYLOAD_MAX_RETAINED_BYTES / size_of::<u32>()) + 1024];
    log.push(ReplayOpRef::SetRootConstants {
        parameter: 0,
        data: &huge_constants,
    });
    log.push(ReplayOpRef::SetViewports(&viewports));
    let before_huge_payload = log.capacity_breakdown();
    assert!(
        before_huge_payload.root_constants * size_of::<u32>() > REPLAY_PAYLOAD_MAX_RETAINED_BYTES
    );
    log.reset();
    let after_huge_payload = log.capacity_breakdown();
    assert_eq!(
        after_huge_payload.root_constants, 0,
        "oversized payload buffer must be released on Reset"
    );
    assert_eq!(
        after_huge_payload.viewports, before_huge_payload.viewports,
        "sibling payload buffers within cap must keep their capacity"
    );
    assert!(after_huge_payload.total_bytes <= REPLAY_LOG_MAX_RETAINED_BYTES);

    // 3. Oversized `ops` buffer (> REPLAY_OPS_MAX_RETAINED_BYTES) is released on Reset.
    log.begin_segment(CommandListKind::Graphics);
    while log.retained_capacity_bytes() <= REPLAY_OPS_MAX_RETAINED_BYTES * 2 {
        log.push(ReplayOpRef::EndRenderPass);
    }
    assert!(log.capacity_breakdown().ops > 0);
    log.reset();
    let after_huge_ops = log.capacity_breakdown();
    assert_eq!(
        after_huge_ops.ops, 0,
        "oversized ops buffer must be released on Reset"
    );
    assert!(after_huge_ops.total_bytes <= REPLAY_LOG_MAX_RETAINED_BYTES);

    // 4. Aggregate cap: each individual buffer stays under its own ceiling, yet their sum exceeds
    //    `REPLAY_LOG_MAX_RETAINED_BYTES`. Reset drops the largest buffers until within total cap.
    let mut agg = ReplayLog::new();
    agg.begin_segment(CommandListKind::Graphics);
    let fill_to_bytes = |target_bytes: usize, elem_size: usize| -> usize {
        (target_bytes / elem_size.max(1)).max(1)
    };
    let target_per_payload = REPLAY_PAYLOAD_MAX_RETAINED_BYTES - 2 * 1024;
    let b_slice = vec![barriers[0]; fill_to_bytes(target_per_payload, size_of::<Barrier>())];
    let g_slice = vec![globals[0]; fill_to_bytes(target_per_payload, size_of::<GlobalBarrier>())];
    let c_slice = vec![colors[0]; fill_to_bytes(target_per_payload, size_of::<ColorAttachment>())];
    let h_slice = vec![heaps[0]; fill_to_bytes(target_per_payload, size_of::<DescriptorHeapId>())];
    let k_slice = vec![1u32; fill_to_bytes(target_per_payload, size_of::<u32>())];
    let r_slice = vec![ranges[0]; fill_to_bytes(target_per_payload, size_of::<DescriptorRange>())];
    let v_slice = vec![viewports[0]; fill_to_bytes(target_per_payload, size_of::<Viewport>())];
    let s_slice = vec![scissors[0]; fill_to_bytes(target_per_payload, size_of::<ScissorRect>())];
    let vb_slice = vec![vbs[0]; fill_to_bytes(target_per_payload, size_of::<VertexBufferView>())];
    agg.push(ReplayOpRef::Barriers(&b_slice));
    agg.push(ReplayOpRef::GlobalBarriers(&g_slice));
    agg.push(ReplayOpRef::BeginRenderPass {
        colors: &c_slice,
        depth: None,
        area: None,
    });
    agg.push(ReplayOpRef::SetDescriptorHeaps(&h_slice));
    agg.push(ReplayOpRef::SetRootConstants {
        parameter: 0,
        data: &k_slice,
    });
    agg.push(ReplayOpRef::SetDescriptorTable {
        parameter: 1,
        ranges: &r_slice,
    });
    agg.push(ReplayOpRef::SetViewports(&v_slice));
    agg.push(ReplayOpRef::SetScissors(&s_slice));
    agg.push(ReplayOpRef::SetVertexBuffers {
        first_slot: 0,
        views: &vb_slice,
    });
    // Also grow `ops`, under its own ceiling, until the sum is over the total one.
    while agg.retained_capacity_bytes() <= REPLAY_LOG_MAX_RETAINED_BYTES {
        agg.push(ReplayOpRef::EndRenderPass);
    }
    let before_agg = agg.capacity_breakdown();
    assert!(
        before_agg.barriers * size_of::<Barrier>() <= REPLAY_PAYLOAD_MAX_RETAINED_BYTES
            && before_agg.root_constants * size_of::<u32>() <= REPLAY_PAYLOAD_MAX_RETAINED_BYTES
            && before_agg.total_bytes > REPLAY_LOG_MAX_RETAINED_BYTES,
        "aggregate test fixture must stay under per-buffer caps while exceeding total retained ceiling"
    );
    agg.reset();
    let after_agg = agg.capacity_breakdown();
    assert!(
        after_agg.total_bytes <= REPLAY_LOG_MAX_RETAINED_BYTES,
        "Reset must enforce total retained byte ceiling"
    );
    assert!(
        after_agg.total_bytes > 0,
        "Reset should keep smaller buffers after releasing the largest ones"
    );
}

#[test]
fn steady_state_recorded_draws_perform_zero_replay_log_allocations() {
    let host = Arc::new(AllOpsRecordingHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::new());
    let buffer_addrs = Arc::new(BufferAddressRegistry::default());

    let table_ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 2)];
    let rs_id = host_dyn
        .create_root_signature(&RootSignatureDesc::new(&[
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
            RootParameter::Cbv {
                shader_register: 1,
                register_space: 0,
            },
            RootParameter::Table {
                shader_register: 0,
                register_space: 0,
                ranges: &table_ranges,
            },
        ]))
        .expect("rs");
    let root_params = vec![
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        },
        RootParamMeta::Cbv {
            shader_register: 1,
            register_space: 0,
        },
        RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: table_ranges.to_vec(),
        },
    ];
    let rs = new_root_signature(
        Arc::clone(&host_dyn),
        rs_id,
        root_params.clone(),
        Vec::new(),
    );

    let tmpl = GraphicsPipelineTemplate::new(
        rs_id,
        Arc::new(vec![crate::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0]),
        Arc::new(vec![crate::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0]),
        Vec::new(),
        Vec::new(),
        vec![RenderTargetState::new(Format::R8G8B8A8Unorm)],
        None,
        DepthState::default(),
        RasterState::default(),
        1,
        PrimitiveTopology::TriangleList,
        None,
        None,
        GraphicsVariantCache::new(),
        Some(Arc::new(OwnedRootSignature::new_detached(
            Arc::clone(&host_dyn),
            rs_id,
        ))),
    );
    let pso = new_graphics_pipeline_with_root_params(Arc::clone(&host_dyn), tmpl, root_params);

    let rt_tex = host_dyn
        .create_texture(&TextureDesc::texture_2d(
            16,
            16,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                render_target: true,
                ..TextureUsage::NONE
            },
        ))
        .expect("rt tex");
    let rt_view = host_dyn
        .create_texture_view(&TextureViewDesc::level_zero(rt_tex, Format::R8G8B8A8Unorm))
        .expect("rt view");
    let (rtv_storage, _) = try_alloc_descriptor_heap_storage(1).expect("rtv storage");
    let rtv_heap = new_descriptor_heap(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 1,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            node_mask: 0,
        },
        None,
        HeapCpuBacking::Owned(OwnedHeapBacking::Heap(rtv_storage)),
        vec![CpuDescriptorSlot::Rtv {
            view: rt_view,
            texture: rt_tex,
            format: Format::R8G8B8A8Unorm,
            width: 16,
            height: 16,
            mip: 0,
        }],
    )
    .expect("rtv heap");
    let rtv = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: rtv_heap.state.entry.cpu_base(),
    };

    let host_srv_heap = host_dyn
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            8,
        ))
        .expect("host srv heap");
    let (srv_storage, _) = try_alloc_descriptor_heap_storage(8).expect("srv storage");
    let srv_heap = new_descriptor_heap(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 8,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        Some(host_srv_heap),
        HeapCpuBacking::Owned(OwnedHeapBacking::Heap(srv_storage)),
        vec![CpuDescriptorSlot::Empty; 8],
    )
    .expect("srv heap");
    let table_a = encode_gpu_handle(srv_heap.state.heap_id, 0);
    let table_b = encode_gpu_handle(srv_heap.state.heap_id, 2);

    let cbv_buf = host_dyn
        .create_buffer(&BufferDesc::new(512, BufferUsage::CONSTANT).in_memory(MemoryClass::Upload))
        .expect("cbv buf");
    let vb_buf = host_dyn
        .create_buffer(&BufferDesc::new(1024, BufferUsage::VERTEX).in_memory(MemoryClass::Upload))
        .expect("vb buf");
    let cbv_va = 0x1000_0000u64;
    let vb_va = 0x1001_0000u64;
    buffer_addrs.insert(cbv_va, 512, cbv_buf);
    buffer_addrs.insert(vb_va, 1024, vb_buf);

    let cl = new_command_list(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        Arc::clone(&buffer_addrs),
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        std::ptr::null_mut(),
    )
    .expect("cmdlist");

    const DRAWS: u32 = 64;
    let record_pass = |cl_ptr: *mut std::ffi::c_void,
                       vtbl: &crate::cmdlist::ID3D12GraphicsCommandListVtbl| {
        let heap_ptrs = [srv_heap.as_void_ptr()];
        unsafe {
            (vtbl.set_descriptor_heaps)(cl_ptr, 1, heap_ptrs.as_ptr());
            (vtbl.set_graphics_root_signature)(cl_ptr, rs.as_void_ptr());
            (vtbl.set_pipeline_state)(cl_ptr, pso.as_void_ptr());
            (vtbl.om_set_render_targets)(cl_ptr, 1, &rtv, 0, std::ptr::null());
            (vtbl.ia_set_primitive_topology)(cl_ptr, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        }
        for i in 0..DRAWS {
            let consts = [i, i + 1, i + 2, i + 3];
            let vp = D3D12_VIEWPORT {
                top_left_x: 0.0,
                top_left_y: 0.0,
                width: (8 + (i % 8)) as f32,
                height: 16.0,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let sc = D3D12_RECT {
                left: 0,
                top: 0,
                right: (8 + (i % 8)) as i32,
                bottom: 16,
            };
            let vb = D3D12_VERTEX_BUFFER_VIEW {
                buffer_location: vb_va + u64::from(i % 2) * 64,
                size_in_bytes: 64,
                stride_in_bytes: 16,
            };
            let cbv = cbv_va + u64::from(i % 2) * 256;
            let tbl = if i.is_multiple_of(2) {
                table_a
            } else {
                table_b
            };
            unsafe {
                (vtbl.rs_set_viewports)(cl_ptr, 1, &vp);
                (vtbl.rs_set_scissor_rects)(cl_ptr, 1, &sc);
                (vtbl.ia_set_vertex_buffers)(cl_ptr, 0, 1, &vb);
                (vtbl.set_graphics_root_32bit_constants)(cl_ptr, 0, 4, consts.as_ptr().cast(), 0);
                (vtbl.set_graphics_root_constant_buffer_view)(cl_ptr, 1, cbv);
                (vtbl.set_graphics_root_descriptor_table)(cl_ptr, 2, tbl);
                (vtbl.draw_instanced)(cl_ptr, 3, 1, 0, 0);
            }
        }
        assert_eq!(unsafe { (vtbl.close)(cl_ptr) }, S_OK);
    };

    let vtbl = unsafe { &*cl.vtbl };
    // Cold pass: amortized geometric growth across 64 full draws is far below per-op allocations
    // (before flat storage, each draw allocated 5 separate Vecs = 320+ allocations for 64 draws).
    record_pass(cl.as_void_ptr(), vtbl);
    let (cold_ops, cold_growths, cold_caps) = {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.last_error, None);
        (
            rec.replay_log.len(),
            rec.replay_log.growth_allocations(),
            rec.replay_log.capacity_breakdown(),
        )
    };
    assert!(cold_ops >= (DRAWS as usize) * 7);
    assert!(
        cold_growths < (DRAWS as usize),
        "cold pass growth allocations ({cold_growths}) must be amortized far below per-op allocations"
    );

    // Reset keeps retained capacity; steady-state pass performs ZERO replay-log allocations.
    assert_eq!(
        unsafe { (vtbl.reset)(cl.as_void_ptr(), std::ptr::null_mut(), std::ptr::null_mut()) },
        S_OK
    );
    {
        let mut rec = cl.state.recording.lock().unwrap();
        assert_eq!(
            rec.replay_log.capacity_breakdown(),
            cold_caps,
            "ID3D12GraphicsCommandList::Reset must preserve capacities within limits"
        );
        rec.replay_log.reset_growth_allocations();
    }
    record_pass(cl.as_void_ptr(), vtbl);
    {
        let rec = cl.state.recording.lock().unwrap();
        assert_eq!(rec.last_error, None);
        assert_eq!(rec.replay_log.len(), cold_ops);
        assert_eq!(
            rec.replay_log.growth_allocations(),
            0,
            "steady-state draw recording after Reset must perform zero replay-log allocations"
        );
    }
}

#[test]
fn snapshot_moves_segments_and_arena_together_independent_of_later_reset() {
    let mut log = ReplayLog::new();
    log.begin_segment(CommandListKind::Graphics);
    log.push(ReplayOpRef::SetRootConstants {
        parameter: 0,
        data: &[1, 2, 3],
    });
    log.push(ReplayOpRef::SetViewports(&[Viewport {
        x: 1.0,
        y: 2.0,
        width: 100.0,
        height: 200.0,
        min_depth: 0.0,
        max_depth: 1.0,
    }]));

    log.begin_segment(CommandListKind::Compute);
    log.push(ReplayOpRef::SetRootConstants {
        parameter: 1,
        data: &[40, 50],
    });
    log.push(ReplayOpRef::Dispatch(DispatchArgs::new(4, 2, 1)));

    log.begin_segment(CommandListKind::Graphics);
    log.push(ReplayOpRef::SetScissors(&[ScissorRect {
        x: 5,
        y: 6,
        width: 32,
        height: 64,
    }]));

    let replay_snap = log.snapshot_for_replay(CommandListKind::Graphics);
    let flat_snap = log.snapshot_flat();

    // Mutate and overwrite the original log completely after snapshotting.
    log.reset_and_begin(CommandListKind::Compute);
    log.push(ReplayOpRef::SetRootConstants {
        parameter: 9,
        data: &[999, 888, 777, 666],
    });

    assert_eq!(replay_snap.segment_count(), 3);
    assert_eq!(replay_snap.total_ops(), 5);
    let segs: Vec<(CommandListKind, Vec<String>)> = replay_snap
        .segments()
        .map(|(kind, ops)| (kind, ops.iter().map(|op| format!("{op:?}")).collect()))
        .collect();
    assert_eq!(segs[0].0, CommandListKind::Graphics);
    assert_eq!(segs[0].1.len(), 2);
    assert!(segs[0].1[0].contains("[1, 2, 3]"));
    assert_eq!(segs[1].0, CommandListKind::Compute);
    assert_eq!(segs[1].1.len(), 2);
    assert!(segs[1].1[0].contains("[40, 50]"));
    assert_eq!(segs[2].0, CommandListKind::Graphics);
    assert_eq!(segs[2].1.len(), 1);
    assert!(segs[2].1[0].contains("width: 32"));

    assert_eq!(flat_snap.total_ops(), 5);
    let flat_constants: Vec<(u32, Vec<u32>)> = flat_snap
        .iter()
        .filter_map(|op| match op {
            ReplayOpRef::SetRootConstants { parameter, data } => Some((parameter, data.to_vec())),
            _ => None,
        })
        .collect();
    assert_eq!(flat_constants, vec![(0, vec![1, 2, 3]), (1, vec![40, 50])]);
}

#[test]
fn flush_without_replay_log_tracks_bound_descriptors_without_recording_ops() {
    let host = Arc::new(AllOpsRecordingHost::new());
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    let descriptors = Arc::new(DescriptorRegistry::new());

    let table_ranges = [TableRange::new(DescriptorKind::ShaderResourceView, 2)];
    let rs_id = host_dyn
        .create_root_signature(&RootSignatureDesc::new(&[
            RootParameter::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
            RootParameter::Cbv {
                shader_register: 1,
                register_space: 0,
            },
            RootParameter::Table {
                shader_register: 0,
                register_space: 0,
                ranges: &table_ranges,
            },
        ]))
        .expect("rs");
    let spirv = [crate::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
    let cs_pipe = host_dyn
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&spirv), "main"),
        ))
        .expect("cs_pipe");
    let buf = host_dyn
        .create_buffer(&BufferDesc::new(256, BufferUsage::CONSTANT))
        .expect("buf");
    let bda = host_dyn.buffer_address(buf).expect("bda");
    let host_heap = host_dyn
        .create_descriptor_heap(&DescriptorHeapDesc::new(
            DescriptorKind::ShaderResourceView,
            4,
        ))
        .expect("heap");
    let (storage, _) = try_alloc_descriptor_heap_storage(4).expect("storage");
    let srv_heap = new_descriptor_heap(
        Arc::clone(&host_dyn),
        Arc::clone(&descriptors),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 4,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        },
        Some(host_heap),
        HeapCpuBacking::Owned(OwnedHeapBacking::Heap(storage)),
        vec![CpuDescriptorSlot::Empty; 4],
    )
    .expect("srv heap");

    let cmd = host_dyn
        .create_command_list(CommandListKind::Compute)
        .expect("cmd");
    host_dyn.begin_command_list(cmd).expect("begin");
    host_dyn.bind_compute_pipeline(cmd, cs_pipe).expect("bind");

    let mut root = PhaseRootState::default();
    root.constants.insert(0, vec![10, 20]);
    root.descriptors.insert(1, (bda, 256, Some(buf), None));
    root.tables.insert(
        2,
        BoundTable {
            heap: Arc::clone(&srv_heap.state.entry),
            ranges: vec![DescriptorRange::new(host_heap, 0, 2)],
        },
    );

    let mut bound_tables = Vec::new();
    let mut tracked_descriptor_params = HashSet::new();
    root.flush_dirty_with_bound_tables(
        &*host_dyn,
        cmd,
        CommandListKind::Compute,
        "compute",
        None,
        Some(&mut bound_tables),
        None,
        None,
        0,
        false,
        RootDirtySet::all(),
        Some(&mut tracked_descriptor_params),
    )
    .expect("flush without replay log must succeed");
    // The list notes a table when it is set. The flush adds only ranges that the pipeline changed.
    assert!(bound_tables.is_empty());
    assert!(
        tracked_descriptor_params.contains(&1),
        "descriptor parameter must be tracked even when replay_ops is None"
    );

    host_dyn.end_command_list(cmd).expect("end");
    let recorded = host
        .per_list
        .lock()
        .unwrap()
        .get(&cmd)
        .cloned()
        .unwrap_or_default();
    assert!(
        recorded
            .iter()
            .any(|s| s.starts_with("set_root_constants(0,"))
    );
    assert!(
        recorded
            .iter()
            .any(|s| s.starts_with("set_root_descriptor("))
    );
    assert!(
        recorded
            .iter()
            .any(|s| s.starts_with("set_descriptor_table(2,"))
    );
    host_dyn.destroy_command_list(cmd);
}
