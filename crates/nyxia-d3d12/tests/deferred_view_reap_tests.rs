//! Clean-room synthetic regression tests for deferred `TextureViewId` destruction (#698).
//!
//! Verifies that overwriting CPU RTV/DSV descriptor slots (`CreateRenderTargetView`,
//! `CreateDepthStencilView`, `CopyDescriptors*`) or releasing an RTV/DSV descriptor heap while
//! open, closed-unsubmitted, or in-flight command lists reference the prior host view does NOT
//! call `HostGpu::destroy_texture_view` prematurely and never poisons `SetPipelineState` /
//! `Close()` / `ExecuteCommandLists` with `GpuError::InvalidHandle`, while still destroying
//! every retired view exactly once after `HostGpu::wait_idle()` on device teardown (fail-closed
//! if `wait_idle()` fails) and preserving immediate destruction for never-exposed error-path
//! views.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use gantry_host_api::HostGpu;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::error::{GpuError, GpuResult};
use gantry_host_api::handle::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
    HeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MappedRange, MemoryHeapDesc, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

use nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList;
use nyxia_d3d12::com::{
    IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12COMMAND_QUEUE, IID_ID3D12DESCRIPTOR_HEAP,
    IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12PIPELINE_STATE, IID_ID3D12RESOURCE,
    IID_ID3D12ROOT_SIGNATURE, IUnknownVtbl, S_OK,
};
use nyxia_d3d12::device::{ID3D12Device, create_device};
use nyxia_d3d12::heap::{
    CpuDescriptorSlot, DESCRIPTOR_HANDLE_INCREMENT, DeferredTextureViewReaper, ID3D12DescriptorHeap,
};
use nyxia_d3d12::queue::ID3D12CommandQueue;
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::types::{
    D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D12_BLEND_DESC, D3D12_CLEAR_FLAG_DEPTH,
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_DEPTH_STENCIL_DESC, D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_NONE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DSV_DIMENSION_TEXTURE2D,
    D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_INPUT_LAYOUT_DESC, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
    D3D12_RASTERIZER_DESC, D3D12_RECT, D3D12_RENDER_TARGET_VIEW_DESC, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_DEPTH_WRITE,
    D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_SHADER_BYTECODE, D3D12_SHADER_RESOURCE_VIEW_DESC,
    D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_UNORDERED_ACCESS_VIEW_DESC, D3D12_VIEWPORT, DXGI_FORMAT,
    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};

const TRI_VS_DXIL: &[u8] = include_bytes!("fixtures/tri_vs_6_0.dxil");
const TRI_PS_DXIL: &[u8] = include_bytes!("fixtures/tri_ps_6_0.dxil");

unsafe fn com_release(ptr: *mut c_void) -> u32 {
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) }
}

fn bytecode(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        shader_bytecode: bytes.as_ptr() as *const c_void,
        byte_length: bytes.len(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum LifecycleEvent {
    WaitIdle,
    DestroyView(TextureViewId),
}

/// Test host wrapping `MockHost` that mirrors pinned Gantry `VkHost::verify_used` validation:
/// any open or closed command list whose recorded clears or render passes referenced a
/// `TextureViewId` fails subsequent recording commands (including `bind_graphics_pipeline`,
/// `draw`, `end_command_list`) and `submit` with `GpuError::InvalidHandle` if that view is
/// destroyed prematurely.
struct GantryViewValidationHost {
    inner: MockHost,
    live_views: Mutex<HashSet<TextureViewId>>,
    view_parents: Mutex<HashMap<TextureViewId, TextureId>>,
    created_views: Mutex<Vec<TextureViewId>>,
    destroyed_views: Mutex<Vec<TextureViewId>>,
    used_views_by_list: Mutex<HashMap<CommandListId, Vec<TextureViewId>>>,
    draws_recorded: Mutex<Vec<(CommandListId, DrawArgs)>>,
    submitted_lists: Mutex<Vec<CommandListId>>,
    lifecycle_events: Mutex<Vec<LifecycleEvent>>,
    wait_idle_calls: Mutex<usize>,
    fail_wait_idle: Mutex<bool>,
    create_view_attempts: Mutex<usize>,
    fail_create_view_at: Mutex<Option<usize>>,
    fail_write_descriptors: Mutex<Option<GpuError>>,
}

impl GantryViewValidationHost {
    fn new() -> Self {
        Self {
            inner: MockHost::new(),
            live_views: Mutex::new(HashSet::new()),
            view_parents: Mutex::new(HashMap::new()),
            created_views: Mutex::new(Vec::new()),
            destroyed_views: Mutex::new(Vec::new()),
            used_views_by_list: Mutex::new(HashMap::new()),
            draws_recorded: Mutex::new(Vec::new()),
            submitted_lists: Mutex::new(Vec::new()),
            lifecycle_events: Mutex::new(Vec::new()),
            wait_idle_calls: Mutex::new(0),
            fail_wait_idle: Mutex::new(false),
            create_view_attempts: Mutex::new(0),
            fail_create_view_at: Mutex::new(None),
            fail_write_descriptors: Mutex::new(None),
        }
    }

    fn verify_list_views_live(&self, list: CommandListId) -> GpuResult<()> {
        let used = self
            .used_views_by_list
            .lock()
            .unwrap()
            .get(&list)
            .cloned()
            .unwrap_or_default();
        if used.is_empty() {
            return Ok(());
        }
        let live = self.live_views.lock().unwrap();
        if used.iter().any(|v| !live.contains(v)) {
            return Err(GpuError::InvalidHandle);
        }
        Ok(())
    }

    fn record_list_view(&self, list: CommandListId, view: TextureViewId) -> GpuResult<()> {
        if !self.live_views.lock().unwrap().contains(&view) {
            return Err(GpuError::InvalidHandle);
        }
        self.used_views_by_list
            .lock()
            .unwrap()
            .entry(list)
            .or_default()
            .push(view);
        Ok(())
    }

    fn created_views(&self) -> Vec<TextureViewId> {
        self.created_views.lock().unwrap().clone()
    }

    fn destroyed_views(&self) -> Vec<TextureViewId> {
        self.destroyed_views.lock().unwrap().clone()
    }

    fn live_views(&self) -> HashSet<TextureViewId> {
        self.live_views.lock().unwrap().clone()
    }

    fn draws_recorded(&self) -> Vec<(CommandListId, DrawArgs)> {
        self.draws_recorded.lock().unwrap().clone()
    }

    fn submitted_lists(&self) -> Vec<CommandListId> {
        self.submitted_lists.lock().unwrap().clone()
    }

    fn lifecycle_events(&self) -> Vec<LifecycleEvent> {
        self.lifecycle_events.lock().unwrap().clone()
    }

    fn wait_idle_calls(&self) -> usize {
        *self.wait_idle_calls.lock().unwrap()
    }

    fn set_fail_wait_idle(&self, fail: bool) {
        *self.fail_wait_idle.lock().unwrap() = fail;
    }

    fn set_fail_create_view_at(&self, attempt: Option<usize>) {
        *self.fail_create_view_at.lock().unwrap() = attempt;
    }

    fn create_view_attempts(&self) -> usize {
        *self.create_view_attempts.lock().unwrap()
    }

    fn set_fail_write_descriptors(&self, err: Option<GpuError>) {
        *self.fail_write_descriptors.lock().unwrap() = err;
    }
}

impl HostGpu for GantryViewValidationHost {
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
        // Mirror Gantry `VkHost::destroy_texture`: synchronously invalidate all child views.
        let mut parents = self.view_parents.lock().unwrap();
        let mut live = self.live_views.lock().unwrap();
        parents.retain(|view, parent| {
            if *parent == texture {
                live.remove(view);
                false
            } else {
                true
            }
        });
        drop(live);
        drop(parents);
        self.inner.destroy_texture(texture);
    }
    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.inner.texture_desc(texture)
    }
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        let idx = {
            let mut attempts = self.create_view_attempts.lock().unwrap();
            let cur = *attempts;
            *attempts += 1;
            cur
        };
        if *self.fail_create_view_at.lock().unwrap() == Some(idx) {
            return Err(GpuError::OutOfMemory);
        }
        let id = self.inner.create_texture_view(desc)?;
        self.live_views.lock().unwrap().insert(id);
        self.view_parents.lock().unwrap().insert(id, desc.texture);
        self.created_views.lock().unwrap().push(id);
        Ok(id)
    }
    fn destroy_texture_view(&self, view: TextureViewId) {
        self.live_views.lock().unwrap().remove(&view);
        self.view_parents.lock().unwrap().remove(&view);
        self.destroyed_views.lock().unwrap().push(view);
        self.lifecycle_events
            .lock()
            .unwrap()
            .push(LifecycleEvent::DestroyView(view));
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
        if let Some(err) = *self.fail_write_descriptors.lock().unwrap() {
            return Err(err);
        }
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
    fn destroy_root_signature(&self, root: RootSignatureId) {
        self.inner.destroy_root_signature(root);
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
        self.used_views_by_list.lock().unwrap().remove(&list);
        self.inner.destroy_command_list(list);
    }
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.used_views_by_list.lock().unwrap().remove(&list);
        self.inner.begin_command_list(list)
    }
    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.inner.end_command_list(list)
    }
    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.used_views_by_list.lock().unwrap().remove(&list);
        self.inner.reset_command_list(list)
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.inner.barriers(list, barriers)
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.record_list_view(list, view)?;
        self.inner.clear_render_target(list, view, color)
    }
    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.record_list_view(list, view)?;
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }
    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.inner.copy_buffer(list, copy)
    }
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.inner.copy_texture_to_buffer(list, copy)
    }
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        for att in desc.colors {
            self.record_list_view(list, att.view)?;
        }
        if let Some(depth) = desc.depth {
            self.record_list_view(list, depth.view)?;
        }
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.inner.end_render_pass(list)
    }
    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.inner.bind_graphics_pipeline(list, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.inner.bind_compute_pipeline(list, pipeline)
    }
    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.inner.set_root_constants(list, constants)
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.inner.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.inner.set_descriptor_table(list, table)
    }
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.inner.set_scissors(list, scissors)
    }
    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.inner.set_vertex_buffers(list, first_slot, views)
    }
    fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.inner.set_index_buffer(list, view)
    }
    fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.inner.draw(list, args)?;
        self.draws_recorded.lock().unwrap().push((list, args));
        Ok(())
    }
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.verify_list_views_live(list)?;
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
        for &list in desc.command_lists {
            self.verify_list_views_live(list)?;
        }
        self.inner.submit(desc)?;
        self.submitted_lists
            .lock()
            .unwrap()
            .extend_from_slice(desc.command_lists);
        Ok(())
    }
    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.inner.wait_fence(fence, value, timeout_ns)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        *self.wait_idle_calls.lock().unwrap() += 1;
        self.lifecycle_events
            .lock()
            .unwrap()
            .push(LifecycleEvent::WaitIdle);
        if *self.fail_wait_idle.lock().unwrap() {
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

fn tex2d_desc(format: DXGI_FORMAT, width: u64, height: u32, flags: u32) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags,
    }
}

fn create_committed_texture(
    dev_ptr: *mut c_void,
    format: DXGI_FORMAT,
    flags: u32,
    initial_state: u32,
) -> *mut c_void {
    let dvt = unsafe { &*(*(dev_ptr as *const ID3D12Device)).vtbl };
    let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
    let desc = tex2d_desc(format, 64, 64, flags);
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        (dvt.create_committed_resource)(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            initial_state,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK, "CreateCommittedResource failed");
    assert!(!out.is_null());
    out
}

fn create_heap(dev_ptr: *mut c_void, ty: u32, count: u32) -> *mut c_void {
    let dvt = unsafe { &*(*(dev_ptr as *const ID3D12Device)).vtbl };
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty,
        num_descriptors: count,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        node_mask: 0,
    };
    let mut heap: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        (dvt.create_descriptor_heap)(dev_ptr, &desc, &IID_ID3D12DESCRIPTOR_HEAP, &mut heap)
    };
    assert_eq!(hr, S_OK, "CreateDescriptorHeap failed");
    heap
}

fn heap_cpu_handle(heap_ptr: *mut c_void, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    let heap = unsafe { &*(heap_ptr as *const ID3D12DescriptorHeap) };
    let base = unsafe { ((*heap.vtbl).get_cpu_handle)(heap_ptr) };
    D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: base.ptr + (slot as usize) * DESCRIPTOR_HANDLE_INCREMENT,
    }
}

fn create_queue(dev_ptr: *mut c_void) -> *mut c_void {
    let dvt = unsafe { &*(*(dev_ptr as *const ID3D12Device)).vtbl };
    let desc = D3D12_COMMAND_QUEUE_DESC {
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    let mut queue: *mut c_void = std::ptr::null_mut();
    let hr =
        unsafe { (dvt.create_command_queue)(dev_ptr, &desc, &IID_ID3D12COMMAND_QUEUE, &mut queue) };
    assert_eq!(hr, S_OK, "CreateCommandQueue failed");
    queue
}

fn create_allocator_and_list(dev_ptr: *mut c_void) -> (*mut c_void, *mut c_void) {
    let dvt = unsafe { &*(*(dev_ptr as *const ID3D12Device)).vtbl };
    let mut alloc: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_allocator)(
                dev_ptr,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc,
            )
        },
        S_OK
    );
    let mut cl: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_command_list)(
                dev_ptr,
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
    (alloc, cl)
}

fn create_graphics_pso(
    dev_ptr: *mut c_void,
    dsv_format: DXGI_FORMAT,
) -> (*mut c_void, *mut c_void) {
    let dvt = unsafe { &*(*(dev_ptr as *const ID3D12Device)).vtbl };
    let blob = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        }],
        static_samplers: Vec::new(),
    }
    .encode();
    let mut rs: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_root_signature)(
                dev_ptr,
                0,
                blob.as_ptr() as *const c_void,
                blob.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs,
            )
        },
        S_OK
    );
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        ds: Default::default(),
        hs: Default::default(),
        gs: Default::default(),
        stream_output: Default::default(),
        ib_strip_cut_value: 0,
        cached_pso: Default::default(),
        root_signature: rs,
        vs: bytecode(TRI_VS_DXIL),
        ps: bytecode(TRI_PS_DXIL),
        blend_state: D3D12_BLEND_DESC::default(),
        sample_mask: u32::MAX,
        rasterizer_state: D3D12_RASTERIZER_DESC::default(),
        depth_stencil_state: D3D12_DEPTH_STENCIL_DESC::default(),
        input_layout: D3D12_INPUT_LAYOUT_DESC {
            input_element_descs: std::ptr::null(),
            num_elements: 0,
        },
        primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        num_render_targets: 1,
        rtv_formats: [0; 8],
        dsv_format,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        node_mask: 0,
        flags: 0,
    };
    desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let mut pso: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_graphics_pipeline_state)(
                dev_ptr,
                &desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso,
            )
        },
        S_OK
    );
    (rs, pso)
}

fn cmdlist_obj(ptr: *mut c_void) -> &'static ID3D12GraphicsCommandList {
    unsafe { &*(ptr as *const ID3D12GraphicsCommandList) }
}

fn queue_obj(ptr: *mut c_void) -> &'static ID3D12CommandQueue {
    unsafe { &*(ptr as *const ID3D12CommandQueue) }
}

#[test]
fn overwrite_rtv_dsv_copy_and_heap_drop_while_cmdlist_open_succeeds_without_invalid_handle() {
    let host = Arc::new(GantryViewValidationHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dev_ptr = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };

    let queue = create_queue(dev_ptr);
    let (alloc, cl) = create_allocator_and_list(dev_ptr);
    let (rs, pso) = create_graphics_pso(dev_ptr, DXGI_FORMAT_D32_FLOAT);

    let rt_a = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
    );
    let rt_b = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
    );
    let ds_a = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_D32_FLOAT,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    );
    let ds_b = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_D32_FLOAT,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    );

    let rtv_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2);
    let dsv_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 2);
    let rtv_src_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2);
    let dsv_src_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 2);
    let temp_rtv_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1);

    let rtv0 = heap_cpu_handle(rtv_heap, 0);
    let dsv0 = heap_cpu_handle(dsv_heap, 0);
    let rtv_src0 = heap_cpu_handle(rtv_src_heap, 0);
    let rtv_src1 = heap_cpu_handle(rtv_src_heap, 1);
    let dsv_src0 = heap_cpu_handle(dsv_src_heap, 0);
    let temp_rtv0 = heap_cpu_handle(temp_rtv_heap, 0);

    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_DSV_DIMENSION_TEXTURE2D,
        flags: 0,
        mip_slice: 0,
        ..Default::default()
    };

    unsafe {
        (dvt.create_render_target_view)(dev_ptr, rt_a, &rtv_desc, rtv0);
        (dvt.create_depth_stencil_view)(dev_ptr, ds_a, &dsv_desc, dsv0);
        (dvt.create_render_target_view)(dev_ptr, rt_b, &rtv_desc, rtv_src0);
        (dvt.create_render_target_view)(dev_ptr, rt_a, &rtv_desc, rtv_src1);
        (dvt.create_depth_stencil_view)(dev_ptr, ds_b, &dsv_desc, dsv_src0);
        (dvt.create_render_target_view)(dev_ptr, rt_b, &rtv_desc, temp_rtv0);
    }

    let cvt = unsafe { &*cmdlist_obj(cl).vtbl };
    let clear_color = [0.25f32, 0.5, 0.75, 1.0];

    // Record OMSetRenderTargets + ClearRenderTargetView + ClearDepthStencilView (and a clear
    // targeting a view in the temporary heap) on the OPEN command list.
    unsafe {
        (cvt.om_set_render_targets)(cl, 1, &rtv0, 0, &dsv0);
        (cvt.clear_render_target_view)(cl, rtv0, &clear_color, 0, std::ptr::null());
        (cvt.clear_depth_stencil_view)(
            cl,
            dsv0,
            D3D12_CLEAR_FLAG_DEPTH,
            1.0,
            0,
            0,
            std::ptr::null(),
        );
        (cvt.clear_render_target_view)(cl, temp_rtv0, &clear_color, 0, std::ptr::null());
    }

    // IMMEDIATELY overwrite those exact CPU RTV/DSV slots via CreateRenderTargetView,
    // CreateDepthStencilView, CopyDescriptorsSimple, multi-range CopyDescriptors (including
    // overwriting the same destination slot twice in one call), AND drop the temporary RTV heap
    // WHILE the command list is STILL OPEN!
    unsafe {
        (dvt.create_render_target_view)(dev_ptr, rt_b, &rtv_desc, rtv0);
        (dvt.create_depth_stencil_view)(dev_ptr, ds_b, &dsv_desc, dsv0);
        (dvt.copy_descriptors_simple)(dev_ptr, 1, rtv0, rtv_src0, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        (dvt.copy_descriptors_simple)(dev_ptr, 1, dsv0, dsv_src0, D3D12_DESCRIPTOR_HEAP_TYPE_DSV);

        let dup_dst = [rtv0, rtv0];
        let dup_src = [rtv_src0, rtv_src1];
        (dvt.copy_descriptors)(
            dev_ptr,
            2,
            dup_dst.as_ptr() as *const c_void,
            std::ptr::null(),
            2,
            dup_src.as_ptr() as *const c_void,
            std::ptr::null(),
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        );
        assert_eq!(com_release(temp_rtv_heap), 0);
    }

    // Zero host TextureViewIds may be destroyed while the device is live and cmdlists are open.
    assert!(
        host.destroyed_views().is_empty(),
        "overwriting RTV/DSV slots or dropping a heap must not destroy views prematurely"
    );
    assert_eq!(
        dev.state.deferred_view_reaper.pending_count(),
        7,
        "expected 1 RTV overwrite + 1 DSV overwrite + 1 RTV copy + 1 DSV copy + 2 dup-copy overwrites + 1 dropped temp heap view"
    );

    // Continue recording on the SAME open command list: SetPipelineState + DrawInstanced + Close.
    let vp = D3D12_VIEWPORT {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 64.0,
        height: 64.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = D3D12_RECT {
        left: 0,
        top: 0,
        right: 64,
        bottom: 64,
    };
    unsafe {
        (cvt.set_pipeline_state)(cl, pso);
        (cvt.set_graphics_root_signature)(cl, rs);
        (cvt.ia_set_primitive_topology)(cl, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        (cvt.rs_set_viewports)(cl, 1, &vp);
        (cvt.rs_set_scissor_rects)(cl, 1, &scissor);
        (cvt.draw_instanced)(cl, 3, 1, 0, 0);
    }

    assert_eq!(unsafe { (cvt.close)(cl) }, S_OK);
    assert_eq!(cmdlist_obj(cl).state.last_recorded_error_op(), None);
    assert_eq!(cmdlist_obj(cl).state.last_recorded_error_reason(), None);

    // Execute on queue and verify the host recorded the draw and submission cleanly.
    let qvt = unsafe { &*queue_obj(queue).vtbl };
    let lists = [cl];
    unsafe {
        (qvt.execute_command_lists)(queue, 1, lists.as_ptr());
    }
    assert_eq!(host.draws_recorded().len(), 1);
    assert_eq!(host.draws_recorded()[0].1.vertex_count, 3);
    assert_eq!(host.submitted_lists().len(), 1);

    // Releasing all child objects still defers view destruction until DeviceState::drop.
    unsafe {
        assert_eq!(com_release(cl), 0);
        assert_eq!(com_release(alloc), 0);
        assert_eq!(com_release(queue), 0);
        assert_eq!(com_release(pso), 0);
        assert_eq!(com_release(rs), 0);
        assert_eq!(com_release(rtv_heap), 0);
        assert_eq!(com_release(dsv_heap), 0);
        assert_eq!(com_release(rtv_src_heap), 0);
        assert_eq!(com_release(dsv_src_heap), 0);
        assert_eq!(com_release(rt_a), 0);
        assert_eq!(com_release(rt_b), 0);
        assert_eq!(com_release(ds_a), 0);
        assert_eq!(com_release(ds_b), 0);
    }
    assert!(host.destroyed_views().is_empty());

    // Dropping the device must wait_idle FIRST and destroy EVERY created view exactly once.
    drop(dev);
    let created = host.created_views();
    let destroyed = host.destroyed_views();
    assert!(!created.is_empty());
    assert_eq!(
        destroyed.len(),
        created.len(),
        "every created view must be destroyed on device drop (zero leak)"
    );
    let created_set: HashSet<TextureViewId> = created.iter().copied().collect();
    let destroyed_set: HashSet<TextureViewId> = destroyed.iter().copied().collect();
    assert_eq!(destroyed_set, created_set, "exact 1:1 destruction set");
    assert!(host.live_views().is_empty());
    assert!(host.wait_idle_calls() >= 1);

    let events = host.lifecycle_events();
    let first_wait_idx = events
        .iter()
        .position(|e| *e == LifecycleEvent::WaitIdle)
        .expect("wait_idle must run before destroying retired views");
    let first_destroy_idx = events
        .iter()
        .position(|e| matches!(e, LifecycleEvent::DestroyView(_)))
        .expect("views must be destroyed");
    assert!(
        first_wait_idx < first_destroy_idx,
        "wait_idle must strictly precede deferred destroy_texture_view calls"
    );
}

#[test]
fn closed_unsubmitted_cmdlist_survives_slot_overwrite_and_heap_drop_before_submit() {
    let host = Arc::new(GantryViewValidationHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dev_ptr = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };

    let queue = create_queue(dev_ptr);
    let (alloc, cl) = create_allocator_and_list(dev_ptr);
    let (rs, pso) = create_graphics_pso(dev_ptr, 0);
    let rt = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
    );
    let rtv_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1);
    let rtv0 = heap_cpu_handle(rtv_heap, 0);
    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    unsafe {
        (dvt.create_render_target_view)(dev_ptr, rt, &rtv_desc, rtv0);
    }

    // Record and CLOSE the command list without submitting yet.
    let cvt = unsafe { &*cmdlist_obj(cl).vtbl };
    let clear_color = [1.0f32, 0.0, 0.0, 1.0];
    unsafe {
        (cvt.om_set_render_targets)(cl, 1, &rtv0, 0, std::ptr::null());
        (cvt.clear_render_target_view)(cl, rtv0, &clear_color, 0, std::ptr::null());
        (cvt.set_pipeline_state)(cl, pso);
        (cvt.set_graphics_root_signature)(cl, rs);
        (cvt.ia_set_primitive_topology)(cl, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        (cvt.draw_instanced)(cl, 3, 1, 0, 0);
        assert_eq!((cvt.close)(cl), S_OK);
    }

    // Overwrite slot and release descriptor heap AFTER Close() but BEFORE ExecuteCommandLists().
    unsafe {
        (dvt.create_render_target_view)(dev_ptr, rt, &rtv_desc, rtv0);
        assert_eq!(com_release(rtv_heap), 0);
    }
    assert!(host.destroyed_views().is_empty());

    // Submit the closed command list: host.submit verifies referenced views are STILL live.
    let qvt = unsafe { &*queue_obj(queue).vtbl };
    let lists = [cl];
    unsafe {
        (qvt.execute_command_lists)(queue, 1, lists.as_ptr());
    }
    assert_eq!(host.submitted_lists().len(), 1);
    assert_eq!(host.draws_recorded().len(), 1);

    unsafe {
        assert_eq!(com_release(cl), 0);
        assert_eq!(com_release(alloc), 0);
        assert_eq!(com_release(queue), 0);
        assert_eq!(com_release(pso), 0);
        assert_eq!(com_release(rs), 0);
        assert_eq!(com_release(rt), 0);
    }
    drop(dev);
    assert_eq!(host.destroyed_views().len(), host.created_views().len());
    assert!(host.live_views().is_empty());
}

#[test]
fn device_drop_fails_closed_when_wait_idle_fails() {
    let host = Arc::new(GantryViewValidationHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dev_ptr = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };

    let rt = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
    );
    let rtv_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1);
    let surviving_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1);
    let rtv0 = heap_cpu_handle(rtv_heap, 0);
    let surv0 = heap_cpu_handle(surviving_heap, 0);
    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    unsafe {
        (dvt.create_render_target_view)(dev_ptr, rt, &rtv_desc, rtv0);
        (dvt.create_render_target_view)(dev_ptr, rt, &rtv_desc, rtv0);
        (dvt.create_render_target_view)(dev_ptr, rt, &rtv_desc, surv0);
        assert_eq!(com_release(rtv_heap), 0);
        assert_eq!(com_release(rt), 0);
    }
    assert_eq!(dev.state.deferred_view_reaper.pending_count(), 2);

    host.set_fail_wait_idle(true);
    drop(dev);
    assert_eq!(host.wait_idle_calls(), 1);
    assert!(
        host.destroyed_views().is_empty(),
        "wait_idle failure on DeviceState::drop must fail closed and skip destroy_texture_view"
    );

    // Dropping a surviving heap after a failed device quiesce must also fail closed without
    // destroying views or issuing another wait_idle.
    unsafe {
        assert_eq!(com_release(surviving_heap), 0);
    }
    assert_eq!(host.wait_idle_calls(), 1);
    assert!(host.destroyed_views().is_empty());
}

#[test]
fn surviving_descriptor_heap_dropped_after_device_quiesces_without_double_destroy() {
    let host = Arc::new(GantryViewValidationHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dev_ptr = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };

    let rt = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
    );
    let dropped_early_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1);
    let surviving_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1);
    let early0 = heap_cpu_handle(dropped_early_heap, 0);
    let surv0 = heap_cpu_handle(surviving_heap, 0);
    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    unsafe {
        (dvt.create_render_target_view)(dev_ptr, rt, &rtv_desc, early0);
        (dvt.create_render_target_view)(dev_ptr, rt, &rtv_desc, surv0);
        // Overwrite slot in surviving heap so one view is retired before device drop while a
        // second view stays live in surviving_heap.
        (dvt.create_render_target_view)(dev_ptr, rt, &rtv_desc, surv0);
        assert_eq!(com_release(dropped_early_heap), 0);
    }
    let created = host.created_views();
    assert_eq!(created.len(), 3);
    let v_early = created[0];
    let v_surv_old = created[1];
    let v_surv_live = created[2];
    assert!(host.destroyed_views().is_empty());

    // Drop the device while `surviving_heap` is STILL alive.
    drop(dev);
    let destroyed_after_dev = host.destroyed_views();
    assert_eq!(destroyed_after_dev.len(), 2);
    assert!(destroyed_after_dev.contains(&v_early));
    assert!(destroyed_after_dev.contains(&v_surv_old));
    assert!(
        host.live_views().contains(&v_surv_live),
        "live view in surviving heap must remain alive until that heap drops"
    );

    // Dropping `surviving_heap` after `Device` quiesces and destroys `v_surv_live` once.
    unsafe {
        assert_eq!(com_release(surviving_heap), 0);
        assert_eq!(com_release(rt), 0);
    }
    let destroyed_final = host.destroyed_views();
    assert_eq!(destroyed_final.len(), 3);
    assert_eq!(
        destroyed_final.iter().collect::<HashSet<_>>().len(),
        3,
        "no view may be double-destroyed across Device and surviving heap drops"
    );
    assert!(host.live_views().is_empty());
    assert!(host.wait_idle_calls() >= 2);
}

#[test]
fn error_path_unexposed_views_destroy_immediately_without_entering_reaper() {
    let host = Arc::new(GantryViewValidationHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dev_ptr = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };

    let rt = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let ds = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_D32_FLOAT,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    );
    let rtv_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2);
    let dsv_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 2);
    let srv_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2);

    let rtv0 = heap_cpu_handle(rtv_heap, 0);
    let dsv0 = heap_cpu_handle(dsv_heap, 0);
    let srv0 = heap_cpu_handle(srv_heap, 0);

    // 1. RTV slot-OOB defensive path: shrink mirror Vec below desc.num_descriptors so
    //    `slots.get_mut` returns None after create_texture_view succeeds.
    {
        let rtv_obj = unsafe { &*(rtv_heap as *const ID3D12DescriptorHeap) };
        rtv_obj.state.entry.slots.write().unwrap().clear();
    }
    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    unsafe {
        (dvt.create_render_target_view)(dev_ptr, rt, &rtv_desc, rtv0);
    }
    assert_eq!(host.created_views().len(), 1);
    assert_eq!(host.destroyed_views(), host.created_views());
    assert_eq!(dev.state.deferred_view_reaper.pending_count(), 0);

    // 2. DSV slot-OOB defensive path.
    {
        let dsv_obj = unsafe { &*(dsv_heap as *const ID3D12DescriptorHeap) };
        dsv_obj.state.entry.slots.write().unwrap().clear();
    }
    let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_DSV_DIMENSION_TEXTURE2D,
        flags: 0,
        mip_slice: 0,
        ..Default::default()
    };
    unsafe {
        (dvt.create_depth_stencil_view)(dev_ptr, ds, &dsv_desc, dsv0);
    }
    assert_eq!(host.created_views().len(), 2);
    assert_eq!(host.destroyed_views(), host.created_views());
    assert_eq!(dev.state.deferred_view_reaper.pending_count(), 0);

    // 3. Texture SRV & UAV host write_descriptors failure: views are already registered in
    //    `deferred_texture_reaper` for deduplication and concurrent-race safety, so a single
    //    slot's failed write must leave them alive for reuse (neither destroyed immediately nor
    //    placed in `deferred_view_reaper`) until the owning texture is retired and drained.
    host.set_fail_write_descriptors(Some(GpuError::OutOfRange));
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 0,
        num_elements_or_mips: 1,
        structure_byte_stride: 0,
    };
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        first_element_or_mip: 0,
        num_elements_or_plane: 0,
        structure_byte_stride: 0,
    };
    unsafe {
        (dvt.create_shader_resource_view)(dev_ptr, rt, &srv_desc, srv0);
        (dvt.create_unordered_access_view)(dev_ptr, rt, std::ptr::null_mut(), &uav_desc, srv0);
    }
    host.set_fail_write_descriptors(None);
    let created_after_srv_uav = host.created_views();
    assert_eq!(created_after_srv_uav.len(), 4);
    assert_eq!(host.destroyed_views(), &created_after_srv_uav[..2]);
    assert_eq!(dev.state.deferred_view_reaper.pending_count(), 0);
    let srv_uav_views = created_after_srv_uav[2..].to_vec();
    let live_after_srv_uav = host.live_views();
    for view in &srv_uav_views {
        assert!(
            live_after_srv_uav.contains(view),
            "cached child view {view:?} must remain live after single-slot write failure"
        );
    }

    // 4. CopyDescriptorsSimple partial-create rollback: unexposed prepared view destroys
    //    immediately while the destination slot remains untouched.
    let copy_src = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2);
    let copy_dst = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2);
    let csrc0 = heap_cpu_handle(copy_src, 0);
    let csrc1 = heap_cpu_handle(copy_src, 1);
    let cdst0 = heap_cpu_handle(copy_dst, 0);
    unsafe {
        (dvt.create_render_target_view)(dev_ptr, rt, &rtv_desc, csrc0);
        (dvt.create_render_target_view)(dev_ptr, rt, &rtv_desc, csrc1);
    }
    let destroys_before_copy = host.destroyed_views().len();
    let fail_second_copy_view = host.create_view_attempts() + 1;
    host.set_fail_create_view_at(Some(fail_second_copy_view));
    unsafe {
        (dvt.copy_descriptors_simple)(dev_ptr, 2, cdst0, csrc0, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    }
    host.set_fail_create_view_at(None);
    assert_eq!(
        host.destroyed_views().len(),
        destroys_before_copy + 1,
        "prepared unexposed view from failed copy must be destroyed immediately"
    );
    assert_eq!(dev.state.deferred_view_reaper.pending_count(), 0);
    let dst_obj = unsafe { &*(copy_dst as *const ID3D12DescriptorHeap) };
    assert!(matches!(
        dst_obj.state.entry.slots.read().unwrap()[0],
        CpuDescriptorSlot::Empty
    ));

    unsafe {
        assert_eq!(com_release(copy_src), 0);
        assert_eq!(com_release(copy_dst), 0);
        assert_eq!(com_release(rtv_heap), 0);
        assert_eq!(com_release(dsv_heap), 0);
        assert_eq!(com_release(srv_heap), 0);
        assert_eq!(com_release(rt), 0);
        assert_eq!(com_release(ds), 0);
    }
    // Releasing `rt` and draining `deferred_texture_reaper` destroys `rt` and invalidates its
    // cached SRV/UAV child views (matching Gantry `VkHost::destroy_texture`).
    assert_eq!(dev.state.deferred_texture_reaper.drain_live(&*host), 2);
    let live_after_drain = host.live_views();
    for view in &srv_uav_views {
        assert!(
            !live_after_drain.contains(view),
            "cached child view {view:?} must be invalidated when owning texture drains"
        );
    }
    drop(dev);
    assert_eq!(
        host.destroyed_views().len() + srv_uav_views.len(),
        host.created_views().len()
    );
    assert!(host.live_views().is_empty());
}

#[test]
fn reaper_deduplicates_duplicate_retire_and_drain_is_idempotent() {
    let host = GantryViewValidationHost::new();
    let tex = host
        .create_texture(&TextureDesc::texture_2d(
            16,
            16,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
            gantry_host_api::resource::TextureUsage {
                render_target: true,
                ..gantry_host_api::resource::TextureUsage::NONE
            },
        ))
        .expect("tex");
    let v1 = host
        .create_texture_view(&TextureViewDesc::level_zero(
            tex,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
        ))
        .expect("v1");
    let v2 = host
        .create_texture_view(&TextureViewDesc::level_zero(
            tex,
            gantry_host_api::resource::Format::R8G8B8A8Unorm,
        ))
        .expect("v2");

    let reaper = DeferredTextureViewReaper::new();
    reaper.retire(v1);
    reaper.retire(v1);
    reaper.retire_batch(&[v1, v2, v2]);
    assert_eq!(reaper.pending_count(), 2);
    assert!(host.destroyed_views().is_empty());

    reaper.drain_after_quiesce(&host);
    assert_eq!(reaper.pending_count(), 0);
    assert_eq!(host.wait_idle_calls(), 1);
    assert_eq!(host.destroyed_views(), vec![v1, v2]);

    // Second drain is a no-op (no double-destroy, no redundant wait_idle).
    reaper.drain_after_quiesce(&host);
    assert_eq!(host.wait_idle_calls(), 1);
    assert_eq!(host.destroyed_views(), vec![v1, v2]);
}

#[test]
fn test_host_mirrors_vkhost_invalid_handle_on_premature_view_destroy() {
    // Sanity check that `GantryViewValidationHost` actually catches premature
    // `destroy_texture_view` with `GpuError::InvalidHandle` on `bind_graphics_pipeline`
    // (reproducing the live `first_op=SetPipelineState` failure mode).
    let host = Arc::new(GantryViewValidationHost::new());
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dev_ptr = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };
    let (alloc, cl) = create_allocator_and_list(dev_ptr);
    let (rs, pso) = create_graphics_pso(dev_ptr, 0);
    let rt = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
    );
    let rtv_heap = create_heap(dev_ptr, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1);
    let rtv0 = heap_cpu_handle(rtv_heap, 0);
    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    unsafe {
        (dvt.create_render_target_view)(dev_ptr, rt, &rtv_desc, rtv0);
    }
    let view_id = host.created_views()[0];
    let cvt = unsafe { &*cmdlist_obj(cl).vtbl };
    let clear_color = [0.0f32, 0.0, 0.0, 1.0];
    unsafe {
        (cvt.clear_render_target_view)(cl, rtv0, &clear_color, 0, std::ptr::null());
    }
    // Simulate the old buggy behavior by manually destroying the view while `cl` is open.
    host.destroy_texture_view(view_id);
    unsafe {
        (cvt.set_pipeline_state)(cl, pso);
        (cvt.ia_set_primitive_topology)(cl, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        (cvt.draw_instanced)(cl, 3, 1, 0, 0);
    }
    assert_ne!(unsafe { (cvt.close)(cl) }, S_OK);
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_op(),
        Some("SetPipelineState")
    );
    assert_eq!(
        cmdlist_obj(cl).state.last_recorded_error_reason(),
        Some("invalid_handle")
    );
    unsafe {
        assert_eq!(com_release(cl), 0);
        assert_eq!(com_release(alloc), 0);
        assert_eq!(com_release(pso), 0);
        assert_eq!(com_release(rs), 0);
        assert_eq!(com_release(rtv_heap), 0);
        assert_eq!(com_release(rt), 0);
    }
}
