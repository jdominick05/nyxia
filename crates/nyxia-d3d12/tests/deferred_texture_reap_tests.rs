//! Clean-room synthetic regression tests for deferred host texture destruction (#704).
//!
//! Verifies that releasing an `ID3D12Resource` backed by `ResourceHandle::Texture` while a
//! shader-visible bindless descriptor heap or open/future command list still holds child
//! `TextureViewId`s does NOT synchronously call `HostGpu::destroy_texture` or `HostGpu::wait_idle`
//! mid-frame, never poisons `SetPipelineState` / `Dispatch` / `Close` / `ExecuteCommandLists`
//! with `GpuError::InvalidHandle`, updates `resource_memory_profile()` and `on_drop` registries
//! immediately, destroys all retired textures / dual-depth companions / staging buffers /
//! `XboxTextureGuestBacking`s and frees owned guest allocations once after a single `wait_idle()`
//! on `DeviceState::drop`, fails closed (leaking guest allocations and skipping destroys) when
//! `wait_idle()` fails, cleans up surviving resources dropped after `DeviceState::drop`, and
//! immediately destroys unexposed textures whose COM `QueryInterface` fails before return.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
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
    HeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, RootParameter, RootSignatureDesc, ShaderCode,
    ShaderDesc, ShaderStage, TableRange,
};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MappedRange, MemoryHeapDesc, TextureAspect, TextureDesc,
    TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

use nyxia_d3d12::cmdlist::{ID3D12GraphicsCommandList, ID3D12XboxGraphicsCommandListVtbl};
use nyxia_d3d12::com::{
    E_NOINTERFACE, GUID, HRESULT, IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12COMMAND_QUEUE,
    IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12DEVICE11, IID_ID3D12FENCE,
    IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12HEAP, IID_ID3D12RESOURCE, IUnknownVtbl, S_OK,
};
use nyxia_d3d12::device::{ID3D12Device, create_device};
use nyxia_d3d12::fence::ID3D12Fence;
use nyxia_d3d12::heap::{DESCRIPTOR_HANDLE_INCREMENT, ID3D12DescriptorHeap};
use nyxia_d3d12::pipeline::new_compute_pipeline_with_reaper;
use nyxia_d3d12::queue::ID3D12CommandQueue;
use nyxia_d3d12::resource::{DeferredTextureReaper, ID3D12Resource, ResourceHandle};
use nyxia_d3d12::root_sig::{RootParamMeta, new_root_signature};
use nyxia_d3d12::trace::guid_to_bytes;
use nyxia_d3d12::types::{
    D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_QUEUE_DESC, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_NONE, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
    D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RENDER_TARGET_VIEW_DESC, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_UNORDERED_ACCESS_VIEW_DESC, DXGI_FORMAT,
    DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, GuestAllocationOutcome, GuestResourceAllocator,
    GuestVirtualAllocation, nyxia_guest_fn_ptr, win64_d3d12_xbox_create_device,
};

type CreatePlacedResourceXFn = nyxia_guest_fn_ptr!(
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
    ) -> HRESULT
);

unsafe fn com_release(ptr: *mut c_void) -> u32 {
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) }
}

/// The method table of a list made by a console device. It has slots before
/// `SetDescriptorHeaps` that the Windows table lacks, so calls through the latter miss.
fn console_vtbl(list: *mut c_void) -> &'static ID3D12XboxGraphicsCommandListVtbl {
    unsafe { &**(list as *const *const ID3D12XboxGraphicsCommandListVtbl) }
}

fn cmdlist_obj(ptr: *mut c_void) -> &'static ID3D12GraphicsCommandList {
    unsafe { &*(ptr as *const ID3D12GraphicsCommandList) }
}

fn queue_obj(ptr: *mut c_void) -> &'static ID3D12CommandQueue {
    unsafe { &*(ptr as *const ID3D12CommandQueue) }
}

fn heap_obj(ptr: *mut c_void) -> &'static ID3D12DescriptorHeap {
    unsafe { &*(ptr as *const ID3D12DescriptorHeap) }
}

fn resource_obj(ptr: *mut c_void) -> &'static ID3D12Resource {
    unsafe { &*(ptr as *const ID3D12Resource) }
}

fn fence_obj(ptr: *mut c_void) -> &'static ID3D12Fence {
    unsafe { &*(ptr as *const ID3D12Fence) }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum LifecycleEvent {
    WaitIdle,
    DestroyView(TextureViewId),
    DestroyTexture(TextureId),
    DestroyBuffer(BufferId),
    GuestFree(usize),
}

/// Test host wrapping `MockHost` that mirrors pinned Gantry `VkHost::destroy_texture` +
/// `RecordTables::live(Used::Range(range))` validation:
/// - Destroying a texture synchronously invalidates all child `TextureViewId`s created over it.
/// - Any open or closed command list with a bound descriptor table range `(heap, first, count)`
///   covering a destroyed child `TextureViewId` fails subsequent recording commands (including
///   `bind_compute_pipeline`, `bind_graphics_pipeline`, `dispatch`, `draw`, `end_command_list`)
///   and `submit` with `GpuError::InvalidHandle`.
struct GantryBindlessValidationHost {
    inner: MockHost,
    live_textures: Mutex<HashSet<TextureId>>,
    created_textures: Mutex<Vec<TextureId>>,
    destroyed_textures: Mutex<Vec<TextureId>>,
    live_views: Mutex<HashMap<TextureViewId, TextureId>>,
    created_views: Mutex<Vec<TextureViewId>>,
    destroyed_views: Mutex<Vec<TextureViewId>>,
    destroyed_buffers: Mutex<Vec<BufferId>>,
    heap_views: Mutex<HashMap<(DescriptorHeapId, u32), TextureViewId>>,
    used_ranges_by_list: Mutex<HashMap<CommandListId, Vec<(DescriptorHeapId, u32, u32)>>>,
    dispatches_recorded: Mutex<Vec<(CommandListId, DispatchArgs)>>,
    submitted_lists: Mutex<Vec<CommandListId>>,
    lifecycle_events: Arc<Mutex<Vec<LifecycleEvent>>>,
    wait_idle_calls: AtomicUsize,
    fail_wait_idle: Mutex<bool>,
}

impl GantryBindlessValidationHost {
    fn new(lifecycle_events: Arc<Mutex<Vec<LifecycleEvent>>>) -> Self {
        Self {
            inner: MockHost::new(),
            live_textures: Mutex::new(HashSet::new()),
            created_textures: Mutex::new(Vec::new()),
            destroyed_textures: Mutex::new(Vec::new()),
            live_views: Mutex::new(HashMap::new()),
            created_views: Mutex::new(Vec::new()),
            destroyed_views: Mutex::new(Vec::new()),
            destroyed_buffers: Mutex::new(Vec::new()),
            heap_views: Mutex::new(HashMap::new()),
            used_ranges_by_list: Mutex::new(HashMap::new()),
            dispatches_recorded: Mutex::new(Vec::new()),
            submitted_lists: Mutex::new(Vec::new()),
            lifecycle_events,
            wait_idle_calls: AtomicUsize::new(0),
            fail_wait_idle: Mutex::new(false),
        }
    }

    fn verify_list_ranges_live(&self, list: CommandListId) -> GpuResult<()> {
        let ranges = self
            .used_ranges_by_list
            .lock()
            .unwrap()
            .get(&list)
            .cloned()
            .unwrap_or_default();
        if ranges.is_empty() {
            return Ok(());
        }
        let heap_views = self.heap_views.lock().unwrap();
        let live_views = self.live_views.lock().unwrap();
        for (heap, first, count) in ranges {
            for idx in first..first.saturating_add(count) {
                if let Some(view) = heap_views.get(&(heap, idx))
                    && !live_views.contains_key(view)
                {
                    return Err(GpuError::InvalidHandle);
                }
            }
        }
        Ok(())
    }

    fn record_table_ranges(
        &self,
        list: CommandListId,
        table: &DescriptorTable<'_>,
    ) -> GpuResult<()> {
        {
            let mut used = self.used_ranges_by_list.lock().unwrap();
            let entry = used.entry(list).or_default();
            for r in table.ranges {
                entry.push((r.heap, r.first, r.count));
            }
        }
        self.verify_list_ranges_live(list)
    }

    fn created_textures(&self) -> Vec<TextureId> {
        self.created_textures.lock().unwrap().clone()
    }

    fn destroyed_textures(&self) -> Vec<TextureId> {
        self.destroyed_textures.lock().unwrap().clone()
    }

    fn live_textures(&self) -> HashSet<TextureId> {
        self.live_textures.lock().unwrap().clone()
    }

    fn created_views(&self) -> Vec<TextureViewId> {
        self.created_views.lock().unwrap().clone()
    }

    fn destroyed_views(&self) -> Vec<TextureViewId> {
        self.destroyed_views.lock().unwrap().clone()
    }

    fn destroyed_buffers(&self) -> Vec<BufferId> {
        self.destroyed_buffers.lock().unwrap().clone()
    }

    fn dispatches_recorded(&self) -> Vec<(CommandListId, DispatchArgs)> {
        self.dispatches_recorded.lock().unwrap().clone()
    }

    fn submitted_lists(&self) -> Vec<CommandListId> {
        self.submitted_lists.lock().unwrap().clone()
    }

    fn wait_idle_calls(&self) -> usize {
        self.wait_idle_calls.load(Ordering::Acquire)
    }

    fn set_fail_wait_idle(&self, fail: bool) {
        *self.fail_wait_idle.lock().unwrap() = fail;
    }
}

impl HostGpu for GantryBindlessValidationHost {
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
        self.destroyed_buffers.lock().unwrap().push(buffer);
        self.lifecycle_events
            .lock()
            .unwrap()
            .push(LifecycleEvent::DestroyBuffer(buffer));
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
        self.live_textures.lock().unwrap().insert(id);
        self.created_textures.lock().unwrap().push(id);
        Ok(id)
    }
    fn destroy_texture(&self, texture: TextureId) {
        self.live_textures.lock().unwrap().remove(&texture);
        // Mirror Gantry `VkHost::destroy_texture`: synchronously invalidate all child views.
        self.live_views
            .lock()
            .unwrap()
            .retain(|_, parent| *parent != texture);
        self.destroyed_textures.lock().unwrap().push(texture);
        self.lifecycle_events
            .lock()
            .unwrap()
            .push(LifecycleEvent::DestroyTexture(texture));
        self.inner.destroy_texture(texture);
    }
    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.inner.texture_desc(texture)
    }
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        if !self.live_textures.lock().unwrap().contains(&desc.texture) {
            return Err(GpuError::InvalidHandle);
        }
        let id = self.inner.create_texture_view(desc)?;
        self.live_views.lock().unwrap().insert(id, desc.texture);
        self.created_views.lock().unwrap().push(id);
        Ok(id)
    }
    fn destroy_texture_view(&self, view: TextureViewId) {
        self.live_views.lock().unwrap().remove(&view);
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
        self.heap_views
            .lock()
            .unwrap()
            .retain(|&(h, _), _| h != heap);
        self.inner.destroy_descriptor_heap(heap);
    }
    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        {
            let mut slots = self.heap_views.lock().unwrap();
            for (i, d) in descriptors.iter().enumerate() {
                let slot = first + i as u32;
                match *d {
                    Descriptor::Texture(view) | Descriptor::StorageTexture(view) => {
                        slots.insert((heap, slot), view);
                    }
                    _ => {
                        slots.remove(&(heap, slot));
                    }
                }
            }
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
        self.used_ranges_by_list.lock().unwrap().remove(&list);
        self.inner.destroy_command_list(list);
    }
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.used_ranges_by_list.lock().unwrap().remove(&list);
        self.inner.begin_command_list(list)
    }
    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.verify_list_ranges_live(list)?;
        self.inner.end_command_list(list)
    }
    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.used_ranges_by_list.lock().unwrap().remove(&list);
        self.inner.reset_command_list(list)
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.verify_list_ranges_live(list)?;
        self.inner.barriers(list, barriers)
    }
    fn clear_render_target(
        &self,
        list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.verify_list_ranges_live(list)?;
        self.inner.clear_render_target(list, view, color)
    }
    fn clear_depth_stencil(
        &self,
        list: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.verify_list_ranges_live(list)?;
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        self.verify_list_ranges_live(list)?;
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.verify_list_ranges_live(list)?;
        self.inner.end_render_pass(list)
    }
    fn bind_graphics_pipeline(
        &self,
        list: CommandListId,
        pipeline: GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.verify_list_ranges_live(list)?;
        self.inner.bind_graphics_pipeline(list, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.verify_list_ranges_live(list)?;
        self.inner.bind_compute_pipeline(list, pipeline)
    }
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.inner.set_scissors(list, scissors)
    }
    fn set_root_constants(
        &self,
        list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.verify_list_ranges_live(list)?;
        self.inner.set_root_constants(list, constants)
    }
    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.verify_list_ranges_live(list)?;
        self.inner.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.record_table_ranges(list, &table)?;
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
        self.verify_list_ranges_live(list)?;
        self.inner.draw(list, args)
    }
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.verify_list_ranges_live(list)?;
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.verify_list_ranges_live(list)?;
        self.dispatches_recorded.lock().unwrap().push((list, args));
        self.inner.dispatch(list, args)
    }
    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.inner.copy_buffer(list, copy)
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
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.inner.copy_texture(list, copy)
    }
    fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
        self.inner.create_fence(initial)
    }
    fn destroy_fence(&self, fence: FenceId) {
        self.inner.destroy_fence(fence);
    }
    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        self.inner.fence_value(fence)
    }
    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.inner.wait_fence(fence, value, timeout_ns)
    }
    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        for &list in desc.command_lists {
            self.verify_list_ranges_live(list)?;
        }
        self.inner.submit(desc)?;
        self.submitted_lists
            .lock()
            .unwrap()
            .extend_from_slice(desc.command_lists);
        Ok(())
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.wait_idle_calls.fetch_add(1, Ordering::AcqRel);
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
        let id = self.inner.create_placed_texture(heap, offset, desc)?;
        self.live_textures.lock().unwrap().insert(id);
        self.created_textures.lock().unwrap().push(id);
        Ok(id)
    }
}

struct RecordingGuestAllocator {
    next_addrs: Mutex<Vec<usize>>,
    frees: Mutex<Vec<usize>>,
    lifecycle_events: Arc<Mutex<Vec<LifecycleEvent>>>,
}

impl RecordingGuestAllocator {
    fn new(
        addrs: impl IntoIterator<Item = usize>,
        lifecycle_events: Arc<Mutex<Vec<LifecycleEvent>>>,
    ) -> Arc<Self> {
        let mut v: Vec<usize> = addrs.into_iter().collect();
        v.reverse();
        Arc::new(Self {
            next_addrs: Mutex::new(v),
            frees: Mutex::new(Vec::new()),
            lifecycle_events,
        })
    }

    fn frees(&self) -> Vec<usize> {
        self.frees.lock().unwrap().clone()
    }
}

impl GuestResourceAllocator for RecordingGuestAllocator {
    fn allocate(&self, _size: usize, _attributes: u64) -> GuestAllocationOutcome {
        match self.next_addrs.lock().unwrap().pop() {
            Some(addr) => GuestAllocationOutcome::Allocated(addr),
            None => GuestAllocationOutcome::Failed,
        }
    }

    fn free(&self, address: usize, _attributes: u64) {
        self.frees.lock().unwrap().push(address);
        self.lifecycle_events
            .lock()
            .unwrap()
            .push(LifecycleEvent::GuestFree(address));
    }
}

fn create_queue(dev_ptr: *mut c_void) -> *mut c_void {
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let desc = D3D12_COMMAND_QUEUE_DESC::default();
    let mut out = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_command_queue)(dev_ptr, &desc, &IID_ID3D12COMMAND_QUEUE, &mut out)
    };
    assert_eq!(hr, S_OK);
    out
}

fn create_allocator_and_list(dev_ptr: *mut c_void) -> (*mut c_void, *mut c_void) {
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let mut alloc = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_command_allocator)(
            dev_ptr,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            &IID_ID3D12COMMAND_ALLOCATOR,
            &mut alloc,
        )
    };
    assert_eq!(hr, S_OK);
    let mut cl = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_command_list)(
            dev_ptr,
            0,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            alloc,
            std::ptr::null_mut(),
            &IID_ID3D12GRAPHICS_COMMAND_LIST,
            &mut cl,
        )
    };
    assert_eq!(hr, S_OK);
    (alloc, cl)
}

fn create_committed_texture(
    dev_ptr: *mut c_void,
    format: DXGI_FORMAT,
    flags: u32,
    initial_state: u32,
) -> *mut c_void {
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
    let desc = D3D12_RESOURCE_DESC::texture_2d(format, 16, 16, flags);
    let mut out = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_committed_resource)(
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
    assert_eq!(hr, S_OK);
    assert!(!out.is_null());
    out
}

fn create_descriptor_heap(
    dev_ptr: *mut c_void,
    ty: u32,
    num_descriptors: u32,
    flags: u32,
) -> *mut c_void {
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty,
        num_descriptors,
        flags,
        node_mask: 0,
    };
    let mut out = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_descriptor_heap)(dev_ptr, &desc, &IID_ID3D12DESCRIPTOR_HEAP, &mut out)
    };
    assert_eq!(hr, S_OK);
    out
}

fn heap_cpu_handle(heap: *mut c_void, index: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    let base = unsafe { ((*heap_obj(heap).vtbl).get_cpu_handle)(heap) };
    D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: base.ptr + index * DESCRIPTOR_HANDLE_INCREMENT,
    }
}

fn heap_gpu_handle(heap: *mut c_void, index: usize) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    let base = unsafe { ((*heap_obj(heap).vtbl).get_gpu_handle)(heap) };
    D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: base.ptr + (index * DESCRIPTOR_HANDLE_INCREMENT) as u64,
    }
}

fn create_bindless_compute_rs_and_psos(
    host: &Arc<dyn HostGpu>,
    dev_ptr: *mut c_void,
    range_count: u32,
) -> (*mut c_void, *mut c_void, *mut c_void) {
    let reaper = Arc::clone(
        &unsafe { &*(dev_ptr as *const ID3D12Device) }
            .state
            .deferred_host_handle_reaper,
    );
    let ranges = [TableRange {
        kind: DescriptorKind::ShaderResourceView,
        count: range_count,
    }];
    let params = [RootParameter::Table {
        shader_register: 0,
        register_space: 0,
        ranges: &ranges,
    }];
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&params))
        .expect("create root signature");
    let rs = new_root_signature(
        Arc::clone(host),
        rs_id,
        vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: ranges.to_vec(),
        }],
        Vec::new(),
    );
    let make_pso = || {
        let pso_id = host
            .create_compute_pipeline(&ComputePipelineDesc::new(
                rs_id,
                ShaderDesc::new(
                    ShaderStage::Compute,
                    ShaderCode::Spirv(&[0x0723_0203, 0x0001_0000, 0, 1, 0]),
                    "main",
                ),
            ))
            .expect("create compute pipeline");
        new_compute_pipeline_with_reaper(Arc::clone(host), pso_id, Arc::clone(&reaper)).into_raw()
            as *mut c_void
    };
    let pso1 = make_pso();
    let pso2 = make_pso();
    (rs.into_raw() as *mut c_void, pso1, pso2)
}

fn create_xbox_device_with_context(
    host: Arc<dyn HostGpu>,
    allocator: Option<Arc<dyn GuestResourceAllocator>>,
    query: Option<nyxia_d3d12::VirtualAllocationQueryCallback>,
) -> *mut c_void {
    let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    let ctx = match allocator {
        Some(a) => ctx.with_guest_resource_allocator(a),
        None => ctx,
    };
    let ctx = match query {
        Some(q) => ctx.with_virtual_allocation_query(q),
        None => ctx,
    };
    let _guard = ctx.enter();
    let riid_bytes = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dev_ptr = std::ptr::null_mut();
    let hr = unsafe {
        win64_d3d12_xbox_create_device(
            std::ptr::null_mut(),
            std::ptr::null(),
            &riid_bytes,
            &mut dev_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!dev_ptr.is_null());
    dev_ptr
}

#[test]
fn test_host_reproduces_bindless_invalid_handle_on_premature_texture_destroy() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let host = Arc::new(GantryBindlessValidationHost::new(events));
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&host_dyn));
    let dev_ptr = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };

    let (alloc, cl) = create_allocator_and_list(dev_ptr);
    let (rs, pso1, pso2) = create_bindless_compute_rs_and_psos(&host_dyn, dev_ptr, 4);
    let tex = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    );
    let ResourceHandle::Texture { id: tex_id, .. } = resource_obj(tex).state.inner.handle else {
        panic!("expected texture handle");
    };
    let sv_heap = create_descriptor_heap(
        dev_ptr,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 0,
        num_elements_or_mips: 1,
        structure_byte_stride: 0,
    };
    unsafe {
        (dvt.create_shader_resource_view)(dev_ptr, tex, &srv_desc, heap_cpu_handle(sv_heap, 0));
    }

    let cvt = unsafe { &*cmdlist_obj(cl).vtbl };
    let heaps = [sv_heap];
    unsafe {
        (cvt.set_descriptor_heaps)(cl, 1, heaps.as_ptr());
        (cvt.set_compute_root_signature)(cl, rs);
        (cvt.set_compute_root_descriptor_table)(cl, 0, heap_gpu_handle(sv_heap, 0));
        (cvt.set_pipeline_state)(cl, pso1);
        (cvt.dispatch)(cl, 1, 1, 1);
    }

    // Simulate the old synchronous `ResourceInner::drop` bug directly on the host.
    host.destroy_texture(tex_id);

    unsafe {
        (cvt.set_pipeline_state)(cl, pso2);
        (cvt.dispatch)(cl, 2, 1, 1);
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
        assert_eq!(com_release(pso1), 0);
        assert_eq!(com_release(pso2), 0);
        assert_eq!(com_release(rs), 0);
        assert_eq!(com_release(sv_heap), 0);
        assert_eq!(com_release(tex), 0);
    }
}

#[test]
fn dropping_texture_in_bindless_range_does_not_poison_set_pso_dispatch_or_close() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let host = Arc::new(GantryBindlessValidationHost::new(Arc::clone(&events)));
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&host_dyn));
    let dev_ptr = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };

    let queue = create_queue(dev_ptr);
    let (alloc1, cl1) = create_allocator_and_list(dev_ptr);
    let (alloc2, cl2) = create_allocator_and_list(dev_ptr);
    let (rs, pso1, pso2) = create_bindless_compute_rs_and_psos(&host_dyn, dev_ptr, 4);

    let tex_a = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let tex_b = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let sv_heap = create_descriptor_heap(
        dev_ptr,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let rtv_heap = create_descriptor_heap(
        dev_ptr,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    );
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 0,
        num_elements_or_mips: 1,
        structure_byte_stride: 0,
    };
    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    unsafe {
        (dvt.create_shader_resource_view)(dev_ptr, tex_a, &srv_desc, heap_cpu_handle(sv_heap, 0));
        (dvt.create_shader_resource_view)(dev_ptr, tex_b, &srv_desc, heap_cpu_handle(sv_heap, 1));
        (dvt.create_render_target_view)(dev_ptr, tex_a, &rtv_desc, heap_cpu_handle(rtv_heap, 0));
    }

    let cvt1 = unsafe { &*cmdlist_obj(cl1).vtbl };
    let heaps = [sv_heap];
    unsafe {
        (cvt1.set_descriptor_heaps)(cl1, 1, heaps.as_ptr());
        (cvt1.set_compute_root_signature)(cl1, rs);
        (cvt1.set_compute_root_descriptor_table)(cl1, 0, heap_gpu_handle(sv_heap, 0));
        (cvt1.set_pipeline_state)(cl1, pso1);
        (cvt1.dispatch)(cl1, 1, 1, 1);
    }

    // Release `tex_a` mid-frame WITHOUT zeroing slot 0 in `sv_heap`.
    let before_profile = nyxia_d3d12::resource::resource_memory_profile_snapshot();
    assert_eq!(unsafe { com_release(tex_a) }, 0);
    let after_profile = nyxia_d3d12::resource::resource_memory_profile_snapshot();
    assert!(
        after_profile.textures_destroyed > before_profile.textures_destroyed,
        "resource_memory_profile must record logical texture drop immediately"
    );
    assert!(
        host.destroyed_textures().is_empty(),
        "mid-frame texture drop must NOT call destroy_texture synchronously"
    );
    assert_eq!(
        host.wait_idle_calls(),
        0,
        "mid-frame texture drop must NOT call wait_idle"
    );
    assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 1);

    // Subsequent SetPipelineState, Dispatch, and Close on the open command list must succeed.
    unsafe {
        (cvt1.set_pipeline_state)(cl1, pso2);
        (cvt1.dispatch)(cl1, 2, 1, 1);
        assert_eq!((cvt1.close)(cl1), S_OK);
    }
    assert_eq!(cmdlist_obj(cl1).state.last_recorded_error_op(), None);
    assert_eq!(cmdlist_obj(cl1).state.last_recorded_error_reason(), None);

    // A future command list binding the same bindless range (with stale slot 0) must also work.
    let cvt2 = unsafe { &*cmdlist_obj(cl2).vtbl };
    unsafe {
        (cvt2.set_descriptor_heaps)(cl2, 1, heaps.as_ptr());
        (cvt2.set_compute_root_signature)(cl2, rs);
        (cvt2.set_compute_root_descriptor_table)(cl2, 0, heap_gpu_handle(sv_heap, 0));
        (cvt2.set_pipeline_state)(cl2, pso2);
        (cvt2.dispatch)(cl2, 3, 1, 1);
        assert_eq!((cvt2.close)(cl2), S_OK);
    }

    let qvt = unsafe { &*queue_obj(queue).vtbl };
    let lists = [cl1, cl2];
    unsafe {
        (qvt.execute_command_lists)(queue, 2, lists.as_ptr());
    }
    assert!(host.submitted_lists().len() >= 2);
    assert_eq!(host.dispatches_recorded().len(), 3);

    unsafe {
        assert_eq!(com_release(cl1), 0);
        assert_eq!(com_release(cl2), 0);
        assert_eq!(com_release(alloc1), 0);
        assert_eq!(com_release(alloc2), 0);
        assert_eq!(com_release(queue), 0);
        assert_eq!(com_release(pso1), 0);
        assert_eq!(com_release(pso2), 0);
        assert_eq!(com_release(rs), 0);
        assert_eq!(com_release(sv_heap), 0);
        assert_eq!(com_release(rtv_heap), 0);
        assert_eq!(com_release(tex_b), 0);
    }
    // `tex_a` was retired before submit and reaped non-blockingly (with descriptor scrubbing)
    // when `execute_command_lists` completed; `tex_b` was just dropped and remains pending until
    // the next submit or device teardown, with zero mid-frame `wait_idle()` calls.
    assert_eq!(host.destroyed_textures().len(), 1);
    assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 1);
    assert_eq!(host.wait_idle_calls(), 0);

    // DeviceState::drop performs one wait_idle, destroys retired views BEFORE textures, and
    // destroys every texture exactly once.
    drop(dev);
    assert_eq!(host.wait_idle_calls(), 1);
    let created_tex = host.created_textures();
    let destroyed_tex = host.destroyed_textures();
    assert_eq!(destroyed_tex.len(), created_tex.len());
    assert_eq!(
        destroyed_tex.iter().copied().collect::<HashSet<_>>(),
        created_tex.iter().copied().collect::<HashSet<_>>()
    );
    assert!(host.live_textures().is_empty());

    let log = events.lock().unwrap().clone();
    let wait_idx = log
        .iter()
        .position(|e| *e == LifecycleEvent::WaitIdle)
        .expect("wait_idle recorded");
    let last_view_idx = log
        .iter()
        .rposition(|e| matches!(e, LifecycleEvent::DestroyView(_)))
        .expect("deferred views destroyed");
    let last_tex_idx = log
        .iter()
        .rposition(|e| matches!(e, LifecycleEvent::DestroyTexture(_)))
        .expect("deferred textures destroyed");
    assert!(
        wait_idx < last_view_idx && last_view_idx < last_tex_idx,
        "expected WaitIdle < DestroyView < DestroyTexture (for teardown entries), log={log:?}"
    );
}

#[test]
fn device_drop_destroys_dual_depth_companions_staging_xbox_backing_and_guest_alloc_once() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let host = Arc::new(GantryBindlessValidationHost::new(Arc::clone(&events)));
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;

    let mut committed_backing = vec![0xABu8; 64 * 1024];
    let committed_addr = committed_backing.as_mut_ptr() as usize;
    let allocator = RecordingGuestAllocator::new([committed_addr], Arc::clone(&events));

    let query = Arc::new(move |addr: usize| {
        if addr >= committed_addr && addr < committed_addr + 64 * 1024 {
            Some(GuestVirtualAllocation {
                allocation_base: committed_addr,
                allocation_size: 64 * 1024,
                region_base: committed_addr,
                region_size: 64 * 1024,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
        } else {
            None
        }
    });

    let dev_ptr = create_xbox_device_with_context(
        Arc::clone(&host_dyn),
        Some(Arc::clone(&allocator) as Arc<dyn GuestResourceAllocator>),
        Some(query),
    );
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let dvt = unsafe { &*dev.vtbl };

    // 1. Xbox slot-133 dual depth+UAV placed texture with both depth & stencil companions + staging.
    let slot133_raw = unsafe { *((dev.vtbl as *const _ as *const usize).add(133)) };
    let create_placed_x: CreatePlacedResourceXFn = unsafe { std::mem::transmute(slot133_raw) };
    let dual_va = 0x5000_0000u64;
    let dual_desc = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 8,
        height: 8,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let mut dual_res = std::ptr::null_mut();
    let hr = unsafe {
        create_placed_x(
            dev_ptr,
            dual_va as usize,
            (&dual_desc as *const D3D12_RESOURCE_DESC) as usize,
            D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE as usize,
            0,
            (&IID_ID3D12RESOURCE as *const GUID) as usize,
            (&mut dual_res as *mut *mut c_void) as usize,
            0,
            0,
            0,
            0,
        )
    };
    assert_eq!(hr, S_OK);
    let dual_state = Arc::clone(
        resource_obj(dual_res)
            .state
            .inner
            .dual_depth_uav
            .as_ref()
            .expect("dual_depth_uav state"),
    );
    let uav_heap = create_descriptor_heap(
        dev_ptr,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let depth_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R32_FLOAT,
        view_dimension: 4,
        first_element_or_mip: 0,
        num_elements_or_plane: 0,
        structure_byte_stride: 0,
    };
    let stencil_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_R8_UINT,
        view_dimension: 4,
        first_element_or_mip: 0,
        num_elements_or_plane: 1,
        structure_byte_stride: 0,
    };
    unsafe {
        (dvt.create_unordered_access_view)(
            dev_ptr,
            dual_res,
            std::ptr::null_mut(),
            &depth_uav,
            heap_cpu_handle(uav_heap, 0),
        );
        (dvt.create_unordered_access_view)(
            dev_ptr,
            dual_res,
            std::ptr::null_mut(),
            &stencil_uav,
            heap_cpu_handle(uav_heap, 1),
        );
    }
    let companions = dual_state.storage.lock().unwrap();
    let depth_companion_id = companions.depth.expect("depth companion").0;
    let stencil_companion_id = companions.stencil.expect("stencil companion").0;
    drop(companions);
    let staging_id = dual_state
        .ensure_staging_buffer(&*host_dyn, TextureAspect::Depth)
        .expect("staging buffer");

    // 2. Xbox committed color texture with GuestAllocation + XboxTextureGuestBacking upload.
    let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
    let color_desc = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: 16,
        height: 16,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut color_res = std::ptr::null_mut();
    let hr = unsafe {
        (dvt.create_committed_resource)(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &color_desc,
            D3D12_RESOURCE_STATE_COMMON,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut color_res,
        )
    };
    assert_eq!(hr, S_OK);
    let ResourceHandle::Texture {
        id: color_tex_id, ..
    } = resource_obj(color_res).state.inner.handle
    else {
        panic!("expected texture");
    };
    // Trigger Map/Unmap upload so XboxTextureGuestBacking has a submitted upload ticket.
    let rvt = unsafe { &*resource_obj(color_res).vtbl };
    let mut mapped_ptr = std::ptr::null_mut();
    assert_eq!(
        unsafe { (rvt.map)(color_res, 0, std::ptr::null(), &mut mapped_ptr) },
        S_OK
    );
    assert_eq!(mapped_ptr as usize, committed_addr);
    unsafe { (rvt.unmap)(color_res, 0, std::ptr::null()) };

    // Release both resources while the device is live.
    assert_eq!(unsafe { com_release(dual_res) }, 0);
    assert_eq!(unsafe { com_release(color_res) }, 0);
    assert_eq!(unsafe { com_release(uav_heap) }, 0);

    // Registries cleared immediately, zero mid-frame wait_idle/destroy/free.
    assert!(dev.state.texture_addrs.resolve(dual_va).is_none());
    assert!(
        dev.state
            .texture_addrs
            .resolve(committed_addr as u64)
            .is_none()
    );
    assert!(dev.state.dual_depth_uav_textures.read().unwrap().is_empty());
    assert_eq!(host.wait_idle_calls(), 0);
    assert!(host.destroyed_textures().is_empty());
    assert!(!host.destroyed_buffers().contains(&staging_id));
    assert!(allocator.frees().is_empty());
    assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 2);

    // Drop the device: single wait_idle destroys all textures, companions, staging buffer, and
    // frees guest allocation strictly after destroying its texture.
    events.lock().unwrap().clear();
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    assert_eq!(host.wait_idle_calls(), 1);

    let destroyed_tex = host.destroyed_textures();
    for expected in [
        dual_state.depth_id,
        depth_companion_id,
        stencil_companion_id,
        color_tex_id,
    ] {
        assert_eq!(
            destroyed_tex.iter().filter(|&&id| id == expected).count(),
            1,
            "texture {expected:?} must be destroyed exactly once"
        );
    }
    assert_eq!(
        host.destroyed_buffers()
            .iter()
            .filter(|&&id| id == staging_id)
            .count(),
        1,
        "dual-depth staging buffer must be destroyed exactly once"
    );
    assert_eq!(allocator.frees(), vec![committed_addr]);

    let log = events.lock().unwrap().clone();
    let wait_pos = log
        .iter()
        .position(|e| *e == LifecycleEvent::WaitIdle)
        .expect("wait_idle");
    let color_destroy_pos = log
        .iter()
        .position(|e| *e == LifecycleEvent::DestroyTexture(color_tex_id))
        .expect("color destroy_texture");
    let free_pos = log
        .iter()
        .position(|e| *e == LifecycleEvent::GuestFree(committed_addr))
        .expect("guest free");
    assert!(
        wait_pos < color_destroy_pos && color_destroy_pos < free_pos,
        "expected WaitIdle < DestroyTexture < GuestFree, log={log:?}"
    );
    drop(committed_backing);
}

#[test]
fn device_drop_wait_idle_failure_fails_closed_leaking_guest_alloc_and_preserving_textures() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let host = Arc::new(GantryBindlessValidationHost::new(Arc::clone(&events)));
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;

    let allocator =
        RecordingGuestAllocator::new([0x7100_0000usize, 0x7200_0000usize], Arc::clone(&events));
    let dev_ptr = create_xbox_device_with_context(
        Arc::clone(&host_dyn),
        Some(Arc::clone(&allocator) as Arc<dyn GuestResourceAllocator>),
        None,
    );
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let dvt = unsafe { &*dev.vtbl };

    let retired_tex = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
    );
    let surviving_tex = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
    );
    let rtv_heap = create_descriptor_heap(
        dev_ptr,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    );
    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    unsafe {
        (dvt.create_render_target_view)(
            dev_ptr,
            retired_tex,
            &rtv_desc,
            heap_cpu_handle(rtv_heap, 0),
        );
        assert_eq!(com_release(rtv_heap), 0);
        assert_eq!(com_release(retired_tex), 0);
    }
    assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 1);
    assert_eq!(dev.state.deferred_view_reaper.pending_count(), 1);

    // Inject wait_idle failure on DeviceState::drop.
    host.set_fail_wait_idle(true);
    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    assert_eq!(host.wait_idle_calls(), 1);
    assert!(
        host.destroyed_views().is_empty(),
        "failed wait_idle must not destroy views"
    );
    assert!(
        host.destroyed_textures().is_empty(),
        "failed wait_idle must not destroy textures"
    );
    assert!(
        allocator.frees().is_empty(),
        "failed wait_idle must leak guest allocation fail-closed"
    );

    // Dropping a surviving texture after a prior quiesce failure must also fail closed without
    // retrying wait_idle, destroying the texture, or freeing its guest allocation.
    assert_eq!(unsafe { com_release(surviving_tex) }, 0);
    assert_eq!(host.wait_idle_calls(), 1);
    assert!(host.destroyed_textures().is_empty());
    assert!(allocator.frees().is_empty());
}

#[test]
fn surviving_texture_dropped_after_device_quiesces_once_and_fails_closed_on_wait_error() {
    // Part A: Successful quiesce on DeviceState::drop, then surviving resource drops cleanly.
    {
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(GantryBindlessValidationHost::new(Arc::clone(&events)));
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let allocator =
            RecordingGuestAllocator::new([0x7300_0000usize, 0x7400_0000usize], Arc::clone(&events));
        let dev_ptr = create_xbox_device_with_context(
            Arc::clone(&host_dyn),
            Some(Arc::clone(&allocator) as Arc<dyn GuestResourceAllocator>),
            None,
        );
        let early_tex = create_committed_texture(
            dev_ptr,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let surviving_tex = create_committed_texture(
            dev_ptr,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let ResourceHandle::Texture { id: early_id, .. } =
            resource_obj(early_tex).state.inner.handle
        else {
            panic!("expected texture");
        };
        let ResourceHandle::Texture {
            id: surviving_id, ..
        } = resource_obj(surviving_tex).state.inner.handle
        else {
            panic!("expected texture");
        };

        assert_eq!(unsafe { com_release(early_tex) }, 0);
        assert!(host.destroyed_textures().is_empty());

        // Drop device while `surviving_tex` is still live.
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
        assert_eq!(host.wait_idle_calls(), 1);
        assert_eq!(host.destroyed_textures(), vec![early_id]);
        assert!(host.live_textures().contains(&surviving_id));
        assert_eq!(allocator.frees(), vec![0x7300_0000]);

        // Dropping `surviving_tex` after `DeviceState::drop` quiesces once, destroys once, and
        // frees its guest allocation strictly after destroying the texture.
        events.lock().unwrap().clear();
        assert_eq!(unsafe { com_release(surviving_tex) }, 0);
        assert_eq!(host.wait_idle_calls(), 2);
        assert_eq!(host.destroyed_textures(), vec![early_id, surviving_id]);
        assert!(host.live_textures().is_empty());
        assert_eq!(allocator.frees(), vec![0x7300_0000, 0x7400_0000]);

        let log = events.lock().unwrap().clone();
        assert_eq!(
            log,
            vec![
                LifecycleEvent::WaitIdle,
                LifecycleEvent::DestroyTexture(surviving_id),
                LifecycleEvent::GuestFree(0x7400_0000),
            ]
        );
    }

    // Part B: Device drops with 0 retired entries (0 wait_idle), then surviving resource drops
    // with wait_idle failing -> fails closed and suppresses further wait_idle on later drops.
    {
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(GantryBindlessValidationHost::new(Arc::clone(&events)));
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let allocator =
            RecordingGuestAllocator::new([0x7500_0000usize, 0x7600_0000usize], Arc::clone(&events));
        let dev_ptr = create_xbox_device_with_context(
            Arc::clone(&host_dyn),
            Some(Arc::clone(&allocator) as Arc<dyn GuestResourceAllocator>),
            None,
        );
        let surv1 = create_committed_texture(
            dev_ptr,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let surv2 = create_committed_texture(
            dev_ptr,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
        assert_eq!(host.wait_idle_calls(), 0);

        host.set_fail_wait_idle(true);
        assert_eq!(unsafe { com_release(surv1) }, 0);
        assert_eq!(host.wait_idle_calls(), 1);
        assert!(host.destroyed_textures().is_empty());
        assert!(allocator.frees().is_empty());

        assert_eq!(unsafe { com_release(surv2) }, 0);
        assert_eq!(host.wait_idle_calls(), 1);
        assert!(host.destroyed_textures().is_empty());
        assert!(allocator.frees().is_empty());
    }
}

#[test]
fn unexposed_qi_failure_destroys_texture_immediately_without_entering_reaper() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let host = Arc::new(GantryBindlessValidationHost::new(Arc::clone(&events)));
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let allocator = RecordingGuestAllocator::new([0x7700_0000usize], Arc::clone(&events));
    let dev_ptr = create_xbox_device_with_context(
        Arc::clone(&host_dyn),
        Some(Arc::clone(&allocator) as Arc<dyn GuestResourceAllocator>),
        None,
    );
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let dvt = unsafe { &*dev.vtbl };
    let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
    let desc = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        16,
        16,
        D3D12_RESOURCE_FLAG_NONE,
    );
    let mut out = std::ptr::null_mut();
    let hr = unsafe {
        (dvt.create_committed_resource)(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            std::ptr::null(),
            &IID_ID3D12HEAP,
            &mut out,
        )
    };
    assert_eq!(hr, E_NOINTERFACE);
    assert!(out.is_null());
    assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 0);
    assert_eq!(host.wait_idle_calls(), 0);
    assert_eq!(host.created_textures().len(), 1);
    assert_eq!(host.destroyed_textures().len(), 1);
    assert_eq!(allocator.frees(), vec![0x7700_0000]);

    assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    assert_eq!(host.wait_idle_calls(), 0);
}

#[test]
fn reaper_drain_after_quiesce_is_idempotent_and_fence_sentinel_paths_run_cleanly() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let host = Arc::new(GantryBindlessValidationHost::new(events));
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;

    let reaper = DeferredTextureReaper::new();
    assert_eq!(reaper.pending_count(), 0);
    reaper.drain_after_quiesce(&*host_dyn);
    assert_eq!(host.wait_idle_calls(), 0);

    // Exercise fence sentinel diagnostic call sites end-to-end without panics.
    let dev = create_device(Arc::clone(&host_dyn));
    let dev_ptr = dev.as_void_ptr();
    let dvt = unsafe { &*dev.vtbl };
    let queue = create_queue(dev_ptr);
    let mut fence_ptr = std::ptr::null_mut();
    assert_eq!(
        unsafe { (dvt.create_fence)(dev_ptr, 0, 0, &IID_ID3D12FENCE, &mut fence_ptr) },
        S_OK
    );
    let fvt = unsafe { &*fence_obj(fence_ptr).vtbl };
    let qvt = unsafe { &*queue_obj(queue).vtbl };

    // Null-this GetCompletedValue returns u64::MAX.
    assert_eq!(
        unsafe { (fvt.get_completed_value)(std::ptr::null_mut()) },
        u64::MAX
    );

    // Expose live mirror pointer, then exercise high-bit queue signal, u64::MAX CPU signal, and
    // drop while mirror_exposed == true.
    let mirror_ptr = unsafe { (fvt.get_completed_value_pointer)(fence_ptr) };
    assert!(!mirror_ptr.is_null());
    assert_eq!(unsafe { (qvt.signal)(queue, fence_ptr, 1u64 << 56) }, S_OK);
    assert_eq!(unsafe { (fvt.signal)(fence_ptr, u64::MAX) }, S_OK);
    assert_eq!(unsafe { (fvt.get_completed_value)(fence_ptr) }, u64::MAX);

    unsafe {
        assert_eq!(com_release(fence_ptr), 0);
        assert_eq!(com_release(queue), 0);
    }
    drop(dev);
    assert_eq!(host.created_views().len(), host.destroyed_views().len());
}

#[test]
fn live_threshold_drain_scrubs_bindless_descriptors_and_xbox_tokens_without_invalid_handle() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let host = Arc::new(GantryBindlessValidationHost::new(Arc::clone(&events)));
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let allocator = RecordingGuestAllocator::new(
        [0x8100_0000usize, 0x8200_0000usize, 0x8300_0000usize],
        Arc::clone(&events),
    );
    let dev_ptr = create_xbox_device_with_context(
        Arc::clone(&host_dyn),
        Some(Arc::clone(&allocator) as Arc<dyn GuestResourceAllocator>),
        None,
    );
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let dvt = unsafe { &*dev.vtbl };
    // Trigger automatic live reclaim once 2 retired textures accumulate.
    dev.state
        .deferred_texture_reaper
        .set_live_reclaim_watermarks(0, 2);

    let queue = create_queue(dev_ptr);
    let (alloc1, cl1) = create_allocator_and_list(dev_ptr);
    let (alloc2, cl2) = create_allocator_and_list(dev_ptr);
    let (rs, pso1, pso2) = create_bindless_compute_rs_and_psos(&host_dyn, dev_ptr, 4);

    let tex_a = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let tex_b = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let tex_c = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let ResourceHandle::Texture { id: id_a, .. } = resource_obj(tex_a).state.inner.handle else {
        panic!("expected texture");
    };
    let ResourceHandle::Texture { id: id_b, .. } = resource_obj(tex_b).state.inner.handle else {
        panic!("expected texture");
    };
    let ResourceHandle::Texture { id: id_c, .. } = resource_obj(tex_c).state.inner.handle else {
        panic!("expected texture");
    };

    let sv_heap = create_descriptor_heap(
        dev_ptr,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );
    let staging_heap = create_descriptor_heap(
        dev_ptr,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    );
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 0,
        num_elements_or_mips: 1,
        structure_byte_stride: 0,
    };
    unsafe {
        (dvt.create_shader_resource_view)(dev_ptr, tex_a, &srv_desc, heap_cpu_handle(sv_heap, 0));
        (dvt.create_shader_resource_view)(dev_ptr, tex_b, &srv_desc, heap_cpu_handle(sv_heap, 1));
        (dvt.create_shader_resource_view)(dev_ptr, tex_c, &srv_desc, heap_cpu_handle(sv_heap, 2));
        (dvt.create_shader_resource_view)(
            dev_ptr,
            tex_a,
            &srv_desc,
            heap_cpu_handle(staging_heap, 0),
        );
    }

    // Snapshot the raw 32-byte Xbox CPU descriptor token for `tex_a` before reclamation, and also
    // raw-copy it into `sv_heap[3]` like an Xbox title doing CPU memcpy into a bindless heap.
    let saved_raw_token: [u64; 4] =
        unsafe { std::ptr::read(heap_cpu_handle(staging_heap, 0).ptr as *const [u64; 4]) };
    assert_ne!(saved_raw_token[0], 0, "Xbox SRV must emit opaque token");
    unsafe {
        std::ptr::write(
            heap_cpu_handle(sv_heap, 3).ptr as *mut [u64; 4],
            saved_raw_token,
        );
    }

    // Open `cl1` and bind the 4-slot bindless range covering `tex_a`, `tex_b`, `tex_c`, and the
    // raw-copied `tex_a` token in slot 3.
    let cvt1 = console_vtbl(cl1);
    let heaps = [sv_heap];
    unsafe {
        (cvt1.set_descriptor_heaps)(cl1, 1, heaps.as_ptr());
        (cvt1.set_compute_root_signature)(cl1, rs);
        (cvt1.set_compute_root_descriptor_table)(cl1, 0, heap_gpu_handle(sv_heap, 0));
        (cvt1.set_pipeline_state)(cl1, pso1);
        (cvt1.dispatch)(cl1, 1, 1, 1);
    }
    assert!(
        !host.used_ranges_by_list.lock().unwrap().is_empty(),
        "the table did not reach the host"
    );

    // Release `tex_a`: below count watermark (1 < 2), so no live drain yet.
    assert_eq!(unsafe { com_release(tex_a) }, 0);
    assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 1);
    assert!(dev.state.deferred_texture_reaper.pending_bytes() > 0);
    assert_eq!(host.wait_idle_calls(), 0);
    assert!(host.destroyed_textures().is_empty());
    assert!(allocator.frees().is_empty());

    // Release `tex_b`: hits count watermark (2 >= 2), but open `cl1` pins its recording epoch so
    // live reclamation temporarily defers instead of poisoning `cl1` with `InvalidHandle`.
    assert_eq!(unsafe { com_release(tex_b) }, 0);
    assert_eq!(host.wait_idle_calls(), 0);
    assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 2);
    assert!(dev.state.deferred_texture_reaper.pending_bytes() > 0);
    assert!(host.destroyed_textures().is_empty());
    assert!(allocator.frees().is_empty());

    // Already-open `cl1` continues and closes cleanly; still pinned while closed-unsubmitted.
    unsafe {
        (cvt1.set_pipeline_state)(cl1, pso2);
        (cvt1.dispatch)(cl1, 2, 1, 1);
        assert_eq!((cvt1.close)(cl1), S_OK);
    }
    assert_eq!(cmdlist_obj(cl1).state.last_recorded_error_op(), None);
    assert_eq!(cmdlist_obj(cl1).state.last_recorded_error_reason(), None);
    assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 2);
    assert!(host.destroyed_textures().is_empty());

    // Submitting `cl1` (which completes immediately on MockHost) releases its epoch pin and
    // triggers deferred scrub + destruction of `tex_a` and `tex_b` with zero `wait_idle()` calls.
    let qvt = unsafe { &*queue_obj(queue).vtbl };
    let lists1 = [cl1];
    unsafe {
        (qvt.execute_command_lists)(queue, 1, lists1.as_ptr());
    }
    assert_eq!(host.wait_idle_calls(), 0);
    assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 0);
    assert_eq!(dev.state.deferred_texture_reaper.pending_bytes(), 0);
    let destroyed_now = host.destroyed_textures();
    assert!(destroyed_now.contains(&id_a));
    assert!(destroyed_now.contains(&id_b));
    assert!(!destroyed_now.contains(&id_c));
    assert_eq!(allocator.frees(), vec![0x8100_0000, 0x8200_0000]);

    // Simulate a guest re-copying the stale saved raw Xbox token of destroyed `tex_a` into
    // `sv_heap[3]` after live reclamation; token invalidation must prevent re-materialization!
    unsafe {
        std::ptr::write(
            heap_cpu_handle(sv_heap, 3).ptr as *mut [u64; 4],
            saved_raw_token,
        );
    }

    // A brand-new command list `cl2` binding the same bindless range (including stale raw token in
    // slot 3) must ALSO record, close, and submit cleanly with zero `InvalidHandle`.
    let cvt2 = console_vtbl(cl2);
    // `cl1`'s entry is still in the map, so only a new one shows that `cl2`'s table arrived.
    let lists_with_ranges = || -> HashSet<CommandListId> {
        let used = host.used_ranges_by_list.lock().unwrap();
        let non_empty = used.iter().filter(|(_, ranges)| !ranges.is_empty());
        non_empty.map(|(list, _)| *list).collect()
    };
    let before_cl2 = lists_with_ranges();
    unsafe {
        (cvt2.set_descriptor_heaps)(cl2, 1, heaps.as_ptr());
        (cvt2.set_compute_root_signature)(cl2, rs);
        (cvt2.set_compute_root_descriptor_table)(cl2, 0, heap_gpu_handle(sv_heap, 0));
        (cvt2.set_pipeline_state)(cl2, pso2);
        (cvt2.dispatch)(cl2, 3, 1, 1);
        assert_eq!((cvt2.close)(cl2), S_OK);
    }
    assert_eq!(cmdlist_obj(cl2).state.last_recorded_error_op(), None);
    assert!(
        lists_with_ranges().difference(&before_cl2).next().is_some(),
        "the second list's table did not reach the host"
    );

    let lists2 = [cl2];
    unsafe {
        (qvt.execute_command_lists)(queue, 1, lists2.as_ptr());
    }
    assert_eq!(host.dispatches_recorded().len(), 3);

    // Verify `drain_live` kept the reaper OPEN: releasing `tex_c` retires it (1 < 2) with zero
    // mid-frame `wait_idle()` until `DeviceState::drop`.
    assert_eq!(unsafe { com_release(tex_c) }, 0);
    assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 1);
    assert_eq!(host.wait_idle_calls(), 0);
    assert!(!host.destroyed_textures().contains(&id_c));

    unsafe {
        assert_eq!(com_release(cl1), 0);
        assert_eq!(com_release(cl2), 0);
        assert_eq!(com_release(alloc1), 0);
        assert_eq!(com_release(alloc2), 0);
        assert_eq!(com_release(queue), 0);
        assert_eq!(com_release(pso1), 0);
        assert_eq!(com_release(pso2), 0);
        assert_eq!(com_release(rs), 0);
        assert_eq!(com_release(sv_heap), 0);
        assert_eq!(com_release(staging_heap), 0);
        assert_eq!(com_release(dev_ptr), 0);
    }
    assert_eq!(host.wait_idle_calls(), 1);
    assert!(host.destroyed_textures().contains(&id_c));
    assert_eq!(
        allocator.frees(),
        vec![0x8100_0000, 0x8200_0000, 0x8300_0000]
    );
    assert!(host.live_textures().is_empty());
}

struct PoolLimitedGuestAllocator {
    free_slots: Mutex<Vec<usize>>,
    live_slots: Mutex<HashSet<usize>>,
    alloc_calls: AtomicUsize,
    free_calls: AtomicUsize,
}

impl PoolLimitedGuestAllocator {
    fn new(slots: impl IntoIterator<Item = usize>) -> Arc<Self> {
        let mut v: Vec<usize> = slots.into_iter().collect();
        v.reverse();
        Arc::new(Self {
            free_slots: Mutex::new(v),
            live_slots: Mutex::new(HashSet::new()),
            alloc_calls: AtomicUsize::new(0),
            free_calls: AtomicUsize::new(0),
        })
    }
}

impl GuestResourceAllocator for PoolLimitedGuestAllocator {
    fn allocate(&self, _size: usize, _attributes: u64) -> GuestAllocationOutcome {
        self.alloc_calls.fetch_add(1, Ordering::AcqRel);
        let Some(addr) = self.free_slots.lock().unwrap().pop() else {
            return GuestAllocationOutcome::Failed;
        };
        assert!(self.live_slots.lock().unwrap().insert(addr));
        GuestAllocationOutcome::Allocated(addr)
    }

    fn free(&self, address: usize, _attributes: u64) {
        self.free_calls.fetch_add(1, Ordering::AcqRel);
        assert!(self.live_slots.lock().unwrap().remove(&address));
        self.free_slots.lock().unwrap().push(address);
    }
}

#[test]
fn committed_create_retries_after_drain_live_on_guest_allocator_oom() {
    use nyxia_d3d12::com::E_OUTOFMEMORY;

    let events = Arc::new(Mutex::new(Vec::new()));
    let host = Arc::new(GantryBindlessValidationHost::new(events));
    let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let pool = PoolLimitedGuestAllocator::new([0x9100_0000usize, 0x9200_0000usize]);

    let dev_ptr = create_xbox_device_with_context(
        Arc::clone(&host_dyn),
        Some(Arc::clone(&pool) as Arc<dyn GuestResourceAllocator>),
        None,
    );
    let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
    let dvt = unsafe { &*dev.vtbl };

    let queue = create_queue(dev_ptr);
    let (alloc, cl) = create_allocator_and_list(dev_ptr);
    let (rs, pso1, pso2) = create_bindless_compute_rs_and_psos(&host_dyn, dev_ptr, 2);
    let sv_heap = create_descriptor_heap(
        dev_ptr,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    );

    // Fill both pool slots with T1 and T2 and bind their SRVs in an open bindless command list.
    let t1 = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let t2 = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 0,
        num_elements_or_mips: 1,
        structure_byte_stride: 0,
    };
    unsafe {
        (dvt.create_shader_resource_view)(dev_ptr, t1, &srv_desc, heap_cpu_handle(sv_heap, 0));
        (dvt.create_shader_resource_view)(dev_ptr, t2, &srv_desc, heap_cpu_handle(sv_heap, 1));
    }
    let cvt = console_vtbl(cl);
    let heaps = [sv_heap];
    unsafe {
        (cvt.set_descriptor_heaps)(cl, 1, heaps.as_ptr());
        (cvt.set_compute_root_signature)(cl, rs);
        (cvt.set_compute_root_descriptor_table)(cl, 0, heap_gpu_handle(sv_heap, 0));
        (cvt.set_pipeline_state)(cl, pso1);
        (cvt.dispatch)(cl, 1, 1, 1);
    }
    assert!(
        !host.used_ranges_by_list.lock().unwrap().is_empty(),
        "the table did not reach the host"
    );

    // Release T1: below the 256 MiB / 512 default watermark, so T1's guest VA is still retired.
    assert_eq!(unsafe { com_release(t1) }, 0);
    assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 1);
    assert_eq!(pool.free_calls.load(Ordering::Acquire), 0);

    // While open `cl` pins its recording epoch, `drain_live_for_oom` must skip T1 rather than
    // destroying it out from under the active command list. Creating T3 therefore returns
    // E_OUTOFMEMORY without poisoning `cl` or issuing `wait_idle()`.
    let hp_oom = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
    let tdesc_oom = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        16,
        16,
        D3D12_RESOURCE_FLAG_NONE,
    );
    let mut t3_pinned = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource)(
                dev_ptr,
                &hp_oom,
                D3D12_HEAP_FLAG_NONE,
                &tdesc_oom,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut t3_pinned,
            )
        },
        E_OUTOFMEMORY
    );
    assert!(t3_pinned.is_null());
    assert_eq!(host.wait_idle_calls(), 0);
    assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 1);
    assert_eq!(pool.free_calls.load(Ordering::Acquire), 0);

    // Open bindless command list `cl` stays 100% valid, closes cleanly, and submitting it
    // completes on the queue so T1 is reclaimed cleanly without `wait_idle()`.
    unsafe {
        (cvt.set_pipeline_state)(cl, pso2);
        (cvt.dispatch)(cl, 2, 1, 1);
        assert_eq!((cvt.close)(cl), S_OK);
    }
    assert_eq!(cmdlist_obj(cl).state.last_recorded_error_op(), None);
    let qvt = unsafe { &*queue_obj(queue).vtbl };
    let lists = [cl];
    unsafe {
        (qvt.execute_command_lists)(queue, 1, lists.as_ptr());
    }
    assert_eq!(host.dispatches_recorded().len(), 2);
    assert_eq!(host.wait_idle_calls(), 0);
    assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 0);
    assert_eq!(pool.free_calls.load(Ordering::Acquire), 1);

    // With T1 reclaimed and no open command list pinning it, creating T3 now succeeds!
    let t3 = create_committed_texture(
        dev_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COMMON,
    );

    // Release T2, then create a committed buffer B1: buffer path also drains retired textures on
    // guest-allocator OOM and succeeds on retry.
    assert_eq!(unsafe { com_release(t2) }, 0);
    assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 1);
    let hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
    let bdesc = D3D12_RESOURCE_DESC::buffer(4096, D3D12_RESOURCE_FLAG_NONE);
    let mut b1 = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource)(
                dev_ptr,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &bdesc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut b1,
            )
        },
        S_OK
    );
    assert!(!b1.is_null());
    assert_eq!(host.wait_idle_calls(), 0);
    assert_eq!(pool.free_calls.load(Ordering::Acquire), 2);

    // With both pool slots genuinely LIVE (pending_count == 0), creating T4 returns E_OUTOFMEMORY
    // without issuing a redundant wait_idle().
    let tdesc = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        16,
        16,
        D3D12_RESOURCE_FLAG_NONE,
    );
    let mut t4 = std::ptr::null_mut();
    let hr = unsafe {
        (dvt.create_committed_resource)(
            dev_ptr,
            &hp,
            D3D12_HEAP_FLAG_NONE,
            &tdesc,
            D3D12_RESOURCE_STATE_COMMON,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut t4,
        )
    };
    assert_eq!(hr, E_OUTOFMEMORY);
    assert!(t4.is_null());
    assert_eq!(host.wait_idle_calls(), 0);

    unsafe {
        assert_eq!(com_release(cl), 0);
        assert_eq!(com_release(alloc), 0);
        assert_eq!(com_release(queue), 0);
        assert_eq!(com_release(pso1), 0);
        assert_eq!(com_release(pso2), 0);
        assert_eq!(com_release(rs), 0);
        assert_eq!(com_release(sv_heap), 0);
        assert_eq!(com_release(b1), 0);
        assert_eq!(com_release(t3), 0);
        assert_eq!(com_release(dev_ptr), 0);
    }
    assert!(pool.live_slots.lock().unwrap().is_empty());
    assert!(host.live_textures().is_empty());
}

#[test]
fn live_byte_watermark_reclaims_and_live_wait_idle_failure_fails_closed() {
    // Part A: Byte watermark alone triggers automatic live reclaim.
    {
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(GantryBindlessValidationHost::new(events));
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let dev = create_device(Arc::clone(&host_dyn));
        let dev_ptr = dev.as_void_ptr();
        // 16x16 RGBA8 = 1024 bytes; set byte watermark to 1024 with count axis disabled (0).
        dev.state
            .deferred_texture_reaper
            .set_live_reclaim_watermarks(1024, 0);

        let tex = create_committed_texture(
            dev_ptr,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        assert_eq!(unsafe { com_release(tex) }, 0);
        assert_eq!(host.wait_idle_calls(), 0);
        assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 0);
        assert_eq!(dev.state.deferred_texture_reaper.pending_bytes(), 0);
        assert_eq!(host.destroyed_textures().len(), 1);
        drop(dev);
        assert_eq!(host.wait_idle_calls(), 0);
    }

    // Part B: `drain_live` wait_idle failure fails closed, leaks guest alloc, and suppresses retries.
    {
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(GantryBindlessValidationHost::new(Arc::clone(&events)));
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let allocator =
            RecordingGuestAllocator::new([0x9300_0000usize, 0x9400_0000usize], Arc::clone(&events));
        let dev_ptr = create_xbox_device_with_context(
            Arc::clone(&host_dyn),
            Some(Arc::clone(&allocator) as Arc<dyn GuestResourceAllocator>),
            None,
        );
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let t1 = create_committed_texture(
            dev_ptr,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let t2 = create_committed_texture(
            dev_ptr,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        // Verify standalone (no-timeline) `drain_live` fails closed on `wait_idle` error.
        let standalone_reaper = nyxia_d3d12::resource::DeferredTextureReaper::new();
        assert_eq!(unsafe { com_release(t1) }, 0);
        assert_eq!(dev.state.deferred_texture_reaper.pending_count(), 1);

        host.set_fail_wait_idle(true);
        assert_eq!(standalone_reaper.drain_live(&*host_dyn), 0);
        assert_eq!(dev.state.deferred_texture_reaper.drain_live(&*host_dyn), 1);
        assert_eq!(host.wait_idle_calls(), 0);
        assert_eq!(host.destroyed_textures().len(), 1);
        assert_eq!(allocator.frees(), vec![0x9300_0000usize]);

        // Device teardown with failing `wait_idle` still fails closed for surviving `t2`.
        assert_eq!(unsafe { com_release(t2) }, 0);
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
        assert_eq!(host.wait_idle_calls(), 1);
        assert_eq!(host.destroyed_textures().len(), 1);
        assert_eq!(allocator.frees(), vec![0x9300_0000usize]);
    }
}
