//! Unit tests for `resource`.

mod batch_lifetime_tests;
mod dstorage_notify_tests;
mod reference_upload_tests;
mod sparse_tiled_tests;
mod staging_submit_tests;
mod subresource_and_depth_tests;
mod timeline_poll_tests;
mod upload_bucket_tests;
mod upload_tests;
mod xbox_texture_tests;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use gantry_host_api::command::{
    Barrier, BarrierTarget, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable,
    DispatchArgs, DrawArgs, DrawIndexedArgs, Extent3, IndexBufferView, RenderPassDesc,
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
    BufferDesc, BufferUsage, GpuAddress, MappedRange, MemoryClass, MemoryHeapDesc,
    ResourceState as GpuResourceState, TextureAspect, TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
    GraphicsPipelineId, HeapId, HostGpu, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};

use super::*;
use crate::com::ComPtr;
use crate::exports::{DirtyPagePoll, VirtualAllocationQueryCallback, WatchedBufferMemory};
use crate::types::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, DXGI_FORMAT,
    DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};

#[derive(Default)]
struct RecordingState {
    map_calls: Vec<(BufferId, u64, u64)>,
    events: Vec<&'static str>,
    fail_buffers: HashSet<BufferId>,
    captured_copies: Vec<(BufferTextureCopy, Vec<u8>)>,
    created_buffers: Vec<BufferId>,
    destroyed_buffers: Vec<BufferId>,
    destroyed_textures: Vec<TextureId>,
    destroyed_fences: Vec<FenceId>,
    barriers: Vec<Barrier>,
    submit_count: usize,
    wait_idle_calls: usize,
    wait_fence_calls: Vec<(FenceId, u64)>,
    override_fence_value: Option<u64>,
    fail_wait_fence: bool,
    fail_next_create_buffer: bool,
    /// No buffer can be made until this is cleared.
    out_of_memory: bool,
    /// Every new command list is refused with this while it is set.
    list_error: Option<GpuError>,
    fail_next_map: bool,
    fail_next_submit: bool,
    /// The lists and the signal value of every submission, in the order they arrived.
    submit_log: Vec<(Vec<CommandListId>, Option<u64>)>,
    /// The list and the texture of every copy from a buffer into a texture.
    texture_copies: Vec<(CommandListId, TextureId)>,
    /// While a test holds this, a submission that arrived does not return.
    submit_hold: Option<Arc<Mutex<()>>>,
    /// Per-command-list textures referenced since `begin_command_list` so `submit` refuses any
    /// destroyed texture with `GpuError::InvalidHandle`, matching `VkHost`.
    list_textures: HashMap<CommandListId, Vec<TextureId>>,
    /// Per-command-list buffers referenced since `begin_command_list` so `submit` refuses any
    /// destroyed buffer with `GpuError::InvalidHandle`, matching `VkHost`.
    list_buffers: HashMap<CommandListId, Vec<BufferId>>,
    /// One-shot hook fired outside locks right before `inner.map_buffer`.
    on_next_map: Option<Arc<dyn Fn(BufferId) + Send + Sync>>,
    /// One-shot hook fired outside locks right after `copy_buffer_to_texture` records.
    on_next_copy_buffer_to_texture: Option<Arc<dyn Fn(CommandListId, TextureId) + Send + Sync>>,
    /// One-shot hook fired outside locks at the start of `submit`, before handle liveness checks.
    on_next_submit: Option<Arc<dyn Fn(&[CommandListId]) + Send + Sync>>,
    /// Every `FenceId` passed to `HostGpu::fence_value` in call order.
    fence_value_calls: Vec<FenceId>,
    /// Per-fence `fence_value` overrides (taking precedence over `override_fence_value`).
    fence_overrides: HashMap<FenceId, u64>,
    /// Fences for which `fence_value` returns `Err(GpuError::DeviceLost)`.
    fail_fence_value: HashSet<FenceId>,
    /// Optional hook invoked inside `fence_value` outside `RecordingState`'s lock.
    on_fence_value: Option<Arc<dyn Fn(FenceId) + Send + Sync>>,
}

struct RecordingHost {
    inner: MockHost,
    state: Arc<Mutex<RecordingState>>,
}

impl RecordingHost {
    fn new(events: Arc<Mutex<Vec<&'static str>>>) -> (Arc<Self>, Arc<Mutex<RecordingState>>) {
        let state = Arc::new(Mutex::new(RecordingState::default()));
        let host = Arc::new(Self {
            inner: MockHost::new(),
            state: Arc::clone(&state),
        });
        let _ = events;
        (host, state)
    }

    fn with_shared_state(state: Arc<Mutex<RecordingState>>) -> Arc<Self> {
        Arc::new(Self {
            inner: MockHost::new(),
            state,
        })
    }
}

impl HostGpu for RecordingHost {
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
        {
            let mut st = self.state.lock().unwrap();
            if st.out_of_memory {
                return Err(GpuError::OutOfMemory);
            }
            if st.fail_next_create_buffer {
                st.fail_next_create_buffer = false;
                return Err(GpuError::OutOfMemory);
            }
        }
        let id = self.inner.create_buffer(desc)?;
        self.state.lock().unwrap().created_buffers.push(id);
        Ok(id)
    }
    fn destroy_buffer(&self, buffer: BufferId) {
        self.state.lock().unwrap().destroyed_buffers.push(buffer);
        self.inner.destroy_buffer(buffer);
    }
    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(buffer)
    }
    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        self.inner.buffer_address(buffer)
    }
    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        let hook = {
            let mut st = self.state.lock().unwrap();
            st.map_calls.push((buffer, offset, size));
            st.events.push("host_map");
            if st.fail_next_map {
                st.fail_next_map = false;
                return Err(GpuError::DeviceLost);
            }
            if st.fail_buffers.contains(&buffer) {
                return Err(GpuError::DeviceLost);
            }
            st.on_next_map.take()
        };
        if let Some(hook) = hook {
            hook(buffer);
        }
        self.inner.map_buffer(buffer, offset, size)
    }
    fn unmap_buffer(&self, range: MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, texture: TextureId) {
        self.state.lock().unwrap().destroyed_textures.push(texture);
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
        if let Some(error) = self.state.lock().unwrap().list_error {
            return Err(error);
        }
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, list: CommandListId) {
        {
            let mut st = self.state.lock().unwrap();
            st.list_textures.remove(&list);
            st.list_buffers.remove(&list);
        }
        self.inner.destroy_command_list(list);
    }
    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(list)?;
        let mut st = self.state.lock().unwrap();
        st.list_textures.remove(&list);
        st.list_buffers.remove(&list);
        Ok(())
    }
    fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(list)
    }
    fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
        if let Some(error) = self.state.lock().unwrap().list_error {
            return Err(error);
        }
        self.inner.reset_command_list(list)?;
        let mut st = self.state.lock().unwrap();
        st.list_textures.remove(&list);
        st.list_buffers.remove(&list);
        Ok(())
    }
    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        {
            let mut st = self.state.lock().unwrap();
            st.barriers.extend_from_slice(barriers);
            for b in barriers {
                if let BarrierTarget::Texture { texture, .. } = b.target {
                    st.list_textures.entry(list).or_default().push(texture);
                } else if let BarrierTarget::Buffer(buffer) = b.target {
                    st.list_buffers.entry(list).or_default().push(buffer);
                }
            }
        }
        self.inner.barriers(list, barriers)
    }
    fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
        self.inner.copy_buffer(list, copy)?;
        let mut st = self.state.lock().unwrap();
        let bufs = st.list_buffers.entry(list).or_default();
        bufs.push(copy.src.buffer);
        bufs.push(copy.dst_buffer);
        Ok(())
    }
    fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        self.inner.copy_texture(list, copy)?;
        let mut st = self.state.lock().unwrap();
        let texs = st.list_textures.entry(list).or_default();
        texs.push(copy.src.texture);
        texs.push(copy.dst.texture);
        Ok(())
    }
    fn copy_buffer_to_texture(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        let sz = self.inner.buffer_desc(copy.buffer)?.size;
        let mut data = vec![0u8; sz as usize];
        let mut mapped = self.inner.map_buffer(copy.buffer, 0, sz)?;
        mapped.read(0, &mut data)?;
        self.inner.unmap_buffer(mapped);
        self.inner.copy_buffer_to_texture(list, copy)?;
        let hook = {
            let mut st = self.state.lock().unwrap();
            st.texture_copies.push((list, copy.texture.texture));
            st.captured_copies.push((*copy, data));
            st.list_textures
                .entry(list)
                .or_default()
                .push(copy.texture.texture);
            st.list_buffers.entry(list).or_default().push(copy.buffer);
            st.on_next_copy_buffer_to_texture.take()
        };
        if let Some(hook) = hook {
            hook(list, copy.texture.texture);
        }
        Ok(())
    }
    fn copy_texture_to_buffer(
        &self,
        list: CommandListId,
        copy: &BufferTextureCopy,
    ) -> GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)?;
        let mut st = self.state.lock().unwrap();
        st.list_textures
            .entry(list)
            .or_default()
            .push(copy.texture.texture);
        st.list_buffers.entry(list).or_default().push(copy.buffer);
        Ok(())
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
        self.state.lock().unwrap().destroyed_fences.push(fence);
        self.inner.destroy_fence(fence);
    }
    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        let (override_val, fail, hook) = {
            let mut st = self.state.lock().unwrap();
            st.fence_value_calls.push(fence);
            let fail = st.fail_fence_value.contains(&fence);
            let val = st
                .fence_overrides
                .get(&fence)
                .copied()
                .or(st.override_fence_value);
            let hook = st.on_fence_value.clone();
            (val, fail, hook)
        };
        if let Some(hook) = hook {
            hook(fence);
        }
        if fail {
            return Err(GpuError::DeviceLost);
        }
        if let Some(val) = override_val {
            return Ok(val);
        }
        self.inner.fence_value(fence)
    }
    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        let (hook, hold, used_textures, used_buffers) = {
            let mut st = self.state.lock().unwrap();
            st.submit_count += 1;
            st.submit_log.push((
                desc.command_lists.to_vec(),
                desc.signal.map(|signal| signal.value),
            ));
            if st.fail_next_submit {
                st.fail_next_submit = false;
                return Err(GpuError::DeviceLost);
            }
            let mut textures = Vec::new();
            let mut buffers = Vec::new();
            for &cl in desc.command_lists {
                if let Some(ts) = st.list_textures.get(&cl) {
                    textures.extend_from_slice(ts);
                }
                if let Some(bs) = st.list_buffers.get(&cl) {
                    buffers.extend_from_slice(bs);
                }
            }
            (
                st.on_next_submit.take(),
                st.submit_hold.clone(),
                textures,
                buffers,
            )
        };
        if let Some(hook) = hook {
            hook(desc.command_lists);
        }
        if let Some(hold) = hold {
            drop(hold.lock().unwrap_or_else(|p| p.into_inner()));
        }
        for tex in used_textures {
            self.inner.texture_desc(tex)?;
        }
        for buf in used_buffers {
            self.inner.buffer_desc(buf)?;
        }
        self.inner.submit(desc)
    }
    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        let mut st = self.state.lock().unwrap();
        st.wait_fence_calls.push((fence, value));
        if st.fail_wait_fence {
            return Err(GpuError::DeviceLost);
        }
        drop(st);
        self.inner.wait_fence(fence, value, timeout_ns)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.state.lock().unwrap().wait_idle_calls += 1;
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
    fn create_reserved_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_reserved_buffer(desc)
    }
    fn create_reserved_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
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
        desc: &TextureDesc,
    ) -> GpuResult<TextureId> {
        self.inner.create_placed_texture(heap, offset, desc)
    }
}

struct MockWatchedState {
    next_dirty_pages: Vec<usize>,
    overflow: bool,
    reset_calls: usize,
    poll_calls: Vec<bool>,
}

struct MockWatchedMemory {
    data: Box<[u8]>,
    page_size: usize,
    mock_state: Arc<Mutex<MockWatchedState>>,
    host_state: Arc<Mutex<RecordingState>>,
}

impl WatchedBufferMemory for MockWatchedMemory {
    fn base_addr(&self) -> usize {
        self.data.as_ptr() as usize
    }
    fn capacity(&self) -> usize {
        self.data.len()
    }
    fn page_size(&self) -> usize {
        self.page_size
    }
    fn poll_dirty_pages(&self, reset: bool) -> DirtyPagePoll {
        self.host_state.lock().unwrap().events.push("poll_reset");
        let mut st = self.mock_state.lock().unwrap();
        st.poll_calls.push(reset);
        if st.overflow {
            return DirtyPagePoll::Overflow;
        }
        let pages: Vec<usize> = st
            .next_dirty_pages
            .drain(..)
            .map(|p| self.base_addr() + p * self.page_size)
            .collect();
        DirtyPagePoll::Pages(pages)
    }
    fn reset_dirty_pages(&self) {
        self.host_state.lock().unwrap().events.push("reset_only");
        self.mock_state.lock().unwrap().reset_calls += 1;
    }
}

struct MockDirtyTracker {
    page_size: usize,
    allocations: Mutex<Vec<usize>>,
    mock_state: Arc<Mutex<MockWatchedState>>,
    host_state: Arc<Mutex<RecordingState>>,
}

impl DirtyPageTracker for MockDirtyTracker {
    fn allocate_watched(&self, min_size: usize) -> Option<Box<dyn WatchedBufferMemory>> {
        self.allocations.lock().unwrap().push(min_size);
        Some(Box::new(MockWatchedMemory {
            data: vec![0u8; min_size].into_boxed_slice(),
            page_size: self.page_size,
            mock_state: Arc::clone(&self.mock_state),
            host_state: Arc::clone(&self.host_state),
        }))
    }
}

fn make_upload_buffer(
    host: Arc<dyn HostGpu>,
    tracker: &UploadTracker,
    size: u64,
) -> (ComPtr<ID3D12Resource>, BufferId) {
    let buf_desc = BufferDesc::new(
        size,
        BufferUsage {
            constant: true,
            ..BufferUsage::default()
        },
    )
    .in_memory(MemoryClass::Upload)
    .starting_in(GpuResourceState::Common);
    let buf_id = host.create_buffer(&buf_desc).unwrap();
    let rd = D3D12_RESOURCE_DESC {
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
        flags: 0,
    };
    let res = new_resource(
        host,
        ResourceHandle::Buffer(buf_id),
        rd,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        0x1000,
        tracker,
    );
    (res, buf_id)
}

fn read_host_bytes(host: &RecordingHost, buf_id: BufferId, offset: u64, len: usize) -> Vec<u8> {
    let mut mapped = host.inner.map_buffer(buf_id, offset, len as u64).unwrap();
    let mut out = vec![0u8; len];
    mapped.read(0, &mut out).unwrap();
    host.inner.unmap_buffer(mapped);
    out
}

fn make_guest_va_sync_query(
    base: usize,
    size: usize,
    readable: Arc<AtomicBool>,
) -> VirtualAllocationQueryCallback {
    Arc::new(move |addr: usize| {
        if !readable.load(Ordering::Acquire) {
            return None;
        }
        let end = base.checked_add(size)?;
        if addr < base || addr >= end {
            return None;
        }
        Some(crate::exports::GuestVirtualAllocation {
            allocation_base: base,
            allocation_size: size,
            region_base: base,
            region_size: size,
            committed: true,
            protection: 0x04, // PAGE_READWRITE
            is_physical: false,
        })
    })
}

fn make_guest_va_sync_buffer(
    host: Arc<dyn HostGpu>,
    tracker: &UploadTracker,
    gpu_addr: u64,
    size: usize,
    sync: GuestVaSync,
) -> (ComPtr<ID3D12Resource>, BufferId) {
    let buf_desc = BufferDesc::new(
        size as u64,
        BufferUsage {
            constant: true,
            ..BufferUsage::default()
        },
    )
    .in_memory(MemoryClass::Upload)
    .starting_in(GpuResourceState::Common);
    let buf_id = host.create_buffer(&buf_desc).unwrap();
    let rd = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: size as u64,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_UNKNOWN,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: 0,
    };
    let res = new_resource_with_guest_va_sync(
        host,
        ResourceHandle::Buffer(buf_id),
        rd,
        D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Upload,
        gpu_addr,
        tracker,
        sync,
    );
    (res, buf_id)
}

fn readable_query_for(base: usize, len: usize) -> VirtualAllocationQueryCallback {
    Arc::new(move |addr| {
        if addr >= base && addr < base + len {
            Some(crate::exports::GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: len,
                region_base: base,
                region_size: len,
                committed: true,
                protection: 0x04, // PAGE_READWRITE
                is_physical: false,
            })
        } else {
            None
        }
    })
}

fn make_tex_desc(
    width: u64,
    height: u32,
    depth_or_array: u16,
    mip_levels: u16,
    format: DXGI_FORMAT,
    layout: u32,
) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        dimension: crate::types::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width,
        height,
        depth_or_array_size: depth_or_array,
        mip_levels,
        format,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout,
        flags: 0,
    }
}

fn make_placed_xbox_tex(
    host: Arc<dyn HostGpu>,
    tracker: &UploadTracker,
    guest: &[u8],
    rd: D3D12_RESOURCE_DESC,
    host_format: Format,
    initial_state: GpuResourceState,
) -> (ComPtr<ID3D12Resource>, TextureId) {
    let layout = compute_xbox_texture_layout(&rd).expect("valid layout");
    assert!(guest.len() >= layout.total_size);
    let tex_id = host
        .create_texture(
            &TextureDesc::texture_2d(
                rd.width as u32,
                rd.height,
                host_format,
                TextureUsage {
                    sampled: true,
                    copy_dest: true,
                    ..TextureUsage::NONE
                },
            )
            .with_layers(u32::from(rd.depth_or_array_size).max(1))
            .with_mips(layout.mip_levels)
            .starting_in(initial_state),
        )
        .unwrap();
    let query = readable_query_for(guest.as_ptr() as usize, guest.len());
    let backing = Arc::new(XboxTextureGuestBacking::new(
        guest.as_ptr() as usize,
        layout,
        query,
        rd.format,
        host_format,
        tex_id,
        initial_state,
    ));
    let res = new_resource_with_xbox_texture_backing(
        host,
        ResourceHandle::Texture {
            id: tex_id,
            format: host_format,
        },
        rd,
        D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_DEFAULT),
        0,
        MemoryClass::Device,
        0,
        tracker,
        backing,
        Box::new(|| {}),
    );
    (res, tex_id)
}
