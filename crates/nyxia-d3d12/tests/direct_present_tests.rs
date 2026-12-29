//! Clean-room synthetic CPU-only tests for direct-resource `FrameSink` presentation
//! on `ID3D12CommandQueue` and the shared `StagingReadback` helper.

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::sync::atomic::{AtomicUsize, Ordering};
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
use gantry_host_api::handle::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
    RootSignatureId, SwapchainId, TextureId, TextureViewId,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc};
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, GpuAddress, MappedRange, MemoryClass, ResourceState,
    TextureDesc, TextureUsage, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{GpuError, GpuResult, HostGpu};

use nyxia_d3d12::com::{ComPtr, DXGI_ERROR_DEVICE_REMOVED, E_FAIL, E_INVALIDARG, S_OK};
use nyxia_d3d12::device::DeviceOrigin;
use nyxia_d3d12::dxgi::{DXGI_SWAP_CHAIN_DESC1, FrameSink, IDXGISwapChain3, create_dxgi_factory4};
use nyxia_d3d12::exports::D3D12RuntimeContext;
use nyxia_d3d12::queue::{
    D3D12XBOX_PRESENT_PLANE_PARAMETERS, ID3D12CommandQueue, ID3D12CommandQueueVtbl,
    XBOX_QUEUE_PRESENT_X_DISCOVERY_INDEX, XBOX_QUEUE_PRESENT_X_SLOT, XboxQueueDiscoverySlot,
    XboxQueueExtensionFn, is_active_queue, new_command_queue, new_command_queue_for_origin,
};
use nyxia_d3d12::resource::{ID3D12Resource, ResourceHandle, UploadTracker, new_resource};
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_NONE, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, DXGI_FORMAT,
    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, DXGI_FORMAT_BC1_UNORM,
    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
    DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_FLOAT,
};

/// Serialize tests that observe the process-wide `D3D12RuntimeContext` stack.
///
/// Lock ordering: always acquire `CONTEXT_TEST_LOCK` before `QUEUE_TEST_LOCK`
/// when both are held; never acquire `CONTEXT_TEST_LOCK` while holding
/// `QUEUE_TEST_LOCK`.
static CONTEXT_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Serialize queue creation against drop/`is_active_queue` stale-pointer checks
/// so sibling tests cannot allocate a new queue at a freed address in between.
static QUEUE_TEST_LOCK: Mutex<()> = Mutex::new(());

const TEST_QUEUE_DESC: D3D12_COMMAND_QUEUE_DESC = D3D12_COMMAND_QUEUE_DESC {
    ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
    priority: 0,
    flags: 0,
    node_mask: 1,
};

const PADDING_SENTINEL: u8 = 0xDE;

/// Synthetic fault queues popped in FIFO order by [`RecordingReadbackHost`].
#[derive(Default)]
struct ReadbackFaults {
    create_command_list: VecDeque<GpuError>,
    create_fence: VecDeque<GpuError>,
    create_buffer: VecDeque<GpuError>,
    begin_command_list: VecDeque<GpuError>,
    copy_texture_to_buffer: VecDeque<GpuError>,
    submit: VecDeque<GpuError>,
    wait_fence: VecDeque<GpuError>,
}

/// Synthetic texture pixels stored per `TextureId` for readback simulation.
struct SyntheticTextureData {
    row_bytes: usize,
    height: usize,
    packed_rows: Vec<u8>,
}

/// Forwarding `HostGpu` wrapper around `MockHost` that records handle lifetimes,
/// simulates row-pitch-aligned texture readback with `0xDE` padding tails, and
/// injects synthetic `GpuError` faults on selected operations.
struct RecordingReadbackHost {
    inner: MockHost,
    faults: Mutex<ReadbackFaults>,
    textures: Mutex<HashMap<TextureId, SyntheticTextureData>>,
    recorded_row_pitches: Mutex<Vec<u32>>,
    buffers_created: AtomicUsize,
    buffers_destroyed: AtomicUsize,
    cmd_lists_created: AtomicUsize,
    cmd_lists_destroyed: AtomicUsize,
    fences_created: AtomicUsize,
    fences_destroyed: AtomicUsize,
    maps: AtomicUsize,
    unmaps: AtomicUsize,
    submits: AtomicUsize,
    wait_fences: AtomicUsize,
}

impl RecordingReadbackHost {
    fn new(faults: ReadbackFaults) -> Self {
        Self {
            inner: MockHost::new(),
            faults: Mutex::new(faults),
            textures: Mutex::new(HashMap::new()),
            recorded_row_pitches: Mutex::new(Vec::new()),
            buffers_created: AtomicUsize::new(0),
            buffers_destroyed: AtomicUsize::new(0),
            cmd_lists_created: AtomicUsize::new(0),
            cmd_lists_destroyed: AtomicUsize::new(0),
            fences_created: AtomicUsize::new(0),
            fences_destroyed: AtomicUsize::new(0),
            maps: AtomicUsize::new(0),
            unmaps: AtomicUsize::new(0),
            submits: AtomicUsize::new(0),
            wait_fences: AtomicUsize::new(0),
        }
    }

    fn set_texture_bytes(&self, id: TextureId, row_bytes: usize, height: usize, bytes: Vec<u8>) {
        assert_eq!(bytes.len(), row_bytes * height);
        self.textures.lock().expect("textures lock").insert(
            id,
            SyntheticTextureData {
                row_bytes,
                height,
                packed_rows: bytes,
            },
        );
    }

    fn assert_balanced_handles(&self) {
        assert_eq!(
            self.buffers_created.load(Ordering::SeqCst),
            self.buffers_destroyed.load(Ordering::SeqCst),
            "buffer create/destroy mismatch"
        );
        assert_eq!(
            self.cmd_lists_created.load(Ordering::SeqCst),
            self.cmd_lists_destroyed.load(Ordering::SeqCst),
            "command list create/destroy mismatch"
        );
        assert_eq!(
            self.fences_created.load(Ordering::SeqCst),
            self.fences_destroyed.load(Ordering::SeqCst),
            "fence create/destroy mismatch"
        );
        assert_eq!(
            self.maps.load(Ordering::SeqCst),
            self.unmaps.load(Ordering::SeqCst),
            "map/unmap mismatch"
        );
    }

    fn total_readback_allocations(&self) -> usize {
        self.buffers_created.load(Ordering::SeqCst)
            + self.cmd_lists_created.load(Ordering::SeqCst)
            + self.fences_created.load(Ordering::SeqCst)
    }

    fn recorded_row_pitches(&self) -> Vec<u32> {
        self.recorded_row_pitches
            .lock()
            .expect("row pitches lock")
            .clone()
    }
}

impl HostGpu for RecordingReadbackHost {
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
        if let Some(err) = self
            .faults
            .lock()
            .expect("faults lock")
            .create_buffer
            .pop_front()
        {
            return Err(err);
        }
        let id = self.inner.create_buffer(desc)?;
        self.buffers_created.fetch_add(1, Ordering::SeqCst);
        Ok(id)
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        self.buffers_destroyed.fetch_add(1, Ordering::SeqCst);
        self.inner.destroy_buffer(buffer);
    }

    fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.inner.buffer_desc(buffer)
    }

    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        self.inner.buffer_address(buffer)
    }

    fn map_buffer(&self, buffer: BufferId, offset: u64, size: u64) -> GpuResult<MappedRange<'_>> {
        let range = self.inner.map_buffer(buffer, offset, size)?;
        self.maps.fetch_add(1, Ordering::SeqCst);
        Ok(range)
    }

    fn unmap_buffer(&self, range: MappedRange<'_>) {
        self.unmaps.fetch_add(1, Ordering::SeqCst);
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
        if let Some(err) = self
            .faults
            .lock()
            .expect("faults lock")
            .create_command_list
            .pop_front()
        {
            return Err(err);
        }
        let id = self.inner.create_command_list(kind)?;
        self.cmd_lists_created.fetch_add(1, Ordering::SeqCst);
        Ok(id)
    }

    fn destroy_command_list(&self, list: CommandListId) {
        self.cmd_lists_destroyed.fetch_add(1, Ordering::SeqCst);
        self.inner.destroy_command_list(list);
    }

    fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
        if let Some(err) = self
            .faults
            .lock()
            .expect("faults lock")
            .begin_command_list
            .pop_front()
        {
            return Err(err);
        }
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
        self.recorded_row_pitches
            .lock()
            .expect("row pitches lock")
            .push(copy.row_pitch);
        if let Some(err) = self
            .faults
            .lock()
            .expect("faults lock")
            .copy_texture_to_buffer
            .pop_front()
        {
            return Err(err);
        }
        self.inner.copy_texture_to_buffer(list, copy)?;

        let tex_id = copy.texture.texture;
        let maybe_data = {
            let guard = self.textures.lock().expect("textures lock");
            guard
                .get(&tex_id)
                .map(|d| (d.row_bytes, d.height, d.packed_rows.clone()))
        };
        if let Some((row_bytes, height, packed_rows)) = maybe_data {
            let pitch = copy.row_pitch as usize;
            let total_size = u64::from(copy.row_pitch) * height as u64;
            let mut staged = vec![PADDING_SENTINEL; total_size as usize];
            for y in 0..height {
                let src_start = y * row_bytes;
                let dst_start = y * pitch;
                staged[dst_start..dst_start + row_bytes]
                    .copy_from_slice(&packed_rows[src_start..src_start + row_bytes]);
            }
            let mut mapped = self
                .inner
                .map_buffer(copy.buffer, copy.buffer_offset, total_size)?;
            let write_res = mapped.write(0, &staged);
            self.inner.unmap_buffer(mapped);
            write_res?;
        }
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
        if let Some(err) = self
            .faults
            .lock()
            .expect("faults lock")
            .create_fence
            .pop_front()
        {
            return Err(err);
        }
        let id = self.inner.create_fence(initial_value)?;
        self.fences_created.fetch_add(1, Ordering::SeqCst);
        Ok(id)
    }

    fn destroy_fence(&self, fence: FenceId) {
        self.fences_destroyed.fetch_add(1, Ordering::SeqCst);
        self.inner.destroy_fence(fence);
    }

    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        self.inner.fence_value(fence)
    }

    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        if let Some(err) = self.faults.lock().expect("faults lock").submit.pop_front() {
            return Err(err);
        }
        self.submits.fetch_add(1, Ordering::SeqCst);
        self.inner.submit(desc)
    }

    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        if let Some(err) = self
            .faults
            .lock()
            .expect("faults lock")
            .wait_fence
            .pop_front()
        {
            return Err(err);
        }
        self.wait_fences.fetch_add(1, Ordering::SeqCst);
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

fn host_pair(faults: ReadbackFaults) -> (Arc<RecordingReadbackHost>, Arc<dyn HostGpu>) {
    let host = Arc::new(RecordingReadbackHost::new(faults));
    let dyn_host: Arc<dyn HostGpu> = host.clone();
    (host, dyn_host)
}

fn make_queue(host: Arc<dyn HostGpu>) -> ComPtr<ID3D12CommandQueue> {
    let _queue_lock = QUEUE_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    new_command_queue(host, Arc::new(UploadTracker::default()), TEST_QUEUE_DESC)
}

fn make_texture_resource(
    host: &Arc<RecordingReadbackHost>,
    dyn_host: &Arc<dyn HostGpu>,
    width: u32,
    height: u32,
    format: Format,
    dxgi_format: DXGI_FORMAT,
    d3d_flags: u32,
    sample_count: u32,
    dimension: u32,
    bytes: Option<Vec<u8>>,
) -> ComPtr<ID3D12Resource> {
    let tex_desc = TextureDesc::texture_2d(
        width.max(1),
        height.max(1),
        format,
        TextureUsage {
            sampled: false,
            unordered_access: false,
            render_target: (d3d_flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) != 0,
            depth_stencil: (d3d_flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0,
            copy_source: true,
            copy_dest: true,
        },
    )
    .in_memory(MemoryClass::Device)
    .starting_in(ResourceState::Common);
    let tex_id = dyn_host
        .create_texture(&tex_desc)
        .expect("create synthetic texture");
    if let Some(raw) = bytes {
        host.set_texture_bytes(tex_id, (width as usize) * 4, height as usize, raw);
    }
    let mut d3d_desc =
        D3D12_RESOURCE_DESC::texture_2d(dxgi_format, u64::from(width), height, d3d_flags);
    d3d_desc.sample_desc.count = sample_count;
    d3d_desc.dimension = dimension;
    let tracker = UploadTracker::default();
    new_resource(
        Arc::clone(dyn_host),
        ResourceHandle::Texture { id: tex_id, format },
        d3d_desc,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        &tracker,
    )
}

fn make_buffer_resource(dyn_host: &Arc<dyn HostGpu>, size: u64) -> ComPtr<ID3D12Resource> {
    let buf_desc = BufferDesc::new(
        size,
        BufferUsage {
            copy_source: true,
            copy_dest: true,
            ..Default::default()
        },
    )
    .in_memory(MemoryClass::Device);
    let buf_id = dyn_host
        .create_buffer(&buf_desc)
        .expect("create synthetic buffer");
    let tracker = UploadTracker::default();
    new_resource(
        Arc::clone(dyn_host),
        ResourceHandle::Buffer(buf_id),
        D3D12_RESOURCE_DESC::buffer(size, D3D12_RESOURCE_FLAG_NONE),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        &tracker,
    )
}

#[test]
fn direct_present_rgba8_unaligned_width_unpads_rows() {
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    let _rb = sink.acquire_continuous_readback();
    let queue = make_queue(Arc::clone(&dyn_host));
    queue.set_frame_sink(Some(Arc::clone(&sink)));

    let width = 5u32;
    let height = 3u32;
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.extend_from_slice(&[(x * 40) as u8, (y * 80) as u8, (x + y * 10) as u8, 0xFF]);
        }
    }

    for (fmt, dxgi) in [
        (Format::R8G8B8A8Unorm, DXGI_FORMAT_R8G8B8A8_UNORM),
        (Format::R8G8B8A8UnormSrgb, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB),
    ] {
        let res = make_texture_resource(
            &host,
            &dyn_host,
            width,
            height,
            fmt,
            dxgi,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            1,
            3,
            Some(pixels.clone()),
        );
        let hr = queue.present_resource(&res);
        assert_eq!(hr, S_OK, "present_resource failed for {fmt:?}");
        queue.flush_readback().expect("flush readback");
        let frame = sink.latest_frame().expect("frame published");
        assert_eq!(frame.width, width);
        assert_eq!(frame.height, height);
        assert_eq!(frame.rgba8, pixels);
    }

    assert_eq!(queue.presented_frame_count(), 2);
    assert_eq!(sink.frame_count(), 2);
    assert_eq!(sink.latest_frame().expect("latest").frame_index, 1);
    assert_eq!(
        host.recorded_row_pitches(),
        vec![
            D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
            D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
        ]
    );
    drop(queue);
    host.assert_balanced_handles();
}

#[test]
fn direct_present_bgra8_swizzles_and_unpads() {
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    let _rb = sink.acquire_continuous_readback();
    let queue = make_queue(Arc::clone(&dyn_host));
    queue.set_frame_sink(Some(Arc::clone(&sink)));

    let width = 3u32;
    let height = 4u32;
    let mut bgra = Vec::with_capacity((width * height * 4) as usize);
    let mut expected_rgba = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let b = (x * 17 + 5) as u8;
            let g = (y * 53 + 11) as u8;
            let r = (x * 31 + y * 29) as u8;
            let a = (200 + x) as u8;
            bgra.extend_from_slice(&[b, g, r, a]);
            expected_rgba.extend_from_slice(&[r, g, b, a]);
        }
    }

    for (fmt, dxgi) in [
        (Format::B8G8R8A8Unorm, DXGI_FORMAT_B8G8R8A8_UNORM),
        (Format::B8G8R8A8UnormSrgb, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB),
    ] {
        let res = make_texture_resource(
            &host,
            &dyn_host,
            width,
            height,
            fmt,
            dxgi,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            1,
            3,
            Some(bgra.clone()),
        );
        assert_eq!(queue.present_resource(&res), S_OK, "format {fmt:?}");
        queue.flush_readback().expect("flush readback");
        let frame = sink.latest_frame().expect("frame published");
        assert_eq!(frame.width, width);
        assert_eq!(frame.height, height);
        assert_eq!(frame.rgba8.len(), (width * height * 4) as usize);
        assert_eq!(frame.rgba8, expected_rgba);
    }

    drop(queue);
    host.assert_balanced_handles();
}

#[test]
fn direct_present_r10g10b10a2_unpacks_to_rgba8() {
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    sink.enable_first_frame_capture();
    let queue = make_queue(Arc::clone(&dyn_host));
    queue.set_frame_sink(Some(Arc::clone(&sink)));

    let pack = |r: u32, g: u32, b: u32, a: u32| -> [u8; 4] {
        (r | (g << 10) | (b << 20) | (a << 30)).to_le_bytes()
    };

    let cases: [([u8; 4], [u8; 4]); 5] = [
        (pack(0, 0, 0, 0), [0, 0, 0, 0]),
        (pack(512, 512, 512, 1), [128, 128, 128, 85]),
        (pack(1023, 1023, 1023, 2), [255, 255, 255, 170]),
        (pack(1023, 0, 512, 3), [255, 0, 128, 255]),
        (pack(0, 1023, 0, 1), [0, 255, 0, 85]),
    ];

    let mut raw = Vec::with_capacity(cases.len() * 4);
    let mut expected = Vec::with_capacity(cases.len() * 4);
    for (src, dst) in cases {
        raw.extend_from_slice(&src);
        expected.extend_from_slice(&dst);
    }

    let res = make_texture_resource(
        &host,
        &dyn_host,
        cases.len() as u32,
        1,
        Format::R10G10B10A2Unorm,
        DXGI_FORMAT_R10G10B10A2_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(raw),
    );
    assert_eq!(queue.present_resource(&res), S_OK);
    let frame = sink.latest_frame().expect("frame published");
    assert_eq!(frame.width, cases.len() as u32);
    assert_eq!(frame.height, 1);
    assert_eq!(frame.rgba8, expected);

    drop(queue);
    host.assert_balanced_handles();
}

#[test]
fn direct_present_falls_back_to_runtime_context_sink() {
    let _guard = CONTEXT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let ctx_sink = Arc::new(FrameSink::new());
    ctx_sink.enable_first_frame_capture();
    let override_sink = Arc::new(FrameSink::new());
    override_sink.enable_first_frame_capture();
    let ctx = D3D12RuntimeContext::new(Arc::clone(&dyn_host), Arc::clone(&ctx_sink), None);
    let _ctx_guard = ctx.enter();

    let queue = make_queue(Arc::clone(&dyn_host));
    assert!(queue.state.frame_sink().is_none());

    let pixels = vec![10, 20, 30, 40, 50, 60, 70, 80];
    let res = make_texture_resource(
        &host,
        &dyn_host,
        2,
        1,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(pixels.clone()),
    );

    assert_eq!(queue.present_resource(&res), S_OK);
    assert_eq!(ctx_sink.frame_count(), 1);
    assert_eq!(ctx_sink.latest_frame().expect("ctx frame").rgba8, pixels);
    assert_eq!(override_sink.frame_count(), 0);

    queue.set_frame_sink(Some(Arc::clone(&override_sink)));
    assert_eq!(queue.present_resource(&res), S_OK);
    assert_eq!(ctx_sink.frame_count(), 1);
    assert_eq!(override_sink.frame_count(), 1);
    assert_eq!(
        override_sink.latest_frame().expect("override frame").rgba8,
        pixels
    );

    drop(queue);
    host.assert_balanced_handles();
}

#[test]
fn direct_present_headless_validates_and_skips_allocations() {
    let _guard = CONTEXT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let queue = make_queue(Arc::clone(&dyn_host));

    let res = make_texture_resource(
        &host,
        &dyn_host,
        4,
        4,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        None,
    );
    assert_eq!(queue.present_resource(&res), S_OK);
    assert_eq!(queue.present_resource(&res), S_OK);
    assert_eq!(queue.presented_frame_count(), 2);
    assert_eq!(host.total_readback_allocations(), 0);
}

#[test]
fn direct_present_stop_requested_returns_device_removed() {
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    sink.request_stop();

    let queue = make_queue(Arc::clone(&dyn_host));
    queue.set_frame_sink(Some(Arc::clone(&sink)));

    let res = make_texture_resource(
        &host,
        &dyn_host,
        4,
        4,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        None,
    );
    assert_eq!(queue.present_resource(&res), DXGI_ERROR_DEVICE_REMOVED);
    assert_eq!(sink.frame_count(), 0);
    assert_eq!(queue.presented_frame_count(), 0);
    assert_eq!(host.total_readback_allocations(), 0);
}

#[test]
fn direct_present_after_exit_request_succeeds_without_gpu_work() {
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    let _rb = sink.acquire_continuous_readback();
    let queue = make_queue(Arc::clone(&dyn_host));
    queue.set_frame_sink(Some(Arc::clone(&sink)));
    let res = make_texture_resource(
        &host,
        &dyn_host,
        4,
        4,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        None,
    );
    let factory = create_dxgi_factory4(Arc::clone(&dyn_host), Arc::clone(&sink), 0);
    let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
        width: 8,
        height: 4,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        buffer_count: 2,
        ..Default::default()
    };
    let mut sc_raw: *mut c_void = std::ptr::null_mut();
    // SAFETY: `factory` and `queue` are live and valid.
    let hr = unsafe {
        ((*factory.vtbl).create_swap_chain_for_hwnd)(
            factory.as_void_ptr(),
            queue.as_void_ptr(),
            std::ptr::null_mut(),
            &sc_desc,
            std::ptr::null(),
            std::ptr::null_mut(),
            &mut sc_raw,
        )
    };
    assert_eq!(hr, S_OK);
    // SAFETY: `sc_raw` was just returned with refcount 1.
    let sc = unsafe { ComPtr::<IDXGISwapChain3>::from_raw_owned(sc_raw.cast::<IDXGISwapChain3>()) };
    // SAFETY: `sc` is live and valid.
    let present = || unsafe { ((*sc.vtbl).present)(sc.as_void_ptr(), 0, 0) };

    // The lost-device latch read by `is_quiet_exit` is process-wide; only this test touches it.
    nyxia_d3d12::frame_cost::begin_session();
    sink.request_exit();
    assert_eq!(queue.present_resource(&res), S_OK);
    assert_eq!(present(), S_OK);
    assert_eq!(sink.frame_count(), 0);
    assert_eq!(queue.presented_frame_count(), 0);
    assert_eq!(host.submits.load(Ordering::SeqCst), 0);
    assert_eq!(host.total_readback_allocations(), 0);

    nyxia_d3d12::frame_cost::note_device_lost();
    assert_eq!(queue.present_resource(&res), DXGI_ERROR_DEVICE_REMOVED);
    assert_eq!(present(), DXGI_ERROR_DEVICE_REMOVED);
    nyxia_d3d12::frame_cost::begin_session();
}

#[test]
fn direct_present_rejects_invalid_resources() {
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    let queue = make_queue(Arc::clone(&dyn_host));
    queue.set_frame_sink(Some(Arc::clone(&sink)));

    // SAFETY: Null pointer is rejected before dereferencing.
    assert_eq!(
        unsafe { queue.present_resource_ptr(std::ptr::null_mut()) },
        E_INVALIDARG
    );
    // SAFETY: Misaligned non-null pointer is rejected before dereferencing.
    assert_eq!(
        unsafe { queue.present_resource_ptr(std::ptr::without_provenance_mut::<c_void>(1)) },
        E_INVALIDARG
    );

    let buffer = make_buffer_resource(&dyn_host, 256);
    assert_eq!(queue.present_resource(&buffer), E_INVALIDARG);
    drop(buffer);

    let tex1d = make_texture_resource(
        &host,
        &dyn_host,
        4,
        1,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_NONE,
        1,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        None,
    );
    assert_eq!(queue.present_resource(&tex1d), E_INVALIDARG);

    let tex3d = make_texture_resource(
        &host,
        &dyn_host,
        4,
        4,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_NONE,
        1,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        None,
    );
    assert_eq!(queue.present_resource(&tex3d), E_INVALIDARG);

    let zero_w = make_texture_resource(
        &host,
        &dyn_host,
        0,
        4,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        None,
    );
    assert_eq!(queue.present_resource(&zero_w), E_INVALIDARG);

    let zero_h = make_texture_resource(
        &host,
        &dyn_host,
        4,
        0,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        None,
    );
    assert_eq!(queue.present_resource(&zero_h), E_INVALIDARG);

    let msaa = make_texture_resource(
        &host,
        &dyn_host,
        4,
        4,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        4,
        3,
        None,
    );
    assert_eq!(queue.present_resource(&msaa), E_INVALIDARG);

    let depth_flag = make_texture_resource(
        &host,
        &dyn_host,
        4,
        4,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        1,
        3,
        None,
    );
    assert_eq!(queue.present_resource(&depth_flag), E_INVALIDARG);

    for (fmt, dxgi) in [
        (Format::Bc1Unorm, DXGI_FORMAT_BC1_UNORM),
        (Format::D32Float, DXGI_FORMAT_D32_FLOAT),
        (Format::R32Float, DXGI_FORMAT_R32_FLOAT),
        (Format::R16G16B16A16Float, DXGI_FORMAT_R16G16B16A16_FLOAT),
    ] {
        let unsupported = make_texture_resource(
            &host,
            &dyn_host,
            4,
            4,
            fmt,
            dxgi,
            D3D12_RESOURCE_FLAG_NONE,
            1,
            3,
            None,
        );
        assert_eq!(
            queue.present_resource(&unsupported),
            E_INVALIDARG,
            "expected E_INVALIDARG for {fmt:?}"
        );
    }

    assert_eq!(sink.frame_count(), 0);
    assert_eq!(queue.presented_frame_count(), 0);
}

#[test]
fn direct_present_staging_growth_and_zero_leaks() {
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    let _rb = sink.acquire_continuous_readback();
    let queue = make_queue(Arc::clone(&dyn_host));
    queue.set_frame_sink(Some(Arc::clone(&sink)));

    let small = make_texture_resource(
        &host,
        &dyn_host,
        5,
        3,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(vec![0x11; 5 * 3 * 4]),
    );
    // Slot 0 allocates small staging buffer.
    assert_eq!(queue.present_resource(&small), S_OK);
    assert_eq!(host.buffers_created.load(Ordering::SeqCst), 1);
    assert_eq!(host.buffers_destroyed.load(Ordering::SeqCst), 0);

    let large = make_texture_resource(
        &host,
        &dyn_host,
        128,
        16,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(vec![0x22; 128 * 16 * 4]),
    );
    // Slot 1 allocates large staging buffer (slot 0 remains intact for async pipelining).
    assert_eq!(queue.present_resource(&large), S_OK);
    assert_eq!(host.buffers_created.load(Ordering::SeqCst), 2);
    assert_eq!(host.buffers_destroyed.load(Ordering::SeqCst), 0);

    // Re-presenting small into slot 0 reuses slot 0's staging buffer.
    assert_eq!(queue.present_resource(&small), S_OK);
    assert_eq!(host.buffers_created.load(Ordering::SeqCst), 2);
    assert_eq!(host.buffers_destroyed.load(Ordering::SeqCst), 0);

    // Presenting large into slot 1 reuses slot 1's larger staging buffer.
    assert_eq!(queue.present_resource(&large), S_OK);
    assert_eq!(host.buffers_created.load(Ordering::SeqCst), 2);
    assert_eq!(host.buffers_destroyed.load(Ordering::SeqCst), 0);

    // Presenting large into slot 0 grows slot 0's buffer and destroys the old one.
    assert_eq!(queue.present_resource(&large), S_OK);
    assert_eq!(host.buffers_created.load(Ordering::SeqCst), 3);
    assert_eq!(host.buffers_destroyed.load(Ordering::SeqCst), 1);

    drop(queue);
    host.assert_balanced_handles();
}

#[test]
fn direct_present_error_paths_return_efail_and_do_not_leak() {
    let make_fault_case = |faults: ReadbackFaults, label: &str| {
        let (host, dyn_host) = host_pair(faults);
        let sink = Arc::new(FrameSink::new());
        sink.enable_first_frame_capture();
        let queue = make_queue(Arc::clone(&dyn_host));
        queue.set_frame_sink(Some(Arc::clone(&sink)));

        let res = make_texture_resource(
            &host,
            &dyn_host,
            4,
            2,
            Format::R8G8B8A8Unorm,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            1,
            3,
            Some(vec![0x55; 4 * 2 * 4]),
        );

        assert_eq!(queue.present_resource(&res), E_FAIL, "fault case: {label}");
        assert_eq!(sink.frame_count(), 0, "fault case: {label}");
        assert_eq!(queue.presented_frame_count(), 0, "fault case: {label}");

        drop(queue);
        host.assert_balanced_handles();
    };

    make_fault_case(
        ReadbackFaults {
            create_command_list: VecDeque::from([GpuError::OutOfMemory]),
            ..Default::default()
        },
        "create_command_list",
    );
    make_fault_case(
        ReadbackFaults {
            create_fence: VecDeque::from([GpuError::OutOfMemory]),
            ..Default::default()
        },
        "create_fence",
    );
    make_fault_case(
        ReadbackFaults {
            create_buffer: VecDeque::from([GpuError::OutOfMemory]),
            ..Default::default()
        },
        "create_buffer",
    );
    make_fault_case(
        ReadbackFaults {
            begin_command_list: VecDeque::from([GpuError::DeviceLost]),
            ..Default::default()
        },
        "begin_command_list",
    );
    make_fault_case(
        ReadbackFaults {
            copy_texture_to_buffer: VecDeque::from([GpuError::DeviceLost]),
            ..Default::default()
        },
        "copy_texture_to_buffer",
    );
    make_fault_case(
        ReadbackFaults {
            submit: VecDeque::from([GpuError::DeviceLost]),
            ..Default::default()
        },
        "submit",
    );
    make_fault_case(
        ReadbackFaults {
            wait_fence: VecDeque::from([GpuError::DeviceLost]),
            ..Default::default()
        },
        "wait_fence",
    );

    // Grow failure after an initial successful present must destroy the old staging buffer
    // and leave no stale handle behind.
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    let _rb = sink.acquire_continuous_readback();
    let queue = make_queue(Arc::clone(&dyn_host));
    queue.set_frame_sink(Some(Arc::clone(&sink)));

    let small = make_texture_resource(
        &host,
        &dyn_host,
        4,
        2,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(vec![0x77; 4 * 2 * 4]),
    );
    assert_eq!(queue.present_resource(&small), S_OK);
    queue.flush_readback().expect("flush small");
    assert_eq!(sink.frame_count(), 1);
    assert_eq!(queue.presented_frame_count(), 1);

    host.faults
        .lock()
        .expect("faults lock")
        .create_buffer
        .push_back(GpuError::OutOfMemory);
    let large = make_texture_resource(
        &host,
        &dyn_host,
        128,
        8,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(vec![0x88; 128 * 8 * 4]),
    );
    assert_eq!(queue.present_resource(&large), E_FAIL);
    assert_eq!(sink.frame_count(), 1);
    assert_eq!(queue.presented_frame_count(), 1);

    drop(queue);
    host.assert_balanced_handles();
}

#[test]
fn direct_present_rejects_cross_device_resource() {
    let (host_a, dyn_host_a) = host_pair(ReadbackFaults::default());
    let (host_b, dyn_host_b) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    let queue = make_queue(Arc::clone(&dyn_host_a));
    queue.set_frame_sink(Some(Arc::clone(&sink)));

    let foreign_res = make_texture_resource(
        &host_b,
        &dyn_host_b,
        4,
        4,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        None,
    );

    assert_eq!(queue.present_resource(&foreign_res), E_INVALIDARG);
    assert_eq!(sink.frame_count(), 0);
    assert_eq!(queue.presented_frame_count(), 0);
    assert_eq!(host_a.total_readback_allocations(), 0);
    assert_eq!(host_b.total_readback_allocations(), 0);

    drop(foreign_res);
    drop(queue);
    host_a.assert_balanced_handles();
    host_b.assert_balanced_handles();
}

#[test]
fn swap_chain_present_recovers_after_mid_record_error() {
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    sink.enable_first_frame_capture();
    let factory = create_dxgi_factory4(Arc::clone(&dyn_host), Arc::clone(&sink), 0);

    let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
        width: 4,
        height: 2,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        buffer_count: 2,
        ..Default::default()
    };
    let mut sc_raw: *mut c_void = std::ptr::null_mut();
    let fake_device = std::ptr::without_provenance_mut::<c_void>(0x1000);
    // SAFETY: `factory` is a valid live `IDXGIFactory4`; `create_swap_chain_for_hwnd` only checks
    // `p_device` is non-null.
    let hr = unsafe {
        ((*factory.vtbl).create_swap_chain_for_hwnd)(
            factory.as_void_ptr(),
            fake_device,
            std::ptr::null_mut(),
            &sc_desc,
            std::ptr::null(),
            std::ptr::null_mut(),
            &mut sc_raw,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!sc_raw.is_null());

    // SAFETY: `sc_raw` was just created with refcount 1 by `create_swap_chain_for_hwnd`.
    let sc = unsafe { ComPtr::<IDXGISwapChain3>::from_raw_owned(sc_raw.cast::<IDXGISwapChain3>()) };

    // Inject a mid-record error on the first Present.
    host.faults
        .lock()
        .expect("faults lock")
        .copy_texture_to_buffer
        .push_back(GpuError::DeviceLost);
    // SAFETY: `sc` is a valid live `IDXGISwapChain3`.
    assert_eq!(
        unsafe { ((*sc.vtbl).present)(sc.as_void_ptr(), 0, 0) },
        E_FAIL
    );
    assert_eq!(sink.frame_count(), 0);

    // Subsequent Present must reinitialize the readback context and succeed cleanly.
    // SAFETY: `sc` is a valid live `IDXGISwapChain3`.
    assert_eq!(
        unsafe { ((*sc.vtbl).present)(sc.as_void_ptr(), 0, 0) },
        S_OK
    );
    assert_eq!(sink.frame_count(), 1);
    let frame = sink.latest_frame().expect("recovered frame");
    assert_eq!(frame.width, 4);
    assert_eq!(frame.height, 2);
    assert_eq!(frame.rgba8.len(), 4 * 2 * 4);

    drop(sc);
    drop(factory);
    host.assert_balanced_handles();
}

unsafe fn call_present_x(
    queue_ptr: *mut c_void,
    vtbl: &ID3D12CommandQueueVtbl,
    plane_count: usize,
    p_plane_params: usize,
    p_present_params: usize,
) -> i32 {
    // SAFETY: Caller supplies a vtable whose slot 32 holds `XboxQueueExtensionFn` (`PresentX`).
    let slot_fn: XboxQueueExtensionFn =
        unsafe { vtbl.xbox_discovery.slots[XBOX_QUEUE_PRESENT_X_DISCOVERY_INDEX].ext };
    // SAFETY: Caller supplies arguments matching the `PresentX` test contract.
    unsafe { slot_fn(queue_ptr, plane_count, p_plane_params, p_present_params) }
}

#[test]
fn present_x_struct_layout_and_slot32_offset() {
    assert_eq!(size_of::<D3D12XBOX_PRESENT_PLANE_PARAMETERS>(), 0x48);
    assert_eq!(align_of::<D3D12XBOX_PRESENT_PLANE_PARAMETERS>(), 8);
    assert_eq!(offset_of!(D3D12XBOX_PRESENT_PLANE_PARAMETERS, token), 0x00);
    assert_eq!(
        offset_of!(D3D12XBOX_PRESENT_PLANE_PARAMETERS, resource_count),
        0x08
    );
    assert_eq!(offset_of!(D3D12XBOX_PRESENT_PLANE_PARAMETERS, _pad0), 0x0C);
    assert_eq!(
        offset_of!(D3D12XBOX_PRESENT_PLANE_PARAMETERS, pp_resources),
        0x10
    );
    assert_eq!(
        offset_of!(D3D12XBOX_PRESENT_PLANE_PARAMETERS, p_source_rects),
        0x18
    );
    assert_eq!(
        offset_of!(D3D12XBOX_PRESENT_PLANE_PARAMETERS, p_destination_rects),
        0x20
    );
    assert_eq!(
        offset_of!(D3D12XBOX_PRESENT_PLANE_PARAMETERS, color_space),
        0x28
    );
    assert_eq!(
        offset_of!(D3D12XBOX_PRESENT_PLANE_PARAMETERS, _reserved),
        0x2C
    );
    assert_eq!(XBOX_QUEUE_PRESENT_X_SLOT, 32);
    assert_eq!(XBOX_QUEUE_PRESENT_X_DISCOVERY_INDEX, 13);
    assert_eq!(size_of::<XboxQueueDiscoverySlot>(), 8);
    assert_eq!(
        offset_of!(ID3D12CommandQueueVtbl, xbox_discovery)
            + XBOX_QUEUE_PRESENT_X_DISCOVERY_INDEX * size_of::<XboxQueueDiscoverySlot>(),
        0x100
    );

    let default_params = D3D12XBOX_PRESENT_PLANE_PARAMETERS::default();
    assert_eq!(default_params.token, 0);
    assert_eq!(default_params.resource_count, 0);
    assert_eq!(default_params._pad0, 0);
    assert!(default_params.pp_resources.is_null());
    assert!(default_params.p_source_rects.is_null());
    assert!(default_params.p_destination_rects.is_null());
    assert_eq!(default_params.color_space, 0);
    assert_eq!(default_params._reserved, [0; 7]);
}

#[test]
fn present_x_publishes_frame_and_supports_headless_mode() {
    let _guard = CONTEXT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    let queue = make_queue(Arc::clone(&dyn_host));
    let qp = queue.as_void_ptr();
    assert!(is_active_queue(qp));
    // SAFETY: `queue` is live and owns a static vtable.
    let vtbl = unsafe { &*queue.vtbl };

    let width = 3u32;
    let height = 2u32;
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.extend_from_slice(&[(x * 50) as u8, (y * 90) as u8, 0x33, 0xFF]);
        }
    }
    let res = make_texture_resource(
        &host,
        &dyn_host,
        width,
        height,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(pixels.clone()),
    );
    let resources = [res.as_void_ptr()];
    let plane0 = D3D12XBOX_PRESENT_PLANE_PARAMETERS {
        token: 42,
        resource_count: 1,
        pp_resources: resources.as_ptr(),
        ..Default::default()
    };

    // Live FrameSink path (including upper 32 bits set in plane_count register).
    queue.set_frame_sink(Some(Arc::clone(&sink)));
    let _rb = sink.acquire_continuous_readback();
    let plane_count_with_high_bits = (0xDEAD_BEEF_usize << 32) | 1;
    // SAFETY: `queue`, `plane0`, and `resources` are live and valid.
    let hr = unsafe {
        call_present_x(
            qp,
            vtbl,
            plane_count_with_high_bits,
            (&plane0 as *const D3D12XBOX_PRESENT_PLANE_PARAMETERS) as usize,
            0,
        )
    };
    assert_eq!(hr, S_OK);
    assert_eq!(queue.presented_frame_count(), 1);
    queue.flush_readback().expect("flush frame 0");
    assert_eq!(sink.frame_count(), 1);
    let frame = sink.latest_frame().expect("PresentX published frame");
    assert_eq!(frame.width, width);
    assert_eq!(frame.height, height);
    assert_eq!(frame.rgba8, pixels);
    assert_eq!(frame.frame_index, 0);

    // Unaligned `p_plane_params` and `pp_resources` are read via `read_unaligned`.
    let mut unaligned_res_buf = vec![0u8; size_of::<*mut c_void>() + 1];
    let unaligned_res_ptr = unsafe { unaligned_res_buf.as_mut_ptr().add(1) };
    // SAFETY: `unaligned_res_ptr` has room for one pointer.
    unsafe {
        std::ptr::write_unaligned(unaligned_res_ptr.cast::<*mut c_void>(), res.as_void_ptr());
    }
    let plane0_unaligned_res = D3D12XBOX_PRESENT_PLANE_PARAMETERS {
        token: 77,
        resource_count: 1,
        pp_resources: unaligned_res_ptr.cast::<*mut c_void>(),
        ..Default::default()
    };
    let mut unaligned_plane_buf = vec![0u8; size_of::<D3D12XBOX_PRESENT_PLANE_PARAMETERS>() + 1];
    let unaligned_plane_ptr = unsafe { unaligned_plane_buf.as_mut_ptr().add(1) };
    // SAFETY: `unaligned_plane_ptr` has room for one `D3D12XBOX_PRESENT_PLANE_PARAMETERS`.
    unsafe {
        std::ptr::write_unaligned(
            unaligned_plane_ptr.cast::<D3D12XBOX_PRESENT_PLANE_PARAMETERS>(),
            plane0_unaligned_res,
        );
    }
    // SAFETY: `queue` and unaligned buffers remain live for the duration of the call.
    let hr = unsafe { call_present_x(qp, vtbl, 1, unaligned_plane_ptr as usize, 0) };
    assert_eq!(hr, S_OK);
    assert_eq!(queue.presented_frame_count(), 2);
    queue.flush_readback().expect("flush frame 1");
    assert_eq!(sink.frame_count(), 2);
    assert_eq!(sink.latest_frame().expect("unaligned frame").rgba8, pixels);

    // Headless mode (no per-queue or runtime-context FrameSink).
    let (hl_host, hl_dyn_host) = host_pair(ReadbackFaults::default());
    let hl_queue = make_queue(Arc::clone(&hl_dyn_host));
    let hl_res = make_texture_resource(
        &hl_host,
        &hl_dyn_host,
        4,
        4,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        None,
    );
    let hl_resources = [hl_res.as_void_ptr()];
    let hl_plane0 = D3D12XBOX_PRESENT_PLANE_PARAMETERS {
        token: 99,
        resource_count: 1,
        pp_resources: hl_resources.as_ptr(),
        ..Default::default()
    };
    // SAFETY: `hl_queue`, `hl_plane0`, and `hl_resources` are live and valid.
    let hl_hr = unsafe {
        call_present_x(
            hl_queue.as_void_ptr(),
            &*hl_queue.vtbl,
            1,
            (&hl_plane0 as *const D3D12XBOX_PRESENT_PLANE_PARAMETERS) as usize,
            0,
        )
    };
    assert_eq!(hl_hr, S_OK);
    assert_eq!(hl_queue.presented_frame_count(), 1);
    assert_eq!(hl_host.total_readback_allocations(), 0);

    {
        let _queue_lock = QUEUE_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        drop(queue);
        assert!(!is_active_queue(qp));
    }
    host.assert_balanced_handles();
    drop(hl_queue);
    hl_host.assert_balanced_handles();
}

#[test]
fn present_x_stop_requested_returns_device_removed() {
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    sink.request_stop();

    let queue = make_queue(Arc::clone(&dyn_host));
    queue.set_frame_sink(Some(Arc::clone(&sink)));
    let res = make_texture_resource(
        &host,
        &dyn_host,
        4,
        4,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        None,
    );
    let resources = [res.as_void_ptr()];
    let plane0 = D3D12XBOX_PRESENT_PLANE_PARAMETERS {
        token: 5,
        resource_count: 1,
        pp_resources: resources.as_ptr(),
        ..Default::default()
    };

    // SAFETY: `queue`, `plane0`, and `resources` are live and valid.
    let hr = unsafe {
        call_present_x(
            queue.as_void_ptr(),
            &*queue.vtbl,
            1,
            (&plane0 as *const D3D12XBOX_PRESENT_PLANE_PARAMETERS) as usize,
            0,
        )
    };
    assert_eq!(hr, DXGI_ERROR_DEVICE_REMOVED);
    assert_eq!(sink.frame_count(), 0);
    assert_eq!(queue.presented_frame_count(), 0);
    assert_eq!(host.total_readback_allocations(), 0);
}

#[test]
fn present_x_rejects_invalid_arguments_without_incrementing_count() {
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    let queue = make_queue(Arc::clone(&dyn_host));
    queue.set_frame_sink(Some(Arc::clone(&sink)));
    let qp = queue.as_void_ptr();
    // SAFETY: `queue` is live and owns a static vtable.
    let vtbl = unsafe { &*queue.vtbl };

    let res = make_texture_resource(
        &host,
        &dyn_host,
        4,
        4,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        None,
    );
    let valid_resources = [res.as_void_ptr()];
    let valid_plane = D3D12XBOX_PRESENT_PLANE_PARAMETERS {
        token: 1,
        resource_count: 1,
        pp_resources: valid_resources.as_ptr(),
        ..Default::default()
    };
    let valid_plane_addr = (&valid_plane as *const D3D12XBOX_PRESENT_PLANE_PARAMETERS) as usize;

    // Invalid `this`: null and unregistered/bogus.
    assert_eq!(
        unsafe { call_present_x(std::ptr::null_mut(), vtbl, 1, valid_plane_addr, 0) },
        E_INVALIDARG
    );
    let bogus_this = std::ptr::without_provenance_mut::<c_void>(0xDEAD_BEEF);
    assert_eq!(
        unsafe { call_present_x(bogus_this, vtbl, 1, valid_plane_addr, 0) },
        E_INVALIDARG
    );

    // Invalid `plane_count`: 0, > 4, and low 32 bits equal to 0.
    for bad_plane_count in [0usize, 5, u32::MAX as usize, 1usize << 32] {
        assert_eq!(
            unsafe { call_present_x(qp, vtbl, bad_plane_count, valid_plane_addr, 0) },
            E_INVALIDARG,
            "expected E_INVALIDARG for plane_count={bad_plane_count:#x}"
        );
    }

    // Null `p_plane_params`.
    assert_eq!(unsafe { call_present_x(qp, vtbl, 1, 0, 0) }, E_INVALIDARG);

    // `resource_count == 0`.
    let zero_res_count = D3D12XBOX_PRESENT_PLANE_PARAMETERS {
        token: 2,
        resource_count: 0,
        pp_resources: valid_resources.as_ptr(),
        ..Default::default()
    };
    assert_eq!(
        unsafe {
            call_present_x(
                qp,
                vtbl,
                1,
                (&zero_res_count as *const D3D12XBOX_PRESENT_PLANE_PARAMETERS) as usize,
                0,
            )
        },
        E_INVALIDARG
    );

    // Null `pp_resources`.
    let null_pp_resources = D3D12XBOX_PRESENT_PLANE_PARAMETERS {
        token: 3,
        resource_count: 1,
        pp_resources: std::ptr::null(),
        ..Default::default()
    };
    assert_eq!(
        unsafe {
            call_present_x(
                qp,
                vtbl,
                1,
                (&null_pp_resources as *const D3D12XBOX_PRESENT_PLANE_PARAMETERS) as usize,
                0,
            )
        },
        E_INVALIDARG
    );

    // Null resource pointer inside `pp_resources`.
    let null_res_array = [std::ptr::null_mut::<c_void>()];
    let null_res_entry = D3D12XBOX_PRESENT_PLANE_PARAMETERS {
        token: 4,
        resource_count: 1,
        pp_resources: null_res_array.as_ptr(),
        ..Default::default()
    };
    assert_eq!(
        unsafe {
            call_present_x(
                qp,
                vtbl,
                1,
                (&null_res_entry as *const D3D12XBOX_PRESENT_PLANE_PARAMETERS) as usize,
                0,
            )
        },
        E_INVALIDARG
    );

    assert_eq!(sink.frame_count(), 0);
    assert_eq!(queue.presented_frame_count(), 0);
    assert_eq!(host.total_readback_allocations(), 0);

    // Dropped `this` must be unregistered and rejected before dereferencing.
    let dropped_queue = make_queue(Arc::clone(&dyn_host));
    let dropped_ptr = dropped_queue.as_void_ptr();
    let dropped_vtbl = dropped_queue.vtbl;
    assert!(is_active_queue(dropped_ptr));
    {
        let _queue_lock = QUEUE_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        drop(dropped_queue);
        assert!(!is_active_queue(dropped_ptr));
        // SAFETY: `dropped_vtbl` points to the static `QUEUE_VTBL`; `dropped_ptr` is rejected by
        // `is_active_queue` before dereferencing.
        assert_eq!(
            unsafe { call_present_x(dropped_ptr, &*dropped_vtbl, 1, valid_plane_addr, 0) },
            E_INVALIDARG
        );
    }
    assert_eq!(sink.frame_count(), 0);
    assert_eq!(queue.presented_frame_count(), 0);
}

#[test]
fn present_x_on_xbox_origin_queue_publishes_frame() {
    let _guard = CONTEXT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    sink.enable_first_frame_capture();
    let queue = {
        let _queue_lock = QUEUE_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        new_command_queue_for_origin(
            Arc::clone(&dyn_host),
            Arc::new(UploadTracker::default()),
            TEST_QUEUE_DESC,
            DeviceOrigin::Xbox,
        )
    };
    assert_eq!(queue.state.device_origin, DeviceOrigin::Xbox);
    queue.set_frame_sink(Some(Arc::clone(&sink)));

    let width = 2u32;
    let height = 2u32;
    let pixels = vec![
        0x11, 0x22, 0x33, 0xFF, 0x44, 0x55, 0x66, 0xFF, 0x77, 0x88, 0x99, 0xFF, 0xAA, 0xBB, 0xCC,
        0xFF,
    ];
    let res = make_texture_resource(
        &host,
        &dyn_host,
        width,
        height,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(pixels.clone()),
    );
    let resources = [res.as_void_ptr()];
    let plane0 = D3D12XBOX_PRESENT_PLANE_PARAMETERS {
        token: 123,
        resource_count: 1,
        pp_resources: resources.as_ptr(),
        ..Default::default()
    };

    // SAFETY: `queue` is live and Xbox-origin slot 32 (`+0x100`) is bound to `PresentX`.
    let hr = unsafe {
        call_present_x(
            queue.as_void_ptr(),
            &*queue.vtbl,
            1,
            (&plane0 as *const D3D12XBOX_PRESENT_PLANE_PARAMETERS) as usize,
            0,
        )
    };
    assert_eq!(hr, S_OK);
    assert_eq!(queue.presented_frame_count(), 1);
    let frame = sink.latest_frame().expect("Xbox PresentX frame");
    assert_eq!(frame.width, width);
    assert_eq!(frame.height, height);
    assert_eq!(frame.rgba8, pixels);

    drop(queue);
    host.assert_balanced_handles();
}

// ============================================================================
// Opt-in readback demand & async 2-slot ring tests (Issue #423 Phase 1)
// ============================================================================

#[test]
fn default_frame_sink_bypasses_readback_on_queue_and_swapchain() {
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    assert!(!sink.needs_readback());
    assert!(!sink.needs_sync_readback());
    assert!(!sink.is_continuous_readback());
    assert_eq!(sink.readback_demand_bits(), 0);

    let queue = make_queue(Arc::clone(&dyn_host));
    queue.set_frame_sink(Some(Arc::clone(&sink)));
    let res = make_texture_resource(
        &host,
        &dyn_host,
        16,
        8,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(vec![0xAA; 16 * 8 * 4]),
    );

    for _ in 0..4 {
        assert_eq!(queue.present_resource(&res), S_OK);
    }
    assert_eq!(queue.presented_frame_count(), 4);
    assert_eq!(sink.frame_count(), 4);
    assert!(sink.latest_frame().is_none());
    assert_eq!(host.buffers_created.load(Ordering::SeqCst), 0);
    assert_eq!(host.cmd_lists_created.load(Ordering::SeqCst), 0);
    assert_eq!(host.fences_created.load(Ordering::SeqCst), 0);
    assert_eq!(host.submits.load(Ordering::SeqCst), 0);
    assert_eq!(host.wait_fences.load(Ordering::SeqCst), 0);
    assert_eq!(host.maps.load(Ordering::SeqCst), 0);

    // DXGI SwapChain::Present also bypasses StagingReadback completely when demand == 0.
    let factory = create_dxgi_factory4(Arc::clone(&dyn_host), Arc::clone(&sink), 0);
    let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
        width: 8,
        height: 4,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        buffer_count: 2,
        ..Default::default()
    };
    let mut sc_raw: *mut c_void = std::ptr::null_mut();
    // SAFETY: `factory` and `queue` are live and valid.
    let hr = unsafe {
        ((*factory.vtbl).create_swap_chain_for_hwnd)(
            factory.as_void_ptr(),
            queue.as_void_ptr(),
            std::ptr::null_mut(),
            &sc_desc,
            std::ptr::null(),
            std::ptr::null_mut(),
            &mut sc_raw,
        )
    };
    assert_eq!(hr, S_OK);
    // SAFETY: `sc_raw` was just returned with refcount 1.
    let sc = unsafe { ComPtr::<IDXGISwapChain3>::from_raw_owned(sc_raw.cast::<IDXGISwapChain3>()) };
    for _ in 0..3 {
        // SAFETY: `sc` is live and valid.
        assert_eq!(
            unsafe { ((*sc.vtbl).present)(sc.as_void_ptr(), 0, 0) },
            S_OK
        );
    }
    assert_eq!(sink.frame_count(), 7);
    assert!(sink.latest_frame().is_none());
    assert_eq!(host.buffers_created.load(Ordering::SeqCst), 0);
    assert_eq!(host.cmd_lists_created.load(Ordering::SeqCst), 0);
    assert_eq!(host.fences_created.load(Ordering::SeqCst), 0);
    assert_eq!(host.submits.load(Ordering::SeqCst), 0);
    assert_eq!(host.wait_fences.load(Ordering::SeqCst), 0);
    assert_eq!(host.maps.load(Ordering::SeqCst), 0);

    drop(sc);
    drop(factory);
    drop(queue);
    host.assert_balanced_handles();
}

#[test]
fn first_frame_capture_reads_back_frame_zero_only_then_bypasses() {
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    sink.enable_first_frame_capture();
    assert!(sink.needs_readback());
    assert!(sink.needs_sync_readback());

    let queue = make_queue(Arc::clone(&dyn_host));
    queue.set_frame_sink(Some(Arc::clone(&sink)));
    let pixels = vec![0x11, 0x22, 0x33, 0xFF, 0x44, 0x55, 0x66, 0xFF];
    let res = make_texture_resource(
        &host,
        &dyn_host,
        2,
        1,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(pixels.clone()),
    );

    // Frame 0 triggers synchronous readback and latches first_frame, clearing demand.
    assert_eq!(queue.present_resource(&res), S_OK);
    assert_eq!(queue.presented_frame_count(), 1);
    assert_eq!(sink.frame_count(), 1);
    assert_eq!(sink.first_frame().expect("frame 0 latched").rgba8, pixels);
    assert!(!sink.needs_readback());
    assert_eq!(sink.readback_demand_bits(), 0);
    assert_eq!(host.submits.load(Ordering::SeqCst), 1);
    assert_eq!(host.wait_fences.load(Ordering::SeqCst), 1);
    assert_eq!(host.maps.load(Ordering::SeqCst), 1);

    // Frames 1..4 bypass readback completely.
    for _ in 0..4 {
        assert_eq!(queue.present_resource(&res), S_OK);
    }
    assert_eq!(queue.presented_frame_count(), 5);
    assert_eq!(sink.frame_count(), 5);
    assert_eq!(host.submits.load(Ordering::SeqCst), 1);
    assert_eq!(host.wait_fences.load(Ordering::SeqCst), 1);
    assert_eq!(host.maps.load(Ordering::SeqCst), 1);

    drop(queue);
    host.assert_balanced_handles();
}

#[test]
fn first_nonblack_capture_clears_demand_after_latch_and_bypasses() {
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    sink.enable_first_nonblack_frame_capture();
    assert!(sink.needs_readback());
    assert!(!sink.needs_sync_readback());

    let queue = make_queue(Arc::clone(&dyn_host));
    queue.set_frame_sink(Some(Arc::clone(&sink)));
    let black = make_texture_resource(
        &host,
        &dyn_host,
        2,
        1,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(vec![0, 0, 0, 255, 0, 0, 0, 0]),
    );
    let lit_pixels = vec![0, 0, 0, 255, 0, 7, 0, 255];
    let lit = make_texture_resource(
        &host,
        &dyn_host,
        2,
        1,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(lit_pixels.clone()),
    );

    // Frames 0 and 1 are black -> submitted to the 2-slot async ring without blocking waits.
    assert_eq!(queue.present_resource(&black), S_OK);
    assert!(sink.needs_readback());
    assert!(sink.first_nonblack_frame().is_none());
    assert_eq!(host.submits.load(Ordering::SeqCst), 1);
    assert_eq!(host.wait_fences.load(Ordering::SeqCst), 0);

    assert_eq!(queue.present_resource(&black), S_OK);
    assert!(sink.needs_readback());
    assert!(sink.first_nonblack_frame().is_none());
    assert_eq!(host.submits.load(Ordering::SeqCst), 2);
    assert_eq!(host.wait_fences.load(Ordering::SeqCst), 0);

    // Frame 2 is non-black -> submitted asynchronously; flush drains slot 0 and latches index 2.
    assert_eq!(queue.present_resource(&lit), S_OK);
    assert_eq!(host.submits.load(Ordering::SeqCst), 3);
    queue.flush_readback().expect("flush async readback");

    let (idx, frame) = sink.first_nonblack_frame().expect("non-black latched");
    assert_eq!(idx, 2);
    assert_eq!(frame.rgba8, lit_pixels);
    assert!(!sink.needs_readback());
    assert_eq!(sink.readback_demand_bits(), 0);
    let submits_after_latch = host.submits.load(Ordering::SeqCst);
    let waits_after_latch = host.wait_fences.load(Ordering::SeqCst);
    assert_eq!(submits_after_latch, 3);
    assert_eq!(waits_after_latch, 1);

    // Subsequent frames bypass readback completely.
    for _ in 0..3 {
        assert_eq!(queue.present_resource(&lit), S_OK);
    }
    assert_eq!(queue.presented_frame_count(), 6);
    assert_eq!(sink.frame_count(), 6);
    assert_eq!(host.submits.load(Ordering::SeqCst), submits_after_latch);
    assert_eq!(host.wait_fences.load(Ordering::SeqCst), waits_after_latch);

    drop(queue);
    host.assert_balanced_handles();
}

#[test]
fn first_frame_and_nonblack_transition_sync_to_async_and_drain_on_drop() {
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    sink.enable_first_frame_capture();
    sink.enable_first_nonblack_frame_capture();
    assert!(sink.needs_readback());
    assert!(sink.needs_sync_readback());

    let queue = make_queue(Arc::clone(&dyn_host));
    queue.set_frame_sink(Some(Arc::clone(&sink)));
    let black_pixels = vec![0, 0, 0, 255, 0, 0, 0, 255];
    let black = make_texture_resource(
        &host,
        &dyn_host,
        2,
        1,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(black_pixels.clone()),
    );
    let lit_pixels = vec![9, 0, 0, 255, 0, 0, 0, 255];
    let lit = make_texture_resource(
        &host,
        &dyn_host,
        2,
        1,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(lit_pixels.clone()),
    );

    // Frame 0 captures synchronously, latching first_frame and transitioning to async ring.
    assert_eq!(queue.present_resource(&black), S_OK);
    assert_eq!(
        sink.first_frame().expect("frame 0 latched").rgba8,
        black_pixels
    );
    assert!(sink.first_nonblack_frame().is_none());
    assert!(sink.needs_readback());
    assert!(!sink.needs_sync_readback());
    assert_eq!(host.submits.load(Ordering::SeqCst), 1);
    assert_eq!(host.wait_fences.load(Ordering::SeqCst), 1);

    // Frame 1 (black) and frame 2 (lit) run asynchronously with no blocking waits on Present.
    assert_eq!(queue.present_resource(&black), S_OK);
    assert_eq!(host.submits.load(Ordering::SeqCst), 2);
    assert_eq!(host.wait_fences.load(Ordering::SeqCst), 1);
    assert_eq!(queue.present_resource(&lit), S_OK);
    assert_eq!(host.submits.load(Ordering::SeqCst), 3);
    assert_eq!(host.wait_fences.load(Ordering::SeqCst), 1);

    // Dropping the queue drains the pending async ring slot and latches frame 2.
    drop(queue);
    let (idx, frame) = sink
        .first_nonblack_frame()
        .expect("non-black frame drained on queue drop");
    assert_eq!(idx, 2);
    assert_eq!(frame.rgba8, lit_pixels);
    assert!(!sink.needs_readback());
    assert_eq!(sink.readback_demand_bits(), 0);
    assert_eq!(sink.frame_count(), 3);
    host.assert_balanced_handles();
}

#[test]
fn present_x_first_nonblack_final_present_latches_on_flush_pending_readbacks() {
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    sink.enable_first_nonblack_frame_capture();
    assert!(sink.needs_readback());
    assert!(!sink.needs_sync_readback());

    let queue = make_queue(Arc::clone(&dyn_host));
    queue.set_frame_sink(Some(Arc::clone(&sink)));
    let black = make_texture_resource(
        &host,
        &dyn_host,
        2,
        1,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(vec![0, 0, 0, 255, 0, 0, 0, 255]),
    );
    let lit_pixels = vec![0, 0, 42, 255, 0, 0, 0, 255];
    let lit = make_texture_resource(
        &host,
        &dyn_host,
        2,
        1,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(lit_pixels.clone()),
    );

    let queue_ptr = queue.as_void_ptr();
    let vtbl = unsafe { &*queue.vtbl };
    let black_ptrs = [black.as_void_ptr()];
    let lit_ptrs = [lit.as_void_ptr()];
    let black_plane = D3D12XBOX_PRESENT_PLANE_PARAMETERS {
        token: 1,
        resource_count: 1,
        pp_resources: black_ptrs.as_ptr(),
        ..Default::default()
    };
    let lit_plane = D3D12XBOX_PRESENT_PLANE_PARAMETERS {
        token: 2,
        resource_count: 1,
        pp_resources: lit_ptrs.as_ptr(),
        ..Default::default()
    };

    // Present two black frames and one final non-black frame with NO later PresentX and NO Drop.
    let black_plane_addr = (&black_plane as *const D3D12XBOX_PRESENT_PLANE_PARAMETERS) as usize;
    let lit_plane_addr = (&lit_plane as *const D3D12XBOX_PRESENT_PLANE_PARAMETERS) as usize;
    assert_eq!(
        unsafe { call_present_x(queue_ptr, vtbl, 1, black_plane_addr, 0) },
        S_OK
    );
    assert_eq!(
        unsafe { call_present_x(queue_ptr, vtbl, 1, black_plane_addr, 0) },
        S_OK
    );
    assert_eq!(
        unsafe { call_present_x(queue_ptr, vtbl, 1, lit_plane_addr, 0) },
        S_OK
    );
    assert!(sink.first_nonblack_frame().is_none());

    // Flushing via FrameSink drains the live queue's async ring and latches frame 2 while the
    // queue is still alive.
    sink.flush_pending_readbacks();
    let (idx, frame) = sink
        .first_nonblack_frame()
        .expect("final non-black PresentX latched via flush_pending_readbacks");
    assert_eq!(idx, 2);
    assert_eq!(frame.rgba8, lit_pixels);
    assert!(!sink.needs_readback());
    assert_eq!(sink.readback_demand_bits(), 0);
    assert_eq!(sink.frame_count(), 3);

    // After queue drops, flush_pending_readbacks prunes the dead weak entry without panicking.
    drop(queue);
    sink.flush_pending_readbacks();
    host.assert_balanced_handles();
}

#[test]
fn swapchain_first_nonblack_final_present_latches_on_flush_pending_readbacks() {
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    sink.enable_first_nonblack_frame_capture();
    assert!(sink.needs_readback());
    assert!(!sink.needs_sync_readback());

    let factory = create_dxgi_factory4(Arc::clone(&dyn_host), Arc::clone(&sink), 0);
    let queue = make_queue(Arc::clone(&dyn_host));
    let desc = DXGI_SWAP_CHAIN_DESC1 {
        width: 2,
        height: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        buffer_count: 2,
        ..Default::default()
    };
    let mut sc_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*factory.vtbl).create_swap_chain_for_hwnd)(
            factory.as_void_ptr(),
            queue.as_void_ptr(),
            std::ptr::null_mut(),
            &desc,
            std::ptr::null(),
            std::ptr::null_mut(),
            &mut sc_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!sc_ptr.is_null());

    let sc = unsafe { &*(sc_ptr as *const IDXGISwapChain3) };
    let sc_vt = unsafe { &*sc.vtbl };
    let get_bb_tex = |buf_idx: u32| -> TextureId {
        let mut bb_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (sc_vt.get_buffer)(
                    sc_ptr,
                    buf_idx,
                    &nyxia_d3d12::com::IID_ID3D12RESOURCE,
                    &mut bb_ptr,
                )
            },
            S_OK
        );
        let tex_id = match unsafe { &*(bb_ptr as *const ID3D12Resource) }
            .state
            .inner
            .handle
        {
            ResourceHandle::Texture { id, .. } => id,
            _ => panic!("expected back-buffer texture"),
        };
        unsafe { ((*(*(bb_ptr as *const ID3D12Resource)).vtbl).unknown.release)(bb_ptr) };
        tex_id
    };

    let bb0 = get_bb_tex(0);
    let bb1 = get_bb_tex(1);
    let black_pixels = vec![0, 0, 0, 255, 0, 0, 0, 255];
    let lit_pixels = vec![77, 0, 0, 255, 0, 0, 0, 255];

    // Present black frame 0 (bb0), black frame 1 (bb1), and final non-black frame 2 (bb0) with
    // NO subsequent Present and NO swapchain Drop.
    host.set_texture_bytes(bb0, 8, 1, black_pixels.clone());
    assert_eq!(unsafe { (sc_vt.present)(sc_ptr, 0, 0) }, S_OK);
    host.set_texture_bytes(bb1, 8, 1, black_pixels);
    assert_eq!(unsafe { (sc_vt.present)(sc_ptr, 0, 0) }, S_OK);
    host.set_texture_bytes(bb0, 8, 1, lit_pixels.clone());
    assert_eq!(unsafe { (sc_vt.present)(sc_ptr, 0, 0) }, S_OK);
    assert!(sink.first_nonblack_frame().is_none());

    // Flushing via FrameSink drains the live swapchain's async ring and latches frame 2 while
    // the swapchain is still alive.
    sink.flush_pending_readbacks();
    let (idx, frame) = sink
        .first_nonblack_frame()
        .expect("final non-black swapchain Present latched via flush_pending_readbacks");
    assert_eq!(idx, 2);
    assert_eq!(frame.rgba8, lit_pixels);
    assert!(!sink.needs_readback());
    assert_eq!(sink.readback_demand_bits(), 0);
    assert_eq!(sink.frame_count(), 3);

    // Release swapchain and verify subsequent flush prunes dead flusher cleanly.
    unsafe { (sc_vt.unknown.release)(sc_ptr) };
    sink.flush_pending_readbacks();
    drop(queue);
    drop(factory);
    host.assert_balanced_handles();
}

#[test]
fn frame_sink_readback_guard_refcounts_nested_consumers_and_drains_on_drop() {
    let (host, dyn_host) = host_pair(ReadbackFaults::default());
    let sink = Arc::new(FrameSink::new());
    let queue = make_queue(Arc::clone(&dyn_host));
    queue.set_frame_sink(Some(Arc::clone(&sink)));
    let res = make_texture_resource(
        &host,
        &dyn_host,
        2,
        1,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(vec![10, 20, 30, 255, 40, 50, 60, 255]),
    );

    assert!(!sink.is_continuous_readback());
    let g1 = sink.acquire_continuous_readback();
    assert!(sink.is_continuous_readback());
    assert!(!sink.needs_sync_readback());
    let g2 = sink.acquire_continuous_readback();
    assert!(sink.is_continuous_readback());

    // Dropping inner guard keeps CONTINUOUS active.
    drop(g2);
    assert!(sink.is_continuous_readback());
    assert_eq!(queue.present_resource(&res), S_OK);
    assert_eq!(host.submits.load(Ordering::SeqCst), 1);
    assert_eq!(host.wait_fences.load(Ordering::SeqCst), 0);

    // Dropping final guard returns demand to 0; next present drains the pending frame and
    // skips submitting a new copy.
    drop(g1);
    assert!(!sink.is_continuous_readback());
    assert!(!sink.needs_readback());
    assert_eq!(queue.present_resource(&res), S_OK);
    assert_eq!(sink.latest_frame().expect("drained frame 0").frame_index, 0);
    assert_eq!(host.submits.load(Ordering::SeqCst), 1);
    assert_eq!(host.wait_fences.load(Ordering::SeqCst), 1);

    // Subsequent presents perform zero submissions and zero additional fence waits.
    assert_eq!(queue.present_resource(&res), S_OK);
    assert_eq!(host.submits.load(Ordering::SeqCst), 1);
    assert_eq!(host.wait_fences.load(Ordering::SeqCst), 1);
    assert_eq!(queue.presented_frame_count(), 3);
    assert_eq!(sink.frame_count(), 3);

    drop(queue);
    host.assert_balanced_handles();
}

/// Forwarding host that holds fence completion until the test explicitly advances each fence.
struct DelayedFenceHost {
    inner: Arc<RecordingReadbackHost>,
    completed: Mutex<HashMap<FenceId, u64>>,
    signalled: Mutex<HashMap<FenceId, u64>>,
    signalled_order: Mutex<Vec<(FenceId, u64)>>,
    wait_calls: AtomicUsize,
}

impl DelayedFenceHost {
    fn new(inner: Arc<RecordingReadbackHost>) -> Self {
        Self {
            inner,
            completed: Mutex::new(HashMap::new()),
            signalled: Mutex::new(HashMap::new()),
            signalled_order: Mutex::new(Vec::new()),
            wait_calls: AtomicUsize::new(0),
        }
    }

    fn complete_all_fences(&self) {
        let sig = self.signalled.lock().expect("signalled").clone();
        let mut comp = self.completed.lock().expect("completed");
        for (id, val) in sig {
            comp.insert(id, val);
        }
    }

    fn complete_fence(&self, id: FenceId, val: u64) {
        self.completed.lock().expect("completed").insert(id, val);
    }

    fn signalled_fences(&self) -> Vec<(FenceId, u64)> {
        self.signalled_order
            .lock()
            .expect("signalled_order")
            .clone()
    }
}

impl HostGpu for DelayedFenceHost {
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
        self.inner.destroy_buffer(buffer)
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
        self.inner.unmap_buffer(range)
    }
    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, texture: TextureId) {
        self.inner.destroy_texture(texture)
    }
    fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.inner.texture_desc(texture)
    }
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, view: TextureViewId) {
        self.inner.destroy_texture_view(view)
    }
    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap)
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
        self.inner.descriptors_written(range)
    }
    fn create_root_signature(&self, desc: &RootSignatureDesc<'_>) -> GpuResult<RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, signature: RootSignatureId) {
        self.inner.destroy_root_signature(signature)
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline)
    }
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        self.inner.destroy_compute_pipeline(pipeline)
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, list: CommandListId) {
        self.inner.destroy_command_list(list)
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
        start_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(list, start_slot, views)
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
        let id = self.inner.create_fence(initial_value)?;
        self.completed
            .lock()
            .expect("completed")
            .insert(id, initial_value);
        Ok(id)
    }
    fn destroy_fence(&self, fence: FenceId) {
        self.completed.lock().expect("completed").remove(&fence);
        self.signalled.lock().expect("signalled").remove(&fence);
        self.inner.destroy_fence(fence);
    }
    fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
        Ok(*self
            .completed
            .lock()
            .expect("completed")
            .get(&fence)
            .unwrap_or(&0))
    }
    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        let res = self.inner.submit(desc);
        if res.is_ok()
            && let Some(signal) = desc.signal
        {
            self.signalled
                .lock()
                .expect("signalled")
                .insert(signal.fence, signal.value);
            self.signalled_order
                .lock()
                .expect("signalled_order")
                .push((signal.fence, signal.value));
        }
        res
    }
    fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.wait_calls.fetch_add(1, Ordering::SeqCst);
        self.completed
            .lock()
            .expect("completed")
            .insert(fence, value);
        self.inner.wait_fence(fence, value, timeout_ns)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.complete_all_fences();
        self.inner.wait_idle()
    }
    fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, swapchain: SwapchainId) {
        self.inner.destroy_swapchain(swapchain)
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
fn async_ring_readback_nonblocking_fifo_and_shutdown_drain() {
    let base = Arc::new(RecordingReadbackHost::new(ReadbackFaults::default()));
    let delayed = Arc::new(DelayedFenceHost::new(Arc::clone(&base)));
    let dyn_host: Arc<dyn HostGpu> = delayed.clone();
    let sink = Arc::new(FrameSink::new());
    let _rb = sink.acquire_continuous_readback();

    let queue = make_queue(Arc::clone(&dyn_host));
    queue.set_frame_sink(Some(Arc::clone(&sink)));

    let p0 = vec![10, 0, 0, 255];
    let p1 = vec![0, 20, 0, 255];
    let p2 = vec![0, 0, 30, 255];
    let t0 = make_texture_resource(
        &base,
        &dyn_host,
        1,
        1,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(p0.clone()),
    );
    let t1 = make_texture_resource(
        &base,
        &dyn_host,
        1,
        1,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(p1.clone()),
    );
    let t2 = make_texture_resource(
        &base,
        &dyn_host,
        1,
        1,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        1,
        3,
        Some(p2.clone()),
    );

    // Frame 0 submits to slot 0 with zero waits.
    assert_eq!(queue.present_resource(&t0), S_OK);
    assert_eq!(queue.presented_frame_count(), 1);
    assert_eq!(sink.frame_count(), 0);
    assert_eq!(delayed.wait_calls.load(Ordering::SeqCst), 0);

    // Frame 1 submits to slot 1 with zero waits (slot 0 still pending).
    assert_eq!(queue.present_resource(&t1), S_OK);
    assert_eq!(queue.presented_frame_count(), 2);
    assert_eq!(sink.frame_count(), 0);
    assert_eq!(delayed.wait_calls.load(Ordering::SeqCst), 0);

    // Simulate out-of-order GPU completion: slot 1 completes before slot 0.
    // Presenting frame 2 must wait on slot 0 (1 wait call) and publish frame 0 then frame 1
    // in strict FIFO order without ever publishing frame 1 ahead of frame 0.
    let fences = delayed.signalled_fences();
    assert_eq!(fences.len(), 2);
    let (slot0_fence, slot0_val) = fences[0];
    let (slot1_fence, slot1_val) = fences[1];
    assert_ne!(slot0_fence, slot1_fence);
    delayed.complete_fence(slot1_fence, slot1_val);

    assert_eq!(queue.present_resource(&t2), S_OK);
    assert_eq!(queue.presented_frame_count(), 3);
    assert_eq!(delayed.wait_calls.load(Ordering::SeqCst), 1);
    assert_eq!(sink.frame_count(), 2);
    let latest = sink.latest_frame().expect("frame 1 should be latest");
    assert_eq!(latest.frame_index, 1);
    assert_eq!(latest.rgba8, p1);
    let _ = (slot0_fence, slot0_val);

    // Dropping the queue drains frame 2 cleanly in order with zero leaked handles.
    drop(queue);
    assert_eq!(sink.frame_count(), 3);
    let drained = sink.latest_frame().expect("frame 2 drained on drop");
    assert_eq!(drained.frame_index, 2);
    assert_eq!(drained.rgba8, p2);
    assert_eq!(delayed.wait_calls.load(Ordering::SeqCst), 2);
    base.assert_balanced_handles();
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD (RX 7900 XTX 4K PresentX readback benchmark)"]
fn bench_present_x_4k_rgba8_readback_modes() {
    use gantry_host::context::Context;
    use gantry_host::vkhost::VkHost;
    use std::time::Instant;

    const WIDTH: u32 = 3840;
    const HEIGHT: u32 = 2160;
    const WARMUP: usize = 5;
    const ITERS_SYNC: usize = 40;
    const ITERS_FAST: usize = 500;
    const ITERS_ASYNC: usize = 40;

    let ctx = Context::new(false, None, None).expect("Vulkan context");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter = host.adapter_info().name.clone();

    let tex_desc = TextureDesc::texture_2d(
        WIDTH,
        HEIGHT,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            render_target: true,
            copy_source: true,
            copy_dest: true,
            ..Default::default()
        },
    )
    .in_memory(MemoryClass::Device)
    .starting_in(ResourceState::Common);
    let tex_id = host.create_texture(&tex_desc).expect("4K texture");
    // Explicitly clear the 4K texture to opaque black so FIRST_NONBLACK stays active on every
    // iteration of the baseline sync readback measurement.
    {
        use gantry_host_api::resource::{SubresourceRange, TextureAspect, TextureViewDimension};
        let view = host
            .create_texture_view(&TextureViewDesc {
                texture: tex_id,
                format: Format::R8G8B8A8Unorm,
                dimension: TextureViewDimension::D2,
                aspect: TextureAspect::Color,
                base_mip: 0,
                mip_count: 1,
                base_layer: 0,
                layer_count: 1,
            })
            .expect("4K RTV");
        let cmd = host
            .create_command_list(CommandListKind::Graphics)
            .expect("clear cmdlist");
        let range = SubresourceRange::whole(TextureAspect::Color, 1, 1);
        host.begin_command_list(cmd).expect("begin");
        host.barriers(
            cmd,
            &[Barrier::texture(
                tex_id,
                range,
                ResourceState::Common,
                ResourceState::RenderTarget,
            )],
        )
        .expect("barrier to RT");
        host.clear_render_target(cmd, view, [0.0, 0.0, 0.0, 1.0])
            .expect("clear");
        host.barriers(
            cmd,
            &[Barrier::texture(
                tex_id,
                range,
                ResourceState::RenderTarget,
                ResourceState::Common,
            )],
        )
        .expect("barrier to Common");
        host.end_command_list(cmd).expect("end");
        host.submit(&SubmitDesc::new(&[cmd])).expect("submit clear");
        host.wait_idle().expect("wait clear");
        host.destroy_command_list(cmd);
        host.destroy_texture_view(view);
    }
    let d3d_desc = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        u64::from(WIDTH),
        HEIGHT,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    );
    let tracker = Arc::new(UploadTracker::default());
    let res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: tex_id,
            format: Format::R8G8B8A8Unorm,
        },
        d3d_desc,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        &tracker,
    );
    let resources = [res.as_void_ptr()];
    let plane0 = D3D12XBOX_PRESENT_PLANE_PARAMETERS {
        token: 1,
        resource_count: 1,
        pp_resources: resources.as_ptr(),
        ..Default::default()
    };

    let measure = |label: &str,
                   iters: usize,
                   configure: &dyn Fn(
        &Arc<FrameSink>,
    ) -> Option<nyxia_d3d12::dxgi::FrameSinkReadbackGuard>| {
        let sink = Arc::new(FrameSink::new());
        let _guard = configure(&sink);
        let queue = {
            let _queue_lock = QUEUE_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
            new_command_queue_for_origin(
                Arc::clone(&host),
                Arc::clone(&tracker),
                D3D12_COMMAND_QUEUE_DESC::default(),
                DeviceOrigin::Xbox,
            )
        };
        queue.set_frame_sink(Some(Arc::clone(&sink)));
        let vtbl = unsafe { &*queue.vtbl };
        let qp = queue.as_void_ptr();
        let p_plane = (&plane0 as *const D3D12XBOX_PRESENT_PLANE_PARAMETERS) as usize;

        for _ in 0..WARMUP {
            let hr = unsafe { call_present_x(qp, vtbl, 1, p_plane, 0) };
            assert_eq!(hr, S_OK);
        }
        let mut samples_ms = Vec::with_capacity(iters);
        let t_start = Instant::now();
        for _ in 0..iters {
            let t0 = Instant::now();
            let hr = unsafe { call_present_x(qp, vtbl, 1, p_plane, 0) };
            assert_eq!(hr, S_OK);
            samples_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let total_s = t_start.elapsed().as_secs_f64();
        let _ = queue.flush_readback();
        let _ = host.wait_idle();
        samples_ms.sort_by(|a, b| a.total_cmp(b));
        let pct = |p: f64| -> f64 {
            let idx = ((samples_ms.len() as f64 - 1.0) * p).round() as usize;
            samples_ms[idx.min(samples_ms.len() - 1)]
        };
        let fps = (iters as f64) / total_s.max(1e-9);
        println!(
            "[{adapter}] 3840x2160 RGBA8 PresentX ({label}): iters={iters} total_s={total_s:.4} fps={fps:.2} p50_ms={:.4} p95_ms={:.4} p99_ms={:.4}",
            pct(0.50),
            pct(0.95),
            pct(0.99),
        );
        drop(queue);
    };

    // Baseline sync readback: FIRST_NONBLACK on a zero-initialized (black) 4K texture executes
    // StagingReadback::readback_texture_rgba8 synchronously on every frame.
    measure("baseline_sync_readback", ITERS_SYNC, &|sink| {
        sink.enable_first_nonblack_frame_capture();
        None
    });

    // Zero-readback fast path: default FrameSink (demand == 0).
    measure("readback_off_fast_path", ITERS_FAST, &|_sink| None);

    // Async 2-slot ring readback: continuous GUI demand guard.
    measure("async_2slot_ring_readback", ITERS_ASYNC, &|sink| {
        Some(sink.acquire_continuous_readback())
    });

    drop(res);
    let _ = host.wait_idle();
}
