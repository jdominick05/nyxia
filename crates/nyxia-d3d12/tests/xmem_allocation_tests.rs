//! Synthetic tests for guest XMem-backed committed resources (slots 27 and 127),
//! zero-copy host buffer import, ownership/rollback, footprint arithmetic, and app-facing
//! allocator wiring.
//!
//! All fixtures, descriptors, pointers, allocators, and callbacks are synthetic; no game
//! data or external binaries are used.

use nyxia_d3d12::nyxia_guest_fn_ptr;
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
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
    BufferDesc, GpuAddress, HostToken, MappedRange, MemoryClass, MemoryHeapDesc, TextureDesc,
    TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

use nyxia_d3d12::com::{
    E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY, GUID, HRESULT, IID_ID3D12DEVICE,
    IID_ID3D12RESOURCE, IUnknownVtbl, S_FALSE, S_OK,
};
use nyxia_d3d12::exports::{GuestAllocationOutcome, GuestResourceAllocator};
use nyxia_d3d12::resource::ID3D12Resource;
use nyxia_d3d12::trace::guid_to_bytes;
use nyxia_d3d12::types::{
    D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_UNDEFINED,
    D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_FLAGS,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_ALLOCATION_INFO,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
    D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATES,
    DXGI_FORMAT_A8_UNORM, DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_BC3_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_R9G9B9E5_SHAREDEXP, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
    d3d12_committed_resource_footprint, d3d12_guest_committed_resource_attributes, dxgi_to_format,
};
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, win64_d3d12_create_device, win64_d3d12_xbox_create_device,
};

// ---------------------------------------------------------------------------
// Forwarding helper for the recording HostGpu wrapper
// ---------------------------------------------------------------------------

macro_rules! forward_hostgpu_rest {
    () => {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }

        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }

        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.buffer_desc_impl(buffer)
        }

        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            self.map_buffer_impl(buffer, offset, size)
        }

        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.unmap_buffer_impl(range);
        }

        fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
            self.texture_desc_impl(texture)
        }

        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            self.create_texture_view_impl(desc)
        }

        fn destroy_texture_view(&self, view: TextureViewId) {
            self.inner.destroy_texture_view(view);
        }

        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }

        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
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

        fn barriers(&self, _list: CommandListId, _barriers: &[Barrier]) -> GpuResult<()> {
            Ok(())
        }

        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }

        fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }

        fn copy_buffer_to_texture(
            &self,
            _list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            let data = self
                .buffers
                .lock()
                .unwrap()
                .get(&copy.buffer)
                .map(|b| b.data.clone())
                .unwrap_or_default();
            self.copied_b2t.lock().unwrap().push((*copy, data));
            Ok(())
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

        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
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

        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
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
            self.create_heap_impl(desc)
        }

        fn destroy_heap(&self, heap: HeapId) {
            self.destroy_heap_impl(heap);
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
            self.create_placed_texture_impl(heap, offset, desc)
        }

        fn create_reserved_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.create_reserved_texture_impl(desc)
        }
    };
}

struct HostBuffer {
    desc: BufferDesc,
    data: Vec<u8>,
    mapped: Option<(u64, u64)>,
    imported: bool,
}

struct RecordingHost {
    inner: MockHost,
    features: Features,
    token: HostToken,
    events: Arc<Mutex<Vec<String>>>,
    buffers: Mutex<HashMap<BufferId, HostBuffer>>,
    textures: Mutex<HashMap<TextureId, TextureDesc>>,
    next_buffer: AtomicU32,
    next_texture: AtomicU32,
    next_texture_view: AtomicU32,
    created_buffers: Mutex<Vec<BufferDesc>>,
    created_textures: Mutex<Vec<TextureDesc>>,
    created_texture_views: Mutex<Vec<TextureViewDesc>>,
    destroyed_buffers: Mutex<Vec<BufferId>>,
    destroyed_textures: Mutex<Vec<TextureId>>,
    copied_b2t: Mutex<Vec<(BufferTextureCopy, Vec<u8>)>>,
    import_calls: Mutex<Vec<(BufferDesc, usize)>>,
    import_alignment: Mutex<Option<u64>>,
    fail_import: Mutex<Option<GpuError>>,
    fail_create_buffer: Mutex<Option<GpuError>>,
    fail_create_texture: Mutex<Option<GpuError>>,
    fail_wait_idle: AtomicBool,
    wait_idle_calls: AtomicUsize,
    map_buffer_calls: AtomicUsize,
    unmap_buffer_calls: AtomicUsize,
}

impl RecordingHost {
    fn new(events: Arc<Mutex<Vec<String>>>) -> Self {
        let inner = MockHost::new();
        let features = *inner.features();
        Self {
            inner,
            features,
            token: HostToken::new(0x5359_4E54_484F_5354),
            events,
            buffers: Mutex::new(HashMap::new()),
            textures: Mutex::new(HashMap::new()),
            next_buffer: AtomicU32::new(0),
            next_texture: AtomicU32::new(0),
            next_texture_view: AtomicU32::new(0),
            created_buffers: Mutex::new(Vec::new()),
            created_textures: Mutex::new(Vec::new()),
            created_texture_views: Mutex::new(Vec::new()),
            destroyed_buffers: Mutex::new(Vec::new()),
            destroyed_textures: Mutex::new(Vec::new()),
            copied_b2t: Mutex::new(Vec::new()),
            import_calls: Mutex::new(Vec::new()),
            import_alignment: Mutex::new(None),
            fail_import: Mutex::new(None),
            fail_create_buffer: Mutex::new(None),
            fail_create_texture: Mutex::new(None),
            fail_wait_idle: AtomicBool::new(false),
            wait_idle_calls: AtomicUsize::new(0),
            map_buffer_calls: AtomicUsize::new(0),
            unmap_buffer_calls: AtomicUsize::new(0),
        }
    }

    fn with_placed_and_sparse(events: Arc<Mutex<Vec<String>>>) -> Self {
        let mut host = Self::new(events);
        host.features.placed_resources = true;
        host.features.sparse_resources = true;
        host
    }

    fn mint_buffer(&self) -> BufferId {
        BufferId::new(self.next_buffer.fetch_add(1, Ordering::Relaxed), 1)
    }

    fn mint_texture(&self) -> TextureId {
        TextureId::new(self.next_texture.fetch_add(1, Ordering::Relaxed), 1)
    }

    fn mint_texture_view(&self) -> TextureViewId {
        TextureViewId::new(self.next_texture_view.fetch_add(1, Ordering::Relaxed), 1)
    }

    fn create_texture_view_impl(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.created_texture_views.lock().unwrap().push(*desc);
        if self.textures.lock().unwrap().contains_key(&desc.texture) {
            Ok(self.mint_texture_view())
        } else {
            self.inner.create_texture_view(desc)
        }
    }

    fn create_heap_impl(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
        if self.features.placed_resources {
            Ok(HeapId::new(0, 1))
        } else {
            self.inner.create_heap(desc)
        }
    }

    fn destroy_heap_impl(&self, heap: HeapId) {
        if !self.features.placed_resources {
            self.inner.destroy_heap(heap);
        }
    }

    fn create_placed_texture_impl(
        &self,
        _heap: HeapId,
        _offset: u64,
        desc: &TextureDesc,
    ) -> GpuResult<TextureId> {
        self.created_textures.lock().unwrap().push(*desc);
        self.log("create_placed_texture");
        let id = self.mint_texture();
        self.textures.lock().unwrap().insert(id, *desc);
        Ok(id)
    }

    fn create_reserved_texture_impl(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.created_textures.lock().unwrap().push(*desc);
        self.log("create_reserved_texture");
        let id = self.mint_texture();
        self.textures.lock().unwrap().insert(id, *desc);
        Ok(id)
    }

    fn log(&self, event: &str) {
        self.events
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(event.to_string());
    }

    fn set_import_alignment(&self, alignment: Option<u64>) {
        *self.import_alignment.lock().unwrap() = alignment;
    }

    fn set_fail_import(&self, error: Option<GpuError>) {
        *self.fail_import.lock().unwrap() = error;
    }

    fn set_fail_create_buffer(&self, error: Option<GpuError>) {
        *self.fail_create_buffer.lock().unwrap() = error;
    }

    fn set_fail_create_texture(&self, error: Option<GpuError>) {
        *self.fail_create_texture.lock().unwrap() = error;
    }

    fn set_fail_wait_idle(&self, fail: bool) {
        self.fail_wait_idle.store(fail, Ordering::Release);
    }

    fn buffer_address_for_index(index: u32) -> u64 {
        0x1000_0000 + u64::from(index) * 0x1_0000
    }

    fn buffer_desc_impl(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
        self.buffers
            .lock()
            .unwrap()
            .get(&buffer)
            .map(|entry| entry.desc)
            .ok_or(GpuError::InvalidHandle)
    }

    fn texture_desc_impl(&self, texture: TextureId) -> GpuResult<TextureDesc> {
        self.textures
            .lock()
            .unwrap()
            .get(&texture)
            .copied()
            .ok_or(GpuError::InvalidHandle)
    }

    fn map_buffer_impl(
        &self,
        buffer: BufferId,
        offset: u64,
        size: u64,
    ) -> GpuResult<MappedRange<'_>> {
        self.map_buffer_calls.fetch_add(1, Ordering::Relaxed);
        self.log("map_buffer");
        let mut buffers = self.buffers.lock().unwrap();
        let entry = buffers.get_mut(&buffer).ok_or(GpuError::InvalidHandle)?;
        if entry.imported {
            return Err(GpuError::Unsupported(
                "imported test buffer is mapped directly",
            ));
        }
        if !entry.desc.memory.is_host_visible() {
            return Err(GpuError::Unsupported("not host visible"));
        }
        if size == 0 {
            return Err(GpuError::InvalidArgument("zero-size mapping"));
        }
        let end = offset.checked_add(size).ok_or(GpuError::OutOfRange)?;
        if end > entry.desc.size || end as usize > entry.data.len() {
            return Err(GpuError::OutOfRange);
        }
        if entry.mapped.is_some() {
            return Err(GpuError::InvalidArgument("already mapped"));
        }
        entry.mapped = Some((offset, size));
        let address = entry.data.as_ptr() as usize + offset as usize;
        // SAFETY: `entry.data` remains allocated in the map until unmap and is exclusively
        // windowed while mapped; token is this host's identity.
        Ok(unsafe { MappedRange::new(buffer, offset, size, address, self.token) })
    }

    fn unmap_buffer_impl(&self, range: MappedRange<'_>) {
        self.unmap_buffer_calls.fetch_add(1, Ordering::Relaxed);
        self.log("unmap_buffer");
        if range.host() != self.token {
            return;
        }
        let mut buffers = self.buffers.lock().unwrap();
        if let Some(entry) = buffers.get_mut(&range.buffer())
            && entry.mapped == Some((range.offset(), range.len()))
        {
            entry.mapped = None;
        }
    }
}

impl HostGpu for RecordingHost {
    forward_hostgpu_rest!();

    fn features(&self) -> &Features {
        &self.features
    }

    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.created_buffers.lock().unwrap().push(*desc);
        self.log("create_buffer");
        if let Some(error) = *self.fail_create_buffer.lock().unwrap() {
            return Err(error);
        }
        if desc.size == 0 {
            return Err(GpuError::InvalidArgument("zero-size buffer"));
        }
        let id = self.mint_buffer();
        self.buffers.lock().unwrap().insert(
            id,
            HostBuffer {
                desc: *desc,
                data: vec![0u8; desc.size as usize],
                mapped: None,
                imported: false,
            },
        );
        Ok(id)
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        self.destroyed_buffers.lock().unwrap().push(buffer);
        self.log("destroy_buffer");
        self.buffers.lock().unwrap().remove(&buffer);
    }

    unsafe fn import_host_buffer(&self, desc: &BufferDesc, host_ptr: usize) -> GpuResult<BufferId> {
        self.import_calls.lock().unwrap().push((*desc, host_ptr));
        self.log("import_host_buffer");
        if let Some(error) = *self.fail_import.lock().unwrap() {
            return Err(error);
        }
        let id = self.mint_buffer();
        self.buffers.lock().unwrap().insert(
            id,
            HostBuffer {
                desc: *desc,
                data: Vec::new(),
                mapped: None,
                imported: true,
            },
        );
        Ok(id)
    }

    fn host_memory_import_alignment(&self) -> Option<u64> {
        *self.import_alignment.lock().unwrap()
    }

    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        if self.buffers.lock().unwrap().contains_key(&buffer) {
            Ok(Self::buffer_address_for_index(buffer.index()))
        } else {
            Err(GpuError::InvalidHandle)
        }
    }

    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.created_textures.lock().unwrap().push(*desc);
        self.log("create_texture");
        if let Some(error) = *self.fail_create_texture.lock().unwrap() {
            return Err(error);
        }
        let id = self.mint_texture();
        self.textures.lock().unwrap().insert(id, *desc);
        Ok(id)
    }

    fn destroy_texture(&self, texture: TextureId) {
        self.destroyed_textures.lock().unwrap().push(texture);
        self.log("destroy_texture");
        self.textures.lock().unwrap().remove(&texture);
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
        if descriptors
            .iter()
            .any(|d| matches!(d, Descriptor::Texture(_) | Descriptor::StorageTexture(_)))
            && !self.created_texture_views.lock().unwrap().is_empty()
        {
            Ok(())
        } else {
            self.inner.write_descriptors(heap, first, descriptors)
        }
    }

    fn descriptors_written(&self, range: DescriptorRange) {
        self.inner.descriptors_written(range);
    }

    fn wait_idle(&self) -> GpuResult<()> {
        self.wait_idle_calls.fetch_add(1, Ordering::Relaxed);
        self.log("wait_idle");
        if self.fail_wait_idle.load(Ordering::Acquire) {
            Err(GpuError::DeviceLost)
        } else {
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// Recording guest allocator
// ---------------------------------------------------------------------------

type AllocCallback = Arc<dyn Fn(usize, u64) + Send + Sync>;

struct AllocatorState {
    outcomes: VecDeque<GuestAllocationOutcome>,
    allocations: Vec<(usize, u64)>,
    frees: Vec<(usize, u64)>,
    on_allocate: Option<AllocCallback>,
    on_free: Option<AllocCallback>,
}

struct RecordingAllocator {
    state: Mutex<AllocatorState>,
    events: Arc<Mutex<Vec<String>>>,
}

impl RecordingAllocator {
    fn new(
        outcomes: impl IntoIterator<Item = GuestAllocationOutcome>,
        events: Arc<Mutex<Vec<String>>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(AllocatorState {
                outcomes: outcomes.into_iter().collect(),
                allocations: Vec::new(),
                frees: Vec::new(),
                on_allocate: None,
                on_free: None,
            }),
            events,
        })
    }

    fn set_on_allocate(&self, callback: Option<AllocCallback>) {
        self.state.lock().unwrap().on_allocate = callback;
    }

    fn set_on_free(&self, callback: Option<AllocCallback>) {
        self.state.lock().unwrap().on_free = callback;
    }

    fn allocations(&self) -> Vec<(usize, u64)> {
        self.state.lock().unwrap().allocations.clone()
    }

    fn frees(&self) -> Vec<(usize, u64)> {
        self.state.lock().unwrap().frees.clone()
    }
}

impl GuestResourceAllocator for RecordingAllocator {
    fn allocate(&self, size: usize, attributes: u64) -> GuestAllocationOutcome {
        self.events
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push("allocate".to_string());
        let (outcome, callback) = {
            let mut state = self.state.lock().unwrap();
            state.allocations.push((size, attributes));
            let outcome = state
                .outcomes
                .pop_front()
                .unwrap_or(GuestAllocationOutcome::Skipped);
            (outcome, state.on_allocate.clone())
        };
        if let Some(callback) = callback {
            callback(size, attributes);
        }
        outcome
    }

    fn free(&self, address: usize, attributes: u64) {
        self.events
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push("free".to_string());
        let callback = {
            let mut state = self.state.lock().unwrap();
            state.frees.push((address, attributes));
            state.on_free.clone()
        };
        if let Some(callback) = callback {
            callback(address, attributes);
        }
    }
}

// ---------------------------------------------------------------------------
// Device/slot invocation helpers
// ---------------------------------------------------------------------------

type Slot27Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *const D3D12_HEAP_PROPERTIES,
        D3D12_HEAP_FLAGS,
        *const D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_STATES,
        *const c_void,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT
);

type Slot127Fn = nyxia_guest_fn_ptr!(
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

fn create_device_ptr(
    host: Arc<RecordingHost>,
    allocator: Option<Arc<RecordingAllocator>>,
    xbox_origin: bool,
) -> *mut c_void {
    let host: Arc<dyn HostGpu> = host;
    let allocator: Option<Arc<dyn GuestResourceAllocator>> =
        allocator.map(|allocator| allocator as Arc<dyn GuestResourceAllocator>);
    let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    let ctx = match allocator {
        Some(allocator) => ctx.with_guest_resource_allocator(allocator),
        None => ctx,
    };
    let _guard = ctx.enter();
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    if xbox_origin {
        let riid = guid_to_bytes(&IID_ID3D12DEVICE);
        // SAFETY: synthetic call with static IID bytes and writable out pointer.
        let hr = unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &riid,
                &mut dev_ptr,
            )
        };
        assert_eq!(hr, S_OK);
    } else {
        // SAFETY: synthetic call with static IID and writable out pointer.
        let hr = unsafe {
            win64_d3d12_create_device(
                std::ptr::null_mut(),
                0xB000,
                &IID_ID3D12DEVICE,
                &mut dev_ptr,
            )
        };
        assert_eq!(hr, S_OK);
    }
    assert!(!dev_ptr.is_null());
    dev_ptr
}

unsafe fn com_release(ptr: *mut c_void) -> u32 {
    // SAFETY: caller passes a live COM object pointer whose first word is a vtable pointer.
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) }
}

fn slot27_fn(dev_ptr: *mut c_void) -> Slot27Fn {
    let vtbl = unsafe { *(dev_ptr as *const *const usize) };
    let raw = unsafe { *vtbl.add(27) };
    assert_ne!(raw, 0);
    unsafe { std::mem::transmute::<usize, Slot27Fn>(raw) }
}

fn slot127_fn(dev_ptr: *mut c_void) -> Slot127Fn {
    let vtbl = unsafe { *(dev_ptr as *const *const usize) };
    let raw = unsafe { *vtbl.add(127) };
    assert_ne!(raw, 0);
    unsafe { std::mem::transmute::<usize, Slot127Fn>(raw) }
}

fn call_slot27(
    dev_ptr: *mut c_void,
    hp: &D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    riid: Option<&GUID>,
) -> (HRESULT, *mut c_void) {
    let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
    let hr = unsafe {
        slot27_fn(dev_ptr)(
            dev_ptr,
            hp as *const D3D12_HEAP_PROPERTIES,
            heap_flags,
            desc as *const D3D12_RESOURCE_DESC,
            state,
            std::ptr::null(),
            riid.map_or(std::ptr::null(), |guid| guid as *const GUID),
            &mut out,
        )
    };
    (hr, out)
}

fn call_slot127(
    dev_ptr: *mut c_void,
    hp: &D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    desc: &D3D12_RESOURCE_DESC,
    layout: D3D12_BARRIER_LAYOUT,
    riid: Option<&GUID>,
) -> (HRESULT, *mut c_void) {
    let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
    let hr = unsafe {
        slot127_fn(dev_ptr)(
            dev_ptr,
            hp as *const D3D12_HEAP_PROPERTIES as usize,
            heap_flags as usize,
            desc as *const D3D12_RESOURCE_DESC as usize,
            layout as usize,
            0,
            0,
            0,
            0usize,
            riid.map_or(std::ptr::null(), |guid| guid as *const GUID) as usize,
            &mut out as *mut *mut c_void as usize,
        ) as HRESULT
    };
    (hr, out)
}

fn call_committed(
    dev_ptr: *mut c_void,
    xbox_origin: bool,
    hp: &D3D12_HEAP_PROPERTIES,
    desc: &D3D12_RESOURCE_DESC,
    riid: Option<&GUID>,
) -> (HRESULT, *mut c_void) {
    if xbox_origin {
        let layout = if desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            D3D12_BARRIER_LAYOUT_UNDEFINED
        } else {
            D3D12_BARRIER_LAYOUT_COMMON
        };
        call_slot127(dev_ptr, hp, D3D12_HEAP_FLAG_NONE, desc, layout, riid)
    } else {
        call_slot27(
            dev_ptr,
            hp,
            D3D12_HEAP_FLAG_NONE,
            desc,
            D3D12_RESOURCE_STATE_COMMON,
            riid,
        )
    }
}

fn resource_map(ptr: *mut c_void) -> (HRESULT, *mut c_void) {
    let res = unsafe { &*(ptr as *const ID3D12Resource) };
    let mut data: *mut c_void = std::ptr::null_mut();
    let hr = unsafe { ((*res.vtbl).map)(ptr, 0, std::ptr::null(), &mut data) };
    (hr, data)
}

fn resource_unmap(ptr: *mut c_void) {
    let res = unsafe { &*(ptr as *const ID3D12Resource) };
    unsafe { ((*res.vtbl).unmap)(ptr, 0, std::ptr::null()) };
}

fn resource_gpu_va(ptr: *mut c_void) -> u64 {
    let res = unsafe { &*(ptr as *const ID3D12Resource) };
    unsafe { ((*res.vtbl).get_gpu_virtual_address)(ptr) }
}

fn bogus_guid() -> GUID {
    GUID::new(0x0123_4567, 0x89ab, 0xcdef, [1, 2, 3, 4, 5, 6, 7, 8])
}

fn heap_props(ty: u32) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES::new(ty)
}

fn buffer_desc(width: u64, usage_flags: u32) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC::buffer(width, usage_flags)
}

fn expected_buffer_attrs(width: u64) -> (u64, u64) {
    let footprint = d3d12_committed_resource_footprint(&buffer_desc(width, 0)).unwrap();
    (
        footprint,
        d3d12_guest_committed_resource_attributes(footprint),
    )
}

struct AlignedBacking {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

impl AlignedBacking {
    fn new(size: usize, align: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(size, align).unwrap();
        // SAFETY: layout is non-zero with power-of-two alignment.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null());
        Self { ptr, layout }
    }

    fn as_ptr(&self) -> *const u8 {
        self.ptr
    }
}

impl Drop for AlignedBacking {
    fn drop(&mut self) {
        // SAFETY: `ptr` was allocated with this exact layout and is released once.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

fn aligned_backing() -> AlignedBacking {
    AlignedBacking::new(131_072, 65_536)
}

// ---------------------------------------------------------------------------
// Footprint / attribute arithmetic tests
// ---------------------------------------------------------------------------

#[test]
fn committed_resource_footprint_formats_arrays_mips_msaa_and_overflow() {
    // Buffer footprints align width (zero guarded) to 64 KiB.
    assert_eq!(
        d3d12_committed_resource_footprint(&buffer_desc(1, 0)),
        Some(65_536)
    );
    assert_eq!(
        d3d12_committed_resource_footprint(&buffer_desc(0, 0)),
        Some(65_536)
    );
    assert_eq!(
        d3d12_committed_resource_footprint(&buffer_desc(16_384, 0)),
        Some(65_536)
    );
    assert_eq!(
        d3d12_committed_resource_footprint(&buffer_desc(65_537, 0)),
        Some(131_072)
    );
    assert_eq!(
        d3d12_committed_resource_footprint(&buffer_desc(u64::MAX, 0)),
        None
    );

    let attrs_small = d3d12_guest_committed_resource_attributes(65_536);
    assert_eq!(attrs_small, (128u64 << 16) | 0x4000);
    let attrs_large = d3d12_guest_committed_resource_attributes(2 * 1024 * 1024);
    assert_eq!(attrs_large, (128u64 << 16) | 0x8000);
    assert_eq!(attrs_small & 0x00FF_0000, 128u64 << 16);

    // 4K RGBA8 single mip with MSAA/array size one.
    let mut desc_4k = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        3840,
        2160,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    );
    desc_4k.mip_levels = 1;
    let f4k = d3d12_committed_resource_footprint(&desc_4k).unwrap();
    assert_eq!(f4k, 33_226_752);
    assert_eq!(
        d3d12_guest_committed_resource_attributes(f4k),
        (128u64 << 16) | 0x8000
    );
    let pool = 67_108_864u64;
    let usage = f4k * 2;
    assert_eq!(usage, 66_453_504);
    assert_eq!(pool - usage, 655_360);
    assert!(pool - usage < 2_097_152);
    assert_eq!(f4k % D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, 0);

    // Explicit mip count vs full mip chain.
    let mut desc_mips = desc_4k;
    desc_mips.mip_levels = 2;
    let f4k_two_mips = d3d12_committed_resource_footprint(&desc_mips).unwrap();
    assert_eq!(f4k_two_mips, 33_226_752 + 8_323_072);

    let mut desc_small_mips =
        D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_R8G8B8A8_UNORM, 4, 4, D3D12_RESOURCE_FLAG_NONE);
    desc_small_mips.mip_levels = 0; // full chain 4x4 -> 2x2 -> 1x1
    assert_eq!(
        d3d12_committed_resource_footprint(&desc_small_mips),
        Some(3 * 65_536)
    );
    desc_small_mips.mip_levels = 2;
    assert_eq!(
        d3d12_committed_resource_footprint(&desc_small_mips),
        Some(2 * 65_536)
    );

    // 1D texture.
    let mut desc_1d = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1024,
        1,
        D3D12_RESOURCE_FLAG_NONE,
    );
    desc_1d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    assert_eq!(d3d12_committed_resource_footprint(&desc_1d), Some(65_536));

    // 3D texture depth accounted per mip.
    let mut desc_3d = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        64,
        64,
        D3D12_RESOURCE_FLAG_NONE,
    );
    desc_3d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    desc_3d.depth_or_array_size = 4;
    assert_eq!(d3d12_committed_resource_footprint(&desc_3d), Some(65_536));

    // 2D array multiplies identical slice footprint by array size.
    let mut desc_array = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        256,
        256,
        D3D12_RESOURCE_FLAG_NONE,
    );
    desc_array.depth_or_array_size = 3;
    assert_eq!(
        d3d12_committed_resource_footprint(&desc_array),
        Some(3 * 262_144)
    );

    // MSAA scales by sample count; zero sample count defensively becomes one.
    let mut desc_msaa = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        256,
        256,
        D3D12_RESOURCE_FLAG_NONE,
    );
    desc_msaa.sample_desc = DXGI_SAMPLE_DESC {
        count: 4,
        quality: 0,
    };
    assert_eq!(
        d3d12_committed_resource_footprint(&desc_msaa),
        Some(1_048_576)
    );
    desc_msaa.sample_desc.count = 0;
    assert_eq!(
        d3d12_committed_resource_footprint(&desc_msaa),
        Some(262_144)
    );

    // Non-256-multiple row pitch rounds to 256-byte pitch, then 64 KiB placement.
    let desc_pitch = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        1000,
        500,
        D3D12_RESOURCE_FLAG_NONE,
    );
    assert_eq!(
        d3d12_committed_resource_footprint(&desc_pitch),
        Some(2_097_152)
    );

    // Block-compressed formats use 4x4 blocks.
    let mut bc1 =
        D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_BC1_UNORM, 512, 512, D3D12_RESOURCE_FLAG_NONE);
    bc1.mip_levels = 1;
    assert_eq!(d3d12_committed_resource_footprint(&bc1), Some(131_072));
    let mut bc3 =
        D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_BC3_UNORM, 8, 8, D3D12_RESOURCE_FLAG_NONE);
    bc3.mip_levels = 1;
    assert_eq!(d3d12_committed_resource_footprint(&bc3), Some(65_536));
    // 4x4 BC blocks at 8x8 are ceil(8/4)=2 blocks per axis, 16 bytes per block.
    assert_eq!(d3d12_committed_resource_footprint(&bc3), Some(65_536));

    // A8 and R9G9B9E5 SHAREDEXP are accepted by dxgi_to_format and locally covered.
    for fmt in [DXGI_FORMAT_A8_UNORM, DXGI_FORMAT_R9G9B9E5_SHAREDEXP] {
        let desc = D3D12_RESOURCE_DESC::texture_2d(fmt, 8, 8, D3D12_RESOURCE_FLAG_NONE);
        assert!(dxgi_to_format(fmt).is_some());
        assert!(d3d12_committed_resource_footprint(&desc).is_some());
    }
    // Every DXGI format accepted by dxgi_to_format produces a footprint.
    let mut accepted = 0usize;
    for fmt in 0..=200u32 {
        if dxgi_to_format(fmt).is_some() {
            accepted += 1;
            let desc = D3D12_RESOURCE_DESC::texture_2d(fmt, 64, 64, D3D12_RESOURCE_FLAG_NONE);
            assert!(
                d3d12_committed_resource_footprint(&desc).is_some(),
                "accepted format {fmt} must have a footprint"
            );
        }
    }
    assert!(accepted > 40);

    // Unsupported format and unknown dimension return None.
    let unsupported =
        D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_UNKNOWN, 64, 64, D3D12_RESOURCE_FLAG_NONE);
    assert_eq!(d3d12_committed_resource_footprint(&unsupported), None);
    let mut unknown_dim = desc_4k;
    unknown_dim.dimension = 0;
    assert_eq!(d3d12_committed_resource_footprint(&unknown_dim), None);

    // Huge dimensions overflow checked arithmetic.
    let mut huge = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        u64::MAX,
        u32::MAX,
        D3D12_RESOURCE_FLAG_NONE,
    );
    huge.mip_levels = 1;
    assert_eq!(d3d12_committed_resource_footprint(&huge), None);
}

// ---------------------------------------------------------------------------
// Slots 27/127 allocation, trace/attributes, rollback, QI, probe, errors
// ---------------------------------------------------------------------------

fn check_both_origins_invalid_and_probe_do_not_allocate() {
    for xbox in [false, true] {
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::new(events.clone()));
        let allocator = RecordingAllocator::new([], events.clone());
        let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);
        let hp = heap_props(D3D12_HEAP_TYPE_DEFAULT);
        let desc = buffer_desc(4096, D3D12_RESOURCE_FLAG_NONE);
        let riid = IID_ID3D12RESOURCE;

        // Validation failures make no host or allocator calls.
        let mut out = 0x1234usize as *mut c_void;
        let hr = unsafe {
            slot27_fn(dev_ptr)(
                dev_ptr,
                std::ptr::null(),
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &riid,
                &mut out,
            )
        };
        assert_eq!(hr, E_INVALIDARG);
        let hr = unsafe {
            slot27_fn(dev_ptr)(
                dev_ptr,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                std::ptr::null(),
                D3D12_RESOURCE_STATE_COMMON,
                std::ptr::null(),
                &riid,
                &mut out,
            )
        };
        assert_eq!(hr, E_INVALIDARG);
        let bad_heap = heap_props(0xFFFF);
        let (hr, _) = call_slot27(
            dev_ptr,
            &bad_heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            Some(&riid),
        );
        assert_eq!(hr, E_INVALIDARG);
        assert!(allocator.allocations().is_empty());
        assert!(allocator.frees().is_empty());
        assert!(host.created_buffers.lock().unwrap().is_empty());
        assert!(host.created_textures.lock().unwrap().is_empty());

        if xbox {
            // Capability probe (ppvResource == null) returns S_FALSE without allocator/host work.
            let layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
            let hr = unsafe {
                slot127_fn(dev_ptr)(
                    dev_ptr,
                    &hp as *const D3D12_HEAP_PROPERTIES as usize,
                    D3D12_HEAP_FLAG_NONE as usize,
                    &desc as *const D3D12_RESOURCE_DESC as usize,
                    layout as usize,
                    0,
                    0,
                    0,
                    0usize,
                    &riid as *const GUID as usize,
                    0,
                )
            };
            assert_eq!(hr, S_FALSE);
            // Invalid Xbox heap flags / descriptor validation.
            let (hr, out) = call_slot127(dev_ptr, &hp, 0x2f21, &desc, layout, Some(&riid));
            assert_eq!(hr, E_NOTIMPL);
            assert!(out.is_null());
            let (hr, out) = call_slot127(dev_ptr, &hp, 0x0001_0000, &desc, layout, Some(&riid));
            assert_eq!(hr, E_INVALIDARG);
            assert!(out.is_null());
            let (hr, out) = call_slot127(
                dev_ptr,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_BARRIER_LAYOUT_COMMON,
                Some(&riid),
            );
            assert_eq!(hr, E_INVALIDARG);
            assert!(out.is_null());
            assert!(allocator.allocations().is_empty());
            assert!(allocator.frees().is_empty());
            assert!(host.created_buffers.lock().unwrap().is_empty());
            assert!(host.import_calls.lock().unwrap().is_empty());
            assert!(host.wait_idle_calls.load(Ordering::Relaxed) == 0);
        }
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }
}

#[test]
fn slots_27_127_probe_validation_and_origin_error_paths_never_touch_allocator() {
    check_both_origins_invalid_and_probe_do_not_allocate();
}

/// What a 3840x2160 RGBA8 render target takes from the guest: on an Xbox-origin device whole
/// 64 KiB blocks of 128x128 texels, otherwise the public footprint.
fn guest_bytes_of_4k_target(xbox: bool, footprint: u64) -> usize {
    if xbox {
        3840 * 2176 * 4
    } else {
        footprint as usize
    }
}

#[test]
fn slots_27_127_allocator_outcomes_and_rollback_symmetry() {
    for xbox in [false, true] {
        // --- Skipped: allocator consulted once, host-only path, no guest free.
        {
            let events = Arc::new(Mutex::new(Vec::new()));
            let host = Arc::new(RecordingHost::new(events.clone()));
            let allocator = RecordingAllocator::new(
                [
                    GuestAllocationOutcome::Skipped,
                    GuestAllocationOutcome::Skipped,
                ],
                events.clone(),
            );
            let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);
            let hp = heap_props(D3D12_HEAP_TYPE_DEFAULT);

            let bdesc = buffer_desc(16_384, 0);
            let (footprint, attrs) = expected_buffer_attrs(16_384);
            let (hr, res) = call_committed(dev_ptr, xbox, &hp, &bdesc, Some(&IID_ID3D12RESOURCE));
            assert_eq!(hr, S_OK);
            assert!(!res.is_null());
            assert_eq!(allocator.allocations(), vec![(footprint as usize, attrs)]);
            assert_eq!(host.created_buffers.lock().unwrap().len(), 1);
            assert_eq!(unsafe { com_release(res) }, 0);
            assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 1);
            assert!(allocator.frees().is_empty());

            let tdesc = D3D12_RESOURCE_DESC::texture_2d(
                DXGI_FORMAT_R8G8B8A8_UNORM,
                3840,
                2160,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            );
            let tfp = d3d12_committed_resource_footprint(&tdesc).unwrap();
            let tattrs = d3d12_guest_committed_resource_attributes(tfp);
            let (hr, res) = call_committed(dev_ptr, xbox, &hp, &tdesc, Some(&IID_ID3D12RESOURCE));
            assert_eq!(hr, S_OK);
            assert!(!res.is_null());
            assert_eq!(
                allocator.allocations(),
                vec![
                    (footprint as usize, attrs),
                    (guest_bytes_of_4k_target(xbox, tfp), tattrs)
                ]
            );
            assert_eq!(host.created_textures.lock().unwrap().len(), 1);
            assert_eq!(unsafe { com_release(res) }, 0);
            assert!(host.destroyed_textures.lock().unwrap().is_empty());
            assert!(allocator.frees().is_empty());
            assert!(host.import_calls.lock().unwrap().is_empty());
            assert!(host.wait_idle_calls.load(Ordering::Relaxed) == 0);
            assert_eq!(unsafe { com_release(dev_ptr) }, 0);
            assert_eq!(host.destroyed_textures.lock().unwrap().len(), 1);
            assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 1);
        }

        // --- Failed: E_OUTOFMEMORY, no host resource/registry/free.
        {
            let events = Arc::new(Mutex::new(Vec::new()));
            let host = Arc::new(RecordingHost::new(events.clone()));
            let allocator = RecordingAllocator::new(
                [
                    GuestAllocationOutcome::Failed,
                    GuestAllocationOutcome::Failed,
                ],
                events.clone(),
            );
            let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);
            let hp = heap_props(D3D12_HEAP_TYPE_DEFAULT);

            let bdesc = buffer_desc(16_384, 0);
            let (footprint, attrs) = expected_buffer_attrs(16_384);
            let (hr, res) = call_committed(dev_ptr, xbox, &hp, &bdesc, Some(&IID_ID3D12RESOURCE));
            assert_eq!(hr, E_OUTOFMEMORY);
            assert!(res.is_null());
            assert!(host.created_buffers.lock().unwrap().is_empty());
            assert!(allocator.frees().is_empty());

            let tdesc = D3D12_RESOURCE_DESC::texture_2d(
                DXGI_FORMAT_R8G8B8A8_UNORM,
                256,
                256,
                D3D12_RESOURCE_FLAG_NONE,
            );
            let tfp = d3d12_committed_resource_footprint(&tdesc).unwrap();
            let tattrs = d3d12_guest_committed_resource_attributes(tfp);
            let (hr, res) = call_committed(dev_ptr, xbox, &hp, &tdesc, Some(&IID_ID3D12RESOURCE));
            assert_eq!(hr, E_OUTOFMEMORY);
            assert!(res.is_null());
            // Texture host create happened first, then guest Failed destroys it once.
            assert_eq!(host.created_textures.lock().unwrap().len(), 1);
            assert_eq!(host.destroyed_textures.lock().unwrap().len(), 1);
            assert_eq!(
                allocator.allocations(),
                vec![(footprint as usize, attrs), (tfp as usize, tattrs)]
            );
            assert!(allocator.frees().is_empty());
            assert_eq!(unsafe { com_release(dev_ptr) }, 0);
        }

        // --- Allocated buffer fallback + QI failure cleanup + registry insert only on S_OK.
        {
            let events = Arc::new(Mutex::new(Vec::new()));
            let host = Arc::new(RecordingHost::new(events.clone()));
            let allocator = RecordingAllocator::new(
                [
                    GuestAllocationOutcome::Allocated(0x4200_0000),
                    GuestAllocationOutcome::Allocated(0x4300_0000),
                ],
                events.clone(),
            );
            let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);
            let hp = heap_props(D3D12_HEAP_TYPE_UPLOAD);
            let bdesc = buffer_desc(4096, 0);
            let (footprint, attrs) = expected_buffer_attrs(4096);
            let (hr, res) = call_committed(dev_ptr, xbox, &hp, &bdesc, Some(&IID_ID3D12RESOURCE));
            assert_eq!(hr, S_OK);
            assert!(!res.is_null());
            assert_eq!(allocator.allocations(), vec![(footprint as usize, attrs)]);
            assert_eq!(host.created_buffers.lock().unwrap().len(), 1);
            assert_eq!(host.created_buffers.lock().unwrap()[0].size, 4096);
            let gpu_va = resource_gpu_va(res);
            assert_ne!(gpu_va, 0);
            let dev = unsafe { &*(dev_ptr as *const nyxia_d3d12::device::ID3D12Device) };
            assert!(dev.state.buffer_addrs.resolve(gpu_va).is_some());
            events.lock().unwrap().clear();
            assert_eq!(unsafe { com_release(res) }, 0);
            assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 1);
            assert_eq!(allocator.frees(), vec![(0x4200_0000, attrs)]);
            assert!(dev.state.buffer_addrs.resolve(gpu_va).is_none());
            let log = events.lock().unwrap().clone();
            let destroy_pos = log.iter().position(|e| e == "destroy_buffer").unwrap();
            let free_pos = log.iter().position(|e| e == "free").unwrap();
            assert!(destroy_pos < free_pos, "log={log:?}");

            // QI failure frees and destroys exactly once and inserts no registry entry.
            events.lock().unwrap().clear();
            let (hr, res) = call_committed(dev_ptr, xbox, &hp, &bdesc, Some(&bogus_guid()));
            assert_eq!(hr, E_NOINTERFACE);
            assert!(res.is_null());
            assert_eq!(
                allocator.frees(),
                vec![(0x4200_0000, attrs), (0x4300_0000, attrs)]
            );
            assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 2);
            let second_va = RecordingHost::buffer_address_for_index(1);
            assert!(dev.state.buffer_addrs.resolve(second_va).is_none());
            assert_eq!(unsafe { com_release(dev_ptr) }, 0);
        }

        // --- Buffer fallback host create failure rolls back guest free once. A refusal for memory
        // is tried once more, on the same guest allocation.
        {
            let events = Arc::new(Mutex::new(Vec::new()));
            let host = Arc::new(RecordingHost::new(events.clone()));
            host.set_fail_create_buffer(Some(GpuError::OutOfMemory));
            let allocator = RecordingAllocator::new(
                [GuestAllocationOutcome::Allocated(0x4400_0000)],
                events.clone(),
            );
            let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);
            let hp = heap_props(D3D12_HEAP_TYPE_DEFAULT);
            let bdesc = buffer_desc(4096, 0);
            let (footprint, attrs) = expected_buffer_attrs(4096);
            let (hr, res) = call_committed(dev_ptr, xbox, &hp, &bdesc, Some(&IID_ID3D12RESOURCE));
            let expected_hr = if xbox { E_OUTOFMEMORY } else { E_FAIL };
            assert_eq!(hr, expected_hr);
            assert!(res.is_null());
            assert_eq!(host.created_buffers.lock().unwrap().len(), 2);
            assert_eq!(allocator.allocations(), vec![(footprint as usize, attrs)]);
            assert_eq!(allocator.frees(), vec![(0x4400_0000, attrs)]);
            assert!(host.destroyed_buffers.lock().unwrap().is_empty());
            assert_eq!(unsafe { com_release(dev_ptr) }, 0);
        }

        // --- Texture host create failure: allocator never called; destroy never called.
        {
            let events = Arc::new(Mutex::new(Vec::new()));
            let host = Arc::new(RecordingHost::new(events.clone()));
            host.set_fail_create_texture(Some(GpuError::OutOfMemory));
            let allocator = RecordingAllocator::new([], events.clone());
            let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);
            let hp = heap_props(D3D12_HEAP_TYPE_DEFAULT);
            let tdesc = D3D12_RESOURCE_DESC::texture_2d(
                DXGI_FORMAT_R8G8B8A8_UNORM,
                512,
                512,
                D3D12_RESOURCE_FLAG_NONE,
            );
            let (hr, res) = call_committed(dev_ptr, xbox, &hp, &tdesc, Some(&IID_ID3D12RESOURCE));
            let expected_hr = if xbox { E_OUTOFMEMORY } else { E_FAIL };
            assert_eq!(hr, expected_hr);
            assert!(res.is_null());
            assert!(allocator.allocations().is_empty());
            assert!(allocator.frees().is_empty());
            assert!(host.created_textures.lock().unwrap().len() == 2);
            assert!(host.destroyed_textures.lock().unwrap().is_empty());
            assert_eq!(unsafe { com_release(dev_ptr) }, 0);
        }

        // --- Texture Allocated lifecycle: host create first, then guest allocation;
        // release destroys texture then frees once; QI failure same.
        {
            let events = Arc::new(Mutex::new(Vec::new()));
            let host = Arc::new(RecordingHost::new(events.clone()));
            let allocator = RecordingAllocator::new(
                [
                    GuestAllocationOutcome::Allocated(0x4500_0000),
                    GuestAllocationOutcome::Allocated(0x4600_0000),
                ],
                events.clone(),
            );
            let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);
            let hp = heap_props(D3D12_HEAP_TYPE_DEFAULT);
            let tdesc = D3D12_RESOURCE_DESC::texture_2d(
                DXGI_FORMAT_R8G8B8A8_UNORM,
                512,
                512,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            );
            let footprint = d3d12_committed_resource_footprint(&tdesc).unwrap();
            let attrs = d3d12_guest_committed_resource_attributes(footprint);
            let (hr, res) = call_committed(dev_ptr, xbox, &hp, &tdesc, Some(&IID_ID3D12RESOURCE));
            assert_eq!(hr, S_OK);
            assert!(!res.is_null());
            assert_eq!(allocator.allocations(), vec![(footprint as usize, attrs)]);
            assert_eq!(host.created_textures.lock().unwrap().len(), 1);
            let log = events.lock().unwrap().clone();
            let create_pos = log.iter().position(|e| e == "create_texture").unwrap();
            let allocate_pos = log.iter().position(|e| e == "allocate").unwrap();
            assert!(create_pos < allocate_pos, "log={log:?}");
            assert_eq!(unsafe { com_release(res) }, 0);
            // Live-device texture drop defers destroy_texture + guest free until device drop.
            assert!(host.destroyed_textures.lock().unwrap().is_empty());
            assert!(allocator.frees().is_empty());

            // Unexposed QI failure destroys and frees immediately without entering the reaper.
            let (hr, res) = call_committed(dev_ptr, xbox, &hp, &tdesc, Some(&bogus_guid()));
            assert_eq!(hr, E_NOINTERFACE);
            assert!(res.is_null());
            assert_eq!(host.created_textures.lock().unwrap().len(), 2);
            assert_eq!(host.destroyed_textures.lock().unwrap().len(), 1);
            assert_eq!(allocator.frees(), vec![(0x4600_0000, attrs)]);

            // Device drop quiesces and destroys the deferred texture before freeing its guest memory.
            events.lock().unwrap().clear();
            assert_eq!(unsafe { com_release(dev_ptr) }, 0);
            assert_eq!(host.destroyed_textures.lock().unwrap().len(), 2);
            assert_eq!(
                allocator.frees(),
                vec![(0x4600_0000, attrs), (0x4500_0000, attrs)]
            );
            let log = events.lock().unwrap().clone();
            let wait_pos = log.iter().position(|e| e == "wait_idle").unwrap();
            let destroy_pos = log.iter().position(|e| e == "destroy_texture").unwrap();
            let free_pos = log.iter().position(|e| e == "free").unwrap();
            assert!(
                wait_pos < destroy_pos && destroy_pos < free_pos,
                "log={log:?}"
            );
        }

        // --- Defensive zero address from Allocated is treated as failure without free.
        {
            let events = Arc::new(Mutex::new(Vec::new()));
            let host = Arc::new(RecordingHost::new(events.clone()));
            let allocator =
                RecordingAllocator::new([GuestAllocationOutcome::Allocated(0)], events.clone());
            let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);
            let hp = heap_props(D3D12_HEAP_TYPE_DEFAULT);
            let bdesc = buffer_desc(4096, 0);
            let (hr, res) = call_committed(dev_ptr, xbox, &hp, &bdesc, Some(&IID_ID3D12RESOURCE));
            assert_eq!(hr, E_OUTOFMEMORY);
            assert!(res.is_null());
            assert!(host.created_buffers.lock().unwrap().is_empty());
            assert!(allocator.frees().is_empty());
            assert_eq!(unsafe { com_release(dev_ptr) }, 0);
        }

        // --- Footprint overflow maps to E_OUTOFMEMORY before host/guest calls.
        {
            let events = Arc::new(Mutex::new(Vec::new()));
            let host = Arc::new(RecordingHost::new(events.clone()));
            let allocator = RecordingAllocator::new(
                [GuestAllocationOutcome::Allocated(0x4700_0000)],
                events.clone(),
            );
            let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);
            let hp = heap_props(D3D12_HEAP_TYPE_DEFAULT);
            let huge = buffer_desc(u64::MAX, 0);
            let (hr, res) = call_committed(dev_ptr, xbox, &hp, &huge, Some(&IID_ID3D12RESOURCE));
            assert_eq!(hr, E_OUTOFMEMORY);
            assert!(res.is_null());
            assert!(allocator.allocations().is_empty());
            assert!(host.created_buffers.lock().unwrap().is_empty());
            assert_eq!(unsafe { com_release(dev_ptr) }, 0);
        }

        // --- No allocator retains existing host-only path and ignores imports.
        {
            let events = Arc::new(Mutex::new(Vec::new()));
            let host = Arc::new(RecordingHost::new(events));
            host.set_import_alignment(Some(64));
            let dev_ptr = create_device_ptr(host.clone(), None, xbox);
            let hp = heap_props(D3D12_HEAP_TYPE_UPLOAD);
            let bdesc = buffer_desc(4096, 0);
            let (hr, res) = call_committed(dev_ptr, xbox, &hp, &bdesc, Some(&IID_ID3D12RESOURCE));
            assert_eq!(hr, S_OK);
            assert!(!res.is_null());
            assert_eq!(host.created_buffers.lock().unwrap().len(), 1);
            assert!(host.import_calls.lock().unwrap().is_empty());
            assert_eq!(unsafe { com_release(res) }, 0);
            assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 1);
            assert_eq!(unsafe { com_release(dev_ptr) }, 0);
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-copy import, direct Map, fallback, wait_idle ordering
// ---------------------------------------------------------------------------

#[test]
fn zero_copy_import_map_direct_flush_noop_and_wait_idle_ordering() {
    let backing = aligned_backing();
    let addr = backing.as_ptr() as usize;
    assert_eq!(addr % 64, 0);

    for xbox in [false, true] {
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::new(events.clone()));
        host.set_import_alignment(Some(64));
        let allocator =
            RecordingAllocator::new([GuestAllocationOutcome::Allocated(addr)], events.clone());
        let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);
        let hp = heap_props(D3D12_HEAP_TYPE_UPLOAD);
        let bdesc = buffer_desc(4096, 0);
        let (footprint, attrs) = expected_buffer_attrs(4096);
        assert_eq!(footprint, 65_536);

        let (hr, res) = call_committed(dev_ptr, xbox, &hp, &bdesc, Some(&IID_ID3D12RESOURCE));
        assert_eq!(hr, S_OK);
        assert!(!res.is_null());
        assert_eq!(allocator.allocations(), vec![(footprint as usize, attrs)]);
        let imports = host.import_calls.lock().unwrap().clone();
        assert_eq!(imports.len(), 1);
        assert_eq!(imports[0].0.size, footprint);
        assert_eq!(imports[0].0.memory, MemoryClass::Upload);
        assert_eq!(imports[0].1, addr);
        assert!(host.created_buffers.lock().unwrap().is_empty());
        assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 0);
        let created_log = events.lock().unwrap().clone();
        assert!(
            created_log
                .iter()
                .any(|event| event == "import_host_buffer"),
            "log={created_log:?}"
        );
        assert!(
            !created_log.iter().any(|event| event == "create_buffer"),
            "log={created_log:?}"
        );

        // Direct Map returns the guest host pointer, counts nested map/unmap pairs, and
        // never opens host map windows or starts UploadTracker/shadow copies.
        let (hr, ptr) = resource_map(res);
        assert_eq!(hr, S_OK);
        assert_eq!(ptr as usize, addr);
        // SAFETY: imported backing is 131072 bytes and pointer is the aligned base.
        unsafe {
            std::ptr::write_volatile(ptr.cast::<u8>(), 0x7B);
            assert_eq!(std::ptr::read_volatile(ptr.cast::<u8>()), 0x7B);
            assert_eq!(*backing.as_ptr(), 0x7B);
        }
        let (hr, ptr2) = resource_map(res);
        assert_eq!(hr, S_OK);
        assert_eq!(ptr2 as usize, addr);
        resource_unmap(res);
        resource_unmap(res);
        resource_unmap(res); // extra unmap is ignored
        assert_eq!(host.map_buffer_calls.load(Ordering::Relaxed), 0);
        assert_eq!(host.unmap_buffer_calls.load(Ordering::Relaxed), 0);

        // Upload flush is coherent/no-op for imported buffers.
        let res_obj = unsafe { &*(res as *const ID3D12Resource) };
        assert!(res_obj.state.inner.flush_upload_if_mapped().is_ok());
        assert_eq!(host.map_buffer_calls.load(Ordering::Relaxed), 0);

        // Releasing the last reference retires via the device timeline with zero mid-frame
        // `host.wait_idle()` calls, destroying host before freeing guest.
        events.lock().unwrap().clear();
        assert_eq!(unsafe { com_release(res) }, 0);
        assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 1);
        assert_eq!(allocator.frees(), vec![(addr, attrs)]);
        let log = events.lock().unwrap().clone();
        let destroy_pos = log.iter().position(|e| e == "destroy_buffer").unwrap();
        let free_pos = log.iter().position(|e| e == "free").unwrap();
        assert!(destroy_pos < free_pos, "log={log:?}");
        assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 0);
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }
}

#[test]
fn default_buffer_never_imports_and_readback_maps_direct() {
    let backing = aligned_backing();
    let addr = backing.as_ptr() as usize;
    for xbox in [false, true] {
        // Device-local DEFAULT heap buffer: never imports host memory even when the guest
        // address/alignment would otherwise qualify; uses one host device-local create_buffer
        // while retaining the guest allocation record for accounting/lifetime.
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::new(events.clone()));
        host.set_import_alignment(Some(64));
        let allocator =
            RecordingAllocator::new([GuestAllocationOutcome::Allocated(addr)], events.clone());
        let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);
        let desc = buffer_desc(4096, 0);
        let created_events = {
            let (hr, res) = call_committed(
                dev_ptr,
                xbox,
                &heap_props(D3D12_HEAP_TYPE_DEFAULT),
                &desc,
                Some(&IID_ID3D12RESOURCE),
            );
            assert_eq!(hr, S_OK);
            assert!(!res.is_null());
            assert!(host.import_calls.lock().unwrap().is_empty());
            let created = host.created_buffers.lock().unwrap().clone();
            assert_eq!(created.len(), 1);
            assert_eq!(created[0].size, 4096);
            assert_eq!(created[0].memory, MemoryClass::Device);
            let log = events.lock().unwrap().clone();
            assert!(
                log.iter().any(|event| event == "create_buffer"),
                "log={log:?}"
            );
            assert!(
                !log.iter().any(|event| event == "import_host_buffer"),
                "default heap must never import host memory: log={log:?}"
            );
            let (map_hr, _) = resource_map(res);
            assert_eq!(map_hr, E_INVALIDARG);
            resource_unmap(res);
            events.lock().unwrap().clear();
            assert_eq!(unsafe { com_release(res) }, 0);
            assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 0);
            assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 1);
            assert_eq!(
                allocator.frees(),
                vec![(addr, d3d12_guest_committed_resource_attributes(65_536))]
            );
            let log = events.lock().unwrap().clone();
            let destroy_pos = log.iter().position(|e| e == "destroy_buffer").unwrap();
            let free_pos = log.iter().position(|e| e == "free").unwrap();
            assert!(destroy_pos < free_pos, "log={log:?}");
            assert!(!log.iter().any(|e| e == "wait_idle"));
            assert_eq!(unsafe { com_release(dev_ptr) }, 0);
            log
        };
        let _ = created_events;

        // Readback-class aligned buffer prefers host import and maps directly.
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::new(events.clone()));
        host.set_import_alignment(Some(64));
        let allocator =
            RecordingAllocator::new([GuestAllocationOutcome::Allocated(addr)], events.clone());
        let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);
        let (hr, res) = call_committed(
            dev_ptr,
            xbox,
            &heap_props(D3D12_HEAP_TYPE_READBACK),
            &desc,
            Some(&IID_ID3D12RESOURCE),
        );
        assert_eq!(hr, S_OK);
        let imports = host.import_calls.lock().unwrap().clone();
        assert_eq!(imports.len(), 1);
        assert_eq!(imports[0].0.size, 65_536);
        assert_eq!(imports[0].0.memory, MemoryClass::Readback);
        assert_eq!(imports[0].1, addr);
        assert!(host.created_buffers.lock().unwrap().is_empty());
        let log = events.lock().unwrap().clone();
        assert!(log.iter().any(|event| event == "import_host_buffer"));
        assert!(!log.iter().any(|event| event == "create_buffer"));
        let (map_hr, ptr) = resource_map(res);
        assert_eq!(map_hr, S_OK);
        assert_eq!(ptr as usize, addr);
        resource_unmap(res);
        assert_eq!(host.map_buffer_calls.load(Ordering::Relaxed), 0);
        assert_eq!(unsafe { com_release(res) }, 0);
        assert_eq!(allocator.frees(), vec![(addr, (128u64 << 16) | 0x4000)]);
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }
}

#[test]
fn import_fallback_misalignment_import_error_and_fallback_map_shadow() {
    let backing = aligned_backing();
    let addr = backing.as_ptr() as usize;

    // Helper to run fallback case with configurable heap type and host setup.
    let run_case = |xbox: bool,
                    heap_type: u32,
                    setup: &dyn Fn(&Arc<RecordingHost>),
                    expected_addr: usize,
                    expect_import: usize| {
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::new(events.clone()));
        setup(&host);
        let allocator = RecordingAllocator::new(
            [GuestAllocationOutcome::Allocated(expected_addr)],
            events.clone(),
        );
        let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);
        let hp = heap_props(heap_type);
        let bdesc = buffer_desc(4096, 0);
        let (footprint, attrs) = expected_buffer_attrs(4096);
        let (hr, res) = call_committed(dev_ptr, xbox, &hp, &bdesc, Some(&IID_ID3D12RESOURCE));
        assert_eq!(hr, S_OK);
        assert_eq!(host.import_calls.lock().unwrap().len(), expect_import);
        let created = host.created_buffers.lock().unwrap().clone();
        assert_eq!(created.len(), 1);
        assert_eq!(created[0].size, 4096);
        assert_eq!(
            created[0].memory,
            match heap_type {
                D3D12_HEAP_TYPE_UPLOAD => MemoryClass::Upload,
                D3D12_HEAP_TYPE_READBACK => MemoryClass::Readback,
                _ => MemoryClass::Device,
            }
        );
        assert_eq!(allocator.allocations(), vec![(footprint as usize, attrs)]);
        let created_log = events.lock().unwrap().clone();
        let create_pos = created_log
            .iter()
            .position(|event| event == "create_buffer")
            .expect("fallback must call create_buffer");
        if expect_import == 1 {
            let import_pos = created_log
                .iter()
                .position(|event| event == "import_host_buffer")
                .expect("import attempt must precede fallback create_buffer");
            assert!(import_pos < create_pos, "log={created_log:?}");
        } else {
            assert!(
                !created_log
                    .iter()
                    .any(|event| event == "import_host_buffer")
            );
        }
        assert_eq!(
            created_log
                .iter()
                .filter(|event| *event == "create_buffer")
                .count(),
            1
        );

        // Fallback host-visible Map uses the shadow buffer, not the guest address.
        let (map_hr, ptr) = resource_map(res);
        assert_eq!(map_hr, S_OK);
        assert!(!ptr.is_null());
        assert_ne!(ptr as usize, expected_addr);
        // SAFETY: shadow buffer is 4096 bytes and pointer belongs to this resource.
        unsafe {
            std::ptr::write_volatile(ptr.cast::<u8>(), 0x33);
            assert_eq!(std::ptr::read_volatile(ptr.cast::<u8>()), 0x33);
        }
        resource_unmap(res);
        // Fallback host-visible Map/Unmap opens host windows (Upload copy-out or Readback read).
        assert!(host.map_buffer_calls.load(Ordering::Relaxed) >= 1);
        assert!(host.unmap_buffer_calls.load(Ordering::Relaxed) >= 1);
        // Upload flush stays safe for every non-imported fallback class.
        let res_obj = unsafe { &*(res as *const ID3D12Resource) };
        assert!(res_obj.state.inner.flush_upload_if_mapped().is_ok());

        events.lock().unwrap().clear();
        assert_eq!(unsafe { com_release(res) }, 0);
        assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 0);
        assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 1);
        assert_eq!(allocator.frees(), vec![(expected_addr, attrs)]);
        let log = events.lock().unwrap().clone();
        let destroy_pos = log.iter().position(|e| e == "destroy_buffer").unwrap();
        let free_pos = log.iter().position(|e| e == "free").unwrap();
        assert!(destroy_pos < free_pos, "log={log:?}");
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    };

    for xbox in [false, true] {
        // Host reports no import alignment -> fallback, no import call.
        run_case(
            xbox,
            D3D12_HEAP_TYPE_UPLOAD,
            &|host: &Arc<RecordingHost>| host.set_import_alignment(None),
            addr,
            0,
        );
        // Guest address misaligned for host's reported alignment.
        run_case(
            xbox,
            D3D12_HEAP_TYPE_UPLOAD,
            &|host: &Arc<RecordingHost>| host.set_import_alignment(Some(64)),
            addr + 8,
            0,
        );
        // Host alignment larger than footprint -> misaligned footprint.
        run_case(
            xbox,
            D3D12_HEAP_TYPE_UPLOAD,
            &|host: &Arc<RecordingHost>| host.set_import_alignment(Some(131_072)),
            addr,
            0,
        );
        // Host import fails with Unsupported -> one fallback create_buffer, no retry.
        run_case(
            xbox,
            D3D12_HEAP_TYPE_UPLOAD,
            &|host: &Arc<RecordingHost>| {
                host.set_import_alignment(Some(64));
                host.set_fail_import(Some(GpuError::Unsupported("host import")));
            },
            addr,
            1,
        );
        // Host import fails with InvalidArgument -> same fallback.
        run_case(
            xbox,
            D3D12_HEAP_TYPE_UPLOAD,
            &|host: &Arc<RecordingHost>| {
                host.set_import_alignment(Some(64));
                host.set_fail_import(Some(GpuError::InvalidArgument("synthetic")));
            },
            addr,
            1,
        );
        // Readback heap also prefers import when aligned, and falls back cleanly when
        // unsupported, misaligned, or refused by the host import call.
        run_case(
            xbox,
            D3D12_HEAP_TYPE_READBACK,
            &|host: &Arc<RecordingHost>| host.set_import_alignment(None),
            addr,
            0,
        );
        run_case(
            xbox,
            D3D12_HEAP_TYPE_READBACK,
            &|host: &Arc<RecordingHost>| host.set_import_alignment(Some(64)),
            addr + 8,
            0,
        );
        run_case(
            xbox,
            D3D12_HEAP_TYPE_READBACK,
            &|host: &Arc<RecordingHost>| {
                host.set_import_alignment(Some(64));
                host.set_fail_import(Some(GpuError::Unsupported("host import")));
            },
            addr,
            1,
        );
        // Host import success path on same logical size uses footprint desc.
        {
            let events = Arc::new(Mutex::new(Vec::new()));
            let host = Arc::new(RecordingHost::new(events.clone()));
            host.set_import_alignment(Some(64));
            let allocator =
                RecordingAllocator::new([GuestAllocationOutcome::Allocated(addr)], events);
            let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);
            let bdesc = buffer_desc(16_384, 0);
            let (footprint, attrs) = expected_buffer_attrs(16_384);
            let (hr, res) = call_committed(
                dev_ptr,
                xbox,
                &heap_props(D3D12_HEAP_TYPE_UPLOAD),
                &bdesc,
                Some(&IID_ID3D12RESOURCE),
            );
            assert_eq!(hr, S_OK);
            let imports = host.import_calls.lock().unwrap().clone();
            assert_eq!(imports.len(), 1);
            assert_eq!(imports[0].0.size, footprint);
            assert_eq!(imports[0].0.size, 65_536);
            assert_eq!(imports[0].1, addr);
            assert!(host.created_buffers.lock().unwrap().is_empty());
            assert_eq!(host.map_buffer_calls.load(Ordering::Relaxed), 0);
            assert_eq!(unsafe { com_release(res) }, 0);
            assert_eq!(allocator.frees(), vec![(addr, attrs)]);
            assert_eq!(unsafe { com_release(dev_ptr) }, 0);
        }
    }
}

#[test]
fn imported_wait_idle_failure_skips_destroy_and_free_without_uaf() {
    let backing = aligned_backing();
    let addr = backing.as_ptr() as usize;
    for xbox in [false, true] {
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::new(events.clone()));
        host.set_import_alignment(Some(64));
        host.set_fail_wait_idle(true);
        let allocator =
            RecordingAllocator::new([GuestAllocationOutcome::Allocated(addr)], events.clone());
        let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);
        let (hr, res) = call_committed(
            dev_ptr,
            xbox,
            &heap_props(D3D12_HEAP_TYPE_UPLOAD),
            &buffer_desc(4096, 0),
            Some(&IID_ID3D12RESOURCE),
        );
        assert_eq!(hr, S_OK);
        let dev = unsafe { &*(dev_ptr as *const nyxia_d3d12::device::ID3D12Device) };
        dev.state.device_timeline.mark_queue_failed();
        events.lock().unwrap().clear();
        assert_eq!(unsafe { com_release(res) }, 0);
        assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 0);
        assert!(host.destroyed_buffers.lock().unwrap().is_empty());
        assert!(allocator.frees().is_empty());
        // Release device cleanly; the intentionally leaked host handle remains tracked only
        // in the test host map.
        host.set_fail_wait_idle(false);
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }
}

#[test]
fn textures_have_single_host_allocation_no_import_or_shadow_and_free_once() {
    let backing = aligned_backing();
    let addr = backing.as_ptr() as usize;
    for xbox in [false, true] {
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::new(events.clone()));
        host.set_import_alignment(Some(64));
        let allocator =
            RecordingAllocator::new([GuestAllocationOutcome::Allocated(addr)], events.clone());
        let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);
        let tdesc = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            3840,
            2160,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        );
        let fp = d3d12_committed_resource_footprint(&tdesc).unwrap();
        let expected_attrs = d3d12_guest_committed_resource_attributes(fp);
        let (hr, res) = call_committed(
            dev_ptr,
            xbox,
            &heap_props(D3D12_HEAP_TYPE_DEFAULT),
            &tdesc,
            Some(&IID_ID3D12RESOURCE),
        );
        assert_eq!(hr, S_OK);
        let taken = guest_bytes_of_4k_target(xbox, fp);
        assert_eq!(allocator.allocations(), vec![(taken, expected_attrs)]);
        assert_eq!(host.created_textures.lock().unwrap().len(), 1);
        assert!(host.created_buffers.lock().unwrap().is_empty());
        assert!(host.import_calls.lock().unwrap().is_empty());
        assert!(host.map_buffer_calls.load(Ordering::Relaxed) == 0);
        let (map_hr, mapped_ptr) = resource_map(res);
        if xbox {
            assert_eq!(map_hr, S_OK);
            assert_eq!(mapped_ptr as usize, addr);
        } else {
            assert_eq!(map_hr, E_INVALIDARG);
        }
        assert!(host.copied_b2t.lock().unwrap().is_empty());
        assert_eq!(unsafe { com_release(res) }, 0);
        assert!(host.destroyed_textures.lock().unwrap().is_empty());
        assert!(allocator.frees().is_empty());
        assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 0);
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
        assert_eq!(host.destroyed_textures.lock().unwrap().len(), 1);
        assert_eq!(allocator.frees(), vec![(addr, expected_attrs)]);
        assert_eq!(host.wait_idle_calls.load(Ordering::Relaxed), 1);
    }
}

// ---------------------------------------------------------------------------
// Reentrancy: allocator callbacks reenter D3D creation/free without deadlock
// ---------------------------------------------------------------------------

#[test]
fn reentrant_allocator_callback_creates_and_releases_second_resource() {
    for xbox in [false, true] {
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::new(events.clone()));
        let allocator = RecordingAllocator::new(
            [
                GuestAllocationOutcome::Allocated(0x5000_0000),
                GuestAllocationOutcome::Allocated(0x5100_0000),
            ],
            events.clone(),
        );
        let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);
        let dev_addr = Arc::new(AtomicUsize::new(dev_ptr as usize));
        let nested_done = Arc::new(AtomicBool::new(false));
        let nested_out = Arc::new(AtomicUsize::new(0));
        let cb_dev = Arc::clone(&dev_addr);
        let cb_done = Arc::clone(&nested_done);
        let cb_out = Arc::clone(&nested_out);
        allocator.set_on_allocate(Some(Arc::new(move |_size, _attrs| {
            if cb_done.swap(true, Ordering::AcqRel) {
                return;
            }
            let device = cb_dev.load(Ordering::Acquire) as *mut c_void;
            let hp = heap_props(D3D12_HEAP_TYPE_DEFAULT);
            let desc = buffer_desc(4096, D3D12_RESOURCE_FLAG_NONE);
            let (hr, inner) = call_committed(device, xbox, &hp, &desc, Some(&IID_ID3D12RESOURCE));
            assert_eq!(hr, S_OK);
            assert!(!inner.is_null());
            cb_out.store(inner as usize, Ordering::Release);
            // Release nested resource inside the outer allocation callback; this reenters
            // allocator.free while the outer create is still inside allocate.
            assert_eq!(unsafe { com_release(inner) }, 0);
        })));

        let (hr, outer) = call_committed(
            dev_ptr,
            xbox,
            &heap_props(D3D12_HEAP_TYPE_DEFAULT),
            &buffer_desc(8192, 0),
            Some(&IID_ID3D12RESOURCE),
        );
        assert_eq!(hr, S_OK);
        assert!(!outer.is_null());
        assert!(nested_done.load(Ordering::Acquire));
        assert_ne!(nested_out.load(Ordering::Acquire), 0);
        assert_eq!(host.created_buffers.lock().unwrap().len(), 2);
        assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 1);
        assert_eq!(unsafe { com_release(outer) }, 0);
        assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 2);
        let allocations = allocator.allocations();
        assert_eq!(allocations.len(), 2);
        let frees = allocator.frees();
        assert_eq!(frees.len(), 2);
        assert!(frees.contains(&(0x5000_0000, allocations[0].1)));
        assert!(frees.contains(&(0x5100_0000, allocations[1].1)));
        // Outer allocation was requested first with 8 KiB footprint/attributes.
        assert_eq!(
            allocations[0],
            (
                d3d12_committed_resource_footprint(&buffer_desc(8192, 0)).unwrap() as usize,
                d3d12_guest_committed_resource_attributes(
                    d3d12_committed_resource_footprint(&buffer_desc(8192, 0)).unwrap()
                )
            )
        );
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }
}

#[test]
fn reentrant_free_callback_during_drop_creates_and_releases_resource() {
    for xbox in [false, true] {
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::new(events.clone()));
        let allocator = RecordingAllocator::new(
            [
                GuestAllocationOutcome::Allocated(0x5200_0000),
                GuestAllocationOutcome::Allocated(0x5300_0000),
            ],
            events,
        );
        let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);
        let on_free_ran = Arc::new(AtomicBool::new(false));
        let cb_dev = dev_ptr as usize;
        let cb_flag = Arc::clone(&on_free_ran);
        allocator.set_on_free(Some(Arc::new(move |_addr, _attrs| {
            if cb_flag.swap(true, Ordering::AcqRel) {
                return;
            }
            let device = cb_dev as *mut c_void;
            let (hr, inner) = call_committed(
                device,
                xbox,
                &heap_props(D3D12_HEAP_TYPE_DEFAULT),
                &buffer_desc(4096, 0),
                Some(&IID_ID3D12RESOURCE),
            );
            assert_eq!(hr, S_OK);
            assert_eq!(unsafe { com_release(inner) }, 0);
        })));

        let (hr, outer) = call_committed(
            dev_ptr,
            xbox,
            &heap_props(D3D12_HEAP_TYPE_DEFAULT),
            &buffer_desc(4096, 0),
            Some(&IID_ID3D12RESOURCE),
        );
        assert_eq!(hr, S_OK);
        assert_eq!(unsafe { com_release(outer) }, 0);
        assert!(on_free_ran.load(Ordering::Acquire));
        assert_eq!(host.created_buffers.lock().unwrap().len(), 2);
        assert_eq!(host.destroyed_buffers.lock().unwrap().len(), 2);
        assert_eq!(allocator.frees().len(), 2);
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }
}

// ---------------------------------------------------------------------------
// Regression boundaries: slot 25 / 38 do not touch allocator
// ---------------------------------------------------------------------------

#[test]
fn allocation_info_and_copyable_footprints_leave_guest_allocator_untouched() {
    for xbox in [false, true] {
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::new(events.clone()));
        let allocator =
            RecordingAllocator::new([GuestAllocationOutcome::Allocated(0x6000_0000)], events);
        let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), xbox);

        // Slot 25 GetResourceAllocationInfo (member form) does not invoke guest allocator.
        type GetInfoFn = nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(
                *mut c_void,
                *mut c_void,
                u32,
                u32,
                *const D3D12_RESOURCE_DESC,
            ) -> *mut D3D12_RESOURCE_ALLOCATION_INFO
        );
        let vtbl = unsafe { *(dev_ptr as *const *const usize) };
        let get_info_raw = unsafe { *vtbl.add(25) };
        let get_info: GetInfoFn = unsafe { std::mem::transmute(get_info_raw) };
        let desc = buffer_desc(4096, 0);
        let mut info = D3D12_RESOURCE_ALLOCATION_INFO::default();
        let ret = unsafe {
            get_info(
                dev_ptr,
                &mut info as *mut D3D12_RESOURCE_ALLOCATION_INFO as *mut c_void,
                1,
                1,
                &desc,
            )
        };
        assert_eq!(ret, &mut info as *mut D3D12_RESOURCE_ALLOCATION_INFO);
        assert!(info.size_in_bytes >= 4096);

        // Slot 38 GetCopyableFootprints does not invoke guest allocator.
        type GetFootprintsFn = nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(
                *mut c_void,
                *const D3D12_RESOURCE_DESC,
                u32,
                u32,
                u64,
                *mut D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
                *mut u32,
                *mut u64,
                *mut u64,
            )
        );
        let footprints_raw = unsafe { *vtbl.add(38) };
        let get_footprints: GetFootprintsFn = unsafe { std::mem::transmute(footprints_raw) };
        let mut layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut rows = 0u32;
        let mut row_size = 0u64;
        let mut total = 0u64;
        let desc2 = buffer_desc(4096, 0);
        unsafe {
            get_footprints(
                dev_ptr,
                &desc2,
                0,
                1,
                0,
                &mut layout,
                &mut rows,
                &mut row_size,
                &mut total,
            )
        };
        assert_eq!(total, 4096);
        assert_eq!(row_size, 4096);
        assert_eq!(rows, 1);
        assert!(allocator.allocations().is_empty());
        assert!(allocator.frees().is_empty());
        assert!(host.created_buffers.lock().unwrap().is_empty());
        assert!(host.created_textures.lock().unwrap().is_empty());
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }
}

#[test]
fn xbox_committed_texture_map_unmap_and_post_unmap_flush() {
    use nyxia_d3d12::com::IID_ID3D12COMMAND_QUEUE;
    use nyxia_d3d12::queue::ID3D12CommandQueue;
    use nyxia_d3d12::types::{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC};

    let tdesc =
        D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_R8G8B8A8_UNORM, 4, 2, D3D12_RESOURCE_FLAG_NONE);
    let fp = d3d12_committed_resource_footprint(&tdesc).unwrap();
    let expected_attrs = d3d12_guest_committed_resource_attributes(fp);

    for (use_slot127, label) in [(false, "slot27"), (true, "slot127")] {
        let backing = AlignedBacking::new(fp as usize, 65_536);
        let addr = backing.as_ptr() as usize;
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::new(events.clone()));
        let allocator =
            RecordingAllocator::new([GuestAllocationOutcome::Allocated(addr)], events.clone());
        let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), true);
        let hp = heap_props(D3D12_HEAP_TYPE_DEFAULT);
        let (hr, res) = if use_slot127 {
            call_slot127(
                dev_ptr,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &tdesc,
                D3D12_BARRIER_LAYOUT_COMMON,
                Some(&IID_ID3D12RESOURCE),
            )
        } else {
            call_slot27(
                dev_ptr,
                &hp,
                D3D12_HEAP_FLAG_NONE,
                &tdesc,
                D3D12_RESOURCE_STATE_COMMON,
                Some(&IID_ID3D12RESOURCE),
            )
        };
        assert_eq!(hr, S_OK, "{label}: create failed");
        assert_eq!(allocator.allocations(), vec![(fp as usize, expected_attrs)]);

        // Map returns exact guest backing pointer.
        let (map_hr, mapped_ptr) = resource_map(res);
        assert_eq!(
            map_hr, S_OK,
            "{label}: Map should succeed on Xbox committed color texture"
        );
        assert_eq!(mapped_ptr as usize, addr, "{label}: Map ptr mismatch");

        // Write initial pixel bytes and Unmap -> queues batched upload; flushing uploads initial
        // bytes.
        let initial = [0x11u8, 0x22, 0x33, 0x44];
        unsafe { std::ptr::copy_nonoverlapping(initial.as_ptr(), mapped_ptr.cast::<u8>(), 4) };
        resource_unmap(res);
        assert!(
            host.copied_b2t.lock().unwrap().is_empty(),
            "{label}: Unmap must defer upload until flush"
        );
        let dev = unsafe { &*(dev_ptr as *const nyxia_d3d12::device::ID3D12Device) };
        dev.state.upload_tracker.flush_all_mapped().unwrap();
        {
            let copies = host.copied_b2t.lock().unwrap();
            assert_eq!(copies.len(), 1, "{label}: flush after Unmap must upload");
            assert_eq!(
                &copies[0].1[0..4],
                &initial,
                "{label}: initial upload mismatch"
            );
        }

        // Write updated bytes AFTER Unmap and trigger ExecuteCommandLists -> auto-flushes.
        let updated = [0xAAu8, 0xBB, 0xCC, 0xDD];
        unsafe { std::ptr::copy_nonoverlapping(updated.as_ptr(), mapped_ptr.cast::<u8>(), 4) };

        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: 0,
            flags: 0,
            node_mask: 0,
        };
        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let dev_vtbl = unsafe { *(dev_ptr as *const *const usize) };
        let create_queue_fn: unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_COMMAND_QUEUE_DESC,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT = unsafe { std::mem::transmute(*dev_vtbl.add(8)) };
        assert_eq!(
            unsafe { create_queue_fn(dev_ptr, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr) },
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        let create_alloc_fn: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT = unsafe { std::mem::transmute(*dev_vtbl.add(9)) };
        assert_eq!(
            unsafe {
                create_alloc_fn(
                    dev_ptr,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &nyxia_d3d12::com::IID_ID3D12COMMAND_ALLOCATOR,
                    &mut alloc_ptr,
                )
            },
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        let create_cl_fn: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            *mut c_void,
            *mut c_void,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT = unsafe { std::mem::transmute(*dev_vtbl.add(12)) };
        assert_eq!(
            unsafe {
                create_cl_fn(
                    dev_ptr,
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    alloc_ptr,
                    std::ptr::null_mut(),
                    &nyxia_d3d12::com::IID_ID3D12GRAPHICS_COMMAND_LIST,
                    &mut cl_ptr,
                )
            },
            S_OK
        );
        let cl_obj =
            unsafe { &*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList) };
        assert_eq!(unsafe { ((*cl_obj.vtbl).close)(cl_ptr) }, S_OK);
        let queue = unsafe { &*(queue_ptr as *const ID3D12CommandQueue) };
        let lists = [cl_ptr];
        unsafe { ((*queue.vtbl).execute_command_lists)(queue_ptr, 1, lists.as_ptr()) };
        {
            let copies = host.copied_b2t.lock().unwrap();
            assert_eq!(
                copies.len(),
                2,
                "{label}: submit must auto-flush post-Unmap writes"
            );
            assert_eq!(
                &copies[1].1[0..4],
                &updated,
                "{label}: updated upload mismatch"
            );
        }

        // Clean re-submit skips upload.
        unsafe { ((*queue.vtbl).execute_command_lists)(queue_ptr, 1, lists.as_ptr()) };
        assert_eq!(
            host.copied_b2t.lock().unwrap().len(),
            2,
            "{label}: clean submit must skip"
        );

        // Resource release defers texture destruction and guest free until DeviceState::drop.
        assert_eq!(unsafe { com_release(cl_ptr) }, 0);
        assert_eq!(unsafe { com_release(alloc_ptr) }, 0);
        assert_eq!(unsafe { com_release(queue_ptr) }, 0);
        assert_eq!(unsafe { com_release(res) }, 0);
        assert!(host.destroyed_textures.lock().unwrap().is_empty());
        assert!(allocator.frees().is_empty());
        events.lock().unwrap().clear();
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
        assert_eq!(host.destroyed_textures.lock().unwrap().len(), 1);
        assert_eq!(allocator.frees(), vec![(addr, expected_attrs)]);
        let evs = events.lock().unwrap().clone();
        let wait_pos = evs.iter().position(|e| e == "wait_idle").unwrap();
        let destroy_pos = evs.iter().position(|e| e == "destroy_texture").unwrap();
        let free_pos = evs.iter().position(|e| e == "free").unwrap();
        assert!(
            wait_pos < destroy_pos && destroy_pos < free_pos,
            "{label}: wait_idle < destroy_texture < free required, evs={evs:?}"
        );
    }

    // Skipped guest allocator keeps Map() returning E_INVALIDARG.
    {
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::new(events.clone()));
        let allocator = RecordingAllocator::new([GuestAllocationOutcome::Skipped], events);
        let dev_ptr = create_device_ptr(host, Some(allocator), true);
        let (hr, res) = call_slot27(
            dev_ptr,
            &heap_props(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            &tdesc,
            D3D12_RESOURCE_STATE_COMMON,
            Some(&IID_ID3D12RESOURCE),
        );
        assert_eq!(hr, S_OK);
        assert_eq!(resource_map(res).0, E_INVALIDARG);
        assert_eq!(unsafe { com_release(res) }, 0);
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }

    // Windows-origin committed texture Map() still returns E_INVALIDARG even with guest allocation.
    {
        let backing = AlignedBacking::new(fp as usize, 65_536);
        let addr = backing.as_ptr() as usize;
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::new(events.clone()));
        let allocator = RecordingAllocator::new([GuestAllocationOutcome::Allocated(addr)], events);
        let dev_ptr = create_device_ptr(host, Some(allocator), false);
        let (hr, res) = call_slot27(
            dev_ptr,
            &heap_props(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            &tdesc,
            D3D12_RESOURCE_STATE_COMMON,
            Some(&IID_ID3D12RESOURCE),
        );
        assert_eq!(hr, S_OK);
        assert_eq!(resource_map(res).0, E_INVALIDARG);
        assert_eq!(unsafe { com_release(res) }, 0);
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }
}

fn desc_to_desc1(rd: &D3D12_RESOURCE_DESC) -> nyxia_d3d12::types::D3D12_RESOURCE_DESC1 {
    nyxia_d3d12::types::D3D12_RESOURCE_DESC1 {
        dimension: rd.dimension,
        alignment: rd.alignment,
        width: rd.width,
        height: rd.height,
        depth_or_array_size: rd.depth_or_array_size,
        mip_levels: rd.mip_levels,
        format: rd.format,
        sample_desc: rd.sample_desc,
        layout: rd.layout,
        flags: rd.flags,
        sampler_feedback_mip_region: nyxia_d3d12::types::D3D12_MIP_REGION {
            width: 0,
            height: 0,
            depth: 0,
        },
    }
}

fn call_committed_slot(
    dev_ptr: *mut c_void,
    slot: u32,
    hp: &D3D12_HEAP_PROPERTIES,
    desc: &D3D12_RESOURCE_DESC,
    riid: Option<&GUID>,
) -> (HRESULT, *mut c_void) {
    let dev = unsafe { &*(dev_ptr as *const nyxia_d3d12::device::ID3D12Device) };
    let vtbl = unsafe { &*dev.vtbl };
    let riid_ptr = riid.map_or(std::ptr::null(), |guid| guid as *const GUID);
    match slot {
        27 => call_slot27(
            dev_ptr,
            hp,
            D3D12_HEAP_FLAG_NONE,
            desc,
            D3D12_RESOURCE_STATE_COMMON,
            riid,
        ),
        69 => {
            let d1 = desc_to_desc1(desc);
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = unsafe {
                (vtbl.create_committed_resource2)(
                    dev_ptr,
                    hp,
                    D3D12_HEAP_FLAG_NONE,
                    &d1,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    riid_ptr,
                    &mut out,
                )
            };
            (hr, out)
        }
        76 => {
            let d1 = desc_to_desc1(desc);
            let mut out: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
            let hr = unsafe {
                (vtbl.create_committed_resource3)(
                    dev_ptr,
                    hp,
                    D3D12_HEAP_FLAG_NONE,
                    &d1,
                    D3D12_BARRIER_LAYOUT_COMMON,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    riid_ptr,
                    &mut out,
                )
            };
            (hr, out)
        }
        127 => call_slot127(
            dev_ptr,
            hp,
            D3D12_HEAP_FLAG_NONE,
            desc,
            D3D12_BARRIER_LAYOUT_COMMON,
            riid,
        ),
        other => panic!("unexpected committed resource slot {other}"),
    }
}

#[test]
fn xbox_committed_textures_return_guest_va_register_texture_addrs_and_remove_before_free() {
    use nyxia_d3d12::com::IID_ID3D12DESCRIPTOR_HEAP;
    use nyxia_d3d12::device::ID3D12Device;
    use nyxia_d3d12::heap::ID3D12DescriptorHeap;
    use nyxia_d3d12::resource::ResourceHandle;
    use nyxia_d3d12::types::{
        D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_SHADER_RESOURCE_VIEW_DESC_X,
        D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT_D32_FLOAT,
    };

    type Slot70XboxSrvXFn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            u64,
            *const D3D12_RESOURCE_DESC,
            u32,
            *const c_void,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    );

    // 1. All 4 Xbox committed texture creation slots (27, 69, 76, 127):
    //    - GetGPUVirtualAddress() returns guest.address
    //    - buffer_addrs stays unpolluted
    //    - texture_addrs registers expanded mip_levels and resolves directly in CreateShaderResourceViewX
    //    - Drop (and failed QI) removes texture_addrs STRICTLY BEFORE GuestAllocation::free()
    let mut tdesc_mip0 =
        D3D12_RESOURCE_DESC::texture_2d(DXGI_FORMAT_R8G8B8A8_UNORM, 8, 8, D3D12_RESOURCE_FLAG_NONE);
    tdesc_mip0.mip_levels = 0; // expands to 4 mips (8->4->2->1)
    let hp = heap_props(D3D12_HEAP_TYPE_DEFAULT);

    for slot in [27u32, 69, 76, 127] {
        let backing_ok = AlignedBacking::new(64 * 1024, 65_536);
        let backing_qi_fail = AlignedBacking::new(64 * 1024, 65_536);
        let addr_ok = backing_ok.as_ptr() as usize;
        let addr_qi_fail = backing_qi_fail.as_ptr() as usize;
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::new(events.clone()));
        let allocator = RecordingAllocator::new(
            [
                GuestAllocationOutcome::Allocated(addr_ok),
                GuestAllocationOutcome::Allocated(addr_qi_fail),
            ],
            events.clone(),
        );
        let dev_ptr = create_device_ptr(host.clone(), Some(allocator.clone()), true);
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let texture_addrs = Arc::clone(&dev.state.texture_addrs);
        let free_saw_removed = Arc::new(Mutex::new(Vec::<(usize, bool)>::new()));
        {
            let texture_addrs = Arc::clone(&texture_addrs);
            let free_saw_removed = Arc::clone(&free_saw_removed);
            allocator.set_on_free(Some(Arc::new(move |addr, _| {
                let is_absent = texture_addrs.resolve(addr as u64).is_none();
                free_saw_removed.lock().unwrap().push((addr, is_absent));
            })));
        }

        let (hr, res_ptr) =
            call_committed_slot(dev_ptr, slot, &hp, &tdesc_mip0, Some(&IID_ID3D12RESOURCE));
        assert_eq!(hr, S_OK, "slot {slot}: committed texture creation failed");
        assert!(!res_ptr.is_null(), "slot {slot}");
        assert_eq!(
            resource_gpu_va(res_ptr),
            addr_ok as u64,
            "slot {slot}: GetGPUVirtualAddress must return guest.address"
        );
        assert!(
            dev.state.buffer_addrs.resolve(addr_ok as u64).is_none(),
            "slot {slot}: committed texture must not pollute buffer_addrs"
        );
        let res = unsafe { &*(res_ptr as *const ID3D12Resource) };
        let ResourceHandle::Texture { id: tex_id, format } = res.state.inner.handle else {
            panic!("slot {slot}: expected texture handle");
        };
        let entry = dev
            .state
            .texture_addrs
            .resolve(addr_ok as u64)
            .expect("committed Xbox texture must register in texture_addrs");
        assert_eq!(entry.texture_id, tex_id, "slot {slot}");
        assert_eq!(entry.format, format, "slot {slot}");
        assert_eq!(
            entry.dimension, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            "slot {slot}"
        );
        assert_eq!(entry.width, 8, "slot {slot}");
        assert_eq!(entry.height, 8, "slot {slot}");
        assert_eq!(entry.depth_or_array, 1, "slot {slot}");
        assert_eq!(
            entry.mip_levels, 4,
            "slot {slot}: mip_levels=0 must expand to 4"
        );

        // Resolve via Xbox CreateShaderResourceViewX (slot 70) using GetGPUVirtualAddress().
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 4,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            node_mask: 0,
        };
        let mut heap_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                ((*dev.vtbl).create_descriptor_heap)(
                    dev_ptr,
                    &heap_desc,
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    &mut heap_ptr,
                )
            },
            S_OK
        );
        let heap = unsafe { &*(heap_ptr as *const ID3D12DescriptorHeap) };
        let base_handle = unsafe { ((*heap.vtbl).get_cpu_handle)(heap_ptr) };
        let srv_x = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            first_element_or_mip: (4u64 << 32),
            gpu_virtual_address: resource_gpu_va(res_ptr),
            ..Default::default()
        };
        let tex_count_before = host.created_textures.lock().unwrap().len();
        let vtbl_words = unsafe { *(dev_ptr as *const *const usize) };
        let slot70: Slot70XboxSrvXFn = unsafe { std::mem::transmute(*vtbl_words.add(70)) };
        let srv_hr = unsafe {
            slot70(
                dev_ptr,
                std::ptr::from_ref(&tdesc_mip0).cast_mut().cast(),
                std::ptr::from_ref(&srv_x) as u64,
                base_handle.ptr as *const D3D12_RESOURCE_DESC,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(
            srv_hr, S_OK,
            "slot {slot}: CreateShaderResourceViewX failed"
        );
        assert_eq!(
            host.created_textures.lock().unwrap().len(),
            tex_count_before,
            "slot {slot}: SRV X must reuse committed texture from texture_addrs instead of creating an inline texture"
        );
        let views = host.created_texture_views.lock().unwrap();
        assert_eq!(
            views.len(),
            1,
            "slot {slot}: expected one created texture view"
        );
        assert_eq!(
            views[0].texture, tex_id,
            "slot {slot}: view must target committed tex_id"
        );
        drop(views);
        assert_eq!(unsafe { com_release(heap_ptr) }, 0);

        // Release: on_drop removes texture_addrs immediately; destroy_texture + allocator.free()
        // defer until DeviceState::drop.
        assert_eq!(unsafe { com_release(res_ptr) }, 0);
        assert!(dev.state.texture_addrs.resolve(addr_ok as u64).is_none());
        assert!(host.destroyed_textures.lock().unwrap().is_empty());

        // Failed QI (bogus_guid) is unexposed: removes texture_addrs and destroys/frees immediately.
        events.lock().unwrap().clear();
        let (bad_hr, bad_out) =
            call_committed_slot(dev_ptr, slot, &hp, &tdesc_mip0, Some(&bogus_guid()));
        assert_eq!(bad_hr, E_NOINTERFACE, "slot {slot}");
        assert!(bad_out.is_null(), "slot {slot}");
        assert!(
            dev.state
                .texture_addrs
                .resolve(addr_qi_fail as u64)
                .is_none()
        );
        let qi_evs = events.lock().unwrap().clone();
        let qi_destroy_pos = qi_evs.iter().position(|e| e == "destroy_texture").unwrap();
        let qi_free_pos = qi_evs.iter().position(|e| e == "free").unwrap();
        assert!(
            qi_destroy_pos < qi_free_pos,
            "slot {slot}: QI-fail destroy_texture must precede free"
        );

        // Device drop quiesces, destroys deferred texture, and frees addr_ok after destroy_texture.
        events.lock().unwrap().clear();
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
        let drop_evs = events.lock().unwrap().clone();
        let wait_pos = drop_evs.iter().position(|e| e == "wait_idle").unwrap();
        let destroy_pos = drop_evs
            .iter()
            .position(|e| e == "destroy_texture")
            .unwrap();
        let free_pos = drop_evs.iter().position(|e| e == "free").unwrap();
        assert!(
            wait_pos < destroy_pos && destroy_pos < free_pos,
            "slot {slot}: wait_idle < destroy_texture < free required, evs={drop_evs:?}"
        );
        assert_eq!(
            *free_saw_removed.lock().unwrap(),
            vec![(addr_qi_fail, true), (addr_ok, true)],
            "slot {slot}: texture_addrs must already be removed before allocator.free() runs"
        );
        drop(backing_ok);
        drop(backing_qi_fail);
    }

    // 2. 3D texture (depth_or_array=depth), 2D array (depth_or_array=array_layers),
    //    and depth-stencil texture (xbox_texture_backing=None, yet gpu_address & texture_addrs populated).
    {
        let mut tex3d = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            16,
            8,
            D3D12_RESOURCE_FLAG_NONE,
        );
        tex3d.dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        tex3d.depth_or_array_size = 6;
        tex3d.mip_levels = 2;

        let mut tex2d_arr = D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            16,
            16,
            D3D12_RESOURCE_FLAG_NONE,
        );
        tex2d_arr.depth_or_array_size = 5;
        tex2d_arr.mip_levels = 3;

        let depth_desc = D3D12_RESOURCE_DESC {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: 32,
            height: 16,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_D32_FLOAT,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        };

        let va_3d = 0x5100_0000usize;
        let va_arr = 0x5200_0000usize;
        let va_depth = 0x5300_0000usize;
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::new(events.clone()));
        let allocator = RecordingAllocator::new(
            [
                GuestAllocationOutcome::Allocated(va_3d),
                GuestAllocationOutcome::Allocated(va_arr),
                GuestAllocationOutcome::Allocated(va_depth),
            ],
            events,
        );
        let dev_ptr = create_device_ptr(host, Some(allocator), true);
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };

        for (desc, va, expected_depth_or_array, expected_mips, label) in [
            (&tex3d, va_3d, 6u16, 2u16, "3d"),
            (&tex2d_arr, va_arr, 5u16, 3u16, "2d-array"),
            (&depth_desc, va_depth, 1u16, 1u16, "depth-stencil"),
        ] {
            let (hr, res_ptr) =
                call_committed_slot(dev_ptr, 127, &hp, desc, Some(&IID_ID3D12RESOURCE));
            assert_eq!(hr, S_OK, "{label}");
            assert_eq!(resource_gpu_va(res_ptr), va as u64, "{label}");
            let entry = dev
                .state
                .texture_addrs
                .resolve(va as u64)
                .unwrap_or_else(|| panic!("{label}: missing texture_addrs entry"));
            assert_eq!(entry.dimension, desc.dimension, "{label}");
            assert_eq!(entry.width, desc.width, "{label}");
            assert_eq!(entry.height, desc.height, "{label}");
            assert_eq!(entry.depth_or_array, expected_depth_or_array, "{label}");
            assert_eq!(entry.mip_levels, expected_mips, "{label}");
            assert!(
                dev.state.buffer_addrs.resolve(va as u64).is_none(),
                "{label}"
            );
            assert_eq!(unsafe { com_release(res_ptr) }, 0);
            assert!(
                dev.state.texture_addrs.resolve(va as u64).is_none(),
                "{label}"
            );
        }
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }
}

#[test]
fn committed_textures_return_zero_without_xbox_guest_allocation_and_on_windows_origin() {
    use nyxia_d3d12::device::ID3D12Device;

    let tdesc = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        16,
        16,
        D3D12_RESOURCE_FLAG_NONE,
    );
    let hp = heap_props(D3D12_HEAP_TYPE_DEFAULT);

    // 1. Xbox with NO guest allocator -> gpu_address == 0 on all 4 committed slots.
    {
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::new(events));
        let dev_ptr = create_device_ptr(host, None, true);
        for slot in [27u32, 69, 76, 127] {
            let (hr, res_ptr) =
                call_committed_slot(dev_ptr, slot, &hp, &tdesc, Some(&IID_ID3D12RESOURCE));
            assert_eq!(hr, S_OK, "xbox no-alloc slot {slot}");
            assert_eq!(resource_gpu_va(res_ptr), 0, "xbox no-alloc slot {slot}");
            assert_eq!(unsafe { com_release(res_ptr) }, 0);
        }
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }

    // 2. Xbox with guest allocator returning Skipped -> gpu_address == 0 on all 4 committed slots.
    {
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::new(events.clone()));
        let allocator = RecordingAllocator::new(
            [
                GuestAllocationOutcome::Skipped,
                GuestAllocationOutcome::Skipped,
                GuestAllocationOutcome::Skipped,
                GuestAllocationOutcome::Skipped,
            ],
            events,
        );
        let dev_ptr = create_device_ptr(host, Some(allocator), true);
        for slot in [27u32, 69, 76, 127] {
            let (hr, res_ptr) =
                call_committed_slot(dev_ptr, slot, &hp, &tdesc, Some(&IID_ID3D12RESOURCE));
            assert_eq!(hr, S_OK, "xbox skipped slot {slot}");
            assert_eq!(resource_gpu_va(res_ptr), 0, "xbox skipped slot {slot}");
            assert_eq!(unsafe { com_release(res_ptr) }, 0);
        }
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }

    // 3. Windows-origin WITH a GuestResourceAllocator allocating non-zero addresses ->
    //    GetGPUVirtualAddress MUST remain 0 and texture_addrs MUST NOT be populated!
    {
        let addrs = [0x6100_0000usize, 0x6200_0000usize, 0x6300_0000usize];
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::new(events.clone()));
        let allocator = RecordingAllocator::new(
            addrs.into_iter().map(GuestAllocationOutcome::Allocated),
            events,
        );
        let dev_ptr = create_device_ptr(host, Some(allocator.clone()), false);
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        for (slot, addr) in [27u32, 69, 76].into_iter().zip(addrs) {
            let (hr, res_ptr) =
                call_committed_slot(dev_ptr, slot, &hp, &tdesc, Some(&IID_ID3D12RESOURCE));
            assert_eq!(hr, S_OK, "windows slot {slot}");
            assert_eq!(
                resource_gpu_va(res_ptr),
                0,
                "windows slot {slot}: GetGPUVirtualAddress must stay 0 even with guest allocation"
            );
            assert!(
                dev.state.texture_addrs.resolve(addr as u64).is_none(),
                "windows slot {slot}: texture_addrs must not be populated"
            );
            assert!(
                dev.state.buffer_addrs.resolve(addr as u64).is_none(),
                "windows slot {slot}: buffer_addrs must not be populated"
            );
            assert_eq!(unsafe { com_release(res_ptr) }, 0);
        }
        assert!(allocator.frees().is_empty());
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
        assert_eq!(allocator.frees().len(), 3);
    }
}

#[test]
fn reserved_and_heap_placed_textures_keep_zero_gpu_va() {
    use nyxia_d3d12::com::IID_ID3D12HEAP;
    use nyxia_d3d12::device::ID3D12Device;
    use nyxia_d3d12::types::{D3D12_HEAP_DESC, D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE};

    let tdesc = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        16,
        16,
        D3D12_RESOURCE_FLAG_NONE,
    );
    let tdesc1 = desc_to_desc1(&tdesc);

    for xbox_origin in [false, true] {
        let events = Arc::new(Mutex::new(Vec::new()));
        let host = Arc::new(RecordingHost::with_placed_and_sparse(events.clone()));
        let allocator =
            RecordingAllocator::new([GuestAllocationOutcome::Allocated(0x7000_0000)], events);
        let dev_ptr = create_device_ptr(host, Some(allocator.clone()), xbox_origin);
        let dev = unsafe { &*(dev_ptr as *const ID3D12Device) };
        let vtbl = unsafe { &*dev.vtbl };

        // Create heap for heap-based placed textures.
        let hdesc = D3D12_HEAP_DESC {
            size_in_bytes: 1024 * 1024,
            properties: heap_props(D3D12_HEAP_TYPE_DEFAULT),
            alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
            flags: D3D12_HEAP_FLAG_NONE,
        };
        let mut heap_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { (vtbl.create_heap)(dev_ptr, &hdesc, &IID_ID3D12HEAP, &mut heap_ptr) },
            S_OK
        );

        // Slot 29: CreatePlacedResource texture stays 0 on both Windows and Xbox.
        let mut placed0: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (vtbl.create_placed_resource)(
                    dev_ptr,
                    heap_ptr,
                    0,
                    &tdesc,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut placed0,
                )
            },
            S_OK
        );
        assert_eq!(resource_gpu_va(placed0), 0);
        assert_eq!(unsafe { com_release(placed0) }, 0);

        // Slot 77: CreatePlacedResource2 texture stays 0 on both Windows and Xbox.
        let mut placed2: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (vtbl.create_placed_resource2)(
                    dev_ptr,
                    heap_ptr,
                    0,
                    &tdesc1,
                    D3D12_BARRIER_LAYOUT_COMMON,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut placed2,
                )
            },
            S_OK
        );
        assert_eq!(resource_gpu_va(placed2), 0);
        assert_eq!(unsafe { com_release(placed2) }, 0);

        if !xbox_origin {
            // Slot 70 (Windows): CreatePlacedResource1 texture stays 0.
            let mut placed1: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    (vtbl.create_placed_resource1)(
                        dev_ptr,
                        heap_ptr,
                        0,
                        &tdesc1,
                        D3D12_RESOURCE_STATE_COMMON,
                        std::ptr::null(),
                        &IID_ID3D12RESOURCE,
                        &mut placed1,
                    )
                },
                S_OK
            );
            assert_eq!(resource_gpu_va(placed1), 0);
            assert_eq!(unsafe { com_release(placed1) }, 0);

            // Slot 78 (Windows): CreateReservedResource2 texture stays 0.
            let mut reserved_desc = tdesc;
            reserved_desc.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
            let mut reserved_out: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    (vtbl.create_reserved_resource2)(
                        dev_ptr,
                        (&reserved_desc as *const D3D12_RESOURCE_DESC) as usize,
                        D3D12_BARRIER_LAYOUT_COMMON as usize,
                        0,
                        0,
                        0,
                        0,
                        (&IID_ID3D12RESOURCE as *const GUID) as usize,
                        (&mut reserved_out as *mut *mut c_void) as usize,
                    )
                },
                S_OK
            );
            assert_eq!(resource_gpu_va(reserved_out), 0);
            assert_eq!(unsafe { com_release(reserved_out) }, 0);
        }

        // Neither heap-based placed nor reserved textures consult the guest allocator or populate texture_addrs.
        assert!(allocator.allocations().is_empty());
        assert!(dev.state.texture_addrs.resolve(0x7000_0000).is_none());
        assert_eq!(unsafe { com_release(heap_ptr) }, 0);
        assert_eq!(unsafe { com_release(dev_ptr) }, 0);
    }
}
