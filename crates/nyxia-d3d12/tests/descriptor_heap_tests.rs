//! Clean-room synthetic tests for the public D3D12 descriptor-heap contract (M8O, issue #156).
//!
//! All descriptors, buffers, GUIDs, and handles are synthetic. No live title data is used.

use nyxia_d3d12::nyxia_guest_fn_ptr;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::{align_of, transmute};
use std::process::Command;
use std::sync::{Arc, Mutex};

use gantry_host_api::HostGpu;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorKind, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::error::{GpuError, GpuResult};
use gantry_host_api::handle::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
    HeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc, TableRange,
};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MappedRange, MemoryHeapDesc, ResourceState, TextureDesc,
    TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

use nyxia_d3d12::cmdlist::{
    BufferAddressRegistry, ID3D12GraphicsCommandList, ID3D12XboxGraphicsCommandListVtbl,
};
use nyxia_d3d12::com::{
    ComPtr, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_OUTOFMEMORY, GUID, HRESULT,
    IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12DESCRIPTOR_HEAP, IID_ID3D12DEVICE_CHILD,
    IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12OBJECT, IID_ID3D12PAGEABLE, IID_ID3D12RESOURCE,
    IID_ID3D12ROOT_SIGNATURE, IID_IUNKNOWN, IUnknownVtbl, S_FALSE, S_OK,
};
use nyxia_d3d12::device::{ID3D12Device, create_device};
use nyxia_d3d12::heap::{
    CpuDescriptorSlot, DESCRIPTOR_HANDLE_INCREMENT, ID3D12DescriptorHeap,
    MAX_DESCRIPTOR_HEAP_DESCRIPTORS, decode_gpu_handle, encode_gpu_handle,
};
use nyxia_d3d12::resource::{ID3D12Resource, ResourceHandle};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::types::{
    D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_BUFFER_SRV_FLAG_RAW, D3D12_BUFFER_UAV_FLAG_RAW,
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_CONSTANT_BUFFER_VIEW_DESC, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_NUM_TYPES,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
    D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RECT, D3D12_RENDER_TARGET_VIEW_DESC, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_DEPTH_WRITE,
    D3D12_SAMPLER_DESC, D3D12_SAMPLER_DESC2, D3D12_SHADER_RESOURCE_VIEW_DESC,
    D3D12_SHADER_RESOURCE_VIEW_DESC_X, D3D12_SRV_DIMENSION_BUFFER, D3D12_UAV_DIMENSION_BUFFER,
    D3D12_UNORDERED_ACCESS_VIEW_DESC, D3D12_UNORDERED_ACCESS_VIEW_DESC_X, D3D12_VERTEX_BUFFER_VIEW,
    D3D12_VIEWPORT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN,
};

// ---------------------------------------------------------------------------
// Synthetic test constants/fixtures (no guest/title data)
// ---------------------------------------------------------------------------

/// Synthetic observed large shader-visible heap slot count recorded for M8O/#160.
const OBSERVED_LARGE_HEAP_DESCRIPTORS: u32 = 1_245_184;

// ---------------------------------------------------------------------------
// Host test double: MockHost for non-descriptor objects, deterministic
// descriptor-heap storage/recording and failure injection.
// ---------------------------------------------------------------------------

struct HostHeap {
    desc: DescriptorHeapDesc,
    slots: Vec<Option<Descriptor>>,
    flushes: u32,
}

#[derive(Default)]
struct DescriptorHostState {
    heaps: BTreeMap<DescriptorHeapId, HostHeap>,
    next_id: u32,
}

struct RecordingHost {
    inner: MockHost,
    features: Features,
    descriptor_slot_storage: bool,
    descriptors: Mutex<DescriptorHostState>,
    created_heaps: Mutex<Vec<DescriptorHeapDesc>>,
    destroyed_heaps: Mutex<Vec<DescriptorHeapId>>,
    write_calls: Mutex<Vec<(DescriptorHeapId, u32, Vec<Descriptor>)>>,
    copy_calls: Mutex<Vec<Vec<DescriptorCopy>>>,
    flush_calls: Mutex<Vec<DescriptorRange>>,
    table_calls: Mutex<Vec<(u32, Vec<DescriptorRange>)>>,
    root_constants_calls: Mutex<Vec<(u32, Vec<u32>)>>,
    root_descriptor_calls: Mutex<Vec<RootDescriptor>>,
    viewport_calls: Mutex<Vec<Vec<Viewport>>>,
    scissor_calls: Mutex<Vec<Vec<ScissorRect>>>,
    vertex_buffer_calls: Mutex<Vec<(u32, Vec<VertexBufferView>)>>,
    barrier_calls: Mutex<Vec<Vec<Barrier>>>,
    descriptor_heap_bind_calls: Mutex<Vec<Vec<DescriptorHeapId>>>,
    clears: Mutex<Vec<(u8, TextureViewId)>>,
    clear_color_calls: Mutex<Vec<(TextureViewId, [f32; 4])>>,
    render_passes: Mutex<Vec<(Vec<TextureViewId>, Option<TextureViewId>)>>,
    render_pass_end_calls: Mutex<Vec<CommandListId>>,
    fail_create_heap: Mutex<Option<GpuError>>,
    fail_write: Mutex<Option<GpuError>>,
    fail_copy: Mutex<Option<GpuError>>,
    fail_view_at: Mutex<Option<usize>>,
    bda_override: Mutex<Option<u64>>,
    bda_error: Mutex<Option<GpuError>>,
    import_alignment: Mutex<Option<u64>>,
    fail_import: Mutex<Option<GpuError>>,
    import_calls: Mutex<Vec<(BufferDesc, usize)>>,
    imported_buffers: Mutex<BTreeMap<BufferId, u64>>,
    destroyed_buffers: Mutex<Vec<BufferId>>,
    lifecycle_events: Mutex<Vec<String>>,
    next_import_id: Mutex<u32>,
    view_create_calls: Mutex<Vec<TextureViewDesc>>,
    view_destroy_calls: Mutex<Vec<TextureViewId>>,
}

impl RecordingHost {
    fn new() -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.max_descriptor_heap_size = 1 << 24;
        features.descriptor_heap_roots = true;
        Self {
            inner,
            features,
            descriptor_slot_storage: true,
            descriptors: Mutex::new(DescriptorHostState::default()),
            created_heaps: Mutex::new(Vec::new()),
            destroyed_heaps: Mutex::new(Vec::new()),
            write_calls: Mutex::new(Vec::new()),
            copy_calls: Mutex::new(Vec::new()),
            flush_calls: Mutex::new(Vec::new()),
            table_calls: Mutex::new(Vec::new()),
            root_constants_calls: Mutex::new(Vec::new()),
            root_descriptor_calls: Mutex::new(Vec::new()),
            viewport_calls: Mutex::new(Vec::new()),
            scissor_calls: Mutex::new(Vec::new()),
            vertex_buffer_calls: Mutex::new(Vec::new()),
            barrier_calls: Mutex::new(Vec::new()),
            descriptor_heap_bind_calls: Mutex::new(Vec::new()),
            clears: Mutex::new(Vec::new()),
            clear_color_calls: Mutex::new(Vec::new()),
            render_passes: Mutex::new(Vec::new()),
            render_pass_end_calls: Mutex::new(Vec::new()),
            fail_create_heap: Mutex::new(None),
            fail_write: Mutex::new(None),
            fail_copy: Mutex::new(None),
            fail_view_at: Mutex::new(None),
            bda_override: Mutex::new(None),
            bda_error: Mutex::new(None),
            import_alignment: Mutex::new(None),
            fail_import: Mutex::new(None),
            import_calls: Mutex::new(Vec::new()),
            imported_buffers: Mutex::new(BTreeMap::new()),
            destroyed_buffers: Mutex::new(Vec::new()),
            lifecycle_events: Mutex::new(Vec::new()),
            next_import_id: Mutex::new(500),
            view_create_calls: Mutex::new(Vec::new()),
            view_destroy_calls: Mutex::new(Vec::new()),
        }
    }

    fn with_max_descriptor_heap_size(max: u32) -> Self {
        let mut host = Self::new();
        host.features.max_descriptor_heap_size = max;
        host
    }

    /// Record heap creation/destruction and descriptor metadata without allocating a per-slot
    /// host-side descriptor vector (for memory-bounded large-count tests).
    fn without_descriptor_slot_storage() -> Self {
        let mut host = Self::new();
        host.descriptor_slot_storage = false;
        host
    }

    fn set_fail_create_heap(&self, error: Option<GpuError>) {
        *self.fail_create_heap.lock().unwrap() = error;
    }

    fn set_fail_write(&self, error: Option<GpuError>) {
        *self.fail_write.lock().unwrap() = error;
    }

    fn set_fail_copy(&self, error: Option<GpuError>) {
        *self.fail_copy.lock().unwrap() = error;
    }

    fn set_fail_view_at(&self, call_index: Option<usize>) {
        *self.fail_view_at.lock().unwrap() = call_index;
    }

    fn set_bda_override(&self, address: Option<u64>) {
        *self.bda_override.lock().unwrap() = address;
    }

    fn set_bda_error(&self, error: Option<GpuError>) {
        *self.bda_error.lock().unwrap() = error;
    }

    fn set_import_alignment(&self, align: Option<u64>) {
        *self.import_alignment.lock().unwrap() = align;
    }

    fn import_calls(&self) -> Vec<(BufferDesc, usize)> {
        self.import_calls.lock().unwrap().clone()
    }

    fn destroyed_buffers(&self) -> Vec<BufferId> {
        self.destroyed_buffers.lock().unwrap().clone()
    }

    fn lifecycle_events(&self) -> Vec<String> {
        self.lifecycle_events.lock().unwrap().clone()
    }

    fn clear_lifecycle_events(&self) {
        self.lifecycle_events.lock().unwrap().clear();
    }

    fn clear_root_descriptor_calls(&self) {
        self.root_descriptor_calls.lock().unwrap().clear();
    }

    fn created_heaps(&self) -> Vec<DescriptorHeapDesc> {
        self.created_heaps.lock().unwrap().clone()
    }

    fn destroyed_heaps(&self) -> Vec<DescriptorHeapId> {
        self.destroyed_heaps.lock().unwrap().clone()
    }

    fn write_calls(&self) -> Vec<(DescriptorHeapId, u32, Vec<Descriptor>)> {
        self.write_calls.lock().unwrap().clone()
    }

    fn clear_write_calls(&self) {
        self.write_calls.lock().unwrap().clear();
    }

    fn copy_calls(&self) -> Vec<Vec<DescriptorCopy>> {
        self.copy_calls.lock().unwrap().clone()
    }

    fn clear_copy_calls(&self) {
        self.copy_calls.lock().unwrap().clear();
    }

    fn flush_calls(&self) -> Vec<DescriptorRange> {
        self.flush_calls.lock().unwrap().clone()
    }

    fn clear_flush_calls(&self) {
        self.flush_calls.lock().unwrap().clear();
    }

    fn table_calls(&self) -> Vec<(u32, Vec<DescriptorRange>)> {
        self.table_calls.lock().unwrap().clone()
    }

    fn root_constants_calls(&self) -> Vec<(u32, Vec<u32>)> {
        self.root_constants_calls.lock().unwrap().clone()
    }

    fn root_descriptor_calls(&self) -> Vec<RootDescriptor> {
        self.root_descriptor_calls.lock().unwrap().clone()
    }

    fn viewport_calls(&self) -> Vec<Vec<Viewport>> {
        self.viewport_calls.lock().unwrap().clone()
    }

    fn scissor_calls(&self) -> Vec<Vec<ScissorRect>> {
        self.scissor_calls.lock().unwrap().clone()
    }

    fn vertex_buffer_calls(&self) -> Vec<(u32, Vec<VertexBufferView>)> {
        self.vertex_buffer_calls.lock().unwrap().clone()
    }

    fn barrier_calls(&self) -> Vec<Vec<Barrier>> {
        self.barrier_calls.lock().unwrap().clone()
    }

    fn descriptor_heap_bind_calls(&self) -> Vec<Vec<DescriptorHeapId>> {
        self.descriptor_heap_bind_calls.lock().unwrap().clone()
    }

    fn clear_calls(&self) -> Vec<(u8, TextureViewId)> {
        self.clears.lock().unwrap().clone()
    }

    fn clear_color_calls(&self) -> Vec<(TextureViewId, [f32; 4])> {
        self.clear_color_calls.lock().unwrap().clone()
    }

    fn render_passes(&self) -> Vec<(Vec<TextureViewId>, Option<TextureViewId>)> {
        self.render_passes.lock().unwrap().clone()
    }

    fn render_pass_end_calls(&self) -> Vec<CommandListId> {
        self.render_pass_end_calls.lock().unwrap().clone()
    }

    fn view_create_calls(&self) -> Vec<TextureViewDesc> {
        self.view_create_calls.lock().unwrap().clone()
    }

    fn view_destroy_calls(&self) -> Vec<TextureViewId> {
        self.view_destroy_calls.lock().unwrap().clone()
    }

    fn host_descriptor(&self, heap: DescriptorHeapId, slot: u32) -> Option<Descriptor> {
        let state = self.descriptors.lock().unwrap();
        state
            .heaps
            .get(&heap)?
            .slots
            .get(slot as usize)
            .copied()
            .flatten()
    }

    fn host_heap_flushes(&self, heap: DescriptorHeapId) -> u32 {
        let state = self.descriptors.lock().unwrap();
        state.heaps.get(&heap).map_or(0, |h| h.flushes)
    }
}

macro_rules! forward_hostgpu_rest {
    () => {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }

        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }

        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }

        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }

        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }

        fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(texture)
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

        fn bind_graphics_pipeline(
            &self,
            _list: CommandListId,
            _pipeline: GraphicsPipelineId,
        ) -> GpuResult<()> {
            Ok(())
        }

        fn bind_compute_pipeline(
            &self,
            _list: CommandListId,
            _pipeline: ComputePipelineId,
        ) -> GpuResult<()> {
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
            self.lifecycle_events
                .lock()
                .unwrap()
                .push("wait_idle".to_string());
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
    };
}

impl HostGpu for RecordingHost {
    fn global_barriers(
        &self,
        _list: CommandListId,
        _barriers: &[gantry_host_api::execution::GlobalBarrier],
    ) -> GpuResult<()> {
        Ok(())
    }
    forward_hostgpu_rest!();

    fn features(&self) -> &Features {
        &self.features
    }

    fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
        if let Some(error) = *self.bda_error.lock().unwrap() {
            return Err(error);
        }
        if let Some(addr) = *self.bda_override.lock().unwrap() {
            return Ok(addr);
        }
        if let Some(&addr) = self.imported_buffers.lock().unwrap().get(&buffer) {
            return Ok(addr);
        }
        self.inner.buffer_address(buffer)
    }

    fn host_memory_import_alignment(&self) -> Option<u64> {
        *self.import_alignment.lock().unwrap()
    }

    unsafe fn import_host_buffer(&self, desc: &BufferDesc, host_ptr: usize) -> GpuResult<BufferId> {
        self.import_calls.lock().unwrap().push((*desc, host_ptr));
        if let Some(err) = self.fail_import.lock().unwrap().clone() {
            return Err(err);
        }
        let mut next = self.next_import_id.lock().unwrap();
        let idx = *next;
        *next += 1;
        let id = BufferId::new(idx, 1);
        let bda = 0x0000_0004_0000_0000 + u64::from(idx) * 0x10_0000;
        self.imported_buffers.lock().unwrap().insert(id, bda);
        self.lifecycle_events
            .lock()
            .unwrap()
            .push(format!("import:{idx}"));
        Ok(id)
    }

    fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
        self.inner.create_buffer(desc)
    }

    fn destroy_buffer(&self, buffer: BufferId) {
        self.destroyed_buffers.lock().unwrap().push(buffer);
        self.lifecycle_events
            .lock()
            .unwrap()
            .push(format!("destroy:{}", buffer.index()));
        if self
            .imported_buffers
            .lock()
            .unwrap()
            .remove(&buffer)
            .is_some()
        {
            return;
        }
        self.inner.destroy_buffer(buffer);
    }

    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }

    fn destroy_texture(&self, texture: TextureId) {
        self.inner.destroy_texture(texture);
    }

    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        let index = {
            let mut calls = self.view_create_calls.lock().unwrap();
            let index = calls.len();
            calls.push(*desc);
            index
        };
        if *self.fail_view_at.lock().unwrap() == Some(index) {
            return Err(GpuError::Unsupported("view create failure"));
        }
        self.inner.create_texture_view(desc)
    }

    fn destroy_texture_view(&self, view: TextureViewId) {
        self.view_destroy_calls.lock().unwrap().push(view);
        self.inner.destroy_texture_view(view);
    }

    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.created_heaps.lock().unwrap().push(*desc);
        if let Some(error) = *self.fail_create_heap.lock().unwrap() {
            return Err(error);
        }
        if desc.count == 0 {
            return Err(GpuError::InvalidArgument("empty descriptor heap"));
        }
        if desc.count > self.features.max_descriptor_heap_size {
            return Err(GpuError::OutOfMemory);
        }
        let mut state = self.descriptors.lock().unwrap();
        let id = DescriptorHeapId::new(state.next_id, 1);
        state.next_id = state.next_id.wrapping_add(1);
        let slots = if self.descriptor_slot_storage {
            vec![None; desc.count as usize]
        } else {
            Vec::new()
        };
        state.heaps.insert(
            id,
            HostHeap {
                desc: *desc,
                slots,
                flushes: 0,
            },
        );
        Ok(id)
    }

    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.destroyed_heaps.lock().unwrap().push(heap);
        self.descriptors.lock().unwrap().heaps.remove(&heap);
    }

    fn write_descriptors(
        &self,
        heap: DescriptorHeapId,
        first: u32,
        descriptors: &[Descriptor],
    ) -> GpuResult<()> {
        self.write_calls
            .lock()
            .unwrap()
            .push((heap, first, descriptors.to_vec()));
        if let Some(error) = *self.fail_write.lock().unwrap() {
            return Err(error);
        }
        let mut state = self.descriptors.lock().unwrap();
        let Some(host_heap) = state.heaps.get_mut(&heap) else {
            return Err(GpuError::InvalidHandle);
        };
        if host_heap.slots.len() != host_heap.desc.count as usize {
            return Err(GpuError::Unsupported(
                "synthetic host heap has no per-slot storage",
            ));
        }
        let end = first
            .checked_add(descriptors.len() as u32)
            .ok_or(GpuError::OutOfRange)?;
        if end > host_heap.desc.count {
            return Err(GpuError::OutOfRange);
        }
        for descriptor in descriptors {
            match (host_heap.desc.kind, descriptor) {
                (DescriptorKind::Sampler, Descriptor::Sampler(_))
                | (DescriptorKind::Sampler, Descriptor::SamplerEx(_)) => {}
                (
                    DescriptorKind::ConstantBufferView
                    | DescriptorKind::ShaderResourceView
                    | DescriptorKind::UnorderedAccessView,
                    Descriptor::Buffer(_),
                )
                | (
                    DescriptorKind::ShaderResourceView | DescriptorKind::UnorderedAccessView,
                    Descriptor::Texture(_),
                )
                | (
                    DescriptorKind::ShaderResourceView | DescriptorKind::UnorderedAccessView,
                    Descriptor::StorageTexture(_),
                ) => {}
                _ => return Err(GpuError::InvalidArgument("descriptor kind mismatch")),
            }
        }
        for (offset, descriptor) in descriptors.iter().enumerate() {
            host_heap.slots[first as usize + offset] = Some(*descriptor);
        }
        Ok(())
    }

    fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
        self.copy_calls.lock().unwrap().push(copies.to_vec());
        if let Some(error) = *self.fail_copy.lock().unwrap() {
            return Err(error);
        }
        let mut state = self.descriptors.lock().unwrap();
        for copy in copies {
            if !copy.is_balanced() {
                return Err(GpuError::InvalidArgument("descriptor copy length mismatch"));
            }
            let Some(src) = state.heaps.get(&copy.src.heap) else {
                return Err(GpuError::InvalidHandle);
            };
            if copy.src.end() > src.desc.count {
                return Err(GpuError::OutOfRange);
            }
            let Some(dst) = state.heaps.get(&copy.dst.heap) else {
                return Err(GpuError::InvalidHandle);
            };
            if copy.dst.end() > dst.desc.count {
                return Err(GpuError::OutOfRange);
            }
            if src.desc.kind != dst.desc.kind {
                return Err(GpuError::InvalidArgument("descriptor copy kind mismatch"));
            }
        }
        for copy in copies {
            let values: Vec<Option<Descriptor>> = {
                let src = state.heaps.get(&copy.src.heap).unwrap();
                if src.slots.len() != src.desc.count as usize {
                    return Err(GpuError::Unsupported(
                        "synthetic host heap has no per-slot storage",
                    ));
                }
                src.slots[copy.src.first as usize..copy.src.end() as usize].to_vec()
            };
            let dst = state.heaps.get_mut(&copy.dst.heap).unwrap();
            if dst.slots.len() != dst.desc.count as usize {
                return Err(GpuError::Unsupported(
                    "synthetic host heap has no per-slot storage",
                ));
            }
            for (offset, value) in values.into_iter().enumerate() {
                dst.slots[copy.dst.first as usize + offset] = value;
            }
        }
        Ok(())
    }

    fn descriptors_written(&self, range: DescriptorRange) {
        self.flush_calls.lock().unwrap().push(range);
        if let Some(host_heap) = self.descriptors.lock().unwrap().heaps.get_mut(&range.heap) {
            host_heap.flushes = host_heap.flushes.saturating_add(1);
        }
    }

    fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        self.barrier_calls.lock().unwrap().push(barriers.to_vec());
        self.inner.barriers(list, barriers)
    }

    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.viewport_calls.lock().unwrap().push(viewports.to_vec());
        self.inner.set_viewports(list, viewports)
    }

    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
        self.scissor_calls.lock().unwrap().push(scissors.to_vec());
        self.inner.set_scissors(list, scissors)
    }

    fn set_root_descriptor(
        &self,
        list: CommandListId,
        descriptor: RootDescriptor,
    ) -> GpuResult<()> {
        self.root_descriptor_calls.lock().unwrap().push(descriptor);
        self.inner.set_root_descriptor(list, descriptor)
    }

    fn set_vertex_buffers(
        &self,
        list: CommandListId,
        first_slot: u32,
        views: &[VertexBufferView],
    ) -> GpuResult<()> {
        self.vertex_buffer_calls
            .lock()
            .unwrap()
            .push((first_slot, views.to_vec()));
        self.inner.set_vertex_buffers(list, first_slot, views)
    }

    fn clear_render_target(
        &self,
        _list: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.clears.lock().unwrap().push((0, view));
        self.clear_color_calls.lock().unwrap().push((view, color));
        Ok(())
    }

    fn clear_depth_stencil(
        &self,
        _list: CommandListId,
        view: TextureViewId,
        _depth: f32,
        _stencil: u8,
    ) -> GpuResult<()> {
        self.clears.lock().unwrap().push((1, view));
        Ok(())
    }

    fn begin_render_pass(&self, _list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
        let colors = desc.colors.iter().map(|color| color.view).collect();
        let depth = desc.depth.map(|depth| depth.view);
        self.render_passes.lock().unwrap().push((colors, depth));
        Ok(())
    }

    fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
        self.render_pass_end_calls.lock().unwrap().push(list);
        Ok(())
    }

    fn set_root_constants(
        &self,
        _list: CommandListId,
        constants: RootConstants<'_>,
    ) -> GpuResult<()> {
        self.root_constants_calls
            .lock()
            .unwrap()
            .push((constants.parameter, constants.data.to_vec()));
        Ok(())
    }

    fn set_descriptor_table(
        &self,
        _list: CommandListId,
        table: DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.table_calls
            .lock()
            .unwrap()
            .push((table.parameter, table.ranges.to_vec()));
        Ok(())
    }

    fn set_descriptor_heaps(
        &self,
        _list: CommandListId,
        heaps: &[DescriptorHeapId],
    ) -> GpuResult<()> {
        self.descriptor_heap_bind_calls
            .lock()
            .unwrap()
            .push(heaps.to_vec());
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// COM / device helpers
// ---------------------------------------------------------------------------

fn make_device(host: &Arc<RecordingHost>) -> ComPtr<ID3D12Device> {
    let host_dyn: Arc<dyn HostGpu> = host.clone();
    create_device(host_dyn)
}

unsafe fn com_release(ptr: *mut c_void) -> u32 {
    // SAFETY: Caller passes a live COM object pointer whose first word is a vtable pointer.
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) }
}

fn com_qi(ptr: *mut c_void, iid: &GUID, out: &mut *mut c_void) -> HRESULT {
    // SAFETY: `ptr` is a live COM object pointer whose first word is a vtable pointer.
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).query_interface)(ptr, iid, out) }
}

fn heap_ref_count(ptr: *mut c_void) -> u32 {
    // SAFETY: `ptr` is a live ID3D12DescriptorHeap COM pointer.
    let heap = unsafe { &*(ptr as *const ID3D12DescriptorHeap) };
    heap.ref_count()
}

fn create_heap_raw(
    dev: &ComPtr<ID3D12Device>,
    desc: &D3D12_DESCRIPTOR_HEAP_DESC,
    riid: &GUID,
) -> (HRESULT, *mut c_void) {
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr =
        unsafe { ((*dev.vtbl).create_descriptor_heap)(dev.as_void_ptr(), desc, riid, &mut out) };
    (hr, out)
}

fn create_heap_ok(
    dev: &ComPtr<ID3D12Device>,
    ty: u32,
    count: u32,
    flags: u32,
    node_mask: u32,
) -> *mut c_void {
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty,
        num_descriptors: count,
        flags,
        node_mask,
    };
    let (hr, out) = create_heap_raw(dev, &desc, &IID_ID3D12DESCRIPTOR_HEAP);
    assert_eq!(hr, S_OK);
    assert!(!out.is_null());
    out
}

fn heap_desc(heap: *mut c_void) -> D3D12_DESCRIPTOR_HEAP_DESC {
    // SAFETY: `heap` is a live ID3D12DescriptorHeap COM pointer.
    let obj = unsafe { &*(heap as *const ID3D12DescriptorHeap) };
    let mut desc = D3D12_DESCRIPTOR_HEAP_DESC::default();
    let ret = unsafe { ((*obj.vtbl).get_desc)(heap, std::ptr::from_mut(&mut desc).cast()) };
    assert_eq!(ret, std::ptr::from_mut(&mut desc));
    desc
}

fn heap_cpu_handle(heap: *mut c_void) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    // SAFETY: `heap` is a live ID3D12DescriptorHeap COM pointer.
    let obj = unsafe { &*(heap as *const ID3D12DescriptorHeap) };
    unsafe { ((*obj.vtbl).get_cpu_handle)(heap) }
}

fn heap_gpu_handle(heap: *mut c_void) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    // SAFETY: `heap` is a live ID3D12DescriptorHeap COM pointer.
    let obj = unsafe { &*(heap as *const ID3D12DescriptorHeap) };
    unsafe { ((*obj.vtbl).get_gpu_handle)(heap) }
}

fn cpu_at(base: D3D12_CPU_DESCRIPTOR_HANDLE, slot: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: base.ptr + slot * DESCRIPTOR_HANDLE_INCREMENT,
    }
}

fn gpu_at(base: D3D12_GPU_DESCRIPTOR_HANDLE, slot: usize) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: base.ptr + (slot * DESCRIPTOR_HANDLE_INCREMENT) as u64,
    }
}

fn create_cbv(
    dev: &ComPtr<ID3D12Device>,
    desc: &D3D12_CONSTANT_BUFFER_VIEW_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    unsafe { ((*dev.vtbl).create_constant_buffer_view)(dev.as_void_ptr(), desc, dest) };
}

fn create_sampler(
    dev: &ComPtr<ID3D12Device>,
    desc: &D3D12_SAMPLER_DESC,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    unsafe { ((*dev.vtbl).create_sampler)(dev.as_void_ptr(), desc, dest) };
}

fn create_sampler2(
    dev: &ComPtr<ID3D12Device>,
    desc: &D3D12_SAMPLER_DESC2,
    dest: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    type Sampler2Fn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const D3D12_SAMPLER_DESC2,
            D3D12_CPU_DESCRIPTOR_HANDLE,
        )
    );
    let vtbl = unsafe { *(dev.as_void_ptr() as *const *const usize) };
    // SAFETY: Slot 79 is the public Windows-origin CreateSampler2 ABI used by the device vtbl.
    let f = unsafe { transmute::<usize, Sampler2Fn>(*vtbl.add(79)) };
    unsafe { f(dev.as_void_ptr(), desc, dest) };
}

fn create_texture_resource(
    dev: &ComPtr<ID3D12Device>,
    format: u32,
    flags: u32,
    state: u32,
) -> *mut c_void {
    create_texture_resource_with_mips(dev, format, flags, state, 1)
}

fn create_texture_resource_with_mips(
    dev: &ComPtr<ID3D12Device>,
    format: u32,
    flags: u32,
    state: u32,
    mip_levels: u16,
) -> *mut c_void {
    let heap_props = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
    let mut desc = D3D12_RESOURCE_DESC::texture_2d(format, 64, 64, flags);
    desc.mip_levels = mip_levels;
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_committed_resource)(
            dev.as_void_ptr(),
            &heap_props,
            D3D12_HEAP_FLAG_NONE,
            &desc,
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

fn create_buffer_resource(dev: &ComPtr<ID3D12Device>, size: u64, flags: u32) -> *mut c_void {
    let heap_props = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
    let desc = D3D12_RESOURCE_DESC::buffer(size, flags);
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_committed_resource)(
            dev.as_void_ptr(),
            &heap_props,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            std::ptr::null(),
            &IID_ID3D12RESOURCE,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!out.is_null());
    out
}

fn resource_gpu_va(ptr: *mut c_void) -> u64 {
    // SAFETY: `ptr` is a live ID3D12Resource COM pointer.
    let res = unsafe { &*(ptr as *const ID3D12Resource) };
    unsafe { ((*res.vtbl).get_gpu_virtual_address)(ptr) }
}

fn dummy_gfx_pso(host: &Arc<dyn HostGpu>) -> ComPtr<nyxia_d3d12::pipeline::ID3D12PipelineState> {
    use gantry_host_api::pipeline::{DepthState, PrimitiveTopology, RasterState};
    let mut variants = std::collections::HashMap::new();
    variants.insert(
        PrimitiveTopology::TriangleList,
        Arc::new(
            nyxia_d3d12::host_handle::OwnedGraphicsPipeline::new_detached(
                Arc::clone(host),
                GraphicsPipelineId::new(9002, 1),
            ),
        ),
    );
    let tmpl = nyxia_d3d12::pipeline::GraphicsPipelineTemplate::new(
        RootSignatureId::new(1, 1),
        Arc::new(Vec::new()),
        Arc::new(Vec::new()),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        None,
        DepthState::default(),
        RasterState::default(),
        1,
        PrimitiveTopology::TriangleList,
        None,
        None,
        nyxia_d3d12::pipeline::GraphicsVariantCache::from_variants(variants),
        None,
    );
    nyxia_d3d12::pipeline::new_graphics_pipeline(Arc::clone(host), tmpl)
}

fn dummy_cs_pso(host: &Arc<dyn HostGpu>) -> ComPtr<nyxia_d3d12::pipeline::ID3D12PipelineState> {
    nyxia_d3d12::pipeline::new_compute_pipeline(Arc::clone(host), ComputePipelineId::new(9001, 1))
}

fn bind_dummy_cs_pso(dev: &ComPtr<ID3D12Device>, list: *mut c_void) {
    let cs_pso = dummy_cs_pso(&dev.state.host);
    let vt = cmdlist_vtbl(list);
    unsafe {
        (vt.set_pipeline_state)(list, cs_pso.as_void_ptr());
    }
}

/// Record one command (a UAV barrier on nothing), so that the list takes its host list.
fn open_host_list(list: *mut c_void) {
    let barrier = nyxia_d3d12::types::D3D12_RESOURCE_BARRIER::uav(std::ptr::null_mut());
    // SAFETY: A live command list and one valid barrier.
    unsafe {
        let vtbl = (*list.cast::<ID3D12GraphicsCommandList>()).vtbl;
        ((*vtbl).resource_barrier)(list, 1, &barrier);
    }
}

fn create_command_list(dev: &ComPtr<ID3D12Device>) -> (*mut c_void, *mut c_void) {
    let mut allocator: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_command_allocator)(
            dev.as_void_ptr(),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            &IID_ID3D12COMMAND_ALLOCATOR,
            &mut allocator,
        )
    };
    assert_eq!(hr, S_OK);
    let gfx_pso = dummy_gfx_pso(&dev.state.host);
    let mut list: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_command_list)(
            dev.as_void_ptr(),
            0,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            allocator,
            gfx_pso.as_void_ptr(),
            &IID_ID3D12GRAPHICS_COMMAND_LIST,
            &mut list,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!list.is_null());
    (allocator, list)
}

fn set_attachmentless_viewport(list: *mut c_void) {
    let vp = nyxia_d3d12::types::D3D12_VIEWPORT {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 16.0,
        height: 16.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    unsafe { (cmdlist_vtbl(list).rs_set_viewports)(list, 1, &vp) };
}

fn cmdlist_vtbl(list: *mut c_void) -> &'static nyxia_d3d12::cmdlist::ID3D12GraphicsCommandListVtbl {
    // SAFETY: `list` is a live ID3D12GraphicsCommandList COM pointer.
    let obj = unsafe { &*(list as *const ID3D12GraphicsCommandList) };
    unsafe { &*obj.vtbl }
}

fn create_test_root_signature(dev: &ComPtr<ID3D12Device>, count: u32) -> *mut c_void {
    let nyrs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, count)],
        }],
        static_samplers: Vec::new(),
    }
    .encode();
    let mut rs: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_root_signature)(
            dev.as_void_ptr(),
            0,
            nyrs.as_ptr() as *const c_void,
            nyrs.len(),
            &IID_ID3D12ROOT_SIGNATURE,
            &mut rs,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!rs.is_null());
    rs
}

fn create_test_constants_root_signature(
    dev: &ComPtr<ID3D12Device>,
    dword_count: u32,
) -> *mut c_void {
    let nyrs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count,
        }],
        static_samplers: Vec::new(),
    }
    .encode();
    let mut rs: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_root_signature)(
            dev.as_void_ptr(),
            0,
            nyrs.as_ptr() as *const c_void,
            nyrs.len(),
            &IID_ID3D12ROOT_SIGNATURE,
            &mut rs,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!rs.is_null());
    rs
}

fn create_root_signature_from_params(
    dev: &ComPtr<ID3D12Device>,
    parameters: Vec<RootParamMeta>,
) -> *mut c_void {
    let nyrs = NyrsRootSignature {
        parameters,
        static_samplers: Vec::new(),
    }
    .encode();
    let mut rs: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_root_signature)(
            dev.as_void_ptr(),
            0,
            nyrs.as_ptr() as *const c_void,
            nyrs.len(),
            &IID_ID3D12ROOT_SIGNATURE,
            &mut rs,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!rs.is_null());
    rs
}

fn create_test_mixed_root_signature(dev: &ComPtr<ID3D12Device>) -> *mut c_void {
    create_root_signature_from_params(
        dev,
        vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 2)],
            },
            RootParamMeta::Cbv {
                shader_register: 1,
                register_space: 0,
            },
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 1,
                dword_count: 2,
            },
        ],
    )
}

fn create_test_table_parameter_root_signature(dev: &ComPtr<ID3D12Device>) -> *mut c_void {
    create_root_signature_from_params(
        dev,
        vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 2)],
            },
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
            RootParamMeta::Cbv {
                shader_register: 1,
                register_space: 0,
            },
        ],
    )
}

fn create_test_sampler_root_signature(dev: &ComPtr<ID3D12Device>) -> *mut c_void {
    create_root_signature_from_params(
        dev,
        vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange::new(DescriptorKind::Sampler, 2)],
        }],
    )
}

fn create_test_mixed_range_root_signature(dev: &ComPtr<ID3D12Device>) -> *mut c_void {
    create_root_signature_from_params(
        dev,
        vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![
                TableRange::new(DescriptorKind::Sampler, 1),
                TableRange::new(DescriptorKind::ShaderResourceView, 1),
            ],
        }],
    )
}

fn host_heap_id(heap: *mut c_void) -> DescriptorHeapId {
    unsafe { &*(heap as *const ID3D12DescriptorHeap) }
        .state
        .entry
        .host_heap_id()
        .expect("shader-visible heap has a host heap")
}

fn rtv_view_at(dev: &ComPtr<ID3D12Device>, handle: D3D12_CPU_DESCRIPTOR_HANDLE) -> TextureViewId {
    let resolved = dev
        .state
        .descriptors
        .resolve_cpu_handle(handle)
        .expect("live RTV handle");
    let slots = resolved.entry.slots.read().unwrap();
    match slots.get(resolved.slot as usize) {
        Some(CpuDescriptorSlot::Rtv { view, .. }) => *view,
        other => panic!("expected live RTV slot, got {other:?}"),
    }
}

fn dsv_view_at(dev: &ComPtr<ID3D12Device>, handle: D3D12_CPU_DESCRIPTOR_HANDLE) -> TextureViewId {
    let resolved = dev
        .state
        .descriptors
        .resolve_cpu_handle(handle)
        .expect("live DSV handle");
    let slots = resolved.entry.slots.read().unwrap();
    match slots.get(resolved.slot as usize) {
        Some(CpuDescriptorSlot::Dsv { view, .. }) => *view,
        other => panic!("expected live DSV slot, got {other:?}"),
    }
}

fn create_rtv_fixture(
    dev: &ComPtr<ID3D12Device>,
) -> (*mut c_void, *mut c_void, D3D12_CPU_DESCRIPTOR_HANDLE) {
    let rtv_heap = create_heap_ok(
        dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let rt_tex = create_texture_resource(
        dev,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let rtv_cpu = heap_cpu_handle(rtv_heap);
    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    // SAFETY: `rt_tex` is a live render-target texture and `rtv_cpu` is the heap's first slot.
    unsafe {
        ((*dev.vtbl).create_render_target_view)(dev.as_void_ptr(), rt_tex, &rtv_desc, rtv_cpu);
    }
    (rtv_heap, rt_tex, rtv_cpu)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn creation_matrix_capability_probe_and_validation() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);

    let cbv = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        1,
    );
    let sampler = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        3,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let rtv = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let dsv = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    assert_eq!(
        heap_desc(cbv),
        D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 4,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 1,
        }
    );
    assert_eq!(heap_desc(sampler).ty, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    assert_eq!(heap_desc(rtv).ty, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    assert_eq!(heap_desc(dsv).ty, D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    assert_ne!(heap_gpu_handle(cbv).ptr, 0);
    assert_ne!(heap_gpu_handle(sampler).ptr, 0);
    assert_eq!(heap_gpu_handle(rtv).ptr, 0);
    assert_eq!(heap_gpu_handle(dsv).ptr, 0);

    let created = host.created_heaps();
    assert_eq!(created.len(), 2);
    assert_eq!(created[0].kind, DescriptorKind::ShaderResourceView);
    assert_eq!(created[0].count, 4);
    assert!(created[0].shader_visible);
    assert_eq!(created[1].kind, DescriptorKind::Sampler);
    assert_eq!(created[1].count, 3);
    assert!(created[1].shader_visible);

    // Capability probe (ppvHeap == NULL) and invalid descriptors.
    let invalid_descs = [
        (
            D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_NUM_TYPES,
                num_descriptors: 1,
                flags: 0,
                node_mask: 0,
            },
            E_INVALIDARG,
        ),
        (
            D3D12_DESCRIPTOR_HEAP_DESC {
                ty: u32::MAX,
                num_descriptors: 1,
                flags: 0,
                node_mask: 0,
            },
            E_INVALIDARG,
        ),
        (
            D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 0,
                flags: 0,
                node_mask: 0,
            },
            E_INVALIDARG,
        ),
        (
            D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: MAX_DESCRIPTOR_HEAP_DESCRIPTORS + 1,
                flags: 0,
                node_mask: 0,
            },
            E_OUTOFMEMORY,
        ),
        (
            D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: u32::MAX,
                flags: 0,
                node_mask: 0,
            },
            E_OUTOFMEMORY,
        ),
        (
            D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 4,
                flags: 0x2,
                node_mask: 0,
            },
            E_INVALIDARG,
        ),
        (
            D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 4,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0x5,
            },
            E_INVALIDARG,
        ),
        (
            D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 4,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0x2,
            },
            E_INVALIDARG,
        ),
        (
            D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                num_descriptors: 4,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            E_INVALIDARG,
        ),
        (
            D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                num_descriptors: 4,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            },
            E_INVALIDARG,
        ),
    ];
    let valid_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 4,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    let mut out: *mut c_void = 0x1234usize as *mut c_void;
    let hr = unsafe {
        ((*dev.vtbl).create_descriptor_heap)(
            dev.as_void_ptr(),
            &valid_desc,
            std::ptr::null(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(hr, S_FALSE);
    assert_eq!(out as usize, 0x1234usize);
    assert_eq!(host.created_heaps().len(), 2);
    for (desc, expected_hr) in &invalid_descs {
        let hr = unsafe {
            ((*dev.vtbl).create_descriptor_heap)(
                dev.as_void_ptr(),
                desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(hr, *expected_hr);
        out = 0x5678usize as *mut c_void;
        let hr = unsafe {
            ((*dev.vtbl).create_descriptor_heap)(
                dev.as_void_ptr(),
                desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                &mut out,
            )
        };
        assert_eq!(hr, *expected_hr);
        assert!(out.is_null());
    }
    // Null descriptor.
    let hr = unsafe {
        ((*dev.vtbl).create_descriptor_heap)(
            dev.as_void_ptr(),
            std::ptr::null(),
            &IID_ID3D12DESCRIPTOR_HEAP,
            &mut out,
        )
    };
    assert_eq!(hr, E_INVALIDARG);
    assert!(out.is_null());
    assert_eq!(host.created_heaps().len(), 2);
    assert!(host.destroyed_heaps().is_empty());

    // Host creation failures map OutOfMemory to E_OUTOFMEMORY and other errors to E_FAIL,
    // leaking no host heap.
    host.set_fail_create_heap(Some(GpuError::OutOfMemory));
    let (hr, out) = create_heap_raw(&dev, &valid_desc, &IID_ID3D12DESCRIPTOR_HEAP);
    assert_eq!(hr, E_OUTOFMEMORY);
    assert!(out.is_null());
    host.set_fail_create_heap(Some(GpuError::Unsupported("synthetic host failure")));
    let (hr, out) = create_heap_raw(&dev, &valid_desc, &IID_ID3D12DESCRIPTOR_HEAP);
    assert_eq!(hr, E_FAIL);
    assert!(out.is_null());
    host.set_fail_create_heap(None);
    assert_eq!(host.created_heaps().len(), 4);
    assert!(host.destroyed_heaps().is_empty());

    // QI failure leaves output null and destroys the host heap once.
    let bogus = GUID::new(0x0123_4567, 0x89ab, 0xcdef, [1, 2, 3, 4, 5, 6, 7, 8]);
    let (hr, out) = create_heap_raw(&dev, &valid_desc, &bogus);
    assert_eq!(hr, E_NOINTERFACE);
    assert!(out.is_null());
    assert_eq!(host.created_heaps().len(), 5);
    assert!(host.destroyed_heaps().is_empty());

    // Null riid returns the direct COM pointer.
    let (hr, out) = create_heap_raw_null_riid(&dev, &valid_desc);
    assert_eq!(hr, S_OK);
    assert!(!out.is_null());
    assert_eq!(unsafe { com_release(out) }, 0);
    assert_eq!(host.created_heaps().len(), 6);
    assert!(host.destroyed_heaps().is_empty());

    // Misaligned output storage is refused without writing.
    let mut storage = [0u8; 16];
    let base = storage.as_mut_ptr() as usize;
    let misaligned_offset = if base % align_of::<*mut c_void>() == 0 {
        1
    } else {
        0
    };
    let misaligned = (base + misaligned_offset) as *mut *mut c_void;
    let hr = unsafe {
        ((*dev.vtbl).create_descriptor_heap)(
            dev.as_void_ptr(),
            &valid_desc,
            &IID_ID3D12DESCRIPTOR_HEAP,
            misaligned,
        )
    };
    assert_eq!(hr, E_INVALIDARG);
    assert!(storage.iter().all(|&b| b == 0));

    // Forged/null device pointers are refused without host calls.
    let before = host.created_heaps().len();
    let mut out = 0x9999usize as *mut c_void;
    let hr = unsafe {
        ((*dev.vtbl).create_descriptor_heap)(
            std::ptr::null_mut(),
            &valid_desc,
            &IID_ID3D12DESCRIPTOR_HEAP,
            &mut out,
        )
    };
    assert_eq!(hr, E_INVALIDARG);
    assert!(out.is_null());
    let hr = unsafe {
        ((*dev.vtbl).create_descriptor_heap)(
            0x1000usize as *mut c_void,
            &valid_desc,
            &IID_ID3D12DESCRIPTOR_HEAP,
            &mut out,
        )
    };
    assert_eq!(hr, E_INVALIDARG);
    assert!(out.is_null());
    assert_eq!(host.created_heaps().len(), before);

    assert_eq!(unsafe { com_release(cbv) }, 0);
    assert_eq!(unsafe { com_release(sampler) }, 0);
    assert_eq!(unsafe { com_release(rtv) }, 0);
    assert_eq!(unsafe { com_release(dsv) }, 0);
    assert!(host.destroyed_heaps().is_empty());
    drop(dev);
    assert_eq!(host.destroyed_heaps().len(), 4);
}

fn create_heap_raw_null_riid(
    dev: &ComPtr<ID3D12Device>,
    desc: &D3D12_DESCRIPTOR_HEAP_DESC,
) -> (HRESULT, *mut c_void) {
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_descriptor_heap)(dev.as_void_ptr(), desc, std::ptr::null(), &mut out)
    };
    (hr, out)
}

#[test]
fn qi_refcount_and_refcounted_lifecycle() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    assert_eq!(heap_ref_count(heap), 1);
    for iid in [
        IID_IUNKNOWN,
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12DESCRIPTOR_HEAP,
    ] {
        let mut out: *mut c_void = std::ptr::null_mut();
        assert_eq!(com_qi(heap, &iid, &mut out), S_OK);
        assert_eq!(out, heap);
        assert_eq!(heap_ref_count(heap), 2);
        assert_eq!(unsafe { com_release(out) }, 1);
    }
    let bogus = GUID::new(0x0123_4567, 0x89ab, 0xcdef, [1, 2, 3, 4, 5, 6, 7, 8]);
    let mut out: *mut c_void = 0x1234usize as *mut c_void;
    assert_eq!(com_qi(heap, &bogus, &mut out), E_NOINTERFACE);
    assert!(out.is_null());
    assert_eq!(heap_ref_count(heap), 1);
    let assigned = unsafe { &*(heap as *const ID3D12DescriptorHeap) };
    let registry = Arc::clone(&assigned.state.registry);
    let cpu = heap_cpu_handle(heap);
    assert!(registry.resolve_cpu_handle(cpu).is_some());
    assert_eq!(unsafe { com_release(heap) }, 0);
    assert!(host.destroyed_heaps().is_empty());
    assert!(registry.resolve_cpu_handle(cpu).is_none());
    drop(dev);
    assert_eq!(host.destroyed_heaps().len(), 1);
}

#[test]
fn cpu_handle_addressability_mapping_and_lifetime() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let heap_a = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let heap_b = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let cpu_a = heap_cpu_handle(heap_a);
    let cpu_b = heap_cpu_handle(heap_b);
    assert_ne!(cpu_a.ptr, 0);
    assert_ne!(cpu_b.ptr, 0);
    assert_eq!(cpu_a.ptr % DESCRIPTOR_HANDLE_INCREMENT, 0);
    assert_eq!(cpu_b.ptr % DESCRIPTOR_HANDLE_INCREMENT, 0);
    assert_eq!(cpu_a.ptr % align_of::<usize>(), 0);
    assert_ne!(cpu_a.ptr, cpu_b.ptr);
    let separation = cpu_a.ptr.abs_diff(cpu_b.ptr);
    assert!(separation >= 4 * DESCRIPTOR_HANDLE_INCREMENT);

    // Synthetic host reads/writes at the handle address while the heap is alive.
    unsafe {
        let p = cpu_a.ptr as *mut u8;
        for i in 0..(4 * DESCRIPTOR_HANDLE_INCREMENT) {
            let byte = p.add(i);
            assert_eq!(*byte, 0);
            *byte = (i as u8).wrapping_mul(3).wrapping_add(1);
            assert_eq!(*byte, (i as u8).wrapping_mul(3).wrapping_add(1));
        }
    }

    let dev_ref = &*dev;
    let resolved = dev_ref.state.descriptors.resolve_cpu_handle(cpu_a).unwrap();
    let heap_id_a = resolved.heap_id;
    assert_eq!(resolved.slot, 0);
    assert_eq!(
        dev_ref
            .state
            .descriptors
            .resolve_cpu_handle(cpu_b)
            .unwrap()
            .heap_id,
        resolved.heap_id + 1
    );
    for slot in 0..4 {
        let r = dev_ref
            .state
            .descriptors
            .resolve_cpu_handle(cpu_at(cpu_a, slot))
            .unwrap();
        assert_eq!(r.heap_id, heap_id_a);
        assert_eq!(r.slot, slot as u32);
    }
    assert!(
        dev_ref
            .state
            .descriptors
            .resolve_cpu_handle(cpu_at(cpu_a, 4))
            .is_none()
    );
    assert!(
        dev_ref
            .state
            .descriptors
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_a.ptr + 1 })
            .is_none()
    );
    assert!(
        dev_ref
            .state
            .descriptors
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 })
            .is_none()
    );
    assert!(
        dev_ref
            .state
            .descriptors
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: ((heap_id_a as usize) << 32) | 32
            })
            .is_none()
    );

    let cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: 0x1000_0000,
        size_in_bytes: 256,
    };
    create_cbv(&dev, &cbv, cpu_at(cpu_a, 3));
    let writes = host.write_calls();
    assert_eq!(writes.len(), 1);
    assert_eq!(writes[0].1, 3);
    let entry = dev_ref.state.descriptors.get(heap_id_a).unwrap();
    assert!(matches!(
        entry.slots.read().unwrap()[3],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(_))
    ));
    let host_heap_a = entry.host_heap_id().expect("shader heap has host heap");
    assert!(host.host_descriptor(host_heap_a, 3).is_some());
    assert_eq!(host.host_heap_flushes(host_heap_a), 1);

    // Destroy heap A; stale handles become unresolvable and do nothing.
    let dev_ptr = dev.as_void_ptr();
    assert_eq!(unsafe { com_release(heap_a) }, 0);
    assert!(
        dev_ref
            .state
            .descriptors
            .resolve_cpu_handle(cpu_a)
            .is_none()
    );
    assert!(
        dev_ref
            .state
            .descriptors
            .resolve_cpu_handle(cpu_at(cpu_a, 3))
            .is_none()
    );
    create_cbv(&dev, &cbv, cpu_a);
    create_cbv(&dev, &cbv, cpu_at(cpu_a, 3));
    assert_eq!(host.write_calls().len(), 1);
    unsafe {
        ((*dev.vtbl).copy_descriptors_simple)(
            dev_ptr,
            1,
            cpu_at(cpu_a, 0),
            cpu_b,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }
    assert!(host.copy_calls().is_empty());
    assert_eq!(unsafe { com_release(heap_b) }, 0);
    assert!(host.destroyed_heaps().is_empty());
    drop((resolved, entry));
    drop(dev);
    assert_eq!(host.destroyed_heaps().len(), 2);
}

#[test]
fn large_heap_arithmetic_and_count_bounds() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let count = 70_000u32;
    let heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        count,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let cpu = heap_cpu_handle(heap);
    let gpu = heap_gpu_handle(heap);
    assert_ne!(cpu.ptr, 0);
    assert_eq!(cpu.ptr % DESCRIPTOR_HANDLE_INCREMENT, 0);
    assert_ne!(gpu.ptr, 0);
    let dev_ref = &*dev;
    let base = dev_ref.state.descriptors.resolve_cpu_handle(cpu).unwrap();
    let last_slot = (count - 1) as usize;
    let last_cpu = cpu_at(cpu, last_slot);
    let resolved_last = dev_ref
        .state
        .descriptors
        .resolve_cpu_handle(last_cpu)
        .unwrap();
    assert_eq!(resolved_last.heap_id, base.heap_id);
    assert_eq!(resolved_last.slot, count - 1);

    let cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: 0x2000_0000,
        size_in_bytes: 64,
    };
    create_cbv(&dev, &cbv, last_cpu);
    let writes = host.write_calls();
    assert_eq!(writes.len(), 1);
    assert_eq!(writes[0].1, count - 1);
    let entry = dev_ref.state.descriptors.get(base.heap_id).unwrap();
    assert!(matches!(
        entry.slots.read().unwrap()[last_slot],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(_))
    ));

    let last_gpu = gpu_at(gpu, last_slot);
    assert_eq!(decode_gpu_handle(last_gpu), Some((base.heap_id, count - 1)));
    assert_eq!(decode_gpu_handle(gpu_at(gpu, 1)), Some((base.heap_id, 1)));
    assert_eq!(
        decode_gpu_handle(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0 }),
        None
    );
    assert_eq!(
        decode_gpu_handle(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0x20 }),
        None
    );
    assert_eq!(
        decode_gpu_handle(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu.ptr + 1 }),
        None
    );

    // Counts above the safety cap reject with E_OUTOFMEMORY before host creation or storage
    // allocation, without attempting multi-GiB eager allocations (at the cap, CPU slot storage
    // alone is 64 MiB and the CPU mirror adds count * size_of::<CpuDescriptorSlot>() on top).
    let before = host.created_heaps().len();
    for count in [MAX_DESCRIPTOR_HEAP_DESCRIPTORS + 1, u32::MAX] {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: count,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        };
        let hr = unsafe {
            ((*dev.vtbl).create_descriptor_heap)(
                dev.as_void_ptr(),
                &desc,
                &IID_ID3D12DESCRIPTOR_HEAP,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(hr, E_OUTOFMEMORY);
    }
    assert_eq!(host.created_heaps().len(), before);
    assert_eq!(unsafe { com_release(heap) }, 0);

    // A host size refusal maps to E_OUTOFMEMORY before CPU storage allocation (host-first order).
    let small_host = Arc::new(RecordingHost::with_max_descriptor_heap_size(4));
    let small_dev = make_device(&small_host);
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 1_000_000,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    let (hr, out) = create_heap_raw(&small_dev, &desc, &IID_ID3D12DESCRIPTOR_HEAP);
    assert_eq!(hr, E_OUTOFMEMORY);
    assert!(out.is_null());
    assert_eq!(small_host.created_heaps().len(), 1);
    assert!(small_host.destroyed_heaps().is_empty());
}

#[test]
fn observed_large_heap_count_and_exact_cap_probe() {
    let host = Arc::new(RecordingHost::without_descriptor_slot_storage());
    let dev = make_device(&host);

    // Exact-cap public capability probe (ppvHeap == NULL) validates without host creation or
    // local storage allocation.
    let cap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: MAX_DESCRIPTOR_HEAP_DESCRIPTORS,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    let hr = unsafe {
        ((*dev.vtbl).create_descriptor_heap)(
            dev.as_void_ptr(),
            &cap_desc,
            &IID_ID3D12DESCRIPTOR_HEAP,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(hr, S_FALSE);
    assert!(host.created_heaps().is_empty());
    assert!(host.destroyed_heaps().is_empty());

    // Synthetic observed large count: succeeds with CPU/GPU handle arithmetic and single host
    // cleanup, without a host-side per-slot vector.
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: OBSERVED_LARGE_HEAP_DESCRIPTORS,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 1,
    };
    let (hr, heap) = create_heap_raw(&dev, &desc, &IID_ID3D12DESCRIPTOR_HEAP);
    assert_eq!(hr, S_OK);
    assert!(!heap.is_null());
    assert_eq!(heap_desc(heap), desc);

    let created = host.created_heaps();
    assert_eq!(created.len(), 1);
    assert_eq!(created[0].kind, DescriptorKind::ShaderResourceView);
    assert_eq!(created[0].count, OBSERVED_LARGE_HEAP_DESCRIPTORS);
    assert!(created[0].shader_visible);

    let cpu = heap_cpu_handle(heap);
    let gpu = heap_gpu_handle(heap);
    assert_ne!(cpu.ptr, 0);
    assert_eq!(cpu.ptr % DESCRIPTOR_HANDLE_INCREMENT, 0);
    let dev_ref = &*dev;
    let base = dev_ref
        .state
        .descriptors
        .resolve_cpu_handle(cpu)
        .expect("base slot resolves");
    assert_eq!(base.slot, 0);
    let last_cpu = cpu_at(cpu, (OBSERVED_LARGE_HEAP_DESCRIPTORS - 1) as usize);
    let last = dev_ref
        .state
        .descriptors
        .resolve_cpu_handle(last_cpu)
        .expect("last slot resolves");
    assert_eq!(last.heap_id, base.heap_id);
    assert_eq!(last.slot, OBSERVED_LARGE_HEAP_DESCRIPTORS - 1);
    assert!(
        dev_ref
            .state
            .descriptors
            .resolve_cpu_handle(cpu_at(cpu, OBSERVED_LARGE_HEAP_DESCRIPTORS as usize))
            .is_none()
    );
    assert!(
        dev_ref
            .state
            .descriptors
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + 1 })
            .is_none()
    );

    assert_ne!(gpu.ptr, 0);
    assert_eq!(decode_gpu_handle(gpu), Some((base.heap_id, 0)));
    let last_gpu = gpu_at(gpu, (OBSERVED_LARGE_HEAP_DESCRIPTORS - 1) as usize);
    assert_eq!(
        decode_gpu_handle(last_gpu),
        Some((base.heap_id, OBSERVED_LARGE_HEAP_DESCRIPTORS - 1))
    );
    assert_eq!(
        decode_gpu_handle(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu.ptr + 1 }),
        None
    );

    assert!(host.destroyed_heaps().is_empty());
    assert_eq!(unsafe { com_release(heap) }, 0);
    assert!(dev_ref.state.descriptors.resolve_cpu_handle(cpu).is_none());
    assert!(
        dev_ref
            .state
            .descriptors
            .resolve_cpu_handle(last_cpu)
            .is_none()
    );
    assert!(host.destroyed_heaps().is_empty());
    drop((base, last));
    drop(dev);
    assert_eq!(host.destroyed_heaps().len(), 1);
}

#[test]
fn gpu_handles_and_root_descriptor_table_validation() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let srv_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let staging = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let sampler_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let rtv_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    assert_ne!(heap_gpu_handle(srv_heap).ptr, 0);
    assert_ne!(heap_gpu_handle(sampler_heap).ptr, 0);
    assert_eq!(heap_gpu_handle(staging).ptr, 0);
    assert_eq!(heap_gpu_handle(rtv_heap).ptr, 0);

    let srv_gpu = heap_gpu_handle(srv_heap);
    let srv_base = decode_gpu_handle(srv_gpu).unwrap();
    assert_eq!(srv_base.1, 0);
    let srv_slot2 = gpu_at(srv_gpu, 2);
    assert_eq!(decode_gpu_handle(srv_slot2), Some((srv_base.0, 2)));
    assert_eq!(
        decode_gpu_handle(D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: srv_gpu.ptr + 3
        }),
        None
    );

    let rs = create_test_root_signature(&dev, 2);
    let (allocator, list) = create_command_list(&dev);
    set_attachmentless_viewport(list);
    let vt = cmdlist_vtbl(list);
    unsafe {
        (vt.set_graphics_root_signature)(list, rs);
        (vt.set_graphics_root_descriptor_table)(list, 0, gpu_at(srv_gpu, 1));
    }
    assert!(host.table_calls().is_empty());
    unsafe {
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let calls = host.table_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, 0);
    assert_eq!(calls[0].1.len(), 1);
    assert_eq!(calls[0].1[0].first, 1);
    assert_eq!(calls[0].1[0].count, 2);

    // Misaligned handle, non-shader-visible heap, RTV heap without host heap (early rejection),
    // shader-visible SAMPLER heap against an SRV table (heap-type/range-kind rejection), and
    // out-of-range start/count.
    let dev_ref = &*dev;
    let staging_cpu = heap_cpu_handle(staging);
    let staging_id = dev_ref
        .state
        .descriptors
        .resolve_cpu_handle(staging_cpu)
        .unwrap()
        .heap_id;
    let rtv_cpu = heap_cpu_handle(rtv_heap);
    let rtv_id = dev_ref
        .state
        .descriptors
        .resolve_cpu_handle(rtv_cpu)
        .unwrap()
        .heap_id;
    let sampler_cpu = heap_cpu_handle(sampler_heap);
    let sampler_id = dev_ref
        .state
        .descriptors
        .resolve_cpu_handle(sampler_cpu)
        .unwrap()
        .heap_id;
    let non_shader_visible_gpu = encode_gpu_handle(staging_id, 0);
    let rtv_encoded_gpu = encode_gpu_handle(rtv_id, 0);
    let wrong_type_gpu = encode_gpu_handle(sampler_id, 0);
    let before = host.table_calls().len();
    unsafe {
        (vt.set_graphics_root_descriptor_table)(
            list,
            0,
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: srv_gpu.ptr + 1,
            },
        );
        (vt.set_graphics_root_descriptor_table)(list, 0, gpu_at(srv_gpu, 3));
        (vt.set_graphics_root_descriptor_table)(
            list,
            0,
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: ((srv_base.0 + 99) as u64) << 32,
            },
        );
        (vt.set_graphics_root_descriptor_table)(list, 0, non_shader_visible_gpu);
        (vt.set_graphics_root_descriptor_table)(list, 0, rtv_encoded_gpu);
        (vt.set_graphics_root_descriptor_table)(list, 0, wrong_type_gpu);
        (vt.set_graphics_root_descriptor_table)(list, 1, gpu_at(srv_gpu, 0));
    }
    assert_eq!(host.table_calls().len(), before);

    assert_eq!(unsafe { com_release(staging) }, 0);
    assert_eq!(unsafe { com_release(rtv_heap) }, 0);
    assert_eq!(unsafe { com_release(srv_heap) }, 0);
    assert_eq!(unsafe { com_release(sampler_heap) }, 0);
    assert_eq!(unsafe { com_release(rs) }, 0);
    assert_eq!(unsafe { com_release(list) }, 0);
    assert_eq!(unsafe { com_release(allocator) }, 0);
}

#[test]
fn root_table_heap_type_parameter_and_replay_validation() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let srv_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let sampler_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let staging = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let rtv_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let srv_cpu = heap_cpu_handle(srv_heap);
    let sampler_cpu = heap_cpu_handle(sampler_heap);
    let staging_cpu = heap_cpu_handle(staging);
    let rtv_cpu = heap_cpu_handle(rtv_heap);
    let dev_ref = &*dev;
    let srv_id = dev_ref
        .state
        .descriptors
        .resolve_cpu_handle(srv_cpu)
        .unwrap()
        .heap_id;
    let sampler_id = dev_ref
        .state
        .descriptors
        .resolve_cpu_handle(sampler_cpu)
        .unwrap()
        .heap_id;
    let staging_id = dev_ref
        .state
        .descriptors
        .resolve_cpu_handle(staging_cpu)
        .unwrap()
        .heap_id;
    let rtv_id = dev_ref
        .state
        .descriptors
        .resolve_cpu_handle(rtv_cpu)
        .unwrap()
        .heap_id;
    let srv_gpu = heap_gpu_handle(srv_heap);
    assert_ne!(srv_gpu.ptr, 0);
    let srv_host = host_heap_id(srv_heap);

    let rs = create_test_table_parameter_root_signature(&dev);
    let (allocator, list) = create_command_list(&dev);
    set_attachmentless_viewport(list);
    let vt = cmdlist_vtbl(list);
    unsafe {
        (vt.set_graphics_root_signature)(list, rs);
        (vt.set_graphics_root_descriptor_table)(list, 0, gpu_at(srv_gpu, 1));
    }
    assert!(host.table_calls().is_empty());
    unsafe {
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let expected = vec![(0u32, vec![DescriptorRange::new(srv_host, 1, 2)])];
    let calls = host.table_calls();
    assert_eq!(calls, expected);

    // Misaligned/out-of-range/unknown/non-visible/wrong-type heaps and wrong/missing parameters
    // are whole-call no-ops preserving the valid table and host call log.
    unsafe {
        (vt.set_graphics_root_descriptor_table)(
            list,
            0,
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: srv_gpu.ptr + 1,
            },
        );
        (vt.set_graphics_root_descriptor_table)(list, 0, gpu_at(srv_gpu, 3));
        (vt.set_graphics_root_descriptor_table)(
            list,
            0,
            encode_gpu_handle(srv_id.wrapping_add(1000), 0),
        );
        (vt.set_graphics_root_descriptor_table)(list, 0, encode_gpu_handle(staging_id, 0));
        (vt.set_graphics_root_descriptor_table)(list, 0, encode_gpu_handle(rtv_id, 0));
        (vt.set_graphics_root_descriptor_table)(list, 0, encode_gpu_handle(sampler_id, 0));
        (vt.set_graphics_root_descriptor_table)(list, 1, gpu_at(srv_gpu, 0));
        (vt.set_graphics_root_descriptor_table)(list, 2, gpu_at(srv_gpu, 0));
        (vt.set_graphics_root_descriptor_table)(list, 99, gpu_at(srv_gpu, 0));
    }
    assert_eq!(host.table_calls(), calls);

    // Graphics -> Compute -> Graphics replay keeps only the prior valid table for param 0.
    bind_dummy_cs_pso(&dev, list);
    unsafe {
        (vt.dispatch)(list, 1, 1, 1);
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let replayed = host.table_calls();
    assert_eq!(replayed.len(), 2);
    assert_eq!(replayed[0], expected[0]);
    assert_eq!(replayed[1], expected[0]);

    for ptr in [
        staging,
        rtv_heap,
        srv_heap,
        sampler_heap,
        rs,
        list,
        allocator,
    ] {
        assert_eq!(unsafe { com_release(ptr) }, 0);
    }
}

#[test]
fn sampler_table_and_mixed_range_validation() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let srv_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let sampler_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let srv_gpu = heap_gpu_handle(srv_heap);
    let sampler_gpu = heap_gpu_handle(sampler_heap);
    assert_ne!(srv_gpu.ptr, 0);
    assert_ne!(sampler_gpu.ptr, 0);
    let sampler_host = host_heap_id(sampler_heap);

    let sampler_rs = create_test_sampler_root_signature(&dev);
    let (allocator, list) = create_command_list(&dev);
    set_attachmentless_viewport(list);
    let vt = cmdlist_vtbl(list);
    unsafe {
        (vt.set_graphics_root_signature)(list, sampler_rs);
        // CBV/SRV/UAV heap against a sampler table, and an out-of-range sampler start slot.
        (vt.set_graphics_root_descriptor_table)(list, 0, gpu_at(srv_gpu, 0));
        (vt.set_graphics_root_descriptor_table)(list, 0, gpu_at(sampler_gpu, 3));
    }
    assert!(host.table_calls().is_empty());
    unsafe {
        (vt.set_graphics_root_descriptor_table)(list, 0, gpu_at(sampler_gpu, 1));
    }
    assert!(host.table_calls().is_empty());
    unsafe {
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let expected = vec![(0u32, vec![DescriptorRange::new(sampler_host, 1, 2)])];
    let calls = host.table_calls();
    assert_eq!(calls, expected);

    // Invalid calls after a valid sampler binding preserve it, including across replay.
    unsafe {
        (vt.set_graphics_root_descriptor_table)(list, 0, gpu_at(srv_gpu, 0));
        (vt.set_graphics_root_descriptor_table)(list, 1, gpu_at(sampler_gpu, 0));
    }
    assert_eq!(host.table_calls(), calls);
    bind_dummy_cs_pso(&dev, list);
    unsafe {
        (vt.dispatch)(list, 1, 1, 1);
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let replayed = host.table_calls();
    assert_eq!(replayed.len(), 2);
    assert_eq!(replayed[1], expected[0]);

    // A table mixing sampler and view ranges matches no D3D12 heap type and is rejected for
    // both shader-visible CBV/SRV/UAV and SAMPLER heaps without host calls.
    let mixed_rs = create_test_mixed_range_root_signature(&dev);
    let (mixed_allocator, mixed_list) = create_command_list(&dev);
    let mixed_vt = cmdlist_vtbl(mixed_list);
    let before = host.table_calls().len();
    unsafe {
        (mixed_vt.set_graphics_root_signature)(mixed_list, mixed_rs);
        (mixed_vt.set_graphics_root_descriptor_table)(mixed_list, 0, gpu_at(srv_gpu, 0));
        (mixed_vt.set_graphics_root_descriptor_table)(mixed_list, 0, gpu_at(sampler_gpu, 0));
    }
    assert_eq!(host.table_calls().len(), before);

    for ptr in [
        srv_heap,
        sampler_heap,
        sampler_rs,
        list,
        allocator,
        mixed_rs,
        mixed_list,
        mixed_allocator,
    ] {
        assert_eq!(unsafe { com_release(ptr) }, 0);
    }
}

#[test]
fn view_handlers_validate_heap_type_bounds_and_host_failure() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let cbv_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let sampler_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let rtv_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let dsv_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let cbv_start = heap_cpu_handle(cbv_heap);
    let sampler_start = heap_cpu_handle(sampler_heap);
    let rtv_start = heap_cpu_handle(rtv_heap);
    let dsv_start = heap_cpu_handle(dsv_heap);
    assert_eq!(heap_gpu_handle(rtv_heap).ptr, 0);
    assert_eq!(heap_gpu_handle(dsv_heap).ptr, 0);

    let cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: 0x1000_0000,
        size_in_bytes: 256,
    };
    // Correct heap types at arbitrary slots.
    create_cbv(&dev, &cbv, cpu_at(cbv_start, 2));
    let sampler = D3D12_SAMPLER_DESC::default();
    create_sampler(&dev, &sampler, cpu_at(sampler_start, 1));
    let sampler2 = D3D12_SAMPLER_DESC2::default();
    create_sampler2(&dev, &sampler2, cpu_at(sampler_start, 2));
    let writes = host.write_calls();
    assert_eq!(writes.len(), 3);
    assert_eq!(writes[0].1, 2);
    assert_eq!(writes[1].1, 1);
    assert_eq!(writes[2].1, 2);
    assert_eq!(host.flush_calls().len(), 3);

    // Wrong heap types / out-of-range / misaligned / null / foreign handles never reach host.
    let before_writes = host.write_calls().len();
    create_cbv(&dev, &cbv, sampler_start);
    create_cbv(&dev, &cbv, cpu_at(cbv_start, 4));
    create_cbv(
        &dev,
        &cbv,
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cbv_start.ptr + 1,
        },
    );
    create_cbv(&dev, &cbv, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 });
    create_cbv(
        &dev,
        &cbv,
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: 0x2222_0000_0000,
        },
    );
    create_sampler(&dev, &sampler, cpv_wrong(cbv_start));
    create_sampler(&dev, &sampler, cpu_at(sampler_start, 4));
    assert_eq!(host.write_calls().len(), before_writes);

    // Host write failure leaves mirror untouched and does not flush.
    let entry = unsafe { &*(cbv_heap as *const ID3D12DescriptorHeap) }
        .state
        .registry
        .resolve_cpu_handle(cpu_at(cbv_start, 3))
        .unwrap()
        .entry;
    host.set_fail_write(Some(GpuError::InvalidArgument("injected")));
    create_cbv(&dev, &cbv, cpu_at(cbv_start, 3));
    assert!(matches!(
        entry.slots.read().unwrap()[3],
        CpuDescriptorSlot::Empty
    ));
    host.set_fail_write(None);

    // RTV/DSV views and mip recipe retention via textured views.
    let rt_tex = create_texture_resource(
        &dev,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let ds_tex = create_texture_resource(
        &dev,
        DXGI_FORMAT_D32_FLOAT,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    );
    // Wrong heap for RTV/DSV is ignored before view creation.
    let views_before = host.view_create_calls().len();
    unsafe {
        ((*dev.vtbl).create_render_target_view)(
            dev.as_void_ptr(),
            rt_tex,
            std::ptr::null(),
            cbv_start,
        );
        ((*dev.vtbl).create_depth_stencil_view)(
            dev.as_void_ptr(),
            ds_tex,
            std::ptr::null(),
            rtv_start,
        );
    }
    assert_eq!(host.view_create_calls().len(), views_before);

    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        flags: 0,
        mip_slice: 0,
        ..Default::default()
    };
    unsafe {
        ((*dev.vtbl).create_render_target_view)(dev.as_void_ptr(), rt_tex, &rtv_desc, rtv_start);
        ((*dev.vtbl).create_depth_stencil_view)(
            dev.as_void_ptr(),
            ds_tex,
            &dsv_desc,
            cpu_at(dsv_start, 1),
        );
    }
    let view_calls = host.view_create_calls();
    assert_eq!(view_calls.len(), views_before + 2);
    let rtv_entry = unsafe { &*(rtv_heap as *const ID3D12DescriptorHeap) }
        .state
        .registry
        .resolve_cpu_handle(rtv_start)
        .unwrap()
        .entry;
    let dsv_entry = unsafe { &*(dsv_heap as *const ID3D12DescriptorHeap) }
        .state
        .registry
        .resolve_cpu_handle(cpu_at(dsv_start, 1))
        .unwrap()
        .entry;
    let old_rtv_view = match rtv_entry.slots.read().unwrap()[0] {
        CpuDescriptorSlot::Rtv { view, mip, .. } => {
            assert_eq!(mip, 0);
            view
        }
        ref other => panic!("expected RTV slot, got {other:?}"),
    };
    assert!(matches!(
        dsv_entry.slots.read().unwrap()[1],
        CpuDescriptorSlot::Dsv { .. }
    ));
    // Overwrite RTV slot: old view is deferred (not destroyed while open command lists may still
    // reference it) and queued in the device reaper until device drop.
    unsafe {
        ((*dev.vtbl).create_render_target_view)(dev.as_void_ptr(), rt_tex, &rtv_desc, rtv_start);
    }
    assert_eq!(
        host.view_destroy_calls()
            .iter()
            .filter(|&&v| v == old_rtv_view)
            .count(),
        0
    );
    assert_eq!(dev.state.deferred_view_reaper.pending_count(), 1);

    // Host write failure for texture SRV destroys the unexposed newly-created view immediately.
    let buf = create_buffer_resource(&dev, 1024, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 1,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 0,
        num_elements_or_mips: 16,
        structure_byte_stride: 0,
    };
    let viewed_before = host.view_create_calls().len();
    host.set_fail_write(Some(GpuError::OutOfRange));
    unsafe {
        ((*dev.vtbl).create_shader_resource_view)(
            dev.as_void_ptr(),
            rt_tex,
            &D3D12_SHADER_RESOURCE_VIEW_DESC {
                format: DXGI_FORMAT_UNKNOWN,
                view_dimension: 4,
                shader_4_component_mapping: 0x1688,
                first_element_or_mip: 0,
                num_elements_or_mips: 1,
                structure_byte_stride: 0,
            },
            cpu_at(cbv_start, 0),
        );
    }
    host.set_fail_write(None);
    let created_views = host.view_create_calls().len();
    assert_eq!(created_views, viewed_before + 1);
    assert_eq!(host.view_destroy_calls().len(), 1);
    // Buffer SRV/UAV write paths still work.
    let before_srv = host.write_calls().len();
    unsafe {
        ((*dev.vtbl).create_shader_resource_view)(
            dev.as_void_ptr(),
            buf,
            &srv_desc,
            cpu_at(cbv_start, 0),
        );
        ((*dev.vtbl).create_unordered_access_view)(
            dev.as_void_ptr(),
            buf,
            std::ptr::null_mut(),
            &D3D12_UNORDERED_ACCESS_VIEW_DESC {
                format: DXGI_FORMAT_UNKNOWN,
                view_dimension: 1,
                first_element_or_mip: 0,
                num_elements_or_plane: 4,
                structure_byte_stride: 0,
            },
            cpu_at(cbv_start, 1),
        );
    }
    assert_eq!(host.write_calls().len(), before_srv + 2);
    assert_eq!(resource_gpu_va(buf) % 4, 0);

    assert_eq!(unsafe { com_release(buf) }, 0);
    assert_eq!(unsafe { com_release(rt_tex) }, 0);
    assert_eq!(unsafe { com_release(ds_tex) }, 0);
    assert_eq!(unsafe { com_release(cbv_heap) }, 0);
    assert_eq!(unsafe { com_release(sampler_heap) }, 0);
    assert_eq!(unsafe { com_release(rtv_heap) }, 0);
    assert_eq!(unsafe { com_release(dsv_heap) }, 0);
    drop(dev);
    assert_eq!(
        host.view_destroy_calls()
            .iter()
            .filter(|&&v| v == old_rtv_view)
            .count(),
        1
    );
    assert_eq!(
        host.view_destroy_calls().len(),
        host.view_create_calls().len()
    );
}

fn cpv_wrong(handle: D3D12_CPU_DESCRIPTOR_HANDLE) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: handle.ptr + 32,
    }
}

#[test]
fn copy_descriptors_simple_and_multi_range_host_paths() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let staging = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        5,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let visible = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        6,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let dest_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        6,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let s_cpu = heap_cpu_handle(staging);
    let v_cpu = heap_cpu_handle(visible);
    let d_cpu = heap_cpu_handle(dest_heap);
    for slot in 0..4 {
        create_cbv(
            &dev,
            &D3D12_CONSTANT_BUFFER_VIEW_DESC {
                buffer_location: 0x1000_0000 + (slot as u64) * 0x100,
                size_in_bytes: 256,
            },
            cpu_at(s_cpu, slot),
        );
    }
    host.clear_flush_calls();
    host.clear_write_calls();
    let entry_src = unsafe { &*(staging as *const ID3D12DescriptorHeap) }
        .state
        .registry
        .resolve_cpu_handle(s_cpu)
        .unwrap()
        .entry;
    let entry_dst = unsafe { &*(visible as *const ID3D12DescriptorHeap) }
        .state
        .registry
        .resolve_cpu_handle(v_cpu)
        .unwrap()
        .entry;

    // CopyDescriptorsSimple: staging slot 1..3 -> visible slot 2..4.
    unsafe {
        ((*dev.vtbl).copy_descriptors_simple)(
            dev.as_void_ptr(),
            2,
            cpu_at(v_cpu, 2),
            cpu_at(s_cpu, 1),
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }
    let copies = host.copy_calls();
    assert_eq!(copies.len(), 1);
    assert_eq!(copies[0].len(), 1);
    assert_eq!(copies[0][0].dst.first, 2);
    assert_eq!(copies[0][0].dst.count, 2);
    assert_eq!(copies[0][0].src.first, 1);
    assert_eq!(copies[0][0].src.count, 2);
    let flushes = host.flush_calls();
    assert_eq!(flushes.len(), 1);
    assert_eq!(flushes[0].first, 2);
    assert_eq!(flushes[0].count, 2);
    assert!(matches!(
        entry_dst.slots.read().unwrap()[2],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(_))
    ));
    assert!(matches!(
        entry_dst.slots.read().unwrap()[3],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(_))
    ));
    let visible_host = entry_dst
        .host_heap_id()
        .expect("visible heap has host heap");
    assert!(host.host_descriptor(visible_host, 2).is_some());
    assert!(host.host_heap_flushes(visible_host) >= 1);
    assert!(matches!(
        entry_src.slots.read().unwrap()[0],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(_))
    ));

    // Copying a genuinely empty source slot (staging slot 4 was never written) keeps the
    // destination slot Empty.
    assert!(matches!(
        entry_src.slots.read().unwrap()[4],
        CpuDescriptorSlot::Empty
    ));
    unsafe {
        ((*dev.vtbl).copy_descriptors_simple)(
            dev.as_void_ptr(),
            1,
            cpu_at(v_cpu, 5),
            cpu_at(s_cpu, 4),
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }
    assert!(matches!(
        entry_dst.slots.read().unwrap()[5],
        CpuDescriptorSlot::Empty
    ));
    let visible_host_for_empty = entry_dst
        .host_heap_id()
        .expect("visible heap has host heap");
    assert!(host.host_descriptor(visible_host_for_empty, 5).is_none());

    // Multi-range CopyDescriptors: sparse destination ranges from contiguous source ranges,
    // including a null destination size array (each range size 1) and zero-size ranges.
    let dst_starts = [cpu_at(d_cpu, 0), cpu_at(d_cpu, 3), cpu_at(d_cpu, 5)];
    let dst_sizes = [2u32, 0u32, 1u32];
    let src_starts = [cpu_at(s_cpu, 0), cpu_at(s_cpu, 2)];
    let src_sizes = [2u32, 1u32];
    host.clear_copy_calls();
    host.clear_flush_calls();
    unsafe {
        ((*dev.vtbl).copy_descriptors)(
            dev.as_void_ptr(),
            3,
            dst_starts.as_ptr() as *const c_void,
            dst_sizes.as_ptr(),
            2,
            src_starts.as_ptr() as *const c_void,
            src_sizes.as_ptr(),
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }
    let copies = host.copy_calls();
    assert_eq!(copies.len(), 1);
    assert_eq!(copies[0].len(), 2);
    assert_eq!(copies[0][0].dst.first, 0);
    assert_eq!(copies[0][0].dst.count, 2);
    assert_eq!(copies[0][1].dst.first, 5);
    assert_eq!(copies[0][1].dst.count, 1);
    assert_eq!(host.flush_calls().len(), 2);
    let entry_dst = unsafe { &*(dest_heap as *const ID3D12DescriptorHeap) }
        .state
        .registry
        .resolve_cpu_handle(d_cpu)
        .unwrap()
        .entry;
    assert!(matches!(
        entry_dst.slots.read().unwrap()[0],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(_))
    ));
    assert!(matches!(
        entry_dst.slots.read().unwrap()[1],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(_))
    ));
    assert!(matches!(
        entry_dst.slots.read().unwrap()[5],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(_))
    ));

    // Null destination sizes means each range copies 1 descriptor.
    let dst_starts = [cpu_at(d_cpu, 2), cpu_at(d_cpu, 4)];
    let src_starts = [cpu_at(s_cpu, 0), cpu_at(s_cpu, 1)];
    host.clear_copy_calls();
    host.clear_flush_calls();
    unsafe {
        ((*dev.vtbl).copy_descriptors)(
            dev.as_void_ptr(),
            2,
            dst_starts.as_ptr() as *const c_void,
            std::ptr::null(),
            2,
            src_starts.as_ptr() as *const c_void,
            std::ptr::null(),
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }
    let copies = host.copy_calls();
    assert_eq!(copies.len(), 1);
    assert_eq!(copies[0].len(), 2);
    assert_eq!(copies[0][0].dst.count, 1);
    assert_eq!(copies[0][1].dst.count, 1);
    assert_eq!(host.flush_calls().len(), 2);

    // Source shader-visible is rejected.
    host.clear_copy_calls();
    unsafe {
        ((*dev.vtbl).copy_descriptors_simple)(
            dev.as_void_ptr(),
            1,
            cpu_at(d_cpu, 0),
            cpu_at(v_cpu, 0),
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
        ((*dev.vtbl).copy_descriptors_simple)(
            dev.as_void_ptr(),
            1,
            cpu_at(d_cpu, 0),
            cpu_at(s_cpu, 0),
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        );
        ((*dev.vtbl).copy_descriptors_simple)(
            dev.as_void_ptr(),
            0,
            cpu_at(d_cpu, 0),
            cpu_at(s_cpu, 0),
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
        ((*dev.vtbl).copy_descriptors_simple)(
            dev.as_void_ptr(),
            u32::MAX,
            cpu_at(d_cpu, 0),
            cpu_at(s_cpu, 0),
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }
    assert!(host.copy_calls().is_empty());

    // Host copy failure leaves mirrors unchanged.
    let snapshot_before = entry_dst.slots.read().unwrap().clone();
    host.set_fail_copy(Some(GpuError::InvalidArgument("injected copy failure")));
    unsafe {
        ((*dev.vtbl).copy_descriptors_simple)(
            dev.as_void_ptr(),
            1,
            cpu_at(d_cpu, 0),
            cpu_at(s_cpu, 2),
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }
    host.set_fail_copy(None);
    assert_eq!(*entry_dst.slots.read().unwrap(), snapshot_before);

    // Mismatched totals/type/bounds and sentinel arguments are safe no-ops.
    host.clear_copy_calls();
    let copy_descriptors = |num_dst: u32,
                            dst_starts: *const c_void,
                            dst_sizes: *const u32,
                            num_src: u32,
                            src_starts: *const c_void,
                            src_sizes: *const u32,
                            ty: u32| unsafe {
        ((*dev.vtbl).copy_descriptors)(
            dev.as_void_ptr(),
            num_dst,
            dst_starts,
            dst_sizes,
            num_src,
            src_starts,
            src_sizes,
            ty,
        );
    };
    let one_dst = [cpu_at(d_cpu, 0)];
    let one_src = [cpu_at(s_cpu, 0)];
    let two_src = [cpu_at(s_cpu, 0), cpu_at(s_cpu, 1)];
    let size_two = [2u32];
    let out_of_range_dst = [cpu_at(d_cpu, 5)];
    let foreign_dst = [D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0xDEAD_BEEF }];
    // Mismatched totals: destination total 1, source total 2.
    copy_descriptors(
        1,
        one_dst.as_ptr() as *const c_void,
        std::ptr::null(),
        2,
        two_src.as_ptr() as *const c_void,
        std::ptr::null(),
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    );
    // Destination range extends past the heap count.
    copy_descriptors(
        1,
        out_of_range_dst.as_ptr() as *const c_void,
        size_two.as_ptr(),
        1,
        one_src.as_ptr() as *const c_void,
        size_two.as_ptr(),
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    );
    // Huge sentinel range counts and odd sentinel pointers are rejected before dereference.
    copy_descriptors(
        u32::MAX,
        0x1111usize as *const c_void,
        0x2222usize as *const u32,
        u32::MAX,
        0x3333usize as *const c_void,
        0x4444usize as *const u32,
        u32::MAX,
    );
    copy_descriptors(
        1,
        0x1usize as *const c_void,
        std::ptr::null(),
        1,
        one_src.as_ptr() as *const c_void,
        std::ptr::null(),
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    );
    // Foreign/stale handle does not resolve.
    copy_descriptors(
        1,
        foreign_dst.as_ptr() as *const c_void,
        std::ptr::null(),
        1,
        one_src.as_ptr() as *const c_void,
        std::ptr::null(),
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    );
    assert!(host.copy_calls().is_empty());

    // Overlapping copy is undefined by spec but must not panic (non-shader-visible source).
    unsafe {
        ((*dev.vtbl).copy_descriptors_simple)(
            dev.as_void_ptr(),
            3,
            cpu_at(s_cpu, 1),
            cpu_at(s_cpu, 0),
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }
    assert_eq!(host.copy_calls().len(), 1);

    assert_eq!(unsafe { com_release(staging) }, 0);
    assert_eq!(unsafe { com_release(visible) }, 0);
    assert_eq!(unsafe { com_release(dest_heap) }, 0);
}

#[test]
fn copy_rtv_dsv_creates_distinct_views_and_cleans_up_failures() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let src = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        3,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let dst = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let rt_tex = create_texture_resource(
        &dev,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let src_cpu = heap_cpu_handle(src);
    let dst_cpu = heap_cpu_handle(dst);
    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    unsafe {
        for slot in 0..2 {
            ((*dev.vtbl).create_render_target_view)(
                dev.as_void_ptr(),
                rt_tex,
                &rtv_desc,
                cpu_at(src_cpu, slot),
            );
        }
        ((*dev.vtbl).create_render_target_view)(dev.as_void_ptr(), rt_tex, &rtv_desc, dst_cpu);
    }
    let src_entry = unsafe { &*(src as *const ID3D12DescriptorHeap) }
        .state
        .registry
        .resolve_cpu_handle(src_cpu)
        .unwrap()
        .entry;
    let dst_entry = unsafe { &*(dst as *const ID3D12DescriptorHeap) }
        .state
        .registry
        .resolve_cpu_handle(dst_cpu)
        .unwrap()
        .entry;
    let src_view0 = match src_entry.slots.read().unwrap()[0] {
        CpuDescriptorSlot::Rtv { view, .. } => view,
        ref other => panic!("expected Rtv, got {other:?}"),
    };
    let src_view1 = match src_entry.slots.read().unwrap()[1] {
        CpuDescriptorSlot::Rtv { view, .. } => view,
        ref other => panic!("expected Rtv, got {other:?}"),
    };
    assert!(matches!(
        src_entry.slots.read().unwrap()[2],
        CpuDescriptorSlot::Empty
    ));
    let dst_view = match dst_entry.slots.read().unwrap()[0] {
        CpuDescriptorSlot::Rtv { view, .. } => view,
        ref other => panic!("expected Rtv, got {other:?}"),
    };

    // Fail second view creation: first temporary view must be cleaned up and no slot mutated.
    host.set_fail_view_at(Some(4)); // three initial views; copy view 0 succeeds (#3), view 1 fails (#4)
    unsafe {
        ((*dev.vtbl).copy_descriptors_simple)(
            dev.as_void_ptr(),
            2,
            dst_cpu,
            src_cpu,
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        );
    }
    host.set_fail_view_at(None);
    let dst_slots = dst_entry.slots.read().unwrap().clone();
    assert!(matches!(
        dst_slots[0],
        CpuDescriptorSlot::Rtv { view, .. } if view == dst_view
    ));
    assert!(matches!(dst_slots[1], CpuDescriptorSlot::Empty));
    assert_eq!(host.view_destroy_calls().len(), 1);

    // Successful copy creates distinct owned views and defers overwritten old views until drop.
    host.set_fail_view_at(None);
    let destroys_before = host.view_destroy_calls().len();
    unsafe {
        ((*dev.vtbl).copy_descriptors_simple)(
            dev.as_void_ptr(),
            2,
            dst_cpu,
            src_cpu,
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        );
    }
    let dst_slots = dst_entry.slots.read().unwrap().clone();
    let new_dst0 = match dst_slots[0] {
        CpuDescriptorSlot::Rtv { view, .. } => view,
        ref other => panic!("expected Rtv, got {other:?}"),
    };
    let new_dst1 = match dst_slots[1] {
        CpuDescriptorSlot::Rtv { view, .. } => view,
        ref other => panic!("expected Rtv, got {other:?}"),
    };
    assert_ne!(new_dst0, dst_view);
    assert_ne!(new_dst0, src_view0);
    assert_ne!(new_dst0, src_view1);
    assert_ne!(new_dst1, new_dst0);
    assert_ne!(new_dst1, src_view0);
    assert_ne!(new_dst1, src_view1);
    let destroys = host.view_destroy_calls();
    assert_eq!(destroys.len(), destroys_before);
    assert_eq!(destroys.iter().filter(|&&v| v == new_dst0).count(), 0);

    // Empty source clears destination and defers the overwritten old view until device drop.
    unsafe {
        ((*dev.vtbl).copy_descriptors_simple)(
            dev.as_void_ptr(),
            1,
            cpu_at(dst_cpu, 1),
            cpu_at(src_cpu, 2),
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        );
    }
    assert!(matches!(
        dst_entry.slots.read().unwrap()[1],
        CpuDescriptorSlot::Empty
    ));
    assert_eq!(
        host.view_destroy_calls()
            .iter()
            .filter(|&&v| v == new_dst1)
            .count(),
        0
    );

    // DSV copy path.
    let dsv_src = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let dsv_dst = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let ds_tex = create_texture_resource(
        &dev,
        DXGI_FORMAT_D32_FLOAT,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    );
    let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        flags: 0,
        mip_slice: 0,
        ..Default::default()
    };
    let dsv_src_cpu = heap_cpu_handle(dsv_src);
    let dsv_dst_cpu = heap_cpu_handle(dsv_dst);
    unsafe {
        ((*dev.vtbl).create_depth_stencil_view)(dev.as_void_ptr(), ds_tex, &dsv_desc, dsv_src_cpu);
        ((*dev.vtbl).copy_descriptors_simple)(
            dev.as_void_ptr(),
            1,
            dsv_dst_cpu,
            dsv_src_cpu,
            D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        );
    }
    let dsv_entry = unsafe { &*(dsv_dst as *const ID3D12DescriptorHeap) }
        .state
        .registry
        .resolve_cpu_handle(dsv_dst_cpu)
        .unwrap()
        .entry;
    assert!(matches!(
        dsv_entry.slots.read().unwrap()[0],
        CpuDescriptorSlot::Dsv { .. }
    ));

    // Releasing heaps defers their live views; dropping the device quiesces and destroys every
    // view exactly once.
    assert_eq!(unsafe { com_release(src) }, 0);
    assert_eq!(unsafe { com_release(dst) }, 0);
    assert_eq!(unsafe { com_release(dsv_src) }, 0);
    assert_eq!(unsafe { com_release(dsv_dst) }, 0);
    assert_eq!(unsafe { com_release(rt_tex) }, 0);
    assert_eq!(unsafe { com_release(ds_tex) }, 0);
    drop(dev);
    let destroys = host.view_destroy_calls();
    let attempts = host.view_create_calls().len();
    assert_eq!(destroys.len(), attempts - 1);
    assert_eq!(destroys.iter().filter(|&&v| v == dst_view).count(), 1);
    assert_eq!(destroys.iter().filter(|&&v| v == new_dst1).count(), 1);
    let mut unique = destroys.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), destroys.len());
    assert!(host.destroyed_heaps().is_empty());
}

#[test]
fn copy_rtv_dsv_preserves_nonzero_mip_recipe() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let rtv_src = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let rtv_dst = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let rt_tex = create_texture_resource_with_mips(
        &dev,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COMMON,
        4,
    );
    let rtv_src_cpu = heap_cpu_handle(rtv_src);
    let rtv_dst_cpu = heap_cpu_handle(rtv_dst);
    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        mip_slice: 2,
        plane_slice: 0,
    };
    unsafe {
        ((*dev.vtbl).create_render_target_view)(dev.as_void_ptr(), rt_tex, &rtv_desc, rtv_src_cpu);
    }
    let src_views = host.view_create_calls();
    assert_eq!(src_views.last().unwrap().base_mip, 2);
    assert_eq!(src_views.last().unwrap().mip_count, 1);
    let src_entry = unsafe { &*(rtv_src as *const ID3D12DescriptorHeap) }
        .state
        .registry
        .resolve_cpu_handle(rtv_src_cpu)
        .unwrap()
        .entry;
    let src_view = match src_entry.slots.read().unwrap()[0] {
        CpuDescriptorSlot::Rtv { view, mip, .. } => {
            assert_eq!(mip, 2);
            view
        }
        ref other => panic!("expected Rtv, got {other:?}"),
    };
    unsafe {
        ((*dev.vtbl).copy_descriptors_simple)(
            dev.as_void_ptr(),
            1,
            rtv_dst_cpu,
            rtv_src_cpu,
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        );
    }
    let dst_entry = unsafe { &*(rtv_dst as *const ID3D12DescriptorHeap) }
        .state
        .registry
        .resolve_cpu_handle(rtv_dst_cpu)
        .unwrap()
        .entry;
    let copied_view = match dst_entry.slots.read().unwrap()[0] {
        CpuDescriptorSlot::Rtv { view, mip, .. } => {
            assert_eq!(mip, 2);
            view
        }
        ref other => panic!("expected Rtv, got {other:?}"),
    };
    assert_ne!(copied_view, src_view);
    let recreated = host.view_create_calls();
    assert_eq!(recreated.last().unwrap().base_mip, 2);
    assert_eq!(recreated.last().unwrap().mip_count, 1);

    let dsv_src = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let dsv_dst = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let ds_tex = create_texture_resource_with_mips(
        &dev,
        DXGI_FORMAT_D32_FLOAT,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
        4,
    );
    let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        flags: 0,
        mip_slice: 1,
        ..Default::default()
    };
    let dsv_src_cpu = heap_cpu_handle(dsv_src);
    let dsv_dst_cpu = heap_cpu_handle(dsv_dst);
    unsafe {
        ((*dev.vtbl).create_depth_stencil_view)(dev.as_void_ptr(), ds_tex, &dsv_desc, dsv_src_cpu);
        ((*dev.vtbl).copy_descriptors_simple)(
            dev.as_void_ptr(),
            1,
            dsv_dst_cpu,
            dsv_src_cpu,
            D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        );
    }
    let dsv_entry = unsafe { &*(dsv_dst as *const ID3D12DescriptorHeap) }
        .state
        .registry
        .resolve_cpu_handle(dsv_dst_cpu)
        .unwrap()
        .entry;
    assert!(matches!(
        dsv_entry.slots.read().unwrap()[0],
        CpuDescriptorSlot::Dsv { mip: 1, .. }
    ));
    let dsv_views = host.view_create_calls();
    assert_eq!(dsv_views.last().unwrap().base_mip, 1);
    assert_eq!(dsv_views.last().unwrap().mip_count, 1);

    assert_eq!(unsafe { com_release(rtv_src) }, 0);
    assert_eq!(unsafe { com_release(rtv_dst) }, 0);
    assert_eq!(unsafe { com_release(dsv_src) }, 0);
    assert_eq!(unsafe { com_release(dsv_dst) }, 0);
    assert_eq!(unsafe { com_release(rt_tex) }, 0);
    assert_eq!(unsafe { com_release(ds_tex) }, 0);
}

#[test]
fn command_list_cpu_consumers_and_descriptor_heap_binding() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let rtv_a = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        3,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let rtv_b = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let dsv_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let srv_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let sampler_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let non_visible = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let rt_tex = create_texture_resource(
        &dev,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let ds_tex = create_texture_resource(
        &dev,
        DXGI_FORMAT_D32_FLOAT,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    );
    let rtv_a_cpu = heap_cpu_handle(rtv_a);
    let rtv_b_cpu = heap_cpu_handle(rtv_b);
    let dsv_cpu = heap_cpu_handle(dsv_heap);
    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        flags: 0,
        mip_slice: 0,
        ..Default::default()
    };
    unsafe {
        ((*dev.vtbl).create_render_target_view)(dev.as_void_ptr(), rt_tex, &rtv_desc, rtv_a_cpu);
        ((*dev.vtbl).create_render_target_view)(
            dev.as_void_ptr(),
            rt_tex,
            &rtv_desc,
            cpu_at(rtv_a_cpu, 1),
        );
        ((*dev.vtbl).create_render_target_view)(dev.as_void_ptr(), rt_tex, &rtv_desc, rtv_b_cpu);
        ((*dev.vtbl).create_depth_stencil_view)(dev.as_void_ptr(), ds_tex, &dsv_desc, dsv_cpu);
    }
    let rtv_a_view0 = match unsafe { &*(rtv_a as *const ID3D12DescriptorHeap) }
        .state
        .registry
        .resolve_cpu_handle(rtv_a_cpu)
        .unwrap()
        .entry
        .slots
        .read()
        .unwrap()[0]
    {
        CpuDescriptorSlot::Rtv { view, .. } => view,
        ref other => panic!("expected Rtv, got {other:?}"),
    };
    let rtv_a_view1 = match unsafe { &*(rtv_a as *const ID3D12DescriptorHeap) }
        .state
        .registry
        .resolve_cpu_handle(cpu_at(rtv_a_cpu, 1))
        .unwrap()
        .entry
        .slots
        .read()
        .unwrap()[1]
    {
        CpuDescriptorSlot::Rtv { view, .. } => view,
        ref other => panic!("expected Rtv, got {other:?}"),
    };
    let rtv_b_view = match unsafe { &*(rtv_b as *const ID3D12DescriptorHeap) }
        .state
        .registry
        .resolve_cpu_handle(rtv_b_cpu)
        .unwrap()
        .entry
        .slots
        .read()
        .unwrap()[0]
    {
        CpuDescriptorSlot::Rtv { view, .. } => view,
        ref other => panic!("expected Rtv, got {other:?}"),
    };
    let dsv_view = match unsafe { &*(dsv_heap as *const ID3D12DescriptorHeap) }
        .state
        .registry
        .resolve_cpu_handle(dsv_cpu)
        .unwrap()
        .entry
        .slots
        .read()
        .unwrap()[0]
    {
        CpuDescriptorSlot::Dsv { view, .. } => view,
        ref other => panic!("expected Dsv, got {other:?}"),
    };
    let (_allocator, list) = create_command_list(&dev);
    let vt = cmdlist_vtbl(list);
    let rtv_a_slot1_cpu = cpu_at(rtv_a_cpu, 1);
    let color = [0.25f32, 0.5, 0.75, 1.0];
    let stale = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: 0x1234_0000_0000,
    };
    let wrong_rtv = [dsv_cpu];

    // Single contiguous range with start slot 1; draw opens a render pass with the bound views.
    unsafe {
        (vt.om_set_render_targets)(list, 1, &rtv_a_slot1_cpu, 1, &dsv_cpu);
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let passes = host.render_passes();
    assert_eq!(passes.len(), 1);
    assert_eq!(passes[0], (vec![rtv_a_view1], Some(dsv_view)));

    // Valid clear ends the render pass and records the clear; invalid clears are no-ops and do
    // not reach the host.
    unsafe {
        (vt.clear_render_target_view)(list, rtv_a_slot1_cpu, &color, 0, std::ptr::null());
    }
    let clears_before_invalid = host.clear_calls().len();
    assert_eq!(clears_before_invalid, 1);
    unsafe {
        (vt.clear_render_target_view)(list, stale, &color, 0, std::ptr::null());
        (vt.clear_render_target_view)(list, dsv_cpu, &color, 0, std::ptr::null());
        (vt.clear_depth_stencil_view)(list, rtv_a_cpu, 0, 0.0, 0, 0, std::ptr::null());
        (vt.clear_depth_stencil_view)(list, stale, 0, 0.0, 0, 0, std::ptr::null());
    }
    assert_eq!(host.clear_calls().len(), clears_before_invalid);

    // Invalid OMSetRenderTargets inputs reject the whole call and preserve prior bindings.
    unsafe {
        (vt.om_set_render_targets)(list, 1, &wrong_rtv[0], 1, &wrong_rtv[0]);
        (vt.om_set_render_targets)(list, 1, &rtv_a_slot1_cpu, 0, &wrong_rtv[0]);
        (vt.om_set_render_targets)(list, 1, &stale, 0, std::ptr::null());
        let partial = [rtv_a_slot1_cpu, stale];
        (vt.om_set_render_targets)(list, 2, partial.as_ptr(), 0, std::ptr::null());
        (vt.om_set_render_targets)(list, 9, &rtv_a_slot1_cpu, 1, std::ptr::null());
        (vt.om_set_render_targets)(list, 1, std::ptr::null(), 0, std::ptr::null());
    }
    unsafe {
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let passes = host.render_passes();
    assert_eq!(passes.len(), 2);
    assert_eq!(passes[1], passes[0]);

    // Valid array of handles across heaps replaces the prior binding.
    let handles = [rtv_a_cpu, rtv_b_cpu];
    unsafe {
        (vt.om_set_render_targets)(list, 2, handles.as_ptr(), 0, std::ptr::null());
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let passes = host.render_passes();
    assert_eq!(passes.len(), 3);
    assert_eq!(passes[2], (vec![rtv_a_view0, rtv_b_view], None));
    unsafe {
        (vt.clear_depth_stencil_view)(list, dsv_cpu, 1, 1.0, 0, 0, std::ptr::null());
    }
    assert_eq!(host.clear_calls().len(), 2);

    // SetDescriptorHeaps validates every entry first: invalid, non-shader-visible, duplicate, or
    // null entries reject the whole call without changing prior bindings or calling the host.
    let srv_host = unsafe { &*(srv_heap as *const ID3D12DescriptorHeap) }
        .state
        .entry
        .host_heap_id()
        .unwrap();
    let sampler_host = unsafe { &*(sampler_heap as *const ID3D12DescriptorHeap) }
        .state
        .entry
        .host_heap_id()
        .unwrap();
    let mut valid_heaps = [srv_heap, sampler_heap];
    unsafe {
        (vt.set_descriptor_heaps)(list, 2, valid_heaps.as_mut_ptr());
    }
    let bind_calls = host.descriptor_heap_bind_calls();
    assert_eq!(bind_calls.len(), 1);
    assert_eq!(bind_calls[0], vec![srv_host, sampler_host]);
    let stale_heap = 0x1000usize as *mut c_void;
    let mut invalid_heaps = [
        [srv_heap, non_visible],
        [srv_heap, srv_heap],
        [stale_heap, srv_heap],
        [std::ptr::null_mut(), sampler_heap],
    ];
    for heaps in invalid_heaps.iter_mut() {
        unsafe {
            (vt.set_descriptor_heaps)(list, 2, heaps.as_mut_ptr());
        }
    }
    let mut single_heap = [srv_heap];
    unsafe {
        (vt.set_descriptor_heaps)(list, 3, single_heap.as_mut_ptr());
    }
    assert_eq!(host.descriptor_heap_bind_calls().len(), 1);
    let mut mixed_heaps = [sampler_heap, srv_heap];
    unsafe {
        (vt.set_descriptor_heaps)(list, 2, mixed_heaps.as_mut_ptr());
    }
    let bind_calls = host.descriptor_heap_bind_calls();
    assert_eq!(bind_calls.len(), 2);
    assert_eq!(bind_calls[1], vec![sampler_host, srv_host]);
    // Zero heaps clears and notifies the host.
    unsafe {
        (vt.set_descriptor_heaps)(list, 0, std::ptr::null());
    }
    let bind_calls = host.descriptor_heap_bind_calls();
    assert_eq!(bind_calls.len(), 3);
    assert_eq!(bind_calls[2], Vec::<DescriptorHeapId>::new());

    assert_eq!(unsafe { com_release(rt_tex) }, 0);
    assert_eq!(unsafe { com_release(ds_tex) }, 0);
    assert_eq!(unsafe { com_release(rtv_a) }, 0);
    assert_eq!(unsafe { com_release(rtv_b) }, 0);
    assert_eq!(unsafe { com_release(dsv_heap) }, 0);
    assert_eq!(unsafe { com_release(srv_heap) }, 0);
    assert_eq!(unsafe { com_release(sampler_heap) }, 0);
    assert_eq!(unsafe { com_release(non_visible) }, 0);
    assert_eq!(unsafe { com_release(list) }, 0);
    let _ = _allocator;
}

#[test]
fn set_descriptor_heaps_null_misaligned_and_replay_validation() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let srv_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let sampler_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let non_visible = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let srv_host = host_heap_id(srv_heap);
    let sampler_host = host_heap_id(sampler_heap);
    let (allocator, list) = create_command_list(&dev);
    // These tests are about what a list with a host list passes on.
    open_host_list(list);
    let vt = cmdlist_vtbl(list);

    let mut valid = [srv_heap, sampler_heap];
    unsafe {
        (vt.set_descriptor_heaps)(list, 2, valid.as_mut_ptr());
    }
    let valid_bind = vec![srv_host, sampler_host];
    assert_eq!(host.descriptor_heap_bind_calls(), vec![valid_bind.clone()]);

    // Misaligned non-null array whose bytes decode to valid heap pointers at byte offset 1.
    let mut raw_words = [0usize; 4];
    let misaligned_array =
        unsafe { (raw_words.as_mut_ptr() as *mut u8).add(1) as *const *mut c_void };
    unsafe {
        std::ptr::write_unaligned(misaligned_array as *mut *mut c_void, srv_heap);
        std::ptr::write_unaligned((misaligned_array as *mut *mut c_void).add(1), sampler_heap);
    }
    assert_ne!((misaligned_array as usize) % align_of::<*mut c_void>(), 0);
    let stale_list = [0x1000usize as *mut c_void, sampler_heap];
    let mut invalid_entries = [
        [srv_heap, non_visible],
        [srv_heap, srv_heap],
        [std::ptr::null_mut(), sampler_heap],
        stale_list,
    ];
    let mut extra = [srv_heap, sampler_heap, sampler_heap];
    unsafe {
        // Null arrays with positive counts (including 3 and u32::MAX) never clear bindings.
        (vt.set_descriptor_heaps)(list, 1, std::ptr::null());
        (vt.set_descriptor_heaps)(list, 2, std::ptr::null());
        (vt.set_descriptor_heaps)(list, 3, std::ptr::null());
        (vt.set_descriptor_heaps)(list, u32::MAX, std::ptr::null());
        // Counts above two and misaligned arrays are rejected before typed reads.
        (vt.set_descriptor_heaps)(list, 3, extra.as_mut_ptr());
        (vt.set_descriptor_heaps)(list, 1, misaligned_array);
        (vt.set_descriptor_heaps)(list, 2, misaligned_array);
        for heaps in invalid_entries.iter_mut() {
            (vt.set_descriptor_heaps)(list, 2, heaps.as_mut_ptr());
        }
    }
    assert_eq!(host.descriptor_heap_bind_calls(), vec![valid_bind.clone()]);

    // Switching Graphics -> Compute -> Graphics replays the prior valid binding unchanged.
    bind_dummy_cs_pso(&dev, list);
    unsafe {
        (vt.dispatch)(list, 1, 1, 1);
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let binds = host.descriptor_heap_bind_calls();
    assert_eq!(binds.len(), 3);
    assert_eq!(binds[1], valid_bind);
    assert_eq!(binds[2], valid_bind);

    // Zero count clears with either a null or an ignored (misaligned) pointer argument.
    unsafe {
        (vt.set_descriptor_heaps)(list, 0, std::ptr::null());
        (vt.set_descriptor_heaps)(list, 0, misaligned_array);
    }
    let binds = host.descriptor_heap_bind_calls();
    assert_eq!(binds.len(), 5);
    assert!(binds[3].is_empty());
    assert!(binds[4].is_empty());

    // The clear replaced prior bindings: switching segments does not replay old heaps.
    bind_dummy_cs_pso(&dev, list);
    unsafe {
        (vt.dispatch)(list, 1, 1, 1);
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    assert_eq!(host.descriptor_heap_bind_calls().len(), 5);

    // Valid mixed heap order binds and notifies the host in the supplied order.
    let mut reversed = [sampler_heap, srv_heap];
    unsafe {
        (vt.set_descriptor_heaps)(list, 2, reversed.as_mut_ptr());
    }
    let binds = host.descriptor_heap_bind_calls();
    assert_eq!(binds.len(), 6);
    assert_eq!(binds[5], vec![sampler_host, srv_host]);

    for ptr in [srv_heap, sampler_heap, non_visible, list, allocator] {
        assert_eq!(unsafe { com_release(ptr) }, 0);
    }
}

#[test]
fn om_set_render_targets_misaligned_array_and_scalar_validation() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let rtv_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let dsv_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let rt_tex = create_texture_resource(
        &dev,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let ds_tex = create_texture_resource(
        &dev,
        DXGI_FORMAT_D32_FLOAT,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    );
    let rtv0_cpu = heap_cpu_handle(rtv_heap);
    let rtv1_cpu = cpu_at(rtv0_cpu, 1);
    let dsv_cpu = heap_cpu_handle(dsv_heap);
    let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        mip_slice: 0,
        plane_slice: 0,
    };
    let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        flags: 0,
        mip_slice: 0,
        ..Default::default()
    };
    unsafe {
        ((*dev.vtbl).create_render_target_view)(dev.as_void_ptr(), rt_tex, &rtv_desc, rtv0_cpu);
        ((*dev.vtbl).create_render_target_view)(dev.as_void_ptr(), rt_tex, &rtv_desc, rtv1_cpu);
        ((*dev.vtbl).create_depth_stencil_view)(dev.as_void_ptr(), ds_tex, &dsv_desc, dsv_cpu);
    }
    let rtv0_view = rtv_view_at(&dev, rtv0_cpu);
    let rtv1_view = rtv_view_at(&dev, rtv1_cpu);
    let dsv_view = dsv_view_at(&dev, dsv_cpu);
    let (allocator, list) = create_command_list(&dev);
    let vt = cmdlist_vtbl(list);
    let color = [0.25f32, 0.5, 0.75, 1.0];

    // Valid single-range binding opens a render pass on the next draw.
    unsafe {
        (vt.om_set_render_targets)(list, 1, &rtv0_cpu, 1, &dsv_cpu);
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let passes = host.render_passes();
    assert_eq!(passes.len(), 1);
    assert_eq!(passes[0], (vec![rtv0_view], Some(dsv_view)));

    // End the pass while retaining bound RTV/DSV state, then issue invalid OMSetRenderTargets
    // calls: misaligned arrays containing valid handles, null arrays for positive counts, >8,
    // stale/partial/wrong-type handles, and a wrong-type DSV.
    unsafe {
        (vt.clear_render_target_view)(list, rtv0_cpu, &color, 0, std::ptr::null());
    }
    assert_eq!(host.clear_calls().len(), 1);

    let mut misaligned_words = [0usize; 4];
    let misaligned_handles = unsafe {
        (misaligned_words.as_mut_ptr() as *mut u8).add(1) as *mut D3D12_CPU_DESCRIPTOR_HANDLE
    };
    unsafe {
        std::ptr::write_unaligned(misaligned_handles, rtv0_cpu);
        std::ptr::write_unaligned(misaligned_handles.add(1), rtv1_cpu);
    }
    assert_ne!(
        (misaligned_handles as usize) % align_of::<D3D12_CPU_DESCRIPTOR_HANDLE>(),
        0
    );
    let stale = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: 0x1234_0000_0000,
    };
    let wrong_rtv = [dsv_cpu];
    let partial = [rtv0_cpu, stale];
    let too_many = [rtv0_cpu; 9];
    unsafe {
        (vt.om_set_render_targets)(list, 2, misaligned_handles, 0, std::ptr::null());
        (vt.om_set_render_targets)(list, 1, misaligned_handles, 0, std::ptr::null());
        (vt.om_set_render_targets)(list, 1, std::ptr::null(), 1, &dsv_cpu);
        (vt.om_set_render_targets)(list, 2, std::ptr::null(), 0, std::ptr::null());
        (vt.om_set_render_targets)(list, 9, &rtv0_cpu, 1, std::ptr::null());
        (vt.om_set_render_targets)(list, 9, too_many.as_ptr(), 0, std::ptr::null());
        (vt.om_set_render_targets)(list, 1, wrong_rtv.as_ptr(), 0, std::ptr::null());
        (vt.om_set_render_targets)(list, 2, partial.as_ptr(), 0, std::ptr::null());
        (vt.om_set_render_targets)(list, 1, &rtv0_cpu, 1, &rtv0_cpu);
    }
    assert_eq!(host.render_passes().len(), 1);
    assert_eq!(host.clear_calls().len(), 1);

    // Prior bindings survive: the next draw observes the same render-pass payload.
    unsafe {
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let passes = host.render_passes();
    assert_eq!(passes.len(), 2);
    assert_eq!(passes[1], passes[0]);
    assert_eq!(passes[1], (vec![rtv0_view], Some(dsv_view)));

    // Misaligned scalar handle pointers are read safely with unaligned reads in single-range
    // and DSV modes.
    unsafe {
        (vt.clear_render_target_view)(list, rtv0_cpu, &color, 0, std::ptr::null());
    }
    let mut scalar_words = [0usize; 4];
    let misaligned_rtv = unsafe {
        (scalar_words.as_mut_ptr() as *mut u8).add(1) as *const D3D12_CPU_DESCRIPTOR_HANDLE
    };
    let misaligned_dsv = unsafe {
        (scalar_words.as_mut_ptr() as *mut u8).add(17) as *const D3D12_CPU_DESCRIPTOR_HANDLE
    };
    assert_ne!(
        (misaligned_rtv as usize) % align_of::<D3D12_CPU_DESCRIPTOR_HANDLE>(),
        0
    );
    assert_ne!(
        (misaligned_dsv as usize) % align_of::<D3D12_CPU_DESCRIPTOR_HANDLE>(),
        0
    );
    unsafe {
        std::ptr::write_unaligned(misaligned_rtv as *mut D3D12_CPU_DESCRIPTOR_HANDLE, rtv1_cpu);
        std::ptr::write_unaligned(misaligned_dsv as *mut D3D12_CPU_DESCRIPTOR_HANDLE, dsv_cpu);
        (vt.om_set_render_targets)(list, 1, misaligned_rtv, 1, misaligned_dsv);
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let passes = host.render_passes();
    assert_eq!(passes.len(), 3);
    assert_eq!(passes[2], (vec![rtv1_view], Some(dsv_view)));

    // Zero RTVs ignores the RTV pointer, clears RTV bindings, and resolves/sets a non-null DSV.
    // A zero-DSV call then clears the depth binding and no new pass opens.
    unsafe {
        (vt.clear_render_target_view)(list, rtv0_cpu, &color, 0, std::ptr::null());
        (vt.om_set_render_targets)(list, 0, misaligned_rtv, 0, misaligned_dsv);
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let passes = host.render_passes();
    assert_eq!(passes.len(), 4);
    assert_eq!(passes[3], (Vec::new(), Some(dsv_view)));

    unsafe {
        (vt.clear_depth_stencil_view)(list, dsv_cpu, 0, 0.0, 0, 0, std::ptr::null());
        (vt.om_set_render_targets)(list, 0, std::ptr::null(), 0, std::ptr::null());
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    assert_eq!(host.render_passes().len(), 4);

    for ptr in [rt_tex, ds_tex, rtv_heap, dsv_heap, list, allocator] {
        assert_eq!(unsafe { com_release(ptr) }, 0);
    }
}

#[test]
fn slot_lock_poison_recovery_and_concurrent_heap_lifecycle() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        4,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let cpu = heap_cpu_handle(heap);
    let dev_ref = &*dev;
    let entry = dev_ref
        .state
        .descriptors
        .resolve_cpu_handle(cpu)
        .unwrap()
        .entry;

    // Poison the heap slot lock via a captured panic, then verify writes/drop recover.
    let poison_slots = Arc::clone(&entry);
    let result = std::thread::spawn(move || {
        let _guard = poison_slots.slots.write().unwrap();
        panic!("poison descriptor slot lock intentionally");
    })
    .join();
    assert!(result.is_err());
    create_cbv(
        &dev,
        &D3D12_CONSTANT_BUFFER_VIEW_DESC {
            buffer_location: 0x1000_0100,
            size_in_bytes: 16,
        },
        cpu,
    );
    assert!(matches!(
        entry.slots.read().unwrap_or_else(|p| p.into_inner())[0],
        CpuDescriptorSlot::Shader(Descriptor::Buffer(_))
    ));
    assert_eq!(unsafe { com_release(heap) }, 0);

    // Concurrent create/resolve/release loop on the shared device registry completes cleanly.
    let dev_ptr = dev.as_void_ptr() as usize;
    let create_fn = unsafe { (*dev.vtbl).create_descriptor_heap as usize };
    let mut handles = Vec::new();
    for _ in 0..8 {
        handles.push(std::thread::spawn(move || {
            type CreateDescriptorHeapFn = nyxia_guest_fn_ptr!(
                unsafe extern "win64" fn(
                    *mut c_void,
                    *const D3D12_DESCRIPTOR_HEAP_DESC,
                    *const GUID,
                    *mut *mut c_void,
                ) -> HRESULT
            );
            // SAFETY: The device vtbl slot has the public CreateDescriptorHeap ABI.
            let create: CreateDescriptorHeapFn = unsafe { transmute(create_fn) };
            let device = unsafe { &*(dev_ptr as *const ID3D12Device) };
            for _ in 0..32 {
                let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                    ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    num_descriptors: 2,
                    flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    node_mask: 0,
                };
                let mut out: *mut c_void = std::ptr::null_mut();
                let hr = unsafe {
                    create(
                        dev_ptr as *mut c_void,
                        &desc,
                        &IID_ID3D12DESCRIPTOR_HEAP,
                        &mut out,
                    )
                };
                assert_eq!(hr, S_OK);
                let cpu = heap_cpu_handle(out);
                let released_heap_id = device
                    .state
                    .descriptors
                    .resolve_cpu_handle(cpu)
                    .expect("fresh CPU handle must resolve")
                    .heap_id;
                assert_eq!(unsafe { com_release(out) }, 0);
                // Under concurrent heap creation, the allocator may reuse the freed backing
                // address for a different heap (documented CPU-handle ABA); only resolving to
                // the released heap's own ID is invalid.
                match device.state.descriptors.resolve_cpu_handle(cpu) {
                    None => {}
                    Some(resolved) => assert_ne!(
                        resolved.heap_id, released_heap_id,
                        "destroyed CPU handle must not resolve to released heap {released_heap_id:?}"
                    ),
                }
            }
        }));
    }
    for handle in handles {
        handle.join().expect("thread completed");
    }
}

#[test]
fn cpu_handle_aba_address_reuse_is_a_documented_lifetime_limitation() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let dev_ref = &*dev;
    // Debug/ASAN/quarantine allocators may never reuse a freed backing address, so this test
    // accepts either allocator behavior and checks the per-iteration lifetime invariants.
    for _ in 0..64 {
        let first = create_heap_ok(
            &dev,
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            4,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            0,
        );
        let first_cpu = heap_cpu_handle(first);
        let first_id = dev_ref
            .state
            .descriptors
            .resolve_cpu_handle(first_cpu)
            .unwrap()
            .heap_id;
        assert_eq!(unsafe { com_release(first) }, 0);
        assert!(
            dev_ref
                .state
                .descriptors
                .resolve_cpu_handle(first_cpu)
                .is_none()
        );

        let second = create_heap_ok(
            &dev,
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            4,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            0,
        );
        let second_cpu = heap_cpu_handle(second);
        let second_id = dev_ref
            .state
            .descriptors
            .resolve_cpu_handle(second_cpu)
            .unwrap()
            .heap_id;
        assert_ne!(first_id, second_id);
        if first_cpu.ptr == second_cpu.ptr {
            let aliased = dev_ref
                .state
                .descriptors
                .resolve_cpu_handle(first_cpu)
                .expect("reused address aliases the new heap");
            assert_eq!(aliased.heap_id, second_id);
            assert_eq!(aliased.slot, 0);
        } else {
            assert!(
                dev_ref
                    .state
                    .descriptors
                    .resolve_cpu_handle(first_cpu)
                    .is_none()
            );
        }
        assert_eq!(unsafe { com_release(second) }, 0);
        assert!(
            dev_ref
                .state
                .descriptors
                .resolve_cpu_handle(second_cpu)
                .is_none()
        );
    }
}

#[test]
fn root_constant_calls_that_write_nothing_keep_state_and_long_ones_write_what_fits() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let rs = create_test_mixed_root_signature(&dev);
    let (allocator, list) = create_command_list(&dev);
    set_attachmentless_viewport(list);
    let vt = cmdlist_vtbl(list);
    let values = [0xA1A1_A1A1u32, 0xB2B2_B2B2u32];
    let compute_values = [0x0C0C_0C0Cu32, 0x0D0D_0D0Du32];
    let aligned_words = [
        0xC3C3_C3C3u32,
        0xD4D4_D4D4u32,
        0xE5E5_E5E5u32,
        0xF6F6_F6F6u32,
    ];
    let misaligned = unsafe { (aligned_words.as_ptr() as *const u8).add(1) as *const c_void };
    assert_ne!((misaligned as usize) % align_of::<u32>(), 0);

    // Valid partial graphics write (offset 1, 2 words in a 4-dword parameter) stages the full
    // metadata-sized block and flushes on draw.
    unsafe {
        (vt.set_graphics_root_signature)(list, rs);
        (vt.set_graphics_root_32bit_constants)(list, 0, 2, values.as_ptr() as *const c_void, 1);
    }
    assert!(host.root_constants_calls().is_empty());
    unsafe {
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let graphics_block = vec![0u32, values[0], values[1], 0u32];
    let graphics_valid = vec![(0u32, graphics_block.clone())];
    assert_eq!(host.root_constants_calls(), graphics_valid);

    // Graphics invalid calls with a matching active Graphics segment: wrong parameter type,
    // missing/out-of-range parameter, offset at or past the end (including u32::MAX), and
    // null or empty plural sources. None may allocate, mutate, or call host.
    unsafe {
        (vt.set_graphics_root_32bit_constants)(list, 1, 2, values.as_ptr() as *const c_void, 0);
        (vt.set_graphics_root_32bit_constant)(list, 1, 0x1111_1111, u32::MAX);
        (vt.set_graphics_root_32bit_constants)(
            list,
            1,
            2,
            values.as_ptr() as *const c_void,
            u32::MAX,
        );
        (vt.set_graphics_root_32bit_constants)(
            list,
            1,
            u32::MAX,
            aligned_words.as_ptr() as *const c_void,
            0,
        );
        (vt.set_graphics_root_32bit_constant)(list, 2, 0x2222_2222, 0);
        (vt.set_graphics_root_32bit_constant)(list, 99, 0x3333_3333, 0);
        (vt.set_graphics_root_32bit_constants)(
            list,
            99,
            2,
            values.as_ptr() as *const c_void,
            u32::MAX,
        );
        (vt.set_graphics_root_32bit_constant)(list, 0, 0x4444_4444, 4);
        (vt.set_graphics_root_32bit_constants)(
            list,
            0,
            2,
            values.as_ptr() as *const c_void,
            u32::MAX,
        );
        (vt.set_graphics_root_32bit_constant)(list, 0, 0x5555_5555, u32::MAX);
        (vt.set_graphics_root_32bit_constants)(list, 0, 2, std::ptr::null(), 0);
        (vt.set_graphics_root_32bit_constants)(list, 0, 0, values.as_ptr() as *const c_void, 0);
    }
    assert_eq!(host.root_constants_calls(), graphics_valid);

    // Valid compute constants while the active segment is still Graphics are recorded without
    // an immediate host call; compute calls that write nothing (wrong type, huge offset, null
    // source) must not leave hidden compute-root constants for replay.
    unsafe {
        (vt.set_compute_root_signature)(list, rs);
        (vt.set_compute_root_32bit_constants)(
            list,
            0,
            2,
            compute_values.as_ptr() as *const c_void,
            2,
        );
        (vt.set_compute_root_32bit_constants)(
            list,
            1,
            2,
            compute_values.as_ptr() as *const c_void,
            u32::MAX,
        );
        (vt.set_compute_root_32bit_constant)(list, 1, 0x7777_7777, u32::MAX);
        (vt.set_compute_root_32bit_constant)(list, 2, 0x8888_8888, 0);
        (vt.set_compute_root_32bit_constants)(
            list,
            99,
            2,
            compute_values.as_ptr() as *const c_void,
            u32::MAX,
        );
        (vt.set_compute_root_32bit_constants)(
            list,
            0,
            2,
            compute_values.as_ptr() as *const c_void,
            4,
        );
        (vt.set_compute_root_32bit_constants)(list, 0, 2, std::ptr::null(), 0);
    }
    assert_eq!(host.root_constants_calls(), graphics_valid);

    // Switching to Compute replays only the genuinely recorded compute constants.
    bind_dummy_cs_pso(&dev, list);
    unsafe {
        (vt.dispatch)(list, 1, 1, 1);
    }
    let compute_block = vec![0u32, 0u32, compute_values[0], compute_values[1]];
    let after_dispatch = host.root_constants_calls();
    assert_eq!(after_dispatch.len(), 2);
    assert_eq!(after_dispatch[0], graphics_valid[0]);
    assert_eq!(after_dispatch[1], (0u32, compute_block.clone()));

    // While the active segment is Compute, invalid graphics calls with large wrong-type offsets
    // and missing parameters must not mutate retained graphics-root state. Switching back to
    // Graphics replays only the prior valid graphics block.
    unsafe {
        (vt.set_graphics_root_32bit_constants)(
            list,
            1,
            2,
            values.as_ptr() as *const c_void,
            u32::MAX,
        );
        (vt.set_graphics_root_32bit_constant)(list, 2, 0x9999_9999, 0);
        (vt.set_graphics_root_32bit_constant)(list, 99, 0xAAAA_AAAA, u32::MAX);
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let after_draw = host.root_constants_calls();
    assert_eq!(after_draw.len(), 3);
    assert_eq!(after_draw[0], graphics_valid[0]);
    assert_eq!(after_draw[1], (0u32, compute_block));
    assert_eq!(after_draw[2], graphics_valid[0]);

    // A valid later partial write preserves earlier dwords and flushes the full block on draw.
    unsafe {
        (vt.set_graphics_root_32bit_constant)(list, 0, 0x5A5A_5A5A, 3);
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let final_calls = host.root_constants_calls();
    assert_eq!(final_calls.len(), 4);
    assert_eq!(final_calls[0], graphics_valid[0]);
    assert_eq!(
        final_calls[3],
        (0u32, vec![0u32, values[0], values[1], 0x5A5A_5A5A])
    );

    // A call with more words than the room left writes those that fit.
    unsafe {
        (vt.set_graphics_root_32bit_constants)(list, 0, 2, values.as_ptr() as *const c_void, 3);
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    assert_eq!(
        host.root_constants_calls()[4],
        (0u32, vec![0u32, values[0], values[1], values[0]])
    );
    unsafe {
        (vt.set_graphics_root_32bit_constants)(
            list,
            0,
            u32::MAX,
            aligned_words.as_ptr() as *const c_void,
            0,
        );
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    assert_eq!(
        host.root_constants_calls()[5],
        (0u32, aligned_words.to_vec())
    );
    // A misaligned source is read.
    unsafe {
        (vt.set_graphics_root_32bit_constants)(list, 0, 2, misaligned, 0);
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    // SAFETY: Twelve bytes of the live array, read at any alignment.
    let shifted =
        [0, 1].map(|index| unsafe { misaligned.cast::<u32>().add(index).read_unaligned() });
    assert_eq!(
        host.root_constants_calls()[6],
        (
            0u32,
            vec![shifted[0], shifted[1], aligned_words[2], aligned_words[3]]
        )
    );

    assert_eq!(unsafe { com_release(rs) }, 0);
    assert_eq!(unsafe { com_release(list) }, 0);
    assert_eq!(unsafe { com_release(allocator) }, 0);
}

#[test]
fn root_constant_setter_rejects_out_of_range_without_host_call() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let rs = create_test_constants_root_signature(&dev, 2);
    let (allocator, list) = create_command_list(&dev);
    set_attachmentless_viewport(list);
    let vt = cmdlist_vtbl(list);
    let values = [0x1111_1111u32, 0x2222_2222u32];
    unsafe {
        (vt.set_graphics_root_signature)(list, rs);
        (vt.set_graphics_root_32bit_constants)(list, 0, 2, values.as_ptr() as *const c_void, 0);
    }
    assert!(host.root_constants_calls().is_empty());
    unsafe {
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let calls = host.root_constants_calls();
    assert_eq!(calls, vec![(0, vec![0x1111_1111, 0x2222_2222])]);
    unsafe {
        // Offset 1 + 2 words exceeds the 2-word root constants block: whole-call no-op.
        (vt.set_graphics_root_32bit_constants)(list, 0, 2, values.as_ptr() as *const c_void, 1);
    }
    assert_eq!(host.root_constants_calls(), calls);
    unsafe {
        (vt.set_graphics_root_32bit_constant)(list, 0, 0x3333_3333, 1);
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let calls = host.root_constants_calls();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[1], (0, vec![0x1111_1111, 0x3333_3333]));
    assert_eq!(unsafe { com_release(rs) }, 0);
    assert_eq!(unsafe { com_release(list) }, 0);
    assert_eq!(unsafe { com_release(allocator) }, 0);
}

#[test]
fn forged_and_destroyed_heap_pointers_are_pointer_validated() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        2,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        0,
    );
    let vtbl_ptr = unsafe { (*(heap as *const ID3D12DescriptorHeap)).vtbl };
    let expected_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 2,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    unsafe {
        let mut out_desc = D3D12_DESCRIPTOR_HEAP_DESC::default();
        assert_eq!(
            ((*vtbl_ptr).get_desc)(heap, std::ptr::from_mut(&mut out_desc).cast()),
            std::ptr::from_mut(&mut out_desc)
        );
        assert_eq!(out_desc, expected_desc);
        assert_ne!(((*vtbl_ptr).get_cpu_handle)(heap).ptr, 0);
        assert_ne!(((*vtbl_ptr).get_gpu_handle)(heap).ptr, 0);
    }
    let forged = 0x1000usize as *mut c_void;
    let null_this = std::ptr::null_mut();
    for bad in [forged, null_this] {
        unsafe {
            let mut out_desc = D3D12_DESCRIPTOR_HEAP_DESC::default();
            assert!(
                ((*vtbl_ptr).get_desc)(bad, std::ptr::from_mut(&mut out_desc).cast()).is_null()
            );
            assert!(
                ((*vtbl_ptr).get_desc)(std::ptr::from_mut(&mut out_desc).cast(), bad).is_null()
            );
            assert_eq!(out_desc, D3D12_DESCRIPTOR_HEAP_DESC::default());
            assert_eq!(((*vtbl_ptr).get_cpu_handle)(bad).ptr, 0);
            assert_eq!(((*vtbl_ptr).get_gpu_handle)(bad).ptr, 0);
            let mut out = 0x1234usize as *mut c_void;
            assert_eq!(
                ((*vtbl_ptr).unknown.query_interface)(bad, &IID_IUNKNOWN, &mut out),
                E_INVALIDARG
            );
            assert!(out.is_null());
            assert_eq!(((*vtbl_ptr).unknown.add_ref)(bad), 0);
            assert_eq!(((*vtbl_ptr).unknown.release)(bad), 0);
        }
    }
    assert_eq!(heap_ref_count(heap), 1);
    assert_eq!(unsafe { com_release(heap) }, 0);
    unsafe {
        let mut out_desc = D3D12_DESCRIPTOR_HEAP_DESC::default();
        assert!(((*vtbl_ptr).get_desc)(heap, std::ptr::from_mut(&mut out_desc).cast()).is_null());
        assert!(((*vtbl_ptr).get_desc)(std::ptr::from_mut(&mut out_desc).cast(), heap).is_null());
        assert_eq!(out_desc, D3D12_DESCRIPTOR_HEAP_DESC::default());
        assert_eq!(((*vtbl_ptr).get_cpu_handle)(heap).ptr, 0);
        assert_eq!(((*vtbl_ptr).get_gpu_handle)(heap).ptr, 0);
        let mut out = 0x1234usize as *mut c_void;
        assert_eq!(
            ((*vtbl_ptr).unknown.query_interface)(heap, &IID_IUNKNOWN, &mut out),
            E_INVALIDARG
        );
        assert!(out.is_null());
        assert_eq!(((*vtbl_ptr).unknown.add_ref)(heap), 0);
        assert_eq!(((*vtbl_ptr).unknown.release)(heap), 0);
    }
}

#[test]
fn descriptor_heap_get_desc_dual_convention_sret_and_refusals() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let heap1 = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        7,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        1,
    );
    let heap2 = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        3,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let expected1 = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 7,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 1,
    };
    let vtbl_ptr = unsafe { (*(heap1 as *const ID3D12DescriptorHeap)).vtbl };
    let vtbl1_before = unsafe { *(heap1 as *const usize) };
    let vtbl2_before = unsafe { *(heap2 as *const usize) };
    let sentinel = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: 0x5A5A_5A5A,
        num_descriptors: 0xA5A5_A5A5,
        flags: 0xDEAD_BEEF,
        node_mask: 0x1234_5678,
    };

    unsafe {
        // MSVC C++ member convention: (this, out).
        let mut out_msvc = sentinel;
        let ret = ((*vtbl_ptr).get_desc)(heap1, std::ptr::from_mut(&mut out_msvc).cast());
        assert_eq!(ret, std::ptr::from_mut(&mut out_msvc));
        assert_eq!(out_msvc, expected1);
        assert_eq!(*(heap1 as *const usize), vtbl1_before);
        assert_eq!(heap_ref_count(heap1), 1);

        // C/Rust sret-first convention: (out, this).
        let mut out_sret = sentinel;
        let ret = ((*vtbl_ptr).get_desc)(std::ptr::from_mut(&mut out_sret).cast(), heap1);
        assert_eq!(ret, std::ptr::from_mut(&mut out_sret));
        assert_eq!(out_sret, expected1);
        assert_eq!(*(heap1 as *const usize), vtbl1_before);
        assert_eq!(heap_ref_count(heap1), 1);

        // Null, misaligned, self-alias, and two live heaps are rejected without mutation.
        let mut untouched = sentinel;
        assert!(
            ((*vtbl_ptr).get_desc)(
                std::ptr::null_mut(),
                std::ptr::from_mut(&mut untouched).cast()
            )
            .is_null()
        );
        assert_eq!(untouched, sentinel);
        assert!(((*vtbl_ptr).get_desc)(heap1, std::ptr::null_mut()).is_null());
        assert!(((*vtbl_ptr).get_desc)(std::ptr::null_mut(), heap1).is_null());

        let mut buf = [0xA5u8; std::mem::size_of::<D3D12_DESCRIPTOR_HEAP_DESC>() + 8];
        let misaligned = buf.as_mut_ptr().add(1);
        assert!(((*vtbl_ptr).get_desc)(heap1, misaligned.cast()).is_null());
        assert!(((*vtbl_ptr).get_desc)(misaligned.cast(), heap1).is_null());
        assert!(buf.iter().all(|&b| b == 0xA5));

        assert!(((*vtbl_ptr).get_desc)(heap1, heap1).is_null());
        assert!(((*vtbl_ptr).get_desc)(heap1, heap2).is_null());
        assert!(((*vtbl_ptr).get_desc)(heap2, heap1).is_null());
        assert_eq!(*(heap1 as *const usize), vtbl1_before);
        assert_eq!(*(heap2 as *const usize), vtbl2_before);
        assert_eq!(heap_ref_count(heap1), 1);
        assert_eq!(heap_ref_count(heap2), 1);

        assert_eq!(com_release(heap2), 0);
        assert_eq!(com_release(heap1), 0);
    }
}

#[test]
fn copy_descriptors_range_cap_is_aligned_and_over_cap_rejects_safely() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let old_range_cap = 65_536u32;
    let count = old_range_cap + 1;
    let src = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        count,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let dst = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        count,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let src_cpu = heap_cpu_handle(src);
    let dst_cpu = heap_cpu_handle(dst);
    let src_starts: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = (0..count as usize)
        .map(|slot| cpu_at(src_cpu, slot))
        .collect();
    let dst_starts: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = (0..count as usize)
        .map(|slot| cpu_at(dst_cpu, slot))
        .collect();
    host.clear_copy_calls();
    host.clear_flush_calls();
    unsafe {
        ((*dev.vtbl).copy_descriptors)(
            dev.as_void_ptr(),
            count,
            dst_starts.as_ptr() as *const c_void,
            std::ptr::null(),
            count,
            src_starts.as_ptr() as *const c_void,
            std::ptr::null(),
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }
    let copies = host.copy_calls();
    assert_eq!(copies.len(), 1);
    assert_eq!(copies[0].len(), count as usize);
    assert_eq!(host.flush_calls().len(), count as usize);

    // One range above the aligned safety cap is rejected before dereferencing guest arrays or
    // calling the host.
    host.clear_copy_calls();
    host.clear_flush_calls();
    unsafe {
        ((*dev.vtbl).copy_descriptors)(
            dev.as_void_ptr(),
            MAX_DESCRIPTOR_HEAP_DESCRIPTORS + 1,
            std::ptr::null(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            std::ptr::null(),
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        );
    }
    assert!(host.copy_calls().is_empty());
    assert!(host.flush_calls().is_empty());
    assert_eq!(unsafe { com_release(src) }, 0);
    assert_eq!(unsafe { com_release(dst) }, 0);
}

#[test]
fn descriptor_heap_trace_child_mode() {
    if std::env::var_os("NYXIA_DESC_HEAP_TRACE_CHILD").is_none() {
        return;
    }
    let this = 0x1000usize as *mut c_void;
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 4,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 1,
    };
    let cpu = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x1000_0000 };
    let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: 0x0000_0001_0000_0000,
    };
    for _ in 0..70 {
        nyxia_d3d12::trace::trace_create_descriptor_heap(
            this,
            Some(desc),
            false,
            Some(IID_ID3D12DESCRIPTOR_HEAP),
            "host-cbv-srv-uav",
            S_OK,
        );
        nyxia_d3d12::trace::trace_heap_get_desc(this, Some(desc));
        nyxia_d3d12::trace::trace_heap_get_cpu_handle(this, Some(desc), cpu);
        nyxia_d3d12::trace::trace_heap_get_gpu_handle(this, Some(desc), gpu);
    }
    println!("DESCRIPTOR_HEAP_TRACE_CHILD_RAN");
}

#[test]
fn descriptor_heap_trace_enabled_emitters_are_bounded_and_disabled_is_silent() {
    let exe = std::env::current_exe().expect("current test executable");
    let child_test = "descriptor_heap_trace_child_mode";
    let run_child = |enabled: bool| {
        let mut command = Command::new(&exe);
        command
            .args(["--exact", child_test, "--nocapture", "--test-threads=1"])
            .env("NYXIA_DESC_HEAP_TRACE_CHILD", "1");
        if enabled {
            command.env("NYXIA_TRACE_D3D12", "1");
        } else {
            command.env_remove("NYXIA_TRACE_D3D12");
        }
        let output = command.output().expect("spawn descriptor heap trace child");
        format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    };
    let enabled_text = run_child(true);
    assert!(enabled_text.contains("DESCRIPTOR_HEAP_TRACE_CHILD_RAN"));
    assert_eq!(
        enabled_text
            .matches("[nyxia-d3d12] CreateDescriptorHeap(")
            .count(),
        64
    );
    assert_eq!(
        enabled_text
            .matches("[nyxia-d3d12] ID3D12DescriptorHeap.GetDesc(")
            .count(),
        64
    );
    assert_eq!(
        enabled_text
            .matches("[nyxia-d3d12] ID3D12DescriptorHeap.GetCPUDescriptorHandleForHeapStart(")
            .count(),
        64
    );
    assert_eq!(
        enabled_text
            .matches("[nyxia-d3d12] ID3D12DescriptorHeap.GetGPUDescriptorHandleForHeapStart(")
            .count(),
        64
    );
    assert!(enabled_text.contains("ppHeap=present"));
    assert!(enabled_text.contains("handle=0x10000000"));
    assert!(enabled_text.contains("gpuHandle=0x100000000"));

    let disabled_text = run_child(false);
    assert!(disabled_text.contains("DESCRIPTOR_HEAP_TRACE_CHILD_RAN"));
    assert!(!disabled_text.contains("[nyxia-d3d12]"));
}

#[test]
fn root_descriptor_invalid_inputs_are_whole_call_noops_preserving_state() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let rs = create_root_signature_from_params(
        &dev,
        vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 2)],
            },
            RootParamMeta::Cbv {
                shader_register: 1,
                register_space: 0,
            },
            RootParamMeta::Srv {
                shader_register: 2,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 3,
                register_space: 0,
            },
        ],
    );
    let buf = create_buffer_resource(&dev, 512, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let buf_va = resource_gpu_va(buf);
    let (allocator, list) = create_command_list(&dev);
    let vt = cmdlist_vtbl(list);

    // Before any phase root signature is set, all six setters are whole-call no-ops.
    unsafe {
        (vt.set_graphics_root_constant_buffer_view)(list, 2, 0x2000_0000);
        (vt.set_graphics_root_shader_resource_view)(list, 3, 0x2000_0000);
        (vt.set_graphics_root_unordered_access_view)(list, 4, 0x2000_0000);
        (vt.set_compute_root_constant_buffer_view)(list, 2, 0x2000_0000);
        (vt.set_compute_root_shader_resource_view)(list, 3, 0x2000_0000);
        (vt.set_compute_root_unordered_access_view)(list, 4, 0x2000_0000);
    }
    assert!(host.root_descriptor_calls().is_empty());

    unsafe {
        set_attachmentless_viewport(list);
        (vt.set_graphics_root_signature)(list, rs);
        (vt.set_compute_root_signature)(list, rs);
    }

    // Valid graphics calls: registered buffer uses remaining size, unregistered VA uses the
    // preserved fallback size, and an interior VA resolves to the remaining registered bytes.
    let registered = RootDescriptor {
        parameter: 2,
        address: buf_va,
        size: 512,
    };
    let fallback = RootDescriptor {
        parameter: 3,
        address: 0x2000_0000,
        size: 256,
    };
    let remaining = RootDescriptor {
        parameter: 4,
        address: buf_va + 64,
        size: 448,
    };
    unsafe {
        (vt.set_graphics_root_constant_buffer_view)(list, 2, buf_va);
        (vt.set_graphics_root_shader_resource_view)(list, 3, 0x2000_0000);
        (vt.set_graphics_root_unordered_access_view)(list, 4, buf_va + 64);
    }
    assert!(host.root_descriptor_calls().is_empty());
    unsafe {
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let mut graphics_expected = vec![registered, fallback, remaining];
    graphics_expected.sort_by_key(|descriptor| descriptor.parameter);
    let graphics_valid = host.root_descriptor_calls();
    let mut graphics_sorted = graphics_valid.clone();
    graphics_sorted.sort_by_key(|descriptor| descriptor.parameter);
    assert_eq!(graphics_sorted, graphics_expected);

    // Invalid graphics calls on the active Graphics segment: Constants/Table parameters,
    // missing/out-of-range indices, and every cross-kind descriptor setter combination.
    unsafe {
        for param in [0u32, 1] {
            (vt.set_graphics_root_constant_buffer_view)(list, param, 0xDEAD_0001);
            (vt.set_graphics_root_shader_resource_view)(list, param, 0xDEAD_0002);
            (vt.set_graphics_root_unordered_access_view)(list, param, 0xDEAD_0003);
        }
        for param in [99u32, u32::MAX] {
            (vt.set_graphics_root_constant_buffer_view)(list, param, 0xDEAD_0004);
            (vt.set_graphics_root_shader_resource_view)(list, param, 0xDEAD_0005);
            (vt.set_graphics_root_unordered_access_view)(list, param, 0xDEAD_0006);
        }
        (vt.set_graphics_root_constant_buffer_view)(list, 3, 0xDEAD_0007);
        (vt.set_graphics_root_constant_buffer_view)(list, 4, 0xDEAD_0008);
        (vt.set_graphics_root_shader_resource_view)(list, 2, 0xDEAD_0009);
        (vt.set_graphics_root_shader_resource_view)(list, 4, 0xDEAD_000A);
        (vt.set_graphics_root_unordered_access_view)(list, 2, 0xDEAD_000B);
        (vt.set_graphics_root_unordered_access_view)(list, 3, 0xDEAD_000C);
    }
    assert_eq!(host.root_descriptor_calls(), graphics_valid);

    // Valid compute descriptor while the active segment is Graphics is recorded without an
    // immediate host call; invalid compute calls must not insert hidden compute entries.
    let compute_expected = RootDescriptor {
        parameter: 2,
        address: 0x3000_0000,
        size: 256,
    };
    unsafe {
        (vt.set_compute_root_constant_buffer_view)(list, 2, 0x3000_0000);
        (vt.set_compute_root_constant_buffer_view)(list, 0, 0xDEAD_0010);
        (vt.set_compute_root_shader_resource_view)(list, 1, 0xDEAD_0011);
        (vt.set_compute_root_unordered_access_view)(list, 2, 0xDEAD_0012);
        (vt.set_compute_root_constant_buffer_view)(list, 3, 0xDEAD_0013);
        (vt.set_compute_root_shader_resource_view)(list, 99, 0xDEAD_0014);
        (vt.set_compute_root_unordered_access_view)(list, u32::MAX, 0xDEAD_0015);
    }
    assert_eq!(host.root_descriptor_calls(), graphics_valid);

    // Switch to Compute via dispatch: replays only the genuinely recorded compute descriptor.
    bind_dummy_cs_pso(&dev, list);
    unsafe {
        (vt.dispatch)(list, 1, 1, 1);
    }
    let after_dispatch = host.root_descriptor_calls();
    assert_eq!(after_dispatch.len(), 4);
    assert_eq!(after_dispatch[3], compute_expected);

    // While Compute is active, invalid graphics calls must not corrupt retained graphics state
    // and invalid compute calls must not overwrite the retained compute descriptor.
    unsafe {
        (vt.set_graphics_root_shader_resource_view)(list, 2, 0xDEAD_0016);
        (vt.set_graphics_root_constant_buffer_view)(list, 3, 0xDEAD_0017);
        (vt.set_graphics_root_unordered_access_view)(list, 0, 0xDEAD_0018);
        (vt.set_graphics_root_constant_buffer_view)(list, 99, 0xDEAD_0019);
        (vt.set_compute_root_shader_resource_view)(list, 2, 0xDEAD_001A);
        (vt.set_compute_root_constant_buffer_view)(list, 3, 0xDEAD_001B);
        (vt.set_compute_root_unordered_access_view)(list, 1, 0xDEAD_001C);
    }
    assert_eq!(host.root_descriptor_calls(), after_dispatch);

    // Switch back to Graphics via draw: replays exactly the retained valid graphics bindings.
    unsafe {
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let after_draw = host.root_descriptor_calls();
    assert_eq!(after_draw.len(), 7);
    let mut replayed = after_draw[4..7].to_vec();
    replayed.sort_by_key(|descriptor| descriptor.parameter);
    let mut expected = graphics_valid.clone();
    expected.sort_by_key(|descriptor| descriptor.parameter);
    assert_eq!(replayed, expected);

    // Switch to Compute via dispatch again: only the retained compute descriptor replays.
    bind_dummy_cs_pso(&dev, list);
    unsafe {
        (vt.dispatch)(list, 1, 1, 1);
    }
    let after_second_dispatch = host.root_descriptor_calls();
    assert_eq!(after_second_dispatch.len(), 8);
    assert_eq!(after_second_dispatch[7], compute_expected);

    // A fresh list with valid and invalid root-descriptor calls records no host error, so Close
    // still returns S_OK (and the staged root descriptors remain unflushed until draw/dispatch).
    let (allocator2, list2) = create_command_list(&dev);
    let vt2 = cmdlist_vtbl(list2);
    let calls_before_clean = host.root_descriptor_calls().len();
    unsafe {
        (vt2.set_graphics_root_signature)(list2, rs);
        (vt2.set_graphics_root_constant_buffer_view)(list2, 2, buf_va);
        (vt2.set_graphics_root_shader_resource_view)(list2, 1, 0xDEAD_0020);
        (vt2.set_graphics_root_unordered_access_view)(list2, 3, 0xDEAD_0021);
        (vt2.set_graphics_root_constant_buffer_view)(list2, 99, 0xDEAD_0022);
        (vt2.set_graphics_root_shader_resource_view)(list2, 0, 0xDEAD_0023);
    }
    assert_eq!(host.root_descriptor_calls().len(), calls_before_clean);
    assert_eq!(unsafe { (vt2.close)(list2) }, S_OK);

    // Flushing a fresh list via draw emits only the single valid staged descriptor.
    let (allocator3, list3) = create_command_list(&dev);
    set_attachmentless_viewport(list3);
    let vt3 = cmdlist_vtbl(list3);
    unsafe {
        (vt3.set_graphics_root_signature)(list3, rs);
        (vt3.set_graphics_root_constant_buffer_view)(list3, 2, buf_va);
        (vt3.set_graphics_root_shader_resource_view)(list3, 1, 0xDEAD_0020);
        (vt3.set_graphics_root_unordered_access_view)(list3, 3, 0xDEAD_0021);
        (vt3.set_graphics_root_constant_buffer_view)(list3, 99, 0xDEAD_0022);
        (vt3.set_graphics_root_shader_resource_view)(list3, 0, 0xDEAD_0023);
        (vt3.draw_instanced)(list3, 1, 1, 0, 0);
    }
    let after_clean = host.root_descriptor_calls();
    assert_eq!(after_clean.len(), calls_before_clean + 1);
    assert_eq!(after_clean[calls_before_clean], registered);

    for ptr in [
        list3, allocator3, list2, allocator2, list, allocator, buf, rs,
    ] {
        assert_eq!(unsafe { com_release(ptr) }, 0);
    }
}

#[test]
fn rs_set_viewports_invalid_arrays_preserve_state_replay_and_pass_reapplication() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let (rtv_heap, rt_tex, rtv_cpu) = create_rtv_fixture(&dev);
    let (allocator, list) = create_command_list(&dev);
    // These tests are about what a list with a host list passes on.
    open_host_list(list);
    let vt = cmdlist_vtbl(list);
    let vp = D3D12_VIEWPORT {
        top_left_x: 1.5,
        top_left_y: 2.5,
        width: 64.0,
        height: 32.0,
        min_depth: 0.25,
        max_depth: 0.75,
    };
    let expected = Viewport {
        x: 1.5,
        y: 2.5,
        width: 64.0,
        height: 32.0,
        min_depth: 0.25,
        max_depth: 0.75,
    };

    unsafe {
        (vt.om_set_render_targets)(list, 1, &rtv_cpu, 0, std::ptr::null());
        (vt.rs_set_viewports)(list, 1, &vp);
    }
    assert_eq!(host.viewport_calls(), vec![vec![expected]]);

    let mut guard = [0u64; 32];
    let misaligned = unsafe { (guard.as_mut_ptr() as *mut u8).add(1) } as *mut D3D12_VIEWPORT;
    let second_vp = D3D12_VIEWPORT {
        top_left_x: 9.0,
        top_left_y: 9.0,
        width: 128.0,
        height: 64.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    unsafe {
        std::ptr::write_unaligned(misaligned, vp);
        std::ptr::write_unaligned(misaligned.add(1), second_vp);
    }
    assert_ne!((misaligned as usize) % align_of::<D3D12_VIEWPORT>(), 0);
    let too_many = [vp; 17];
    unsafe {
        (vt.rs_set_viewports)(list, 1, std::ptr::null());
        (vt.rs_set_viewports)(list, 2, std::ptr::null());
        (vt.rs_set_viewports)(list, u32::MAX, std::ptr::null());
        (vt.rs_set_viewports)(list, 1, misaligned);
        (vt.rs_set_viewports)(list, 2, misaligned);
        (vt.rs_set_viewports)(list, 17, too_many.as_ptr());
        (vt.rs_set_viewports)(list, u32::MAX, &vp);
        (vt.rs_set_viewports)(list, 0, std::ptr::null());
        (vt.rs_set_viewports)(list, 0, &vp);
        (vt.rs_set_viewports)(list, 0, misaligned);
    }
    assert_eq!(host.viewport_calls(), vec![vec![expected]]);

    // Switch to Compute, issue invalid viewport calls, then return to Graphics via draw with a
    // bound RTV so replay and render-pass re-application both observe only the prior valid state.
    bind_dummy_cs_pso(&dev, list);
    unsafe {
        (vt.dispatch)(list, 1, 1, 1);
        (vt.rs_set_viewports)(list, 1, std::ptr::null());
        (vt.rs_set_viewports)(list, 2, misaligned);
        (vt.rs_set_viewports)(list, 17, too_many.as_ptr());
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let calls = host.viewport_calls();
    assert_eq!(calls.len(), 3);
    assert!(
        calls
            .iter()
            .all(|batch| batch.len() == 1 && batch[0] == expected)
    );
    assert_eq!(host.render_passes().len(), 1);

    // The 16-entry public boundary array maps every field unchanged.
    let sixteen: Vec<D3D12_VIEWPORT> = (0..16)
        .map(|i| D3D12_VIEWPORT {
            top_left_x: i as f32,
            top_left_y: i as f32 + 0.5,
            width: 100.0 + i as f32,
            height: 200.0 + i as f32,
            min_depth: 0.1,
            max_depth: 0.9,
        })
        .collect();
    let expected_sixteen: Vec<Viewport> = (0..16)
        .map(|i| Viewport {
            x: i as f32,
            y: i as f32 + 0.5,
            width: 100.0 + i as f32,
            height: 200.0 + i as f32,
            min_depth: 0.1,
            max_depth: 0.9,
        })
        .collect();
    unsafe {
        (vt.rs_set_viewports)(list, 16, sixteen.as_ptr());
    }
    let calls = host.viewport_calls();
    assert_eq!(calls.len(), 4);
    assert_eq!(calls[3], expected_sixteen);

    for ptr in [rt_tex, rtv_heap, list, allocator] {
        assert_eq!(unsafe { com_release(ptr) }, 0);
    }
}

#[test]
fn rs_set_scissor_rects_invalid_arrays_preserve_state_replay_and_pass_reapplication() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let (rtv_heap, rt_tex, rtv_cpu) = create_rtv_fixture(&dev);
    let (allocator, list) = create_command_list(&dev);
    // These tests are about what a list with a host list passes on.
    open_host_list(list);
    let vt = cmdlist_vtbl(list);
    let rect = D3D12_RECT {
        left: 4,
        top: 5,
        right: 72,
        bottom: 45,
    };
    let expected = ScissorRect {
        x: 4,
        y: 5,
        width: 68,
        height: 40,
    };

    unsafe {
        (vt.om_set_render_targets)(list, 1, &rtv_cpu, 0, std::ptr::null());
        (vt.rs_set_scissor_rects)(list, 1, &rect);
    }
    assert_eq!(host.scissor_calls(), vec![vec![expected]]);

    let mut guard = [0u64; 16];
    let misaligned = unsafe { (guard.as_mut_ptr() as *mut u8).add(1) } as *mut D3D12_RECT;
    let second_rect = D3D12_RECT {
        left: 10,
        top: 20,
        right: 10,
        bottom: 30,
    };
    unsafe {
        std::ptr::write_unaligned(misaligned, rect);
        std::ptr::write_unaligned(misaligned.add(1), second_rect);
    }
    assert_ne!((misaligned as usize) % align_of::<D3D12_RECT>(), 0);
    let too_many = [rect; 17];
    unsafe {
        (vt.rs_set_scissor_rects)(list, 1, std::ptr::null());
        (vt.rs_set_scissor_rects)(list, 2, std::ptr::null());
        (vt.rs_set_scissor_rects)(list, u32::MAX, std::ptr::null());
        (vt.rs_set_scissor_rects)(list, 1, misaligned);
        (vt.rs_set_scissor_rects)(list, 2, misaligned);
        (vt.rs_set_scissor_rects)(list, 17, too_many.as_ptr());
        (vt.rs_set_scissor_rects)(list, u32::MAX, &rect);
        (vt.rs_set_scissor_rects)(list, 0, std::ptr::null());
        (vt.rs_set_scissor_rects)(list, 0, &rect);
        (vt.rs_set_scissor_rects)(list, 0, misaligned);
    }
    assert_eq!(host.scissor_calls(), vec![vec![expected]]);

    bind_dummy_cs_pso(&dev, list);
    unsafe {
        (vt.dispatch)(list, 1, 1, 1);
        (vt.rs_set_scissor_rects)(list, 1, std::ptr::null());
        (vt.rs_set_scissor_rects)(list, 2, misaligned);
        (vt.rs_set_scissor_rects)(list, 17, too_many.as_ptr());
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let calls = host.scissor_calls();
    assert_eq!(calls.len(), 3);
    assert!(
        calls
            .iter()
            .all(|batch| batch.len() == 1 && batch[0] == expected)
    );
    assert_eq!(host.render_passes().len(), 1);

    let sixteen: Vec<D3D12_RECT> = (0..16)
        .map(|i| D3D12_RECT {
            left: i,
            top: i + 1,
            right: i + 10,
            bottom: i + 21,
        })
        .collect();
    let expected_sixteen: Vec<ScissorRect> = (0..16)
        .map(|i| ScissorRect {
            x: i,
            y: i + 1,
            width: 10,
            height: 20,
        })
        .collect();
    unsafe {
        (vt.rs_set_scissor_rects)(list, 16, sixteen.as_ptr());
    }
    let calls = host.scissor_calls();
    assert_eq!(calls.len(), 4);
    assert_eq!(calls[3], expected_sixteen);

    for ptr in [rt_tex, rtv_heap, list, allocator] {
        assert_eq!(unsafe { com_release(ptr) }, 0);
    }
}

#[test]
fn resource_barrier_invalid_pointers_preserve_pass_and_state() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let (rtv_heap, rt_tex, rtv_cpu) = create_rtv_fixture(&dev);
    let buf = create_buffer_resource(&dev, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let buf_id = match unsafe { &*(buf as *const ID3D12Resource) }
        .state
        .inner
        .handle
    {
        ResourceHandle::Buffer(id) => id,
        _ => panic!("expected buffer resource"),
    };
    let (allocator, list) = create_command_list(&dev);
    let vt = cmdlist_vtbl(list);

    unsafe {
        (vt.om_set_render_targets)(list, 1, &rtv_cpu, 0, std::ptr::null());
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    assert_eq!(host.render_passes().len(), 1);
    assert_eq!(host.render_pass_end_calls().len(), 0);

    let transition = D3D12_RESOURCE_BARRIER::transition(
        buf,
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let mut guard = [0u64; 16];
    let misaligned =
        unsafe { (guard.as_mut_ptr() as *mut u8).add(1) } as *mut D3D12_RESOURCE_BARRIER;
    unsafe {
        std::ptr::write_unaligned(misaligned, transition);
    }
    assert_ne!(
        (misaligned as usize) % align_of::<D3D12_RESOURCE_BARRIER>(),
        0
    );
    unsafe {
        (vt.resource_barrier)(list, 1, std::ptr::null());
        (vt.resource_barrier)(list, 2, std::ptr::null());
        (vt.resource_barrier)(list, u32::MAX, std::ptr::null());
        (vt.resource_barrier)(list, 1, misaligned);
        (vt.resource_barrier)(list, u32::MAX, misaligned);
        (vt.resource_barrier)(list, 0, std::ptr::null());
        (vt.resource_barrier)(list, 0, misaligned);
    }
    assert!(host.barrier_calls().is_empty());
    assert_eq!(host.render_pass_end_calls().len(), 0);
    assert_eq!(host.render_passes().len(), 1);
    // Invalid barrier calls leave the active render pass open.
    unsafe {
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    assert_eq!(host.render_passes().len(), 1);
    assert!(host.barrier_calls().is_empty());

    let expected_transition =
        Barrier::buffer(buf_id, ResourceState::Common, ResourceState::CopyDest);
    let single = [transition];
    unsafe {
        (vt.resource_barrier)(list, 1, single.as_ptr());
    }
    assert_eq!(host.barrier_calls(), vec![vec![expected_transition]]);
    assert_eq!(host.render_pass_end_calls().len(), 1);

    // Multi-element barrier batches retain translation order and end a newly opened pass.
    unsafe {
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    assert_eq!(host.render_passes().len(), 2);
    let batch = [transition, D3D12_RESOURCE_BARRIER::uav(buf)];
    unsafe {
        (vt.resource_barrier)(list, 2, batch.as_ptr());
    }
    let calls = host.barrier_calls();
    assert_eq!(calls.len(), 2);
    assert_eq!(
        calls[1],
        vec![
            expected_transition,
            Barrier::buffer(
                buf_id,
                ResourceState::UnorderedAccess,
                ResourceState::UnorderedAccess
            ),
        ]
    );
    assert_eq!(host.render_pass_end_calls().len(), 2);

    // Equal before/after transitions translate to an empty batch and return before pass end.
    unsafe {
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    assert_eq!(host.render_passes().len(), 3);
    let equal = [D3D12_RESOURCE_BARRIER::transition(
        buf,
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COMMON,
    )];
    unsafe {
        (vt.resource_barrier)(list, 1, equal.as_ptr());
    }
    assert_eq!(host.barrier_calls().len(), 2);
    assert_eq!(host.render_pass_end_calls().len(), 2);
    unsafe {
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    assert_eq!(host.render_passes().len(), 3);

    for ptr in [buf, rt_tex, rtv_heap, list, allocator] {
        assert_eq!(unsafe { com_release(ptr) }, 0);
    }
}

#[test]
fn ia_set_vertex_buffers_invalid_pointer_count_and_state_validation() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let buf = create_buffer_resource(&dev, 512, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let buf_va = resource_gpu_va(buf);
    let buf_id = match unsafe { &*(buf as *const ID3D12Resource) }
        .state
        .inner
        .handle
    {
        ResourceHandle::Buffer(id) => id,
        _ => panic!("expected buffer resource"),
    };
    let (allocator, list) = create_command_list(&dev);
    // These tests are about what a list with a host list passes on.
    open_host_list(list);
    let vt = cmdlist_vtbl(list);
    let view = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: buf_va,
        size_in_bytes: 128,
        stride_in_bytes: 16,
    };
    let mapped = VertexBufferView {
        buffer: buf_id,
        offset: 0,
        stride: 16,
        size: 128,
    };
    let host_cap = host.features().max_vertex_buffers;
    assert!(host_cap >= 1);
    assert!(host_cap < 32);
    const PUBLIC_SLOT_BOUND: u32 = 32;

    unsafe {
        (vt.ia_set_vertex_buffers)(list, 0, 1, &view);
    }
    let valid_calls = vec![(0u32, vec![mapped])];
    assert_eq!(host.vertex_buffer_calls(), valid_calls);

    let mut guard = [0u64; 12];
    let misaligned =
        unsafe { (guard.as_mut_ptr() as *mut u8).add(1) } as *mut D3D12_VERTEX_BUFFER_VIEW;
    let replacement_view = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: buf_va,
        size_in_bytes: 64,
        stride_in_bytes: 8,
    };
    let other_view = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: buf_va + 64,
        size_in_bytes: 64,
        stride_in_bytes: 8,
    };
    unsafe {
        std::ptr::write_unaligned(misaligned, view);
        std::ptr::write_unaligned(misaligned.add(1), other_view);
    }
    assert_ne!(
        (misaligned as usize) % align_of::<D3D12_VERTEX_BUFFER_VIEW>(),
        0
    );
    let above_bound = vec![view; PUBLIC_SLOT_BOUND as usize + 1];
    unsafe {
        // Null/misaligned positive pointers and huge counts reject before reads.
        (vt.ia_set_vertex_buffers)(list, 0, 1, std::ptr::null());
        (vt.ia_set_vertex_buffers)(list, 0, 2, std::ptr::null());
        (vt.ia_set_vertex_buffers)(list, 0, u32::MAX, std::ptr::null());
        (vt.ia_set_vertex_buffers)(list, 0, 1, misaligned);
        (vt.ia_set_vertex_buffers)(list, 0, 2, misaligned);
        (vt.ia_set_vertex_buffers)(list, 0, u32::MAX, &view);
        // Public 32-slot bound and slot arithmetic overflow are whole-call no-ops.
        (vt.ia_set_vertex_buffers)(list, u32::MAX, 1, &view);
        (vt.ia_set_vertex_buffers)(list, PUBLIC_SLOT_BOUND, 1, &view);
        (vt.ia_set_vertex_buffers)(list, PUBLIC_SLOT_BOUND - 1, 2, &view);
        (vt.ia_set_vertex_buffers)(list, 0, PUBLIC_SLOT_BOUND + 1, above_bound.as_ptr());
        // Zero views is a no-op ignoring pointer and start slot.
        (vt.ia_set_vertex_buffers)(list, 0, 0, std::ptr::null());
        (vt.ia_set_vertex_buffers)(list, 0, 0, &replacement_view);
        (vt.ia_set_vertex_buffers)(list, u32::MAX, 0, std::ptr::null());
    }
    assert_eq!(host.vertex_buffer_calls(), valid_calls);

    // A two-element array whose second view has an unregistered synthetic GPU VA is an
    // all-or-nothing no-op before lock/mutation/host call.
    let unresolved = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: 0x2000_0000,
        size_in_bytes: 64,
        stride_in_bytes: 8,
    };
    let partial_batch = [replacement_view, unresolved];
    unsafe {
        (vt.ia_set_vertex_buffers)(list, 1, 2, partial_batch.as_ptr());
    }
    assert_eq!(host.vertex_buffer_calls(), valid_calls);

    // Switch Graphics -> Compute -> Graphics; invalid calls while Compute is active must not
    // alter the retained slot-0 binding, so replay contains only the prior valid payload.
    bind_dummy_cs_pso(&dev, list);
    unsafe {
        (vt.dispatch)(list, 1, 1, 1);
        (vt.ia_set_vertex_buffers)(list, 0, 1, std::ptr::null());
        (vt.ia_set_vertex_buffers)(list, 0, 2, misaligned);
        (vt.ia_set_vertex_buffers)(list, PUBLIC_SLOT_BOUND, 1, &replacement_view);
        (vt.ia_set_vertex_buffers)(list, PUBLIC_SLOT_BOUND - 1, 2, &replacement_view);
        (vt.ia_set_vertex_buffers)(list, 0, PUBLIC_SLOT_BOUND + 1, above_bound.as_ptr());
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let after_replay = host.vertex_buffer_calls();
    assert_eq!(after_replay.len(), 2);
    assert_eq!(after_replay[1], valid_calls[0]);

    // A valid replacement at the same start slot replaces the retained entry.
    let replacement_mapped = VertexBufferView {
        buffer: buf_id,
        offset: 0,
        stride: 8,
        size: 64,
    };
    unsafe {
        (vt.ia_set_vertex_buffers)(list, 0, 1, &replacement_view);
    }
    let after_replace = host.vertex_buffer_calls();
    assert_eq!(after_replace.len(), 3);
    assert_eq!(after_replace[2], (0, vec![replacement_mapped]));
    bind_dummy_cs_pso(&dev, list);
    unsafe {
        (vt.dispatch)(list, 1, 1, 1);
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let after_replace_replay = host.vertex_buffer_calls();
    assert_eq!(after_replace_replay.len(), 4);
    assert_eq!(after_replace_replay[3], (0, vec![replacement_mapped]));

    // Host content validation (zero stride) still reaches the host and records its error.
    let (allocator2, list2) = create_command_list(&dev);
    let vt2 = cmdlist_vtbl(list2);
    open_host_list(list2);
    let bad_stride = D3D12_VERTEX_BUFFER_VIEW {
        buffer_location: buf_va,
        size_in_bytes: 64,
        stride_in_bytes: 0,
    };
    let before_error = host.vertex_buffer_calls().len();
    unsafe {
        (vt2.ia_set_vertex_buffers)(list2, 0, 1, &bad_stride);
    }
    let after_error = host.vertex_buffer_calls();
    assert_eq!(after_error.len(), before_error + 1);
    assert_eq!(
        after_error[before_error],
        (
            0,
            vec![VertexBufferView {
                buffer: buf_id,
                offset: 0,
                stride: 0,
                size: 64,
            }],
        )
    );
    assert_eq!(unsafe { (vt2.close)(list2) }, E_FAIL);

    // Above the smaller host cap but within the public 32-slot bound: D3D12-valid-shaped calls
    // still resolve, record, and reach the host, preserving the host's OutOfRange error path and
    // Close failure exactly as before local validation was added.
    let (allocator3, list3) = create_command_list(&dev);
    let vt3 = cmdlist_vtbl(list3);
    open_host_list(list3);
    let above_host_cap = vec![view; host_cap as usize + 1];
    let before_cap = host.vertex_buffer_calls().len();
    unsafe {
        // end_slot == 32 (public boundary) is also local-valid and must reach the host.
        (vt3.ia_set_vertex_buffers)(list3, PUBLIC_SLOT_BOUND - 1, 1, &view);
        (vt3.ia_set_vertex_buffers)(list3, host_cap, 1, &view);
        (vt3.ia_set_vertex_buffers)(list3, 0, host_cap + 1, above_host_cap.as_ptr());
    }
    let after_cap = host.vertex_buffer_calls();
    assert_eq!(after_cap.len(), before_cap + 3);
    assert_eq!(after_cap[before_cap], (PUBLIC_SLOT_BOUND - 1, vec![mapped]));
    assert_eq!(after_cap[before_cap + 1], (host_cap, vec![mapped]));
    assert_eq!(
        after_cap[before_cap + 2],
        (0, vec![mapped; host_cap as usize + 1])
    );
    assert_eq!(unsafe { (vt3.close)(list3) }, E_FAIL);

    for ptr in [list3, allocator3, list2, allocator2, list, allocator, buf] {
        assert_eq!(unsafe { com_release(ptr) }, 0);
    }
}

#[test]
fn clear_render_target_view_validates_color_and_handle_state() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let (rtv_heap, rt_tex, rtv_cpu) = create_rtv_fixture(&dev);
    let dsv_heap = create_heap_ok(
        &dev,
        D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        1,
        D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        0,
    );
    let ds_tex = create_texture_resource(
        &dev,
        DXGI_FORMAT_D32_FLOAT,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
    );
    let dsv_cpu = heap_cpu_handle(dsv_heap);
    let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: 4,
        flags: 0,
        mip_slice: 0,
        ..Default::default()
    };
    unsafe {
        ((*dev.vtbl).create_depth_stencil_view)(dev.as_void_ptr(), ds_tex, &dsv_desc, dsv_cpu);
    }
    let rtv_view = rtv_view_at(&dev, rtv_cpu);
    let (allocator, list) = create_command_list(&dev);
    let vt = cmdlist_vtbl(list);

    let color = [0.125f32, 0.25, 0.5, 0.875];
    unsafe {
        (vt.om_set_render_targets)(list, 1, &rtv_cpu, 0, std::ptr::null());
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    assert_eq!(host.render_passes().len(), 1);
    assert_eq!(host.render_pass_end_calls().len(), 0);

    unsafe {
        (vt.clear_render_target_view)(list, rtv_cpu, &color, 0, std::ptr::null());
    }
    assert_eq!(host.clear_calls(), vec![(0, rtv_view)]);
    assert_eq!(host.clear_color_calls(), vec![(rtv_view, color)]);
    assert_eq!(host.render_pass_end_calls().len(), 1);

    // Reopen a pass; a null color pointer with a valid RTV is a whole-call no-op preserving it.
    unsafe {
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    assert_eq!(host.render_passes().len(), 2);
    unsafe {
        (vt.clear_render_target_view)(list, rtv_cpu, std::ptr::null(), 0, std::ptr::null());
    }
    assert_eq!(host.clear_calls().len(), 1);
    assert_eq!(host.clear_color_calls().len(), 1);
    assert_eq!(host.render_pass_end_calls().len(), 1);
    unsafe {
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    assert_eq!(host.render_passes().len(), 2);

    // A misaligned readable four-float color pointer is read with an unaligned read and applies
    // the exact values without panicking.
    let mut guard = [0u64; 4];
    let misaligned_color = unsafe { (guard.as_mut_ptr() as *mut u8).add(1) } as *mut [f32; 4];
    let misaligned_values = [1.5f32, -2.25, 3.75, 0.5];
    unsafe {
        std::ptr::write_unaligned(misaligned_color, misaligned_values);
    }
    assert_ne!((misaligned_color as usize) % align_of::<f32>(), 0);
    unsafe {
        (vt.clear_render_target_view)(list, rtv_cpu, misaligned_color, 0, std::ptr::null());
    }
    assert_eq!(host.clear_calls().len(), 2);
    assert_eq!(
        host.clear_color_calls().last().copied(),
        Some((rtv_view, misaligned_values))
    );
    assert_eq!(host.render_pass_end_calls().len(), 2);

    // Open another pass; stale, wrong-type, and wrong-heap handles with valid or misaligned color
    // pointers are whole-call no-ops preserving the active pass and host log.
    unsafe {
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    assert_eq!(host.render_passes().len(), 3);
    let stale = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: 0x1234_0000_0000,
    };
    unsafe {
        (vt.clear_render_target_view)(list, stale, &color, 0, std::ptr::null());
        (vt.clear_render_target_view)(list, dsv_cpu, &color, 0, std::ptr::null());
        (vt.clear_render_target_view)(list, stale, misaligned_color, 0, std::ptr::null());
        (vt.clear_render_target_view)(list, dsv_cpu, misaligned_color, 0, std::ptr::null());
        (vt.clear_render_target_view)(list, stale, std::ptr::null(), 0, std::ptr::null());
    }
    assert_eq!(host.clear_calls().len(), 2);
    assert_eq!(host.clear_color_calls().len(), 2);
    assert_eq!(host.render_pass_end_calls().len(), 2);
    unsafe {
        (vt.draw_instanced)(list, 1, 1, 0, 0);
    }
    assert_eq!(host.render_passes().len(), 3);

    // A later valid clear still clears the expected view/color and ends the preserved pass.
    let later = [1.0f32, 0.0, 0.5, 1.0];
    unsafe {
        (vt.clear_render_target_view)(list, rtv_cpu, &later, 0, std::ptr::null());
    }
    assert_eq!(host.clear_calls().len(), 3);
    assert_eq!(
        host.clear_color_calls().last().copied(),
        Some((rtv_view, later))
    );
    assert_eq!(host.render_pass_end_calls().len(), 3);

    for ptr in [ds_tex, dsv_heap, rt_tex, rtv_heap, list, allocator] {
        assert_eq!(unsafe { com_release(ptr) }, 0);
    }
}

// ---------------------------------------------------------------------------
// M8T (#172): extended descriptor-heap placement tests (synthetic values only)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct DescWithPlacement {
    desc: D3D12_DESCRIPTOR_HEAP_DESC,
    address: u64,
    size: u64,
}

#[repr(C, align(32))]
struct AlignedPlacementScratch([u8; 256]);

fn desc_with_placement(
    ty: u32,
    count: u32,
    flags: u32,
    node_mask: u32,
    address: u64,
    size: u64,
) -> DescWithPlacement {
    DescWithPlacement {
        desc: D3D12_DESCRIPTOR_HEAP_DESC {
            ty,
            num_descriptors: count,
            flags,
            node_mask,
        },
        address,
        size,
    }
}

fn create_heap_with_placement(
    dev: &ComPtr<ID3D12Device>,
    desc: &DescWithPlacement,
    riid: &GUID,
) -> (HRESULT, *mut c_void) {
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_descriptor_heap)(
            dev.as_void_ptr(),
            &desc.desc as *const D3D12_DESCRIPTOR_HEAP_DESC,
            riid,
            &mut out,
        )
    };
    (hr, out)
}

#[test]
fn plain_extension_zero_gap_mismatch_remain_host_owned_and_capability_never_probes() {
    assert_eq!(std::mem::size_of::<DescWithPlacement>(), 32);
    assert_eq!(std::mem::offset_of!(DescWithPlacement, desc), 0);
    assert_eq!(std::mem::offset_of!(DescWithPlacement, address), 16);
    assert_eq!(std::mem::offset_of!(DescWithPlacement, size), 24);

    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let mut scratch = Box::new(AlignedPlacementScratch([0x5Au8; 256]));
    let address = scratch.0.as_mut_ptr() as u64;
    assert_eq!(address % DESCRIPTOR_HANDLE_INCREMENT as u64, 0);
    let count = 4u32;
    let required = u64::from(count) * DESCRIPTOR_HANDLE_INCREMENT as u64;
    let extensions = [
        (0u64, 0u64),
        (address, 0u64),
        (0u64, required),
        (address, required - 32),
        (address, required + 32),
        (address, 1),
    ];
    for (ext_address, ext_size) in extensions {
        let desc = desc_with_placement(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            count,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            1,
            ext_address,
            ext_size,
        );
        let (hr, heap) = create_heap_with_placement(&dev, &desc, &IID_ID3D12DESCRIPTOR_HEAP);
        assert_eq!(hr, S_OK, "ext=({ext_address:#x}, {ext_size:#x})");
        assert!(!heap.is_null());
        assert_eq!(heap_desc(heap), desc.desc);
        let cpu = heap_cpu_handle(heap);
        assert_ne!(cpu.ptr, 0);
        assert_eq!(cpu.ptr % DESCRIPTOR_HANDLE_INCREMENT, 0);
        assert_ne!(cpu.ptr as u64, address);
        let resolved = dev
            .state
            .descriptors
            .resolve_cpu_handle(cpu)
            .expect("unplaced base resolves");
        assert_eq!(resolved.slot, 0);
        assert_eq!(resolved.entry.cpu_base(), cpu.ptr);
        assert_ne!(resolved.entry.cpu_base(), address as usize);
        assert_eq!(unsafe { com_release(heap) }, 0);
        assert!(dev.state.descriptors.resolve_cpu_handle(cpu).is_none());
    }
    assert_eq!(host.created_heaps().len(), extensions.len());
    assert!(host.destroyed_heaps().is_empty());
    assert!(scratch.0.iter().all(|&byte| byte == 0x5A));

    // Capability probe with a valid-looking extension never probes, creates, or registers.
    let created_before = host.created_heaps().len();
    let destroyed_before = host.destroyed_heaps().len();
    let capability = desc_with_placement(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        count,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        1,
        address,
        required,
    );
    let hr = unsafe {
        ((*dev.vtbl).create_descriptor_heap)(
            dev.as_void_ptr(),
            &capability.desc as *const D3D12_DESCRIPTOR_HEAP_DESC,
            &IID_ID3D12DESCRIPTOR_HEAP,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(hr, S_FALSE);
    assert_eq!(host.created_heaps().len(), created_before);
    assert_eq!(host.destroyed_heaps().len(), destroyed_before);
    assert!(
        dev.state
            .descriptors
            .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: address as usize
            })
            .is_none()
    );

    // Invalid descriptor capability probe with a valid-looking extension returns validation
    // error before probing and makes no host call.
    let bad = desc_with_placement(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        0,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        1,
        address,
        0,
    );
    let hr = unsafe {
        ((*dev.vtbl).create_descriptor_heap)(
            dev.as_void_ptr(),
            &bad.desc as *const D3D12_DESCRIPTOR_HEAP_DESC,
            &IID_ID3D12DESCRIPTOR_HEAP,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(hr, E_INVALIDARG);
    assert_eq!(host.created_heaps().len(), created_before);
    assert_eq!(host.destroyed_heaps().len(), destroyed_before);
    assert!(scratch.0.iter().all(|&byte| byte == 0x5A));
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
#[test]
fn non_windows_valid_looking_extension_is_ignored_unplaced() {
    let host = Arc::new(RecordingHost::new());
    let dev = make_device(&host);
    let mut scratch = Box::new(AlignedPlacementScratch([0xA5u8; 256]));
    let address = scratch.0.as_mut_ptr() as u64;
    assert_eq!(address % DESCRIPTOR_HANDLE_INCREMENT as u64, 0);
    let count = 4u32;
    let required = u64::from(count) * DESCRIPTOR_HANDLE_INCREMENT as u64;
    let desc = desc_with_placement(
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        count,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        1,
        address,
        required,
    );
    let (hr, heap) = create_heap_with_placement(&dev, &desc, &IID_ID3D12DESCRIPTOR_HEAP);
    assert_eq!(hr, S_OK);
    assert!(!heap.is_null());
    let cpu = heap_cpu_handle(heap);
    assert_ne!(cpu.ptr, 0);
    assert_eq!(cpu.ptr % DESCRIPTOR_HANDLE_INCREMENT, 0);
    assert_ne!(cpu.ptr as u64, address);
    let resolved = dev
        .state
        .descriptors
        .resolve_cpu_handle(cpu)
        .expect("unplaced base resolves");
    assert_eq!(resolved.entry.cpu_base(), cpu.ptr);
    assert_eq!(host.created_heaps().len(), 1);
    assert!(host.destroyed_heaps().is_empty());
    assert_eq!(unsafe { com_release(heap) }, 0);
    assert!(host.destroyed_heaps().is_empty());
    drop(resolved);
    drop(dev);
    assert_eq!(host.destroyed_heaps().len(), 1);
    assert!(scratch.0.iter().all(|&byte| byte == 0xA5));
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod windows_placed_tests {
    use super::*;

    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READONLY: u32 = 0x02;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_EXECUTE_READ: u32 = 0x20;
    const PAGE_GUARD: u32 = 0x100;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(
            address: *mut c_void,
            size: usize,
            allocation_type: u32,
            protect: u32,
        ) -> *mut c_void;
        fn VirtualProtect(
            address: *mut c_void,
            size: usize,
            new_protect: u32,
            old_protect: *mut u32,
        ) -> i32;
        fn VirtualFree(address: *mut c_void, size: usize, free_type: u32) -> i32;
    }

    struct VirtualPages {
        ptr: *mut c_void,
        size: usize,
    }

    impl VirtualPages {
        fn new(size: usize) -> Self {
            let size = (size.max(1) + 4095) & !4095;
            // SAFETY: Public VirtualAlloc creates private committed RW pages.
            let ptr = unsafe {
                VirtualAlloc(
                    std::ptr::null_mut(),
                    size,
                    MEM_COMMIT_RESERVE,
                    PAGE_READWRITE,
                )
            };
            assert!(!ptr.is_null(), "VirtualAlloc failed");
            Self { ptr, size }
        }

        fn base(&self) -> usize {
            self.ptr as usize
        }

        fn byte_len(&self) -> usize {
            self.size
        }

        fn protect(&self, protect: u32) {
            self.protect_range(0, self.size, protect);
        }

        fn protect_range(&self, offset: usize, len: usize, protect: u32) {
            let mut old = 0u32;
            // SAFETY: Range lies inside this live allocation.
            let ok = unsafe {
                VirtualProtect(
                    (self.base() + offset) as *mut c_void,
                    len,
                    protect,
                    &mut old,
                )
            };
            assert_ne!(ok, 0, "VirtualProtect({protect:#x}) failed");
        }
    }

    impl Drop for VirtualPages {
        fn drop(&mut self) {
            let mut old = 0u32;
            // SAFETY: Restore protection then release the live allocation.
            unsafe {
                VirtualProtect(self.ptr, self.size, PAGE_READWRITE, &mut old);
                VirtualFree(self.ptr, 0, MEM_RELEASE);
            }
        }
    }

    const PATTERN_XOR: u64 = 0xA5A5_5A5A_1234_5678;

    fn pattern_word(index: usize) -> u64 {
        (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ PATTERN_XOR
    }

    fn fill_pattern(pages: &VirtualPages, len: usize) {
        assert_eq!(len % 8, 0);
        assert!(len <= pages.byte_len());
        // SAFETY: `pages` is a live committed RW allocation of at least `len` bytes.
        let words = unsafe { std::slice::from_raw_parts_mut(pages.ptr as *mut u64, len / 8) };
        for (index, word) in words.iter_mut().enumerate() {
            *word = pattern_word(index);
        }
    }

    fn assert_pattern(pages: &VirtualPages, len: usize) {
        assert_eq!(len % 8, 0);
        assert!(len <= pages.byte_len());
        // SAFETY: Test owns the live committed pages and only reads synthetic bytes.
        let words = unsafe { std::slice::from_raw_parts(pages.ptr as *const u64, len / 8) };
        for (index, word) in words.iter().enumerate() {
            assert_eq!(*word, pattern_word(index), "pattern word {index}");
        }
    }

    fn placed_desc(
        ty: u32,
        count: u32,
        flags: u32,
        node_mask: u32,
        pages: &VirtualPages,
    ) -> DescWithPlacement {
        let required = count as usize * DESCRIPTOR_HANDLE_INCREMENT;
        assert!(required <= pages.byte_len());
        desc_with_placement(
            ty,
            count,
            flags,
            node_mask,
            pages.base() as u64,
            required as u64,
        )
    }

    fn create_placed_heap_ok(
        dev: &ComPtr<ID3D12Device>,
        pages: &VirtualPages,
        ty: u32,
        count: u32,
        flags: u32,
        node_mask: u32,
    ) -> *mut c_void {
        let desc = placed_desc(ty, count, flags, node_mask, pages);
        let (hr, heap) = create_heap_with_placement(dev, &desc, &IID_ID3D12DESCRIPTOR_HEAP);
        assert_eq!(hr, S_OK, "placed create failed for type {ty}");
        assert!(!heap.is_null());
        assert_eq!(heap_cpu_handle(heap).ptr, pages.base());
        assert_eq!(heap_desc(heap), desc.desc);
        heap
    }

    #[test]
    fn page_protection_boundaries_and_placement_rejection() {
        let host = Arc::new(RecordingHost::new());
        let dev = make_device(&host);

        // Descriptor in the final 16 bytes of a committed page with an unreadable/guard
        // following page remains unplaced through both capability probe and real creation.
        for protect in [PAGE_NOACCESS, PAGE_READWRITE | PAGE_GUARD] {
            let pages = VirtualPages::new(2 * 4096);
            let desc_addr = pages.base() + 4096 - 16;
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 4,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            };
            // SAFETY: First page is RW and the descriptor fits in its final 16 bytes.
            unsafe {
                std::ptr::write(desc_addr as *mut D3D12_DESCRIPTOR_HEAP_DESC, desc);
            }
            pages.protect_range(4096, 4096, protect);
            let before_created = host.created_heaps().len();
            let before_destroyed = host.destroyed_heaps().len();
            let hr = unsafe {
                ((*dev.vtbl).create_descriptor_heap)(
                    dev.as_void_ptr(),
                    desc_addr as *const D3D12_DESCRIPTOR_HEAP_DESC,
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    std::ptr::null_mut(),
                )
            };
            assert_eq!(hr, S_FALSE);
            assert_eq!(host.created_heaps().len(), before_created);
            let mut out: *mut c_void = std::ptr::null_mut();
            let hr = unsafe {
                ((*dev.vtbl).create_descriptor_heap)(
                    dev.as_void_ptr(),
                    desc_addr as *const D3D12_DESCRIPTOR_HEAP_DESC,
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    &mut out,
                )
            };
            assert_eq!(hr, S_OK);
            assert!(!out.is_null());
            assert_eq!(host.created_heaps().len(), before_created + 1);
            assert_eq!(host.destroyed_heaps().len(), before_destroyed);
            assert_eq!(heap_desc(out), desc);
            let cpu = heap_cpu_handle(out);
            assert_ne!(cpu.ptr, 0);
            assert_eq!(cpu.ptr % DESCRIPTOR_HANDLE_INCREMENT, 0);
            let resolved = dev
                .state
                .descriptors
                .resolve_cpu_handle(cpu)
                .expect("unplaced base resolves");
            assert_eq!(resolved.entry.cpu_base(), cpu.ptr);
            assert_eq!(unsafe { com_release(out) }, 0);
            assert_eq!(host.destroyed_heaps().len(), before_destroyed);
            assert!(dev.state.descriptors.resolve_cpu_handle(cpu).is_none());
        }

        // Explicit placement ranges on non-writable/guard/unreadable pages reject before host.
        let before_created = host.created_heaps().len();
        let before_destroyed = host.destroyed_heaps().len();
        let count = 4u32;
        for protect in [
            PAGE_NOACCESS,
            PAGE_READONLY,
            PAGE_READWRITE | PAGE_GUARD,
            PAGE_EXECUTE_READ,
        ] {
            let pages = VirtualPages::new(4096);
            fill_pattern(&pages, 128);
            pages.protect(protect);
            let desc = placed_desc(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                count,
                D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                0,
                &pages,
            );
            let (hr, out) = create_heap_with_placement(&dev, &desc, &IID_ID3D12DESCRIPTOR_HEAP);
            assert_eq!(hr, E_INVALIDARG, "protect={protect:#x}");
            assert!(out.is_null());
            assert_eq!(host.created_heaps().len(), before_created);
            assert_eq!(host.destroyed_heaps().len(), before_destroyed);
            assert!(
                dev.state
                    .descriptors
                    .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pages.base() })
                    .is_none()
            );
        }

        // Misaligned writable placement address rejects with E_INVALIDARG and untouched bytes.
        let pages = VirtualPages::new(4096);
        fill_pattern(&pages, 256);
        let required = u64::from(count) * DESCRIPTOR_HANDLE_INCREMENT as u64;
        let misaligned = desc_with_placement(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            count,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            0,
            (pages.base() + 16) as u64,
            required,
        );
        let (hr, out) = create_heap_with_placement(&dev, &misaligned, &IID_ID3D12DESCRIPTOR_HEAP);
        assert_eq!(hr, E_INVALIDARG);
        assert!(out.is_null());
        assert_eq!(host.created_heaps().len(), before_created);
        assert_pattern(&pages, 256);
    }

    #[test]
    fn placed_observed_large_heap_handle_geometry_gpu_arithmetic_and_cleanup() {
        let host = Arc::new(RecordingHost::without_descriptor_slot_storage());
        let dev = make_device(&host);
        let count = OBSERVED_LARGE_HEAP_DESCRIPTORS;
        let required = count as usize * DESCRIPTOR_HANDLE_INCREMENT;
        assert_eq!(required, 0x260_0000);
        let pages = VirtualPages::new(required);
        let address = pages.base() as u64;
        assert_eq!(address % DESCRIPTOR_HANDLE_INCREMENT as u64, 0);
        fill_pattern(&pages, required);
        let desc = desc_with_placement(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            count,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            1,
            address,
            required as u64,
        );
        let (hr, heap) = create_heap_with_placement(&dev, &desc, &IID_ID3D12DESCRIPTOR_HEAP);
        assert_eq!(hr, S_OK);
        assert!(!heap.is_null());
        assert_eq!(heap_desc(heap), desc.desc);

        let created = host.created_heaps();
        assert_eq!(created.len(), 1);
        assert_eq!(created[0].kind, DescriptorKind::ShaderResourceView);
        assert_eq!(created[0].count, count);
        assert!(created[0].shader_visible);

        let cpu = heap_cpu_handle(heap);
        assert_eq!(cpu.ptr as u64, address);
        assert_eq!(cpu.ptr % DESCRIPTOR_HANDLE_INCREMENT, 0);
        let gpu = heap_gpu_handle(heap);
        assert_ne!(gpu.ptr, 0);

        let dev_ref = &*dev;
        let base = dev_ref
            .state
            .descriptors
            .resolve_cpu_handle(cpu)
            .expect("placed base resolves");
        assert_eq!(base.slot, 0);
        let last_slot = (count - 1) as usize;
        let last_cpu = cpu_at(cpu, last_slot);
        let last = dev_ref
            .state
            .descriptors
            .resolve_cpu_handle(last_cpu)
            .expect("placed last slot resolves");
        assert_eq!(last.heap_id, base.heap_id);
        assert_eq!(last.slot, count - 1);
        assert!(
            dev_ref
                .state
                .descriptors
                .resolve_cpu_handle(cpu_at(cpu, count as usize))
                .is_none()
        );
        assert!(
            dev_ref
                .state
                .descriptors
                .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + 1 })
                .is_none()
        );
        assert!(
            dev_ref
                .state
                .descriptors
                .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu.ptr - DESCRIPTOR_HANDLE_INCREMENT
                })
                .is_none()
        );
        assert!(
            dev_ref
                .state
                .descriptors
                .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: 0x2222_0000_0000
                })
                .is_none()
        );

        assert_eq!(decode_gpu_handle(gpu), Some((base.heap_id, 0)));
        let last_gpu = gpu_at(gpu, last_slot);
        assert_eq!(decode_gpu_handle(last_gpu), Some((base.heap_id, count - 1)));
        assert_eq!(decode_gpu_handle(gpu_at(gpu, 3)), Some((base.heap_id, 3)));
        let delta = last_cpu.ptr - cpu.ptr;
        let gpu_from_delta = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: gpu.ptr + delta as u64,
        };
        assert_eq!(
            decode_gpu_handle(gpu_from_delta),
            Some((base.heap_id, count - 1))
        );
        assert_eq!(
            decode_gpu_handle(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu.ptr + 1 }),
            None
        );
        assert_pattern(&pages, required);

        assert_eq!(unsafe { com_release(heap) }, 0);
        assert!(host.destroyed_heaps().is_empty());
        assert!(dev_ref.state.descriptors.resolve_cpu_handle(cpu).is_none());
        assert!(
            dev_ref
                .state
                .descriptors
                .resolve_cpu_handle(last_cpu)
                .is_none()
        );
        drop((base, last));
        drop(dev);
        assert_eq!(host.destroyed_heaps().len(), 1);
        assert_pattern(&pages, required);
    }

    #[test]
    fn placed_heaps_view_writes_all_types_and_invalid_handles_noop() {
        let host = Arc::new(RecordingHost::new());
        let dev = make_device(&host);
        let cbv_pages = VirtualPages::new(4 * DESCRIPTOR_HANDLE_INCREMENT);
        let sampler_pages = VirtualPages::new(2 * DESCRIPTOR_HANDLE_INCREMENT);
        let rtv_pages = VirtualPages::new(2 * DESCRIPTOR_HANDLE_INCREMENT);
        let dsv_pages = VirtualPages::new(2 * DESCRIPTOR_HANDLE_INCREMENT);
        let staging_pages = VirtualPages::new(4 * DESCRIPTOR_HANDLE_INCREMENT);
        for (pages, len) in [
            (&cbv_pages, 4 * DESCRIPTOR_HANDLE_INCREMENT),
            (&sampler_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
            (&rtv_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
            (&dsv_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
            (&staging_pages, 4 * DESCRIPTOR_HANDLE_INCREMENT),
        ] {
            fill_pattern(pages, len);
        }

        let cbv_heap = create_placed_heap_ok(
            &dev,
            &cbv_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            4,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            1,
        );
        let sampler_heap = create_placed_heap_ok(
            &dev,
            &sampler_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            2,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            0,
        );
        let rtv_heap = create_placed_heap_ok(
            &dev,
            &rtv_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            2,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            0,
        );
        let dsv_heap = create_placed_heap_ok(
            &dev,
            &dsv_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            2,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            0,
        );
        let staging = create_placed_heap_ok(
            &dev,
            &staging_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            4,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            0,
        );
        let created = host.created_heaps();
        assert_eq!(created.len(), 3);
        assert_eq!(created[0].kind, DescriptorKind::ShaderResourceView);
        assert_eq!(created[0].count, 4);
        assert!(created[0].shader_visible);
        assert_eq!(created[1].kind, DescriptorKind::Sampler);
        assert_eq!(created[1].count, 2);
        assert!(created[1].shader_visible);
        assert_eq!(created[2].kind, DescriptorKind::ShaderResourceView);
        assert_eq!(created[2].count, 4);
        assert!(!created[2].shader_visible);

        let cbv_cpu = heap_cpu_handle(cbv_heap);
        let sampler_cpu = heap_cpu_handle(sampler_heap);
        let rtv_cpu = heap_cpu_handle(rtv_heap);
        let dsv_cpu = heap_cpu_handle(dsv_heap);
        let staging_cpu = heap_cpu_handle(staging);
        assert_eq!(cbv_cpu.ptr, cbv_pages.base());
        assert_eq!(sampler_cpu.ptr, sampler_pages.base());
        assert_eq!(rtv_cpu.ptr, rtv_pages.base());
        assert_eq!(dsv_cpu.ptr, dsv_pages.base());
        assert_eq!(staging_cpu.ptr, staging_pages.base());
        assert_ne!(heap_gpu_handle(cbv_heap).ptr, 0);
        assert_ne!(heap_gpu_handle(sampler_heap).ptr, 0);
        assert_eq!(heap_gpu_handle(rtv_heap).ptr, 0);
        assert_eq!(heap_gpu_handle(dsv_heap).ptr, 0);
        assert_eq!(heap_gpu_handle(staging).ptr, 0);

        let cbv_entry = dev
            .state
            .descriptors
            .resolve_cpu_handle(cbv_cpu)
            .expect("cbv placed base")
            .entry;
        let sampler_entry = dev
            .state
            .descriptors
            .resolve_cpu_handle(sampler_cpu)
            .expect("sampler placed base")
            .entry;
        let rtv_entry = dev
            .state
            .descriptors
            .resolve_cpu_handle(rtv_cpu)
            .expect("rtv placed base")
            .entry;
        let dsv_entry = dev
            .state
            .descriptors
            .resolve_cpu_handle(dsv_cpu)
            .expect("dsv placed base")
            .entry;
        let cbv_host = cbv_entry.host_heap_id().expect("cbv host heap");
        let sampler_host = sampler_entry.host_heap_id().expect("sampler host heap");

        // CBV writes at first and last placed slots.
        let cbv_view = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            buffer_location: 0x1000_0000,
            size_in_bytes: 256,
        };
        create_cbv(&dev, &cbv_view, cpu_at(cbv_cpu, 0));
        create_cbv(&dev, &cbv_view, cpu_at(cbv_cpu, 3));
        let writes = host.write_calls();
        assert_eq!(writes.len(), 2);
        assert_eq!(writes[0].0, cbv_host);
        assert_eq!(writes[0].1, 0);
        assert_eq!(writes[1].1, 3);
        assert_eq!(host.flush_calls().len(), 2);
        assert!(matches!(
            cbv_entry.slots.read().unwrap()[0],
            CpuDescriptorSlot::Shader(Descriptor::Buffer(_))
        ));
        assert!(matches!(
            cbv_entry.slots.read().unwrap()[3],
            CpuDescriptorSlot::Shader(Descriptor::Buffer(_))
        ));
        assert_pattern(&cbv_pages, 4 * DESCRIPTOR_HANDLE_INCREMENT);

        // Buffer SRV/UAV writes at placed slots.
        let buf = create_buffer_resource(&dev, 1024, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: 1,
            shader_4_component_mapping: 0x1688,
            first_element_or_mip: 0,
            num_elements_or_mips: 16,
            structure_byte_stride: 0,
        };
        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: 1,
            first_element_or_mip: 0,
            num_elements_or_plane: 4,
            structure_byte_stride: 0,
        };
        unsafe {
            ((*dev.vtbl).create_shader_resource_view)(
                dev.as_void_ptr(),
                buf,
                &srv_desc,
                cpu_at(cbv_cpu, 1),
            );
            ((*dev.vtbl).create_unordered_access_view)(
                dev.as_void_ptr(),
                buf,
                std::ptr::null_mut(),
                &uav_desc,
                cpu_at(cbv_cpu, 2),
            );
        }
        let writes = host.write_calls();
        assert_eq!(writes.len(), 4);
        assert_eq!(writes[2].1, 1);
        assert_eq!(writes[3].1, 2);
        assert!(matches!(
            cbv_entry.slots.read().unwrap()[1],
            CpuDescriptorSlot::Shader(Descriptor::Buffer(_))
        ));
        assert!(matches!(
            cbv_entry.slots.read().unwrap()[2],
            CpuDescriptorSlot::Shader(Descriptor::Buffer(_))
        ));
        assert_pattern(&cbv_pages, 4 * DESCRIPTOR_HANDLE_INCREMENT);

        // Sampler and Sampler2 writes at first and last placed sampler slots.
        let sampler = D3D12_SAMPLER_DESC::default();
        let sampler2 = D3D12_SAMPLER_DESC2::default();
        create_sampler(&dev, &sampler, cpu_at(sampler_cpu, 0));
        create_sampler2(&dev, &sampler2, cpu_at(sampler_cpu, 1));
        let writes = host.write_calls();
        assert_eq!(writes.len(), 6);
        assert_eq!(writes[4].0, sampler_host);
        assert_eq!(writes[4].1, 0);
        assert_eq!(writes[5].0, sampler_host);
        assert_eq!(writes[5].1, 1);
        assert!(matches!(
            sampler_entry.slots.read().unwrap()[0],
            CpuDescriptorSlot::Shader(Descriptor::Sampler(_))
        ));
        assert!(matches!(
            sampler_entry.slots.read().unwrap()[1],
            CpuDescriptorSlot::Shader(Descriptor::Sampler(_))
        ));
        assert_pattern(&sampler_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT);

        // RTV views at first/last slots plus overwrite destroying the old view once.
        let rt_tex = create_texture_resource(
            &dev,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: 4,
            mip_slice: 0,
            plane_slice: 0,
        };
        unsafe {
            ((*dev.vtbl).create_render_target_view)(dev.as_void_ptr(), rt_tex, &rtv_desc, rtv_cpu);
            ((*dev.vtbl).create_render_target_view)(
                dev.as_void_ptr(),
                rt_tex,
                &rtv_desc,
                cpu_at(rtv_cpu, 1),
            );
        }
        let old_rtv_view = match rtv_entry.slots.read().unwrap()[0] {
            CpuDescriptorSlot::Rtv { view, .. } => view,
            ref other => panic!("expected placed Rtv, got {other:?}"),
        };
        assert!(matches!(
            rtv_entry.slots.read().unwrap()[1],
            CpuDescriptorSlot::Rtv { .. }
        ));
        unsafe {
            ((*dev.vtbl).create_render_target_view)(dev.as_void_ptr(), rt_tex, &rtv_desc, rtv_cpu);
        }
        let new_rtv_view = match rtv_entry.slots.read().unwrap()[0] {
            CpuDescriptorSlot::Rtv { view, .. } => view,
            ref other => panic!("expected placed Rtv, got {other:?}"),
        };
        assert_ne!(new_rtv_view, old_rtv_view);
        assert_eq!(
            host.view_destroy_calls()
                .iter()
                .filter(|&&view| view == old_rtv_view)
                .count(),
            0
        );
        assert_eq!(dev.state.deferred_view_reaper.pending_count(), 1);
        assert_pattern(&rtv_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT);

        // DSV view at last placed slot.
        let ds_tex = create_texture_resource(
            &dev,
            DXGI_FORMAT_D32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        );
        let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: 4,
            flags: 0,
            mip_slice: 0,
            ..Default::default()
        };
        unsafe {
            ((*dev.vtbl).create_depth_stencil_view)(
                dev.as_void_ptr(),
                ds_tex,
                &dsv_desc,
                cpu_at(dsv_cpu, 1),
            );
        }
        assert!(matches!(
            dsv_entry.slots.read().unwrap()[1],
            CpuDescriptorSlot::Dsv { .. }
        ));
        assert_pattern(&dsv_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT);

        // Wrong-type/out-of-range/misaligned/forged/null handles are whole-call no-ops.
        let writes_before = host.write_calls().len();
        let views_before = host.view_create_calls().len();
        let destroys_before = host.view_destroy_calls().len();
        create_cbv(&dev, &cbv_view, sampler_cpu);
        create_cbv(&dev, &cbv_view, cpu_at(cbv_cpu, 4));
        create_cbv(
            &dev,
            &cbv_view,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cbv_cpu.ptr + 1,
            },
        );
        create_cbv(
            &dev,
            &cbv_view,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: 0x2222_0000_0000,
            },
        );
        create_sampler(&dev, &sampler, cbv_cpu);
        create_sampler(&dev, &sampler, cpu_at(sampler_cpu, 2));
        create_sampler2(&dev, &sampler2, cbv_cpu);
        unsafe {
            ((*dev.vtbl).create_render_target_view)(dev.as_void_ptr(), rt_tex, &rtv_desc, cbv_cpu);
            ((*dev.vtbl).create_depth_stencil_view)(dev.as_void_ptr(), ds_tex, &dsv_desc, rtv_cpu);
        }
        assert_eq!(host.write_calls().len(), writes_before);
        assert_eq!(host.view_create_calls().len(), views_before);
        assert_eq!(host.view_destroy_calls().len(), destroys_before);
        assert!(matches!(
            cbv_entry.slots.read().unwrap()[0],
            CpuDescriptorSlot::Shader(Descriptor::Buffer(_))
        ));
        assert!(matches!(
            sampler_entry.slots.read().unwrap()[0],
            CpuDescriptorSlot::Shader(Descriptor::Sampler(_))
        ));
        assert_pattern(&cbv_pages, 4 * DESCRIPTOR_HANDLE_INCREMENT);
        assert_pattern(&sampler_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT);
        assert_pattern(&rtv_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT);
        assert_pattern(&dsv_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT);
        assert_pattern(&staging_pages, 4 * DESCRIPTOR_HANDLE_INCREMENT);

        assert_eq!(unsafe { com_release(buf) }, 0);
        assert_eq!(unsafe { com_release(rt_tex) }, 0);
        assert_eq!(unsafe { com_release(ds_tex) }, 0);
        assert_eq!(unsafe { com_release(cbv_heap) }, 0);
        assert_eq!(unsafe { com_release(sampler_heap) }, 0);
        assert_eq!(unsafe { com_release(rtv_heap) }, 0);
        assert_eq!(unsafe { com_release(dsv_heap) }, 0);
        assert_eq!(unsafe { com_release(staging) }, 0);
        assert!(host.destroyed_heaps().is_empty());
        for handle in [cbv_cpu, sampler_cpu, rtv_cpu, dsv_cpu, staging_cpu] {
            assert!(dev.state.descriptors.resolve_cpu_handle(handle).is_none());
        }
        drop((cbv_entry, sampler_entry, rtv_entry, dsv_entry));
        drop(dev);
        assert_eq!(host.destroyed_heaps().len(), 3);
        let mut destroyed_views = host.view_destroy_calls();
        assert_eq!(
            destroyed_views
                .iter()
                .filter(|&&view| view == old_rtv_view)
                .count(),
            1
        );
        destroyed_views.sort();
        let mut unique_views = destroyed_views.clone();
        unique_views.dedup();
        assert_eq!(unique_views.len(), destroyed_views.len());
        assert_eq!(destroyed_views.len(), host.view_create_calls().len());
        assert_pattern(&cbv_pages, 4 * DESCRIPTOR_HANDLE_INCREMENT);
        assert_pattern(&sampler_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT);
        assert_pattern(&rtv_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT);
        assert_pattern(&dsv_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT);
        assert_pattern(&staging_pages, 4 * DESCRIPTOR_HANDLE_INCREMENT);
    }

    #[test]
    fn placed_heaps_copy_descriptors_host_and_rtv_dsv_paths() {
        let host = Arc::new(RecordingHost::new());
        let dev = make_device(&host);
        let s_pages = VirtualPages::new(4 * DESCRIPTOR_HANDLE_INCREMENT);
        let v_pages = VirtualPages::new(4 * DESCRIPTOR_HANDLE_INCREMENT);
        let ss_pages = VirtualPages::new(2 * DESCRIPTOR_HANDLE_INCREMENT);
        let sv_pages = VirtualPages::new(2 * DESCRIPTOR_HANDLE_INCREMENT);
        let rs_pages = VirtualPages::new(2 * DESCRIPTOR_HANDLE_INCREMENT);
        let rd_pages = VirtualPages::new(2 * DESCRIPTOR_HANDLE_INCREMENT);
        let ds_pages = VirtualPages::new(2 * DESCRIPTOR_HANDLE_INCREMENT);
        let dd_pages = VirtualPages::new(2 * DESCRIPTOR_HANDLE_INCREMENT);
        for (pages, len) in [
            (&s_pages, 4 * DESCRIPTOR_HANDLE_INCREMENT),
            (&v_pages, 4 * DESCRIPTOR_HANDLE_INCREMENT),
            (&ss_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
            (&sv_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
            (&rs_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
            (&rd_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
            (&ds_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
            (&dd_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
        ] {
            fill_pattern(pages, len);
        }

        let s_heap = create_placed_heap_ok(
            &dev,
            &s_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            4,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            0,
        );
        let v_heap = create_placed_heap_ok(
            &dev,
            &v_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            4,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            0,
        );
        let ss_heap = create_placed_heap_ok(
            &dev,
            &ss_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            2,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            0,
        );
        let sv_heap = create_placed_heap_ok(
            &dev,
            &sv_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            2,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            0,
        );
        let rs_heap = create_placed_heap_ok(
            &dev,
            &rs_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            2,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            0,
        );
        let rd_heap = create_placed_heap_ok(
            &dev,
            &rd_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            2,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            0,
        );
        let ds_heap = create_placed_heap_ok(
            &dev,
            &ds_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            2,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            0,
        );
        let dd_heap = create_placed_heap_ok(
            &dev,
            &dd_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            2,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            0,
        );
        assert_eq!(host.created_heaps().len(), 4);

        let s_cpu = heap_cpu_handle(s_heap);
        let v_cpu = heap_cpu_handle(v_heap);
        let ss_cpu = heap_cpu_handle(ss_heap);
        let sv_cpu = heap_cpu_handle(sv_heap);
        let rs_cpu = heap_cpu_handle(rs_heap);
        let rd_cpu = heap_cpu_handle(rd_heap);
        let ds_cpu = heap_cpu_handle(ds_heap);
        let dd_cpu = heap_cpu_handle(dd_heap);
        let s_entry = dev
            .state
            .descriptors
            .resolve_cpu_handle(s_cpu)
            .unwrap()
            .entry;
        let v_entry = dev
            .state
            .descriptors
            .resolve_cpu_handle(v_cpu)
            .unwrap()
            .entry;
        let ss_entry = dev
            .state
            .descriptors
            .resolve_cpu_handle(ss_cpu)
            .unwrap()
            .entry;
        let sv_entry = dev
            .state
            .descriptors
            .resolve_cpu_handle(sv_cpu)
            .unwrap()
            .entry;
        let rd_entry = dev
            .state
            .descriptors
            .resolve_cpu_handle(rd_cpu)
            .unwrap()
            .entry;
        let rs_entry = dev
            .state
            .descriptors
            .resolve_cpu_handle(rs_cpu)
            .unwrap()
            .entry;
        let dd_entry = dev
            .state
            .descriptors
            .resolve_cpu_handle(dd_cpu)
            .unwrap()
            .entry;
        let ds_entry = dev
            .state
            .descriptors
            .resolve_cpu_handle(ds_cpu)
            .unwrap()
            .entry;

        for slot in 0..4 {
            create_cbv(
                &dev,
                &D3D12_CONSTANT_BUFFER_VIEW_DESC {
                    buffer_location: 0x1000_0000 + (slot as u64) * 0x100,
                    size_in_bytes: 256,
                },
                cpu_at(s_cpu, slot),
            );
        }
        create_sampler(&dev, &D3D12_SAMPLER_DESC::default(), cpu_at(ss_cpu, 0));
        create_sampler(&dev, &D3D12_SAMPLER_DESC::default(), cpu_at(ss_cpu, 1));
        host.clear_write_calls();

        // CopyDescriptorsSimple: placed staging -> placed shader-visible.
        host.clear_copy_calls();
        host.clear_flush_calls();
        unsafe {
            ((*dev.vtbl).copy_descriptors_simple)(
                dev.as_void_ptr(),
                2,
                cpu_at(v_cpu, 2),
                cpu_at(s_cpu, 1),
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        let copies = host.copy_calls();
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0][0].dst.first, 2);
        assert_eq!(copies[0][0].dst.count, 2);
        assert_eq!(copies[0][0].src.first, 1);
        let flushes = host.flush_calls();
        assert_eq!(flushes.len(), 1);
        assert_eq!(flushes[0].first, 2);
        assert_eq!(flushes[0].count, 2);
        assert_eq!(
            v_entry.slots.read().unwrap()[2],
            s_entry.slots.read().unwrap()[1]
        );
        assert_eq!(
            v_entry.slots.read().unwrap()[3],
            s_entry.slots.read().unwrap()[2]
        );
        assert!(matches!(
            v_entry.slots.read().unwrap()[2],
            CpuDescriptorSlot::Shader(Descriptor::Buffer(_))
        ));
        let visible_host = v_entry.host_heap_id().expect("visible placed host heap");
        assert!(host.host_descriptor(visible_host, 2).is_some());
        assert!(host.host_heap_flushes(visible_host) >= 1);

        // Multi-range CopyDescriptors across placed CBV heaps.
        host.clear_copy_calls();
        host.clear_flush_calls();
        let dst_starts = [cpu_at(v_cpu, 0), cpu_at(v_cpu, 3)];
        let dst_sizes = [1u32, 1u32];
        let src_starts = [cpu_at(s_cpu, 0), cpu_at(s_cpu, 3)];
        let src_sizes = [1u32, 1u32];
        unsafe {
            ((*dev.vtbl).copy_descriptors)(
                dev.as_void_ptr(),
                2,
                dst_starts.as_ptr() as *const c_void,
                dst_sizes.as_ptr(),
                2,
                src_starts.as_ptr() as *const c_void,
                src_sizes.as_ptr(),
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        let copies = host.copy_calls();
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0].len(), 2);
        assert_eq!(host.flush_calls().len(), 2);
        assert_eq!(
            v_entry.slots.read().unwrap()[0],
            s_entry.slots.read().unwrap()[0]
        );
        assert_eq!(
            v_entry.slots.read().unwrap()[3],
            s_entry.slots.read().unwrap()[3]
        );

        // Placed sampler copy.
        host.clear_copy_calls();
        host.clear_flush_calls();
        unsafe {
            ((*dev.vtbl).copy_descriptors_simple)(
                dev.as_void_ptr(),
                2,
                sv_cpu,
                ss_cpu,
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            );
        }
        let copies = host.copy_calls();
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0][0].dst.count, 2);
        assert_eq!(copies[0][0].src.count, 2);
        assert_eq!(host.flush_calls().len(), 1);
        assert_eq!(
            sv_entry.slots.read().unwrap()[0],
            ss_entry.slots.read().unwrap()[0]
        );
        assert_eq!(
            sv_entry.slots.read().unwrap()[1],
            ss_entry.slots.read().unwrap()[1]
        );

        // RTV copy paths on placed heaps: simple and multi-range.
        let rt_tex = create_texture_resource(
            &dev,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: 4,
            mip_slice: 0,
            plane_slice: 0,
        };
        unsafe {
            for slot in 0..2 {
                ((*dev.vtbl).create_render_target_view)(
                    dev.as_void_ptr(),
                    rt_tex,
                    &rtv_desc,
                    cpu_at(rs_cpu, slot),
                );
                ((*dev.vtbl).create_render_target_view)(
                    dev.as_void_ptr(),
                    rt_tex,
                    &rtv_desc,
                    cpu_at(rd_cpu, slot),
                );
            }
        }
        let rs_views: Vec<TextureViewId> = (0..2)
            .map(|slot| match rs_entry.slots.read().unwrap()[slot] {
                CpuDescriptorSlot::Rtv { view, .. } => view,
                ref other => panic!("expected placed Rtv, got {other:?}"),
            })
            .collect();
        let old_rd_views: Vec<TextureViewId> = (0..2)
            .map(|slot| match rd_entry.slots.read().unwrap()[slot] {
                CpuDescriptorSlot::Rtv { view, .. } => view,
                ref other => panic!("expected placed Rtv, got {other:?}"),
            })
            .collect();
        let destroys_before = host.view_destroy_calls().len();
        unsafe {
            ((*dev.vtbl).copy_descriptors_simple)(
                dev.as_void_ptr(),
                1,
                rd_cpu,
                cpu_at(rs_cpu, 1),
                D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            );
        }
        let rd_slot0 = match rd_entry.slots.read().unwrap()[0] {
            CpuDescriptorSlot::Rtv { view, .. } => view,
            ref other => panic!("expected placed Rtv, got {other:?}"),
        };
        assert_ne!(rd_slot0, old_rd_views[0]);
        assert_ne!(rd_slot0, rs_views[1]);
        assert_eq!(host.view_destroy_calls().len(), destroys_before);
        let multi_dst_starts = [rd_cpu, cpu_at(rd_cpu, 1)];
        let multi_src_starts = [rs_cpu, cpu_at(rs_cpu, 1)];
        unsafe {
            ((*dev.vtbl).copy_descriptors)(
                dev.as_void_ptr(),
                2,
                multi_dst_starts.as_ptr() as *const c_void,
                std::ptr::null(),
                2,
                multi_src_starts.as_ptr() as *const c_void,
                std::ptr::null(),
                D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            );
        }
        let rd_slots = rd_entry.slots.read().unwrap().clone();
        let rd_new0 = match rd_slots[0] {
            CpuDescriptorSlot::Rtv { view, .. } => view,
            ref other => panic!("expected placed Rtv, got {other:?}"),
        };
        let rd_new1 = match rd_slots[1] {
            CpuDescriptorSlot::Rtv { view, .. } => view,
            ref other => panic!("expected placed Rtv, got {other:?}"),
        };
        assert_ne!(rd_new0, rd_slot0);
        assert_ne!(rd_new1, old_rd_views[1]);
        assert_ne!(rd_new0, rd_new1);
        assert_ne!(rd_new0, rs_views[0]);
        assert_ne!(rd_new0, rs_views[1]);
        assert_eq!(host.view_destroy_calls().len(), destroys_before);

        // DSV copy paths on placed heaps: simple and multi-range.
        let ds_tex = create_texture_resource(
            &dev,
            DXGI_FORMAT_D32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        );
        let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: 4,
            flags: 0,
            mip_slice: 0,
            ..Default::default()
        };
        unsafe {
            for slot in 0..2 {
                ((*dev.vtbl).create_depth_stencil_view)(
                    dev.as_void_ptr(),
                    ds_tex,
                    &dsv_desc,
                    cpu_at(ds_cpu, slot),
                );
                ((*dev.vtbl).create_depth_stencil_view)(
                    dev.as_void_ptr(),
                    ds_tex,
                    &dsv_desc,
                    cpu_at(dd_cpu, slot),
                );
            }
        }
        let ds_views: Vec<TextureViewId> = (0..2)
            .map(|slot| match ds_entry.slots.read().unwrap()[slot] {
                CpuDescriptorSlot::Dsv { view, .. } => view,
                ref other => panic!("expected placed Dsv, got {other:?}"),
            })
            .collect();
        let old_dd_views: Vec<TextureViewId> = (0..2)
            .map(|slot| match dd_entry.slots.read().unwrap()[slot] {
                CpuDescriptorSlot::Dsv { view, .. } => view,
                ref other => panic!("expected placed Dsv, got {other:?}"),
            })
            .collect();
        let destroys_before = host.view_destroy_calls().len();
        unsafe {
            ((*dev.vtbl).copy_descriptors_simple)(
                dev.as_void_ptr(),
                1,
                dd_cpu,
                cpu_at(ds_cpu, 1),
                D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            );
        }
        let dd_slot0 = match dd_entry.slots.read().unwrap()[0] {
            CpuDescriptorSlot::Dsv { view, .. } => view,
            ref other => panic!("expected placed Dsv, got {other:?}"),
        };
        assert_ne!(dd_slot0, old_dd_views[0]);
        assert_ne!(dd_slot0, ds_views[1]);
        let ds_multi_dst_starts = [dd_cpu, cpu_at(dd_cpu, 1)];
        let ds_multi_src_starts = [ds_cpu, cpu_at(ds_cpu, 1)];
        unsafe {
            ((*dev.vtbl).copy_descriptors)(
                dev.as_void_ptr(),
                2,
                ds_multi_dst_starts.as_ptr() as *const c_void,
                std::ptr::null(),
                2,
                ds_multi_src_starts.as_ptr() as *const c_void,
                std::ptr::null(),
                D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            );
        }
        let dd_slots = dd_entry.slots.read().unwrap().clone();
        let dd_new0 = match dd_slots[0] {
            CpuDescriptorSlot::Dsv { view, .. } => view,
            ref other => panic!("expected placed Dsv, got {other:?}"),
        };
        let dd_new1 = match dd_slots[1] {
            CpuDescriptorSlot::Dsv { view, .. } => view,
            ref other => panic!("expected placed Dsv, got {other:?}"),
        };
        assert_ne!(dd_new0, dd_slot0);
        assert_ne!(dd_new1, old_dd_views[1]);
        assert_ne!(dd_new0, dd_new1);
        assert_ne!(dd_new0, ds_views[0]);
        assert_eq!(host.view_destroy_calls().len(), destroys_before);

        for pages_len in [
            (&s_pages, 4 * DESCRIPTOR_HANDLE_INCREMENT),
            (&v_pages, 4 * DESCRIPTOR_HANDLE_INCREMENT),
            (&ss_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
            (&sv_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
            (&rs_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
            (&rd_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
            (&ds_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
            (&dd_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
        ] {
            assert_pattern(pages_len.0, pages_len.1);
        }
        assert_eq!(unsafe { com_release(rt_tex) }, 0);
        assert_eq!(unsafe { com_release(ds_tex) }, 0);
        for heap in [
            s_heap, v_heap, ss_heap, sv_heap, rs_heap, rd_heap, ds_heap, dd_heap,
        ] {
            assert_eq!(unsafe { com_release(heap) }, 0);
        }
        assert_eq!(host.destroyed_heaps().len(), 0); // 4 retired, drained on drop(dev)
        drop((
            s_entry, v_entry, ss_entry, sv_entry, rd_entry, rs_entry, dd_entry, ds_entry,
        ));
        drop(dev);
        assert_eq!(host.destroyed_heaps().len(), 4);
        let mut destroyed_views = host.view_destroy_calls();
        for expected in [
            old_rd_views[0],
            old_rd_views[1],
            rd_slot0,
            old_dd_views[0],
            old_dd_views[1],
            dd_slot0,
        ] {
            assert_eq!(
                destroyed_views.iter().filter(|&&v| v == expected).count(),
                1
            );
        }
        destroyed_views.sort();
        let mut unique = destroyed_views.clone();
        unique.dedup();
        assert_eq!(unique.len(), destroyed_views.len());
        assert_eq!(destroyed_views.len(), host.view_create_calls().len());
    }

    #[test]
    fn placed_heaps_command_list_root_set_and_render_target_consumers() {
        let host = Arc::new(RecordingHost::new());
        let dev = make_device(&host);
        let srv_pages = VirtualPages::new(4 * DESCRIPTOR_HANDLE_INCREMENT);
        let sampler_pages = VirtualPages::new(2 * DESCRIPTOR_HANDLE_INCREMENT);
        let staging_pages = VirtualPages::new(2 * DESCRIPTOR_HANDLE_INCREMENT);
        let rtv_a_pages = VirtualPages::new(3 * DESCRIPTOR_HANDLE_INCREMENT);
        let rtv_b_pages = VirtualPages::new(DESCRIPTOR_HANDLE_INCREMENT);
        let dsv_pages = VirtualPages::new(DESCRIPTOR_HANDLE_INCREMENT);
        for (pages, len) in [
            (&srv_pages, 4 * DESCRIPTOR_HANDLE_INCREMENT),
            (&sampler_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
            (&staging_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
            (&rtv_a_pages, 3 * DESCRIPTOR_HANDLE_INCREMENT),
            (&rtv_b_pages, DESCRIPTOR_HANDLE_INCREMENT),
            (&dsv_pages, DESCRIPTOR_HANDLE_INCREMENT),
        ] {
            fill_pattern(pages, len);
        }

        let srv_heap = create_placed_heap_ok(
            &dev,
            &srv_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            4,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            0,
        );
        let sampler_heap = create_placed_heap_ok(
            &dev,
            &sampler_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            2,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            0,
        );
        let staging_heap = create_placed_heap_ok(
            &dev,
            &staging_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            2,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            0,
        );
        let rtv_a_heap = create_placed_heap_ok(
            &dev,
            &rtv_a_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            3,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            0,
        );
        let rtv_b_heap = create_placed_heap_ok(
            &dev,
            &rtv_b_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            1,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            0,
        );
        let dsv_heap = create_placed_heap_ok(
            &dev,
            &dsv_pages,
            D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            1,
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            0,
        );
        assert_eq!(host.created_heaps().len(), 3);

        let srv_cpu = heap_cpu_handle(srv_heap);
        let sampler_cpu = heap_cpu_handle(sampler_heap);
        let staging_cpu = heap_cpu_handle(staging_heap);
        let rtv_a_cpu = heap_cpu_handle(rtv_a_heap);
        let rtv_b_cpu = heap_cpu_handle(rtv_b_heap);
        let dsv_cpu = heap_cpu_handle(dsv_heap);
        let srv_gpu = heap_gpu_handle(srv_heap);
        assert_ne!(srv_gpu.ptr, 0);
        assert_ne!(heap_gpu_handle(sampler_heap).ptr, 0);
        assert_eq!(heap_gpu_handle(staging_heap).ptr, 0);
        assert_eq!(heap_gpu_handle(rtv_a_heap).ptr, 0);
        assert_eq!(heap_gpu_handle(rtv_b_heap).ptr, 0);
        assert_eq!(heap_gpu_handle(dsv_heap).ptr, 0);

        let srv_id = dev
            .state
            .descriptors
            .resolve_cpu_handle(srv_cpu)
            .unwrap()
            .heap_id;
        let sampler_id = dev
            .state
            .descriptors
            .resolve_cpu_handle(sampler_cpu)
            .unwrap()
            .heap_id;
        let staging_id = dev
            .state
            .descriptors
            .resolve_cpu_handle(staging_cpu)
            .unwrap()
            .heap_id;
        let rtv_a_id = dev
            .state
            .descriptors
            .resolve_cpu_handle(rtv_a_cpu)
            .unwrap()
            .heap_id;
        let srv_base = decode_gpu_handle(srv_gpu).unwrap();
        assert_eq!(srv_base.0, srv_id);
        assert_eq!(srv_base.1, 0);

        let rs = create_test_root_signature(&dev, 2);
        let (allocator, list) = create_command_list(&dev);
        set_attachmentless_viewport(list);
        let vt = cmdlist_vtbl(list);
        unsafe {
            (vt.set_graphics_root_signature)(list, rs);
            (vt.set_graphics_root_descriptor_table)(list, 0, gpu_at(srv_gpu, 1));
        }
        assert!(host.table_calls().is_empty());
        unsafe {
            (vt.draw_instanced)(list, 1, 1, 0, 0);
        }
        let calls = host.table_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, 0);
        assert_eq!(
            calls[0].1,
            vec![DescriptorRange::new(host_heap_id(srv_heap), 1, 2)]
        );
        let before_calls = host.table_calls().len();
        unsafe {
            (vt.set_graphics_root_descriptor_table)(
                list,
                0,
                D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: srv_gpu.ptr + 1,
                },
            );
            (vt.set_graphics_root_descriptor_table)(list, 0, gpu_at(srv_gpu, 3));
            (vt.set_graphics_root_descriptor_table)(
                list,
                0,
                encode_gpu_handle(srv_id.wrapping_add(1000), 0),
            );
            (vt.set_graphics_root_descriptor_table)(list, 0, encode_gpu_handle(staging_id, 0));
            (vt.set_graphics_root_descriptor_table)(list, 0, encode_gpu_handle(rtv_a_id, 0));
            (vt.set_graphics_root_descriptor_table)(list, 0, encode_gpu_handle(sampler_id, 0));
            (vt.set_graphics_root_descriptor_table)(list, 1, gpu_at(srv_gpu, 0));
        }
        assert_eq!(host.table_calls().len(), before_calls);

        let mut valid_heaps = [srv_heap, sampler_heap];
        unsafe {
            (vt.set_descriptor_heaps)(list, 2, valid_heaps.as_mut_ptr());
        }
        let binds = host.descriptor_heap_bind_calls();
        assert_eq!(binds.len(), 1);
        assert_eq!(
            binds[0],
            vec![host_heap_id(srv_heap), host_heap_id(sampler_heap)]
        );
        let stale_heap = 0x1000usize as *mut c_void;
        let mut invalid_heaps = [
            [srv_heap, rtv_a_heap],
            [srv_heap, dsv_heap],
            [staging_heap, sampler_heap],
            [srv_heap, srv_heap],
            [stale_heap, sampler_heap],
        ];
        for heaps in invalid_heaps.iter_mut() {
            unsafe {
                (vt.set_descriptor_heaps)(list, 2, heaps.as_mut_ptr());
            }
        }
        assert_eq!(host.descriptor_heap_bind_calls().len(), 1);
        let mut single_heap = [srv_heap];
        unsafe {
            (vt.set_descriptor_heaps)(list, 3, single_heap.as_mut_ptr());
        }
        assert_eq!(host.descriptor_heap_bind_calls().len(), 1);
        let mut mixed_heaps = [sampler_heap, srv_heap];
        unsafe {
            (vt.set_descriptor_heaps)(list, 2, mixed_heaps.as_mut_ptr());
        }
        let binds = host.descriptor_heap_bind_calls();
        assert_eq!(binds.len(), 2);
        assert_eq!(
            binds[1],
            vec![host_heap_id(sampler_heap), host_heap_id(srv_heap)]
        );
        unsafe {
            (vt.set_descriptor_heaps)(list, 0, std::ptr::null());
        }
        let binds = host.descriptor_heap_bind_calls();
        assert_eq!(binds.len(), 3);
        assert!(binds[2].is_empty());

        let rt_tex = create_texture_resource(
            &dev,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let ds_tex = create_texture_resource(
            &dev,
            DXGI_FORMAT_D32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        );
        let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: 4,
            mip_slice: 0,
            plane_slice: 0,
        };
        let dsv_desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: 4,
            flags: 0,
            mip_slice: 0,
            ..Default::default()
        };
        unsafe {
            ((*dev.vtbl).create_render_target_view)(
                dev.as_void_ptr(),
                rt_tex,
                &rtv_desc,
                rtv_a_cpu,
            );
            ((*dev.vtbl).create_render_target_view)(
                dev.as_void_ptr(),
                rt_tex,
                &rtv_desc,
                cpu_at(rtv_a_cpu, 1),
            );
            ((*dev.vtbl).create_render_target_view)(
                dev.as_void_ptr(),
                rt_tex,
                &rtv_desc,
                rtv_b_cpu,
            );
            ((*dev.vtbl).create_depth_stencil_view)(dev.as_void_ptr(), ds_tex, &dsv_desc, dsv_cpu);
        }
        let rtv_a_view0 = rtv_view_at(&dev, rtv_a_cpu);
        let rtv_a_view1 = rtv_view_at(&dev, cpu_at(rtv_a_cpu, 1));
        let rtv_b_view = rtv_view_at(&dev, rtv_b_cpu);
        let dsv_view = dsv_view_at(&dev, dsv_cpu);
        let rtv_a_slot1 = cpu_at(rtv_a_cpu, 1);
        let color = [0.25f32, 0.5, 0.75, 1.0];
        let stale = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: 0x1234_0000_0000,
        };
        unsafe {
            (vt.om_set_render_targets)(list, 1, &rtv_a_slot1, 1, &dsv_cpu);
            (vt.draw_instanced)(list, 1, 1, 0, 0);
        }
        let passes = host.render_passes();
        // Pass 0 was the attachment-less pass from the earlier root-table draw; pass 1 is RTV+DSV.
        assert_eq!(passes.len(), 2);
        assert_eq!(passes[0], (vec![], None));
        assert_eq!(passes[1], (vec![rtv_a_view1], Some(dsv_view)));
        unsafe {
            (vt.clear_render_target_view)(list, rtv_a_slot1, &color, 0, std::ptr::null());
        }
        assert_eq!(host.clear_calls().len(), 1);
        let handles = [rtv_a_slot1, rtv_b_cpu];
        unsafe {
            (vt.om_set_render_targets)(list, 2, handles.as_ptr(), 0, std::ptr::null());
            (vt.draw_instanced)(list, 1, 1, 0, 0);
        }
        let passes = host.render_passes();
        assert_eq!(passes.len(), 3);
        assert_eq!(passes[2], (vec![rtv_a_view1, rtv_b_view], None));
        unsafe {
            (vt.clear_depth_stencil_view)(list, dsv_cpu, 1, 1.0, 0, 0, std::ptr::null());
        }
        assert_eq!(host.clear_calls().len(), 2);
        let clears_before_invalid = host.clear_calls().len();
        let passes_before_invalid = host.render_passes().len();
        let wrong_rtv = [dsv_cpu];
        unsafe {
            (vt.clear_render_target_view)(list, stale, &color, 0, std::ptr::null());
            (vt.clear_render_target_view)(list, dsv_cpu, &color, 0, std::ptr::null());
            (vt.clear_depth_stencil_view)(list, rtv_a_slot1, 0, 0.0, 0, 0, std::ptr::null());
            (vt.clear_depth_stencil_view)(list, stale, 0, 0.0, 0, 0, std::ptr::null());
            (vt.om_set_render_targets)(list, 1, &wrong_rtv[0], 1, &wrong_rtv[0]);
            (vt.om_set_render_targets)(list, 9, &rtv_a_slot1, 1, std::ptr::null());
        }
        assert_eq!(host.clear_calls().len(), clears_before_invalid);
        assert_eq!(host.render_passes().len(), passes_before_invalid);
        // Valid single-slot array across placed heaps still opens a render pass.
        let single_array = [rtv_a_cpu];
        unsafe {
            (vt.om_set_render_targets)(list, 1, single_array.as_ptr(), 0, std::ptr::null());
            (vt.draw_instanced)(list, 1, 1, 0, 0);
        }
        let passes = host.render_passes();
        assert_eq!(passes.len(), passes_before_invalid + 1);
        assert_eq!(passes.last().unwrap(), &(vec![rtv_a_view0], None));

        for (pages, len) in [
            (&srv_pages, 4 * DESCRIPTOR_HANDLE_INCREMENT),
            (&sampler_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
            (&staging_pages, 2 * DESCRIPTOR_HANDLE_INCREMENT),
            (&rtv_a_pages, 3 * DESCRIPTOR_HANDLE_INCREMENT),
            (&rtv_b_pages, DESCRIPTOR_HANDLE_INCREMENT),
            (&dsv_pages, DESCRIPTOR_HANDLE_INCREMENT),
        ] {
            assert_pattern(pages, len);
        }
        for ptr in [
            rt_tex,
            ds_tex,
            srv_heap,
            sampler_heap,
            staging_heap,
            rtv_a_heap,
            rtv_b_heap,
            dsv_heap,
            rs,
            list,
            allocator,
        ] {
            assert_eq!(unsafe { com_release(ptr) }, 0);
        }
        assert_eq!(host.destroyed_heaps().len(), 0); // 3 retired, drained on drop(dev)
        drop(dev);
        assert_eq!(host.destroyed_heaps().len(), 3);
        let mut destroyed_views = host.view_destroy_calls();
        destroyed_views.sort();
        let mut unique = destroyed_views.clone();
        unique.dedup();
        assert_eq!(unique.len(), destroyed_views.len());
        assert_eq!(destroyed_views.len(), host.view_create_calls().len());
    }

    #[test]
    fn placed_validation_overlaps_failures_qi_aba_and_drop_cleanup() {
        let host = Arc::new(RecordingHost::new());
        let dev = make_device(&host);
        let pages = VirtualPages::new(4096);
        fill_pattern(&pages, 1024);
        let base = pages.base();
        let count = 4u32;
        let required = u64::from(count) * DESCRIPTOR_HANDLE_INCREMENT as u64; // 128

        let first_desc = desc_with_placement(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            count,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            1,
            (base + 128) as u64,
            required,
        );
        let (hr, first) = create_heap_with_placement(&dev, &first_desc, &IID_ID3D12DESCRIPTOR_HEAP);
        assert_eq!(hr, S_OK);
        assert!(!first.is_null());
        assert_eq!(host.created_heaps().len(), 1);
        assert!(host.destroyed_heaps().is_empty());
        let first_cpu = heap_cpu_handle(first);
        assert_eq!(first_cpu.ptr, base + 128);
        let first_id = dev
            .state
            .descriptors
            .resolve_cpu_handle(first_cpu)
            .unwrap()
            .heap_id;
        // QI/refcount behavior on a placed heap is unchanged.
        let mut qi_unknown: *mut c_void = std::ptr::null_mut();
        assert_eq!(com_qi(first, &IID_IUNKNOWN, &mut qi_unknown), S_OK);
        assert_eq!(qi_unknown, first);
        assert_eq!(heap_ref_count(first), 2);
        assert_eq!(unsafe { com_release(qi_unknown) }, 1);

        // Duplicate/partial overlaps reject E_INVALIDARG before host creation.
        let created_before = host.created_heaps().len();
        for address in [base + 128, base + 64, base + 160] {
            let desc = desc_with_placement(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                count,
                D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                0,
                address as u64,
                required,
            );
            let (hr, out) = create_heap_with_placement(&dev, &desc, &IID_ID3D12DESCRIPTOR_HEAP);
            assert_eq!(hr, E_INVALIDARG);
            assert!(out.is_null());
        }
        assert_eq!(host.created_heaps().len(), created_before);
        assert!(host.destroyed_heaps().is_empty());

        // Adjacent non-overlapping ranges are allowed.
        let lower_desc = desc_with_placement(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            2,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            0,
            (base + 64) as u64,
            64,
        );
        let upper_desc = desc_with_placement(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            2,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            0,
            (base + 256) as u64,
            64,
        );
        let (hr, lower) = create_heap_with_placement(&dev, &lower_desc, &IID_ID3D12DESCRIPTOR_HEAP);
        assert_eq!(hr, S_OK);
        assert_eq!(heap_cpu_handle(lower).ptr, base + 64);
        let (hr, upper) = create_heap_with_placement(&dev, &upper_desc, &IID_ID3D12DESCRIPTOR_HEAP);
        assert_eq!(hr, S_OK);
        assert_eq!(heap_cpu_handle(upper).ptr, base + 256);

        // Overlap with a live host-owned heap's CPU range rejects before host creation.
        let owned = create_heap_ok(
            &dev,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            2,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            0,
        );
        let owned_cpu = heap_cpu_handle(owned);
        let owned_desc = desc_with_placement(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            2,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            0,
            owned_cpu.ptr as u64,
            64,
        );
        let created_before = host.created_heaps().len();
        let (hr, out) = create_heap_with_placement(&dev, &owned_desc, &IID_ID3D12DESCRIPTOR_HEAP);
        assert_eq!(hr, E_INVALIDARG);
        assert!(out.is_null());
        assert_eq!(host.created_heaps().len(), created_before);
        assert!(host.destroyed_heaps().is_empty());

        // Host creation failures on a valid placement map and leave no registration.
        let fail_addr = base + 384;
        let fail_desc = desc_with_placement(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            count,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            0,
            fail_addr as u64,
            required,
        );
        let created_before = host.created_heaps().len();
        host.set_fail_create_heap(Some(GpuError::OutOfMemory));
        let (hr, out) = create_heap_with_placement(&dev, &fail_desc, &IID_ID3D12DESCRIPTOR_HEAP);
        assert_eq!(hr, E_OUTOFMEMORY);
        assert!(out.is_null());
        assert_eq!(host.created_heaps().len(), created_before + 1);
        assert!(host.destroyed_heaps().is_empty());
        host.set_fail_create_heap(Some(GpuError::Unsupported("synthetic host failure")));
        let (hr, out) = create_heap_with_placement(&dev, &fail_desc, &IID_ID3D12DESCRIPTOR_HEAP);
        assert_eq!(hr, E_FAIL);
        assert!(out.is_null());
        assert_eq!(host.created_heaps().len(), created_before + 2);
        assert!(host.destroyed_heaps().is_empty());
        host.set_fail_create_heap(None);
        let (hr, healthy) =
            create_heap_with_placement(&dev, &fail_desc, &IID_ID3D12DESCRIPTOR_HEAP);
        assert_eq!(hr, S_OK);
        assert!(!healthy.is_null());
        assert_eq!(heap_cpu_handle(healthy).ptr, fail_addr);
        assert_eq!(host.created_heaps().len(), created_before + 3);

        // Bogus riid QI failure drops the placed heap, destroys its host heap once, and
        // releases the placement range without touching guest memory.
        let qi_addr = base + 512;
        let qi_desc = desc_with_placement(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            2,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            0,
            qi_addr as u64,
            64,
        );
        let bogus = GUID::new(0x0123_4567, 0x89ab, 0xcdef, [1, 2, 3, 4, 5, 6, 7, 8]);
        let destroyed_before = host.destroyed_heaps().len();
        let (hr, out) = create_heap_with_placement(&dev, &qi_desc, &bogus);
        assert_eq!(hr, E_NOINTERFACE);
        assert!(out.is_null());
        assert_eq!(host.destroyed_heaps().len(), destroyed_before);
        assert!(
            dev.state
                .descriptors
                .resolve_cpu_handle(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: qi_addr })
                .is_none()
        );
        let (hr, qi_ok) = create_heap_with_placement(&dev, &qi_desc, &IID_ID3D12DESCRIPTOR_HEAP);
        assert_eq!(hr, S_OK);
        assert!(!qi_ok.is_null());
        assert_eq!(heap_cpu_handle(qi_ok).ptr, qi_addr);

        // Drop unregisters the placement range; reusing the address aliases per documented ABA.
        let old_handle = cpu_at(first_cpu, 1);
        assert_eq!(unsafe { com_release(first) }, 0);
        assert!(
            dev.state
                .descriptors
                .resolve_cpu_handle(old_handle)
                .is_none()
        );
        let reused_desc = desc_with_placement(
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            count,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            0,
            (base + 128) as u64,
            required,
        );
        let (hr, reused) =
            create_heap_with_placement(&dev, &reused_desc, &IID_ID3D12DESCRIPTOR_HEAP);
        assert_eq!(hr, S_OK);
        assert!(!reused.is_null());
        let aliased = dev
            .state
            .descriptors
            .resolve_cpu_handle(old_handle)
            .expect("reused placement address aliases the new heap");
        assert_eq!(aliased.slot, 1);
        assert_ne!(aliased.heap_id, first_id);
        assert_eq!(unsafe { com_release(reused) }, 0);
        assert!(
            dev.state
                .descriptors
                .resolve_cpu_handle(old_handle)
                .is_none()
        );

        let created_total = host.created_heaps().len();
        assert_eq!(created_total, 10);
        for heap in [healthy, qi_ok, upper, lower, owned] {
            assert_eq!(unsafe { com_release(heap) }, 0);
        }
        // Two recorded create attempts failed in the host and never owned a heap.
        assert!(host.destroyed_heaps().is_empty());
        drop(aliased);
        drop(dev);
        assert_eq!(host.destroyed_heaps().len(), created_total - 2);
        assert_pattern(&pages, 1024);
    }
}

#[test]
fn xbox_va_to_bda_all_six_paths_and_fail_closed() {
    use nyxia_d3d12::com::IID_ID3D12DEVICE11;
    use nyxia_d3d12::trace::guid_to_bytes;
    use nyxia_d3d12::xbox_device::XboxDeviceExtensionFn;
    use nyxia_d3d12::{D3D12RuntimeContext, FrameSink, win64_d3d12_xbox_create_device};

    const GUEST_VA: u64 = 0x0000_0400_0000_0000;
    const UNMAPPED_GUEST_VA: u64 = 0x0000_0500_0000_0000;
    const HOST_BDA: u64 = 0x0000_0002_0000_0000;
    const BUF_SIZE: u64 = 4096;

    let host = Arc::new(RecordingHost::new());
    host.set_bda_override(Some(HOST_BDA));
    let ctx = D3D12RuntimeContext::new(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::new(FrameSink::new()),
        None,
    );
    let _guard = ctx.enter();
    let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dp: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(std::ptr::null_mut(), std::ptr::null(), &riid, &mut dp)
        },
        S_OK
    );
    assert!(!dp.is_null());
    let dev = unsafe { &*(dp as *const ID3D12Device) };
    let dvt = unsafe { &*dev.vtbl };
    let dev_vtbl_raw = unsafe { *(dp as *const *const usize) };

    let read_slot = |heap: *mut c_void, slot: usize| -> CpuDescriptorSlot {
        let obj = unsafe { &*(heap as *const ID3D12DescriptorHeap) };
        obj.state.entry.slots.read().expect("slots lock")[slot]
    };
    let heap_cpu_start = |heap: *mut c_void| -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let obj = unsafe { &*(heap as *const ID3D12DescriptorHeap) };
        unsafe { ((*obj.vtbl).get_cpu_handle)(heap) }
    };
    let make_cmdlist = || -> (*mut c_void, *mut c_void) {
        let mut allocator: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_command_allocator)(
                    dp,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &IID_ID3D12COMMAND_ALLOCATOR,
                    &mut allocator,
                )
            },
            S_OK
        );
        let gfx_pso = dummy_gfx_pso(&(Arc::clone(&host) as Arc<dyn HostGpu>));
        let mut list: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_command_list)(
                    dp,
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    allocator,
                    gfx_pso.as_void_ptr(),
                    &IID_ID3D12GRAPHICS_COMMAND_LIST,
                    &mut list,
                )
            },
            S_OK
        );
        (allocator, list)
    };

    // Create a placed buffer on Xbox (slot 133: CreatePlacedResourceX) at GUEST_VA.
    let res_desc = D3D12_RESOURCE_DESC::buffer(BUF_SIZE, D3D12_RESOURCE_FLAG_NONE);
    let slot133: XboxDeviceExtensionFn =
        unsafe { transmute::<usize, XboxDeviceExtensionFn>(*dev_vtbl_raw.add(133)) };
    let mut placed_res: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        slot133(
            dp,
            GUEST_VA as usize,
            std::ptr::from_ref(&res_desc) as usize,
            D3D12_BARRIER_LAYOUT_UNDEFINED as usize,
            0,
            std::ptr::from_ref(&IID_ID3D12RESOURCE) as usize,
            std::ptr::from_mut(&mut placed_res) as usize,
            0,
            0,
            0,
            0,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!placed_res.is_null());
    // Confirm the placed resource stores guest VA while the host reports HOST_BDA.
    let placed_obj = unsafe { &*(placed_res as *const ID3D12Resource) };
    assert_eq!(placed_obj.state.inner.gpu_address, GUEST_VA);
    let ResourceHandle::Buffer(placed_buf_id) = placed_obj.state.inner.handle else {
        panic!("expected placed buffer handle");
    };
    assert_eq!(host.buffer_address(placed_buf_id).unwrap(), HOST_BDA);

    // Direct helper edge-case checks: unregistered, zero BDA, host error, overflow.
    assert_eq!(
        dev.state
            .buffer_addrs
            .resolve_host_address(&*host, GUEST_VA + 64),
        Some((HOST_BDA + 64, BUF_SIZE - 64))
    );
    assert_eq!(
        dev.state
            .buffer_addrs
            .resolve_host_address(&*host, UNMAPPED_GUEST_VA),
        None
    );
    host.set_bda_override(Some(0));
    assert_eq!(
        dev.state
            .buffer_addrs
            .resolve_host_address(&*host, GUEST_VA),
        None
    );
    host.set_bda_error(Some(GpuError::DeviceLost));
    assert_eq!(
        dev.state
            .buffer_addrs
            .resolve_host_address(&*host, GUEST_VA),
        None
    );
    host.set_bda_error(None);
    host.set_bda_override(Some(u64::MAX - 8));
    let overflow_reg = BufferAddressRegistry::default();
    overflow_reg.insert(GUEST_VA, 64, placed_buf_id);
    assert_eq!(
        overflow_reg.resolve_host_address(&*host, GUEST_VA + 16),
        None
    );
    host.set_bda_override(Some(HOST_BDA));

    let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 16,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    let mut heap: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_descriptor_heap)(dp, &heap_desc, &IID_ID3D12DESCRIPTOR_HEAP, &mut heap)
        },
        S_OK
    );
    let cpu0 = heap_cpu_start(heap);
    host.clear_write_calls();

    // (1) CreateConstantBufferView: translates GUEST_VA + 64 -> HOST_BDA + 64 and clamps size.
    let cbv_desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: GUEST_VA + 64,
        size_in_bytes: 256,
    };
    unsafe { (dvt.create_constant_buffer_view)(dp, &cbv_desc, cpu_at(cpu0, 0)) };
    assert_eq!(
        read_slot(heap, 0),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::structured(
            HOST_BDA + 64,
            256,
            16
        )))
    );
    let cbv_clamp = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: GUEST_VA + BUF_SIZE - 32,
        size_in_bytes: 256,
    };
    unsafe { (dvt.create_constant_buffer_view)(dp, &cbv_clamp, cpu_at(cpu0, 1)) };
    assert_eq!(
        read_slot(heap, 1),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::structured(
            HOST_BDA + BUF_SIZE - 32,
            32,
            16
        )))
    );

    // (2) CreateShaderResourceView on placed ID3D12Resource: emits HOST_BDA + 16 (not GUEST_VA).
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: 0x1688,
        first_element_or_mip: 4,
        num_elements_or_mips: 16,
        structure_byte_stride: 0,
    };
    unsafe {
        (dvt.create_shader_resource_view)(dp, placed_res, &srv_desc, cpu_at(cpu0, 2));
    }
    assert_eq!(
        read_slot(heap, 2),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(HOST_BDA + 16, 64)))
    );

    // (3) CreateUnorderedAccessView on placed ID3D12Resource: emits HOST_BDA + 32 (not GUEST_VA).
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 8,
        num_elements_or_plane: 12,
        structure_byte_stride: 0,
    };
    unsafe {
        (dvt.create_unordered_access_view)(
            dp,
            placed_res,
            std::ptr::null_mut(),
            &uav_desc,
            cpu_at(cpu0, 3),
        );
    }
    assert_eq!(
        read_slot(heap, 3),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(HOST_BDA + 32, 48)))
    );

    // (4) CreateShaderResourceViewX (slot 70): translates GUEST_VA + 16 -> HOST_BDA + 16 and clamps.
    type Slot70Fn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const c_void,
            u64,
            *const c_void,
            usize,
            *const c_void,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    );
    let slot70: Slot70Fn = unsafe { transmute::<usize, Slot70Fn>(*dev_vtbl_raw.add(70)) };
    let srv_x = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        first_element_or_mip: 4,
        num_elements_or_mips: 16,
        flags: D3D12_BUFFER_SRV_FLAG_RAW,
        gpu_virtual_address: GUEST_VA,
        ..Default::default()
    };
    let hr = unsafe {
        slot70(
            dp,
            std::ptr::from_ref(&res_desc).cast(),
            std::ptr::from_ref(&srv_x) as u64,
            cpu_at(cpu0, 4).ptr as *const c_void,
            0,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(hr, S_OK);
    assert_eq!(
        read_slot(heap, 4),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(HOST_BDA + 16, 64)))
    );
    let srv_x_clamp = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        first_element_or_mip: (BUF_SIZE - 16) / 4,
        num_elements_or_mips: 64,
        ..srv_x
    };
    assert_eq!(
        unsafe {
            slot70(
                dp,
                std::ptr::from_ref(&res_desc).cast(),
                std::ptr::from_ref(&srv_x_clamp) as u64,
                cpu_at(cpu0, 5).ptr as *const c_void,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        },
        S_OK
    );
    assert_eq!(
        read_slot(heap, 5),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(
            HOST_BDA + BUF_SIZE - 16,
            16
        )))
    );

    // (5) CreateUnorderedAccessViewX (slot 71): translates GUEST_VA + 32 -> HOST_BDA + 32.
    type Slot71Fn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const c_void,
            *const c_void,
            D3D12_CPU_DESCRIPTOR_HANDLE,
        )
    );
    let slot71: Slot71Fn = unsafe { transmute::<usize, Slot71Fn>(*dev_vtbl_raw.add(71)) };
    let uav_x = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 8,
        num_elements_or_plane: 12,
        flags: D3D12_BUFFER_UAV_FLAG_RAW,
        gpu_virtual_address: GUEST_VA,
        ..Default::default()
    };
    unsafe {
        slot71(
            dp,
            std::ptr::from_ref(&res_desc).cast(),
            std::ptr::from_ref(&uav_x).cast(),
            cpu_at(cpu0, 6),
        );
    }
    assert_eq!(
        read_slot(heap, 6),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(HOST_BDA + 32, 48)))
    );

    // Unmapped guest VAs fail closed; explicit zero VAs write a valid null descriptor.
    let null_cbv_slot = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)));
    let writes_before_fail = host.write_calls().len();
    for (slot_idx, bad_va, expected) in [
        (7, UNMAPPED_GUEST_VA, CpuDescriptorSlot::Empty),
        (8, 0, null_cbv_slot),
    ] {
        let bad_cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            buffer_location: bad_va,
            size_in_bytes: 256,
        };
        unsafe { (dvt.create_constant_buffer_view)(dp, &bad_cbv, cpu_at(cpu0, slot_idx)) };
        assert_eq!(read_slot(heap, slot_idx), expected);
    }
    for (slot_idx, bad_va, expected) in [
        (9, UNMAPPED_GUEST_VA, CpuDescriptorSlot::Empty),
        (10, 0, null_cbv_slot),
    ] {
        let bad_srv = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
            gpu_virtual_address: bad_va,
            ..srv_x
        };
        assert_eq!(
            unsafe {
                slot70(
                    dp,
                    std::ptr::from_ref(&res_desc).cast(),
                    std::ptr::from_ref(&bad_srv) as u64,
                    cpu_at(cpu0, slot_idx).ptr as *const c_void,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )
            },
            S_OK
        );
        assert_eq!(read_slot(heap, slot_idx), expected);
    }
    for (slot_idx, bad_va, expected) in [
        (11, UNMAPPED_GUEST_VA, CpuDescriptorSlot::Empty),
        (12, 0, null_cbv_slot),
    ] {
        let bad_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
            gpu_virtual_address: bad_va,
            ..uav_x
        };
        unsafe {
            slot71(
                dp,
                std::ptr::from_ref(&res_desc).cast(),
                std::ptr::from_ref(&bad_uav).cast(),
                cpu_at(cpu0, slot_idx),
            );
        }
        assert_eq!(read_slot(heap, slot_idx), expected);
    }
    assert_eq!(host.write_calls().len(), writes_before_fail + 3);

    // (6) Xbox command-list root descriptor setters (all 6 variants) translate GUEST_VA -> HOST_BDA
    // and fail closed on unmapped/zero guest VAs.
    let nyrs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Srv {
                shader_register: 1,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 2,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    }
    .encode();
    let mut rs: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_root_signature)(
                dp,
                0,
                nyrs.as_ptr().cast(),
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs,
            )
        },
        S_OK
    );
    let (allocator, list) = make_cmdlist();
    let xvt = unsafe { &**(list as *const *const ID3D12XboxGraphicsCommandListVtbl) };

    host.clear_root_descriptor_calls();
    let vp = nyxia_d3d12::types::D3D12_VIEWPORT {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 16.0,
        height: 16.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    unsafe {
        (xvt.rs_set_viewports)(list, 1, &vp);
        (xvt.set_graphics_root_signature)(list, rs);
        (xvt.set_compute_root_signature)(list, rs);
        (xvt.set_graphics_root_constant_buffer_view)(list, 0, GUEST_VA + 64);
        (xvt.set_graphics_root_shader_resource_view)(list, 1, GUEST_VA + 128);
        (xvt.set_graphics_root_unordered_access_view)(list, 2, GUEST_VA + 192);
        (xvt.draw_instanced)(list, 1, 1, 0, 0);
    }
    let mut gfx_calls = host.root_descriptor_calls();
    gfx_calls.sort_by_key(|d| d.parameter);
    assert_eq!(
        gfx_calls,
        vec![
            RootDescriptor {
                parameter: 0,
                address: HOST_BDA + 64,
                size: BUF_SIZE - 64,
            },
            RootDescriptor {
                parameter: 1,
                address: HOST_BDA + 128,
                size: BUF_SIZE - 128,
            },
            RootDescriptor {
                parameter: 2,
                address: HOST_BDA + 192,
                size: BUF_SIZE - 192,
            },
        ]
    );

    host.clear_root_descriptor_calls();
    let cs_pso = dummy_cs_pso(&(Arc::clone(&host) as Arc<dyn HostGpu>));
    unsafe {
        (xvt.set_pipeline_state)(list, cs_pso.as_void_ptr());
        (xvt.set_compute_root_constant_buffer_view)(list, 0, GUEST_VA + 64);
        (xvt.set_compute_root_shader_resource_view)(list, 1, GUEST_VA + 128);
        (xvt.set_compute_root_unordered_access_view)(list, 2, GUEST_VA + 192);
        (xvt.dispatch)(list, 1, 1, 1);
    }
    let mut cs_calls = host.root_descriptor_calls();
    cs_calls.sort_by_key(|d| d.parameter);
    assert_eq!(
        cs_calls,
        vec![
            RootDescriptor {
                parameter: 0,
                address: HOST_BDA + 64,
                size: BUF_SIZE - 64,
            },
            RootDescriptor {
                parameter: 1,
                address: HOST_BDA + 128,
                size: BUF_SIZE - 128,
            },
            RootDescriptor {
                parameter: 2,
                address: HOST_BDA + 192,
                size: BUF_SIZE - 192,
            },
        ]
    );

    // Unmapped guest VAs on Xbox command list must fail closed (whole-call no-op).
    let (allocator2, list2) = make_cmdlist();
    let xvt2 = unsafe { &**(list2 as *const *const ID3D12XboxGraphicsCommandListVtbl) };
    host.clear_root_descriptor_calls();
    unsafe {
        (xvt2.set_graphics_root_signature)(list2, rs);
        (xvt2.set_compute_root_signature)(list2, rs);
        (xvt2.set_graphics_root_constant_buffer_view)(list2, 0, UNMAPPED_GUEST_VA);
        (xvt2.set_graphics_root_shader_resource_view)(list2, 1, UNMAPPED_GUEST_VA);
        (xvt2.set_graphics_root_unordered_access_view)(list2, 2, UNMAPPED_GUEST_VA);
        (xvt2.set_compute_root_constant_buffer_view)(list2, 0, UNMAPPED_GUEST_VA);
        (xvt2.set_compute_root_shader_resource_view)(list2, 1, UNMAPPED_GUEST_VA);
        (xvt2.set_compute_root_unordered_access_view)(list2, 2, UNMAPPED_GUEST_VA);
        (xvt2.draw_instanced)(list2, 1, 1, 0, 0);
        (xvt2.set_pipeline_state)(list2, cs_pso.as_void_ptr());
        (xvt2.dispatch)(list2, 1, 1, 1);
    }
    assert!(host.root_descriptor_calls().is_empty());

    // A zero root view is a null view, not a failed translation: it is bound.
    unsafe {
        (xvt2.set_compute_root_constant_buffer_view)(list2, 0, 0);
        (xvt2.set_compute_root_shader_resource_view)(list2, 1, 0);
        (xvt2.set_compute_root_unordered_access_view)(list2, 2, 0);
        (xvt2.dispatch)(list2, 1, 1, 1);
    }
    let mut nulls = host.root_descriptor_calls();
    nulls.sort_unstable_by_key(|call| call.parameter);
    assert_eq!(
        nulls
            .iter()
            .map(|call| (call.parameter, call.size))
            .collect::<Vec<_>>(),
        [(0, 1), (1, 1), (2, 1)]
    );
    assert!(nulls.iter().all(|call| call.address != 0), "{nulls:?}");

    // Final sweep: no recorded BufferView anywhere contains GUEST_VA or UNMAPPED_GUEST_VA.
    for (_, _, descs) in host.write_calls() {
        for desc in descs {
            if let Descriptor::Buffer(bv) = desc {
                assert!(
                    bv.address < GUEST_VA,
                    "raw guest VA leaked to host BufferView: {:#x}",
                    bv.address
                );
            }
        }
    }

    unsafe {
        assert_eq!(com_release(list2), 0);
        assert_eq!(com_release(allocator2), 0);
        assert_eq!(com_release(list), 0);
        assert_eq!(com_release(allocator), 0);
        assert_eq!(com_release(rs), 0);
        assert_eq!(com_release(heap), 0);
        assert_eq!(com_release(placed_res), 0);
        assert_eq!(com_release(dp), 0);
    }
}

#[test]
fn xbox_uma_auto_import_on_view_va_miss_and_cleanup() {
    use gantry_host_api::resource::MemoryClass;
    use nyxia_d3d12::com::IID_ID3D12DEVICE11;
    use nyxia_d3d12::exports::{
        GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation, VirtualAllocationQueryCallback,
    };
    use nyxia_d3d12::trace::guid_to_bytes;
    use nyxia_d3d12::{D3D12RuntimeContext, FrameSink, win64_d3d12_xbox_create_device};
    use std::alloc::{Layout, alloc_zeroed, dealloc};
    use std::sync::atomic::{AtomicBool, Ordering};

    struct TestPin(Arc<AtomicBool>);
    impl GuestMemoryPin for TestPin {}
    impl Drop for TestPin {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    struct TestPinner {
        allow: bool,
        dropped: Arc<AtomicBool>,
    }
    impl GuestMemoryPinner for TestPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            self.allow
                .then(|| Box::new(TestPin(Arc::clone(&self.dropped))) as Box<dyn GuestMemoryPin>)
        }
    }

    const PAGE_ALIGN: usize = 4096;
    const REGION_SIZE: usize = 8192;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READWRITE: u32 = 0x04;
    const PAGE_GUARD: u32 = 0x100;
    const UNCOMMITTED_VA: u64 = 0x0000_0500_0000_0000;
    const GUARDED_VA: u64 = 0x0000_0500_0001_0000;
    const NOACCESS_VA: u64 = 0x0000_0500_0002_0000;
    const UNALIGNED_REGION_VA: u64 = 0x0000_0500_0003_0010;

    let layout = Layout::from_size_align(REGION_SIZE, PAGE_ALIGN).unwrap();
    let ptr = unsafe { alloc_zeroed(layout) };
    assert!(!ptr.is_null());
    let base = ptr as usize;

    let query: VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        if addr >= base && addr < base + REGION_SIZE {
            Some(GuestVirtualAllocation {
                allocation_base: base,
                allocation_size: REGION_SIZE,
                region_base: base,
                region_size: REGION_SIZE,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else if addr == UNCOMMITTED_VA as usize {
            Some(GuestVirtualAllocation {
                allocation_base: addr,
                allocation_size: PAGE_ALIGN,
                region_base: addr,
                region_size: PAGE_ALIGN,
                committed: false,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else if addr == GUARDED_VA as usize {
            Some(GuestVirtualAllocation {
                allocation_base: addr,
                allocation_size: PAGE_ALIGN,
                region_base: addr,
                region_size: PAGE_ALIGN,
                committed: true,
                protection: PAGE_READWRITE | PAGE_GUARD,
                is_physical: false,
            })
        } else if addr == NOACCESS_VA as usize {
            Some(GuestVirtualAllocation {
                allocation_base: addr,
                allocation_size: PAGE_ALIGN,
                region_base: addr,
                region_size: PAGE_ALIGN,
                committed: true,
                protection: PAGE_NOACCESS,
                is_physical: false,
            })
        } else if addr == UNALIGNED_REGION_VA as usize {
            Some(GuestVirtualAllocation {
                allocation_base: addr,
                allocation_size: PAGE_ALIGN,
                region_base: addr,
                region_size: PAGE_ALIGN,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else {
            None
        }
    });

    let pin_dropped = Arc::new(AtomicBool::new(false));
    let host = Arc::new(RecordingHost::new());
    host.set_import_alignment(Some(PAGE_ALIGN as u64));
    let ctx = D3D12RuntimeContext::new(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::new(FrameSink::new()),
        None,
    )
    .with_virtual_allocation_query(Arc::clone(&query))
    .with_guest_memory_pinner(Arc::new(TestPinner {
        allow: true,
        dropped: Arc::clone(&pin_dropped),
    }));
    let _guard = ctx.enter();

    let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dp: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(std::ptr::null_mut(), std::ptr::null(), &riid, &mut dp)
        },
        S_OK
    );
    let dev = unsafe { &*(dp as *const ID3D12Device) };
    let dvt = unsafe { &*dev.vtbl };
    let dev_vtbl_raw = unsafe { *(dp as *const *const usize) };

    let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 16,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    let mut heap: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_descriptor_heap)(dp, &heap_desc, &IID_ID3D12DESCRIPTOR_HEAP, &mut heap)
        },
        S_OK
    );
    let cpu0 = {
        let obj = unsafe { &*(heap as *const ID3D12DescriptorHeap) };
        unsafe { ((*obj.vtbl).get_cpu_handle)(heap) }
    };
    let read_slot = |slot: usize| -> CpuDescriptorSlot {
        let obj = unsafe { &*(heap as *const ID3D12DescriptorHeap) };
        obj.state.entry.slots.read().expect("slots lock")[slot]
    };

    type Slot70Fn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const c_void,
            u64,
            *const c_void,
            usize,
            *const c_void,
            *const GUID,
            *mut *mut c_void,
        ) -> HRESULT
    );
    let slot70: Slot70Fn = unsafe { transmute::<usize, Slot70Fn>(*dev_vtbl_raw.add(70)) };
    type Slot71Fn = nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            *mut c_void,
            *const c_void,
            *const c_void,
            D3D12_CPU_DESCRIPTOR_HANDLE,
        )
    );
    let slot71: Slot71Fn = unsafe { transmute::<usize, Slot71Fn>(*dev_vtbl_raw.add(71)) };

    let res_desc = D3D12_RESOURCE_DESC::buffer(REGION_SIZE as u64, D3D12_RESOURCE_FLAG_NONE);
    let srv_x = D3D12_SHADER_RESOURCE_VIEW_DESC_X {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        first_element_or_mip: 16,
        num_elements_or_mips: 32,
        flags: D3D12_BUFFER_SRV_FLAG_RAW,
        gpu_virtual_address: base as u64,
        ..Default::default()
    };
    // First view triggers single auto-import of the committed aligned region.
    assert_eq!(
        unsafe {
            slot70(
                dp,
                std::ptr::from_ref(&res_desc).cast(),
                std::ptr::from_ref(&srv_x) as u64,
                cpu_at(cpu0, 0).ptr as *const c_void,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        },
        S_OK
    );
    let imports = host.import_calls();
    assert_eq!(imports.len(), 1);
    assert_eq!(imports[0].1, base);
    assert_eq!(imports[0].0.size, REGION_SIZE as u64);
    assert_eq!(imports[0].0.memory, MemoryClass::Upload);
    assert!(imports[0].0.usage.copy_source);
    assert!(imports[0].0.usage.copy_dest);
    assert!(imports[0].0.usage.vertex);
    assert!(imports[0].0.usage.index);
    assert!(imports[0].0.usage.constant);
    assert!(imports[0].0.usage.shader_read);
    assert!(imports[0].0.usage.unordered_access);
    assert!(imports[0].0.usage.indirect);

    let expected_bda = 0x0000_0004_0000_0000 + 500u64 * 0x10_0000;
    assert_eq!(
        read_slot(0),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(expected_bda + 64, 128)))
    );

    // Second view (CBV) and third view (UAV_X) reuse the single imported region.
    let cbv_desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: base as u64 + 128,
        size_in_bytes: 256,
    };
    unsafe { (dvt.create_constant_buffer_view)(dp, &cbv_desc, cpu_at(cpu0, 1)) };
    assert_eq!(
        read_slot(1),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::structured(
            expected_bda + 128,
            256,
            16
        )))
    );
    let uav_x = D3D12_UNORDERED_ACCESS_VIEW_DESC_X {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        first_element_or_mip: 48,
        num_elements_or_plane: 16,
        flags: D3D12_BUFFER_UAV_FLAG_RAW,
        gpu_virtual_address: base as u64,
        ..Default::default()
    };
    unsafe {
        slot71(
            dp,
            std::ptr::from_ref(&res_desc).cast(),
            std::ptr::from_ref(&uav_x).cast(),
            cpu_at(cpu0, 2),
        );
    }
    assert_eq!(
        read_slot(2),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(expected_bda + 192, 64)))
    );
    assert_eq!(host.import_calls().len(), 1);

    // Zero VA writes a null CBV descriptor; uncommitted, guarded, no-access, and unaligned VAs
    // still fail closed without importing.
    let null_cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: 0,
        size_in_bytes: 256,
    };
    unsafe { (dvt.create_constant_buffer_view)(dp, &null_cbv, cpu_at(cpu0, 3)) };
    assert_eq!(
        read_slot(3),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)))
    );
    for (idx, bad_va) in [
        (4, UNCOMMITTED_VA),
        (5, GUARDED_VA),
        (6, NOACCESS_VA),
        (7, UNALIGNED_REGION_VA),
    ] {
        let bad_cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            buffer_location: bad_va,
            size_in_bytes: 256,
        };
        unsafe { (dvt.create_constant_buffer_view)(dp, &bad_cbv, cpu_at(cpu0, idx)) };
        assert_eq!(read_slot(idx), CpuDescriptorSlot::Empty);
    }
    assert_eq!(host.import_calls().len(), 1);

    // Dropping the device quiesces via wait_idle and destroys the auto-imported buffer before
    // dropping the guest memory pin.
    assert!(!pin_dropped.load(Ordering::Acquire));
    host.clear_lifecycle_events();
    unsafe {
        assert_eq!(com_release(heap), 0);
        assert_eq!(com_release(dp), 0);
    }
    assert_eq!(host.lifecycle_events(), vec!["wait_idle", "destroy:500"]);
    assert_eq!(host.destroyed_buffers(), vec![BufferId::new(500, 1)]);
    assert!(pin_dropped.load(Ordering::Acquire));

    // Without a GuestMemoryPinner, auto-import must fail closed.
    let host_no_pin = Arc::new(RecordingHost::new());
    host_no_pin.set_import_alignment(Some(PAGE_ALIGN as u64));
    let ctx_no_pin = D3D12RuntimeContext::new(
        Arc::clone(&host_no_pin) as Arc<dyn HostGpu>,
        Arc::new(FrameSink::new()),
        None,
    )
    .with_virtual_allocation_query(query);
    let _guard_no_pin = ctx_no_pin.enter();
    let mut dp2: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(std::ptr::null_mut(), std::ptr::null(), &riid, &mut dp2)
        },
        S_OK
    );
    let dev2 = unsafe { &*(dp2 as *const ID3D12Device) };
    let dvt2 = unsafe { &*dev2.vtbl };
    let mut heap2: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt2.create_descriptor_heap)(dp2, &heap_desc, &IID_ID3D12DESCRIPTOR_HEAP, &mut heap2)
        },
        S_OK
    );
    let cpu2 = {
        let obj = unsafe { &*(heap2 as *const ID3D12DescriptorHeap) };
        unsafe { ((*obj.vtbl).get_cpu_handle)(heap2) }
    };
    let cbv2 = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: base as u64 + 128,
        size_in_bytes: 256,
    };
    unsafe { (dvt2.create_constant_buffer_view)(dp2, &cbv2, cpu_at(cpu2, 0)) };
    let slot0_no_pin = {
        let obj = unsafe { &*(heap2 as *const ID3D12DescriptorHeap) };
        obj.state.entry.slots.read().expect("slots lock")[0]
    };
    assert_eq!(slot0_no_pin, CpuDescriptorSlot::Empty);
    assert!(host_no_pin.import_calls().is_empty());
    unsafe {
        assert_eq!(com_release(heap2), 0);
        assert_eq!(com_release(dp2), 0);
    }

    unsafe { dealloc(ptr, layout) };
}

#[test]
fn xbox_uma_auto_import_bounded_subrange_and_miss_reasons() {
    use nyxia_d3d12::com::IID_ID3D12DEVICE11;
    use nyxia_d3d12::exports::{
        GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation, VirtualAllocationQueryCallback,
    };
    use nyxia_d3d12::trace::guid_to_bytes;
    use nyxia_d3d12::{D3D12RuntimeContext, FrameSink, win64_d3d12_xbox_create_device};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingPin(Arc<AtomicUsize>);
    impl GuestMemoryPin for CountingPin {}
    impl Drop for CountingPin {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Release);
        }
    }
    struct CountingPinner {
        allow: bool,
        acquired: Arc<AtomicUsize>,
        dropped: Arc<AtomicUsize>,
    }
    impl GuestMemoryPinner for CountingPinner {
        fn pin_readable(&self, _addr: usize, _size: usize) -> Option<Box<dyn GuestMemoryPin>> {
            if !self.allow {
                return None;
            }
            self.acquired.fetch_add(1, Ordering::Release);
            Some(Box::new(CountingPin(Arc::clone(&self.dropped))))
        }
    }

    const PAGE_ALIGN: u64 = 4096;
    const ARENA_SIZE: u64 = 64 * 1024 * 1024;
    const PAGE_READWRITE: u32 = 0x04;
    // `RecordingHost::import_host_buffer` records the pointer value without dereferencing it, so
    // we can simulate a 64 MiB committed guest arena without allocating 64 MiB in the test.
    const ARENA_BASE: u64 = 0x0000_0640_0000_0000;

    let query: VirtualAllocationQueryCallback = Arc::new(move |addr: usize| {
        let va = addr as u64;
        if (ARENA_BASE..ARENA_BASE + ARENA_SIZE).contains(&va) {
            Some(GuestVirtualAllocation {
                allocation_base: ARENA_BASE as usize,
                allocation_size: ARENA_SIZE as usize,
                region_base: ARENA_BASE as usize,
                region_size: ARENA_SIZE as usize,
                committed: true,
                protection: PAGE_READWRITE,
                is_physical: false,
            })
        } else {
            None
        }
    });

    let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        num_descriptors: 8,
        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        node_mask: 0,
    };
    let riid = guid_to_bytes(&IID_ID3D12DEVICE11);

    let make_dev_and_heap = || -> (*mut c_void, *mut c_void, D3D12_CPU_DESCRIPTOR_HANDLE) {
        let mut dp: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                win64_d3d12_xbox_create_device(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    &riid,
                    &mut dp,
                )
            },
            S_OK
        );
        let dev = unsafe { &*(dp as *const ID3D12Device) };
        let dvt = unsafe { &*dev.vtbl };
        let mut heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_descriptor_heap)(dp, &heap_desc, &IID_ID3D12DESCRIPTOR_HEAP, &mut heap)
            },
            S_OK
        );
        let cpu0 = {
            let obj = unsafe { &*(heap as *const ID3D12DescriptorHeap) };
            unsafe { ((*obj.vtbl).get_cpu_handle)(heap) }
        };
        (dp, heap, cpu0)
    };
    let read_slot = |heap: *mut c_void, slot: usize| -> CpuDescriptorSlot {
        let obj = unsafe { &*(heap as *const ID3D12DescriptorHeap) };
        obj.state.entry.slots.read().expect("slots lock")[slot]
    };

    // 1. Single contiguous 64 MiB slab auto-import inside a 64 MiB coalesced arena (<= 1 GiB cap).
    let acquired = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicUsize::new(0));
    let host = Arc::new(RecordingHost::new());
    host.set_import_alignment(Some(PAGE_ALIGN));
    let ctx = D3D12RuntimeContext::new(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        Arc::new(FrameSink::new()),
        None,
    )
    .with_virtual_allocation_query(Arc::clone(&query))
    .with_guest_memory_pinner(Arc::new(CountingPinner {
        allow: true,
        acquired: Arc::clone(&acquired),
        dropped: Arc::clone(&dropped),
    }));
    let _guard = ctx.enter();
    let (dp, heap, cpu0) = make_dev_and_heap();
    let dev = unsafe { &*(dp as *const ID3D12Device) };
    let dvt = unsafe { &*dev.vtbl };

    let view0 = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: ARENA_BASE + 0x1234,
        size_in_bytes: 256,
    };
    unsafe { (dvt.create_constant_buffer_view)(dp, &view0, cpu_at(cpu0, 0)) };
    assert_ne!(read_slot(heap, 0), CpuDescriptorSlot::Empty);
    assert_eq!(host.import_calls().len(), 1);
    assert_eq!(host.import_calls()[0].1, ARENA_BASE as usize);
    assert_eq!(host.import_calls()[0].0.size, ARENA_SIZE);

    // Neighboring views anywhere in the 64 MiB arena reuse the single cached slab without fragmenting.
    let view1 = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: ARENA_BASE + 8 * 1024 * 1024,
        size_in_bytes: 512,
    };
    unsafe { (dvt.create_constant_buffer_view)(dp, &view1, cpu_at(cpu0, 1)) };
    assert_ne!(read_slot(heap, 1), CpuDescriptorSlot::Empty);
    assert_eq!(host.import_calls().len(), 1);

    let view2 = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: ARENA_BASE + 20 * 1024 * 1024 + 0x200,
        size_in_bytes: 256,
    };
    unsafe { (dvt.create_constant_buffer_view)(dp, &view2, cpu_at(cpu0, 2)) };
    assert_ne!(read_slot(heap, 2), CpuDescriptorSlot::Empty);
    assert_eq!(host.import_calls().len(), 1);

    let view3 = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: ARENA_BASE + ARENA_SIZE - 512,
        size_in_bytes: 256,
    };
    unsafe { (dvt.create_constant_buffer_view)(dp, &view3, cpu_at(cpu0, 3)) };
    assert_ne!(read_slot(heap, 3), CpuDescriptorSlot::Empty);
    assert_eq!(host.import_calls().len(), 1);

    assert_eq!(acquired.load(Ordering::Acquire), 1);
    assert_eq!(dropped.load(Ordering::Acquire), 0);
    unsafe {
        assert_eq!(com_release(heap), 0);
        assert_eq!(com_release(dp), 0);
    }
    assert_eq!(dropped.load(Ordering::Acquire), 1);
    drop(_guard);

    // 2. `pin_failed`: fails closed with empty slot and zero import calls.
    let host_pin_fail = Arc::new(RecordingHost::new());
    host_pin_fail.set_import_alignment(Some(PAGE_ALIGN));
    let ctx_pin_fail = D3D12RuntimeContext::new(
        Arc::clone(&host_pin_fail) as Arc<dyn HostGpu>,
        Arc::new(FrameSink::new()),
        None,
    )
    .with_virtual_allocation_query(Arc::clone(&query))
    .with_guest_memory_pinner(Arc::new(CountingPinner {
        allow: false,
        acquired: Arc::new(AtomicUsize::new(0)),
        dropped: Arc::new(AtomicUsize::new(0)),
    }));
    let _g_pf = ctx_pin_fail.enter();
    let (dp_pf, heap_pf, cpu_pf) = make_dev_and_heap();
    unsafe {
        let dev_pf = &*(dp_pf as *const ID3D12Device);
        ((*dev_pf.vtbl).create_constant_buffer_view)(dp_pf, &view0, cpu_at(cpu_pf, 0));
    }
    assert_eq!(read_slot(heap_pf, 0), CpuDescriptorSlot::Empty);
    assert!(host_pin_fail.import_calls().is_empty());
    unsafe {
        assert_eq!(com_release(heap_pf), 0);
        assert_eq!(com_release(dp_pf), 0);
    }
    drop(_g_pf);

    // 3. `import_failed`: fails closed with empty slot and drops the acquired pin immediately.
    let imp_acq = Arc::new(AtomicUsize::new(0));
    let imp_drop = Arc::new(AtomicUsize::new(0));
    let host_imp_fail = Arc::new(RecordingHost::new());
    host_imp_fail.set_import_alignment(Some(PAGE_ALIGN));
    *host_imp_fail.fail_import.lock().unwrap() = Some(GpuError::OutOfMemory);
    let ctx_imp_fail = D3D12RuntimeContext::new(
        Arc::clone(&host_imp_fail) as Arc<dyn HostGpu>,
        Arc::new(FrameSink::new()),
        None,
    )
    .with_virtual_allocation_query(query)
    .with_guest_memory_pinner(Arc::new(CountingPinner {
        allow: true,
        acquired: Arc::clone(&imp_acq),
        dropped: Arc::clone(&imp_drop),
    }));
    let _g_if = ctx_imp_fail.enter();
    let (dp_if, heap_if, cpu_if) = make_dev_and_heap();
    unsafe {
        let dev_if = &*(dp_if as *const ID3D12Device);
        ((*dev_if.vtbl).create_constant_buffer_view)(dp_if, &view0, cpu_at(cpu_if, 0));
    }
    assert_eq!(read_slot(heap_if, 0), CpuDescriptorSlot::Empty);
    let calls = host_imp_fail.import_calls();
    assert_eq!(calls.first().map(|c| c.0.size), Some(ARENA_SIZE));
    assert_eq!(calls.last().map(|c| c.0.size), Some(PAGE_ALIGN));
    assert!(calls.windows(2).all(|w| w[1].0.size < w[0].0.size));
    assert_eq!(imp_acq.load(Ordering::Acquire), calls.len());
    assert_eq!(imp_drop.load(Ordering::Acquire), calls.len());
    unsafe {
        assert_eq!(com_release(heap_if), 0);
        assert_eq!(com_release(dp_if), 0);
    }
}

#[test]
fn xbox_cbv_constant_register_stride_and_windows_parity() {
    use nyxia_d3d12::com::IID_ID3D12DEVICE11;
    use nyxia_d3d12::trace::guid_to_bytes;
    use nyxia_d3d12::{D3D12RuntimeContext, FrameSink, win64_d3d12_xbox_create_device};

    const HOST_BDA: u64 = 0x0000_0006_0000_0000;
    const BUF_SIZE: u64 = 4096;

    let read_slot = |heap: *mut c_void, slot: usize| -> CpuDescriptorSlot {
        let obj = unsafe { &*(heap as *const ID3D12DescriptorHeap) };
        obj.state.entry.slots.read().expect("slots lock")[slot]
    };

    let make_heap = |dp: *mut c_void,
                     num_descriptors: u32|
     -> (*mut c_void, D3D12_CPU_DESCRIPTOR_HANDLE) {
        let dev = unsafe { &*(dp as *const ID3D12Device) };
        let dvt = unsafe { &*dev.vtbl };
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        };
        let mut heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_descriptor_heap)(dp, &heap_desc, &IID_ID3D12DESCRIPTOR_HEAP, &mut heap)
            },
            S_OK
        );
        let cpu0 = {
            let obj = unsafe { &*(heap as *const ID3D12DescriptorHeap) };
            unsafe { ((*obj.vtbl).get_cpu_handle)(heap) }
        };
        (heap, cpu0)
    };

    // 1. Xbox origin: aligned sizes encode stride 16; unaligned remainders >= 16 floor down;
    //    sub-16-byte remainders stay raw; null/zero CBVs remain raw(0, 0).
    let xbox_host = Arc::new(RecordingHost::new());
    xbox_host.set_bda_override(Some(HOST_BDA));
    let xbox_ctx = D3D12RuntimeContext::new(
        Arc::clone(&xbox_host) as Arc<dyn HostGpu>,
        Arc::new(FrameSink::new()),
        None,
    );
    let _xbox_guard = xbox_ctx.enter();
    let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut xbox_dp: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &riid,
                &mut xbox_dp,
            )
        },
        S_OK
    );
    let xbox_dev = unsafe { &*(xbox_dp as *const ID3D12Device) };
    xbox_dev
        .state
        .buffer_addrs
        .insert(HOST_BDA, BUF_SIZE, BufferId::new(1, 1));
    let xbox_dvt = unsafe { &*xbox_dev.vtbl };
    let (xbox_heap, xbox_cpu0) = make_heap(xbox_dp, 16);

    // Aligned CBVs: 256, 1536, 64, 48, 16.
    for (slot, size) in [(0usize, 256u32), (1, 1536), (2, 64), (3, 48), (4, 16)] {
        let cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            buffer_location: HOST_BDA,
            size_in_bytes: size,
        };
        unsafe { (xbox_dvt.create_constant_buffer_view)(xbox_dp, &cbv, cpu_at(xbox_cpu0, slot)) };
        assert_eq!(
            read_slot(xbox_heap, slot),
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::structured(
                HOST_BDA,
                u64::from(size),
                16,
            ))),
            "Xbox aligned CBV size={size}"
        );
    }

    // Clamped unaligned remainders >= 16 floor down to the nearest multiple of 16.
    for (slot, rem, expected_aligned) in [(5usize, 40u64, 32u64), (6, 31, 16)] {
        let addr = HOST_BDA + BUF_SIZE - rem;
        let cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            buffer_location: addr,
            size_in_bytes: 256,
        };
        unsafe { (xbox_dvt.create_constant_buffer_view)(xbox_dp, &cbv, cpu_at(xbox_cpu0, slot)) };
        assert_eq!(
            read_slot(xbox_heap, slot),
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::structured(
                addr,
                expected_aligned,
                16,
            ))),
            "Xbox clamped CBV rem={rem}"
        );
    }

    // Direct unaligned size >= 16 also floors down cleanly.
    let cbv_direct_unaligned = D3D12_CONSTANT_BUFFER_VIEW_DESC {
        buffer_location: HOST_BDA,
        size_in_bytes: 40,
    };
    unsafe {
        (xbox_dvt.create_constant_buffer_view)(xbox_dp, &cbv_direct_unaligned, cpu_at(xbox_cpu0, 7))
    };
    assert_eq!(
        read_slot(xbox_heap, 7),
        CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::structured(HOST_BDA, 32, 16)))
    );

    // Sub-16-byte clamped remainders (1..=15) remain raw so tiny CBVs do not collapse to zero.
    for (slot, rem) in [(8usize, 15u64), (9, 12), (10, 4), (11, 1)] {
        let addr = HOST_BDA + BUF_SIZE - rem;
        let cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            buffer_location: addr,
            size_in_bytes: 64,
        };
        unsafe { (xbox_dvt.create_constant_buffer_view)(xbox_dp, &cbv, cpu_at(xbox_cpu0, slot)) };
        assert_eq!(
            read_slot(xbox_heap, slot),
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(addr, rem))),
            "Xbox sub-16 clamped CBV rem={rem}"
        );
    }

    // Null / zero CBVs stay raw(0, 0).
    let null_slot = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0, 0)));
    unsafe {
        (xbox_dvt.create_constant_buffer_view)(xbox_dp, std::ptr::null(), cpu_at(xbox_cpu0, 12));
        let zero_va = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            buffer_location: 0,
            size_in_bytes: 256,
        };
        (xbox_dvt.create_constant_buffer_view)(xbox_dp, &zero_va, cpu_at(xbox_cpu0, 13));
        let zero_size = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            buffer_location: HOST_BDA,
            size_in_bytes: 0,
        };
        (xbox_dvt.create_constant_buffer_view)(xbox_dp, &zero_size, cpu_at(xbox_cpu0, 14));
    }
    for slot in [12usize, 13, 14] {
        assert_eq!(read_slot(xbox_heap, slot), null_slot);
    }

    unsafe {
        assert_eq!(com_release(xbox_heap), 0);
        assert_eq!(com_release(xbox_dp), 0);
    }
    drop(_xbox_guard);

    // 2. Windows origin parity: CBVs remain raw even when size >= 16 and unaligned.
    let win_host = Arc::new(RecordingHost::new());
    let win_dev = create_device(Arc::clone(&win_host) as Arc<dyn HostGpu>);
    let win_dp = win_dev.as_void_ptr();
    let win_dvt = unsafe { &*win_dev.vtbl };
    let (win_heap, win_cpu0) = make_heap(win_dp, 4);
    for (slot, size) in [(0usize, 256u32), (1, 1536), (2, 40), (3, 12)] {
        let cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            buffer_location: HOST_BDA,
            size_in_bytes: size,
        };
        unsafe { (win_dvt.create_constant_buffer_view)(win_dp, &cbv, cpu_at(win_cpu0, slot)) };
        assert_eq!(
            read_slot(win_heap, slot),
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(
                HOST_BDA,
                u64::from(size),
            ))),
            "Windows CBV size={size}"
        );
    }

    unsafe {
        assert_eq!(com_release(win_heap), 0);
    }
}
