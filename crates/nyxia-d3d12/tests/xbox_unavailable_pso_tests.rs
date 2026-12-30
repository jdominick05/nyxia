//! Clean-room synthetic tests for issue #681 (B-065):
//! - 16-byte-aligned 32-byte zeroed inline header pad on `ID3D12PipelineState` (`+0x10..+0x30`)
//! - Xbox-origin `PipelineKind::Unavailable` fallback across slots 10, 11, 47, 62, and 86
//! - Strict `E_FAIL`/`NULL` preservation on Windows-origin devices and strict argument validation
//!   on both origins
//! - Clean draw/dispatch/ExecuteIndirect skip without poisoning `Close()`, phase isolation,
//!   subsequent live-PSO execution, `Reset`/`ClearState` clearing, and bounded `NYXIA_TRACE_D3D12`
//!   diagnostics.

use nyxia_d3d12::nyxia_guest_fn_ptr;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of, transmute};
use std::process::Command;
use std::sync::{Arc, Mutex};

use gantry_host_api::HostGpu;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, IndirectArgs, RenderPassDesc, RootConstants,
    RootDescriptor, ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::DescriptorKind;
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
use gantry_host_api::pipeline::TableRange;
use gantry_host_api::pipeline::{
    ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPipelineDescEx, RootSignatureDesc,
};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MappedRange, MemoryHeapDesc, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

use nyxia_d3d12::cmdlist::ID3D12XboxGraphicsCommandListVtbl;
use nyxia_d3d12::com::{
    E_FAIL, E_INVALIDARG, E_NOTIMPL, E_POINTER, GUID, HRESULT, IID_ID3D12COMMAND_ALLOCATOR,
    IID_ID3D12COMMAND_QUEUE, IID_ID3D12COMMAND_SIGNATURE, IID_ID3D12DESCRIPTOR_HEAP,
    IID_ID3D12DEVICE11, IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12PIPELINE_STATE,
    IID_ID3D12RESOURCE, IID_ID3D12ROOT_SIGNATURE, IUnknownVtbl, S_OK,
};
use nyxia_d3d12::device::{ID3D12Device, ID3D12DeviceVtbl};
use nyxia_d3d12::heap::ID3D12DescriptorHeap;
use nyxia_d3d12::pipeline::{
    ID3D12PipelineState, PipelineKind, PipelineState, UnavailablePsoInfo, new_unavailable_pipeline,
};
use nyxia_d3d12::queue::ID3D12CommandQueue;
use nyxia_d3d12::resource::ID3D12Resource;
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::trace::{PsoTraceStage, guid_to_bytes, snapshot_gpu_execution_milestones};
use nyxia_d3d12::types::{
    D3D12_BLEND_DESC, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
    D3D12_COMMAND_SIGNATURE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_DEPTH_STENCIL_DESC, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_INDIRECT_ARGUMENT_CONSTANT, D3D12_INDIRECT_ARGUMENT_DESC,
    D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
    D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
    D3D12_INDIRECT_ARGUMENT_UNION, D3D12_INPUT_ELEMENT_DESC, D3D12_INPUT_LAYOUT_DESC,
    D3D12_PIPELINE_STATE_STREAM_DESC, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RASTERIZER_DESC, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_GENERIC_READ,
    D3D12_RT_FORMAT_ARRAY, D3D12_SHADER_BYTECODE, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_UNORDERED_ACCESS_VIEW_DESC, DXGI_FORMAT_R8G8B8A8_UNORM,
    DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use nyxia_d3d12::xbox_device::XboxDeviceExtensionFn;
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, GuestVirtualAllocation, VirtualAllocationQueryCallback,
    win64_d3d12_create_device, win64_d3d12_xbox_create_device,
};

const FILL_CS_DXIL: &[u8] = include_bytes!("fixtures/fill_cs_6_0.dxil");
const TRI_VS_DXIL: &[u8] = include_bytes!("fixtures/tri_vs_6_0.dxil");
const TRI_PS_DXIL: &[u8] = include_bytes!("fixtures/tri_ps_6_0.dxil");

static TELEMETRY_LOCK: Mutex<()> = Mutex::new(());

type Slot47Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *const D3D12_PIPELINE_STATE_STREAM_DESC,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT
);

type Slot62Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(*mut c_void, usize, usize, usize, usize, usize) -> HRESULT
);

macro_rules! slot_fn {
    ($obj_ptr:expr, $slot:expr, $ty:ty) => {{
        let vtbl = unsafe { *($obj_ptr as *const *const usize) };
        let addr = unsafe { *vtbl.add($slot) };
        assert_ne!(addr, 0, "vtable slot {} is null", $slot);
        unsafe { transmute::<usize, $ty>(addr) }
    }};
}

unsafe fn com_release(ptr: *mut c_void) -> u32 {
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) }
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct StreamSubobject<T> {
    ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
    inner: T,
}

#[repr(align(8))]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Align8([u8; 8]);

struct StreamBuilder {
    words: Vec<Align8>,
    byte_len: usize,
}

impl StreamBuilder {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            byte_len: 0,
        }
    }

    fn push_raw_bytes(&mut self, bytes: &[u8]) -> &mut Self {
        let new_len = self.byte_len + bytes.len();
        let needed_words = new_len.div_ceil(8);
        if self.words.len() < needed_words {
            self.words.resize(needed_words, Align8([0; 8]));
        }
        let dst = self.words.as_mut_ptr() as *mut u8;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.add(self.byte_len), bytes.len());
        }
        self.byte_len = new_len;
        self
    }

    fn push_subobject<T: Copy>(
        &mut self,
        ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
        inner: T,
    ) -> &mut Self {
        let pad = (8 - (self.byte_len % 8)) % 8;
        if pad != 0 {
            self.push_raw_bytes(&vec![0u8; pad]);
        }
        let sub = StreamSubobject { ty, inner };
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&sub as *const StreamSubobject<T>).cast::<u8>(),
                size_of::<StreamSubobject<T>>(),
            )
        };
        self.push_raw_bytes(bytes)
    }

    fn desc(&self) -> D3D12_PIPELINE_STATE_STREAM_DESC {
        D3D12_PIPELINE_STATE_STREAM_DESC {
            size_in_bytes: self.byte_len,
            p_pipeline_state_subobject_stream: self.words.as_ptr() as *mut c_void,
        }
    }
}

fn bytecode(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        shader_bytecode: bytes.as_ptr() as *const c_void,
        byte_length: bytes.len(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum HostEvent {
    CreateCmdList(CommandListKind),
    BindGraphics(GraphicsPipelineId),
    BindCompute(ComputePipelineId),
    Draw(DrawArgs),
    DrawIndexed(DrawIndexedArgs),
    Dispatch(DispatchArgs),
    DrawIndirect(IndirectArgs),
    DrawIndexedIndirect(IndirectArgs),
    DispatchIndirect(GpuAddress),
}

struct RecordingTestHost {
    inner: MockHost,
    fail_gfx: Mutex<Option<GpuError>>,
    fail_cs: Mutex<Option<GpuError>>,
    fail_root_sig_after: Mutex<Option<usize>>,
    root_sig_creates: Mutex<usize>,
    gfx_destroyed: Mutex<usize>,
    cs_destroyed: Mutex<usize>,
    events: Mutex<Vec<HostEvent>>,
}

impl RecordingTestHost {
    fn new() -> Self {
        Self {
            inner: MockHost::new(),
            fail_gfx: Mutex::new(None),
            fail_cs: Mutex::new(None),
            fail_root_sig_after: Mutex::new(None),
            root_sig_creates: Mutex::new(0),
            gfx_destroyed: Mutex::new(0),
            cs_destroyed: Mutex::new(0),
            events: Mutex::new(Vec::new()),
        }
    }

    fn set_fail_gfx(&self, err: Option<GpuError>) {
        *self.fail_gfx.lock().unwrap() = err;
    }

    fn set_fail_cs(&self, err: Option<GpuError>) {
        *self.fail_cs.lock().unwrap() = err;
    }

    fn take_events(&self) -> Vec<HostEvent> {
        std::mem::take(&mut *self.events.lock().unwrap())
    }

    fn destroyed_counts(&self) -> (usize, usize) {
        (
            *self.gfx_destroyed.lock().unwrap(),
            *self.cs_destroyed.lock().unwrap(),
        )
    }
}

impl HostGpu for RecordingTestHost {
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
        let mut count = self.root_sig_creates.lock().unwrap();
        let current = *count;
        *count += 1;
        drop(count);
        if let Some(limit) = *self.fail_root_sig_after.lock().unwrap()
            && current >= limit
        {
            return Err(GpuError::OutOfMemory);
        }
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, root: RootSignatureId) {
        self.inner.destroy_root_signature(root);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        if let Some(err) = *self.fail_gfx.lock().unwrap() {
            return Err(err);
        }
        self.inner.create_graphics_pipeline(desc)
    }
    fn create_graphics_pipeline_ex(
        &self,
        desc: &GraphicsPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        if let Some(err) = *self.fail_gfx.lock().unwrap() {
            return Err(err);
        }
        self.inner.create_graphics_pipeline(&desc.base)
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        *self.gfx_destroyed.lock().unwrap() += 1;
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        if let Some(err) = *self.fail_cs.lock().unwrap() {
            return Err(err);
        }
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
        *self.cs_destroyed.lock().unwrap() += 1;
        self.inner.destroy_compute_pipeline(pipeline);
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.events
            .lock()
            .unwrap()
            .push(HostEvent::CreateCmdList(kind));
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
    fn begin_render_pass(&self, list: CommandListId, desc: &RenderPassDesc<'_>) -> GpuResult<()> {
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
        self.events
            .lock()
            .unwrap()
            .push(HostEvent::BindGraphics(pipeline));
        self.inner.bind_graphics_pipeline(list, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        list: CommandListId,
        pipeline: ComputePipelineId,
    ) -> GpuResult<()> {
        self.events
            .lock()
            .unwrap()
            .push(HostEvent::BindCompute(pipeline));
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
    fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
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
        self.events.lock().unwrap().push(HostEvent::Draw(args));
        self.inner.draw(list, args)
    }
    fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
        self.events
            .lock()
            .unwrap()
            .push(HostEvent::DrawIndexed(args));
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
        self.events.lock().unwrap().push(HostEvent::Dispatch(args));
        self.inner.dispatch(list, args)
    }
    fn draw_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.events
            .lock()
            .unwrap()
            .push(HostEvent::DrawIndirect(args));
        self.inner.draw_indirect(list, args)
    }
    fn draw_indexed_indirect(&self, list: CommandListId, args: IndirectArgs) -> GpuResult<()> {
        self.events
            .lock()
            .unwrap()
            .push(HostEvent::DrawIndexedIndirect(args));
        self.inner.draw_indexed_indirect(list, args)
    }
    fn dispatch_indirect(&self, list: CommandListId, address: GpuAddress) -> GpuResult<()> {
        self.events
            .lock()
            .unwrap()
            .push(HostEvent::DispatchIndirect(address));
        self.inner.dispatch_indirect(list, address)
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

fn with_device<R>(
    xbox: bool,
    f: impl FnOnce(&Arc<RecordingTestHost>, *mut c_void, *mut c_void, *mut c_void) -> R,
) -> R {
    let host = Arc::new(RecordingTestHost::new());
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let ctx = D3D12RuntimeContext::new(dyn_host, Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();

    let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    let hr = if xbox {
        unsafe {
            win64_d3d12_xbox_create_device(
                std::ptr::null_mut(),
                std::ptr::null(),
                &riid,
                &mut dev_ptr,
            )
        }
    } else {
        unsafe {
            win64_d3d12_create_device(
                std::ptr::null_mut(),
                0xb000,
                &IID_ID3D12DEVICE11,
                &mut dev_ptr,
            )
        }
    };
    assert_eq!(hr, S_OK);
    assert!(!dev_ptr.is_null());
    // Create-time host-failure reporting (including the Xbox unavailable fallback) is the
    // eager diagnostic mode; deferred bind-time failures are covered in cmdlist tests.
    unsafe { &*(dev_ptr as *const ID3D12Device) }
        .state
        .set_eager_pipelines(true);

    let dvt = unsafe { &*(*(dev_ptr as *const ID3D12Device)).vtbl };
    let cs_rs_blob = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    }
    .encode();
    let mut cs_rs: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_root_signature)(
                dev_ptr,
                0,
                cs_rs_blob.as_ptr() as *const c_void,
                cs_rs_blob.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut cs_rs,
            )
        },
        S_OK
    );

    let gfx_rs_blob = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        }],
        static_samplers: Vec::new(),
    }
    .encode();
    let mut gfx_rs: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_root_signature)(
                dev_ptr,
                0,
                gfx_rs_blob.as_ptr() as *const c_void,
                gfx_rs_blob.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut gfx_rs,
            )
        },
        S_OK
    );

    let out = f(&host, dev_ptr, cs_rs, gfx_rs);

    unsafe {
        assert_eq!(com_release(gfx_rs), 0);
        assert_eq!(com_release(cs_rs), 0);
        assert_eq!(com_release(dev_ptr), 0);
    }
    out
}

fn make_gfx_desc(rs: *mut c_void, vs: &[u8], ps: &[u8]) -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        ds: Default::default(),
        hs: Default::default(),
        gs: Default::default(),
        stream_output: Default::default(),
        ib_strip_cut_value: 0,
        cached_pso: Default::default(),
        root_signature: rs,
        vs: bytecode(vs),
        ps: bytecode(ps),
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
        rtv_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: DXGI_FORMAT_UNKNOWN,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        node_mask: 0,
        flags: 0,
    }
}

fn make_cs_desc(rs: *mut c_void, cs: &[u8]) -> D3D12_COMPUTE_PIPELINE_STATE_DESC {
    D3D12_COMPUTE_PIPELINE_STATE_DESC {
        root_signature: rs,
        cs: bytecode(cs),
        node_mask: 0,
        cached_pso: std::ptr::null(),
        cached_pso_size: 0,
        flags: 0,
    }
}

fn assert_aligned_zeroed_pso(ptr: *mut c_void, label: &str) {
    assert!(!ptr.is_null(), "{label}: pointer must be non-null");
    assert_eq!(
        (ptr as usize) % 16,
        0,
        "{label}: ID3D12PipelineState must be 16-byte aligned"
    );
    let pad = unsafe { std::slice::from_raw_parts((ptr as *const u8).add(0x10), 32) };
    assert_eq!(
        pad, &[0u8; 32],
        "{label}: COM offsets +0x10..+0x30 must be zeroed"
    );
}

fn create_upload_buffer(dev_ptr: *mut c_void, dvt: &ID3D12DeviceVtbl, bytes: &[u8]) -> *mut c_void {
    let heap = D3D12_HEAP_PROPERTIES {
        ty: D3D12_HEAP_TYPE_UPLOAD,
        cpu_page_property: 0,
        memory_pool_preference: 0,
        creation_node_mask: 1,
        visible_node_mask: 1,
    };
    let desc = D3D12_RESOURCE_DESC {
        dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        alignment: 0,
        width: bytes.len().max(64) as u64,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DXGI_FORMAT_UNKNOWN,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut res_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_committed_resource)(
                dev_ptr,
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut res_ptr,
            )
        },
        S_OK
    );
    let rvt = unsafe { &*(*(res_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl };
    let mut mapped: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { (rvt.map)(res_ptr, 0, std::ptr::null(), &mut mapped) },
        S_OK
    );
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped as *mut u8, bytes.len());
        (rvt.unmap)(res_ptr, 0, std::ptr::null());
    }
    res_ptr
}

#[test]
fn pipeline_state_layout_invariants_and_strict_windows_vs_xbox_origin_fallback() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    assert_eq!(offset_of!(ID3D12PipelineState, state), 0x10);
    assert!(align_of::<PipelineState>() >= 16);
    assert!(align_of::<ID3D12PipelineState>() >= 16);

    let junk = [0xDEu8, 0xAD, 0xBE, 0xEF];

    // 1. Windows-origin device stays 100% strict (E_FAIL + NULL) on compile & host failures.
    with_device(false, |host, dev_ptr, cs_rs, gfx_rs| {
        let dvt = unsafe { &*(*(dev_ptr as *const ID3D12Device)).vtbl };
        let f47 = slot_fn!(dev_ptr, 47usize, Slot47Fn);
        let before = snapshot_gpu_execution_milestones();

        // Slot 10: bad PS, bad VS, host failure -> E_FAIL + NULL.
        for desc in [
            make_gfx_desc(gfx_rs, TRI_VS_DXIL, &junk),
            make_gfx_desc(gfx_rs, &junk, TRI_PS_DXIL),
        ] {
            let mut out = 0xDEADusize as *mut c_void;
            assert_eq!(
                unsafe {
                    (dvt.create_graphics_pipeline_state)(
                        dev_ptr,
                        &desc,
                        &IID_ID3D12PIPELINE_STATE,
                        &mut out,
                    )
                },
                E_FAIL
            );
            assert!(out.is_null());
        }
        host.set_fail_gfx(Some(GpuError::Unsupported("attachmentless")));
        let valid_gfx = make_gfx_desc(gfx_rs, TRI_VS_DXIL, TRI_PS_DXIL);
        let mut out = 0xDEADusize as *mut c_void;
        assert_eq!(
            unsafe {
                (dvt.create_graphics_pipeline_state)(
                    dev_ptr,
                    &valid_gfx,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            },
            E_FAIL
        );
        assert!(out.is_null());
        host.set_fail_gfx(None);

        // Slot 11: bad CS, host failure -> E_FAIL + NULL.
        let bad_cs = make_cs_desc(cs_rs, &junk);
        let mut out = 0xDEADusize as *mut c_void;
        assert_eq!(
            unsafe {
                (dvt.create_compute_pipeline_state)(
                    dev_ptr,
                    &bad_cs,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            },
            E_FAIL
        );
        assert!(out.is_null());

        host.set_fail_cs(Some(GpuError::OutOfMemory));
        let valid_cs = make_cs_desc(cs_rs, FILL_CS_DXIL);
        let mut out = 0xDEADusize as *mut c_void;
        assert_eq!(
            unsafe {
                (dvt.create_compute_pipeline_state)(
                    dev_ptr,
                    &valid_cs,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            },
            E_FAIL
        );
        assert!(out.is_null());
        host.set_fail_cs(None);

        // Slot 47 stream: bad CS -> E_FAIL + NULL.
        let mut stream = StreamBuilder::new();
        stream
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, cs_rs)
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS, bytecode(&junk));
        let sd = stream.desc();
        let mut out = 0xDEADusize as *mut c_void;
        assert_eq!(
            unsafe { f47(dev_ptr, &sd, &IID_ID3D12PIPELINE_STATE, &mut out) },
            E_FAIL
        );
        assert!(out.is_null());

        let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.unavailable_psos_created, 0);
        assert_eq!(delta.total_successful_psos(), 0);
    });

    // 2. Xbox-origin device: invalid args stay strict, while shader/host failures return
    //    aligned zeroed `PipelineKind::Unavailable` COM objects across slots 10, 11, 47, 62, 86.
    with_device(true, |host, dev_ptr, cs_rs, gfx_rs| {
        let dvt = unsafe { &*(*(dev_ptr as *const ID3D12Device)).vtbl };
        let f47 = slot_fn!(dev_ptr, 47usize, Slot47Fn);
        let f62 = slot_fn!(dev_ptr, 62usize, Slot62Fn);
        let f86 = slot_fn!(dev_ptr, 86usize, XboxDeviceExtensionFn);
        let before = snapshot_gpu_execution_milestones();

        // Invalid args stay strict on Xbox: E_POINTER, E_INVALIDARG, stream E_NOTIMPL,
        // and post-compile RTV/DSV/input-layout E_INVALIDARG.
        let valid_gfx = make_gfx_desc(gfx_rs, TRI_VS_DXIL, TRI_PS_DXIL);
        assert_eq!(
            unsafe {
                (dvt.create_graphics_pipeline_state)(
                    dev_ptr,
                    &valid_gfx,
                    &IID_ID3D12PIPELINE_STATE,
                    std::ptr::null_mut(),
                )
            },
            E_POINTER
        );
        let mut out = 0xDEADusize as *mut c_void;
        assert_eq!(
            unsafe {
                (dvt.create_graphics_pipeline_state)(
                    dev_ptr,
                    std::ptr::null(),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());

        let mut bad_rtv = valid_gfx;
        bad_rtv.rtv_formats[0] = 0x7FFF_0001;
        let mut out = 0xDEADusize as *mut c_void;
        assert_eq!(
            unsafe {
                (dvt.create_graphics_pipeline_state)(
                    dev_ptr,
                    &bad_rtv,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());

        let mut bad_dsv = valid_gfx;
        bad_dsv.dsv_format = 0x7FFF_0002;
        let mut out = 0xDEADusize as *mut c_void;
        assert_eq!(
            unsafe {
                (dvt.create_graphics_pipeline_state)(
                    dev_ptr,
                    &bad_dsv,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());

        let bad_elem = D3D12_INPUT_ELEMENT_DESC {
            semantic_name: b"POSITION\0".as_ptr(),
            semantic_index: 0,
            format: 0x7FFF_0003,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0,
            instance_data_step_rate: 0,
        };
        let mut bad_il = valid_gfx;
        bad_il.input_layout = D3D12_INPUT_LAYOUT_DESC {
            input_element_descs: &bad_elem,
            num_elements: 1,
        };
        let mut out = 0xDEADusize as *mut c_void;
        assert_eq!(
            unsafe {
                (dvt.create_graphics_pipeline_state)(
                    dev_ptr,
                    &bad_il,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());

        let mut unsupported_stream = StreamBuilder::new();
        unsupported_stream.push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, bytecode(&junk));
        let usd = unsupported_stream.desc();
        let mut out = 0xDEADusize as *mut c_void;
        assert_eq!(
            unsafe { f47(dev_ptr, &usd, &IID_ID3D12PIPELINE_STATE, &mut out) },
            E_NOTIMPL
        );
        assert!(out.is_null());

        // Helper failures on Xbox -> S_OK + aligned zeroed `PipelineKind::Unavailable`:
        // Slot 10: bad PS, bad VS, host error.
        let mut slot10_ps = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_graphics_pipeline_state)(
                    dev_ptr,
                    &make_gfx_desc(gfx_rs, TRI_VS_DXIL, &junk),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut slot10_ps,
                )
            },
            S_OK
        );
        assert_aligned_zeroed_pso(slot10_ps, "slot10_ps");
        assert!(matches!(
            unsafe { &*(slot10_ps as *const ID3D12PipelineState) }.state.kind,
            PipelineKind::Unavailable(info) if info.stage == PsoTraceStage::Pixel
        ));

        let mut slot10_vs = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_graphics_pipeline_state)(
                    dev_ptr,
                    &make_gfx_desc(gfx_rs, &junk, TRI_PS_DXIL),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut slot10_vs,
                )
            },
            S_OK
        );
        assert_aligned_zeroed_pso(slot10_vs, "slot10_vs");
        assert!(matches!(
            unsafe { &*(slot10_vs as *const ID3D12PipelineState) }.state.kind,
            PipelineKind::Unavailable(info) if info.stage == PsoTraceStage::Vertex
        ));

        host.set_fail_gfx(Some(GpuError::Unsupported("attachmentless")));
        let mut slot10_host = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_graphics_pipeline_state)(
                    dev_ptr,
                    &valid_gfx,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut slot10_host,
                )
            },
            S_OK
        );
        assert_aligned_zeroed_pso(slot10_host, "slot10_host");
        assert!(matches!(
            unsafe { &*(slot10_host as *const ID3D12PipelineState) }.state.kind,
            PipelineKind::Unavailable(info)
                if info.stage == PsoTraceStage::Pixel && info.reason == "attachmentless"
        ));
        host.set_fail_gfx(None);

        // Slot 11: bad CS.
        let mut slot11_cs = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_compute_pipeline_state)(
                    dev_ptr,
                    &make_cs_desc(cs_rs, &junk),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut slot11_cs,
                )
            },
            S_OK
        );
        assert_aligned_zeroed_pso(slot11_cs, "slot11_cs");
        assert!(matches!(
            unsafe { &*(slot11_cs as *const ID3D12PipelineState) }.state.kind,
            PipelineKind::Unavailable(info) if info.stage == PsoTraceStage::Compute
        ));

        // Slot 47 stream: graphics host failure.
        host.set_fail_gfx(Some(GpuError::OutOfMemory));
        let rts = D3D12_RT_FORMAT_ARRAY {
            rt_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
            num_render_targets: 1,
        };
        let mut gfx_stream = StreamBuilder::new();
        gfx_stream
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, gfx_rs)
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
                bytecode(TRI_VS_DXIL),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
                bytecode(TRI_PS_DXIL),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                rts,
            );
        let gsd = gfx_stream.desc();
        let mut slot47_gfx = std::ptr::null_mut();
        assert_eq!(
            unsafe { f47(dev_ptr, &gsd, &IID_ID3D12PIPELINE_STATE, &mut slot47_gfx) },
            S_OK
        );
        assert_aligned_zeroed_pso(slot47_gfx, "slot47_gfx");
        assert!(matches!(
            unsafe { &*(slot47_gfx as *const ID3D12PipelineState) }.state.kind,
            PipelineKind::Unavailable(info)
                if info.stage == PsoTraceStage::Pixel && info.reason == "out_of_memory"
        ));
        host.set_fail_gfx(None);

        // Slot 62: Xbox CreateComputePipelineStateX host failure.
        host.set_fail_cs(Some(GpuError::DeviceLost));
        let valid_cs = make_cs_desc(cs_rs, FILL_CS_DXIL);
        let mut slot62_cs = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                f62(
                    dev_ptr,
                    &valid_cs as *const _ as usize,
                    0,
                    0,
                    &IID_ID3D12PIPELINE_STATE as *const _ as usize,
                    &mut slot62_cs as *mut *mut c_void as usize,
                )
            },
            S_OK
        );
        assert_aligned_zeroed_pso(slot62_cs, "slot62_cs");
        assert!(matches!(
            unsafe { &*(slot62_cs as *const ID3D12PipelineState) }.state.kind,
            PipelineKind::Unavailable(info)
                if info.stage == PsoTraceStage::Compute && info.reason == "device_lost"
        ));
        host.set_fail_cs(None);

        // Slot 86: Xbox CreatePipelineState stream failure.
        let mut cs_stream = StreamBuilder::new();
        cs_stream
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, cs_rs)
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS, bytecode(&junk));
        let csd = cs_stream.desc();
        let mut slot86_cs = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                f86(
                    dev_ptr,
                    &csd as *const _ as usize,
                    &IID_ID3D12PIPELINE_STATE as *const _ as usize,
                    &mut slot86_cs as *mut *mut c_void as usize,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            },
            S_OK
        );
        assert_aligned_zeroed_pso(slot86_cs, "slot86_cs");
        assert!(matches!(
            unsafe { &*(slot86_cs as *const ID3D12PipelineState) }.state.kind,
            PipelineKind::Unavailable(info) if info.stage == PsoTraceStage::Compute
        ));

        for pso in [
            slot10_ps,
            slot10_vs,
            slot10_host,
            slot11_cs,
            slot47_gfx,
            slot62_cs,
            slot86_cs,
        ] {
            assert_eq!(unsafe { com_release(pso) }, 0);
        }
        // Dropping Unavailable PSOs must never invoke host destroy_graphics/compute_pipeline.
        assert_eq!(host.destroyed_counts(), (0, 0));

        let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(delta.unavailable_psos_created, 7);
        assert_eq!(delta.total_successful_psos(), 0);
    });
}

#[test]
fn skipped_work_is_attributed_to_its_pipeline_shader_and_submission() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    with_device(true, |_host, dev_ptr, cs_rs, _gfx_rs| {
        // The default path: the shader is translated, and refused, at first bind.
        unsafe { &*(dev_ptr as *const ID3D12Device) }
            .state
            .set_eager_pipelines(false);
        let dvt = unsafe { &*(*(dev_ptr as *const ID3D12Device)).vtbl };
        let junk = *b"skip attribution: not a shader";
        let mut pso: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_compute_pipeline_state)(
                    dev_ptr,
                    &make_cs_desc(cs_rs, &junk),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut pso,
                )
            },
            S_OK
        );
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
        let buffer = create_upload_buffer(dev_ptr, dvt, &[0u8; 256]);
        let rvt = unsafe { &*(*(buffer as *const ID3D12Resource)).vtbl };
        let va = unsafe { (rvt.get_gpu_virtual_address)(buffer) };
        let queue_desc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        let mut queue: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_command_queue)(
                    dev_ptr,
                    &queue_desc,
                    &IID_ID3D12COMMAND_QUEUE,
                    &mut queue,
                )
            },
            S_OK
        );

        let cl_vt = unsafe { &**(cl as *const *const ID3D12XboxGraphicsCommandListVtbl) };
        unsafe {
            (cl_vt.set_compute_root_signature)(cl, cs_rs);
            (cl_vt.set_compute_root_unordered_access_view)(cl, 1, va);
            (cl_vt.set_pipeline_state)(cl, pso);
            (cl_vt.dispatch)(cl, 1, 1, 1);
            (cl_vt.dispatch)(cl, 1, 1, 1);
            assert_eq!((cl_vt.close)(cl), S_OK);
            let qvt = &*(*(queue as *const ID3D12CommandQueue)).vtbl;
            (qvt.execute_command_lists)(queue, 1, [cl].as_ptr());
        }

        let table = nyxia_d3d12::skip_ledger::skipped_work_table().expect("table");
        let digest: String = blake3::hash(&junk).to_hex().to_string();
        let row = table
            .split("[nyxia-skip] row ")
            .find(|row| row.contains(&digest))
            .expect("row of the refused shader");
        assert!(row.contains("stage=compute"), "{row}");
        assert!(
            row.contains(&format!("shader compute={digest} refusal=\"")),
            "{row}"
        );
        assert!(
            row.contains("recorded=2 direct=2 indirect=0 submitted=2 first=[frame:0 submission:"),
            "{row}"
        );
        assert!(row.contains(" after-passes:0 op:"), "{row}");
        assert!(row.contains("call: direct dispatch groups=1x1x1"), "{row}");
        assert!(
            row.contains("uav: param1 root-uav u0,space0 guest-address="),
            "{row}"
        );
        assert!(row.contains("size=256 buffer#"), "{row}");

        unsafe {
            com_release(queue);
            com_release(cl);
            com_release(alloc);
            com_release(buffer);
            com_release(pso);
        }
    });
}

/// A device in the default deferred mode with a command list, a queue and a way to build the
/// objects a skipped call binds.
struct SkipFixture<'a> {
    dev: *mut c_void,
    dvt: &'a ID3D12DeviceVtbl,
}

impl SkipFixture<'_> {
    fn root_signature(&self, parameters: Vec<RootParamMeta>) -> *mut c_void {
        let blob = NyrsRootSignature {
            parameters,
            static_samplers: Vec::new(),
        }
        .encode();
        let mut out = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (self.dvt.create_root_signature)(
                    self.dev,
                    0,
                    blob.as_ptr().cast(),
                    blob.len(),
                    &IID_ID3D12ROOT_SIGNATURE,
                    &mut out,
                )
            },
            S_OK
        );
        out
    }

    fn compute_pso(&self, root: *mut c_void, shader: &[u8]) -> *mut c_void {
        let mut out = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (self.dvt.create_compute_pipeline_state)(
                    self.dev,
                    &make_cs_desc(root, shader),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            },
            S_OK
        );
        out
    }

    fn list(&self) -> (*mut c_void, *mut c_void) {
        let mut alloc = std::ptr::null_mut();
        let mut cl = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                (self.dvt.create_command_allocator)(
                    self.dev,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &IID_ID3D12COMMAND_ALLOCATOR,
                    &mut alloc,
                ),
                S_OK
            );
            assert_eq!(
                (self.dvt.create_command_list)(
                    self.dev,
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    alloc,
                    std::ptr::null_mut(),
                    &IID_ID3D12GRAPHICS_COMMAND_LIST,
                    &mut cl,
                ),
                S_OK
            );
        }
        (alloc, cl)
    }

    fn submit(&self, cl: *mut c_void) {
        let desc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        let mut queue = std::ptr::null_mut();
        unsafe {
            let cl_vt = &**(cl as *const *const ID3D12XboxGraphicsCommandListVtbl);
            assert_eq!((cl_vt.close)(cl), S_OK);
            assert_eq!(
                (self.dvt.create_command_queue)(
                    self.dev,
                    &desc,
                    &IID_ID3D12COMMAND_QUEUE,
                    &mut queue,
                ),
                S_OK
            );
            let qvt = &*(*(queue as *const ID3D12CommandQueue)).vtbl;
            (qvt.execute_command_lists)(queue, 1, [cl].as_ptr());
            com_release(queue);
        }
    }

    /// A default-heap resource that unordered-access views can be made of.
    fn uav_resource(&self, dimension: u32) -> *mut c_void {
        let heap = D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_DEFAULT,
            cpu_page_property: 0,
            memory_pool_preference: 0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        };
        let buffer = dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
        let desc = D3D12_RESOURCE_DESC {
            dimension,
            alignment: 0,
            width: if buffer { 4096 } else { 16 },
            height: if buffer { 1 } else { 16 },
            depth_or_array_size: 1,
            mip_levels: 1,
            format: if buffer {
                DXGI_FORMAT_UNKNOWN
            } else {
                DXGI_FORMAT_R8G8B8A8_UNORM
            },
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            layout: if buffer {
                D3D12_TEXTURE_LAYOUT_ROW_MAJOR
            } else {
                D3D12_TEXTURE_LAYOUT_UNKNOWN
            },
            flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        let mut out = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (self.dvt.create_committed_resource)(
                    self.dev,
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut out,
                )
            },
            S_OK
        );
        out
    }
}

fn with_skip_fixture(f: impl FnOnce(&SkipFixture<'_>)) {
    with_device(true, |_host, dev, _cs_rs, _gfx_rs| {
        // The default path: the shader is translated, and refused, at first bind.
        unsafe { &*(dev as *const ID3D12Device) }
            .state
            .set_eager_pipelines(false);
        let dvt = unsafe { &*(*(dev as *const ID3D12Device)).vtbl };
        f(&SkipFixture { dev, dvt });
    });
}

fn skipped_row(digest: &[u8]) -> String {
    let digest = blake3::hash(digest).to_hex().to_string();
    nyxia_d3d12::skip_ledger::skipped_work_table()
        .expect("table")
        .split("[nyxia-skip] row ")
        .find(|row| row.contains(&digest))
        .expect("row of the refused shader")
        .to_owned()
}

#[test]
fn skipped_dispatches_name_table_uavs_root_parameters_and_counts() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    with_skip_fixture(|fx| {
        let dvt = fx.dvt;
        let range = |kind, count| TableRange::new(kind, count);
        let root = fx.root_signature(vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
            // Two SRVs, then two UAVs.
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![
                    range(DescriptorKind::ShaderResourceView, 2),
                    range(DescriptorKind::UnorderedAccessView, 2),
                ],
            },
            RootParamMeta::Uav {
                shader_register: 5,
                register_space: 0,
            },
            RootParamMeta::Srv {
                shader_register: 7,
                register_space: 0,
            },
            // Unbounded: the host binds nothing, but the slots are still there to read.
            RootParamMeta::Table {
                shader_register: 60,
                register_space: 1,
                ranges: vec![range(DescriptorKind::UnorderedAccessView, u32::MAX)],
            },
            // More UAVs than one row lists.
            RootParamMeta::Table {
                shader_register: 10,
                register_space: 0,
                ranges: vec![range(DescriptorKind::UnorderedAccessView, 40)],
            },
            // Declared and never set.
            RootParamMeta::Table {
                shader_register: 90,
                register_space: 2,
                ranges: vec![range(DescriptorKind::UnorderedAccessView, 1)],
            },
        ]);
        let junk = b"skip attribution: table shader";
        let pso = fx.compute_pso(root, junk);

        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 64,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        };
        let mut heap = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_descriptor_heap)(
                    fx.dev,
                    &heap_desc,
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    &mut heap,
                )
            },
            S_OK
        );
        let hvt = unsafe { &*(*(heap as *const ID3D12DescriptorHeap)).vtbl };
        let increment = unsafe { (dvt.get_descriptor_handle_increment_size)(fx.dev, 0) };
        let cpu = unsafe { (hvt.get_cpu_handle)(heap) };
        let gpu = unsafe { (hvt.get_gpu_handle)(heap) };
        let buffer = fx.uav_resource(D3D12_RESOURCE_DIMENSION_BUFFER);
        let texture = fx.uav_resource(D3D12_RESOURCE_DIMENSION_TEXTURE2D);
        let buffer_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: 1,
            first_element_or_mip: 0,
            num_elements_or_plane: 64,
            structure_byte_stride: 16,
        };
        // A staging heap, for a descriptor that arrives by copy after the dispatch is recorded.
        let staging_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            flags: 0,
            ..heap_desc
        };
        let mut staging = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_descriptor_heap)(
                    fx.dev,
                    &staging_desc,
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    &mut staging,
                )
            },
            S_OK
        );
        let staging_cpu = unsafe { (hvt.get_cpu_handle)(staging) };
        let uav_at = |base: D3D12_CPU_DESCRIPTOR_HANDLE, slot: u32, resource: *mut c_void| {
            let mut handle = base;
            handle.ptr += (slot * increment) as usize;
            let desc = if resource == buffer {
                &buffer_uav as *const _
            } else {
                std::ptr::null()
            };
            unsafe {
                (dvt.create_unordered_access_view)(
                    fx.dev,
                    resource,
                    std::ptr::null_mut(),
                    desc,
                    handle,
                );
            }
        };
        let uav = |slot, resource| uav_at(cpu, slot, resource);
        uav_at(staging_cpu, 0, buffer);
        // Table at slot 1: the SRV slots hold views too, and must not be listed as written.
        // Slot 3 is filled by copy, after recording.
        for slot in [1, 2] {
            uav(slot, buffer);
        }
        uav(4, texture);
        for slot in 5..45 {
            uav(slot, buffer);
        }
        let table_at = |slot: u32| {
            let mut handle = gpu;
            handle.ptr += u64::from(slot * increment);
            handle
        };

        let dispatch_arg = D3D12_INDIRECT_ARGUMENT_DESC {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
            data: D3D12_INDIRECT_ARGUMENT_UNION::default(),
        };
        let signature_desc = D3D12_COMMAND_SIGNATURE_DESC {
            byte_stride: 12,
            num_argument_descs: 1,
            p_argument_descs: &dispatch_arg,
            node_mask: 0,
        };
        let mut signature = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_command_signature)(
                    fx.dev,
                    &signature_desc,
                    std::ptr::null_mut(),
                    &IID_ID3D12COMMAND_SIGNATURE,
                    &mut signature,
                )
            },
            S_OK
        );
        let args: Vec<u8> = [7u32, 8, 9].iter().flat_map(|w| w.to_le_bytes()).collect();
        let arg_buffer = create_upload_buffer(fx.dev, dvt, &args);
        let rvt = unsafe { &*(*(buffer as *const ID3D12Resource)).vtbl };
        let va = unsafe { (rvt.get_gpu_virtual_address)(buffer) };

        let (alloc, cl) = fx.list();
        let cl_vt = unsafe { &**(cl as *const *const ID3D12XboxGraphicsCommandListVtbl) };
        let constants = [0x11u32, 0x22];
        unsafe {
            (cl_vt.set_descriptor_heaps)(cl, 1, [heap].as_ptr());
            (cl_vt.set_compute_root_signature)(cl, root);
            (cl_vt.set_compute_root_32bit_constants)(cl, 0, 2, constants.as_ptr().cast(), 0);
            (cl_vt.set_compute_root_descriptor_table)(cl, 1, table_at(1));
            (cl_vt.set_compute_root_unordered_access_view)(cl, 2, va);
            (cl_vt.set_compute_root_shader_resource_view)(cl, 3, va + 256);
            (cl_vt.set_compute_root_descriptor_table)(cl, 4, table_at(40));
            (cl_vt.set_compute_root_descriptor_table)(cl, 5, table_at(5));
            (cl_vt.set_pipeline_state)(cl, pso);
            (cl_vt.dispatch)(cl, 3, 2, 1);
            (cl_vt.execute_indirect)(cl, signature, 1, arg_buffer, 0, std::ptr::null_mut(), 0);
        }
        let mut destination = cpu;
        destination.ptr += (3 * increment) as usize;
        unsafe {
            (dvt.copy_descriptors_simple)(
                fx.dev,
                1,
                destination,
                staging_cpu,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        // The guest allocator, which classifies the root view addresses.
        let query: VirtualAllocationQueryCallback = Arc::new(move |address| {
            Some(GuestVirtualAllocation {
                allocation_base: va as usize,
                allocation_size: 0x2_0000,
                region_base: va as usize,
                region_size: 0x1_0000,
                committed: true,
                protection: 4,
                is_physical: false,
            })
            .filter(|_| address >= va as usize)
        });
        let ctx = D3D12RuntimeContext::new(
            Arc::new(RecordingTestHost::new()) as Arc<dyn HostGpu>,
            Arc::new(FrameSink::new()),
            None,
        )
        .with_virtual_allocation_query(query);
        {
            let _guard = ctx.enter();
            fx.submit(cl);
        }

        let row = skipped_row(junk);
        for expected in [
            "call: direct dispatch groups=3x2x1",
            "call: indirect max_commands=1 args=buffer#",
            "first-command-when-recorded=[0x7,0x8,0x9]",
            "uav: param1 table range1 from heap slot 3: declared=2 scanned=2 written=2 listed=2",
            "uav: param1 table range1 uav slot 2: buffer address=0x",
            "size=1024 stride=16",
            "uav: param1 table range1 uav slot 3: texture#",
            "uav: param2 root-uav u5,space0 guest-address=0x",
            "uav: param4 table range0 from heap slot 40: declared=unbounded scanned=24 written=5 \
             listed=5 unsynced",
            "uav: param4 table range0 uav slot 0: buffer address=0x",
            "uav: param5 table range0 from heap slot 5: declared=40 scanned=40 written=40 \
             listed=16 (cut)",
            "uav: param5 table range0 uav slot 0: buffer address=0x",
            "root: param0 root-constants b0,space0 values=[0x11,0x22]",
            "root: param1 table from register 0,space0, heap slot 1",
            "root: param4 table from register 60,space1, heap slot 40, not bound on the host",
            "root: param5 table from register 10,space0, heap slot 5",
            "root: param6 table: nothing bound",
            "root: param3 root-srv t7,space0 guest-address=0x",
            "binding=buffer",
            "class=virtual_region remaining=65536",
            "class=virtual_region remaining=65280",
            "recorded=2 direct=1 indirect=1 submitted=2 first=[frame:0 submission:",
        ] {
            assert!(row.contains(expected), "missing {expected:?} in {row}");
        }
        assert!(!row.contains("param1 table range0"), "{row}");

        unsafe {
            for object in [
                cl, alloc, signature, arg_buffer, texture, buffer, staging, heap, pso, root,
            ] {
                com_release(object);
            }
        }
    });
}

#[test]
fn skipped_tables_follow_the_latest_bind_and_keep_room_for_every_row() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    with_skip_fixture(|fx| {
        let dvt = fx.dvt;
        let table_of = |ranges| RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges,
        };
        let range = |kind, count| TableRange::new(kind, count);
        let uav = DescriptorKind::UnorderedAccessView;
        let srv = DescriptorKind::ShaderResourceView;
        let root_uav = || RootParamMeta::Uav {
            shader_register: 9,
            register_space: 0,
        };
        let four = fx.root_signature(vec![table_of(vec![range(uav, 4)])]);
        let one = fx.root_signature(vec![table_of(vec![range(uav, 1)]), root_uav()]);
        let mixed = fx.root_signature(vec![table_of(vec![range(srv, 1), range(uav, 1)])]);
        let reads = fx.root_signature(vec![table_of(vec![range(srv, 1)])]);
        let reads_two = fx.root_signature(vec![table_of(vec![range(srv, 2)])]);

        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 128,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        };
        let mut heap = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_descriptor_heap)(
                    fx.dev,
                    &heap_desc,
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    &mut heap,
                )
            },
            S_OK
        );
        let hvt = unsafe { &*(*(heap as *const ID3D12DescriptorHeap)).vtbl };
        let increment = unsafe { (dvt.get_descriptor_handle_increment_size)(fx.dev, 0) };
        let cpu = unsafe { (hvt.get_cpu_handle)(heap) };
        let gpu = unsafe { (hvt.get_gpu_handle)(heap) };
        let buffer = fx.uav_resource(D3D12_RESOURCE_DIMENSION_BUFFER);
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: 1,
            first_element_or_mip: 0,
            num_elements_or_plane: 64,
            structure_byte_stride: 16,
        };
        for slot in 0..128u32 {
            let mut handle = cpu;
            handle.ptr += (slot * increment) as usize;
            unsafe {
                (dvt.create_unordered_access_view)(
                    fx.dev,
                    buffer,
                    std::ptr::null_mut(),
                    &desc,
                    handle,
                );
            }
        }
        let at = |slot: u32| {
            let mut handle = gpu;
            handle.ptr += u64::from(slot * increment);
            handle
        };
        let rvt = unsafe { &*(*(buffer as *const ID3D12Resource)).vtbl };
        let va = unsafe { (rvt.get_gpu_virtual_address)(buffer) };

        let shaders: [&[u8]; 8] = [
            b"skip tables: bound then unbound.",
            b"skip tables: unbound then bound.",
            b"skip tables: two signatures.....",
            b"skip tables: signature change...",
            b"skip tables: first of three.....",
            b"skip tables: second of three....",
            b"skip tables: third of three.....",
            b"skip tables: more than one row..",
        ];
        let psos = shaders.map(|shader| fx.compute_pso(one, shader));
        let (alloc, cl) = fx.list();
        let cl_vt = unsafe { &**(cl as *const *const ID3D12XboxGraphicsCommandListVtbl) };
        unsafe {
            let signature = |root| (cl_vt.set_compute_root_signature)(cl, root);
            let table = |slot| (cl_vt.set_compute_root_descriptor_table)(cl, 0, at(slot));
            let dispatch = |pso: usize| {
                (cl_vt.set_pipeline_state)(cl, psos[pso]);
                (cl_vt.dispatch)(cl, 1, 1, 1);
            };
            (cl_vt.set_descriptor_heaps)(cl, 1, [heap].as_ptr());

            // Four UAVs from slot 126 do not fit 128 descriptors: the host binds nothing.
            signature(four);
            table(10);
            table(126);
            dispatch(0);
            table(126);
            table(10);
            dispatch(1);

            // The same parameter, heap and slot under two signatures.
            signature(one);
            table(20);
            dispatch(2);
            signature(mixed);
            table(20);
            dispatch(2);

            // A signature change drops both a bound and an unbound table.
            signature(four);
            table(10);
            table(126);
            signature(one);
            dispatch(3);

            // Twelve tables and addresses in each of three rows: more than one row's limit
            // between them.
            for row in 0..3u32 {
                for n in 0..12u32 {
                    table(row * 12 + n);
                    (cl_vt.set_compute_root_unordered_access_view)(
                        cl,
                        1,
                        va + u64::from((row * 12 + n) * 16),
                    );
                    dispatch(4 + row as usize);
                }
            }

            // Forty tables in one row, none with a UAV. Only twenty distinct root lines, so
            // nothing but the table limit cuts this row.
            for root in [reads, reads_two] {
                signature(root);
                for slot in 0..20 {
                    table(slot);
                    dispatch(7);
                }
            }
        }
        fx.submit(cl);

        let rows = shaders.map(skipped_row);
        let has = |row: usize, text: &str| {
            assert!(
                rows[row].contains(text),
                "missing {text:?} in {}",
                rows[row]
            );
        };
        let lacks = |row: usize, text: &str| {
            assert!(!rows[row].contains(text), "{text:?} in {}", rows[row]);
        };
        has(0, "heap slot 126, not bound on the host");
        has(0, "range0 from heap slot 126: declared=4 scanned=2");
        lacks(0, "from heap slot 10:");
        has(1, "range0 from heap slot 10: declared=4 scanned=4");
        lacks(1, "not bound on the host");
        lacks(1, "from heap slot 126:");

        has(2, "range0 from heap slot 20: declared=1");
        has(2, "range1 from heap slot 21: declared=1");

        has(3, "param0 table: nothing bound");
        lacks(3, "from heap slot");

        for row in 0..3 {
            let last = row * 12 + 11;
            has(
                4 + row,
                &format!("range0 from heap slot {last}: declared=1"),
            );
            let address = va + (last * 16) as u64;
            has(4 + row, &format!("origin: guest-address={address:#x} "));
            lacks(4 + row, "lists cut");
        }

        has(7, "lists cut");
        has(7, "uav: none listed, but not every binding was read");
        lacks(7, "none known on the CPU");

        unsafe {
            for object in [cl, alloc, buffer, heap, four, one, mixed, reads, reads_two] {
                com_release(object);
            }
            for pso in psos {
                com_release(pso);
            }
        }
    });
}

#[test]
fn skipped_work_with_nothing_bound_and_skipped_draws_say_so() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    with_skip_fixture(|fx| {
        let dvt = fx.dvt;
        let root = fx.root_signature(Vec::new());
        let junk_cs = b"skip attribution: unbound shader";
        let junk_ps = b"skip attribution: pixel shader..";
        let compute = fx.compute_pso(root, junk_cs);
        let mut graphics = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_graphics_pipeline_state)(
                    fx.dev,
                    &make_gfx_desc(root, TRI_VS_DXIL, junk_ps),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut graphics,
                )
            },
            S_OK
        );
        let (alloc, cl) = fx.list();
        let cl_vt = unsafe { &**(cl as *const *const ID3D12XboxGraphicsCommandListVtbl) };
        unsafe {
            (cl_vt.set_compute_root_signature)(cl, root);
            (cl_vt.set_pipeline_state)(cl, compute);
            (cl_vt.dispatch)(cl, 4, 5, 6);
            (cl_vt.set_pipeline_state)(cl, graphics);
            (cl_vt.draw_instanced)(cl, 3, 2, 0, 0);
            (cl_vt.draw_indexed_instanced)(cl, 6, 1, 0, 0, 0);
        }
        fx.submit(cl);

        let row = skipped_row(junk_cs);
        for expected in [
            "call: direct dispatch groups=4x5x6",
            "uav: none known on the CPU",
            "root: nothing bound",
        ] {
            assert!(row.contains(expected), "missing {expected:?} in {row}");
        }
        let row = skipped_row(junk_ps);
        let vertex = blake3::hash(TRI_VS_DXIL).to_hex().to_string();
        for expected in [
            format!("shader vertex={vertex} refusal=none"),
            "shader pixel=".to_owned(),
            "call: direct draw vertices=3 instances=2".to_owned(),
            "call: direct indexed-draw indices=6 instances=1".to_owned(),
            "recorded=2 direct=2 indirect=0 submitted=2".to_owned(),
        ] {
            assert!(row.contains(&expected), "missing {expected:?} in {row}");
        }

        unsafe {
            for object in [cl, alloc, graphics, compute, root] {
                com_release(object);
            }
        }
    });
}

fn build_sm5_live_compute_dxbc() -> Vec<u8> {
    // Minimal clean-room SM5 compute shader (`cs_5_0`: dcl_thread_group 8, 8, 1; ret) that emits
    // no unbounds-checked `OpBitcast -> PhysicalStorageBuffer`, so it executes on Xbox command
    // lists while #713 tracks `vsharp[2]` bounds checks for `src/dxil/emit/`.
    let body = [0x9Bu32 | (4u32 << 24), 8, 8, 1, 0x3Eu32 | (1u32 << 24)];
    let ver = (5u32 << 16) | (5u32 << 4);
    let total_dwords = (2 + body.len()) as u32;
    let mut shex = Vec::with_capacity(total_dwords as usize * 4);
    shex.extend_from_slice(&ver.to_le_bytes());
    shex.extend_from_slice(&total_dwords.to_le_bytes());
    for w in body {
        shex.extend_from_slice(&w.to_le_bytes());
    }
    let header_size = 36u32;
    let total_size = header_size + 8 + shex.len() as u32;
    let mut out = Vec::with_capacity(total_size as usize);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&total_size.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&header_size.to_le_bytes());
    out.extend_from_slice(b"SHEX");
    out.extend_from_slice(&(shex.len() as u32).to_le_bytes());
    out.extend_from_slice(&shex);
    out
}

#[test]
fn unavailable_pso_skips_draws_dispatches_and_indirect_cleanly_and_allows_live_recovery() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    with_device(true, |host, dev_ptr, cs_rs, gfx_rs| {
        let dvt = unsafe { &*(*(dev_ptr as *const ID3D12Device)).vtbl };
        let junk = [0xDEu8, 0xAD, 0xBE, 0xEF];
        let live_cs_bytes = build_sm5_live_compute_dxbc();

        // Create live and unavailable graphics + compute PSOs on Xbox device.
        let mut live_gfx: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_graphics_pipeline_state)(
                    dev_ptr,
                    &make_gfx_desc(gfx_rs, TRI_VS_DXIL, TRI_PS_DXIL),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut live_gfx,
                )
            },
            S_OK
        );
        let mut live_cs: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_compute_pipeline_state)(
                    dev_ptr,
                    &make_cs_desc(cs_rs, &live_cs_bytes),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut live_cs,
                )
            },
            S_OK
        );
        let mut unavail_gfx: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_graphics_pipeline_state)(
                    dev_ptr,
                    &make_gfx_desc(gfx_rs, TRI_VS_DXIL, &junk),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut unavail_gfx,
                )
            },
            S_OK
        );
        let mut unavail_cs: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_compute_pipeline_state)(
                    dev_ptr,
                    &make_cs_desc(cs_rs, &junk),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut unavail_cs,
                )
            },
            S_OK
        );

        // Command allocator + graphics command list (direct).
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_command_allocator)(
                    dev_ptr,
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
                    dev_ptr,
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    alloc_ptr,
                    std::ptr::null_mut(),
                    &IID_ID3D12GRAPHICS_COMMAND_LIST,
                    &mut cl_ptr,
                )
            },
            S_OK
        );
        // Drain initial CreateCmdList(Graphics) event.
        let _ = host.take_events();

        // Create single-arg and multi-arg command signatures + upload argument buffer.
        let make_sig = |byte_stride: u32,
                        args: &[D3D12_INDIRECT_ARGUMENT_DESC],
                        root_sig: *mut c_void|
         -> *mut c_void {
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                byte_stride,
                num_argument_descs: args.len() as u32,
                p_argument_descs: args.as_ptr(),
                node_mask: 0,
            };
            let mut sig: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    (dvt.create_command_signature)(
                        dev_ptr,
                        &desc,
                        root_sig,
                        &IID_ID3D12COMMAND_SIGNATURE,
                        &mut sig,
                    )
                },
                S_OK
            );
            sig
        };

        let draw_arg = D3D12_INDIRECT_ARGUMENT_DESC {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
            data: D3D12_INDIRECT_ARGUMENT_UNION::default(),
        };
        let draw_idx_arg = D3D12_INDIRECT_ARGUMENT_DESC {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
            data: D3D12_INDIRECT_ARGUMENT_UNION::default(),
        };
        let dispatch_arg = D3D12_INDIRECT_ARGUMENT_DESC {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
            data: D3D12_INDIRECT_ARGUMENT_UNION::default(),
        };
        let const_arg = D3D12_INDIRECT_ARGUMENT_DESC {
            ty: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            data: D3D12_INDIRECT_ARGUMENT_UNION {
                constant: D3D12_INDIRECT_ARGUMENT_CONSTANT {
                    root_parameter_index: 0,
                    dest_offset_in_32bit_values: 0,
                    num_32bit_values_to_set: 1,
                },
            },
        };
        let sig_draw = make_sig(16, &[draw_arg], std::ptr::null_mut());
        let sig_draw_idx = make_sig(20, &[draw_idx_arg], std::ptr::null_mut());
        let sig_dispatch = make_sig(12, &[dispatch_arg], std::ptr::null_mut());
        let sig_multi_draw = make_sig(20, &[const_arg, draw_arg], gfx_rs);
        let sig_multi_dispatch = make_sig(16, &[const_arg, dispatch_arg], cs_rs);

        // Populate argument buffer with valid non-zero counts for all indirect calls.
        let mut arg_bytes = Vec::new();
        for word in [3u32, 1, 0, 0, 0, 0, 0, 0] {
            arg_bytes.extend_from_slice(&word.to_le_bytes());
        }
        let arg_buf = create_upload_buffer(dev_ptr, dvt, &arg_bytes);

        // Create an RTV heap + render-target texture so the subsequent live graphics draw
        // opens a valid host render pass on MockHost.
        let rtv_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            ty: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 1,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            node_mask: 0,
        };
        let mut rtv_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_descriptor_heap)(
                    dev_ptr,
                    &rtv_heap_desc,
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    &mut rtv_heap,
                )
            },
            S_OK
        );
        let rt_heap = D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_DEFAULT,
            cpu_page_property: 0,
            memory_pool_preference: 0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        };
        let rt_desc = D3D12_RESOURCE_DESC {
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
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        };
        let mut rt_tex: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_committed_resource)(
                    dev_ptr,
                    &rt_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &rt_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut rt_tex,
                )
            },
            S_OK
        );
        let hvt = unsafe { &*(*(rtv_heap as *const ID3D12DescriptorHeap)).vtbl };
        let rtv_handle = unsafe { (hvt.get_cpu_handle)(rtv_heap) };
        unsafe { (dvt.create_render_target_view)(dev_ptr, rt_tex, std::ptr::null(), rtv_handle) };

        let cl_vt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };
        let before = snapshot_gpu_execution_milestones();

        // Bind unavailable graphics & compute PSOs: must NOT trigger any host bind or segment switch.
        unsafe {
            (cl_vt.set_pipeline_state)(cl_ptr, unavail_gfx);
            (cl_vt.set_pipeline_state)(cl_ptr, unavail_cs);
        }
        assert!(
            host.take_events().is_empty(),
            "binding unavailable PSOs must not emit host segment switches or pipeline binds"
        );

        // Issue DrawInstanced, DrawIndexedInstanced, Dispatch, and indirect calls under unavailable PSOs.
        unsafe {
            (cl_vt.draw_instanced)(cl_ptr, 3, 1, 0, 0);
            (cl_vt.draw_indexed_instanced)(cl_ptr, 6, 1, 0, 0, 0);
            (cl_vt.dispatch)(cl_ptr, 1, 1, 1);
            (cl_vt.execute_indirect)(cl_ptr, sig_draw, 1, arg_buf, 0, std::ptr::null_mut(), 0);
            (cl_vt.execute_indirect)(cl_ptr, sig_draw_idx, 1, arg_buf, 0, std::ptr::null_mut(), 0);
            (cl_vt.execute_indirect)(cl_ptr, sig_dispatch, 1, arg_buf, 0, std::ptr::null_mut(), 0);
            (cl_vt.execute_indirect)(
                cl_ptr,
                sig_multi_draw,
                1,
                arg_buf,
                0,
                std::ptr::null_mut(),
                0,
            );
            (cl_vt.execute_indirect)(
                cl_ptr,
                sig_multi_dispatch,
                1,
                arg_buf,
                0,
                std::ptr::null_mut(),
                0,
            );
        }
        assert!(
            host.take_events().is_empty(),
            "draws/dispatches/indirects under unavailable PSOs must not touch host"
        );

        let after_skips = snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(after_skips.unavailable_pso_draws_skipped, 5);
        assert_eq!(after_skips.unavailable_pso_dispatches_skipped, 3);
        assert_eq!(after_skips.draw_calls_rejected, 0);
        assert_eq!(after_skips.compute_dispatches_rejected, 0);
        assert_eq!(after_skips.draw_calls, 0);
        assert_eq!(after_skips.compute_dispatches, 0);

        // Phase isolation: bind ONLY live graphics PSO (compute stays unavailable) ->
        // DrawInstanced executes normally while Dispatch still skips!
        unsafe {
            (cl_vt.om_set_render_targets)(cl_ptr, 1, &rtv_handle, 0, std::ptr::null());
            (cl_vt.set_graphics_root_signature)(cl_ptr, gfx_rs);
            (cl_vt.set_pipeline_state)(cl_ptr, live_gfx);
            (cl_vt.draw_instanced)(cl_ptr, 3, 1, 0, 0);
            (cl_vt.dispatch)(cl_ptr, 1, 1, 1);
        }
        let events_after_live_gfx = host.take_events();
        assert!(
            events_after_live_gfx
                .iter()
                .any(|e| matches!(e, HostEvent::Draw(args) if args.vertex_count == 3)),
            "live graphics PSO must execute after an unavailable graphics PSO: {events_after_live_gfx:?}"
        );
        assert!(
            !events_after_live_gfx
                .iter()
                .any(|e| matches!(e, HostEvent::Dispatch(_))),
            "unavailable compute PSO must remain skipped while live graphics PSO is active"
        );

        // Bind live compute PSO -> Dispatch executes normally; Close() returns S_OK!
        unsafe {
            (cl_vt.set_compute_root_signature)(cl_ptr, cs_rs);
            (cl_vt.set_pipeline_state)(cl_ptr, live_cs);
            (cl_vt.dispatch)(cl_ptr, 2, 1, 1);
            assert_eq!((cl_vt.close)(cl_ptr), S_OK);
        }
        let events_after_live_cs = host.take_events();
        assert!(
            events_after_live_cs
                .iter()
                .any(|e| matches!(e, HostEvent::Dispatch(args) if args.x == 2)),
            "live compute PSO must execute after an unavailable compute PSO"
        );

        let after_live = snapshot_gpu_execution_milestones().saturating_sub(before);
        assert_eq!(after_live.draw_calls, 1);
        assert_eq!(after_live.compute_dispatches, 1);
        assert_eq!(after_live.unavailable_pso_draws_skipped, 5);
        assert_eq!(after_live.unavailable_pso_dispatches_skipped, 4);
        assert_eq!(after_live.draw_calls_rejected, 0);
        assert_eq!(after_live.compute_dispatches_rejected, 0);
        assert_eq!(after_live.cmdlist_close_errors, 0);

        // Reset with NULL initial PSO clears both unavailable slots -> subsequent draw/dispatch
        // hits normal no-pipeline rejection, NOT unavailable-PSO skip.
        assert_eq!(
            unsafe { (cl_vt.reset)(cl_ptr, alloc_ptr, unavail_gfx) },
            S_OK
        );
        // Reset with initial_pso = unavail_gfx binds unavailable graphics PSO cleanly!
        let before_reset_check = snapshot_gpu_execution_milestones();
        unsafe { (cl_vt.draw_instanced)(cl_ptr, 3, 1, 0, 0) };
        let reset_init_delta =
            snapshot_gpu_execution_milestones().saturating_sub(before_reset_check);
        assert_eq!(reset_init_delta.unavailable_pso_draws_skipped, 1);
        assert_eq!(reset_init_delta.draw_calls_rejected, 0);

        // ClearState(NULL) clears unavailable slots -> DrawInstanced & Dispatch reject normally.
        let before_clear = snapshot_gpu_execution_milestones();
        unsafe {
            (cl_vt.clear_state)(cl_ptr, std::ptr::null_mut());
            (cl_vt.draw_instanced)(cl_ptr, 3, 1, 0, 0);
            (cl_vt.dispatch)(cl_ptr, 1, 1, 1);
        }
        let clear_delta = snapshot_gpu_execution_milestones().saturating_sub(before_clear);
        assert_eq!(clear_delta.unavailable_pso_draws_skipped, 0);
        assert_eq!(clear_delta.unavailable_pso_dispatches_skipped, 0);
        assert_eq!(clear_delta.draw_calls_rejected, 1);
        assert_eq!(clear_delta.compute_dispatches_rejected, 1);

        // ClearState(unavail_cs) binds unavailable compute PSO cleanly!
        let before_clear_bind = snapshot_gpu_execution_milestones();
        unsafe {
            (cl_vt.clear_state)(cl_ptr, unavail_cs);
            (cl_vt.dispatch)(cl_ptr, 1, 1, 1);
            assert_eq!((cl_vt.close)(cl_ptr), S_OK);
        }
        let clear_bind_delta =
            snapshot_gpu_execution_milestones().saturating_sub(before_clear_bind);
        assert_eq!(clear_bind_delta.unavailable_pso_dispatches_skipped, 1);
        assert_eq!(clear_bind_delta.compute_dispatches_rejected, 0);

        // Reset(NULL) also clears unavailable slots.
        let before_null_reset = snapshot_gpu_execution_milestones();
        unsafe {
            assert_eq!((cl_vt.reset)(cl_ptr, alloc_ptr, std::ptr::null_mut()), S_OK);
            (cl_vt.draw_instanced)(cl_ptr, 3, 1, 0, 0);
            (cl_vt.dispatch)(cl_ptr, 1, 1, 1);
            assert_eq!((cl_vt.close)(cl_ptr), S_OK);
        }
        let null_reset_delta =
            snapshot_gpu_execution_milestones().saturating_sub(before_null_reset);
        assert_eq!(null_reset_delta.unavailable_pso_draws_skipped, 0);
        assert_eq!(null_reset_delta.unavailable_pso_dispatches_skipped, 0);
        assert_eq!(null_reset_delta.draw_calls_rejected, 1);
        assert_eq!(null_reset_delta.compute_dispatches_rejected, 1);

        for obj in [
            rt_tex,
            rtv_heap,
            arg_buf,
            sig_multi_dispatch,
            sig_multi_draw,
            sig_dispatch,
            sig_draw_idx,
            sig_draw,
            cl_ptr,
            alloc_ptr,
            unavail_cs,
            unavail_gfx,
            live_cs,
            live_gfx,
        ] {
            assert_eq!(unsafe { com_release(obj) }, 0);
        }
    });
}

#[test]
fn unavailable_pso_trace_child_mode() {
    if std::env::var_os("NYXIA_UNAVAILABLE_PSO_TRACE_CHILD").is_none() {
        return;
    }
    with_device(true, |_host, dev_ptr, cs_rs, gfx_rs| {
        let dvt = unsafe { &*(*(dev_ptr as *const ID3D12Device)).vtbl };
        let junk = [0xDEu8, 0xAD, 0xBE, 0xEF];

        let mut unavail_gfx: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_graphics_pipeline_state)(
                    dev_ptr,
                    &make_gfx_desc(gfx_rs, TRI_VS_DXIL, &junk),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut unavail_gfx,
                )
            },
            S_OK
        );
        let mut unavail_cs: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_compute_pipeline_state)(
                    dev_ptr,
                    &make_cs_desc(cs_rs, &junk),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut unavail_cs,
                )
            },
            S_OK
        );

        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_command_allocator)(
                    dev_ptr,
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
                    dev_ptr,
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    alloc_ptr,
                    std::ptr::null_mut(),
                    &IID_ID3D12GRAPHICS_COMMAND_LIST,
                    &mut cl_ptr,
                )
            },
            S_OK
        );
        let cl_vt = unsafe { &**(cl_ptr as *const *const ID3D12XboxGraphicsCommandListVtbl) };
        unsafe {
            (cl_vt.set_pipeline_state)(cl_ptr, unavail_gfx);
            (cl_vt.set_pipeline_state)(cl_ptr, unavail_cs);
            for _ in 0..20 {
                (cl_vt.draw_instanced)(cl_ptr, 3, 1, 0, 0);
                (cl_vt.dispatch)(cl_ptr, 1, 1, 1);
            }
            assert_eq!((cl_vt.close)(cl_ptr), S_OK);
        }

        // Also exercise a synthetic `ordinal: None` unavailable PSO directly.
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let no_ord = new_unavailable_pipeline(
            host,
            UnavailablePsoInfo {
                stage: PsoTraceStage::Vertex,
                ordinal: None,
                reason: "synthetic",
            },
        );
        assert_aligned_zeroed_pso(no_ord.as_void_ptr(), "synthetic_no_ord");

        for obj in [cl_ptr, alloc_ptr, unavail_cs, unavail_gfx] {
            assert_eq!(unsafe { com_release(obj) }, 0);
        }
    });
}

#[test]
fn unavailable_pso_emits_pso_diag_and_bounded_skip_trace_when_enabled() {
    let exe = std::env::current_exe().expect("test exe");
    let out = Command::new(exe)
        .arg("--exact")
        .arg("unavailable_pso_trace_child_mode")
        .arg("--nocapture")
        .env("NYXIA_TRACE_D3D12", "1")
        .env("NYXIA_UNAVAILABLE_PSO_TRACE_CHILD", "1")
        .output()
        .expect("spawn child");
    assert!(
        out.status.success(),
        "child failed: status={:?}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    let pso_lines: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("[nyxia-d3d12] pso "))
        .collect();
    assert!(
        pso_lines.len() >= 2,
        "expected existing pso diag lines to still emit on Xbox fallback; stderr:\n{stderr}"
    );
    let skip_lines: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("[nyxia-d3d12] unavailable_pso_skipped "))
        .collect();
    assert_eq!(
        skip_lines.len(),
        32,
        "expected exactly 32 capped unavailable_pso_skipped lines; stderr:\n{stderr}"
    );
    assert!(
        skip_lines
            .iter()
            .any(|l| l.contains("op=draw ordinal=1 stage=pixel reason=")),
        "expected correlated draw skip line with ordinal=1; lines:\n{skip_lines:#?}"
    );
    assert!(
        skip_lines
            .iter()
            .any(|l| l.contains("op=dispatch ordinal=2 stage=compute reason=")),
        "expected correlated dispatch skip line with ordinal=2; lines:\n{skip_lines:#?}"
    );
    assert!(
        skip_lines.iter().all(|l| !l.contains("0x")),
        "unavailable_pso_skipped lines must be address-free"
    );
}
