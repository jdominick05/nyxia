//! Clean-room synthetic tests for `ID3D12Device2::CreatePipelineState` (slot 47, issue #226).
//!
//! All pointers, descriptors, GUIDs, shaders, and host recordings are synthetic; no live data is
//! used.

use nyxia_d3d12::nyxia_guest_fn_ptr;
use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of, transmute};
use std::process::Command;
use std::sync::{Arc, Mutex};

use gantry_host_api::HostGpu;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    CompareOp, Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::error::{GpuError, GpuResult};
use gantry_host_api::handle::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
    HeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{
    BlendFactor, BlendOp, ColorWriteMask, ComputePipelineDesc, CullMode, DepthState, FillMode,
    FrontFace, GraphicsPipelineDesc, PrimitiveTopology, RasterState, RootSignatureDesc,
    StencilState, VertexElement, VertexFormat,
};
use gantry_host_api::resource::{
    BufferDesc, Format, GpuAddress, MappedRange, MemoryHeapDesc, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};

use nyxia_d3d12::com::{
    E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_POINTER, GUID, HRESULT, IID_ID3D12DEVICE11,
    IID_ID3D12PIPELINE_STATE, IID_ID3D12ROOT_SIGNATURE, IUnknownVtbl, S_OK,
};
use nyxia_d3d12::device::ID3D12Device;
use nyxia_d3d12::pipeline::{ID3D12PipelineState, PipelineKind};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::trace::{guid_to_bytes, snapshot_gpu_execution_milestones};
use nyxia_d3d12::types::{
    D3D12_BLEND_DESC, D3D12_CACHED_PIPELINE_STATE, D3D12_DEPTH_STENCIL_DESC,
    D3D12_DEPTH_STENCIL_DESC1, D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_INPUT_ELEMENT_DESC,
    D3D12_INPUT_LAYOUT_DESC, D3D12_PIPELINE_STATE_STREAM_DESC, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SERIALIZED_ROOT_SIGNATURE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE, D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH, D3D12_RASTERIZER_DESC,
    D3D12_RENDER_TARGET_BLEND_DESC, D3D12_RT_FORMAT_ARRAY, D3D12_SHADER_BYTECODE,
    D3D12_STREAM_OUTPUT_DESC, DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32G32B32_FLOAT,
    DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use nyxia_d3d12::{
    D3D12RuntimeContext, FrameSink, win64_d3d12_create_device, win64_d3d12_xbox_create_device,
};

const FILL_CS_DXIL: &[u8] = include_bytes!("fixtures/fill_cs_6_0.dxil");
const TRI_VS_DXIL: &[u8] = include_bytes!("fixtures/tri_vs_6_0.dxil");
const TRI_PS_DXIL: &[u8] = include_bytes!("fixtures/tri_ps_6_0.dxil");

#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct StreamSubobject<T> {
    ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
    inner: T,
}

impl<T> StreamSubobject<T> {
    fn new(ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, inner: T) -> Self {
        Self { ty, inner }
    }
}

/// 8-byte-aligned byte buffer for assembling synthetic subobject streams.
#[repr(align(8))]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Align8([u8; 8]);

/// Serializes tests that create pipelines or assert deltas on the process-global PSO milestone counters.
static MILESTONE_LOCK: Mutex<()> = Mutex::new(());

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
        // SAFETY: `self.words` holds `needed_words * 8 >= new_len` contiguous initialized bytes.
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
        // Align cursor to 8 bytes first.
        let pad = (8 - (self.byte_len % 8)) % 8;
        if pad != 0 {
            self.push_raw_bytes(&vec![0u8; pad]);
        }
        let sub = StreamSubobject::new(ty, inner);
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&sub as *const StreamSubobject<T>).cast::<u8>(),
                size_of::<StreamSubobject<T>>(),
            )
        };
        self.push_raw_bytes(bytes)
    }

    fn push_unpadded_tail<T: Copy>(
        &mut self,
        ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
        inner: T,
        payload_align: usize,
    ) -> &mut Self {
        let pad = (8 - (self.byte_len % 8)) % 8;
        if pad != 0 {
            self.push_raw_bytes(&vec![0u8; pad]);
        }
        self.push_raw_bytes(&ty.to_le_bytes());
        let align_pad = (payload_align - (self.byte_len % payload_align)) % payload_align;
        if align_pad != 0 {
            self.push_raw_bytes(&vec![0u8; align_pad]);
        }
        let bytes = unsafe {
            std::slice::from_raw_parts((&inner as *const T).cast::<u8>(), size_of::<T>())
        };
        self.push_raw_bytes(bytes)
    }

    fn desc(&mut self) -> D3D12_PIPELINE_STATE_STREAM_DESC {
        D3D12_PIPELINE_STATE_STREAM_DESC {
            size_in_bytes: self.byte_len,
            p_pipeline_state_subobject_stream: self.words.as_mut_ptr() as *mut c_void,
        }
    }

    fn desc_with_len(&mut self, len: usize) -> D3D12_PIPELINE_STATE_STREAM_DESC {
        D3D12_PIPELINE_STATE_STREAM_DESC {
            size_in_bytes: len,
            p_pipeline_state_subobject_stream: self.words.as_mut_ptr() as *mut c_void,
        }
    }
}

type Slot47Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        *const D3D12_PIPELINE_STATE_STREAM_DESC,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT
);
type Slot16Fn = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(
        *mut c_void,
        u32,
        *const c_void,
        usize,
        *const GUID,
        *mut *mut c_void,
    ) -> HRESULT
);

macro_rules! slot_fn {
    ($dev:expr, $slot:expr, $ty:ty) => {{
        let vtbl = unsafe { *($dev as *const *const usize) };
        let raw = unsafe { *vtbl.add($slot) };
        assert_ne!(raw, 0, "slot {} pointer must be non-null", $slot);
        unsafe { transmute::<usize, $ty>(raw) }
    }};
}

fn bogus_guid() -> GUID {
    GUID::new(0x1357_2468, 0xaaaa, 0xbbbb, [9, 8, 7, 6, 5, 4, 3, 2])
}

#[derive(Clone, Debug)]
struct RecordedGraphics {
    vertices: Vec<VertexElement>,
    topology: PrimitiveTopology,
    render_targets: Vec<(
        Format,
        bool,
        BlendFactor,
        BlendFactor,
        BlendOp,
        ColorWriteMask,
    )>,
    depth_format: Option<Format>,
    depth: DepthState,
    stencil: Option<StencilState>,
    raster: RasterState,
    sample_count: u32,
}

struct RecordingHost {
    inner: MockHost,
    features: Features,
    compute_count: Mutex<usize>,
    graphics: Mutex<Vec<RecordedGraphics>>,
    fail_create: Mutex<Option<GpuError>>,
}

impl RecordingHost {
    fn new() -> Self {
        let features = *MockHost::new().features();
        Self::with_features(features)
    }

    fn with_depth_bounds() -> Self {
        let mut features = *MockHost::new().features();
        features.depth_bounds = true;
        Self::with_features(features)
    }

    fn with_features(features: Features) -> Self {
        Self {
            inner: MockHost::new(),
            features,
            compute_count: Mutex::new(0),
            graphics: Mutex::new(Vec::new()),
            fail_create: Mutex::new(None),
        }
    }

    fn set_fail_create(&self, err: Option<GpuError>) {
        *self.fail_create.lock().unwrap() = err;
    }

    fn compute_count(&self) -> usize {
        *self.compute_count.lock().unwrap()
    }

    fn graphics(&self) -> Vec<RecordedGraphics> {
        self.graphics.lock().unwrap().clone()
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
        &self.features
    }
    fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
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
        self.graphics.lock().unwrap().push(RecordedGraphics {
            vertices: desc.vertices.to_vec(),
            topology: desc.topology,
            render_targets: desc
                .render_targets
                .iter()
                .map(|rt| {
                    (
                        rt.format,
                        rt.blend.enabled,
                        rt.blend.src,
                        rt.blend.dst,
                        rt.blend.op,
                        rt.write_mask,
                    )
                })
                .collect(),
            depth_format: desc.depth_format,
            depth: desc.depth,
            stencil: desc.depth.stencil,
            raster: desc.raster,
            sample_count: desc.sample_count,
        });
        if let Some(err) = *self.fail_create.lock().unwrap() {
            return Err(err);
        }
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        *self.compute_count.lock().unwrap() += 1;
        if let Some(err) = *self.fail_create.lock().unwrap() {
            return Err(err);
        }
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
}

unsafe fn com_release(ptr: *mut c_void) -> u32 {
    let vtbl = unsafe { *(ptr as *const *const IUnknownVtbl) };
    unsafe { ((*vtbl).release)(ptr) }
}

fn create_root_sig(dev_ptr: *mut c_void, params: Vec<RootParamMeta>) -> *mut c_void {
    let encoded = NyrsRootSignature {
        parameters: params,
        static_samplers: Vec::new(),
    }
    .encode();
    let f16: Slot16Fn = slot_fn!(dev_ptr, 16usize, Slot16Fn);
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        f16(
            dev_ptr,
            0,
            encoded.as_ptr() as *const c_void,
            encoded.len(),
            &IID_ID3D12ROOT_SIGNATURE,
            &mut rs_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!rs_ptr.is_null());
    rs_ptr
}

fn bytecode(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        shader_bytecode: bytes.as_ptr() as *const c_void,
        byte_length: bytes.len(),
    }
}

fn with_device<R>(
    xbox: bool,
    f: impl FnOnce(Arc<RecordingHost>, *mut c_void, Slot47Fn, *mut c_void, *mut c_void) -> R,
) -> R {
    with_device_host(Arc::new(RecordingHost::new()), xbox, f)
}

fn with_device_host<R>(
    host: Arc<RecordingHost>,
    xbox: bool,
    f: impl FnOnce(Arc<RecordingHost>, *mut c_void, Slot47Fn, *mut c_void, *mut c_void) -> R,
) -> R {
    let ctx = D3D12RuntimeContext::new(host.clone(), Arc::new(FrameSink::new()), None);
    let _guard = ctx.enter();
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    let hr = if xbox {
        let riid = guid_to_bytes(&IID_ID3D12DEVICE11);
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
                0xB000,
                &IID_ID3D12DEVICE11,
                &mut dev_ptr,
            )
        }
    };
    assert_eq!(hr, S_OK);
    // These tests assert the descriptors forwarded to the host at create time, so they run the
    // diagnostic eager mode (NYXIA_EAGER_PIPELINES=1 equivalent).
    unsafe { &*(dev_ptr as *const ID3D12Device) }
        .state
        .set_eager_pipelines(true);
    let f47: Slot47Fn = slot_fn!(dev_ptr, 47usize, Slot47Fn);
    let cs_rs = create_root_sig(
        dev_ptr,
        vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
    );
    let gfx_rs = create_root_sig(
        dev_ptr,
        vec![RootParamMeta::Cbv {
            shader_register: 0,
            register_space: 0,
        }],
    );
    let out = f(host, dev_ptr, f47, cs_rs, gfx_rs);
    unsafe {
        com_release(gfx_rs);
        com_release(cs_rs);
        com_release(dev_ptr);
    }
    out
}

#[test]
fn pipeline_stream_abi_layout_assertions() {
    assert_eq!(size_of::<D3D12_PIPELINE_STATE_STREAM_DESC>(), 16);
    assert_eq!(align_of::<D3D12_PIPELINE_STATE_STREAM_DESC>(), 8);
    assert_eq!(size_of::<D3D12_RT_FORMAT_ARRAY>(), 36);
    assert_eq!(align_of::<D3D12_RT_FORMAT_ARRAY>(), 4);
    assert_eq!(size_of::<D3D12_CACHED_PIPELINE_STATE>(), 16);
    assert_eq!(align_of::<D3D12_CACHED_PIPELINE_STATE>(), 8);
    assert_eq!(size_of::<D3D12_DEPTH_STENCIL_DESC>(), 52);
    assert_eq!(align_of::<D3D12_DEPTH_STENCIL_DESC>(), 4);
    assert_eq!(size_of::<D3D12_DEPTH_STENCIL_DESC1>(), 56);
    assert_eq!(align_of::<D3D12_DEPTH_STENCIL_DESC1>(), 4);
    assert_eq!(size_of::<D3D12_BLEND_DESC>(), 328);
    assert_eq!(align_of::<D3D12_BLEND_DESC>(), 4);
    assert_eq!(size_of::<D3D12_RENDER_TARGET_BLEND_DESC>(), 40);
    assert_eq!(align_of::<D3D12_RENDER_TARGET_BLEND_DESC>(), 4);
    assert_eq!(size_of::<D3D12_RASTERIZER_DESC>(), 44);
    assert_eq!(align_of::<D3D12_RASTERIZER_DESC>(), 4);
    assert_eq!(size_of::<D3D12_SHADER_BYTECODE>(), 16);
    assert_eq!(align_of::<D3D12_SHADER_BYTECODE>(), 8);
    assert_eq!(size_of::<D3D12_INPUT_LAYOUT_DESC>(), 16);
    assert_eq!(align_of::<D3D12_INPUT_LAYOUT_DESC>(), 8);
    assert_eq!(size_of::<DXGI_SAMPLE_DESC>(), 8);
    assert_eq!(align_of::<DXGI_SAMPLE_DESC>(), 4);

    // Subobject inner offsets and total 8-byte-aligned sizes.
    assert_eq!(offset_of!(StreamSubobject<*mut c_void>, inner), 8);
    assert_eq!(size_of::<StreamSubobject<*mut c_void>>(), 16);
    assert_eq!(offset_of!(StreamSubobject<D3D12_SHADER_BYTECODE>, inner), 8);
    assert_eq!(size_of::<StreamSubobject<D3D12_SHADER_BYTECODE>>(), 24);
    assert_eq!(offset_of!(StreamSubobject<D3D12_BLEND_DESC>, inner), 4);
    assert_eq!(size_of::<StreamSubobject<D3D12_BLEND_DESC>>(), 336);
    assert_eq!(offset_of!(StreamSubobject<u32>, inner), 4);
    assert_eq!(size_of::<StreamSubobject<u32>>(), 8);
    assert_eq!(offset_of!(StreamSubobject<D3D12_RT_FORMAT_ARRAY>, inner), 4);
    assert_eq!(size_of::<StreamSubobject<D3D12_RT_FORMAT_ARRAY>>(), 40);
    assert_eq!(offset_of!(StreamSubobject<DXGI_SAMPLE_DESC>, inner), 4);
    assert_eq!(size_of::<StreamSubobject<DXGI_SAMPLE_DESC>>(), 16);
    assert_eq!(
        offset_of!(StreamSubobject<D3D12_DEPTH_STENCIL_DESC1>, inner),
        4
    );
    assert_eq!(size_of::<StreamSubobject<D3D12_DEPTH_STENCIL_DESC1>>(), 64);
}

#[test]
fn valid_compute_streams_minimal_and_noncanonical_order() {
    let _milestone_guard = MILESTONE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for xbox in [false, true] {
        with_device(xbox, |host, dev_ptr, f47, cs_rs, _gfx_rs| {
            let before = snapshot_gpu_execution_milestones();

            // Minimal compute stream.
            let mut b1 = StreamBuilder::new();
            b1.push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, cs_rs)
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
                    bytecode(FILL_CS_DXIL),
                );
            let d1 = b1.desc();
            let mut pso1: *mut c_void = std::ptr::null_mut();
            let hr = unsafe { f47(dev_ptr, &d1, &IID_ID3D12PIPELINE_STATE, &mut pso1) };
            assert_eq!(hr, S_OK);
            assert!(!pso1.is_null());
            let obj1 = unsafe { &*(pso1 as *const ID3D12PipelineState) };
            assert!(matches!(obj1.state.kind, PipelineKind::Compute(_)));
            unsafe { com_release(pso1) };

            let mid = snapshot_gpu_execution_milestones();
            assert_eq!(
                mid.successful_compute_psos
                    .saturating_sub(before.successful_compute_psos),
                1
            );

            // Non-canonical order with NODE_MASK, CACHED_PSO (null/0), FLAGS.
            let mut b2 = StreamBuilder::new();
            b2.push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, 0u32)
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO,
                    D3D12_CACHED_PIPELINE_STATE::default(),
                )
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
                    bytecode(FILL_CS_DXIL),
                )
                .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK, 1u32)
                .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, cs_rs);
            let d2 = b2.desc();
            let mut pso2: *mut c_void = std::ptr::null_mut();
            let hr2 = unsafe { f47(dev_ptr, &d2, &IID_ID3D12PIPELINE_STATE, &mut pso2) };
            assert_eq!(hr2, S_OK);
            assert!(!pso2.is_null());
            unsafe { com_release(pso2) };
            assert_eq!(host.compute_count(), 2);
        });
    }
}

#[test]
fn valid_graphics_streams_defaults_explicit_ds1_and_tight_tail() {
    let _milestone_guard = MILESTONE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for xbox in [false, true] {
        with_device(xbox, |host, dev_ptr, f47, _cs_rs, gfx_rs| {
            let before = snapshot_gpu_execution_milestones();

            // 1. Minimal graphics stream with defaults.
            let rts = D3D12_RT_FORMAT_ARRAY {
                rt_formats: [
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                ],
                num_render_targets: 1,
            };
            let mut b1 = StreamBuilder::new();
            b1.push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, gfx_rs)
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
            let d1 = b1.desc();
            let mut pso1: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe { f47(dev_ptr, &d1, &IID_ID3D12PIPELINE_STATE, &mut pso1) },
                S_OK
            );
            let obj1 = unsafe { &*(pso1 as *const ID3D12PipelineState) };
            assert!(matches!(obj1.state.kind, PipelineKind::Graphics(_)));
            unsafe { com_release(pso1) };

            let mid = snapshot_gpu_execution_milestones();
            assert_eq!(
                mid.successful_graphics_psos
                    .saturating_sub(before.successful_graphics_psos),
                1
            );

            let g1 = &host.graphics()[0];
            assert_eq!(g1.sample_count, 1);
            assert_eq!(g1.topology, PrimitiveTopology::TriangleList);
            assert_eq!(g1.raster.fill, FillMode::Solid);
            assert_eq!(g1.raster.cull, CullMode::Back);
            assert!(!g1.depth.test);
            assert_eq!(g1.render_targets[0].0, Format::R8G8B8A8Unorm);

            // 2. Full explicit optional subobjects (exercises BLEND 328->336, RT_FORMATS 40, SAMPLE_DESC 16).
            let mut blend = D3D12_BLEND_DESC::default();
            blend.render_target[0] = D3D12_RENDER_TARGET_BLEND_DESC {
                blend_enable: 1,
                src_blend: 5,  // SRC_ALPHA
                dest_blend: 6, // INV_SRC_ALPHA
                blend_op: 1,   // ADD
                render_target_write_mask: 0x7,
                ..Default::default()
            };
            let raster = D3D12_RASTERIZER_DESC {
                fill_mode: 2, // WIREFRAME
                cull_mode: 1, // NONE
                front_counter_clockwise: 1,
                ..Default::default()
            };
            let ds = D3D12_DEPTH_STENCIL_DESC {
                depth_enable: 1,
                depth_write_mask: 1,
                depth_func: 2, // LESS
                stencil_enable: 1,
                stencil_read_mask: 0xAA,
                stencil_write_mask: 0x55,
                ..Default::default()
            };
            let elem = D3D12_INPUT_ELEMENT_DESC {
                semantic_name: b"POSITION\0".as_ptr(),
                semantic_index: 0,
                format: DXGI_FORMAT_R32G32B32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            };
            let il = D3D12_INPUT_LAYOUT_DESC {
                input_element_descs: &elem,
                num_elements: 1,
            };
            let rts2 = D3D12_RT_FORMAT_ARRAY {
                rt_formats: [
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                    DXGI_FORMAT_UNKNOWN,
                ],
                num_render_targets: 1,
            };
            let mut b2 = StreamBuilder::new();
            b2.push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, gfx_rs)
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
                    bytecode(TRI_VS_DXIL),
                )
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
                    bytecode(TRI_PS_DXIL),
                )
                .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, blend)
                .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, 0x0Fu32)
                .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, raster)
                .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, ds)
                .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, il)
                .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, 0u32)
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                    D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE,
                )
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                    rts2,
                )
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                    DXGI_FORMAT_D24_UNORM_S8_UINT,
                )
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
                    DXGI_SAMPLE_DESC {
                        count: 4,
                        quality: 0,
                    },
                )
                .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK, 1u32)
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO,
                    D3D12_CACHED_PIPELINE_STATE::default(),
                )
                .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, 0u32);
            let d2 = b2.desc();
            let mut pso2: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe { f47(dev_ptr, &d2, &IID_ID3D12PIPELINE_STATE, &mut pso2) },
                S_OK
            );
            unsafe { com_release(pso2) };

            let g2 = &host.graphics()[1];
            assert_eq!(g2.sample_count, 4);
            assert_eq!(g2.topology, PrimitiveTopology::LineList);
            assert_eq!(g2.depth_format, Some(Format::D24UnormS8Uint));
            assert!(g2.depth.test);
            assert_eq!(g2.depth.compare, CompareOp::Less);
            let stencil = g2.stencil.expect("stencil should be enabled");
            assert_eq!(stencil.read_mask, 0xAA);
            assert_eq!(stencil.write_mask, 0x55);
            assert_eq!(g2.raster.fill, FillMode::Wireframe);
            assert_eq!(g2.raster.cull, CullMode::None);
            assert_eq!(g2.raster.front_face, FrontFace::CounterClockwise);
            assert_eq!(g2.vertices.len(), 1);
            assert_eq!(g2.vertices[0].format, VertexFormat::Float32x3);
            assert_eq!(g2.render_targets[0].0, Format::R16G16B16A16Float);
            assert!(g2.render_targets[0].1);
            assert_eq!(g2.render_targets[0].2, BlendFactor::SrcAlpha);
            assert_eq!(g2.render_targets[0].3, BlendFactor::OneMinusSrcAlpha);
            assert_eq!(g2.render_targets[0].4, BlendOp::Add);
            assert_eq!(
                g2.render_targets[0].5,
                ColorWriteMask::from_bits(0x7).unwrap()
            );

            // 3. DEPTH_STENCIL1 with depth_bounds_test_enable = 0 and tight tail SAMPLE_DESC (no trailing 4B pad).
            let ds1 = D3D12_DEPTH_STENCIL_DESC1 {
                depth_enable: 1,
                depth_bounds_test_enable: 0,
                ..Default::default()
            };
            let mut b3 = StreamBuilder::new();
            b3.push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, gfx_rs)
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
                    bytecode(TRI_VS_DXIL),
                )
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
                    bytecode(TRI_PS_DXIL),
                )
                .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, ds1)
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                    rts,
                )
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                    DXGI_FORMAT_D24_UNORM_S8_UINT,
                )
                .push_unpadded_tail(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
                    DXGI_SAMPLE_DESC {
                        count: 2,
                        quality: 0,
                    },
                    4,
                );
            let d3 = b3.desc();
            let mut pso3: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe { f47(dev_ptr, &d3, &IID_ID3D12PIPELINE_STATE, &mut pso3) },
                S_OK
            );
            unsafe { com_release(pso3) };
            let g3 = &host.graphics()[2];
            assert!(g3.depth.test);
            assert_eq!(g3.sample_count, 2);
        });
    }
}

#[test]
fn validation_and_error_matrix() {
    let _milestone_guard = MILESTONE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    with_device(false, |host, dev_ptr, f47, cs_rs, gfx_rs| {
        let mut out: *mut c_void;

        // Null pp_pipeline_state -> E_POINTER.
        let mut valid_cs = StreamBuilder::new();
        valid_cs
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, cs_rs)
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
                bytecode(FILL_CS_DXIL),
            );
        let d_valid = valid_cs.desc();
        assert_eq!(
            unsafe {
                f47(
                    dev_ptr,
                    &d_valid,
                    &IID_ID3D12PIPELINE_STATE,
                    std::ptr::null_mut(),
                )
            },
            E_POINTER
        );

        // Misaligned pp_pipeline_state -> E_INVALIDARG.
        let mut unaligned_slot = [0usize; 3];
        let unaligned_out =
            unsafe { (unaligned_slot.as_mut_ptr() as *mut u8).add(1) as *mut *mut c_void };
        assert_eq!(
            unsafe { f47(dev_ptr, &d_valid, &IID_ID3D12PIPELINE_STATE, unaligned_out) },
            E_INVALIDARG
        );

        // Inactive this -> E_INVALIDARG, out zeroed.
        out = 0xDEADusize as *mut c_void;
        assert_eq!(
            unsafe {
                f47(
                    0x1000usize as *mut c_void,
                    &d_valid,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            },
            E_INVALIDARG
        );
        assert!(out.is_null());

        // Null desc, null stream ptr, zero size, misaligned stream ptr.
        assert_eq!(
            unsafe {
                f47(
                    dev_ptr,
                    std::ptr::null(),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            },
            E_INVALIDARG
        );
        let d_null_stream = D3D12_PIPELINE_STATE_STREAM_DESC {
            size_in_bytes: 16,
            p_pipeline_state_subobject_stream: std::ptr::null_mut(),
        };
        assert_eq!(
            unsafe { f47(dev_ptr, &d_null_stream, &IID_ID3D12PIPELINE_STATE, &mut out) },
            E_INVALIDARG
        );
        let d_zero_len = valid_cs.desc_with_len(0);
        assert_eq!(
            unsafe { f47(dev_ptr, &d_zero_len, &IID_ID3D12PIPELINE_STATE, &mut out) },
            E_INVALIDARG
        );
        let mut aligned_buf = [0u64; 8];
        for misalign in [1usize, 4usize] {
            let d_mis = D3D12_PIPELINE_STATE_STREAM_DESC {
                size_in_bytes: 16,
                p_pipeline_state_subobject_stream: unsafe {
                    (aligned_buf.as_mut_ptr() as *mut u8).add(misalign) as *mut c_void
                },
            };
            assert_eq!(
                unsafe { f47(dev_ptr, &d_mis, &IID_ID3D12PIPELINE_STATE, &mut out) },
                E_INVALIDARG
            );
        }

        // Truncated discriminant, truncated payload, dangling tail.
        for bad_len in [1usize, 2, 3, 20, 36] {
            let d = valid_cs.desc_with_len(bad_len);
            assert_eq!(
                unsafe { f47(dev_ptr, &d, &IID_ID3D12PIPELINE_STATE, &mut out) },
                E_INVALIDARG,
                "expected E_INVALIDARG for truncated len={bad_len}"
            );
        }
        let mut rt_trunc = StreamBuilder::new();
        rt_trunc.push_subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            D3D12_RT_FORMAT_ARRAY::default(),
        );
        let d_rt_trunc = rt_trunc.desc_with_len(32);
        assert_eq!(
            unsafe { f47(dev_ptr, &d_rt_trunc, &IID_ID3D12PIPELINE_STATE, &mut out) },
            E_INVALIDARG
        );
        let mut dangling = StreamBuilder::new();
        dangling
            .push_unpadded_tail(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
                DXGI_SAMPLE_DESC::default(),
                4,
            )
            .push_raw_bytes(&[0u8; 2]);
        let d_dang = dangling.desc();
        assert_eq!(
            unsafe { f47(dev_ptr, &d_dang, &IID_ID3D12PIPELINE_STATE, &mut out) },
            E_INVALIDARG
        );

        let expect_hr = |mut b: StreamBuilder, expected: HRESULT, label: &str| {
            let d = b.desc();
            let mut pso: *mut c_void = 0xDEADusize as *mut c_void;
            let hr = unsafe { f47(dev_ptr, &d, &IID_ID3D12PIPELINE_STATE, &mut pso) };
            assert_eq!(hr, expected, "{label}");
            assert!(pso.is_null(), "{label}: out pointer must be null on error");
        };

        // Duplicate subobjects -> E_INVALIDARG.
        let mut dup_cs = StreamBuilder::new();
        dup_cs
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
                bytecode(FILL_CS_DXIL),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
                bytecode(FILL_CS_DXIL),
            );
        expect_hr(dup_cs, E_INVALIDARG, "duplicate CS");

        let mut dup_flags = StreamBuilder::new();
        dup_flags
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, 0u32)
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, 0u32);
        expect_hr(dup_flags, E_INVALIDARG, "duplicate FLAGS");

        // Alias-family conflicts -> E_INVALIDARG (even against unsupported DS2/RS1).
        let mut ds_conflict = StreamBuilder::new();
        ds_conflict
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
                D3D12_DEPTH_STENCIL_DESC::default(),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
                D3D12_DEPTH_STENCIL_DESC1::default(),
            );
        expect_hr(ds_conflict, E_INVALIDARG, "DS + DS1 conflict");

        let mut ds2_conflict = StreamBuilder::new();
        ds2_conflict
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
                D3D12_DEPTH_STENCIL_DESC::default(),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2,
                [0u8; 60],
            );
        expect_hr(ds2_conflict, E_INVALIDARG, "DS + DS2 conflict");

        let mut rs_conflict = StreamBuilder::new();
        rs_conflict
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
                D3D12_RASTERIZER_DESC::default(),
            )
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1, [0u8; 44]);
        expect_hr(rs_conflict, E_INVALIDARG, "RS + RS1 conflict");

        // Mixed CS + graphics (including CS + GS verifying E_INVALIDARG beats E_NOTIMPL).
        let mut mixed_vs = StreamBuilder::new();
        mixed_vs
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
                bytecode(FILL_CS_DXIL),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
                bytecode(TRI_VS_DXIL),
            );
        expect_hr(mixed_vs, E_INVALIDARG, "CS + VS");

        let mut mixed_gs = StreamBuilder::new();
        mixed_gs
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
                bytecode(FILL_CS_DXIL),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
                bytecode(TRI_VS_DXIL),
            );
        expect_hr(mixed_gs, E_INVALIDARG, "CS + GS beats E_NOTIMPL");

        let mut mixed_rt = StreamBuilder::new();
        mixed_rt
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
                bytecode(FILL_CS_DXIL),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                D3D12_RT_FORMAT_ARRAY::default(),
            );
        expect_hr(mixed_rt, E_INVALIDARG, "CS + RT_FORMATS");

        // Missing required subobjects.
        let mut rs_only = StreamBuilder::new();
        rs_only.push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, cs_rs);
        expect_hr(rs_only, E_INVALIDARG, "RS only");

        let mut vs_only = StreamBuilder::new();
        vs_only
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, gfx_rs)
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
                bytecode(TRI_VS_DXIL),
            );
        expect_hr(vs_only, E_INVALIDARG, "VS without PS");

        let mut ps_only = StreamBuilder::new();
        ps_only
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, gfx_rs)
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
                bytecode(TRI_PS_DXIL),
            );
        expect_hr(ps_only, E_INVALIDARG, "PS without VS");

        let mut cs_no_rs = StreamBuilder::new();
        cs_no_rs.push_subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
            bytecode(FILL_CS_DXIL),
        );
        expect_hr(cs_no_rs, E_INVALIDARG, "CS without RS");

        let mut gfx_no_rs = StreamBuilder::new();
        gfx_no_rs
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
                bytecode(TRI_VS_DXIL),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
                bytecode(TRI_PS_DXIL),
            );
        expect_hr(gfx_no_rs, E_INVALIDARG, "GFX without RS");

        // Invalid payload invariants.
        let mut bad_il = StreamBuilder::new();
        bad_il.push_subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT,
            D3D12_INPUT_LAYOUT_DESC {
                input_element_descs: std::ptr::null(),
                num_elements: 1,
            },
        );
        expect_hr(
            bad_il,
            E_INVALIDARG,
            "INPUT_LAYOUT null ptr + nonzero count",
        );

        let mut bad_cache = StreamBuilder::new();
        bad_cache.push_subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO,
            D3D12_CACHED_PIPELINE_STATE {
                p_cached_blob: std::ptr::null(),
                cached_blob_size_in_bytes: 16,
            },
        );
        expect_hr(
            bad_cache,
            E_INVALIDARG,
            "CACHED_PSO null ptr + nonzero size",
        );

        let mut bad_rt = StreamBuilder::new();
        bad_rt.push_subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            D3D12_RT_FORMAT_ARRAY {
                rt_formats: [DXGI_FORMAT_UNKNOWN; 8],
                num_render_targets: 9,
            },
        );
        expect_hr(bad_rt, E_INVALIDARG, "num_render_targets > 8");

        let mut bad_sd = StreamBuilder::new();
        bad_sd.push_subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
            DXGI_SAMPLE_DESC {
                count: 0,
                quality: 0,
            },
        );
        expect_hr(bad_sd, E_INVALIDARG, "sample_desc.count == 0");

        for bad_topo in [0u32, 5u32] {
            let mut b = StreamBuilder::new();
            b.push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                bad_topo,
            );
            expect_hr(b, E_INVALIDARG, "invalid PRIMITIVE_TOPOLOGY");
        }

        // Unknown / reserved discriminants.
        for bad_ty in [23u32, 30u32, u32::MAX] {
            let mut b = StreamBuilder::new();
            b.push_subobject(bad_ty, 0u64);
            expect_hr(b, E_INVALIDARG, "unknown/reserved discriminant");
        }

        // Unsupported shader-stage subobjects with non-empty bytecode -> E_NOTIMPL.
        let dummy_bc = D3D12_SHADER_BYTECODE {
            shader_bytecode: 0x1000usize as *const c_void,
            byte_length: 16,
        };
        for ty in [
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
        ] {
            let mut b = StreamBuilder::new();
            b.push_subobject(ty, dummy_bc);
            expect_hr(b, E_NOTIMPL, "unsupported non-empty shader stage");
        }
        // Null bytecode pointer with non-zero length -> E_INVALIDARG.
        for ty in [
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
        ] {
            let mut b = StreamBuilder::new();
            b.push_subobject(
                ty,
                D3D12_SHADER_BYTECODE {
                    shader_bytecode: std::ptr::null(),
                    byte_length: 16,
                },
            );
            expect_hr(b, E_INVALIDARG, "null shader bytecode with non-zero len");
        }
        // Standalone empty DS/HS/GS/AS/MS without VS/PS/CS -> E_INVALIDARG.
        for ty in [
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
        ] {
            let mut b = StreamBuilder::new();
            b.push_subobject(ty, D3D12_SHADER_BYTECODE::default());
            expect_hr(b, E_INVALIDARG, "standalone empty optional shader stage");
        }
        // Empty DS/HS/GS/AS/MS inside a valid graphics stream are accepted.
        let mut gfx_with_empty_stages = StreamBuilder::new();
        let empty_rts = D3D12_RT_FORMAT_ARRAY {
            rt_formats: [
                DXGI_FORMAT_R8G8B8A8_UNORM,
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_UNKNOWN,
            ],
            num_render_targets: 1,
        };
        gfx_with_empty_stages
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
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS,
                D3D12_SHADER_BYTECODE::default(),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS,
                D3D12_SHADER_BYTECODE {
                    shader_bytecode: 0x2000usize as *const c_void,
                    byte_length: 0,
                },
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
                D3D12_SHADER_BYTECODE::default(),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                empty_rts,
            )
            // No stream output and no view instances, as the SDK's default stream states.
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT, [0u64; 4])
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING,
                [0u64; 3],
            );
        let d_empty_stages = gfx_with_empty_stages.desc();
        let mut pso_empty_stages: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                f47(
                    dev_ptr,
                    &d_empty_stages,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut pso_empty_stages,
                )
            },
            S_OK
        );
        assert!(!pso_empty_stages.is_null());
        unsafe { com_release(pso_empty_stages) };

        let mut ser_rs = StreamBuilder::new();
        ser_rs.push_subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SERIALIZED_ROOT_SIGNATURE,
            D3D12_SHADER_BYTECODE::default(),
        );
        expect_hr(ser_rs, E_NOTIMPL, "SERIALIZED_ROOT_SIGNATURE");
        let mut so = StreamBuilder::new();
        // One stream output entry.
        so.push_subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT,
            [0u64, 1, 0, 0],
        );
        expect_hr(so, E_NOTIMPL, "STREAM_OUTPUT");
        // One buffer stride; no rasterized stream (`D3D12_SO_NO_RASTERIZED_STREAM`).
        for (name, payload) in [
            ("STREAM_OUTPUT strides", [0u64, 0, 0, 1]),
            (
                "STREAM_OUTPUT rasterized",
                [0, 0, 0, u64::from(u32::MAX) << 32],
            ),
        ] {
            let mut so = StreamBuilder::new();
            so.push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT, payload);
            expect_hr(so, E_NOTIMPL, name);
        }
        for (name, payload) in [
            ("VIEW_INSTANCING", [1u64, 0, 0]),
            ("VIEW_INSTANCING flags", [0, 0, 1]),
        ] {
            let mut vi = StreamBuilder::new();
            vi.push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING, payload);
            expect_hr(vi, E_NOTIMPL, name);
        }
        let mut ds2 = StreamBuilder::new();
        ds2.push_subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2,
            [0u8; 60],
        );
        expect_hr(ds2, E_NOTIMPL, "DEPTH_STENCIL2");
        let mut rs1 = StreamBuilder::new();
        rs1.push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1, [0u8; 44]);
        expect_hr(rs1, E_NOTIMPL, "RASTERIZER1");
        let mut rs2 = StreamBuilder::new();
        rs2.push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2, [0u8; 40]);
        expect_hr(rs2, E_NOTIMPL, "RASTERIZER2");
        let mut ds1_bounds = StreamBuilder::new();
        ds1_bounds.push_subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
            D3D12_DEPTH_STENCIL_DESC1 {
                depth_bounds_test_enable: 1,
                ..Default::default()
            },
        );
        expect_hr(
            ds1_bounds,
            E_NOTIMPL,
            "DEPTH_STENCIL1 with depth bounds and no DSV",
        );
        for cut in [1u32, 2u32] {
            let mut b = StreamBuilder::new();
            b.push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, cut);
            expect_hr(b, E_NOTIMPL, "nonzero IB_STRIP_CUT_VALUE");
        }
        let mut patch = StreamBuilder::new();
        patch.push_subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH,
        );
        expect_hr(patch, E_NOTIMPL, "PATCH topology");

        // Bogus riid -> E_NOINTERFACE, null out pointer; null riid -> S_OK.
        let bad_iid = bogus_guid();
        let mut pso_bad_iid: *mut c_void = 0xDEADusize as *mut c_void;
        assert_eq!(
            unsafe { f47(dev_ptr, &d_valid, &bad_iid, &mut pso_bad_iid) },
            E_NOINTERFACE
        );
        assert!(pso_bad_iid.is_null());

        let mut pso_null_iid: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { f47(dev_ptr, &d_valid, std::ptr::null(), &mut pso_null_iid) },
            S_OK
        );
        assert!(!pso_null_iid.is_null());
        unsafe { com_release(pso_null_iid) };

        // Shader compile failure & host pipeline error -> E_FAIL, milestone delta == 0.
        let before = snapshot_gpu_execution_milestones();
        let junk = [0xDEu8, 0xAD, 0xBE, 0xEF];
        let mut bad_shader = StreamBuilder::new();
        bad_shader
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, cs_rs)
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS, bytecode(&junk));
        expect_hr(bad_shader, E_FAIL, "shader compile failure");

        host.set_fail_create(Some(GpuError::InvalidArgument("synthetic failure")));
        expect_hr(valid_cs, E_FAIL, "host pipeline failure");
        host.set_fail_create(None);

        let after = snapshot_gpu_execution_milestones();
        assert_eq!(
            after.saturating_sub(before).total_successful_psos(),
            0,
            "failed PSO creations must not increment milestones"
        );
    });
}

#[test]
fn slot47_trace_child_mode() {
    if std::env::var_os("NYXIA_SLOT47_TRACE_CHILD").is_none() {
        return;
    }
    let _milestone_guard = MILESTONE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    with_device(false, |_host, dev_ptr, f47, cs_rs, gfx_rs| {
        let mut b_cs = StreamBuilder::new();
        b_cs.push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, cs_rs)
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
                bytecode(FILL_CS_DXIL),
            );
        let d_cs = b_cs.desc();
        let mut pso_cs: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { f47(dev_ptr, &d_cs, &IID_ID3D12PIPELINE_STATE, &mut pso_cs) },
            S_OK
        );
        unsafe { com_release(pso_cs) };

        let mut b_gfx = StreamBuilder::new();
        b_gfx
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
                D3D12_RT_FORMAT_ARRAY {
                    rt_formats: [
                        DXGI_FORMAT_R8G8B8A8_UNORM,
                        DXGI_FORMAT_UNKNOWN,
                        DXGI_FORMAT_UNKNOWN,
                        DXGI_FORMAT_UNKNOWN,
                        DXGI_FORMAT_UNKNOWN,
                        DXGI_FORMAT_UNKNOWN,
                        DXGI_FORMAT_UNKNOWN,
                        DXGI_FORMAT_UNKNOWN,
                    ],
                    num_render_targets: 1,
                },
            );
        let d_gfx = b_gfx.desc();
        let mut pso_gfx: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { f47(dev_ptr, &d_gfx, &IID_ID3D12PIPELINE_STATE, &mut pso_gfx) },
            S_OK
        );
        unsafe { com_release(pso_gfx) };
    });
}

#[test]
fn slot47_emits_bounded_trace_and_pso_diag_when_enabled() {
    let exe = std::env::current_exe().expect("current test binary path");
    let output = Command::new(exe)
        .args([
            "--exact",
            "slot47_trace_child_mode",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("NYXIA_SLOT47_TRACE_CHILD", "1")
        .env("NYXIA_TRACE_D3D12", "1")
        .output()
        .expect("spawn slot-47 trace child");
    assert!(
        output.status.success(),
        "child failed: status={:?}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("[nyxia-d3d12] CreatePipelineState(slot=47,"),
        "missing slot-47 trace line in stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("kind=compute") && stderr.contains("kind=graphics"),
        "missing compute/graphics kind tokens in stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("stage=compute") && stderr.contains("category=ok"),
        "missing compute pso diag line in stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("stage=vertex") && stderr.contains("stage=pixel"),
        "missing vertex/pixel pso diag lines in stderr:\n{stderr}"
    );
}

#[test]
fn slot47_depth_only_stream_accepts_absent_or_empty_ps_and_rejects_invalid_combos() {
    let _milestone_guard = MILESTONE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    with_device(false, |host, dev_ptr, f47, _cs_rs, gfx_rs| {
        let before = snapshot_gpu_execution_milestones();

        // 1. Absent PS + valid DSV (D32_FLOAT) + 0 RTs -> S_OK.
        let mut depth_only = StreamBuilder::new();
        depth_only
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, gfx_rs)
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
                bytecode(TRI_VS_DXIL),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                DXGI_FORMAT_D32_FLOAT,
            );
        let d_depth_only = depth_only.desc();
        let mut pso: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { f47(dev_ptr, &d_depth_only, &IID_ID3D12PIPELINE_STATE, &mut pso) },
            S_OK
        );
        assert!(!pso.is_null());
        unsafe { com_release(pso) };

        // 2. Empty PS bytecode (null+0 and non-null+0) with valid DSV behaves as absent -> S_OK.
        for empty_ps in [
            D3D12_SHADER_BYTECODE {
                shader_bytecode: std::ptr::null(),
                byte_length: 0,
            },
            D3D12_SHADER_BYTECODE {
                shader_bytecode: TRI_PS_DXIL.as_ptr() as *const c_void,
                byte_length: 0,
            },
        ] {
            let mut b = StreamBuilder::new();
            b.push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, gfx_rs)
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
                    bytecode(TRI_VS_DXIL),
                )
                .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, empty_ps)
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                    DXGI_FORMAT_D32_FLOAT,
                );
            let d = b.desc();
            let mut out: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe { f47(dev_ptr, &d, &IID_ID3D12PIPELINE_STATE, &mut out) },
                S_OK
            );
            assert!(!out.is_null());
            unsafe { com_release(out) };
        }

        let recorded = host.graphics();
        assert_eq!(recorded.len(), 3);
        for rec in &recorded {
            assert_eq!(rec.depth_format, Some(Format::D32Float));
            assert!(rec.render_targets.is_empty());
            assert!(!rec.depth.depth_bounds_test);
        }

        // 3. Absent PS without DSV -> E_INVALIDARG (missing_ps).
        let mut no_dsv = StreamBuilder::new();
        no_dsv
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, gfx_rs)
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
                bytecode(TRI_VS_DXIL),
            );
        let d_no_dsv = no_dsv.desc();
        let mut out: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { f47(dev_ptr, &d_no_dsv, &IID_ID3D12PIPELINE_STATE, &mut out) },
            E_INVALIDARG
        );
        assert!(out.is_null());

        // 4. Absent PS with non-depth DSV -> E_INVALIDARG (missing_ps).
        let mut bad_dsv = StreamBuilder::new();
        bad_dsv
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, gfx_rs)
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
                bytecode(TRI_VS_DXIL),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                DXGI_FORMAT_R8G8B8A8_UNORM,
            );
        let d_bad_dsv = bad_dsv.desc();
        assert_eq!(
            unsafe { f47(dev_ptr, &d_bad_dsv, &IID_ID3D12PIPELINE_STATE, &mut out) },
            E_INVALIDARG
        );

        // 5. Absent PS with valid DSV but num_render_targets > 0 -> E_INVALIDARG (missing_ps).
        let rts = D3D12_RT_FORMAT_ARRAY {
            rt_formats: [
                DXGI_FORMAT_R8G8B8A8_UNORM,
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_UNKNOWN,
                DXGI_FORMAT_UNKNOWN,
            ],
            num_render_targets: 1,
        };
        let mut with_rt = StreamBuilder::new();
        with_rt
            .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, gfx_rs)
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
                bytecode(TRI_VS_DXIL),
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                DXGI_FORMAT_D32_FLOAT,
            )
            .push_subobject(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
                rts,
            );
        let d_with_rt = with_rt.desc();
        assert_eq!(
            unsafe { f47(dev_ptr, &d_with_rt, &IID_ID3D12PIPELINE_STATE, &mut out) },
            E_INVALIDARG
        );

        let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
        assert!(delta.successful_graphics_psos >= 3);
        assert!(delta.pso_stream_rejects_missing_ps >= 3);
        assert!(
            delta.pso_stream_rejects >= delta.pso_stream_rejects_missing_ps,
            "total rejects ({}) must cover missing_ps rejects ({})",
            delta.pso_stream_rejects,
            delta.pso_stream_rejects_missing_ps
        );
    });
}

#[test]
fn slot47_depth_stencil1_depth_bounds_gating_and_forwarding() {
    let _milestone_guard = MILESTONE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ds1_enabled = D3D12_DEPTH_STENCIL_DESC1 {
        depth_enable: 1,
        depth_write_mask: 1,
        depth_func: 2, // LESS
        depth_bounds_test_enable: 1,
        ..Default::default()
    };

    // Capable host: succeeds with DSV both before and after DEPTH_STENCIL1.
    with_device_host(
        Arc::new(RecordingHost::with_depth_bounds()),
        false,
        |host, dev_ptr, f47, _cs_rs, gfx_rs| {
            let before = snapshot_gpu_execution_milestones();

            // DSV after DS1 (tests deferred gate after full stream parse).
            let mut ds1_before_dsv = StreamBuilder::new();
            ds1_before_dsv
                .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, gfx_rs)
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
                    bytecode(TRI_VS_DXIL),
                )
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
                    ds1_enabled,
                )
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                    DXGI_FORMAT_D32_FLOAT,
                );
            let d1 = ds1_before_dsv.desc();
            let mut pso1: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe { f47(dev_ptr, &d1, &IID_ID3D12PIPELINE_STATE, &mut pso1) },
                S_OK
            );
            assert!(!pso1.is_null());
            unsafe { com_release(pso1) };

            // DSV before DS1 with explicit PS.
            let mut dsv_before_ds1 = StreamBuilder::new();
            dsv_before_ds1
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
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                    DXGI_FORMAT_D24_UNORM_S8_UINT,
                )
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
                    ds1_enabled,
                );
            let d2 = dsv_before_ds1.desc();
            let mut pso2: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe { f47(dev_ptr, &d2, &IID_ID3D12PIPELINE_STATE, &mut pso2) },
                S_OK
            );
            assert!(!pso2.is_null());
            unsafe { com_release(pso2) };

            let recorded = host.graphics();
            assert_eq!(recorded.len(), 2);
            assert!(recorded[0].depth.depth_bounds_test);
            assert_eq!(recorded[0].depth_format, Some(Format::D32Float));
            assert!(recorded[1].depth.depth_bounds_test);
            assert_eq!(recorded[1].depth_format, Some(Format::D24UnormS8Uint));

            // Capable host but no DSV -> E_NOTIMPL.
            let mut no_dsv = StreamBuilder::new();
            no_dsv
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
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
                    ds1_enabled,
                );
            let d3 = no_dsv.desc();
            let mut pso3: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe { f47(dev_ptr, &d3, &IID_ID3D12PIPELINE_STATE, &mut pso3) },
                E_NOTIMPL
            );

            // Capable host but non-depth DSV -> E_NOTIMPL.
            let mut color_dsv = StreamBuilder::new();
            color_dsv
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
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
                    ds1_enabled,
                )
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                );
            let d4 = color_dsv.desc();
            assert_eq!(
                unsafe { f47(dev_ptr, &d4, &IID_ID3D12PIPELINE_STATE, &mut pso3) },
                E_NOTIMPL
            );

            let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
            assert!(delta.pso_stream_rejects_depth_bounds >= 2);
            assert!(
                delta.pso_stream_rejects >= delta.pso_stream_rejects_depth_bounds,
                "total rejects ({}) must cover depth_bounds rejects ({})",
                delta.pso_stream_rejects,
                delta.pso_stream_rejects_depth_bounds
            );
        },
    );

    // Incapable host (features.depth_bounds == false): E_NOTIMPL on BOTH Windows and Xbox origins.
    for xbox in [false, true] {
        with_device(xbox, |_host, dev_ptr, f47, _cs_rs, gfx_rs| {
            let before = snapshot_gpu_execution_milestones();
            let mut b = StreamBuilder::new();
            b.push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, gfx_rs)
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
                    bytecode(TRI_VS_DXIL),
                )
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
                    bytecode(TRI_PS_DXIL),
                )
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
                    ds1_enabled,
                )
                .push_subobject(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
                    DXGI_FORMAT_D32_FLOAT,
                );
            let d = b.desc();
            let mut pso: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe { f47(dev_ptr, &d, &IID_ID3D12PIPELINE_STATE, &mut pso) },
                E_NOTIMPL,
                "xbox={xbox}"
            );
            assert!(pso.is_null());
            let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
            assert!(delta.pso_stream_rejects_depth_bounds >= 1);
            assert!(delta.pso_stream_rejects >= delta.pso_stream_rejects_depth_bounds);
        });
    }
}

#[test]
fn vk_slot47_depth_only_and_depth_bounds_pass_validation() {
    use gantry_host::context::{Context, validation_errors};
    use gantry_host::vkhost::VkHost;

    let _milestone_guard = MILESTONE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(ctx) = Context::new(true, None, None) else {
        return;
    };
    let Ok(vk_host) = VkHost::new(ctx) else {
        return;
    };
    let host_supports_depth_bounds = vk_host.features().depth_bounds;
    let host: Arc<dyn HostGpu> = Arc::new(vk_host);
    let baseline_errors = validation_errors();

    let runtime = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None);
    let _guard = runtime.enter();
    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            win64_d3d12_create_device(
                std::ptr::null_mut(),
                0xB000,
                &IID_ID3D12DEVICE11,
                &mut dev_ptr,
            )
        },
        S_OK
    );
    let f47: Slot47Fn = slot_fn!(dev_ptr, 47usize, Slot47Fn);
    let gfx_rs = create_root_sig(
        dev_ptr,
        vec![RootParamMeta::Cbv {
            shader_register: 0,
            register_space: 0,
        }],
    );

    // 1. Depth-only stream (absent PS, synthesized empty fragment SPIR-V, D32_FLOAT, 0 RTs).
    let mut depth_only = StreamBuilder::new();
    depth_only
        .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, gfx_rs)
        .push_subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
            bytecode(TRI_VS_DXIL),
        )
        .push_subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
            DXGI_FORMAT_D32_FLOAT,
        );
    let d_depth_only = depth_only.desc();
    let mut pso: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { f47(dev_ptr, &d_depth_only, &IID_ID3D12PIPELINE_STATE, &mut pso) },
        S_OK
    );
    assert!(!pso.is_null());
    unsafe { com_release(pso) };

    // 2. Depth-only + DEPTH_STENCIL1 with depth_bounds_test_enable = 1.
    let mut ds1_stream = StreamBuilder::new();
    ds1_stream
        .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, gfx_rs)
        .push_subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
            bytecode(TRI_VS_DXIL),
        )
        .push_subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
            D3D12_DEPTH_STENCIL_DESC1 {
                depth_enable: 1,
                depth_write_mask: 1,
                depth_func: 2,
                depth_bounds_test_enable: 1,
                ..Default::default()
            },
        )
        .push_subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
            DXGI_FORMAT_D32_FLOAT,
        );
    let d_ds1 = ds1_stream.desc();
    let mut pso_ds1: *mut c_void = std::ptr::null_mut();
    let expected_hr = if host_supports_depth_bounds {
        S_OK
    } else {
        E_NOTIMPL
    };
    assert_eq!(
        unsafe { f47(dev_ptr, &d_ds1, &IID_ID3D12PIPELINE_STATE, &mut pso_ds1) },
        expected_hr
    );
    if !pso_ds1.is_null() {
        unsafe { com_release(pso_ds1) };
    }

    // 3. Depth-only stream with multi-range descriptor table followed by a root parameter and
    //    static sampler table: verifies synthesized fragment PushConstant layout matches VS
    //    member-for-member and offset-for-offset (one uvec2 per non-empty table).
    let multi_rs_encoded = {
        use gantry_host_api::descriptor::{DescriptorKind, SamplerDesc};
        use gantry_host_api::pipeline::{StaticSampler, TableRange};
        NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![
                        TableRange::new(DescriptorKind::ShaderResourceView, 2),
                        TableRange::new(DescriptorKind::UnorderedAccessView, 1),
                    ],
                },
                RootParamMeta::Cbv {
                    shader_register: 0,
                    register_space: 0,
                },
                RootParamMeta::Constants {
                    shader_register: 1,
                    register_space: 0,
                    dword_count: 1,
                },
            ],
            static_samplers: vec![StaticSampler {
                shader_register: 0,
                register_space: 0,
                desc: SamplerDesc::default(),
            }],
        }
        .encode()
    };
    let f16: Slot16Fn = slot_fn!(dev_ptr, 16usize, Slot16Fn);
    let mut multi_rs: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            f16(
                dev_ptr,
                0,
                multi_rs_encoded.as_ptr() as *const c_void,
                multi_rs_encoded.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut multi_rs,
            )
        },
        S_OK
    );
    let mut multi_depth_only = StreamBuilder::new();
    multi_depth_only
        .push_subobject(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, multi_rs)
        .push_subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
            bytecode(TRI_VS_DXIL),
        )
        .push_subobject(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
            DXGI_FORMAT_D32_FLOAT,
        );
    let d_multi = multi_depth_only.desc();
    let mut pso_multi: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { f47(dev_ptr, &d_multi, &IID_ID3D12PIPELINE_STATE, &mut pso_multi) },
        S_OK
    );
    assert!(!pso_multi.is_null());
    unsafe {
        com_release(pso_multi);
        com_release(multi_rs);
        com_release(gfx_rs);
        com_release(dev_ptr);
    }
    assert_eq!(
        validation_errors(),
        baseline_errors,
        "Vulkan validation errors emitted for synthesized depth-only / depth-bounds PSO"
    );
}

/// The layout of `D3D12_GRAPHICS_PIPELINE_STATE_DESC` in the public headers on 64-bit.
#[test]
fn graphics_pipeline_desc_has_the_public_layout() {
    macro_rules! at {
        ($field:ident, $offset:expr) => {
            assert_eq!(
                offset_of!(D3D12_GRAPHICS_PIPELINE_STATE_DESC, $field),
                $offset,
                stringify!($field)
            );
        };
    }
    at!(root_signature, 0);
    at!(vs, 8);
    at!(ps, 24);
    at!(ds, 40);
    at!(hs, 56);
    at!(gs, 72);
    at!(stream_output, 88);
    at!(blend_state, 120);
    at!(sample_mask, 448);
    at!(rasterizer_state, 452);
    at!(depth_stencil_state, 496);
    at!(input_layout, 552);
    at!(ib_strip_cut_value, 568);
    at!(primitive_topology_type, 572);
    at!(num_render_targets, 576);
    at!(rtv_formats, 580);
    at!(dsv_format, 612);
    at!(sample_desc, 616);
    at!(node_mask, 624);
    at!(cached_pso, 632);
    at!(flags, 648);
    assert_eq!(size_of::<D3D12_GRAPHICS_PIPELINE_STATE_DESC>(), 656);
    assert_eq!(align_of::<D3D12_GRAPHICS_PIPELINE_STATE_DESC>(), 8);
    assert_eq!(size_of::<D3D12_STREAM_OUTPUT_DESC>(), 32);
    assert_eq!(offset_of!(D3D12_STREAM_OUTPUT_DESC, num_entries), 8);
    assert_eq!(offset_of!(D3D12_STREAM_OUTPUT_DESC, num_strides), 24);
}

/// A description written byte by byte at the public offsets, as a guest program hands it over,
/// is read field for field, and what is not supported is refused.
#[test]
fn a_hand_laid_graphics_description_creates_a_pipeline() {
    let _lock = MILESTONE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    with_device(false, |host, dev_ptr, _, _, root_signature| {
        // SAFETY: A live device; the vtable matches it.
        let create = unsafe {
            let dev = &*(dev_ptr as *const ID3D12Device);
            (*dev.vtbl).create_graphics_pipeline_state
        };

        let mut words = [0u64; 82];
        let base = words.as_mut_ptr().cast::<u8>();
        // SAFETY: Every offset written below lies inside the 656 bytes of `words`.
        let put = |offset: usize, value: u32| unsafe {
            base.add(offset).cast::<u32>().write_unaligned(value);
        };
        let put_pointer = |offset: usize, value: usize| unsafe {
            base.add(offset).cast::<usize>().write_unaligned(value);
        };
        put_pointer(0, root_signature as usize);
        put_pointer(8, TRI_VS_DXIL.as_ptr() as usize);
        put_pointer(16, TRI_VS_DXIL.len());
        put_pointer(24, TRI_PS_DXIL.as_ptr() as usize);
        put_pointer(32, TRI_PS_DXIL.len());
        // `RenderTarget[0].RenderTargetWriteMask`: red and blue.
        put(120 + 8 + 36, 5);
        put(448, u32::MAX);
        put(452, 3); // solid
        put(456, 1); // no culling
        put(572, D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE);
        put(576, 1);
        put(580, DXGI_FORMAT_R8G8B8A8_UNORM);
        put(616, 1);

        let try_create = |words: &[u64; 82]| {
            let mut out: *mut c_void = std::ptr::null_mut();
            // SAFETY: `words` holds a whole description and `out` is writable.
            let hr = unsafe {
                create(
                    dev_ptr,
                    words.as_ptr().cast::<D3D12_GRAPHICS_PIPELINE_STATE_DESC>(),
                    &IID_ID3D12PIPELINE_STATE,
                    &mut out,
                )
            };
            (hr, out)
        };

        let (hr, pso) = try_create(&words);
        assert_eq!(hr, S_OK);
        {
            let graphics = host.graphics.lock().unwrap();
            let recorded = graphics.last().expect("one host pipeline");
            assert_eq!(recorded.topology, PrimitiveTopology::LineList);
            assert_eq!(recorded.raster.cull, CullMode::None);
            assert_eq!(recorded.render_targets.len(), 1);
            assert_eq!(recorded.render_targets[0].0, Format::R8G8B8A8Unorm);
            assert_eq!(
                recorded.render_targets[0].5,
                ColorWriteMask::RED | ColorWriteMask::BLUE
            );
        }
        // SAFETY: `pso` is a live pipeline released once.
        unsafe { com_release(pso) };

        let before = snapshot_gpu_execution_milestones();
        // A domain, hull or geometry shader; a stream output entry, stride or rasterized
        // stream; a strip cut value.
        for (offset, value, expected) in [
            (48, 4, E_INVALIDARG),
            (96, 1, E_NOTIMPL),
            (112, 1, E_NOTIMPL),
            (116, u32::MAX, E_NOTIMPL),
            (568, 1, E_NOTIMPL),
            (568, 3, E_INVALIDARG),
        ] {
            let mut bad = words;
            // SAFETY: The offset lies inside the description.
            unsafe {
                bad.as_mut_ptr()
                    .cast::<u8>()
                    .add(offset)
                    .cast::<u32>()
                    .write_unaligned(value);
            }
            let (hr, out) = try_create(&bad);
            assert_eq!(hr, expected, "offset {offset}");
            assert!(out.is_null());
        }
        for stage in [40usize, 56, 72] {
            let mut bad = words;
            bad[stage / 8] = TRI_VS_DXIL.as_ptr() as u64;
            bad[stage / 8 + 1] = TRI_VS_DXIL.len() as u64;
            let (hr, out) = try_create(&bad);
            assert_eq!(hr, E_NOTIMPL, "stage at {stage}");
            assert!(out.is_null());
        }
        let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
        assert!(delta.pso_stream_rejects >= 9, "every refusal is counted");
    });
}
