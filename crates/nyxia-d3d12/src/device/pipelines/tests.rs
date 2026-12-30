use super::super::{DeviceOrigin, ID3D12Device};
use super::graphics::create_mesh_pipeline_state_object_with_budget_slot;
use super::*;
use crate::com::{ComPtr, E_FAIL, E_INVALIDARG, E_NOTIMPL, HRESULT};
use crate::com::{IID_ID3D12PIPELINE_STATE, IID_ID3D12ROOT_SIGNATURE, S_OK};
use crate::compute_translation::COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR;
use crate::create_device;
use crate::pipeline::PipelineKind;
use crate::pipeline::{GraphicsPipelineTemplate, ID3D12PipelineState, MeshPipelineTemplate};
use crate::root_sig::{ID3D12RootSignature, NyrsRootSignature, RootParamMeta};
use crate::shader::ShaderCompileOptions;
use crate::shader::{NyxsExport, NyxsExportTarget, NyxsShaderPackage};
use crate::trace::{PsoTraceStage, snapshot_gpu_execution_milestones};
use crate::types::{
    D3D12_BLEND_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_DEPTH_STENCIL_DESC,
    D3D12_DEPTH_STENCIL_DESC1, D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_INPUT_ELEMENT_DESC,
    D3D12_INPUT_LAYOUT_DESC, D3D12_PIPELINE_STATE_STREAM_DESC,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
    D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_RASTERIZER_DESC, D3D12_RT_FORMAT_ARRAY,
    D3D12_SHADER_BYTECODE, DXGI_FORMAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use crate::types::{
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_UINT,
};
use gantry_host_api::RootSignatureId;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
    DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::mock::MockHost;
use gantry_host_api::pipeline::{ComputePipelineDesc, ShaderCode, ShaderDesc};
use gantry_host_api::pipeline::{DepthState, ShaderStage};
use gantry_host_api::pipeline::{
    GraphicsPipelineDesc, GraphicsPipelineDescEx, PrimitiveTopology, RootSignatureDesc,
};
use gantry_host_api::resource::Format;
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MappedRange, MemoryHeapDesc, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError, GpuResult,
    GraphicsPipelineId, HeapId, HostGpu, SwapchainId, TextureId, TextureViewId,
};
use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug, PartialEq, Eq)]
struct RecordedGfxCall {
    is_ex: bool,
    topology: PrimitiveTopology,
    vertex_subgroup_size: Option<u32>,
    fragment_subgroup_size: Option<u32>,
    ps_words: Vec<u32>,
}

type RecordedMeshCall = (bool, Option<u32>, Option<u32>);

struct PipelineRecordingHost {
    inner: MockHost,
    reject_vs_subgroup: bool,
    features: Features,
    calls: Mutex<Vec<RecordedGfxCall>>,
    mesh_calls: Mutex<Vec<RecordedMeshCall>>,
    /// Required subgroup size of every host compute pipeline create, in call order.
    compute_calls: Mutex<Vec<Option<u32>>>,
    /// Make every host mesh pipeline create fail (with mesh shaders otherwise supported).
    fail_mesh_create: std::sync::atomic::AtomicBool,
}

impl PipelineRecordingHost {
    fn new(reject_vs_subgroup: bool) -> Self {
        let inner = MockHost::new();
        let features = *inner.features();
        Self {
            inner,
            reject_vs_subgroup,
            features,
            calls: Mutex::new(Vec::new()),
            mesh_calls: Mutex::new(Vec::new()),
            compute_calls: Mutex::new(Vec::new()),
            fail_mesh_create: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn with_mesh_features(mesh_shaders: bool, depth_bounds: bool) -> Self {
        let inner = MockHost::new();
        let mut features = *inner.features();
        features.mesh_shaders = mesh_shaders;
        features.depth_bounds = depth_bounds;
        Self {
            inner,
            reject_vs_subgroup: false,
            features,
            calls: Mutex::new(Vec::new()),
            mesh_calls: Mutex::new(Vec::new()),
            compute_calls: Mutex::new(Vec::new()),
            fail_mesh_create: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn take_calls(&self) -> Vec<RecordedGfxCall> {
        std::mem::take(&mut *self.calls.lock().unwrap())
    }
}

fn extract_spirv_words(code: ShaderCode<'_>) -> Vec<u32> {
    match code {
        ShaderCode::Spirv(w) => w.to_vec(),
        ShaderCode::Dxil(_) => Vec::new(),
    }
}

impl HostGpu for PipelineRecordingHost {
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
    fn destroy_root_signature(&self, root: RootSignatureId) {
        self.inner.destroy_root_signature(root);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.calls.lock().unwrap().push(RecordedGfxCall {
            is_ex: false,
            topology: desc.topology,
            vertex_subgroup_size: None,
            fragment_subgroup_size: None,
            ps_words: extract_spirv_words(desc.fragment.code),
        });
        self.inner.create_graphics_pipeline(desc)
    }
    fn create_graphics_pipeline_ex(
        &self,
        desc: &GraphicsPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.calls.lock().unwrap().push(RecordedGfxCall {
            is_ex: true,
            topology: desc.base.topology,
            vertex_subgroup_size: desc.vertex_subgroup_size,
            fragment_subgroup_size: desc.fragment_subgroup_size,
            ps_words: extract_spirv_words(desc.base.fragment.code),
        });
        if self.reject_vs_subgroup && desc.vertex_subgroup_size.is_some() {
            return Err(GpuError::Unsupported("subgroup size"));
        }
        self.inner.create_graphics_pipeline(&desc.base)
    }
    fn create_mesh_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::MeshPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        if !self.features.mesh_shaders {
            return Err(GpuError::Unsupported("mesh shaders"));
        }
        if self.fail_mesh_create.load(Ordering::Relaxed) {
            return Err(GpuError::OutOfMemory);
        }
        self.mesh_calls.lock().unwrap().push((false, None, None));
        let gfx = GraphicsPipelineDesc {
            root_signature: desc.root_signature,
            vertex: ShaderDesc::new(ShaderStage::Vertex, desc.mesh.code, "main"),
            fragment: desc.fragment,
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: desc.render_targets,
            depth_format: desc.depth_format,
            depth: desc.depth,
            raster: desc.raster,
            sample_count: desc.sample_count,
        };
        self.inner.create_graphics_pipeline(&gfx)
    }
    fn create_mesh_pipeline_ex(
        &self,
        desc: &gantry_host_api::pipeline::MeshPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        if !self.features.mesh_shaders {
            return Err(GpuError::Unsupported("mesh shaders"));
        }
        self.mesh_calls.lock().unwrap().push((
            true,
            desc.subgroup_size,
            desc.fragment_subgroup_size,
        ));
        let base = &desc.base;
        let gfx = GraphicsPipelineDesc {
            root_signature: base.root_signature,
            vertex: ShaderDesc::new(ShaderStage::Vertex, base.mesh.code, "main"),
            fragment: base.fragment,
            vertices: &[],
            topology: PrimitiveTopology::TriangleList,
            render_targets: base.render_targets,
            depth_format: base.depth_format,
            depth: base.depth,
            raster: base.raster,
            sample_count: base.sample_count,
        };
        self.inner.create_graphics_pipeline(&gfx)
    }
    fn draw_mesh_tasks(&self, _list: CommandListId, _args: DispatchArgs) -> GpuResult<()> {
        if self.features.mesh_shaders {
            Ok(())
        } else {
            Err(GpuError::Unsupported("mesh shaders"))
        }
    }
    fn draw_mesh_tasks_indirect(
        &self,
        _list: CommandListId,
        _args: gantry_host_api::command::IndirectArgs,
    ) -> GpuResult<()> {
        if self.features.mesh_shaders {
            Ok(())
        } else {
            Err(GpuError::Unsupported("mesh shaders"))
        }
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        self.compute_calls.lock().unwrap().push(desc.subgroup_size);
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
    fn create_placed_texture(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &TextureDesc,
    ) -> GpuResult<TextureId> {
        self.inner.create_placed_texture(heap, offset, desc)
    }
}

#[test]
fn create_graphics_pso_adapts_int_rt_and_persists_vs_subgroup_fallback_on_template() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(PipelineRecordingHost::new(true));
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&dyn_host));
    let dvt = unsafe { &*dev.vtbl };
    let dp = dev.as_void_ptr();

    let nyrs = NyrsRootSignature {
        parameters: Vec::new(),
        static_samplers: Vec::new(),
    }
    .encode();
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_root_signature)(
                dp,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            )
        },
        S_OK
    );

    let wave64_vs_words: [u32; 7] = [
        0x7D88_0084, // v_cmp_gt_u32 vcc, 4, v0
        0xBE80_246A, // s_and_saveexec_b64 s[0:1], vcc
        0x8A82_6A00, // s_andn2_b64 s[2:3], s[0:1], vcc
        0xBF85_0001, // s_cbranch_scc1 +1
        0x7E04_0281, // v_mov_b32 v2, 1
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        0xBF81_0000, // s_endpgm
    ];
    // Wave64 PS ISA with real GFX10 `exp mrt0` (float RT0) and `exp mrt1` (uint RT1).
    let wave64_ps_words: [u32; 12] = [
        0x7D88_0084, // v_cmp_gt_u32 vcc, 4, v0
        0xBE80_246A, // s_and_saveexec_b64 s[0:1], vcc
        0x8A82_6A00, // s_andn2_b64 s[2:3], s[0:1], vcc
        0xBF85_0001, // s_cbranch_scc1 +1
        0x7E04_0281, // v_mov_b32 v2, 1
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        0x7E00_02F2, // v_mov_b32 v0, 1.0
        0xF800_000F, // exp mrt0 v0, v0, v0, v0 (target=0, en=0xF)
        0x0000_0000,
        0xF800_081F, // exp mrt1 v2, v0, v0, v0 done (target=1, en=0xF, done=1)
        0x0000_0002,
        0xBF81_0000, // s_endpgm
    ];
    let vs_code: Vec<u8> = wave64_vs_words
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let ps_code: Vec<u8> = wave64_ps_words
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let vs_nyxs = NyxsShaderPackage {
        stage: ShaderStage::Vertex,
        workgroup: [1, 1, 1],
        code: vs_code,
        inputs: Vec::new(),
        exports: vec![NyxsExport {
            block: 0,
            inst: 0,
            target: NyxsExportTarget::Position(0),
            vgprs: [0, 0, 0, 0],
            done: true,
            compressed: false,
        }],
        root_shapes: Vec::new(),
        sgpr_bindings: Vec::new(),
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: true,
        has_static_samplers: false,
    }
    .encode();
    let ps_nyxs = NyxsShaderPackage {
        stage: ShaderStage::Fragment,
        workgroup: [1, 1, 1],
        code: ps_code,
        inputs: Vec::new(),
        exports: vec![
            NyxsExport {
                block: 0,
                inst: 0,
                target: NyxsExportTarget::Color(0),
                vgprs: [0, 0, 0, 0],
                done: false,
                compressed: false,
            },
            NyxsExport {
                block: 0,
                inst: 0,
                target: NyxsExportTarget::Color(1),
                vgprs: [2, 0, 0, 0],
                done: true,
                compressed: false,
            },
        ],
        root_shapes: Vec::new(),
        sgpr_bindings: Vec::new(),
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: true,
        has_static_samplers: false,
    }
    .encode();

    let pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        ds: Default::default(),
        hs: Default::default(),
        gs: Default::default(),
        stream_output: Default::default(),
        ib_strip_cut_value: 0,
        cached_pso: Default::default(),
        root_signature: rs_ptr,
        vs: D3D12_SHADER_BYTECODE {
            shader_bytecode: vs_nyxs.as_ptr() as *const c_void,
            byte_length: vs_nyxs.len(),
        },
        ps: D3D12_SHADER_BYTECODE {
            shader_bytecode: ps_nyxs.as_ptr() as *const c_void,
            byte_length: ps_nyxs.len(),
        },
        blend_state: D3D12_BLEND_DESC::default(),
        sample_mask: u32::MAX,
        rasterizer_state: D3D12_RASTERIZER_DESC::default(),
        depth_stencil_state: D3D12_DEPTH_STENCIL_DESC::default(),
        input_layout: D3D12_INPUT_LAYOUT_DESC {
            input_element_descs: std::ptr::null(),
            num_elements: 0,
        },
        primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        num_render_targets: 2,
        rtv_formats: [
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            DXGI_FORMAT_R32_UINT,
            0,
            0,
            0,
            0,
            0,
            0,
        ],
        dsv_format: DXGI_FORMAT_UNKNOWN,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        node_mask: 0,
        flags: 0,
    };

    let mut pso_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        (dvt.create_graphics_pipeline_state)(dp, &pso_desc, &IID_ID3D12PIPELINE_STATE, &mut pso_ptr)
    };
    assert_eq!(hr, S_OK);
    assert!(!pso_ptr.is_null());

    // Deferred (default): `CreateGraphicsPipelineState` must not call the host pipeline API;
    // the base topology materializes on demand at first bind/draw.
    assert!(
        host.take_calls().is_empty(),
        "deferred creation must not touch the host"
    );
    {
        let pso_obj = unsafe { &*(pso_ptr as *const ID3D12PipelineState) };
        let PipelineKind::Graphics(tmpl) = &pso_obj.state.kind else {
            panic!("expected graphics pipeline");
        };
        tmpl.get_or_create(dyn_host.as_ref(), tmpl.base_topology)
            .expect("base variant");
    }

    // First materialization tried (Some(64), Some(64)), hit Unsupported("subgroup size"),
    // and retried once with (None, Some(64)).
    let calls = host.take_calls();
    assert_eq!(calls.len(), 2);
    assert!(calls[0].is_ex);
    assert_eq!(calls[0].vertex_subgroup_size, Some(64));
    assert_eq!(calls[0].fragment_subgroup_size, Some(64));
    assert!(calls[1].is_ex);
    assert_eq!(calls[1].vertex_subgroup_size, None);
    assert_eq!(calls[1].fragment_subgroup_size, Some(64));

    // Verify the PS SPIR-V passed to the host was adapted (contains OpBitcast for RT1)
    // and cached identically on GraphicsPipelineTemplate for lazy topology variants.
    let has_op_bitcast = |words: &[u32]| {
        let mut at = 5usize;
        while at < words.len() {
            let wc = (words[at] >> 16) as usize;
            let op = words[at] & 0xFFFF;
            if op == 124 {
                return true;
            }
            at += wc.max(1);
        }
        false
    };
    assert!(
        has_op_bitcast(&calls[1].ps_words),
        "expected adapted PS SPIR-V to contain OpBitcast for RT1 R32Uint"
    );

    let pso_obj = unsafe { &*(pso_ptr as *const ID3D12PipelineState) };
    let PipelineKind::Graphics(tmpl) = &pso_obj.state.kind else {
        panic!("expected graphics pipeline");
    };
    assert_eq!(tmpl.effective_vertex_subgroup_size(), None);
    assert_eq!(tmpl.fragment_subgroup_size(), Some(64));
    assert_eq!(
        tmpl.ps_words().expect("resolved ps").as_slice(),
        calls[1].ps_words.as_slice()
    );

    // Lazy topology variant must reuse BOTH the adapted PS words and persisted `None`
    // vertex subgroup size (1 host call, no repeated failing attempt).
    tmpl.get_or_create(dyn_host.as_ref(), PrimitiveTopology::TriangleStrip)
        .expect("lazy strip variant");
    let lazy_calls = host.take_calls();
    assert_eq!(lazy_calls.len(), 1);
    assert!(lazy_calls[0].is_ex);
    assert_eq!(lazy_calls[0].topology, PrimitiveTopology::TriangleStrip);
    assert_eq!(lazy_calls[0].vertex_subgroup_size, None);
    assert_eq!(lazy_calls[0].fragment_subgroup_size, Some(64));
    assert_eq!(lazy_calls[0].ps_words, calls[1].ps_words);

    unsafe {
        let pso_vt = &*(*(pso_ptr as *const ID3D12PipelineState)).vtbl;
        (pso_vt.unknown.release)(pso_ptr);
        let rs_vt = &*(*(rs_ptr as *const ID3D12RootSignature)).vtbl;
        (rs_vt.unknown.release)(rs_ptr);
    }
}

#[test]
fn spirv_word_budget_exceeded_returns_unavailable_only_on_xbox_origin() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    use crate::device::create_device_with_callbacks_and_origin;

    let make_spirv_bytes =
        |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
    // Minimal valid-header raw SPIR-V blob (6 words > budget of 2).
    let spirv_bytes = make_spirv_bytes(&[0x0723_0203, 0x0001_0500, 0, 1, 0, 0x0001_0000]);

    for (origin, expect_unavailable) in [(DeviceOrigin::Windows, false), (DeviceOrigin::Xbox, true)]
    {
        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let dev = create_device_with_callbacks_and_origin(
            Arc::clone(&host),
            None,
            None,
            None,
            None,
            None,
            origin,
        );
        // Xbox-origin compute translation is deferred to first bind by default (#783); the
        // eager override restores the create-time `Unavailable` fallback asserted here. The
        // deferred budget path is covered by `xbox_deferred_compute_budget_*` below.
        dev.state.set_eager_translation(true);
        let dvt = unsafe { &*dev.vtbl };
        let dp = dev.as_void_ptr();

        let nyrs = NyrsRootSignature {
            parameters: Vec::new(),
            static_samplers: Vec::new(),
        };
        let encoded = nyrs.encode();
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                (dvt.create_root_signature)(
                    dp,
                    0,
                    encoded.as_ptr() as *const c_void,
                    encoded.len(),
                    &IID_ID3D12ROOT_SIGNATURE,
                    &mut rs_ptr,
                )
            },
            S_OK
        );
        let rs_obj = unsafe { &*(rs_ptr as *const ID3D12RootSignature) };

        let cs_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: spirv_bytes.as_ptr() as *const c_void,
                byte_length: spirv_bytes.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let before = snapshot_gpu_execution_milestones();
        let cs_res = unsafe {
            create_compute_pipeline_state_object_with_budget(
                &dev,
                &cs_desc,
                rs_obj.state.id,
                &nyrs,
                2,
            )
        };

        let gfx_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            ds: Default::default(),
            hs: Default::default(),
            gs: Default::default(),
            stream_output: Default::default(),
            ib_strip_cut_value: 0,
            cached_pso: Default::default(),
            root_signature: rs_ptr,
            vs: D3D12_SHADER_BYTECODE {
                shader_bytecode: spirv_bytes.as_ptr() as *const c_void,
                byte_length: spirv_bytes.len(),
            },
            ps: D3D12_SHADER_BYTECODE {
                shader_bytecode: spirv_bytes.as_ptr() as *const c_void,
                byte_length: spirv_bytes.len(),
            },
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
            rtv_formats: [DXGI_FORMAT_R16G16B16A16_FLOAT, 0, 0, 0, 0, 0, 0, 0],
            dsv_format: DXGI_FORMAT_UNKNOWN,
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            node_mask: 0,
            flags: 0,
        };
        let gfx_res =
            unsafe { create_graphics_pipeline_state_object_with_budget(&dev, &gfx_desc, 2) };
        let delta = snapshot_gpu_execution_milestones().saturating_sub(before);

        if expect_unavailable {
            let cs_pso = cs_res.expect("Xbox compute budget overflow -> Unavailable");
            assert!(matches!(
                cs_pso.state.kind,
                PipelineKind::Unavailable(info)
                    if info.stage == PsoTraceStage::Compute
                        && info.reason == COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR
            ));
            let gfx_pso = gfx_res.expect("Xbox graphics budget overflow -> Unavailable");
            assert!(matches!(
                gfx_pso.state.kind,
                PipelineKind::Unavailable(info)
                    if info.stage == PsoTraceStage::Pixel
                        && info.reason == COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR
            ));
            assert!(delta.unavailable_psos_created >= 2);
            assert_eq!(delta.total_successful_psos(), 0);
        } else {
            assert_eq!(cs_res.err(), Some(E_FAIL));
            assert_eq!(gfx_res.err(), Some(E_FAIL));
            assert_eq!(delta.total_successful_psos(), 0);
        }

        unsafe {
            let rs_vt = &*(*(rs_ptr as *const ID3D12RootSignature)).vtbl;
            (rs_vt.unknown.release)(rs_ptr);
        }
    }
}

#[test]
fn sanitize_depth_state_clears_depth_bounds_without_depth_format() {
    let bounded = DepthState::default().with_depth_bounds_test(true);
    let cleared = sanitize_d3d12_depth_state(bounded, None);
    assert!(!cleared.test);
    assert!(!cleared.write);
    assert!(cleared.stencil.is_none());
    assert!(!cleared.depth_bounds_test);

    let kept = sanitize_d3d12_depth_state(bounded, Some(Format::D32Float));
    assert!(kept.depth_bounds_test);
}

#[test]
fn synthesize_empty_fragment_spirv_has_origin_upper_left_and_matching_push_block() {
    use gantry_host_api::descriptor::DescriptorKind;
    use gantry_host_api::pipeline::TableRange;

    let empty_rs = NyrsRootSignature {
        parameters: Vec::new(),
        static_samplers: Vec::new(),
    };
    let words = synthesize_empty_fragment_spirv(&empty_rs, false);
    assert_eq!(words[0], 0x0723_0203);
    assert_eq!(words[1], 0x0001_0300);
    assert!(words[3] > 1);

    let has_opcode = |module: &[u32], op: u32, check: &dyn Fn(&[u32]) -> bool| -> bool {
        let mut i = 5usize;
        while i < module.len() {
            let wc = (module[i] >> 16) as usize;
            assert!(wc >= 1 && i + wc <= module.len());
            if (module[i] & 0xFFFF) == op && check(&module[i..i + wc]) {
                return true;
            }
            i += wc;
        }
        false
    };
    assert!(has_opcode(&words, 16, &|inst| {
        inst.len() == 3 && inst[2] == 7
    }));
    assert!(!has_opcode(&words, 59, &|inst| {
        inst.len() >= 4 && inst[3] == 3 // StorageClass Output
    }));
    assert!(has_opcode(&words, 59, &|inst| {
        inst.len() >= 4 && inst[3] == 9 // StorageClass PushConstant
    }));

    // Complex root sig: Constants(1), Cbv (aligned to 4), Table(2), sampler table.
    let complex_rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            },
            RootParamMeta::Cbv {
                shader_register: 1,
                register_space: 0,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![
                    TableRange::new(DescriptorKind::ShaderResourceView, 2),
                    TableRange::new(DescriptorKind::UnorderedAccessView, 1),
                ],
            },
            RootParamMeta::Table {
                shader_register: 4,
                register_space: 0,
                ranges: Vec::new(),
            },
        ],
        static_samplers: Vec::new(),
    };
    let complex_words = synthesize_empty_fragment_spirv(&complex_rs, true);
    let mut offsets = Vec::new();
    let mut i = 5usize;
    while i < complex_words.len() {
        let wc = (complex_words[i] >> 16) as usize;
        let op = complex_words[i] & 0xFFFF;
        if op == 72 && complex_words[i + 3] == 35 {
            offsets.push((complex_words[i + 2], complex_words[i + 4]));
        }
        i += wc;
    }
    // dword 0 (u32), align->4 dword 4 (uvec4), dword 8 (one coalesced uvec2 for non-empty
    // table; empty table emits none), dword 10 (sampler table uvec2).
    assert_eq!(offsets, vec![(0, 0), (1, 16), (2, 32), (3, 40)]);
}

#[test]
fn param_widths_pipeline_pairing_via_mock_host_and_depth_only() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    use crate::device::create_device_with_callbacks_and_origin;
    use crate::nobc_fssm::{
        FSSM_MAGIC, FSSM_MIN_HEADER_BYTES, FSSM_VERSION, NOBC_MAGIC, S_ENDPGM, XBCH_MAGIC,
        XBCH_VERSION,
    };
    use crate::types::DXGI_FORMAT_D32_FLOAT;
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::Write as _;

    let build_sig = |elems: &[(&str, u32, u32, u32, u8, u8)]| -> Vec<u8> {
        let header_size = 8 + elems.len() * 24;
        let mut strings = Vec::new();
        let mut entries = Vec::with_capacity(elems.len() * 24);
        for &(name, sem_idx, sv_type, reg, mask, rw_mask) in elems {
            let name_off = (header_size + strings.len()) as u32;
            strings.extend_from_slice(name.as_bytes());
            strings.push(0);
            entries.extend_from_slice(&name_off.to_le_bytes());
            entries.extend_from_slice(&sem_idx.to_le_bytes());
            entries.extend_from_slice(&sv_type.to_le_bytes());
            entries.extend_from_slice(&0u32.to_le_bytes());
            entries.extend_from_slice(&reg.to_le_bytes());
            entries.push(mask);
            entries.push(rw_mask);
            entries.extend_from_slice(&[0u8; 2]);
        }
        let mut chunk = Vec::with_capacity(header_size + strings.len());
        chunk.extend_from_slice(&(elems.len() as u32).to_le_bytes());
        chunk.extend_from_slice(&8u32.to_le_bytes());
        chunk.extend_from_slice(&entries);
        chunk.extend_from_slice(&strings);
        chunk
    };

    let build_dxbc = |stage: ShaderStage,
                      isa_words: &[u32],
                      osg1: &[(&str, u32, u32, u32, u8, u8)]|
     -> Vec<u8> {
        let isa: Vec<u8> = isa_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let code_off = FSSM_MIN_HEADER_BYTES;
        let code_end = code_off + isa.len();
        let mut fssm = vec![0u8; code_end];
        fssm[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
        fssm[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
        fssm[0x08..0x0C].copy_from_slice(&((code_end - 16) as u32).to_le_bytes());
        fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
        fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
        fssm[0xC8..0xCC].copy_from_slice(&(isa.len() as u32).to_le_bytes());
        fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
        fssm[code_off..code_end].copy_from_slice(&isa);

        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&fssm).expect("zlib write");
        let zlib = enc.finish().expect("zlib finish");
        let mut dxil = Vec::new();
        let stage_type: u32 = match stage {
            ShaderStage::Vertex => 1,
            ShaderStage::Fragment => 0,
            _ => 5,
        };
        let program_version = (stage_type << 16) | (6u32 << 4);
        let total_dxil_len = 24 + NOBC_MAGIC.len() + 0x18 + zlib.len();
        dxil.extend_from_slice(&program_version.to_le_bytes());
        dxil.extend_from_slice(&(total_dxil_len.div_ceil(4) as u32).to_le_bytes());
        dxil.extend_from_slice(b"DXIL");
        dxil.extend_from_slice(&0x0001_0000u32.to_le_bytes());
        dxil.extend_from_slice(&16u32.to_le_bytes());
        dxil.extend_from_slice(&(NOBC_MAGIC.len() as u32).to_le_bytes());
        dxil.extend_from_slice(&NOBC_MAGIC);
        dxil.extend_from_slice(&XBCH_MAGIC);
        dxil.extend_from_slice(&XBCH_VERSION.to_le_bytes());
        dxil.extend_from_slice(&(zlib.len() as u32).to_le_bytes());
        dxil.extend_from_slice(&0u32.to_le_bytes());
        dxil.extend_from_slice(&(fssm.len() as u32).to_le_bytes());
        dxil.extend_from_slice(&0u32.to_le_bytes());
        dxil.extend_from_slice(&zlib);
        dxil.resize(total_dxil_len.div_ceil(4) * 4, 0);

        let osgn = build_sig(osg1);
        let mut owned_chunks: Vec<(&[u8; 4], Vec<u8>)> = Vec::new();
        if !osg1.is_empty() {
            owned_chunks.push((b"OSG1", osgn));
        }
        owned_chunks.push((b"DXIL", dxil));
        let hdr_size = 32 + owned_chunks.len() * 4;
        let mut body = Vec::new();
        let mut offsets = Vec::new();
        for (tag, data) in &owned_chunks {
            offsets.push((hdr_size + body.len()) as u32);
            body.extend_from_slice(*tag);
            body.extend_from_slice(&(data.len() as u32).to_le_bytes());
            body.extend_from_slice(data);
        }
        let mut dxbc = Vec::with_capacity(hdr_size + body.len());
        dxbc.extend_from_slice(b"DXBC");
        dxbc.extend_from_slice(&[0u8; 16]);
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        dxbc.extend_from_slice(&((hdr_size + body.len()) as u32).to_le_bytes());
        dxbc.extend_from_slice(&(owned_chunks.len() as u32).to_le_bytes());
        for off in offsets {
            dxbc.extend_from_slice(&off.to_le_bytes());
        }
        dxbc.extend_from_slice(&body);
        dxbc
    };

    let collect_locs = |words: &[u32], storage_class: u32| -> Vec<u32> {
        let mut vars = HashSet::new();
        let mut locs = Vec::new();
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = words[i] & 0xFFFF;
            if op == 59 && wc >= 4 && words[i + 3] == storage_class {
                vars.insert(words[i + 2]);
            }
            i += wc.max(1);
        }
        i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = words[i] & 0xFFFF;
            if op == 71 && wc >= 4 && words[i + 2] == 30 && vars.contains(&words[i + 1]) {
                locs.push(words[i + 3]);
            }
            i += wc.max(1);
        }
        locs.sort_unstable();
        locs.dedup();
        locs
    };

    let enc_p1ll_f16 = |dst: u32, i_reg: u32, row: u32, chan: u32| -> [u32; 2] {
        [
            0xD742_0000 | dst,
            (row | (chan << 6)) | ((256 + i_reg) << 9),
        ]
    };
    let enc_p2_f16 = |dst: u32, j_reg: u32, row: u32, chan: u32, p1: u32| -> [u32; 2] {
        [
            0xD75A_0000 | dst,
            (row | (chan << 6)) | ((256 + j_reg) << 9) | ((256 + p1) << 18),
        ]
    };
    let enc_p1_f32 = |dst: u32, i_reg: u32, row: u32, chan: u32| -> u32 {
        0xC800_0000 | (dst << 18) | (row << 10) | (chan << 8) | i_reg
    };
    let enc_p2_f32 = |dst: u32, j_reg: u32, row: u32, chan: u32| -> u32 {
        0xC801_0000 | (dst << 18) | (row << 10) | (chan << 8) | j_reg
    };
    let enc_mov_f32 = |dst: u32, row: u32, chan: u32| -> u32 {
        0xC802_0000 | (dst << 18) | (row << 10) | (chan << 8) | 2
    };
    let enc_exp = |target: u32, en: u32, compr: bool, done: bool, v: [u32; 4]| -> [u32; 2] {
        [
            0xF800_0000 | (u32::from(done) << 11) | (u32::from(compr) << 10) | (target << 4) | en,
            v[0] | (v[1] << 8) | (v[2] << 16) | (v[3] << 24),
        ]
    };
    let v_mov_imm = |dst: u32, imm: u32| -> u32 { 0x7E00_0200 | (dst << 17) | (128 + imm) };

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device_with_callbacks_and_origin(
        host,
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Windows,
    );
    let dvt = unsafe { &*dev.vtbl };
    let nyrs = NyrsRootSignature {
        parameters: Vec::new(),
        static_samplers: Vec::new(),
    };
    let encoded_rs = nyrs.encode();
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_root_signature)(
                dev.as_void_ptr(),
                0,
                encoded_rs.as_ptr() as *const c_void,
                encoded_rs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            )
        },
        S_OK
    );
    let make_gfx_desc = |rs: *mut c_void, vs: &[u8], ps: Option<&[u8]>, depth_only: bool| {
        D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            ds: Default::default(),
            hs: Default::default(),
            gs: Default::default(),
            stream_output: Default::default(),
            ib_strip_cut_value: 0,
            cached_pso: Default::default(),
            root_signature: rs,
            vs: D3D12_SHADER_BYTECODE {
                shader_bytecode: vs.as_ptr() as *const c_void,
                byte_length: vs.len(),
            },
            ps: match ps {
                Some(b) => D3D12_SHADER_BYTECODE {
                    shader_bytecode: b.as_ptr() as *const c_void,
                    byte_length: b.len(),
                },
                None => D3D12_SHADER_BYTECODE {
                    shader_bytecode: std::ptr::null(),
                    byte_length: 0,
                },
            },
            blend_state: D3D12_BLEND_DESC::default(),
            sample_mask: u32::MAX,
            rasterizer_state: D3D12_RASTERIZER_DESC::default(),
            depth_stencil_state: D3D12_DEPTH_STENCIL_DESC::default(),
            input_layout: D3D12_INPUT_LAYOUT_DESC {
                input_element_descs: std::ptr::null(),
                num_elements: 0,
            },
            primitive_topology_type: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            num_render_targets: u32::from(!depth_only),
            rtv_formats: if depth_only {
                [DXGI_FORMAT_UNKNOWN; 8]
            } else {
                [DXGI_FORMAT_R16G16B16A16_FLOAT, 0, 0, 0, 0, 0, 0, 0]
            },
            dsv_format: if depth_only {
                DXGI_FORMAT_D32_FLOAT
            } else {
                DXGI_FORMAT_UNKNOWN
            },
            sample_desc: DXGI_SAMPLE_DESC {
                count: 1,
                quality: 0,
            },
            node_mask: 0,
            flags: 0,
        }
    };

    // Case A: PS reads attr0.x (f16) and attr2.x (f32), while VS exports all 4 dwords of param0
    // (splitting param0 across loc 0 & loc 1) and param2 (shifting it to loc 2).
    let mut vs_split_isa = vec![v_mov_imm(4, 0), v_mov_imm(5, 1)];
    vs_split_isa.extend_from_slice(&enc_exp(32 + 0, 0xF, false, false, [4, 4, 4, 4]));
    vs_split_isa.extend_from_slice(&enc_exp(32 + 2, 0x1, false, false, [5, 0, 0, 0]));
    vs_split_isa.extend_from_slice(&enc_exp(12, 0xF, false, true, [4, 4, 4, 4]));
    vs_split_isa.push(S_ENDPGM);
    let vs_split_dxbc = build_dxbc(ShaderStage::Vertex, &vs_split_isa, &[]);

    let mut ps_split_isa = Vec::new();
    ps_split_isa.extend_from_slice(&enc_p1ll_f16(4, 0, 0, 0));
    ps_split_isa.extend_from_slice(&enc_p2_f16(4, 1, 0, 0, 4));
    ps_split_isa.push(enc_p1_f32(5, 0, 2, 0));
    ps_split_isa.push(enc_p2_f32(5, 1, 2, 0));
    ps_split_isa.extend_from_slice(&enc_exp(0, 0xF, false, true, [4, 5, 5, 5]));
    ps_split_isa.push(S_ENDPGM);
    let ps_split_dxbc = build_dxbc(
        ShaderStage::Fragment,
        &ps_split_isa,
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );

    let desc_a = make_gfx_desc(rs_ptr, &vs_split_dxbc, Some(&ps_split_dxbc), false);
    let pso_a = unsafe { create_graphics_pipeline_state_object_with_budget(&dev, &desc_a, 0) }
        .expect("paired split PSO succeeds");
    let PipelineKind::Graphics(tmpl_a) = &pso_a.state.kind else {
        panic!("expected graphics pipeline");
    };
    assert_eq!(
        collect_locs(&tmpl_a.vs_words().expect("resolved vs"), 3),
        vec![0, 1, 2]
    );
    assert_eq!(
        collect_locs(&tmpl_a.ps_words().expect("resolved ps"), 1),
        vec![0, 2]
    );

    // Case B: PS uses flat v_interp_mov_f32 on attr0.x (looks all-f32 standalone),
    // while VS exports param0 with `compr` (half). Pairing retries PS with half_mask = 0x1.
    let mut vs_compr_isa = vec![v_mov_imm(4, 0)];
    vs_compr_isa.extend_from_slice(&enc_exp(32 + 0, 0b0011, true, false, [4, 4, 0, 0]));
    vs_compr_isa.extend_from_slice(&enc_exp(12, 0xF, false, true, [4, 4, 4, 4]));
    vs_compr_isa.push(S_ENDPGM);
    let vs_compr_dxbc = build_dxbc(ShaderStage::Vertex, &vs_compr_isa, &[]);

    let mut ps_mov_isa = vec![enc_mov_f32(4, 0, 0)];
    ps_mov_isa.extend_from_slice(&enc_exp(0, 0xF, false, true, [4, 4, 4, 4]));
    ps_mov_isa.push(S_ENDPGM);
    let ps_mov_dxbc = build_dxbc(
        ShaderStage::Fragment,
        &ps_mov_isa,
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );

    let desc_b = make_gfx_desc(rs_ptr, &vs_compr_dxbc, Some(&ps_mov_dxbc), false);
    let pso_b = unsafe { create_graphics_pipeline_state_object_with_budget(&dev, &desc_b, 0) }
        .expect("compr VS + flat mov PS PSO succeeds");
    let PipelineKind::Graphics(tmpl_b) = &pso_b.state.kind else {
        panic!("expected graphics pipeline");
    };
    assert_eq!(
        collect_locs(&tmpl_b.vs_words().expect("resolved vs"), 3),
        vec![0]
    );
    assert_eq!(
        collect_locs(&tmpl_b.ps_words().expect("resolved ps"), 1),
        vec![0]
    );
    let ps_mov_standalone = dev
        .state
        .shader_cache
        .get_or_compile_with_root_options_and_budget(
            &ps_mov_dxbc,
            ShaderStage::Fragment,
            Some(&nyrs),
            ShaderCompileOptions::default(),
            0,
        )
        .expect("standalone mov ps");
    assert_ne!(
        tmpl_b.ps_words().expect("resolved ps").as_slice(),
        ps_mov_standalone.words.as_slice()
    );

    // Case C: VS compr export + PS v_interp_p1_f32/p2_f32 on same channel fails closed.
    let mut ps_f32_conflict_isa = vec![enc_p1_f32(4, 0, 0, 0), enc_p2_f32(4, 1, 0, 0)];
    ps_f32_conflict_isa.extend_from_slice(&enc_exp(0, 0xF, false, true, [4, 4, 4, 4]));
    ps_f32_conflict_isa.push(S_ENDPGM);
    let ps_f32_conflict_dxbc = build_dxbc(
        ShaderStage::Fragment,
        &ps_f32_conflict_isa,
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );
    let desc_conflict = make_gfx_desc(rs_ptr, &vs_compr_dxbc, Some(&ps_f32_conflict_dxbc), false);
    assert!(
        unsafe { create_graphics_pipeline_state_object_with_budget(&dev, &desc_conflict, 0) }
            .is_err(),
        "VS compr export + PS f32 interp on same channel must fail closed"
    );

    // Case D: Depth-only PSO (`ps == None`) with VS compr export stays unaffected.
    let desc_depth = make_gfx_desc(rs_ptr, &vs_compr_dxbc, None, true);
    let pso_depth =
        unsafe { create_graphics_pipeline_state_object_with_budget(&dev, &desc_depth, 0) }
            .expect("depth-only PSO with compr VS succeeds");
    assert!(matches!(pso_depth.state.kind, PipelineKind::Graphics(_)));

    // Case E: Disk-cache reload simulation (`param_widths` unpopulated under default keys)
    // runs `infer_dxbc_param_widths` at most once per unique shader across 100 PSOs
    // and pairs VS/PS identically.
    let mut ps_hasher = blake3::Hasher::new();
    ps_hasher.update(&ps_split_dxbc);
    nyrs.hash_into(&mut ps_hasher);
    let ps_key = (*ps_hasher.finalize().as_bytes(), 1u8);
    let ps_initial = dev
        .state
        .shader_cache
        .get_or_compile_with_root_options_and_budget(
            &ps_split_dxbc,
            ShaderStage::Fragment,
            Some(&nyrs),
            ShaderCompileOptions::default(),
            0,
        )
        .expect("prime ps");
    let ps_pw_initial = ps_initial.param_widths.expect("ps initial param_widths");
    let mut vs_hasher = blake3::Hasher::new();
    vs_hasher.update(&vs_split_dxbc);
    nyrs.hash_into(&mut vs_hasher);
    if ps_pw_initial.has_half() {
        vs_hasher.update(b"NYXIPW\0\x01");
        vs_hasher.update(&ps_pw_initial.present_mask.to_le_bytes());
        vs_hasher.update(&ps_pw_initial.rows);
    }
    let vs_key = (*vs_hasher.finalize().as_bytes(), 0u8);
    let vs_initial = dev
        .state
        .shader_cache
        .get_or_compile_with_root_options_and_budget(
            &vs_split_dxbc,
            ShaderStage::Vertex,
            Some(&nyrs),
            ShaderCompileOptions {
                param_widths: ps_pw_initial.has_half().then_some(ps_pw_initial),
                ..ShaderCompileOptions::default()
            },
            0,
        )
        .expect("prime vs");
    let mut reloaded_map = std::collections::HashMap::new();
    reloaded_map.insert(
        ps_key,
        crate::shader::CachedShaderEntry::Compiled {
            bucket: crate::shader::TranslatorBucket::NobcFssm,
            is_bvh: false,
            words: crate::shader_word_store::SpirvWordStore::from_words(ps_initial.words),
            required_subgroup_size: ps_initial.required_subgroup_size,
            inline_static_samplers: ps_initial.inline_static_samplers,
            param_widths: crate::shader::CachedShaderEntry::new_param_widths_slot(None),
        },
    );
    reloaded_map.insert(
        vs_key,
        crate::shader::CachedShaderEntry::Compiled {
            bucket: crate::shader::TranslatorBucket::NobcFssm,
            is_bvh: false,
            words: crate::shader_word_store::SpirvWordStore::from_words(vs_initial.words),
            required_subgroup_size: vs_initial.required_subgroup_size,
            inline_static_samplers: vs_initial.inline_static_samplers,
            param_widths: crate::shader::CachedShaderEntry::new_param_widths_slot(None),
        },
    );
    let reloaded_cache = crate::shader::ShaderCache::from_loaded_entries(reloaded_map, 2, 0, 0);
    let reloaded_dev = crate::device::create_device_with_callbacks_and_origin_and_shader_cache(
        Arc::new(MockHost::new()),
        None,
        None,
        None,
        None,
        None,
        None,
        Some(Arc::new(reloaded_cache)),
        None,
        DeviceOrigin::Windows,
    );
    let r_dvt = unsafe { &*reloaded_dev.vtbl };
    let mut r_rs_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (r_dvt.create_root_signature)(
                reloaded_dev.as_void_ptr(),
                0,
                encoded_rs.as_ptr() as *const c_void,
                encoded_rs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut r_rs_ptr,
            )
        },
        S_OK
    );
    crate::dxbc::reset_infer_param_widths_calls();
    let desc_reloaded = make_gfx_desc(r_rs_ptr, &vs_split_dxbc, Some(&ps_split_dxbc), false);
    for i in 0..100 {
        let pso_reloaded = unsafe {
            create_graphics_pipeline_state_object_with_budget(&reloaded_dev, &desc_reloaded, 0)
        }
        .expect("reloaded v3 disk-cache PSO pairs cleanly");
        if i == 0 {
            let PipelineKind::Graphics(tmpl_r) = &pso_reloaded.state.kind else {
                panic!("expected graphics pipeline");
            };
            assert_eq!(
                collect_locs(&tmpl_r.vs_words().expect("resolved vs"), 3),
                vec![0, 1, 2]
            );
            assert_eq!(
                collect_locs(&tmpl_r.ps_words().expect("resolved ps"), 1),
                vec![0, 2]
            );
        }
    }
    assert_eq!(
        crate::dxbc::infer_param_widths_calls(),
        2,
        "expected at most 1 infer_dxbc_param_widths call per unique VS/PS across 100 PSOs"
    );

    unsafe {
        let rs_vt = &*(*(rs_ptr as *const ID3D12RootSignature)).vtbl;
        (rs_vt.unknown.release)(rs_ptr);
        let rrs_vt = &*(*(r_rs_ptr as *const ID3D12RootSignature)).vtbl;
        (rrs_vt.unknown.release)(r_rs_ptr);
    }
}

#[test]
fn cold_half_width_paired_ps_peek_avoids_duplicate_ps_compile_and_dead_entry() {
    use crate::device::create_device_with_callbacks_and_origin;
    use crate::nobc_fssm::{
        FSSM_MAGIC, FSSM_MIN_HEADER_BYTES, FSSM_VERSION, NOBC_MAGIC, S_ENDPGM, XBCH_MAGIC,
        XBCH_VERSION,
    };
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::Write as _;

    let build_sig = |elems: &[(&str, u32, u32, u32, u8, u8)]| -> Vec<u8> {
        let header_size = 8 + elems.len() * 24;
        let mut strings = Vec::new();
        let mut entries = Vec::with_capacity(elems.len() * 24);
        for &(name, sem_idx, sv_type, reg, mask, rw_mask) in elems {
            let name_off = (header_size + strings.len()) as u32;
            strings.extend_from_slice(name.as_bytes());
            strings.push(0);
            entries.extend_from_slice(&name_off.to_le_bytes());
            entries.extend_from_slice(&sem_idx.to_le_bytes());
            entries.extend_from_slice(&sv_type.to_le_bytes());
            entries.extend_from_slice(&0u32.to_le_bytes());
            entries.extend_from_slice(&reg.to_le_bytes());
            entries.push(mask);
            entries.push(rw_mask);
            entries.extend_from_slice(&[0u8; 2]);
        }
        let mut chunk = Vec::with_capacity(header_size + strings.len());
        chunk.extend_from_slice(&(elems.len() as u32).to_le_bytes());
        chunk.extend_from_slice(&8u32.to_le_bytes());
        chunk.extend_from_slice(&entries);
        chunk.extend_from_slice(&strings);
        chunk
    };

    let build_dxbc = |stage: ShaderStage,
                      isa_words: &[u32],
                      osg1: &[(&str, u32, u32, u32, u8, u8)]|
     -> Vec<u8> {
        let isa: Vec<u8> = isa_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let code_off = FSSM_MIN_HEADER_BYTES;
        let code_end = code_off + isa.len();
        let mut fssm = vec![0u8; code_end];
        fssm[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
        fssm[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
        fssm[0x08..0x0C].copy_from_slice(&((code_end - 16) as u32).to_le_bytes());
        fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
        fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
        fssm[0xC8..0xCC].copy_from_slice(&(isa.len() as u32).to_le_bytes());
        fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
        fssm[code_off..code_end].copy_from_slice(&isa);

        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&fssm).expect("zlib write");
        let zlib = enc.finish().expect("zlib finish");
        let stage_type: u32 = match stage {
            ShaderStage::Vertex => 1,
            ShaderStage::Fragment => 0,
            ShaderStage::Mesh => 13,
            _ => 5,
        };
        let program_version = (stage_type << 16) | (6u32 << 4);
        let total_dxil_len = 24 + NOBC_MAGIC.len() + 0x18 + zlib.len();
        let mut dxil = Vec::new();
        dxil.extend_from_slice(&program_version.to_le_bytes());
        dxil.extend_from_slice(&(total_dxil_len.div_ceil(4) as u32).to_le_bytes());
        dxil.extend_from_slice(b"DXIL");
        dxil.extend_from_slice(&0x0001_0000u32.to_le_bytes());
        dxil.extend_from_slice(&16u32.to_le_bytes());
        dxil.extend_from_slice(&(NOBC_MAGIC.len() as u32).to_le_bytes());
        dxil.extend_from_slice(&NOBC_MAGIC);
        dxil.extend_from_slice(&XBCH_MAGIC);
        dxil.extend_from_slice(&XBCH_VERSION.to_le_bytes());
        dxil.extend_from_slice(&(zlib.len() as u32).to_le_bytes());
        dxil.extend_from_slice(&0u32.to_le_bytes());
        dxil.extend_from_slice(&(fssm.len() as u32).to_le_bytes());
        dxil.extend_from_slice(&0u32.to_le_bytes());
        dxil.extend_from_slice(&zlib);
        dxil.resize(total_dxil_len.div_ceil(4) * 4, 0);

        let mut owned_chunks: Vec<(&[u8; 4], Vec<u8>)> = Vec::new();
        if !osg1.is_empty() {
            owned_chunks.push((b"OSG1", build_sig(osg1)));
        }
        owned_chunks.push((b"DXIL", dxil));
        let hdr_size = 32 + owned_chunks.len() * 4;
        let mut body = Vec::new();
        let mut offsets = Vec::new();
        for (tag, data) in &owned_chunks {
            offsets.push((hdr_size + body.len()) as u32);
            body.extend_from_slice(*tag);
            body.extend_from_slice(&(data.len() as u32).to_le_bytes());
            body.extend_from_slice(data);
        }
        let mut dxbc = Vec::with_capacity(hdr_size + body.len());
        dxbc.extend_from_slice(b"DXBC");
        dxbc.extend_from_slice(&[0u8; 16]);
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        dxbc.extend_from_slice(&((hdr_size + body.len()) as u32).to_le_bytes());
        dxbc.extend_from_slice(&(owned_chunks.len() as u32).to_le_bytes());
        for off in offsets {
            dxbc.extend_from_slice(&off.to_le_bytes());
        }
        dxbc.extend_from_slice(&body);
        dxbc
    };

    let enc_mov_f32 = |dst: u32, row: u32, chan: u32| -> u32 {
        0xC802_0000 | (dst << 18) | (row << 10) | (chan << 8) | 2
    };
    let enc_exp = |target: u32, en: u32, compr: bool, done: bool, v: [u32; 4]| -> [u32; 2] {
        [
            0xF800_0000 | (u32::from(done) << 11) | (u32::from(compr) << 10) | (target << 4) | en,
            v[0] | (v[1] << 8) | (v[2] << 16) | (v[3] << 24),
        ]
    };
    let v_mov_imm = |dst: u32, imm: u32| -> u32 { 0x7E00_0200 | (dst << 17) | (128 + imm) };

    let mut vs_compr_isa = vec![v_mov_imm(4, 0)];
    vs_compr_isa.extend_from_slice(&enc_exp(32, 0b0011, true, false, [4, 4, 0, 0]));
    vs_compr_isa.extend_from_slice(&enc_exp(12, 0xF, false, true, [4, 4, 4, 4]));
    vs_compr_isa.push(S_ENDPGM);
    let vs_compr_dxbc = build_dxbc(ShaderStage::Vertex, &vs_compr_isa, &[]);

    let mut ps_mov_isa = vec![enc_mov_f32(4, 0, 0)];
    ps_mov_isa.extend_from_slice(&enc_exp(0, 0xF, false, true, [4, 4, 4, 4]));
    ps_mov_isa.push(S_ENDPGM);
    let ps_mov_dxbc = build_dxbc(
        ShaderStage::Fragment,
        &ps_mov_isa,
        &[("SV_Target", 0, 3, 0, 0xF, 0xF)],
    );

    let nyrs = NyrsRootSignature {
        parameters: Vec::new(),
        static_samplers: Vec::new(),
    };
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let dev = create_device_with_callbacks_and_origin(
        host,
        None,
        None,
        None,
        None,
        None,
        DeviceOrigin::Windows,
    );
    let dvt = unsafe { &*dev.vtbl };
    let encoded_rs = nyrs.encode();
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_root_signature)(
                dev.as_void_ptr(),
                0,
                encoded_rs.as_ptr() as *const c_void,
                encoded_rs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            )
        },
        S_OK
    );

    let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        ds: Default::default(),
        hs: Default::default(),
        gs: Default::default(),
        stream_output: Default::default(),
        ib_strip_cut_value: 0,
        cached_pso: Default::default(),
        root_signature: rs_ptr,
        vs: D3D12_SHADER_BYTECODE {
            shader_bytecode: vs_compr_dxbc.as_ptr() as *const c_void,
            byte_length: vs_compr_dxbc.len(),
        },
        ps: D3D12_SHADER_BYTECODE {
            shader_bytecode: ps_mov_dxbc.as_ptr() as *const c_void,
            byte_length: ps_mov_dxbc.len(),
        },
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
        rtv_formats: [DXGI_FORMAT_R16G16B16A16_FLOAT, 0, 0, 0, 0, 0, 0, 0],
        dsv_format: DXGI_FORMAT_UNKNOWN,
        sample_desc: DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
        node_mask: 0,
        flags: 0,
    };

    let pso = unsafe { create_graphics_pipeline_state_object_with_budget(&dev, &desc, 0) }
        .expect("cold paired half-width PSO succeeds");
    let stats = dev.state.shader_cache.stats();
    assert_eq!(
        stats.misses, 2,
        "cold half-width VS+PS PSO must translate VS once and PS once (no retry)"
    );
    assert_eq!(
        stats.entries, 2,
        "cold half-width VS+PS PSO must leave zero dead default-width spvcache entries"
    );

    let PipelineKind::Graphics(tmpl) = &pso.state.kind else {
        panic!("expected graphics pipeline");
    };
    let ps_standalone = dev
        .state
        .shader_cache
        .get_or_compile_with_root_options_and_budget(
            &ps_mov_dxbc,
            ShaderStage::Fragment,
            Some(&nyrs),
            ShaderCompileOptions::default(),
            0,
        )
        .expect("standalone ps");
    assert_ne!(
        tmpl.ps_words().expect("resolved ps").as_slice(),
        ps_standalone.words.as_slice(),
        "paired PS must carry VS half-width param spec"
    );

    // Mesh+PS consistency check on peek_paired_ps_param_widths.
    let ms_compr_dxbc = build_dxbc(ShaderStage::Mesh, &vs_compr_isa, &[]);
    let fresh_cache = crate::shader::ShaderCache::new();
    let peeked_ms = peek_paired_ps_param_widths(
        &fresh_cache,
        &ms_compr_dxbc,
        ShaderStage::Mesh,
        &ps_mov_dxbc,
        &nyrs,
        gfx10_spv::spirv::F32DenormMode::Software,
    );
    assert!(
        peeked_ms.is_some_and(|pw| pw.has_half()),
        "half-width mesh shader must peek merged PS widths"
    );
    // Peek error fallthrough returns None cleanly so full compile surfaces the error.
    let malformed_vs = b"DXBC\x00\x01";
    assert_eq!(
        peek_paired_ps_param_widths(
            &fresh_cache,
            malformed_vs,
            ShaderStage::Vertex,
            &ps_mov_dxbc,
            &nyrs,
            gfx10_spv::spirv::F32DenormMode::Software,
        ),
        None
    );

    unsafe {
        let rs_vt = &*(*(rs_ptr as *const ID3D12RootSignature)).vtbl;
        (rs_vt.unknown.release)(rs_ptr);
    }
}

fn build_mesh_dxbc_for_pso(with_psv0: bool) -> Vec<u8> {
    build_dxil_kind_dxbc_for_pso(13, with_psv0, 0xDEAD_BEEF)
}

fn build_dxil_kind_dxbc_for_pso(kind: u32, with_psv0: bool, salt: u32) -> Vec<u8> {
    use std::io::Write as _;

    use flate2::Compression;
    use flate2::write::ZlibEncoder;

    let isa_words: [u32; 12] = [
        0xBEFC_03FF,
        0x0000_1003, // s_mov_b32 m0, (1 << 12) | 3
        0xBF90_0009, // s_sendmsg MSG_GS_ALLOC_REQ
        0x7E00_02FF,
        0x0002_0100, // v_mov_b32 v0, (0, 1, 2)
        0x7E02_02FF,
        0x3F80_0000, // v_mov_b32 v1, 1.0f
        0xF800_0141,
        0x0000_0000, // exp prim v0
        0xF800_08CF,
        0x0101_0101, // exp pos0 v1..v1 done
        0xBF81_0000, // s_endpgm
    ];
    let mut isa = Vec::with_capacity(isa_words.len() * 4);
    for w in isa_words {
        isa.extend_from_slice(&w.to_le_bytes());
    }
    let code_off = 0x100usize;
    let code_end = code_off + isa.len();
    let mut fssm = vec![0u8; code_end];
    fssm[0..4].copy_from_slice(b"FSSM");
    fssm[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    fssm[8..12].copy_from_slice(&((code_end - 16) as u32).to_le_bytes());
    fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
    fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    fssm[0xC8..0xCC].copy_from_slice(&(isa.len() as u32).to_le_bytes());
    fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    fssm[0xF0..0xF4].copy_from_slice(&salt.to_le_bytes());
    fssm[code_off..code_end].copy_from_slice(&isa);

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&fssm).expect("zlib write");
    let compressed = enc.finish().expect("zlib finish");
    let mut xbch = vec![0u8; 0x18 + compressed.len()];
    xbch[0..4].copy_from_slice(b"XBCH");
    xbch[4..8].copy_from_slice(&3u32.to_le_bytes());
    xbch[8..12].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
    xbch[0x10..0x14].copy_from_slice(&(fssm.len() as u32).to_le_bytes());
    xbch[0x18..].copy_from_slice(&compressed);

    let program_version = (kind << 16) | (6u32 << 4);
    let dxil_len = 24 + 4 + xbch.len();
    let mut dxil = Vec::with_capacity(dxil_len);
    dxil.extend_from_slice(&program_version.to_le_bytes());
    dxil.extend_from_slice(&(dxil_len.div_ceil(4) as u32).to_le_bytes());
    dxil.extend_from_slice(b"DXIL");
    dxil.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    dxil.extend_from_slice(&16u32.to_le_bytes());
    dxil.extend_from_slice(&4u32.to_le_bytes());
    dxil.extend_from_slice(b"NOBC");
    dxil.extend_from_slice(&xbch);

    let mut chunks: Vec<(&[u8; 4], Vec<u8>)> = vec![(b"DXIL", dxil)];
    if with_psv0 {
        let mut psv0 = vec![0u8; 4 + 48];
        psv0[0..4].copy_from_slice(&48u32.to_le_bytes());
        psv0[16..18].copy_from_slice(&3u16.to_le_bytes());
        psv0[18..20].copy_from_slice(&1u16.to_le_bytes());
        psv0[4 + 0x18] = kind as u8;
        psv0[4 + 0x1B] = 2; // Triangle
        psv0[4 + 0x24..4 + 0x28].copy_from_slice(&32u32.to_le_bytes());
        psv0[4 + 0x28..4 + 0x2C].copy_from_slice(&1u32.to_le_bytes());
        psv0[4 + 0x2C..4 + 0x30].copy_from_slice(&1u32.to_le_bytes());
        chunks.push((b"PSV0", psv0));
    }

    let header_len = 32 + 4 * chunks.len();
    let mut body = Vec::new();
    let mut offsets = Vec::new();
    for (fourcc, payload) in &chunks {
        offsets.push((header_len + body.len()) as u32);
        body.extend_from_slice(*fourcc);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
    }
    let total = header_len + body.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 20]);
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&body);
    out
}

fn push_stream_subobj<T: Copy>(stream: &mut Vec<u8>, ty: u32, payload: T) {
    let align = stream.len() % 8;
    if align != 0 {
        stream.resize(stream.len() + (8 - align), 0);
    }
    stream.extend_from_slice(&ty.to_le_bytes());
    let p_align = std::mem::align_of::<T>().max(4);
    let pad = stream.len() % p_align;
    if pad != 0 {
        stream.resize(stream.len() + (p_align - pad), 0);
    }
    let bytes = unsafe {
        std::slice::from_raw_parts(
            (&payload as *const T).cast::<u8>(),
            std::mem::size_of::<T>(),
        )
    };
    stream.extend_from_slice(bytes);
}

fn minimal_spirv_bytes() -> Vec<u8> {
    let words: [u32; 5] = [crate::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn create_empty_rs(dev_ptr: *mut c_void, dvt: &crate::device::ID3D12DeviceVtbl) -> *mut c_void {
    let nyrs = NyrsRootSignature {
        parameters: Vec::new(),
        static_samplers: Vec::new(),
    }
    .encode();
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dvt.create_root_signature)(
                dev_ptr,
                0,
                nyrs.as_ptr().cast(),
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            )
        },
        S_OK
    );
    rs_ptr
}

#[test]
fn create_pipeline_state_ms_only_depth_only_and_reject_splits() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _indirect_guard = crate::cmdlist::tests::indirect_tests::INDIRECT_TELEMETRY_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    // Use test-unique shader blobs so earlier tests that also exercise
    // `build_mesh_dxbc_for_pso` cannot pre-populate the process-global unique
    // MS/AS hash sets before `before = snapshot_gpu_execution_milestones()`.
    let ms_dxbc = build_dxil_kind_dxbc_for_pso(13, true, 0xC0DE_1860);
    let ps_bytes = {
        let rs_empty = NyrsRootSignature {
            parameters: Vec::new(),
            static_samplers: Vec::new(),
        };
        let words = synthesize_empty_fragment_spirv(&rs_empty, false);
        let mut out = Vec::with_capacity(words.len() * 4);
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    };
    let vs_bytes = minimal_spirv_bytes();
    let cs_bytes = minimal_spirv_bytes();
    let as_bytes = b"synthetic-amp-shader-blob-ms-only-split".to_vec();

    // Host WITH mesh_shaders + depth_bounds enabled.
    let host = Arc::new(PipelineRecordingHost::with_mesh_features(true, true));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    let dev_ptr = dev.as_void_ptr();
    let dev_vt = unsafe { &*dev.vtbl };
    let rs_ptr = create_empty_rs(dev_ptr, dev_vt);
    let ms_bc = D3D12_SHADER_BYTECODE {
        shader_bytecode: ms_dxbc.as_ptr().cast(),
        byte_length: ms_dxbc.len(),
    };
    let ps_bc = D3D12_SHADER_BYTECODE {
        shader_bytecode: ps_bytes.as_ptr().cast(),
        byte_length: ps_bytes.len(),
    };
    let vs_bc = D3D12_SHADER_BYTECODE {
        shader_bytecode: vs_bytes.as_ptr().cast(),
        byte_length: vs_bytes.len(),
    };
    let cs_bc = D3D12_SHADER_BYTECODE {
        shader_bytecode: cs_bytes.as_ptr().cast(),
        byte_length: cs_bytes.len(),
    };
    let as_bc = D3D12_SHADER_BYTECODE {
        shader_bytecode: as_bytes.as_ptr().cast(),
        byte_length: as_bytes.len(),
    };

    let call_stream = |d: *mut c_void, stream: &mut Vec<u8>, out: &mut *mut c_void| -> HRESULT {
        let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
            size_in_bytes: stream.len(),
            p_pipeline_state_subobject_stream: stream.as_mut_ptr().cast(),
        };
        let mut trace = CreatePipelineStateTrace::default();
        unsafe {
            create_pipeline_state_inner(d, &desc, &IID_ID3D12PIPELINE_STATE, out, &mut trace, 47)
        }
    };

    let before = snapshot_gpu_execution_milestones();

    // 1. MS + PS succeeds (no INPUT_LAYOUT or PRIMITIVE_TOPOLOGY required).
    let mut rts = D3D12_RT_FORMAT_ARRAY {
        rt_formats: [DXGI_FORMAT_UNKNOWN; 8],
        num_render_targets: 1,
    };
    rts.rt_formats[0] = crate::types::DXGI_FORMAT_R8G8B8A8_UNORM;
    let mut s1 = Vec::new();
    push_stream_subobj(
        &mut s1,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        rs_ptr,
    );
    push_stream_subobj(&mut s1, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms_bc);
    push_stream_subobj(&mut s1, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps_bc);
    push_stream_subobj(
        &mut s1,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
        rts,
    );
    let mut pso_ms_ps: *mut c_void = std::ptr::null_mut();
    assert_eq!(call_stream(dev_ptr, &mut s1, &mut pso_ms_ps), S_OK);
    assert!(!pso_ms_ps.is_null());
    let pso_obj = unsafe { ID3D12PipelineState::from_raw(pso_ms_ps) }.unwrap();
    assert!(matches!(pso_obj.state.kind, PipelineKind::Mesh(_)));

    // 2. Depth-only MS + DEPTH_STENCIL1 depth bounds succeeds.
    let ds1 = D3D12_DEPTH_STENCIL_DESC1 {
        depth_enable: 1,
        depth_write_mask: 1,
        depth_func: 4,
        stencil_enable: 0,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
        front_face: Default::default(),
        back_face: Default::default(),
        depth_bounds_test_enable: 1,
    };
    let mut s2 = Vec::new();
    push_stream_subobj(
        &mut s2,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        rs_ptr,
    );
    push_stream_subobj(&mut s2, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms_bc);
    push_stream_subobj(
        &mut s2,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
        ds1,
    );
    push_stream_subobj(
        &mut s2,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
        crate::types::DXGI_FORMAT_D32_FLOAT,
    );
    let mut pso_depth: *mut c_void = std::ptr::null_mut();
    assert_eq!(call_stream(dev_ptr, &mut s2, &mut pso_depth), S_OK);
    assert!(!pso_depth.is_null());

    // 3. Depth-only MS with color RT present returns E_INVALIDARG (missing_ps).
    let mut s3 = Vec::new();
    push_stream_subobj(
        &mut s3,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        rs_ptr,
    );
    push_stream_subobj(&mut s3, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms_bc);
    push_stream_subobj(
        &mut s3,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
        rts,
    );
    let mut pso_bad: *mut c_void = std::ptr::null_mut();
    assert_eq!(call_stream(dev_ptr, &mut s3, &mut pso_bad), E_INVALIDARG);

    // 4. AS + MS returns E_NOTIMPL and bumps pso_stream_rejects_amp_mesh.
    let mut s4 = Vec::new();
    push_stream_subobj(
        &mut s4,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        rs_ptr,
    );
    push_stream_subobj(&mut s4, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, as_bc);
    push_stream_subobj(&mut s4, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms_bc);
    push_stream_subobj(&mut s4, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps_bc);
    assert_eq!(call_stream(dev_ptr, &mut s4, &mut pso_bad), E_NOTIMPL);

    // 5. Mixed VS + MS returns E_INVALIDARG.
    let mut s5 = Vec::new();
    push_stream_subobj(
        &mut s5,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        rs_ptr,
    );
    push_stream_subobj(&mut s5, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, vs_bc);
    push_stream_subobj(&mut s5, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms_bc);
    assert_eq!(call_stream(dev_ptr, &mut s5, &mut pso_bad), E_INVALIDARG);

    // 6. Mixed CS + MS returns E_INVALIDARG.
    let mut s6 = Vec::new();
    push_stream_subobj(
        &mut s6,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        rs_ptr,
    );
    push_stream_subobj(&mut s6, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS, cs_bc);
    push_stream_subobj(&mut s6, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms_bc);
    assert_eq!(call_stream(dev_ptr, &mut s6, &mut pso_bad), E_INVALIDARG);

    // 7. MS-only on host WITHOUT mesh_shaders returns E_NOTIMPL + mesh_only reject.
    let no_mesh_host = Arc::new(PipelineRecordingHost::with_mesh_features(false, false));
    let nm_dev = create_device(Arc::clone(&no_mesh_host) as Arc<dyn HostGpu>);
    let nm_dev_ptr = nm_dev.as_void_ptr();
    let nm_dev_vt = unsafe { &*nm_dev.vtbl };
    let nm_rs_ptr = create_empty_rs(nm_dev_ptr, nm_dev_vt);
    let mut s7 = Vec::new();
    push_stream_subobj(
        &mut s7,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        nm_rs_ptr,
    );
    push_stream_subobj(&mut s7, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms_bc);
    push_stream_subobj(&mut s7, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps_bc);
    push_stream_subobj(
        &mut s7,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
        rts,
    );
    assert_eq!(call_stream(nm_dev_ptr, &mut s7, &mut pso_bad), E_NOTIMPL);

    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.successful_mesh_psos >= 2);
    assert!(delta.successful_graphics_psos >= 2);
    assert!(delta.pso_stream_rejects_amp_mesh >= 1);
    assert!(delta.pso_stream_rejects_mesh_only >= 1);
    assert!(delta.pso_stream_rejects_mesh_stage >= 2);
    assert!(delta.mesh_pso_unique_ms_hashes >= 1);
    assert!(delta.mesh_pso_unique_as_hashes >= 1);

    // 8. End-to-end SetPipelineState(Mesh) + DrawInstanced fail-closed + ExecuteIndirect(DispatchMesh).
    let bind_before = snapshot_gpu_execution_milestones();
    let mut alloc: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vt.create_command_allocator)(
                dev_ptr,
                0,
                &crate::com::IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc,
            )
        },
        S_OK
    );
    let mut cl_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vt.create_command_list)(
                dev_ptr,
                0,
                0,
                alloc,
                pso_ms_ps,
                &crate::com::IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr,
            )
        },
        S_OK
    );
    let cl_vt = unsafe { &*(*(cl_ptr as *const crate::cmdlist::ID3D12GraphicsCommandList)).vtbl };
    let vp = crate::types::D3D12_VIEWPORT {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: 16.0,
        height: 16.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    unsafe {
        (cl_vt.rs_set_viewports)(cl_ptr, 1, &vp);
        (cl_vt.set_pipeline_state)(cl_ptr, pso_ms_ps);
        (cl_vt.draw_instanced)(cl_ptr, 3, 1, 0, 0);
        (cl_vt.draw_indexed_instanced)(cl_ptr, 3, 1, 0, 0, 0);
    }
    let arg_desc = crate::types::D3D12_INDIRECT_ARGUMENT_DESC {
        ty: crate::types::D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
        data: crate::types::D3D12_INDIRECT_ARGUMENT_UNION::default(),
    };
    let sig_desc = crate::types::D3D12_COMMAND_SIGNATURE_DESC {
        byte_stride: 12,
        num_argument_descs: 1,
        p_argument_descs: &arg_desc,
        node_mask: 0,
    };
    let mut sig_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            (dev_vt.create_command_signature)(
                dev_ptr,
                &sig_desc,
                std::ptr::null_mut(),
                &crate::com::IID_ID3D12COMMAND_SIGNATURE,
                &mut sig_ptr,
            )
        },
        S_OK
    );
    let buf_id = host
        .create_buffer(&BufferDesc {
            size: 64,
            usage: gantry_host_api::resource::BufferUsage {
                indirect: true,
                copy_dest: true,
                ..Default::default()
            },
            memory: gantry_host_api::resource::MemoryClass::Upload,
            initial_state: gantry_host_api::resource::ResourceState::Common,
        })
        .expect("arg buf");
    let tracker = crate::resource::UploadTracker::default();
    let arg_res = crate::resource::new_resource(
        Arc::clone(&host) as Arc<dyn HostGpu>,
        crate::resource::ResourceHandle::Buffer(buf_id),
        crate::types::D3D12_RESOURCE_DESC::buffer(64, 0),
        crate::types::D3D12_HEAP_PROPERTIES::new(crate::types::D3D12_HEAP_TYPE_UPLOAD),
        crate::types::D3D12_HEAP_FLAG_NONE,
        gantry_host_api::resource::MemoryClass::Upload,
        0x1000_0000,
        &tracker,
    );
    unsafe {
        (cl_vt.execute_indirect)(
            cl_ptr,
            sig_ptr,
            1,
            arg_res.as_void_ptr(),
            0,
            std::ptr::null_mut(),
            0,
        );
        (cl_vt.close)(cl_ptr);
    }
    let bind_delta = snapshot_gpu_execution_milestones().saturating_sub(bind_before);
    assert!(bind_delta.mesh_pso_binds >= 1);
    assert!(bind_delta.draw_calls_rejected >= 2);
    assert_eq!(bind_delta.mesh_draws_recorded, 1);

    unsafe {
        (cl_vt.unknown.release)(cl_ptr);
        let sig_vt = &*(*(sig_ptr as *const crate::command_signature::ID3D12CommandSignature)).vtbl;
        (sig_vt.unknown.release)(sig_ptr);
        let pso_vt = &*(*(pso_ms_ps as *const ID3D12PipelineState)).vtbl;
        (pso_vt.unknown.release)(pso_ms_ps);
        let d_pso_vt = &*(*(pso_depth as *const ID3D12PipelineState)).vtbl;
        (d_pso_vt.unknown.release)(pso_depth);
        let rs_vt = &*(*(rs_ptr as *const ID3D12RootSignature)).vtbl;
        (rs_vt.unknown.release)(rs_ptr);
        let nm_rs_vt = &*(*(nm_rs_ptr as *const ID3D12RootSignature)).vtbl;
        (nm_rs_vt.unknown.release)(nm_rs_ptr);
        let alloc_vt = &*(*(alloc as *const crate::allocator::ID3D12CommandAllocator)).vtbl;
        (alloc_vt.unknown.release)(alloc);
    }
}

#[test]
fn xbox_subobj24_dxil_kind_disambiguation_and_live_root_sig_guards() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let ms_dxbc = build_dxil_kind_dxbc_for_pso(13, true, 0xC0DE_0024);
    let task_dxbc = build_dxil_kind_dxbc_for_pso(14, false, 0xC0DE_0014);
    let non_dxbc_bytes = b"not-a-dxbc-container-blob".to_vec();
    let ps_bytes = {
        let rs_empty = NyrsRootSignature {
            parameters: Vec::new(),
            static_samplers: Vec::new(),
        };
        let words = synthesize_empty_fragment_spirv(&rs_empty, false);
        let mut out = Vec::with_capacity(words.len() * 4);
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    };
    let vs_bytes = minimal_spirv_bytes();

    let ms_bc = D3D12_SHADER_BYTECODE {
        shader_bytecode: ms_dxbc.as_ptr().cast(),
        byte_length: ms_dxbc.len(),
    };
    let task_bc = D3D12_SHADER_BYTECODE {
        shader_bytecode: task_dxbc.as_ptr().cast(),
        byte_length: task_dxbc.len(),
    };
    let non_dxbc_bc = D3D12_SHADER_BYTECODE {
        shader_bytecode: non_dxbc_bytes.as_ptr().cast(),
        byte_length: non_dxbc_bytes.len(),
    };
    let ps_bc = D3D12_SHADER_BYTECODE {
        shader_bytecode: ps_bytes.as_ptr().cast(),
        byte_length: ps_bytes.len(),
    };
    let vs_bc = D3D12_SHADER_BYTECODE {
        shader_bytecode: vs_bytes.as_ptr().cast(),
        byte_length: vs_bytes.len(),
    };
    let dummy_bc = D3D12_SHADER_BYTECODE {
        shader_bytecode: 0x1000usize as *const c_void,
        byte_length: 16,
    };
    let mut rts = D3D12_RT_FORMAT_ARRAY {
        rt_formats: [DXGI_FORMAT_UNKNOWN; 8],
        num_render_targets: 1,
    };
    rts.rt_formats[0] = crate::types::DXGI_FORMAT_R8G8B8A8_UNORM;

    let call_stream = |d: *mut c_void,
                       stream: &mut Vec<u8>,
                       out: &mut *mut c_void|
     -> (HRESULT, CreatePipelineStateTrace) {
        let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
            size_in_bytes: stream.len(),
            p_pipeline_state_subobject_stream: stream.as_mut_ptr().cast(),
        };
        let mut trace = CreatePipelineStateTrace::default();
        let hr = unsafe {
            create_pipeline_state_inner(d, &desc, &IID_ID3D12PIPELINE_STATE, out, &mut trace, 47)
        };
        (hr, trace)
    };

    let make_device = |host: Arc<dyn HostGpu>, origin: DeviceOrigin| {
        crate::device::create_device_with_callbacks_and_origin(
            host, None, None, None, None, None, origin,
        )
    };

    // Xbox host WITH mesh_shaders enabled.
    let xbox_host = Arc::new(PipelineRecordingHost::with_mesh_features(true, true));
    let xbox_dev = make_device(
        Arc::clone(&xbox_host) as Arc<dyn HostGpu>,
        DeviceOrigin::Xbox,
    );
    let xbox_ptr = xbox_dev.as_void_ptr();
    let xbox_vt = unsafe { &*xbox_dev.vtbl };
    let xbox_rs = create_empty_rs(xbox_ptr, xbox_vt);

    // Windows host WITH mesh_shaders enabled.
    let win_host = Arc::new(PipelineRecordingHost::with_mesh_features(true, true));
    let win_dev = make_device(
        Arc::clone(&win_host) as Arc<dyn HostGpu>,
        DeviceOrigin::Windows,
    );
    let win_ptr = win_dev.as_void_ptr();
    let win_vt = unsafe { &*win_dev.vtbl };
    let win_rs = create_empty_rs(win_ptr, win_vt);

    // Xbox host WITHOUT mesh_shaders.
    let xbox_no_mesh_host = Arc::new(PipelineRecordingHost::with_mesh_features(false, false));
    let xbox_nm_dev = make_device(
        Arc::clone(&xbox_no_mesh_host) as Arc<dyn HostGpu>,
        DeviceOrigin::Xbox,
    );
    let xbox_nm_ptr = xbox_nm_dev.as_void_ptr();
    let xbox_nm_vt = unsafe { &*xbox_nm_dev.vtbl };
    let xbox_nm_rs = create_empty_rs(xbox_nm_ptr, xbox_nm_vt);

    let before = snapshot_gpu_execution_milestones();

    // 1. Xbox subobj=24 with Mesh (kind 13) DXIL succeeds as MS-only PipelineKind::Mesh.
    let mut s_xbox_mesh = Vec::new();
    push_stream_subobj(
        &mut s_xbox_mesh,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        xbox_rs,
    );
    push_stream_subobj(
        &mut s_xbox_mesh,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
        ms_bc,
    );
    push_stream_subobj(
        &mut s_xbox_mesh,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
        ps_bc,
    );
    push_stream_subobj(
        &mut s_xbox_mesh,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
        rts,
    );
    let mut pso_xbox_mesh: *mut c_void = std::ptr::null_mut();
    let (hr, tr) = call_stream(xbox_ptr, &mut s_xbox_mesh, &mut pso_xbox_mesh);
    assert_eq!(hr, S_OK);
    assert!(!pso_xbox_mesh.is_null());
    assert_eq!(tr.reject_reason, None);
    assert_eq!(tr.dxil_kind, None);
    let pso_obj = unsafe { ID3D12PipelineState::from_raw(pso_xbox_mesh) }.unwrap();
    assert!(matches!(pso_obj.state.kind, PipelineKind::Mesh(_)));

    // Reclassified Xbox subobj=24=Mesh + VS hits mixed_vs_ms.
    let mut s_xbox_mesh_vs = Vec::new();
    push_stream_subobj(
        &mut s_xbox_mesh_vs,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        xbox_rs,
    );
    push_stream_subobj(
        &mut s_xbox_mesh_vs,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
        ms_bc,
    );
    push_stream_subobj(
        &mut s_xbox_mesh_vs,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
        vs_bc,
    );
    let mut pso_bad: *mut c_void = std::ptr::null_mut();
    let (hr, tr) = call_stream(xbox_ptr, &mut s_xbox_mesh_vs, &mut pso_bad);
    assert_eq!(hr, E_INVALIDARG);
    assert_eq!(tr.reject_reason, None);
    assert_eq!(tr.kind, "mixed");

    // Reclassified Xbox subobj=24=Mesh on host WITHOUT mesh_shaders rejects as mesh_only.
    let mut s_xbox_nm = Vec::new();
    push_stream_subobj(
        &mut s_xbox_nm,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        xbox_nm_rs,
    );
    push_stream_subobj(
        &mut s_xbox_nm,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
        ms_bc,
    );
    push_stream_subobj(
        &mut s_xbox_nm,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
        ps_bc,
    );
    push_stream_subobj(
        &mut s_xbox_nm,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
        rts,
    );
    let (hr, tr) = call_stream(xbox_nm_ptr, &mut s_xbox_nm, &mut pso_bad);
    assert_eq!(hr, E_NOTIMPL);
    assert_eq!(tr.reject_reason, Some("unsupported_mesh_shaders"));
    assert_eq!(
        tr.reject_subobj,
        Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS)
    );
    assert_eq!(tr.dxil_kind, None);

    // 2. Xbox subobj=24=Task (kind 14), non-DXBC bytes, and 24+25 together all fail closed.
    let mut s_xbox_task = Vec::new();
    push_stream_subobj(
        &mut s_xbox_task,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        xbox_rs,
    );
    push_stream_subobj(
        &mut s_xbox_task,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
        task_bc,
    );
    push_stream_subobj(
        &mut s_xbox_task,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
        ps_bc,
    );
    let (hr, tr) = call_stream(xbox_ptr, &mut s_xbox_task, &mut pso_bad);
    assert_eq!(hr, E_NOTIMPL);
    assert_eq!(tr.reject_reason, Some("unsupported_amp_shader"));
    assert_eq!(
        tr.reject_subobj,
        Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS)
    );
    assert_eq!(tr.dxil_kind, Some(14));

    let mut s_xbox_nondxbc = Vec::new();
    push_stream_subobj(
        &mut s_xbox_nondxbc,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        xbox_rs,
    );
    push_stream_subobj(
        &mut s_xbox_nondxbc,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
        non_dxbc_bc,
    );
    push_stream_subobj(
        &mut s_xbox_nondxbc,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
        ps_bc,
    );
    let (hr, tr) = call_stream(xbox_ptr, &mut s_xbox_nondxbc, &mut pso_bad);
    assert_eq!(hr, E_NOTIMPL);
    assert_eq!(tr.reject_reason, Some("unsupported_amp_shader"));
    assert_eq!(
        tr.reject_subobj,
        Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS)
    );
    assert_eq!(tr.dxil_kind, None);

    let mut s_xbox_24_25 = Vec::new();
    push_stream_subobj(
        &mut s_xbox_24_25,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        xbox_rs,
    );
    push_stream_subobj(
        &mut s_xbox_24_25,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
        ms_bc,
    );
    push_stream_subobj(
        &mut s_xbox_24_25,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
        ms_bc,
    );
    push_stream_subobj(
        &mut s_xbox_24_25,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
        ps_bc,
    );
    let (hr, tr) = call_stream(xbox_ptr, &mut s_xbox_24_25, &mut pso_bad);
    assert_eq!(hr, E_NOTIMPL);
    assert_eq!(tr.reject_reason, Some("unsupported_amp_shader"));
    assert_eq!(
        tr.reject_subobj,
        Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS)
    );
    assert_eq!(tr.dxil_kind, None);

    // 3. Xbox subobj=24=Mesh + IB_STRIP_CUT_VALUE or GS still fails closed with real non-AS reason.
    let mut s_xbox_ib = Vec::new();
    push_stream_subobj(
        &mut s_xbox_ib,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        xbox_rs,
    );
    push_stream_subobj(
        &mut s_xbox_ib,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
        ms_bc,
    );
    push_stream_subobj(
        &mut s_xbox_ib,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE,
        2u32,
    );
    let (hr, tr) = call_stream(xbox_ptr, &mut s_xbox_ib, &mut pso_bad);
    assert_eq!(hr, E_NOTIMPL);
    assert_eq!(tr.reject_reason, Some("unsupported_ib_strip_cut"));
    assert_eq!(
        tr.reject_subobj,
        Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE)
    );
    assert_eq!(tr.dxil_kind, None);

    let mut s_xbox_gs = Vec::new();
    push_stream_subobj(
        &mut s_xbox_gs,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        xbox_rs,
    );
    push_stream_subobj(
        &mut s_xbox_gs,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
        ms_bc,
    );
    push_stream_subobj(
        &mut s_xbox_gs,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS,
        dummy_bc,
    );
    let (hr, tr) = call_stream(xbox_ptr, &mut s_xbox_gs, &mut pso_bad);
    assert_eq!(hr, E_NOTIMPL);
    assert_eq!(tr.reject_reason, Some("unsupported_shader_stage"));
    assert_eq!(
        tr.reject_subobj,
        Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS)
    );
    assert_eq!(tr.dxil_kind, None);

    // 4. Windows subobj=24=Mesh still returns E_NOTIMPL without inspecting DXIL.
    let mut s_win_mesh = Vec::new();
    push_stream_subobj(
        &mut s_win_mesh,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        win_rs,
    );
    push_stream_subobj(
        &mut s_win_mesh,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
        ms_bc,
    );
    push_stream_subobj(
        &mut s_win_mesh,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
        ps_bc,
    );
    push_stream_subobj(
        &mut s_win_mesh,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
        rts,
    );
    let (hr, tr) = call_stream(win_ptr, &mut s_win_mesh, &mut pso_bad);
    assert_eq!(hr, E_NOTIMPL);
    assert_eq!(tr.reject_reason, Some("unsupported_amp_shader"));
    assert_eq!(
        tr.reject_subobj,
        Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS)
    );
    assert_eq!(tr.dxil_kind, None);

    // 5. Forged (non-live) root signature pointer with unreadable dummy bytecode pointer returns
    //    E_NOTIMPL without dereferencing either pointer.
    let forged_rs: *mut c_void = 0xDEAD_BEEFusize as *mut c_void;
    let bogus_bc = D3D12_SHADER_BYTECODE {
        shader_bytecode: 0xBAD0_0000usize as *const c_void,
        byte_length: 64,
    };
    let mut s_forged = Vec::new();
    push_stream_subobj(
        &mut s_forged,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        forged_rs,
    );
    push_stream_subobj(
        &mut s_forged,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
        bogus_bc,
    );
    let (hr, tr) = call_stream(xbox_ptr, &mut s_forged, &mut pso_bad);
    assert_eq!(hr, E_NOTIMPL);
    assert_eq!(tr.reject_reason, Some("unsupported_amp_shader"));
    assert_eq!(
        tr.reject_subobj,
        Some(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS)
    );
    assert_eq!(tr.dxil_kind, None);

    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.successful_mesh_psos >= 1);
    assert!(delta.pso_stream_rejects_amp_mesh >= 5);
    assert!(delta.pso_stream_rejects_mesh_only >= 1);
    assert!(delta.pso_stream_rejects_mesh_stage >= 6);
    assert!(delta.mesh_pso_unique_ms_hashes >= 1);
    assert!(delta.mesh_pso_unique_as_hashes >= 2);

    unsafe {
        let pso_vt = &*(*(pso_xbox_mesh as *const ID3D12PipelineState)).vtbl;
        (pso_vt.unknown.release)(pso_xbox_mesh);
        let rs_vt = &*(*(xbox_rs as *const ID3D12RootSignature)).vtbl;
        (rs_vt.unknown.release)(xbox_rs);
        let win_rs_vt = &*(*(win_rs as *const ID3D12RootSignature)).vtbl;
        (win_rs_vt.unknown.release)(win_rs);
        let nm_rs_vt = &*(*(xbox_nm_rs as *const ID3D12RootSignature)).vtbl;
        (nm_rs_vt.unknown.release)(xbox_nm_rs);
    }
}

#[test]
fn parse_eager_pipelines_requires_an_explicit_truthy_value() {
    assert!(!parse_eager_pipelines(None));
    for off in ["", "0", "false", "no", "off", "2", "eager"] {
        assert!(!parse_eager_pipelines(Some(off)), "{off:?}");
    }
    for on in ["1", "true", "TRUE", " yes ", "On"] {
        assert!(parse_eager_pipelines(Some(on)), "{on:?}");
    }
}

/// Create a minimal VS+PS graphics PSO (raw SPIR-V blobs) through the device vtable.
fn create_minimal_gfx_pso(
    dev: &ComPtr<ID3D12Device>,
    rs_ptr: *mut c_void,
    rtv_format: DXGI_FORMAT,
) -> *mut c_void {
    let spirv: Vec<u8> = [0x0723_0203u32, 0x0001_0600, 0, 1, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let mut desc: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
    desc.root_signature = rs_ptr;
    desc.vs = D3D12_SHADER_BYTECODE {
        shader_bytecode: spirv.as_ptr() as *const c_void,
        byte_length: spirv.len(),
    };
    desc.ps = desc.vs;
    desc.num_render_targets = 1;
    desc.rtv_formats[0] = rtv_format;
    desc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    desc.sample_desc = DXGI_SAMPLE_DESC {
        count: 1,
        quality: 0,
    };
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_graphics_pipeline_state)(
            dev.as_void_ptr(),
            &desc,
            &IID_ID3D12PIPELINE_STATE,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!out.is_null());
    out
}

fn graphics_template_of(pso_ptr: *mut c_void) -> Arc<GraphicsPipelineTemplate> {
    let pso = unsafe { &*(pso_ptr as *const ID3D12PipelineState) };
    let PipelineKind::Graphics(tmpl) = &pso.state.kind else {
        panic!("expected graphics pipeline");
    };
    Arc::clone(tmpl)
}

fn release_com(ptr: *mut c_void) {
    unsafe {
        let vt = &*(*(ptr as *const ID3D12PipelineState)).vtbl;
        (vt.unknown.release)(ptr);
    }
}

#[test]
fn deferred_graphics_pso_dedups_canonically_with_distinct_com_objects() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(PipelineRecordingHost::new(false));
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&dyn_host));
    assert!(!dev.state.eager_pipelines(), "deferred is the default");
    let nyrs = NyrsRootSignature {
        parameters: Vec::new(),
        static_samplers: Vec::new(),
    }
    .encode();
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_root_signature)(
                dev.as_void_ptr(),
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            )
        },
        S_OK
    );

    let before = crate::trace::snapshot_gpu_execution_milestones();
    let a = create_minimal_gfx_pso(&dev, rs_ptr, DXGI_FORMAT_R8G8B8A8_UNORM);
    let b = create_minimal_gfx_pso(&dev, rs_ptr, DXGI_FORMAT_R8G8B8A8_UNORM);
    let c = create_minimal_gfx_pso(&dev, rs_ptr, DXGI_FORMAT_R16G16B16A16_FLOAT);

    // Deferred Option B: translation/validation/dedup ran, but no host pipeline exists yet.
    assert!(host.take_calls().is_empty());
    // Every guest Create returns its own COM object ...
    assert_ne!(a, b);
    assert_ne!(a, c);
    // ... but identical canonical state shares one template; different RT format does not.
    let (ta, tb, tc) = (
        graphics_template_of(a),
        graphics_template_of(b),
        graphics_template_of(c),
    );
    assert!(Arc::ptr_eq(&ta, &tb));
    assert!(!Arc::ptr_eq(&ta, &tc));
    assert_eq!(dev.state.graphics_pso_registry.entry_count(), 2);
    assert_eq!(ta.variants.materialized_len(), 0);

    // `successful_graphics_psos` counts successful guest creates, not host materializations.
    let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.successful_graphics_psos >= 3);
    assert!(delta.pso.created_total[0] >= 3);
    assert!(delta.pso.unique_canonical[0] >= 2);

    // Materializing through either COM object's (shared) template creates ONE host pipeline.
    let id_a = ta
        .get_or_create(dyn_host.as_ref(), ta.base_topology)
        .expect("materialize");
    let id_b = tb
        .get_or_create(dyn_host.as_ref(), tb.base_topology)
        .expect("shared variant");
    assert_eq!(id_a, id_b);
    assert_eq!(host.take_calls().len(), 1);

    // Guest Release semantics stay intact: releasing one object leaves the sharer valid.
    release_com(a);
    assert_eq!(tb.variants.materialized_len(), 1);
    let still_b = graphics_template_of(b);
    assert!(Arc::ptr_eq(&still_b, &tb));
    drop((ta, tb, tc, still_b));
    release_com(b);
    release_com(c);
    // Dead templates are removed from the registry, never leaked.
    assert_eq!(dev.state.graphics_pso_registry.entry_count(), 0);
    unsafe {
        let rs_vt = &*(*(rs_ptr as *const ID3D12RootSignature)).vtbl;
        (rs_vt.unknown.release)(rs_ptr);
    }
}

#[test]
fn eager_override_creates_the_base_host_pipeline_inside_create() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(PipelineRecordingHost::new(false));
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&dyn_host));
    dev.state.set_eager_pipelines(true);
    assert!(dev.state.eager_pipelines());
    let nyrs = NyrsRootSignature {
        parameters: Vec::new(),
        static_samplers: Vec::new(),
    }
    .encode();
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            ((*dev.vtbl).create_root_signature)(
                dev.as_void_ptr(),
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            )
        },
        S_OK
    );
    let a = create_minimal_gfx_pso(&dev, rs_ptr, DXGI_FORMAT_R8G8B8A8_UNORM);
    assert_eq!(host.take_calls().len(), 1, "eager mode creates at Create*");
    assert_eq!(graphics_template_of(a).variants.materialized_len(), 1);
    // A deduplicated twin reuses the already materialized pipeline: no second host create.
    let b = create_minimal_gfx_pso(&dev, rs_ptr, DXGI_FORMAT_R8G8B8A8_UNORM);
    assert!(host.take_calls().is_empty());
    release_com(a);
    release_com(b);
    unsafe {
        let rs_vt = &*(*(rs_ptr as *const ID3D12RootSignature)).vtbl;
        (rs_vt.unknown.release)(rs_ptr);
    }
}

fn release_rs(rs_ptr: *mut c_void) {
    unsafe {
        let rs_vt = &*(*(rs_ptr as *const ID3D12RootSignature)).vtbl;
        (rs_vt.unknown.release)(rs_ptr);
    }
}

/// Create a compute PSO from raw SPIR-V words through the device vtable (slot 11).
fn create_compute_pso_words(
    dev: &ComPtr<ID3D12Device>,
    rs_ptr: *mut c_void,
    marker: u32,
) -> *mut c_void {
    let spirv: Vec<u8> = [crate::SPIRV_MAGIC, 0x0001_0600, marker, 1, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        root_signature: rs_ptr,
        cs: D3D12_SHADER_BYTECODE {
            shader_bytecode: spirv.as_ptr() as *const c_void,
            byte_length: spirv.len(),
        },
        node_mask: 0,
        cached_pso: std::ptr::null(),
        cached_pso_size: 0,
        flags: 0,
    };
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_compute_pipeline_state)(
            dev.as_void_ptr(),
            &desc,
            &IID_ID3D12PIPELINE_STATE,
            &mut out,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!out.is_null());
    out
}

fn compute_template_of(pso_ptr: *mut c_void) -> Arc<crate::pipeline::ComputePipelineTemplate> {
    let pso = unsafe { &*(pso_ptr as *const ID3D12PipelineState) };
    let PipelineKind::Compute(tmpl) = &pso.state.kind else {
        panic!("expected compute pipeline");
    };
    Arc::clone(tmpl)
}

fn mesh_template_of(pso_ptr: *mut c_void) -> Arc<crate::pipeline::MeshPipelineTemplate> {
    let pso = unsafe { &*(pso_ptr as *const ID3D12PipelineState) };
    let PipelineKind::Mesh(tmpl) = &pso.state.kind else {
        panic!("expected mesh pipeline");
    };
    Arc::clone(tmpl)
}

/// Create an MS+PS mesh PSO through a pipeline-state stream, returning the HRESULT.
fn try_create_mesh_pso_stream(
    dev: &ComPtr<ID3D12Device>,
    rs_ptr: *mut c_void,
    rtv_format: DXGI_FORMAT,
) -> (HRESULT, *mut c_void) {
    let ms_dxbc = build_mesh_dxbc_for_pso(true);
    let ps_bytes: Vec<u8> = {
        let rs_empty = NyrsRootSignature {
            parameters: Vec::new(),
            static_samplers: Vec::new(),
        };
        synthesize_empty_fragment_spirv(&rs_empty, false)
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect()
    };
    try_create_mesh_pso_stream_with(dev, rs_ptr, rtv_format, &ms_dxbc, &ps_bytes)
}

/// [`try_create_mesh_pso_stream`] over caller-supplied mesh and pixel bytecode.
fn try_create_mesh_pso_stream_with(
    dev: &ComPtr<ID3D12Device>,
    rs_ptr: *mut c_void,
    rtv_format: DXGI_FORMAT,
    ms_dxbc: &[u8],
    ps_bytes: &[u8],
) -> (HRESULT, *mut c_void) {
    try_create_mesh_pso_stream_blended(dev, rs_ptr, &[rtv_format], ms_dxbc, ps_bytes, None)
}

fn try_create_mesh_pso_stream_blended(
    dev: &ComPtr<ID3D12Device>,
    rs_ptr: *mut c_void,
    rtv_formats: &[DXGI_FORMAT],
    ms_dxbc: &[u8],
    ps_bytes: &[u8],
    blend: Option<D3D12_BLEND_DESC>,
) -> (HRESULT, *mut c_void) {
    let ms_bc = D3D12_SHADER_BYTECODE {
        shader_bytecode: ms_dxbc.as_ptr().cast(),
        byte_length: ms_dxbc.len(),
    };
    let ps_bc = D3D12_SHADER_BYTECODE {
        shader_bytecode: ps_bytes.as_ptr().cast(),
        byte_length: ps_bytes.len(),
    };
    let mut rts = D3D12_RT_FORMAT_ARRAY {
        rt_formats: [DXGI_FORMAT_UNKNOWN; 8],
        num_render_targets: rtv_formats.len() as u32,
    };
    rts.rt_formats[..rtv_formats.len()].copy_from_slice(rtv_formats);
    let mut stream = Vec::new();
    push_stream_subobj(
        &mut stream,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        rs_ptr,
    );
    push_stream_subobj(&mut stream, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms_bc);
    push_stream_subobj(&mut stream, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps_bc);
    push_stream_subobj(
        &mut stream,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
        rts,
    );
    if let Some(blend) = blend {
        push_stream_subobj(
            &mut stream,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND,
            blend,
        );
    }
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        size_in_bytes: stream.len(),
        p_pipeline_state_subobject_stream: stream.as_mut_ptr().cast(),
    };
    let mut trace = CreatePipelineStateTrace::default();
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        create_pipeline_state_inner(
            dev.as_void_ptr(),
            &desc,
            &IID_ID3D12PIPELINE_STATE,
            &mut out,
            &mut trace,
            47,
        )
    };
    (hr, out)
}

fn create_mesh_pso_stream(
    dev: &ComPtr<ID3D12Device>,
    rs_ptr: *mut c_void,
    rtv_format: DXGI_FORMAT,
) -> *mut c_void {
    let (hr, out) = try_create_mesh_pso_stream(dev, rs_ptr, rtv_format);
    assert_eq!(hr, S_OK);
    assert!(!out.is_null());
    out
}

#[test]
fn a_blending_mesh_stream_leaves_its_integer_target_unblended() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(PipelineRecordingHost::with_mesh_features(true, true));
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = create_device(dyn_host);
    let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });
    let ms_dxbc = build_mesh_dxbc_for_pso(true);
    let ps_bytes: Vec<u8> = synthesize_empty_fragment_spirv(
        &NyrsRootSignature {
            parameters: Vec::new(),
            static_samplers: Vec::new(),
        },
        false,
    )
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect();
    // One state for every target, as when independent blending is off.
    let mut blend = D3D12_BLEND_DESC::default();
    blend.render_target[0].blend_enable = 1;
    blend.render_target[0].render_target_write_mask = 1;
    let (hr, pso) = try_create_mesh_pso_stream_blended(
        &dev,
        rs_ptr,
        &[
            crate::types::DXGI_FORMAT_R32_FLOAT,
            crate::types::DXGI_FORMAT_R8_UINT,
        ],
        &ms_dxbc,
        &ps_bytes,
        Some(blend),
    );
    assert_eq!(hr, S_OK);
    let targets = mesh_template_of(pso).render_targets.clone();
    let got: Vec<_> = targets
        .iter()
        .map(|t| (t.blend.enabled, t.write_mask.bits()))
        .collect();
    assert_eq!(got, [(true, 1), (false, 1)]);
    release_com(pso);
    release_rs(rs_ptr);
}

#[test]
fn deferred_mesh_pso_dedups_canonically_with_distinct_com_objects() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(PipelineRecordingHost::with_mesh_features(true, true));
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&dyn_host));
    assert!(!dev.state.eager_pipelines(), "deferred is the default");
    let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });

    let before = crate::trace::snapshot_gpu_execution_milestones();
    let a = create_mesh_pso_stream(&dev, rs_ptr, DXGI_FORMAT_R8G8B8A8_UNORM);
    let b = create_mesh_pso_stream(&dev, rs_ptr, DXGI_FORMAT_R8G8B8A8_UNORM);
    let c = create_mesh_pso_stream(&dev, rs_ptr, crate::types::DXGI_FORMAT_R16G16B16A16_FLOAT);

    // Deferred Option B: translation/validation/dedup ran, but no host pipeline exists yet.
    assert!(host.mesh_calls.lock().unwrap().is_empty());
    assert_ne!(a, b);
    assert_ne!(a, c);
    let (ta, tb, tc) = (
        mesh_template_of(a),
        mesh_template_of(b),
        mesh_template_of(c),
    );
    assert!(
        Arc::ptr_eq(&ta, &tb),
        "identical canonical state shares a template"
    );
    assert!(!Arc::ptr_eq(&ta, &tc), "different RT format does not");
    assert!(!ta.is_materialized());
    assert_eq!(dev.state.mesh_pso_registry.entry_count(), 2);
    let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.successful_mesh_psos >= 3);
    assert!(delta.pso.created_total[1] >= 3);
    assert!(delta.pso.unique_canonical[1] >= 2);

    // Materializing through either COM object's (shared) template creates ONE host pipeline.
    let id_a = ta.get_or_create(dyn_host.as_ref()).expect("materialize");
    let id_b = tb
        .get_or_create(dyn_host.as_ref())
        .expect("shared pipeline");
    assert_eq!(id_a, id_b);
    assert_eq!(host.mesh_calls.lock().unwrap().len(), 1);
    // The host-creation inputs are retained on the template.
    assert_eq!(ta.render_targets.len(), 1);
    assert!(ta.ms_words().is_some_and(|w| !w.is_empty()));
    assert!(ta.ps_words().is_some_and(|w| !w.is_empty()));

    // Guest Release semantics stay intact: releasing one object leaves the sharer valid.
    release_com(a);
    assert!(tb.is_materialized());
    drop((ta, tb, tc));
    release_com(b);
    release_com(c);
    assert_eq!(dev.state.mesh_pso_registry.entry_count(), 0);
    release_rs(rs_ptr);
}

#[test]
fn eager_override_creates_the_mesh_host_pipeline_inside_create() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(PipelineRecordingHost::with_mesh_features(true, true));
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&dyn_host));
    dev.state.set_eager_pipelines(true);
    let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });
    let a = create_mesh_pso_stream(&dev, rs_ptr, DXGI_FORMAT_R8G8B8A8_UNORM);
    assert_eq!(
        host.mesh_calls.lock().unwrap().len(),
        1,
        "eager creates inside Create*"
    );
    assert!(mesh_template_of(a).is_materialized());
    // A deduplicated twin reuses the already materialized pipeline: no second host create.
    let b = create_mesh_pso_stream(&dev, rs_ptr, DXGI_FORMAT_R8G8B8A8_UNORM);
    assert_eq!(host.mesh_calls.lock().unwrap().len(), 1);
    release_com(a);
    release_com(b);
    release_rs(rs_ptr);
}

#[test]
fn eager_mesh_host_failure_is_reported_at_create_but_deferred_failure_is_not() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    // Every host mesh pipeline create fails.
    let host = Arc::new(PipelineRecordingHost::with_mesh_features(true, true));
    host.fail_mesh_create.store(true, Ordering::Relaxed);
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&dyn_host));
    let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });

    // Deferred (default): the PSO creates fine; the failure surfaces at first bind instead.
    let a = create_mesh_pso_stream(&dev, rs_ptr, DXGI_FORMAT_R8G8B8A8_UNORM);
    assert!(!mesh_template_of(a).is_materialized());
    release_com(a);
    assert_eq!(dev.state.mesh_pso_registry.entry_count(), 0);

    // Eager: create-time host failure is reported from Create*PipelineState (and the failed
    // candidate is never left behind in the canonical registry).
    dev.state.set_eager_pipelines(true);
    let (hr, out) = try_create_mesh_pso_stream(&dev, rs_ptr, DXGI_FORMAT_R8G8B8A8_UNORM);
    assert_eq!(hr, E_FAIL);
    assert!(out.is_null());
    assert_eq!(dev.state.mesh_pso_registry.entry_count(), 0);
    release_rs(rs_ptr);
}
#[test]
fn deferred_compute_pso_dedups_canonically_with_distinct_com_objects() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(PipelineRecordingHost::new(false));
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&dyn_host));
    dev.state.set_prewarm_cold_compute(false);
    assert!(!dev.state.eager_pipelines(), "deferred is the default");
    let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });

    let before = crate::trace::snapshot_gpu_execution_milestones();
    let a = create_compute_pso_words(&dev, rs_ptr, 1);
    let b = create_compute_pso_words(&dev, rs_ptr, 1);
    let c = create_compute_pso_words(&dev, rs_ptr, 2);

    assert!(
        host.compute_calls.lock().unwrap().is_empty(),
        "no host create yet"
    );
    assert_ne!(a, b);
    let (ta, tb, tc) = (
        compute_template_of(a),
        compute_template_of(b),
        compute_template_of(c),
    );
    assert!(Arc::ptr_eq(&ta, &tb));
    assert!(!Arc::ptr_eq(&ta, &tc));
    assert!(!ta.is_materialized());
    assert_eq!(dev.state.compute_pso_registry.entry_count(), 2);
    let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.successful_compute_psos >= 3);
    assert!(delta.pso.created_total[2] >= 3);
    assert!(delta.pso.unique_canonical[2] >= 2);

    let id_a = ta
        .get_or_create_owned(&dev.state.host, &dev.state.deferred_host_handle_reaper)
        .expect("materialize")
        .id();
    let id_b = tb
        .get_or_create_owned(&dev.state.host, &dev.state.deferred_host_handle_reaper)
        .expect("shared pipeline")
        .id();
    assert_eq!(id_a, id_b);
    assert_eq!(host.compute_calls.lock().unwrap().len(), 1);

    release_com(a);
    assert!(tb.is_materialized());
    drop((ta, tb, tc));
    release_com(b);
    release_com(c);
    assert_eq!(dev.state.compute_pso_registry.entry_count(), 0);
    release_rs(rs_ptr);
}

#[test]
fn eager_override_creates_the_compute_host_pipeline_inside_create() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(PipelineRecordingHost::new(false));
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = create_device(Arc::clone(&dyn_host));
    dev.state.set_eager_pipelines(true);
    let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });
    let a = create_compute_pso_words(&dev, rs_ptr, 1);
    assert_eq!(
        host.compute_calls.lock().unwrap().len(),
        1,
        "eager creates inside Create*"
    );
    assert!(compute_template_of(a).is_materialized());
    let b = create_compute_pso_words(&dev, rs_ptr, 1);
    assert_eq!(
        host.compute_calls.lock().unwrap().len(),
        1,
        "dedup twin shares the pipeline"
    );
    let c = create_compute_pso_words(&dev, rs_ptr, 3);
    assert_eq!(host.compute_calls.lock().unwrap().len(), 2);
    release_com(a);
    release_com(b);
    release_com(c);
    release_rs(rs_ptr);
}

// -----------------------------------------------------------------------------------------
// Deferred compute SPIR-V translation (#783 Option A, stage 1)
// -----------------------------------------------------------------------------------------

fn device_with_origin(host: Arc<dyn HostGpu>, origin: DeviceOrigin) -> ComPtr<ID3D12Device> {
    crate::device::create_device_with_callbacks_and_origin(
        host, None, None, None, None, None, origin,
    )
}

fn compute_misses(dev: &ComPtr<ID3D12Device>) -> u64 {
    dev.state.shader_cache.stats().misses
}

#[test]
fn xbox_many_create_few_bind_translates_only_the_bound_compute_psos() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(PipelineRecordingHost::new(false));
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = device_with_origin(Arc::clone(&dyn_host), DeviceOrigin::Xbox);
    dev.state.set_prewarm_cold_compute(false);
    assert!(
        dev.state.defers_translation(),
        "deferred is the Xbox default"
    );
    let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });

    let before = crate::trace::snapshot_gpu_execution_milestones();
    let psos: Vec<*mut c_void> = (1..=20)
        .map(|marker| create_compute_pso_words(&dev, rs_ptr, marker))
        .collect();
    let templates: Vec<_> = psos.iter().map(|p| compute_template_of(*p)).collect();

    // Fresh cache, 20 distinct creates: nothing was translated or compiled.
    let stats = dev.state.shader_cache.stats();
    assert_eq!((stats.misses, stats.hits, stats.entries), (0, 0, 0));
    assert!(host.compute_calls.lock().unwrap().is_empty());
    assert!(
        templates
            .iter()
            .all(|t| t.is_translation_pending() && !t.is_materialized())
    );
    assert_eq!(dev.state.compute_pso_registry.entry_count(), 20);
    let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.successful_compute_psos >= 20);
    assert!(delta.pso.created_total[2] >= 20);
    assert!(delta.pso.unique_canonical[2] >= 20);

    // Bind (materialize) only two of them: exactly those two translate.
    for idx in [3usize, 11] {
        templates[idx]
            .get_or_create_owned(&dev.state.host, &dev.state.deferred_host_handle_reaper)
            .expect("demand materialize");
    }
    let stats = dev.state.shader_cache.stats();
    assert_eq!(
        (stats.misses, stats.entries),
        (2, 2),
        "only bound PSOs translate"
    );
    assert_eq!(host.compute_calls.lock().unwrap().len(), 2);
    assert_eq!(
        templates
            .iter()
            .filter(|t| t.is_translation_pending())
            .count(),
        18
    );
    let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.pso.demand_compile_count >= 2);
    assert!(delta.pso.materialized[2] >= 2);
    // The translate phase timer ran inside the leader, so the work is still accounted.
    assert!(delta.pso.shader_translate_us[2] > 0 || delta.pso.demand_compile_us_total > 0);

    drop(templates);
    for pso in psos {
        release_com(pso);
    }
    release_rs(rs_ptr);
}

#[test]
fn eager_translation_override_restores_create_time_translation_on_xbox() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    assert!(!parse_eager_translation(None));
    assert!(!parse_eager_translation(Some("0")));
    assert!(parse_eager_translation(Some(" TRUE ")));

    let host = Arc::new(PipelineRecordingHost::new(false));
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = device_with_origin(Arc::clone(&dyn_host), DeviceOrigin::Xbox);
    dev.state.set_prewarm_cold_compute(false);
    let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });
    dev.state.set_eager_translation(true);
    assert!(dev.state.eager_translation() && !dev.state.defers_translation());

    let a = create_compute_pso_words(&dev, rs_ptr, 1);
    let b = create_compute_pso_words(&dev, rs_ptr, 1);
    let c = create_compute_pso_words(&dev, rs_ptr, 2);
    // Translation ran inside Create* (once per distinct raw shader), the host pipeline did
    // not, and the resolved metadata is available before any bind.
    assert_eq!(compute_misses(&dev), 2);
    let ta = compute_template_of(a);
    assert!(!ta.is_translation_pending() && ta.resolved_meta().is_some());
    assert!(!ta.is_materialized());
    assert!(host.compute_calls.lock().unwrap().is_empty());
    assert!(Arc::ptr_eq(&ta, &compute_template_of(b)));
    drop(ta);

    // `NYXIA_EAGER_PIPELINES=1` implies eager translation without the dedicated flag.
    let dev2 = device_with_origin(Arc::clone(&dyn_host), DeviceOrigin::Xbox);
    assert!(!dev2.state.eager_translation());
    dev2.state.set_eager_pipelines(true);
    assert!(dev2.state.eager_translation() && !dev2.state.defers_translation());

    release_com(a);
    release_com(b);
    release_com(c);
    release_rs(rs_ptr);
}

#[test]
fn windows_origin_compute_create_translates_eagerly_and_fails_closed() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(PipelineRecordingHost::new(false));
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = device_with_origin(Arc::clone(&dyn_host), DeviceOrigin::Windows);
    assert!(!dev.state.defers_translation());
    let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });

    let malformed = b"this is not a shader blob".to_vec();
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        root_signature: rs_ptr,
        cs: D3D12_SHADER_BYTECODE {
            shader_bytecode: malformed.as_ptr() as *const c_void,
            byte_length: malformed.len(),
        },
        node_mask: 0,
        cached_pso: std::ptr::null(),
        cached_pso_size: 0,
        flags: 0,
    };
    let mut out: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        ((*dev.vtbl).create_compute_pipeline_state)(
            dev.as_void_ptr(),
            &desc,
            &IID_ID3D12PIPELINE_STATE,
            &mut out,
        )
    };
    // Unchanged create-time failure mapping: every translation error is `E_FAIL`, and the
    // translation really ran inside Create* (a cache miss, not a deferred no-op).
    assert_eq!(hr, E_FAIL);
    assert!(out.is_null());
    assert_eq!(compute_misses(&dev), 1);
    assert_eq!(dev.state.compute_pso_registry.entry_count(), 0);

    // A valid shader translates at create, so its metadata exists before any bind.
    let ok = create_compute_pso_words(&dev, rs_ptr, 7);
    assert_eq!(compute_misses(&dev), 2);
    assert!(compute_template_of(ok).resolved_meta().is_some());
    release_com(ok);
    release_rs(rs_ptr);
}

#[test]
fn xbox_deferred_compute_budget_failure_surfaces_at_materialization_and_latches() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(PipelineRecordingHost::new(false));
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = device_with_origin(Arc::clone(&dyn_host), DeviceOrigin::Xbox);
    dev.state.set_prewarm_cold_compute(false);
    // Persisted identity ignores the session-configurable budget (below).
    assert!(dev.state.attach_usage_journal(Arc::new(
        crate::pipeline_usage::PipelineUsageJournal::from_file(
            crate::pipeline_usage::UsageFile {
                session: 1,
                entries: Vec::new(),
            },
            8,
        )
    )));
    let dvt = unsafe { &*dev.vtbl };
    let rs_ptr = create_empty_rs(dev.as_void_ptr(), dvt);
    let rs_obj = unsafe { &*(rs_ptr as *const ID3D12RootSignature) };
    let nyrs = NyrsRootSignature {
        parameters: Vec::new(),
        static_samplers: Vec::new(),
    };
    let bytes: Vec<u8> = [0x0723_0203u32, 0x0001_0500, 0, 1, 0, 0x0001_0000]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        root_signature: rs_ptr,
        cs: D3D12_SHADER_BYTECODE {
            shader_bytecode: bytes.as_ptr() as *const c_void,
            byte_length: bytes.len(),
        },
        node_mask: 0,
        cached_pso: std::ptr::null(),
        cached_pso_size: 0,
        flags: 0,
    };
    let create = |budget: usize| unsafe {
        create_compute_pipeline_state_object_with_budget(
            &dev,
            &desc,
            rs_obj.state.id,
            &nyrs,
            budget,
        )
        .expect("Xbox create succeeds; translation is deferred")
    };
    let over = create(2);
    let unlimited = create(0);
    assert_eq!(compute_misses(&dev), 0, "create translated nothing");
    // The budget is part of the in-session identity: a raised budget never reuses a template
    // that latched a budget failure.
    let (t_over, t_unlimited) = (
        compute_template_of_pso(&over),
        compute_template_of_pso(&unlimited),
    );
    assert!(!Arc::ptr_eq(&t_over, &t_unlimited));
    assert_eq!(dev.state.compute_pso_registry.entry_count(), 2);
    // ... while raising the budget leaves the persisted usage identity (and so journal
    // prewarm matching) untouched.
    assert_eq!(
        t_over.usage_tracker().expect("tracked").digest(),
        t_unlimited.usage_tracker().expect("tracked").digest()
    );

    for _ in 0..3 {
        let err = t_over
            .get_or_create_owned(&dev.state.host, &dev.state.deferred_host_handle_reaper)
            .err()
            .expect("budget exceeded");
        assert!(matches!(
            err,
            gantry_host_api::GpuError::Unsupported(COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR)
        ));
    }
    // Translated once (one miss); the two later attempts replay the latched failure.
    let stats = dev.state.shader_cache.stats();
    assert_eq!((stats.misses, stats.hits), (1, 0));
    assert!(host.compute_calls.lock().unwrap().is_empty());
    t_unlimited
        .get_or_create_owned(&dev.state.host, &dev.state.deferred_host_handle_reaper)
        .expect("unlimited budget materializes");
    assert_eq!(host.compute_calls.lock().unwrap().len(), 1);

    drop((t_over, t_unlimited, over, unlimited));
    release_rs(rs_ptr);
}

fn compute_template_of_pso(
    pso: &ComPtr<ID3D12PipelineState>,
) -> Arc<crate::pipeline::ComputePipelineTemplate> {
    let PipelineKind::Compute(tmpl) = &pso.state.kind else {
        panic!("expected compute pipeline");
    };
    Arc::clone(tmpl)
}

#[test]
fn usage_journal_prewarm_translates_and_materializes_a_deferred_compute_pso_before_bind() {
    use crate::pipeline_usage::{
        PipelineUsageJournal, PipelineUsageKey, UsageEntry, UsageFile, UsageStage,
    };
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let new_journal = |entries: Vec<UsageEntry>| {
        Arc::new(PipelineUsageJournal::from_file(
            UsageFile {
                session: 4,
                entries,
            },
            8,
        ))
    };

    // Session 1 learns the usage digest of the PSO (a different device: same raw shader and
    // root-signature layout must produce the same key).
    let host1 = Arc::new(PipelineRecordingHost::new(false));
    let dev1 = device_with_origin(Arc::clone(&host1) as Arc<dyn HostGpu>, DeviceOrigin::Xbox);
    dev1.state.set_prewarm_cold_compute(false);
    assert!(dev1.state.attach_usage_journal(new_journal(Vec::new())));
    let rs1 = create_empty_rs(dev1.as_void_ptr(), unsafe { &*dev1.vtbl });
    let pso1 = create_compute_pso_words(&dev1, rs1, 42);
    let digest = compute_template_of(pso1)
        .usage_tracker()
        .expect("tracked")
        .digest();
    assert_eq!(compute_misses(&dev1), 0, "keyed without translating");
    release_com(pso1);
    release_rs(rs1);

    // Session 2: the persisted entry matches at create, so a prewarm worker translates and
    // materializes the deferred PSO in the background, before anything binds it.
    let host2 = Arc::new(PipelineRecordingHost::new(false));
    let dev2 = device_with_origin(Arc::clone(&host2) as Arc<dyn HostGpu>, DeviceOrigin::Xbox);
    assert!(
        dev2.state
            .attach_usage_journal(new_journal(vec![UsageEntry {
                key: PipelineUsageKey { digest, variant: 0 },
                stage: UsageStage::Compute,
                min_first_bind_seq: 0,
                bind_count: 1,
                sessions_bound: 1,
                last_seen_session: 4,
            }]))
    );
    let rs2 = create_empty_rs(dev2.as_void_ptr(), unsafe { &*dev2.vtbl });
    let before = crate::trace::snapshot_gpu_execution_milestones();
    let pso2 = create_compute_pso_words(&dev2, rs2, 42);
    let template = compute_template_of(pso2);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !template.is_materialized() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(template.is_materialized(), "prewarm worker materialized it");
    assert_eq!(compute_misses(&dev2), 1, "translated by the prewarm job");
    assert_eq!(host2.compute_calls.lock().unwrap().len(), 1);
    assert!(template.resolved_meta().is_some());

    // The first demand bind is then a cache hit and attributes the prewarm.
    template
        .get_or_create_owned(&dev2.state.host, &dev2.state.deferred_host_handle_reaper)
        .expect("bind");
    assert_eq!(
        host2.compute_calls.lock().unwrap().len(),
        1,
        "no second compile"
    );
    let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.pso.usage_journal_prewarm_enqueued >= 1);
    assert!(delta.pso.usage_journal_prewarmed_before_bind >= 1);
    drop(template);
    release_com(pso2);
    release_rs(rs2);
}

// -----------------------------------------------------------------------------------------
// Deferred mesh SPIR-V translation (#783 Option A, stage 2)
// -----------------------------------------------------------------------------------------

fn mesh_dxbc(salt: u32) -> Vec<u8> {
    build_dxil_kind_dxbc_for_pso(13, true, salt)
}

/// Synthesized empty fragment SPIR-V made distinct per `marker` (the generator word).
fn ps_spirv_bytes(marker: u32) -> Vec<u8> {
    let rs_empty = NyrsRootSignature {
        parameters: Vec::new(),
        static_samplers: Vec::new(),
    };
    let mut words = synthesize_empty_fragment_spirv(&rs_empty, false);
    words[2] = marker;
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

/// Create a mesh PSO straight through the slot entry point with default fixed-function state.
/// `ps == None` creates a depth-only pipeline (synthesized fragment stage).
fn create_mesh_direct(
    dev: &ComPtr<ID3D12Device>,
    rs_ptr: *mut c_void,
    ms: &[u8],
    ps: Option<&[u8]>,
    rtvs: &[DXGI_FORMAT],
    budget: usize,
) -> Result<ComPtr<ID3D12PipelineState>, HRESULT> {
    let ms_bc = D3D12_SHADER_BYTECODE {
        shader_bytecode: ms.as_ptr().cast(),
        byte_length: ms.len(),
    };
    let ps_bc = ps.map_or(
        D3D12_SHADER_BYTECODE {
            shader_bytecode: std::ptr::null(),
            byte_length: 0,
        },
        |ps| D3D12_SHADER_BYTECODE {
            shader_bytecode: ps.as_ptr().cast(),
            byte_length: ps.len(),
        },
    );
    let mut rts = D3D12_RT_FORMAT_ARRAY::default();
    if ps.is_some() {
        rts.num_render_targets = rtvs.len() as u32;
        rts.rt_formats[..rtvs.len()].copy_from_slice(rtvs);
    }
    let dsv = if ps.is_some() {
        DXGI_FORMAT_UNKNOWN
    } else {
        crate::types::DXGI_FORMAT_D32_FLOAT
    };
    unsafe {
        create_mesh_pipeline_state_object_with_budget_slot(
            dev,
            rs_ptr,
            ms_bc,
            ps_bc,
            &D3D12_BLEND_DESC::default(),
            &D3D12_RASTERIZER_DESC::default(),
            &D3D12_DEPTH_STENCIL_DESC::default(),
            &rts,
            dsv,
            &DXGI_SAMPLE_DESC::default(),
            budget,
            47,
            false,
        )
    }
}

/// Stream-create a mesh PSO over salted bytecode, so global per-process shader-hash counters
/// asserted by other tests never see a default-fixture hash from these tests.
fn create_mesh_pso_salted(
    dev: &ComPtr<ID3D12Device>,
    rs_ptr: *mut c_void,
    salt: u32,
) -> *mut c_void {
    let (hr, out) = try_create_mesh_pso_stream_with(
        dev,
        rs_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        &mesh_dxbc(salt),
        &ps_spirv_bytes(salt),
    );
    assert_eq!(hr, S_OK);
    assert!(!out.is_null());
    out
}

fn mesh_template_of_pso(pso: &ComPtr<ID3D12PipelineState>) -> Arc<MeshPipelineTemplate> {
    let PipelineKind::Mesh(tmpl) = &pso.state.kind else {
        panic!("expected mesh pipeline");
    };
    Arc::clone(tmpl)
}

fn mesh_host_with_xbox_device() -> (
    Arc<PipelineRecordingHost>,
    Arc<dyn HostGpu>,
    ComPtr<ID3D12Device>,
) {
    let host = Arc::new(PipelineRecordingHost::with_mesh_features(true, true));
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = device_with_origin(Arc::clone(&dyn_host), DeviceOrigin::Xbox);
    (host, dyn_host, dev)
}

#[test]
fn xbox_many_create_few_bind_translates_only_the_bound_mesh_psos() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (host, _dyn_host, dev) = mesh_host_with_xbox_device();
    assert!(
        dev.state.defers_translation(),
        "deferred is the Xbox default"
    );
    let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });

    let before = crate::trace::snapshot_gpu_execution_milestones();
    let psos: Vec<*mut c_void> = (1..=15u32)
        .map(|n| {
            let (hr, out) = try_create_mesh_pso_stream_with(
                &dev,
                rs_ptr,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                &mesh_dxbc(n),
                &ps_spirv_bytes(n),
            );
            assert_eq!(hr, S_OK);
            out
        })
        .collect();
    let templates: Vec<_> = psos.iter().map(|p| mesh_template_of(*p)).collect();

    // Fresh cache, 15 distinct creates: nothing was translated or compiled.
    let stats = dev.state.shader_cache.stats();
    assert_eq!((stats.misses, stats.hits, stats.entries), (0, 0, 0));
    assert!(host.mesh_calls.lock().unwrap().is_empty());
    assert!(
        templates
            .iter()
            .all(|t| t.is_translation_pending() && !t.is_materialized())
    );
    assert_eq!(dev.state.mesh_pso_registry.entry_count(), 15);
    let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.successful_mesh_psos >= 15);
    assert!(delta.pso.created_total[1] >= 15);
    assert!(delta.pso.unique_canonical[1] >= 15);

    // A duplicate create is a canonical hit: same template, no translation, no new entry.
    let (hr, dup) = try_create_mesh_pso_stream_with(
        &dev,
        rs_ptr,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        &mesh_dxbc(4),
        &ps_spirv_bytes(4),
    );
    assert_eq!(hr, S_OK);
    assert_ne!(dup, psos[3]);
    assert!(Arc::ptr_eq(&mesh_template_of(dup), &templates[3]));
    assert_eq!(dev.state.mesh_pso_registry.entry_count(), 15);
    assert_eq!(dev.state.shader_cache.stats().misses, 0);
    release_com(dup);

    // Bind (materialize) only two of them: exactly those two MS+PS pairs translate.
    for idx in [3usize, 11] {
        templates[idx]
            .get_or_create_owned(&dev.state.host, &dev.state.deferred_host_handle_reaper)
            .expect("demand materialize");
    }
    let stats = dev.state.shader_cache.stats();
    assert_eq!(
        (stats.misses, stats.entries),
        (4, 4),
        "only the bound pairs translate"
    );
    assert_eq!(host.mesh_calls.lock().unwrap().len(), 2);
    assert_eq!(
        templates
            .iter()
            .filter(|t| t.is_translation_pending())
            .count(),
        13
    );
    assert!(templates[3].resolved_meta().is_some());
    let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.pso.demand_compile_count >= 2);
    assert!(delta.pso.materialized[1] >= 2);
    // The translate phase timer ran inside the leader, so the work is still accounted.
    assert!(delta.pso.shader_translate_us[1] > 0 || delta.pso.demand_compile_us_total > 0);

    drop(templates);
    for pso in psos {
        release_com(pso);
    }
    release_rs(rs_ptr);
}

#[test]
fn eager_translation_override_restores_create_time_mesh_translation_on_xbox() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (host, _dyn_host, dev) = mesh_host_with_xbox_device();
    let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });
    dev.state.set_eager_translation(true);
    assert!(dev.state.eager_translation() && !dev.state.defers_translation());

    let a = create_mesh_pso_salted(&dev, rs_ptr, 31);
    let b = create_mesh_pso_salted(&dev, rs_ptr, 31);
    // Translation ran inside Create* (MS + PS once for the canonical pair), the host
    // pipeline did not, and the resolved metadata is available before any bind.
    assert_eq!(dev.state.shader_cache.stats().misses, 2);
    let ta = mesh_template_of(a);
    assert!(!ta.is_translation_pending() && ta.resolved_meta().is_some());
    assert!(!ta.is_materialized());
    assert!(!ta.retains_raw_bytecode());
    assert!(host.mesh_calls.lock().unwrap().is_empty());
    assert!(Arc::ptr_eq(&ta, &mesh_template_of(b)));
    drop(ta);
    release_com(a);
    release_com(b);
    release_rs(rs_ptr);
}

#[test]
fn windows_origin_mesh_create_translates_eagerly_and_fails_closed() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(PipelineRecordingHost::with_mesh_features(true, true));
    let dyn_host: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let dev = device_with_origin(Arc::clone(&dyn_host), DeviceOrigin::Windows);
    assert!(!dev.state.defers_translation());
    let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });
    let ps = ps_spirv_bytes(1);
    let rtv = [DXGI_FORMAT_R8G8B8A8_UNORM];

    let malformed = b"this is not a shader blob".to_vec();
    let err = create_mesh_direct(&dev, rs_ptr, &malformed, Some(&ps), &rtv, 0)
        .err()
        .expect("malformed mesh shader fails at create");
    // Unchanged create-time failure mapping, and the translation really ran inside Create*.
    assert_eq!(err, E_FAIL);
    assert!(dev.state.shader_cache.stats().misses >= 1);
    assert_eq!(dev.state.mesh_pso_registry.entry_count(), 0);
    // A malformed paired pixel shader fails at create as well.
    let err = create_mesh_direct(&dev, rs_ptr, &mesh_dxbc(1), Some(&malformed), &rtv, 0)
        .err()
        .expect("malformed pixel shader fails at create");
    assert_eq!(err, E_FAIL);
    // Over the word budget fails at create too.
    let err = create_mesh_direct(&dev, rs_ptr, &mesh_dxbc(2), Some(&ps), &rtv, 2)
        .err()
        .expect("over-budget translation fails at create");
    assert_eq!(err, E_FAIL);
    assert_eq!(dev.state.mesh_pso_registry.entry_count(), 0);

    // A valid pair translates at create, so its metadata exists before any bind.
    let ok = create_mesh_direct(&dev, rs_ptr, &mesh_dxbc(3), Some(&ps), &rtv, 0)
        .expect("valid mesh PSO");
    let tmpl = mesh_template_of_pso(&ok);
    assert!(tmpl.resolved_meta().is_some() && !tmpl.is_materialized());
    assert!(dev.state.shader_cache.stats().entries >= 2);
    drop(tmpl);
    drop(ok);
    release_rs(rs_ptr);
}

#[test]
fn xbox_mesh_create_keeps_eager_descriptor_validation_without_translating() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (_host, _dyn_host, dev) = mesh_host_with_xbox_device();
    let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });
    let ms = mesh_dxbc(1);
    let ps = ps_spirv_bytes(1);

    // Unsupported render-target format: E_INVALIDARG at create, before any translation.
    let err = create_mesh_direct(&dev, rs_ptr, &ms, Some(&ps), &[0x7FFF], 0)
        .err()
        .expect("unsupported RTV format");
    assert_eq!(err, E_INVALIDARG);
    // A shader that cannot translate still creates on Xbox (the failure is deferred) ...
    let garbage = b"definitely not a shader".to_vec();
    let pso = create_mesh_direct(
        &dev,
        rs_ptr,
        &garbage,
        Some(&ps),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        0,
    )
    .expect("deferred: translation failure surfaces at first bind");
    // ... without translating anything.
    assert_eq!(dev.state.shader_cache.stats().misses, 0);
    assert!(mesh_template_of_pso(&pso).is_translation_pending());
    drop(pso);
    release_rs(rs_ptr);
}

#[test]
fn xbox_deferred_mesh_budget_failure_latches_and_budget_is_not_part_of_usage_identity() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let (host, _dyn_host, dev) = mesh_host_with_xbox_device();
    assert!(dev.state.attach_usage_journal(Arc::new(
        crate::pipeline_usage::PipelineUsageJournal::from_file(
            crate::pipeline_usage::UsageFile {
                session: 1,
                entries: Vec::new(),
            },
            8,
        )
    )));
    let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });
    let ms = mesh_dxbc(5);
    let ps = ps_spirv_bytes(5);
    let rtv = [DXGI_FORMAT_R8G8B8A8_UNORM];
    let over = create_mesh_direct(&dev, rs_ptr, &ms, Some(&ps), &rtv, 2)
        .expect("Xbox create succeeds; translation is deferred");
    let unlimited = create_mesh_direct(&dev, rs_ptr, &ms, Some(&ps), &rtv, 0)
        .expect("Xbox create succeeds; translation is deferred");
    assert_eq!(dev.state.shader_cache.stats().misses, 0);
    // The budget is part of the in-session identity: a raised budget never reuses a template
    // that latched a budget failure ...
    let (t_over, t_unlimited) = (
        mesh_template_of_pso(&over),
        mesh_template_of_pso(&unlimited),
    );
    assert!(!Arc::ptr_eq(&t_over, &t_unlimited));
    assert_eq!(dev.state.mesh_pso_registry.entry_count(), 2);
    // ... while raising the budget leaves the persisted usage identity untouched.
    assert_eq!(
        t_over.usage_tracker().expect("tracked").digest(),
        t_unlimited.usage_tracker().expect("tracked").digest()
    );

    for _ in 0..3 {
        let err = t_over
            .get_or_create_owned(&dev.state.host, &dev.state.deferred_host_handle_reaper)
            .err()
            .expect("budget exceeded");
        assert!(matches!(
            err,
            gantry_host_api::GpuError::Unsupported(COMPILED_SPIRV_EXCEEDS_BUDGET_ERROR)
        ));
    }
    // A latched deterministic failure is final and releases the raw guest bytecode.
    assert!(!t_over.is_translation_pending());
    assert!(!t_over.retains_raw_bytecode());
    assert!(t_over.resolved().is_none());
    // Translated once (the over-budget stage stops it); later attempts replay the latch.
    let after_latch = dev.state.shader_cache.stats();
    let _ = t_over.get_or_create_owned(&dev.state.host, &dev.state.deferred_host_handle_reaper);
    let again = dev.state.shader_cache.stats();
    assert_eq!(
        (again.hits, again.misses),
        (after_latch.hits, after_latch.misses)
    );
    assert!(host.mesh_calls.lock().unwrap().is_empty());
    t_unlimited
        .get_or_create_owned(&dev.state.host, &dev.state.deferred_host_handle_reaper)
        .expect("unlimited budget materializes");
    assert_eq!(host.mesh_calls.lock().unwrap().len(), 1);

    drop((t_over, t_unlimited, over, unlimited));
    release_rs(rs_ptr);
}

#[test]
fn usage_identity_distinguishes_absent_pixel_shader_and_is_origin_independent() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let digest_for = |origin: DeviceOrigin, ps: Option<&[u8]>| {
        let host = Arc::new(PipelineRecordingHost::with_mesh_features(true, true));
        let dev = device_with_origin(Arc::clone(&host) as Arc<dyn HostGpu>, origin);
        assert!(dev.state.attach_usage_journal(Arc::new(
            crate::pipeline_usage::PipelineUsageJournal::from_file(
                crate::pipeline_usage::UsageFile {
                    session: 1,
                    entries: Vec::new(),
                },
                8,
            )
        )));
        let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });
        let pso = create_mesh_direct(
            &dev,
            rs_ptr,
            &mesh_dxbc(8),
            ps,
            &[DXGI_FORMAT_R8G8B8A8_UNORM],
            0,
        )
        .expect("create");
        let digest = mesh_template_of_pso(&pso)
            .usage_tracker()
            .expect("tracked")
            .digest();
        drop(pso);
        release_rs(rs_ptr);
        digest
    };
    let ps = ps_spirv_bytes(8);
    let with_ps = digest_for(DeviceOrigin::Xbox, Some(&ps));
    // Raw-bytecode identity: eager (Windows) and deferred (Xbox) agree, and a different or
    // absent pixel shader is a different identity.
    assert_eq!(with_ps, digest_for(DeviceOrigin::Windows, Some(&ps)));
    assert_ne!(
        with_ps,
        digest_for(DeviceOrigin::Xbox, Some(&ps_spirv_bytes(9)))
    );
    assert_ne!(with_ps, digest_for(DeviceOrigin::Xbox, None));
}

#[test]
fn usage_journal_prewarm_translates_and_materializes_a_deferred_mesh_pso_before_bind() {
    use crate::pipeline_usage::{
        PipelineUsageJournal, PipelineUsageKey, UsageEntry, UsageFile, UsageStage,
    };
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let new_journal = |entries: Vec<UsageEntry>| {
        Arc::new(PipelineUsageJournal::from_file(
            UsageFile {
                session: 4,
                entries,
            },
            8,
        ))
    };

    // Session 1 learns the usage digest of the PSO (a different device: same raw shaders and
    // root-signature layout must produce the same key).
    let (_host1, _dyn1, dev1) = mesh_host_with_xbox_device();
    assert!(dev1.state.attach_usage_journal(new_journal(Vec::new())));
    let rs1 = create_empty_rs(dev1.as_void_ptr(), unsafe { &*dev1.vtbl });
    let pso1 = create_mesh_pso_salted(&dev1, rs1, 42);
    let digest = mesh_template_of(pso1)
        .usage_tracker()
        .expect("tracked")
        .digest();
    assert_eq!(
        dev1.state.shader_cache.stats().misses,
        0,
        "keyed without translating"
    );
    release_com(pso1);
    release_rs(rs1);

    // Session 2: the persisted entry matches at create, so a prewarm worker translates and
    // materializes the deferred PSO in the background, before anything binds it.
    let (host2, _dyn2, dev2) = mesh_host_with_xbox_device();
    assert!(
        dev2.state
            .attach_usage_journal(new_journal(vec![UsageEntry {
                key: PipelineUsageKey { digest, variant: 0 },
                stage: UsageStage::Mesh,
                min_first_bind_seq: 0,
                bind_count: 1,
                sessions_bound: 1,
                last_seen_session: 4,
            }]))
    );
    let rs2 = create_empty_rs(dev2.as_void_ptr(), unsafe { &*dev2.vtbl });
    let before = crate::trace::snapshot_gpu_execution_milestones();
    let pso2 = create_mesh_pso_salted(&dev2, rs2, 42);
    let template = mesh_template_of(pso2);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !template.is_materialized() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(template.is_materialized(), "prewarm worker materialized it");
    assert_eq!(
        dev2.state.shader_cache.stats().misses,
        2,
        "MS and PS translated by the prewarm job"
    );
    assert_eq!(host2.mesh_calls.lock().unwrap().len(), 1);
    assert!(template.resolved_meta().is_some());

    // The first demand bind is then a cache hit and attributes the prewarm.
    template
        .get_or_create_owned(&dev2.state.host, &dev2.state.deferred_host_handle_reaper)
        .expect("bind");
    assert_eq!(
        host2.mesh_calls.lock().unwrap().len(),
        1,
        "no second compile"
    );
    let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.pso.usage_journal_prewarm_enqueued >= 1);
    assert!(delta.pso.usage_journal_prewarmed_before_bind >= 1);
    drop(template);
    release_com(pso2);
    release_rs(rs2);
}

/// Wave64 pixel shader exporting a float `RT0` and an unsigned-integer `RT1`.
fn int_rt_ps_nyxs() -> Vec<u8> {
    let words: [u32; 12] = [
        0x7D88_0084, // v_cmp_gt_u32 vcc, 4, v0
        0xBE80_246A, // s_and_saveexec_b64 s[0:1], vcc
        0x8A82_6A00, // s_andn2_b64 s[2:3], s[0:1], vcc
        0xBF85_0001, // s_cbranch_scc1 +1
        0x7E04_0281, // v_mov_b32 v2, 1
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        0x7E00_02F2, // v_mov_b32 v0, 1.0
        0xF800_000F, // exp mrt0 v0, v0, v0, v0
        0x0000_0000,
        0xF800_081F, // exp mrt1 v2, v0, v0, v0 done
        0x0000_0002,
        0xBF81_0000, // s_endpgm
    ];
    NyxsShaderPackage {
        stage: ShaderStage::Fragment,
        workgroup: [1, 1, 1],
        code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
        inputs: Vec::new(),
        exports: vec![
            NyxsExport {
                block: 0,
                inst: 0,
                target: NyxsExportTarget::Color(0),
                vgprs: [0, 0, 0, 0],
                done: false,
                compressed: false,
            },
            NyxsExport {
                block: 0,
                inst: 0,
                target: NyxsExportTarget::Color(1),
                vgprs: [2, 0, 0, 0],
                done: true,
                compressed: false,
            },
        ],
        root_shapes: Vec::new(),
        sgpr_bindings: Vec::new(),
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: true,
        has_static_samplers: false,
    }
    .encode()
}

#[test]
fn deferred_mesh_translation_matches_eager_for_paired_ps_rt_adaptation_and_depth_only() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let ms = mesh_dxbc(21);
    let ps = int_rt_ps_nyxs();
    let rtvs = [
        DXGI_FORMAT_R8G8B8A8_UNORM,
        crate::types::DXGI_FORMAT_R32_UINT,
    ];
    let mut resolved_by_mode = Vec::new();
    for (origin, eager) in [
        (DeviceOrigin::Windows, false),
        (DeviceOrigin::Xbox, true),
        (DeviceOrigin::Xbox, false),
    ] {
        let host = Arc::new(PipelineRecordingHost::with_mesh_features(true, true));
        let dev = device_with_origin(Arc::clone(&host) as Arc<dyn HostGpu>, origin);
        dev.state.set_eager_translation(eager);
        let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });
        let paired =
            create_mesh_direct(&dev, rs_ptr, &ms, Some(&ps), &rtvs, 0).expect("paired mesh PSO");
        let depth_only = create_mesh_direct(&dev, rs_ptr, &ms, None, &[], 0)
            .expect("depth-only mesh PSO (synthesized fragment stage)");
        let mut words = Vec::new();
        for pso in [&paired, &depth_only] {
            let tmpl = mesh_template_of_pso(pso);
            // Materializing resolves the deferred translation first; eager devices already
            // resolved at create.
            tmpl.get_or_create_owned(&dev.state.host, &dev.state.deferred_host_handle_reaper)
                .expect("materialize");
            let r = tmpl.resolved().expect("resolved");
            words.push((
                r.ms_words.words().expect("ms words").to_vec(),
                r.ps_words.words().expect("ps words").to_vec(),
                r.ms_subgroup_size,
                r.ps_subgroup_size,
                r.meta,
            ));
        }
        resolved_by_mode.push(words);
        drop((paired, depth_only));
        release_rs(rs_ptr);
    }
    // Eager Windows, eager Xbox and deferred Xbox all produce identical translated state.
    assert_eq!(resolved_by_mode[0], resolved_by_mode[1]);
    assert_eq!(resolved_by_mode[0], resolved_by_mode[2]);
    // The integer RT1 output was adapted (`OpBitcast`) in the paired pixel shader only, and
    // the depth-only fragment stage was synthesized.
    let has_op_bitcast = |words: &[u32]| {
        let mut at = 5usize;
        while at < words.len() {
            let wc = (words[at] >> 16) as usize;
            if words[at] & 0xFFFF == 124 {
                return true;
            }
            at += wc.max(1);
        }
        false
    };
    assert!(has_op_bitcast(&resolved_by_mode[2][0].1));
    let depth_only_ps = &resolved_by_mode[2][1].1;
    assert!(!has_op_bitcast(depth_only_ps) && !depth_only_ps.is_empty());
}

// -----------------------------------------------------------------------------------------
// Deferred graphics SPIR-V translation (#783 Option A, stage 3)
// -----------------------------------------------------------------------------------------

fn try_create_gfx_pso_with_bytes(
    dev: &ComPtr<ID3D12Device>,
    rs_ptr: *mut c_void,
    vs_bytes: &[u8],
    ps_bytes: Option<&[u8]>,
    rtv_formats: &[DXGI_FORMAT],
    dsv_format: DXGI_FORMAT,
    max_spirv_words: usize,
) -> Result<ComPtr<ID3D12PipelineState>, HRESULT> {
    let mut desc: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
    desc.root_signature = rs_ptr;
    desc.vs = D3D12_SHADER_BYTECODE {
        shader_bytecode: vs_bytes.as_ptr() as *const c_void,
        byte_length: vs_bytes.len(),
    };
    if let Some(ps) = ps_bytes {
        desc.ps = D3D12_SHADER_BYTECODE {
            shader_bytecode: ps.as_ptr() as *const c_void,
            byte_length: ps.len(),
        };
    }
    desc.blend_state = D3D12_BLEND_DESC::default();
    desc.sample_mask = u32::MAX;
    desc.rasterizer_state = D3D12_RASTERIZER_DESC::default();
    desc.depth_stencil_state = D3D12_DEPTH_STENCIL_DESC::default();
    desc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    desc.num_render_targets = rtv_formats.len() as u32;
    for (i, &fmt) in rtv_formats.iter().enumerate() {
        desc.rtv_formats[i] = fmt;
    }
    desc.dsv_format = dsv_format;
    desc.sample_desc = DXGI_SAMPLE_DESC {
        count: 1,
        quality: 0,
    };
    unsafe { create_graphics_pipeline_state_object_with_budget(dev, &desc, max_spirv_words) }
}

fn gfx_template_of_pso(pso: &ComPtr<ID3D12PipelineState>) -> Arc<GraphicsPipelineTemplate> {
    match &pso.state.kind {
        PipelineKind::Graphics(t) => Arc::clone(t),
        _ => panic!("expected graphics pipeline"),
    }
}

fn vs_spirv_bytes(marker: u32) -> Vec<u8> {
    [0x0723_0203u32, 0x0001_0600, marker, 1, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
}

#[test]
fn xbox_many_create_few_bind_translates_only_the_bound_graphics_psos() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(PipelineRecordingHost::new(false));
    let dev = device_with_origin(Arc::clone(&host) as Arc<dyn HostGpu>, DeviceOrigin::Xbox);
    assert!(dev.state.defers_translation());
    let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });

    let before = snapshot_gpu_execution_milestones();
    let psos: Vec<ComPtr<ID3D12PipelineState>> = (1..=20)
        .map(|marker| {
            let vs = vs_spirv_bytes(marker);
            let ps = ps_spirv_bytes(marker + 100);
            try_create_gfx_pso_with_bytes(
                &dev,
                rs_ptr,
                &vs,
                Some(&ps),
                &[DXGI_FORMAT_R8G8B8A8_UNORM],
                DXGI_FORMAT_UNKNOWN,
                0,
            )
            .expect("deferred create")
        })
        .collect();
    let templates: Vec<_> = psos.iter().map(gfx_template_of_pso).collect();

    // Fresh cache, 20 distinct creates: nothing translated, nothing materialized.
    let stats = dev.state.shader_cache.stats();
    assert_eq!((stats.misses, stats.hits, stats.entries), (0, 0, 0));
    assert!(host.take_calls().is_empty());
    assert!(templates.iter().all(|t| {
        t.is_translation_pending()
            && !t.is_variant_materialized(PrimitiveTopology::TriangleList)
            && t.retains_raw_bytecode()
    }));

    // Duplicate create hits graphics_pso_registry copy-free without translating.
    let dup_vs = vs_spirv_bytes(3);
    let dup_ps = ps_spirv_bytes(103);
    let dup = try_create_gfx_pso_with_bytes(
        &dev,
        rs_ptr,
        &dup_vs,
        Some(&dup_ps),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_UNKNOWN,
        0,
    )
    .expect("dup create");
    assert!(Arc::ptr_eq(&gfx_template_of_pso(&dup), &templates[2]));
    assert_eq!(dev.state.shader_cache.stats().misses, 0);

    // Bind/materialize only 2 of the 20 PSOs.
    for &idx in &[2usize, 14] {
        templates[idx]
            .get_or_create_owned(
                &dev.state.host,
                &dev.state.deferred_host_handle_reaper,
                PrimitiveTopology::TriangleList,
            )
            .expect("materialize");
        templates[idx].note_bound();
        assert!(!templates[idx].is_translation_pending());
        assert!(!templates[idx].retains_raw_bytecode());
        assert!(templates[idx].resolved_meta().is_some());
    }
    // Topology variant on an already-resolved template reuses translation (zero new misses).
    templates[2]
        .get_or_create_owned(
            &dev.state.host,
            &dev.state.deferred_host_handle_reaper,
            PrimitiveTopology::TriangleStrip,
        )
        .expect("strip variant");

    let stats_after = dev.state.shader_cache.stats();
    assert_eq!(
        stats_after.misses, 4,
        "only the 2 bound VS+PS pairs were translated"
    );
    assert_eq!(host.take_calls().len(), 3, "2 base + 1 strip variant");
    assert_eq!(
        templates
            .iter()
            .filter(|t| t.is_translation_pending())
            .count(),
        18
    );

    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.pso.created_total[0] >= 21);
    assert!(delta.pso.unique_canonical[0] >= 20);
    assert!(delta.pso.materialized[0] >= 3);
    assert!(delta.pso.bound_unique[0] >= 2);
    assert!(delta.pso.demand_compile_count >= 3);
    assert!(delta.pso.shader_translate_us[0] > 0 || delta.pso.demand_compile_us_total > 0);
    drop((dup, templates, psos));
    release_rs(rs_ptr);
}

#[test]
fn xbox_graphics_eager_override_windows_origin_and_eager_validation() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let bad = b"not a shader blob";
    let good_vs = vs_spirv_bytes(77);
    let good_ps = ps_spirv_bytes(78);

    // Windows-origin translates eagerly and rejects malformed VS/PS at create.
    let win_host = Arc::new(PipelineRecordingHost::new(false));
    let win = device_with_origin(win_host as Arc<dyn HostGpu>, DeviceOrigin::Windows);
    let win_rs = create_empty_rs(win.as_void_ptr(), unsafe { &*win.vtbl });
    assert_eq!(
        try_create_gfx_pso_with_bytes(
            &win,
            win_rs,
            bad,
            Some(&good_ps),
            &[DXGI_FORMAT_R8G8B8A8_UNORM],
            DXGI_FORMAT_UNKNOWN,
            0,
        )
        .err(),
        Some(E_FAIL)
    );
    assert_eq!(
        try_create_gfx_pso_with_bytes(
            &win,
            win_rs,
            &good_vs,
            Some(bad),
            &[DXGI_FORMAT_R8G8B8A8_UNORM],
            DXGI_FORMAT_UNKNOWN,
            0,
        )
        .err(),
        Some(E_FAIL)
    );
    release_rs(win_rs);

    // Xbox-origin eager translation override restores create-time translation.
    let xb_host = Arc::new(PipelineRecordingHost::new(false));
    let xb = device_with_origin(xb_host as Arc<dyn HostGpu>, DeviceOrigin::Xbox);
    xb.state.set_eager_translation(true);
    let xb_rs = create_empty_rs(xb.as_void_ptr(), unsafe { &*xb.vtbl });
    let eager_pso = try_create_gfx_pso_with_bytes(
        &xb,
        xb_rs,
        &good_vs,
        Some(&good_ps),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_UNKNOWN,
        0,
    )
    .expect("eager xbox create");
    assert!(!gfx_template_of_pso(&eager_pso).is_translation_pending());
    assert_eq!(xb.state.shader_cache.stats().misses, 2);

    // Eager non-shader validation on Xbox deferred create returns E_INVALIDARG with 0 misses.
    xb.state.set_eager_translation(false);
    let def_vs = vs_spirv_bytes(88);
    let def_ps = ps_spirv_bytes(89);
    assert_eq!(
        try_create_gfx_pso_with_bytes(
            &xb,
            xb_rs,
            &def_vs,
            Some(&def_ps),
            &[0xFFFF_FFFF],
            DXGI_FORMAT_UNKNOWN,
            0,
        )
        .err(),
        Some(E_INVALIDARG)
    );
    assert_eq!(
        try_create_gfx_pso_with_bytes(
            &xb,
            xb_rs,
            &def_vs,
            Some(&def_ps),
            &[DXGI_FORMAT_R8G8B8A8_UNORM],
            0xFFFF_FFFF,
            0,
        )
        .err(),
        Some(E_INVALIDARG)
    );
    let bad_layout = [D3D12_INPUT_ELEMENT_DESC {
        semantic_name: c"POSITION".as_ptr().cast(),
        semantic_index: 0,
        format: 0xFFFF_FFFF,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    }];
    let mut bad_desc: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
    bad_desc.root_signature = xb_rs;
    bad_desc.vs = D3D12_SHADER_BYTECODE {
        shader_bytecode: def_vs.as_ptr() as *const c_void,
        byte_length: def_vs.len(),
    };
    bad_desc.ps = D3D12_SHADER_BYTECODE {
        shader_bytecode: def_ps.as_ptr() as *const c_void,
        byte_length: def_ps.len(),
    };
    bad_desc.input_layout = D3D12_INPUT_LAYOUT_DESC {
        input_element_descs: bad_layout.as_ptr(),
        num_elements: 1,
    };
    bad_desc.num_render_targets = 1;
    bad_desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    bad_desc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    bad_desc.sample_desc = DXGI_SAMPLE_DESC {
        count: 1,
        quality: 0,
    };
    assert_eq!(
        unsafe { create_graphics_pipeline_state_object_with_budget(&xb, &bad_desc, 0) }.err(),
        Some(E_INVALIDARG)
    );
    assert_eq!(
        xb.state.shader_cache.stats().misses,
        2,
        "invalid descriptors must fail before translating"
    );
    drop(eager_pso);
    release_rs(xb_rs);
}

#[test]
fn xbox_deferred_graphics_stream_create_shares_canonical_key_with_slot10() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(PipelineRecordingHost::new(false));
    let dev = device_with_origin(host as Arc<dyn HostGpu>, DeviceOrigin::Xbox);
    let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });
    let vs = vs_spirv_bytes(301);
    let ps = ps_spirv_bytes(302);
    let rt_formats = D3D12_RT_FORMAT_ARRAY {
        rt_formats: [DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0, 0, 0, 0, 0],
        num_render_targets: 1,
    };
    let mut stream = Vec::<u8>::new();
    push_stream_subobj(
        &mut stream,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
        rs_ptr,
    );
    push_stream_subobj(
        &mut stream,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS,
        D3D12_SHADER_BYTECODE {
            shader_bytecode: vs.as_ptr() as *const c_void,
            byte_length: vs.len(),
        },
    );
    push_stream_subobj(
        &mut stream,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
        D3D12_SHADER_BYTECODE {
            shader_bytecode: ps.as_ptr() as *const c_void,
            byte_length: ps.len(),
        },
    );
    push_stream_subobj(
        &mut stream,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
        rt_formats,
    );
    push_stream_subobj(
        &mut stream,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
    );
    push_stream_subobj(
        &mut stream,
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC,
        DXGI_SAMPLE_DESC {
            count: 1,
            quality: 0,
        },
    );
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        size_in_bytes: stream.len(),
        p_pipeline_state_subobject_stream: stream.as_mut_ptr().cast(),
    };
    let mut trace = CreatePipelineStateTrace::default();
    let mut stream_pso_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        create_pipeline_state_inner(
            dev.as_void_ptr(),
            &desc,
            &IID_ID3D12PIPELINE_STATE,
            &mut stream_pso_ptr,
            &mut trace,
            47,
        )
    };
    assert_eq!(hr, S_OK);
    let stream_tmpl = graphics_template_of(stream_pso_ptr);
    assert!(stream_tmpl.is_translation_pending());
    assert_eq!(dev.state.shader_cache.stats().misses, 0);

    let slot10 = try_create_gfx_pso_with_bytes(
        &dev,
        rs_ptr,
        &vs,
        Some(&ps),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_UNKNOWN,
        max_host_spirv_words(),
    )
    .expect("slot10 create");
    assert!(Arc::ptr_eq(&stream_tmpl, &gfx_template_of_pso(&slot10)));
    assert_eq!(dev.state.shader_cache.stats().misses, 0);
    drop((slot10, stream_tmpl));
    release_com(stream_pso_ptr);
    release_rs(rs_ptr);
}

#[test]
fn deferred_graphics_matches_eager_for_rt_adapt_and_depth_only() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let vs = vs_spirv_bytes(401);
    let ps = int_rt_ps_nyxs();
    let rtvs = [
        DXGI_FORMAT_R8G8B8A8_UNORM,
        crate::types::DXGI_FORMAT_R32_UINT,
    ];
    let mut resolved_by_mode = Vec::new();
    for (origin, eager) in [
        (DeviceOrigin::Windows, false),
        (DeviceOrigin::Xbox, true),
        (DeviceOrigin::Xbox, false),
    ] {
        let host = Arc::new(PipelineRecordingHost::new(false));
        let dev = device_with_origin(host as Arc<dyn HostGpu>, origin);
        dev.state.set_eager_translation(eager);
        let rs_ptr = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });
        let paired = try_create_gfx_pso_with_bytes(&dev, rs_ptr, &vs, Some(&ps), &rtvs, 0, 0)
            .expect("paired graphics PSO");
        let depth_only = try_create_gfx_pso_with_bytes(
            &dev,
            rs_ptr,
            &vs,
            None,
            &[],
            crate::types::DXGI_FORMAT_D32_FLOAT,
            0,
        )
        .expect("depth-only graphics PSO");
        let mut words = Vec::new();
        for pso in [&paired, &depth_only] {
            let tmpl = gfx_template_of_pso(pso);
            tmpl.get_or_create_owned(
                &dev.state.host,
                &dev.state.deferred_host_handle_reaper,
                PrimitiveTopology::TriangleList,
            )
            .expect("materialize");
            let r = tmpl.resolved().expect("resolved");
            words.push((
                r.vs_words.words().expect("vs words").to_vec(),
                r.ps_words.words().expect("ps words").to_vec(),
                r.vs_subgroup_size,
                r.ps_subgroup_size,
                r.meta,
            ));
        }
        resolved_by_mode.push(words);
        drop((paired, depth_only));
        release_rs(rs_ptr);
    }
    assert_eq!(resolved_by_mode[0], resolved_by_mode[1]);
    assert_eq!(resolved_by_mode[0], resolved_by_mode[2]);
    let has_op_bitcast = |words: &[u32]| {
        let mut at = 5usize;
        while at < words.len() {
            let wc = (words[at] >> 16) as usize;
            if words[at] & 0xFFFF == 124 {
                return true;
            }
            at += wc.max(1);
        }
        false
    };
    assert!(has_op_bitcast(&resolved_by_mode[2][0].1));
    let depth_only_ps = &resolved_by_mode[2][1].1;
    assert!(!has_op_bitcast(depth_only_ps) && !depth_only_ps.is_empty());
}

#[test]
fn usage_journal_prewarm_translates_and_materializes_deferred_graphics_variant() {
    use crate::pipeline_usage::{PipelineUsageJournal, PipelineUsageKey, UsageEntry, UsageFile};
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let new_journal = |entries: Vec<UsageEntry>| {
        Arc::new(PipelineUsageJournal::from_file(
            UsageFile {
                session: 4,
                entries,
            },
            8,
        ))
    };
    let vs = vs_spirv_bytes(501);
    let ps = ps_spirv_bytes(502);

    // Session 1 learns the usage digest without translating anything.
    let host1 = Arc::new(PipelineRecordingHost::new(false));
    let dev1 = device_with_origin(host1 as Arc<dyn HostGpu>, DeviceOrigin::Xbox);
    assert!(dev1.state.attach_usage_journal(new_journal(Vec::new())));
    let rs1 = create_empty_rs(dev1.as_void_ptr(), unsafe { &*dev1.vtbl });
    let pso1 = try_create_gfx_pso_with_bytes(
        &dev1,
        rs1,
        &vs,
        Some(&ps),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_UNKNOWN,
        0,
    )
    .expect("create1");
    let digest = gfx_template_of_pso(&pso1)
        .variants
        .usage_tracker()
        .expect("tracked")
        .digest();
    assert_eq!(dev1.state.shader_cache.stats().misses, 0);
    drop(pso1);
    release_rs(rs1);

    // Session 2 matches the recorded TriangleStrip variant and prewarms in background.
    let host2 = Arc::new(PipelineRecordingHost::new(false));
    let dev2 = device_with_origin(Arc::clone(&host2) as Arc<dyn HostGpu>, DeviceOrigin::Xbox);
    assert!(
        dev2.state
            .attach_usage_journal(new_journal(vec![UsageEntry {
                key: PipelineUsageKey::graphics(digest, PrimitiveTopology::TriangleStrip),
                stage: crate::pipeline_usage::UsageStage::Graphics,
                min_first_bind_seq: 0,
                bind_count: 1,
                sessions_bound: 1,
                last_seen_session: 4,
            }]))
    );
    let rs2 = create_empty_rs(dev2.as_void_ptr(), unsafe { &*dev2.vtbl });
    let before = snapshot_gpu_execution_milestones();
    let pso2 = try_create_gfx_pso_with_bytes(
        &dev2,
        rs2,
        &vs,
        Some(&ps),
        &[DXGI_FORMAT_R8G8B8A8_UNORM],
        DXGI_FORMAT_UNKNOWN,
        0,
    )
    .expect("create2");
    let tmpl = gfx_template_of_pso(&pso2);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !tmpl.is_variant_materialized(PrimitiveTopology::TriangleStrip)
        && std::time::Instant::now() < deadline
    {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(tmpl.is_variant_materialized(PrimitiveTopology::TriangleStrip));
    assert_eq!(dev2.state.shader_cache.stats().misses, 2);
    assert_eq!(host2.take_calls().len(), 1);
    assert!(tmpl.resolved_meta().is_some());

    tmpl.get_or_create_owned(
        &dev2.state.host,
        &dev2.state.deferred_host_handle_reaper,
        PrimitiveTopology::TriangleStrip,
    )
    .expect("hit");
    assert!(host2.take_calls().is_empty(), "no second compile");
    let delta = snapshot_gpu_execution_milestones().saturating_sub(before);
    assert!(delta.pso.usage_journal_prewarm_enqueued >= 1);
    assert!(delta.pso.usage_journal_prewarmed_before_bind >= 1);
    drop((tmpl, pso2));
    release_rs(rs2);
}

#[test]
fn attachmentless_graphics_and_mesh_pso_creation_with_ps_present_and_ps_absent_guard() {
    let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host = Arc::new(PipelineRecordingHost::with_mesh_features(true, false));
    let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
    dev.state.set_eager_pipelines(true);
    let rs = create_empty_rs(dev.as_void_ptr(), unsafe { &*dev.vtbl });
    let vs = vs_spirv_bytes(9291);
    let ps = ps_spirv_bytes(9292);

    // 1. Graphics PSO: 0 RTs + DXGI_FORMAT_UNKNOWN DSV + PS present -> creates & materializes cleanly.
    let gfx_ok =
        try_create_gfx_pso_with_bytes(&dev, rs, &vs, Some(&ps), &[], DXGI_FORMAT_UNKNOWN, 0)
            .expect("attachment-less graphics PSO with PS present must succeed");
    assert_eq!(host.take_calls().len(), 1);
    drop(gfx_ok);

    // 2. Graphics PSO: 0 RTs + DXGI_FORMAT_UNKNOWN DSV + PS absent -> still fails closed (E_INVALIDARG).
    let gfx_err =
        match try_create_gfx_pso_with_bytes(&dev, rs, &vs, None, &[], DXGI_FORMAT_UNKNOWN, 0) {
            Ok(_) => panic!("attachment-less graphics PSO with PS absent must remain rejected"),
            Err(hr) => hr,
        };
    assert_eq!(gfx_err, E_INVALIDARG);
    assert!(host.take_calls().is_empty());

    // 3. Mesh PSO: 0 RTs + DXGI_FORMAT_UNKNOWN DSV + PS present -> creates & materializes cleanly.
    let ms = mesh_dxbc(9293);
    let ps_mesh = ps_spirv_bytes(9294);
    let mesh_ok = create_mesh_direct(&dev, rs, &ms, Some(&ps_mesh), &[], 0)
        .ok()
        .expect("attachment-less mesh PSO with PS present must succeed");
    assert_eq!(host.mesh_calls.lock().unwrap().len(), 1);
    drop(mesh_ok);

    // 4. Mesh PSO: 0 RTs + DXGI_FORMAT_UNKNOWN DSV + PS absent -> still fails closed (E_INVALIDARG).
    let ms_no_ps = mesh_dxbc(9295);
    let ms_bc = D3D12_SHADER_BYTECODE {
        shader_bytecode: ms_no_ps.as_ptr().cast(),
        byte_length: ms_no_ps.len(),
    };
    let empty_ps = D3D12_SHADER_BYTECODE {
        shader_bytecode: std::ptr::null(),
        byte_length: 0,
    };
    let mesh_err = match unsafe {
        create_mesh_pipeline_state_object_with_budget_slot(
            &dev,
            rs,
            ms_bc,
            empty_ps,
            &D3D12_BLEND_DESC::default(),
            &D3D12_RASTERIZER_DESC::default(),
            &D3D12_DEPTH_STENCIL_DESC::default(),
            &D3D12_RT_FORMAT_ARRAY {
                rt_formats: [DXGI_FORMAT_UNKNOWN; 8],
                num_render_targets: 0,
            },
            DXGI_FORMAT_UNKNOWN,
            &DXGI_SAMPLE_DESC::default(),
            0,
            47,
            false,
        )
    } {
        Ok(_) => panic!("attachment-less mesh PSO with PS absent must remain rejected"),
        Err(hr) => hr,
    };
    assert_eq!(mesh_err, E_INVALIDARG);
    assert_eq!(host.mesh_calls.lock().unwrap().len(), 1);

    release_rs(rs);
}
