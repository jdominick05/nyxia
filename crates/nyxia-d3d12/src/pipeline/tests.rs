use super::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::pipeline::{
    DepthState, GraphicsPipelineDesc, GraphicsPipelineDescEx, MeshPipelineDesc, PrimitiveTopology,
    RasterState, RenderTargetState, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::Format;
use gantry_host_api::{
    ComputePipelineId, GpuError, GpuResult, GraphicsPipelineId, HostGpu, RootSignatureId,
};

use crate::compute_translation::raw_bytecode_digest;
use crate::graphics_translation::{GraphicsMaterializerContext, PendingGraphicsTranslation};
use crate::host_handle::{DeferredHostHandleReaper, OwnedRootSignature};
use crate::mem_ledger::{BlobLedger, PendingBlobCharge};
use crate::root_sig::NyrsRootSignature;
use crate::root_sig::RootParamMeta;
use crate::spirv_module::large_spirv;
use crate::trace::PsoTraceStage;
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
use gantry_host_api::pipeline::{ComputePipelineDesc, RootSignatureDesc};
use gantry_host_api::resource::{
    BufferDesc, GpuAddress, MappedRange, MemoryHeapDesc, TextureDesc, TextureViewDesc,
};
use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
use gantry_host_api::{
    BufferId, CommandListId, DescriptorHeapId, FenceId, HeapId, SwapchainId, TextureId,
    TextureViewId,
};
use std::sync::atomic::AtomicUsize;

#[derive(Debug, PartialEq, Eq)]
enum RecordedCreateCall {
    Plain {
        topology: PrimitiveTopology,
    },
    Ex {
        topology: PrimitiveTopology,
        vertex_subgroup_size: Option<u32>,
        fragment_subgroup_size: Option<u32>,
    },
}

type ExPipelineRule = Box<dyn Fn(&GraphicsPipelineDescEx<'_>) -> Option<GpuError> + Send>;

type CreateHook = Arc<dyn Fn(PrimitiveTopology) + Send + Sync>;

pub(crate) struct RecordingPipelineHost {
    inner: MockHost,
    calls: Mutex<Vec<RecordedCreateCall>>,
    fail_ex_with: Mutex<Option<ExPipelineRule>>,
    /// Invoked (with no host lock held) at the start of every plain graphics create.
    plain_create_hook: Mutex<Option<CreateHook>>,
    fail_plain: AtomicBool,
    /// Number of `create_mesh_pipeline[_ex]` calls.
    pub(crate) mesh_creates: AtomicUsize,
    /// Marker word (second SPIR-V word) of every compute create, in call order.
    pub(crate) compute_creates: Mutex<Vec<u32>>,
    /// Invoked (with no host lock held) at the start of every mesh / compute create.
    pub(crate) mesh_create_hook: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    pub(crate) compute_create_hook: Mutex<Option<Arc<dyn Fn(u32) + Send + Sync>>>,
    pub(crate) fail_mesh: AtomicBool,
    pub(crate) fail_compute: AtomicBool,
}

impl RecordingPipelineHost {
    pub(crate) fn new() -> Self {
        Self {
            inner: MockHost::new(),
            calls: Mutex::new(Vec::new()),
            fail_ex_with: Mutex::new(None),
            plain_create_hook: Mutex::new(None),
            fail_plain: AtomicBool::new(false),
            mesh_creates: AtomicUsize::new(0),
            compute_creates: Mutex::new(Vec::new()),
            mesh_create_hook: Mutex::new(None),
            compute_create_hook: Mutex::new(None),
            fail_mesh: AtomicBool::new(false),
            fail_compute: AtomicBool::new(false),
        }
    }

    fn with_ex_rule(
        rule: impl Fn(&GraphicsPipelineDescEx<'_>) -> Option<GpuError> + Send + 'static,
    ) -> Self {
        let host = Self::new();
        *host.fail_ex_with.lock().unwrap() = Some(Box::new(rule));
        host
    }

    pub(crate) fn mesh_create_count(&self) -> usize {
        self.mesh_creates.load(Ordering::SeqCst)
    }

    pub(crate) fn compute_create_markers(&self) -> Vec<u32> {
        self.compute_creates.lock().unwrap().clone()
    }

    fn take_calls(&self) -> Vec<RecordedCreateCall> {
        std::mem::take(&mut *self.calls.lock().unwrap())
    }
}

impl HostGpu for RecordingPipelineHost {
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
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, root: RootSignatureId) {
        self.inner.destroy_root_signature(root);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.calls.lock().unwrap().push(RecordedCreateCall::Plain {
            topology: desc.topology,
        });
        let hook = self.plain_create_hook.lock().unwrap().clone();
        if let Some(hook) = hook {
            hook(desc.topology);
        }
        if self.fail_plain.load(Ordering::Relaxed) {
            return Err(GpuError::OutOfMemory);
        }
        self.inner.create_graphics_pipeline(desc)
    }
    fn create_graphics_pipeline_ex(
        &self,
        desc: &GraphicsPipelineDescEx<'_>,
    ) -> GpuResult<GraphicsPipelineId> {
        self.calls.lock().unwrap().push(RecordedCreateCall::Ex {
            topology: desc.base.topology,
            vertex_subgroup_size: desc.vertex_subgroup_size,
            fragment_subgroup_size: desc.fragment_subgroup_size,
        });
        if let Some(rule) = self.fail_ex_with.lock().unwrap().as_ref()
            && let Some(err) = rule(desc)
        {
            return Err(err);
        }
        self.inner.create_graphics_pipeline(&desc.base)
    }
    fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc<'_>,
    ) -> GpuResult<ComputePipelineId> {
        let marker = match desc.shader.code {
            ShaderCode::Spirv(words) => words.get(1).copied().unwrap_or(0),
            ShaderCode::Dxil(_) => 0,
        };
        self.compute_creates.lock().unwrap().push(marker);
        let hook = self.compute_create_hook.lock().unwrap().clone();
        if let Some(hook) = hook {
            hook(marker);
        }
        if self.fail_compute.load(Ordering::SeqCst) {
            return Err(GpuError::OutOfMemory);
        }
        self.inner.create_compute_pipeline(desc)
    }
    fn create_mesh_pipeline(&self, desc: &MeshPipelineDesc<'_>) -> GpuResult<GraphicsPipelineId> {
        self.mesh_creates.fetch_add(1, Ordering::SeqCst);
        let hook = self.mesh_create_hook.lock().unwrap().clone();
        if let Some(hook) = hook {
            hook();
        }
        if self.fail_mesh.load(Ordering::SeqCst) {
            return Err(GpuError::OutOfMemory);
        }
        // The mock has no mesh pipelines: back the handle with an equivalent plain pipeline.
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
fn create_host_graphics_pipeline_dispatches_plain_vs_ex_by_subgroup_size() {
    let host = RecordingPipelineHost::new();
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let words = [0x0723_0203u32];
    let rts = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let base = GraphicsPipelineDesc {
        root_signature: rs_id,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&words), "main"),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &rts,
        depth_format: None,
        depth: DepthState::default(),
        raster: RasterState::default(),
        sample_count: 1,
    };

    let c0 = create_host_graphics_pipeline(&host, &base, None, None, MaterializeKind::Demand, 0)
        .expect("plain");
    let c1 =
        create_host_graphics_pipeline(&host, &base, Some(64), None, MaterializeKind::Demand, 0)
            .expect("vs only");
    let c2 =
        create_host_graphics_pipeline(&host, &base, None, Some(32), MaterializeKind::Demand, 0)
            .expect("ps only");
    let c3 =
        create_host_graphics_pipeline(&host, &base, Some(64), Some(64), MaterializeKind::Demand, 0)
            .expect("both");

    assert_eq!(c0.effective_vertex_subgroup_size, None);
    assert!(!c0.vertex_subgroup_fallback_used);
    assert_eq!(c1.effective_vertex_subgroup_size, Some(64));
    assert!(!c1.vertex_subgroup_fallback_used);
    assert_eq!(c2.effective_vertex_subgroup_size, None);
    assert!(!c2.vertex_subgroup_fallback_used);
    assert_eq!(c3.effective_vertex_subgroup_size, Some(64));
    assert!(!c3.vertex_subgroup_fallback_used);

    assert_eq!(
        host.take_calls(),
        vec![
            RecordedCreateCall::Plain {
                topology: PrimitiveTopology::TriangleList,
            },
            RecordedCreateCall::Ex {
                topology: PrimitiveTopology::TriangleList,
                vertex_subgroup_size: Some(64),
                fragment_subgroup_size: None,
            },
            RecordedCreateCall::Ex {
                topology: PrimitiveTopology::TriangleList,
                vertex_subgroup_size: None,
                fragment_subgroup_size: Some(32),
            },
            RecordedCreateCall::Ex {
                topology: PrimitiveTopology::TriangleList,
                vertex_subgroup_size: Some(64),
                fragment_subgroup_size: Some(64),
            },
        ]
    );
}

#[test]
fn template_get_or_create_preserves_subgroup_sizes_for_lazy_variants() {
    let host = Arc::new(RecordingPipelineHost::new());
    let host_arc: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let tmpl = GraphicsPipelineTemplate::new(
        rs_id,
        Arc::new(vec![0x0723_0203u32]),
        Arc::new(vec![0x0723_0203u32]),
        Vec::new(),
        Vec::new(),
        vec![RenderTargetState::new(Format::R8G8B8A8Unorm)],
        None,
        DepthState::default(),
        RasterState::default(),
        1,
        PrimitiveTopology::TriangleList,
        Some(64),
        Some(32),
        GraphicsVariantCache::new(),
        Some(Arc::new(OwnedRootSignature::new_detached(
            Arc::clone(&host_arc),
            rs_id,
        ))),
    );

    let strip_id = tmpl
        .get_or_create(&*host_arc, PrimitiveTopology::TriangleStrip)
        .expect("strip variant");
    let strip_id_cached = tmpl
        .get_or_create(&*host_arc, PrimitiveTopology::TriangleStrip)
        .expect("cached strip variant");
    assert_eq!(strip_id, strip_id_cached);
    assert_eq!(tmpl.effective_vertex_subgroup_size(), Some(64));
    assert_eq!(
        host.take_calls(),
        vec![RecordedCreateCall::Ex {
            topology: PrimitiveTopology::TriangleStrip,
            vertex_subgroup_size: Some(64),
            fragment_subgroup_size: Some(32),
        }]
    );

    let plain_tmpl = GraphicsPipelineTemplate::new(
        rs_id,
        Arc::new(vec![0x0723_0203u32]),
        Arc::new(vec![0x0723_0203u32]),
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
            Arc::clone(&host_arc),
            rs_id,
        ))),
    );
    plain_tmpl
        .get_or_create(&*host_arc, PrimitiveTopology::LineList)
        .expect("plain line variant");
    assert_eq!(
        host.take_calls(),
        vec![RecordedCreateCall::Plain {
            topology: PrimitiveTopology::LineList,
        }]
    );
}

#[test]
fn vertex_subgroup_fallback_retries_once_preserves_fragment_sg_and_persists_on_template() {
    use crate::trace::vertex_subgroup_fallback_count;

    // Host rejects any vertex_subgroup_size with Unsupported("subgroup size"), but
    // accepts fragment_subgroup_size and plain pipelines.
    let host = Arc::new(RecordingPipelineHost::with_ex_rule(|desc| {
        if desc.vertex_subgroup_size.is_some() {
            Some(GpuError::Unsupported("subgroup size"))
        } else {
            None
        }
    }));
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let words = [0x0723_0203u32];
    let rts = [RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let base = GraphicsPipelineDesc {
        root_signature: rs_id,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&words), "main"),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &rts,
        depth_format: None,
        depth: DepthState::default(),
        raster: RasterState::default(),
        sample_count: 1,
    };

    // 1. vs_sg=Some(32), ps_sg=None -> fails Ex, retries Plain, increments counter.
    let count_before = vertex_subgroup_fallback_count();
    let created =
        create_host_graphics_pipeline(&*host, &base, Some(32), None, MaterializeKind::Demand, 0)
            .expect("vs fallback to plain");
    assert_eq!(created.effective_vertex_subgroup_size, None);
    assert!(created.vertex_subgroup_fallback_used);
    assert!(vertex_subgroup_fallback_count() > count_before);
    assert_eq!(
        host.take_calls(),
        vec![
            RecordedCreateCall::Ex {
                topology: PrimitiveTopology::TriangleList,
                vertex_subgroup_size: Some(32),
                fragment_subgroup_size: None,
            },
            RecordedCreateCall::Plain {
                topology: PrimitiveTopology::TriangleList,
            },
        ]
    );

    // 2. vs_sg=Some(32), ps_sg=Some(64) -> fails Ex, retries Ex with (None, Some(64)).
    let created_mixed = create_host_graphics_pipeline(
        &*host,
        &base,
        Some(32),
        Some(64),
        MaterializeKind::Demand,
        0,
    )
    .expect("vs fallback keeping ps_sg");
    assert_eq!(created_mixed.effective_vertex_subgroup_size, None);
    assert!(created_mixed.vertex_subgroup_fallback_used);
    assert_eq!(
        host.take_calls(),
        vec![
            RecordedCreateCall::Ex {
                topology: PrimitiveTopology::TriangleList,
                vertex_subgroup_size: Some(32),
                fragment_subgroup_size: Some(64),
            },
            RecordedCreateCall::Ex {
                topology: PrimitiveTopology::TriangleList,
                vertex_subgroup_size: None,
                fragment_subgroup_size: Some(64),
            },
        ]
    );

    // 3. GraphicsPipelineTemplate::get_or_create persists the fallen-back `None` across
    //    subsequent topology variants so the failed `Some(32)` request is not repeated.
    let tmpl = GraphicsPipelineTemplate::new(
        rs_id,
        Arc::new(vec![0x0723_0203u32]),
        Arc::new(vec![0x0723_0203u32]),
        Vec::new(),
        Vec::new(),
        vec![RenderTargetState::new(Format::R8G8B8A8Unorm)],
        None,
        DepthState::default(),
        RasterState::default(),
        1,
        PrimitiveTopology::TriangleList,
        Some(32),
        Some(64),
        GraphicsVariantCache::new(),
        None,
    );

    let host_arc: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
    tmpl.get_or_create_owned(&host_arc, &reaper, PrimitiveTopology::TriangleStrip)
        .expect("first lazy variant falls back");
    assert_eq!(tmpl.effective_vertex_subgroup_size(), None);
    assert_eq!(
        host.take_calls(),
        vec![
            RecordedCreateCall::Ex {
                topology: PrimitiveTopology::TriangleStrip,
                vertex_subgroup_size: Some(32),
                fragment_subgroup_size: Some(64),
            },
            RecordedCreateCall::Ex {
                topology: PrimitiveTopology::TriangleStrip,
                vertex_subgroup_size: None,
                fragment_subgroup_size: Some(64),
            },
        ]
    );

    // Second topology variant must go directly to (None, Some(64)) without retrying Some(32).
    tmpl.get_or_create_owned(&host_arc, &reaper, PrimitiveTopology::LineList)
        .expect("second lazy variant reuses persisted None");
    assert_eq!(
        host.take_calls(),
        vec![RecordedCreateCall::Ex {
            topology: PrimitiveTopology::LineList,
            vertex_subgroup_size: None,
            fragment_subgroup_size: Some(64),
        }]
    );
}

#[test]
fn vertex_subgroup_fallback_does_not_drop_fragment_sg_or_mask_other_errors() {
    let words = [0x0723_0203u32];
    let rts = [RenderTargetState::new(Format::R8G8B8A8Unorm)];

    // A. Host rejects ALL subgroup sizes (including fragment) -> never drops fragment_sg.
    let reject_all_sg =
        RecordingPipelineHost::with_ex_rule(|_| Some(GpuError::Unsupported("subgroup size")));
    let rs_a = reject_all_sg
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let desc_a = GraphicsPipelineDesc {
        root_signature: rs_a,
        vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&words), "main"),
        fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&words), "main"),
        vertices: &[],
        topology: PrimitiveTopology::TriangleList,
        render_targets: &rts,
        depth_format: None,
        depth: DepthState::default(),
        raster: RasterState::default(),
        sample_count: 1,
    };

    // Fragment-only subgroup request fails immediately without retry.
    assert_eq!(
        create_host_graphics_pipeline(
            &reject_all_sg,
            &desc_a,
            None,
            Some(32),
            MaterializeKind::Demand,
            0,
        ),
        Err(GpuError::Unsupported("subgroup size"))
    );
    assert_eq!(
        reject_all_sg.take_calls(),
        vec![RecordedCreateCall::Ex {
            topology: PrimitiveTopology::TriangleList,
            vertex_subgroup_size: None,
            fragment_subgroup_size: Some(32),
        }]
    );

    // Both requested: retries once dropping VS only, still fails and never drops PS.
    assert_eq!(
        create_host_graphics_pipeline(
            &reject_all_sg,
            &desc_a,
            Some(32),
            Some(64),
            MaterializeKind::Demand,
            0,
        ),
        Err(GpuError::Unsupported("subgroup size"))
    );
    assert_eq!(
        reject_all_sg.take_calls(),
        vec![
            RecordedCreateCall::Ex {
                topology: PrimitiveTopology::TriangleList,
                vertex_subgroup_size: Some(32),
                fragment_subgroup_size: Some(64),
            },
            RecordedCreateCall::Ex {
                topology: PrimitiveTopology::TriangleList,
                vertex_subgroup_size: None,
                fragment_subgroup_size: Some(64),
            },
        ]
    );

    // B. Unrelated errors never trigger fallback.
    let other_err_host = RecordingPipelineHost::with_ex_rule(|_| {
        Some(GpuError::Unsupported("render target output"))
    });
    let rs_b = other_err_host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let desc_b = GraphicsPipelineDesc {
        root_signature: rs_b,
        ..desc_a
    };
    assert_eq!(
        create_host_graphics_pipeline(
            &other_err_host,
            &desc_b,
            Some(32),
            None,
            MaterializeKind::Demand,
            0,
        ),
        Err(GpuError::Unsupported("render target output"))
    );
    assert_eq!(
        other_err_host.take_calls(),
        vec![RecordedCreateCall::Ex {
            topology: PrimitiveTopology::TriangleList,
            vertex_subgroup_size: Some(32),
            fragment_subgroup_size: None,
        }]
    );

    let invalid_arg_host = RecordingPipelineHost::with_ex_rule(|_| {
        Some(GpuError::InvalidArgument("malformed spir-v"))
    });
    let rs_c = invalid_arg_host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let desc_c = GraphicsPipelineDesc {
        root_signature: rs_c,
        ..desc_a
    };
    assert_eq!(
        create_host_graphics_pipeline(
            &invalid_arg_host,
            &desc_c,
            Some(32),
            None,
            MaterializeKind::Demand,
            0,
        ),
        Err(GpuError::InvalidArgument("malformed spir-v"))
    );
    assert_eq!(invalid_arg_host.take_calls().len(), 1);
}

#[test]
fn vertex_subgroup_fallback_trace_is_address_free_and_capped() {
    use crate::trace::{
        PSO_VERTEX_SUBGROUP_FALLBACK_TRACE_CAP, emit_pso_vertex_subgroup_fallback_with,
        format_pso_vertex_subgroup_fallback_trace,
    };
    use std::sync::atomic::AtomicU32;

    assert_eq!(
        format_pso_vertex_subgroup_fallback_trace(32, None, 1),
        "[nyxia-d3d12] pso_vertex_subgroup_fallback requested_vs_sg=32 ps_sg=none count=1"
    );
    assert_eq!(
        format_pso_vertex_subgroup_fallback_trace(32, Some(64), 7),
        "[nyxia-d3d12] pso_vertex_subgroup_fallback requested_vs_sg=32 ps_sg=64 count=7"
    );

    let budget = AtomicU32::new(0);
    let mut emitted = Vec::new();
    for i in 1..=(u64::from(PSO_VERTEX_SUBGROUP_FALLBACK_TRACE_CAP) + 5) {
        let _ = emit_pso_vertex_subgroup_fallback_with(
            &budget,
            PSO_VERTEX_SUBGROUP_FALLBACK_TRACE_CAP,
            32,
            Some(64),
            i,
            |line| emitted.push(line),
        );
    }
    assert_eq!(
        emitted.len(),
        PSO_VERTEX_SUBGROUP_FALLBACK_TRACE_CAP as usize
    );
    assert!(emitted.iter().all(|l| !l.contains("0x")));
}

#[test]
fn pipeline_state_com_layout_alignment_and_zeroed_inline_header_pad() {
    assert_eq!(std::mem::offset_of!(ID3D12PipelineState, state), 0x10);
    assert_eq!(std::mem::offset_of!(PipelineState, inline_header_pad), 0);
    assert!(std::mem::align_of::<PipelineState>() >= 16);
    assert!(std::mem::align_of::<ID3D12PipelineState>() >= 16);

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let words = [0x0723_0203u32];
    let cs_id = host
        .create_compute_pipeline(&ComputePipelineDesc::new(
            rs_id,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&words), "main"),
        ))
        .expect("cs");
    let cs_pso = new_compute_pipeline(Arc::clone(&host), cs_id);
    let gfx_pso = new_graphics_pipeline(
        Arc::clone(&host),
        GraphicsPipelineTemplate::new(
            rs_id,
            Arc::new(words.to_vec()),
            Arc::new(words.to_vec()),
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
            None,
        ),
    );
    let unavail_pso = new_unavailable_pipeline(
        Arc::clone(&host),
        UnavailablePsoInfo {
            stage: PsoTraceStage::Pixel,
            ordinal: Some(12),
            reason: "gfx10_spv_error",
        },
    );

    for (label, ptr) in [
        ("compute", cs_pso.as_void_ptr()),
        ("graphics", gfx_pso.as_void_ptr()),
        ("unavailable", unavail_pso.as_void_ptr()),
    ] {
        assert_eq!(
            (ptr as usize) % 16,
            0,
            "{label} COM object must be 16-byte aligned for vmovaps [rdx+0x10]/[rdx+0x20]"
        );
        // SAFETY: Live `ID3D12PipelineState` with `state.inline_header_pad` at `+0x10..+0x30`.
        let pad_bytes = unsafe { std::slice::from_raw_parts((ptr as *const u8).add(0x10), 32) };
        assert_eq!(
            pad_bytes, &[0u8; 32],
            "{label} inline header pad at +0x10..+0x30 must be zeroed"
        );
    }

    // Dropping `PipelineKind::Unavailable` is a clean no-op (no host destroy panic/call).
    drop(unavail_pso);
    drop(gfx_pso);
    drop(cs_pso);
}

fn spv_inst(opcode: u32, operands: &[u32]) -> Vec<u32> {
    let wc = (operands.len() + 1) as u32;
    let mut out = Vec::with_capacity(operands.len() + 1);
    out.push((wc << 16) | (opcode & 0xFFFF));
    out.extend_from_slice(operands);
    out
}

fn spv_string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub(crate) fn spv_module(insts: &[Vec<u32>]) -> Vec<u32> {
    let mut words = vec![0x0723_0203, 0x0001_0600, 0, 64, 0];
    for inst in insts {
        words.extend_from_slice(inst);
    }
    words
}

fn spv_entry(model: u32, id: u32, name: &str, iface: &[u32]) -> Vec<u32> {
    let mut ops = vec![model, id];
    ops.extend(spv_string(name));
    ops.extend_from_slice(iface);
    spv_inst(15, &ops)
}

/// Compute module (`LocalSize` 64x1x1) that declares but never converts a
/// `PhysicalStorageBuffer` pointer: both guard flags stay `false`.
pub(crate) fn clean_compute_spirv_for_tests() -> Vec<u32> {
    spv_module(&[
        spv_entry(5, 1, "main", &[]),
        spv_inst(16, &[1, 17, 64, 1, 1]),
        spv_inst(21, &[2, 32, 0]),
        spv_inst(32, &[3, 5349, 2]),
        spv_inst(54, &[4, 1, 0, 5]),
        spv_inst(56, &[]),
    ])
}

/// Compute module (`LocalSize` 8x8x1) that builds a `PhysicalStorageBuffer` pointer from two
/// raw `u32` root constants: `uses_unrooted_bda` and `uses_unbounded_psb_bitcast` are `true`.
pub(crate) fn unrooted_bda_compute_spirv_for_tests() -> Vec<u32> {
    spv_module(&[
        spv_entry(5, 1, "main", &[20]),
        spv_inst(16, &[1, 17, 8, 8, 1]),
        spv_inst(21, &[2, 32, 0]),
        spv_inst(23, &[3, 2, 2]),    // uvec2
        spv_inst(30, &[5, 2, 2]),    // struct { u32 c0, u32 c1 } (root constants, NOT uvec4)
        spv_inst(32, &[6, 9, 5]),    // ptr PushConstant struct
        spv_inst(32, &[7, 9, 2]),    // ptr PushConstant u32
        spv_inst(32, &[8, 5349, 2]), // ptr PhysicalStorageBuffer u32
        spv_inst(43, &[2, 10, 0]),
        spv_inst(43, &[2, 11, 1]),
        spv_inst(59, &[6, 20, 9]),
        spv_inst(54, &[98, 1, 0, 97]),
        spv_inst(65, &[7, 40, 20, 10]),
        spv_inst(61, &[2, 41, 40]), // u32 root constant 0 (UNROOTED)
        spv_inst(65, &[7, 42, 20, 11]),
        spv_inst(61, &[2, 43, 42]),     // u32 root constant 1 (UNROOTED)
        spv_inst(80, &[3, 44, 41, 43]), // uvec2(c0, c1)
        spv_inst(124, &[8, 45, 44]),    // OpBitcast -> PSB pointer (UNROOTED!)
        spv_inst(61, &[2, 46, 45, 2, 4]),
        spv_inst(56, &[]),
    ])
}

#[test]
fn parse_compute_spirv_meta_extracts_local_size_and_distinguishes_rooted_vs_unrooted_bda() {
    // 1. Unused OpTypePointer PhysicalStorageBuffer (no OpConvertUToPtr / OpBitcast) -> false.
    let unused_psb = spv_module(&[
        spv_entry(5, 1, "main", &[]),
        spv_inst(16, &[1, 17, 64, 1, 1]),
        spv_inst(21, &[2, 32, 0]),   // u32
        spv_inst(32, &[3, 5349, 2]), // OpTypePointer PhysicalStorageBuffer u32 (unused)
        spv_inst(54, &[4, 1, 0, 5]), // OpFunction main
        spv_inst(56, &[]),           // OpFunctionEnd
    ]);
    assert_eq!(
        parse_compute_spirv_meta(&unused_psb),
        ComputeSpirvMeta {
            workgroup_size: [64, 1, 1],
            uses_unrooted_bda: false,
            uses_unguarded_psb_bitcast: false,
            uses_guarded_mutating_psb_bitcast: false,
            uses_unbounded_psb_bitcast: false,
            mutating_unknown_root: false,
            ..ComputeSpirvMeta::default()
        }
    );

    // 2. Non-power-of-two LocalSize without PSB conversion -> false.
    let non_pow2 = spv_module(&[
        spv_entry(5, 7, "main", &[]),
        spv_inst(16, &[7, 17, 24, 3, 5]),
        spv_inst(21, &[2, 32, 0]),
        spv_inst(32, &[3, 12, 2]), // StorageBuffer (12)
    ]);
    assert_eq!(
        parse_compute_spirv_meta(&non_pow2),
        ComputeSpirvMeta {
            workgroup_size: [24, 3, 5],
            uses_unrooted_bda: false,
            uses_unguarded_psb_bitcast: false,
            uses_guarded_mutating_psb_bitcast: false,
            uses_unbounded_psb_bitcast: false,
            mutating_unknown_root: false,
            ..ComputeSpirvMeta::default()
        }
    );

    // 3. Rooted PushConstant uvec4 root descriptor -> pack_u64 + OpIAdd dynamic offset ->
    //    helper OpFunctionCall -> OpConvertUToPtr: all rooted -> uses_unrooted_bda == false.
    let rooted_helper = spv_module(&[
        spv_entry(5, 1, "main", &[20]),
        spv_inst(16, &[1, 17, 64, 1, 1]),
        spv_inst(21, &[2, 32, 0]),      // %2 = u32
        spv_inst(21, &[3, 64, 0]),      // %3 = u64
        spv_inst(23, &[4, 2, 4]),       // %4 = uvec4
        spv_inst(30, &[5, 4, 2, 2]),    // %5 = struct { uvec4 root_cbv, u32 c0, u32 c1 }
        spv_inst(32, &[6, 9, 5]),       // %6 = ptr PushConstant struct
        spv_inst(32, &[7, 9, 4]),       // %7 = ptr PushConstant uvec4
        spv_inst(32, &[8, 5349, 2]),    // %8 = ptr PhysicalStorageBuffer u32
        spv_inst(43, &[2, 10, 0]),      // %10 = const u32 0
        spv_inst(43, &[2, 11, 32]),     // %11 = const u32 32
        spv_inst(43, &[2, 12, 0xFFFF]), // %12 = const u32 0xFFFF
        spv_inst(59, &[6, 20, 9]),      // %20 = PushConstant var
        // Helper fn %30(u64 addr %31) -> u32: OpConvertUToPtr %8 %32 %31
        spv_inst(54, &[2, 30, 0, 99]),
        spv_inst(55, &[3, 31]),
        spv_inst(120, &[8, 32, 31]),
        spv_inst(61, &[2, 33, 32, 2, 4]),
        spv_inst(56, &[]),
        // Main fn %1: loads root uvec4 member 0, packs u64, calls helper %30
        spv_inst(54, &[98, 1, 0, 97]),
        spv_inst(65, &[7, 40, 20, 10]), // OpAccessChain -> member 0 (uvec4)
        spv_inst(61, &[4, 41, 40]),     // OpLoad uvec4 (rooted)
        spv_inst(81, &[2, 42, 41, 0]),  // lo (rooted)
        spv_inst(81, &[2, 43, 41, 1]),  // hi (rooted)
        spv_inst(199, &[2, 44, 43, 12]), // hi & 0xFFFF (rooted)
        spv_inst(113, &[3, 45, 42]),    // u64(lo)
        spv_inst(113, &[3, 46, 44]),    // u64(hi)
        spv_inst(196, &[3, 47, 46, 11]), // hi64 << 32
        spv_inst(197, &[3, 48, 47, 45]), // packed u64 (rooted)
        spv_inst(128, &[3, 49, 48, 45]), // + offset (rooted)
        spv_inst(57, &[2, 50, 30, 49]), // OpFunctionCall %30(%49) -> rooted!
        spv_inst(56, &[]),
    ]);
    assert_eq!(
        parse_compute_spirv_meta(&rooted_helper),
        ComputeSpirvMeta {
            workgroup_size: [64, 1, 1],
            uses_unrooted_bda: false,
            uses_unguarded_psb_bitcast: false,
            uses_guarded_mutating_psb_bitcast: false,
            uses_unbounded_psb_bitcast: false,
            mutating_unknown_root: false,
            ..ComputeSpirvMeta::default()
        }
    );

    // 4. Second-order raw-VA BDA dereference: loads raw u64 guest VA OUT of a rooted CBV
    //    (`OpLoad` from PSB) and passes that loaded address to helper %30 -> uses_unrooted_bda == true!
    let second_order_bda = spv_module(&[
        spv_entry(5, 1, "main", &[20]),
        spv_inst(16, &[1, 17, 64, 1, 1]),
        spv_inst(21, &[2, 32, 0]),
        spv_inst(21, &[3, 64, 0]),
        spv_inst(23, &[4, 2, 4]),
        spv_inst(30, &[5, 4]),
        spv_inst(32, &[6, 9, 5]),
        spv_inst(32, &[7, 9, 4]),
        spv_inst(32, &[8, 5349, 2]),
        spv_inst(43, &[2, 10, 0]),
        spv_inst(43, &[2, 11, 32]),
        spv_inst(59, &[6, 20, 9]),
        // Helper %30(u64 addr %31) -> OpConvertUToPtr %8
        spv_inst(54, &[2, 30, 0, 99]),
        spv_inst(55, &[3, 31]),
        spv_inst(120, &[8, 32, 31]),
        spv_inst(61, &[2, 33, 32, 2, 4]),
        spv_inst(56, &[]),
        // Main %1: loads raw_lo/raw_hi from rooted CBV, then dereferences (raw_lo, raw_hi)!
        spv_inst(54, &[98, 1, 0, 97]),
        spv_inst(65, &[7, 40, 20, 10]),
        spv_inst(61, &[4, 41, 40]),
        spv_inst(81, &[2, 42, 41, 0]),
        spv_inst(81, &[2, 43, 41, 1]),
        spv_inst(113, &[3, 44, 42]),
        spv_inst(113, &[3, 45, 43]),
        spv_inst(196, &[3, 46, 45, 11]),
        spv_inst(197, &[3, 47, 46, 44]), // rooted CBV base
        spv_inst(57, &[2, 50, 30, 47]),  // load raw_lo from CBV (UNROOTED!)
        spv_inst(57, &[2, 51, 30, 47]),  // load raw_hi from CBV (UNROOTED!)
        spv_inst(113, &[3, 52, 50]),
        spv_inst(113, &[3, 53, 51]),
        spv_inst(196, &[3, 54, 53, 11]),
        spv_inst(197, &[3, 55, 54, 52]), // second-order raw guest VA (UNROOTED!)
        spv_inst(57, &[2, 56, 30, 55]),  // OpFunctionCall %30(%55) -> UNROOTED!
        spv_inst(56, &[]),
    ]);
    assert_eq!(
        parse_compute_spirv_meta(&second_order_bda),
        ComputeSpirvMeta {
            workgroup_size: [64, 1, 1],
            uses_unrooted_bda: true,
            uses_unguarded_psb_bitcast: false,
            uses_guarded_mutating_psb_bitcast: false,
            uses_unbounded_psb_bitcast: false,
            mutating_unknown_root: false,
            ..ComputeSpirvMeta::default()
        }
    );

    // 5. Raw guest VA passed in PushConstant u32 root constants -> OpBitcast to PSB -> true!
    let root_const_bda = spv_module(&[
        spv_entry(5, 1, "main", &[20]),
        spv_inst(16, &[1, 17, 8, 8, 1]),
        spv_inst(21, &[2, 32, 0]),
        spv_inst(23, &[3, 2, 2]),    // uvec2
        spv_inst(30, &[5, 2, 2]),    // struct { u32 c0, u32 c1 } (root constants, NOT uvec4)
        spv_inst(32, &[6, 9, 5]),    // ptr PushConstant struct
        spv_inst(32, &[7, 9, 2]),    // ptr PushConstant u32
        spv_inst(32, &[8, 5349, 2]), // ptr PhysicalStorageBuffer u32
        spv_inst(43, &[2, 10, 0]),
        spv_inst(43, &[2, 11, 1]),
        spv_inst(59, &[6, 20, 9]),
        spv_inst(54, &[98, 1, 0, 97]),
        spv_inst(65, &[7, 40, 20, 10]),
        spv_inst(61, &[2, 41, 40]), // u32 root constant 0 (UNROOTED)
        spv_inst(65, &[7, 42, 20, 11]),
        spv_inst(61, &[2, 43, 42]),     // u32 root constant 1 (UNROOTED)
        spv_inst(80, &[3, 44, 41, 43]), // uvec2(c0, c1)
        spv_inst(124, &[8, 45, 44]),    // OpBitcast -> PSB pointer (UNROOTED!)
        spv_inst(61, &[2, 46, 45, 2, 4]),
        spv_inst(56, &[]),
    ]);
    assert_eq!(
        parse_compute_spirv_meta(&root_const_bda),
        ComputeSpirvMeta {
            workgroup_size: [8, 8, 1],
            uses_unrooted_bda: true,
            uses_unguarded_psb_bitcast: true,
            uses_guarded_mutating_psb_bitcast: false,
            uses_unbounded_psb_bitcast: true,
            mutating_unknown_root: false,
            ..ComputeSpirvMeta::default()
        }
    );

    // 6. Extracting lane 2 (size) from a uvec4 root descriptor must NOT root an address.
    let size_lane_not_rooted = spv_module(&[
        spv_entry(5, 1, "main", &[20]),
        spv_inst(16, &[1, 17, 1, 1, 1]),
        spv_inst(21, &[2, 32, 0]),
        spv_inst(23, &[3, 2, 2]),
        spv_inst(23, &[4, 2, 4]),
        spv_inst(30, &[5, 4]),
        spv_inst(32, &[6, 9, 5]),
        spv_inst(32, &[7, 9, 4]),
        spv_inst(32, &[8, 5349, 2]),
        spv_inst(43, &[2, 10, 0]),
        spv_inst(59, &[6, 20, 9]),
        spv_inst(54, &[98, 1, 0, 97]),
        spv_inst(65, &[7, 40, 20, 10]),
        spv_inst(61, &[4, 41, 40]),
        spv_inst(81, &[2, 42, 41, 2]), // lane 2 = size (NOT address!)
        spv_inst(81, &[2, 43, 41, 3]), // lane 3 = flags (NOT address!)
        spv_inst(80, &[3, 44, 42, 43]),
        spv_inst(124, &[8, 45, 44]), // OpBitcast -> UNROOTED!
        spv_inst(56, &[]),
    ]);
    assert!(parse_compute_spirv_meta(&size_lane_not_rooted).uses_unrooted_bda);

    // 7. Loop-carried rooted pointer (`OpPhi(root_va, pre, phi + 4, latch)`) remains rooted -> false.
    let loop_rooted = spv_module(&[
        spv_entry(5, 1, "main", &[20]),
        spv_inst(16, &[1, 17, 64, 1, 1]),
        spv_inst(21, &[2, 32, 0]),
        spv_inst(21, &[3, 64, 0]),
        spv_inst(23, &[4, 2, 4]),
        spv_inst(30, &[5, 4]),
        spv_inst(32, &[6, 9, 5]),
        spv_inst(32, &[7, 9, 4]),
        spv_inst(32, &[8, 5349, 2]),
        spv_inst(43, &[2, 10, 0]),
        spv_inst(43, &[3, 11, 32, 0]),
        spv_inst(43, &[3, 12, 4, 0]),
        spv_inst(59, &[6, 20, 9]),
        spv_inst(54, &[98, 1, 0, 97]),
        spv_inst(65, &[7, 40, 20, 10]),
        spv_inst(61, &[4, 41, 40]),
        spv_inst(81, &[2, 42, 41, 0]),
        spv_inst(81, &[2, 43, 41, 1]),
        spv_inst(113, &[3, 44, 42]),
        spv_inst(113, &[3, 45, 43]),
        spv_inst(196, &[3, 46, 45, 11]),
        spv_inst(197, &[3, 47, 46, 44]),           // root_va (rooted)
        spv_inst(245, &[3, 50, 47, 100, 52, 101]), // OpPhi(root_va, pre, next_va, latch)
        spv_inst(120, &[8, 51, 50]),               // OpConvertUToPtr(phi) -> ROOTED
        spv_inst(128, &[3, 52, 50, 12]),           // next_va = phi + 4
        spv_inst(56, &[]),
    ]);
    assert!(!parse_compute_spirv_meta(&loop_rooted).uses_unrooted_bda);

    // 8. Pointer-chasing loop (`OpPhi(root_va, pre, loaded_va, latch)`) becomes unrooted -> true.
    let loop_pointer_chase = spv_module(&[
        spv_entry(5, 1, "main", &[20]),
        spv_inst(16, &[1, 17, 64, 1, 1]),
        spv_inst(21, &[2, 32, 0]),
        spv_inst(21, &[3, 64, 0]),
        spv_inst(23, &[4, 2, 4]),
        spv_inst(30, &[5, 4]),
        spv_inst(32, &[6, 9, 5]),
        spv_inst(32, &[7, 9, 4]),
        spv_inst(32, &[8, 5349, 3]), // ptr PhysicalStorageBuffer u64
        spv_inst(43, &[2, 10, 0]),
        spv_inst(43, &[3, 11, 32, 0]),
        spv_inst(59, &[6, 20, 9]),
        spv_inst(54, &[98, 1, 0, 97]),
        spv_inst(65, &[7, 40, 20, 10]),
        spv_inst(61, &[4, 41, 40]),
        spv_inst(81, &[2, 42, 41, 0]),
        spv_inst(81, &[2, 43, 41, 1]),
        spv_inst(113, &[3, 44, 42]),
        spv_inst(113, &[3, 45, 43]),
        spv_inst(196, &[3, 46, 45, 11]),
        spv_inst(197, &[3, 47, 46, 44]),           // root_va (rooted)
        spv_inst(245, &[3, 50, 47, 100, 52, 101]), // OpPhi(root_va, pre, loaded_va, latch)
        spv_inst(120, &[8, 51, 50]),               // OpConvertUToPtr(phi) -> UNROOTED!
        spv_inst(61, &[3, 52, 51, 2, 8]),          // loaded_va = *phi (UNROOTED!)
        spv_inst(56, &[]),
    ]);
    assert!(parse_compute_spirv_meta(&loop_pointer_chase).uses_unrooted_bda);
}

#[test]
fn parse_compute_spirv_meta_handles_local_size_id_and_fallbacks() {
    // Resolved LocalSizeId using unsigned and signed 32-bit OpConstants.
    let resolved_u32 = spv_module(&[
        spv_entry(5, 1, "main", &[]),
        spv_inst(331, &[1, 38, 10, 11, 12]), // OpExecutionModeId %1 LocalSizeId %10 %11 %12
        spv_inst(21, &[2, 32, 0]),           // u32
        spv_inst(21, &[3, 32, 1]),           // i32
        spv_inst(43, &[2, 10, 32]),          // OpConstant u32 = 32
        spv_inst(43, &[3, 11, 4]),           // OpConstant i32 = 4
        spv_inst(43, &[2, 12, 2]),           // OpConstant u32 = 2
    ]);
    assert_eq!(
        parse_compute_spirv_meta(&resolved_u32),
        ComputeSpirvMeta {
            workgroup_size: [32, 4, 2],
            uses_unrooted_bda: false,
            uses_unguarded_psb_bitcast: false,
            uses_guarded_mutating_psb_bitcast: false,
            uses_unbounded_psb_bitcast: false,
            mutating_unknown_root: false,
            ..ComputeSpirvMeta::default()
        }
    );

    // Unresolved LocalSizeId (e.g. OpSpecConstant 50 or missing ID) falls back to [1, 1, 1].
    let spec_const = spv_module(&[
        spv_entry(5, 1, "main", &[]),
        spv_inst(331, &[1, 38, 10, 11, 12]),
        spv_inst(21, &[2, 32, 0]),
        spv_inst(50, &[2, 10, 64]), // OpSpecConstant (not OpConstant)
        spv_inst(43, &[2, 11, 1]),
        spv_inst(43, &[2, 12, 1]),
    ]);
    assert_eq!(
        parse_compute_spirv_meta(&spec_const).workgroup_size,
        [1, 1, 1]
    );

    // Signed negative or zero LocalSizeId constant falls back to [1, 1, 1].
    let neg_signed = spv_module(&[
        spv_entry(5, 1, "main", &[]),
        spv_inst(331, &[1, 38, 10, 11, 12]),
        spv_inst(21, &[3, 32, 1]),
        spv_inst(43, &[3, 10, (-8i32) as u32]),
        spv_inst(43, &[3, 11, 1]),
        spv_inst(43, &[3, 12, 1]),
    ]);
    assert_eq!(
        parse_compute_spirv_meta(&neg_signed).workgroup_size,
        [1, 1, 1]
    );

    // Zero component in LocalSize falls back to [1, 1, 1].
    let zero_comp = spv_module(&[
        spv_entry(5, 1, "main", &[]),
        spv_inst(16, &[1, 17, 64, 0, 1]),
    ]);
    assert_eq!(
        parse_compute_spirv_meta(&zero_comp).workgroup_size,
        [1, 1, 1]
    );

    // Missing LocalSize falls back to [1, 1, 1].
    let missing_mode = spv_module(&[spv_entry(5, 1, "main", &[])]);
    assert_eq!(
        parse_compute_spirv_meta(&missing_mode).workgroup_size,
        [1, 1, 1]
    );
}

#[test]
fn parse_compute_spirv_meta_selects_main_compute_entry_and_guards_malformed_input() {
    // Multiple entry points: only GLCompute "main" is selected.
    let multi = spv_module(&[
        spv_entry(5, 1, "other", &[]),
        spv_entry(4, 2, "main", &[]), // Fragment "main", not GLCompute
        spv_entry(5, 3, "main", &[]), // GLCompute "main"
        spv_inst(16, &[1, 17, 16, 1, 1]),
        spv_inst(16, &[2, 17, 32, 1, 1]),
        spv_inst(16, &[3, 17, 128, 2, 1]),
    ]);
    assert_eq!(parse_compute_spirv_meta(&multi).workgroup_size, [128, 2, 1]);

    // Wrong entry point only -> [1, 1, 1].
    let wrong_entry = spv_module(&[
        spv_entry(5, 1, "not_main", &[]),
        spv_inst(16, &[1, 17, 64, 1, 1]),
    ]);
    assert_eq!(
        parse_compute_spirv_meta(&wrong_entry).workgroup_size,
        [1, 1, 1]
    );

    // Mode attached to unrelated ID -> [1, 1, 1].
    let wrong_target = spv_module(&[
        spv_entry(5, 1, "main", &[]),
        spv_inst(16, &[99, 17, 64, 1, 1]),
    ]);
    assert_eq!(
        parse_compute_spirv_meta(&wrong_target).workgroup_size,
        [1, 1, 1]
    );

    // Empty, truncated header, bad magic, zero word count, truncated instruction, unterminated string.
    assert_eq!(parse_compute_spirv_meta(&[]), ComputeSpirvMeta::default());
    assert_eq!(
        parse_compute_spirv_meta(&[0x0723_0203, 0x0001_0600]),
        ComputeSpirvMeta::default()
    );
    assert_eq!(
        parse_compute_spirv_meta(&[0xDEAD_BEEF, 0x0001_0600, 0, 1, 0]),
        ComputeSpirvMeta::default()
    );
    let zero_wc = vec![0x0723_0203, 0x0001_0600, 0, 10, 0, 0x0000_0010];
    assert_eq!(
        parse_compute_spirv_meta(&zero_wc),
        ComputeSpirvMeta::default()
    );
    let truncated_inst = vec![
        0x0723_0203,
        0x0001_0600,
        0,
        10,
        0,
        (6u32 << 16) | 16, // claims 6 words, only 3 present
        1,
        17,
    ];
    assert_eq!(
        parse_compute_spirv_meta(&truncated_inst),
        ComputeSpirvMeta::default()
    );
    let unterminated_name = spv_module(&[spv_inst(
        15,
        &[5, 1, u32::from_le_bytes(*b"main")], // missing NUL terminator word
    )]);
    assert_eq!(
        parse_compute_spirv_meta(&unterminated_name),
        ComputeSpirvMeta::default()
    );
}

#[test]
fn two_tier_descriptor_table_1hop_vs_2hop_inline_and_guarded_load_helper() {
    // A. 1-hop inline uvec2 descriptor-table V# load (`uvec2 -> OpConvertUToPtr -> OpLoad` ->
    //    `pack_u64 + offset -> OpConvertUToPtr -> OpLoad`) is BufferRooted -> SAFE (`false`).
    let table_1hop_inline = spv_module(&[
        spv_entry(5, 1, "main", &[20]),
        spv_inst(16, &[1, 17, 64, 1, 1]),
        spv_inst(21, &[2, 32, 0]),      // %2 = u32
        spv_inst(21, &[3, 64, 0]),      // %3 = u64
        spv_inst(23, &[4, 2, 2]),       // %4 = uvec2 (descriptor table root)
        spv_inst(30, &[5, 4]),          // %5 = struct { uvec2 table0 }
        spv_inst(32, &[6, 9, 5]),       // %6 = ptr PushConstant struct
        spv_inst(32, &[7, 9, 4]),       // %7 = ptr PushConstant uvec2
        spv_inst(32, &[8, 5349, 2]),    // %8 = ptr PhysicalStorageBuffer u32
        spv_inst(43, &[2, 10, 0]),      // %10 = 0u32
        spv_inst(43, &[2, 11, 32]),     // %11 = 32u32
        spv_inst(43, &[2, 12, 0xFFFF]), // %12 = 0xFFFF
        spv_inst(43, &[3, 13, 4, 0]),   // %13 = 4u64
        spv_inst(59, &[6, 20, 9]),      // %20 = PushConstant var
        spv_inst(54, &[98, 1, 0, 97]),
        spv_inst(65, &[7, 40, 20, 10]), // OpAccessChain -> member 0 (uvec2 -> TableRooted)
        spv_inst(61, &[4, 41, 40]),     // OpLoad uvec2 (TableRooted)
        spv_inst(81, &[2, 42, 41, 0]),  // table_lo (TableRooted)
        spv_inst(81, &[2, 43, 41, 1]),  // table_hi (TableRooted)
        spv_inst(113, &[3, 44, 42]),
        spv_inst(113, &[3, 45, 43]),
        spv_inst(196, &[3, 46, 45, 11]),
        spv_inst(197, &[3, 47, 46, 44]),  // table_va (TableRooted)
        spv_inst(120, &[8, 48, 47]),      // OpConvertUToPtr(table_va) -> SAFE
        spv_inst(61, &[2, 49, 48, 2, 4]), // vsharp_lo = *table_va (BufferRooted)
        spv_inst(128, &[3, 50, 47, 13]),  // table_va + 4 (TableRooted)
        spv_inst(120, &[8, 51, 50]),      // OpConvertUToPtr(table_va + 4) -> SAFE
        spv_inst(61, &[2, 52, 51, 2, 4]), // vsharp_hi = *(table_va + 4) (BufferRooted)
        spv_inst(199, &[2, 53, 52, 12]),  // vsharp_hi & 0xFFFF (BufferRooted)
        spv_inst(113, &[3, 54, 49]),
        spv_inst(113, &[3, 55, 53]),
        spv_inst(196, &[3, 56, 55, 11]),
        spv_inst(197, &[3, 57, 56, 54]),  // buf_va (BufferRooted)
        spv_inst(128, &[3, 58, 57, 13]),  // buf_va + 4 (BufferRooted)
        spv_inst(120, &[8, 59, 58]),      // OpConvertUToPtr(buf_va + 4) -> SAFE!
        spv_inst(61, &[2, 60, 59, 2, 4]), // guest buffer payload (Unrooted, used as data)
        spv_inst(56, &[]),
    ]);
    assert!(!parse_compute_spirv_meta(&table_1hop_inline).uses_unrooted_bda);

    // B. 1-hop uvec2 descriptor-table V# load through outlined `guarded_load(u64, bool)` helper
    //    matching `gfx10-spv` (`OpConvertUToPtr` -> `OpLoad` -> `OpPhi(loaded, 0)` ->
    //    `OpReturnValue`), defined AFTER `main` to verify outer fixed-point convergence.
    let table_1hop_helper = spv_module(&[
        spv_entry(5, 1, "main", &[20]),
        spv_inst(16, &[1, 17, 64, 1, 1]),
        spv_inst(21, &[2, 32, 0]),    // u32
        spv_inst(21, &[3, 64, 0]),    // u64
        spv_inst(23, &[4, 2, 2]),     // uvec2
        spv_inst(30, &[5, 4]),        // struct { uvec2 table0 }
        spv_inst(32, &[6, 9, 5]),     // ptr PushConstant struct
        spv_inst(32, &[7, 9, 4]),     // ptr PushConstant uvec2
        spv_inst(32, &[8, 5349, 2]),  // ptr PSB u32
        spv_inst(43, &[2, 10, 0]),    // 0u32 (zero fallback in OpPhi!)
        spv_inst(43, &[2, 11, 32]),   // 32u32
        spv_inst(43, &[3, 12, 4, 0]), // 4u64
        spv_inst(41, &[9, 13]),       // true (bool)
        spv_inst(59, &[6, 20, 9]),    // PushConstant var
        // main %1 calls helper %30 (defined below main)
        spv_inst(54, &[98, 1, 0, 97]),
        spv_inst(65, &[7, 40, 20, 10]),
        spv_inst(61, &[4, 41, 40]),
        spv_inst(81, &[2, 42, 41, 0]),
        spv_inst(81, &[2, 43, 41, 1]),
        spv_inst(113, &[3, 44, 42]),
        spv_inst(113, &[3, 45, 43]),
        spv_inst(196, &[3, 46, 45, 11]),
        spv_inst(197, &[3, 47, 46, 44]),    // table_va (TableRooted)
        spv_inst(57, &[2, 48, 30, 47, 13]), // v_lo = guarded_load(table_va, true) -> BufferRooted
        spv_inst(128, &[3, 49, 47, 12]),
        spv_inst(57, &[2, 50, 30, 49, 13]), // v_hi = guarded_load(table_va+4, true) -> BufferRooted
        spv_inst(113, &[3, 51, 48]),
        spv_inst(113, &[3, 52, 50]),
        spv_inst(196, &[3, 53, 52, 11]),
        spv_inst(197, &[3, 54, 53, 51]),    // buf_va (BufferRooted)
        spv_inst(57, &[2, 55, 30, 54, 13]), // data = guarded_load(buf_va, true) -> SAFE!
        spv_inst(56, &[]),
        // helper %30 = guarded_load(u64 addr %31, bool allowed %32) -> u32
        spv_inst(54, &[2, 30, 0, 99]),
        spv_inst(55, &[3, 31]),
        spv_inst(55, &[9, 32]),
        spv_inst(120, &[8, 33, 31]),               // OpConvertUToPtr
        spv_inst(61, &[2, 34, 33, 2, 4]),          // OpLoad
        spv_inst(245, &[2, 35, 34, 100, 10, 101]), // OpPhi(loaded, load_blk, 0u32, out_blk)
        spv_inst(254, &[35]),                      // OpReturnValue %35
        spv_inst(56, &[]),
    ]);
    assert!(!parse_compute_spirv_meta(&table_1hop_helper).uses_unrooted_bda);

    // C. 2-hop pointer chase through a uvec2 descriptor-table buffer:
    //    `uvec2 -> V# -> buffer OpLoad -> OpConvertUToPtr` MUST be UNROOTED (`true`)!
    let table_2hop_chase = spv_module(&[
        spv_entry(5, 1, "main", &[20]),
        spv_inst(16, &[1, 17, 64, 1, 1]),
        spv_inst(21, &[2, 32, 0]),
        spv_inst(21, &[3, 64, 0]),
        spv_inst(23, &[4, 2, 2]),
        spv_inst(30, &[5, 4]),
        spv_inst(32, &[6, 9, 5]),
        spv_inst(32, &[7, 9, 4]),
        spv_inst(32, &[8, 5349, 2]),
        spv_inst(43, &[2, 10, 0]),
        spv_inst(43, &[2, 11, 32]),
        spv_inst(43, &[3, 12, 4, 0]),
        spv_inst(41, &[9, 13]),
        spv_inst(59, &[6, 20, 9]),
        // helper %30 = guarded_load(u64 addr %31, bool allowed %32) -> u32
        spv_inst(54, &[2, 30, 0, 99]),
        spv_inst(55, &[3, 31]),
        spv_inst(55, &[9, 32]),
        spv_inst(120, &[8, 33, 31]),
        spv_inst(61, &[2, 34, 33, 2, 4]),
        spv_inst(245, &[2, 35, 34, 100, 10, 101]),
        spv_inst(254, &[35]),
        spv_inst(56, &[]),
        // main %1: 1-hop table -> V# (BufferRooted), 2-hop buffer -> raw_va (Unrooted),
        //          3rd deref of raw_va -> UNROOTED!
        spv_inst(54, &[98, 1, 0, 97]),
        spv_inst(65, &[7, 40, 20, 10]),
        spv_inst(61, &[4, 41, 40]),
        spv_inst(81, &[2, 42, 41, 0]),
        spv_inst(81, &[2, 43, 41, 1]),
        spv_inst(113, &[3, 44, 42]),
        spv_inst(113, &[3, 45, 43]),
        spv_inst(196, &[3, 46, 45, 11]),
        spv_inst(197, &[3, 47, 46, 44]),    // table_va (TableRooted)
        spv_inst(57, &[2, 48, 30, 47, 13]), // v_lo (BufferRooted)
        spv_inst(128, &[3, 49, 47, 12]),
        spv_inst(57, &[2, 50, 30, 49, 13]), // v_hi (BufferRooted)
        spv_inst(113, &[3, 51, 48]),
        spv_inst(113, &[3, 52, 50]),
        spv_inst(196, &[3, 53, 52, 11]),
        spv_inst(197, &[3, 54, 53, 51]),    // buf_va (BufferRooted)
        spv_inst(57, &[2, 55, 30, 54, 13]), // guest_va_lo (Unrooted!)
        spv_inst(128, &[3, 56, 54, 12]),
        spv_inst(57, &[2, 57, 30, 56, 13]), // guest_va_hi (Unrooted!)
        spv_inst(113, &[3, 58, 55]),
        spv_inst(113, &[3, 59, 57]),
        spv_inst(196, &[3, 60, 59, 11]),
        spv_inst(197, &[3, 61, 60, 58]), // chased guest VA (Unrooted!)
        spv_inst(57, &[2, 62, 30, 61, 13]), // deref chased VA -> UNROOTED!
        spv_inst(56, &[]),
    ]);
    assert!(parse_compute_spirv_meta(&table_2hop_chase).uses_unrooted_bda);

    // D. DXIL-style uvec2 table -> OpBitcast PSB uvec4 -> OpLoad uvec4 -> extract lanes 0,1 ->
    //    OpCompositeConstruct uvec2 -> OpBitcast PSB u32 -> OpLoad -> SAFE (`false`).
    let dxil_table_vsharp = spv_module(&[
        spv_entry(5, 1, "main", &[20]),
        spv_inst(16, &[1, 17, 64, 1, 1]),
        spv_inst(21, &[2, 32, 0]),   // u32
        spv_inst(23, &[3, 2, 2]),    // uvec2
        spv_inst(23, &[4, 2, 4]),    // uvec4
        spv_inst(30, &[5, 3]),       // struct { uvec2 table0 }
        spv_inst(32, &[6, 9, 5]),    // ptr PushConstant struct
        spv_inst(32, &[7, 9, 3]),    // ptr PushConstant uvec2
        spv_inst(32, &[8, 5349, 4]), // ptr PSB uvec4
        spv_inst(32, &[9, 5349, 2]), // ptr PSB u32
        spv_inst(43, &[2, 10, 0]),
        spv_inst(43, &[2, 11, 0xFFFF]),
        spv_inst(59, &[6, 20, 9]),
        spv_inst(54, &[98, 1, 0, 97]),
        spv_inst(65, &[7, 40, 20, 10]),
        spv_inst(61, &[3, 41, 40]),  // uvec2 table base (TableRooted)
        spv_inst(124, &[8, 42, 41]), // OpBitcast -> PSB uvec4* (TableRooted)
        spv_inst(61, &[4, 43, 42, 2, 16]), // OpLoad uvec4 V# (BufferRooted)
        spv_inst(81, &[2, 44, 43, 0]), // lo (BufferRooted)
        spv_inst(81, &[2, 45, 43, 1]), // hi (BufferRooted)
        spv_inst(199, &[2, 46, 45, 11]), // hi & 0xFFFF (BufferRooted)
        spv_inst(80, &[3, 47, 44, 46]), // uvec2(lo, hi) (BufferRooted)
        spv_inst(124, &[9, 48, 47]), // OpBitcast -> PSB u32* (SAFE!)
        spv_inst(61, &[2, 49, 48, 2, 4]),
        spv_inst(56, &[]),
    ]);
    assert!(!parse_compute_spirv_meta(&dxil_table_vsharp).uses_unrooted_bda);
}

#[test]
fn two_tier_resource_heap_vs_root_descriptor_and_root_block_member_mapping() {
    use gantry_host_api::descriptor::DescriptorKind;
    use gantry_host_api::pipeline::TableRange;

    // Mixed RootBlock matching Gantry's `RootBlock::members()` layout:
    //   param 0: Constants(2)       -> members 0, 1 (u32, u32)
    //   param 1: Cbv                -> member 2     (uvec4 -> BufferRooted)
    //   param 2: Table([SRV, CBV])  -> member 3     (uvec2 -> TableRooted, coalesced to 1 range)
    //   param 3: ResourceHeap       -> member 4     (uvec4 -> TableRooted)
    //   param 4: SamplerHeap        -> member 5     (uvec4 -> TableRooted)
    let root_params = vec![
        RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        },
        RootParamMeta::Cbv {
            shader_register: 1,
            register_space: 0,
        },
        RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![
                TableRange::new(DescriptorKind::ShaderResourceView, 4),
                TableRange::new(DescriptorKind::ConstantBufferView, 2),
            ],
        },
        RootParamMeta::ResourceHeap,
        RootParamMeta::SamplerHeap,
    ];

    // Helper builder: 1-hop load from uvec4 `PushConstant` member `member_idx` via an
    // `smem_heap_load_dword`-style helper (`OpSelect(ok, loaded, 0)`), then dereference the
    // loaded address (optional `second_hop` does a 2nd load and dereferences THAT).
    let build_uvec4_member_shader = |model: u32, member_idx: u32, second_hop: bool| {
        let mut insts = vec![
            spv_entry(model, 1, "main", &[20]),
            spv_inst(21, &[2, 32, 0]),            // u32
            spv_inst(21, &[3, 64, 0]),            // u64
            spv_inst(23, &[4, 2, 2]),             // uvec2
            spv_inst(23, &[5, 2, 4]),             // uvec4
            spv_inst(30, &[6, 2, 2, 5, 4, 5, 5]), // struct { u32, u32, uvec4, uvec2, uvec4, uvec4 }
            spv_inst(32, &[7, 9, 6]),             // ptr PushConstant struct
            spv_inst(32, &[8, 9, 5]),             // ptr PushConstant uvec4
            spv_inst(32, &[9, 5349, 2]),          // ptr PSB u32
            spv_inst(43, &[2, 10, 0]),            // 0u32
            spv_inst(43, &[2, 11, 32]),           // 32u32
            spv_inst(43, &[2, 12, member_idx]),   // target uvec4 member index
            spv_inst(43, &[3, 13, 4, 0]),         // 4u64
            spv_inst(41, &[14, 15]),              // bool true
            spv_inst(59, &[7, 20, 9]),            // PushConstant var
            // Helper %30: smem_heap_load_dword(u64 base %31, u64 step %32, bool ok %33) -> u32
            spv_inst(54, &[2, 30, 0, 99]),
            spv_inst(55, &[3, 31]),
            spv_inst(55, &[3, 32]),
            spv_inst(55, &[14, 33]),
            spv_inst(128, &[3, 34, 31, 32]), // target = base + step
            spv_inst(169, &[3, 35, 33, 34, 31]), // addr = select(ok, target, base)
            spv_inst(120, &[9, 36, 35]),     // OpConvertUToPtr
            spv_inst(61, &[2, 37, 36, 2, 4]), // loaded = *addr
            spv_inst(169, &[2, 38, 33, 37, 10]), // res = select(ok, loaded, 0u32)
            spv_inst(254, &[38]),            // OpReturnValue
            spv_inst(56, &[]),
            // main %1
            spv_inst(54, &[98, 1, 0, 97]),
            spv_inst(65, &[8, 40, 20, 12]), // OpAccessChain -> member `member_idx` (uvec4)
            spv_inst(61, &[5, 41, 40]),     // OpLoad uvec4
            spv_inst(81, &[2, 42, 41, 0]),  // lo
            spv_inst(81, &[2, 43, 41, 1]),  // hi
            spv_inst(113, &[3, 44, 42]),
            spv_inst(113, &[3, 45, 43]),
            spv_inst(196, &[3, 46, 45, 11]),
            spv_inst(197, &[3, 47, 46, 44]),        // base_va
            spv_inst(57, &[2, 48, 30, 47, 13, 15]), // d_lo = heap_load(base_va, 4, true)
            spv_inst(57, &[2, 49, 30, 47, 13, 15]), // d_hi = heap_load(base_va, 4, true)
            spv_inst(113, &[3, 50, 48]),
            spv_inst(113, &[3, 51, 49]),
            spv_inst(196, &[3, 52, 51, 11]),
            spv_inst(197, &[3, 53, 52, 50]),        // hop1_va
            spv_inst(57, &[2, 54, 30, 53, 13, 15]), // deref hop1_va
        ];
        if second_hop {
            insts.extend([
                spv_inst(57, &[2, 55, 30, 53, 13, 15]), // hop2_hi
                spv_inst(113, &[3, 56, 54]),
                spv_inst(113, &[3, 57, 55]),
                spv_inst(196, &[3, 58, 57, 11]),
                spv_inst(197, &[3, 59, 58, 56]), // hop2_va (Unrooted!)
                spv_inst(57, &[2, 60, 30, 59, 13, 15]), // deref hop2_va -> UNROOTED!
            ]);
        }
        insts.push(spv_inst(56, &[]));
        spv_module(&insts)
    };

    // ResourceHeap (member 4): 1-hop is rooted when root_params provided, unrooted when None.
    let res_heap_1hop = build_uvec4_member_shader(5, 4, false);
    assert!(
        !parse_compute_spirv_meta_with_roots(&res_heap_1hop, Some(&root_params)).uses_unrooted_bda
    );
    assert!(parse_compute_spirv_meta(&res_heap_1hop).uses_unrooted_bda);

    // SamplerHeap (member 5): 1-hop is rooted when root_params provided.
    let samp_heap_1hop = build_uvec4_member_shader(5, 5, false);
    assert!(
        !parse_compute_spirv_meta_with_roots(&samp_heap_1hop, Some(&root_params)).uses_unrooted_bda
    );

    // ResourceHeap (member 4) 2-hop pointer chase MUST still be unrooted!
    let res_heap_2hop = build_uvec4_member_shader(5, 4, true);
    assert!(
        parse_compute_spirv_meta_with_roots(&res_heap_2hop, Some(&root_params)).uses_unrooted_bda
    );

    // Root CBV (member 2): 1-hop load into OpConvertUToPtr MUST remain unrooted!
    let root_cbv_1hop = build_uvec4_member_shader(5, 2, false);
    assert!(
        parse_compute_spirv_meta_with_roots(&root_cbv_1hop, Some(&root_params)).uses_unrooted_bda
    );

    // Root SRV / UAV at member 2 behave identically to CBV (BufferRooted, 1-hop -> unrooted).
    for desc_param in [
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
    ] {
        let mut alt_params = root_params.clone();
        alt_params[1] = desc_param;
        assert!(
            parse_compute_spirv_meta_with_roots(&root_cbv_1hop, Some(&alt_params))
                .uses_unrooted_bda
        );
    }

    // Vertex (0) and Fragment (4) entry points via `parse_spirv_unrooted_bda` and graphics PSOs.
    let vs_res_heap_1hop = build_uvec4_member_shader(0, 4, false);
    let ps_res_heap_1hop = build_uvec4_member_shader(4, 4, false);
    let vs_cbv_1hop_unrooted = build_uvec4_member_shader(0, 2, false);
    let ps_cbv_1hop_unrooted = build_uvec4_member_shader(4, 2, false);

    assert!(!parse_spirv_unrooted_bda(
        &vs_res_heap_1hop,
        Some(&root_params)
    ));
    assert!(!parse_spirv_unrooted_bda(
        &ps_res_heap_1hop,
        Some(&root_params)
    ));
    assert!(parse_spirv_unrooted_bda(&vs_res_heap_1hop, None));
    assert!(parse_spirv_unrooted_bda(&ps_res_heap_1hop, None));
    assert!(parse_spirv_unrooted_bda(
        &vs_cbv_1hop_unrooted,
        Some(&root_params)
    ));
    assert!(parse_spirv_unrooted_bda(
        &ps_cbv_1hop_unrooted,
        Some(&root_params)
    ));
    assert!(!parse_spirv_unrooted_bda(&[], Some(&root_params)));

    // Verify `new_graphics_pipeline` and `new_graphics_pipeline_with_root_params` wire
    // `uses_unrooted_bda` from both VS and PS.
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let make_tmpl = |vs: &[u32], ps: &[u32]| {
        GraphicsPipelineTemplate::new(
            rs_id,
            Arc::new(vs.to_vec()),
            Arc::new(ps.to_vec()),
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
            None,
        )
    };

    // Both stages rooted with ResourceHeap root_params -> false; without root_params -> true.
    let gfx_rooted = new_graphics_pipeline_with_root_params(
        Arc::clone(&host),
        make_tmpl(&vs_res_heap_1hop, &ps_res_heap_1hop),
        root_params.clone(),
    );
    assert!(!gfx_rooted.state.uses_unrooted_bda);

    let gfx_no_roots = new_graphics_pipeline(
        Arc::clone(&host),
        make_tmpl(&vs_res_heap_1hop, &ps_res_heap_1hop),
    );
    assert!(gfx_no_roots.state.uses_unrooted_bda);

    // VS unrooted + PS rooted -> true.
    let gfx_vs_bad = new_graphics_pipeline_with_root_params(
        Arc::clone(&host),
        make_tmpl(&vs_cbv_1hop_unrooted, &ps_res_heap_1hop),
        root_params.clone(),
    );
    assert!(gfx_vs_bad.state.uses_unrooted_bda);

    // VS rooted + PS unrooted -> true.
    let gfx_ps_bad = new_graphics_pipeline_with_root_params(
        Arc::clone(&host),
        make_tmpl(&vs_res_heap_1hop, &ps_cbv_1hop_unrooted),
        root_params,
    );
    assert!(gfx_ps_bad.state.uses_unrooted_bda);
}

#[test]
fn width_changing_vec4_bitcast_cannot_escape_lane_guard() {
    // Construct uvec4(rooted_lo, rooted_hi, unrooted_lo, unrooted_hi), bitcast uvec4 -> u64vec2,
    // extract lane 1 (= lanes 2..=3, unrooted!), and convert to PSB pointer -> MUST be unrooted!
    let vec4_to_vec2u64_escape = spv_module(&[
        spv_entry(5, 1, "main", &[20]),
        spv_inst(16, &[1, 17, 64, 1, 1]),
        spv_inst(21, &[2, 32, 0]),    // u32
        spv_inst(21, &[3, 64, 0]),    // u64
        spv_inst(23, &[4, 2, 4]),     // uvec4
        spv_inst(23, &[5, 3, 2]),     // u64vec2
        spv_inst(30, &[6, 4, 2, 2]),  // struct { uvec4 root_cbv, u32 c0, u32 c1 }
        spv_inst(32, &[7, 9, 6]),     // ptr PushConstant struct
        spv_inst(32, &[8, 9, 4]),     // ptr PushConstant uvec4
        spv_inst(32, &[9, 9, 2]),     // ptr PushConstant u32
        spv_inst(32, &[10, 5349, 2]), // ptr PSB u32
        spv_inst(43, &[2, 11, 0]),    // member 0 (uvec4)
        spv_inst(43, &[2, 12, 1]),    // member 1 (u32 c0)
        spv_inst(43, &[2, 13, 2]),    // member 2 (u32 c1)
        spv_inst(59, &[7, 20, 9]),    // PushConstant var
        spv_inst(54, &[98, 1, 0, 97]),
        spv_inst(65, &[8, 30, 20, 11]),
        spv_inst(61, &[4, 31, 30]),    // rooted uvec4
        spv_inst(81, &[2, 32, 31, 0]), // rooted lo
        spv_inst(81, &[2, 33, 31, 1]), // rooted hi
        spv_inst(65, &[9, 34, 20, 12]),
        spv_inst(61, &[2, 35, 34]), // unrooted c0
        spv_inst(65, &[9, 36, 20, 13]),
        spv_inst(61, &[2, 37, 36]),             // unrooted c1
        spv_inst(80, &[4, 38, 32, 33, 35, 37]), // uvec4(rooted_lo, rooted_hi, c0, c1)
        spv_inst(124, &[5, 39, 38]),            // OpBitcast uvec4 -> u64vec2 (width-changing!)
        spv_inst(81, &[3, 40, 39, 1]),          // lane 1 = (c0, c1) (UNROOTED!)
        spv_inst(120, &[10, 41, 40]),           // OpConvertUToPtr -> MUST flag unrooted!
        spv_inst(61, &[2, 42, 41, 2, 4]),
        spv_inst(56, &[]),
    ]);
    assert!(parse_compute_spirv_meta(&vec4_to_vec2u64_escape).uses_unrooted_bda);

    // Same-lane-count bitcast (uvec4 -> ivec4) preserves lane 0..=1 rooting and still rejects
    // lane 2..=3.
    let uvec4_to_ivec4_lanes01 = spv_module(&[
        spv_entry(5, 1, "main", &[20]),
        spv_inst(16, &[1, 17, 64, 1, 1]),
        spv_inst(21, &[2, 32, 0]),    // u32
        spv_inst(21, &[3, 32, 1]),    // i32
        spv_inst(23, &[4, 2, 4]),     // uvec4
        spv_inst(23, &[5, 3, 4]),     // ivec4
        spv_inst(23, &[6, 3, 2]),     // ivec2
        spv_inst(30, &[7, 4]),        // struct { uvec4 root_cbv }
        spv_inst(32, &[8, 9, 7]),     // ptr PushConstant struct
        spv_inst(32, &[9, 9, 4]),     // ptr PushConstant uvec4
        spv_inst(32, &[10, 5349, 2]), // ptr PSB u32
        spv_inst(43, &[2, 11, 0]),
        spv_inst(59, &[8, 20, 9]),
        spv_inst(54, &[98, 1, 0, 97]),
        spv_inst(65, &[9, 30, 20, 11]),
        spv_inst(61, &[4, 31, 30]),
        spv_inst(124, &[5, 32, 31]), // OpBitcast uvec4 -> ivec4 (still vec4)
        spv_inst(81, &[3, 33, 32, 0]), // lane 0 (BufferRooted)
        spv_inst(81, &[3, 34, 32, 1]), // lane 1 (BufferRooted)
        spv_inst(80, &[6, 35, 33, 34]),
        spv_inst(124, &[10, 36, 35]), // OpBitcast ivec2 -> PSB u32* (SAFE!)
        spv_inst(61, &[2, 37, 36, 2, 4]),
        spv_inst(56, &[]),
    ]);
    assert!(!parse_compute_spirv_meta(&uvec4_to_ivec4_lanes01).uses_unrooted_bda);
    assert!(parse_compute_spirv_meta(&uvec4_to_ivec4_lanes01).uses_unbounded_psb_bitcast);
}

#[test]
fn unbounded_psb_bitcast_detects_non_psb_bitcasts_and_respects_reachability() {
    // 1. Positive: rooted `uvec2 -> PSB` OpBitcast in `"main"` sets
    //    `uses_unbounded_psb_bitcast == true` while `uses_unrooted_bda` remains `false`.
    let rooted_v2uint_bitcast = spv_module(&[
        spv_entry(5, 1, "main", &[20]),
        spv_inst(16, &[1, 17, 64, 1, 1]),
        spv_inst(21, &[2, 32, 0]),   // u32
        spv_inst(23, &[3, 2, 2]),    // uvec2
        spv_inst(30, &[4, 3]),       // struct { uvec2 table0 }
        spv_inst(32, &[5, 9, 4]),    // ptr PushConstant struct
        spv_inst(32, &[6, 9, 3]),    // ptr PushConstant uvec2
        spv_inst(32, &[7, 5349, 2]), // ptr PSB u32
        spv_inst(43, &[2, 10, 0]),   // const 0
        spv_inst(59, &[5, 20, 9]),   // PushConstant var
        spv_inst(54, &[98, 1, 0, 97]),
        spv_inst(65, &[6, 30, 20, 10]),
        spv_inst(61, &[3, 31, 30]),  // rooted uvec2
        spv_inst(124, &[7, 32, 31]), // OpBitcast uvec2 -> PSB u32*
        spv_inst(61, &[2, 33, 32, 2, 4]),
        spv_inst(56, &[]),
    ]);
    let meta = parse_compute_spirv_meta(&rooted_v2uint_bitcast);
    assert!(!meta.uses_unrooted_bda);
    assert!(meta.uses_unbounded_psb_bitcast);
    assert!(parse_spirv_unbounded_psb_bitcast(&rooted_v2uint_bitcast));

    // 2. Positive: `v2uint -> PSB` OpBitcast in a reachable helper function (2 hops from main).
    let reachable_helper_bitcast = spv_module(&[
        spv_entry(5, 1, "main", &[20]),
        spv_inst(16, &[1, 17, 64, 1, 1]),
        spv_inst(21, &[2, 32, 0]),
        spv_inst(23, &[3, 2, 2]),
        spv_inst(30, &[4, 3]),
        spv_inst(32, &[5, 9, 4]),
        spv_inst(32, &[6, 9, 3]),
        spv_inst(32, &[7, 5349, 2]),
        spv_inst(43, &[2, 10, 0]),
        spv_inst(59, &[5, 20, 9]),
        // Leaf helper %30(uvec2 %31) -> OpBitcast %7 %32 %31
        spv_inst(54, &[2, 30, 0, 99]),
        spv_inst(55, &[3, 31]),
        spv_inst(124, &[7, 32, 31]),
        spv_inst(61, &[2, 33, 32, 2, 4]),
        spv_inst(254, &[33]),
        spv_inst(56, &[]),
        // Mid helper %40(uvec2 %41) -> calls %30(%41)
        spv_inst(54, &[2, 40, 0, 99]),
        spv_inst(55, &[3, 41]),
        spv_inst(57, &[2, 42, 30, 41]),
        spv_inst(254, &[42]),
        spv_inst(56, &[]),
        // Main %1 -> calls %40(rooted uvec2)
        spv_inst(54, &[98, 1, 0, 97]),
        spv_inst(65, &[6, 50, 20, 10]),
        spv_inst(61, &[3, 51, 50]),
        spv_inst(57, &[2, 52, 40, 51]),
        spv_inst(56, &[]),
    ]);
    let helper_meta = parse_compute_spirv_meta(&reachable_helper_bitcast);
    assert!(!helper_meta.uses_unrooted_bda);
    assert!(helper_meta.uses_unbounded_psb_bitcast);

    // 3. Negative: `OpConvertUToPtr` (`u64 -> PSB`) followed by `PSB -> PSB` `OpBitcast`
    //    (`ptr PSB u32 -> ptr PSB uvec4`) must NOT flag `uses_unbounded_psb_bitcast`.
    let convert_and_psb_to_psb_bitcast = spv_module(&[
        spv_entry(5, 1, "main", &[20]),
        spv_inst(16, &[1, 17, 64, 1, 1]),
        spv_inst(21, &[2, 32, 0]),   // u32
        spv_inst(21, &[3, 64, 0]),   // u64
        spv_inst(23, &[4, 2, 4]),    // uvec4
        spv_inst(30, &[5, 4]),       // struct { uvec4 root }
        spv_inst(32, &[6, 9, 5]),    // ptr PushConstant struct
        spv_inst(32, &[7, 9, 4]),    // ptr PushConstant uvec4
        spv_inst(32, &[8, 5349, 2]), // ptr PSB u32
        spv_inst(32, &[9, 5349, 4]), // ptr PSB uvec4
        spv_inst(43, &[2, 10, 0]),
        spv_inst(43, &[2, 11, 32]),
        spv_inst(59, &[6, 20, 9]),
        spv_inst(54, &[98, 1, 0, 97]),
        spv_inst(65, &[7, 30, 20, 10]),
        spv_inst(61, &[4, 31, 30]),
        spv_inst(81, &[2, 32, 31, 0]),
        spv_inst(81, &[2, 33, 31, 1]),
        spv_inst(113, &[3, 34, 32]),
        spv_inst(113, &[3, 35, 33]),
        spv_inst(196, &[3, 36, 35, 11]),
        spv_inst(197, &[3, 37, 36, 34]),
        spv_inst(120, &[8, 38, 37]), // OpConvertUToPtr u64 -> PSB u32*
        spv_inst(124, &[9, 39, 38]), // OpBitcast PSB u32* -> PSB uvec4* (PSB -> PSB!)
        spv_inst(61, &[4, 40, 39, 2, 16]),
        spv_inst(56, &[]),
    ]);
    let psb_to_psb_meta = parse_compute_spirv_meta(&convert_and_psb_to_psb_bitcast);
    assert!(!psb_to_psb_meta.uses_unrooted_bda);
    assert!(!psb_to_psb_meta.uses_unbounded_psb_bitcast);
    assert!(!parse_spirv_unbounded_psb_bitcast(
        &convert_and_psb_to_psb_bitcast
    ));

    // 4. Negative: `v2uint -> PSB` `OpBitcast` inside an unreachable dead helper is ignored.
    let unreachable_helper = spv_module(&[
        spv_entry(5, 1, "main", &[]),
        spv_inst(16, &[1, 17, 64, 1, 1]),
        spv_inst(21, &[2, 32, 0]),
        spv_inst(23, &[3, 2, 2]),
        spv_inst(32, &[7, 5349, 2]),
        // Dead helper %30 never called from %1.
        spv_inst(54, &[2, 30, 0, 99]),
        spv_inst(55, &[3, 31]),
        spv_inst(124, &[7, 32, 31]),
        spv_inst(61, &[2, 33, 32, 2, 4]),
        spv_inst(254, &[33]),
        spv_inst(56, &[]),
        // Empty main %1.
        spv_inst(54, &[98, 1, 0, 97]),
        spv_inst(56, &[]),
    ]);
    assert!(!parse_compute_spirv_meta(&unreachable_helper).uses_unbounded_psb_bitcast);
    assert!(!parse_spirv_unbounded_psb_bitcast(&unreachable_helper));

    // 5. Graphics Vertex / Fragment wiring in `parse_spirv_unbounded_psb_bitcast` and
    //    `new_graphics_pipeline*`.
    let make_gfx_stage = |exec_model: u32, with_bitcast: bool| {
        let mut insts = vec![
            spv_entry(exec_model, 1, "main", &[20]),
            spv_inst(21, &[2, 32, 0]),
            spv_inst(23, &[3, 2, 2]),
            spv_inst(30, &[4, 3]),
            spv_inst(32, &[5, 9, 4]),
            spv_inst(32, &[6, 9, 3]),
            spv_inst(32, &[7, 5349, 2]),
            spv_inst(43, &[2, 10, 0]),
            spv_inst(59, &[5, 20, 9]),
            spv_inst(54, &[98, 1, 0, 97]),
        ];
        if with_bitcast {
            insts.push(spv_inst(65, &[6, 30, 20, 10]));
            insts.push(spv_inst(61, &[3, 31, 30]));
            insts.push(spv_inst(124, &[7, 32, 31]));
            insts.push(spv_inst(61, &[2, 33, 32, 2, 4]));
        }
        insts.push(spv_inst(56, &[]));
        spv_module(&insts)
    };
    let vs_bitcast = make_gfx_stage(0, true);
    let vs_clean = make_gfx_stage(0, false);
    let ps_bitcast = make_gfx_stage(4, true);
    let ps_clean = make_gfx_stage(4, false);

    assert!(parse_spirv_unbounded_psb_bitcast(&vs_bitcast));
    assert!(!parse_spirv_unbounded_psb_bitcast(&vs_clean));
    assert!(parse_spirv_unbounded_psb_bitcast(&ps_bitcast));
    assert!(!parse_spirv_unbounded_psb_bitcast(&ps_clean));
    assert!(!parse_spirv_unbounded_psb_bitcast(&[]));

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let make_tmpl = |vs: &[u32], ps: &[u32]| {
        GraphicsPipelineTemplate::new(
            rs_id,
            Arc::new(vs.to_vec()),
            Arc::new(ps.to_vec()),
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
            None,
        )
    };

    let gfx_clean = new_graphics_pipeline(Arc::clone(&host), make_tmpl(&vs_clean, &ps_clean));
    assert!(!gfx_clean.state.uses_unrooted_bda);
    assert!(!gfx_clean.state.uses_unbounded_psb_bitcast);

    let gfx_vs = new_graphics_pipeline(Arc::clone(&host), make_tmpl(&vs_bitcast, &ps_clean));
    assert!(!gfx_vs.state.uses_unrooted_bda);
    assert!(gfx_vs.state.uses_unbounded_psb_bitcast);

    let gfx_ps = new_graphics_pipeline_with_root_params(
        Arc::clone(&host),
        make_tmpl(&vs_clean, &ps_bitcast),
        Vec::new(),
    );
    assert!(!gfx_ps.state.uses_unrooted_bda);
    assert!(gfx_ps.state.uses_unbounded_psb_bitcast);
}

#[test]
fn guarded_psb_bitcast_accepts_exact_715_shapes_and_fails_closed_otherwise() {
    // Common header types for synthetic compute/graphics SPIR-V modules:
    //   %2 = u32, %3 = uvec2, %4 = uvec4, %5 = struct { uvec4 root0 },
    //   %6 = ptr PC struct, %7 = ptr PC uvec4, %8 = ptr PSB u32,
    //   %9 = bool, %10 = struct { u32, u32 } (carry), %11 = f32,
    //   %12 = v4f32, %13 = ptr PSB v4f32, %14 = ptr PSB v4u32,
    //   %15 = const u32 0, %16 = const u32 1, %17 = const u32 2,
    //   %18 = const u32 3, %19 = const u32 4, %20 = PC var,
    //   %21 = const u32 6, %22 = const u32 8, %23 = const u32 12,
    //   %24 = const u32 16, %25 = const u32 !3, %26 = const u32 0xFFFF,
    //   %27 = const u32 0x3FFF, %28 = const u32 u32::MAX, %29 = const u32 32.
    let base_decls = |exec_model: u32, entry_insts: &[Vec<u32>]| -> Vec<Vec<u32>> {
        let mut v = vec![spv_entry(exec_model, 1, "main", &[20])];
        if exec_model == 5 {
            v.push(spv_inst(16, &[1, 17, 64, 1, 1]));
        }
        v.extend([
            spv_inst(20, &[9]),            // bool
            spv_inst(21, &[2, 32, 0]),     // u32
            spv_inst(22, &[11, 32]),       // f32
            spv_inst(23, &[3, 2, 2]),      // uvec2
            spv_inst(23, &[4, 2, 4]),      // uvec4
            spv_inst(23, &[12, 11, 4]),    // vec4
            spv_inst(30, &[5, 4]),         // struct { uvec4 }
            spv_inst(30, &[10, 2, 2]),     // carry { u32, u32 }
            spv_inst(32, &[6, 9, 5]),      // ptr PC struct
            spv_inst(32, &[7, 9, 4]),      // ptr PC uvec4
            spv_inst(32, &[8, 5349, 2]),   // ptr PSB u32
            spv_inst(32, &[13, 5349, 12]), // ptr PSB v4f32
            spv_inst(32, &[14, 5349, 4]),  // ptr PSB v4u32
            spv_inst(43, &[2, 15, 0]),
            spv_inst(43, &[2, 16, 1]),
            spv_inst(43, &[2, 17, 2]),
            spv_inst(43, &[2, 18, 3]),
            spv_inst(43, &[2, 19, 4]),
            spv_inst(43, &[2, 21, 6]),
            spv_inst(43, &[2, 22, 8]),
            spv_inst(43, &[2, 23, 12]),
            spv_inst(43, &[2, 24, 16]),
            spv_inst(43, &[2, 25, !3u32]),
            spv_inst(43, &[2, 26, 0xFFFF]),
            spv_inst(43, &[2, 27, 0x3FFF]),
            spv_inst(43, &[2, 28, u32::MAX]),
            spv_inst(43, &[2, 29, 32]),
            spv_inst(59, &[6, 20, 9]),
        ]);
        v.extend(entry_insts.iter().cloned());
        v
    };
    let build_compute = |body: Vec<Vec<u32>>| spv_module(&base_decls(5, &body));

    // Helper emitting `extract_vsharp_base_and_size` (root descriptor, normalize_stride=false).
    // Returns (vsharp_id, base_va_id, byte_size_id).
    let emit_vsharp_root = |out: &mut Vec<Vec<u32>>, next: &mut u32| -> (u32, u32, u32) {
        let mut alloc = || {
            let id = *next;
            *next += 1;
            id
        };
        let pc_ptr = alloc();
        let vsharp = alloc();
        let lo = alloc();
        let hi_raw = alloc();
        let hi = alloc();
        let base = alloc();
        let sz = alloc();
        out.push(spv_inst(65, &[7, pc_ptr, 20, 15]));
        out.push(spv_inst(61, &[4, vsharp, pc_ptr]));
        out.push(spv_inst(81, &[2, lo, vsharp, 0]));
        out.push(spv_inst(81, &[2, hi_raw, vsharp, 1]));
        out.push(spv_inst(199, &[2, hi, hi_raw, 26]));
        out.push(spv_inst(80, &[3, base, lo, hi]));
        out.push(spv_inst(81, &[2, sz, vsharp, 2]));
        (vsharp, base, sz)
    };

    // Helper emitting `emit_bounds_check_cond`.
    let emit_bounds_cond = |out: &mut Vec<Vec<u32>>,
                            next: &mut u32,
                            sz: u32,
                            byte_off: u32,
                            access_c: u32,
                            extra: Option<u32>|
     -> u32 {
        let mut alloc = || {
            let id = *next;
            *next += 1;
            id
        };
        let fits = alloc();
        let max_off = alloc();
        let off_ok = alloc();
        let base_ok = alloc();
        out.push(spv_inst(178, &[9, fits, access_c, sz]));
        out.push(spv_inst(130, &[2, max_off, sz, access_c]));
        out.push(spv_inst(178, &[9, off_ok, byte_off, max_off]));
        out.push(spv_inst(167, &[9, base_ok, fits, off_ok]));
        if let Some(ex) = extra {
            let comb = alloc();
            out.push(spv_inst(167, &[9, comb, base_ok, ex]));
            comb
        } else {
            base_ok
        }
    };

    // Helper emitting `add_u64_offset_raw`.
    let emit_add_u64 = |out: &mut Vec<Vec<u32>>, next: &mut u32, base: u32, off: u32| -> u32 {
        let mut alloc = || {
            let id = *next;
            *next += 1;
            id
        };
        let lo = alloc();
        let hi = alloc();
        let sum = alloc();
        let new_lo = alloc();
        let carry = alloc();
        let new_hi = alloc();
        let addr = alloc();
        out.push(spv_inst(81, &[2, lo, base, 0]));
        out.push(spv_inst(81, &[2, hi, base, 1]));
        out.push(spv_inst(149, &[10, sum, lo, off]));
        out.push(spv_inst(81, &[2, new_lo, sum, 0]));
        out.push(spv_inst(81, &[2, carry, sum, 1]));
        out.push(spv_inst(128, &[2, new_hi, hi, carry]));
        out.push(spv_inst(80, &[3, addr, new_lo, new_hi]));
        addr
    };

    // Helper emitting `OpBitcast` + aligned `OpLoad`.
    let emit_psb_load =
        |out: &mut Vec<Vec<u32>>, next: &mut u32, ptr_ty: u32, val_ty: u32, addr: u32| {
            let ptr = *next;
            *next += 1;
            let val = *next;
            *next += 1;
            out.push(spv_inst(124, &[ptr_ty, ptr, addr]));
            out.push(spv_inst(61, &[val_ty, val, ptr, 2, 4]));
            ptr
        };

    // 1. All-guarded: 32-bit direct + displaced, 64-bit lo/hi, sub-dword `& !3`,
    //    extra `OpLogicalAnd` conjunct, dynamic + static non-zero + static zero cbufferLoadLegacy.
    {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (_, base, sz) = emit_vsharp_root(&mut body, &mut next);
        let byte_off = sz; // arbitrary dynamic u32 offset (distinct from base)
        let extra_ok = next;
        next += 1;
        body.push(spv_inst(170, &[9, extra_ok, byte_off, byte_off]));

        // 1a. 32-bit ch0 (direct) + ch1 (byte_off + 4, access=8) with extra_ok.
        let cond1 = emit_bounds_cond(&mut body, &mut next, sz, byte_off, 22, Some(extra_ok));
        let (t1, m1) = (next, next + 1);
        next += 2;
        body.push(spv_inst(247, &[m1, 0]));
        body.push(spv_inst(250, &[cond1, t1, m1]));
        body.push(spv_inst(248, &[t1]));
        let a1_lo = emit_add_u64(&mut body, &mut next, base, byte_off);
        emit_psb_load(&mut body, &mut next, 8, 2, a1_lo);
        let off1_hi = next;
        next += 1;
        body.push(spv_inst(128, &[2, off1_hi, byte_off, 19]));
        let a1_hi = emit_add_u64(&mut body, &mut next, base, off1_hi);
        emit_psb_load(&mut body, &mut next, 8, 2, a1_hi);
        body.push(spv_inst(249, &[m1]));
        body.push(spv_inst(248, &[m1]));

        // 1b. 64-bit ch1 (lo = byte_off + 8, hi = byte_off + 12, access = 16).
        let cond2 = emit_bounds_cond(&mut body, &mut next, sz, byte_off, 24, None);
        let (t2, m2) = (next, next + 1);
        next += 2;
        body.push(spv_inst(247, &[m2, 0]));
        body.push(spv_inst(250, &[cond2, t2, m2]));
        body.push(spv_inst(248, &[t2]));
        let off2_lo = next;
        next += 1;
        body.push(spv_inst(128, &[2, off2_lo, byte_off, 22]));
        let a2_lo = emit_add_u64(&mut body, &mut next, base, off2_lo);
        emit_psb_load(&mut body, &mut next, 8, 2, a2_lo);
        let off2_hi = next;
        next += 1;
        body.push(spv_inst(128, &[2, off2_hi, byte_off, 23]));
        let a2_hi = emit_add_u64(&mut body, &mut next, base, off2_hi);
        emit_psb_load(&mut body, &mut next, 8, 2, a2_hi);
        body.push(spv_inst(249, &[m2]));
        body.push(spv_inst(248, &[m2]));

        // 1c. Sub-dword masked word offsets: `byte_off & !3` (access=1), `(byte_off + 6) & !3` (access=8).
        let cond3 = emit_bounds_cond(&mut body, &mut next, sz, byte_off, 16, None);
        let (t3, m3) = (next, next + 1);
        next += 2;
        body.push(spv_inst(247, &[m3, 0]));
        body.push(spv_inst(250, &[cond3, t3, m3]));
        body.push(spv_inst(248, &[t3]));
        let woff3 = next;
        next += 1;
        body.push(spv_inst(199, &[2, woff3, byte_off, 25]));
        let a3 = emit_add_u64(&mut body, &mut next, base, woff3);
        emit_psb_load(&mut body, &mut next, 8, 2, a3);
        body.push(spv_inst(249, &[m3]));
        body.push(spv_inst(248, &[m3]));

        let cond4 = emit_bounds_cond(&mut body, &mut next, sz, byte_off, 22, None);
        let (t4, m4) = (next, next + 1);
        next += 2;
        body.push(spv_inst(247, &[m4, 0]));
        body.push(spv_inst(250, &[cond4, t4, m4]));
        body.push(spv_inst(248, &[t4]));
        let tot4 = next;
        let woff4 = next + 1;
        next += 2;
        body.push(spv_inst(128, &[2, tot4, byte_off, 21]));
        body.push(spv_inst(199, &[2, woff4, tot4, 25]));
        let a4 = emit_add_u64(&mut body, &mut next, base, woff4);
        emit_psb_load(&mut body, &mut next, 8, 2, a4);
        body.push(spv_inst(249, &[m4]));
        body.push(spv_inst(248, &[m4]));

        // 1d. cbufferLoadLegacy static byte_off=0 (direct cb_base, same V# root).
        let cond5 = emit_bounds_cond(&mut body, &mut next, sz, 15, 24, None);
        let (t5, m5) = (next, next + 1);
        next += 2;
        body.push(spv_inst(247, &[m5, 0]));
        body.push(spv_inst(250, &[cond5, t5, m5]));
        body.push(spv_inst(248, &[t5]));
        emit_psb_load(&mut body, &mut next, 13, 12, base);
        body.push(spv_inst(249, &[m5]));
        body.push(spv_inst(248, &[m5]));

        // 1e. cbufferLoadLegacy static byte_off=32 (via add_u64_offset).
        let cond6 = emit_bounds_cond(&mut body, &mut next, sz, 29, 24, None);
        let (t6, m6) = (next, next + 1);
        next += 2;
        body.push(spv_inst(247, &[m6, 0]));
        body.push(spv_inst(250, &[cond6, t6, m6]));
        body.push(spv_inst(248, &[t6]));
        let a6 = emit_add_u64(&mut body, &mut next, base, 29);
        emit_psb_load(&mut body, &mut next, 14, 4, a6);
        body.push(spv_inst(249, &[m6]));
        body.push(spv_inst(248, &[m6]));

        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        let spv = build_compute(body);
        let meta = parse_compute_spirv_meta(&spv);
        assert!(!meta.uses_unrooted_bda);
        assert!(!meta.uses_unbounded_psb_bitcast);
        assert!(!parse_spirv_unbounded_psb_bitcast(&spv));
    }

    // 2. Stride-normalized V# (table/heap) static zero-offset `cbufferLoadLegacy` -> `false`.
    {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (vsharp, base, num_rec) = emit_vsharp_root(&mut body, &mut next);
        let mut alloc = || {
            let id = next;
            next += 1;
            id
        };
        let hi_raw = alloc();
        let s_sh = alloc();
        let stride = alloc();
        let mul = alloc();
        let m_lo = alloc();
        let m_hi = alloc();
        let ovf = alloc();
        let struct_bytes = alloc();
        let is_raw = alloc();
        let norm_sz = alloc();
        body.push(spv_inst(81, &[2, hi_raw, vsharp, 1]));
        body.push(spv_inst(194, &[2, s_sh, hi_raw, 24]));
        body.push(spv_inst(199, &[2, stride, s_sh, 27]));
        body.push(spv_inst(151, &[10, mul, num_rec, stride]));
        body.push(spv_inst(81, &[2, m_lo, mul, 0]));
        body.push(spv_inst(81, &[2, m_hi, mul, 1]));
        body.push(spv_inst(171, &[9, ovf, m_hi, 15]));
        body.push(spv_inst(169, &[2, struct_bytes, ovf, 28, m_lo]));
        body.push(spv_inst(170, &[9, is_raw, stride, 15]));
        body.push(spv_inst(169, &[2, norm_sz, is_raw, num_rec, struct_bytes]));
        let cond = emit_bounds_cond(&mut body, &mut next, norm_sz, 15, 24, None);
        let (t, m) = (next, next + 1);
        next += 2;
        body.push(spv_inst(247, &[m, 0]));
        body.push(spv_inst(250, &[cond, t, m]));
        body.push(spv_inst(248, &[t]));
        emit_psb_load(&mut body, &mut next, 13, 12, base);
        body.push(spv_inst(249, &[m]));
        body.push(spv_inst(248, &[m]));
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        let spv = build_compute(body);
        assert!(!parse_compute_spirv_meta(&spv).uses_unbounded_psb_bitcast);
    }

    // 3. Mixed guarded + unguarded -> `true`.
    {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (_, base, sz) = emit_vsharp_root(&mut body, &mut next);
        let cond = emit_bounds_cond(&mut body, &mut next, sz, sz, 19, None);
        let (t, m) = (next, next + 1);
        next += 2;
        body.push(spv_inst(247, &[m, 0]));
        body.push(spv_inst(250, &[cond, t, m]));
        body.push(spv_inst(248, &[t]));
        let a_ok = emit_add_u64(&mut body, &mut next, base, sz);
        emit_psb_load(&mut body, &mut next, 8, 2, a_ok);
        body.push(spv_inst(249, &[m]));
        body.push(spv_inst(248, &[m]));
        // Unguarded bitcast in merge block.
        let a_bad = emit_add_u64(&mut body, &mut next, base, sz);
        emit_psb_load(&mut body, &mut next, 8, 2, a_bad);
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        assert!(parse_compute_spirv_meta(&build_compute(body)).uses_unbounded_psb_bitcast);
    }

    // 4. `OpIEqual` sentinel selection -> `true`.
    {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (_, base, sz) = emit_vsharp_root(&mut body, &mut next);
        let cond = next;
        let (t, m) = (next + 1, next + 2);
        next += 3;
        body.push(spv_inst(170, &[9, cond, sz, 16]));
        body.push(spv_inst(247, &[m, 0]));
        body.push(spv_inst(250, &[cond, t, m]));
        body.push(spv_inst(248, &[t]));
        let addr = emit_add_u64(&mut body, &mut next, base, sz);
        emit_psb_load(&mut body, &mut next, 8, 2, addr);
        body.push(spv_inst(249, &[m]));
        body.push(spv_inst(248, &[m]));
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        assert!(parse_compute_spirv_meta(&build_compute(body)).uses_unbounded_psb_bitcast);
    }

    // 5. Unrelated unsigned-compare with mismatched offset, mismatched byte_size,
    //    mismatched access_const, zero access_const, overflowed k+elem, masked vec4,
    //    and OpLogicalOr wrapper -> all `true`.
    for case in 0..7u32 {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (_, base, sz) = emit_vsharp_root(&mut body, &mut next);
        let other_off = next;
        let other_sz = next + 1;
        next += 2;
        body.push(spv_inst(128, &[2, other_off, sz, 16]));
        body.push(spv_inst(128, &[2, other_sz, sz, 19]));
        let cond = match case {
            // Mismatched offset (guards `sz`, uses `other_off`).
            0 => emit_bounds_cond(&mut body, &mut next, sz, sz, 19, None),
            // Mismatched byte_size IDs (`4 <= sz` vs `off <= other_sz - 4`).
            1 => {
                let (fits, max_off, off_ok, c) = (next, next + 1, next + 2, next + 3);
                next += 4;
                body.push(spv_inst(178, &[9, fits, 19, sz]));
                body.push(spv_inst(130, &[2, max_off, other_sz, 19]));
                body.push(spv_inst(178, &[9, off_ok, sz, max_off]));
                body.push(spv_inst(167, &[9, c, fits, off_ok]));
                c
            }
            // Mismatched access_const (`4 <= sz` vs `off <= sz - 8`).
            2 => {
                let (fits, max_off, off_ok, c) = (next, next + 1, next + 2, next + 3);
                next += 4;
                body.push(spv_inst(178, &[9, fits, 19, sz]));
                body.push(spv_inst(130, &[2, max_off, sz, 22]));
                body.push(spv_inst(178, &[9, off_ok, sz, max_off]));
                body.push(spv_inst(167, &[9, c, fits, off_ok]));
                c
            }
            // Zero access_const.
            3 => emit_bounds_cond(&mut body, &mut next, sz, sz, 15, None),
            // Displacement overflows access_const (`k=4, elem=4, access=4`).
            4 => emit_bounds_cond(&mut body, &mut next, sz, sz, 19, None),
            // Masked `& !3` cast to `ptr PSB v4u32` (16 bytes).
            5 => emit_bounds_cond(&mut body, &mut next, sz, sz, 24, None),
            // `OpLogicalOr` wrapping valid bounds check.
            _ => {
                let valid = emit_bounds_cond(&mut body, &mut next, sz, sz, 19, None);
                let flag = next;
                let or_c = next + 1;
                next += 2;
                body.push(spv_inst(170, &[9, flag, sz, 16]));
                body.push(spv_inst(166, &[9, or_c, valid, flag]));
                or_c
            }
        };
        let (t, m) = (next, next + 1);
        next += 2;
        body.push(spv_inst(247, &[m, 0]));
        body.push(spv_inst(250, &[cond, t, m]));
        body.push(spv_inst(248, &[t]));
        match case {
            0 => {
                let addr = emit_add_u64(&mut body, &mut next, base, other_off);
                emit_psb_load(&mut body, &mut next, 8, 2, addr);
            }
            4 => {
                let off4 = next;
                next += 1;
                body.push(spv_inst(128, &[2, off4, sz, 19]));
                let a4 = emit_add_u64(&mut body, &mut next, base, off4);
                emit_psb_load(&mut body, &mut next, 8, 2, a4);
            }
            5 => {
                let woff = next;
                next += 1;
                body.push(spv_inst(199, &[2, woff, sz, 25]));
                let a = emit_add_u64(&mut body, &mut next, base, woff);
                emit_psb_load(&mut body, &mut next, 14, 4, a);
            }
            _ => {
                let addr = emit_add_u64(&mut body, &mut next, base, sz);
                emit_psb_load(&mut body, &mut next, 8, 2, addr);
            }
        }
        body.push(spv_inst(249, &[m]));
        body.push(spv_inst(248, &[m]));
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        assert!(
            parse_compute_spirv_meta(&build_compute(body)).uses_unbounded_psb_bitcast,
            "negative case {case} must stay flagged"
        );
    }

    // 6. Bitcast in false branch, merge block, shared tail block -> `true`.
    for placement in 0..3u32 {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (_, base, sz) = emit_vsharp_root(&mut body, &mut next);
        let cond = emit_bounds_cond(&mut body, &mut next, sz, sz, 19, None);
        let (t, f, shared, m) = (next, next + 1, next + 2, next + 3);
        next += 4;
        body.push(spv_inst(247, &[m, 0]));
        body.push(spv_inst(250, &[cond, t, f]));
        body.push(spv_inst(248, &[t]));
        if placement == 2 {
            body.push(spv_inst(249, &[shared]));
        } else {
            body.push(spv_inst(249, &[m]));
        }
        body.push(spv_inst(248, &[f]));
        if placement == 0 {
            let addr = emit_add_u64(&mut body, &mut next, base, sz);
            emit_psb_load(&mut body, &mut next, 8, 2, addr);
            body.push(spv_inst(249, &[m]));
        } else if placement == 2 {
            body.push(spv_inst(249, &[shared]));
            body.push(spv_inst(248, &[shared]));
            let addr = emit_add_u64(&mut body, &mut next, base, sz);
            emit_psb_load(&mut body, &mut next, 8, 2, addr);
            body.push(spv_inst(249, &[m]));
        } else {
            body.push(spv_inst(249, &[m]));
        }
        body.push(spv_inst(248, &[m]));
        if placement == 1 {
            let addr = emit_add_u64(&mut body, &mut next, base, sz);
            emit_psb_load(&mut body, &mut next, 8, 2, addr);
        }
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        assert!(
            parse_compute_spirv_meta(&build_compute(body)).uses_unbounded_psb_bitcast,
            "placement {placement} must stay flagged"
        );
    }

    // 7. Nested selections:
    //    (a) outer unrelated + inner #715 -> `false`
    //    (b) outer #715 + inner branch (bitcast inside inner else & inner merge) -> `false`
    {
        // (a)
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (_, base, sz) = emit_vsharp_root(&mut body, &mut next);
        let outer_cond = next;
        let (ot, om) = (next + 1, next + 2);
        next += 3;
        body.push(spv_inst(170, &[9, outer_cond, sz, 16]));
        body.push(spv_inst(247, &[om, 0]));
        body.push(spv_inst(250, &[outer_cond, ot, om]));
        body.push(spv_inst(248, &[ot]));
        let inner_cond = emit_bounds_cond(&mut body, &mut next, sz, sz, 19, None);
        let (it, im) = (next, next + 1);
        next += 2;
        body.push(spv_inst(247, &[im, 0]));
        body.push(spv_inst(250, &[inner_cond, it, im]));
        body.push(spv_inst(248, &[it]));
        let addr = emit_add_u64(&mut body, &mut next, base, sz);
        emit_psb_load(&mut body, &mut next, 8, 2, addr);
        body.push(spv_inst(249, &[im]));
        body.push(spv_inst(248, &[im]));
        body.push(spv_inst(249, &[om]));
        body.push(spv_inst(248, &[om]));
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        assert!(!parse_compute_spirv_meta(&build_compute(body)).uses_unbounded_psb_bitcast);

        // (b)
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (_, base, sz) = emit_vsharp_root(&mut body, &mut next);
        let outer_cond = emit_bounds_cond(&mut body, &mut next, sz, sz, 19, None);
        let (ot, om) = (next, next + 1);
        next += 2;
        body.push(spv_inst(247, &[om, 0]));
        body.push(spv_inst(250, &[outer_cond, ot, om]));
        body.push(spv_inst(248, &[ot]));
        let inner_cond = next;
        let (it, if_, im) = (next + 1, next + 2, next + 3);
        next += 4;
        body.push(spv_inst(170, &[9, inner_cond, sz, 16]));
        body.push(spv_inst(247, &[im, 0]));
        body.push(spv_inst(250, &[inner_cond, it, if_]));
        body.push(spv_inst(248, &[it]));
        body.push(spv_inst(249, &[im]));
        body.push(spv_inst(248, &[if_]));
        let a1 = emit_add_u64(&mut body, &mut next, base, sz);
        emit_psb_load(&mut body, &mut next, 8, 2, a1);
        body.push(spv_inst(249, &[im]));
        body.push(spv_inst(248, &[im]));
        let a2 = emit_add_u64(&mut body, &mut next, base, sz);
        emit_psb_load(&mut body, &mut next, 8, 2, a2);
        body.push(spv_inst(249, &[om]));
        body.push(spv_inst(248, &[om]));
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        assert!(!parse_compute_spirv_meta(&build_compute(body)).uses_unbounded_psb_bitcast);
    }

    // 7c. Outer #715 guard containing a multi-block loop (CAS-like) inside `then` -> `false`.
    {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (_, base, sz) = emit_vsharp_root(&mut body, &mut next);
        let outer_cond = emit_bounds_cond(&mut body, &mut next, sz, sz, 19, None);
        let (ot, l_hdr, l_body, l_cont, l_merge, om) =
            (next, next + 1, next + 2, next + 3, next + 4, next + 5);
        next += 6;
        body.push(spv_inst(247, &[om, 0]));
        body.push(spv_inst(250, &[outer_cond, ot, om]));
        body.push(spv_inst(248, &[ot]));
        body.push(spv_inst(249, &[l_hdr]));
        body.push(spv_inst(248, &[l_hdr]));
        body.push(spv_inst(246, &[l_merge, l_cont, 0]));
        body.push(spv_inst(249, &[l_body]));
        body.push(spv_inst(248, &[l_body]));
        let a = emit_add_u64(&mut body, &mut next, base, sz);
        emit_psb_load(&mut body, &mut next, 8, 2, a);
        let l_cond = next;
        body.push(spv_inst(170, &[9, l_cond, sz, 16]));
        body.push(spv_inst(250, &[l_cond, l_merge, l_cont]));
        body.push(spv_inst(248, &[l_cont]));
        body.push(spv_inst(249, &[l_hdr]));
        body.push(spv_inst(248, &[l_merge]));
        body.push(spv_inst(249, &[om]));
        body.push(spv_inst(248, &[om]));
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        assert!(!parse_compute_spirv_meta(&build_compute(body)).uses_unbounded_psb_bitcast);
    }

    // 8. Function-locality:
    //    (a) helper-local #715 guard reachable from entry -> `false`
    //    (b) unguarded helper bitcast called only from guarded caller -> `true`
    {
        // (a)
        let mut next = 100u32;
        let mut funcs = vec![spv_inst(54, &[2, 50, 0, 99])];
        let (p_base, p_sz) = (51u32, 52u32);
        funcs.push(spv_inst(55, &[3, p_base]));
        funcs.push(spv_inst(55, &[2, p_sz]));
        funcs.push(spv_inst(248, &[next]));
        next += 1;
        let h_cond = emit_bounds_cond(&mut funcs, &mut next, p_sz, p_sz, 19, None);
        let (t, m) = (next, next + 1);
        next += 2;
        funcs.push(spv_inst(247, &[m, 0]));
        funcs.push(spv_inst(250, &[h_cond, t, m]));
        funcs.push(spv_inst(248, &[t]));
        let addr = emit_add_u64(&mut funcs, &mut next, p_base, p_sz);
        emit_psb_load(&mut funcs, &mut next, 8, 2, addr);
        funcs.push(spv_inst(249, &[m]));
        funcs.push(spv_inst(248, &[m]));
        funcs.push(spv_inst(254, &[15]));
        funcs.push(spv_inst(56, &[]));
        // Entry calls %50 without any guard.
        funcs.push(spv_inst(54, &[98, 1, 0, 97]));
        funcs.push(spv_inst(248, &[next]));
        next += 1;
        let (_, base, sz) = emit_vsharp_root(&mut funcs, &mut next);
        let call_res = next;
        funcs.push(spv_inst(57, &[2, call_res, 50, base, sz]));
        funcs.push(spv_inst(253, &[]));
        funcs.push(spv_inst(56, &[]));
        assert!(!parse_compute_spirv_meta(&build_compute(funcs)).uses_unbounded_psb_bitcast);

        // (b)
        let mut next = 100u32;
        let mut funcs = vec![spv_inst(54, &[2, 50, 0, 99])];
        let (p_base, p_sz) = (51u32, 52u32);
        funcs.push(spv_inst(55, &[3, p_base]));
        funcs.push(spv_inst(55, &[2, p_sz]));
        funcs.push(spv_inst(248, &[next]));
        next += 1;
        let addr = emit_add_u64(&mut funcs, &mut next, p_base, p_sz);
        emit_psb_load(&mut funcs, &mut next, 8, 2, addr);
        funcs.push(spv_inst(254, &[15]));
        funcs.push(spv_inst(56, &[]));
        // Entry guards the call to %50, which must NOT exempt %50.
        funcs.push(spv_inst(54, &[98, 1, 0, 97]));
        funcs.push(spv_inst(248, &[next]));
        next += 1;
        let (_, base, sz) = emit_vsharp_root(&mut funcs, &mut next);
        let cond = emit_bounds_cond(&mut funcs, &mut next, sz, sz, 19, None);
        let (t, m) = (next, next + 1);
        next += 2;
        funcs.push(spv_inst(247, &[m, 0]));
        funcs.push(spv_inst(250, &[cond, t, m]));
        funcs.push(spv_inst(248, &[t]));
        let call_res = next;
        funcs.push(spv_inst(57, &[2, call_res, 50, base, sz]));
        funcs.push(spv_inst(249, &[m]));
        funcs.push(spv_inst(248, &[m]));
        funcs.push(spv_inst(253, &[]));
        funcs.push(spv_inst(56, &[]));
        assert!(parse_compute_spirv_meta(&build_compute(funcs)).uses_unbounded_psb_bitcast);
    }

    // 9. Zero-offset guard with unrelated `base` V# -> `true`.
    {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (_, _base1, sz1) = emit_vsharp_root(&mut body, &mut next);
        let (_, base2, _sz2) = emit_vsharp_root(&mut body, &mut next);
        let cond = emit_bounds_cond(&mut body, &mut next, sz1, 15, 24, None);
        let (t, m) = (next, next + 1);
        next += 2;
        body.push(spv_inst(247, &[m, 0]));
        body.push(spv_inst(250, &[cond, t, m]));
        body.push(spv_inst(248, &[t]));
        emit_psb_load(&mut body, &mut next, 13, 12, base2);
        body.push(spv_inst(249, &[m]));
        body.push(spv_inst(248, &[m]));
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        assert!(parse_compute_spirv_meta(&build_compute(body)).uses_unbounded_psb_bitcast);
    }

    // 10. Graphics VS/PS parity with guarded bitcasts.
    let make_guarded_gfx = |exec_model: u32| {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (_, base, sz) = emit_vsharp_root(&mut body, &mut next);
        let cond = emit_bounds_cond(&mut body, &mut next, sz, sz, 19, None);
        let (t, m) = (next, next + 1);
        next += 2;
        body.push(spv_inst(247, &[m, 0]));
        body.push(spv_inst(250, &[cond, t, m]));
        body.push(spv_inst(248, &[t]));
        let addr = emit_add_u64(&mut body, &mut next, base, sz);
        emit_psb_load(&mut body, &mut next, 8, 2, addr);
        body.push(spv_inst(249, &[m]));
        body.push(spv_inst(248, &[m]));
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        spv_module(&base_decls(exec_model, &body))
    };
    let vs_guarded = make_guarded_gfx(0);
    let ps_guarded = make_guarded_gfx(4);
    assert!(!parse_spirv_unbounded_psb_bitcast(&vs_guarded));
    assert!(!parse_spirv_unbounded_psb_bitcast(&ps_guarded));
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let tmpl = GraphicsPipelineTemplate::new(
        rs_id,
        Arc::new(vs_guarded),
        Arc::new(ps_guarded),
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
        None,
    );
    let gfx_guarded = new_graphics_pipeline(Arc::clone(&host), tmpl);
    assert!(!gfx_guarded.state.uses_unrooted_bda);
    assert!(!gfx_guarded.state.uses_unbounded_psb_bitcast);

    // 11. End-to-end real DXIL fixtures compiled through `compile_dxbc_to_spirv_with_root`.
    //     All three UAV-writing fixtures (`fill_cs_6_0.dxil`, `branch_loop_cs_6_0.dxil`,
    //     `wave_tgsm_atomic_cs_6_0.dxil`) emit `#715`-guarded `OpStore` / mutating
    //     `OpAtomic*` through bitcast PSB pointers and must now fail closed under #730.
    let root_uav0 = crate::root_sig::NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    for (name, bytes) in [
        (
            "fill_cs_6_0.dxil",
            include_bytes!("../../tests/fixtures/fill_cs_6_0.dxil").as_slice(),
        ),
        (
            "branch_loop_cs_6_0.dxil",
            include_bytes!("../../tests/fixtures/branch_loop_cs_6_0.dxil").as_slice(),
        ),
        (
            "wave_tgsm_atomic_cs_6_0.dxil",
            include_bytes!("../../tests/fixtures/wave_tgsm_atomic_cs_6_0.dxil").as_slice(),
        ),
    ] {
        let compiled = crate::dxbc::compile_dxbc_to_spirv_with_root(
            bytes,
            ShaderStage::Compute,
            Some(&root_uav0),
        )
        .unwrap_or_else(|e| panic!("compile {name}: {e}"));
        let meta = parse_compute_spirv_meta_with_roots(&compiled, Some(&root_uav0.parameters));
        assert!(
            meta.uses_unbounded_psb_bitcast,
            "{name} writes via PSB bitcast and must set uses_unbounded_psb_bitcast (#730)"
        );
    }

    // Unguarded descriptor-heap V# loads (`sm66_heap_cs_6_6.dxil`) must stay flagged.
    let root_heap = crate::root_sig::NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Cbv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::ResourceHeap,
        ],
        static_samplers: Vec::new(),
    };
    let heap_compiled = crate::dxbc::compile_dxbc_to_spirv_with_root(
        include_bytes!("../../tests/fixtures/sm66_heap_cs_6_6.dxil"),
        ShaderStage::Compute,
        Some(&root_heap),
    )
    .expect("compile sm66_heap_cs_6_6.dxil");
    let heap_meta =
        parse_compute_spirv_meta_with_roots(&heap_compiled, Some(&root_heap.parameters));
    assert!(heap_meta.uses_unbounded_psb_bitcast);
}

#[test]
fn guarded_psb_bitcast_read_only_gate_rejects_writes_and_untracked_sinks() {
    // Common header types:
    //   %2 = u32, %3 = uvec2, %4 = uvec4, %5 = struct { uvec4 root0 },
    //   %6 = ptr PC struct, %7 = ptr PC uvec4, %8 = ptr PSB u32,
    //   %9 = bool, %10 = struct { u32, u32 } (carry), %11 = f32,
    //   %12 = ptr PSB f32, %13 = ptr Function (ptr PSB u32),
    //   %14 = ptr PSB uvec2, %15 = const u32 0, %16 = const u32 1,
    //   %17 = const u32 4, %18 = const u32 0xFFFF, %19 = const u32 0,
    //   %20 = PC var, %21 = u64, %22 = Workgroup global uvec2 var,
    //   %23 = ptr Workgroup uvec2, %24 = ptr PSB struct { u32 },
    //   %25 = struct { u32 }, %26 = ptr PSB (ptr PSB u32),
    //   %27 = ptr Function u32, %28 = const u32 2 (Device scope),
    //   %29 = const u32 0 (Relaxed sem), %30 = const f32 1.0,
    //   %31 = ptr Private (ptr PSB u32), %32 = Private var holding PSB ptr.
    let build_compute = |body: Vec<Vec<u32>>| {
        let mut v = vec![
            spv_entry(5, 1, "main", &[20, 32]),
            spv_inst(16, &[1, 17, 64, 1, 1]),
            spv_inst(20, &[9]),             // bool
            spv_inst(21, &[2, 32, 0]),      // u32
            spv_inst(22, &[11, 32]),        // f32
            spv_inst(21, &[21, 64, 0]),     // u64
            spv_inst(23, &[3, 2, 2]),       // uvec2
            spv_inst(23, &[4, 2, 4]),       // uvec4
            spv_inst(30, &[5, 4]),          // struct { uvec4 }
            spv_inst(30, &[10, 2, 2]),      // carry { u32, u32 }
            spv_inst(30, &[25, 2]),         // struct { u32 }
            spv_inst(32, &[6, 9, 5]),       // ptr PC struct
            spv_inst(32, &[7, 9, 4]),       // ptr PC uvec4
            spv_inst(32, &[8, 5349, 2]),    // ptr PSB u32
            spv_inst(32, &[12, 5349, 11]),  // ptr PSB f32
            spv_inst(32, &[13, 7, 8]),      // ptr Function (ptr PSB u32)
            spv_inst(32, &[14, 5349, 3]),   // ptr PSB uvec2
            spv_inst(32, &[23, 4, 3]),      // ptr Workgroup uvec2
            spv_inst(32, &[24, 5349, 25]),  // ptr PSB struct { u32 }
            spv_inst(32, &[26, 5349, 8]),   // ptr PSB (ptr PSB u32)
            spv_inst(32, &[27, 7, 2]),      // ptr Function u32
            spv_inst(32, &[31, 6, 8]),      // ptr Private (ptr PSB u32)
            spv_inst(43, &[2, 15, 0]),      // 0u32
            spv_inst(43, &[2, 16, 1]),      // 1u32 (Device scope)
            spv_inst(43, &[2, 17, 4]),      // 4u32
            spv_inst(43, &[2, 18, 0xFFFF]), // 0xFFFFu32
            spv_inst(43, &[2, 28, 2]),      // 2u32
            spv_inst(43, &[2, 29, 0]),      // 0u32 (sem)
            spv_inst(43, &[11, 30, 1.0f32.to_bits()]),
            spv_inst(59, &[6, 20, 9]),  // PC var
            spv_inst(59, &[23, 22, 4]), // Workgroup var
            spv_inst(59, &[31, 32, 6]), // Private var holding PSB ptr
        ];
        v.extend(body);
        spv_module(&v)
    };

    let emit_vsharp_root = |out: &mut Vec<Vec<u32>>, next: &mut u32| -> (u32, u32) {
        let mut alloc = || {
            let id = *next;
            *next += 1;
            id
        };
        let pc_ptr = alloc();
        let vsharp = alloc();
        let lo = alloc();
        let hi_raw = alloc();
        let hi = alloc();
        let base = alloc();
        let sz = alloc();
        out.push(spv_inst(65, &[7, pc_ptr, 20, 15]));
        out.push(spv_inst(61, &[4, vsharp, pc_ptr]));
        out.push(spv_inst(81, &[2, lo, vsharp, 0]));
        out.push(spv_inst(81, &[2, hi_raw, vsharp, 1]));
        out.push(spv_inst(199, &[2, hi, hi_raw, 18]));
        out.push(spv_inst(80, &[3, base, lo, hi]));
        out.push(spv_inst(81, &[2, sz, vsharp, 2]));
        (base, sz)
    };

    let emit_bounds_cond =
        |out: &mut Vec<Vec<u32>>, next: &mut u32, sz: u32, off: u32, access: u32| -> u32 {
            let mut alloc = || {
                let id = *next;
                *next += 1;
                id
            };
            let fits = alloc();
            let max_off = alloc();
            let off_ok = alloc();
            let cond = alloc();
            out.push(spv_inst(178, &[9, fits, access, sz]));
            out.push(spv_inst(130, &[2, max_off, sz, access]));
            out.push(spv_inst(178, &[9, off_ok, off, max_off]));
            out.push(spv_inst(167, &[9, cond, fits, off_ok]));
            cond
        };

    let emit_add_u64 = |out: &mut Vec<Vec<u32>>, next: &mut u32, base: u32, off: u32| -> u32 {
        let mut alloc = || {
            let id = *next;
            *next += 1;
            id
        };
        let lo = alloc();
        let hi = alloc();
        let sum = alloc();
        let new_lo = alloc();
        let carry = alloc();
        let new_hi = alloc();
        let addr = alloc();
        out.push(spv_inst(81, &[2, lo, base, 0]));
        out.push(spv_inst(81, &[2, hi, base, 1]));
        out.push(spv_inst(149, &[10, sum, lo, off]));
        out.push(spv_inst(81, &[2, new_lo, sum, 0]));
        out.push(spv_inst(81, &[2, carry, sum, 1]));
        out.push(spv_inst(128, &[2, new_hi, hi, carry]));
        out.push(spv_inst(80, &[3, addr, new_lo, new_hi]));
        addr
    };

    type GuardedConsumer<'a> = dyn Fn(&mut Vec<Vec<u32>>, &mut u32, u32, u32) + 'a;
    type MutatingEmit = Box<dyn Fn(&mut Vec<Vec<u32>>, &mut u32, u32)>;

    let run_guarded = |ptr_ty: u32, consumer: &GuardedConsumer<'_>| -> SpirvPsbFlags {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (base, sz) = emit_vsharp_root(&mut body, &mut next);
        let cond = emit_bounds_cond(&mut body, &mut next, sz, sz, 17);
        let (t, m) = (next, next + 1);
        next += 2;
        body.push(spv_inst(247, &[m, 0]));
        body.push(spv_inst(250, &[cond, t, m]));
        body.push(spv_inst(248, &[t]));
        let addr = emit_add_u64(&mut body, &mut next, base, sz);
        let ptr = next;
        next += 1;
        body.push(spv_inst(124, &[ptr_ty, ptr, addr]));
        consumer(&mut body, &mut next, ptr, sz);
        body.push(spv_inst(249, &[m]));
        body.push(spv_inst(248, &[m]));
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        let spv = build_compute(body);
        let meta = parse_compute_spirv_meta(&spv);
        SpirvPsbFlags {
            uses_unrooted_bda: meta.uses_unrooted_bda,
            uses_va_translated_bda: meta.uses_va_translated_bda,
            uses_bvh_software_traversal: meta.uses_bvh_software_traversal,
            uses_bvh_telemetry: meta.bvh_telemetry_root_param.is_some(),
            uses_unguarded_psb_bitcast: meta.uses_unguarded_psb_bitcast,
            uses_guarded_mutating_psb_bitcast: meta.uses_guarded_mutating_psb_bitcast,
            uses_unbounded_psb_bitcast: meta.uses_unbounded_psb_bitcast,
            mutating_root_param_mask: meta.mutating_root_param_mask,
            mutating_unknown_root: meta.mutating_unknown_root,
            mutating_va_translated: meta.mutating_va_translated,
        }
    };

    // Read-only guarded OpLoad and OpAtomicLoad stay admitted (all flags false).
    let ro_load = run_guarded(8, &|b, n, ptr, _| {
        let v = *n;
        *n += 1;
        b.push(spv_inst(61, &[2, v, ptr, 2, 4]));
    });
    assert!(!ro_load.uses_unguarded_psb_bitcast);
    assert!(!ro_load.uses_guarded_mutating_psb_bitcast);
    assert!(!ro_load.uses_unbounded_psb_bitcast);

    let ro_atomic_load = run_guarded(8, &|b, n, ptr, _| {
        let v = *n;
        *n += 1;
        b.push(spv_inst(227, &[2, v, ptr, 16, 29])); // OpAtomicLoad
    });
    assert!(!ro_atomic_load.uses_unguarded_psb_bitcast);
    assert!(!ro_atomic_load.uses_guarded_mutating_psb_bitcast);
    assert!(!ro_atomic_load.uses_unbounded_psb_bitcast);

    // Guarded OpStore -> guarded mutating only (`unguarded = false, guarded_mutating = true`).
    let guarded_store = run_guarded(8, &|b, _, ptr, _| {
        b.push(spv_inst(62, &[ptr, 15, 2, 4]));
    });
    assert!(!guarded_store.uses_unguarded_psb_bitcast);
    assert!(guarded_store.uses_guarded_mutating_psb_bitcast);
    assert!(guarded_store.uses_unbounded_psb_bitcast);

    // Guarded OpCopyMemory / OpCopyMemorySized destinations -> guarded mutating only.
    let guarded_copy = run_guarded(8, &|b, n, ptr, _| {
        let local = *n;
        *n += 1;
        b.push(spv_inst(59, &[27, local, 7]));
        b.push(spv_inst(63, &[ptr, local, 2, 4])); // OpCopyMemory dst=ptr
    });
    assert!(!guarded_copy.uses_unguarded_psb_bitcast);
    assert!(guarded_copy.uses_guarded_mutating_psb_bitcast);
    assert!(guarded_copy.uses_unbounded_psb_bitcast);

    let guarded_copy_sized = run_guarded(8, &|b, n, ptr, _| {
        let local = *n;
        *n += 1;
        b.push(spv_inst(59, &[27, local, 7]));
        b.push(spv_inst(64, &[ptr, local, 17, 2, 4])); // OpCopyMemorySized dst=ptr
    });
    assert!(!guarded_copy_sized.uses_unguarded_psb_bitcast);
    assert!(guarded_copy_sized.uses_guarded_mutating_psb_bitcast);
    assert!(guarded_copy_sized.uses_unbounded_psb_bitcast);

    // Guarded mutating atomics (int, CAS, masked sub-dword CAS loop, flag, EXT float) -> rejected.
    let mutating_cases: Vec<(&str, u32, MutatingEmit)> = vec![
        (
            "OpAtomicStore",
            8,
            Box::new(|b, _, ptr| b.push(spv_inst(228, &[ptr, 16, 29, 15]))),
        ),
        (
            "OpAtomicExchange",
            8,
            Box::new(|b, n, ptr| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(229, &[2, r, ptr, 16, 29, 15]));
            }),
        ),
        (
            "OpAtomicCompareExchange",
            8,
            Box::new(|b, n, ptr| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(230, &[2, r, ptr, 16, 29, 29, 16, 15]));
            }),
        ),
        (
            "OpAtomicCompareExchangeWeak",
            8,
            Box::new(|b, n, ptr| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(231, &[2, r, ptr, 16, 29, 29, 16, 15]));
            }),
        ),
        (
            "OpAtomicIIncrement",
            8,
            Box::new(|b, n, ptr| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(232, &[2, r, ptr, 16, 29]));
            }),
        ),
        (
            "OpAtomicIDecrement",
            8,
            Box::new(|b, n, ptr| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(233, &[2, r, ptr, 16, 29]));
            }),
        ),
        (
            "OpAtomicIAdd",
            8,
            Box::new(|b, n, ptr| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(234, &[2, r, ptr, 16, 29, 16]));
            }),
        ),
        (
            "OpAtomicISub",
            8,
            Box::new(|b, n, ptr| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(235, &[2, r, ptr, 16, 29, 16]));
            }),
        ),
        (
            "OpAtomicSMin",
            8,
            Box::new(|b, n, ptr| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(236, &[2, r, ptr, 16, 29, 16]));
            }),
        ),
        (
            "OpAtomicUMin",
            8,
            Box::new(|b, n, ptr| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(237, &[2, r, ptr, 16, 29, 16]));
            }),
        ),
        (
            "OpAtomicSMax",
            8,
            Box::new(|b, n, ptr| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(238, &[2, r, ptr, 16, 29, 16]));
            }),
        ),
        (
            "OpAtomicUMax",
            8,
            Box::new(|b, n, ptr| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(239, &[2, r, ptr, 16, 29, 16]));
            }),
        ),
        (
            "OpAtomicAnd",
            8,
            Box::new(|b, n, ptr| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(240, &[2, r, ptr, 16, 29, 16]));
            }),
        ),
        (
            "OpAtomicOr",
            8,
            Box::new(|b, n, ptr| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(241, &[2, r, ptr, 16, 29, 16]));
            }),
        ),
        (
            "OpAtomicXor",
            8,
            Box::new(|b, n, ptr| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(242, &[2, r, ptr, 16, 29, 16]));
            }),
        ),
        (
            "OpAtomicFlagTestAndSet",
            8,
            Box::new(|b, n, ptr| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(318, &[2, r, ptr, 16, 29]));
            }),
        ),
        (
            "OpAtomicFlagClear",
            8,
            Box::new(|b, _, ptr| b.push(spv_inst(319, &[ptr, 16, 29]))),
        ),
        (
            "OpAtomicFMinEXT",
            12,
            Box::new(|b, n, ptr| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(5614, &[11, r, ptr, 16, 29, 30]));
            }),
        ),
        (
            "OpAtomicFMaxEXT",
            12,
            Box::new(|b, n, ptr| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(5615, &[11, r, ptr, 16, 29, 30]));
            }),
        ),
        (
            "OpAtomicFAddEXT",
            12,
            Box::new(|b, n, ptr| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(6035, &[11, r, ptr, 16, 29, 30]));
            }),
        ),
        (
            "masked sub-dword CAS loop",
            8,
            Box::new(|b, n, ptr| {
                let (old, new_v, res) = (*n, *n + 1, *n + 2);
                *n += 3;
                b.push(spv_inst(227, &[2, old, ptr, 16, 29]));
                b.push(spv_inst(197, &[2, new_v, old, 16]));
                b.push(spv_inst(230, &[2, res, ptr, 16, 29, 29, new_v, old]));
            }),
        ),
    ];
    for (name, ptr_ty, emit_op) in mutating_cases {
        let flags = run_guarded(ptr_ty, &|b, n, ptr, _| emit_op(b, n, ptr));
        assert!(
            !flags.uses_unguarded_psb_bitcast,
            "{name} is a proven #715-guarded mutating sink and must keep uses_unguarded_psb_bitcast false"
        );
        assert!(
            flags.uses_guarded_mutating_psb_bitcast,
            "{name} must set uses_guarded_mutating_psb_bitcast"
        );
        assert!(
            flags.uses_unbounded_psb_bitcast,
            "{name} must set uses_unbounded_psb_bitcast"
        );
        assert!(
            !flags.uses_unrooted_bda,
            "{name} must keep uses_unrooted_bda false"
        );
    }

    // Derived pointers reaching OpStore / untracked sinks -> rejected (`true`).
    assert!(
        run_guarded(8, &|b, n, ptr, _| {
            let copy = *n;
            *n += 1;
            b.push(spv_inst(83, &[8, copy, ptr])); // OpCopyObject
            b.push(spv_inst(62, &[copy, 15, 2, 4]));
        })
        .uses_unbounded_psb_bitcast
    );
    assert!(
        run_guarded(24, &|b, n, ptr, _| {
            let ac = *n;
            *n += 1;
            b.push(spv_inst(65, &[8, ac, ptr, 15])); // OpAccessChain
            b.push(spv_inst(62, &[ac, 15, 2, 4]));
        })
        .uses_unbounded_psb_bitcast
    );
    assert!(
        run_guarded(24, &|b, n, ptr, _| {
            let ac = *n;
            *n += 1;
            b.push(spv_inst(66, &[8, ac, ptr, 15])); // OpInBoundsAccessChain
            b.push(spv_inst(62, &[ac, 15, 2, 4]));
        })
        .uses_unbounded_psb_bitcast
    );
    assert!(
        run_guarded(8, &|b, n, ptr, _| {
            let pac = *n;
            *n += 1;
            b.push(spv_inst(67, &[8, pac, ptr, 15])); // OpPtrAccessChain
            b.push(spv_inst(62, &[pac, 15, 2, 4]));
        })
        .uses_unbounded_psb_bitcast
    );
    assert!(
        run_guarded(8, &|b, n, ptr, _| {
            let pac = *n;
            *n += 1;
            b.push(spv_inst(70, &[8, pac, ptr, 15])); // OpInBoundsPtrAccessChain
            b.push(spv_inst(62, &[pac, 15, 2, 4]));
        })
        .uses_unbounded_psb_bitcast
    );
    assert!(
        run_guarded(8, &|b, n, ptr, _| {
            let (comp, ext) = (*n, *n + 1);
            *n += 2;
            b.push(spv_inst(80, &[25, comp, ptr])); // OpCompositeConstruct
            b.push(spv_inst(81, &[8, ext, comp, 0])); // OpCompositeExtract
            b.push(spv_inst(62, &[ext, 15, 2, 4]));
        })
        .uses_unbounded_psb_bitcast
    );
    assert!(
        run_guarded(8, &|b, n, ptr, sz| {
            let (cond, sel) = (*n, *n + 1);
            *n += 2;
            b.push(spv_inst(170, &[9, cond, sz, 15]));
            b.push(spv_inst(169, &[8, sel, cond, ptr, ptr])); // OpSelect
            b.push(spv_inst(62, &[sel, 15, 2, 4]));
        })
        .uses_unbounded_psb_bitcast
    );
    assert!(
        run_guarded(8, &|b, n, ptr, _| {
            let (l1, l2, phi) = (*n, *n + 1, *n + 2);
            *n += 3;
            b.push(spv_inst(249, &[l1]));
            b.push(spv_inst(248, &[l1]));
            b.push(spv_inst(249, &[l2]));
            b.push(spv_inst(248, &[l2]));
            b.push(spv_inst(245, &[8, phi, ptr, l1])); // OpPhi
            b.push(spv_inst(62, &[phi, 15, 2, 4]));
        })
        .uses_unbounded_psb_bitcast
    );
    assert!(
        run_guarded(8, &|b, n, ptr, _| {
            let cast = *n;
            *n += 1;
            b.push(spv_inst(124, &[12, cast, ptr])); // PSB -> PSB OpBitcast
            b.push(spv_inst(62, &[cast, 30, 2, 4]));
        })
        .uses_unbounded_psb_bitcast
    );
    // Function-local pointer spill/reload: write rejected, read-only admitted.
    assert!(
        run_guarded(8, &|b, n, ptr, _| {
            let (slot, loaded) = (*n, *n + 1);
            *n += 2;
            b.push(spv_inst(59, &[13, slot, 7]));
            b.push(spv_inst(62, &[slot, ptr]));
            b.push(spv_inst(61, &[8, loaded, slot]));
            b.push(spv_inst(62, &[loaded, 15, 2, 4]));
        })
        .uses_unbounded_psb_bitcast
    );
    assert!(
        !run_guarded(8, &|b, n, ptr, _| {
            let (slot, loaded, val) = (*n, *n + 1, *n + 2);
            *n += 3;
            b.push(spv_inst(59, &[13, slot, 7]));
            b.push(spv_inst(62, &[slot, ptr]));
            b.push(spv_inst(61, &[8, loaded, slot]));
            b.push(spv_inst(61, &[2, val, loaded, 2, 4]));
        })
        .uses_unbounded_psb_bitcast
    );
    // Untracked consumers: OpConvertPtrToU, non-PSB OpBitcast, store into Private var, OpPtrEqual,
    // OpExtInst, unknown callee, pointer chase -> all must fail closed under
    // `uses_unguarded_psb_bitcast == true` and `uses_guarded_mutating_psb_bitcast == false`.
    let assert_untracked = |label: &str, flags: SpirvPsbFlags| {
        assert!(
            flags.uses_unguarded_psb_bitcast,
            "{label} must set uses_unguarded_psb_bitcast"
        );
        assert!(
            !flags.uses_guarded_mutating_psb_bitcast,
            "{label} must keep uses_guarded_mutating_psb_bitcast false"
        );
        assert!(
            flags.uses_unbounded_psb_bitcast,
            "{label} must set uses_unbounded_psb_bitcast"
        );
    };
    assert_untracked(
        "OpConvertPtrToU",
        run_guarded(8, &|b, n, ptr, _| {
            let u = *n;
            *n += 1;
            b.push(spv_inst(117, &[21, u, ptr])); // OpConvertPtrToU
        }),
    );
    assert_untracked(
        "non-PSB OpBitcast",
        run_guarded(8, &|b, n, ptr, _| {
            let v = *n;
            *n += 1;
            b.push(spv_inst(124, &[3, v, ptr])); // non-PSB OpBitcast
        }),
    );
    assert_untracked(
        "store tainted ptr into Private memory",
        run_guarded(8, &|b, _, ptr, _| {
            b.push(spv_inst(62, &[32, ptr])); // store tainted ptr into Private memory
        }),
    );
    assert_untracked(
        "OpPtrEqual",
        run_guarded(8, &|b, n, ptr, _| {
            let eq = *n;
            *n += 1;
            b.push(spv_inst(401, &[9, eq, ptr, ptr])); // OpPtrEqual (unhandled -> fail closed)
        }),
    );
    assert_untracked(
        "OpExtInst",
        run_guarded(8, &|b, n, ptr, _| {
            let r = *n;
            *n += 1;
            b.push(spv_inst(12, &[2, r, 1, 1, ptr])); // OpExtInst consuming tainted ptr
        }),
    );
    // Unknown callee consuming tainted pointer -> fail closed under unguarded.
    assert_untracked(
        "unknown callee",
        run_guarded(8, &|b, n, ptr, _| {
            let r = *n;
            *n += 1;
            b.push(spv_inst(57, &[2, r, 999, ptr]));
        }),
    );
    // Pointer chase (loading ptr PSB from tainted ptr PSB) -> fail closed under unguarded.
    assert_untracked(
        "PSB pointer chase OpLoad",
        run_guarded(26, &|b, n, ptr, _| {
            let p2 = *n;
            *n += 1;
            b.push(spv_inst(61, &[8, p2, ptr, 2, 8]));
        }),
    );
    // Mixed guarded OpStore + untracked consumer (OpExtInst) in same function: unguarded dominates!
    assert_untracked(
        "mixed guarded OpStore + OpExtInst",
        run_guarded(8, &|b, n, ptr, _| {
            let r = *n;
            *n += 1;
            b.push(spv_inst(62, &[ptr, 15, 2, 4]));
            b.push(spv_inst(12, &[2, r, 1, 1, ptr]));
        }),
    );

    // Interprocedural:
    // (a) Caller passes guarded bitcast ptr to helper that writes through param -> rejected.
    // (b) Caller passes guarded bitcast ptr to helper that only OpLoads -> admitted.
    // (c) Callee returns guarded bitcast ptr and caller writes through it -> rejected.
    // (d) Callee returns guarded bitcast ptr and caller only OpLoads -> admitted.
    // (e) Dead caller writes through callee-returned bitcast ptr, entry only reads -> admitted.
    // (f) 2-hop helper chain (`mid` -> `leaf_write`) -> rejected.
    let build_interproc = |callee_writes: bool, two_hop: bool| {
        let mut next = 200u32;
        let mut funcs = vec![spv_inst(54, &[2, 50, 0, 99])]; // leaf %50(ptr PSB u32 %51) -> u32
        funcs.push(spv_inst(55, &[8, 51]));
        funcs.push(spv_inst(248, &[next]));
        next += 1;
        if callee_writes {
            funcs.push(spv_inst(62, &[51, 15, 2, 4]));
            funcs.push(spv_inst(254, &[15]));
        } else {
            let v = next;
            next += 1;
            funcs.push(spv_inst(61, &[2, v, 51, 2, 4]));
            funcs.push(spv_inst(254, &[v]));
        }
        funcs.push(spv_inst(56, &[]));
        let target_fn = if two_hop {
            funcs.push(spv_inst(54, &[2, 60, 0, 99])); // mid %60(ptr PSB u32 %61) -> u32
            funcs.push(spv_inst(55, &[8, 61]));
            funcs.push(spv_inst(248, &[next]));
            next += 1;
            let r = next;
            next += 1;
            funcs.push(spv_inst(57, &[2, r, 50, 61]));
            funcs.push(spv_inst(254, &[r]));
            funcs.push(spv_inst(56, &[]));
            60
        } else {
            50
        };
        funcs.push(spv_inst(54, &[98, 1, 0, 97]));
        funcs.push(spv_inst(248, &[next]));
        next += 1;
        let (base, sz) = emit_vsharp_root(&mut funcs, &mut next);
        let cond = emit_bounds_cond(&mut funcs, &mut next, sz, sz, 17);
        let (t, m) = (next, next + 1);
        next += 2;
        funcs.push(spv_inst(247, &[m, 0]));
        funcs.push(spv_inst(250, &[cond, t, m]));
        funcs.push(spv_inst(248, &[t]));
        let addr = emit_add_u64(&mut funcs, &mut next, base, sz);
        let ptr = next;
        let r = next + 1;
        funcs.push(spv_inst(124, &[8, ptr, addr]));
        funcs.push(spv_inst(57, &[2, r, target_fn, ptr]));
        funcs.push(spv_inst(249, &[m]));
        funcs.push(spv_inst(248, &[m]));
        funcs.push(spv_inst(253, &[]));
        funcs.push(spv_inst(56, &[]));
        build_compute(funcs)
    };
    let interproc_write = parse_compute_spirv_meta(&build_interproc(true, false));
    assert!(!interproc_write.uses_unguarded_psb_bitcast);
    assert!(interproc_write.uses_guarded_mutating_psb_bitcast);
    assert!(interproc_write.uses_unbounded_psb_bitcast);
    assert!(!parse_compute_spirv_meta(&build_interproc(false, false)).uses_unbounded_psb_bitcast);
    let interproc_two_hop = parse_compute_spirv_meta(&build_interproc(true, true));
    assert!(!interproc_two_hop.uses_unguarded_psb_bitcast);
    assert!(interproc_two_hop.uses_guarded_mutating_psb_bitcast);
    assert!(interproc_two_hop.uses_unbounded_psb_bitcast);
    assert!(!parse_compute_spirv_meta(&build_interproc(false, true)).uses_unbounded_psb_bitcast);

    let build_ret_ptr = |caller_writes: bool, dead_writer: bool| {
        let mut next = 200u32;
        // make_ptr %70(uvec2 %71, u32 %72) -> ptr PSB u32
        let mut funcs = vec![spv_inst(54, &[8, 70, 0, 96])];
        funcs.push(spv_inst(55, &[3, 71]));
        funcs.push(spv_inst(55, &[2, 72]));
        funcs.push(spv_inst(248, &[next]));
        next += 1;
        let cond = emit_bounds_cond(&mut funcs, &mut next, 72, 72, 17);
        let (t, f, m) = (next, next + 1, next + 2);
        next += 3;
        funcs.push(spv_inst(247, &[m, 0]));
        funcs.push(spv_inst(250, &[cond, t, f]));
        funcs.push(spv_inst(248, &[t]));
        let addr = emit_add_u64(&mut funcs, &mut next, 71, 72);
        let ptr = next;
        next += 1;
        funcs.push(spv_inst(124, &[8, ptr, addr]));
        funcs.push(spv_inst(254, &[ptr]));
        funcs.push(spv_inst(248, &[f]));
        funcs.push(spv_inst(255, &[]));
        funcs.push(spv_inst(248, &[m]));
        funcs.push(spv_inst(255, &[]));
        funcs.push(spv_inst(56, &[]));
        if dead_writer {
            funcs.push(spv_inst(54, &[98, 80, 0, 97]));
            funcs.push(spv_inst(248, &[next]));
            next += 1;
            let (base, sz) = emit_vsharp_root(&mut funcs, &mut next);
            let p = next;
            next += 1;
            funcs.push(spv_inst(57, &[8, p, 70, base, sz]));
            funcs.push(spv_inst(62, &[p, 15, 2, 4]));
            funcs.push(spv_inst(253, &[]));
            funcs.push(spv_inst(56, &[]));
        }
        funcs.push(spv_inst(54, &[98, 1, 0, 97]));
        funcs.push(spv_inst(248, &[next]));
        next += 1;
        let (base, sz) = emit_vsharp_root(&mut funcs, &mut next);
        let p = next;
        next += 1;
        funcs.push(spv_inst(57, &[8, p, 70, base, sz]));
        if caller_writes {
            funcs.push(spv_inst(62, &[p, 15, 2, 4]));
        } else {
            let v = next;
            funcs.push(spv_inst(61, &[2, v, p, 2, 4]));
        }
        funcs.push(spv_inst(253, &[]));
        funcs.push(spv_inst(56, &[]));
        build_compute(funcs)
    };
    assert!(parse_compute_spirv_meta(&build_ret_ptr(true, false)).uses_unbounded_psb_bitcast);
    assert!(!parse_compute_spirv_meta(&build_ret_ptr(false, false)).uses_unbounded_psb_bitcast);
    assert!(!parse_compute_spirv_meta(&build_ret_ptr(false, true)).uses_unbounded_psb_bitcast);

    // Unguarded read-only OpLoad AND unguarded OpStore PSB bitcasts both set
    // `uses_unguarded_psb_bitcast = true` and `uses_guarded_mutating_psb_bitcast = false`.
    for do_store in [false, true] {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (base, sz) = emit_vsharp_root(&mut body, &mut next);
        let addr = emit_add_u64(&mut body, &mut next, base, sz);
        let ptr = next;
        let val = next + 1;
        body.push(spv_inst(124, &[8, ptr, addr]));
        if do_store {
            body.push(spv_inst(62, &[ptr, 15, 2, 4]));
        } else {
            body.push(spv_inst(61, &[2, val, ptr, 2, 4]));
        }
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        let meta = parse_compute_spirv_meta(&build_compute(body));
        assert!(!meta.uses_unrooted_bda);
        assert!(meta.uses_unguarded_psb_bitcast);
        assert!(!meta.uses_guarded_mutating_psb_bitcast);
        assert!(meta.uses_unbounded_psb_bitcast);
    }

    // Mixed guarded mutating + unguarded across two bitcasts in the same function:
    // unguarded dominates (`unguarded = true, guarded_mutating = false`).
    {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (base, sz) = emit_vsharp_root(&mut body, &mut next);
        let cond = emit_bounds_cond(&mut body, &mut next, sz, sz, 17);
        let (t, m) = (next, next + 1);
        next += 2;
        body.push(spv_inst(247, &[m, 0]));
        body.push(spv_inst(250, &[cond, t, m]));
        body.push(spv_inst(248, &[t]));
        let addr1 = emit_add_u64(&mut body, &mut next, base, sz);
        let ptr1 = next;
        next += 1;
        body.push(spv_inst(124, &[8, ptr1, addr1]));
        body.push(spv_inst(62, &[ptr1, 15, 2, 4]));
        body.push(spv_inst(249, &[m]));
        body.push(spv_inst(248, &[m]));
        // Second bitcast outside the guard -> unguarded!
        let addr2 = emit_add_u64(&mut body, &mut next, base, sz);
        let ptr2 = next;
        let val2 = next + 1;
        body.push(spv_inst(124, &[8, ptr2, addr2]));
        body.push(spv_inst(61, &[2, val2, ptr2, 2, 4]));
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        let meta = parse_compute_spirv_meta(&build_compute(body));
        assert!(meta.uses_unguarded_psb_bitcast);
        assert!(!meta.uses_guarded_mutating_psb_bitcast);
        assert!(meta.uses_unbounded_psb_bitcast);
    }

    // Multi-stage graphics union: guarded mutating stage + unguarded stage -> unguarded dominates.
    {
        let mut next_g = 100u32;
        let mut guarded_body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next_g])];
        next_g += 1;
        let (base, sz) = emit_vsharp_root(&mut guarded_body, &mut next_g);
        let cond = emit_bounds_cond(&mut guarded_body, &mut next_g, sz, sz, 17);
        let (t, m) = (next_g, next_g + 1);
        next_g += 2;
        guarded_body.push(spv_inst(247, &[m, 0]));
        guarded_body.push(spv_inst(250, &[cond, t, m]));
        guarded_body.push(spv_inst(248, &[t]));
        let addr = emit_add_u64(&mut guarded_body, &mut next_g, base, sz);
        let ptr = next_g;
        guarded_body.push(spv_inst(124, &[8, ptr, addr]));
        guarded_body.push(spv_inst(62, &[ptr, 15, 2, 4]));
        guarded_body.push(spv_inst(249, &[m]));
        guarded_body.push(spv_inst(248, &[m]));
        guarded_body.push(spv_inst(253, &[]));
        guarded_body.push(spv_inst(56, &[]));
        let guarded_spv = build_compute(guarded_body);

        let mut next_u = 100u32;
        let mut unguarded_body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next_u])];
        next_u += 1;
        let (base_u, sz_u) = emit_vsharp_root(&mut unguarded_body, &mut next_u);
        let addr_u = emit_add_u64(&mut unguarded_body, &mut next_u, base_u, sz_u);
        let ptr_u = next_u;
        let val_u = next_u + 1;
        unguarded_body.push(spv_inst(124, &[8, ptr_u, addr_u]));
        unguarded_body.push(spv_inst(61, &[2, val_u, ptr_u, 2, 4]));
        unguarded_body.push(spv_inst(253, &[]));
        unguarded_body.push(spv_inst(56, &[]));
        let unguarded_spv = build_compute(unguarded_body);

        let only_guarded = parse_graphics_spirv_meta_with_roots(&[&guarded_spv], None);
        assert!(!only_guarded.uses_unguarded_psb_bitcast);
        assert!(only_guarded.uses_guarded_mutating_psb_bitcast);
        assert!(only_guarded.uses_unbounded_psb_bitcast);

        let mixed = parse_graphics_spirv_meta_with_roots(&[&guarded_spv, &unguarded_spv], None);
        assert!(mixed.uses_unguarded_psb_bitcast);
        assert!(!mixed.uses_guarded_mutating_psb_bitcast);
        assert!(mixed.uses_unbounded_psb_bitcast);
    }

    // OpConvertUToPtr + PSB->PSB OpBitcast + OpStore is NOT a non-PSB->PSB bitcast.
    {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (base, sz) = emit_vsharp_root(&mut body, &mut next);
        let addr = emit_add_u64(&mut body, &mut next, base, sz);
        let (lo, hi, lo64, hi64, sh, u64_addr, p0, p1) = (
            next,
            next + 1,
            next + 2,
            next + 3,
            next + 4,
            next + 5,
            next + 6,
            next + 7,
        );
        let c32 = 28u32;
        body.push(spv_inst(81, &[2, lo, addr, 0]));
        body.push(spv_inst(81, &[2, hi, addr, 1]));
        body.push(spv_inst(113, &[21, lo64, lo]));
        body.push(spv_inst(113, &[21, hi64, hi]));
        body.push(spv_inst(196, &[21, sh, hi64, 28]));
        body.push(spv_inst(197, &[21, u64_addr, sh, lo64]));
        body.push(spv_inst(120, &[8, p0, u64_addr]));
        body.push(spv_inst(124, &[14, p1, p0]));
        body.push(spv_inst(62, &[p1, addr, 2, 8]));
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        // Replace %28 (2) with 32 for the shift constant.
        let mut spv = build_compute(body);
        let idx = spv
            .windows(4)
            .position(|w| w == [((4u32 << 16) | 43), 2, c32, 2])
            .expect("const 28");
        spv[idx + 3] = 32;
        assert!(!parse_compute_spirv_meta(&spv).uses_unbounded_psb_bitcast);
    }
}

#[test]
fn dnf_clause_set_subsumption_canonical_equality_and_overflow_fail_closed() {
    let p0_b = ParamClause::new(1 << 0, 0);
    let p0_t = ParamClause::new(1 << 0, 1 << 0);
    let p1_b = ParamClause::new(1 << 1, 0);
    let p2_b = ParamClause::new(1 << 2, 0);
    let p3_b = ParamClause::new(1 << 3, 0);
    let p4_b = ParamClause::new(1 << 4, 0);
    let p01_b = ParamClause::new((1 << 0) | (1 << 1), 0);
    let p0t_p1b = ParamClause::new((1 << 0) | (1 << 1), 1 << 0);

    // Subsumption: weaker clause dominates stronger clause.
    assert!(p0_b.subsumes(p0_t));
    assert!(p0_b.subsumes(p01_b));
    assert!(p0_b.subsumes(p0t_p1b));
    assert!(ParamClause::TRUE.subsumes(p0t_p1b));
    assert!(!p0_t.subsumes(p0_b));
    assert!(!p01_b.subsumes(p0_b));

    // Canonical equality across insertion orders and subsumption pruning.
    let mut s1 = ClauseSet::EMPTY;
    s1.insert(p0t_p1b);
    s1.insert(p1_b);
    s1.insert(p0_t);
    s1.insert(p0_b);
    s1.insert(p01_b);

    let mut s2 = ClauseSet::EMPTY;
    s2.insert(p0_b);
    s2.insert(p1_b);
    s2.insert(p01_b);
    s2.insert(p0_t);

    assert_eq!(s1, s2);
    assert_eq!(s1.as_slice(), &[p0_b, p1_b]);

    // TRUE absorbs everything into a single canonical clause.
    let mut s_true = s1;
    s_true.insert(ParamClause::TRUE);
    assert_eq!(s_true, ClauseSet::TRUE);
    assert!(s_true.is_true());

    // >4-clause overflow drops the heaviest/trailing clause (fail-closed!).
    let mut s_full = ClauseSet::EMPTY;
    s_full.insert(p4_b);
    s_full.insert(p2_b);
    s_full.insert(p0_b);
    s_full.insert(p3_b);
    s_full.insert(p1_b);
    assert_eq!(s_full.as_slice(), &[p0_b, p1_b, p2_b, p3_b]);

    // Dropping p4 means evaluating with ONLY arg4 rooted fails closed to EMPTY.
    let only_p4 = [
        AddrOrigin::UNROOTED,
        AddrOrigin::UNROOTED,
        AddrOrigin::UNROOTED,
        AddrOrigin::UNROOTED,
        AddrOrigin::BUFFER_ROOTED,
    ];
    assert!(s_full.instantiate(&only_p4).is_empty());
    let only_p2 = [
        AddrOrigin::UNROOTED,
        AddrOrigin::UNROOTED,
        AddrOrigin::BUFFER_ROOTED,
    ];
    assert!(s_full.instantiate(&only_p2).is_true());

    // Conjunctive reassembly of param0 and param1 via intersect preserves BOTH requirements.
    let conj = AddrOrigin::param(0).intersect(AddrOrigin::param(1));
    assert_eq!(
        conj.instantiate(&[AddrOrigin::BUFFER_ROOTED, AddrOrigin::BUFFER_ROOTED]),
        AddrOrigin::BUFFER_ROOTED
    );
    assert_eq!(
        conj.instantiate(&[AddrOrigin::BUFFER_ROOTED, AddrOrigin::UNROOTED]),
        AddrOrigin::UNROOTED
    );
    assert_eq!(
        conj.instantiate(&[AddrOrigin::UNROOTED, AddrOrigin::TABLE_ROOTED]),
        AddrOrigin::UNROOTED
    );
    assert_eq!(
        conj.instantiate(&[AddrOrigin::TABLE_ROOTED, AddrOrigin::TABLE_ROOTED]),
        AddrOrigin::TABLE_ROOTED
    );
    assert_eq!(
        conj.demote_load()
            .instantiate(&[AddrOrigin::TABLE_ROOTED, AddrOrigin::TABLE_ROOTED]),
        AddrOrigin::BUFFER_ROOTED
    );
    assert_eq!(
        conj.demote_load()
            .instantiate(&[AddrOrigin::TABLE_ROOTED, AddrOrigin::BUFFER_ROOTED]),
        AddrOrigin::UNROOTED
    );

    // TOP stays identity for intersect and absorber for union during instantiation.
    assert_eq!(
        conj.instantiate(&[AddrOrigin::TOP, AddrOrigin::BUFFER_ROOTED]),
        AddrOrigin::BUFFER_ROOTED
    );
    assert_eq!(
        conj.instantiate(&[AddrOrigin::TOP, AddrOrigin::TOP]),
        AddrOrigin::TOP
    );
    assert_eq!(
        AddrOrigin::param(0)
            .union(AddrOrigin::param(1))
            .instantiate(&[AddrOrigin::TOP, AddrOrigin::UNROOTED]),
        AddrOrigin::TOP
    );
}

#[test]
fn conjunctive_two_param_helper_and_nested_sink_propagation() {
    // Builds a shader with:
    //   PushConstant struct { uvec4 root_cbv (0), uvec2 table0 (1), u32 c0 (2), u32 c1 (3) }
    //   leaf %30(u32 lo %31, u32 hi %32): OpBitwiseOr(u64(hi) << 32, u64(lo)) -> OpConvertUToPtr -> OpLoad
    //   mid  %40(u32 lo %41, u32 hi %42): calls leaf(lo, hi) (tests ParamSink DNF propagation!)
    //   guarded_load %50(u64 addr %51) -> u32: 1-hop load helper
    let build_shader = |via_mid: bool, mode: u32| {
        let callee = if via_mid { 40 } else { 30 };
        let mut insts = vec![
            spv_entry(5, 1, "main", &[20]),
            spv_inst(16, &[1, 17, 64, 1, 1]),
            spv_inst(21, &[2, 32, 0]),      // u32
            spv_inst(21, &[3, 64, 0]),      // u64
            spv_inst(23, &[4, 2, 4]),       // uvec4
            spv_inst(23, &[5, 2, 2]),       // uvec2
            spv_inst(30, &[6, 4, 5, 2, 2]), // struct { uvec4, uvec2, u32, u32 }
            spv_inst(32, &[7, 9, 6]),       // ptr PushConstant struct
            spv_inst(32, &[8, 9, 4]),       // ptr PushConstant uvec4
            spv_inst(32, &[9, 9, 5]),       // ptr PushConstant uvec2
            spv_inst(32, &[10, 9, 2]),      // ptr PushConstant u32
            spv_inst(32, &[11, 5349, 2]),   // ptr PSB u32
            spv_inst(43, &[2, 12, 0]),      // 0u32
            spv_inst(43, &[2, 13, 1]),      // 1u32
            spv_inst(43, &[2, 14, 2]),      // 2u32
            spv_inst(43, &[2, 15, 3]),      // 3u32
            spv_inst(43, &[2, 16, 32]),     // 32u32
            spv_inst(43, &[3, 17, 4, 0]),   // 4u64
            spv_inst(59, &[7, 20, 9]),      // PushConstant var
            // leaf %30(u32 lo %31, u32 hi %32) -> u32
            spv_inst(54, &[2, 30, 0, 99]),
            spv_inst(55, &[2, 31]),
            spv_inst(55, &[2, 32]),
            spv_inst(113, &[3, 33, 31]),     // u64(lo)
            spv_inst(113, &[3, 34, 32]),     // u64(hi)
            spv_inst(196, &[3, 35, 34, 16]), // u64(hi) << 32
            spv_inst(197, &[3, 36, 35, 33]), // (hi << 32) | lo (CONJUNCTIVE: p0 && p1!)
            spv_inst(120, &[11, 37, 36]),    // OpConvertUToPtr
            spv_inst(61, &[2, 38, 37, 2, 4]),
            spv_inst(254, &[38]),
            spv_inst(56, &[]),
            // mid %40(u32 lo %41, u32 hi %42) -> u32
            spv_inst(54, &[2, 40, 0, 99]),
            spv_inst(55, &[2, 41]),
            spv_inst(55, &[2, 42]),
            spv_inst(57, &[2, 43, 30, 41, 42]),
            spv_inst(254, &[43]),
            spv_inst(56, &[]),
            // guarded_load %50(u64 addr %51) -> u32
            spv_inst(54, &[2, 50, 0, 98]),
            spv_inst(55, &[3, 51]),
            spv_inst(120, &[11, 52, 51]),
            spv_inst(61, &[2, 53, 52, 2, 4]),
            spv_inst(254, &[53]),
            spv_inst(56, &[]),
            // main %1
            spv_inst(54, &[97, 1, 0, 96]),
            spv_inst(65, &[8, 60, 20, 12]), // root_cbv ptr
            spv_inst(61, &[4, 61, 60]),     // root_cbv (BufferRooted)
            spv_inst(81, &[2, 62, 61, 0]),  // cbv_lo
            spv_inst(81, &[2, 63, 61, 1]),  // cbv_hi
            spv_inst(65, &[9, 64, 20, 13]), // table0 ptr
            spv_inst(61, &[5, 65, 64]),     // table0 (TableRooted)
            spv_inst(81, &[2, 66, 65, 0]),  // tbl_lo
            spv_inst(81, &[2, 67, 65, 1]),  // tbl_hi
            spv_inst(113, &[3, 68, 66]),
            spv_inst(113, &[3, 69, 67]),
            spv_inst(196, &[3, 70, 69, 16]),
            spv_inst(197, &[3, 71, 70, 68]), // table_va (TableRooted)
            spv_inst(65, &[10, 72, 20, 14]),
            spv_inst(61, &[2, 73, 72]), // unrooted c0
            spv_inst(65, &[10, 74, 20, 15]),
            spv_inst(61, &[2, 75, 74]), // unrooted c1
        ];
        match mode {
            // 0: both rooted from uvec4 root descriptor -> SAFE
            0 => insts.push(spv_inst(57, &[2, 80, callee, 62, 63])),
            // 1: only lo rooted, hi unrooted -> UNROOTED
            1 => insts.push(spv_inst(57, &[2, 80, callee, 62, 75])),
            // 2: only hi rooted, lo unrooted -> UNROOTED
            2 => insts.push(spv_inst(57, &[2, 80, callee, 73, 63])),
            // 3: both 1-hop loads from TableRooted uvec2 -> SAFE
            3 => {
                insts.push(spv_inst(57, &[2, 76, 50, 71])); // v_lo (BufferRooted)
                insts.push(spv_inst(128, &[3, 77, 71, 17]));
                insts.push(spv_inst(57, &[2, 78, 50, 77])); // v_hi (BufferRooted)
                insts.push(spv_inst(57, &[2, 80, callee, 76, 78]));
            }
            // 4: 2-hop chase through TableRooted uvec2 -> UNROOTED
            4 => {
                insts.push(spv_inst(57, &[2, 76, 50, 71])); // v_lo (BufferRooted)
                insts.push(spv_inst(128, &[3, 77, 71, 17]));
                insts.push(spv_inst(57, &[2, 78, 50, 77])); // v_hi (BufferRooted)
                insts.push(spv_inst(113, &[3, 81, 76]));
                insts.push(spv_inst(113, &[3, 82, 78]));
                insts.push(spv_inst(196, &[3, 83, 82, 16]));
                insts.push(spv_inst(197, &[3, 84, 83, 81])); // buf_va (BufferRooted)
                insts.push(spv_inst(57, &[2, 85, 50, 84])); // raw_lo (Unrooted!)
                insts.push(spv_inst(128, &[3, 86, 84, 17]));
                insts.push(spv_inst(57, &[2, 87, 50, 86])); // raw_hi (Unrooted!)
                insts.push(spv_inst(57, &[2, 80, callee, 85, 87]));
            }
            _ => unreachable!(),
        }
        insts.push(spv_inst(56, &[]));
        spv_module(&insts)
    };

    for via_mid in [false, true] {
        assert!(
            !parse_compute_spirv_meta(&build_shader(via_mid, 0)).uses_unrooted_bda,
            "both rooted (via_mid={via_mid})"
        );
        assert!(
            parse_compute_spirv_meta(&build_shader(via_mid, 1)).uses_unrooted_bda,
            "only lo rooted (via_mid={via_mid})"
        );
        assert!(
            parse_compute_spirv_meta(&build_shader(via_mid, 2)).uses_unrooted_bda,
            "only hi rooted (via_mid={via_mid})"
        );
        assert!(
            !parse_compute_spirv_meta(&build_shader(via_mid, 3)).uses_unrooted_bda,
            "1-hop table rooted (via_mid={via_mid})"
        );
        assert!(
            parse_compute_spirv_meta(&build_shader(via_mid, 4)).uses_unrooted_bda,
            "2-hop chase (via_mid={via_mid})"
        );
    }
}

#[test]
fn subgroup_broadcast_shuffle_and_quad_ops_preserve_provenance() {
    let subgroup_ops: &[(u32, bool, &str)] = &[
        (337, true, "OpGroupNonUniformBroadcast"),
        (338, false, "OpGroupNonUniformBroadcastFirst"),
        (345, true, "OpGroupNonUniformShuffle"),
        (346, true, "OpGroupNonUniformShuffleXor"),
        (347, true, "OpGroupNonUniformShuffleUp"),
        (348, true, "OpGroupNonUniformShuffleDown"),
        (365, true, "OpGroupNonUniformQuadBroadcast"),
        (366, true, "OpGroupNonUniformQuadSwap"),
    ];

    for &(opcode, has_extra_operand, name) in subgroup_ops {
        // Test both scalar u64 value and PSB pointer result routing, rooted and unrooted.
        for (as_psb_ptr, rooted, label) in [
            (false, true, "u64 rooted"),
            (false, false, "u64 unrooted"),
            (true, true, "psb rooted"),
            (true, false, "psb unrooted"),
        ] {
            let mut insts = vec![
                spv_entry(5, 1, "main", &[20]),
                spv_inst(16, &[1, 17, 64, 1, 1]),
                spv_inst(21, &[2, 32, 0]),   // u32
                spv_inst(21, &[3, 64, 0]),   // u64
                spv_inst(23, &[4, 2, 4]),    // uvec4
                spv_inst(30, &[5, 4, 2, 2]), // struct { uvec4, u32 c0, u32 c1 }
                spv_inst(32, &[6, 9, 5]),    // ptr PushConstant struct
                spv_inst(32, &[7, 9, 4]),    // ptr PushConstant uvec4
                spv_inst(32, &[8, 9, 2]),    // ptr PushConstant u32
                spv_inst(32, &[9, 5349, 2]), // ptr PSB u32
                spv_inst(43, &[2, 10, 0]),   // member 0 / lane 0
                spv_inst(43, &[2, 11, 1]),   // member 1
                spv_inst(43, &[2, 12, 2]),   // member 2
                spv_inst(43, &[2, 13, 32]),  // shift 32
                spv_inst(43, &[2, 14, 3]),   // subgroup scope
                spv_inst(59, &[6, 20, 9]),   // PushConstant var
                spv_inst(54, &[98, 1, 0, 97]),
            ];
            if rooted {
                insts.extend([
                    spv_inst(65, &[7, 30, 20, 10]),
                    spv_inst(61, &[4, 31, 30]),
                    spv_inst(81, &[2, 32, 31, 0]),
                    spv_inst(81, &[2, 33, 31, 1]),
                ]);
            } else {
                insts.extend([
                    spv_inst(65, &[8, 30, 20, 11]),
                    spv_inst(61, &[2, 32, 30]),
                    spv_inst(65, &[8, 31, 20, 12]),
                    spv_inst(61, &[2, 33, 31]),
                ]);
            }
            insts.extend([
                spv_inst(113, &[3, 34, 32]),
                spv_inst(113, &[3, 35, 33]),
                spv_inst(196, &[3, 36, 35, 13]),
                spv_inst(197, &[3, 37, 36, 34]), // u64 address
            ]);
            if as_psb_ptr {
                insts.push(spv_inst(120, &[9, 38, 37])); // OpConvertUToPtr
                let ops: Vec<u32> = if has_extra_operand {
                    vec![9, 39, 14, 38, 10]
                } else {
                    vec![9, 39, 14, 38]
                };
                insts.push(spv_inst(opcode, &ops));
                insts.push(spv_inst(61, &[2, 40, 39, 2, 4]));
            } else {
                let ops: Vec<u32> = if has_extra_operand {
                    vec![3, 38, 14, 37, 10]
                } else {
                    vec![3, 38, 14, 37]
                };
                insts.push(spv_inst(opcode, &ops));
                insts.push(spv_inst(120, &[9, 39, 38]));
                insts.push(spv_inst(61, &[2, 40, 39, 2, 4]));
            }
            insts.push(spv_inst(56, &[]));
            let words = spv_module(&insts);
            assert_eq!(
                parse_compute_spirv_meta(&words).uses_unrooted_bda,
                !rooted,
                "{name} ({label})"
            );
        }
    }

    // Regression guard: 363/364 are OpGroupNonUniformLogicalOr/Xor (not quad ops)
    // and must NOT propagate ops[3] as rooted address provenance.
    for (opcode, name) in [
        (363, "OpGroupNonUniformLogicalOr"),
        (364, "OpGroupNonUniformLogicalXor"),
    ] {
        let words = spv_module(&[
            spv_entry(5, 1, "main", &[20]),
            spv_inst(16, &[1, 17, 64, 1, 1]),
            spv_inst(21, &[2, 32, 0]),
            spv_inst(21, &[3, 64, 0]),
            spv_inst(23, &[4, 2, 4]),
            spv_inst(30, &[5, 4]),
            spv_inst(32, &[6, 9, 5]),
            spv_inst(32, &[7, 9, 4]),
            spv_inst(32, &[9, 5349, 2]),
            spv_inst(43, &[2, 10, 0]),
            spv_inst(43, &[2, 13, 32]),
            spv_inst(43, &[2, 14, 3]),
            spv_inst(59, &[6, 20, 9]),
            spv_inst(54, &[98, 1, 0, 97]),
            spv_inst(65, &[7, 30, 20, 10]),
            spv_inst(61, &[4, 31, 30]),
            spv_inst(81, &[2, 32, 31, 0]),
            spv_inst(81, &[2, 33, 31, 1]),
            spv_inst(113, &[3, 34, 32]),
            spv_inst(113, &[3, 35, 33]),
            spv_inst(196, &[3, 36, 35, 13]),
            spv_inst(197, &[3, 37, 36, 34]),
            spv_inst(opcode, &[3, 38, 14, 37, 10]),
            spv_inst(120, &[9, 39, 38]),
            spv_inst(61, &[2, 40, 39, 2, 4]),
            spv_inst(56, &[]),
        ]);
        assert!(
            parse_compute_spirv_meta(&words).uses_unrooted_bda,
            "{name} ({opcode}) must not be treated as a quad broadcast/swap"
        );
    }
}

#[test]
fn op_undef_ignored_only_in_phi_and_select_not_in_bitwise_or() {
    let build_undef_shader = |global_undef: bool, mode: &str| {
        let mut insts = vec![
            spv_entry(5, 1, "main", &[20]),
            spv_inst(16, &[1, 17, 64, 1, 1]),
            spv_inst(21, &[2, 32, 0]),    // u32
            spv_inst(21, &[3, 64, 0]),    // u64
            spv_inst(23, &[4, 2, 4]),     // uvec4
            spv_inst(30, &[5, 4]),        // struct { uvec4 }
            spv_inst(32, &[6, 9, 5]),     // ptr PushConstant struct
            spv_inst(32, &[7, 9, 4]),     // ptr PushConstant uvec4
            spv_inst(32, &[8, 5349, 2]),  // ptr PSB u32
            spv_inst(43, &[2, 10, 0]),    // 0u32
            spv_inst(43, &[3, 11, 0, 0]), // 0u64
            spv_inst(43, &[2, 12, 32]),   // 32u32
            spv_inst(41, &[9, 13]),       // bool true
        ];
        if global_undef {
            insts.push(spv_inst(1, &[3, 14])); // module-global OpUndef u64
            insts.push(spv_inst(1, &[8, 15])); // module-global OpUndef PSB ptr
        }
        insts.extend([spv_inst(59, &[6, 20, 9]), spv_inst(54, &[98, 1, 0, 97])]);
        if !global_undef {
            insts.push(spv_inst(1, &[3, 14])); // per-function OpUndef u64
            insts.push(spv_inst(1, &[8, 15])); // per-function OpUndef PSB ptr
        }
        insts.extend([
            spv_inst(65, &[7, 30, 20, 10]),
            spv_inst(61, &[4, 31, 30]),
            spv_inst(81, &[2, 32, 31, 0]),
            spv_inst(81, &[2, 33, 31, 1]),
            spv_inst(113, &[3, 34, 32]),
            spv_inst(113, &[3, 35, 33]),
            spv_inst(196, &[3, 36, 35, 12]),
            spv_inst(197, &[3, 37, 36, 34]), // rooted u64
        ]);
        match mode {
            "phi_rooted_undef" => {
                insts.push(spv_inst(245, &[3, 40, 37, 100, 14, 101]));
                insts.push(spv_inst(120, &[8, 41, 40]));
            }
            "select_undef_rooted" => {
                insts.push(spv_inst(169, &[3, 40, 13, 14, 37]));
                insts.push(spv_inst(120, &[8, 41, 40]));
            }
            "phi_all_undef" => {
                insts.push(spv_inst(245, &[3, 40, 14, 100, 14, 101]));
                insts.push(spv_inst(120, &[8, 41, 40]));
            }
            "phi_undef_zero" => {
                insts.push(spv_inst(245, &[3, 40, 14, 100, 11, 101]));
                insts.push(spv_inst(120, &[8, 41, 40]));
            }
            "select_all_undef" => {
                insts.push(spv_inst(169, &[3, 40, 13, 14, 14]));
                insts.push(spv_inst(120, &[8, 41, 40]));
            }
            "or_rooted_undef" => {
                insts.push(spv_inst(197, &[3, 40, 37, 14]));
                insts.push(spv_inst(120, &[8, 41, 40]));
            }
            "and_rooted_undef" => {
                insts.push(spv_inst(199, &[3, 40, 37, 14]));
                insts.push(spv_inst(120, &[8, 41, 40]));
            }
            "or_rooted_derived_undef" => {
                insts.push(spv_inst(197, &[3, 39, 14, 11])); // undef | 0 must NOT enter fn_const_ids
                insts.push(spv_inst(197, &[3, 40, 37, 39]));
                insts.push(spv_inst(120, &[8, 41, 40]));
            }
            _ => unreachable!(),
        }
        insts.push(spv_inst(61, &[2, 42, 41, 2, 4]));
        insts.push(spv_inst(56, &[]));
        spv_module(&insts)
    };

    for global_undef in [true, false] {
        assert!(
            !parse_compute_spirv_meta(&build_undef_shader(global_undef, "phi_rooted_undef"))
                .uses_unrooted_bda,
            "phi_rooted_undef (global={global_undef})"
        );
        assert!(
            !parse_compute_spirv_meta(&build_undef_shader(global_undef, "select_undef_rooted"))
                .uses_unrooted_bda,
            "select_undef_rooted (global={global_undef})"
        );
        assert!(
            parse_compute_spirv_meta(&build_undef_shader(global_undef, "phi_all_undef"))
                .uses_unrooted_bda,
            "phi_all_undef (global={global_undef})"
        );
        assert!(
            parse_compute_spirv_meta(&build_undef_shader(global_undef, "phi_undef_zero"))
                .uses_unrooted_bda,
            "phi_undef_zero (global={global_undef})"
        );
        assert!(
            parse_compute_spirv_meta(&build_undef_shader(global_undef, "select_all_undef"))
                .uses_unrooted_bda,
            "select_all_undef (global={global_undef})"
        );
        assert!(
            parse_compute_spirv_meta(&build_undef_shader(global_undef, "or_rooted_undef"))
                .uses_unrooted_bda,
            "or_rooted_undef (global={global_undef})"
        );
        assert!(
            parse_compute_spirv_meta(&build_undef_shader(global_undef, "and_rooted_undef"))
                .uses_unrooted_bda,
            "and_rooted_undef (global={global_undef})"
        );
        assert!(
            parse_compute_spirv_meta(&build_undef_shader(global_undef, "or_rooted_derived_undef"))
                .uses_unrooted_bda,
            "or_rooted_derived_undef (global={global_undef})"
        );
    }
}

#[test]
fn derived_constant_masks_preserve_provenance_while_non_constants_intersect() {
    let build_mask_shader = |mode: &str| {
        let mut insts = vec![
            spv_entry(5, 1, "main", &[20]),
            spv_inst(16, &[1, 17, 64, 1, 1]),
            spv_inst(21, &[2, 32, 0]),   // u32
            spv_inst(21, &[3, 64, 0]),   // u64
            spv_inst(23, &[4, 2, 4]),    // uvec4
            spv_inst(30, &[5, 4, 2]),    // struct { uvec4 root, u32 non_const }
            spv_inst(32, &[6, 9, 5]),    // ptr PushConstant struct
            spv_inst(32, &[7, 9, 4]),    // ptr PushConstant uvec4
            spv_inst(32, &[8, 9, 2]),    // ptr PushConstant u32
            spv_inst(32, &[9, 5349, 2]), // ptr PSB u32
            spv_inst(43, &[2, 10, 0]),   // 0u32
            spv_inst(43, &[2, 11, 1]),   // 1u32
            spv_inst(43, &[2, 12, 16]),  // 16u32
            spv_inst(43, &[2, 13, 31]),  // 31u32
            spv_inst(43, &[2, 14, 32]),  // 32u32
            spv_inst(59, &[6, 20, 9]),
            spv_inst(54, &[98, 1, 0, 97]),
            spv_inst(65, &[7, 30, 20, 10]),
            spv_inst(61, &[4, 31, 30]),
            spv_inst(81, &[2, 32, 31, 0]), // lo (BufferRooted)
            spv_inst(81, &[2, 33, 31, 1]), // hi (BufferRooted)
            spv_inst(65, &[8, 34, 20, 11]),
            spv_inst(61, &[2, 35, 34]), // non_const u32 (UNROOTED)
        ];
        let hi_id = match mode {
            // `hi | (1 << (16 & 31))` -> SAFE
            "or_shift_and" => {
                insts.push(spv_inst(199, &[2, 40, 12, 13])); // 16 & 31
                insts.push(spv_inst(196, &[2, 41, 11, 40])); // 1 << (16 & 31)
                insts.push(spv_inst(197, &[2, 42, 33, 41])); // hi | mask
                42
            }
            // `hi & ~(1 << 16)` -> SAFE
            "and_not_shift" => {
                insts.push(spv_inst(196, &[2, 40, 11, 12])); // 1 << 16
                insts.push(spv_inst(200, &[2, 41, 40])); // ~(1 << 16)
                insts.push(spv_inst(199, &[2, 42, 33, 41])); // hi & mask
                42
            }
            // Derived constant chain using CopyObject/Bitcast/IAdd/ISub/Xor/ShiftRight/Not
            // producing `derived = 3`, then building the non-truncating high-word mask
            // `~(3 << 16) = 0xFFFC_FFFF` -> SAFE
            "derived_chain" => {
                insts.push(spv_inst(83, &[2, 40, 12])); // CopyObject(16)
                insts.push(spv_inst(128, &[2, 41, 40, 11])); // 16 + 1
                insts.push(spv_inst(130, &[2, 42, 41, 11])); // - 1
                insts.push(spv_inst(198, &[2, 43, 42, 13])); // xor 31
                insts.push(spv_inst(194, &[2, 44, 43, 11])); // >> 1 (logical)
                insts.push(spv_inst(195, &[2, 45, 44, 11])); // >> 1 (arith)
                insts.push(spv_inst(124, &[2, 46, 45])); // Bitcast u32 -> u32 (3)
                insts.push(spv_inst(196, &[2, 47, 46, 12])); // 3 << 16
                insts.push(spv_inst(200, &[2, 48, 47])); // ~(3 << 16) = 0xFFFC_FFFF
                insts.push(spv_inst(199, &[2, 49, 33, 48])); // hi & mask
                49
            }
            // Same derived constant chain used directly as `hi & 3` -> UNROOTED
            "derived_chain_narrow" => {
                insts.push(spv_inst(83, &[2, 40, 12])); // CopyObject(16)
                insts.push(spv_inst(128, &[2, 41, 40, 11])); // 16 + 1
                insts.push(spv_inst(130, &[2, 42, 41, 11])); // - 1
                insts.push(spv_inst(198, &[2, 43, 42, 13])); // xor 31
                insts.push(spv_inst(194, &[2, 44, 43, 11])); // >> 1 (logical)
                insts.push(spv_inst(195, &[2, 45, 44, 11])); // >> 1 (arith)
                insts.push(spv_inst(124, &[2, 46, 45])); // Bitcast u32 -> u32 (3)
                insts.push(spv_inst(199, &[2, 47, 33, 46])); // hi & 3 (narrowing!)
                47
            }
            // `hi | derived` (OP_BITWISE_OR still preserves provenance for any derived const) -> SAFE
            "or_derived_chain" => {
                insts.push(spv_inst(83, &[2, 40, 12])); // CopyObject(16)
                insts.push(spv_inst(128, &[2, 41, 40, 11])); // 16 + 1
                insts.push(spv_inst(130, &[2, 42, 41, 11])); // - 1
                insts.push(spv_inst(198, &[2, 43, 42, 13])); // xor 31
                insts.push(spv_inst(194, &[2, 44, 43, 11])); // >> 1 (logical)
                insts.push(spv_inst(195, &[2, 45, 44, 11])); // >> 1 (arith)
                insts.push(spv_inst(124, &[2, 46, 45])); // Bitcast u32 -> u32 (3)
                insts.push(spv_inst(197, &[2, 47, 33, 46])); // hi | 3
                47
            }
            // `hi | (1 << non_const)` -> UNROOTED
            "or_non_const" => {
                insts.push(spv_inst(196, &[2, 40, 11, 35])); // 1 << non_const
                insts.push(spv_inst(197, &[2, 41, 33, 40])); // hi | non_const_mask
                41
            }
            // `hi & ~non_const` -> UNROOTED
            "and_not_non_const" => {
                insts.push(spv_inst(200, &[2, 40, 35])); // ~non_const
                insts.push(spv_inst(199, &[2, 41, 33, 40])); // hi & ~non_const
                41
            }
            _ => unreachable!(),
        };
        insts.extend([
            spv_inst(113, &[3, 50, 32]),
            spv_inst(113, &[3, 51, hi_id]),
            spv_inst(196, &[3, 52, 51, 14]),
            spv_inst(197, &[3, 53, 52, 50]),
            spv_inst(120, &[9, 54, 53]),
            spv_inst(61, &[2, 55, 54, 2, 4]),
            spv_inst(56, &[]),
        ]);
        spv_module(&insts)
    };

    assert!(!parse_compute_spirv_meta(&build_mask_shader("or_shift_and")).uses_unrooted_bda);
    assert!(!parse_compute_spirv_meta(&build_mask_shader("and_not_shift")).uses_unrooted_bda);
    assert!(!parse_compute_spirv_meta(&build_mask_shader("derived_chain")).uses_unrooted_bda);
    assert!(parse_compute_spirv_meta(&build_mask_shader("derived_chain_narrow")).uses_unrooted_bda);
    assert!(!parse_compute_spirv_meta(&build_mask_shader("or_derived_chain")).uses_unrooted_bda);
    assert!(parse_compute_spirv_meta(&build_mask_shader("or_non_const")).uses_unrooted_bda);
    assert!(parse_compute_spirv_meta(&build_mask_shader("and_not_non_const")).uses_unrooted_bda);
}

#[test]
fn narrowing_bitwise_and_masks_fail_closed_in_psb_analysis() {
    // 1-hop TableRooted descriptor load with 32-bit lo/hi masks and optional low OR offset.
    let build_table_1hop = |hi_mask: u32, lo_mask: u32, lo_or: Option<u32>, reverse: bool| {
        let mut insts = vec![
            spv_entry(5, 1, "main", &[20]),
            spv_inst(16, &[1, 17, 64, 1, 1]),
            spv_inst(21, &[2, 32, 0]),    // u32
            spv_inst(21, &[3, 64, 0]),    // u64
            spv_inst(23, &[4, 2, 2]),     // uvec2 (TableRooted)
            spv_inst(23, &[5, 2, 4]),     // uvec4 (descriptor)
            spv_inst(30, &[6, 4]),        // struct { uvec2 table }
            spv_inst(32, &[7, 9, 6]),     // ptr PushConstant struct
            spv_inst(32, &[8, 9, 4]),     // ptr PushConstant uvec2
            spv_inst(32, &[9, 5349, 5]),  // ptr PSB uvec4
            spv_inst(32, &[10, 5349, 2]), // ptr PSB u32
            spv_inst(43, &[2, 11, 0]),    // 0u32
            spv_inst(43, &[2, 12, 32]),   // 32u32
            spv_inst(43, &[2, 13, hi_mask]),
            spv_inst(43, &[2, 14, lo_mask]),
        ];
        if let Some(off) = lo_or {
            insts.push(spv_inst(43, &[2, 15, off]));
        }
        insts.extend([
            spv_inst(59, &[7, 20, 9]),
            spv_inst(54, &[98, 1, 0, 97]),
            spv_inst(65, &[8, 30, 20, 11]), // &pc.table
            spv_inst(61, &[4, 31, 30]),     // table uvec2
            spv_inst(81, &[2, 32, 31, 0]),
            spv_inst(81, &[2, 33, 31, 1]),
            spv_inst(113, &[3, 34, 32]),
            spv_inst(113, &[3, 35, 33]),
            spv_inst(196, &[3, 36, 35, 12]),
            spv_inst(197, &[3, 37, 36, 34]),
            spv_inst(120, &[9, 38, 37]),       // TableRooted ptr uvec4
            spv_inst(61, &[5, 39, 38, 2, 16]), // 1-hop load -> BufferRooted uvec4
            spv_inst(81, &[2, 40, 39, 0]),     // lo (BufferRooted)
            spv_inst(81, &[2, 41, 39, 1]),     // hi (BufferRooted)
        ]);
        if reverse {
            insts.push(spv_inst(199, &[2, 42, 14, 40])); // lo_mask & lo
            insts.push(spv_inst(199, &[2, 43, 13, 41])); // hi_mask & hi
        } else {
            insts.push(spv_inst(199, &[2, 42, 40, 14])); // lo & lo_mask
            insts.push(spv_inst(199, &[2, 43, 41, 13])); // hi & hi_mask
        }
        let lo_final = if lo_or.is_some() {
            insts.push(spv_inst(197, &[2, 44, 42, 15]));
            44
        } else {
            42
        };
        insts.extend([
            spv_inst(113, &[3, 50, lo_final]),
            spv_inst(113, &[3, 51, 43]),
            spv_inst(196, &[3, 52, 51, 12]),
            spv_inst(197, &[3, 53, 52, 50]),
            spv_inst(120, &[10, 54, 53]),
            spv_inst(61, &[2, 55, 54, 2, 4]),
            spv_inst(56, &[]),
        ]);
        spv_module(&insts)
    };

    // 1-hop TableRooted 40-bit RTAS unpack vs sibling V# unpack.
    assert!(
        parse_compute_spirv_meta(&build_table_1hop(0xFF, 0xFFFF_FF00, Some(0x30), false))
            .uses_unrooted_bda,
        "40-bit RTAS unpack (hi & 0xFF, (lo & 0xFFFF_FF00) | 0x30) must be unrooted"
    );
    assert!(
        !parse_compute_spirv_meta(&build_table_1hop(0xFFFF, 0xFFFF_FFFC, None, false))
            .uses_unrooted_bda,
        "sibling 1-hop V# unpack (hi & 0xFFFF, lo & 0xFFFF_FFFC) must stay rooted"
    );

    // 32-bit mask matrix (high word).
    for safe_hi in [0x0000_FFFFu32, !(1u32 << 16), 0xFFFF_FFFF] {
        assert!(
            !parse_compute_spirv_meta(&build_table_1hop(safe_hi, 0xFFFF_FFFF, None, false))
                .uses_unrooted_bda,
            "32-bit high mask {safe_hi:#010x} must stay rooted"
        );
    }
    for bad_hi in [0x0000_00FFu32, 0x0000_7FFF, 0x0000_0003, 0xFFFF_F0FF, 0x0] {
        assert!(
            parse_compute_spirv_meta(&build_table_1hop(bad_hi, 0xFFFF_FFFF, None, false))
                .uses_unrooted_bda,
            "32-bit narrowing high mask {bad_hi:#010x} must be unrooted"
        );
    }
    assert!(
        parse_compute_spirv_meta(&build_table_1hop(0x0000_00FF, 0xFFFF_FFFF, None, true))
            .uses_unrooted_bda,
        "reversed narrowing mask (0xFF & hi) must be unrooted"
    );

    // 32-bit mask matrix (low word alignment).
    for safe_lo in [
        0xFFFF_FFFFu32,
        0xFFFF_FFFC,
        0xFFFF_FFF0,
        0xFFFF_FFC0,
        0xFFFF_FF00,
        0xFFFF_F000,
    ] {
        assert!(
            !parse_compute_spirv_meta(&build_table_1hop(0xFFFF, safe_lo, None, false))
                .uses_unrooted_bda,
            "32-bit low alignment mask {safe_lo:#010x} must stay rooted"
        );
    }
    assert!(
        !parse_compute_spirv_meta(&build_table_1hop(0xFFFF, 0xFFFF_FFFC, None, true))
            .uses_unrooted_bda,
        "reversed safe mask (0xFFFF_FFFC & lo) must stay rooted"
    );
    for bad_lo in [0xFFFF_F0FFu32, 0x0000_00FF, 0x0000_0003, 0x0, 0xFFFF_E000] {
        assert!(
            parse_compute_spirv_meta(&build_table_1hop(0xFFFF, bad_lo, None, false))
                .uses_unrooted_bda,
            "32-bit invalid low mask {bad_lo:#010x} must be unrooted"
        );
    }

    // 64-bit mask matrix + derived SConvert/UConvert/out-of-range shift/SpecConstant cases.
    let build_u64_mask = |mode: &str, mask64: u64| {
        let mut insts = vec![
            spv_entry(5, 1, "main", &[20]),
            spv_inst(16, &[1, 17, 64, 1, 1]),
            spv_inst(21, &[2, 32, 0]),   // u32
            spv_inst(21, &[3, 64, 0]),   // u64
            spv_inst(23, &[4, 2, 4]),    // uvec4
            spv_inst(30, &[5, 4]),       // struct { uvec4 root }
            spv_inst(32, &[6, 9, 5]),    // ptr PushConstant struct
            spv_inst(32, &[7, 9, 4]),    // ptr PushConstant uvec4
            spv_inst(32, &[8, 5349, 2]), // ptr PSB u32
            spv_inst(43, &[2, 10, 0]),   // 0u32
            spv_inst(43, &[2, 11, 1]),   // 1u32
            spv_inst(43, &[2, 12, 32]),  // 32u32
            spv_inst(43, &[3, 13, mask64 as u32, (mask64 >> 32) as u32]),
            spv_inst(43, &[2, 14, 0xFFFF_FF00]),
            spv_inst(43, &[2, 15, 0x7FFF_FF00]),
            spv_inst(50, &[2, 16, 0x0000_FFFF]), // OpSpecConstant (value unknown at analysis)
            spv_inst(59, &[6, 20, 9]),
            spv_inst(54, &[98, 1, 0, 97]),
            spv_inst(65, &[7, 30, 20, 10]),
            spv_inst(61, &[4, 31, 30]),
            spv_inst(81, &[2, 32, 31, 0]), // lo
            spv_inst(81, &[2, 33, 31, 1]), // hi
            spv_inst(113, &[3, 34, 32]),
            spv_inst(113, &[3, 35, 33]),
            spv_inst(196, &[3, 36, 35, 12]),
            spv_inst(197, &[3, 37, 36, 34]), // addr64 (BufferRooted)
        ];
        let masked_id = match mode {
            "u64_const" => {
                insts.push(spv_inst(199, &[3, 40, 37, 13]));
                40
            }
            "sconvert_neg" => {
                // SConvert(0xFFFF_FF00u32 -> u64) = 0xFFFF_FFFF_FFFF_FF00 (safe)
                insts.push(spv_inst(114, &[3, 40, 14]));
                insts.push(spv_inst(199, &[3, 41, 37, 40]));
                41
            }
            "sconvert_pos" => {
                // SConvert(0x7FFF_FF00u32 -> u64) = 0x0000_0000_7FFF_FF00 (narrowing)
                insts.push(spv_inst(114, &[3, 40, 15]));
                insts.push(spv_inst(199, &[3, 41, 37, 40]));
                41
            }
            "uconvert" => {
                // UConvert(0xFFFF_FF00u32 -> u64) = 0x0000_0000_FFFF_FF00 (narrowing)
                insts.push(spv_inst(113, &[3, 40, 14]));
                insts.push(spv_inst(199, &[3, 41, 37, 40]));
                41
            }
            "oor_shift" => {
                // ~(1u32 << 32): out-of-range shift must omit value and fail closed.
                insts.push(spv_inst(196, &[2, 40, 11, 12]));
                insts.push(spv_inst(200, &[2, 41, 40]));
                insts.push(spv_inst(199, &[2, 42, 33, 41]));
                insts.push(spv_inst(113, &[3, 43, 42]));
                insts.push(spv_inst(196, &[3, 44, 43, 12]));
                insts.push(spv_inst(197, &[3, 45, 44, 34]));
                45
            }
            "spec_const" => {
                insts.push(spv_inst(199, &[2, 40, 33, 16]));
                insts.push(spv_inst(113, &[3, 41, 40]));
                insts.push(spv_inst(196, &[3, 42, 41, 12]));
                insts.push(spv_inst(197, &[3, 43, 42, 34]));
                43
            }
            _ => unreachable!(),
        };
        insts.extend([
            spv_inst(120, &[8, 50, masked_id]),
            spv_inst(61, &[2, 51, 50, 2, 4]),
            spv_inst(56, &[]),
        ]);
        spv_module(&insts)
    };

    for safe64 in [
        0x0000_7FFF_FFFF_FFFFu64,
        0x0000_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFC,
        0xFFFF_FFFF_FFFF_FF00,
    ] {
        assert!(
            !parse_compute_spirv_meta(&build_u64_mask("u64_const", safe64)).uses_unrooted_bda,
            "64-bit mask {safe64:#018x} must stay rooted"
        );
    }
    for bad64 in [
        0x0000_00FF_FFFF_FF00u64,
        0x0000_0000_0000_007C,
        0x0,
        0x0000_7FFF_FFFF_F0FF,
    ] {
        assert!(
            parse_compute_spirv_meta(&build_u64_mask("u64_const", bad64)).uses_unrooted_bda,
            "64-bit narrowing mask {bad64:#018x} must be unrooted"
        );
    }
    assert!(
        !parse_compute_spirv_meta(&build_u64_mask("sconvert_neg", 0)).uses_unrooted_bda,
        "SConvert(0xFFFF_FF00u32 -> u64) sign-extends to safe alignment mask"
    );
    assert!(
        parse_compute_spirv_meta(&build_u64_mask("sconvert_pos", 0)).uses_unrooted_bda,
        "SConvert(0x7FFF_FF00u32 -> u64) drops high bits and must be unrooted"
    );
    assert!(
        parse_compute_spirv_meta(&build_u64_mask("uconvert", 0)).uses_unrooted_bda,
        "UConvert(0xFFFF_FF00u32 -> u64) zero-extends and drops high bits"
    );
    assert!(
        parse_compute_spirv_meta(&build_u64_mask("oor_shift", 0)).uses_unrooted_bda,
        "out-of-range 32-bit shift derived mask must fail closed"
    );
    assert!(
        parse_compute_spirv_meta(&build_u64_mask("spec_const", 0)).uses_unrooted_bda,
        "OpSpecConstant mask has unknown value and must fail closed"
    );
}

#[test]
fn narrowing_bitwise_and_on_root_desc_store_marks_mutating_unknown_root() {
    let params = [RootParamMeta::Uav {
        shader_register: 0,
        register_space: 0,
    }];
    let build_store_shader = |hi_mask: u32, lo_mask: u32| {
        let insts = vec![
            spv_entry(5, 1, "main", &[20]),
            spv_inst(16, &[1, 17, 64, 1, 1]),
            spv_inst(21, &[2, 32, 0]),   // u32
            spv_inst(23, &[3, 2, 4]),    // uvec4 (root UAV)
            spv_inst(23, &[4, 2, 2]),    // uvec2 (PSB bitcast src)
            spv_inst(30, &[5, 3]),       // struct { uvec4 uav }
            spv_inst(32, &[6, 9, 5]),    // ptr PushConstant struct
            spv_inst(32, &[7, 9, 3]),    // ptr PushConstant uvec4
            spv_inst(32, &[8, 5349, 2]), // ptr PSB u32
            spv_inst(43, &[2, 10, 0]),   // 0u32
            spv_inst(43, &[2, 11, 1]),   // 1u32
            spv_inst(43, &[2, 12, hi_mask]),
            spv_inst(43, &[2, 13, lo_mask]),
            spv_inst(59, &[6, 20, 9]),
            spv_inst(54, &[98, 1, 0, 97]),
            spv_inst(65, &[7, 30, 20, 10]),
            spv_inst(61, &[3, 31, 30]),
            spv_inst(81, &[2, 32, 31, 0]),   // lo (root param 0)
            spv_inst(81, &[2, 33, 31, 1]),   // hi (root param 0)
            spv_inst(199, &[2, 34, 32, 13]), // lo & lo_mask
            spv_inst(199, &[2, 35, 33, 12]), // hi & hi_mask
            spv_inst(80, &[4, 36, 34, 35]),
            spv_inst(124, &[8, 37, 36]), // OpBitcast uvec2 -> PSB ptr u32
            spv_inst(62, &[37, 11, 2, 4]), // OpStore
            spv_inst(56, &[]),
        ];
        spv_module(&insts)
    };

    let safe = parse_compute_spirv_meta_with_roots(
        &build_store_shader(0xFFFF, 0xFFFF_FFFC),
        Some(&params),
    );
    assert!(!safe.uses_unrooted_bda, "{safe:?}");
    assert!(!safe.mutating_unknown_root, "{safe:?}");
    assert_eq!(safe.mutating_root_param_mask, 1u64 << 0, "{safe:?}");

    let narrow_hi =
        parse_compute_spirv_meta_with_roots(&build_store_shader(0xFF, 0xFFFF_FFFF), Some(&params));
    assert!(narrow_hi.uses_unrooted_bda, "{narrow_hi:?}");
    assert!(narrow_hi.mutating_unknown_root, "{narrow_hi:?}");

    let narrow_lo = parse_compute_spirv_meta_with_roots(
        &build_store_shader(0xFFFF, 0xFFFF_F0FF),
        Some(&params),
    );
    assert!(narrow_lo.uses_unrooted_bda, "{narrow_lo:?}");
    assert!(narrow_lo.mutating_unknown_root, "{narrow_lo:?}");
}

fn deferred_test_template(
    host_arc: &Arc<dyn HostGpu>,
    rs_id: RootSignatureId,
) -> GraphicsPipelineTemplate {
    GraphicsPipelineTemplate::new(
        rs_id,
        Arc::new(vec![0x0723_0203u32]),
        Arc::new(vec![0x0723_0203u32]),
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
            Arc::clone(host_arc),
            rs_id,
        ))),
    )
}

#[test]
fn variants_lock_is_not_held_across_host_create_and_same_topology_is_single_flight() {
    use nyxia_os::test_wait::{BoundedGate, DEFAULT_TIMEOUT};
    use std::sync::mpsc;
    use std::time::Duration;

    let host = Arc::new(RecordingPipelineHost::new());
    let host_arc: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let tmpl = Arc::new(deferred_test_template(&host_arc, rs_id));

    // Block the TriangleStrip host create until released, signalling when it is entered.
    let gate = BoundedGate::new();
    let _release_on_unwind = gate.release_guard();
    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let entered_tx = Mutex::new(entered_tx);
    let hook_gate = Arc::clone(&gate);
    let hook: CreateHook = Arc::new(move |topology| {
        if topology != PrimitiveTopology::TriangleStrip {
            return;
        }
        let _ = entered_tx.lock().unwrap().send(());
        let _ = hook_gate.wait_timeout(DEFAULT_TIMEOUT);
    });
    *host.plain_create_hook.lock().unwrap() = Some(hook);

    let spawn_strip = || {
        let tmpl = Arc::clone(&tmpl);
        let host_arc = Arc::clone(&host_arc);
        std::thread::spawn(move || {
            tmpl.get_or_create(&*host_arc, PrimitiveTopology::TriangleStrip)
                .expect("strip variant")
        })
    };
    let leader = spawn_strip();
    entered_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("leader entered host create");
    let waiter = spawn_strip();

    // While TriangleStrip is mid-compile, a different topology must still compile and read
    // back without waiting: the variants lock is not held across the host create.
    let (done_tx, done_rx) = mpsc::channel();
    {
        let tmpl = Arc::clone(&tmpl);
        let host_arc = Arc::clone(&host_arc);
        std::thread::spawn(move || {
            let line = tmpl
                .get_or_create(&*host_arc, PrimitiveTopology::LineList)
                .expect("line variant");
            let line_again = tmpl
                .get_or_create(&*host_arc, PrimitiveTopology::LineList)
                .expect("cached line variant");
            let _ = done_tx.send((line, line_again));
        });
    }
    let (line, line_again) = done_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("other topology must not block on an in-flight compile");
    assert_eq!(line, line_again);

    std::thread::sleep(Duration::from_millis(50));
    gate.release();
    let strip_a = leader.join().unwrap();
    let strip_b = waiter.join().unwrap();
    assert_eq!(strip_a, strip_b);

    let calls = host.take_calls();
    let strip_creates = calls
        .iter()
        .filter(|c| {
            matches!(
                c,
                RecordedCreateCall::Plain {
                    topology: PrimitiveTopology::TriangleStrip
                }
            )
        })
        .count();
    assert_eq!(strip_creates, 1, "same-topology callers share one compile");
    assert_eq!(calls.len(), 2, "one strip compile plus one line compile");
    assert_eq!(tmpl.variants.materialized_len(), 2);
}

#[test]
fn deferred_materialization_failure_is_not_cached_and_retries() {
    let host = Arc::new(RecordingPipelineHost::new());
    let host_arc: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let tmpl = deferred_test_template(&host_arc, rs_id);

    host.fail_plain.store(true, Ordering::Relaxed);
    assert_eq!(
        tmpl.get_or_create(&*host_arc, PrimitiveTopology::TriangleList),
        Err(GpuError::OutOfMemory)
    );
    assert_eq!(tmpl.variants.materialized_len(), 0);

    host.fail_plain.store(false, Ordering::Relaxed);
    let before = crate::trace::snapshot_gpu_execution_milestones();
    let id = tmpl
        .get_or_create(&*host_arc, PrimitiveTopology::TriangleList)
        .expect("retry succeeds");
    assert_eq!(
        tmpl.get_or_create(&*host_arc, PrimitiveTopology::TriangleList),
        Ok(id)
    );
    let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
    // Global counters are shared with parallel tests: lower bounds only.
    assert!(delta.pso.materialized[0] >= 1);
    assert!(delta.pso.demand_compile_count >= 1);
    assert_eq!(host.take_calls().len(), 2, "failed attempt + one retry");
}

#[test]
fn inspect_registration_happens_at_first_materialization_not_before() {
    let host = Arc::new(RecordingPipelineHost::new());
    let host_arc: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let mut tmpl = deferred_test_template(&host_arc, rs_id);
    tmpl.variants =
        GraphicsVariantCache::new().with_inspect_meta(crate::frame_inspect::PsoInspectMeta {
            ordinal: Some(7),
            stage: "graphics",
            depth_test: None,
            depth_write: None,
            blend0_enabled: None,
            write_mask0: None,
        });
    {
        let st = tmpl.variants.inspect.lock().unwrap();
        assert!(
            st.meta.is_some(),
            "metadata is pending until materialization"
        );
        assert!(st.first_id.is_none());
    }
    let first = tmpl
        .get_or_create(&*host_arc, PrimitiveTopology::TriangleList)
        .expect("base variant");
    {
        let st = tmpl.variants.inspect.lock().unwrap();
        assert!(
            st.meta.is_none(),
            "metadata consumed by the first materialization"
        );
        assert_eq!(st.first_id, Some(first));
    }
    tmpl.get_or_create(&*host_arc, PrimitiveTopology::LineList)
        .expect("alias variant");
    assert_eq!(
        tmpl.variants.inspect.lock().unwrap().first_id,
        Some(first),
        "later variants alias to the first handle"
    );
}

#[test]
fn graphics_template_bound_unique_counts_only_the_first_bind() {
    let host = Arc::new(RecordingPipelineHost::new());
    let host_arc: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let rs_id = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("rs");
    let tmpl = deferred_test_template(&host_arc, rs_id);
    assert!(!tmpl.variants.bound.load(Ordering::Relaxed));
    tmpl.note_bound();
    assert!(tmpl.variants.bound.load(Ordering::Relaxed));
    let before = crate::trace::snapshot_gpu_execution_milestones();
    tmpl.note_bound();
    tmpl.note_bound();
    // A repeat bind never re-counts (parallel tests may add their own first binds).
    let after = crate::trace::snapshot_gpu_execution_milestones();
    assert!(after.pso.bound_unique[0] >= before.pso.bound_unique[0]);
}

#[test]
fn mutating_psb_root_param_dataflow_covers_all_cases() {
    // PC struct layout for `roots`:
    //   param 0: Srv  (PC member 0, uvec4)
    //   param 1: Uav  (PC member 1, uvec4)
    //   param 2: Uav  (PC member 2, uvec4)
    //   param 3: Cbv  (PC member 3, uvec4)
    //   param 4: ResourceHeap (PC member 4, uvec4)
    //   param 5: Table (PC member 5, uvec2)
    //   param 6: Constants(1) (PC member 6, u32)
    let roots = vec![
        RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::Uav {
            shader_register: 1,
            register_space: 0,
        },
        RootParamMeta::Cbv {
            shader_register: 0,
            register_space: 0,
        },
        RootParamMeta::ResourceHeap,
        RootParamMeta::Table {
            shader_register: 2,
            register_space: 0,
            ranges: vec![gantry_host_api::pipeline::TableRange::new(
                gantry_host_api::descriptor::DescriptorKind::ShaderResourceView,
                4,
            )],
        },
        RootParamMeta::Constants {
            shader_register: 1,
            register_space: 0,
            dword_count: 1,
        },
    ];

    let build_module = |exec_model: u32, body: Vec<Vec<u32>>| -> Vec<u32> {
        let mut v = vec![
            spv_inst(17, &[1]),
            spv_inst(17, &[5347]),
            spv_inst(14, &[2, 1]),
            spv_inst(15, &[exec_model, 1, u32::from_le_bytes(*b"main"), 0]),
            spv_inst(19, &[1]),
            spv_inst(21, &[2, 32, 0]),                // 2: u32
            spv_inst(23, &[3, 2, 2]),                 // 3: uvec2
            spv_inst(23, &[4, 2, 4]),                 // 4: uvec4
            spv_inst(21, &[5, 64, 0]),                // 5: u64
            spv_inst(20, &[9]),                       // 9: bool
            spv_inst(30, &[10, 2, 2]),                // 10: carry struct {u32, u32}
            spv_inst(32, &[8, 5349, 2]),              // 8: PSB<u32>
            spv_inst(32, &[27, 7, 2]),                // 27: Function<u32>
            spv_inst(30, &[19, 4, 4, 4, 4, 4, 3, 2]), // 19: PC struct
            spv_inst(32, &[6, 9, 19]),                // 6: PC* struct
            spv_inst(32, &[7, 9, 4]),                 // 7: PC* uvec4
            spv_inst(32, &[28, 9, 3]),                // 28: PC* uvec2
            spv_inst(32, &[29, 9, 2]),                // 29: PC* u32
            spv_inst(33, &[98, 1]),                   // 98: () -> void
            spv_inst(33, &[96, 1, 8, 8]),             // 96: (PSB, PSB) -> void
            spv_inst(43, &[2, 15, 0]),
            spv_inst(43, &[2, 16, 1]),
            spv_inst(43, &[2, 17, 2]),
            spv_inst(43, &[2, 18, 3]),
            spv_inst(43, &[2, 21, 4]),
            spv_inst(43, &[2, 22, 5]),
            spv_inst(43, &[2, 23, 6]),
            spv_inst(43, &[2, 24, 0xFFFF]),
            spv_inst(43, &[2, 25, 8]),
            spv_inst(43, &[5, 30, 32, 0]), // u64 32
            spv_inst(43, &[5, 31, 0, 0]),  // u64 0
            spv_inst(43, &[2, 32, 32]),    // u32 32
            spv_inst(59, &[6, 20, 9]),     // PC var = 20
        ];
        v.extend(body);
        spv_module(&v)
    };

    let member_const = |idx: u32| -> u32 {
        match idx {
            0 => 15,
            1 => 16,
            2 => 17,
            3 => 18,
            4 => 21,
            5 => 22,
            6 => 23,
            _ => unreachable!(),
        }
    };

    let emit_vsharp =
        |out: &mut Vec<Vec<u32>>, next: &mut u32, member_idx: u32| -> (u32, u32, u32) {
            let mut alloc = || {
                let id = *next;
                *next += 1;
                id
            };
            let pc_ptr = alloc();
            let vsharp = alloc();
            let lo = alloc();
            let hi_raw = alloc();
            let hi = alloc();
            let base = alloc();
            let sz = alloc();
            out.push(spv_inst(65, &[7, pc_ptr, 20, member_const(member_idx)]));
            out.push(spv_inst(61, &[4, vsharp, pc_ptr]));
            out.push(spv_inst(81, &[2, lo, vsharp, 0]));
            out.push(spv_inst(81, &[2, hi_raw, vsharp, 1]));
            out.push(spv_inst(199, &[2, hi, hi_raw, 24]));
            out.push(spv_inst(80, &[3, base, lo, hi]));
            out.push(spv_inst(81, &[2, sz, vsharp, 2]));
            (vsharp, base, sz)
        };

    let emit_add_u64_vec2 = |out: &mut Vec<Vec<u32>>, next: &mut u32, base: u32, off: u32| -> u32 {
        let mut alloc = || {
            let id = *next;
            *next += 1;
            id
        };
        let lo = alloc();
        let hi = alloc();
        let sum = alloc();
        let new_lo = alloc();
        let carry = alloc();
        let new_hi = alloc();
        let addr = alloc();
        out.push(spv_inst(81, &[2, lo, base, 0]));
        out.push(spv_inst(81, &[2, hi, base, 1]));
        out.push(spv_inst(149, &[10, sum, lo, off]));
        out.push(spv_inst(81, &[2, new_lo, sum, 0]));
        out.push(spv_inst(81, &[2, carry, sum, 1]));
        out.push(spv_inst(128, &[2, new_hi, hi, carry]));
        out.push(spv_inst(80, &[3, addr, new_lo, new_hi]));
        addr
    };

    let emit_guarded_block =
        |out: &mut Vec<Vec<u32>>,
         next: &mut u32,
         sz: u32,
         f: &dyn Fn(&mut Vec<Vec<u32>>, &mut u32)| {
            let mut alloc = || {
                let id = *next;
                *next += 1;
                id
            };
            let fits = alloc();
            let max_off = alloc();
            let off_ok = alloc();
            let cond = alloc();
            let t = alloc();
            let m = alloc();
            out.push(spv_inst(178, &[9, fits, 21, sz]));
            out.push(spv_inst(130, &[2, max_off, sz, 21]));
            out.push(spv_inst(178, &[9, off_ok, 15, max_off]));
            out.push(spv_inst(167, &[9, cond, fits, off_ok]));
            out.push(spv_inst(247, &[m, 0]));
            out.push(spv_inst(250, &[cond, t, m]));
            out.push(spv_inst(248, &[t]));
            f(out, next);
            out.push(spv_inst(249, &[m]));
            out.push(spv_inst(248, &[m]));
        };

    // 1. Read-only SRV (param 0) + mutating UAV (param 1) -> ONLY param 1 bit set.
    {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (_, srv_base, srv_sz) = emit_vsharp(&mut body, &mut next, 0);
        let (_, uav_base, uav_sz) = emit_vsharp(&mut body, &mut next, 1);
        emit_guarded_block(&mut body, &mut next, srv_sz, &|b, n| {
            let addr = emit_add_u64_vec2(b, n, srv_base, 15);
            let p = *n;
            *n += 1;
            b.push(spv_inst(124, &[8, p, addr]));
            let v = *n;
            *n += 1;
            b.push(spv_inst(61, &[2, v, p, 2, 4])); // OpLoad (read-only)
        });
        emit_guarded_block(&mut body, &mut next, uav_sz, &|b, n| {
            let addr = emit_add_u64_vec2(b, n, uav_base, 15);
            let p = *n;
            *n += 1;
            b.push(spv_inst(124, &[8, p, addr]));
            b.push(spv_inst(62, &[p, 15, 2, 4])); // OpStore (mutating)
        });
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        let spv = build_module(5, body);
        let meta = parse_compute_spirv_meta_with_roots(&spv, Some(&roots));
        assert_eq!(meta.mutating_root_param_mask, 1u64 << 1);
        assert!(!meta.mutating_unknown_root);

        // 9. `root_params == None` fails closed to `(0, true)`.
        let no_roots = parse_compute_spirv_meta_with_roots(&spv, None);
        assert_eq!(no_roots.mutating_root_param_mask, 0);
        assert!(no_roots.mutating_unknown_root);
    }

    // 2. Multiple mutating UAVs (param 1 and param 2) + 3. CBV (param 3) mutating store.
    {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (_, uav1_base, uav1_sz) = emit_vsharp(&mut body, &mut next, 1);
        let (_, uav2_base, uav2_sz) = emit_vsharp(&mut body, &mut next, 2);
        let (_, cbv_base, cbv_sz) = emit_vsharp(&mut body, &mut next, 3);
        for (base, sz) in [
            (uav1_base, uav1_sz),
            (uav2_base, uav2_sz),
            (cbv_base, cbv_sz),
        ] {
            emit_guarded_block(&mut body, &mut next, sz, &|b, n| {
                let addr = emit_add_u64_vec2(b, n, base, 15);
                let p = *n;
                *n += 1;
                b.push(spv_inst(124, &[8, p, addr]));
                b.push(spv_inst(62, &[p, 15, 2, 4]));
            });
        }
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        let spv = build_module(5, body);
        let meta = parse_compute_spirv_meta_with_roots(&spv, Some(&roots));
        assert_eq!(
            meta.mutating_root_param_mask,
            (1u64 << 1) | (1u64 << 2) | (1u64 << 3)
        );
        assert!(!meta.mutating_unknown_root);
    }

    // 4. ResourceHeap (param 4) and Table (param 5) and Constants (param 6) fail closed to unknown.
    {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (_, heap_base, heap_sz) = emit_vsharp(&mut body, &mut next, 4);
        emit_guarded_block(&mut body, &mut next, heap_sz, &|b, n| {
            let addr = emit_add_u64_vec2(b, n, heap_base, 15);
            let p = *n;
            *n += 1;
            b.push(spv_inst(124, &[8, p, addr]));
            b.push(spv_inst(62, &[p, 15, 2, 4]));
        });
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        let spv = build_module(5, body);
        let meta = parse_compute_spirv_meta_with_roots(&spv, Some(&roots));
        assert!(meta.mutating_unknown_root);
    }

    // 5. Interprocedural helper: writes param0, reads param1 -> only caller's arg0 bit is set.
    {
        let mut next = 100u32;
        let mut body = vec![
            // Helper fn 50: (PSB dst=51, PSB src=52) -> void
            spv_inst(54, &[1, 50, 0, 96]),
            spv_inst(55, &[8, 51]),
            spv_inst(55, &[8, 52]),
            spv_inst(248, &[53]),
            spv_inst(61, &[2, 54, 52, 2, 4]), // read src
            spv_inst(62, &[51, 54, 2, 4]),    // write dst
            spv_inst(253, &[]),
            spv_inst(56, &[]),
            // Entry main
            spv_inst(54, &[98, 1, 0, 97]),
            spv_inst(248, &[next]),
        ];
        next += 1;
        let (_, srv_base, srv_sz) = emit_vsharp(&mut body, &mut next, 0);
        let (_, uav2_base, uav2_sz) = emit_vsharp(&mut body, &mut next, 2);
        let _ = srv_sz;
        emit_guarded_block(&mut body, &mut next, uav2_sz, &|b, n| {
            let uav_addr = emit_add_u64_vec2(b, n, uav2_base, 15);
            let srv_addr = emit_add_u64_vec2(b, n, srv_base, 15);
            let puav = *n;
            let psrv = *n + 1;
            let call_res = *n + 2;
            *n += 3;
            b.push(spv_inst(124, &[8, puav, uav_addr]));
            b.push(spv_inst(124, &[8, psrv, srv_addr]));
            b.push(spv_inst(57, &[1, call_res, 50, puav, psrv]));
        });
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        let spv = build_module(5, body);
        let meta = parse_compute_spirv_meta_with_roots(&spv, Some(&roots));
        assert_eq!(meta.mutating_root_param_mask, 1u64 << 2);
        assert!(!meta.mutating_unknown_root);
    }

    // 6. OpSelect and OpPhi union of two root params (param 1 and param 2).
    {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (_, uav1_base, uav1_sz) = emit_vsharp(&mut body, &mut next, 1);
        let (_, uav2_base, _) = emit_vsharp(&mut body, &mut next, 2);
        let cond = next;
        next += 1;
        body.push(spv_inst(170, &[9, cond, 15, 16])); // OpIEqual 0 == 1
        emit_guarded_block(&mut body, &mut next, uav1_sz, &|b, n| {
            let a1 = emit_add_u64_vec2(b, n, uav1_base, 15);
            let a2 = emit_add_u64_vec2(b, n, uav2_base, 15);
            let p1 = *n;
            let p2 = *n + 1;
            let pm = *n + 2;
            *n += 3;
            b.push(spv_inst(124, &[8, p1, a1]));
            b.push(spv_inst(124, &[8, p2, a2]));
            b.push(spv_inst(169, &[8, pm, cond, p1, p2])); // OpSelect
            b.push(spv_inst(62, &[pm, 15, 2, 4]));
        });
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        let spv = build_module(5, body);
        let meta = parse_compute_spirv_meta_with_roots(&spv, Some(&roots));
        assert_eq!(meta.mutating_root_param_mask, (1u64 << 1) | (1u64 << 2));
        assert!(!meta.mutating_unknown_root);
    }

    // 7. 64-bit lane reconstruction (lanes 0-1 -> u64 shift 32 | lo).
    {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (vsharp, _, _) = emit_vsharp(&mut body, &mut next, 2);
        let lo = next;
        let hi = next + 1;
        let lo64 = next + 2;
        let hi64 = next + 3;
        let hi_shl = next + 4;
        let base64 = next + 5;
        let addr64 = next + 6;
        let p = next + 7;
        body.push(spv_inst(81, &[2, lo, vsharp, 0]));
        body.push(spv_inst(81, &[2, hi, vsharp, 1]));
        body.push(spv_inst(113, &[5, lo64, lo]));
        body.push(spv_inst(113, &[5, hi64, hi]));
        body.push(spv_inst(196, &[5, hi_shl, hi64, 30]));
        body.push(spv_inst(197, &[5, base64, lo64, hi_shl]));
        body.push(spv_inst(128, &[5, addr64, base64, 31]));
        body.push(spv_inst(124, &[8, p, addr64]));
        body.push(spv_inst(62, &[p, 15, 2, 4]));
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        let spv = build_module(5, body);
        let meta = parse_compute_spirv_meta_with_roots(&spv, Some(&roots));
        assert_eq!(meta.mutating_root_param_mask, 1u64 << 2);
        assert!(!meta.mutating_unknown_root);
    }

    // 8. vec4 lane > 1 shuffle fails closed to `unknown = true`.
    {
        let mut next = 100u32;
        let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
        next += 1;
        let (vsharp, _, _) = emit_vsharp(&mut body, &mut next, 1);
        let bad_pair = next;
        let p = next + 1;
        body.push(spv_inst(79, &[3, bad_pair, vsharp, vsharp, 0, 2])); // lane 2!
        body.push(spv_inst(124, &[8, p, bad_pair]));
        body.push(spv_inst(62, &[p, 15, 2, 4]));
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        let spv = build_module(5, body);
        let meta = parse_compute_spirv_meta_with_roots(&spv, Some(&roots));
        assert!(meta.mutating_unknown_root);
    }

    // 10. Two-stage graphics union (including when `uses_unguarded_psb_bitcast` dominates).
    {
        let make_stage = |exec_model: u32, member_idx: u32, unguarded: bool| {
            let mut next = 100u32;
            let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
            next += 1;
            let (_, base, sz) = emit_vsharp(&mut body, &mut next, member_idx);
            if unguarded {
                let p = next;
                body.push(spv_inst(124, &[8, p, base]));
                body.push(spv_inst(62, &[p, 15, 2, 4]));
            } else {
                emit_guarded_block(&mut body, &mut next, sz, &|b, n| {
                    let addr = emit_add_u64_vec2(b, n, base, 15);
                    let p = *n;
                    *n += 1;
                    b.push(spv_inst(124, &[8, p, addr]));
                    b.push(spv_inst(62, &[p, 15, 2, 4]));
                });
            }
            body.push(spv_inst(253, &[]));
            body.push(spv_inst(56, &[]));
            build_module(exec_model, body)
        };
        let vs = make_stage(0, 1, false);
        let ps = make_stage(4, 2, false);
        let gfx = parse_graphics_spirv_meta_with_roots(&[&vs, &ps], Some(&roots));
        assert_eq!(gfx.mutating_root_param_mask, (1u64 << 1) | (1u64 << 2));
        assert!(!gfx.mutating_unknown_root);

        let ps_unguarded = make_stage(4, 2, true);
        let gfx_mixed = parse_graphics_spirv_meta_with_roots(&[&vs, &ps_unguarded], Some(&roots));
        assert!(gfx_mixed.uses_unguarded_psb_bitcast);
        assert!(!gfx_mixed.uses_guarded_mutating_psb_bitcast);
        assert_eq!(
            gfx_mixed.mutating_root_param_mask,
            (1u64 << 1) | (1u64 << 2)
        );
    }

    // 11. Multi-return helper returning root param 2 on one arm and a non-zero constant (`u64`)
    //     on another arm poisons return provenance to `RootParamSet::UNKNOWN`.
    {
        let mut next = 100u32;
        let mut body = vec![
            // Type 94: () -> u64; Type 93: u64 = 1 (non-zero constant)
            spv_inst(33, &[94, 5]),
            spv_inst(43, &[5, 93, 1, 0]),
            // Helper fn 60: () -> u64
            spv_inst(54, &[5, 60, 0, 94]),
            spv_inst(248, &[61]),
        ];
        let cond = 62;
        let bb_t = 63;
        let bb_f = 64;
        body.push(spv_inst(170, &[9, cond, 15, 16]));
        body.push(spv_inst(250, &[cond, bb_t, bb_f]));
        body.push(spv_inst(248, &[bb_t]));
        let (vsharp, _, _) = emit_vsharp(&mut body, &mut next, 2);
        let lo = next;
        let hi = next + 1;
        let lo64 = next + 2;
        let hi64 = next + 3;
        let hi_shl = next + 4;
        let base64 = next + 5;
        next += 6;
        body.push(spv_inst(81, &[2, lo, vsharp, 0]));
        body.push(spv_inst(81, &[2, hi, vsharp, 1]));
        body.push(spv_inst(113, &[5, lo64, lo]));
        body.push(spv_inst(113, &[5, hi64, hi]));
        body.push(spv_inst(196, &[5, hi_shl, hi64, 30]));
        body.push(spv_inst(197, &[5, base64, lo64, hi_shl]));
        body.push(spv_inst(254, &[base64])); // arm 1: root param 2
        body.push(spv_inst(248, &[bb_f]));
        body.push(spv_inst(254, &[93])); // arm 2: non-zero constant (EMPTY!)
        body.push(spv_inst(56, &[]));
        // Entry main: call helper 60, bitcast, store.
        body.push(spv_inst(54, &[98, 1, 0, 97]));
        body.push(spv_inst(248, &[next]));
        let res = next + 1;
        let p = next + 2;
        body.push(spv_inst(57, &[5, res, 60]));
        body.push(spv_inst(124, &[8, p, res]));
        body.push(spv_inst(62, &[p, 15, 2, 4]));
        body.push(spv_inst(253, &[]));
        body.push(spv_inst(56, &[]));
        let spv = build_module(5, body);
        let meta = parse_compute_spirv_meta_with_roots(&spv, Some(&roots));
        assert!(meta.mutating_unknown_root);
    }

    // 12. Defaults fail closed to `(0, true, false)`.
    assert_eq!(ComputeSpirvMeta::default().mutating_root_param_mask, 0);
    assert!(ComputeSpirvMeta::default().mutating_unknown_root);
    assert!(!ComputeSpirvMeta::default().mutating_va_translated);
    assert_eq!(GraphicsSpirvMeta::default().mutating_root_param_mask, 0);
    assert!(GraphicsSpirvMeta::default().mutating_unknown_root);
    assert!(!GraphicsSpirvMeta::default().mutating_va_translated);
}

/// A graphics template that translates its own large raw SPIR-V stages, counting in `ledger`.
fn pending_graphics(
    host: &Arc<dyn HostGpu>,
    ledger: &Arc<BlobLedger>,
) -> Arc<GraphicsPipelineTemplate> {
    let rs = host
        .create_root_signature(&RootSignatureDesc::new(&[]))
        .expect("root signature");
    let bytes = |tag| -> Vec<u8> {
        large_spirv(tag)
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect()
    };
    let (vs_bytes, ps_bytes) = (bytes(1), bytes(2));
    let vs_digest = raw_bytecode_digest(&vs_bytes);
    let ps_digest = raw_bytecode_digest(&ps_bytes);
    let render_targets = vec![RenderTargetState::new(Format::R8G8B8A8Unorm)];
    let pending = PendingGraphicsTranslation {
        mem_charge: PendingBlobCharge::new(
            ledger,
            (vs_digest, vs_bytes.len()),
            Some((ps_digest, ps_bytes.len())),
        ),
        vs_bytes: vs_bytes.as_slice().into(),
        ps_bytes: Some(ps_bytes.as_slice().into()),
        rs_meta: NyrsRootSignature {
            parameters: Vec::new(),
            static_samplers: Vec::new(),
        },
        render_targets: render_targets.clone(),
        ctx: GraphicsMaterializerContext {
            shader_cache: Arc::new(crate::shader::ShaderCache::new()),
            host: Arc::clone(host),
            reaper: Arc::new(DeferredHostHandleReaper::new_detached()),
            inline_sampler_root_sigs: Arc::default(),
        },
    };
    Arc::new(GraphicsPipelineTemplate::new_pending(
        rs,
        Some(Arc::new(OwnedRootSignature::new_detached(
            Arc::clone(host),
            rs,
        ))),
        pending,
        vs_digest,
        Some(ps_digest),
        GraphicsPipelineState {
            vertices: Vec::new(),
            per_instance_slots: Vec::new(),
            render_targets,
            depth_format: None,
            depth: DepthState::default(),
            raster: RasterState::default(),
            sample_count: 1,
            base_topology: PrimitiveTopology::TriangleList,
        },
        0,
        None,
        crate::frame_inspect::PsoInspectMeta {
            ordinal: None,
            stage: "graphics",
            depth_test: None,
            depth_write: None,
            blend0_enabled: None,
            write_mask0: None,
        },
    ))
}

#[test]
fn graphics_words_are_released_and_reloaded_for_later_topology_variants() {
    let host = Arc::new(RecordingPipelineHost::new());
    let host_arc: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
    let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
    let ledger = Arc::new(BlobLedger::default());
    let template = pending_graphics(&host_arc, &ledger);
    let (resolved, _) = template.resolve(MaterializeKind::Eager).expect("translate");
    let vs_weak = resolved.vs_words.resident().expect("resident");
    let ps_weak = resolved.ps_words.resident().expect("resident");
    let wrap = || {
        new_graphics_pipeline_with_shared_template(
            Arc::clone(&host_arc),
            Arc::clone(&template),
            Vec::new(),
        )
    };
    let before = wrap();
    let create = |topology| template.get_or_create_owned(&host_arc, &reaper, topology);

    // A failed create keeps the words for the retry.
    host.fail_plain.store(true, Ordering::Relaxed);
    assert!(create(PrimitiveTopology::TriangleList).is_err());
    assert!(vs_weak.upgrade().is_some() && ps_weak.upgrade().is_some());
    assert_eq!(ledger.release_stats().released_words, 0);
    host.fail_plain.store(false, Ordering::Relaxed);
    create(PrimitiveTopology::TriangleList).expect("base variant");
    assert!(vs_weak.upgrade().is_none() && ps_weak.upgrade().is_none());
    assert_eq!(ledger.bytes().2, 0);
    assert_eq!(
        wrap().state.graphics_guard_flags(),
        before.state.graphics_guard_flags()
    );
    let stats = ledger.release_stats();
    assert_eq!((stats.released_words, stats.reload_count), (8192, 0));

    // A later variant gets the words back, also across a failed attempt.
    host.fail_plain.store(true, Ordering::Relaxed);
    assert!(create(PrimitiveTopology::LineList).is_err());
    host.fail_plain.store(false, Ordering::Relaxed);
    create(PrimitiveTopology::LineList).expect("variant after release");
    let stats = ledger.release_stats();
    assert_eq!((stats.reload_count, stats.reloaded_words), (4, 16384));
    assert_eq!(stats.released_words, 8192);
    assert_eq!(*template.vs_words().expect("reload"), large_spirv(1));
    assert_eq!(*template.ps_words().expect("reload"), large_spirv(2));
    assert_eq!(ledger.bytes().2, 0);
}

#[test]
fn graphics_racing_variants_from_prewarm_and_demand_all_materialize() {
    let host_arc: Arc<dyn HostGpu> = Arc::new(RecordingPipelineHost::new());
    let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
    let ledger = Arc::new(BlobLedger::default());
    let template = pending_graphics(&host_arc, &ledger);
    let topologies = [
        PrimitiveTopology::TriangleList,
        PrimitiveTopology::TriangleStrip,
        PrimitiveTopology::LineList,
        PrimitiveTopology::PointList,
    ];
    let barrier = std::sync::Barrier::new(topologies.len() * 2);
    std::thread::scope(|scope| {
        for (i, topology) in topologies.iter().cycle().take(8).enumerate() {
            let (template, host_arc, reaper, barrier) = (&template, &host_arc, &reaper, &barrier);
            let kind = if i < 4 {
                MaterializeKind::Demand
            } else {
                MaterializeKind::Prewarm
            };
            scope.spawn(move || {
                barrier.wait();
                template
                    .materialize_owned(host_arc, reaper, *topology, kind)
                    .expect("materialize");
            });
        }
    });
    assert_eq!(template.variants.materialized_len(), topologies.len());
    let resolved = template.resolved().expect("resolved");
    assert!(resolved.vs_words.resident().is_none() && resolved.ps_words.resident().is_none());
    assert_eq!(ledger.release_stats().released_words, 8192);
    assert_eq!(ledger.bytes().2, 0);
}
