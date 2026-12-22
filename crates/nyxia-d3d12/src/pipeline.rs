//! `ID3D12PipelineState` COM object for Compute and Graphics PSOs (with per-topology variants).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

use gantry_host_api::pipeline::{
    DepthState, GraphicsPipelineDesc, GraphicsPipelineDescEx, PrimitiveTopology, RasterState,
    RenderTargetState, ShaderCode, ShaderDesc, ShaderStage, VertexElement,
};
use gantry_host_api::resource::Format;
use gantry_host_api::{
    ComputePipelineId, GpuError, GpuResult, GraphicsPipelineId, HostGpu, RootSignatureId,
};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_NOTIMPL, GUID, HRESULT, IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT,
    IID_ID3D12PAGEABLE, IID_ID3D12PIPELINE_STATE, IUnknownVtbl, S_OK, unknown_vtbl,
};
use crate::root_sig::RootParamMeta;
use crate::trace::{
    PsoTraceStage, record_vertex_subgroup_fallback, trace_pso_vertex_subgroup_fallback,
};

/// `ID3D12PipelineState` Win64 COM vtable.
#[repr(C)]
pub struct ID3D12PipelineStateVtbl {
    /// `IUnknown` base.
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData`.
    pub get_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateData`.
    pub set_private_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetPrivateDataInterface`.
    pub set_private_data_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT
    ),
    /// `ID3D12Object::SetName`.
    pub set_name: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT),
    /// `ID3D12DeviceChild::GetDevice`.
    pub get_device: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT
    ),
    /// `ID3D12PipelineState::GetCachedBlob`.
    pub get_cached_blob:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> HRESULT),
}

/// Owning RAII handle for a synthesized host [`RootSignatureId`] carrying
/// decoded inline static samplers.
///
/// Shared between `DeviceState`'s cache and every live
/// [`GraphicsPipelineTemplate`] referencing it so releasing the device before a
/// PSO/command list drops cannot invalidate lazy per-topology variants.
pub struct OwnedAugmentedRootSignature {
    host: Arc<dyn HostGpu>,
    id: RootSignatureId,
}

impl OwnedAugmentedRootSignature {
    /// Wrap a newly created augmented [`RootSignatureId`].
    #[must_use]
    pub fn new(host: Arc<dyn HostGpu>, id: RootSignatureId) -> Self {
        Self { host, id }
    }

    /// Return the underlying host [`RootSignatureId`].
    #[must_use]
    pub const fn id(&self) -> RootSignatureId {
        self.id
    }
}

impl Drop for OwnedAugmentedRootSignature {
    fn drop(&mut self) {
        self.host.destroy_root_signature(self.id);
    }
}

/// Owned template for lazily creating per-topology graphics pipeline variants
/// when `IASetPrimitiveTopology` overrides the PSO's `PrimitiveTopologyType`.
pub struct GraphicsPipelineTemplate {
    /// Root signature ID.
    pub root_signature: RootSignatureId,
    /// Shared ownership of an augmented inline-sampler root signature, when used.
    pub augmented_root_signature: Option<Arc<OwnedAugmentedRootSignature>>,
    /// Compiled vertex shader SPIR-V words.
    pub vs_words: Arc<Vec<u32>>,
    /// Compiled fragment shader SPIR-V words.
    pub ps_words: Arc<Vec<u32>>,
    /// Vertex input elements.
    pub vertices: Vec<VertexElement>,
    /// Input-assembler buffer slots declared with per-instance step rate (`input_slot_class == 1`).
    pub per_instance_slots: Vec<u32>,
    /// Render target states.
    pub render_targets: Vec<RenderTargetState>,
    /// Optional depth format.
    pub depth_format: Option<Format>,
    /// Depth/stencil state.
    pub depth: DepthState,
    /// Rasterizer state.
    pub raster: RasterState,
    /// Sample count.
    pub sample_count: u32,
    /// Default topology from `PrimitiveTopologyType`.
    pub base_topology: PrimitiveTopology,
    /// Effective required subgroup size for the vertex stage, if any.
    ///
    /// Stored behind a [`Mutex`] so lazy topology variants in
    /// [`GraphicsPipelineTemplate::get_or_create`] persist a fallback to `None`
    /// without repeatedly retrying an unsupported vertex subgroup-size request.
    pub vertex_subgroup_size: Mutex<Option<u32>>,
    /// Required subgroup size for the fragment stage, if any.
    pub fragment_subgroup_size: Option<u32>,
    /// Cached per-topology Gantry `GraphicsPipelineId`s.
    pub variants: Mutex<HashMap<PrimitiveTopology, GraphicsPipelineId>>,
}

/// Outcome of [`create_host_graphics_pipeline`], carrying the effective vertex
/// subgroup size accepted by the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CreatedGraphicsPipeline {
    /// Newly created host graphics pipeline handle.
    pub(crate) id: GraphicsPipelineId,
    /// Effective vertex-stage subgroup size accepted by the host (`None` when
    /// none was requested or when the unsupported-subgroup-size fallback dropped it).
    pub(crate) effective_vertex_subgroup_size: Option<u32>,
    /// `true` when the initial extended creation returned
    /// `GpuError::Unsupported("subgroup size")` and succeeded on retry without
    /// `vertex_subgroup_size`.
    pub(crate) vertex_subgroup_fallback_used: bool,
}

/// Create a host graphics pipeline, using [`HostGpu::create_graphics_pipeline_ex`]
/// only when at least one stage requests an explicit subgroup size.
///
/// When `vertex_subgroup_size` is `Some(req)` and the host returns
/// `GpuError::Unsupported("subgroup size")` (for example, Vulkan drivers whose
/// `requiredSubgroupSizeStages` omits `VK_SHADER_STAGE_VERTEX_BIT`), this retries
/// once with `vertex_subgroup_size = None` while keeping `fragment_subgroup_size`
/// untouched. Other error strings and fragment-only subgroup requests never fall
/// back.
///
/// Semantic tradeoff: dropping `vertex_subgroup_size` allows Wave32-compiled
/// vertex shaders to run at the host's default subgroup width. This is safe for
/// wave-width-independent vertex work; fallback occurrences are counted via
/// [`record_vertex_subgroup_fallback`] and trace-logged (capped, address-free)
/// so regressions in wave-width detection remain observable.
pub(crate) fn create_host_graphics_pipeline(
    host: &dyn HostGpu,
    desc: &GraphicsPipelineDesc<'_>,
    vertex_subgroup_size: Option<u32>,
    fragment_subgroup_size: Option<u32>,
) -> GpuResult<CreatedGraphicsPipeline> {
    let attempt = |vs_sg: Option<u32>, ps_sg: Option<u32>| -> GpuResult<GraphicsPipelineId> {
        if vs_sg.is_none() && ps_sg.is_none() {
            return host.create_graphics_pipeline(desc);
        }
        let mut ex = GraphicsPipelineDescEx::new(*desc);
        if let Some(size) = vs_sg {
            ex = ex.with_vertex_subgroup_size(size);
        }
        if let Some(size) = ps_sg {
            ex = ex.with_fragment_subgroup_size(size);
        }
        host.create_graphics_pipeline_ex(&ex)
    };

    match attempt(vertex_subgroup_size, fragment_subgroup_size) {
        Ok(id) => Ok(CreatedGraphicsPipeline {
            id,
            effective_vertex_subgroup_size: vertex_subgroup_size,
            vertex_subgroup_fallback_used: false,
        }),
        Err(GpuError::Unsupported("subgroup size")) if vertex_subgroup_size.is_some() => {
            // Retry once with `vertex_subgroup_size = None`, preserving
            // `fragment_subgroup_size` untouched.
            let requested_vs_sg = vertex_subgroup_size.unwrap_or(0);
            let id = attempt(None, fragment_subgroup_size)?;
            let count = record_vertex_subgroup_fallback();
            trace_pso_vertex_subgroup_fallback(requested_vs_sg, fragment_subgroup_size, count);
            Ok(CreatedGraphicsPipeline {
                id,
                effective_vertex_subgroup_size: None,
                vertex_subgroup_fallback_used: true,
            })
        }
        Err(err) => Err(err),
    }
}

impl GraphicsPipelineTemplate {
    /// Return the currently effective vertex-stage subgroup size for this template.
    #[must_use]
    pub fn effective_vertex_subgroup_size(&self) -> Option<u32> {
        *self
            .vertex_subgroup_size
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    }

    /// Resolve or lazily compile a `GraphicsPipelineId` for `topology`.
    pub fn get_or_create(
        &self,
        host: &dyn HostGpu,
        topology: PrimitiveTopology,
    ) -> GpuResult<GraphicsPipelineId> {
        let mut guard = self.variants.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(&id) = guard.get(&topology) {
            return Ok(id);
        }
        let vs_sg = *self
            .vertex_subgroup_size
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let desc = GraphicsPipelineDesc {
            root_signature: self.root_signature,
            vertex: ShaderDesc::new(
                ShaderStage::Vertex,
                ShaderCode::Spirv(&self.vs_words),
                "main",
            ),
            fragment: ShaderDesc::new(
                ShaderStage::Fragment,
                ShaderCode::Spirv(&self.ps_words),
                "main",
            ),
            vertices: &self.vertices,
            topology,
            render_targets: &self.render_targets,
            depth_format: self.depth_format,
            depth: self.depth,
            raster: self.raster,
            sample_count: self.sample_count,
        };
        let created =
            create_host_graphics_pipeline(host, &desc, vs_sg, self.fragment_subgroup_size)?;
        if created.effective_vertex_subgroup_size != vs_sg {
            *self
                .vertex_subgroup_size
                .lock()
                .unwrap_or_else(|p| p.into_inner()) = created.effective_vertex_subgroup_size;
        }
        guard.insert(topology, created.id);
        Ok(created.id)
    }
}

/// Diagnostic metadata stored on an Xbox-origin [`ID3D12PipelineState`] fallback
/// created when shader translation, SPIR-V word-budget enforcement, or host
/// pipeline creation fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnavailablePsoInfo {
    /// Shader stage that failed (also selects compute vs. graphics phase at bind time).
    pub stage: PsoTraceStage,
    /// Optional 1-based PSO creation ordinal allocated only when `NYXIA_TRACE_D3D12` is enabled.
    pub ordinal: Option<u64>,
    /// Privacy-safe static failure reason token from the existing classifiers.
    pub reason: &'static str,
}

/// Pipeline kind stored in [`PipelineState`].
#[derive(Clone)]
pub enum PipelineKind {
    /// Compute pipeline.
    Compute(ComputePipelineId),
    /// Graphics pipeline (supports per-topology variants via `IASetPrimitiveTopology`).
    Graphics(Arc<GraphicsPipelineTemplate>),
    /// Observable Xbox-origin fallback when shader translation, SPIR-V word
    /// budget, or host pipeline creation failed.
    Unavailable(UnavailablePsoInfo),
}

/// Inner state of `ID3D12PipelineState`.
#[repr(C, align(16))]
pub struct PipelineState {
    /// 16-byte-aligned zeroed 32-byte inline header pad mapped to COM object offsets
    /// `+0x10..+0x30` so Xbox inline `SetPipelineState` fast paths
    /// (`vmovaps xmm0, [rdx + 0x10]` / `[rdx + 0x20]`) always read valid, aligned
    /// zeroed memory.
    inline_header_pad: [AtomicU64; 4],
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Pipeline handle/template.
    pub kind: PipelineKind,
    /// Root-signature parameter metadata the PSO was created with, when known.
    ///
    /// Retained so deferred descriptor-table flushes stay aligned with the bound pipeline's
    /// declared table layout and can report scalar mismatch diagnostics.
    pub(crate) root_params: Option<Arc<Vec<RootParamMeta>>>,
}

impl Drop for PipelineState {
    fn drop(&mut self) {
        match &self.kind {
            PipelineKind::Compute(id) => self.host.destroy_compute_pipeline(*id),
            PipelineKind::Graphics(tmpl) => {
                let mut guard = tmpl.variants.lock().unwrap_or_else(|p| p.into_inner());
                for (_, id) in guard.drain() {
                    self.host.destroy_graphics_pipeline(id);
                }
            }
            PipelineKind::Unavailable(_) => {}
        }
    }
}

impl ComImpl for PipelineState {
    const IIDS: &'static [GUID] = &[
        IID_ID3D12OBJECT,
        IID_ID3D12DEVICE_CHILD,
        IID_ID3D12PAGEABLE,
        IID_ID3D12PIPELINE_STATE,
    ];
}

/// `ID3D12PipelineState` COM object type.
pub type ID3D12PipelineState = ComObject<ID3D12PipelineStateVtbl, PipelineState>;

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::offset_of!(ID3D12PipelineState, state) == 0x10);
    assert!(std::mem::offset_of!(PipelineState, inline_header_pad) == 0);
    assert!(std::mem::size_of::<[AtomicU64; 4]>() == 32);
    assert!(std::mem::align_of::<PipelineState>() >= 16);
    assert!(std::mem::align_of::<ID3D12PipelineState>() >= 16);
};

static PSO_VTBL: ID3D12PipelineStateVtbl = ID3D12PipelineStateVtbl {
    unknown: unknown_vtbl::<ID3D12PipelineStateVtbl, PipelineState>(),
    get_private_data: stub_get_private_data,
    set_private_data: stub_set_private_data,
    set_private_data_interface: stub_set_private_data_interface,
    set_name: stub_set_name,
    get_device: stub_get_device,
    get_cached_blob: stub_get_cached_blob,
};

/// Wrap a [`ComputePipelineId`] in an `ID3D12PipelineState` COM object.
pub fn new_compute_pipeline(
    host: Arc<dyn HostGpu>,
    id: ComputePipelineId,
) -> ComPtr<ID3D12PipelineState> {
    ComObject::new(
        &PSO_VTBL,
        PipelineState {
            inline_header_pad: std::array::from_fn(|_| AtomicU64::new(0)),
            host,
            kind: PipelineKind::Compute(id),
            root_params: None,
        },
    )
}

/// Wrap a [`ComputePipelineId`] together with its root-signature parameter metadata in an
/// `ID3D12PipelineState` COM object.
pub fn new_compute_pipeline_with_root_params(
    host: Arc<dyn HostGpu>,
    id: ComputePipelineId,
    root_params: Vec<RootParamMeta>,
) -> ComPtr<ID3D12PipelineState> {
    ComObject::new(
        &PSO_VTBL,
        PipelineState {
            inline_header_pad: std::array::from_fn(|_| AtomicU64::new(0)),
            host,
            kind: PipelineKind::Compute(id),
            root_params: Some(Arc::new(root_params)),
        },
    )
}

/// Wrap a [`GraphicsPipelineTemplate`] in an `ID3D12PipelineState` COM object.
pub fn new_graphics_pipeline(
    host: Arc<dyn HostGpu>,
    template: GraphicsPipelineTemplate,
) -> ComPtr<ID3D12PipelineState> {
    ComObject::new(
        &PSO_VTBL,
        PipelineState {
            inline_header_pad: std::array::from_fn(|_| AtomicU64::new(0)),
            host,
            kind: PipelineKind::Graphics(Arc::new(template)),
            root_params: None,
        },
    )
}

/// Wrap a [`GraphicsPipelineTemplate`] together with its root-signature parameter metadata in an
/// `ID3D12PipelineState` COM object.
pub fn new_graphics_pipeline_with_root_params(
    host: Arc<dyn HostGpu>,
    template: GraphicsPipelineTemplate,
    root_params: Vec<RootParamMeta>,
) -> ComPtr<ID3D12PipelineState> {
    ComObject::new(
        &PSO_VTBL,
        PipelineState {
            inline_header_pad: std::array::from_fn(|_| AtomicU64::new(0)),
            host,
            kind: PipelineKind::Graphics(Arc::new(template)),
            root_params: Some(Arc::new(root_params)),
        },
    )
}

/// Wrap an [`UnavailablePsoInfo`] Xbox fallback in an `ID3D12PipelineState` COM object.
pub fn new_unavailable_pipeline(
    host: Arc<dyn HostGpu>,
    info: UnavailablePsoInfo,
) -> ComPtr<ID3D12PipelineState> {
    ComObject::new(
        &PSO_VTBL,
        PipelineState {
            inline_header_pad: std::array::from_fn(|_| AtomicU64::new(0)),
            host,
            kind: PipelineKind::Unavailable(info),
            root_params: None,
        },
    )
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_get_device(
    _this: *mut c_void,
    _riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if !ppv.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *ppv = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn stub_get_cached_blob(
    _this: *mut c_void,
    pp_blob: *mut *mut c_void,
) -> HRESULT {
    if !pp_blob.is_null() {
        // SAFETY: Checked non-null.
        unsafe { *pp_blob = std::ptr::null_mut() };
    }
    E_NOTIMPL
}
}

#[cfg(test)]
mod tests {
    use super::*;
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

    struct RecordingPipelineHost {
        inner: MockHost,
        calls: Mutex<Vec<RecordedCreateCall>>,
        fail_ex_with: Mutex<Option<ExPipelineRule>>,
    }

    impl RecordingPipelineHost {
        fn new() -> Self {
            Self {
                inner: MockHost::new(),
                calls: Mutex::new(Vec::new()),
                fail_ex_with: Mutex::new(None),
            }
        }

        fn with_ex_rule(
            rule: impl Fn(&GraphicsPipelineDescEx<'_>) -> Option<GpuError> + Send + 'static,
        ) -> Self {
            Self {
                inner: MockHost::new(),
                calls: Mutex::new(Vec::new()),
                fail_ex_with: Mutex::new(Some(Box::new(rule))),
            }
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
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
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

        let c0 = create_host_graphics_pipeline(&host, &base, None, None).expect("plain");
        let c1 = create_host_graphics_pipeline(&host, &base, Some(64), None).expect("vs only");
        let c2 = create_host_graphics_pipeline(&host, &base, None, Some(32)).expect("ps only");
        let c3 = create_host_graphics_pipeline(&host, &base, Some(64), Some(64)).expect("both");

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
        let host = RecordingPipelineHost::new();
        let rs_id = host
            .create_root_signature(&RootSignatureDesc::new(&[]))
            .expect("rs");
        let tmpl = GraphicsPipelineTemplate {
            root_signature: rs_id,
            vs_words: Arc::new(vec![0x0723_0203u32]),
            ps_words: Arc::new(vec![0x0723_0203u32]),
            vertices: Vec::new(),
            per_instance_slots: Vec::new(),
            render_targets: vec![RenderTargetState::new(Format::R8G8B8A8Unorm)],
            depth_format: None,
            depth: DepthState::default(),
            raster: RasterState::default(),
            sample_count: 1,
            base_topology: PrimitiveTopology::TriangleList,
            vertex_subgroup_size: Mutex::new(Some(64)),
            fragment_subgroup_size: Some(32),
            augmented_root_signature: None,
            variants: Mutex::new(HashMap::new()),
        };

        let strip_id = tmpl
            .get_or_create(&host, PrimitiveTopology::TriangleStrip)
            .expect("strip variant");
        let strip_id_cached = tmpl
            .get_or_create(&host, PrimitiveTopology::TriangleStrip)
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

        let plain_tmpl = GraphicsPipelineTemplate {
            root_signature: rs_id,
            vs_words: Arc::new(vec![0x0723_0203u32]),
            ps_words: Arc::new(vec![0x0723_0203u32]),
            vertices: Vec::new(),
            per_instance_slots: Vec::new(),
            render_targets: vec![RenderTargetState::new(Format::R8G8B8A8Unorm)],
            depth_format: None,
            depth: DepthState::default(),
            raster: RasterState::default(),
            sample_count: 1,
            base_topology: PrimitiveTopology::TriangleList,
            vertex_subgroup_size: Mutex::new(None),
            fragment_subgroup_size: None,
            augmented_root_signature: None,
            variants: Mutex::new(HashMap::new()),
        };
        plain_tmpl
            .get_or_create(&host, PrimitiveTopology::LineList)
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
        let host = RecordingPipelineHost::with_ex_rule(|desc| {
            if desc.vertex_subgroup_size.is_some() {
                Some(GpuError::Unsupported("subgroup size"))
            } else {
                None
            }
        });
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
        let created = create_host_graphics_pipeline(&host, &base, Some(32), None)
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
        let created_mixed = create_host_graphics_pipeline(&host, &base, Some(32), Some(64))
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
        let tmpl = GraphicsPipelineTemplate {
            root_signature: rs_id,
            vs_words: Arc::new(vec![0x0723_0203u32]),
            ps_words: Arc::new(vec![0x0723_0203u32]),
            vertices: Vec::new(),
            per_instance_slots: Vec::new(),
            render_targets: vec![RenderTargetState::new(Format::R8G8B8A8Unorm)],
            depth_format: None,
            depth: DepthState::default(),
            raster: RasterState::default(),
            sample_count: 1,
            base_topology: PrimitiveTopology::TriangleList,
            vertex_subgroup_size: Mutex::new(Some(32)),
            fragment_subgroup_size: Some(64),
            augmented_root_signature: None,
            variants: Mutex::new(HashMap::new()),
        };

        tmpl.get_or_create(&host, PrimitiveTopology::TriangleStrip)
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
        tmpl.get_or_create(&host, PrimitiveTopology::LineList)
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
            create_host_graphics_pipeline(&reject_all_sg, &desc_a, None, Some(32)),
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
            create_host_graphics_pipeline(&reject_all_sg, &desc_a, Some(32), Some(64)),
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
            create_host_graphics_pipeline(&other_err_host, &desc_b, Some(32), None),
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
            create_host_graphics_pipeline(&invalid_arg_host, &desc_c, Some(32), None),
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
            GraphicsPipelineTemplate {
                root_signature: rs_id,
                augmented_root_signature: None,
                vs_words: Arc::new(words.to_vec()),
                ps_words: Arc::new(words.to_vec()),
                vertices: Vec::new(),
                per_instance_slots: Vec::new(),
                render_targets: vec![RenderTargetState::new(Format::R8G8B8A8Unorm)],
                depth_format: None,
                depth: DepthState::default(),
                raster: RasterState::default(),
                sample_count: 1,
                base_topology: PrimitiveTopology::TriangleList,
                vertex_subgroup_size: Mutex::new(None),
                fragment_subgroup_size: None,
                variants: Mutex::new(HashMap::new()),
            },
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
}
