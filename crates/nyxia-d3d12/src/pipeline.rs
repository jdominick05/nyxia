//! `ID3D12PipelineState` COM object for Compute and Graphics PSOs (with per-topology variants).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use gantry_host_api::pipeline::{
    DepthState, GraphicsPipelineDesc, PrimitiveTopology, RasterState, RenderTargetState,
    ShaderCode, ShaderDesc, ShaderStage, VertexElement,
};
use gantry_host_api::resource::Format;
use gantry_host_api::{ComputePipelineId, GpuResult, GraphicsPipelineId, HostGpu, RootSignatureId};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_NOTIMPL, GUID, HRESULT, IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT,
    IID_ID3D12PAGEABLE, IID_ID3D12PIPELINE_STATE, IUnknownVtbl, S_OK, unknown_vtbl,
};

/// `ID3D12PipelineState` Win64 COM vtable.
#[repr(C)]
pub struct ID3D12PipelineStateVtbl {
    /// `IUnknown` base.
    pub unknown: IUnknownVtbl,
    /// `ID3D12Object::GetPrivateData`.
    pub get_private_data:
        unsafe extern "win64" fn(*mut c_void, *const GUID, *mut u32, *mut c_void) -> HRESULT,
    /// `ID3D12Object::SetPrivateData`.
    pub set_private_data:
        unsafe extern "win64" fn(*mut c_void, *const GUID, u32, *const c_void) -> HRESULT,
    /// `ID3D12Object::SetPrivateDataInterface`.
    pub set_private_data_interface:
        unsafe extern "win64" fn(*mut c_void, *const GUID, *const c_void) -> HRESULT,
    /// `ID3D12Object::SetName`.
    pub set_name: unsafe extern "win64" fn(*mut c_void, *const u16) -> HRESULT,
    /// `ID3D12DeviceChild::GetDevice`.
    pub get_device: unsafe extern "win64" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    /// `ID3D12PipelineState::GetCachedBlob`.
    pub get_cached_blob: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> HRESULT,
}

/// Owned template for lazily creating per-topology graphics pipeline variants
/// when `IASetPrimitiveTopology` overrides the PSO's `PrimitiveTopologyType`.
pub struct GraphicsPipelineTemplate {
    /// Root signature ID.
    pub root_signature: RootSignatureId,
    /// Compiled vertex shader SPIR-V words.
    pub vs_words: Arc<Vec<u32>>,
    /// Compiled fragment shader SPIR-V words.
    pub ps_words: Arc<Vec<u32>>,
    /// Vertex input elements.
    pub vertices: Vec<VertexElement>,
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
    /// Cached per-topology Gantry `GraphicsPipelineId`s.
    pub variants: Mutex<HashMap<PrimitiveTopology, GraphicsPipelineId>>,
}

impl GraphicsPipelineTemplate {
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
        let id = host.create_graphics_pipeline(&desc)?;
        guard.insert(topology, id);
        Ok(id)
    }
}

/// Pipeline kind stored in [`PipelineState`].
#[derive(Clone)]
pub enum PipelineKind {
    /// Compute pipeline.
    Compute(ComputePipelineId),
    /// Graphics pipeline (supports per-topology variants via `IASetPrimitiveTopology`).
    Graphics(Arc<GraphicsPipelineTemplate>),
}

/// Inner state of `ID3D12PipelineState`.
pub struct PipelineState {
    /// Host GPU handle.
    pub host: Arc<dyn HostGpu>,
    /// Pipeline handle/template.
    pub kind: PipelineKind,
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
            host,
            kind: PipelineKind::Compute(id),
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
            host,
            kind: PipelineKind::Graphics(Arc::new(template)),
        },
    )
}

unsafe extern "win64" fn stub_get_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: *mut u32,
    _data: *mut c_void,
) -> HRESULT {
    E_NOTIMPL
}

unsafe extern "win64" fn stub_set_private_data(
    _this: *mut c_void,
    _guid: *const GUID,
    _data_size: u32,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn stub_set_private_data_interface(
    _this: *mut c_void,
    _guid: *const GUID,
    _data: *const c_void,
) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn stub_set_name(_this: *mut c_void, _name: *const u16) -> HRESULT {
    S_OK
}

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
