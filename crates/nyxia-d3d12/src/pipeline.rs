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

/// Parsed compute-pipeline metadata scanned directly from compiled SPIR-V words.
///
/// Scanning lives in `pipeline.rs` (outside `TRANSLATOR_FILES`) so persistent
/// shader-cache fingerprints remain unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeSpirvMeta {
    /// Declared compute workgroup dimensions (`LocalSize` / resolved `LocalSizeId`),
    /// guaranteed non-zero per axis (`[1, 1, 1]` when absent, unresolvable, or invalid).
    pub workgroup_size: [u32; 3],
    /// `true` when the `"main"` `GLCompute` entry point (directly or via helper functions)
    /// converts an unrooted address — one not anchored to a host-translated `PushConstant`
    /// `uvec4`/`uvec2` root descriptor, table, or heap — to a `PhysicalStorageBuffer` (`5349`)
    /// pointer via `OpConvertUToPtr` or `OpBitcast`.
    ///
    /// Distinguishes shaders performing raw-guest-VA / second-order BDA dereferences (e.g.
    /// `global_load_*` / `xbox.global_load_*` using addresses loaded from inline CBV memory or
    /// `u32` root constants) from non-BDA shaders whose translators declare unused
    /// `PhysicalStorageBuffer` pointer types or dereference only host-translated root
    /// descriptors.
    pub uses_unrooted_bda: bool,
}

impl Default for ComputeSpirvMeta {
    fn default() -> Self {
        Self {
            workgroup_size: [1, 1, 1],
            uses_unrooted_bda: false,
        }
    }
}

/// Normalize a workgroup size triple, falling back to `[1, 1, 1]` if any axis is zero.
#[inline]
#[must_use]
pub(crate) const fn sanitize_workgroup_size(size: [u32; 3]) -> [u32; 3] {
    if size[0] == 0 || size[1] == 0 || size[2] == 0 {
        [1, 1, 1]
    } else {
        size
    }
}

/// Compare a SPIR-V NUL-terminated UTF-8 literal string packed in little-endian `u32` words
/// against `expected` without allocating. Returns `None` if no NUL terminator exists in `words`.
fn spirv_literal_string_eq(words: &[u32], expected: &str) -> Option<bool> {
    let expected = expected.as_bytes();
    let mut pos = 0usize;
    let mut matched = true;
    for &word in words {
        for byte in word.to_le_bytes() {
            if byte == 0 {
                return Some(matched && pos == expected.len());
            }
            if pos >= expected.len() || expected[pos] != byte {
                matched = false;
            }
            pos += 1;
        }
    }
    None
}

fn resolve_local_size_id(
    ids: [u32; 3],
    int32_types: &HashMap<u32, u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
) -> Option<[u32; 3]> {
    let mut out = [0u32; 3];
    for (slot, id) in out.iter_mut().zip(ids) {
        let &(ty_id, raw) = const_u32_words.get(&id)?;
        let &signedness = int32_types.get(&ty_id)?;
        let val = match signedness {
            0 => raw,
            1 => u32::try_from(raw as i32).ok()?,
            _ => return None,
        };
        if val == 0 {
            return None;
        }
        *slot = val;
    }
    Some(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AddrOrigin {
    /// Optimistic lattice top used during fixed-point iteration over loops/Phis.
    top: bool,
    /// Anchored to a host-translated `PushConstant` `uvec4`/`uvec2` root base.
    rooted: bool,
    /// Bit `i` is set when anchored to `OpFunctionParameter` `i` (`i < 32`) of the current function.
    param_mask: u32,
}

impl AddrOrigin {
    const UNROOTED: Self = Self {
        top: false,
        rooted: false,
        param_mask: 0,
    };
    const ROOTED: Self = Self {
        top: false,
        rooted: true,
        param_mask: 0,
    };
    const TOP: Self = Self {
        top: true,
        rooted: true,
        param_mask: u32::MAX,
    };

    #[inline]
    const fn param(idx: usize) -> Self {
        if idx < 32 {
            Self {
                top: false,
                rooted: false,
                param_mask: 1u32 << idx,
            }
        } else {
            Self::UNROOTED
        }
    }

    #[inline]
    const fn union(self, other: Self) -> Self {
        if self.top || other.top {
            return Self::TOP;
        }
        Self {
            top: false,
            rooted: self.rooted || other.rooted,
            param_mask: self.param_mask | other.param_mask,
        }
    }

    #[inline]
    const fn intersect(self, other: Self) -> Self {
        if self.top {
            return other;
        }
        if other.top {
            return self;
        }
        Self {
            top: false,
            rooted: self.rooted && other.rooted,
            param_mask: self.param_mask & other.param_mask,
        }
    }
}

struct SpirvFuncInst {
    opcode: u32,
    start: usize,
    len: usize,
}

impl SpirvFuncInst {
    #[inline]
    fn ops<'a>(&self, words: &'a [u32]) -> &'a [u32] {
        &words[self.start + 1..self.start + self.len]
    }
}

struct SpirvFunc {
    id: u32,
    params: Vec<u32>,
    insts: Vec<SpirvFuncInst>,
}

/// Interprocedural SSA provenance check over SPIR-V functions determining whether `main_entry_id`
/// (directly or through helper `OpFunctionCall`s) converts any unrooted address to a
/// `PhysicalStorageBuffer` pointer type (`OpConvertUToPtr` or `OpBitcast`).
#[allow(clippy::too_many_arguments)]
fn detect_unrooted_bda_in_entry(
    words: &[u32],
    main_entry_id: u32,
    funcs: &[SpirvFunc],
    int32_types: &HashMap<u32, u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
    struct_members: &HashMap<u32, Vec<u32>>,
    psb_ptr_types: &std::collections::HashSet<u32>,
    pc_vars: &HashMap<u32, u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
    const_ids: &std::collections::HashSet<u32>,
) -> bool {
    const OP_FUNCTION_CALL: u32 = 57;
    const OP_VARIABLE: u32 = 59;
    const OP_LOAD: u32 = 61;
    const OP_STORE: u32 = 62;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const OP_VECTOR_SHUFFLE: u32 = 79;
    const OP_COMPOSITE_CONSTRUCT: u32 = 80;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_COPY_OBJECT: u32 = 83;
    const OP_U_CONVERT: u32 = 113;
    const OP_S_CONVERT: u32 = 114;
    const OP_CONVERT_U_TO_PTR: u32 = 120;
    const OP_BITCAST: u32 = 124;
    const OP_I_ADD: u32 = 128;
    const OP_I_SUB: u32 = 130;
    const OP_I_ADD_CARRY: u32 = 149;
    const OP_I_SUB_BORROW: u32 = 150;
    const OP_SELECT: u32 = 169;
    const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
    const OP_SHIFT_RIGHT_ARITHMETIC: u32 = 195;
    const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
    const OP_BITWISE_OR: u32 = 197;
    const OP_BITWISE_AND: u32 = 199;
    const OP_PHI: u32 = 245;
    const STORAGE_CLASS_FUNCTION: u32 = 7;

    if psb_ptr_types.is_empty() || funcs.is_empty() {
        return false;
    }

    let is_root_addr_vec = |ty_id: u32| -> bool {
        vec_types.get(&ty_id).is_some_and(|&(elem, count)| {
            int32_types.contains_key(&elem) && (count == 2 || count == 4)
        })
    };
    let const_u32_val = |id: u32| -> Option<u32> {
        let &(ty, raw) = const_u32_words.get(&id)?;
        int32_types.get(&ty)?;
        Some(raw)
    };

    // Per-function local summary computed once, then propagated across `OpFunctionCall`s:
    // - `direct_unrooted`: function performs a direct unrooted PSB conversion.
    // - `direct_param_sinks`: each mask requires at least one parameter in the mask to be rooted.
    // - `calls`: `(callee_id, arg_origins)` for interprocedural call propagation.
    struct FuncSummary {
        unrooted: bool,
        param_sinks: Vec<u32>,
        calls: Vec<(u32, Vec<AddrOrigin>)>,
    }

    let mut summaries: Vec<FuncSummary> = Vec::with_capacity(funcs.len());
    let mut fn_index: HashMap<u32, usize> = HashMap::with_capacity(funcs.len());

    for (idx, func) in funcs.iter().enumerate() {
        fn_index.insert(func.id, idx);

        let mut origins: HashMap<u32, AddrOrigin> = HashMap::new();
        let mut val_types: HashMap<u32, u32> = HashMap::new();
        let mut carry_struct_vals: std::collections::HashSet<u32> =
            std::collections::HashSet::new();
        let mut pc_rooted_ptrs: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut pc_rooted_vec_ptrs: std::collections::HashSet<u32> =
            std::collections::HashSet::new();
        let mut local_vars: HashMap<u32, Option<u32>> = HashMap::new(); // var_id -> optional init
        let mut local_stores: HashMap<u32, Vec<u32>> = HashMap::new();

        for (p_idx, &p_id) in func.params.iter().enumerate() {
            origins.insert(p_id, AddrOrigin::param(p_idx));
        }

        // First scan: classify PushConstant access chains, local Function vars/stores, and Phis.
        for inst in &func.insts {
            let ops = inst.ops(words);
            match inst.opcode {
                OP_VARIABLE => {
                    if ops.len() >= 3 && ops[2] == STORAGE_CLASS_FUNCTION {
                        let init = ops.get(3).copied();
                        local_vars.insert(ops[1], init);
                    }
                }
                OP_STORE => {
                    if ops.len() >= 2 && local_vars.contains_key(&ops[0]) {
                        local_stores.entry(ops[0]).or_default().push(ops[1]);
                    }
                }
                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                    if ops.len() >= 4 {
                        let res_id = ops[1];
                        let base = ops[2];
                        val_types.insert(res_id, ops[0]);
                        if let Some(&st_ty) = pc_vars.get(&base)
                            && let Some(member_idx) = const_u32_val(ops[3])
                            && let Some(&member_ty) = struct_members
                                .get(&st_ty)
                                .and_then(|m| m.get(member_idx as usize))
                            && is_root_addr_vec(member_ty)
                        {
                            if ops.len() == 4 {
                                pc_rooted_ptrs.insert(res_id);
                                pc_rooted_vec_ptrs.insert(res_id);
                            } else if ops.len() == 5
                                && const_u32_val(ops[4]).is_some_and(|lane| lane <= 1)
                            {
                                pc_rooted_ptrs.insert(res_id);
                            }
                        } else if pc_rooted_vec_ptrs.contains(&base)
                            && ops.len() == 4
                            && const_u32_val(ops[3]).is_some_and(|lane| lane <= 1)
                        {
                            pc_rooted_ptrs.insert(res_id);
                        }
                    }
                }
                OP_PHI => {
                    if ops.len() >= 4 {
                        val_types.insert(ops[1], ops[0]);
                        origins.insert(ops[1], AddrOrigin::TOP);
                    }
                }
                OP_LOAD
                | OP_COPY_OBJECT
                | OP_U_CONVERT
                | OP_S_CONVERT
                | OP_BITCAST
                | OP_I_ADD
                | OP_I_SUB
                | OP_I_ADD_CARRY
                | OP_I_SUB_BORROW
                | OP_SELECT
                | OP_SHIFT_LEFT_LOGICAL
                | OP_SHIFT_RIGHT_LOGICAL
                | OP_SHIFT_RIGHT_ARITHMETIC
                | OP_BITWISE_AND
                | OP_BITWISE_OR
                | OP_COMPOSITE_CONSTRUCT
                | OP_COMPOSITE_EXTRACT
                | OP_VECTOR_SHUFFLE => {
                    if ops.len() >= 2 {
                        val_types.insert(ops[1], ops[0]);
                        if !(inst.opcode == OP_BITCAST && psb_ptr_types.contains(&ops[0])) {
                            origins.insert(ops[1], AddrOrigin::TOP);
                        }
                    }
                    if matches!(inst.opcode, OP_I_ADD_CARRY | OP_I_SUB_BORROW) && ops.len() >= 2 {
                        carry_struct_vals.insert(ops[1]);
                    }
                }
                OP_FUNCTION_CALL => {
                    if ops.len() >= 2 {
                        val_types.insert(ops[1], ops[0]);
                    }
                }
                _ => {}
            }
        }

        let origin_of = |origins: &HashMap<u32, AddrOrigin>, id: u32| -> AddrOrigin {
            origins.get(&id).copied().unwrap_or(AddrOrigin::UNROOTED)
        };

        // Fixed-point provenance propagation inside the function (bounded iterations).
        for _ in 0..16 {
            let mut changed = false;
            for inst in &func.insts {
                let ops = inst.ops(words);
                let next: Option<(u32, AddrOrigin)> = match inst.opcode {
                    OP_LOAD if ops.len() >= 3 => {
                        let ptr = ops[2];
                        let o = if pc_rooted_ptrs.contains(&ptr) {
                            AddrOrigin::ROOTED
                        } else if let Some(&init_opt) = local_vars.get(&ptr) {
                            let stores = local_stores.get(&ptr);
                            let mut acc: Option<AddrOrigin> =
                                init_opt.map(|init| origin_of(&origins, init));
                            if let Some(vals) = stores {
                                for &v in vals {
                                    let vo = origin_of(&origins, v);
                                    acc = Some(match acc {
                                        Some(cur) => cur.intersect(vo),
                                        None => vo,
                                    });
                                }
                            }
                            acc.unwrap_or(AddrOrigin::UNROOTED)
                        } else {
                            AddrOrigin::UNROOTED
                        };
                        Some((ops[1], o))
                    }
                    OP_COPY_OBJECT | OP_U_CONVERT | OP_S_CONVERT if ops.len() == 3 => {
                        Some((ops[1], origin_of(&origins, ops[2])))
                    }
                    OP_BITCAST if ops.len() == 3 && !psb_ptr_types.contains(&ops[0]) => {
                        Some((ops[1], origin_of(&origins, ops[2])))
                    }
                    OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL | OP_SHIFT_RIGHT_ARITHMETIC
                        if ops.len() == 4 =>
                    {
                        Some((ops[1], origin_of(&origins, ops[2])))
                    }
                    OP_I_ADD | OP_I_SUB | OP_I_ADD_CARRY | OP_I_SUB_BORROW if ops.len() == 4 => {
                        let o = origin_of(&origins, ops[2]).union(origin_of(&origins, ops[3]));
                        Some((ops[1], o))
                    }
                    OP_BITWISE_AND | OP_BITWISE_OR if ops.len() == 4 => {
                        let a = ops[2];
                        let b = ops[3];
                        let o = if const_ids.contains(&b) {
                            origin_of(&origins, a)
                        } else if const_ids.contains(&a) {
                            origin_of(&origins, b)
                        } else {
                            origin_of(&origins, a).intersect(origin_of(&origins, b))
                        };
                        Some((ops[1], o))
                    }
                    OP_COMPOSITE_EXTRACT if ops.len() >= 4 => {
                        let comp = ops[2];
                        let idx0 = ops[3];
                        let o = if carry_struct_vals.contains(&comp) {
                            if idx0 == 0 {
                                origin_of(&origins, comp)
                            } else {
                                AddrOrigin::UNROOTED
                            }
                        } else if val_types
                            .get(&comp)
                            .and_then(|ty| vec_types.get(ty))
                            .is_some_and(|&(_, count)| count == 4)
                        {
                            if idx0 <= 1 {
                                origin_of(&origins, comp)
                            } else {
                                AddrOrigin::UNROOTED
                            }
                        } else {
                            origin_of(&origins, comp)
                        };
                        Some((ops[1], o))
                    }
                    OP_VECTOR_SHUFFLE if ops.len() >= 5 => {
                        let v1 = ops[2];
                        let v2 = ops[3];
                        let v1_len = val_types
                            .get(&v1)
                            .and_then(|ty| vec_types.get(ty))
                            .map(|&(_, n)| n)
                            .unwrap_or(0);
                        let v2_is_vec4 = val_types
                            .get(&v2)
                            .and_then(|ty| vec_types.get(ty))
                            .is_some_and(|&(_, n)| n == 4);
                        let mut acc: Option<AddrOrigin> = None;
                        for &sel in &ops[4..] {
                            let lane_o = if sel < v1_len {
                                if v1_len == 4 && sel > 1 {
                                    AddrOrigin::UNROOTED
                                } else {
                                    origin_of(&origins, v1)
                                }
                            } else if v1_len > 0 && sel != u32::MAX {
                                let lane = sel - v1_len;
                                if v2_is_vec4 && lane > 1 {
                                    AddrOrigin::UNROOTED
                                } else {
                                    origin_of(&origins, v2)
                                }
                            } else {
                                AddrOrigin::UNROOTED
                            };
                            acc = Some(match acc {
                                Some(cur) => cur.intersect(lane_o),
                                None => lane_o,
                            });
                        }
                        Some((ops[1], acc.unwrap_or(AddrOrigin::UNROOTED)))
                    }
                    OP_COMPOSITE_CONSTRUCT if ops.len() >= 3 => {
                        let mut acc = origin_of(&origins, ops[2]);
                        for &elem in &ops[3..] {
                            acc = acc.intersect(origin_of(&origins, elem));
                        }
                        Some((ops[1], acc))
                    }
                    OP_SELECT if ops.len() == 5 => {
                        let o = origin_of(&origins, ops[3]).intersect(origin_of(&origins, ops[4]));
                        Some((ops[1], o))
                    }
                    OP_PHI if ops.len() >= 4 => {
                        let mut acc: Option<AddrOrigin> = None;
                        let mut i = 2;
                        while i + 1 < ops.len() {
                            let vo = origin_of(&origins, ops[i]);
                            acc = Some(match acc {
                                Some(cur) => cur.intersect(vo),
                                None => vo,
                            });
                            i += 2;
                        }
                        Some((ops[1], acc.unwrap_or(AddrOrigin::UNROOTED)))
                    }
                    _ => None,
                };
                if let Some((res_id, new_origin)) = next
                    && origins.get(&res_id).copied() != Some(new_origin)
                {
                    origins.insert(res_id, new_origin);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // Clamp any unreachable self-referential values still at TOP back to UNROOTED.
        for origin in origins.values_mut() {
            if origin.top {
                *origin = AddrOrigin::UNROOTED;
            }
        }

        // Collect direct PSB conversion sites and outgoing function calls.
        let mut unrooted = false;
        let mut param_sinks: Vec<u32> = Vec::new();
        let mut calls: Vec<(u32, Vec<AddrOrigin>)> = Vec::new();
        for inst in &func.insts {
            let ops = inst.ops(words);
            match inst.opcode {
                OP_CONVERT_U_TO_PTR | OP_BITCAST
                    if ops.len() == 3 && psb_ptr_types.contains(&ops[0]) =>
                {
                    let addr_origin = origin_of(&origins, ops[2]);
                    if !addr_origin.rooted {
                        if addr_origin.param_mask == 0 {
                            unrooted = true;
                        } else if !param_sinks.contains(&addr_origin.param_mask) {
                            param_sinks.push(addr_origin.param_mask);
                        }
                    }
                }
                OP_FUNCTION_CALL if ops.len() >= 3 => {
                    let callee = ops[2];
                    let arg_origins: Vec<AddrOrigin> =
                        ops[3..].iter().map(|&a| origin_of(&origins, a)).collect();
                    calls.push((callee, arg_origins));
                }
                _ => {}
            }
        }

        summaries.push(FuncSummary {
            unrooted,
            param_sinks,
            calls,
        });
    }

    // Interprocedural propagation across helper `OpFunctionCall`s (bounded fixed-point).
    let max_iters = summaries.len().min(64) + 1;
    for _ in 0..max_iters {
        let mut changed = false;
        for idx in 0..summaries.len() {
            let mut new_unrooted = summaries[idx].unrooted;
            let mut add_sinks: Vec<u32> = Vec::new();
            for (callee_id, arg_origins) in &summaries[idx].calls {
                let Some(&c_idx) = fn_index.get(callee_id) else {
                    continue;
                };
                if summaries[c_idx].unrooted {
                    new_unrooted = true;
                }
                for &req_mask in &summaries[c_idx].param_sinks {
                    let mut combined = AddrOrigin::UNROOTED;
                    let mut m = req_mask;
                    while m != 0 {
                        let bit = m.trailing_zeros() as usize;
                        m &= m - 1;
                        if let Some(&ao) = arg_origins.get(bit) {
                            combined = combined.union(ao);
                        }
                    }
                    if !combined.rooted {
                        if combined.param_mask == 0 {
                            new_unrooted = true;
                        } else if !summaries[idx].param_sinks.contains(&combined.param_mask)
                            && !add_sinks.contains(&combined.param_mask)
                        {
                            add_sinks.push(combined.param_mask);
                        }
                    }
                }
            }
            if new_unrooted && !summaries[idx].unrooted {
                summaries[idx].unrooted = true;
                changed = true;
            }
            if !add_sinks.is_empty() {
                summaries[idx].param_sinks.extend(add_sinks);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    fn_index
        .get(&main_entry_id)
        .is_some_and(|&idx| summaries[idx].unrooted)
}

/// Scan compiled compute SPIR-V `words` for the `"main"` `GLCompute` entry point's
/// workgroup size (`OpExecutionMode LocalSize` or constant-resolved
/// `OpExecutionModeId LocalSizeId`) and whether it performs unrooted
/// `PhysicalStorageBuffer` (`5349`) BDA pointer conversions.
///
/// Fails closed to [`ComputeSpirvMeta::default`] (`workgroup_size = [1, 1, 1]`,
/// `uses_unrooted_bda = false`) on malformed or truncated SPIR-V.
#[must_use]
pub fn parse_compute_spirv_meta(words: &[u32]) -> ComputeSpirvMeta {
    const SPIRV_MAGIC: u32 = 0x0723_0203;
    const SPIRV_HEADER_WORDS: usize = 5;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_TYPE_FORWARD_POINTER: u32 = 39;
    const OP_CONSTANT_TRUE: u32 = 41;
    const OP_CONSTANT_FALSE: u32 = 42;
    const OP_CONSTANT: u32 = 43;
    const OP_CONSTANT_COMPOSITE: u32 = 44;
    const OP_CONSTANT_NULL: u32 = 46;
    const OP_SPEC_CONSTANT_TRUE: u32 = 48;
    const OP_SPEC_CONSTANT_FALSE: u32 = 49;
    const OP_SPEC_CONSTANT: u32 = 50;
    const OP_SPEC_CONSTANT_COMPOSITE: u32 = 51;
    const OP_SPEC_CONSTANT_OP: u32 = 52;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_PARAMETER: u32 = 55;
    const OP_FUNCTION_END: u32 = 56;
    const OP_VARIABLE: u32 = 59;
    const OP_EXECUTION_MODE_ID: u32 = 331;
    const EXEC_MODEL_GL_COMPUTE: u32 = 5;
    const EXEC_MODE_LOCAL_SIZE: u32 = 17;
    const EXEC_MODE_LOCAL_SIZE_ID: u32 = 38;
    const STORAGE_CLASS_PUSH_CONSTANT: u32 = 9;
    const STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

    if words.len() < SPIRV_HEADER_WORDS || words[0] != SPIRV_MAGIC {
        return ComputeSpirvMeta::default();
    }

    let mut in_functions = false;
    let mut main_entry_id: Option<u32> = None;
    let mut local_sizes: Vec<(u32, [u32; 3])> = Vec::new();
    let mut local_size_ids: Vec<(u32, [u32; 3])> = Vec::new();
    let mut int32_types: HashMap<u32, u32> = HashMap::new();
    let mut vec_types: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut struct_members: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut ptr_types: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut psb_ptr_types: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut pc_vars: HashMap<u32, u32> = HashMap::new();
    let mut const_u32_words: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut const_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut funcs: Vec<SpirvFunc> = Vec::new();
    let mut cur_func: Option<SpirvFunc> = None;

    let mut at = SPIRV_HEADER_WORDS;
    while at < words.len() {
        let header = words[at];
        let wc = (header >> 16) as usize;
        let opcode = header & 0xFFFF;
        let Some(end) = at.checked_add(wc) else {
            return ComputeSpirvMeta::default();
        };
        if wc == 0 || end > words.len() {
            return ComputeSpirvMeta::default();
        }
        let ops = &words[at + 1..end];
        if opcode == OP_FUNCTION {
            if cur_func.is_some() || ops.len() < 4 {
                return ComputeSpirvMeta::default();
            }
            in_functions = true;
            cur_func = Some(SpirvFunc {
                id: ops[1],
                params: Vec::new(),
                insts: Vec::new(),
            });
        } else if opcode == OP_FUNCTION_END {
            let Some(f) = cur_func.take() else {
                return ComputeSpirvMeta::default();
            };
            funcs.push(f);
        } else if let Some(ref mut f) = cur_func {
            if opcode == OP_FUNCTION_PARAMETER {
                if ops.len() < 2 {
                    return ComputeSpirvMeta::default();
                }
                f.params.push(ops[1]);
            } else {
                f.insts.push(SpirvFuncInst {
                    opcode,
                    start: at,
                    len: wc,
                });
            }
        } else if !in_functions {
            match opcode {
                OP_ENTRY_POINT => {
                    if ops.len() < 3 {
                        return ComputeSpirvMeta::default();
                    }
                    let Some(is_main) = spirv_literal_string_eq(&ops[2..], "main") else {
                        return ComputeSpirvMeta::default();
                    };
                    if ops[0] == EXEC_MODEL_GL_COMPUTE && is_main && main_entry_id.is_none() {
                        main_entry_id = Some(ops[1]);
                    }
                }
                OP_EXECUTION_MODE => {
                    if ops.len() < 2 {
                        return ComputeSpirvMeta::default();
                    }
                    if ops[1] == EXEC_MODE_LOCAL_SIZE {
                        if ops.len() != 5 {
                            return ComputeSpirvMeta::default();
                        }
                        local_sizes.push((ops[0], [ops[2], ops[3], ops[4]]));
                    }
                }
                OP_EXECUTION_MODE_ID => {
                    if ops.len() < 2 {
                        return ComputeSpirvMeta::default();
                    }
                    if ops[1] == EXEC_MODE_LOCAL_SIZE_ID {
                        if ops.len() != 5 {
                            return ComputeSpirvMeta::default();
                        }
                        local_size_ids.push((ops[0], [ops[2], ops[3], ops[4]]));
                    }
                }
                OP_TYPE_INT => {
                    if ops.len() == 3 && ops[1] == 32 && (ops[2] == 0 || ops[2] == 1) {
                        int32_types.insert(ops[0], ops[2]);
                    }
                }
                OP_TYPE_VECTOR => {
                    if ops.len() == 3 {
                        vec_types.insert(ops[0], (ops[1], ops[2]));
                    }
                }
                OP_TYPE_STRUCT => {
                    if !ops.is_empty() {
                        struct_members.insert(ops[0], ops[1..].to_vec());
                    }
                }
                OP_TYPE_POINTER => {
                    if ops.len() == 3 {
                        ptr_types.insert(ops[0], (ops[1], ops[2]));
                        if ops[1] == STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER {
                            psb_ptr_types.insert(ops[0]);
                        }
                    }
                }
                OP_TYPE_FORWARD_POINTER => {
                    if ops.len() == 2 && ops[1] == STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER {
                        psb_ptr_types.insert(ops[0]);
                    }
                }
                OP_CONSTANT => {
                    if ops.len() >= 2 {
                        const_ids.insert(ops[1]);
                    }
                    if ops.len() == 3 {
                        const_u32_words.insert(ops[1], (ops[0], ops[2]));
                    }
                }
                OP_CONSTANT_NULL => {
                    if ops.len() == 2 {
                        const_ids.insert(ops[1]);
                        if int32_types.contains_key(&ops[0]) {
                            const_u32_words.insert(ops[1], (ops[0], 0));
                        }
                    }
                }
                OP_CONSTANT_TRUE
                | OP_CONSTANT_FALSE
                | OP_CONSTANT_COMPOSITE
                | OP_SPEC_CONSTANT_TRUE
                | OP_SPEC_CONSTANT_FALSE
                | OP_SPEC_CONSTANT
                | OP_SPEC_CONSTANT_COMPOSITE
                | OP_SPEC_CONSTANT_OP => {
                    if ops.len() >= 2 {
                        const_ids.insert(ops[1]);
                    }
                }
                OP_VARIABLE => {
                    if ops.len() >= 3
                        && ops[2] == STORAGE_CLASS_PUSH_CONSTANT
                        && let Some(&(sc, pointee)) = ptr_types.get(&ops[0])
                        && sc == STORAGE_CLASS_PUSH_CONSTANT
                    {
                        pc_vars.insert(ops[1], pointee);
                    }
                }
                _ => {}
            }
        }
        at = end;
    }

    if cur_func.is_some() {
        return ComputeSpirvMeta::default();
    }

    let workgroup_size = if let Some(entry_id) = main_entry_id {
        if let Some(&(_, dims)) = local_sizes.iter().find(|&&(id, _)| id == entry_id) {
            sanitize_workgroup_size(dims)
        } else if let Some(&(_, id_dims)) = local_size_ids.iter().find(|&&(id, _)| id == entry_id) {
            resolve_local_size_id(id_dims, &int32_types, &const_u32_words)
                .map(sanitize_workgroup_size)
                .unwrap_or([1, 1, 1])
        } else {
            [1, 1, 1]
        }
    } else {
        [1, 1, 1]
    };

    let uses_unrooted_bda = main_entry_id.is_some_and(|entry_id| {
        detect_unrooted_bda_in_entry(
            words,
            entry_id,
            &funcs,
            &int32_types,
            &vec_types,
            &struct_members,
            &psb_ptr_types,
            &pc_vars,
            &const_u32_words,
            &const_ids,
        )
    });

    ComputeSpirvMeta {
        workgroup_size,
        uses_unrooted_bda,
    }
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
    /// Compute workgroup size (`LocalSize` / resolved `LocalSizeId`), defaulting to `[1, 1, 1]`.
    pub(crate) workgroup_size: [u32; 3],
    /// Whether the compute pipeline converts unrooted addresses to `PhysicalStorageBuffer` (`5349`).
    pub(crate) uses_unrooted_bda: bool,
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
    new_compute_pipeline_with_meta(host, id, ComputeSpirvMeta::default())
}

/// Wrap a [`ComputePipelineId`] together with parsed SPIR-V compute metadata in an
/// `ID3D12PipelineState` COM object.
pub fn new_compute_pipeline_with_meta(
    host: Arc<dyn HostGpu>,
    id: ComputePipelineId,
    meta: ComputeSpirvMeta,
) -> ComPtr<ID3D12PipelineState> {
    ComObject::new(
        &PSO_VTBL,
        PipelineState {
            inline_header_pad: std::array::from_fn(|_| AtomicU64::new(0)),
            host,
            kind: PipelineKind::Compute(id),
            root_params: None,
            workgroup_size: sanitize_workgroup_size(meta.workgroup_size),
            uses_unrooted_bda: meta.uses_unrooted_bda,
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
    new_compute_pipeline_with_root_params_and_meta(
        host,
        id,
        root_params,
        ComputeSpirvMeta::default(),
    )
}

/// Wrap a [`ComputePipelineId`] together with its root-signature parameter metadata and parsed
/// SPIR-V compute metadata in an `ID3D12PipelineState` COM object.
pub fn new_compute_pipeline_with_root_params_and_meta(
    host: Arc<dyn HostGpu>,
    id: ComputePipelineId,
    root_params: Vec<RootParamMeta>,
    meta: ComputeSpirvMeta,
) -> ComPtr<ID3D12PipelineState> {
    ComObject::new(
        &PSO_VTBL,
        PipelineState {
            inline_header_pad: std::array::from_fn(|_| AtomicU64::new(0)),
            host,
            kind: PipelineKind::Compute(id),
            root_params: Some(Arc::new(root_params)),
            workgroup_size: sanitize_workgroup_size(meta.workgroup_size),
            uses_unrooted_bda: meta.uses_unrooted_bda,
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
            workgroup_size: [1, 1, 1],
            uses_unrooted_bda: false,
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
            workgroup_size: [1, 1, 1],
            uses_unrooted_bda: false,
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
            workgroup_size: [1, 1, 1],
            uses_unrooted_bda: false,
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

    fn spv_module(insts: &[Vec<u32>]) -> Vec<u32> {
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
            spv_inst(61, &[2, 43, 42]), // u32 root constant 1 (UNROOTED)
            spv_inst(80, &[3, 44, 41, 43]), // uvec2(c0, c1)
            spv_inst(124, &[8, 45, 44]), // OpBitcast -> PSB pointer (UNROOTED!)
            spv_inst(61, &[2, 46, 45, 2, 4]),
            spv_inst(56, &[]),
        ]);
        assert_eq!(
            parse_compute_spirv_meta(&root_const_bda),
            ComputeSpirvMeta {
                workgroup_size: [8, 8, 1],
                uses_unrooted_bda: true,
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
            spv_inst(197, &[3, 47, 46, 44]), // root_va (rooted)
            spv_inst(245, &[3, 50, 47, 100, 52, 101]), // OpPhi(root_va, pre, next_va, latch)
            spv_inst(120, &[8, 51, 50]),     // OpConvertUToPtr(phi) -> ROOTED
            spv_inst(128, &[3, 52, 50, 12]), // next_va = phi + 4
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
            spv_inst(197, &[3, 47, 46, 44]), // root_va (rooted)
            spv_inst(245, &[3, 50, 47, 100, 52, 101]), // OpPhi(root_va, pre, loaded_va, latch)
            spv_inst(120, &[8, 51, 50]),     // OpConvertUToPtr(phi) -> UNROOTED!
            spv_inst(61, &[3, 52, 51, 2, 8]), // loaded_va = *phi (UNROOTED!)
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
}
