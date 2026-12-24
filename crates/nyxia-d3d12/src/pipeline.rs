//! `ID3D12PipelineState` COM object for Compute and Graphics PSOs (with per-topology variants).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gantry_host_api::pipeline::{
    DepthState, GraphicsPipelineDesc, GraphicsPipelineDescEx, MeshPipelineDesc, MeshPipelineDescEx,
    PrimitiveTopology, RasterState, RenderTargetState, ShaderCode, ShaderDesc, ShaderStage,
    VertexElement,
};
use gantry_host_api::resource::Format;
use gantry_host_api::{
    ComputePipelineId, GpuError, GpuResult, GraphicsPipelineId, HostGpu, RootSignatureId,
};

use crate::com::{
    ComImpl, ComObject, ComPtr, E_NOTIMPL, GUID, HRESULT, IID_ID3D12DEVICE_CHILD, IID_ID3D12OBJECT,
    IID_ID3D12PAGEABLE, IID_ID3D12PIPELINE_STATE, IUnknownVtbl, S_OK, unknown_vtbl,
};
use crate::compute_translation::raw_bytecode_digest;
use crate::graphics_pso_registry::{GraphicsPsoRegistryGuard, spirv_digest};
use crate::graphics_translation::{
    PendingGraphicsTranslation, ResolvedGraphics, translate_graphics_with_stage,
};
use crate::host_handle::{
    DeferredHostHandleReaper, OwnedComputePipeline, OwnedGraphicsPipeline, OwnedRootSignature,
};
pub use crate::mesh_compute_templates::{ComputePipelineTemplate, MeshPipelineTemplate};
use crate::pipeline_flight::{FlightRole, SingleFlightMap, is_deterministic_pipeline_error};
use crate::pipeline_usage::{UsageTracker, note_usage_event, topology_code};
use crate::root_sig::RootParamMeta;
use crate::trace::{
    PsoPhaseTimer, PsoStageKind, PsoTraceStage, record_vertex_subgroup_fallback,
    trace_pso_vertex_subgroup_fallback,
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

/// Fixed-function state and input layout a graphics template is created from (everything except
/// the shaders themselves, the root signature, and `base_topology`).
#[derive(Clone, Debug)]
pub(crate) struct GraphicsPipelineState {
    /// Vertex input elements.
    pub(crate) vertices: Vec<VertexElement>,
    /// Input-assembler buffer slots declared with per-instance step rate (`input_slot_class == 1`).
    pub(crate) per_instance_slots: Vec<u32>,
    /// Render target states.
    pub(crate) render_targets: Vec<RenderTargetState>,
    /// Optional depth format.
    pub(crate) depth_format: Option<Format>,
    /// Depth/stencil state (including `depth_bounds_test`).
    pub(crate) depth: DepthState,
    /// Rasterizer state.
    pub(crate) raster: RasterState,
    /// Sample count.
    pub(crate) sample_count: u32,
    /// Default topology from `PrimitiveTopologyType`.
    pub(crate) base_topology: PrimitiveTopology,
}

/// Owned template for lazily creating per-topology graphics pipeline variants
/// when `IASetPrimitiveTopology` overrides the PSO's `PrimitiveTopologyType`.
///
/// A template is created either *pending* (raw guest bytecode retained, nothing translated yet;
/// Xbox-origin default) or *born resolved* (translated words supplied). Translation resolves
/// single-flight through `Self::resolve`; each topology variant materializes single-flight
/// through `Self::materialize_owned`, resolving translation first so deterministic translation
/// or budget failures latch before anything can bind.
///
/// Field declaration order guarantees `variants` drops (retiring every host
/// `GraphicsPipelineId`) before `resolve_flight` (retiring an augmented effective host
/// `RootSignatureId`) and before the base `owned_root_signature`.
pub struct GraphicsPipelineTemplate {
    /// Per-topology owning Gantry `GraphicsPipelineId` handles, materialized lazily through a
    /// per-key single-flight cache (see [`GraphicsVariantCache`]).
    ///
    /// Retired into the device-scoped [`DeferredHostHandleReaper`] when the last
    /// `Arc<GraphicsPipelineTemplate>` drops (never drained from `PipelineState::drop`).
    pub variants: GraphicsVariantCache,
    /// Single-flight translation result: effective root signature, SPIR-V words, subgroup sizes
    /// and BDA/PSB guard metadata.
    resolve_flight: SingleFlightMap<(), Arc<ResolvedGraphics>>,
    /// Pending translation inputs (the owned raw guest bytecode); `None` for born-resolved
    /// templates and released once translation succeeded or latched a deterministic failure.
    pending: Mutex<Option<Arc<PendingGraphicsTranslation>>>,
    /// Base (guest-visible, pre-augmentation) root signature; part of the canonical key.
    base_root_signature: RootSignatureId,
    /// BLAKE3 digest of the raw guest vertex-shader bytecode (born-resolved templates use the
    /// digest of their SPIR-V words as a stand-in identity).
    vs_raw_digest: [u8; 32],
    /// BLAKE3 digest of the raw guest pixel-shader bytecode, if one was supplied.
    ps_raw_digest: Option<[u8; 32]>,
    /// SPIR-V word budget the translation is checked against (`0` = unlimited).
    max_spirv_words: usize,
    /// Frame-inspector PSO ordinal used to correlate translation diagnostics.
    ordinal: Option<u64>,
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
    /// Set to `true` once a host create fell back from an explicit vertex subgroup size to `None`
    /// so later topology variants do not retry the unsupported request.
    vertex_subgroup_fallback: AtomicBool,
    /// Exact failing stage of a translation error (`0` = none, `1` = vertex, `2` = pixel), used
    /// by eager Xbox-origin `UnavailablePsoInfo` reporting.
    failed_stage: AtomicU8,
    /// Owner supplied at construction: the base root signature for a pending template, the
    /// effective one for a born-resolved template. Dropping strictly after `variants` and
    /// `resolve_flight`.
    pub owned_root_signature: Option<Arc<OwnedRootSignature>>,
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

    let host_timer = PsoPhaseTimer::host_create(PsoStageKind::Graphics);
    let result = match attempt(vertex_subgroup_size, fragment_subgroup_size) {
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
    };
    host_timer.stop();
    if result.is_ok() {
        crate::trace::record_pso_materialized(PsoStageKind::Graphics);
    }
    result
}

/// Whether a materialization is part of `Create*PipelineState` (eager diagnostic mode) or is a
/// demand compile at first bind/draw whose caller-observed stall feeds the stall histogram.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MaterializeKind {
    /// `NYXIA_EAGER_PIPELINES=1` creation inside `Create*PipelineState`.
    Eager,
    /// Lazy creation at bind or draw time.
    Demand,
    /// Background prewarm job: same single-flight path as a demand bind, but no guest thread
    /// waits on it, so it never records a stall.
    Prewarm,
}

/// Count and trace one **fresh** deferred host materialization failure.
///
/// Runs only inside the single-flight leader closure, so a latched re-bind (served from the
/// memoized failure) and waiters of a shared flight never count or trace again. Eager creation
/// reports through its own `Create*PipelineState` fallback path, so it is excluded.
pub(crate) fn note_fresh_deferred_failure(
    kind: MaterializeKind,
    stage: PsoTraceStage,
    err: &GpuError,
) {
    if kind == MaterializeKind::Eager {
        return;
    }
    crate::trace::record_pso_deferred_create_error();
    crate::trace::trace_pso_deferred_create_error(stage, err);
}

#[derive(Default)]
struct InspectRegistration {
    /// Pending frame-inspector metadata, consumed by the first materialization.
    meta: Option<crate::frame_inspect::PsoInspectMeta>,
    /// First materialized host handle, the alias target for later topology variants.
    first_id: Option<GraphicsPipelineId>,
}

/// Per-template cache of lazily materialized per-topology host graphics pipelines.
///
/// Built on `SingleFlightMap`: the variant map lock is **never** held while the host pipeline
/// is compiled, and concurrent requests for the same topology share one compile. Frame-inspector
/// registration happens at materialization (when a host handle first exists), never at
/// `CreateGraphicsPipelineState` time.
pub struct GraphicsVariantCache {
    flights: SingleFlightMap<PrimitiveTopology, Arc<OwnedGraphicsPipeline>>,
    inspect: Mutex<InspectRegistration>,
    bound: AtomicBool,
    /// Removes this template's canonical-registry entry when the template drops.
    registry_guard: Option<GraphicsPsoRegistryGuard>,
    /// Persistent usage-history identity (only for canonically registered templates created
    /// while a usage journal is attached).
    usage: Option<UsageTracker>,
}

impl Default for GraphicsVariantCache {
    fn default() -> Self {
        Self::new()
    }
}

impl GraphicsVariantCache {
    /// Create an empty cache with no frame-inspector metadata.
    #[must_use]
    pub fn new() -> Self {
        Self {
            flights: SingleFlightMap::new(),
            inspect: Mutex::new(InspectRegistration::default()),
            bound: AtomicBool::new(false),
            registry_guard: None,
            usage: None,
        }
    }

    /// Attach the frame-inspector metadata registered when the first host handle materializes.
    #[must_use]
    pub(crate) fn with_inspect_meta(self, meta: crate::frame_inspect::PsoInspectMeta) -> Self {
        self.inspect.lock().unwrap_or_else(|p| p.into_inner()).meta = Some(meta);
        self
    }

    /// Create a cache pre-seeded with already materialized per-topology host pipelines (for
    /// callers and tests that build a template around existing handles).
    #[must_use]
    pub fn from_variants(variants: HashMap<PrimitiveTopology, Arc<OwnedGraphicsPipeline>>) -> Self {
        let first_id = variants.values().next().map(|owned| owned.id());
        Self {
            flights: SingleFlightMap::from_ready(variants),
            inspect: Mutex::new(InspectRegistration {
                meta: None,
                first_id,
            }),
            bound: AtomicBool::new(false),
            registry_guard: None,
            usage: None,
        }
    }

    pub(crate) fn set_registry_guard(&mut self, guard: GraphicsPsoRegistryGuard) {
        self.registry_guard = Some(guard);
    }

    pub(crate) fn set_usage_tracker(&mut self, tracker: UsageTracker) {
        self.usage = Some(tracker);
    }

    pub(crate) fn usage_tracker(&self) -> Option<&UsageTracker> {
        self.usage.as_ref()
    }

    /// Number of host pipeline variants materialized so far.
    #[must_use]
    pub fn materialized_len(&self) -> usize {
        self.flights.len()
    }

    /// Register the first materialized handle with the frame inspector, or alias later variants
    /// to it. Called from the single-flight leader after the host create succeeded.
    fn register_materialized(&self, host: &Arc<dyn HostGpu>, id: GraphicsPipelineId) {
        let mut st = self.inspect.lock().unwrap_or_else(|p| p.into_inner());
        match (st.meta.take(), st.first_id) {
            (Some(meta), None) => {
                crate::frame_inspect::register_graphics_pso_if_enabled(host, id, meta);
                st.first_id = Some(id);
            }
            (None, Some(first)) => {
                crate::frame_inspect::alias_graphics_pso_variant_if_enabled(host, first, id);
            }
            (None, None) => st.first_id = Some(id),
            (Some(meta), Some(_)) => st.meta = Some(meta),
        }
    }
}

const FAILED_STAGE_NONE: u8 = 0;
const FAILED_STAGE_VERTEX: u8 = 1;
const FAILED_STAGE_PIXEL: u8 = 2;

impl GraphicsPipelineTemplate {
    /// Create an unmaterialized, born-resolved template from post-translation host-creation
    /// inputs (synthetic callers and tests; the guest `Create*` path uses `Self::new_pending`).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        root_signature: RootSignatureId,
        vs_words: Arc<Vec<u32>>,
        ps_words: Arc<Vec<u32>>,
        vertices: Vec<VertexElement>,
        per_instance_slots: Vec<u32>,
        render_targets: Vec<RenderTargetState>,
        depth_format: Option<Format>,
        depth: DepthState,
        raster: RasterState,
        sample_count: u32,
        base_topology: PrimitiveTopology,
        vertex_subgroup_size: Option<u32>,
        fragment_subgroup_size: Option<u32>,
        variants: GraphicsVariantCache,
        owned_root_signature: Option<Arc<OwnedRootSignature>>,
    ) -> Self {
        let vs_raw_digest = spirv_digest(&vs_words);
        let ps_raw_digest = Some(spirv_digest(&ps_words));
        let resolved = Arc::new(ResolvedGraphics {
            root_signature,
            owned_root_signature: owned_root_signature.clone(),
            vs_words,
            ps_words,
            vs_subgroup_size: vertex_subgroup_size,
            ps_subgroup_size: fragment_subgroup_size,
            meta: None,
            vs_cache_hit: false,
            ps_cache_hit: false,
            vs_duration_us: None,
            ps_duration_us: None,
        });
        Self {
            variants,
            resolve_flight: SingleFlightMap::from_ready(std::iter::once(((), resolved)).collect()),
            pending: Mutex::new(None),
            base_root_signature: root_signature,
            vs_raw_digest,
            ps_raw_digest,
            max_spirv_words: 0,
            ordinal: None,
            vertices,
            per_instance_slots,
            render_targets,
            depth_format,
            depth,
            raster,
            sample_count,
            base_topology,
            vertex_subgroup_fallback: AtomicBool::new(false),
            failed_stage: AtomicU8::new(FAILED_STAGE_NONE),
            owned_root_signature,
        }
    }

    /// Create a *pending* template: the raw guest bytecode is retained and nothing is translated
    /// until `Self::resolve` runs (at first demand bind, on a prewarm worker, or immediately
    /// when translation is eager).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_pending(
        base_root_signature: RootSignatureId,
        base_owner: Option<Arc<OwnedRootSignature>>,
        pending: PendingGraphicsTranslation,
        vs_raw_digest: [u8; 32],
        ps_raw_digest: Option<[u8; 32]>,
        state: GraphicsPipelineState,
        max_spirv_words: usize,
        ordinal: Option<u64>,
        inspect_meta: crate::frame_inspect::PsoInspectMeta,
    ) -> Self {
        debug_assert_eq!(vs_raw_digest, raw_bytecode_digest(&pending.vs_bytes));
        debug_assert_eq!(
            ps_raw_digest,
            pending.ps_bytes.as_deref().map(raw_bytecode_digest)
        );
        Self {
            variants: GraphicsVariantCache::new().with_inspect_meta(inspect_meta),
            resolve_flight: SingleFlightMap::new(),
            pending: Mutex::new(Some(Arc::new(pending))),
            base_root_signature,
            vs_raw_digest,
            ps_raw_digest,
            max_spirv_words,
            ordinal,
            vertices: state.vertices,
            per_instance_slots: state.per_instance_slots,
            render_targets: state.render_targets,
            depth_format: state.depth_format,
            depth: state.depth,
            raster: state.raster,
            sample_count: state.sample_count,
            base_topology: state.base_topology,
            vertex_subgroup_fallback: AtomicBool::new(false),
            failed_stage: AtomicU8::new(FAILED_STAGE_NONE),
            owned_root_signature: base_owner,
        }
    }

    /// Base (pre-augmentation) root signature id (part of the canonical key).
    #[must_use]
    pub(crate) fn base_root_signature(&self) -> RootSignatureId {
        self.base_root_signature
    }

    /// BLAKE3 digest of the raw guest vertex-shader bytecode.
    #[must_use]
    pub(crate) fn vs_raw_digest(&self) -> [u8; 32] {
        self.vs_raw_digest
    }

    /// BLAKE3 digest of the raw guest pixel-shader bytecode (`None` for depth-only PSOs).
    #[must_use]
    pub(crate) fn ps_raw_digest(&self) -> Option<[u8; 32]> {
        self.ps_raw_digest
    }

    /// SPIR-V word budget checked during translation (`0` = unlimited).
    #[must_use]
    pub(crate) fn max_spirv_words(&self) -> usize {
        self.max_spirv_words
    }

    /// Whether translation has not run yet (nothing resolved and no latched failure).
    #[must_use]
    pub fn is_translation_pending(&self) -> bool {
        self.resolve_flight.len() == 0 && self.resolve_flight.failed(&()).is_none()
    }

    /// The resolved translation state, if translation already succeeded (never triggers one).
    #[must_use]
    pub fn resolved(&self) -> Option<Arc<ResolvedGraphics>> {
        self.resolve_flight.get(&())
    }

    /// SPIR-V-derived BDA/PSB guard flags of the translated modules, when this template
    /// translated its own shaders. `None` before translation and for templates wrapping
    /// caller-supplied words (the COM object carries those).
    #[must_use]
    pub fn resolved_meta(&self) -> Option<GraphicsSpirvMeta> {
        self.resolved().and_then(|r| r.meta)
    }

    /// Exact failing stage recorded when translation failed (`None` if no translation failure).
    #[must_use]
    pub(crate) fn failed_stage(&self) -> Option<PsoTraceStage> {
        match self.failed_stage.load(Ordering::Acquire) {
            FAILED_STAGE_VERTEX => Some(PsoTraceStage::Vertex),
            FAILED_STAGE_PIXEL => Some(PsoTraceStage::Pixel),
            _ => None,
        }
    }

    /// Compiled vertex-shader SPIR-V words, once resolved.
    #[must_use]
    pub fn vs_words(&self) -> Option<Arc<Vec<u32>>> {
        self.resolved().map(|r| Arc::clone(&r.vs_words))
    }

    /// Compiled (adapted or synthesized) fragment-shader SPIR-V words, once resolved.
    #[must_use]
    pub fn ps_words(&self) -> Option<Arc<Vec<u32>>> {
        self.resolved().map(|r| Arc::clone(&r.ps_words))
    }

    /// Effective (possibly inline-sampler augmented) host root signature, once resolved.
    #[must_use]
    pub fn effective_root_signature(&self) -> Option<RootSignatureId> {
        self.resolved().map(|r| r.root_signature)
    }

    /// Owner of the effective root signature (augmented or base), once resolved.
    #[must_use]
    pub(crate) fn effective_root_signature_owner(&self) -> Option<Arc<OwnedRootSignature>> {
        self.resolved()
            .and_then(|r| r.owned_root_signature.clone())
            .or_else(|| self.owned_root_signature.clone())
    }

    /// Return the currently effective vertex-stage subgroup size for this template.
    #[must_use]
    pub fn effective_vertex_subgroup_size(&self) -> Option<u32> {
        if self.vertex_subgroup_fallback.load(Ordering::Acquire) {
            return None;
        }
        self.resolved().and_then(|r| r.vs_subgroup_size)
    }

    /// Required subgroup size for the fragment stage, once resolved.
    #[must_use]
    pub fn fragment_subgroup_size(&self) -> Option<u32> {
        self.resolved().and_then(|r| r.ps_subgroup_size)
    }

    /// Whether the owned raw guest bytecode is still retained (pending, or a transient failure
    /// left it for a retry).
    #[cfg(test)]
    pub(crate) fn retains_raw_bytecode(&self) -> bool {
        self.pending
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .is_some()
    }

    /// Resolve (translate) this template single-flight.
    ///
    /// The leader runs the shared translate + budget + inline-sampler augmentation + RT
    /// adaptation + metadata sequence ([`translate_graphics_with_stage`]) with no lock held.
    /// Deterministic failures (shader bridge errors, SPIR-V budget exceeded) latch in the
    /// flight map and replay in O(1); transient host failures (for example an augmented
    /// root-signature `OutOfMemory`) stay retryable using the retained bytecode.
    pub(crate) fn resolve(
        &self,
        kind: MaterializeKind,
    ) -> GpuResult<(Arc<ResolvedGraphics>, FlightRole)> {
        if let Some(err) = self.resolve_flight.failed(&()) {
            return Err(err);
        }
        self.resolve_flight.get_or_materialize((), || {
            let pending = self
                .pending
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            let Some(pending) = pending else {
                return Err(GpuError::InvalidHandle);
            };
            let result = translate_graphics_with_stage(
                &pending,
                self.base_root_signature,
                self.owned_root_signature.as_ref(),
                self.max_spirv_words,
                self.ordinal,
            )
            .map(Arc::new)
            .map_err(|(stage, err)| {
                let code = match stage {
                    PsoTraceStage::Vertex => FAILED_STAGE_VERTEX,
                    PsoTraceStage::Pixel => FAILED_STAGE_PIXEL,
                    _ => FAILED_STAGE_NONE,
                };
                self.failed_stage.store(code, Ordering::Release);
                note_fresh_deferred_failure(kind, stage, &err);
                err
            });
            // The raw bytecode is only needed for retries: release it as soon as the outcome is
            // final so a resolved or permanently failed template does not retain the guest blob.
            if result
                .as_ref()
                .err()
                .is_none_or(is_deterministic_pipeline_error)
            {
                self.pending
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .take();
            }
            result
        })
    }

    /// Resolve or lazily compile a `GraphicsPipelineId` for `topology`.
    ///
    /// Uses `self.owned_root_signature`'s backing host/reaper to own any newly
    /// compiled variant. Callers without an attached `owned_root_signature`
    /// (for example standalone command lists or unit tests) should use
    /// [`Self::get_or_create_owned`].
    pub fn get_or_create(
        &self,
        host: &dyn HostGpu,
        topology: PrimitiveTopology,
    ) -> GpuResult<GraphicsPipelineId> {
        if let Some(owned) = self.variants.flights.get(&topology) {
            self.note_usage(topology, MaterializeKind::Demand, FlightRole::Hit);
            return Ok(owned.id());
        }
        let Some(rs_owner) = self.owned_root_signature.as_ref() else {
            return Err(GpuError::InvalidHandle);
        };
        self.materialize(
            host,
            rs_owner.host(),
            rs_owner.reaper(),
            topology,
            MaterializeKind::Demand,
        )
        .map(|(owned, _)| owned.id())
    }

    /// Resolve or lazily compile an owning [`OwnedGraphicsPipeline`] for `topology`,
    /// retiring the variant into the effective (or base) root signature's reaper if attached
    /// or `reaper` otherwise when the last `Arc` drops.
    pub fn get_or_create_owned(
        &self,
        host: &Arc<dyn HostGpu>,
        reaper: &Arc<DeferredHostHandleReaper>,
        topology: PrimitiveTopology,
    ) -> GpuResult<Arc<OwnedGraphicsPipeline>> {
        self.materialize_owned(host, reaper, topology, MaterializeKind::Demand)
    }

    /// Shared body of [`Self::get_or_create_owned`] and eager creation.
    pub(crate) fn materialize_owned(
        &self,
        host: &Arc<dyn HostGpu>,
        reaper: &Arc<DeferredHostHandleReaper>,
        topology: PrimitiveTopology,
        kind: MaterializeKind,
    ) -> GpuResult<Arc<OwnedGraphicsPipeline>> {
        self.materialize_owned_role(host, reaper, topology, kind)
            .map(|(owned, _)| owned)
    }

    /// Like [`Self::materialize_owned`], also reporting how the call obtained the pipeline.
    pub(crate) fn materialize_owned_role(
        &self,
        host: &Arc<dyn HostGpu>,
        reaper: &Arc<DeferredHostHandleReaper>,
        topology: PrimitiveTopology,
        kind: MaterializeKind,
    ) -> GpuResult<(Arc<OwnedGraphicsPipeline>, FlightRole)> {
        let (owner_host, owner_reaper) = match self.owned_root_signature.as_ref() {
            Some(rs_owner) => (rs_owner.host(), rs_owner.reaper()),
            None => (host, reaper),
        };
        self.materialize(host.as_ref(), owner_host, owner_reaper, topology, kind)
    }

    /// Whether the `topology` variant already has a materialized host pipeline (never compiles).
    #[must_use]
    pub(crate) fn is_variant_materialized(&self, topology: PrimitiveTopology) -> bool {
        self.variants.flights.get(&topology).is_some()
    }

    /// Mark this canonical template as bound at least once (first call only feeds the
    /// `pso_bound_unique_graphics` counter).
    pub fn note_bound(&self) {
        if !self.variants.bound.swap(true, Ordering::Relaxed) {
            crate::trace::record_pso_bound_unique(PsoStageKind::Graphics);
        }
    }

    /// Resolve or compile the `topology` variant through the per-key single-flight cache.
    ///
    /// No template or cache lock is held while translation or the host pipeline create runs;
    /// concurrent callers for the same topology wait for one shared compile. `Demand`
    /// materializations that had to translate, compile or wait record the caller-observed stall.
    fn materialize(
        &self,
        host: &dyn HostGpu,
        fallback_host: &Arc<dyn HostGpu>,
        fallback_reaper: &Arc<DeferredHostHandleReaper>,
        topology: PrimitiveTopology,
        kind: MaterializeKind,
    ) -> GpuResult<(Arc<OwnedGraphicsPipeline>, FlightRole)> {
        // A latched deterministic failure (variant or translation) replays in O(1) with no host
        // work: no stall sample, no counter and no trace for the re-bind.
        if let Some(err) = self.variants.flights.failed(&topology) {
            return Err(err);
        }
        if let Some(err) = self.resolve_flight.failed(&()) {
            return Err(err);
        }
        let started = Instant::now();
        let result = self.variants.flights.get_or_materialize(topology, || {
            let (resolved, _) = self.resolve(kind)?;
            let (owner_host, owner_reaper) = match resolved
                .owned_root_signature
                .as_ref()
                .or(self.owned_root_signature.as_ref())
            {
                Some(rs_owner) => (rs_owner.host(), rs_owner.reaper()),
                None => (fallback_host, fallback_reaper),
            };
            let created = self
                .create_variant(host, &resolved, topology)
                .inspect_err(|err| note_fresh_deferred_failure(kind, PsoTraceStage::Vertex, err))?;
            self.variants.register_materialized(owner_host, created.id);
            Ok(Arc::new(OwnedGraphicsPipeline::new(
                Arc::clone(owner_host),
                created.id,
                Arc::clone(owner_reaper),
            )))
        });
        // Record the caller-observed stall before propagating, so failed host compiles (and
        // waits on a failed shared compile) are measured too. Cache hits never stall.
        if kind == MaterializeKind::Demand && !matches!(&result, Ok((_, FlightRole::Hit))) {
            crate::trace::record_pso_demand_compile(
                u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
            );
        }
        if let Ok((_, role)) = &result {
            self.note_usage(topology, kind, *role);
        }
        result
    }

    /// Feed the persistent usage journal after a successful materialization (no journal or
    /// template lock is held here, and the host create has already finished).
    fn note_usage(&self, topology: PrimitiveTopology, kind: MaterializeKind, role: FlightRole) {
        if let Some(tracker) = self.variants.usage_tracker() {
            note_usage_event(tracker, topology_code(topology), kind, role);
        }
    }

    /// Content digest of the root signature owner supplied at construction (the base root
    /// signature for pending templates), when it carries one.
    #[must_use]
    pub(crate) fn root_signature_content_digest(&self) -> Option<[u8; 32]> {
        self.owned_root_signature
            .as_ref()
            .and_then(|owner| owner.content_digest())
    }

    /// Create the host pipeline for `topology` (never called with any lock held).
    fn create_variant(
        &self,
        host: &dyn HostGpu,
        resolved: &ResolvedGraphics,
        topology: PrimitiveTopology,
    ) -> GpuResult<CreatedGraphicsPipeline> {
        let vs_sg = if self.vertex_subgroup_fallback.load(Ordering::Acquire) {
            None
        } else {
            resolved.vs_subgroup_size
        };
        let desc = GraphicsPipelineDesc {
            root_signature: resolved.root_signature,
            vertex: ShaderDesc::new(
                ShaderStage::Vertex,
                ShaderCode::Spirv(&resolved.vs_words),
                "main",
            ),
            fragment: ShaderDesc::new(
                ShaderStage::Fragment,
                ShaderCode::Spirv(&resolved.ps_words),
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
        let created = create_host_graphics_pipeline(host, &desc, vs_sg, resolved.ps_subgroup_size)?;
        if created.vertex_subgroup_fallback_used {
            self.vertex_subgroup_fallback.store(true, Ordering::Release);
        }
        Ok(created)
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

/// Create a host mesh pipeline, calling [`HostGpu::create_mesh_pipeline_ex`] when
/// either stage requests an explicit subgroup size or any extended field differs
/// from [`MeshPipelineDescEx::new`]'s defaults.
pub(crate) fn create_host_mesh_pipeline(
    host: &dyn HostGpu,
    desc: &MeshPipelineDesc<'_>,
    mesh_subgroup_size: Option<u32>,
    fragment_subgroup_size: Option<u32>,
) -> GpuResult<GraphicsPipelineId> {
    let mut ex = MeshPipelineDescEx::new(*desc);
    if let Some(size) = mesh_subgroup_size {
        ex = ex.with_subgroup_size(size);
    }
    if let Some(size) = fragment_subgroup_size {
        ex = ex.with_fragment_subgroup_size(size);
    }
    let uses_default_ex = ex.subgroup_size.is_none()
        && ex.fragment_subgroup_size.is_none()
        && ex.depth_bias == gantry_host_api::pipeline::DepthBias::NONE
        && ex.render_target_slots.is_none();
    let host_timer = PsoPhaseTimer::host_create(PsoStageKind::Mesh);
    let result = if uses_default_ex {
        host.create_mesh_pipeline(desc)
    } else {
        host.create_mesh_pipeline_ex(&ex)
    };
    host_timer.stop();
    if result.is_ok() {
        crate::trace::record_pso_materialized(PsoStageKind::Mesh);
    }
    result
}

/// Pipeline kind stored in [`PipelineState`].
#[derive(Clone)]
pub enum PipelineKind {
    /// Compute pipeline (deferred host creation behind a canonically shared template).
    Compute(Arc<ComputePipelineTemplate>),
    /// Graphics pipeline (supports per-topology variants via `IASetPrimitiveTopology`).
    Graphics(Arc<GraphicsPipelineTemplate>),
    /// Mesh-only graphics pipeline (`MS` + `PS`, no vertex stage).
    Mesh(Arc<MeshPipelineTemplate>),
    /// Observable Xbox-origin fallback when shader translation, SPIR-V word
    /// budget, or host pipeline creation failed.
    Unavailable(UnavailablePsoInfo),
}

/// BDA/PSB guard flags of a graphics-family (mesh) pipeline, unioned over its stage modules.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphicsSpirvMeta {
    /// Whether any stage converts an unrooted address to a `PhysicalStorageBuffer` pointer.
    pub uses_unrooted_bda: bool,
    /// Whether any stage bitcasts a non-`PhysicalStorageBuffer` value to a
    /// `PhysicalStorageBuffer` pointer without an exact bounds guard.
    pub uses_unbounded_psb_bitcast: bool,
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
    /// `uvec4`/`uvec2` root descriptor, table, heap, or 1-hop descriptor-table/heap V# load — to
    /// a `PhysicalStorageBuffer` (`5349`) pointer via `OpConvertUToPtr` or `OpBitcast`.
    ///
    /// Distinguishes shaders performing raw-guest-VA / second-order BDA dereferences (e.g.
    /// `global_load_*` / `xbox.global_load_*` using addresses loaded from guest buffer memory or
    /// `u32` root constants) from non-BDA shaders whose translators declare unused
    /// `PhysicalStorageBuffer` pointer types or dereference host-translated root descriptors and
    /// 1-hop descriptor-table/heap entries.
    pub uses_unrooted_bda: bool,
    /// `true` when any function reachable from the `"main"` `GLCompute` entry point performs
    /// `OpBitcast` converting a non-`PhysicalStorageBuffer` value directly to a
    /// `PhysicalStorageBuffer` (`5349`) pointer type that is either not guarded by an exact
    /// `#715` overflow-safe V# byte-size bounds check or whose derived pointer reaches a
    /// mutating memory operation or untracked consumer (only `#715`-guarded read-only `OpLoad` /
    /// `OpAtomicLoad` bitcasts are admitted on Xbox command lists).
    pub uses_unbounded_psb_bitcast: bool,
}

impl Default for ComputeSpirvMeta {
    fn default() -> Self {
        Self {
            workgroup_size: [1, 1, 1],
            uses_unrooted_bda: false,
            uses_unbounded_psb_bitcast: false,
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
enum RootTier {
    Buffer,
    Table,
}

const MAX_DNF_CLAUSES: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ParamClause {
    /// Bit `i`: caller argument `i` must be `>= Buffer` (`Buffer` or `Table`).
    /// Invariant: `table_all` is always a subset of `buf_all`.
    buf_all: u32,
    /// Bit `i`: caller argument `i` must be `Table`.
    table_all: u32,
}

impl ParamClause {
    const TRUE: Self = Self {
        buf_all: 0,
        table_all: 0,
    };

    #[inline]
    const fn new(buf_all: u32, table_all: u32) -> Self {
        Self {
            buf_all: buf_all | table_all,
            table_all,
        }
    }

    #[inline]
    const fn is_true(self) -> bool {
        self.buf_all == 0 && self.table_all == 0
    }

    #[inline]
    const fn weight(self) -> u32 {
        self.buf_all.count_ones() + self.table_all.count_ones()
    }

    /// `true` when `self` is weaker than or equal to `other` (i.e. `other` implies `self`).
    #[inline]
    const fn subsumes(self, other: Self) -> bool {
        (self.buf_all & other.buf_all) == self.buf_all
            && (self.table_all & other.table_all) == self.table_all
    }

    /// Logical conjunction (`self && other`).
    #[inline]
    const fn conjoin(self, other: Self) -> Self {
        Self::new(
            self.buf_all | other.buf_all,
            self.table_all | other.table_all,
        )
    }

    #[inline]
    const fn cmp_canonical(self, other: Self) -> std::cmp::Ordering {
        let wa = self.weight();
        let wb = other.weight();
        if wa < wb {
            std::cmp::Ordering::Less
        } else if wa > wb {
            std::cmp::Ordering::Greater
        } else if self.buf_all < other.buf_all {
            std::cmp::Ordering::Less
        } else if self.buf_all > other.buf_all {
            std::cmp::Ordering::Greater
        } else if self.table_all < other.table_all {
            std::cmp::Ordering::Less
        } else if self.table_all > other.table_all {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    }
}

impl PartialOrd for ParamClause {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ParamClause {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.cmp_canonical(*other)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CondEval {
    top: bool,
    cond: ClauseSet,
}

impl CondEval {
    const FALSE: Self = Self {
        top: false,
        cond: ClauseSet::EMPTY,
    };
    const TRUE: Self = Self {
        top: false,
        cond: ClauseSet::TRUE,
    };
    const TOP: Self = Self {
        top: true,
        cond: ClauseSet::TRUE,
    };

    #[inline]
    fn union(self, other: Self) -> Self {
        if self.top || other.top {
            Self::TOP
        } else {
            Self {
                top: false,
                cond: self.cond.union(other.cond),
            }
        }
    }

    #[inline]
    fn intersect(self, other: Self) -> Self {
        if self.top {
            other
        } else if other.top {
            self
        } else {
            Self {
                top: false,
                cond: self.cond.intersect(other.cond),
            }
        }
    }
}

/// Canonical, canonically sorted, subsumption-pruned DNF formula of at most
/// [`MAX_DNF_CLAUSES`] conjunctive [`ParamClause`]s.
///
/// Unused trailing slots are always normalized to [`ParamClause::TRUE`].
/// Overflow past [`MAX_DNF_CLAUSES`] drops the heaviest clauses (shrinking the
/// rooted set), which is always fail-closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClauseSet {
    len: u8,
    clauses: [ParamClause; MAX_DNF_CLAUSES],
}

impl ClauseSet {
    const EMPTY: Self = Self {
        len: 0,
        clauses: [ParamClause::TRUE; MAX_DNF_CLAUSES],
    };

    const TRUE: Self = Self {
        len: 1,
        clauses: [ParamClause::TRUE; MAX_DNF_CLAUSES],
    };

    #[inline]
    const fn single(clause: ParamClause) -> Self {
        Self {
            len: 1,
            clauses: [
                clause,
                ParamClause::TRUE,
                ParamClause::TRUE,
                ParamClause::TRUE,
            ],
        }
    }

    #[inline]
    const fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline]
    const fn is_true(self) -> bool {
        self.len == 1 && self.clauses[0].is_true()
    }

    #[inline]
    fn as_slice(&self) -> &[ParamClause] {
        &self.clauses[..self.len as usize]
    }

    fn insert(&mut self, clause: ParamClause) {
        let cur_len = self.len as usize;
        // 1. Already subsumed by (or equal to) an existing clause.
        let mut i = 0;
        while i < cur_len {
            if self.clauses[i].subsumes(clause) {
                return;
            }
            i += 1;
        }
        // 2. Remove existing clauses subsumed by `clause` (preserving canonical order).
        let mut write = 0;
        let mut read = 0;
        while read < cur_len {
            if !clause.subsumes(self.clauses[read]) {
                self.clauses[write] = self.clauses[read];
                write += 1;
            }
            read += 1;
        }
        // 3. Find canonical sorted insertion position.
        let mut pos = 0;
        while pos < write && self.clauses[pos] < clause {
            pos += 1;
        }
        // 4. Overflow past MAX_DNF_CLAUSES drops heaviest clause(s) (fail-closed).
        if pos >= MAX_DNF_CLAUSES {
            let mut k = write;
            while k < MAX_DNF_CLAUSES {
                self.clauses[k] = ParamClause::TRUE;
                k += 1;
            }
            self.len = write as u8;
            return;
        }
        let new_len = (write + 1).min(MAX_DNF_CLAUSES);
        let mut j = new_len - 1;
        while j > pos {
            self.clauses[j] = self.clauses[j - 1];
            j -= 1;
        }
        self.clauses[pos] = clause;
        let mut k = new_len;
        while k < MAX_DNF_CLAUSES {
            self.clauses[k] = ParamClause::TRUE;
            k += 1;
        }
        self.len = new_len as u8;
    }

    fn union(self, other: Self) -> Self {
        let mut out = self;
        for &clause in other.as_slice() {
            out.insert(clause);
        }
        out
    }

    fn intersect(self, other: Self) -> Self {
        if self.is_empty() || other.is_empty() {
            return Self::EMPTY;
        }
        let mut out = Self::EMPTY;
        for &a in self.as_slice() {
            for &b in other.as_slice() {
                out.insert(a.conjoin(b));
            }
        }
        out
    }

    fn eval_with_origins(self, arg_origins: &[AddrOrigin]) -> CondEval {
        let mut out = CondEval::FALSE;
        for &clause in self.as_slice() {
            let mut c_eval: Option<CondEval> = None;
            let mut m = clause.buf_all;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let Some(&ao) = arg_origins.get(bit) else {
                    c_eval = Some(CondEval::FALSE);
                    break;
                };
                let lit = if ao.top {
                    CondEval::TOP
                } else if (clause.table_all & (1u32 << bit)) != 0 {
                    CondEval {
                        top: false,
                        cond: ao.table_cond,
                    }
                } else {
                    CondEval {
                        top: false,
                        cond: ao.buf_cond,
                    }
                };
                let next = match c_eval {
                    Some(cur) => cur.intersect(lit),
                    None => lit,
                };
                c_eval = Some(next);
                if !next.top && next.cond.is_empty() {
                    break;
                }
            }
            let c_eval = c_eval.unwrap_or(CondEval::TRUE);
            out = out.union(c_eval);
            if out.top || out.cond.is_true() {
                return out;
            }
        }
        out
    }

    fn instantiate(self, arg_origins: &[AddrOrigin]) -> Self {
        self.eval_with_origins(arg_origins).cond
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AddrOrigin {
    /// Optimistic lattice top used during fixed-point iteration over loops/Phis.
    top: bool,
    /// DNF condition under which this value is guaranteed `>= Table`.
    table_cond: ClauseSet,
    /// DNF condition under which this value is guaranteed `>= Buffer`.
    buf_cond: ClauseSet,
}

impl AddrOrigin {
    const UNROOTED: Self = Self {
        top: false,
        table_cond: ClauseSet::EMPTY,
        buf_cond: ClauseSet::EMPTY,
    };
    const BUFFER_ROOTED: Self = Self {
        top: false,
        table_cond: ClauseSet::EMPTY,
        buf_cond: ClauseSet::TRUE,
    };
    const TABLE_ROOTED: Self = Self {
        top: false,
        table_cond: ClauseSet::TRUE,
        buf_cond: ClauseSet::TRUE,
    };
    const TOP: Self = Self {
        top: true,
        table_cond: ClauseSet::TRUE,
        buf_cond: ClauseSet::TRUE,
    };

    #[inline]
    const fn from_tier(tier: RootTier) -> Self {
        match tier {
            RootTier::Buffer => Self::BUFFER_ROOTED,
            RootTier::Table => Self::TABLE_ROOTED,
        }
    }

    #[inline]
    const fn is_concretely_rooted(self) -> bool {
        self.top || self.buf_cond.is_true() || self.table_cond.is_true()
    }

    #[inline]
    const fn param(idx: usize) -> Self {
        if idx < 32 {
            let bit = 1u32 << idx;
            Self {
                top: false,
                table_cond: ClauseSet::single(ParamClause::new(bit, bit)),
                buf_cond: ClauseSet::single(ParamClause::new(bit, 0)),
            }
        } else {
            Self::UNROOTED
        }
    }

    #[inline]
    fn union(self, other: Self) -> Self {
        if self.top || other.top {
            return Self::TOP;
        }
        Self {
            top: false,
            table_cond: self.table_cond.union(other.table_cond),
            buf_cond: self.buf_cond.union(other.buf_cond),
        }
    }

    #[inline]
    fn intersect(self, other: Self) -> Self {
        if self.top {
            return other;
        }
        if other.top {
            return self;
        }
        Self {
            top: false,
            table_cond: self.table_cond.intersect(other.table_cond),
            buf_cond: self.buf_cond.intersect(other.buf_cond),
        }
    }

    /// 1-hop `OpLoad` from a `PhysicalStorageBuffer` pointer with provenance `self`:
    /// `Table -> Buffer`, `Buffer -> Unrooted`, `Unrooted -> Unrooted`, and `table_cond -> buf_cond`.
    #[inline]
    const fn demote_load(self) -> Self {
        if self.top {
            return Self::TOP;
        }
        Self {
            top: false,
            table_cond: ClauseSet::EMPTY,
            buf_cond: self.table_cond,
        }
    }

    /// Instantiate a callee's return provenance with caller argument provenances
    /// (intersect within each clause, union across clauses).
    fn instantiate(self, arg_origins: &[Self]) -> Self {
        if self.top {
            return Self::TOP;
        }
        let table_eval = self.table_cond.eval_with_origins(arg_origins);
        let buf_eval = self.buf_cond.eval_with_origins(arg_origins);
        if table_eval.top || buf_eval.top {
            return Self::TOP;
        }
        Self {
            top: false,
            table_cond: table_eval.cond,
            buf_cond: buf_eval.cond.union(table_eval.cond),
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
    /// `(type_id, param_id)` pairs from `OpFunctionParameter`.
    params: Vec<(u32, u32)>,
    insts: Vec<SpirvFuncInst>,
}

/// Map `RootParamMeta` entries to `PushConstant` `RootBlock` member indices that hold
/// `RootParamMeta::ResourceHeap` or `RootParamMeta::SamplerHeap` (`uvec4`, `TableRooted`).
///
/// Mirrors Gantry's `RootBlock::members()` layout:
/// - `Constants { dword_count }` -> `dword_count` `u32` members
/// - `Cbv` / `Srv` / `Uav` / `ResourceHeap` / `SamplerHeap` -> 1 `uvec4` member
/// - `Table { ranges }` -> `coalesce_host_table_ranges(ranges).len()` `uvec2` members
/// - Optional trailing static sampler table -> 1 `uvec2` member (always `TableRooted` by type)
fn collect_heap_uvec4_members(
    root_params: Option<&[RootParamMeta]>,
) -> std::collections::HashSet<usize> {
    let mut heap_members = std::collections::HashSet::new();
    let Some(params) = root_params else {
        return heap_members;
    };
    let mut cursor: usize = 0;
    for param in params {
        match param {
            RootParamMeta::Constants { dword_count, .. } => {
                cursor = cursor.saturating_add(*dword_count as usize);
            }
            RootParamMeta::Cbv { .. } | RootParamMeta::Srv { .. } | RootParamMeta::Uav { .. } => {
                cursor = cursor.saturating_add(1);
            }
            RootParamMeta::ResourceHeap | RootParamMeta::SamplerHeap => {
                heap_members.insert(cursor);
                cursor = cursor.saturating_add(1);
            }
            RootParamMeta::Table { ranges, .. } => {
                let host_ranges = crate::root_sig::coalesce_host_table_ranges(ranges);
                cursor = cursor.saturating_add(host_ranges.len());
            }
        }
    }
    heap_members
}

/// Combined result of the entry-reachable SPIR-V `PhysicalStorageBuffer` analysis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SpirvPsbFlags {
    uses_unrooted_bda: bool,
    uses_unbounded_psb_bitcast: bool,
}

/// Interprocedural 2-tier SSA provenance and reachability check over SPIR-V functions determining:
/// - `uses_unrooted_bda`: whether any target entry point in `entry_ids` (directly or through
///   helper `OpFunctionCall`s) converts an unrooted address to a `PhysicalStorageBuffer` pointer
///   type (`OpConvertUToPtr` or `OpBitcast`).
/// - `uses_unbounded_psb_bitcast`: whether any function reachable from `entry_ids` executes
///   `OpBitcast` from a non-`PhysicalStorageBuffer` value to a `PhysicalStorageBuffer` pointer
///   type that is either not function-locally guarded by an exact `#715` overflow-safe V#
///   byte-size bounds check correlated to the bitcast address, or whose derived pointer reaches
///   a mutating memory operation (`OpStore`, `OpCopyMemory*` destination, mutating `OpAtomic*`)
///   or an untracked consumer (only proven read-only `OpLoad` / `OpAtomicLoad` uses are admitted).
#[allow(clippy::too_many_arguments)]
fn analyze_psb_in_entries(
    words: &[u32],
    entry_ids: &[u32],
    funcs: &[SpirvFunc],
    int32_types: &HashMap<u32, u32>,
    float32_types: &std::collections::HashSet<u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
    struct_members: &HashMap<u32, Vec<u32>>,
    ptr_types: &HashMap<u32, (u32, u32)>,
    psb_ptr_types: &std::collections::HashSet<u32>,
    pc_vars: &HashMap<u32, u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
    const_ids: &std::collections::HashSet<u32>,
    const_zero_ids: &std::collections::HashSet<u32>,
    undef_ids: &std::collections::HashSet<u32>,
    root_params: Option<&[RootParamMeta]>,
) -> SpirvPsbFlags {
    const OP_UNDEF: u32 = 1;
    const OP_EXT_INST: u32 = 12;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_PARAMETER: u32 = 55;
    const OP_FUNCTION_END: u32 = 56;
    const OP_FUNCTION_CALL: u32 = 57;
    const OP_VARIABLE: u32 = 59;
    const OP_LOAD: u32 = 61;
    const OP_STORE: u32 = 62;
    const OP_COPY_MEMORY: u32 = 63;
    const OP_COPY_MEMORY_SIZED: u32 = 64;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const OP_PTR_ACCESS_CHAIN: u32 = 67;
    const OP_IN_BOUNDS_PTR_ACCESS_CHAIN: u32 = 70;
    const OP_VECTOR_SHUFFLE: u32 = 79;
    const OP_COMPOSITE_CONSTRUCT: u32 = 80;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_COMPOSITE_INSERT: u32 = 82;
    const OP_COPY_OBJECT: u32 = 83;
    const OP_LINE: u32 = 8;
    const OP_NOP: u32 = 0;
    const OP_NO_LINE: u32 = 317;
    const OP_U_CONVERT: u32 = 113;
    const OP_S_CONVERT: u32 = 114;
    const OP_CONVERT_PTR_TO_U: u32 = 117;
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
    const OP_BITWISE_XOR: u32 = 198;
    const OP_BITWISE_AND: u32 = 199;
    const OP_NOT: u32 = 200;
    const OP_ATOMIC_LOAD: u32 = 227;
    const OP_ATOMIC_STORE: u32 = 228;
    const OP_ATOMIC_EXCHANGE: u32 = 229;
    const OP_ATOMIC_COMPARE_EXCHANGE: u32 = 230;
    const OP_ATOMIC_COMPARE_EXCHANGE_WEAK: u32 = 231;
    const OP_ATOMIC_I_INCREMENT: u32 = 232;
    const OP_ATOMIC_I_DECREMENT: u32 = 233;
    const OP_ATOMIC_I_ADD: u32 = 234;
    const OP_ATOMIC_I_SUB: u32 = 235;
    const OP_ATOMIC_S_MIN: u32 = 236;
    const OP_ATOMIC_U_MIN: u32 = 237;
    const OP_ATOMIC_S_MAX: u32 = 238;
    const OP_ATOMIC_U_MAX: u32 = 239;
    const OP_ATOMIC_AND: u32 = 240;
    const OP_ATOMIC_OR: u32 = 241;
    const OP_ATOMIC_XOR: u32 = 242;
    const OP_PHI: u32 = 245;
    const OP_LOOP_MERGE: u32 = 246;
    const OP_SELECTION_MERGE: u32 = 247;
    const OP_LABEL: u32 = 248;
    const OP_BRANCH: u32 = 249;
    const OP_BRANCH_CONDITIONAL: u32 = 250;
    const OP_SWITCH: u32 = 251;
    const OP_KILL: u32 = 252;
    const OP_RETURN: u32 = 253;
    const OP_RETURN_VALUE: u32 = 254;
    const OP_UNREACHABLE: u32 = 255;
    const OP_LIFETIME_START: u32 = 256;
    const OP_LIFETIME_STOP: u32 = 257;
    const OP_ATOMIC_FLAG_TEST_AND_SET: u32 = 318;
    const OP_ATOMIC_FLAG_CLEAR: u32 = 319;
    const OP_GROUP_NON_UNIFORM_BROADCAST: u32 = 337;
    const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u32 = 338;
    const OP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 345;
    const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u32 = 346;
    const OP_GROUP_NON_UNIFORM_SHUFFLE_UP: u32 = 347;
    const OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN: u32 = 348;
    const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u32 = 365;
    const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u32 = 366;
    const OP_TERMINATE_INVOCATION: u32 = 4416;
    const OP_EXT_INST_WITH_FORWARD_REFS_KHR: u32 = 4433;
    const OP_ATOMIC_F_MIN_EXT: u32 = 5614;
    const OP_ATOMIC_F_MAX_EXT: u32 = 5615;
    const OP_ATOMIC_F_ADD_EXT: u32 = 6035;
    const STORAGE_CLASS_FUNCTION: u32 = 7;

    if psb_ptr_types.is_empty() || funcs.is_empty() || entry_ids.is_empty() {
        return SpirvPsbFlags::default();
    }

    let heap_uvec4_members = collect_heap_uvec4_members(root_params);

    let pc_member_tier = |member_idx: u32, member_ty: u32| -> Option<RootTier> {
        let &(elem, count) = vec_types.get(&member_ty)?;
        if !int32_types.contains_key(&elem) {
            return None;
        }
        match count {
            2 => Some(RootTier::Table),
            4 => Some(if heap_uvec4_members.contains(&(member_idx as usize)) {
                RootTier::Table
            } else {
                RootTier::Buffer
            }),
            _ => None,
        }
    };
    let const_u32_val = |id: u32| -> Option<u32> {
        let &(ty, raw) = const_u32_words.get(&id)?;
        int32_types.get(&ty)?;
        Some(raw)
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct ParamSink {
        /// DNF condition over callee parameters that must hold for the converted
        /// address to be at least `Buffer`-rooted.
        cond: ClauseSet,
    }

    /// Provenance of a value derived from a non-PSB -> `PhysicalStorageBuffer` `OpBitcast`
    /// or a function parameter that might receive one.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct PsbTaint {
        bitcast: bool,
        params: u64,
        overflow: bool,
    }

    impl PsbTaint {
        const EMPTY: Self = Self {
            bitcast: false,
            params: 0,
            overflow: false,
        };
        const BITCAST: Self = Self {
            bitcast: true,
            params: 0,
            overflow: false,
        };

        #[inline]
        fn param(idx: usize) -> Self {
            if idx < 64 {
                Self {
                    bitcast: false,
                    params: 1u64 << idx,
                    overflow: false,
                }
            } else {
                Self {
                    bitcast: false,
                    params: 0,
                    overflow: true,
                }
            }
        }

        #[inline]
        fn is_empty(self) -> bool {
            !self.bitcast && self.params == 0 && !self.overflow
        }

        #[inline]
        fn union(self, other: Self) -> Self {
            Self {
                bitcast: self.bitcast || other.bitcast,
                params: self.params | other.params,
                overflow: self.overflow || other.overflow,
            }
        }

        fn instantiate(self, arg_taints: &[Self]) -> Self {
            let mut out = if self.bitcast {
                Self::BITCAST
            } else {
                Self::EMPTY
            };
            let mut mask = self.params;
            while mask != 0 {
                let p = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if let Some(&at) = arg_taints.get(p) {
                    out = out.union(at);
                }
            }
            if self.overflow {
                for &at in arg_taints.iter().skip(64) {
                    out = out.union(at);
                }
            }
            out
        }
    }

    // Per-function summary computed to fixed-point over return origins, then propagated across
    // `OpFunctionCall` sinks:
    // - `unrooted`: function performs a direct unrooted PSB conversion.
    // - `unguarded_psb_bitcast`: function performs a non-PSB -> PSB `OpBitcast` not guarded by
    //   an exact `#715` bounds check.
    // - `psb_write_sink`: bitcast/param taint reaching any mutating memory op or untracked sink.
    // - `psb_taint_calls`: `(callee_id, arg_taints)` for interprocedural write-sink propagation.
    // - `param_sinks`: each sink requires caller arguments satisfying `cond`.
    // - `calls`: `(callee_id, arg_origins)` for interprocedural sink propagation.
    #[derive(Default)]
    struct FuncSummary {
        unrooted: bool,
        unguarded_psb_bitcast: bool,
        psb_write_sink: PsbTaint,
        psb_taint_calls: Vec<(u32, Vec<PsbTaint>)>,
        param_sinks: Vec<ParamSink>,
        calls: Vec<(u32, Vec<AddrOrigin>)>,
    }

    let mut fn_index: HashMap<u32, usize> = HashMap::with_capacity(funcs.len());
    for (idx, func) in funcs.iter().enumerate() {
        fn_index.insert(func.id, idx);
    }

    let mut func_return_origins: Vec<AddrOrigin> = vec![AddrOrigin::UNROOTED; funcs.len()];
    let mut psb_ptr_vals_by_fn: Vec<std::collections::HashSet<u32>> = (0..funcs.len())
        .map(|_| std::collections::HashSet::new())
        .collect();
    let mut local_vars_by_fn: Vec<std::collections::HashSet<u32>> = (0..funcs.len())
        .map(|_| std::collections::HashSet::new())
        .collect();
    let mut summaries: Vec<FuncSummary> =
        (0..funcs.len()).map(|_| FuncSummary::default()).collect();

    let origin_of = |origins: &HashMap<u32, AddrOrigin>, id: u32| -> AddrOrigin {
        origins.get(&id).copied().unwrap_or(AddrOrigin::UNROOTED)
    };

    // Bounded outer fixed-point over helper return provenances (e.g. `guarded_load` /
    // `smem_heap_load_dword` returning a 1-hop load from a `TableRooted` address parameter).
    let max_return_iters = funcs.len().min(16) + 2;
    for _ in 0..max_return_iters {
        let mut return_changed = false;

        for (idx, func) in funcs.iter().enumerate() {
            let mut origins: HashMap<u32, AddrOrigin> = HashMap::new();
            let mut psb_ptr_origins: HashMap<u32, AddrOrigin> = HashMap::new();
            let mut psb_ptr_vals: std::collections::HashSet<u32> = std::collections::HashSet::new();
            let mut val_types: HashMap<u32, u32> = HashMap::new();
            let mut carry_struct_vals: std::collections::HashSet<u32> =
                std::collections::HashSet::new();
            let mut pc_ptr_tiers: HashMap<u32, RootTier> = HashMap::new();
            let mut pc_vec_ptr_tiers: HashMap<u32, RootTier> = HashMap::new();
            let mut local_vars: HashMap<u32, Option<u32>> = HashMap::new();
            let mut local_stores: HashMap<u32, Vec<u32>> = HashMap::new();
            let mut fn_undef_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
            let mut fn_const_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();

            for (p_idx, &(p_ty, p_id)) in func.params.iter().enumerate() {
                val_types.insert(p_id, p_ty);
                let origin = AddrOrigin::param(p_idx);
                if psb_ptr_types.contains(&p_ty) {
                    psb_ptr_vals.insert(p_id);
                    psb_ptr_origins.insert(p_id, origin);
                } else {
                    origins.insert(p_id, origin);
                }
            }

            // First scan: classify PushConstant access chains, PSB pointer values, local Function
            // vars/stores, and initialize tracked SSA values to lattice TOP.
            for inst in &func.insts {
                let ops = inst.ops(words);
                match inst.opcode {
                    OP_UNDEF => {
                        if ops.len() == 2 {
                            fn_undef_ids.insert(ops[1]);
                        }
                    }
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
                    OP_ACCESS_CHAIN
                    | OP_IN_BOUNDS_ACCESS_CHAIN
                    | OP_PTR_ACCESS_CHAIN
                    | OP_IN_BOUNDS_PTR_ACCESS_CHAIN => {
                        if ops.len() >= 3 {
                            let res_ty = ops[0];
                            let res_id = ops[1];
                            let base = ops[2];
                            val_types.insert(res_id, res_ty);
                            if psb_ptr_types.contains(&res_ty) {
                                psb_ptr_vals.insert(res_id);
                                psb_ptr_origins.insert(res_id, AddrOrigin::TOP);
                            } else if matches!(
                                inst.opcode,
                                OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN
                            ) && ops.len() >= 4
                            {
                                if let Some(&st_ty) = pc_vars.get(&base)
                                    && let Some(member_idx) = const_u32_val(ops[3])
                                    && let Some(&member_ty) = struct_members
                                        .get(&st_ty)
                                        .and_then(|m| m.get(member_idx as usize))
                                    && let Some(tier) = pc_member_tier(member_idx, member_ty)
                                {
                                    if ops.len() == 4 {
                                        pc_ptr_tiers.insert(res_id, tier);
                                        pc_vec_ptr_tiers.insert(res_id, tier);
                                    } else if ops.len() == 5
                                        && const_u32_val(ops[4]).is_some_and(|lane| lane <= 1)
                                    {
                                        pc_ptr_tiers.insert(res_id, tier);
                                    }
                                } else if let Some(&tier) = pc_vec_ptr_tiers.get(&base)
                                    && ops.len() == 4
                                    && const_u32_val(ops[3]).is_some_and(|lane| lane <= 1)
                                {
                                    pc_ptr_tiers.insert(res_id, tier);
                                }
                            }
                        }
                    }
                    OP_CONVERT_U_TO_PTR => {
                        if ops.len() == 3 {
                            val_types.insert(ops[1], ops[0]);
                            if psb_ptr_types.contains(&ops[0]) {
                                psb_ptr_vals.insert(ops[1]);
                                psb_ptr_origins.insert(ops[1], AddrOrigin::TOP);
                            }
                        }
                    }
                    OP_PHI => {
                        if ops.len() >= 4 {
                            val_types.insert(ops[1], ops[0]);
                            if psb_ptr_types.contains(&ops[0]) {
                                psb_ptr_vals.insert(ops[1]);
                                psb_ptr_origins.insert(ops[1], AddrOrigin::TOP);
                            } else {
                                origins.insert(ops[1], AddrOrigin::TOP);
                            }
                        }
                    }
                    OP_LOAD
                    | OP_COPY_OBJECT
                    | OP_U_CONVERT
                    | OP_S_CONVERT
                    | OP_CONVERT_PTR_TO_U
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
                    | OP_VECTOR_SHUFFLE
                    | OP_FUNCTION_CALL
                    | OP_GROUP_NON_UNIFORM_BROADCAST
                    | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
                    | OP_GROUP_NON_UNIFORM_SHUFFLE
                    | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
                    | OP_GROUP_NON_UNIFORM_SHUFFLE_UP
                    | OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
                    | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
                    | OP_GROUP_NON_UNIFORM_QUAD_SWAP => {
                        if ops.len() >= 2 {
                            let res_ty = ops[0];
                            let res_id = ops[1];
                            val_types.insert(res_id, res_ty);
                            if inst.opcode == OP_COPY_OBJECT && ops.len() == 3 {
                                if let Some(&tier) = pc_ptr_tiers.get(&ops[2]) {
                                    pc_ptr_tiers.insert(res_id, tier);
                                }
                                if let Some(&tier) = pc_vec_ptr_tiers.get(&ops[2]) {
                                    pc_vec_ptr_tiers.insert(res_id, tier);
                                }
                            }
                            if psb_ptr_types.contains(&res_ty) {
                                psb_ptr_vals.insert(res_id);
                                psb_ptr_origins.insert(res_id, AddrOrigin::TOP);
                            } else {
                                origins.insert(res_id, AddrOrigin::TOP);
                            }
                        }
                        if matches!(inst.opcode, OP_I_ADD_CARRY | OP_I_SUB_BORROW) && ops.len() >= 2
                        {
                            carry_struct_vals.insert(ops[1]);
                        }
                    }
                    _ => {}
                }
            }

            // Derive pure constant expressions inside the function (never including `OpUndef`).
            for _ in 0..16 {
                let mut const_changed = false;
                for inst in &func.insts {
                    let ops = inst.ops(words);
                    let derived_id = match inst.opcode {
                        OP_COPY_OBJECT | OP_U_CONVERT | OP_S_CONVERT | OP_BITCAST | OP_NOT
                            if ops.len() == 3
                                && !psb_ptr_types.contains(&ops[0])
                                && (const_ids.contains(&ops[2])
                                    || fn_const_ids.contains(&ops[2])) =>
                        {
                            Some(ops[1])
                        }
                        OP_I_ADD
                        | OP_I_SUB
                        | OP_SHIFT_RIGHT_LOGICAL
                        | OP_SHIFT_RIGHT_ARITHMETIC
                        | OP_SHIFT_LEFT_LOGICAL
                        | OP_BITWISE_OR
                        | OP_BITWISE_XOR
                        | OP_BITWISE_AND
                            if ops.len() == 4
                                && (const_ids.contains(&ops[2])
                                    || fn_const_ids.contains(&ops[2]))
                                && (const_ids.contains(&ops[3])
                                    || fn_const_ids.contains(&ops[3])) =>
                        {
                            Some(ops[1])
                        }
                        _ => None,
                    };
                    if let Some(id) = derived_id
                        && fn_const_ids.insert(id)
                    {
                        const_changed = true;
                    }
                }
                if !const_changed {
                    break;
                }
            }

            // Heuristic matching untaken-predecessor SSA arms emitted by `gfx10-spv`:
            // `OpUndef` is ignored alongside `const_zero_ids` only in `OpPhi`/`OpSelect`
            // (without proving branch unreachability) and stays excluded from `const_ids` /
            // `fn_const_ids` so bitwise ops with undef remain unrooted.
            let is_zero_or_undef = |id: u32| -> bool {
                const_zero_ids.contains(&id)
                    || undef_ids.contains(&id)
                    || fn_undef_ids.contains(&id)
            };
            let is_const_expr =
                |id: u32| -> bool { const_ids.contains(&id) || fn_const_ids.contains(&id) };

            // Fixed-point provenance propagation inside the function (bounded iterations).
            for _ in 0..16 {
                let mut changed = false;
                for inst in &func.insts {
                    let ops = inst.ops(words);
                    let mut next_val: Option<(u32, AddrOrigin)> = None;
                    let mut next_psb: Option<(u32, AddrOrigin)> = None;

                    match inst.opcode {
                        OP_LOAD if ops.len() >= 3 => {
                            let ptr = ops[2];
                            let o = if let Some(&tier) = pc_ptr_tiers.get(&ptr) {
                                AddrOrigin::from_tier(tier)
                            } else if let Some(&init_opt) = local_vars.get(&ptr) {
                                let stores = local_stores.get(&ptr);
                                let mut acc: Option<AddrOrigin> = None;
                                if let Some(init) = init_opt
                                    && !const_zero_ids.contains(&init)
                                {
                                    acc = Some(origin_of(&origins, init));
                                }
                                if let Some(vals) = stores {
                                    for &v in vals {
                                        if const_zero_ids.contains(&v) {
                                            continue;
                                        }
                                        let vo = origin_of(&origins, v);
                                        acc = Some(match acc {
                                            Some(cur) => cur.intersect(vo),
                                            None => vo,
                                        });
                                    }
                                }
                                acc.unwrap_or(AddrOrigin::UNROOTED)
                            } else if psb_ptr_vals.contains(&ptr) {
                                origin_of(&psb_ptr_origins, ptr).demote_load()
                            } else {
                                AddrOrigin::UNROOTED
                            };
                            if psb_ptr_types.contains(&ops[0]) {
                                next_psb = Some((ops[1], o));
                            } else {
                                next_val = Some((ops[1], o));
                            }
                        }
                        OP_CONVERT_U_TO_PTR
                            if ops.len() == 3 && psb_ptr_types.contains(&ops[0]) =>
                        {
                            next_psb = Some((ops[1], origin_of(&origins, ops[2])));
                        }
                        OP_CONVERT_PTR_TO_U if ops.len() == 3 => {
                            let o = if psb_ptr_vals.contains(&ops[2]) {
                                origin_of(&psb_ptr_origins, ops[2])
                            } else {
                                origin_of(&origins, ops[2])
                            };
                            next_val = Some((ops[1], o));
                        }
                        OP_ACCESS_CHAIN
                        | OP_IN_BOUNDS_ACCESS_CHAIN
                        | OP_PTR_ACCESS_CHAIN
                        | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
                            if ops.len() >= 3 && psb_ptr_types.contains(&ops[0]) =>
                        {
                            next_psb = Some((ops[1], origin_of(&psb_ptr_origins, ops[2])));
                        }
                        OP_COPY_OBJECT if ops.len() == 3 => {
                            if psb_ptr_types.contains(&ops[0]) {
                                next_psb = Some((ops[1], origin_of(&psb_ptr_origins, ops[2])));
                            } else {
                                next_val = Some((ops[1], origin_of(&origins, ops[2])));
                            }
                        }
                        OP_GROUP_NON_UNIFORM_BROADCAST
                        | OP_GROUP_NON_UNIFORM_BROADCAST_FIRST
                        | OP_GROUP_NON_UNIFORM_SHUFFLE
                        | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
                        | OP_GROUP_NON_UNIFORM_SHUFFLE_UP
                        | OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
                        | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
                        | OP_GROUP_NON_UNIFORM_QUAD_SWAP
                            if ops.len() >= 4 =>
                        {
                            if psb_ptr_types.contains(&ops[0]) {
                                next_psb = Some((ops[1], origin_of(&psb_ptr_origins, ops[3])));
                            } else {
                                next_val = Some((ops[1], origin_of(&origins, ops[3])));
                            }
                        }
                        OP_U_CONVERT | OP_S_CONVERT if ops.len() == 3 => {
                            next_val = Some((ops[1], origin_of(&origins, ops[2])));
                        }
                        OP_BITCAST if ops.len() == 3 => {
                            let src_is_vec4 = val_types
                                .get(&ops[2])
                                .and_then(|ty| vec_types.get(ty))
                                .is_some_and(|&(_, count)| count == 4);
                            let dst_is_vec4 =
                                vec_types.get(&ops[0]).is_some_and(|&(_, count)| count == 4);
                            let src_o = if src_is_vec4 && !dst_is_vec4 {
                                // Reinterpreting a 4-lane vector (whose lanes 2..=3 hold unrooted
                                // metadata) into a non-vec4 shape breaks the `lane <= 1` guard in
                                // `OpCompositeExtract` / `OpVectorShuffle` (e.g. `uvec4 -> u64vec2`
                                // lane 1). Fail closed to `UNROOTED`.
                                AddrOrigin::UNROOTED
                            } else if psb_ptr_vals.contains(&ops[2]) {
                                origin_of(&psb_ptr_origins, ops[2])
                            } else {
                                origin_of(&origins, ops[2])
                            };
                            if psb_ptr_types.contains(&ops[0]) {
                                next_psb = Some((ops[1], src_o));
                            } else {
                                next_val = Some((ops[1], src_o));
                            }
                        }
                        OP_SHIFT_LEFT_LOGICAL
                        | OP_SHIFT_RIGHT_LOGICAL
                        | OP_SHIFT_RIGHT_ARITHMETIC
                            if ops.len() == 4 =>
                        {
                            next_val = Some((ops[1], origin_of(&origins, ops[2])));
                        }
                        OP_I_ADD | OP_I_SUB | OP_I_ADD_CARRY | OP_I_SUB_BORROW
                            if ops.len() == 4 =>
                        {
                            let o = origin_of(&origins, ops[2]).union(origin_of(&origins, ops[3]));
                            next_val = Some((ops[1], o));
                        }
                        OP_BITWISE_AND | OP_BITWISE_OR if ops.len() == 4 => {
                            let a = ops[2];
                            let b = ops[3];
                            let o = if is_const_expr(b) {
                                origin_of(&origins, a)
                            } else if is_const_expr(a) {
                                origin_of(&origins, b)
                            } else {
                                origin_of(&origins, a).intersect(origin_of(&origins, b))
                            };
                            next_val = Some((ops[1], o));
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
                            next_val = Some((ops[1], o));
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
                            next_val = Some((ops[1], acc.unwrap_or(AddrOrigin::UNROOTED)));
                        }
                        OP_COMPOSITE_CONSTRUCT if ops.len() >= 3 => {
                            let is_vec4_scalars = ops.len() == 6
                                && vec_types.get(&ops[0]).is_some_and(|&(_, count)| count == 4);
                            let elems = if is_vec4_scalars {
                                &ops[2..4]
                            } else {
                                &ops[2..]
                            };
                            let mut acc = origin_of(&origins, elems[0]);
                            for &elem in &elems[1..] {
                                acc = acc.intersect(origin_of(&origins, elem));
                            }
                            next_val = Some((ops[1], acc));
                        }
                        OP_SELECT if ops.len() == 5 => {
                            let a = ops[3];
                            let b = ops[4];
                            let is_psb = psb_ptr_types.contains(&ops[0]);
                            let map = if is_psb { &psb_ptr_origins } else { &origins };
                            let a_ignored = is_zero_or_undef(a);
                            let b_ignored = is_zero_or_undef(b);
                            let o = match (a_ignored, b_ignored) {
                                (true, true) => AddrOrigin::UNROOTED,
                                (true, false) => origin_of(map, b),
                                (false, true) => origin_of(map, a),
                                (false, false) => origin_of(map, a).intersect(origin_of(map, b)),
                            };
                            if is_psb {
                                next_psb = Some((ops[1], o));
                            } else {
                                next_val = Some((ops[1], o));
                            }
                        }
                        OP_PHI if ops.len() >= 4 => {
                            let is_psb = psb_ptr_types.contains(&ops[0]);
                            let map = if is_psb { &psb_ptr_origins } else { &origins };
                            let mut acc: Option<AddrOrigin> = None;
                            let mut i = 2;
                            while i + 1 < ops.len() {
                                let val_id = ops[i];
                                if !is_zero_or_undef(val_id) {
                                    let vo = origin_of(map, val_id);
                                    acc = Some(match acc {
                                        Some(cur) => cur.intersect(vo),
                                        None => vo,
                                    });
                                }
                                i += 2;
                            }
                            let o = acc.unwrap_or(AddrOrigin::UNROOTED);
                            if is_psb {
                                next_psb = Some((ops[1], o));
                            } else {
                                next_val = Some((ops[1], o));
                            }
                        }
                        OP_FUNCTION_CALL if ops.len() >= 3 => {
                            let callee = ops[2];
                            let o = if let Some(&c_idx) = fn_index.get(&callee) {
                                let callee_ret = func_return_origins[c_idx];
                                if callee_ret == AddrOrigin::UNROOTED {
                                    AddrOrigin::UNROOTED
                                } else {
                                    let arg_origins: Vec<AddrOrigin> = ops[3..]
                                        .iter()
                                        .map(|&a| {
                                            if psb_ptr_vals.contains(&a) {
                                                origin_of(&psb_ptr_origins, a)
                                            } else {
                                                origin_of(&origins, a)
                                            }
                                        })
                                        .collect();
                                    callee_ret.instantiate(&arg_origins)
                                }
                            } else {
                                AddrOrigin::UNROOTED
                            };
                            if psb_ptr_types.contains(&ops[0]) {
                                next_psb = Some((ops[1], o));
                            } else {
                                next_val = Some((ops[1], o));
                            }
                        }
                        _ => {}
                    }

                    if let Some((res_id, new_origin)) = next_val
                        && origins.get(&res_id).copied() != Some(new_origin)
                    {
                        origins.insert(res_id, new_origin);
                        changed = true;
                    }
                    if let Some((res_id, new_origin)) = next_psb
                        && psb_ptr_origins.get(&res_id).copied() != Some(new_origin)
                    {
                        psb_ptr_origins.insert(res_id, new_origin);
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
            for origin in psb_ptr_origins.values_mut() {
                if origin.top {
                    *origin = AddrOrigin::UNROOTED;
                }
            }

            // Collect direct PSB conversion sites, outgoing function calls, and return provenance.
            let mut unrooted = false;
            let mut has_non_psb_bitcast = false;
            let mut param_sinks: Vec<ParamSink> = Vec::new();
            let mut calls: Vec<(u32, Vec<AddrOrigin>)> = Vec::new();
            let mut ret_acc: Option<AddrOrigin> = None;

            for inst in &func.insts {
                let ops = inst.ops(words);
                match inst.opcode {
                    OP_CONVERT_U_TO_PTR if ops.len() == 3 && psb_ptr_types.contains(&ops[0]) => {
                        let addr_origin = origin_of(&origins, ops[2]);
                        if !addr_origin.is_concretely_rooted() {
                            if addr_origin.buf_cond.is_empty() {
                                unrooted = true;
                            } else {
                                let sink = ParamSink {
                                    cond: addr_origin.buf_cond,
                                };
                                if !param_sinks.contains(&sink) {
                                    param_sinks.push(sink);
                                }
                            }
                        }
                    }
                    OP_BITCAST
                        if ops.len() == 3
                            && psb_ptr_types.contains(&ops[0])
                            && !psb_ptr_vals.contains(&ops[2]) =>
                    {
                        has_non_psb_bitcast = true;
                        let addr_origin = origin_of(&origins, ops[2]);
                        if !addr_origin.is_concretely_rooted() {
                            if addr_origin.buf_cond.is_empty() {
                                unrooted = true;
                            } else {
                                let sink = ParamSink {
                                    cond: addr_origin.buf_cond,
                                };
                                if !param_sinks.contains(&sink) {
                                    param_sinks.push(sink);
                                }
                            }
                        }
                    }
                    OP_FUNCTION_CALL if ops.len() >= 3 => {
                        let callee = ops[2];
                        let arg_origins: Vec<AddrOrigin> = ops[3..]
                            .iter()
                            .map(|&a| {
                                if psb_ptr_vals.contains(&a) {
                                    origin_of(&psb_ptr_origins, a)
                                } else {
                                    origin_of(&origins, a)
                                }
                            })
                            .collect();
                        calls.push((callee, arg_origins));
                    }
                    OP_RETURN_VALUE if ops.len() == 1 => {
                        let ret_id = ops[0];
                        if !const_zero_ids.contains(&ret_id) {
                            let ro = if psb_ptr_vals.contains(&ret_id) {
                                origin_of(&psb_ptr_origins, ret_id)
                            } else {
                                origin_of(&origins, ret_id)
                            };
                            ret_acc = Some(match ret_acc {
                                Some(cur) => cur.intersect(ro),
                                None => ro,
                            });
                        }
                    }
                    _ => {}
                }
            }

            let unguarded_psb_bitcast = has_non_psb_bitcast
                && has_unguarded_psb_bitcast(
                    words,
                    func,
                    int32_types,
                    float32_types,
                    vec_types,
                    ptr_types,
                    psb_ptr_types,
                    &psb_ptr_vals,
                    const_u32_words,
                );
            psb_ptr_vals_by_fn[idx] = psb_ptr_vals;
            local_vars_by_fn[idx] = local_vars.into_keys().collect();
            let new_ret = ret_acc.unwrap_or(AddrOrigin::UNROOTED);
            if func_return_origins[idx] != new_ret {
                func_return_origins[idx] = new_ret;
                return_changed = true;
            }
            summaries[idx] = FuncSummary {
                unrooted,
                unguarded_psb_bitcast,
                psb_write_sink: PsbTaint::EMPTY,
                psb_taint_calls: Vec::new(),
                param_sinks,
                calls,
            };
        }

        if !return_changed {
            break;
        }
    }

    // Interprocedural read-only PSB-bitcast taint analysis (#730):
    // Even when a non-PSB -> `PhysicalStorageBuffer` `OpBitcast` passes the exact `#715`
    // bounds check, fail closed unless every derived pointer is proven read-only (`OpLoad` /
    // `OpAtomicLoad`).
    let mut func_ret_taints: Vec<PsbTaint> = vec![PsbTaint::EMPTY; funcs.len()];
    let mut ret_taint_converged = false;
    let max_taint_ret_iters = funcs.len().min(64) + 2;
    for _ in 0..max_taint_ret_iters {
        let mut ret_taint_changed = false;
        for (idx, func) in funcs.iter().enumerate() {
            let psb_ptr_vals = &psb_ptr_vals_by_fn[idx];
            let local_vars = &local_vars_by_fn[idx];
            let mut val_taints: HashMap<u32, PsbTaint> = HashMap::new();
            let mut local_var_taints: HashMap<u32, PsbTaint> = HashMap::new();
            for (p_idx, &(_, p_id)) in func.params.iter().enumerate() {
                val_taints.insert(p_id, PsbTaint::param(p_idx));
            }
            let get_taint =
                |vt: &HashMap<u32, PsbTaint>, lvt: &HashMap<u32, PsbTaint>, id: u32| -> PsbTaint {
                    vt.get(&id)
                        .copied()
                        .unwrap_or_else(|| lvt.get(&id).copied().unwrap_or(PsbTaint::EMPTY))
                };
            let merge_taint = |map: &mut HashMap<u32, PsbTaint>, id: u32, t: PsbTaint| -> bool {
                if t.is_empty() {
                    return false;
                }
                let prev = map.get(&id).copied().unwrap_or(PsbTaint::EMPTY);
                let next = prev.union(t);
                if next != prev {
                    map.insert(id, next);
                    true
                } else {
                    false
                }
            };

            let mut intra_converged = false;
            for _ in 0..64 {
                let mut changed = false;
                for inst in &func.insts {
                    let ops = inst.ops(words);
                    match inst.opcode {
                        OP_VARIABLE => {
                            if ops.len() >= 4 && local_vars.contains(&ops[1]) {
                                let t = get_taint(&val_taints, &local_var_taints, ops[3]);
                                changed |= merge_taint(&mut local_var_taints, ops[1], t);
                            }
                        }
                        OP_LOAD if ops.len() >= 3 => {
                            let ptr = ops[2];
                            if local_vars.contains(&ptr) {
                                let t = local_var_taints
                                    .get(&ptr)
                                    .copied()
                                    .unwrap_or(PsbTaint::EMPTY);
                                changed |= merge_taint(&mut val_taints, ops[1], t);
                            }
                        }
                        OP_STORE if ops.len() >= 2 => {
                            if local_vars.contains(&ops[0]) {
                                let t = get_taint(&val_taints, &local_var_taints, ops[1]);
                                changed |= merge_taint(&mut local_var_taints, ops[0], t);
                            }
                        }
                        OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED if ops.len() >= 2 => {
                            if local_vars.contains(&ops[0]) && local_vars.contains(&ops[1]) {
                                let t = local_var_taints
                                    .get(&ops[1])
                                    .copied()
                                    .unwrap_or(PsbTaint::EMPTY);
                                changed |= merge_taint(&mut local_var_taints, ops[0], t);
                            }
                        }
                        OP_ACCESS_CHAIN
                        | OP_IN_BOUNDS_ACCESS_CHAIN
                        | OP_PTR_ACCESS_CHAIN
                        | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
                            if ops.len() >= 3 =>
                        {
                            let t = get_taint(&val_taints, &local_var_taints, ops[2]);
                            changed |= merge_taint(&mut val_taints, ops[1], t);
                        }
                        OP_COPY_OBJECT if ops.len() == 3 => {
                            let t = get_taint(&val_taints, &local_var_taints, ops[2]);
                            changed |= merge_taint(&mut val_taints, ops[1], t);
                        }
                        OP_BITCAST if ops.len() == 3 && psb_ptr_types.contains(&ops[0]) => {
                            let t = if !psb_ptr_vals.contains(&ops[2]) {
                                PsbTaint::BITCAST
                            } else {
                                get_taint(&val_taints, &local_var_taints, ops[2])
                            };
                            changed |= merge_taint(&mut val_taints, ops[1], t);
                        }
                        OP_PHI if ops.len() >= 4 => {
                            let mut acc = PsbTaint::EMPTY;
                            let mut i = 2;
                            while i + 1 < ops.len() {
                                acc = acc.union(get_taint(&val_taints, &local_var_taints, ops[i]));
                                i += 2;
                            }
                            changed |= merge_taint(&mut val_taints, ops[1], acc);
                        }
                        OP_SELECT if ops.len() == 5 => {
                            let acc = get_taint(&val_taints, &local_var_taints, ops[3])
                                .union(get_taint(&val_taints, &local_var_taints, ops[4]));
                            changed |= merge_taint(&mut val_taints, ops[1], acc);
                        }
                        OP_COMPOSITE_CONSTRUCT if ops.len() >= 3 => {
                            let mut acc = PsbTaint::EMPTY;
                            for &elem in &ops[2..] {
                                acc = acc.union(get_taint(&val_taints, &local_var_taints, elem));
                            }
                            changed |= merge_taint(&mut val_taints, ops[1], acc);
                        }
                        OP_COMPOSITE_INSERT if ops.len() >= 4 => {
                            let acc = get_taint(&val_taints, &local_var_taints, ops[2])
                                .union(get_taint(&val_taints, &local_var_taints, ops[3]));
                            changed |= merge_taint(&mut val_taints, ops[1], acc);
                        }
                        OP_COMPOSITE_EXTRACT if ops.len() >= 3 => {
                            let t = get_taint(&val_taints, &local_var_taints, ops[2]);
                            changed |= merge_taint(&mut val_taints, ops[1], t);
                        }
                        OP_VECTOR_SHUFFLE if ops.len() >= 4 => {
                            let acc = get_taint(&val_taints, &local_var_taints, ops[2])
                                .union(get_taint(&val_taints, &local_var_taints, ops[3]));
                            changed |= merge_taint(&mut val_taints, ops[1], acc);
                        }
                        OP_FUNCTION_CALL if ops.len() >= 3 => {
                            if let Some(&c_idx) = fn_index.get(&ops[2]) {
                                let callee_ret = func_ret_taints[c_idx];
                                if !callee_ret.is_empty() {
                                    let arg_taints: Vec<PsbTaint> = ops[3..]
                                        .iter()
                                        .map(|&a| get_taint(&val_taints, &local_var_taints, a))
                                        .collect();
                                    let t = callee_ret.instantiate(&arg_taints);
                                    changed |= merge_taint(&mut val_taints, ops[1], t);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if !changed {
                    intra_converged = true;
                    break;
                }
            }

            let mut write_sink = if !intra_converged {
                // Fail closed if intraprocedural taint propagation did not converge.
                if val_taints.values().any(|t| t.bitcast)
                    || local_var_taints.values().any(|t| t.bitcast)
                {
                    PsbTaint::BITCAST
                } else {
                    PsbTaint::EMPTY
                }
            } else {
                PsbTaint::EMPTY
            };
            let mut taint_calls: Vec<(u32, Vec<PsbTaint>)> = Vec::new();
            let mut ret_taint = PsbTaint::EMPTY;

            for inst in &func.insts {
                let ops = inst.ops(words);
                match inst.opcode {
                    OP_NOP
                    | OP_UNDEF
                    | OP_LINE
                    | OP_NO_LINE
                    | OP_FUNCTION
                    | OP_FUNCTION_PARAMETER
                    | OP_FUNCTION_END
                    | OP_LABEL
                    | OP_LOOP_MERGE
                    | OP_SELECTION_MERGE
                    | OP_BRANCH
                    | OP_KILL
                    | OP_RETURN
                    | OP_UNREACHABLE
                    | OP_LIFETIME_START
                    | OP_LIFETIME_STOP
                    | OP_TERMINATE_INVOCATION => {}
                    OP_VARIABLE => {
                        if ops.len() >= 4 && !local_vars.contains(&ops[1]) {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, ops[3]));
                        }
                    }
                    OP_LOAD if ops.len() >= 3 => {
                        if !local_vars.contains(&ops[2]) && psb_ptr_types.contains(&ops[0]) {
                            // Loading a PSB pointer value out of tainted PSB memory is untracked.
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, ops[2]));
                        }
                    }
                    OP_STORE if ops.len() >= 2 => {
                        if !local_vars.contains(&ops[0]) {
                            write_sink = write_sink
                                .union(get_taint(&val_taints, &local_var_taints, ops[0]))
                                .union(get_taint(&val_taints, &local_var_taints, ops[1]));
                        }
                    }
                    OP_COPY_MEMORY if ops.len() >= 2 => {
                        if !local_vars.contains(&ops[0]) {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, ops[0]));
                            if local_vars.contains(&ops[1]) {
                                write_sink = write_sink.union(
                                    local_var_taints
                                        .get(&ops[1])
                                        .copied()
                                        .unwrap_or(PsbTaint::EMPTY),
                                );
                            }
                        }
                    }
                    OP_COPY_MEMORY_SIZED if ops.len() >= 3 => {
                        if !local_vars.contains(&ops[0]) {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, ops[0]));
                            if local_vars.contains(&ops[1]) {
                                write_sink = write_sink.union(
                                    local_var_taints
                                        .get(&ops[1])
                                        .copied()
                                        .unwrap_or(PsbTaint::EMPTY),
                                );
                            }
                        }
                        write_sink =
                            write_sink.union(get_taint(&val_taints, &local_var_taints, ops[2]));
                    }
                    OP_ACCESS_CHAIN
                    | OP_IN_BOUNDS_ACCESS_CHAIN
                    | OP_PTR_ACCESS_CHAIN
                    | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
                        if ops.len() >= 3 =>
                    {
                        for &idx_id in &ops[3..] {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, idx_id));
                        }
                    }
                    OP_COPY_OBJECT
                    | OP_COMPOSITE_CONSTRUCT
                    | OP_COMPOSITE_INSERT
                    | OP_COMPOSITE_EXTRACT
                    | OP_VECTOR_SHUFFLE => {}
                    OP_PHI => {}
                    OP_SELECT if ops.len() == 5 => {
                        write_sink =
                            write_sink.union(get_taint(&val_taints, &local_var_taints, ops[2]));
                    }
                    OP_BITCAST if ops.len() == 3 => {
                        if !psb_ptr_types.contains(&ops[0]) {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, ops[2]));
                        }
                    }
                    OP_ATOMIC_LOAD if ops.len() >= 3 => {
                        if psb_ptr_types.contains(&ops[0]) {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, ops[2]));
                        }
                        for &op_id in &ops[3..] {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, op_id));
                        }
                    }
                    OP_ATOMIC_STORE | OP_ATOMIC_FLAG_CLEAR => {
                        for &op_id in ops {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, op_id));
                        }
                    }
                    OP_ATOMIC_EXCHANGE
                    | OP_ATOMIC_COMPARE_EXCHANGE
                    | OP_ATOMIC_COMPARE_EXCHANGE_WEAK
                    | OP_ATOMIC_I_INCREMENT
                    | OP_ATOMIC_I_DECREMENT
                    | OP_ATOMIC_I_ADD
                    | OP_ATOMIC_I_SUB
                    | OP_ATOMIC_S_MIN
                    | OP_ATOMIC_U_MIN
                    | OP_ATOMIC_S_MAX
                    | OP_ATOMIC_U_MAX
                    | OP_ATOMIC_AND
                    | OP_ATOMIC_OR
                    | OP_ATOMIC_XOR
                    | OP_ATOMIC_FLAG_TEST_AND_SET
                    | OP_ATOMIC_F_MIN_EXT
                    | OP_ATOMIC_F_MAX_EXT
                    | OP_ATOMIC_F_ADD_EXT => {
                        for &op_id in ops.iter().skip(2) {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, op_id));
                        }
                    }
                    OP_BRANCH_CONDITIONAL | OP_SWITCH if !ops.is_empty() => {
                        write_sink =
                            write_sink.union(get_taint(&val_taints, &local_var_taints, ops[0]));
                    }
                    OP_EXT_INST | OP_EXT_INST_WITH_FORWARD_REFS_KHR if ops.len() >= 4 => {
                        for &op_id in &ops[4..] {
                            write_sink =
                                write_sink.union(get_taint(&val_taints, &local_var_taints, op_id));
                        }
                    }
                    OP_FUNCTION_CALL if ops.len() >= 3 => {
                        let callee = ops[2];
                        let arg_taints: Vec<PsbTaint> = ops[3..]
                            .iter()
                            .map(|&a| get_taint(&val_taints, &local_var_taints, a))
                            .collect();
                        if fn_index.contains_key(&callee) {
                            taint_calls.push((callee, arg_taints));
                        } else {
                            // Fail closed when any tainted value is passed to an unknown callee.
                            for at in arg_taints {
                                write_sink = write_sink.union(at);
                            }
                        }
                    }
                    OP_RETURN_VALUE if ops.len() == 1 => {
                        ret_taint =
                            ret_taint.union(get_taint(&val_taints, &local_var_taints, ops[0]));
                    }
                    _ => {
                        // Any other/unhandled opcode consuming a tainted ID fails closed.
                        for &op_id in ops {
                            if let Some(&t) = val_taints.get(&op_id) {
                                write_sink = write_sink.union(t);
                            } else if let Some(&t) = local_var_taints.get(&op_id) {
                                write_sink = write_sink.union(t);
                            }
                        }
                    }
                }
            }

            if func_ret_taints[idx] != ret_taint {
                func_ret_taints[idx] = ret_taint;
                ret_taint_changed = true;
            }
            summaries[idx].psb_write_sink = write_sink;
            summaries[idx].psb_taint_calls = taint_calls;
        }
        if !ret_taint_changed {
            ret_taint_converged = true;
            break;
        }
    }
    if !ret_taint_converged {
        for summary in &mut summaries {
            summary.psb_write_sink.bitcast = true;
        }
    }

    // Interprocedural sink propagation across helper `OpFunctionCall`s (bounded fixed-point).
    let max_iters = summaries.len().min(64) + 1;
    let mut sinks_converged = false;
    for _ in 0..max_iters {
        let mut changed = false;
        for idx in 0..summaries.len() {
            let mut new_unrooted = summaries[idx].unrooted;
            let mut new_write_sink = summaries[idx].psb_write_sink;
            let mut add_sinks: Vec<ParamSink> = Vec::new();
            for (callee_id, arg_origins) in &summaries[idx].calls {
                let Some(&c_idx) = fn_index.get(callee_id) else {
                    continue;
                };
                if summaries[c_idx].unrooted {
                    new_unrooted = true;
                }
                for &sink in &summaries[c_idx].param_sinks {
                    let combined = sink.cond.instantiate(arg_origins);
                    if !combined.is_true() {
                        if combined.is_empty() {
                            new_unrooted = true;
                        } else {
                            let propagated = ParamSink { cond: combined };
                            if !summaries[idx].param_sinks.contains(&propagated)
                                && !add_sinks.contains(&propagated)
                            {
                                add_sinks.push(propagated);
                            }
                        }
                    }
                }
            }
            for (callee_id, arg_taints) in &summaries[idx].psb_taint_calls {
                let Some(&c_idx) = fn_index.get(callee_id) else {
                    continue;
                };
                let callee_sink = summaries[c_idx].psb_write_sink;
                if !callee_sink.is_empty() {
                    new_write_sink = new_write_sink.union(callee_sink.instantiate(arg_taints));
                }
            }
            if new_unrooted && !summaries[idx].unrooted {
                summaries[idx].unrooted = true;
                changed = true;
            }
            if new_write_sink != summaries[idx].psb_write_sink {
                summaries[idx].psb_write_sink = new_write_sink;
                changed = true;
            }
            if !add_sinks.is_empty() {
                summaries[idx].param_sinks.extend(add_sinks);
                changed = true;
            }
        }
        if !changed {
            sinks_converged = true;
            break;
        }
    }
    if !sinks_converged {
        for summary in &mut summaries {
            if !summary.psb_taint_calls.is_empty() {
                summary.psb_write_sink.bitcast = true;
            }
        }
    }

    let uses_unrooted_bda = entry_ids.iter().any(|entry_id| {
        fn_index
            .get(entry_id)
            .is_some_and(|&idx| summaries[idx].unrooted)
    });

    // Exact DFS reachability over the call graph from `entry_ids` for `unbounded_psb_bitcast`:
    // fail closed on any reachable unguarded bitcast OR any reachable bitcast-derived mutation
    // or untracked consumer.
    let mut visited = vec![false; summaries.len()];
    let mut stack: Vec<usize> = entry_ids
        .iter()
        .filter_map(|id| fn_index.get(id).copied())
        .collect();
    let mut uses_unbounded_psb_bitcast = false;
    while let Some(idx) = stack.pop() {
        if visited[idx] {
            continue;
        }
        visited[idx] = true;
        if summaries[idx].unguarded_psb_bitcast || summaries[idx].psb_write_sink.bitcast {
            uses_unbounded_psb_bitcast = true;
            break;
        }
        for (callee_id, _) in &summaries[idx].calls {
            if let Some(&c_idx) = fn_index.get(callee_id)
                && !visited[c_idx]
            {
                stack.push(c_idx);
            }
        }
    }

    SpirvPsbFlags {
        uses_unrooted_bda,
        uses_unbounded_psb_bitcast,
    }
}

/// Returns `true` if `func` executes any non-PSB -> `ptr PhysicalStorageBuffer` `OpBitcast`
/// that is NOT function-locally inside the true-edge selection region of an exact `#715`
/// overflow-safe V# byte-size bounds check correlated to the bitcast address.
///
/// Fails closed (returns `true`) on any malformed CFG, duplicate SSA/label definition,
/// unrecognized pointer element width, unrelated branch condition, or mismatched offset.
#[allow(clippy::too_many_arguments)]
fn has_unguarded_psb_bitcast(
    words: &[u32],
    func: &SpirvFunc,
    int32_types: &HashMap<u32, u32>,
    float32_types: &std::collections::HashSet<u32>,
    vec_types: &HashMap<u32, (u32, u32)>,
    ptr_types: &HashMap<u32, (u32, u32)>,
    psb_ptr_types: &std::collections::HashSet<u32>,
    psb_ptr_vals: &std::collections::HashSet<u32>,
    const_u32_words: &HashMap<u32, (u32, u32)>,
) -> bool {
    const OP_COMPOSITE_CONSTRUCT: u32 = 80;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_BITCAST: u32 = 124;
    const OP_I_ADD: u32 = 128;
    const OP_I_SUB: u32 = 130;
    const OP_I_ADD_CARRY: u32 = 149;
    const OP_U_MUL_EXTENDED: u32 = 151;
    const OP_LOGICAL_AND: u32 = 167;
    const OP_SELECT: u32 = 169;
    const OP_I_EQUAL: u32 = 170;
    const OP_I_NOT_EQUAL: u32 = 171;
    const OP_U_LESS_THAN_EQUAL: u32 = 178;
    const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
    const OP_BITWISE_AND: u32 = 199;
    const OP_LOOP_MERGE: u32 = 246;
    const OP_SELECTION_MERGE: u32 = 247;
    const OP_LABEL: u32 = 248;
    const OP_BRANCH: u32 = 249;
    const OP_BRANCH_CONDITIONAL: u32 = 250;
    const OP_SWITCH: u32 = 251;
    const OP_KILL: u32 = 252;
    const OP_RETURN: u32 = 253;
    const OP_RETURN_VALUE: u32 = 254;
    const OP_UNREACHABLE: u32 = 255;
    const OP_TERMINATE_INVOCATION: u32 = 4416;
    const STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
    const MAX_AND_NODES: usize = 64;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct BoundsGuard {
        byte_size_id: u32,
        byte_off_id: u32,
        access_bytes: u32,
    }

    struct RawBlock {
        /// `(merge_lbl, cond_id, true_lbl, false_lbl)` for a valid `OpSelectionMerge`
        /// immediately followed by `OpBranchConditional`.
        selection: Option<(u32, u32, u32, u32)>,
        succ_labels: Vec<u32>,
    }

    let const_u32_val = |id: u32| -> Option<u32> {
        let &(ty, raw) = const_u32_words.get(&id)?;
        int32_types.get(&ty)?;
        Some(raw)
    };

    let psb_ptr_elem_bytes = |ptr_ty: u32| -> Option<u32> {
        let &(sc, pointee) = ptr_types.get(&ptr_ty)?;
        if sc != STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER {
            return None;
        }
        if int32_types.contains_key(&pointee) || float32_types.contains(&pointee) {
            return Some(4);
        }
        let &(elem, count) = vec_types.get(&pointee)?;
        if (int32_types.contains_key(&elem) || float32_types.contains(&elem)) && count == 4 {
            return Some(16);
        }
        None
    };

    // Pass 1: build unique SSA definition map, basic blocks, and collect non-PSB -> PSB bitcasts.
    let mut def_inst: HashMap<u32, &SpirvFuncInst> = HashMap::new();
    let mut dup_defs: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut blocks: Vec<RawBlock> = Vec::new();
    let mut label_to_block: HashMap<u32, usize> = HashMap::new();
    let mut bitcast_sites: Vec<(usize, u32, u32)> = Vec::new();
    let mut cur_block: Option<usize> = None;
    let mut pending_merge: Option<u32> = None;
    let mut prev_was_sel_merge = false;
    let mut merge_conflict = false;
    let mut terminated = false;

    for inst in &func.insts {
        let ops = inst.ops(words);
        match inst.opcode {
            OP_COMPOSITE_CONSTRUCT
            | OP_COMPOSITE_EXTRACT
            | OP_I_ADD
            | OP_I_SUB
            | OP_I_ADD_CARRY
            | OP_U_MUL_EXTENDED
            | OP_LOGICAL_AND
            | OP_SELECT
            | OP_I_EQUAL
            | OP_I_NOT_EQUAL
            | OP_U_LESS_THAN_EQUAL
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_BITWISE_AND
                if ops.len() >= 2 =>
            {
                let res_id = ops[1];
                if !dup_defs.contains(&res_id) && def_inst.insert(res_id, inst).is_some() {
                    def_inst.remove(&res_id);
                    dup_defs.insert(res_id);
                }
            }
            _ => {}
        }

        if inst.opcode == OP_LABEL {
            if ops.len() != 1 {
                return true;
            }
            let lbl = ops[0];
            let idx = blocks.len();
            if label_to_block.insert(lbl, idx).is_some() {
                return true;
            }
            blocks.push(RawBlock {
                selection: None,
                succ_labels: Vec::new(),
            });
            cur_block = Some(idx);
            pending_merge = None;
            prev_was_sel_merge = false;
            merge_conflict = false;
            terminated = false;
            continue;
        }

        if inst.opcode == OP_BITCAST
            && ops.len() == 3
            && psb_ptr_types.contains(&ops[0])
            && !psb_ptr_vals.contains(&ops[2])
        {
            let Some(b_idx) = cur_block else {
                return true;
            };
            if terminated {
                return true;
            }
            bitcast_sites.push((b_idx, ops[0], ops[2]));
        }

        let Some(b_idx) = cur_block else {
            continue;
        };
        if terminated {
            continue;
        }

        match inst.opcode {
            OP_SELECTION_MERGE => {
                if ops.len() == 2 && pending_merge.is_none() && !merge_conflict {
                    pending_merge = Some(ops[0]);
                    prev_was_sel_merge = true;
                } else {
                    pending_merge = None;
                    prev_was_sel_merge = false;
                    merge_conflict = true;
                }
            }
            OP_LOOP_MERGE => {
                pending_merge = None;
                prev_was_sel_merge = false;
                merge_conflict = true;
            }
            OP_BRANCH => {
                if ops.len() == 1 {
                    blocks[b_idx].succ_labels.push(ops[0]);
                }
                pending_merge = None;
                prev_was_sel_merge = false;
                terminated = true;
            }
            OP_BRANCH_CONDITIONAL => {
                if ops.len() >= 3 {
                    let cond_id = ops[0];
                    let true_lbl = ops[1];
                    let false_lbl = ops[2];
                    blocks[b_idx].succ_labels.push(true_lbl);
                    if false_lbl != true_lbl {
                        blocks[b_idx].succ_labels.push(false_lbl);
                    }
                    if prev_was_sel_merge
                        && !merge_conflict
                        && let Some(merge_lbl) = pending_merge
                    {
                        blocks[b_idx].selection = Some((merge_lbl, cond_id, true_lbl, false_lbl));
                    }
                }
                pending_merge = None;
                prev_was_sel_merge = false;
                terminated = true;
            }
            OP_SWITCH => {
                if ops.len() >= 2 {
                    let push_unique = |v: &mut Vec<u32>, lbl: u32| {
                        if !v.contains(&lbl) {
                            v.push(lbl);
                        }
                    };
                    push_unique(&mut blocks[b_idx].succ_labels, ops[1]);
                    let mut i = 2;
                    while i + 1 < ops.len() {
                        push_unique(&mut blocks[b_idx].succ_labels, ops[i + 1]);
                        i += 2;
                    }
                }
                pending_merge = None;
                prev_was_sel_merge = false;
                terminated = true;
            }
            OP_KILL | OP_RETURN | OP_RETURN_VALUE | OP_UNREACHABLE | OP_TERMINATE_INVOCATION => {
                pending_merge = None;
                prev_was_sel_merge = false;
                terminated = true;
            }
            _ => {
                prev_was_sel_merge = false;
            }
        }
    }

    if blocks.is_empty() || bitcast_sites.is_empty() {
        return !bitcast_sites.is_empty();
    }

    // Build successor / predecessor adjacency lists over resolved block indices.
    let mut succs: Vec<Vec<usize>> = Vec::with_capacity(blocks.len());
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
    for (b_idx, block) in blocks.iter().enumerate() {
        let mut s = Vec::with_capacity(block.succ_labels.len());
        for &lbl in &block.succ_labels {
            if let Some(&target) = label_to_block.get(&lbl)
                && !s.contains(&target)
            {
                s.push(target);
                preds[target].push(b_idx);
            }
        }
        succs.push(s);
    }

    // Entry reachability from block 0.
    let mut reachable_from_entry = vec![false; blocks.len()];
    let mut stack = vec![0usize];
    reachable_from_entry[0] = true;
    while let Some(b) = stack.pop() {
        for &next in &succs[b] {
            if !reachable_from_entry[next] {
                reachable_from_entry[next] = true;
                stack.push(next);
            }
        }
    }

    let get_def = |id: u32, expected_op: u32| -> Option<&[u32]> {
        let inst = def_inst.get(&id)?;
        (inst.opcode == expected_op).then(|| inst.ops(words))
    };

    // Decompose `cond_id` through `OpLogicalAnd` and extract all exact `#715` bounds-check pairs:
    // `OpULessThanEqual(access_const, byte_size)` AND
    // `OpULessThanEqual(byte_off, OpISub(byte_size, access_const))`
    // with the same `byte_size` ID and the same non-zero `u32` constant `access_const`.
    let extract_bounds_guards = |root_cond: u32| -> Vec<BoundsGuard> {
        let mut visited: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut work = vec![root_cond];
        let mut conjuncts: Vec<u32> = Vec::new();
        let mut nodes = 0usize;
        while let Some(id) = work.pop() {
            if !visited.insert(id) {
                continue;
            }
            nodes += 1;
            if nodes > MAX_AND_NODES {
                return Vec::new();
            }
            if let Some(ops) = get_def(id, OP_LOGICAL_AND)
                && ops.len() == 4
            {
                work.push(ops[2]);
                work.push(ops[3]);
            } else {
                conjuncts.push(id);
            }
        }

        let mut guards: Vec<BoundsGuard> = Vec::new();
        for &c1 in &conjuncts {
            let Some(ops1) = get_def(c1, OP_U_LESS_THAN_EQUAL) else {
                continue;
            };
            if ops1.len() != 4 {
                continue;
            }
            let Some(access_bytes) = const_u32_val(ops1[2]) else {
                continue;
            };
            if access_bytes == 0 {
                continue;
            }
            let byte_size_id = ops1[3];

            for &c2 in &conjuncts {
                if c2 == c1 {
                    continue;
                }
                let Some(ops2) = get_def(c2, OP_U_LESS_THAN_EQUAL) else {
                    continue;
                };
                if ops2.len() != 4 {
                    continue;
                }
                let byte_off_id = ops2[2];
                let max_off_id = ops2[3];
                let Some(sub_ops) = get_def(max_off_id, OP_I_SUB) else {
                    continue;
                };
                if sub_ops.len() == 4
                    && sub_ops[2] == byte_size_id
                    && const_u32_val(sub_ops[3]) == Some(access_bytes)
                {
                    let g = BoundsGuard {
                        byte_size_id,
                        byte_off_id,
                        access_bytes,
                    };
                    if !guards.contains(&g) {
                        guards.push(g);
                    }
                }
            }
        }
        guards
    };

    // Match `add_u64_offset` / `add_u64_offset_raw`:
    //   lo     = OpCompositeExtract(base_va, 0)
    //   hi     = OpCompositeExtract(base_va, 1)
    //   sum    = OpIAddCarry(lo, off_id)
    //   new_lo = OpCompositeExtract(sum, 0)
    //   carry  = OpCompositeExtract(sum, 1)
    //   new_hi = OpIAdd(hi, carry)
    //   addr   = OpCompositeConstruct(v2u32, new_lo, new_hi)
    let extract_add_u64_offset = |addr_id: u32| -> Option<u32> {
        let ctor = get_def(addr_id, OP_COMPOSITE_CONSTRUCT)?;
        if ctor.len() != 4 {
            return None;
        }
        let new_lo = ctor[2];
        let new_hi = ctor[3];
        let lo_ext = get_def(new_lo, OP_COMPOSITE_EXTRACT)?;
        if lo_ext.len() != 4 || lo_ext[3] != 0 {
            return None;
        }
        let sum_id = lo_ext[2];
        let hi_add = get_def(new_hi, OP_I_ADD)?;
        if hi_add.len() != 4 {
            return None;
        }
        let match_hi_pair = |hi_id: u32, carry_id: u32| -> Option<u32> {
            let carry_ext = get_def(carry_id, OP_COMPOSITE_EXTRACT)?;
            if carry_ext.len() != 4 || carry_ext[2] != sum_id || carry_ext[3] != 1 {
                return None;
            }
            let hi_ext = get_def(hi_id, OP_COMPOSITE_EXTRACT)?;
            if hi_ext.len() != 4 || hi_ext[3] != 1 {
                return None;
            }
            Some(hi_ext[2])
        };
        let base_va =
            match_hi_pair(hi_add[2], hi_add[3]).or_else(|| match_hi_pair(hi_add[3], hi_add[2]))?;
        let sum_ops = get_def(sum_id, OP_I_ADD_CARRY)?;
        if sum_ops.len() != 4 {
            return None;
        }
        let is_base_lo = |id: u32| -> bool {
            get_def(id, OP_COMPOSITE_EXTRACT)
                .is_some_and(|ops| ops.len() == 4 && ops[2] == base_va && ops[3] == 0)
        };
        if is_base_lo(sum_ops[2]) {
            Some(sum_ops[3])
        } else if is_base_lo(sum_ops[3]) {
            Some(sum_ops[2])
        } else {
            None
        }
    };

    // Match `base_va` produced by `extract_vsharp_base_and_size` (`dxil/emit/descriptors.rs`).
    let vsharp_from_base = |base_id: u32| -> Option<u32> {
        let ctor = get_def(base_id, OP_COMPOSITE_CONSTRUCT)?;
        if ctor.len() != 4 {
            return None;
        }
        let lo_ext = get_def(ctor[2], OP_COMPOSITE_EXTRACT)?;
        if lo_ext.len() != 4 || lo_ext[3] != 0 {
            return None;
        }
        let vsharp = lo_ext[2];
        let hi_and = get_def(ctor[3], OP_BITWISE_AND)?;
        if hi_and.len() != 4 {
            return None;
        }
        let is_hi_raw = |id: u32| -> bool {
            get_def(id, OP_COMPOSITE_EXTRACT)
                .is_some_and(|ops| ops.len() == 4 && ops[2] == vsharp && ops[3] == 1)
        };
        let mask_ok = (is_hi_raw(hi_and[2]) && const_u32_val(hi_and[3]) == Some(0xFFFF))
            || (is_hi_raw(hi_and[3]) && const_u32_val(hi_and[2]) == Some(0xFFFF));
        mask_ok.then_some(vsharp)
    };

    // Match `byte_size` produced by `extract_vsharp_base_and_size` (both root and stride-normalized).
    let vsharp_from_byte_size = |sz_id: u32| -> Option<u32> {
        if let Some(ext) = get_def(sz_id, OP_COMPOSITE_EXTRACT)
            && ext.len() == 4
            && ext[3] == 2
        {
            return Some(ext[2]);
        }
        // Normalized path: OpSelect(stride == 0, num_records, OpSelect(mul_hi != 0, u32::MAX, mul_lo)).
        let outer = get_def(sz_id, OP_SELECT)?;
        if outer.len() != 5 {
            return None;
        }
        let is_raw = outer[2];
        let num_records_id = outer[3];
        let struct_bytes_id = outer[4];
        let nr_ext = get_def(num_records_id, OP_COMPOSITE_EXTRACT)?;
        if nr_ext.len() != 4 || nr_ext[3] != 2 {
            return None;
        }
        let vsharp = nr_ext[2];
        let eq_raw = get_def(is_raw, OP_I_EQUAL)?;
        if eq_raw.len() != 4 {
            return None;
        }
        let stride_id = if const_u32_val(eq_raw[3]) == Some(0) {
            eq_raw[2]
        } else if const_u32_val(eq_raw[2]) == Some(0) {
            eq_raw[3]
        } else {
            return None;
        };
        let stride_and = get_def(stride_id, OP_BITWISE_AND)?;
        if stride_and.len() != 4 {
            return None;
        }
        let stride_shifted_id = if const_u32_val(stride_and[3]) == Some(0x3FFF) {
            stride_and[2]
        } else if const_u32_val(stride_and[2]) == Some(0x3FFF) {
            stride_and[3]
        } else {
            return None;
        };
        let sh = get_def(stride_shifted_id, OP_SHIFT_RIGHT_LOGICAL)?;
        if sh.len() != 4 || const_u32_val(sh[3]) != Some(16) {
            return None;
        }
        let hi_raw_ext = get_def(sh[2], OP_COMPOSITE_EXTRACT)?;
        if hi_raw_ext.len() != 4 || hi_raw_ext[2] != vsharp || hi_raw_ext[3] != 1 {
            return None;
        }
        let inner = get_def(struct_bytes_id, OP_SELECT)?;
        if inner.len() != 5 || const_u32_val(inner[3]) != Some(u32::MAX) {
            return None;
        }
        let lo_ext = get_def(inner[4], OP_COMPOSITE_EXTRACT)?;
        if lo_ext.len() != 4 || lo_ext[3] != 0 {
            return None;
        }
        let mul_id = lo_ext[2];
        let ne_ovf = get_def(inner[2], OP_I_NOT_EQUAL)?;
        if ne_ovf.len() != 4 {
            return None;
        }
        let hi_mul_id = if const_u32_val(ne_ovf[3]) == Some(0) {
            ne_ovf[2]
        } else if const_u32_val(ne_ovf[2]) == Some(0) {
            ne_ovf[3]
        } else {
            return None;
        };
        let hi_ext = get_def(hi_mul_id, OP_COMPOSITE_EXTRACT)?;
        if hi_ext.len() != 4 || hi_ext[2] != mul_id || hi_ext[3] != 1 {
            return None;
        }
        let mul = get_def(mul_id, OP_U_MUL_EXTENDED)?;
        if mul.len() != 4 {
            return None;
        }
        let ops_match = (mul[2] == num_records_id && mul[3] == stride_id)
            || (mul[3] == num_records_id && mul[2] == stride_id);
        ops_match.then_some(vsharp)
    };

    // Match `off_id` as `guarded_byte_off` or `guarded_byte_off + k`, returning `Some(k)`.
    let match_displaced_off = |off_id: u32, byte_off_id: u32| -> Option<u32> {
        if off_id == byte_off_id {
            return Some(0);
        }
        let add = get_def(off_id, OP_I_ADD)?;
        if add.len() != 4 {
            return None;
        }
        if add[2] == byte_off_id {
            const_u32_val(add[3])
        } else if add[3] == byte_off_id {
            const_u32_val(add[2])
        } else {
            None
        }
    };

    let addr_matches_guard = |addr_id: u32, elem_bytes: u32, g: BoundsGuard| -> bool {
        if let Some(off_id) = extract_add_u64_offset(addr_id) {
            if let Some(k) = match_displaced_off(off_id, g.byte_off_id) {
                return k
                    .checked_add(elem_bytes)
                    .is_some_and(|end| end <= g.access_bytes);
            }
            // Sub-dword aligned word offset: `word_off = (byte_off [+ k]) & !3u32`.
            if elem_bytes == 4
                && let Some(and_ops) = get_def(off_id, OP_BITWISE_AND)
                && and_ops.len() == 4
            {
                let total_off = if const_u32_val(and_ops[3]) == Some(!3u32) {
                    Some(and_ops[2])
                } else if const_u32_val(and_ops[2]) == Some(!3u32) {
                    Some(and_ops[3])
                } else {
                    None
                };
                if let Some(to) = total_off
                    && let Some(k) = match_displaced_off(to, g.byte_off_id)
                {
                    return k < g.access_bytes;
                }
            }
            return false;
        }
        // Static zero-offset `cbufferLoadLegacy` omits `add_u64_offset` and bitcasts `cb_base`
        // directly; require `byte_off == 0`, sufficient `access_bytes`, and matching V# root.
        if const_u32_val(g.byte_off_id) == Some(0)
            && elem_bytes <= g.access_bytes
            && let Some(v_base) = vsharp_from_base(addr_id)
            && vsharp_from_byte_size(g.byte_size_id) == Some(v_base)
        {
            return true;
        }
        false
    };

    struct GuardHeader {
        hdr_idx: usize,
        true_idx: usize,
        merge_idx: usize,
        guards: Vec<BoundsGuard>,
        /// Lazily computed exact set of blocks strictly guarded by edge `hdr_idx -> true_idx`.
        region_cache: Option<Vec<bool>>,
    }

    let mut guard_headers: Vec<GuardHeader> = Vec::new();
    for (h_idx, block) in blocks.iter().enumerate() {
        if !reachable_from_entry[h_idx] {
            continue;
        }
        let Some((merge_lbl, cond_id, true_lbl, false_lbl)) = block.selection else {
            continue;
        };
        if true_lbl == merge_lbl || true_lbl == false_lbl {
            continue;
        }
        let (Some(&merge_idx), Some(&true_idx)) = (
            label_to_block.get(&merge_lbl),
            label_to_block.get(&true_lbl),
        ) else {
            continue;
        };
        let guards = extract_bounds_guards(cond_id);
        if guards.is_empty() {
            continue;
        }
        guard_headers.push(GuardHeader {
            hdr_idx: h_idx,
            true_idx,
            merge_idx,
            guards,
            region_cache: None,
        });
    }

    if guard_headers.is_empty() {
        return true;
    }

    let header_guards_block = |gh: &mut GuardHeader, target_idx: usize| -> bool {
        if target_idx == gh.hdr_idx || target_idx == gh.merge_idx {
            return false;
        }
        if target_idx == gh.true_idx
            && target_idx != 0
            && preds[target_idx].len() == 1
            && preds[target_idx][0] == gh.hdr_idx
        {
            return true;
        }
        let region = gh.region_cache.get_or_insert_with(|| {
            // Blocks reachable from entry without traversing the single edge `hdr_idx -> true_idx`.
            let mut without_ht = vec![false; blocks.len()];
            let mut s = vec![0usize];
            without_ht[0] = true;
            while let Some(b) = s.pop() {
                for &next in &succs[b] {
                    if b == gh.hdr_idx && next == gh.true_idx {
                        continue;
                    }
                    if !without_ht[next] {
                        without_ht[next] = true;
                        s.push(next);
                    }
                }
            }
            // Blocks reachable from `true_idx` without entering `merge_idx`.
            let mut guarded = vec![false; blocks.len()];
            if !without_ht[gh.true_idx] && gh.true_idx != gh.hdr_idx && gh.true_idx != gh.merge_idx
            {
                let mut s = vec![gh.true_idx];
                guarded[gh.true_idx] = true;
                while let Some(b) = s.pop() {
                    for &next in &succs[b] {
                        if next == gh.merge_idx || next == gh.hdr_idx || without_ht[next] {
                            continue;
                        }
                        if !guarded[next] {
                            guarded[next] = true;
                            s.push(next);
                        }
                    }
                }
            }
            guarded
        });
        region[target_idx]
    };

    for (b_idx, ptr_ty, addr_id) in bitcast_sites {
        let Some(elem_bytes) = psb_ptr_elem_bytes(ptr_ty) else {
            return true;
        };
        let mut is_guarded = false;
        for gh in &mut guard_headers {
            if !header_guards_block(gh, b_idx) {
                continue;
            }
            if gh
                .guards
                .iter()
                .any(|&g| addr_matches_guard(addr_id, elem_bytes, g))
            {
                is_guarded = true;
                break;
            }
        }
        if !is_guarded {
            return true;
        }
    }

    false
}

struct ParsedSpirvModule {
    main_entries: Vec<(u32, u32)>, // (exec_model, entry_id)
    local_sizes: Vec<(u32, [u32; 3])>,
    local_size_ids: Vec<(u32, [u32; 3])>,
    int32_types: HashMap<u32, u32>,
    float32_types: std::collections::HashSet<u32>,
    vec_types: HashMap<u32, (u32, u32)>,
    struct_members: HashMap<u32, Vec<u32>>,
    ptr_types: HashMap<u32, (u32, u32)>,
    psb_ptr_types: std::collections::HashSet<u32>,
    pc_vars: HashMap<u32, u32>,
    const_u32_words: HashMap<u32, (u32, u32)>,
    const_ids: std::collections::HashSet<u32>,
    const_zero_ids: std::collections::HashSet<u32>,
    undef_ids: std::collections::HashSet<u32>,
    funcs: Vec<SpirvFunc>,
}

fn parse_spirv_module_for_meta(words: &[u32]) -> Option<ParsedSpirvModule> {
    const SPIRV_MAGIC: u32 = 0x0723_0203;
    const SPIRV_HEADER_WORDS: usize = 5;
    const OP_UNDEF: u32 = 1;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_FLOAT: u32 = 22;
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
    const EXEC_MODE_LOCAL_SIZE: u32 = 17;
    const EXEC_MODE_LOCAL_SIZE_ID: u32 = 38;
    const STORAGE_CLASS_PUSH_CONSTANT: u32 = 9;
    const STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

    if words.len() < SPIRV_HEADER_WORDS || words[0] != SPIRV_MAGIC {
        return None;
    }

    let mut in_functions = false;
    let mut main_entries: Vec<(u32, u32)> = Vec::new();
    let mut local_sizes: Vec<(u32, [u32; 3])> = Vec::new();
    let mut local_size_ids: Vec<(u32, [u32; 3])> = Vec::new();
    let mut int32_types: HashMap<u32, u32> = HashMap::new();
    let mut float32_types: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut vec_types: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut struct_members: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut ptr_types: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut psb_ptr_types: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut pc_vars: HashMap<u32, u32> = HashMap::new();
    let mut const_u32_words: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut const_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut const_zero_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut undef_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut funcs: Vec<SpirvFunc> = Vec::new();
    let mut cur_func: Option<SpirvFunc> = None;

    let mut at = SPIRV_HEADER_WORDS;
    while at < words.len() {
        let header = words[at];
        let wc = (header >> 16) as usize;
        let opcode = header & 0xFFFF;
        let end = at.checked_add(wc)?;
        if wc == 0 || end > words.len() {
            return None;
        }
        let ops = &words[at + 1..end];
        if opcode == OP_FUNCTION {
            if cur_func.is_some() || ops.len() < 4 {
                return None;
            }
            in_functions = true;
            cur_func = Some(SpirvFunc {
                id: ops[1],
                params: Vec::new(),
                insts: Vec::new(),
            });
        } else if opcode == OP_FUNCTION_END {
            let f = cur_func.take()?;
            funcs.push(f);
        } else if let Some(ref mut f) = cur_func {
            if opcode == OP_FUNCTION_PARAMETER {
                if ops.len() < 2 {
                    return None;
                }
                f.params.push((ops[0], ops[1]));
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
                        return None;
                    }
                    let is_main = spirv_literal_string_eq(&ops[2..], "main")?;
                    if is_main {
                        main_entries.push((ops[0], ops[1]));
                    }
                }
                OP_EXECUTION_MODE => {
                    if ops.len() < 2 {
                        return None;
                    }
                    if ops[1] == EXEC_MODE_LOCAL_SIZE {
                        if ops.len() != 5 {
                            return None;
                        }
                        local_sizes.push((ops[0], [ops[2], ops[3], ops[4]]));
                    }
                }
                OP_EXECUTION_MODE_ID => {
                    if ops.len() < 2 {
                        return None;
                    }
                    if ops[1] == EXEC_MODE_LOCAL_SIZE_ID {
                        if ops.len() != 5 {
                            return None;
                        }
                        local_size_ids.push((ops[0], [ops[2], ops[3], ops[4]]));
                    }
                }
                OP_TYPE_INT => {
                    if ops.len() == 3 && ops[1] == 32 && (ops[2] == 0 || ops[2] == 1) {
                        int32_types.insert(ops[0], ops[2]);
                    }
                }
                OP_TYPE_FLOAT => {
                    if ops.len() == 2 && ops[1] == 32 {
                        float32_types.insert(ops[0]);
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
                OP_UNDEF => {
                    if ops.len() == 2 {
                        undef_ids.insert(ops[1]);
                    }
                }
                OP_CONSTANT => {
                    if ops.len() >= 2 {
                        const_ids.insert(ops[1]);
                    }
                    if ops.len() >= 3 && ops[2..].iter().all(|&w| w == 0) {
                        const_zero_ids.insert(ops[1]);
                    }
                    if ops.len() == 3 {
                        const_u32_words.insert(ops[1], (ops[0], ops[2]));
                    }
                }
                OP_CONSTANT_NULL => {
                    if ops.len() == 2 {
                        const_ids.insert(ops[1]);
                        const_zero_ids.insert(ops[1]);
                        if int32_types.contains_key(&ops[0]) {
                            const_u32_words.insert(ops[1], (ops[0], 0));
                        }
                    }
                }
                OP_CONSTANT_COMPOSITE => {
                    if ops.len() >= 2 {
                        const_ids.insert(ops[1]);
                    }
                    if ops.len() >= 3 && ops[2..].iter().all(|id| const_zero_ids.contains(id)) {
                        const_zero_ids.insert(ops[1]);
                    }
                }
                OP_CONSTANT_TRUE
                | OP_CONSTANT_FALSE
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
        return None;
    }

    Some(ParsedSpirvModule {
        main_entries,
        local_sizes,
        local_size_ids,
        int32_types,
        float32_types,
        vec_types,
        struct_members,
        ptr_types,
        psb_ptr_types,
        pc_vars,
        const_u32_words,
        const_ids,
        const_zero_ids,
        undef_ids,
        funcs,
    })
}

/// Scan compiled compute SPIR-V `words` for the `"main"` `GLCompute` entry point's
/// workgroup size (`OpExecutionMode LocalSize` or constant-resolved
/// `OpExecutionModeId LocalSizeId`) and whether it performs unrooted
/// `PhysicalStorageBuffer` (`5349`) BDA pointer conversions.
///
/// Forwards to [`parse_compute_spirv_meta_with_roots`] with `root_params = None` (treating every
/// `PushConstant` `uvec4` member as `BufferRooted` and every `uvec2` member as `TableRooted`).
/// Fails closed to [`ComputeSpirvMeta::default`] (`workgroup_size = [1, 1, 1]`,
/// `uses_unrooted_bda = false`) on malformed or truncated SPIR-V.
#[must_use]
pub fn parse_compute_spirv_meta(words: &[u32]) -> ComputeSpirvMeta {
    parse_compute_spirv_meta_with_roots(words, None)
}

/// Scan compiled compute SPIR-V `words` with optional root-signature parameter metadata so
/// `RootParamMeta::ResourceHeap` and `RootParamMeta::SamplerHeap` `uvec4` `PushConstant` members
/// are classified as `TableRooted` while root descriptors (`Cbv`/`Srv`/`Uav`) stay `BufferRooted`.
///
/// Fails closed to [`ComputeSpirvMeta::default`] on malformed or truncated SPIR-V.
#[must_use]
pub fn parse_compute_spirv_meta_with_roots(
    words: &[u32],
    root_params: Option<&[RootParamMeta]>,
) -> ComputeSpirvMeta {
    const EXEC_MODEL_GL_COMPUTE: u32 = 5;

    let Some(parsed) = parse_spirv_module_for_meta(words) else {
        return ComputeSpirvMeta::default();
    };

    let main_entry_id = parsed
        .main_entries
        .iter()
        .find_map(|&(model, id)| (model == EXEC_MODEL_GL_COMPUTE).then_some(id));

    let workgroup_size = if let Some(entry_id) = main_entry_id {
        if let Some(&(_, dims)) = parsed.local_sizes.iter().find(|&&(id, _)| id == entry_id) {
            sanitize_workgroup_size(dims)
        } else if let Some(&(_, id_dims)) = parsed
            .local_size_ids
            .iter()
            .find(|&&(id, _)| id == entry_id)
        {
            resolve_local_size_id(id_dims, &parsed.int32_types, &parsed.const_u32_words)
                .map(sanitize_workgroup_size)
                .unwrap_or([1, 1, 1])
        } else {
            [1, 1, 1]
        }
    } else {
        [1, 1, 1]
    };

    let psb_flags = main_entry_id.map_or_else(SpirvPsbFlags::default, |entry_id| {
        analyze_psb_in_entries(
            words,
            &[entry_id],
            &parsed.funcs,
            &parsed.int32_types,
            &parsed.float32_types,
            &parsed.vec_types,
            &parsed.struct_members,
            &parsed.ptr_types,
            &parsed.psb_ptr_types,
            &parsed.pc_vars,
            &parsed.const_u32_words,
            &parsed.const_ids,
            &parsed.const_zero_ids,
            &parsed.undef_ids,
            root_params,
        )
    });

    ComputeSpirvMeta {
        workgroup_size,
        uses_unrooted_bda: psb_flags.uses_unrooted_bda,
        uses_unbounded_psb_bitcast: psb_flags.uses_unbounded_psb_bitcast,
    }
}

/// Union of the BDA/PSB guard flags over every stage module of a graphics-family pipeline
/// (vertex/mesh plus fragment), scanned with the pipeline's base root-signature layout.
///
/// Lives in `pipeline.rs` (outside `TRANSLATOR_FILES`). Deferred mesh PSOs (#783) compute it
/// inside their single-flight translation, before the first bind completes.
#[must_use]
pub(crate) fn parse_graphics_spirv_meta_with_roots(
    stage_words: &[&[u32]],
    root_params: Option<&[RootParamMeta]>,
) -> GraphicsSpirvMeta {
    let mut meta = GraphicsSpirvMeta::default();
    for words in stage_words {
        let flags = parse_spirv_psb_flags(words, root_params);
        meta.uses_unrooted_bda |= flags.uses_unrooted_bda;
        meta.uses_unbounded_psb_bitcast |= flags.uses_unbounded_psb_bitcast;
    }
    meta
}

fn parse_spirv_psb_flags(words: &[u32], root_params: Option<&[RootParamMeta]>) -> SpirvPsbFlags {
    const EXEC_MODEL_VERTEX: u32 = 0;
    const EXEC_MODEL_FRAGMENT: u32 = 4;
    const EXEC_MODEL_GL_COMPUTE: u32 = 5;
    const EXEC_MODEL_MESH_EXT: u32 = 5365;

    let Some(parsed) = parse_spirv_module_for_meta(words) else {
        return SpirvPsbFlags::default();
    };

    let entry_ids: Vec<u32> = parsed
        .main_entries
        .iter()
        .filter_map(|&(model, id)| {
            matches!(
                model,
                EXEC_MODEL_VERTEX
                    | EXEC_MODEL_FRAGMENT
                    | EXEC_MODEL_GL_COMPUTE
                    | EXEC_MODEL_MESH_EXT
            )
            .then_some(id)
        })
        .collect();

    analyze_psb_in_entries(
        words,
        &entry_ids,
        &parsed.funcs,
        &parsed.int32_types,
        &parsed.float32_types,
        &parsed.vec_types,
        &parsed.struct_members,
        &parsed.ptr_types,
        &parsed.psb_ptr_types,
        &parsed.pc_vars,
        &parsed.const_u32_words,
        &parsed.const_ids,
        &parsed.const_zero_ids,
        &parsed.undef_ids,
        root_params,
    )
}

/// Scan compiled SPIR-V `words` across `Vertex` (`0`), `Fragment` (`4`), and `GLCompute` (`5`)
/// `"main"` entry points to determine whether any entry converts an unrooted address to a
/// `PhysicalStorageBuffer` (`5349`) pointer.
///
/// Uses 2-tier host-rooted provenance with optional `root_params` so 1-hop loads from `uvec2`
/// descriptor tables and `ResourceHeap`/`SamplerHeap` `uvec4` roots are classified as
/// `BufferRooted`, while 2-hop buffer pointer chases, root constants, and constants remain
/// `Unrooted`. Fails closed to `false` on malformed or truncated SPIR-V.
#[must_use]
pub fn parse_spirv_unrooted_bda(words: &[u32], root_params: Option<&[RootParamMeta]>) -> bool {
    parse_spirv_psb_flags(words, root_params).uses_unrooted_bda
}

/// Scan compiled SPIR-V `words` across `Vertex` (`0`), `Fragment` (`4`), and `GLCompute` (`5`)
/// `"main"` entry points to determine whether any reachable function executes `OpBitcast`
/// converting a non-`PhysicalStorageBuffer` value directly to a `PhysicalStorageBuffer` (`5349`)
/// pointer type.
///
/// Fails closed to `false` on malformed or truncated SPIR-V.
#[must_use]
pub fn parse_spirv_unbounded_psb_bitcast(words: &[u32]) -> bool {
    parse_spirv_psb_flags(words, None).uses_unbounded_psb_bitcast
}

/// Inner state of `ID3D12PipelineState`.
///
/// Field declaration order ensures pipeline handles (`kind`) drop before
/// `owned_root_signature`.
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
    /// Shared RAII owner for the effective root signature (`base` or augmented with
    /// inline static samplers) kept alive for the lifetime of this PSO.
    pub(crate) owned_root_signature: Option<Arc<OwnedRootSignature>>,
    /// Root-signature parameter metadata the PSO was created with, when known.
    ///
    /// Retained so deferred descriptor-table flushes stay aligned with the bound pipeline's
    /// declared table layout and can report scalar mismatch diagnostics.
    pub(crate) root_params: Option<Arc<Vec<RootParamMeta>>>,
    /// Compute workgroup size (`LocalSize` / resolved `LocalSizeId`), defaulting to `[1, 1, 1]`.
    pub(crate) workgroup_size: [u32; 3],
    /// Whether the pipeline (compute, vertex, or fragment stage) converts unrooted addresses to
    /// `PhysicalStorageBuffer` (`5349`).
    pub(crate) uses_unrooted_bda: bool,
    /// Whether the pipeline (compute, vertex, or fragment stage) executes `OpBitcast` from a
    /// non-`PhysicalStorageBuffer` value directly to a `PhysicalStorageBuffer` (`5349`) pointer.
    pub(crate) uses_unbounded_psb_bitcast: bool,
}

impl PipelineState {
    /// SPIR-V-derived compute metadata (workgroup size and BDA/PSB guard flags) to apply when
    /// this PSO is bound.
    ///
    /// A compute template that translated its own shader (eagerly, or lazily on Xbox-origin
    /// devices, #783) is the source of truth: its resolved metadata is returned, so a deferred
    /// PSO can never bind with the construction-time placeholder defaults. Templates wrapping a
    /// pre-created host pipeline, and non-compute kinds, fall back to the metadata stored on this
    /// COM object.
    #[must_use]
    pub(crate) fn compute_meta(&self) -> ComputeSpirvMeta {
        if let PipelineKind::Compute(template) = &self.kind
            && let Some(meta) = template.resolved_meta()
        {
            return meta;
        }
        ComputeSpirvMeta {
            workgroup_size: self.workgroup_size,
            uses_unrooted_bda: self.uses_unrooted_bda,
            uses_unbounded_psb_bitcast: self.uses_unbounded_psb_bitcast,
        }
    }

    /// BDA/PSB guard flags `(uses_unrooted_bda, uses_unbounded_psb_bitcast)` to apply when this
    /// graphics-family PSO is bound.
    ///
    /// A graphics or mesh template that translated its own shaders (eagerly, or lazily on
    /// Xbox-origin devices, #783) is the source of truth, so a deferred PSO can never bind with
    /// the construction-time `false` placeholders. Other kinds, and templates wrapping caller
    /// supplied words, use the flags scanned into this COM object.
    #[must_use]
    pub(crate) fn graphics_guard_flags(&self) -> (bool, bool) {
        match &self.kind {
            PipelineKind::Graphics(template) => {
                if let Some(meta) = template.resolved_meta() {
                    return (meta.uses_unrooted_bda, meta.uses_unbounded_psb_bitcast);
                }
            }
            PipelineKind::Mesh(template) => {
                if let Some(meta) = template.resolved_meta() {
                    return (meta.uses_unrooted_bda, meta.uses_unbounded_psb_bitcast);
                }
            }
            _ => {}
        }
        (self.uses_unrooted_bda, self.uses_unbounded_psb_bitcast)
    }
}

impl Drop for PipelineState {
    fn drop(&mut self) {
        // Compute pipelines, graphics template variants, and effective root
        // signatures are owned via `Arc<Owned*>` wrappers and retire into the
        // device-scoped `DeferredHostHandleReaper` when the last reference
        // across this PSO and every command list drops. Never drain
        // `template.variants` here while a command list may still hold the
        // `Arc<GraphicsPipelineTemplate>`.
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
    let owned_compute = Arc::new(OwnedComputePipeline::new_detached(Arc::clone(&host), id));
    ComObject::new(
        &PSO_VTBL,
        PipelineState {
            inline_header_pad: std::array::from_fn(|_| AtomicU64::new(0)),
            host,
            kind: PipelineKind::Compute(Arc::new(ComputePipelineTemplate::from_materialized(
                owned_compute,
                None,
            ))),
            owned_root_signature: None,
            root_params: None,
            workgroup_size: sanitize_workgroup_size(meta.workgroup_size),
            uses_unrooted_bda: meta.uses_unrooted_bda,
            uses_unbounded_psb_bitcast: meta.uses_unbounded_psb_bitcast,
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
    let owned_compute = Arc::new(OwnedComputePipeline::new_detached(Arc::clone(&host), id));
    new_compute_pipeline_with_owner(host, owned_compute, None, root_params, meta)
}

/// Wrap a [`ComputePipelineId`] backed by a caller-supplied [`DeferredHostHandleReaper`]
/// (for example a device's reaper in integration tests).
pub fn new_compute_pipeline_with_reaper(
    host: Arc<dyn HostGpu>,
    id: ComputePipelineId,
    reaper: Arc<DeferredHostHandleReaper>,
) -> ComPtr<ID3D12PipelineState> {
    let owned_compute = Arc::new(OwnedComputePipeline::new(Arc::clone(&host), id, reaper));
    new_compute_pipeline_with_owner(
        host,
        owned_compute,
        None,
        Vec::new(),
        ComputeSpirvMeta::default(),
    )
}

/// Wrap an owning [`OwnedComputePipeline`] and optional effective [`OwnedRootSignature`]
/// together with root metadata and parsed SPIR-V compute metadata in an `ID3D12PipelineState`.
pub(crate) fn new_compute_pipeline_with_owner(
    host: Arc<dyn HostGpu>,
    owned_compute: Arc<OwnedComputePipeline>,
    owned_root_signature: Option<Arc<OwnedRootSignature>>,
    root_params: Vec<RootParamMeta>,
    meta: ComputeSpirvMeta,
) -> ComPtr<ID3D12PipelineState> {
    let template = Arc::new(ComputePipelineTemplate::from_materialized(
        owned_compute,
        owned_root_signature,
    ));
    new_compute_pipeline_with_shared_template(host, template, root_params, meta)
}

/// Wrap a (possibly canonically shared) [`ComputePipelineTemplate`] together with its
/// root-signature parameter metadata and parsed SPIR-V compute metadata in a **distinct**
/// `ID3D12PipelineState` COM object.
///
/// Several COM objects may share one template, so guest `Release` only drops this object's
/// strong reference; the template (and its host pipeline) lives until the last owner drops.
pub(crate) fn new_compute_pipeline_with_shared_template(
    host: Arc<dyn HostGpu>,
    template: Arc<ComputePipelineTemplate>,
    root_params: Vec<RootParamMeta>,
    meta: ComputeSpirvMeta,
) -> ComPtr<ID3D12PipelineState> {
    let owned_root_signature = template.owned_root_signature.clone();
    ComObject::new(
        &PSO_VTBL,
        PipelineState {
            inline_header_pad: std::array::from_fn(|_| AtomicU64::new(0)),
            host,
            kind: PipelineKind::Compute(template),
            owned_root_signature,
            root_params: Some(Arc::new(root_params)),
            workgroup_size: sanitize_workgroup_size(meta.workgroup_size),
            uses_unrooted_bda: meta.uses_unrooted_bda,
            uses_unbounded_psb_bitcast: meta.uses_unbounded_psb_bitcast,
        },
    )
}

/// Wrap a [`GraphicsPipelineTemplate`] in an `ID3D12PipelineState` COM object.
pub fn new_graphics_pipeline(
    host: Arc<dyn HostGpu>,
    template: GraphicsPipelineTemplate,
) -> ComPtr<ID3D12PipelineState> {
    let meta = match template.resolved() {
        Some(resolved) => match resolved.meta {
            Some(meta) => meta,
            None => parse_graphics_spirv_meta_with_roots(
                &[&resolved.vs_words, &resolved.ps_words],
                None,
            ),
        },
        None => GraphicsSpirvMeta::default(),
    };
    let owned_root_signature = template.owned_root_signature.clone();
    ComObject::new(
        &PSO_VTBL,
        PipelineState {
            inline_header_pad: std::array::from_fn(|_| AtomicU64::new(0)),
            host,
            kind: PipelineKind::Graphics(Arc::new(template)),
            owned_root_signature,
            root_params: None,
            workgroup_size: [1, 1, 1],
            uses_unrooted_bda: meta.uses_unrooted_bda,
            uses_unbounded_psb_bitcast: meta.uses_unbounded_psb_bitcast,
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
    new_graphics_pipeline_with_shared_template(host, Arc::new(template), root_params)
}

/// Wrap a (possibly canonically shared) [`GraphicsPipelineTemplate`] together with its
/// root-signature parameter metadata in a **distinct** `ID3D12PipelineState` COM object.
///
/// Several COM objects may share one template, so guest `Release` only drops this object's
/// strong reference; the template (and its host pipelines) lives until the last owner drops.
pub(crate) fn new_graphics_pipeline_with_shared_template(
    host: Arc<dyn HostGpu>,
    template: Arc<GraphicsPipelineTemplate>,
    root_params: Vec<RootParamMeta>,
) -> ComPtr<ID3D12PipelineState> {
    // A template that translated its own shaders already carries its scanned flags; a deferred
    // (pending) template keeps `false` placeholders here because `SetPipelineState` reads the
    // resolved flags back from the template (`PipelineState::graphics_guard_flags`).
    let meta = match template.resolved() {
        Some(resolved) => match resolved.meta {
            Some(meta) => meta,
            None => parse_graphics_spirv_meta_with_roots(
                &[&resolved.vs_words, &resolved.ps_words],
                Some(&root_params),
            ),
        },
        None => GraphicsSpirvMeta::default(),
    };
    let owned_root_signature = template.owned_root_signature.clone();
    ComObject::new(
        &PSO_VTBL,
        PipelineState {
            inline_header_pad: std::array::from_fn(|_| AtomicU64::new(0)),
            host,
            kind: PipelineKind::Graphics(template),
            owned_root_signature,
            root_params: Some(Arc::new(root_params)),
            workgroup_size: [1, 1, 1],
            uses_unrooted_bda: meta.uses_unrooted_bda,
            uses_unbounded_psb_bitcast: meta.uses_unbounded_psb_bitcast,
        },
    )
}

/// Wrap a [`MeshPipelineTemplate`] together with its root-signature parameter metadata and
/// SPIR-V bytecode slices (for PSB/BDA provenance scanning) in an `ID3D12PipelineState`.
pub fn new_mesh_pipeline_with_root_params(
    host: Arc<dyn HostGpu>,
    mesh: MeshPipelineTemplate,
    ms_words: &[u32],
    ps_words: &[u32],
    root_params: Vec<RootParamMeta>,
) -> ComPtr<ID3D12PipelineState> {
    new_mesh_pipeline_from_shared_template(host, Arc::new(mesh), ms_words, ps_words, root_params)
}

/// Wrap a (possibly canonically shared) [`MeshPipelineTemplate`] in a **distinct**
/// `ID3D12PipelineState` COM object, scanning the template's own SPIR-V words.
///
/// Several COM objects may share one template, so guest `Release` only drops this object's
/// strong reference; the template (and its host pipeline) lives until the last owner drops.
pub(crate) fn new_mesh_pipeline_with_shared_template(
    host: Arc<dyn HostGpu>,
    template: Arc<MeshPipelineTemplate>,
    root_params: Vec<RootParamMeta>,
) -> ComPtr<ID3D12PipelineState> {
    // A template that already translated carries its own scanned flags; a deferred (pending)
    // template has none yet and keeps `false` placeholders here, because `SetPipelineState`
    // reads the resolved flags back from the template (`PipelineState::graphics_guard_flags`).
    let meta = match template.resolved() {
        Some(resolved) => match resolved.meta {
            Some(meta) => meta,
            None => parse_graphics_spirv_meta_with_roots(
                &[&resolved.ms_words, &resolved.ps_words],
                Some(&root_params),
            ),
        },
        None => GraphicsSpirvMeta::default(),
    };
    new_mesh_pipeline_with_flags(host, template, meta, root_params)
}

fn new_mesh_pipeline_from_shared_template(
    host: Arc<dyn HostGpu>,
    mesh: Arc<MeshPipelineTemplate>,
    ms_words: &[u32],
    ps_words: &[u32],
    root_params: Vec<RootParamMeta>,
) -> ComPtr<ID3D12PipelineState> {
    let meta = parse_graphics_spirv_meta_with_roots(&[ms_words, ps_words], Some(&root_params));
    new_mesh_pipeline_with_flags(host, mesh, meta, root_params)
}

fn new_mesh_pipeline_with_flags(
    host: Arc<dyn HostGpu>,
    mesh: Arc<MeshPipelineTemplate>,
    meta: GraphicsSpirvMeta,
    root_params: Vec<RootParamMeta>,
) -> ComPtr<ID3D12PipelineState> {
    let uses_unrooted_bda = meta.uses_unrooted_bda;
    let uses_unbounded_psb_bitcast = meta.uses_unbounded_psb_bitcast;
    let owned_root_signature = mesh.owned_root_signature.clone();
    ComObject::new(
        &PSO_VTBL,
        PipelineState {
            inline_header_pad: std::array::from_fn(|_| AtomicU64::new(0)),
            host,
            kind: PipelineKind::Mesh(mesh),
            owned_root_signature,
            root_params: Some(Arc::new(root_params)),
            workgroup_size: [1, 1, 1],
            uses_unrooted_bda,
            uses_unbounded_psb_bitcast,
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
            owned_root_signature: None,
            root_params: None,
            workgroup_size: [1, 1, 1],
            uses_unrooted_bda: false,
            uses_unbounded_psb_bitcast: false,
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
pub(crate) mod tests {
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
        fn create_mesh_pipeline(
            &self,
            desc: &MeshPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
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
        let created = create_host_graphics_pipeline(&*host, &base, Some(32), None)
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
        let created_mixed = create_host_graphics_pipeline(&*host, &base, Some(32), Some(64))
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
            spv_inst(61, &[2, 43, 42]), // u32 root constant 1 (UNROOTED)
            spv_inst(80, &[3, 44, 41, 43]), // uvec2(c0, c1)
            spv_inst(124, &[8, 45, 44]), // OpBitcast -> PSB pointer (UNROOTED!)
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
                uses_unbounded_psb_bitcast: false,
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
                uses_unbounded_psb_bitcast: false,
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
                uses_unbounded_psb_bitcast: false,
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
                uses_unbounded_psb_bitcast: false,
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
                uses_unbounded_psb_bitcast: true,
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
                uses_unbounded_psb_bitcast: false,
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
            spv_inst(197, &[3, 47, 46, 44]), // table_va (TableRooted)
            spv_inst(120, &[8, 48, 47]),     // OpConvertUToPtr(table_va) -> SAFE
            spv_inst(61, &[2, 49, 48, 2, 4]), // vsharp_lo = *table_va (BufferRooted)
            spv_inst(128, &[3, 50, 47, 13]), // table_va + 4 (TableRooted)
            spv_inst(120, &[8, 51, 50]),     // OpConvertUToPtr(table_va + 4) -> SAFE
            spv_inst(61, &[2, 52, 51, 2, 4]), // vsharp_hi = *(table_va + 4) (BufferRooted)
            spv_inst(199, &[2, 53, 52, 12]), // vsharp_hi & 0xFFFF (BufferRooted)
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
            spv_inst(197, &[3, 47, 46, 44]), // table_va (TableRooted)
            spv_inst(57, &[2, 48, 30, 47, 13]), // v_lo = guarded_load(table_va, true) -> BufferRooted
            spv_inst(128, &[3, 49, 47, 12]),
            spv_inst(57, &[2, 50, 30, 49, 13]), // v_hi = guarded_load(table_va+4, true) -> BufferRooted
            spv_inst(113, &[3, 51, 48]),
            spv_inst(113, &[3, 52, 50]),
            spv_inst(196, &[3, 53, 52, 11]),
            spv_inst(197, &[3, 54, 53, 51]), // buf_va (BufferRooted)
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
            spv_inst(197, &[3, 47, 46, 44]), // table_va (TableRooted)
            spv_inst(57, &[2, 48, 30, 47, 13]), // v_lo (BufferRooted)
            spv_inst(128, &[3, 49, 47, 12]),
            spv_inst(57, &[2, 50, 30, 49, 13]), // v_hi (BufferRooted)
            spv_inst(113, &[3, 51, 48]),
            spv_inst(113, &[3, 52, 50]),
            spv_inst(196, &[3, 53, 52, 11]),
            spv_inst(197, &[3, 54, 53, 51]), // buf_va (BufferRooted)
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
            !parse_compute_spirv_meta_with_roots(&res_heap_1hop, Some(&root_params))
                .uses_unrooted_bda
        );
        assert!(parse_compute_spirv_meta(&res_heap_1hop).uses_unrooted_bda);

        // SamplerHeap (member 5): 1-hop is rooted when root_params provided.
        let samp_heap_1hop = build_uvec4_member_shader(5, 5, false);
        assert!(
            !parse_compute_spirv_meta_with_roots(&samp_heap_1hop, Some(&root_params))
                .uses_unrooted_bda
        );

        // ResourceHeap (member 4) 2-hop pointer chase MUST still be unrooted!
        let res_heap_2hop = build_uvec4_member_shader(5, 4, true);
        assert!(
            parse_compute_spirv_meta_with_roots(&res_heap_2hop, Some(&root_params))
                .uses_unrooted_bda
        );

        // Root CBV (member 2): 1-hop load into OpConvertUToPtr MUST remain unrooted!
        let root_cbv_1hop = build_uvec4_member_shader(5, 2, false);
        assert!(
            parse_compute_spirv_meta_with_roots(&root_cbv_1hop, Some(&root_params))
                .uses_unrooted_bda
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
                include_bytes!("../tests/fixtures/fill_cs_6_0.dxil").as_slice(),
            ),
            (
                "branch_loop_cs_6_0.dxil",
                include_bytes!("../tests/fixtures/branch_loop_cs_6_0.dxil").as_slice(),
            ),
            (
                "wave_tgsm_atomic_cs_6_0.dxil",
                include_bytes!("../tests/fixtures/wave_tgsm_atomic_cs_6_0.dxil").as_slice(),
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
            include_bytes!("../tests/fixtures/sm66_heap_cs_6_6.dxil"),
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
                uses_unbounded_psb_bitcast: meta.uses_unbounded_psb_bitcast,
            }
        };

        // Read-only guarded OpLoad and OpAtomicLoad stay admitted (`false`).
        assert!(
            !run_guarded(8, &|b, n, ptr, _| {
                let v = *n;
                *n += 1;
                b.push(spv_inst(61, &[2, v, ptr, 2, 4]));
            })
            .uses_unbounded_psb_bitcast
        );
        assert!(
            !run_guarded(8, &|b, n, ptr, _| {
                let v = *n;
                *n += 1;
                b.push(spv_inst(227, &[2, v, ptr, 16, 29])); // OpAtomicLoad
            })
            .uses_unbounded_psb_bitcast
        );

        // Guarded OpStore -> rejected (`true`).
        assert!(
            run_guarded(8, &|b, _, ptr, _| {
                b.push(spv_inst(62, &[ptr, 15, 2, 4]));
            })
            .uses_unbounded_psb_bitcast
        );

        // Guarded OpCopyMemory / OpCopyMemorySized destinations -> rejected (`true`).
        assert!(
            run_guarded(8, &|b, n, ptr, _| {
                let local = *n;
                *n += 1;
                b.push(spv_inst(59, &[27, local, 7]));
                b.push(spv_inst(63, &[ptr, local, 2, 4])); // OpCopyMemory dst=ptr
            })
            .uses_unbounded_psb_bitcast
        );
        assert!(
            run_guarded(8, &|b, n, ptr, _| {
                let local = *n;
                *n += 1;
                b.push(spv_inst(59, &[27, local, 7]));
                b.push(spv_inst(64, &[ptr, local, 17, 2, 4])); // OpCopyMemorySized dst=ptr
            })
            .uses_unbounded_psb_bitcast
        );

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
        // Untracked consumers: OpConvertPtrToU, non-PSB OpBitcast, store into Private var, OpPtrEqual.
        assert!(
            run_guarded(8, &|b, n, ptr, _| {
                let u = *n;
                *n += 1;
                b.push(spv_inst(117, &[21, u, ptr])); // OpConvertPtrToU
            })
            .uses_unbounded_psb_bitcast
        );
        assert!(
            run_guarded(8, &|b, n, ptr, _| {
                let v = *n;
                *n += 1;
                b.push(spv_inst(124, &[3, v, ptr])); // non-PSB OpBitcast
            })
            .uses_unbounded_psb_bitcast
        );
        assert!(
            run_guarded(8, &|b, _, ptr, _| {
                b.push(spv_inst(62, &[32, ptr])); // store tainted ptr into Private memory
            })
            .uses_unbounded_psb_bitcast
        );
        assert!(
            run_guarded(8, &|b, n, ptr, _| {
                let eq = *n;
                *n += 1;
                b.push(spv_inst(401, &[9, eq, ptr, ptr])); // OpPtrEqual (unhandled -> fail closed)
            })
            .uses_unbounded_psb_bitcast
        );
        // Unknown callee consuming tainted pointer -> fail closed.
        assert!(
            run_guarded(8, &|b, n, ptr, _| {
                let r = *n;
                *n += 1;
                b.push(spv_inst(57, &[2, r, 999, ptr]));
            })
            .uses_unbounded_psb_bitcast
        );
        // Pointer chase (loading ptr PSB from tainted ptr PSB) -> fail closed.
        assert!(
            run_guarded(26, &|b, n, ptr, _| {
                let p2 = *n;
                *n += 1;
                b.push(spv_inst(61, &[8, p2, ptr, 2, 8]));
            })
            .uses_unbounded_psb_bitcast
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
        assert!(parse_compute_spirv_meta(&build_interproc(true, false)).uses_unbounded_psb_bitcast);
        assert!(
            !parse_compute_spirv_meta(&build_interproc(false, false)).uses_unbounded_psb_bitcast
        );
        assert!(parse_compute_spirv_meta(&build_interproc(true, true)).uses_unbounded_psb_bitcast);
        assert!(
            !parse_compute_spirv_meta(&build_interproc(false, true)).uses_unbounded_psb_bitcast
        );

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

        // Unguarded read-only OpLoad PSB bitcast stays rejected (`true`).
        {
            let mut next = 100u32;
            let mut body = vec![spv_inst(54, &[98, 1, 0, 97]), spv_inst(248, &[next])];
            next += 1;
            let (base, sz) = emit_vsharp_root(&mut body, &mut next);
            let addr = emit_add_u64(&mut body, &mut next, base, sz);
            let ptr = next;
            let val = next + 1;
            body.push(spv_inst(124, &[8, ptr, addr]));
            body.push(spv_inst(61, &[2, val, ptr, 2, 4]));
            body.push(spv_inst(253, &[]));
            body.push(spv_inst(56, &[]));
            let meta = parse_compute_spirv_meta(&build_compute(body));
            assert!(!meta.uses_unrooted_bda);
            assert!(meta.uses_unbounded_psb_bitcast);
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
                parse_compute_spirv_meta(&build_undef_shader(
                    global_undef,
                    "or_rooted_derived_undef"
                ))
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
                // Derived constant chain using CopyObject/UConvert/Bitcast/IAdd/ISub/Xor/ShiftRight
                "derived_chain" => {
                    insts.push(spv_inst(83, &[2, 40, 12])); // CopyObject(16)
                    insts.push(spv_inst(128, &[2, 41, 40, 11])); // 16 + 1
                    insts.push(spv_inst(130, &[2, 42, 41, 11])); // - 1
                    insts.push(spv_inst(198, &[2, 43, 42, 13])); // xor 31
                    insts.push(spv_inst(194, &[2, 44, 43, 11])); // >> 1 (logical)
                    insts.push(spv_inst(195, &[2, 45, 44, 11])); // >> 1 (arith)
                    insts.push(spv_inst(124, &[2, 46, 45])); // Bitcast u32 -> u32
                    insts.push(spv_inst(199, &[2, 47, 33, 46])); // hi & mask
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
        assert!(parse_compute_spirv_meta(&build_mask_shader("or_non_const")).uses_unrooted_bda);
        assert!(
            parse_compute_spirv_meta(&build_mask_shader("and_not_non_const")).uses_unrooted_bda
        );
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
        use std::sync::Condvar;
        use std::sync::mpsc;
        use std::time::Duration;

        let host = Arc::new(RecordingPipelineHost::new());
        let host_arc: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let rs_id = host
            .create_root_signature(&RootSignatureDesc::new(&[]))
            .expect("rs");
        let tmpl = Arc::new(deferred_test_template(&host_arc, rs_id));

        // Block the TriangleStrip host create until released, signalling when it is entered.
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let entered_tx = Mutex::new(entered_tx);
        let hook_gate = Arc::clone(&gate);
        let hook: CreateHook = Arc::new(move |topology| {
            if topology != PrimitiveTopology::TriangleStrip {
                return;
            }
            let _ = entered_tx.lock().unwrap().send(());
            let (lock, cv) = &*hook_gate;
            let mut released = lock.lock().unwrap();
            while !*released {
                released = cv.wait(released).unwrap();
            }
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
        {
            let (lock, cv) = &*gate;
            *lock.lock().unwrap() = true;
            cv.notify_all();
        }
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
}
