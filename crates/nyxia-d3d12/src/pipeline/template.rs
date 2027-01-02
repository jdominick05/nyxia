//! Graphics pipeline templates, per-topology variant caching, and host materialization helpers.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gantry_host_api::pipeline::{
    DepthState, GraphicsPipelineDesc, GraphicsPipelineDescEx, MeshPipelineDesc, MeshPipelineDescEx,
    PrimitiveTopology, RasterState, RenderTargetState, ShaderCode, ShaderDesc, ShaderStage,
    VertexElement,
};
use gantry_host_api::resource::Format;
use gantry_host_api::{GpuError, GpuResult, GraphicsPipelineId, HostGpu, RootSignatureId};

use crate::com::{GUID, HRESULT, IUnknownVtbl};
use crate::compute_translation::raw_bytecode_digest;
use crate::graphics_pso_registry::{GraphicsPsoRegistryGuard, spirv_digest};
use crate::graphics_translation::{
    PendingGraphicsTranslation, ResolvedGraphics, translate_graphics_with_stage,
};
use crate::host_handle::{DeferredHostHandleReaper, OwnedGraphicsPipeline, OwnedRootSignature};
use crate::mesh_compute_templates::{ComputePipelineTemplate, MeshPipelineTemplate};
use crate::pipeline_flight::{FlightRole, SingleFlightMap, is_deterministic_pipeline_error};
use crate::pipeline_lead_time::{
    DemandBlockScope, LeadTimeMaterializeKind, TemplateTelemetry, is_slow_compile_us,
};
use crate::pipeline_usage::{UsageTracker, note_usage_event, topology_code};
use crate::spirv_module::SpirvModule;
use crate::trace::{
    HostCreateInflightGuard, PsoMaterializeKind, PsoPhaseTimer, PsoStageKind, PsoTraceStage,
    record_vertex_subgroup_fallback, trace_pso_vertex_subgroup_fallback,
    trace_slow_pipeline_if_enabled,
};

use super::GraphicsSpirvMeta;
#[cfg(doc)]
use super::{ID3D12PipelineState, PipelineState};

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
    /// Unique monotonic identity for `pipeline_wait` job/stale keying (never reused after drop).
    id: u64,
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
    /// Total raw guest stage bytecode bytes known before translation (VS + optional PS).
    raw_bytecode_bytes: u32,
    /// Lead-time and heavy-compile-gate handles (attached on canonical registration).
    telemetry: Option<TemplateTelemetry>,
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
    /// Wall-clock duration of the host pipeline create call(s) in microseconds.
    pub(crate) host_create_us: u64,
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
fn shader_code_words(code: ShaderCode<'_>) -> usize {
    match code {
        ShaderCode::Spirv(words) => words.len(),
        _ => 0,
    }
}

pub(crate) fn create_host_graphics_pipeline(
    host: &dyn HostGpu,
    desc: &GraphicsPipelineDesc<'_>,
    vertex_subgroup_size: Option<u32>,
    fragment_subgroup_size: Option<u32>,
    kind: MaterializeKind,
    translate_us: u64,
) -> GpuResult<CreatedGraphicsPipeline> {
    let trace_kind = kind.to_trace_kind();
    let mut peak_entry_inflight_total = 0u64;
    let mut peak_entry_inflight_stage = 0u64;
    let mut attempt = |vs_sg: Option<u32>, ps_sg: Option<u32>| -> GpuResult<GraphicsPipelineId> {
        let inflight = HostCreateInflightGuard::new(PsoStageKind::Graphics);
        peak_entry_inflight_total = peak_entry_inflight_total.max(inflight.entry_inflight_total());
        peak_entry_inflight_stage = peak_entry_inflight_stage.max(inflight.entry_inflight_stage());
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

    let host_timer = PsoPhaseTimer::host_create_for_kind(PsoStageKind::Graphics, trace_kind);
    let wall_started = Instant::now();
    let result = match attempt(vertex_subgroup_size, fragment_subgroup_size) {
        Ok(id) => Ok(CreatedGraphicsPipeline {
            id,
            effective_vertex_subgroup_size: vertex_subgroup_size,
            vertex_subgroup_fallback_used: false,
            host_create_us: 0,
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
                host_create_us: 0,
            })
        }
        Err(err) => Err(err),
    };
    let host_create_us = u64::try_from(wall_started.elapsed().as_micros()).unwrap_or(u64::MAX);
    host_timer.stop();
    let result = result.map(|mut created| {
        created.host_create_us = host_create_us;
        created
    });
    let spirv_words =
        shader_code_words(desc.vertex.code).saturating_add(shader_code_words(desc.fragment.code));
    trace_slow_pipeline_if_enabled(
        PsoStageKind::Graphics,
        trace_kind,
        spirv_words,
        translate_us,
        host_create_us,
        peak_entry_inflight_total,
        peak_entry_inflight_stage,
    );
    if result.is_ok() {
        crate::trace::record_pso_materialized_for_kind(PsoStageKind::Graphics, trace_kind);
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

impl MaterializeKind {
    #[inline]
    pub(crate) const fn to_trace_kind(self) -> PsoMaterializeKind {
        match self {
            Self::Eager => PsoMaterializeKind::Eager,
            Self::Demand => PsoMaterializeKind::Demand,
            Self::Prewarm => PsoMaterializeKind::Prewarm,
        }
    }

    #[inline]
    pub(crate) const fn to_lead_time_kind(self) -> LeadTimeMaterializeKind {
        match self {
            Self::Eager => LeadTimeMaterializeKind::Eager,
            Self::Demand => LeadTimeMaterializeKind::Demand,
            Self::Prewarm => LeadTimeMaterializeKind::Prewarm,
        }
    }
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
pub(super) struct InspectRegistration {
    /// Pending frame-inspector metadata, consumed by the first materialization.
    pub(super) meta: Option<crate::frame_inspect::PsoInspectMeta>,
    /// First materialized host handle, the alias target for later topology variants.
    pub(super) first_id: Option<GraphicsPipelineId>,
}

/// Per-template cache of lazily materialized per-topology host graphics pipelines.
///
/// Built on `SingleFlightMap`: the variant map lock is **never** held while the host pipeline
/// is compiled, and concurrent requests for the same topology share one compile. Frame-inspector
/// registration happens at materialization (when a host handle first exists), never at
/// `CreateGraphicsPipelineState` time.
pub struct GraphicsVariantCache {
    flights: SingleFlightMap<PrimitiveTopology, Arc<OwnedGraphicsPipeline>>,
    pub(super) inspect: Mutex<InspectRegistration>,
    pub(super) bound: AtomicBool,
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
    /// Unique monotonic identity for this template (never reused after drop).
    #[must_use]
    pub(crate) const fn id(&self) -> u64 {
        self.id
    }

    /// Whether the `topology` variant is there or cannot be made: asking then compiles nothing.
    pub(crate) fn is_settled(&self, topology: PrimitiveTopology) -> bool {
        self.variants.flights.get(&topology).is_some()
            || self.variants.flights.failed(&topology).is_some()
            || self.resolve_flight.failed(&()).is_some()
    }

    /// Bytes of guest bytecode, and the digest that names the pipeline in the log.
    pub(crate) fn size_and_digest(&self) -> (u32, [u8; 32]) {
        (self.raw_bytecode_bytes, self.vs_raw_digest)
    }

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
            vs_words: SpirvModule::pinned(vs_words),
            ps_words: SpirvModule::pinned(ps_words),
            vs_subgroup_size: vertex_subgroup_size,
            ps_subgroup_size: fragment_subgroup_size,
            meta: None,
            uses_directly_indexed_heap: None,
            vs_cache_hit: false,
            ps_cache_hit: false,
            vs_duration_us: None,
            ps_duration_us: None,
            translate_us: 0,
        });
        Self {
            id: crate::pipeline_wait::next_template_id(),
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
            raw_bytecode_bytes: 0,
            telemetry: None,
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
        let raw_bytecode_bytes = u32::try_from(
            pending
                .vs_bytes
                .len()
                .saturating_add(pending.ps_bytes.as_ref().map_or(0, |p| p.len())),
        )
        .unwrap_or(u32::MAX);
        Self {
            id: crate::pipeline_wait::next_template_id(),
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
            raw_bytecode_bytes,
            telemetry: None,
            owned_root_signature: base_owner,
        }
    }

    #[must_use]
    pub(crate) fn raw_bytecode_bytes(&self) -> u32 {
        self.raw_bytecode_bytes
    }

    pub(crate) fn set_telemetry(&mut self, telemetry: TemplateTelemetry) {
        self.telemetry = Some(telemetry);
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

    /// Whether any stage of this resolved graphics pipeline may read a `ResourceHeap`/`SamplerHeap`
    /// push-constant member. `None` before translation and for born-resolved templates.
    #[must_use]
    pub fn resolved_uses_directly_indexed_heap(&self) -> Option<bool> {
        self.resolved().and_then(|r| r.uses_directly_indexed_heap)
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

    /// Compiled vertex-shader SPIR-V words, once resolved. Decompressed if already released.
    #[must_use]
    pub fn vs_words(&self) -> Option<Arc<Vec<u32>>> {
        self.resolved().and_then(|r| r.vs_words.words().ok())
    }

    /// Compiled (adapted or synthesized) fragment-shader SPIR-V words, once resolved.
    /// Decompressed if already released.
    #[must_use]
    pub fn ps_words(&self) -> Option<Arc<Vec<u32>>> {
        self.resolved().and_then(|r| r.ps_words.words().ok())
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
        let claimed_first_bind = if kind == MaterializeKind::Demand {
            self.telemetry
                .as_ref()
                .and_then(|t| t.meta.try_claim_first_bind(&t.tracker))
        } else {
            None
        };
        let blocked = std::cell::Cell::new(false);
        let guest_wait_us = std::cell::Cell::new(0u64);
        let result = self.variants.flights.get_or_materialize_with_block_hook(
            topology,
            |is_leader| {
                (kind == MaterializeKind::Demand).then(|| {
                    DemandBlockScope::enter(
                        self.telemetry.as_ref(),
                        self.raw_bytecode_bytes,
                        is_leader,
                        &blocked,
                        &guest_wait_us,
                    )
                })
            },
            || {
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
                    .create_variant(host, &resolved, topology, kind)
                    .inspect_err(|err| {
                        note_fresh_deferred_failure(kind, PsoTraceStage::Vertex, err);
                    })?;
                if let Some(t) = self.telemetry.as_ref() {
                    let words = u32::try_from(
                        resolved
                            .vs_words
                            .word_count()
                            .saturating_add(resolved.ps_words.word_count()),
                    )
                    .unwrap_or(u32::MAX);
                    t.meta.record_compiled(
                        words,
                        resolved.translate_us,
                        created.host_create_us,
                        kind.to_lead_time_kind(),
                    );
                }
                self.variants.register_materialized(owner_host, created.id);
                // A prewarmed pipeline is marked before it is published, so that a bind that
                // finds it ready counts it as prewarmed.
                if kind == MaterializeKind::Prewarm {
                    self.note_usage(topology, kind, FlightRole::Led);
                }
                Ok(Arc::new(OwnedGraphicsPipeline::new(
                    Arc::clone(owner_host),
                    created.id,
                    Arc::clone(owner_reaper),
                )))
            },
        );
        // Record the caller-observed stall before propagating, so failed host compiles (and
        // waits on a failed shared compile) are measured too. Cache hits never stall.
        if kind == MaterializeKind::Demand && !matches!(&result, Ok((_, FlightRole::Hit))) {
            crate::trace::record_pso_demand_compile(
                u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
            );
        }
        match &result {
            Ok((_, role)) => {
                if let (Some(t), Some(claimed)) = (self.telemetry.as_ref(), claimed_first_bind) {
                    t.meta.finish_first_bind(
                        &t.tracker,
                        claimed,
                        blocked.get(),
                        guest_wait_us.get(),
                    );
                }
                if kind != MaterializeKind::Prewarm {
                    self.note_usage(topology, kind, *role);
                }
                if kind == MaterializeKind::Demand
                    && *role != FlightRole::Hit
                    && let Some(t) = self.telemetry.as_ref()
                {
                    let (_, translate_us, driver_us, _) = t.meta.compiled_info();
                    if is_slow_compile_us(translate_us, driver_us)
                        && let Some(usage) = self.variants.usage_tracker()
                    {
                        usage.notify_urgent_flush();
                    }
                }
                // The waiters are already awake; only the leader pays for the release. A later
                // topology variant decompresses the words again.
                if *role == FlightRole::Led
                    && let Some(resolved) = self.resolved()
                {
                    resolved.vs_words.release();
                    resolved.ps_words.release();
                }
            }
            Err(_) => {
                if let (Some(t), Some(_)) = (self.telemetry.as_ref(), claimed_first_bind) {
                    t.meta.release_first_bind_claim();
                }
            }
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
        kind: MaterializeKind,
    ) -> GpuResult<CreatedGraphicsPipeline> {
        let vs_sg = if self.vertex_subgroup_fallback.load(Ordering::Acquire) {
            None
        } else {
            resolved.vs_subgroup_size
        };
        let vs_words = resolved.vs_words.words()?;
        let ps_words = resolved.ps_words.words()?;
        let desc = GraphicsPipelineDesc {
            root_signature: resolved.root_signature,
            vertex: ShaderDesc::new(ShaderStage::Vertex, ShaderCode::Spirv(&vs_words), "main"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&ps_words), "main"),
            vertices: &self.vertices,
            topology,
            render_targets: &self.render_targets,
            depth_format: self.depth_format,
            depth: self.depth,
            raster: self.raster,
            sample_count: self.sample_count,
        };
        let created = create_host_graphics_pipeline(
            host,
            &desc,
            vs_sg,
            resolved.ps_subgroup_size,
            kind,
            resolved.translate_us,
        )?;
        crate::frame_cost::gpu::label_graphics_pipeline(created.id, || {
            let digest = self.ps_raw_digest().unwrap_or_else(|| self.vs_raw_digest());
            crate::rt_control::format_pso_hash_prefix(digest)
        });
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
pub(crate) fn create_host_mesh_pipeline_timed(
    host: &dyn HostGpu,
    desc: &MeshPipelineDesc<'_>,
    mesh_subgroup_size: Option<u32>,
    fragment_subgroup_size: Option<u32>,
    kind: MaterializeKind,
    translate_us: u64,
) -> GpuResult<(GraphicsPipelineId, u64)> {
    let trace_kind = kind.to_trace_kind();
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
    let host_timer = PsoPhaseTimer::host_create_for_kind(PsoStageKind::Mesh, trace_kind);
    let wall_started = Instant::now();
    let inflight = HostCreateInflightGuard::new(PsoStageKind::Mesh);
    let entry_inflight_total = inflight.entry_inflight_total();
    let entry_inflight_stage = inflight.entry_inflight_stage();
    let result = if uses_default_ex {
        host.create_mesh_pipeline(desc)
    } else {
        host.create_mesh_pipeline_ex(&ex)
    };
    drop(inflight);
    let host_create_us = u64::try_from(wall_started.elapsed().as_micros()).unwrap_or(u64::MAX);
    host_timer.stop();
    let spirv_words = desc
        .task
        .map_or(0, |t| shader_code_words(t.code))
        .saturating_add(shader_code_words(desc.mesh.code))
        .saturating_add(shader_code_words(desc.fragment.code));
    trace_slow_pipeline_if_enabled(
        PsoStageKind::Mesh,
        trace_kind,
        spirv_words,
        translate_us,
        host_create_us,
        entry_inflight_total,
        entry_inflight_stage,
    );
    if result.is_ok() {
        crate::trace::record_pso_materialized_for_kind(PsoStageKind::Mesh, trace_kind);
    }
    result.map(|id| (id, host_create_us))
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
