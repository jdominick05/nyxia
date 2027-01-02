//! Deferred, canonically shared host-pipeline templates for mesh and compute PSOs.
//!
//! These mirror [`GraphicsPipelineTemplate`](crate::pipeline::GraphicsPipelineTemplate): the
//! `Create*PipelineState` call interns the template in the device's canonical registry, but the
//! host Vulkan pipeline is only created when something first needs it. Mesh templates are
//! translated and validated eagerly at create on Windows-origin devices; on Xbox-origin devices,
//! mesh and compute templates additionally defer SPIR-V translation itself until that same first
//! need (#783 Option A, see `MeshPipelineTemplate::resolve` and
//! `ComputePipelineTemplate::resolve`):
//!
//! * a demand bind or draw (`SetPipelineState`), which waits for and shares one compile, or
//! * a background prewarm job (see [`crate::pipeline_prewarm`]), which calls the exact same
//!   single-flight path, so a demand bind racing a prewarm job coalesces into **one** compile.
//!
//! Each template owns a `SingleFlightMap<(), Arc<Owned*Pipeline>>`: no lock is held across the
//! host create, a failed compile is delivered to every waiter and then forgotten (a later call
//! retries), and a leader panic unblocks waiters. Every guest `Create*PipelineState` still returns
//! a distinct COM object over the shared `Arc<Template>`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gantry_host_api::pipeline::{
    ComputePipelineDesc, DepthState, MeshPipelineDesc, RasterState, RenderTargetState, ShaderCode,
    ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::Format;
use gantry_host_api::{
    ComputePipelineId, GpuError, GpuResult, GraphicsPipelineId, HostGpu, RootSignatureId,
};

use crate::canonical_registry::{CanonicalRegistry, RegistryGuard};
use crate::compute_translation::{
    PendingComputeTranslation, ResolvedCompute, raw_bytecode_digest, translate_compute,
};
use crate::frame_inspect::PsoInspectMeta;
use crate::graphics_pso_registry::spirv_digest;
use crate::host_handle::{
    DeferredHostHandleReaper, OwnedComputePipeline, OwnedGraphicsPipeline, OwnedRootSignature,
};
use crate::mesh_translation::{PendingMeshTranslation, ResolvedMesh, translate_mesh};
use crate::pipeline::{
    ComputeSpirvMeta, GraphicsSpirvMeta, MaterializeKind, create_host_mesh_pipeline_timed,
    note_fresh_deferred_failure,
};
use crate::pipeline_flight::{FlightRole, SingleFlightMap, is_deterministic_pipeline_error};
use crate::pipeline_lead_time::{
    DemandBlockScope, LeadTimeStage, PsoLeadTimeTracker, TemplateTelemetry, is_slow_compile_us,
};
use crate::pipeline_prewarm::HeavyCompileGate;
use crate::pipeline_usage::{UsageDigestBuilder, UsageStage, UsageTracker, note_usage_event};
use crate::spirv_module::SpirvModule;
use crate::trace::{
    HostCreateInflightGuard, PsoPhaseTimer, PsoStageKind, PsoTraceStage,
    trace_slow_pipeline_if_enabled,
};

/// Record the caller-observed stall of a demand materialization that had to compile or wait.
///
/// Recorded before the result is propagated, so failed compiles (and waits on a failed shared
/// compile) are measured too. Cache hits never stall.
fn record_demand_stall<T>(
    kind: MaterializeKind,
    started: Instant,
    result: &GpuResult<(T, FlightRole)>,
) {
    if kind == MaterializeKind::Demand && !matches!(result, Ok((_, FlightRole::Hit))) {
        crate::trace::record_pso_demand_compile(
            u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Mesh
// ---------------------------------------------------------------------------------------------

/// Everything that determines the host pipeline a mesh template can materialize, expressed
/// **pre-translation** (#783 Option A): the base (guest-visible) root signature identity, the
/// BLAKE3 digests of the raw guest mesh and optional pixel bytecode (the same digest family
/// `ShaderCache` keys on), the fixed-function state and the SPIR-V word budget the translation
/// is checked against.
///
/// The budget is part of the in-session canonical key so a template that latched a
/// budget-exceeded failure is never shared with a create that runs under a larger budget. It is
/// deliberately **not** part of the cross-session [`usage_digest`](Self::usage_digest): raising
/// `NYXIA_MAX_SPIRV_WORDS` must not orphan the persisted usage history. Translated state (SPIR-V
/// digests, subgroup sizes, augmented root signature) is a function of these inputs and lives in
/// the resolved template state instead.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MeshPsoCanonicalKey {
    root_signature: RootSignatureId,
    ms_raw_digest: [u8; 32],
    /// `None` for depth-only mesh pipelines whose fragment stage is synthesized.
    ps_raw_digest: Option<[u8; 32]>,
    render_targets: Vec<RenderTargetState>,
    depth_format: Option<Format>,
    depth: DepthState,
    raster: RasterState,
    sample_count: u32,
    max_spirv_words: usize,
}

impl MeshPsoCanonicalKey {
    /// Key for raw guest shaders that have not been translated (or even copied) yet.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        root_signature: RootSignatureId,
        ms_raw_digest: [u8; 32],
        ps_raw_digest: Option<[u8; 32]>,
        render_targets: Vec<RenderTargetState>,
        depth_format: Option<Format>,
        depth: DepthState,
        raster: RasterState,
        sample_count: u32,
        max_spirv_words: usize,
    ) -> Self {
        Self {
            root_signature,
            ms_raw_digest,
            ps_raw_digest,
            render_targets,
            depth_format,
            depth,
            raster,
            sample_count,
            max_spirv_words,
        }
    }

    /// Build the canonical key for a fully constructed (not yet shared) template.
    #[must_use]
    pub(crate) fn from_template(t: &MeshPipelineTemplate) -> Self {
        Self {
            root_signature: t.base_root_signature,
            ms_raw_digest: t.ms_raw_digest,
            ps_raw_digest: t.ps_raw_digest,
            render_targets: t.render_targets.clone(),
            depth_format: t.depth_format,
            depth: t.depth,
            raster: t.raster,
            sample_count: t.sample_count,
            max_spirv_words: t.max_spirv_words,
        }
    }

    /// Cross-session-stable usage digest: every field except the session-local
    /// `RootSignatureId` handle (replaced by the base root signature's content digest) and the
    /// session-configurable SPIR-V word budget.
    #[must_use]
    pub(crate) fn usage_digest(&self, rs_content_digest: &[u8; 32]) -> [u8; 32] {
        let Self {
            root_signature: _,
            ms_raw_digest,
            ps_raw_digest,
            render_targets,
            depth_format,
            depth,
            raster,
            sample_count,
            max_spirv_words: _,
        } = self;
        let mut b = UsageDigestBuilder::new(UsageStage::Mesh);
        // An absent pixel shader hashes as an empty field, which no 32-byte digest can collide
        // with because every field is length-prefixed.
        b.field("root_signature", rs_content_digest)
            .field("ms_raw", ms_raw_digest)
            .field("ps_raw", ps_raw_digest.as_ref().map_or(&[][..], |d| &d[..]))
            .debug_field("render_targets", render_targets)
            .debug_field("depth_format", depth_format)
            .debug_field("depth", depth)
            .debug_field("raster", raster)
            .debug_field("sample_count", sample_count);
        b.finish()
    }
}

/// Registry drop guard stored inside a canonically registered [`MeshPipelineTemplate`].
pub(crate) type MeshPsoRegistryGuard = RegistryGuard<MeshPsoCanonicalKey, MeshPipelineTemplate>;

/// Fixed-function state and identity digests a mesh template is created from (everything
/// except the shaders themselves and the root signature).
#[derive(Clone, Debug)]
pub(crate) struct MeshPipelineState {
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
}

/// Deferred mesh-only pipeline state (`MS` + `PS`, no vertex stage or IA).
///
/// A template is created either *pending* (raw guest bytecode retained, nothing translated yet;
/// Xbox-origin default) or *born resolved* (translated words supplied, or an already created
/// host pipeline wrapped). Translation resolves single-flight through `Self::resolve`, the host
/// pipeline materializes single-flight through `Self::materialize_owned`, and the latter
/// resolves first, so translation (including its latched deterministic failures) always
/// completes before anything can bind.
///
/// Field declaration order guarantees `flight` drops (retiring the host `GraphicsPipelineId`)
/// before `resolve_flight` (retiring an augmented effective host `RootSignatureId`) and before
/// the base `owned_root_signature`.
pub struct MeshPipelineTemplate {
    /// Unique monotonic identity for `pipeline_wait` job/stale keying (never reused after drop).
    id: u64,
    /// Per-template single-flight cache holding the materialized host pipeline (key `()`).
    flight: SingleFlightMap<(), Arc<OwnedGraphicsPipeline>>,
    /// Single-flight translation result: effective root signature, SPIR-V words and metadata.
    resolve_flight: SingleFlightMap<(), Arc<ResolvedMesh>>,
    /// Pending translation inputs (the owned raw guest bytecode); `None` for born-resolved
    /// templates and released once translation succeeded or latched a deterministic failure.
    pending: Mutex<Option<Arc<PendingMeshTranslation>>>,
    /// Base (guest-visible, pre-augmentation) root signature; part of the canonical key.
    base_root_signature: RootSignatureId,
    /// BLAKE3 digest of the raw guest mesh-shader bytecode (born-resolved templates use the
    /// digest of their SPIR-V words as a stand-in identity).
    ms_raw_digest: [u8; 32],
    /// BLAKE3 digest of the raw guest pixel-shader bytecode, if one was supplied.
    ps_raw_digest: Option<[u8; 32]>,
    /// SPIR-V word budget the translation is checked against (`0` = unlimited).
    max_spirv_words: usize,
    /// Frame-inspector PSO ordinal used to correlate translation diagnostics.
    ordinal: Option<u64>,
    /// Render target states.
    pub render_targets: Vec<RenderTargetState>,
    /// Optional depth format.
    pub depth_format: Option<Format>,
    /// Depth/stencil state (including `depth_bounds_test`).
    pub depth: DepthState,
    /// Rasterizer state.
    pub raster: RasterState,
    /// Sample count.
    pub sample_count: u32,
    /// Pending frame-inspector metadata, consumed by the first materialization.
    inspect_meta: Mutex<Option<PsoInspectMeta>>,
    /// Set on the first bind of this canonical template (feeds `pso_bound_unique_mesh`).
    bound: AtomicBool,
    /// Removes this template's canonical-registry entry when the template drops.
    registry_guard: Option<MeshPsoRegistryGuard>,
    /// Persistent usage-history identity (canonical templates created with a journal attached).
    usage: Option<UsageTracker>,
    /// Total raw guest stage bytecode bytes known before translation (MS + optional PS).
    raw_bytecode_bytes: u32,
    /// Lead-time and heavy-compile-gate handles (attached on canonical registration).
    telemetry: Option<TemplateTelemetry>,
    /// Owner supplied at construction: the base root signature for a pending template, the
    /// effective one for a born-resolved template. Dropping strictly after `flight`.
    pub owned_root_signature: Option<Arc<OwnedRootSignature>>,
}

impl MeshPipelineTemplate {
    /// Unique monotonic identity for this template (never reused after drop).
    #[must_use]
    pub(crate) const fn id(&self) -> u64 {
        self.id
    }

    /// Whether the pipeline is there or cannot be made: asking for it then compiles nothing.
    pub(crate) fn is_settled(&self) -> bool {
        self.flight.get(&()).is_some()
            || self.flight.failed(&()).is_some()
            || self.resolve_flight.failed(&()).is_some()
    }

    /// Bytes of guest bytecode, and the digest that names the pipeline in the log.
    pub(crate) fn size_and_digest(&self) -> (u32, [u8; 32]) {
        (self.raw_bytecode_bytes, self.ms_raw_digest)
    }

    /// Create an unmaterialized, born-resolved template from post-translation host-creation
    /// inputs (synthetic callers and tests; the guest `Create*` path uses `Self::new_pending`).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        root_signature: RootSignatureId,
        ms_words: Arc<Vec<u32>>,
        ps_words: Arc<Vec<u32>>,
        render_targets: Vec<RenderTargetState>,
        depth_format: Option<Format>,
        depth: DepthState,
        raster: RasterState,
        sample_count: u32,
        ms_subgroup_size: Option<u32>,
        ps_subgroup_size: Option<u32>,
        inspect_meta: Option<PsoInspectMeta>,
        owned_root_signature: Option<Arc<OwnedRootSignature>>,
    ) -> Self {
        let ms_raw_digest = spirv_digest(&ms_words);
        let ps_raw_digest = Some(spirv_digest(&ps_words));
        let resolved = Arc::new(ResolvedMesh {
            root_signature,
            owned_root_signature: owned_root_signature.clone(),
            ms_words: SpirvModule::pinned(ms_words),
            ps_words: SpirvModule::pinned(ps_words),
            ms_subgroup_size,
            ps_subgroup_size,
            meta: None,
            uses_directly_indexed_heap: None,
            va_table_meta: None,
            ms_cache_hit: false,
            ps_cache_hit: false,
            ms_duration_us: None,
            ps_duration_us: None,
            translate_us: 0,
        });
        Self {
            id: crate::pipeline_wait::next_template_id(),
            flight: SingleFlightMap::new(),
            resolve_flight: SingleFlightMap::from_ready(std::iter::once(((), resolved)).collect()),
            pending: Mutex::new(None),
            base_root_signature: root_signature,
            ms_raw_digest,
            ps_raw_digest,
            max_spirv_words: 0,
            ordinal: None,
            render_targets,
            depth_format,
            depth,
            raster,
            sample_count,
            inspect_meta: Mutex::new(inspect_meta),
            bound: AtomicBool::new(false),
            registry_guard: None,
            usage: None,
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
        pending: PendingMeshTranslation,
        ms_raw_digest: [u8; 32],
        ps_raw_digest: Option<[u8; 32]>,
        state: MeshPipelineState,
        max_spirv_words: usize,
        ordinal: Option<u64>,
        inspect_meta: Option<PsoInspectMeta>,
    ) -> Self {
        debug_assert_eq!(ms_raw_digest, raw_bytecode_digest(&pending.ms_bytes));
        debug_assert_eq!(
            ps_raw_digest,
            pending.ps_bytes.as_deref().map(raw_bytecode_digest)
        );
        let raw_bytecode_bytes = u32::try_from(
            pending
                .ms_bytes
                .len()
                .saturating_add(pending.ps_bytes.as_ref().map_or(0, |p| p.len())),
        )
        .unwrap_or(u32::MAX);
        Self {
            id: crate::pipeline_wait::next_template_id(),
            flight: SingleFlightMap::new(),
            resolve_flight: SingleFlightMap::new(),
            pending: Mutex::new(Some(Arc::new(pending))),
            base_root_signature,
            ms_raw_digest,
            ps_raw_digest,
            max_spirv_words,
            ordinal,
            render_targets: state.render_targets,
            depth_format: state.depth_format,
            depth: state.depth,
            raster: state.raster,
            sample_count: state.sample_count,
            inspect_meta: Mutex::new(inspect_meta),
            bound: AtomicBool::new(false),
            registry_guard: None,
            usage: None,
            raw_bytecode_bytes,
            telemetry: None,
            owned_root_signature: base_owner,
        }
    }

    #[must_use]
    pub(crate) fn raw_bytecode_bytes(&self) -> u32 {
        self.raw_bytecode_bytes
    }

    /// Wrap an already created host mesh pipeline (for callers and tests that hold an existing
    /// handle). The template is born materialized and never creates another host pipeline.
    #[must_use]
    pub fn from_materialized(
        root_signature: RootSignatureId,
        owned_pipeline: Arc<OwnedGraphicsPipeline>,
        owned_root_signature: Option<Arc<OwnedRootSignature>>,
    ) -> Self {
        let mut t = Self::new(
            root_signature,
            Arc::new(Vec::new()),
            Arc::new(Vec::new()),
            Vec::new(),
            None,
            DepthState::default(),
            RasterState::default(),
            1,
            None,
            None,
            None,
            owned_root_signature,
        );
        t.flight = SingleFlightMap::from_ready(std::iter::once(((), owned_pipeline)).collect());
        t
    }

    pub(crate) fn set_registry_guard(&mut self, guard: MeshPsoRegistryGuard) {
        self.registry_guard = Some(guard);
    }

    /// Intern this fully built candidate in `registry`: returns the live canonical template for
    /// its key (this candidate is discarded) or registers it. The `bool` is `true` on a miss.
    #[cfg(test)]
    pub(crate) fn intern(
        self,
        registry: &CanonicalRegistry<MeshPsoCanonicalKey, Self>,
    ) -> (Arc<Self>, bool) {
        self.intern_with_usage(registry, None)
    }

    /// [`Self::intern`], additionally attaching a persistent usage identity to a newly
    /// registered canonical template when a journal is supplied and the base root signature
    /// carries a content digest.
    #[cfg(test)]
    pub(crate) fn intern_with_usage(
        self,
        registry: &CanonicalRegistry<MeshPsoCanonicalKey, Self>,
        journal: Option<&Arc<crate::pipeline_usage::PipelineUsageJournal>>,
    ) -> (Arc<Self>, bool) {
        self.intern_with_telemetry(registry, journal, None, None)
    }

    pub(crate) fn intern_with_telemetry(
        self,
        registry: &CanonicalRegistry<MeshPsoCanonicalKey, Self>,
        journal: Option<&Arc<crate::pipeline_usage::PipelineUsageJournal>>,
        lead_time: Option<&Arc<PsoLeadTimeTracker>>,
        heavy_gate: Option<&Arc<HeavyCompileGate>>,
    ) -> (Arc<Self>, bool) {
        let key = MeshPsoCanonicalKey::from_template(&self);
        let usage_key = journal.map(|_| key.clone());
        let journal = journal.cloned();
        let lead_time = lead_time.cloned();
        let heavy_gate = heavy_gate.cloned();
        let fallback_digest = key.ms_raw_digest;
        registry.intern(key, self, move |t, guard| {
            t.set_registry_guard(guard);
            let mut key_digest = fallback_digest;
            if let (Some(journal), Some(usage_key), Some(rs)) =
                (journal, usage_key, t.root_signature_content_digest())
            {
                key_digest = usage_key.usage_digest(&rs);
                t.usage = Some(UsageTracker::new(&journal, key_digest, UsageStage::Mesh));
            }
            if let (Some(tracker), Some(gate)) = (lead_time, heavy_gate) {
                let meta =
                    tracker.register_created(LeadTimeStage::Mesh, key_digest, t.raw_bytecode_bytes);
                t.telemetry = Some(TemplateTelemetry {
                    tracker,
                    meta,
                    heavy_gate: gate,
                });
            }
        })
    }

    pub(crate) fn usage_tracker(&self) -> Option<&UsageTracker> {
        self.usage.as_ref()
    }

    /// Content digest of the root signature owner supplied at construction (the base root
    /// signature for pending templates), when it carries one.
    #[must_use]
    pub(crate) fn root_signature_content_digest(&self) -> Option<[u8; 32]> {
        self.owned_root_signature
            .as_ref()
            .and_then(|owner| owner.content_digest())
    }

    fn note_usage(&self, kind: MaterializeKind, role: FlightRole) {
        if let Some(tracker) = self.usage.as_ref() {
            note_usage_event(tracker, 0, kind, role);
        }
    }

    /// Whether translation has not run yet (nothing resolved and no latched failure).
    #[must_use]
    pub fn is_translation_pending(&self) -> bool {
        self.resolve_flight.len() == 0 && self.resolve_flight.failed(&()).is_none()
    }

    /// The resolved translation state, if translation already succeeded (never triggers one).
    #[must_use]
    pub fn resolved(&self) -> Option<Arc<ResolvedMesh>> {
        self.resolve_flight.get(&())
    }

    /// SPIR-V-derived BDA/PSB guard flags of the translated modules, when this template
    /// translated its own shaders. `None` before translation and for templates wrapping
    /// caller-supplied words or pre-created host pipelines (the COM object carries those).
    #[must_use]
    pub fn resolved_meta(&self) -> Option<GraphicsSpirvMeta> {
        self.resolved().and_then(|r| r.meta)
    }

    /// Whether any stage of this resolved mesh pipeline may read a `ResourceHeap`/`SamplerHeap`
    /// push-constant member. `None` before translation and for born-resolved templates.
    #[must_use]
    pub fn resolved_uses_directly_indexed_heap(&self) -> Option<bool> {
        self.resolved().and_then(|r| r.uses_directly_indexed_heap)
    }

    /// Verified `#934`/`#935` VA-table metadata of the translated mesh stage, when this template
    /// translated its own shaders. `None` before translation and for templates wrapping
    /// caller-supplied words or pre-created host pipelines (the COM object carries those).
    #[must_use]
    pub fn resolved_va_table_meta(&self) -> Option<crate::pipeline::MeshVaTableMeta> {
        self.resolved().and_then(|r| r.va_table_meta)
    }

    /// Compiled mesh-shader SPIR-V words, once resolved. Decompressed if already released.
    #[must_use]
    pub fn ms_words(&self) -> Option<Arc<Vec<u32>>> {
        self.resolved().and_then(|r| r.ms_words.words().ok())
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

    /// Whether the host pipeline has been materialized.
    #[must_use]
    pub fn is_materialized(&self) -> bool {
        self.flight.len() > 0
    }

    /// The materialized host pipeline id, if any (never triggers a compile).
    #[must_use]
    pub fn materialized_id(&self) -> Option<GraphicsPipelineId> {
        self.flight.get(&()).map(|owned| owned.id())
    }

    /// Whether frame-inspector metadata is still waiting for the first materialization.
    #[cfg(test)]
    pub(crate) fn inspect_meta_pending(&self) -> bool {
        self.inspect_meta
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .is_some()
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

    /// Mark this canonical template as bound at least once (only the first call feeds the
    /// `pso_bound_unique_mesh` counter).
    pub fn note_bound(&self) {
        if !self.bound.swap(true, Ordering::Relaxed) {
            crate::trace::record_pso_bound_unique(PsoStageKind::Mesh);
        }
    }

    /// Resolve (translate) this template single-flight.
    ///
    /// The leader runs the shared translate + budget + inline-sampler augmentation + metadata
    /// sequence ([`translate_mesh`]) with no lock held. Deterministic failures (shader bridge
    /// errors, SPIR-V budget exceeded) latch in the flight map and replay in O(1); transient
    /// host failures (for example an augmented root-signature `OutOfMemory`) stay retryable
    /// without re-reading anything but the retained bytecode.
    pub(crate) fn resolve(
        &self,
        kind: MaterializeKind,
    ) -> GpuResult<(Arc<ResolvedMesh>, FlightRole)> {
        if let Some(err) = self.resolve_flight.failed(&()) {
            return Err(err);
        }
        self.resolve_flight.get_or_materialize((), || {
            // Born-resolved templates are pre-seeded; a pending template has inputs until its
            // translation succeeded or latched a deterministic failure.
            let pending = self
                .pending
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            let Some(pending) = pending else {
                return Err(GpuError::InvalidHandle);
            };
            let result = translate_mesh(
                &pending,
                self.base_root_signature,
                self.owned_root_signature.as_ref(),
                self.max_spirv_words,
                self.ordinal,
            )
            .map(Arc::new)
            .inspect_err(|err| {
                note_fresh_deferred_failure(kind, PsoTraceStage::Mesh, err);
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

    /// Resolve or lazily create the host pipeline id, owning any new pipeline through
    /// `self.owned_root_signature`'s host/reaper. Callers without an attached root-signature
    /// owner (standalone lists or unit tests) should use [`Self::get_or_create_owned`].
    pub fn get_or_create(&self, host: &dyn HostGpu) -> GpuResult<GraphicsPipelineId> {
        if let Some(owned) = self.flight.get(&()) {
            self.note_usage(MaterializeKind::Demand, FlightRole::Hit);
            return Ok(owned.id());
        }
        let Some(rs_owner) = self.owned_root_signature.as_ref() else {
            return Err(GpuError::InvalidHandle);
        };
        self.materialize(
            host,
            rs_owner.host(),
            rs_owner.reaper(),
            MaterializeKind::Demand,
        )
        .map(|(owned, _)| owned.id())
    }

    /// Resolve or lazily create an owning [`OwnedGraphicsPipeline`] (demand materialization).
    pub fn get_or_create_owned(
        &self,
        host: &Arc<dyn HostGpu>,
        reaper: &Arc<DeferredHostHandleReaper>,
    ) -> GpuResult<Arc<OwnedGraphicsPipeline>> {
        self.materialize_owned(host, reaper, MaterializeKind::Demand)
            .map(|(owned, _)| owned)
    }

    /// Shared body of the demand, eager and prewarm entry points.
    pub(crate) fn materialize_owned(
        &self,
        host: &Arc<dyn HostGpu>,
        reaper: &Arc<DeferredHostHandleReaper>,
        kind: MaterializeKind,
    ) -> GpuResult<(Arc<OwnedGraphicsPipeline>, FlightRole)> {
        self.materialize(host.as_ref(), host, reaper, kind)
    }

    /// Materialize through the single-flight cache; no lock is held across the translation or
    /// the host create. `fallback_host` / `fallback_reaper` own the new pipeline only when no
    /// root-signature owner exists.
    ///
    /// Translation runs first, inside the same demand-stall measurement, so a deferred
    /// template's first bind records an honest stall that includes translation.
    fn materialize(
        &self,
        host: &dyn HostGpu,
        fallback_host: &Arc<dyn HostGpu>,
        fallback_reaper: &Arc<DeferredHostHandleReaper>,
        kind: MaterializeKind,
    ) -> GpuResult<(Arc<OwnedGraphicsPipeline>, FlightRole)> {
        // A latched deterministic failure replays in O(1): no stall sample, counter or trace.
        if let Some(err) = self.flight.failed(&()) {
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
        let result = self.flight.get_or_materialize_with_block_hook(
            (),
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
                let (id, host_create_us) = self
                    .create_host_pipeline_timed(host, &resolved, kind)
                    .inspect_err(|err| {
                    note_fresh_deferred_failure(kind, PsoTraceStage::Mesh, err);
                })?;
                if let Some(t) = self.telemetry.as_ref() {
                    let words = u32::try_from(
                        resolved
                            .ms_words
                            .word_count()
                            .saturating_add(resolved.ps_words.word_count()),
                    )
                    .unwrap_or(u32::MAX);
                    t.meta.record_compiled(
                        words,
                        resolved.translate_us,
                        host_create_us,
                        kind.to_lead_time_kind(),
                    );
                }
                let meta = self
                    .inspect_meta
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .take();
                if let Some(meta) = meta {
                    crate::frame_inspect::register_graphics_pso_if_enabled(owner_host, id, meta);
                }
                // A prewarmed pipeline is marked before it is published, so that a bind that
                // finds it ready counts it as prewarmed.
                if kind == MaterializeKind::Prewarm {
                    self.note_usage(kind, FlightRole::Led);
                }
                Ok(Arc::new(OwnedGraphicsPipeline::new(
                    Arc::clone(owner_host),
                    id,
                    Arc::clone(owner_reaper),
                )))
            },
        );
        record_demand_stall(kind, started, &result);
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
                    self.note_usage(kind, *role);
                }
                if kind == MaterializeKind::Demand
                    && *role != FlightRole::Hit
                    && let Some(t) = self.telemetry.as_ref()
                {
                    let (_, translate_us, driver_us, _) = t.meta.compiled_info();
                    if is_slow_compile_us(translate_us, driver_us)
                        && let Some(usage) = self.usage.as_ref()
                    {
                        usage.notify_urgent_flush();
                    }
                }
                // The waiters are already awake; only the leader pays for the release.
                if *role == FlightRole::Led
                    && let Some(resolved) = self.resolved()
                {
                    resolved.ms_words.release();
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

    /// Create the host pipeline (never called with any lock held), returning `(id, host_create_us)`.
    fn create_host_pipeline_timed(
        &self,
        host: &dyn HostGpu,
        resolved: &ResolvedMesh,
        kind: MaterializeKind,
    ) -> GpuResult<(GraphicsPipelineId, u64)> {
        let ms_words = resolved.ms_words.words()?;
        let ps_words = resolved.ps_words.words()?;
        let desc = MeshPipelineDesc {
            root_signature: resolved.root_signature,
            task: None,
            mesh: ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(&ms_words), "main"),
            fragment: ShaderDesc::new(ShaderStage::Fragment, ShaderCode::Spirv(&ps_words), "main"),
            render_targets: &self.render_targets,
            depth_format: self.depth_format,
            depth: self.depth,
            raster: self.raster,
            sample_count: self.sample_count,
        };
        create_host_mesh_pipeline_timed(
            host,
            &desc,
            resolved.ms_subgroup_size,
            resolved.ps_subgroup_size,
            kind,
            resolved.translate_us,
        )
    }
}

// ---------------------------------------------------------------------------------------------
// Compute
// ---------------------------------------------------------------------------------------------

/// Everything that determines the host pipeline a compute template can materialize, expressed
/// **pre-translation** (#783 Option A): the base (guest-visible) root signature identity, the
/// BLAKE3 digest of the raw guest shader bytecode (the same digest family `ShaderCache` keys on)
/// and the SPIR-V word budget the translation is checked against.
///
/// The budget is part of the in-session canonical key so a template that latched a
/// budget-exceeded failure is never shared with a create that runs under a larger budget. It is
/// deliberately **not** part of the cross-session [`usage_digest`](Self::usage_digest): raising
/// `NYXIA_MAX_SPIRV_WORDS` must not orphan the persisted usage history. Translated state (SPIR-V
/// digest, subgroup size, augmented root signature) is a function of these inputs and lives in
/// the resolved template state instead.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ComputePsoCanonicalKey {
    root_signature: RootSignatureId,
    cs_raw_digest: [u8; 32],
    max_spirv_words: usize,
}

impl ComputePsoCanonicalKey {
    /// Key for a raw guest shader that has not been translated (or even copied) yet.
    #[must_use]
    pub(crate) fn new(
        root_signature: RootSignatureId,
        cs_raw_digest: [u8; 32],
        max_spirv_words: usize,
    ) -> Self {
        Self {
            root_signature,
            cs_raw_digest,
            max_spirv_words,
        }
    }

    /// Build the canonical key for a fully constructed (not yet shared) template.
    #[must_use]
    pub(crate) fn from_template(t: &ComputePipelineTemplate) -> Self {
        Self {
            root_signature: t.base_root_signature,
            cs_raw_digest: t.cs_raw_digest,
            max_spirv_words: t.max_spirv_words,
        }
    }

    /// Cross-session-stable usage digest: every field except the session-local
    /// `RootSignatureId` handle (replaced by the base root signature's content digest) and the
    /// session-configurable SPIR-V word budget.
    #[must_use]
    pub(crate) fn usage_digest(&self, rs_content_digest: &[u8; 32]) -> [u8; 32] {
        let Self {
            root_signature: _,
            cs_raw_digest,
            max_spirv_words: _,
        } = self;
        let mut b = UsageDigestBuilder::new(UsageStage::Compute);
        b.field("root_signature", rs_content_digest)
            .field("cs_raw", cs_raw_digest);
        b.finish()
    }
}

/// Registry drop guard stored inside a canonically registered [`ComputePipelineTemplate`].
pub(crate) type ComputePsoRegistryGuard =
    RegistryGuard<ComputePsoCanonicalKey, ComputePipelineTemplate>;

/// Deferred compute pipeline state.
///
/// A template is created either *pending* (raw guest bytecode retained, nothing translated yet;
/// Xbox-origin default) or *born resolved* (translated words supplied, or an already created host
/// pipeline wrapped). Translation resolves single-flight through `Self::resolve`, the host
/// pipeline materializes single-flight through `Self::materialize_owned`, and the latter
/// resolves first, so translation (including its latched deterministic failures) always completes
/// before anything can bind.
///
/// Field declaration order guarantees `flight` drops (retiring the host `ComputePipelineId`)
/// before `resolve_flight` (retiring an augmented effective host `RootSignatureId`) and before
/// the base `owned_root_signature`.
pub struct ComputePipelineTemplate {
    /// Unique monotonic identity for `pipeline_wait` job/stale keying (never reused after drop).
    id: u64,
    /// Per-template single-flight cache holding the materialized host pipeline (key `()`).
    flight: SingleFlightMap<(), Arc<OwnedComputePipeline>>,
    /// Single-flight translation result: effective root signature, SPIR-V words and metadata.
    resolve_flight: SingleFlightMap<(), Arc<ResolvedCompute>>,
    /// Pending translation inputs (the owned raw guest bytecode); `None` for born-resolved
    /// templates and released once translation succeeded or latched a deterministic failure.
    pending: Mutex<Option<Arc<PendingComputeTranslation>>>,
    /// Base (guest-visible, pre-augmentation) root signature; first half of the canonical key.
    base_root_signature: RootSignatureId,
    /// BLAKE3 digest of the raw guest shader bytecode (born-resolved templates use the digest of
    /// their SPIR-V words as a stand-in identity).
    cs_raw_digest: [u8; 32],
    /// SPIR-V word budget the translation is checked against (`0` = unlimited).
    max_spirv_words: usize,
    /// Frame-inspector PSO ordinal registered when the host pipeline materializes.
    inspect_ordinal: Option<u64>,
    /// Set on the first bind of this canonical template (feeds `pso_bound_unique_compute`).
    bound: AtomicBool,
    /// Removes this template's canonical-registry entry when the template drops.
    registry_guard: Option<ComputePsoRegistryGuard>,
    /// Persistent usage-history identity (canonical templates created with a journal attached).
    usage: Option<UsageTracker>,
    /// Total raw guest stage bytecode bytes known before translation.
    raw_bytecode_bytes: u32,
    /// Lead-time and heavy-compile-gate handles (attached on canonical registration).
    telemetry: Option<TemplateTelemetry>,
    /// Owner supplied at construction: the base root signature for a pending template, the
    /// effective one for a born-resolved template. Dropping strictly after `flight`.
    pub owned_root_signature: Option<Arc<OwnedRootSignature>>,
}

impl ComputePipelineTemplate {
    /// Unique monotonic identity for this template (never reused after drop).
    #[must_use]
    pub(crate) const fn id(&self) -> u64 {
        self.id
    }

    /// Whether the pipeline is there or cannot be made: asking for it then compiles nothing.
    pub(crate) fn is_settled(&self) -> bool {
        self.flight.get(&()).is_some()
            || self.flight.failed(&()).is_some()
            || self.resolve_flight.failed(&()).is_some()
    }

    /// Bytes of guest bytecode, and the digest that names the pipeline in the log.
    pub(crate) fn size_and_digest(&self) -> (u32, [u8; 32]) {
        (self.raw_bytecode_bytes, self.cs_raw_digest)
    }

    /// Create an unmaterialized, born-resolved template from post-translation host-creation
    /// inputs (synthetic callers and tests; the guest `Create*` path uses
    /// `Self::new_pending`).
    #[must_use]
    pub(crate) fn new(
        root_signature: RootSignatureId,
        cs_words: Arc<Vec<u32>>,
        cs_subgroup_size: Option<u32>,
        inspect_ordinal: Option<u64>,
        owned_root_signature: Option<Arc<OwnedRootSignature>>,
    ) -> Self {
        Self::new_inner(
            root_signature,
            cs_words,
            cs_subgroup_size,
            inspect_ordinal,
            owned_root_signature,
            None,
        )
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn new_with_meta(
        root_signature: RootSignatureId,
        cs_words: Arc<Vec<u32>>,
        meta: ComputeSpirvMeta,
    ) -> Self {
        Self::new_inner(root_signature, cs_words, None, None, None, Some(meta))
    }

    #[must_use]
    fn new_inner(
        root_signature: RootSignatureId,
        cs_words: Arc<Vec<u32>>,
        cs_subgroup_size: Option<u32>,
        inspect_ordinal: Option<u64>,
        owned_root_signature: Option<Arc<OwnedRootSignature>>,
        meta: Option<ComputeSpirvMeta>,
    ) -> Self {
        let cs_raw_digest = spirv_digest(&cs_words);
        let resolved = Arc::new(ResolvedCompute {
            root_signature,
            owned_root_signature: owned_root_signature.clone(),
            cs_words: SpirvModule::pinned(cs_words),
            cs_subgroup_size,
            meta,
            uses_directly_indexed_heap: None,
            mutating_root_const_va_pairs: None,
            mutating_root_const_shifted_vas: None,
            mutating_indirect_va_descs: None,
            cache_hit: false,
            translate_us: 0,
        });
        Self {
            id: crate::pipeline_wait::next_template_id(),
            flight: SingleFlightMap::new(),
            resolve_flight: SingleFlightMap::from_ready(std::iter::once(((), resolved)).collect()),
            pending: Mutex::new(None),
            base_root_signature: root_signature,
            cs_raw_digest,
            max_spirv_words: 0,
            inspect_ordinal,
            bound: AtomicBool::new(false),
            registry_guard: None,
            usage: None,
            raw_bytecode_bytes: 0,
            telemetry: None,
            owned_root_signature,
        }
    }

    /// Create a *pending* template: the raw guest bytecode is retained and nothing is translated
    /// until `Self::resolve` runs (at first demand bind, on a prewarm worker, or immediately
    /// when translation is eager).
    #[must_use]
    pub(crate) fn new_pending(
        base_root_signature: RootSignatureId,
        base_owner: Option<Arc<OwnedRootSignature>>,
        pending: PendingComputeTranslation,
        cs_raw_digest: [u8; 32],
        max_spirv_words: usize,
        inspect_ordinal: Option<u64>,
    ) -> Self {
        debug_assert_eq!(cs_raw_digest, raw_bytecode_digest(&pending.raw_bytecode));
        let raw_bytecode_bytes = u32::try_from(pending.raw_bytecode.len()).unwrap_or(u32::MAX);
        Self {
            id: crate::pipeline_wait::next_template_id(),
            flight: SingleFlightMap::new(),
            resolve_flight: SingleFlightMap::new(),
            pending: Mutex::new(Some(Arc::new(pending))),
            base_root_signature,
            cs_raw_digest,
            max_spirv_words,
            inspect_ordinal,
            bound: AtomicBool::new(false),
            registry_guard: None,
            usage: None,
            raw_bytecode_bytes,
            telemetry: None,
            owned_root_signature: base_owner,
        }
    }

    #[must_use]
    pub(crate) fn raw_bytecode_bytes(&self) -> u32 {
        self.raw_bytecode_bytes
    }

    #[cfg(test)]
    pub(crate) fn with_telemetry(mut self, telemetry: TemplateTelemetry) -> Self {
        self.raw_bytecode_bytes = telemetry.meta.raw_bytecode_bytes();
        self.telemetry = Some(telemetry);
        self
    }

    /// Wrap an already created host compute pipeline. The template is born materialized and
    /// never creates another host pipeline.
    #[must_use]
    pub fn from_materialized(
        owned_pipeline: Arc<OwnedComputePipeline>,
        owned_root_signature: Option<Arc<OwnedRootSignature>>,
    ) -> Self {
        let t = Self::new(
            RootSignatureId::new(0, 0),
            Arc::new(Vec::new()),
            None,
            None,
            owned_root_signature,
        );
        Self {
            flight: SingleFlightMap::from_ready(std::iter::once(((), owned_pipeline)).collect()),
            ..t
        }
    }

    pub(crate) fn set_registry_guard(&mut self, guard: ComputePsoRegistryGuard) {
        self.registry_guard = Some(guard);
    }

    /// Intern this fully built candidate in `registry`: returns the live canonical template for
    /// its key (this candidate is discarded) or registers it. The `bool` is `true` on a miss.
    #[cfg(test)]
    pub(crate) fn intern(
        self,
        registry: &CanonicalRegistry<ComputePsoCanonicalKey, Self>,
    ) -> (Arc<Self>, bool) {
        self.intern_with_usage(registry, None)
    }

    /// [`Self::intern`], additionally attaching a persistent usage identity to a newly
    /// registered canonical template when a journal is supplied and the base root signature
    /// carries a content digest.
    #[cfg(test)]
    pub(crate) fn intern_with_usage(
        self,
        registry: &CanonicalRegistry<ComputePsoCanonicalKey, Self>,
        journal: Option<&Arc<crate::pipeline_usage::PipelineUsageJournal>>,
    ) -> (Arc<Self>, bool) {
        self.intern_with_telemetry(registry, journal, None, None)
    }

    pub(crate) fn intern_with_telemetry(
        self,
        registry: &CanonicalRegistry<ComputePsoCanonicalKey, Self>,
        journal: Option<&Arc<crate::pipeline_usage::PipelineUsageJournal>>,
        lead_time: Option<&Arc<PsoLeadTimeTracker>>,
        heavy_gate: Option<&Arc<HeavyCompileGate>>,
    ) -> (Arc<Self>, bool) {
        let key = ComputePsoCanonicalKey::from_template(&self);
        let usage_key = journal.map(|_| key.clone());
        let journal = journal.cloned();
        let lead_time = lead_time.cloned();
        let heavy_gate = heavy_gate.cloned();
        let fallback_digest = key.cs_raw_digest;
        registry.intern(key, self, move |t, guard| {
            t.set_registry_guard(guard);
            let mut key_digest = fallback_digest;
            if let (Some(journal), Some(usage_key), Some(rs)) =
                (journal, usage_key, t.root_signature_content_digest())
            {
                key_digest = usage_key.usage_digest(&rs);
                t.usage = Some(UsageTracker::new(&journal, key_digest, UsageStage::Compute));
            }
            if let (Some(tracker), Some(gate)) = (lead_time, heavy_gate) {
                let meta = tracker.register_created(
                    LeadTimeStage::Compute,
                    key_digest,
                    t.raw_bytecode_bytes,
                );
                t.telemetry = Some(TemplateTelemetry {
                    tracker,
                    meta,
                    heavy_gate: gate,
                });
            }
        })
    }

    pub(crate) fn usage_tracker(&self) -> Option<&UsageTracker> {
        self.usage.as_ref()
    }

    /// Content digest of the root signature owner supplied at construction (the base root
    /// signature for pending templates), when it carries one.
    #[must_use]
    pub(crate) fn root_signature_content_digest(&self) -> Option<[u8; 32]> {
        self.owned_root_signature
            .as_ref()
            .and_then(|owner| owner.content_digest())
    }

    fn note_usage(&self, kind: MaterializeKind, role: FlightRole) {
        if let Some(tracker) = self.usage.as_ref() {
            note_usage_event(tracker, 0, kind, role);
        }
    }

    /// Whether translation has not run yet (nothing resolved and no latched failure).
    #[must_use]
    pub fn is_translation_pending(&self) -> bool {
        self.resolve_flight.len() == 0 && self.resolve_flight.failed(&()).is_none()
    }

    /// The resolved translation state, if translation already succeeded (never triggers one).
    #[must_use]
    pub fn resolved(&self) -> Option<Arc<ResolvedCompute>> {
        self.resolve_flight.get(&())
    }

    /// SPIR-V metadata derived from the translated module (workgroup size, BDA/PSB guard flags),
    /// when this template translated its own shader. `None` before translation and for
    /// templates wrapping pre-created host pipelines (the COM object carries those).
    #[must_use]
    pub fn resolved_meta(&self) -> Option<ComputeSpirvMeta> {
        self.resolved().and_then(|r| r.meta)
    }

    /// Whether this resolved compute pipeline may read a `ResourceHeap`/`SamplerHeap`
    /// push-constant member. `None` before translation and for born-resolved templates.
    #[must_use]
    pub fn resolved_uses_directly_indexed_heap(&self) -> Option<bool> {
        self.resolved().and_then(|r| r.uses_directly_indexed_heap)
    }

    /// SPIR-V-proven mutating root-constant VA pairs derived from the translated compute module
    /// (`#1058`), when this template translated its own shader.
    #[must_use]
    pub(crate) fn resolved_mutating_root_const_va_pairs(
        &self,
    ) -> Option<Arc<[crate::pipeline::RootConstVaPair]>> {
        self.resolved()
            .and_then(|r| r.mutating_root_const_va_pairs.clone())
    }

    /// SPIR-V-proven mutating single-dword shifted 40-bit root-constant VAs derived from the
    /// translated compute module (`#1135`), when this template translated its own shader.
    #[must_use]
    pub(crate) fn resolved_mutating_root_const_shifted_vas(
        &self,
    ) -> Option<Arc<[crate::pipeline::RootConstShiftedVa]>> {
        self.resolved()
            .and_then(|r| r.mutating_root_const_shifted_vas.clone())
    }

    /// SPIR-V-proven mutating indirect-VA root-descriptor task buffers derived from the translated
    /// compute module (`#1060`), when this template translated its own shader.
    #[must_use]
    pub(crate) fn resolved_mutating_indirect_va_descs(
        &self,
    ) -> Option<Arc<[crate::pipeline::IndirectVaRootDesc]>> {
        self.resolved()
            .and_then(|r| r.mutating_indirect_va_descs.clone())
    }

    /// BLAKE3 digest of the raw guest compute shader bytecode (or SPIR-V words for born-resolved
    /// templates). Deterministic across runs for RT PSO allow/deny filtering and timestamp reports.
    #[must_use]
    pub fn shader_digest(&self) -> [u8; 32] {
        self.cs_raw_digest
    }

    /// Compiled SPIR-V words, once resolved. Decompressed if already released.
    #[must_use]
    pub fn cs_words(&self) -> Option<Arc<Vec<u32>>> {
        self.resolved().and_then(|r| r.cs_words.words().ok())
    }

    /// Owner of the effective root signature (augmented or base), once resolved.
    #[must_use]
    pub(crate) fn effective_root_signature_owner(&self) -> Option<Arc<OwnedRootSignature>> {
        self.resolved()
            .and_then(|r| r.owned_root_signature.clone())
            .or_else(|| self.owned_root_signature.clone())
    }

    /// Whether the host pipeline has been materialized.
    #[must_use]
    pub fn is_materialized(&self) -> bool {
        self.flight.len() > 0
    }

    /// The materialized host pipeline, if any (never triggers a compile).
    #[must_use]
    pub fn materialized(&self) -> Option<Arc<OwnedComputePipeline>> {
        self.flight.get(&())
    }

    /// The materialized host pipeline id, if any (never triggers a compile).
    #[must_use]
    pub fn materialized_id(&self) -> Option<ComputePipelineId> {
        self.flight.get(&()).map(|owned| owned.id())
    }

    /// Mark this canonical template as bound at least once (only the first call feeds the
    /// `pso_bound_unique_compute` counter).
    pub fn note_bound(&self) {
        if !self.bound.swap(true, Ordering::Relaxed) {
            crate::trace::record_pso_bound_unique(PsoStageKind::Compute);
        }
    }

    /// Resolve (translate) this template single-flight.
    ///
    /// The leader runs the shared translate + budget + inline-sampler augmentation + metadata
    /// sequence ([`translate_compute`]) with no lock held. Deterministic failures (shader bridge
    /// errors, SPIR-V budget exceeded) latch in the flight map and replay in O(1); transient
    /// host failures (for example an augmented root-signature `OutOfMemory`) stay retryable.
    pub(crate) fn resolve(
        &self,
        kind: MaterializeKind,
    ) -> GpuResult<(Arc<ResolvedCompute>, FlightRole)> {
        if let Some(err) = self.resolve_flight.failed(&()) {
            return Err(err);
        }
        self.resolve_flight.get_or_materialize((), || {
            // Born-resolved templates are pre-seeded; a pending template has inputs until its
            // translation succeeded or latched a deterministic failure.
            let pending = self
                .pending
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            let Some(pending) = pending else {
                return Err(GpuError::InvalidHandle);
            };
            let result = translate_compute(
                &pending,
                self.base_root_signature,
                self.owned_root_signature.as_ref(),
                self.max_spirv_words,
                self.inspect_ordinal,
            )
            .map(Arc::new)
            .inspect_err(|err| {
                note_fresh_deferred_failure(kind, PsoTraceStage::Compute, err);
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

    /// Resolve or lazily create an owning [`OwnedComputePipeline`] (demand materialization).
    pub fn get_or_create_owned(
        &self,
        host: &Arc<dyn HostGpu>,
        reaper: &Arc<DeferredHostHandleReaper>,
    ) -> GpuResult<Arc<OwnedComputePipeline>> {
        self.materialize_owned(host, reaper, MaterializeKind::Demand)
            .map(|(owned, _)| owned)
    }

    /// Shared body of the demand, eager and prewarm entry points.
    ///
    /// Translation runs first, inside the same demand-stall measurement, so a deferred template's
    /// first bind records an honest stall that includes translation.
    pub(crate) fn materialize_owned(
        &self,
        host: &Arc<dyn HostGpu>,
        reaper: &Arc<DeferredHostHandleReaper>,
        kind: MaterializeKind,
    ) -> GpuResult<(Arc<OwnedComputePipeline>, FlightRole)> {
        // A latched deterministic failure replays in O(1): no stall sample, counter or trace.
        if let Some(err) = self.flight.failed(&()) {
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
        let result = self.flight.get_or_materialize_with_block_hook(
            (),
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
                    None => (host, reaper),
                };
                let (id, host_create_us) = self
                    .create_host_pipeline_timed(host.as_ref(), &resolved, kind)
                    .inspect_err(|err| {
                        note_fresh_deferred_failure(kind, PsoTraceStage::Compute, err);
                    })?;
                if let Some(t) = self.telemetry.as_ref() {
                    let words = u32::try_from(resolved.cs_words.word_count()).unwrap_or(u32::MAX);
                    t.meta.record_compiled(
                        words,
                        resolved.translate_us,
                        host_create_us,
                        kind.to_lead_time_kind(),
                    );
                }
                crate::frame_inspect::register_compute_pso_if_enabled(
                    owner_host,
                    id,
                    self.inspect_ordinal,
                );
                // A prewarmed pipeline is marked before it is published, so that a bind that
                // finds it ready counts it as prewarmed.
                if kind == MaterializeKind::Prewarm {
                    self.note_usage(kind, FlightRole::Led);
                }
                Ok(Arc::new(OwnedComputePipeline::new(
                    Arc::clone(owner_host),
                    id,
                    Arc::clone(owner_reaper),
                )))
            },
        );
        record_demand_stall(kind, started, &result);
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
                    self.note_usage(kind, *role);
                }
                if kind == MaterializeKind::Demand
                    && *role != FlightRole::Hit
                    && let Some(t) = self.telemetry.as_ref()
                {
                    let (_, translate_us, driver_us, _) = t.meta.compiled_info();
                    if is_slow_compile_us(translate_us, driver_us)
                        && let Some(usage) = self.usage.as_ref()
                    {
                        usage.notify_urgent_flush();
                    }
                }
            }
            Err(_) => {
                if let (Some(t), Some(_)) = (self.telemetry.as_ref(), claimed_first_bind) {
                    t.meta.release_first_bind_claim();
                }
            }
        }
        // The waiters are already awake; only the leader pays for the release.
        if matches!(&result, Ok((_, FlightRole::Led)))
            && let Some(resolved) = self.resolved()
        {
            resolved.cs_words.release();
        }
        result
    }

    /// Create the host pipeline (never called with any lock held), returning `(id, host_create_us)`.
    fn create_host_pipeline_timed(
        &self,
        host: &dyn HostGpu,
        resolved: &ResolvedCompute,
        kind: MaterializeKind,
    ) -> GpuResult<(ComputePipelineId, u64)> {
        let trace_kind = kind.to_trace_kind();
        let cs_words = resolved.cs_words.words()?;
        let mut desc = ComputePipelineDesc::new(
            resolved.root_signature,
            ShaderDesc::new(ShaderStage::Compute, ShaderCode::Spirv(&cs_words), "main"),
        );
        if let Some(size) = resolved.cs_subgroup_size {
            desc = desc.with_subgroup_size(size);
        }
        let host_timer = PsoPhaseTimer::host_create_for_kind(PsoStageKind::Compute, trace_kind);
        let wall_started = Instant::now();
        let inflight = HostCreateInflightGuard::new(PsoStageKind::Compute);
        let entry_inflight_total = inflight.entry_inflight_total();
        let entry_inflight_stage = inflight.entry_inflight_stage();
        let result = host.create_compute_pipeline(&desc);
        drop(inflight);
        let host_create_us = u64::try_from(wall_started.elapsed().as_micros()).unwrap_or(u64::MAX);
        host_timer.stop();
        trace_slow_pipeline_if_enabled(
            PsoStageKind::Compute,
            trace_kind,
            cs_words.len(),
            resolved.translate_us,
            host_create_us,
            entry_inflight_total,
            entry_inflight_stage,
        );
        if result.is_ok() {
            crate::trace::record_pso_materialized_for_kind(PsoStageKind::Compute, trace_kind);
        }
        result.map(|id| (id, host_create_us))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    use std::sync::mpsc;
    use std::time::Duration;

    use gantry_host_api::pipeline::RootSignatureDesc;

    use crate::compute_translation::ComputeMaterializerContext;
    use crate::mem_ledger::{BlobLedger, PendingBlobCharge};
    use crate::pipeline::ComputeSpirvMeta;
    use crate::pipeline::{
        PipelineKind, new_compute_pipeline_with_shared_template,
        new_mesh_pipeline_with_shared_template, tests::RecordingPipelineHost,
    };
    use crate::root_sig::NyrsRootSignature;
    use crate::spirv_module::large_spirv;

    const SPIRV_MAGIC: u32 = 0x0723_0203;

    pub(crate) struct Fixture {
        pub(crate) host: Arc<RecordingPipelineHost>,
        pub(crate) host_arc: Arc<dyn HostGpu>,
        pub(crate) reaper: Arc<DeferredHostHandleReaper>,
        pub(crate) rs: RootSignatureId,
        /// Shared owner: dropping the last clone retires (destroys) the host root signature, so
        /// one owner must outlive every template and candidate built from this fixture.
        rs_owner: Arc<OwnedRootSignature>,
    }

    impl Fixture {
        pub(crate) fn new() -> Self {
            let host = Arc::new(RecordingPipelineHost::new());
            let host_arc: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
            let rs = host
                .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
                .expect("root signature");
            let rs_owner = Arc::new(OwnedRootSignature::new_detached(Arc::clone(&host_arc), rs));
            Self {
                host,
                host_arc,
                reaper: Arc::new(DeferredHostHandleReaper::new_detached()),
                rs,
                rs_owner,
            }
        }

        fn rs_owner(&self) -> Arc<OwnedRootSignature> {
            Arc::clone(&self.rs_owner)
        }

        pub(crate) fn mesh(&self, ms_marker: u32) -> MeshPipelineTemplate {
            MeshPipelineTemplate::new(
                self.rs,
                Arc::new(vec![SPIRV_MAGIC, ms_marker]),
                Arc::new(vec![SPIRV_MAGIC, 7]),
                vec![RenderTargetState::new(Format::R8G8B8A8Unorm)],
                None,
                DepthState::default(),
                RasterState::default(),
                1,
                None,
                None,
                Some(PsoInspectMeta {
                    ordinal: Some(3),
                    stage: "mesh",
                    depth_test: None,
                    depth_write: None,
                    blend0_enabled: None,
                    write_mask0: None,
                }),
                Some(self.rs_owner()),
            )
        }

        pub(crate) fn compute(
            &self,
            cs_marker: u32,
            subgroup: Option<u32>,
        ) -> ComputePipelineTemplate {
            ComputePipelineTemplate::new(
                self.rs,
                Arc::new(vec![SPIRV_MAGIC, cs_marker]),
                subgroup,
                Some(11),
                Some(self.rs_owner()),
            )
        }
    }

    /// Hook that blocks the first host create until `release` is called, announcing entry.
    pub(crate) struct Gate {
        inner: Arc<nyxia_os::test_wait::BoundedGate>,
    }

    impl Gate {
        pub(crate) fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: nyxia_os::test_wait::BoundedGate::new(),
            })
        }

        pub(crate) fn wait(&self) {
            let _ = self
                .inner
                .wait_timeout(nyxia_os::test_wait::DEFAULT_TIMEOUT);
        }

        pub(crate) fn release(&self) {
            self.inner.release();
        }

        pub(crate) fn release_guard(&self) -> nyxia_os::test_wait::GateReleaseGuard {
            self.inner.release_guard()
        }
    }

    const THREADS: usize = 8;

    #[test]
    fn mesh_concurrent_demand_and_prewarm_share_one_host_create() {
        let fx = Fixture::new();
        let tmpl = Arc::new(fx.mesh(1));
        let gate = Gate::new();
        let _release = gate.release_guard();
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let entered_tx = Mutex::new(entered_tx);
        let hook_gate = Arc::clone(&gate);
        *fx.host.mesh_create_hook.lock().unwrap() = Some(Arc::new(move || {
            let _ = entered_tx.lock().unwrap().send(());
            hook_gate.wait();
        }));

        let before = crate::trace::snapshot_gpu_execution_milestones();
        let handles: Vec<_> = (0..THREADS)
            .map(|i| {
                let tmpl = Arc::clone(&tmpl);
                let host = Arc::clone(&fx.host_arc);
                let reaper = Arc::clone(&fx.reaper);
                // Alternate demand binds and prewarm jobs: both take the same single-flight path.
                let kind = if i % 2 == 0 {
                    MaterializeKind::Demand
                } else {
                    MaterializeKind::Prewarm
                };
                std::thread::spawn(move || {
                    tmpl.materialize_owned(&host, &reaper, kind)
                        .map(|(owned, role)| (owned.id(), role))
                        .expect("materialize")
                })
            })
            .collect();
        entered_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("leader entered the host create");
        std::thread::sleep(Duration::from_millis(100));
        gate.release();
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();

        assert_eq!(fx.host.mesh_create_count(), 1, "exactly one host create");
        let first = results[0].0;
        assert!(results.iter().all(|(id, _)| *id == first));
        assert_eq!(
            results
                .iter()
                .filter(|(_, role)| *role == FlightRole::Led)
                .count(),
            1,
            "one leader, everyone else waited or hit"
        );
        assert!(tmpl.is_materialized());
        assert_eq!(tmpl.materialized_id(), Some(first));
        let delta = crate::trace::snapshot_gpu_execution_milestones().saturating_sub(before);
        assert!(delta.pso.materialized[1] >= 1);
        assert!(
            delta.pso.demand_compile_count >= 1,
            "demand waiters record a stall"
        );
    }

    #[test]
    fn compute_concurrent_demand_and_prewarm_share_one_host_create() {
        let fx = Fixture::new();
        let tmpl = Arc::new(fx.compute(1, None));
        let gate = Gate::new();
        let _release = gate.release_guard();
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let entered_tx = Mutex::new(entered_tx);
        let hook_gate = Arc::clone(&gate);
        *fx.host.compute_create_hook.lock().unwrap() = Some(Arc::new(move |_marker| {
            let _ = entered_tx.lock().unwrap().send(());
            hook_gate.wait();
        }));

        let handles: Vec<_> = (0..THREADS)
            .map(|i| {
                let tmpl = Arc::clone(&tmpl);
                let host = Arc::clone(&fx.host_arc);
                let reaper = Arc::clone(&fx.reaper);
                let kind = if i % 2 == 0 {
                    MaterializeKind::Demand
                } else {
                    MaterializeKind::Prewarm
                };
                std::thread::spawn(move || {
                    tmpl.materialize_owned(&host, &reaper, kind)
                        .map(|(owned, role)| (owned.id(), role))
                        .expect("materialize")
                })
            })
            .collect();
        entered_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("leader entered the host create");
        std::thread::sleep(Duration::from_millis(100));
        gate.release();
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();

        assert_eq!(
            fx.host.compute_create_markers(),
            vec![1],
            "exactly one host create"
        );
        let first = results[0].0;
        assert!(results.iter().all(|(id, _)| *id == first));
        assert_eq!(
            results
                .iter()
                .filter(|(_, role)| *role == FlightRole::Led)
                .count(),
            1
        );
        assert_eq!(tmpl.materialized_id(), Some(first));
    }

    #[test]
    fn mesh_failure_is_not_cached_and_retries() {
        let fx = Fixture::new();
        let tmpl = fx.mesh(1);
        fx.host.fail_mesh.store(true, Ordering::SeqCst);
        assert_eq!(
            tmpl.get_or_create(&*fx.host_arc),
            Err(GpuError::OutOfMemory)
        );
        assert!(!tmpl.is_materialized());
        assert!(
            tmpl.inspect_meta_pending(),
            "inspector metadata is only consumed by a successful materialization"
        );

        fx.host.fail_mesh.store(false, Ordering::SeqCst);
        let id = tmpl.get_or_create(&*fx.host_arc).expect("retry succeeds");
        assert_eq!(tmpl.get_or_create(&*fx.host_arc), Ok(id));
        assert_eq!(fx.host.mesh_create_count(), 2, "failed attempt + one retry");
        assert!(
            !tmpl.inspect_meta_pending(),
            "consumed at first materialization"
        );
    }

    #[test]
    fn compute_failure_is_not_cached_and_retries() {
        let fx = Fixture::new();
        let tmpl = fx.compute(1, None);
        fx.host.fail_compute.store(true, Ordering::SeqCst);
        assert!(tmpl.get_or_create_owned(&fx.host_arc, &fx.reaper).is_err());
        assert!(!tmpl.is_materialized());

        fx.host.fail_compute.store(false, Ordering::SeqCst);
        let owned = tmpl
            .get_or_create_owned(&fx.host_arc, &fx.reaper)
            .expect("retry succeeds");
        let again = tmpl
            .get_or_create_owned(&fx.host_arc, &fx.reaper)
            .expect("hit");
        assert!(Arc::ptr_eq(&owned, &again));
        assert_eq!(fx.host.compute_create_markers().len(), 2);
    }

    #[test]
    fn mesh_without_owned_root_signature_needs_explicit_owner() {
        let fx = Fixture::new();
        let mut tmpl = fx.mesh(1);
        tmpl.owned_root_signature = None;
        assert_eq!(
            tmpl.get_or_create(&*fx.host_arc),
            Err(GpuError::InvalidHandle),
            "no owner to retire the handle into"
        );
        assert_eq!(fx.host.mesh_create_count(), 0);
        tmpl.get_or_create_owned(&fx.host_arc, &fx.reaper)
            .expect("explicit host and reaper");
        assert_eq!(fx.host.mesh_create_count(), 1);
    }

    #[test]
    fn bound_unique_counts_each_template_once() {
        let fx = Fixture::new();
        let mesh = fx.mesh(1);
        let compute = fx.compute(1, None);
        mesh.note_bound();
        compute.note_bound();
        let before = crate::trace::snapshot_gpu_execution_milestones();
        for _ in 0..3 {
            mesh.note_bound();
            compute.note_bound();
        }
        // Parallel tests may add their own first binds; repeats of ours never count.
        let after = crate::trace::snapshot_gpu_execution_milestones();
        assert!(after.pso.bound_unique[1] >= before.pso.bound_unique[1]);
        assert!(after.pso.bound_unique[2] >= before.pso.bound_unique[2]);
    }

    #[test]
    fn mesh_canonical_dedup_shares_template_with_distinct_com_objects_and_cleans_up() {
        let fx = Fixture::new();
        let registry = CanonicalRegistry::<MeshPsoCanonicalKey, MeshPipelineTemplate>::default();

        let (a, a_new) = fx.mesh(1).intern(&registry);
        let (b, b_new) = fx.mesh(1).intern(&registry);
        assert!(a_new && !b_new);
        assert!(
            Arc::ptr_eq(&a, &b),
            "identical canonical state shares a template"
        );
        // A different mesh shader, sample count or fixed-function state is a different pipeline
        // (subgroup sizes are translated state, not identity).
        let (c, c_new) = fx.mesh(2).intern(&registry);
        assert!(c_new && !Arc::ptr_eq(&a, &c));
        let mut sg = fx.mesh(1);
        sg.sample_count = 4;
        let (d, d_new) = sg.intern(&registry);
        assert!(d_new && !Arc::ptr_eq(&a, &d));
        let mut bounds = fx.mesh(1);
        bounds.depth = bounds.depth.with_depth_bounds_test(true);
        let (e, e_new) = bounds.intern(&registry);
        assert!(
            e_new && !Arc::ptr_eq(&a, &e),
            "depth_bounds_test is part of the key"
        );
        assert_eq!(registry.entry_count(), 4);

        // Every guest create returns a distinct COM object over the shared template.
        let pso1 = new_mesh_pipeline_with_shared_template(
            Arc::clone(&fx.host_arc),
            Arc::clone(&a),
            Vec::new(),
        );
        let pso2 = new_mesh_pipeline_with_shared_template(
            Arc::clone(&fx.host_arc),
            Arc::clone(&b),
            Vec::new(),
        );
        assert_ne!(pso1.as_void_ptr(), pso2.as_void_ptr());
        let (PipelineKind::Mesh(t1), PipelineKind::Mesh(t2)) = (&pso1.state.kind, &pso2.state.kind)
        else {
            panic!("expected mesh kinds");
        };
        assert!(Arc::ptr_eq(t1, t2));

        // The registry never keeps a template alive; the last strong reference removes its entry.
        drop((a, b, c, d, e));
        assert_eq!(
            registry.entry_count(),
            1,
            "only the template shared by the two COM objects is still referenced"
        );
        drop(pso1);
        assert_eq!(registry.entry_count(), 1, "second COM object still owns it");
        drop(pso2);
        assert_eq!(
            registry.entry_count(),
            0,
            "all entries removed once unreferenced"
        );
        let (f, f_new) = fx.mesh(1).intern(&registry);
        assert!(
            f_new,
            "a fresh create after cleanup registers a new canonical template"
        );
        drop(f);
        assert_eq!(registry.entry_count(), 0);
    }

    #[test]
    fn compute_canonical_dedup_shares_template_with_distinct_com_objects_and_cleans_up() {
        let fx = Fixture::new();
        let registry =
            CanonicalRegistry::<ComputePsoCanonicalKey, ComputePipelineTemplate>::default();

        let (a, a_new) = fx.compute(1, None).intern(&registry);
        let (b, b_new) = fx.compute(1, None).intern(&registry);
        assert!(a_new && !b_new && Arc::ptr_eq(&a, &b));
        let (c, c_new) = fx.compute(2, None).intern(&registry);
        assert!(c_new && !Arc::ptr_eq(&a, &c), "different CS words");
        // The CS subgroup size is translated state (a function of the keyed inputs), not
        // identity: the same raw shader over the same root signature dedups regardless.
        let (d, d_new) = fx.compute(1, Some(64)).intern(&registry);
        assert!(
            !d_new && Arc::ptr_eq(&a, &d),
            "subgroup size is not identity"
        );
        let other_rs = fx
            .host
            .create_root_signature(&RootSignatureDesc::new(&[]))
            .expect("second root signature");
        let mut rs2 = fx.compute(1, None);
        rs2.base_root_signature = other_rs;
        let (e, e_new) = rs2.intern(&registry);
        assert!(
            e_new && !Arc::ptr_eq(&a, &e),
            "different base root signature"
        );
        assert_eq!(registry.entry_count(), 3);

        let pso1 = new_compute_pipeline_with_shared_template(
            Arc::clone(&fx.host_arc),
            Arc::clone(&a),
            Vec::new(),
            ComputeSpirvMeta::default(),
        );
        let pso2 = new_compute_pipeline_with_shared_template(
            Arc::clone(&fx.host_arc),
            Arc::clone(&b),
            Vec::new(),
            ComputeSpirvMeta::default(),
        );
        assert_ne!(pso1.as_void_ptr(), pso2.as_void_ptr());
        let (PipelineKind::Compute(t1), PipelineKind::Compute(t2)) =
            (&pso1.state.kind, &pso2.state.kind)
        else {
            panic!("expected compute kinds");
        };
        assert!(Arc::ptr_eq(t1, t2));

        drop((a, b, c, d, e));
        assert_eq!(registry.entry_count(), 1);
        drop(pso1);
        assert_eq!(registry.entry_count(), 1);
        drop(pso2);
        assert_eq!(registry.entry_count(), 0);
    }

    #[test]
    fn dedup_shares_one_host_pipeline_across_all_sharing_psos() {
        let fx = Fixture::new();
        let registry =
            CanonicalRegistry::<ComputePsoCanonicalKey, ComputePipelineTemplate>::default();
        let (a, _) = fx.compute(5, None).intern(&registry);
        let (b, _) = fx.compute(5, None).intern(&registry);
        let ida = a
            .get_or_create_owned(&fx.host_arc, &fx.reaper)
            .expect("a")
            .id();
        let idb = b
            .get_or_create_owned(&fx.host_arc, &fx.reaper)
            .expect("b")
            .id();
        assert_eq!(ida, idb);
        assert_eq!(fx.host.compute_create_markers(), vec![5]);
    }

    #[test]
    fn from_materialized_templates_never_create_another_host_pipeline() {
        let fx = Fixture::new();
        let id = fx
            .host
            .create_compute_pipeline(&ComputePipelineDesc::new(
                fx.rs,
                ShaderDesc::new(
                    ShaderStage::Compute,
                    ShaderCode::Spirv(&[SPIRV_MAGIC, 9]),
                    "main",
                ),
            ))
            .expect("compute pipeline");
        let before = fx.host.compute_create_markers().len();
        let owned = Arc::new(OwnedComputePipeline::new_detached(
            Arc::clone(&fx.host_arc),
            id,
        ));
        let tmpl = ComputePipelineTemplate::from_materialized(owned, None);
        assert!(tmpl.is_materialized());
        assert_eq!(tmpl.materialized_id(), Some(id));
        let again = tmpl
            .get_or_create_owned(&fx.host_arc, &fx.reaper)
            .expect("hit");
        assert_eq!(again.id(), id);
        assert_eq!(fx.host.compute_create_markers().len(), before);
    }

    #[test]
    fn concurrent_host_creates_record_inflight_peak_overlaps_and_leader_only_kind_counts() {
        let fx = Fixture::new();
        let gate = Gate::new();
        let _release = gate.release_guard();
        let (entered_tx, entered_rx) = mpsc::channel::<u32>();
        let entered_tx = Mutex::new(entered_tx);
        let hook_gate = Arc::clone(&gate);
        *fx.host.compute_create_hook.lock().unwrap() = Some(Arc::new(move |marker| {
            let _ = entered_tx.lock().unwrap().send(marker);
            hook_gate.wait();
        }));

        let t1 = Arc::new(fx.compute(701, None));
        let t2 = Arc::new(fx.compute(702, None));
        let before = crate::trace::snapshot_gpu_execution_milestones().pso;
        let prewarm_idx = crate::trace::PsoMaterializeKind::Prewarm as usize;
        let demand_idx = crate::trace::PsoMaterializeKind::Demand as usize;
        let compute_idx = PsoStageKind::Compute as usize;

        let h1 = {
            let t = Arc::clone(&t1);
            let host = Arc::clone(&fx.host_arc);
            let reaper = Arc::clone(&fx.reaper);
            std::thread::spawn(move || {
                t.materialize_owned(&host, &reaper, MaterializeKind::Prewarm)
                    .expect("t1 prewarm")
            })
        };
        let h2 = {
            let t = Arc::clone(&t2);
            let host = Arc::clone(&fx.host_arc);
            let reaper = Arc::clone(&fx.reaper);
            std::thread::spawn(move || {
                t.materialize_owned(&host, &reaper, MaterializeKind::Demand)
                    .expect("t2 demand")
            })
        };
        entered_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("first entered");
        entered_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("second entered");

        // Join a waiter onto `t1` as Demand: it must wait and NOT recount materialized_by_kind.
        let waiter = {
            let t = Arc::clone(&t1);
            let host = Arc::clone(&fx.host_arc);
            let reaper = Arc::clone(&fx.reaper);
            std::thread::spawn(move || {
                t.materialize_owned(&host, &reaper, MaterializeKind::Demand)
                    .expect("t1 waited")
                    .1
            })
        };
        std::thread::sleep(Duration::from_millis(25));
        gate.release();

        let (_, role1) = h1.join().unwrap();
        let (_, role2) = h2.join().unwrap();
        let waiter_role = waiter.join().unwrap();
        assert_eq!(role1, FlightRole::Led);
        assert_eq!(role2, FlightRole::Led);
        assert_ne!(waiter_role, FlightRole::Led);

        let delta = crate::trace::snapshot_gpu_execution_milestones()
            .pso
            .saturating_sub(before);
        assert!(delta.host_create_inflight_peak_total >= 2);
        assert!(delta.host_create_inflight_peak[compute_idx] >= 2);
        assert!(delta.host_create_overlapping_calls[compute_idx] >= 1);
        assert!(delta.host_create_duration_us_max[compute_idx] >= 15_000);
        let hist_sum: u64 = delta.host_create_duration_hist.iter().sum();
        assert!(hist_sum >= 2);
        assert!(delta.materialized_by_kind[prewarm_idx][compute_idx] >= 1);
        assert!(delta.materialized_by_kind[demand_idx][compute_idx] >= 1);
        assert!(delta.host_create_us_by_kind[prewarm_idx][compute_idx] >= 15_000);
        assert!(delta.host_create_us_by_kind[demand_idx][compute_idx] >= 15_000);
        assert_eq!(fx.host.compute_create_markers().len(), 2);
    }

    fn spirv_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn materializer(fx: &Fixture) -> ComputeMaterializerContext {
        ComputeMaterializerContext {
            shader_cache: Arc::new(crate::shader::ShaderCache::new()),
            host: Arc::clone(&fx.host_arc),
            reaper: Arc::clone(&fx.reaper),
            inline_sampler_root_sigs: Arc::default(),
        }
    }

    fn empty_root_layout() -> NyrsRootSignature {
        NyrsRootSignature {
            parameters: Vec::new(),
            static_samplers: Vec::new(),
        }
    }

    /// A compute template that translates `words` itself, counting in `ledger`.
    fn pending_compute(
        fx: &Fixture,
        ledger: &Arc<BlobLedger>,
        words: &[u32],
    ) -> Arc<ComputePipelineTemplate> {
        let bytes = spirv_bytes(words);
        let digest = raw_bytecode_digest(&bytes);
        let pending = PendingComputeTranslation {
            mem_charge: PendingBlobCharge::new(ledger, (digest, bytes.len()), None),
            raw_bytecode: bytes.as_slice().into(),
            rs_meta: empty_root_layout(),
            ctx: materializer(fx),
        };
        Arc::new(ComputePipelineTemplate::new_pending(
            fx.rs,
            Some(fx.rs_owner()),
            pending,
            digest,
            0,
            None,
        ))
    }

    fn wrap_compute(
        fx: &Fixture,
        template: &Arc<ComputePipelineTemplate>,
    ) -> crate::com::ComPtr<crate::pipeline::ID3D12PipelineState> {
        new_compute_pipeline_with_shared_template(
            Arc::clone(&fx.host_arc),
            Arc::clone(template),
            Vec::new(),
            template.resolved_meta().unwrap_or_default(),
        )
    }

    #[test]
    fn compute_words_are_freed_and_a_later_pso_is_identical() {
        let fx = Fixture::new();
        let ledger = Arc::new(BlobLedger::default());
        let words = large_spirv(1);
        let template = pending_compute(&fx, &ledger, &words);
        let (resolved, _) = template.resolve(MaterializeKind::Eager).expect("translate");
        let weak = resolved.cs_words.resident().expect("resident");
        assert!(ledger.bytes().2 > 0);
        let before = wrap_compute(&fx, &template);

        let owned = template
            .get_or_create_owned(&fx.host_arc, &fx.reaper)
            .expect("materialize");
        assert!(weak.upgrade().is_none(), "nothing keeps the words");
        assert_eq!(ledger.bytes().2, 0);

        let after = wrap_compute(&fx, &template);
        assert_eq!(after.state.workgroup_size, [4, 5, 6]);
        assert_eq!(after.state.workgroup_size, before.state.workgroup_size);
        assert_eq!(
            after.state.graphics_guard_flags(),
            before.state.graphics_guard_flags()
        );
        assert_eq!(
            after.state.compute_shader_digest(),
            before.state.compute_shader_digest()
        );
        let again = template
            .get_or_create_owned(&fx.host_arc, &fx.reaper)
            .expect("hit");
        assert!(Arc::ptr_eq(&owned, &again));
        let stats = ledger.release_stats();
        assert_eq!((stats.released_words, stats.reload_count), (4096, 0));
        assert_eq!(
            stats.private_compressed_bytes, 0,
            "the shader cache owns the only copy"
        );

        assert_eq!(*template.cs_words().expect("reload"), words);
        assert_eq!(ledger.release_stats().reload_count, 1);
    }

    #[test]
    fn compute_failed_create_keeps_the_words_for_the_retry() {
        let fx = Fixture::new();
        let ledger = Arc::new(BlobLedger::default());
        let template = pending_compute(&fx, &ledger, &large_spirv(2));
        fx.host.fail_compute.store(true, Ordering::SeqCst);
        assert!(
            template
                .get_or_create_owned(&fx.host_arc, &fx.reaper)
                .is_err()
        );
        let resolved = template.resolved().expect("translated");
        let weak = resolved.cs_words.resident().expect("kept for the retry");
        assert_eq!(ledger.release_stats().released_words, 0);

        fx.host.fail_compute.store(false, Ordering::SeqCst);
        template
            .get_or_create_owned(&fx.host_arc, &fx.reaper)
            .expect("retry");
        assert!(weak.upgrade().is_none());
        assert_eq!(ledger.release_stats().reload_count, 0);
    }

    #[test]
    fn compute_racing_prewarm_and_demand_release_once() {
        let fx = Fixture::new();
        let ledger = Arc::new(BlobLedger::default());
        let template = pending_compute(&fx, &ledger, &large_spirv(3));
        let barrier = std::sync::Barrier::new(THREADS);
        std::thread::scope(|scope| {
            for i in 0..THREADS {
                let (template, fx, barrier) = (&template, &fx, &barrier);
                let kind = if i % 2 == 0 {
                    MaterializeKind::Demand
                } else {
                    MaterializeKind::Prewarm
                };
                scope.spawn(move || {
                    barrier.wait();
                    template
                        .materialize_owned(&fx.host_arc, &fx.reaper, kind)
                        .expect("materialize");
                });
            }
        });
        assert_eq!(fx.host.compute_create_markers().len(), 1);
        assert!(
            template
                .resolved()
                .expect("resolved")
                .cs_words
                .resident()
                .is_none()
        );
        let stats = ledger.release_stats();
        assert_eq!((stats.released_words, stats.reload_count), (4096, 0));
        assert_eq!(ledger.bytes().2, 0);
    }

    #[test]
    fn mesh_words_are_freed_and_a_later_pso_is_identical() {
        let fx = Fixture::new();
        let ledger = Arc::new(BlobLedger::default());
        let (ms, ps) = (large_spirv(4), large_spirv(5));
        let (ms_bytes, ps_bytes) = (spirv_bytes(&ms), spirv_bytes(&ps));
        let ms_digest = raw_bytecode_digest(&ms_bytes);
        let ps_digest = raw_bytecode_digest(&ps_bytes);
        let render_targets = vec![RenderTargetState::new(Format::R8G8B8A8Unorm)];
        let pending = PendingMeshTranslation {
            mem_charge: PendingBlobCharge::new(
                &ledger,
                (ms_digest, ms_bytes.len()),
                Some((ps_digest, ps_bytes.len())),
            ),
            ms_bytes: ms_bytes.as_slice().into(),
            ps_bytes: Some(ps_bytes.as_slice().into()),
            rs_meta: empty_root_layout(),
            render_targets: render_targets.clone(),
            ctx: materializer(&fx),
        };
        let template = Arc::new(MeshPipelineTemplate::new_pending(
            fx.rs,
            Some(fx.rs_owner()),
            pending,
            ms_digest,
            Some(ps_digest),
            MeshPipelineState {
                render_targets,
                depth_format: None,
                depth: DepthState::default(),
                raster: RasterState::default(),
                sample_count: 1,
            },
            0,
            None,
            None,
        ));
        let (resolved, _) = template.resolve(MaterializeKind::Eager).expect("translate");
        let ms_weak = resolved.ms_words.resident().expect("resident");
        let ps_weak = resolved.ps_words.resident().expect("resident");
        let wrap = || {
            new_mesh_pipeline_with_shared_template(
                Arc::clone(&fx.host_arc),
                Arc::clone(&template),
                Vec::new(),
            )
        };
        let before = wrap();

        template
            .get_or_create_owned(&fx.host_arc, &fx.reaper)
            .expect("materialize");
        assert!(ms_weak.upgrade().is_none() && ps_weak.upgrade().is_none());
        assert_eq!(ledger.bytes().2, 0);

        let after = wrap();
        assert_eq!(
            after.state.graphics_guard_flags(),
            before.state.graphics_guard_flags()
        );
        assert_eq!(
            after.state.mesh_va_table_meta(),
            before.state.mesh_va_table_meta()
        );
        let stats = ledger.release_stats();
        assert_eq!((stats.released_words, stats.reload_count), (8192, 0));
        assert_eq!(stats.private_compressed_bytes, 0);
        assert_eq!(*template.ms_words().expect("reload"), ms);
        assert_eq!(*template.ps_words().expect("reload"), ps);
    }
}
