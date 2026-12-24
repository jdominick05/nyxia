//! Deferred, canonically shared host-pipeline templates for mesh and compute PSOs.
//!
//! These mirror [`GraphicsPipelineTemplate`](crate::pipeline::GraphicsPipelineTemplate): the
//! `Create*PipelineState` call translates and validates eagerly (Option B) and interns the result
//! in the device's canonical registry, but the host Vulkan pipeline is only created when something
//! first needs it:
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
use crate::frame_inspect::PsoInspectMeta;
use crate::graphics_pso_registry::spirv_digest;
use crate::host_handle::{
    DeferredHostHandleReaper, OwnedComputePipeline, OwnedGraphicsPipeline, OwnedRootSignature,
};
use crate::pipeline::{MaterializeKind, create_host_mesh_pipeline, note_fresh_deferred_failure};
use crate::pipeline_flight::{FlightRole, SingleFlightMap};
use crate::pipeline_usage::{UsageDigestBuilder, UsageStage, UsageTracker, note_usage_event};
use crate::trace::{PsoPhaseTimer, PsoStageKind, PsoTraceStage};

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

/// Everything that determines the host pipeline a mesh template can materialize.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MeshPsoCanonicalKey {
    root_signature: RootSignatureId,
    ms_digest: [u8; 32],
    ps_digest: [u8; 32],
    render_targets: Vec<RenderTargetState>,
    depth_format: Option<Format>,
    depth: DepthState,
    raster: RasterState,
    sample_count: u32,
    ms_subgroup_size: Option<u32>,
    ps_subgroup_size: Option<u32>,
}

impl MeshPsoCanonicalKey {
    /// Build the canonical key for a fully constructed (not yet shared) template.
    #[must_use]
    pub(crate) fn from_template(t: &MeshPipelineTemplate) -> Self {
        Self {
            root_signature: t.root_signature,
            ms_digest: spirv_digest(&t.ms_words),
            ps_digest: spirv_digest(&t.ps_words),
            render_targets: t.render_targets.clone(),
            depth_format: t.depth_format,
            depth: t.depth,
            raster: t.raster,
            sample_count: t.sample_count,
            ms_subgroup_size: t.ms_subgroup_size,
            ps_subgroup_size: t.ps_subgroup_size,
        }
    }

    /// Cross-session-stable usage digest: every field except the session-local
    /// `RootSignatureId` handle, which is replaced by the root signature's content digest.
    #[must_use]
    pub(crate) fn usage_digest(&self, rs_content_digest: &[u8; 32]) -> [u8; 32] {
        let Self {
            root_signature: _,
            ms_digest,
            ps_digest,
            render_targets,
            depth_format,
            depth,
            raster,
            sample_count,
            ms_subgroup_size,
            ps_subgroup_size,
        } = self;
        let mut b = UsageDigestBuilder::new(UsageStage::Mesh);
        b.field("root_signature", rs_content_digest)
            .field("ms", ms_digest)
            .field("ps", ps_digest)
            .debug_field("render_targets", render_targets)
            .debug_field("depth_format", depth_format)
            .debug_field("depth", depth)
            .debug_field("raster", raster)
            .debug_field("sample_count", sample_count)
            .debug_field("ms_subgroup_size", ms_subgroup_size)
            .debug_field("ps_subgroup_size", ps_subgroup_size);
        b.finish()
    }
}

/// Registry drop guard stored inside a canonically registered [`MeshPipelineTemplate`].
pub(crate) type MeshPsoRegistryGuard = RegistryGuard<MeshPsoCanonicalKey, MeshPipelineTemplate>;

/// Deferred mesh-only pipeline state (`MS` + `PS`, no vertex stage or IA).
///
/// Retains every host-creation input so the host pipeline can be created lazily, exactly once,
/// on first demand bind or prewarm. Field declaration order guarantees `flight` drops (retiring
/// the host `GraphicsPipelineId`) before `owned_root_signature` drops (retiring the effective
/// host `RootSignatureId`).
pub struct MeshPipelineTemplate {
    /// Per-template single-flight cache holding the materialized host pipeline (key `()`).
    flight: SingleFlightMap<(), Arc<OwnedGraphicsPipeline>>,
    /// Effective (post-augmentation) host root signature.
    pub root_signature: RootSignatureId,
    /// Compiled mesh shader SPIR-V words.
    pub ms_words: Arc<Vec<u32>>,
    /// Compiled (render-target adapted) fragment shader SPIR-V words.
    pub ps_words: Arc<Vec<u32>>,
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
    /// Required subgroup size for the mesh stage, if any.
    pub ms_subgroup_size: Option<u32>,
    /// Required subgroup size for the fragment stage, if any.
    pub ps_subgroup_size: Option<u32>,
    /// Pending frame-inspector metadata, consumed by the first materialization.
    inspect_meta: Mutex<Option<PsoInspectMeta>>,
    /// Set on the first bind of this canonical template (feeds `pso_bound_unique_mesh`).
    bound: AtomicBool,
    /// Removes this template's canonical-registry entry when the template drops.
    registry_guard: Option<MeshPsoRegistryGuard>,
    /// Persistent usage-history identity (canonical templates created with a journal attached).
    usage: Option<UsageTracker>,
    /// Shared ownership of the effective root signature (`base` or augmented with inline static
    /// samplers), dropping strictly after `flight`.
    pub owned_root_signature: Option<Arc<OwnedRootSignature>>,
}

impl MeshPipelineTemplate {
    /// Create an unmaterialized template from the post-translation host-creation inputs.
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
        Self {
            flight: SingleFlightMap::new(),
            root_signature,
            ms_words,
            ps_words,
            render_targets,
            depth_format,
            depth,
            raster,
            sample_count,
            ms_subgroup_size,
            ps_subgroup_size,
            inspect_meta: Mutex::new(inspect_meta),
            bound: AtomicBool::new(false),
            registry_guard: None,
            usage: None,
            owned_root_signature,
        }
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
    /// registered canonical template when a journal is supplied and the effective root signature
    /// carries a content digest.
    pub(crate) fn intern_with_usage(
        self,
        registry: &CanonicalRegistry<MeshPsoCanonicalKey, Self>,
        journal: Option<&Arc<crate::pipeline_usage::PipelineUsageJournal>>,
    ) -> (Arc<Self>, bool) {
        let key = MeshPsoCanonicalKey::from_template(&self);
        let usage_key = journal.map(|_| key.clone());
        let journal = journal.cloned();
        registry.intern(key, self, move |t, guard| {
            t.set_registry_guard(guard);
            if let (Some(journal), Some(usage_key), Some(rs)) =
                (journal, usage_key, t.root_signature_content_digest())
            {
                t.usage = Some(UsageTracker::new(
                    &journal,
                    usage_key.usage_digest(&rs),
                    UsageStage::Mesh,
                ));
            }
        })
    }

    pub(crate) fn usage_tracker(&self) -> Option<&UsageTracker> {
        self.usage.as_ref()
    }

    /// Content digest of the effective root signature, when its owner carries one.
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

    /// Mark this canonical template as bound at least once (only the first call feeds the
    /// `pso_bound_unique_mesh` counter).
    pub fn note_bound(&self) {
        if !self.bound.swap(true, Ordering::Relaxed) {
            crate::trace::record_pso_bound_unique(PsoStageKind::Mesh);
        }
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
        let (owner_host, owner_reaper) = match self.owned_root_signature.as_ref() {
            Some(rs_owner) => (rs_owner.host(), rs_owner.reaper()),
            None => (host, reaper),
        };
        self.materialize(host.as_ref(), owner_host, owner_reaper, kind)
    }

    /// Materialize through the single-flight cache; no lock is held across the host create.
    fn materialize(
        &self,
        host: &dyn HostGpu,
        owner_host: &Arc<dyn HostGpu>,
        owner_reaper: &Arc<DeferredHostHandleReaper>,
        kind: MaterializeKind,
    ) -> GpuResult<(Arc<OwnedGraphicsPipeline>, FlightRole)> {
        // A latched deterministic failure replays in O(1): no stall sample, counter or trace.
        if let Some(err) = self.flight.failed(&()) {
            return Err(err);
        }
        let started = Instant::now();
        let result = self.flight.get_or_materialize((), || {
            let id = self.create_host_pipeline(host).inspect_err(|err| {
                note_fresh_deferred_failure(kind, PsoTraceStage::Mesh, err);
            })?;
            let meta = self
                .inspect_meta
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .take();
            if let Some(meta) = meta {
                crate::frame_inspect::register_graphics_pso_if_enabled(owner_host, id, meta);
            }
            Ok(Arc::new(OwnedGraphicsPipeline::new(
                Arc::clone(owner_host),
                id,
                Arc::clone(owner_reaper),
            )))
        });
        record_demand_stall(kind, started, &result);
        if let Ok((_, role)) = &result {
            self.note_usage(kind, *role);
        }
        result
    }

    /// Create the host pipeline (never called with any lock held).
    fn create_host_pipeline(&self, host: &dyn HostGpu) -> GpuResult<GraphicsPipelineId> {
        let desc = MeshPipelineDesc {
            root_signature: self.root_signature,
            task: None,
            mesh: ShaderDesc::new(ShaderStage::Mesh, ShaderCode::Spirv(&self.ms_words), "main"),
            fragment: ShaderDesc::new(
                ShaderStage::Fragment,
                ShaderCode::Spirv(&self.ps_words),
                "main",
            ),
            render_targets: &self.render_targets,
            depth_format: self.depth_format,
            depth: self.depth,
            raster: self.raster,
            sample_count: self.sample_count,
        };
        create_host_mesh_pipeline(host, &desc, self.ms_subgroup_size, self.ps_subgroup_size)
    }
}

// ---------------------------------------------------------------------------------------------
// Compute
// ---------------------------------------------------------------------------------------------

/// Everything that determines the host pipeline a compute template can materialize: the
/// effective root signature identity, the compiled CS SPIR-V digest and the CS subgroup size.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ComputePsoCanonicalKey {
    root_signature: RootSignatureId,
    cs_digest: [u8; 32],
    cs_subgroup_size: Option<u32>,
}

impl ComputePsoCanonicalKey {
    /// Build the canonical key for a fully constructed (not yet shared) template.
    #[must_use]
    pub(crate) fn from_template(t: &ComputePipelineTemplate) -> Self {
        Self {
            root_signature: t.root_signature,
            cs_digest: spirv_digest(&t.cs_words),
            cs_subgroup_size: t.cs_subgroup_size,
        }
    }

    /// Cross-session-stable usage digest: every field except the session-local
    /// `RootSignatureId` handle, which is replaced by the root signature's content digest.
    #[must_use]
    pub(crate) fn usage_digest(&self, rs_content_digest: &[u8; 32]) -> [u8; 32] {
        let Self {
            root_signature: _,
            cs_digest,
            cs_subgroup_size,
        } = self;
        let mut b = UsageDigestBuilder::new(UsageStage::Compute);
        b.field("root_signature", rs_content_digest)
            .field("cs", cs_digest)
            .debug_field("cs_subgroup_size", cs_subgroup_size);
        b.finish()
    }
}

/// Registry drop guard stored inside a canonically registered [`ComputePipelineTemplate`].
pub(crate) type ComputePsoRegistryGuard =
    RegistryGuard<ComputePsoCanonicalKey, ComputePipelineTemplate>;

/// Deferred compute pipeline state.
///
/// Field declaration order guarantees `flight` drops (retiring the host `ComputePipelineId`)
/// before `owned_root_signature` drops (retiring the effective host `RootSignatureId`).
pub struct ComputePipelineTemplate {
    /// Per-template single-flight cache holding the materialized host pipeline (key `()`).
    flight: SingleFlightMap<(), Arc<OwnedComputePipeline>>,
    /// Effective (post-augmentation) host root signature.
    pub root_signature: RootSignatureId,
    /// Compiled compute shader SPIR-V words.
    pub cs_words: Arc<Vec<u32>>,
    /// Required subgroup size for the compute stage, if any.
    pub cs_subgroup_size: Option<u32>,
    /// Frame-inspector PSO ordinal registered when the host pipeline materializes.
    inspect_ordinal: Option<u64>,
    /// Set on the first bind of this canonical template (feeds `pso_bound_unique_compute`).
    bound: AtomicBool,
    /// Removes this template's canonical-registry entry when the template drops.
    registry_guard: Option<ComputePsoRegistryGuard>,
    /// Persistent usage-history identity (canonical templates created with a journal attached).
    usage: Option<UsageTracker>,
    /// Shared ownership of the effective root signature, dropping strictly after `flight`.
    pub owned_root_signature: Option<Arc<OwnedRootSignature>>,
}

impl ComputePipelineTemplate {
    /// Create an unmaterialized template from the post-translation host-creation inputs.
    #[must_use]
    pub(crate) fn new(
        root_signature: RootSignatureId,
        cs_words: Arc<Vec<u32>>,
        cs_subgroup_size: Option<u32>,
        inspect_ordinal: Option<u64>,
        owned_root_signature: Option<Arc<OwnedRootSignature>>,
    ) -> Self {
        Self {
            flight: SingleFlightMap::new(),
            root_signature,
            cs_words,
            cs_subgroup_size,
            inspect_ordinal,
            bound: AtomicBool::new(false),
            registry_guard: None,
            usage: None,
            owned_root_signature,
        }
    }

    /// Wrap an already created host compute pipeline. The template is born materialized and
    /// never creates another host pipeline.
    #[must_use]
    pub fn from_materialized(
        owned_pipeline: Arc<OwnedComputePipeline>,
        owned_root_signature: Option<Arc<OwnedRootSignature>>,
    ) -> Self {
        let mut t = Self::new(
            RootSignatureId::new(0, 0),
            Arc::new(Vec::new()),
            None,
            None,
            owned_root_signature,
        );
        t.flight = SingleFlightMap::from_ready(std::iter::once(((), owned_pipeline)).collect());
        t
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
    /// registered canonical template when a journal is supplied and the effective root signature
    /// carries a content digest.
    pub(crate) fn intern_with_usage(
        self,
        registry: &CanonicalRegistry<ComputePsoCanonicalKey, Self>,
        journal: Option<&Arc<crate::pipeline_usage::PipelineUsageJournal>>,
    ) -> (Arc<Self>, bool) {
        let key = ComputePsoCanonicalKey::from_template(&self);
        let usage_key = journal.map(|_| key.clone());
        let journal = journal.cloned();
        registry.intern(key, self, move |t, guard| {
            t.set_registry_guard(guard);
            if let (Some(journal), Some(usage_key), Some(rs)) =
                (journal, usage_key, t.root_signature_content_digest())
            {
                t.usage = Some(UsageTracker::new(
                    &journal,
                    usage_key.usage_digest(&rs),
                    UsageStage::Compute,
                ));
            }
        })
    }

    pub(crate) fn usage_tracker(&self) -> Option<&UsageTracker> {
        self.usage.as_ref()
    }

    /// Content digest of the effective root signature, when its owner carries one.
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
    pub(crate) fn materialize_owned(
        &self,
        host: &Arc<dyn HostGpu>,
        reaper: &Arc<DeferredHostHandleReaper>,
        kind: MaterializeKind,
    ) -> GpuResult<(Arc<OwnedComputePipeline>, FlightRole)> {
        let (owner_host, owner_reaper) = match self.owned_root_signature.as_ref() {
            Some(rs_owner) => (rs_owner.host(), rs_owner.reaper()),
            None => (host, reaper),
        };
        // A latched deterministic failure replays in O(1): no stall sample, counter or trace.
        if let Some(err) = self.flight.failed(&()) {
            return Err(err);
        }
        let started = Instant::now();
        let result = self.flight.get_or_materialize((), || {
            let id = self
                .create_host_pipeline(host.as_ref())
                .inspect_err(|err| {
                    note_fresh_deferred_failure(kind, PsoTraceStage::Compute, err);
                })?;
            crate::frame_inspect::register_compute_pso_if_enabled(
                owner_host,
                id,
                self.inspect_ordinal,
            );
            Ok(Arc::new(OwnedComputePipeline::new(
                Arc::clone(owner_host),
                id,
                Arc::clone(owner_reaper),
            )))
        });
        record_demand_stall(kind, started, &result);
        if let Ok((_, role)) = &result {
            self.note_usage(kind, *role);
        }
        result
    }

    /// Create the host pipeline (never called with any lock held).
    fn create_host_pipeline(&self, host: &dyn HostGpu) -> GpuResult<ComputePipelineId> {
        let mut desc = ComputePipelineDesc::new(
            self.root_signature,
            ShaderDesc::new(
                ShaderStage::Compute,
                ShaderCode::Spirv(&self.cs_words),
                "main",
            ),
        );
        if let Some(size) = self.cs_subgroup_size {
            desc = desc.with_subgroup_size(size);
        }
        let host_timer = PsoPhaseTimer::host_create(PsoStageKind::Compute);
        let result = host.create_compute_pipeline(&desc);
        host_timer.stop();
        if result.is_ok() {
            crate::trace::record_pso_materialized(PsoStageKind::Compute);
        }
        result
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    use std::sync::Condvar;
    use std::sync::mpsc;
    use std::time::Duration;

    use gantry_host_api::pipeline::RootSignatureDesc;

    use crate::pipeline::ComputeSpirvMeta;
    use crate::pipeline::{
        PipelineKind, new_compute_pipeline_with_shared_template,
        new_mesh_pipeline_with_shared_template, tests::RecordingPipelineHost,
    };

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
        released: Mutex<bool>,
        cv: Condvar,
    }

    impl Gate {
        pub(crate) fn new() -> Arc<Self> {
            Arc::new(Self {
                released: Mutex::new(false),
                cv: Condvar::new(),
            })
        }

        pub(crate) fn wait(&self) {
            let mut released = self.released.lock().unwrap();
            while !*released {
                released = self.cv.wait(released).unwrap();
            }
        }

        pub(crate) fn release(&self) {
            *self.released.lock().unwrap() = true;
            self.cv.notify_all();
        }
    }

    const THREADS: usize = 8;

    #[test]
    fn mesh_concurrent_demand_and_prewarm_share_one_host_create() {
        let fx = Fixture::new();
        let tmpl = Arc::new(fx.mesh(1));
        let gate = Gate::new();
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
        // A different mesh shader, subgroup size or fixed-function state is a different pipeline.
        let (c, c_new) = fx.mesh(2).intern(&registry);
        assert!(c_new && !Arc::ptr_eq(&a, &c));
        let mut sg = fx.mesh(1);
        sg.ms_subgroup_size = Some(64);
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
        let (d, d_new) = fx.compute(1, Some(64)).intern(&registry);
        assert!(d_new && !Arc::ptr_eq(&a, &d), "different CS subgroup size");
        let other_rs = fx
            .host
            .create_root_signature(&RootSignatureDesc::new(&[]))
            .expect("second root signature");
        let mut rs2 = fx.compute(1, None);
        rs2.root_signature = other_rs;
        let (e, e_new) = rs2.intern(&registry);
        assert!(
            e_new && !Arc::ptr_eq(&a, &e),
            "different effective root signature"
        );
        assert_eq!(registry.entry_count(), 4);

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
}
