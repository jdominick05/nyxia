//! Canonical graphics PSO deduplication registry (one per `DeviceState`).
//!
//! Games routinely create many `ID3D12PipelineState` objects that are identical: same base root
//! signature, same raw guest bytecode, same input layout and fixed-function state. The registry
//! interns those into one shared [`GraphicsPipelineTemplate`] (and therefore one translation and
//! one set of host pipelines) while every guest `Create*PipelineState` still returns a
//! **distinct** COM object, so guest `AddRef`/`Release` semantics are untouched.
//!
//! * The key is expressed **pre-translation** (#783 Option A): the base (guest-visible) root
//!   signature id, the BLAKE3 digests of the raw guest vertex and optional pixel bytecode (the
//!   same digest family `ShaderCache` keys on), the input layout and fixed-function state, and the
//!   SPIR-V word budget. A lookup hits *before* the guest bytecode is copied or translated.
//! * Entries are `Weak`: the registry never keeps a template alive. A drop guard stored inside the
//!   template removes its entry when the last strong reference goes away, so dead templates are
//!   never leaked.
//! * The registry mutex only guards map operations. No translation or host pipeline creation ever
//!   runs under it.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use gantry_host_api::RootSignatureId;
use gantry_host_api::pipeline::{
    DepthState, PrimitiveTopology, RasterState, RenderTargetState, VertexElement,
};
use gantry_host_api::resource::Format;

use crate::pipeline::GraphicsPipelineTemplate;
use crate::pipeline_lead_time::{LeadTimeStage, PsoLeadTimeTracker, TemplateTelemetry};
use crate::pipeline_prewarm::HeavyCompileGate;
use crate::pipeline_usage::{PipelineUsageJournal, UsageDigestBuilder, UsageStage, UsageTracker};

/// BLAKE3 digest of SPIR-V words (little-endian byte order).
#[must_use]
pub(crate) fn spirv_digest(words: &[u32]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 4096];
    for chunk in words.chunks(buf.len() / 4) {
        for (i, w) in chunk.iter().enumerate() {
            buf[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        hasher.update(&buf[..chunk.len() * 4]);
    }
    *hasher.finalize().as_bytes()
}

/// Everything that determines the host pipelines a graphics template can materialize, expressed
/// **pre-translation** (#783 Option A).
///
/// The budget is part of the in-session canonical key so a template that latched a
/// budget-exceeded failure is never shared with a create that runs under a larger budget. It is
/// deliberately **not** part of the cross-session [`usage_digest`](Self::usage_digest): raising
/// `NYXIA_MAX_SPIRV_WORDS` must not orphan the persisted usage history. Translated state (SPIR-V
/// digests, subgroup sizes, augmented root signature) is a function of these inputs and lives in
/// the resolved template state instead.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GraphicsPsoCanonicalKey {
    root_signature: RootSignatureId,
    vs_raw_digest: [u8; 32],
    /// `None` for depth-only graphics pipelines whose fragment stage is synthesized.
    ps_raw_digest: Option<[u8; 32]>,
    vertices: Vec<VertexElement>,
    per_instance_slots: Vec<u32>,
    render_targets: Vec<RenderTargetState>,
    depth_format: Option<Format>,
    depth: DepthState,
    raster: RasterState,
    sample_count: u32,
    base_topology: PrimitiveTopology,
    max_spirv_words: usize,
}

impl GraphicsPsoCanonicalKey {
    /// Key for raw guest shaders that have not been translated (or even copied) yet.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        root_signature: RootSignatureId,
        vs_raw_digest: [u8; 32],
        ps_raw_digest: Option<[u8; 32]>,
        vertices: Vec<VertexElement>,
        per_instance_slots: Vec<u32>,
        render_targets: Vec<RenderTargetState>,
        depth_format: Option<Format>,
        depth: DepthState,
        raster: RasterState,
        sample_count: u32,
        base_topology: PrimitiveTopology,
        max_spirv_words: usize,
    ) -> Self {
        Self {
            root_signature,
            vs_raw_digest,
            ps_raw_digest,
            vertices,
            per_instance_slots,
            render_targets,
            depth_format,
            depth,
            raster,
            sample_count,
            base_topology,
            max_spirv_words,
        }
    }

    /// Build the canonical key for a fully constructed (not yet shared) template.
    #[must_use]
    pub(crate) fn from_template(t: &GraphicsPipelineTemplate) -> Self {
        Self {
            root_signature: t.base_root_signature(),
            vs_raw_digest: t.vs_raw_digest(),
            ps_raw_digest: t.ps_raw_digest(),
            vertices: t.vertices.clone(),
            per_instance_slots: t.per_instance_slots.clone(),
            render_targets: t.render_targets.clone(),
            depth_format: t.depth_format,
            depth: t.depth,
            raster: t.raster,
            sample_count: t.sample_count,
            base_topology: t.base_topology,
            max_spirv_words: t.max_spirv_words(),
        }
    }

    /// Cross-session-stable usage digest: every field except the session-local
    /// `RootSignatureId` handle (replaced by the base root signature's content digest) and the
    /// session-configurable SPIR-V word budget. The bound topology variant is *not* part of the
    /// digest (it is the key's variant byte).
    #[must_use]
    pub(crate) fn usage_digest(&self, rs_content_digest: &[u8; 32]) -> [u8; 32] {
        let Self {
            root_signature: _,
            vs_raw_digest,
            ps_raw_digest,
            vertices,
            per_instance_slots,
            render_targets,
            depth_format,
            depth,
            raster,
            sample_count,
            base_topology,
            max_spirv_words: _,
        } = self;
        let mut b = UsageDigestBuilder::new(UsageStage::Graphics);
        // An absent pixel shader hashes as an empty field, which no 32-byte digest can collide
        // with because every field is length-prefixed.
        b.field("root_signature", rs_content_digest)
            .field("vs_raw", vs_raw_digest)
            .field("ps_raw", ps_raw_digest.as_ref().map_or(&[][..], |d| &d[..]))
            .debug_field("vertices", vertices)
            .debug_field("per_instance_slots", per_instance_slots)
            .debug_field("render_targets", render_targets)
            .debug_field("depth_format", depth_format)
            .debug_field("depth", depth)
            .debug_field("raster", raster)
            .debug_field("sample_count", sample_count)
            .debug_field("base_topology", base_topology);
        b.finish()
    }
}

type RegistryMap = HashMap<Arc<GraphicsPsoCanonicalKey>, Weak<GraphicsPipelineTemplate>>;

/// Weak-valued canonical registry of live graphics templates.
#[derive(Default)]
pub(crate) struct GraphicsPsoRegistry {
    map: Arc<Mutex<RegistryMap>>,
}

/// Drop guard owned by a registered template; removes the template's (by then dead) entry.
pub struct GraphicsPsoRegistryGuard {
    map: Weak<Mutex<RegistryMap>>,
    key: Arc<GraphicsPsoCanonicalKey>,
}

impl Drop for GraphicsPsoRegistryGuard {
    fn drop(&mut self) {
        let Some(map) = self.map.upgrade() else {
            return;
        };
        let mut guard = map.lock().unwrap_or_else(|p| p.into_inner());
        // A newer live template may already have replaced our dead entry for the same key.
        if guard
            .get(&*self.key)
            .is_some_and(|weak| weak.strong_count() == 0)
        {
            guard.remove(&*self.key);
        }
    }
}

impl GraphicsPsoRegistry {
    /// Look up a live canonical template for `key` without constructing or copying anything.
    #[must_use]
    pub(crate) fn get(
        &self,
        key: &GraphicsPsoCanonicalKey,
    ) -> Option<Arc<GraphicsPipelineTemplate>> {
        self.map
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(key)
            .and_then(Weak::upgrade)
    }

    /// Intern `candidate`: return the live shared template for its canonical key, or register
    /// `candidate` as the new canonical template. The `bool` is `true` for a registry miss.
    ///
    /// The registry lock is held only for the map lookup/insert; the caller (never this method)
    /// creates host pipelines afterwards, outside any registry lock.
    /// Intern `candidate` with no usage identity (test convenience over
    /// [`Self::intern_with_usage`]).
    #[cfg(test)]
    pub(crate) fn intern(
        &self,
        candidate: GraphicsPipelineTemplate,
    ) -> (Arc<GraphicsPipelineTemplate>, bool) {
        self.intern_with_usage(candidate, None)
    }

    /// [`Self::intern`], additionally attaching a persistent usage identity to a newly
    /// registered canonical template when a journal is supplied and the base root signature
    /// carries a content digest.
    #[cfg(test)]
    pub(crate) fn intern_with_usage(
        &self,
        candidate: GraphicsPipelineTemplate,
        journal: Option<&Arc<PipelineUsageJournal>>,
    ) -> (Arc<GraphicsPipelineTemplate>, bool) {
        self.intern_with_telemetry(candidate, journal, None, None)
    }

    pub(crate) fn intern_with_telemetry(
        &self,
        mut candidate: GraphicsPipelineTemplate,
        journal: Option<&Arc<PipelineUsageJournal>>,
        lead_time: Option<&Arc<PsoLeadTimeTracker>>,
        heavy_gate: Option<&Arc<HeavyCompileGate>>,
    ) -> (Arc<GraphicsPipelineTemplate>, bool) {
        let key = Arc::new(GraphicsPsoCanonicalKey::from_template(&candidate));
        let mut map = self.map.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(existing) = map.get(&*key).and_then(Weak::upgrade) {
            drop(map);
            return (existing, false);
        }
        candidate
            .variants
            .set_registry_guard(GraphicsPsoRegistryGuard {
                map: Arc::downgrade(&self.map),
                key: Arc::clone(&key),
            });
        let mut key_digest = key.vs_raw_digest;
        if let (Some(journal), Some(rs)) = (journal, candidate.root_signature_content_digest()) {
            key_digest = key.usage_digest(&rs);
            candidate.variants.set_usage_tracker(UsageTracker::new(
                journal,
                key_digest,
                UsageStage::Graphics,
            ));
        }
        if let (Some(tracker), Some(gate)) = (lead_time, heavy_gate) {
            let meta = tracker.register_created(
                LeadTimeStage::Graphics,
                key_digest,
                candidate.raw_bytecode_bytes(),
            );
            candidate.set_telemetry(TemplateTelemetry {
                tracker: Arc::clone(tracker),
                meta,
                heavy_gate: Arc::clone(gate),
            });
        }
        let shared = Arc::new(candidate);
        map.insert(key, Arc::downgrade(&shared));
        drop(map);
        (shared, true)
    }

    /// Number of registry entries (live or not yet cleaned up).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn entry_count(&self) -> usize {
        self.map.lock().unwrap_or_else(|p| p.into_inner()).len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use gantry_host_api::HostGpu;
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::RootSignatureDesc;

    use crate::pipeline::GraphicsVariantCache;

    fn template(rs: RootSignatureId, ps_marker: u32) -> GraphicsPipelineTemplate {
        GraphicsPipelineTemplate::new(
            rs,
            Arc::new(vec![0x0723_0203, 1]),
            Arc::new(vec![0x0723_0203, ps_marker]),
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
    }

    #[test]
    fn spirv_digest_is_stable_and_content_sensitive() {
        assert_eq!(spirv_digest(&[1, 2, 3]), spirv_digest(&[1, 2, 3]));
        assert_ne!(spirv_digest(&[1, 2, 3]), spirv_digest(&[1, 2, 4]));
        assert_ne!(spirv_digest(&[1, 2, 3]), spirv_digest(&[1, 2]));
        // Spans more than one internal hashing chunk.
        let big: Vec<u32> = (0..5000).collect();
        let mut tweaked = big.clone();
        tweaked[4999] ^= 1;
        assert_ne!(spirv_digest(&big), spirv_digest(&tweaked));
    }

    #[test]
    fn intern_shares_identical_templates_and_cleans_up_dead_entries() {
        let host = MockHost::new();
        let rs = host
            .create_root_signature(&RootSignatureDesc::new(&[]))
            .expect("rs");
        let registry = GraphicsPsoRegistry::default();

        let (a, a_new) = registry.intern(template(rs, 10));
        let (b, b_new) = registry.intern(template(rs, 10));
        assert!(a_new && !b_new);
        assert!(
            Arc::ptr_eq(&a, &b),
            "identical canonical state shares a template"
        );
        assert_eq!(registry.entry_count(), 1);
        let key = GraphicsPsoCanonicalKey::from_template(&a);
        assert!(
            registry.get(&key).is_some_and(|hit| Arc::ptr_eq(&hit, &a)),
            "copy-free lookup hits the live template"
        );

        // Different pixel shader is a different canonical pipeline.
        let (c, c_new) = registry.intern(template(rs, 11));
        assert!(c_new && !Arc::ptr_eq(&a, &c));
        // Different fixed-function state too.
        let mut sample4 = template(rs, 10);
        sample4.sample_count = 4;
        let (d, d_new) = registry.intern(sample4);
        assert!(d_new && !Arc::ptr_eq(&a, &d));
        assert_eq!(registry.entry_count(), 3);

        // The registry never keeps a template alive: dropping the last strong reference removes
        // exactly that entry.
        drop(a);
        assert_eq!(
            registry.entry_count(),
            3,
            "another owner still holds the template"
        );
        drop(b);
        assert_eq!(registry.entry_count(), 2);
        drop(c);
        drop(d);
        assert_eq!(registry.entry_count(), 0);
        assert!(registry.get(&key).is_none());

        // A fresh create after cleanup registers a new canonical template.
        let (e, e_new) = registry.intern(template(rs, 10));
        assert!(e_new);
        assert_eq!(registry.entry_count(), 1);
        drop(e);
        assert_eq!(registry.entry_count(), 0);
    }

    #[test]
    fn dead_guard_never_removes_a_live_replacement_entry() {
        let host = MockHost::new();
        let rs = host
            .create_root_signature(&RootSignatureDesc::new(&[]))
            .expect("rs");
        let registry = GraphicsPsoRegistry::default();
        let (a, _) = registry.intern(template(rs, 10));
        let key = Arc::new(GraphicsPsoCanonicalKey::from_template(&a));
        // Simulate a racing re-intern: a live replacement for the same key is already present
        // when a stale guard for the same key runs.
        let replacement = {
            let mut map = registry.map.lock().unwrap();
            let fresh = Arc::new(template(rs, 10));
            map.insert(Arc::clone(&key), Arc::downgrade(&fresh));
            fresh
        };
        drop(GraphicsPsoRegistryGuard {
            map: Arc::downgrade(&registry.map),
            key: Arc::clone(&key),
        });
        assert_eq!(
            registry.entry_count(),
            1,
            "live entry must survive a stale guard"
        );
        drop(replacement);
        drop(a);
    }

    #[test]
    fn usage_digest_excludes_word_budget_and_distinguishes_absent_ps() {
        let rs = RootSignatureId::new(7, 0);
        let rs_digest = [0x42u8; 32];
        let k_unbounded = GraphicsPsoCanonicalKey::new(
            rs,
            [1u8; 32],
            Some([2u8; 32]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            None,
            DepthState::default(),
            RasterState::default(),
            1,
            PrimitiveTopology::TriangleList,
            0,
        );
        let k_budgeted = GraphicsPsoCanonicalKey::new(
            rs,
            [1u8; 32],
            Some([2u8; 32]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            None,
            DepthState::default(),
            RasterState::default(),
            1,
            PrimitiveTopology::TriangleList,
            4096,
        );
        let k_no_ps = GraphicsPsoCanonicalKey::new(
            rs,
            [1u8; 32],
            None,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            None,
            DepthState::default(),
            RasterState::default(),
            1,
            PrimitiveTopology::TriangleList,
            0,
        );
        assert_ne!(k_unbounded, k_budgeted, "canonical key isolates budgets");
        assert_eq!(
            k_unbounded.usage_digest(&rs_digest),
            k_budgeted.usage_digest(&rs_digest),
            "usage digest survives budget changes"
        );
        assert_ne!(
            k_unbounded.usage_digest(&rs_digest),
            k_no_ps.usage_digest(&rs_digest),
            "depth-only PSO must not collide with a PSO carrying a pixel shader"
        );
    }
}
