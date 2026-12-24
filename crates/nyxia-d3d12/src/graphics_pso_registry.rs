//! Canonical graphics PSO deduplication registry (one per `DeviceState`).
//!
//! Games routinely create many `ID3D12PipelineState` objects that are identical once translated:
//! same effective root signature, same adapted SPIR-V, same fixed-function state. The registry
//! interns those into one shared [`GraphicsPipelineTemplate`] (and therefore one set of host
//! pipelines) while every guest `Create*PipelineState` still returns a **distinct** COM object,
//! so guest `AddRef`/`Release` semantics are untouched.
//!
//! * The key uses the *effective* (post-augmentation) host root signature id and the
//!   *post-render-target-adaptation* VS/PS SPIR-V digests, i.e. exactly what reaches the host.
//! * Entries are `Weak`: the registry never keeps a template alive. A drop guard stored inside the
//!   template removes its entry when the last strong reference goes away, so dead templates are
//!   never leaked.
//! * The registry mutex only guards map operations. No host pipeline creation ever runs under it.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use gantry_host_api::RootSignatureId;
use gantry_host_api::pipeline::{
    DepthState, PrimitiveTopology, RasterState, RenderTargetState, VertexElement,
};
use gantry_host_api::resource::Format;

use crate::pipeline::GraphicsPipelineTemplate;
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

/// Everything that determines the host pipelines a graphics template can materialize.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GraphicsPsoCanonicalKey {
    root_signature: RootSignatureId,
    vs_digest: [u8; 32],
    ps_digest: [u8; 32],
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
}

impl GraphicsPsoCanonicalKey {
    /// Build the canonical key for a fully constructed (not yet shared) template.
    #[must_use]
    pub(crate) fn from_template(t: &GraphicsPipelineTemplate) -> Self {
        Self {
            root_signature: t.root_signature,
            vs_digest: spirv_digest(&t.vs_words),
            ps_digest: spirv_digest(&t.ps_words),
            vertices: t.vertices.clone(),
            per_instance_slots: t.per_instance_slots.clone(),
            render_targets: t.render_targets.clone(),
            depth_format: t.depth_format,
            depth: t.depth,
            raster: t.raster,
            sample_count: t.sample_count,
            base_topology: t.base_topology,
            vertex_subgroup_size: t.effective_vertex_subgroup_size(),
            fragment_subgroup_size: t.fragment_subgroup_size,
        }
    }

    /// Cross-session-stable usage digest: every field except the session-local
    /// `RootSignatureId` handle, which is replaced by the root signature's content digest.
    /// The bound topology variant is *not* part of the digest (it is the key's variant byte).
    #[must_use]
    pub(crate) fn usage_digest(&self, rs_content_digest: &[u8; 32]) -> [u8; 32] {
        let Self {
            root_signature: _,
            vs_digest,
            ps_digest,
            vertices,
            per_instance_slots,
            render_targets,
            depth_format,
            depth,
            raster,
            sample_count,
            base_topology,
            vertex_subgroup_size,
            fragment_subgroup_size,
        } = self;
        let mut b = UsageDigestBuilder::new(UsageStage::Graphics);
        b.field("root_signature", rs_content_digest)
            .field("vs", vs_digest)
            .field("ps", ps_digest)
            .debug_field("vertices", vertices)
            .debug_field("per_instance_slots", per_instance_slots)
            .debug_field("render_targets", render_targets)
            .debug_field("depth_format", depth_format)
            .debug_field("depth", depth)
            .debug_field("raster", raster)
            .debug_field("sample_count", sample_count)
            .debug_field("base_topology", base_topology)
            .debug_field("vertex_subgroup_size", vertex_subgroup_size)
            .debug_field("fragment_subgroup_size", fragment_subgroup_size);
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
    /// registered canonical template when a journal is supplied and the effective root signature
    /// carries a content digest.
    pub(crate) fn intern_with_usage(
        &self,
        mut candidate: GraphicsPipelineTemplate,
        journal: Option<&Arc<PipelineUsageJournal>>,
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
        if let (Some(journal), Some(rs)) = (journal, candidate.root_signature_content_digest()) {
            candidate.variants.set_usage_tracker(UsageTracker::new(
                journal,
                key.usage_digest(&rs),
                UsageStage::Graphics,
            ));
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
    use std::sync::Mutex;

    use gantry_host_api::HostGpu;
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::RootSignatureDesc;

    use crate::pipeline::GraphicsVariantCache;

    fn template(rs: RootSignatureId, ps_marker: u32) -> GraphicsPipelineTemplate {
        GraphicsPipelineTemplate {
            root_signature: rs,
            vs_words: Arc::new(vec![0x0723_0203, 1]),
            ps_words: Arc::new(vec![0x0723_0203, ps_marker]),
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
            variants: GraphicsVariantCache::new(),
            owned_root_signature: None,
        }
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

        // Different adapted pixel SPIR-V is a different canonical pipeline.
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
}
