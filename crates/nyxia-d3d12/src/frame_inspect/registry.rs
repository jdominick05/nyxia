//! Weak metadata registries for textures, buffers, views, and compiled pipelines.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock, Weak};

use gantry_host_api::resource::Format;
use gantry_host_api::{
    BufferId, ComputePipelineId, GraphicsPipelineId, HostGpu, TextureId, TextureViewId,
};

use crate::resource::ResourceInner;

use super::config::MAX_METADATA_REGISTRY_ENTRIES;
use super::state::{is_capturing, is_enabled};

pub(super) static REGISTRIES: OnceLock<MetadataRegistries> = OnceLock::new();

/// Kind of descriptor a registered `TextureViewId` was created for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TextureViewKind {
    Rtv,
    Dsv,
    Srv,
    Uav,
}

/// Metadata tracked for one `TextureViewId` while `Armed` or `Capturing`.
#[derive(Clone, Copy, Debug)]
pub(super) struct TextureViewMeta {
    pub(super) kind: TextureViewKind,
    pub(super) tex_id: TextureId,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) format: Format,
    pub(super) base_mip: u32,
    pub(super) base_layer: u32,
    pub(super) is_depth: bool,
}

/// Metadata tracked for one compiled graphics or compute pipeline while `Armed` or `Capturing`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PsoInspectMeta {
    pub(crate) ordinal: Option<u64>,
    pub(crate) stage: &'static str,
    pub(crate) depth_test: Option<bool>,
    pub(crate) depth_write: Option<bool>,
    pub(crate) blend0_enabled: Option<bool>,
    pub(crate) write_mask0: Option<u8>,
}

#[derive(Default)]
pub(super) struct MetadataRegistries {
    pub(super) textures: RwLock<HashMap<(usize, TextureId), Weak<ResourceInner>>>,
    pub(super) buffers: RwLock<HashMap<(usize, BufferId), (u64, u64)>>,
    pub(super) views: RwLock<HashMap<(usize, TextureViewId), TextureViewMeta>>,
    pub(super) gfx_psos: RwLock<HashMap<(usize, GraphicsPipelineId), PsoInspectMeta>>,
    pub(super) compute_psos: RwLock<HashMap<(usize, ComputePipelineId), PsoInspectMeta>>,
    pub(super) compute_pso_digests: RwLock<HashMap<(usize, ComputePipelineId), [u8; 32]>>,
}

impl MetadataRegistries {
    #[cfg(not(test))]
    pub(super) fn clear(&self) {
        self.textures
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        self.buffers
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        self.views
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        self.gfx_psos
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        self.compute_psos
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        self.compute_pso_digests
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
    }

    #[cfg(test)]
    pub(super) fn clear_host(&self, hkey: usize) {
        self.textures
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|&(hk, _), _| hk != hkey);
        self.buffers
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|&(hk, _), _| hk != hkey);
        self.views
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|&(hk, _), _| hk != hkey);
        self.gfx_psos
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|&(hk, _), _| hk != hkey);
        self.compute_psos
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|&(hk, _), _| hk != hkey);
        self.compute_pso_digests
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|&(hk, _), _| hk != hkey);
    }
}

pub(super) fn registries() -> &'static MetadataRegistries {
    REGISTRIES.get_or_init(MetadataRegistries::default)
}

#[inline]
pub(super) fn host_key(host: &Arc<dyn HostGpu>) -> usize {
    Arc::as_ptr(host) as *const () as usize
}

pub(super) fn insert_texture_entry_with_cap(
    map: &mut HashMap<(usize, TextureId), Weak<ResourceInner>>,
    key: (usize, TextureId),
    inner: &Arc<ResourceInner>,
    cap: usize,
    priority: bool,
) {
    if map.len() >= cap {
        map.retain(|_, w| w.strong_count() > 0);
    }
    if priority || map.len() < cap || map.contains_key(&key) {
        map.insert(key, Arc::downgrade(inner));
    }
}

pub(super) fn insert_texture_entry(
    host: &Arc<dyn HostGpu>,
    tex_id: TextureId,
    inner: &Arc<ResourceInner>,
    priority: bool,
) {
    let mut map = registries()
        .textures
        .write()
        .unwrap_or_else(|p| p.into_inner());
    insert_texture_entry_with_cap(
        &mut map,
        (host_key(host), tex_id),
        inner,
        MAX_METADATA_REGISTRY_ENTRIES,
        priority,
    );
}

/// Register a live texture `Weak<ResourceInner>` while the inspector is `Armed` or `Capturing`.
pub(crate) fn register_texture_if_enabled(
    host: &Arc<dyn HostGpu>,
    tex_id: TextureId,
    inner: &Arc<ResourceInner>,
) {
    if !is_enabled() {
        return;
    }
    insert_texture_entry(host, tex_id, inner, false);
}

/// Register a live host buffer's **host-BDA** `(base_bda, size)` while `Armed` or `Capturing`.
///
/// Queries `HostGpu::buffer_address` and `HostGpu::buffer_desc` strictly in the host-BDA domain
/// (never guest virtual addresses). Buffers without a non-zero host device address or non-zero
/// size are ignored.
pub(crate) fn register_buffer_if_enabled(host: &Arc<dyn HostGpu>, buf_id: BufferId) {
    if !is_enabled() {
        return;
    }
    let Ok(base_bda) = host.buffer_address(buf_id) else {
        return;
    };
    if base_bda == 0 {
        return;
    }
    let Ok(desc) = host.buffer_desc(buf_id) else {
        return;
    };
    if desc.size == 0 {
        return;
    }
    let hkey = host_key(host);
    let mut map = registries()
        .buffers
        .write()
        .unwrap_or_else(|p| p.into_inner());
    if map.len() >= MAX_METADATA_REGISTRY_ENTRIES && !map.contains_key(&(hkey, buf_id)) {
        // Reclaim destroyed entries belonging to this host before giving up on new insertions.
        map.retain(|&(hk, bid), _| hk != hkey || host.buffer_desc(bid).is_ok());
        if map.len() >= MAX_METADATA_REGISTRY_ENTRIES {
            return;
        }
    }
    map.insert((hkey, buf_id), (base_bda, desc.size));
}

/// Register a live RTV or DSV view's backing texture metadata while `Armed` or `Capturing`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn register_texture_view_if_enabled(
    host: &Arc<dyn HostGpu>,
    view_id: TextureViewId,
    tex_id: TextureId,
    inner: &Arc<ResourceInner>,
    format: Format,
    base_mip: u32,
    base_layer: u32,
    is_depth: bool,
) {
    if !is_enabled() {
        return;
    }
    // Always retain RTV/DSV backing textures even if the non-priority cap is reached.
    insert_texture_entry(host, tex_id, inner, true);
    let width = u32::try_from(inner.desc.width).unwrap_or(u32::MAX).max(1);
    let height = inner.desc.height.max(1);
    let mut map = registries()
        .views
        .write()
        .unwrap_or_else(|p| p.into_inner());
    if map.len() >= MAX_METADATA_REGISTRY_ENTRIES {
        map.clear();
    }
    map.insert(
        (host_key(host), view_id),
        TextureViewMeta {
            kind: if is_depth {
                TextureViewKind::Dsv
            } else {
                TextureViewKind::Rtv
            },
            tex_id,
            width,
            height,
            format,
            base_mip,
            base_layer,
            is_depth,
        },
    );
}

/// Register a live SRV or UAV texture view while `Armed` or `Capturing`.
///
/// Unlike RTV/DSV registration this stores view metadata only (the backing texture is already
/// registered at resource creation, when available) and never evicts RTV/DSV entries: when the
/// registry is full, only SRV/UAV entries are pruned.
#[allow(clippy::too_many_arguments)]
pub(crate) fn register_shader_view_if_enabled(
    host: &Arc<dyn HostGpu>,
    view_id: TextureViewId,
    tex_id: TextureId,
    width: u64,
    height: u32,
    format: Format,
    base_mip: u32,
    base_layer: u32,
    is_uav: bool,
) {
    if !is_enabled() {
        return;
    }
    let mut map = registries()
        .views
        .write()
        .unwrap_or_else(|p| p.into_inner());
    if map.len() >= MAX_METADATA_REGISTRY_ENTRIES {
        map.retain(|_, m| matches!(m.kind, TextureViewKind::Rtv | TextureViewKind::Dsv));
        if map.len() >= MAX_METADATA_REGISTRY_ENTRIES {
            return;
        }
    }
    map.insert(
        (host_key(host), view_id),
        TextureViewMeta {
            kind: if is_uav {
                TextureViewKind::Uav
            } else {
                TextureViewKind::Srv
            },
            tex_id,
            width: u32::try_from(width).unwrap_or(u32::MAX).max(1),
            height: height.max(1),
            format,
            base_mip,
            base_layer,
            is_depth: format.is_depth(),
        },
    );
}

/// Register a newly created graphics pipeline's ordinal and OM/depth summary while enabled.
pub(crate) fn register_graphics_pso_if_enabled(
    host: &Arc<dyn HostGpu>,
    pipe_id: GraphicsPipelineId,
    meta: PsoInspectMeta,
) {
    if !is_enabled() {
        return;
    }
    let mut map = registries()
        .gfx_psos
        .write()
        .unwrap_or_else(|p| p.into_inner());
    if map.len() >= MAX_METADATA_REGISTRY_ENTRIES {
        map.clear();
    }
    map.insert((host_key(host), pipe_id), meta);
}

/// Alias a lazy per-topology graphics pipeline variant to an existing variant's metadata.
pub(crate) fn alias_graphics_pso_variant_if_enabled(
    host: &Arc<dyn HostGpu>,
    existing_id: GraphicsPipelineId,
    new_id: GraphicsPipelineId,
) {
    if !is_enabled() {
        return;
    }
    let mut map = registries()
        .gfx_psos
        .write()
        .unwrap_or_else(|p| p.into_inner());
    if let Some(meta) = map.get(&(host_key(host), existing_id)).copied() {
        map.insert((host_key(host), new_id), meta);
    }
}

/// Register a newly created compute pipeline's ordinal while enabled.
pub(crate) fn register_compute_pso_if_enabled(
    host: &Arc<dyn HostGpu>,
    pipe_id: ComputePipelineId,
    ordinal: Option<u64>,
) {
    if !is_enabled() {
        return;
    }
    let mut map = registries()
        .compute_psos
        .write()
        .unwrap_or_else(|p| p.into_inner());
    if map.len() >= MAX_METADATA_REGISTRY_ENTRIES {
        map.clear();
    }
    map.insert(
        (host_key(host), pipe_id),
        PsoInspectMeta {
            ordinal,
            stage: "compute",
            depth_test: None,
            depth_write: None,
            blend0_enabled: None,
            write_mask0: None,
        },
    );
}

/// Record the canonical shader digest for a bound compute pipeline while enabled.
///
/// Populated from `PipelineState::compute_shader_digest()` at `SetPipelineState` so
/// `passes[].pso_hash` matches `rt_timestamps.top_psos[].pso_hash` without altering
/// `PsoInspectMeta` or pipeline template creation sites.
pub(crate) fn record_compute_pso_digest_if_enabled(
    host: &Arc<dyn HostGpu>,
    pipe_id: ComputePipelineId,
    digest: Option<[u8; 32]>,
) {
    if !is_enabled() {
        return;
    }
    let Some(digest) = digest else {
        return;
    };
    let key = (host_key(host), pipe_id);
    let mut map = registries()
        .compute_pso_digests
        .write()
        .unwrap_or_else(|p| p.into_inner());
    if map.len() >= MAX_METADATA_REGISTRY_ENTRIES && !map.contains_key(&key) {
        map.clear();
    }
    map.insert(key, digest);
}

/// Look up the PSO ordinal for a bound compute pipeline (used for skip attribution).
#[must_use]
pub(crate) fn lookup_compute_pso_ordinal(
    host: &Arc<dyn HostGpu>,
    pipe_id: ComputePipelineId,
) -> Option<u64> {
    if !is_capturing() {
        return None;
    }
    registries()
        .compute_psos
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .get(&(host_key(host), pipe_id))
        .and_then(|m| m.ordinal)
}

/// Look up the PSO ordinal for a bound graphics pipeline variant (used for skip attribution).
#[must_use]
pub(crate) fn lookup_graphics_pso_ordinal(
    host: &Arc<dyn HostGpu>,
    pipe_id: GraphicsPipelineId,
) -> Option<u64> {
    if !is_capturing() {
        return None;
    }
    registries()
        .gfx_psos
        .read()
        .unwrap_or_else(|p| p.into_inner())
        .get(&(host_key(host), pipe_id))
        .and_then(|m| m.ordinal)
}
