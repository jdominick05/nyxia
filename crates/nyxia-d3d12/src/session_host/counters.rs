use std::collections::{HashMap, HashSet};
use std::hash::Hash;

#[cfg(doc)]
use gantry_host_api::HostGpu;
use gantry_host_api::resource::TextureDesc;
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
    HeapId, RootSignatureId, TextureId, TextureViewId,
};

#[cfg(doc)]
use super::SessionHostGpu;

/// Live, peak, and cumulative lifecycle counters for a single host resource kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResourceCounterSnapshot {
    /// Currently live handles tracked by [`SessionHostGpu`].
    pub live: u64,
    /// High-water mark of simultaneously live handles.
    pub peak: u64,
    /// Cumulative successful creations tracked.
    pub created: u64,
    /// Cumulative destructions of tracked live handles.
    pub destroyed: u64,
}

/// Snapshot of live, peak, and cumulative [`HostGpu`] resource counts and byte estimates
/// tracked by [`SessionHostGpu`].
///
/// Byte totals:
/// - `live_buffer_bytes` / `peak_buffer_bytes` sum `BufferDesc::size` for committed,
///   imported, and reserved buffers; placed buffers record `0` dedicated bytes because
///   their backing memory is already accounted for in `live_heap_bytes` / `peak_heap_bytes`.
/// - `live_texture_estimated_bytes` / `peak_texture_estimated_bytes` sum estimated
///   mip-chain bytes (including array layers, sample count, and 4x4 BC block sizing) for
///   committed and reserved textures; placed textures record `0` dedicated bytes.
/// - `live_heap_bytes` / `peak_heap_bytes` sum `MemoryHeapDesc::size` for explicit heaps.
///
/// Remains readable after [`SessionHostGpu::shutdown`],
/// [`SessionHostGpu::shutdown_quiesce`], or
/// [`SessionHostGpu::shutdown_and_release_resources`] so exit summaries can
/// report the final pre-teardown live and peak counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SessionHostResourceStats {
    /// Tracked buffers (committed, imported, reserved, and placed).
    pub buffers: ResourceCounterSnapshot,
    /// Live dedicated/virtual buffer bytes (excluding placed buffers).
    pub live_buffer_bytes: u64,
    /// Peak dedicated/virtual buffer bytes (excluding placed buffers).
    pub peak_buffer_bytes: u64,
    /// Tracked textures (committed, reserved, and placed).
    pub textures: ResourceCounterSnapshot,
    /// Live estimated mip-chain texture bytes (excluding placed textures).
    pub live_texture_estimated_bytes: u64,
    /// Peak estimated mip-chain texture bytes (excluding placed textures).
    pub peak_texture_estimated_bytes: u64,
    /// Tracked texture views.
    pub texture_views: ResourceCounterSnapshot,
    /// Tracked command lists.
    pub command_lists: ResourceCounterSnapshot,
    /// Tracked graphics and mesh pipelines.
    pub graphics_pipelines: ResourceCounterSnapshot,
    /// Tracked compute pipelines.
    pub compute_pipelines: ResourceCounterSnapshot,
    /// Tracked explicit memory heaps.
    pub heaps: ResourceCounterSnapshot,
    /// Live explicit memory heap bytes.
    pub live_heap_bytes: u64,
    /// Peak explicit memory heap bytes.
    pub peak_heap_bytes: u64,
    /// Tracked descriptor heaps.
    pub descriptor_heaps: ResourceCounterSnapshot,
    /// Tracked fences.
    pub fences: ResourceCounterSnapshot,
    /// Tracked root signatures.
    pub root_signatures: ResourceCounterSnapshot,
    /// Live zero-copy imported host buffers (`import_host_buffer`) (`#1083`).
    pub imported_host_buffers_live_count: u64,
    /// Live bytes of zero-copy imported host buffers (`import_host_buffer`, Shared GPU Memory) (`#1083`).
    pub imported_host_buffers_live_bytes: u64,
    /// Live allocated dedicated/reserved host buffers (`create_buffer` / `create_reserved_buffer`) (`#1083`).
    pub allocated_buffers_live_count: u64,
    /// Live bytes of allocated dedicated/reserved host buffers (`#1083`).
    pub allocated_buffers_live_bytes: u64,
    /// Live descriptor heaps count (`#1083`).
    pub descriptor_heaps_live_count: u64,
    /// Estimated live descriptor heap backing bytes (`16` B/sampler slot, `32` B/view slot) (`#1083`).
    pub descriptor_heaps_live_bytes: u64,
    /// Image views that are still alive on the host. Unlike `texture_views.live`, this also
    /// drops the views a `destroy_texture` releases with their texture.
    pub live_image_views: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BufferResidencyKind {
    ImportedHost,
    Allocated,
    Placed,
}

#[derive(Default)]
pub(super) struct ResourceTracker {
    pub(super) buffers: HashMap<BufferId, (u64, BufferResidencyKind)>,
    pub(super) textures: HashMap<TextureId, u64>,
    pub(super) texture_views: HashSet<TextureViewId>,
    image_view_textures: HashMap<TextureViewId, TextureId>,
    image_views_by_texture: HashMap<TextureId, HashSet<TextureViewId>>,
    pub(super) command_lists: HashSet<CommandListId>,
    pub(super) graphics_pipelines: HashSet<GraphicsPipelineId>,
    pub(super) compute_pipelines: HashSet<ComputePipelineId>,
    pub(super) heaps: HashMap<HeapId, u64>,
    pub(super) descriptor_heaps: HashMap<DescriptorHeapId, u64>,
    pub(super) fences: HashSet<FenceId>,
    pub(super) root_signatures: HashSet<RootSignatureId>,
    pub(super) stats: SessionHostResourceStats,
}

impl ResourceTracker {
    pub(super) fn insert_image_view(&mut self, texture: TextureId, view: TextureViewId) {
        self.remove_image_view(view);
        self.image_view_textures.insert(view, texture);
        self.image_views_by_texture
            .entry(texture)
            .or_default()
            .insert(view);
        self.stats.live_image_views = self.image_view_textures.len() as u64;
    }

    pub(super) fn remove_image_view(&mut self, view: TextureViewId) {
        let Some(texture) = self.image_view_textures.remove(&view) else {
            return;
        };
        if let Some(views) = self.image_views_by_texture.get_mut(&texture) {
            views.remove(&view);
            if views.is_empty() {
                self.image_views_by_texture.remove(&texture);
            }
        }
        self.stats.live_image_views = self.image_view_textures.len() as u64;
    }

    /// Forget the views a host releases together with `texture`.
    pub(super) fn remove_image_views_of(&mut self, texture: TextureId) {
        for view in self
            .image_views_by_texture
            .remove(&texture)
            .into_iter()
            .flatten()
        {
            self.image_view_textures.remove(&view);
        }
        self.stats.live_image_views = self.image_view_textures.len() as u64;
    }

    pub(super) fn insert_buffer(&mut self, id: BufferId, bytes: u64, kind: BufferResidencyKind) {
        if let Some((prev_bytes, prev_kind)) = self.buffers.insert(id, (bytes, kind)) {
            self.stats.live_buffer_bytes = self
                .stats
                .live_buffer_bytes
                .saturating_sub(prev_bytes)
                .saturating_add(bytes);
            match prev_kind {
                BufferResidencyKind::ImportedHost => {
                    self.stats.imported_host_buffers_live_count = self
                        .stats
                        .imported_host_buffers_live_count
                        .saturating_sub(1);
                    self.stats.imported_host_buffers_live_bytes = self
                        .stats
                        .imported_host_buffers_live_bytes
                        .saturating_sub(prev_bytes);
                }
                BufferResidencyKind::Allocated => {
                    self.stats.allocated_buffers_live_count =
                        self.stats.allocated_buffers_live_count.saturating_sub(1);
                    self.stats.allocated_buffers_live_bytes = self
                        .stats
                        .allocated_buffers_live_bytes
                        .saturating_sub(prev_bytes);
                }
                BufferResidencyKind::Placed => {}
            }
        } else {
            self.stats.buffers.created = self.stats.buffers.created.saturating_add(1);
            self.stats.live_buffer_bytes = self.stats.live_buffer_bytes.saturating_add(bytes);
        }
        match kind {
            BufferResidencyKind::ImportedHost => {
                self.stats.imported_host_buffers_live_count = self
                    .stats
                    .imported_host_buffers_live_count
                    .saturating_add(1);
                self.stats.imported_host_buffers_live_bytes = self
                    .stats
                    .imported_host_buffers_live_bytes
                    .saturating_add(bytes);
            }
            BufferResidencyKind::Allocated => {
                self.stats.allocated_buffers_live_count =
                    self.stats.allocated_buffers_live_count.saturating_add(1);
                self.stats.allocated_buffers_live_bytes = self
                    .stats
                    .allocated_buffers_live_bytes
                    .saturating_add(bytes);
            }
            BufferResidencyKind::Placed => {}
        }
        self.stats.buffers.live = self.buffers.len() as u64;
        if self.stats.buffers.live > self.stats.buffers.peak {
            self.stats.buffers.peak = self.stats.buffers.live;
        }
        if self.stats.live_buffer_bytes > self.stats.peak_buffer_bytes {
            self.stats.peak_buffer_bytes = self.stats.live_buffer_bytes;
        }
    }

    pub(super) fn remove_buffer(&mut self, id: BufferId) {
        if let Some((prev_bytes, prev_kind)) = self.buffers.remove(&id) {
            self.stats.buffers.destroyed = self.stats.buffers.destroyed.saturating_add(1);
            self.stats.live_buffer_bytes = self.stats.live_buffer_bytes.saturating_sub(prev_bytes);
            match prev_kind {
                BufferResidencyKind::ImportedHost => {
                    self.stats.imported_host_buffers_live_count = self
                        .stats
                        .imported_host_buffers_live_count
                        .saturating_sub(1);
                    self.stats.imported_host_buffers_live_bytes = self
                        .stats
                        .imported_host_buffers_live_bytes
                        .saturating_sub(prev_bytes);
                }
                BufferResidencyKind::Allocated => {
                    self.stats.allocated_buffers_live_count =
                        self.stats.allocated_buffers_live_count.saturating_sub(1);
                    self.stats.allocated_buffers_live_bytes = self
                        .stats
                        .allocated_buffers_live_bytes
                        .saturating_sub(prev_bytes);
                }
                BufferResidencyKind::Placed => {}
            }
            self.stats.buffers.live = self.buffers.len() as u64;
        }
    }

    pub(super) fn insert_descriptor_heap(&mut self, id: DescriptorHeapId, estimated_bytes: u64) {
        if let Some(prev_bytes) = self.descriptor_heaps.insert(id, estimated_bytes) {
            self.stats.descriptor_heaps_live_bytes = self
                .stats
                .descriptor_heaps_live_bytes
                .saturating_sub(prev_bytes)
                .saturating_add(estimated_bytes);
        } else {
            self.stats.descriptor_heaps.created =
                self.stats.descriptor_heaps.created.saturating_add(1);
            self.stats.descriptor_heaps_live_bytes = self
                .stats
                .descriptor_heaps_live_bytes
                .saturating_add(estimated_bytes);
        }
        let live = self.descriptor_heaps.len() as u64;
        self.stats.descriptor_heaps.live = live;
        self.stats.descriptor_heaps_live_count = live;
        if live > self.stats.descriptor_heaps.peak {
            self.stats.descriptor_heaps.peak = live;
        }
    }

    pub(super) fn remove_descriptor_heap(&mut self, id: DescriptorHeapId) {
        if let Some(prev_bytes) = self.descriptor_heaps.remove(&id) {
            self.stats.descriptor_heaps.destroyed =
                self.stats.descriptor_heaps.destroyed.saturating_add(1);
            self.stats.descriptor_heaps_live_bytes = self
                .stats
                .descriptor_heaps_live_bytes
                .saturating_sub(prev_bytes);
            let live = self.descriptor_heaps.len() as u64;
            self.stats.descriptor_heaps.live = live;
            self.stats.descriptor_heaps_live_count = live;
        }
    }

    pub(super) fn insert_sized<K: Copy + Eq + Hash>(
        map: &mut HashMap<K, u64>,
        counter: &mut ResourceCounterSnapshot,
        live_bytes: &mut u64,
        peak_bytes: &mut u64,
        id: K,
        bytes: u64,
    ) {
        if let Some(prev_bytes) = map.insert(id, bytes) {
            *live_bytes = live_bytes.saturating_sub(prev_bytes).saturating_add(bytes);
        } else {
            counter.created = counter.created.saturating_add(1);
            *live_bytes = live_bytes.saturating_add(bytes);
        }
        counter.live = map.len() as u64;
        if counter.live > counter.peak {
            counter.peak = counter.live;
        }
        if *live_bytes > *peak_bytes {
            *peak_bytes = *live_bytes;
        }
    }

    pub(super) fn remove_sized<K: Copy + Eq + Hash>(
        map: &mut HashMap<K, u64>,
        counter: &mut ResourceCounterSnapshot,
        live_bytes: &mut u64,
        id: K,
    ) {
        if let Some(prev_bytes) = map.remove(&id) {
            counter.destroyed = counter.destroyed.saturating_add(1);
            *live_bytes = live_bytes.saturating_sub(prev_bytes);
            counter.live = map.len() as u64;
        }
    }

    pub(super) fn insert_handle<K: Copy + Eq + Hash>(
        set: &mut HashSet<K>,
        counter: &mut ResourceCounterSnapshot,
        id: K,
    ) {
        if set.insert(id) {
            counter.created = counter.created.saturating_add(1);
            counter.live = set.len() as u64;
            if counter.live > counter.peak {
                counter.peak = counter.live;
            }
        }
    }

    pub(super) fn remove_handle<K: Copy + Eq + Hash>(
        set: &mut HashSet<K>,
        counter: &mut ResourceCounterSnapshot,
        id: K,
    ) {
        if set.remove(&id) {
            counter.destroyed = counter.destroyed.saturating_add(1);
            counter.live = set.len() as u64;
        }
    }
}

pub(crate) fn estimate_texture_bytes(desc: &TextureDesc) -> u64 {
    let Some(block_bytes) = desc.format.block_bytes() else {
        return 0;
    };
    let block_bytes = u64::from(block_bytes);
    let mips = desc.mip_levels.clamp(1, 32);
    let layers = u64::from(desc.array_layers.max(1));
    let samples = u64::from(desc.sample_count.max(1));
    let is_bc = desc.format.is_block_compressed();
    let mut per_layer_bytes = 0u64;
    for mip in 0..mips {
        let (w, h, d) = desc.mip_extent(mip);
        let mip_bytes = if is_bc {
            let bw = u64::from(w.div_ceil(4));
            let bh = u64::from(h.div_ceil(4));
            let bd = u64::from(d.max(1));
            bw.saturating_mul(bh)
                .saturating_mul(bd)
                .saturating_mul(block_bytes)
        } else {
            u64::from(w.max(1))
                .saturating_mul(u64::from(h.max(1)))
                .saturating_mul(u64::from(d.max(1)))
                .saturating_mul(block_bytes)
        };
        per_layer_bytes = per_layer_bytes.saturating_add(mip_bytes);
    }
    per_layer_bytes
        .saturating_mul(layers)
        .saturating_mul(samples)
}
